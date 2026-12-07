"""Stability of the terminal program's life cycle, second hunt: job control, signals and hand-over moments. Each
test failed before its fix. Tests wait for a condition with a generous bound, never on time."""
import asyncio
import contextlib
import io
import json
import os
import signal
import sys
import termios
from pathlib import Path

import pytest

from tests.badserver import DONE, chunk, usage
from rich.console import Console

from tests.conftest import DOWN
from tests.test_stability_ui_input import (ControllingTerminal, bad_server, call, environment, input_line,  # noqa: F401
                                           launch, requests_reach, shown_again)
from vigil.config import Config
from vigil.sandbox import sandbox_available
from vigil.ui.app import App
from vigil.ui.render import Renderer

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def children(pid):
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if Path(p, "stat").read_text().split(")")[1].split()[1] == str(pid):
                    out.append(int(p.name))
            except OSError:
                pass
    return out


def logs(tmp_path):
    return [json.loads(l) for f in (tmp_path / "state" / "sessions").glob("*.jsonl") for l in f.read_text().splitlines()]


# ---- Ctrl-Z: raw mode makes it a key; it must still stop vigil as a job of the shell, and fg must bring it back

JOB = 'set -m; "$@"; echo "STOPPED-$?"; stty -a | grep -o -- " -\\?icanon" | sed "s/^/MODE/"; fg; echo "ENDED-$?"'


def in_a_shell(tmp_path, url):
    """vigil as a job of a shell with job control: after it stops, the shell says so with its terminal mode, then
    puts it back in the foreground (what an engineer does with Ctrl-Z, then fg)."""
    (tmp_path / "ws").mkdir(exist_ok=True)
    return ControllingTerminal(["bash", "--norc", "--noprofile", "-c", JOB, "job", sys.executable, "-m", "vigil",
                                "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", "--set", f"embed_url={DOWN}"],
                               environment(tmp_path), str(tmp_path))


async def test_ctrl_z_at_the_input_line_stops_vigil_as_a_job_and_fg_brings_it_back(mock_server, tmp_path):
    srv = await mock_server([{"content": "answered"}])
    term = in_a_shell(tmp_path, srv.url)
    try:
        await input_line(term)
        term.send("\x1a")
        await term.wait_for("STOPPED-148")
        await term.wait_for("MODE icanon")             # the shell got the terminal in its normal mode
        await input_line(term)                          # fg: the input line is drawn again, once
        assert term.text().split("STOPPED-148")[-1].count("qwen4 · high") == 1, term.text()
        term.send("hello\r")
        await term.wait_for("answered", timeout=30)
        assert srv.requests[0]["messages"][-1]["content"] == "hello", srv.requests[0]["messages"][-1]
    finally:
        term.close()


async def test_ctrl_z_while_an_answer_streams_stops_vigil_and_fg_lets_the_answer_go_on(bad_server, tmp_path):
    srv = await bad_server([{"sse": [chunk({"role": "assistant", "content": None}), chunk({"content": "first part\n\n"}),
                                     *[chunk({"content": "word "}) for _ in range(40)], chunk({"content": "LAST"}),
                                     chunk({}, "stop"), usage(), DONE], "pace": 0.1}])
    term = in_a_shell(tmp_path, srv.url)
    try:
        await input_line(term)
        term.send("hello\r")
        await term.wait_for("first part")
        term.send("\x1a")
        await term.wait_for("STOPPED-148")
        await term.wait_for("MODE icanon")
        before = term.raw.split("STOPPED-148")[0]
        assert before.rfind("\x1b[?25l") <= before.rfind("\x1b[?25h"), "the shell got the cursor hidden"
        await term.wait_for("LAST", timeout=30)
        await input_line(term)
        term.send("/quit\r")
        await term.wait_for("ENDED-0")
    finally:
        term.close()


# ---- what the screen says after a stop

async def test_a_command_stopped_while_it_runs_stays_on_the_screen_as_stopped(mock_server, launch):
    """Esc while a sandboxed command runs: the command may have changed files before it was killed. The screen must
    keep its line and say it was stopped, not only '■ cancelled' as if nothing had started."""
    srv = await mock_server([call("run", command="sleep 30; echo done > out.txt"), {"content": "x"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("hello\r")
    await term.wait_for("run sleep 30")
    term.send("\x1b")
    await term.wait_for("cancelled")
    await input_line(term)
    shown = term.text().split("› hello")[-1]
    assert "run sleep 30; echo done > out.txt" in shown and "■ stopped" in shown, shown


async def test_calls_left_at_a_stopped_question_are_not_shown_as_stopped_later(mock_server, launch):
    srv = await mock_server([call("run_host", command="echo hi > host.txt"),
                             {"content": "a long answer " * 20, "delay": 30}])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x1b")
    await term.wait_for("/retry asks again")
    await input_line(term)
    term.send("something else\r")
    await requests_reach(srv, 2)
    term.send("\x1b")
    await term.wait_for("cancelled")
    await input_line(term)
    shown = term.text().split("› something else")[-1].split("─" * 20)[0]
    assert "■ cancelled" in shown and "run_host" not in shown and "stopped" not in shown, shown


async def test_ctrl_z_at_an_approval_question_and_fg_asks_it_once_more(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="echo hi > host.txt"), {"content": "written"}])
    term = in_a_shell(tmp_path, srv.url)
    try:
        await input_line(term)
        term.send("do it on the host\r")
        await term.wait_for("y = yes")
        term.send("\x1a")
        await term.wait_for("STOPPED-148")
        for _ in range(400):                            # fg: the question is drawn again
            if "y = yes" in term.text().split("STOPPED-148")[-1]:
                break
            await asyncio.sleep(0.05)
        term.send("\x1b[A")                            # a key that changes nothing: the screen is drawn after fg
        await asyncio.sleep(0.5)
        after_fg = term.text().split("STOPPED-148")[-1]
        assert after_fg.count("y = yes") == 1, term.text()
        term.send("y\r")
        await term.wait_for("written", timeout=30)
        assert (tmp_path / "ws" / "host.txt").exists()
    finally:
        term.close()


def quiet_app(tmp_path):
    """The terminal program without a terminal: what it prints goes to a buffer."""
    app = App(Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=DOWN, embed_url=DOWN))
    out = io.StringIO()
    app.console = Console(file=out, width=100, force_terminal=False)
    app.renderer = Renderer(app.console)
    app._stop_keys = lambda stop=None: contextlib.nullcontext()
    return app, out


async def test_an_answer_cut_by_a_failure_is_shown_and_not_glued_to_the_next_answer(tmp_path):
    """A run that fails in the middle of an answer (the session log on a full disk) must not leave its text in the
    renderer: it was shown nowhere, and the next answer printed it again as its own beginning."""
    app, out = quiet_app(tmp_path)

    async def failing():
        yield {"type": "text_delta", "text": "the first reply, cut off"}
        raise OSError(27, "File too large")

    async def next_one():
        yield {"type": "text_delta", "text": "the second reply"}
        yield {"type": "done", "reason": "answer"}

    with pytest.raises(OSError):
        await app._turn(failing())
    assert "the first reply, cut off" in out.getvalue()
    out.truncate(0)
    out.seek(0)
    await app._turn(next_one())
    assert "the second reply" in out.getvalue() and "first reply" not in out.getvalue(), out.getvalue()


async def test_after_a_stopped_question_and_retry_the_lines_of_the_commands_say_what_ran(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo x > host.txt"), {"content": "written"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x1b")
    await term.wait_for("/retry asks again")
    await input_line(term)
    term.send("/retry\r")
    await shown_again(term, "y = yes", 2)
    term.send("y\r")
    await term.wait_for("written", timeout=30)
    assert "● run_host echo x > host.txt  ✔" in term.text(), term.text()


async def test_an_approved_host_command_shows_that_it_runs_and_a_stop_says_it_was_cut(mock_server, tmp_path, launch):
    """An approved host command can run for minutes (a deployment): the screen must show that it runs, and a stop
    must leave its line as stopped."""
    srv = await mock_server([call("run_host", command="sleep 30; touch host.txt"), {"content": "slept"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("hello\r")
    await term.wait_for("y = yes")
    term.send("y\r")
    await term.wait_for("run_host sleep 30; touch host.txt …")
    term.send("\x1b")
    await term.wait_for("cancelled")
    await input_line(term)
    assert "● run_host sleep 30; touch host.txt  ■ stopped" in term.text(), term.text()


async def test_a_failure_in_the_turn_of_an_approval_asked_again_at_start_does_not_end_the_program(mock_server, tmp_path,
                                                                                                  launch):
    """`vigil -c` into a session that waited for an approval asks it at once; a failure in that turn (here the
    session log on a full disk) must be one line like in any other turn, not the end of the program."""
    srv = await mock_server([call("run_host", command="echo x > host.txt")])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.process.kill()                                 # vigil ends at the question
    term.process.wait()
    srv.script = [{"content": "a long answer " + "x" * 300_000}, {"content": "still here"}]
    term = launch(srv.url, "-c", prefix=("prlimit", "--fsize=250000"))
    await term.wait_for("y = yes")
    term.send("y\r")
    await term.wait_for("internal error", timeout=30)
    await input_line(term)
    assert term.process.poll() is None, term.text()


# ---- signals while vigil ends

SLOW_SSH = '''#!/usr/bin/env python3
import pathlib, signal, socket, sys, time
told = pathlib.Path(sys.argv[0]).with_name("told")
signal.signal(signal.SIGTERM, lambda *_: told.write_text("TERM"))     # an ssh that takes its time to end
args, socks = sys.argv[1:], []
for i, a in enumerate(args):
    if a == "-L":
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", int(args[i + 1].split(":")[1])))
        s.listen()
        socks.append(s)
pathlib.Path(sys.argv[0]).with_name("pid").write_text(str(__import__("os").getpid()))
while True:
    time.sleep(0.1)
'''


async def test_a_signal_while_vigil_ends_shows_no_traceback(launch, tmp_path):
    """SIGTERM or SIGHUP while vigil is ending (here: waiting for its ssh tunnel to close) ended it with a Python
    traceback on the terminal."""
    from tests.test_remote import free_port
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ssh").write_text(SLOW_SSH)
    (fake / "ssh").chmod(0o755)
    env = environment(tmp_path, PATH=f"{fake}:{os.environ['PATH']}")
    term = launch(f"http://127.0.0.1:{free_port()}/v1", "--set", "remote=box",
                  "--set", f"embed_url=http://127.0.0.1:{free_port()}/v1", env=env)
    try:
        await input_line(term, timeout=40)
        term.send("/quit\r")
        for _ in range(400):
            if (fake / "told").exists():
                break
            await asyncio.sleep(0.05)
        os.kill(term.process.pid, signal.SIGTERM)
        await term.wait_exit(30)
        assert "Traceback" not in term.raw, term.text()
        assert termios.tcgetattr(term._master)[3] & termios.ICANON, "the program left its terminal in raw mode"
    finally:
        with contextlib.suppress(OSError, ValueError):
            os.kill(int((fake / "pid").read_text()), signal.SIGKILL)


async def test_compact_after_a_stopped_question_says_how_to_get_the_question_back(mock_server, launch):
    srv = await mock_server([call("run_host", command="echo x > host.txt")])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x1b")
    await term.wait_for("/retry asks again")
    await input_line(term)
    term.send("/compact\r")
    await term.wait_for("not compacted")
    await input_line(term)
    assert "/retry" in term.text().split("not compacted")[-1], term.text()     # the question is gone from the screen


async def test_an_approval_answered_after_continue_shows_its_command_on_the_result_line(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo x > host.txt")])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.process.kill()
    term.process.wait()
    srv.script = [{"content": "written"}]
    term = launch(srv.url, "-c")
    await term.wait_for("y = yes")
    term.send("y\r")
    await term.wait_for("written", timeout=30)
    assert "● run_host echo x > host.txt  ✔" in term.text() and "{}" not in term.text(), term.text()
