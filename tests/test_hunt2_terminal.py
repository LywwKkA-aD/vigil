"""Stability of the terminal program's life cycle, second hunt: job control, signals and hand-over moments. Each
test failed before its fix. Tests wait for a condition with a generous bound, never on time."""
import asyncio
import json
import os
import signal
import sys
import termios
from pathlib import Path

import pytest

from tests.badserver import DONE, chunk, usage
from tests.conftest import DOWN
from tests.test_stability_ui_input import (ControllingTerminal, bad_server, call, environment, input_line,  # noqa: F401
                                           launch, requests_reach, shown_again)
from vigil.sandbox import sandbox_available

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
