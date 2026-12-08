"""Stability of the terminal program's input: keys typed ahead, Esc, Ctrl-C and signals in every state, commands that
wait for something, and what a resumed session shows. Each test comes from a bug hunt and failed before its fix.

Tests wait for a condition that shows the program reached a state, with a generous bound, and never assert on time."""
import asyncio
import codecs
import fcntl
import json
import os
import pty
import re
import shutil
import signal
import struct
import subprocess
import sys
import termios
from pathlib import Path

import pyte
import pytest

from tests.conftest import DOWN
from tests.ptyterm import PtyTerminal
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
PASTE = "\x1b[200~{}\x1b[201~"          # what a terminal sends for a paste in bracketed paste mode
RULE = "─" * 20
INPUT_LINE = re.compile(r"─ \S+ · \S+ ──$", re.M)     # the rule above the input line: only there while it waits for keys
LONG = "Please audit the following configuration carefully. " * 120        # about 2,000 tokens


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


class ControllingTerminal(PtyTerminal):
    """The pseudo-terminal is the program's controlling terminal, as in a terminal window: Ctrl-C typed while the
    terminal is not in raw mode reaches the program as SIGINT."""

    def __init__(self, argv, env, cwd, columns=120, rows=40):
        self.screen = pyte.Screen(columns, rows)
        self._stream = pyte.Stream(self.screen)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.raw = ""
        self._master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        self.process = subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave, env=env, cwd=cwd,
                                        start_new_session=True, preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        os.close(slave)
        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(self._master, self._read)


def environment(tmp_path, **extra):
    env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
           "TERM": "xterm-256color", **extra}
    env.pop("NO_COLOR", None)
    return env


@pytest.fixture
def launch(tmp_path):
    """Start vigil in a terminal window (its controlling terminal) against a model server URL."""
    terminals = []
    (tmp_path / "ws").mkdir(exist_ok=True)

    def start(url, *extra, controlling=True, env=None, columns=120, prefix=()):
        kind = ControllingTerminal if controlling else PtyTerminal
        term = kind([*prefix, sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}",
                     "--set", f"embed_url={DOWN}", *extra], env or environment(tmp_path), str(tmp_path), columns=columns)
        terminals.append(term)
        return term

    yield start
    for term in terminals:
        term.close()


def _input_line_shown(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(INPUT_LINE.search(text)) and bool(lines) and "ctx " in lines[-1]      # the rule and the status bar


async def input_line(term, timeout=20.0):
    """Wait until the input line is back (drawn whole, with its status bar, by a prompt started after the test last
    typed) and reads keys."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not (term.prompt_since_sent() and _input_line_shown(term.text())):
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"the input line did not come back:\n{term.text()}")
        await asyncio.sleep(0.05)


async def requests_reach(srv, count, timeout=20.0):
    for _ in range(int(timeout / 0.05)):
        if len(srv.requests) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"the model server got {len(srv.requests)} requests, not {count}")


async def shown_again(term, needle, count, timeout=30.0):
    """Wait until `needle` is on the screen `count` times."""
    for _ in range(int(timeout / 0.05)):
        if term.text().count(needle) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{needle!r} is not on the screen {count} times:\n{term.text()}")


def after(term, marker):
    """The screen below the last `marker`."""
    return term.text().split(marker)[-1]


# ---- keys typed before a question never answer it

async def test_keys_typed_ahead_with_the_request_do_not_answer_the_approval_question(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo hi > host.txt"), {"content": "done it"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("check the host\ry\r")                    # keys that arrive in one read, before any question was shown
    await term.wait_for("y = yes")
    await asyncio.sleep(0.5)
    assert "done it" not in term.text() and not (tmp_path / "ws" / "host.txt").exists()
    term.send("n\r")                                    # the question is still open: this answer counts
    await term.wait_for("done it")
    assert not (tmp_path / "ws" / "host.txt").exists()


async def test_keys_typed_at_the_first_approval_do_not_answer_the_second(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo one > one.txt"), call("run_host", command="echo two > two.txt"),
                             {"content": "done it"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("check the host\r")
    await term.wait_for("echo one > one.txt")
    await term.wait_for("y = yes")
    term.send("y\ry\r")                                 # the second y was typed before the second question existed
    await term.wait_for("echo two > two.txt")
    await asyncio.sleep(0.5)
    assert (tmp_path / "ws" / "one.txt").exists() and "done it" not in term.text()
    assert not (tmp_path / "ws" / "two.txt").exists()
    term.send("n\r")
    await term.wait_for("done it")
    assert not (tmp_path / "ws" / "two.txt").exists()


async def test_keys_typed_ahead_with_slash_trust_do_not_answer_its_question(mock_server, tmp_path, launch):
    srv = await mock_server([])
    (tmp_path / "ws" / "AGENTS.md").write_text("Never push to main.\n")
    term = launch(srv.url)
    await input_line(term)
    term.send("/trust\ry\r")
    await term.wait_for("= trust as instructions for this workspace")
    await asyncio.sleep(0.5)
    assert "loaded from the next session" not in term.text()
    term.send("n\r")
    await term.wait_for("not trusted")
    term.send("/quit\r")
    assert await term.wait_exit() == 0
    assert not (tmp_path / "state" / "trust.json").exists() or "AGENTS.md" not in (tmp_path / "state" / "trust.json").read_text()


# ---- what the input line takes

async def test_a_byte_that_is_not_utf8_does_not_end_the_program(mock_server, launch):
    srv = await mock_server([{"content": "ok answer"}])
    term = launch(srv.url)
    await input_line(term)
    os.write(term._master, b"caf\xe9 menu\r")              # e.g. a terminal or an ssh client set to Latin-1
    await term.wait_for("ok answer")
    assert term.process.poll() is None, term.text()
    assert srv.requests[0]["messages"][-1]["content"] == "caf\ufffd menu"
    await input_line(term)
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_a_full_disk_when_the_input_history_is_saved_shows_no_traceback(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}])
    limit = 2 * 1024 * 1024
    (tmp_path / "state").mkdir(mode=0o700)
    (tmp_path / "state" / "history").write_bytes(b"#" * limit)          # the history file reached the limit
    term = launch(srv.url, controlling=False, prefix=("prlimit", f"--fsize={limit}", "--"))
    await input_line(term)
    term.send("hello\r")
    await term.wait_for("first answer")
    assert "Traceback" not in term.raw and "Press ENTER" not in term.raw
    assert "could not save" in term.text()
    await input_line(term)
    term.send("again\r")
    await term.wait_for("second answer")
    assert term.text().count("could not save") == 1                       # said once, not at every request


async def test_enter_typed_while_the_program_starts_sends_the_request(tmp_path, launch):
    term = launch(DOWN, controlling=False)
    term.send("hello\r")                                            # typed at once, before the prompt is there
    await term.wait_for("model server is not reachable", timeout=30)
    await input_line(term)
    term.send("/quit\r")
    assert await term.wait_exit() == 0


# ---- Esc, Ctrl-C and SIGINT stop what waits

@pytest.fixture
async def bad_server():
    from tests.badserver import BadServer
    servers = []

    async def start(script):
        srv = BadServer(script)
        await srv.start()
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        await srv.drop_all()
        await srv.stop()


def running(marker: str) -> list[int]:
    """Processes whose command line holds the marker (a marker unique to this test run)."""
    found = []
    for p in Path("/proc").iterdir():
        try:
            if p.name.isdigit() and marker.encode() in (p / "cmdline").read_bytes().replace(b"\0", b" "):
                found.append(int(p.name))
        except OSError:
            pass
    return found


async def test_ctrl_c_stops_a_compact_that_waits_for_the_model(mock_server, launch):
    srv = await mock_server([{"content": "a"}, {"content": "b"}, {"content": "SUMMARY", "delay": 120}])
    term = launch(srv.url, "--set", "context_tokens=8000", "--set", "max_tokens=1000")
    await input_line(term)
    term.send(PASTE.format("x " * 4000) + "\r")
    await term.wait_for("\na\n")
    await input_line(term)
    term.send("two\r")
    await term.wait_for("\nb\n")
    await input_line(term)
    term.send("/compact\r")
    await term.wait_for("summarising")
    await requests_reach(srv, 3)
    term.send("\x03")
    await term.wait_for("not compacted", timeout=30)
    await input_line(term)
    assert "0K/8K" in after(term, "summarising")


async def test_ctrl_c_stops_a_slash_compact_that_waits_for_the_model(mock_server, launch):
    srv = await mock_server([{"content": "first answer " * 300}, {"content": "second"}, {"content": "SUMMARY", "delay": 120}])
    term = launch(srv.url, "--set", "context_tokens=8192", "--set", "max_tokens=1000")
    await input_line(term)
    term.send("x " * 3000 + "\r")
    await term.wait_for("first answer")
    await input_line(term)
    term.send("two\r")
    await term.wait_for("second")
    await input_line(term)
    term.send("/compact\r")
    await requests_reach(srv, 3)
    term.send("\x03")
    await term.wait_for("not compacted", timeout=30)
    await input_line(term)
    term.send("/context\r")
    await term.wait_for("4 messages", timeout=30)
    for _ in range(200):
        if srv.dropped == 1:
            break
        await asyncio.sleep(0.05)
    assert srv.dropped == 1                                  # the summary request was given up


async def test_compact_on_a_server_that_stays_silent_can_be_stopped(bad_server, launch):
    srv = await bad_server([{"content": "A" * 6000}, {"content": "short"}, {"hang": True}])
    term = launch(srv.url, "--set", "context_tokens=8192", "--set", "max_tokens=1000", controlling=False)
    await input_line(term)
    term.send("one\r")
    await term.wait_for("AAAA")
    await input_line(term)
    term.send("two\r")
    await term.wait_for("short")
    await input_line(term)
    term.send("/compact\r")
    await term.wait_for("summarising")
    await requests_reach(srv, 3)
    term.send("\x1b")
    await term.wait_for("not compacted", timeout=30)


async def test_a_slow_compact_can_be_stopped_with_esc_or_ctrl_c(mock_server, launch):
    srv = await mock_server([{"content": "All checked."}, {"content": "a summary", "delay": 120},
                             {"content": "a summary", "delay": 120}])
    term = launch(srv.url, "--set", "context_tokens=8000", "--set", "max_tokens=1000", controlling=False)
    await input_line(term)
    term.send(LONG.strip() + "\r")
    await term.wait_for("All checked.")
    for key, asked in (("\x1b", 2), ("\x03", 3)):           # Esc stops it, and so does Ctrl-C
        await input_line(term)
        stopped = term.text().count("not compacted")
        term.send("/compact\r")
        await requests_reach(srv, asked)
        term.send(key)
        for _ in range(600):
            if term.text().count("not compacted") > stopped:
                break
            await asyncio.sleep(0.05)
        assert term.text().count("not compacted") > stopped, term.text()
    await input_line(term)
    term.send("/help\r")
    await term.wait_for("/effort off|high|xhigh", timeout=30)
    await input_line(term)
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_escape_stops_a_slow_compact_command(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "first answer " + "a " * 2000}, {"content": "second answer " + "b " * 2000},
                             {"content": "third answer"}, {"content": "late summary", "delay": 120}])
    term = launch(srv.url, "--set", "context_tokens=4000", "--set", "max_tokens=400", controlling=False)
    for asked, text in enumerate(("one", "two", "three"), start=1):
        await input_line(term)
        term.send(text + "\r")
        await requests_reach(srv, asked)
    await term.wait_for("third answer")
    await input_line(term)
    term.send("/compact\r")
    await term.wait_for("summarising")
    await requests_reach(srv, 4)
    term.send("\x1b")
    await term.wait_for("not compacted", timeout=30)
    await input_line(term)
    term.send("/quit\r")
    assert await term.wait_exit(timeout=30) == 0


async def test_ctrl_c_stops_a_slash_model_command_that_hangs(mock_server, tmp_path, launch):
    marker = f"sleep 91.{os.getpid()}"
    script = tmp_path / "models.sh"
    script.write_text(f"#!/bin/sh\nexec {marker}\n")
    script.chmod(0o755)
    srv = await mock_server([])
    term = launch(srv.url, "--set", f"models_command={script}")
    await input_line(term)
    term.send("/model start\r")
    await term.wait_for("asking the model servers")
    try:
        for _ in range(400):
            if running(marker):
                break
            await asyncio.sleep(0.05)
        term.send("\x03")
        await term.wait_for("stopped", timeout=30)
        await input_line(term)
        for _ in range(400):
            if not running(marker):
                break
            await asyncio.sleep(0.05)
        assert not running(marker)                       # the models command was killed with it
    finally:
        for pid in running(marker):                      # started by this test: do not leave it behind
            os.kill(pid, signal.SIGKILL)


async def test_ctrl_c_stops_a_slow_slash_model_command(mock_server, tmp_path, launch):
    marker = f"sleep 93.{os.getpid()}"
    script = tmp_path / "models.sh"
    script.write_text(f'#!/bin/sh\necho "$1: loading"\nexec {marker}\n')
    script.chmod(0o755)
    srv = await mock_server([])
    term = launch(srv.url, "--set", f"models_command={script}")
    await input_line(term)
    term.send("/model start\r")
    await term.wait_for("asking the model servers")
    try:
        for _ in range(400):
            if running(marker):
                break
            await asyncio.sleep(0.05)
        term.send("\x03")
        await input_line(term)
        term.send("/help\r")
        await term.wait_for("/effort off|high|xhigh", timeout=30)
    finally:
        for pid in running(marker):                      # started by this test: do not leave it behind
            os.kill(pid, signal.SIGKILL)


async def test_an_interrupt_signal_during_an_answer_cancels_it_like_ctrl_c(mock_server, launch):
    srv = await mock_server([{"content": "first"}, {"content": "too late", "delay": 120}])
    term = launch(srv.url)
    await input_line(term)
    term.send("one\r")
    await term.wait_for("first")
    await input_line(term)
    term.send("two\r")
    await requests_reach(srv, 2)
    os.kill(term.process.pid, signal.SIGINT)
    await term.wait_for("cancelled", timeout=30)
    for _ in range(200):
        if srv.dropped == 1:
            break
        await asyncio.sleep(0.05)
    assert srv.dropped == 1 and term.process.poll() is None


async def test_alt_enter_typed_during_an_answer_does_not_cancel_it(mock_server, launch):
    srv = await mock_server([{"content": "slow answer", "delay": 2}])
    term = launch(srv.url)
    await input_line(term)
    term.send("question\r")
    await requests_reach(srv, 1)
    term.send("and also\x1b\r")                         # Alt-Enter: the documented key for a new line
    await term.wait_for("slow answer", timeout=30)
    assert "cancelled" not in term.text()


# ---- Ctrl-C while the program starts

@pytest.mark.skipif(shutil.which("ssh") is None, reason="ssh is not installed")
async def test_ctrl_c_while_connecting_at_start_leaves_the_program(launch):
    # a host that never answers, without any network: ssh waits on a local command
    marker = f"sleep 121.{os.getpid()}"
    term = launch(DOWN, "--set", "remote=nohost", "--set", "embed_url=",
                  "--set", f"ssh_options=-F /dev/null -o ProxyCommand='{marker}'")
    try:
        await term.wait_for("connecting to nohost", timeout=30)
        await asyncio.sleep(0.5)
        term.send("\x03")
        await term.wait_exit(timeout=60)
        assert "cannot connect" not in term.text()        # it left because of Ctrl-C, not because ssh gave up
    finally:
        for pid in running(marker):                       # started by this test: do not leave it behind
            os.kill(pid, signal.SIGKILL)


async def test_ctrl_c_while_connecting_to_the_remote_machine_ends_the_program(tmp_path, launch):
    marker = f"sleep 122.{os.getpid()}"
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ssh").write_text(f"#!/bin/sh\nexec {marker}\n")          # a host that never answers
    (fake / "ssh").chmod(0o755)
    term = launch(DOWN, "--set", "remote=gpubox", env=environment(tmp_path, PATH=f"{fake}:{os.environ['PATH']}"),
                  controlling=False)                  # Ctrl-C is a key here, never SIGINT
    try:
        await term.wait_for("connecting to gpubox", timeout=30)
        term.send("\x03")
        assert await term.wait_exit(timeout=60) in (0, 1, 2, 130)
        assert "cannot connect" not in term.text()
    finally:
        for pid in running(marker):                       # started by this test: do not leave it behind
            os.kill(pid, signal.SIGKILL)


async def test_ctrl_c_while_the_program_loads_leaves_without_a_traceback(mock_server, launch):
    srv = await mock_server([])
    term = launch(srv.url)
    await asyncio.sleep(0.15)                   # while Python still imports the program
    term.send("\x03")
    await term.wait_exit(30)
    await asyncio.sleep(0.2)
    assert "Traceback" not in term.raw and "KeyboardInterrupt" not in term.raw


# ---- commands

def test_a_command_is_one_line_and_its_name_is_not_case_sensitive():
    from vigil.ui.commands import parse
    assert parse("/undo\nwhy does undo not restore my files?") is None
    assert parse("/Quit") == ("quit", "") and parse("/EFFORT high") == ("effort", "high")
    assert parse("/resume  abc ") == ("resume", "abc") and parse("/etc/passwd") is None


async def test_a_pasted_text_whose_first_line_is_a_command_is_not_run_as_that_command(mock_server, launch):
    srv = await mock_server([{"content": "first answer"}, {"content": "second"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("hello\r")
    await term.wait_for("first answer")
    await input_line(term)
    term.send(PASTE.format("/undo\nwhy does undo not restore my files?") + "\r")
    await term.wait_for("second", timeout=30)
    assert "removed the last request" not in term.text()


async def test_a_command_typed_with_a_capital_is_not_sent_to_the_model(mock_server, launch):
    srv = await mock_server([{"content": "an answer nobody asked for"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("/Quit\r")
    assert await term.wait_exit(timeout=30) == 0
    assert srv.requests == []


async def test_resume_of_the_session_that_is_open_says_so(mock_server, launch):
    srv = await mock_server([])
    term = launch(srv.url)
    await input_line(term)
    sid = re.search(r"session (\S+)", term.text())[1]
    term.send(f"/resume {sid}\r")
    await term.wait_for(f"› /resume {sid}")
    await input_line(term)
    said = after(term, f"› /resume {sid}").split(RULE)[0]
    assert said.strip(), "no word at all"


# ---- what a session shows when it is opened

async def test_resume_inside_the_program_shows_an_approval_that_was_waiting(mock_server, launch, tmp_path):
    srv = await mock_server([call("run_host", command="echo from-host > host.txt"), {"content": "done"}])
    term = launch(srv.url, controlling=False)
    await input_line(term)
    sid = re.search(r"session (\S+)", term.text())[1]
    term.send("write on the host\r")
    await term.wait_for("y = yes")
    term.process.kill()
    term.process.wait()
    term = launch(srv.url, controlling=False)
    await input_line(term)
    term.send(f"/resume {sid}\r")
    await term.wait_for("continuing session", timeout=30)
    await term.wait_for("y = yes", timeout=30)
    term.send("n\r")
    await term.wait_for("done", timeout=30)
    assert not (tmp_path / "ws" / "host.txt").exists()


async def test_a_continued_session_shows_how_full_its_context_is(mock_server, launch):
    srv = await mock_server([{"content": "first answer", "usage": {"prompt_tokens": 90000, "completion_tokens": 345}}])
    term = launch(srv.url, controlling=False)
    await input_line(term)
    term.send("a long piece of work\r")
    await term.wait_for("90K/131K")
    await input_line(term)
    term.send("/quit\r")
    await term.wait_exit()
    term = launch(srv.url, "-c", controlling=False)
    await term.wait_for("continuing", timeout=30)
    await term.wait_for("90K/131K", timeout=30)


async def test_the_context_gauge_of_a_continued_session_shows_its_size(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "first answer", "usage": {"prompt_tokens": 12000, "completion_tokens": 345}},
                             {"content": "second answer", "usage": {"prompt_tokens": 30000, "completion_tokens": 345}}])
    term = launch(srv.url, controlling=False)
    await input_line(term)
    term.send("remember this request\r")
    await term.wait_for(" 12K/131K")
    term.send("\x04")
    assert await term.wait_exit() == 0
    term = launch(srv.url, "-c", controlling=False)
    await term.wait_for("continuing", timeout=30)
    await input_line(term)
    assert " 0K/131K" not in term.text() and " 12K/131K" in term.text()
    term.send("and more\r")
    await term.wait_for(" 30K/131K")
    await input_line(term)
    term.send("/undo\r")                                 # the gauge goes back with the conversation
    await term.wait_for("removed the last request")
    await input_line(term)
    assert " 12K/131K" in term.text().splitlines()[-1], term.text()


# ---- Esc and Ctrl-C at an approval question

async def test_ctrl_c_at_an_approval_ends_the_answer_instead_of_asking_the_model_again(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo x > host.txt"), call("run", command="touch went-on"),
                             {"content": "carried on"}, {"content": "a new answer"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x03")
    await term.wait_for("/retry asks again", timeout=30)
    await input_line(term)
    assert not (tmp_path / "ws" / "host.txt").exists()
    assert len(srv.requests) == 1 and not (tmp_path / "ws" / "went-on").exists()
    srv.script = [{"content": "a new answer"}]
    term.send("something else\r")                       # the stopped question does not block the next request
    await term.wait_for("a new answer", timeout=30)
    assert not (tmp_path / "ws" / "host.txt").exists()


async def test_retry_after_a_stopped_approval_asks_it_again(mock_server, tmp_path, launch):
    srv = await mock_server([call("run_host", command="echo x > host.txt"), {"content": "written"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x1b")                                   # Esc stops as well
    await term.wait_for("/retry asks again", timeout=30)
    await input_line(term)
    term.send("/retry\r")
    await shown_again(term, "y = yes", 2)
    term.send("y\r")
    await term.wait_for("written", timeout=30)
    assert (tmp_path / "ws" / "host.txt").exists()


async def test_a_reply_with_many_host_commands_can_be_refused_without_answering_each_one(bad_server, launch):
    calls = [{"id": "", "name": "run_host", "arguments": json.dumps({"command": f"echo {i}"})} for i in range(30)]
    srv = await bad_server([{"tool_calls": calls}, {"content": "nothing ran"}])
    term = launch(srv.url, controlling=False)
    await input_line(term)
    term.send("hello\r")
    await term.wait_for("y = yes")
    term.send("\x1b")                                   # Esc: one key gets the engineer out of all thirty
    await term.wait_for("/retry asks again", timeout=30)
    await input_line(term)
    assert term.text().count("y = yes") <= 1 and "0K/131K" in term.text().splitlines()[-1], term.text()
    assert len(srv.requests) == 1


# ---- keys typed while an answer runs

async def test_keys_typed_while_an_answer_runs_are_dropped_and_never_sent(mock_server, launch):
    """The owner's ruling: no type-ahead while an answer runs, only Esc and Ctrl-C act. A line typed then (a 'y' for
    a question that did not come) must not become the next request."""
    srv = await mock_server([{"content": "first answer", "delay": 3}, {"content": "second answer"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("one\r")
    await requests_reach(srv, 1)
    term.send("y\r")                                    # typed while the server has not answered yet
    await term.wait_for("first answer", timeout=30)
    await input_line(term)
    term.send("three\r")
    await term.wait_for("second answer", timeout=30)
    assert len(srv.requests) == 2 and srv.requests[1]["messages"][-1]["content"] == "three", srv.requests[1]["messages"]


async def test_the_input_line_works_again_after_the_shell_stops_and_continues_the_program(mock_server, launch):
    srv = await mock_server([{"content": "answered"}])
    term = launch(srv.url)
    await input_line(term)
    pid = term.process.pid
    os.kill(pid, signal.SIGSTOP)                 # what Ctrl-Z or kill -TSTP does to a job
    for _ in range(200):
        if Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] == "T":
            break
        await asyncio.sleep(0.05)
    mode = termios.tcgetattr(term._master)       # an interactive shell takes the terminal back in its own (cooked) mode
    mode[3] |= termios.ECHO | termios.ICANON | termios.ISIG
    mode[0] |= termios.ICRNL
    termios.tcsetattr(term._master, termios.TCSANOW, mode)
    os.kill(pid, signal.SIGCONT)                 # fg
    for _ in range(400):                         # the program puts its terminal mode back
        if not termios.tcgetattr(term._master)[3] & termios.ICANON:
            break
        await asyncio.sleep(0.05)
    term.send("hello\r")
    await term.wait_for("answered", timeout=30)



def _stopped(pid: int) -> bool:
    return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] == "T"


async def test_a_stop_and_continue_while_the_program_ends_leaves_the_terminal_in_its_normal_mode(bad_server, launch, tmp_path):
    """After the session vigil can still wait for a thread (a lookup cancelled while the embedding server was
    silent). If the shell stops and continues it then, the terminal must stay in the normal mode it was given back."""
    from vigil.config import Config
    from tests.fakeembed import FakeEmbedServer
    from tests.test_lookup import PSS, build_index

    embed = FakeEmbedServer().start()
    try:
        build_index(Config.load(None, workspace=tmp_path, data_dir=tmp_path / "data"), {"pss.md": PSS}, embed.url)
    finally:
        embed.stop()

    async def silent(reader, writer):           # takes the request and never answers
        await reader.read()
        writer.close()
    quiet = await asyncio.start_server(silent, "127.0.0.1", 0)
    srv = await bad_server([{"tool_calls": [{"id": "", "name": "lookup", "arguments": json.dumps({"query": "hostPath"})}]}])
    term = launch(srv.url, "--set", f"data_dir={tmp_path / 'data'}",
                  "--set", f"embed_url=http://127.0.0.1:{quiet.sockets[0].getsockname()[1]}/v1")
    try:
        await input_line(term)
        term.send("which policy forbids hostPath?\r")
        await term.wait_for("lookup hostPath")
        term.send("\x1b")
        await term.wait_for("cancelled")
        await input_line(term)
        term.send("/quit\r")
        pid = term.process.pid
        for _ in range(400):                     # the session is over: the terminal is in its normal mode again
            if term.process.poll() is not None or termios.tcgetattr(term._master)[3] & termios.ICANON:
                break
            await asyncio.sleep(0.05)
        if term.process.poll() is None:          # still ending: the shell stops it and lets it go on (Ctrl-Z, fg)
            os.kill(pid, signal.SIGSTOP)
            for _ in range(200):
                if _stopped(pid):
                    break
                await asyncio.sleep(0.05)
            os.kill(pid, signal.SIGCONT)
        assert await term.wait_exit(60) == 0
        assert termios.tcgetattr(term._master)[3] & termios.ICANON, "the program left its terminal in raw mode"
    finally:
        quiet.close()

async def test_continue_picks_the_last_conversation_not_a_session_that_was_only_opened(mock_server, tmp_path):
    from vigil.config import Config
    from vigil.session import Session
    srv = await mock_server([{"content": "first answer"}])
    (tmp_path / "ws").mkdir()
    cfg = Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state", base_url=srv.url, embed_url=DOWN)
    async with Session.open(cfg) as s:
        [e async for e in s.send("the real work")]
        worked = s.id
    await asyncio.sleep(0.01)
    async with Session.open(cfg):                       # vigil started, nothing asked, closed again
        pass
    async with Session.open(cfg, continue_last=True) as s:
        assert s.id == worked and len(await s.messages()) == 2


def test_every_question_goes_through_the_line_that_drops_keys_typed_before_it():
    """A new question (a confirmation in new code) must use App._question_line, or keys typed ahead could answer it."""
    src = Path(__file__).parent.parent / "src" / "vigil"
    calls = [(path.name, line.strip()) for path in src.rglob("*.py")
             for line in path.read_text().splitlines() if "prompt_async(" in line or "input(" in line.replace("_input(", "")]
    assert sorted(calls) == sorted([
        ("app.py", "return _valid(await self._question.prompt_async(message, handle_sigint=False))"),
        ("app.py", "line = _valid(await prompt.prompt_async(handle_sigint=False)).strip()"),
        ("cli.py", 'return input(question).strip().lower() in ("y", "yes")'),      # `vigil tools install`: cli._confirmed
    ]), calls                                                                       # drops typed-ahead keys itself


async def test_a_lookup_runs_in_a_thread_that_does_not_hold_the_program_at_exit(tmp_path, monkeypatch):
    """A lookup cancelled while the embedding server is silent goes on in its thread until the embed timeout. The
    program's exit waits for the event loop's own worker threads, so the lookup must run in a daemon thread."""
    import threading

    import vigil.index.lookup as lookup
    from vigil.config import Config

    started, gate, seen = threading.Event(), threading.Event(), {}

    def slow(cfg, query, k):
        seen["daemon"] = threading.current_thread().daemon
        started.set()
        gate.wait(30)
        return "late"

    monkeypatch.setattr(lookup, "lookup_sync", slow)
    tool = lookup.make_lookup(Config.load(None, workspace=tmp_path, data_dir=tmp_path / "data", embed_url=DOWN))
    task = asyncio.ensure_future(tool.ainvoke({"query": "hostPath"}))
    try:
        for _ in range(400):
            if started.is_set():
                break
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen == {"daemon": True}
    finally:
        gate.set()
    assert await tool.ainvoke({"query": "hostPath"}) == "late"      # a lookup that finishes still gives its result
