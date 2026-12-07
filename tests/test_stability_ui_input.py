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


async def input_line(term, timeout=20.0):
    """Wait until the input line is back and reads keys."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not INPUT_LINE.search(term.text()):
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"the input line did not come back:\n{term.text()}")
        await asyncio.sleep(0.05)


async def requests_reach(srv, count, timeout=20.0):
    for _ in range(int(timeout / 0.05)):
        if len(srv.requests) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"the model server got {len(srv.requests)} requests, not {count}")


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
