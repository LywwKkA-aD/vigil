"""Stability of the tools, the sandbox and approvals as the engineer meets them: each test names a behaviour that once
failed and is right now."""
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import DOWN
from tests.ptyterm import PtyTerminal
from vigil.config import Config
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def call(name, id=None, **args):
    return {"tool_calls": [{"id": id or f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


def calls(*pairs):
    return {"tool_calls": [{"id": f"id{i}", "name": name, "arguments": json.dumps(args)} for i, (name, args) in enumerate(pairs)]}


def config(tmp_path, url, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=url, **kw)


async def answer_all(session, stream, decision):
    """Run a turn to its end, answering every approval with `decision`; returns all events."""
    events = []
    while True:
        batch = [e async for e in stream]
        events += batch
        waiting = [e for e in batch if e["type"] == "approval_request"]
        if not waiting:
            return events
        stream = session.resume({e["id"]: decision for e in waiting})


def _env(tmp_path, **extra):
    env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "VIGIL_DATA_DIR": str(tmp_path / "data"),
           "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "TERM": "xterm-256color"}
    env.pop("NO_COLOR", None)
    for key, value in extra.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def _fake(folder: Path, name: str, body: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / name
    program.write_text("#!/bin/sh\n" + body)
    program.chmod(0o755)
    return folder


async def vigil(tmp_path, *argv, env=None, cwd=None, url=DOWN):
    """The program as the engineer starts it; the model and embedding URLs never point at a real server."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={url}", "--set", f"embed_url={DOWN}", *argv,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env or _env(tmp_path),
        cwd=cwd or tmp_path)
    out, err = await asyncio.wait_for(process.communicate(), 120)
    return process.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


@pytest.fixture
def launch(tmp_path):
    terminals = []
    (tmp_path / "ws").mkdir(exist_ok=True)

    def start(url, *extra, env=None):
        term = PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}",
                            "--set", f"embed_url={DOWN}", *extra], env or _env(tmp_path), str(tmp_path))
        terminals.append(term)
        return term

    yield start
    for term in terminals:
        term.close()


async def until(condition, timeout=30.0):
    """Wait for a condition with a generous bound; a loaded machine may be slow."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


# ---- approvals

async def test_a_command_the_engineer_rejected_does_not_run_because_its_twin_was_always_allowed(mock_server, tmp_path, launch):
    command = "echo ran >> count.txt"
    srv = await mock_server([calls(("run_host", {"command": command}), ("run_host", {"command": command})), {"content": "finished"}])
    term = launch(srv.url)
    await term.wait_for("0K/131K", timeout=60)
    term.send("append twice\r")
    await term.wait_for("y = yes", timeout=60)
    term.send("a\r")
    assert await until(lambda: term.text().count("y = yes") == 2 or "finished" in term.text())
    term.send("n\r")
    await term.wait_for("finished", timeout=60)
    assert (tmp_path / "ws" / "count.txt").read_text() == "ran\n"         # the second copy was answered "n"
    term.send("/quit\r")
    assert await term.wait_exit(timeout=60) == 0


async def test_an_allow_given_while_one_reply_is_asked_about_applies_to_later_replies_only(mock_server, tmp_path):
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from vigil.agent import build_agent
    command = "echo ran >> count.txt"
    srv = await mock_server([calls(("run_host", {"command": command}), ("run_host", {"command": command})),
                             call("run_host", id="later", command=command), {"content": "finished"}])
    cfg = config(tmp_path, srv.url)
    allow: set = set()
    agent = build_agent(cfg, InMemorySaver(), session_allow=allow)
    thread = {"configurable": {"thread_id": "t"}}
    out = await agent.ainvoke({"messages": [HumanMessage("append twice")]}, thread)
    first, second = out["__interrupt__"]
    allow.add((command, str(cfg.workspace)))                 # "a" to the first question
    out = await agent.ainvoke(Command(resume={first.id: {"type": "approve"}, second.id: {"type": "reject"}}), thread)
    assert "__interrupt__" not in out and out["messages"][-1].content == "finished"
    assert (cfg.workspace / "count.txt").read_text() == "ran\nran\n"     # the first copy and the later reply's call
