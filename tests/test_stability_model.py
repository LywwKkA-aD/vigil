"""Stability of the model client and the run's events: what a misbehaving server or a careless model reply does to a
run. Each test names the behaviour the engineer meets; tests/badserver.py plays a server that misbehaves."""
import asyncio
import json
import os
import sys

import pytest

from tests.badserver import DONE, BadServer, chunk
from tests.ptyterm import PtyTerminal
from vigil.cli import main
from vigil.config import Config
from vigil.headless import run_task
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
START = chunk({"role": "assistant", "content": None})


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


@pytest.fixture
async def bad_server():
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


@pytest.fixture
def launch(tmp_path):
    terminals = []
    (tmp_path / "ws").mkdir(exist_ok=True)

    def start(url, *extra):
        env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
               "TERM": "xterm-256color"}
        env.pop("NO_COLOR", None)
        term = PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", *extra],
                           env, str(tmp_path))
        terminals.append(term)
        return term

    yield start
    for term in terminals:
        term.close()


def config(tmp_path, url, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=url, **kw)


async def ask(cfg, *texts):
    """Each request in one session; the events of each."""
    out = []
    async with Session.open(cfg) as s:
        for text in texts:
            out.append([e async for e in (s.retry() if text == "/retry" else s.send(text))])
    return out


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


def said(events, *kinds):
    return [e["text"] for e in events if e["type"] in kinds]


# ---- tool calls the server should not have sent

async def test_a_host_command_sent_as_a_list_goes_back_to_the_model_and_the_run_goes_on(bad_server, tmp_path):
    srv = await bad_server([call("run_host", command=["ls", "-la"]), {"content": "ok"}, {"content": "ok"}])
    first, again = await ask(config(tmp_path, srv.url), "list the files", "/retry")
    assert not said(first, "error"), said(first, "error")
    assert not said(again, "error"), said(again, "error")


async def test_a_host_command_written_as_a_list_goes_back_to_the_model_instead_of_ending_the_turn(mock_server, tmp_path):
    srv = await mock_server([{"tool_calls": [{"id": "h", "name": "run_host", "arguments": '{"command": ["ls", "-la"]}'}]},
                             {"content": "I will write it as one string"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await answer_all(s, s.send("list the files on the host"), {"type": "reject", "message": "no"})
    assert not [e for e in events if e["type"] == "error"], [e for e in events if e["type"] == "error"]
    assert events[-1] == {"type": "done", "reason": "answer"}


# ---- replies that are not answers

async def test_a_reply_with_thinking_and_no_answer_is_reported(bad_server, tmp_path):
    srv = await bad_server([{"reasoning": "let me think about the request", "content": ""}])
    [events] = await ask(config(tmp_path, srv.url), "check the firewall rules")
    assert said(events, "notice", "error"), [e["type"] for e in events]


async def test_cli_run_with_an_empty_reply_does_not_exit_0_as_if_it_had_answered(bad_server, tmp_path, capsys):
    srv = await bad_server([{"content": ""}])
    code = await asyncio.to_thread(main, ["run", "--task", "-", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}"],
                                   "check the firewall rules")
    assert code != 0, capsys.readouterr()


async def test_a_final_reply_with_only_thinking_is_reported_and_not_passed_off_as_an_answer(mock_server, tmp_path):
    srv = await mock_server([{"content": "", "reasoning": "The answer is 42."}])
    result = await run_task(config(tmp_path, srv.url), "what is it")
    assert result["answer"] == "" and result["error"], result["events"]


async def test_a_reply_the_server_aborted_is_not_passed_off_as_the_answer(bad_server, tmp_path):
    # Adapted: like a reply cut off at max_tokens, the text stays visible as the reply, but the run says it is incomplete.
    srv = await bad_server([{"sse": [START, chunk({"content": "Delete the old keys with"}), chunk({}, "abort"), DONE]}])
    [events] = await ask(config(tmp_path, srv.url), "how do I rotate the keys?")
    assert said(events, "notice", "error") and events[-1] == {"type": "done", "reason": "stopped"}, events


async def test_a_stream_that_ends_without_finish_reason_is_not_passed_off_as_the_answer(bad_server, tmp_path):
    srv = await bad_server([{"sse": [START, chunk({"content": "Delete the old keys with"})]}])   # no finish, no [DONE]
    [events] = await ask(config(tmp_path, srv.url), "how do I rotate the keys?")
    assert said(events, "notice", "error") and events[-1] == {"type": "done", "reason": "stopped"}, events


async def test_tool_calls_of_a_reply_the_server_aborted_are_not_run(bad_server, tmp_path):
    marker = tmp_path / "ws" / "ran.txt"
    piece = chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function",
                                   "function": {"name": "run", "arguments": json.dumps({"command": f"touch {marker}"})}}]})
    srv = await bad_server([{"sse": [START, piece, chunk({}, "abort"), DONE]}, {"content": "I will try again later"}])
    [events] = await ask(config(tmp_path, srv.url), "make the file")
    assert not marker.exists()
    [result] = [e for e in events if e["type"] == "tool_result"]
    assert not result["ok"] and "broke off" in result["text"], result
