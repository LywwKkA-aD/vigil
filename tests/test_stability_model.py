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


async def test_a_call_with_wrong_argument_types_next_to_a_good_call_is_told_why_and_the_history_is_not_shown_again(
        mock_server, tmp_path):
    srv = await mock_server([{"tool_calls": [{"id": "a", "name": "run", "arguments": '{"command": "echo hi"}'},
                                             {"id": "b", "name": "read_file", "arguments": '{"file_path": 5}'}]},
                             {"content": "done"}])
    [events] = await ask(config(tmp_path, srv.url), "go")
    results = {e["name"]: e for e in events if e["type"] == "tool_result"}
    assert results["run"]["ok"] and "hi" in results["run"]["text"], results
    assert "file_path" in results["read_file"]["text"] and "string" in results["read_file"]["text"], results["read_file"]
    calls = [e["id"] for e in events if e["type"] == "tool_call"]
    assert len(calls) == len(set(calls)) == 2, [e["type"] for e in events]
    assert said(events, "answer") == ["done"], events


# ---- replies that are not answers

async def test_a_reply_with_thinking_and_no_answer_is_reported(bad_server, tmp_path):
    # it is asked again twice (repair.EmptyReply); the third such reply in a row ends the run
    srv = await bad_server([{"reasoning": "let me think about the request", "content": ""}] * 3)
    [events] = await ask(config(tmp_path, srv.url), "check the firewall rules")
    assert any("without an answer" in text for text in said(events, "notice", "error")), events
    assert len(srv.requests) == 3


async def test_cli_run_with_an_empty_reply_does_not_exit_0_as_if_it_had_answered(bad_server, tmp_path, capsys):
    srv = await bad_server([{"content": ""}] * 3)
    code = await asyncio.to_thread(main, ["run", "--task", "-", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}"],
                                   "check the firewall rules")
    assert code != 0, capsys.readouterr()


async def test_a_final_reply_with_only_thinking_is_reported_and_not_passed_off_as_an_answer(mock_server, tmp_path):
    srv = await mock_server([{"content": "", "reasoning": "The answer is 42."}] * 3)
    result = await run_task(config(tmp_path, srv.url), "what is it")
    assert result["answer"] == "" and "without an answer" in result["error"] and result["model_calls"] == 3, result["events"]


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


# ---- text that cannot be written as UTF-8

async def test_a_lone_surrogate_in_tool_arguments_does_not_break_the_turn(mock_server, tmp_path):
    # the model wrote a JSON escape of half an emoji; json.loads turns it into a lone surrogate
    srv = await mock_server([{"tool_calls": [{"id": "r", "name": "run", "arguments": '{"command": "echo \\ud83d done"}'}]},
                             {"content": "ok"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = [e async for e in s.send("go")]
    assert events[-1] == {"type": "done", "reason": "answer"}


async def test_a_lone_surrogate_in_the_streamed_answer_does_not_break_the_turn(bad_server, tmp_path):
    srv = await bad_server([{"sse": [START, b'data: {"id": "x", "created": 0, "model": "m", "object": "chat.completion.chunk", '
                                           b'"choices": [{"index": 0, "delta": {"content": "half \\ud83d of it", '
                                           b'"reasoning_content": "think \\udcff"}, "finish_reason": null}]}\n\n',
                                     chunk({}, "stop"), DONE]}, {"content": "next"}])
    first, second = await ask(config(tmp_path, srv.url), "go", "and then")
    assert said(first, "answer") == ["half � of it"] and said(second, "answer") == ["next"], first


async def test_a_file_name_that_is_not_utf8_can_be_read_after_glob_listed_it(mock_server, tmp_path, launch):
    with open(os.path.join(os.fsencode(tmp_path / "ws"), b"report\xff.txt"), "wb") as f:
        f.write(b"secret finding\n")
    # glob shows the name as '/report\udcff.txt'; the model copies that into JSON, where \udcff is an escape
    read = {"tool_calls": [{"id": "c2", "name": "read_file", "arguments": '{"file_path": "/report\\udcff.txt"}'}]}
    srv = await mock_server([{"tool_calls": [{"id": "c1", "name": "glob", "arguments": json.dumps({"pattern": "*"})}]}, read,
                             {"content": "There is one file."}])
    term = launch(srv.url)
    await term.wait_for("0K/131K", timeout=60)
    term.send("what is here?\r")
    for _ in range(1200):
        if "There is one file." in term.text() or "internal error" in term.text():
            break
        await asyncio.sleep(0.05)
    screen = term.text()
    assert "internal error" not in screen and "There is one file." in screen, screen


# ---- what the engineer is told

async def test_a_server_that_breaks_off_every_reply_is_not_reported_as_unreachable(bad_server, tmp_path):
    broken = {"sse": [START, chunk({"content": "half "})], "chunked": True, "end": "break"}
    srv = await bad_server([dict(broken), dict(broken), dict(broken)])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    [error] = said(events, "error")
    assert len(srv.requests) == 3 and "not reachable" not in error, error


async def test_a_broken_chunk_in_the_stream_is_reported_as_the_model_servers_fault(bad_server, tmp_path):
    srv = await bad_server([{"sse": [START, b"data: {not json\n\n", DONE]}])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    [error] = said(events, "error")
    assert "model server" in error, error


async def test_a_byte_that_is_not_utf8_in_the_stream_is_reported_as_the_model_servers_fault(bad_server, tmp_path):
    bad = chunk({"content": "caf-"}).replace(b"caf-", b"caf\xff")
    srv = await bad_server([{"sse": [START, bad, chunk({}, "stop"), DONE]}])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    [error] = said(events, "error")
    assert "model server" in error and "Error:" not in error, error


async def test_a_reply_that_is_not_a_stream_is_reported_as_the_model_servers_fault(bad_server, tmp_path):
    body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "plain"}, "finish_reason": "stop"}]}).encode()
    srv = await bad_server([{"raw": b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                                    b"Connection: close\r\n\r\n%s" % (len(body), body)}])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    [error] = said(events, "error")
    assert "model server" in error, error


# ---- a request that does not fit into the context

OVERFLOW = ("request exceeds the context window: prompt (153031 tokens) leaves no room to answer in the context "
            "(131072); requests are never truncated")


async def test_a_context_overflow_in_the_words_of_vllm_says_what_to_do(bad_server, tmp_path):
    earlier = "Earlier findings about the firewall rules and their owners. " * 120
    srv = await bad_server([{"content": earlier},
                            {"status": 400, "error": "This model's maximum context length is 131072 tokens. However, you "
                                                     "requested 140000 tokens (124000 in the messages, 16000 in the completion). "
                                                     "Please reduce the length of the messages or completion."}])
    _, events = await ask(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400), "summarise the rules", "hello")
    [error] = said(events, "error")
    assert "/compact" in error, error


async def test_a_context_overflow_in_the_words_of_sglang_says_what_to_do(bad_server, tmp_path):
    earlier = "Earlier findings about the firewall rules and their owners. " * 120
    srv = await bad_server([{"content": earlier},
                            {"status": 400, "error": "The input (140000 tokens) is longer than the model's context length "
                                                     "(131072 tokens)."}])
    _, events = await ask(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400), "summarise the rules", "hello")
    [error] = said(events, "error")
    assert "/compact" in error, error


async def test_a_message_too_large_for_the_context_is_not_answered_with_advice_that_cannot_help(mock_server, tmp_path):
    srv = await mock_server([{"status": 400, "error": OVERFLOW}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = [e async for e in s.send("log:\n" + "2026-12-07 10.0.0.1 GET /x 200\n" * 5000)]
        text = next(e for e in events if e["type"] == "error")["text"]
        assert await s.compact() is None                    # there is nothing older to replace
    assert "/compact" not in text and "/undo" in text, text


# ---- how the stream is put together

async def test_two_calls_that_share_an_index_but_not_an_id_are_two_calls_not_one_glued_call(bad_server, tmp_path):
    def piece(id_, path):
        return chunk({"tool_calls": [{"index": 0, "id": id_, "type": "function",
                                      "function": {"name": "ls", "arguments": json.dumps({"path": path})}}]})
    srv = await bad_server([{"sse": [START, piece("a", "/"), piece("b", "/tmp"), chunk({}, "tool_calls"), DONE]},
                            {"content": "listed"}])
    [events] = await ask(config(tmp_path, srv.url), "list two folders")
    calls = [e for e in events if e["type"] == "tool_call"]
    assert [(c["name"], c["args"]) for c in calls] == [("ls", {"path": "/"}), ("ls", {"path": "/tmp"})]


async def test_a_call_streamed_in_pieces_that_each_repeat_its_id_stays_one_call(bad_server, tmp_path):
    def piece(**function):
        return chunk({"tool_calls": [{"index": 0, "id": "same", "type": "function", "function": function}]})
    srv = await bad_server([{"sse": [START, piece(name="ls", arguments='{"pa'), piece(arguments='th": "/"}'),
                                     chunk({}, "tool_calls"), DONE]}, {"content": "listed"}])
    [events] = await ask(config(tmp_path, srv.url), "list the folder")
    calls = [e for e in events if e["type"] == "tool_call"]
    assert [(c["name"], c["args"]) for c in calls] == [("ls", {"path": "/"})]


async def test_usage_the_server_repeats_on_every_chunk_is_not_added_up(bad_server, tmp_path):
    # running totals on each chunk (vLLM / SGLang continuous usage stats); the last one is the count of the request
    def counted(delta, n, finish=None):
        return chunk(delta, finish, usage={"prompt_tokens": 30000, "completion_tokens": n, "total_tokens": 30000 + n})
    pieces = [counted({"role": "assistant", "content": None}, 0), *(counted({"content": c}, i + 1) for i, c in enumerate("hello")),
              counted({}, 5, "stop"), DONE]
    srv = await bad_server([{"sse": pieces}])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    [used] = [e for e in events if e["type"] == "usage"]
    assert (used["prompt_tokens"], used["completion_tokens"]) == (30000, 5), used


# ---- the last step of a run

async def test_tool_call_markup_written_on_the_last_step_is_not_given_as_the_answer(mock_server, tmp_path):
    markup = '<tool_call>{"name": "run", "arguments": {"command": "echo hi"}}</tool_call>'
    srv = await mock_server([call("run", command="echo 1"), call("run", command="echo 2"), {"content": markup}, {"content": markup}])
    result = await run_task(config(tmp_path, srv.url, run_limit=3, check_ran_code=False), "go")
    assert "<tool_call>" not in result["answer"] and result["error"], result["answer"]


# ---- thinking under the newer field name

async def test_thinking_sent_in_the_reasoning_field_is_kept(bad_server, tmp_path):
    srv = await bad_server([{"sse": [START, chunk({"reasoning": "check the rules first"}), chunk({"content": "done"}),
                                     chunk({}, "stop"), DONE]}])
    [events] = await ask(config(tmp_path, srv.url), "hello")
    assert "".join(said(events, "thinking_delta")) == "check the rules first", events
