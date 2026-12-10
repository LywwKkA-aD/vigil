import asyncio
import json
import stat
import time

import pytest

from tests.mockserver import MockServer
from vigil.config import Config
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
USAGE1 = {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59}
USAGE2 = {"prompt_tokens": 80, "completion_tokens": 5, "total_tokens": 85}


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


def config(tmp_path, url, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=url, **kw)


async def collect(stream):
    return [e async for e in stream]


def kinds(events):
    return [e["type"] for e in events if not e["type"].endswith("_delta")]


def log_records(cfg, session_id):
    return [json.loads(line) for line in (cfg.state_dir / "sessions" / f"{session_id}.jsonl").read_text().splitlines()]


async def test_events_of_a_run_arrive_in_order_and_are_in_the_log(mock_server, tmp_path):
    srv = await mock_server([{**call("run", command="echo hi"), "reasoning": "let me run it", "usage": USAGE1},
                             {"content": "All done here.", "reasoning": "fine", "usage": USAGE2}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
        sid = s.id
    assert kinds(events) == ["usage", "tool_call", "tool_result", "usage", "answer", "done"]
    assert events[-2] == {"type": "answer", "text": "All done here."}
    assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "All done here."
    assert "".join(e["text"] for e in events if e["type"] == "thinking_delta") == "let me run itfine"
    tool_call, tool_result = events[kinds_index(events, "tool_call")], events[kinds_index(events, "tool_result")]
    assert (tool_call["name"], tool_call["args"]) == ("run", {"command": "echo hi"})
    assert tool_result["id"] == tool_call["id"] and "hi" in tool_result["text"] and tool_result["ok"] is True
    usage = [e for e in events if e["type"] == "usage"]
    assert (usage[0]["prompt_tokens"], usage[0]["completion_tokens"]) == (50, 9) and usage[1]["prompt_tokens"] == 80
    assert usage[0]["first_token_s"] >= 0 and usage[0]["tok_per_s"] > 0
    assert [u["finish"] for u in usage] == ["tool_calls", "stop"]          # how the server ended each reply, for a later look
    assert events[-1] == {"type": "done", "reason": "answer"}
    log = log_records(cfg, sid)
    assert [r["type"] for r in log] == ["session", "user", "thinking", "usage", "tool_call", "tool_result", "thinking", "text", "usage", "answer", "done"]
    assert log[1]["text"] == "go" and log[7]["text"] == "All done here." and all("ts" in r for r in log)


def kinds_index(events, kind):
    return next(i for i, e in enumerate(events) if e["type"] == kind)


async def test_reopened_session_sees_the_earlier_conversation(mock_server, tmp_path):
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        sid = s.id
    async with Session.open(cfg, continue_last=True) as s:
        assert s.id == sid
        assert [m.content for m in await s.messages()] == ["one", "first answer"]
        await collect(s.send("two"))
    assert [m["content"] for m in srv.requests[1]["messages"][1:]] == ["one", "first answer", "two"]
    async with Session.open(cfg) as fresh:
        assert fresh.id != sid and await fresh.messages() == []
    async with Session.open(cfg, session_id=sid) as s:
        assert len(await s.messages()) == 4


async def test_continue_last_only_picks_a_session_of_the_same_workspace(mock_server, tmp_path):
    srv = await mock_server([{"content": "a"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        sid = s.id
    other = tmp_path / "other"
    other.mkdir()
    cfg2 = Config.load(None, workspace=other, state_dir=cfg.state_dir, base_url=srv.url)
    async with Session.open(cfg2, continue_last=True) as s:
        assert s.id != sid


async def test_undo_removes_the_last_exchange(mock_server, tmp_path):
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}, {"content": "third answer"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        assert await s.undo() is True
        assert [m.content for m in await s.messages()] == ["one", "first answer"]
        await collect(s.send("two, differently"))
        assert [m["content"] for m in srv.requests[2]["messages"][1:]] == ["one", "first answer", "two, differently"]
        assert await s.undo() and await s.undo()
        assert await s.messages() == [] and await s.undo() is False


async def test_retry_asks_the_last_request_again(mock_server, tmp_path):
    srv = await mock_server([{"content": "first try"}, {"content": "second try"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("question"))
        events = await collect(s.retry())
        assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "second try"
        assert [m.content for m in await s.messages()] == ["question", "second try"]


async def test_pending_approval_survives_close_and_reopen(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="echo from-host > host.txt"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
        assert kinds(events)[-2:] == ["approval_request", "done"] and events[-1]["reason"] == "approval"
        request = events[-2]
        assert request["name"] == "run_host" and request["args"] == {"command": "echo from-host > host.txt"}
    async with Session.open(cfg, continue_last=True) as s:
        pending = await s.pending()
        assert [(p["id"], p["args"]) for p in pending] == [(request["id"], request["args"])]
        events = await collect(s.resume({request["id"]: {"type": "approve"}}))
        assert kinds(events) == ["tool_result", "usage", "answer", "done"] and (cfg.workspace / "host.txt").exists()
        assert await s.pending() == []


async def test_allowing_a_command_for_the_session_stops_the_questions(mock_server, tmp_path):
    cmd = "echo x >> host.txt"
    srv = await mock_server([call("run_host", command=cmd), call("run_host", command=cmd), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
        request = events[-2]
        s.allow_command(cmd)
        events = await collect(s.resume({request["id"]: {"type": "approve"}}))
        assert events[-1] == {"type": "done", "reason": "answer"}
        assert (cfg.workspace / "host.txt").read_text() == "x\nx\n"


async def test_model_server_down_gives_one_plain_error_and_retry_continues(tmp_path):
    probe = MockServer([])
    await probe.start()
    url, port = probe.url, int(probe.url.split(":")[2].split("/")[0])
    await probe.stop()
    async with Session.open(config(tmp_path, url)) as s:
        events = await collect(s.send("hello"))
        assert events == [{"type": "error", "text": f"model server is not reachable at {url}; check that it is running"},
                          {"type": "done", "reason": "error"}]
        srv = MockServer([{"content": "back again"}], port=port)
        await srv.start()
        try:
            events = await collect(s.retry())
            assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "back again"
            assert [m.content for m in await s.messages()] == ["hello", "back again"]
        finally:
            await srv.stop()


async def test_server_error_reply_is_reported_with_its_text(mock_server, tmp_path):
    srv = await mock_server([{"status": 400, "error": "request exceeds the context window"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("hello"))
        assert kinds(events) == ["error", "done"] and "request exceeds the context window" in events[0]["text"]


async def test_cancel_stops_a_running_answer_and_the_session_stays_usable(mock_server, tmp_path):
    srv = await mock_server([{"content": "too late", "delay": 20}, {"content": "quick"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        started = time.monotonic()

        async def stop_once_asked():
            while not srv.requests:
                await asyncio.sleep(0.02)
            s.cancel()

        stopper = asyncio.create_task(stop_once_asked())
        events = await collect(s.send("slow one"))
        await stopper
        assert time.monotonic() - started < 5 and events[-1] == {"type": "done", "reason": "cancelled"}
        await asyncio.sleep(0.2)
        assert srv.dropped == 1                       # the request was really closed, so the server can stop generating
        events = await collect(s.send("fast one"))
        assert "".join(e["text"] for e in events if e["type"] == "text_delta") == "quick"


async def test_state_files_are_private(mock_server, tmp_path):
    srv = await mock_server([{"content": "a"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        sid = s.id
    mode = lambda p: stat.S_IMODE(p.stat().st_mode)
    assert mode(cfg.state_dir) == 0o700 and mode(cfg.state_dir / "sessions") == 0o700
    assert mode(cfg.state_dir / "sessions" / f"{sid}.jsonl") == 0o600
    for f in cfg.state_dir.glob("checkpoints.sqlite*"):
        assert mode(f) == 0o600


async def test_undo_with_an_approval_pending_drops_the_request(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="echo x > host.txt"), {"content": "fresh start"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("go"))
        assert len(await s.pending()) == 1
        assert await s.undo() is True
        assert await s.pending() == [] and await s.messages() == []
        events = await collect(s.send("something else"))
        assert events[-1] == {"type": "done", "reason": "answer"} and not (cfg.workspace / "host.txt").exists()
        assert [m["content"] for m in srv.requests[1]["messages"][1:]] == ["something else"]


async def test_session_id_cannot_point_outside_the_sessions_directory(tmp_path):
    with pytest.raises(ValueError):
        async with Session.open(config(tmp_path, "http://127.0.0.1:1/v1"), session_id="../../etc/passwd"):
            pass


async def test_reconfigure_changes_the_next_request_and_keeps_the_conversation(mock_server, tmp_path):
    srv = await mock_server([{"content": "first"}, {"content": "second"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("one"))
        s.reconfigure(reasoning_effort="xhigh")
        await collect(s.send("two"))
        assert (srv.requests[0]["reasoning_effort"], srv.requests[1]["reasoning_effort"]) == ("high", "xhigh")
        assert [m["content"] for m in srv.requests[1]["messages"][1:]] == ["one", "first", "two"]
        with pytest.raises(ValueError):
            s.reconfigure(reasoning_effort="low")
        assert s.cfg.reasoning_effort == "xhigh"


async def test_sessions_of_the_workspace_are_listed_newest_first(mock_server, tmp_path):
    srv = await mock_server([{"content": "a"}, {"content": "b"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg, session_id="first-one") as s:
        await collect(s.send("the first request\nwith a second line"))
    await asyncio.sleep(0.02)
    async with Session.open(cfg, session_id="second-one") as s:
        await collect(s.send("the second request"))
    listed = Session.listing(cfg)
    assert [(x["id"], x["first_request"]) for x in listed] == [("second-one", "the second request"), ("first-one", "the first request")]
    assert all(x["started"] for x in listed)


def well_formed(messages):
    """Every tool call of an assistant message is answered by a tool message before the next user or assistant turn."""
    waiting: set[str] = set()
    for m in messages:
        if m["role"] == "tool":
            waiting.discard(m["tool_call_id"])
            continue
        if waiting:
            return False
        waiting = {c["id"] for c in m.get("tool_calls") or []}
    return not waiting


async def test_cancel_during_a_command_leaves_a_history_the_model_server_accepts(mock_server, tmp_path):
    srv = await mock_server([call("run", command="touch started; sleep 3"), {"content": "moving on"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        stopper = asyncio.create_task(cancel_when(s, cfg.workspace / "started"))
        events = await collect(s.send("start the long command"))
        await stopper
        assert events[-1] == {"type": "done", "reason": "cancelled"} and kinds(events)[-2] == "tool_call"
        events = await collect(s.send("never mind, something else"))
        assert kinds(events) == ["usage", "answer", "done"] and events[-1] == {"type": "done", "reason": "answer"}
        sent = srv.requests[1]["messages"]
        assert well_formed(sent) and [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "user"]


async def test_a_new_request_while_an_approval_waits_drops_that_call_cleanly(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="echo x > host.txt"), {"content": "fine"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("go"))
        events = await collect(s.send("forget that, just say fine"))
        assert events[-1] == {"type": "done", "reason": "answer"} and await s.pending() == []
        assert well_formed(srv.requests[1]["messages"]) and not (cfg.workspace / "host.txt").exists()


async def test_cancel_kills_an_approved_host_command_and_closing_does_not_wait_for_it(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="touch started; sleep 4; touch late")])
    cfg = config(tmp_path, srv.url)
    began = time.monotonic()
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
        request = next(e for e in events if e["type"] == "approval_request")

        async def stop_once_running():
            while not (cfg.workspace / "started").exists():
                await asyncio.sleep(0.02)
            s.cancel()

        stopper = asyncio.create_task(stop_once_running())
        events = await collect(s.resume({request["id"]: {"type": "approve"}}))
        await stopper
        assert events[-1] == {"type": "done", "reason": "cancelled"}
    assert time.monotonic() - began < 3
    await asyncio.sleep(4.2 - (time.monotonic() - began))
    assert not (cfg.workspace / "late").exists()


async def test_answer_cut_off_by_max_tokens_is_reported_not_passed_off_as_complete(mock_server, tmp_path):
    srv = await mock_server([{"content": "The first half of", "reasoning": "long thinking", "finish_reason": "length"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("explain"))
    # what there is still counts as the answer (the headless run prints it), but the run is reported as stopped
    assert kinds(events) == ["usage", "notice", "answer", "done"] and events[-1]["reason"] == "stopped"
    assert "max_tokens" in events[-3]["text"] and events[-2]["text"] == "The first half of" and len(srv.requests) == 1


async def test_reaching_the_step_limit_is_a_notice_not_an_answer(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo 1"), call("run", command="echo 2"), call("run", command="echo 3")])
    async with Session.open(config(tmp_path, srv.url, run_limit=2)) as s:
        events = await collect(s.send("loop"))
    assert events[-1] == {"type": "done", "reason": "stopped"}
    assert "limit" in next(e for e in events if e["type"] == "notice")["text"].lower()
    assert not [e for e in events if e["type"] == "text_delta"]


async def test_repeated_broken_tool_calls_end_in_a_notice(mock_server, tmp_path):
    broken = {"tool_calls": [{"id": "b", "name": "run", "arguments": '{"command": "ec'}]}
    srv = await mock_server([broken, broken, broken])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("go"))
    assert events[-1]["reason"] == "stopped" and "broken tool call" in [e for e in events if e["type"] == "notice"][-1]["text"]


async def cancel_when(session, path):
    while not path.exists():
        await asyncio.sleep(0.02)
    session.cancel()


async def test_retry_after_cancelling_a_command_runs_it_once_more_and_the_first_copy_is_gone(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo start >> m; sleep 1; echo end >> m"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        stopper = asyncio.create_task(cancel_when(s, cfg.workspace / "m"))
        events = await collect(s.send("go"))
        await stopper
        assert events[-1]["reason"] == "cancelled"
        events = await collect(s.retry())
        assert events[-1] == {"type": "done", "reason": "answer"}
        await asyncio.sleep(1.2)
        assert (cfg.workspace / "m").read_text() == "start\nstart\nend\n"


async def test_retry_with_an_approval_waiting_asks_for_it_again(mock_server, tmp_path):
    srv = await mock_server([call("run_host", command="touch started; sleep 1; touch finished"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
        request = next(e for e in events if e["type"] == "approval_request")
        stopper = asyncio.create_task(cancel_when(s, cfg.workspace / "started"))
        events = await collect(s.resume({request["id"]: {"type": "approve"}}))
        await stopper
        assert events[-1]["reason"] == "cancelled" and not (cfg.workspace / "finished").exists()
        events = await collect(s.retry())
        assert kinds(events) == ["approval_request", "done"] and events[-1]["reason"] == "approval"
        assert events[0]["args"] == request["args"]
        events = await collect(s.resume({events[0]["id"]: {"type": "approve"}}))
        assert events[-1] == {"type": "done", "reason": "answer"} and (cfg.workspace / "finished").exists()


async def test_old_checkpoints_are_removed_so_the_database_does_not_grow_with_every_step(mock_server, tmp_path):
    import sqlite3
    steps = [call("run", command=f"echo step {i}") for i in range(12)]
    srv = await mock_server(steps + [{"content": "first done"}, {"content": "second done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("many steps"))
        await collect(s.send("one more"))
        sid = s.id
    db = sqlite3.connect(cfg.state_dir / "checkpoints.sqlite")
    rows = db.execute("SELECT count(*) FROM checkpoints WHERE thread_id = ?", (sid,)).fetchone()[0]
    writes = db.execute("SELECT count(DISTINCT checkpoint_id) FROM writes WHERE thread_id = ?", (sid,)).fetchone()[0]
    db.close()
    assert rows <= 10 and writes <= 10
    async with Session.open(cfg, session_id=sid) as s:
        assert len(await s.messages()) == 28 and await s.undo()
        assert len(await s.messages()) == 26


async def test_a_cut_off_tool_call_is_never_run_and_the_complete_one_is(mock_server, tmp_path):
    cut = {"tool_calls": [{"id": "x", "name": "write_file", "arguments": '{"file_path": "/a.txt", "content": "hel'}], "finish_reason": "length"}
    srv = await mock_server([cut, call("write_file", file_path="/a.txt", content="hello\n"), {"content": "written"}])
    cfg = config(tmp_path, srv.url, check_ran_code=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send("write it"))
    assert events[-1] == {"type": "done", "reason": "answer"} and (cfg.workspace / "a.txt").read_text() == "hello\n"
    assert len(srv.requests) == 3 and well_formed(srv.requests[2]["messages"])
    assert json.loads(srv.requests[1]["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {}


async def test_the_same_call_id_in_two_turns_does_not_break_the_history_after_a_cancel(mock_server, tmp_path):
    dup = lambda command: {"tool_calls": [{"id": "dup", "name": "run", "arguments": json.dumps({"command": command})}]}
    srv = await mock_server([dup("echo one"), {"content": "first"}, dup("touch started; sleep 3"), {"content": "third"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        stopper = asyncio.create_task(cancel_when(s, cfg.workspace / "started"))
        await collect(s.send("two"))
        await stopper
        events = await collect(s.send("three"))
    assert [e for e in events if e["type"] in ("notice", "error")] == []
    assert events[-1] == {"type": "done", "reason": "answer"} and well_formed(srv.requests[3]["messages"])


async def test_usage_reports_how_much_of_the_prompt_came_from_the_servers_cache(mock_server, tmp_path):
    usage = {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 970}}
    srv = await mock_server([{"content": "ok", "usage": usage}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("hi"))
    assert next(e for e in events if e["type"] == "usage")["cached_tokens"] == 970


async def test_a_request_that_no_longer_fits_the_context_says_what_to_do(mock_server, tmp_path):
    overflow = ("request exceeds the context window: prompt (153031 tokens) leaves no room to answer in the context "
                "(131072); requests are never truncated")
    srv = await mock_server([{"status": 400, "error": overflow}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("hi"))
    text = next(e for e in events if e["type"] == "error")["text"]
    # the request is the whole conversation, so /compact has nothing to replace and would not help
    assert "/undo" in text and "/compact" not in text and "153031" in text


async def test_a_server_that_takes_the_request_and_stays_silent_is_not_asked_again(mock_server, tmp_path):
    srv = await mock_server([{"content": "late", "delay": 4}, {"content": "second"}])
    async with Session.open(config(tmp_path, srv.url, request_timeout=1)) as s:
        events = await collect(s.send("hi"))
    text = next(e for e in events if e["type"] == "error")["text"]
    assert len(srv.requests) == 1                       # a retry would only queue more work behind the first request
    assert "sent nothing for 1 s" in text and "/retry" in text


async def test_a_session_cannot_be_opened_twice_at_once(mock_server, tmp_path):
    srv = await mock_server([])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as first:
        with pytest.raises(ValueError, match="already open"):
            async with Session.open(cfg, first.id):
                pass
    async with Session.open(cfg, first.id) as again:     # free again once the first one is closed
        assert again.id == first.id


async def test_a_session_log_that_cannot_be_written_does_not_cost_the_answer(mock_server, tmp_path):
    # e.g. a full disk: the log is a record for the engineer, the conversation itself is in the checkpoints
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        log = s._log_path
        before = log.read_text()
        log.chmod(0o400)
        try:
            first = await collect(s.send("one"))
            second = await collect(s.send("two"))
        finally:
            log.chmod(0o600)
        assert [e["text"] for e in first + second if e["type"] == "answer"] == ["first answer", "second answer"]
        assert first[-1] == second[-1] == {"type": "done", "reason": "answer"}
        assert log.read_text() == before
        assert "session log" in s.log_problem and str(log) in s.log_problem and "Permission denied" in s.log_problem
        s.log_problem = None
        await collect(s.send("three"))                      # writable again: the log goes on, nothing to report
        assert s.log_problem is None and '"text": "three"' in log.read_text()


async def test_a_tool_result_that_is_not_valid_unicode_is_logged_and_does_not_end_the_run(mock_server, tmp_path):
    srv = await mock_server([call("run", command="printf 'caf\\351 ok\\n'"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("go"))
        s._write({"type": "note", "text": "lone \udc80 surrogate"})
        assert events[-1] == {"type": "done", "reason": "answer"} and s.log_problem is None
        assert "lone ? surrogate" in s._log_path.read_text(encoding="utf-8")


async def test_a_session_log_with_lines_that_are_not_records_does_not_break_the_listing(mock_server, tmp_path):
    srv = await mock_server([{"content": "an answer"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("the real request"))
        good = s.id
    sessions = tmp_path / "state" / "sessions"
    (sessions / "20200101-000000-aaaa.jsonl").write_text("[1, 2]\n")                 # valid JSON, not a record
    (sessions / "20200101-000001-bbbb.jsonl").write_text(
        json.dumps({"type": "session", "workspace": str(cfg.workspace)}) + '\n"a string"\nnull\n')
    listed = {entry["id"]: entry for entry in Session.listing(cfg)}
    assert listed[good]["first_request"] == "the real request"
    assert "20200101-000000-aaaa" not in listed and listed["20200101-000001-bbbb"]["first_request"] == ""


async def test_the_changes_of_the_last_request_can_be_looked_at_without_touching_anything(mock_server, tmp_path):
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "app.conf").write_text("port = 22\n")
    srv = await mock_server([call("edit_file", file_path="/app.conf", old_string="22", new_string="2222"),
                             call("write_file", file_path="/new.md", content="made\n"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        assert await s.changes() is None                                  # no request yet
        await collect(s.send("change the port"))
        found = {c.path: (c.kind, c.before, c.now) for c in await s.changes()}
        assert found == {"app.conf": ("changed", b"port = 22\n", b"port = 2222\n"), "new.md": ("made", None, b"made\n")}
        assert [step.action for step in await s.undo_plan()] == ["restore", "delete"]      # still there to undo
