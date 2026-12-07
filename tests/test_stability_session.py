"""Stability of sessions over a working day: /undo and /retry after a compaction or a stop, results that finished
before a cancel, the step budget across an approval, compaction that keeps failing, the remote tunnel and a damaged
checkpoint database. Each test was first seen failing; it stays as a guard."""
import asyncio
import json
import os
import sys

import pytest

from tests.ptyterm import PtyTerminal
from tests.test_session import call, collect, config
from vigil.compact import SUMMARY as SUMMARY_KEY
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
LONG = "Please audit the following configuration carefully. " * 120        # about 2,000 tokens
LOUD = "python3 -c \"print('x' * 4000)\""
OVER = {"prompt_tokens": 3100, "completion_tokens": 50}                    # above 75 % of a 4000-token context
SUMMARY = "REQUEST: the earlier question was answered; then two steps. DONE: both steps ran."


def small(tmp_path, url, **kw):
    return config(tmp_path, url, context_tokens=4000, max_tokens=400, check_ran_code=False, **kw)


async def compacted_run(mock_server, tmp_path, *more):
    """An earlier exchange, then a run long enough that its own request is replaced by the summary."""
    srv = await mock_server([{"content": "earlier answer"}, call("run", command=LOUD), {**call("run", command=LOUD), "usage": OVER},
                             {"content": SUMMARY}, {"content": "all done"}, *more])
    return srv, small(tmp_path, srv.url)


# ---- /undo and /retry after a compaction


async def test_undo_after_a_compaction_does_not_throw_away_the_summary(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo checked"), {"content": "All checked."},
                             {"content": "REQUEST:\naudit\nDONE:\nnone\nFILES:\nnone\nFACTS:\nnone\nFAILED:\nnone\nOPEN:\nnone"}])
    cfg = config(tmp_path, srv.url, context_tokens=8000, max_tokens=1000)
    async with Session.open(cfg) as s:
        await collect(s.send(LONG))
        assert (await s.compact()) is not None
        before = await s.messages()
        assert before[0].additional_kwargs.get("vigil_summary")
        await s.undo()
        after = await s.messages()
    assert any(m.additional_kwargs.get("vigil_summary") for m in after), [m.type for m in after]


async def test_undo_after_a_compacted_run_does_not_wipe_the_earlier_requests(mock_server, tmp_path):
    srv, cfg = await compacted_run(mock_server, tmp_path)
    async with Session.open(cfg) as s:
        await collect(s.send("earlier question"))
        await collect(s.send("please do the two steps"))
        done = await s.undo()
        left = await s.messages()
    # either undo says it cannot separate the last request from the summary, or what the summary held of the
    # earlier work survives
    assert not done or any(m.additional_kwargs.get(SUMMARY_KEY) for m in left), [str(m.content)[:40] for m in left]


async def test_retry_after_a_compaction_does_not_send_the_summary_as_the_engineers_request(mock_server, tmp_path):
    summary = "REQUEST:\naudit\nDONE:\nnone\nFILES:\nnone\nFACTS:\nnone\nFAILED:\nnone\nOPEN:\nnone"
    srv = await mock_server([call("run", command="echo checked"), {"content": "All checked."}, {"content": summary},
                             {"content": "Checked again."}])
    cfg = config(tmp_path, srv.url, context_tokens=8000, max_tokens=1000)
    async with Session.open(cfg) as s:
        await collect(s.send(LONG))
        assert (await s.compact()) is not None
        await collect(s.retry())
    sent = [m for m in srv.requests[-1]["messages"] if m["role"] == "user"]
    assert not any("was replaced by the summary below" in str(m["content"]) for m in sent[-1:]), sent[-1]["content"][:200]


def test_a_second_summary_keeps_the_request_that_the_first_one_kept():
    from langchain_core.messages import AIMessage, HumanMessage

    from vigil.compact import REQUEST, latest_request
    first = HumanMessage("summary one", additional_kwargs={SUMMARY_KEY: True, REQUEST: "please do the two steps"})
    assert latest_request([HumanMessage("older"), first, AIMessage("step")]) == "please do the two steps"
    assert latest_request([first, HumanMessage("newer"), AIMessage("step")]) == "newer"
    assert latest_request([HumanMessage("summary", additional_kwargs={SUMMARY_KEY: True}), AIMessage("x")]) is None


async def test_retry_after_a_run_whose_request_was_compacted_asks_the_engineers_request_again(mock_server, tmp_path):
    srv, cfg = await compacted_run(mock_server, tmp_path, {"content": "again"})
    async with Session.open(cfg) as s:
        await collect(s.send("earlier question"))
        events = await collect(s.send("please do the two steps"))
        assert [e for e in events if e["type"] == "compaction" and "file" in e]
        await collect(s.retry())
    asked = srv.requests[-1]["messages"][-1]["content"]
    assert asked == "please do the two steps", asked[:120]


# ---- /retry after a run that stopped at its step limit


async def test_retry_after_the_step_limit_continues_the_work_instead_of_starting_over(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo step 1"), call("run", command="echo step 2"), call("run", command="echo step 3"),
                             {"content": "continuing from step 3"}])
    cfg = config(tmp_path, srv.url, run_limit=2, check_ran_code=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send("a long task"))
        assert events[-1] == {"type": "done", "reason": "stopped"}
        await collect(s.retry())                          # /help: "continue a stopped answer"
    sent = [m.get("content") or "" for m in srv.requests[-1]["messages"]]
    assert any("step 1" in str(c) for c in sent), "the work done before the stop was thrown away"


async def test_retry_after_the_step_limit_continues_the_run_and_keeps_its_steps(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo found > a.txt"), call("run", command="echo 2"),
                             call("run", command="echo 3"), call("run", command="echo 4"), {"content": "answer"}])
    async with Session.open(config(tmp_path, srv.url, run_limit=3, check_ran_code=False)) as s:
        events = await collect(s.send("investigate"))
        assert events[-1] == {"type": "done", "reason": "stopped"}
        await collect(s.retry())
        kinds = [m.type for m in await s.messages()]
    assert kinds.count("tool") >= 2, kinds                      # the steps of the stopped run are still there
