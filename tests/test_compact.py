import stat

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.test_session import call, collect, config
from vigil.compact import split
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
SUMMARY = "The engineer asked for X. Done so far: created a.txt. Open: nothing."


def roles(request):
    return [m["role"] for m in request["messages"]]


def well_formed(request):
    """Every tool result follows the assistant message that asked for it."""
    asked = set()
    for m in request["messages"]:
        if m["role"] == "assistant":
            asked |= {c["id"] for c in m.get("tool_calls") or []}
        elif m["role"] == "tool" and m["tool_call_id"] not in asked:
            return False
    return True


async def test_compact_replaces_the_older_part_with_a_summary_and_saves_the_full_text(mock_server, tmp_path):
    srv = await mock_server([{"content": "first answer " + "a" * 4000}, {"content": "second answer " + "b" * 4000},
                             {"content": "third answer"}, {"content": SUMMARY}, {"content": "after"}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    async with Session.open(cfg) as s:
        for text in ("first request", "second request", "third request"):
            await collect(s.send(text))
        done = await s.compact()
        assert done and done["file"].startswith("/.vigil/history/")
        asked = srv.requests[3]["messages"]
        assert "first request" in asked[-1]["content"] and "second answer" in asked[-1]["content"] and "tools" not in srv.requests[3]
        messages = await s.messages()
        assert SUMMARY in messages[0].content and done["file"] in messages[0].content
        assert [m.content for m in messages[1:]] == ["third request", "third answer"]
        saved = cfg.state_dir / "artifacts" / s.id / "history" / done["file"].rsplit("/", 1)[1]
        assert "a" * 4000 in saved.read_text() and stat.S_IMODE(saved.stat().st_mode) == 0o600
        await collect(s.send("go on"))
    last = srv.requests[4]["messages"]
    assert roles(srv.requests[4]) == ["system", "user", "user", "assistant", "user"] and SUMMARY in last[1]["content"]


async def test_nothing_is_compacted_when_the_conversation_is_short(mock_server, tmp_path):
    srv = await mock_server([{"content": "hello"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("hi"))
        assert await s.compact() is None and len(await s.messages()) == 2
    assert len(srv.requests) == 1


async def test_a_failed_summary_leaves_the_conversation_as_it_was(mock_server, tmp_path):
    srv = await mock_server([{"content": "x" * 6000}, {"content": "y"}, {"status": 500, "error": "boom"}])
    async with Session.open(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        with pytest.raises(RuntimeError, match="summary"):
            await s.compact()
        assert [m.content[:3] for m in await s.messages()] == ["one", "xxx", "two", "y"]


async def test_a_long_run_is_compacted_by_itself_before_the_context_overflows(mock_server, tmp_path):
    big = {"prompt_tokens": 3100, "completion_tokens": 50}                  # above 75 % of 4000
    loud = "python3 -c \"print('x' * 4000)\""
    srv = await mock_server([call("run", command=loud), {**call("run", command=loud), "usage": big},
                             {"content": SUMMARY}, {"content": "all done"}])
    async with Session.open(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400, check_ran_code=False)) as s:
        events = await collect(s.send("please do the two steps, and do not touch /etc"))
        messages = await s.messages()
    marks = [e for e in events if e["type"] == "compaction"]
    assert len(marks) == 1 and marks[0]["file"].startswith("/.vigil/history/") and marks[0]["after"] < marks[0]["before"]
    assert SUMMARY not in "".join(e["text"] for e in events if e["type"] == "text_delta")
    assert events[-1] == {"type": "done", "reason": "answer"} and messages[-1].content == "all done"
    final = srv.requests[3]
    assert well_formed(final) and SUMMARY in final["messages"][1]["content"]
    assert "please do the two steps, and do not touch /etc" in final["messages"][1]["content"]        # the request, word for word
    assert len(final["messages"]) < len(srv.requests[1]["messages"]) + 2


def test_the_kept_part_never_starts_with_a_tool_result_and_something_is_always_evicted():
    ai = AIMessage("", tool_calls=[{"id": "1", "name": "run", "args": {}}])
    history = [HumanMessage("q" * 300), ai, ToolMessage("r" * 3000, tool_call_id="1"), AIMessage("answer"),
               HumanMessage("next"), ai, ToolMessage("s" * 300, tool_call_id="1")]
    assert split(history, keep_tokens=150) == 3          # as much of the end as fits
    assert split(history, keep_tokens=105) == 5          # the tool result alone would fit, but not without its call
    assert split(history, keep_tokens=10) == 5           # the last step is kept even when it is over the budget
    assert split(history[:2], keep_tokens=10_000) is None


def test_output_full_of_numbers_is_counted_as_the_many_tokens_it_is():
    from vigil.compact import _size
    numbers = "\n".join(str(i) for i in range(1, 2501))                # measured on the real model: about 10,000 tokens
    assert _size(ToolMessage(numbers, tool_call_id="1")) >= 8000
    prose = "The quick brown fox jumps over the lazy dog. " * 100       # about 1,000 tokens
    assert 900 <= _size(ToolMessage(prose, tool_call_id="1")) <= 1700


def test_a_part_too_small_to_be_worth_a_summary_is_not_replaced():
    ai = AIMessage("", tool_calls=[{"id": "1", "name": "run", "args": {}}])
    history = [HumanMessage("a short request"), ai, ToolMessage("r" * 30_000, tool_call_id="1")]
    assert split(history, keep_tokens=500) is None        # only the request could be replaced: a summary would be longer


def test_thinking_that_is_sent_back_counts_in_the_size_and_the_estimate():
    from vigil.compact import _size, estimate
    plain = AIMessage("", tool_calls=[{"id": "1", "name": "run", "args": {}}])
    thought = plain.model_copy(update={"additional_kwargs": {"reasoning_content": "I weigh the options. " * 300}})
    assert _size(thought) >= _size(plain) + 1500
    assert _size(thought, thinking=False) == _size(plain)                  # send_thinking = off: it is not sent
    history = [HumanMessage("go"), thought, ToolMessage("ok", tool_call_id="1")]
    assert estimate(history) >= 1500 and estimate(history, thinking=False) < 100


def thought(text: str, n: int, **kw) -> AIMessage:
    return AIMessage(text, id=f"ai-{n}", additional_kwargs={"reasoning_content": "t" * 3000},
                     tool_calls=[{"id": f"c{n}", "name": "ls", "args": {}}],
                     usage_metadata={"input_tokens": 100 * n, "output_tokens": 50, "total_tokens": 100 * n + 50}, **kw)


def test_the_thinking_trim_drops_the_oldest_thinking_first_and_keeps_the_last_two():
    from vigil.compact import _size, trim_thinking
    history = [HumanMessage("go", id="h")]
    for n in range(1, 6):
        history += [thought("", n), ToolMessage("ok", tool_call_id=f"c{n}", id=f"t{n}")]
    total = sum(_size(m) for m in history)                          # about 5 x 1000 tokens of thinking
    update, dropped = trim_thinking(history, target=total - 1500)   # two replies' thinking has to go
    assert dropped == 2 and {m.id for m in update} == {"ai-1", "ai-2", "ai-3", "ai-4", "ai-5"}
    by_id = {m.id: m for m in update}
    assert [bool(by_id[f"ai-{n}"].additional_kwargs.get("reasoning_content")) for n in range(1, 6)] == [False, False, True, True, True]
    assert all(m.usage_metadata is None for m in update)            # the server's counts describe the old requests
    assert trim_thinking(history, target=total - 4000) is None      # the last two keep theirs, so this cannot be reached


async def test_near_the_context_limit_old_thinking_is_dropped_in_one_batch_without_a_summary(mock_server, tmp_path):
    big = {"prompt_tokens": 6100, "completion_tokens": 50}                  # above 75 % of 8000
    step = lambda: {**call("ls", path="/"), "reasoning": "r" * 4500}       # about 1500 tokens of thinking each
    srv = await mock_server([step(), step(), {**step(), "usage": big}, {"content": "all done"}])
    async with Session.open(config(tmp_path, srv.url, context_tokens=8000, max_tokens=400, check_ran_code=False)) as s:
        events = await collect(s.send("go"))
    trims = [e for e in events if e["type"] == "thinking_trim"]
    assert len(srv.requests) == 4 and not [e for e in events if e["type"] == "compaction"]
    assert len(trims) == 1 and trims[0]["replies"] == 1 and trims[0]["after"] <= 4000 < 6000 <= trims[0]["before"]
    sent = [m.get("reasoning_content") for m in srv.requests[3]["messages"] if m["role"] == "assistant"]
    assert sent == [None, "r" * 4500, "r" * 4500]
    assert events[-1] == {"type": "done", "reason": "answer"}
