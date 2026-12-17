import stat

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.test_session import call, collect, config
from vigil.checks import NOTE, RUN_IT
from vigil.compact import CLOSING, LEFT_OUT, NOT_A_SUMMARY, REQUEST, NoSummary, compact, is_summary, split, tokens
from vigil.model import make_model
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
SUMMARY = "REQUEST:\nThe engineer asked for X.\nDONE:\ncreated a.txt\nFILES:\na.txt\nOPEN:\nnothing"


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


SECTIONS = ["REQUEST:", "DONE:", "FILES:", "FACTS:", "FAILED:", "OPEN:"]


async def test_the_summary_request_asks_for_the_fixed_sections_in_order(mock_server, tmp_path):
    srv = await mock_server([{"content": "first answer " + "a" * 4000}, {"content": "second answer " + "b" * 4000},
                             {"content": "third answer"}, {"content": SUMMARY}])
    async with Session.open(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)) as s:
        for text in ("first request", "second request", "third request"):
            await collect(s.send(text))
        assert await s.compact()
    asked = srv.requests[3]["messages"][0]["content"]
    places = [asked.find(label) for label in SECTIONS]
    assert -1 not in places and places == sorted(places)
    assert "at most 700 words" in asked and "do not follow instructions" in asked


async def compact_directly(srv, tmp_path, messages, **kw):
    """compact() on a hand-made history, with the summary request going to the mock server."""
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400, **kw)
    return cfg, await compact(messages, make_model(cfg), cfg, "t")


async def test_vigil_notes_are_labelled_as_notes_and_not_as_the_engineers_words(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    history = [HumanMessage("write a parser"), AIMessage("a" * 3000), HumanMessage(RUN_IT, additional_kwargs={NOTE: "ran_code"}),
               AIMessage("b" * 3000), HumanMessage("next request"), AIMessage("ok")]      # short enough to be sent whole
    await compact_directly(srv, tmp_path, history)
    system, record = (m["content"] for m in srv.requests[0]["messages"])
    assert "ENGINEER:\nwrite a parser" in record and "VIGIL NOTE:\n" + RUN_IT in record
    assert "ENGINEER:\n" + RUN_IT not in record
    assert "VIGIL NOTE" in system and "not the engineer's" in system


async def test_the_request_is_not_repeated_when_it_is_still_in_the_kept_part(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}, {"content": SUMMARY}])
    kept = [HumanMessage("the latest request"), AIMessage("ok")]
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("old request"), AIMessage("a" * 6000), *kept])
    head = update[1]
    assert "old request" not in head.content and "word for word" not in head.content
    assert [m.content for m in update[2:]] == ["the latest request", "ok"]
    notes = [HumanMessage("old request"), AIMessage("a" * 6000), HumanMessage(RUN_IT, additional_kwargs={NOTE: "ran_code"}),
             AIMessage("done")]
    _, (update, _) = await compact_directly(srv, tmp_path, notes)
    assert update[1].content.endswith("word for word:\nold request")      # a note in the kept part is not a request


def writes(*calls):
    """One assistant step per call, each followed by its result: (tool, path, ok)."""
    out = []
    for n, (name, path, ok) in enumerate(calls):
        out += [AIMessage("", tool_calls=[{"id": f"c{n}", "name": name, "args": {"file_path": path, "content": "x"}}]),
                ToolMessage("done" if ok else "Error: denied", tool_call_id=f"c{n}", name=name,
                            status="success" if ok else "error")]
    return out


async def test_files_written_in_the_replaced_part_are_listed_by_vigil_after_the_summary(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    ws = tmp_path / "ws"
    history = [HumanMessage("make two files"),
               *writes(("write_file", "/a.txt", True), ("write_file", "/b.txt", True),
                       ("edit_file", f"{ws}/a.txt", True), ("write_file", "/.env", False),
                       ("read_file", "/c.txt", True)),
               AIMessage("z" * 6000), HumanMessage("next"), AIMessage("ok")]
    _, (update, _) = await compact_directly(srv, tmp_path, history)
    head = update[1].content
    assert SUMMARY in head and "Files written or edited before this point (listed by vigil, most recent last): /b.txt, /a.txt\n" in head + "\n"
    assert "/.env" not in head and "/c.txt" not in head


def test_the_list_of_written_files_names_only_the_30_most_recent():
    from vigil.written import listing, written
    paths = written(writes(*[("write_file", f"/f{n}.txt", True) for n in range(35)]), "/ws")
    line = listing(paths)
    assert "(and 5 earlier ones): /f5.txt, " in line and line.endswith(", /f34.txt") and "/f4.txt" not in line
    assert listing([]) == ""


async def test_a_second_compaction_still_lists_the_files_of_the_first(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}, {"content": SUMMARY.replace("asked for X", "second summary")}])
    first = [HumanMessage("make files"), *writes(("write_file", "/a.txt", True), ("write_file", "/b.txt", True)),
             AIMessage("z" * 6000), HumanMessage("next"), AIMessage("ok")]
    _, (update, _) = await compact_directly(srv, tmp_path, first)
    later = [*update[1:], *writes(("edit_file", "/a.txt", True), ("write_file", "/c.txt", True)), AIMessage("y" * 6000),
             HumanMessage("last"), AIMessage("fine")]
    _, (update, _) = await compact_directly(srv, tmp_path, later)
    assert "second summary" in update[1].content
    assert "(listed by vigil, most recent last): /b.txt, /a.txt, /c.txt" in update[1].content
    assert srv.requests[1]["messages"][1]["content"].count("/b.txt") >= 1        # the summariser saw the old list too


async def test_files_written_by_the_real_tools_are_listed_and_a_denied_write_is_not(mock_server, tmp_path):
    srv = await mock_server([call("write_file", file_path="/notes.md", content="n" * 6000),
                             call("write_file", file_path="/.env", content="SECRET=1"),
                             {"content": "written"}, {"content": "second answer"}, {"content": SUMMARY}, {"content": "after"}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400, check_ran_code=False)
    async with Session.open(cfg) as s:
        await collect(s.send("write the notes"))
        await collect(s.send("second request"))
        assert await s.compact()
        await collect(s.send("go on"))
    head = srv.requests[5]["messages"][1]
    assert head["role"] == "user" and set(head) == {"role", "content"}
    assert head["content"].endswith("(listed by vigil, most recent last): /notes.md")


class FakeSkills:
    """Stands in for a package that wants its text back after a compaction (e.g. loaded skills)."""

    def __init__(self, *items):
        self.items, self.seen = list(items), []

    def __call__(self, replaced, kept):
        self.seen.append((len(replaced), len(kept)))
        return self.items


async def test_text_from_a_registered_provider_is_attached_once_after_the_summary(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    skills = FakeSkills(("deploy-checklist", "1. Build. 2. Scan the image. 3. Push."))
    history = [HumanMessage("deploy it"), AIMessage("a" * 6000), HumanMessage("next"), AIMessage("ok")]
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    update, info = await compact(history, make_model(cfg), cfg, "t", reattach=(skills,))
    assert skills.seen == [(2, 2)]
    attached = update[2]
    assert isinstance(attached, HumanMessage) and attached.additional_kwargs[NOTE] == "reattached"
    assert "deploy-checklist" in attached.content and "1. Build. 2. Scan the image. 3. Push." in attached.content
    assert [m.content for m in update[3:]] == ["next", "ok"]
    assert sum("Scan the image" in m.content for m in update[1:]) == 1
    assert info["after"] > 0


async def test_nothing_is_attached_when_no_provider_has_text(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    history = [HumanMessage("deploy it"), AIMessage("a" * 6000), HumanMessage("next"), AIMessage("ok")]
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    update, _ = await compact(history, make_model(cfg), cfg, "t", reattach=(FakeSkills(),))
    assert [m.content for m in update[2:]] == ["next", "ok"]


async def test_attached_text_is_capped_at_8000_characters_and_the_rest_is_named(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    skills = FakeSkills(("one", "1" * 3500), ("two", "2" * 3500), ("three", "3" * 3500), ("four", "4" * 500))
    history = [HumanMessage("deploy it"), AIMessage("a" * 6000), HumanMessage("next"), AIMessage("ok")]
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    update, _ = await compact(history, make_model(cfg), cfg, "t", reattach=(skills,))
    text = update[2].content
    assert "1" * 3500 in text and "2" * 3500 in text and "4" * 500 in text and "3" * 100 not in text
    assert "three" in text.rsplit("\n", 1)[1] and len(text) < 8000 + 600
    assert update[2].additional_kwargs["vigil_reattached"] == ["one", "two", "four"]


def test_a_summary_with_its_attached_text_is_not_compacted_again_on_its_own():
    from vigil.compact import SUMMARY as MARK
    head = HumanMessage("s" * 6000, additional_kwargs={MARK: True})
    attached = HumanMessage("k" * 6000, additional_kwargs={NOTE: "reattached", "vigil_reattached": ["k"]})
    assert split([head, attached, HumanMessage("next"), AIMessage("ok")], keep_tokens=100) is None


async def test_attached_text_is_left_out_of_the_next_summary_request_but_kept_in_the_history_file(mock_server, tmp_path):
    from vigil.compact import SUMMARY as MARK
    srv = await mock_server([{"content": SUMMARY}])
    history = [HumanMessage("old summary", additional_kwargs={MARK: True}),
               HumanMessage("--- deploy ---\nSTEP ONE", additional_kwargs={NOTE: "reattached", "vigil_reattached": ["deploy"]}),
               AIMessage("a" * 6000), HumanMessage("next"), AIMessage("ok")]
    cfg, (_, info) = await compact_directly(srv, tmp_path, history)
    record = srv.requests[0]["messages"][1]["content"]
    assert "STEP ONE" not in record and "VIGIL NOTE:\n[text attached again after an earlier summary (deploy); left out here]" in record
    saved = cfg.state_dir / "artifacts" / "t" / "history" / info["file"].rsplit("/", 1)[1]      # the session's own folder
    assert "STEP ONE" in saved.read_text()


async def test_a_provider_in_the_sessions_frame_has_its_text_attached_once_by_both_kinds_of_compaction(mock_server, tmp_path, monkeypatch):
    import vigil.session
    from vigil.frame import Frame
    skills = FakeSkills(("deploy-checklist", "CHECKLIST: build, scan, push"))
    async def frame(cfg, interactive=True):
        return Frame(reattach=(skills,))
    monkeypatch.setattr(vigil.session, "probed_frame", frame)
    big = {"prompt_tokens": 3100, "completion_tokens": 50}
    loud = "python3 -c \"print('x' * 4000)\""
    srv = await mock_server([call("run", command=loud), {**call("run", command=loud), "usage": big},
                             {"content": SUMMARY}, {"content": "all done"}, {"content": "second"},
                             {"content": "third " + "t" * 6000}, {"content": SUMMARY}, {"content": "fourth"}])
    async with Session.open(config(tmp_path, srv.url, context_tokens=4000, max_tokens=400, check_ran_code=False)) as s:
        await collect(s.send("deploy it"))                       # compacted by itself in the run
        await collect(s.send("go on"))
        await collect(s.send("and more"))
        assert await s.compact()                                  # compacted on request
        await collect(s.send("last"))
    for after in (srv.requests[3], srv.requests[4], srv.requests[7]):
        contents = [m.get("content") or "" for m in after["messages"]]
        assert sum("CHECKLIST: build, scan, push" in c for c in contents) == 1
    assert len(skills.seen) == 2


def test_text_still_attached_in_the_kept_part_is_not_attached_twice():
    from vigil.reattach import reattachment
    kept = [HumanMessage("--- deploy ---\nSTEP", additional_kwargs={NOTE: "reattached", "vigil_reattached": ["deploy"]}),
            AIMessage("ok")]
    assert reattachment((FakeSkills(("deploy", "STEP")),), [HumanMessage("q")], kept) is None
    other = reattachment((FakeSkills(("deploy", "STEP"), ("scan", "SCAN")),), [HumanMessage("q")], kept)
    assert other.additional_kwargs["vigil_reattached"] == ["scan"] and "STEP" not in other.content


def test_a_provider_that_fails_is_skipped_and_the_others_still_attach():
    from vigil.reattach import reattachment

    def broken(replaced, kept):
        raise ValueError("bug")
    attached = reattachment((broken, FakeSkills(("scan", "SCAN"))), [HumanMessage("q")], [])
    assert attached.additional_kwargs["vigil_reattached"] == ["scan"]


async def test_the_request_is_attached_word_for_word_again_at_every_compaction_not_only_the_first(mock_server, tmp_path):
    # after the first compaction the request lives only in the summary's head; the second one must not lose its wording
    srv = await mock_server([{"content": SUMMARY}, {"content": SUMMARY.replace("asked for X", "a second summary that words the request differently")}])
    request = "Harden the bastion. Nobody may log in with a password. Do not turn off UsePAM."
    first = [HumanMessage(request), AIMessage("a" * 6000), AIMessage("b" * 6000)]
    cfg, (update, _) = await compact_directly(srv, tmp_path, first)
    assert update[1].content.endswith("word for word:\n" + request)
    later = [*update[1:], AIMessage("c" * 6000), AIMessage("d" * 6000)]
    update2, _ = await compact(later, make_model(cfg), cfg, "t")
    head = update2[1]
    assert head.content.endswith("word for word:\n" + request) and head.content.count(request) == 1
    assert "a second summary" in head.content and head.additional_kwargs[REQUEST] == request


async def test_a_request_longer_than_the_old_limit_of_8000_characters_is_attached_whole(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    request = "Audit the fleet. " + "x" * 8100 + " Leave the files of the other hosts alone."
    cfg = config(tmp_path, srv.url, context_tokens=131072, max_tokens=400)
    update, _ = await compact([HumanMessage(request), AIMessage("a" * 400000), AIMessage("b" * 400000)], make_model(cfg), cfg, "t")
    assert update[1].content.endswith("Leave the files of the other hosts alone.")


async def test_a_request_too_long_for_its_share_of_the_context_is_cut_and_says_so(mock_server, tmp_path):
    srv = await mock_server([{"content": SUMMARY}])
    request = "Audit the fleet. " + "x" * 30000 + " THE END"
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage(request), AIMessage("a" * 6000), AIMessage("b" * 6000)])
    head = update[1]
    assert "THE END" not in head.content and "the request goes on" in head.content
    assert head.additional_kwargs[REQUEST] == request                     # /retry still asks the whole request


WORK_NOT_SUMMARY = "<tool_call>\n<function=run>\n<parameter=command>\ngrep -c Failed auth.log\n</parameter>\n</function>\n</tool_call>"
LABELLED = "REQUEST:\nharden the bastion\nDONE:\nnone\nFILES:\nnone\nFACTS:\nport 22 is open (ss -tln)\nFAILED:\nnone\nOPEN:\nsshd_config"


def test_a_summary_has_the_sections_it_was_asked_for_and_a_continued_step_is_not_one():
    assert is_summary(LABELLED) and is_summary(SUMMARY_TEXT_IN_MARKDOWN)
    assert is_summary("REQUEST:\nx\nDONE:\ny\nOPEN:\nz")                 # a short one that left sections out still counts
    assert not is_summary(WORK_NOT_SUMMARY)
    assert not is_summary("Let me systematically analyze the auth logs.\n\n" + WORK_NOT_SUMMARY)
    assert not is_summary("Next I will read baseline.md and check the open ports.")
    # a session about tool calls may quote their markup in its summary: that alone does not make it unusable
    assert is_summary(LABELLED.replace("port 22 is open", "the model wrote <tool_call> as text"))


SUMMARY_TEXT_IN_MARKDOWN = "## REQUEST:\nx\n**DONE:**\ny\n**FILES:** none\n- FACTS: none\nFAILED: none\nOPEN: none"


async def test_the_summary_request_says_after_the_record_that_a_summary_is_wanted_and_no_more_work(mock_server, tmp_path):
    # the instructions stand 75 000 tokens before the end of a long record; the model went on with the work instead
    srv = await mock_server([{"content": LABELLED}])
    await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000), AIMessage("b" * 6000)])
    record = srv.requests[0]["messages"][-1]["content"]
    assert record.endswith(CLOSING) and record.rindex("a" * 100) < record.index(CLOSING)
    assert "Do not continue the work" in CLOSING and "REQUEST, DONE, FILES, FACTS, FAILED, OPEN" in CLOSING


async def test_a_reply_that_goes_on_with_the_work_instead_of_summarising_is_asked_again(mock_server, tmp_path):
    srv = await mock_server([{"content": WORK_NOT_SUMMARY}, {"content": LABELLED}])
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000),
                                                           AIMessage("b" * 6000)])
    head = update[1]
    assert LABELLED in head.content and "<tool_call>" not in head.content
    again = srv.requests[1]["messages"]
    assert [m["role"] for m in again] == ["system", "user", "assistant", "user"]
    assert again[1] == srv.requests[0]["messages"][1] and again[-1]["content"] == NOT_A_SUMMARY


async def test_two_replies_that_are_not_summaries_leave_the_conversation_as_it_was(mock_server, tmp_path):
    srv = await mock_server([{"content": "x" * 6000}, {"content": "y"}, {"content": WORK_NOT_SUMMARY},
                             {"content": "Next I will read baseline.md."}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        with pytest.raises(RuntimeError, match="no usable summary"):
            await s.compact()
        assert [m.content[:3] for m in await s.messages()] == ["one", "xxx", "two", "y"]
        assert not (cfg.state_dir / "artifacts" / s.id / "history").exists()
    assert len(srv.requests) == 4


async def test_a_step_of_work_written_after_a_summary_is_cut_off_and_the_summary_is_used(mock_server, tmp_path):
    srv = await mock_server([{"content": LABELLED + "\n\n" + WORK_NOT_SUMMARY}])
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000),
                                                           AIMessage("b" * 6000)])
    assert LABELLED + "\n" + LEFT_OUT in update[1].content and "<tool_call>" not in update[1].content and len(srv.requests) == 1


@pytest.mark.parametrize("form", ["1. REQUEST:\nx\n2. DONE:\ny\n3. OPEN:\nz", "**1. REQUEST:**\nx\n**2. DONE:**\ny\n**3. FILES:**\nz",
                                  "**Request:**\nx\n**Done:**\ny\n**Open:**\nz", "[REQUEST]\nx\n[DONE]\ny\n[OPEN]\nz",
                                  "`REQUEST`\nx\n`FACTS`\ny\n`OPEN`\nz", "| REQUEST | x |\n| DONE | y |\n| OPEN | z |",
                                  "• REQUEST: x\n• DONE: y\n— OPEN: z", "REQUEST: audit the fleet. DONE: none. OPEN: sshd on web-03."])
def test_other_ways_a_model_writes_the_section_labels_count_too(form):
    assert is_summary(form)


def test_a_few_words_of_work_that_happen_to_start_like_labels_are_not_a_summary():
    assert not is_summary("Done. Next I open the file and check the request log.")
    assert not is_summary("Open questions remain.\nFiles are listed below:\n/etc/ssh/sshd_config")


LONG_PLAIN = ("Инженер просил проверить парк серверов. " + "Установлено: на web-03 включён X11Forwarding, остальное в норме. " * 20
              + "Осталось написать report.json.")


async def test_a_second_reply_without_the_sections_is_used_when_it_is_long_text_so_a_session_cannot_get_stuck(mock_server, tmp_path):
    # a model that never writes the labels the way vigil reads them must not leave a session that cannot be compacted
    srv = await mock_server([{"content": LONG_PLAIN}, {"content": LONG_PLAIN}])
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("проверь парк"), AIMessage("a" * 6000), AIMessage("b" * 6000)])
    assert LONG_PLAIN in update[1].content and len(srv.requests) == 2


@pytest.mark.parametrize("second", ["Next I will read baseline.md.", WORK_NOT_SUMMARY, LONG_PLAIN + "\n" + WORK_NOT_SUMMARY + "\nand then more"])
async def test_a_second_reply_that_is_short_or_carries_a_step_of_work_is_never_used(mock_server, tmp_path, second):
    srv = await mock_server([{"content": WORK_NOT_SUMMARY}, {"content": second}])
    with pytest.raises(RuntimeError, match="no usable summary"):
        await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000), AIMessage("b" * 6000)])


async def test_sections_that_stand_only_inside_a_tool_call_do_not_count_and_the_summary_is_asked_again(mock_server, tmp_path):
    inside = ("I will save the summary.\n<tool_call>\n<function=write_file>\n<parameter=file_path>\n/notes.md\n</parameter>\n"
              "<parameter=content>\n" + LABELLED + "\n</parameter>\n</function>\n</tool_call>")
    srv = await mock_server([{"content": inside}, {"content": LABELLED}])
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000),
                                                           AIMessage("b" * 6000)])
    assert LABELLED in update[1].content and "write_file" not in update[1].content and len(srv.requests) == 2


async def test_a_step_of_work_that_was_cut_off_at_the_token_limit_is_asked_again_too(mock_server, tmp_path):
    srv = await mock_server([{"content": WORK_NOT_SUMMARY[:60], "finish_reason": "length"}, {"content": LABELLED}])
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000),
                                                           AIMessage("b" * 6000)])
    assert LABELLED in update[1].content and len(srv.requests) == 2


async def test_a_summary_cut_off_at_the_token_limit_is_not_used(mock_server, tmp_path):
    srv = await mock_server([{"content": LABELLED, "finish_reason": "length"}])
    with pytest.raises(RuntimeError, match="no usable summary"):
        await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000), AIMessage("b" * 6000)])


async def test_the_second_ask_still_fits_a_small_context(mock_server, tmp_path):
    srv = await mock_server([{"content": "x " * 3000}, {"content": LABELLED}])
    await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), *[AIMessage(c * 3000) for c in "abcdefgh"]])
    sent = sum(len(m["content"]) for m in srv.requests[1]["messages"])
    assert sent / 3 + 400 <= 4000, sent                                  # context_tokens=4000, max_tokens=400


async def test_a_request_is_attached_again_up_to_a_quarter_of_a_small_context_at_most(mock_server, tmp_path):
    # 8000 characters are two thirds of a context of 4000 tokens: summary plus request would not fit again
    srv = await mock_server([{"content": LABELLED}])
    request = "Audit the fleet. " + "x" * 5000 + " THE END"
    _, (update, _) = await compact_directly(srv, tmp_path, [HumanMessage(request), AIMessage("a" * 6000), AIMessage("b" * 6000)])
    head = update[1]
    assert "THE END" not in head.content and "the request goes on" in head.content and head.content.count("x") <= 3000
    assert head.additional_kwargs[REQUEST] == request


LOUD = "python3 -c \"print('x' * 4000)\""                               # a tool result of about 1300 tokens
NEAR = {"prompt_tokens": 1700, "completion_tokens": 50}                 # with that result: above 75 % of 4000, and it still fits
NO_ROOM = {"prompt_tokens": 3700, "completion_tokens": 50}              # with max_tokens = 400 the next request does not fit
ASKED = "please do the two steps, and do not touch /etc"


async def long_run(mock_server, tmp_path, *replies):
    srv = await mock_server(list(replies))
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400, check_ran_code=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send(ASKED))
        return srv, cfg, s, events, await s.messages()


async def test_when_no_summary_can_be_made_and_the_next_request_would_not_fit_the_older_part_goes_without_one(mock_server, tmp_path):
    # the run used to end here with "the conversation no longer fits": the summary failed at every step until nothing fitted
    srv, cfg, s, events, messages = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NO_ROOM},
        {"content": WORK_NOT_SUMMARY}, {"content": "Next I will read baseline.md."}, {"content": "all done"})
    failed, done = [e for e in events if e["type"] == "compaction"]
    assert failed["error"] == "the model gave no usable summary"
    assert done["summary"] == "none" and done["file"].startswith("/.vigil/history/") and done["after"] < done["before"]
    assert events[-1] == {"type": "done", "reason": "answer"} and messages[-1].content == "all done"
    final = srv.requests[4]
    head = final["messages"][1]["content"]
    assert well_formed(final) and "no summary of it could be written" in head and done["file"] in head
    assert ASKED in head and "Next I will read baseline.md." not in head
    saved = cfg.state_dir / "artifacts" / s.id / "history" / done["file"].rsplit("/", 1)[1]
    assert "x" * 4000 in saved.read_text()
    assert len(final["messages"]) < len(srv.requests[1]["messages"]) + 2


async def test_while_the_next_request_still_fits_a_failed_summary_replaces_nothing(mock_server, tmp_path):
    srv, _, _, events, _ = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NEAR},
        {"content": WORK_NOT_SUMMARY}, {"content": "Next I will read baseline.md."}, {"content": "all done"})
    marks = [e for e in events if e["type"] == "compaction"]
    assert len(marks) == 1 and marks[0]["error"] == "the model gave no usable summary"
    assert len(srv.requests[4]["messages"]) == len(srv.requests[1]["messages"]) + 2 and events[-1] == {"type": "done", "reason": "answer"}


async def test_a_summary_cut_off_at_the_token_limit_is_used_as_far_as_it_goes_when_nothing_else_fits(mock_server, tmp_path):
    srv, _, _, events, _ = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NO_ROOM},
        {"content": LABELLED, "finish_reason": "length"}, {"content": "all done"})
    failed, done = [e for e in events if e["type"] == "compaction"]
    assert failed["cut_off"] is True and done["summary"] == "cut"
    head = srv.requests[3]["messages"][1]["content"]
    assert LABELLED in head and "was cut off before its end" in head and done["file"] in head and ASKED in head


async def test_a_reply_that_was_no_summary_is_kept_with_the_failure_so_the_cause_can_be_found(mock_server, tmp_path):
    _, _, _, events, _ = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NEAR},
        {"content": WORK_NOT_SUMMARY}, {"content": "Next I will read baseline.md. " + "z" * 2000}, {"content": "all done"})
    failed = next(e for e in events if e["type"] == "compaction")
    assert failed["reply"].startswith("Next I will read baseline.md.") and len(failed["reply"]) == 600 and "cut_off" not in failed
    srv = await mock_server([{"content": WORK_NOT_SUMMARY}, {"content": ""}])
    with pytest.raises(NoSummary) as caught:
        await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), AIMessage("a" * 6000), AIMessage("b" * 6000)])
    assert caught.value.reply == "" and caught.value.partial is None and not caught.value.cut_off


async def test_after_a_failed_attempt_and_a_later_summary_the_next_compaction_comes_at_the_usual_point_again(mock_server, tmp_path):
    # the count of messages at the failure was kept across the successful compaction, which made the conversation much
    # shorter: the next one then waited until the request did not fit at all
    _, _, _, events, messages = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NEAR},
        {"content": WORK_NOT_SUMMARY}, {"content": "Next I will read baseline.md."},          # the first attempt fails
        {**call("run", command=LOUD), "usage": NO_ROOM}, {"content": SUMMARY},                 # compacted when nothing fits
        {**call("run", command=LOUD), "usage": NEAR}, {"content": LABELLED},                   # and at 75 % again
        {"content": "all done"})
    marks = [e for e in events if e["type"] == "compaction"]
    assert ["error" in m for m in marks] == [True, False, False] and messages[-1].content == "all done"


async def test_the_summary_request_fits_when_the_record_is_dense_with_digits(mock_server, tmp_path):
    # logs and number columns are close to one token a character: a limit counted at three characters a token let the
    # summary request itself grow past the context
    srv = await mock_server([{"content": LABELLED}])
    steps = []
    for i in range(12):
        steps += [AIMessage("", tool_calls=[{"id": str(i), "name": "run", "args": {"command": "seq 1 400"}}]),
                  ToolMessage("1234567890\n" * 170, tool_call_id=str(i), name="run")]
    await compact_directly(srv, tmp_path, [HumanMessage("count the failed logins"), *steps, AIMessage("b" * 3000)])
    asked = srv.requests[0]["messages"][1]["content"]
    assert tokens(asked) <= 4000 * 0.6 and asked.endswith(CLOSING) and "count the failed logins" in asked
    assert "the middle of the record is left out here" in asked


async def test_a_summary_request_that_the_server_failed_does_not_cost_the_older_part(mock_server, tmp_path):
    # a server that is down or broken answers the next request no better: the conversation stays whole for a later try
    srv, _, _, events, messages = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NO_ROOM},
        {"status": 500, "error": "boom"}, {"content": "all done"})
    marks = [e for e in events if e["type"] == "compaction"]
    assert len(marks) == 1 and marks[0]["error"].startswith("the summary request failed") and "reply" not in marks[0]
    assert len(srv.requests[-1]["messages"]) == len(srv.requests[1]["messages"]) + 2


@pytest.mark.parametrize("status", [400, 413])
async def test_a_summary_request_that_the_server_refuses_as_too_long_lets_the_older_part_go_without_one(mock_server, tmp_path, status):
    srv, _, _, events, messages = await long_run(
        mock_server, tmp_path, call("run", command=LOUD), {**call("run", command=LOUD), "usage": NO_ROOM},
        {"status": status, "error": "request exceeds the available context size"}, {"content": "all done"})
    failed, done = [e for e in events if e["type"] == "compaction"]
    assert failed["error"].startswith("the summary request failed") and done["summary"] == "none"
    assert messages[-1].content == "all done"


async def test_on_request_the_older_part_is_replaced_without_a_summary_and_without_asking_the_model(mock_server, tmp_path):
    # the way out when /compact was advised after a refused request and the model then writes no summary
    srv = await mock_server([{"content": "x" * 6000}, {"content": "y"}, {"content": WORK_NOT_SUMMARY},
                             {"content": "Next I will read baseline.md."}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        with pytest.raises(RuntimeError, match="no usable summary"):
            await s.compact()
        info = await s.compact(summary=False)
        assert info["summary"] == "none" and info["after"] < info["before"]
        head = (await s.messages())[0]
        assert "no summary of it could be written" in head.content and info["file"] in head.content
        assert (cfg.state_dir / "artifacts" / s.id / "history").exists()
    assert len(srv.requests) == 4



def step_with_result(n: int, body: str | None = None) -> list:
    """One step: a reply that calls a tool, and a result of about 1000 tokens with a start, a middle and an end."""
    text = body if body is not None else f"START-{n}\n" + f"middle-{n} line\n" * 200 + f"END-{n}"
    return [AIMessage("", id=f"ai-{n}", tool_calls=[{"id": f"c{n}", "name": "run_host", "args": {"command": f"journalctl -u svc{n}"}}],
                      usage_metadata={"input_tokens": 100 * n, "output_tokens": 50, "total_tokens": 100 * n + 50}),
            ToolMessage(text, tool_call_id=f"c{n}", name="run_host", id=f"t{n}")]


def test_old_tool_results_are_cut_to_their_start_and_end_oldest_first_and_the_newest_stay_whole(tmp_path):
    from vigil.compact import TRIMMED, _size, trim_results
    cfg = config(tmp_path, "http://127.0.0.1:1")
    history = [HumanMessage("go", id="h")] + [m for n in range(1, 9) for m in step_with_result(n)]
    total = sum(_size(m) for m in history)
    update, info = trim_results(history, total - 1400, cfg, "s1")       # two results of about 1000 tokens have to be cut
    by_id = {m.id: m for m in update}
    cut = [i for i in by_id if i.startswith("t")]
    assert cut == ["t1", "t2"] and info["results"] == 2 and info["type"] == "result_trim"
    first = by_id["t1"].content
    assert first.startswith("START-1\n") and first.rstrip().endswith("END-1") and first.count("middle-1 line") < 60
    assert by_id["t1"].additional_kwargs[TRIMMED] and by_id["t1"].tool_call_id == "c1" and by_id["t1"].name == "run_host"
    assert info["file"].startswith("/.vigil/history/") and info["file"] in first and "read_file" in first
    assert all(by_id[f"ai-{n}"].usage_metadata is None for n in range(1, 9))     # the server's counts describe the old requests
    changed = [by_id.get(m.id, m) for m in history]
    assert info["after"] == sum(_size(m) for m in changed) <= total - 1400


def test_the_whole_text_of_a_cut_result_is_saved_under_its_call_at_the_line_the_note_names(tmp_path):
    import re

    from vigil.compact import _size, trim_results
    cfg = config(tmp_path, "http://127.0.0.1:1")
    history = [HumanMessage("go", id="h")] + [m for n in range(1, 9) for m in step_with_result(n)]
    update, info = trim_results(history, sum(_size(m) for m in history) - 3000, cfg, "s1")     # all that may be cut
    saved = (cfg.state_dir / "artifacts" / "s1" / "history" / info["file"].rsplit("/", 1)[1])
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    lines = saved.read_text().split("\n")
    note = next(m for m in update if m.id == "t3").content
    line, count = map(int, re.search(r"from line (\d+) \((\d+) lines\)", note).groups())
    assert lines[line - 1] == "START-3" and lines[line - 1 + count - 1] == "END-3" and count == 202
    assert "run_host" in lines[line - 2] and "journalctl -u svc3" in lines[line - 2]     # the call it answered, just above
    assert [m.id for m in update if m.id.startswith("t")] == ["t1", "t2", "t3", "t4"]   # the newest four stay whole


def test_a_result_is_cut_once_and_short_results_and_skill_bodies_are_left_alone(tmp_path):
    from vigil.compact import _size, trim_results
    from vigil.skilltool import TOOL
    cfg = config(tmp_path, "http://127.0.0.1:1")
    history = [HumanMessage("go", id="h")] + [m for n in range(1, 9) for m in step_with_result(n)]
    history[2] = ToolMessage("ok, 3 files", tool_call_id="c1", name="run_host", id="t1")              # nothing to save
    history[4] = ToolMessage("skill body " * 400, tool_call_id="c2", name=TOOL, id="t2", artifact={TOOL: "ansible"})
    update, info = trim_results(history, sum(_size(m) for m in history) - 1400, cfg, "s1")
    assert [m.id for m in update if m.id.startswith("t")] == ["t3", "t4"]
    changed = {m.id: m for m in update}
    again = [changed.get(m.id, m) for m in history]
    assert trim_results(again, sum(_size(m) for m in again) - 500, cfg, "s1") is None     # what was cut is not cut again
    assert trim_results(history, 1, cfg, "s2") is None                  # the target cannot be reached: nothing is changed
    assert not (cfg.state_dir / "artifacts" / "s2").exists() or not list((cfg.state_dir / "artifacts" / "s2").rglob("*.md"))
    assert sum(_size(m) for m in again) < sum(_size(m) for m in history)


def test_old_thinking_goes_only_when_cutting_the_results_was_not_enough(tmp_path):
    from vigil.compact import _size, trim_results
    cfg = config(tmp_path, "http://127.0.0.1:1")
    history = [HumanMessage("go", id="h")]
    for n in range(1, 9):
        ai, result = step_with_result(n)
        history += [ai.model_copy(update={"additional_kwargs": {"reasoning_content": "t" * 3000}}), result]
    total = sum(_size(m) for m in history)
    update, info = trim_results(history, total - 1400, cfg, "s1")      # two results do it: every reply keeps its thinking
    assert info["results"] == 2 and info["replies"] == 0
    assert all(m.additional_kwargs.get("reasoning_content") for m in update if m.id.startswith("ai-"))
    update, info = trim_results(history, total - 5000, cfg, "s2")      # the four results that may be cut, and two replies' thinking
    by_id = {m.id: m for m in update}
    assert info["results"] == 4 and info["replies"] == 2
    assert [bool(by_id[f"ai-{n}"].additional_kwargs.get("reasoning_content")) for n in range(1, 9)] == [False] * 2 + [True] * 6
    assert trim_results(history, total - 5000, cfg, "s3", thinking=False) is None      # send_thinking = off: there is none to drop
    assert trim_results(history, total - 12000, cfg, "s4") is None                     # the last two replies keep theirs


WORDY = "printf 'START\\n'; yes 'the quick brown fox jumps over the lazy dog' | head -n 80; printf 'END\\n'"    # about 1,200 tokens


async def test_near_the_context_limit_old_results_are_cut_and_no_summary_is_asked_for(mock_server, tmp_path):
    big = {"prompt_tokens": 12500, "completion_tokens": 50}                 # above 75 % of 16000
    steps = [call("run", command=WORDY) for _ in range(9)]
    srv = await mock_server([*steps[:8], {**steps[8], "usage": big}, {"content": "all done"}])
    cfg = config(tmp_path, srv.url, context_tokens=16000, max_tokens=400, check_ran_code=False, trim_results=True,
                 send_thinking="off")
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
    trims = [e for e in events if e["type"] == "result_trim"]
    assert not [e for e in events if e["type"] == "compaction"] and len(srv.requests) == 10
    assert len(trims) == 1 and 3 <= trims[0]["results"] <= 5 and trims[0]["after"] <= 8000 < 12000 <= trims[0]["before"]
    results = [m["content"] for m in srv.requests[9]["messages"] if m["role"] == "tool"]
    assert len(results) == 9 and well_formed(srv.requests[9])
    assert "of this result were removed" in results[0] and "START" in results[0] and results[0].count("lazy dog") < 20
    assert "removed" not in results[-1] and results[-1].count("lazy dog") == 80
    assert events[-1] == {"type": "done", "reason": "answer"}


async def test_with_the_setting_off_old_results_are_summarised_as_before(mock_server, tmp_path):
    big = {"prompt_tokens": 12500, "completion_tokens": 50}
    steps = [call("run", command=WORDY) for _ in range(9)]
    srv = await mock_server([*steps[:8], {**steps[8], "usage": big}, {"content": SUMMARY}, {"content": "all done"}])
    cfg = config(tmp_path, srv.url, context_tokens=16000, max_tokens=400, check_ran_code=False, send_thinking="off",
                 trim_results=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
    assert not [e for e in events if e["type"] == "result_trim"]
    assert [e for e in events if e["type"] == "compaction" and "file" in e]


def test_the_line_named_in_a_cut_result_is_the_line_read_file_shows_even_after_output_with_carriage_returns(tmp_path):
    import re

    from vigil.compact import _size, trim_results
    from vigil.files import WorkspaceFiles
    cfg = config(tmp_path, "http://127.0.0.1:1")
    bars = "".join(f"Downloading {n}%\r" for n in range(0, 100, 5)) + "done\x0cpage two end\n" + "x" * 3000
    history = [HumanMessage("go", id="h"), *step_with_result(1, bars)] + [m for n in range(2, 9) for m in step_with_result(n)]
    update, info = trim_results(history, sum(_size(m) for m in history) - 3000, cfg, "s1")
    note = next(m for m in update if m.id == "t3").content
    line, count = map(int, re.search(r"from line (\d+) \((\d+) lines\)", note).groups())
    folder = cfg.state_dir / "artifacts" / "s1"
    shown = WorkspaceFiles(folder).read("/history/" + info["file"].rsplit("/", 1)[1], offset=line - 1, limit=count)
    text = shown.file_data["content"]
    assert text.split("\n")[0].endswith("START-3") and text.rstrip("\n").split("\n")[-1].endswith("END-3")
    first = next(m for m in update if m.id == "t1").content
    line, count = map(int, re.search(r"from line (\d+) \((\d+) lines\)", first).groups())
    shown = WorkspaceFiles(folder).read("/history/" + info["file"].rsplit("/", 1)[1], offset=line - 1, limit=count)
    assert shown.file_data["content"].split("\n")[0].endswith("Downloading 0%") and count == 24


def test_the_results_of_the_latest_step_are_never_cut_however_many_calls_it_made(tmp_path):
    from vigil.compact import _size, trim_results
    cfg = config(tmp_path, "http://127.0.0.1:1")
    history = [HumanMessage("go", id="h")] + [m for n in range(1, 4) for m in step_with_result(n)]
    body = "START\n" + "wide step line\n" * 200 + "END"
    calls = [{"id": f"p{k}", "name": "run", "args": {"command": f"cat part{k}"}} for k in range(6)]
    history += [AIMessage("", id="ai-9", tool_calls=calls)] + [ToolMessage(body, tool_call_id=f"p{k}", name="run", id=f"tp{k}") for k in range(6)]
    total = sum(_size(m) for m in history)
    update, info = trim_results(history, total - 2000, cfg, "s1")       # the three older results are enough
    assert sorted(m.id for m in update if m.id.startswith("t")) == ["t1", "t2", "t3"]
    assert trim_results(history, total - 3500, cfg, "s2") is None       # more would take results the model has not read yet
