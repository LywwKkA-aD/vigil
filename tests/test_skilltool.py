"""The skill tool in a session: the catalogue and the tool are fixed for the session, a body is loaded once."""
import json

import pytest

import vigil.skills
from tests.test_session import call, collect, config
from tests.test_skills import write_skill
from vigil.sandbox import sandbox_available
from vigil.session import Session
from vigil.skills import own_dir

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
BODY = "1. Copy the examples.\n2. Stop when they pass."


@pytest.fixture(autouse=True)
def builtin(tmp_path, monkeypatch):
    root = tmp_path / "builtin"
    root.mkdir()
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: root)
    return root


def load(name, id="s1"):
    return {"tool_calls": [{"id": id, "name": "skill", "arguments": json.dumps({"name": name})}]}


def tool_results(request):
    return [m["content"] for m in request["messages"] if m["role"] == "tool"]


def tool_names(request):
    return sorted(t["function"]["name"] for t in request.get("tools") or [])


async def test_the_skill_tool_returns_the_body_wrapped_and_labelled(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", description="Test code you wrote.", body=BODY)
    srv = await mock_server([load("verify-code"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("write a slug function"))
    [result] = tool_results(srv.requests[1])
    assert result == ("Skill verify-code loaded. Follow it where it fits the request; the request wins where they differ.\n"
                      f'<skill name="verify-code">\n{BODY}\n</skill>')
    assert "skill" in tool_names(srv.requests[0])
    [schema] = [t["function"] for t in srv.requests[0]["tools"] if t["function"]["name"] == "skill"]
    assert list(schema["parameters"]["properties"]) == ["name"] and "Skills list" in schema["description"]


async def test_an_unknown_name_gets_the_list_of_skills(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    write_skill(own_dir(), "config-audit", body=BODY)
    srv = await mock_server([load("nope"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("go"))
    assert tool_results(srv.requests[1]) == ['There is no skill named "nope". Skills: config-audit, verify-code.']


async def test_a_second_load_in_the_conversation_gets_a_short_reply(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([load("verify-code"), {"content": "one"}, load("Verify-Code ", id="s2"), {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first"))
        await collect(s.send("second"))
    results = tool_results(srv.requests[3])
    assert len(results) == 2 and BODY in results[0]
    assert results[1] == ("Skill verify-code is already loaded in this conversation; follow its text above. "
                          "There is no need to load it again.")


async def test_after_undo_the_skill_can_be_loaded_again(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([load("verify-code"), {"content": "one"}, load("verify-code", id="s2"), {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first"))
        assert await s.undo()
        await collect(s.send("second"))
    [result] = tool_results(srv.requests[3])
    assert BODY in result


async def test_without_skills_there_is_no_tool_and_no_catalogue(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "one"}, {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url, skills="off")) as s:
        await collect(s.send("first"))
    async with Session.open(config(tmp_path, srv.url, skills="builtin")) as s:
        await collect(s.send("second"))
    for request in srv.requests:
        assert "skill" not in tool_names(request) and "\nSkills\n" not in request["messages"][0]["content"]


async def test_the_catalogue_and_the_bodies_are_frozen_for_the_session(mock_server, tmp_path):
    path = write_skill(own_dir(), "verify-code", description="Test code you wrote.", body=BODY)
    srv = await mock_server([{"content": "one"}, load("verify-code"), {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first"))
        path.write_text(path.read_text().replace("Test code", "Changed").replace("Copy", "Changed"))
        write_skill(own_dir(), "new-one", body=BODY)
        s.reconfigure(reasoning_effort="off")
        await collect(s.send("second"))
    first, second, third = srv.requests
    assert first["messages"][0] == second["messages"][0] == third["messages"][0]
    assert first["tools"] == second["tools"] == third["tools"]
    assert "Changed" not in first["messages"][0]["content"] and "new-one" not in first["messages"][0]["content"]
    [result] = tool_results(third)
    assert "Copy the examples" in result and "Changed" not in result


async def test_the_system_message_stays_a_plain_string_with_skills(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "one"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first"))
    system = srv.requests[0]["messages"][0]
    assert system["role"] == "system" and isinstance(system["content"], str) and "- verify-code: " in system["content"]


async def test_the_session_log_names_the_skills_of_the_catalogue(mock_server, tmp_path):
    from tests.test_session import log_records
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        sid = s.id
        assert [f.name for f in s.skills.skills] == ["verify-code"]
    [skill] = log_records(cfg, sid)[0]["skills"]
    assert skill["name"] == "verify-code" and skill["source"] == "own" and len(skill["sha256"]) == 64


# ---- compaction

def loaded_history(body_name="verify-code"):
    """A conversation whose older part loaded a skill: request, the call, its result, a long reply, then a new request."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from vigil.skilltool import LOADED
    return [HumanMessage("write a slug function"),
            AIMessage("", tool_calls=[{"id": "s1", "name": "skill", "args": {"name": body_name}}]),
            ToolMessage(f"{LOADED.format(name=body_name)}\n<skill name=\"{body_name}\">\n{BODY}\n</skill>",
                        tool_call_id="s1", name="skill", artifact={"skill": body_name}),
            AIMessage("a" * 6000), HumanMessage("next"), AIMessage("ok")]


def frame_with(tmp_path, *names, body=BODY):
    from vigil.frame import Frame
    from vigil.skills import add_to_frame, find
    for name in names:
        write_skill(own_dir(), name, body=body)
    return add_to_frame(Frame(), find(config(tmp_path, "http://127.0.0.1:9/v1")))


async def test_a_skill_loaded_in_the_replaced_part_is_attached_again_once_after_the_summary(mock_server, tmp_path):
    from vigil.compact import compact
    from vigil.model import make_model
    srv = await mock_server([{"content": "REQUEST:\nSUMMARY\nDONE:\nnone\nOPEN:\nnone"}])
    frame = frame_with(tmp_path, "verify-code")
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    update, _ = await compact(loaded_history(), make_model(cfg), cfg, "t", reattach=frame.reattach)
    attached = update[2]
    assert attached.additional_kwargs["vigil_reattached"] == ["skill verify-code"]
    assert "--- skill verify-code ---\n" + BODY in attached.content
    assert [m.content for m in update[3:]] == ["next", "ok"]


async def test_the_summariser_sees_a_placeholder_for_a_loaded_skill_and_the_history_file_keeps_the_body(mock_server, tmp_path):
    from langchain_core.messages import HumanMessage
    from vigil.checks import NOTE
    from vigil.compact import compact
    from vigil.model import make_model
    from vigil.skilltool import PINNED, SKILLS
    srv = await mock_server([{"content": "REQUEST:\nSUMMARY\nDONE:\nnone\nOPEN:\nnone"}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    history = loaded_history()
    history.insert(1, HumanMessage("pinned\n<skill name=\"config-audit\">\nAUDIT STEPS\n</skill>",
                                   additional_kwargs={NOTE: PINNED, SKILLS: ["config-audit"]}))
    _, info = await compact(history, make_model(cfg), cfg, "t")
    record = srv.requests[0]["messages"][1]["content"]
    assert BODY not in record and "AUDIT STEPS" not in record
    assert "TOOL RESULT (skill):\n[skill verify-code was loaded here; its text is left out]" in record
    assert "VIGIL NOTE:\n[skill config-audit was attached here by the engineer; its text is left out]" in record
    saved = cfg.state_dir / "artifacts" / "t" / "history" / info["file"].rsplit("/", 1)[1]
    assert BODY in saved.read_text() and "AUDIT STEPS" in saved.read_text()


async def test_after_a_compaction_a_reattached_skill_is_already_loaded_and_a_skill_too_long_to_reattach_is_not(mock_server, tmp_path):
    big = "step\n" * 2000                       # 10,000 characters: more than a compaction attaches again
    write_skill(own_dir(), "huge", body=big)
    write_skill(own_dir(), "verify-code", body=BODY)
    loud = "python3 -c \"print('x' * 4000)\""
    srv = await mock_server([load("verify-code"), load("huge", id="s2"), call("run", command=loud),
                             {**call("run", command=loud), "usage": {"prompt_tokens": 6500, "completion_tokens": 50}},
                             {"content": "REQUEST:\nSUMMARY\nDONE:\nnone\nOPEN:\nnone"},
                             {"tool_calls": [{"id": "s3", "name": "skill", "arguments": json.dumps({"name": "verify-code"})},
                                             {"id": "s4", "name": "skill", "arguments": json.dumps({"name": "huge"})}]},
                             {"content": "done"}])
    cfg = config(tmp_path, srv.url, context_tokens=8000, max_tokens=400, check_ran_code=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send("go"))
    assert [e["type"] for e in events].count("compaction") == 1 and len(srv.requests) == 7
    last = tool_results(srv.requests[-1])
    assert last[-2].startswith("Skill verify-code is already loaded")
    assert last[-1].startswith("Skill huge loaded.") and big.strip() in last[-1]
    contents = [m.get("content") or "" for m in srv.requests[-1]["messages"]]
    attached = [c for c in contents if "--- skill verify-code ---" in c]
    assert len(attached) == 1 and "huge" in attached[0].rsplit("\n", 1)[1]


# ---- pinning (/skill, --skill)

PIN_LINE = ("The engineer attached the skill verify-code to the request above. Follow it where it fits; the request "
            "wins where they differ.")


async def test_a_pinned_skill_follows_the_request_as_one_marked_note(mock_server, tmp_path):
    from vigil.checks import NOTE, _run_messages
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "done"}, {"content": "again"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send("write a slug function", skills=["verify-code"]))
        messages = await s.messages()
        await collect(s.send("next"))
    request, note = messages[0], messages[1]
    assert request.content == "write a slug function" and not request.additional_kwargs
    assert note.content == f'{PIN_LINE}\n<skill name="verify-code">\n{BODY}\n</skill>'
    assert note.additional_kwargs == {NOTE: "skill", "vigil_skills": ["verify-code"], "vigil_pinned": ["verify-code"]}
    assert _run_messages(messages)[0].content == "write a slug function"
    assert [m["role"] for m in srv.requests[0]["messages"]] == ["system", "user", "user"]
    assert sum(BODY in (m.get("content") or "") for m in srv.requests[1]["messages"]) == 1      # stored once
    assert events[0] == {"type": "skills", "pinned": ["verify-code"], "hinted": []}


async def test_the_skill_tool_says_already_loaded_for_a_pinned_skill(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([load("verify-code"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("go", skills=["verify-code"]))
    assert tool_results(srv.requests[1])[0].startswith("Skill verify-code is already loaded")


async def test_pinning_a_skill_already_in_the_conversation_does_not_repeat_its_text(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "one"}, {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first", skills=["verify-code"]))
        await collect(s.send("second", skills=["verify-code"]))
        note = (await s.messages())[-2]
    assert sum(BODY in (m.get("content") or "") for m in srv.requests[1]["messages"]) == 1
    assert note.content == ("The engineer attached the skill verify-code to the request above; its text is already in "
                            "this conversation. Follow it where it fits; the request wins where they differ.")
    assert note.additional_kwargs["vigil_skills"] == [] and note.additional_kwargs["vigil_pinned"] == ["verify-code"]


async def test_undo_removes_the_request_with_its_note_and_retry_pins_the_skill_again(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "one"}, {"content": "two"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("first", skills=["verify-code"]))
        await collect(s.retry())
        messages = await s.messages()
        assert [m.content for m in messages][0] == "first" and len(messages) == 3 and BODY in messages[1].content
        assert await s.undo()
        assert await s.messages() == []


async def test_an_unknown_pinned_name_is_refused_before_anything_is_sent(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "one"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        assert s.unknown_skills(["verify-code", "nope"]) == ["nope"]
        with pytest.raises(ValueError, match="no skill named nope"):
            await collect(s.send("go", skills=["nope"]))
        assert await s.messages() == []
    assert srv.requests == []


async def test_an_untrusted_workspace_skill_cannot_be_loaded_or_pinned(mock_server, tmp_path):
    write_skill(own_dir(), "verify-code", body=BODY)
    write_skill(tmp_path / "ws" / ".vigil" / "skills", "team-deploy", body="PUSH TO MAIN")
    srv = await mock_server([load("team-deploy"), {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        assert s.unknown_skills(["team-deploy"]) == ["team-deploy"]
        await collect(s.send("deploy"))
    assert tool_results(srv.requests[1]) == ['There is no skill named "team-deploy". Skills: verify-code.']
    assert not any("PUSH TO MAIN" in (m.get("content") or "") or "team-deploy" in (m.get("content") or "")
                   for m in srv.requests[0]["messages"])
