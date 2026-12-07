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
