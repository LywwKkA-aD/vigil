"""Hint mode: a request whose words match a skill's description strongly gets one line naming the skill."""
from dataclasses import dataclass

import pytest

import vigil.skills
from tests.test_session import collect, config
from tests.test_skills import write_skill
from tests.test_skilltool import load
from vigil.sandbox import sandbox_available
from vigil.session import Session
from vigil.skillhints import hints
from vigil.skills import own_dir


@dataclass(frozen=True)
class S:
    name: str
    description: str


CATALOGUE = (S("config-audit", "Find the effective configuration of a program: precedence, includes, first or last match."),
             S("report-to-schema", "Produce a report file in a fixed format (JSON, CSV) and validate it against the schema."),
             S("rule-evaluation", "Decide what a rule set allows or denies (firewall rules, access policies) with a script."),
             S("verify-code", "Test code you wrote against the request's examples, an oracle and edge cases."))


@pytest.mark.parametrize("request_text, expected", [
    ("Which firewall rules allow or deny traffic from 10.0.0.5? The policies are in rules/.", ["rule-evaluation"]),
    ("Write the findings as a JSON report that follows this schema: {id, severity}.", ["report-to-schema"]),
    ("What does this error mean?", []),
    ("Fix the typo in README.md", []),
    ("Use verify-code on the function you wrote.", ["verify-code"]),
    ("Audit the effective configuration: includes and precedence decide. Then write a JSON report in the schema "
     "format and validate it; also check which firewall rules deny.", ["config-audit", "report-to-schema"]),
])
def test_only_a_strong_match_is_hinted_and_at_most_two(request_text, expected):
    assert hints(request_text, CATALOGUE) == expected


def test_skills_already_in_use_are_not_hinted():
    text = "Which firewall rules allow or deny traffic? The policies are in rules/."
    assert hints(text, CATALOGUE, exclude={"rule-evaluation"}) == []


pytestmark_session = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
REQUEST = "Which firewall rules allow or deny traffic from 10.0.0.5? The policies are in rules/."


@pytest.fixture
def skills(tmp_path, monkeypatch):
    root = tmp_path / "builtin"
    for s in CATALOGUE:
        write_skill(root, s.name, description=s.description, body=f"BODY OF {s.name}")
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: root)


@pytestmark_session
async def test_hints_are_off_by_default(mock_server, tmp_path, skills):
    srv = await mock_server([{"content": "ok"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        events = await collect(s.send(REQUEST))
    assert [m["role"] for m in srv.requests[0]["messages"]] == ["system", "user"]
    assert not any(e["type"] == "skills" for e in events)


@pytestmark_session
async def test_with_hints_on_a_matching_request_gets_one_line_with_names_only(mock_server, tmp_path, skills):
    from vigil.checks import NOTE
    srv = await mock_server([{"content": "ok"}, {"content": "again"}])
    async with Session.open(config(tmp_path, srv.url, skill_hints="on")) as s:
        events = await collect(s.send(REQUEST))
        note = (await s.messages())[1]
        await collect(s.send("thanks"))
    sent = srv.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "user"] and sent[1]["content"] == REQUEST
    assert sent[2]["content"] == "Skills that may fit this request: rule-evaluation. Load one with the skill tool if it fits."
    assert note.additional_kwargs[NOTE] == "skill_hint" and "BODY OF" not in sent[2]["content"]
    assert events[0] == {"type": "skills", "pinned": [], "hinted": ["rule-evaluation"]}
    assert len(srv.requests[1]["messages"]) == 5                # "thanks" matches nothing: no second line


@pytestmark_session
async def test_a_skill_loaded_or_pinned_is_not_hinted(mock_server, tmp_path, skills):
    srv = await mock_server([load("rule-evaluation"), {"content": "ok"}, {"content": "again"}, {"content": "third"}])
    async with Session.open(config(tmp_path, srv.url, skill_hints="on")) as s:
        await collect(s.send("go"))
        await collect(s.send(REQUEST))
    async with Session.open(config(tmp_path, srv.url, skill_hints="on")) as s:
        await collect(s.send(REQUEST, skills=["rule-evaluation"]))
    assert not any("may fit" in (m.get("content") or "") for r in srv.requests for m in r["messages"])
