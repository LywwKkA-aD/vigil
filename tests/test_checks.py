import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.checks import RanCodeCheck, RequirementCheck
from vigil.config import Config
from vigil.model import make_model
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
CODE_ANSWER = "Here it is:\n```python\nprint(1)\n```"


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}-{len(json.dumps(args))}", "name": name, "arguments": json.dumps(args)}]}


async def go(mock_server, tmp_path, script, make_checks, request="write it", **settings):
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, **settings)
    agent = build_agent(cfg, InMemorySaver(), extra_middleware=tuple(make_checks(make_model(cfg))))
    events = []
    async for mode, payload in agent.astream({"messages": [HumanMessage(request)]}, {"configurable": {"thread_id": "t"}},
                                             stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(payload)
        else:
            out = payload
    return out["messages"], srv, events


def ran_code(model):
    return [RanCodeCheck(Config.run_limit)]


async def test_code_answer_that_was_never_run_is_sent_back_once(mock_server, tmp_path):
    msgs, srv, _ = await go(mock_server, tmp_path, [{"content": CODE_ANSWER}, {"content": CODE_ANSWER}], ran_code)
    assert len(srv.requests) == 2 and msgs[-1].content == CODE_ANSWER
    note = srv.requests[1]["messages"][-1]
    assert note["role"] == "user" and "run" in note["content"].lower()


async def test_code_answer_after_a_run_is_accepted(mock_server, tmp_path):
    script = [call("run", command="python3 -c 'print(1)'"), {"content": CODE_ANSWER}]
    msgs, srv, _ = await go(mock_server, tmp_path, script, ran_code)
    assert len(srv.requests) == 2 and msgs[-1].content == CODE_ANSWER


async def test_edit_after_the_last_run_is_sent_back(mock_server, tmp_path):
    script = [call("write_file", file_path="/a.py", content="print(1)\n"), call("run", command="python3 a.py"),
              call("edit_file", file_path="/a.py", old_string="1", new_string="2"), {"content": "Updated a.py."},
              call("run", command="python3 a.py"), {"content": "Updated a.py and ran it."}]
    msgs, srv, _ = await go(mock_server, tmp_path, script, ran_code)
    assert len(srv.requests) == 6 and msgs[-1].content == "Updated a.py and ran it."


async def test_plain_answer_and_json_block_are_not_sent_back(mock_server, tmp_path):
    msgs, srv, _ = await go(mock_server, tmp_path, [{"content": 'The answer:\n```json\n{"a": 1}\n```'}], ran_code)
    assert len(srv.requests) == 1


def requirements(model):
    return [RequirementCheck(model, Config.run_limit)]


EXTRACT = {"content": 'Requirements:\n["must not import ipaddress", "one function named merge"]'}
ALL_MET = {"content": json.dumps([{"item": 1, "met": True, "evidence": "no import"}, {"item": 2, "met": True, "evidence": "def merge"}])}
ONE_UNMET = {"content": json.dumps([{"item": 1, "met": False, "evidence": "line 1: import ipaddress"}, {"item": 2, "met": True, "evidence": "def merge"}])}


async def test_requirements_are_extracted_and_a_met_list_ends_the_run(mock_server, tmp_path):
    msgs, srv, events = await go(mock_server, tmp_path, [EXTRACT, {"content": "answer v1"}, ALL_MET], requirements)
    assert msgs[-1].content == "answer v1" and len(srv.requests) == 3
    assert {"type": "requirements", "items": ["must not import ipaddress", "one function named merge"]} in events
    assert [e for e in events if e["type"] == "check"][-1]["unmet"] == []
    grader = srv.requests[2]["messages"]
    assert len(grader) == 2 and "answer v1" in grader[1]["content"] and "must not import ipaddress" in grader[1]["content"]


async def test_unmet_requirement_goes_back_to_the_model_with_the_evidence(mock_server, tmp_path):
    script = [EXTRACT, {"content": "answer v1"}, ONE_UNMET, {"content": "answer v2"}, ALL_MET]
    msgs, srv, events = await go(mock_server, tmp_path, script, requirements)
    assert msgs[-1].content == "answer v2" and len(srv.requests) == 5
    note = srv.requests[3]["messages"][-1]
    assert note["role"] == "user" and "must not import ipaddress" in note["content"] and "import ipaddress" in note["content"]
    assert "one function named merge" not in note["content"]


async def test_at_most_two_rounds_of_requirement_feedback(mock_server, tmp_path):
    script = [EXTRACT, {"content": "v1"}, ONE_UNMET, {"content": "v2"}, ONE_UNMET, {"content": "v3"}]
    msgs, srv, _ = await go(mock_server, tmp_path, script, requirements)
    assert msgs[-1].content == "v3" and len(srv.requests) == 6


async def test_unreadable_grader_reply_ends_the_run_normally(mock_server, tmp_path):
    msgs, srv, events = await go(mock_server, tmp_path, [EXTRACT, {"content": "v1"}, {"content": "I think it looks fine!"}], requirements)
    assert msgs[-1].content == "v1" and len(srv.requests) == 3
    assert [e for e in events if e["type"] == "check"][-1]["unmet"] is None


async def test_no_requirements_found_means_no_grading(mock_server, tmp_path):
    msgs, srv, _ = await go(mock_server, tmp_path, [{"content": "[]"}, {"content": "v1"}], requirements)
    assert msgs[-1].content == "v1" and len(srv.requests) == 2


async def test_side_requests_do_not_carry_the_conversation_or_tools(mock_server, tmp_path):
    _, srv, _ = await go(mock_server, tmp_path, [EXTRACT, {"content": "v1"}, ALL_MET], requirements)
    assert "tools" not in srv.requests[0] and "tools" not in srv.requests[2]
    assert "tools" in srv.requests[1]


async def test_ran_code_check_reports_itself_as_an_event(mock_server, tmp_path):
    _, _, events = await go(mock_server, tmp_path, [{"content": CODE_ANSWER}, {"content": CODE_ANSWER}], ran_code)
    assert events == [{"type": "check", "kind": "ran_code", "unmet": ["code was not run after it was written or changed"]}]


async def test_requirements_are_not_graded_when_no_call_is_left_to_fix_them(mock_server, tmp_path):
    msgs, srv, _ = await go(mock_server, tmp_path, [EXTRACT, {"content": "v1"}, ONE_UNMET],
                            lambda model: [RequirementCheck(model, 1)])
    assert msgs[-1].content == "v1" and len(srv.requests) == 2          # extraction and the answer; no grading
