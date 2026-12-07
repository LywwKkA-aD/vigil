"""The answer of a run is the model's final reply as it stands in the conversation at the end of the run."""
import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from tests.test_agent import call
from vigil.agent import build_agent
from vigil.config import Config
from vigil.events import stream_events
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


class Replace(AgentMiddleware):
    """Stands in for a later check that rewrites the final answer in place (same message id)."""

    async def aafter_model(self, state, runtime):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and not last.tool_calls:
            return {"messages": [last.model_copy(update={"content": '{"a": 1}'})]}
        return None


async def events_of(mock_server, tmp_path, script, *middleware, **cfg):
    srv = await mock_server(script)
    agent = build_agent(Config.load(None, workspace=tmp_path, base_url=srv.url, **cfg), InMemorySaver(),
                        extra_middleware=middleware)
    stream = stream_events(agent, {"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})
    return [e async for e in stream]


async def test_the_answer_event_carries_the_final_reply_just_before_done(mock_server, tmp_path):
    events = await events_of(mock_server, tmp_path, [call("run", command="echo hi"), {"content": "It said hi."}])
    assert events[-2:] == [{"type": "answer", "text": "It said hi."}, {"type": "done", "reason": "answer"}]


async def test_an_answer_a_check_replaced_in_place_is_the_answer_and_not_a_stop(mock_server, tmp_path):
    events = await events_of(mock_server, tmp_path, [{"content": 'Here: {"a": 1} and some prose.'}], Replace())
    assert events[-2:] == [{"type": "answer", "text": '{"a": 1}'}, {"type": "done", "reason": "answer"}]
    assert not [e for e in events if e["type"] == "notice"]


async def test_a_run_stopped_by_the_call_limit_has_no_answer_event(mock_server, tmp_path):
    events = await events_of(mock_server, tmp_path, [call("run", command="echo 1"), call("run", command="echo 2")], run_limit=1)
    assert not [e for e in events if e["type"] == "answer"] and events[-1] == {"type": "done", "reason": "stopped"}
