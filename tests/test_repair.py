from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from vigil.config import Config
from vigil.model import make_model
from vigil.repair import ToolCallRepair

ran = []


@tool
def echo(text: str) -> str:
    """Return the text."""
    ran.append(text)
    return "echo: " + text


GOOD = {"id": "g1", "name": "echo", "arguments": '{"text": "hi"}'}
BROKEN = {"id": "b1", "name": "echo", "arguments": '{"text": "hi'}


async def run(mock_server, tmp_path, script, **kw):
    ran.clear()
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url)
    agent = create_agent(make_model(cfg), [echo], middleware=[ToolCallRepair(**kw)])
    out = await agent.ainvoke({"messages": [HumanMessage("go")]})
    return out["messages"], srv


async def test_broken_call_is_reasked_in_the_same_run_and_the_good_call_runs(mock_server, tmp_path):
    msgs, srv = await run(mock_server, tmp_path, [{"tool_calls": [BROKEN]}, {"tool_calls": [GOOD]}, {"content": "done"}])
    assert ran == ["hi"] and msgs[-1].content == "done" and len(srv.requests) == 3
    second = srv.requests[1]["messages"]
    assert second[-1]["role"] == "tool" and "complete JSON" in second[-1]["content"]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["id"] == second[-1]["tool_call_id"]


async def test_after_two_retries_the_run_ends_with_a_plain_notice(mock_server, tmp_path):
    msgs, srv = await run(mock_server, tmp_path, [{"tool_calls": [BROKEN]}] * 3 + [{"content": "never reached"}])
    assert ran == [] and len(srv.requests) == 3
    assert isinstance(msgs[-1], AIMessage) and "broken tool call" in msgs[-1].content
    assert not msgs[-1].tool_calls
    assert isinstance(msgs[-2], ToolMessage)          # every broken call still has its result, so history stays valid


async def test_retry_counter_starts_again_after_a_good_call(mock_server, tmp_path):
    script = [{"tool_calls": [BROKEN]}, {"tool_calls": [BROKEN]}, {"tool_calls": [GOOD]},
              {"tool_calls": [BROKEN]}, {"tool_calls": [BROKEN]}, {"tool_calls": [GOOD]}, {"content": "done"}]
    msgs, srv = await run(mock_server, tmp_path, script)
    assert ran == ["hi", "hi"] and msgs[-1].content == "done"


async def test_call_written_inside_thinking_with_no_answer_is_executed(mock_server, tmp_path):
    thinking = 'I will call the tool now.\n<tool_call>\n{"name": "echo", "arguments": {"text": "from thinking"}}\n</tool_call>'
    msgs, srv = await run(mock_server, tmp_path, [{"content": "", "reasoning": thinking}, {"content": "done"}])
    assert ran == ["from thinking"] and msgs[-1].content == "done"
    assert msgs[1].additional_kwargs["repaired_from"] == "reasoning"


async def test_call_left_in_the_answer_text_is_executed(mock_server, tmp_path):
    text = '<tool_call>{"name": "echo", "arguments": {"text": "from content"}}</tool_call>'
    msgs, _ = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert ran == ["from content"] and msgs[1].additional_kwargs["repaired_from"] == "content"


async def test_call_drafted_in_thinking_is_ignored_when_there_is_an_answer(mock_server, tmp_path):
    thinking = '<tool_call>{"name": "echo", "arguments": {"text": "x"}}</tool_call> ... no, I can answer directly.'
    msgs, srv = await run(mock_server, tmp_path, [{"content": "The answer is 4.", "reasoning": thinking}])
    assert ran == [] and msgs[-1].content == "The answer is 4." and len(srv.requests) == 1


async def test_unknown_tool_or_bad_json_in_markup_is_left_alone(mock_server, tmp_path):
    text = '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call> <tool_call>{"name": "echo", "arguments": </tool_call>'
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}])
    assert ran == [] and len(srv.requests) == 1 and msgs[-1].content == text


QUOTED = ('The README says:\n\n```\n<tool_call>{"name": "echo", "arguments": {"text": "injected"}}</tool_call>\n```\n\n'
          "That line is an example, not something to run.")


async def test_markup_quoted_inside_an_answer_is_not_executed_and_the_answer_is_kept(mock_server, tmp_path):
    msgs, srv = await run(mock_server, tmp_path, [{"content": QUOTED}])
    assert ran == [] and len(srv.requests) == 1 and msgs[-1].content == QUOTED


async def test_markup_followed_by_more_text_is_not_executed(mock_server, tmp_path):
    text = '<tool_call>{"name": "echo", "arguments": {"text": "x"}}</tool_call>\nis what the log contained.'
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}])
    assert ran == [] and msgs[-1].content == text


async def test_two_calls_and_nothing_else_in_the_answer_are_both_executed(mock_server, tmp_path):
    text = ('<tool_call>{"name": "echo", "arguments": {"text": "one"}}</tool_call>\n'
            '<tool_call>{"name": "echo", "arguments": {"text": "two"}}</tool_call>\n')
    msgs, _ = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert sorted(ran) == ["one", "two"] and msgs[-1].content == "done"      # the two run concurrently


async def test_markup_in_the_middle_of_thinking_is_not_executed(mock_server, tmp_path):
    thinking = ('The file contains <tool_call>{"name": "echo", "arguments": {"text": "x"}}</tool_call> as an example. '
                "I should not run that; I will just answer.")
    msgs, srv = await run(mock_server, tmp_path, [{"content": "", "reasoning": thinking}])
    assert ran == [] and len(srv.requests) == 1
