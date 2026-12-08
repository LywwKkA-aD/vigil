from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from vigil.config import Config
from vigil.model import make_model
from vigil.checks import NOTE
from vigil.repair import EmptyReply, ToolCallRepair

ran = []


@tool
def echo(text: str) -> str:
    """Return the text."""
    ran.append(text)
    return "echo: " + text


@tool
def tally(words: list[str], times: int) -> str:
    """Count the words."""
    ran.append((words, times))
    return str(len(words) * times)


GOOD = {"id": "g1", "name": "echo", "arguments": '{"text": "hi"}'}
BROKEN = {"id": "b1", "name": "echo", "arguments": '{"text": "hi'}


async def run(mock_server, tmp_path, script, **kw):
    ran.clear()
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url)
    agent = create_agent(make_model(cfg), [echo, tally], middleware=[ToolCallRepair(**kw)])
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


async def test_answer_that_is_only_unreadable_or_unknown_calls_is_sent_back_and_nothing_runs(mock_server, tmp_path):
    text = '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call> <tool_call>{"name": "echo", "arguments": </tool_call>'
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert ran == [] and len(srv.requests) == 2 and msgs[-1].content == "done"
    results = [m for m in srv.requests[1]["messages"] if m["role"] == "tool"]
    assert results and all("was not executed" in m["content"] for m in results)
    assert "rm_rf" in results[0]["content"] and "echo" in results[0]["content"]      # names the tools there are


# What a run on the real model ended with at call 70 of 150: the call as text, in the parameter form, for a tool
# that does not exist. It was shown as the answer.
PARAMETER_FORM = ("<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>")


async def test_call_to_a_tool_that_does_not_exist_written_as_text_is_never_the_answer(mock_server, tmp_path):
    text = PARAMETER_FORM.format(name="run_file", key="file_path", value="/docs/runtime-requirements.md")
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert ran == [] and len(srv.requests) == 2 and msgs[-1].content == "done"
    back = srv.requests[1]["messages"][-1]
    assert back["role"] == "tool" and "no tool named `run_file`" in back["content"] and "echo" in back["content"]
    assert all(text not in (m.content or "") for m in msgs if isinstance(m, AIMessage))


async def test_call_written_in_the_parameter_form_is_executed(mock_server, tmp_path):
    text = PARAMETER_FORM.format(name="echo", key="text", value="line one\n  line two")
    msgs, _ = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert ran == ["line one\n  line two"] and msgs[1].additional_kwargs["repaired_from"] == "content"
    assert msgs[-1].content == "done"


async def test_parameter_form_values_take_the_type_the_tool_declares(mock_server, tmp_path):
    text = ("<tool_call>\n<function=tally>\n<parameter=words>\n[\"a\", \"b\"]\n</parameter>\n"
            "<parameter=times>\n3\n</parameter>\n</function>\n</tool_call>")
    msgs, _ = await run(mock_server, tmp_path, [{"content": text}, {"content": "done"}])
    assert ran == [(["a", "b"], 3)] and msgs[-1].content == "done"


async def test_parameter_form_at_the_end_of_thinking_with_no_answer_is_executed(mock_server, tmp_path):
    thinking = "I will read it.\n" + PARAMETER_FORM.format(name="echo", key="text", value="from thinking")
    msgs, _ = await run(mock_server, tmp_path, [{"content": "", "reasoning": thinking}, {"content": "done"}])
    assert ran == ["from thinking"] and msgs[1].additional_kwargs["repaired_from"] == "reasoning"


async def test_parameter_form_followed_by_more_text_is_not_executed(mock_server, tmp_path):
    text = PARAMETER_FORM.format(name="echo", key="text", value="x") + "\nis what the log contained."
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}])
    assert ran == [] and len(srv.requests) == 1 and msgs[-1].content == text


async def test_unknown_tool_at_the_end_of_thinking_is_left_alone(mock_server, tmp_path):
    thinking = "The page shows " + PARAMETER_FORM.format(name="run_file", key="p", value="x")
    msgs, srv = await run(mock_server, tmp_path, [{"content": "", "reasoning": thinking}])
    assert ran == [] and len(srv.requests) == 1


async def test_text_calls_that_cannot_be_read_three_times_end_the_run_with_the_notice(mock_server, tmp_path):
    text = PARAMETER_FORM.format(name="run_file", key="p", value="x")
    msgs, srv = await run(mock_server, tmp_path, [{"content": text}] * 3 + [{"content": "never reached"}])
    assert ran == [] and len(srv.requests) == 3 and "broken tool call" in msgs[-1].content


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


# ---- a reply with no answer and no tool call

async def run_with_empty(mock_server, tmp_path, script, limit=150):
    ran.clear()
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url)
    agent = create_agent(make_model(cfg), [echo, tally], middleware=[ToolCallRepair(), EmptyReply(limit)])
    out = await agent.ainvoke({"messages": [HumanMessage("go")]})
    return out["messages"], srv


EMPTY = {"content": "", "reasoning": "First the parser, then the report. I will write the file now."}


async def test_a_reply_with_only_thinking_is_asked_again_and_the_run_goes_on(mock_server, tmp_path):
    msgs, srv = await run_with_empty(mock_server, tmp_path, [{"tool_calls": [GOOD]}, EMPTY, {"content": "done"}])
    assert len(srv.requests) == 3 and msgs[-1].content == "done" and ran == ["hi"]
    note = msgs[-2]
    assert isinstance(note, HumanMessage) and note.additional_kwargs[NOTE] == "empty_reply"
    assert "no answer and no tool call" in note.content
    assert srv.requests[2]["messages"][-1] == {"role": "user", "content": note.content}


async def test_a_reply_with_nothing_in_it_is_asked_again(mock_server, tmp_path):
    msgs, srv = await run_with_empty(mock_server, tmp_path, [{"content": ""}, {"content": "  \n"}, {"content": "done"}])
    assert len(srv.requests) == 3 and msgs[-1].content == "done"


async def test_three_empty_replies_in_a_row_end_the_run(mock_server, tmp_path):
    msgs, srv = await run_with_empty(mock_server, tmp_path, [EMPTY] * 3 + [{"content": "never reached"}])
    assert len(srv.requests) == 3
    assert isinstance(msgs[-1], AIMessage) and msgs[-1].content == ""


async def test_empty_replies_are_counted_in_a_row(mock_server, tmp_path):
    script = [EMPTY, EMPTY, {"tool_calls": [GOOD]}, EMPTY, EMPTY, {"content": "done"}]
    msgs, srv = await run_with_empty(mock_server, tmp_path, script)
    assert len(srv.requests) == 6 and msgs[-1].content == "done"


async def test_a_call_at_the_end_of_thinking_runs_and_is_not_an_empty_reply(mock_server, tmp_path):
    thinking = "I will read it.\n" + PARAMETER_FORM.format(name="echo", key="text", value="from thinking")
    msgs, srv = await run_with_empty(mock_server, tmp_path, [{"content": "", "reasoning": thinking}, {"content": "done"}])
    assert ran == ["from thinking"] and len(srv.requests) == 2
    assert not any(isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) for m in msgs)


async def test_an_empty_reply_is_not_asked_again_when_the_run_has_no_call_left(mock_server, tmp_path):
    msgs, srv = await run_with_empty(mock_server, tmp_path, [EMPTY, {"content": "never reached"}], limit=1)
    assert len(srv.requests) == 1 and msgs[-1].content == ""


async def test_an_answer_is_not_an_empty_reply(mock_server, tmp_path):
    msgs, srv = await run_with_empty(mock_server, tmp_path, [{"content": "42"}, {"content": "never reached"}])
    assert len(srv.requests) == 1 and msgs[-1].content == "42"
