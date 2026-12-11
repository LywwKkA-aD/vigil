"""An answer given because the model server cut the thinking short. The server ends a too long thinking with a
sentence of its own ("... time to give my answer."), and the model then hands in a plan or a status in the middle of
the work: a fleet task ended after 27 of 150 model calls with nothing written, an incident task at call 105 with
"I've hit my budget"."""
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console

from tests.test_checks import call, go
from vigil.checks import NOTE
from vigil.cutshort import KIND, MARKS, cut_short
from vigil.sandbox import sandbox_available
from vigil.ui.render import Renderer

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
CUT = "Now the role. First the exceptions, then sshd, then sysctl. " + MARKS[0]


def notes(messages):
    return [m.content for m in messages if isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == KIND]


async def test_an_answer_right_after_cut_thinking_goes_back_and_the_work_goes_on(mock_server, tmp_path):
    script = [{**call("run", command="echo looked"), "reasoning": "look first"},
              {"content": "I've finished the investigation. Here is what I would do next.", "reasoning": CUT},
              {**call("run", command="echo fixed > fixed.txt"), "reasoning": "go on"},
              {"content": "Done: fixed.txt is written."}]
    messages, srv, events = await go(mock_server, tmp_path, script, lambda model: [])
    assert len(srv.requests) == 4 and messages[-1].content == "Done: fixed.txt is written."
    assert (tmp_path / "fixed.txt").exists()
    [note] = notes(messages)
    assert "limit on thinking" in note and "not the step budget" in note and "148 model calls are left" in note
    assert "next tool call" in note
    assert [e for e in events if e.get("type") == "check" and e.get("kind") == KIND]


async def test_ordinary_thinking_before_an_answer_is_not_touched(mock_server, tmp_path):
    script = [{"content": "It is 42.", "reasoning": "Simple. I have thought about it; time to answer."}]
    messages, srv, events = await go(mock_server, tmp_path, script, lambda model: [])
    assert len(srv.requests) == 1 and not notes(messages)


async def test_a_tool_call_after_cut_thinking_is_not_touched(mock_server, tmp_path):
    script = [{**call("run", command="echo on"), "reasoning": CUT}, {"content": "Done."}]
    messages, srv, events = await go(mock_server, tmp_path, script, lambda model: [])
    assert len(srv.requests) == 2 and not notes(messages)


async def test_a_third_such_answer_in_one_run_stands(mock_server, tmp_path):
    script = [{"content": "status one", "reasoning": CUT}, {"content": "status two", "reasoning": CUT},
              {"content": "status three", "reasoning": CUT}]
    messages, srv, events = await go(mock_server, tmp_path, script, lambda model: [])
    assert len(srv.requests) == 3 and len(notes(messages)) == 2 and messages[-1].content == "status three"


def test_the_mark_is_found_at_the_end_only_and_whatever_the_spacing():
    assert cut_short("plan plan\n\nI have thought about this long enough; time to give my answer.\n ")
    assert cut_short("x I have thought about this long enough;  time to give my\nanswer.")
    assert not cut_short("I have thought about this long enough; time to give my answer. But first one more check of the file.")
    assert not cut_short("") and not cut_short(None)


def test_the_terminal_says_that_the_answer_was_sent_back():
    console = Console(record=True, width=120, color_system=None)
    renderer = Renderer(console)
    renderer.feed({"type": "check", "kind": KIND, "unmet": ["the answer came right after the server cut the thinking short"]})
    assert "◇ check: the answer came right after the model server cut the thinking short — sent back to the model" in console.export_text()


OTHER = "Reasoning budget reached; answering now."


async def test_the_closing_sentence_of_another_server_is_known_once_it_is_named_in_the_settings(mock_server, tmp_path):
    script = [{"content": "Here is my plan for the rest.", "reasoning": "First the hosts. " + OTHER},
              {**call("run", command="echo fixed > fixed.txt"), "reasoning": "go on"}, {"content": "Done."}]
    messages, srv, _ = await go(mock_server, tmp_path, script, lambda model: [], thinking_cut_mark="  " + OTHER + "\n")
    assert len(srv.requests) == 3 and len(notes(messages)) == 1 and (tmp_path / "fixed.txt").exists()


async def test_without_that_setting_only_the_known_sentence_counts(mock_server, tmp_path):
    script = [{"content": "Here is my plan for the rest.", "reasoning": "First the hosts. " + OTHER}]
    messages, srv, _ = await go(mock_server, tmp_path, script, lambda model: [])
    assert len(srv.requests) == 1 and not notes(messages)
    # an empty sentence is no sentence: it must not match every thinking
    assert cut_short(CUT, ("",)) and not cut_short("ordinary thinking", ("", "   ")) and cut_short("x " + OTHER, (OTHER,))
