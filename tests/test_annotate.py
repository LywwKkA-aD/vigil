"""Facts appended to stored tool results, seen through the whole agent with the mock model server."""
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.config import Config
from vigil.envsheet import HEADING
from vigil.frame import Frame
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
_ids = iter(range(10**6))


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{next(_ids)}", "name": name, "arguments": json.dumps(args)}]}


async def go(mock_server, tmp_path, script, frame=None, **cfg):
    """Runs one request; returns the stored tool results (in order) and the server."""
    srv = await mock_server([*script, {"content": "done"}])
    config = Config.load(None, workspace=tmp_path / "ws", base_url=srv.url, check_ran_code=False,
                         state_dir=tmp_path / "state", **cfg)
    config.workspace.mkdir(exist_ok=True)
    agent = build_agent(config, InMemorySaver(), session_id="s1", frame=frame)
    out = await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})
    return [m for m in out["messages"] if isinstance(m, ToolMessage)], srv


async def test_a_written_file_that_does_not_parse_gets_the_syntax_error_in_the_stored_result(mock_server, tmp_path):
    results, srv = await go(mock_server, tmp_path, [call("write_file", file_path="/a.py", content="def f(:\n")])
    assert results[0].content == "Updated file /a.py\n\nSyntax check: invalid syntax, line 1: def f(:"
    sent = [m["content"] for m in srv.requests[1]["messages"] if m["role"] == "tool"]
    assert sent == [results[0].content]


async def test_a_file_that_parses_gets_the_plain_result(mock_server, tmp_path):
    results, _ = await go(mock_server, tmp_path, [call("write_file", file_path="/a.py", content="print(1)\n")])
    assert results[0].content == "Updated file /a.py"


async def test_an_edit_that_breaks_the_file_is_checked_and_a_failed_edit_is_not(mock_server, tmp_path):
    script = [call("write_file", file_path="/a.py", content="x = (1)\n"),
              call("edit_file", file_path="/a.py", old_string="(1)", new_string="(1"),
              call("edit_file", file_path="/missing.py", old_string="a", new_string="b")]
    results, _ = await go(mock_server, tmp_path, script)
    assert results[1].content.endswith("\n\nSyntax check: '(' was never closed, line 1: x = (1")
    assert "Syntax check" not in results[2].content and results[2].status == "error"


async def test_the_real_workspace_path_and_tmp_files_are_checked_too(mock_server, tmp_path):
    ws = tmp_path / "ws"
    script = [call("write_file", file_path=f"{ws}/b.sh", content="fi\n"),
              call("write_file", file_path="/tmp/c.json", content="{")]
    results, _ = await go(mock_server, tmp_path, script)
    assert "\n\nSyntax check: syntax error" in results[0].content
    assert "\n\nSyntax check: Expecting property name" in results[1].content


async def test_nothing_is_appended_when_hints_are_off(mock_server, tmp_path):
    results, _ = await go(mock_server, tmp_path, [call("write_file", file_path="/a.py", content="def f(:\n")], hints="off")
    assert results[0].content == "Updated file /a.py"


async def test_a_missing_command_gets_the_hint_and_the_pointer_only_when_the_environment_section_exists(mock_server, tmp_path):
    results, _ = await go(mock_server, tmp_path, [call("run", command="nosuchtool --version")])
    assert results[0].content.endswith(
        "[exit code 127]\n\nnosuchtool is not installed in the sandbox, and there is no network to install it.")
    frame = Frame(lookup=False, sections=(HEADING + "\n- Commands run in bash.",))
    results, _ = await go(mock_server, tmp_path, [call("run", command="nosuchtool --version")], frame=frame)
    assert results[0].content.endswith("nosuchtool is not installed in the sandbox (the Environment section lists what "
                                       "is), and there is no network to install it.")


async def test_a_write_to_a_read_only_place_gets_the_writable_places(mock_server, tmp_path):
    results, _ = await go(mock_server, tmp_path, [call("run", command="touch /usr/x")])
    assert results[0].content.endswith(
        "\n\nOnly the workspace and /tmp are writable in commands; the workspace .git is read-only.")


async def test_an_absolute_path_meant_for_the_workspace_gets_the_relative_path_hint(mock_server, tmp_path):
    script = [call("write_file", file_path="/solution.py", content="print(1)\n"), call("run", command="python3 /solution.py")]
    results, _ = await go(mock_server, tmp_path, script)
    assert results[1].content.endswith('use relative paths such as ./solution.py. "/" in a command is the machine root.')


async def test_an_edit_whose_text_is_not_found_gets_the_closest_lines_with_numbers(mock_server, tmp_path):
    script = [call("write_file", file_path="/a.py", content="import os\n\ndef merge(a, b):\n    return a + b\n"),
              call("edit_file", file_path="/a.py", old_string="def merge(a,b):", new_string="def merge(a, b, c):")]
    results, _ = await go(mock_server, tmp_path, script)
    assert results[1].status == "error"
    assert results[1].content.endswith("\n\nClosest lines in /a.py, as read_file shows them:\n3  def merge(a, b):")
