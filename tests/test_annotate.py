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
    # the end-of-run checks are off: these tests are about what a tool result says at the moment it is stored
    config = Config.load(None, workspace=tmp_path / "ws", base_url=srv.url, check_ran_code=False, answer_checks=False,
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


REPEAT = ("This is the third identical call, and it gave the same result each time: repeating it will not change the "
          "result. Use what you have, or change the command or its input.")
FAILING = ("Three commands in a row failed. Read the first error message in the output, then change the approach rather "
           "than retrying variations.")


async def test_the_third_identical_call_with_the_same_result_is_told_so_once(mock_server, tmp_path):
    script = [call("ls", path="/"), call("run", command="echo hi"), call("ls", path="/"), call("ls", path="/"),
              call("ls", path="/")]
    results, srv = await go(mock_server, tmp_path, script)
    assert [r.content.endswith(REPEAT) for r in results] == [False, False, False, True, False]
    assert results[3].content.count(REPEAT) == 1
    for earlier, later in zip(srv.requests, srv.requests[1:]):             # the note is stored, never rewritten
        assert later["messages"][:len(earlier["messages"])] == earlier["messages"]


async def test_identical_calls_whose_result_changed_are_not_repeats(mock_server, tmp_path):
    script = [call("run", command="echo x >> log; wc -l < log") for _ in range(4)]
    results, _ = await go(mock_server, tmp_path, script)
    assert not any(REPEAT in r.content for r in results)


async def test_the_third_failing_command_in_a_row_is_told_to_change_the_approach(mock_server, tmp_path):
    script = [call("run", command="exit 1"), call("run", command="python3 -c 'raise SystemExit(2)'"),
              call("write_file", file_path="/a.txt", content="x"), call("run", command="false")]
    results, _ = await go(mock_server, tmp_path, script)
    assert results[3].content == "(no output)\n[exit code 1]\n\n" + FAILING
    assert not any(FAILING in r.content for r in results[:3])


async def test_a_traceback_or_a_timeout_counts_as_a_failure_and_a_success_resets_the_streak(mock_server, tmp_path):
    traceback = "python3 -c 'import sys; print(\"Traceback (most recent call last):\")'"
    script = [call("run", command="exit 1"), call("run", command="echo ok"), call("run", command="exit 2"),
              call("run", command=traceback), call("run", command="sleep 5")]
    results, _ = await go(mock_server, tmp_path, script, run_timeout=1)
    assert [r.content.endswith(FAILING) for r in results] == [False, False, False, False, True]


async def test_no_more_than_three_progress_notes_in_one_run(mock_server, tmp_path):
    script = [call("run", command=f"exit {i}") for i in range(1, 13)]
    results, _ = await go(mock_server, tmp_path, script)
    assert sum(FAILING in r.content for r in results) == 1
    script = [call("ls", path="/") for _ in range(3)] + [call("ls", path="/tmp") for _ in range(3)] + \
             [call("run", command=f"exit {i}") for i in range(1, 4)] + [call("run", command="echo ok")] + \
             [call("run", command=f"exit {i}") for i in range(1, 4)]
    results, _ = await go(mock_server, tmp_path, script)
    assert sum(REPEAT in r.content or FAILING in r.content for r in results) == 3
    assert results[-1].content.endswith("[exit code 3]")


async def test_progress_notes_count_only_the_current_request(mock_server, tmp_path):
    srv = await mock_server([call("ls", path="/"), call("ls", path="/"), {"content": "one"},
                             call("ls", path="/"), {"content": "two"}])
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False)
    agent = build_agent(config, InMemorySaver(), session_id="s1")
    thread = {"configurable": {"thread_id": "t"}}
    await agent.ainvoke({"messages": [HumanMessage("first")]}, thread)
    out = await agent.ainvoke({"messages": [HumanMessage("second")]}, thread)
    assert not any(REPEAT in m.content for m in out["messages"] if isinstance(m, ToolMessage))


TESTED = ("/sol.py passed your last test run; a copy of that version is /.vigil/tested/sol.py. Change it only for an "
          "explicit requirement of the request.")


async def test_a_clean_run_keeps_a_copy_of_the_files_written_before_it_and_a_later_edit_is_told_once(mock_server, tmp_path):
    script = [call("write_file", file_path="/sol.py", content="print(1)\n"), call("run", command="python3 sol.py"),
              call("edit_file", file_path="/sol.py", old_string="1", new_string="2"),
              call("write_file", file_path="/sol.py", content="print(3)\n"),
              call("read_file", file_path="/.vigil/tested/sol.py")]
    results, _ = await go(mock_server, tmp_path, script)
    copy = tmp_path / "state" / "artifacts" / "s1" / "tested" / "sol.py"
    assert copy.read_text() == "print(1)\n"
    assert results[1].content == "1\n[exit code 0]"                   # the copy itself is silent
    assert results[2].content == "Successfully replaced 1 instance(s) of the string in '/sol.py'\n\n" + TESTED
    assert TESTED not in results[3].content
    assert "print(1)" in results[4].content
    assert not (tmp_path / "ws" / ".vigil").exists()


async def test_a_run_that_failed_or_printed_a_failure_keeps_no_copy(mock_server, tmp_path):
    script = [call("write_file", file_path="/sol.py", content="print(1)\n"),
              call("run", command="python3 -c 'raise ValueError(1)'"),
              call("run", command="echo '1 test FAILED'"),
              call("edit_file", file_path="/sol.py", old_string="1", new_string="2")]
    results, _ = await go(mock_server, tmp_path, script)
    assert not (tmp_path / "state" / "artifacts" / "s1" / "tested").exists()
    assert "passed your last test run" not in results[3].content


async def test_only_files_written_since_the_last_clean_run_are_copied(mock_server, tmp_path):
    script = [call("write_file", file_path="/a.py", content="a = 1\n"), call("run", command="true"),
              call("write_file", file_path="/b.py", content="b = 1\n"), call("run", command="echo v2 > a.py"),
              call("run", command="true")]
    await go(mock_server, tmp_path, script)
    tested = tmp_path / "state" / "artifacts" / "s1" / "tested"
    assert (tested / "a.py").read_text() == "a = 1\n" and (tested / "b.py").read_text() == "b = 1\n"


async def test_a_file_replaced_by_a_link_out_of_the_workspace_is_not_copied(mock_server, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    script = [call("write_file", file_path="/a.py", content="a = 1\n"), call("run", command=f"ln -sf {secret} a.py")]
    await go(mock_server, tmp_path, script)
    assert not (tmp_path / "state" / "artifacts" / "s1" / "tested" / "a.py").exists()


async def test_files_outside_the_workspace_are_not_copied(mock_server, tmp_path):
    script = [call("write_file", file_path="/tmp/x.py", content="x = 1\n"), call("run", command="true")]
    await go(mock_server, tmp_path, script)
    assert not (tmp_path / "state" / "artifacts" / "s1" / "tested").exists()


async def test_a_note_that_fails_leaves_the_tool_result_as_it_was(mock_server, tmp_path, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("check failed")
    monkeypatch.setattr("vigil.annotate.syntax_note", broken)
    results, _ = await go(mock_server, tmp_path, [call("write_file", file_path="/a.py", content="def f(:\n")])
    assert results[0].content == "Updated file /a.py" and results[0].status == "success"


def noted(result) -> bool:
    """Whether a result carries one of vigil's notes about compressed files (`file` says "compressed" by itself)."""
    return any(sign in result.content for sign in ("is compressed (", "are compressed: this command", "is compressed: this command",
                                                   "Not searched, because"))


def rotated_logs(tmp_path):
    import bz2
    import gzip
    logs = tmp_path / "ws" / "logs"
    logs.mkdir(parents=True)
    line = b"Dec  1 10:00:00 bastion sshd[811]: Failed password for root from 203.0.113.9 port 4022 ssh2\n"
    (logs / "auth.log").write_bytes(line)
    (logs / "auth.log.1.gz").write_bytes(gzip.compress(line * 200))
    (logs / "auth.log.2.bz2").write_bytes(bz2.compress(line * 200))
    (logs / "notes.gz").write_text("a plain text file with a misleading name\n")


async def test_a_compressed_file_read_as_text_is_named_with_the_way_to_read_it(mock_server, tmp_path):
    rotated_logs(tmp_path)
    results, srv = await go(mock_server, tmp_path, [call("read_file", file_path="/logs/auth.log.1.gz"),
                                                    call("read_file", file_path="/logs/notes.gz"),
                                                    call("read_file", file_path="/logs/auth.log")])
    assert results[0].content.endswith("\n\n/logs/auth.log.1.gz is compressed (gzip): what stands above is not its text. Read it in "
                                       "run: `zcat logs/auth.log.1.gz | head -50`.")
    assert not noted(results[1]) and not noted(results[2])


async def test_a_search_that_passed_over_compressed_files_says_which(mock_server, tmp_path):
    rotated_logs(tmp_path)
    results, srv = await go(mock_server, tmp_path, [call("grep", pattern="Failed password", path="/logs"),
                                                    call("grep", pattern="Failed password", path="/logs", glob="*.txt")])
    assert results[0].content.endswith("\n\nNot searched, because they are compressed: logs/auth.log.1.gz, logs/auth.log.2.bz2. "
                                       "Search them in run: `zgrep -c PATTERN logs/auth.log.1.gz` (bzgrep, xzgrep, zstdgrep).")
    assert not noted(results[1])                    # the search was for other files


async def test_a_text_command_run_over_compressed_files_is_told_that_it_did_not_see_their_text(mock_server, tmp_path):
    rotated_logs(tmp_path)
    results, srv = await go(mock_server, tmp_path, [call("run", command="grep -c 'Failed password' logs/*"),
                                                    call("run", command="grep -rc 'Failed password' logs | sort"),
                                                    call("run", command="wc -l logs/auth.log.1.gz")])
    note = ("\n\nlogs/auth.log.1.gz, logs/auth.log.2.bz2 are compressed: this command read their bytes, not their text, so "
            "its counts and matches leave them out. Use zcat or zgrep (bzcat, xzcat, zstdcat): `zgrep -c PATTERN logs/auth.log.1.gz`.")
    assert results[0].content.endswith(note)
    assert not noted(results[1]) and not noted(results[2])       # the same files: told once


async def test_commands_that_handle_compressed_files_themselves_get_no_note(mock_server, tmp_path):
    rotated_logs(tmp_path)
    results, srv = await go(mock_server, tmp_path, [
        call("run", command="zgrep -c 'Failed password' logs/auth.log.1.gz"), call("run", command="ls -la logs/*"),
        call("run", command="cat logs/auth.log.1.gz | gunzip | grep -c Failed"), call("run", command="file logs/*"),
        call("run", command="grep -c Failed logs/auth.log"), call("run", command="grep -c Failed logs/notes.gz"),
        call("run", command="sha256sum logs/*.gz"), call("run", command="grep -c Failed 'logs/unbalanced")])
    assert not any(noted(r) for r in results)


async def test_no_note_about_compressed_files_when_hints_are_off(mock_server, tmp_path):
    rotated_logs(tmp_path)
    results, srv = await go(mock_server, tmp_path, [call("read_file", file_path="/logs/auth.log.1.gz"),
                                                    call("run", command="grep -c 'Failed password' logs/*")], hints="off")
    assert not any(noted(r) for r in results)


async def test_a_path_that_leaves_the_workspace_is_not_looked_into(mock_server, tmp_path):
    import gzip
    rotated_logs(tmp_path)
    (tmp_path / "outside.gz").write_bytes(gzip.compress(b"x" * 100))
    results, srv = await go(mock_server, tmp_path, [call("run", command="grep -c x ../outside.gz; true")])
    assert not noted(results[0])


CUT_MARK = "I have thought about this long enough; time to give my answer."
PLANNED = "Let me write the remediation files now. Let me plan each host. app-01: ... " + CUT_MARK


async def test_a_step_whose_thinking_was_cut_short_is_told_so_in_its_tool_result(mock_server, tmp_path):
    script = [{**call("run", command="echo one"), "reasoning": "look first"},
              {**call("run", command="echo two"), "reasoning": PLANNED},
              {**call("run", command="echo three"), "reasoning": "go on"}]
    results, srv = await go(mock_server, tmp_path, script, thinking_cut_note=True)
    assert [("limit on the thinking of one step" in r.content) for r in results] == [False, True, False]
    note = results[1].content.split("\n\n", 1)[1]
    assert results[1].content.startswith("two\n") and "do not work it out again" in note and "notes file" in note
    assert "not the step budget" in note and "one at a time" in note
    for earlier, later in zip(srv.requests, srv.requests[1:]):             # the note is stored, never rewritten
        assert later["messages"][:len(earlier["messages"])] == earlier["messages"]


async def test_with_the_setting_off_a_cut_step_gets_no_note(mock_server, tmp_path):
    results, _ = await go(mock_server, tmp_path, [{**call("run", command="echo two"), "reasoning": PLANNED}], thinking_cut_note=False)
    assert results[0].content == "two\n[exit code 0]"


async def test_a_second_cut_soon_after_the_first_is_told_to_take_one_part_only(mock_server, tmp_path):
    script = [{**call("run", command="echo one"), "reasoning": PLANNED},
              {**call("run", command="echo two"), "reasoning": "a short look"},
              {**call("run", command="echo three"), "reasoning": PLANNED},
              {**call("run", command="echo four"), "reasoning": "short"}, {**call("run", command="echo five"), "reasoning": "short"},
              {**call("run", command="echo six"), "reasoning": "short"}, {**call("run", command="echo seven"), "reasoning": "short"},
              {**call("run", command="echo eight"), "reasoning": PLANNED}]
    results, _ = await go(mock_server, tmp_path, script, thinking_cut_note=True)
    assert "do not work it out again" in results[0].content and "again" not in results[1].content
    assert "stopped by the server's limit again, 2 steps after the last time" in results[2].content
    assert "one part only" in results[2].content and "do not work it out again" not in results[2].content
    assert "do not work it out again" in results[7].content            # five steps later it is a first time again


async def test_only_the_first_result_of_a_cut_step_carries_the_note(mock_server, tmp_path):
    both = {"tool_calls": [{"id": "a1", "name": "run", "arguments": json.dumps({"command": "echo a"})},
                           {"id": "a2", "name": "run", "arguments": json.dumps({"command": "echo b"})}], "reasoning": PLANNED}
    results, _ = await go(mock_server, tmp_path, [both], thinking_cut_note=True)
    assert ["limit on the thinking" in r.content for r in results] == [True, False]


async def test_a_run_gets_at_most_six_notes_about_cut_thinking(mock_server, tmp_path):
    script = [{**call("run", command=f"echo {i}"), "reasoning": PLANNED} for i in range(9)]
    results, _ = await go(mock_server, tmp_path, script, thinking_cut_note=True)
    assert sum("server's limit" in r.content for r in results) == 6 and results[-1].content == "8\n[exit code 0]"


async def test_the_closing_sentence_named_in_the_settings_counts_for_the_note_too(mock_server, tmp_path):
    script = [{**call("run", command="echo two"), "reasoning": "Plan, plan. [thinking budget reached]"}]
    results, _ = await go(mock_server, tmp_path, script, thinking_cut_note=True, thinking_cut_mark="[thinking budget reached]")
    assert "limit on the thinking of one step" in results[0].content
