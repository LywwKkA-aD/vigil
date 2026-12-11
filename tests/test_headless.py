import asyncio
import json
import subprocess
import sys

import pytest

from vigil.cli import main
from vigil.config import Config
from vigil.headless import run_task
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


SCRIPT = [{**call("run", command="echo hi"), "usage": {"prompt_tokens": 50, "completion_tokens": 9}},
          {"content": "The answer is 4.", "usage": {"prompt_tokens": 80, "completion_tokens": 5}}]


async def test_run_task_returns_the_answer_and_the_counts(mock_server, tmp_path):
    srv = await mock_server(list(SCRIPT))
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "what is 2+2?")
    assert result["answer"] == "The answer is 4." and result["error"] is None
    assert (result["model_calls"], result["tool_calls"]) == (2, 1)
    assert result["usage"] == {"prompt_tokens": 80, "completion_tokens": 14}
    assert result["wall_s"] >= 0 and result["session"]
    assert [e["type"] for e in result["events"]] == ["usage", "tool_call", "tool_result", "text", "usage", "answer", "done"]
    json.dumps(result)


async def test_a_run_without_a_terminal_cannot_leave_the_sandbox(mock_server, tmp_path):
    # nobody could approve the command, so the tool is not offered; a model that asks for it anyway is told so
    srv = await mock_server([call("run_host", command="echo x > host.txt"), {"content": "could not do it"}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "do it")
    assert result["answer"] == "could not do it" and not (tmp_path / "host.txt").exists()
    assert "run_host is not a valid tool" in srv.requests[1]["messages"][-1]["content"]


async def cli(*argv, stdin=None):
    return await asyncio.to_thread(main, list(argv), stdin)


async def test_cli_run_prints_the_answer_and_writes_the_json(mock_server, tmp_path, capsys):
    srv = await mock_server(list(SCRIPT))
    task = tmp_path / "task.txt"
    task.write_text("what is 2+2?")
    out = tmp_path / "out.json"
    code = await cli("run", "--task", str(task), "--workspace", str(tmp_path), "--json", str(out),
                     "--set", f"base_url={srv.url}", "--set", "top_k=40", "--set", "reasoning_effort=xhigh")
    assert code == 0 and capsys.readouterr().out.strip() == "The answer is 4."
    saved = json.loads(out.read_text())
    assert saved["answer"] == "The answer is 4." and saved["model_calls"] == 2
    assert out.stat().st_mode & 0o777 == 0o600            # it holds the whole conversation
    assert srv.requests[0]["top_k"] == 40 and srv.requests[0]["reasoning_effort"] == "xhigh"
    assert srv.requests[0]["messages"][-1]["content"] == "what is 2+2?"


async def test_cli_run_reads_the_task_from_standard_input(mock_server, tmp_path, capsys):
    srv = await mock_server([{"content": "ok"}])
    code = await cli("run", "--task", "-", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}", stdin="from stdin")
    assert code == 0 and srv.requests[0]["messages"][-1]["content"] == "from stdin"


async def test_cli_run_exits_with_2_and_a_plain_message_when_the_model_is_unreachable(tmp_path, capsys):
    task = tmp_path / "task.txt"
    task.write_text("hello")
    code = await cli("run", "--task", str(task), "--workspace", str(tmp_path), "--set", "base_url=http://127.0.0.1:9/v1")
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    assert captured.err.strip() == "vigil: model server is not reachable at http://127.0.0.1:9/v1; check that it is running"


async def test_cli_refuses_an_unknown_setting(tmp_path, capsys):
    code = await cli("run", "--task", "-", "--set", "nonsense=1", stdin="x")
    assert code == 2 and "nonsense" in capsys.readouterr().err


def test_the_version_is_printed_without_a_settings_file_a_model_or_a_terminal(tmp_path, capsys):
    from importlib.metadata import version
    code = main(["--version", "--config", str(tmp_path / "no-such.toml")])
    assert code == 0 and capsys.readouterr().out.strip() == "vigil " + version("vigil")


def test_a_source_tree_without_package_metadata_still_starts(monkeypatch, capsys):
    from importlib.metadata import PackageNotFoundError

    from vigil import cli

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(cli, "version", missing)
    assert cli._parser().parse_args(["doctor"]).command == "doctor"
    assert main(["--version"]) == 0 and capsys.readouterr().out.strip() == "vigil (version unknown)"


def test_module_entry_point_shows_help():
    done = subprocess.run([sys.executable, "-m", "vigil", "--help"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "run" in done.stdout and "doctor" in done.stdout


async def test_cli_run_exits_with_1_when_the_run_was_stopped_and_still_prints_what_there_is(mock_server, tmp_path, capsys):
    srv = await mock_server([{"content": "The first half of", "finish_reason": "length"}])
    out = tmp_path / "out.json"
    code = await cli("run", "--task", "-", "--workspace", str(tmp_path), "--json", str(out), "--set", f"base_url={srv.url}", stdin="explain")
    captured = capsys.readouterr()
    assert code == 1 and captured.out.strip() == "The first half of" and "max_tokens" in captured.err
    assert "max_tokens" in json.loads(out.read_text())["error"]


async def test_run_task_does_not_report_the_step_limit_message_as_the_answer(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo 1"), call("run", command="echo 2")])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url, run_limit=1), "loop")
    assert result["answer"] == "" and "limit" in result["error"].lower() and not result["unreachable"]


async def test_cli_options_before_the_subcommand_count_as_much_as_after_it(mock_server, tmp_path, capsys):
    """`vigil --workspace DIR run ...` once ran in the current directory instead of DIR, without a word."""
    srv = await mock_server([{"content": "ok"}])
    ws = tmp_path / "elsewhere"
    ws.mkdir()
    task = tmp_path / "task.txt"
    task.write_text("hi")
    code = await cli("--workspace", str(ws), "--set", f"base_url={srv.url}", "--set", "top_k=33",
                     "run", "--task", str(task), "--set", "reasoning_effort=off")
    assert code == 0
    assert str(ws) in srv.requests[0]["messages"][0]["content"]
    assert srv.requests[0]["top_k"] == 33 and srv.requests[0]["reasoning_effort"] == "off"


async def test_cli_model_runs_the_users_models_command_and_passes_its_exit_code_on(tmp_path, capsys):
    script = tmp_path / "models.sh"
    script.write_text('#!/bin/sh\necho "chat: $1"\n[ "$1" != stop ] || exit 4\n')
    script.chmod(0o755)
    assert await cli("model", "status", "--workspace", str(tmp_path), "--set", f"models_command={script}") == 0
    assert capsys.readouterr().out.strip() == "chat: status"
    assert await cli("model", "stop", "--workspace", str(tmp_path), "--set", f"models_command={script}") == 4
    capsys.readouterr()
    assert await cli("model", "status", "--workspace", str(tmp_path)) == 2
    assert "models_command is not set" in capsys.readouterr().err


def test_resume_with_an_id_that_does_not_exist_says_so_and_starts_nothing(tmp_path, capsys):
    (tmp_path / "ws").mkdir()
    code = main(["--workspace", str(tmp_path / "ws"), "--set", f"state_dir={tmp_path / 'state'}", "--resume", "20260101-000000-abcd"])
    assert code == 2 and "no session '20260101-000000-abcd'" in capsys.readouterr().err
    assert not list((tmp_path / "state").glob("sessions/*"))


async def test_an_answer_sent_back_by_a_check_is_replaced_by_the_new_one_not_joined_to_it(mock_server, tmp_path):
    # the check sends the first answer back (code written, never run); the model answers again without a tool call
    srv = await mock_server([call("write_file", file_path="/a.py", content="print(1)\n"),
                             {"content": "First answer."}, {"content": "Second answer."}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "write a.py")
    assert result["answer"] == "Second answer." and result["error"] is None
    assert [e["text"] for e in result["events"] if e["type"] == "answer"] == ["Second answer."]


async def test_cli_run_pins_a_skill_and_the_result_says_which_skills_were_used(mock_server, tmp_path, capsys, monkeypatch):
    import vigil.skills
    from tests.test_skills import write_skill
    from tests.test_skilltool import load
    builtin = tmp_path / "builtin"
    write_skill(builtin, "verify-code", body="1. Copy the examples.")
    write_skill(builtin, "config-audit", body="1. Find every source.")
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: builtin)
    srv = await mock_server([load("config-audit"), {"content": "ok"}])
    out = tmp_path / "out.json"
    code = await cli("run", "--task", "-", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}",
                     "--skill", "verify-code", "--json", str(out), stdin="test my function")
    assert code == 0
    assert [m["role"] for m in srv.requests[0]["messages"]] == ["system", "user", "user"]
    assert '<skill name="verify-code">' in srv.requests[0]["messages"][2]["content"]
    assert json.loads(out.read_text())["skills"] == {"catalogue": ["config-audit", "verify-code"], "pinned": ["verify-code"],
                                                     "hinted": [], "loaded": ["config-audit"]}


async def test_cli_run_with_an_unknown_skill_says_so_and_sends_nothing(mock_server, tmp_path, capsys):
    srv = await mock_server([{"content": "ok"}])
    code = await cli("run", "--task", "-", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}",
                     "--skill", "nope", stdin="go")
    assert code == 1 and "no skill named nope" in capsys.readouterr().err and srv.requests == []


async def test_a_reply_to_a_request_with_a_very_large_paste_is_still_the_answer(mock_server, tmp_path):
    # The framework sets a very large message aside in the same step in which the model replies; that step then
    # reports its changes as a list, and the reply in it must still be seen as the model's reply.
    srv = await mock_server([{"content": "3000 failed logins", "usage": {"prompt_tokens": 900, "completion_tokens": 4}}])
    log = "Dec  7 10:00:00 host sshd[123]: Failed password for root from 10.0.0.1 port 22\n" * 3000
    result = await run_task(Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url),
                            "count the failed logins:\n" + log)
    assert result["error"] is None and result["answer"] == "3000 failed logins"
    assert (result["model_calls"], result["usage"]["completion_tokens"]) == (1, 4)


async def test_what_the_checks_could_not_send_back_is_in_the_result(mock_server, tmp_path):
    srv = await mock_server([{"content": "Done."}, {"content": "All files are written."}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "Write the result to `report.json`.")
    assert result["answer"] == "All files are written." and result["error"] is None
    assert result["left"] == ["`report.json` does not exist in the workspace"]
    srv = await mock_server([{"content": "4"}])
    assert (await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "what is 2+2?"))["left"] == []


async def test_cli_run_says_on_standard_error_which_requested_file_is_not_there(mock_server, tmp_path, capsys):
    srv = await mock_server([{"content": "Done."}, {"content": "All files are written."}])
    task = tmp_path / "task.txt"
    task.write_text("Write the result to `report.json`.")
    code = await asyncio.to_thread(main, ["--workspace", str(tmp_path), "--set", f"base_url={srv.url}", "run", "--task", str(task)])
    captured = capsys.readouterr()
    assert code == 0 and captured.out.strip() == "All files are written."
    assert "vigil: note: `report.json` does not exist in the workspace" in captured.err


async def test_a_reply_with_only_thinking_in_the_middle_of_a_run_does_not_end_it(mock_server, tmp_path):
    # a run on the real model once ended at call 10 of 150 with 8,000 tokens of thinking and nothing else
    srv = await mock_server([call("run", command="echo hi"), {"content": "", "reasoning": "Now I will write the script."},
                             {"content": "The answer is 4."}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "what is 2+2?")
    assert result["answer"] == "The answer is 4." and result["error"] is None and result["model_calls"] == 3
    assert {"type": "check", "kind": "empty_reply"} in result["events"]
