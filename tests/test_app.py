import asyncio
import json
import os
import re
import sys

import pytest

from tests.ptyterm import PtyTerminal
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
BIG = {"prompt_tokens": 12000, "completion_tokens": 345}
INPUT_LINE = re.compile(r"─ \S+ · \S+ ──$", re.M)     # the rule above the input line: only there while it waits for keys


async def input_line(term, timeout=60.0):
    """Wait until the input line is back, drawn whole with its status bar by a prompt started after the test last
    typed (the input line that took the last line can still be on the screen for a moment). Keys typed before that,
    while an answer still ends, are dropped by design, so a test types only after it."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        text = term.text()
        lines = [line for line in text.splitlines() if line.strip()]
        if term.prompt_since_sent() and INPUT_LINE.search(text) and lines and "ctx " in lines[-1]:
            return
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"the input line did not come back:\n{text}")
        await asyncio.sleep(0.05)


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}", "name": name, "arguments": json.dumps(args)}]}


@pytest.fixture
def launch(tmp_path):
    terminals = []
    (tmp_path / "ws").mkdir()

    def start(url, *extra):
        env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
               "TERM": "xterm-256color", "NO_COLOR": ""}
        env.pop("NO_COLOR")
        term = PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", *extra],
                           env, str(tmp_path))
        terminals.append(term)
        return term

    yield start
    for term in terminals:
        term.close()


async def test_a_whole_exchange_in_a_real_terminal(mock_server, tmp_path, launch):
    srv = await mock_server([
        {**call("run_host", command="echo from-host > host.txt"), "reasoning": "the host is needed", "usage": BIG},
        {"content": "## Done\n\nThe file is **written**.", "usage": BIG},
        {"content": "too late", "delay": 30},
    ])
    term = launch(srv.url)
    await term.wait_for("ctx ▱▱▱▱▱▱▱▱▱▱▱▱  0K/131K")

    term.send("write the file on the host\r")
    screen = await term.wait_for("y = yes")
    assert "OUTSIDE the sandbox" in screen and "echo from-host > host.txt" in screen and str(tmp_path / "ws") in screen
    assert not (tmp_path / "ws" / "host.txt").exists()
    term.send("y\r")
    screen = await term.wait_for("The file is written.")
    assert (tmp_path / "ws" / "host.txt").read_text() == "from-host\n"
    await term.wait_for("12K/131K")
    screen = term.text()
    assert screen.count("● run_host echo from-host > host.txt") == 1 and "✔" in screen and "**" not in screen

    term.send("/compact\r")
    await term.wait_for("nothing to compact")
    term.send("/effort xhigh\r")
    await term.wait_for("qwen4 · xhigh ──")

    term.send("/nonsense\r")
    await term.wait_for("unknown command")

    term.send("this one will be stopped\r")
    for _ in range(600):
        if len(srv.requests) == 3:
            break
        await asyncio.sleep(0.05)
    assert len(srv.requests) == 3 and srv.requests[2]["reasoning_effort"] == "xhigh"
    term.send("\x1b")
    await term.wait_for("cancelled")
    await input_line(term)

    term.send("/undo\r")
    await term.wait_for("removed")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_continue_shows_where_the_session_stands(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "first answer"}])
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    term.send("remember this request\r")
    await term.wait_for("first answer")
    await input_line(term)
    term.send("\x04")
    assert await term.wait_exit() == 0
    term = launch(srv.url, "-c")
    screen = await term.wait_for("continuing")
    assert "2 messages" in screen and "remember this request" in screen
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_model_server_down_is_reported_and_the_prompt_comes_back(tmp_path, launch):
    term = launch("http://127.0.0.1:9/v1")
    await term.wait_for("0K/131K")
    term.send("hello\r")
    await term.wait_for("model server is not reachable at http://127.0.0.1:9/v1")
    await input_line(term)
    term.send("/help\r")
    await term.wait_for("/effort off|high|xhigh")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


def test_without_a_terminal_the_program_says_what_to_use_instead(tmp_path):
    import subprocess
    done = subprocess.run([sys.executable, "-m", "vigil", "--workspace", str(tmp_path)], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=60, env={**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "s")})
    assert done.returncode == 2 and "vigil run" in done.stderr


async def test_a_workspace_without_git_gets_a_warning_and_one_with_git_does_not(mock_server, tmp_path, launch):
    srv = await mock_server([])
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    assert "not under git" in term.text()
    term.send("/quit\r")
    await term.wait_exit()
    (tmp_path / "ws" / ".git").mkdir()
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    assert "not under git" not in term.text()
    term.send("/quit\r")
    await term.wait_exit()


async def test_a_failure_at_start_is_one_plain_line(mock_server, tmp_path):
    srv = await mock_server([])
    (tmp_path / "ws").mkdir()
    (tmp_path / "a-file").write_text("not a directory")
    env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "a-file" / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "TERM": "xterm-256color"}
    term = PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={srv.url}"], env, str(tmp_path))
    try:
        assert await term.wait_exit() == 1
        await term.wait_for("vigil: cannot start")
        assert "Traceback" not in term.raw
    finally:
        term.close()


def test_library_log_lines_go_to_the_log_file_not_to_the_terminal(tmp_path, capsys):
    import logging

    from vigil.ui.app import route_logs
    root = logging.getLogger()
    before = root.handlers[:]
    try:
        route_logs(tmp_path / "vigil.log")
        logging.getLogger("deepagents.backends").error("Local shell command failed: \x1b[2Jrm -rf")
        for handler in root.handlers:
            handler.flush()
        captured = capsys.readouterr()
        assert captured.err == "" and captured.out == ""
        assert "Local shell command failed" in (tmp_path / "vigil.log").read_text()
        assert (tmp_path / "vigil.log").stat().st_mode & 0o777 == 0o600
    finally:
        for handler in root.handlers[:]:
            if handler not in before:
                root.removeHandler(handler)
                handler.close()


async def test_slash_model_shows_what_the_users_models_command_says(mock_server, tmp_path, launch):
    script = tmp_path / "models.sh"
    script.write_text('#!/bin/sh\necho "chat 8091: $1 ok"\n')
    script.chmod(0o755)
    srv = await mock_server([])
    term = launch(srv.url, "--set", f"models_command={script}")
    await term.wait_for("0K/131K")
    term.send("/model status\r")
    await term.wait_for("chat 8091: status ok")
    term.send("/model\r")
    await term.wait_for("usage: /model start|stop|status")
    term.send("\x04")
    assert await term.wait_exit() == 0


async def test_ctrl_c_clears_the_input_and_a_second_one_on_an_empty_line_leaves(mock_server, launch):
    srv = await mock_server([])
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    term.send("half a thought")
    await term.wait_for("half a thought")
    term.send("\x03")
    for _ in range(400):
        if "half a thought" not in term.text():
            break
        await asyncio.sleep(0.05)
    assert "half a thought" not in term.text() and "Ctrl-C again" not in term.text()
    term.send("\x03")
    await term.wait_for("Ctrl-C again to leave")
    term.send("\x03")
    assert await term.wait_exit() == 0


async def test_the_next_request_is_set_apart_from_the_answer_before_it(mock_server, launch):
    srv = await mock_server([{"content": "first answer", "usage": BIG}, {"content": "second answer"}])
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    term.send("one\r")
    await term.wait_for("12K/131K")                    # the input line is back
    term.send("two\r")
    await term.wait_for("second answer")
    lines = [line.rstrip() for line in term.text().splitlines()]
    assert lines[lines.index("› two") - 1] == "" and lines[lines.index("› two") - 2] == "first answer"
    term.send("\x04")
    assert await term.wait_exit() == 0


async def test_a_workspace_instruction_file_is_used_only_after_trust(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "first"}, {"content": "second"}])
    (tmp_path / "ws" / "AGENTS.md").write_text("Run the tests with make check.\nNever push to main.\n")
    term = launch(srv.url)
    screen = await term.wait_for("0K/131K")
    assert "this workspace has AGENTS.md (0.1 KB); it is not loaded as instructions" in screen
    term.send("hello\r")
    await term.wait_for("first")
    await input_line(term)
    assert "make check" not in srv.requests[0]["messages"][0]["content"]

    term.send("/trust\r")
    screen = await term.wait_for("= trust as instructions for this workspace")
    assert "AGENTS.md (0.1 KB, 2 lines, not trusted: /trust)" in screen and "    Never push to main." in screen
    term.send("y\r")
    await term.wait_for("loaded from the next session")
    term.send("hello again\r")
    await term.wait_for("second")
    await input_line(term)
    assert srv.requests[1]["messages"][0] == srv.requests[0]["messages"][0]       # this session's prompt is fixed

    term.send("/new\r")
    await term.wait_for("instructions: AGENTS.md (0.1 KB)")
    term.send("/untrust\r")
    await term.wait_for("AGENTS.md no longer trusted")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_the_engineers_own_file_is_named_at_the_start(mock_server, tmp_path, launch):
    srv = await mock_server([])
    (tmp_path / "cfg" / "vigil").mkdir(parents=True)
    (tmp_path / "cfg" / "vigil" / "instructions.md").write_text("x" * 1200)
    term = launch(srv.url)
    screen = await term.wait_for("0K/131K")
    assert "instructions: " in screen and "instructions.md (1.2 KB)" in screen
    term.send("/trust\r")
    await term.wait_for("this workspace has no AGENTS.md or .vigil/instructions.md")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_skills_in_the_terminal_list_pin_and_trust(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "answer-one"}, {"content": "answer-two"}, {"content": "answer-three"}])
    own = tmp_path / "cfg" / "vigil" / "skills" / "my-runbook"
    own.mkdir(parents=True)
    (own / "SKILL.md").write_text("---\nname: my-runbook\ndescription: Restart a stuck deployment.\n---\n1. Look first.\n")
    team = tmp_path / "ws" / ".vigil" / "skills" / "team-deploy"
    team.mkdir(parents=True)
    (team / "SKILL.md").write_text("---\nname: team-deploy\ndescription: Deploy our way.\n---\n1. Tag the release.\n")
    term = launch(srv.url)
    screen = await term.wait_for("0K/131K")
    assert "my-runbook (own)" in screen and "this workspace has skills in .vigil/skills/ (team-deploy)" in screen

    term.send("/skills\r")
    screen = await term.wait_for("Restart a stuck deployment.")
    assert "not trusted: /trust" in screen

    term.send("/skill nope\r")
    await term.wait_for("no skill named nope")
    term.send("/skill my-runbook\r")
    await term.wait_for("attached to your next request")
    term.send("restart it\r")
    await term.wait_for("answer-one")
    await input_line(term)
    assert "skill attached: my-runbook" in term.text()
    assert [m["role"] for m in srv.requests[0]["messages"]] == ["system", "user", "user"]
    assert "1. Look first." in srv.requests[0]["messages"][2]["content"]
    term.send("and again\r")
    await term.wait_for("answer-two")
    await input_line(term)
    assert [m["role"] for m in srv.requests[1]["messages"]][-1] == "user" and len(srv.requests[1]["messages"]) == 5

    term.send("/trust\r")
    screen = await term.wait_for("= trust as instructions for this workspace")
    assert ".vigil/skills/team-deploy (0.1 KB" in screen and "Tag the release." in screen
    term.send("y\r")
    await term.wait_for("loaded from the next session")
    term.send("/new\r")
    await term.wait_for("team-deploy (workspace)")
    term.send("hello\r")
    await term.wait_for("answer-three")
    await input_line(term)
    assert "- team-deploy: Deploy our way." in srv.requests[2]["messages"][0]["content"]
    term.send("/untrust\r")
    await term.wait_for("no longer trusted")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_slash_diff_shows_what_the_last_request_changed(mock_server, tmp_path, launch):
    (tmp_path / "ws" / "app.conf").write_text("port = 22\nuser = app\n")
    srv = await mock_server([call("edit_file", file_path="/app.conf", old_string="port = 22", new_string="port = 2222"),
                             {"content": "The port is changed."}])
    term = launch(srv.url)
    await term.wait_for("0K/131K")
    term.send("/diff\r")
    await term.wait_for("there is no request to look at")
    await input_line(term)
    term.send("change the port\r")
    await term.wait_for("The port is changed.")
    await input_line(term)
    term.send("/diff\r")
    screen = await term.wait_for("+ port = 2222")
    assert "app.conf" in screen and "- port = 22" in screen and (tmp_path / "ws" / "app.conf").read_text() == "port = 2222\nuser = app\n"
    await input_line(term)
    term.send("/diff nothing.txt\r")
    await term.wait_for("nothing.txt is not among the files the last request changed: app.conf")
    term.send("/quit\r")
    assert await term.wait_exit() == 0


async def test_compact_names_the_way_on_when_no_summary_could_be_written_and_drop_takes_it(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "x" * 6000}, {"content": "y"}, {"content": "Next I will read baseline.md."},
                             {"content": "And then the inventory."}])
    term = launch(srv.url, "--set", "context_tokens=4000", "--set", "max_tokens=400")
    await term.wait_for("0K/4K")
    for request in ("one", "two"):
        term.send(request + "\r")
        await input_line(term)
    term.send("/compact\r")
    screen = await term.wait_for("no usable summary")
    await input_line(term)
    assert "/compact drop" in term.text()
    term.send("/compact drop\r")
    await term.wait_for("context compacted without a summary")
    assert len(srv.requests) == 4
    term.send("/compact nonsense\r")
    await term.wait_for("usage: /compact, or /compact drop")
