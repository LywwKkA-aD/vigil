import asyncio
import os
import resource
import socket
import time
from pathlib import Path

import pytest

from vigil.config import Config
from vigil.hosttool import make_run
from vigil.sandbox import limits_available, run_sandboxed, sandbox_argv, sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
needs_limits = pytest.mark.skipif(not limits_available(), reason="no systemd user session to set limits with")


async def test_command_runs_in_the_workspace_and_can_write_there(tmp_path):
    r = await run_sandboxed(tmp_path, "pwd && echo data > made.txt && cat made.txt")
    assert r.exit_code == 0 and str(tmp_path) in r.output and "data" in r.output
    assert (tmp_path / "made.txt").read_text() == "data\n"


async def test_writes_outside_the_workspace_fail(tmp_path):
    outside = Path.home() / f".vigil-sandbox-test-{os.getpid()}"
    r = await run_sandboxed(tmp_path, f"touch /etc/vigil-test; echo etc=$?; mkdir -p {outside.parent} && touch {outside}; ls /etc/vigil-test")
    assert "etc=1" in r.output and not Path("/etc/vigil-test").exists()
    assert not outside.exists()                       # whatever was written went to the empty tmpfs home


async def test_real_home_is_not_visible(tmp_path):
    r = await run_sandboxed(tmp_path, f"ls -a {Path.home()} 2>&1; echo home=$HOME")
    assert ".bashrc" not in r.output and ".ssh" not in r.output


async def test_no_network_not_even_the_hosts_loopback(tmp_path):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        r = await run_sandboxed(tmp_path, f"python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 2)\" 2>&1; echo rc=$?")
    finally:
        listener.close()
    assert "rc=1" in r.output


async def test_environment_is_clean(tmp_path, monkeypatch):
    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/user/1000/agent")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-leak")
    r = await run_sandboxed(tmp_path, "env")
    assert "SSH_AUTH_SOCK" not in r.output and "do-not-leak" not in r.output and "PATH=" in r.output
    assert "DBUS" not in r.output and "XDG_RUNTIME_DIR" not in r.output


async def test_command_that_never_ends_is_killed_at_the_timeout(tmp_path):
    t = time.monotonic()
    r = await run_sandboxed(tmp_path, "sleep 30; echo finished", timeout=2)
    assert time.monotonic() - t < 6 and "finished" not in r.output and r.exit_code != 0 and r.timed_out
    assert "timed out" in r.output.lower()


async def test_endless_output_is_stopped_and_does_not_fill_memory(tmp_path):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.monotonic()
    r = await run_sandboxed(tmp_path, "yes 'all work and no play'", timeout=60, max_output_bytes=20_000)
    grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert time.monotonic() - t < 30 and r.truncated and len(r.output) < 30_000 and grown_mb < 200
    assert "stopped" in r.output


async def test_long_output_keeps_its_beginning_and_its_end(tmp_path):
    r = await run_sandboxed(tmp_path, "seq 1 200000; echo THE-END", max_output_bytes=20_000)
    assert r.exit_code == 0 and r.truncated and len(r.output) < 30_000
    assert r.output.startswith("1\n2\n3\n") and "THE-END" in r.output and "omitted" in r.output


async def test_quotes_and_shell_syntax_survive_the_wrapping(tmp_path):
    r = await run_sandboxed(tmp_path, """for i in 1 2; do echo "it's $i"; done | wc -l""")
    assert r.output.strip().splitlines()[0].strip() == "2"


async def test_stderr_is_part_of_the_output(tmp_path):
    r = await run_sandboxed(tmp_path, "echo out; echo err >&2; exit 3")
    assert "out" in r.output and "err" in r.output and r.exit_code == 3


async def test_cancelling_kills_the_command(tmp_path):
    task = asyncio.create_task(run_sandboxed(tmp_path, "touch started; sleep 2; touch late"))
    while not (tmp_path / "started").exists():
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(2.5)
    assert not (tmp_path / "late").exists()


async def test_git_directory_is_read_only_inside_the_sandbox(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    r = await run_sandboxed(tmp_path, "cat .git/HEAD; rm -rf .git 2>&1; echo x > .git/HEAD 2>&1; echo rc=$?")
    assert "refs/heads/main" in r.output and "rc=0" not in r.output
    assert (tmp_path / ".git" / "HEAD").read_text() == "ref: refs/heads/main\n"


async def test_env_files_read_as_empty_inside_the_sandbox(tmp_path):
    (tmp_path / ".env").write_text("DB_PASSWORD=hunter2\n")
    (tmp_path / "svc").mkdir()
    (tmp_path / "svc" / ".env.production").write_text("TOKEN=abc123\n")
    r = await run_sandboxed(tmp_path, "cat .env svc/.env.production; grep -r hunter2 . ; echo end")
    assert "hunter2" not in r.output and "abc123" not in r.output and "end" in r.output
    assert (tmp_path / ".env").read_text() == "DB_PASSWORD=hunter2\n"


async def test_env_file_that_is_a_link_does_not_break_the_sandbox_and_stays_hidden(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "real.txt").write_text("TOKEN=abc123\n")
    (tmp_path / ".env").symlink_to(tmp_path / "secrets" / "real.txt")                 # a link to a file in the workspace
    (tmp_path / ".env.home").symlink_to(Path.home() / "no-such-dir" / "proj.env")     # a link out of the workspace, dangling
    (tmp_path / ".env.gone").symlink_to(tmp_path / "missing")
    r = await run_sandboxed(tmp_path, "echo works; cat .env secrets/real.txt 2>&1; echo end")
    assert r.output.startswith("works") and "abc123" not in r.output and "end" in r.output


@needs_limits
@pytest.mark.oom
async def test_memory_limit_stops_a_command_that_takes_too_much(tmp_path):
    """Not in the default run: the kernel kills the command for real, and the desktop shows a "memory is nearly
    full" notification for every such kill. Run with `uv run pytest -m oom` after changing sandbox.py."""
    r = await run_sandboxed(tmp_path, "python3 -c 'x = bytearray(2 * 10**9); print(len(x))'; echo rc=$?", memory_mb=300)
    assert "2000000000" not in r.output and "rc=0" not in r.output


@needs_limits
async def test_a_command_within_the_memory_limit_runs_normally(tmp_path):
    ok = await run_sandboxed(tmp_path, "python3 -c 'x = bytearray(5 * 10**7); print(len(x))'", memory_mb=300)
    assert "50000000" in ok.output and ok.exit_code == 0


@needs_limits
def test_limits_are_put_on_the_command_line_of_every_sandboxed_command(tmp_path):
    argv = sandbox_argv(tmp_path, "true", memory_mb=300, processes=40)
    assert argv[:5] == ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
    assert "MemoryMax=300M" in argv and "MemorySwapMax=0" in argv and "TasksMax=40" in argv
    assert argv.index("bwrap") > argv.index("TasksMax=40") and sandbox_argv(tmp_path, "true")[0] == "bwrap"


@needs_limits
async def test_process_limit_stops_a_fork_storm(tmp_path):
    r = await run_sandboxed(tmp_path, "for i in $(seq 1 200); do sleep 1 & done; wait; echo survived", processes=40, timeout=30)
    assert "fork" in r.output.lower() or "resource" in r.output.lower()


async def test_commands_are_run_by_bash_because_that_is_what_the_model_writes(tmp_path):
    r = await run_sandboxed(tmp_path, 'x=(a b c); echo "${x[1]}"; cat <<< "here-string"; [[ ab == a* ]] && echo matched; diff <(echo 1) <(echo 1) && echo same')
    assert r.output.split() == ["b", "here-string", "matched", "same"] and r.exit_code == 0


async def test_tmp_is_kept_from_one_command_to_the_next_and_is_not_the_machines_tmp(tmp_path):
    from vigil.config import Config
    from vigil.hosttool import make_run
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"))
    await run.ainvoke({"command": "echo kept > /tmp/vigil-note-7f3a; mkdir -p /tmp/d && echo x > /tmp/d/y"})
    out = await run.ainvoke({"command": "cat /tmp/vigil-note-7f3a /tmp/d/y"})
    assert out.split()[:2] == ["kept", "x"] and not os.path.exists("/tmp/vigil-note-7f3a")
    other = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state2"))
    assert "No such file" in await other.ainvoke({"command": "cat /tmp/vigil-note-7f3a"})


@pytest.mark.parametrize("command", ["nohup sleep 30 > /tmp/log 2>&1 &\necho started", "sleep 30 & echo started", "(sleep 30 &) ; echo started"])
async def test_a_job_left_in_the_background_ends_with_the_command_and_the_model_is_told(tmp_path, command):
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"))
    out = await run.ainvoke({"command": command})
    assert "started" in out and "background" in out and "stopped when the command returned" in out
    assert "sleep 30" not in (await run.ainvoke({"command": "ps -eo args"}))        # and it really is gone


@pytest.mark.parametrize("command", ["echo a && echo b", "echo a 2>&1 | cat", "echo 'R&D' > f; cat f &> /dev/null; echo ok", "sleep 0.1 & wait; echo ok"])
async def test_ordinary_commands_get_no_background_note(tmp_path, command):
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"))
    assert "background" not in await run.ainvoke({"command": command})


def test_the_run_tool_says_that_background_jobs_do_not_survive(tmp_path):
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"))
    assert "background" in run.description and "does not survive" in run.description


async def test_a_timeout_says_what_to_do_instead_of_waiting_in_the_background(tmp_path):
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state", run_timeout=1))
    out = await run.ainvoke({"command": "sleep 20"})
    assert "timed out after 1 s" in out and "smaller" in out and "background" in out


@needs_limits
async def test_shell_variables_reach_bash_untouched_when_limits_are_set(tmp_path):
    r = await run_sandboxed(tmp_path, 'x=abc; echo "${x%c}-${#x}"; [ "$$" -gt 0 ] && echo pid-ok', memory_mb=512, processes=64)
    assert r.output.split() == ["ab-3", "pid-ok"]


@needs_limits
async def test_the_engineers_environment_is_not_pasted_into_a_sandboxed_command(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIL_TEST_SECRET", "hunter2")
    r = await run_sandboxed(tmp_path, 'echo "v=${VIGIL_TEST_SECRET}" "h=${HOME}"', memory_mb=512, processes=64)
    assert "hunter2" not in r.output and r.output.split() == ["v=", f"h={tmp_path.resolve()}"]


async def test_programs_in_sbin_are_on_the_path(tmp_path):
    r = await run_sandboxed(tmp_path, 'echo "PATH=$PATH"')
    assert "PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin\n" in r.output


def tool_dir(tmp_path) -> Path:
    """A directory of extra programs in a place the sandbox hides (like a Homebrew prefix under /home)."""
    tools = tmp_path / "tools"
    (tools / "bin").mkdir(parents=True)
    for name, says in (("hello-tool", "from-the-tool-dir"), ("python3", "the-wrong-python")):
        program = tools / "bin" / name
        program.write_text(f"#!/bin/sh\necho {says}\n")
        program.chmod(0o755)
    return tools


async def test_a_tool_directory_is_visible_read_only_and_comes_last_on_the_path(tmp_path):
    tools, ws = tool_dir(tmp_path), tmp_path / "ws"
    ws.mkdir()
    out = (await run_sandboxed(ws, f"hello-tool; python3 -c 'print(40 + 2)'; touch {tools}/bin/new || echo cannot-write",
                               tools=(tools,))).output
    assert "from-the-tool-dir" in out and "cannot-write" in out and not (tools / "bin" / "new").exists()
    assert "42" in out and "the-wrong-python" not in out          # the system's programs win over a tool directory's
    assert "command not found" in (await run_sandboxed(ws, "hello-tool")).output


def test_tool_directories_are_the_homebrew_prefix_by_default_or_the_ones_named(tmp_path, monkeypatch):
    import vigil.sandbox as sandbox
    tools = tool_dir(tmp_path)
    monkeypatch.setattr(sandbox, "HOMEBREW", tools)
    assert sandbox.tool_dirs("auto") == (tools,)
    monkeypatch.setattr(sandbox, "HOMEBREW", tmp_path / "absent")
    assert sandbox.tool_dirs("auto") == () and sandbox.tool_dirs("") == () and sandbox.tool_dirs("off") == ()
    assert sandbox.tool_dirs(f"{tools}:{tmp_path / 'absent'}") == (tools,)          # a directory that is not there is left out


async def test_the_run_tool_has_the_tool_directories_of_the_settings(tmp_path):
    tools = tool_dir(tmp_path)
    (tmp_path / "ws").mkdir()
    run = make_run(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state", tool_dirs=str(tools)))
    assert "from-the-tool-dir" in await run.ainvoke({"command": "hello-tool"})
