import os
import socket
import time
from pathlib import Path

import pytest

from vigil.sandbox import SandboxShellBackend, sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


@pytest.fixture
def box(tmp_path):
    return SandboxShellBackend(tmp_path)


def test_command_runs_in_the_workspace_and_can_write_there(box, tmp_path):
    r = box.execute("pwd && echo data > made.txt && cat made.txt")
    assert r.exit_code == 0 and str(tmp_path) in r.output and "data" in r.output
    assert (tmp_path / "made.txt").read_text() == "data\n"


def test_writes_outside_the_workspace_fail(box, tmp_path):
    outside = Path.home() / f".vigil-sandbox-test-{os.getpid()}"
    r = box.execute(f"touch /etc/vigil-test; echo etc=$?; mkdir -p {outside.parent} && touch {outside}; ls /etc/vigil-test")
    assert "etc=1" in r.output and not Path("/etc/vigil-test").exists()
    assert not outside.exists()                       # whatever was written went to the empty tmpfs home


def test_real_home_is_not_visible(box):
    marker = Path.home() / ".ssh"
    r = box.execute(f"ls -a {Path.home()} 2>&1; echo home=$HOME")
    assert ".ssh" not in r.output or not marker.exists()
    assert ".bashrc" not in r.output


def test_no_network_not_even_the_hosts_loopback(box):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        r = box.execute(f"python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 2)\" 2>&1; echo rc=$?")
    finally:
        listener.close()
    assert "rc=1" in r.output


def test_environment_is_clean(box, monkeypatch):
    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/user/1000/agent")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-leak")
    r = box.execute("env")
    assert "SSH_AUTH_SOCK" not in r.output and "do-not-leak" not in r.output and "PATH=" in r.output


def test_command_that_never_ends_is_killed_at_the_timeout(tmp_path):
    box = SandboxShellBackend(tmp_path, timeout=2)
    t = time.monotonic()
    r = box.execute("sleep 30; echo finished")
    assert time.monotonic() - t < 6 and "finished" not in r.output and r.exit_code != 0
    assert "timed out" in r.output.lower()


def test_huge_output_is_capped(tmp_path):
    box = SandboxShellBackend(tmp_path, max_output_bytes=20_000)
    r = box.execute("head -c 5000000 /dev/zero | tr '\\0' 'x'")
    assert len(r.output) < 30_000 and r.truncated


def test_quotes_and_shell_syntax_survive_the_wrapping(box):
    r = box.execute("""for i in 1 2; do echo "it's $i"; done | wc -l""")
    assert r.output.strip().splitlines()[0].strip() == "2"


def test_git_directory_is_read_only_inside_the_sandbox(box, tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    r = box.execute("cat .git/HEAD; rm -rf .git 2>&1; echo x > .git/HEAD 2>&1; echo rc=$?")
    assert "refs/heads/main" in r.output and "rc=0" not in r.output
    assert (tmp_path / ".git" / "HEAD").read_text() == "ref: refs/heads/main\n"


def test_env_files_read_as_empty_inside_the_sandbox(box, tmp_path):
    (tmp_path / ".env").write_text("DB_PASSWORD=hunter2\n")
    (tmp_path / "svc").mkdir()
    (tmp_path / "svc" / ".env.production").write_text("TOKEN=abc123\n")
    r = box.execute("cat .env svc/.env.production; grep -r hunter2 . ; echo end")
    assert "hunter2" not in r.output and "abc123" not in r.output and "end" in r.output
    assert (tmp_path / ".env").read_text() == "DB_PASSWORD=hunter2\n"
