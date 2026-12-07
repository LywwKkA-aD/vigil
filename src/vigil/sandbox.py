"""Commands run inside bubblewrap: no network, the file system read-only, only the workspace writable, `.git`
read-only, the contents of `.env*` files hidden. Where a systemd user session exists, each command also gets a
memory and a process-count limit (a transient scope)."""
import functools
import os
import shutil
import subprocess
from pathlib import Path

from vigil.shell import ShellResult, run_command

_SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".tox", "target"}
_HIDDEN = ("/home", "/root", "/tmp", "/run")          # replaced by empty directories inside the sandbox

# Models write bash (arrays, here-strings, [[ ]], process substitution); a plain sh would fail on those.
SHELL = shutil.which("bash") or "/bin/sh"


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None


@functools.lru_cache(maxsize=1)
def limits_available() -> bool:
    """Can this user start a transient systemd scope with resource limits?"""
    if shutil.which("systemd-run") is None:
        return False
    try:
        probe = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "MemoryMax=64M",
                                "-p", "TasksMax=16", "--", "true"], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _protections(workspace: Path) -> list[str]:
    args: list[str] = []
    git = workspace / ".git"
    if git.exists():
        args += ["--ro-bind", str(git), str(git)]
    covered: set[str] = set()
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for name in files:
            if not name.startswith(".env"):
                continue
            target = Path(os.path.realpath(os.path.join(root, name)))     # an .env that is a link: hide what it points to
            inside = target.is_relative_to(workspace)
            if not target.is_file() or str(target) in covered:
                continue
            if not inside and any(target.is_relative_to(hidden) for hidden in _HIDDEN):
                continue                                                  # not visible in the sandbox anyway
            covered.add(str(target))
            args += ["--ro-bind", "/dev/null", str(target)]
    return args


def sandbox_argv(workspace: Path, command: str, *, memory_mb: int = 0, processes: int = 0,
                 scratch: Path | None = None) -> list[str]:
    """`scratch`: a directory to show as /tmp, so that files a command leaves there are still there for the next
    command; without it every command gets an empty /tmp."""
    ws = str(workspace)
    argv: list[str] = []
    if (memory_mb or processes) and limits_available():
        argv += ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
        if memory_mb:
            argv += ["-p", f"MemoryMax={memory_mb}M", "-p", "MemorySwapMax=0"]
        if processes:
            argv += ["-p", f"TasksMax={processes}"]
        argv += ["--"]
    return argv + [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        *(["--bind", str(scratch), "/tmp"] if scratch else ["--tmpfs", "/tmp"]),
        "--tmpfs", "/run", "--tmpfs", "/home", "--tmpfs", "/root",
        "--bind", ws, ws, "--chdir", ws,              # after the tmpfs mounts: a workspace under /home or /tmp stays visible
        *_protections(workspace),
        "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", ws, "--setenv", "LANG", "C.UTF-8",
        "--", SHELL, "-c", command]


async def run_sandboxed(workspace: Path, command: str, *, timeout: float = 120, max_output_bytes: int = 60_000,
                        memory_mb: int = 0, processes: int = 0, scratch: Path | None = None) -> ShellResult:
    workspace = Path(workspace).resolve()
    argv = sandbox_argv(workspace, command, memory_mb=memory_mb, processes=processes, scratch=scratch)
    return await run_command(argv, cwd=str(workspace), env=dict(os.environ), timeout=timeout, max_output_bytes=max_output_bytes)
