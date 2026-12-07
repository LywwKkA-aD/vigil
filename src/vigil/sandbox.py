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
# /usr/sbin and /sbin hold programs a security task runs to check a configuration (sshd -T, iptables-save, ss).
PATH = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

HOMEBREW = Path("/home/linuxbrew/.linuxbrew")         # Homebrew on Linux: under /home, which the sandbox hides


def tool_dirs(setting: str) -> tuple[Path, ...]:
    """The directories of extra programs to show read-only inside the sandbox (Config.tool_dirs): `auto` is the
    Homebrew prefix when there is one, `off` or nothing is none, anything else names the directories, separated
    by `:`. A directory that does not exist is left out."""
    names = [str(HOMEBREW)] if setting == "auto" else [] if setting in ("", "off") else setting.split(":")
    return tuple(Path(name) for name in names if name and Path(name).is_dir())


# Models write bash (arrays, here-strings, [[ ]], process substitution); a plain sh would fail on those.
SHELL = shutil.which("bash") or "/bin/sh"


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None


_SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
# The probe passes only if ${...} reaches the shell as written. Newer systemd-run rewrites ${NAME} and $$ in the
# command from ITS OWN environment, which would break shell syntax and paste the engineer's variables into a
# sandboxed command; --expand-environment=no switches that off, and older versions neither know the option nor rewrite.
_PROBE = ["-p", "MemoryMax=64M", "-p", "TasksMax=16", "--", "sh", "-c", 'vigil_probe=ok; [ "${vigil_probe}" = ok ]']


@functools.lru_cache(maxsize=1)
def _scope() -> tuple[str, ...] | None:
    """The command prefix that starts a transient systemd scope and leaves the command text alone, or None."""
    if shutil.which("systemd-run") is None:
        return None
    for prefix in ([*_SCOPE, "--expand-environment=no"], _SCOPE):
        try:
            probe = subprocess.run([*prefix, *_PROBE], capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        if probe.returncode == 0:
            return tuple(prefix)
    return None


def limits_available() -> bool:
    """Can this user start a transient systemd scope with resource limits?"""
    return _scope() is not None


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


# Runs the command ($1) with the shell ($0), then looks at the sandbox's own process table: everything in it except
# the first process and this shell was left behind by the command, and all of it stops when this shell returns.
_WRAPPER = (
    '"$0" -c "$1"; code=$?; left=0; '
    'for p in /proc/[0-9]*; do p=${p#/proc/}; [ "$p" = 1 ] || [ "$p" = "$$" ] || left=$((left+1)); done; '
    '[ "$left" -gt 0 ] && printf "\\n[note: %s process(es) left in the background were stopped when the command returned; '
    'nothing keeps running between commands]\\n" "$left"; exit $code')


def sandbox_argv(workspace: Path, command: str, *, memory_mb: int = 0, processes: int = 0,
                 scratch: Path | None = None, tools: tuple[Path, ...] = ()) -> list[str]:
    """`scratch`: a directory to show as /tmp, so that files a command leaves there are still there for the next
    command; without it every command gets an empty /tmp. `tools`: directories of extra programs (see tool_dirs),
    shown read-only where they are, their bin and sbin put LAST on the PATH so that the system's programs win."""
    ws = str(workspace)
    path = PATH + "".join(f":{folder / sub}" for folder in tools for sub in ("bin", "sbin") if (folder / sub).is_dir())
    argv: list[str] = []
    if (memory_mb or processes) and limits_available():
        argv += _scope()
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
        *[arg for folder in tools for arg in ("--ro-bind", str(folder), str(folder))],      # also after the tmpfs mounts
        "--bind", ws, ws, "--chdir", ws,              # after the tmpfs mounts: a workspace under /home or /tmp stays visible
        *_protections(workspace),
        "--clearenv", "--setenv", "PATH", path, "--setenv", "HOME", ws, "--setenv", "LANG", "C.UTF-8",
        "--", SHELL, "-c", _WRAPPER, SHELL, command]


async def run_sandboxed(workspace: Path, command: str, *, timeout: float = 120, max_output_bytes: int = 60_000,
                        memory_mb: int = 0, processes: int = 0, scratch: Path | None = None,
                        tools: tuple[Path, ...] = ()) -> ShellResult:
    workspace = Path(workspace).resolve()
    argv = sandbox_argv(workspace, command, memory_mb=memory_mb, processes=processes, scratch=scratch, tools=tools)
    return await run_command(argv, cwd=str(workspace), env=dict(os.environ), timeout=timeout, max_output_bytes=max_output_bytes)
