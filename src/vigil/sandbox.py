"""Commands run inside bubblewrap: no network, the file system read-only, only the workspace writable, every `.git`
in it (the folder of a repository, the file of a worktree or submodule, at any depth) read-only, the contents of `.env*` files hidden,
its sockets closed. A workspace that holds the engineer's home folder (vigil started in ~ or /)
keeps the home folder's dot-files and dot-folders read-only: shell start-up files, ~/.ssh, and vigil's own
instructions and trust records under ~/.config and ~/.local, which no command may change without an approval. Where a systemd user session exists, each command also gets a
memory and a process-count limit (a transient scope)."""
import functools
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

from vigil.config import tool_dir_problem
from vigil.shell import ShellResult, run_command

_SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".tox", "target"}
_HIDDEN = ("/home", "/root", "/tmp", "/run")          # replaced by empty directories inside the sandbox
# /usr/sbin and /sbin hold programs a security task runs to check a configuration (sshd -T, iptables-save, ss).
PATH = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

HOMEBREW = Path("/home/linuxbrew/.linuxbrew")         # Homebrew on Linux: under /home, which the sandbox hides


def tool_dirs(setting: str) -> tuple[Path, ...]:
    """The directories of extra programs to show read-only inside the sandbox (Config.tool_dirs): `auto` is the
    Homebrew prefix when there is one, `off` or nothing is none, anything else names the directories, separated
    by `:`. A directory that does not exist or cannot be entered is left out (os.path.isdir: Path.is_dir raises
    PermissionError, for example on the Homebrew prefix of another user). A directory named bin or sbin is shown by
    itself and put on the PATH as it is (~/.local/bin, without the rest of ~/.local); any other is a prefix."""
    names = [str(HOMEBREW)] if setting == "auto" else [] if setting in ("", "off") else setting.split(":")
    return tuple(Path(name) for name in names if name and os.path.isdir(name) and os.access(name, os.R_OK | os.X_OK)
                 and tool_dir_problem(name) is None)


# Models write bash (arrays, here-strings, [[ ]], process substitution); a plain sh would fail on those.
SHELL = shutil.which("bash") or "/bin/sh"


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None


_REFUSED = "sandbox: "                                # vigil's own reason not to start the sandbox, as bwrap's has "bwrap: "


def failed_start(result: ShellResult) -> str | None:
    """bwrap's own complaint (or vigil's) when the sandbox did not start (the command never ran), else None."""
    first = result.output.lstrip().partition("\n")[0]
    return first.strip()[:200] if result.exit_code != 0 and first.startswith(("bwrap: ", _REFUSED)) else None


async def sandbox_problem() -> str | None:
    """Why sandboxed commands cannot run on this machine, in one line for the engineer; None when the sandbox starts.
    bwrap can be installed and still fail, for example when AppArmor forbids user namespaces."""
    if not sandbox_available():
        return "bwrap is not installed, so the run tool cannot work; install the bubblewrap package"
    with tempfile.TemporaryDirectory(prefix="vigil-check-") as box:
        result = await run_sandboxed(Path(box), "echo started", timeout=5, max_output_bytes=4000)
    if result.exit_code == 0 and "started" in result.output:
        return None
    why = failed_start(result) or ("it did not answer within 5 s" if result.timed_out else f"exit code {result.exit_code}")
    return f"the sandbox does not start here, so the run tool cannot work: {why}; `vigil doctor` shows more"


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


def _system(workspace: Path, scratch: Path | None = None) -> list[tuple[Path, list[str]]]:
    """The machine's own folders that the workspace holds (vigil started in /): its sockets (/run, /tmp), devices and
    terminals (/dev), processes (/proc) and kernel settings (/sys) are not files to work on, and through them a command
    could reach the engineer's programs outside the sandbox. Each is laid again over the workspace as it is for any
    other workspace."""
    tmp = ["--bind", str(scratch), "/tmp"] if scratch else ["--tmpfs", "/tmp"]
    return [(Path(folder), args) for folder, args in (
        ("/dev", ["--dev", "/dev"]), ("/proc", ["--proc", "/proc"]), ("/sys", ["--ro-bind", "/sys", "/sys"]),
        ("/run", ["--tmpfs", "/run"]), ("/tmp", tmp)) if Path(folder).is_relative_to(workspace) and Path(folder) != workspace]


def home_inside(workspace: Path) -> Path | None:
    """The engineer's home folder, if the workspace holds it."""
    home = Path.home().resolve()
    return home if home.is_relative_to(workspace) and home.is_dir() else None


def _home_guard(workspace: Path) -> list[str]:
    """The top level of the home folder read-only (no new ~/.bash_login either), its other entries writable again.
    A workspace above the home folder (/home, /) first gets every folder between it and the home folder bound onto
    itself: a mount point cannot be renamed, so a command cannot move the home folder, and the guard with it, aside
    and make a new home folder in its place. These binds come BEFORE the guard: laid over it, they would show the
    home folder as it is on the machine again, its dot-files writable."""
    home = home_inside(workspace)
    if home is None:
        return []
    args: list[str] = []
    system = [folder for folder, _ in _system(workspace)]       # laid anew in the sandbox: a bind would show the machine's
    for folder in reversed(home.parents):
        if folder.is_relative_to(workspace) and folder != workspace and not any(folder.is_relative_to(s) for s in system):
            args += ["--bind", str(folder), str(folder)]
    args += ["--ro-bind", str(home), str(home)]
    try:
        entries = sorted(os.scandir(home), key=lambda entry: entry.name)
    except OSError:
        return args
    for entry in entries:
        if not entry.name.startswith(".") and not entry.is_symlink():   # a link's target is not the home's to open
            args += ["--bind", entry.path, entry.path]
    return args


def kept_read_only(workspace: Path, state_dir: Path | None = None, tools: tuple[Path, ...] = ()) -> list[Path]:
    """What no command or file tool may change although it lies in the workspace: vigil's own instructions, skills and
    trust records (its config folder and state folder), the tool directories (programs the engineer also runs outside
    the sandbox), and, when the workspace holds the home folder, what the home's
    dot-files and dot-folders lead to when they are links (dot-files kept in ~/dotfiles, as stow does)."""
    workspace = Path(workspace).resolve()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil"
    default_state = Path(os.environ.get("VIGIL_STATE_DIR") or Path.home() / ".local/state/vigil")
    candidates = [config, default_state, *([state_dir] if state_dir else [])]
    for folder in candidates:          # missing, it could not be kept: a command would create own skills and instructions
        real = Path(os.path.realpath(folder))
        if not real.exists() and real.is_relative_to(workspace) and real != workspace:
            try:
                real.mkdir(mode=0o700, parents=True, exist_ok=True)
            except OSError:
                pass
    candidates += tools                # after the loop: vigil never creates a tool folder
    home = home_inside(workspace)
    if home is not None:
        try:
            candidates += [Path(entry.path) for entry in os.scandir(home) if entry.name.startswith(".") and entry.is_symlink()]
        except OSError:
            pass
    kept: list[Path] = []
    for candidate in candidates:
        real = Path(os.path.realpath(candidate))
        if (real.exists() and real.is_relative_to(workspace) and not workspace.is_relative_to(real)
                and not (home and home.is_relative_to(real)) and real not in kept):
            kept.append(real)
    return kept


def _held_in_place(workspace: Path, kept: list[Path]) -> list[Path]:
    """The folders between the workspace and a kept folder that a command could rename: the read-only mount moves
    with its folder, and a new config or state folder made where it was would be loaded as the engineer's own. A
    folder that is a mount point cannot be renamed, so each is bound onto itself. A bind shows the folder as it is on
    the machine, so none is bound that holds the home folder (that would undo the home guard), and under the home
    folder only what the home guard leaves writable (its non-dot entries): binding a dot-folder would make it writable."""
    home = home_inside(workspace)
    held: list[Path] = []
    for path in kept:
        for folder in reversed(path.parents):
            if not folder.is_relative_to(workspace) or folder == workspace or folder in held:
                continue
            if home is not None and home.is_relative_to(folder):
                continue                        # the home folder itself or above it
            if home is not None and folder.is_relative_to(home):
                if folder.relative_to(home).parts[0].startswith("."):
                    continue                    # read-only under the home guard: renaming in it fails already
            held.append(folder)
    return held


def _protections(workspace: Path, state_dir: Path | None = None, tools: tuple[Path, ...] = ()) -> list[str]:
    args: list[str] = _home_guard(workspace)
    kept = kept_read_only(workspace, state_dir, tools)
    for folder in _held_in_place(workspace, kept):                # before the read-only binds inside them
        args += ["--bind", str(folder), str(folder)]
    for path in kept:                                             # before the .env hiding below, which must stay on top
        args += ["--ro-bind", str(path), str(path)]
    return args + _found(workspace)


def _found(workspace: Path) -> list[str]:
    """What a walk of the workspace finds: every .git read-only, and over every .env* file and every socket /dev/null.
    A socket leads to a program outside the sandbox (an ssh ControlMaster socket in ~/.ssh opens sessions on the
    engineer's servers), and a read-only mount does not stop a connect(); the sandbox has no network, so it has none
    of these either. The .git binds come first: a later bind of a folder would show the files hidden in it again."""
    repos: list[str] = []
    hidden: list[str] = []
    covered: set[str] = set()
    system = {str(folder) for folder, _ in _system(workspace)}     # not shown in the sandbox as they are on the machine
    folders = [str(workspace)]
    while folders:
        try:
            with os.scandir(folders.pop()) as listing:
                entries = list(listing)
        except OSError:
            continue
        for entry in entries:
            try:
                is_dir = entry.is_dir()                              # follows a link, as os.walk does
                if entry.name == ".git":
                    target = os.path.realpath(entry.path)            # a link: protect what it points to, if inside
                    if target not in covered and Path(target).is_relative_to(workspace) and os.path.exists(target):
                        covered.add(target)
                        repos += ["--ro-bind", target, target]
                    continue
                if is_dir:
                    if not entry.is_symlink() and entry.name not in _SKIP_DIRS and entry.path not in system:
                        folders.append(entry.path)
                elif entry.name.startswith(".env"):
                    target = Path(os.path.realpath(entry.path))      # an .env that is a link: hide what it points to
                    if not target.is_file() or str(target) in covered:
                        continue
                    if not target.is_relative_to(workspace) and any(target.is_relative_to(h) for h in _HIDDEN):
                        continue                                     # not visible in the sandbox anyway
                    covered.add(str(target))
                    hidden += ["--ro-bind", "/dev/null", str(target)]
                elif (not entry.is_file(follow_symlinks=False) and not entry.is_symlink()
                      and stat.S_ISSOCK(entry.stat(follow_symlinks=False).st_mode) and entry.path not in covered):
                    covered.add(entry.path)
                    hidden += ["--ro-bind", "/dev/null", entry.path]
            except OSError:
                continue
    return repos + hidden


# The largest file a sandboxed command may write: a runaway writer (`yes > out.txt`, a loop appending to a log) stops
# with "File size limit exceeded" instead of filling the engineer's disk within the command's time limit.
MAX_FILE_BYTES = 4 * 1024 ** 3

# Runs the command ($1) with the shell ($0), then looks at the sandbox's own process table: everything in it except
# the first process and this shell was left behind by the command, and all of it stops when this shell returns.
_WRAPPER = (
    f'ulimit -f {MAX_FILE_BYTES // 1024}; '          # in blocks of 1024 bytes in bash
    '"$0" -c "$1"; code=$?; left=0; '
    'for p in /proc/[0-9]*; do p=${p#/proc/}; [ "$p" = 1 ] || [ "$p" = "$$" ] || left=$((left+1)); done; '
    '[ "$left" -gt 0 ] && printf "\\n[note: %s process(es) left in the background were stopped when the command returned; '
    'nothing keeps running between commands]\\n" "$left"; exit $code')


def sandbox_argv(workspace: Path, command: str, *, memory_mb: int = 0, processes: int = 0,
                 scratch: Path | None = None, state_dir: Path | None = None, tools: tuple[Path, ...] = ()) -> list[str]:
    """`scratch`: a directory to show as /tmp, so that files a command leaves there are still there for the next
    command; without it every command gets an empty /tmp. `tools`: directories of extra programs (see tool_dirs),
    shown read-only where they are, their bin and sbin (or the folder itself, when it is a bin or sbin) put LAST on
    the PATH so that the system's programs win."""
    ws = str(workspace)
    path = PATH + "".join(f":{program_dir}" for folder in tools for program_dir in (
        [folder] if folder.name in ("bin", "sbin") else [folder / sub for sub in ("bin", "sbin") if os.path.isdir(folder / sub)]))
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
        *[arg for _, args in _system(workspace, scratch) for arg in args],
        *_protections(workspace, state_dir, tools),
        "--clearenv", "--setenv", "PATH", path, "--setenv", "HOME", ws, "--setenv", "LANG", "C.UTF-8",
        *_command_line(command)]


def _command_line(command: str) -> list[str]:
    """The end of bwrap's command line: the program it starts in the sandbox."""
    return ["--", SHELL, "-c", _WRAPPER, SHELL, command]


# bwrap takes at most 9000 arguments in all (8996 options through --args, measured with bubblewrap 0.11); a workspace
# that needs more mounts than that is refused before bwrap would fail on it.
MAX_OPTIONS = 8900


def _options(argv: list[str], command: str) -> list[str]:
    """bwrap's options in a command line made by sandbox_argv: what lies between bwrap and the program it starts."""
    return argv[argv.index("bwrap") + 1:len(argv) - len(_command_line(command))]


async def run_sandboxed(workspace: Path, command: str, *, timeout: float = 120, max_output_bytes: int = 60_000,
                        memory_mb: int = 0, processes: int = 0, scratch: Path | None = None,
                        state_dir: Path | None = None, tools: tuple[Path, ...] = ()) -> ShellResult:
    # The walk of the workspace (seconds in a home folder) and the first check for systemd limits run beside the event
    # loop, afresh for every command: keys and Ctrl-C are answered meanwhile, and stopping here stops before the start.
    from vigil.files import detached                  # here: deepagents, which it imports, is slow to load for `vigil tools`

    def prepare() -> tuple[Path, list[str]]:
        resolved = Path(workspace).resolve()
        return resolved, sandbox_argv(resolved, command, memory_mb=memory_mb, processes=processes, scratch=scratch,
                                      state_dir=state_dir, tools=tools)

    resolved, argv = await detached(prepare)
    options = _options(argv, command)
    if len(options) > MAX_OPTIONS:
        return ShellResult(f"{_REFUSED}too many .env files, sockets and repositories in the workspace to hide them all "
                           f"({len(options) // 3} mounts, at most about {MAX_OPTIONS // 3}); start vigil in a smaller "
                           "folder\n", 1)
    # The options reach bwrap through a file descriptor (--args), not its command line: thousands of .env files would
    # push the command line past the kernel's limit, and the command could not even be started. The descriptor is a
    # file in memory that a small sh opens for bwrap by its /proc path, since run_command passes on no descriptors.
    fd = os.memfd_create("vigil-bwrap-options", os.MFD_CLOEXEC)
    try:
        view = memoryview(b"".join(os.fsencode(option) + b"\0" for option in options))
        while view:
            view = view[os.write(fd, view):]
        bwrap = argv.index("bwrap")
        launch = [*argv[:bwrap], "/bin/sh", "-c", 'exec bwrap --args 3 "$@" 3<"$0"', f"/proc/{os.getpid()}/fd/{fd}",
                  *_command_line(command)]
        return await run_command(launch, cwd=str(resolved), env=dict(os.environ), timeout=timeout,
                                 max_output_bytes=max_output_bytes)
    finally:
        os.close(fd)
