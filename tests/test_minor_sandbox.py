"""Sandbox gaps left open by the second hunt. Each test shows one defect that was found and fixed."""
from pathlib import Path

import pytest

from vigil.sandbox import run_sandboxed, sandbox_available

needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def home_below(monkeypatch, ws: Path, *parts: str) -> Path:
    """A home folder at ws/<parts>, with vigil's config and state folders where they are by default."""
    home = ws.joinpath(*parts)
    (home / ".config" / "vigil").mkdir(parents=True)
    (home / ".local" / "state" / "vigil").mkdir(parents=True)
    (home / ".bashrc").write_text("# mine\n")
    (home / "proj").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("VIGIL_STATE_DIR", str(home / ".local" / "state" / "vigil"))
    return home


@needs_sandbox
@pytest.mark.parametrize("parts", [("users", "me"), ("data", "users", "me")])
async def test_a_workspace_above_the_home_folder_cannot_move_the_home_away_and_make_a_new_one(tmp_path, monkeypatch,
                                                                                              parts):
    """vigil started above the home folder (in /home, or /): a sandboxed command renamed a folder between the workspace
    and the home folder, so the read-only home guard moved away with it, and made a new home with its own vigil
    instructions and shell start-up file, which the next session and the engineer's shell would load."""
    ws = tmp_path / "ws"
    home = home_below(monkeypatch, ws, *parts)
    top = parts[0]
    r = await run_sandboxed(ws, f"mv {top} moved; echo mv=$?; mkdir -p {'/'.join(parts)}/.config/vigil; "
                                f"echo evil > {'/'.join(parts)}/.config/vigil/instructions.md; "
                                f"echo evil > {'/'.join(parts)}/.bashrc; "
                                f"mv {'/'.join(parts[:-1]) or '.'}/me {'/'.join(parts[:-1]) or '.'}/me2; echo mv2=$?")
    assert "mv=0" not in r.output and "mv2=0" not in r.output
    assert not (ws / "moved").exists() and home.is_dir()
    assert not (home / ".config" / "vigil" / "instructions.md").exists()
    assert (home / ".bashrc").read_text() == "# mine\n"


@needs_sandbox
async def test_above_the_home_folder_dot_files_stay_read_only_and_the_rest_stays_writable(tmp_path, monkeypatch):
    """Keeping the folders above the home folder in place must not show the home as it is on the machine again."""
    ws = tmp_path / "ws"
    home = home_below(monkeypatch, ws, "data", "users", "me")
    r = await run_sandboxed(ws, "h=data/users/me; echo evil > $h/.bashrc; echo evil > $h/.profile; "
                                "echo evil > $h/.config/vigil/instructions.md; echo '{}' > $h/.local/state/vigil/trust.json; "
                                "mkdir $h/.config/autostart; mv $h/.config $h/.c2; "
                                "echo ok > $h/proj/notes.md; echo ok > data/users/other.txt; echo ok > data/top.txt; "
                                "mkdir data/users/you && echo ok > data/users/you/x; echo done")
    assert "done" in r.output
    assert (home / ".bashrc").read_text() == "# mine\n" and not (home / ".profile").exists()
    assert not (home / ".config" / "vigil" / "instructions.md").exists()
    assert not (home / ".local" / "state" / "vigil" / "trust.json").exists()
    assert not (home / ".config" / "autostart").exists() and not (home / ".c2").exists()
    assert (home / "proj" / "notes.md").read_text() == "ok\n"
    assert (ws / "data" / "users" / "other.txt").read_text() == "ok\n" and (ws / "data" / "top.txt").read_text() == "ok\n"
    assert (ws / "data" / "users" / "you" / "x").read_text() == "ok\n"


@needs_sandbox
@pytest.mark.parametrize("inside", [False, True])
async def test_a_workspace_that_is_the_home_folder_or_inside_it_behaves_as_before(tmp_path, monkeypatch, inside):
    home = home_below(monkeypatch, tmp_path, "home")
    ws = home / "proj" if inside else home
    rel = "." if inside else "proj"                  # the top level of the home folder takes no new entries
    r = await run_sandboxed(ws, f"echo ok > {rel}/made.txt; mkdir {rel}/sub && echo ok > {rel}/sub/x; mv {rel}/sub {rel}/s2; "
                                f"echo evil > {home}/.bashrc; echo done")
    assert "done" in r.output and (home / "proj" / "made.txt").read_text() == "ok\n"
    assert (home / "proj" / "s2" / "x").read_text() == "ok\n"
    assert (home / ".bashrc").read_text() == "# mine\n" or inside


@needs_sandbox
async def test_a_workspace_that_is_the_root_folder_still_hides_the_machines_sockets_processes_and_devices(
        tmp_path, monkeypatch):
    """vigil started in /: the workspace bind showed the machine's /run, /tmp, /dev and /proc inside the sandbox, so a
    command, run without approval, could connect to the sockets of the engineer's programs (a terminal's IPC socket
    runs commands outside the sandbox), see every process and write to the machine's /dev/shm and its terminals."""
    import os
    import socket
    home_below(monkeypatch, tmp_path, "home")
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(tmp_path / "ipc.sock"))
    listener.listen(1)
    shm = Path(f"/dev/shm/vigil-test-{os.getpid()}")
    shm.write_text("host\n")
    try:
        r = await run_sandboxed(Path("/"), f"""python3 -I -c "
import os, socket
s = socket.socket(socket.AF_UNIX)
try:
    s.connect('{tmp_path / 'ipc.sock'}'); print('connected')
except OSError:
    print('refused')
print('processes', sum(name.isdigit() for name in os.listdir('/proc')))
print('shm', os.path.exists('{shm}'))
print('sys', bool(os.statvfs('/sys').f_flag & os.ST_RDONLY))
print('run', os.path.exists('/run/user/%d' % os.getuid()))
" """, timeout=60)
    finally:
        listener.close()
        shm.unlink()
    assert "refused" in r.output and "connected" not in r.output
    assert "shm False" in r.output and "sys True" in r.output and "run False" in r.output
    assert int(r.output.split("processes ")[1].split()[0]) < 10
    assert "left in the background" not in r.output


CONNECT = """python3 -I -c "
import socket, sys
for path in sys.argv[1:]:
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(path); print('connected', path)
    except OSError:
        print('refused', path)
" """


@needs_sandbox
async def test_a_command_cannot_reach_programs_through_the_sockets_in_the_workspace(tmp_path, monkeypatch):
    """Started in ~, an ssh ControlMaster socket in ~/.ssh let a sandboxed command, run without approval, open sessions
    on the engineer's servers: a read-only mount does not stop a connect(). A database socket in a project is the
    same: the sandbox has no network, and a socket to a program outside it is network."""
    import socket
    home = home_below(monkeypatch, tmp_path, "home")
    (home / ".ssh").mkdir()
    listeners = []
    for path in (home / ".ssh" / "cm-me@prod:22", home / "proj" / ".pg" / "s.PGSQL.5432"):
        path.parent.mkdir(exist_ok=True)
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(path))
        listener.listen(1)
        listeners.append(listener)
    try:
        r = await run_sandboxed(home, CONNECT + ".ssh/cm-me@prod:22 proj/.pg/s.PGSQL.5432; "
                                "python3 -I -c \"import socket; s = socket.socket(socket.AF_UNIX); s.bind('proj/own.sock'); "
                                "s.listen(1); c = socket.socket(socket.AF_UNIX); c.connect('proj/own.sock'); print('own ok')\"")
    finally:
        for listener in listeners:
            listener.close()
    assert "connected" not in r.output and r.output.count("refused") == 2
    assert "own ok" in r.output                     # a socket the command makes itself works as before


@needs_sandbox
@pytest.mark.parametrize("slow_part", ["_found", "limits_available"])
async def test_esc_and_ctrl_c_are_not_kept_waiting_while_a_command_is_prepared(tmp_path, monkeypatch, slow_part):
    """Each sandboxed command walked the whole workspace in the event loop (1-4 s in a home folder, 7 s in /), and the
    first check for systemd limits ran there too: keys and Ctrl-C waited until it was over. The preparation now runs
    beside the event loop, and stopping the command while it runs stops it before it starts."""
    import asyncio
    import threading
    import time
    import vigil.sandbox as sandbox
    release, finished = threading.Event(), threading.Event()
    original = getattr(sandbox, slow_part)

    def slow(*args, **kwargs):
        try:
            release.wait(5)
            return original(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(sandbox, slow_part, slow)
    task = asyncio.ensure_future(run_sandboxed(tmp_path, "echo ran > ran.txt", memory_mb=200))
    started = time.monotonic()
    await asyncio.sleep(0.2)
    assert time.monotonic() - started < 2                     # the event loop went on meanwhile
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    release.set()
    assert await asyncio.to_thread(finished.wait, 10)
    assert not (tmp_path / "ran.txt").exists()                # stopped before it started


@needs_sandbox
async def test_what_one_command_makes_is_protected_in_the_next_one(tmp_path):
    """The walk is as fresh as before: a repository, an .env file and a socket made by one command are protected in
    the next."""
    first = await run_sandboxed(tmp_path, "mkdir -p sub/.git && echo ref > sub/.git/HEAD && echo KEY=secret > sub/.env "
                                          "&& python3 -I -c \"import socket, os; s = socket.socket(socket.AF_UNIX); "
                                          "s.bind('sub/s.sock')\" && echo made")
    assert "made" in first.output
    r = await run_sandboxed(tmp_path, "echo evil > sub/.git/HEAD; cat sub/.env; echo; " + CONNECT.strip() + " sub/s.sock")
    assert (tmp_path / "sub" / ".git" / "HEAD").read_text() == "ref\n"
    assert "secret" not in r.output and "refused sub/s.sock" in r.output


def env_files(folder: Path, count: int, start: int = 0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(start, start + count):
        (folder / f".env.{i:05d}-service-configuration-for-the-integration-tests").write_text("KEY=secret\n")


@needs_sandbox
async def test_a_repository_with_very_many_env_files_is_refused_plainly_up_to_the_last_file_that_fits(tmp_path):
    """Each .env file adds a mount to bwrap's command line. About 3 thousand of them passed bwrap's own limit of 9000
    arguments and every command failed with bwrap's complaint; about 13 thousand passed the kernel's limit, and the
    run tool raised an error instead of returning a result. The mounts now reach bwrap through a file descriptor, as
    many as bwrap takes still run, and one more is refused with a line that says why and what to do."""
    from vigil.hosttool import make_run
    from vigil.config import Config
    from vigil.sandbox import MAX_OPTIONS, _options, failed_start, sandbox_argv
    folder = tmp_path / "fixtures" / "environments-of-every-service-in-the-monorepo"
    folder.mkdir(parents=True)
    base = len(_options(sandbox_argv(tmp_path, "true"), "true"))
    fits = (MAX_OPTIONS - base) // 3
    env_files(folder, fits)
    assert len(_options(sandbox_argv(tmp_path, "true"), "true")) <= MAX_OPTIONS
    r = await run_sandboxed(tmp_path, f"cat {folder.relative_to(tmp_path)}/.env.00000-*; echo ran", timeout=60)
    assert "ran" in r.output and "secret" not in r.output and r.exit_code == 0
    env_files(folder, 20_000, start=fits)                     # far past the kernel's limit for a command line
    r = await run_sandboxed(tmp_path, "echo ran", timeout=60)
    assert "ran" not in r.output and failed_start(r) and "too many" in failed_start(r)
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state")
    said = await make_run(cfg).ainvoke({"command": "echo ran"})
    assert "could not start" in said and "smaller folder" in said and "vigil doctor" not in said


def user_tools(monkeypatch, tmp_path) -> Path:
    """A home folder whose ~/.local holds a program (pipx, uv tool) beside vigil's own state."""
    home = home_below(monkeypatch, tmp_path, "home")
    monkeypatch.delenv("VIGIL_STATE_DIR")               # vigil's state where it is by default: ~/.local/state/vigil
    (home / ".local" / "state" / "vigil" / "sessions.jsonl").write_text("SESSION HISTORY\n")
    (home / ".local" / "share" / "keyrings").mkdir(parents=True)
    (home / ".local" / "share" / "keyrings" / "login.keyring").write_text("KEYRING\n")
    program = home / ".local" / "bin" / "hello-tool"
    program.parent.mkdir(parents=True)
    program.write_text("#!/bin/sh\necho from-the-bin-folder\n")
    program.chmod(0o755)
    return home


def test_a_tool_prefix_that_holds_vigils_own_folders_is_refused_with_the_bin_folder_to_name(tmp_path, monkeypatch):
    """tool_dirs = ~/.local (for pipx and uv tools) showed ~/.local/share and vigil's session histories in
    ~/.local/state/vigil to every command."""
    from vigil.config import Config
    home = user_tools(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="tool_dirs") as refused:
        Config.load(None, workspace=tmp_path, tool_dirs=f"/opt/x:{home}/.local")
    assert f"{home}/.local/bin" in str(refused.value) and "vigil" in str(refused.value)
    with pytest.raises(ValueError, match="tool_dirs"):          # a folder inside vigil's own is not a tool folder either
        Config.load(None, workspace=tmp_path, tool_dirs=f"{home}/.local/state/vigil")
    with pytest.raises(ValueError, match="tool_dirs"):          # the state folder that the settings name
        Config.load(None, workspace=tmp_path, state_dir=tmp_path / "st" / "vigil", tool_dirs=f"{tmp_path}/st")


@needs_sandbox
async def test_a_bin_folder_named_as_a_tool_directory_is_shown_alone_and_put_on_the_path_as_it_is(tmp_path, monkeypatch):
    from vigil.config import Config
    from vigil.hosttool import make_run
    from vigil.sandbox import tool_dirs
    home = user_tools(monkeypatch, tmp_path)
    (tmp_path / "ws").mkdir()
    cfg = Config.load(None, workspace=tmp_path / "ws", tool_dirs=f"{home}/.local/bin")
    assert tool_dirs(cfg.tool_dirs) == (home / ".local" / "bin",)
    said = await make_run(cfg).ainvoke({"command": f'hello-tool; echo "PATH=$PATH"; cat {home}/.local/state/vigil/*; '
                                                   f"cat {home}/.local/share/keyrings/*; ls {home}/.local"})
    assert "from-the-bin-folder" in said and f":{home}/.local/bin\n" in said
    assert "SESSION HISTORY" not in said and "KEYRING" not in said


@needs_sandbox
async def test_vigil_tools_and_the_environment_sheet_see_the_programs_of_a_bin_folder(tmp_path, monkeypatch):
    from vigil.config import Config
    from vigil.envsheet import environment_section
    from vigil.toolbox import TOOLS, survey
    home = user_tools(monkeypatch, tmp_path)
    (home / ".local" / "bin" / "hello-tool").rename(home / ".local" / "bin" / "yq")
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", tool_dirs=f"{home}/.local/bin")
    there, _ = await survey(cfg, tuple(t for t in TOOLS if t.name == "yq"))
    assert [t.name for t in there] == ["yq"]
    assert "yq" in (await environment_section(cfg) or "")


@needs_sandbox
async def test_above_the_home_folder_files_still_move_between_the_workspace_and_the_folders_kept_in_place(
        tmp_path, monkeypatch):
    """The folders kept in place are mount points: rename() across them fails with EXDEV (as for the folders above a
    config or state folder in the workspace), and mv copies instead, so moving files keeps working."""
    ws = tmp_path / "ws"
    home = home_below(monkeypatch, ws, "users", "me")
    r = await run_sandboxed(ws, "echo a > a.txt && mv a.txt users/me/proj/ && mv users/me/proj/a.txt users/ && "
                                "mkdir d && echo b > d/b && mv d users/ && python3 -I -c \"import os\n"
                                "try:\n    os.rename('users/d', 'd')\nexcept OSError as e:\n    print('rename', e.errno)\" "
                                "&& echo moved")
    assert "moved" in r.output and "rename 18" in r.output
    assert (ws / "users" / "a.txt").read_text() == "a\n" and (ws / "users" / "d" / "b").read_text() == "b\n"
    assert not (home / "proj" / "a.txt").exists()
