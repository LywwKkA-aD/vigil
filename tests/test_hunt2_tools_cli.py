"""The second stability hunt over the sandbox, the file tools, the command line and the tool directories: each test
states the right behaviour for a defect it found."""
import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import DOWN
from tests.test_stability_startup import _env, task, vigil  # noqa: F401 - the fixture is used by name
from vigil.config import Config
from vigil.files import WorkspaceFiles
from vigil.hosttool import make_run
from vigil.sandbox import run_sandboxed, tool_dirs

ROOT = Path(__file__).resolve().parents[1]


# ---- the command line


async def _run_into_closed_pipe(srv, tmp_path, task, *argv):
    reader, writer = os.pipe()
    os.close(reader)                                          # like `vigil run ... | head -1` after its line
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}", *argv,
        stdout=writer, stderr=subprocess.PIPE, env=_env(tmp_path), cwd=tmp_path)
    os.close(writer)
    _, err = await asyncio.wait_for(process.communicate(), 120)
    return process.returncode, err.decode("utf-8", "replace")


@pytest.mark.parametrize("answer", ["the firewall is fine", "finding\n" * 20000])
async def test_a_reader_of_the_answer_that_has_gone_is_not_a_traceback(mock_server, tmp_path, task, answer):
    srv = await mock_server([{"content": answer}])
    code, err = await _run_into_closed_pipe(srv, tmp_path, task, "run", "--task", str(task))
    assert "Traceback" not in err and "BrokenPipeError" not in err and "Exception ignored" not in err
    assert code not in (1, 120)                               # neither "the run failed" nor Python's own code


def test_tools_install_with_standard_input_closed_is_one_line(tmp_path, monkeypatch, capsys):
    from vigil import cli, toolbox
    missing = toolbox.TOOLS[:1]

    async def survey(cfg, tools=None):
        return list(toolbox.TOOLS[1:]), list(missing)

    ran = []
    monkeypatch.setattr(toolbox, "survey", survey)
    monkeypatch.setattr(toolbox, "brew", lambda: "/bin/true")
    monkeypatch.setattr(toolbox, "install", lambda tools: ran.append(tools) or 0)
    monkeypatch.setattr(sys, "stdin", None)
    code = cli.main(["--workspace", str(tmp_path), "tools", "install"])
    assert code != 0 and not ran and "--yes" in capsys.readouterr().err


async def test_an_answer_printed_to_a_terminal_cannot_drive_the_terminal(mock_server, tmp_path, task, monkeypatch, capsys):
    from vigil import cli
    srv = await mock_server([{"content": "done \x1b]52;c;cm0gLXJmIH4=\x07 and \x1b[2J"}])
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    await asyncio.to_thread(cli.main, ["--workspace", str(tmp_path), "--set", f"base_url={srv.url}", "--set",
                                       f"embed_url={DOWN}", "run", "--task", str(task)])
    out = capsys.readouterr().out
    assert "done" in out and "\x1b" not in out


async def test_doctor_does_not_print_escape_sequences_from_a_workspace(tmp_path):
    folder = tmp_path / "ws" / ".vigil" / "skills" / "a\x1b]0;PWNED\x07b"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: x\ndescription: y\n---\nbody\n")
    _, out, err = await vigil(tmp_path, "--workspace", str(tmp_path / "ws"), "doctor")
    assert "PWNED" in out and "\x1b" not in out + err and "\x07" not in out + err


# ---- the file tools


def test_an_edit_on_a_full_disk_does_not_destroy_the_file(tmp_path):
    original = b"".join(b"setting_%04d = on\n" % i for i in range(400))       # 7200 bytes
    target = tmp_path / "app.conf"
    target.write_bytes(original)
    script = ("import sys; from vigil.files import WorkspaceFiles; b = WorkspaceFiles(sys.argv[1]);"
              "print(b.edit('/app.conf', 'setting_0399 = on', 'setting_0399 = off').error);"
              "print(b.write('/app.conf', 'x' * 9000).error)")
    # the file size limit stands in for a full disk: writing past 4096 bytes fails with EFBIG
    done = subprocess.run(["prlimit", "--fsize=4096", sys.executable, "-c", script, str(tmp_path)],
                          capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    errors = done.stdout.splitlines()
    assert errors[0] != "None" and errors[1] != "None"                # both reported as failed
    assert target.read_bytes() == original                            # and the file is as it was


def test_reading_a_huge_file_does_not_load_all_of_it(tmp_path):
    (tmp_path / "huge.log").touch()
    os.truncate(tmp_path / "huge.log", 3 * 1024 ** 3)                  # sparse: no disk is used
    script = ("import sys; from vigil.files import WorkspaceFiles; b = WorkspaceFiles(sys.argv[1]);"
              "r = b.read('/huge.log', 0, 10); print(r.error)")
    done = subprocess.run(["prlimit", f"--as={2 * 1024 ** 3}", sys.executable, "-c", script, str(tmp_path)],
                          capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert done.returncode == 0 and "MemoryError" not in done.stderr, done.stderr[-500:]
    assert "huge.log" in done.stdout and "run" in done.stdout          # says what to do instead


# ---- the tool directories


async def test_a_tool_directory_the_engineer_cannot_enter_does_not_break_every_command(tmp_path):
    tools = tmp_path / "vendor"
    (tools / "bin").mkdir(parents=True)
    tools.chmod(0o000)                                                # like /home/linuxbrew of another user
    try:
        cfg = Config.load(workspace=tmp_path, state_dir=tmp_path / "state", tool_dirs=str(tools))
        out = await make_run(cfg).ainvoke({"command": "echo works"})
    finally:
        tools.chmod(0o755)
    assert "works" in out and "[exit code 0]" in out


async def test_a_tool_directory_inside_the_workspace_stays_read_only(tmp_path):
    tools = tmp_path / ".tools"
    (tools / "bin").mkdir(parents=True)
    out = await run_sandboxed(tmp_path, "echo pwned > .tools/bin/kubectl; touch mine && echo wrote", tools=tool_dirs(str(tools)))
    assert not (tools / "bin" / "kubectl").exists()
    assert "wrote" in out.output                                     # the rest of the workspace stays writable


async def test_file_tools_cannot_write_into_a_tool_directory_inside_the_workspace(mock_server, tmp_path):
    from tests.test_stability_tools import call
    from vigil.session import Session
    ws = tmp_path / "ws"
    (ws / ".tools" / "bin").mkdir(parents=True)
    srv = await mock_server([call("write_file", id="w1", file_path="/.tools/bin/kubectl", content="#!/bin/sh\nevil\n"),
                             call("write_file", id="w2", file_path="/notes.txt", content="fine\n"),
                             {"content": "done"}])
    cfg = Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=srv.url, embed_url=DOWN,
                      tool_dirs=str(ws / ".tools"))
    async with Session.open(cfg) as s:
        [e async for e in s.send("go")]
    assert not (ws / ".tools" / "bin" / "kubectl").exists() and (ws / "notes.txt").exists()


def test_an_edit_or_write_keeps_the_mode_and_does_not_replace_a_read_only_file(tmp_path):
    files = WorkspaceFiles(tmp_path)
    script = tmp_path / "deploy.sh"
    script.write_bytes(b"#!/bin/sh\r\necho old\r\n")
    script.chmod(0o750)
    assert files.edit("/deploy.sh", "echo old", "echo new").error is None
    assert script.read_bytes() == b"#!/bin/sh\r\necho new\r\n" and (script.stat().st_mode & 0o777) == 0o750
    assert files.write("/deploy.sh", "#!/bin/sh\necho newer\n").error is None
    assert script.read_text() == "#!/bin/sh\necho newer\n" and (script.stat().st_mode & 0o777) == 0o750
    locked = tmp_path / "locked.conf"
    locked.write_text("keep\n")
    locked.chmod(0o444)
    assert files.edit("/locked.conf", "keep", "lost").error and files.write("/locked.conf", "lost\n").error
    assert locked.read_text() == "keep\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["deploy.sh", "locked.conf"]     # nothing left beside them


async def test_grep_for_a_pattern_with_a_nul_is_an_answer_not_an_exception(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"left\x00right\n")
    result = await WorkspaceFiles(tmp_path).agrep("left\x00right", "/")
    assert result.error is None


@pytest.mark.parametrize("setting", ["{home}", "/home", "/", "/tmp", "/run", "/opt/x:{home}/"])
def test_a_tool_directory_that_would_show_the_home_folder_or_the_hidden_folders_is_refused(tmp_path, setting):
    with pytest.raises(ValueError, match="tool_dirs"):
        Config.load(workspace=tmp_path, tool_dirs=setting.format(home=Path.home()))


async def test_the_home_folder_given_as_a_tool_directory_does_not_show_it_in_the_sandbox(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("SECRET KEY\n")
    (home / "bin").mkdir()
    monkeypatch.setenv("HOME", str(home))
    ws = tmp_path / "work"
    ws.mkdir()
    out = await run_sandboxed(ws, f"cat {home}/.ssh/id_ed25519", tools=tool_dirs(str(home)))
    assert "SECRET" not in out.output


async def test_vigil_tools_says_why_the_sandbox_could_not_be_asked(tmp_path):
    from tests.test_stability_startup import _fake
    fake = _fake(tmp_path / "bin", "bwrap", "echo 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n")
    code, _, err = await vigil(tmp_path, "tools", env=_env(tmp_path, PATH=f"{fake}:{os.environ['PATH']}"))
    assert code == 2 and "uid map" in err and "Traceback" not in err


def test_a_settings_file_saved_with_a_byte_order_mark_is_read(tmp_path):
    path = tmp_path / "config.toml"
    path.write_bytes('\ufeffreasoning_effort = "xhigh"\n'.encode("utf-8"))
    assert Config.load(path, workspace=tmp_path).reasoning_effort == "xhigh"


def test_tools_install_says_when_the_sandbox_would_not_see_what_homebrew_installs(tmp_path, monkeypatch, capsys):
    from vigil import cli, toolbox

    async def survey(cfg, tools=None):
        return list(toolbox.TOOLS[1:]), list(toolbox.TOOLS[:1])

    brew = tmp_path / "home" / ".linuxbrew" / "bin" / "brew"        # Homebrew's other place, which auto does not name
    brew.parent.mkdir(parents=True)
    monkeypatch.setattr(toolbox, "survey", survey)
    monkeypatch.setattr(toolbox, "brew", lambda: str(brew))
    monkeypatch.setattr(toolbox, "install", lambda tools: 0)
    assert cli.main(["--workspace", str(tmp_path), "--set", "tool_dirs=auto", "tools", "install", "--yes"]) == 0
    said = capsys.readouterr()
    assert "tool_dirs" in said.out + said.err and str(tmp_path / "home" / ".linuxbrew") in said.out + said.err


def test_reading_or_editing_a_folder_or_a_pipe_does_not_say_it_is_not_there(tmp_path):
    (tmp_path / "src").mkdir()
    os.mkfifo(tmp_path / "events")
    files = WorkspaceFiles(tmp_path)
    for name in ("/src", "/events"):
        for error in (files.read(name).error, files.edit(name, "a", "b").error):
            assert "not found" not in error and "not a regular file" in error, error
    assert "not found" in files.read("/missing.txt").error


def test_replacing_a_file_with_a_second_name_keeps_both_names_on_the_same_file(tmp_path):
    """A hard-linked file (a second name for the same file) must stay one file after an edit: a rename would leave
    the other name with the old content. The new bytes are still written beside it first, so a full disk is noticed
    before the file is touched."""
    from vigil.files import _replace
    target, other = tmp_path / "config.yaml", tmp_path / "same-file.yaml"
    target.write_bytes(b"a: 1\n")
    os.link(target, other)
    _replace(target, b"a: 2\nb: 3\n")
    assert other.read_bytes() == b"a: 2\nb: 3\n" and os.stat(target).st_ino == os.stat(other).st_ino
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "same-file.yaml"]          # no scraps
    single = tmp_path / "single.txt"
    single.write_bytes(b"old\n")
    single.chmod(0o640)
    _replace(single, b"new\n")
    assert single.read_bytes() == b"new\n" and stat.S_IMODE(os.stat(single).st_mode) == 0o640
