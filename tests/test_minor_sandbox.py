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
