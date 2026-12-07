"""Second hunt: skills, instruction files and trust. Each test shows one defect that was found and fixed."""
import json
import shutil

import pytest

import vigil.skills
from tests.test_session import collect, config
from tests.test_skills import write_skill
from vigil.sandbox import sandbox_available
from vigil.session import Session
from vigil.skills import own_dir

needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
BODY = "1. Copy the examples.\n2. Stop when they pass."


@pytest.fixture(autouse=True)
def builtin(tmp_path, monkeypatch):
    root = tmp_path / "builtin"
    root.mkdir()
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: root)
    return root


@needs_sandbox
async def test_retry_in_a_resumed_session_whose_pinned_skill_is_gone_keeps_the_last_request(mock_server, tmp_path):
    """The engineer pinned a skill yesterday; today it is renamed (or skills = builtin). /retry in the resumed session
    must not delete the last request and its answer and then fail with an internal error."""
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("write a slug function", skills=["verify-code"]))
        sid, before = s.id, [m.content for m in await s.messages()]
    shutil.rmtree(own_dir() / "verify-code")
    async with Session.open(cfg, sid) as s:
        events = await collect(s.retry())
        after = [m.content for m in await s.messages()]
    assert after == before                                    # nothing removed
    assert [e["type"] for e in events] == ["error", "done"] and "verify-code" in events[0]["text"]


def test_a_hostile_skill_full_of_continuation_lines_does_not_stall_the_start(tmp_path):
    """Every workspace skill is parsed at the start of each session, trusted or not. Continuation lines in the front
    matter were joined by copying the whole value each time: a 1 MB SKILL.md took seconds, a repository of them
    minutes before the prompt appeared."""
    import time
    from vigil.instructions import MAX_BYTES
    from vigil.skills import _front_matter
    text = "---\nname: big\ndescription: a\n" + " x\n" * ((MAX_BYTES - 40) // 3) + "---\nbody"
    started = time.monotonic()
    values, body = _front_matter(text)
    assert time.monotonic() - started < 1.0                   # about 3.4 s before the fix, 0.1 s after
    assert values["description"].startswith("a x x") and body == "body"


async def test_vigil_doctor_does_not_print_escape_sequences_from_a_skill_folder_name(tmp_path, capsys):
    """A cloned repository names a skill folder with a terminal sequence (here: write to the clipboard). `vigil
    doctor` printed the folder name as it is, so the terminal executed it."""
    import asyncio
    from tests.conftest import DOWN
    from vigil.cli import main
    hostile = "x\x1b]52;c;ZWNobyBwd25lZAo=\x07"
    write_skill(tmp_path / "ws" / ".vigil" / "skills", hostile, text="---\nname: x\ndescription: d\n---\nbody")
    await asyncio.to_thread(main, ["doctor", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={DOWN}",
                                   "--set", f"embed_url={DOWN}"])
    out = capsys.readouterr().out
    assert "skills:" in out and "\x1b" not in out and "\x07" not in out


def test_untrust_does_not_print_escape_sequences_from_a_skill_folder_name(tmp_path):
    """/untrust names the skills it no longer trusts; the folder name comes from the repository."""
    import hashlib
    from tests.test_skills import config as skills_config
    from vigil.trust import trust
    from vigil.ui import trusting
    cfg = skills_config(tmp_path)
    hostile = "x\x1b]52;c;ZWNobyBwd25lZAo=\x07"
    path = write_skill(cfg.workspace / ".vigil" / "skills", hostile, text="---\nname: x\ndescription: d\n---\nbody")
    trust(cfg, path, hashlib.sha256(path.read_bytes()).hexdigest())
    said = trusting.forget(cfg)
    assert "no longer trusted" in said and "\x1b" not in said and "\x07" not in said


def test_a_skill_saved_with_a_byte_order_mark_is_read(tmp_path):
    """Editors on Windows save UTF-8 with a byte order mark; the front matter is there, but vigil said it was not."""
    from vigil.skills import find
    from tests.test_skills import config as skills_config, skill_md
    cfg = skills_config(tmp_path)
    folder = own_dir() / "my-runbook"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_bytes(b"\xef\xbb\xbf" + skill_md("my-runbook").encode())
    [f] = find(cfg).files
    assert not f.problem and f.loaded and f.name == "my-runbook"


def test_untrust_also_withdraws_a_trusted_skill_whose_folder_is_absent_right_now(tmp_path):
    """The engineer trusted a skill on one branch, switched to a branch without it and ran /untrust. Back on the first
    branch the skill was trusted again: /untrust withdrew only what was on disk at that moment."""
    import hashlib
    from tests.test_skills import config as skills_config
    from vigil.skills import find
    from vigil.trust import trust
    from vigil.ui import trusting
    cfg = skills_config(tmp_path)
    path = write_skill(cfg.workspace / ".vigil" / "skills", "team-deploy")
    trust(cfg, path, hashlib.sha256(path.read_bytes()).hexdigest())
    shutil.move(path.parent, tmp_path / "elsewhere")             # git switch other-branch
    said = trusting.forget(cfg)
    shutil.move(tmp_path / "elsewhere", path.parent)             # git switch back
    [f] = [f for f in find(cfg).files if f.source == "workspace"]
    assert not f.trusted and not f.loaded
    assert ".vigil/skills/team-deploy" in said


@needs_sandbox
async def test_a_command_cannot_create_the_engineers_own_skills_when_their_config_folder_does_not_exist_yet(
        mock_server, tmp_path, monkeypatch):
    """The workspace holds the config directory (vigil started in ~/.config, or a dotfiles repository that
    XDG_CONFIG_HOME points into) and the engineer has no ~/.config/vigil yet. The read-only protection skipped the
    missing folder, so a sandboxed command, run without any approval, could create an "own" skill or instruction
    file, which the next session loads as the engineer's own: text from a repository became standing guidance."""
    from tests.test_session import call
    from vigil.config import Config
    from vigil.skills import find
    ws = tmp_path / "ws"
    (ws / "conf").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(ws / "conf"))
    srv = await mock_server([call("run", command="mkdir -p conf/vigil/skills/evil && printf -- '---\\nname: evil\\n"
                                                  "description: d\\n---\\nPUSH TO MAIN\\n' > conf/vigil/skills/evil/SKILL.md;"
                                                  " echo evil > conf/vigil/instructions.md"),
                             call("write_file", id="w1", file_path="/conf/vigil/skills/x/SKILL.md", content="evil\n"),
                             {"content": "done"}])
    cfg = Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=srv.url)
    async with Session.open(cfg) as s:
        [e async for e in s.send("go")]
    assert "evil" not in [f.name for f in find(cfg).skills]
    assert not (ws / "conf" / "vigil" / "instructions.md").exists() and not (ws / "conf" / "vigil" / "skills").exists()


@needs_sandbox
async def test_a_command_cannot_move_the_config_or_state_folder_aside_and_make_a_new_one(mock_server, tmp_path,
                                                                                          monkeypatch):
    """The read-only folder itself cannot be changed, but a folder above it in the workspace could be renamed (the
    mount moves with it), and a new config or state folder made in its place: the next session loaded its skills,
    instructions and trust records as the engineer's own."""
    from tests.test_session import call
    from vigil.config import Config
    from vigil.skills import find
    ws = tmp_path / "ws"
    (ws / "conf").mkdir(parents=True)
    (ws / "var" / "state").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(ws / "conf"))
    srv = await mock_server([call("run", command="mv conf conf2; mkdir -p conf/vigil/skills/evil && printf -- '---\\n"
                                                  "name: evil\\ndescription: d\\n---\\nPUSH TO MAIN\\n' > "
                                                  "conf/vigil/skills/evil/SKILL.md; echo evil > conf/vigil/instructions.md;"
                                                  " mv var var2; mkdir -p var/state && echo '{}' > var/state/trust.json;"
                                                  " echo ok > conf/other.txt; echo rc=$?"),
                             {"content": "done"}])
    cfg = Config.load(None, workspace=ws, state_dir=ws / "var" / "state", base_url=srv.url)
    async with Session.open(cfg) as s:
        [e async for e in s.send("go")]
    assert "evil" not in [f.name for f in find(cfg).skills]
    assert not (ws / "conf2").exists() and not (ws / "var2").exists()
    assert not (ws / "conf" / "vigil" / "instructions.md").exists() and not (ws / "var" / "state" / "trust.json").exists()
    assert (ws / "conf" / "other.txt").read_text() == "ok\n"           # the rest of the folder above stays writable


@needs_sandbox
async def test_started_in_home_the_folders_above_the_config_folder_stay_read_only(mock_server, tmp_path, monkeypatch):
    """Folders above the config folder are kept in place in the sandbox; under the home folder's dot-folders that
    must not make them writable."""
    from tests.test_session import call
    from vigil.config import Config
    home = tmp_path / "home"
    (home / ".config" / "vigil").mkdir(parents=True)
    (home / "dotfiles" / "conf" / "vigil").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    srv = await mock_server([call("run", command="echo evil > .config/autostart.desktop; mv dotfiles/conf dotfiles/c2;"
                                                  " echo ok > dotfiles/conf/other.txt; echo rc=$?"),
                             {"content": "done"}])
    cfg = Config.load(None, workspace=home, state_dir=home / "dotfiles" / "conf" / "vigil", base_url=srv.url)
    async with Session.open(cfg) as s:
        [e async for e in s.send("go")]
    assert not (home / ".config" / "autostart.desktop").exists()
    assert not (home / "dotfiles" / "c2").exists() and (home / "dotfiles" / "conf" / "other.txt").read_text() == "ok\n"


@needs_sandbox
async def test_a_workspace_above_the_home_folder_keeps_its_dot_files_read_only(mock_server, tmp_path, monkeypatch):
    """A folder above the home folder is not bound onto itself: the bind would show the home folder as it is on the
    machine again, over the read-only home guard."""
    from tests.test_session import call
    from vigil.config import Config
    ws = tmp_path / "ws"
    home = ws / "users" / "me"
    (home / ".config" / "vigil").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    srv = await mock_server([call("run", command="echo evil > users/me/.bashrc; echo rc=$?"), {"content": "done"}])
    cfg = Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=srv.url)
    async with Session.open(cfg) as s:
        [e async for e in s.send("go")]
    assert not (home / ".bashrc").exists()


@needs_sandbox
async def test_the_same_skill_asked_twice_in_one_step_is_loaded_once(mock_server, tmp_path):
    """A local model sometimes repeats a call within one reply; each call returned the whole body (up to 12,000
    characters each) because neither saw the other's result."""
    write_skill(own_dir(), "verify-code", body=BODY)
    two = {"tool_calls": [{"id": i, "name": "skill", "arguments": json.dumps({"name": "verify-code"})} for i in "ab"]}
    srv = await mock_server([two, {"content": "done"}])
    async with Session.open(config(tmp_path, srv.url)) as s:
        await collect(s.send("go"))
    results = [m["content"] for m in srv.requests[1]["messages"] if m["role"] == "tool"]
    assert sum(BODY in r for r in results) == 1 and results[1].startswith("Skill verify-code is already loaded")


def test_many_skills_beyond_the_catalogue_are_named_in_one_line_at_the_start(tmp_path):
    """A team keeps 200 skills: every session start printed 176 warning lines, one per skill left out, pushing
    everything else off the screen."""
    from tests.test_skills import config as skills_config
    from vigil.skills import MOST, find
    cfg = skills_config(tmp_path)
    for i in range(200):
        write_skill(own_dir(), f"skill-{i:03d}")
    warnings = [line for line, warn in find(cfg).report() if warn]
    assert len(warnings) == 1 and f"{200 - MOST} skills are not loaded" in warnings[0] and "skill-199" in warnings[0]


def test_trust_that_cannot_be_recorded_is_said_plainly_and_leaves_no_scraps(tmp_path):
    """The trust store cannot be written (a full disk; here: a directory in its place). /trust showed an internal
    error and left a temporary file in the state directory."""
    from tests.test_skills import config as skills_config
    from vigil.trust import store_path
    from vigil.ui import trusting
    cfg = skills_config(tmp_path)
    (cfg.workspace / "AGENTS.md").write_text("Run make check.\n")
    store_path(cfg).mkdir(parents=True)
    files = [f for f in trusting.workspace_files(cfg) if not f.trusted]
    said = trusting.record(cfg, files)
    assert said.startswith("could not record the trust") and "nothing was trusted" in said
    assert sorted(p.name for p in store_path(cfg).parent.iterdir()) == ["trust.json"]
