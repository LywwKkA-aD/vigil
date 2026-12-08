"""Messages that told the engineer something untrue or left something out, and two small tool defects."""
import pytest

import vigil.skills
from tests.test_skills import config, trust_skill, workspace_skills, write_skill
from vigil import instructions, skills
from vigil.skills import own_dir
from vigil.ui import trusting


@pytest.fixture(autouse=True)
def builtin(tmp_path, monkeypatch):
    root = tmp_path / "builtin"
    root.mkdir()
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: root)
    return root


# ---- 1. /trust of a workspace skill that the next session will not load

@pytest.mark.parametrize("holder", ["built-in", "own"])
def test_trust_of_a_workspace_skill_named_like_a_built_in_or_own_one_says_it_will_not_load(tmp_path, builtin, holder):
    """/trust said "loaded from the next session"; the next session kept the other skill and warned at its start."""
    cfg = config(tmp_path)
    write_skill(builtin if holder == "built-in" else own_dir(), "verify-code")
    write_skill(workspace_skills(cfg), "verify-code", description="Team way.")
    write_skill(workspace_skills(cfg), "team-deploy")
    pending = [f for f in trusting.workspace_files(cfg) if not f.trusted]
    said = trusting.record(cfg, pending)
    later = {f.shown: f for f in skills.find(cfg).files if f.source == "workspace"}
    assert later[".vigil/skills/team-deploy"].loaded and not later[".vigil/skills/verify-code"].loaded
    assert "team-deploy" in said and "loaded from the next session" in said
    assert f"verify-code is trusted but will not be loaded: a workspace skill cannot replace the {holder} skill" in said


def test_trust_of_only_unloadable_files_does_not_promise_loading(tmp_path, builtin):
    cfg = config(tmp_path)
    write_skill(builtin, "verify-code")
    write_skill(workspace_skills(cfg), "verify-code")
    said = trusting.record(cfg, [f for f in trusting.workspace_files(cfg) if not f.trusted])
    assert "loaded from the next session" not in said and "will not be loaded" in said


def test_trust_under_a_setting_that_keeps_the_files_out_says_so_instead_of_loaded(tmp_path, builtin):
    cfg = config(tmp_path, skills="off", instructions="user")
    (cfg.workspace / "AGENTS.md").write_text("Never push to main.\n")
    write_skill(workspace_skills(cfg), "team-deploy")
    said = trusting.record(cfg, [f for f in trusting.workspace_files(cfg) if not f.trusted])
    assert "loaded from the next session" not in said
    assert "AGENTS.md is trusted but will not be loaded: instructions = user" in said
    assert "team-deploy is trusted but will not be loaded: skills = off" in said


# ---- 2. the start-up report offers /trust for what a setting keeps out anyway

@pytest.mark.parametrize("setting", ["off", "builtin"])
def test_untrusted_workspace_skills_under_skills_not_all_are_not_offered_for_trust(tmp_path, builtin, setting):
    cfg = config(tmp_path, skills=setting)
    write_skill(workspace_skills(cfg), "team-deploy")
    write_skill(workspace_skills(cfg), "team-test")
    found = skills.find(cfg)
    lines = [line for line, _ in found.report() if "team-" in line]
    assert len(lines) == 1 and "/trust" not in lines[0] and f"skills = {setting}" in lines[0]
    assert all("/trust" not in found.state(f) for f in found.files)


@pytest.mark.parametrize("setting", ["user", "off"])
def test_untrusted_workspace_instructions_under_instructions_not_all_are_not_offered_for_trust(tmp_path, setting):
    cfg = config(tmp_path, instructions=setting)
    (cfg.workspace / "AGENTS.md").write_text("Never push to main.\n")
    (cfg.workspace / ".vigil").mkdir()
    (cfg.workspace / ".vigil" / "instructions.md").write_text("Use the staging cluster.\n")
    found = instructions.find(cfg)
    lines = [line for line, _ in found.report()]
    workspace = [line for line in lines if "AGENTS.md" in line or "instructions.md" in line]
    assert len(workspace) == 1 and "/trust" not in workspace[0] and f"instructions = {setting}" in workspace[0]
    assert all("/trust" not in f.state(setting) for f in found.files)


def test_untrusted_workspace_files_under_all_are_still_offered_for_trust(tmp_path, builtin):
    cfg = config(tmp_path)
    (cfg.workspace / "AGENTS.md").write_text("Never push to main.\n")
    write_skill(workspace_skills(cfg), "team-deploy")
    lines = [line for line, _ in [*skills.find(cfg).report(), *instructions.find(cfg).report()]]
    assert sum("/trust" in line for line in lines) == 2


# ---- 3. `vigil run` said nothing about untrusted workspace files or broken own skills

@pytest.mark.skipif(not __import__("vigil.sandbox").sandbox.sandbox_available(), reason="bwrap is not installed")
async def test_vigil_run_prints_the_start_warnings_on_stderr_only(mock_server, tmp_path, capsys):
    import asyncio
    import json
    from vigil.cli import main
    srv = await mock_server([{"content": "The answer is 4."}])
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("Never push to main.\n")
    write_skill(own_dir(), "broken\x1b]52;c;aGk=\x07", text="no front matter here")
    out = tmp_path / "out.json"
    code = await asyncio.to_thread(main, ["run", "--task", "-", "--workspace", str(ws), "--json", str(out),
                                          "--set", f"base_url={srv.url}"], "what is 2+2?")
    printed = capsys.readouterr()
    assert code == 0 and printed.out == "The answer is 4.\n"
    assert "AGENTS.md" in printed.err and "/trust" in printed.err and "broken" in printed.err
    assert "\x1b" not in printed.err and "\x07" not in printed.err
    assert json.loads(out.read_text())["answer"] == "The answer is 4."


# ---- 4. the requirement check sent the model back for a requirement whose write the engineer rejected

@pytest.mark.skipif(not __import__("vigil.sandbox").sandbox.sandbox_available(), reason="bwrap is not installed")
async def test_a_requirement_whose_write_the_engineer_rejected_is_not_sent_back(mock_server, tmp_path):
    """The engineer said no to writing report.json; the grader marked "write report.json" unmet and the model was
    told to fix it, e.g. with the run tool, which asks no one."""
    import json
    from vigil.config import Config
    from vigil.session import Session
    write = {"tool_calls": [{"id": "w1", "name": "write_file",
                             "arguments": json.dumps({"file_path": "/report.json", "content": "{}"})}]}
    unmet = {"content": json.dumps([{"item": 1, "met": False, "evidence": "report.json was not written"}])}
    srv = await mock_server([{"content": '["write the result to report.json"]'}, write,
                             {"content": "You declined the write; the result is: no hosts."}, unmet,
                             {"content": "Created report.json with the run tool."}, unmet])
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config.load(None, workspace=ws, base_url=srv.url, state_dir=tmp_path / "state", ask_writes=True,
                      check_ran_code=False, check_requirements=True)
    async with Session.open(cfg) as session:
        events = [e async for e in session.send("Audit the hosts and write the result to `report.json`.")]
        waiting = [e["id"] for e in events if e["type"] == "approval_request"]
        assert waiting
        events = [e async for e in session.resume({i: {"type": "reject", "message": "no"} for i in waiting})]
    sent = [m["content"] for r in srv.requests for m in r["messages"][-1:]
            if m["role"] == "user" and m["content"].startswith("Before this answer is accepted")]
    assert sent == []
    assert [e for e in events if e["type"] == "answer"][-1]["text"] == "You declined the write; the result is: no hosts."


# ---- 5. a file with CR-only line endings (classic Mac OS, some exports)

def test_an_edit_over_several_lines_of_a_cr_only_file_is_found_and_keeps_its_line_endings(tmp_path):
    """read_file shows the lines split, so the model's old text has LF where the file has CR: "not found"."""
    from vigil.files import WorkspaceFiles
    files = WorkspaceFiles(tmp_path)
    (tmp_path / "old.csv").write_bytes(b"host,port\ra,22\rb,80 \xff\r")
    assert files.edit("/old.csv", "host,port\na,22\n", "host,port\na,2222\nc,443\n").error is None
    assert (tmp_path / "old.csv").read_bytes() == b"host,port\ra,2222\rc,443\rb,80 \xff\r"
    assert files.edit("/old.csv", "c,443", "c,443\nd,8443").error is None       # a one-line edit adding lines
    assert (tmp_path / "old.csv").read_bytes() == b"host,port\ra,2222\rc,443\rd,8443\rb,80 \xff\r"
    (tmp_path / "mixed.txt").write_bytes(b"one\r\ntwo\rthree\rfour\n")             # a lone CR among other ends
    assert files.edit("/mixed.txt", "two\nthree", "2\n3").error is None
    assert (tmp_path / "mixed.txt").read_bytes() == b"one\r\n2\r3\rfour\n"
