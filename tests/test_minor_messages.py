"""Messages that told the engineer something untrue or left something out, and two small tool defects."""
import pytest

import vigil.skills
from tests.test_skills import config, trust_skill, workspace_skills, write_skill
from vigil import skills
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
