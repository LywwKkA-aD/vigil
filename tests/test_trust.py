import json

from vigil.config import Config
from vigil.trust import is_trusted, revoke, store_path, trust


def config(tmp_path, ws="ws"):
    (tmp_path / ws).mkdir(exist_ok=True)
    return Config.load(None, workspace=tmp_path / ws, state_dir=tmp_path / "state")


def test_nothing_is_trusted_until_the_engineer_trusts_it(tmp_path):
    cfg = config(tmp_path)
    path = cfg.workspace / "AGENTS.md"
    assert not is_trusted(cfg, path, "a" * 64)
    trust(cfg, path, "a" * 64)
    assert is_trusted(cfg, path, "a" * 64)


def test_trust_is_bound_to_the_digest_so_a_changed_file_is_untrusted_again(tmp_path):
    cfg = config(tmp_path)
    path = cfg.workspace / "AGENTS.md"
    trust(cfg, path, "a" * 64)
    assert not is_trusted(cfg, path, "b" * 64)


def test_trust_is_bound_to_the_path_so_the_same_file_in_another_workspace_is_not_trusted(tmp_path):
    cfg, other = config(tmp_path), config(tmp_path, "other")
    trust(cfg, cfg.workspace / "AGENTS.md", "a" * 64)
    assert not is_trusted(other, other.workspace / "AGENTS.md", "a" * 64)


def test_revoke_removes_only_that_record(tmp_path):
    cfg = config(tmp_path)
    one, two = cfg.workspace / "AGENTS.md", cfg.workspace / ".vigil" / "instructions.md"
    trust(cfg, one, "a" * 64)
    trust(cfg, two, "b" * 64)
    assert revoke(cfg, one) is True and revoke(cfg, one) is False
    assert not is_trusted(cfg, one, "a" * 64) and is_trusted(cfg, two, "b" * 64)


def test_the_trust_store_is_private_and_says_which_workspace_a_record_belongs_to(tmp_path):
    cfg = config(tmp_path)
    trust(cfg, cfg.workspace / "AGENTS.md", "a" * 64)
    path = store_path(cfg)
    assert path.parent == cfg.state_dir and path.stat().st_mode & 0o777 == 0o600
    assert cfg.state_dir.stat().st_mode & 0o777 == 0o700
    record = json.loads(path.read_text())[str(cfg.workspace / "AGENTS.md")]
    assert record["sha256"] == "a" * 64 and record["workspace"] == str(cfg.workspace)


def test_a_damaged_trust_store_trusts_nothing_and_can_be_written_again(tmp_path):
    cfg = config(tmp_path)
    cfg.state_dir.mkdir()
    store_path(cfg).write_text("{not json")
    assert not is_trusted(cfg, cfg.workspace / "AGENTS.md", "a" * 64)
    trust(cfg, cfg.workspace / "AGENTS.md", "a" * 64)
    assert is_trusted(cfg, cfg.workspace / "AGENTS.md", "a" * 64)
