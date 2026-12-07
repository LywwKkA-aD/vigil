from pathlib import Path

from vigil.config import Config


def test_defaults_match_the_design(tmp_path):
    cfg = Config.load(None, workspace=tmp_path)
    assert cfg.base_url == "http://127.0.0.1:8091/v1"
    assert (cfg.reasoning_effort, cfg.temperature, cfg.top_p, cfg.top_k) == ("high", 0.6, 0.95, 20)
    assert cfg.context_tokens == 180224 and cfg.run_limit == 40 and cfg.run_timeout == 120
    assert cfg.engine == "strata" and cfg.ask_writes is False
    assert cfg.check_ran_code is True and cfg.check_requirements is False
    assert cfg.workspace == tmp_path


def test_file_values_are_overridden_by_keyword_overrides(tmp_path):
    f = tmp_path / "vigil.toml"
    f.write_text('base_url = "http://127.0.0.1:9999/v1"\nrun_limit = 7\nengine = "llamacpp"\n')
    cfg = Config.load(f, workspace=tmp_path, run_limit=3)
    assert cfg.base_url == "http://127.0.0.1:9999/v1" and cfg.engine == "llamacpp" and cfg.run_limit == 3


def test_unknown_key_and_bad_engine_are_rejected(tmp_path):
    import pytest
    f = tmp_path / "vigil.toml"
    f.write_text("no_such_key = 1\n")
    with pytest.raises(ValueError, match="no_such_key"):
        Config.load(f, workspace=tmp_path)
    with pytest.raises(ValueError, match="engine"):
        Config.load(None, workspace=tmp_path, engine="other")


def test_state_dir_comes_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIL_STATE_DIR", str(tmp_path / "st"))
    assert Config.load(None, workspace=tmp_path).state_dir == tmp_path / "st"
    monkeypatch.delenv("VIGIL_STATE_DIR")
    assert Config.load(None, workspace=tmp_path).state_dir == Path.home() / ".local/state/vigil"
