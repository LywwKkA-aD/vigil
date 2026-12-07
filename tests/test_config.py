import pytest

from pathlib import Path

from vigil.config import Config


def test_defaults_match_the_design(tmp_path):
    cfg = Config.load(None, workspace=tmp_path)
    assert cfg.base_url == "http://127.0.0.1:8091/v1"
    assert (cfg.reasoning_effort, cfg.temperature, cfg.top_p, cfg.top_k) == ("high", 0.6, 0.95, 20)
    assert cfg.context_tokens == 131072 and cfg.run_limit == 150 and cfg.run_timeout == 120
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


def test_overrides_given_as_text_are_converted_to_the_type_of_the_setting(tmp_path):
    from vigil.config import parse_overrides
    got = parse_overrides(["top_k=40", "temperature=0.2", "ask_writes=true", "check_ran_code=no", "reasoning_effort=xhigh",
                           f"workspace={tmp_path}", "base_url=http://127.0.0.1:9/v1"])
    assert got == {"top_k": 40, "temperature": 0.2, "ask_writes": True, "check_ran_code": False, "reasoning_effort": "xhigh",
                   "workspace": tmp_path, "base_url": "http://127.0.0.1:9/v1"}


@pytest.mark.parametrize("bad", ["top_k=many", "ask_writes=perhaps", "nonsense=1", "no-equals-sign"])
def test_bad_overrides_are_refused_with_the_name_in_the_message(bad):
    from vigil.config import parse_overrides
    with pytest.raises(ValueError, match=bad.split("=")[0]):
        parse_overrides([bad])


def test_unknown_thinking_level_is_refused(tmp_path):
    with pytest.raises(ValueError, match="reasoning_effort"):
        Config.load(None, workspace=tmp_path, reasoning_effort="low")


def test_default_settings_file_is_read_from_the_config_directory(tmp_path, monkeypatch):
    from vigil.config import default_config_path
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert default_config_path() is None
    (tmp_path / "vigil").mkdir()
    (tmp_path / "vigil" / "config.toml").write_text('model = "other"\n')
    assert Config.load(default_config_path()).model == "other"


def test_index_settings_have_defaults_and_the_data_dir_comes_from_the_environment(tmp_path, monkeypatch):
    cfg = Config.load(None, workspace=tmp_path)
    assert cfg.embed_url == "http://127.0.0.1:8092/v1" and cfg.embed_model == "Qwen3-Embedding-0.6B"
    monkeypatch.setenv("VIGIL_DATA_DIR", str(tmp_path / "data"))
    assert Config.load(None, workspace=tmp_path).data_dir == tmp_path / "data"
    monkeypatch.delenv("VIGIL_DATA_DIR")
    assert Config.load(None, workspace=tmp_path).data_dir == Path.home() / ".local/share/vigil"


def test_tests_never_use_the_real_data_dir():
    import os
    assert "VIGIL_DATA_DIR" in os.environ and "state-default" not in os.environ["VIGIL_DATA_DIR"]


def test_thinking_is_sent_back_by_default_and_can_be_switched_off(tmp_path):
    assert Config.load(None, workspace=tmp_path).send_thinking == "all"
    assert Config.load(None, workspace=tmp_path, send_thinking="off").send_thinking == "off"
    with pytest.raises(ValueError, match="send_thinking"):
        Config.load(None, workspace=tmp_path, send_thinking="tail")


def test_instruction_files_are_all_used_by_default_and_the_setting_takes_only_known_values(tmp_path):
    assert Config.load(None, workspace=tmp_path).instructions == "all"
    assert Config.load(None, workspace=tmp_path, instructions="off").instructions == "off"
    with pytest.raises(ValueError, match="instructions must be one of all, user, off"):
        Config.load(None, workspace=tmp_path, instructions="none")


def test_the_prompt_rules_are_v2_by_default_and_v1_can_be_chosen_for_measurement(tmp_path):
    assert Config.load(None, workspace=tmp_path).prompt == "v2"
    assert Config.load(None, workspace=tmp_path, prompt="v1").prompt == "v1"
    with pytest.raises(ValueError, match="prompt must be one of v2, v1"):
        Config.load(None, workspace=tmp_path, prompt="v3")


def test_tool_result_hints_are_on_by_default_and_the_setting_takes_only_on_or_off(tmp_path):
    assert Config.load(None, workspace=tmp_path).hints == "on"
    assert Config.load(None, workspace=tmp_path, hints="off").hints == "off"
    with pytest.raises(ValueError, match="hints must be one of on, off"):
        Config.load(None, workspace=tmp_path, hints="true")


def test_answer_checks_are_on_by_default_switch_off_by_text_and_take_only_true_or_false(tmp_path):
    from vigil.config import parse_overrides
    assert Config.load(None, workspace=tmp_path).answer_checks is True
    assert parse_overrides(["answer_checks=off"]) == {"answer_checks": False}
    assert Config.load(None, workspace=tmp_path, **parse_overrides(["answer_checks=off"])).answer_checks is False
    f = tmp_path / "vigil.toml"
    f.write_text('answer_checks = "off"\n')                    # a string in the file would read as true
    with pytest.raises(ValueError, match="answer_checks must be true or false"):
        Config.load(f, workspace=tmp_path)


def test_skills_are_all_used_by_default_and_the_setting_takes_only_known_values(tmp_path):
    assert Config.load(None, workspace=tmp_path).skills == "all"
    assert Config.load(None, workspace=tmp_path, skills="builtin").skills == "builtin"
    assert Config.load(None, workspace=tmp_path, skills="off").skills == "off"
    with pytest.raises(ValueError, match="skills must be one of builtin, all, off"):
        Config.load(None, workspace=tmp_path, skills="none")


def test_skill_hints_are_off_by_default_and_the_setting_takes_only_on_or_off(tmp_path):
    assert Config.load(None, workspace=tmp_path).skill_hints == "off"
    assert Config.load(None, workspace=tmp_path, skill_hints="on").skill_hints == "on"
    with pytest.raises(ValueError, match="skill_hints must be one of off, on"):
        Config.load(None, workspace=tmp_path, skill_hints="yes")


def test_tool_directories_default_to_auto_and_must_be_absolute(tmp_path):
    assert Config.load(None, workspace=tmp_path).tool_dirs == "auto"
    assert Config.load(None, workspace=tmp_path, tool_dirs="/opt/tools:/usr/local/extra").tool_dirs == "/opt/tools:/usr/local/extra"
    with pytest.raises(ValueError, match="tool_dirs must be auto, off or absolute directories"):
        Config.load(None, workspace=tmp_path, tool_dirs="tools/bin")
