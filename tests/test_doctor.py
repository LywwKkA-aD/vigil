import asyncio

from vigil.cli import main
from vigil.config import Config
from vigil.doctor import run_checks


def by_name(checks):
    return {c.name: c for c in checks}


async def test_all_checks_pass_with_the_model_endpoint_up(mock_server, tmp_path):
    srv = await mock_server([])
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url)
    checks = await run_checks(cfg)
    assert [c.name for c in checks] == ["python", "bwrap", "sandbox has no network", "sandbox cannot write outside the workspace",
                                        "sandbox limits", "rg", "state directory", "workspace", "model endpoint", "tracing off"]
    failed = [(c.name, c.detail) for c in checks if not c.ok and c.required]
    assert failed == [] and not by_name(checks)["rg"].required          # ripgrep is optional: a warning, not a failure
    assert "mock" in by_name(checks)["model endpoint"].detail and (tmp_path / "state").stat().st_mode & 0o777 == 0o700


async def test_endpoint_down_fails_that_check_and_the_others_still_report(tmp_path):
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url="http://127.0.0.1:9/v1")
    checks = by_name(await run_checks(cfg))
    assert not checks["model endpoint"].ok
    assert checks["model endpoint"].detail == "model server is not reachable at http://127.0.0.1:9/v1; check that it is running"
    assert checks["python"].ok and checks["bwrap"].ok and checks["state directory"].ok and len(checks) == 10


async def test_missing_workspace_is_reported(tmp_path):
    cfg = Config.load(None, workspace=tmp_path / "nope", state_dir=tmp_path / "state", base_url="http://127.0.0.1:9/v1")
    assert not by_name(await run_checks(cfg))["workspace"].ok


async def test_tracing_switched_on_by_hand_is_reported(mock_server, tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    srv = await mock_server([])
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url)
    assert not by_name(await run_checks(cfg))["tracing off"].ok


async def test_cli_doctor_prints_every_check_and_exits_1_on_failure(mock_server, tmp_path, capsys):
    srv = await mock_server([])
    code = await asyncio.to_thread(main, ["doctor", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}"])
    out = capsys.readouterr().out
    assert code == 0 and len(out.strip().splitlines()) == 10 and "FAIL" not in out
    code = await asyncio.to_thread(main, ["doctor", "--workspace", str(tmp_path), "--set", "base_url=http://127.0.0.1:9/v1"])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL  model endpoint" in out and "not reachable" in out


def test_doctor_asks_for_the_python_the_project_needs():
    import re
    import tomllib
    from pathlib import Path

    import vigil.doctor
    needs = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]["requires-python"]
    major, minor = map(int, re.fullmatch(r">=(\d+)\.(\d+)", needs).groups())
    assert vigil.doctor.PYTHON == (major, minor)
