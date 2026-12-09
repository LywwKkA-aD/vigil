import asyncio

from vigil.cli import main
from vigil.config import Config
from vigil.doctor import run_checks
from tests.conftest import DOWN


def by_name(checks):
    return {c.name: c for c in checks}


async def test_all_checks_pass_with_the_model_endpoint_up(mock_server, tmp_path):
    srv = await mock_server([])
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url, embed_url=DOWN)
    checks = await run_checks(cfg)
    assert [c.name for c in checks] == ["python", "bwrap", "sandbox has no network", "sandbox cannot write outside the workspace",
                                        "sandbox limits", "rg", "sandbox tools", "state directory", "workspace", "model endpoint", "tracing off", "web search",
                                        "embedding endpoint", "document index", "instruction files", "skills"]
    failed = [(c.name, c.detail) for c in checks if not c.ok and c.required]
    assert failed == [] and not by_name(checks)["rg"].required          # ripgrep is optional: a warning, not a failure
    assert "mock" in by_name(checks)["model endpoint"].detail and (tmp_path / "state").stat().st_mode & 0o777 == 0o700


async def test_endpoint_down_fails_that_check_and_the_others_still_report(tmp_path):
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url="http://127.0.0.1:9/v1", embed_url=DOWN)
    checks = by_name(await run_checks(cfg))
    assert not checks["model endpoint"].ok
    assert checks["model endpoint"].detail == "model server is not reachable at http://127.0.0.1:9/v1; check that it is running"
    assert checks["python"].ok and checks["bwrap"].ok and checks["state directory"].ok and len(checks) == 16


async def test_missing_workspace_is_reported(tmp_path):
    cfg = Config.load(None, workspace=tmp_path / "nope", state_dir=tmp_path / "state", base_url="http://127.0.0.1:9/v1",
                      embed_url=DOWN)
    assert not by_name(await run_checks(cfg))["workspace"].ok


async def test_tracing_switched_on_by_hand_is_reported(mock_server, tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    srv = await mock_server([])
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url, embed_url=DOWN)
    assert not by_name(await run_checks(cfg))["tracing off"].ok


async def test_cli_doctor_prints_every_check_and_exits_1_on_failure(mock_server, tmp_path, capsys):
    srv = await mock_server([])
    code = await asyncio.to_thread(main, ["doctor", "--workspace", str(tmp_path), "--set", f"base_url={srv.url}",
                                          "--set", f"embed_url={DOWN}"])
    out = capsys.readouterr().out
    assert code == 0 and len(out.strip().splitlines()) == 16 and "FAIL" not in out
    assert "warn  embedding endpoint" in out and "warn  document index" in out          # optional: warnings only
    code = await asyncio.to_thread(main, ["doctor", "--workspace", str(tmp_path), "--set", "base_url=http://127.0.0.1:9/v1",
                                          "--set", f"embed_url={DOWN}"])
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


async def test_embedding_endpoint_and_index_checks(mock_server, embed_server, tmp_path):
    from vigil.index.embed import Embedder
    from vigil.index.store import Index
    srv = await mock_server([])
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=srv.url, embed_url=embed_server.url,
                      data_dir=tmp_path / "data")
    checks = by_name(await run_checks(cfg))
    assert checks["embedding endpoint"].ok and "64 numbers" in checks["embedding endpoint"].detail
    assert not checks["document index"].ok and not checks["document index"].required
    assert "vigil docs add" in checks["document index"].detail
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n\n" + "text " * 50)
    idx = Index(tmp_path / "data" / "index.db")
    idx.add_source("a", tmp_path / "docs")
    idx.sync("a")
    assert "1 chunks without vectors" in by_name(await run_checks(cfg))["document index"].detail
    with Embedder(embed_server.url, cfg.embed_model) as embedder:
        idx.embed_pending(embedder)
    idx.close()
    check = by_name(await run_checks(cfg))["document index"]
    assert check.ok and "1 document sets, 1 documents, 1 chunks" in check.detail
    (tmp_path / "data" / "index.db").write_bytes(b"garbage" * 1000)
    check = by_name(await run_checks(cfg))["document index"]
    assert not check.ok and "cannot be read" in check.detail


async def test_instruction_files_are_listed_with_their_sizes_and_whether_they_are_trusted(tmp_path):
    from vigil.instructions import user_file
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=DOWN, embed_url=DOWN)
    check = by_name(await run_checks(cfg))["instruction files"]
    assert check.ok and not check.required and "none" in check.detail
    user_file().parent.mkdir(parents=True)
    user_file().write_text("x" * 1500)
    (tmp_path / "AGENTS.md").write_text("y" * 300)
    check = by_name(await run_checks(cfg))["instruction files"]
    assert not check.ok and not check.required
    assert f"{user_file()} (1.5 KB, loaded)" in check.detail and "AGENTS.md (0.3 KB, not trusted: /trust)" in check.detail


async def test_skills_are_listed_with_their_source_and_size(tmp_path, monkeypatch):
    import vigil.skills
    from tests.test_skills import write_skill
    from vigil.skills import own_dir
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: builtin)
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state", base_url=DOWN, embed_url=DOWN)
    check = by_name(await run_checks(cfg))["skills"]
    assert check.ok and not check.required and check.detail == "none"
    write_skill(builtin, "verify-code")
    write_skill(own_dir(), "verify-code")
    write_skill(tmp_path / ".vigil" / "skills", "team-deploy")
    check = by_name(await run_checks(cfg))["skills"]
    assert not check.ok and not check.required
    assert "verify-code (own, 0.1 KB, loaded, replaces the built-in one)" in check.detail
    assert "team-deploy (workspace, 0.1 KB, not trusted: /trust)" in check.detail
