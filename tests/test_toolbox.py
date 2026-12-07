import asyncio

import pytest

import vigil.toolbox as toolbox
from tests.conftest import DOWN
from vigil.cli import main
from vigil.config import Config
from vigil.doctor import run_checks
from vigil.envsheet import EXTRA, OPTIONAL
from vigil.sandbox import sandbox_available
from vigil.toolbox import TOOLS, Tool, install_line, survey

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
SMALL = (Tool("hello-tool", "hello", "says hello"), Tool("surely-absent-tool", "absent-formula", "is never there"))


def setup(tmp_path, **more) -> Config:
    tools = tmp_path / "tools"
    (tools / "bin").mkdir(parents=True)
    program = tools / "bin" / "hello-tool"
    program.write_text("#!/bin/sh\necho hello\n")
    program.chmod(0o755)
    (tmp_path / "ws").mkdir()
    return Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state", tool_dirs=str(tools), embed_url=DOWN, **more)


async def test_the_survey_tells_which_tools_the_sandbox_has_and_which_it_lacks(tmp_path):
    there, missing = await survey(setup(tmp_path), SMALL)
    assert [t.name for t in there] == ["hello-tool"] and [t.name for t in missing] == ["surely-absent-tool"]


def test_the_install_line_names_the_formulas_for_homebrew_or_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(toolbox, "brew", lambda: "/opt/brew/bin/brew")
    assert install_line(SMALL[1:]) == "brew install absent-formula"
    monkeypatch.setattr(toolbox, "brew", lambda: None)
    assert "Homebrew" in install_line(SMALL[1:]) and "absent-formula" in install_line(SMALL[1:])


def test_every_tool_the_environment_sheet_can_name_is_in_the_catalogue_once():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names)) and set(EXTRA) <= set(names)
    assert {"gawk", "yq", "shellcheck", "kubectl"} <= set(names) & set(OPTIONAL)
    assert all(t.formula and t.use and len(t.use) < 70 for t in TOOLS)


async def test_doctor_warns_about_missing_tools_and_gives_the_command(mock_server, tmp_path, monkeypatch):
    srv = await mock_server([])
    monkeypatch.setattr(toolbox, "TOOLS", SMALL)
    monkeypatch.setattr(toolbox, "brew", lambda: "/opt/brew/bin/brew")
    check = {c.name: c for c in await run_checks(setup(tmp_path, base_url=srv.url))}["sandbox tools"]
    assert not check.ok and not check.required
    assert check.detail == "1 of 2 there; missing: surely-absent-tool; to install: vigil tools install (runs: brew install absent-formula)"
    monkeypatch.setattr(toolbox, "TOOLS", SMALL[:1])
    check = {c.name: c for c in await run_checks(setup(tmp_path / "second", base_url=srv.url))}["sandbox tools"]
    assert check.ok and check.detail == "all 1 there"


async def test_vigil_tools_lists_them_and_install_runs_homebrew_for_the_missing_ones(tmp_path, monkeypatch, capsys):
    cfg = setup(tmp_path)
    fake = tmp_path / "brew"
    fake.write_text(f"#!/bin/sh\necho \"$@\" > {tmp_path}/brew-args\n")
    fake.chmod(0o755)
    monkeypatch.setattr(toolbox, "TOOLS", SMALL)
    monkeypatch.setattr(toolbox, "brew", lambda: str(fake))
    common = ["--workspace", str(cfg.workspace), "--set", f"tool_dirs={cfg.tool_dirs}", "--set", f"state_dir={cfg.state_dir}"]
    assert await asyncio.to_thread(main, ["tools", *common]) == 0
    out = capsys.readouterr().out
    assert "there    hello-tool" in out and "missing  surely-absent-tool" in out and "is never there" in out
    assert "vigil tools install" in out
    assert await asyncio.to_thread(main, ["tools", "install", "--yes", *common]) == 0
    assert (tmp_path / "brew-args").read_text().split() == ["install", "absent-formula"]
    monkeypatch.setattr(toolbox, "brew", lambda: None)
    assert await asyncio.to_thread(main, ["tools", "install", "--yes", *common]) == 2
    assert "Homebrew" in capsys.readouterr().err


async def test_keys_typed_before_the_install_question_do_not_answer_it(tmp_path, monkeypatch, capsys):
    import builtins
    import sys
    import termios
    cfg = setup(tmp_path)
    monkeypatch.setattr(toolbox, "TOOLS", SMALL)
    monkeypatch.setattr(toolbox, "brew", lambda: "/opt/brew/bin/brew")
    monkeypatch.setattr(toolbox, "install", lambda missing: 0)
    order = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr(termios, "tcflush", lambda fd, queue: order.append(("flush", queue)))
    monkeypatch.setattr(builtins, "input", lambda prompt="": order.append(("ask", prompt)) or "n")
    common = ["--workspace", str(cfg.workspace), "--set", f"tool_dirs={cfg.tool_dirs}", "--set", f"state_dir={cfg.state_dir}"]
    assert await asyncio.to_thread(main, ["tools", "install", *common]) == 1
    assert order == [("flush", termios.TCIFLUSH), ("ask", "Install now? [y/N] ")]
