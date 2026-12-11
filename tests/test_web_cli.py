"""`vigil web …` and a web session without a search server of the engineer's own: vigil's SearXNG is started for the
session and stopped after it. A small program stands in for SearXNG (tests/test_web_managed.py)."""
import asyncio
import sys

import pytest

import vigil.cli
from tests.conftest import DOWN
from tests.test_web_managed import FAKE, Runner
from vigil.cli import main
from vigil.config import Config
from vigil.web.managed import Managed


@pytest.fixture
def own(tmp_path, monkeypatch):
    """vigil's own search server is the stand-in, kept under the test's folder."""
    script = tmp_path / "fake_searxng.py"
    script.write_text(FAKE)
    made = []

    def managed(cfg):
        made.append(Managed(tmp_path / "data" / "searxng", command=[sys.executable, "-I", str(script)], runner=Runner()))
        return made[-1]

    monkeypatch.setattr(vigil.cli, "_managed", managed)
    yield Managed(tmp_path / "data" / "searxng")
    Managed(tmp_path / "data" / "searxng").stop()


def where(tmp_path) -> list[str]:
    (tmp_path / "none.toml").touch()
    return ["--workspace", str(tmp_path), "--config", str(tmp_path / "none.toml"), "--set", f"state_dir={tmp_path / 'state'}",
            "--set", f"data_dir={tmp_path / 'data'}"]


def test_status_says_what_is_there_and_how_to_get_it(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(vigil.cli, "_managed", lambda cfg: Managed(tmp_path / "data" / "searxng", runner=Runner()))
    assert main(["web", *where(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "not installed" in out and "vigil web install" in out and "130 MB" in out


def test_install_asks_first_and_installs_on_yes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(vigil.cli, "_managed", lambda cfg: Managed(tmp_path / "data" / "searxng", runner=Runner()))
    monkeypatch.setattr(vigil.cli, "_confirmed", lambda question: False)
    assert main(["web", "install", *where(tmp_path)]) == 1 and not Managed(tmp_path / "data" / "searxng").installed()
    assert main(["web", "install", "--yes", *where(tmp_path)]) == 0 and Managed(tmp_path / "data" / "searxng").installed()
    assert main(["web", *where(tmp_path)]) == 0 and "installed" in capsys.readouterr().out


def test_start_status_stop_by_hand(tmp_path, capsys, own):
    assert main(["web", "start", *where(tmp_path)]) == 0
    assert "http://127.0.0.1:" in capsys.readouterr().out and own.running()
    assert main(["web", *where(tmp_path)]) == 0 and f"running at {own.running()}" in capsys.readouterr().out
    assert main(["web", "stop", *where(tmp_path)]) == 0 and own.running() is None
    assert main(["web", "stop", *where(tmp_path)]) == 0 and "not running" in capsys.readouterr().out


async def test_a_web_run_starts_vigils_own_server_and_stops_it_afterwards(mock_server, tmp_path, own, capsys):
    srv = await mock_server([{"content": "done"}])
    argv = [*where(tmp_path), "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}", "--set", "web_confirm=session",
            "run", "--task", "-", "--web"]
    assert await asyncio.to_thread(main, argv, "go") == 0
    tools = [t["function"]["name"] for t in srv.requests[0]["tools"]]
    assert "web_search" in tools and "web_fetch" in tools and own.running() is None


def test_a_web_run_without_any_search_server_says_how_to_get_one(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(vigil.cli, "_managed", lambda cfg: Managed(tmp_path / "data" / "searxng"))
    assert main([*where(tmp_path), "run", "--task", "-", "--web"], "go") == 2
    assert "vigil web install" in capsys.readouterr().err


async def test_doctor_tries_vigils_own_server_and_leaves_it_as_it_was(tmp_path, own):
    from vigil.doctor import _web_check
    cfg = Config.load(None, workspace=tmp_path, data_dir=tmp_path / "data", state_dir=tmp_path / "state")
    check = await _web_check(cfg, managed=Managed(tmp_path / "data" / "searxng"))
    assert not check.required and "vigil web install" in check.detail                       # nothing installed
    check = await _web_check(cfg, managed=vigil.cli._managed(cfg))
    assert "vigil's own SearXNG" in check.detail and "0 results" in check.detail and own.running() is None


def test_status_names_brave_and_the_state_of_its_key_file_without_showing_the_key(tmp_path, capsys):
    key = tmp_path / "brave.key"
    key.write_text("BSA-test-key-0123456789\n")
    key.chmod(0o644)
    arguments = ["web", *where(tmp_path), "--set", "web_search_via=searxng,brave", "--set", f"brave_key_file={key}"]
    assert main(arguments) == 0
    out = capsys.readouterr().out
    assert "web_search_via = searxng, brave: queries go to Brave Search too" in out and "chmod 600" in out
    key.chmod(0o600)
    assert main(arguments) == 0
    out = capsys.readouterr().out
    assert "its key file is in order" in out and "BSA-test-key" not in out
    assert main(["web", *where(tmp_path), "--set", "web_search_via=searxng"]) == 0 and "Brave" not in capsys.readouterr().out


def test_the_web_status_says_which_service_the_automatic_choice_took(tmp_path, capsys):
    key = tmp_path / "brave.key"
    assert main(["web", *where(tmp_path), "--set", f"brave_key_file={key}"]) == 0
    out = capsys.readouterr().out
    assert f"web_search_via = auto: no key file for Brave Search at {key}, so queries go to SearXNG" in out and "not installed" in out
    key.write_text("k" * 31 + "\n")
    key.chmod(0o600)
    assert main(["web", *where(tmp_path), "--set", f"brave_key_file={key}"]) == 0
    out = capsys.readouterr().out
    assert "web_search_via = auto: there is a key file for Brave Search" in out and "its key file is in order" in out
    assert "SearXNG" not in out
    assert main(["web", *where(tmp_path), "--set", f"brave_key_file={key}", "--set", "searxng_url=http://127.0.0.1:8888"]) == 0
    out = capsys.readouterr().out
    assert "queries go to Brave Search first, then to your SearXNG at http://127.0.0.1:8888" in out and "nothing else is needed" not in out
