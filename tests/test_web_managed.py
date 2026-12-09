"""vigil's own SearXNG: installed at a pinned commit without root, started on 127.0.0.1 when a web session needs it,
stopped when the last session that needed it ends. A small program stands in for SearXNG here."""
import json
import os
import stat
import sys
import urllib.request

import pytest

from vigil.web.managed import PIN, Managed, ManagedProblem, settings_text

FAKE = '''
import http.server, os, sys
if os.environ.get("FAKE_FAILS"):
    sys.exit("fake: cannot start, the settings file is broken")
class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"results": [], "settings": "' + os.environ["SEARXNG_SETTINGS_PATH"].encode() + b'"}'
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
http.server.HTTPServer((os.environ["SEARXNG_BIND_ADDRESS"], int(os.environ["SEARXNG_PORT"])), Answer).serve_forever()
'''


@pytest.fixture
def managed(tmp_path):
    script = tmp_path / "fake_searxng.py"
    script.write_text(FAKE)
    one = Managed(tmp_path / "searxng", command=[sys.executable, "-I", str(script)])
    yield one
    one.stop()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    with open(f"/proc/{pid}/stat") as f:
        return f.read().rsplit(")", 1)[1].split()[0] != "Z"


def test_the_settings_keep_the_server_private_and_let_vigil_read_json():
    text = settings_text("s3cr3t")
    for line in ("use_default_settings:", '  bind_address: "127.0.0.1"', "  limiter: false", '  secret_key: "s3cr3t"',
                 "  formats: [html, json]", "    keep_only: [", "  public_instance: false", "  enable_metrics: false"):
        assert line in text, line
    assert "contact_url" not in text and "0.0.0.0" not in text and "debug: true" not in text


async def test_start_gives_an_address_on_this_machine_only_and_is_done_once(managed):
    url = await managed.start()
    assert url.startswith("http://127.0.0.1:") and managed.running() == url
    answer = json.load(urllib.request.urlopen(url + "/search?q=x&format=json", timeout=5))
    assert answer["settings"] == str(managed.folder / "settings.yml")
    state = json.loads((managed.folder / "run" / "state.json").read_text())
    assert alive(state["pid"]) and stat.S_IMODE((managed.folder / "settings.yml").stat().st_mode) == 0o600
    assert 'secret_key: "' in (managed.folder / "settings.yml").read_text() and "ultrasecretkey" not in (managed.folder / "settings.yml").read_text()
    assert await managed.start() == url and json.loads((managed.folder / "run" / "state.json").read_text())["pid"] == state["pid"]
    assert managed.stop() is True and not alive(state["pid"]) and managed.running() is None and managed.stop() is False


async def test_the_engineers_own_settings_file_is_kept(managed):
    await managed.start()
    managed.stop()
    path = managed.folder / "settings.yml"
    path.write_text(path.read_text() + "# my change\n")
    await managed.start()
    assert path.read_text().endswith("# my change\n")


async def test_it_stops_when_the_last_session_that_needed_it_leaves(managed):
    url = await managed.start(user="session-a")
    assert await managed.start(user="session-b") == url
    managed.leave("session-a")
    assert managed.running() == url
    managed.leave("session-b")
    assert managed.running() is None


async def test_a_server_the_engineer_started_by_hand_stays(managed):
    url = await managed.start()                       # `vigil web start`
    await managed.start(user="session-a")
    managed.leave("session-a")
    assert managed.running() == url


async def test_a_stale_record_is_not_trusted_and_no_other_program_is_killed(managed):
    (managed.folder / "run").mkdir(parents=True)
    (managed.folder / "run" / "state.json").write_text(json.dumps({"pid": os.getpid(), "port": 1, "born": 1, "users": [], "manual": True}))
    assert managed.running() is None and managed.stop() is False       # that process is this test, not the server
    assert (await managed.start()).startswith("http://127.0.0.1:")


async def test_a_server_that_does_not_come_up_is_reported_with_its_last_words(managed, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", "1")
    with pytest.raises(ManagedProblem, match="did not start.*settings file is broken"):
        await managed.start(wait=5)
    assert managed.running() is None and not (managed.folder / "run" / "state.json").exists()


async def test_without_an_install_start_says_how_to_get_one(tmp_path):
    with pytest.raises(ManagedProblem, match="vigil web install"):
        await Managed(tmp_path / "searxng").start()
    assert Managed(tmp_path / "searxng").installed() is False


class Runner:
    """Stands in for the programs an install runs; `head` is what the checked-out commit claims to be."""

    def __init__(self, head=PIN, fail=None):
        self.ran, self.head, self.fail = [], head, fail

    async def __call__(self, command, cwd=None):
        self.ran.append(" ".join(map(str, command)))
        if self.fail and self.fail in self.ran[-1]:
            return 1, "error: it broke"
        if "rev-parse" in command:
            return 0, self.head + "\n"
        if command[:2] == ["uv", "venv"] or "venv" in command:
            (cwd_or(command) / "bin").mkdir(parents=True, exist_ok=True)
            (cwd_or(command) / "bin" / "python").write_text("")
        return 0, ""


def cwd_or(command):
    from pathlib import Path
    return Path(next(str(c) for c in reversed(command) if "/venv" in str(c)))


async def test_install_takes_the_pinned_commit_and_checks_it(tmp_path):
    runner, said = Runner(), []
    one = Managed(tmp_path / "searxng", runner=runner)
    await one.install(say=said.append)
    assert one.installed() and any(f"fetch --depth 1 origin {PIN}" in c for c in runner.ran)
    assert any("--no-build-isolation" in c for c in runner.ran) and any("requirements.txt" in c for c in runner.ran)
    assert not any("sudo" in c for c in runner.ran) and said
    again = Runner()
    one = Managed(tmp_path / "searxng", runner=again)
    await one.install(say=said.append)
    assert again.ran == []                                              # installed already: nothing is downloaded


async def test_a_commit_that_is_not_the_pinned_one_is_not_installed(tmp_path):
    one = Managed(tmp_path / "searxng", runner=Runner(head="f" * 40))
    with pytest.raises(ManagedProblem, match="not the pinned commit"):
        await one.install(say=lambda line: None)
    assert not one.installed()


async def test_a_failed_step_leaves_no_half_install(tmp_path):
    one = Managed(tmp_path / "searxng", runner=Runner(fail="requirements.txt"))
    with pytest.raises(ManagedProblem, match="it broke"):
        await one.install(say=lambda line: None)
    assert not one.installed() and not list((tmp_path / "searxng").glob("*.new"))
