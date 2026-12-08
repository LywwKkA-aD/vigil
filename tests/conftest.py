import pytest

from tests.mockserver import MockServer


@pytest.fixture(autouse=True)
def state_dir_in_tmp(tmp_path, monkeypatch):
    """No test may write to the real state or data directory in the home folder."""
    monkeypatch.setenv("VIGIL_STATE_DIR", str(tmp_path / "state-default"))
    monkeypatch.setenv("VIGIL_DATA_DIR", str(tmp_path / "data-default"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config-default"))
    monkeypatch.delenv("TMUX", raising=False)       # vigil talks to tmux in its own way; the test terminals are not tmux


@pytest.fixture
async def mock_server():
    servers = []

    async def start(script):
        srv = MockServer(script)
        await srv.start()
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        await srv.stop()


@pytest.fixture
def embed_server():
    from tests.fakeembed import FakeEmbedServer
    srv = FakeEmbedServer().start()
    yield srv
    srv.stop()


DOWN = "http://127.0.0.1:9/v1"        # nothing listens on the discard port
