import pytest

from tests.mockserver import MockServer


@pytest.fixture(autouse=True)
def state_dir_in_tmp(tmp_path, monkeypatch):
    """No test may write to the real state directory in the home folder."""
    monkeypatch.setenv("VIGIL_STATE_DIR", str(tmp_path / "state-default"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config-default"))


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
