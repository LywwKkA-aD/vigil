import pytest

from tests.mockserver import MockServer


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
