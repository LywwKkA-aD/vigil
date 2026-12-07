"""The connection to the machine that serves the models, tested against a real SSH server that the test itself
starts as the current user on 127.0.0.1 with throwaway keys."""
import asyncio
import os
import shutil
import socket
import subprocess
import time

import pytest

from vigil.config import Config
from vigil.headless import run_task
from vigil.remote import RemoteError, Tunnel, models
from vigil.sandbox import sandbox_available

SSHD = shutil.which("sshd") or "/usr/sbin/sshd"
pytestmark = pytest.mark.skipif(not (os.path.exists(SSHD) and shutil.which("ssh") and sandbox_available()),
                                reason="needs ssh, sshd and bwrap")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def ssh_server(tmp_path):
    d = tmp_path / "ssh"
    d.mkdir()
    for name in ("host_key", "client_key"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / name)], check=True)
    (d / "authorized_keys").write_text((d / "client_key.pub").read_text())
    port = free_port()
    (d / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {d}/host_key\nAuthorizedKeysFile {d}/authorized_keys\n"
        f"PidFile {d}/sshd.pid\nUsePAM no\nPasswordAuthentication no\nStrictModes no\nAllowTcpForwarding yes\n")
    server = subprocess.Popen([SSHD, "-D", "-f", str(d / "sshd_config"), "-E", str(d / "sshd.log")])
    deadline = time.time() + 10
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    options = (f"-p {port} -i {d}/client_key -o IdentitiesOnly=yes -o IdentityAgent=none "
               "-o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no -o LogLevel=ERROR")
    yield options
    server.terminate()
    server.wait(timeout=10)


def config(tmp_path, options, remote_port, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Config.load(None, workspace=ws, state_dir=tmp_path / "state", base_url=f"http://127.0.0.1:{free_port()}/v1",
                       remote="127.0.0.1", ssh_options=options, remote_chat_port=remote_port, **kw)


def port_of(url: str) -> int:
    return int(url.rsplit(":", 1)[1].split("/")[0])


async def test_a_request_reaches_the_model_server_through_the_tunnel(mock_server, tmp_path, ssh_server):
    srv = await mock_server([{"content": "through the tunnel"}])
    cfg = config(tmp_path, ssh_server, port_of(srv.url))
    assert port_of(cfg.base_url) != port_of(srv.url)
    result = await run_task(cfg, "hi")                       # the headless run opens and closes the tunnel itself
    assert result["answer"] == "through the tunnel" and result["error"] is None
    with socket.socket() as s:                               # and nothing keeps listening afterwards
        assert s.connect_ex(("127.0.0.1", port_of(cfg.base_url))) != 0


async def test_a_host_that_cannot_be_reached_is_one_plain_message(tmp_path, ssh_server):
    cfg = config(tmp_path, ssh_server.replace("-p ", "-p 1"), 9)          # a port nobody listens on
    started = time.monotonic()
    with pytest.raises(RemoteError, match="127.0.0.1"):
        await Tunnel(cfg).start()
    assert time.monotonic() - started < 20
    result = await run_task(cfg, "hi")
    assert result["answer"] == "" and "cannot connect" in result["error"] and result["unreachable"]


async def test_a_tunnel_that_died_is_opened_again(mock_server, tmp_path, ssh_server):
    srv = await mock_server([])
    cfg = config(tmp_path, ssh_server, port_of(srv.url))
    tunnel = Tunnel(cfg)
    await tunnel.start()
    try:
        assert tunnel.alive()
        tunnel._process.kill()
        await tunnel._process.wait()
        assert not tunnel.alive()
        await tunnel.ensure()
        assert tunnel.alive()
        _, writer = await asyncio.open_connection("127.0.0.1", port_of(cfg.base_url))
        writer.close()
    finally:
        await tunnel.stop()
    assert not tunnel.alive()


async def test_the_models_command_runs_on_the_remote_machine_or_here(tmp_path, ssh_server):
    script = tmp_path / "models.sh"
    script.write_text('#!/bin/sh\necho "models: $1 on $(hostname)"\n[ "$1" = status ] || exit 3\n')
    script.chmod(0o755)
    cfg = config(tmp_path, ssh_server, 9, models_command=str(script))
    assert await models(cfg, "status") == (0, f"models: status on {socket.gethostname()}")
    code, text = await models(cfg, "start")
    assert code == 3 and text.startswith("models: start")
    here = Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state", models_command=str(script))
    assert await models(here, "status") == (0, f"models: status on {socket.gethostname()}")
    with pytest.raises(RemoteError, match="models_command"):
        await models(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"), "status")
    with pytest.raises(RemoteError, match="start, stop or status"):
        await models(cfg, "status; rm -rf x")


async def test_doctor_checks_the_remote_machine_and_reaches_the_model_through_it(mock_server, tmp_path, ssh_server):
    from vigil.doctor import run_checks
    srv = await mock_server([])
    checks = {c.name: c for c in await run_checks(config(tmp_path, ssh_server, port_of(srv.url)))}
    assert checks["remote machine"].ok and checks["model endpoint"].ok
    bad = {c.name: c for c in await run_checks(config(tmp_path, ssh_server.replace("-p ", "-p 1"), 9))}
    assert not bad["remote machine"].ok and "cannot connect" in bad["remote machine"].detail and not bad["model endpoint"].ok
    here = {c.name for c in await run_checks(Config.load(None, workspace=tmp_path / "ws", state_dir=tmp_path / "state"))}
    assert "remote machine" not in here


async def test_both_model_ports_are_forwarded_and_one_that_already_listens_here_is_left_alone(mock_server, tmp_path, ssh_server):
    chat = await mock_server([{"content": "chat through the tunnel"}])
    far_embed = await mock_server([])                        # stands for the embedding server on the model machine
    embed_here = free_port()
    cfg = config(tmp_path, ssh_server, port_of(chat.url), embed_url=f"http://127.0.0.1:{embed_here}/v1",
                 remote_embed_port=port_of(far_embed.url))
    tunnel = Tunnel(cfg)
    await tunnel.start()
    try:
        with socket.socket() as s:                           # the embedding port is forwarded too
            assert s.connect_ex(("127.0.0.1", embed_here)) == 0
    finally:
        await tunnel.stop()

    taken = socket.socket()                                  # now something else already listens on that port here
    taken.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    taken.bind(("127.0.0.1", embed_here))
    taken.listen()
    try:
        result = await run_task(cfg, "hi")
        assert result["answer"] == "chat through the tunnel" and result["error"] is None
    finally:
        taken.close()
