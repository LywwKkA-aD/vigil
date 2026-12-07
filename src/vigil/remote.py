"""The machine that serves the models, when it is not this one: one SSH connection that forwards the model ports to
127.0.0.1 here, and the same SSH access to start and stop the models there. The host is an alias from the user's own
~/.ssh/config, so no address, user name or key is known to this program."""
import asyncio
import shlex
import shutil
from urllib.parse import urlparse

from vigil.config import Config
from vigil.shell import run_command

ACTIONS = ("start", "stop", "status")
_SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
_KEEP = ["-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]


_guard: list[str] | None = None


async def _orphan_guard() -> list[str]:
    """The prefix `setpriv --pdeathsig TERM`: the kernel stops ssh when this program dies, even by SIGKILL or a crash,
    so a port forward never outlives it. Empty when setpriv is missing or too old: the tunnel then works as before."""
    global _guard
    if _guard is None:
        _guard = []
        path = shutil.which("setpriv")
        if path:
            probe = None
            try:
                probe = await asyncio.create_subprocess_exec(path, "--pdeathsig", "TERM", "true", stdin=asyncio.subprocess.DEVNULL,
                                                             stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                if await asyncio.wait_for(probe.wait(), 5) == 0:
                    _guard = [path, "--pdeathsig", "TERM"]
            except (OSError, asyncio.TimeoutError):
                pass
            finally:
                if probe is not None and probe.returncode is None:
                    probe.kill()
                    await probe.wait()
    return _guard


class RemoteError(Exception):
    """The remote machine could not be reached or used; the text is ready to show."""


def _port(url: str) -> int:
    parsed = urlparse(url)
    return parsed.port or (443 if parsed.scheme == "https" else 80)


def forwards(cfg: Config) -> list[tuple[int, int]]:
    """(port here, port there) for every model server the program talks to."""
    pairs = [(_port(cfg.base_url), cfg.remote_chat_port or _port(cfg.base_url))]
    embed = getattr(cfg, "embed_url", "")
    if embed:
        pairs.append((_port(embed), getattr(cfg, "remote_embed_port", 0) or _port(embed)))
    return pairs


async def _listening(port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 2)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    return True


class Tunnel:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._process: asyncio.subprocess.Process | None = None
        self._said: list[str] = []
        self._reader: asyncio.Task | None = None

    @property
    def wanted(self) -> bool:
        return self.cfg.remote != "none"

    def alive(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self, timeout: float = 25.0) -> None:
        """Open the connection and wait until the forwarded ports answer. A port that something already listens on
        here (another vigil with its own tunnel, or a server of this machine) is used as it is and not forwarded."""
        if not self.wanted or self.alive():
            return
        ports = [pair for pair in forwards(self.cfg) if not await _listening(pair[0])]
        if not ports:
            return
        argv = [*await _orphan_guard(), "ssh", "-N", *_SSH, *_KEEP, *shlex.split(self.cfg.ssh_options)]
        for here, there in ports:
            argv += ["-L", f"127.0.0.1:{here}:127.0.0.1:{there}"]
        self._said = []
        try:
            self._process = await asyncio.create_subprocess_exec(
                *argv, self.cfg.remote, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE, start_new_session=True)
        except OSError as problem:
            raise RemoteError(f"cannot connect to {self.cfg.remote}: ssh could not be started ({problem})") from problem
        self._reader = asyncio.create_task(self._listen(self._process))
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            if self._process.returncode is not None:
                await self._reader
                raise RemoteError(f"cannot connect to {self.cfg.remote}: {self._last() or 'ssh ended without a message'}")
            if all([await _listening(here) for here, _ in ports]):
                return
            if asyncio.get_running_loop().time() > deadline:
                await self.stop()
                raise RemoteError(f"cannot connect to {self.cfg.remote}: no connection after {timeout:.0f} s")
            await asyncio.sleep(0.1)

    async def _listen(self, process) -> None:
        async for line in process.stderr:
            self._said = (self._said + [line.decode("utf-8", "replace").strip()])[-5:]

    def _last(self) -> str:
        return " / ".join(line for line in self._said if line)[-400:]

    async def ensure(self) -> None:
        """Before a request: if the connection is gone, open it again."""
        if self.wanted and not self.alive():
            self._process = None
            await self.start()

    async def stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        if self._reader is not None:
            self._reader.cancel()
            self._reader = None


async def models(cfg: Config, action: str, timeout: int = 900) -> tuple[int, str]:
    """Start, stop or ask the status of the model servers with the user's own command, here or on the remote
    machine. Returns the command's exit code and what it printed."""
    if action not in ACTIONS:
        raise RemoteError("the action must be start, stop or status")
    if not cfg.models_command:
        raise RemoteError('models_command is not set; put for example models_command = "~/Llm/run/models.sh" in the settings file')
    line = f"{cfg.models_command} {action}"
    argv = ["/bin/sh", "-c", line] if cfg.remote == "none" else ["ssh", *_SSH, *shlex.split(cfg.ssh_options), cfg.remote, line]
    result = await run_command(argv, cwd=None, env=None, timeout=timeout, max_output_bytes=20_000)
    return result.exit_code, result.output.strip()
