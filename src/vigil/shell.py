"""Runs one command with hard bounds: time, output kept in memory, and a kill of the whole process group on
timeout, on runaway output and on cancel. Used for sandboxed and for host commands."""
import asyncio
import os
import signal
from collections import deque
from dataclasses import dataclass

HARD_OUTPUT_LIMIT = 50 * 1024 * 1024     # a command that prints more than this is stopped


@dataclass
class ShellResult:
    output: str
    exit_code: int
    truncated: bool = False
    timed_out: bool = False


class _Collector:
    """Keeps the first two thirds and the last third of the allowed output; the middle is counted, not stored."""

    def __init__(self, limit: int) -> None:
        self.head_room, self.tail_room = limit - limit // 3, limit // 3
        self.head = bytearray()
        self.tail: deque[bytes] = deque()
        self.tail_size = 0
        self.total = 0

    def add(self, data: bytes) -> None:
        self.total += len(data)
        if len(self.head) < self.head_room:
            take = self.head_room - len(self.head)
            self.head += data[:take]
            data = data[take:]
        if data:
            self.tail.append(data)
            self.tail_size += len(data)
            while self.tail_size - len(self.tail[0]) >= self.tail_room:
                self.tail_size -= len(self.tail.popleft())

    def text(self) -> tuple[str, bool]:
        tail = b"".join(self.tail)[-self.tail_room:] if self.tail_room else b""
        omitted = self.total - len(self.head) - len(tail)
        if omitted <= 0:
            return (bytes(self.head) + tail).decode("utf-8", "replace"), False
        return (self.head.decode("utf-8", "replace") + f"\n[… {omitted} bytes of output omitted …]\n"
                + tail.decode("utf-8", "replace")), True


def _kill(process: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)       # the command was started as the leader of its own group
    except (ProcessLookupError, PermissionError):
        pass


async def run_command(argv: list[str], *, cwd: str, env: dict[str, str], timeout: float, max_output_bytes: int) -> ShellResult:
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    collected = _Collector(max_output_bytes)
    flooded = False

    async def read() -> None:
        nonlocal flooded
        while data := await process.stdout.read(65536):
            collected.add(data)
            if collected.total > HARD_OUTPUT_LIMIT:
                flooded = True
                return

    reader, exited = asyncio.ensure_future(read()), asyncio.ensure_future(process.wait())
    timed_out = False
    try:
        deadline = asyncio.get_running_loop().time() + timeout
        await asyncio.wait({reader, exited}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if exited.done():
            await asyncio.wait({reader}, timeout=0.5)            # collect what is still in the pipe
        elif reader.done() and not flooded:                      # output closed, the command still runs
            await asyncio.wait({exited}, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        if not exited.done():
            timed_out = not flooded
            _kill(process)
            await exited
    finally:
        if process.returncode is None:                           # cancelled, or something above failed
            _kill(process)
        reader.cancel()
        exited.cancel()
    text, truncated = collected.text()
    if flooded:
        text += f"\n[stopped: the command printed more than {HARD_OUTPUT_LIMIT // (1024 * 1024)} MB]"
    if timed_out:
        text += (f"\n[timed out after {timeout:g} s; the command was killed. A job put in the background does not survive "
                 "either: make the work smaller (less input, fewer iterations) so that it finishes in time]")
    code = process.returncode if process.returncode is not None else -9
    return ShellResult(text, 124 if timed_out else code, truncated or flooded, timed_out)
