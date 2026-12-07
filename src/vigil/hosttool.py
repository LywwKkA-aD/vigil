"""The two command tools: `run` (sandboxed, free to use) and `run_host` (unsandboxed, always approved first)."""
import asyncio
import atexit
import os
import shutil
import tempfile
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from vigil.config import Config
from vigil.sandbox import SHELL, failed_start, run_sandboxed
from vigil.shell import ShellResult, run_command

OUTPUT_BYTES = 60_000


def _format(result: ShellResult) -> str:
    return f"{result.output.rstrip() or '(no output)'}\n[exit code {result.exit_code}]"


_scratch_dirs: dict[str, Path] = {}


def scratch(cfg: Config) -> Path:
    """The directory this program shows to sandboxed commands as /tmp: one per running program, private, removed
    when the program ends. Leftovers of programs that are gone are removed here."""
    root = Path(cfg.state_dir) / "scratch"
    key = str(root)
    if key not in _scratch_dirs:
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        for old in root.iterdir():
            owner = old.name.partition("-")[0]
            if owner.isdigit() and not os.path.exists(f"/proc/{owner}"):
                shutil.rmtree(old, ignore_errors=True)
        mine = Path(tempfile.mkdtemp(prefix=f"{os.getpid()}-", dir=root))
        atexit.register(shutil.rmtree, mine, ignore_errors=True)
        _scratch_dirs[key] = mine
    return _scratch_dirs[key]


def make_run(cfg: Config) -> BaseTool:
    @tool("run", description=(
        "Run a bash command in the sandbox: the working directory is the workspace, there is no network, and only "
        f"the workspace and /tmp are writable. Returns the combined output and the exit code. A command is stopped after "
        f"{cfg.run_timeout} s, and everything it started ends with it: a job put in the background (&, nohup) does not survive "
        "to the next call, so run work in the foreground and keep it short enough. Wrap experiments that could be slow "
        "in `timeout 20`. Very long output keeps its beginning and its end."))
    async def run(command: str) -> str:
        result = await run_sandboxed(cfg.workspace, command, timeout=cfg.run_timeout, max_output_bytes=OUTPUT_BYTES,
                                     memory_mb=cfg.sandbox_memory_mb, processes=cfg.sandbox_processes, scratch=scratch(cfg))
        if why := failed_start(result):
            return (f"The sandbox could not start, so the command did not run ({why}). This is not a fault of the "
                    "command; tell the engineer, `vigil doctor` shows the cause.")
        return _format(result)

    return run


def make_run_host(cfg: Config) -> BaseTool:
    one_at_a_time = asyncio.Lock()

    @tool("run_host", description=(
        "Run a bash command OUTSIDE the sandbox, in the workspace directory, with network access and the engineer's "
        f"environment and credentials. The engineer must approve each call before it runs. Stopped after {cfg.run_timeout} s."))
    async def run_host(command: str) -> str:
        async with one_at_a_time:     # the calls of one reply start together; run them in the order they were asked
            return _format(await run_command([SHELL, "-c", command], cwd=str(cfg.workspace), env=dict(os.environ),
                                             timeout=cfg.run_timeout, max_output_bytes=OUTPUT_BYTES))

    return run_host
