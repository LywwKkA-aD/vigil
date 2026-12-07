"""The two command tools: `run` (sandboxed, free to use) and `run_host` (unsandboxed, always approved first)."""
import os

from langchain_core.tools import BaseTool, tool

from vigil.config import Config
from vigil.sandbox import SHELL, run_sandboxed
from vigil.shell import ShellResult, run_command

OUTPUT_BYTES = 60_000


def _format(result: ShellResult) -> str:
    return f"{result.output.rstrip() or '(no output)'}\n[exit code {result.exit_code}]"


def make_run(cfg: Config) -> BaseTool:
    @tool("run", description=(
        "Run a bash command in the sandbox: the working directory is the workspace, there is no network, and only "
        f"the workspace is writable. Returns the combined output and the exit code. A command is stopped after "
        f"{cfg.run_timeout} s; very long output keeps its beginning and its end."))
    async def run(command: str) -> str:
        return _format(await run_sandboxed(cfg.workspace, command, timeout=cfg.run_timeout, max_output_bytes=OUTPUT_BYTES,
                                           memory_mb=cfg.sandbox_memory_mb, processes=cfg.sandbox_processes))

    return run


def make_run_host(cfg: Config) -> BaseTool:
    @tool("run_host", description=(
        "Run a bash command OUTSIDE the sandbox, in the workspace directory, with network access and the engineer's "
        f"environment and credentials. The engineer must approve each call before it runs. Stopped after {cfg.run_timeout} s."))
    async def run_host(command: str) -> str:
        return _format(await run_command([SHELL, "-c", command], cwd=str(cfg.workspace), env=dict(os.environ),
                                         timeout=cfg.run_timeout, max_output_bytes=OUTPUT_BYTES))

    return run_host
