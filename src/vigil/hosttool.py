"""The two command tools: `run` (sandboxed, free to use) and `run_host` (unsandboxed, always approved first)."""
import asyncio
from pathlib import Path

from deepagents.backends import LocalShellBackend
from langchain_core.tools import BaseTool, tool

from vigil.sandbox import SandboxShellBackend


def _format(response) -> str:
    text = (response.output or "").rstrip()
    tail = f"Exit code: {response.exit_code}"          # the backend adds this line for failures; we report it once, below
    if text.endswith(tail):
        text = text[:-len(tail)].rstrip()
    text = text or "(no output)"
    if response.truncated:
        text += "\n[output truncated]"
    return f"{text}\n[exit code {response.exit_code}]"


def make_run(workspace: Path, timeout: int) -> BaseTool:
    backend = SandboxShellBackend(workspace, timeout=timeout, max_output_bytes=60_000)

    @tool
    async def run(command: str, timeout: int | None = None) -> str:
        """Run a shell command in the sandbox: working directory is the workspace, no network, only the workspace is
        writable. Returns combined output and the exit code. `timeout` is in seconds (default from settings)."""
        return _format(await asyncio.to_thread(backend.execute, command, timeout=timeout))

    return run


def make_run_host(workspace: Path, timeout: int) -> BaseTool:
    backend = LocalShellBackend(root_dir=workspace, virtual_mode=True, timeout=timeout, max_output_bytes=60_000, inherit_env=True)

    @tool
    async def run_host(command: str) -> str:
        """Run a shell command OUTSIDE the sandbox, in the workspace directory, with network access and the
        engineer's environment and credentials. The engineer must approve each call before it runs."""
        return _format(await asyncio.to_thread(backend.execute, command))

    return run_host
