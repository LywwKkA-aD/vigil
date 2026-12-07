"""Commands run inside bubblewrap: no network, the file system read-only, only the workspace writable.

The process handling (timeout, process-group kill, output cap) is deepagents' LocalShellBackend; this class only
wraps the command line. Known limit: after an async cancel a sandboxed command may run on until its timeout.
"""
import shlex
import shutil
from pathlib import Path

from deepagents.backends import LocalShellBackend


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None


class SandboxShellBackend(LocalShellBackend):
    def __init__(self, workspace: Path, *, timeout: int = 120, max_output_bytes: int = 100_000) -> None:
        self.workspace = Path(workspace).resolve()
        super().__init__(root_dir=self.workspace, virtual_mode=True, timeout=timeout, max_output_bytes=max_output_bytes,
                         inherit_env=False)

    def wrap(self, command: str) -> str:
        ws = str(self.workspace)
        argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/home", "--tmpfs", "/root",
                "--bind", ws, ws, "--chdir", ws,                      # after the tmpfs mounts: a workspace under /home or /tmp stays visible
                "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
                "--setenv", "HOME", ws, "--setenv", "LANG", "C.UTF-8",
                "--", "/bin/sh", "-c", command]
        return shlex.join(argv)

    def execute(self, command: str, *, timeout: int | None = None):
        return super().execute(self.wrap(command), timeout=timeout)
