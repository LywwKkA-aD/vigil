"""Commands run inside bubblewrap: no network, the file system read-only, only the workspace writable.

The process handling (timeout, process-group kill, output cap) is deepagents' LocalShellBackend; this class only
wraps the command line, keeps `.git` read-only and hides the contents of `.env*` files. Known limit: after an async cancel a sandboxed command may run on until its timeout.
"""
import os
import shlex
import shutil
from pathlib import Path

from deepagents.backends import LocalShellBackend


_SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".tox", "target"}


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None


class SandboxShellBackend(LocalShellBackend):
    def __init__(self, workspace: Path, *, timeout: int = 120, max_output_bytes: int = 100_000) -> None:
        self.workspace = Path(workspace).resolve()
        super().__init__(root_dir=self.workspace, virtual_mode=True, timeout=timeout, max_output_bytes=max_output_bytes,
                         inherit_env=False)

    def _protections(self) -> list[str]:
        """The repository history is read-only and `.env*` files read as empty inside the sandbox."""
        args: list[str] = []
        git = self.workspace / ".git"
        if git.exists():
            args += ["--ro-bind", str(git), str(git)]
        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            for name in files:
                if name.startswith(".env"):
                    args += ["--ro-bind", "/dev/null", os.path.join(root, name)]
        return args

    def wrap(self, command: str) -> str:
        ws = str(self.workspace)
        argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/home", "--tmpfs", "/root",
                "--bind", ws, ws, "--chdir", ws,                      # after the tmpfs mounts: a workspace under /home or /tmp stays visible
                *self._protections(),
                "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
                "--setenv", "HOME", ws, "--setenv", "LANG", "C.UTF-8",
                "--", "/bin/sh", "-c", command]
        return shlex.join(argv)

    def execute(self, command: str, *, timeout: int | None = None):
        return super().execute(self.wrap(command), timeout=timeout)
