"""Copies of the files that passed a test run. A model that already has a passing solution often keeps rewriting it
(one task passed at steps 5, 10 and 24, and an unrequested rewrite at step 31 broke it). After a command that exits
0 with no failure marker, the workspace files written or edited since the previous such command are copied to the
session's folder, which the model reads as /.vigil/tested/<path> and commands cannot reach. When the model changes
such a file later, it is told once where the passing version is. Advice only: nothing is blocked or reverted."""
import os
import shutil
from pathlib import Path

FOLDER = "tested"
MAX_BYTES = 1_000_000           # larger files are not copied
TESTED = ("{path} passed your last test run; a copy of that version is /.vigil/tested/{rel}. Change it only for an "
          "explicit requirement of the request.")


def _protected(rel: str) -> bool:
    return any(part == ".git" or part.startswith(".env") for part in rel.split("/"))


def copy_tested(paths: list[str], workspace: Path, artifacts: Path) -> list[str]:
    """Copies the workspace files among `paths` ("/a.py", as the file tools name them) to artifacts/tested/;
    returns those copied. A path in /tmp/ or /.vigil/, a protected file, a link that leads out of the workspace,
    anything that is not a regular file and a file over MAX_BYTES are left out."""
    root = Path(workspace).resolve()
    copied = []
    for path in paths:
        rel = path.lstrip("/")
        if not rel or rel.split("/")[0] in ("tmp", ".vigil") or _protected(rel):
            continue
        try:
            source = (root / rel).resolve()
            if not source.is_relative_to(root) or not source.is_file() or source.stat().st_size > MAX_BYTES:
                continue
            target = Path(artifacts) / FOLDER / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.is_dir():
                continue
            shutil.copyfile(source, target)
            os.chmod(target, 0o600)
        except (OSError, RuntimeError, ValueError):
            continue
        copied.append(path)
    return copied


def tested_note(path: str, artifacts: Path) -> str | None:
    """The note for a change to `path` when a passing copy of it exists."""
    rel = path.lstrip("/")
    return TESTED.format(path=path, rel=rel) if (Path(artifacts) / FOLDER / rel).is_file() else None
