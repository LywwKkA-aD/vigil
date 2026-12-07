"""Where a session keeps what was set aside for the model: long tool output and the history that compaction replaced.
The model reads it as /.vigil/. Each session has its own folder, so one session can never list or read what another
one set aside, and a resumed session finds its own files again under the same id."""
import os
import re
from pathlib import Path

from vigil.config import Config


def session_dir(cfg: Config, session_id: str) -> Path:
    """`state_dir/artifacts/<session id>/`, created private (0700) with the folders above it."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", session_id) or "_"
    folder = Path(cfg.state_dir) / "artifacts" / safe
    for private in (Path(cfg.state_dir), folder.parent, folder):
        private.mkdir(parents=True, exist_ok=True)
        os.chmod(private, 0o700)
    return folder
