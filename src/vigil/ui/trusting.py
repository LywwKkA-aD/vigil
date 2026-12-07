"""/trust and /untrust: the engineer reads what a workspace's instruction files would add to the prompt and decides
whether they become instructions. The decision holds for exactly the content shown and takes effect in the next
session, because a session's prompt never changes while it runs."""
from rich.console import Console
from rich.text import Text

from vigil.config import Config
from vigil.instructions import WORKSPACE_FILES, InstructionFile, find
from vigil.trust import revoke, trust
from vigil.ui.sanitize import sanitize
from vigil.ui.theme import Look

PREVIEW = 12            # lines of each file shown before the question
QUESTION = [("class:sign", "  y"), ("class:dim", " = trust as instructions for this workspace, "),
            ("class:sign", "n"), ("class:dim", " = no: ")]


def workspace_files(cfg: Config) -> list[InstructionFile]:
    return [f for f in find(cfg).files if f.kind == "workspace"]


def show(console: Console, files: list[InstructionFile], cfg: Config, look: Look) -> None:
    """Path, size and the first lines of what each file would add to the prompt."""
    for f in files:
        lines = f.text.splitlines()
        console.print(Text(f"{sanitize(f.shown)} ({f.kb}, {len(lines)} lines, {f.state(cfg.instructions)})",
                           style=look.warn if not f.fine() else look.dim))
        for line in lines[:PREVIEW]:
            console.print(Text("    " + sanitize(line)[:160], style=look.strong), no_wrap=True, overflow="ellipsis")
        if len(lines) > PREVIEW:
            console.print(Text(f"    … {len(lines) - PREVIEW} more lines: read the whole file before you trust it", style=look.dim))


def record(cfg: Config, files: list[InstructionFile]) -> str:
    """Trust exactly the content that was shown."""
    for f in files:
        trust(cfg, f.path, f.digest)
    names = ", ".join(sanitize(f.shown) for f in files)
    note = "" if cfg.instructions == "all" else f"; note: instructions = {cfg.instructions}, so workspace files are not loaded"
    return (f"trusted {names}: loaded from the next session (/new starts one); a change to the file needs /trust again"
            + note)


def forget(cfg: Config) -> str:
    revoked = [name for name in WORKSPACE_FILES if revoke(cfg, cfg.workspace / name)]
    if not revoked:
        return "nothing in this workspace was trusted"
    return (f"{', '.join(revoked)} no longer trusted: this session keeps what it loaded at its start; "
            "the next session does not load it")
