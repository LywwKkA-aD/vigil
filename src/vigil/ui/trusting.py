"""/trust and /untrust: the engineer reads what a workspace's instruction files and skills would add to the prompt and
decides whether they become instructions and skills. The decision holds for exactly the content shown and takes effect in the next
session, because a session's prompt never changes while it runs."""
import os
from pathlib import Path

from rich.console import Console
from rich.text import Text

from vigil.config import Config
from vigil import skills
from vigil.instructions import WORKSPACE_FILES, find
from vigil.trust import revoke_where, store_path, trust_all
from vigil.ui.sanitize import sanitize, shorten_blanks
from vigil.ui.theme import Look

PREVIEW = 12            # lines of each file shown before the question
WIDE = 480              # characters of a line shown; a longer line is cut with a mark
QUESTION = [("class:sign", "  y"), ("class:dim", " = trust as instructions for this workspace, "),
            ("class:sign", "n"), ("class:dim", " = no: ")]


def workspace_files(cfg: Config) -> list:
    """The workspace's instruction files, then its skills (vigil.skills.SkillFile, kind "skill")."""
    return [*(f for f in find(cfg).files if f.kind == "workspace"),
            *(f for f in skills.find(cfg).files if f.source == "workspace")]


def _setting(f, cfg: Config) -> str:
    return cfg.skills if f.kind == "skill" else cfg.instructions


def show(console: Console, files: list, cfg: Config, look: Look) -> None:
    """Path, size and the first lines of what each file would add to the prompt. Nothing is left out without a mark:
    a long line wraps, a very long one is cut with a mark, a run of blanks is shown by its length."""
    for f in files:
        lines = f.text.splitlines()
        console.print(Text(f"{sanitize(f.shown)} ({f.kb}, {len(lines)} lines, {f.state(_setting(f, cfg))})",
                           style=look.warn if not f.fine() else look.dim))
        cut = False
        for line in lines[:PREVIEW]:
            line = shorten_blanks(sanitize(line))
            if len(line) > WIDE:
                line, cut = f"{line[:WIDE]} … {len(line) - WIDE} more characters", True
            console.print(Text("    " + line, style=look.strong))
        if len(lines) > PREVIEW:
            console.print(Text(f"    … {len(lines) - PREVIEW} more lines: read the whole file before you trust it", style=look.dim))
        elif cut:
            console.print(Text("    … lines are cut short: read the whole file before you trust it", style=look.dim))


def record(cfg: Config, files: list) -> str:
    """Trust exactly the content that was shown."""
    try:
        trust_all(cfg, [(f.path, f.digest) for f in files])
    except OSError as problem:
        return (f"could not record the trust in {store_path(cfg)}: {problem.strerror or problem}; nothing was trusted "
                "(free space or fix the state directory, then /trust again)")
    names = ", ".join(sanitize(f.shown) for f in files)
    note = ""
    if cfg.instructions != "all" and any(f.kind != "skill" for f in files):
        note += f"; note: instructions = {cfg.instructions}, so workspace files are not loaded"
    if cfg.skills != "all" and any(f.kind == "skill" for f in files):
        note += f"; note: skills = {cfg.skills}, so workspace skills are not loaded"
    return (f"trusted {names}: loaded from the next session (/new starts one); a change to the file needs /trust again"
            + note)


def forget(cfg: Config) -> str:
    """Withdraw every trust given in this workspace, also for files that are not on disk right now."""
    files = {os.path.abspath(cfg.workspace / name): name for name in WORKSPACE_FILES}
    folder = os.path.abspath(skills.workspace_dir(cfg)) + os.sep
    try:
        gone = revoke_where(cfg, lambda key: key in files or key.startswith(folder))
    except OSError as problem:
        return (f"could not change {store_path(cfg)}: {problem.strerror or problem}; nothing was withdrawn "
                "(free space or fix the state directory, then /untrust again)")
    revoked = [name for key, name in files.items() if key in gone]
    revoked += sorted(skills._shown(Path(key).parent, cfg) for key in gone if key not in files)
    if not revoked:
        return "nothing in this workspace was trusted"
    return (f"{', '.join(revoked)} no longer trusted: this session keeps what it loaded at its start; "
            "the next session does not load it")
