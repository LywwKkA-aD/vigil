"""The approval question: what exactly will run, where, and what the answer means."""
import difflib
import json
import re

from rich.console import Console
from rich.text import Text

from vigil.ui.render import REJECTED  # noqa: F401 - the answer the model gets for a plain no
from vigil.ui.sanitize import reveal, sanitize
from vigil.ui.theme import Look
from vigil.ui.theme import look as _look

QUESTION = "  y = yes, n = no, a = always allow this exact command in this session, or type a note for the model: "


def question() -> list[tuple[str, str]]:
    """The same question with the keys picked out in the accent colour."""
    pieces: list[tuple[str, str]] = []
    for part in QUESTION.split(", "):
        key, sep, rest = part.partition(" = ")
        pieces += [("class:sign", key), ("class:dim", sep + rest + ", ")] if sep else [("class:dim", part)]
    return pieces


_BLANKS = re.compile(r"[ \t]{40,}")
HIDDEN = "  ! it contains control characters that could hide what it does; shown escaped:"


def _exact(console: Console, text: str, look: Look) -> None:
    """Show text the user is about to approve. If it holds characters a terminal would act on, show it escaped; a long
    run of blanks, which would push the rest of a line out of sight, is shown by its length."""
    if sanitize(text) != text:
        console.print(Text(HIDDEN, style=look.err + look.strong))
        text = text.encode("unicode_escape").decode("ascii")
    if _BLANKS.search(text):
        console.print(Text("  ! it contains long runs of blanks that could push part of it out of sight; shown shortened:",
                           style=look.err + look.strong))
        text = _BLANKS.sub(lambda run: f" <{len(run[0])} blanks> ", text)
    for line in text.splitlines() or [""]:
        console.print(Text("    " + line, style=look.strong), soft_wrap=True)


def show(console: Console, request: dict, workspace, look: Look | None = None) -> None:
    look = look or _look()
    name, args = request["name"], request["args"] if isinstance(request["args"], dict) else {}
    if name == "run_host":
        console.print(Text("⚠ run_host asks to run this OUTSIDE the sandbox (network, your credentials):", style=look.warn))
        _exact(console, str(args.get("command", "")), look)
        console.print(Text(f"  in {sanitize(str(workspace))}", style=look.dim))
    elif name in ("write_file", "edit_file"):
        console.print(Text(f"⚠ {name} asks to change a file in {sanitize(str(workspace))}:", style=look.warn))
        _exact(console, str(args.get("file_path", "")), look)
        texts = [str(args.get(key, "")) for key in (("old_string", "new_string") if name == "edit_file" else ("content",))]
        shown = [reveal(text) for text in texts]          # what will be written, hidden characters included
        if shown != [text.replace("\r\n", "\n") for text in texts]:
            console.print(Text(HIDDEN, style=look.err + look.strong))
        if name == "edit_file":
            rows = [r for r in difflib.unified_diff(shown[0].split("\n"), shown[1].split("\n"), lineterm="", n=2)
                    if not r.startswith(("---", "+++", "@@"))]
        else:
            rows = ["+" + line for line in shown[0].splitlines()]
        for row in rows[:40]:
            console.print(Text(f"  {row[:1]} {row[1:]}", style={"-": look.rem, "+": look.add}.get(row[:1], look.dim)), soft_wrap=True)
        if len(rows) > 40:
            console.print(Text(f"  … +{len(rows) - 40} lines", style=look.dim))
    else:
        console.print(Text(f"⚠ {sanitize(str(name))} asks for approval:", style=look.warn))
        _exact(console, json.dumps(args, ensure_ascii=False), look)


def decide(answer: str, request: dict) -> tuple[dict, str | None] | None:
    """The decision for an answer, and the command to allow for the session if any. None: no answer yet."""
    text = answer.strip()
    if not text:
        return None
    low = text.lower()
    if low in ("y", "yes"):
        return {"type": "approve"}, None
    if low in ("a", "always"):
        args = request["args"] if isinstance(request["args"], dict) else {}
        command = args.get("command") if request["name"] == "run_host" else None
        return {"type": "approve"}, command if isinstance(command, str) else None
    if low in ("n", "no"):
        return {"type": "reject", "message": REJECTED}, None
    return {"type": "reject", "message": text}, None
