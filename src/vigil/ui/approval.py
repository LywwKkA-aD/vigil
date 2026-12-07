"""The approval question: what exactly will run, where, and what the answer means."""
import difflib
import json

from rich.console import Console
from rich.text import Text

from vigil.ui.sanitize import sanitize

QUESTION = "  y = yes, n = no, a = always allow this exact command in this session, or type a note for the model: "
REJECTED = "The engineer did not approve this. Do not try it again unless asked; say what you would need instead."


def _exact(console: Console, text: str) -> None:
    """Show text the user is about to approve. If it holds characters a terminal would act on, show it escaped."""
    if sanitize(text) != text:
        console.print(Text("  ! it contains control characters that could hide what it does; shown escaped:", style="bold red"))
        console.print(Text("    " + text.encode("unicode_escape").decode("ascii"), style="bold"), soft_wrap=True)
        return
    for line in text.splitlines() or [""]:
        console.print(Text("    " + line, style="bold"), soft_wrap=True)


def show(console: Console, request: dict, workspace) -> None:
    name, args = request["name"], request["args"] if isinstance(request["args"], dict) else {}
    if name == "run_host":
        console.print(Text("⚠ run_host asks to run this OUTSIDE the sandbox (network, your credentials):", style="yellow"))
        _exact(console, str(args.get("command", "")))
        console.print(Text(f"  in {workspace}", style="dim"))
    elif name in ("write_file", "edit_file"):
        console.print(Text(f"⚠ {name} asks to change a file in {workspace}:", style="yellow"))
        _exact(console, str(args.get("file_path", "")))
        if name == "edit_file":
            old, new = sanitize(str(args.get("old_string", ""))), sanitize(str(args.get("new_string", "")))
            rows = [r for r in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=2)
                    if not r.startswith(("---", "+++", "@@"))]
        else:
            rows = ["+" + line for line in sanitize(str(args.get("content", ""))).splitlines()]
        for row in rows[:40]:
            console.print(Text(f"  {row[:1]} {row[1:]}", style={"-": "red", "+": "green"}.get(row[:1], "dim")), soft_wrap=True)
        if len(rows) > 40:
            console.print(Text(f"  … +{len(rows) - 40} lines", style="dim"))
    else:
        console.print(Text(f"⚠ {sanitize(str(name))} asks for approval:", style="yellow"))
        _exact(console, json.dumps(args, ensure_ascii=False))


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
