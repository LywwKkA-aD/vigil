"""/diff: what the model's file tools changed in the last request, as lines for the terminal. The earlier version of
each file comes from the journal behind /undo; nothing is written. Changes made by commands are not seen there."""
import difflib

from vigil.ui.sanitize import sanitize

MOST = 200                                 # lines of difference shown for all files together, unless one file is asked for
LARGEST = 10_000                           # lines of both versions together that are still compared (about half a second)
NOTHING = "the last request changed no files with the file tools (changes made by commands are not seen)"


def _text(data: bytes) -> list[str] | None:
    """The lines of a text file; None for a file that is not text."""
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace").splitlines()


def _one(change) -> tuple[str, list[tuple[str, str]]]:
    """The heading of one file and the rows of its difference."""
    name, before, now = sanitize(change.path), change.before, change.now
    if change.kind == "unkept":
        return f"{name} (no earlier version to compare with: {sanitize(change.note)})", []
    old, new = _text(before or b""), _text(now or b"")
    if old is None or new is None:
        return f"{name} (binary: {len(before or b'')} bytes before, {len(now or b'')} bytes now)", []
    if len(old) + len(new) > LARGEST:
        return f"{name} (too large to compare here: {len(old)} lines before, {len(new)} lines now)", []
    if change.note and now is not None:
        heading = f"{name} ({sanitize(change.note)}: the difference to the file as it is now)"
    elif change.note:
        heading = f"{name} ({sanitize(change.note)})"
    else:
        heading = f"{name} (new file)" if change.kind == "made" else name
    rows = []
    for row in difflib.unified_diff(old, new, lineterm="", n=2):
        if row.startswith(("---", "+++")):
            continue
        if row.startswith("@@"):
            if rows:
                rows.append(("    …", "dim"))
            continue
        rows.append((f"  {row[:1]} {sanitize(row[1:])}", {"-": "rem", "+": "add"}.get(row[:1], "dim")))
    return heading, rows


def lines(changes: list, only: str | None = None, most: int = MOST) -> list[tuple[str, str]]:
    """(text, kind) of every line to print; kind is "head", "add", "rem", "dim" or "warn". `only`: one file, whole."""
    if only:
        chosen = [c for c in changes if c.path == only.lstrip("/")]
        if not chosen:
            names = ", ".join(sanitize(c.path) for c in changes) or "none"
            return [(f"{sanitize(only)} is not among the files the last request changed: {names}", "warn")]
        heading, rows = _one(chosen[0])
        return [(heading, "head"), *rows]
    if not changes:
        return [(NOTHING, "dim")]
    out: list[tuple[str, str]] = []
    share = max(most // len(changes), 10)              # a long file does not push the others out
    for change in changes:
        heading, rows = _one(change)
        out.append((heading, "head"))
        out += rows[:share]
        if len(rows) > share:
            out.append((f"  … {len(rows) - share} more lines of {sanitize(change.path)}: /diff {sanitize(change.path)} shows them all", "dim"))
    return out
