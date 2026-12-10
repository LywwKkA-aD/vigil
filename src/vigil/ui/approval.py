"""The approval question: what exactly will run, where, and what the answer means.

It is drawn as a box in ember titled "needs your approval", printed once (it is never drawn again, also not after
the window changes size). In a window narrower than BOX_WIDTH it is a bar in front of its lines instead, and if the
box cannot be drawn for any reason it is the plain lines."""
import difflib
import json

from rich.cells import cell_len
from rich.console import Console, Group
from rich.style import Style
from rich.text import Text

from vigil.ui.render import REJECTED  # noqa: F401 - the answer the model gets for a plain no
from vigil.ui.sanitize import reveal, sanitize, shorten_blanks
from vigil.ui.theme import Look
from vigil.ui.theme import look as _look
from vigil.web import SEARCH, WEB_ALLOW, WEB_IN_CONTEXT

QUESTION = "  y = yes, n = no, a = always allow this exact command in this session, or type a note for the model: "
QUESTION_QUERY = "  y = yes, n = no, a = send this session's queries without asking, or type a note for the model: "
QUESTION_ONCE = "  y = yes, n = no, or type a note for the model: "
TITLE = " needs your approval "
BOX_WIDTH = 40          # narrower than this, a bar in front of the lines instead of a box


def _asked(request: dict | None) -> str:
    """The question whose "a" keeps its word: where the next call like this one would be asked about again (a rule of
    the engineer asks, web text is in the conversation, a file is written), there is no "a"."""
    name = (request or {}).get("name", "run_host")
    reason = str((request or {}).get("reason") or "")
    if reason.startswith("your rule ") or reason == WEB_IN_CONTEXT or name not in ("run_host", SEARCH):
        return QUESTION_ONCE
    return QUESTION_QUERY if name == SEARCH else QUESTION


def question(request: dict | None = None) -> list[tuple[str, str]]:
    """The question for this request, with the keys picked out in the core tone."""
    pieces: list[tuple[str, str]] = []
    for part in _asked(request).split(", "):
        key, sep, rest = part.partition(" = ")
        pieces += [("class:key", key), ("class:dim", sep + rest + ", ")] if sep else [("class:dim", part)]
    return pieces


HIDDEN = "  ! it contains control characters that could hide what it does; shown escaped:"


def _exact(text: str, look: Look) -> list[tuple[str, Style, bool]]:
    """The lines that show text the user is about to approve. If it holds characters a terminal would act on, show it
    escaped; a long run of blanks, which would push the rest of a line out of sight, is shown by its length."""
    rows = []
    if sanitize(text) != text:
        rows.append((HIDDEN, look.err + look.strong, False))
        text = text.encode("unicode_escape").decode("ascii")
    if shorten_blanks(text) != text:
        rows.append(("  ! it contains long runs of blanks that could push part of it out of sight; shown shortened:",
                     look.err + look.strong, False))
        text = shorten_blanks(text)
    return rows + [("    " + line, look.strong, True) for line in text.splitlines() or [""]]


_WHERE = {("searxng",): "to your search server", ("brave",): "to Brave Search, with your key",
          ("searxng", "brave"): "to your search server, then to Brave Search with your key if that finds nothing or does not answer",
          ("brave", "searxng"): "to Brave Search with your key, then to your search server if that finds nothing or does not answer"}


def _rows(request: dict, workspace, look: Look, via: tuple = ("searxng",)) -> list[tuple[str, Style, bool]]:
    """What the question shows, line by line: the text, its style, and whether the terminal wraps it (a long line
    of a command or a change is printed whole)."""
    name, args = request["name"], request["args"] if isinstance(request["args"], dict) else {}
    reason = sanitize(str(request.get("reason") or ""))
    ruled = reason.startswith(("your rule ", "it "))          # a rule of the engineer, or the auto mode's own list
    because = [(f"  ! {reason}", look.err + look.strong, False)] if ruled else []
    if name == "run_host":
        return [("⚠ run_host asks to run this OUTSIDE the sandbox (network, your credentials):", look.warn, False),
                *_exact(str(args.get("command", "")), look),
                (f"  in {sanitize(str(workspace))}", look.dim, False),
                *because,
                *([(f"  ! {reason}: check that this sends out nothing you did not mean to send", look.err + look.strong, False)]
                  if reason and not ruled else [])]
    if name == "run":
        return [("⚠ run asks to run this in the sandbox:", look.warn, False), *_exact(str(args.get("command", "")), look), *because]
    if name == SEARCH:
        where = _WHERE.get(tuple(via), _WHERE[("searxng",)])
        return [(f"⚠ web_search asks to send this query {where} (it leaves this machine):", look.warn, False),
                *_exact(str(args.get("query", "")), look),
                *because,
                *([(f"  ! it seems to hold {reason}", look.err + look.strong, False)] if reason and not ruled else [])]
    if name in ("write_file", "edit_file"):
        rows = [(f"⚠ {name} asks to change a file in {sanitize(str(workspace))}:", look.warn, False),
                *_exact(str(args.get("file_path", "")), look), *because]
        texts = [str(args.get(key, "")) for key in (("old_string", "new_string") if name == "edit_file" else ("content",))]
        shown = [reveal(text) for text in texts]          # what will be written, hidden characters included
        if shown != [text.replace("\r\n", "\n") for text in texts]:
            rows.append((HIDDEN, look.err + look.strong, False))
        if name == "edit_file":
            changes = [r for r in difflib.unified_diff(shown[0].split("\n"), shown[1].split("\n"), lineterm="", n=2)
                       if not r.startswith(("---", "+++", "@@"))]
        else:
            changes = ["+" + line for line in shown[0].splitlines()]
        rows += [(f"  {row[:1]} {row[1:]}", {"-": look.rem, "+": look.add}.get(row[:1], look.dim), True) for row in changes[:40]]
        if len(changes) > 40:
            rows.append((f"  … +{len(changes) - 40} lines", look.dim, False))
        return rows
    return [(f"⚠ {sanitize(str(name))} asks for approval:", look.warn, False),
            *_exact(json.dumps(args, ensure_ascii=False), look)]


def _wrapped(console: Console, text: str, style: Style, width: int) -> list[Text]:
    """Text cut into lines of at most `width` terminal cells, the later ones as far in as the first."""
    indent = min(len(text) - len(text.lstrip(" ")), width // 2)
    body = Text(text[indent:], style=style)
    pieces = body.wrap(console, max(1, width - indent), overflow="fold", no_wrap=False) if body.plain else [Text()]
    return [Text.assemble(" " * indent, piece) for piece in pieces]


def _framed(console: Console, rows: list[tuple[str, Style, bool]], look: Look) -> list[Text]:
    """The lines of the box (or of the bar in a narrow window), each as wide as the window at most."""
    width = console.width
    inside = [(text[2:] if text.startswith("  ") else text, style) for text, style, _ in rows]
    if width < BOX_WIDTH:
        bar = Text("┃ ", style=look.accent)
        return [Text.assemble(bar, line) for text, style in inside for line in _wrapped(console, text, style, width - 2)]
    room = width - 4
    lines = [Text.assemble(("╭─", look.accent), (TITLE, look.accent + Style(bold=True)),
                           ("─" * (width - cell_len(TITLE) - 3) + "╮", look.accent))]
    for text, style in inside:
        for line in _wrapped(console, text, style, room):
            lines.append(Text.assemble(("│ ", look.accent), line, " " * (room - line.cell_len), (" │", look.accent)))
    lines.append(Text("╰" + "─" * (width - 2) + "╯", style=look.accent))
    if any(line.cell_len != width for line in lines):
        raise ValueError("a line of the box is not as wide as the window")
    return lines


def show(console: Console, request: dict, workspace, look: Look | None = None, via: tuple = ("searxng",)) -> None:
    """`via`: the search services a query is sent to, in their order (Config.search_services)."""
    look = look or _look()
    rows = _rows(request, workspace, look, via)
    try:
        lines = _framed(console, rows, look) if console.width >= 6 else None
    except Exception:  # noqa: BLE001 - the box is a nicety: the question is asked in plain lines then
        lines = None
    if lines is not None:
        for line in lines:
            line.no_wrap, line.overflow = True, "crop"
        console.print(Group(*lines), crop=True, soft_wrap=False)
        return
    for text, style, whole in rows:
        console.print(Text(text, style=style), soft_wrap=whole or None)


def decide(answer: str, request: dict) -> tuple[dict, str | None] | None:
    """The decision for an answer, and the command to allow for the session if any. None: no answer yet."""
    text = answer.strip()
    if not text:
        return None
    low = text.lower()
    if low in ("y", "yes"):
        return {"type": "approve"}, None
    if low in ("a", "always"):
        if _asked(request) == QUESTION_ONCE:
            return {"type": "approve"}, None              # "always" is not on offer here: a yes for this call, nothing kept
        args = request["args"] if isinstance(request["args"], dict) else {}
        if request["name"] == SEARCH:
            return {"type": "approve"}, WEB_ALLOW
        command = args.get("command") if request["name"] == "run_host" else None
        return {"type": "approve"}, command if isinstance(command, str) else None
    if low in ("n", "no"):
        return {"type": "reject", "message": REJECTED}, None
    return {"type": "reject", "message": text}, None
