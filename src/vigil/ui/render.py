"""Turns the event stream into terminal output: finished blocks are printed once and scroll away like normal
output; one small live area at the bottom shows what is happening now (thinking, a running tool, the tail of the
answer while it streams)."""
import difflib
import json
import os
import re
import time
from dataclasses import dataclass

from rich.cells import cell_len, set_cell_size
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import CodeBlock, Heading, ListElement, Markdown
from rich.segment import ControlType, Segment, Segments
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text

from vigil.refusal import REFUSED_AGAIN, REJECTED
from vigil.ui import blocks
from vigil.ui.sanitize import reveal, sanitize
from vigil.ui.theme import Look
from vigil.web.sources import lines as source_lines
from vigil.ui.theme import look as _look

_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_FLICKER = (1, 2, 1, 0, 1, 2, 2, 1, 0, 1)   # the tones the busy sign takes in turn, 0 deep, 1 ember, 2 core: a small fire
# The logo's fire: 9 x 10 pixels (d deep, e ember, c core), drawn two pixels a cell with half blocks.
FLAME = ("....d....", "...dd....", "...ded.d.", "..deeedd.", ".ddeeeed.",
         ".deecceed", "ddeecceed", "ddeecceed", ".deeeeed.", "..ddddd..")
HEADER_FIRE_WIDTH = 60      # narrower than this, the header is its lines of text without the fire
_METER = 12
_DECLINED = re.compile(r"User rejected the tool call for `[^`]*` with reason: (.*)", re.S)
_EXIT = re.compile(r"\n?\[exit code (\d+)\]\s*$")
# A long tool result is set aside by deepagents and replaced by a note for the model with a numbered preview.
_SET_ASIDE = re.compile(r"Tool result too large, the result of this tool call \S+ was saved in the filesystem at this path: "
                        r"(\S+)\n.*?\nHere is a preview[^\n]*:\n\n(.*)", re.S)
_NUMBERED = re.compile(r"^\d+(?:\.\d+)?  |^\.\.\. \[(\d+) lines truncated\] \.\.\.$", re.M)
_SUMMARY_KEY = {"run": "command", "run_host": "command", "read_file": "file_path", "write_file": "file_path",
                "edit_file": "file_path", "ls": "path", "glob": "pattern", "grep": "pattern", "lookup": "query",
                "web_search": "query", "web_fetch": "source"}


@dataclass
class Status:
    model: str = ""
    effort: str = ""
    context_used: int = 0
    context_max: int = 0
    tok_per_s: float | None = None
    first_token_s: float | None = None


def status_line(s: Status) -> str:
    speed = f"{s.tok_per_s:.0f}" if s.tok_per_s else "–"
    first = f"{s.first_token_s:.1f}" if s.first_token_s is not None else "–"
    return (f"{s.model} {s.effort} │ context {s.context_used // 1000}K / {s.context_max // 1000}K │ "
            f"{speed} tok/s │ first token {first} s")


def _short(path, room: int = 60) -> str:
    """A folder as people write it: the home folder is ~, and a path wider than `room` cells keeps its end."""
    text, home = sanitize(str(path)), os.path.expanduser("~")
    if text == home or text.startswith(home + "/"):
        text = "~" + text[len(home):]
    if cell_len(text) <= room:
        return text
    end, width = len(text), 0
    while end > 0 and width + cell_len(text[end - 1]) <= room - 1:
        end, width = end - 1, width + cell_len(text[end - 1])
    return "…" + text[end:]


def _meter_tone(cell: int) -> str:
    """The tone of a filled cell of the context meter: the first third deep, then ember, then core."""
    return "lo" if cell < _METER / 3 else "accent" if cell < 2 * _METER / 3 else "core"


def toolbar(s: Status, look: Look, width: int, workspace) -> list[tuple[str, str]]:
    """The status bar under the input line, as styled pieces: the folder on the left; on the right how full the
    context is and how fast the model answers. Never wider than the terminal."""
    share = s.context_used / s.context_max if s.context_max else 0.0
    full = min(_METER, max(1 if s.context_used else 0, round(share * _METER)))
    right = [("class:dim", "ctx "), *[(f"class:{_meter_tone(i)}", "▰") if i < full else ("class:border", "▱")
                                      for i in range(_METER)],
             ("", f"  {s.context_used // 1000}K/{s.context_max // 1000}K")]
    extras = ([f"   {s.tok_per_s:.0f} tok/s"] if s.tok_per_s else []) + \
             ([f"   first token {s.first_token_s:.1f} s"] if s.first_token_s is not None else [])
    taken = sum(cell_len(text) for _, text in right)
    for extra in extras:
        if taken + cell_len(extra) <= width:
            right.append(("class:dim", extra))
            taken += cell_len(extra)
    room = width - taken - 2
    left = _short(workspace, room) if room >= 8 else ""
    return [("class:dim", left), ("", " " * max(0, width - taken - cell_len(left))), *right][:None if taken <= width else 0]


def _fire(look: Look) -> list[Text]:
    """The logo's fire as five rows of nine cells: a cell is a pixel above and one below."""
    tones = dict(zip("dec", look.flame))
    rows = []
    for top, bottom in zip(FLAME[::2], FLAME[1::2]):
        row = Text()
        for a, b in zip(top, bottom):
            if a == "." and b == ".":
                row.append(" ")
            elif b == ".":
                row.append("▀", Style(color=tones[a]))
            elif a == ".":
                row.append("▄", Style(color=tones[b]))
            elif tones[a] == tones[b]:
                row.append("█", Style(color=tones[a]))
            else:
                row.append("▀", Style(color=tones[a], bgcolor=tones[b]))
        rows.append(row)
    return rows


def _clip(text: str, room: int) -> str:
    return text if cell_len(text) <= room else set_cell_size(text, max(0, room - 1)) + "…"


def banner(look: Look, s: Status, workspace, version: str, width: int = 80, colour: bool = True,
           greeting: str | None = None) -> Group:
    """What the program shows when it starts: the logo's fire beside the name and version, the model, the
    workspace, and under them what the fire says (`greeting`, vigil.persona). Without the fire (only its lines of
    text) in a narrow window or a terminal without colour."""
    model, effort, context = sanitize(s.model), sanitize(str(s.effort)), f"{s.context_max // 1000}K context"
    lines = [Text.assemble(("vigil", look.strong), (f"  {version}", look.dim)),
             Text.assemble(model, (f"   {effort}   {context}", look.dim)),
             Text.assemble(_short(workspace), ("   /help for commands", look.dim))]
    said = [Text(greeting, style=look.dim)] if greeting else []
    if not colour or width < HEADER_FIRE_WIDTH:
        return Group(*lines, *said)
    try:
        room = width - 14                                   # "  ", nine cells of fire, "   "
        help_ = "   /help for commands"
        lines = [lines[0],
                 Text.assemble(_clip(model, room - cell_len(f"   {effort}   {context}")), (f"   {effort}   {context}", look.dim)),
                 Text.assemble(_short(workspace, max(8, room - cell_len(help_))), (help_, look.dim))]
        rows = [Text.assemble("  ", fire, "   ", text, no_wrap=True, overflow="ellipsis")
                for fire, text in zip(_fire(look), [Text(), *lines, Text(_clip(greeting, room), style=look.dim) if greeting else Text()])]
        return Group(Text(""), *rows, Text(""))
    except Exception:  # noqa: BLE001 - a header that cannot be drawn is its lines of text
        return Group(*lines, *said)


class _Busy:
    """A line for something that is going on now. In a terminal that we animate, the sign moves and the line says
    for how long it has been going on."""

    def __init__(self, look: Look, sign: str, body: Text, since: float, animate: bool) -> None:
        self.look, self.sign, self.body, self.since, self.animate = look, sign, body, since, animate

    def __rich_console__(self, console, options):
        now = time.monotonic()
        sign = _FRAMES[int(now * 10) % len(_FRAMES)] if self.animate else self.sign
        tone = (self.look.lo, self.look.accent, self.look.core)[_FLICKER[int(now * 5) % len(_FLICKER)]] \
            if self.animate else self.look.accent       # drawn at the pace of the spinner: no redraw of its own
        took = (f"  {now - self.since:.0f} s", self.look.dim) if self.animate else ""
        yield Text.assemble((sign + " ", tone), self.body, took, no_wrap=True, overflow="ellipsis")


class _Heading(Heading):
    """Headings at the left margin, without the centred box of the stock renderer, behind an ember bar."""

    def __rich_console__(self, console, options):
        heading = Text.assemble(("▌ ", console.get_style("vigil.bar", default="none")), self.text)
        heading.justify = "left"
        yield heading


def _fills(console: Console) -> bool:
    """The terminal can be told to paint the rest of a line: colours, and escape sequences are welcome."""
    return bool(console.is_terminal and console.color_system and not console.no_color and not console.is_dumb_terminal)


class _Code(CodeBlock):
    """A code block on the raised surface, from edge to edge with an empty raised row above and below. The surface
    to the right of a line is painted by erasing the rest of the line with the surface's colour set, never by
    writing blanks: a copied command must not carry blanks after its end (a shell line ending in a backslash breaks).
    Where that cannot be done (no colour, not a terminal, a theme without the surface) the lines stand plain."""

    def __rich_console__(self, console, options):
        try:
            rows = self._rows(console, options)
        except Exception:  # noqa: BLE001 - drawn as the stock block then
            yield from super().__rich_console__(console, options)
            return
        yield from rows

    def _rows(self, console, options) -> list[Segments]:
        code = str(self.text).rstrip()
        width = max(1, options.max_width - 2)              # as wide as the stock block: one blank on either side
        syntax = Syntax(code, self.lexer_name, theme=self.theme, word_wrap=True, padding=0)
        lines = console.render_lines(syntax, options.update(width=width, height=None), pad=False)
        surface = console.get_style("vigil.code_block", default="none")
        fill = bool(surface.bgcolor) and _fills(console)
        if not fill:
            surface = Style()
        # an empty row: the erase alone, or a blank that is trimmed later (a row with nothing is taken for the empty
        # line Rich starts a list with). A code line is never as wide as the window, so the erase never meets a
        # cursor that waits at the last column (where it would erase the last character).
        end = [Segment("\x1b[K", Style(bgcolor=surface.bgcolor), [(ControlType.ERASE_IN_LINE, 0)])] if fill else []
        empty = Segments([*(end or [Segment(" ")]), Segment.line()])
        rows = [empty]
        for line in lines:
            line = _trimmed(line, blanks_too=True)
            start = [Segment(" ", surface)] if line else []
            rows.append(Segments([*start, *Segment.apply_style(line, surface), *end, Segment.line()]))
        return [*rows, empty]


class _List(ListElement):
    """Numbers take two columns up to 99 items: the items of a streamed list are printed a few at a time, and each
    part must line up with the others."""

    def __rich_console__(self, console, options):
        if self.list_type == "bullet_list_open":
            yield from super().__rich_console__(console, options)
            return
        last = max(self.list_start + len(self.items), 10)
        for index, item in enumerate(self.items):
            yield from item.render_number(console, options, self.list_start + index, last)


class _Markdown(Markdown):
    """Rich's Markdown, parsed as vigil.ui.blocks parses it: HTML as plain text, the link definitions printed earlier,
    the numbering of a list that was cut."""
    elements = {**Markdown.elements, "heading_open": _Heading, "bullet_list_open": _List, "ordered_list_open": _List,
                "fence": _Code, "code_block": _Code}

    def __init__(self, markup: str, refs: dict | None = None, number: int | None = None, **options) -> None:
        super().__init__("", **options)
        self.markup = markup
        self.parsed = blocks.parse(markup, refs or {}, number)[0]


def summary(name: str, args) -> str:
    """One line that says what a tool call does."""
    if not isinstance(args, dict):
        text = str(args)
    elif name in _SUMMARY_KEY and isinstance(args.get(_SUMMARY_KEY[name]), str):
        text = args[_SUMMARY_KEY[name]]
        if name == "grep" and args.get("path"):
            text += f" in {args['path']}"
    else:
        text = json.dumps(args, ensure_ascii=False)
    first, _, rest = sanitize(text).strip().partition("\n")
    return first.expandtabs(4) + (" …" if rest.strip() else "")      # as wide as it is drawn, for _fit


class Renderer:
    def __init__(self, console: Console, *, show_thinking: bool = False, status: Status | None = None,
                 tail_lines: int = 8, refresh_s: float = 0.08, animate: bool = False, look: Look | None = None) -> None:
        self.console = console
        self.look = look or _look()
        console.push_theme(self.look.markdown)
        self.show_thinking = show_thinking
        self.status = status or Status()
        self._tail, self._refresh_s, self._animate = tail_lines, refresh_s, animate
        self._live: Live | None = None
        self._text = ""                 # the answer text that is streaming now
        self._shown = ""                # the last text block printed in full
        self._sources: dict | None = None    # the sources of the answer that is being given, until it stands
        self._done = 0                  # characters of it (sanitized) printed for good, a whole number of blocks
        self._cut = blocks.Cut(0, False, None, False, {})     # where the printed part ends
        self._drawn_at = 0.0
        self._thinking = ""
        self._thinking_since = 0.0
        self._calls: dict[str, tuple[dict, float]] = {}       # calls shown as running
        self._asked: dict[str, tuple[dict, float]] = {}       # calls of an approval question: none runs before an answer
        self._unseen: list[dict] = []
        self._finished: dict[str, None] = {}     # ids of the last steps shown with their result, oldest first
        self._after_step = False        # the last thing printed was a step (thinking, a tool), not answer text

    def set_look(self, look: Look) -> None:
        self.console.pop_theme()
        self.console.push_theme(look.markdown)
        self.look = look

    # ---- the live area

    def _activity(self, renderable=None) -> None:
        if not self.console.is_terminal:
            return
        if self._live is None:
            if renderable is None:
                return
            self._live = Live(Group(), console=self.console, transient=True, auto_refresh=self._animate, refresh_per_second=10)
            self._live.start()
        self._live.update(renderable if renderable is not None else Group(), refresh=True)

    def close(self) -> None:
        """End the live area; call when a run is over or before asking the user something."""
        if self._live is not None:
            self._live.update(Group(), refresh=True)
            self._live.stop()
            self._live = None

    def _print(self, renderable) -> None:
        """Print for good. A Text meant to stay on one line is cut at the terminal's edge: Console.print does not
        keep the no_wrap of a Text it is given, so it is passed on here."""
        one_line = isinstance(renderable, Text) and bool(renderable.no_wrap)
        self.console.print(renderable, markup=False, highlight=False, soft_wrap=False, no_wrap=one_line or None,
                           overflow=renderable.overflow if one_line else None, crop=True)

    # ---- events

    def feed(self, event: dict) -> None:
        kind = event["type"]
        if kind == "thinking_delta":
            self._end_text()
            if not self._thinking:
                self._thinking_since = time.monotonic()
            self._thinking += event["text"]
            self._activity(_Busy(self.look, "∴", Text(f"thinking… ~{len(self._thinking) // 4} tokens", style=self.look.dim),
                                 self._thinking_since, self._animate))
        elif kind == "text_delta":
            self._end_thinking()
            self._text += event["text"]
            self._draw_text(final=False)
        elif kind == "asked_again":                         # the reply streamed so far is not used
            if self._text:
                self._end_text()
                self._print(Text("◇ that reply was not used; the model is asked again", style=self.look.dim))
        elif kind == "usage":
            self._settle()
            used = (event.get("prompt_tokens") or 0) + (event.get("completion_tokens") or 0)
            if used:
                self.status.context_used = used
            self.status.tok_per_s = event.get("tok_per_s") or self.status.tok_per_s
            if event.get("first_token_s") is not None:
                self.status.first_token_s = event["first_token_s"]
        elif kind == "tool_call":
            self._settle()
            self._calls[event["id"]] = (event, time.monotonic())
            if "error" in event:          # it does not run: shown at once, its result (if any comes) is not waited for
                self._finish_call({"id": event["id"], "name": event["name"], "text": "", "ok": False})
                return
            self._running(event["name"], event["args"])
        elif kind == "tool_result":
            if event["id"] not in self._calls and event["id"] in self._finished:
                return                    # sent again when a run goes on after an approval: shown already
            self._settle()
            self._finish_call(event)
            self._activity(None)
        elif kind == "skills":
            if event.get("pinned"):
                self._print(Text(f"◇ skill attached: {sanitize(', '.join(event['pinned']))}", style=self.look.dim))
            if event.get("hinted"):
                self._print(Text(f"◇ skills named to the model: {sanitize(', '.join(event['hinted']))}", style=self.look.dim))
        elif kind == "requirements":
            if event["items"]:
                self._print(Text(f"◇ {len(event['items'])} requirements noted", style=self.look.dim))
        elif kind == "check":
            self._check(event)
        elif kind == "sources":
            self._sources = event                          # shown under the answer, once it stands
        elif kind == "compaction":
            self._settle()
            if event.get("error"):
                self._print(Text("■ the context could not be compacted: " + sanitize(str(event["error"])), style=self.look.warn))
            else:
                self.status.context_used = event["after"]
                how = {"none": " without a summary", "cut": " with a summary that was cut off"}.get(event.get("summary"), "")
                self._print(Text(f"◇ context compacted{how}: {event['before'] // 1000}K → {event['after'] // 1000}K tokens · "
                                 f"the earlier part is in {sanitize(str(event['file']))}",
                                 style=self.look.warn if how else self.look.dim))
        elif kind == "answer":
            self._settle()
            if event["text"].strip() != self._shown.strip():   # a check changed the reply after it streamed
                self._print(Text("◇ final answer:", style=self.look.dim))
                self._text = event["text"]
                self._end_text()
            listed, self._sources = source_lines(self._sources or {}), None
            if listed:                                         # written by vigil from what it fetched, not by the model
                self._print(Text(""))
                for line in listed:
                    self._print(Text(sanitize(line), style=self.look.dim))
        elif kind == "thinking_trim":
            self._settle()
            self.status.context_used = event["after"]
            self._print(Text(f"◇ context: thinking of {event['replies']} earlier steps dropped: "
                             f"{event['before'] // 1000}K → {event['after'] // 1000}K tokens", style=self.look.dim))
        elif kind == "result_trim":
            self._settle()
            self.status.context_used = event["after"]
            n, replies = event["results"], event.get("replies") or 0
            what = (f"{n} older tool results cut to their start and end" if n != 1 else "1 older tool result cut to its start and end")
            what += f", thinking of {replies} earlier steps dropped" if replies else ""
            self._print(Text(f"◇ context: {what} (whole text in {sanitize(event['file'])}): "
                             f"{event['before'] // 1000}K → {event['after'] // 1000}K tokens", style=self.look.dim))
        elif kind == "notice":
            self._settle()
            self._print(Text("■ " + sanitize(event["text"]), style=self.look.warn))
        elif kind == "error":
            self._settle()
            self._print(Text("✘ " + sanitize(event["text"]), style=self.look.err))
        elif kind == "done":
            self._settle()
            self._sources = None
            if event.get("reason") == "approval":
                self._asked.update(self._calls)
                while len(self._asked) > 256:
                    del self._asked[next(iter(self._asked))]
                self._calls.clear()
            else:                                    # calls still open were cut off: they may have changed things
                self._unfinished("stopped" if event.get("reason") == "cancelled" else "not finished")
            if event.get("reason") == "cancelled":
                self._print(Text("■ cancelled", style=self.look.warn))
            self.close()

    def approved(self, requests: list[dict]) -> None:
        """The calls the engineer approved run now, and their results come when they are done: show them as running,
        so that a command that takes minutes is not taken for a hang, and a stop says it was cut off."""
        self._unseen = []                  # approved calls whose step was not shown (asked again after a restart)
        for request in requests:
            same = [i for i, (call, _) in self._asked.items() if call["name"] == request["name"] and call["args"] == request["args"]]
            if same:
                self._calls[same[0]] = (self._asked.pop(same[0])[0], time.monotonic())
            else:
                self._unseen.append(request)
        if requests:
            self._running(requests[-1]["name"], requests[-1]["args"])

    def _running(self, name, args) -> None:
        shown = sanitize(str(name))
        body = Text.assemble((shown, self.look.strong), " ", self._fit(summary(str(name), args), len(shown) + 12),
                             (" …", self.look.dim))
        self._activity(_Busy(self.look, "●", body, time.monotonic(), self._animate))

    def _unfinished(self, word: str) -> None:
        for call, started in self._calls.values():
            name, took = sanitize(call["name"]), f" {time.monotonic() - started:.1f} s"
            self._print(Text.assemble(("● ", self.look.warn), (name, self.look.strong), " ",
                                      self._fit(summary(call["name"], call["args"]), len(name) + len(took) + len(word) + 8),
                                      "  ", ("■ " + word, self.look.warn), (took, self.look.dim), no_wrap=True,
                                      overflow="ellipsis"))
            self._after_step = True
        self._calls.clear()

    def _fit(self, text: str, taken: int) -> str:
        """Shorten text so that a line with `taken` other cells stays on one terminal line."""
        room = max(10, self.console.width - taken)
        return text if cell_len(text) <= room else set_cell_size(text, room - 1) + "…"

    def _settle(self) -> None:
        self._end_thinking()
        self._end_text()

    def _end_thinking(self) -> None:
        if not self._thinking:
            return
        if self.show_thinking:
            self._print(Text(sanitize(self._thinking).strip(), style=self.look.dim + Style(italic=True)))
        seconds = time.monotonic() - self._thinking_since
        self._print(Text(f"∴ thought for {seconds:.1f} s (~{len(self._thinking) // 4} tokens)", style=self.look.dim))
        self._thinking = ""
        self._after_step = True
        self._activity(None)

    def _end_text(self) -> None:
        if self._text:
            self._draw_text(final=True)
            self._shown, self._text, self._done, self._cut = self._text, "", 0, blocks.Cut(0, False, None, False, {})

    def _draw_text(self, final: bool) -> None:
        """Print the blocks that will not change any more; keep the rest in the live area, of which the last few lines
        show. A redraw takes longer as the answer grows, so the next one waits refresh_s after it ended."""
        if not final and (not self.console.is_terminal or time.monotonic() - self._drawn_at < self._refresh_s):
            return
        rest = sanitize(self._text)[self._done:]
        settled = blocks.Cut(len(rest), False, None, True, self._cut.refs) if final else \
            blocks.cut(rest, self._cut.refs, self._cut.number)
        if settled.chars:
            self._print_part(rest[:settled.chars], settled)
            rest = rest[settled.chars:]
        if final:
            self._activity(None)
        else:
            source = blocks.preview(rest)
            lines = self._render(source, self._cut.number if source == rest else None, settled.refs)
            self._activity(_block([_trimmed(line) for line in lines[-self._tail:]]))
        self._drawn_at = time.monotonic()

    def _render(self, text: str, number: int | None, refs: dict) -> list[list[Segment]]:
        markdown = _Markdown(text, refs, number, hyperlinks=False, code_theme=self.look.code_theme)
        lines = self.console.render_lines(markdown, pad=False)
        while lines and not "".join(segment.text for segment in lines[0]):
            lines.pop(0)                                  # Rich starts a list with an empty line; the gap decides
        return [_trimmed(line) for line in lines]

    def _print_part(self, part: str, settled: blocks.Cut) -> None:
        """Print settled blocks for good, with the blank line between blocks that the whole answer would have."""
        lines = self._render(part, self._cut.number, settled.refs)
        if lines:
            if self._after_step or self._cut.gap:          # air between the steps and the answer, or between blocks
                self._print(Text(""))
            self._after_step = False
            self._print(_block(lines))
        self._done += settled.chars
        self._cut = settled if lines else settled._replace(gap=self._cut.gap)

    def _finish_call(self, result: dict) -> None:
        name = result.get("name") or "tool"
        alike = [r for r in self._unseen if r["name"] == name]    # one approved call of that name: it is this one
        call, started = self._calls.pop(result["id"], None) or self._asked.pop(result["id"], None) or \
            ({"name": name, "args": alike[0]["args"] if len(alike) == 1 else {}}, time.monotonic())
        self._finished[result["id"]] = None
        while len(self._finished) > 256:
            del self._finished[next(iter(self._finished))]
        name, text = sanitize(call["name"]), sanitize(result["text"])
        set_aside = _SET_ASIDE.match(text)
        if set_aside:                     # the output as the preview shows it, and where the whole of it is
            text = _NUMBERED.sub(lambda m: f"… {m[1]} lines …" if m[1] else "", set_aside[2])
        code = _EXIT.search(text)
        ok = bool(result["ok"]) and "error" not in call and not (code and code[1] != "0")
        took = f" {time.monotonic() - started:.1f} s"
        colour = self.look.ok if ok else self.look.err
        line = Text.assemble(("● ", colour), (name, self.look.strong), " ",
                             self._fit(summary(call["name"], call["args"]) if call["args"] else "", len(name) + len(took) + 6),
                             "  ", ("✔" if ok else "✘", colour), (took, self.look.dim), no_wrap=True, overflow="ellipsis")
        self._print(line)
        self._after_step = True
        if set_aside:
            self._print(self._under(f"the whole output is in {set_aside[1]}", self.look.dim))
        args = call["args"] if isinstance(call["args"], dict) else {}
        if "error" in call:
            for line in sanitize(str(call["error"])).splitlines():
                self._print(self._under(line, self.look.dim, wrap=True))
        elif ok and name == "edit_file":
            self._diff(str(args.get("old_string", "")), str(args.get("new_string", "")))
        elif ok and name == "write_file":
            self._print(self._under(f"{len(str(args.get('content', '')).splitlines())} lines", self.look.dim))
        elif text == REFUSED_AGAIN:
            self._print(self._under("not approved: refused earlier in this request", self.look.warn))
        elif _DECLINED.match(text):
            reason = _DECLINED.match(text)[1].strip()
            for line in ("not approved" if reason == REJECTED else "not approved: " + reason).splitlines():
                self._print(self._under(line, self.look.warn))
        elif name in ("run", "run_host") or not ok:
            body = _EXIT.sub("", text) if code else text
            shown = [] if body.strip() == "(no output)" else body.strip("\n").splitlines()
            self._snippet(shown, "exit code " + code[1] if code and code[1] != "0" else "", end=not ok)

    def _under(self, text: str, style, wrap: bool = False) -> Text:
        """A line that belongs to the step above it."""
        return Text.assemble(("  │ ", self.look.border), (text, style), no_wrap=not wrap, overflow="fold" if wrap else "ellipsis")

    def _snippet(self, lines: list[str], last: str, limit: int = 6, end: bool = False) -> None:
        """The first lines of the output; the last ones when the step failed, where the error is."""
        if end and len(lines) > limit:
            self._print(self._under(f"… {len(lines) - limit} lines above", self.look.dim))
            lines = lines[-limit:]
        for line in lines[:limit]:
            self._print(self._under(line, self.look.dim))
        if len(lines) > limit:
            self._print(self._under(f"… +{len(lines) - limit} lines", self.look.dim))
        if last:
            self._print(self._under(last, self.look.err))

    def _diff(self, old: str, new: str, limit: int = 40) -> None:
        rows = [r for r in difflib.unified_diff(reveal(old).split("\n"), reveal(new).split("\n"), lineterm="", n=2)
                if not r.startswith(("---", "+++", "@@"))]
        for row in rows[:limit]:
            style = {"-": self.look.rem, "+": self.look.add}.get(row[:1], self.look.dim)
            self._print(self._under(f"{row[:1]} {row[1:]}", style))
        if len(rows) > limit:
            self._print(self._under(f"… +{len(rows) - limit} lines", self.look.dim))

    def _check(self, event: dict) -> None:
        unmet = event.get("unmet")
        if event.get("kind") == "ran_code":
            self._print(Text("◇ check: code was not run after it was written or changed — sent back to the model", style=self.look.dim))
        elif event.get("kind") == "thinking_cut":
            self._print(Text("◇ check: the answer came right after the model server cut the thinking short — sent back to the model",
                             style=self.look.dim))
        elif event.get("kind") == "empty_reply":
            self._print(Text("◇ the reply had no answer and no tool call — the model was asked again", style=self.look.dim))
        elif event.get("kind") == "format":
            what = "one JSON object" if event.get("demand") == "json" else "one code block"
            self._print(Text(f"◇ check: the request asks for only {what}; the text around it was removed from the answer",
                             style=self.look.dim))
            for part in event.get("removed") or []:
                lines = sanitize(str(part)).splitlines()
                for line in lines[:3]:
                    self._print(Text("  · " + line, style=self.look.dim))
                if len(lines) > 3:
                    self._print(Text("  · …", style=self.look.dim))
        elif event.get("kind") == "deliverables":
            count = len(unmet or [])
            what = (f"{'is' if count == 1 else 'are'} left — the answer stands" if event.get("left")
                    else "— sent back to the model")
            self._print(Text(f"◇ check: {count} problem{'' if count == 1 else 's'} with the requested or written files "
                             + what, style=self.look.dim))
            for item in unmet or []:
                self._print(Text("  · " + sanitize(str(item)), style=self.look.dim))
        elif event.get("kind") == "sources":
            self._print(Text("◇ check: the sources of the answer do not hold — sent back to the model", style=self.look.dim))
            for item in unmet or []:
                self._print(Text("  · " + sanitize(str(item)), style=self.look.dim))
        elif event.get("failed"):
            self._print(Text("◇ check: the requirement check could not run (its request to the model server failed); "
                             "the answer was not checked against the request", style=self.look.dim))
        elif unmet is None:
            self._print(Text("◇ check: the checker gave no readable verdict", style=self.look.dim))
        elif not unmet:
            self._print(Text(f"◇ check: all {event.get('total', 0)} requirements met", style=self.look.dim))
        else:
            self._print(Text(f"◇ check: {len(unmet)} of {event.get('total', len(unmet))} not met — sent back to the model", style=self.look.dim))
            for item in unmet:
                self._print(Text("  · " + sanitize(str(item)), style=self.look.dim))


def _block(lines: list[list[Segment]]) -> Segments:
    return Segments([segment for line in lines for segment in (*line, Segment.line())])


def _trimmed(line: list[Segment], blanks_too: bool = False) -> list[Segment]:
    """A line without the blanks that pad it to the terminal's width: when the terminal is made narrower, a padded
    line of the live area wraps, and the live area then takes more rows than it can clear; and a copied line would
    carry them. Blanks with a background colour stay (they are drawn), unless blanks_too."""
    line = list(line)
    while line and not line[-1].control and (blanks_too or not (line[-1].style and line[-1].style.bgcolor)):
        text = line[-1].text.rstrip(" ")
        if text:
            line[-1] = Segment(text, line[-1].style)
            break
        line.pop()
    return line
