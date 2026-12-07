"""Turns the event stream into terminal output: finished blocks are printed once and scroll away like normal
output; one small live area at the bottom shows what is happening now (thinking, a running tool, the tail of the
answer while it streams)."""
import difflib
import json
import re
import time
from dataclasses import dataclass

from rich.cells import cell_len, set_cell_size
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.segment import Segment, Segments
from rich.text import Text

from vigil.ui.sanitize import sanitize

_EXIT = re.compile(r"\n?\[exit code (\d+)\]\s*$")
_SUMMARY_KEY = {"run": "command", "run_host": "command", "read_file": "file_path", "write_file": "file_path",
                "edit_file": "file_path", "ls": "path", "glob": "pattern", "grep": "pattern"}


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


class _Heading(Heading):
    """Headings at the left margin, without the centred box of the stock renderer."""

    def __rich_console__(self, console, options):
        self.text.justify = "left"
        yield self.text


class _Markdown(Markdown):
    elements = {**Markdown.elements, "heading_open": _Heading}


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
    return first + (" …" if rest.strip() else "")


class Renderer:
    def __init__(self, console: Console, *, show_thinking: bool = False, status: Status | None = None,
                 tail_lines: int = 8, refresh_s: float = 0.08, animate: bool = False) -> None:
        self.console = console
        self.show_thinking = show_thinking
        self.status = status or Status()
        self._tail, self._refresh_s, self._animate = tail_lines, refresh_s, animate
        self._live: Live | None = None
        self._text = ""                 # the answer text that is streaming now
        self._printed = 0               # how many of its rendered lines are already printed for good
        self._drawn_at = 0.0
        self._thinking = ""
        self._thinking_since = 0.0
        self._calls: dict[str, tuple[dict, float]] = {}

    # ---- the live area

    def _activity(self, renderable=None) -> None:
        if not self.console.is_terminal:
            return
        if self._live is None:
            if renderable is None:
                return
            self._live = Live(Group(), console=self.console, transient=True, auto_refresh=self._animate, refresh_per_second=6)
            self._live.start()
        self._live.update(renderable if renderable is not None else Group(), refresh=True)

    def close(self) -> None:
        """End the live area; call when a run is over or before asking the user something."""
        if self._live is not None:
            self._live.update(Group(), refresh=True)
            self._live.stop()
            self._live = None

    def _print(self, renderable) -> None:
        self.console.print(renderable, markup=False, highlight=False, soft_wrap=False)

    # ---- events

    def feed(self, event: dict) -> None:
        kind = event["type"]
        if kind == "thinking_delta":
            self._end_text()
            if not self._thinking:
                self._thinking_since = time.monotonic()
            self._thinking += event["text"]
            self._activity(Text(f"∴ thinking… ~{len(self._thinking) // 4} tokens", style="dim"))
        elif kind == "text_delta":
            self._end_thinking()
            self._text += event["text"]
            self._draw_text(final=False)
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
            name = sanitize(event["name"])
            self._activity(Text.assemble(("● ", "yellow"), (name, "bold"), " ",
                                         self._fit(summary(event["name"], event["args"]), len(name) + 6), (" …", "dim"),
                                         no_wrap=True, overflow="ellipsis"))
        elif kind == "tool_result":
            self._settle()
            self._finish_call(event)
            self._activity(None)
        elif kind == "requirements":
            if event["items"]:
                self._print(Text(f"◇ {len(event['items'])} requirements noted", style="dim"))
        elif kind == "check":
            self._check(event)
        elif kind == "notice":
            self._settle()
            self._print(Text("■ " + sanitize(event["text"]), style="yellow"))
        elif kind == "error":
            self._settle()
            self._print(Text("✘ " + sanitize(event["text"]), style="red"))
        elif kind == "done":
            self._settle()
            if event.get("reason") == "cancelled":
                self._print(Text("■ cancelled", style="yellow"))
                self._calls.clear()
            self.close()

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
            self._print(Text(sanitize(self._thinking).strip(), style="dim italic"))
        seconds = time.monotonic() - self._thinking_since
        self._print(Text(f"∴ thought for {seconds:.1f} s (~{len(self._thinking) // 4} tokens)", style="dim"))
        self._thinking = ""
        self._activity(None)

    def _end_text(self) -> None:
        if self._text:
            self._draw_text(final=True)
            self._text, self._printed = "", 0

    def _draw_text(self, final: bool) -> None:
        """Print the rendered lines that will not change any more; keep the last few in the live area."""
        now = time.monotonic()
        if not final and (not self.console.is_terminal or now - self._drawn_at < self._refresh_s):
            return
        self._drawn_at = now
        lines = self.console.render_lines(_Markdown(sanitize(self._text), hyperlinks=False, code_theme="ansi_dark"), pad=False)
        stable = len(lines) if final else max(self._printed, len(lines) - self._tail)
        if stable > self._printed:
            self._print(_block(lines[self._printed:stable]))
            self._printed = stable
        self._activity(None if final else _block(lines[stable:]))

    def _finish_call(self, result: dict) -> None:
        call, started = self._calls.pop(result["id"], ({"name": result.get("name") or "tool", "args": {}}, time.monotonic()))
        name, text = sanitize(call["name"]), sanitize(result["text"])
        code = _EXIT.search(text)
        ok = bool(result["ok"]) and "error" not in call and not (code and code[1] != "0")
        took = f" {time.monotonic() - started:.1f} s"
        line = Text.assemble(("● ", "green" if ok else "red"), (name, "bold"), " ",
                             self._fit(summary(call["name"], call["args"]), len(name) + len(took) + 6),
                             "  ", ("✔" if ok else "✘", "green" if ok else "red"), (took, "dim"), no_wrap=True, overflow="ellipsis")
        self._print(line)
        args = call["args"] if isinstance(call["args"], dict) else {}
        if "error" in call:
            self._print(Text("  " + sanitize(str(call["error"])), style="dim"))
        elif ok and name == "edit_file":
            self._diff(str(args.get("old_string", "")), str(args.get("new_string", "")))
        elif ok and name == "write_file":
            self._print(Text(f"  {len(str(args.get('content', '')).splitlines())} lines", style="dim"))
        elif name in ("run", "run_host") or not ok:
            body = _EXIT.sub("", text) if code else text
            shown = [] if body.strip() == "(no output)" else body.strip("\n").splitlines()
            self._snippet(shown, "exit code " + code[1] if code and code[1] != "0" else "")

    def _snippet(self, lines: list[str], last: str, limit: int = 6) -> None:
        for line in lines[:limit]:
            self._print(Text("  " + line, style="dim", no_wrap=True, overflow="ellipsis"))
        if len(lines) > limit:
            self._print(Text(f"  … +{len(lines) - limit} lines", style="dim"))
        if last:
            self._print(Text("  " + last, style="red"))

    def _diff(self, old: str, new: str, limit: int = 40) -> None:
        rows = [r for r in difflib.unified_diff(sanitize(old).splitlines(), sanitize(new).splitlines(), lineterm="", n=2)
                if not r.startswith(("---", "+++", "@@"))]
        for row in rows[:limit]:
            style = {"-": "red", "+": "green"}.get(row[:1], "dim")
            self._print(Text(f"  {row[:1]} {row[1:]}", style=style, no_wrap=True, overflow="ellipsis"))
        if len(rows) > limit:
            self._print(Text(f"  … +{len(rows) - limit} lines", style="dim"))

    def _check(self, event: dict) -> None:
        unmet = event.get("unmet")
        if event.get("kind") == "ran_code":
            self._print(Text("◇ check: code was not run after it was written or changed — sent back to the model", style="dim"))
        elif unmet is None:
            self._print(Text("◇ check: the checker gave no readable verdict", style="dim"))
        elif not unmet:
            self._print(Text(f"◇ check: all {event.get('total', 0)} requirements met", style="dim"))
        else:
            self._print(Text(f"◇ check: {len(unmet)} of {event.get('total', len(unmet))} not met — sent back to the model", style="dim"))
            for item in unmet:
                self._print(Text("  · " + sanitize(str(item)), style="dim"))


def _block(lines: list[list[Segment]]) -> Segments:
    return Segments([segment for line in lines for segment in (*line, Segment.line())])
