"""The terminal program: a prompt at the bottom, output above it as ordinary scrolling text."""
import asyncio
import logging
import os
import select
import signal
import sys
import termios
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

from importlib.metadata import version

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input import create_input
from prompt_toolkit.input.typeahead import clear_typeahead, store_typeahead
from prompt_toolkit.key_binding import KeyBindings, KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.styles import DynamicStyle
from rich.console import Console
from rich.text import Text

from vigil.compact import NoSummary, RequestFailed, estimate
from vigil import persona
from vigil.config import EFFORTS, THEMES, Config
from vigil.remote import ACTIONS, RemoteError, Tunnel, models
from vigil.sandbox import home_inside, sandbox_problem
from vigil.session import Session
from vigil.ui import approval, trusting
from vigil.ui.changes import lines as change_lines
from vigil.ui.commands import HELP, NOT_YET, parse
from vigil.ui.keys import Keyboard, KeyParser, in_tmux, writer
from vigil.ui.render import Renderer, Status, banner, status_line, toolbar
from vigil.ui.sanitize import sanitize
from vigil.ui.theme import look


def _valid(text: str) -> str:
    """The input library keeps bytes that are not UTF-8 (a terminal set to Latin-1) as lone surrogates, which no
    file, log or request can hold: put a replacement character in their place."""
    try:
        return text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")


class _History(FileHistory):
    """The input line's history file. A line that cannot be saved (full disk, quota) must not break the input line:
    the problem is kept to be said once, after the prompt."""

    def __init__(self, filename: str) -> None:
        super().__init__(filename)
        self.problem: str | None = None
        self._said = False

    def store_string(self, string: str) -> None:
        try:
            super().store_string(string)
        except OSError as problem:
            if not self._said:
                self._said = True
                self.problem = (f"could not save the input history to {self.filename} ({problem.strerror or problem}); "
                                "the disk may be full. vigil goes on without it")


STOPPED_AT_QUESTION = "■ stopped: nothing that waited for your approval ran; /retry asks again"
CALM = 1.5      # seconds after a stop in which Ctrl-C at the input line does not count towards leaving: a hurried
                # engineer presses it three or four times about 150 ms apart to stop an answer


class _Stopped(Exception):
    """The engineer stopped a command with Esc or Ctrl-C."""


UNDO_QUESTION = "y = the conversation and these files, c = the conversation only, n = nothing: "
_UNDO_WORDS = {"restore": "put back", "delete": "remove  ", "skip": "left    "}


def undo_lines(steps) -> list[str]:
    """One line per file of an undo: what happens to it, and for a file that is left, why and where its earlier
    version is kept. Names come from the model and the workspace: they are shown safe."""
    lines = []
    for step in steps:
        line = f"  {_UNDO_WORDS[step.action]}  {sanitize(step.path)}"
        if step.action == "delete":
            line += " (the request made it)"
        if step.action == "skip":
            line += f": {sanitize(step.reason)}" + (f"; the earlier version is at {sanitize(str(step.copy))}" if step.copy else "")
        lines.append(line)
    return lines


class App:
    def __init__(self, cfg: Config, session_id: str | None = None, continue_last: bool = False) -> None:
        self.cfg = cfg
        self._first = (session_id, continue_last)
        self._asked = False                        # the session holds something to come back to (for the parting line)
        self.console = Console(highlight=False)
        self.look = look(cfg.theme)
        self.status = Status(model=cfg.model, effort=cfg.reasoning_effort, context_max=cfg.context_tokens)
        self.renderer = Renderer(self.console, status=self.status, animate=True, look=self.look)
        self.tunnel = Tunnel(cfg)        # one connection to the model machine for the whole program, not per session
        self.session: Session | None = None
        self._stack: AsyncExitStack | None = None
        self._pinned: list[str] = []      # skills to attach to the next request (/skill)
        self._stop: Callable[[], None] | None = None     # what Esc, Ctrl-C and SIGINT stop now, if anything
        self._prompts: list[PromptSession] = []
        self._came_back = False                     # vigil went on after a stop of its own (_suspend)
        self._calm_until = 0.0                      # until then Ctrl-C at the input line does not count (CALM)
        self._keyboard = Keyboard(lambda text: None, wanted=False, tmux=False)    # run() sets the real one

    def _say(self, text: str, role: str = "dim") -> None:
        self.console.print(Text(text, style=getattr(self.look, role)))

    def _input_line(self) -> list[tuple[str, str]]:
        """A rule with the model's name at its right end, and under it the sign the user types after."""
        width = get_app().output.get_size().columns
        title = f" {sanitize(self.cfg.model)} · {self.status.effort} "[:max(0, width - 4)]
        return [("class:border", "─" * max(0, width - len(title) - 2)), ("class:dim", title), ("class:border", "──\n"),
                ("class:sign", "› ")]

    def _status_bar(self) -> list[tuple[str, str]]:
        return toolbar(self.status, self.look, get_app().output.get_size().columns, self.cfg.workspace)

    # ---- sessions

    async def _open(self, session_id: str | None, continue_last: bool = False) -> None:
        stack = AsyncExitStack()
        session = await stack.enter_async_context(Session.open(self.cfg, session_id, continue_last, tunnel=self.tunnel))
        if self._stack is not None:
            await self._stack.aclose()
        self._stack, self.session, self._pinned = stack, session, []
        messages = await session.messages()
        self.status.context_used, self.status.tok_per_s, self.status.first_token_s = estimate(messages), None, None
        self._asked = bool(messages)
        if messages:
            requests = [m for m in messages if m.type == "human" and isinstance(m.content, str) and not m.additional_kwargs]
            last = sanitize(requests[-1].content).strip().partition("\n")[0][:80] if requests else ""
            self._say(f"continuing session {session.id}: {len(messages)} messages; last request: {last}")
        else:
            self._say(f"session {session.id}")
        for line, warn in [*session.skills.report(), *session.instructions.report()]:
            self._say(sanitize(line), "warn" if warn else "dim")

    async def _waiting(self) -> None:
        """An approval that was open when the session was closed (vigil killed at the question) is asked again."""
        waiting = await self.session.pending()
        if waiting:
            self._say("an approval was waiting when this session was closed:")
            await self._turn(await self._resume(waiting))

    # ---- one answer

    def _drop_typed_keys(self) -> None:
        """Forget keys typed so far: those the input library keeps for the next prompt (type-ahead) and those the
        terminal still holds. Keys typed before a question was on the screen must never answer it."""
        clear_typeahead(self._input)
        self._input.flush_keys()
        try:
            termios.tcflush(self._input.fileno(), termios.TCIFLUSH)
        except (termios.error, OSError, ValueError):
            pass

    def _read_typed_keys(self) -> list[KeyPress]:
        presses: list[KeyPress] = []
        for _ in range(256):                        # a bound: at most 256 reads of 1 KB
            more = self._input.read_keys()
            if not more:
                break
            presses += more
        return presses + self._input.flush_keys()

    @contextmanager
    def _starting(self, leave: Callable[[], None]):
        """While the program starts, Ctrl-C (or SIGINT) leaves, and other keys wait for the first prompt. Keys
        typed before the terminal was put in raw mode had their Enter turned into Ctrl-J, which the input line takes
        as a new line: give it back as Enter."""
        kept: list[KeyPress] = []

        def take(presses: list[KeyPress]) -> None:
            for press in presses:
                if press.key == Keys.ControlC:
                    leave()
                elif press.key == Keys.ControlZ:
                    self._suspend()
                else:
                    kept.append(KeyPress(Keys.ControlM, "\r") if press.key == Keys.ControlJ else press)

        before, self._stop = self._stop, leave
        try:
            with self._input.attach(lambda: take(self._read_typed_keys())):
                yield
            take(self._read_typed_keys())
        finally:
            self._stop = before
            store_typeahead(self._input, kept)

    async def _question_line(self, message) -> str:
        """Ask the engineer a question. Only keys typed after it is shown can answer it."""
        self._drop_typed_keys()
        return _valid(await self._question.prompt_async(message, handle_sigint=False))

    @contextmanager
    def _stop_keys(self, stop: Callable[[], None] | None = None):
        """While an answer (or a command given as `stop`) runs, Esc or Ctrl-C stops it, and so does SIGINT. Other
        keys are dropped, also those typed ahead with the request (no type-ahead: a line typed meanwhile, such as a
        'y' for a question that did not come, must not become the next request). An Esc followed by another key in
        the same read is the Alt prefix of that key (Alt-Enter), not a stop."""
        self._drop_typed_keys()
        stop = stop or self.session.cancel

        stopped = False

        def on_keys() -> None:
            nonlocal stopped
            presses = [*self._input.read_keys(), *self._input.flush_keys()]
            if any(p.key == Keys.ControlC for p in presses) or (presses and presses[-1].key == Keys.Escape):
                stopped = True
                stop()
            elif any(p.key == Keys.ControlZ for p in presses):
                self._suspend()

        before, self._stop = self._stop, stop
        try:
            with self._input.raw_mode(), self._input.attach(on_keys):
                yield
        finally:
            self._stop = before
            if stopped:
                self._calm()

    def _calm(self) -> None:
        """A stop key was pressed: more presses of it may still come (see CALM)."""
        self._calm_until = time.monotonic() + CALM

    async def _stoppable(self, work):
        """Await a command's work so that Esc, Ctrl-C or SIGINT stops it: raises _Stopped then."""
        task = asyncio.ensure_future(work)
        with self._stop_keys(task.cancel):
            try:
                return await task
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():     # vigil itself is ending (SIGTERM, SIGHUP)
                    raise
                raise _Stopped from None

    def _suspend(self) -> None:
        """Ctrl-Z, or SIGTSTP from outside (kill -TSTP). Raw mode makes Ctrl-Z a key, not a signal: do what the
        terminal would have done and stop vigil as a job of the shell, which gets its terminal in the normal mode,
        with the cursor shown and the keyboard as it was before vigil (no Shift+Enter reporting). fg lets the work
        go on (see _continued). Where no shell can bring it back (no job control), the kernel ignores the stop."""
        running = [p.app for p in self._prompts if p.app.is_running]
        for app in running:                         # the shell writes where the prompt was; fg draws it under that
            app.renderer.erase()
        self.renderer.close()                       # the live area starts again with the next thing to show
        self._keyboard.pause()
        try:
            with self._input.cooked_mode():
                handler = signal.signal(signal.SIGTSTP, signal.SIG_DFL)     # this stop is not handled again
                try:
                    os.kill(0, signal.SIGTSTP)
                finally:
                    signal.signal(signal.SIGTSTP, handler)
        finally:
            self._keyboard.resume()
            self._came_back = True                  # _continued has nothing more to draw
        for app in running:                         # drawn again where the cursor is now, below what the shell wrote
            app.renderer.request_absolute_cursor_position()
            app.invalidate()

    def _take_answers(self) -> None:
        """At the end: the terminal's answer to the keyboard question may still be on its way (vigil ended right
        after it started). Take it here, a bounded wait, or the shell would show it as typed text."""
        deadline = time.monotonic() + self._keyboard.answer_due()
        while self._keyboard.answer_due() and (left := deadline - time.monotonic()) > 0:
            try:
                if not select.select([self._input.fileno()], [], [], left)[0]:
                    return
            except (OSError, ValueError):
                return
            self._read_typed_keys()
            if self._input.closed:                  # the terminal has gone: nothing more will come
                return

    def _continued(self, prompts: list[PromptSession]) -> None:
        """SIGCONT: the shell let vigil go on (fg) and may have put the terminal back in its normal mode, where Enter
        is a new line. Put raw mode back. After a stop through _suspend (Ctrl-Z, kill -TSTP) the prompt is drawn
        again already; after one it could not see (kill -STOP), draw the open prompt again."""
        try:
            self._input.raw_mode().__enter__()      # the mode vigil started with is put back when it ends
        except termios.error:
            pass
        if self._came_back:
            self._came_back = False
            return
        for prompt in prompts:                      # erased where it is, then drawn once
            if prompt.app.is_running:
                prompt.app.renderer.erase()
                prompt.app.renderer.request_absolute_cursor_position()
                prompt.app.invalidate()

    def _interrupt(self) -> None:
        """SIGINT, from Ctrl-C in the terminal's normal mode or from outside."""
        if self._stop is not None:
            self._stop()

    async def _turn(self, stream) -> None:
        while stream is not None:
            requests, reason = [], None
            try:
                with self._stop_keys():
                    async for event in stream:
                        self.renderer.feed(event)
                        if event["type"] == "approval_request":
                            requests.append(event)
                        elif event["type"] == "done":
                            reason = event["reason"]
            except Exception:
                self.renderer.feed({"type": "done", "reason": "error"})   # what came so far is shown, then the failure
                raise
            finally:
                self.renderer.close()
            stream = await self._resume(requests) if reason == "approval" and requests else None

    async def _resume(self, requests: list[dict]):
        """Ask the approvals; the stream that goes on with the run, or None when the engineer stopped at a question."""
        decisions = await self._ask(requests)
        if decisions is None:
            self.session.stopped_at_question(requests)
            self._say(STOPPED_AT_QUESTION, "warn")
            return None
        self.renderer.approved([r for r in requests if decisions[r["id"]]["type"] == "approve"])
        return self.session.resume(decisions)

    async def _ask(self, requests: list[dict]) -> dict[str, dict] | None:
        """The decisions, or None when Esc, Ctrl-C or Ctrl-D at a question stopped the run: then nothing of this
        step is approved, the graph is not resumed and the model is not asked again."""
        decisions: dict[str, dict] = {}
        for request in requests:
            approval.show(self.console, request, self.cfg.workspace, self.look, self.cfg.search_services())
            decided = None
            while decided is None:
                try:
                    decided = approval.decide(await self._question_line(approval.question(request)), request)
                except (KeyboardInterrupt, EOFError):
                    self._calm()
                    return None
            decision, allow = decided
            if allow is not None:
                self.session.allow_command(allow)
            decisions[request["id"]] = decision
        return decisions

    # ---- commands

    async def _command(self, name: str, arg: str) -> bool:
        """Returns True when the program should end."""
        if name in ("quit", "exit"):
            return True
        if name == "help":
            self.console.print(Text(HELP))
        elif name in NOT_YET:
            self._say(NOT_YET[name])
        elif name == "effort":
            if arg not in EFFORTS:
                self._say(f"usage: /effort {'|'.join(EFFORTS)} (now: {self.cfg.reasoning_effort})")
            else:
                self.session.reconfigure(reasoning_effort=arg)
                self.cfg = self.session.cfg
                self.status.effort = arg
                self._say(f"thinking level: {arg}")
        elif name == "theme":
            if arg not in THEMES:
                self._say(f"usage: /theme {'|'.join(THEMES)} (now: {self.look.name})")
            else:
                self.look = look(arg)
                self.renderer.set_look(self.look)
                self._say(f'theme: {arg}; to keep it, put theme = "{arg}" in the settings file')
        elif name == "thinking":
            if arg not in ("on", "off"):
                self._say("usage: /thinking on|off")
            else:
                self.renderer.show_thinking = arg == "on"
                self._say(f"thinking text is {'shown' if arg == 'on' else 'hidden'}")
        elif name == "untrust" or (name == "trust" and arg == "off"):
            self._say(trusting.forget(self.cfg))
        elif name == "trust":
            await self._trust() if not arg else self._say("usage: /trust, or /trust off")
        elif name == "skills":
            lines = self.session.skills.listing()
            for line, warn in lines:
                self._say(sanitize(line), "warn" if warn else "dim")
            if not lines:
                self._say("no skills: put a folder with a SKILL.md into ~/.config/vigil/skills/ (`vigil skills` says where)")
        elif name == "skill":
            if not arg:
                self._say(f"usage: /skill <name>; attached to the next request: {', '.join(self._pinned) or 'none'}")
            elif self.session.unknown_skills([arg.lower()]):
                names = ", ".join(f.name for f in self.session.frame.skills) or "none"
                self._say(f"no skill named {sanitize(arg)} in this session (skills: {names})", "warn")
            else:
                self._pinned = list(dict.fromkeys([*self._pinned, arg.lower()]))
                self._say(f"{', '.join(self._pinned)}: attached to your next request")
        elif name == "diff":
            found = await self.session.changes()
            if found is None:
                self._say("there is no request to look at (one already replaced by a summary cannot be shown)")
            else:
                styles = {"head": self.look.strong, "add": self.look.add, "rem": self.look.rem, "warn": self.look.warn}
                for text, kind in change_lines(found, only=arg or None):
                    self.console.print(Text(text, style=styles.get(kind, self.look.dim)), markup=False, highlight=False, soft_wrap=True)
        elif name == "undo":
            await self._undo(arg)
            self.status.context_used = estimate(await self.session.messages())
        elif name == "model":
            if arg not in ACTIONS:
                self._say(f"usage: /model {'|'.join(ACTIONS)}")
            else:
                where = "here" if self.cfg.remote == "none" else f"on {self.cfg.remote}"
                self._say(f"{arg}: asking the model servers {where}… (Esc stops)")
                try:
                    code, text = await self._stoppable(models(self.cfg, arg))
                except _Stopped:
                    self._say(f"/model {arg} stopped: its command was ended"
                              + ("" if self.cfg.remote == "none" else f" here; on {self.cfg.remote} it may still run"), "warn")
                except RemoteError as problem:
                    self._say(sanitize(str(problem)), "warn")
                else:
                    self.console.print(Text(sanitize(text)))
                    if code:
                        self._say(f"the command ended with exit code {code}", "warn")
        elif name == "compact" and arg not in ("", "drop"):
            self._say("usage: /compact, or /compact drop (the older part goes without a summary)")
        elif name == "compact":
            if not arg:
                self._say("summarising the older part of the conversation… (Esc stops)")
            try:
                done = await self._stoppable(self.session.compact(summary=not arg))
            except _Stopped:
                self._say("not compacted: stopped", "warn")
            except (NoSummary, RequestFailed) as problem:
                self._say(f"not compacted: {sanitize(str(problem))}. /compact drop replaces the older part by the path of "
                          "its saved text, with no summary", "warn")
            except RuntimeError as problem:
                self._say(f"not compacted: {sanitize(str(problem))}", "warn")
            else:
                self.renderer.feed(done) if done else self._say("there is nothing to compact yet")
        elif name == "retry":
            await self._turn(self.session.retry())
        elif name == "context":
            self._say(f"{status_line(self.status)} │ {len(await self.session.messages())} messages")
        elif name == "new":
            await self._open(None)
        elif name == "resume":
            known = Session.listing(self.cfg)
            if not arg:
                for item in known[:20]:
                    self._say(f"{item['id']}  {item['started'][:16]}  {sanitize(item['first_request'])[:70]}")
                if not known:
                    self._say("no earlier sessions in this workspace")
            elif arg not in {item["id"] for item in known}:
                self._say(f"no session {sanitize(arg)!r} in this workspace; /resume lists them")
            elif arg == self.session.id:
                self._say(f"session {arg} is the one open now")
            else:
                try:
                    await self._open(arg)
                except ValueError as problem:                # open in another vigil
                    self._say(str(problem), "warn")
                else:
                    await self._waiting()
        else:
            self._say(f"unknown command /{name}; /help lists the commands")
        return False

    async def _trust(self) -> None:
        files = trusting.workspace_files(self.cfg)
        if not files:
            self._say("this workspace has no AGENTS.md or .vigil/instructions.md, and no skills in .vigil/skills/")
            return
        trusting.show(self.console, files, self.cfg, self.look)
        pending = [f for f in files if not f.problem and not f.trusted]
        if not pending:
            self._say("nothing to trust here: see above" if any(f.problem for f in files)
                      else "already trusted; a change to a file needs /trust again")
            return
        try:
            answer = await self._question_line(trusting.QUESTION)
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            self._say(trusting.record(self.cfg, pending))
        else:
            self._say("not trusted")

    async def _undo(self, arg: str) -> None:
        """/undo: the last request and its answer leave the conversation. When that request's file tools changed
        files, the engineer sees what would be put back and decides; `/undo chat` never touches files."""
        nothing = "there is nothing to undo (a request already replaced by a summary cannot be undone)"
        if arg not in ("", "chat"):
            self._say("usage: /undo [chat]")
            return
        plan = [] if arg == "chat" else await self.session.undo_plan()
        if not plan:
            done = plan is not None and await self.session.undo()
            self._say(("removed the last request and its answer; " +
                       ("the files stay as they are" if arg == "chat" else "it changed no files with the file tools"))
                      if done else nothing)
            return
        self._say("undo the last request: it and its answer leave the conversation, and its files:")
        for line in undo_lines(plan):
            self._say(line)
        self._say("Changes made by commands are not undone.")
        try:
            answer = (await self._question_line(UNDO_QUESTION)).strip().lower()
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if answer in ("y", "yes"):
            done = await self.session.undo_files() or []
            back, gone = (sum(step.action == kind for step in done) for kind in ("restore", "delete"))
            for line in undo_lines([step for step in done if step.action == "skip"]):
                self._say(line, "warn")
            self._say(f"removed the last request and its answer; {back} file{'' if back == 1 else 's'} put back, {gone} removed")
        elif answer in ("c", "chat"):
            await self.session.undo()
            self._say("removed the last request and its answer; the files stay as they are")
        else:
            self._say("nothing was undone")

    # ---- the program

    def _problem(self) -> None:
        """Something of ours failed: say so, keep the details, keep running."""
        log = Path(self.cfg.state_dir) / "vigil.log"
        try:
            fd = os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a") as f:
                traceback.print_exc(file=f)
        except OSError:
            pass
        kind, value = sys.exc_info()[:2]
        self.console.print(Text(f"✘ internal error: {kind.__name__}: {sanitize(str(value))[:300]} (details in {log})", style=self.look.err))

    async def run(self) -> int:
        state = Path(self.cfg.state_dir)
        state.mkdir(parents=True, exist_ok=True)
        os.chmod(state, 0o700)
        route_logs(state / "vigil.log")
        history = state / "history"
        os.close(os.open(history, os.O_CREAT | os.O_WRONLY, 0o600))

        keys = KeyBindings()

        @keys.add("enter")
        def _(event) -> None:
            event.current_buffer.validate_and_handle()

        @keys.add("escape", "enter")
        @keys.add("c-j")
        def _(event) -> None:
            event.current_buffer.insert_text("\n")

        @keys.add("c-c")
        def _(event) -> None:
            """Ctrl-C empties the input line; on an empty line it is the first half of leaving."""
            if event.current_buffer.text:
                event.current_buffer.reset()
            else:
                event.app.exit(exception=KeyboardInterrupt())

        @keys.add("c-z")
        def _(event) -> None:
            self._suspend()

        self._input = create_input()
        self._keyboard = Keyboard(writer(sys.stdout.fileno()), self.cfg.shift_enter, in_tmux())
        self._input.vt100_parser = KeyParser(self._input.vt100_parser, self._keyboard.told)
        style = DynamicStyle(lambda: self.look.prompt)
        history = _History(str(history))
        prompt = PromptSession(self._input_line, history=history, multiline=True, key_bindings=keys,
                               input=self._input, prompt_continuation="  ", bottom_toolbar=self._status_bar, style=style,
                               erase_when_done=True)
        stops = KeyBindings()

        @stops.add("escape")
        def _(event) -> None:
            """Esc at a question stops, like Ctrl-C."""
            event.app.exit(exception=KeyboardInterrupt())

        @stops.add("c-z")
        def _(event) -> None:
            self._suspend()

        self._question = PromptSession(input=self._input, style=style, key_bindings=stops)
        self._prompts = [prompt, self._question]

        loop, me = asyncio.get_running_loop(), asyncio.current_task()
        loop.add_signal_handler(signal.SIGINT, self._interrupt)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(sig, me.cancel)

        colour = bool(self.console.color_system) and not self.console.no_color and not self.console.is_dumb_terminal
        in_character = self.cfg.persona != "off"
        # "continued" only when there is a session to go on with: -c in a workspace without one starts a new session
        continued = bool(self._first[0] or self._first[1] and Session.latest(self.cfg))
        said = persona.greeting(datetime.now().hour, continued) if in_character else None
        self.console.print(banner(self.look, self.status, self.cfg.workspace, version("vigil"), width=self.console.width,
                                  colour=colour, greeting=said))
        ws = Path(self.cfg.workspace)
        if not any((folder / ".git").exists() for folder in (ws, *ws.parents)):
            self._say("this workspace is not under git: /undo puts back what the model's file tools changed, "
                      "but nothing brings back what its commands change", "warn")
        if self.cfg.auto:
            self._say("auto mode: host commands and web queries run without a question, except what your rules or the "
                      "built-in list ask about (`vigil rules` shows them)", "warn")
        if home_inside(ws):
            self._say("the workspace holds your home folder: the model can change files anywhere in it except your "
                      "dot-files; start vigil in a project folder instead", "warn")
        if problem := await sandbox_problem():
            self._say(problem, "err")
        # Raw mode for the whole session, not only while a prompt is open: Enter typed while vigil is busy stays
        # Enter, Ctrl-C is a key that a reader or the next prompt handles, and typed keys are not echoed into the
        # output.
        # SIGCONT puts raw mode back only while the session runs: after it, the terminal stays in its normal mode
        # even when the program is stopped and continued while it ends. The keyboard reports Shift+Enter (where the
        # terminal can) for the same span, and on every way out of it the keyboard is put back as it was.
        with self._input.raw_mode():
            loop.add_signal_handler(signal.SIGCONT, self._continued, [prompt, self._question])
            loop.add_signal_handler(signal.SIGTSTP, self._suspend)
            self._keyboard.start()
            try:
                code = await self._session(prompt, history, me)
            finally:
                self._keyboard.pause()
                self._take_answers()
                loop.remove_signal_handler(signal.SIGTSTP)
                loop.remove_signal_handler(signal.SIGCONT)
        if in_character:                           # the terminal is in its normal mode again: the last line of the program
            self.console.print(Text(persona.parting(self._asked), style=self.look.dim))
        return code

    async def _session(self, prompt: PromptSession, history: _History, me: asyncio.Task) -> int:
        try:
            with self._starting(me.cancel):
                if self.tunnel.wanted:
                    self._say(f"connecting to {self.cfg.remote}…")
                await self.tunnel.start()
                await self._open(*self._first)
            try:
                await self._waiting()
            except Exception:  # noqa: BLE001 - a turn like any other: its failure must not end the session
                self._problem()
            interrupted = 0.0
            while True:
                if self.session.log_problem:                  # said once, where the engineer sees it: above the input line
                    self._say(sanitize(self.session.log_problem), "warn")
                    self.session.log_problem = None
                try:
                    line = _valid(await prompt.prompt_async(handle_sigint=False)).strip()
                except KeyboardInterrupt:
                    if time.monotonic() < self._calm_until:  # one more press of a hurried stop: not a wish to leave
                        continue
                    if time.monotonic() - interrupted < 3:
                        return 0
                    interrupted = time.monotonic()
                    self._say("press Ctrl-C again to leave")
                    continue
                except EOFError:
                    return 0
                interrupted = 0.0
                if history.problem:
                    self._say(sanitize(history.problem), "warn")
                    history.problem = None
                if not line:
                    continue
                self.console.print()
                self.console.print(Text.assemble(("› ", self.look.mark), (sanitize(line).replace("\n", "\n  "), self.look.strong)))
                try:
                    command = parse(line)
                    if command is None:
                        pinned, self._pinned = self._pinned, []
                        self._asked = True
                        await self._turn(self.session.send(line, skills=pinned))
                    elif await self._command(*command):
                        return 0
                except Exception:      # noqa: BLE001 - one failed turn must not end the working session
                    self._problem()
        except asyncio.CancelledError:
            return 0
        finally:
            self.renderer.close()
            with self._stop_keys(self._hurry):          # Ctrl-C (or Esc) while vigil ends: it ends now
                if self._stack is not None:
                    await self._stack.aclose()
                await self.tunnel.stop()

    def _hurry(self) -> None:
        if self.session is not None:
            self.session.hurry()


def route_logs(path: Path) -> None:
    """Send what libraries log to a private file: stray log lines would break the display, and they can carry
    unsanitised text from commands."""
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600))
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logging.captureWarnings(True)


def main(cfg: Config, session_id: str | None = None, continue_last: bool = False) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("vigil: the terminal interface needs a terminal; for scripts use `vigil run --task FILE`", file=sys.stderr)
        return 2
    try:
        return asyncio.run(App(cfg, session_id, continue_last).run())
    except asyncio.CancelledError:     # SIGTERM or SIGHUP again while vigil was ending: it ends now, without a word
        return 0
    except ValueError as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    except RemoteError as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    except Exception as problem:       # noqa: BLE001 - a failure to start is one plain line, never a traceback
        print(f"vigil: cannot start: {type(problem).__name__}: {problem}", file=sys.stderr)
        return 1
