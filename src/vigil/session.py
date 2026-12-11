"""A session: one conversation thread with its checkpoints (resume, undo) and its audit log.

State lives under `cfg.state_dir` (0700): `checkpoints.sqlite` for every session, `sessions/<id>.jsonl` and
`artifacts/<id>/` (what was set aside for the model) per session.
"""
import asyncio
import fcntl
import json
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END
from langgraph.types import Command

from vigil.agent import build_agent
from vigil.budget import CONTINUE, LIMIT
from vigil.frame import Frame, make_frame, probed_frame
from vigil.checks import NOTE
from vigil.compact import REQUEST, SUMMARY, compact, is_request, replace_without_summary
from vigil.config import Config
from vigil.reattach import is_reattached
from vigil.events import approval_event, stream_events
from vigil.instructions import Found, add_to_frame, find
from vigil import skills as skillset
from vigil.skillhints import hint_note, hints
from vigil.skilltool import PINNED, PINS, loaded, pin_note
from vigil.model import make_model
from vigil.remote import RemoteError, Tunnel
from vigil.files import detached
from vigil.undo import Journal, Step, prune

KEEP_CHECKPOINTS = 10
UNFINISHED = ("Tool call {name} with id {id} did not complete - no result was recorded. "      # as the framework says it
              "It may have been cancelled or interrupted.")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
FREE_PAGES = 5000           # free pages in the checkpoint database above which the close gives the space back
GIVE_BACK = "VACUUM"
GIVE_BACK_SECONDS = 5.0     # at most this long, like the end of the tunnel


async def _give_back(conn, hurry: asyncio.Event) -> None:
    """VACUUM: give the freed space of the checkpoint database back to the file system. On a large file it can take
    long, so it is cut short after GIVE_BACK_SECONDS, when the engineer hurries the end (Ctrl-C) or when a signal
    ends vigil. VACUUM is one transaction: cut short, SQLite rolls it back and the database stays as it was; the
    space is given back at a later close."""
    work = asyncio.ensure_future(conn.execute(GIVE_BACK))
    hurried = asyncio.ensure_future(hurry.wait())
    try:
        await asyncio.wait([work, hurried], timeout=GIVE_BACK_SECONDS, return_when=asyncio.FIRST_COMPLETED)
    finally:
        hurried.cancel()
        if not work.done():
            await conn.interrupt()              # the statement in the database's own thread stops at its next step
            await asyncio.wait([work], timeout=GIVE_BACK_SECONDS)
        if work.done() and not work.cancelled():
            work.exception()                    # an interrupted statement fails; that is the point, not a problem


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _private_file(path: Path) -> None:
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    os.chmod(path, 0o600)


def _last_request(messages: list) -> tuple[int, str | None, bool] | None:
    """Where the last request and its answer start, the request's text, and whether a compaction replaced the request.
    A replaced request lives on in the summary: what follows the summary (and the text attached again after it) is
    its answer, and its text is the copy the summary keeps (None when the summary keeps none)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if is_request(m):
            return i, m.content if isinstance(m.content, str) else str(m.content), False
        if isinstance(m, HumanMessage) and m.additional_kwargs.get(SUMMARY):
            start = i + 1
            while start < len(messages) and is_reattached(messages[start]):
                start += 1
            return start, m.additional_kwargs.get(REQUEST), True
    return None


async def _ready(saver, db: Path) -> None:
    """Open the checkpoint database now, so that a damaged one is named instead of failing later without a path."""
    try:
        await saver.setup()
    except sqlite3.OperationalError as problem:          # locked, not readable: nothing wrong with the file itself
        raise ValueError(f"cannot use {db}: {problem}") from None
    except sqlite3.DatabaseError as problem:
        raise ValueError(f"cannot read {db}: {problem}. It holds every session's history; move it away (for example "
                         f"to {db.name}.damaged) and vigil starts with an empty one.") from None


def graph_steps(agent, run_limit: int) -> int:
    """The graph's own step limit for one request. Every middleware hook is a node of the graph, so one model call
    costs up to one step per node; the limit follows the graph instead of a fixed number per call, which a new hook
    would outgrow (the run then ended with a graph error some calls before its budget). The call budget ends a run,
    this limit must never be the one that does."""
    return (run_limit + 2) * len(agent.nodes) + 50


class Session:
    def __init__(self, cfg: Config, session_id: str, saver, log_path: Path, model=None, frame: Frame | None = None) -> None:
        self.cfg, self.id, self._saver, self._log_path, self._model = cfg, session_id, saver, log_path, model
        self.allow: set[tuple[str, str]] = set()          # (command, workspace) pairs allowed for this session
        self.frame = frame or make_frame(cfg)             # fixed for the life of the session
        self.instructions = Found()                       # the instruction files read at the start (in self.frame)
        self.skills = skillset.Found()                    # the skills found at the start (their catalogue is in self.frame)
        # what each file was before a request changed it (for /undo): beside the session's other state, outside the
        # folder the model reads as /.vigil/
        self.journal = Journal(Path(cfg.state_dir) / "undo" / (re.sub(r"[^A-Za-z0-9_-]", "_", session_id) or "_"), cfg.workspace)
        self.agent = build_agent(cfg, saver, model=model, session_allow=self.allow, frame=self.frame, session_id=session_id,
                                 journal=self.journal)
        self._config = {"configurable": {"thread_id": session_id}, "recursion_limit": graph_steps(self.agent, cfg.run_limit)}
        self._task: asyncio.Task | None = None
        self._buffer: tuple[str, list[str]] | None = None  # consecutive deltas, written to the log as one record
        self.log_problem: str | None = None                # set when the log could not be written; shown once, then cleared
        self._hurry = asyncio.Event()                      # set: the program ends now, the close does no more than it must

    @staticmethod
    def latest(cfg: Config) -> str | None:
        """The most recent session of this workspace that holds a request: a session that was only opened (vigil
        started and left) does not hide the last conversation. Without any, the most recent session."""
        logs = sorted((Path(cfg.state_dir) / "sessions").glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        empty = None
        for path in logs:
            try:
                with path.open(encoding="utf-8", errors="replace") as f:
                    if json.loads(f.readline()).get("workspace") != str(cfg.workspace):
                        continue
                    if any('"type": "user"' in line for line in f):
                        return path.stem
            except (OSError, ValueError, AttributeError):
                continue
            empty = empty or path.stem
        return empty

    @classmethod
    @asynccontextmanager
    async def open(cls, cfg: Config, session_id: str | None = None, continue_last: bool = False, *, model=None,
                   tunnel: Tunnel | None = None, interactive: bool = True):
        """`tunnel`: the connection to the remote model machine when the caller keeps one for several sessions;
        without it the session opens its own when the settings name a remote machine, and closes it at the end."""
        if session_id is not None and not _ID.fullmatch(session_id):
            raise ValueError(f"not a session id: {session_id!r}")
        own = tunnel is None
        tunnel = tunnel or Tunnel(cfg)
        await tunnel.start()
        lock = None
        try:                                    # whatever fails while opening, the lock and our tunnel are let go
            state = Path(cfg.state_dir)
            _private_dir(state)
            _private_dir(state / "sessions")
            if session_id is None and continue_last:
                session_id = cls.latest(cfg)
            if session_id is None:
                session_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
            log_path = state / "sessions" / f"{session_id}.jsonl"
            known = log_path.exists()
            _private_file(log_path)
            lock = os.open(log_path, os.O_RDONLY)         # one program per session: two would interleave their turns
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ValueError(f"session {session_id} is already open in another vigil") from None
            db = state / "checkpoints.sqlite"
            _private_file(db)
            async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
                await _ready(saver, db)
                found, skills = find(cfg), skillset.find(cfg)
                # order of the prompt's sections: rules, environment, skills, then the engineer's instructions
                frame = add_to_frame(skillset.add_to_frame(await probed_frame(cfg, interactive=interactive), skills), found)
                session = cls(cfg, session_id, saver, log_path, model, frame)
                session._tunnel, session.instructions, session.skills = tunnel, found, skills
                # copies kept for /undo by sessions long left alone go, off the event loop; the open session keeps its own
                tidy = asyncio.get_running_loop().run_in_executor(
                    None, prune, state / "undo", session.journal.name, cfg.undo_keep_days)
                tidy.add_done_callback(lambda done: done.cancelled() or done.exception())
                session._write({"type": "reopened" if known else "session", "id": session_id, "workspace": str(cfg.workspace),
                                "model": cfg.model, "instructions": [{"path": str(f.path), "sha256": f.digest, "cut": f.cut}
                                                                     for f in found.files if f.loaded],
                                "skills": [{"name": f.name, "source": f.source, "sha256": f.digest} for f in skills.skills]})
                try:
                    yield session
                finally:
                    session.cancel()
                    try:                                # give freed space back to the file system now and then
                        free = await (await saver.conn.execute("PRAGMA freelist_count")).fetchone()
                        if free and free[0] > FREE_PAGES:
                            await _give_back(saver.conn, session._hurry)
                    except Exception:                   # noqa: BLE001 - e.g. another instance holds the database
                        pass
                    for extra in state.glob("checkpoints.sqlite*"):
                        os.chmod(extra, 0o600)
        finally:
            if lock is not None:
                os.close(lock)
            if own:
                await tunnel.stop()

    @staticmethod
    def listing(cfg: Config) -> list[dict]:
        """Sessions of this workspace, newest first: {id, started, first_request}."""
        found = []
        logs = sorted((Path(cfg.state_dir) / "sessions").glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in logs:
            try:
                with path.open(encoding="utf-8") as f:
                    head = json.loads(f.readline())
                    if not isinstance(head, dict) or head.get("workspace") != str(cfg.workspace):
                        continue
                    first = ""
                    for line in f:
                        record = json.loads(line)
                        if isinstance(record, dict) and record.get("type") == "user":
                            first = str(record.get("text", "")).strip().partition("\n")[0]
                            break
            except (OSError, ValueError):
                continue
            found.append({"id": path.stem, "started": head.get("ts", ""), "first_request": first})
        return found

    def reconfigure(self, **changes) -> None:
        """Change settings (e.g. reasoning_effort) for the rest of the session; the conversation is kept."""
        current = {f.name: getattr(self.cfg, f.name) for f in fields(Config)}
        self.cfg = Config.load(None, **{**current, **changes})
        self.agent = build_agent(self.cfg, self._saver, model=self._model, session_allow=self.allow, frame=self.frame,
                                 session_id=self.id, journal=self.journal)
        self._config = {"configurable": {"thread_id": self.id}, "recursion_limit": graph_steps(self.agent, self.cfg.run_limit)}
        self._write({"type": "settings", **changes})

    # ---- log

    def _write(self, record: dict) -> None:
        """One record of the session log. The log is the engineer's record; the conversation itself is in the
        checkpoints, so a log that cannot be written (a full disk) never costs a run or its answer: the problem is
        kept in `log_problem` for the caller to show once."""
        line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}, ensure_ascii=False, default=str) + "\n"
        try:
            with self._log_path.open("a", encoding="utf-8", errors="replace") as f:
                f.write(line)
        except OSError as problem:
            self.log_problem = (f"could not write the session log {self._log_path} ({problem.strerror or problem}); the "
                                "disk may be full. The conversation goes on, but this part will be missing from the log")

    def _flush(self) -> None:
        if self._buffer:
            kind, pieces = self._buffer
            self._buffer = None
            self._write({"type": kind, "text": "".join(pieces)})

    def _record(self, event: dict) -> None:
        if event["type"] in ("thinking_delta", "text_delta"):
            kind = event["type"].removesuffix("_delta")
            if self._buffer and self._buffer[0] != kind:
                self._flush()
            self._buffer = self._buffer or (kind, [])
            self._buffer[1].append(event["text"])
        else:
            self._flush()
            self._write(event)

    # ---- runs

    async def _run(self, input: Any, earlier: tuple[str, ...] = ()) -> AsyncIterator[dict]:
        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:
            try:
                try:
                    await self._tunnel.ensure()
                except RemoteError as problem:
                    for event in ({"type": "error", "text": str(problem)}, {"type": "done", "reason": "error"}):
                        queue.put_nowait(event)
                    return
                async for event in stream_events(self.agent, input, self._config, base_url=self.cfg.base_url,
                                                 timeout=self.cfg.request_timeout, context_tokens=self.cfg.context_tokens,
                                                 earlier=earlier):
                    queue.put_nowait(event)
            except asyncio.CancelledError:
                queue.put_nowait({"type": "done", "reason": "cancelled"})
            finally:
                queue.put_nowait(None)

        task = self._task = asyncio.create_task(pump())
        try:
            while (event := await queue.get()) is not None:
                self._record(event)
                yield event
            await self._prune()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait([task])
            self._task = None
            self._flush()

    async def _prune(self) -> None:
        """Keep only the newest checkpoints of this session. Each step stores the whole conversation again, so
        without this the database grows about a hundred times faster than the conversation."""
        newest = "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY checkpoint_id DESC LIMIT ?"
        try:
            async with self._saver.lock:
                for table in ("writes", "checkpoints"):
                    await self._saver.conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id NOT IN ({newest})",
                        (self.id, self.id, KEEP_CHECKPOINTS))
                await self._saver.conn.commit()
        except Exception as problem:       # noqa: BLE001 - housekeeping must never break a session
            self._write({"type": "warning", "text": f"could not remove old checkpoints: {problem}"})

    def hurry(self) -> None:
        """The engineer wants the program to end now (Ctrl-C while it ends): the close skips what can wait."""
        self._hurry.set()

    def cancel(self) -> None:
        """Stop the running answer, if any. The stream then ends with done/cancelled."""
        if self._task and not self._task.done():
            self._task.cancel()

    def unknown_skills(self, names) -> list[str]:
        """The names that are not in this session's catalogue."""
        known = {f.name for f in self.frame.skills}
        return [n for n in names if n not in known]

    async def send(self, text: str, skills=(), *, _replaces: str | None = None) -> AsyncIterator[dict]:
        """`skills`: names of catalogue skills the engineer pinned to this request; their bodies follow it as a note.
        `_replaces`: the id of the request this one asks again (/retry), whose file record it takes over."""
        pinned = list(dict.fromkeys(n.strip().lower() for n in skills))
        unknown = self.unknown_skills(pinned)
        if unknown:
            raise ValueError(f"no skill named {', '.join(unknown)} in this session")
        request = HumanMessage(text, id=str(uuid.uuid4()))      # the id names the request's file record for /undo
        messages: list = [request]
        await self._settle()
        history = await self.messages() if pinned or self.cfg.skill_hints == "on" else []
        if pinned:
            by_name = {f.name: f for f in self.frame.skills}
            messages.append(pin_note([by_name[n] for n in pinned], history))
        hinted = (hints(text, self.frame.skills, exclude={*pinned, *loaded(history)})
                  if self.cfg.skill_hints == "on" else [])
        if hinted:
            messages.append(hint_note(hinted))
        self._write({"type": "user", "text": text})
        await detached(self.journal.begin, request.id, replaces=_replaces)
        if pinned or hinted:
            event = {"type": "skills", "pinned": pinned, "hinted": hinted}
            self._record(event)
            yield event
        async for event in self._run({"messages": messages}):
            yield event

    async def _settle(self) -> None:
        """A run that was stopped (cancel, crash) in the middle of a step keeps the results of the calls that had
        finished only as pending writes, and a new request would drop them: the model would then be told that a file
        it wrote was never written. Store those results now, and give each call that did not finish a result that
        says so, in the order of the calls (the chat template pairs calls and results by position)."""
        try:
            if (await self.agent.aget_state(self._config)).next:
                await self.agent.aupdate_state(self._config, None, as_node=END)
                await self._answer_every_call(await self.messages())
        except Exception as problem:       # noqa: BLE001 - without this the framework still answers every call
            self._write({"type": "warning", "text": f"could not store the results of the stopped step: {problem}"})

    async def _answer_every_call(self, messages: list) -> None:
        last = max((i for i, m in enumerate(messages) if isinstance(m, AIMessage)), default=None)
        after = messages[last + 1:] if last is not None else []
        if last is None or not all(isinstance(m, ToolMessage) for m in after):
            return
        stored = {m.tool_call_id: m for m in after}
        calls = [c for c in (*messages[last].tool_calls, *messages[last].invalid_tool_calls) if c["id"] is not None]
        if not set(stored) <= {c["id"] for c in calls}:
            return
        ordered = [stored[c["id"]] if c["id"] in stored else
                   ToolMessage(UNFINISHED.format(name=c["name"] or "unknown", id=c["id"]), name=c["name"] or "unknown",
                               tool_call_id=c["id"], status="error") for c in calls]
        if [m.id for m in ordered] != [m.id for m in after]:
            await self.agent.aupdate_state(self._config, {"messages": [
                *(RemoveMessage(id=m.id) for m in after), *(m.model_copy(update={"id": None}) for m in ordered)]})

    async def resume(self, decisions: dict[str, dict]) -> AsyncIterator[dict]:
        """Answer pending approvals: {request id: {"type": "approve"} | {"type": "reject", "message": "..."}}."""
        self._write({"type": "approval", "decisions": decisions})
        async for event in self._run(Command(resume=decisions)):
            yield event

    def stopped_at_question(self, requests: list[dict]) -> None:
        """The engineer stopped at an approval question (Esc, Ctrl-C, Ctrl-D): nothing of that step ran. The log
        says so, as it does for every other stop."""
        self._write({"type": "done", "reason": "cancelled", "at": "approval", "ids": [r["id"] for r in requests]})

    async def retry(self) -> AsyncIterator[dict]:
        """Continue a run that stopped (error, cancel, step limit), or ask the last request again if it had finished."""
        state = await self.agent.aget_state(self._config)
        messages = state.values.get("messages", [])
        found = _last_request(messages)
        if state.interrupts:                       # e.g. an approved command was cancelled: ask for it again
            stream = self._waiting([approval_event(i) for i in state.interrupts])
        elif state.next:                           # its request may have been compacted away: it continues all the same
            self._write({"type": "retry", "mode": "continue"})
            # the model's replies so far belong to this run: one that a stopped check was looking at is still its answer
            start = found[0] if found else 0
            stream = self._run(None, tuple(m.id for m in messages[start:] if isinstance(m, AIMessage) and m.response_metadata))
        elif messages and isinstance(messages[-1], AIMessage) and messages[-1].additional_kwargs.get(LIMIT):
            self._write({"type": "retry", "mode": "continue"})       # the steps stay; a fresh budget goes on from them
            stream = self._run({"messages": [HumanMessage(CONTINUE, additional_kwargs={NOTE: "continue"})]})
        elif found is None or found[1] is None:
            stream = self._failed("there is nothing to retry" if found is None else
                                  "the last request was replaced by a summary and cannot be asked again; type it again")
        else:
            start, text, _ = found
            pinned = [n for m in messages[start:] if isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == PINNED
                      for n in m.additional_kwargs.get(PINS) or []]
            gone = self.unknown_skills(dict.fromkeys(pinned))
            if gone:                               # checked before anything is removed: the request and answer stay
                stream = self._failed(f"the last request had the skill {', '.join(gone)} attached, which this session "
                                      "does not have (/skills lists its skills); type the request again")
            else:
                await self._remove(messages, start)
                stream = self.send(text, skills=pinned, _replaces=messages[start].id)
        async for event in stream:
            yield event

    async def _waiting(self, requests: list[dict]) -> AsyncIterator[dict]:
        for event in (*requests, {"type": "done", "reason": "approval"}):
            self._record(event)
            yield event

    async def _failed(self, text: str) -> AsyncIterator[dict]:
        for event in ({"type": "error", "text": text}, {"type": "done", "reason": "error"}):
            self._record(event)
            yield event

    # ---- state

    async def messages(self) -> list:
        return list((await self.agent.aget_state(self._config)).values.get("messages", []))

    async def pending(self) -> list[dict]:
        """Approvals that are waiting for an answer (also after a restart)."""
        return [approval_event(i) for i in (await self.agent.aget_state(self._config)).interrupts]

    def allow_command(self, command: str) -> None:
        self.allow.add((command, str(self.cfg.workspace)))

    async def compact(self, summary: bool = True) -> dict | None:
        """Replace the older part of the conversation by a summary now. None: there is nothing to replace.
        `summary=False`: by the path of its saved text alone, with no model call (the way on when the model writes
        no summary and the conversation no longer fits)."""
        if await self.pending():
            raise RuntimeError("an approval is waiting; /retry asks it again (or send a new request, which drops it)")
        try:
            await self._tunnel.ensure()                 # as before a request: a dropped connection is opened again
        except RemoteError as problem:
            raise RuntimeError(str(problem)) from problem
        if summary:
            done = await compact(await self.messages(), self._model or make_model(self.cfg), self.cfg, self.id,
                                 self.frame.reattach)
        else:
            done = replace_without_summary(await self.messages(), self.cfg, self.id, self.frame.reattach)
        if done is None:
            return None
        update, info = done
        await self.agent.aupdate_state(self._config, {"messages": update})
        self._write(info)
        return info

    async def _undoable(self) -> tuple[list, int] | None:
        """The conversation and where its last request starts; None when there is no request, or a compaction
        replaced it and the summary must stay (it holds the earlier work too)."""
        messages = await self.messages()
        found = _last_request(messages)
        return None if found is None or found[2] else (messages, found[0])

    async def undo_plan(self) -> list[Step] | None:
        """What an undo could do with the files the last request's file tools changed (maybe nothing: an empty
        list). None: there is nothing to undo."""
        found = await self._undoable()
        # in a thread: it reads every file the request wrote (some may be large, or on a slow disk)
        return None if found is None else await detached(self.journal.plan, found[0][found[1]].id or "")

    async def changes(self) -> list | None:
        """What the last request's file tools changed, file by file (vigil.undo.Change); None: there is no request to
        look at. Nothing is written."""
        found = await self._undoable()
        return None if found is None else await detached(self.journal.changes, found[0][found[1]].id or "")

    async def undo(self) -> bool:
        """Remove the last request and everything after it from the conversation; files stay as they are. False:
        there is nothing to undo."""
        found = await self._undoable()
        if found is None:
            return False
        messages, start = found
        await detached(self.journal.close, messages[start].id or "")
        await self._remove(messages, start)
        return True

    async def undo_files(self) -> list[Step] | None:
        """Like undo(), and first put back the files the request's file tools changed, each one only while it is
        exactly what the model left. What was done with each file; None: there is nothing to undo."""
        found = await self._undoable()
        if found is None:
            return None
        messages, start = found
        steps = await detached(self.journal.apply, messages[start].id or "")
        await self._remove(messages, start, files={
            "restored": [s.path for s in steps if s.action == "restore"],
            "deleted": [s.path for s in steps if s.action == "delete"],
            "left": [s.path for s in steps if s.action == "skip"]})
        return steps

    async def _remove(self, messages: list, start: int, files: dict | None = None) -> None:
        if start < len(messages):
            await self.agent.aupdate_state(self._config, {"messages": [RemoveMessage(id=m.id) for m in messages[start:]]})
            self._write({"type": "undo", "removed": len(messages) - start, **({"files": files} if files is not None else {})})
