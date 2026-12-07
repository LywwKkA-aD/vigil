"""Facts about a tool result, appended once to that result when it is stored. They stay in the history (append-only,
so the server's prompt cache stays valid) and the model can still see them on later steps, unlike a note that
exists in one request only. No model call is made. Each fact is a separate small module; this middleware decides
which apply and keeps, in the result's additional_kwargs (never sent to the model), what later results need to know.

It must sit after RealPaths in the middleware list: it sees file paths as the file tools see them."""
import hashlib
import json
import posixpath
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from vigil.checks import _run_messages
from vigil.config import Config
from vigil.hints import hints
from vigil.nearmiss import closest
from vigil.outcome import failed
from vigil.progress import progress_note
from vigil.syntax import syntax_note

WRITERS = ("write_file", "edit_file")
COMMANDS = ("run", "run_host")
MARK = "vigil_result"                       # in a tool result's additional_kwargs; see _mark
MAX_BYTES = 1_000_000                       # larger files are not read for a note
NEAR_MISS = "Closest lines in {path}, as read_file shows them:\n{lines}"


def virtual(path: str) -> str:
    """A file tool path in the form the file tools report it: "/a.py", "/tmp/x.py"."""
    return posixpath.normpath("/" + path.lstrip("/"))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _mark(call: dict, result: ToolMessage) -> dict:
    """What later results need to know about this one: which call it answered, a digest of what it said, and for a
    command whether it failed."""
    mark = {"call": _digest([call.get("name"), call.get("args")]), "same": _digest(result.content)}
    if call.get("name") in COMMANDS:
        mark["failed"] = failed(result.content)
    return mark


def _earlier(state) -> list[dict]:
    """The marks of the current request's tool results so far, oldest first."""
    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    return [m.additional_kwargs[MARK] for m in _run_messages(messages)
            if isinstance(m, ToolMessage) and isinstance(m.additional_kwargs.get(MARK), dict)]


class Annotations(AgentMiddleware):
    def __init__(self, cfg: Config, scratch: Path, *, environment: bool = False) -> None:
        """`scratch`: the folder commands see as /tmp. `environment`: the system prompt has the Environment section."""
        super().__init__()
        self.cfg, self.scratch, self.environment = cfg, Path(scratch), environment
        self.workspace = Path(cfg.workspace)

    def locate(self, path: str) -> tuple[Path, str] | None:
        """(the file on this machine, the same file as sandboxed commands see it) for a workspace or /tmp path;
        None for anything else (/.vigil/ is not visible to commands) or a path that leads out of its folder."""
        path = virtual(path)
        if path == "/.vigil" or path.startswith("/.vigil/"):
            return None
        if path.startswith("/tmp/"):
            root, rest = self.scratch, path[len("/tmp/"):]
        else:
            root, rest = self.workspace, path.lstrip("/")
        real = root / rest
        try:
            if not real.resolve().is_relative_to(root.resolve()):
                return None
        except (OSError, RuntimeError):
            return None
        return real, ("/tmp/" + rest if root == self.scratch else str(real))

    def _read(self, path: str) -> str | None:
        where = self.locate(path)
        if where is None or not where[0].is_file() or where[0].stat().st_size > MAX_BYTES:
            return None
        return where[0].read_text(encoding="utf-8", errors="replace")

    async def _notes(self, call: dict, result: ToolMessage, mark: dict, earlier: list[dict]) -> list[tuple[str, str]]:
        """(kind, text) of each note for this result, in the order they are appended."""
        name, args = call.get("name"), call.get("args") or {}
        notes: list[tuple[str, str]] = []
        if name in WRITERS and result.status != "error" and isinstance(args.get("file_path"), str):
            where = self.locate(args["file_path"])
            if where and (found := await syntax_note(self.cfg, where[0], where[1], self.scratch)):
                notes.append(("syntax", found))
        if (name == "edit_file" and result.status == "error" and "String not found in file" in result.content
                and isinstance(args.get("file_path"), str) and isinstance(args.get("old_string"), str)):
            text = self._read(args["file_path"])
            if text is not None and (lines := closest(text, args["old_string"])):
                notes.append(("near_miss", NEAR_MISS.format(path=virtual(args["file_path"]), lines=lines)))
        if name == "run" and isinstance(args.get("command"), str):
            notes += [("hint", text) for text in hints(args["command"], result.content, self.workspace,
                                                         environment=self.environment)]
        if found := progress_note(earlier, mark):
            notes.append(found)
        return notes

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        if not isinstance(result, ToolMessage) or not isinstance(result.content, str):
            return result
        try:
            mark = _mark(request.tool_call, result)
            notes = await self._notes(request.tool_call, result, mark, _earlier(request.state))
        except Exception:                          # a note is never worth a failed tool call
            return result
        mark["notes"] = [kind for kind, _ in notes]
        return result.model_copy(update={"content": "\n\n".join([result.content, *(text for _, text in notes)]),
                                         "additional_kwargs": {**result.additional_kwargs, MARK: mark}})
