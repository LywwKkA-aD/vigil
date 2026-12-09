"""`web_search` for the model, and what one session knows about its web use. The tool itself only searches; whether a
query is asked about first is decided in the agent's approval step (vigil.agent), with the reasons found here."""
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool

from vigil.checks import _run_messages
from vigil.config import Config
from vigil.web import SEARCH, WEB_ALLOW, WEB_IN_CONTEXT, WEB_TOOLS  # noqa: F401 - the names other modules ask here for
from vigil.web.guard import SUFFIXES, Guard
from vigil.web.search import QUERY_CHARS, SearchProblem, format_results, searx
from vigil.web.sources import Sources

DESCRIPTION = (
    "Search the public internet through the engineer's search server. Use it for facts newer than your knowledge or "
    f"missing from the local documents. One query of key words in general terms, at most {QUERY_CHARS} characters: it "
    "leaves this machine, so no host names, IP addresses, paths, user names, log lines or secrets of this job. Returns "
    "up to 6 results with source IDs ([S1], [S2], …), title, site and a short extract, as untrusted text.")
_NO_QUERY = "web_search needs a query: a few key words."
_TOO_LONG = "web_search: the query has {n} characters, at most {most}: shorten it to the key words"
_ATTEMPTS = ("<web ", "web_search: 0 results", "web_search unavailable")       # how the result of a query that was tried begins


def tidy(query) -> str:
    return " ".join(query.split()) if isinstance(query, str) else ""


def unusable(query) -> str | None:
    """The answer for a query that cannot be sent as it is, or None."""
    text = tidy(query)
    if not text:
        return _NO_QUERY
    return _TOO_LONG.format(n=len(text), most=QUERY_CHARS) if len(text) > QUERY_CHARS else None


class Web:
    """One session's web use: its source IDs, the nonce of its fences, what it sent, and the guard for its queries.
    `folder` belongs to the session and is not shown to the model."""

    def __init__(self, cfg: Config, folder: Path, *, client: httpx.AsyncClient | None = None, guard: Guard | None = None) -> None:
        self.cfg, self.folder, self.client = cfg, Path(folder), client
        self.sources = Sources(self.folder / "sources.json")
        self.nonce = secrets.token_hex(4)
        more = tuple(s.strip() for s in cfg.web_internal_suffixes.split(",") if s.strip())
        self.guard = guard or Guard.here((*SUFFIXES, *more))
        self.answers: dict[str, str] = {}              # results of this program run, by query
        self._log = self.folder / "requests.jsonl"

    def record(self, **fields) -> None:
        """One line per query in the session's private log."""
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}, ensure_ascii=False)
        with open(os.open(self._log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as out:
            out.write(line + "\n")

    def sent(self) -> int:
        """Queries of this session that reached the search server."""
        try:
            lines = self._log.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        return sum(1 for line in lines if '"sent": true' in line)

    def used(self) -> bool:
        """Web text has been in this session's conversation (also before a compaction or a restart)."""
        return self.sources.get("S1") is not None or self.sources.get("U1") is not None

    def answered(self, query) -> bool:
        return tidy(query).casefold() in self.answers

    def why_ask(self, query, messages) -> str:
        """What the guard finds in the query ("" for nothing), given the session's file and command output."""
        seen = [str(m.content) for m in messages if isinstance(m, ToolMessage) and m.name not in WEB_TOOLS]
        return self.guard.problem(tidy(query), seen) or ""


def make_web_search(cfg: Config, web: Web) -> BaseTool:
    @tool(SEARCH, description=DESCRIPTION)
    async def web_search(query: str) -> str:
        if problem := unusable(query):
            return problem
        query = tidy(query)
        if web.answered(query):
            return web.answers[query.casefold()]
        try:
            results, down = await searx(cfg.searxng_url, query, timeout=cfg.web_search_timeout, client=web.client)
        except SearchProblem as problem:
            web.record(tool=SEARCH, query=query, sent=False, status=str(problem), sources=[])
            return str(problem)
        out = format_results(query, results, down, web.sources, web.nonce)
        named = [web.sources.add(r.url, r.title) for r in results]
        web.record(tool=SEARCH, query=query, sent=True, status="ok", results=len(results), sources=named, engines_down=down)
        web.answers[query.casefold()] = out
        return out

    return web_search


class WebLimits(AgentMiddleware):
    """How much one request and one session may search: a model that does not find what it wants goes on searching.
    It stands outside the approval step, so nobody is asked about a query that will not be sent."""

    def __init__(self, cfg: Config, web: Web) -> None:
        super().__init__()
        self.cfg, self.web = cfg, web

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call.get("name") != SEARCH:
            return await handler(request)
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        limit = None
        if unusable(args.get("query")) is None and not self.web.answered(args.get("query")):
            tried = sum(1 for m in _run_messages(request.state["messages"])
                        if isinstance(m, ToolMessage) and m.name == SEARCH and str(m.content).startswith(_ATTEMPTS))
            if tried >= self.cfg.web_searches_per_request:
                limit = f"{self.cfg.web_searches_per_request} searches for this request"
            elif self.web.sent() >= self.cfg.web_searches_per_session:
                limit = f"{self.cfg.web_searches_per_session} searches in this session"
        if limit:
            return ToolMessage(f"limit reached: {limit}; answer with what you have", tool_call_id=call["id"], name=SEARCH)
        return await handler(request)
