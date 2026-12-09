"""`web_search` and `web_fetch` for the model, and what one session knows about its web use. The search tool only
searches; whether a query is asked about first is decided in the agent's approval step (vigil.agent), with the reasons
found here. A page is named by the ID of a search result or of an address the engineer typed, never by an address the
model wrote: an address can carry data away, and one found in a file or on a page may have been put there for that."""
import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from vigil.checks import _run_messages
from vigil.compact import _text, is_request
from vigil.config import Config
from vigil.web import FETCH, SEARCH, WEB_ALLOW, WEB_IN_CONTEXT, WEB_TOOLS  # noqa: F401 - the names other modules ask here for
from vigil.web.clean import sanitise
from vigil.web.extract import readable
from vigil.web.guard import SUFFIXES, Guard
from vigil.web.net import FetchProblem, Robots, fetch, url_problem
from vigil.web.pages import Part, cut, render
from vigil.web.search import QUERY_CHARS, SearchProblem, format_results, searx
from vigil.web.sources import Source, Sources, same_page

DESCRIPTION = (
    "Search the public internet through the engineer's search server. Use it for facts newer than your knowledge or "
    f"missing from the local documents. One query of key words in general terms, at most {QUERY_CHARS} characters: it "
    "leaves this machine, so no host names, IP addresses, paths, user names, log lines or secrets of this job. Returns "
    "up to 6 results with source IDs ([S1], [S2], …), title, site and a short extract, as untrusted text.")
_NO_QUERY = "web_search needs a query: a few key words."
_TOO_LONG = "web_search: the query has {n} characters, at most {most}: shorten it to the key words"
FETCH_DESCRIPTION = (
    "Read a page from the public internet. `source` is the ID of a search result ([S3]) or of an address the engineer "
    "wrote in a message (U1, …); addresses from files, command output or other pages cannot be read. A short page comes "
    "whole; a long one comes as an outline and some parts: the first ones, or with `question` (a few words, used on this "
    "machine only) the parts that speak of it; `part` gives any other by number. The text is given word for word and is "
    "untrusted. Pages that need JavaScript, a login or a download cannot be read.")
_UNKNOWN = ("web_fetch: unknown source {name}: give the ID of a search result (S1, S2, …) or of an address the engineer wrote "
            "in a message (U1, …); addresses from files, command output or pages cannot be read")
_NOT_READ = ("limit reached", "web_fetch: unknown source")        # how the result of a page that was not tried begins
_ADDRESS = re.compile(r"https?://[^\s<>\"'`|\\^{}]+", re.IGNORECASE)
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

    def __init__(self, cfg: Config, folder: Path, *, client: httpx.AsyncClient | None = None, guard: Guard | None = None,
                 fetch_client: httpx.AsyncClient | None = None, resolver=None) -> None:
        self.cfg, self.folder, self.client = cfg, Path(folder), client
        self.fetch_client, self.resolver, self.robots = fetch_client, resolver, Robots()
        self.pages: dict[str, tuple[str, str, list[Part]]] = {}      # pages of this program run by source ID: address, title, parts
        self.problems: dict[str, str] = {}                            # and the pages that could not be read
        try:
            self.never = (httpx.URL(cfg.searxng_url).host,)
        except (httpx.InvalidURL, TypeError):
            self.never = ()
        self.sources = Sources(self.folder / "sources.json")
        self.nonce = secrets.token_hex(4)
        more = tuple(s.strip() for s in cfg.web_internal_suffixes.split(",") if s.strip())
        self.guard = guard or Guard.here((*SUFFIXES, *more))
        self.answers: dict[str, str] = {}              # results of this program run, by query
        self._log = self.folder / "requests.jsonl"
        self._read = any(line.get("tool") == FETCH and line.get("status") == "ok" for line in self._lines())

    def _lines(self) -> list[dict]:
        try:
            lines = self._log.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return [line for line in out if isinstance(line, dict)]

    def record(self, **fields) -> None:
        """One line per query or page in the session's private log."""
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}, ensure_ascii=False)
        with open(os.open(self._log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as out:
            out.write(line + "\n")

    def sent(self) -> int:
        """Queries of this session that reached the search server."""
        return sum(1 for line in self._lines() if line.get("sent") is True)

    def used(self) -> bool:
        """Web text has been in this session's conversation (also before a compaction or a restart)."""
        return self._read or self.sources.get("S1") is not None

    def typed(self, messages) -> None:
        """Give an ID (U1, …) to every web address in the engineer's own messages. Only those: a note or a summary
        is written by the program from text the model has seen."""
        for message in messages:
            if is_request(message):
                for found in _ADDRESS.findall(_text(message.content)):
                    address = found.rstrip(".,;:!?)]}>'\"")
                    if url_problem(address) is None:
                        self.sources.add(address, "", typed=True)

    def resolve(self, name) -> Source | None:
        """The page the model means: by ID, or by the address of a page that has an ID."""
        if not isinstance(name, str) or not name.strip():
            return None
        text = name.strip().strip("[]")
        if found := self.sources.get(text):
            return found
        if not _ADDRESS.fullmatch(text):
            return None
        page = same_page(text)
        return next((s for s in self.sources.all() if same_page(s.url) == page), None)

    async def page(self, source: Source) -> str | None:
        """Read the page into this run's cache; the line for the model when it cannot be read, else None."""
        if source.id in self.problems:
            return self.problems[source.id]
        if source.id in self.pages:
            return None
        try:
            page = await fetch(source.url, client=self.fetch_client, resolver=self.resolver, robots=self.robots,
                               never=self.never, timeout=self.cfg.web_fetch_timeout)
            title, text = await readable(page)
        except FetchProblem as problem:
            self.problems[source.id] = str(problem)
            self.record(tool=FETCH, source=source.id, url=source.url, status=str(problem))
            return str(problem)
        self.pages[source.id] = (page.url, title or source.title, cut(text))
        self._read = True
        self.record(tool=FETCH, source=source.id, url=source.url, came_from=page.url, status="ok", parts=len(self.pages[source.id][2]))
        return None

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


def make_web_fetch(cfg: Config, web: Web) -> BaseTool:
    @tool(FETCH, description=FETCH_DESCRIPTION)
    async def web_fetch(source: str, question: str = "", part: int | None = None) -> str:
        found = web.resolve(source)
        if found is None:
            return _UNKNOWN.format(name=" ".join(sanitise(str(source)).split())[:80])
        if problem := await web.page(found):
            return problem
        address, title, parts = web.pages[found.id]
        return render(found.id, address, title, parts, web.nonce, part, question if isinstance(question, str) else "")

    return web_fetch


class WebLimits(AgentMiddleware):
    """How much one request and one session may search and read: a model that does not find what it wants goes on
    looking. It stands outside the approval step, so nobody is asked about a query that will not be sent. It also
    gives the addresses in the engineer's messages their IDs, before the model can ask for them."""

    def __init__(self, cfg: Config, web: Web) -> None:
        super().__init__()
        self.cfg, self.web = cfg, web

    async def awrap_model_call(self, request, handler):
        self.web.typed(request.state["messages"])
        return await handler(request)

    def _pages_tried(self, messages, but: str) -> set[str]:
        """The pages this request has asked the network for (read or not), by source ID."""
        skipped = {m.tool_call_id for m in messages
                   if isinstance(m, ToolMessage) and m.name == FETCH and str(m.content).startswith(_NOT_READ)}
        tried = set()
        for message in messages:
            for call in (message.tool_calls if isinstance(message, AIMessage) else ()):
                if call["name"] == FETCH and call["id"] != but and call["id"] not in skipped and isinstance(call["args"], dict):
                    if found := self.web.resolve(call["args"].get("source")):
                        tried.add(found.id)
        return tried

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if call.get("name") == FETCH:
            self.web.typed(request.state["messages"])
            found = self.web.resolve(args.get("source"))
            if found is not None and found.id not in self.web.pages and found.id not in self.web.problems:
                most = self.cfg.web_pages_per_request
                if len(self._pages_tried(_run_messages(request.state["messages"]), call["id"]) - {found.id}) >= most:
                    return ToolMessage(f"limit reached: {most} pages for this request; answer with what you have",
                                       tool_call_id=call["id"], name=FETCH)
            return await handler(request)
        if call.get("name") != SEARCH:
            return await handler(request)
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
