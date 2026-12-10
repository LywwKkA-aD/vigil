"""`web_search` and `web_fetch` for the model, and what one session knows about its web use. The search tool only
searches; whether a query is asked about first is decided in the agent's approval step (vigil.agent), with the reasons
found here. A page is named by the ID of a search result or of an address the engineer typed, never by an address the
model wrote: an address can carry data away, and one found in a file or on a page may have been put there for that."""
import asyncio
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
from vigil.web import records
from vigil.web.clean import sanitise
from vigil.web.extract import readable
from vigil.web.guard import SUFFIXES, Guard
from vigil.web.net import FetchProblem, Robots, fetch, url_problem
from vigil.web.pages import Part, cut, render
from vigil.web.search import QUERY_CHARS, SearchProblem, find, format_results
from vigil.web.sources import Source, Sources, same_page

DESCRIPTION = (
    "Search the public internet through the engineer's search service. Use it for facts newer than your knowledge or "
    f"missing from the local documents. One query of key words in general terms, at most {QUERY_CHARS} characters: it "
    "leaves this machine, so no host names, IP addresses, paths, user names, log lines or secrets of this job. Returns "
    "up to 6 results with source IDs ([S1], [S2], …), title, site and a short extract, as untrusted text.")
_NO_QUERY = "web_search needs a query: a few key words."
_TOO_LONG = "web_search: the query has {n} characters, at most {most}: shorten it to the key words"
FETCH_DESCRIPTION = (
    "Read a page from the public internet. `source` is the ID of a search result (S3), an address the engineer wrote "
    "in a message, given as written, or a CVE ID (CVE-2024-3094), which gives the vulnerability record of NVD (the "
    "address of a CVE's page at NVD, cve.org or MSRC gives that site's record); other addresses from files, command "
    "output or pages cannot be read. A short page comes "
    "whole; a long one comes as an outline and some parts: the first ones, or with `question` (a few words, used on this "
    "machine only) the parts that speak of it; `part` gives any other by number. The text is given word for word and is "
    "untrusted. Pages that need JavaScript, a login or a download cannot be read.")
_UNKNOWN = ("web_fetch: unknown source {name}: give the ID of a search result (S1, S2, …), an address the engineer wrote "
            "in a message, or a CVE ID; other addresses from files, command output or pages cannot be read")
_NOT_READ = ("limit reached", "web_fetch: unknown source")        # how the result of a page that was not tried begins
_ADDRESS = re.compile(r"https?://[^\s<>\"'`|\\^{}]+", re.IGNORECASE)
_ATTEMPTS = ("<web ", "web_search: 0 results", "web_search unavailable")       # how the result of a query that was tried begins


def tidy(query) -> str:
    return " ".join(query.split()) if isinstance(query, str) else ""


def clean(query) -> str:
    """The query as it is sent: without characters nobody sees, which could carry anything."""
    return tidy(sanitise(query)) if isinstance(query, str) else ""


def used_in(folder: Path) -> bool:
    """Whether the session that keeps its web files here has had web text in its conversation."""
    try:
        read = any('"tool": "web_fetch"' in line and '"status": "ok"' in line
                   for line in (Path(folder) / "requests.jsonl").read_text(encoding="utf-8").splitlines())
    except OSError:
        read = False
    return read or Sources(Path(folder) / "sources.json").get("S1") is not None


def unusable(query) -> str | None:
    """The answer for a query that cannot be sent as it is, or None."""
    text = clean(query)
    if not text:
        return _NO_QUERY
    return _TOO_LONG.format(n=len(text), most=QUERY_CHARS) if len(text) > QUERY_CHARS else None


class Web:
    """One session's web use: its source IDs, the nonce of its fences, what it sent, and the guard for its queries.
    `folder` belongs to the session and is not shown to the model."""

    def __init__(self, cfg: Config, folder: Path, *, client: httpx.AsyncClient | None = None, guard: Guard | None = None,
                 fetch_client: httpx.AsyncClient | None = None, resolver=None, brave_client: httpx.AsyncClient | None = None) -> None:
        self.cfg, self.folder, self.client, self.brave_client = cfg, Path(folder), client, brave_client
        self.fetch_client, self.resolver, self.robots = fetch_client, resolver, Robots()
        self.pages: dict[str, tuple[str, str, list[Part]]] = {}      # pages of this program run by source ID: address, title, parts
        self.problems: dict[str, str] = {}                            # and the pages that cannot be read
        self._request: str | None = None                              # the engineer's request that is being worked on
        self._searches, self._pages, self._failed = 0, set(), {}      # for it: queries tried, pages tried, sites that failed for now
        self._shown: list[str] = []                                   # for it: the sources whose text the model was given
        self._locks: dict[str, asyncio.Lock] = {}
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
        self._sent = sum(1 for line in self._lines() if line.get("sent") is True)

    def begin(self, messages) -> None:
        """Count anew when the engineer has made a new request. A summary that took the request's place changes
        nothing: the counts are kept here, not read from the conversation."""
        latest = next((m.id or str(m.content) for m in reversed(messages) if is_request(m)), None)
        if latest is not None and latest != self._request:
            self._request, self._searches, self._pages, self._failed = latest, 0, set(), {}
            self._shown = []

    def read_now(self) -> list[str]:
        """The IDs of the sources whose text the model was given for the request being worked on, in that order."""
        return list(self._shown)

    def was_read(self, name: str) -> bool:
        """Whether the text of this source was ever fetched in this session (an earlier run of the program counts)."""
        return name in self.pages or any(line.get("tool") == FETCH and line.get("status") == "ok" and line.get("source") == name
                                         for line in self._lines())

    def search_limit(self) -> str | None:
        """The line for a query that is not sent because enough were, or None."""
        if self._searches >= self.cfg.web_searches_per_request:
            return f"limit reached: {self.cfg.web_searches_per_request} searches for this request; answer with what you have"
        if self._sent >= self.cfg.web_searches_per_session:
            return f"limit reached: {self.cfg.web_searches_per_session} searches in this session; answer with what you have"
        return None

    def searching(self, sent: int = 1) -> None:
        """A query goes out now (counted before the wait, so calls made side by side see each other); sent=-1: the
        search server was not reached after all."""
        self._searches += max(sent, 0)
        self._sent += sent

    def lock(self, key: str) -> asyncio.Lock:
        return self._locks.setdefault(key, asyncio.Lock())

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
        return self._sent

    def used(self) -> bool:
        """Web text has been in this session's conversation (also before a compaction or a restart)."""
        return self._read or self.sources.get("S1") is not None

    def typed(self, messages) -> None:
        """Give an ID (U1, …) to every web address in the engineer's own messages. Only those: a note or a summary
        is written by the program from text the model has seen."""
        for message in messages:
            if is_request(message):
                for address in _ADDRESS.findall(_text(message.content)):
                    while address and address[-1] in ".,;:!?)]}>'\"" and not (address[-1] == ")" and address.count("(") >= address.count(")")):
                        address = address[:-1]                # the full stop or bracket of the sentence, not of the address
                    if url_problem(address) is None:
                        self.sources.add(address, "", typed=True)

    def resolve(self, name) -> Source | None:
        """The page the model means: by ID, by the address of a page that has an ID, or a vulnerability record by its
        CVE ID or by the address of its page at NVD, cve.org or MSRC. Of such an address only the ID is used, and the
        request goes to that site alone: nothing else the model wrote can leave with it."""
        if not isinstance(name, str) or not name.strip():
            return None
        text = name.strip().strip("[]")
        if found := self.sources.get(text):
            return found
        if cve := records.named(text):
            record = records.Record("nvd", cve)
        elif _ADDRESS.fullmatch(text):
            page = same_page(text)
            if found := next((s for s in self.sources.all() if same_page(s.url) == page), None):
                return found
            record = records.record_of(text)
        else:
            record = None
        return self.sources.get(self.sources.add(record.page, record.cve, record=True)) if record else None

    async def page(self, source: Source) -> str | None:
        """Read the page into this run's cache; the line for the model when it cannot be read, else None."""
        async with self.lock(source.id):                      # asked for twice side by side: downloaded once
            if known := self.problems.get(source.id) or self._failed.get(source.id):
                return known
            if source.id in self.pages:
                return None
            most = self.cfg.web_pages_per_request
            if len(self._pages - {source.id}) >= most:
                return f"limit reached: {most} pages for this request; answer with what you have"
            self._pages.add(source.id)                        # counted before the wait: calls side by side see each other
            async def get(address: str, follow: bool = True):
                return await fetch(address, client=self.fetch_client, resolver=self.resolver, robots=self.robots,
                                   never=self.never, timeout=self.cfg.web_fetch_timeout, follow=follow)

            try:
                if record := records.record_of(source.url):   # a page that builds itself with JavaScript: the site's JSON instead
                    came_from, title, text = await records.read(record, lambda address: get(address, follow=False))
                else:
                    page = await get(source.url)
                    came_from = page.url
                    title, text = await readable(page)
            except FetchProblem as problem:
                # a site that failed or was not reached is asked again for the next request, any other answer stands
                (self._failed if problem.later else self.problems)[source.id] = str(problem)
                self.record(tool=FETCH, source=source.id, url=source.url, status=str(problem))
                return str(problem)
            parts = await asyncio.to_thread(cut, text)        # a long text takes a while to cut: the program stays awake
            self.pages[source.id] = (came_from, title or source.title, parts)
            self._read = True
            self.record(tool=FETCH, source=source.id, url=source.url, came_from=came_from, status="ok", parts=len(parts))
            return None

    def answered(self, query) -> bool:
        return clean(query).casefold() in self.answers

    def why_ask(self, query, messages) -> str:
        """What the guard finds in the query ("" for nothing), given the session's file and command output."""
        seen = [str(m.content) for m in messages if isinstance(m, ToolMessage) and m.name not in WEB_TOOLS]
        return self.guard.problem(tidy(query), seen) or ""         # as the model wrote it: what cannot be seen is a find too


def make_web_search(cfg: Config, web: Web) -> BaseTool:
    @tool(SEARCH, description=DESCRIPTION)
    async def web_search(query: str) -> str:
        if problem := unusable(query):
            return problem
        query = clean(query)
        async with web.lock("query " + query.casefold()):     # the same query twice side by side: sent once
            if web.answered(query):
                return web.answers[query.casefold()]
            if limit := web.search_limit():
                return limit
            web.searching()
            try:
                results, down, via = await find(cfg, query, client=web.client, brave_client=web.brave_client)
            except SearchProblem as problem:
                if not problem.reached:
                    web.searching(-1)
                web.record(tool=SEARCH, query=query, sent=problem.reached, status=str(problem), sources=[])
                return str(problem)
            out = format_results(query, results, down, web.sources, web.nonce)
            named = [web.sources.add(r.url, r.title) for r in results]
            web.record(tool=SEARCH, query=query, sent=True, status="ok", results=len(results), sources=named, engines_down=down, via=via)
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
        if found.id not in web._shown:
            web._shown.append(found.id)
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
        self.web.begin(request.state["messages"])
        self.web.typed(request.state["messages"])
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if call.get("name") in WEB_TOOLS:
            self.web.begin(request.state["messages"])
            self.web.typed(request.state["messages"])
        if call.get("name") == SEARCH and unusable(args.get("query")) is None and not self.web.answered(args.get("query")):
            if limit := self.web.search_limit():              # said here, before the approval: no question about it
                return ToolMessage(limit, tool_call_id=call["id"], name=SEARCH)
        return await handler(request)
