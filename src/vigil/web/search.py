"""One search: a single JSON request to the configured SearXNG, or to the Brave Search API with the engineer's key, and
nothing else. The client follows no redirect, reads no proxy setting and sends no cookie, so a query (and the key) can
reach only that one server. Results come back as a few short lines, cleaned (vigil.web.clean), numbered with the
session's source IDs and fenced as untrusted text. Every failure is one plain line for the model."""
import asyncio
import html
import os
import re
import stat
from pathlib import Path
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from vigil.web.clean import fence, sanitise
from vigil.web.sources import Sources, same_page

MAX_RESULTS = 6
TITLE_CHARS = 120
SNIPPET_CHARS = 240
QUERY_CHARS = 200
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_GO_ON = "continue without web and say so"
_START = "web_search unavailable: "
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
_TAG = re.compile(r"<[^>]{0,200}>")


class SearchProblem(Exception):
    """The search could not be done; the text is the line the model gets. `reached`: the search server did get the
    query, whatever it then answered."""

    def __init__(self, text: str, *, reached: bool = False) -> None:
        super().__init__(text)
        self.reached = reached

    @property
    def why(self) -> str:
        """The reason alone, without the words every such line starts and ends with."""
        return str(self).removeprefix(_START).removesuffix("; " + _GO_ON)


def unavailable(why: str, *, reached: bool = False) -> SearchProblem:
    return SearchProblem(f"{_START}{why}; {_GO_ON}", reached=reached)


@dataclass(frozen=True)
class Result:
    title: str
    url: str
    host: str
    snippet: str
    date: str


def _line(value, most: int) -> str:
    """Whatever the server sent in a field as one clean line of at most `most` characters."""
    text = " ".join(sanitise(value).split()) if isinstance(value, str) else ""
    return text if len(text) <= most else text[:most - 1].rstrip() + "…"


async def searx(base_url: str, query: str, *, timeout: float, client: httpx.AsyncClient | None = None,
                most: int = MAX_RESULTS) -> tuple[list[Result], list[str]]:
    """(results, engines that did not answer). Raises SearchProblem with the line for the model."""
    own = client is None
    client = client or httpx.AsyncClient(trust_env=False)
    try:
        async with asyncio.timeout(timeout):          # for the whole answer; the client's own limit is for each step of it
            response = await client.get(base_url.rstrip("/") + "/search", params={"q": query, "format": "json"},
                                        headers={"Accept": "application/json"}, timeout=timeout, follow_redirects=False)
    except (httpx.HTTPError, TimeoutError):
        raise unavailable(f"search server not reachable ({timeout:g} s)") from None
    finally:
        if own:
            await client.aclose()
    if response.status_code == 403:
        raise SearchProblem("web_search unavailable: the search server refuses JSON (its settings need json under "
                            f"search.formats); {_GO_ON}", reached=True)
    if response.status_code == 429:
        raise SearchProblem(f"web_search unavailable: the search server limits requests (its limiter is on); {_GO_ON}", reached=True)
    if response.status_code != 200:
        raise SearchProblem(f"web_search unavailable: the search server answered with status {response.status_code}; {_GO_ON}", reached=True)
    try:
        data = response.json()
    except (ValueError, RecursionError):               # not JSON, or nested deeper than anything a search answers with
        data = None
    if not isinstance(data, dict):
        raise SearchProblem(f"web_search unavailable: the search server gave no usable answer; {_GO_ON}", reached=True)
    results, pages = [], set()
    found = data.get("results")
    for item in found if isinstance(found, list) else []:
        url = item.get("url") if isinstance(item, dict) else None
        if not isinstance(url, str):
            continue
        try:
            parts = urlsplit(url.strip())
            host = (parts.hostname or "").lower()
        except ValueError:
            continue
        if parts.scheme.lower() not in ("http", "https") or not host or same_page(url) in pages:
            continue
        pages.add(same_page(url))
        published = item.get("publishedDate")
        date = published[:10] if isinstance(published, str) and _DATE.fullmatch(published[:10]) else ""
        results.append(Result(_line(item.get("title"), TITLE_CHARS) or host, url.strip(), _line(host, TITLE_CHARS),
                              _line(item.get("content"), SNIPPET_CHARS), date))
        if len(results) == most:
            break
    silent = data.get("unresponsive_engines")
    down = [_line(entry[0] if isinstance(entry, (list, tuple)) and entry else entry, 40)
            for entry in (silent if isinstance(silent, list) else [])]
    return results, [name for name in dict.fromkeys(down) if name]


def brave_key(cfg) -> str:
    """The key of the engineer's Brave Search API subscription, from its file. Raises ValueError with the line for the
    engineer: the file is missing, can be read by other users, or does not hold one key."""
    path = Path(cfg.brave_key_file).expanduser()
    missing = f"no key file at {path} (brave_key_file): write the key of your Brave Search API subscription there"
    try:                                               # opened once and judged by what was opened: nothing can be swapped in between
        opened = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        raise ValueError(missing) from None
    try:
        state = os.fstat(opened)
        if not stat.S_ISREG(state.st_mode):
            raise ValueError(f"{path} (brave_key_file) is not a plain file")
        if state.st_uid != os.geteuid():
            raise ValueError(f"the key file {path} belongs to another user")
        if state.st_mode & 0o077:
            raise ValueError(f"the key file {path} can be read by other users: chmod 600 {path}")
        text = os.read(opened, 2000).decode("utf-8", "replace").strip()
    except OSError:
        raise ValueError(missing) from None
    finally:
        os.close(opened)
    if not text:
        raise ValueError(f"the key file {path} is empty")
    if len(text) > 500 or not text.isascii() or not text.isprintable() or any(c.isspace() for c in text):
        raise ValueError(f"the key file {path} must hold the key and nothing else, on one line")
    return text


async def brave(key: str, query: str, *, timeout: float, client: httpx.AsyncClient | None = None,
                most: int = MAX_RESULTS) -> list[Result]:
    """Results of the Brave Search API for one query. Raises SearchProblem with the line for the model. The key
    travels in a header of this one request and appears in no line this function gives back."""
    own = client is None
    client = client or httpx.AsyncClient(trust_env=False)
    try:
        async with asyncio.timeout(timeout):
            response = await client.get(BRAVE_URL, params={"q": query, "count": str(most), "text_decorations": "false",
                                                           "result_filter": "web"},
                                        headers={"Accept": "application/json", "X-Subscription-Token": key},
                                        timeout=timeout, follow_redirects=False)
    except (httpx.HTTPError, TimeoutError):
        raise unavailable(f"Brave Search not reachable ({timeout:g} s)") from None
    finally:
        if own:
            await client.aclose()
    if response.status_code in (401, 403):
        raise unavailable("Brave Search refused the key", reached=True)
    if response.status_code == 422:
        # the real service answers a wrong key with 422 and this code, not with 401 (asked 2026-12-11)
        try:
            error = response.json().get("error")
            code = error.get("code") if isinstance(error, dict) else None
        except (ValueError, RecursionError, AttributeError):
            code = None
        if isinstance(code, str) and code.startswith("SUBSCRIPTION_TOKEN"):
            raise unavailable("Brave Search refused the key", reached=True)
        raise unavailable("Brave Search refused the request", reached=True)
    if response.status_code == 429:
        raise unavailable("Brave Search limits requests (the rate or the quota of the key's plan)", reached=True)
    if response.status_code != 200:
        raise unavailable(f"Brave Search answered with status {response.status_code}", reached=True)
    try:
        data = response.json()
    except (ValueError, RecursionError):               # not JSON, or nested deeper than anything a search answers with
        data = None
    if not isinstance(data, dict):
        raise unavailable("Brave Search gave no usable answer", reached=True)
    web = data.get("web")
    found = web.get("results") if isinstance(web, dict) else None
    results, pages = [], set()
    for item in found if isinstance(found, list) else []:
        url = item.get("url") if isinstance(item, dict) else None
        if not isinstance(url, str):
            continue
        try:
            parts = urlsplit(url.strip())
            host = (parts.hostname or "").lower()
        except ValueError:
            continue
        if parts.scheme.lower() not in ("http", "https") or not host or same_page(url) in pages:
            continue
        pages.add(same_page(url))
        aged, said = item.get("page_age"), item.get("description")
        date = aged[:10] if isinstance(aged, str) and _DATE.fullmatch(aged[:10]) else ""
        snippet = html.unescape(_TAG.sub("", said)) if isinstance(said, str) else ""       # the service marks the words it matched
        title = html.unescape(_TAG.sub("", item["title"])) if isinstance(item.get("title"), str) else ""
        results.append(Result(_line(title, TITLE_CHARS) or host, url.strip(), _line(host, TITLE_CHARS), _line(snippet, SNIPPET_CHARS), date))
        if len(results) == most:
            break
    return results


async def find(cfg, query: str, *, client: httpx.AsyncClient | None = None,
               brave_client: httpx.AsyncClient | None = None) -> tuple[list[Result], list[str], str]:
    """(results, engines of SearXNG that did not answer, the service that answered). The services of web_search_via
    are asked in their order: the next one when the one before found nothing or could not be asked. Raises
    SearchProblem with every service's reason when none answered."""
    problems, reached, last = [], False, None
    for service in cfg.search_services():
        try:
            if service == "brave":
                try:
                    key = brave_key(cfg)
                except ValueError:
                    raise unavailable("Brave Search has no usable key (`vigil doctor` says why)") from None
                results, down = await brave(key, query, timeout=cfg.web_search_timeout, client=brave_client), []
            elif not cfg.searxng_url:
                raise unavailable("no search server is set up (`vigil web install`, or searxng_url)")
            else:
                results, down = await searx(cfg.searxng_url, query, timeout=cfg.web_search_timeout, client=client)
        except SearchProblem as problem:
            problems.append(problem.why)
            reached = reached or problem.reached
            continue
        reached, last = True, (results, down, service)
        if results:
            return last
    if last is not None:
        return last                                    # every service that answered found nothing
    raise unavailable("; ".join(problems), reached=reached)


def format_results(query: str, results: list[Result], down: list[str], sources: Sources, nonce: str) -> str:
    """The tool result: every page gets its session ID here."""
    engines = f"engines down: {', '.join(down)}" if down else ""
    if not results:
        return f"web_search: 0 results{', ' + engines if engines else ''}; try other words once, then stop"
    shown = _line(query, QUERY_CHARS).replace('"', "'")
    head = f'search "{shown}": {len(results)} result{"s" if len(results) != 1 else ""}{"; " + engines if engines else ""}'
    lines = []
    for result in results:
        name = sources.add(result.url, result.title)
        lines.append(" | ".join(part for part in (f"[{name}] {result.title}", result.host, result.date) if part))
        if result.snippet:
            lines.append("     " + result.snippet)
    return fence(head, "\n".join(lines), nonce)
