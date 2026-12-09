import asyncio
"""One search: a single JSON request to the configured SearXNG and nothing else. The client follows no redirect, reads
no proxy setting and sends no cookie, so a query can reach only that one server. Results come back as a few short
lines, cleaned (vigil.web.clean), numbered with the session's source IDs and fenced as untrusted text. Every failure
is one plain line for the model."""
import re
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


class SearchProblem(Exception):
    """The search could not be done; the text is the line the model gets. `reached`: the search server did get the
    query, whatever it then answered."""

    def __init__(self, text: str, *, reached: bool = False) -> None:
        super().__init__(text)
        self.reached = reached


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
        raise SearchProblem(f"web_search unavailable: search server not reachable ({timeout:g} s); {_GO_ON}") from None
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
    except ValueError:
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
