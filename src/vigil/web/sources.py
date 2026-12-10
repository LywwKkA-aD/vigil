"""Short IDs for web pages, counted through a whole session: S1, S2, … for search results, U1, … for addresses the
engineer typed, C1, … for vulnerability records asked for by their CVE ID. The model names pages by ID only, so it can ask only for pages that a search or the engineer named,
and an answer's citations can be checked. The list is kept with the session, so the IDs in an earlier part of the
conversation still mean the same pages after the program was closed."""
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

_DEFAULT_PORTS = {"http": 80, "https": 443}
MOST = 12                                  # sources named in one note or one list


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    title: str


def same_page(url: str) -> str:
    """The address two results share when they are the same page: no fragment, no default port, host in lower case."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return url.strip()
    scheme, host = parts.scheme.lower(), (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    where = host if port is None or port == _DEFAULT_PORTS.get(scheme) else f"{host}:{port}"
    return urlunsplit((scheme, where, parts.path or "/", parts.query, ""))


class Sources:
    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._by_id: dict[str, Source] = {}
        if self._path is not None:
            try:
                for item in json.loads(self._path.read_text(encoding="utf-8")):
                    source = Source(str(item["id"]), str(item["url"]), str(item["title"]))
                    self._by_id[source.id] = source
            except (OSError, ValueError, TypeError, KeyError):
                self._by_id = {}                    # no list yet, or a damaged one: the session starts counting again

    def add(self, url: str, title: str, *, typed: bool = False, record: bool = False) -> str:
        """The ID of this page, a new one unless the page has one already (of the same kind)."""
        letter, page = "C" if record else "U" if typed else "S", same_page(url)
        for source in self._by_id.values():
            if source.id[0] == letter and same_page(source.url) == page:
                return source.id
        number = 1 + max((int(s.id[1:]) for s in self._by_id.values() if s.id[0] == letter), default=0)
        source = Source(f"{letter}{number}", url.strip(), title)
        self._by_id[source.id] = source
        self._save()
        return source.id

    def get(self, name: str) -> Source | None:
        return self._by_id.get(str(name).strip().upper())

    def all(self) -> list[Source]:
        return list(self._by_id.values())

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fresh = self._path.with_name(self._path.name + ".new")
        with open(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as out:
            json.dump([asdict(s) for s in self._by_id.values()], out, ensure_ascii=False)
        os.chmod(fresh, 0o600)
        os.replace(fresh, self._path)


def lines(event: dict) -> list[str]:
    """The sources of an answer as the engineer reads them (a "sources" event, see vigil.web.cited), one text line
    each; nothing when there is nothing to list."""
    def row(source: dict, note: str = "") -> str:
        return f"  [{source['id']}] {source['title']} — {source['url']}{note}"

    out: list[str] = []
    if event.get("read"):
        out.append("Sources (read for this answer)")
        out += [row(s, "" if s.get("cited") else " (not cited in the answer)") for s in event["read"][:MOST]]
        if len(event["read"]) > MOST:
            out.append(f"  … and {len(event['read']) - MOST} more")
    if event.get("unread"):
        out.append("Cited and not read (only the title and two lines of the search result were seen)")
        out += [row(s) for s in event["unread"][:MOST]]
    if event.get("unknown"):
        out.append("Cited and not a source of this session: " + ", ".join(f"[{name}]" for name in event["unknown"][:MOST]))
    return out
