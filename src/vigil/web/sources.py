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
