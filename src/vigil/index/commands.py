"""`vigil docs add|list|remove|reindex`: manage the document index from the command line."""
import re
import sqlite3
import sys
import time
from pathlib import Path

from vigil.config import Config
from vigil.index.embed import EmbedError, Embedder
from vigil.index.lookup import index_path
from vigil.index.store import Index, IndexProblem, SyncReport

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class _Progress:
    """A progress line on standard error, at most twice a second, only when it is a terminal."""

    def __init__(self) -> None:
        self._last = 0.0
        self._tty = sys.stderr.isatty()

    def __call__(self, text: str) -> None:
        now = time.monotonic()
        if self._tty and now - self._last > 0.5:
            self._last = now
            sys.stderr.write(f"\r\033[K{text[:100]}")
            sys.stderr.flush()

    def done(self) -> None:
        if self._tty:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()


def _report(name: str, report: SyncReport) -> None:
    from vigil.ui.sanitize import sanitize                 # names of files somebody else may have made
    print(sanitize(f"{name}: {report.added} new, {report.changed} changed, {report.unchanged} unchanged, "
                   f"{report.removed} removed"))
    for path, reason in report.skipped[:20]:
        print(sanitize(f"  skipped {path}: {reason}"))
    if len(report.skipped) > 20:
        print(f"  … and {len(report.skipped) - 20} more skipped")


def _embed(index: Index, cfg: Config) -> bool:
    pending = index.pending()
    if not pending and index.model in (None, cfg.embed_model):
        return True
    progress = _Progress()
    try:
        with Embedder(cfg.embed_url, cfg.embed_model) as embedder:
            done = index.embed_pending(embedder, progress=lambda n, total: progress(f"vectors {n:,} / {total:,}"))
    except EmbedError as problem:
        progress.done()
        print(f"vigil: vectors not made: {problem}. The text is stored and keyword search works; run "
              "`vigil docs reindex` when the embedding server is up.", file=sys.stderr)
        return False
    progress.done()
    print(f"vectors: {done:,} chunks")
    return True


def _sync(index: Index, name: str) -> None:
    progress = _Progress()
    try:
        report = index.sync(name, progress=lambda rel: progress(f"{name}: {rel}"))
    finally:
        progress.done()
    _report(name, report)


def add(cfg: Config, path: str, name: str | None) -> int:
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise IndexProblem(f"{path} does not exist")
    name = name or (root.name if root.is_dir() else root.stem)
    if not _NAME.match(name):
        raise IndexProblem(f"'{name}' cannot be a name: names are letters, digits, '.', '_' and '-' (use --name)")
    index = Index(index_path(cfg))
    try:
        index.add_source(name, root)
        _sync(index, name)
        return 0 if _embed(index, cfg) else 1
    finally:
        index.close()


def list_sources(cfg: Config) -> int:
    index = Index.open_existing(index_path(cfg))
    if index is None or not index.sources():
        print("No documents are indexed yet. Add some with `vigil docs add <path>`.")
        return 0
    from vigil.ui.sanitize import sanitize
    try:
        print(f"index: {index.path}" + (f" (vectors from {index.model})" if index.model else ""))
        for s in index.sources():
            waiting = f", {s.pending:,} without vectors" if s.pending else ""
            print(sanitize(f"  {s.name}  {s.documents:,} documents, {s.chunks:,} chunks{waiting}  {s.root}"))
    finally:
        index.close()
    return 0


def remove(cfg: Config, name: str) -> int:
    index = Index.open_existing(index_path(cfg))
    if index is None:
        raise IndexProblem(f"there is no document set named '{name}'")
    try:
        count = index.remove_source(name)
    finally:
        index.close()
    print(f"removed {name} ({count} documents)")
    return 0


def reindex(cfg: Config, names: list[str]) -> int:
    index = Index.open_existing(index_path(cfg))
    if index is None:
        print("No documents are indexed yet. Add some with `vigil docs add <path>`.")
        return 0
    ok = True
    try:
        for name in names or index.source_names():
            try:
                _sync(index, name)
            except IndexProblem as problem:
                print(f"vigil: {problem}", file=sys.stderr)
                ok = False
        ok = _embed(index, cfg) and ok
    finally:
        index.close()
    return 0 if ok else 1


def main(cfg: Config, args) -> int:
    try:
        if args.docs_command == "add":
            return add(cfg, args.path, args.name)
        if args.docs_command == "list":
            return list_sources(cfg)
        if args.docs_command == "remove":
            return remove(cfg, args.name)
        if args.docs_command == "reindex":
            return reindex(cfg, args.names)
    except IndexProblem as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 1
    except sqlite3.Error as problem:
        print(f"vigil: the index {index_path(cfg)} failed: {problem}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nvigil: stopped. What was stored so far is kept; `vigil docs reindex` continues.", file=sys.stderr)
        return 130
    print("vigil docs: add, list, remove or reindex (see vigil docs --help)", file=sys.stderr)
    return 2
