"""The document index: one SQLite file with chunks, a keyword index (FTS5/BM25), an exact-identifier table and vectors
(sqlite-vec). Search runs the three and fuses them by reciprocal rank (k = 60).

Indexing has two steps. `sync` reads the files of a document set, re-chunks only files whose content hash changed and
stores their chunks; keyword and identifier search work at once. `embed_pending` then asks the embedding server for the
vectors of chunks that have none, in batches, committing as it goes; it can be repeated after a failure.
"""
import hashlib
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import sqlite_vec

from vigil.index.chunks import CHUNKER_VERSION, SUPPORTED, read_document
from vigil.index.embed import EmbedError, Embedder
from vigil.index.idents import IDENTS_VERSION, extract

SCHEMA_VERSION = 1
RRF_K = 60
CANDIDATES = 50                  # per channel, before fusion
MAX_IDENT_CHUNKS = 500           # an "identifier" found in more chunks than this is left to keyword search
MAX_FILE_BYTES = 30 * 1024 * 1024
COMMIT_EVERY = 50                # files per transaction while syncing
CONTENT_VERSION = CHUNKER_VERSION * 1000 + IDENTS_VERSION      # stored per document; a change re-processes it

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources (name TEXT PRIMARY KEY, root TEXT NOT NULL, added REAL NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL REFERENCES sources(name), path TEXT NOT NULL, title TEXT NOT NULL,
    sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, chunker INTEGER NOT NULL,
    UNIQUE (source, path));
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id), ord INTEGER NOT NULL,
    section TEXT NOT NULL, header TEXT NOT NULL, text TEXT NOT NULL, sha256 TEXT NOT NULL,
    start_line INTEGER, end_line INTEGER, embedded INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_pending ON chunks(embedded) WHERE embedded = 0;
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    header, text, content='chunks', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS idents (
    token TEXT NOT NULL, chunk_id INTEGER NOT NULL, in_header INTEGER NOT NULL, PRIMARY KEY (token, chunk_id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idents_chunk ON idents(chunk_id);
"""

_STOP = set("""a an and are as at be by can do does for from how i in is it of on or that the this to was what when where
which who why with should would could will my me you your we our there their it's its into about if not no yes than then
""".split())


class IndexProblem(Exception):
    """A failure of the index, as one plain sentence."""


@dataclass
class SourceInfo:
    name: str
    root: str
    documents: int
    chunks: int
    pending: int


@dataclass
class SyncReport:
    added: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)      # (path, reason)


@dataclass
class Hit:
    chunk_id: int
    source: str
    path: str
    title: str
    section: str
    header: str
    text: str
    start_line: int | None
    end_line: int | None
    score: float = 0.0
    channels: dict[str, int] = field(default_factory=dict)            # channel -> rank in it (1 = best)


@dataclass
class SearchResult:
    hits: list[Hit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    empty: bool = False                                                # nothing is indexed at all


def embed_input(header: str, text: str) -> str:
    return f"{header}\n\n{text}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _private_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if not path.exists():
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    os.chmod(path, 0o600)


def has_documents(path: Path) -> bool:
    """Does the index hold anything to search? Cheap, and creates no file: a session decides with it whether the model
    gets the lookup tool at all. A missing, empty or unreadable index is False."""
    path = Path(path)
    if not path.is_file():
        return False
    # A read-only connection to a WAL database creates the -wal and -shm files unless they exist already. Without
    # them nobody is writing and everything is in the main file, which `immutable` reads without any side file.
    live = Path(f"{path}-wal").exists() and Path(f"{path}-shm").exists()
    uri = f"{path.resolve().as_uri()}?{'mode=ro' if live else 'immutable=1'}"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=2)
        try:
            return db.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0] == 1
        finally:
            db.close()
    except sqlite3.Error:
        return False


class Index:
    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            _private_file(self.path)
            self.db = sqlite3.connect(self.path, timeout=10)
            self.db.enable_load_extension(True)
            sqlite_vec.load(self.db)
            self.db.enable_load_extension(False)
            if self.db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 0:
                self.db.execute("PRAGMA auto_vacuum=INCREMENTAL")       # only possible before the first table
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(_SCHEMA)
            version = self._meta("schema")
            if version is None:
                self._set_meta("schema", str(SCHEMA_VERSION))
                self.db.commit()
            elif version != str(SCHEMA_VERSION):
                raise IndexProblem(f"the index {self.path} has format {version}; this vigil reads format {SCHEMA_VERSION}. "
                                   "Move the file away and add the documents again")
        except sqlite3.DatabaseError as problem:
            raise IndexProblem(f"the index {self.path} cannot be read ({problem}); move it away and add the documents again") from None
        except OSError as problem:
            raise IndexProblem(f"the index {self.path} cannot be opened: {problem}") from None

    @classmethod
    def open_existing(cls, path: Path) -> "Index | None":
        """The index if its file exists; None (an empty index) otherwise. Nothing is created."""
        return cls(path) if Path(path).is_file() else None

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------ metadata

    def _meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    @property
    def model(self) -> str | None:
        """The embedding model the stored vectors came from."""
        return self._meta("embed_model")

    @property
    def dim(self) -> int | None:
        value = self._meta("embed_dim")
        return int(value) if value else None

    def _has_vectors(self) -> bool:
        return self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'").fetchone() is not None

    # ------------------------------------------------------------ document sets

    def add_source(self, name: str, root: Path) -> None:
        root_text = str(Path(root).resolve())
        row = self.db.execute("SELECT root FROM sources WHERE name = ?", (name,)).fetchone()
        if row and row[0] != root_text:
            raise IndexProblem(f"the name '{name}' is already used for {row[0]}; use another --name")
        if not row:
            self.db.execute("INSERT INTO sources(name, root, added) VALUES (?, ?, ?)", (name, root_text, time.time()))
            self.db.commit()

    def sources(self) -> list[SourceInfo]:
        rows = self.db.execute("""
            SELECT s.name, s.root,
                   (SELECT count(*) FROM documents d WHERE d.source = s.name),
                   (SELECT count(*) FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE d.source = s.name),
                   (SELECT count(*) FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE d.source = s.name AND c.embedded = 0)
            FROM sources s ORDER BY s.name""").fetchall()
        return [SourceInfo(*row) for row in rows]

    def source_names(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT name FROM sources ORDER BY name")]

    def remove_source(self, name: str) -> int:
        if not self.db.execute("SELECT 1 FROM sources WHERE name = ?", (name,)).fetchone():
            raise IndexProblem(f"there is no document set named '{name}'")
        ids = [r[0] for r in self.db.execute("SELECT id FROM documents WHERE source = ?", (name,))]
        with self.db:
            for doc_id in ids:
                self._delete_document(doc_id)
            self.db.execute("DELETE FROM sources WHERE name = ?", (name,))
        self._give_back_space()
        return len(ids)

    def _give_back_space(self) -> None:
        """Return the pages of deleted chunks to the file system (indexes made before this need a VACUUM)."""
        self.db.execute("PRAGMA incremental_vacuum").fetchall()      # each row is one page freed
        self.db.commit()

    # ------------------------------------------------------------ indexing

    def _files(self, root: Path):
        if root.is_file():
            yield root, root.name
            return
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                path = Path(folder) / name
                if name.startswith(".") or path.suffix.lower() not in SUPPORTED or path.is_symlink():
                    continue
                yield path, path.relative_to(root).as_posix()

    def _delete_chunks(self, doc_id: int) -> dict[str, bytes]:
        """Delete the chunks of a document from every table; return their vectors by text hash for reuse."""
        rows = self.db.execute("SELECT id, header, text, sha256, embedded FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        kept: dict[str, bytes] = {}
        has_vec = self._has_vectors()
        for chunk_id, header, text, sha, embedded in rows:
            self.db.execute("INSERT INTO chunks_fts(chunks_fts, rowid, header, text) VALUES ('delete', ?, ?, ?)",
                            (chunk_id, header, text))
            if has_vec and embedded:
                row = self.db.execute("SELECT embedding FROM vec_chunks WHERE rowid = ?", (chunk_id,)).fetchone()
                if row:
                    kept[sha] = row[0]
                self.db.execute("DELETE FROM vec_chunks WHERE rowid = ?", (chunk_id,))
        self.db.execute("DELETE FROM idents WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
        self.db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        return kept

    def _delete_document(self, doc_id: int) -> None:
        self._delete_chunks(doc_id)
        self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def _store(self, source: str, rel: str, path: Path, data: bytes, stat: os.stat_result, existing) -> None:
        document = read_document(path)
        reuse: dict[str, bytes] = {}
        if existing:
            doc_id = existing[0]
            reuse = self._delete_chunks(doc_id)
            self.db.execute("UPDATE documents SET title = ?, sha256 = ?, size = ?, mtime_ns = ?, chunker = ? WHERE id = ?",
                            (document.title, _sha(data), stat.st_size, stat.st_mtime_ns, CONTENT_VERSION, doc_id))
        else:
            doc_id = self.db.execute(
                "INSERT INTO documents(source, path, title, sha256, size, mtime_ns, chunker) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source, rel, document.title, _sha(data), stat.st_size, stat.st_mtime_ns, CONTENT_VERSION)).lastrowid
        has_vec = self._has_vectors()
        for order, chunk in enumerate(document.chunks):
            sha = _sha(embed_input(chunk.header, chunk.text).encode())
            vector = reuse.get(sha) if has_vec else None
            chunk_id = self.db.execute(
                "INSERT INTO chunks(doc_id, ord, section, header, text, sha256, start_line, end_line, embedded) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, order, chunk.section, chunk.header, chunk.text, sha, chunk.start_line, chunk.end_line,
                 1 if vector else 0)).lastrowid
            self.db.execute("INSERT INTO chunks_fts(rowid, header, text) VALUES (?, ?, ?)", (chunk_id, chunk.header, chunk.text))
            if vector:
                self.db.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", (chunk_id, vector))
            in_header = extract(chunk.header)
            for token in in_header | extract(chunk.text):
                self.db.execute("INSERT OR IGNORE INTO idents(token, chunk_id, in_header) VALUES (?, ?, ?)",
                                (token, chunk_id, 1 if token in in_header else 0))

    def sync(self, name: str, progress: Callable[[str], None] | None = None) -> SyncReport:
        """Bring the stored chunks of a document set in line with its files."""
        row = self.db.execute("SELECT root FROM sources WHERE name = ?", (name,)).fetchone()
        if not row:
            raise IndexProblem(f"there is no document set named '{name}'")
        root = Path(row[0])
        if not root.exists():
            raise IndexProblem(f"{root} does not exist any more; `vigil docs remove {name}` forgets it")
        report = SyncReport()
        known = {path: (doc_id, sha, size, mtime, chunker) for doc_id, path, sha, size, mtime, chunker in self.db.execute(
            "SELECT id, path, sha256, size, mtime_ns, chunker FROM documents WHERE source = ?", (name,))}
        seen: set[str] = set()
        pending_writes = 0
        try:
            for path, rel in self._files(root):
                seen.add(rel)
                existing = known.get(rel)
                try:
                    stat = path.stat()
                    if existing and existing[2] == stat.st_size and existing[3] == stat.st_mtime_ns and existing[4] == CONTENT_VERSION:
                        report.unchanged += 1
                        continue
                    if stat.st_size > MAX_FILE_BYTES:
                        report.skipped.append((rel, f"larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"))
                        continue
                    data = path.read_bytes()
                    if existing and existing[1] == _sha(data) and existing[4] == CONTENT_VERSION:
                        self.db.execute("UPDATE documents SET size = ?, mtime_ns = ? WHERE id = ?",
                                        (stat.st_size, stat.st_mtime_ns, existing[0]))
                        report.unchanged += 1
                        continue
                    self.db.execute("SAVEPOINT file")
                    try:
                        self._store(name, rel, path, data, stat, existing)
                    except BaseException:
                        self.db.execute("ROLLBACK TO file")
                        self.db.execute("RELEASE file")
                        raise
                    self.db.execute("RELEASE file")
                except (OSError, ValueError, RecursionError, sqlite3.DataError) as problem:
                    report.skipped.append((rel, str(problem) or type(problem).__name__))
                    continue
                except Exception as problem:            # noqa: BLE001 - a parser failure skips one file, not the run
                    if isinstance(problem, sqlite3.DatabaseError) and not isinstance(problem, sqlite3.DataError):
                        raise
                    report.skipped.append((rel, f"{type(problem).__name__}: {problem}"))
                    continue
                if existing:
                    report.changed += 1
                else:
                    report.added += 1
                pending_writes += 1
                if progress:
                    progress(rel)
                if pending_writes >= COMMIT_EVERY:
                    self.db.commit()
                    pending_writes = 0
            for rel, (doc_id, *_rest) in known.items():
                if rel not in seen:
                    self._delete_document(doc_id)
                    report.removed += 1
            self.db.commit()
            if report.changed or report.removed:
                self._give_back_space()
        except BaseException:
            self.db.rollback()
            raise
        return report

    def pending(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks WHERE embedded = 0").fetchone()[0]

    def embed_pending(self, embedder: Embedder, progress: Callable[[int, int], None] | None = None,
                      batch: int = 64) -> int:
        """Embed every chunk that has no vector. Vectors of another model are dropped first. Raises EmbedError."""
        if self.model is not None and self.model != embedder.model:
            self._drop_vectors()
        total = self.pending()
        done = 0
        while True:
            rows = self.db.execute("SELECT id, header, text FROM chunks WHERE embedded = 0 ORDER BY id LIMIT ?",
                                   (batch,)).fetchall()
            if not rows:
                break
            vectors = embedder.embed_documents([embed_input(h, t) for _, h, t in rows])
            dim = len(vectors[0])
            if not self._has_vectors():
                self.db.execute(f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{dim}] distance_metric=cosine)")
                self._set_meta("embed_dim", str(dim))
                self._set_meta("embed_model", embedder.model)
            elif dim != self.dim:
                raise EmbedError(f"the embedding server returns vectors of {dim} numbers, the index holds {self.dim}; "
                                 "is it another model? Set embed_model to its name and run `vigil docs reindex`")
            with self.db:
                for (chunk_id, _, _), vector in zip(rows, vectors):
                    self.db.execute("INSERT OR REPLACE INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                                    (chunk_id, sqlite_vec.serialize_float32(vector)))
                    self.db.execute("UPDATE chunks SET embedded = 1 WHERE id = ?", (chunk_id,))
            done += len(rows)
            if progress:
                progress(done, total)
        return done

    def _drop_vectors(self) -> None:
        with self.db:
            self.db.execute("DROP TABLE IF EXISTS vec_chunks")
            self.db.execute("UPDATE chunks SET embedded = 0")
            self.db.execute("DELETE FROM meta WHERE key IN ('embed_model', 'embed_dim')")

    # ------------------------------------------------------------ search channels

    def chunk_count(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    @staticmethod
    def _fts_query(query: str) -> str:
        """Every word as a quoted term, OR-ed; identifiers with punctuation also as a phrase ("t1003 001")."""
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOP]
        terms = list(dict.fromkeys(words))[:32]
        phrases = [" ".join(re.findall(r"\w+", token)) for token in extract(query) if len(re.findall(r"\w+", token)) > 1]
        return " OR ".join([f'"{t}"' for t in terms] + [f'"{p}"' for p in dict.fromkeys(phrases)])

    def keyword(self, query: str, n: int = CANDIDATES, among: list[int] | None = None) -> list[int]:
        match = self._fts_query(query)
        if not match:
            return []
        restrict = f" AND rowid IN ({','.join('?' * len(among))})" if among else ""
        try:
            rows = self.db.execute(f"SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?{restrict} "
                                   "ORDER BY bm25(chunks_fts, 2.0, 1.0) LIMIT ?", [match, *(among or []), n]).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def identifiers(self, query: str, n: int = CANDIDATES) -> list[int]:
        candidates = extract(query) | {w.strip(".,;:!?()[]{}'\"`").lower() for w in query.split()}
        candidates = {c for c in candidates if len(c) >= 3}
        if not candidates:
            return []
        marks = ",".join("?" * len(candidates))
        df = {token: count for token, count in self.db.execute(
            f"SELECT token, count(*) FROM idents WHERE token IN ({marks}) GROUP BY token", list(candidates))
            if count <= MAX_IDENT_CHUNKS}
        if not df:
            return []
        total = max(self.chunk_count(), 1)
        scores: dict[int, float] = {}
        for token, count in df.items():
            weight = math.log(1 + total / count)
            for chunk_id, in_header in self.db.execute(
                    "SELECT chunk_id, in_header FROM idents WHERE token = ? LIMIT 5000", (token,)):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight * (2.0 if in_header else 1.0)
        # Chunks with the same identifiers tie; the other words of the query decide between them.
        order = {chunk_id: i for i, chunk_id in enumerate(self.keyword(query, n=len(scores), among=list(scores)))}
        ranked = sorted(scores.items(), key=lambda item: (-item[1], order.get(item[0], len(order)), item[0]))
        return [chunk_id for chunk_id, _ in ranked[:n]]

    def vector(self, vector: list[float], n: int = CANDIDATES) -> list[int]:
        if not self._has_vectors():
            return []
        rows = self.db.execute("SELECT rowid FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                               (sqlite_vec.serialize_float32(vector), n)).fetchall()
        return [r[0] for r in rows]

    def hits(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.db.execute(f"""
            SELECT c.id, d.source, d.path, d.title, c.section, c.header, c.text, c.start_line, c.end_line
            FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE c.id IN ({marks})""", ids).fetchall()
        return {row[0]: Hit(*row) for row in rows}


MODES = ("hybrid", "vector", "keyword", "ident", "lexical")


def latin_share(query: str) -> float:
    """Share of the query's words written in ASCII. Keyword search cannot match Russian words against English text."""
    words = re.findall(r"\w+", query)
    return sum(w.isascii() for w in words) / len(words) if words else 1.0


def fuse(rankings: dict[str, list[int]], k: int = RRF_K, weights: dict[str, float] | None = None
         ) -> list[tuple[int, float, dict[str, int]]]:
    """Reciprocal rank fusion: score = sum over channels of weight / (k + rank); weights default to 1."""
    scores: dict[int, float] = {}
    seen_in: dict[int, dict[str, int]] = {}
    for channel, ids in rankings.items():
        weight = (weights or {}).get(channel, 1.0)
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
            seen_in.setdefault(chunk_id, {})[channel] = rank
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(chunk_id, score, seen_in[chunk_id]) for chunk_id, score in ordered]


def search(index: Index | None, query: str, k: int, embedder: Embedder | None, mode: str = "hybrid") -> SearchResult:
    """Search the index. Problems of the embedding server become notes; the other channels still answer."""
    if index is None or index.chunk_count() == 0:
        return SearchResult(empty=True)
    result = SearchResult()
    rankings: dict[str, list[int]] = {}
    if mode in ("hybrid", "vector") and embedder is not None:
        if index.model is not None and index.model != embedder.model:
            result.notes.append(f"the stored vectors come from the model {index.model}, the setting embed_model is "
                                f"{embedder.model}; run `vigil docs reindex` to rebuild them. Keyword and identifier search only.")
        elif index.model is None:
            result.notes.append("no document has vectors yet (run `vigil docs reindex` while the embedding server is up). "
                                "Keyword and identifier search only.")
        else:
            try:
                rankings["vector"] = index.vector(embedder.embed_query(query))
            except EmbedError as problem:
                result.notes.append(f"the {str(problem)[0].lower()}{str(problem)[1:]}. These passages come from keyword and "
                                    "identifier search only.")
    if mode in ("hybrid", "keyword", "lexical"):
        rankings["keyword"] = index.keyword(query)
    if mode in ("hybrid", "ident", "lexical"):
        rankings["ident"] = index.identifiers(query)
    fused = fuse(rankings, weights={"keyword": latin_share(query)})[:k]
    found = index.hits([chunk_id for chunk_id, _, _ in fused])
    for chunk_id, score, channels in fused:
        hit = found.get(chunk_id)
        if hit:
            hit.score, hit.channels = score, channels
            result.hits.append(hit)
    return result
