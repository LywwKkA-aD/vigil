"""What /undo needs to put files back: for every request, the content each file had before the model's file tools
first changed it, and a fingerprint of what the model's last write left.

A file is put back only while it is exactly what the model left: anything changed afterwards (by the engineer, by a
command, by another program) is left alone and the kept copy is named instead, so an undo can never cost work that
was done since. Only write_file and edit_file are recorded: what commands change is not seen and not undone.

The journal lives under the state directory, outside the workspace and outside the folder the model reads as
/.vigil/. One folder per request: manifest.json and the copies. Keeping it must never cost a write: when the journal
cannot be written (a full disk), the file tool goes on and that file is simply not restorable."""
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path

CAP = 20 * 1024 * 1024          # a larger file is not copied: the undo says so and leaves it as it is
MANIFEST_CAP = 16 * 1024 * 1024  # a larger manifest is not one this journal wrote: it is not read
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_HEX = re.compile(r"[0-9a-f]{64}")
_NUMBER = re.compile(r"[0-9]{1,9}")


@dataclass(frozen=True)
class Step:
    """What an undo does with one file. `copy`: where the content from before the request is kept, when it is."""
    path: str                   # relative to the workspace
    action: str                 # "restore" | "delete" | "skip"
    reason: str = ""
    copy: Path | None = None


@dataclass(frozen=True)
class Change:
    """What a request's file tools did to one file, for /diff. `before`: its content before the request (None: it
    did not exist, or no copy could be kept). `now`: its content at this moment (None: it is gone, or cannot be
    read as a plain file)."""
    path: str                   # relative to the workspace
    kind: str                   # "changed" | "made" | "unkept"
    before: bytes | None
    now: bytes | None
    note: str = ""


def _fingerprint(target: Path) -> str | None:
    """sha256 of a regular file's bytes; "" for a missing file; None for anything else (a link, a folder, unreadable)."""
    try:
        with os.fdopen(os.open(target, _READ), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            digest = hashlib.sha256()
            while block := handle.read(1024 * 1024):
                digest.update(block)
            return digest.hexdigest()
    except FileNotFoundError:
        return ""
    except OSError:
        return None


def _name_ok(name) -> bool:
    """A path relative to the workspace, without a way out of it and outside what the file tools refuse."""
    if not isinstance(name, str) or not name or name.startswith("/") or "\x00" in name:
        return False
    parts = name.split("/")
    return not any(p in ("", ".", "..") or p == ".git" or p.startswith(".env") for p in parts)


def _entry_ok(entry) -> bool:
    if not isinstance(entry, dict) or not _name_ok(entry.get("path")):
        return False
    after, kind = entry.get("after"), entry.get("kind")
    if after is not None and not (isinstance(after, str) and _HEX.fullmatch(after)):
        return False
    made = entry.get("made", [])
    if not isinstance(made, list) or not all(_name_ok(d) and entry["path"].startswith(d + "/") for d in made):
        return False
    if kind == "file":
        mode, copy, digest = entry.get("mode"), entry.get("copy"), entry.get("sha256")
        return (type(mode) is int and 0 <= mode <= 0o7777 and isinstance(copy, str) and bool(_NUMBER.fullmatch(copy))
                and isinstance(digest, str) and bool(_HEX.fullmatch(digest)))
    return kind == "absent" or kind == "unkept" and isinstance(entry.get("why", ""), str)


def _manifest_ok(manifest) -> bool:
    """A manifest as this journal writes it. Anything else (damaged, half written, written by somebody else) makes
    the whole request offer nothing."""
    if not (isinstance(manifest, dict) and isinstance(manifest.get("request"), str)
            and manifest.get("status") in ("open", "undone") and isinstance(manifest.get("files"), list)):
        return False
    files = manifest["files"]
    return all(_entry_ok(e) for e in files) and len({e["path"] for e in files}) == len(files)


def _read_manifest(path: Path):
    try:
        with os.fdopen(os.open(path / "manifest.json", _READ), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            raw = handle.read(MANIFEST_CAP + 1)
        return json.loads(raw) if len(raw) <= MANIFEST_CAP else None
    except (OSError, ValueError, RecursionError):
        return None


class _Damaged(OSError):
    pass


def _read_copy(copy: Path, digest: str) -> bytes:
    """The kept bytes, only when they are the bytes that were kept (a copy cut short by a crash is not put back)."""
    with os.fdopen(os.open(copy, _READ), "rb") as handle:
        data = handle.read(CAP + 1)
    if hashlib.sha256(data).hexdigest() != digest:
        raise _Damaged("the kept copy of its earlier version is damaged")
    return data


def _newest(folder: Path) -> float:
    """When the folder or anything in it last changed. Links are not followed."""
    newest = folder.lstat().st_mtime
    for root, folders, files in os.walk(folder):
        for name in (*folders, *files):
            try:
                newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime)
            except OSError:
                pass
    return newest


def prune(root: Path, keep: str, days: int) -> int:
    """Removes the copies of every session in which nothing changed for more than `days` days, except the session
    `keep` (the one that is open). 0 days: nothing is removed. A link is neither followed nor removed. Returns how
    many sessions lost their copies; a session without copies can still be continued, its /undo then takes back the
    conversation only."""
    if days <= 0:
        return 0
    limit, removed = time.time() - days * 86400, 0
    try:
        entries = list(os.scandir(root))
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.name == keep or not entry.is_dir(follow_symlinks=False) or _newest(Path(entry.path)) >= limit:
                continue
            shutil.rmtree(entry.path)
            removed += 1
        except OSError:
            continue
    return removed


class Journal:
    def __init__(self, folder: Path, workspace: Path) -> None:
        self._folder, self._workspace = Path(folder), Path(workspace).resolve()
        self._lock = threading.Lock()
        # (folder of the record, its manifest), oldest first; the folder is None when it could not be made
        self._records: list[tuple[Path | None, dict]] = []
        try:
            found = sorted((e.name, Path(e.path)) for e in os.scandir(self._folder)
                           if _NUMBER.fullmatch(e.name) and e.is_dir(follow_symlinks=False))
        except OSError:
            found = []
        self._next = max((int(name) for name, _ in found), default=0) + 1
        for _, path in found:
            manifest = _read_manifest(path)
            if _manifest_ok(manifest):
                self._records.append((path, manifest))

    @property
    def name(self) -> str:
        """The name of this session's folder among the sessions' copies."""
        return self._folder.name

    # ---- recording, called by the file tools

    def begin(self, request: str, replaces: str | None = None) -> None:
        """A new request starts. `replaces`: the request it is asked again for (/retry): the files keep the state
        from before the first attempt."""
        with self._lock:
            if replaces is not None:
                index = next((i for i in range(len(self._records) - 1, -1, -1)
                              if self._records[i][1]["request"] == replaces and self._records[i][1]["status"] == "open"), None)
                if index is not None:                           # it becomes the running request's record again
                    path, manifest = self._records.pop(index)
                    self._records.append((path, manifest))
                    manifest["request"] = request
                    self._save(path, manifest)
                    return
            manifest = {"request": request, "status": "open", "files": []}
            # Without a folder (a full disk) the request still gets its record in memory: its writes are not taken
            # for the request before it, and an undo says that no copy could be kept.
            self._records.append((self._make(), manifest))
            self._save(*self._records[-1])

    def _make(self) -> Path | None:
        """A new folder for a record, never one that is there already (a record that could not be read, another
        vigil on the same session)."""
        try:
            for private in (self._folder.parent, self._folder):
                private.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(private, 0o700)
            for _ in range(1000):
                path, self._next = self._folder / f"{self._next:06d}", self._next + 1
                try:
                    path.mkdir(mode=0o700)
                except FileExistsError:
                    continue
                (path / "files").mkdir(mode=0o700)
                os.chmod(path, 0o700)
                os.chmod(path / "files", 0o700)
                return path
        except OSError:
            pass
        return None

    def before(self, target: Path) -> None:
        """Called before a file tool writes `target`: the first time in a request, keep what is there now."""
        with self._lock:
            found = self._current(target)
            if found is None:
                return
            path, manifest, name = found
            if any(entry["path"] == name for entry in manifest["files"]):
                return
            entry: dict = {"path": name, "after": None}
            try:
                mode = os.lstat(target).st_mode
            except FileNotFoundError:
                entry.update(kind="absent", made=self._missing(name))
            except OSError:
                entry.update(kind="unkept", why="no copy could be kept")
            else:
                entry.update(self._keep(target, mode, path and path / "files" / str(len(manifest["files"]))))
            manifest["files"].append(entry)
            self._save(path, manifest)

    def after(self, target: Path) -> None:
        """Called after a file tool wrote `target`: remember what it left."""
        with self._lock:
            found = self._current(target)
            if found is None:
                return
            path, manifest, name = found
            for entry in manifest["files"]:
                if entry["path"] == name:
                    entry["after"] = _fingerprint(target) or None
                    self._save(path, manifest)
                    break

    # ---- undoing

    def plan(self, request: str) -> list[Step]:
        """What an undo of this request would do with each file its file tools changed."""
        with self._lock:
            found = self._open(request)
            return self._plan(*found) if found else []

    def changes(self, request: str) -> list[Change]:
        """What this request's file tools changed, file by file: nothing is written or put back."""
        with self._lock:
            found = self._open(request)
            if not found:
                return []
            path, manifest = found
            out = []
            for entry in manifest["files"]:
                kind, after, name = entry.get("kind"), entry.get("after"), entry["path"]
                if not after or (kind == "file" and entry.get("sha256") == after):
                    continue                                    # never written, or written back as it was
                now, note = None, ""
                if not self._plain(name):
                    note = "a folder on its path is a link now"
                else:
                    seen = _fingerprint(self._workspace / name)
                    if kind == "absent" and seen == "":
                        continue                                # made and removed again: as before the request
                    if seen is None:
                        note = "it is a link or not a regular file now"
                    elif seen == "":
                        note = "removed after the model's last edit"
                    else:
                        try:
                            with os.fdopen(os.open(self._workspace / name, _READ), "rb") as handle:
                                now = handle.read(CAP + 1)[:CAP]
                        except OSError:
                            note = "it cannot be read now"
                        if now is not None and seen != after:
                            note = "changed after the model's last edit"
                before = None
                if kind == "file" and path is not None:
                    try:
                        before = _read_copy(path / "files" / entry["copy"], entry["sha256"])
                    except OSError:
                        kind, note = "unkept", "the kept copy cannot be read"
                elif kind != "absent":
                    kind, note = "unkept", entry.get("why", "no copy could be kept")
                out.append(Change(name, {"file": "changed", "absent": "made"}.get(kind, "unkept"), before, now, note))
            return out

    def apply(self, request: str) -> list[Step]:
        """Put back what may be put back. Each file on its own: one that fails is reported and the others still go."""
        from vigil.files import _replace
        with self._lock:
            found = self._open(request)
            if found is None:
                return []
            path, manifest = found
            done, made = [], set()
            for step in self._plan(path, manifest):
                target = self._workspace / step.path
                entry = next(e for e in manifest["files"] if e["path"] == step.path)
                try:
                    if step.action == "restore":
                        _replace(target, _read_copy(step.copy, entry["sha256"]))
                        os.chmod(target, entry["mode"])
                    elif step.action == "delete":
                        os.unlink(target)
                        made.update(entry.get("made", []))
                except _Damaged as problem:
                    step = Step(step.path, "skip", f"{problem}; it was left as it is")
                except OSError as problem:
                    verb = "put back" if step.action == "restore" else "removed"
                    step = Step(step.path, "skip", f"could not be {verb}: {problem.strerror or problem}", step.copy)
                done.append(step)
            self._tidy(made)
            manifest["status"] = "undone"
            self._save(path, manifest)
            return done

    def close(self, request: str) -> None:
        """The request left the conversation and its files stay as they are: nothing is offered for it again."""
        with self._lock:
            found = self._open(request)
            if found:
                found[1]["status"] = "undone"
                self._save(*found)

    # ---- inside

    def _open(self, request: str) -> tuple[Path, dict] | None:
        for path, manifest in reversed(self._records):
            if manifest.get("request") == request and manifest.get("status") == "open":
                return path, manifest
        return None

    def _plain(self, name: str) -> bool:
        """No folder on the way to the file is a link (now): the file is where the model wrote it, not somewhere a
        link leads (a .git folder, a folder outside the workspace)."""
        return self._real((self._workspace / name).parent)

    @staticmethod
    def _real(folder: Path) -> bool:
        try:
            return os.path.realpath(folder) == str(folder)
        except (OSError, ValueError):
            return False

    def _missing(self, name: str) -> list[str]:
        """The folders on the way to a new file that are not there yet (the write makes them), deepest first."""
        missing, folder = [], Path(name).parent
        while folder != Path(".") and not os.path.lexists(self._workspace / folder):
            missing.append(folder.as_posix())
            folder = folder.parent
        return missing

    def _tidy(self, made: set[str]) -> None:
        """The folders the request made for the files it made and that were removed, once they are empty again,
        deepest first; one with anything in it stays."""
        for folder in sorted(made, key=lambda name: name.count("/"), reverse=True):
            if self._real(self._workspace / folder):
                try:
                    os.rmdir(self._workspace / folder)
                except OSError:
                    pass

    def _current(self, target: Path) -> tuple[Path | None, dict, str] | None:
        """The record of the request that is running (the last one begun), and the file's name in it."""
        if not self._records or self._records[-1][1].get("status") != "open":
            return None
        try:
            name = Path(target).relative_to(self._workspace).as_posix()
        except ValueError:
            return None
        return (*self._records[-1], name)

    def _keep(self, target: Path, mode: int, blob: Path | None) -> dict:
        if not stat.S_ISREG(mode):
            return {"kind": "unkept", "why": "it was not a regular file"}
        unkept = {"kind": "unkept", "why": "no copy could be kept"}
        try:
            with os.fdopen(os.open(target, _READ), "rb") as handle:
                if os.fstat(handle.fileno()).st_size > CAP:
                    return {"kind": "unkept", "why": f"too large to keep a copy (over {CAP // (1024 * 1024)} MB)"}
                data = handle.read(CAP + 1)
            if blob is None:
                return unkept
            fd = os.open(blob, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except OSError:
            return unkept                                       # a copy already there is not ours to remove
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
        except OSError:
            try:
                os.unlink(blob)
            except OSError:
                pass
            return unkept
        return {"kind": "file", "sha256": hashlib.sha256(data).hexdigest(), "mode": stat.S_IMODE(mode), "copy": blob.name}

    def _plan(self, path: Path, manifest: dict) -> list[Step]:
        steps = []
        for entry in manifest["files"]:
            kind, after, name = entry.get("kind"), entry.get("after"), entry["path"]
            if not after or (kind == "file" and entry.get("sha256") == after):
                continue                                        # never written, or written back as it was
            copy = path / "files" / entry["copy"] if kind == "file" and path is not None else None
            if not self._plain(name):
                steps.append(Step(name, "skip", "a folder on its path is a link now", copy))
                continue
            now = _fingerprint(self._workspace / name)
            if kind == "absent" and now == "":
                continue                                        # made and removed again: as before the request
            if kind == "unkept" or kind == "file" and copy is None:
                steps.append(Step(name, "skip", entry.get("why", "no copy could be kept")))
            elif now is None:
                steps.append(Step(name, "skip", "it is a link or not a regular file now", copy))
            elif now == "":
                steps.append(Step(name, "skip", "removed after the model's last edit", copy))
            elif now != after:
                steps.append(Step(name, "skip", "changed after the model's last edit", copy))
            else:
                steps.append(Step(name, "restore" if kind == "file" else "delete", "", copy))
        return steps

    def _save(self, path: Path | None, manifest: dict) -> None:
        if path is None:
            return
        temporary = path / "manifest.json.new"
        try:
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            os.replace(temporary, path / "manifest.json")
        except OSError:
            pass                                                # the record lives on in memory for this process
