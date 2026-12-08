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
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

CAP = 20 * 1024 * 1024          # a larger file is not copied: the undo says so and leaves it as it is
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


@dataclass(frozen=True)
class Step:
    """What an undo does with one file. `copy`: where the content from before the request is kept, when it is."""
    path: str                   # relative to the workspace
    action: str                 # "restore" | "delete" | "skip"
    reason: str = ""
    copy: Path | None = None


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


class Journal:
    def __init__(self, folder: Path, workspace: Path) -> None:
        self._folder, self._workspace = Path(folder), Path(workspace).resolve()
        self._lock = threading.Lock()
        self._records: list[tuple[Path, dict]] = []             # (folder of the record, its manifest), oldest first
        try:
            found = sorted(p for p in self._folder.iterdir() if p.is_dir())
        except OSError:
            found = []
        for path in found:
            try:
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(manifest, dict) and isinstance(manifest.get("files"), list):
                self._records.append((path, manifest))

    # ---- recording, called by the file tools

    def begin(self, request: str, replaces: str | None = None) -> None:
        """A new request starts. `replaces`: the request it is asked again for (/retry): the files keep the state
        from before the first attempt."""
        with self._lock:
            if replaces is not None:
                for path, manifest in reversed(self._records):
                    if manifest.get("request") == replaces and manifest.get("status") == "open":
                        manifest["request"] = request
                        self._save(path, manifest)
                        return
            path = self._folder / f"{len(self._records) + 1:06d}"
            manifest = {"request": request, "status": "open", "files": []}
            try:
                for private in (self._folder.parent, self._folder, path, path / "files"):
                    private.mkdir(parents=True, exist_ok=True)
                    os.chmod(private, 0o700)
            except OSError:
                return                                          # no journal for this request: nothing is restorable
            self._records.append((path, manifest))
            self._save(path, manifest)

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
                entry["kind"] = "absent"
            except OSError:
                entry.update(kind="unkept", why="no copy could be kept")
            else:
                entry.update(self._keep(target, mode, path / "files" / str(len(manifest["files"]))))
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

    # ---- undoing

    def plan(self, request: str) -> list[Step]:
        """What an undo of this request would do with each file its file tools changed."""
        with self._lock:
            found = self._open(request)
            return self._plan(*found) if found else []

    def apply(self, request: str) -> list[Step]:
        """Put back what may be put back. Each file on its own: one that fails is reported and the others still go."""
        from vigil.files import _replace
        with self._lock:
            found = self._open(request)
            if found is None:
                return []
            path, manifest = found
            done = []
            for step in self._plan(path, manifest):
                target = self._workspace / step.path
                try:
                    if step.action == "restore":
                        entry = next(e for e in manifest["files"] if e["path"] == step.path)
                        _replace(target, step.copy.read_bytes())
                        os.chmod(target, entry["mode"])
                    elif step.action == "delete":
                        os.unlink(target)
                except OSError as problem:
                    verb = "put back" if step.action == "restore" else "removed"
                    step = Step(step.path, "skip", f"could not be {verb}: {problem.strerror or problem}", step.copy)
                done.append(step)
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

    def _current(self, target: Path) -> tuple[Path, dict, str] | None:
        """The record of the request that is running (the last one begun), and the file's name in it."""
        if not self._records or self._records[-1][1].get("status") != "open":
            return None
        try:
            name = Path(target).relative_to(self._workspace).as_posix()
        except ValueError:
            return None
        return (*self._records[-1], name)

    def _keep(self, target: Path, mode: int, blob: Path) -> dict:
        if not stat.S_ISREG(mode):
            return {"kind": "unkept", "why": "it was not a regular file"}
        try:
            with os.fdopen(os.open(target, _READ), "rb") as handle:
                if os.fstat(handle.fileno()).st_size > CAP:
                    return {"kind": "unkept", "why": f"too large to keep a copy (over {CAP // (1024 * 1024)} MB)"}
                data = handle.read(CAP + 1)
            with os.fdopen(os.open(blob, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(data)
        except OSError:
            try:
                os.unlink(blob)
            except OSError:
                pass
            return {"kind": "unkept", "why": "no copy could be kept"}
        return {"kind": "file", "sha256": hashlib.sha256(data).hexdigest(), "mode": stat.S_IMODE(mode), "copy": blob.name}

    def _plan(self, path: Path, manifest: dict) -> list[Step]:
        steps = []
        for entry in manifest["files"]:
            kind, after, name = entry.get("kind"), entry.get("after"), entry["path"]
            if not after or (kind == "file" and entry.get("sha256") == after):
                continue                                        # never written, or written back as it was
            copy = path / "files" / entry["copy"] if kind == "file" else None
            now = _fingerprint(self._workspace / name)
            if kind == "absent" and now == "":
                continue                                        # made and removed again: as before the request
            if kind == "unkept":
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

    def _save(self, path: Path, manifest: dict) -> None:
        temporary = path / "manifest.json.new"
        try:
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            os.replace(temporary, path / "manifest.json")
        except OSError:
            pass                                                # the record lives on in memory for this process
