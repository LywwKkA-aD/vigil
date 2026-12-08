"""The file tools' view of a folder: the framework's file system backend with the changes a long, unattended
session needs. Images, audio, video and PDFs are not loaded: the model reads text only, and their bytes would be
sent again with every later request. Text that is not UTF-8 (raw bytes in an auth log) is read and found with
replacement characters instead of failing the whole file. An edit changes only the text it replaces: the other bytes of the file stay as
they were, Windows line endings included. A write never opens a named pipe, socket or device (it would wait for a reader forever), and every
file operation runs in a thread that the program does not wait for when it ends, so one that never returns (a hung
network mount) cannot keep the program from exiting."""
import asyncio
import errno
import os
import re
import stat
import tempfile
import threading
from functools import partial
from pathlib import Path

from deepagents.backends import FilesystemBackend
from deepagents.backends.filesystem import _resolve_ripgrep_path
from deepagents.backends.protocol import (ASYNC_GREP_TIMEOUT, EditResult, FileData, GrepResult, ReadResult, WriteResult,
                                          _apply_grep_max_count)
from deepagents.backends.utils import (_get_backend_read_file_type, check_empty_content, perform_string_replacement,
                                       slice_read_response)

from vigil.textsearch import ripgrep


# A larger file is not read whole by read_file or edit_file: its text would take several times its size in memory
# (a log of gigabytes would end the program), and only a window of 2000 lines is shown anyway.
MAX_TEXT_BYTES = 64 * 1024 * 1024
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK        # a pipe made after the check does not block


def _settle(future: asyncio.Future, result, error: BaseException | None) -> None:
    if future.done():                    # the caller was cancelled and has gone on
        return
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(result)


async def detached(fn, *args, **kwargs):
    """Run `fn` in a daemon thread and wait for it. Cancelling the wait abandons the thread; the interpreter does not
    join daemon threads at exit, unlike the default executor's."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def work() -> None:
        try:
            result, error = fn(*args, **kwargs), None
        except BaseException as problem:            # noqa: BLE001 - handed to the waiting coroutine
            result, error = None, problem
        try:
            loop.call_soon_threadsafe(_settle, future, result, error)
        except RuntimeError:                         # the loop is closed: nobody waits any more
            pass

    threading.Thread(target=work, name="vigil-file-tool", daemon=True).start()
    return await future


def _in_place(target: Path, data: bytes) -> None:
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW), "wb") as handle:
        handle.write(data)


def _replace(target: Path, data: bytes) -> None:
    """Make `data` the content of the existing file `target`. The bytes go into a new file beside it first, so a full
    disk leaves the old file whole. The new file then takes the old one's place with its mode, without a moment in
    which the file is half written. A file that would not be the same file afterwards (it has a second name, or it
    belongs to somebody else: a rename would cut the other name off and change the owner) is written in place
    instead, once the new file has shown that the bytes fit. So is a file in a folder where no new file can be made."""
    before = os.stat(target)
    if not os.access(target, os.W_OK):                  # a rename would replace a file the engineer made read-only
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
    try:
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".vigil-new", dir=target.parent)
    except PermissionError:
        return _in_place(target, data)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if before.st_nlink > 1 or before.st_uid != os.geteuid():
            os.unlink(temporary)                        # its space is free again for the write in place
            return _in_place(target, data)
        os.chmod(temporary, stat.S_IMODE(before.st_mode))
        try:
            os.replace(temporary, target)
        except PermissionError:                         # e.g. a sticky folder
            os.unlink(temporary)
            return _in_place(target, data)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _not_a_file(target: Path, file_path: str) -> str:
    """"Not found" only for what is not there: a folder read as a file must not look like a folder that is missing."""
    if not os.path.lexists(target):
        return f"File '{file_path}' not found"
    kind = "a folder (list it with ls)" if target.is_dir() else "a named pipe, socket or device"
    return f"'{file_path}' is not a regular file: it is {kind}"


class _TooLarge(OSError):
    def __str__(self) -> str:
        return self.strerror


def _read_bounded(target: Path) -> bytes:
    """The bytes of a regular file, or an OSError that says why not (too large to read whole: what to do instead)."""
    with os.fdopen(os.open(target, _READ_FLAGS), "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > MAX_TEXT_BYTES:
            raise _TooLarge(errno.EFBIG, f"the file is {_size(size)}, too large to read whole (the limit is "
                                       f"{_size(MAX_TEXT_BYTES)}); look at parts of it with `run`: grep -n, "
                                       f"sed -n '1000,1100p', head or tail")
        return handle.read(MAX_TEXT_BYTES + 1)


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


_KINDS = {"image": "an image", "audio": "audio", "video": "a video", ".pdf": "a PDF"}


class WorkspaceFiles(FilesystemBackend):
    """A FilesystemBackend in virtual mode (paths are relative to `root_dir`)."""

    def __init__(self, root_dir, journal=None) -> None:
        """`journal` (vigil.undo.Journal): told before and after every write, so that /undo can put files back."""
        super().__init__(root_dir=root_dir, virtual_mode=True)
        self._journal = journal

    def _note(self, when: str, target) -> None:
        if self._journal is not None:
            try:
                getattr(self._journal, when)(target)
            except Exception:  # noqa: BLE001 - keeping a copy for /undo must never cost the write itself
                pass

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        kind = _get_backend_read_file_type(file_path)
        if kind == "text":
            return self._read_text(file_path, offset, limit)
        try:
            size = os.stat(self._resolve_path(file_path)).st_size
        except (OSError, RuntimeError, ValueError):
            return super().read(file_path, offset, limit)          # not there, or not allowed: its own words
        what = _KINDS.get(kind) or _KINDS.get(os.path.splitext(file_path)[1].lower(), "a slide deck")
        return ReadResult(error=f"'{file_path}' is {what} ({_size(size)}), not text; it was not loaded, because this model "
                                "reads text only. Look at it with `run` instead (e.g. `file`, `strings`, or `pdftotext` "
                                "if installed).")

    def _read_text(self, file_path: str, offset: int, limit: int) -> ReadResult:
        try:
            target = self._resolve_path(file_path)
        except (OSError, RuntimeError) as problem:
            return ReadResult(error=f"Error reading file '{file_path}': {problem}")
        try:
            if not target.is_file():
                return ReadResult(error=_not_a_file(target, file_path))
            raw = _read_bounded(target)
        except OSError as problem:
            return ReadResult(error=f"Error reading file '{file_path}': {problem}")
        content = raw.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")   # as universal newlines
        empty = check_empty_content(content)
        if empty:
            return ReadResult(file_data=FileData(content=empty, encoding="utf-8"))
        return slice_read_response(FileData(content=content, encoding="utf-8"), offset, limit)

    def _ripgrep_search(self, pattern: str, base_full: Path, include_glob: str | None, max_count: int | None = None):
        rg = _resolve_ripgrep_path()
        if rg is None:
            return None, False
        root = base_full.resolve()

        def virtual(found: Path) -> str | None:
            path = found if found.is_absolute() else base_full / found
            try:
                path.resolve().relative_to(root)                  # a link that leads out of the search is left out
                shown = self._to_virtual_path(path)
            except (ValueError, OSError, RuntimeError):
                return None
            return shown.encode("utf-8", "surrogateescape").decode("utf-8", "replace")

        return ripgrep(rg, pattern, base_full, include_glob, max_count, virtual)

    def write(self, file_path: str, content: str) -> WriteResult:
        try:
            target = self._resolve_path(file_path)
            mode = os.lstat(target).st_mode
        except FileNotFoundError:
            mode = None
        except (OSError, RuntimeError, ValueError):
            return super().write(file_path, content)          # reports the problem in its own words
        if mode is not None and not stat.S_ISREG(mode) and not stat.S_ISLNK(mode):
            return WriteResult(error=f"Error writing file '{file_path}': it is not a regular file (a named pipe, socket, "
                                     "device or directory); nothing was written")
        if stat.S_ISLNK(mode or 0):
            return super().write(file_path, content)          # a link is refused there in its own words
        self._note("before", target)
        if mode is None:
            result = super().write(file_path, content)        # a new file
            if not result.error:
                self._note("after", target)
            return result
        try:
            _replace(target, content.encode("utf-8"))
        except (OSError, UnicodeEncodeError) as problem:
            return WriteResult(error=f"Error writing file '{file_path}': {problem}")
        self._note("after", target)
        return WriteResult(path=file_path)

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        """The framework's edit read the file with universal newlines and wrote it back with LF only, so a one-line
        edit turned every CRLF of the file into LF. Here the file's bytes are kept: the texts are matched with the
        file's own line endings, and bytes that are not UTF-8 are written back unchanged."""
        try:
            target = self._resolve_path(file_path)
        except (OSError, RuntimeError) as problem:
            return EditResult(error=f"Error editing file '{file_path}': {problem}")
        try:
            if not target.is_file():
                return EditResult(error="Error: " + _not_a_file(target, file_path))
            text = _read_bounded(target).decode("utf-8", "surrogateescape")
            old = old_string.replace("\r\n", "\n").replace("\r", "\n")
            new = new_string.replace("\r\n", "\n").replace("\r", "\n")
            windows = "\r\n" in text and text.count("\n") == text.count("\r\n")      # every line ends in CRLF
            crlf = "\r\n" in text and "\n" in old or windows and "\n" in new
            tries = [(old.replace("\n", "\r\n"), new.replace("\n", "\r\n"))] if crlf else []
            lone = re.search(r"\r(?!\n)", text) is not None                       # a line that ends in CR only
            mac = lone and "\n" not in text                                         # every line ends in CR only
            if lone and "\n" in old or mac and "\n" in new:
                tries.append((old.replace("\n", "\r"), new.replace("\n", "\r")))
            for old, new in [*tries, (old, new)]:          # the file's CRLF, then its CR; LF parts of a mixed file last
                result = perform_string_replacement(text, old, new, replace_all)
                if not isinstance(result, str):
                    break
            if isinstance(result, str):
                return EditResult(error=result)
            changed, occurrences = result
            if os.path.islink(target):                    # replaced since it was read: not followed
                return EditResult(error=f"Error editing file '{file_path}': it is a link")
            self._note("before", target)
            _replace(target, changed.encode("utf-8", "surrogateescape"))
            self._note("after", target)
            return EditResult(path=file_path, occurrences=int(occurrences))
        except (OSError, UnicodeError) as problem:
            return EditResult(error=f"Error editing file '{file_path}': {problem}")

    # The framework runs these in the event loop's default executor, whose threads the program waits for at exit.
    async def als(self, path):
        return await detached(self.ls, path)

    async def aread(self, file_path, offset=0, limit=2000):
        return await detached(self.read, file_path, offset, limit)

    async def awrite(self, file_path, content):
        return await detached(self.write, file_path, content)

    async def aedit(self, file_path, old_string, new_string, replace_all=False):
        return await detached(self.edit, file_path, old_string, new_string, replace_all)

    async def aglob(self, pattern, path=None):
        return await detached(self.glob, pattern, path)

    async def agrep(self, pattern, path=None, glob=None, *, max_count=None, context_lines=0):
        try:
            result = await asyncio.wait_for(detached(partial(self.grep, pattern, path, glob, max_count=max_count,
                                                             context_lines=context_lines)), ASYNC_GREP_TIMEOUT)
        except TimeoutError:
            return GrepResult(error=f"Error: grep timed out after {ASYNC_GREP_TIMEOUT}s. Try a more specific pattern "
                                    "or a narrower path.")
        return _apply_grep_max_count(result, max_count)
