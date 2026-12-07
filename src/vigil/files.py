"""The file tools' view of a folder: the framework's file system backend with the changes a long, unattended
session needs. Images, audio, video and PDFs are not loaded: the model reads text only, and their bytes would be
sent again with every later request. An edit changes only the text it replaces: the other bytes of the file stay as
they were, Windows line endings included. A write never opens a named pipe, socket or device (it would wait for a reader forever), and every
file operation runs in a thread that the program does not wait for when it ends, so one that never returns (a hung
network mount) cannot keep the program from exiting."""
import asyncio
import os
import stat
import threading
from functools import partial

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import (ASYNC_GREP_TIMEOUT, EditResult, GrepResult, ReadResult, WriteResult,
                                          _apply_grep_max_count)
from deepagents.backends.utils import _get_backend_read_file_type, perform_string_replacement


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


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


_KINDS = {"image": "an image", "audio": "audio", "video": "a video", ".pdf": "a PDF"}


class WorkspaceFiles(FilesystemBackend):
    """A FilesystemBackend in virtual mode (paths are relative to `root_dir`)."""

    def __init__(self, root_dir) -> None:
        super().__init__(root_dir=root_dir, virtual_mode=True)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        kind = _get_backend_read_file_type(file_path)
        if kind == "text":
            return super().read(file_path, offset, limit)
        try:
            size = os.stat(self._resolve_path(file_path)).st_size
        except (OSError, RuntimeError, ValueError):
            return super().read(file_path, offset, limit)          # not there, or not allowed: its own words
        what = _KINDS.get(kind) or _KINDS.get(os.path.splitext(file_path)[1].lower(), "a slide deck")
        return ReadResult(error=f"'{file_path}' is {what} ({_size(size)}), not text; it was not loaded, because this model "
                                "reads text only. Look at it with `run` instead (e.g. `file`, `strings`, or `pdftotext` "
                                "if installed).")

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
        return super().write(file_path, content)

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
                return EditResult(error=f"Error: File '{file_path}' not found")
            with os.fdopen(os.open(target, _READ_FLAGS), "rb") as handle:
                text = handle.read().decode("utf-8", "surrogateescape")
            old = old_string.replace("\r\n", "\n").replace("\r", "\n")
            new = new_string.replace("\r\n", "\n").replace("\r", "\n")
            tries = [(old.replace("\n", "\r\n"), new.replace("\n", "\r\n"))] if "\r\n" in text and "\n" in old else []
            for old, new in [*tries, (old, new)]:          # the file's CRLF first; LF parts of a mixed file next
                result = perform_string_replacement(text, old, new, replace_all)
                if not isinstance(result, str):
                    break
            if isinstance(result, str):
                return EditResult(error=result)
            changed, occurrences = result
            with os.fdopen(os.open(target, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW), "wb") as handle:
                handle.write(changed.encode("utf-8", "surrogateescape"))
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
