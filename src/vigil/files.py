"""The file tools' view of a folder: the framework's file system backend with the changes a long, unattended
session needs. A write never opens a named pipe, socket or device (it would wait for a reader forever), and every
file operation runs in a thread that the program does not wait for when it ends, so one that never returns (a hung
network mount) cannot keep the program from exiting."""
import asyncio
import os
import stat
import threading
from functools import partial

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import ASYNC_GREP_TIMEOUT, GrepResult, WriteResult, _apply_grep_max_count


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


class WorkspaceFiles(FilesystemBackend):
    """A FilesystemBackend in virtual mode (paths are relative to `root_dir`)."""

    def __init__(self, root_dir) -> None:
        super().__init__(root_dir=root_dir, virtual_mode=True)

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
