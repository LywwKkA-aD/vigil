"""The grep tool's search: ripgrep's plain output read as bytes. The framework parsed `rg --json`, which leaves a line
that is not UTF-8 empty and drops files whose names are not UTF-8; here such bytes are shown as replacement
characters. A matching line longer than MAX_COLUMNS bytes is cut there by ripgrep itself (a minified JSON or bundle
is one line of megabytes; with --json each of its matches became a Python object, 650 MB for a 9 MB file)."""
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from deepagents.backends.protocol import DEFAULT_GREP_TIMEOUT

MAX_COLUMNS = 1000
Results = dict[str, list[tuple[int, str]]]


def ripgrep(rg: str, pattern: str, base: Path, include_glob: str | None, max_count: int | None,
            virtual: Callable[[Path], str | None]) -> tuple[Results | None, bool]:
    """Literal search under `base`: ({virtual path: [(line number, text)]}, truncated), or (None, False) when ripgrep
    failed and the caller should search another way. `virtual` names a found file as the model sees it, or None to
    leave it out."""
    argv = [rg, "--no-config", "--fixed-strings", "--null", "--with-filename", "--line-number", "--no-heading",
            "--color", "never", "--max-columns", str(MAX_COLUMNS), "--max-columns-preview"]
    if max_count is not None:
        argv += ["--max-count", str(max_count + 1)]       # per file; one more than the cap shows that more exist
    if include_glob:
        argv += ["--glob", include_glob]
    directory = base.is_dir()
    argv += ["--", pattern, "." if directory else str(base)]   # from inside, so that globs with folders match
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   cwd=str(base) if directory else None)
    except (OSError, ValueError):                         # ValueError: a NUL in the pattern; the caller searches itself
        return None, False
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        process.kill()

    timer = threading.Timer(DEFAULT_GREP_TIMEOUT, stop)
    timer.start()
    results: Results = {}
    total, truncated = 0, False
    try:
        for line in process.stdout:
            name, found, rest = line.partition(b"\0")
            number, found_number, text = rest.partition(b":")
            if not (found and found_number and number.isdigit()):
                continue                                  # not a match line ("binary file matches", …)
            path = virtual(Path(name.decode("utf-8", "surrogateescape")))
            if path is None:
                continue
            if max_count is not None and total >= max_count:
                truncated = True
                process.terminate()
                break
            text = text.rstrip(b"\n").removesuffix(b"\r").decode("utf-8", "replace")
            results.setdefault(path, []).append((int(number), text))
            total += 1
    finally:
        timer.cancel()
        process.stdout.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass                                      # stuck in the kernel (a dead mount): leave it
    if timed_out.is_set():
        return (results, True) if results else (None, False)
    if not truncated and process.returncode not in (0, 1):       # 2: an error; what it found may be incomplete
        return None, False
    return results, truncated
