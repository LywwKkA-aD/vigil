"""Compressed files met by tools that read text. read_file shows the bytes of a rotated log as garbage, the grep tool
passes over it, and `grep -c pattern logs/*` counts 0 in it: three silent ways to lose the older half of the logs.
The result of such a call gets one line that names the files and the way to read them. A file counts by its first
bytes, not by its name."""
import fnmatch
import glob
import os
import shlex
from pathlib import Path

_MAGIC = ((b"\x1f\x8b", "gzip"), (b"BZh", "bzip2"), (b"\xfd7zXZ\x00", "xz"), (b"\x28\xb5\x2f\xfd", "zstd"),
          (b"\x04\x22\x4d\x18", "lz4"), (b"\x1f\x9d", "compress"))
_SUFFIXES = (".gz", ".bz2", ".xz", ".zst", ".lz4", ".Z")
_TEXT_TOOLS = {"grep", "egrep", "fgrep", "rg", "awk", "gawk", "mawk", "sed", "cat", "tac", "head", "tail", "wc", "cut", "sort",
               "uniq", "nl", "tr", "less", "more", "jq"}
# a command that names one of these deals with compressed data by itself (or may): it is left alone
_KNOWS = {"zcat", "zgrep", "zegrep", "zfgrep", "zless", "zmore", "zdiff", "gzip", "gunzip", "pigz", "unpigz", "bzcat", "bzgrep", "bzip2",
          "bunzip2", "xz", "unxz", "xzcat", "xzgrep", "lzcat", "zstd", "unzstd", "zstdcat", "zstdgrep", "lz4", "lz4cat", "uncompress",
          "tar", "unzip", "7z", "python", "python3", "perl"}
_OPERATORS = set("|&;()<>")
MOST = 3                                   # files named in one note
WALK = 5000                                # directory entries looked at for one note


def kind(path: Path) -> str | None:
    """The compression of a file ("gzip", "xz", …) by its first bytes, or None."""
    try:
        with open(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as f:
            head = f.read(6)
    except OSError:
        return None
    return next((name for magic, name in _MAGIC if head.startswith(magic)), None)


def under(folder: Path, pattern: str | None = None) -> list[Path]:
    """The compressed files in a folder tree (bounded). `pattern`: a file-name pattern the search was limited to; a
    compressed file counts when its name, or its name without the compression suffix, matches."""
    found, seen = [], 0
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".vigil"))
        for name in sorted(names):
            seen += 1
            if seen > WALK:
                return found
            bare = next((name[:-len(s)] for s in _SUFFIXES if name.endswith(s)), name)
            if pattern and not (fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(bare, pattern)):
                continue
            if name.endswith(_SUFFIXES) and kind(Path(root) / name):
                found.append(Path(root) / name)
    return found


def in_command(command: str, workspace: Path) -> list[str]:
    """The compressed files a text tool of this command was given, as the command would name them (relative to the
    workspace). Nothing when the command cannot be read, or handles compressed data itself."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return []
    simple, commands = [], []
    for word in words:
        if word and set(word) <= _OPERATORS:
            commands.append(simple)
            simple = []
        else:
            simple.append(word)
    commands.append(simple)
    if any(os.path.basename(c[0]) in _KNOWS for c in commands if c):
        return []
    found: list[str] = []
    for words in commands:
        if not words or os.path.basename(words[0]) not in _TEXT_TOOLS:
            continue
        options = [w for w in words[1:] if w.startswith("-")]
        deep = os.path.basename(words[0]) == "rg" or any(not o.startswith("--") and set("rR") & set(o) for o in options) \
            or "--recursive" in options
        for word in words[1:]:
            if word.startswith(("-", "/", "~")) or "$" in word or "`" in word:
                continue
            for name in sorted(glob.glob(word, root_dir=workspace))[:WALK] if glob.has_magic(word) else [word]:
                path = workspace / name
                try:
                    if not path.resolve().is_relative_to(workspace.resolve()):
                        continue                               # ../ out of the workspace: not ours to look into
                except (OSError, RuntimeError):
                    continue
                if path.is_file() and kind(path):
                    found.append(name)
                elif deep and path.is_dir():
                    found += [str(p.relative_to(workspace)) for p in under(path)]
    return list(dict.fromkeys(found))


def _listed(names: list[str]) -> str:
    return ", ".join(names[:MOST]) + (f" and {len(names) - MOST} more" if len(names) > MOST else "")


def read_note(virtual: str, relative: str, what: str) -> str:
    return (f"{virtual} is compressed ({what}): what stands above is not its text. Read it in run: "
            f"`{_CAT.get(what, 'zcat')} {shlex.quote(relative)} | head -50`.")


def search_note(names: list[str]) -> str:
    return (f"Not searched, because they are compressed: {_listed(names)}. Search them in run: "
            f"`zgrep -c PATTERN {shlex.quote(names[0])}` (bzgrep, xzgrep, zstdgrep).")


def command_note(names: list[str]) -> str:
    return (f"{_listed(names)} {'is' if len(names) == 1 else 'are'} compressed: this command read their bytes, not their text, "
            f"so its counts and matches leave them out. Use zcat or zgrep (bzcat, xzcat, zstdcat): "
            f"`zgrep -c PATTERN {shlex.quote(names[0])}`.")


_CAT = {"gzip": "zcat", "compress": "zcat", "bzip2": "bzcat", "xz": "xzcat", "zstd": "zstdcat", "lz4": "lz4cat"}
