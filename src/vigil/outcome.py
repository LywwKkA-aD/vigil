"""What the result of a command says about the command: its exit code, whether it failed, and whether it ran clean
(the only kind of run that counts as a passed test). The command tools end every result with "[exit code N]"."""
import re

_EXIT = re.compile(r"\[exit code (-?\d+)\]\s*\Z")
TRACEBACK = "Traceback (most recent call last)"
# A test harness that prints its failures but exits 0 must not count as passed.
_FAILURE = re.compile(r"\bFAIL(?:ED)?\b|Traceback|AssertionError|Error:")


def exit_code(result: str) -> int | None:
    found = _EXIT.search(result)
    return int(found.group(1)) if found else None


def output(result: str) -> str:
    """The command's own output, without the exit code line."""
    found = _EXIT.search(result)
    return result[:found.start()] if found else result


def failed(result: str) -> bool:
    """Exit code not 0 (a timeout is 124), or a Python traceback."""
    code = exit_code(result)
    return (code is not None and code != 0) or TRACEBACK in output(result)


def clean(result: str) -> bool:
    """Exit code 0 and no failure marker in the output."""
    return exit_code(result) == 0 and not _FAILURE.search(output(result))


# Commands that only look at files or the system: a command made of these alone tested nothing.
_LOOKING = {"cat", "ls", "head", "tail", "grep", "egrep", "fgrep", "rg", "wc", "stat", "file", "find", "echo", "printf",
            "pwd", "tree", "diff", "cmp", "less", "more", "nl", "sort", "uniq", "cut", "tr", "xxd", "od", "hexdump",
            "md5sum", "sha256sum", "sha1sum", "du", "df", "which", "type", "cd", "realpath", "readlink", "basename",
            "dirname", "column", "id", "whoami", "date", "env", "uname"}
_PARTS = re.compile(r"&&|\|\||[;|&\n]")


def ran_something(command: str) -> bool:
    """Whether a command does more than look at files (`cat a.py`, `ls -la && wc -l a.py`): only such a command can
    be a test run."""
    words = [part.split()[0] for part in _PARTS.split(command) if part.split()]
    return any(word.rsplit("/", 1)[-1] not in _LOOKING for word in words)
