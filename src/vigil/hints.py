"""What to do about a sandboxed command that failed in a known way. Each hint answers one failure seen in real runs
(a tool that is not installed, pytest, a read-only path, a timeout, "/" taken for the workspace). A hint that fires
on the wrong failure misleads more than no hint, so each one matches narrowly."""
import os
import re
from pathlib import Path

from vigil.outcome import exit_code, output

NOT_INSTALLED = "{name} is not installed in the sandbox{see}, and there is no network to install it."
SEE_ENVIRONMENT = " (the Environment section lists what is)"
NO_PYTEST = "pytest is not installed; write tests as plain python3 scripts with assert."
READ_ONLY = "Only the workspace and /tmp are writable in commands; the workspace .git is read-only."
TIMED_OUT = "Wrap experiments that could be slow in `timeout 20`, so that they stop early."
OWN_TIMEOUT = "`timeout` stopped this command (exit code 124): make the work smaller, with less input or fewer iterations."
PATHS = ('In commands the workspace is the current directory: use relative paths such as ./{name}. "/" in a command '
         'is the machine root.')

_MISSING = re.compile(r"(?:^|[\s:])([\w.+-]+): command not found", re.M)
_PYTEST = re.compile(r"No module named '?pytest\b")
_CD_ROOT = re.compile(r"(?:^|[\s;&|(])cd\s+/(?=$|[\s;&|)])")
_ABSOLUTE = re.compile(r"(?<![\w.~$/-])/([\w][\w.-]*)")


def _wrong_root(command: str, workspace: Path) -> str | None:
    """The name to show in the path hint, or None when the command did not take "/" for the workspace."""
    for name in _ABSOLUTE.findall(command):
        if not os.path.lexists("/" + name) and os.path.lexists(workspace / name):
            return name
    return "name" if _CD_ROOT.search(command) else None


def hints(command: str, result: str, workspace: Path, *, environment: bool = True) -> list[str]:
    """Hints for the result of a sandboxed command (`result` ends with its exit code line). `environment`: the
    system prompt has the Environment section."""
    code, text = exit_code(result), output(result)
    found: list[str] = []
    missing = _MISSING.search(text)
    if _PYTEST.search(text) or (missing and missing.group(1) == "pytest"):
        found.append(NO_PYTEST)
    elif missing:
        found.append(NOT_INSTALLED.format(name=missing.group(1), see=SEE_ENVIRONMENT if environment else ""))
    if "Read-only file system" in text:
        found.append(READ_ONLY)
    if code == 124 and "[timed out after " in text:
        found.append(TIMED_OUT)
    elif code == 124 and re.search(r"\btimeout\b", command):
        found.append(OWN_TIMEOUT)
    if code not in (0, None) and "No such file or directory" in text and (name := _wrong_root(command, workspace)):
        found.append(PATHS.format(name=name))
    return found
