"""Syntax check of a file the model just wrote or edited. A model that does not learn that its file does not parse
spends many calls finding out (one run bisected a SyntaxError for 15 calls). The check runs in the sandbox: the
model's code is meant for the sandbox interpreter (Python 3.14, while vigil runs 3.13), and text written by the model
is never parsed inside the vigil process. It only parses (compile, bash -n, json, yaml, toml); nothing is run."""
import json
import os
import re
import shlex
from pathlib import Path

from vigil.config import Config
from vigil.sandbox import run_sandboxed

MAX_BYTES = 1_000_000          # larger files are not checked
TIMEOUT = 5                    # seconds
LINE_CHARS = 200               # the quoted line is cut here
_MARK = "vigil-syntax:"
_COMMENTED = re.compile(r"(?:^|/)(?:tsconfig|jsconfig)[^/]*$|/\.vscode/|/\.devcontainer/")
_KINDS = {".py": "py", ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".sh": "sh", ".bash": "sh"}

# -I: the workspace is the current directory, and a json.py or yaml.py there must not be imported.
_CHECK = r"""
import json, sys
kind, path = sys.argv[1], sys.argv[2]
data = open(path, 'rb').read()
errors = (SyntaxError, ValueError)
try:
    import yaml
    errors += (yaml.YAMLError,)
except ImportError:
    yaml = None
try:
    if kind == 'py':
        compile(data, path, 'exec', dont_inherit=True)
    elif kind == 'json':
        json.loads(data)
    elif kind == 'toml':
        import tomllib
        tomllib.loads(data.decode('utf-8'))
    elif yaml is not None and b'{{' not in data:
        # composed, not constructed: custom tags (CloudFormation's !Ref, GitLab's !reference) are valid YAML
        for _ in yaml.compose_all(data.decode('utf-8'), Loader=yaml.SafeLoader):
            pass
except errors as e:
    mark = getattr(e, 'problem_mark', None)
    line = mark.line + 1 if mark is not None else getattr(e, 'lineno', None)
    message = getattr(e, 'problem', None) or getattr(e, 'msg', None) or str(e).splitlines()[0]
    print('""" + _MARK + r"""' + json.dumps([str(message), line]))
"""


def _line(path: Path, number: int | None) -> str:
    if not number:
        return ""
    with open(path, "rb") as f:
        for i, raw in enumerate(f, 1):
            if i == number:
                return raw.decode("utf-8", "replace").rstrip()[:LINE_CHARS]
    return ""


def _parse_python(output: str) -> tuple[str, int | None] | None:
    for line in output.splitlines():
        if line.startswith(_MARK):
            try:
                message, number = json.loads(line[len(_MARK):])
            except (ValueError, TypeError):
                return None
            return str(message), number if isinstance(number, int) else None
    return None


def _parse_bash(output: str) -> tuple[str, int | None] | None:
    for line in output.splitlines():
        head, sep, message = line.partition(": line ")
        number, sep2, message = message.partition(": ")
        if sep and sep2 and number.isdigit():
            return message.strip(), int(number)
    return None


async def syntax_note(cfg: Config, path: Path, seen: str, scratch: Path | None = None) -> str | None:
    """"Syntax check: <error>, line N: <the line>" for a file that does not parse, otherwise None. `path` is the file
    on this machine, `seen` the same file as sandboxed commands see it (`scratch` is their /tmp). Any trouble with
    the check itself (no python3 in the sandbox, a timeout, a parser that runs out of memory) gives None."""
    kind = _KINDS.get(path.suffix.lower())
    if kind == "json" and _COMMENTED.search(seen):        # JSON with comments by convention, as in deliverables
        return None
    try:
        if kind is None or not path.is_file() or os.path.getsize(path) > MAX_BYTES:
            return None
    except OSError:
        return None
    if kind == "sh":
        command = f"bash -n {shlex.quote(seen)} 2>&1"
    else:
        command = f"ulimit -v 1048576; python3 -I -W ignore -c {shlex.quote(_CHECK)} {kind} {shlex.quote(seen)}"
    result = await run_sandboxed(cfg.workspace, command, timeout=TIMEOUT, max_output_bytes=8000, scratch=scratch)
    if result.timed_out:
        return None
    found = _parse_bash(result.output) if kind == "sh" else _parse_python(result.output)
    if found is None:
        return None
    message, number = found
    try:
        text = _line(path, number)
    except OSError:
        text = ""
    where = f", line {number}" if number else ""
    return f"Syntax check: {message}{where}" + (f": {text}" if text else "")
