"""The shape of a requested JSON file. A request often shows the file it wants ("`report.json`:" and a JSON example),
and the model sometimes writes the right content in another shape: an object keyed by name where the example has a
list of objects. A grader then fails every check that reads the file, and so would the script of the engineer who
asked. When the example is clearly the requested file's, the written file is compared with it: the containers
(object or list) along the example's paths, the keys of the top level, and the keys of the entries of its lists.
Values are not compared, extra keys are fine, and keys of nested objects are not demanded: they may be data.

Finding the example is conservative on purpose: a false find costs a model call and may mislead the model, a missed
one costs nothing. The request is the engineer's text and is read here; the written file is read in the sandbox."""
import json
import re
import shlex
from pathlib import Path
from typing import Any

from vigil.config import Config
from vigil.sandbox import run_sandboxed

NEAR = 400                                 # characters between the file's name and its example, at most
_LARGEST = 20_000                          # characters of an example; a longer one is data, not a format
_DEPTH = 5
_FENCE = re.compile(r"^```[ \t]*([\w-]*)[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)
_INLINE = re.compile(r"`(\{[^`\n]{2,}\})`")
_JSON_NAME = re.compile(r"(?<![\w/.~:-])\.?\w[\w./-]*\.json(?![\w/-])")
_ELLIPSIS = r"(?:\.\.\.|…)"
TIMEOUT = 30
_MOST = 5                                  # differences reported per file
_MARK = "vigil-shape "


def _placeholder(key: str) -> bool:
    return not key.strip() or "..." in key or "…" in key or ("<" in key and ">" in key)


def shape(value: Any, depth: int = 0) -> dict | None:
    """What an example says about a file: its containers and the keys they show. A scalar says nothing (None), and so
    does a key that is a placeholder ("...", "<host>")."""
    if isinstance(value, dict):
        return {"t": "object", "keys": {key: shape(inner, depth + 1) for key, inner in value.items()
                                        if not _placeholder(key)} if depth < _DEPTH else {}}
    if isinstance(value, list):
        inner = [item for item in value if isinstance(item, (dict, list))]
        return {"t": "list", "item": shape(inner[0], depth + 1) if inner and depth < _DEPTH else None}
    return None


def _read(text: str) -> Any:
    """The example as JSON, also when it shortens lists and objects with an ellipsis; None when it is not JSON."""
    for attempt in (text, None):
        if attempt is None:
            attempt = re.sub(rf",\s*{_ELLIPSIS}\s*(?=[\]}}])", "", text)                 # ["<ip>", ...]
            attempt = re.sub(rf"(?<=[\[{{,])\s*{_ELLIPSIS}\s*,", "", attempt)            # [..., "x"]
            attempt = re.sub(rf"(?<=[\[{{])\s*{_ELLIPSIS}\s*(?=[\]}}])", "", attempt)    # [...] and {...}
        try:
            return json.loads(attempt)
        except (ValueError, RecursionError):
            continue
    return None


def examples(request: str, paths: list[str]) -> dict[str, dict]:
    """{requested path: shape} for the requested JSON files whose example the request shows: a JSON object or list in
    a code block (or an object in inline code) that follows the file's name closely, with no other JSON file named
    in between. A file with two examples, or an example that could be another file's, gets none."""
    wanted = {path: Path(path).name for path in paths if path.lower().endswith(".json")}
    if not wanted:
        return {}
    blocks = [(m.start(), m.end(), m[2]) for m in _FENCE.finditer(request) if m[1].lower() in ("", "json", "jsonc")]
    inside = lambda at: any(start <= at < end for start, end, _ in blocks)                # noqa: E731
    blocks += [(m.start(), m.end(), m[1]) for m in _INLINE.finditer(request) if not inside(m.start())]
    found: dict[str, list[dict]] = {}
    for start, _, text in sorted(blocks):
        if len(text) > _LARGEST or not text.lstrip().startswith(("{", "[")):
            continue
        names = [m for m in _JSON_NAME.finditer(request, max(0, start - NEAR), start) if not inside(m.start())]
        if not names:
            continue
        last = names[-1]
        line = request.rfind("\n", 0, last.start()) + 1                     # two files named in one line: whose is it?
        if len({m[0].lstrip("./") for m in names if m.start() >= line}) > 1:
            continue
        owner = next((path for path, name in wanted.items() if last[0].lstrip("./") in (path.lstrip("./"), name)), None)
        value = _read(text)
        if owner is None or not isinstance(value, (dict, list)):
            continue
        found.setdefault(owner, []).append(shape(value) or {})
    return {path: shapes[0] for path, shapes in found.items() if len(shapes) == 1}


# Runs in the sandbox: argv[1] is a JSON list of [path, shape]. Prints one marked JSON line [index, [differences]] per
# file that differs. A file that is missing or does not parse is someone else's finding.
_COMPARE = r"""
import json, re, sys
MOST = 5
seen = set()
def kind(v):
    return ("an object" if isinstance(v, dict) else "a list" if isinstance(v, list) else "null" if v is None
            else "a string" if isinstance(v, str) else "true or false" if isinstance(v, bool) else "a number")
def say(out, line):
    same = re.sub(r"\[\d+\]", "[]", line)          # the same lack in every entry is said once, for the first
    if same not in seen and len(out) < MOST:
        seen.add(same)
        out.append(line)
def walk(value, want, at, out, entry):
    if want is None or len(out) >= MOST:
        return
    name = "`%s`" % at if at else "the top level"
    if want["t"] == "object":
        if not isinstance(value, dict):
            say(out, "%s is %s; the request's example shows an object%s" % (name, kind(value), " there" if at else ""))
            return
        for key, inner in want["keys"].items():
            if key not in value:
                if entry:
                    say(out, "`%s` has no `%s`, which the entries of the request's example have" % (at, key))
                elif not at:
                    say(out, "there is no `%s`, which the request's example has" % key)
            else:
                walk(value[key], inner, (at + "." if at else "") + key, out, False)
    else:
        if not isinstance(value, list):
            say(out, "%s is %s; the request's example shows a list%s" % (name, kind(value), " there" if at else ""))
            return
        for i, item in enumerate(value[:500]):
            walk(item, want["item"], "%s[%d]" % (at, i), out, True)
for index, (path, want) in enumerate(json.loads(sys.argv[1])):
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f)
    except Exception:
        continue
    out = []
    seen.clear()
    try:
        walk(value, want, "", out, False)
    except RecursionError:
        continue
    if out:
        print("MARK" + json.dumps([index, out[:MOST]]))
""".replace("MARK", _MARK).replace("MOST = 5", f"MOST = {_MOST}")


def _clean(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text).strip()[:200]


async def misshapen(cfg: Config, wanted: dict[str, dict]) -> dict[str, list[str]]:
    """{path: [difference, ...]} for the given workspace files that do not have the shape wanted of them. Files that
    are missing, do not parse or lie outside the workspace are skipped; if the sandbox fails, nothing is reported."""
    workspace = Path(cfg.workspace).resolve()
    chosen = []
    for path, want in wanted.items():
        real = (workspace / path.lstrip("/")).resolve()
        if want is not None and real.is_relative_to(workspace) and real.is_file() and real.stat().st_size <= 2_000_000:
            chosen.append((path, real, want))
    if not chosen:
        return {}
    command = "python3 -I -B -c " + shlex.quote(_COMPARE) + " " + shlex.quote(json.dumps([[str(real), want] for _, real, want in chosen]))
    try:
        result = await run_sandboxed(workspace, command, timeout=TIMEOUT, memory_mb=cfg.sandbox_memory_mb,
                                     processes=cfg.sandbox_processes)
    except Exception:          # noqa: BLE001 - a check that cannot run says nothing
        return {}
    found: dict[str, list[str]] = {}
    for line in result.output.splitlines():
        if not line.startswith(_MARK):
            continue
        try:
            index, differences = json.loads(line[len(_MARK):])
            path = chosen[index][0]
        except (ValueError, TypeError, IndexError):
            continue
        if isinstance(differences, list) and differences:
            found[path] = [_clean(str(d)) for d in differences[:_MOST]]
    return found
