"""DeliverableCheck: a task is often graded on the files it leaves, not on the chat answer, and the model sometimes
says "done" with a requested file missing or a written file broken. Before a final answer is accepted, two things
are checked mechanically: every file the request asks for ("write ... to `x.json`", "create x.sh") exists, and
every file written or edited in this run, plus the requested ones, parses (JSON, YAML, TOML, Python, bash). The
parsers run in the sandbox, never in the vigil process. Problems go back to the model once per run, one line each,
and only while two calls remain (see checks.steps_left). Nothing is re-run and nothing else is judged.

Finding requested files is conservative on purpose: a false find costs a model call, a missed one costs nothing."""
import json
import re
import shlex
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import HumanMessage, ToolMessage

from vigil.checks import NOTE, _is_final, _notes, _run_messages, _text, steps_left
from vigil.config import Config
from vigil.sandbox import run_sandboxed
from vigil.written import written

KIND = "deliverables"
_EXT = r"(?:json|ya?ml|toml|csv|md|txt|sh|py|conf|cfg|ini|tf|sarif|xml|rules|log|html|sql|patch|diff)"
# A relative path with an extension; not part of a URL, a home path or an absolute path, which the model cannot write.
_PATH = rf"`?(?<![\w/.~:-])(\.?\w[\w./-]*\.{_EXT})(?![\w/-])`?"
_NAMED = r"(?:(?:a|an|the|new)\s+)?(?:file\s+)?(?:(?:named|called)\s+)?"
_INTO = re.compile(rf"\b(?:write|save|store|put|output|export|dump|generate|produce|create)\b[^.\n`]{{0,60}}?"
                   rf"\b(?:to|into|in|as)\s+{_NAMED}{_PATH}", re.I)
_OBJECT = re.compile(r"\b(?:write|create|generate|produce|add)\s+"
                     r"(?:(?!(?:of|from|for|about|on|in|into|to|with|using|by|that|which|and)\b)[\w-]+\s+){0,3}?"
                     rf"{_NAMED}{_PATH}", re.I)
_NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bwithout)\W+(?:\w+\W+){0,2}$", re.I)
_CONDITION = re.compile(r"\b(?:if|unless|when|whether|may|might|optional|optionally)\b", re.I)
# A question asks about a file ("How do I write logs to app.log?"), unless it is a polite form of asking for it.
_POLITE = re.compile(r"\s*(?:please\s+)?(?:can|could|would|will)\s+you\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")

_PARSED = {"json": "JSON", "yaml": "YAML", "yml": "YAML", "toml": "TOML", "py": "Python", "sh": "bash"}
_LARGEST = 2_000_000                       # bytes; bigger files are not parsed
_MOST = 20                                 # files parsed per answer
TIMEOUT = 30                               # seconds for all of them
_MARK = "vigil-parse "
# Runs in the sandbox with the paths as arguments; prints one marked JSON line [index, line, message] per broken file.
# YAML is only composed (custom tags such as CloudFormation's !Ref are fine), Python only compiled (not run), bash -n.
# Templates ({{ }} / {% %}) and JSON with comments by convention (tsconfig, .vscode) are not checked.
_PARSER = r"""
import json, re, subprocess, sys, tomllib
def report(i, line, msg):
    print("MARK" + json.dumps([i, line, (str(msg).strip().splitlines() or [""])[0][:120]]))
for i, path in enumerate(sys.argv[1:]):
    ext = path.rsplit(".", 1)[-1].lower()
    try:
        if ext == "sh":
            r = subprocess.run(["bash", "-n", path], capture_output=True, text=True, timeout=10)
            if r.returncode:
                first = (r.stderr.strip().splitlines() or ["syntax error"])[0]
                m = re.match(r".*?: line (\d+): (.*)", first)
                report(i, int(m[1]) if m else None, m[2] if m else first)
            continue
        text = open(path, encoding="utf-8").read()
        if ext in ("json", "yaml", "yml", "toml") and ("{{" in text or "{%" in text):
            continue
        if ext == "json":
            name = path.rsplit("/", 1)[-1]
            if name.startswith(("tsconfig", "jsconfig")) or "/.vscode/" in path or "/.devcontainer/" in path:
                continue
            json.loads(text)
        elif ext in ("yaml", "yml"):
            try:
                import yaml
            except ImportError:
                continue
            for _ in yaml.compose_all(text, Loader=yaml.SafeLoader):
                pass
        elif ext == "toml":
            tomllib.loads(text)
        elif ext == "py":
            compile(text, path, "exec", dont_inherit=True)
    except UnicodeDecodeError:
        report(i, None, "the file is not UTF-8 text")
    except Exception as e:
        mark = getattr(e, "problem_mark", None)
        line = getattr(e, "lineno", None) or (mark.line + 1 if mark is not None else None)
        report(i, line, getattr(e, "msg", None) or getattr(e, "problem", None) or e)
""".replace("MARK", _MARK)


def named(request: str) -> list[str]:
    """Relative paths the request asks to be written or created, in order, each once."""
    found: dict[str, None] = {}
    for sentence in _SENTENCE.split(request):
        if _CONDITION.search(sentence) or (sentence.rstrip().endswith("?") and not _POLITE.match(sentence)):
            continue
        hits = [m for pattern in (_INTO, _OBJECT) for m in pattern.finditer(sentence)]
        for m in sorted(hits, key=lambda m: m.start(1)):
            path = m.group(1)
            if not _NEGATED.search(sentence[:m.start()]) and ".." not in path.split("/"):
                found[path] = None
    return list(found)


def _real(workspace: Path, path: str) -> Path | None:
    """The workspace file a path names ("/x" as the file tools show it, or "x"), or None outside the workspace."""
    if path.startswith(("/tmp/", "/.vigil/")):
        return None
    real = (workspace / path.lstrip("/")).resolve()
    return real if real.is_relative_to(workspace) else None


def _clean(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text).strip()[:120]


async def broken(cfg: Config, paths: list[str]) -> dict[str, str]:
    """{path: "line N does not parse as KIND: message"} for the given files that do not parse. Files that are missing,
    of another kind, too big or outside the workspace are skipped; if the sandbox fails, nothing is reported."""
    workspace = Path(cfg.workspace).resolve()
    files: dict[Path, str] = {}                   # one entry per file, named as it was first given
    for path in paths:
        real = _real(workspace, path)
        ext = path.rsplit(".", 1)[-1].lower()
        if (real is not None and real not in files and ext in _PARSED and not real.name.startswith(".env")
                and real.is_file() and real.stat().st_size <= _LARGEST):
            files[real] = path
    chosen = [(path, real) for real, path in files.items()][-_MOST:]
    if not chosen:
        return {}
    command = "python3 -I -B -c " + shlex.quote(_PARSER) + " " + " ".join(shlex.quote(str(real)) for _, real in chosen)
    try:
        result = await run_sandboxed(workspace, command, timeout=TIMEOUT, memory_mb=cfg.sandbox_memory_mb,
                                     processes=cfg.sandbox_processes)
    except Exception:          # noqa: BLE001 - a check that cannot run says nothing
        return {}
    found: dict[str, str] = {}
    for line in result.output.splitlines():
        if not line.startswith(_MARK):
            continue
        try:
            index, number, message = json.loads(line[len(_MARK):])
            path = chosen[index][0]
        except (ValueError, TypeError, IndexError):
            continue
        kind = _PARSED[path.rsplit(".", 1)[-1].lower()]
        where = f"line {number} " if isinstance(number, int) else ""
        found[path] = f"{where}does not parse as {kind}: {_clean(str(message))}".rstrip(". :")
    return found


def _rejected(run: list) -> bool:
    """Whether the engineer rejected a call of this run at its approval."""
    return any(isinstance(m, ToolMessage) and m.additional_kwargs.get("lc_source") == "hitl_interrupt_decision"
               and (m.additional_kwargs.get("lc_data") or {}).get("decision") == "reject" for m in run)


class DeliverableCheck(AgentMiddleware):
    def __init__(self, cfg: Config, limit: int) -> None:
        super().__init__()
        self.cfg, self.limit = cfg, limit          # limit: model calls per run

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        last = run[-1]
        if (len(run) < 2 or not _is_final(last) or _notes(run, KIND) or steps_left(state, self.limit) < 2
                or _text(last).rstrip().endswith("?")):          # a question to the engineer is not a finished answer
            return None
        workspace = Path(self.cfg.workspace).resolve()
        requested = named(_text(run[0]))
        # the engineer turned a call down in this run: a file that is missing may be their decision, and the run
        # tool, which asks no one, must not be pointed at it
        missing = [] if _rejected(run) else [
            p for p in requested if (real := _real(workspace, p)) is not None and not real.exists()]
        bad = await broken(self.cfg, [*written(run, str(workspace)), *requested])
        if not missing and not bad:
            return None
        unmet = [f"`{p}` does not exist in the workspace" for p in missing] + [f"`{p}` {text}" for p, text in bad.items()]
        lines = [f"- The request asks for `{p}`, which does not exist in the workspace." for p in missing]
        lines += [f"- `{p}` {text}." for p, text in bad.items()]
        runtime.stream_writer({"type": "check", "kind": KIND, "unmet": unmet})
        note = "\n".join(["Before this answer is accepted:", *lines,
                          f"Fix {'this' if len(lines) == 1 else 'these'}, then give the final answer again."])
        return {"messages": [HumanMessage(note, additional_kwargs={NOTE: KIND})], "jump_to": "model"}
