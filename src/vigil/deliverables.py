"""DeliverableCheck: a task is often graded on the files it leaves, not on the chat answer, and the model sometimes
says "done" with a requested file missing or a written file broken. Before a final answer is accepted, three things
are checked mechanically: every file the request asks for ("write ... to `x.json`", "create x.sh", a heading that is
only a file name) exists; every file written or edited in this run, plus the requested ones, parses (JSON, YAML,
TOML, Python, bash); and a requested JSON file has the shape of the example the request shows for it (see shape.py).
The parsers run in the sandbox, never in the vigil process. Problems go back to the model once per run, one line
each, and only while two calls remain (see checks.steps_left). What can no longer be sent back is told to the
engineer beside the answer. Nothing is re-run and nothing else is judged.

Finding requested files is conservative on purpose: a false find costs a model call, a missed one costs nothing.
A file named only by a heading counts when the heading is one of a numbered list or stands under a section that says
what to hand in, and when the file was not there when the request came: a heading may also describe an input or a
pasted file. A heading may name a directory the same way ("### 3. `remediation/<host>/...`"): it is asked for until
it holds something."""
import json
import re
import shlex
from pathlib import Path
from typing import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import HumanMessage, ToolMessage

from vigil.checks import NOTE, _is_final, _notes, _run_messages, _text, steps_left
from vigil.compact import REQUEST, SUMMARY
from vigil.config import Config
from vigil.sandbox import run_sandboxed, tool_dirs
from vigil.shape import examples, fenced, misshapen
from vigil.written import written

KIND = "deliverables"
_EXT = r"(?:json|ya?ml|toml|csv|md|txt|sh|py|conf|cfg|ini|tf|sarif|xml|rules|log|html|sql|patch|diff)"
# A relative path with an extension; not part of a URL, a home path or an absolute path, which the model cannot write.
_PATH = rf"`?(?<![\w/.~:-])(\.?\w[\w./-]*\.{_EXT})(?![\w/-])`?"
_NAMED = r"(?:(?:a|an|the|new)\s+)?(?:file\s+)?(?:(?:named|called)\s+)?"
_INTO = re.compile(rf"\b(?:write|written|save|saved|store|stored|put|output|export|exported|dump|generate|produce|create)\b[^.\n`]{{0,60}}?"
                   rf"\b(?:to|into|in|as)\s+{_NAMED}{_PATH}", re.I)
_OBJECT = re.compile(r"\b(?:write|create|generate|produce|add)\s+"
                     r"(?:(?!(?:of|from|for|about|on|in|into|to|with|using|by|that|which|and)\b)[\w-]+\s+){0,3}?"
                     rf"{_NAMED}{_PATH}", re.I)
_NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bwithout)\W+(?:\w+\W+){0,2}$", re.I)
_CONDITION = re.compile(r"\b(?:if|unless|when|whether|may|might|optional|optionally)\b", re.I)
# A question asks about a file ("How do I write logs to app.log?"), unless it is a polite form of asking for it.
_POLITE = re.compile(r"\s*(?:please\s+)?(?:can|could|would|will)\s+you\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")
# "### 1. `report.json` (workspace root)": a heading that is a file name, a number before it, a remark in brackets after it
_HEADING = re.compile(rf"^(#{{1,6}})[ \t]+(\d+[.)][ \t]+)?{_PATH}[ \t]*(?:\([^()\n]*\))?[ \t]*$", re.M)
# "### 3. `remediation/<host>/...` — the corrected files": a heading that is a directory, in backticks; what follows the
# directory inside them is a placeholder, not a name. Named with its closing slash: "remediation/".
_DIR_HEADING = re.compile(r"^(#{1,6})[ \t]+(\d+[.)][ \t]+)?`((?:\w[\w.-]*/)+)(?:[<{*\[$.…][^`\n]*)?`"
                          r"(?:[ \t]*\([^()\n]*\)|[ \t]*[—–:-][ \t]+\S[^\n]*)?[ \t]*$", re.M)
_ANY_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*)$", re.M)
# a section that lists what is to be handed in; a heading with a file name elsewhere may show a pasted or an input file
_HAND_IN = re.compile(r"deliver|hand[ -]?in|\boutputs?\b|\bresults?\b|\bproduce|\bsubmit|what (?:to|you|we|i) (?:need|must|should|want)"
                      r"|сдать|сдаё|результат|выходн|нужно (?:сделать|получить)", re.I)
_FENCED = re.compile(r"^```.*?^```[ \t]*$", re.S | re.M)
LEFT = "vigil_left"                        # in the state: {"id": the answer's id, "unmet": [...]}, see LeftOver
ABSENT = "vigil_absent"                    # in the state: the heading-named files that were not there when the request came
MOST_NAMED = 8                             # missing files named in one step-budget note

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


def headed(request: str) -> list[str]:
    """Relative paths that a heading of the request consists of, in order, each once; a directory ends with a slash.
    Code blocks are not read."""
    end = max((m.end() for m in fenced(request, _FENCED)), default=0)      # see shape.fenced: no quadratic time
    found: dict[str, None] = {}
    text = _FENCED.sub("", request[:end]) + request[end:]
    above: list[tuple[int, str]] = []          # the headings this one stands under: (level, title), outermost first
    for m in _ANY_HEADING.finditer(text):
        level = len(m.group(1))
        while above and above[-1][0] >= level:
            above.pop()
        named_file = _HEADING.match(text, m.start(), m.end()) or _DIR_HEADING.match(text, m.start(), m.end())
        # one of a numbered list of things to hand in, or right under a section that says so: "## app.py" above a
        # pasted file in a question is not a request to write app.py
        if (named_file and ".." not in named_file.group(3).split("/")
                and (named_file.group(2) or (above and _HAND_IN.search(above[-1][1])))):
            found[named_file.group(3)] = None
        above.append((level, m.group(2)))
    if not found:
        return []
    # "## access.log" and then "the log is in logs/access.log": the heading describes a file that lives elsewhere
    names = [name + ("" if name.endswith("/") else r"(?![\w/-])") for name in map(re.escape, found)]
    elsewhere = re.compile(r"(?<![\w~./-])((?:[\w~.-]*/)+)(" + "|".join(names) + ")")
    for m in elsewhere.finditer(request):
        if m.group(1) not in ("./", "/"):
            found.pop(m.group(2), None)
    return list(found)


def _request(run: list) -> str:
    """The text of the run's request; when a compaction replaced it, the copy the summary keeps, not the summary, which
    the model wrote."""
    first = run[0]
    if isinstance(first, HumanMessage) and first.additional_kwargs.get(SUMMARY):
        return first.additional_kwargs.get(REQUEST) or ""
    return _text(first)


def _real(workspace: Path, path: str) -> Path | None:
    """The workspace file a path names ("/x" as the file tools show it, or "x"), or None outside the workspace."""
    if path.startswith(("/tmp/", "/.vigil/")):
        return None
    real = (workspace / path.lstrip("/")).resolve()
    return real if real.is_relative_to(workspace) else None


def _lacking(workspace: Path, path: str) -> bool:
    """Whether a requested path is not there: a file that does not exist, a directory ("x/") that does not exist or
    holds nothing. A path outside the workspace, or one that cannot be looked at, is not said to be lacking."""
    real = _real(workspace, path)
    try:
        if real is None:
            return False
        return not real.is_dir() or not any(real.iterdir()) if path.endswith("/") else not real.exists()
    except OSError:
        return False


def _gone(path: str) -> str:
    return "does not exist in the workspace" + (" or is empty" if path.endswith("/") else "")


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


# Checks by the tool a file is meant for (domain_checks). Each one reports only what is wrong beyond doubt, since a
# false find costs a model call and sends the model after a problem that is not there:
# - OpenTofu / Terraform (.tf, .tfvars): `tofu fmt` reads the file; only a parse error counts, never the formatting.
#   Nothing is initialised and no provider is asked for.
# - a sudoers drop-in (a file in a sudoers.d folder, or named sudoers): `visudo -cf`. A file with include lines is
#   left alone (they name folders of the machine vigil runs on), and so are a template and a name sudo would not
#   read from such a folder (a dot in it, a ~ at its end). Where sudo-rs is the system's sudo (Ubuntu from 25.10),
#   the classic visudo.ws is asked; without it nothing is checked, since sudo-rs reads another dialect: it does not
#   know `Defaults logfile` or wildcards in arguments (182 false finds in the files of earlier runs).
# - an Ansible playbook (a YAML list with a play in it): `ansible-playbook --syntax-check`, and of what it says only
#   the errors in the playbook's own structure. A role or a collection that is not on this machine, a vault that
#   cannot be opened and anything about the inventory are not reported.
_HCL = ("tf", "tfvars", "tofu")
_SUDOERS = re.compile(r"(?:^|/)(?:sudoers\.d/[^/.]*[^/.~]|sudoers)$")      # as sudo reads such a folder: no dot in the name, no ~ at its end
_DOMAIN = {"hcl": "is not valid OpenTofu", "sudoers": "is not a valid sudoers file", "play": "is not a valid Ansible playbook"}
_MOST_PLAYS = 3                            # playbooks checked per answer: each takes a second or two
DOMAIN_TIMEOUT = 90                        # seconds for all of them
_VALIDATOR = r"""
import json, os, re, shutil, subprocess, sys
def report(i, line, msg):
    print("MARK" + json.dumps([i, line, (str(msg).strip().splitlines() or [""])[0][:160]]))
def run(argv, seconds, cwd=None):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=seconds, cwd=cwd, env=ENV, stdin=subprocess.DEVNULL)
    return r.returncode, re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", r.stderr + "\n" + r.stdout)
ENV = dict(os.environ, HOME="/tmp", NO_COLOR="1", ANSIBLE_NOCOLOR="1", ANSIBLE_NOCOWS="1", ANSIBLE_LOCAL_TEMP="/tmp/.ansible",
           ANSIBLE_HOME="/tmp/.ansible", PYTHONWARNINGS="ignore")          # HOME: the tools leave their folders in /tmp, not in the workspace
tofu = shutil.which("tofu") or shutil.which("terraform")
ansible = shutil.which("ansible-playbook") if sys.argv[1] != "0" else None
visudo = shutil.which("visudo.ws")
if not visudo and (found := shutil.which("visudo")):
    try:                                         # sudo-rs reads another dialect (no wildcards in arguments, fewer settings): it is not asked
        visudo = None if re.search(r"sudo-rs|visudo-rs", run([found, "--version"], 10)[1]) else found
    except Exception:
        visudo = None
root, plays = os.getcwd(), 0
for i, spec in enumerate(sys.argv[2:]):
    kind, path = spec.split(":", 1)
    try:
        if kind == "hcl" and tofu:
            code, out = run([tofu, "fmt", "-write=false", "-list=false", path], 20)
            what, where = re.search(r"Error: (.+)", out), re.search(r" line (\d+)", out)
            if code and what:
                report(i, int(where[1]) if where else None, what[1])
        elif kind == "sudoers" and visudo:
            text = open(path, errors="replace").read()
            if re.search(r"^\s*[#@]include", text, re.M) or "{{" in text or "{%" in text:      # includes; a template
                continue
            code, out = run([visudo, "-cf", path], 10)
            found = re.search(r":(\d+):\d+: (.+)", out)
            if code and found and not re.search(r"unknown|not supported|unsupported", found[2]):
                report(i, int(found[1]), found[2])
        elif kind == "play" and ansible and plays < int(sys.argv[1]):
            text = open(path, errors="replace").read()
            first = next((l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#") and l.strip() != "---"), "")
            if not first.startswith("- ") or not re.search(r"^(?:- |  )(?:hosts|import_playbook)\s*:", text, re.M):
                continue
            plays += 1
            folder = os.path.dirname(os.path.abspath(path))
            home = folder
            while home != root and home.startswith(root) and not os.path.exists(os.path.join(home, "ansible.cfg")):
                home = os.path.dirname(home)
            if not os.path.exists(os.path.join(home, "ansible.cfg")):
                home = folder
            code, out = run([ansible, "--syntax-check", os.path.abspath(path)], 40, cwd=home)
            found = re.search(r"(?:\[ERROR\]: |ERROR! )(.+)", out)
            if code and found and re.search(r"conflicting action statements|is not a valid attribute for|no module/action detected in task", found[1]):
                where = (re.search(r"Origin: (.*?):(\d+):\d+", out)
                         or re.search(r"appears to be in '(.*?)': line (\d+), column", out))
                # an error in a role or an included file is not this file's: its line would name nothing here
                if where and os.path.realpath(os.path.join(home, where[1])) == os.path.realpath(path):
                    report(i, int(where[2]), found[1].rstrip(". "))
    except Exception:
        continue
""".replace("MARK", _MARK)


def _domain(path: str) -> str | None:
    ext = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
    if ext in _HCL:
        return "hcl"
    if _SUDOERS.search(path):
        return "sudoers"
    return "play" if ext in ("yml", "yaml") else None


async def invalid(cfg: Config, paths: list[str]) -> dict[str, str]:
    """{path: "line N is not valid OpenTofu: message"} for the given files that the tool they are meant for rejects
    (see above). Files that are missing, of another kind, too big or outside the workspace are skipped, and so is a
    kind whose tool the sandbox does not have; if the sandbox fails, nothing is reported."""
    workspace = Path(cfg.workspace).resolve()
    files: dict[Path, tuple[str, str]] = {}
    for path in paths:
        real, kind = _real(workspace, path), _domain(path)
        if (real is not None and kind and real not in files and real.is_file() and real.stat().st_size <= _LARGEST):
            files[real] = (path, kind)
    chosen = [(path, kind, real) for real, (path, kind) in files.items()][-_MOST:]
    if not chosen:
        return {}
    # A playbook's syntax check can run what the workspace names (an inventory script, plugins): where the engineer
    # has a rule that refuses or asks about the run tool, vigil does not run it on its own.
    ruled = any(str(rule).split(":", 1)[0].strip() == "run" for rule in (*cfg.deny, *cfg.ask))
    command = (f"python3 -I -B -c {shlex.quote(_VALIDATOR)} {0 if ruled else _MOST_PLAYS} "
               + " ".join(shlex.quote(f"{kind}:{real}") for _, kind, real in chosen))
    try:
        result = await run_sandboxed(workspace, command, timeout=DOMAIN_TIMEOUT, memory_mb=cfg.sandbox_memory_mb,
                                     processes=cfg.sandbox_processes, state_dir=Path(cfg.state_dir),
                                     tools=tool_dirs(cfg.tool_dirs))
    except Exception:          # noqa: BLE001 - a check that cannot run says nothing
        return {}
    found: dict[str, str] = {}
    for line in result.output.splitlines():
        if not line.startswith(_MARK):
            continue
        try:
            index, number, message = json.loads(line[len(_MARK):])
            path, kind, _ = chosen[index]
        except (ValueError, TypeError, IndexError):
            continue
        where = f"line {number} " if isinstance(number, int) else ""
        found[path] = f"{where}{_DOMAIN[kind]}: {_clean(str(message))}".rstrip(". :")
    return found


def _rejected(run: list) -> bool:
    """Whether the engineer rejected a call of this run at its approval."""
    return any(isinstance(m, ToolMessage) and m.additional_kwargs.get("lc_source") == "hitl_interrupt_decision"
               and (m.additional_kwargs.get("lc_data") or {}).get("decision") == "reject" for m in run)


class DeliverableState(AgentState):
    vigil_absent: NotRequired[list[str]]
    vigil_left: NotRequired[dict]


def _requested(run: list, state) -> list[str]:
    """What the request asks for: the files its sentences name, and the files and directories its headings name that
    were not there when it came."""
    return list(dict.fromkeys([*named(_request(run)), *(state.get(ABSENT) or [])]))


def still_missing(cfg: Config, state) -> list[str]:
    """The requested files that do not exist right now, for the notes of the step budget. Nothing after the engineer
    turned a call down: a missing file may then be their decision."""
    run = _run_messages(state.get("messages") or [])
    if not run or not isinstance(run[0], HumanMessage) or _rejected(run):
        return []
    workspace = Path(cfg.workspace).resolve()
    return [p for p in _requested(run, state) if _lacking(workspace, p)][:MOST_NAMED]


class DeliverableCheck(AgentMiddleware):
    state_schema = DeliverableState

    def __init__(self, cfg: Config, limit: int) -> None:
        super().__init__()
        self.cfg, self.limit = cfg, limit          # limit: model calls per run

    async def abefore_agent(self, state, runtime):
        """A new request: which of the files its headings name are not there yet (a resume does not pass here)."""
        run = _run_messages(state.get("messages") or [])
        workspace = Path(self.cfg.workspace).resolve()
        return {ABSENT: [p for p in (headed(_request(run)) if run else []) if _lacking(workspace, p)]}

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        last = run[-1]
        if len(run) < 2 or not _is_final(last) or _text(last).rstrip().endswith("?"):
            return None                                           # a question to the engineer is not a finished answer
        workspace = Path(self.cfg.workspace).resolve()
        requested = _requested(run, state)
        # the engineer turned a call down in this run: a file that is missing may be their decision, and the run
        # tool, which asks no one, must not be pointed at it
        missing = [] if _rejected(run) else [p for p in requested if _lacking(workspace, p)]
        bad = await broken(self.cfg, [*written(run, str(workspace)), *requested])
        if self.cfg.domain_checks:
            bad = {**await invalid(self.cfg, [p for p in [*written(run, str(workspace)), *requested] if p not in bad]), **bad}
        odd = await misshapen(self.cfg, {p: wanted for p, wanted in examples(_request(run), requested).items()
                                         if p not in missing and p not in bad})
        if not missing and not bad and not odd:
            return None
        shapes = [f"`{p}`: {text}" for p, texts in odd.items() for text in texts]
        unmet = [f"`{p}` {_gone(p)}" for p in missing] + [f"`{p}` {text}" for p, text in bad.items()] + shapes
        if _notes(run, KIND) or steps_left(state, self.limit) < 2:
            # it went back once already, or no call is left to act on it: the engineer is told if the answer stands,
            # which a later check may still send back (see LeftOver)
            return {LEFT: {"id": last.id, "unmet": unmet}}
        lines = [f"- The request asks for `{p}`, which {_gone(p)}." for p in missing]
        lines += [f"- `{p}` {text}." for p, text in bad.items()] + [f"- {text}." for text in shapes]
        if any(" has no `" in text or "there is no `" in text for text in shapes):
            lines.append("A key of the example that is only sample data need not be in the file.")
        count = len(missing) + len(bad) + len(shapes)
        runtime.stream_writer({"type": "check", "kind": KIND, "unmet": unmet})
        note = "\n".join(["Before this answer is accepted:", *lines,
                          f"Fix {'this' if count == 1 else 'these'}, then give the final answer again."])
        return {"messages": [HumanMessage(note, additional_kwargs={NOTE: KIND})], "jump_to": "model"}


class LeftOver(AgentMiddleware):
    """Tells the engineer the problems DeliverableCheck could no longer send back, once the answer is accepted. It
    comes before the checks in the middleware list (after_model hooks run in reverse order): an answer that another
    check sends back does not stand, and the problems it had are not told."""
    state_schema = DeliverableState

    async def aafter_model(self, state, runtime):
        last = (state.get("messages") or [None])[-1]
        left = state.get(LEFT) or {}
        if _is_final(last) and last.id is not None and left.get("id") == last.id:
            runtime.stream_writer({"type": "check", "kind": KIND, "unmet": left.get("unmet") or [], "left": True})
        return None
