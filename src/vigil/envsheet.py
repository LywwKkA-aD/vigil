"""The environment sheet: what the sandbox has and lacks (versions, tool flavours, missing programs), probed once when
a session starts and shown to the model as a short "Environment" section of the system prompt. Without it the model
spends calls finding out, or assumes pytest, gawk and GNU tools that are not there.

Only fixed sentences and version numbers reach the prompt: the probe's output is matched against known patterns,
never copied. Any problem (no sandbox, a timeout, odd output) leaves the section out; it never fails a session."""
import re
import shutil
import tempfile
from pathlib import Path

from vigil.config import Config
from vigil.sandbox import run_sandboxed, tool_dirs

HEADING = "Environment (checked in the sandbox when this session started)"
PROBE_TIMEOUT = 5                     # seconds; the probe takes well under one
MODULES = {"yaml": "PyYAML", "cryptography": "cryptography", "jinja2": "jinja2", "pytest": "pytest"}
VERSIONED = ("awk", "sort", "grep", "jq", "git", "openssl")
OPTIONAL = ("gawk", "sqlite3", "rg", "yq", "shellcheck", "kubectl", "docker", "terraform", "go", "node", "sshd")
# named when they are there (for example from a tool directory, see Config.tool_dirs), never listed as missing
EXTRA = ("helm", "kustomize", "kubeconform", "kube-linter", "actionlint", "hadolint", "yamllint", "shfmt", "gitleaks",
         "trivy", "grype", "syft", "cosign", "semgrep", "bandit", "checkov", "opa", "conftest", "tofu", "ansible",
         "ansible-lint", "cfssl", "step", "age", "xmllint", "mlr", "gron", "fd", "7z", "psql", "redis-cli", "aws")

PROBE = r"""
first() { "$@" 2>&1 </dev/null | head -n 1; }
echo "bash=$BASH_VERSION"
if command -v python3 >/dev/null 2>&1; then
  python3 -I -c '
import sys
print("python3=%d.%d.%d" % sys.version_info[:3])
for name in sys.argv[1:]:
    try:
        __import__(name)
        print("module." + name + "=yes")
    except Exception:
        print("module." + name + "=no")
' MODULES 2>/dev/null
fi
for c in VERSIONED; do
  command -v "$c" >/dev/null 2>&1 || continue
  case $c in
    awk) echo "version.awk=$(first awk -W version)"; echo "path.awk=$(readlink -f "$(command -v awk)")" ;;
    openssl) echo "version.openssl=$(first openssl version)" ;;
    *) echo "version.$c=$(first "$c" --version)" ;;
  esac
done
for c in OPTIONAL; do
  if command -v "$c" >/dev/null 2>&1; then echo "has.$c=yes"; else echo "has.$c=no"; fi
done
echo "end=ok"
""".replace("MODULES", " ".join(MODULES)).replace("VERSIONED", " ".join(VERSIONED)).replace("OPTIONAL", " ".join(OPTIONAL + EXTRA))

_VERSION = re.compile(r"(?<![\d.])\d{1,4}(?:\.\d{1,8}){1,3}")


def parse(output: str) -> dict[str, str]:
    """`key=value` lines of the probe; anything else is ignored."""
    facts: dict[str, str] = {}
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[a-z0-9_.-]+", key):
            facts[key] = value.strip()
    return facts


def _version(text: str) -> str:
    found = _VERSION.search(text or "")
    return found.group(0) if found else ""


def _flavour(text: str, known: dict[str, str]) -> str:
    """The first known name that occurs in the text, as a fixed string; "" when none does."""
    lowered = (text or "").lower()
    return next((name for marker, name in known.items() if marker in lowered), "")


def _named(name: str, version: str) -> str:
    return f"{name} {version}" if version else name


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def render(facts: dict[str, str]) -> str | None:
    """The section text, one fact per line; None when the probe did not finish."""
    if facts.get("end") != "ok" or not facts.get("bash"):
        return None
    has = {name: facts.get(f"has.{name}") == "yes" for name in OPTIONAL}
    lines = [f"- Commands run in {_named('bash', _version(facts['bash']))}."]
    missing: list[str] = []

    python = _version(facts.get("python3", ""))
    if python:
        present = [label for module, label in MODULES.items() if facts.get(f"module.{module}") == "yes"]
        lines.append(f"- python3 {python} with {_and(['the standard library', *present])}.")
        if "pytest" not in present:
            lines.append("- pytest is not installed; write tests as plain python3 scripts with assert.")
    else:
        missing.append("python3")
    lines.append("- There is no network, so pip and other installers cannot install anything.")

    awk = facts.get("version.awk", "")
    awk_kind = _flavour(awk, {"mawk": "mawk", "gnu awk": "gawk", "busybox": "busybox"}) or _flavour(
        Path(facts.get("path.awk", "")).name, {"mawk": "mawk", "gawk": "gawk", "busybox": "busybox"})
    if awk_kind == "gawk":
        lines.append(f"- awk is {_named('gawk', _version(awk))}.")
    elif awk_kind:
        tail = ("; gawk is also installed: call it as gawk for gawk extensions." if has["gawk"] else
                ", and gawk is not installed: gensub, asort and match() with an array do not work.")
        lines.append(f"- awk is {_named(awk_kind, _version(awk))}, not gawk{tail}")
    if awk_kind:
        has.pop("gawk")                                   # the awk line has said whether gawk is there

    gnu = {"uutils": "uutils coreutils", "gnu": "GNU coreutils", "busybox": "BusyBox"}
    for tool, known in (("sort", gnu), ("grep", {"ugrep": "ugrep", "gnu grep": "GNU grep", "busybox": "BusyBox",
                                                  "bsd": "BSD grep"})):
        text = facts.get(f"version.{tool}", "")
        kind = _flavour(text, known)
        if kind and not kind.startswith("GNU"):
            lines.append(f"- {tool} is {_named(kind, _version(text))}, not GNU {tool}.")

    installed = []
    for tool, label in (("jq", "jq"), ("git", "git"), ("openssl", "OpenSSL")):
        text = facts.get(f"version.{tool}")
        if text is None:
            missing.append(tool)
        else:
            installed.append(_named(label, _version(text)))
    installed += [name for name in ("rg", "sshd") if has.pop(name)]
    sqlite = has.pop("sqlite3")
    there = [name for name, present in has.items() if present and name != "docker"]
    installed += there + [name for name in EXTRA if facts.get(f"has.{name}") == "yes"]
    for name in there:
        has.pop(name)
    if installed:
        lines.append(f"- Installed: {', '.join(installed)}.")

    if not sqlite:
        lines.append("- The sqlite3 command is not installed" + ("; use Python's sqlite3 module." if python else "."))
    if has["docker"]:
        lines.append("- docker is installed, but no docker daemon can be reached from the sandbox.")
    remote = [name for name in ("kubectl", "helm") if name in installed]
    if remote:
        lines.append(f"- No cluster, registry or cloud API can be reached from the sandbox: {_and(remote)} "
                     f"{'work' if len(remote) > 1 else 'works'} on local files only.")
    missing += [name for name, present in has.items() if not present]
    if missing:
        lines.append(f"- Not installed: {', '.join(missing)}.")
    return HEADING + "\n" + "\n".join(lines)


async def environment_section(cfg: Config) -> str | None:
    """Probe the sandbox once; the section text, or None on any problem. It runs in an empty directory, so that
    nothing in the workspace (a yaml.py, a large tree to scan) changes or slows down the result."""
    try:
        Path(cfg.state_dir).mkdir(parents=True, exist_ok=True)
        empty = Path(tempfile.mkdtemp(prefix="probe-", dir=cfg.state_dir))
        try:
            result = await run_sandboxed(empty, PROBE, timeout=PROBE_TIMEOUT, max_output_bytes=20_000,
                                         tools=tool_dirs(cfg.tool_dirs))
        finally:
            shutil.rmtree(empty, ignore_errors=True)
        if result.exit_code != 0 or result.timed_out:
            return None
        return render(parse(result.output))
    except Exception:             # noqa: BLE001 - the sheet is a help; a session never fails for want of it
        return None
