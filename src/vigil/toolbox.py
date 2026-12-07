"""The command-line programs a DevSecOps session is glad to find in the sandbox: what each is for and where it comes
from. `vigil doctor` and `vigil tools` say which are there and which can be installed, and the environment sheet names
the ones that are there, so the model neither guesses nor searches. Installing goes through Homebrew: it needs no
root, and its directory is shown in the sandbox by itself (Config.tool_dirs)."""
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vigil.config import Config
from vigil.sandbox import HOMEBREW, failed_start, run_sandboxed, tool_dirs


@dataclass(frozen=True)
class Tool:
    name: str             # the command
    formula: str          # the Homebrew formula that brings it
    use: str              # what it is for, a few words


TOOLS: tuple[Tool, ...] = (
    Tool("gawk", "gawk", "GNU awk: gensub, asort, match with arrays"),
    Tool("yq", "yq", "query and edit YAML"),
    Tool("sqlite3", "sqlite", "SQLite command line"),
    Tool("shellcheck", "shellcheck", "find mistakes in shell scripts"),
    Tool("shfmt", "shfmt", "parse and format shell scripts"),
    Tool("hadolint", "hadolint", "check Dockerfiles"),
    Tool("yamllint", "yamllint", "check YAML files"),
    Tool("actionlint", "actionlint", "check GitHub Actions workflows"),
    Tool("kubectl", "kubernetes-cli", "Kubernetes client; offline: kustomize, dry-run"),
    Tool("helm", "helm", "render and lint Helm charts"),
    Tool("kustomize", "kustomize", "build Kubernetes overlays"),
    Tool("kubeconform", "kubeconform", "validate Kubernetes manifests against schemas"),
    Tool("kube-linter", "kube-linter", "check Kubernetes manifests for bad practice"),
    Tool("tofu", "opentofu", "Terraform-compatible: validate, fmt, plan files"),
    Tool("ansible", "ansible", "Ansible playbooks: syntax check, inventory"),
    Tool("ansible-lint", "ansible-lint", "check Ansible playbooks"),
    Tool("gitleaks", "gitleaks", "find secrets in a repository and its history"),
    Tool("semgrep", "semgrep", "static analysis with rules"),
    Tool("bandit", "bandit", "security checks for Python code"),
    Tool("checkov", "checkov", "check infrastructure-as-code for misconfiguration"),
    Tool("trivy", "trivy", "scan images, file systems and IaC (needs its database)"),
    Tool("grype", "grype", "scan an SBOM or directory for vulnerabilities"),
    Tool("syft", "syft", "make an SBOM of a directory or image"),
    Tool("cosign", "cosign", "verify and inspect signatures"),
    Tool("opa", "opa", "evaluate and test Rego policies"),
    Tool("conftest", "conftest", "test configuration files with Rego"),
    Tool("cfssl", "cfssl", "inspect and make certificates"),
    Tool("step", "step", "inspect certificates, keys and JWTs"),
    Tool("age", "age", "file encryption"),
    Tool("xmllint", "libxml2", "parse and query XML"),
    Tool("mlr", "miller", "CSV, TSV and JSON as tables"),
    Tool("gron", "gron", "make JSON greppable"),
    Tool("fd", "fd", "find files by name, fast"),
    Tool("7z", "sevenzip", "7z and other archives"),
    Tool("psql", "libpq", "PostgreSQL client"),
    Tool("redis-cli", "redis", "Redis client"),
    Tool("aws", "awscli", "AWS command line"),
    Tool("go", "go", "Go toolchain"),
    Tool("node", "node", "Node.js"),
)


def brew() -> str | None:
    """The brew program, or None when Homebrew is not installed."""
    return shutil.which("brew") or (str(HOMEBREW / "bin" / "brew") if (HOMEBREW / "bin" / "brew").exists() else None)


async def survey(cfg: Config, tools: tuple[Tool, ...] | None = None) -> tuple[list[Tool], list[Tool]]:
    """(there, missing): which tools a command in this session's sandbox would find. Raises OSError or
    RuntimeError when the sandbox cannot be asked."""
    tools = TOOLS if tools is None else tools
    script = "for c in " + " ".join(t.name for t in tools) + '; do command -v "$c" >/dev/null 2>&1 && echo "has $c"; done; echo end'
    Path(cfg.state_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tools-", dir=cfg.state_dir) as empty:
        result = await run_sandboxed(Path(empty), script, timeout=20, max_output_bytes=20_000, tools=tool_dirs(cfg.tool_dirs))
    lines = result.output.splitlines()
    if result.timed_out or "end" not in lines:
        raise RuntimeError(failed_start(result) or "the sandbox did not answer")
    found = {line[4:] for line in lines if line.startswith("has ")}
    return [t for t in tools if t.name in found], [t for t in tools if t.name not in found]


def unseen_prefix(cfg: Config) -> Path | None:
    """Homebrew's folder when the sandbox does not show it (it is not among the tool directories), else None: what
    `brew install` puts there would stay missing for commands."""
    program = brew()
    if program is None:
        return None
    prefix = Path(os.path.realpath(program)).parent.parent
    shown = [Path(os.path.realpath(folder)) for folder in tool_dirs(cfg.tool_dirs)]
    return None if any(prefix.is_relative_to(folder) for folder in shown) else prefix


def install_line(missing) -> str:
    formulas = " ".join(dict.fromkeys(t.formula for t in missing))
    if brew():
        return f"brew install {formulas}"
    return f"install Homebrew (https://brew.sh, no root needed), then: brew install {formulas}"


def install(missing) -> int:
    """Run Homebrew for the missing tools, its output going to the terminal. 2 when there is no Homebrew."""
    program = brew()
    if program is None:
        return 2
    return subprocess.run([program, "install", *dict.fromkeys(t.formula for t in missing)]).returncode
