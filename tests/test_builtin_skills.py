"""The skills shipped with vigil: four short method skills. Every code snippet in them is parsed and run in the
sandbox, the way the model would run it, and every test recipe exits non-zero when a check fails."""
import re
from importlib.resources import files
from pathlib import Path

import pytest

from vigil.config import Config
from vigil.sandbox import run_sandboxed, sandbox_available
from vigil.skills import builtin_dir, find

NAMES = ["config-audit", "report-to-schema", "rule-evaluation", "verify-code"]
_FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.M | re.S)


def text(name):
    return (builtin_dir() / name / "SKILL.md").read_text(encoding="utf-8")


def snippets(name):
    return [(lang, code) for lang, code in _FENCE.findall(text(name))]


def builtins(tmp_path):
    (tmp_path / "ws").mkdir(exist_ok=True)
    return find(Config.load(None, workspace=tmp_path / "ws", skills="builtin")).skills


def test_the_four_method_skills_ship_and_load(tmp_path):
    skills = builtins(tmp_path)
    assert [s.name for s in skills] == NAMES
    for s in skills:
        assert s.source == "built-in" and s.loaded and not s.cut and not s.dropped
        assert 40 <= len(s.description) < 200 and not s.description.endswith("…")


def test_they_are_part_of_the_installed_package():
    for name in NAMES:
        assert files("vigil").joinpath("builtin_skills", name, "SKILL.md").is_file()


@pytest.mark.parametrize("name", NAMES)
def test_each_is_short_and_ends_with_a_stop_rule(name):
    lines = text(name).rstrip("\n").split("\n")
    assert len(lines) <= 60
    last = text(name).rstrip().rsplit("\n\n", 1)[1]
    assert last.startswith("Stop when ")


@pytest.mark.parametrize("name", NAMES)
def test_no_benchmark_names_and_no_tools_the_sandbox_may_lack(name):
    body = text(name).lower()
    for word in ("hard2", "chain", "pytest", "yq ", "kubectl", "gawk", "sshd", "opus", "benchmark"):
        assert word not in body, word
    assert not re.search(r"\b[a-h]\d\d\b", body)                  # no task identifiers such as a07


@pytest.mark.parametrize("name", NAMES)
def test_every_snippet_is_python_or_bash(name):
    assert snippets(name) and all(lang in ("python", "bash") for lang, _ in snippets(name))


# What each snippet gets to run: files to create, arguments, and what it must print and how it must exit. A snippet
# that needs nothing runs as it is and must exit 0.
REPORT_OK = '{"generated_at": "2026-01-02T03:04:05Z", "findings": [{"id": "F-1", "severity": "high", "first_seen": "2026-01-01T00:00:00Z"}, {"id": "F-2", "severity": "low", "first_seen": "2026-01-01T10:00:00Z"}]}'
REPORT_BAD = '{"generated_at": "2026-01-02T03:04:05Z", "findings": [{"id": "F-2", "severity": "high", "first_seen": "2026-01-01T00:00:00+02:00"}, {"id": "F-1", "severity": "urgent", "first_seen": "2026-01-01T00:00:00Z"}]}'
CONF = {"main.conf": "listen 80\nloglevel info\ninclude conf.d/*.conf\nlisten 8080  # later value\n",
        "conf.d/extra.conf": "loglevel debug\ntimeout 30\n"}
RUNS = {
    ("verify-code", 0): [({}, "", 0, ["all checks passed"])],
    ("rule-evaluation", 0): [({}, "", 0, [r"10\.0\.5\.7\s+443\s+1\s+allow", r"10\.0\.5\.7\s+22\s+2\s+deny",
                                         r"192\.0\.2\.1\s+80\s+3\s+allow", r"192\.0\.2\.1\s+22\s+default\s+deny"])],
    ("report-to-schema", 0): [({"report.json": REPORT_OK}, "report.json", 0, ["OK: 2 findings"]),
                              ({"report.json": REPORT_BAD}, "report.json", 1,
                               [r"first_seen '2026-01-01T00:00:00\+02:00'", "severity 'urgent'", "not sorted by id"])],
    ("config-audit", 0): [(CONF, "first main.conf", 0, [r"listen\s+80\s+main\.conf:1", r"loglevel\s+info\s+main\.conf:2",
                                                       r"timeout\s+30\s+conf\.d/extra\.conf:2"]),
                          (CONF, "last main.conf", 0, [r"listen\s+8080\s+main\.conf:4",
                                                      r"loglevel\s+debug\s+conf\.d/extra\.conf:1"])],
}


def all_snippets():
    return [(name, i) for name in NAMES for i in range(len(snippets(name)))]


def test_every_snippet_has_a_run():
    assert sorted(RUNS) == sorted(all_snippets())


async def run_snippet(tmp_path, lang, code, made, args):
    box = tmp_path / "box"
    box.mkdir(parents=True)
    for path, content in made.items():
        (box / path).parent.mkdir(parents=True, exist_ok=True)
        (box / path).write_text(content)
    script = "snippet.py" if lang == "python" else "snippet.sh"
    (box / script).write_text(code)
    command = f"python3 {script} {args}" if lang == "python" else f"bash -n {script} && bash {script} {args}"
    return await run_sandboxed(box, command, timeout=30, memory_mb=1024, processes=64)


@pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
@pytest.mark.parametrize("name, index", all_snippets())
async def test_every_snippet_parses_and_runs_in_the_sandbox(tmp_path, name, index):
    lang, code = snippets(name)[index]
    for case, (made, args, exit_code, expected) in enumerate(RUNS[(name, index)]):
        result = await run_snippet(tmp_path / str(case), lang, code, made, args)
        assert result.exit_code == exit_code, result.output
        for pattern in expected:
            assert re.search(pattern, result.output), (pattern, result.output)


@pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
async def test_the_test_harness_exits_non_zero_and_names_every_failure(tmp_path):
    [(lang, code)] = snippets("verify-code")
    failing = code.replace('print(', 'check("forced one", 1, 2)\ncheck("forced two", "a", "b")\nprint(', 1)
    result = await run_snippet(tmp_path, lang, failing, {}, "")
    assert result.exit_code == 1 and "forced one: got 1, want 2" in result.output and "forced two" in result.output
