"""DeliverableCheck: before a final answer is accepted, files the request asks for must exist, and files written in
this run (and the requested ones) must parse. Problems go back to the model once, while at least two calls remain."""
import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from tests.test_agent import call
from vigil.agent import build_agent
from vigil.config import Config
from vigil.deliverables import broken, headed, named
from vigil.events import stream_events
from vigil.sandbox import sandbox_available


@pytest.mark.parametrize("request_text, paths", [
    ("Audit the hosts and write the result to `report.json`.", ["report.json"]),
    ("Save the findings as findings.yaml please", ["findings.yaml"]),
    ("Create `out/summary.md` with one row per host.", ["out/summary.md"]),
    ("create scripts/check.sh that exits 1 on a weak cipher", ["scripts/check.sh"]),
    ("Write a script `audit.py` that reads `hosts.txt`.", ["audit.py"]),
    ("Generate a SARIF report in `results.sarif`.", ["results.sarif"]),
    ("Put the rules into a file named waf.rules", ["waf.rules"]),
    ("Write `a.json`. Then write the summary to b.md", ["a.json", "b.md"]),
    ("1. **An audit**: every violation in what is deployed, written to `report.json` in the repository root.", ["report.json"]),
    ("The findings are saved as findings.yaml and reviewed tomorrow.", ["findings.yaml"]),
])
def test_files_the_request_asks_for_are_found(request_text, paths):
    assert named(request_text) == paths


@pytest.mark.parametrize("request_text", [
    "Read `config.yaml` and list the weak ciphers.",
    "Update `nginx.conf` so that TLS 1.0 is off.",
    "Write a summary of `report.json` for the team.",
    "Do not create `debug.log` or any other file.",
    "Don't write anything to `state.json`.",
    "If there are findings, write them to `findings.json`.",
    "You may save notes as notes.md.",
    "Write the list to /etc/hosts.txt",
    "Save it to `../outside.json`.",
    "Write it to ~/report.json",
    "Fetch https://example.com/feed.json and write a short summary.",
    "Check the hosts.",
])
def test_inputs_conditions_negations_and_paths_outside_the_workspace_are_not_deliverables(request_text):
    assert named(request_text) == []


@pytest.mark.parametrize("request_text, paths", [
    ("## 1. `report.json` (workspace root)\n\nOne JSON object.", ["report.json"]),
    ("Intro.\n\n## report.json\n\ntext\n\n### 2. `summary.csv` (в корне рабочей папки)\n", ["summary.csv"]),
    ("# Task\n\n## What to hand in\n\n### report.json\n\ntext\n\n### `notes/summary.md`\n", ["report.json", "notes/summary.md"]),
    ("## Что нужно сдать\n\n### `out.yaml`\n\n## Справка\n\n### `inventory.csv`\n", ["out.yaml"]),
    ("Why does this crash?\n\n## app.py\n\n```python\nprint(1)\n```\n\n## config.yaml\n\n```yaml\na: 1\n```\n", []),
    ("## Inputs\n\n### hosts.csv\n\n## Outputs\n\n### report.json\n", ["report.json"]),
    ("### 3) out/rules.yaml\n", ["out/rules.yaml"]),
    ("## inventory.csv: the input\n## How to read `config.yaml`\n# Notes\n## `remediation/<host>/...`\n", []),
    ("Text that mentions ## report.json in a line\n```\n## inside.json\n```\n", []),
    ("## ../outside.json\n## /etc/passwd.txt\n", []),
])
def test_a_heading_that_is_only_a_file_name_names_a_file_the_request_describes(request_text, paths):
    assert headed(request_text) == paths


@pytest.mark.parametrize("request_text, paths", [
    ("## Что нужно сдать\n\n### 3. `remediation/<host>/...` — исправленные файлы\n", ["remediation/"]),
    ("### 1. `report.json` (root)\n\n### 2. `out/rules/`\n\n### 3. `patches/*.diff`: one per finding\n",
     ["report.json", "out/rules/", "patches/"]),
    ("## Deliverables\n\n### `containment/`\n", ["containment/"]),
    ("## Layout\n\n### `hosts/<host>/etc/`\n", []),                            # neither numbered nor to hand in
    ("### 1. remediation/\n### 2. `../out/`\n### 3. `/etc/ssh/`\n### 4. `~/notes/`\n", []),   # no backticks; outside
    ("### 1. `logs/`\n\nThe collector put them under `evidence/logs/`.\n", []),   # it lives elsewhere: an input
    ("### 1. `fixes/` and `report.json`\n", []),
])
def test_a_heading_that_is_a_directory_names_a_directory_the_request_asks_for(request_text, paths):
    assert headed(request_text) == paths


needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


@needs_sandbox
async def test_broken_files_are_reported_with_the_parser_line_and_good_files_are_not(tmp_path):
    files = {
        "a.json": '{"a": 1,\n "b": }\n', "ok.json": '{"a": 1}',
        "b.yaml": "a: 1\nb: [1, 2\n", "ok.yaml": "a: !Ref Thing\n---\nb: 2\n",         # tags of CloudFormation parse
        "chart.yaml": "name: {{ .Values.name }}\n",                                    # a template is not checked
        "c.py": "def f(:\n    pass\n", "ok.py": "import os\nprint(os.sep)\n",
        "d.sh": "if true; then\n  echo hi\n", "ok.sh": "set -e\necho hi\n",
        "e.toml": "a = 1\nb = \n", "ok.toml": "a = 1\n",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    cfg = Config.load(None, workspace=tmp_path)
    got = await broken(cfg, ["/" + name for name in files] + ["/missing.json", "/notes.txt"])
    assert set(got) == {"/a.json", "/b.yaml", "/c.py", "/d.sh", "/e.toml"}
    assert got["/a.json"].startswith("line 2 does not parse as JSON: Expecting value")
    assert got["/b.yaml"].startswith("line ") and "does not parse as YAML" in got["/b.yaml"]
    assert got["/c.py"].startswith("line 1 does not parse as Python")
    assert "does not parse as bash" in got["/d.sh"] and got["/e.toml"].startswith("line 2 does not parse as TOML")
    assert all(len(text) <= 160 and "\n" not in text for text in got.values())


@needs_sandbox
async def test_files_are_parsed_in_the_sandbox_not_in_the_vigil_process(tmp_path, monkeypatch):
    import vigil.deliverables
    seen = []
    real = vigil.deliverables.run_sandboxed

    async def spy(workspace, command, **kw):
        seen.append(command)
        return await real(workspace, command, **kw)

    monkeypatch.setattr(vigil.deliverables, "run_sandboxed", spy)
    (tmp_path / "a.json").write_text("{")
    assert set(await broken(Config.load(None, workspace=tmp_path), ["/a.json"])) == {"/a.json"} and len(seen) == 1


async def run(mock_server, tmp_path, script, request, **settings):
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, **{"check_ran_code": False, **settings})
    agent = build_agent(cfg, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    events = [e async for e in stream_events(agent, {"messages": [HumanMessage(request)]}, thread)]
    return events, srv, agent, thread


def notes(srv):
    return list(dict.fromkeys(m["content"] for r in srv.requests for m in r["messages"]
                              if m["role"] == "user" and m["content"].startswith("Before this answer is accepted")))


WRITE_REPORT = "Audit the hosts and write the result to `report.json`."


@needs_sandbox
async def test_a_missing_requested_file_goes_back_to_the_model_once_with_its_name(mock_server, tmp_path):
    script = [{"content": "Done."}, call("write_file", file_path="/report.json", content='{"hosts": []}'),
              {"content": "Done, report.json written."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, WRITE_REPORT)
    assert len(srv.requests) == 3 and (tmp_path / "report.json").exists()
    assert notes(srv) == ["Before this answer is accepted:\n"
                          "- The request asks for `report.json`, which does not exist in the workspace.\n"
                          "Fix this, then give the final answer again."]
    assert {"type": "check", "kind": "deliverables",
            "unmet": ["`report.json` does not exist in the workspace"]} in events
    assert [e["text"] for e in events if e["type"] == "answer"] == ["Done, report.json written."]


@needs_sandbox
async def test_a_written_file_that_does_not_parse_goes_back_with_the_parser_line(mock_server, tmp_path):
    script = [call("write_file", file_path="/deploy.yaml", content="a: 1\nb: [1, 2\n"), {"content": "Written."},
              call("write_file", file_path="/deploy.yaml", content="a: 1\nb: [1, 2]\n"), {"content": "Fixed."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, "Fix the deployment file.")
    assert len(srv.requests) == 4
    [note] = notes(srv)
    assert "- `/deploy.yaml` line " in note and "does not parse as YAML" in note and note.endswith("give the final answer again.")


@needs_sandbox
async def test_a_requested_file_made_by_a_command_must_parse_too(mock_server, tmp_path):
    script = [call("run", command="echo '{\"a\": 1,}' > report.json"), {"content": "Done."}, {"content": "Done anyway."}]
    _, srv, _, _ = await run(mock_server, tmp_path, script, WRITE_REPORT)
    [note] = notes(srv)
    assert "- `report.json` line 1 does not parse as JSON" in note


@needs_sandbox
async def test_only_one_round_per_run_and_a_new_request_gets_its_own(mock_server, tmp_path):
    script = [{"content": "Done."}, {"content": "Still done."}, {"content": "Done 2."}, {"content": "Done 3."}]
    events, srv, agent, thread = await run(mock_server, tmp_path, script, WRITE_REPORT)
    assert len(srv.requests) == 2 and len(notes(srv)) == 1
    _ = [e async for e in stream_events(agent, {"messages": [HumanMessage(WRITE_REPORT)]}, thread)]
    assert len(srv.requests) == 4


@needs_sandbox
@pytest.mark.parametrize("settings", [{"run_limit": 2}, {"answer_checks": False}])
async def test_no_note_when_fewer_than_two_calls_remain_or_the_checks_are_off(mock_server, tmp_path, settings):
    _, srv, _, _ = await run(mock_server, tmp_path, [{"content": "Done."}, {"content": "again"}], WRITE_REPORT, **settings)
    assert len(srv.requests) == 1 and not notes(srv)


@needs_sandbox
async def test_a_clean_run_and_an_answer_that_asks_the_engineer_something_pass_without_a_call(mock_server, tmp_path):
    script = [call("write_file", file_path="/report.json", content='{"hosts": []}'), {"content": "Done."}]
    _, srv, _, _ = await run(mock_server, tmp_path, script, WRITE_REPORT)
    assert len(srv.requests) == 2
    (tmp_path / "x").mkdir()
    _, srv, _, _ = await run(mock_server, tmp_path / "x", [{"content": "Which hosts do you mean?"}], WRITE_REPORT)
    assert len(srv.requests) == 1


@needs_sandbox
async def test_a_requested_file_the_model_wrote_is_reported_once(mock_server, tmp_path):
    script = [call("write_file", file_path="/report.json", content='{"a": 1,}'), {"content": "Done."}, {"content": "ok"}]
    _, srv, _, _ = await run(mock_server, tmp_path, script, WRITE_REPORT)
    [note] = notes(srv)
    assert note.count("does not parse as JSON") == 1


HEADED = ("Audit the fleet.\n\n## What to hand in\n\n### 1. `report.json` (workspace root)\n\n```json\n"
          '{"audit_date": "2026-12-01", "hosts": [{"host": "srv-00", "compliant": false}]}\n```\n\nThanks!')


@needs_sandbox
async def test_a_file_named_only_by_a_heading_must_exist(mock_server, tmp_path):
    script = [{"content": "Done."}, call("write_file", file_path="/report.json",
                                         content='{"audit_date": "x", "hosts": []}'), {"content": "Written."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, HEADED)
    assert notes(srv) == ["Before this answer is accepted:\n"
                          "- The request asks for `report.json`, which does not exist in the workspace.\n"
                          "Fix this, then give the final answer again."]
    assert [e["text"] for e in events if e["type"] == "answer"] == ["Written."]


@needs_sandbox
async def test_a_file_in_another_shape_than_the_example_of_the_request_goes_back_once(mock_server, tmp_path):
    keyed = json.dumps({"audit_date": "x", "hosts": {"srv-01": {"compliant": True}}})
    listed = json.dumps({"audit_date": "x", "hosts": [{"host": "srv-01", "compliant": True}]})
    script = [call("run", command=f"echo '{keyed}' > report.json"), {"content": "Done."},
              call("write_file", file_path="/report.json", content=listed), {"content": "Fixed."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, HEADED)
    assert notes(srv) == ["Before this answer is accepted:\n"
                          "- `report.json`: `hosts` is an object; the request's example shows a list there.\n"
                          "Fix this, then give the final answer again."]
    assert len(srv.requests) == 4 and [e["text"] for e in events if e["type"] == "answer"] == ["Fixed."]
    assert not any(e.get("left") for e in events if e["type"] == "check")


@needs_sandbox
async def test_a_missing_key_of_the_example_is_named_with_a_word_on_sample_keys(mock_server, tmp_path):
    script = [call("write_file", file_path="/report.json", content='{"hosts": [{"name": "a", "compliant": true}]}'),
              {"content": "Done."}, {"content": "Done."}]
    _, srv, _, _ = await run(mock_server, tmp_path, script, HEADED)
    [note] = notes(srv)
    assert "- `report.json`: there is no `audit_date`, which the request's example has." in note
    assert "- `report.json`: `hosts[0]` has no `host`, which the entries of the request's example have." in note
    assert "A key of the example that is only sample data need not be in the file." in note


FIXES = "Harden the hosts.\n\n## What to hand in\n\n### 1. `remediation/<host>/...` — the corrected files\n\nOne per finding."


@needs_sandbox
@pytest.mark.parametrize("first", [None, "mkdir remediation"])
async def test_a_requested_directory_that_is_missing_or_empty_goes_back(mock_server, tmp_path, first):
    script = ([call("run", command=first)] if first else []) + [
        {"content": "Done."}, call("write_file", file_path="/remediation/app-01/etc/sysctl.conf", content="a = 1\n"),
        {"content": "Written."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, FIXES)
    assert notes(srv) == ["Before this answer is accepted:\n"
                          "- The request asks for `remediation/`, which does not exist in the workspace or is empty.\n"
                          "Fix this, then give the final answer again."]
    assert [e["text"] for e in events if e["type"] == "answer"] == ["Written."]


@needs_sandbox
async def test_a_requested_directory_with_a_file_in_it_is_there(mock_server, tmp_path):
    script = [call("write_file", file_path="/remediation/app-01/etc/sysctl.conf", content="a = 1\n"), {"content": "Done."}]
    _, srv, _, _ = await run(mock_server, tmp_path, script, FIXES)
    assert len(srv.requests) == 2 and not notes(srv)


@needs_sandbox
async def test_a_directory_that_held_files_before_the_request_is_not_asked_for(mock_server, tmp_path):
    (tmp_path / "remediation" / "old").mkdir(parents=True)
    (tmp_path / "remediation" / "old" / "x.conf").write_text("a\n")
    _, srv, _, _ = await run(mock_server, tmp_path, [{"content": "They are from last time."}], FIXES)
    assert len(srv.requests) == 1 and not notes(srv)


@needs_sandbox
async def test_a_file_under_a_heading_that_was_there_before_the_request_is_an_input_and_is_left_alone(mock_server, tmp_path):
    (tmp_path / "report.json").write_text('{"hosts": {"not": "the shape"}, "broken": ')
    _, srv, _, _ = await run(mock_server, tmp_path, [{"content": "It describes last week's audit."}], HEADED)
    assert len(srv.requests) == 1 and not notes(srv)


@needs_sandbox
@pytest.mark.parametrize("settings, requests", [({}, 2), ({"run_limit": 2}, 1)])
async def test_what_can_no_longer_be_sent_back_is_told_to_the_engineer(mock_server, tmp_path, settings, requests):
    events, srv, _, _ = await run(mock_server, tmp_path, [{"content": "Done."}, {"content": "All files are written."}],
                                  WRITE_REPORT, **settings)
    assert len(srv.requests) == requests
    assert [e for e in events if e["type"] == "check" and e.get("left")] == [
        {"type": "check", "kind": "deliverables", "unmet": ["`report.json` does not exist in the workspace"], "left": True}]
