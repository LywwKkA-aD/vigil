"""Review of the requested-file checks (shape.py, deliverables.headed, the late notes): requests where an example or a
heading would be attached to the wrong file, a correct file flagged, a large request stalled, a model-written summary
read as the request, and problems reported as left although the answer went back to the model."""
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.test_agent import call
from tests.test_deliverables import needs_sandbox, run
from vigil.compact import REQUEST, SUMMARY
from vigil.config import Config
from vigil.deliverables import DeliverableCheck, headed, still_missing
from vigil.shape import examples


@pytest.mark.parametrize("request_text, paths", [
    # an input whose name is not a .json name, or is written with ./, between the requested file and the example
    ("Write the summary to `report.json`.\n\nThe input `events.jsonl` has lines like:\n\n```json\n"
     '{"ts": 1, "event": "login"}\n```\n', ["report.json"]),
    ("Write the summary to `report.json`.\n\nThe input `./events.json` looks like:\n\n```json\n"
     '{"events": []}\n```\n', ["report.json"]),
    # another section starts between the file's heading and the example
    ("### 1. `report.json`\n\nOne object, see the API.\n\n### 2. The API\n\n```json\n"
     '{"items": []}\n```\n', ["report.json"]),
    # the example shows one entry of the file, not the file
    ("Write `findings.json`, a list. Each entry looks like:\n\n```json\n"
     '{"rule": "x", "line": 3}\n```\n', ["findings.json"]),
    ('Write `findings.json` as a list of findings, each like `{"rule": "x", "line": 3}`.', ["findings.json"]),
    # a counter-example
    ("Write `report.json`. It must not look like this:\n\n```json\n"
     '{"hosts": {"a": {}}}\n```\n', ["report.json"]),
    # what an API returns is an input, not the file
    ("Write the results to `report.json`.\n\nThe API returns:\n\n```json\n"
     '{"data": [{"id": 1}]}\n```\n', ["report.json"]),
])
def test_an_example_that_is_not_clearly_the_requested_files_gives_no_shape(request_text, paths):
    assert examples(request_text, paths) == {}


def test_the_example_under_a_name_goes_to_that_file_and_not_to_another_with_the_same_base_name():
    request_text = ("Write the per-host details to `hosts/report.json` and the overall summary to `report.json`.\n\n"
                    '### report.json\n\n```json\n{"total": 1}\n```\n')
    assert "hosts/report.json" not in examples(request_text, ["hosts/report.json", "report.json"])


def test_entries_of_two_kinds_in_the_example_demand_only_the_keys_they_share():
    request_text = ("Write `report.json`:\n\n```json\n"
                    '{"persistence": [{"type": "cron", "path": "/etc/x"}, {"type": "user", "name": "bob"}]}\n```\n')
    item = examples(request_text, ["report.json"])["report.json"]["keys"]["persistence"]["item"]
    assert set(item["keys"]) == {"type"}


def test_examples_still_found_where_they_clearly_belong():
    from tests.test_shape import FLEET, INCIDENT, INLINE
    assert list(examples(FLEET, ["report.json", "summary.csv"])) == ["report.json"]
    assert list(examples(INCIDENT, ["report.json"])) == ["report.json"]
    assert list(examples(INLINE, ["leak.json"])) == ["leak.json"]


@pytest.mark.parametrize("request_text", [
    "Find why the service fails.\n\n## access.log\n\nThe log is in `logs/access.log`.\n",
    "## `events.json`\n\nDownload it from https://example.com/data/events.json first.\n",
    "## config.yaml\n\nThe deployed one is /etc/app/config.yaml; do not change it.\n",
])
def test_a_heading_for_a_file_that_the_request_places_elsewhere_names_no_requested_file(request_text):
    assert headed(request_text) == []


def test_a_heading_for_a_file_mentioned_again_in_the_same_place_still_counts():
    assert headed("## 1. report.json\n\nWrite it as `./report.json`.\n") == ["report.json"]


@pytest.mark.parametrize("request_text", [
    "```x\n" * 20_000,                                          # fences that never close
    '`{"a": 1}` report.json ' * 8_000,                          # many inline objects on one line
])
def test_a_large_request_is_read_in_linear_time(request_text):
    started = time.monotonic()
    examples(request_text, ["report.json"])
    headed(request_text)
    assert time.monotonic() - started < 2


REQUEST_TEXT = "Audit the hosts and write the result to `report.json`."


def summary(text: str = REQUEST_TEXT) -> HumanMessage:
    """The head of a conversation whose request a compaction replaced: the model wrote the summary."""
    body = ("[The earlier part of this session was replaced by the summary below.]\n\nREQUEST:\naudit\nOPEN:\n"
            "Next, save the open questions to `questions.md` and write the scratch data to `scratch.json`.\n\n"
            "The engineer's latest request, word for word:\n" + text)
    return HumanMessage(body, additional_kwargs={SUMMARY: True, REQUEST: text})


def test_the_late_notes_take_the_requested_files_from_the_request_not_from_the_summary(tmp_path):
    cfg = Config.load(None, workspace=tmp_path)
    assert still_missing(cfg, {"messages": [summary(), AIMessage("working", id="a1")]}) == ["report.json"]


class Runtime:
    def __init__(self):
        self.events = []

    def stream_writer(self, event):
        self.events.append(event)


@needs_sandbox
async def test_the_check_after_a_compaction_reads_the_request_not_the_summary(tmp_path):
    (tmp_path / "report.json").write_text('{"hosts": []}')
    check, runtime = DeliverableCheck(Config.load(None, workspace=tmp_path), 150), Runtime()
    state = {"messages": [summary(), AIMessage("Done.", id="a1")], "vigil_steps": 10}
    assert await check.aafter_model(state, runtime) is None and runtime.events == []


@needs_sandbox
async def test_problems_are_not_told_as_left_when_another_check_sends_the_answer_back(mock_server, tmp_path):
    request_text = "Write the fix script to `fix.py`. Write the result to `report.json`."
    script = [{"content": "Done."},                                                    # deliverables: report.json missing
              call("write_file", file_path="/fix.py", content="print(1)\n"),
              {"content": "Done."},                         # report.json still missing: left? the code check sends it back
              call("write_file", file_path="/report.json", content="{}"),
              call("run", command="python3 fix.py"),
              {"content": "All done."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, request_text, check_ran_code=True)
    assert [e["text"] for e in events if e["type"] == "answer"] == ["All done."] and (tmp_path / "report.json").exists()
    assert not [e for e in events if e["type"] == "check" and e.get("left")]


@needs_sandbox
async def test_problems_of_the_answer_that_stands_are_still_told_as_left(mock_server, tmp_path):
    script = [{"content": "Done."}, {"content": "All files are written."}]
    events, _, _, _ = await run(mock_server, tmp_path, script, "Audit the hosts and write the result to `report.json`.",
                                check_ran_code=True)
    assert [e for e in events if e["type"] == "check" and e.get("left")] == [
        {"type": "check", "kind": "deliverables", "unmet": ["`report.json` does not exist in the workspace"], "left": True}]
