import pytest

from tests.test_agent import call, start
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def last_user(request) -> str:
    return next(m["content"] for m in reversed(request["messages"]) if m["role"] == "user")


async def test_the_last_step_of_a_run_asks_for_the_answer_instead_of_stopping_without_one(mock_server, tmp_path):
    script = [call("run", command="echo 1"), call("run", command="echo 2"), call("run", command="echo 3"),
              {"content": "Here is what I found."}]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=4, check_ran_code=False)
    assert out["messages"][-1].content == "Here is what I found."
    assert "last step" in last_user(srv.requests[3]) and "last step" not in last_user(srv.requests[2])
    assert all("last step" not in str(m.content) for m in out["messages"])        # the reminder is not kept in the history


async def test_a_tool_call_on_the_last_step_is_not_run_and_the_model_is_asked_once_more_without_tools(mock_server, tmp_path):
    script = [call("run", command="echo 1"), call("run", command="echo 2"), call("run", command="echo 3"),
              call("run", command="echo should-not-run > marker.txt"), {"content": "Forced answer."}]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=4, check_ran_code=False)
    assert out["messages"][-1].content == "Forced answer." and not (tmp_path / "marker.txt").exists()
    assert not srv.requests[4].get("tools") and srv.requests[3].get("tools")


@pytest.mark.parametrize("limit, notes", [
    (60, {25: "checkpoint", 50: "late", 55: "near", 59: "last"}),
    (150, {25: "checkpoint", 50: "checkpoint", 75: "late", 100: "late", 125: "late", 145: "near", 149: "last"}),
    (30, {25: "near", 29: "last"}),                   # no checkpoint once the end is near
    (20, {15: "near", 19: "last"}),
])
async def test_a_neutral_checkpoint_every_25_calls_and_a_note_when_5_are_left(mock_server, tmp_path, limit, notes):
    script = [call("ls", path="/") for _ in range(limit - 1)] + [{"content": "done"}]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=limit, check_ran_code=False)
    assert out["messages"][-1].content == "done" and len(srv.requests) == limit
    marks = {"checkpoint": "model calls used. Say in one line what the request still needs",
             "late": "Write a first complete version of everything that does not exist yet",
             "near": "5 model calls are left", "last": "last step"}
    for used, request in enumerate(srv.requests):
        note = last_user(request)
        seen = {kind for kind, mark in marks.items() if mark in note}
        assert seen == ({notes[used]} if used in notes else set()), (used, note)
    if limit == 60:
        assert "[Step budget] 25 of 60 model calls used." in last_user(srv.requests[25])
        assert "[Step budget] 50 of 60 model calls used, 10 are left." in last_user(srv.requests[50])
    stored = " ".join(str(m.content) for m in out["messages"])
    assert "[Step budget]" not in stored                                  # the notes are not kept in the history


def test_the_budget_notes_do_not_hurry_the_model():
    from vigil.budget import CHECKPOINT, LATE, NEAR
    for note in (CHECKPOINT, LATE, NEAR):
        assert "hurry" not in note.lower() and "cleaner" not in note.lower() and "rewrite" not in CHECKPOINT.lower()
    assert "Do not rewrite what already passes" in LATE          # the second half is for delivering, not for redoing
    # asked at two thirds only, a long task had 25 calls left for three deliverables; told "before you investigate
    # further", the model first made "one big information-gathering batch" of 25 calls
    assert "with your next tool calls" in LATE and "Put your best current reading where a fact is still open" in LATE
    assert "Do not start rewriting anything that already passes" in NEAR


async def test_file_tools_and_commands_see_the_same_tmp(mock_server, tmp_path):
    script = [call("write_file", file_path="/tmp/note.txt", content="from the file tool\n"), call("run", command="cat /tmp/note.txt"),
              call("run", command="echo from-a-command > /tmp/back.txt"), call("read_file", file_path="/tmp/back.txt"), {"content": "ok"}]
    _, _, _, srv = await start(mock_server, tmp_path, script, check_ran_code=False)
    assert "from the file tool" in srv.requests[2]["messages"][-1]["content"]
    assert "from-a-command" in srv.requests[4]["messages"][-1]["content"]
    assert not (tmp_path / "tmp").exists()


def test_the_last_step_message_puts_the_requested_format_above_its_own_note():
    from vigil.budget import LAST
    assert "output only that and nothing else" in LAST and "Only when the request set no format" in LAST


async def test_a_check_after_the_last_step_answer_cannot_end_the_run_without_an_answer(mock_server, tmp_path):
    # the code was never run, so the check would send the answer back; on the last step there is no call left for that
    from vigil.config import Config
    from vigil.headless import run_task
    srv = await mock_server([call("write_file", file_path="/a.py", content="print(1)\n"),
                             call("write_file", file_path="/b.py", content="print(2)\n"),
                             {"content": "Here it is."}, {"content": "should not be asked"}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url, run_limit=3), "write them")
    assert result["answer"] == "Here it is." and result["error"] is None and len(srv.requests) == 3


@pytest.mark.parametrize("limit, sent_back", [(5, True), (4, False)])
async def test_a_check_sends_an_answer_back_only_while_two_model_calls_are_left(mock_server, tmp_path, limit, sent_back):
    script = [call("write_file", file_path="/a.py", content="print(1)\n"), call("write_file", file_path="/b.py", content="2"),
              {"content": "First."}, call("run", command="python3 a.py"), {"content": "Second."}]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=limit)
    assert out["messages"][-1].content == ("Second." if sent_back else "First.")
    assert len(srv.requests) == (5 if sent_back else 3)


def test_steps_left_counts_the_reply_being_checked_as_used():
    from vigil.checks import steps_left
    assert steps_left({"vigil_steps": 3}, 5) == 2 and steps_left({}, 3) == 2 and steps_left({"vigil_steps": 3}, 3) == 0


async def ask(mock_server, tmp_path, script, request, **cfg):
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from vigil.agent import build_agent
    from vigil.config import Config
    srv = await mock_server(script)
    agent = build_agent(Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, **cfg), InMemorySaver())
    out = await agent.ainvoke({"messages": [HumanMessage(request)]}, {"configurable": {"thread_id": "t"}})
    return out, srv


REPORT = "Audit the hosts.\n\n## 1. `report.json` (workspace root)\n\nOne object.\n\nAlso write the totals to `summary.csv`."


async def test_the_late_notes_name_the_requested_files_that_do_not_exist_yet(mock_server, tmp_path):
    script = [call("ls", path="/") for _ in range(7)] + [{"content": "done"}]
    out, srv = await ask(mock_server, tmp_path, script, REPORT, run_limit=8)
    near, last = last_user(srv.requests[3]), last_user(srv.requests[7])
    assert "5 model calls are left" in near and near.endswith("Not in the workspace yet: `summary.csv`, `report.json`.")
    assert "last step" in last and ("`summary.csv` and `report.json` do not exist in the workspace and can no longer be written: "
                                    "say so in the answer") in last
    assert "Not in the workspace yet" not in last_user(srv.requests[2])


async def test_a_file_that_exists_is_not_named_and_the_early_checkpoint_stays_neutral(mock_server, tmp_path):
    script = ([call("write_file", file_path="/report.json", content="{}"), call("write_file", file_path="/summary.csv", content="a\n")]
              + [call("ls", path="/") for _ in range(57)] + [{"content": "done"}])
    out, srv = await ask(mock_server, tmp_path, script, REPORT, run_limit=60)
    for used in (25, 50, 55, 59):
        assert "Not in the workspace yet" not in last_user(srv.requests[used]) and "do not exist" not in last_user(srv.requests[used])


async def test_the_late_checkpoint_names_what_is_missing_and_the_neutral_one_does_not(mock_server, tmp_path):
    script = [call("ls", path="/") for _ in range(59)] + [{"content": "done"}]
    out, srv = await ask(mock_server, tmp_path, script, REPORT, run_limit=60)
    assert "Not in the workspace yet" not in last_user(srv.requests[25])
    assert last_user(srv.requests[50]).endswith("Not in the workspace yet: `summary.csv`, `report.json`.")


FLEET = REPORT + "\n\n## 2. `fixes/<host>/...` — the corrected files\n"


async def test_from_half_of_the_budget_on_every_call_names_what_is_still_missing(mock_server, tmp_path):
    script = ([call("ls", path="/") for _ in range(12)]
              + [call("write_file", file_path="/report.json", content="{}"), call("write_file", file_path="/summary.csv", content="a\n")]
              + [call("ls", path="/") for _ in range(2)] + [call("write_file", file_path="/fixes/a/x.conf", content="a\n")]
              + [call("ls", path="/") for _ in range(2)] + [{"content": "done"}])
    out, srv = await ask(mock_server, tmp_path, script, FLEET, run_limit=24)
    assert out["messages"][-1].content == "done" and len(srv.requests) == 20
    for used in range(12):
        assert "[Step budget]" not in last_user(srv.requests[used]), used
    assert last_user(srv.requests[12]) == ("[Step budget] 12 model calls are left, and `summary.csv`, `report.json` and `fixes/` "
                                           "are not in the workspace yet. Write a first version now, from what you have "
                                           "established, and correct it as you check further.")
    assert "9 model calls are left, and `fixes/` is not in the workspace yet." in last_user(srv.requests[15])
    assert "[Step budget]" not in last_user(srv.requests[17]) and "[Step budget]" not in last_user(srv.requests[18])
    assert "[Step budget]" not in " ".join(str(m.content) for m in out["messages"])


async def test_the_reminder_does_not_replace_a_checkpoint_or_the_note_before_the_end(mock_server, tmp_path):
    script = [call("ls", path="/") for _ in range(59)] + [{"content": "done"}]
    out, srv = await ask(mock_server, tmp_path, script, REPORT, run_limit=60)
    assert "[Step budget]" not in last_user(srv.requests[29])
    assert "Write a first version now" in last_user(srv.requests[30]) and "Write a first version now" in last_user(srv.requests[56])
    for used in (50, 55, 59):
        assert "Write a first version now" not in last_user(srv.requests[used]), used
    assert last_user(srv.requests[50]).endswith("Not in the workspace yet: `summary.csv`, `report.json`.")


async def test_no_reminder_when_the_request_names_no_file(mock_server, tmp_path):
    script = [call("ls", path="/") for _ in range(19)] + [{"content": "done"}]
    out, srv = await ask(mock_server, tmp_path, script, "Audit the hosts.", run_limit=20)
    assert [used for used, r in enumerate(srv.requests) if "[Step budget]" in last_user(r)] == [15, 19]


async def test_a_run_that_uses_its_whole_budget_of_150_calls_ends_with_its_answer_not_with_a_graph_error(mock_server, tmp_path):
    # every model call costs one graph step per middleware hook; the graph's own step limit has to leave room for all of them
    from vigil.config import Config
    from vigil.headless import run_task
    srv = await mock_server([call("ls", path="/") for _ in range(149)] + [{"content": "done"}])
    result = await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url, run_limit=150), "look around")
    assert result["error"] is None and result["answer"] == "done" and len(srv.requests) == 150
