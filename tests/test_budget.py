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


async def test_the_model_is_told_when_three_quarters_of_the_steps_are_used(mock_server, tmp_path):
    script = [call("run", command=f"echo {i}") for i in range(7)] + [{"content": "done"}]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=8, check_ran_code=False)
    assert "6 of 8" in last_user(srv.requests[6]) and "6 of 8" not in last_user(srv.requests[5])
    assert out["messages"][-1].content == "done"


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
    assert steps_left({"run_model_call_count": 2}, 5) == 2 and steps_left({}, 3) == 2 and steps_left({"run_model_call_count": 2}, 3) == 0
