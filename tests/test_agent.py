import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from vigil.agent import REFUSED_AGAIN, build_agent
from vigil.refusal import NO_TERMINAL, REJECTED
from vigil.config import Config
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{name}-{len(json.dumps(args))}", "name": name, "arguments": json.dumps(args)}]}


async def start(mock_server, tmp_path, script, session_allow=None, **cfg):
    srv = await mock_server(script)
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, **cfg)
    agent = build_agent(config, InMemorySaver(), session_allow=session_allow)
    thread = {"configurable": {"thread_id": "t"}}
    out = await agent.ainvoke({"messages": [HumanMessage("go")]}, thread)
    return agent, thread, out, srv


async def test_write_then_execute_then_answer(mock_server, tmp_path):
    script = [call("write_file", file_path="/hello.py", content="print('hi from file')\n"),
              call("run", command="python3 hello.py"), {"content": "done"}]
    _, _, out, srv = await start(mock_server, tmp_path, script)
    assert (tmp_path / "hello.py").read_text() == "print('hi from file')\n"
    assert out["messages"][-1].content == "done"
    tool_results = [m["content"] for m in srv.requests[2]["messages"] if m["role"] == "tool"]
    assert "hi from file" in tool_results[-1] and "exit code 0" in tool_results[-1]


async def test_history_is_append_only_and_tools_and_system_prompt_never_change(mock_server, tmp_path):
    script = [call("ls", path="/"), call("run", command="echo one"), call("run", command="echo two"), {"content": "done"}]
    _, _, _, srv = await start(mock_server, tmp_path, script)
    reqs = srv.requests
    assert len(reqs) == 4
    for earlier, later in zip(reqs, reqs[1:]):
        assert later["messages"][:len(earlier["messages"])] == earlier["messages"]
        assert later["tools"] == earlier["tools"]
    system = reqs[0]["messages"][0]
    assert system["role"] == "system" and "2026" not in system["content"]
    names = sorted(t["function"]["name"] for t in reqs[0]["tools"])
    assert names == ["edit_file", "glob", "grep", "ls", "read_file", "run", "run_host", "write_file"]   # no index: no lookup


async def test_run_host_waits_for_approval_and_runs_after_it(mock_server, tmp_path):
    script = [call("run_host", command="echo from-host > host.txt"), {"content": "done"}]
    agent, thread, out, srv = await start(mock_server, tmp_path, script)
    pending = out["__interrupt__"]
    assert len(pending) == 1 and pending[0].value["name"] == "run_host"
    assert pending[0].value["args"] == {"command": "echo from-host > host.txt"}
    assert not (tmp_path / "host.txt").exists()
    out = await agent.ainvoke(Command(resume={pending[0].id: {"type": "approve"}}), thread)
    assert (tmp_path / "host.txt").read_text() == "from-host\n" and out["messages"][-1].content == "done"


async def test_rejected_run_host_does_not_run_and_the_model_is_told(mock_server, tmp_path):
    script = [call("run_host", command="echo x > host.txt"), {"content": "understood"}]
    agent, thread, out, srv = await start(mock_server, tmp_path, script)
    pending = out["__interrupt__"]
    out = await agent.ainvoke(Command(resume={pending[0].id: {"type": "reject", "message": "not on this host"}}), thread)
    assert not (tmp_path / "host.txt").exists() and out["messages"][-1].content == "understood"
    assert "not on this host" in srv.requests[1]["messages"][-1]["content"]


async def test_command_allowed_for_the_session_runs_without_asking(mock_server, tmp_path):
    allow = {("echo ok > host.txt", str(tmp_path))}
    script = [call("run_host", command="echo ok > host.txt"), call("run_host", command="echo other > other.txt"), {"content": "done"}]
    _, _, out, _ = await start(mock_server, tmp_path, script, session_allow=allow)
    assert (tmp_path / "host.txt").exists()
    assert out["__interrupt__"][0].value["args"] == {"command": "echo other > other.txt"}


async def test_file_writes_ask_when_ask_writes_is_on(mock_server, tmp_path):
    _, _, out, _ = await start(mock_server, tmp_path, [call("write_file", file_path="/a.txt", content="x")], ask_writes=True)
    assert out["__interrupt__"][0].value["name"] == "write_file" and not (tmp_path / "a.txt").exists()


async def test_run_stops_at_the_model_call_limit(mock_server, tmp_path):
    script = [call("run", command=f"echo {i}") for i in range(6)]
    _, _, out, srv = await start(mock_server, tmp_path, script, run_limit=3)
    last = out["messages"][-1]                     # the last step is asked twice for an answer, then the run ends
    assert len(srv.requests) == 4 and not last.tool_calls and "step limit" in last.content
    assert not srv.requests[3].get("tools")


async def test_env_file_cannot_be_read_by_file_tools_or_by_commands(mock_server, tmp_path):
    (tmp_path / ".env").write_text("DB_PASSWORD=hunter2\n")
    script = [call("read_file", file_path="/.env"), call("run", command="cat .env; echo end"), {"content": "done"}]
    _, _, _, srv = await start(mock_server, tmp_path, script)
    assert "hunter2" not in json.dumps(srv.requests)
    results = [m["content"] for m in srv.requests[2]["messages"] if m["role"] == "tool"]
    assert "denied" in results[0].lower() or "permission" in results[0].lower()


async def test_tool_exception_goes_back_to_the_model_instead_of_crashing(mock_server, tmp_path):
    script = [call("read_file", file_path="/no-such-file.txt"), call("run"), {"content": "done"}]
    _, _, out, srv = await start(mock_server, tmp_path, script)
    assert out["messages"][-1].content == "done" and len(srv.requests) == 3


CODE = "```python\nprint(1)\n```"


async def test_code_answer_is_sent_back_by_default_and_not_when_switched_off(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [{"content": CODE}, {"content": CODE}])
    assert len(srv.requests) == 2
    _, _, _, srv = await start(mock_server, tmp_path, [{"content": CODE}], check_ran_code=False)
    assert len(srv.requests) == 1


async def test_requirement_check_is_wired_in_by_its_setting(mock_server, tmp_path):
    script = [{"content": '["answer in one word"]'}, {"content": "yes"}, {"content": '[{"item": 1, "met": true, "evidence": "yes"}]'}]
    _, _, out, srv = await start(mock_server, tmp_path, script, check_requirements=True)
    assert len(srv.requests) == 3 and out["messages"][-1].content == "yes"


async def test_huge_tool_output_is_set_aside_outside_the_workspace_and_stays_readable(mock_server, tmp_path):
    ws, state = tmp_path / "ws", tmp_path / "state"
    ws.mkdir()
    srv = await mock_server([call("run", command="seq 1 9000"), {"content": "noted"}])
    cfg = Config.load(None, workspace=ws, state_dir=state, base_url=srv.url)
    agent = build_agent(cfg, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    await agent.ainvoke({"messages": [HumanMessage("go")]}, thread)
    result = srv.requests[1]["messages"][-1]["content"]
    assert len(result) < 20_000 and "/.vigil/large_tool_results/" in result
    assert list(ws.iterdir()) == []                                  # nothing appears in the user's project
    assert (state.stat().st_mode & 0o777, (state / "artifacts").stat().st_mode & 0o777) == (0o700, 0o700)
    path = result[result.index("/.vigil/large_tool_results/"):].split()[0].rstrip(".,;:)'\"`")
    srv.script += [call("grep", pattern="8999", path=path, output_mode="content"), {"content": "found"}]
    await agent.ainvoke({"messages": [HumanMessage("look it up")]}, thread)
    assert "8999" in srv.requests[3]["messages"][-1]["content"]


async def test_exit_code_is_reported_to_the_model_once(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [call("run", command="echo oops >&2; exit 3"), {"content": "done"}])
    result = srv.requests[1]["messages"][-1]["content"]
    assert result.lower().count("exit code") == 1 and result.rstrip().endswith("[exit code 3]") and "oops" in result


async def test_the_model_cannot_choose_how_long_a_command_may_run(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [{"content": "hi"}], check_ran_code=False)
    tools = {t["function"]["name"]: t["function"] for t in srv.requests[0]["tools"]}
    assert list(tools["run"]["parameters"]["properties"]) == ["command"]
    assert list(tools["run_host"]["parameters"]["properties"]) == ["command"]
    assert "120 s" in tools["run"]["description"]


async def test_run_timeout_setting_is_applied_to_sandboxed_commands(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [call("run", command="sleep 20; echo late"), {"content": "done"}], run_timeout=1)
    result = srv.requests[1]["messages"][-1]["content"]
    assert "timed out after 1 s" in result and "late" not in result.replace("killed", "")


async def test_system_prompt_says_where_the_workspace_is_for_commands_and_for_file_tools(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [{"content": "hi"}], check_ran_code=False)
    system = srv.requests[0]["messages"][0]["content"]
    assert str(tmp_path) in system and "relative" in system and "/.vigil/" in system


async def test_file_tools_accept_the_real_path_of_the_workspace_as_well(mock_server, tmp_path):
    (tmp_path / "notes.txt").write_text("alpha-bravo\n")
    script = [call("read_file", file_path=str(tmp_path / "notes.txt")), call("ls", path=str(tmp_path)), {"content": "done"}]
    _, _, _, srv = await start(mock_server, tmp_path, script, check_ran_code=False)
    assert "alpha-bravo" in srv.requests[1]["messages"][-1]["content"]
    assert "notes.txt" in srv.requests[2]["messages"][-1]["content"]


async def test_the_run_tool_tells_the_model_to_wrap_slow_experiments_in_a_short_timeout(mock_server, tmp_path):
    _, _, _, srv = await start(mock_server, tmp_path, [{"content": "hi"}], check_ran_code=False, run_timeout=90)
    run = next(t["function"] for t in srv.requests[0]["tools"] if t["function"]["name"] == "run")
    assert "`timeout 20`" in run["description"] and "90 s" in run["description"]


async def refuse(agent, thread, out, message=REJECTED):
    pending = out["__interrupt__"]
    return await agent.ainvoke(Command(resume={p.id: {"type": "reject", "message": message} for p in pending}), thread)


async def test_a_call_refused_in_this_request_is_not_asked_a_second_time(mock_server, tmp_path):
    # seen on the real model: told "not approved", it sent the same command again 0.3 s later
    script = [call("run_host", command="echo x > host.txt"), call("run_host", command="echo x > host.txt"), {"content": "understood"}]
    agent, thread, out, srv = await start(mock_server, tmp_path, script)
    out = await refuse(agent, thread, out)
    assert "__interrupt__" not in out and out["messages"][-1].content == "understood"
    assert not (tmp_path / "host.txt").exists()
    told = srv.requests[2]["messages"][-1]
    assert told["role"] == "tool" and told["content"] == REFUSED_AGAIN


async def test_another_command_after_a_refusal_is_asked_as_usual(mock_server, tmp_path):
    script = [call("run_host", command="echo x > host.txt"), call("run_host", command="echo y > host.txt"), {"content": "done"}]
    agent, thread, out, _ = await start(mock_server, tmp_path, script)
    out = await refuse(agent, thread, out)
    assert out["__interrupt__"][0].value["args"] == {"command": "echo y > host.txt"}


async def test_a_refused_command_is_asked_again_when_a_new_request_leads_to_it(mock_server, tmp_path):
    script = [call("run_host", command="echo x > host.txt"), {"content": "understood"},
              call("run_host", command="echo x > host.txt"), {"content": "done"}]
    agent, thread, out, _ = await start(mock_server, tmp_path, script)
    await refuse(agent, thread, out)
    out = await agent.ainvoke({"messages": [HumanMessage("run it after all")]}, thread)
    pending = out["__interrupt__"]
    out = await agent.ainvoke(Command(resume={pending[0].id: {"type": "approve"}}), thread)
    assert (tmp_path / "host.txt").read_text() == "x\n" and out["messages"][-1].content == "done"


async def test_a_refused_file_write_is_not_asked_twice_either_when_writes_are_asked_about(mock_server, tmp_path):
    write = call("write_file", file_path="/a.txt", content="one\n")
    agent, thread, out, srv = await start(mock_server, tmp_path, [write, write, {"content": "understood"}], ask_writes=True)
    out = await refuse(agent, thread, out)
    assert "__interrupt__" not in out and not (tmp_path / "a.txt").exists()
    assert srv.requests[2]["messages"][-1]["content"] == REFUSED_AGAIN


async def test_a_refusal_with_a_typed_reason_is_guidance_and_the_same_call_is_asked_again(mock_server, tmp_path):
    # "not yet: first create the directory" must not turn the command off for the rest of the request
    script = [call("run_host", command="echo x > d/host.txt"), call("run", command="mkdir -p d"),
              call("run_host", command="echo x > d/host.txt"), {"content": "done"}]
    agent, thread, out, _ = await start(mock_server, tmp_path, script)
    out = await refuse(agent, thread, out, "not yet: first create the directory d, then run it")
    pending = out["__interrupt__"]
    out = await agent.ainvoke(Command(resume={pending[0].id: {"type": "approve"}}), thread)
    assert (tmp_path / "d" / "host.txt").read_text() == "x\n" and out["messages"][-1].content == "done"


async def test_a_repeat_after_the_refusal_of_a_run_without_a_terminal_is_not_asked_either(mock_server, tmp_path):
    script = [call("run_host", command="echo x > host.txt"), call("run_host", command="echo x > host.txt"), {"content": "understood"}]
    agent, thread, out, srv = await start(mock_server, tmp_path, script)
    out = await refuse(agent, thread, out, NO_TERMINAL)
    assert "__interrupt__" not in out and srv.requests[2]["messages"][-1]["content"] == REFUSED_AGAIN


async def test_the_answer_to_a_repeat_counts_as_a_refusal_like_the_first_one(mock_server, tmp_path):
    # the checks of the final answer look for a refusal in the run; a compaction may have removed the first one
    from vigil.deliverables import _rejected
    script = [call("run_host", command="echo x > host.txt"), call("run_host", command="echo x > host.txt"),
              call("run_host", command="echo x > host.txt"), {"content": "understood"}]
    agent, thread, out, _ = await start(mock_server, tmp_path, script)
    out = await refuse(agent, thread, out)
    again = [m for m in out["messages"] if m.type == "tool" and m.content == REFUSED_AGAIN]
    assert len(again) == 2 and all(_rejected([m]) for m in again)            # the third try is answered the same way


async def test_a_command_allowed_for_the_session_after_its_refusal_runs_without_a_question(mock_server, tmp_path):
    # two identical calls in one reply: "n" to the first, "a" (always) to the second; the later repeat is allowed
    command = "echo ran >> count.txt"
    two = {"tool_calls": [{"id": f"c{n}", "name": "run_host", "arguments": json.dumps({"command": command})} for n in (1, 2)]}
    allow: set = set()
    agent, thread, out, _ = await start(mock_server, tmp_path, [two, call("run_host", command=command), {"content": "done"}],
                                        session_allow=allow)
    first, second = out["__interrupt__"]
    allow.add((command, str(tmp_path)))
    out = await agent.ainvoke(Command(resume={first.id: {"type": "reject", "message": REJECTED}, second.id: {"type": "approve"}}), thread)
    assert "__interrupt__" not in out and out["messages"][-1].content == "done"
    assert (tmp_path / "count.txt").read_text() == "ran\nran\n"
