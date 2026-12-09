"""The engineer's rules in a session: which calls run at once, which are asked about, which are refused, with and
without a terminal, and what the model is told."""
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tests.test_agent import call
from vigil.agent import build_agent
from vigil.config import Config, parse_overrides
from vigil.frame import make_frame
from vigil.sandbox import sandbox_available

THREAD = {"configurable": {"thread_id": "t"}}
pytestmark = pytest.mark.skipif(not sandbox_available(), reason="needs the sandbox")


async def start(mock_server, tmp_path, script, *, interactive=True, session_allow=None, **cfg):
    srv = await mock_server(script)
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, **cfg)
    agent = build_agent(config, InMemorySaver(), frame=make_frame(config, interactive=interactive), session_allow=session_allow)
    out = await agent.ainvoke({"messages": [HumanMessage("go")]}, THREAD)
    return agent, out, srv


def results(out, name) -> list[str]:
    return [str(m.content) for m in out["messages"] if isinstance(m, ToolMessage) and m.name == name]


def asked(out) -> list[dict]:
    return [i.value for i in out.get("__interrupt__", [])]


def test_the_rules_are_settings_and_a_bad_one_is_named(tmp_path):
    config = Config.load(None, workspace=tmp_path, allow=["run_host: git status *"], deny=("run_host: rm *",), auto=True)
    assert config.allow == ("run_host: git status *",) and config.deny == ("run_host: rm *",) and config.ask == () and config.auto is True
    file = tmp_path / "vigil.toml"
    file.write_text('auto = true\nallow = ["run_host: kubectl get *", "web_search"]\nask = ["write_file: *.tf"]\n')
    assert Config.load(file, workspace=tmp_path).allow == ("run_host: kubectl get *", "web_search")
    assert parse_overrides(["allow=run_host: git status *", 'deny=["run_host: rm *", "run: shred *"]', "auto=true"]) == {
        "allow": ("run_host: git status *",), "deny": ("run_host: rm *", "run: shred *"), "auto": True}
    for bad, words in (({"allow": ["read_file: x"]}, "allow"), ({"deny": "run_host: rm *"}, "deny"), ({"ask": [5]}, "ask")):
        with pytest.raises(ValueError, match=words):
            Config.load(None, workspace=tmp_path, **bad)


async def test_without_rules_nothing_changes(mock_server, tmp_path):
    script = [call("run_host", command="echo hi"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script)
    assert asked(out)[0]["name"] == "run_host" and asked(out)[0]["description"] == ""
    assert "Every call is shown to" in srv.requests[0]["messages"][0]["content"]


async def test_an_allowed_host_command_runs_at_once_and_another_is_asked_about(mock_server, tmp_path):
    script = [call("run_host", command="echo allowed > a.txt"), call("run_host", command="echo other > b.txt"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script, allow=["run_host: echo allowed *"])
    assert (tmp_path / "a.txt").exists() is False                        # it writes a file: not the command that was allowed
    assert asked(out)[0]["args"]["command"] == "echo allowed > a.txt"


async def test_an_allowed_host_command_really_runs_unasked(mock_server, tmp_path):
    script = [call("run_host", command="touch allowed.txt"), call("run_host", command="touch other.txt"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script, allow=["run_host: touch allowed.txt"])
    assert (tmp_path / "allowed.txt").exists() and not (tmp_path / "other.txt").exists()
    assert asked(out)[0]["args"]["command"] == "touch other.txt"
    assert "The engineer's rules decide" in srv.requests[0]["messages"][0]["content"]


async def test_a_denied_call_is_refused_without_a_question_and_the_model_is_told_why(mock_server, tmp_path):
    script = [call("run_host", command="sudo rm -rf build"), call("write_file", file_path="/.env", content="KEY=1"),
              call("run", command="shred notes.txt"), {"content": "understood"}]
    agent, out, srv = await start(mock_server, tmp_path, script, deny=["run_host: rm *", "write_file: .env", "run: shred *"])
    assert not asked(out) and not (tmp_path / ".env").exists()
    for name, rule in (("run_host", "run_host: rm *"), ("write_file", "write_file: .env"), ("run", "run: shred *")):
        line = results(out, name)[0]
        assert line.startswith("Not run: your rule denies it") and rule in line and "another way" in line


async def test_a_rule_can_ask_about_a_sandbox_command_and_a_file(mock_server, tmp_path):
    script = [call("run", command="echo plan && echo terraform apply"), call("write_file", file_path="/infra/main.tf", content="x"),
              call("write_file", file_path="/notes.md", content="free"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script, ask=["run: *terraform apply*", "write_file: *.tf"])
    first = asked(out)[0]
    assert first["name"] == "run" and first["description"] == "your rule asks about it (run: *terraform apply*)"
    out = await agent.ainvoke(Command(resume={out["__interrupt__"][0].id: {"type": "approve"}}), THREAD)
    second = asked(out)[0]
    assert second["name"] == "write_file" and "write_file: *.tf" in second["description"] and not (tmp_path / "infra" / "main.tf").exists()
    out = await agent.ainvoke(Command(resume={out["__interrupt__"][0].id: {"type": "reject", "message": "no"}}), THREAD)
    assert not asked(out) and (tmp_path / "notes.md").read_text() == "free" and not (tmp_path / "infra" / "main.tf").exists()


async def test_auto_mode_runs_host_commands_and_asks_about_the_built_in_list(mock_server, tmp_path):
    script = [call("run_host", command="touch made.txt"), call("run_host", command="rm made.txt"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script, auto=True)
    assert (tmp_path / "made.txt").exists()
    question = asked(out)[0]
    assert question["args"]["command"] == "rm made.txt" and "outside the sandbox" in question["description"] and "auto mode" in question["description"]
    system = srv.requests[0]["messages"][0]["content"]
    assert "The engineer's rules decide" in system and "Every call is shown to" not in system


async def test_a_command_allowed_for_the_session_is_not_asked_about_again_by_a_rule(mock_server, tmp_path):
    script = [call("run_host", command="rm -f gone.txt"), {"content": "done"}]
    agent, out, srv = await start(mock_server, tmp_path, script, auto=True, session_allow={("rm -f gone.txt", str(tmp_path))})
    assert not asked(out)


async def test_without_a_terminal_allowed_commands_run_and_the_rest_is_refused(mock_server, tmp_path):
    from vigil.headless import run_task
    srv = await mock_server([call("run_host", command="touch allowed.txt"), call("run_host", command="rm allowed.txt"), {"content": "done"}])
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, auto=True, state_dir=tmp_path / "state")
    result = await run_task(config, "go")
    assert (tmp_path / "allowed.txt").exists() and "run_host" in [t["function"]["name"] for t in srv.requests[0]["tools"]]
    told = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"]
    assert "this run has no terminal" in told[1] and "this run has no terminal" not in told[0] and result["answer"] == "done"
    plain = make_frame(Config.load(None, workspace=tmp_path), interactive=False)
    assert plain.run_host is False and not plain.rules


def test_the_command_line_shows_the_rules_and_checks_a_call(tmp_path, capsys):
    from vigil.cli import main
    (tmp_path / "v.toml").write_text('deny = ["run_host: git push*"]\nallow = ["run_host: ssh bastion01 *"]\n')
    where = ["--config", str(tmp_path / "v.toml"), "--workspace", str(tmp_path)]
    assert main(["rules", *where, "--auto"]) == 0
    out = capsys.readouterr().out
    assert "mode: auto" in out and "deny   run_host: git push*" in out and "built in" in out
    for text, verdict in (("git push origin main", "refused"), ("ssh bastion01 uptime", "runs at once"), ("sudo id", "asked about"), ("ls", "runs at once")):
        assert main(["rules", "check", "run_host", text, *where, "--auto"]) == 0
        assert verdict in capsys.readouterr().out, text
    assert main(["rules", "check", "run_host", "ls", *where]) == 0 and "asked about" in capsys.readouterr().out      # no auto mode: the default
    assert main(["rules", "check", "nonsense", "x", *where]) == 2


def test_the_question_names_the_rule_or_the_reason(tmp_path):
    from rich.console import Console

    from vigil.ui.approval import show

    def shown(request) -> str:
        console = Console(width=100, record=True, force_terminal=False)
        show(console, request, tmp_path)
        return console.export_text()

    text = shown({"name": "run", "args": {"command": "terraform apply"}, "reason": "your rule asks about it (run: *terraform apply*)"})
    assert "in the sandbox" in text and "terraform apply" in text and "your rule asks about it (run: *terraform apply*)" in text
    text = shown({"name": "run_host", "args": {"command": "rm x"}, "reason": "it changes or removes files outside the sandbox (asked about in the auto mode)"})
    assert "it changes or removes files outside the sandbox" in text and "sends out nothing" not in text
    text = shown({"name": "run_host", "args": {"command": "ls"}, "reason": "web text is in this conversation"})
    assert "check that this sends out nothing" in text
    text = shown({"name": "web_search", "args": {"query": "acme"}, "reason": "your rule asks about it (web_search: *acme*)"})
    assert "your rule asks about it" in text and "seems to hold your rule" not in text
    text = shown({"name": "write_file", "args": {"file_path": "/a.tf", "content": "x"}, "reason": "your rule asks about it (write_file: *.tf)"})
    assert "your rule asks about it (write_file: *.tf)" in text


async def test_the_web_guards_stay_whatever_the_rules_say(mock_server, tmp_path):
    from tests.test_web_tool import start as web_start
    from vigil.web.tool import WEB_IN_CONTEXT
    script = [call("web_search", query="openssh 10.2 release notes"), call("web_search", query="who owns 203.0.113.7"),
              {"content": "done"}]
    agent, out, srv, searx, web = await web_start(mock_server, tmp_path, script, auto=True, allow=None)
    assert searx.queries == ["openssh 10.2 release notes"]                # the auto mode sends a plain query unasked
    assert asked(out)[0]["name"] == "web_search" and asked(out)[0]["description"] == "an IP address"
    out = await agent.ainvoke(Command(resume={out["__interrupt__"][0].id: {"type": "reject"}}), THREAD)
    srv.script[:] = [call("run_host", command="ls"), {"content": "done"}]
    out = await agent.ainvoke({"messages": [HumanMessage("and now list the folder")]}, THREAD)
    assert asked(out)[0]["name"] == "run_host" and asked(out)[0]["description"] == WEB_IN_CONTEXT      # `ls` would run unasked otherwise


async def test_a_rule_can_ask_about_a_web_query_or_refuse_it(mock_server, tmp_path):
    from tests.test_web_tool import start as web_start
    script = [call("web_search", query="Acme internal roadmap"), call("web_search", query="project falcon pricing"), {"content": "done"}]
    agent, out, srv, searx, web = await web_start(mock_server, tmp_path, script, web_confirm="session",
                                                  ask=["web_search: *acme*"], deny=["web_search: *falcon*"])
    assert asked(out)[0]["description"] == "your rule asks about it (web_search: *acme*)" and searx.queries == []
    out = await agent.ainvoke(Command(resume={out["__interrupt__"][0].id: {"type": "approve"}}), THREAD)
    assert searx.queries == ["Acme internal roadmap"] and "your rule denies it" in results(out, "web_search")[1]


def test_always_is_offered_only_where_it_holds():
    from vigil.ui.approval import decide, question
    from vigil.web.tool import WEB_IN_CONTEXT

    def said(request) -> str:
        return "".join(text for _, text in question(request))

    assert "a = always allow this exact command" in said({"name": "run_host", "args": {"command": "ls"}})
    assert "a = send this session's queries" in said({"name": "web_search", "args": {"query": "x"}})
    once = [{"name": "run", "args": {"command": "ls"}, "reason": "your rule asks about it (run: ls*)"},
            {"name": "write_file", "args": {"file_path": "/a.tf"}, "reason": "your rule asks about it (write_file: *.tf)"},
            {"name": "edit_file", "args": {"file_path": "/a"}},
            {"name": "web_search", "args": {"query": "acme"}, "reason": "your rule asks about it (web_search: *acme*)"},
            {"name": "run_host", "args": {"command": "ls"}, "reason": WEB_IN_CONTEXT}]
    for request in once:                                  # the next call like it is asked about again: no promise of "always"
        assert "a = " not in said(request) and "y = yes, n = no" in said(request), request
        assert decide("a", request) == ({"type": "approve"}, None) == decide("y", request)        # nothing is kept for the session


async def test_without_a_terminal_the_refusal_names_no_tool_it_is_not_about(mock_server, tmp_path):
    from vigil.headless import run_task
    srv = await mock_server([call("run", command="echo terraform apply"), {"content": "done"}])
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, ask=["run: *terraform apply*"],
                         allow=["run_host: ls *"], state_dir=tmp_path / "state")
    await run_task(config, "go")
    told = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"][0]
    assert "this run has no terminal, so nobody can approve it" in told and "outside the sandbox" not in told
    system = srv.requests[0]["messages"][0]["content"]
    assert "run_host" in system and "nobody is there to approve" in system


def test_checking_a_call_says_what_holds_whatever_the_rules_say(tmp_path, capsys):
    from vigil.cli import main
    (tmp_path / "v.toml").write_text("")
    where = ["--config", str(tmp_path / "v.toml"), "--workspace", str(tmp_path), "--auto"]
    assert main(["rules", "check", "web_search", "who owns 203.0.113.7", *where]) == 0
    assert "a query that looks private is shown" in capsys.readouterr().out
    assert main(["rules", "check", "run_host", "ls", *where]) == 0
    assert "once web text is in the conversation" in capsys.readouterr().out
    assert main(["rules", "check", "edit_file", "/a.md", *where]) == 0 and "web" not in capsys.readouterr().out
