"""Second hunt: annotations of tool results and the answer checks."""
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.config import Config
from vigil.sandbox import sandbox_available

needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
_ids = iter(range(10**6))


def call(name, **args):
    return {"tool_calls": [{"id": f"id-{next(_ids)}", "name": name, "arguments": json.dumps(args)}]}


async def ask(mock_server, tmp_path, script, request="go", **settings):
    srv = await mock_server(script)
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = Config.load(None, workspace=ws, base_url=srv.url, state_dir=tmp_path / "state", **settings)
    agent = build_agent(cfg, InMemorySaver(), session_id="s1")
    out = await agent.ainvoke({"messages": [HumanMessage(request)]}, {"configurable": {"thread_id": "t"}})
    return out["messages"], srv


def sent_back(srv):
    return [m["content"] for r in srv.requests for m in r["messages"][-1:]
            if m["role"] == "user" and m["content"].startswith("Before this answer is accepted")]


@needs_sandbox
async def test_an_edit_that_failed_is_not_code_that_was_changed(mock_server, tmp_path):
    """The edit did not happen (its text was not found), so nothing was changed and nothing needs to be run."""
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.py").write_text("print(1)\n")
    script = [call("edit_file", file_path="/a.py", old_string="print(7)", new_string="print(2)"),
              {"content": "a.py does not contain print(7); I left it unchanged."}, {"content": "again"}]
    messages, srv = await ask(mock_server, tmp_path, script, answer_checks=False)
    assert sent_back(srv) == [] and len(srv.requests) == 2


def test_the_closest_lines_of_a_large_file_with_long_lines_are_found_quickly():
    """closest() runs inside the event loop: while it works the terminal is frozen and Esc cannot act. A 1 MB file
    of 1000-character lines (a wide CSV, JSON lines) took about 20 s, one long line of 50 000 characters a minute."""
    import random
    import time

    from vigil.nearmiss import closest
    rng = random.Random(1)
    row = lambda width: ",".join(str(rng.randint(0, 9999)) for _ in range(width))     # noqa: E731
    wide = "\n".join(row(200) for _ in range(1000))
    long = row(10_000)
    start = time.monotonic()
    closest(wide, row(200))
    closest(long, long[:20_000] + "x" + long[20_001:])
    assert time.monotonic() - start < 5


@needs_sandbox
async def test_a_question_about_where_something_writes_does_not_ask_for_that_file(mock_server, tmp_path):
    """"How do I write logs to app.log?" asks for an explanation; the check sent the model back to create app.log."""
    script = [{"content": "Set `access_log app.log;` in the server block."}, {"content": "Created app.log."}]
    messages, srv = await ask(mock_server, tmp_path, script, "How do I make nginx write its logs to app.log?",
                              check_ran_code=False)
    assert sent_back(srv) == [] and len(srv.requests) == 1


def test_a_polite_question_that_asks_for_a_file_still_names_it():
    from vigil.deliverables import named
    assert named("Could you write the findings to report.json?") == ["report.json"]
    assert named("Why does terraform write its state to state.json? Does the job save it to out.json?") == []


async def test_a_request_about_what_a_program_outputs_keeps_the_whole_answer(mock_server, tmp_path):
    """"The endpoint must return JSON only" is about the endpoint, not about the answer: the explanation was cut away
    from the answer and from the stored history, and only the example object was left."""
    reply = ("It returns HTML because Flask's default error handler renders a page. Register a JSON handler for "
             "HTTPException in app.py:\n\n@app.errorhandler(HTTPException)\ndef handle(e): ...\n\n"
             'The body then looks like {"error": "not found", "status": 404}.')
    messages, srv = await ask(mock_server, tmp_path, [{"content": reply}],
                              "The endpoint must return JSON only. Why does it send HTML on errors?", check_ran_code=False)
    assert messages[-1].content == reply


@pytest.mark.parametrize("request_text", [
    "Make the script output only JSON.", "The service logs JSON only, but the parser chokes on line 3.",
    "How can I make jq print just the JSON and nothing else?", "Should the webhook send only JSON?",
    "Our linter accepts only one code block per snippet; how do I fix the docs?",
])
def test_a_demand_on_another_program_or_a_question_is_not_a_demand_on_the_answer(request_text):
    from vigil.formatguard import demands
    assert demands(request_text) is None


@pytest.mark.parametrize("request_text, kind", [
    ("Output only JSON so my script can parse it.", "json"), ("Reply with JSON only, the tool will read it.", "json"),
    ("Answer with only JSON: it must be valid.", "json"), ("Return only a JSON object for the parser to read.", "json"),
    ("Print only the JSON so the pipeline can use it.", "json"),
    ("Give me only a code block so the script can paste it.", "block"),
])
def test_a_demand_on_the_answer_that_names_the_program_reading_it_is_still_a_demand(request_text, kind):
    """A program named after the demand reads the answer ("so my script can parse it"): the demand is on the answer,
    and the reply must still be cut down to the object for that program."""
    from vigil.formatguard import demands
    assert demands(request_text) == kind


@needs_sandbox
async def test_a_cloudformation_template_with_its_own_tags_is_not_reported_as_broken(tmp_path):
    """safe_load does not know !Ref or !Sub and failed on every CloudFormation, SAM or GitLab CI file, telling the model
    that a valid template does not parse."""
    from vigil.syntax import syntax_note
    ws = tmp_path / "ws"
    ws.mkdir()
    template = ws / "stack.yaml"
    template.write_text("Resources:\n  Bucket:\n    Type: AWS::S3::Bucket\n    Properties:\n"
                        "      BucketName: !Sub '${AWS::StackName}-logs'\n  Policy:\n    Bucket: !Ref Bucket\n"
                        "job:\n  script: !reference [.setup, script]\n")
    cfg = Config.load(None, workspace=ws, state_dir=tmp_path / "state")
    assert await syntax_note(cfg, template, str(template)) is None
    template.write_text("a: [1, 2\nb: 3\n")
    assert (await syntax_note(cfg, template, str(template))).startswith("Syntax check:")


@needs_sandbox
async def test_running_the_tests_again_after_each_change_is_not_called_a_pointless_repeat(mock_server, tmp_path):
    """The same test command after each edit gave the same "ok": the third time the model was told that repeating it
    will not change the result, while the file it tests had changed each time (and the ran-code check asks for it)."""
    from vigil.progress import REPEAT
    script = [call("write_file", file_path="/a.py", content="x = 1\nprint('ok')\n"), call("run", command="python3 a.py"),
              call("edit_file", file_path="/a.py", old_string="x = 1", new_string="x = 2"), call("run", command="python3 a.py"),
              call("edit_file", file_path="/a.py", old_string="x = 2", new_string="x = 3"), call("run", command="python3 a.py"),
              call("run", command="python3 a.py"), call("run", command="python3 a.py"), {"content": "done"}]
    messages, _ = await ask(mock_server, tmp_path, script, check_ran_code=False, answer_checks=False)
    results = [m for m in messages if isinstance(m, ToolMessage)]
    assert [REPEAT in m.content for m in results] == [False] * 7 + [True]


@needs_sandbox
async def test_looking_at_a_file_is_not_a_test_run_that_it_passed(mock_server, tmp_path):
    """`cat sol.py` exits 0; the edit that followed was told that sol.py "passed your last test run" and should be
    changed only for an explicit requirement: the model was talked out of fixing code that had never been run."""
    script = [call("write_file", file_path="/sol.py", content="print(1/0)\n"), call("run", command="cat sol.py | head -5"),
              call("run", command="ls -la && wc -l sol.py"),
              call("edit_file", file_path="/sol.py", old_string="1/0", new_string="1"), {"content": "done"}]
    messages, _ = await ask(mock_server, tmp_path, script, check_ran_code=False, answer_checks=False)
    results = [m for m in messages if isinstance(m, ToolMessage)]
    assert not any("passed your last test run" in m.content for m in results)
    assert not (tmp_path / "state" / "artifacts" / "s1" / "tested").exists()


@needs_sandbox
async def test_a_requested_file_whose_write_the_engineer_rejected_is_not_sent_back_as_missing(mock_server, tmp_path):
    """The engineer said no to writing report.json; the check then told the model to create it, which the run tool
    can do without asking anyone."""
    from vigil.session import Session
    srv = await mock_server([call("write_file", file_path="/report.json", content='{"hosts": []}'),
                             {"content": "You declined the write; the result is: no hosts."},
                             call("run", command="echo '{}' > report.json"), {"content": "Created report.json."}])
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config.load(None, workspace=ws, base_url=srv.url, state_dir=tmp_path / "state", ask_writes=True,
                      check_ran_code=False)
    async with Session.open(cfg) as session:
        events = [e async for e in session.send("Audit the hosts and write the result to `report.json`.")]
        waiting = [e["id"] for e in events if e["type"] == "approval_request"]
        assert waiting
        events = [e async for e in session.resume({i: {"type": "reject", "message": "no"} for i in waiting})]
    assert sent_back(srv) == [] and not (ws / "report.json").exists()


@needs_sandbox
async def test_writing_a_report_is_not_code_that_must_be_run(mock_server, tmp_path):
    """A findings report in Markdown or a CSV export was sent back with "code was written ... Run it now with the run
    tool on your own test cases"."""
    script = [call("write_file", file_path="/findings.md", content="# Findings\n\n- port 22 open\n"),
              call("write_file", file_path="/hosts.csv", content="host,port\na,22\n"),
              {"content": "The findings are in findings.md and hosts.csv."}, {"content": "again"}]
    messages, srv = await ask(mock_server, tmp_path, script, "Summarise the scan into findings.md and hosts.csv.",
                              answer_checks=False)
    assert sent_back(srv) == [] and messages[-1].content == "The findings are in findings.md and hosts.csv."


@needs_sandbox
async def test_json_with_comments_by_convention_is_not_reported_as_broken(tmp_path):
    """tsconfig.json and .vscode/settings.json allow comments (the deliverable check knows it); the syntax check
    told the model they do not parse."""
    from vigil.syntax import syntax_note
    ws = tmp_path / "ws"
    (ws / ".vscode").mkdir(parents=True)
    cfg = Config.load(None, workspace=ws, state_dir=tmp_path / "state")
    for name in ("tsconfig.json", ".vscode/settings.json"):
        (ws / name).write_text('{\n  // strict mode\n  "strict": true\n}\n')
        assert await syntax_note(cfg, ws / name, str(ws / name)) is None, name


@needs_sandbox
async def test_a_compaction_whose_full_text_cannot_be_saved_leaves_the_run_going(mock_server, tmp_path):
    """The summary was made, then saving the replaced part failed (a full disk, a folder that cannot be written): the
    OSError ended the run with an error instead of the run going on uncompacted, and so on every later step."""
    from tests.test_session import collect
    from tests.test_session import config as session_config
    from vigil.session import Session
    big = {"prompt_tokens": 3100, "completion_tokens": 50}
    loud = "python3 -c \"print('x' * 4000)\""
    srv = await mock_server([call("run", command=loud), {**call("run", command=loud), "usage": big},
                             {"content": "REQUEST:\nSUMMARY\nDONE:\nnone\nOPEN:\nnone"}, {"content": "all done"}])
    async with Session.open(session_config(tmp_path, srv.url, context_tokens=4000, max_tokens=400,
                                           check_ran_code=False)) as s:
        folder = tmp_path / "state" / "artifacts" / s.id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "history").write_text("not a folder")
        events = await collect(s.send("do the two steps"))
    assert [e for e in events if e["type"] == "error"] == []
    assert any(e["type"] == "compaction" and "error" in e for e in events)
    assert events[-1] == {"type": "done", "reason": "answer"}
