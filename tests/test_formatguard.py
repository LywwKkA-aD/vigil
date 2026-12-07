"""FormatGuard: a request that demands only one JSON object (or only one fenced code block) gets exactly that as its
answer when the final reply holds it plus other text. Extraction only: no model call, never a second answer."""
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.config import Config
from vigil.events import stream_events
from vigil.formatguard import demands, extract
from vigil.sandbox import sandbox_available

JSON_ONLY = "Check the hosts and reply with ONLY one JSON object with the keys host and open."
BLOCK_ONLY = "Write the cleanup script. Reply with only one fenced code block and nothing else."


async def run(mock_server, tmp_path, script, request, **settings):
    srv = await mock_server(script)
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, **{"check_ran_code": False, **settings})
    agent = build_agent(cfg, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    events = [e async for e in stream_events(agent, {"messages": [HumanMessage(request)]}, thread)]
    state = (await agent.aget_state(thread)).values
    return events, state["messages"], srv, agent, thread


def answer(events):
    return [e["text"] for e in events if e["type"] == "answer"]


def checks(events):
    return [e for e in events if e["type"] == "check"]


@pytest.mark.parametrize("request_text", [
    "Reply with ONLY one JSON object.", "Output only JSON.", "Answer with JSON only, please.",
    "Respond only with valid JSON.", "Return a single JSON object and nothing else.",
    "Give the result as a JSON object; no text outside the JSON.", "Your answer must be just the JSON object.",
])
def test_requests_that_demand_only_json_are_recognised(request_text):
    assert demands(request_text) == "json"


@pytest.mark.parametrize("request_text", [
    "Give me a JSON summary of the findings and explain the worst one.",
    "Parse the JSON only after you have checked the schema.",
    "Write only JSON to `out/report.json`, then summarise what you found.",
    "List the open ports.",
])
def test_requests_that_do_not_demand_an_answer_of_only_json_are_left_alone(request_text):
    assert demands(request_text) is None


@pytest.mark.parametrize("request_text", [
    "Reply with only one fenced code block and nothing else.", "Answer with just a code block.",
    "Put the script in one code block and nothing else.", "No text outside the code block.",
])
def test_requests_that_demand_only_one_code_block_are_recognised(request_text):
    assert demands(request_text) == "block"


def test_the_object_is_cut_out_of_prose_and_a_fence_and_the_removed_text_is_returned():
    text = 'Here is the result:\n```json\n{"host": "a", "open": [22, 443]}\n```\nVerified by running the scan twice.'
    kept, removed = extract(text, "json")
    assert kept == '{"host": "a", "open": [22, 443]}'
    assert removed == ["Here is the result:\n```json", "```\nVerified by running the scan twice."]


@pytest.mark.parametrize("text", [
    '{"a": 1}',                                    # already only the object
    '  {"a": 1}\n',
    'Either {"a": 1} or {"a": 2}.',                # two objects: not one unambiguous answer
    'Result: [{"a": 1}]',                          # the top-level value is an array, not an object
    'See [1]. {"a": 1}',                           # another JSON value besides the object
    'No JSON here at all.',
    '{"a": 1',                                     # does not parse
])
def test_no_single_unambiguous_object_means_nothing_is_changed(text):
    assert extract(text, "json") is None


def test_one_block_is_cut_out_of_prose_and_two_blocks_are_left_alone():
    text = "The script:\n```bash\nrm -f /tmp/x\n```\nRun it as root."
    assert extract(text, "block") == ("```bash\nrm -f /tmp/x\n```", ["The script:", "Run it as root."])
    assert extract("```sh\na\n```\nand\n```sh\nb\n```", "block") is None
    assert extract("```sh\na\n```", "block") is None
    assert extract("Text ```sh\na\n``` with an unclosed ``` fence", "block") is None


needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


@needs_sandbox
async def test_json_followed_by_prose_becomes_the_object_alone_without_a_model_call(mock_server, tmp_path):
    reply = '{"host": "a", "open": [22]}\nVerified by running nmap twice.'
    events, messages, srv, _, _ = await run(mock_server, tmp_path, [{"content": reply}], JSON_ONLY)
    assert len(srv.requests) == 1
    assert answer(events) == ['{"host": "a", "open": [22]}'] and messages[-1].content == '{"host": "a", "open": [22]}'
    assert checks(events) == [{"type": "check", "kind": "format", "demand": "json",
                               "removed": ["Verified by running nmap twice."]}]
    assert messages[-1].additional_kwargs["vigil_original"] == reply
    assert events[-1] == {"type": "done", "reason": "answer"}


@needs_sandbox
async def test_a_request_without_the_demand_keeps_the_reply_as_written(mock_server, tmp_path):
    reply = '{"host": "a"}\nVerified.'
    events, _, srv, _, _ = await run(mock_server, tmp_path, [{"content": reply}], "Check host a and report.")
    assert answer(events) == [reply] and not checks(events)


@needs_sandbox
async def test_the_guard_is_off_with_the_answer_checks_setting(mock_server, tmp_path):
    reply = '{"host": "a"}\nVerified.'
    events, _, _, _, _ = await run(mock_server, tmp_path, [{"content": reply}], JSON_ONLY, answer_checks=False)
    assert answer(events) == [reply] and not checks(events)


@needs_sandbox
async def test_one_code_block_is_kept_when_the_request_demands_only_that(mock_server, tmp_path):
    reply = "Here is the script:\n```bash\nfind /tmp -mtime +7 -delete\n```\nRun it from cron."
    events, _, srv, _, _ = await run(mock_server, tmp_path, [{"content": reply}], BLOCK_ONLY)
    assert answer(events) == ["```bash\nfind /tmp -mtime +7 -delete\n```"] and len(srv.requests) == 1


@needs_sandbox
async def test_the_guard_also_works_on_the_last_step_of_a_run(mock_server, tmp_path):
    reply = 'Final: {"host": "a"}'
    events, _, srv, _, _ = await run(mock_server, tmp_path, [{"content": reply}], JSON_ONLY, run_limit=1)
    assert "last step" in srv.requests[0]["messages"][-1]["content"]
    assert answer(events) == ['{"host": "a"}']


@needs_sandbox
async def test_the_removed_text_is_not_sent_to_the_model_later(mock_server, tmp_path):
    script = [{"content": '{"host": "a"}\nSECRET-PROSE'}, {"content": "ok"}]
    _, _, srv, agent, thread = await run(mock_server, tmp_path, script, JSON_ONLY)
    _ = [e async for e in stream_events(agent, {"messages": [HumanMessage("thanks")]}, thread)]
    assert "SECRET-PROSE" not in str(srv.requests[1]["messages"])
    assert {"role": "assistant", "content": '{"host": "a"}'}.items() <= srv.requests[1]["messages"][-2].items()


@needs_sandbox
async def test_a_reply_that_a_check_sends_back_is_not_cut_only_the_accepted_one_is(mock_server, tmp_path):
    from tests.test_agent import call
    script = [call("write_file", file_path="/scan.py", content="print(1)\n"), {"content": 'Done: {"host": "a"}'},
              call("run", command="python3 scan.py"), {"content": 'Done again: {"host": "a"}'}]
    events, messages, srv, _, _ = await run(mock_server, tmp_path, script, JSON_ONLY, check_ran_code=True)
    assert len(srv.requests) == 4 and srv.requests[2]["messages"][-2]["content"] == 'Done: {"host": "a"}'
    assert answer(events) == ['{"host": "a"}'] and len(checks(events)) == 2      # ran_code, then format


@needs_sandbox
async def test_the_headless_result_carries_the_cut_answer_and_the_session_log_keeps_what_was_removed(mock_server, tmp_path):
    import json
    from vigil.headless import run_task
    srv = await mock_server([{"content": '{"host": "a"}\nVerified twice.'}])
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, state_dir=tmp_path / "state")
    result = await run_task(cfg, JSON_ONLY)
    assert result["answer"] == '{"host": "a"}' and result["error"] is None
    log = [json.loads(line) for line in (cfg.state_dir / "sessions" / f"{result['session']}.jsonl").read_text().splitlines()]
    assert {"type": "check", "kind": "format", "demand": "json", "removed": ["Verified twice."]} in [
        {k: v for k, v in r.items() if k != "ts"} for r in log]
