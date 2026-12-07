"""Earlier replies go back to the server with their thinking, byte-identical on every later request."""
import json

import pytest

from tests.test_agent import call, start
from vigil.sandbox import sandbox_available

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def assistants(request) -> list[dict]:
    return [m for m in request["messages"] if m["role"] == "assistant"]


def thinking(reply: dict, text: str) -> dict:
    return {**reply, "reasoning": text}


@pytest.mark.parametrize("engine", ["strata", "llamacpp"])
async def test_earlier_replies_carry_their_thinking_on_later_requests(mock_server, tmp_path, engine):
    script = [thinking(call("ls", path="/"), "first I list the files"), call("ls", path="/"),
              thinking({"content": "done"}, "all clear")]
    _, _, _, srv = await start(mock_server, tmp_path, script, engine=engine, check_ran_code=False)
    first, second = assistants(srv.requests[2])
    assert first["reasoning_content"] == "first I list the files" and first["tool_calls"]
    assert "reasoning_content" not in second                    # a reply without thinking gets no key


async def test_thinking_is_not_sent_back_when_switched_off(mock_server, tmp_path):
    script = [thinking(call("ls", path="/"), "first I list the files"), {"content": "done"}]
    _, _, _, srv = await start(mock_server, tmp_path, script, send_thinking="off", check_ran_code=False)
    assert "first I list the files" not in json.dumps(srv.requests[1])


async def test_with_thinking_every_request_still_extends_the_one_before_byte_for_byte(mock_server, tmp_path):
    script = [thinking(call("ls", path="/"), "step one"), thinking(call("run", command="echo one"), "step two"),
              thinking(call("ls", path="/"), "step three"), {"content": "done"}]
    _, _, _, srv = await start(mock_server, tmp_path, script)
    for earlier, later in zip(srv.requests, srv.requests[1:]):
        assert later["messages"][:len(earlier["messages"])] == earlier["messages"]
    assert [m.get("reasoning_content") for m in assistants(srv.requests[3])] == ["step one", "step two", "step three"]


async def test_a_call_written_inside_the_thinking_is_not_shown_back_inside_the_thinking(mock_server, tmp_path):
    markup = '<tool_call>{"name": "ls", "arguments": {"path": "/"}}</tool_call>'
    script = [{"content": "", "reasoning": "I will list the files.\n" + markup}, {"content": "done"}]
    _, _, out, srv = await start(mock_server, tmp_path, script, check_ran_code=False)
    sent = assistants(srv.requests[1])[0]
    assert sent["reasoning_content"] == "I will list the files." and sent["tool_calls"][0]["function"]["name"] == "ls"


async def test_each_request_reports_how_much_thinking_it_carried(mock_server, tmp_path):
    from tests.test_session import collect, config
    from vigil.session import Session
    script = [thinking(call("ls", path="/"), "a" * 300), thinking(call("ls", path="/"), "b" * 600), {"content": "done"}]
    srv = await mock_server(script)
    async with Session.open(config(tmp_path, srv.url, check_ran_code=False)) as s:
        events = await collect(s.send("go"))
    sent = [e["thinking_sent"] for e in events if e["type"] == "usage"]
    assert sent == [0, 100, 300]                                    # an estimate: about three characters a token
    srv = await mock_server(list(script))
    async with Session.open(config(tmp_path, srv.url, check_ran_code=False, send_thinking="off")) as s:
        assert [e["thinking_sent"] for e in await collect(s.send("go")) if e["type"] == "usage"] == [None] * 3
