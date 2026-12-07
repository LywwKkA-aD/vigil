import json

import pytest
from langchain_core.messages import HumanMessage

from vigil.config import Config
from vigil.model import make_model

CALL = {"id": "c1", "name": "write_file", "arguments": '{"path": "a.txt", "text": "hi"}'}
CUT = {"id": "c1", "name": "write_file", "arguments": '{"path": "a.txt", "text": "hi'}


async def ask(mock_server, script, tmp_path, stream, **cfg):
    srv = await mock_server(script)
    model = make_model(Config.load(None, workspace=tmp_path, base_url=srv.url, **cfg))
    if stream:
        model = model.model_copy(update={"streaming": True})
    return await model.ainvoke([HumanMessage("hi")]), srv


@pytest.mark.parametrize("stream", [False, True])
async def test_reasoning_content_is_kept(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"content": "42", "reasoning": "six times seven is forty-two"}], tmp_path, stream)
    assert msg.content == "42"
    assert msg.additional_kwargs["reasoning_content"] == "six times seven is forty-two"


@pytest.mark.parametrize("stream", [False, True])
async def test_complete_tool_call_is_valid_with_parsed_arguments(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"tool_calls": [CALL]}], tmp_path, stream)
    assert [(c["name"], c["args"]) for c in msg.tool_calls] == [("write_file", {"path": "a.txt", "text": "hi"})]
    assert msg.invalid_tool_calls == []


@pytest.mark.parametrize("stream", [False, True])
async def test_empty_and_repeated_ids_are_replaced_with_unique_ones(mock_server, tmp_path, stream):
    calls = [{"id": "", "name": "ls", "arguments": "{}"}, {"id": "same", "name": "ls", "arguments": "{}"},
             {"id": "same", "name": "ls", "arguments": "{}"}]
    msg, _ = await ask(mock_server, [{"tool_calls": calls}], tmp_path, stream)
    ids = [c["id"] for c in msg.tool_calls]
    assert len(ids) == 3 and len(set(ids)) == 3 and all(ids)
    assert all(i.startswith("call_") for i in ids)


@pytest.mark.parametrize("stream", [False, True])
async def test_call_cut_off_by_max_tokens_is_not_a_valid_call(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"tool_calls": [CUT], "finish_reason": "length"}], tmp_path, stream)
    assert msg.tool_calls == []
    assert len(msg.invalid_tool_calls) == 1 and msg.invalid_tool_calls[0]["name"] == "write_file"
    assert "truncated" in msg.invalid_tool_calls[0]["error"]


@pytest.mark.parametrize("stream", [False, True])
async def test_complete_json_with_finish_length_is_still_invalid(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"tool_calls": [CALL], "finish_reason": "length"}], tmp_path, stream)
    assert msg.tool_calls == [] and len(msg.invalid_tool_calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_broken_arguments_with_normal_finish_are_invalid(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"tool_calls": [CUT]}], tmp_path, stream)
    assert msg.tool_calls == []
    assert msg.invalid_tool_calls[0]["args"] == "{}" and CUT["arguments"] in msg.invalid_tool_calls[0]["error"]


@pytest.mark.parametrize("stream", [False, True])
async def test_arguments_that_are_not_an_object_are_invalid(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"tool_calls": [{"id": "c1", "name": "ls", "arguments": '["a"]'}]}], tmp_path, stream)
    assert msg.tool_calls == [] and len(msg.invalid_tool_calls) == 1


async def test_request_fields_for_strata(mock_server, tmp_path):
    _, srv = await ask(mock_server, [{"content": "ok"}], tmp_path, False)
    req = srv.requests[0]
    assert (req["reasoning_effort"], req["temperature"], req["top_p"], req["top_k"]) == ("high", 0.6, 0.95, 20)
    assert req["max_tokens"] == 16000 and req["model"] == "qwen4"
    assert "chat_template_kwargs" not in req


async def test_request_fields_for_llamacpp(mock_server, tmp_path):
    _, srv = await ask(mock_server, [{"content": "ok"}], tmp_path, False, engine="llamacpp", reasoning_effort="xhigh")
    req = srv.requests[0]
    assert req["chat_template_kwargs"] == {"reasoning_effort": "xhigh"} and "reasoning_effort" not in req
    assert req["top_k"] == 20


@pytest.mark.parametrize("stream", [False, True])
async def test_ids_from_the_server_are_never_kept_so_they_cannot_repeat_across_replies(mock_server, tmp_path, stream):
    srv = await mock_server([{"tool_calls": [CALL]}, {"tool_calls": [CALL]}])
    model = make_model(Config.load(None, workspace=tmp_path, base_url=srv.url))
    if stream:
        model = model.model_copy(update={"streaming": True})
    first, second = await model.ainvoke([HumanMessage("a")]), await model.ainvoke([HumanMessage("b")])
    ids = [first.tool_calls[0]["id"], second.tool_calls[0]["id"]]
    assert len(set(ids)) == 2 and all(i.startswith("call_") and len(i) == 29 for i in ids)


@pytest.mark.parametrize("stream", [False, True])
async def test_reply_cut_off_without_a_tool_call_is_marked(mock_server, tmp_path, stream):
    msg, _ = await ask(mock_server, [{"content": "The first half of an ans", "reasoning": "long thinking", "finish_reason": "length"}],
                       tmp_path, stream)
    assert msg.response_metadata["finish_reason"] == "length" and msg.additional_kwargs["vigil_cut_off"] is True
    whole, _ = await ask(mock_server, [{"content": "complete"}], tmp_path, stream)
    assert "vigil_cut_off" not in whole.additional_kwargs


@pytest.mark.parametrize("stream", [False, True])
async def test_broken_arguments_are_not_sent_back_to_the_server_as_they_came(mock_server, tmp_path, stream):
    srv = await mock_server([{"tool_calls": [CUT], "finish_reason": "length"}, {"content": "ok"}])
    model = make_model(Config.load(None, workspace=tmp_path, base_url=srv.url))
    if stream:
        model = model.model_copy(update={"streaming": True})
    broken = await model.ainvoke([HumanMessage("a")])
    assert broken.invalid_tool_calls[0]["args"] == "{}" and '"path": "a.txt"' in broken.invalid_tool_calls[0]["error"]
    from langchain_core.messages import ToolMessage
    await model.ainvoke([HumanMessage("a"), broken, ToolMessage("not executed", tool_call_id=broken.invalid_tool_calls[0]["id"])])
    sent = srv.requests[1]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(sent) == {}


async def test_proxy_settings_of_the_environment_are_ignored(mock_server, tmp_path, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    msg, srv = await ask(mock_server, [{"content": "direct"}], tmp_path, False)
    assert msg.content == "direct" and len(srv.requests) == 1
