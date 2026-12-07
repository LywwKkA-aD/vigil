import json

import httpx


async def test_non_stream_reply_has_scripted_fields(mock_server):
    srv = await mock_server([{"content": "hello", "reasoning": "let me think",
                              "tool_calls": [{"id": "c1", "name": "ls", "arguments": '{"path": "/"}'}]}])
    async with httpx.AsyncClient() as c:
        r = await c.post(srv.url + "/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "hello"
    assert msg["reasoning_content"] == "let me think"
    assert msg["tool_calls"][0]["function"] == {"name": "ls", "arguments": '{"path": "/"}'}
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert srv.requests[0]["messages"][0]["content"] == "hi"


async def test_stream_reply_splits_reasoning_content_and_arguments(mock_server):
    srv = await mock_server([{"content": "final answer", "reasoning": "step one, step two",
                              "tool_calls": [{"id": "c1", "name": "ls", "arguments": '{"path": "/tmp"}'}]}])
    chunks = []
    async with httpx.AsyncClient() as c:
        async with c.stream("POST", srv.url + "/chat/completions",
                            json={"model": "m", "stream": True, "stream_options": {"include_usage": True}, "messages": []}) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == "step one, step two"
    assert "".join(d.get("content") or "" for d in deltas) == "final answer"
    args = "".join(tc["function"].get("arguments") or "" for d in deltas for tc in d.get("tool_calls") or [])
    assert args == '{"path": "/tmp"}'
    assert sum(1 for d in deltas for tc in d.get("tool_calls") or [] if tc["function"].get("arguments")) > 1
    assert chunks[-1]["usage"]["prompt_tokens"] > 0


async def test_scripted_error_status_and_exhausted_script(mock_server):
    srv = await mock_server([{"status": 400, "error": "request exceeds the context window"}])
    async with httpx.AsyncClient() as c:
        r1 = await c.post(srv.url + "/chat/completions", json={"messages": []})
        r2 = await c.post(srv.url + "/chat/completions", json={"messages": []})
    assert r1.status_code == 400 and "context window" in r1.json()["error"]["message"]
    assert r2.status_code == 500 and "script exhausted" in r2.json()["error"]["message"]
