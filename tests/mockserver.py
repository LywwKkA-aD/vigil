"""A scripted stand-in for the model server: OpenAI-compatible chat completions on an ephemeral local port.

Each POST /v1/chat/completions pops the next reply from the script. Reply keys (all optional):
content, reasoning, tool_calls [{id, name, arguments (raw string)}], finish_reason, usage, status + error, delay
(seconds before the reply starts), pace (seconds between the pieces of a streamed reply; without it they come at once).
"""
import asyncio
import json


def _chunks(text, n):
    return [text[i:i + n] for i in range(0, len(text), n)] or [""]


class MockServer:
    def __init__(self, script, port=0):
        self.port = port
        self.script = list(script)
        self.requests = []
        self.dropped = 0          # requests the client closed while the reply was delayed
        self._server = None
        self.url = ""

    async def start(self):
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", self.port)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/v1"

    async def stop(self):
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            request_line, *header_lines = head.decode().split("\r\n")
            method, path, _ = request_line.split(" ", 2)
            headers = {k.lower(): v.strip() for k, v in (h.split(":", 1) for h in header_lines if ":" in h)}
            body = await reader.readexactly(int(headers.get("content-length", 0)))
            if method == "GET" and path.endswith("/models"):
                await self._json(writer, 200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
            elif method == "POST" and path.endswith("/chat/completions"):
                await self._chat(reader, writer, json.loads(body or b"{}"))
            else:
                await self._json(writer, 404, {"error": {"message": "not found"}})
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _json(self, writer, status, payload):
        data = json.dumps(payload).encode()
        writer.write(f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                     f"Connection: close\r\n\r\n".encode() + data)
        await writer.drain()

    async def _chat(self, reader, writer, req):
        self.requests.append(req)
        if not self.script:
            return await self._json(writer, 500, {"error": {"message": "mock script exhausted"}})
        reply = self.script.pop(0)
        if reply.get("delay"):                      # wait, but notice when the client closes the connection
            gone = asyncio.ensure_future(reader.read(1))
            await asyncio.wait([gone], timeout=reply["delay"])
            if gone.done():
                self.dropped += 1
                return
            gone.cancel()
        if reply.get("status", 200) != 200:
            return await self._json(writer, reply["status"], {"error": {"message": reply.get("error", "error"), "type": "invalid_request_error"}})
        calls = reply.get("tool_calls") or []
        finish = reply.get("finish_reason") or ("tool_calls" if calls else "stop")
        usage = reply.get("usage") or {"prompt_tokens": 100 + 10 * len(req.get("messages", [])), "completion_tokens": 20, "total_tokens": 0}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        base = {"id": "chatcmpl-mock", "created": 0, "model": req.get("model", "mock")}
        if not req.get("stream"):
            msg = {"role": "assistant", "content": reply.get("content")}
            if reply.get("reasoning") is not None:
                msg["reasoning_content"] = reply["reasoning"]
            if calls:
                msg["tool_calls"] = [{"id": c.get("id", ""), "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
            return await self._json(writer, 200, {**base, "object": "chat.completion", "usage": usage,
                                                  "choices": [{"index": 0, "message": msg, "finish_reason": finish}]})
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")

        async def send(delta, finish_reason=None, **extra):
            chunk = {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}], **extra}
            writer.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            await writer.drain()
            if reply.get("pace"):
                await asyncio.sleep(reply["pace"])

        await send({"role": "assistant", "content": None})
        for piece in _chunks(reply.get("reasoning") or "", 7) if reply.get("reasoning") else []:
            await send({"reasoning_content": piece})
        for piece in _chunks(reply.get("content") or "", 7) if reply.get("content") else []:
            await send({"content": piece})
        for i, c in enumerate(calls):
            await send({"tool_calls": [{"index": i, "id": c.get("id", ""), "type": "function", "function": {"name": c["name"], "arguments": ""}}]})
            for piece in _chunks(c["arguments"], 5):
                await send({"tool_calls": [{"index": i, "function": {"arguments": piece}}]})
        await send({}, finish)
        if (req.get("stream_options") or {}).get("include_usage"):
            writer.write(b"data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [], "usage": usage}).encode() + b"\n\n")
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
