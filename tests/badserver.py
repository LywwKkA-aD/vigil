"""A model server that misbehaves on purpose: the scripted mock (tests/mockserver.py) plus replies it cannot give.

Extra reply keys (one reply per request, as in MockServer):
  hang: True               take the request and never answer (until the client goes away)
  raw: bytes               the whole HTTP response as given, then the connection is closed
  sse: [bytes, ...]        a 200 event stream of these pieces as given (each one written and flushed on its own),
                           `chunked`: sent with Transfer-Encoding chunked; `end`: "close" (default, after the pieces,
                           without anything more), "break" (close in the middle of a chunk), "hang" (keep the
                           connection open and send nothing more)
  pace: seconds            pause between two pieces of `sse`
"""
import asyncio
import json

from tests.mockserver import MockServer


def chunk(delta, finish_reason=None, **extra) -> bytes:
    body = {"id": "chatcmpl-bad", "created": 0, "model": "mock", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}], **extra}
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def usage(prompt=100, completion=20) -> bytes:
    body = {"id": "chatcmpl-bad", "created": 0, "model": "mock", "object": "chat.completion.chunk", "choices": [],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}
    return b"data: " + json.dumps(body).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


class BadServer(MockServer):
    def __init__(self, script, port=0):
        super().__init__(script, port)
        self.writers = set()

    async def _handle(self, reader, writer):
        self.writers.add(writer)
        try:
            await super()._handle(reader, writer)
        finally:
            self.writers.discard(writer)

    async def drop_all(self):
        """Close every open connection, as a server that dies does."""
        for writer in list(self.writers):
            writer.transport.abort()

    async def _until_gone(self, reader, seconds=3600):
        gone = asyncio.ensure_future(reader.read(1))
        await asyncio.wait([gone], timeout=seconds)
        if gone.done():
            self.dropped += 1
        else:
            gone.cancel()

    async def _chat(self, reader, writer, req):
        reply = self.script[0] if self.script else {}
        if not any(k in reply for k in ("hang", "raw", "sse")):
            return await super()._chat(reader, writer, req)
        self.requests.append(req)
        self.script.pop(0)
        if reply.get("hang"):
            return await self._until_gone(reader)
        if "raw" in reply:
            writer.write(reply["raw"])
            await writer.drain()
            return
        chunked = reply.get("chunked")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     + (b"Transfer-Encoding: chunked\r\n" if chunked else b"Connection: close\r\n") + b"\r\n")
        for piece in reply["sse"]:
            writer.write(b"%x\r\n%s\r\n" % (len(piece), piece) if chunked else piece)
            await writer.drain()
            if reply.get("pace"):
                await asyncio.sleep(reply["pace"])
        end = reply.get("end", "close")
        if end == "break":
            writer.write(b"40\r\ndata: {\"id\"")       # a chunk that announces 64 bytes and stops after 13
            await writer.drain()
            writer.transport.abort()
        elif end == "hang":
            await self._until_gone(reader)
        elif chunked:
            writer.write(b"0\r\n\r\n")
            await writer.drain()
