"""One flat stream of JSON-serialisable events for a run; the terminal, the headless runner and the log all read it.

Event types: thinking_delta, text_delta {text}; tool_call {id, name, args[, error]}; tool_result {id, name, text, ok};
approval_request {id, name, args}; requirements {items}; check {kind, unmet} (kind format: {demand, removed}, the
text cut from the answer); usage {prompt_tokens,
completion_tokens, cached_tokens, thinking_sent, tok_per_s, first_token_s} (thinking_sent: estimated tokens of earlier
thinking the request carried; None when thinking is not sent back); notice {text} (the run stopped short of an
answer); error {text};
thinking_trim {before, after, replies} (old thinking dropped near the context limit);
answer {text} (the final reply as it stands at the end of the run; streamed text is only a preview of it);
asked_again (the model is asked again within one step, vigil.again, after part of a reply streamed: that reply is
not used);
done {reason: answer | stopped | approval | error | cancelled}.
"""
import time
from typing import Any, AsyncIterator

import openai

from vigil.answer import final_answer
from vigil.compact import SENT
from vigil.model import silent
from langchain_core.messages import AIMessage, AIMessageChunk, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

UNREACHABLE = "model server is not reachable at {url}; check that it is running"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else str(b.get("text", "")) for b in content if isinstance(b, (str, dict)))
    return str(content)


def _new_after_repair(messages: list, node: str, waiting: set) -> list:
    """The new messages of an update that replaces the whole history: LangChain does so in the model step when an
    earlier reply had a broken call, to answer it. New are the answers to calls shown in this run and, from the model,
    the reply at the end; the rest was shown before."""
    tail = len(messages)
    while node == "model" and tail > 1 and isinstance(messages[tail - 1], AIMessage):
        tail -= 1
    return [m for m in messages[1:tail] if isinstance(m, ToolMessage) and m.tool_call_id in waiting] + messages[tail:]


def error_text(exc: BaseException, base_url: str, timeout: float = 1800) -> str:
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:          # the framework may wrap the connection error
        if silent(cause):
            return (f"the model server took the request and then sent nothing for {timeout:g} s, so the request was given up. "
                    "Check the server (/model status); /retry asks again.")
        if isinstance(cause, (openai.APIConnectionError, ConnectionError)):
            return UNREACHABLE.format(url=base_url)
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code == 400 and "context" in str(exc.message).lower() and "exceed" in str(exc.message).lower():
            return (f"the conversation no longer fits into the model's context ({exc.message}). "
                    "Type /compact to replace its older part by a summary, then /retry.")
        return f"model server answered with an error (HTTP {exc.status_code}): {exc.message}"
    return f"{type(exc).__name__}: {exc}"


async def stream_events(agent, input: Any, config: dict, *, base_url: str = "", timeout: float = 1800) -> AsyncIterator[dict]:
    reason = "answer"
    call_started = time.monotonic()        # when the current model call was sent
    first_token: float | None = None       # when its first piece arrived
    text_streamed = False
    stopped = False                        # the run ended on a notice (cut off, step limit, broken calls), not an answer
    replies: set[str] = set()              # ids of the replies the model wrote in this run
    waiting: set[str] = set()              # ids of the calls shown in this run that have no result yet
    try:
        async for mode, payload in agent.astream(input, config, stream_mode=["messages", "updates", "custom"]):
            if mode == "messages":
                chunk = payload[0]
                if not isinstance(chunk, AIMessageChunk):
                    continue
                thinking = chunk.additional_kwargs.get("reasoning_content")
                text = _text(chunk.content)
                if first_token is None and (thinking or text or chunk.tool_call_chunks):
                    first_token = time.monotonic()
                if thinking:
                    yield {"type": "thinking_delta", "text": thinking}
                if text:
                    text_streamed = True
                    yield {"type": "text_delta", "text": text}
            elif mode == "custom":
                if isinstance(payload, dict) and payload.get("type") == "asked_again":
                    if text_streamed:                 # only a reply that was shown in part needs ending on screen
                        text_streamed = False
                        yield payload
                elif isinstance(payload, dict) and isinstance(payload.get("type"), str):
                    stopped = stopped or payload["type"] == "notice"
                    yield payload
            else:
                for node, update in payload.items():
                    if node == "__interrupt__":
                        for pending in update:
                            reason = "approval"
                            yield approval_event(pending)
                        continue
                    if node.endswith(".before_agent") or node.startswith("Compaction."):   # these only rewrite the stored history
                        continue
                    messages = update.get("messages") if isinstance(update, dict) else None
                    repaired = bool(messages) and isinstance(messages[0], RemoveMessage) and messages[0].id == REMOVE_ALL_MESSAGES
                    if repaired:
                        messages = _new_after_repair(messages, node, waiting)
                    for msg in messages if isinstance(messages, list) else []:
                        if isinstance(msg, AIMessage):
                            now = time.monotonic()
                            if node != "model":                               # a stop message a middleware wrote
                                if msg.id in replies:                         # or a check rewrote a reply in place
                                    continue
                                if _text(msg.content):
                                    stopped = True
                                    yield {"type": "notice", "text": _text(msg.content)}
                                continue
                            if msg.additional_kwargs.get("vigil_notice"):      # the run ended without an answer
                                stopped = True
                                yield {"type": "notice", "text": _text(msg.content)}
                            elif _text(msg.content) and not text_streamed:
                                yield {"type": "text_delta", "text": _text(msg.content)}
                            if node == "model":
                                replies.add(msg.id)
                                used = msg.usage_metadata or {}
                                out = used.get("output_tokens")
                                seconds = now - first_token if first_token is not None else 0.0
                                yield {"type": "usage", "prompt_tokens": used.get("input_tokens"), "completion_tokens": out,
                                       "cached_tokens": (used.get("input_token_details") or {}).get("cache_read"),
                                       "thinking_sent": msg.response_metadata.get(SENT),
                                       "tok_per_s": round(out / seconds, 1) if out and seconds > 0 else None,
                                       "first_token_s": round(first_token - call_started, 2) if first_token is not None else None}
                            waiting.update(c["id"] for c in [*msg.tool_calls, *msg.invalid_tool_calls])
                            for c in msg.tool_calls:
                                yield {"type": "tool_call", "id": c["id"], "name": c["name"], "args": c["args"]}
                            for c in msg.invalid_tool_calls:
                                yield {"type": "tool_call", "id": c["id"], "name": c["name"] or "unknown", "args": c["args"], "error": c["error"]}
                            call_started, first_token, text_streamed = now, None, False
                        elif isinstance(msg, ToolMessage):
                            waiting.discard(msg.tool_call_id)
                            yield {"type": "tool_result", "id": msg.tool_call_id, "name": msg.name or "", "text": _text(msg.content),
                                   "ok": msg.status != "error"}
                            if not repaired:          # an answer to a broken call comes with the reply it preceded
                                call_started, first_token, text_streamed = time.monotonic(), None, False
        if reason == "answer":
            answer = final_answer((await agent.aget_state(config)).values.get("messages", []), replies)
            if answer is not None and _text(answer.content):
                yield {"type": "answer", "text": _text(answer.content)}
    except Exception as exc:       # noqa: BLE001 - every failure of a run becomes one plain event
        reason = "error"
        yield {"type": "error", "text": error_text(exc, base_url, timeout)}
    yield {"type": "done", "reason": "stopped" if stopped and reason == "answer" else reason}


def approval_event(pending) -> dict:
    value = pending.value if isinstance(pending.value, dict) else {}
    return {"type": "approval_request", "id": pending.id, "name": value.get("name", ""), "args": value.get("args", {})}
