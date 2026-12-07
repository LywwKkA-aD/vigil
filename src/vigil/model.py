"""The model client: ChatOpenAI for a local OpenAI-compatible server, with these corrections.

1. `reasoning_content` (the model's thinking) is kept in `additional_kwargs`; the stock client drops it. With
   `send_thinking` it is also sent back on later requests (see thinking.py). Servers that name the field
   `reasoning` (newer vLLM) are read the same way.
2. Every tool call gets a fresh id of our own, so results and approvals pair up whatever ids the server sends.
3. A tool call that was cut off (finish_reason "length") or whose arguments are not a JSON object is never
   returned as a valid call. The stock client's streaming path completes a cut-off JSON string and would run it.
   A reply the server broke off (finish_reason "abort", or a stream that ended without any finish_reason) is
   incomplete in the same way: its calls are not run and the reply is marked, so the run does not pass it off as
   a finished answer.
4. A lone surrogate (a JSON escape such as "\\ud83d" with no partner) is replaced by U+FFFD wherever the server's
   reply carries one. Such a string cannot be written as UTF-8: the log, the screen and every later request would fail.
"""
import json
import re
import uuid
from typing import Any

import openai
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.messages.tool import invalid_tool_call, tool_call
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from vigil.config import Config
from vigil.thinking import KEY, sent_thinking

_RAW = "vigil_raw_tool_calls"     # stream path: the calls exactly as the server sent them, as a JSON string
TRUNCATED = "truncated by max_tokens: the tool call was cut off before it was complete"
BROKEN_OFF = "the model server broke off the reply before it was complete (finish reason: {reason})"
COMPLETE = ("stop", "tool_calls", "function_call")      # the finish reasons of a reply the server ended normally


_LONE = re.compile("[\ud800-\udfff]")


def clean(value: Any) -> Any:
    """`value` with every lone surrogate in its strings replaced by U+FFFD (dicts and lists are walked)."""
    if isinstance(value, str):
        return value if value.isascii() else _LONE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def _reasoning(message: dict) -> str | None:
    """The thinking in a message or delta from the server, under either name the servers use."""
    for key in ("reasoning_content", "reasoning"):
        if isinstance(message.get(key), str):
            return message[key]
    return None


def _strict_args(raw: str) -> tuple[dict | None, str | None]:
    """Parse raw tool-call arguments. Only a complete JSON object is accepted; an empty string means no arguments."""
    if not raw.strip():
        return {}, None
    try:
        value = clean(json.loads(raw))
    except json.JSONDecodeError as e:
        return None, f"arguments are not valid JSON ({e.msg} at position {e.pos})"
    if not isinstance(value, dict):
        return None, "arguments must be a JSON object"
    return value, None


def _refused(name: str, raw: str, error: str) -> dict:
    """An invalid call. Its arguments are stored as `{}`: the raw text goes into every later request and a server
    that parses arguments would reject broken JSON for the rest of the session. The raw text stays in the error."""
    return invalid_tool_call(name=name, args="{}", id=None, error=f"{error}; the arguments received were: {raw[:500]}")


def finalize(msg: AIMessage) -> AIMessage:
    """Apply corrections 2 and 3 to a complete model reply."""
    kwargs = dict(msg.additional_kwargs)
    finish = msg.response_metadata.get("finish_reason")
    cut_off = finish not in COMPLETE
    why = TRUNCATED if finish == "length" else BROKEN_OFF.format(reason=finish or "none")
    valid, invalid = [], []
    for c in json.loads(kwargs.pop(_RAW, None) or "[]"):
        args, error = _strict_args(c["args"])
        if cut_off:
            invalid.append(_refused(c["name"], c["args"], why))
        elif error:
            invalid.append(_refused(c["name"], c["args"], error))
        else:
            valid.append(tool_call(name=c["name"], args=args, id=None))
    for c in valid + invalid:                      # ids from the server may be empty or repeat, also across replies
        c["id"] = "call_" + uuid.uuid4().hex[:24]
    if cut_off and not valid and not invalid:
        kwargs["vigil_cut_off"] = True             # the answer itself is incomplete; reported by the agent
        if finish != "length":
            kwargs["vigil_broken_off"] = finish or "none"
    kwargs.pop("tool_calls", None)                 # the raw OpenAI copy would bypass the corrected lists
    return AIMessage(content=msg.content, additional_kwargs=kwargs, response_metadata=msg.response_metadata,
                     tool_calls=valid, invalid_tool_calls=invalid, usage_metadata=msg.usage_metadata, id=msg.id, name=msg.name)


class LocalChat(ChatOpenAI):
    send_thinking: bool = False        # earlier replies go back to the server with their thinking

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        sent = payload.get("messages")
        if self.send_thinking and isinstance(sent, list):
            messages = self._convert_input(input_).to_messages()
            if len(messages) == len(sent):             # the stock client converts them one to one
                for message, out in zip(messages, sent):
                    if (thinking := sent_thinking(message)) is not None:
                        out[KEY] = thinking
        return payload

    def _create_chat_result(self, response: Any, generation_info: dict | None = None):
        # Tool calls are taken out before the stock parser sees them and rebuilt strictly in finalize().
        data = clean(response if isinstance(response, dict) else response.model_dump())
        raw_per_choice = []
        for choice in data.get("choices") or []:
            message = choice.get("message") or {}
            calls = message.pop("tool_calls", None) or []
            raw_per_choice.append([{"name": (c.get("function") or {}).get("name") or "", "id": c.get("id") or "",
                                    "args": (c.get("function") or {}).get("arguments") or ""} for c in calls])
        result = super()._create_chat_result(data, generation_info)
        for generation, choice, raw in zip(result.generations, data.get("choices") or [], raw_per_choice):
            reasoning = _reasoning(choice.get("message") or {})
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
            if raw:
                generation.message.additional_kwargs[_RAW] = json.dumps(raw)
        return result

    def _convert_chunk_to_generation_chunk(self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None):
        chunk = clean(chunk)
        generation = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if generation is not None and choices:
            piece = _reasoning(choices[0].get("delta") or {})
            if piece:
                generation.message.additional_kwargs["reasoning_content"] = piece
        return generation

    async def _astream(self, *args: Any, **kwargs: Any):
        calls: list[tuple[int, dict]] = []      # (index, call) in the order the calls began
        latest: dict[int, dict] = {}            # the call each index is adding to now
        usage = None                            # the server's last count for this request
        async for generation in super()._astream(*args, **kwargs):
            # Pieces are added up into the reply, and so are their counts. Some servers repeat a running total on
            # every piece (or on the last two), which would multiply it: only the last count is kept.
            if isinstance(generation.message, AIMessageChunk) and generation.message.usage_metadata:
                usage = generation.message.usage_metadata
                generation.message.usage_metadata = None
            for tc in getattr(generation.message, "tool_call_chunks", None) or []:
                index, new_id = tc.get("index") or 0, tc.get("id") or ""
                slot = latest.get(index)
                # Some servers stream every parallel call under index 0: a piece with a name and a new id starts a call.
                if slot is None or (new_id and slot["id"] and new_id != slot["id"] and tc.get("name")):
                    slot = latest[index] = {"name": "", "args": "", "id": ""}
                    calls.append((index, slot))
                slot["name"] += tc.get("name") or ""
                slot["args"] += tc.get("args") or ""
                slot["id"] = slot["id"] or new_id
            yield generation
        if calls or usage:
            ordered = [call for _, call in sorted(calls, key=lambda pair: pair[0])]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=usage,
                                                             additional_kwargs={_RAW: json.dumps(ordered)} if calls else {}))

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return finalize(await super().ainvoke(input, config, **kwargs))


def silent(exc: BaseException) -> bool:
    """The server took the request and then sent nothing until the time limit. (Not reaching it at all is different.)
    The libraries wrap the error several times, so the whole chain of causes is looked at."""
    cause: BaseException | None = exc if isinstance(exc, openai.APITimeoutError) else None
    for _ in range(8):
        if cause is None:
            return False
        if type(cause).__name__ == "ReadTimeout":
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def make_model(cfg: Config) -> LocalChat:
    extra: dict[str, Any] = {"top_k": cfg.top_k, "max_tokens": cfg.max_tokens}
    effort: str | None = cfg.reasoning_effort
    if cfg.engine == "llamacpp":
        extra["chat_template_kwargs"] = {"reasoning_effort": cfg.reasoning_effort}
        effort = None
    return LocalChat(model=cfg.model, base_url=cfg.base_url, api_key="local", temperature=cfg.temperature, top_p=cfg.top_p,
                     reasoning_effort=effort, extra_body=extra, use_responses_api=False,
                     send_thinking=cfg.send_thinking == "all",
                     stream_usage=True, max_retries=0,
                     # The limit must be given here: a limit set only on the HTTP client below is replaced by "none".
                     timeout=openai.Timeout(cfg.request_timeout, connect=10),
                     # No proxy from the environment: the conversation goes to the configured address and nowhere else.
                     http_async_client=openai.DefaultAsyncHttpxClient(trust_env=False))
