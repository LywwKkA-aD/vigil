"""The model client: ChatOpenAI for a local OpenAI-compatible server, with three corrections.

1. `reasoning_content` (the model's thinking) is kept in `additional_kwargs`; the stock client drops it.
2. A tool call whose id is empty or repeated gets a fresh id, so results and approvals pair up.
3. A tool call that was cut off (finish_reason "length") or whose arguments are not a JSON object is never
   returned as a valid call. The stock client's streaming path completes a cut-off JSON string and would run it.
"""
import json
import uuid
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.messages.tool import invalid_tool_call, tool_call
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from vigil.config import Config

_RAW = "vigil_raw_tool_calls"     # stream path: the calls exactly as the server sent them, as a JSON string
TRUNCATED = "truncated by max_tokens: the tool call was cut off before it was complete"


def _strict_args(raw: str) -> tuple[dict | None, str | None]:
    """Parse raw tool-call arguments. Only a complete JSON object is accepted; an empty string means no arguments."""
    if not raw.strip():
        return {}, None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, f"arguments are not valid JSON ({e.msg} at position {e.pos})"
    if not isinstance(value, dict):
        return None, "arguments must be a JSON object"
    return value, None


def finalize(msg: AIMessage) -> AIMessage:
    """Apply corrections 2 and 3 to a complete model reply."""
    kwargs = dict(msg.additional_kwargs)
    raw_calls = kwargs.pop(_RAW, None)
    if raw_calls is not None:                      # stream path: rebuild both lists from what the server sent
        valid, invalid = [], []
        for c in json.loads(raw_calls):
            args, error = _strict_args(c["args"])
            if error:
                invalid.append(invalid_tool_call(name=c["name"], args=c["args"], id=c["id"], error=error))
            else:
                valid.append(tool_call(name=c["name"], args=args, id=c["id"]))
    else:
        valid, invalid = list(msg.tool_calls), list(msg.invalid_tool_calls)
    if msg.response_metadata.get("finish_reason") == "length":
        for c in invalid:
            c["error"] = TRUNCATED
        invalid += [invalid_tool_call(name=c["name"], args=json.dumps(c["args"]), id=c["id"], error=TRUNCATED) for c in valid]
        valid = []
    seen: set[str] = set()
    for c in valid + invalid:
        if not c.get("id") or c["id"] in seen:
            c["id"] = "call_" + uuid.uuid4().hex[:24]
        seen.add(c["id"])
    kwargs.pop("tool_calls", None)                 # the raw OpenAI copy would bypass the corrected lists
    return AIMessage(content=msg.content, additional_kwargs=kwargs, response_metadata=msg.response_metadata,
                     tool_calls=valid, invalid_tool_calls=invalid, usage_metadata=msg.usage_metadata, id=msg.id, name=msg.name)


class LocalChat(ChatOpenAI):
    def _create_chat_result(self, response: Any, generation_info: dict | None = None):
        # Tool calls are taken out before the stock parser sees them and rebuilt strictly in finalize().
        data = response if isinstance(response, dict) else response.model_dump()
        raw_per_choice = []
        for choice in data.get("choices") or []:
            message = choice.get("message") or {}
            calls = message.pop("tool_calls", None) or []
            raw_per_choice.append([{"name": (c.get("function") or {}).get("name") or "", "id": c.get("id") or "",
                                    "args": (c.get("function") or {}).get("arguments") or ""} for c in calls])
        result = super()._create_chat_result(data, generation_info)
        for generation, choice, raw in zip(result.generations, data.get("choices") or [], raw_per_choice):
            reasoning = (choice.get("message") or {}).get("reasoning_content")
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
            if raw:
                generation.message.additional_kwargs[_RAW] = json.dumps(raw)
        return result

    def _convert_chunk_to_generation_chunk(self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None):
        generation = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if generation is not None and choices:
            piece = (choices[0].get("delta") or {}).get("reasoning_content")
            if piece:
                generation.message.additional_kwargs["reasoning_content"] = piece
        return generation

    async def _astream(self, *args: Any, **kwargs: Any):
        calls: dict[int, dict] = {}
        async for generation in super()._astream(*args, **kwargs):
            for tc in getattr(generation.message, "tool_call_chunks", None) or []:
                slot = calls.setdefault(tc.get("index") or 0, {"name": "", "args": "", "id": ""})
                slot["name"] += tc.get("name") or ""
                slot["args"] += tc.get("args") or ""
                slot["id"] = slot["id"] or tc.get("id") or ""
            yield generation
        if calls:
            ordered = [calls[i] for i in sorted(calls)]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={_RAW: json.dumps(ordered)}))

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return finalize(await super().ainvoke(input, config, **kwargs))


def make_model(cfg: Config) -> LocalChat:
    extra: dict[str, Any] = {"top_k": cfg.top_k, "max_tokens": cfg.max_tokens}
    effort: str | None = cfg.reasoning_effort
    if cfg.engine == "llamacpp":
        extra["chat_template_kwargs"] = {"reasoning_effort": cfg.reasoning_effort}
        effort = None
    return LocalChat(model=cfg.model, base_url=cfg.base_url, api_key="local", temperature=cfg.temperature, top_p=cfg.top_p,
                     reasoning_effort=effort, extra_body=extra, use_responses_api=False,
                     stream_usage=True, timeout=1800, max_retries=0)
