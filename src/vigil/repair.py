"""Tool-call repair: a broken or misplaced tool call never ends a turn silently.

- A call the model wrote as text is promoted to a real call only when the answer is nothing but such blocks, or when
  there is no answer at all and the thinking ends with them; it must name a declared tool and have readable
  arguments. Two forms are read: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` and
  `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`. Markup that is quoted from a
  file or followed by more text is never a call: text the model read must not become an action.
- An answer that is nothing but such blocks is never the answer. Blocks that cannot be run (a tool that does not
  exist, arguments that cannot be read, a request that declared no tools: the last step of a run) become invalid
  calls: nothing is executed and the model is asked again. A run on the real model once ended at call 70 of 150 with
  such a block shown as its answer.
- A reply none of whose calls fits its tool's parameters (a command sent as a list) gets invalid calls before
  approvals or tools see them. Next to a call that fits, such a call goes on, and the tool rejects it with its own error.
- A reply whose only tool calls are invalid gets an error result for each and the model is asked again in the same
  run. After `max_retries` broken replies in a row the run ends with a plain notice.
- A reply with no answer and no tool call (only thinking, or nothing at all) is not the end of the run either: the
  model is asked again, up to `max_retries` times in a row (EmptyReply). A run on the real model once ended at call
  10 of 150 with 8,000 tokens of thinking about the script it was going to write, and nothing else.
"""
import json
import re
import uuid
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelResponse, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.tool import invalid_tool_call, tool_call
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from vigil.checks import NOTE, _is_final, _run_messages, _text, steps_left

# One block; the body is a JSON object, the parameter form, or (last) anything else, which is then unreadable.
_MARKUP = re.compile(r"<tool_call>\s*(?:(\{.*?\})|<function=([^>\n]+)>(.*?)</function>|(.*?))\s*</tool_call>", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
_NAME = re.compile(r"[\w.-]{1,64}")
UNREADABLE = "the call was written as text and could not be read: it needs the name of a tool and its arguments as a JSON object"
NO_SUCH_TOOL = "there is no tool named `{name}`; the tools are: {tools}"
NOT_ALONE = "another call in the same reply could not be run, so this one was not run either"
NOTICE = ("Stopped: the model sent a broken tool call {n} times in a row and nothing was executed. "
          "Send the request again or rephrase it.")


EMPTY_REPLY = "empty_reply"
EMPTY = ("Your last reply had no answer and no tool call: only thinking, or nothing. Nothing was done. Go on from "
         "where you were: make the next tool call now, or give the final answer as text.")
NO_TOOLS = "no tools can be used on this step; give the answer as text"
CUT_OFF = ("The reply was cut off: it reached the max_tokens limit before it was complete. Ask for a shorter answer, "
           "lower the thinking level with /effort, or raise max_tokens in the settings.")
BROKEN_OFF = ("The reply is incomplete: the model server broke it off (finish reason: {reason}). /retry asks again; "
              "if it happens again, check the server (/model status).")


def _declared(tools: list[Any]) -> set[str]:
    names = set()
    for t in tools or []:
        name = t.get("name") or (t.get("function") or {}).get("name") if isinstance(t, dict) else getattr(t, "name", None)
        if name:
            names.add(name)
    return names


def _schemas(tools: list[Any]) -> dict[str, type[BaseModel]]:
    """The parameter models of the declared tools, as the tools themselves validate their arguments."""
    found = {}
    for t in tools or []:
        schema = getattr(t, "tool_call_schema", None) if isinstance(t, BaseTool) else None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            found[t.name] = schema
    return found


def _misfit(call: dict, schemas: dict[str, type[BaseModel]]) -> str | None:
    """Why the call's arguments do not fit its tool's parameters, or None when they fit (or the tool is unknown here)."""
    schema = schemas.get(call["name"])
    if schema is None:
        return None
    try:
        schema.model_validate(call["args"])
    except ValidationError as e:
        return "; ".join(f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}" for err in e.errors()[:3])
    except Exception:              # noqa: BLE001 - a schema that cannot judge leaves the call to the tool's own check
        return None
    return None


def _checked(msg: AIMessage, schemas: dict[str, type[BaseModel]]) -> AIMessage:
    """The reply with its calls moved to the invalid calls when none of them fits its tool. When some call fits, the
    reply is left as it is: the tools reject the others with their own error, and the model sees what it sent. An
    invalid call next to valid ones would get no result of ours, only the framework's generic one, and the framework
    would rewrite (and the run would show again) the whole history to add it."""
    if not msg.tool_calls:
        return msg
    invalid = []
    for c in msg.tool_calls:
        if (problem := _misfit(c, schemas)) is None:
            return msg
        sent = json.dumps(c["args"], ensure_ascii=False, default=str)[:500]
        invalid.append(invalid_tool_call(name=c["name"], args="{}", id=c["id"],
                                         error=f"{problem}; the arguments received were: {sent}"))
    return msg.model_copy(update={"tool_calls": [], "invalid_tool_calls": [*msg.invalid_tool_calls, *invalid]})


def _trailing(text: str) -> tuple[list[re.Match], int]:
    """The run of markup blocks that ends the (stripped) text, and where that run starts."""
    blocks, end = [], len(text)
    for block in reversed(list(_MARKUP.finditer(text))):
        if text[block.end():end].strip():
            break
        blocks.insert(0, block)
        end = block.start()
    return blocks, end


def without_trailing_calls(text: str) -> str:
    """The text without the markup blocks at its end: what is left of a thinking whose calls were promoted."""
    text = (text or "").strip()
    return text[:_trailing(text)[1]].rstrip()


def _typed(name: str, args: dict, schemas: dict[str, type[BaseModel]]) -> dict:
    """Arguments read from the parameter form are all text. Where the tool's parameters do not take the text as it
    is (a list, an object), the value is read as JSON; what still does not fit is left for the usual check."""
    schema = schemas.get(name)
    if schema is None:
        return args
    try:
        schema.model_validate(args)
        return args
    except ValidationError as e:
        misfits = {err["loc"][0] for err in e.errors() if err["loc"]}
    except Exception:              # noqa: BLE001 - a schema that cannot judge leaves the arguments as they are
        return args
    typed = dict(args)
    for key in misfits:
        if isinstance(args.get(key), str):
            try:
                typed[key] = json.loads(args[key])
            except ValueError:
                pass
    return typed


def _read(block: re.Match, schemas: dict[str, type[BaseModel]]) -> tuple[str | None, dict | None]:
    """(tool name, arguments) of one block; the arguments are None when they cannot be read, the name too when
    there is none."""
    as_json, name, parameters, _ = block.groups()
    if as_json is not None:
        try:
            data = json.loads(as_json)
        except json.JSONDecodeError:
            return None, None
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            return None, None
        return data["name"], data["arguments"] if isinstance(data.get("arguments"), dict) else None
    if name is None:
        return None, None
    name, found, rest = name.strip(), {}, parameters
    for parameter in _PARAMETER.finditer(parameters):
        found[parameter[1].strip()] = parameter[2]
        rest = rest.replace(parameter[0], "", 1)
    return name, None if rest.strip() else _typed(name, found, schemas)


def _calls_in(text: str, names: set[str], schemas: dict[str, type[BaseModel]], *, whole: bool) -> tuple[list[dict], list[dict]]:
    """Calls written as markup at the very end of the text, as (calls, invalid calls): all of them are calls when every
    block names a declared tool and has readable arguments, otherwise all of them are invalid calls that say why.
    `whole`: there must be nothing else in the text. Markup that is quoted, or followed by more text, is never a call."""
    text = (text or "").strip()
    blocks, end = _trailing(text)
    if not blocks or (whole and text[:end].strip()):
        return [], []
    read = [_read(block, schemas) for block in blocks]
    problems = [UNREADABLE if args is None else
                None if name in names else
                NO_SUCH_TOOL.format(name=name[:64], tools=", ".join(sorted(names))) if names else NO_TOOLS
                for name, args in read]
    ids = ["call_" + uuid.uuid4().hex[:24] for _ in read]
    if not any(problems):
        return [tool_call(name=name, args=args, id=i) for (name, args), i in zip(read, ids)], []
    return [], [invalid_tool_call(name=name if name and _NAME.fullmatch(name) else "unknown", args="{}", id=i,
                                  error=problem or NOT_ALONE) for (name, _), problem, i in zip(read, problems, ids)]


def _is_broken(msg: Any) -> bool:
    return isinstance(msg, AIMessage) and bool(msg.invalid_tool_calls) and not msg.tool_calls


class ToolCallRepair(AgentMiddleware):
    def __init__(self, max_retries: int = 2) -> None:
        super().__init__()
        self.max_retries = max_retries

    async def awrap_model_call(self, request, handler):
        response = await handler(request)
        messages = response.result if isinstance(response, ModelResponse) else [response]
        names, schemas = _declared(request.tools), _schemas(request.tools)
        for i, msg in enumerate(messages):
            if not isinstance(msg, AIMessage):
                continue
            if msg.tool_calls or msg.invalid_tool_calls:
                messages[i] = _checked(msg, schemas)
                continue
            content = msg.content if isinstance(msg.content, str) else ""
            calls, invalid = _calls_in(content, names, schemas, whole=True)
            source = "content"
            if invalid:                    # raw markup is never the answer, and nothing of it runs
                messages[i] = msg.model_copy(update={"content": "", "invalid_tool_calls": invalid})
                continue
            if not calls and not content.strip():
                # thinking may quote what the model read: only calls that can run as they are, never a note about them
                calls, _ = _calls_in(msg.additional_kwargs.get("reasoning_content") or "", names, schemas, whole=False)
                source = "reasoning"
            if calls:
                messages[i] = _checked(msg.model_copy(update={
                    "tool_calls": calls, "content": "" if source == "content" else msg.content,
                    "additional_kwargs": {**msg.additional_kwargs, "repaired_from": source}}), schemas)
        return response

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        messages = state["messages"]
        last = messages[-1]
        if isinstance(last, AIMessage) and last.additional_kwargs.get("vigil_cut_off"):
            broken = last.additional_kwargs.get("vigil_broken_off")
            runtime.stream_writer({"type": "notice", "text": BROKEN_OFF.format(reason=broken) if broken else CUT_OFF})
            return None
        if not _is_broken(last):
            return None
        results = [ToolMessage(tool_call_id=c["id"], name=c.get("name") or "unknown", status="error",
                               content=f"This tool call was not executed: {c.get('error') or 'invalid arguments'}. "
                                       "Send the call again with complete JSON arguments that fit the tool's parameters.")
                   for c in last.invalid_tool_calls]
        broken_in_a_row = 0
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                continue
            if not _is_broken(msg):
                break
            broken_in_a_row += 1
        if broken_in_a_row > self.max_retries:
            return {"messages": [*results, AIMessage(content=NOTICE.format(n=broken_in_a_row), additional_kwargs={"vigil_notice": True})]}
        return {"messages": results, "jump_to": "model"}


def _is_empty(msg: Any) -> bool:
    return _is_final(msg) and not _text(msg).strip()


class EmptyReply(AgentMiddleware):
    """Asks the model again when its reply has no answer and no tool call. It is the last in the middleware list, so
    it looks first: the checks of an answer do not spend their one note on a reply that is not an answer. A reply
    that was cut off or broken off is not empty in this sense: it is reported as it is (ToolCallRepair)."""

    def __init__(self, limit: int, max_retries: int = 2) -> None:
        super().__init__()
        self.limit = limit
        self.max_retries = max_retries

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        if len(run) < 2 or not _is_empty(run[-1]) or steps_left(state, self.limit) < 1:
            return None
        in_a_row = 0
        for msg in reversed(run):
            if isinstance(msg, HumanMessage) and msg.additional_kwargs.get(NOTE) == EMPTY_REPLY:
                continue
            if not _is_empty(msg):
                break
            in_a_row += 1
        if in_a_row > self.max_retries:
            return None                              # the run ends; the engineer is told there was no answer
        runtime.stream_writer({"type": "check", "kind": EMPTY_REPLY})
        return {"messages": [HumanMessage(EMPTY, additional_kwargs={NOTE: EMPTY_REPLY})], "jump_to": "model"}

