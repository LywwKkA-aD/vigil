"""Checks that run before a final answer is accepted. Each is a separate middleware and can be switched off.

RanCodeCheck      mechanical, no model: code was written or changed but nothing was run afterwards -> ask to run it.
RequirementCheck  the explicit requirements of the request are listed at the start; a grader with a fresh context
                  (request + list + answer only) marks each one; unmet ones go back to the model, at most twice.

A check that sends an answer back stays silent when fewer than two model calls are left (see steps_left): the run
would end at its call limit with no answer at all.
"""
import json
import re
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from vigil.budget import STEPS

NOTE = "vigil_note"                                # marks our own notes in the history
SIDE = {"tags": ["nostream"]}                      # side requests are not part of the answer stream
_RUNNABLE = {"python", "py", "python3", "bash", "sh", "shell", "zsh", "sql", "jq", "awk", "sed", "go", "js",
             "javascript", "ts", "typescript", "ruby", "perl", "powershell", "ps1"}
_FENCE = re.compile(r"^```([A-Za-z0-9_+-]*)", re.M)
_NOT_CODE = (".md", ".markdown", ".txt", ".rst", ".adoc", ".csv", ".tsv", ".log")      # files there is nothing to run in

RUN_IT = ("Before this answer is accepted: code was written or changed and has not been run since. Run it now with "
          "the run tool on your own test cases, including edge cases, fix what fails, then give the final answer again.")


def _run_messages(messages: list) -> list:
    """The messages of the current run: everything after the last real user message."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and not m.additional_kwargs.get(NOTE):
            return messages[i:]
    return messages


def steps_left(state, limit: int) -> int:
    """Model calls the run may still make after the reply being checked. Sending an answer back needs at least two:
    one to act on the note, and the last step, which the step budget keeps for the answer. The step budget's count
    (budget.STEPS) includes the reply being checked."""
    return limit - state.get(STEPS, 1)


def _notes(run: list, kind: str) -> int:
    return sum(1 for m in run if isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == kind)


def _is_final(msg: Any) -> bool:
    return (isinstance(msg, AIMessage) and not msg.tool_calls and not msg.invalid_tool_calls
            and not msg.additional_kwargs.get("vigil_notice") and not msg.additional_kwargs.get("vigil_cut_off"))


def _text(msg: Any) -> str:
    return msg.content if isinstance(msg.content, str) else json.dumps(msg.content)


class RanCodeCheck(AgentMiddleware):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit                         # model calls per run

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        last = run[-1]
        if not _is_final(last) or _notes(run, "ran_code") or steps_left(state, self.limit) < 2:
            return None
        # an edit that failed or was rejected changed nothing; a report or a data export is not code
        undone = {m.tool_call_id for m in run if isinstance(m, ToolMessage) and m.status == "error"}
        calls = [c for m in run if isinstance(m, AIMessage) for c in m.tool_calls]
        edits = [i for i, c in enumerate(calls) if c["name"] in ("write_file", "edit_file") and c.get("id") not in undone
                 and not str((c.get("args") or {}).get("file_path", "")).lower().endswith(_NOT_CODE)]
        calls = [c["name"] for c in calls]
        runs = [i for i, name in enumerate(calls) if name in ("run", "run_host")]
        code_in_answer = any(lang.lower() in _RUNNABLE for lang in _FENCE.findall(_text(last)))
        stale_edit = bool(edits) and (not runs or runs[-1] < edits[-1])
        if not stale_edit and not (code_in_answer and not runs):
            return None
        runtime.stream_writer({"type": "check", "kind": "ran_code", "unmet": ["code was not run after it was written or changed"]})
        return {"messages": [HumanMessage(RUN_IT, additional_kwargs={NOTE: "ran_code"})], "jump_to": "model"}


EXTRACT = """List the explicit requirements and prohibitions stated in the user's request: things the answer must do,
must not do, formats it must follow, names it must use. Only what the request states; no general good practice.
Reply with a JSON array of short strings and nothing else. If there are none, reply []."""

GRADE = """You check an answer against a list of requirements. For each requirement decide whether the answer meets
it, judging only from the answer text. Reply with a JSON array and nothing else, one object per requirement:
{"item": <number>, "met": true or false, "evidence": "<a short quotation from the answer, or what is missing>"}"""


REQUEST_CHARS = 8000           # of the request, for the side requests: a large paste is not sent whole


def _request(msg: Any) -> str:
    """The request as the side requests see it: its start and end, where the asks are, without a long paste between."""
    text = _text(msg)
    if len(text) <= REQUEST_CHARS:
        return text
    head, tail = REQUEST_CHARS * 3 // 4, REQUEST_CHARS // 4
    return f"{text[:head]}\n[… {len(text) - head - tail} characters left out here …]\n{text[-tail:]}"


def _json_array(text: str) -> list | None:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


class RequirementState(AgentState):
    requirements: NotRequired[list[str]]


class RequirementCheck(AgentMiddleware):
    state_schema = RequirementState
    max_rounds = 2

    def __init__(self, model, limit: int) -> None:
        super().__init__()
        self.model, self.limit = model, limit

    async def _ask(self, instructions: str, text: str, runtime) -> Any:
        """A side request; None when it failed. The check is then skipped: it must never cost the engineer the answer."""
        try:
            return await self.model.ainvoke([SystemMessage(instructions), HumanMessage(text)], SIDE)
        except Exception:       # noqa: BLE001 - e.g. a server error; the run itself goes on
            runtime.stream_writer({"type": "check", "kind": "requirements", "total": 0, "unmet": None, "failed": True})
            return None

    async def abefore_agent(self, state, runtime):
        request = _request(_run_messages(state["messages"])[0])
        reply = await self._ask(EXTRACT, request, runtime)
        if reply is None:
            return {"requirements": []}
        items = [str(x).strip() for x in (_json_array(_text(reply)) or []) if str(x).strip()][:12]
        runtime.stream_writer({"type": "requirements", "items": items})
        return {"requirements": items}

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        items = state.get("requirements") or []
        run = _run_messages(state["messages"])
        last = run[-1]
        if (not items or not _is_final(last) or _notes(run, "requirements") >= self.max_rounds
                or steps_left(state, self.limit) < 2):
            return None
        from vigil.deliverables import _rejected               # (it imports this module)
        if _rejected(run):     # the engineer turned a call down in this run: an unmet requirement may be their decision,
            return None        # and the run tool, which asks no one, must not be pointed at it
        listing = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
        prompt = f"REQUEST:\n{_request(run[0])}\n\nREQUIREMENTS:\n{listing}\n\nANSWER:\n{_text(last)}"
        reply = await self._ask(GRADE, prompt, runtime)
        if reply is None:
            return None
        verdicts = _json_array(_text(reply))
        unmet = None
        if verdicts is not None and all(isinstance(v, dict) for v in verdicts):
            unmet = [(v.get("item"), v.get("evidence") or "") for v in verdicts
                     if v.get("met") is False and isinstance(v.get("item"), int) and 1 <= v["item"] <= len(items)]
        runtime.stream_writer({"type": "check", "kind": "requirements", "total": len(items),
                               "unmet": None if unmet is None else [items[i - 1] for i, _ in unmet]})
        if not unmet:
            return None
        lines = "\n".join(f"- {items[i - 1]} (checker: {evidence})" for i, evidence in unmet)
        note = f"Before this answer is accepted: it does not meet these requirements of the request.\n{lines}\nFix them and give the final answer again."
        return {"messages": [HumanMessage(note, additional_kwargs={NOTE: "requirements"})], "jump_to": "model"}
