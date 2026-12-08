"""The step budget of a run. The framework stops a run after `run_limit` model calls, and a run stopped that way has
no answer. Long tasks need many calls, so the notes stay neutral and rare: every 25 calls a checkpoint asks what the
request still needs (no hurry: a "finish up" note once made the model rewrite a working solution). From half of
the budget on the checkpoint asks for a first version of whatever the request wants and does not exist yet: on a task
with several deliverables the model twice investigated for 145 calls and had nothing written when the end came, and
asked at two thirds it had 25 calls left for three deliverables. 5 calls before the
end the model is told to settle on a tested version, and the last step is spent on the answer: the model is asked to
answer from what it has, and if it still asks for a tool, it is asked once more without tools.
From half of the budget on, every call that has no other note names the requested files that are not in the workspace
yet: a note is seen for one call only, and on a fleet audit the model read the checkpoints at calls 75 and 100,
answered "none exist yet", went on investigating until call 125 and ran out of calls with one deliverable unwritten.
The notes go into the request only, not into the stored conversation.
The calls are counted in the stored state (STEPS), from the engineer's request on: an approval or a /retry that
continues the run goes on with the same budget. The framework's own count starts again at every resume."""
from typing import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

EVERY = 25                 # model calls between two checkpoints
NEAR_LEFT = 5              # calls left (this one included) when the end is announced
CHECKPOINT = ("[Step budget] {used} of {limit} model calls used. Say in one line what the request still needs; "
              "continue with it, or give the final answer if nothing is left.")
LATE_FROM = 1 / 2          # share of the budget from which a checkpoint asks for what is still missing
LATE = ("[Step budget] {used} of {limit} model calls used, {left} are left. Name what the request asks you to deliver "
        "and which of it exists already. Write a first complete version of everything that does not exist yet with your "
        "next tool calls, from what you have established so far. Put your best current reading where a fact is still "
        "open, and correct it after you have checked. Do not rewrite what already passes.")
NEAR = (f"[Step budget] {NEAR_LEFT} model calls are left in this run, this one included. Write the final version of what the "
        "request asks for, run your tests once, then give the final answer. Do not start rewriting anything that "
        "already passes.")
LAST = ("[Step budget] This is the last step of this run: you cannot use tools any more. Give the final answer now from "
        "what you have established. Keep exactly the output format the request asked for: if it asked for only JSON, "
        "only code or one word, output only that and nothing else. Only when the request set no format, add one line "
        "on what you could not verify.")

MISSING = "Not in the workspace yet: {files}."
REMIND = ("[Step budget] {left} model calls are left, and {files} {are} not in the workspace yet. Write a first version now, "
          "from what you have established, and correct it as you check further.")
MISSING_LAST = ("{files} {does} not exist in the workspace and can no longer be written: say so in the answer, and give "
                "there what the file was to hold if you have it.")

NOTHING = "The run reached its step limit and the model gave no answer. Ask it to continue, or to answer from what it has."
LIMIT = "vigil_step_limit"         # on the NOTHING reply: /retry continues such a run instead of starting it again
CONTINUE = ("[Step budget] The engineer asks to continue: go on with the request from where the run stopped at its step "
            "limit. Do not repeat steps that already succeeded.")


def _wants_tools(response) -> bool:
    messages = response.result if isinstance(response, ModelResponse) else [response]
    return any(isinstance(m, AIMessage) and (m.tool_calls or m.invalid_tool_calls) for m in messages)


def _without_calls(response):
    """Whatever came back on the very last call, no tool runs after it."""
    messages = response.result if isinstance(response, ModelResponse) else [response]
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and (m.tool_calls or m.invalid_tool_calls):
            answered = isinstance(m.content, str) and bool(m.content.strip())
            extra = m.additional_kwargs if answered else {**m.additional_kwargs, "vigil_notice": True, LIMIT: True}
            messages[i] = m.model_copy(update={"tool_calls": [], "invalid_tool_calls": [], "additional_kwargs": extra,
                                               "content": m.content if answered else NOTHING})
    return response


class BudgetState(AgentState):
    vigil_steps: NotRequired[int]


STEPS = "vigil_steps"      # model calls of the current run so far, the one about to be made included


class StepBudget(AgentMiddleware):
    state_schema = BudgetState

    def __init__(self, limit: int, missing=None) -> None:
        super().__init__()
        self.limit = limit
        self.missing = missing             # state -> the requested files that do not exist right now (or None: not told)

    @staticmethod
    def _listed(absent: list[str]) -> str:
        return absent[0] if len(absent) == 1 else ", ".join(absent[:-1]) + " and " + absent[-1]

    def _absent(self, request) -> list[str]:
        try:
            return [f"`{path}`" for path in (self.missing(request.state) if self.missing else [])]
        except Exception:                  # noqa: BLE001 - a note that cannot name the files goes without them
            return []

    async def abefore_agent(self, state, runtime):
        return {STEPS: 0}                          # a new request; a resume does not pass here

    async def abefore_model(self, state, runtime):
        return {STEPS: state.get(STEPS, 0) + 1}    # also before a call that a check asked for

    async def awrap_model_call(self, request, handler):
        used = request.state.get(STEPS, 1) - 1     # calls before this one
        if used >= self.limit - 1:
            absent, last = self._absent(request), LAST
            if absent:
                last += "\n" + MISSING_LAST.format(files=self._listed(absent), does="does" if len(absent) == 1 else "do")
            final = request.override(messages=[*request.messages, HumanMessage(last)])
            response = await handler(final)
            if not _wants_tools(response):
                return response
            return _without_calls(await handler(final.override(tools=[])))
        note, late = None, False
        if used == self.limit - NEAR_LEFT:
            note = NEAR
        elif used and used % EVERY == 0 and used < self.limit - NEAR_LEFT:
            late = used >= self.limit * LATE_FROM
            note = (LATE if late else CHECKPOINT).format(used=used, limit=self.limit, left=self.limit - used)
        if note and (note is NEAR or late) and (absent := self._absent(request)):
            note += "\n" + MISSING.format(files=", ".join(absent))
        elif not note and used >= self.limit * LATE_FROM and (absent := self._absent(request)):
            note = REMIND.format(left=self.limit - used, files=self._listed(absent), are="is" if len(absent) == 1 else "are")
        if note:
            request = request.override(messages=[*request.messages, HumanMessage(note)])
        return await handler(request)
