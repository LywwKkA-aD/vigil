"""The step budget of a run. The framework stops a run after `run_limit` model calls, and a run stopped that way has
no answer. So the model is told when three quarters of the steps are used, and the last step is spent on the answer:
the model is asked to answer from what it has, and if it still asks for a tool, it is asked once more without tools.
The reminders go into the request only, not into the stored conversation."""
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

NUDGE = ("[Step budget] {used} of {limit} model calls of this run are used. Finish only what the answer depends on, "
         "and give the final answer within the next {left} calls.")
LAST = ("[Step budget] This is the last step of this run: you cannot use tools any more. Give the final answer now from "
        "what you have established. Keep exactly the output format the request asked for: if it asked for only JSON, "
        "only code or one word, output only that and nothing else. Only when the request set no format, add one line "
        "on what you could not verify.")

NOTHING = "The run reached its step limit and the model gave no answer. Ask it to continue, or to answer from what it has."


def _wants_tools(response) -> bool:
    messages = response.result if isinstance(response, ModelResponse) else [response]
    return any(isinstance(m, AIMessage) and (m.tool_calls or m.invalid_tool_calls) for m in messages)


def _without_calls(response):
    """Whatever came back on the very last call, no tool runs after it."""
    messages = response.result if isinstance(response, ModelResponse) else [response]
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and (m.tool_calls or m.invalid_tool_calls):
            answered = isinstance(m.content, str) and bool(m.content.strip())
            extra = m.additional_kwargs if answered else {**m.additional_kwargs, "vigil_notice": True}
            messages[i] = m.model_copy(update={"tool_calls": [], "invalid_tool_calls": [], "additional_kwargs": extra,
                                               "content": m.content if answered else NOTHING})
    return response


class StepBudget(AgentMiddleware):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    async def awrap_model_call(self, request, handler):
        used = request.state.get("run_model_call_count", 0)
        if used >= self.limit - 1:
            final = request.override(messages=[*request.messages, HumanMessage(LAST)])
            response = await handler(final)
            if not _wants_tools(response):
                return response
            return _without_calls(await handler(final.override(tools=[])))
        if self.limit >= 8 and used == int(self.limit * 0.75):
            note = NUDGE.format(used=used, limit=self.limit, left=self.limit - used)
            return await handler(request.override(messages=[*request.messages, HumanMessage(note)]))
        return await handler(request)
