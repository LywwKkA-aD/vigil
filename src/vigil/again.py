"""Tells the terminal when the model is asked again within one step: ModelRetryMiddleware asks again after a reply
broke off, and StepBudget asks once more without tools on the last step. The dropped reply has already streamed to
the screen; the event {"type": "asked_again"} lets the terminal end it there instead of joining the next reply to it.
It sits inside both in the middleware list, so it sees every call they make. A first call of a step sends nothing."""
from langchain.agents.middleware import AgentMiddleware
from langgraph.config import get_config, get_stream_writer


class AskedAgain(AgentMiddleware):
    def __init__(self) -> None:
        super().__init__()
        self._step = None             # the graph task of the last model call: one per step

    async def awrap_model_call(self, request, handler):
        try:
            step = get_config().get("metadata", {}).get("langgraph_checkpoint_ns")
        except RuntimeError:          # not inside a graph run
            step = None
        if step is not None and step == self._step:
            get_stream_writer()({"type": "asked_again"})
        self._step = step
        return await handler(request)
