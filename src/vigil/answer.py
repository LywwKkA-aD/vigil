"""The answer of a run: the model's final reply as it stands in the conversation when the run ends, not the text that
streamed past. A check may replace that reply in place (same message id) or send it back for a new one; either way the
run has one answer, never two joined together."""
from typing import Any

from langchain_core.messages import AIMessage


def final_answer(messages: list[Any], replies: set[str]) -> AIMessage | None:
    """The reply that answers the run, if the run ended with one. `replies`: ids of the messages the model itself wrote
    in this run; a stop message that a middleware added (e.g. the framework's call limit) is no answer."""
    last = messages[-1] if messages else None
    if (isinstance(last, AIMessage) and last.id in replies and not last.tool_calls and not last.invalid_tool_calls
            and not last.additional_kwargs.get("vigil_notice")):
        return last
    return None
