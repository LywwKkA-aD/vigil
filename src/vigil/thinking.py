"""What of the model's thinking goes back to the server with later requests. The served chat template shows every
earlier assistant turn with its thinking (preserve_thinking defaults to true); sent without it, each step re-derives
what the steps before had already worked out. What is sent is a pure function of the stored message, so a message's
thinking goes out byte-identically on every later request and the server's prompt cache stays valid."""
from typing import Any

from langchain_core.messages import AIMessage

from vigil.repair import without_trailing_calls

KEY = "reasoning_content"


def sent_thinking(msg: Any) -> str | None:
    """The thinking of a stored reply as it is sent back; None: nothing to send. Tool calls the repair took out of the
    thinking are real calls of that reply now, so their markup is not shown to the model a second time."""
    if not isinstance(msg, AIMessage):
        return None
    text = msg.additional_kwargs.get(KEY)
    if not isinstance(text, str):
        return None
    if msg.additional_kwargs.get("repaired_from") == "reasoning":
        text = without_trailing_calls(text)
    return text or None
