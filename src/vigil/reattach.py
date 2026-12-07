"""Text that must survive a compaction word for word. A summary would shorten a procedure the model is following (a
loaded skill, for example) into a few words. A provider registered in the session's frame names such text, and vigil
attaches it again in one message right after the summary, within a fixed total size.

A provider is called with (replaced, kept): the messages the summary replaces and the ones that stay. It returns
(name, text) pairs and should leave out text that is still in the kept part."""
from typing import Callable

from langchain_core.messages import AnyMessage, HumanMessage

from vigil.checks import NOTE

Provider = Callable[[list[AnyMessage], list[AnyMessage]], list[tuple[str, str]]]
KIND = "reattached"                     # the NOTE value of the message
NAMES = "vigil_reattached"              # additional_kwargs: the names attached, for providers and the record
CAP = 8000                              # characters of attached text in total


def is_reattached(m: AnyMessage) -> bool:
    return isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == KIND


def reattachment(providers, replaced: list[AnyMessage], kept: list[AnyMessage]) -> HumanMessage | None:
    """The message to put after the summary, or None when no provider has text."""
    present = {name for m in kept if is_reattached(m) for name in m.additional_kwargs.get(NAMES) or []}
    items = []
    for provide in providers:
        try:
            items += [(str(name), str(text)) for name, text in provide(replaced, kept)
                      if str(text).strip() and str(name) not in present]
        except Exception:               # noqa: BLE001 - a broken provider must not stop the compaction itself
            continue
    if not items:
        return None
    room, blocks, names, left = CAP, [], [], []
    for name, text in items:
        if len(text) <= room:
            room -= len(text)
            blocks.append(f"--- {name} ---\n{text.strip()}")
            names.append(name)
        else:
            left.append(name)
    parts = ["[vigil attaches this again after the summary: it was in use before the compaction.]", *blocks] if blocks else []
    if left:
        parts.append(f"In use before the compaction but not attached again because of its length: {', '.join(left)}. "
                     f"Load it again if the next step needs it.")
    return HumanMessage("\n\n".join(parts), additional_kwargs={NOTE: KIND, NAMES: names})
