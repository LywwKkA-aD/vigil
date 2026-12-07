"""What is decided once, when a session starts, and then stays the same for its whole life: which tools exist and
the extra sections of the system prompt. The model server caches the prompt prefix, so nothing here may change
between two requests of a session; whatever changes later goes into messages instead."""
from dataclasses import dataclass

from vigil.config import Config
from vigil.index.lookup import index_path
from vigil.index.store import has_documents


@dataclass(frozen=True)
class Frame:
    lookup: bool = True                  # the document index has something to search
    run_host: bool = True                # somebody can approve a command outside the sandbox
    sections: tuple[str, ...] = ()       # blocks of text that follow the rules, in this order


def make_frame(cfg: Config, *, interactive: bool = True) -> Frame:
    """`interactive`: an engineer sits at a terminal and can approve commands. Without documents in the index the
    model is not offered lookup: every call would only answer that the index is empty."""
    return Frame(lookup=has_documents(index_path(cfg)), run_host=interactive)
