"""What is decided once, when a session starts, and then stays the same for its whole life: which tools exist and
the extra sections of the system prompt. The model server caches the prompt prefix, so nothing here may change
between two requests of a session; whatever changes later goes into messages instead."""
from dataclasses import dataclass

from vigil.config import Config


@dataclass(frozen=True)
class Frame:
    lookup: bool = True                  # the document index has something to search
    run_host: bool = True                # somebody can approve a command outside the sandbox
    sections: tuple[str, ...] = ()       # blocks of text that follow the rules, in this order
    reattach: tuple = ()                 # providers of text attached again after a compaction (vigil.reattach)


def make_frame(cfg: Config, *, interactive: bool = True) -> Frame:
    """`interactive`: an engineer sits at a terminal and can approve commands."""
    return Frame(run_host=interactive)
