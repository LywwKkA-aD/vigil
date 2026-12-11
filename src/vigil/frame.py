"""What is decided once, when a session starts, and then stays the same for its whole life: which tools exist, which
rules text the system prompt has, and its extra sections. The model server caches the prompt prefix, so nothing here may
change between two requests of a session; whatever changes later goes into messages instead."""
from dataclasses import dataclass, replace

from vigil.config import Config
from vigil.envsheet import environment_section
from vigil.index.lookup import index_path
from vigil.index.store import has_documents
from vigil.persona import VOICE
from vigil.rules import ALLOW, Rules


@dataclass(frozen=True)
class Frame:
    lookup: bool = True                  # the document index has something to search
    run_host: bool = True                # somebody can approve a command outside the sandbox
    sections: tuple[str, ...] = ()       # blocks of text that follow the rules, in this order
    reattach: tuple = ()                 # providers of text attached again after a compaction (vigil.reattach)
    prompt: str = "v2"                   # the rules text: Config.prompt
    thinking: bool = True                # the model's earlier thinking is sent back to it (Config.send_thinking)
    skills: tuple = ()                   # the skills of the catalogue (vigil.skills.SkillFile), bodies frozen at the start
    web: bool = False                    # web_search and web_fetch exist: the session was started with web access
    rules: bool = False                  # rules of the engineer or the auto mode decide about host commands (vigil.rules)


def make_frame(cfg: Config, *, interactive: bool = True) -> Frame:
    """`interactive`: an engineer sits at a terminal and can approve commands. Without documents in the index the
    model is not offered lookup: every call would only answer that the index is empty."""
    rules = Rules.of(cfg)
    # without a terminal a host command can only run when a rule or the auto mode lets it: what would be asked is refused
    return Frame(lookup=has_documents(index_path(cfg)), run_host=interactive or rules.mentions("run_host", ALLOW), prompt=cfg.prompt,
                 thinking=cfg.send_thinking == "all", web=cfg.web and (bool(cfg.searxng_url) or "brave" in cfg.search_services()),
                 rules=rules.auto or rules.mentions("run_host"),
                 sections=(VOICE,) if cfg.persona == "full" else ())


async def probed_frame(cfg: Config, *, interactive: bool = True) -> Frame:
    """make_frame plus what has to be found out by running something in the sandbox: the environment sheet. A
    session calls it once when it opens (a resumed session too, so the sheet describes the sandbox of today). It
    never fails: without a probe result the section is left out."""
    frame = make_frame(cfg, interactive=interactive)
    sheet = await environment_section(cfg)
    return replace(frame, sections=(*frame.sections, sheet)) if sheet else frame
