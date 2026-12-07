"""The skill tool, and what the conversation holds of skills. A body reaches the model in one of three ways: as the
result of the skill tool, in a note the engineer pinned to a request (/skill, --skill), or attached again after a
compaction. All three are found from the messages themselves, so undo, retry, resume and compaction need no
bookkeeping of their own: a body that is no longer in the conversation is not loaded."""
from dataclasses import dataclass
from typing import Annotated

from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from vigil.checks import NOTE
from vigil.reattach import NAMES, is_reattached

TOOL = "skill"
PINNED = "skill"                  # the NOTE value of a note that carries pinned skills
SKILLS = "vigil_skills"           # additional_kwargs of that note: the names whose text it carries
PINS = "vigil_pinned"             # additional_kwargs of that note: every name the engineer pinned (for retry)
PREFIX = "skill "                 # names of re-attached skills: "skill <name>"

DESCRIPTION = ("Load a skill from the Skills list: a procedure for one kind of work. Returns its text; follow it where "
               "it fits the request.")
LOADED = "Skill {name} loaded. Follow it where it fits the request; the request wins where they differ."
AGAIN = "Skill {name} is already loaded in this conversation; follow its text above. There is no need to load it again."
UNKNOWN = 'There is no skill named "{name}". Skills: {names}.'
PIN = "The engineer attached {what} to the request above{where}. Follow {it} where it fits; the request wins where they differ."


def block(skill) -> str:
    return f'<skill name="{skill.name}">\n{skill.body}\n</skill>'


def loaded(messages: list[AnyMessage]) -> list[str]:
    """Names of the skills whose text is in these messages, in the order they arrived, each once."""
    names: dict[str, None] = {}
    for m in messages:
        if isinstance(m, ToolMessage) and m.name == TOOL and isinstance(m.artifact, dict) and m.artifact.get(TOOL):
            names.setdefault(str(m.artifact[TOOL]), None)
        elif isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == PINNED:
            for name in m.additional_kwargs.get(SKILLS) or []:
                names.setdefault(str(name), None)
        elif is_reattached(m):
            for name in m.additional_kwargs.get(NAMES) or []:
                if str(name).startswith(PREFIX):
                    names.setdefault(str(name)[len(PREFIX):], None)
    return list(names)


def pin_note(skills: list, messages: list[AnyMessage]) -> HumanMessage:
    """The note that follows a request the engineer pinned skills to. A body already in the conversation (`messages`)
    is not repeated."""
    names = [s.name for s in skills]
    present = set(loaded(messages))
    new = [s for s in skills if s.name not in present]
    what = f"the skill {names[0]}" if len(names) == 1 else f"the skills {', '.join(names)}"
    where = "; its text is already in this conversation" if not new else ""
    if new and len(new) < len(names):
        where = f"; the text of {', '.join(n for n in names if n in present)} is already in this conversation"
    text = PIN.format(what=what, where=where, it="it" if len(names) == 1 else "them")
    return HumanMessage("\n".join([text, *map(block, new)]),
                        additional_kwargs={NOTE: PINNED, SKILLS: [s.name for s in new], PINS: names})


def placeholder(m: AnyMessage) -> str | None:
    """What the summariser sees instead of a skill body (the saved full history keeps the body); None: not a body."""
    if isinstance(m, ToolMessage) and m.name == TOOL and isinstance(m.artifact, dict) and m.artifact.get(TOOL):
        return f"[skill {m.artifact[TOOL]} was loaded here; its text is left out]"
    if isinstance(m, HumanMessage) and m.additional_kwargs.get(NOTE) == PINNED:
        return f"[skill {', '.join(m.additional_kwargs.get(SKILLS) or [])} was attached here by the engineer; its text is left out]"
    return None


@dataclass(frozen=True)
class Reattach:
    """The frame's provider for compaction (see vigil.reattach): the bodies of skills loaded in the replaced part
    and not present in the kept part, from the session's frozen catalogue."""
    skills: tuple

    def __call__(self, replaced: list[AnyMessage], kept: list[AnyMessage]) -> list[tuple[str, str]]:
        by_name = {s.name: s for s in self.skills}
        present = set(loaded(kept))
        return [(PREFIX + name, by_name[name].body) for name in loaded(replaced) if name in by_name and name not in present]


def _asked_before(messages: list[AnyMessage], wanted: str, call_id: str | None) -> bool:
    """An earlier call in the same reply asks for this skill too: the calls of one reply run side by side, and none
    sees the others' results, so only the first one returns the body."""
    reply = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    calls = [c.get("id") for c in (reply.tool_calls if reply else [])
             if c.get("name") == TOOL and str((c.get("args") or {}).get("name", "")).strip().lower() == wanted]
    return call_id in calls and calls[0] != call_id


def make_skill_tool(skills: tuple) -> BaseTool:
    """`skills`: the session's catalogue, with the bodies read when it started."""
    by_name = {s.name: s for s in skills}

    @tool(TOOL, description=DESCRIPTION, response_format="content_and_artifact")
    def skill(name: Annotated[str, "the skill's name as listed under Skills"], runtime: ToolRuntime) -> tuple[str, dict | None]:
        wanted = name.strip().lower()
        found = by_name.get(wanted)
        if found is None:
            return UNKNOWN.format(name=name.strip()[:80], names=", ".join(by_name)), None
        messages = (runtime.state or {}).get("messages", [])
        if wanted in loaded(messages) or _asked_before(messages, wanted, runtime.tool_call_id):
            return AGAIN.format(name=wanted), None
        return f"{LOADED.format(name=wanted)}\n{block(found)}", {TOOL: wanted}

    return skill
