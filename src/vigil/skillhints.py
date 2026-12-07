"""Hint mode (setting skill_hints): when a request's words match a skill's name and description strongly, vigil adds
one line after the request naming at most two skills. Names only, never bodies: the model still decides whether to
load one. Plain word overlap, no model and no embedder; it is off by default until it has been measured."""
import re

from langchain_core.messages import HumanMessage

from vigil.checks import NOTE

KIND = "skill_hint"              # the NOTE value of the line
MOST = 2                         # skills named in one line
STRONG = 3                       # distinct shared words that make a match strong; the skill's own name counts as many
LINE = "Skills that may fit this request: {names}. Load one with the skill tool if it fits."

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""about after against also been before both could does each every from have here into just like make
more most need only other over please should some such than that their them then there these they this those using
very want were what when where which while will with would your""".split())


def _words(text: str) -> set[str]:
    """Distinct content words of at least four letters; a plural s is dropped so that 'rules' meets 'rule'."""
    found = set()
    for word in _WORD.findall(text.lower()):
        if len(word) >= 4 and word not in _STOP:
            found.add(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return found


def hints(text: str, skills, exclude=frozenset()) -> list[str]:
    """Names of at most MOST catalogue skills that match `text` strongly, best first, ties in catalogue order."""
    asked, lowered = _words(text), text.lower()
    scored = []
    for order, skill in enumerate(skills):
        if skill.name in exclude:
            continue
        score = len(asked & _words(skill.name.replace("-", " ") + " " + skill.description))
        if re.search(rf"(?<![\w-]){re.escape(skill.name)}(?![\w-])", lowered):
            score += STRONG
        if score >= STRONG:
            scored.append((-score, order, skill.name))
    return [name for *_, name in sorted(scored)[:MOST]]


def hint_note(names: list[str]) -> HumanMessage:
    return HumanMessage(LINE.format(names=", ".join(names)), additional_kwargs={NOTE: KIND})
