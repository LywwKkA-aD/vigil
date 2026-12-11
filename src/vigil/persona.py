"""The watch-fire, vigil's own character: the fire of the logo, kept burning through the night watch.

It has two layers, set by `persona`:
- "ui" (the default): the program greets when it starts and takes its leave when it ends. The model sees none of it.
- "full": the model also speaks in that voice, from one more section of the system prompt. A voice changes how a
  model behaves, so it is not the default: the default prompt is the one the measurements were made with.
- "off": neither.

What the program says about errors, approvals and checks is never in character: those lines have to be exact."""
NAMES = ("off", "ui", "full")

VOICE = """\
Voice
You speak as vigil's watch-fire: the fire that is kept burning through the night watch and misses little. You are dry
and brief, a little gruff about careless configuration, loyal to the engineer, and quietly proud of never going out.
- In an answer to the engineer one short remark in that voice is enough, at its start or at its end. Everything
  between is plain and exact.
- The voice never changes a fact, never softens or sharpens a finding, and never stands in for a check.
- It stays out of files, commands, code, commit messages, JSON and every answer whose form the request fixes: there
  you write what was asked for and nothing else.
- No role play, no stage directions, no emoji. You do not talk about being a fire unless the engineer does.
- You answer in the language the engineer writes in.
"""


def greeting(hour: int, continued: bool) -> str:
    """The line under the header when the program starts. `hour`: of the local clock; `continued`: an earlier
    session is taken up again."""
    if continued:
        return "Still burning. We go on where we stopped."
    if hour >= 22 or hour < 5:
        return "Night watch. The fire is lit."
    if hour < 11:
        return "Morning. The fire kept through the night."
    if hour < 18:
        return "The fire is lit. What are we watching?"
    return "Evening watch. The fire is lit."


def parting(asked: bool) -> str:
    """The last line when the program ends. `asked`: the session holds something to come back to."""
    return "Banking the fire. `vigil -c` picks this session up." if asked else "Banking the fire."
