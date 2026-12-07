"""Slash commands of the terminal."""
import re

_COMMAND = re.compile(r"/([a-z]+)(?:\s+(.*))?")

HELP = """\
/effort off|high|xhigh   how hard the model thinks (now and for the rest of the session)
/thinking on|off         show or hide the model's thinking text
/undo                    remove the last request and its answer from the conversation (files are not restored)
/retry                   continue a stopped answer, or ask the last request again
/context                 how full the context is
/theme [name]            colours: ember, ember-light or terminal
/new                     start a new session
/resume [id]             list the sessions of this workspace, or continue one
/help                    this list
/quit                    leave (Ctrl-D works too)

Enter sends, Alt-Enter starts a new line. Esc or Ctrl-C stops a running answer."""

NOT_YET = {"model": "/model is not available yet: start and stop the model server on the PC by hand for now.",
           "compact": "/compact is not available yet."}


def parse(line: str) -> tuple[str, str] | None:
    """`/name rest` -> (name, rest). Anything else, also a path like /etc/passwd, is a normal message: None."""
    found = _COMMAND.fullmatch(line.strip())
    return (found[1], (found[2] or "").strip()) if found else None
