"""Slash commands of the terminal."""
import re

_COMMAND = re.compile(r"/([A-Za-z]+)(?:[ \t]+(.*))?")   # one line: a paste that starts with /undo is a message

HELP = """\
/effort off|high|xhigh   how hard the model thinks (now and for the rest of the session)
/thinking on|off         show or hide the model's thinking text
/undo [chat]             take back the last request and its answer; files its file tools changed are put back after you say yes (chat: never)
/diff [file]             what the file tools changed in the last request: each file against what it was before
/retry                   continue a stopped answer, or ask the last request again
/context                 how full the context is
/compact [drop]          replace the older part of the conversation by a summary (happens by itself when the context fills up); drop: without a summary, when none can be written
/model start|stop|status  the model servers (your models_command, here or on the remote machine)
/theme [name]            colours: ember, ember-light or terminal
/trust [off]             read this workspace's AGENTS.md and .vigil/skills/ and trust them from the next session; off withdraws it
/skills                  the skills of this session, and the ones it could not load
/skill <name>            attach a skill's text to your next request
/untrust                 the same as /trust off
/new                     start a new session
/resume [id]             list the sessions of this workspace, or continue one
/help                    this list
/quit                    leave (Ctrl-D works too)

Enter sends. Shift+Enter starts a new line where the terminal reports it (Alacritty, kitty, foot, WezTerm; tmux
with extended-keys on); Alt-Enter and Ctrl-J do in every terminal. Esc or Ctrl-C stops a running answer, /compact
or /model; at an approval question it stops the run, and /retry asks again."""

NOT_YET: dict[str, str] = {}


def parse(line: str) -> tuple[str, str] | None:
    """`/name rest` on one line -> (name in lower case, rest). Anything else, also a path like /etc/passwd or a text
    of several lines, is a normal message: None."""
    found = _COMMAND.fullmatch(line.strip())
    return (found[1].lower(), (found[2] or "").strip()) if found else None
