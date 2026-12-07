"""Everything that comes from the model, from files or from command output passes through here before it is
printed: a log line or a web page must not be able to move the cursor, retitle the window, write to the
clipboard or hide text."""
import re

_SEQUENCES = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]?"                              # CSI, also one cut off at the end
    r"|\x1b\][^\x07\x1b\x9c\n]*(?:\x07|\x1b\\|\x9c)?"        # OSC (title, hyperlink, clipboard) up to BEL or ST
    r"|\x1b[P^_X][^\x1b\x9c\n]*(?:\x1b\\|\x9c)?"             # DCS, PM, APC, SOS strings
    r"|\x9b[0-?]*[ -/]*[@-~]?"                               # the same in their 8-bit forms
    r"|\x9d[^\x07\x1b\x9c\n]*(?:\x07|\x1b\\|\x9c)?"
    r"|[\x90\x98\x9e\x9f][^\x1b\x9c\n]*(?:\x1b\\|\x9c)?"
    r"|\x1b[ -/]*[0-~]?"                                     # any other escape, also a lone ESC
)
# C0 controls except tab and newline, DEL, C1 controls, the characters that reorder displayed text, and the ones
# that are invisible or break a line without being a newline (zero width, direction marks, separators, BOM).
_CONTROLS = re.compile("[\x00-\x08\x0b-\x1f\x7f\x80-\x9f\u202a-\u202e\u2066-\u2069\u200b-\u200f\u2028\u2029\u2060\ufeff\u061c]")
# A lone surrogate (a file name that is not UTF-8, a \\udXXX escape in JSON) cannot be written to a UTF-8 terminal at all.
_SURROGATES = re.compile("[\ud800-\udfff]")


def sanitize(text: str) -> str:
    return _SURROGATES.sub("\ufffd", _CONTROLS.sub("", _SEQUENCES.sub("", text.replace("\r\n", "\n"))))
