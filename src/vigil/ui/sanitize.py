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
# C0 controls except tab and newline, DEL, C1 controls, the line and paragraph separators, every format character
# (Unicode category Cf: direction marks and overrides, zero width characters, the BOM, soft hyphen, the tag characters
# that can spell out hidden sentences), and the other characters that draw nothing: variation selectors, the
# combining grapheme joiner, Hangul and Khmer fillers. tests/test_stability_render.py checks the Cf list against
# Python's Unicode database.
_CONTROLS = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f\x80-\x9f\u2028\u2029"
    "\xad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064"
    "\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3"
    "\U0001d173-\U0001d17a\U000e0001\U000e0020-\U000e007f"
    "\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]")
# A lone surrogate (a file name that is not UTF-8, a \\udXXX escape in JSON) cannot be written to a UTF-8 terminal at all.
_SURROGATES = re.compile("[\ud800-\udfff]")
_BLANKS = re.compile(r"[ \t]{40,}")
_HIDDEN = re.compile(f"{_SEQUENCES.pattern}|{_CONTROLS.pattern}|{_SURROGATES.pattern}")


def sanitize(text: str) -> str:
    return _SURROGATES.sub("\ufffd", _CONTROLS.sub("", _SEQUENCES.sub("", text.replace("\r\n", "\n"))))


def reveal(text: str) -> str:
    """The text with everything sanitize would take out written as an escape (\\x1b[2K, \\u200b), for text the engineer
    approves: a character removed without a word would make the text shown differ from the text used. Windows line
    ends count as plain line ends."""
    return _HIDDEN.sub(lambda m: m[0].encode("unicode_escape").decode("ascii"), text.replace("\r\n", "\n"))


def shorten_blanks(text: str) -> str:
    """A long run of blanks written as its length, for text the engineer approves or trusts: padding would push the
    rest of a line out of sight."""
    return _BLANKS.sub(lambda run: f" <{len(run[0])} blanks> ", text)
