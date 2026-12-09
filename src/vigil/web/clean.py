"""Web text before anybody reads it. Characters nobody sees can carry instructions for the model (Unicode Tags,
zero-width and direction marks), and escape sequences can rewrite the engineer's terminal; both are removed. What is
left goes to the model between two fence lines that carry the session's random nonce, so that page text cannot end the
block and go on in another voice."""
import re
import unicodedata

_ESCAPES = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"        # OSC (window title, hyperlink) up to its end mark
                      r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"         # CSI (colours, cursor moves)
                      r"|\x1b[@-Z\\-_]")                           # the other two-character escapes
_LINE_ENDS = re.compile("\r\n|[\r  ]")
_FENCE = re.compile(r"<(?=/?web)", re.IGNORECASE)
_DROPPED = ("Cc", "Cf", "Co", "Cs", "Cn")  # controls, invisible format characters, private use, lone surrogates, unassigned
# characters of other kinds that show nothing either, and so can carry hidden text: variation selectors and blank fillers
_BLANK = frozenset([*range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0), *range(0x180B, 0x1810), 0x034F, 0x3164, 0x2800, 0x115F, 0x1160,
                    0xFFA0, 0x17B4, 0x17B5])


class _Kept(dict):
    """For str.translate: decided once per character, when it is first met."""

    def __missing__(self, code: int):
        keep = code in (9, 10) or code not in _BLANK and unicodedata.category(chr(code)) not in _DROPPED
        self[code] = code if keep else None
        return self[code]


_KEPT = _Kept()


def sanitise(text: str) -> str:
    """`text` without escape sequences, control characters and invisible characters; line breaks and tabs stay."""
    return _LINE_ENDS.sub("\n", _ESCAPES.sub("", text)).translate(_KEPT)


def fence(head: str, body: str, nonce: str) -> str:
    """`body` as one block of untrusted web text. A fence line written inside it is defused."""
    def safe(text: str) -> str:
        return _FENCE.sub("‹", text)
    return f"<web nonce={nonce} untrusted> {safe(head)}\n{safe(body)}\n</web nonce={nonce}>"
