"""Where a streaming Markdown answer can be cut for printing. Everything before the cut looks the same whatever the
model writes next, so it goes to the terminal for good, and the rest stays in the live area. The cut is made between
Markdown blocks (or between the items of a list), never between screen lines: a table takes new column widths when a
longer row arrives, a terminal can be resized while the answer streams, and a link can be defined at the very end."""
import re
from typing import NamedTuple

from markdown_it import MarkdownIt
from markdown_it.token import Token

# HTML is read as plain text: a model writes <pod-name>, List<String> or <details> and means those characters, and
# Rich leaves out every HTML piece it has no element for.
PARSER = MarkdownIt("commonmark", {"html": False}).enable("strikethrough").enable("table")
_FULL_REFERENCE = re.compile(r"\]\[([^\]]+)\]")              # [text][label]
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
PREVIEW_LINES = 200        # source lines of the unprinted part drawn in the live area at most


class Cut(NamedTuple):
    chars: int             # characters before the cut
    in_list: bool          # the cut is between two items of a list, which goes on after it
    number: int | None     # then, for a numbered list, the number of the next item
    gap: bool              # a blank line goes between the part before the cut and the next block
    refs: dict             # link reference definitions found so far


def parse(text: str, refs: dict, number: int | None = None) -> tuple[list[Token], dict]:
    """The tokens of text, with the link definitions found earlier, and with the numbering of a list that was cut
    before it carried on. Also the link definitions known after it."""
    env = {"references": dict(refs)}
    tokens = PARSER.parse(text, env)
    if number is not None and tokens and tokens[0].type == "ordered_list_open":
        tokens[0].attrs["start"] = number
    return tokens, env["references"]


def _label(text: str) -> str:
    return " ".join(text.split()).lower().upper()          # as markdown-it normalises a reference label


def _unresolved(token: Token, refs: dict) -> bool:
    """An inline piece that uses a [text][label] reference whose label is not defined (yet)."""
    text = "".join(child.content for child in token.children or [] if child.type == "text")
    return any(_label(label) not in refs for label in _FULL_REFERENCE.findall(text))


def cut(text: str, refs: dict, number: int | None = None) -> Cut:
    """The settled start of text: every block before the last one, or every item before the last one when the last
    block is a list. A block that uses a link defined later is held back, so that the link shows its address."""
    head = text[:text.rfind("\n") + 1]                     # a line that is still being written can change any block
    tokens, known = parse(head, refs, number)
    tops = [i for i, t in enumerate(tokens) if t.level == 0 and t.map is not None]
    if not tops:
        return Cut(0, False, None, True, known)
    starts = [tokens[i].map[0] for i in tops]
    line, in_list, after, last = starts[-1], False, None, tokens[tops[-1]]
    items = [t for t in tokens[tops[-1]:] if t.type == "list_item_open" and t.level == 1]
    if last.type in ("bullet_list_open", "ordered_list_open") and len(items) >= 2:
        line, in_list = items[-1].map[0], True
        if last.type == "ordered_list_open":
            after = int(last.attrs.get("start", 1)) + len(items) - 1
    lines = head.count("\n")
    for token in tokens:                                   # held back for PREVIEW_LINES at most: [a][b] may be no link
        if token.type == "inline" and token.map is not None and token.map[0] < line and \
                lines - token.map[0] <= PREVIEW_LINES and _unresolved(token, known):
            line, in_list, after = max(start for start in starts if start <= token.map[0]), False, None
            break
    before = [tokens[i] for i, start in zip(tops, starts) if start < line]
    gap = in_list is False and not (before and before[-1].type == "hr")
    return Cut(sum(len(row) + 1 for row in head.split("\n")[:line]), in_list, after, gap, known)


def preview(text: str) -> str:
    """The end of text, short enough to draw again at every refresh; inside a long code block, with its opening line."""
    lines = text.split("\n")
    if len(lines) <= PREVIEW_LINES:
        return text
    fences = [row for row in lines[:-PREVIEW_LINES] if _FENCE.match(row)]
    opening = [fences[-1]] if len(fences) % 2 else []
    return "\n".join(opening + lines[-PREVIEW_LINES:])
