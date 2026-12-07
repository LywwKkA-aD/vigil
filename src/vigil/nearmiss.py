"""The lines of a file closest to the text an edit_file call did not find. After a failed edit a model tends to
re-read the whole file or to guess again; with the nearest lines and their numbers it can copy the exact text.
The similarity is difflib's on stripped lines, with its cheap upper bounds first, so a large file stays fast."""
from difflib import SequenceMatcher

from deepagents.backends.utils import format_content_with_line_numbers

MOST = 3                  # places shown for a one-line search text
WINDOW = 8                # lines shown for a search text of several lines
SIMILAR = 0.6             # the least similarity that is shown
SCANNED = 20_000          # lines of the file that are compared
LINE_CHARS = 200          # a shown line is cut here


def _score(wanted: str, line: str) -> float:
    matcher = SequenceMatcher(None, wanted, line, autojunk=False)
    if matcher.real_quick_ratio() < SIMILAR or matcher.quick_ratio() < SIMILAR:
        return 0.0
    return matcher.ratio()


def closest(text: str, old: str) -> str | None:
    """The closest place(s), numbered as read_file numbers them, or None when nothing is similar enough. A search
    text of several lines gets the block that starts at the line closest to its first line."""
    wanted = [line.strip() for line in old.split("\n") if line.strip()]
    if not wanted:
        return None
    lines = text.split("\n")
    scored = sorted(((_score(wanted[0], line.strip()), i) for i, line in enumerate(lines[:SCANNED]) if line.strip()),
                    key=lambda pair: (-pair[0], pair[1]))
    best = [i for score, i in scored if score >= SIMILAR][:MOST if len(wanted) == 1 else 1]
    if not best:
        return None
    if len(wanted) > 1:
        start = best[0]
        block = [line[:LINE_CHARS] for line in lines[start:start + min(len(wanted), WINDOW)]]
        return format_content_with_line_numbers(block, start_line=start + 1)
    return "\n".join(format_content_with_line_numbers([lines[i][:LINE_CHARS]], start_line=i + 1) for i in sorted(best))
