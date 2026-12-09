"""A page for the model: whole when it is short, otherwise an outline and the first parts, with the rest to ask for by
number. The text is given word for word, never summarised: version numbers, flags and identifiers must arrive exact.
Parts follow the page's headings, so that a part is a piece that makes sense by itself."""
import math
import re
from collections import Counter
from dataclasses import dataclass

from vigil.compact import tokens
from vigil.web.clean import fence, sanitise

PART_MIN = 300             # tokens: smaller pieces are joined with what follows
PART_MAX = 800
LONE = 40                  # tokens: a first piece smaller than this is a heading by itself
BUDGET = 4000              # tokens of page text in one result
OUTLINE = 40               # lines of outline at most
_HEADING = re.compile(r"^#{1,6}\s+(.*?)[\s#]*$")
_UNDERLINE = re.compile(r"^(?:-{3,}|={3,})\s*$")
_WORD = re.compile(r"[^\W_]+(?:[-.][^\W_]+)*")           # a word; a version or an identifier with dots or hyphens is one
_COMMON = frozenset("the and for with that this what which about from into are was were how does not you can has have its".split())


@dataclass(frozen=True)
class Part:
    heading: str
    text: str


def _weight(text: str) -> float:
    """The token estimate of vigil.compact.tokens before rounding: the weights of pieces add up to the weight of the
    whole, so a text can be packed with one look at each piece."""
    dense = sum(1 for c in text if c.isdigit() or c == "\n")
    return (len(text) - dense) / 3 + dense * 0.9


def _pieces(text: str, most: int) -> list[str]:
    """`text` in pieces of at most `most` tokens: at paragraph ends, else at line ends, else between words."""
    if _weight(text) <= most:
        return [text]
    for separator in ("\n\n", "\n", " "):
        chunks = text.split(separator)
        chunks = [chunk for chunk in (*(c + separator for c in chunks[:-1]), chunks[-1]) if chunk]
        if len(chunks) < 2:
            continue
        packed, current, held = [], [], 0.0
        for chunk in chunks:
            weight = _weight(chunk)
            if current and held + weight > most:
                packed.append("".join(current))
                current, held = [], 0.0
            current.append(chunk)
            held += weight
        packed.append("".join(current))
        return [piece for part in packed for piece in (_pieces(part, most) if len(packed) > 1 else _halves(part, most))]
    return _halves(text, most)


def _halves(text: str, most: int) -> list[str]:
    half = len(text) // 2
    return _pieces(text[:half], most) + _pieces(text[half:], most)


def cut(markdown: str) -> list[Part]:
    """The page as parts in reading order. Joined again they give the whole page."""
    lines = markdown.splitlines(keepends=True)
    sections: list[tuple[str, str]] = []
    heading, held, fenced = "", [], False
    for n, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        found = None if fenced else _HEADING.match(line.rstrip("\n"))
        title = found.group(1).strip() if found else None
        if (title is None and not fenced and line.strip() and n + 1 < len(lines) and _UNDERLINE.match(lines[n + 1])
                and (n == 0 or not lines[n - 1].strip()) and len(line.strip()) <= 100):
            title = line.strip()                           # a line with a blank line above and a rule of - or = below
        if title is not None and held:
            sections.append((heading, "".join(held)))
            held = []
        if title is not None:
            heading = title
        held.append(line)
    if held:
        sections.append((heading, "".join(held)))
    parts: list[Part] = []
    for heading, text in sections:
        pieces = _pieces(text, PART_MAX)
        if len(pieces) > 1 and tokens(pieces[0]) < LONE:              # a heading stays with the text under it
            pieces[1:2] = [pieces[0] + pieces[1]]
            del pieces[0]
        for piece in pieces:
            if parts and tokens(parts[-1].text) < PART_MIN and tokens(parts[-1].text + piece) <= PART_MAX:
                before = parts[-1].heading
                both = before if heading in ("", before) or before.endswith(" / " + heading) else f"{before} / {heading}" if before else heading
                parts[-1] = Part(both, parts[-1].text + piece)
            else:
                parts.append(Part(heading, piece))
    return parts or [Part("", markdown)]


def _name(part: Part) -> str:
    """What the outline calls a part: its heading, or its first words when the page has none there."""
    if part.heading:
        return part.heading if len(part.heading) <= 80 else part.heading[:79] + "…"
    first = " ".join(part.text.split())
    return first[:48] + ("…" if len(first) > 48 else "") or "(empty)"


def _outline(parts: list[Part]) -> str:
    """One line for each run of parts under the same heading, with the part numbers."""
    rows: list[tuple[int, int, str]] = []
    for n, part in enumerate(parts, start=1):
        if rows and part.heading and parts[n - 2].heading == part.heading:
            rows[-1] = (rows[-1][0], n, rows[-1][2])
        else:
            rows.append((n, n, _name(part)))
    lines = [f"{f'{a}-{b}' if b > a else str(a):>5}  {name}" for a, b, name in rows[:OUTLINE]]
    if len(rows) > OUTLINE:
        lines.append(f"       … {len(parts) - rows[OUTLINE][0] + 1} more parts; a question brings the parts that speak of it")
    return "outline:\n" + "\n".join(lines) + "\n"


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.casefold()) if len(w) > 1 and w not in _COMMON]


def best(parts: list[Part], question: str) -> list[int]:
    """The parts that speak of the question, best first (BM25 over the words of each part); none: nothing matches."""
    asked = set(_words(question))
    counted = [Counter(_words(p.heading + " " + p.text)) for p in parts]
    sizes = [sum(c.values()) for c in counted]
    mean = sum(sizes) / len(sizes) or 1
    scores = [0.0] * len(parts)
    for word in asked:
        holding = sum(1 for c in counted if word in c)
        if not holding:
            continue
        weight = math.log(1 + (len(parts) - holding + 0.5) / (holding + 0.5))
        for i, c in enumerate(counted):
            if c[word]:
                scores[i] += weight * c[word] * 2.5 / (c[word] + 1.5 * (0.25 + 0.75 * sizes[i] / mean))
    return [i for i in sorted(range(len(parts)), key=lambda i: -scores[i]) if scores[i] > 0]


def render(source: str, url: str, title: str, parts: list[Part], nonce: str, part: int | None = None, question: str = "") -> str:
    """The tool result for a page whose parts are known. `part`: start there instead of at the beginning.
    `question`: show the parts that speak of it instead of the first ones (it is used here only)."""
    count, total = len(parts), sum(tokens(p.text) for p in parts)
    if part is not None and not 1 <= part <= count:
        return f"web_fetch: {source} has {count} part{'s' if count != 1 else ''}: ask for a part from 1 to {count}"
    url = sanitise(url).replace("\n", "")                # a search engine passes on what a page gave it as its address
    head = " | ".join(piece for piece in (f"page {source}: {url}", title, f"about {total:,} tokens") if piece)
    if count == 1 or part is None and total <= BUDGET:
        return fence(head, "".join(p.text for p in parts).strip(), nonce)
    outline = "" if part is not None else _outline(parts)
    ranked = best(parts, question) if part is None and question.strip() else []
    used, shown = tokens(outline), []
    if ranked:
        for i in ranked:
            if shown and used + tokens(parts[i].text) > BUDGET:
                break
            used += tokens(parts[i].text)
            shown.append(i + 1)
        shown.sort()
    else:
        shown = [part or 1]
        used += tokens(parts[shown[0] - 1].text)
        while shown[-1] < count and used + tokens(parts[shown[-1]].text) <= BUDGET:
            used += tokens(parts[shown[-1]].text)
            shown.append(shown[-1] + 1)
    body = "\n".join(f"--- part {n}: {_name(parts[n - 1])}\n{parts[n - 1].text.strip()}" for n in shown)
    if ranked:
        which = f"part{'s' if len(shown) > 1 else ''} {', '.join(map(str, shown))} (best matches for the question)"
    else:
        which = f"part {shown[0]}" if len(shown) == 1 else f"parts {shown[0]}-{shown[-1]}"
        if part is None and question.strip():
            which += " (no part has the words of the question)"
    out = fence(f"{head}, {count} parts; showing {which}", outline + body, nonce)
    if ranked:
        out += f'\n[{source} has {count} parts; the best matches are shown. For another: web_fetch(source="{source}", part=N)]'
    elif shown[-1] < count:
        out += f'\n[{source} has {count} parts; {which.split(" (")[0]} shown. For more: web_fetch(source="{source}", part={shown[-1] + 1})]'
    return out
