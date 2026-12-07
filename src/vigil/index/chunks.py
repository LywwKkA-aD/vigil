"""Documents into chunks: split by headings, code blocks kept whole, each chunk under a header of title and section path.

Sizes are counted in characters (about 3.5 per token for this material): a chunk body stays under MAX_CHARS (about
800 tokens); a code block may go up to CODE_MAX_CHARS rather than be cut, and only a longer one is cut at line breaks.
"""
import re
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

CHUNKER_VERSION = 2
MAX_CHARS = 2800
CODE_MAX_CHARS = 5600
MIN_SECTION_CHARS = 100          # a smaller section is carried into the next one instead of standing alone

MARKDOWN = {".md", ".markdown", ".mdx"}
HTML = {".html", ".htm", ".xhtml"}
TEXT = {".txt", ".text", ".rst"}
PDF = {".pdf"}

# Zero-width, direction-changing and other invisible characters: they hide text from a human reader.
_INVISIBLE = re.compile("[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿"
                        "\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HEADING_ID = re.compile(r"\s*\{#[\w.-]+\}\s*$")          # Hugo and kramdown: "## Title {#anchor}"
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_TOOLTIP = re.compile(r"\{\{[<%]\s*glossary_tooltip\b([^}]*)[>%]\}\}")
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}")
_DOCFX = re.compile(r"^\s*(?:>\s*)?(?:\[!INCLUDE[^\]]*\](?:\([^)]*\))?\]?|:::.*)\s*$")


@dataclass
class Chunk:
    section: str                 # heading path inside the document, "A > B"; "" for text before the first heading
    header: str                  # title and section path, put on top of the chunk for search
    text: str                    # the chunk body as it appears in the document
    start_line: int | None = None
    end_line: int | None = None


@dataclass
class Document:
    title: str
    chunks: list[Chunk] = field(default_factory=list)


@dataclass
class _Unit:
    start: int
    end: int
    text: str
    code: bool = False


@dataclass
class _Section:
    levels: list[tuple[int, str]]  # the headings above and including this one: (level, text)
    heading: str = ""            # the heading line as written, used when the section is carried into the next
    units: list[_Unit] = field(default_factory=list)


def _tooltip(match: re.Match) -> str:
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
    return attrs.get("text") or attrs.get("term_id", "")


def _clean_line(line: str) -> str:
    line = _INVISIBLE.sub("", line)
    line = _TOOLTIP.sub(_tooltip, line)
    return _SHORTCODE.sub("", line)


def _clean(lines: list[str]) -> list[str]:
    """Clean prose lines; code blocks are left as they are. HTML comments outside code are removed, line count kept."""
    out, fence, in_comment = [], None, False
    for line in lines:
        if fence is None and not in_comment and (m := _FENCE.match(line)):
            fence = m.group(1)
            out.append(_INVISIBLE.sub("", line))
            continue
        if fence is not None:
            if line.strip().startswith(fence[0] * len(fence)) and line.strip().strip(fence[0]) == "":
                fence = None
            out.append(_INVISIBLE.sub("", line))
            continue
        kept = ""
        while line:
            if in_comment:
                end = line.find("-->")
                if end < 0:
                    line = ""
                else:
                    line, in_comment = line[end + 3:], False
            else:
                start = line.find("<!--")
                if start < 0:
                    kept, line = kept + line, ""
                else:
                    kept, line, in_comment = kept + line[:start], line[start + 4:], True
        kept = _clean_line(kept)
        out.append("" if _DOCFX.match(kept) else kept)
    return out


def _front_matter(lines: list[str]) -> tuple[str | None, list[str]]:
    if not lines or lines[0].strip() != "---":
        return None, lines
    for end in range(1, min(len(lines), 200)):
        if lines[end].strip() in ("---", "..."):
            title = None
            for line in lines[1:end]:
                m = re.match(r"^title:\s*(.+?)\s*$", line)
                if m:
                    title = m.group(1).strip().strip("\"'") or None
            return title, [""] * (end + 1) + lines[end + 1:]
    return None, lines


def _sections(lines: list[str]) -> list[_Section]:
    sections = [_Section(levels=[])]
    stack: list[tuple[int, str]] = []
    para: list[tuple[int, str]] = []
    code: list[tuple[int, str]] | None = None
    fence = ""

    def flush_para():
        if para:
            sections[-1].units.append(_Unit(para[0][0], para[-1][0], "\n".join(t for _, t in para).strip("\n")))
            para.clear()

    for number, line in enumerate(lines, start=1):
        if code is not None:
            code.append((number, line))
            if line.strip().startswith(fence[0] * len(fence)) and line.strip().strip(fence[0]) == "":
                sections[-1].units.append(_Unit(code[0][0], number, "\n".join(t for _, t in code), code=True))
                code = None
            continue
        if m := _FENCE.match(line):
            flush_para()
            fence, code = m.group(1), [(number, line)]
            continue
        if m := _HEADING.match(line):
            flush_para()
            level, title = len(m.group(1)), _HEADING_ID.sub("", m.group(2)).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append(_Section(levels=list(stack), heading=line.strip()))
            continue
        if not line.strip():
            flush_para()
        else:
            para.append((number, line.rstrip()))
    flush_para()
    if code is not None:                       # an unclosed fence: keep what there is
        sections[-1].units.append(_Unit(code[0][0], code[-1][0], "\n".join(t for _, t in code), code=True))
    return sections


def _hard_split(text: str, limit: int) -> list[str]:
    pieces = []
    while len(text) > limit:
        cut = text.rfind(" ", limit // 2, limit)
        cut = cut if cut > 0 else limit
        pieces.append(text[:cut])
        text = text[cut:].lstrip(" ")
    return pieces + ([text] if text else [])


def _split_unit(unit: _Unit) -> list[_Unit]:
    """Cut a unit that is too large at line breaks (and a single giant line at spaces)."""
    lines = unit.text.split("\n")
    opener = closer = ""
    limit = MAX_CHARS
    if unit.code:
        limit = CODE_MAX_CHARS
        if len(lines) >= 2 and _FENCE.match(lines[0]):
            opener, closer = lines[0], (lines[-1] if _FENCE.match(lines[-1]) else "")
            lines = lines[1:-1] if closer else lines[1:]
    room = limit - (len(opener) + len(closer) + 2 if opener else 0)
    first = unit.start + (1 if opener else 0)
    pieces: list[_Unit] = []
    buf: list[str] = []
    size, buf_start, buf_end = 0, first, first
    for offset, line in enumerate(lines):
        number = first + offset
        for part in _hard_split(line, room) or [""]:
            if buf and size + len(part) > room:
                pieces.append(_Unit(buf_start, buf_end, "\n".join(buf)))
                buf, size = [], 0
            if not buf:
                buf_start = number
            buf.append(part)
            size += len(part) + 1
            buf_end = number
    if buf:
        pieces.append(_Unit(buf_start, buf_end, "\n".join(buf)))
    if opener:
        for p in pieces:
            p.text = "\n".join(x for x in (opener, p.text, closer) if x)
            p.code = True
    return pieces


def _pack(units: list[_Unit]) -> list[_Unit]:
    out: list[_Unit] = []
    buf: list[_Unit] = []

    def flush():
        if buf:
            out.append(_Unit(buf[0].start, buf[-1].end, "\n\n".join(u.text for u in buf)))
            buf.clear()

    for unit in units:
        limit = CODE_MAX_CHARS if unit.code else MAX_CHARS
        if len(unit.text) > limit:
            flush()
            out.extend(_split_unit(unit))
        elif len(unit.text) > MAX_CHARS:            # a code block between the soft and the hard limit stands alone
            flush()
            out.append(unit)
        else:
            if buf and sum(len(u.text) + 2 for u in buf) + len(unit.text) > MAX_CHARS:
                flush()
            buf.append(unit)
    flush()
    return out


def parse_markdown(text: str, title: str | None = None, *, fallback: str | None = None, lines_known: bool = True) -> Document:
    """`title` (from HTML metadata) wins over a single level-1 heading; `fallback` (the file name) only names a
    document that has neither."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    meta_title, lines = _front_matter(lines)
    lines = _clean(lines)
    sections = _sections(lines)
    top = [s for s in sections if len(s.levels) == 1 and s.levels[0][0] == 1]
    single_h1 = len(top) == 1
    doc_title = meta_title or title or (top[0].levels[0][1] if single_h1 else None) or fallback or "untitled"

    def path_of(section: _Section) -> list[str]:
        return [t for lvl, t in section.levels if not (single_h1 and lvl == 1)]

    doc = Document(title=doc_title)
    carry: _Unit | None = None
    carry_path: list[str] = []
    for index, section in enumerate(sections):
        units = list(section.units)
        if not units:
            continue
        path = path_of(section)
        if carry is not None:
            heading = _Unit(units[0].start, units[0].start, section.heading) if section.heading else None
            units = [carry, *([heading] if heading else []), *units]
            path = carry_path
            carry = None
        body_size = sum(len(u.text) for u in units)
        if body_size < MIN_SECTION_CHARS and index < len(sections) - 1:
            carry = _Unit(units[0].start, units[-1].end, "\n\n".join(u.text for u in units))
            carry_path = path
            continue
        label = " > ".join(path)
        for unit in _pack(units):
            doc.chunks.append(Chunk(section=label, header=" > ".join([doc_title, *path]), text=unit.text,
                                    start_line=unit.start if lines_known else None,
                                    end_line=unit.end if lines_known else None))
    if carry is not None:
        doc.chunks.append(Chunk(section=" > ".join(carry_path), header=" > ".join([doc_title, *carry_path]), text=carry.text,
                                start_line=carry.start if lines_known else None, end_line=carry.end if lines_known else None))
    return doc


def parse_text(text: str, title: str) -> Document:
    lines = _clean(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    units: list[_Unit] = []
    para: list[tuple[int, str]] = []
    for number, line in enumerate(lines + [""], start=1):
        if line.strip():
            para.append((number, line.rstrip()))
        elif para:
            units.append(_Unit(para[0][0], para[-1][0], "\n".join(t for _, t in para)))
            para = []
    return Document(title=title, chunks=[Chunk(section="", header=title, text=u.text, start_line=u.start, end_line=u.end)
                                         for u in _pack(units)])


# ---------------------------------------------------------------- HTML

_SKIP = {"script", "style", "noscript", "template", "svg", "nav", "head", "iframe", "object", "button", "form", "select"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_BLOCK = {"p", "div", "section", "article", "main", "header", "footer", "aside", "table", "tr", "ul", "ol", "dl", "dt",
          "dd", "blockquote", "figure", "figcaption", "details", "summary", "br", "hr"}


class _ToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title = ""
        self._in_title = False
        self._skip = 0                 # depth inside a skipped element
        self._skip_stack: list[str] = []
        self._pre = 0
        self._pre_text: list[str] = []
        self._heading: int | None = None
        self._heading_text: list[str] = []

    def _hidden(self, attrs) -> bool:
        values = dict(attrs)
        style = (values.get("style") or "").replace(" ", "").lower()
        return ("display:none" in style or "visibility:hidden" in style or "hidden" in values
                or values.get("aria-hidden") == "true")

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if self._skip:
            if tag not in _VOID:
                self._skip_stack.append(tag)
            return
        if tag in _SKIP or (tag not in _VOID and self._hidden(attrs)):
            if tag == "head":
                return                 # <title> lives in head; its other content is not text anyway
            self._skip_stack.append(tag)
            self._skip = 1
            return
        if tag == "pre":
            self._pre += 1
            if self._pre == 1:
                self._pre_text = []
        elif self._pre:
            return
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading, self._heading_text = int(tag[1]), []
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "code":
            self._emit("`")
        elif tag in _BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if self._skip:
            while self._skip_stack:
                if self._skip_stack.pop() == tag:
                    break
            if not self._skip_stack:
                self._skip = 0
            return
        if tag == "pre" and self._pre:
            self._pre -= 1
            if self._pre == 0:
                body = "".join(self._pre_text).strip("\n")
                self.out.append(f"\n\n```\n{body}\n```\n\n")
        elif self._pre:
            return
        elif re.fullmatch(r"h[1-6]", tag) and self._heading is not None:
            text = " ".join("".join(self._heading_text).split())
            if text:
                self.out.append(f"\n\n{'#' * self._heading} {text}\n\n")
            self._heading = None
        elif tag == "code":
            self._emit("`")
        elif tag in _BLOCK:
            self.out.append("\n\n")

    def _emit(self, text: str) -> None:
        if self._heading is not None:
            self._heading_text.append(text)
        else:
            self.out.append(text)

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._pre:
            self._pre_text.append(data)
            return
        self._emit(re.sub(r"\s+", " ", data))


def html_to_markdown(html: str) -> str:
    return parse_html(html)[1]


def parse_html(html: str) -> tuple[str, str]:
    """(title, Markdown text) of an HTML page."""
    parser = _ToMarkdown()
    parser.feed(html)
    parser.close()
    text = "".join(parser.out)
    lines = [line.strip() if not line.startswith(" ") else line.rstrip() for line in text.split("\n")]
    # keep the indentation of code (inside fences); strip it elsewhere
    out, fence = [], False
    for raw, line in zip(text.split("\n"), lines):
        if raw.strip().startswith("```"):
            fence = not fence
            out.append(raw.strip())
        else:
            out.append(raw.rstrip() if fence else line.strip())
    md = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    return " ".join(unescape(parser.title).split()), md


# ---------------------------------------------------------------- files

class UnsupportedFile(Exception):
    pass


def read_pdf_text(path: Path) -> str:
    """Text of a PDF through the optional `pypdf` package, page by page."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise UnsupportedFile("PDF support needs the pypdf package") from None
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def read_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix in MARKDOWN:
        return parse_markdown(path.read_text(errors="replace"), fallback=path.stem)
    if suffix in HTML:
        title, md = parse_html(path.read_text(errors="replace"))
        return parse_markdown(md, title=title or None, fallback=path.stem, lines_known=False)
    if suffix in TEXT:
        return parse_text(path.read_text(errors="replace"), title=path.stem)
    if suffix in PDF:
        return parse_text(read_pdf_text(path), title=path.stem)
    raise UnsupportedFile(f"{path.name}: not a Markdown, HTML, text or PDF file")


SUPPORTED = MARKDOWN | HTML | TEXT | PDF
