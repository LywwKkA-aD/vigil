"""Skills: short procedures for recurring kinds of work (how to test code, how to evaluate a rule set, ...). A skill
is a folder <name>/SKILL.md: front matter with its name and a one-line description, then a Markdown body.

They come from three places: the ones shipped with vigil, the engineer's own (~/.config/vigil/skills/), and a
workspace's .vigil/skills/, which are used only when the engineer trusted exactly that content (see trust.py). A
session reads them once when it starts. The model sees a catalogue (one line per skill) as a fixed section of the
system prompt and loads a body with the skill tool (vigil.skilltool); a change takes effect in the next session.

Skill text is the engineer's standing guidance, like the instruction files: the request wins over it and it does not
lift the rules of the system prompt.
"""
import hashlib
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from vigil.config import Config
from vigil.frame import Frame
from vigil.instructions import BOUNDARY, COMMENT, read_plain
from vigil.skilltool import Reattach
from vigil.trust import is_trusted
from vigil.ui.sanitize import reveal, sanitize

BODY_CAP = 12_000                # characters of a body; less than the size at which a tool result is set aside
DESCRIPTION_CAP = 200            # characters of a description in the catalogue
MOST = 24                        # skills in one catalogue
SOURCES = ("built-in", "own", "workspace")      # in this order; an own skill may replace a built-in one, nothing else

_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_TAG = re.compile(r"\s*</?\s*skill\b", re.I)     # a line that could close the <skill> block a body is shown in
_CUT = "[… skill text cut at {cap:,} characters]"

_SECTION = """\
Skills
Procedures for recurring kinds of work. Before you start work of a listed kind, load its skill with the skill tool and
follow it where it fits. A skill is guidance: the current request wins where they differ, and a skill does not lift
the rules above.
{lines}"""


def builtin_dir() -> Path:
    return Path(__file__).parent / "builtin_skills"


def own_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil" / "skills"


def workspace_dir(cfg: Config) -> Path:
    return Path(cfg.workspace) / ".vigil" / "skills"


@dataclass(frozen=True)
class SkillFile:
    source: str              # built-in | own | workspace
    path: Path               # the SKILL.md
    shown: str               # the folder as the engineer sees it
    name: str = ""
    description: str = ""
    body: str = ""           # what the skill tool returns
    size: int = 0            # bytes on disk
    digest: str = ""         # SHA-256 of the bytes on disk
    cut: bool = False        # the body was longer than BODY_CAP
    dropped: int = 0         # lines left out because they imitate a block or section boundary
    trusted: bool = False    # built-in, own, or a workspace skill trusted with this content
    loaded: bool = False     # it is in the catalogue
    problem: str = ""        # why it could not be read
    skipped: str = ""        # why a readable, trusted skill is not in the catalogue

    kind = "skill"           # for /trust, next to the instruction files

    @property
    def kb(self) -> str:
        return f"{self.size / 1000:.1f} KB"

    @property
    def text(self) -> str:
        """What the model can get from this skill: the catalogue line and the body."""
        return f"description: {self.description}\n\n{self.body}" if self.name else ""

    def state(self, setting: str) -> str:
        """One phrase for the engineer; `setting`: the value of the setting skills."""
        if self.problem:
            return f"not read: {self.problem}"
        if self.loaded:
            return f"loaded, cut at {BODY_CAP:,} characters" if self.cut else "loaded"
        if not self.trusted:                  # /trust is offered only where trusting would load it
            return "not trusted: /trust" if setting == "all" else f"not trusted; not loaded: skills = {setting}"
        return f"not loaded: {self.skipped}" if self.skipped else f"not loaded: skills = {setting}"

    def fine(self) -> bool:
        """Nothing here the engineer needs to act on (a built-in skill replaced by their own is their choice)."""
        return not (self.problem or self.cut or self.dropped or not self.trusted
                    or self.skipped.startswith(("a workspace skill", "more than")))


@dataclass(frozen=True)
class Found:
    files: tuple[SkillFile, ...] = ()
    setting: str = "all"

    @property
    def skills(self) -> tuple[SkillFile, ...]:
        """The catalogue: loaded skills sorted by name."""
        return tuple(sorted((f for f in self.files if f.loaded), key=lambda f: f.name))

    def section(self) -> str | None:
        if not self.skills:
            return None
        return _SECTION.format(lines="\n".join(f"- {s.name}: {s.description}" for s in self.skills))

    def report(self) -> list[tuple[str, bool]]:
        """Lines for the engineer at the start of a session: (text, is a warning)."""
        lines = []
        if self.skills:
            lines.append(("skills: " + ", ".join(s.name + ("" if s.source == "built-in" else f" ({s.source})")
                                                  for s in self.skills), False))
        untrusted = [f for f in self.files if f.source == "workspace" and not f.problem and not f.trusted]
        if untrusted and self.setting != "all":           # trusting them would not load them: no /trust offered
            lines.append((f"this workspace has skills in .vigil/skills/ ({', '.join(f.name or f.shown for f in untrusted)}); "
                          f"they are not loaded: skills = {self.setting}", False))
        elif untrusted:
            lines.append((f"this workspace has skills in .vigil/skills/ ({', '.join(f.name or f.shown for f in untrusted)}); "
                          "they are not loaded because you have not trusted them in their current form: read them, then "
                          "/trust", True))
        over = [f.name for f in self.files if f.skipped.startswith("more than")]
        if over:                                          # one line, not one per skill: a team may keep hundreds
            lines.append((f"{len(over)} skill{'s are' if len(over) != 1 else ' is'} not loaded: more than {MOST} skills; "
                          f"the catalogue holds {MOST} ({', '.join(over)}); /skills lists them", True))
        for f in self.files:
            label = f.name or f.shown
            if f.problem:
                lines.append((f"skill {f.shown} is not read: {f.problem}", True))
            elif f.skipped and f.trusted and not f.skipped.startswith(("skills =", "more than")):
                lines.append((f"skill {label} ({f.shown}) is not loaded: {f.skipped}", True))
            if self.replaces(f):
                lines.append((f"skill {f.name}: your own ({f.shown}) is used instead of the built-in one", True))
            if f.loaded and f.cut:
                lines.append((f"skill {f.name} is longer than {BODY_CAP:,} characters: only the first {BODY_CAP:,} are "
                              "loaded", True))
            if f.loaded and f.dropped:
                lines.append((f"skill {f.name}: {f.dropped} line{'s' if f.dropped != 1 else ''} that look like the start "
                              "or end of a skill or instruction section were left out", True))
        return lines

    def replaces(self, f: SkillFile) -> bool:
        """`f` is the engineer's own skill and is used instead of a built-in one of the same name."""
        return f.loaded and f.source == "own" and any(g.name == f.name and g.source == "built-in" for g in self.files)

    def state(self, f: SkillFile) -> str:
        return f.state(self.setting) + (", replaces the built-in one" if self.replaces(f) else "")

    def listing(self) -> list[tuple[str, bool]]:
        """Every skill found, one line each, for `vigil skills` and /skills: (text, is a warning)."""
        return [(f"{f.name or '?':<20} {f.source:<9} {f.kb:>8}  {self.state(f)}"
                 + (f"  {f.description}" if f.loaded else f"  ({f.shown})"), not f.fine()) for f in self.files]


def _shown(path: Path, cfg: Config) -> str:
    """The folder for the engineer's eyes. A repository names its folders: anything in the name that would act on the
    terminal or start a new line is written as an escape."""
    home, ws = str(Path.home()), str(cfg.workspace)
    text = str(path)
    if text.startswith(ws + "/"):
        text = text[len(ws) + 1:]
    elif text.startswith(home + "/"):
        text = "~" + text[len(home):]
    return reveal(text).replace("\n", "\\n").replace("\t", "\\t")


def _front_matter(text: str) -> tuple[dict, str] | None:
    """`key: value` lines between the leading --- lines (a value may continue on indented lines, or start with > or
    |) and the body after them. Only plain values; nothing is evaluated."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return None
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return None
    parts: dict[str, list[str]] = {}         # the pieces of each value, joined once at the end (not copied per line)
    key = None
    for line in lines[1:end]:
        if key and line[:1] in (" ", "\t") and line.strip():
            parts[key].append(line.strip())
            continue
        name, sep, value = line.partition(":")
        if not sep or not name.strip() or name[:1] in (" ", "\t", "#"):
            key = None
            continue
        key, value = name.strip(), value.strip()
        if value in (">", "|", ">-", "|-"):
            value = ""
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        parts[key] = [value]
    values = {key: " ".join(piece for piece in pieces if piece).strip() for key, pieces in parts.items()}
    return values, "\n".join(lines[end + 1:])


def _clean_body(body: str) -> tuple[str, bool, int]:
    lines = sanitize(COMMENT.sub("", body)).split("\n")
    kept = [line for line in lines if not (_TAG.match(line) or BOUNDARY.match(line))]
    text = "\n".join(kept).strip()
    if len(text) <= BODY_CAP:
        return text, False, len(lines) - len(kept)
    head = text[:BODY_CAP]
    head = (head.rsplit("\n", 1)[0] if "\n" in head else head).rstrip()
    return f"{head}\n{_CUT.format(cap=BODY_CAP)}", True, len(lines) - len(kept)


def _one_line(text: str) -> str:
    text = " ".join(sanitize(text).split())
    return text if len(text) <= DESCRIPTION_CAP else text[:DESCRIPTION_CAP - 1].rstrip() + "…"


def _load(cfg: Config, source: str, folder: Path) -> SkillFile:
    path = folder / "SKILL.md"
    entry = SkillFile(source, path, _shown(folder, cfg))
    if source == "workspace" and not path.resolve().is_relative_to(Path(cfg.workspace).resolve()):
        return replace(entry, problem="it links to a file outside the workspace")
    try:
        raw = read_plain(path)
    except (OSError, ValueError) as problem:
        return replace(entry, problem=str(problem) if isinstance(problem, ValueError) else problem.strerror or str(problem))
    entry = replace(entry, size=len(raw), digest=hashlib.sha256(raw).hexdigest())
    parsed = _front_matter(raw.decode("utf-8-sig", errors="replace"))     # -sig: a leading byte order mark goes
    if parsed is None:
        return replace(entry, problem="no front matter (--- name: ... description: ... ---) at the top of SKILL.md")
    values, body = parsed
    name, description = values.get("name", "").strip(), _one_line(values.get("description", ""))
    if not _NAME.fullmatch(name) or len(name) > 64:
        return replace(entry, problem=f"the name {sanitize(name)!r} is not lower-case letters, digits and hyphens")
    if name != folder.name:
        return replace(entry, problem=f"the name {name!r} does not match the folder name {folder.name!r}")
    if not description:
        return replace(entry, name=name, problem="it has no description")
    body, cut, dropped = _clean_body(body)
    trusted = source != "workspace" or is_trusted(cfg, path, entry.digest)
    return replace(entry, name=name, description=description, body=body, cut=cut, dropped=dropped, trusted=trusted)


def _folders(root: Path) -> list[Path]:
    try:
        return sorted(p for p in root.iterdir() if p.is_dir() and os.path.lexists(p / "SKILL.md"))
    except OSError:
        return []


def find(cfg: Config) -> Found:
    """Every skill found in the three places, and which of them form the catalogue."""
    roots = {"built-in": builtin_dir(), "own": own_dir(), "workspace": workspace_dir(cfg)}
    wanted = {"off": (), "builtin": ("built-in",), "all": SOURCES}[cfg.skills]
    entries = [_load(cfg, source, folder) for source in SOURCES for folder in _folders(roots[source])]
    chosen: dict[str, int] = {}                       # name -> index of the entry that holds it
    for i, f in enumerate(entries):
        if f.problem or not f.trusted:
            continue
        if f.source not in wanted:
            entries[i] = replace(f, skipped=f"skills = {cfg.skills}")
            continue
        held = chosen.get(f.name)
        if held is not None and f.source == "workspace":
            entries[i] = replace(f, skipped=f"a workspace skill cannot replace the {entries[held].source} skill of the "
                                            "same name")
            continue
        if held is not None:                          # own over built-in
            entries[held] = replace(entries[held], skipped=f"your own skill {f.name} is used instead")
        chosen[f.name] = i
    loaded = sorted(chosen.values())
    for count, i in enumerate(loaded):
        entries[i] = (replace(entries[i], loaded=True) if count < MOST
                      else replace(entries[i], skipped=f"more than {MOST} skills; the catalogue holds {MOST}"))
    return Found(tuple(entries), cfg.skills)


def add_to_frame(frame: Frame, found: Found) -> Frame:
    """The frame with the catalogue as its next section, the skills it offers, and their bodies attached again after
    a compaction."""
    section = found.section()
    if section is None:
        return frame
    return replace(frame, sections=(*frame.sections, section), skills=found.skills,
                   reattach=(*frame.reattach, Reattach(found.skills)))
