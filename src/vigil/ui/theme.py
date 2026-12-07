"""Colours. A theme is a small palette; everything the program draws takes its colours from the `Look` built from it.

`ember` and `ember-light` use fixed 24-bit colours (terminals with fewer colours get the nearest ones); `terminal`
uses only the 16 colours the terminal itself defines, so it follows whatever colour scheme the terminal has."""
from dataclasses import dataclass

from prompt_toolkit.styles import Style as PromptStyle
from rich.style import Style
from rich.theme import Theme

#         accent      brighter    deeper      ok          error       warning     dim         border      link        added       removed
_ROLES = ("accent", "hi", "lo", "ok", "err", "warn", "dim", "border", "info", "add", "rem")
THEMES = {
    "ember": ("#FF8204", "#FFAF01", "#FA500F", "#44BA82", "#F0524F", "#FEC63A", "#8E8E9A", "#5C5C6B", "#55B3FB", "#83D1AC", "#FF9F79"),
    "ember-light": ("#E8590C", "#FF8204", "#C4001D", "#318E68", "#C4001D", "#B75002", "#6B6B76", "#A0A0A8", "#044298", "#205D44", "#810013"),
    "terminal": ("yellow", "bright_yellow", "red", "green", "red", "yellow", "bright_black", "bright_black", "blue", "green", "red"),
}
DEFAULT = "ember"


@dataclass(frozen=True)
class Look:
    name: str
    accent: Style
    hi: Style
    lo: Style
    ok: Style
    err: Style
    warn: Style
    dim: Style
    border: Style
    info: Style
    add: Style
    rem: Style
    mark: Style            # the prompt sign and the sign in front of the user's own messages
    strong: Style          # tool names, the user's own words
    markdown: Theme        # how answers are drawn
    prompt: PromptStyle    # the input line and the status bar under it
    colours: dict          # role -> colour as the input library spells it


def _for_prompt(colour: str) -> str:
    return colour if colour.startswith("#") else "ansi" + colour.replace("_", "")


def look(name: str = DEFAULT) -> Look:
    if name not in THEMES:
        raise ValueError(f"theme must be one of {', '.join(THEMES)}, got {name!r}")
    palette = dict(zip(_ROLES, THEMES[name]))
    styles = {role: Style(color=colour) for role, colour in palette.items()}
    accent = palette["accent"]
    markdown = Theme({
        "markdown.h1": Style(color=accent, bold=True), "markdown.h2": Style(color=accent, bold=True),
        "markdown.h3": Style(color=accent, bold=True), "markdown.h4": Style(color=accent),
        "markdown.h5": Style(color=accent), "markdown.h6": Style(color=accent),
        "markdown.code": Style(color=palette["hi"]), "markdown.item.bullet": Style(color=accent),
        "markdown.item.number": Style(color=accent), "markdown.block_quote": Style(color=palette["dim"]),
        "markdown.link": Style(color=palette["info"]), "markdown.link_url": Style(color=palette["info"], underline=True),
        "markdown.hr": Style(color=palette["border"]),
    })
    for_prompt = {role: _for_prompt(colour) for role, colour in palette.items()}
    prompt = PromptStyle.from_dict({
        "bottom-toolbar": "noreverse", "sign": f"bold {for_prompt['accent']}",
        **{role: colour for role, colour in for_prompt.items()},
    })
    return Look(name=name, **styles, mark=Style(color=accent, bold=True), strong=Style(bold=True),
                markdown=markdown, prompt=prompt, colours=for_prompt)
