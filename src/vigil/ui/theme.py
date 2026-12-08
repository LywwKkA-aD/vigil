"""Colours. A theme is a small palette; everything the program draws takes its colours from the `Look` built from it.

`ember` and `ember-light` use fixed 24-bit colours (terminals with fewer colours get the nearest ones); `terminal`
uses only the 16 colours the terminal itself defines, so it follows whatever colour scheme the terminal has: it has
no raised surface and no colour of its own for text.

The style comes from the logo, a pixel watch-fire in three tones: deep, ember and core. Ember is spent where vigil
itself speaks or needs the engineer (the prompt sign, bullets, heading bars, an approval); the rest is quiet greys."""
from dataclasses import dataclass

from prompt_toolkit.styles import Style as PromptStyle
from rich.style import Style
from rich.theme import Theme

#         accent      brighter    deeper      ok          error       warning     dim         border      link        added       removed     core        raised      ink
_ROLES = ("accent", "hi", "lo", "ok", "err", "warn", "dim", "border", "info", "add", "rem", "core", "raised", "ink")
THEMES = {
    "ember": ("#FF8204", "#FFAF01", "#FA500F", "#44BA82", "#F0524F", "#FEC63A", "#8E8E9A", "#3A3A4C", "#55B3FB", "#83D1AC",
              "#FF9F79", "#FFD06A", "#2A2A3B", "#F5F4EF"),
    "ember-light": ("#E8590C", "#FF8204", "#C2360A", "#318E68", "#C4001D", "#B75002", "#6B6B76", "#C6C6CC", "#044298", "#205D44",
                    "#810013", "#D98A00", "#ECECE6", "#171722"),
    "terminal": ("yellow", "bright_yellow", "red", "green", "red", "yellow", "bright_black", "bright_black", "blue", "green",
                 "red", "bright_yellow", None, None),
}
# The logo's fire, as in docs/assets: the same three tones whatever the theme, but for the terminal's own colours.
FLAME_TONES = {"ember": ("#FA500F", "#FF8204", "#FFD06A"), "ember-light": ("#FA500F", "#FF8204", "#FFD06A"),
               "terminal": ("red", "yellow", "bright_yellow")}
CODE_THEMES = {"ember": "ansi_dark", "ember-light": "ansi_light", "terminal": "ansi_dark"}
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
    core: Style
    raised: Style          # text on the raised surface: inline code and code blocks; no colour at all in `terminal`
    ink: Style             # the text colour on the raised surface, or none (the terminal's own)
    mark: Style            # the prompt sign and the sign in front of the user's own messages
    strong: Style          # tool names, the user's own words
    flame: tuple           # the fire's three tones (deep, ember, core) as colour names
    code_theme: str        # the colours of code in code blocks
    markdown: Theme        # how answers are drawn
    prompt: PromptStyle    # the input line and the status bar under it
    colours: dict          # role -> colour as the input library spells it


def _for_prompt(colour: str | None) -> str:
    if colour is None:
        return ""
    return colour if colour.startswith("#") else "ansi" + colour.replace("_", "")


def look(name: str = DEFAULT) -> Look:
    if name not in THEMES:
        raise ValueError(f"theme must be one of {', '.join(THEMES)}, got {name!r}")
    palette = dict(zip(_ROLES, THEMES[name]))
    styles = {role: Style(color=colour) for role, colour in palette.items() if role not in ("raised", "ink")}
    accent = palette["accent"]
    raised = Style(color=palette["ink"], bgcolor=palette["raised"])
    heading = Style(bold=True)             # in the terminal's own text colour: readable whatever its background
    markdown = Theme({
        "markdown.h1": heading, "markdown.h2": heading, "markdown.h3": heading, "markdown.h4": heading,
        "markdown.h5": heading, "markdown.h6": heading, "vigil.bar": Style(color=accent),
        "markdown.code": raised if palette["raised"] else Style(color="cyan"), "vigil.code_block": raised,
        "markdown.item.bullet": Style(color=accent),
        "markdown.item.number": Style(color=accent), "markdown.block_quote": Style(color=palette["dim"]),
        "markdown.link": Style(color=palette["info"]), "markdown.link_url": Style(color=palette["info"], underline=True),
        "markdown.hr": Style(color=palette["border"]),
    })
    for_prompt = {role: _for_prompt(colour) for role, colour in palette.items()}
    prompt = PromptStyle.from_dict({
        "bottom-toolbar": "noreverse", "sign": f"bold {for_prompt['accent']}", "key": f"bold {for_prompt['core']}",
        **{role: colour for role, colour in for_prompt.items() if role != "raised"},
    })
    return Look(name=name, **styles, raised=raised, ink=Style(color=palette["ink"]), mark=Style(color=accent, bold=True),
                strong=Style(bold=True), flame=FLAME_TONES[name], code_theme=CODE_THEMES[name], markdown=markdown,
                prompt=prompt, colours=for_prompt)
