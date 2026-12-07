import io

import pytest
from rich.console import Console

from vigil import config
from vigil.config import Config
from vigil.ui.render import Renderer, Status, toolbar
from vigil.ui.theme import THEMES, look


def test_ember_is_the_default_and_uses_the_orange_accent(tmp_path):
    assert Config.load(None, workspace=tmp_path).theme == "ember"
    assert look("ember").accent.color.get_truecolor() == (255, 130, 4)
    assert tuple(THEMES) == config.THEMES == ("ember", "ember-light", "terminal")


def test_an_unknown_theme_is_refused_with_the_list_of_themes(tmp_path):
    with pytest.raises(ValueError, match="ember-light"):
        Config.load(None, workspace=tmp_path, theme="neon")
    with pytest.raises(ValueError, match="terminal"):
        look("neon")


def _drawn(theme: str) -> str:
    stream = io.StringIO()
    renderer = Renderer(Console(file=stream, force_terminal=True, color_system="truecolor", width=100), look=look(theme))
    renderer.feed({"type": "tool_call", "id": "1", "name": "run", "args": {"command": "true"}})
    renderer.feed({"type": "tool_result", "id": "1", "name": "run", "text": "fine\n[exit code 0]", "ok": True})
    renderer.feed({"type": "text_delta", "text": "# Title\n\nSome `code` here.\n"})
    renderer.feed({"type": "done", "reason": "answer"})
    return stream.getvalue()


def test_ember_draws_in_its_own_colours_and_terminal_only_in_the_terminals():
    assert "38;2;68;186;130" in _drawn("ember")              # the green of a finished step
    assert "38;2;255;130;4" in _drawn("ember")               # the orange of a heading
    assert "38;2;" not in _drawn("terminal")


def test_the_status_bar_shows_folder_context_gauge_and_speed_and_fits_the_width(tmp_path):
    status = Status(model="qwen4", effort="high", context_used=52_300, context_max=131_072, tok_per_s=117.4, first_token_s=0.42)
    plain = "".join(text for _, text in toolbar(status, look("ember"), 90, "/home/someone/work/project"))
    assert "project" in plain and "52K/131K" in plain and "117 tok/s" in plain and len(plain) <= 90
    narrow = "".join(text for _, text in toolbar(status, look("ember"), 30, "/home/someone/work/a-very-long-project-name"))
    assert len(narrow) <= 30 and "52K/131K" in narrow
