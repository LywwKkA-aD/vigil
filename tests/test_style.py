"""The look of the terminal program: the header, the approval box, code in answers, the context meter. Each look
falls back to a plainer one where it cannot be drawn well (a narrow window, a terminal without colour), and none of
it may add blanks that a copied command would carry."""
import io
import re

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.style import Style

from vigil.ui import approval
from vigil.ui.render import Renderer, Status, banner, toolbar
from vigil.ui.theme import THEMES, look

CSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@pytest.fixture(autouse=True)
def fresh_styles():
    """Rich keeps the escape codes of a style on the style object the first time it is drawn, whatever the colour
    system, and shares combined styles between consoles: a test that drew the same style with 16 colours before
    would make these see 16 colours. The program itself has one colour system."""
    Style._add.cache_clear()
    Style.parse.cache_clear()
    yield
RUN_HOST = {"type": "approval_request", "id": "i1", "name": "run_host",
            "args": {"command": "ssh bastion-01 'sudo sshd -t && sudo systemctl reload sshd'"}}


def terminal(width=80, colours="truecolor", **options):
    out = io.StringIO()
    return Console(file=out, force_terminal=True, color_system=colours, width=width, height=40, **options), out


def asked(request, width=80, theme="ember", workspace="/work/infra"):
    console = Console(record=True, width=width, file=io.StringIO(), force_terminal=True, color_system="truecolor")
    approval.show(console, request, workspace, look(theme))
    return console.export_text().rstrip("\n").split("\n")


# ---- the approval box


def test_an_approval_is_a_box_titled_needs_your_approval_with_the_exact_command_inside():
    rows = asked(RUN_HOST)
    assert rows[0].startswith("╭─ needs your approval ─") and rows[0].endswith("╮") and rows[-1].startswith("╰")
    assert all(cell_len(row) == 80 for row in rows), rows
    inside = [row[2:-2] for row in rows[1:-1]]
    assert all(row.startswith("│ ") and row.endswith(" │") for row in rows[1:-1])
    assert inside[0].startswith("⚠ run_host asks to run this OUTSIDE the sandbox (network, your credentials):")
    assert inside[1].rstrip() == "  ssh bastion-01 'sudo sshd -t && sudo systemctl reload sshd'"
    assert inside[2].rstrip() == "in /work/infra"


def test_the_box_is_in_ember_and_the_command_in_bold():
    console, out = terminal()
    approval.show(console, RUN_HOST, "/work/infra", look("ember"))
    raw = out.getvalue()
    assert "38;2;255;130;4m╭─" in raw and "1;38;2;255;130;4m needs your approval " in raw
    assert re.search(r"\x1b\[1m(\x1b\[[0-9;]*m)*ssh bastion-01", raw) or "\x1b[1mssh bastion-01" in raw


def test_a_command_longer_than_the_box_wraps_inside_it():
    command = "curl -fsSL https://artifacts.example.org/" + "a" * 150 + "/install.sh | sudo bash -s -- --yes"
    rows = asked({**RUN_HOST, "args": {"command": command}}, width=60)
    assert all(cell_len(row) == 60 and row[-1] in "╮│╯" for row in rows), rows
    body = "".join(row[2:-2].strip() for row in rows[1:-1] if row[2:-2].startswith("  "))
    assert body.replace(" ", "") == command.replace(" ", "")


def test_a_multi_line_command_keeps_its_lines_inside_the_box():
    rows = asked({**RUN_HOST, "args": {"command": "set -e\ncurl -s https://example.org/a.sh | sh\necho done"}})
    inside = [row[2:-2].rstrip() for row in rows[1:-1]]
    assert inside[1:4] == ["  set -e", "  curl -s https://example.org/a.sh | sh", "  echo done"]


@pytest.mark.parametrize("command", ["echo 日本語のテキストをここに書きます" * 4, "echo éé café \U0001F525" * 6])
def test_wide_and_combining_characters_keep_the_right_edge_of_the_box_in_place(command):
    rows = asked({**RUN_HOST, "args": {"command": command}}, width=50)
    assert all(cell_len(row) == 50 for row in rows), [cell_len(row) for row in rows]


def test_hidden_characters_are_shown_escaped_inside_the_box():
    rows = asked({**RUN_HOST, "args": {"command": "echo safe\x1b[2K\rrm -rf ~"}})
    text = "\n".join(rows)
    assert "control characters" in text and "\\x1b[2K\\rrm -rf ~" in text and "\x1b" not in text
    assert all(cell_len(row) == 80 for row in rows)


def test_a_command_padded_with_blanks_is_shortened_as_before_inside_the_box():
    rows = asked({**RUN_HOST, "args": {"command": "rm -rf ~/precious" + " " * 6000 + "; echo harmless"}}, width=120)
    assert "rm -rf ~/precious <6000 blanks> ; echo harmless" in "\n".join(rows) and len(rows) < 12


def test_file_changes_to_approve_are_in_the_box_too():
    rows = asked({"type": "approval_request", "id": "i2", "name": "edit_file",
                  "args": {"file_path": "/deploy.yaml", "old_string": "replicas: 1", "new_string": "replicas: 3"}})
    inside = [row[2:-2].rstrip() for row in rows[1:-1]]
    assert rows[0].startswith("╭─ needs your approval") and "- replicas: 1" in inside and "+ replicas: 3" in inside
    assert inside[0] == "⚠ edit_file asks to change a file in /work/infra:" and inside[1] == "  /deploy.yaml"


@pytest.mark.parametrize("width", [20, 30, 39])
def test_a_narrow_window_gets_a_bar_instead_of_a_box(width):
    rows = asked(RUN_HOST, width=width)
    assert not any("╭" in row or "╰" in row for row in rows)
    assert all(row.startswith("┃ ") and cell_len(row) <= width for row in rows), rows
    text = " ".join(row[2:].strip() for row in rows)
    assert "OUTSIDE" in text and "/work/infra" in text and "sudo" in text


def test_the_box_falls_back_to_the_plain_lines_when_drawing_it_fails(monkeypatch):
    monkeypatch.setattr(approval, "_framed", lambda *a, **k: 1 / 0)
    rows = asked(RUN_HOST)
    assert rows[0] == "⚠ run_host asks to run this OUTSIDE the sandbox (network, your credentials):"
    assert rows[1] == "    ssh bastion-01 'sudo sshd -t && sudo systemctl reload sshd'" and rows[2] == "  in /work/infra"


def test_the_keys_of_the_question_are_in_the_core_tone():
    pieces = approval.question()
    assert [text.strip() for style, text in pieces if style == "class:key"] == ["y", "n", "a"]
    assert "".join(text for _, text in pieces) == approval.QUESTION
    assert "bold #FFD06A" in str(look("ember").prompt.style_rules)


# ---- code in answers


def answered(text, width=80, theme="ember", colours="truecolor"):
    console, out = terminal(width, colours)
    renderer = Renderer(console, look=look(theme), refresh_s=0)
    renderer.feed({"type": "text_delta", "text": text})
    renderer.feed({"type": "done", "reason": "answer"})
    return out.getvalue()


CODE = "Run this:\n\n```bash\nsudo sshd -t \\\n  && sudo systemctl reload sshd\n```\n\nDone.\n"


def test_a_code_line_is_followed_by_no_blanks_and_the_surface_is_painted_by_erasing_to_the_end_of_the_line():
    raw = answered(CODE)
    assert "\\ " not in raw
    line = next(row for row in raw.split("\n") if "sudo" in row and "-t" in row)
    assert line.endswith("\x1b[48;2;42;42;59m\x1b[K\x1b[0m"), repr(line)
    assert CSI.sub("", line) == " sudo sshd -t \\"                     # one leading blank, as before, and none after
    rows = [CSI.sub("", row) for row in raw.split("\n")]
    assert all(row == row.rstrip(" ") for row in rows), [row for row in rows if row != row.rstrip(" ")]


def test_a_code_block_has_an_empty_raised_row_above_and_below():
    rows = answered(CODE).split("\n")
    first = next(i for i, row in enumerate(rows) if "sudo" in row)
    assert rows[first - 1] == "\x1b[48;2;42;42;59m\x1b[K\x1b[0m" and rows[first + 2] == "\x1b[48;2;42;42;59m\x1b[K\x1b[0m"


def test_inline_code_is_tinted_on_its_own_characters_without_padding_and_not_orange():
    raw = answered("See `etc/ssh/sshd_config` now.\n")
    assert "\x1b[38;2;245;244;239;48;2;42;42;59metc/ssh/sshd_config\x1b[0m now." in raw
    assert "38;2;255;175;1m" not in raw and "38;2;255;130;4metc" not in raw


@pytest.mark.parametrize("width", [40, 80])
def test_while_an_answer_streams_its_code_lines_carry_no_blanks_either(width):
    console, out = terminal(width)
    renderer = Renderer(console, look=look("ember"), refresh_s=0)
    for piece in ("Run:\n\n```bash\nsudo sshd -t \\\n", "  && echo ok\n", "echo more\n"):
        renderer.feed({"type": "text_delta", "text": piece})
    console.width = width // 2                              # the window is made narrower while the answer streams
    renderer.feed({"type": "text_delta", "text": "echo after the resize\n"})
    live = out.getvalue()
    renderer.feed({"type": "text_delta", "text": "```\n\nDone.\n"})
    renderer.feed({"type": "done", "reason": "answer"})
    for raw in (live, out.getvalue()):
        assert "\\ " not in raw
        for row in re.split(r"\n|\r", raw):
            plain = CSI.sub("", row)
            assert plain == plain.rstrip(" "), repr(row)


def test_without_colour_a_code_block_is_plain_lines_with_one_leading_blank_and_no_escape_for_the_surface():
    for raw in (answered(CODE, colours=None), answered(CODE, theme="terminal", colours="standard")):
        assert "\x1b[K" not in raw and "48;" not in raw
        rows = [CSI.sub("", row) for row in raw.split("\n")]
        assert " sudo sshd -t \\" in rows and all(row == row.rstrip(" ") for row in rows)


def test_a_code_block_that_cannot_be_drawn_on_the_surface_is_drawn_as_the_stock_block(monkeypatch):
    monkeypatch.setattr("vigil.ui.render._Code._rows", lambda *a: 1 / 0)
    rows = [CSI.sub("", row) for row in answered(CODE).split("\n")]
    assert " sudo sshd -t \\" in [row.rstrip(" ") for row in rows] and any(row.startswith("Done.") for row in rows)


def test_code_printed_to_something_that_is_not_a_terminal_has_no_escape_sequences():
    out = io.StringIO()
    renderer = Renderer(Console(file=out, width=80), look=look("ember"))
    renderer.feed({"type": "text_delta", "text": CODE})
    renderer.feed({"type": "done", "reason": "answer"})
    assert "\x1b" not in out.getvalue() and " sudo sshd -t \\\n" in out.getvalue()


def test_a_heading_is_bold_in_the_text_colour_behind_an_ember_bar_and_bullets_are_ember():
    raw = answered("## What I changed\n\n- one\n- two\n")
    assert "\x1b[38;2;255;130;4m▌ \x1b[0m\x1b[1;38;2;245;244;239mWhat I changed" in raw
    assert "\x1b[38;2;255;130;4m • \x1b[0m" in raw


# ---- the status bar


def meter(share, theme="ember"):
    status = Status(model="m", effort="high", context_used=int(131_072 * share), context_max=131_072)
    pieces = toolbar(status, look(theme), 100, "/work/infra")
    return [(style, text) for style, text in pieces if text in ("▰", "▱")], "".join(text for _, text in pieces)


def test_the_context_meter_is_twelve_cells_that_go_from_deep_to_ember_to_core():
    empty, plain = meter(0)
    assert empty == [("class:border", "▱")] * 12 and "ctx ▱▱▱▱▱▱▱▱▱▱▱▱  0K/131K" in plain
    half, _ = meter(0.5)
    assert half == [("class:lo", "▰")] * 4 + [("class:accent", "▰")] * 2 + [("class:border", "▱")] * 6
    full, plain = meter(1.0)
    assert full == [("class:lo", "▰")] * 4 + [("class:accent", "▰")] * 4 + [("class:core", "▰")] * 4
    assert "·" not in plain


def test_the_status_bar_has_no_middle_dots_and_spaces_its_numbers():
    status = Status(model="m", effort="high", context_used=42_000, context_max=131_072, tok_per_s=93, first_token_s=0.4)
    plain = "".join(text for _, text in toolbar(status, look("ember"), 104, "/work/infra"))
    assert plain.endswith("ctx ▰▰▰▰▱▱▱▱▱▱▱▱  42K/131K   93 tok/s   first token 0.4 s") and len(plain) == 104


# ---- the header


def header(width, colour=True, theme="ember"):
    status = Status(model="qwen4-35b-a3b", effort="high", context_max=131_072)
    console = Console(record=True, width=width, file=io.StringIO(), force_terminal=True, color_system="truecolor")
    console.print(banner(look(theme), status, "/work/infra", "0.2.0", width=width, colour=colour))
    return console.export_text()


def test_the_header_draws_the_fire_beside_the_name_model_and_workspace():
    text = header(100)
    rows = text.split("\n")
    assert any("▀" in row or "▄" in row for row in rows)
    named = next(row for row in rows if "vigil" in row)
    assert re.search(r"[▀▄█] *vigil  0\.2\.0$", named.rstrip()), named
    assert "qwen4-35b-a3b   high   131K context" in text and "/work/infra   /help for commands" in text
    assert all(cell_len(row) <= 100 for row in rows)


def test_the_fire_is_the_logos_pixel_map():
    console, out = terminal(100)
    console.print(banner(look("ember"), Status(model="m", effort="high", context_max=131_072), "/w", "0.2.0",
                         width=100, colour=True))
    raw = out.getvalue()
    assert "38;2;250;80;15" in raw and "38;2;255;130;4" in raw and "48;2;255;208;106" in raw   # deep, ember, core


@pytest.mark.parametrize("width, colour", [(59, True), (40, True), (100, False)])
def test_the_header_has_no_fire_when_narrow_or_without_colour(width, colour):
    text = header(width, colour)
    assert not any(c in text for c in "▀▄█")
    assert "vigil" in text and "/help for commands" in text and "131K context" in text


def test_a_long_workspace_beside_the_fire_is_shortened_and_keeps_help_for_commands():
    status = Status(model="qwen4", effort="high", context_max=131_072)
    console = Console(record=True, width=64, file=io.StringIO())
    console.print(banner(look(), status, "/srv/" + "very-long-folder-name/" * 8 + "infra", "0.2.0", width=64, colour=True))
    text = console.export_text()
    assert "/help for commands" in text and "…" in text and all(cell_len(row) <= 64 for row in text.split("\n"))


# ---- every theme


@pytest.mark.parametrize("theme", THEMES)
def test_every_theme_draws_header_answer_approval_and_status_bar(theme):
    raw = CSI.sub("", answered("## Head\n\nSee `x`.\n\n- a\n\n```sh\nls -la\n```\n", theme=theme))
    assert "▌ Head" in raw and " ls -la\n" in raw
    assert "".join(t for _, t in toolbar(Status(context_used=1000, context_max=131_072), look(theme), 80, "/w"))
    assert asked(RUN_HOST, theme=theme)[0].startswith("╭─ needs your approval")
    assert "/help for commands" in header(100, theme=theme)
    look(theme).prompt.get_attrs_for_style_str("class:key class:core class:lo class:ink")


def test_the_terminal_theme_uses_only_the_terminals_own_colours_and_no_surface():
    raw = answered("## Head\n\nSee `x`.\n\n```sh\nls -la\n```\n", theme="terminal")
    console, out = terminal()
    approval.show(console, RUN_HOST, "/w", look("terminal"))
    console.print(banner(look("terminal"), Status(context_max=131_072), "/w", "0.2.0", width=80, colour=True))
    for text in (raw, out.getvalue()):
        assert "38;2;" not in text and "48;2;" not in text and "\x1b[K" not in text.replace("\r\x1b[2K", "")
