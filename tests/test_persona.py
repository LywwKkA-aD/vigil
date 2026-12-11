"""The watch-fire, vigil's own character. In the interface it greets and takes its leave, which the model never
sees. As the model's voice it is one section of the system prompt, there only when the settings ask for it: the
default prompt is the measured one and stays as it is."""
import io
import os
import sys

import pytest
from rich.cells import cell_len
from rich.console import Console

from tests.ptyterm import PtyTerminal
from tests.test_session import collect, config
from vigil.config import Config
from vigil.frame import make_frame
from vigil.persona import VOICE, greeting, parting
from vigil.prompts import system_prompt
from vigil.sandbox import sandbox_available
from vigil.session import Session
from vigil.ui.render import Status, banner
from vigil.ui.theme import look

needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def prompt_with(tmp_path, **settings) -> str:
    cfg = Config.load(None, workspace=tmp_path, instructions="off", skills="builtin", state_dir=tmp_path / "s",
                      data_dir=tmp_path / "d", **settings)
    return system_prompt(tmp_path, make_frame(cfg))


def test_the_greeting_follows_the_hour_and_knows_a_session_that_goes_on():
    lines = {hour: greeting(hour, False) for hour in range(24)}
    assert lines[23] == lines[0] == lines[4] and "Night watch" in lines[23]
    assert len({lines[3], lines[8], lines[14], lines[20]}) == 4
    assert greeting(3, True) == greeting(14, True) and "Still burning" in greeting(14, True)
    for line in (*lines.values(), greeting(9, True), parting(True), parting(False)):
        assert line and "\n" not in line and cell_len(line) <= 60 and line.isascii()
    assert "vigil -c" in parting(True) and "vigil -c" not in parting(False)


def test_by_default_the_models_prompt_is_the_one_without_a_character(tmp_path):
    assert prompt_with(tmp_path) == prompt_with(tmp_path, persona="off") == prompt_with(tmp_path, persona="ui")
    assert "watch-fire" not in prompt_with(tmp_path)


def test_persona_full_adds_the_voice_after_the_rules_and_changes_nothing_else(tmp_path):
    plain, full = prompt_with(tmp_path, persona="off"), prompt_with(tmp_path, persona="full")
    assert full == plain + "\n" + VOICE.strip() + "\n"
    assert prompt_with(tmp_path, persona="full", prompt="v1").endswith("\n" + VOICE.strip() + "\n")


def test_the_voice_stays_out_of_files_and_fixed_formats_and_is_short():
    assert VOICE.startswith("Voice\n") and len(VOICE.split()) <= 150
    for word in ("files", "commands", "JSON", "never changes a fact", "one short remark"):
        assert word in VOICE, word


def test_a_persona_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(ValueError, match="persona must be one of off, ui, full"):
        Config.load(None, workspace=tmp_path, persona="calcifer")


def header(width, colour=True, **more):
    console = Console(record=True, width=width, file=io.StringIO(), force_terminal=True, color_system="truecolor")
    console.print(banner(look("ember"), Status(model="qwen4-35b-a3b", effort="high", context_max=131_072), "/work/infra", "0.3.3",
                         width=width, colour=colour, **more))
    return console.export_text().split("\n")


def test_the_header_carries_the_greeting_in_the_row_under_the_workspace():
    rows = header(100, greeting="Night watch. The fire is lit.")
    said = next(i for i, row in enumerate(rows) if "Night watch. The fire is lit." in row)
    assert "/work/infra" in rows[said - 1] and ("▀" in rows[said] or "▄" in rows[said] or "█" in rows[said])
    assert len(rows) == len(header(100)) and not any("fire is lit" in row for row in header(100))
    assert all(cell_len(row) <= 64 for row in header(64, greeting="Morning. The fire kept through the night. " * 3))


def test_without_the_drawn_fire_the_greeting_is_one_more_line():
    plain, greeted = header(100, colour=False), header(100, colour=False, greeting="Night watch. The fire is lit.")
    assert greeted[:3] == plain[:3] and greeted[3] == "Night watch. The fire is lit."


@needs_sandbox
async def test_a_session_with_persona_full_sends_the_voice_and_one_without_does_not(mock_server, tmp_path):
    srv = await mock_server([{"content": "hello"}, {"content": "hello"}])
    for persona in ("ui", "full"):
        async with Session.open(config(tmp_path, srv.url, persona=persona)) as s:
            await collect(s.send("hi"))
    plain, voiced = (request["messages"][0]["content"] for request in srv.requests)
    assert "Voice\n" not in plain and VOICE.strip() in voiced


def start(tmp_path, url, *extra):
    (tmp_path / "ws").mkdir(exist_ok=True)
    env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "TERM": "xterm-256color"}
    env.pop("NO_COLOR", None)
    return PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", *extra],
                       env, str(tmp_path))


@needs_sandbox
async def test_the_program_greets_at_the_start_and_takes_its_leave(mock_server, tmp_path):
    srv = await mock_server([])
    term = start(tmp_path, srv.url)
    try:
        await term.wait_for("0K/131K")
        assert "fire" in term.text().lower()
        term.send("/exit\r")
        assert await term.wait_exit() == 0
        assert "Banking the fire." in term.text()
    finally:
        term.close()


@needs_sandbox
async def test_with_persona_off_the_program_says_neither(mock_server, tmp_path):
    srv = await mock_server([])
    term = start(tmp_path, srv.url, "--set", "persona=off")
    try:
        await term.wait_for("0K/131K")
        term.send("/exit\r")
        assert await term.wait_exit() == 0
        assert "fire" not in term.text().lower()
    finally:
        term.close()


@needs_sandbox
async def test_asked_to_continue_with_no_earlier_session_the_greeting_is_the_one_of_a_new_session(mock_server, tmp_path):
    srv = await mock_server([])
    term = start(tmp_path, srv.url, "-c")
    try:
        await term.wait_for("0K/131K")
        assert "Still burning" not in term.text() and "fire" in term.text().lower()
        term.send("/exit\r")
        assert await term.wait_exit() == 0
    finally:
        term.close()
