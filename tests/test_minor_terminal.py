"""The terminal program, minor items after the second hunt: Shift+Enter, Ctrl-C pressed many times, a record of a
stopped question, a slow shutdown, Ctrl-Z from outside, a dead terminal at the end, and the wording of a check that
could not run. Pseudo-terminal tests wait for a condition with a generous bound, never on time."""
import asyncio
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.keys import Keys

from tests.conftest import DOWN
from tests.ptyterm import PtyTerminal
from tests.test_hunt2_terminal import JOB, in_a_shell
from tests.test_stability_ui_input import (ControllingTerminal, _input_line_shown, call, environment, input_line,  # noqa: F401
                                           launch)
from vigil.ui.keys import ASK, KITTY_OFF, KITTY_ON, XTERM_OFF, XTERM_ON, Keyboard, KeyParser


def keys_of(*chunks: str, told=None) -> list:
    """What the input library makes of the bytes a terminal sends, chunk by chunk, after vigil's key parser."""
    presses = []
    parser = KeyParser(Vt100Parser(presses.append), told or (lambda kind: None))
    for chunk in chunks:
        parser.feed(chunk)
    parser.flush()
    return [(p.key, p.data) for p in presses]


def plain(text: str) -> list:
    """What the input library makes of the same keys sent in the terminal's plain (legacy) form."""
    presses = []
    parser = Vt100Parser(presses.append)
    parser.feed_and_flush(text)
    return [(p.key, p.data) for p in presses]


# ---- Shift+Enter: the kitty keyboard protocol (Alacritty, kitty, foot, WezTerm) and xterm's modifyOtherKeys (tmux)

def test_shift_enter_in_every_form_a_terminal_sends_is_a_new_line():
    new_line = plain("\x1b\r")                      # Alt-Enter: the input line's new line
    assert new_line == [(Keys.Escape, "\x1b"), (Keys.ControlM, "\r")]
    for sequence in ("\x1b[13;2u", "\x1b[27;2;13~", "\x1b[13;3u", "\x1b[27;3;13~", "\x1b[57414;2u"):
        assert keys_of(sequence) == new_line, sequence


def test_enter_and_ctrl_enter_still_send_the_request():
    for sequence in ("\r", "\x1b[13u", "\x1b[13;5u", "\x1b[27;5;13~", "\x1b[57414u"):
        assert keys_of(sequence) == plain("\r"), sequence


def test_the_keys_vigil_reads_arrive_as_they_did_in_the_plain_form():
    """With the kitty protocol's 'disambiguate' flag, Esc, Ctrl-C, Ctrl-D, Ctrl-J, Ctrl-Z, Alt-Enter and other keys
    come as CSI u sequences; tmux in mode 2 sends them as CSI 27 ~. Each must reach the input line, the question line
    and the key reader that stops an answer exactly as its plain form does."""
    same = {
        "\x1b[27u": "\x1b",                         # Esc
        "\x1b[99;5u": "\x03", "\x1b[27;5;99~": "\x03",      # Ctrl-C
        "\x1b[100;5u": "\x04", "\x1b[27;5;100~": "\x04",    # Ctrl-D
        "\x1b[106;5u": "\n", "\x1b[27;5;106~": "\n",        # Ctrl-J
        "\x1b[122;5u": "\x1a", "\x1b[27;5;122~": "\x1a",    # Ctrl-Z
        "\x1b[97;6u": "\x01", "\x1b[27;6;65~": "\x01",      # Ctrl-Shift-A
        "\x1b[120;3u": "\x1bx", "\x1b[27;3;120~": "\x1bx",  # Alt-x
        "\x1b[120;4u": "\x1bX",                     # Alt-Shift-x
        "\x1b[9;2u": "\x1b[Z", "\x1b[27;2;9~": "\x1b[Z",   # Shift-Tab
        "\x1b[127;3u": "\x1b\x7f", "\x1b[127;5u": "\x08",   # Alt-Backspace, Ctrl-Backspace
        "\x1b[32;5u": "\x00", "\x1b[91;5u": "\x1b", "\x1b[47;5u": "\x1f",
        "\x1b[57400u": "1", "\x1b[57413u": "+", "\x1b[57409u": ".",        # the number pad
        "\x1b[57417u": "\x1b[D", "\x1b[57417;5u": "\x1b[1;5D", "\x1b[57426u": "\x1b[3~",
        "\x1b[99;69u": "\x03", "\x1b[99;133u": "\x03",      # Caps Lock and Num Lock do not change a key
    }
    for sequence, legacy in same.items():
        assert keys_of(sequence) == plain(legacy), (sequence, legacy)


def test_ctrl_c_on_a_cyrillic_layout_is_ctrl_c():
    """The terminal names the key of the current layout and, as an alternate, the key of the standard layout."""
    assert keys_of("\x1b[1089::99;5u") == plain("\x03")         # Ctrl + с (where c is)
    assert keys_of("\x1b[1092::97;3u") == plain("\x1bф")        # Alt + ф
    assert keys_of("\x1b[49:33;4u") == plain("\x1b!")           # Alt + Shift + 1


def test_a_sequence_split_between_two_reads_is_one_key():
    assert keys_of("ab\x1b[13", ";2", "uc") == [*plain("ab"), *plain("\x1b\r"), *plain("c")]
    assert keys_of("\x1b", "[99;5u") == plain("\x03")


def test_a_lone_esc_is_still_esc():
    assert keys_of("\x1b") == plain("\x1b")


def test_key_releases_and_keys_without_a_plain_form_type_nothing():
    for sequence in ("\x1b[97;5:3u", "\x1b[57441;2u", "\x1b[57428u", "\x1b[1114112u"):
        assert keys_of(sequence) == [], sequence
    assert keys_of("a\x1b[57441;2ub") == plain("ab")


def test_other_sequences_pass_unchanged():
    for sequence in ("\x1b[A", "\x1b[1;5C", "\x1b[3~", "\x1b[15;2~", "\x1bOP", "\x1b[5;10R", "\x1bx", "\x1b[Z", "é"):
        assert keys_of(sequence) == plain(sequence), sequence


def test_pasted_text_is_left_exactly_as_it_was():
    paste = "\x1b[200~line one\x1b[13;2u\x1b[99;5u\rline two\x1b[201~"
    assert keys_of(paste) == plain(paste)
    assert keys_of(paste[:14], paste[14:30], paste[30:-3], paste[-3:], "\x1b[13;2u") == [*plain(paste), *plain("\x1b\r")]


def test_the_terminals_answers_are_taken_and_never_typed():
    told = []
    assert keys_of("a\x1b[?0u", "b\x1b[?62;22c", told=told.append) == plain("ab")
    assert told == ["kitty", "device"]
    told.clear()
    assert keys_of("\x1b[?1;2", ";4c", told=told.append) == []
    assert told == ["device"]


def test_the_kitty_request_goes_only_to_a_terminal_that_answered_and_is_taken_back_once():
    sent = []
    keyboard = Keyboard(sent.append, wanted=True, tmux=False)
    keyboard.start()
    assert sent == [ASK]                            # a terminal that does not know the protocol gets only questions
    keyboard.told("kitty")
    assert sent[-1] == KITTY_ON
    keyboard.pause()                                # Ctrl-Z
    keyboard.pause()
    assert sent[2:] == [KITTY_OFF]                  # popped once: a second pop would take the shell's own entry
    keyboard.resume()                               # fg
    assert sent[-1] == KITTY_ON
    keyboard.pause()                                # the end
    keyboard.told("kitty")                          # an answer that comes late changes nothing
    assert sent[-1] == KITTY_OFF and sent.count(KITTY_ON) == 2


def test_inside_tmux_modify_other_keys_is_asked_for_and_reset():
    sent = []
    keyboard = Keyboard(sent.append, wanted=True, tmux=True)
    keyboard.start()
    keyboard.pause()
    assert sent == [ASK, XTERM_ON, XTERM_OFF]


def test_with_the_setting_off_nothing_is_sent():
    sent = []
    keyboard = Keyboard(sent.append, wanted=False, tmux=True)
    keyboard.start()
    keyboard.told("kitty")
    keyboard.pause()
    keyboard.resume()
    assert sent == [] and keyboard.answer_due() == 0



# ---- the same keys through a pseudo-terminal that knows the kitty protocol, as Alacritty 0.16 does

class KittyTerminal(ControllingTerminal):
    """A terminal window that knows the kitty keyboard protocol: it answers the question for its flags and keeps the
    stack of flags the program pushes and pops (as Alacritty does), and it knows modifyOtherKeys (as xterm does).
    `flags` is what the keyboard sends now; tests type the bytes such a terminal sends for each key."""
    _SEQ = re.compile(r"\x1b\[([<>=?])([\d;]*)([um])")

    def __init__(self, *args, **kwargs):
        self.stack: list[int] = []
        self.pushes = 0
        self.modify_other_keys = 0
        self.flags_in_the_shell = None
        self._carry = ""
        super().__init__(*args, **kwargs)

    @property
    def flags(self) -> int:
        return self.stack[-1] if self.stack else 0

    def _understood(self, text):
        text, self._carry = self._carry + text, ""
        if (cut := re.search(r"\x1b(\[[<>=?]?[\d;]*)?\Z", text)) is not None:
            text, self._carry = text[:cut.start()], text[cut.start():]
        shown, at = [], 0
        for found in self._SEQ.finditer(text):
            shown += [self._plain(text[at:found.start()]), self._take(found)]
            at = found.end()
        return "".join([*shown, self._plain(text[at:])])

    def _plain(self, text):
        if "STOPPED-" in text:                      # what the keyboard sent while the shell had the terminal
            self.flags_in_the_shell = self.flags
        return text

    def _take(self, found):
        kind, params, final = found.groups()
        values = [int(v) if v else 0 for v in params.split(";")] if params else []
        if final == "u" and kind == "?":
            os.write(self._master, f"\x1b[?{self.flags}u".encode())
        elif final == "u" and kind == ">":
            self.stack.append(values[0] if values else 0)
            self.pushes += 1
        elif final == "u" and kind == "<":
            del self.stack[len(self.stack) - min(len(self.stack), values[0] if values and values[0] else 1):]
        elif final == "m" and kind == ">" and values and values[0] == 4:
            self.modify_other_keys = values[1] if len(values) > 1 else 0
        else:
            return found.group()
        return ""


def kitty(tmp_path, url, *extra, shell=False, env=None):
    (tmp_path / "ws").mkdir(exist_ok=True)
    vigil = [sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}",
             "--set", f"embed_url={DOWN}", *extra]
    argv = ["bash", "--norc", "--noprofile", "-c", JOB, "job", *vigil] if shell else vigil
    return KittyTerminal(argv, env or environment(tmp_path), str(tmp_path))


async def until(condition, what, timeout=30.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"not reached: {what}")


async def test_in_a_kitty_terminal_shift_enter_makes_a_new_line_and_the_input_line_keys_still_work(mock_server, tmp_path):
    srv = await mock_server([{"content": "answered"}, {"content": "pasted"}])
    term = kitty(tmp_path, srv.url)
    try:
        await input_line(term)
        await until(lambda: term.flags == 5, "the keyboard flags were pushed")
        term.send("one\x1b[13;2utwo\x1b[13;3uthree\x1b[106;5ufour\x1b[27;2;13~five\r")    # Shift, Alt, Ctrl-J
        await term.wait_for("answered", timeout=30)
        assert srv.requests[0]["messages"][-1]["content"] == "one\ntwo\nthree\nfour\nfive"
        await input_line(term)
        term.send("\x1b[200~pasted one\rpasted two\x1b[201~\r")         # a paste is the same as before
        await term.wait_for("pasted two", timeout=30)
        await input_line(term)
        term.send("typed\x1b[99;5u")                                    # Ctrl-C empties the line
        term.send("\x1b[99;5u")                                         # and on an empty line it is the first half
        await term.wait_for("press Ctrl-C again")
        term.send("\x1b[99;5u")
        assert await term.wait_exit() == 0
        assert srv.requests[1]["messages"][-1]["content"] == "pasted one\npasted two"
        assert term.flags == 0 and term.pushes == 1, "the terminal was left with the kitty flags on"
        assert "[99;5u" not in term.text() and "13;2u" not in term.text(), term.text()
    finally:
        term.close()


async def test_in_a_kitty_terminal_esc_and_ctrl_c_stop_an_answer_and_a_question_and_ctrl_d_leaves(mock_server, tmp_path):
    srv = await mock_server([{"content": "late", "delay": 120}, {"content": "late", "delay": 120},
                             call("run_host", command="echo x > host.txt"), call("run_host", command="echo x > host.txt")])
    term = kitty(tmp_path, srv.url)
    try:
        for n, key in enumerate(("\x1b[27u", "\x1b[99;5u")):            # Esc, Ctrl-C while the answer waits
            await input_line(term)
            term.send(f"question {n}\r")
            await until(lambda: len(srv.requests) > n, "the request reached the server")
            term.send(key)
            await until(lambda: term.text().count("cancelled") > n, "the answer was stopped")
        for n, key in enumerate(("\x1b[99;5u", "\x1b[27u")):            # Ctrl-C, Esc at an approval question
            await input_line(term)
            term.send(f"on the host {n}\r")
            await until(lambda: term.text().count("y = yes") > n, "the question was asked")
            term.send(key)
            await until(lambda: term.text().count("/retry asks again") > n, "the question was stopped")
        assert not (tmp_path / "ws" / "host.txt").exists()
        await input_line(term)
        term.send("\x1b[100;5u")                                         # Ctrl-D on an empty line leaves
        assert await term.wait_exit() == 0
        assert term.flags == 0
    finally:
        term.close()


async def test_in_a_kitty_terminal_ctrl_z_hands_the_shell_a_plain_keyboard_and_fg_asks_again(mock_server, tmp_path):
    srv = await mock_server([{"content": "answered"}])
    term = kitty(tmp_path, srv.url, shell=True)
    try:
        await input_line(term)
        await until(lambda: term.flags == 5, "the keyboard flags were pushed")
        term.send("\x1b[122;5u")                                         # Ctrl-Z
        await term.wait_for("STOPPED-148")
        assert term.flags_in_the_shell == 0, "the shell got the keyboard in the kitty mode"
        await input_line(term)                                           # fg
        await until(lambda: term.flags == 5, "the keyboard flags were pushed again after fg")
        term.send("a\x1b[13;2ub\r")
        await term.wait_for("answered", timeout=30)
        assert srv.requests[0]["messages"][-1]["content"] == "a\nb"
        await input_line(term)
        term.send("/quit\r")
        await term.wait_for("ENDED-0")
        assert term.flags == 0 and term.stack == []
    finally:
        term.close()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
async def test_in_a_kitty_terminal_a_signal_that_ends_vigil_gives_the_keyboard_back(mock_server, tmp_path, sig):
    srv = await mock_server([])
    term = kitty(tmp_path, srv.url)
    try:
        await input_line(term)
        await until(lambda: term.flags == 5, "the keyboard flags were pushed")
        os.kill(term.process.pid, sig)
        await term.wait_exit(30)
        assert term.flags == 0 and "Traceback" not in term.raw
    finally:
        term.close()


FAILING = """
import asyncio, sys
import vigil
from vigil.ui import app

async def failing(self, *args):
    while not self._keyboard._pushed:                # an internal error once the keyboard reports Shift+Enter
        self._read_typed_keys()                     # the terminal's answer comes in with the keys
        await asyncio.sleep(0.05)
    raise RuntimeError("an internal error")

app.App._session = failing
sys.argv[0] = "vigil"
vigil.main()
"""


async def test_an_internal_error_that_ends_vigil_gives_the_keyboard_back(mock_server, tmp_path):
    srv = await mock_server([])
    (tmp_path / "ws").mkdir()
    term = KittyTerminal([sys.executable, "-c", FAILING, "--workspace", str(tmp_path / "ws"), "--set", f"base_url={srv.url}",
                          "--set", f"embed_url={DOWN}"], environment(tmp_path), str(tmp_path))
    try:
        assert await term.wait_exit(30) == 1
        assert "an internal error" in term.text() and "Traceback" not in term.raw, term.text()
        assert term.pushes == 1 and term.flags == 0
    finally:
        term.close()


async def test_a_terminal_that_does_not_know_the_protocol_is_only_asked_and_shows_nothing(mock_server, tmp_path, launch):
    srv = await mock_server([{"content": "answered"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("one\x1b\rtwo\r")                                          # Alt-Enter is the new line there
    await term.wait_for("answered", timeout=30)
    assert srv.requests[0]["messages"][-1]["content"] == "one\ntwo"
    await input_line(term)
    term.send("/quit\r")
    await term.wait_exit()
    assert "\x1b[?u" in term.raw and "\x1b[>5u" not in term.raw and "\x1b[>4;1m" not in term.raw
    assert "?u" not in term.text() and "62;22c" not in term.text()


async def test_with_shift_enter_off_the_terminal_is_not_even_asked(mock_server, tmp_path):
    srv = await mock_server([])
    term = kitty(tmp_path, srv.url, "--set", "shift_enter=false")
    try:
        await input_line(term)
        term.send("/quit\r")
        await term.wait_exit()
        assert "\x1b[?u" not in term.raw and term.pushes == 0
    finally:
        term.close()


class TmuxWindow(PtyTerminal):
    """The terminal window tmux runs in; the screen model does not know tmux's own status questions (CSI ? n)."""

    def _understood(self, text):
        return re.sub(r"\x1b\[\?[\d;]*n", "", text)


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
async def test_inside_tmux_shift_enter_makes_a_new_line_and_tmux_is_put_back(mock_server, tmp_path):
    """tmux (extended-keys on) between the terminal window and vigil: the window reports Shift+Enter (here as CSI u),
    tmux passes it on in xterm's form because vigil asked for modifyOtherKeys, and vigil resets that at the end."""
    srv = await mock_server([{"content": "answered"}])
    conf = tmp_path / "tmux.conf"
    conf.write_text("set -s extended-keys on\nset -g status off\nset -g remain-on-exit on\n")
    sock = f"vigil-test-{os.getpid()}-{id(conf)}"
    tmux = ["tmux", "-L", sock, "-f", str(conf)]
    (tmp_path / "ws").mkdir(exist_ok=True)
    env = environment(tmp_path)
    env.pop("TMUX", None)
    term = TmuxWindow([*tmux, "new-session", sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"),
                        "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}"], env, str(tmp_path))

    def mode() -> str:
        return subprocess.run([*tmux, "display", "-p", "#{pane_key_mode}"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    async def shown():                              # tmux answers vigil's cursor questions itself: the screen tells
        await until(lambda: _input_line_shown(term.text()), "the input line is shown", timeout=40)
    try:
        await shown()
        assert mode() == "Ext 1"
        term.send("a\x1b[13;2ub\r")
        await term.wait_for("answered", timeout=30)
        assert srv.requests[0]["messages"][-1]["content"] == "a\nb"
        await shown()                               # the input line that took the request was gone with the answer
        term.send("/quit\r")
        await until(lambda: "Pane is dead" in term.text(), "vigil ended in its pane")
        assert mode() == "VT10x"
    finally:
        subprocess.run([*tmux, "kill-server"], capture_output=True, timeout=10)
        term.close()


def test_the_shift_enter_setting_is_on_by_default_and_takes_only_true_or_false(tmp_path):
    from vigil.config import Config, parse_overrides
    assert Config.load(None, workspace=tmp_path).shift_enter is True
    assert Config.load(None, workspace=tmp_path, **parse_overrides(["shift_enter=false"])).shift_enter is False
    (tmp_path / "c.toml").write_text('shift_enter = "no"\n')
    with pytest.raises(ValueError, match="shift_enter must be true or false"):
        Config.load(tmp_path / "c.toml", workspace=tmp_path)


# ---- a stop sent from outside (kill -TSTP)

def job_of(term) -> int:
    """The pid of vigil, the job the shell in the terminal started."""
    children = Path(f"/proc/{term.process.pid}/task/{term.process.pid}/children").read_text().split()
    assert len(children) == 1, children
    return int(children[0])


async def test_after_kill_tstp_and_fg_the_input_line_is_drawn_below_what_the_shell_wrote(mock_server, tmp_path):
    srv = await mock_server([{"content": "answered"}])
    term = in_a_shell(tmp_path, srv.url)
    try:
        await input_line(term)
        os.kill(job_of(term), signal.SIGTSTP)
        await term.wait_for("STOPPED-148")
        await input_line(term)                                           # fg
        after = term.text().split("STOPPED-148")[-1]
        assert "MODE icanon" in after and '"$@"' in after, term.text()   # the shell's lines, and fg's echo of the job
        assert after.count("qwen4 · high") == 1, term.text()
        term.send("hello\r")
        await term.wait_for("answered", timeout=30)
    finally:
        term.close()


async def test_in_a_kitty_terminal_kill_tstp_hands_the_shell_a_plain_keyboard(mock_server, tmp_path):
    srv = await mock_server([])
    term = kitty(tmp_path, srv.url, shell=True)
    try:
        await input_line(term)
        await until(lambda: term.flags == 5, "the keyboard flags were pushed")
        os.kill(job_of(term), signal.SIGTSTP)
        await term.wait_for("STOPPED-148")
        assert term.flags_in_the_shell == 0, "the shell got the keyboard in the kitty mode"
        await input_line(term)
        await until(lambda: term.flags == 5, "the keyboard flags were pushed again after fg")
    finally:
        term.close()


def test_help_names_the_keys_for_a_new_line():
    from vigil.ui.commands import HELP
    assert "Shift+Enter starts a new line" in HELP and "Alt-Enter and Ctrl-J" in HELP


# ---- Ctrl-C pressed several times to stop an answer

async def test_ctrl_c_mashed_to_stop_an_answer_does_not_end_vigil(mock_server, tmp_path, launch):
    """Three presses about 150 ms apart: the first stops the answer, the next ones come while the input line comes
    back. They must not count as the double Ctrl-C that leaves; that rule holds again after the calm period."""
    from vigil.ui.app import CALM
    srv = await mock_server([{"content": "late", "delay": 120}, {"content": "still here"}])
    term = launch(srv.url)
    await input_line(term)
    term.send("a long question\r")
    await until(lambda: len(srv.requests) == 1, "the request reached the server")
    for _ in range(3):                              # the keys of a hurried engineer: timed, not waited for
        term.send("\x03")
        await asyncio.sleep(0.15)
    await term.wait_for("cancelled", timeout=30)
    await input_line(term)
    assert term.process.poll() is None, term.text()
    term.send("next\r")
    await term.wait_for("still here", timeout=30)
    await input_line(term)
    await asyncio.sleep(CALM)                       # the rule itself is about time
    term.send("\x03")
    await term.wait_for("press Ctrl-C again")
    term.send("\x03")
    assert await term.wait_exit() == 0


# ---- the session log keeps a stopped question

async def test_a_stopped_approval_question_is_written_to_the_session_log(mock_server, tmp_path, launch):
    import json
    srv = await mock_server([call("run_host", command="echo x > host.txt")])
    term = launch(srv.url)
    await input_line(term)
    term.send("do it on the host\r")
    await term.wait_for("y = yes")
    term.send("\x1b")
    await term.wait_for("/retry asks again", timeout=30)
    await input_line(term)
    log = next((tmp_path / "state" / "sessions").glob("*.jsonl"))
    records = [json.loads(line) for line in log.read_text().splitlines()]
    asked = [r for r in records if r["type"] == "approval_request"]
    assert records[-1]["type"] == "done" and records[-1]["reason"] == "cancelled", records[-3:]
    assert records[-1]["at"] == "approval" and records[-1]["ids"] == [r["id"] for r in asked]


# ---- a slow end: the space the database gives back at close

SLOW_CLOSE = """
import pathlib, sys
import vigil
from vigil import session

session.FREE_PAGES = -1                             # every close gives space back
session.GIVE_BACK = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
session.GIVE_BACK_SECONDS = float(sys.argv.pop(1))  # a statement that runs until it is cut, like a VACUUM of a big file
marker = pathlib.Path(sys.argv.pop(1))
given_back = session._give_back

async def marked(*args):
    marker.touch()
    return await given_back(*args)

session._give_back = marked
sys.argv[0] = "vigil"
vigil.main()
"""


def slow_close(tmp_path, url, seconds):
    (tmp_path / "ws").mkdir(exist_ok=True)
    return ControllingTerminal([sys.executable, "-c", SLOW_CLOSE, str(seconds), str(tmp_path / "closing"),
                                "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", "--set",
                                f"embed_url={DOWN}"], environment(tmp_path), str(tmp_path))


def database_is_whole(tmp_path) -> bool:
    import sqlite3
    with sqlite3.connect(tmp_path / "state" / "checkpoints.sqlite") as db:
        return db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


async def test_ctrl_c_while_vigil_ends_cuts_the_slow_close_short(mock_server, tmp_path):
    srv = await mock_server([])
    term = slow_close(tmp_path, srv.url, 600)
    try:
        await input_line(term)
        term.send("/quit\r")
        await until(lambda: (tmp_path / "closing").exists(), "the database began to give space back")
        term.send("\x03")
        assert await term.wait_exit(30) == 0
        assert "Traceback" not in term.raw and database_is_whole(tmp_path)
    finally:
        term.close()


async def test_a_slow_close_ends_by_itself_after_its_bound(mock_server, tmp_path):
    srv = await mock_server([])
    term = slow_close(tmp_path, srv.url, 1)
    try:
        await input_line(term)
        term.send("/quit\r")
        await until(lambda: (tmp_path / "closing").exists(), "the database began to give space back")
        assert await term.wait_exit(30) == 0
        assert database_is_whole(tmp_path)
    finally:
        term.close()


async def test_sigterm_while_vigil_ends_cuts_the_slow_close_short(mock_server, tmp_path):
    srv = await mock_server([])
    term = slow_close(tmp_path, srv.url, 600)
    try:
        await input_line(term)
        term.send("/quit\r")
        await until(lambda: (tmp_path / "closing").exists(), "the database began to give space back")
        os.kill(term.process.pid, signal.SIGTERM)
        await term.wait_exit(30)
        assert "Traceback" not in term.raw and database_is_whole(tmp_path)
    finally:
        term.close()


# ---- a terminal that has gone at the end

@pytest.mark.parametrize("command", [["--help"], ["skills"]])
def test_output_to_a_terminal_that_has_gone_ends_without_a_traceback(tmp_path, command):
    import pty
    master, slave = pty.openpty()
    os.close(master)                                # the window was closed: writing to the terminal gives EIO
    with open(tmp_path / "err", "w") as err:
        done = subprocess.run([sys.executable, "-m", "vigil", *command], stdin=slave, stdout=slave, stderr=err,
                              env=environment(tmp_path), cwd=tmp_path, timeout=60)
    os.close(slave)
    told = (tmp_path / "err").read_text()
    assert "Traceback" not in told and "Exception ignored" not in told, told
    assert done.returncode == 0


# ---- a requirement check that could not run

async def test_a_requirement_check_whose_request_failed_says_it_could_not_run(mock_server, tmp_path):
    import io
    from rich.console import Console
    from tests.test_checks import go, requirements
    from vigil.ui.render import Renderer
    _, _, events = await go(mock_server, tmp_path, [{"status": 500, "error": "server error"}, {"content": "v1"}],
                            requirements)
    failed = [e for e in events if e["type"] == "check"]
    assert failed and failed[-1].get("failed") is True, events
    console = Console(record=True, width=120, file=io.StringIO())
    Renderer(console).feed(failed[-1])
    shown = console.export_text()
    assert "could not run" in shown and "verdict" not in shown, shown


def test_a_grader_reply_that_cannot_be_read_still_says_so():
    import io
    from rich.console import Console
    from vigil.ui.render import Renderer
    console = Console(record=True, width=120, file=io.StringIO())
    Renderer(console).feed({"type": "check", "kind": "requirements", "total": 2, "unmet": None})
    assert "no readable verdict" in console.export_text()


# ---- the tests' own wait for the input line

@pytest.mark.parametrize("helper", ["test_app", "test_stability_ui_input"])
async def test_the_wait_for_the_input_line_does_not_take_the_one_that_is_still_on_the_screen(mock_server, launch, helper):
    """Right after a line was typed, the input line that takes it can still be on the screen. A helper that returned
    then let the test type while the program was not reading yet, and the program drops such keys by design."""
    import importlib
    wait = importlib.import_module(f"tests.{helper}").input_line
    srv = await mock_server([])
    term = launch(srv.url)
    await wait(term)
    term.send("/help\r")
    await wait(term)
    assert "/effort off|high|xhigh" in term.text(), term.text()       # the program took the line before it came back
