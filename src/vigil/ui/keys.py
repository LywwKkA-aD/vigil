"""Shift+Enter. A terminal in its plain mode sends the same byte for Enter and Shift+Enter, so vigil asks the terminal
to report keys with their modifiers: the kitty keyboard protocol (Alacritty, kitty, foot, WezTerm, Ghostty), asked
for only when the terminal says it knows it, and xterm's modifyOtherKeys inside tmux. Keys that then arrive in the
new forms are turned back into their plain form before the input library reads them, so Esc, Ctrl-C, Ctrl-D, Ctrl-Z,
Alt-Enter and every other key reach the input line, the question line and the key reader that stops an answer as
they always did; only Shift+Enter becomes a new line (sent on as Alt-Enter, the input line's new line).

Plain-mode references: the kitty protocol https://sw.kovidgoyal.net/kitty/keyboard-protocol/ (CSI code[:shifted
[:base]] ; modifiers[:event] u), and xterm's modifyOtherKeys with formatOtherKeys 0 (CSI 27 ; modifiers ; code ~)."""
import os
import re
import time
from collections.abc import Callable

ASK = "\x1b[?u\x1b[c"           # which kitty flags are on (only a terminal that knows the protocol answers), then the
                                # device attributes, which every terminal answers: after that answer, no other comes
KITTY_ON = "\x1b[>5u"           # push: disambiguate escape codes (1) and report the standard-layout key (4)
KITTY_OFF = "\x1b[<u"           # pop: the terminal is as it was before
XTERM_ON = "\x1b[>4;1m"         # modifyOtherKeys 1: only keys without a plain form of their own change (tmux, xterm)
XTERM_OFF = "\x1b[>4m"          # modifyOtherKeys back to the terminal's own setting
NEW_LINE = "\x1b\r"             # what Shift+Enter becomes: Alt-Enter
ANSWER_WAIT = 1.0               # seconds after the question within which the terminal's answer can still come

_CSI = re.compile(r"\x1b\[([\x30-\x3f]*)([\x20-\x2f]*)([\x40-\x7e])")
_CSI_START = re.compile(r"\x1b(\[[\x30-\x3f]*[\x20-\x2f]*)?\Z")
_KITTY_KEY = re.compile(r"(\d+)(?::(\d*))?(?::(\d+))?(?:;(\d*)(?::(\d+))?)?(?:;[\d:]*)?")
_XTERM_KEY = re.compile(r"27;(\d+);(\d+)")
_PASTE_START, _PASTE_END = "\x1b[200~", "\x1b[201~"

_SHIFT, _ALT, _CTRL = 1, 2, 4
_ENTER, _TAB, _BACKSPACE, _ESC = 13, 9, 127, 27
_PAD = {57399 + n: str(n) for n in range(10)} | {
    57409: ".", 57410: "/", 57411: "*", 57412: "-", 57413: "+", 57415: "=", 57416: ","}
_PAD_MOVES = {57417: "D", 57418: "C", 57419: "A", 57420: "B", 57423: "H", 57424: "F",       # CSI 1 ; m <letter>
              57421: 5, 57422: 6, 57425: 2, 57426: 3}                                       # CSI <n> ; m ~
_PAD_ENTER = 57414
_CTRL_CHARS = {" ": "\x00", "@": "\x00", "2": "\x00", "[": "\x1b", "3": "\x1b", "\\": "\x1c", "4": "\x1c",
               "]": "\x1d", "5": "\x1d", "^": "\x1e", "~": "\x1e", "6": "\x1e", "_": "\x1f", "/": "\x1f", "7": "\x1f",
               "?": "\x7f", "8": "\x7f"}


def plain(code: int, mods: int, shifted: int | None = None, base: int | None = None) -> str:
    """The plain form of a key that a terminal reported with its modifiers; '' for a key that has none."""
    m = max(mods - 1, 0)
    alt = "\x1b" if m & _ALT else ""
    if code in (_ENTER, _PAD_ENTER):
        return NEW_LINE if m & (_SHIFT | _ALT) else "\r"
    if code == _TAB:
        return alt + ("\x1b[Z" if m & _SHIFT else "\t")
    if code == _BACKSPACE:
        return alt + ("\x08" if m & _CTRL else "\x7f")
    if code == _ESC:
        return alt + "\x1b"
    if code in _PAD_MOVES:
        move, extra = _PAD_MOVES[code], m & (_SHIFT | _ALT | _CTRL)
        if isinstance(move, int):
            return f"\x1b[{move};{extra + 1}~" if extra else f"\x1b[{move}~"
        return f"\x1b[1;{extra + 1}{move}" if extra else f"\x1b[{move}"
    if code in _PAD:
        text = _PAD[code]
    elif 32 <= code < 0xE000 or 0xF900 <= code <= 0x10FFFF:       # not a control, a surrogate or a private-use key
        text = chr(code)
    else:
        return ""
    if m & _CTRL:
        key = text if text.isascii() or base is None else chr(base)
        lower = key.lower()
        if "a" <= lower <= "z":
            return alt + chr(ord(lower) - 96)
        return alt + _CTRL_CHARS.get(key, key)
    if m & _SHIFT:
        text = chr(shifted) if shifted else text.upper()
    return alt + text


class KeyParser:
    """Sits in front of the input library's parser: turns keys reported in the kitty or xterm form into their plain
    form, takes the terminal's answers to vigil's questions (told("kitty"), told("device")) so they are never typed,
    and leaves pasted text exactly as it was."""

    def __init__(self, parser, told: Callable[[str], None]) -> None:
        self._parser = parser
        self._told = told
        self._pending = ""          # the start of a sequence whose end has not come yet
        self._paste = False
        self._tail = ""             # the end of the pasted text so far, to find the end mark split between reads

    def feed(self, data: str) -> None:
        self._parser.feed(self._plain(self._pending + data))

    def flush(self) -> None:
        """Nothing more came: what was held back goes on as it is (a lone Esc is Esc)."""
        pending, self._pending = self._pending, ""
        if pending:
            self._parser.feed(pending)
        self._parser.flush()

    def feed_and_flush(self, data: str) -> None:
        self.feed(data)
        self.flush()

    def reset(self, request: bool = False) -> None:
        self._pending, self._paste, self._tail = "", False, ""
        self._parser.reset(request)

    def _plain(self, data: str) -> str:
        self._pending = ""
        out: list[str] = []
        i = 0
        while i < len(data):
            if self._paste:
                seen = self._tail + data[i:]
                end = seen.find(_PASTE_END)
                if end < 0:
                    out.append(data[i:])
                    self._tail = seen[-(len(_PASTE_END) - 1):]
                    break
                stop = i + end + len(_PASTE_END) - len(self._tail)
                out.append(data[i:stop])
                self._paste, self._tail, i = False, "", stop
                continue
            esc = data.find("\x1b", i)
            if esc < 0:
                out.append(data[i:])
                break
            out.append(data[i:esc])
            found = _CSI.match(data, esc)
            if found is None:
                if _CSI_START.match(data, esc):         # it may go on in the next read
                    self._pending = data[esc:]
                    break
                out.append("\x1b")
                i = esc + 1
                continue
            out.append(self._key(*found.groups(), found.group()))
            i = found.end()
        return "".join(out)

    def _key(self, params: str, middle: str, final: str, whole: str) -> str:
        if middle:
            return whole
        if final == "u" and (key := _KITTY_KEY.fullmatch(params)):
            code, shifted, base, mods, event = key.groups()
            if event == "3":                            # a key let go: only asked for with flags vigil does not use
                return ""
            return plain(int(code), int(mods or 1), int(shifted) if shifted else None, int(base) if base else None)
        if final == "~" and (key := _XTERM_KEY.fullmatch(params)):
            return plain(int(key.group(2)), int(key.group(1)))
        if final == "u" and re.fullmatch(r"\?\d*", params):
            self._told("kitty")
            return ""
        if final == "c" and params.startswith("?"):
            self._told("device")
            return ""
        if final == "~" and params == "200":
            self._paste, self._tail = True, ""
        return whole


class Keyboard:
    """Asks the terminal to report Shift+Enter apart from Enter, and puts it back as it was whenever the terminal is
    handed back (Ctrl-Z, the end of the program). Asked only while `wanted`; only a terminal that answered the kitty
    question gets the kitty request, and only tmux gets modifyOtherKeys, so a terminal that knows neither gets nothing
    it could show."""

    def __init__(self, write: Callable[[str], None], wanted: bool, tmux: bool) -> None:
        self._write = write
        self._wanted = wanted
        self._tmux = tmux
        self._on = False            # the modes should be on now
        self._kitty = False         # the terminal knows the kitty protocol
        self._pushed = False
        self._xterm = False
        self._asked: float | None = None
        self._answered = False      # the device attributes came: no other answer is still on its way

    def start(self) -> None:
        if not self._wanted:
            return
        self._asked = time.monotonic()
        self._write(ASK)
        self.resume()

    def told(self, kind: str) -> None:
        if kind == "kitty":
            self._kitty = True
            if self._on and not self._pushed:
                self._pushed = True
                self._write(KITTY_ON)
        elif kind == "device":
            self._answered = True

    def resume(self) -> None:
        if not self._wanted or self._on:
            return
        self._on = True
        on = ""
        if self._kitty and not self._pushed:
            self._pushed, on = True, on + KITTY_ON
        if self._tmux and not self._xterm:
            self._xterm, on = True, on + XTERM_ON
        if on:
            self._write(on)

    def pause(self) -> None:
        self._on = False
        off = ""
        if self._pushed:
            self._pushed, off = False, off + KITTY_OFF
        if self._xterm:
            self._xterm, off = False, off + XTERM_OFF
        if off:
            self._write(off)

    def answer_due(self) -> float:
        """Seconds the terminal's answer to the question may still take; 0 when it came or will not come."""
        if self._asked is None or self._answered:
            return 0.0
        return max(0.0, self._asked + ANSWER_WAIT - time.monotonic())


def writer(fd: int) -> Callable[[str], None]:
    """Write to the terminal now; a terminal that has gone (EIO, a closed window) is not a failure here."""
    def write(text: str) -> None:
        try:
            os.write(fd, text.encode())
        except OSError:
            pass
    return write


def in_tmux() -> bool:
    return bool(os.environ.get("TMUX")) or os.environ.get("TERM", "").startswith("tmux")
