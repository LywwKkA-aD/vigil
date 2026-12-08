"""Pictures of the terminal program for the README and for choosing a theme.

    uv run python tools/screenshots.py [theme ...]

Runs the real program in a pseudo-terminal against the scripted model server of the tests, plays one short exchange,
and writes what the terminal shows at four moments to docs/screenshots/<theme>-<moment>.svg."""
import asyncio
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from rich.console import Console
from rich.style import Style
from rich.terminal_theme import TerminalTheme
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.mockserver import MockServer          # noqa: E402
from tests.ptyterm import PtyTerminal            # noqa: E402


class Terminal(PtyTerminal):
    """The screen model takes a sequence with a private marker (the keyboard setting CSI > 4 ; 1 m) for colours and
    bold; a terminal does not draw it."""
    _PRIVATE = re.compile(r"\x1b\[[<=>][0-9;]*m")

    def _understood(self, text: str) -> str:
        return self._PRIVATE.sub("", text)


COLUMNS, ROWS = 104, 48          # tall enough that the header is still on screen under the whole exchange
TANGO = [(46, 52, 54), (204, 0, 0), (78, 154, 6), (196, 160, 0), (52, 101, 164), (117, 80, 123), (6, 152, 154), (211, 215, 207)]
TANGO_BRIGHT = [(85, 87, 83), (239, 41, 41), (138, 226, 52), (252, 233, 79), (114, 159, 207), (173, 127, 168), (52, 226, 226), (238, 238, 236)]
PAPER = {"ember": ((29, 29, 42), (245, 244, 239)), "ember-light": ((251, 251, 248), (23, 23, 34)), "terminal": ((30, 30, 30), (211, 215, 207))}
NAMES = {"brown": "yellow", "brightbrown": "bright_yellow"}

ANSWER = """\
## What I changed

`etc/ssh/sshd_config` no longer lets root log in over SSH:

- `PermitRootLogin` was `yes`; it is `no` now.
- `PasswordAuthentication` was already `no`, so I left it.

I checked the file after the edit (`grep` finds exactly one `PermitRootLogin no`).

```bash
sudo sshd -t && sudo systemctl reload sshd
```

I did **not** reload sshd on `bastion-01`: you declined that command. Run the line above there when you are ready.
"""


def call(name, **args):
    return {"id": f"c-{name}-{len(json.dumps(args))}", "name": name, "arguments": json.dumps(args)}


# The scripted server answers at about the pace of a local model (some 100 tokens a second, a moment before the first
# one), so the times and the speed the pictures show are what vigil measured for a reply of that pace, not the
# hundreds of thousands of tokens a second a script delivers when it sends everything at once.
PACED = {"delay": 0.6, "pace": 0.02}
SCRIPT = [
    {**PACED, "reasoning": "The request is about root login over SSH. Look at the config first, then change one line and check it. " * 6,
     "tool_calls": [call("run", command="grep -n -E 'PermitRootLogin|PasswordAuthentication' etc/ssh/sshd_config")]},
    {**PACED, "tool_calls": [call("edit_file", file_path="/etc/ssh/sshd_config", old_string="PermitRootLogin yes", new_string="PermitRootLogin no")]},
    {**PACED, "tool_calls": [call("run", command="sleep 2; grep -c '^PermitRootLogin no' etc/ssh/sshd_config")]},
    {**PACED, "tool_calls": [call("run_host", command="ssh bastion-01 'sudo sshd -t && sudo systemctl reload sshd'")]},
    {**PACED, "content": ANSWER, "usage": {"prompt_tokens": 41_900, "completion_tokens": 130}},
]


def colour(name: str):
    if name == "default":
        return None
    if len(name) == 6 and all(c in "0123456789abcdef" for c in name.lower()):
        return "#" + name
    name = NAMES.get(name, name)
    return "bright_" + name[6:] if name.startswith("bright") and not name.startswith("bright_") else name


def picture(term: PtyTerminal, theme: str, title: str, path: Path) -> None:
    rows = [term.screen.buffer[y] for y in range(term.screen.lines)]
    while rows and not "".join(rows[-1][x].data for x in range(term.screen.columns)).strip():
        rows.pop()
    console = Console(record=True, width=term.screen.columns, file=io.StringIO(), force_terminal=True, color_system="truecolor")
    for row in rows:
        line = Text(no_wrap=True)
        for x in range(term.screen.columns):
            cell = row[x]
            line.append(cell.data, Style(color=colour(cell.fg), bgcolor=colour(cell.bg), bold=cell.bold, italic=cell.italics,
                                         reverse=cell.reverse, underline=cell.underscore))
        console.print(line)
    paper, ink = PAPER[theme]
    path.write_text(console.export_svg(title=title, theme=TerminalTheme(paper, ink, TANGO, TANGO_BRIGHT)))


async def play(theme: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "infra"
        (ws / "etc/ssh").mkdir(parents=True)
        (ws / ".git").mkdir()
        (ws / "etc/ssh/sshd_config").write_text("Port 22\nPermitRootLogin yes\nPasswordAuthentication no\nX11Forwarding no\n")
        server = MockServer(SCRIPT)
        await server.start()
        env = {**os.environ, "VIGIL_STATE_DIR": str(Path(tmp) / "state"), "XDG_CONFIG_HOME": str(Path(tmp) / "config"),
               "HOME": tmp, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
        env.pop("NO_COLOR", None)
        term = Terminal([sys.executable, "-m", "vigil", "--workspace", str(ws), "--set", f"base_url={server.url}",
                        "--set", f"theme={theme}", "--set", "model=qwen4-35b-a3b", "--set", "context_tokens=131072"],
                       env, str(ws), columns=COLUMNS, rows=ROWS)
        try:
            await term.wait_for("0K/131K")
            term.send("root can still log in over ssh on this host, fix the config")
            await asyncio.sleep(0.4)
            picture(term, theme, f"vigil · {theme} · start", out / f"{theme}-1-start.svg")
            term.send("\r")
            await term.wait_for("sleep 2; grep")
            await asyncio.sleep(1.2)
            picture(term, theme, f"vigil · {theme} · working", out / f"{theme}-2-working.svg")
            await term.wait_for("y = yes")
            picture(term, theme, f"vigil · {theme} · approval", out / f"{theme}-3-approval.svg")
            term.send("n\r")
            await term.wait_for("42K/131K")
            await asyncio.sleep(0.4)
            picture(term, theme, f"vigil · {theme} · answer", out / f"{theme}-4-answer.svg")
            term.send("\x04")
            await term.wait_exit()
        finally:
            term.close()
            await server.stop()


if __name__ == "__main__":
    target = ROOT / "docs" / "screenshots"
    target.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["ember", "ember-light", "terminal"]:
        asyncio.run(play(name, target))
        print("wrote", name)
