"""A rougher walk through the terminal program against the REAL model server than tools/live_check.py: the things a
working day does to it. Not part of the test suite (it needs the model); it takes a few minutes.

    uv run python tools/live_soak.py [--base-url URL] [--pictures DIR] [--only NAME ...]

A request in Russian with tools, a pasted block of many lines, the window resized during an answer, keys typed while an
answer runs, a cancel while a sandboxed command runs (the command must be dead afterwards), a refused approval, an
undo that removes the file the request made, every small command, /new and /resume, the program killed in the middle of an answer and continued. After every step: the
program is alive, no Python traceback was ever printed, and the input line is back. Each step prints PASS or FAIL."""
import argparse
import asyncio
import fcntl
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from tests.ptyterm import PtyTerminal            # noqa: E402
from screenshots import picture                  # noqa: E402

RESULTS: list[tuple[str, bool, float, str]] = []
PASTE = "\n".join(["# sshd settings under review", "Port 22", "Port 2222", "PermitRootLogin no", "PasswordAuthentication no",
                   *[f"AllowUsers ops{n}" for n in range(30)], "X11Forwarding no", "MaxAuthTries 3"])


def resize(term: PtyTerminal, columns: int, rows: int) -> None:
    """What a window manager does: new size on the terminal, SIGWINCH to the program."""
    fcntl.ioctl(term._master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
    term.screen.resize(rows, columns)
    os.kill(term.process.pid, signal.SIGWINCH)


def running(marker: str) -> list[str]:
    listing = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    return [line for line in listing if marker in line and "ps -eo" not in line]


async def main(base_url: str, pictures: Path | None, only: list[str]) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "work"
        ws.mkdir()
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
        env = {**os.environ, "VIGIL_STATE_DIR": str(Path(tmp) / "state"), "XDG_CONFIG_HOME": str(Path(tmp) / "config"),
               "TERM": "xterm-256color", "COLORTERM": "truecolor"}
        env.pop("NO_COLOR", None)
        argv = [sys.executable, "-m", "vigil", "--workspace", str(ws), "--set", f"base_url={base_url}"]
        box = {"term": PtyTerminal(argv, env, str(ws), columns=200, rows=50), "first": ""}

        def term() -> PtyTerminal:
            return box["term"]

        def after(marker: str) -> str:
            return term().text().split(marker)[-1]

        async def ready(timeout: float = 300, typed: bool = False) -> None:
            """The answer is over and the program waits for input: the input sign above the status bar."""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                lines = [line for line in term().text().splitlines() if line.strip()]
                if len(lines) >= 2 and "ctx" in lines[-1]:
                    line = lines[-2].strip()
                    if line == "›" or (typed and line.startswith("›")):
                        return
                await asyncio.sleep(0.2)
            raise AssertionError("the input line did not come back:\n" + term().text()[-1500:])

        async def ask(text: str, echo: str = "") -> None:
            """Type a request and Enter, and wait until the program has taken it (it shows it above the answer)."""
            await ready(120)
            term().send(text)
            await term().wait_for((echo or text)[-25:], 15)
            term().send("\r")
            await asyncio.sleep(1.0)

        async def said(needle: str, marker: str, timeout: float = 300) -> None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if needle.lower() in after(marker).lower():
                    return
                await asyncio.sleep(0.2)
            raise AssertionError(f"{needle!r} did not appear after the request:\n" + term().text()[-1500:])

        async def start():
            await term().wait_for("/help for commands", 30)
            await term().wait_for("0K/131K", 30)
            box["first"] = re.search(r"session (\S+)", term().text())[1]

        async def russian():
            await ask("Создай файл заметка.txt со строкой «привет, мир», выведи его командой cat и ответь по-русски "
                      "одним предложением, что в файле.")
            await ready()
            note = ws / "заметка.txt"
            assert note.exists() and "привет" in note.read_text(), "the file with a Cyrillic name was not written"
            assert "привет" in after("что в файле."), "the answer does not show the Cyrillic text"

        async def paste():
            await ask("\x1b[200~" + PASTE + "\n\nHow many lines of the text above start with the word Port? "
                      "Answer with the number only.\x1b[201~", echo="Answer with the number only.")
            await ready()
            tail = after("Answer with the number only.")
            assert re.search(r"\b2\b", tail), "the pasted block did not arrive as one request (no answer 2):\n" + tail[-600:]

        async def resized():
            await ask("Explain in about 300 words how the TLS 1.3 handshake works.")
            await asyncio.sleep(3)
            for columns, rows in ((50, 15), (20, 6), (110, 30), (200, 50)):
                resize(term(), columns, rows)
                await asyncio.sleep(1.5)
            await ready()
            # (the screen model here has no scrollback, so what was printed while the window was small is not checked)
            await ask("Reply with exactly one word: pong")
            await said("pong", "exactly one word: pong", 180)
            await ready()

        async def typed_ahead():
            await ask("Count from 1 to 900, one number per line, nothing else.")
            await said("\n40", "nothing else.", 120)              # the answer is streaming
            assert "\n880" not in after("nothing else."), "the answer was over before the keys could be typed"
            term().send("typed-while-busy\r")
            await ready(typed=True)
            line = [line for line in term().text().splitlines() if line.strip()][-2].strip()
            term().send("\x15")                                   # Ctrl-U: empty the input line again
            await ready()
            assert "typed" not in line, "keys typed during the answer reached the input line"
            assert "typed-while-busy" not in after("\n900"), "keys typed during the answer were sent as a request"
            return "the keys were dropped"

        async def cancel_command():
            await ask("Run exactly this command with the run tool and tell me its output: sleep 98761 ; echo slept")
            deadline = time.monotonic() + 180
            while not running("sleep 98761"):
                assert time.monotonic() < deadline, "the command never started"
                await asyncio.sleep(0.3)
            await asyncio.sleep(1)
            term().send("\x1b")
            await said("cancelled", "echo slept", 15)
            deadline = time.monotonic() + 10
            while running("sleep 98761"):
                assert time.monotonic() < deadline, "the sandboxed command is still running after the cancel"
                await asyncio.sleep(0.3)
            await ask("Reply with exactly one word: pong")
            await said("pong", "exactly one word: pong", 180)
            await ready()

        async def refused():
            await ask("Use the run_host tool to run exactly: echo host-test   If it is refused, reply with exactly: REFUSED-OK")
            await term().wait_for("y = yes", 180)
            term().send("n\r")
            await said("REFUSED-OK", "y = yes", 180)
            await ready()

        async def undo_files():
            await ask("Use the write_file tool to create the file undo-me.txt with the single line: temporary   "
                      "Then reply with exactly one word: written")
            await said("written", "exactly one word: written", 180)
            await ready()
            assert (ws / "undo-me.txt").exists(), "the model did not write the file with the file tool"
            await ask("/undo")
            await term().wait_for("y = the conversation and these files", 15)
            assert "undo-me.txt (the request made it)" in term().text(), "the plan does not name the file"
            term().send("y\r")
            await said("0 files put back, 1 removed", "y = the conversation and these files", 30)
            await ready()
            assert not (ws / "undo-me.txt").exists(), "the file the request made is still there after /undo"
            assert (ws / "заметка.txt").exists(), "/undo removed a file of an earlier request"

        async def commands():
            await ask("Reply with exactly one word: pong")          # what /retry will ask again
            await said("pong", "exactly one word: pong", 180)
            for line, sign in (("/context", "ctx"), ("/help", "/resume"), ("/thinking off", ""), ("/thinking on", ""),
                               ("/effort high", ""), ("/theme terminal", ""), ("/theme ember", ""), ("/bogus", ""),
                               ("/effort", ""), ("/theme nosuch", ""), ("/resume nosuch-id", ""), ("/retry", ""),
                               ("/compact", "")):
                await ask(line)
                await ready(300)
                assert term().process.poll() is None, f"{line} ended the program"
                assert "Traceback (most recent call last)" not in term().raw, f"{line} printed a traceback"
                if sign:
                    assert sign in term().text(), f"{line} showed nothing"

        async def sessions():
            await ask("/new")
            await ask("Reply with exactly one word: fresh")
            await said("fresh", "exactly one word: fresh", 180)
            await ready()
            await ask("/resume")
            await term().wait_for(box["first"], 15)
            await ask(f"/resume {box['first']}")
            await said("continuing session", f"/resume {box['first']}", 30)
            await ask("What is in the file заметка.txt? Answer from memory, in one short sentence.")
            await said("привет", "in one short sentence.", 180)
            await ready()

        async def killed():
            await ask("Write a detailed 2000-word essay about the history of the SSH protocol.")
            await asyncio.sleep(6)
            term().process.send_signal(signal.SIGTERM)
            code = await term().wait_exit(20)
            term().close()
            box["term"] = PtyTerminal([*argv, "-c"], env, str(ws), columns=200, rows=50)
            await term().wait_for("continuing session", 30)
            await ask("Reply with exactly one word: pong")
            await said("pong", "exactly one word: pong", 180)
            await ready()
            return f"exit code {code} after SIGTERM; the session continued"

        async def leave():
            await ask("/quit")
            assert await term().wait_exit(30) == 0
            left = running(str(ws))
            assert not left, f"processes of the session are still running: {left[:3]}"

        steps = (("start", start), ("russian request with tools", russian), ("pasted block", paste),
                 ("resize during an answer", resized), ("keys typed during an answer", typed_ahead),
                 ("cancel a running command", cancel_command), ("refused approval", refused),
                 ("undo with files", undo_files), ("every small command", commands), ("new and resume", sessions), ("killed and continued", killed),
                 ("leave", leave))
        try:
            for name, action in steps:
                if only and name not in ("start", "leave") and not any(word in name for word in only):
                    continue
                started = time.monotonic()
                try:
                    note = await action() or ""
                    assert term().process.poll() is None or name in ("leave",), "the program ended"
                    assert "Traceback (most recent call last)" not in term().raw, "a Python traceback was printed"
                    ok = True
                except AssertionError as problem:
                    ok, note = False, str(problem)[:2500]
                took = time.monotonic() - started
                RESULTS.append((name, ok, took, note))
                print(f"{'PASS' if ok else 'FAIL'}  {took:6.1f} s  {name}  {note}", flush=True)
                if pictures:
                    picture(term(), "ember", f"vigil · soak · {name}", pictures / f"soak-{len(RESULTS):02d}-{name.replace(' ', '-')}.svg")
                if not ok:
                    if term().process.poll() is not None:
                        break
                    term().send("\x1b")                               # get back to the input line for the next step
                    await asyncio.sleep(2)
                    term().send("\x15")
                    try:
                        await ready(120)
                    except AssertionError:
                        break
        finally:
            term().close()
    failed = [name for name, ok, _, _ in RESULTS if not ok]
    print("\n" + ("ALL PASSED" if not failed else "FAILED: " + ", ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    parser.add_argument("--pictures", type=Path)
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    if args.pictures:
        args.pictures.mkdir(parents=True, exist_ok=True)
    sys.exit(asyncio.run(main(args.base_url, args.pictures, args.only)))
