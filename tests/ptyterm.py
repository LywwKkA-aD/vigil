"""Runs a program in a pseudo-terminal and keeps a model of its screen, for end-to-end tests of the terminal UI."""
import asyncio
import codecs
import fcntl
import os
import pty
import struct
import subprocess
import termios

import pyte


class PtyTerminal:
    sent = 0                    # how much of `raw` the program had written when the test last typed something

    def __init__(self, argv, env, cwd, columns=120, rows=40):
        self.screen = pyte.Screen(columns, rows)
        self._stream = pyte.Stream(self.screen)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.raw = ""
        self._master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        self.process = subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave, env=env, cwd=cwd, start_new_session=True)
        os.close(slave)
        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(self._master, self._read)

    def _read(self):
        try:
            data = os.read(self._master, 65536)
        except OSError:
            data = b""
        if not data:
            self._loop.remove_reader(self._master)
            return
        text = self._decoder.decode(data)
        self.raw += text
        self._stream.feed(self._understood(text))
        if "\x1b[6n" in text:                       # the program asks where the cursor is; a real terminal answers
            os.write(self._master, f"\x1b[{self.screen.cursor.y + 1};{self.screen.cursor.x + 1}R".encode())
        if "\x1b[c" in text:                        # the device attributes: every real terminal answers
            os.write(self._master, b"\x1b[?62;22c")

    def _understood(self, text: str) -> str:
        """What the screen model is given: a terminal that knows more sequences takes those out here."""
        return text

    def text(self):
        return "\n".join(line.rstrip() for line in self.screen.display)

    def send(self, keys: str):
        self.sent = len(self.raw)
        os.write(self._master, keys.encode())

    def prompt_since_sent(self) -> bool:
        """A prompt was started (or drawn again after a stop) after the test last typed: each one first asks the
        terminal where the cursor is. An input line still on the screen from before it took the typed line is not."""
        return "\x1b[6n" in self.raw[self.sent:]

    async def wait_for(self, needle: str, timeout: float = 20.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while needle not in self.text():
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(f"{needle!r} did not appear on the screen:\n{self.text()}")
            await asyncio.sleep(0.05)
        return self.text()

    async def wait_exit(self, timeout: float = 20.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while self.process.poll() is None:
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(f"the program did not exit:\n{self.text()}")
            await asyncio.sleep(0.05)
        return self.process.returncode

    def close(self):
        try:
            self._loop.remove_reader(self._master)
        except (ValueError, OSError, RuntimeError):
            pass
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        os.close(self._master)
