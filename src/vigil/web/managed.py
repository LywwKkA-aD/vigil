"""vigil's own SearXNG, so that web access needs no service set up by hand. It is installed without root into vigil's
data folder at a pinned commit, listens on 127.0.0.1 only, and runs while a web session needs it. SearXNG is a
separate program under its own licence (AGPL-3.0): vigil downloads it from its repository unchanged and talks to it
over HTTP; nothing of it is part of vigil."""
import asyncio
import contextlib
import fcntl
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = "https://github.com/searxng/searxng"
PIN = "41017942909eb759cf3f0ed820d7b8001582ef0a"        # master of 2026-12-06: the commit the engine set below was tried on
# Engines that answered from a home address when this commit was pinned. Search engines change what they accept; the
# settings file is the engineer's to edit, and `vigil doctor` shows which engines are silent.
GENERAL = ("yahoo", "mojeek", "mwmbl", "bing")           # off or not loaded upstream: switched on below
ENGINES = (*GENERAL, "duckduckgo", "github", "stackoverflow", "arxiv", "mdn", "pypi", "docker hub", "askubuntu", "superuser",
           "arch linux wiki")
HOST = "127.0.0.1"


class ManagedProblem(Exception):
    """The line for the engineer."""


def settings_text(secret: str, engines: tuple[str, ...] = ENGINES) -> str:
    switched_on = "".join(f"  - name: {name}\n    disabled: false\n    inactive: false\n" for name in engines if name in GENERAL)
    return f"""\
# Written by vigil for its own SearXNG: one user, this machine only. The file is yours to edit; vigil does not
# overwrite it. The address and port come from vigil when it starts the server.
use_default_settings:
  engines:
    keep_only: [{", ".join(engines)}]
general:
  enable_metrics: false
server:
  secret_key: "{secret}"
  bind_address: "{HOST}"
  limiter: false
  public_instance: false
  image_proxy: false
search:
  formats: [html, json]
  safe_search: 0
  autocomplete: ""
  default_lang: "en"
outgoing:
  request_timeout: 4.0
  max_request_timeout: 8.0
engines:
{switched_on}"""


async def _run(command, cwd=None) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(*map(str, command), cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
                                                   stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await process.communicate()
    return process.returncode or 0, out.decode("utf-8", "replace")


def _born(pid: int) -> int | None:
    """When the process started (clock ticks since boot), or None when there is no such live process. A process
    number is used again after a while; the start time tells the server from another program that got its number."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            fields = f.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] == "Z" else int(fields[19])


class Managed:
    def __init__(self, folder: Path, *, command: list[str] | None = None, runner=None) -> None:
        self.folder = Path(folder)
        self.release = self.folder / PIN[:12]
        self.command, self.runner = command, runner or _run
        self._state = self.folder / "run" / "state.json"

    # --- install -------------------------------------------------------------------------------------------------
    def installed(self) -> bool:
        try:
            return (self.release / "installed").read_text().strip() == PIN and (self.release / "venv" / "bin" / "python").exists()
        except OSError:
            return False

    async def install(self, say=print) -> None:
        """Download the pinned commit and its Python packages into a virtual environment of its own. No root, no
        compiler; about 130 MB. Raises ManagedProblem and leaves nothing behind when a step fails."""
        if self.installed():
            say(f"SearXNG is installed already ({PIN[:12]}, in {self.release})")
            return
        if shutil.which("git") is None and self.runner is _run:
            raise ManagedProblem("the install needs git, which is not on this machine")
        shutil.rmtree(self.release, ignore_errors=True)
        code, venv = self.release / "code", self.release / "venv"
        code.mkdir(parents=True, mode=0o700)
        python = venv / "bin" / "python"
        uv = shutil.which("uv") is not None or self.runner is not _run
        pip = ["uv", "pip", "install", "--python", python] if uv else [python, "-m", "pip", "install"]
        steps = [
            (f"fetching SearXNG {PIN[:12]} from {REPO}", ["git", "init", "-q", code]),
            (None, ["git", "-C", code, "remote", "add", "origin", REPO]),
            (None, ["git", "-C", code, "fetch", "--depth", "1", "origin", PIN]),
            (None, ["git", "-C", code, "checkout", "-q", "FETCH_HEAD"]),
            ("checking the commit", ["git", "-C", code, "rev-parse", "HEAD"]),
            ("making its Python environment", ["uv", "venv", "--python", sys.executable, venv] if uv else [sys.executable, "-m", "venv", venv]),
            ("installing its packages (the longest step)", [*pip, "setuptools", "wheel", "pybind11", "-r", code / "requirements.txt"]),
            (None, [*pip, "--no-build-isolation", "-e", code]),
        ]
        try:
            for line, command in steps:
                if line:
                    say(line)
                status, out = await self.runner(command, cwd=self.folder)
                if status != 0:
                    raise ManagedProblem(f"the install stopped at `{' '.join(map(str, command[:4]))} …`: {out.strip()[-400:]}")
                if "rev-parse" in command and out.strip() != PIN:
                    raise ManagedProblem(f"what was downloaded is not the pinned commit ({out.strip()[:12]} instead of {PIN[:12]})")
            (self.release / "installed").write_text(PIN + "\n")
        except BaseException:
            shutil.rmtree(self.release, ignore_errors=True)
            raise
        say(f"SearXNG is installed in {self.release}")

    def remove(self) -> None:
        self.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    # --- the running server ----------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _locked(self):
        (self.folder / "run").mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(self.folder / "run" / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _read(self) -> dict | None:
        """The record of the server that runs, or None: no record, or its process is gone or is another program."""
        try:
            state = json.loads(self._state.read_text())
            pid, born = int(state["pid"]), int(state["born"])
            int(state["port"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return state if _born(pid) == born else None

    def _write(self, state: dict) -> None:
        fresh = self._state.with_name("state.json.new")
        with open(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
            json.dump(state, out)
        os.replace(fresh, self._state)

    def running(self) -> str | None:
        state = self._read()
        return f"http://{HOST}:{state['port']}" if state else None

    async def start(self, user: str | None = None, *, wait: float = 30) -> str:
        """The server's address, starting it when it does not run. `user`: the session that needs it (see leave);
        None: started by hand, it stays until `stop`."""
        with self._locked():
            state = self._read()
            if state is None:
                state = await self._spawn(wait)
            if user is None:
                state["manual"] = True
            elif user not in state["users"]:
                state["users"].append(user)
            self._write(state)
            return f"http://{HOST}:{state['port']}"

    async def _spawn(self, wait: float) -> dict:
        command = self.command
        if command is None:
            if not self.installed():
                raise ManagedProblem("no search server: write the key of a Brave Search API subscription into the file that "
                                     "brave_key_file names (nothing to install then), or install vigil's own SearXNG with "
                                     "`vigil web install` (about 130 MB, no root), or set searxng_url to a SearXNG of yours")
            command = [str(self.release / "venv" / "bin" / "python"), "-m", "searx.webapp"]
        settings = self.folder / "settings.yml"
        if not settings.exists():
            with open(os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
                out.write(settings_text(secrets.token_hex(32)))
        (self.folder / "tmp").mkdir(exist_ok=True, mode=0o700)
        with socket.socket() as probe:
            probe.bind((HOST, 0))
            port = probe.getsockname()[1]
        log = self.folder / "searxng.log"
        env = {**os.environ, "SEARXNG_SETTINGS_PATH": str(settings), "SEARXNG_PORT": str(port), "SEARXNG_BIND_ADDRESS": HOST,
               "TMPDIR": str(self.folder / "tmp")}
        with open(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
            server = subprocess.Popen(command, cwd=self.folder / "run", env=env, stdin=subprocess.DEVNULL, stdout=out,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        until = time.monotonic() + wait
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            while time.monotonic() < until and server.poll() is None:
                try:
                    await client.get(f"http://{HOST}:{port}/")
                except httpx.HTTPError:
                    await asyncio.sleep(0.2)
                    continue
                return {"pid": server.pid, "port": port, "born": _born(server.pid), "users": [], "manual": False}
        self._kill(server.pid)
        server.wait()
        last = " ".join(log.read_text(errors="replace").split())[-300:]
        raise ManagedProblem(f"the search server did not start ({log}): {last or 'it wrote nothing'}")

    @staticmethod
    def _kill(pid: int) -> None:
        for sign in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(OSError):
                os.killpg(pid, sign)                           # the server was started as the head of its own group
            until = time.monotonic() + 5
            while time.monotonic() < until:
                with contextlib.suppress(ChildProcessError, OSError):
                    os.waitpid(pid, os.WNOHANG)
                if _born(pid) is None:
                    return
                time.sleep(0.05)

    def _stop(self) -> bool:
        state = self._read()
        self._state.unlink(missing_ok=True)
        if state is None:
            return False
        self._kill(state["pid"])
        return True

    def stop(self) -> bool:
        """Stop the server; False when none ran."""
        with self._locked():
            return self._stop()

    def leave(self, user: str) -> None:
        """A session that needed the server has ended: stop it unless another one needs it or it was started by hand.
        A session named by its process number counts only while that process lives."""
        with self._locked():
            state = self._read()
            if state is None:
                return
            state["users"] = [u for u in state["users"] if u != user and not (u.isdigit() and _born(int(u)) is None)]
            if state["users"] or state.get("manual"):
                self._write(state)
            else:
                self._stop()
