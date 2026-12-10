"""A walk through the terminal program against the REAL model server (not part of the test suite: it needs the model).

    uv run python tools/live_check.py [--base-url URL] [--pictures DIR] [--web] [--auto]

It plays a short working session in a pseudo-terminal the way a person would: a request that needs tools, a cancel in
the middle of an answer, an approval, /compact, leaving and continuing. Every step prints PASS or FAIL with the time it
took; with --pictures the screen at each step is saved as SVG.

--web adds a session started with `--web`: a vulnerability record read by its CVE ID, a search that is asked about, and
a host command after web text was read (asked about, with the reason). It needs the Internet and a search service
(`vigil web install`), and it sends one neutral query and one CVE ID out. --auto adds a session started with `--auto`:
a harmless host command runs without a question, a deleting one is asked about."""
import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from tests.ptyterm import PtyTerminal            # noqa: E402
from screenshots import picture                  # noqa: E402

RESULTS: list[tuple[str, bool, float, str]] = []


async def step(name: str, action, pictures: Path | None, term: PtyTerminal) -> bool:
    started = time.monotonic()
    try:
        note = await action() or ""
        ok = True
    except AssertionError as problem:
        ok, note = False, str(problem).splitlines()[0][:200]
    took = time.monotonic() - started
    RESULTS.append((name, ok, took, note))
    print(f"{'PASS' if ok else 'FAIL'}  {took:6.1f} s  {name}  {note}", flush=True)
    if pictures:
        picture(term, "ember", f"vigil · live · {name}", pictures / f"live-{len(RESULTS):02d}-{name.replace(': ', '-').replace(' ', '-')}.svg")
    return ok


async def main(base_url: str, pictures: Path | None, web: bool = False, auto: bool = False) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "work"
        ws.mkdir()
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
        env = {**os.environ, "VIGIL_STATE_DIR": str(Path(tmp) / "state"), "XDG_CONFIG_HOME": str(Path(tmp) / "config"),
               "TERM": "xterm-256color", "COLORTERM": "truecolor"}
        env.pop("NO_COLOR", None)
        argv = [sys.executable, "-m", "vigil", "--workspace", str(ws), "--set", f"base_url={base_url}"]
        term = PtyTerminal(argv, env, str(ws), columns=110, rows=45)

        async def ready(timeout: float = 300):
            """The answer is over and the program waits for input: the input sign stands alone above the status bar.
            (Keys typed while an answer runs are ignored, so every step waits for this first.)"""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                lines = [line for line in term.text().splitlines() if line.strip()]
                if len(lines) >= 2 and lines[-2].strip() == "›" and "ctx" in lines[-1]:
                    return
                await asyncio.sleep(0.2)
            raise AssertionError("the input line did not come back")

        async def after(marker: str, needle: str, timeout: float = 180):
            """`needle` shows on the screen below the last `marker` (a piece of the request just typed)."""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if needle in term.text().split(marker)[-1]:
                    return
                await asyncio.sleep(0.2)
            raise AssertionError(f"{needle!r} did not show after {marker!r} in {timeout:.0f} s")

        async def start():
            await term.wait_for("/help for commands", 30)
            await term.wait_for("0K/131K", 30)

        async def tools():
            term.send("Create hello.py that prints the SHA-256 hex digest of its first argument, run it on abc, "
                      "and tell me the digest.\r")
            await term.wait_for("ba7816bf8f01cfea", 300)
            await ready()
            assert list(ws.rglob("hello.py")), "hello.py was not created in the workspace"

        async def cancel():
            await ready()
            term.send("Write a detailed 3000-word essay about the history of TCP congestion control.\r")
            await term.wait_for("thinking", 60)
            await asyncio.sleep(4)
            term.send("\x1b")
            await term.wait_for("cancelled", 10)

        async def after_cancel():
            term.send("Reply with exactly one word: pong\r")
            started = time.monotonic()
            deadline = started + 180
            while time.monotonic() < deadline:
                tail = term.text().split("Reply with exactly one word: pong")[-1]
                if "pong" in tail.lower():
                    return f"answer {time.monotonic() - started:.1f} s after the cancel"
                await asyncio.sleep(0.2)
            raise AssertionError("no answer within 180 s after a cancel: the server probably kept generating")

        async def approval():
            await ready()
            term.send("Use the run_host tool to run exactly this command: echo approved-$((40+2))   Then tell me its output.\r")
            await term.wait_for("y = yes", 180)
            assert "OUTSIDE the sandbox" in term.text()
            term.send("y\r")
            await term.wait_for("approved-42", 120)
            await ready()

        async def compact():
            await ready()
            term.send("/compact\r")
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                text = term.text()
                for sign in ("context compacted", "nothing to compact", "not compacted"):
                    if sign in text:
                        assert sign != "not compacted", "the summary failed"
                        return sign
                await asyncio.sleep(0.3)
            raise AssertionError("/compact did not finish in 300 s")

        async def leave():
            await ready()
            term.send("\x04")
            assert await term.wait_exit(30) == 0

        try:
            for name, action in (("start", start), ("request with tools", tools), ("cancel", cancel),
                                 ("answer after cancel", after_cancel), ("approval", approval), ("compact", compact),
                                 ("leave", leave)):
                if not await step(name, action, pictures, term) and name in ("start", "leave"):
                    break
        finally:
            term.close()

        term = PtyTerminal([*argv, "-c"], env, str(ws), columns=110, rows=45)

        async def resume():
            await term.wait_for("continuing session", 30)
            term.send("What was the digest you computed earlier? Answer with the first 8 hex characters only.\r")
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if "ba7816bf" in term.text().split("first 8 hex characters only.")[-1]:
                    return
                await asyncio.sleep(0.3)
            raise AssertionError("the continued session did not know the earlier result")

        try:
            await step("continue the session", resume, pictures, term)
            term.send("\x04")
            await term.wait_exit(30)
        finally:
            term.close()
        if web:
            term = PtyTerminal([*argv, "--web"], env, str(ws), columns=110, rows=45)

            async def web_start():
                await term.wait_for("/help for commands", 60)
                await term.wait_for("0K/131K", 60)

            async def record():
                term.send("Read CVE-2024-3094 with web_fetch. Which CVSS base score does NVD give it? Number only.\r")
                await after("Number only.", "10.0", 300)            # not "10": the status bar may say 10K
                await ready()
                assert "y = yes" not in term.text().split("Number only.")[-1], "a record read by its CVE ID was asked about"

            async def search():
                term.send("Call web_search once with the query: OpenSSH release notes   Then name the site of result S1.\r")
                await after("result S1.", "web_search asks to send this query", 180)
                assert "OpenSSH release notes" in term.text().split("web_search asks")[-1], "the query is not shown"
                term.send("y\r")
                await ready()
                assert "search is not available" not in term.text().split("result S1.")[-1], "the search service did not answer"

            async def host_after_web():
                term.send("Use the run_host tool to run exactly this command: echo web-$((40+2))   Then tell me its output.\r")
                await after("tell me its output.", "OUTSIDE the sandbox", 180)
                question = term.text().split("tell me its output.")[-1]
                assert "web text is in this conversation" in question, "the question does not say why it is asked"
                assert "a = always" not in question, "'always' is on offer after web text was read"
                term.send("y\r")
                await after("tell me its output.", "web-42", 120)
                await ready()

            try:
                for name, action in (("web: start", web_start), ("web: record by CVE ID", record),
                                     ("web: search is asked about", search),
                                     ("web: host command after web text", host_after_web), ("web: leave", leave)):
                    if not await step(name, action, pictures, term) and name in ("web: start", "web: leave"):
                        break
            finally:
                term.close()

        if auto:
            (ws / "keep.txt").write_text("keep me\n")
            term = PtyTerminal([*argv, "--auto"], env, str(ws), columns=110, rows=45)

            async def auto_start():
                await term.wait_for("auto mode:", 30)
                await term.wait_for("0K/131K", 30)

            async def unasked():
                term.send("Use the run_host tool to run exactly this command: git status --short   Then reply: auto-done\r")
                deadline = time.monotonic() + 180
                while term.text().count("auto-done") < 2:
                    assert "y = yes" not in term.text(), "a harmless command was asked about in the auto mode"
                    assert time.monotonic() < deadline, "no answer in 180 s"
                    await asyncio.sleep(0.2)
                await ready()

            async def asked():
                term.send("Use the run_host tool to run exactly this command: rm -f keep.txt\r")
                await after("rm -f keep.txt", "y = yes", 180)
                assert "OUTSIDE the sandbox" in term.text()
                term.send("n\r")
                await ready()
                assert (ws / "keep.txt").exists(), "the file is gone although the command was refused"

            try:
                for name, action in (("auto: start", auto_start), ("auto: harmless command runs unasked", unasked),
                                     ("auto: deleting command is asked about", asked), ("auto: leave", leave)):
                    if not await step(name, action, pictures, term) and name in ("auto: start", "auto: leave"):
                        break
            finally:
                term.close()
    failed = [name for name, ok, _, _ in RESULTS if not ok]
    print("\n" + ("ALL PASSED" if not failed else "FAILED: " + ", ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    parser.add_argument("--pictures", type=Path)
    parser.add_argument("--web", action="store_true", help="also walk a --web session (needs the Internet)")
    parser.add_argument("--auto", action="store_true", help="also walk an --auto session")
    args = parser.parse_args()
    if args.pictures:
        args.pictures.mkdir(parents=True, exist_ok=True)
    sys.exit(asyncio.run(main(args.base_url, args.pictures, args.web, args.auto)))
