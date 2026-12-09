"""The readable text of a fetched page. HTML is taken apart in a process of its own with a memory limit: the parser
can need a great deal of memory on a huge or hostile page, and then only that process fails, with a plain line for the
model. No script of the page runs here: a page that builds itself with JavaScript has no text to give."""
import asyncio
import html
import json
import re
import sys

from vigil.web.clean import sanitise
from vigil.web.net import FetchProblem, Page

MEMORY_MB = 1024
TIMEOUT = 20
MIN_TEXT = 40                 # characters: less than this is no page text
NOTICE = 600                  # a text shorter than this that speaks of JavaScript is the notice to switch it on
_NOTICE = re.compile(r"javascript.{0,60}?(?:enabled?|required|disabled|turned on|switched on|to continue|to (?:run|view|use))"
                     r"|(?:enable|requires?|without|needs?|turn on|activate).{0,60}?javascript", re.IGNORECASE | re.DOTALL)


def _title(page: str) -> str:
    """The text of the first <title> element that is closed, found by plain search."""
    low = page[:200_000].lower()
    start = low.find("<title")
    opened = low.find(">", start) if start >= 0 else -1
    end = low.find("</title", opened) if opened >= 0 else -1
    return " ".join(sanitise(html.unescape(page[opened + 1:end])).split())[:160] if end >= 0 else ""


async def readable(page: Page, *, memory_mb: int = MEMORY_MB, timeout: float = TIMEOUT) -> tuple[str, str]:
    """(title, text as Markdown), both cleaned. Raises FetchProblem with the line for the model."""
    if page.content_type not in ("text/html", "application/xhtml+xml"):
        return "", sanitise(page.text).strip()
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-m", "vigil.web.extract", str(memory_mb),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(worker.communicate(page.text.encode("utf-8", "replace")), timeout)
    except TimeoutError:
        raise FetchProblem("the page could not be read (taking it apart took too long)") from None
    finally:
        if worker.returncode is None:                 # too slow, or the engineer stopped the request: it does not go on
            worker.kill()
            await worker.wait()
    try:
        text = json.loads(out)["text"] if worker.returncode == 0 else None
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str):
        raise FetchProblem("the page could not be read (it is too large or broken)")
    text = sanitise(text).strip()
    if len(text) < MIN_TEXT or len(text) < NOTICE and _NOTICE.search(text):
        raise FetchProblem("page needs JavaScript (no text could be extracted)")
    return _title(page.text), text


def _work() -> None:
    """The worker: HTML on standard input, {"text": Markdown} on standard output."""
    import resource
    limit = int(sys.argv[1]) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    raw = sys.stdin.buffer.read().decode("utf-8", "replace")
    import trafilatura
    text = trafilatura.extract(raw, output_format="markdown", include_tables=True, include_links=False,
                               include_comments=False, with_metadata=False) or ""
    if len(text.strip()) < MIN_TEXT:
        text = trafilatura.html2txt(raw) or ""          # everything the page shows, when no main text was found
    sys.stdout.write(json.dumps({"text": text}))


if __name__ == "__main__":
    _work()
