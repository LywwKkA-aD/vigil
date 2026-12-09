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
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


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
        worker.kill()
        await worker.wait()
        raise FetchProblem("the page could not be read (taking it apart took too long)") from None
    try:
        text = json.loads(out)["text"] if worker.returncode == 0 else None
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str):
        raise FetchProblem("the page could not be read (it is too large or broken)")
    text = sanitise(text).strip()
    if len(text) < MIN_TEXT or len(text) < NOTICE and "javascript" in text.casefold():
        raise FetchProblem("page needs JavaScript (no text could be extracted)")
    found = _TITLE.search(page.text[:200_000])
    title = " ".join(sanitise(html.unescape(found.group(1))).split())[:160] if found else ""
    return title, text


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
