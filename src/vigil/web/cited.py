"""The sources of a web answer. The model is told to give a source ID after every fact from the web; an ID is easy to
write and proves nothing. So what an answer cites is compared with what the session really read, and the list of
sources the engineer sees is written by vigil from its own record of the pages it fetched, never by the model:
titles and addresses in it cannot be made up, and a cited search result that nobody opened is named as such (a quick
answer from the two lines of a result is allowed, and the engineer is told that it is one).

An answer goes back to the model once when it cites an ID that does not exist, or when pages were read for it and it
names no source at all."""
import re

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import HumanMessage, ToolMessage

from vigil.checks import NOTE, _is_final, _notes, _run_messages, _text, steps_left
from vigil.web import WEB_TOOLS, records
from vigil.web.sources import MOST, lines  # noqa: F401 (lines: also for those who import this module)

KIND = "sources"
_CITED = re.compile(r"\[\s*([SUC]\d{1,4}(?:\s*[,;]\s*[SUC]\d{1,4})*)\s*\]", re.IGNORECASE | re.ASCII)


def cited(answer: str) -> list[str]:
    """The source IDs an answer gives in brackets, each once, in the order they first appear."""
    found: list[str] = []
    for group in _CITED.findall(answer or ""):
        for name in re.split(r"\s*[,;]\s*", group.strip()):
            if name.upper() not in found:
                found.append(name.upper())
    return found


def account(answer: str, run: list, web) -> dict | None:
    """What the answer cites against what was read: {"read": […], "unread": […], "unknown": […]}, or None when this
    request used nothing of the web (an answer about arrays may hold "[S1]" too)."""
    ids = cited(answer)
    known = [name for name in ids if web.sources.get(name)]
    used = any(isinstance(m, ToolMessage) and m.name in WEB_TOOLS for m in run)
    if not used and not known:
        return None

    def entry(name: str) -> dict:
        source = web.sources.get(name)
        title, url = source.title, source.url
        if source.id in web.pages:                  # what was read: a record can come from another site than the one asked
            came_from, read_title, _ = web.pages[source.id]
            if page := records.page_of(came_from):
                title, url = read_title or title, page
        return {"id": source.id, "title": title, "url": url, "cited": source.id in ids}

    now = web.read_now()
    earlier = [name for name in known if name not in now and web.was_read(name)]
    return {"read": [entry(name) for name in [*now, *earlier]],
            "unread": [entry(name) for name in known if not web.was_read(name)],
            "unknown": [name for name in ids if not web.sources.get(name)]}


def _final(state) -> tuple[list, str] | None:
    """The run and its answer when the last message is a finished answer (a question to the engineer is not)."""
    run = _run_messages(state.get("messages") or [])
    if len(run) < 2 or not _is_final(run[-1]) or _text(run[-1]).rstrip().endswith("?"):
        return None
    return run, _text(run[-1])


class SourceCheck(AgentMiddleware):
    """Sends an answer back once when its citations do not hold."""

    def __init__(self, web, limit: int) -> None:
        super().__init__()
        self.web, self.limit = web, limit          # limit: model calls per run

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        if (final := _final(state)) is None:
            return None
        run, answer = final
        found = account(answer, run, self.web)
        if found is None or _notes(run, KIND) or steps_left(state, self.limit) < 2:
            return None
        unmet, told = [], []
        for name in found["unknown"][:MOST]:
            unmet.append(f"[{name}] is cited and is not a source of this session")
            told.append(f"- [{name}] is not a source of this session: give the ID of the page you mean, or take the citation out.")
        if unmet and found["read"]:
            told.append("  Read for this request: " + ", ".join(f"[{s['id']}] {s['title']}" for s in found["read"][:MOST]) + ".")
        # an answer a program reads (only JSON, only a code block) has no place for an ID
        if not cited(answer) and found["read"] and not answer.lstrip().startswith(("{", "[", "```")):
            read = ", ".join(f"[{s['id']}] {s['title']}" for s in found["read"][:MOST])
            unmet.append("the answer names no source")
            told.append(f"- The answer names no source. Read for this request: {read}. Give the source ID after every fact "
                        f"taken from the web, like this: [{found['read'][0]['id']}]; if nothing in the answer comes from "
                        "these pages, say so.")
        if not unmet:
            return None
        runtime.stream_writer({"type": "check", "kind": KIND, "unmet": unmet})
        note = "\n".join(["Before this answer is accepted:", *told,
                          f"Fix {'this' if len(told) == 1 else 'these'}, then give the final answer again."])
        return {"messages": [HumanMessage(note, additional_kwargs={NOTE: KIND})], "jump_to": "model"}


class SourceList(AgentMiddleware):
    """Gives the engineer the sources of the answer that stands. It comes before the checks in the middleware list
    (after_model hooks run in reverse order): an answer that a check sends back gets no list."""

    def __init__(self, web) -> None:
        super().__init__()
        self.web = web

    async def aafter_model(self, state, runtime):
        if (final := _final(state)) is None:
            return None
        found = account(final[1], final[0], self.web)
        if found and (found["read"] or found["unread"] or found["unknown"]):
            runtime.stream_writer({"type": "sources", **found})
        return None
