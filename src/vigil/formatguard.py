"""FormatGuard: when the request demands an answer that is only one JSON object (or only one fenced code block), and
the final reply holds exactly one such object (block) plus other text, the reply is cut down to the object (block).
A grader or a script that reads the answer then gets what was asked for, even when the model added a sentence.

Extraction only: no model call and no second answer (a re-ask would add a second reply to the first). Without one
unambiguous object or block nothing changes. The removed text goes to the engineer (a check event, which the
terminal shows and the session log keeps) and stays with the stored reply in additional_kwargs, which is never sent."""
import json
import re

from langchain.agents.middleware import AgentMiddleware

from vigil.checks import _is_final, _run_messages, _text

ORIGINAL = "vigil_original"                 # on a cut-down reply: the reply as the model wrote it

_Q = r"(?:(?:one|a|an|the|single|valid|raw|plain|pure|bare)\s+){0,3}"
_END = r"(?=\s*(?:[.,;:!)]|$))"             # "JSON only." but not "JSON only after ..."
_NO_TEXT = (r"\b(?:no|without)\s+(?:other\s+)?(?:text|prose|words|explanations?|commentary)\b[^.\n]{0,30}"
            r"\b(?:outside|around|before|after)\b[^.\n]{0,20}")
_JSON = re.compile("|".join([
    rf"\b(?:only|just)\s+(?:with\s+)?{_Q}JSON\b",
    rf"\bJSON(?:\s+(?:object|value))?\s+only\b{_END}",
    r"\bJSON\b[^.\n]{0,40}\band nothing else\b",
    _NO_TEXT + r"\bJSON\b"]), re.I | re.M)
_BLOCK = re.compile("|".join([
    r"\b(?:only|just)\s+(?:(?:one|a|the|single)\s+)?(?:fenced\s+)?code\s*block\b",
    rf"\bcode\s*block\b[^.\n]{{0,30}}\b(?:and nothing else|only)\b{_END}",
    _NO_TEXT + r"\bcode\s*block\b"]), re.I | re.M)
# A sentence that names a file is about that file's content, not about the answer.
_FILE = re.compile(r"[\w./-]*\w\.(?:json|ya?ml|toml|csv|md|txt|sh|py|conf|cfg|ini|tf|sarif|xml|log|rules)\b", re.I)
# Nor is a sentence about what another program puts out ("the endpoint must return JSON only", "make the script output
# only JSON"), or a question ("should the webhook send only JSON?") other than a polite form of asking for the answer.
_PRODUCER = re.compile(r"\b(?:script|program|endpoint|api|service|server|function|tool|command|cli|webhook|handler|job|"
                       r"pipeline|logger|parser|linter|app|application|jq|it)\s+(?:must|should|shall|to|will|can|"
                       r"outputs?|prints?|returns?|emits?|logs?|sends?|responds?|writes?|accepts?|produces?)\b", re.I)
_POLITE = re.compile(r"\s*(?:please\s+)?(?:can|could|would|will)\s+you\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")
_FENCE = re.compile(r"^```[^\n`]*\n.*?^```[ \t]*$", re.M | re.S)
_OPEN = re.compile(r"[{\[]")                  # where a JSON object or array may start


def demands(request: str) -> str | None:
    """'json' when the request demands an answer of only one JSON object, 'block' for only one fenced code block."""
    for kind, pattern in (("json", _JSON), ("block", _BLOCK)):
        for s in _SENTENCE.split(request):
            demand = pattern.search(s)
            if not demand or _FILE.search(s) or (s.rstrip().endswith("?") and not _POLITE.match(s)):
                continue
            producer = _PRODUCER.search(s)       # named before the demand it is the program's; after, it reads the answer
            if producer is None or producer.start() > demand.start():
                return kind
    return None


def _cut(text: str, start: int, end: int) -> tuple[str, list[str]] | None:
    removed = [part for part in (text[:start].strip(), text[end:].strip()) if part]
    return (text[start:end], removed) if removed else None


def _one_object(text: str) -> tuple[str, list[str]] | None:
    try:
        json.loads(text)
        return None                                  # already nothing but JSON
    except json.JSONDecodeError:
        pass
    decoder, found, i = json.JSONDecoder(), [], 0
    while (match := _OPEN.search(text, i)) is not None:
        try:
            value, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            i = match.start() + 1
            continue
        found.append((match.start(), end, value))
        i = end
    if len(found) != 1 or not isinstance(found[0][2], dict):
        return None
    return _cut(text, found[0][0], found[0][1])


def _one_block(text: str) -> tuple[str, list[str]] | None:
    blocks = list(_FENCE.finditer(text))
    if len(blocks) != 1 or text.count("```") != 2:
        return None
    return _cut(text, blocks[0].start(), blocks[0].end())


def extract(text: str, kind: str) -> tuple[str, list[str]] | None:
    """(what to keep, the removed text before and after it), or None when there is nothing unambiguous to cut out."""
    return _one_object(text) if kind == "json" else _one_block(text)


class FormatGuard(AgentMiddleware):
    """Runs on the answer that is accepted: it comes before the checks that may send an answer back in the
    middleware list, and after_model hooks run in reverse order, so a reply that goes back is not cut."""

    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        last = run[-1]
        if len(run) < 2 or not _is_final(last) or not isinstance(last.content, str):
            return None
        kind = demands(_text(run[0]))
        cut = extract(last.content, kind) if kind else None
        if cut is None:
            return None
        kept, removed = cut
        runtime.stream_writer({"type": "check", "kind": "format", "demand": kind, "removed": removed})
        extra = {**last.additional_kwargs, ORIGINAL: last.content}
        return {"messages": [last.model_copy(update={"content": kept, "additional_kwargs": extra})]}
