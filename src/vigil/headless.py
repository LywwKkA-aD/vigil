"""Run one request to its end without a terminal: for scripts, measurements and CI."""
import re
import sys
import time

from vigil.config import Config
from vigil.events import UNREACHABLE
from vigil.refusal import NO_TERMINAL, NO_TERMINAL_CALL
from vigil.remote import RemoteError
from vigil.session import Session
from vigil.ui.sanitize import sanitize

_LOADED = re.compile(r"Skill (\S+) loaded\.")       # the first words of a skill tool result that carries a body


def coalesce(events: list[dict]) -> list[dict]:
    """Join consecutive text and thinking deltas into single `text` / `thinking` events."""
    out: list[dict] = []
    for event in events:
        if event["type"] in ("text_delta", "thinking_delta"):
            kind = event["type"].removesuffix("_delta")
            if out and out[-1]["type"] == kind:
                out[-1]["text"] += event["text"]
            else:
                out.append({"type": kind, "text": event["text"]})
        else:
            out.append(event)
    return out


async def run_task(cfg: Config, text: str, skills=()) -> dict:
    """Returns {answer, error, events, model_calls, tool_calls, wall_s, usage, session, unreachable, skills}.
    `error` is set when the run failed or stopped short of an answer (cut off, step limit, broken tool calls).
    `skills`: names of skills to pin to the request (vigil run --skill)."""
    started = time.monotonic()
    events: list[dict] = []
    catalogue: list[str] = []
    opened = False
    try:
        async with Session.open(cfg, interactive=False) as session:
            opened = True
            _warn_at_start(session)
            catalogue = [f.name for f in session.frame.skills]
            unknown = session.unknown_skills([n.strip().lower() for n in skills])
            if unknown:
                return {"answer": "", "error": f"no skill named {', '.join(unknown)} (skills: {', '.join(catalogue) or 'none'})",
                        "unreachable": False, "session": session.id, "model_calls": 0, "tool_calls": 0,
                        "wall_s": round(time.monotonic() - started, 2), "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                        "events": [], "skills": {"catalogue": catalogue, "pinned": [], "hinted": [], "loaded": []}}
            stream = session.send(text, skills=skills)
            while True:
                round_events = [event async for event in stream]
                events += round_events
                waiting = [e for e in round_events if e["type"] == "approval_request"]
                if not waiting or round_events[-1].get("reason") != "approval":
                    break
                stream = session.resume({e["id"]: {"type": "reject", "message": NO_TERMINAL if e.get("name") == "run_host" else NO_TERMINAL_CALL}
                                         for e in waiting})
            session_id = session.id
    except RemoteError as problem:
        return _not_started(str(problem), started, unreachable=True)
    except ValueError as problem:                     # e.g. a damaged checkpoint database
        if opened:
            raise
        return _not_started(str(problem), started, unreachable=False)
    except OSError as problem:
        if opened:
            raise
        return _not_started(f"cannot start: {problem}", started, unreachable=False)   # e.g. the state directory
    errors = [e["text"] for e in events if e["type"] == "error"]
    notices = [e["text"] for e in events if e["type"] == "notice"]
    joined = coalesce(events)
    # The answer is the final reply as it stands at the end of the run (a check may have replaced it or asked for a new
    # one), not the text that streamed past; stop messages and errors are not answers.
    answers = [e["text"] for e in events if e["type"] == "answer"]
    usage = [e for e in events if e["type"] == "usage"]
    return {
        "answer": "" if errors or not answers else answers[-1],
        "error": (errors or notices or [None])[-1],
        "unreachable": bool(errors) and errors[-1] == UNREACHABLE.format(url=cfg.base_url),
        "session": session_id,
        "model_calls": len(usage),
        "tool_calls": sum(1 for e in events if e["type"] == "tool_call"),
        "wall_s": round(time.monotonic() - started, 2),
        "usage": {"prompt_tokens": max((u["prompt_tokens"] or 0 for u in usage), default=0),
                  "completion_tokens": sum(u["completion_tokens"] or 0 for u in usage)},
        "events": joined,
        "skills": _skills(catalogue, events),
        # problems with the requested or written files that could no longer go back to the model: the answer stands,
        # and whoever reads the result is told
        "left": [str(item) for e in events if e["type"] == "check" and e.get("left") for item in e.get("unmet") or []],
        # the web sources of the answer, as vigil knows them (see vigil.web.cited); None when the request used no web
        "sources": next(({k: v for k, v in e.items() if k != "type"} for e in reversed(events) if e["type"] == "sources"), None)
                   if answers and not errors else None,
    }


def _warn_at_start(session: Session) -> None:
    """The warnings of the interactive start-up report (untrusted workspace files, skills that cannot be read, ...) on
    standard error: standard output carries the answer. File and folder names come from the repository: sanitised."""
    for line, warn in [*session.skills.report(), *session.instructions.report()]:
        if warn:
            try:
                print(f"vigil: note: {sanitize(line)}", file=sys.stderr, flush=True)
            except (OSError, ValueError, AttributeError):        # standard error closed or gone: the run goes on
                return


def _not_started(error: str, started: float, unreachable: bool) -> dict:
    """The result of a run that never reached the model: `session` stays None."""
    return {"answer": "", "error": error, "unreachable": unreachable, "session": None, "model_calls": 0, "tool_calls": 0,
            "wall_s": round(time.monotonic() - started, 2), "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "events": [], "left": []}


def _skills(catalogue: list[str], events: list[dict]) -> dict:
    """For measurements: the catalogue, what was pinned or hinted, and what the model loaded with the skill tool."""
    told = next((e for e in events if e["type"] == "skills"), {})
    loaded = [found[1] for e in events if e["type"] == "tool_result" and e.get("name") == "skill"
              and (found := _LOADED.match(e["text"]))]
    return {"catalogue": catalogue, "pinned": told.get("pinned", []), "hinted": told.get("hinted", []),
            "loaded": list(dict.fromkeys(loaded))}
