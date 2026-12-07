"""Run one request to its end without a terminal: for scripts, measurements and CI."""
import time

from vigil.config import Config
from vigil.events import UNREACHABLE
from vigil.remote import RemoteError
from vigil.session import Session

NO_TERMINAL = "Not approved: this run has no terminal, so nobody can approve commands outside the sandbox."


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


async def run_task(cfg: Config, text: str) -> dict:
    """Returns {answer, error, events, model_calls, tool_calls, wall_s, usage, session, unreachable}.
    `error` is set when the run failed or stopped short of an answer (cut off, step limit, broken tool calls)."""
    started = time.monotonic()
    events: list[dict] = []
    try:
        async with Session.open(cfg, interactive=False) as session:
            stream = session.send(text)
            while True:
                round_events = [event async for event in stream]
                events += round_events
                waiting = [e for e in round_events if e["type"] == "approval_request"]
                if not waiting or round_events[-1].get("reason") != "approval":
                    break
                stream = session.resume({e["id"]: {"type": "reject", "message": NO_TERMINAL} for e in waiting})
            session_id = session.id
    except RemoteError as problem:
        return {"answer": "", "error": str(problem), "unreachable": True, "session": None, "model_calls": 0, "tool_calls": 0,
                "wall_s": round(time.monotonic() - started, 2), "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "events": []}
    errors = [e["text"] for e in events if e["type"] == "error"]
    notices = [e["text"] for e in events if e["type"] == "notice"]
    joined = coalesce(events)
    # The answer is the model's text after its last tool step; stop messages and errors are not answers.
    last_step = max((i for i, e in enumerate(joined) if e["type"] in ("tool_call", "tool_result")), default=-1)
    texts = [e["text"] for e in joined[last_step + 1:] if e["type"] == "text"]
    usage = [e for e in events if e["type"] == "usage"]
    return {
        "answer": "" if errors else "".join(texts),
        "error": (errors or notices or [None])[-1],
        "unreachable": bool(errors) and errors[-1] == UNREACHABLE.format(url=cfg.base_url),
        "session": session_id,
        "model_calls": len(usage),
        "tool_calls": sum(1 for e in events if e["type"] == "tool_call"),
        "wall_s": round(time.monotonic() - started, 2),
        "usage": {"prompt_tokens": max((u["prompt_tokens"] or 0 for u in usage), default=0),
                  "completion_tokens": sum(u["completion_tokens"] or 0 for u in usage)},
        "events": joined,
    }
