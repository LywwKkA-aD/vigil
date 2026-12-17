"""ThinkingCut: an answer given because the model server cut the thinking short.

A server with a limit on the thinking of one step ends a too long thinking itself, with a sentence in the model's
voice ("I have thought about this long enough; time to give my answer."). In the middle of a long task the model takes
that sentence at its word: it hands in a plan or a status as the final answer and the run ends with the work undone.
Measured on the task sets (2026-12-10): a fleet task ended after 27 of 150 model calls with nothing written, an
incident task at call 105 with "I've hit my budget"; in fourteen other runs the model went on with a tool call after
the same sentence.

So a final answer whose thinking ends with that sentence goes back, at most twice in a run and only while two model
calls remain: the note says what the limit is and what it is not, and asks for the next tool call if the request is
not done. An answer that was really the end costs one more model call."""
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from vigil.checks import NOTE, _is_final, _notes, _run_messages, steps_left
from vigil.thinking import KEY

KIND = "thinking_cut"
MOST = 2                   # times an answer goes back for this in one run
# The sentences servers end a cut thinking with (Strata's thinking budget). Another server's sentence is named in the
# settings (thinking_cut_mark).
MARKS = ("I have thought about this long enough; time to give my answer.",)
UNMET = "the answer came right after the server cut the thinking short"
TOLD = ("Before this answer is accepted: your thinking for it was stopped by the model server's limit on thinking in "
        "one step. That limit is not the step budget of this run ({left} model calls are left) and says nothing about "
        "the work. If the request is done, give the final answer again. If it is not, do not hand in a plan or a "
        "status: go on with the next tool call now, and think in smaller pieces from here (put the plan into a "
        "notes file in a few lines, then carry it out step by step).")

# In the middle of the work the same limit costs time: measured on two long runs (2026-12-11), 13 and 14 steps hit it,
# 31 % and 41 % of the run's time, and most of them came in a row. Each time the model planned a whole piece of work
# in its head ("Let me write the remediation files now. Let me plan each host"), was stopped, ran one more look-up
# instead of writing, and planned the same thing again on a later step. So the first tool result of such a step says
# what happened and what to do with what was worked out (thinking_cut_note; stored with the result, never rewritten).
STEP = "thinking_cut"      # the kind of this note among a tool result's notes (annotate.py)
MOST_STEPS = 6             # such notes in one run
SOON = 3                   # steps: a cut this soon after the last note is the same plan again
FIRST = ("The thinking before this call was stopped by the model server's limit on the thinking of one step. That limit "
         "does not move, and it is not the step budget of this run. What you worked out there is kept above and you can "
         "rely on it: do not work it out again. Write it down now, a few lines for each decision, in a notes file under "
         "/tmp, then write the files one at a time, each right after you decide on it. Settle what is still in doubt "
         "with a command, not in your head.")
AGAIN = ("The thinking before this call was stopped by the server's limit again, {steps} after the last time. A plan for "
         "the whole piece of work does not fit into the thinking of one step. On the next step take one part only (one "
         "host, one file, one question), write that part to its file, and go on to the next part after that.")


def step_note(run: list, call_id, more: tuple = (), mark: str = "") -> str | None:
    """The note for a tool result of the latest step when that step's thinking was cut short: for its first call only,
    at most MOST_STEPS times in a run, in other words when the last such note was SOON steps ago or less. `run`: the
    messages of the current request; `mark`: where a tool result keeps the kinds of its notes."""
    replies = [m for m in run if isinstance(m, AIMessage)]
    if not replies or not replies[-1].tool_calls or replies[-1].tool_calls[0].get("id") != call_id:
        return None
    if not cut_short(replies[-1].additional_kwargs.get(KEY), more):
        return None
    step, noted = -1, []
    for m in run:
        if isinstance(m, AIMessage):
            step += 1
        elif isinstance(m, ToolMessage) and STEP in ((m.additional_kwargs.get(mark) or {}).get("notes") or ()):
            noted.append(step)
    if len(noted) >= MOST_STEPS:
        return None
    since = step - noted[-1] if noted else None
    if since is not None and since <= SOON:
        return AGAIN.format(steps="1 step" if since == 1 else f"{since} steps")
    return FIRST


def cut_short(thinking, more: tuple = ()) -> bool:
    """Whether this thinking ends with a server's own closing sentence. `more`: sentences named in the settings."""
    if not isinstance(thinking, str):
        return False
    tail = " ".join(thinking[-400:].split())
    marks = [" ".join(mark.split()) for mark in (*MARKS, *more)]
    return any(mark and tail.endswith(mark) for mark in marks)


class ThinkingCut(AgentMiddleware):
    def __init__(self, limit: int, mark: str = "") -> None:
        super().__init__()
        self.limit = limit                         # model calls per run
        self.more = (mark,) if mark.strip() else ()    # the closing sentence of a server that is not known here

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        run = _run_messages(state["messages"])
        last = run[-1]
        left = steps_left(state, self.limit)
        if not _is_final(last) or left < 2 or _notes(run, KIND) >= MOST or not cut_short(last.additional_kwargs.get(KEY), self.more):
            return None
        runtime.stream_writer({"type": "check", "kind": KIND, "unmet": [UNMET]})
        return {"messages": [HumanMessage(TOLD.format(left=left), additional_kwargs={NOTE: KIND})], "jump_to": "model"}
