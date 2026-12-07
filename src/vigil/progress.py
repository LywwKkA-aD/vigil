"""Notes on a run that is not getting anywhere: the third identical call that gave the same result each time, and
the third command in a row that failed. Under momentum a model repeats a call or retries variations of a failing
approach for many steps (one run spent 30 of 40 calls that way); a rule in the prompt alone did not stop it, a fact
about its own last results may. Both are counted from marks that vigil keeps on the run's tool results (see
annotate.py), so nothing carries over from one request to the next. At most MOST such notes per request."""
REPEAT = ("This is the third identical call, and it gave the same result each time: repeating it will not change the "
          "result. Use what you have, or change the command or its input.")
FAILING = ("Three commands in a row failed. Read the first error message in the output, then change the approach rather "
           "than retrying variations.")
MOST = 3
KINDS = ("repeat", "failing")


def progress_note(earlier: list[dict], now: dict) -> tuple[str, str] | None:
    """(kind, note) for the result marked `now`, or None. `earlier`: the marks of this request's earlier tool
    results, oldest first. A mark has "call" (name and arguments), "same" (the result's digest), "failed" (commands
    only), "wrote" (a file written or edited) and "notes" (the kinds of notes appended to it)."""
    if sum(kind in KINDS for mark in earlier for kind in mark.get("notes", ())) >= MOST:
        return None
    # a file written or edited since (by another call) is a changed input: a test run again after each edit is no repeat
    since = next((earlier[i + 1:] for i in range(len(earlier) - 1, -1, -1)
                  if "wrote" in earlier[i] and earlier[i].get("call") != now["call"]), earlier)
    if sum(mark.get("call") == now["call"] and mark.get("same") == now["same"] for mark in since) == 2:
        return "repeat", REPEAT
    if now.get("failed"):
        streak = 1
        for mark in reversed(earlier):
            if "failed" not in mark:            # not a command
                continue
            if not mark["failed"]:
                break
            streak += 1
        if streak == 3:
            return "failing", FAILING
    return None
