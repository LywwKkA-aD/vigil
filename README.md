# vigil

A terminal agent for DevSecOps work on a local model (OpenAI-compatible server), built on LangChain / LangGraph.
Design: `docs/design.md`. First plan and its record of decisions: `docs/plans/`.

Status: core and terminal are built and tested against a scripted mock of the model server. Not yet run against the
real model; no document lookup, no context compaction, no model control yet (later plans).

## Run

    uv run vigil                      # terminal, in the current directory
    uv run vigil --workspace DIR -c   # another directory, continue its last session
    uv run vigil run --task FILE --json out.json    # one request, no terminal (exit 0 answer, 1 stopped/failed, 2 server down)
    uv run vigil doctor               # is this machine ready?

In the terminal: Enter sends, Alt-Enter (or Ctrl-J) starts a new line, Esc or Ctrl-C stops a running answer,
`/help` lists the commands.

## Settings

`~/.config/vigil/config.toml`, or `--set key=value` on the command line. The keys and their defaults are the fields of
`Config` in `src/vigil/config.py`, for example:

    base_url = "http://127.0.0.1:8091/v1"
    reasoning_effort = "high"        # off | high | xhigh
    run_timeout = 120                # seconds per command
    check_requirements = false       # second check of the answer against the request's requirements

State (sessions, checkpoints, logs) lives in `~/.local/state/vigil`, private to the user.

## What the model can do

- read and change files in the workspace (`.git` and `.env*` are refused);
- `run`: any command in a sandbox (bubblewrap): no network, only the workspace writable, time, memory and process limits;
- `run_host`: a command outside the sandbox, only after you approve the exact command.

## Tests

    uv run pytest -q

One test is left out of the default run because it makes the kernel kill a process (the desktop shows a memory
warning each time): `uv run pytest -m oom` runs it; do that after changing `src/vigil/sandbox.py`.

Everything runs against `tests/mockserver.py`; no model and no GPU are needed. `tests/test_app.py` drives the real
program in a pseudo-terminal.
