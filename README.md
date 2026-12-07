# vigil

A terminal agent for DevSecOps work on a local model (OpenAI-compatible server), built on LangChain / LangGraph.
Design: `docs/design.md`. First plan and its record of decisions: `docs/plans/`.

Status: core, terminal, context compaction and the connection to a remote model machine are built and tested (the
test suite runs against a scripted mock of the model server; `tools/live_check.py` walks through the terminal program
on the real model). The document index (`lookup`) is being added.

![the terminal program](docs/screenshots/ember-4-answer.png)

## Run

    uv run vigil                      # terminal, in the current directory
    uv run vigil --workspace DIR -c   # another directory, continue its last session
    uv run vigil run --task FILE --json out.json    # one request, no terminal (exit 0 answer, 1 stopped/failed, 2 server down)
    uv run vigil doctor               # is this machine ready?

    uv run vigil model status         # the model servers: start | stop | status (your models_command)

In the terminal: Enter sends, Alt-Enter (or Ctrl-J) starts a new line, Esc or Ctrl-C stops a running answer,
`/help` lists the commands.

## Settings

`~/.config/vigil/config.toml`, or `--set key=value` on the command line. The keys and their defaults are the fields of
`Config` in `src/vigil/config.py`, for example:

    base_url = "http://127.0.0.1:8091/v1"
    reasoning_effort = "high"        # off | high | xhigh
    run_timeout = 120                # seconds per command
    request_timeout = 1800           # seconds the model server may stay silent before a request is given up
    check_requirements = false       # second check of the answer against the request's requirements

    theme = "ember"                  # ember | ember-light | terminal (also /theme in the program)
    context_tokens = 131072          # the model server's context size
    compact_at = 0.75                # share of the context at which the older part is replaced by a summary
    run_limit = 40                   # model calls per request; the last one is always spent on the answer
    remote = "none"                  # or a host alias from ~/.ssh/config: the machine that serves the models
    models_command = ""              # e.g. "~/Llm/run/models.sh": takes start | stop | status

With `remote` set, vigil opens one SSH connection to that host and forwards the model ports to 127.0.0.1 here; the
servers there keep listening on 127.0.0.1 only. `vigil doctor` checks the connection.

State (sessions, checkpoints, logs) lives in `~/.local/state/vigil`, private to the user.

## What the model can do

- read and change files in the workspace (`.git` and `.env*` are refused);
- `run`: any bash command in a sandbox (bubblewrap): no network, only the workspace and a private `/tmp` writable,
  time, memory and process limits;
- `run_host`: a command outside the sandbox, only after you approve the exact command.

## Tests

    uv run pytest -q

One test is left out of the default run because it makes the kernel kill a process (the desktop shows a memory
warning each time): `uv run pytest -m oom` runs it; do that after changing `src/vigil/sandbox.py`.

Everything runs against `tests/mockserver.py`; no model and no GPU are needed. `tests/test_app.py` drives the real
program in a pseudo-terminal.
