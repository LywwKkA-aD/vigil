# vigil

A terminal agent for DevSecOps work on a local model (OpenAI-compatible server), built on LangChain / LangGraph.
User guide: `docs/guide.md`. Design: `docs/design.md`. First plan and its record of decisions: `docs/plans/`.

Status: core, terminal, context compaction, long runs (step budget, thinking sent back), instruction files, skills,
hints on tool results, answer checks, the connection to a remote model machine and the document index (`lookup`) are
built and tested. The test suite runs against scripted mocks of the model and embedding servers;
`tools/live_check.py` and `tools/live_soak.py` walk through the terminal program on the real model. Two bug hunts
went over the program for crashes, hangs, lost work and unapproved actions. Retrieval is measured in
`docs/retrieval-measurement.md`.

![the terminal program](docs/screenshots/ember-4-answer.png)

## Run

    uv run vigil                      # terminal, in the current directory
    uv run vigil --workspace DIR -c   # another directory, continue its last session
    uv run vigil run --task FILE --json out.json    # one request, no terminal (exit 0 answer, 1 stopped/failed, 2 server down)
    uv run vigil doctor               # is this machine ready?
    uv run vigil tools [install]      # which command-line tools the sandbox has; install the missing ones (Homebrew)
    uv run vigil skills               # the skills a session here would offer
    uv run vigil docs add DIR [--name NAME]   # index a directory of Markdown, HTML, text (PDF with pypdf installed)
    uv run vigil docs list | remove NAME | reindex [NAME...]

    uv run vigil model status         # the model servers: start | stop | status (your models_command)

In the terminal: Enter sends, Alt-Enter (or Ctrl-J) starts a new line, Esc or Ctrl-C stops a running answer,
`/compact` or `/model`, `/help` lists the commands. Keys typed while vigil is busy are dropped, so nothing typed ahead
can answer an approval question.

## Settings

`~/.config/vigil/config.toml`, or `--set key=value` on the command line. The keys and their defaults are the fields of
`Config` in `src/vigil/config.py`, for example:

    base_url = "http://127.0.0.1:8091/v1"
    reasoning_effort = "high"        # off | high | xhigh
    run_timeout = 120                # seconds per command
    request_timeout = 1800           # seconds the model server may stay silent before a request is given up
    check_requirements = false       # second check of the answer against the request's requirements
    embed_url = "http://127.0.0.1:8092/v1"   # embedding server (OpenAI-style /embeddings) for the document index
    embed_model = "Qwen3-Embedding-0.6B"

    theme = "ember"                  # ember | ember-light | terminal (also /theme in the program)
    context_tokens = 131072          # the model server's context size
    compact_at = 0.75                # share of the context at which the older part is replaced by a summary
    run_limit = 150                  # model calls per request; a checkpoint every 25, the last one is always the answer
    send_thinking = "all"            # all | off: earlier replies go back to the server with their thinking
    tool_dirs = "auto"               # extra programs for the sandbox: auto (Homebrew) | off | absolute directories
    hints = "on"                     # on | off: short facts appended to tool results (syntax errors, what to do instead)
    answer_checks = true             # the answer's format and the files the request asked for are checked
    instructions = "all"             # all | user | off: instruction files (workspace files only after /trust)
    skills = "all"                   # all | builtin | off
    remote = "none"                  # or a host alias from ~/.ssh/config: the machine that serves the models
    models_command = ""              # e.g. "~/Llm/run/models.sh": takes start | stop | status

With `remote` set, vigil opens one SSH connection to that host and forwards the model ports to 127.0.0.1 here; the
servers there keep listening on 127.0.0.1 only. `vigil doctor` checks the connection.

State (sessions, checkpoints, logs) lives in `~/.local/state/vigil`, private to the user (`VIGIL_STATE_DIR` moves it).
The document index is one SQLite file, `~/.local/share/vigil/index.db` (`VIGIL_DATA_DIR` moves it).

## What the model can do

- read and change files in the workspace (`.git` and `.env*` are refused);
- `run`: any bash command in a sandbox (bubblewrap): no network, only the workspace and a private `/tmp` writable,
  time, memory and process limits; extra tools come read-only from `tool_dirs`;
- `run_host`: a command outside the sandbox, only after you approve the exact command;
- `skill`: load a short procedure for a kind of work (code verification, rule evaluation, reports, config audits; your
  own in `~/.config/vigil/skills/`);
- `lookup`: search the document index (vectors, keywords and exact identifiers such as `T1003.001` or `--unshare-all`,
  fused by reciprocal rank). Passages come back as quoted material with source and section. Without the embedding
  server it searches keywords and identifiers only and says so.

## Document corpus

    uv run python tools/fetch_corpus.py --dest DIR          # Kubernetes security, ATT&CK, OWASP, CWE, man pages,
                                                            # AWS and Azure security guides; DIR/manifest.json
    for s in k8s attack owasp cwe man aws azure; do uv run vigil docs add DIR/$s --name $s; done
    uv run python tools/measure_retrieval.py --questions tools/retrieval_questions.json

Building the vectors loads the embedding server fully; on one GPU the chat model answers several times slower
meanwhile, so index when the model is not needed.

## Tests

    uv run pytest -q

One test is left out of the default run because it makes the kernel kill a process (the desktop shows a memory
warning each time): `uv run pytest -m oom` runs it; do that after changing `src/vigil/sandbox.py`. `uv run pytest -m live`
runs the test against the real embedding server.

Everything runs against `tests/mockserver.py`; no model and no GPU are needed. `tests/test_app.py` drives the real
program in a pseudo-terminal.

## Licence and credits

MIT, see `LICENSE`. Contributors: see `CONTRIBUTORS.md`.
The project is young: expect changes, and no CI runs here, so run the tests yourself before relying on a commit.
