# vigil

A terminal agent for DevSecOps work on a local model (OpenAI-compatible server), built on LangChain / LangGraph.
Design: `docs/design.md`. First plan and its record of decisions: `docs/plans/`.

Status: core and terminal are built and tested against a scripted mock of the model server. Not yet run against the
real model; no context compaction and no model control yet (later plans). The document index and `lookup` are built
and measured (`docs/retrieval-measurement.md`).

## Run

    uv run vigil                      # terminal, in the current directory
    uv run vigil --workspace DIR -c   # another directory, continue its last session
    uv run vigil run --task FILE --json out.json    # one request, no terminal (exit 0 answer, 1 stopped/failed, 2 server down)
    uv run vigil doctor               # is this machine ready?
    uv run vigil docs add DIR [--name NAME]   # index a directory of Markdown, HTML, text (PDF with pypdf installed)
    uv run vigil docs list | remove NAME | reindex [NAME...]

In the terminal: Enter sends, Alt-Enter (or Ctrl-J) starts a new line, Esc or Ctrl-C stops a running answer,
`/help` lists the commands.

## Settings

`~/.config/vigil/config.toml`, or `--set key=value` on the command line. The keys and their defaults are the fields of
`Config` in `src/vigil/config.py`, for example:

    base_url = "http://127.0.0.1:8091/v1"
    reasoning_effort = "high"        # off | high | xhigh
    run_timeout = 120                # seconds per command
    check_requirements = false       # second check of the answer against the request's requirements
    embed_url = "http://127.0.0.1:8092/v1"   # embedding server (OpenAI-style /embeddings) for the document index
    embed_model = "Qwen3-Embedding-0.6B"

State (sessions, checkpoints, logs) lives in `~/.local/state/vigil`, private to the user (`VIGIL_STATE_DIR` moves it).
The document index is one SQLite file, `~/.local/share/vigil/index.db` (`VIGIL_DATA_DIR` moves it).

## What the model can do

- read and change files in the workspace (`.git` and `.env*` are refused);
- `run`: any command in a sandbox (bubblewrap): no network, only the workspace writable, time, memory and process limits;
- `run_host`: a command outside the sandbox, only after you approve the exact command;
- `lookup`: search the document index (vectors, keywords and exact identifiers such as `T1003.001` or `--unshare-all`,
  fused by reciprocal rank). Passages come back as quoted material with source and section. Without the embedding
  server it searches keywords and identifiers only and says so.

## Document corpus

    uv run python tools/fetch_corpus.py --dest DIR          # Kubernetes security, ATT&CK, OWASP, CWE, man pages,
                                                            # AWS and Azure security guides; DIR/manifest.json
    for s in k8s attack owasp cwe man aws azure; do uv run vigil docs add DIR/$s --name $s; done
    uv run python tools/measure_retrieval.py --questions tools/retrieval_questions.json

## Tests

    uv run pytest -q

One test is left out of the default run because it makes the kernel kill a process (the desktop shows a memory
warning each time): `uv run pytest -m oom` runs it; do that after changing `src/vigil/sandbox.py`. `uv run pytest -m live`
runs the test against the real embedding server.

Everything runs against `tests/mockserver.py`; no model and no GPU are needed. `tests/test_app.py` drives the real
program in a pseudo-terminal.
