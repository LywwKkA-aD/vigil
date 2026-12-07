# vigil core and terminal (no GPU) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The agent core, headless runner and terminal UI of `vigil`, working end to end against a scripted mock of the model server, so that the first session with the real model only has to confirm behaviour.

**Architecture:** One asyncio process. `langchain.agents.create_agent` with their middleware (approvals, limits, tool errors, retry) and deepagents' file tools; our own model client, tool-call repair, bwrap shell backend, checks, event stream, audit log and UI. The UI and the headless runner consume the same event dicts.

**Tech Stack:** Python 3.13 (uv), langchain 1.5.2, langchain-core 1.9.2, langchain-openai 1.8.7, langgraph 1.2.25, langgraph-checkpoint-sqlite 3.1.3, deepagents 0.7.46 (components only), prompt_toolkit 3.0.53, rich 15.0.0, pytest + pytest-asyncio.

**Spec:** `docs/design.md`

## Global Constraints

- Everything in English: interface text, code, comments, commit messages, documents.
- No network access in tests or at run time except the configured model endpoint on 127.0.0.1. `LANGSMITH_TRACING=false` and `LANGGRAPH_STRICT_MSGPACK=true` are set by the program before any langchain import.
- Async API only: `ainvoke` / `astream`, `AsyncSqliteSaver`. Never the sync graph methods.
- The GPU is not used by this plan: every test runs against `tests/mockserver.py`.
- The system prompt and the tool list are byte-identical for the whole session; history is append-only.
- Paths: state `~/.local/state/vigil/` (overridable by `VIGIL_STATE_DIR`), files mode 0600.
- Not in this plan (later plans, they need the card or the laptop): document index and `lookup`, compaction, SSH tunnel and model control, the second task set and all measurements.

## Review Focus

1. A tool call cut off by `max_tokens` (stream and non-stream): must not execute; the model is re-asked in the same turn.
2. Tool-call ids empty or repeated across calls: approvals and tool results must still pair up.
3. A command that never ends or prints megabytes: killed at the timeout, output capped, the session continues.
4. Terminal control sequences in model text or tool output: never reach the terminal.
5. The model server not running: a plain message, no traceback, the session survives.

Each has a test in the task that owns the code (tasks 2, 2, 4, 9, 7).

---

### Task 1: Skeleton, config, mock server

**Files:** `src/vigil/__init__.py`, `src/vigil/config.py`, `tests/mockserver.py`, `tests/conftest.py`, `tests/test_mockserver.py`

**Produces:**
- `vigil.config.Config` (dataclass): `base_url="http://127.0.0.1:8091/v1"`, `model="qwen4"`, `reasoning_effort="high"`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `max_tokens=16000`, `context_tokens=180224`, `run_limit=40`, `run_timeout=120`, `workspace: Path`, `state_dir: Path`, `engine="strata"|"llamacpp"`, `ask_writes=False`, switches `check_ran_code=True`, `check_requirements=False`; `Config.load(path: Path | None, **overrides) -> Config` reading TOML.
- `tests.mockserver.MockServer(script: list[dict])`: aiohttp-free `asyncio` HTTP server on an ephemeral port; each POST `/v1/chat/completions` pops the next scripted reply; reply keys `content`, `reasoning`, `tool_calls` (list of `{id,name,arguments}` with `arguments` a raw string), `finish_reason`, `status`, `usage`; honours `"stream": true` (SSE, arguments split into chunks, reasoning before content); records every request body in `.requests`. Fixture `mock_server` in `conftest.py`.

- [ ] Test: non-stream and stream replies arrive with the scripted fields; `.requests` holds the bodies.
- [ ] Implement, run, commit.

### Task 2: Model client

**Files:** `src/vigil/model.py`, `tests/test_model.py`

**Produces:** `vigil.model.LocalChat(ChatOpenAI)` and `make_model(cfg: Config) -> LocalChat`.
- `additional_kwargs["reasoning_content"]` kept for stream and non-stream.
- Tool calls with an empty id, or an id already used in this response, get `call_<uuid4 hex[:24]>`.
- Truncation guard: when `finish_reason == "length"`, every tool call of that message moves to `invalid_tool_calls` with error `"truncated by max_tokens"`; arguments that are not strict JSON objects are invalid too (stream path included).
- Request carries `reasoning_effort`, `temperature`, `top_p`, `top_k` at top level (`extra_body`); for `engine="llamacpp"` the level goes as `chat_template_kwargs={"reasoning_effort": ...}`. `use_responses_api=False`, `stream_usage=True`.

- [ ] Tests: reasoning kept (both paths); empty and duplicate ids replaced and unique; truncated call (both paths) lands in `invalid_tool_calls`, `tool_calls == []`; request body fields.
- [ ] Implement, run, commit.

### Task 3: Tool-call repair middleware

**Files:** `src/vigil/repair.py`, `tests/test_repair.py`

**Produces:** `vigil.repair.ToolCallRepair(max_retries: int = 2)` (`AgentMiddleware`).
- `awrap_model_call`: if the reply has no valid tool call and its `reasoning_content` or content contains `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` naming a declared tool with JSON-object arguments, promote it to `tool_calls` (fresh id) and record `repaired_from="reasoning"|"content"` in `additional_kwargs`.
- `aafter_model` (`can_jump_to=["model"]`): if the last AI message has `invalid_tool_calls` and no valid ones, append one `ToolMessage` per invalid call (`status="error"`, the parse error and "send the call again with complete JSON arguments") and jump to the model; after `max_retries` consecutive repairs in one run, stop jumping and let the turn end with a visible error message.

- [ ] Tests (agent built with `create_agent` + mock): broken JSON then a good call -> the tool runs in the same run, 2 requests; three broken in a row -> run ends, last message says the model kept sending broken tool calls; call inside reasoning is executed.
- [ ] Implement, run, commit.

### Task 4: Sandbox shell backend

**Files:** `src/vigil/sandbox.py`, `tests/test_sandbox.py`

**Produces:** `vigil.sandbox.SandboxShellBackend(LocalShellBackend)`; constructor `(workspace: Path, *, timeout=120, max_output_bytes=100_000)`; `execute` wraps the command as
`bwrap --unshare-all --die-with-parent --new-session --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /run --tmpfs /home --tmpfs /root --bind <ws> <ws> --chdir <ws> --clearenv --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME <ws> --setenv LANG C.UTF-8 -- /bin/sh -c <command>` (the workspace bind comes after the home tmpfs so a workspace under /home stays visible). `sandbox_available() -> bool`.

- [ ] Tests (skipped when `bwrap` is missing): write inside the workspace works; write to `/etc` and to the real home fails; `curl`/socket connect fails (no network); `sleep 30` with `timeout=2` returns within 5 s with a timeout marker; 5 MB of output is capped; environment has no `SSH_AUTH_SOCK`.
- [ ] Implement, run, commit.

### Task 5: Agent assembly

**Files:** `src/vigil/agent.py`, `src/vigil/prompts.py`, `src/vigil/hosttool.py`, `tests/test_agent.py`

**Produces:**
- `vigil.prompts.SYSTEM_PROMPT: str` (static).
- `vigil.hosttool.make_run_host(workspace: Path, timeout: int) -> BaseTool` named `run_host(command: str)`: runs outside the sandbox with the user's environment in the workspace.
- `vigil.agent.build_agent(cfg: Config, checkpointer, *, model: LocalChat | None = None, session_allow: set[tuple[str, str]] | None = None)` returning the compiled graph. Middleware order: `ToolCallRepair`, `FilesystemMiddleware(backend=SandboxShellBackend, tools=["ls","read_file","write_file","edit_file","glob","grep","execute"], permissions=[deny /.git/**, **/.env*])`, `HumanInTheLoopMiddleware({"run_host": {"allowed_decisions": ["approve","reject"], "when": not-in-session_allow}, + write_file/edit_file when cfg.ask_writes}, interrupt_mode="per_call")`, `ModelCallLimitMiddleware(run_limit=cfg.run_limit)`, `ToolErrorMiddleware()`, `ModelRetryMiddleware(max_retries=2, retry_on=connection errors only)`, then the checks of task 6.

- [ ] Tests with the mock: a scripted run (write_file, execute, final answer) leaves the file in the workspace; every request's `messages` is a prefix of the next and `tools` identical; `run_host` interrupts, `Command(resume=approve)` runs it, reject returns the rejection to the model; an approved pair in `session_allow` does not interrupt; the 41st model call ends the run with the limit message; reading `.env` is refused.
- [ ] Implement, run, commit.

### Task 6: Checks

**Files:** `src/vigil/checks.py`, `tests/test_checks.py`

**Produces:**
- `RanCodeCheck()` middleware: `aafter_model` (`can_jump_to=["model"]`); when the final AI message (no tool calls) contains a fenced code block or the run wrote/edited a file, and no `execute` call happened after the last `write_file`/`edit_file` (or at all, for answer-only code), append a human-role note asking to run it and jump back; at most once per run.
- `RequirementCheck(model)` middleware: `abefore_agent` extracts requirements (one model call, JSON list of strings, tolerant parser) into state key `requirements`; `aafter_model` on the final answer asks a fresh-context grader (system + request + list + answer only) for `[{"item","met","evidence"}]`; unmet items go back as one note; at most 2 rounds per run. Emits custom stream events `requirements` and `check`.

- [ ] Tests: code answer without execution -> one extra model call with the note; with an execution after the last edit -> none; grader marks an item unmet -> note sent, second pass ends the run; malformed grader JSON -> treated as "no verdict", run ends normally.
- [ ] Implement, run, commit.

### Task 7: Events, session, audit log

**Files:** `src/vigil/events.py`, `src/vigil/session.py`, `tests/test_session.py`

**Produces:**
- `vigil.events.stream_events(agent, input, config) -> AsyncIterator[dict]` over `astream(stream_mode=["messages","updates","custom"])`; event dicts with `type` in `thinking_delta`, `text_delta`, `tool_call`, `tool_result`, `approval_request`, `requirements`, `check`, `usage`, `error`, `done`; `usage` carries `prompt_tokens`, `completion_tokens`, `tok_per_s`, `first_token_s`.
- `vigil.session.Session` : `open(cfg, session_id: str | None, continue_last: bool) -> Session` (async context manager owning the `AsyncSqliteSaver` at `<state>/checkpoints.sqlite` and the JSONL log `<state>/sessions/<id>.jsonl`, both 0600); `send(text) -> AsyncIterator[dict]`; `resume(decision: dict) -> AsyncIterator[dict]`; `undo() -> bool` (back to the checkpoint before the last user message); `retry() -> AsyncIterator[dict]`; `cancel()`; every event is appended to the log. Connection errors to the model become one `error` event with the text `model server is not reachable at <url>; start it with /model start`.

- [ ] Tests: events for a scripted run arrive in order and are all in the JSONL; a second `Session.open(..., continue_last=True)` sees the earlier messages; `undo` removes the last exchange; an approval pending at close is offered again after reopen; mock down -> one `error` event, session usable afterwards; log and db modes are 0600.
- [ ] Implement, run, commit.

### Task 8: Headless runner and CLI entry

**Files:** `src/vigil/headless.py`, `src/vigil/cli.py`, `tests/test_headless.py`

**Produces:** `vigil run --task <file|-> [--workspace DIR] [--json OUT] [--set key=value ...]` : runs one request to completion (approvals auto-rejected), prints the final answer, writes `{answer, events, model_calls, tool_calls, wall_s, usage}`; `vigil` with no subcommand starts the terminal; `vigil doctor`. `python -m vigil` works.

- [ ] Tests: `vigil run` against the mock returns the scripted answer and a JSON with the counts; exit code 2 with a plain message when the model is unreachable.
- [ ] Implement, run, commit.

### Task 9: Terminal UI

**Files:** `src/vigil/ui/sanitize.py`, `src/vigil/ui/render.py`, `src/vigil/ui/app.py`, `src/vigil/ui/commands.py`, `tests/test_ui.py`

**Produces:**
- `sanitize(text: str) -> str`: removes ESC/CSI/OSC sequences and C0/C1 controls except `\n` and `\t`.
- `Renderer(console: rich.console.Console)`: `feed(event: dict)`; prints finished blocks once (tool lines `● name args  ✔/✘ time`, diffs for edits, collapsed requirement/check lines, the answer as Markdown), keeps one live tail for streaming text and the `thinking… N tokens` line; `status_line(state) -> str` = `<model> <effort> │ context <used>K / <max>K │ <n> tok/s │ first token <s> s`.
- `App(cfg)`: prompt_toolkit `PromptSession` (multi-line with Alt-Enter or paste, history file in state dir, bottom toolbar = status line); Esc / Ctrl-C during an answer cancels the run; approval prompt showing the exact command and the workspace, answers `y`, `n`, `a` (allow this exact command for the session), or free text as a note for the model.
- Commands: `/effort off|high|xhigh`, `/thinking on|off`, `/undo`, `/retry`, `/context`, `/new`, `/resume [id]`, `/help`, `/quit`; `/model` and `/compact` print "not available yet".

- [ ] Tests: `sanitize` strips `\x1b[31m`, OSC 8 links, `\x1b]0;title\x07`, bare `\r` and `\x07`; rendering a scripted event list to a recording console contains each tool line once, the answer text, and no escape bytes that came from the events; status line format; command parser.
- [ ] Manual check in a pty (`script`-driven) against the mock: one full exchange with an approval.
- [ ] Implement, run, commit.

### Task 10: `vigil doctor`

**Files:** `src/vigil/doctor.py`, `tests/test_doctor.py`

**Produces:** `run_checks(cfg) -> list[Check]` with `name`, `ok`, `detail`: python version, bwrap present, sandbox has no network, `rg` present, state dir writable with mode 0700, model endpoint answering (`/v1/models`), tracing off. Exit code 1 if any required check fails.

- [ ] Tests: with the mock up, all pass; with it down, the endpoint check fails with the plain message and the others still report.
- [ ] Implement, run, commit.
