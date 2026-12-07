# A terminal agent for DevSecOps work on a local model: design

Date: 2026-12-07. Status: draft v2 for the owner's approval; nothing is built yet. Working name of the program: `vigil`
(changed in one place).

Background, with sources: `reports/cli-research-langchain.md`, `reports/cli-research-langgraph-features.md`,
`reports/cli-research-tui.md`, `reports/cli-research-rag.md` (its addendum has the measurements made on the PC),
`reports/pc-report.md` (model measurements).

Everything in the project is in English: interface, code, comments, commit messages, documents.

## 1. Why

The owner is a senior DevSecOps engineer on the blue-team side. Existing terminal agents (opencode, Mistral Vibe,
LangChain's own Deep Agents Code) are too large and opaque. The owner wants a tool of their own that:

- works with the local model (Qwen4-35B-A3B, SC117 build, thinking `high`) and is shaped for DevSecOps work;
- is **stable**: the owner cannot stop to repair the tool in the middle of real work;
- gives the comfort features of the LangChain/LangGraph ecosystem (resume, approvals, undo, context management);
- solves hard tasks better than a single request to the same model.

Quality baseline: on the owner's set of 21 hard tasks with hidden tests a single request scores 15-18 (mean 17.2 over
six runs). The losses are of three kinds:

| Kind of miss | Lost per run | Countermeasure |
|---|---|---|
| Code never run against edge cases | 1.7 | run the code in a sandbox |
| A mis-recalled fact about a standard | 1.3 | retrieval from local documentation |
| An explicit constraint of the task ignored | 0.8 | requirement check |

"Think harder" is already measured and does not help: a self-check prompt, a second pass, `xhigh` and other
temperatures all stayed at 15-18.

## 2. Goals, non-goals, anti-goals

**Goals**

1. An agent with tools: read and edit files, run commands in a sandbox, look facts up in a local document index.
2. A measured gain on hard tasks: mean over three seeds of at least 19 of 21, and a gain in the same direction on a
   second task set that is never used during tuning.
3. A comfortable terminal on the laptop: streaming output, approvals, cancel, undo/retry, resume, status line.
4. Stability first: wherever LangGraph/LangChain has a maintained, tested piece that behaves correctly with a local
   model, use it; write our own code only where they have a gap. All versions pinned.
5. Every quality mechanism is switchable and measured separately. What does not move the score is removed.

**Non-goals for the first version**

- Full-screen mode, mouse, panes, several sessions at once, plugins, themes.
- Sub-agents, MCP, long-term memory across sessions, skills.
- Cloud models (possible later by changing the endpoint and model name).
- A reranker model (added only if retrieval measures as too imprecise).
- Automatic redaction of secrets in the logs.

**Anti-goals**

- Any outbound request the owner does not know about: no telemetry, update checks or automatic downloads.
- A command executed outside the sandbox without its exact text shown and approved.
- Rewriting earlier conversation history between turns, except at an explicit compaction.
- A turn that ends silently because the model wrote a broken or truncated tool call.
- A claimed quality gain that a measurement does not support.
- A dependency update that happens by itself.

## 3. Constraints

- **Two machines in one netbird network.** Laptop (Debian): the program, the owner's files, command execution, the
  sandbox and the document index. PC (Ubuntu, Intel Arc Pro B70 32 GB): the chat model and the embedding model, nothing
  else.
- **The model is not always running**: the same card is used for games. The program must start and stop the models on
  the PC and say plainly when they are not running.
- **Standing rule of the owner:** model servers listen on `127.0.0.1` only. The design keeps it (5.2).
- **System packages** on either machine are installed by the owner only. The laptop needs `bubblewrap`, `ripgrep`, `uv`.
- **Chat server (Strata):** OpenAI-compatible API; thinking arrives as `reasoning_content`; the level is the request
  field `reasoning_effort`; sampling 0.6 / 0.95 / 20. A continuing chat starts its next turn in about 1 s while the
  history is only appended to; a first read of 100K tokens takes about 38 s. Strata has no embeddings endpoint.
- **Strata sizes its caches from the VRAM that is free when it starts.** If too little is free it gives wrong answers
  with no error (reported upstream, Strata issue 8581). Anything else on the card must be loaded first and have a
  fixed size; the launcher refuses to serve when the engine reports experts missing from VRAM.
- **Spare engine:** llama.cpp `llama-server`, same API, thinking level through `chat_template_kwargs`.

## 4. Approaches considered

### 4.1 Which layer of the langchain-ai stack

`create_agent` is not an alternative to LangGraph: it builds an ordinary LangGraph graph, and all LangGraph runtime
features (SQLite checkpoints, interrupts that survive a restart, replay and fork, async cancel) were verified on it.

| | Layer | For | Against |
|---|---|---|---|
| 1 | Raw LangGraph `StateGraph`, own nodes | every byte under our control | their approvals, summarization, retries, limits and file tools are middleware and only work in `create_agent`; we would rewrite all of it. The silent stop on a broken tool call exists here too |
| **2** | **`langchain` v1 `create_agent` + middleware, plus a few `deepagents` components — chosen** | LangChain and LangGraph 1.x are long-term-support lines without breaking changes in minor releases; the comfort features plug in here | the stock model client drops `reasoning_content`; broken and truncated tool calls need our guard |
| 3 | `deepagents.create_deep_agent` as a whole | sub-agents, skills, memory out of the box | pre-1.0, 115 releases in 2026 with breaking minors; defaults do not fit a local model (summarization threshold above our context, rolling rewrite of old arguments) |

There is no fallback to a hand-written loop. If stage 0 shows that the layer breaks the server's conversation cache,
the fix goes into our model client subclass (it owns request serialization); if that fails, the question returns to
the owner.

### 4.2 Where the program runs

| | Scheme | Result |
|---|---|---|
| **A** | **Program on the laptop, the PC only serves models — chosen by the owner** | the tool acts where the work is; work credentials never reach the gaming PC |
| B | Program on the PC, laptop as a screen over SSH | comes for free: it is the same code, and it is how development and measurement are done |

### 4.3 Interface

`prompt_toolkit` + `Rich`, inline rendering (not full-screen), one process; the way Aider and mini-swe-agent work.
Rejected: Textual (development has nearly stopped; Mistral left it), OpenTUI and Ratatui (a second language and a second
process).

### 4.4 Retrieval

| | Approach | Result |
|---|---|---|
| 1 | Keyword search only (SQLite FTS5) | simplest; misses paraphrases and Russian questions against English documents |
| **2** | **Hybrid: embeddings + keyword + exact identifiers, one SQLite file — chosen** | the owner asked for RAG with the embedding model on the PC's card |
| 3 | A vector database server (Qdrant and similar) | a daemon to keep alive on the laptop; unnecessary at this size |

## 5. Design

### 5.1 Overview

```
laptop (Debian)                                        PC (Ubuntu, Arc B70)
┌──────────────────────────────────────────┐           ┌───────────────────────────────┐
│ terminal UI: prompt_toolkit + Rich       │           │ embedding server (llama.cpp)  │
│        ▲ events        │ commands        │           │   127.0.0.1:8092, started 1st │
│ agent core: langchain create_agent       │   SSH     │ chat server (Strata)          │
│   model client ──────────────────────────┼──tunnel───┼─▶ 127.0.0.1:8091, started 2nd │
│   middleware: approvals, limits, retry,  │ (netbird) │ launcher script               │
│     summarization, tool-call repair,     │           └───────────────────────────────┘
│     requirement check                    │
│ tools: files, run (bwrap), run_host,     │
│        lookup                            │
│ document index: one SQLite file          │
│ session state (SQLite) + audit log JSONL │
└──────────────────────────────────────────┘
```

One process on `asyncio`. The core knows nothing about the terminal: it emits a stream of events (plain dicts,
JSON-serialisable) and accepts commands. The terminal UI and the headless runner used for measurements are two
consumers of the same events.

### 5.2 Connection to the models

- The program opens one SSH connection to the PC over netbird and forwards two ports: chat (8091) and embeddings
  (8092), each from the laptop's `127.0.0.1` to the PC's `127.0.0.1`. The servers keep listening on `127.0.0.1` only;
  no API key is needed.
- The same connection controls the models: start, stop, status.
- The PC's address comes from a host alias in the owner's `~/.ssh/config`. No addresses or host names in the code or
  the repository.
- On the PC itself no tunnel is needed (`remote = "none"`).
- Alternative, not chosen, possible on the owner's word: the servers listen on the netbird address with an API key.
  Simpler, but it changes the standing rule.

### 5.3 Models on the PC

Measured on 2026-12-07 (addendum of `reports/cli-research-rag.md`):

- Embedding model: Qwen3-Embedding-0.6B, Q8_0 GGUF, served by the llama.cpp SYCL build already on the PC:
  `llama-server --embedding --pooling last --fit off -ngl 99 --no-webui -c 2048 -np 1 -b 2048 -ub 2048`.
  1.3 GiB of VRAM after a maximum-size request, about 23,000 tokens/s, vectors match a CPU reference (cosine 0.9995).
  Inputs are limited to 2,048 tokens.
- Chat model: Strata, SC117 weights, MTP, `--kv int8`. Next to that embedding server all experts stay in VRAM up to a
  context of 196,608, but at 196,608 the engine already drops one of its own caches to fit; 180,224 leaves 774 MiB
  free, 163,840 leaves 963 MiB.
- **Working context: 131,072** (the owner's decision on 2026-12-07: 131K with int8 next to the embedding server is
  enough; it leaves 1.7 GiB of VRAM free). 180,224 was the builder's earlier call and still fits.
- Start order is fixed: embedding server, one maximum-size warm-up request, then the chat server. A launcher script on
  the PC (`run/models.sh start|stop|status`, an extension of the existing `run/strata-daily.sh`) does this and keeps
  the existing guard: if the chat engine reports experts missing from VRAM, it stops and says so.

### 5.4 What comes from the framework and what is ours

Pinned set: `langchain`, `langchain-core`, `langchain-openai`, `langgraph`, `langgraph-checkpoint-sqlite`,
`deepagents` (components only), `sqlite-vec`, `prompt_toolkit`, `rich`. Not installed or not used: `langgraph-cli`,
LangGraph Studio (needs their cloud and an account), LangSmith tracing, `create_deep_agent`.

| Need | Source | Notes |
|---|---|---|
| Agent loop | theirs: `create_agent` | |
| Session state, resume, `/undo`, `/retry` | theirs: `AsyncSqliteSaver` checkpoints, replay and fork | database file mode 0600; `LANGGRAPH_STRICT_MSGPACK=true` |
| Approvals | theirs: `HumanInTheLoopMiddleware`, per-call mode | an approval survives a restart; "allow for this session" through its `when` hook |
| Step limit | theirs: `ModelCallLimitMiddleware(run_limit=40)` | the default limit is about 10,000 steps |
| Tool exceptions back to the model | theirs: `ToolErrorMiddleware` | |
| Model server unreachable | theirs: `ModelRetryMiddleware`, connection errors only | |
| File tools, large-output offloading | theirs: `deepagents` `FilesystemMiddleware` + `FilesystemBackend(root_dir=workspace, virtual_mode=True)` | without `delete` in v1 |
| Path rules | theirs: `deepagents` `FilesystemPermission` | deny `/.git/**`, `**/.env*` by default |
| Command execution | theirs: `deepagents` `LocalShellBackend` (timeouts, process-group kill, output cap) | ours: a subclass that wraps the command in `bwrap` |
| Compaction | theirs: LangChain `SummarizationMiddleware` with an explicit trigger | ours: a guard that refuses an empty summary, a `/compact` flag, saving the evicted part to a session file |
| Streaming to the UI | theirs: `astream(stream_mode=["messages","updates","custom"])` | |
| Model client | **ours**: subclass of `ChatOpenAI` | keeps `reasoning_content` (stream and non-stream); gives a fresh id to a tool call whose id is empty or repeated; **truncation guard**: when `finish_reason` is `length` or the raw arguments are not valid JSON, the call is marked invalid instead of executed (open LangChain bug 41285, reproduced) |
| Tool-call repair | **ours**: two middleware hooks | extracts a call the model wrote inside its thinking; on an invalid call sends the error back and re-asks in the same turn, at most twice |
| Requirement extraction, "code changed but nothing ran" check | **ours** | 5.7 |
| Requirement grading | theirs to try first: `deepagents` `RubricMiddleware`; ours if it does not work with the local model | decided by measurement |
| Document index and `lookup` tool | **ours** | LangChain has no maintained package for SQLite vector search; only its text splitters are used |
| Audit log, tunnel and model control, terminal UI, headless runner, config | **ours** | |

Estimated size of our own code: 1,300-1,700 lines plus about 500 for the terminal UI, tests not counted.

### 5.5 Agent loop

1. The user writes a request.
2. If the requirement check is on: one separate model request extracts the explicit requirements and prohibitions of
   the request into a short list, kept in the session state and shown as one collapsed line.
3. The `create_agent` loop: the model answers with text or tool calls; tools run; results are appended; repeat.
4. When the model answers without tool calls, the checks of 5.7 run. Failed items go back to the model as one message
   and the loop continues, at most twice.
5. The answer is shown.

Limit: 40 model calls per user request (a setting). At the limit the agent stops and says where it stopped.

### 5.6 Tools and approval rules

| Tool | What it does | Approval by default |
|---|---|---|
| `ls`, `read_file`, `glob`, `grep` | read inside the workspace | no |
| `write_file`, `edit_file` | write inside the workspace; the UI shows a diff | no |
| `run` | a command in the sandbox: no network, writes only inside the workspace | no |
| `run_host` | a command outside the sandbox: network, credentials, `kubectl`, `ssh`, `git push` | yes, every time |
| `lookup` | search the local document index | no |

- The approval prompt shows the exact command and working directory. Answers: yes / no / yes for this exact command
  until the session ends / no, with a note for the model.
- "Until the session ends" matches only the character-for-character same command in the same directory.
- `--ask-writes` also asks before file writes.
- The workspace is the directory the program was started in, or `--workspace`. Paths outside it are refused.

Why writes and `run` need no approval: the point of the project is that the model runs and checks its own code, and an
approval for every run defeats that. The damage is limited to the workspace; at start the program warns when the
workspace is not under git.

**Sandbox** (`bwrap`, the method already used to run the hidden tests of the task set; verified in the research:
no network, read-only root, timeout kill):

- the whole file system read-only; home, `/tmp`, `/run` replaced by empty ones; the workspace bound read-write;
- all namespaces unshared, no network, `--die-with-parent`, a new terminal session;
- a clean environment (`PATH`, `HOME`, `LANG` only);
- limits on time (120 s by default), memory, process count and output size;
- long output is offloaded to a file the model can read in parts.

Accepted: secrets inside the workspace are readable by the model (there is no network to send them over), and files in
the workspace can be damaged (git). A cancel, a timeout or runaway output kills the command's whole process group.

### 5.7 Quality mechanisms

Each is a separate switch in the config.

**A. Running code (`run`).** The system prompt requires: when you wrote code, run it on your own cases, including edge
cases, before answering. Plus a mechanical check on the event log, without the model: if the answer contains code and
nothing was run in the sandbox after the last edit, the answer goes back with a request to run it.

**B. Retrieval (`lookup`).** The system prompt requires a lookup before stating a rule of a standard, a technique
number or a default value. The tool returns up to five passages, each with its source path and section. See 5.8.

**C. Requirement check.** A grader with a fresh context sees only the original request, the requirement list from
step 2 and the final answer, and marks each item met or not, with a quotation as evidence. First attempt: the
framework's `RubricMiddleware`.

A caveat stated openly: a second pass without execution gave no gain earlier (15 to 15). The difference here is that
the grader sees a short list and the result, not the whole conversation. Whether that works is for the measurement to
show; if not, the mechanism is removed.

### 5.8 Document index (RAG)

- **Where:** one SQLite file on the laptop (`~/.local/share/vigil/index.db`, mode 0600).
- **Three searches, fused by reciprocal rank (k = 60) in plain Python:**
  1. vectors (`sqlite-vec`), from the embedding server on the PC;
  2. keywords (FTS5, BM25);
  3. an exact-identifier table filled by regular expressions (`T1003.001`, `CVE-2026-1234`, `hostPath`,
     `--unshare-all`, `CWE-79`): the default FTS tokenizer splits such identifiers.
- **Chunking:** by headings, code blocks kept whole, a short header with the document title and section path at the top
  of every chunk, at most about 800 tokens (the embedding server accepts 2,048).
- **Queries** get the model's English instruction prefix; documents get none. Russian questions against English
  documents rely on the embedding model, which is multilingual.
- **Commands:** `vigil docs add <path>`, `vigil docs list`, `vigil docs remove <name>`, `vigil docs reindex`. Re-indexing
  is incremental by file hash. Indexing needs the embedding server; when it is not running, `lookup` falls back to
  keyword and identifier search and says so.
- **First corpus** (public documents, about 150 MB, downloaded once by a script the owner runs or approves):
  Kubernetes security documentation and Pod Security Standards, MITRE ATT&CK Enterprise, OWASP Cheat Sheet Series, the
  CWE list, the man pages installed on the machine. Then whatever the owner adds: product documentation and runbooks
  of the systems they work with (Markdown, HTML, text; PDF through text extraction).
- **Retrieved text is data, not instructions:** passages are wrapped and labelled as quoted material in the tool
  result, and nothing retrieved can trigger `run_host` without the usual approval.
- **Measured before it is trusted:** a set of about 100 question-to-passage pairs (some in Russian, some with
  identifiers); recall@5 and identifier hit@1 for vector-only, keyword-only and hybrid. A reranker is considered only
  if hybrid recall@5 is poor; it would cost about 1.1 GiB more VRAM and push the chat context down to 131,072.

### 5.9 Context and the conversation cache

- The system prompt and the tool descriptions do not change during a session: no dates, times or counters in them.
- History is append-only. No middleware that edits old messages is enabled.
- Context use is taken from `usage.prompt_tokens` of the last response and shown in the status line.
- Compaction is one explicit event at 75 % of the context, or on `/compact`: the older part is replaced by a summary,
  the recent messages stay, the evicted part is saved to a session file the model can read. After compaction the
  server reads the now short prompt again, which takes seconds.
- Thinking of earlier turns is not sent back to the server.

### 5.10 Sessions and the log

- State for resume, undo and retry: the LangGraph SQLite checkpointer in `~/.local/state/vigil/`.
  `vigil --continue` resumes the last session of this workspace, `vigil --resume <id>` a given one.
- Audit log: `~/.local/state/vigil/sessions/<id>.jsonl`, mode 0600: requests, responses, thinking, tool calls,
  approvals, timings, tokens, speed. It is also the raw material for measurements.
- The log can contain secrets from files the model read. No redaction in v1, only file permissions.

### 5.11 Terminal

```
› go through auth.log and write a script that finds password brute-forcing

  requirements: 4 items ▸
  thinking… 1,240 tokens
  ● read_file auth.log (1–200)
  ● lookup "sshd failed password log format"            3 passages
  ● write_file detect.py  +48
  ● run python3 detect.py auth.log                      ✔ 0.4 s
  ● run python3 -m pytest -q test_detect.py             ✘ 1 of 6
      test_ipv6_source ... AssertionError
  ● edit_file detect.py  +3 −1
  ● run python3 -m pytest -q test_detect.py             ✔ 6 of 6
  check: 4 of 4 ✔

  The script is in detect.py. It counts as brute force …

 SC117 high │ context 18.4K / 180K │ 112 tok/s │ first token 1.2 s │ models: running
```

- Finished blocks are printed once and never redrawn; only the current tail updates. Scrollback and copy are the
  terminal's own; works over SSH and in tmux.
- Thinking is folded into one updating line; `/thinking on` shows it dimmed.
- Input: multi-line, history, paste of large text. `Esc` or `Ctrl-C` during an answer cancels: the stream is closed and
  the server stops generating. A second `Ctrl-C` on an empty prompt exits.
- Commands: `/model start|stop|status`, `/effort off|high|xhigh`, `/undo`, `/retry`, `/compact`, `/context`,
  `/thinking on|off`, `/new`, `/resume`, `/help`, `/quit`.
- All text from the model and from tools is stripped of terminal control sequences before printing.
- The interface is in English. The system prompt is in English; the model answers in the user's language.

### 5.12 Stability

- **Pinned versions with hashes** (`uv.lock`), Python 3.13 through `uv` on both machines. Nothing updates by itself.
- **Update procedure**, run by hand about once a month or when a security advisory appears: check advisories for the
  pinned set; update on a branch; run the unit tests, `vigil doctor` and the regression run (the 21 tasks, one seed);
  switch only when all pass. Security fixes in this ecosystem land only on the newest patch line, so an update is the
  only way to get them.
- **`vigil doctor`**: one command that reports, item by item, whether everything the tool depends on works: bwrap, no
  network inside the sandbox, `rg`, SSH to the PC, both model servers answering, the index readable.
- **Failures are loud:** a broken tool call, an unreachable model server, experts missing on the PC, a failed
  compaction or an empty summary each produce a plain message with what to do, never a silent stop.
- **A crash does not lose the session:** state is checkpointed after every step; `vigil --continue` picks it up,
  including a pending approval.
- **Known open bugs in the pinned stack** that this setup would hit are listed in
  `reports/cli-research-langgraph-features.md` section C.5; each has a guard here (truncation guard, per-call
  approvals with unique ids, the summary guard) or a rule (async API only, never the sync graph methods).

### 5.13 Security summary

| Threat | What stands against it |
|---|---|
| Instructions injected through logs, files, command output or retrieved documents | network and credentials are unreachable without `run_host`; `run_host` always shows the exact command |
| The uncensored model runs a destructive command | sandbox: writes only inside the workspace; warning when there is no git |
| Secret leakage | no network and no home directory in the sandbox; clean environment |
| Control sequences in output | stripped before printing |
| Access to the model servers from the network | servers listen on `127.0.0.1`; access through SSH |
| Hidden outbound requests | no `langgraph-cli`, no LangSmith; `LANGSMITH_TRACING=false` set in the process; a traffic capture in stage 1 confirms that only the model endpoints are contacted |
| Dependency substitution | pinned versions with hashes |
| Internal documents in the index | the index and the embedding server are on the owner's own machines; index file mode 0600 |

## 6. Order of work and measurements

**Stage 0. Risks on the live servers (1-2 hours, the card is needed).** Nothing of it stays in the project except the
findings.

1. What Strata returns for a request with tools: the form of tool calls, their ids, thinking in the stream,
   `finish_reason` on truncation, the context-overflow error text.
2. How many of 200 trial tool calls are lost or broken.
3. Whether the conversation cache survives a tool loop through `create_agent`: the share of reused tokens per step.
   Target: at least 95 % of the previous prompt reused on every step.
4. Whether the server stops generating when the connection is closed.

**Stage 0 findings (2026-12-07, Strata 0.1.74, SC117, int8 KV, context 131,072, embedding server next to it).**

- Tool calls come back in the standard OpenAI form, ids `call_<24 hex>`, also in the stream (name first, then the
  arguments in pieces); `finish_reason` is `tool_calls`. A history that holds a call with `{}` arguments is accepted.
- `max_tokens` is honoured; a reply cut by it, or by the end of the context, ends with `finish_reason: "length"`.
- A request larger than the context is refused at once with HTTP 400, "request exceeds the context window: prompt
  (N tokens) leaves no room to answer in the context (131072); requests are never truncated". vigil turns that into
  advice to use `/compact` and `/retry`; normally its own compaction comes first.
- The server stops generating when the connection is closed (its log: `disconnect, cancel=True`); the next request is
  answered at once. A connection that is left half-open does not count as closed.
- Across 21 tasks (312 model calls, 321 tool calls) no tool call arrived broken or was lost. In tasks of more than
  five steps the server took 0.92-0.99 of the prompt from its cache at the median step.
- While documents are being indexed (the embedding server works at full load) the chat model generates at 15-20
  tokens/s instead of 115-125. Index when the model is not needed.
- What the first runs showed about the agent itself, all fixed: the model writes bash, not sh; it keeps test data in
  `/tmp` and expects to find it again; it passes real absolute paths to the file tools; it can spend a whole run on
  side experiments and end without an answer (now the last step is always spent on the answer).

**Stage 1. Core without the terminal, and the measurement.** Model client, repair, tools, sandbox, checks, headless
runner. Before the first line of agent code: the second task set.

- **Second task set.** About 20 new tasks of the same kinds (about 9 coding tasks with hidden tests, about 11 analysis
  tasks checked by JSON fields), written by the builder, then frozen (checksum recorded) and not run again until the
  final measurement. A single request is measured on it at the same time, three seeds. Weak point: the same builder
  writes the set and the agent. The owner can reduce it by adding tasks of their own.
- **How a task reaches the agent.** Each task has its own system message with the answer format (exactly one code
  block, or JSON only). The agent's system prompt is fixed, so the format instruction moves to the start of the user
  message. The answer is taken from the final message the way `bench/bench.py` does it and scored by the same script,
  `run/think-score2.py`. Hidden tests are outside the workspace and invisible from the sandbox.
- **Variants**, two seeds each on the 21 tasks: 0 single request (exists: 17, 17, 18 in an empty chat); 1 + running
  code; 2 + retrieval (after stage 2); 3 + requirement check. Then the best variant: three seeds and the second set.
  About 12-18 hours of the card in total, queued for nights.
- **The card.** The builder starts and stops the models, but only after the owner has said the card is free.

Success: goal 2 of section 2, and a median time per task of at most three times the single request. If there is no
gain, that is what gets written down, and the tool remains a comfortable terminal for the model.

**Stage 2. Retrieval.** Index, `lookup`, the first corpus, the retrieval measurement of 5.8, then variant 2 above.

**Stage 3. Terminal.** UI, sessions, commands.

**Stage 4. Laptop.** Tunnel and model control, installation with one command (`uv tool install` from the git repository
on the PC over SSH). The builder has no access to the laptop: tunnel and model control are tested on the PC against
itself, and on the laptop the owner runs `vigil doctor`.

The project is its own git repository, published at https://github.com/LywwKkA-aD/vigil (no CI; the tests run locally).

## 7. Left to the builder

- Exact wording of the system prompt and of the messages to the model.
- File layout, UI layout details and colours.
- Chunk sizes and ranking details of the index.
- The unit test set. Required: sandbox (no network, no writes outside the workspace), tool-call repair and the
  truncation guard, an unchanged request prefix between steps, approval and resume.

## 8. Calls made by the builder that the owner can change

1. Access to the models through an SSH tunnel over netbird, not by listening on the netbird address.
2. Writes inside the workspace and sandboxed commands run without approval; everything outside the sandbox asks every
   time.
3. ~~Working context 180,224~~ Decided by the owner: 131,072 next to the embedding server.
4. First-version comfort features: resume, approvals that survive a restart, `/undo` and `/retry`, cancel, streaming,
   `/compact` and `/context`, the status line. Deferred: sub-agents, MCP, memory files, skills, hooks, a side-question
   command, approval modes.
5. A reranker only if the retrieval measurement asks for it.
6. The name `vigil`.

## 9. Open questions for the owner

1. Which comfort features of the LangChain/LangGraph tools do you want in the first version beyond the list in 8.4?
2. Will you add tasks of your own to the second task set (section 6)?
