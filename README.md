<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vigil-logo-dark.svg">
  <img src="docs/assets/vigil-logo-light.svg" alt="vigil" width="300">
</picture>

**A terminal agent for DevSecOps work on a local model.**<br>
Commands run in a sandbox without network; a command outside it runs only after you approve its exact text.

[![version 0.3.4](https://img.shields.io/badge/version-0.3.4-FF8204)](pyproject.toml)
[![licence MIT](https://img.shields.io/badge/licence-MIT-5C5C6B)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-5C5C6B)](pyproject.toml)
[![platform Linux](https://img.shields.io/badge/platform-Linux-5C5C6B)](#requirements)
[![model local](https://img.shields.io/badge/model-local-FF8204)](#requirements)
[![tests 2087 passing, local run](https://img.shields.io/badge/tests-2087%20passing%20%28local%20run%29-44BA82)](#tests)

[User guide](docs/guide.md) · [Design](docs/design.md) · [Retrieval measurement](docs/retrieval-measurement.md)

<img src="docs/screenshots/ember-4-answer.png?v=0.2.0-2" alt="vigil in a terminal: the model reads sshd_config in the sandbox, edits it, checks the edit, and asks to reload sshd on a host; the engineer declines and the answer says what was left undone" width="820">

</div>

vigil is a terminal agent for a DevSecOps engineer who keeps the model on their own hardware. You give it a request
in a project folder; it reads and edits files, runs commands in a sandbox, looks facts up in local documentation and
answers. It talks only to the model servers you run: an OpenAI-compatible chat server (developed with
Qwen4-35B-A3B) and, for the document index, an embedding server. It is built on LangChain / LangGraph / deepagents, with every version pinned.

## Contents

- [What is different](#what-is-different)
- [Requirements](#requirements)
- [Install and first run](#install-and-first-run)
- [Use](#use)
- [Settings](#settings)
- [What the model can do](#what-the-model-can-do)
- [When something is wrong](#when-something-is-wrong)
- [Document index](#document-index)
- [Measurements](#measurements)
- [Tests](#tests)
- [Status, licence, credits](#status-licence-credits)

## What is different

| | What it means |
|---|---|
| **Local model** | Requests go to the `base_url` and `embed_url` you set and nowhere else: no proxy from the environment, LangSmith tracing switched off in the process, no telemetry or update checks. The model servers can stay on `127.0.0.1` of another machine; vigil reaches them through one SSH connection. |
| **Sandbox without network** | `run` executes bash under bubblewrap: no network, only the workspace and a private `/tmp` writable, limits on time, memory, processes and file size. `.git` and `.env*` are refused to the file tools. |
| **Every host command approved** | `run_host` (a command outside the sandbox) shows the exact command and waits for y, n, or "always" for that exact command in this session. Keys typed while vigil is busy are dropped, so nothing typed ahead can answer the question. Your own rules (allow, ask, deny by tool and pattern) and the auto mode can let chosen commands run unasked: [guide](docs/guide.md#rules-and-the-auto-mode). |
| **Trust for workspace files** | `AGENTS.md`, `.vigil/instructions.md` and `.vigil/skills/` of a workspace are used only after `/trust`, which shows what would enter the prompt and records its SHA-256. Any change makes them untrusted again. They are prompt text only: they cannot change tools, approvals or the sandbox. |
| **Long runs** | A step budget (`run_limit`, 150 model calls per request) with checkpoints every 25 calls, the last call always spent on the answer. Thinking is sent back to the server. Near the context limit old tool results are cut to their start and end first, with no model call; only when that is not enough is the older part replaced by a summary with fixed sections. What was cut or replaced stays readable for the model. |
| **Document index** | `lookup` searches your own documentation (Markdown, HTML, text; PDF with pypdf) by vectors, keywords and exact identifiers such as `T1003.001`, fused by reciprocal rank. Measured: a correct passage among the first five for 0.91 of 120 questions. |
| **Help that costs no model call** | Syntax checks on written files, one-line advice on known command failures, a note after repeated identical calls, the closest lines when an edit's text was not found. Before an answer is accepted, the files the request asked for must exist and parse; OpenTofu files, sudoers drop-ins and Ansible playbooks are checked by their own tool. |
| **Stable** | Stopping, a full disk, a server that goes away or a broken reply end in a message that says what happened, not in a traceback; `/retry` asks again. Two bug hunts went over the program for crashes, hangs, lost work and unapproved actions. |

Each of these is described with its settings in the [user guide](docs/guide.md); the reasons are in the
[design](docs/design.md).

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/ember-2-working.png?v=0.2.0-2" alt="vigil while it works: tool calls with their output, a running command with a spinner"></td>
    <td width="50%"><img src="docs/screenshots/ember-3-approval.png?v=0.2.0-2" alt="vigil asks to run a command outside the sandbox and shows the exact command"></td>
  </tr>
  <tr>
    <td align="center">Working: each tool call, its output, a diff for edits</td>
    <td align="center">Approval: the exact host command, y / n / always</td>
  </tr>
</table>

## Requirements

| | Needed |
|---|---|
| Operating system | Linux (the sandbox is bubblewrap) |
| Python | 3.13 or newer, through [uv](https://docs.astral.sh/uv/) |
| bubblewrap | required: the `bwrap` program |
| ripgrep | recommended: without `rg`, file search uses a slower built-in |
| Model server | an OpenAI-compatible chat server you run, with tool calls; thinking as `reasoning_content` is shown and sent back |
| Embedding server | optional: an OpenAI-style `/embeddings` endpoint for the document index; without it `lookup` searches keywords and identifiers only |
| Homebrew | optional: `vigil tools install` uses it to add command-line tools for the sandbox |
| A systemd user session | for the sandbox's memory limit (`sandbox_memory_mb`) |

> [!NOTE]
> vigil is not on PyPI; you run it from a clone with uv. Web access for the model is off unless you start a session with `--web`; it needs a search service: a Brave Search API key of yours in `~/.config/vigil/brave.key` (nothing to install), or vigil's own SearXNG from `vigil web install` ([guide](docs/guide.md#web-access)).

## Install and first run

```sh
sudo apt install bubblewrap ripgrep          # or your distribution's packages
git clone https://github.com/LywwKkA-aD/vigil.git
cd vigil
uv sync
```

Tell vigil where your model server is, in `~/.config/vigil/config.toml`:

```toml
base_url = "http://127.0.0.1:8080/v1"   # your server's OpenAI-compatible endpoint
model = "my-model"                      # the model name the server expects
context_tokens = 131072                 # the server's context size
engine = "strata"                       # sends reasoning_effort as a request field; "llamacpp": through chat_template_kwargs
```

Then check the machine and start in a project folder:

```sh
uv run vigil doctor                     # one line per check; a failure says what to do
uv run vigil --workspace ~/src/infra    # or cd there and: uv run --project /path/to/vigil vigil
```

## Use

```sh
uv run vigil                                    # terminal, in the current directory
uv run vigil --workspace DIR -c                 # another directory, continue its last session
uv run vigil run --task FILE --json out.json    # one request, no terminal
uv run vigil --auto                             # the auto mode: asks only about what your rules or the built-in list name
uv run vigil doctor                             # is this machine ready?
uv run vigil --version                          # which version is installed here
uv run vigil rules [check TOOL TEXT]            # your rules in the order they are tried; what a call would get
uv run vigil tools [install]                    # command-line tools the sandbox has; install the missing (Homebrew)
uv run vigil skills                             # the skills a session here would offer, and why others not
uv run vigil docs add DIR [--name NAME]         # index a directory of documents
uv run vigil docs list | remove NAME | reindex [NAME...]
uv run vigil model start | stop | status        # the model servers, through your models_command
```

Every command takes `--workspace DIR`, `--config FILE` and `--set key=value` (one setting for this start).
`vigil run` exits 0 with an answer, 1 when stopped or failed, 2 when the run never started (server not reachable, a
bad setting), 130 on Ctrl-C; it never offers `run_host`.

In the terminal: Enter sends; Alt-Enter or Ctrl-J start a new line, and so does Shift+Enter where the terminal
reports it (Alacritty, kitty, foot, WezTerm, Ghostty; see the guide for others). Esc or Ctrl-C stops what is running.
At an approval question Esc, Ctrl-C or Ctrl-D stop the run and nothing that waited for approval runs.

<details>
<summary>Commands inside the terminal</summary>

| Command | What it does |
|---|---|
| `/help` | the commands |
| `/new`, `/resume [id]` | a new session; list or continue earlier sessions of this workspace |
| `/retry` | ask the last request again; after a step limit or a stop it continues the run |
| `/diff`, `/diff <file>` | what the file tools changed in the last request: each file against what it was before; nothing is written |
| `/undo`, `/undo chat` | take back the last request and its answer; files its file tools changed are put back after you say yes, and only while they are what the model left |
| `/compact`, `/compact drop` | replace the older part of the conversation with a summary now; `drop`: with the path of its saved text alone, when no summary can be written |
| `/context` | how full the model's context is |
| `/effort off\|high\|xhigh`, `/thinking on\|off` | reasoning effort; show or hide the model's thinking |
| `/trust`, `/untrust` | read and trust the workspace's instruction files and skills |
| `/skills`, `/skill <name>` | list the skills; attach one to the next request |
| `/model start\|stop\|status` | the model servers (your `models_command`) |
| `/theme <name>`, `/quit` | `ember`, `ember-light` or `terminal` |

</details>

## Settings

`~/.config/vigil/config.toml` (or `$XDG_CONFIG_HOME/vigil/config.toml`, or `--config FILE`); `--set key=value`
overrides one for a start. An unknown key or a bad value stops vigil with a message naming it. The full list with
defaults is the `Config` class in [`src/vigil/config.py`](src/vigil/config.py).

<details>
<summary>The settings you are most likely to change</summary>

```toml
# the model
base_url = "http://127.0.0.1:8091/v1"
model = "qwen4"
engine = "strata"                # strata | llamacpp: how the thinking level is sent
reasoning_effort = "high"        # off | high | xhigh
context_tokens = 131072          # the model server's context size
request_timeout = 1800           # seconds the server may stay silent before a request is given up

# long runs
run_limit = 150                  # model calls per request
compact_at = 0.75                # share of the context at which room is made
trim_results = true              # old tool results are cut to their start and end before anything is summarised
send_thinking = "all"            # all | off: earlier replies go back with their thinking

# the sandbox
run_timeout = 120                # seconds per command
sandbox_memory_mb = 8192         # per command, 0 for none
sandbox_processes = 512          # per command, 0 for none
tool_dirs = "auto"               # auto (Homebrew) | off | absolute directories joined by ":"

# help for the model
hints = "on"                     # on | off: short facts appended to tool results
answer_checks = true             # format guard and deliverable check on the final answer
domain_checks = true             # tofu, visudo and ansible-playbook read the files written for them
thinking_cut_note = true         # a step whose thinking the server cut short is told to write down what it decided
thinking_cut_mark = ""           # the sentence a server other than Strata ends a thinking with when it cuts it short
check_requirements = false       # a second look at the answer, two short side requests to the model
instructions = "all"             # all | user | off: instruction files
skills = "all"                   # all | builtin | off

# web access (off unless a session is started with --web)
web = false                      # true: every session may search the web and read pages
searxng_url = ""                 # empty: vigil's own SearXNG (`vigil web install`); or the address of yours
web_search_via = "auto"          # auto (Brave when its key file is there, else SearXNG) | searxng | brave | "searxng,brave" | "brave,searxng"
brave_key_file = "~/.config/vigil/brave.key"   # the key of your Brave Search API subscription, one line, chmod 600
web_confirm = "ask"              # ask | session: show every query first, or only those that look private

# rules: "tool" or "tool: pattern" for run_host, run, write_file, edit_file, web_search; deny beats ask beats allow
auto = false                     # true (or --auto): what no rule names runs at once, except a built-in list of host commands
allow = []                       # e.g. ["run_host: kubectl get *", "run_host: git status *"]
ask = []                         # e.g. ["write_file: *.tf", "run: *terraform apply*"]
deny = []                        # e.g. ["run_host: git push*"]

# the interface and the machines
theme = "ember"                  # ember | ember-light | terminal
persona = "ui"                   # the watch-fire: ui (greets and takes its leave), full (the model speaks in its voice too), off
remote = "none"                  # or a host alias from ~/.ssh/config: the machine that serves the models
models_command = ""              # a command that takes start | stop | status
embed_url = "http://127.0.0.1:8092/v1"   # embedding server for the document index ("" for none)
embed_model = "Qwen3-Embedding-0.6B"
```

With `remote` set, vigil opens one SSH connection to that host and forwards the model ports to 127.0.0.1 here; the
servers there keep listening on 127.0.0.1 only.

State (sessions, checkpoints, logs) lives in `~/.local/state/vigil`, private to the user (`VIGIL_STATE_DIR` moves
it). The document index is one SQLite file, `~/.local/share/vigil/index.db` (`VIGIL_DATA_DIR` moves it).

</details>

## What the model can do

| Tool | What it does |
|---|---|
| file tools | read, list, search, write and edit files in the workspace; `.git` and `.env*` refused; edits keep line endings |
| `run` | a bash command in the sandbox: no network, writes only to the workspace and a private `/tmp` |
| `run_host` | a command outside the sandbox, only after you approve the exact command, unless a rule of yours or the auto mode lets it run; not offered without a terminal unless they can |
| `skill` | load a short procedure for a kind of work: built-in `verify-code`, `rule-evaluation`, `report-to-schema`, `config-audit`, or your own in `~/.config/vigil/skills/` |
| `lookup` | search the document index; offered only when the index holds documents |

The sandbox sees the system's programs. `vigil tools` lists a catalogue of DevSecOps tools (yq, shellcheck, hadolint,
kubectl, helm, opentofu, gitleaks, semgrep, trivy, cosign, opa, conftest, …) and says which the sandbox has; they come
in read-only from `tool_dirs`. When a session opens, a short probe in the sandbox tells the model which tools and
versions are there. Details: [user guide, What the model can do](docs/guide.md#what-the-model-can-do).

## When something is wrong

`vigil doctor` checks, one line each: Python, the sandbox (starts, has no network, cannot write outside the
workspace, limits), ripgrep, the sandbox tools, the state directory, the workspace, tracing being off, the remote
machine, the model and embedding servers, the search server (when set), the document index, instruction files and
skills. A message at a failure
says what happened and what to do; a Python traceback on screen is a bug, please report it.

## Document index

```sh
uv run vigil docs add ~/docs/runbooks --name runbooks   # Markdown, HTML, text; PDF with pypdf installed
uv run vigil docs reindex                                # re-read changed files, make missing vectors
```

Passages come back to the model as quoted material with source and section. Building the vectors loads the
embedding server fully; on one GPU the chat model answers several times slower meanwhile, so index when the model is
not needed.

<details>
<summary>The measured corpus: Kubernetes security, ATT&amp;CK, OWASP, CWE, man pages, AWS and Azure guides</summary>

```sh
uv run python tools/fetch_corpus.py --dest DIR     # writes DIR/<set>/ and DIR/manifest.json
for s in k8s attack owasp cwe man aws azure; do uv run vigil docs add DIR/$s --name $s; done
uv run python tools/measure_retrieval.py --questions tools/retrieval_questions.json
```

Sources, licences, sizes and the results are in [docs/retrieval-measurement.md](docs/retrieval-measurement.md).

</details>

## Measurements

A comparable run switches off what depends on the person and the machine:

```sh
uv run vigil run --task FILE --json out.json --set instructions=off --set skills=builtin \
    [--set hints=off] [--set answer_checks=false] [--set prompt=v1]
```

`--json` holds the answer, the events, the counts and the usage. Every quality mechanism has its own switch so that
it can be measured on its own; see [user guide, For measurements](docs/guide.md#for-measurements) and
[design, section 6](docs/design.md#6-order-of-work-and-measurements).

## Tests

```sh
uv run pytest -q
```

Everything runs against scripted mock model and embedding servers (`tests/mockserver.py`); no model and no GPU are
needed. `tests/test_app.py` drives the real program in a pseudo-terminal. `uv run pytest -m oom` runs the test that
makes the kernel kill a process for its memory limit (the desktop may show a warning); do that after changing
`src/vigil/sandbox.py`. `uv run pytest -m live` runs against the real embedding server.

> [!NOTE]
> No CI runs for this repository. The "2087 passing" badge is the count of a local run of `uv run pytest -q` at
> version 0.3.4; run the tests yourself before relying on a commit.

## Status, licence, credits

Version 0.3.4. Built and tested: the core, the terminal, context compaction, long runs, instruction files, skills,
hints and answer checks, the connection to a remote model machine and the document index. New in 0.3 and less
worn in: web access (`--web`) and the rules with the auto mode (`--auto`); both are off unless you ask for them. `tools/live_check.py` and
`tools/live_soak.py` walk through the terminal program on a real model. The project is young: expect changes.

MIT, see [LICENSE](LICENSE). Contributors: see [CONTRIBUTORS.md](CONTRIBUTORS.md).
