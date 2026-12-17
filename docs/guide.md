# vigil: user guide

What the program does for you and for the model, and the settings that switch each part. The reasons behind the
design are in `design.md`.

Settings live in `~/.config/vigil/config.toml`; `--set key=value` on the command line overrides one for that start.
Everything that reaches the model's system prompt (rules, environment sheet, instruction files, skill catalogue) is
read once when a session starts and stays byte-identical for that session; a change takes effect in the next session
(`/new`).

## The terminal

Enter sends; Alt-Enter or Ctrl-J start a new line in every terminal. Esc or Ctrl-C stops what is running: an
answer, `/compact`, `/model`. At an approval question Esc, Ctrl-C or Ctrl-D stop the run: nothing that waited for
your approval runs, and `/retry` asks again. Pressing Ctrl-C several times to stop an answer does not end vigil: for
1.5 s after a stop, Ctrl-C at the input line does not count towards leaving.

**Shift+Enter** starts a new line in terminals that can report it: Alacritty (0.13 or later), kitty, foot, WezTerm
and Ghostty, with nothing to set. Ptyxis, GNOME Terminal and other VTE terminals send the same key for Enter and
Shift+Enter and have no setting to change that: use Alt-Enter or Ctrl-J there. Inside tmux it needs
`set -s extended-keys on` in `~/.tmux.conf` and an outer terminal that reports it. In Alacritty you can make
Shift+Enter send Alt-Enter, which then works everywhere, also through tmux and SSH:

    [keyboard]
    bindings = [{ key = "Enter", mods = "Shift", chars = "\u001b\r" }]

If a terminal misbehaves with the keyboard request, `shift_enter = false` stops vigil from asking.

Keys typed while vigil is busy are dropped, on purpose: nothing you typed before a question was on screen can answer
it, and nothing is sent to the model unseen. Ctrl-Z suspends vigil like any terminal program (`fg` brings it back).

A tool call that was running when you stopped keeps its line, marked as stopped: the command may have changed files
before it was killed. An approved host command shows that it is running until it ends.

| Command | What it does |
|---|---|
| `/help` | the commands |
| `/new`, `/resume [id]` | a new session; list or continue earlier sessions of this workspace (`vigil -c` continues the last) |
| `/retry` | ask the last request again; after a step limit or a stop it continues the run instead of starting over |
| `/diff`, `/diff <file>` | what the file tools changed in the last request, each file against what it was before (below) |
| `/undo`, `/undo chat` | take back the last request and its answer, and put back the files it changed (below); `chat`: the conversation only |
| `/compact`, `/compact drop` | replace the older part of the conversation with a summary now; `drop`: with the path of its saved text alone, when no summary can be written |
| `/context` | how full the model's context is |
| `/effort off\|high\|xhigh`, `/thinking on\|off` | reasoning effort; show or hide the model's thinking |
| `/trust`, `/untrust` | read and trust the workspace's instruction files and skills |
| `/skills`, `/skill <name>` | list the skills; attach one to the next request |
| `/model start\|stop\|status` | the model servers (your `models_command`) |
| `/theme <name>`, `/quit` | |

### The watch-fire

vigil has a character: the fire of its logo, kept burning through the night watch. `persona` says how much of it
you get:

- `persona = "ui"` (default): the program greets under its header when it starts, by the hour of the day, and
  takes its leave when it ends. The model sees nothing of this and answers as before. Errors, approval questions
  and checks are never in character.
- `persona = "full"`: the model speaks in that voice as well, from one more section of the system prompt: dry,
  brief, a little gruff about careless configuration; one short remark per answer, and none in files, commands,
  code, JSON or an answer whose form you fixed. A voice changes how a model behaves, so this is a choice and not
  the default; compare for yourself with `--set persona=full`.
- `persona = "off"`: neither.

### Undo

`/undo` removes the last request and its answer from the conversation. When the model's file tools (`write_file`,
`edit_file`) changed files during that request, vigil first shows what it would do with each file and asks:
`y` puts the files back and removes the conversation part, `c` removes the conversation part only, `n` does nothing.

- A file is put back exactly as it was before the request (content and mode), a file the request created is removed
  (with the folders the request made for it, when they are empty), but only while the file is exactly what the model
  left and still where the model wrote it. A file that you, a command or another program changed afterwards, or one
  whose folder has since been replaced by a link, is never touched: vigil names it and tells you where the earlier
  version is kept.
- What commands change (`run`, `run_host`) is not seen and not undone. Neither is anything outside the workspace.
- `/undo` again goes back one more request. A request already replaced by a summary cannot be undone.
- `/diff` shows the same files without touching them: each one against its content before the request (a new file
  as added lines), 200 lines for all files together, `/diff <file>` one file whole. A file that somebody changed
  after the model's last edit is compared as it is now, and the heading says so. What commands changed is not seen
  here either: for that the workspace needs git.
- The copies live in `state_dir/undo/<session id>/`, private to you; files over 20 MB are not copied. When a session
  opens, the copies of sessions in which nothing changed for more than 30 days are removed (`undo_keep_days = 30`;
  `0` keeps them for ever). Such a session can still be continued; its `/undo` then takes back the conversation
  only.

## What the model can do

- **File tools** in the workspace. `.git` (also in nested repositories) and `.env*` are refused; images, audio, video
  and PDF are not loaded into the conversation; edits keep the file's line endings and bytes. An edit that cannot be
  written whole (a full disk) leaves the file as it was.
- **`run`**: a bash command in a sandbox (bubblewrap): no network, only the workspace and a private `/tmp` writable,
  limits on time (`run_timeout`, 120 s), memory, processes and file size. Nothing keeps running between commands.
- **`run_host`**: a command outside the sandbox, only after you approve the exact command (y, n, or "always" for
  this exact command in this session). A command you refused with a plain "n" is not put before you again in the same
  request: the model is told so. A refusal with a typed reason is guidance, and the command may come back. Not offered in
  runs without a terminal. Rules and the auto mode (below) can let chosen commands run without the question.
- **`lookup`**: search of the local document index. Offered only when the index holds documents.
- **`skill`**: load the text of a skill from the catalogue (below).
- **`web_search`**: search the web through your own SearXNG. Offered only in a session started with `--web` (below).
- **`web_fetch`**: read the page of a search result, or of an address you wrote, as text. Same sessions only.

If the workspace is your home folder or a folder above it, vigil warns at the start and protects your dot-files and
vigil's own configuration and state from sandboxed commands, also against renaming the folders that lead to them;
start it in a project folder instead. Sockets that other programs left in the workspace (an ssh connection kept
open, a desktop service) are closed to sandboxed commands; a command can still use sockets it makes itself.

### Programs in the sandbox

The sandbox sees the system's programs. Extra command-line tools are taken from *tool directories*, shown read-only
inside the sandbox and put last on its `PATH`, so the system's programs win:

    tool_dirs = "auto"     # auto: the Homebrew prefix when there is one | off | "/opt/tools:/another/dir"

A tool directory is refused when it would show the sandbox what it hides (your home folder, `/home`, `/`, `/run`,
vigil's own state and configuration), and one that lies inside the workspace is read-only for the model like the
others. An entry whose last part is `bin` or `sbin` is shown alone and put on `PATH` as it is: for pipx and uv tools
write `tool_dirs = "~/.local/bin"`, not `~/.local`.

`vigil tools` lists a catalogue of programs useful for DevSecOps work (yq, gawk, shellcheck, hadolint, kubectl, helm,
kustomize, kubeconform, opentofu, gitleaks, semgrep, trivy, grype, syft, cosign, opa, conftest, step, …) and says
which the sandbox has. `vigil tools install` installs the missing ones with Homebrew after asking (no root needed;
`--yes` skips the question). `vigil doctor` reports the same as its "sandbox tools" check.

### Environment sheet

When a session opens, vigil runs one short probe inside the sandbox (an empty folder, 5 s limit) and adds an
"Environment" section to the system prompt: the versions of bash, python3, jq, git and OpenSSL, which Python modules
import, the awk and sort flavours, which catalogue tools are installed, and what is missing ("pytest is not
installed; write tests as plain python3 scripts with assert", "There is no network…"). The model then neither spends
steps probing nor assumes tools that are absent. Only fixed sentences and version numbers reach the prompt.

## Rules and the auto mode

By default every host command and every web query is put before you. Three lists in the settings change that, and
`--auto` (or `auto = true`) turns the default around.

    deny  = ["run_host: git push*", "write_file: *.tfstate"]     # refused, with no question
    ask   = ["run: *terraform apply*", "write_file: *.tf"]       # shown first, also where nothing is asked by default
    allow = ["run_host: kubectl get *", "run_host: git status *", "web_search"]     # runs at once

- **A rule** is a tool name (every call of it) or `tool: pattern`. The tools are `run_host` and `run` (the pattern is
  matched against the command), `write_file` and `edit_file` (the path in the workspace: `*.tf` anywhere,
  `/infra/*` from the top; a `write_file` rule covers `edit_file` too, and a path through a link is also matched as
  the place it leads to) and `web_search` (the query, letter case ignored). `*` stands for any text; `git status *`
  also matches a bare `git status`. Deny beats ask beats allow. From the command line: `--set 'allow=run_host: ls *'`,
  or a JSON list for several.
- **A command line is taken apart first.** `a && b | c` is three commands: each must be allowed for the line to run
  unasked, and one denied or asked-about command is enough to refuse or ask. Deny and ask rules also see what stands
  behind `sudo`, `env`, `timeout`, `nohup`, `xargs`, `sh -c "…"`, `find -exec` and the like, and the program without
  its folder (`/usr/bin/rm` is `rm`). Behind a program vigil does not know, a word that names a program your rules
  or the built-in list speak of is read as the start of a command (`flock lock rm x` is also `rm x`). An allow pattern must match a command as you would type it, and only with its
  output thrown away or joined (`2>/dev/null`, `2>&1`): `git status > file` is not `git status`. A line that is more
  than plain commands (`$(…)`, a loop, several lines, a variable or `*` where the program's name should be) is never
  allowed by a pattern; and where you allow every host command (`allow = ["run_host"]`) next to deny or ask rules,
  such a line is asked about, because those rules cannot look inside it.
- **The auto mode** (`vigil --auto`): a host command or web query that no rule names runs at once, except host
  commands on a built-in list, which are asked about with the reason: running as another user; removing, moving or
  overwriting files; writing a file with `>`; sending data to another machine (`curl`, `ssh`, `scp`, …); rewriting or
  pushing a repository; changing a cluster, containers, infrastructure, cloud resources, the system or installed
  software; code given on the command line or on standard input; a setting in front of a command that changes what
  programs run (`PATH=`, `LD_PRELOAD=`, `GIT_…=`); a line that cannot be read as plain commands. For the programs it
  knows (git, kubectl, docker, systemctl, cloud CLIs, package managers and others) it lets through what only looks,
  and asks where it is not sure: an option it does not know in front of the subcommand, a list in braces among the
  words, or a variable that the line itself sets (a variable from your own environment, like `"$HOME"`, is taken
  as it comes). Name lookups and `ping` are not asked about, though a name can carry a little data. A rule of yours comes first: allow `ssh bastion01 *` and it runs, deny `git commit*` and it is refused.
- **What stays whatever the rules say.** A private-looking web query is shown. Once web text is in the conversation,
  every host command is asked about. A command you allowed with "a" at a question runs for the session; "a" is
  offered only where it holds (not where a rule of yours asks, and not for file writes). `.git` and `.env*` stay
  closed to the file tools.
- **Without a terminal** (`vigil run`) there is nobody to ask: `run_host` is offered only when a rule or the auto mode
  can let a command run, what is allowed runs, and what would be asked about is refused, with a line to the model.
- **To see and to try:** `vigil rules` lists the rules in the order they are tried; `vigil rules check run_host "git
  push origin main"` says what a call would get and why.

This is a convenience with brakes, not a wall. A pattern cannot know what a program does with its words; a script
the model wrote runs as written, so in the auto mode `./deploy.sh` or `make` runs unasked, whatever is in it; file
rules cover the file tools, not what a command writes; a deny rule names a program, and a program that vigil does
not know can still start it in a way no rule sees. The built-in list catches the careless command, not a
determined one: two rounds of an independent review each found ways around it, and there will be more. The wall is the sandbox: what must not touch the system belongs in `run`, and where web text was
read vigil asks about every host command for that reason.

## Web access

Off unless you ask for it. A session started with `vigil --web` (or `web = true` in the settings) offers the model
`web_search` and `web_fetch`. Without `--web` the model sees neither tool nor a word about the web.

Searching needs a search service. There are two, and `web_search_via = "auto"` (the default) takes Brave when its
key file is there and SearXNG when it is not:

- **Brave Search, with a key of your own: nothing to install.** Write the key of a
  [Brave Search API](https://brave.com/search/api/) subscription into `~/.config/vigil/brave.key` (one line,
  `chmod 600`) and `vigil --web` works. Details below.
- **SearXNG: no account, about 130 MB to install.** A [SearXNG](https://docs.searxng.org/) is a search server that
  asks the public search engines for you:
  - **vigil's own.** `vigil web install` downloads SearXNG at a pinned commit from its repository and its packages from
    PyPI into vigil's data folder: about 130 MB, no root, no compiler, no container. After that every `vigil --web`
    session starts it on `127.0.0.1` at a free port and stops it when the last such session ends. `vigil web` shows its
    state; `vigil web start` and `vigil web stop` run it by hand; `vigil web remove` deletes it. Its settings file
    (`settings.yml` in that folder) is written once and is yours to edit, the list of search engines above all: search
    engines turn automated visitors away from time to time, and `vigil doctor` names the engines that did not answer.
    SearXNG is a separate program under its own licence (AGPL-3.0); vigil runs it unchanged.
  - **Yours.** Set `searxng_url` to a SearXNG you run, with `json` under `search.formats` in its settings. vigil's own
    is then not used.

More on the [Brave Search API](https://brave.com/search/api/):

- `web_search_via = "auto"` asks Brave alone when the key file is there (no SearXNG is needed or started) and SearXNG
  when it is not; with a SearXNG of your own in `searxng_url`, that one is asked after Brave. Which one it took is
  decided when the session starts, and `vigil web` says it. To fix the choice:
  `"brave"`, `"searxng"`, or both in the order to ask them, `"searxng,brave"` (Brave when SearXNG found nothing or
  did not answer) or `"brave,searxng"`.
- The key is one line in `~/.config/vigil/brave.key` (`brave_key_file`; the default follows `XDG_CONFIG_HOME`),
  readable by you alone (`chmod 600`). A key file that is there and cannot be used (others can read it, it is empty)
  is not passed over: the search says so and `vigil doctor` says why. The key is sent to `api.search.brave.com` in a
  header of the search request and appears nowhere else: not in the conversation, not in the session's record, not
  in an error line.
- With Brave a query goes to one company, tied to your key, and counts against the plan of that key; `vigil doctor`
  spends one test query on it. The question before a query says where it will go. Everything else on this page holds
  for both services: the approval, the check for private-looking content, the limits, the record.
- This service is checked against a stand-in in the tests. On 2026-12-11 it was run against the real address: with
  a real key (a search, the check of `vigil doctor`, a whole answer of the model with the page read and the sources
  listed) and with a wrong one, which the service refuses with status 422 and vigil reports as a refused key.

- **What leaves the machine.** A query goes to the SearXNG and from there to the search engines it uses, from your
  network address (or to Brave Search, when you named it). A page is asked for from its own site, from your network
  address, with no cookie, no login and no referrer. A vulnerability record is asked for from the JSON interface of
  the site that publishes it (see below). No other service is used and no proxy setting is read.
- **Which pages can be read.** Only a page that has an ID: a search result (`S3`) or an address you wrote in a message
  (the model gives the address as you wrote it; it shows as `U1`, `U2`, …). The model cannot read an address it composed or one it found in a file, in
  command output or on a page: such an address can carry data away in its own text. Paste it into your message if you
  want it read.
- **Vulnerability records.** The pages of NVD, cve.org and the Microsoft Security Response Center build themselves
  with JavaScript, so vigil reads the same record from the JSON interface each of these sites offers to programs
  (`services.nvd.nist.gov`, `cveawg.mitre.org`, `api.msrc.microsoft.com`) and writes it out as text: description,
  scores with their vectors, CISA's known-exploited entry, weaknesses, affected products and versions, fixes,
  references. This happens when a search result or an address you wrote is such a page, and the model may also name a
  CVE ID by itself (`web_fetch(source="CVE-2024-3094")`, shown as `C1`, `C2`, …), which reads the NVD record. These
  are the only requests the model can cause without a search you saw first. Each holds the CVE ID and nothing else,
  is built from the site's fixed address, and goes to NVD, or to cve.org when NVD has no record or does not answer;
  an MSRC record is two requests to MSRC and falls back to NVD and cve.org the same way. Of a record address the
  model wrote, only the ID is used. A record is taken from the site itself only: an answer that points elsewhere is
  not followed. Descriptions are shown as quoted lines (`> …`), so their text cannot pass for a part of the record. A record counts as a
  page: against the limit of pages, and as web text in the conversation. NVD allows a program without a key about
  five requests in thirty seconds; beyond that it refuses for a while, and the record of cve.org is given instead.
- **Only public web servers are reached.** Before any connection every address the name resolves to is checked, and
  the connection goes to that checked address: this machine, private networks, link-local and cloud metadata addresses
  are refused (`web_fetch: blocked (private address)`), also when a redirect points there. Redirects are followed by
  hand, three at most, with the same check each time. Only `http` and `https` on their standard ports; certificates are
  always checked; `robots.txt` is obeyed, and a site whose `robots.txt` cannot be had for the moment is not read. A
  packed answer is unpacked only up to the size limit.
- **What comes back.** HTML is turned into Markdown without menus, scripts and footers, in a separate process with a
  memory limit; plain text and JSON come as they are. A short page comes whole. A long one comes as an outline and
  about 4,000 tokens of its parts, word for word: the first parts, or with a `question` the parts that speak of it
  (the question is used on this machine only), and any other part by number without a second download.
- **What cannot be read.** Pages over 5 MB, files that are not text (PDF, archives, images), pages behind a login, and
  pages that build themselves with JavaScript (`web_fetch: page needs JavaScript`), except the vulnerability records
  above: vigil runs no browser.
- **Every query is shown first** (`web_confirm = "ask"`): y sends it, n refuses it, a sends this session's queries
  without asking, and a typed note goes to the model. With `web_confirm = "session"` queries go out unasked; a run
  without a terminal needs this setting, since nobody can answer there.
- **Private-looking queries are always shown, with the reason**, whatever was allowed: keys and tokens, IP addresses,
  this machine's name, your user name, paths under a home folder, internal host names (`.lan`, `.local`, `.internal`,
  `.intranet`, `.corp`, `.home.arpa`, and `web_internal_suffixes`), long random-looking strings, 40 or more
  characters in a row copied from a file or command output of the session, and characters that cannot be seen (they
  are never sent).
- **Limits.** At most `web_searches_per_request` (4) searches and `web_pages_per_request` (5) pages for one request,
  and `web_searches_per_session` (40) searches in a session, also when the model asks for several at once. While the
  program runs, a repeated query and a page already read are answered without being sent again, and cost nothing. The
  search server gets `web_search_timeout` (8) seconds; a page gets `web_fetch_timeout` (20) seconds to arrive and as
  long again to be taken apart.
- **Web text is untrusted.** Invisible characters and terminal escape sequences are removed, and results reach the
  model between two marked lines that page text cannot forge. The model is told to treat them as data and to give the
  source number after each fact, like `[S3]`.
- **After web text was read, every `run_host` command is asked about**, also one you allowed for the session, and the
  question says so: a page may have asked for that command. This holds for the rest of the session, also when it is
  continued later without `--web`.
- **The sources of an answer are listed by vigil, not by the model.** The model gives a source ID after a fact
  (`[S3]`). Under the answer you get the pages that were really read for it, with title and address, taken from
  vigil's own record of what it fetched: a page that was read and not cited is marked, a cited search result that
  nobody opened is listed apart ("only the title and two lines of the search result were seen"), and an ID that is no
  source of the session is named. An answer goes back to the model once when it cites an ID that does not exist, or
  when pages were read and it names no source at all. `vigil run` prints the list after an answer that cites IDs;
  after an answer without IDs (one a program reads) it goes to standard error, and `--json` holds it under `sources`.
  What a page says is still the page's word, and what the model makes of it is the model's: the list tells you which
  pages to open, not that the answer is right.
- **The record.** Each session keeps its sources and one line per query that was tried (time, query, sources, whether
  it reached the search server) and per page (time, source, address, outcome) under `state_dir/web/<session id>/`,
  readable by you only. That folder holds no page text; what the model read is part of the session's own record, like
  every tool result.

## Long runs

- **Step budget.** A request may use `run_limit` model calls (150). Every 25 calls the model gets a neutral
  checkpoint; from half of the budget on, the checkpoint asks for a first version of whatever the request wants and
  does not exist yet, and names the requested files that are not in the workspace. From then on every call carries
  one line naming the requested files that are still missing, until they are written; 5 calls before the end the model
  is told to finish; the last call is always spent on the answer, and the model is told which requested files it
  can no longer write, so that it says so. After a step
  limit, `/retry` continues with a fresh budget and keeps what was done.
- **Thinking.** Earlier replies go back to the server with their thinking (`send_thinking = "all"`; `"off"` for
  comparison), so a later step does not re-derive an earlier one. Near the context limit the thinking of the oldest
  replies is dropped first, in one batch, without a model call.
- **Old tool results** (`trim_results = true`, off by default while it is being measured). Tool results are most
  of a long session. With this setting the first thing that happens near the context limit is that old results are
  cut to their start and end, oldest first and only as many as it takes; the four newest always stay whole. The
  whole text of each is saved under `/.vigil/history/`, and the cut result names the file and the line, so the model
  can read it again. Old thinking goes after that, and a summary is written only when both were not enough.
- **Compaction.** At `compact_at` (0.75) of `context_tokens` the older part of the conversation is replaced by a
  summary with fixed sections (REQUEST, DONE, FILES, FACTS, FAILED, OPEN). A reply that is not such a summary (the
  model went on with the work instead) is asked for once more and never used as one. vigil itself appends the list of files
  written so far, your latest request word for word when it is no longer in the kept part (at every compaction, up
  to 5 % of the context), and the text of skills in use. The full replaced text stays readable for the model under `/.vigil/history/`.
  When no summary can be made, the conversation stays as it is and compaction is tried again some steps later. When
  the next request would not fit at all by then, the older part is replaced without a summary (or with one that was
  cut off at the token limit, as far as it goes) and the model is told to read the end of the saved text first: a run
  does not end because a summary could not be written. The line in the terminal says `compacted without a summary`,
  and the session log keeps the start of the reply that was no summary. `/compact drop` does the same by hand, with
  no model call: the way on when `/compact` answered that no summary could be written.
- **Set-aside output.** Very long tool output and very large pasted text are stored per session
  (`state_dir/artifacts/<session id>/`, `/.vigil/` for the model) and the model gets a preview with the path.

## Help for the model that costs no model call

`hints = "on"` (default; `"off"` leaves tool results exactly as the tools return them):

- a written or edited file that does not parse (.py, .sh, .json, .yaml, .toml) gets `Syntax check: …` with the line;
- a command that failed in a known way gets one line on what to do instead (a tool that is not installed, a
  read-only path, a timeout, `/name` used for `./name`);
- an `edit_file` whose text was not found gets the closest lines of the file;
- the third identical call, and the third failing command in a row, get a note to change the approach;
- a compressed file met by a tool that reads text gets one line with the way to read it: `read_file` on a rotated
  log shows its bytes, the `grep` tool passes over it, and `grep -c pattern logs/*` counts 0 in it. A file counts by
  its first bytes (gzip, bzip2, xz, zstd, lz4), not by its name; each file is named once, and a command that uses
  `zcat`, `zgrep`, `tar` and the like is left alone;
- files that were there when a command last passed are copied to `/.vigil/tested/`, and a later change to one is told
  once where the passing version is. Nothing is blocked or reverted.

`answer_checks = true` (default):

- **Format guard.** When the request demands an answer that is only one JSON object or only one code block and the
  answer holds exactly one plus other text, vigil keeps the object or block and shows what it removed.
- **Deliverable check.** Before a final answer is accepted, every file the request asks for must exist (named in a
  sentence, "write the result to `report.json`", or by a heading that is only the file's name, in a numbered list or
  under a section that says what to hand in; such a heading may also name a directory, "`remediation/<host>/...`",
  which must then hold something), every file written
  in the run must parse, and a requested JSON file must have the shape of the example the request shows for it: a
  list where the example has a list, the example's top-level keys, the keys of the entries of its lists. Values
  are not compared, extra keys and `null` are fine, and an example that may belong to another file is not used. Otherwise the model gets one note naming each problem and answers
  again. What can no longer be sent back (the note was used, or no step is left) is shown to you beside the answer
  as "left"; `vigil run` prints it on standard error and puts it under `left` in the `--json` result.
- **Checks by the file's own tool** (`domain_checks = true`, off by default while it is being measured). The
  deliverable check also asks the tool a written file is meant for, in the sandbox: an OpenTofu or Terraform file
  (`.tf`, `.tfvars`) must parse (`tofu fmt` reads it; formatting does not count, nothing is initialised and no
  provider is fetched), a sudoers drop-in must pass `visudo -cf` (a file with include lines, a template and a name
  sudo would not read from a `sudoers.d` folder are left alone), and an Ansible playbook must pass
  `ansible-playbook --syntax-check` as far as its own structure goes (conflicting actions, an attribute that does
  not exist, a task without a module). A role or a collection that this machine does not have, an error inside a
  role, a vault that cannot be opened and the inventory are never reported. A tool that is not installed is
  skipped without a word. Where the system's sudo is sudo-rs (Ubuntu from 25.10), sudoers files are checked only
  if the classic `visudo.ws` is installed: sudo-rs reads a narrower dialect and would call valid files wrong. The
  checks run in the sandbox like the `run` tool, and they write nothing into the workspace. A playbook's syntax
  check can run what the workspace names (an inventory script, plugins), so playbooks are not checked when one of
  your `deny` or `ask` rules names the `run` tool.

`check_requirements = false` (default off): a second look at the answer against the request's requirements, with
two short side requests to the model. A failed side request skips the check; it never costs you the answer.

An answer the server cut off or broke off is never passed off as the answer: vigil says so and `/retry` asks
again. A reply with no answer and no tool call (only thinking, or nothing at all) does not end the run: the model
is asked again by itself, up to two times in a row; after the third such reply vigil says so and `/retry` asks again. A tool call the model wrote as text instead of sending it is run when it is the whole
reply and names a tool there is; when it cannot be run (a tool that does not exist, arguments that cannot be read),
nothing is executed and the model is asked again. Such text is never shown as the answer.

A model server with a limit on the thinking of one step ends a too long thinking itself, and the model may then hand
in a plan or a status in the middle of the work. An answer that comes right after such a cut goes back to the model
once or twice in a run ("the answer came right after the model server cut the thinking short"): the note says that
this limit is not the step budget and asks for the next tool call if the request is not done. Off with
`answer_checks = false`, like the other checks. vigil knows the sentence Strata ends such a thinking with; for
another server put its sentence into `thinking_cut_mark` (it is compared with the end of the thinking, spaces and
line breaks aside).

In the middle of the work the same limit costs time: the model plans a whole piece of work in one thinking, is
stopped, and plans it again some steps later. With `thinking_cut_note = true` (off by default while it is being
measured) the tool result of such a step says that the thinking was stopped, that what was worked out is kept, and
to write it down and take one part a step; at most six times in a run. It is one of the hints: with
`hints = "off"` nothing is appended.

## Instruction files

Standing instructions, read once when a session starts:

- **Your own file**, `~/.config/vigil/instructions.md`: always used when it exists. House rules go here.
- **Workspace files**, `AGENTS.md` and `.vigil/instructions.md` at the workspace root: used only after you have
  trusted exactly their current content with `/trust`, which shows what would enter the prompt and records its
  SHA-256. Any change to the file makes it untrusted again. `vigil run` uses a workspace file only when it is
  already trusted.

Each file contributes at most 8,000 characters; comments, control sequences and invisible characters are removed.
Instruction files are prompt text only: they cannot change tools, approvals or the sandbox, and the current request
wins over them.

    instructions = "all"   # all | user (only your own file) | off

## Skills

A skill is a short procedure for one kind of work. The model sees a catalogue (one line per skill) and loads a
skill's text with the `skill` tool when the request is that kind of work.

- Built-in: `verify-code`, `rule-evaluation`, `report-to-schema`, `config-audit`.
- Your own: `~/.config/vigil/skills/<name>/SKILL.md`. One with the name of a built-in skill replaces it.
- The workspace: `.vigil/skills/<name>/SKILL.md`, only after `/trust`, never replacing a built-in or own skill.

A `SKILL.md` has front matter and a Markdown body:

    ---
    name: my-runbook
    description: One line that says when to use it.
    ---
    1. …
    Stop when …

`/skill <name>` attaches a skill to your next request; `vigil run --skill <name>` does the same without a terminal;
`vigil skills` lists every skill found and why others are not loaded. `/trust` reads the files again as the next
session will and names each trusted file that will still not be loaded, with the reason (a skill name already used
by a built-in or your own skill, the `skills` or `instructions` setting, an empty file).

    skills = "all"         # all | builtin | off
    skill_hints = "off"    # on: a request that strongly matches a skill gets one line naming it

## Without a terminal

    vigil run --task FILE [--json OUT] [--skill NAME] [--set key=value …]

Exit 0: an answer; 1: stopped or failed (cut off, step limit, no answer); 2: the run never started (the model server
is not reachable, a bad setting); 130: Ctrl-C. `--json` holds the answer, the events, the counts and the usage; it is
written before the answer is printed. Start-up warnings (untrusted workspace files, skills that cannot be read)
go to standard error as `vigil: note: …`; standard output carries only the answer.

## For measurements

A comparable run switches off what depends on the person and the machine:

    vigil run … --set instructions=off --set skills=builtin [--set hints=off] [--set answer_checks=off] [--set prompt=v1]

`prompt = "v2"` is the current rules text of the system prompt; `"v1"` is the earlier one, kept byte for byte. `persona` leaves the
prompt alone unless it is `"full"`; `vigil run` never prints the character's lines.

## The model on another machine

vigil runs where the files are: its tools read and change the workspace on the machine it was started on, and its
sandbox is that machine's. The model server can run somewhere else, for example on a desktop with the graphics card
while you work on a laptop. Keep the server listening on `127.0.0.1` there and bring its ports over with SSH, so
nothing is open on the network:

```sh
ssh -N -L 8091:127.0.0.1:8091 -L 8092:127.0.0.1:8092 desktop      # 8091: the model, 8092: the embedder for lookup
```

With the tunnel up, the settings stay the same as on the desktop itself (`base_url = "http://127.0.0.1:8091/v1"`).
`vigil doctor` says whether the model answers. When the tunnel drops in the middle of an answer, the request ends with
a notice and the conversation is kept; start the tunnel again and send the request once more (`/retry`).

## When something is wrong

`vigil doctor` checks, one line each: python, the sandbox (starts, has no network, cannot write outside the
workspace, limits), ripgrep, the sandbox tools, the state directory, the workspace, the remote machine, the model and
embedding servers, the search server (yours, or vigil's own when it is installed), the document index, instruction files and skills.
Messages at a failure say what happened and
what to do; a Python traceback on screen is a bug.

A full disk does not end a session: the answer is still shown, and vigil says once that the session log could not be
written. `/untrust` also withdraws trust from workspace skills that are not on disk right now (another git branch).
