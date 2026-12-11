"""Command line: `vigil` (terminal), `vigil run` (one request, no terminal), `vigil doctor` (self-check),
`vigil skills` (the skills found), `vigil docs ...` (the document index)."""
import argparse
import asyncio
import contextlib
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from vigil.config import Config, default_config_path, parse_overrides


def _common(inner: bool) -> argparse.ArgumentParser:
    """The options every command takes. They may stand before or after the command name; a value given after it
    must not wipe out one given before it (argparse does that with ordinary defaults)."""
    common = argparse.ArgumentParser(add_help=False)
    absent = {"default": argparse.SUPPRESS} if inner else {}
    common.add_argument("--workspace", metavar="DIR", help="the directory to work in (default: the current one)", **absent)
    common.add_argument("--config", metavar="FILE", help="settings file (default: ~/.config/vigil/config.toml)", **absent)
    common.add_argument("--set", dest="more_overrides" if inner else "overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one setting, e.g. --set reasoning_effort=xhigh")
    common.add_argument("--auto", action="store_true", **absent,
                        help="the auto mode: what no rule of yours names runs without a question (see `vigil rules`)")
    common.add_argument("--web", action="store_true", **absent,
                        help="this session may search the web and read pages (vigil's own SearXNG, or yours at searxng_url)")
    return common


def _version() -> str:
    try:
        return version("vigil")
    except PackageNotFoundError:           # run from a source tree that was never installed
        return "(version unknown)"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vigil", parents=[_common(False)],
                                     description="A terminal agent for DevSecOps work on a local model.")
    parser.add_argument("-c", "--continue", dest="continue_last", action="store_true",
                        help="continue the last session of this workspace")
    parser.add_argument("--resume", metavar="ID", help="continue the session with this id")
    parser.add_argument("--version", action="version", version="vigil " + _version())
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", parents=[_common(True)], help="run one request to its end without a terminal")
    run.add_argument("--task", required=True, metavar="FILE", help="file with the request, or - for standard input")
    run.add_argument("--json", metavar="OUT", help="write the full result (answer, events, counts) to this file")
    run.add_argument("--skill", action="append", default=[], metavar="NAME",
                     help="attach this skill's text to the request (repeatable; `vigil skills` lists them)")
    model = sub.add_parser("model", parents=[_common(True)], help="start or stop the model servers, or ask their status")
    model.add_argument("action", choices=["start", "stop", "status"])
    sub.add_parser("doctor", parents=[_common(True)], help="check that this machine is ready")
    tools = sub.add_parser("tools", parents=[_common(True)], help="which command-line tools the sandbox has, and install the missing ones")
    tools.add_argument("action", nargs="?", choices=["list", "install"], default="list")
    tools.add_argument("--yes", action="store_true", help="install without asking")
    web = sub.add_parser("web", parents=[_common(True)], help="vigil's own search server (SearXNG): status, install, start, stop, remove")
    web.add_argument("action", nargs="?", choices=["status", "install", "start", "stop", "remove"], default="status")
    web.add_argument("--yes", action="store_true", help="install or remove without asking")
    rules = sub.add_parser("rules", parents=[_common(True)], help="your rules for what runs without a question, and what a call would get")
    rules.add_argument("action", nargs="?", choices=["list", "check"], default="list")
    rules.add_argument("call", nargs="*", help="for check: the tool, then the command, path or query")
    sub.add_parser("skills", parents=[_common(True)], help="list the skills a session here would offer, and why others not")
    docs = sub.add_parser("docs", help="the document index the lookup tool searches")
    docs_sub = docs.add_subparsers(dest="docs_command")
    add = docs_sub.add_parser("add", parents=[_common(True)], help="index a directory or file (Markdown, HTML, text, PDF)")
    add.add_argument("path", help="directory or file to index")
    add.add_argument("--name", help="name of this document set (default: the directory name)")
    docs_sub.add_parser("list", parents=[_common(True)], help="list the indexed document sets")
    remove = docs_sub.add_parser("remove", parents=[_common(True)], help="remove a document set from the index")
    remove.add_argument("name")
    reindex = docs_sub.add_parser("reindex", parents=[_common(True)],
                                  help="re-read changed files and make missing vectors")
    reindex.add_argument("names", nargs="*", metavar="NAME", help="only these document sets (default: all)")
    return parser


def _config(args) -> Config:
    overrides = parse_overrides([*args.overrides, *getattr(args, "more_overrides", [])])
    if args.workspace:
        overrides["workspace"] = Path(args.workspace)
    if getattr(args, "web", False):
        overrides["web"] = True
    if getattr(args, "auto", False):
        overrides["auto"] = True
    return Config.load(Path(args.config) if args.config else default_config_path(), **overrides)


def main(argv: list[str] | None = None, stdin: str | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return int(exit_.code or 0)
    if args.command and (args.continue_last or args.resume is not None):
        print(f"vigil: -c and --resume work only in the terminal interface; `vigil {args.command}` does not continue "
              "a session", file=sys.stderr)
        return 2
    try:
        cfg = _config(args)
    except (ValueError, OSError) as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    if args.command in (None, "run", "skills") and not cfg.workspace.is_dir():   # doctor reports it among its checks
        print(f"vigil: workspace {cfg.workspace} is not a directory; give one with --workspace DIR", file=sys.stderr)
        return 2
    if args.command == "web":
        return _web(cfg, args.action, args.yes)
    if args.command == "rules":
        return _rules(cfg, args.action, args.call)
    if args.command in (None, "run"):
        from vigil.web.managed import ManagedProblem
        try:
            with _search_server(cfg):
                return _session(cfg, args, stdin)
        except ManagedProblem as problem:
            print(f"vigil: {problem}", file=sys.stderr)
            return 2
    return _other(cfg, args)


def _rules(cfg: Config, action: str, call: list[str]) -> int:
    from vigil.rules import ALLOW, ASK, DENY, TOOLS, Rules
    rules = Rules.of(cfg)
    if action == "list":
        print("\n".join(rules.listing()))
        return 0
    if len(call) < 2 or call[0] not in TOOLS:
        print(f"vigil: rules check needs a tool ({', '.join(TOOLS)}) and then the command, path or query", file=sys.stderr)
        return 2
    tool, text = call[0], " ".join(call[1:])
    verdict = rules.verdict(tool, {TOOLS[tool]: text}, cfg.workspace)
    asked_anyway = tool == "run_host" or tool == "web_search" and cfg.web_confirm == "ask" or tool in ("write_file", "edit_file") and cfg.ask_writes
    said = {DENY: "refused", ASK: "asked about", ALLOW: "runs at once"}.get(verdict.decision) or ("asked about" if asked_anyway else "runs at once")
    why = verdict.why or ("no rule names it: the default" if not verdict.decision else "")
    print(f"{tool}: {text}\n{said} ({why})")
    if tool == "web_search" and verdict.decision != DENY:
        print("whatever the rules say: a query that looks private is shown first")
    if tool == "run_host" and verdict.decision != DENY:
        print("whatever the rules say: once web text is in the conversation, every host command is asked about")
    return 0


def _managed(cfg: Config):
    from vigil.web.managed import Managed
    return Managed(Path(cfg.data_dir) / "searxng")


@contextlib.contextmanager
def _search_server(cfg: Config):
    """A web session without a search server of the engineer's own uses vigil's: started here if it does not run,
    and left at the end, which stops it when no other session needs it."""
    from vigil.web.managed import ManagedProblem
    services = cfg.search_services()
    if not cfg.web or cfg.searxng_url or "searxng" not in services:
        yield
        return
    managed, me = _managed(cfg), str(os.getpid())
    try:
        cfg.searxng_url = asyncio.run(managed.start(user=me))
    except ManagedProblem as problem:
        if "brave" not in services:
            raise
        print(f"vigil: {problem}; this session searches through Brave Search alone", file=sys.stderr)
        yield
        return
    try:
        yield
    finally:
        managed.leave(me)


def _web(cfg: Config, action: str, yes: bool) -> int:
    from vigil.web.managed import PIN, ManagedProblem
    managed = _managed(cfg)
    try:
        if action == "install":
            if not managed.installed() and not yes and not _confirmed(
                    f"Download SearXNG ({PIN[:12]}) from github.com and its packages from PyPI into {managed.folder} "
                    "(about 130 MB, no root)? [y/N] "):
                print("nothing installed")
                return 1
            asyncio.run(managed.install())
        elif action == "start":
            print(f"vigil's own SearXNG runs at {asyncio.run(managed.start())} until `vigil web stop`")
        elif action == "stop":
            print("stopped" if managed.stop() else "not running")
        elif action == "remove":
            if not yes and not _confirmed(f"Remove {managed.folder} with the settings file in it? [y/N] "):
                print("nothing removed")
                return 1
            managed.remove()
            print(f"removed {managed.folder}")
        else:
            address = managed.running()
            auto = cfg.web_search_via.strip().lower() == "auto"
            if "brave" in cfg.search_services():
                from vigil.web.search import brave_key
                try:
                    brave_key(cfg)
                    state = "its key file is in order"
                except ValueError as problem:
                    state = str(problem)
                if auto and cfg.searxng_url:
                    print(f"web_search_via = auto: there is a key file for Brave Search, so queries go to Brave Search first, "
                          f"then to your SearXNG at {cfg.searxng_url} ({state})")
                    return 0
                if auto:
                    print(f"web_search_via = auto: there is a key file for Brave Search, so queries go to Brave Search and "
                          f"nothing else is needed ({state})")
                    return 0
                print(f"web_search_via = {', '.join(cfg.search_services())}: queries go to Brave Search too ({state})")
            elif auto:
                print(f"web_search_via = auto: no key file for Brave Search at {cfg.brave_key_path()}, so queries go to SearXNG "
                      "(with a key there nothing has to be installed)")
            if cfg.searxng_url:
                print(f"searxng_url is set: web sessions use {cfg.searxng_url}, not vigil's own SearXNG")
            if not managed.installed() and not address:
                print("vigil's own SearXNG: not installed. `vigil web install` downloads it (about 130 MB, no root, into "
                      f"{managed.folder}); it then starts with every `vigil --web` session")
            else:
                print(f"vigil's own SearXNG: installed ({PIN[:12]}), " + (f"running at {address}" if address else
                      "not running (it starts with a `vigil --web` session)"))
                print(f"settings (yours to edit): {managed.folder / 'settings.yml'}\nlog: {managed.folder / 'searxng.log'}")
    except ManagedProblem as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    return 0


def _session(cfg: Config, args, stdin: str | None) -> int:
    if args.command == "run":
        try:
            return _run(cfg, args, stdin)
        except KeyboardInterrupt:          # Ctrl-C, while the task is read or during the run (cancelled, session closed)
            print("vigil: stopped", file=sys.stderr)
            return 130
    if args.resume is not None:
        from vigil.session import Session
        if args.resume not in {item["id"] for item in Session.listing(cfg)}:
            print(f"vigil: no session {args.resume!r} in this workspace; start vigil and type /resume to list them", file=sys.stderr)
            return 2
    if sys.stdin is None or sys.stdout is None:              # started with a standard stream closed (<&-)
        print("vigil: the terminal interface needs a terminal; for scripts use `vigil run --task FILE`", file=sys.stderr)
        return 2
    from vigil.ui.app import main as terminal_main
    return terminal_main(cfg, session_id=args.resume, continue_last=args.continue_last)


def _other(cfg: Config, args) -> int:
    if args.command == "model":
        from vigil.remote import RemoteError, models
        try:
            code, text = asyncio.run(models(cfg, args.action))
        except RemoteError as problem:
            print(f"vigil: {problem}", file=sys.stderr)
            return 2
        print(text)
        return code
    if args.command == "doctor":
        from vigil.doctor import main as doctor_main
        return doctor_main(cfg)
    if args.command == "skills":
        return _skills(cfg)
    if args.command == "tools":
        return _tools(cfg, args.action, args.yes)
    if args.command == "docs":
        from vigil.index.commands import main as docs_main
        return docs_main(cfg, args)
    return 2


def _confirmed(question: str) -> bool:
    """A yes typed after the question was shown: keys typed ahead of it are dropped first."""
    if sys.stdin is None:                                    # started with <&-: nobody can answer
        print("vigil: nobody can answer the question: standard input is closed; give --yes to install without it",
              file=sys.stderr)
        return False
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _tools(cfg: Config, action: str, yes: bool) -> int:
    from vigil import toolbox
    try:
        there, missing = asyncio.run(toolbox.survey(cfg, toolbox.TOOLS))
    except (OSError, RuntimeError) as problem:
        print(f"vigil: the sandbox could not be asked: {problem}", file=sys.stderr)
        return 2
    if action == "list":
        gone = {tool.name for tool in missing}
        for tool in toolbox.TOOLS:
            print(f"{'missing' if tool.name in gone else 'there  '}  {tool.name:<13} {tool.use}")
        if missing:
            print(f"\n{len(missing)} missing. To install them: vigil tools install (runs: {toolbox.install_line(missing)})")
        return 0
    if not missing:
        print("nothing to install: every tool is there")
        return 0
    if toolbox.brew() is None:
        print(f"vigil: Homebrew is not installed. {toolbox.install_line(missing)[0].upper()}{toolbox.install_line(missing)[1:]}", file=sys.stderr)
        return 2
    print(f"This runs: {toolbox.install_line(missing)}")
    if unseen := toolbox.unseen_prefix(cfg):
        print(f"note: the sandbox does not show Homebrew's folder {unseen}, so commands would not find what it installs; "
              f"add it to the setting tool_dirs (now {cfg.tool_dirs!r})")
    if not yes and not _confirmed("Install now? [y/N] "):
        return 1
    return toolbox.install(missing)


def _skills(cfg: Config) -> int:
    from vigil.skills import builtin_dir, find, own_dir
    from vigil.ui.sanitize import sanitize
    found = find(cfg)
    if not found.files:
        print(f"no skills (built-in: {builtin_dir()}, your own: {own_dir()}, this workspace: .vigil/skills/)")
    for line, _ in found.listing():
        print(sanitize(line))
    for line, warn in found.report():
        if warn:
            print("note: " + sanitize(line))
    return 0


def quiet_stdout() -> None:
    """Send what is still to be printed to /dev/null: the reader of standard output has gone (a closed pipe)."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


def _is_terminal(stream) -> bool:
    try:
        return stream is not None and stream.isatty()
    except (OSError, ValueError):
        return False


def _run(cfg: Config, args, stdin: str | None) -> int:
    from vigil.headless import run_task
    from vigil.ui.sanitize import sanitize
    from vigil.web.cited import cited
    from vigil.web.sources import lines as source_lines
    text, problem = _read_task(args.task, stdin)
    if problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    problem = _json_problem(Path(args.json)) if args.json else None
    if problem:                                              # found before any model work is spent on the run
        print(f"vigil: cannot write the result to {args.json}: {problem}", file=sys.stderr)
        return 2
    result = asyncio.run(run_task(cfg, text, skills=args.skill))
    unwritten = None
    if args.json:                                            # first: a reader of the answer that has gone (| grep -q)
        try:                                                 # must not cost the result file
            _write_json(Path(args.json), result)
        except OSError as problem:
            unwritten = f"vigil: cannot write the result to {args.json}: {problem.strerror or problem}"
    if hasattr(sys.stdout, "reconfigure"):                   # a locale that cannot show every character: the answer
        sys.stdout.reconfigure(errors="replace")             # is printed with ?, and --json keeps it whole
    if result["answer"]:
        answer = sanitize(result["answer"]) if _is_terminal(sys.stdout) else result["answer"]
        try:
            print(answer, flush=True)
        except BrokenPipeError:                              # | head -1: the reader has what it wanted
            quiet_stdout()
    listed = source_lines(result.get("sources") or {}) if result["answer"] else []
    if listed and cited(result["answer"]):                   # the IDs in the answer mean nothing without this list
        try:
            print("\n" + "\n".join(sanitize(line) if _is_terminal(sys.stdout) else line for line in listed), flush=True)
        except BrokenPipeError:
            quiet_stdout()
    else:                                                    # an answer without IDs may be one a program reads: beside it
        for line in listed:
            print(f"vigil: note: {sanitize(line)}", file=sys.stderr)
    for item in result.get("left") or []:                     # the answer may say "done": the reader is told what is not
        print(f"vigil: note: {sanitize(item)}", file=sys.stderr)
    code = 0
    if result["error"]:
        error = sanitize(result["error"]) if _is_terminal(sys.stderr) else result["error"]
        print(f"vigil: {error}", file=sys.stderr)
        code = 2 if result["unreachable"] or result["session"] is None else 1     # 2: nothing was done
    if unwritten:
        print(unwritten, file=sys.stderr)
        code = code or 1
    return code


def _read_task(task: str, stdin: str | None) -> tuple[str, str | None]:
    """The request and None, or "" and why there is none. Read as UTF-8 whatever the locale says: the locale's
    encoding would garble the text without a word."""
    try:
        if task != "-":
            data = Path(task).read_bytes()
        elif stdin is not None:
            data = stdin.encode("utf-8", "surrogateescape")
        elif sys.stdin is None:
            return "", "cannot read the task: standard input is closed"
        else:
            data = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode()
    except OSError as problem:
        return "", f"cannot read the task: {problem}"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "", "cannot read the task: it is not UTF-8 text; convert it first, e.g. with iconv -t utf-8"
    if not text.strip():
        return "", "the task is empty; nothing was sent to the model"
    return text, None


def _json_problem(out: Path) -> str | None:
    """Why the result file cannot be written at `out`, or None. Only a regular file is ever replaced."""
    if not out.parent.is_dir():
        return f"{out.parent} is not a directory"
    if not os.access(out.parent, os.W_OK | os.X_OK):
        return f"{out.parent} is not writable"
    if out.exists() and not out.is_symlink() and not out.is_file():
        return "it is not a regular file"
    return None


def _write_json(out: Path, result: dict) -> None:
    out.unlink(missing_ok=True)                              # a new file, so the mode below holds
    with os.fdopen(os.open(out, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=1))
