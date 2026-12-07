"""Command line: `vigil` (terminal), `vigil run` (one request, no terminal), `vigil doctor` (self-check),
`vigil skills` (the skills found), `vigil docs ...` (the document index)."""
import argparse
import asyncio
import json
import os
import sys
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
    return common


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vigil", parents=[_common(False)],
                                     description="A terminal agent for DevSecOps work on a local model.")
    parser.add_argument("-c", "--continue", dest="continue_last", action="store_true",
                        help="continue the last session of this workspace")
    parser.add_argument("--resume", metavar="ID", help="continue the session with this id")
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
    return Config.load(Path(args.config) if args.config else default_config_path(), **overrides)


def main(argv: list[str] | None = None, stdin: str | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return int(exit_.code or 0)
    try:
        cfg = _config(args)
    except (ValueError, OSError) as problem:
        print(f"vigil: {problem}", file=sys.stderr)
        return 2
    if args.command == "run":
        return _run(cfg, args, stdin)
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
    if args.resume is not None:
        from vigil.session import Session
        if args.resume not in {item["id"] for item in Session.listing(cfg)}:
            print(f"vigil: no session {args.resume!r} in this workspace; start vigil and type /resume to list them", file=sys.stderr)
            return 2
    from vigil.ui.app import main as terminal_main
    return terminal_main(cfg, session_id=args.resume, continue_last=args.continue_last)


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
    if not yes and input("Install now? [y/N] ").strip().lower() not in ("y", "yes"):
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


def _run(cfg: Config, args, stdin: str | None) -> int:
    from vigil.headless import run_task
    try:
        text = (stdin if stdin is not None else sys.stdin.read()) if args.task == "-" else Path(args.task).read_text()
    except OSError as problem:
        print(f"vigil: cannot read the task: {problem}", file=sys.stderr)
        return 2
    result = asyncio.run(run_task(cfg, text, skills=args.skill))
    if args.json:
        out = Path(args.json)
        out.unlink(missing_ok=True)                          # a new file, so the mode below holds
        with os.fdopen(os.open(out, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=1))
    if result["answer"]:
        print(result["answer"])
    if result["error"]:
        print(f"vigil: {result['error']}", file=sys.stderr)
        return 2 if result["unreachable"] else 1
    return 0
