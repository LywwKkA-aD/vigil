"""Assembly of the agent: the framework's loop and middleware, plus our model client, repair and command tools."""
import re
import secrets
from pathlib import Path

import deepagents.middleware.filesystem as framework_files
import openai
from deepagents.backends import CompositeBackend
from deepagents.middleware import FilesystemMiddleware, FilesystemPermission
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain.agents.middleware import (AgentMiddleware, HumanInTheLoopMiddleware, ModelCallLimitMiddleware,
                                         ModelRetryMiddleware, ToolErrorMiddleware)

from vigil.again import AskedAgain
from vigil.annotate import Annotations
from vigil.artifacts import session_dir
from vigil.budget import StepBudget
from vigil.checks import RanCodeCheck, RequirementCheck, _run_messages
from vigil.compact import Compaction, ThinkingSent
from vigil.config import Config
from vigil.cutshort import ThinkingCut
from vigil.deliverables import DeliverableCheck, LeftOver, still_missing
from vigil.web.cited import SourceCheck, SourceList
from vigil.envsheet import HEADING as ENVIRONMENT
from vigil.files import WorkspaceFiles
from vigil.formatguard import FormatGuard
from vigil.frame import Frame, make_frame
from vigil.hosttool import make_run, make_run_host, scratch
from vigil.index.lookup import make_lookup
from vigil.model import LocalChat, make_model, silent
from vigil.prompts import system_prompt
from vigil.refusal import NO_TERMINAL, NO_TERMINAL_CALL, REFUSED_AGAIN, REJECTED
from vigil.sandbox import home_inside, kept_read_only, tool_dirs
from vigil.repair import EmptyReply, ToolCallRepair
from vigil.skilltool import make_skill_tool
from vigil.rules import ALLOW, ASK, DENY, Rules
from vigil.web.tool import SEARCH, WEB_ALLOW, WEB_IN_CONTEXT, Web, WebLimits, make_web_fetch, make_web_search, unusable, used_in

FILE_TOOLS = ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]

# The framework's advice for a read cut to fit names an `execute` tool that vigil does not have, and set-aside results
# under /.vigil/ are not visible to sandboxed commands; say what works here. ({file_path} is filled in by the framework.)
framework_files.READ_FILE_TRUNCATION_MSG = (
    "\n\n[Output was cut to fit. Read further lines with a larger offset. The rest of a line too long to show here "
    "cannot be read with read_file: run the command that printed it again with its output piped through "
    "`fold -w 2000` (or `jq .` for JSON); for a file in the workspace, use `run` with `fold`, `cut -c` or `jq`.]")
GREP_DESCRIPTION = framework_files._GREP_TOOL_DESCRIPTION_WITHOUT_EXECUTE.replace(
    "under the artifacts root (`/large_tool_results/` by default)", "under `/.vigil/large_tool_results/`")
PROTECTED = ["/**/.git", "/**/.git/**", "/.env*", "/**/.env*"]     # every .git: a repository's folder, a worktree's file


def _tool_error(exc: Exception, request) -> str:
    """Every exception raised by a tool goes back to the model as an error result instead of ending the run."""
    return f"`{request.tool_call['name']}` failed: {type(exc).__name__}: {exc}"


def _reply(state) -> object:
    """Which model reply the tool calls being run belong to: its message id (or position), None if unknown."""
    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            return messages[index].id or index
    return None


class WorkspaceGone(AgentMiddleware):
    """A workspace moved or deleted during the session is reported by every tool that works in it. Without this check
    write_file created an empty folder at the old path and the session went on there, run_host included."""

    TOOLS = (*FILE_TOOLS, "run", "run_host")

    def __init__(self, workspace: Path) -> None:
        super().__init__()
        self._workspace = workspace

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call.get("name") in self.TOOLS and not self._workspace.is_dir():
            return ToolMessage(f"Error: the workspace {self._workspace} no longer exists (moved or deleted during this "
                               "session); nothing was done. Tell the engineer.", tool_call_id=call["id"],
                               name=call["name"], status="error")
        return await handler(request)


_REFUSAL = {"lc_source": "hitl_interrupt_decision", "lc_data": {"decision": "reject"}}     # the mark of a refusal


def _refused_before(messages: list, call: dict) -> bool:
    """Whether a call with the same tool and arguments was refused without a reason since the latest request. A
    refusal with a typed reason is guidance ("not yet: first create the directory"): the call may come again."""
    run = _run_messages(messages)
    refused = {m.tool_call_id for m in run if isinstance(m, ToolMessage)
               and m.additional_kwargs.get("lc_source") == _REFUSAL["lc_source"]
               and (m.additional_kwargs.get("lc_data") or {}).get("decision") == "reject"
               and str(m.content).endswith((REJECTED, NO_TERMINAL, NO_TERMINAL_CALL, REFUSED_AGAIN))}
    return any(c["id"] in refused and c["id"] != call["id"] and c["name"] == call["name"] and c["args"] == call["args"]
               for m in run if isinstance(m, AIMessage) for c in m.tool_calls)


class RefusedOnce(AgentMiddleware):
    """A call the engineer refused is not put before them a second time in the same request: a model told "not
    approved" has sent the very same command again at once. The next request may lead to it again and is asked."""

    def __init__(self, gated: dict) -> None:
        super().__init__()
        self._gated = gated

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        rule = self._gated.get(call.get("name"))
        # only a call that would be asked about: a command allowed for the session since the refusal runs
        if (rule is not None and _refused_before(request.state["messages"], call)
                and (rule.get("when") is None or rule["when"](request))):
            # marked like the refusal it repeats: the checks of the final answer look for a refusal in the run
            return ToolMessage(REFUSED_AGAIN, tool_call_id=call["id"], name=call["name"], status="error",
                               additional_kwargs=dict(_REFUSAL))
        return await handler(request)


DENIED = ("Not run: {why}. This is a standing rule of the engineer, not a question to ask again: do the task another way, "
          "or say in the answer that this step could not be done.")


class Denied(AgentMiddleware):
    """A call that a deny rule of the engineer names is refused before anything else looks at it."""

    def __init__(self, rules: Rules, workspace: Path) -> None:
        super().__init__()
        self._rules, self._workspace = rules, workspace

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        verdict = self._rules.verdict(call.get("name"), call.get("args"), self._workspace)
        if verdict.decision == DENY:
            return ToolMessage(DENIED.format(why=verdict.why), tool_call_id=call["id"], name=call["name"], status="error",
                               additional_kwargs=dict(_REFUSAL))
        return await handler(request)


class RealPaths(AgentMiddleware):
    """File tools call the workspace "/". Models also pass its real path (they see it in command output); accept it."""

    def __init__(self, workspace: Path) -> None:
        super().__init__()
        self._root = str(workspace).rstrip("/")

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        args = call.get("args")
        if call.get("name") in FILE_TOOLS and isinstance(args, dict):
            changed = {key: "/" + value[len(self._root):].lstrip("/") for key, value in args.items()
                       if key in ("file_path", "path") and isinstance(value, str)
                       and (value == self._root or value.startswith(self._root + "/"))}
            if changed:
                request = request.override(tool_call={**call, "args": {**args, **changed}})
        return await handler(request)


def web_folder(cfg: Config, session_id: str) -> Path:
    """Where a session keeps its web sources and its log of queries: beside its other state, outside the folder the
    model reads as /.vigil/."""
    return Path(cfg.state_dir) / "web" / (re.sub(r"[^A-Za-z0-9_-]", "_", session_id) or "_")


def build_agent(cfg: Config, checkpointer, *, model: LocalChat | None = None,
                session_allow: set[tuple[str, str]] | None = None, extra_middleware: tuple = (),
                frame: Frame | None = None, session_id: str | None = None, journal=None, web: Web | None = None):
    """`session_allow` holds (command, workspace) pairs the user allowed for this session; it is read at call time.
    `frame`: what a session fixed at its start (tools, prompt sections); a session passes the same one every time.
    `session_id` names the folder of set-aside files; without it the agent gets a new folder of its own.
    `journal` (vigil.undo.Journal): told about every write of the file tools in the workspace, for /undo.
    `web` (vigil.web.tool.Web): the session's web use, when its frame offers web_search; without it the agent gets
    one of its own."""
    workspace = Path(cfg.workspace)
    frame = frame or make_frame(cfg)
    rules = Rules.of(cfg)
    model = model or make_model(cfg)
    allow = session_allow if session_allow is not None else set()
    # When an allow was first seen: None for allows older than this agent, else the reply being resumed then. The
    # predicate runs again when a run resumes, and must give the same answer: an allow given while the calls of one
    # reply were being asked about ("a" to one of two identical calls) applies to later replies only, so the other
    # call still gets the answer the engineer gave it.
    granted: dict[tuple[str, str], object] = dict.fromkeys(allow)

    def allowed(key: tuple[str, str], request) -> bool:
        if key not in allow:
            return False
        reply = _reply(request.state)
        return not (reply is not None and granted.setdefault(key, reply) == reply)

    def needs_approval(request) -> bool:
        command = request.tool_call["args"].get("command")
        if not isinstance(command, str):                  # arguments of the wrong type are never run unasked
            return True
        if web_read():                                    # a page may have asked for this command: nothing that can
            return True                                   # reach the network runs unasked once web text was read
        if allowed((command, str(workspace)), request):   # "a" at the question: the engineer's latest word on this command
            return False
        return rules.verdict("run_host", request.tool_call["args"], workspace).decision != ALLOW

    def why(name: str, call: dict) -> str:
        """What the question says about a call that a rule or the auto mode asks about."""
        verdict = rules.verdict(name, call.get("args"), workspace)
        if verdict.decision != ASK:
            return ""
        return f"{verdict.why} (asked about in the auto mode)" if verdict.built_in else verdict.why

    def rule_asks(name: str, default: bool):
        def when(request) -> bool:
            decision = rules.verdict(name, request.tool_call.get("args"), workspace).decision
            return decision == ASK or decision != ALLOW and default
        return when

    def query_needs_approval(request) -> bool:
        query = request.tool_call["args"].get("query")
        if unusable(query) or web.answered(query):        # nothing will be sent: the tool answers by itself
            return False
        if web.why_ask(query, request.state["messages"]):
            return True                                   # private-looking content is always shown, whatever was allowed
        decision = rules.verdict(SEARCH, request.tool_call["args"], workspace).decision
        if decision in (ASK, ALLOW):
            return decision == ASK
        return cfg.web_confirm == "ask" and not allowed((WEB_ALLOW, str(workspace)), request)

    # File tools see the workspace; tool output that is too long for the conversation is set aside in this session's
    # folder under the state directory and shown to the model as /.vigil/..., so nothing appears in the user's project.
    session_id = session_id or "agent-" + secrets.token_hex(4)
    artifacts = session_dir(cfg, session_id)
    files = CompositeBackend(default=WorkspaceFiles(workspace, journal=journal),
                             routes={"/.vigil/": WorkspaceFiles(artifacts),
                                     # the same directory that sandboxed commands see as /tmp
                                     "/tmp/": WorkspaceFiles(scratch(cfg))},
                             artifacts_root="/.vigil")

    if frame.web and web is None:
        web = Web(cfg, web_folder(cfg, session_id))
    if not frame.web:
        web = None
    # a session that read web text and goes on without web access still has that text in its conversation
    read_before = web is None and used_in(web_folder(cfg, session_id))

    def web_read() -> bool:
        return read_before or web is not None and web.used()

    gated: dict = {"run_host": {"allowed_decisions": ["approve", "reject"], "when": needs_approval,
                                "description": lambda call, state, runtime: WEB_IN_CONTEXT if web_read() else why("run_host", call)}
                   } if frame.run_host else {}
    if web is not None:
        gated[SEARCH] = {"allowed_decisions": ["approve", "reject"], "when": query_needs_approval,
                         "description": lambda call, state, runtime: (web.why_ask(call["args"].get("query"), state["messages"])
                                                                      or why(SEARCH, call))}
    if cfg.ask_writes:
        gated["write_file"] = gated["edit_file"] = {"allowed_decisions": ["approve", "reject"]}
    for name in ("run", "write_file", "edit_file"):       # a rule can ask about what runs unasked otherwise, or allow a write
        if rules.mentions(name, ASK, ALLOW):
            gated[name] = {"allowed_decisions": ["approve", "reject"], "when": rule_asks(name, name != "run" and cfg.ask_writes),
                           "description": lambda call, state, runtime, name=name: why(name, call)}

    # Started in ~ (or above it): the engineer's dot-files and dot-folders are not the model's to write, as in the sandbox.
    # So are vigil's own config and state folders and what the home's dot-entries link to, where the workspace holds them.
    home, own = home_inside(workspace), []
    if home is not None:
        prefix = "" if home == workspace else "/" + home.relative_to(workspace).as_posix()
        own = [f"{prefix}/.*", f"{prefix}/.*/**"]
    for kept in kept_read_only(workspace, Path(cfg.state_dir), tool_dirs(cfg.tool_dirs)):
        own += [f"/{kept.relative_to(workspace.resolve()).as_posix()}", f"/{kept.relative_to(workspace.resolve()).as_posix()}/**"]
    environment = any(section.startswith(ENVIRONMENT) for section in frame.sections)
    middleware = [
        PatchToolCallsMiddleware(),      # a call left without a result (cancel, unanswered approval) gets one
        # outside the repair, so that it sees the reply after the repair; its late notes name the requested files
        # that do not exist yet
        StepBudget(cfg.run_limit, missing=(lambda state: still_missing(cfg, state)) if cfg.answer_checks else None),
        ToolCallRepair(),
        FilesystemMiddleware(
            backend=files, tools=FILE_TOOLS, custom_tool_descriptions={"grep": GREP_DESCRIPTION},
            permissions=[FilesystemPermission(operations=["read", "write"], paths=PROTECTED, mode="deny"),
                         *([FilesystemPermission(operations=["write"], paths=own, mode="deny")] if own else [])],
            tool_token_limit_before_evict=4000),
        *([Denied(rules, workspace)] if rules.active else []),     # outside the approval: a denied call is not asked about
        *([WebLimits(cfg, web)] if web is not None else []),      # outside the approval: no question about a query over the limit
        RefusedOnce(gated),              # outside the approval: a call refused once in this request is not asked again
        HumanInTheLoopMiddleware(gated, interrupt_mode="per_call"),
        ModelCallLimitMiddleware(run_limit=cfg.run_limit, exit_behavior="end"),
        Compaction(cfg, model, session_id, frame.reattach),
        ToolErrorMiddleware(_tool_error),
        WorkspaceGone(workspace),
        RealPaths(workspace),
        # after RealPaths: it sees paths as the file tools do
        *([Annotations(cfg, scratch(cfg), artifacts, environment=environment)] if cfg.hints == "on" else []),
        # A connection that fails is tried again; a server that took the request and stayed silent is not: it is most
        # likely still working on it, and a second copy would only wait behind the first.
        ModelRetryMiddleware(max_retries=2, on_failure="error",
                             retry_on=lambda exc: isinstance(exc, openai.APIConnectionError) and not silent(exc)),
        AskedAgain(),                    # inside the retry and the step budget: the screen ends a reply they drop
        *([ThinkingSent()] if cfg.send_thinking == "all" else []),     # inside the retry: one report per request sent
        # FormatGuard before the checks: after_model hooks run in reverse order, so it sees only the accepted answer
        *([FormatGuard()] if cfg.answer_checks else []),
        # after the checks in the order the hooks run: it tells what is left only on the answer that stands
        *([LeftOver()] if cfg.answer_checks else []),
        *([SourceList(web)] if web is not None and cfg.answer_checks else []),
        # checks that may send an answer back: after ModelCallLimitMiddleware, see checks.steps_left
        *([RanCodeCheck(cfg.run_limit)] if cfg.check_ran_code else []),
        *([RequirementCheck(model, cfg.run_limit)] if cfg.check_requirements else []),
        # last in the list, so first to look: a mechanical find is cheaper than the grader's model call
        *([DeliverableCheck(cfg, cfg.run_limit)] if cfg.answer_checks else []),
        *([SourceCheck(web, cfg.run_limit)] if web is not None and cfg.answer_checks else []),
        # looks before the other checks: an answer that only ends a cut thinking is not yet the answer to check
        *([ThinkingCut(cfg.run_limit, cfg.thinking_cut_mark)] if cfg.answer_checks else []),
        # after the checks in the list, so before them in the order the hooks run: a reply with no answer and no
        # tool call is asked again before any check takes it for the answer
        EmptyReply(cfg.run_limit),
        *extra_middleware,
    ]
    tools = [make_run(cfg), *([make_run_host(cfg)] if frame.run_host else []), *([make_lookup(cfg)] if frame.lookup else []),
             *([make_web_search(cfg, web), make_web_fetch(cfg, web)] if web is not None else []),
             *([make_skill_tool(frame.skills)] if frame.skills else [])]
    return create_agent(model, tools, system_prompt=system_prompt(workspace, frame), middleware=middleware,
                        checkpointer=checkpointer)
