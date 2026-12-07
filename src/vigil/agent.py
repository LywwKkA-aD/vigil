"""Assembly of the agent: the framework's loop and middleware, plus our model client, repair and command tools."""
import os
from pathlib import Path

import openai
from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.middleware import FilesystemMiddleware, FilesystemPermission
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import (HumanInTheLoopMiddleware, ModelCallLimitMiddleware, ModelRetryMiddleware,
                                         ToolErrorMiddleware)

from vigil.checks import RanCodeCheck, RequirementCheck
from vigil.config import Config
from vigil.hosttool import make_run, make_run_host
from vigil.model import LocalChat, make_model
from vigil.prompts import SYSTEM_PROMPT
from vigil.repair import ToolCallRepair

FILE_TOOLS = ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]
PROTECTED = ["/.git/**", "/.env*", "/**/.env*"]


def _tool_error(exc: Exception, request) -> str:
    """Every exception raised by a tool goes back to the model as an error result instead of ending the run."""
    return f"`{request.tool_call['name']}` failed: {type(exc).__name__}: {exc}"


def build_agent(cfg: Config, checkpointer, *, model: LocalChat | None = None,
                session_allow: set[tuple[str, str]] | None = None, extra_middleware: tuple = ()):
    """`session_allow` holds (command, workspace) pairs the user allowed for this session; it is read at call time."""
    workspace = Path(cfg.workspace)
    model = model or make_model(cfg)
    allow = session_allow if session_allow is not None else set()

    def needs_approval(request) -> bool:
        return (request.tool_call["args"].get("command"), str(workspace)) not in allow

    # File tools see the workspace; tool output that is too long for the conversation is set aside under the state
    # directory and shown to the model as /.vigil/..., so nothing appears in the user's project.
    artifacts = Path(cfg.state_dir) / "artifacts"
    for private in (Path(cfg.state_dir), artifacts):
        private.mkdir(parents=True, exist_ok=True)
        os.chmod(private, 0o700)
    files = CompositeBackend(default=FilesystemBackend(root_dir=workspace, virtual_mode=True),
                             routes={"/.vigil/": FilesystemBackend(root_dir=artifacts, virtual_mode=True)},
                             artifacts_root="/.vigil")

    gated: dict = {"run_host": {"allowed_decisions": ["approve", "reject"], "when": needs_approval}}
    if cfg.ask_writes:
        gated["write_file"] = gated["edit_file"] = {"allowed_decisions": ["approve", "reject"]}

    middleware = [
        PatchToolCallsMiddleware(),      # a call left without a result (cancel, unanswered approval) gets one
        ToolCallRepair(),
        FilesystemMiddleware(
            backend=files, tools=FILE_TOOLS,
            permissions=[FilesystemPermission(operations=["read", "write"], paths=PROTECTED, mode="deny")],
            tool_token_limit_before_evict=4000),
        HumanInTheLoopMiddleware(gated, interrupt_mode="per_call"),
        ModelCallLimitMiddleware(run_limit=cfg.run_limit, exit_behavior="end"),
        ToolErrorMiddleware(_tool_error),
        ModelRetryMiddleware(max_retries=2, retry_on=(openai.APIConnectionError,), on_failure="error"),
        *([RanCodeCheck()] if cfg.check_ran_code else []),
        *([RequirementCheck(model)] if cfg.check_requirements else []),
        *extra_middleware,
    ]
    tools = [make_run(workspace, cfg.run_timeout), make_run_host(workspace, cfg.run_timeout)]
    return create_agent(model, tools, system_prompt=SYSTEM_PROMPT, middleware=middleware,
                        checkpointer=checkpointer)
