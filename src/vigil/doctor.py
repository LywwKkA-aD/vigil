"""`vigil doctor`: is this machine ready? Every check reports, also after an earlier one failed."""
import asyncio
import os
import shutil
import socket
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from vigil.config import Config
from vigil.remote import RemoteError, Tunnel
from vigil.events import UNREACHABLE
from vigil.sandbox import limits_available, run_sandboxed, sandbox_available


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


async def _sandbox_checks() -> list[Check]:
    names = ("sandbox has no network", "sandbox cannot write outside the workspace")
    limits = Check("sandbox limits", limits_available(), "memory and process limits per command are available" if limits_available()
                   else "no systemd user session: sandboxed commands run without memory and process limits", required=False)
    if not sandbox_available():
        return [*(Check(name, False, "not checked: bwrap is missing") for name in names), limits]
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    outside = Path.home() / f".vigil-doctor-{os.getpid()}"
    try:
        with tempfile.TemporaryDirectory(prefix="vigil-doctor-") as box:
            net = await run_sandboxed(Path(box), f"python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 2)\" "
                                                 "2>/dev/null; echo rc=$?", timeout=20)
            await run_sandboxed(Path(box), f"touch {outside} 2>/dev/null; echo data > inside.txt", timeout=20)
            wrote_inside = (Path(box) / "inside.txt").exists()
    finally:
        listener.close()
    leaked = outside.exists()
    if leaked:
        outside.unlink()
    if "rc=" not in net.output:                    # the shell inside never ran: bwrap itself failed
        why = f"the sandbox does not start here: {net.output.strip()[:200] or f'exit code {net.exit_code}'}"
        return [*(Check(name, False, why) for name in names), limits]
    no_net = "rc=0" not in net.output
    return [Check(names[0], no_net, "a connection to this machine's own loopback was refused" if no_net
                  else f"a command inside the sandbox reached the network: {net.output.strip()[:200]}"),
            Check(names[1], wrote_inside and not leaked, "the home directory is not writable from inside" if wrote_inside and not leaked
                  else "a command inside the sandbox wrote to the home directory" if leaked else "the sandbox could not write to its workspace"),
            limits]


def _state_check(cfg: Config) -> Check:
    state = Path(cfg.state_dir)
    try:
        state.mkdir(parents=True, exist_ok=True)
        os.chmod(state, 0o700)
        with tempfile.NamedTemporaryFile(dir=state):
            pass
    except OSError as problem:
        return Check("state directory", False, f"{state}: {problem}")
    return Check("state directory", True, f"{state} (private)")


def _workspace_check(cfg: Config) -> Check:
    ws = Path(cfg.workspace)
    if not ws.is_dir():
        return Check("workspace", False, f"{ws} is not a directory")
    if not os.access(ws, os.W_OK | os.X_OK):
        return Check("workspace", False, f"{ws} is not writable")
    return Check("workspace", True, str(ws))


async def _endpoint_check(cfg: Config) -> Check:
    try:
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            reply = await client.get(cfg.base_url.rstrip("/") + "/models")
    except httpx.TransportError:
        return Check("model endpoint", False, UNREACHABLE.format(url=cfg.base_url))
    if reply.status_code != 200:
        return Check("model endpoint", False, f"{cfg.base_url} answered HTTP {reply.status_code}")
    try:
        names = [str(m.get("id")) for m in reply.json().get("data", [])]
    except (ValueError, AttributeError):
        names = []
    return Check("model endpoint", True, f"{cfg.base_url} serves: {', '.join(names) or 'no model list'}")


def _embedding_check(cfg: Config) -> Check:
    from vigil.index.embed import EmbedError, Embedder
    try:
        with Embedder(cfg.embed_url, cfg.embed_model, timeout=15) as embedder:
            vector = embedder.embed_query("doctor")
    except EmbedError as problem:
        return Check("embedding endpoint", False, f"{problem}; lookup uses keyword search only", required=False)
    return Check("embedding endpoint", True, f"{cfg.embed_url} answers ({len(vector)} numbers per vector)", required=False)


def _index_check(cfg: Config) -> Check:
    from vigil.index.lookup import index_path
    from vigil.index.store import Index, IndexProblem
    try:
        index = Index.open_existing(index_path(cfg))
    except IndexProblem as problem:
        return Check("document index", False, str(problem), required=False)
    if index is None:
        return Check("document index", False, "no documents indexed yet: `vigil docs add <path>`", required=False)
    try:
        sources = index.sources()
        documents, chunks, pending = (sum(getattr(s, f) for s in sources) for f in ("documents", "chunks", "pending"))
        model = index.model
    except Exception as problem:  # noqa: BLE001 - a damaged file is reported, not raised
        return Check("document index", False, f"{index.path} cannot be read: {problem}", required=False)
    finally:
        index.close()
    detail = f"{len(sources)} document sets, {documents:,} documents, {chunks:,} chunks"
    if not chunks:
        return Check("document index", False, f"{detail}: `vigil docs add <path>`", required=False)
    if pending:
        return Check("document index", False, f"{detail}; {pending:,} chunks without vectors: `vigil docs reindex`", required=False)
    if model != cfg.embed_model:
        return Check("document index", False, f"{detail}; vectors from {model}, embed_model is {cfg.embed_model}: "
                     "`vigil docs reindex`", required=False)
    return Check("document index", True, detail, required=False)


def _instructions_check(cfg: Config) -> Check:
    from vigil.instructions import WORKSPACE_FILES, find, user_file
    files = find(cfg).files
    if not files:
        return Check("instruction files", True, f"none ({user_file()}, {', '.join(WORKSPACE_FILES)})", required=False)
    detail = "; ".join(f"{f.shown} ({f.kb}, {f.state(cfg.instructions)})" for f in files)
    return Check("instruction files", all(f.fine() for f in files), detail, required=False)


def _skills_check(cfg: Config) -> Check:
    from vigil.skills import find
    found = find(cfg)
    if not found.files:
        return Check("skills", True, "none", required=False)
    detail = "; ".join(f"{f.name or f.shown} ({f.source}, {f.kb}, {found.state(f)})" for f in found.files)
    return Check("skills", all(f.fine() for f in found.files), detail, required=False)


async def _tools_check(cfg: Config) -> Check:
    from vigil import toolbox
    name = "sandbox tools"
    if not sandbox_available():
        return Check(name, False, "not checked: bwrap is missing", required=False)
    try:
        there, missing = await toolbox.survey(cfg, toolbox.TOOLS)
    except (OSError, RuntimeError) as problem:
        return Check(name, False, f"not checked: {problem}", required=False)
    if not missing:
        return Check(name, True, f"all {len(there)} there", required=False)
    return Check(name, False, f"{len(there)} of {len(there) + len(missing)} there; missing: {', '.join(t.name for t in missing)}; "
                 f"to install: vigil tools install (runs: {toolbox.install_line(missing)})", required=False)


async def _web_check(cfg: Config, client=None, managed=None, brave_client=None) -> Check:
    """Whether each search service of web_search_via answers a neutral query. Web search is an extra: never a failure
    of the whole check."""
    checks = [await (_brave_check(cfg, brave_client) if service == "brave" else _searxng_check(cfg, client, managed))
              for service in cfg.search_services()]
    return Check("web search", all(check.ok for check in checks), "; ".join(check.detail for check in checks), required=False)


async def _brave_check(cfg: Config, client=None) -> Check:
    """Whether the key file is in order and Brave Search answers one test query with it (the query counts against
    the plan of the key)."""
    from vigil.web.search import SearchProblem, brave, brave_key
    try:
        results = await brave(brave_key(cfg), "wikipedia", timeout=cfg.web_search_timeout, client=client)
    except ValueError as problem:
        return Check("web search", False, f"Brave Search: {problem}", required=False)
    except SearchProblem as problem:
        return Check("web search", False, problem.why, required=False)
    count = f"{len(results)} result{'s' if len(results) != 1 else ''}"
    return Check("web search", bool(results), f"Brave Search answers ({count} for a test query)", required=False)


async def _searxng_check(cfg: Config, client=None, managed=None) -> Check:
    """Whether the search server answers a neutral query: the engineer's own (searxng_url), else vigil's, which is
    started for the question and left as it was."""
    from vigil.web.managed import Managed, ManagedProblem
    from vigil.web.search import SearchProblem, searx
    name, url, me, own = "web search", cfg.searxng_url, f"doctor-{os.getpid()}", ""
    if not url:
        managed = managed or Managed(Path(cfg.data_dir) / "searxng")
        if not managed.installed() and managed.command is None:
            return Check(name, True, f"not set up: write the key of a Brave Search API subscription into {cfg.brave_key_path()} "
                                     "(nothing to install then), or `vigil web install` installs vigil's own SearXNG (about "
                                     "130 MB, no root), or set searxng_url to yours (the guide, Web access)", required=False)
        try:
            url, own = await managed.start(user=me), "vigil's own SearXNG at "
        except ManagedProblem as problem:
            return Check(name, False, str(problem), required=False)
    try:
        results, down = await searx(url, "wikipedia", timeout=cfg.web_search_timeout, client=client)
    except SearchProblem as problem:
        why = str(problem).removeprefix("web_search unavailable: ").partition("; continue without")[0]
        return Check(name, False, f"{own}{url}: {why}", required=False)
    finally:
        if own:
            managed.leave(me)
    silent = f"; engines down: {', '.join(down)}" if down else ""
    count = f"{len(results)} result{'s' if len(results) != 1 else ''}"
    return Check(name, bool(results), f"{own}{url} answers ({count} for a test query{silent})", required=False)


def _tracing_check() -> Check:
    on = [k for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2")
          if os.environ.get(k, "").lower() in ("true", "1", "yes")]
    return Check("tracing off", not on, "nothing is sent to LangSmith" if not on else f"{', '.join(on)} is switched on in the environment")


async def run_checks(cfg: Config) -> list[Check]:
    tunnel = Tunnel(cfg)
    remote = []
    if tunnel.wanted:
        try:
            await tunnel.start()
            remote = [Check("remote machine", True, f"connected to {cfg.remote}; the model ports are forwarded")]
        except RemoteError as problem:
            remote = [Check("remote machine", False, str(problem))]
    try:
        return await _checks(cfg, remote)
    finally:
        await tunnel.stop()


PYTHON = (3, 13)        # the same floor as requires-python in pyproject.toml


async def _checks(cfg: Config, remote: list[Check]) -> list[Check]:
    version = ".".join(map(str, sys.version_info[:3]))
    bwrap = shutil.which("bwrap")
    rg = shutil.which("rg")
    return [
        Check("python", sys.version_info >= PYTHON, version if sys.version_info >= PYTHON else f"{version}; vigil needs {PYTHON[0]}.{PYTHON[1]} or newer"),
        Check("bwrap", bwrap is not None, bwrap or "not installed: install the bubblewrap package"),
        *await _sandbox_checks(),
        Check("rg", rg is not None, rg or "not installed: file search uses a slower built-in; install the ripgrep package", required=False),
        await _tools_check(cfg),
        _state_check(cfg),
        _workspace_check(cfg),
        *remote,
        await _endpoint_check(cfg),
        _tracing_check(),
        await _web_check(cfg),
        await asyncio.to_thread(_embedding_check, cfg),
        await asyncio.to_thread(_index_check, cfg),
        _instructions_check(cfg),
        _skills_check(cfg),
    ]


def main(cfg: Config) -> int:
    from vigil.ui.sanitize import sanitize
    checks = asyncio.run(run_checks(cfg))
    for check in checks:
        mark = "ok  " if check.ok else "FAIL" if check.required else "warn"
        print(sanitize(f"{mark}  {check.name}: {check.detail}"))      # details hold file names from the workspace
    return 1 if any(not c.ok and c.required for c in checks) else 0
