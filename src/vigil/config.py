"""Settings: defaults from the design, then a TOML file, then explicit overrides."""
import json
import os
import shlex
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlparse


EFFORTS = ("off", "high", "xhigh")
SEND_THINKING = ("all", "off")
THEMES = ("ember", "ember-light", "terminal")
INSTRUCTIONS = ("all", "user", "off")
PROMPTS = ("v2", "v1")
PERSONAS = ("off", "ui", "full")
HINTS = ("on", "off")
SKILLS = ("builtin", "all", "off")
SKILL_HINTS = ("off", "on")
WEB_CONFIRM = ("ask", "session")
SEARCH_SERVICES = ("searxng", "brave")
BRAVE_KEY_FILE = "~/.config/vigil/brave.key"
_TRUE, _FALSE = {"true", "yes", "on", "1"}, {"false", "no", "off", "0"}


def _default_state_dir() -> Path:
    return Path(os.environ.get("VIGIL_STATE_DIR") or Path.home() / ".local/state/vigil")


def _default_data_dir() -> Path:
    return Path(os.environ.get("VIGIL_DATA_DIR") or Path.home() / ".local/share/vigil")


@dataclass
class Config:
    workspace: Path = field(default_factory=Path.cwd)
    state_dir: Path = field(default_factory=_default_state_dir)
    data_dir: Path = field(default_factory=_default_data_dir)     # the document index lives here
    base_url: str = "http://127.0.0.1:8091/v1"
    model: str = "qwen4"
    engine: str = "strata"                 # "strata" or "llamacpp": how the thinking level is sent
    reasoning_effort: str = "high"         # off | high | xhigh
    send_thinking: str = "all"             # all: earlier replies are sent back with their thinking; off: without it
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 16000
    context_tokens: int = 131072
    run_limit: int = 150                   # model calls per user request (long tasks need dozens of steps)
    run_timeout: int = 120                 # seconds per command
    request_timeout: int = 1800            # seconds the model server may stay silent before the request is given up
    sandbox_memory_mb: int = 8192          # memory limit per sandboxed command (0: none); needs a systemd user session
    tool_dirs: str = "auto"                # extra programs shown read-only in the sandbox, last on its PATH: auto (the
                                           # Homebrew prefix when there is one), off, or absolute directories joined by ":"
    sandbox_processes: int = 512           # process limit per sandboxed command (0: none)
    ask_writes: bool = False
    # The engineer's rules (vigil.rules): "tool" or "tool: pattern" for run_host, run, write_file, edit_file, web_search.
    auto: bool = False                     # the auto mode (`vigil --auto`): a call that no rule names runs at once, except
    #                                        host commands on the built-in list, which are asked about
    allow: tuple = ()                      # calls that run at once
    ask: tuple = ()                        # calls that are shown first, also where nothing is asked by default
    deny: tuple = ()                       # calls that are refused; deny beats ask beats allow
    check_ran_code: bool = True
    check_requirements: bool = False
    answer_checks: bool = True             # mechanical checks of the final answer, no model call: a JSON-only (or one
                                           # code block only) answer is cut down to that object or block; named output
                                           # files that are missing and written files that do not parse go back once
    thinking_cut_mark: str = ""            # the sentence your model server ends a thinking with when it cuts it short
                                           # at its limit, when it is not one vigil knows (Strata's is known)
    domain_checks: bool = True             # before an answer is accepted, written OpenTofu files, sudoers drop-ins and
                                           # Ansible playbooks are checked by their own tool, in the sandbox
    thinking_cut_note: bool = True         # a step whose thinking the server cut short at its limit is told so in its
                                           # tool result: what was worked out is kept, write it down, one part a step
                                           # (one of the hints: nothing is appended with hints = "off")
    undo_keep_days: int = 30               # copies kept for /undo are removed when their session has not changed for
                                           # this many days (looked at when a session opens); 0: never
    theme: str = "ember"
    shift_enter: bool = True         # ask the terminal to report Shift+Enter apart from Enter (kitty keyboard protocol,
                                     # or modifyOtherKeys in tmux), so that it starts a new line; false: never ask
    compact_at: float = 0.75
    trim_results: bool = True        # near the context limit, cut old tool results to their start and end first (the whole
                                     # text is saved for the model to read); a summary is written only when that was not enough
    remote: str = "none"             # "none": the models run on this machine; otherwise a host alias from ~/.ssh/config
    ssh_options: str = ""            # extra options for ssh, rarely needed: the alias should carry everything
    remote_chat_port: int = 0        # the chat server's port on the remote machine; 0 = the same as in base_url
    remote_embed_port: int = 0       # the same for the embedding server (embed_url)
    models_command: str = ""         # the command that takes start | stop | status, e.g. ~/Llm/run/models.sh
    embed_url: str = "http://127.0.0.1:8092/v1"   # OpenAI-style /embeddings endpoint for the document index
    embed_model: str = "Qwen3-Embedding-0.6B"      # sent as the model name; vectors of another model are not mixed
    instructions: str = "all"        # instruction files: all (the engineer's own and trusted workspace files),
                                     # user (only ~/.config/vigil/instructions.md) or off (none; measurements use this)
    persona: str = "ui"              # vigil's character, the watch-fire: ui (it greets and takes its leave in the
                                     # terminal; the model sees nothing of it), full (the model speaks in its voice as
                                     # well: one more section of the system prompt), off
    prompt: str = "v2"               # the rules text of the system prompt: v2, or v1 (the earlier text, kept byte for
                                     # byte so that the two can be measured against each other)
    hints: str = "on"                # on: vigil appends short facts to tool results (syntax errors, known failures,
                                     # repeated calls, failing streaks, tested copies); off: results stay as they are
    skills: str = "all"              # skills offered to the model: all (built-in, the engineer's ~/.config/vigil/skills,
                                     # trusted workspace .vigil/skills), builtin (measurements use this) or off (none)
    skill_hints: str = "off"         # on: a request whose words match a skill's description strongly gets one line
                                     # naming at most two skills (names only); off until it has been measured
    web: bool = False                # this session may search the web (`vigil --web`)
    searxng_url: str = ""            # the engineer's SearXNG; empty: vigil's own (`vigil web install`)
    web_search_via: str = "auto"     # who is asked a query: auto (Brave when its key file is there, else SearXNG),
                                     # searxng, brave (the Brave Search API with your key), or both in the order to ask
                                     # them ("searxng,brave"): the next one when the one before found nothing or did
                                     # not answer
    brave_key_file: str = BRAVE_KEY_FILE                  # one line: the key of your Brave Search API subscription
    web_confirm: str = "ask"         # ask: every query is shown before it is sent; session: queries go out unasked,
                                     # except those that look private (they are always shown)
    web_search_timeout: int = 8      # seconds the search server may take
    web_searches_per_request: int = 4
    web_searches_per_session: int = 40
    web_fetch_timeout: int = 20      # seconds one page may take, redirects included
    web_pages_per_request: int = 5   # pages web_fetch downloads for one request; parts of a page already read are free
    web_internal_suffixes: str = ""  # more endings of internal host names, joined by ",", e.g. ".corp.example,.prod"

    def search_services(self) -> tuple[str, ...]:
        """The search services of web_search_via, in the order they are asked. "auto" is decided once, at the first
        question: Brave when its key file is there (nothing has to be installed then, and a key file that cannot be
        used is said so, not passed over), with the engineer's own SearXNG after it when searxng_url is set; else
        SearXNG."""
        named = tuple(name.strip().lower() for name in self.web_search_via.split(","))
        if named != ("auto",):
            return named
        chosen = getattr(self, "_auto_search", None)
        if chosen is None:
            path = self.brave_key_path()
            keyed = path.exists() or path.is_symlink()
            # a SearXNG of the engineer's own was set on purpose: a key file does not switch it off, it goes second
            chosen = self._auto_search = (("brave", "searxng") if self.searxng_url else ("brave",)) if keyed else ("searxng",)
        return chosen

    def brave_key_path(self) -> Path:
        """Where the Brave key is read from. The default is in the settings folder, which XDG_CONFIG_HOME may move."""
        if self.brave_key_file == BRAVE_KEY_FILE:
            return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil" / "brave.key"
        return Path(self.brave_key_file).expanduser()

    @classmethod
    def load(cls, path: Path | None = None, **overrides) -> "Config":
        values = {}
        if path is not None:
            try:
                values.update(tomllib.loads(Path(path).read_text(encoding="utf-8-sig")))   # an editor may add a BOM
            except OSError as problem:
                raise ValueError(f"settings file {path}: {problem.strerror or problem}") from None
            except ValueError as problem:          # not TOML, or not UTF-8
                raise ValueError(f"settings file {path}: {problem}") from None
        values.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
        cfg = cls(**{key: _typed(key, value) for key, value in values.items()})
        cfg.workspace = Path(cfg.workspace).expanduser().resolve()
        cfg.state_dir = Path(cfg.state_dir).expanduser()
        cfg.data_dir = Path(cfg.data_dir).expanduser()
        try:
            shlex.split(cfg.ssh_options)               # split the same way when ssh is started
        except ValueError as problem:
            raise ValueError(f"ssh_options: {problem}, in {cfg.ssh_options!r}") from None
        for key in ("base_url", "embed_url", "searxng_url"):
            url = getattr(cfg, key)
            problem = _url_problem(url) if url or key == "base_url" else None     # an empty embed_url: no server
            if problem:
                raise ValueError(f"{key}: {url!r} is not a valid URL: {problem}")
        from vigil.rules import parse
        for key in ("allow", "ask", "deny"):
            for rule in getattr(cfg, key):
                try:
                    parse(rule)
                except ValueError as problem:
                    raise ValueError(f"{key}: {problem}") from None
        if cfg.engine not in ("strata", "llamacpp"):
            raise ValueError(f"engine must be 'strata' or 'llamacpp', got {cfg.engine!r}")
        if not 0 < cfg.max_tokens < cfg.context_tokens:
            raise ValueError(f"max_tokens ({cfg.max_tokens}) must be smaller than context_tokens ({cfg.context_tokens})")
        for key in ("request_timeout", "run_timeout", "run_limit"):
            if getattr(cfg, key) <= 0:
                raise ValueError(f"{key} must be positive, got {getattr(cfg, key)!r}")
        for key in ("sandbox_memory_mb", "sandbox_processes"):
            if getattr(cfg, key) < 0:
                raise ValueError(f"{key} must be 0 (no limit) or more, got {getattr(cfg, key)!r}")
        for key in ("remote_chat_port", "remote_embed_port"):
            if not 0 <= getattr(cfg, key) <= 65535:
                raise ValueError(f"{key} must be between 0 (the port of the URL) and 65535, got {getattr(cfg, key)!r}")
        if cfg.undo_keep_days < 0:
            raise ValueError(f"undo_keep_days must be 0 (never remove) or more, got {cfg.undo_keep_days!r}")
        if not cfg.temperature >= 0:
            raise ValueError(f"temperature must be 0 or more, got {cfg.temperature!r}")
        if not 0 < cfg.top_p <= 1:
            raise ValueError(f"top_p must be more than 0 and at most 1, got {cfg.top_p!r}")
        if not 0.3 <= cfg.compact_at <= 0.95:
            raise ValueError(f"compact_at must be between 0.3 and 0.95, got {cfg.compact_at!r}")
        if cfg.theme not in THEMES:
            raise ValueError(f"theme must be one of {', '.join(THEMES)}, got {cfg.theme!r}")
        if cfg.send_thinking not in SEND_THINKING:
            raise ValueError(f"send_thinking must be one of {', '.join(SEND_THINKING)}, got {cfg.send_thinking!r}")
        if cfg.reasoning_effort not in EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORTS)}, got {cfg.reasoning_effort!r}")
        if cfg.tool_dirs not in ("auto", "off", "") and not all(part.startswith("/") for part in cfg.tool_dirs.split(":")):
            raise ValueError(f"tool_dirs must be auto, off or absolute directories joined by ':', got {cfg.tool_dirs!r}")
        for part in cfg.tool_dirs.split(":") if cfg.tool_dirs not in ("auto", "off", "") else ():
            if problem := tool_dir_problem(part, cfg.state_dir):
                raise ValueError(f"tool_dirs: {problem}")
        if cfg.instructions not in INSTRUCTIONS:
            raise ValueError(f"instructions must be one of {', '.join(INSTRUCTIONS)}, got {cfg.instructions!r}")
        if cfg.persona not in PERSONAS:
            raise ValueError(f"persona must be one of {', '.join(PERSONAS)}, got {cfg.persona!r}")
        if cfg.prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {', '.join(PROMPTS)}, got {cfg.prompt!r}")
        if cfg.hints not in HINTS:
            raise ValueError(f"hints must be one of {', '.join(HINTS)}, got {cfg.hints!r}")
        if cfg.skills not in SKILLS:
            raise ValueError(f"skills must be one of {', '.join(SKILLS)}, got {cfg.skills!r}")
        named = [name.strip().lower() for name in cfg.web_search_via.split(",")]
        if named != ["auto"] and (not named or len(set(named)) != len(named) or any(name not in SEARCH_SERVICES for name in named)):
            raise ValueError(f"web_search_via must be auto, or name {' or '.join(SEARCH_SERVICES)}, or both in the order to "
                             f"ask them (\"searxng,brave\"), got {cfg.web_search_via!r}")
        if cfg.web_confirm not in WEB_CONFIRM:
            raise ValueError(f"web_confirm must be one of {', '.join(WEB_CONFIRM)}, got {cfg.web_confirm!r}")
        if cfg.web_search_timeout < 1 or cfg.web_searches_per_request < 1 or cfg.web_searches_per_session < 1:
            raise ValueError("web_search_timeout, web_searches_per_request and web_searches_per_session must be 1 or more")
        if cfg.web_fetch_timeout < 1 or cfg.web_pages_per_request < 1:
            raise ValueError("web_fetch_timeout and web_pages_per_request must be 1 or more")
        if cfg.skill_hints not in SKILL_HINTS:
            raise ValueError(f"skill_hints must be one of {', '.join(SKILL_HINTS)}, got {cfg.skill_hints!r}")
        return cfg


# What the sandbox hides from commands (sandbox._HIDDEN), and the home folder: a tool directory that holds one of them
# would show it again, ~/.ssh and the other projects' .env files included.
_HIDDEN = ("/home", "/root", "/tmp", "/run")


def tool_dir_problem(folder: str, state_dir: Path | None = None) -> str | None:
    """Why `folder` cannot be a tool directory, or None. A folder named bin or sbin is shown by itself; any other is a
    prefix, shown whole, its bin and sbin put on the PATH."""
    real = Path(os.path.realpath(folder))
    hidden = [Path(os.path.realpath(Path.home())), *(Path(os.path.realpath(h)) for h in _HIDDEN)]
    shown = next((h for h in hidden if h.is_relative_to(real)), None)
    if shown is not None:
        return (f"{folder} holds {shown}, which the sandbox keeps hidden (your home folder, ~/.ssh, other users' files); "
                "name a folder that holds programs only, such as the Homebrew prefix")
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil"
    own = [Path(os.path.realpath(f)) for f in (config, _default_state_dir(), _default_data_dir(), *([state_dir] if state_dir else []))]
    inside = next((f for f in own if real.is_relative_to(f)), None)
    if inside is not None:
        return f"{folder} is inside vigil's own folder {inside}; name a folder that holds programs only"
    held = next((f for f in own if f.is_relative_to(real)), None)
    if held is None:
        return None
    instead = f"; name its bin folder instead: {folder.rstrip('/')}/bin" if real.name not in ("bin", "sbin") else ""
    return (f"{folder} holds vigil's own folder {held} (session histories, trust records), which no command may "
            f"read{instead}")


_KINDS = {bool: "true or false", int: "a whole number", float: "a number", str: "text in quotes",
          Path: "a path in quotes, not empty", tuple: 'a list of rules in quotes, like ["run_host: git status *"]'}


def _typed(key: str, value):
    """`value` as the type of setting `key`, or a ValueError naming the setting: a TOML file can hold any type."""
    kind = next(f.type for f in fields(Config) if f.name == key)
    kind = {"bool": bool, "int": int, "float": float, "str": str, "Path": Path, "tuple": tuple}.get(kind, kind)
    if kind is tuple:
        ok = isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)
        value = tuple(value) if ok else value
    elif kind is bool:
        ok = isinstance(value, bool)
    elif kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        value = float(value) if ok else value
    elif kind is Path:                  # an empty path would be the current folder, made private and filled with state
        ok = isinstance(value, os.PathLike) or isinstance(value, str) and value.strip() != ""
    else:
        ok = isinstance(value, str)
    if not ok:
        shown = repr(value)
        raise ValueError(f"{key} must be {_KINDS[kind]}, got {shown if len(shown) <= 60 else shown[:57] + '...'}")
    return value


def _url_problem(url: str) -> str | None:
    """What is wrong with a model server URL, or None. Caught here, a typo is not reported later as a server that is
    down, or as a traceback from the HTTP client."""
    try:
        parsed = urlparse(url)
        parsed.port                                   # raises on a port that is not a number or out of range
    except ValueError as problem:
        return str(problem)
    if parsed.scheme not in ("http", "https"):
        return "it must start with http:// or https://"
    if not parsed.hostname or any(c.isspace() for c in url):
        return "the host is missing or has a space in it"
    return None


def default_config_path() -> Path | None:
    """`$XDG_CONFIG_HOME/vigil/config.toml` (or under ~/.config) if it exists. A directory or a dangling link there is
    returned too, so that reading it fails with a message instead of the defaults being used in silence."""
    path = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil" / "config.toml"
    return path if path.exists() or path.is_symlink() else None


def parse_overrides(pairs: list[str]) -> dict:
    """Turn `key=value` strings (from the command line) into settings of the right type."""
    kinds = {f.name: f.type for f in fields(Config)}
    out: dict = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise ValueError(f"{pair}: expected key=value")
        if key not in kinds:
            raise ValueError(f"unknown setting(s): {key}")
        kind = kinds[key]
        try:
            if kind in (bool, "bool"):
                if raw.lower() not in _TRUE | _FALSE:
                    raise ValueError
                out[key] = raw.lower() in _TRUE
            elif kind in (int, "int"):
                out[key] = int(raw)
            elif kind in (float, "float"):
                out[key] = float(raw)
            elif kind in (tuple, "tuple"):                    # one rule as it is, or several as a JSON list
                listed = json.loads(raw) if raw.lstrip().startswith("[") else [raw] if raw.strip() else []
                if not isinstance(listed, list) or not all(isinstance(item, str) for item in listed):
                    raise ValueError
                out[key] = tuple(listed)
            elif kind in (Path, "Path"):
                if not raw.strip():
                    raise ValueError
                out[key] = Path(raw)
            else:
                out[key] = raw
        except ValueError:
            raise ValueError(f"{key}: {raw!r} is not a valid value") from None
    return out
