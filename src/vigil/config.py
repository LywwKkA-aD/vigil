"""Settings: defaults from the design, then a TOML file, then explicit overrides."""
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


EFFORTS = ("off", "high", "xhigh")
THEMES = ("ember", "ember-light", "terminal")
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
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 16000
    context_tokens: int = 180224
    run_limit: int = 40                    # model calls per user request
    run_timeout: int = 120                 # seconds per command
    sandbox_memory_mb: int = 8192          # memory limit per sandboxed command (0: none); needs a systemd user session
    sandbox_processes: int = 512           # process limit per sandboxed command (0: none)
    ask_writes: bool = False
    check_ran_code: bool = True
    check_requirements: bool = False
    theme: str = "ember"
    embed_url: str = "http://127.0.0.1:8092/v1"   # OpenAI-style /embeddings endpoint for the document index
    embed_model: str = "Qwen3-Embedding-0.6B"      # sent as the model name; vectors of another model are not mixed

    @classmethod
    def load(cls, path: Path | None = None, **overrides) -> "Config":
        values = {}
        if path is not None:
            values.update(tomllib.loads(Path(path).read_text()))
        values.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
        cfg = cls(**values)
        cfg.workspace = Path(cfg.workspace).resolve()
        cfg.state_dir = Path(cfg.state_dir)
        cfg.data_dir = Path(cfg.data_dir)
        if cfg.engine not in ("strata", "llamacpp"):
            raise ValueError(f"engine must be 'strata' or 'llamacpp', got {cfg.engine!r}")
        if cfg.theme not in THEMES:
            raise ValueError(f"theme must be one of {', '.join(THEMES)}, got {cfg.theme!r}")
        if cfg.reasoning_effort not in EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORTS)}, got {cfg.reasoning_effort!r}")
        return cfg


def default_config_path() -> Path | None:
    """`$XDG_CONFIG_HOME/vigil/config.toml` (or under ~/.config) if it exists."""
    path = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "vigil" / "config.toml"
    return path if path.is_file() else None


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
            elif kind in (Path, "Path"):
                out[key] = Path(raw)
            else:
                out[key] = raw
        except ValueError:
            raise ValueError(f"{key}: {raw!r} is not a valid value") from None
    return out
