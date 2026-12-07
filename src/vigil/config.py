"""Settings: defaults from the design, then a TOML file, then explicit overrides."""
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


def _default_state_dir() -> Path:
    return Path(os.environ.get("VIGIL_STATE_DIR") or Path.home() / ".local/state/vigil")


@dataclass
class Config:
    workspace: Path = field(default_factory=Path.cwd)
    state_dir: Path = field(default_factory=_default_state_dir)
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
    run_timeout: int = 120                 # seconds per sandboxed command
    ask_writes: bool = False
    check_ran_code: bool = True
    check_requirements: bool = False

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
        if cfg.engine not in ("strata", "llamacpp"):
            raise ValueError(f"engine must be 'strata' or 'llamacpp', got {cfg.engine!r}")
        return cfg
