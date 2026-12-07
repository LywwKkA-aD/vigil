"""Which workspace files the engineer has trusted to act as instructions. A workspace may be a cloned repository,
and text from a repository is data until the engineer has read it and said otherwise; the record holds the SHA-256
of exactly the content that was trusted, so any change to the file makes it untrusted again.

The store is one private JSON file under the state directory: {absolute path: {sha256, workspace, trusted_at}}.
"""
import json
import os
import time
from pathlib import Path

from vigil.config import Config


def store_path(cfg: Config) -> Path:
    return Path(cfg.state_dir) / "trust.json"


def _key(path: Path | str) -> str:
    return os.path.abspath(path)


def _read(cfg: Config) -> dict:
    try:
        records = json.loads(store_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return records if isinstance(records, dict) else {}


def _write(cfg: Config, records: dict) -> None:
    state = Path(cfg.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    os.chmod(state, 0o700)
    target = store_path(cfg)
    temporary = target.with_name(f".trust-{os.getpid()}.json")
    try:
        with os.fdopen(os.open(temporary, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(records, f, indent=1, ensure_ascii=False)
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def is_trusted(cfg: Config, path: Path | str, digest: str) -> bool:
    """True when the engineer trusted this path with exactly this content (`digest`: SHA-256, hex)."""
    record = _read(cfg).get(_key(path))
    return isinstance(record, dict) and record.get("sha256") == digest


def trust(cfg: Config, path: Path | str, digest: str) -> None:
    trust_all(cfg, [(path, digest)])


def trust_all(cfg: Config, items) -> None:
    """Trust each (path, digest) in one write: all of them or, when the store cannot be written (OSError), none."""
    records = _read(cfg)
    for path, digest in items:
        records[_key(path)] = {"sha256": digest, "workspace": str(cfg.workspace),
                               "trusted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    _write(cfg, records)


def revoke_where(cfg: Config, wanted) -> list[str]:
    """Forget every record whose path `wanted(path)` accepts, also of a file that is not on disk now (a branch
    without it is checked out): it would be trusted again when it comes back. The paths forgotten."""
    records = _read(cfg)
    gone = [key for key in records if wanted(key)]
    if gone:
        _write(cfg, {key: record for key, record in records.items() if key not in gone})
    return gone


def revoke(cfg: Config, path: Path | str) -> bool:
    """Forget the trust of `path`. False: it was not trusted."""
    records = _read(cfg)
    if records.pop(_key(path), None) is None:
        return False
    _write(cfg, records)
    return True
