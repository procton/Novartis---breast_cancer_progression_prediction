"""M23.1a locked configuration contract and helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M23_1A_CONFIG_PATH = "configs/m23_1a_statistical_temporal_corrections.json"
M23_1A_STARTING_CHECKPOINT = "39ebdbdb863335e562fb64989d6ddf15533dd391"
M23_1A_MILESTONE = "M23.1a"
REPORT_DATE = "2026-12-28"


class M23_1AConfigError(ValueError):
    """Invalid M23.1a configuration or integrity mismatch."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def config_fingerprint(config_sha: str, starting_checkpoint: str = M23_1A_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def load_config(path: str | Path = M23_1A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M23_1AConfigError(f"M23.1a config missing: {p}")
    raw = p.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    if cfg.get("schema_version") != "m23-1a-statistical-temporal-corrections-config-v1":
        raise M23_1AConfigError("M23.1a config schema mismatch")
    if cfg.get("starting_checkpoint") != M23_1A_STARTING_CHECKPOINT:
        raise M23_1AConfigError("M23.1a starting checkpoint mismatch")
    if cfg.get("milestone") != M23_1A_MILESTONE:
        raise M23_1AConfigError("M23.1a milestone mismatch")
    return cfg, sha256_bytes(raw)


def verify_protected_hashes(repo_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for rel, expected in config.get("protected_historical_hashes", {}).items():
        p = repo_root / rel
        actual = sha256_file(p) if p.is_file() else None
        out[rel] = {"expected": expected, "actual": actual, "match": bool(actual == expected)}
    return out
