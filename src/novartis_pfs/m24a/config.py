"""M24A locked configuration contract and helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M24A_CONFIG_PATH = "configs/m24a_registry_ecg_recovery.json"
M24A_STARTING_CHECKPOINT = "39ebdbdb863335e562fb64989d6ddf15533dd391"
M24A_MILESTONE = "M24A"
M24A_SCHEMA = "m24a-registry-ecg-recovery-config-v1"
M24A_IMPLEMENTATION_VERSION = "m24a-registry-ecg-recovery-v1"
M24A_REPORT_DATE = "2026-12-28"
M24A_FEATURE_SPACE = "F_M24A_QRS_PR_CLINICAL_V1"
M24A_CONTROL_SPACE = "F_M24A_ECG_CONTROL_V1"


class M24AConfigError(ValueError):
    """Invalid M24A configuration or identity."""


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


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_fingerprint(sha: str, starting_checkpoint: str = M24A_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{sha}|{starting_checkpoint}")


def load_config(path: str | Path = M24A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M24AConfigError(f"M24A config missing: {p}")
    raw = p.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    if cfg.get("schema_version") != M24A_SCHEMA:
        raise M24AConfigError("M24A config schema mismatch")
    if cfg.get("starting_checkpoint") != M24A_STARTING_CHECKPOINT:
        raise M24AConfigError("M24A starting checkpoint mismatch")
    if cfg.get("milestone") != M24A_MILESTONE:
        raise M24AConfigError("M24A milestone mismatch")
    ids = [str(x["id"]) for x in cfg.get("candidate_panel", [])]
    expected = [
        "R00_K03", "R01_V4_N08", "R02_V0_N08", "R03_V4_N07",
        "K01_C_ECG_CONTROL", "K02_C_QRS_PR", "K03_C_QRS_PR_PERMUTED",
        "V01_C_ECG_CONTROL", "V02_C_QRS_PR", "V03_C_QRS_PR_PERMUTED",
        "T01_AB_ECG_CONTROL", "T02_AB_QRS_PR",
    ]
    if ids != expected:
        raise M24AConfigError("M24A locked candidate panel mismatch")
    return cfg, sha256_bytes(raw)
