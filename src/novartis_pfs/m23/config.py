"""Locked M23 configuration contract, identifiers and shared helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M23_CONFIG_PATH = "configs/m23_score_normalization_integration.json"
M23_CONFIG_SCHEMA = "m23-score-normalization-integration-config-v1"
M23_CONFIG_VERSION = "1"
M23_MILESTONE = "M23"
M23_STARTING_CHECKPOINT = "0fd0dab0ac24758335c3985ec518d99b6fab1c76"
M23_IMPLEMENTATION_VERSION = "m23-score-normalization-integration-v1"
M23_CHECKPOINT_SCHEMA = "m23-fold-checkpoint-v1"
M23_REPORT_SCHEMA = "m23-report-v1"
M23_IMPLEMENTATION_ROOT = "src/novartis_pfs/m23"
M23_SCRIPT_PATH = "scripts/run_m23_campaign.py"
M23_PRIVATE_ARTIFACTS_ROOT = "artifacts/m23"
REPORT_DATE = "2026-12-28"

COMPONENT_IDS = ("A0", "B0", "B2", "C0", "C7", "C8")
ARCHITECTURE_IDS = ("V0", "V1", "V2", "V3", "V4", "V5")
NORMALIZATION_SHORT_IDS = tuple(f"N{i:02d}" for i in range(10))
M23A_CONFIG_IDS = tuple(f"V0_N{i:02d}" for i in range(10))
M23B_CONFIG_IDS = (
    "V0_N00", "V0_N07", "V0_N08",
    "V1_N00", "V1_N07", "V1_N08",
    "V2_N00", "V2_N07", "V2_N08",
    "V3_N00", "V3_N07", "V3_N08",
    "V4_N00", "V4_N07", "V4_N08",
    "V5_N00", "V5_N07", "V5_N08",
)
ALL_CONFIG_IDS = (
    "V0_N00", "V0_N01", "V0_N02", "V0_N03", "V0_N04",
    "V0_N05", "V0_N06", "V0_N07", "V0_N08", "V0_N09",
    "V1_N00", "V1_N07", "V1_N08",
    "V2_N00", "V2_N07", "V2_N08",
    "V3_N00", "V3_N07", "V3_N08",
    "V4_N00", "V4_N07", "V4_N08",
    "V5_N00", "V5_N07", "V5_N08",
)

ARCHITECTURE_COMPONENTS: dict[str, tuple[str, str, str]] = {
    "V0": ("A0", "B0", "C0"),
    "V1": ("A0", "B2", "C0"),
    "V2": ("A0", "B0", "C7"),
    "V3": ("A0", "B0", "C8"),
    "V4": ("A0", "B2", "C7"),
    "V5": ("A0", "B2", "C8"),
}

# Historical stress groups (exact accepted lists from M22 config).
FROZEN_ROBUSTNESS_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
M12C_FEATURE_BLOCK_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
FROZEN_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M21_REPRESENTATION_STRESSES = (
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
)
TOXICITY_SPECIFIC_SCENARIOS = (
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
)
ALL_SCENARIOS = (
    FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
    + FROZEN_SCHEDULE_SCENARIOS + M21_REPRESENTATION_STRESSES
    + TOXICITY_SPECIFIC_SCENARIOS
)
SCENARIO_ORDER_ALL = ("clean",) + ALL_SCENARIOS
COMPLETE_TOXICITY_ABSENCE_SCENARIO = "M12C_S_TOXICITY_ABSENT"
COMPLETE_DETAIL_ABSENCE_SCENARIO = "M12C_S_TOX_DETAIL_UNAVAILABLE"
T_SCENARIOS = TOXICITY_SPECIFIC_SCENARIOS
INVARIANT_T_SCENARIOS = TOXICITY_SPECIFIC_SCENARIOS

MARGIN_BINS = (
    (0.0, 0.025, "[0,0.025)"),
    (0.025, 0.05, "[0.025,0.05)"),
    (0.05, 0.10, "[0.05,0.10)"),
    (0.10, 0.20, "[0.10,0.20)"),
    (0.20, 1.0, "[0.20,1.00]"),
)
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
PRINCIPAL_STATUSES = (
    "M23_ENSEMBLE_RESEARCH_ROUTE_PASSED",
    "M23_NORMALIZATION_AND_INTEGRATION_PROMISING",
    "M23_NORMALIZATION_MECHANISM_PROMISING",
    "M23_COMPONENT_INTEGRATION_PROMISING",
    "M23_TECHNICAL_NORMALIZATION_REPAIR_ONLY",
    "M23_NEGATIVE_SCREENING_RESULT",
    "M23_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE",
)
EXECUTION_STATUSES = ("COMPLETE", "PARTIAL_RESUMABLE_BUDGET_STOP", "BLOCKED_OR_FAILED")

EXPECTED_M22_CONFIG_SHA = "79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4"
EXPECTED_M22_FINGERPRINT = "8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8"


class M23ConfigError(ValueError):
    """Invalid locked M23 configuration."""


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


def config_fingerprint(config_sha: str, starting_checkpoint: str = M23_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def load_m23_config(path: str | Path = M23_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M23ConfigError(f"M23 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M23ConfigError(f"Invalid M23 config JSON: {exc}") from exc
    if config.get("schema_version") != M23_CONFIG_SCHEMA:
        raise M23ConfigError("M23 config schema mismatch")
    if config.get("config_version") != M23_CONFIG_VERSION:
        raise M23ConfigError("M23 config version mismatch")
    if config.get("starting_checkpoint") != M23_STARTING_CHECKPOINT:
        raise M23ConfigError("M23 starting checkpoint mismatch")
    panel = config.get("candidate_panel", {})
    ids = tuple(panel.get("canonical_configuration_ids", ()))
    if ids != ALL_CONFIG_IDS:
        raise M23ConfigError("M23 canonical configuration panel mismatch")
    if int(panel.get("unique_configuration_count", -1)) != 25:
        raise M23ConfigError("M23 unique configuration count must be 25")
    if set(tuple(panel.get("m23a_panel", ()))) != set(M23A_CONFIG_IDS):
        raise M23ConfigError("M23A panel mismatch")
    if set(tuple(panel.get("m23b_panel", ()))) != set(M23B_CONFIG_IDS):
        raise M23ConfigError("M23B panel mismatch")
    if len(M23A_CONFIG_IDS) + len(M23B_CONFIG_IDS) - 3 != 25:
        raise M23ConfigError("M23 shared-configuration accounting mismatch")
    if tuple(config.get("scenario_protocol", {}).get("all_36", ())) != ALL_SCENARIOS:
        raise M23ConfigError("M23 scenario list mismatch")
    if set(config.get("component_definitions", {})) < set(COMPONENT_IDS):
        raise M23ConfigError("M23 component definitions incomplete")
    if set(config.get("architectures", {})) != {f"{vid}_{label}" for vid, label in (
        ("V0", "REFERENCE"), ("V1", "BURDEN"), ("V2", "PROJECTED"),
        ("V3", "CLINICAL"), ("V4", "BURDEN_PROJECTED"), ("V5", "BURDEN_CLINICAL"),
    )}:
        raise M23ConfigError("M23 architecture definitions mismatch")
    if config.get("protected_historical_evidence", {}).get("m22_config_sha256") != EXPECTED_M22_CONFIG_SHA:
        raise M23ConfigError("M23 protected M22 config hash mismatch")
    return config, sha256_bytes(raw)


def parse_configuration_id(config_id: str) -> tuple[str, str, tuple[str, str, str]]:
    if config_id not in ARCHITECTURE_COMPONENTS:
        pass
    if "_" not in config_id:
        raise M23ConfigError(f"Invalid configuration id: {config_id}")
    vid, nid = config_id.split("_", 1)
    if vid not in ARCHITECTURE_COMPONENTS or nid not in NORMALIZATION_SHORT_IDS:
        raise M23ConfigError(f"Invalid configuration id: {config_id}")
    return vid, nid, ARCHITECTURE_COMPONENTS[vid]


def configuration_component_map() -> dict[str, tuple[str, str, str]]:
    return {cid: parse_configuration_id(cid)[2] for cid in ALL_CONFIG_IDS}


def normalization_id_for_config(config_id: str) -> str:
    return parse_configuration_id(config_id)[1]
