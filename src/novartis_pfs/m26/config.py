"""Locked configuration contract and shared utilities for M26."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M26_MILESTONE = "M26"
M26_CANDIDATE_ID = "M26_TIME_DEPENDENT_INTEGRATED_PAIRWISE_SURVIVAL_RANKING"
M26_CONFIG_PATH = "configs/m26_time_dependent_pairwise_survival.json"
M26_CONFIG_SCHEMA = "m26-time-dependent-pairwise-survival-config-v1"
M26_CONFIG_VERSION = "1"
M26_DATE = "2026-12-28"
M26_STARTING_CHECKPOINT = "ec5b2596071b699ce3a86db07d6f7ed0c6e04f90"
M26_CONFIG_FILE_SHA256 = "245b94a2a69a4fa5017cf3d090fd8c6663e35ebda4dbfe437ade9286e946f991"
M26_CONFIG_CANONICAL_SHA256 = "a40344bae5527e689e82dbff2f5588c00ea604554545c27de0670fe8f4b0f454"
M26_IMPLEMENTATION_VERSION = "m26-time-dependent-pairwise-survival-v1"
M26_PRIVATE_ARTIFACTS_ROOT = "artifacts/m26"
M26_REPORT_SCHEMA_PREFIX = "m26-"

M3_CONFIG_PATH = "configs/m3_validation.json"
M3_CONFIG_SHA256 = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
M3_FOLD_MANIFEST_PATH = "reports/m3_fold_manifest.json"
M3_FOLD_MANIFEST_SHA256 = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
M3_ROBUSTNESS_PROTOCOL_PATH = "reports/m3_robustness_protocol.json"
M3_ROBUSTNESS_PROTOCOL_SHA256 = "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d"

DEV_N = 974
DEV_EVENTS = 515
DEV_CENSORED = 459
DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
EXPECTED_K03_CLEAN_PRIMARY = 0.6499275292421289
EXPECTED_K05_P3_CLEAN_PRIMARY = 0.6521840059161509
EXPECTED_K05_P0_CONTEXT = 0.6524739556571552
EXPECTED_K05_P2_CONTEXT = 0.6522391907339365
EXPECTED_N08_CONTEXT = 0.6522793713904805
EXPECTED_K03_WORST_FROZEN = 0.642222758886
EXPECTED_K03_MEAN_FROZEN = 0.647185483631
EXPECTED_K03_WORST_SCHEDULE = 0.645894920163
EXPECTED_K03_MEAN_SCHEDULE = 0.648129485001

TIME_BOUNDARY_DAYS = (0.0, 266.0, 631.0)
INTERVAL_WIDTHS = (266.0, 365.0, None)
LAMBDA_BETA = 0.10
LAMBDA_GAMMA = 0.50
MIN_EVENTS_PER_INTERVAL = 20
PAIRWISE_BOUNDARY_DAYS = (0.0, 266.0, 631.0)
FINITE_HORIZON_DAYS = 631.0
RMST_HORIZON_DAYS = 631.0
AXIS_NAMES = ("ecog_worst", "metastatic_site_count")
AXIS_FEATURE_COLUMN = {
    "ecog_worst": "ecog_worst",
    "metastatic_site_count": "metastatic_site_count",
}
COMPACT_BLOCKS = ("clinical_baseline", "ecog")
COMPACT_RAW_COLUMNS = (
    "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
    "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
    "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
    "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
    "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
    "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
    "ecog_improved", "ecog_worsened",
)
METASTATIC_SLOT_COLUMNS = tuple(f"metastatic_location_slot_{i}" for i in range(1, 7))

PANEL_IDS = (
    "REF_K03",
    "REF_K05_P3",
    "M26_PH_RISK",
    "M26_PH_PAIR",
    "M26_TV_RMST",
    "M26_TV_PAIR",
    "M26_TV_PAIR_FINITE",
    "M26_ENS_PH_PAIR",
    "M26_ENS_TV_RMST",
    "M26_ENS_TV_PAIR",
    "M26_ENS_TV_PAIR_FINITE",
)
EXPERIMENTAL_IDS = PANEL_IDS[2:]
ENSEMBLE_NEW_COMPONENTS = {
    "M26_ENS_PH_PAIR": "M26_PH_PAIR",
    "M26_ENS_TV_RMST": "M26_TV_RMST",
    "M26_ENS_TV_PAIR": "M26_TV_PAIR",
    "M26_ENS_TV_PAIR_FINITE": "M26_TV_PAIR_FINITE",
}
ENSEMBLE_BASE_WEIGHT = 0.80
ENSEMBLE_NEW_WEIGHT = 0.20
PRIMARY_REFERENCE = "REF_K05_P3"
SECONDARY_REFERENCE = "REF_K03"
PRIMARY_CANDIDATE = "M26_ENS_TV_PAIR"

FROZEN_ROBUSTNESS_13 = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
FROZEN_SCHEDULE_7 = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M12C_FEATURE_BLOCK_6 = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT", "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
TEMPORAL_STRESSES_4 = (
    "M25R2_T_LINKED_FIELDS_UNAVAILABLE", "M25R2_T_END_DATES_UNAVAILABLE",
    "M25R2_T_PRIORMED_UNAVAILABLE", "M25R2_T_CLASS_SETTING_COMPLETION_UNAVAILABLE",
)
ALL_SCENARIOS_30 = FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7 + M12C_FEATURE_BLOCK_6 + TEMPORAL_STRESSES_4
STRUCTURAL_NO_OPS = (
    "S01", "S04", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT"
)
DUPLICATES = {"SCHED_COMPLETE_QOL_DROPOUT": "S05b_qol_absent"}
UNIQUE_EFFECTIVE_FROZEN_11 = tuple(s for s in FROZEN_ROBUSTNESS_13 if s not in STRUCTURAL_NO_OPS)
UNIQUE_EFFECTIVE_SCHEDULE_6 = tuple(s for s in FROZEN_SCHEDULE_7 if s not in DUPLICATES)
UNIQUE_EFFECTIVE_M12C_4 = tuple(s for s in M12C_FEATURE_BLOCK_6 if s not in STRUCTURAL_NO_OPS)
UNIQUE_EFFECTIVE_TEMPORAL_4 = tuple(TEMPORAL_STRESSES_4)
UNIQUE_EFFECTIVE_ALL_25 = (
    UNIQUE_EFFECTIVE_FROZEN_11 + UNIQUE_EFFECTIVE_SCHEDULE_6
    + UNIQUE_EFFECTIVE_M12C_4 + UNIQUE_EFFECTIVE_TEMPORAL_4
)

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
NEGATIVE_CONTROL_SYNTHETIC_SEED = 26001
TRIPLE_DIAGNOSTIC_SEED = 26002
TRIPLE_DIAGNOSTIC_SAMPLE_SIZE = 5000
SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS = 3600
PROCESS_TREE_RSS_TARGET_GIB = 2.0
CAMPAIGN_RSS_MAX_GIB = 3.0
TOTAL_TRAINING_THREADS_MAX = 4
CPU_BLAS_THREADS = 1

K05_CONFIG_PATH = "configs/k05_experimental_calibration.json"
K05_CONFIG_SHA256 = "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
K03_CONFIG_PATH = "configs/k03_calibration.json"
K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
M25R2_CONFIG_PATH = "configs/m25r_2_temporal_integrity.json"
M25R2_CONFIG_SHA256 = "1ea63ed1f6e1bec6bbec8451c33d75f496709995e5d4f265b1b258de004ddf69"
M3_CONFIG_PATH = "configs/m3_validation.json"
M3_FOLD_MANIFEST_PATH = "reports/m3_fold_manifest.json"
M3_ROBUSTNESS_PROTOCOL_PATH = "reports/m3_robustness_protocol.json"


class M26ConfigError(ValueError):
    """Invalid locked M26 configuration."""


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


def experiment_fingerprint(config_sha: str, starting_checkpoint: str = M26_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def config_fingerprint(config_sha: str, starting_checkpoint: str = M26_STARTING_CHECKPOINT) -> str:
    return experiment_fingerprint(config_sha, starting_checkpoint)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(p)


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def load_m26_config(path: str | Path = M26_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M26ConfigError(f"M26 config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M26ConfigError(f"Invalid M26 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M26ConfigError("M26 config must be a JSON object")
    if cfg.get("schema_version") != M26_CONFIG_SCHEMA:
        raise M26ConfigError("M26 config schema mismatch")
    if str(cfg.get("config_version")) != M26_CONFIG_VERSION:
        raise M26ConfigError("M26 config version mismatch")
    if cfg.get("milestone") != M26_MILESTONE:
        raise M26ConfigError("M26 milestone mismatch")
    if cfg.get("candidate_id") != M26_CANDIDATE_ID:
        raise M26ConfigError("M26 candidate ID mismatch")
    if cfg.get("starting_checkpoint") != M26_STARTING_CHECKPOINT:
        raise M26ConfigError("M26 starting checkpoint mismatch")
    if file_sha != M26_CONFIG_FILE_SHA256:
        raise M26ConfigError("M26 config file SHA-256 mismatch against locked value")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M26_CONFIG_CANONICAL_SHA256:
        raise M26ConfigError("M26 canonical config SHA-256 mismatch against locked value")
    auth = cfg.get("authorization", {})
    for key in (
        "owner_authorized_m26", "development_only", "all_15_outer_folds_required",
        "cpu_only", "no_gpu_cuda_torch_tensorflow", "no_new_dependencies",
        "no_confirmation_access", "no_confirmation_rescoring", "no_hidden_test_access",
        "no_full_data_1146_refit", "no_external_data", "no_kaggle_execution",
        "no_notebook_generation", "no_submission_generation_or_submission",
        "no_hyperparameter_seed_horizon_blend_weight_search",
        "no_feature_selection_using_performance", "no_leaderboard_tuning",
        "no_masked_clinical_code_identity_inference", "no_post_day99_predictors",
        "no_automatic_candidate_promotion", "no_m27_advancement",
        "commit_and_push_authorized",
    ):
        if auth.get(key) is not True:
            raise M26ConfigError(f"M26 authorization guard must be true: {key}")
    if tuple(row["id"] for row in cfg["panel"]) != PANEL_IDS:
        raise M26ConfigError("M26 panel must contain exactly the locked 11 rows in order")
    if len(cfg["panel"]) != 11:
        raise M26ConfigError("M26 panel must have exactly 11 rows")
    ens = cfg["ensemble"]
    if float(ens["weights"]["base"]) != ENSEMBLE_BASE_WEIGHT or float(ens["weights"]["new_normalized"]) != ENSEMBLE_NEW_WEIGHT:
        raise M26ConfigError("M26 locked ensemble weights mismatch")
    if float(cfg["hazard_model"]["objective"]["lambda_beta"]) != LAMBDA_BETA:
        raise M26ConfigError("M26 lambda_beta mismatch")
    if float(cfg["hazard_model"]["objective"]["lambda_gamma"]) != LAMBDA_GAMMA:
        raise M26ConfigError("M26 lambda_gamma mismatch")
    tp = cfg["time_partition"]
    if tuple(float(x) for x in tp["residual_day_boundaries"]) != (266.0, 631.0):
        raise M26ConfigError("M26 time boundaries mismatch")
    if tuple(cfg["scenario_protocol"]["all_declared_30"]) != ALL_SCENARIOS_30:
        raise M26ConfigError("M26 scenario list mismatch")
    if tuple(cfg["scenario_protocol"]["unique_effective_frozen_11"]) != UNIQUE_EFFECTIVE_FROZEN_11:
        raise M26ConfigError("M26 unique-effective frozen set mismatch")
    if tuple(cfg["scenario_protocol"]["unique_effective_schedule_6"]) != UNIQUE_EFFECTIVE_SCHEDULE_6:
        raise M26ConfigError("M26 unique-effective schedule set mismatch")
    if tuple(cfg["scenario_protocol"]["unique_effective_m12c_4"]) != UNIQUE_EFFECTIVE_M12C_4:
        raise M26ConfigError("M26 unique-effective M12C set mismatch")
    if tuple(cfg["scenario_protocol"]["unique_effective_temporal_4"]) != UNIQUE_EFFECTIVE_TEMPORAL_4:
        raise M26ConfigError("M26 unique-effective temporal set mismatch")
    if tuple(cfg["scenario_protocol"]["unique_effective_all_25"]) != UNIQUE_EFFECTIVE_ALL_25:
        raise M26ConfigError("M26 unique-effective all set mismatch")
    if tuple(cfg["feature_representation"]["raw_feature_columns"]) != COMPACT_RAW_COLUMNS:
        raise M26ConfigError("M26 compact raw feature columns mismatch")
    if int(cfg["feature_representation"]["raw_feature_count"]) != 30:
        raise M26ConfigError("M26 compact raw feature count mismatch")
    return cfg, file_sha


def component_source_files() -> list[str]:
    root = Path(__file__).resolve().parent
    return sorted(p.name for p in root.glob("*.py"))


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = {}
    for p in sorted(root.glob("*.py")):
        files[p.name] = sha256_file(p)
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {
        "implementation_version": M26_IMPLEMENTATION_VERSION,
        "files": files,
        "combined_sha256": combined,
    }
