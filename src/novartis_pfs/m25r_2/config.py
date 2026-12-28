"""Locked configuration contract and shared helpers for M25R.2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M25R2_CONFIG_PATH = "configs/m25r_2_temporal_integrity.json"
M25R2_CONFIG_SCHEMA = "m25r-2-temporal-integrity-config-v1"
M25R2_CONFIG_VERSION = "1"
M25R2_MILESTONE = "M25R.2"
M25R2_DATE = "2026-12-28"
M25R2_STARTING_CHECKPOINT = "8a6cc39abd6fbcec6bec872ec9a5b0331023e5c6"
M25R2_CANDIDATE_ID = "M25R_2_PRIORMED_TEMPORAL_ELIGIBILITY"
M25R2_IMPLEMENTATION_VERSION = "m25r2-temporal-eligibility-campaign-v1"
M25R2_PRIVATE_ARTIFACTS_ROOT = "artifacts/m25r_2"

M3_CONFIG_PATH = "configs/m3_validation.json"
M3_CONFIG_SHA256 = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
M3_FOLD_MANIFEST_PATH = "reports/m3_fold_manifest.json"
M3_FOLD_MANIFEST_SHA256 = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
M3_ROBUSTNESS_PROTOCOL_PATH = "reports/m3_robustness_protocol.json"
M3_ROBUSTNESS_PROTOCOL_SHA256 = "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d"
DEV_N = 974
DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
DEV_EVENTS = 515
DEV_CENSORED = 459
EXPECTED_K03_PRIMARY = 0.6499275292421289
EXPECTED_P0_V4_N07_PRIMARY = 0.6524739556571552
EXPECTED_N08_CONTEXT_PRIMARY = 0.6522793713904805
K05_CONFIG_PATH = "configs/k05_experimental_calibration.json"
K05_CONFIG_SHA256 = "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
K05_SCIENTIFIC_DEFINITION_SHA256 = "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
M23_CONFIG_PATH = "configs/m23_score_normalization_integration.json"
M23_CONFIG_SHA256 = "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb"
M23_FINGERPRINT = "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16"
M23_1A_CONFIG_PATH = "configs/m23_1a_statistical_temporal_corrections.json"
M23_1A_CONFIG_SHA256 = "2858f26acde3e638197c34c10ff3b1af8182fc2034b4d1296316585f7e1da762"
M25R_PHASE1_PATH = "reports/m25r/01_independent_first_principles.md"
M25R_PHASE1_SHA256 = "ec3275fdc918e7b9898c3ba54b19f0bde1d32f1e49e8088fcb741d3a9676d238"

P0_ID = "P0_HISTORICAL"
P1_ID = "P1_EXPLICIT_FUTURE_GUARD"
P2_ID = "P2_CONSERVATIVE_PROVENANCE"
P3_ID = "P3_COMPLETE_LINKED_EXCLUSION"
ARM_IDS = (P0_ID, P1_ID, P2_ID, P3_ID)
REQUIRED_PAIRED_COMPARISONS = (
    ("P1", "P0"), ("P2", "P0"), ("P3", "P0"),
    ("P2", "P1"), ("P3", "P1"), ("P2", "P3"),
)
FROZEN_ROBUSTNESS_13 = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
FROZEN_SCHEDULE_7 = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
TEMPORAL_STRESSES_4 = (
    "M25R2_T_LINKED_FIELDS_UNAVAILABLE",
    "M25R2_T_END_DATES_UNAVAILABLE",
    "M25R2_T_PRIORMED_UNAVAILABLE",
    "M25R2_T_CLASS_SETTING_COMPLETION_UNAVAILABLE",
)
ALL_SCENARIOS_DECLARED = FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7 + TEMPORAL_STRESSES_4
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C = -0.003
CPU_BLAS_THREADS = 1
TOTAL_TRAINING_THREADS_MAX = 4
PROCESS_TREE_RSS_TARGET_GIB = 2.0
SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS = 2400
REPORT_SCHEMA_VERSION = "m25r-2-report-v1"
PRINCIPAL_STATUSES = (
    "M25R_2_TEMPORAL_CONTRACT_VERIFIED",
    "M25R_2_TEMPORAL_CONTRACT_UNRESOLVED",
    "M25R_2_TEMPORAL_CONTRACT_FAILED",
)
POLICY_CLASSIFICATIONS = (
    "CONDITIONAL_NONINFERIOR",
    "INCONCLUSIVE",
    "MATERIAL_DEGRADATION_SUPPORTED",
)

EXPECTED_DELIVERABLES = (
    M25R2_CONFIG_PATH,
    "src/novartis_pfs/m25r_2/__init__.py",
    "src/novartis_pfs/m25r_2/config.py",
    "src/novartis_pfs/m25r_2/eligibility.py",
    "src/novartis_pfs/m25r_2/verification.py",
    "src/novartis_pfs/m25r_2/runner.py",
    "scripts/run_m25r_2_campaign.py",
    "tests/test_m25r_2_eligibility.py",
    "tests/test_m25r_2_adversarial.py",
    "tests/test_m25r_2_evidence.py",
    "reports/m25r_2_temporal_dependency_audit.json",
    "reports/m25r_2_temporal_contract.json",
    "reports/m25r_2_development_support.json",
    "reports/m25r_2_synthetic_verification.json",
    "reports/m25r_2_feature_differences.json",
    "reports/m25r_2_cv_results.json",
    "reports/m25r_2_paired_comparisons.json",
    "reports/m25r_2_robustness_results.json",
    "reports/m25r_2_noninferiority_assessment.json",
    "reports/m25r_2_runtime_resources.json",
    "reports/m25r_2_protected_evidence.json",
    "reports/m25r_2_candidate_comparison.csv",
    "reports/M25R_2_K05_temporal_integrity.md",
)


class M25R2ConfigError(ValueError):
    """Invalid locked M25R.2 configuration."""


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


def config_fingerprint(config_sha: str, starting_checkpoint: str = M25R2_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def load_m25r2_config(path: str | Path = M25R2_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M25R2ConfigError(f"M25R.2 config missing: {p}")
    raw = p.read_bytes()
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M25R2ConfigError(f"Invalid M25R.2 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M25R2ConfigError("M25R.2 config must be a JSON object")
    if cfg.get("schema_version") != M25R2_CONFIG_SCHEMA:
        raise M25R2ConfigError("M25R.2 config schema mismatch")
    if str(cfg.get("config_version")) != M25R2_CONFIG_VERSION:
        raise M25R2ConfigError("M25R.2 config version mismatch")
    if cfg.get("milestone") != M25R2_MILESTONE:
        raise M25R2ConfigError("M25R.2 milestone mismatch")
    if cfg.get("starting_checkpoint") != M25R2_STARTING_CHECKPOINT:
        raise M25R2ConfigError("M25R.2 starting checkpoint mismatch")
    if cfg.get("candidate_id") != M25R2_CANDIDATE_ID:
        raise M25R2ConfigError("M25R.2 candidate ID mismatch")
    required = (
        "authorization", "historical_reference_hashes", "validation", "development_partition",
        "historical_reference_values", "temporal_field_definitions", "temporal_eligibility_contract",
        "experimental_arms", "fixed_components", "evaluation_protocol", "scenario_protocol",
        "required_paired_comparisons", "bootstrap", "practical_clean_risk_budget_delta_c",
        "noninferiority_rule", "decision_statuses", "resource_limits", "prohibited_actions",
        "stop_conditions", "deliverables", "audit_reference", "execution_command",
    )
    missing = [k for k in required if k not in cfg]
    if missing:
        raise M25R2ConfigError(f"M25R.2 config missing required keys: {missing}")
    auth = cfg["authorization"]
    for key in (
        "development_only", "all_15_outer_folds", "cpu_only", "no_gpu_cuda_torch_tensorflow",
        "no_new_dependencies", "no_confirmation_access", "no_hidden_test_access",
        "no_full_data_refit", "no_external_data_or_models", "no_kaggle_execution",
        "no_submission_generation_or_submission", "no_production_notebook_generation",
        "no_historical_notebook_modification", "no_hyperparameter_or_feature_selection",
        "no_leaderboard_tuning", "no_masked_code_identity_inference",
        "no_m26_implementation", "no_automatic_promotion", "commit_and_push_authorized",
    ):
        if auth.get(key) is not True:
            raise M25R2ConfigError(f"M25R.2 authorization guard must be true: {key}")
    arms = cfg["experimental_arms"]
    if not isinstance(arms, list) or [str(a.get("arm_id")) for a in arms] != list(ARM_IDS):
        raise M25R2ConfigError("M25R.2 experimental arms must be exactly P0/P1/P2/P3")
    for a in arms:
        if not isinstance(a, dict) or not a.get("definition") or not a.get("policy_id") or not a.get("role"):
            raise M25R2ConfigError("M25R.2 arm definition incomplete")
    pairs = [tuple(p) for p in cfg["required_paired_comparisons"]]
    if pairs != list(REQUIRED_PAIRED_COMPARISONS):
        raise M25R2ConfigError("M25R.2 required paired comparisons mismatch")
    proto = cfg["scenario_protocol"]
    if tuple(proto.get("frozen_robustness_13", ())) != FROZEN_ROBUSTNESS_13:
        raise M25R2ConfigError("M25R.2 frozen robustness scenario list mismatch")
    if tuple(proto.get("schedule_7", ())) != FROZEN_SCHEDULE_7:
        raise M25R2ConfigError("M25R.2 schedule scenario list mismatch")
    if tuple(proto.get("dedicated_temporal_4", ())) != TEMPORAL_STRESSES_4:
        raise M25R2ConfigError("M25R.2 temporal scenario list mismatch")
    bs = cfg["bootstrap"]
    if int(bs.get("replicates", -1)) != BOOTSTRAP_REPLICATES or int(bs.get("seed", -1)) != BOOTSTRAP_SEED:
        raise M25R2ConfigError("M25R.2 bootstrap specification mismatch")
    if float(cfg["practical_clean_risk_budget_delta_c"]) != PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C:
        raise M25R2ConfigError("M25R.2 practical clean-risk budget mismatch")
    limits = cfg["resource_limits"]
    if (
        limits.get("cpu_only") is not True
        or int(limits.get("blas_openmp_threads", -1)) != CPU_BLAS_THREADS
        or int(limits.get("total_training_threads_max", -1)) != TOTAL_TRAINING_THREADS_MAX
        or float(limits.get("process_tree_rss_target_gib", -1.0)) != PROCESS_TREE_RSS_TARGET_GIB
        or int(limits.get("scientific_campaign_wall_budget_seconds", -1)) != SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS
    ):
        raise M25R2ConfigError("M25R.2 resource limits mismatch")
    if tuple(cfg["decision_statuses"].get("principal", ())) != PRINCIPAL_STATUSES:
        raise M25R2ConfigError("M25R.2 principal statuses mismatch")
    if tuple(cfg["decision_statuses"].get("policy_classifications", ())) != POLICY_CLASSIFICATIONS:
        raise M25R2ConfigError("M25R.2 policy classifications mismatch")
    return cfg, sha256_bytes(raw)


def compute_implementation_fingerprint(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    rel_paths = [
        "src/novartis_pfs/m25r_2/__init__.py",
        "src/novartis_pfs/m25r_2/config.py",
        "src/novartis_pfs/m25r_2/eligibility.py",
        "src/novartis_pfs/m25r_2/context.py",
        "src/novartis_pfs/m25r_2/audit.py",
        "src/novartis_pfs/m25r_2/verification.py",
        "src/novartis_pfs/m25r_2/protection.py",
        "src/novartis_pfs/m25r_2/analysis.py",
        "src/novartis_pfs/m25r_2/runner.py",
        "scripts/run_m25r_2_campaign.py",
    ]
    files: dict[str, str] = {}
    for rel in rel_paths:
        p = root / rel
        if not p.is_file():
            raise M25R2ConfigError(f"M25R.2 implementation file missing: {rel}")
        files[rel] = sha256_file(p)
    combined = sha256_text("\n".join(f"{k}:{v}" for k, v in sorted(files.items())))
    return {"files_sha256": files, "combined_sha256": combined}


def atomic_write_json(path: str | Path, payload: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload)
    tmp = p.with_name(p.name + f".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    return sha256_bytes(text.encode("utf-8"))
