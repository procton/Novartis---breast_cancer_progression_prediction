"""Locked M30.1 configuration, identity constants and shared utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M30_1_MILESTONE = "M30.1"
M30_1_DATE = "2026-12-30"
M30_1_CONFIG_PATH = "configs/m30_1_bootstrap_reporting_correction.json"
M30_1_CONFIG_SCHEMA = "m30_1-bootstrap-reporting-correction-config-v1"
M30_1_CONFIG_VERSION = "1"
M30_1_STARTING_CHECKPOINT = "23cf0edda8f791a39c4428f4ad7b99473dd4b6b7"
M30_1_CONFIG_FILE_SHA256 = "245b5cce537bb20918aea4882f7d4d92700da0acb84e4bd65f6d1a9fcebb750d"
M30_1_CONFIG_CANONICAL_SHA256 = "c8b47b7c586e0d84e00ae7737abc0567b6bab6d578e68c774aea07b0eb2b6411"
M30_1_IMPLEMENTATION_VERSION = "m30.1-bootstrap-reporting-correction-v1"

M30_CONFIG_PATH = "configs/m30_competitive_reconstruction.json"
M30_CONFIG_FILE_SHA256 = "8ce35b6b47892428bc3dbf41d2d110eba8d760f6a0a0d43b7cd9caf7685cb2da"
M30_EXPERIMENT_FINGERPRINT = "b60cc703b3fe885f3926069f046566429aafe6a6425bfb73c4e4b4489c34cf2d"
M30_IMPLEMENTATION_COMBINED_SHA256 = "9242ebf8a8696aea220f5bf9be97720910545ade7d97570de0f2658e21c5fb5d"
M30_IMPLEMENTATION_VERSION = "m30-competitive-reconstruction-v1"
M30_PRIVATE_ARTIFACTS_ROOT = "artifacts/m30/m30-b60cc703b3fe885f"
M30_CHECKPOINT_SCHEMA = "m30-fold-checkpoint-v1"

PANEL_IDS = (
    "REF_K05_P3",
    "REF_K06",
    "RMST12_COMPACT",
    "RMST12_TRANSFER",
    "RMST12_PUBLIC_SAFE",
    "RMST12_PUBLIC_SAFE_PROBIT",
    "ENS_K05_RMST_COMPACT",
    "ENS_K05_RMST_TRANSFER",
    "ENS_K05_RMST_PUBLIC",
    "ENS_K06_RMST_COMPACT",
    "ENS_K06_RMST_TRANSFER",
    "ENS_K06_RMST_PUBLIC",
)
REFERENCE_IDS = ("REF_K05_P3", "REF_K06")
REF_ID_PRIMARY = "REF_K06"
REF_ID_SECONDARY = "REF_K05_P3"
FROZEN_13 = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHEDULE_7 = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
TRANSFER_PROXY_8 = (
    "S05c_ecg_and_qol_absent",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
    "M12C_S_TOXICITY_ABSENT",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
STRESS_STATES = (
    "clean",
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
    "HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION", "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
ROUTE_A = {
    "clean_delta_vs_k06_min": 0.002,
    "positive_repeat_delta_min": 2,
    "nonnegative_folds_min": 9,
    "mean_transfer_proxy_delta_min": 0.0,
    "worst_frozen_delta_min": -0.003,
    "mean_schedule_delta_min": -0.002,
}
ROUTE_B = {
    "clean_delta_vs_k06_min": -0.0015,
    "mean_transfer_proxy_delta_min": 0.003,
    "worst_frozen_delta_min": 0.0,
    "mean_schedule_delta_min": 0.0,
    "positive_transfer_proxy_repeat_delta_min": 2,
}
ROUTE_C = {
    "clean_delta_vs_k06_min": 0.001,
    "positive_repeat_delta_min": 3,
    "mean_transfer_proxy_delta_min": 0.001,
    "worst_frozen_delta_min": -0.002,
    "require_positive_net_equivalent_pair_improvement": True,
    "independent_component_disagreement_vs_k06_min": 0.05,
}
ROUTE_C_ELIGIBLE_IDS = (
    "ENS_K05_RMST_COMPACT", "ENS_K05_RMST_TRANSFER", "ENS_K05_RMST_PUBLIC",
    "ENS_K06_RMST_COMPACT", "ENS_K06_RMST_TRANSFER", "ENS_K06_RMST_PUBLIC",
)
ENSEMBLE_DEFINITION = {
    "ENS_K05_RMST_COMPACT": ("REF_K05_P3", "RMST12_COMPACT"),
    "ENS_K05_RMST_TRANSFER": ("REF_K05_P3", "RMST12_TRANSFER"),
    "ENS_K05_RMST_PUBLIC": ("REF_K05_P3", "RMST12_PUBLIC_SAFE"),
    "ENS_K06_RMST_COMPACT": ("REF_K06", "RMST12_COMPACT"),
    "ENS_K06_RMST_TRANSFER": ("REF_K06", "RMST12_TRANSFER"),
    "ENS_K06_RMST_PUBLIC": ("REF_K06", "RMST12_PUBLIC_SAFE"),
}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
TOL_DETERMINISTIC = 1e-10
TOL_BOOTSTRAP = 1e-10
TOL_MARKDOWN_12DP = 5e-13
TOL_MARKDOWN_6DP = 5e-7
TOL_CSV_12DP = 5e-13

STATUS_UNCHANGED = "M30_1_CORRECTED_DECISION_UNCHANGED"
STATUS_CHANGED = "M30_1_CORRECTED_DECISION_CHANGED"
STATUS_BLOCKED = "M30_1_CORRECTION_BLOCKED"
ALL_STATUSES = (STATUS_UNCHANGED, STATUS_CHANGED, STATUS_BLOCKED)

REPORT_PATHS = (
    "reports/M30_1_bootstrap_reporting_correction.md",
    "reports/m30_1_defect_inventory.json",
    "reports/m30_1_corrected_paired_comparisons.json",
    "reports/m30_1_corrected_candidate_comparison.csv",
    "reports/m30_1_independent_oracle.json",
    "reports/m30_1_cross_report_consistency.json",
    "reports/m30_1_decision.json",
    "reports/m30_1_historical_reporting_audit.json",
    "reports/m30_1_protected_evidence.json",
    "reports/m30_1_runtime_resources.json",
)
M30_FROZEN_EVIDENCE = {
    "reports/M30_competitive_reference_reconstruction.md": "8cb728439904c68bac1b55c79ec1487286f87ee8fcd9cb862edd400b498b575b",
    "reports/m30_public_notebook_inventory.json": "b29a3a89523065a503d4c44c8a9c393069a46ac392b30f69b413c515f509d65a",
    "reports/m30_public_methodology_audit.json": "709c2e32242e1caea9da21d093b337074dcbeb3820c349303079f2ba619a3e04",
    "reports/m30_methodology_difference_matrix.csv": "d8b44b97eb3a472efa047fc5ea47ee4afd215eebcad2d641de968da6c06fe2d4",
    "reports/m30_feature_manifest.json": "433669b4e3ac8ab44528be87435086c170c4d12feadf728b2469227b18892b29",
    "reports/m30_rmst_numerical_verification.json": "9275a88879463851547701fce96c1b2dca899d43a5b50ae05132a229fe477285",
    "reports/m30_reference_verification.json": "3f2a41d5854a0ed3b3b690d2bae39fdc8c87fb2bfdce020897ed608761cd3e3a",
    "reports/m30_cv_results.json": "306a09416c0389189883455313858b98346be007b312dbae20b2a99f12c38600",
    "reports/m30_candidate_comparison.csv": "a479ef3ed9cd42b654c19e16c605c1b9c5e562dfec4df30cc8265865c2b27d2e",
    "reports/m30_paired_comparisons.json": "927817b97c6bcb180bce8e6f70d22274143d2f19824803b210b753e6bff815c9",
    "reports/m30_robustness_results.json": "87aa8e360ca9dda4747315da3cd586a4eb6a0c91cf509c340238fa97c5d28247",
    "reports/m30_transfer_proxy_results.json": "77642e19071399abefef3dea1006f9027a5d405fbbad6a06c83db4669ea95af1",
    "reports/m30_complementarity.json": "7e180301cd2bd1a520c74522b5603b91de6c4aacd613c97bf9b94c843a0ce6ca",
    "reports/m30_component_diagnostics.json": "af87ca9f50f40d6008397e35a93e244edeef5981ca67fa15eb179e3e1f75da0d",
    "reports/m30_runtime_resources.json": "425e297b04d098db1fc8d1bf91540a89b270e61be2aea5a2ba8c8fe9786df479",
    "reports/m30_protected_evidence.json": "d1e65bed72cf2680f5de4245be1ecaeac06d1b6b2d62dfc2976c2d3451abf429",
    "reports/m30_decision.json": "e9b8f0c83f9f7bc3805d6c9591d56f9dced8f1ba7e9ee6c1e8e70d1311674a70",
}
PROTECTED_M9_4B = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
THIRD_PARTY_NOTEBOOKS = {
    "other/23-recipe73.ipynb": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
}


class M301ConfigError(ValueError):
    """Invalid or mutated locked M30.1 configuration."""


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


def load_m30_1_config(path: str | Path = M30_1_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    if sha != M30_1_CONFIG_FILE_SHA256:
        raise M301ConfigError(f"M30.1 config file SHA-256 mismatch: {sha} != {M30_1_CONFIG_FILE_SHA256}")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise M301ConfigError("M30.1 config must be a JSON object")
    canon = sha256_text(compact_canonical_json(payload))
    if canon != M30_1_CONFIG_CANONICAL_SHA256:
        raise M301ConfigError("M30.1 config canonical SHA-256 mismatch")
    if payload.get("schema_version") != M30_1_CONFIG_SCHEMA:
        raise M301ConfigError("M30.1 config schema mismatch")
    return payload, sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.glob("*.py") if p.name != "__init__.py")
    hashes = {p.name: sha256_file(p) for p in files}
    combined = sha256_text("\n".join(f"{k}:{v}" for k, v in sorted(hashes.items())))
    return {"files": hashes, "combined_sha256": combined, "implementation_version": M30_1_IMPLEMENTATION_VERSION}


def _jsonable(obj: Any) -> Any:
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


jsonable = _jsonable
