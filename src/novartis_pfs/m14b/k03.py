"""K03 reference reconstruction and auxiliary-score K03 component refitting for M14B.

The accepted K03 model is never modified. M14B only:
- reconstructs accepted K03 predictions on frozen folds/scenarios from verified
  M7 component checkpoints and accepted K03 schedule caches,
- refits accepted component C on frozen transfer features to obtain schedule /
  prior-feature-block scenario predictions (with parity checks against M7),
- fits the two predeclared auxiliary-augmented K03 variants (K03_AUX_REGISTRY and
  K03_AUX_E10): component A/B receive one extra raw prognostic score column while
  preserving accepted families, parameters, preprocessing policy and budget;
  component C is unchanged and equal 1/3 weights are preserved.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
    load_k03_config,
)
from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m14b.config import (
    ALL_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M14BConfigError,
    sha256_text,
    compact_canonical_json,
)
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import SurvivalTargets


class K03AuxError(RuntimeError):
    """K03 reference/auxiliary reconstruction failure."""


def slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(all_ids)}
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise K03AuxError(f"Requested IDs absent from aligned frame: {len(missing)}")
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


def k03_preprocessing_config() -> M5PreprocessingConfig:
    return M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=5,
        min_encoded_support=5,
        constant_tolerance=1e-12,
        scale=True,
        winsorize_quantiles=None,
    )


def fit_component_a(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    prefix: str = "M14B_K03_AUX",
) -> Any:
    return fit_xgboost_aft_model(
        X_train,
        targets,
        model_id=f"{prefix}_A",
        config_id=f"{prefix}_component_a_fixed",
        params=dict(K03_COMPONENT_A_PARAMS),
        offset_days=K03_LOCKED_OFFSET_DAYS,
    )


def fit_component_b(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    prefix: str = "M14B_K03_AUX",
) -> Any:
    return fit_xgboost_cox_model(
        X_train,
        targets,
        model_id=f"{prefix}_B",
        config_id=f"{prefix}_component_b_fixed",
        params=dict(K03_COMPONENT_B_PARAMS),
    )


def fit_component_c_linear(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    prefix: str = "M14B_K03_REF_C",
) -> Any:
    model = fit_pairwise_ranking_linear(
        X_train,
        targets,
        model_id=prefix,
        config_id=f"{prefix}_fixed",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]),
        max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise K03AuxError("K03 component C linear ranking did not converge")
    return model


def build_clean_preprocessor(
    raw_columns: Sequence[str],
    *,
    feature_blocks: Mapping[str, str],
    extra_aux_feature: bool = False,
) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = list(raw_columns)
    kinds: dict[str, str] = {}
    blocks: dict[str, str] = {}
    for col in cols:
        if col not in specs:
            raise K03AuxError(f"Unknown base feature for preprocessing: {col}")
        kinds[col] = str(specs[col].raw_kind)
        blocks[col] = str(feature_blocks[col])
    if extra_aux_feature:
        aux_col = "aux_prognostic_score"
        if aux_col in cols:
            raise K03AuxError("aux_prognostic_score collides with base feature")
        cols.append(aux_col)
        kinds[aux_col] = "numeric"
        blocks[aux_col] = "clinical_baseline"
    pre = M5ClinicalPreprocessor(
        kinds,
        cols,
        config=k03_preprocessing_config(),
        feature_blocks=blocks,
        acquisition_sensitive_raw_features=[],
        acquisition_restricted=True,
    )
    return pre


def fit_k03_auxiliary_components(
    *,
    train_compact_raw: pd.DataFrame,
    train_compact_manifest_blocks: Mapping[str, str],
    val_compact_raw_by_scenario: Mapping[str, pd.DataFrame],
    aux_train: np.ndarray,
    aux_val_by_scenario: Mapping[str, np.ndarray],
    targets_train: SurvivalTargets,
    component_c_norm_by_scenario: Mapping[str, np.ndarray],
    scenario_ids: Sequence[str],
) -> dict[str, Any]:
    """Fit component A and B with one appended auxiliary score; combine with unchanged C.

    All preprocessing (medians, support filtering, scaling) is fitted on the clean
    outer-training partition only. Scenario validation features use the clean-fitted
    preprocessor and clean-fitted models. Returns normalized component/ensemble
    predictions for each requested scenario.
    """

    base_cols = list(train_compact_raw.columns)
    aux_col = "aux_prognostic_score"
    train_aug = train_compact_raw.copy(deep=True)
    train_aug[aux_col] = np.asarray(aux_train, dtype=float)
    if not bool(np.isfinite(train_aug[aux_col].to_numpy(dtype=float)).all()):
        raise K03AuxError("Non-finite auxiliary training score")
    pre = build_clean_preprocessor(base_cols, feature_blocks=train_compact_manifest_blocks, extra_aux_feature=True)
    pre.fit(train_aug)
    X_train = pre.transform(train_aug)

    # Component A (accepted AFT configuration) and component B (accepted Cox configuration).
    model_a = fit_component_a(X_train, targets_train)
    risk_a_train = np.asarray(model_a.predict(X_train), dtype=float)
    norm_a = TrainingReferenceECDF.fit(risk_a_train)
    model_b = fit_component_b(X_train, targets_train)
    risk_b_train = np.asarray(model_b.predict(X_train), dtype=float)
    norm_b = TrainingReferenceECDF.fit(risk_b_train)

    component_scenario: dict[str, dict[str, np.ndarray]] = {"component_a": {}, "component_b": {}, "component_c": {}}
    ensemble_scenario: dict[str, np.ndarray] = {}
    for sid in scenario_ids:
        val_raw = val_compact_raw_by_scenario[sid]
        aux_vals = np.asarray(aux_val_by_scenario[sid], dtype=float)
        val_aug = val_raw.copy(deep=True)
        val_aug[aux_col] = aux_vals
        if not bool(np.isfinite(aux_vals).all()):
            raise K03AuxError(f"Non-finite auxiliary validation score: {sid}")
        X_val = pre.transform(val_aug)
        a_norm = np.asarray(norm_a.transform(np.asarray(model_a.predict(X_val), dtype=float)), dtype=float)
        b_norm = np.asarray(norm_b.transform(np.asarray(model_b.predict(X_val), dtype=float)), dtype=float)
        c_norm = np.asarray(component_c_norm_by_scenario[sid], dtype=float)
        ens = (a_norm + b_norm + c_norm) / 3.0
        if not bool(np.isfinite(ens).all()):
            raise K03AuxError(f"Non-finite K03 auxiliary ensemble prediction: {sid}")
        if a_norm.min() < -1e-12 or a_norm.max() > 1.0 + 1e-12:
            raise K03AuxError("Component A normalized prediction outside [0,1]")
        if b_norm.min() < -1e-12 or b_norm.max() > 1.0 + 1e-12:
            raise K03AuxError("Component B normalized prediction outside [0,1]")
        component_scenario["component_a"][sid] = a_norm
        component_scenario["component_b"][sid] = b_norm
        component_scenario["component_c"][sid] = c_norm
        ensemble_scenario[sid] = ens
    diagnostics = {
        "preprocessor": pre.describe(),
        "component_a": {
            "model_params": dict(K03_COMPONENT_A_PARAMS),
            "n_encoded_features": int(X_train.shape[1]),
            "training_reference_ecdf": norm_a.metadata(),
            "auc_diagnostics": dict(model_a.diagnostics),
        },
        "component_b": {
            "model_params": dict(K03_COMPONENT_B_PARAMS),
            "n_encoded_features": int(X_train.shape[1]),
            "training_reference_ecdf": norm_b.metadata(),
            "auc_diagnostics": dict(model_b.diagnostics),
        },
        "component_c": "unchanged accepted K03 component C normalized predictions",
        "ensemble_weights": {"component_a": 1.0 / 3.0, "component_b": 1.0 / 3.0, "component_c": 1.0 / 3.0},
    }
    return {
        "ensemble": ensemble_scenario,
        "components": component_scenario,
        "diagnostics": diagnostics,
    }


def verify_m7_checkpoint_file(path: Path, expected_identity: Mapping[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise K03AuxError(f"Required M7 reference checkpoint missing: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in payload:
        raise K03AuxError(f"M7 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
    digest = sha256_text(json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False))
    if digest != payload["checkpoint_sha256"]:
        raise K03AuxError(f"M7 checkpoint checksum mismatch: {path.name}")
    for key, value in expected_identity.items():
        if payload.get(key) != value:
            raise K03AuxError(f"M7 checkpoint identity mismatch for {key}: {path.name}")
    return payload


def load_m7_checkpoint(
    repo_root: Path,
    reference_cfg: Mapping[str, Any],
    candidate_id: str,
    key: tuple[int, int],
    split_fingerprint: str,
) -> dict[str, Any]:
    path = (
        Path(repo_root)
        / str(reference_cfg["m7_checkpoint_root"])
        / f"fold_{candidate_id}_{key[0]}_{key[1]}.json"
    )
    return verify_m7_checkpoint_file(
        path,
        {
            "schema_version": reference_cfg["m7_checkpoint_schema"],
            "candidate_id": candidate_id,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "experiment_fingerprint": reference_cfg["m7_experiment_fingerprint"],
            "split_fingerprint": split_fingerprint,
        },
    )


def load_k03_schedule_cache(
    repo_root: Path,
    reference_cfg: Mapping[str, Any],
    key: tuple[int, int],
    split_fingerprint: str,
) -> dict[str, np.ndarray]:
    root = Path(repo_root) / str(reference_cfg["k03_schedule_cache_root"])
    npz_path = root / f"fold_{key[0]}_{key[1]}.npz"
    meta_path = root / f"fold_{key[0]}_{key[1]}.json"
    if not npz_path.is_file() or not meta_path.is_file():
        raise K03AuxError(f"K03 schedule cache missing for {key}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("schema_version") != reference_cfg["k03_schedule_schema"]
        or meta.get("m9_config_sha256") != reference_cfg["m9_reference_config_sha256"]
        or meta.get("k03_config_sha256") != reference_cfg["config_sha256"]
        or int(meta.get("repeat_seed", -1)) != int(key[0])
        or int(meta.get("outer_fold", -1)) != int(key[1])
        or meta.get("split_fingerprint") != split_fingerprint
        or meta.get("npz_sha256") != hashlib.sha256(npz_path.read_bytes()).hexdigest()
    ):
        raise K03AuxError(f"K03 schedule cache verification failed for {key}")
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {str(name): np.asarray(z[name], dtype=float) for name in z.files}
    expected_keys = {"clean"} | {f"scenario_{sid}" for sid in FROZEN_SCHEDULE_SCENARIOS}
    if set(arrays) != expected_keys:
        raise K03AuxError(f"K03 schedule cache keys mismatch for {key}")
    return arrays


def prediction_map(payload: Any) -> dict[str, float]:
    if isinstance(payload, Mapping):
        payload = payload["clean_predictions"]
    if not isinstance(payload, list):
        raise K03AuxError("Prediction payload must be a list")
    out: dict[str, float] = {}
    for item in payload:
        pid = str(item["USUBJID"])
        if pid in out:
            raise K03AuxError("Duplicate patient ID in prediction payload")
        out[pid] = float(item["prediction"])
    return out


def prediction_list(ids: Sequence[str], mp: Mapping[str, float]) -> np.ndarray:
    missing = [str(p) for p in ids if str(p) not in mp]
    if missing:
        raise K03AuxError(f"Prediction payload missing {len(missing)} validation IDs")
    return np.asarray([mp[str(p)] for p in ids], dtype=float)
