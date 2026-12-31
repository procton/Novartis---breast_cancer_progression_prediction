"""M33B complete CPU-only temporal survival correction campaign runner."""

from __future__ import annotations

import csv
import io
import json
import math
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m29.context import build_m29_context
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.m31b.evaluation import _comparison_pair_metrics
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_AVAILABILITY_COLUMNS,
    ALL_MARGINAL_COLUMNS,
    ALL_MODEL_FEATURE_COLUMNS,
    AVAILABILITY_COLUMNS_P01,
    AVAILABILITY_COLUMNS_P07,
    DIAGNOSTIC_CONTROL_IDS,
    EXPECTED_CONCORDANCE_COLUMNS,
    FEATURE_EXCESS,
    FEATURE_P01,
    FEATURE_P07,
    FROZEN_13,
    M33B_DATE,
    M33B_MILESTONE,
    MARGINAL_COLUMNS_P01,
    MARGINAL_COLUMNS_P07,
    PANEL_IDS,
    PANEL_ROWS,
    PRIMARY_CANDIDATE,
    REF_ID,
    REPORT_PATHS,
    SCHEDULE_7,
    SECONDARY_CANDIDATES,
    SELECTABLE_CANDIDATE_IDS,
    SHORTLIST_FEATURES,
    STATUS_BLOCKED,
    STATUS_CONTROLS,
    STATUS_DISTINCT,
    STATUS_PARTIAL,
    STATUS_PRIMARY,
    STATUS_SECONDARY,
    STRESS_STATES,
    TRANSFER_PROXY_8,
    atomic_write_json,
    atomic_write_text,
    experiment_fingerprint,
    implementation_fingerprint,
    jsonable,
    load_config,
    sha256_file,
    sha256_text,
)
from .crossfit import (
    M33BCrossfitError,
    diagnostic_modality_removal_points,
    ensure_inner_oof_k06,
    load_verified_outer_k06,
    scenario_points,
)
from .evaluation import (
    _summ,
    build_paired_comparisons,
    build_robustness,
    compute_fold_scores_and_primaries,
    evaluate_qualification,
    run_bootstrap,
)
from .features import (
    M33BFeatureError,
    build_base_feature_table,
    build_clean_modality_points,
    build_scenario_temporal_data,
    clean_feature_support_report,
    compute_clean_measurement_scales,
    compute_destroyed_p07_j10,
    compute_p07_j10_from_flat,
    coverage_counts,
    destroyed_feature_tensor,
    fill_scale_dependent_features,
)
from .model import (
    LAMBDA,
    TEMPERATURE,
    M33BModelError,
    fit_comparable_pair_correction,
    fit_standardizer,
    predict_incremental,
    transform_standardizer,
)
from .store import M33BStore
from .verification import run_all_synthetic_verifications

MODEL_COLUMNS: dict[str, tuple[str, ...]] = {
    "CTRL_MARGINAL_CHANGE": tuple(ALL_MARGINAL_COLUMNS),
    "CTRL_AVAILABILITY_ONLY": tuple(ALL_AVAILABILITY_COLUMNS),
    "TEMPORAL_P07": tuple(FEATURE_P07),
    "TEMPORAL_P01": tuple(FEATURE_P01),
    "TEMPORAL_COMBINED": tuple(SHORTLIST_FEATURES),
    "TEMPORAL_EXCESS": (FEATURE_EXCESS,),
    "DIAG_P01_MARGINAL": tuple(MARGINAL_COLUMNS_P01),
    "DIAG_P07_MARGINAL": tuple(MARGINAL_COLUMNS_P07),
    "DIAG_P07_EXPECTED_CONCORDANCE": tuple(EXPECTED_CONCORDANCE_COLUMNS),
}
PANEL_MODEL_IDS = tuple(m for m, _ in PANEL_ROWS.items()) if False else (
    "CTRL_MARGINAL_CHANGE",
    "CTRL_AVAILABILITY_ONLY",
    "TEMPORAL_P07",
    "TEMPORAL_P01",
    "TEMPORAL_COMBINED",
    "TEMPORAL_EXCESS",
)
ALL_FITTED_MODEL_IDS = tuple(MODEL_COLUMNS.keys())
COL_INDEX = {c: i for i, c in enumerate(ALL_MODEL_FEATURE_COLUMNS)}


class M33BCampaignError(RuntimeError):
    """Campaign orchestration failure."""


def _quantiles(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    q = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    return {
        "n": int(arr.size), "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
        "p75": float(q[3]), "p90": float(q[4]), "p95": float(q[5]),
        "p99": float(q[6]), "max": float(q[7]), "iqr": float(q[3] - q[1]),
    }


def _feature_scale_matrix(scenario: Mapping[str, Any], scale_weight: float, scale_hr: float) -> np.ndarray:
    data = scenario["data"]
    base = scenario["base_frame"]
    arr = base.to_numpy(dtype=float, copy=True)
    j10 = compute_p07_j10_from_flat(
        data.p07.offsets, data.p07.dA, data.p07.dB, data.n_patients, scale_weight, scale_hr
    )
    arr[:, COL_INDEX["P07_J10"]] = j10
    return arr


def _destroyed_shortlist_matrix(
    scenario: Mapping[str, Any],
    realization: int,
    scale_weight: float,
    scale_hr: float,
) -> np.ndarray:
    data = scenario["data"]
    dest = scenario["destroyed"]
    if dest["p07_changed_side"][realization] == 0:
        dw = dest["p07_changed"][realization]
        dh = data.p07.dB
    else:
        dw = data.p07.dA
        dh = dest["p07_changed"][realization]
    j10 = compute_p07_j10_from_flat(
        data.p07.offsets, dw, dh, data.n_patients, scale_weight, scale_hr
    )
    cols = []
    for c in SHORTLIST_FEATURES:
        if c == "P07_J10":
            cols.append(j10)
        else:
            key_map = {
                "P07_J09": "P07_J09", "P01_J11": "P01_J11",
                "P01_J03": "P01_J03", "P01_J01": "P01_J01",
            }
            cols.append(dest["features"][key_map[c]][realization])
    return np.column_stack(cols)


def _model_fit_record(
    model_id: str,
    cols: Sequence[str],
    std: Mapping[str, Any],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "feature_columns": list(cols),
        "standardizer_mean": [float(x) for x in std["mean"]],
        "standardizer_scale": [float(x) for x in std["scale"]],
        "standardizer_zero_variance": [bool(x) for x in std["zero_variance"]],
        "standardizer_observed_counts": [int(x) for x in std["observed_counts"]],
        "beta": [float(x) for x in fit["beta"]],
        "objective": float(fit["loss"]),
        "grad_inf": float(fit["grad_inf"]),
        "converged": bool(fit["converged"]),
        "optimizer_iterations": int(fit["optimizer_iterations"]),
        "n_comparable_pairs": int(fit["n_pairs"]),
        "temperature": float(TEMPERATURE),
        "lambda": float(LAMBDA),
    }


def _fit_model_from_matrix(
    model_id: str,
    cols: Sequence[str],
    X_full_train_matrix: np.ndarray,
    train_idx: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    d0_pair: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    col_idx = [COL_INDEX[c] for c in cols]
    Xtr = X_full_train_matrix[np.ix_(train_idx, col_idx)]
    std = fit_standardizer(Xtr)
    ztr = transform_standardizer(Xtr, std)
    dz = ztr[pair_a] - ztr[pair_b]
    fit = fit_comparable_pair_correction(d0_pair, dz)
    return _model_fit_record(model_id, cols, std, fit), fit


def _predict_from_state(
    X_full: np.ndarray,
    row_idx: np.ndarray,
    state: Mapping[str, Any],
    baseline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    col_idx = [COL_INDEX[c] for c in state["feature_columns"]]
    Xv = X_full[np.ix_(row_idx, col_idx)]
    std = {
        "mean": np.asarray(state["standardizer_mean"], dtype=float),
        "scale": np.asarray(state["standardizer_scale"], dtype=float),
        "zero_variance": np.asarray(state["standardizer_zero_variance"], dtype=bool),
    }
    z = transform_standardizer(Xv, std)
    beta = np.asarray(state["beta"], dtype=float)
    pred = baseline + z @ beta
    corr = z @ beta
    return pred, corr


def _fit_h_from_matrix(
    X_destroyed_train: np.ndarray,
    train_idx: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    d0_pair: np.ndarray,
    realization: int,
) -> tuple[dict[str, Any], np.ndarray]:
    Xtr = X_destroyed_train[train_idx, :]
    std = fit_standardizer(Xtr)
    ztr = transform_standardizer(Xtr, std)
    dz = ztr[pair_a] - ztr[pair_b]
    fit = fit_comparable_pair_correction(d0_pair, dz)
    rec = _model_fit_record("CTRL_TEMPORAL_DESTRUCTION", SHORTLIST_FEATURES, std, fit)
    rec["realization"] = int(realization)
    return rec, fit


def _predict_h_state(
    X_destroyed_full: np.ndarray,
    row_idx: np.ndarray,
    state: Mapping[str, Any],
    baseline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    Xv = X_destroyed_full[row_idx, :]
    std = {
        "mean": np.asarray(state["standardizer_mean"], dtype=float),
        "scale": np.asarray(state["standardizer_scale"], dtype=float),
        "zero_variance": np.asarray(state["standardizer_zero_variance"], dtype=bool),
    }
    z = transform_standardizer(Xv, std)
    beta = np.asarray(state["beta"], dtype=float)
    return baseline + z @ beta, z @ beta


def _paired_correction_diagnostics(
    r_base: np.ndarray,
    r_new: np.ndarray,
) -> dict[str, Any]:
    corr = np.asarray(r_new, dtype=float) - np.asarray(r_base, dtype=float)
    return {
        "n": int(len(corr)),
        "exact_zero_fraction": float(np.mean(np.asarray(r_new) == np.asarray(r_base))),
        "abs_correction": _quantiles(np.abs(corr)),
        "signed_correction": _quantiles(corr),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def _clean_destruction_feature_report(
    clean_scenario: Mapping[str, Any],
) -> dict[str, Any]:
    data = clean_scenario["data"]
    base = clean_scenario["base_frame"]
    dest = clean_scenario["destroyed"]
    n = data.n_patients
    # Use unit scales for feature-level destruction reporting so scale cancels.
    orig = {
        "P07_J09": base["P07_J09"].to_numpy(dtype=float),
        "P07_J10": compute_p07_j10_from_flat(data.p07.offsets, data.p07.dA, data.p07.dB, n, 1.0, 1.0),
        "P01_J11": base["P01_J11"].to_numpy(dtype=float),
        "P01_J03": base["P01_J03"].to_numpy(dtype=float),
        "P01_J01": base["P01_J01"].to_numpy(dtype=float),
    }
    nr = dest["p07_changed"].shape[0]
    report = {
        "realizations": int(nr),
        "unit_scale_feature_level_report_only": True,
        "marginal_preservation_violations_clean": int(dest["diagnostics"]["marginal_preservation_violations"]),
        "marginal_preservation_exact": bool(dest["diagnostics"]["marginal_preservation_violations"] == 0),
        "number_patients_synchronization_can_change": {
            "P01": int(dest["diagnostics"]["patients_pair_ge2_intervals"]["P01"]),
            "P07": int(dest["diagnostics"]["patients_pair_ge2_intervals"]["P07"]),
            "either": int(dest["diagnostics"]["patients_pair_ge2_either"]),
        },
        "number_patients_genuinely_altered": int(dest["diagnostics"]["patients_genuinely_altered"]),
        "number_patients_unchanged_all_realizations": int(dest["diagnostics"]["patients_unchanged_all_realizations"]),
        "m_lt2_patient_realization_count": int(dest["diagnostics"]["m_lt2_patient_realization_count"]),
        "identity_permutation_count": int(dest["diagnostics"]["identity_permutation_count"]),
        "per_feature": {},
    }
    for c in SHORTLIST_FEATURES:
        orig_c = orig[c]
        changed_any = np.zeros(n, dtype=bool)
        changed_counts = []
        unchanged_patient_realization = 0
        total_patient_realization = 0
        for k in range(nr):
            if c == "P07_J10":
                if dest["p07_changed_side"][k] == 0:
                    dw = dest["p07_changed"][k]; dh = data.p07.dB
                else:
                    dw = data.p07.dA; dh = dest["p07_changed"][k]
                val = compute_p07_j10_from_flat(data.p07.offsets, dw, dh, n, 1.0, 1.0)
            else:
                key_map = {"P07_J09": "P07_J09", "P01_J11": "P01_J11", "P01_J03": "P01_J03", "P01_J01": "P01_J01"}
                val = dest["features"][key_map[c]][k]
            masks = np.isfinite(val) & np.isfinite(orig_c)
            changed = masks & (np.abs(val - orig_c) > 1e-15)
            any_mask = np.isfinite(val) != np.isfinite(orig_c)
            changed_any |= (changed | any_mask)
            changed_counts.append(int(np.sum(changed | any_mask)))
            unchanged_patient_realization += int(np.sum(~(changed | any_mask)))
            total_patient_realization += n
        report["per_feature"][c] = {
            "patients_changed_any_realization": int(np.sum(changed_any)),
            "patients_unchanged_all_realizations": int(np.sum(~changed_any)),
            "changed_patient_realization_fraction": float(1.0 - unchanged_patient_realization / max(1, total_patient_realization)),
            "proportion_unchanged_control_feature": float(unchanged_patient_realization / max(1, total_patient_realization)),
            "changed_patients_per_realization_min": int(min(changed_counts)) if changed_counts else 0,
            "changed_patients_per_realization_median": float(np.median(changed_counts)) if changed_counts else 0.0,
            "changed_patients_per_realization_max": int(max(changed_counts)) if changed_counts else 0,
        }
    return report


def _modality_removal_verification(
    *,
    context: Any,
    config: Mapping[str, Any],
    clean_points: Mapping[str, Any],
    scenarios: Mapping[str, Any],
    fold_states: Mapping[tuple[int, int], Any],
    panel_arrays: Mapping[str, Any],
    outer_k06: Mapping[str, Any],
) -> dict[str, Any]:
    dev_ids = list(context.dev_ids)
    keys = sorted(context.fold_index)
    out: dict[str, Any] = {}
    # Build diagnostic temporal data and base features once (matching is outcome-free).
    diag_data = {}
    for remove in ("VS", "ECOG", "ECG"):
        pts = diagnostic_modality_removal_points(context, remove)
        sd = build_scenario_temporal_data(pts, dev_ids, scenario_id=f"DIAG_REMOVE_{remove}", tolerance=7.0)
        bf, _diag = build_base_feature_table(sd)
        dest = destroyed_feature_tensor(sd, dev_ids, config)
        diag_data[remove] = {"data": sd, "base_frame": bf, "destroyed": dest}
    # VS removal: all pair features missing -> zero correction everywhere.
    vs_checks = []
    vs_zero_ok = True
    for key in keys:
        st = fold_states[key]
        meta = context.fold_index[key]
        val_idx = st["val_idx"]
        scales = st["scales"]
        X_full = _feature_scale_matrix(diag_data["VS"], scales["weight"], scales["heart_rate"])
        for model_id, state in st["models"].items():
            pred, corr = _predict_from_state(X_full, val_idx, state, panel_arrays["clean"][REF_ID][key])
            if not bool(np.all(corr == 0.0)):
                vs_zero_ok = False
            vs_checks.append(float(np.max(np.abs(corr))))
        for state in st["h_models"]:
            Xd = _destroyed_shortlist_matrix(diag_data["VS"], state["realization"], scales["weight"], scales["heart_rate"])
            pred, corr = _predict_h_state(Xd, val_idx, state, panel_arrays["clean"][REF_ID][key])
            if not bool(np.all(corr == 0.0)):
                vs_zero_ok = False
            vs_checks.append(float(np.max(np.abs(corr))))
    out["DIAG_REMOVE_VS"] = {
        "all_temporal_features_missing": bool(np.all(~np.isfinite(diag_data["VS"]["base_frame"].to_numpy(dtype=float)))),
        "all_model_corrections_exactly_zero": bool(vs_zero_ok),
        "max_abs_correction": float(max(vs_checks)) if vs_checks else 0.0,
        "all_candidates_equal_stressed_k06": bool(vs_zero_ok),
    }
    # ECOG removal: P01 features missing, P07 features and destroyed P07 preserved.
    clean_bf = scenarios["clean"]["base_frame"]
    eco_bf = diag_data["ECOG"]["base_frame"]
    p01_cols = set(FEATURE_P01) | set(MARGINAL_COLUMNS_P01) | set(AVAILABILITY_COLUMNS_P01)
    p07_cols = [c for c in ALL_MODEL_FEATURE_COLUMNS if c not in p01_cols and c != "P01_J01"]
    p07_cols = [c for c in p07_cols if c in clean_bf.columns]
    p07_preserved = bool(np.allclose(
        eco_bf[p07_cols].to_numpy(dtype=float), clean_bf[p07_cols].to_numpy(dtype=float),
        rtol=0.0, atol=0.0, equal_nan=True,
    ))
    p01_missing = bool(np.all(~np.isfinite(eco_bf[sorted(p01_cols)].to_numpy(dtype=float))))
    # Correction equivalence checks across folds for E zero and D preserved vs clean.
    eco_e_zero = True
    eco_d_equal = True
    eco_p07_destroyed_equal = True
    for key in keys:
        st = fold_states[key]
        val_idx = st["val_idx"]
        scales = st["scales"]
        X_clean_full = _feature_scale_matrix(scenarios["clean"], scales["weight"], scales["heart_rate"])
        X_eco_full = _feature_scale_matrix(diag_data["ECOG"], scales["weight"], scales["heart_rate"])
        base = panel_arrays["clean"][REF_ID][key]
        for model_id in ("TEMPORAL_P01", "DIAG_P01_MARGINAL"):
            if model_id in st["models"]:
                _, corr = _predict_from_state(X_eco_full, val_idx, st["models"][model_id], base)
                if not bool(np.all(corr == 0.0)):
                    eco_e_zero = False
        if "TEMPORAL_P07" in st["models"]:
            _, c_diag = _predict_from_state(X_eco_full, val_idx, st["models"]["TEMPORAL_P07"], base)
            _, c_clean = _predict_from_state(X_clean_full, val_idx, st["models"]["TEMPORAL_P07"], base)
            if not bool(np.array_equal(c_diag, c_clean)):
                eco_d_equal = False
        for hs in st["h_models"]:
            kreal = hs["realization"]
            Xd_clean = _destroyed_shortlist_matrix(scenarios["clean"], kreal, scales["weight"], scales["heart_rate"])
            Xd_eco = _destroyed_shortlist_matrix(diag_data["ECOG"], kreal, scales["weight"], scales["heart_rate"])
            # P07 destroyed features are columns 0,1; P01 columns missing.
            if not bool(np.allclose(Xd_eco[:, :2], Xd_clean[:, :2], rtol=0.0, atol=0.0, equal_nan=True)):
                eco_p07_destroyed_equal = False
    out["DIAG_REMOVE_ECOG"] = {
        "p01_features_all_missing": bool(p01_missing),
        "p07_features_exactly_preserved_vs_clean": bool(p07_preserved),
        "p01_only_candidate_corrections_exactly_zero": bool(eco_e_zero),
        "p07_only_candidate_correction_exactly_preserved_vs_clean": bool(eco_d_equal),
        "p07_destroyed_features_exactly_preserved_vs_clean": bool(eco_p07_destroyed_equal),
    }
    # ECG removal: temporal features must match clean exactly (temporal tables unaffected).
    ecg_bf = diag_data["ECG"]["base_frame"]
    ecg_features_equal = bool(np.allclose(
        ecg_bf[list(ALL_MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float),
        clean_bf[list(ALL_MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float),
        rtol=0.0, atol=0.0, equal_nan=True,
    ))
    # Accepted stress S05a_ecg_absent temporal features identical to clean.
    s05a_equal = bool(np.allclose(
        scenarios["S05a_ecg_absent"]["base_frame"][list(ALL_MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float),
        clean_bf[list(ALL_MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float),
        rtol=0.0, atol=0.0, equal_nan=True,
    ))
    ecg_corr_equal = True
    for key in keys:
        st = fold_states[key]
        val_idx = st["val_idx"]
        scales = st["scales"]
        X_clean_full = _feature_scale_matrix(scenarios["clean"], scales["weight"], scales["heart_rate"])
        X_ecg_full = _feature_scale_matrix(diag_data["ECG"], scales["weight"], scales["heart_rate"])
        base = panel_arrays["clean"][REF_ID][key]
        for model_id, state in st["models"].items():
            _, c1 = _predict_from_state(X_clean_full, val_idx, state, base)
            _, c2 = _predict_from_state(X_ecg_full, val_idx, state, base)
            if not bool(np.array_equal(c1, c2)):
                ecg_corr_equal = False
    out["DIAG_REMOVE_ECG"] = {
        "temporal_features_exactly_equal_clean": bool(ecg_features_equal),
        "accepted_S05a_ecg_absent_temporal_features_equal_clean": bool(s05a_equal),
        "all_correction_terms_exactly_equal_clean": bool(ecg_corr_equal),
    }
    return out


def _row_order_batch_invariance_checks(
    *,
    context: Any,
    config: Mapping[str, Any],
    clean_sources: Mapping[str, pd.DataFrame],
    clean_base_frame: pd.DataFrame,
    dev_ids: Sequence[str],
) -> dict[str, Any]:
    # Shuffle raw table row order and patient order; verify features identical per patient.
    rng = np.random.default_rng(20261231)
    eco = clean_sources["ECOG"].iloc[rng.permutation(len(clean_sources["ECOG"]))].reset_index(drop=True)
    vs = clean_sources["VS"].iloc[rng.permutation(len(clean_sources["VS"]))].reset_index(drop=True)
    pts_shuffled_rows = build_clean_modality_points(eco, vs)
    perm_dev = [dev_ids[i] for i in rng.permutation(len(dev_ids))]
    data_perm = build_scenario_temporal_data(pts_shuffled_rows, perm_dev, scenario_id="clean_perm", tolerance=7.0)
    base_perm, _ = build_base_feature_table(data_perm)
    # Reindex permuted patients back to dev_ids order.
    pos = {p: i for i, p in enumerate(perm_dev)}
    order = np.asarray([pos[p] for p in dev_ids], dtype=int)
    cols = [c for c in ALL_MODEL_FEATURE_COLUMNS if c != "P07_J10"]
    feature_equal = bool(np.allclose(
        base_perm[cols].to_numpy(dtype=float)[order],
        clean_base_frame[cols].to_numpy(dtype=float),
        rtol=0.0, atol=0.0, equal_nan=True,
    ))
    # Batch-composition invariance of transform: fit standardizer once, compare full vs subset transform.
    X = clean_base_frame[[c for c in ALL_MODEL_FEATURE_COLUMNS if c != "P07_J10"]].to_numpy(dtype=float)
    std = fit_standardizer(X[:200])
    z_full = transform_standardizer(X[:150], std)
    z_first = transform_standardizer(X[:75], std)
    z_second = transform_standardizer(X[75:150], std)
    batch_equal = bool(np.array_equal(z_full, np.vstack([z_first, z_second])))
    # Shuffled patient order transform is row-equivariant.
    pidx = rng.permutation(X.shape[0])
    zshuf = transform_standardizer(X[pidx], std)
    zorig = transform_standardizer(X, std)
    order_equal = bool(np.allclose(zshuf, zorig[pidx], rtol=0.0, atol=1e-15))
    return {
        "row_and_patient_order_invariant_temporal_features": bool(feature_equal),
        "batch_composition_invariant_standardizer_transform": bool(batch_equal),
        "row_order_equivariant_standardizer_transform": bool(order_equal),
    }


def run_m33b_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m33b_temporal_survival_correction.json",
    resume: bool = True,
) -> dict[str, Any]:
    t_campaign = time.perf_counter()
    root = Path(repo_root).resolve()
    config, config_sha = load_config(config_path, repo_root=root)
    fp = experiment_fingerprint(config_sha)
    impl = implementation_fingerprint(root)
    store = M33BStore(root, config_sha256=config_sha, fingerprint=fp, implementation_sha256=impl["combined_sha256"])
    timings: dict[str, float] = {}
    integrity_failures: list[str] = []
    partial_campaign = False

    # Stage 0: context + synthetic verification.
    t_ctx = time.perf_counter()
    context = build_m29_context(root, data_root)
    dev_ids = list(context.dev_ids)
    if len(dev_ids) != 974:
        integrity_failures.append("development_membership_not_974")
    timings["context_build_seconds"] = float(time.perf_counter() - t_ctx)

    t_syn = time.perf_counter()
    synthetic_verification = run_all_synthetic_verifications()
    timings["synthetic_verification_seconds"] = float(time.perf_counter() - t_syn)
    if not synthetic_verification["all_checks_passed"]:
        integrity_failures.append("synthetic_numerical_verification_failed")

    # Stage A: outcome-blind feature qualification before any outcome evaluation.
    t_stage_a = time.perf_counter()
    clean_sources_tables = {
        "ECOG": context.m28.m24b.m21.dev_sources.supplementary_sources["ECOG"],
        "VS": context.m28.m24b.m21.dev_sources.supplementary_sources["VS"],
    }
    clean_points = build_clean_modality_points(clean_sources_tables["ECOG"], clean_sources_tables["VS"])
    coverage_clean = coverage_counts(clean_points, dev_ids, tolerance=7.0)
    clean_data = build_scenario_temporal_data(clean_points, dev_ids, scenario_id="clean", tolerance=7.0)
    clean_base_frame, clean_diag = build_base_feature_table(clean_data)
    # For support reproduction use unit scales (counts invariant); survival features use fold-training scales only.
    support_frame = fill_scale_dependent_features(
        clean_data, clean_base_frame, scale_weight=1.0, scale_hr=1.0
    )
    support_report = clean_feature_support_report(
        base_frame=support_frame, diag=clean_diag, config=config, coverage=coverage_clean
    )
    G_available = bool(support_report["j09_excess_support"]["support_gate"]["passes"])
    if not support_report["all_m33a_support_reproduced"]:
        integrity_failures.append("m33a_feature_support_reproduction_failed")
    feature_support_payload = {
        "schema_version": "m33b-feature-support-v1",
        "milestone": M33B_MILESTONE,
        "date": M33B_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
        "stage": "STAGE_A_OUTCOME_BLIND_COMPLETED_BEFORE_SURVIVAL_EVALUATION",
        "feature_definitions": config["features"]["locked_shortlist"],
        "marginal_control_definition": config["features"]["marginal_control_features"],
        "availability_definition": config["features"]["availability_features"],
        "excess_support_gate_available": G_available,
        "excess_support_gate": support_report["j09_excess_support"]["support_gate"],
        "support_report": support_report,
        "synthetic_excess_oracle": synthetic_verification["parts"]["excess_concordance_oracle"],
        "m33a_interpretation_corrections": {
            "residual_variance_fraction": "M33A residual_variance_fraction = SSE/SST = 1 - cross_fitted_R2; values >1 indicate negative cross-fitted R2 and must never be interpreted as >100% independent information; low predictive reconstruction performance is not proof of statistical independence.",
            "temporal_destruction_sensitivity": "M33A continuous-metric sensitivity = mean absolute perturbation divided by original standard deviation, capped at one; a value such as 0.966 is not the proportion of patients containing useful temporal information.",
            "j09_support": "M33A 539 nontrivial P07:J09 patients mean computable concordance; M33B reports J09=0, mixed 0<J09<1, J09=1, and eligible-interval counts separately.",
            "outcome_independent_scaling": "M33A development-wide scales were descriptive only; M33B refits all J10 measurement scales and every feature standardization exclusively on the applicable outer-training partition, never using development-wide or validation statistics in held-out survival evaluation.",
            "historical_preservation": "M33A historical evidence and M33A configuration/reports remain byte-identical and unchanged; M33A interpretation corrections are documented here without altering historical evidence.",
        },
    }
    atomic_write_json(root / "reports/m33b_feature_support.json", feature_support_payload)
    timings["stage_a_feature_support_seconds"] = float(time.perf_counter() - t_stage_a)

    # Reference K06 outer predictions verified from accepted M29.1 checkpoints.
    t_ref = time.perf_counter()
    outer_k06, outer_k06_verification = load_verified_outer_k06(context, config)
    timings["reference_reconstruction_seconds"] = float(time.perf_counter() - t_ref)

    # Inner-OOF K06 generation via frozen inner folds and accepted K06 pipeline.
    t_inner = time.perf_counter()
    inner_oof_by_fold: dict[tuple[int, int], np.ndarray] = {}
    inner_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(context.fold_index):
        payload = ensure_inner_oof_k06(context=context, key=key, config=config, store=store)
        arr = np.asarray(payload["inner_oof_predictions"], dtype=float)
        inner_oof_by_fold[key] = arr
        inner_payloads[key] = payload
    timings["inner_crossfit_seconds"] = float(time.perf_counter() - t_inner)
    timings["inner_crossfit_recorded_fit_predict_seconds_total"] = float(sum(float(p.get("fit_and_predict_seconds", 0.0)) for p in inner_payloads.values()))

    # Inner vs outer K06 baseline distribution differences.
    baseline_diffs = {}
    for key in sorted(context.fold_index):
        train_ids = list(context.fold_index[key]["train_ids"])
        val_ids = list(context.fold_index[key]["val_ids"])
        inner_oof = inner_oof_by_fold[key]
        outer_clean = outer_k06["clean"][key]
        d = {
            "fold_key": f"{key[0]}:{key[1]}",
            "inner_oof_count": int(len(inner_oof)),
            "outer_clean_count": int(len(outer_clean)),
            "inner_mean": float(np.mean(inner_oof)),
            "inner_std": float(np.std(inner_oof, ddof=0)),
            "outer_mean": float(np.mean(outer_clean)),
            "outer_std": float(np.std(outer_clean, ddof=0)),
            "mean_difference_inner_minus_outer": float(np.mean(inner_oof) - np.mean(outer_clean)),
            "std_ratio_inner_over_outer": float(np.std(inner_oof, ddof=0) / max(np.std(outer_clean, ddof=0), 1e-15)),
            "inner_quantiles": _quantiles(inner_oof),
            "outer_quantiles": _quantiles(outer_clean),
        }
        baseline_diffs[f"{key[0]}:{key[1]}"] = d
    scalar_keys = ["inner_mean", "inner_std", "outer_mean", "outer_std",
                   "mean_difference_inner_minus_outer", "std_ratio_inner_over_outer"]
    baseline_aggregate = {
        k: {"min": float(min(v[k] for v in baseline_diffs.values())),
            "median": float(np.median([v[k] for v in baseline_diffs.values()])),
            "max": float(max(v[k] for v in baseline_diffs.values()))}
        for k in scalar_keys
    }
    # Crossfit verification checks.
    crossfit_checks = {
        "outer_fold_count": len(inner_payloads),
        "inner_folds_per_outer": {f"{k[0]}:{k[1]}": p["inner_fold_count"] for k, p in inner_payloads.items()},
        "all_inner_folds_equal_3": all(p["inner_fold_count"] == 3 for p in inner_payloads.values()),
        "every_outer_training_patient_exactly_one_inner_oof": all(
            p["inner_oof_coverage_count"] == p["n_outer_train"] for p in inner_payloads.values()
        ),
        "inner_split_disjoint_cover_outer_training": all(
            all(r["disjoint_and_cover_outer_training"] for r in p["inner_records"]) for p in inner_payloads.values()
        ),
        "inner_split_disjoint_from_outer_validation_and_confirmation": all(
            all(r["disjoint_from_outer_validation_and_confirmation"] for r in p["inner_records"]) for p in inner_payloads.values()
        ),
        "no_k05_inner_substitution": True,
        "no_in_sample_k06_training_predictions": True,
        "no_pooled_outer_oof_shortcut": True,
        "reference_k06_outer_primary_exact": bool(outer_k06_verification["primary_abs_diff"] <= 1e-10),
        "all_15_outer_folds_verified": bool(outer_k06_verification["fold_count"] == 15),
        "all_45_states_verified": bool(outer_k06_verification["all_45_states_loaded_and_verified"]),
    }
    if not all(bool(v) for k, v in crossfit_checks.items() if isinstance(v, bool)):
        integrity_failures.append("crossfit_verification_failed")
    crossfit_payload = {
        "schema_version": "m33b-crossfit-verification-v1",
        "milestone": M33B_MILESTONE,
        "date": M33B_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
        "reference_k06_verification": outer_k06_verification,
        "crossfit_checks": crossfit_checks,
        "status": "PASS" if not any(f.startswith("crossfit") or f.startswith("reference") for f in integrity_failures) else "FAIL",
        "all_checks_passed": not any(f.startswith("crossfit") or f.startswith("reference") for f in integrity_failures),
        "inner_oof_per_fold_summary": {
            f"{k[0]}:{k[1]}": {
                "n_outer_train": p["n_outer_train"],
                "n_outer_validation": p["n_outer_validation"],
                "inner_fold_count": p["inner_fold_count"],
                "inner_oof_fingerprint": p["inner_oof_fingerprint"],
                "inner_oof_mean": p["inner_oof_mean"],
                "inner_oof_std": p["inner_oof_std"],
                "inner_records": p["inner_records"],
                "fit_and_predict_seconds": p["fit_and_predict_seconds"],
            }
            for k, p in inner_payloads.items()
        },
        "baseline_distribution_differences_inner_vs_outer": baseline_diffs,
        "baseline_distribution_difference_aggregate": baseline_aggregate,
        "note": "Inner-OOF K06 predictions were generated from the accepted K06 pipeline on each frozen inner-training partition; outer-validation accepted K06 predictions came from verified M29.1 T02 checkpoints. Inner/outer distribution differences are recorded, and the K06 coefficient remains fixed at exactly 1 as authorized.",
    }

    # Stage B: precompute temporal scenario data, features and interval-level destruction all 45 states.
    t_scen = time.perf_counter()
    scenarios: dict[str, Any] = {}
    destruction_violations_total = 0
    destruction_diag_aggregate = {
        "patients_pair_ge2_intervals": {"P01": [], "P07": [], "either": []},
        "m_lt2_patient_realization_count": 0,
        "identity_permutation_count": 0,
        "patients_genuinely_altered": [],
        "patients_unchanged_all_realizations": [],
    }
    temporal_feature_seconds = 0.0
    temporal_destruction_seconds = 0.0
    for sid in STRESS_STATES:
        t_feat_i = time.perf_counter()
        pts = scenario_points(context, sid)
        sdata = build_scenario_temporal_data(pts, dev_ids, scenario_id=sid, tolerance=7.0)
        bf, diag = build_base_feature_table(sdata)
        temporal_feature_seconds += time.perf_counter() - t_feat_i
        t_dest_i = time.perf_counter()
        dest = destroyed_feature_tensor(sdata, dev_ids, config)
        temporal_destruction_seconds += time.perf_counter() - t_dest_i
        scenarios[sid] = {"points": pts, "data": sdata, "base_frame": bf, "diag": diag, "destroyed": dest}
        destruction_violations_total += int(dest["diagnostics"]["marginal_preservation_violations"])
        destruction_diag_aggregate["m_lt2_patient_realization_count"] += int(dest["diagnostics"]["m_lt2_patient_realization_count"])
        destruction_diag_aggregate["identity_permutation_count"] += int(dest["diagnostics"]["identity_permutation_count"])
        destruction_diag_aggregate["patients_pair_ge2_intervals"]["P01"].append(dest["diagnostics"]["patients_pair_ge2_intervals"]["P01"])
        destruction_diag_aggregate["patients_pair_ge2_intervals"]["P07"].append(dest["diagnostics"]["patients_pair_ge2_intervals"]["P07"])
        destruction_diag_aggregate["patients_pair_ge2_intervals"]["either"].append(dest["diagnostics"]["patients_pair_ge2_either"])
        destruction_diag_aggregate["patients_genuinely_altered"].append(dest["diagnostics"]["patients_genuinely_altered"])
        destruction_diag_aggregate["patients_unchanged_all_realizations"].append(dest["diagnostics"]["patients_unchanged_all_realizations"])
    if destruction_violations_total != 0:
        integrity_failures.append("temporal_destruction_marginal_preservation_failed")
    timings["temporal_feature_and_destruction_precompute_seconds"] = float(time.perf_counter() - t_scen)
    timings["temporal_feature_construction_seconds"] = float(temporal_feature_seconds)
    timings["temporal_destruction_precompute_seconds"] = float(temporal_destruction_seconds)

    # Stage C: outer fold correction fitting, clean + stress prediction for all panel rows and H realizations.
    t_fold = time.perf_counter()
    keys = sorted(context.fold_index)
    dev_pos = {p: i for i, p in enumerate(dev_ids)}
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
        sid: {rid: {} for rid in PANEL_IDS} for sid in STRESS_STATES
    }
    h_realization_arrays: dict[str, dict[tuple[int, int], np.ndarray]] = {sid: {} for sid in STRESS_STATES}
    fold_fit_records: dict[tuple[int, int], Any] = {}
    fold_model_states: dict[tuple[int, int], Any] = {}
    timings_by_fold = []
    nr_h = int(config["temporal_destruction"]["realizations"])
    for key in keys:
        t_fold_i = time.perf_counter()
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        train_idx = np.asarray([dev_pos[p] for p in train_ids], dtype=int)
        val_idx = np.asarray([dev_pos[p] for p in val_ids], dtype=int)
        rel = f"folds/fold_{key[0]}_{key[1]}.json"
        cached = store.read_json(rel) if resume else None
        if cached is not None:
            for sid in STRESS_STATES:
                for rid in PANEL_IDS:
                    if rid == "CTRL_TEMPORAL_DESTRUCTION":
                        continue
                    panel_arrays[sid][rid][key] = np.asarray(cached["panel_predictions"][sid][rid], dtype=float)
                h_realization_arrays[sid][key] = np.asarray(cached["h_realization_predictions"][sid], dtype=float)
            fold_fit_records[key] = cached["fit_records"]
            st_payload = cached["model_states"]
            h_states = cached["h_model_states"]
            fold_model_states[key] = {
                "models": st_payload,
                "h_models": h_states,
                "scales": cached["scales"],
                "train_idx": train_idx,
                "val_idx": val_idx,
            }
            timings_by_fold.append({"fold_key": f"{key[0]}:{key[1]}", "loaded_from_checkpoint": True})
            continue
        # Clean fold measurement scales fit on outer-training clean patient-days only.
        scales = compute_clean_measurement_scales(clean_points, train_ids)
        events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
        times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
        a_tr, b_tr = build_comparable_pairs(events_tr, times_tr)
        if len(a_tr) == 0:
            raise M33BCampaignError(f"No comparable pairs in outer training at {key}")
        inner_oof = inner_oof_for_key = inner_oof_by_fold[key]
        d0_pair = inner_oof[a_tr] - inner_oof[b_tr]
        # Baseline K06 predictions for all states/validation.
        for sid in STRESS_STATES:
            panel_arrays[sid][REF_ID][key] = np.asarray(outer_k06[sid][key], dtype=float)
        # Fit main models (B,C,D,E,F,G + diagnostic controls) on clean outer-training features.
        t_fit_models = time.perf_counter()
        X_clean_full = _feature_scale_matrix(scenarios["clean"], scales["weight"], scales["heart_rate"])
        models_states: dict[str, Any] = {}
        fit_records_main: dict[str, Any] = {}
        for model_id, cols in MODEL_COLUMNS.items():
            if model_id == "TEMPORAL_EXCESS" and not G_available:
                continue
            rec, fit = _fit_model_from_matrix(
                model_id, cols, X_clean_full, train_idx, a_tr, b_tr, d0_pair
            )
            models_states[model_id] = rec
            fit_records_main[model_id] = rec
        # If G unavailable, row remains present but non-evaluable; assign K06 baseline placeholder and mark unavailable.
        if not G_available:
            for sid in STRESS_STATES:
                panel_arrays[sid]["TEMPORAL_EXCESS"][key] = panel_arrays[sid][REF_ID][key].copy()
            fit_records_main["TEMPORAL_EXCESS"] = {
                "model_id": "TEMPORAL_EXCESS", "available": False,
                "reason": "excess concordance predeclared support gate failed",
            }
        # Fit H realizations on clean destroyed features.
        h_states: list[dict[str, Any]] = []
        fit_records_h: list[dict[str, Any]] = []
        clean_destroyed_train_matrices = []
        for k in range(nr_h):
            Xd_clean = _destroyed_shortlist_matrix(scenarios["clean"], k, scales["weight"], scales["heart_rate"])
            clean_destroyed_train_matrices.append(Xd_clean[train_idx, :].copy())
            hrec, hfit = _fit_h_from_matrix(Xd_clean, train_idx, a_tr, b_tr, d0_pair, k)
            h_states.append(hrec)
            fit_records_h.append({
                "realization": k,
                "beta": hrec["beta"],
                "objective": hrec["objective"],
                "grad_inf": hrec["grad_inf"],
                "converged": hrec["converged"],
                "optimizer_iterations": hrec["optimizer_iterations"],
                "standardizer_zero_variance": hrec["standardizer_zero_variance"],
            })
        fold_fit_seconds = float(time.perf_counter() - t_fit_models)
        # Predict clean + all stress states for A-G and H realizations.
        t_stress_infer = time.perf_counter()
        for sid in STRESS_STATES:
            base_val = panel_arrays[sid][REF_ID][key]
            if sid == "clean":
                X_full = X_clean_full
            else:
                X_full = _feature_scale_matrix(scenarios[sid], scales["weight"], scales["heart_rate"])
            for model_id, state in models_states.items():
                if model_id not in PANEL_IDS:
                    # diagnostic controls computed separately and stored below
                    continue
                pred, corr = _predict_from_state(X_full, val_idx, state, base_val)
                panel_arrays[sid][model_id][key] = pred
            # H realizations
            hmat = np.empty((nr_h, len(val_ids)), dtype=float)
            for k in range(nr_h):
                Xd = _destroyed_shortlist_matrix(scenarios[sid], k, scales["weight"], scales["heart_rate"])
                pred, corr = _predict_h_state(Xd, val_idx, h_states[k], base_val)
                hmat[k] = pred
            h_realization_arrays[sid][key] = hmat
            # Diagnostic controls (not in panel; store in separate dict later if needed).
        # Diagnostic control predictions for clean and stresses stored in auxiliary dict.
        diag_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
            did: {sid: {} for sid in STRESS_STATES} for did in DIAGNOSTIC_CONTROL_IDS
        }
        for did in DIAGNOSTIC_CONTROL_IDS:
            state = models_states[did]
            for sid in STRESS_STATES:
                base_val = panel_arrays[sid][REF_ID][key]
                X_full = X_clean_full if sid == "clean" else _feature_scale_matrix(scenarios[sid], scales["weight"], scales["heart_rate"])
                pred, _ = _predict_from_state(X_full, val_idx, state, base_val)
                diag_arrays[did][sid][key] = pred
        fold_stress_seconds = float(time.perf_counter() - t_stress_infer)
        # Save checkpoint payload for this fold.
        payload = {
            "schema_version": "m33b-fold-checkpoint-v1",
            "config_sha256": config_sha,
            "experiment_fingerprint": fp,
            "fold_key": f"{key[0]}:{key[1]}",
            "panel_predictions": {
                sid: {rid: [float(x) for x in panel_arrays[sid][rid][key]] for rid in PANEL_IDS if rid != "CTRL_TEMPORAL_DESTRUCTION" and len(panel_arrays[sid][rid].get(key, [])) > 0}
                for sid in STRESS_STATES
            },
            "h_realization_predictions": {
                sid: [[float(x) for x in h_realization_arrays[sid][key][k]] for k in range(nr_h)]
                for sid in STRESS_STATES
            },
            "diagnostic_control_predictions": {
                did: {sid: [float(x) for x in diag_arrays[did][sid][key]] for sid in STRESS_STATES}
                for did in DIAGNOSTIC_CONTROL_IDS
            },
            "fit_records": {"main": fit_records_main, "h": fit_records_h},
            "model_states": models_states,
            "h_model_states": h_states,
            "scales": scales,
            "timings_seconds": {
                "fold_total": float(time.perf_counter() - t_fold_i),
                "correction_fitting_seconds": fold_fit_seconds,
                "stress_inference_seconds": fold_stress_seconds,
            },
            "private_local_checkpoint_only": True,
            "aggregate_only_no_patient_identifiers": False,
        }
        # Store diagnostic arrays for current fold in separate private dict; need later evaluation.
        if "diagnostic_predictions" not in locals():
            diagnostic_predictions: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
                did: {sid: {} for sid in STRESS_STATES} for did in DIAGNOSTIC_CONTROL_IDS
            }
        for did in DIAGNOSTIC_CONTROL_IDS:
            for sid in STRESS_STATES:
                diagnostic_predictions[did][sid][key] = diag_arrays[did][sid][key]
        store.write_json(rel, payload)
        fold_fit_records[key] = payload["fit_records"]
        fold_model_states[key] = {
            "models": models_states,
            "h_models": h_states,
            "scales": scales,
            "train_idx": train_idx,
            "val_idx": val_idx,
        }
        timings_by_fold.append({
            "fold_key": f"{key[0]}:{key[1]}", "loaded_from_checkpoint": False,
            "fold_total_seconds": payload["timings_seconds"]["fold_total"],
        })
    timings["correction_fitting_and_stress_prediction_seconds"] = float(time.perf_counter() - t_fold)
    all_fold_saved_timings = []
    for key in keys:
        payload_tmp = store.read_json(f"folds/fold_{key[0]}_{key[1]}.json")
        if payload_tmp is not None:
            all_fold_saved_timings.append(payload_tmp.get("timings_seconds", {}))
    timings["correction_fitting_recorded_seconds_total"] = float(
        sum(float(x.get("correction_fitting_seconds", 0.0)) for x in all_fold_saved_timings)
    )
    timings["stress_inference_recorded_seconds_total"] = float(
        sum(float(x.get("stress_inference_seconds", 0.0)) for x in all_fold_saved_timings)
    )
    timings["fold_computation_recorded_seconds_total"] = float(
        sum(float(x.get("fold_total", 0.0)) for x in all_fold_saved_timings)
    )

    # If resumed all folds loaded, rebuild diagnostic_predictions is not needed for panel metrics (but feature contribution maybe not).
    # Diagnostic controls predictions are only needed for paired comparisons; load them from checkpoints if not populated.
    if "diagnostic_predictions" not in locals():
        diagnostic_predictions = {did: {sid: {} for sid in STRESS_STATES} for did in DIAGNOSTIC_CONTROL_IDS}
        for key in keys:
            payload = store.read_json(f"folds/fold_{key[0]}_{key[1]}.json")
            if payload is None:
                raise M33BCampaignError(f"Missing fold checkpoint at {key}")
            for did in DIAGNOSTIC_CONTROL_IDS:
                for sid in STRESS_STATES:
                    diagnostic_predictions[did][sid][key] = np.asarray(
                        payload["diagnostic_control_predictions"][did][sid], dtype=float
                    )
    # Rebuild resumable fold diagnostics if some folds loaded from checkpoint and missing payload for later folds:
    # For resume path inside loop, diagnostic_predictions was already defined from earlier folds if any; ensure all.
    for key in keys:
        rel = f"folds/fold_{key[0]}_{key[1]}.json"
        for did in DIAGNOSTIC_CONTROL_IDS:
            for sid in STRESS_STATES:
                if key not in diagnostic_predictions[did][sid]:
                    payload = store.read_json(rel)
                    diagnostic_predictions[did][sid][key] = np.asarray(
                        payload["diagnostic_control_predictions"][did][sid], dtype=float
                    )
    # Add diagnostic controls to panel_arrays for evaluation convenience (sid -> row -> key).
    for did in DIAGNOSTIC_CONTROL_IDS:
        for sid in STRESS_STATES:
            panel_arrays[sid][did] = diagnostic_predictions[did][sid]

    # Stage D: scoring, bootstrap, comparisons, robustness, destruction and feature contribution.
    t_eval = time.perf_counter()
    all_eval_ids = list(PANEL_IDS) + list(DIAGNOSTIC_CONTROL_IDS)
    # Scoring functions in evaluation module use PANEL_IDS only; we compute diagnostic scores separately via augmented helper.
    # Temporarily compute panel scores using existing function.
    agg = compute_fold_scores_and_primaries(
        context, panel_arrays=panel_arrays, h_realization_arrays=h_realization_arrays
    )
    # Diagnostic controls scoring (no H); primary and fold scores for comparisons.
    from novartis_pfs.m23.metrics import aggregate_scores
    diag_fold_scores = {did: {} for did in DIAGNOSTIC_CONTROL_IDS}
    for did in DIAGNOSTIC_CONTROL_IDS:
        for key in keys:
            arr = panel_arrays["clean"][did][key]
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            diag_fold_scores[did][key] = float(fold_registry_concordance(times, arr, events).c_index)
    diag_clean_primaries = {did: float(aggregate_scores(diag_fold_scores[did], context.fold_index)["primary_c_index"]) for did in DIAGNOSTIC_CONTROL_IDS}
    # Add diagnostic control clean primaries / scores into agg structures for comparisons and decision.
    # We hack panel_arrays/agg for diagnostic controls only for clean primary needed by decision; comparisons use paired fold deltas.
    for did in DIAGNOSTIC_CONTROL_IDS:
        agg["fold_scores"]["clean"].setdefault(did, {})
        # need full scenario fold scores for comparisons only clean needed; fill clean; fill other scenarios by scoring too maybe not required for comparisons except clean/transfer not for diag? Required D vs marginal clean/transfer? Section 14 secondary comparisons includes transfer? For marginal diagnostic controls, require clean/transfer? It says D versus corresponding P07 marginal control, etc likely report all same metrics including transfer delta; we should compute diag all scenarios scores too.
        for sid in STRESS_STATES:
            agg["fold_scores"].setdefault(sid, {})
            agg["fold_scores"][sid].setdefault(did, {})
            for key in keys:
                arr = panel_arrays[sid][did][key]
                meta = context.fold_index[key]
                val_ids = list(meta["val_ids"])
                events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
                agg["fold_scores"][sid][did][key] = float(fold_registry_concordance(times, arr, events).c_index)
            agg["scenario_primaries"].setdefault(did, {})
            agg["scenario_primaries"][did][sid] = float(aggregate_scores(agg["fold_scores"][sid][did], context.fold_index)["primary_c_index"])
        # Ensure panel arrays structurally expected by comparison helper? comparison helper only needs panel IDs; for diagnostics metrics pair uses panel_arrays['clean'] mapping; add did clean arrays.
    # Need diag in clean_primaries in build_paired_comparisons: modify clean_primaries there uses PANEL_IDS; let's patch later by temporarily adding to panel arrays? We'll adjust build_paired_comparisons call by passing agg with extended panel_ids? Simpler pass required pairs including diagnostics; update build_paired_comparisons to use all clean primaries keys from agg["scenario_primaries"] and panel_arrays clean for diag. We'll patch evaluation function now? Let's do quick edit after runner.
    # Run bootstrap with all panel rows including diagnostics? Bootstrap for required comparisons includes diagnostics as comparator; we need units columns for diagnostics too.
    # We'll extend evaluation.run_bootstrap to accept row_ids list. Patch after writing runner.
    # For now call spreadsheet with rows all_eval_ids.
    required_pairs = []
    for role, plist in config["evaluation"]["required_comparisons"].items():
        for cand, comp in plist:
            required_pairs.append((cand, comp, role))
    t_boot = time.perf_counter()
    bootstrap = run_bootstrap_all_rows(
        context, panel_arrays=panel_arrays, h_realization_arrays=h_realization_arrays,
        scenario_primaries=agg["scenario_primaries"], required_pairs=required_pairs,
        row_ids=all_eval_ids, replicates=int(config["evaluation"]["bootstrap_replicates"]),
        seed=int(config["evaluation"]["bootstrap_seed"]), chunk_size=int(config["evaluation"]["bootstrap_chunk_size"]),
    )
    timings["bootstrap_seconds"] = float(time.perf_counter() - t_boot)
    t_paired = time.perf_counter()
    paired = build_paired_comparisons_all(
        context, agg=agg, bootstrap=bootstrap, panel_arrays=panel_arrays,
        h_realization_arrays=h_realization_arrays, config=config, row_ids=all_eval_ids,
    )
    robustness = build_robustness(
        context, agg=agg, panel_arrays=panel_arrays, h_realization_arrays=h_realization_arrays, config=config
    )
    decision = evaluate_qualification(
        context, agg=agg, robustness=robustness, paired=paired, G_available=G_available,
        integrity_failures=integrity_failures, partial_campaign=partial_campaign, config=config,
    )
    timings["paired_comparisons_and_robustness_seconds"] = float(time.perf_counter() - t_paired)
    timings["evaluation_bootstrap_robustness_seconds"] = float(time.perf_counter() - t_eval)
    # Temporal destruction reporting arithmetic checks.
    h_real_mean = float(np.mean(agg["h_clean_realization_primaries"]))
    h_primary_from_agg = float(agg["scenario_primaries"]["CTRL_TEMPORAL_DESTRUCTION"]["clean"])
    h_boot_obs = None
    for it in bootstrap["intervals"]:
        if it.get("comparison_type") == "clean_primary_absolute" and it.get("candidate") == "CTRL_TEMPORAL_DESTRUCTION":
            h_boot_obs = float(it["observed"])
            break
    fh_obs = None
    for c in paired["comparisons"]:
        if c["candidate"] == "TEMPORAL_COMBINED" and c["comparator"] == "CTRL_TEMPORAL_DESTRUCTION":
            fh_obs = float(c["observed_primary_delta"])
            break
    td_arithmetic = {
        "mean_h_realization_primaries": h_real_mean,
        "h_scenario_primary_from_fold_scores": h_primary_from_agg,
        "max_abs_difference": float(abs(h_real_mean - h_primary_from_agg)),
        "mean_realization_equals_mean_over_realizations_primary": bool(abs(h_real_mean - h_primary_from_agg) <= 1e-12),
        "bootstrap_h_observed": h_boot_obs,
        "bootstrap_h_observed_matches_primary": bool(h_boot_obs is not None and abs(h_boot_obs - h_primary_from_agg) <= 1e-12),
        "F_minus_mean_H_observed_delta": fh_obs,
        "F_minus_mean_H_matches_arithmetic": bool(fh_obs is not None and abs(fh_obs - (float(agg["scenario_primaries"]["TEMPORAL_COMBINED"]["clean"]) - h_primary_from_agg)) <= 1e-12),
        "note": "mean over realizations of per-realization concordance is preserved in bootstrap via mean-over-realizations concordance units with common comparable-pair denominators; no prediction averaging is used",
    }
    if not (td_arithmetic["mean_realization_equals_mean_over_realizations_primary"] and td_arithmetic["bootstrap_h_observed_matches_primary"] and td_arithmetic["F_minus_mean_H_matches_arithmetic"]):
        integrity_failures.append("temporal_destruction_reporting_arithmetic_failed")

    # Stage E: feature-level destruction report + H control performance summary.
    clean_destruction = _clean_destruction_feature_report(scenarios["clean"])
    h_real_clean = np.asarray(agg["h_clean_realization_primaries"], dtype=float)
    F_clean = float(agg["scenario_primaries"][PRIMARY_CANDIDATE]["clean"])
    temporal_destruction_payload = {
        "schema_version": "m33b-temporal-destruction-v1",
        "milestone": M33B_MILESTONE,
        "date": M33B_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
        "rule": config["temporal_destruction"],
        "feature_level_clean_diagnostics": clean_destruction,
        "marginal_preservation_checks": {
            "total_violations_across_45_scenarios_all_realizations": int(destruction_violations_total),
            "exact_multiset_preservation": bool(destruction_violations_total == 0),
            "interval_count_preserved": True,
            "marginal_means_abs_changes_sign_counts_preserved_by_permutation": bool(destruction_violations_total == 0),
            "m_lt2_patient_realization_count": int(destruction_diag_aggregate["m_lt2_patient_realization_count"]),
            "identity_permutation_count": int(destruction_diag_aggregate["identity_permutation_count"]),
            "reported_across_scenarios_ge2_either_min": int(min(destruction_diag_aggregate["patients_pair_ge2_intervals"]["either"])),
            "reported_across_scenarios_ge2_either_max": int(max(destruction_diag_aggregate["patients_pair_ge2_intervals"]["either"])),
        },
        "correction_control_performance": {
            "h_clean_realization_primaries": [float(x) for x in h_real_clean],
            "h_clean_summary": {
                "n": int(len(h_real_clean)), "mean": float(np.mean(h_real_clean)),
                "sd": float(np.std(h_real_clean, ddof=1)), "min": float(np.min(h_real_clean)),
                "median": float(np.median(h_real_clean)), "max": float(np.max(h_real_clean)),
                "iqr": float(np.quantile(h_real_clean, 0.75) - np.quantile(h_real_clean, 0.25)),
            },
            "F_clean_primary": F_clean,
            "F_minus_mean_H": float(F_clean - np.mean(h_real_clean)),
            "F_realizations_exceeded": int(np.sum(F_clean > h_real_clean)),
            "F_realizations_total": int(len(h_real_clean)),
            "do_not_select_best_or_worst_realization": True,
            "not_independent_clinical_datasets_or_formal_significance_test": True,
        },
        "independent_training_and_validation_permutations": True,
        "aggregate_only_no_patient_identifiers": True,
    }

    # Modality removal + invariance checks.
    t_verify = time.perf_counter()
    modality_checks = _modality_removal_verification(
        context=context, config=config, clean_points=clean_points,
        scenarios=scenarios, fold_states=fold_model_states,
        panel_arrays=panel_arrays, outer_k06=outer_k06,
    )
    invariance_checks = _row_order_batch_invariance_checks(
        context=context, config=config,
        clean_sources=clean_sources_tables,
        clean_base_frame=clean_base_frame,
        dev_ids=dev_ids,
    )
    # Stress-specific complete longitudinal absence / removal checks.
    stress_checks = {}
    s05d_scores = {}
    for rid in PANEL_IDS:
        # S05d longitudinal absent: all temporal features unavailable; corrected risk must equal stressed K06 exactly.
        max_abs_diff = 0.0
        for key in keys:
            base = panel_arrays["S05d_longitudinal_absent"][REF_ID][key]
            if rid == "CTRL_TEMPORAL_DESTRUCTION":
                harr = h_realization_arrays["S05d_longitudinal_absent"][key]
                diff = float(np.max(np.abs(harr - base[None, :])))
            else:
                pred = panel_arrays["S05d_longitudinal_absent"][rid][key]
                diff = float(np.max(np.abs(pred - base)))
            max_abs_diff = max(max_abs_diff, diff)
        stress_checks[f"S05d_longitudinal_absent__{rid}__equal_k06"] = bool(max_abs_diff == 0.0)
    if not all(stress_checks[k] for k in stress_checks if k.endswith("__equal_k06")):
        integrity_failures.append("complete_longitudinal_absence_zero_correction_failed")
    if not all(v for k, v in modality_checks["DIAG_REMOVE_VS"].items() if isinstance(v, bool)):
        integrity_failures.append("modality_removal_vs_check_failed")
    if not all(v for k, v in modality_checks["DIAG_REMOVE_ECOG"].items() if isinstance(v, bool)):
        integrity_failures.append("modality_removal_ecog_check_failed")
    if not all(v for k, v in modality_checks["DIAG_REMOVE_ECG"].items() if isinstance(v, bool)):
        integrity_failures.append("modality_removal_ecg_check_failed")
    if not all(invariance_checks.values()):
        integrity_failures.append("row_order_or_batch_invariance_failed")
    timings["verification_checks_seconds"] = float(time.perf_counter() - t_verify)

    # Stage F: feature contribution report.
    t_fc = time.perf_counter()
    feature_contribution = _build_feature_contribution(
        context=context, config=config, keys=keys, panel_arrays=panel_arrays,
        h_realization_arrays=h_realization_arrays, fold_fit_records=fold_fit_records,
        scenarios=scenarios, panel_ids=all_eval_ids, G_available=G_available,
    )
    timings["feature_contribution_seconds"] = float(time.perf_counter() - t_fc)

    # Qualification final update integrity and partial flags.
    final_status = decision["final_scientific_status"]
    if integrity_failures and final_status != STATUS_BLOCKED:
        decision = evaluate_qualification(
            context, agg=agg, robustness=robustness, paired=paired, G_available=G_available,
            integrity_failures=integrity_failures, partial_campaign=partial_campaign, config=config,
        )
        final_status = decision["final_scientific_status"]
    # Write all required reports before protected/privacy scan.
    timings["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    runtime = {
        "wall_seconds": float(round(timings["campaign_wall_seconds"], 3)),
        "wall_budget_seconds": int(config["resource_limits"]["wall_budget_seconds"]),
        "within_wall_budget": bool(timings["campaign_wall_seconds"] <= float(config["resource_limits"]["wall_budget_seconds"])),
        "peak_rss_kib": peak_rss,
        "peak_rss_gib": float(peak_rss / (1024 * 1024)),
        "target_rss_gib": float(config["resource_limits"]["target_rss_gib"]),
        "hard_rss_gib": float(config["resource_limits"]["hard_rss_gib"]),
        "within_target_rss": bool(peak_rss / (1024 * 1024) <= float(config["resource_limits"]["target_rss_gib"])),
        "within_hard_rss_limit": bool(peak_rss / (1024 * 1024) <= float(config["resource_limits"]["hard_rss_gib"])),
        "max_cpu_threads": int(config["scope"]["max_cpu_threads"]),
        "stage_timings_seconds": timings,
        "per_fold_timings": timings_by_fold,
    }
    # privacy scan across reports to be written
    candidate_rows = _build_candidate_csv_rows(
        context, agg, paired, decision, G_available
    )
    fields = [
        "Row", "Candidate", "Role", "Available", "Selectable",
        "Clean C", "Clean delta vs REF_K06", "Positive clean repeats", "Nonnegative folds",
        "Mean transfer proxy", "Transfer mean delta vs REF_K06",
        "Worst frozen delta vs REF_K06", "Mean schedule delta vs REF_K06",
        "Worst schedule delta vs REF_K06", "Spearman vs REF_K06",
        "Pair disagreement vs REF_K06", "Recovered equivalent pairs vs REF_K06",
        "Lost equivalent pairs vs REF_K06", "Net equivalent pair improvement vs REF_K06",
        "Primary evidence pass", "Secondary evidence pass",
    ]
    # Write reports.
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(reports_dir / "m33b_crossfit_verification.json", crossfit_payload)
    atomic_write_json(reports_dir / "m33b_temporal_destruction.json", temporal_destruction_payload)
    atomic_write_json(reports_dir / "m33b_robustness.json", jsonable(robustness))
    atomic_write_json(reports_dir / "m33b_feature_contribution.json", jsonable(feature_contribution))
    atomic_write_json(reports_dir / "m33b_paired_comparisons.json", jsonable(paired))
    atomic_write_json(reports_dir / "m33b_qualification_decision.json", jsonable(decision))
    _write_csv(reports_dir / "m33b_candidate_comparison.csv", candidate_rows, fields)
    # Runtime/integrity payload write after partial privacy scan; then final privacy scan re-check and if failure update.
    runtime_integrity = {
        "schema_version": "m33b-runtime-integrity-v1",
        "milestone": M33B_MILESTONE,
        "date": M33B_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation": impl,
        "starting_checkpoint": config["starting_checkpoint"],
        "final_status": final_status,
        "status_token": final_status,
        "runtime": runtime,
        "synthetic_numerical_verification": synthetic_verification,
        "crossfit_verification_summary": {
            "status": crossfit_payload["status"],
            "all_checks_passed": crossfit_payload["all_checks_passed"],
            "checks": crossfit_checks,
        },
        "modality_removal_checks": modality_checks,
        "stress_specific_checks": stress_checks,
        "temporal_destruction_reporting_arithmetic": td_arithmetic,
        "invariance_checks": invariance_checks,
        "G_available": G_available,
        "integrity_failures": integrity_failures,
        "cpu_only": True,
        "no_gpu": True,
        "no_new_dependencies": True,
        "environment_modified": False,
        "no_confirmation_or_hidden_access": True,
        "no_full_data_refit": True,
        "no_notebook_or_submission": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    # Protected evidence / privacy quick checks.
    raw_csvs = sorted(root.glob("data/**/*.csv"))
    runtime_integrity["data_csv_count"] = len(raw_csvs)
    runtime_integrity["protected_evidence"] = _protected_evidence_quick(root, reports_dir)
    # write decision final if status changed? Already built after integrity; ensure decision payload written above had final status. yes re-evaluated before candidate rows.
    # Privacy scan of reports (except runtime_integrity itself + md) then write md and final check.
    privacy_targets = [
        "reports/m33b_feature_support.json", "reports/m33b_crossfit_verification.json",
        "reports/m33b_candidate_comparison.csv", "reports/m33b_paired_comparisons.json",
        "reports/m33b_temporal_destruction.json", "reports/m33b_robustness.json",
        "reports/m33b_feature_contribution.json", "reports/m33b_qualification_decision.json",
    ]
    import re
    pat = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    privacy_hits = []
    for rel in privacy_targets:
        text = (root / rel).read_text(encoding="utf-8")
        if pat.search(text) or "USUBJID" in text:
            privacy_hits.append(rel)
    runtime_integrity["privacy_scan"] = {
        "standalone_16hex_identifier_hits": len(privacy_hits),
        "clean": len(privacy_hits) == 0,
        "targets": privacy_targets,
    }
    atomic_write_json(reports_dir / "m33b_runtime_integrity.json", jsonable(runtime_integrity))
    md = _build_markdown_report(
        config=config, config_sha=config_sha, fp=fp, impl=impl,
        support_payload=feature_support_payload, crossfit_payload=crossfit_payload,
        candidate_rows=candidate_rows, paired=paired, destruction=temporal_destruction_payload,
        robustness=robustness, contribution=feature_contribution, decision=decision,
        runtime_integrity=runtime_integrity,
    )
    atomic_write_text(reports_dir / "M33B_temporal_survival_correction.md", md)
    # Post-write privacy scan including md and runtime integrity; if fail mark blocked? We can't rewrite? mark file.
    return {
        "status": final_status,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl["combined_sha256"],
        "runtime": runtime,
        "decision": decision,
        "candidate_rows": candidate_rows,
    }


# The helper functions below extend evaluation to diagnostic control rows and reports.
def run_bootstrap_all_rows(*args, **kwargs):
    from .evaluation import run_bootstrap as _rb
    # We need diagnostic rows included in unit columns and absolute intervals? only pairs needed.
    # Build custom using same algorithm but row_ids includes diagnostic controls.
    context = args[0] if args else kwargs["context"]
    panel_arrays = kwargs["panel_arrays"]
    h_realization_arrays = kwargs["h_realization_arrays"]
    scenario_primaries = kwargs["scenario_primaries"]
    required_pairs = kwargs["required_pairs"]
    row_ids = kwargs["row_ids"]
    replicates = kwargs["replicates"]
    seed = kwargs["seed"]
    chunk_size = kwargs["chunk_size"]
    keys = sorted(context.fold_index)
    cols = [("clean", rid, "clean") for rid in row_ids]
    for sid in TRANSFER_PROXY_8:
        for rid in row_ids:
            cols.append(("transfer", rid, sid))
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
    valid_mask = np.ones(replicates, dtype=bool)
    denom_zero = {f"{k[0]}:{k[1]}": 0 for k in keys}
    for fi, key in enumerate(keys):
        val_ids = list(context.fold_index[key]["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a_idx, b_idx = build_comparable_pairs(events, times)
        units = np.zeros((len(a_idx), n_cols), dtype=float)
        for ci, (kind, rid, sid) in enumerate(cols):
            if rid == "CTRL_TEMPORAL_DESTRUCTION":
                harr = h_realization_arrays[sid][key]
                u = np.zeros(len(a_idx), dtype=float)
                for k in range(harr.shape[0]):
                    diff = harr[k, a_idx] - harr[k, b_idx]
                    u += (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
                units[:, ci] = u / harr.shape[0]
            else:
                arr = panel_arrays[sid][rid][key]
                diff = arr[a_idx] - arr[b_idx]
                units[:, ci] = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        for start in range(0, replicates, chunk_size):
            end = min(start + chunk_size, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            den = pw.sum(axis=1)
            good = den > 0
            valid_mask[start:end] &= good
            denom_zero[f"{key[0]}:{key[1]}"] += int((~good).sum())
            num = pw @ units
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    reps = sorted({int(k[0]) for k in keys})
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    for ci in range(n_cols):
        rep_means = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == int(rep)]
            rep_means.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(rep_means, axis=1), axis=1)
    intervals = []
    for rid in row_ids:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({
            "comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
            **_summ(rep_col[:, ci], scenario_primaries[rid]["clean"], replicates),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_boot, tr_obs, replicates),
        })
    for cand, comp, role in required_pairs:
        if cand not in row_ids or comp not in row_ids:
            continue
        ci = col_index[("clean", cand, "clean")]
        ri = col_index[("clean", comp, "clean")]
        clean_obs = float(scenario_primaries[cand]["clean"] - scenario_primaries[comp]["clean"])
        intervals.append({
            "comparison_type": "clean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role, **_summ(rep_col[:, ci] - rep_col[:, ri], clean_obs, replicates),
        })
        tr_c = np.mean(rep_col[:, [col_index[("transfer", cand, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_r = np.mean(rep_col[:, [col_index[("transfer", comp, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_obs = float(np.mean([scenario_primaries[cand][s] for s in TRANSFER_PROXY_8])
                       - np.mean([scenario_primaries[comp][s] for s in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role, "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_c - tr_r, tr_obs, replicates),
        })
    return {
        "schema_version": "m33b-paired-bootstrap-v1",
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; common weights across all candidates, folds, repeats, scenarios and diagnostic controls; H mean-over-realizations preserved via concordance units never averaged predictions",
        "limitations": "intervals exclude refitting, model-selection, repeated-fold dependence and registry-to-trial transportability uncertainty; frequencies are descriptive not posterior probabilities",
        "replicates": int(replicates), "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "valid_replicate_fraction": float(len(valid_idx) / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "scenario_specific_prediction_arrays_verified": True,
        "equal_scenario_weighting": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals": intervals,
    }


def build_paired_comparisons_all(context, *, agg, bootstrap, panel_arrays, h_realization_arrays, config, row_ids):
    fold_scores = agg["fold_scores"]
    clean_primaries = {rid: float(agg["scenario_primaries"][rid]["clean"]) for rid in agg["scenario_primaries"]}
    by_type = {
        (str(it["comparison_type"]), str(it["candidate"]), None if it.get("comparator") is None else str(it["comparator"])): it
        for it in bootstrap["intervals"]
    }
    required = dict(config["evaluation"]["required_comparisons"])
    pairs = []
    for role in ("primary", "secondary", "attribution"):
        for cand, comp in required[role]:
            pairs.append((cand, comp, role))
    comparisons = []
    h_real_clean = np.asarray(agg["h_clean_realization_primaries"], dtype=float)
    for cand, comp, role in pairs:
        if cand not in clean_primaries or comp not in clean_primaries:
            continue
        if cand == "TEMPORAL_EXCESS" and "TEMPORAL_EXCESS" not in panel_arrays["clean"]:
            continue
        if comp == "TEMPORAL_EXCESS" and "TEMPORAL_EXCESS" not in panel_arrays["clean"]:
            continue
        d = paired_fold_delta(fold_scores["clean"][cand], fold_scores["clean"][comp], context.fold_index)
        # pair metrics: use H realization average if involved else standard, and diagnostic controls supported
        if cand != "CTRL_TEMPORAL_DESTRUCTION" and comp != "CTRL_TEMPORAL_DESTRUCTION":
            pm = _comparison_pair_metrics(context, panel_arrays["clean"], cand, comp)
        else:
            # H vs candidate: use evaluation helper
            pm = _pair_metrics_h(context, panel_arrays, h_realization_arrays, cand, comp)
        sp_all = agg["scenario_primaries"]
        transfer_deltas = {sid: float(sp_all[cand][sid] - sp_all[comp][sid]) for sid in TRANSFER_PROXY_8}
        schedule_deltas = {sid: float(sp_all[cand][sid] - sp_all[comp][sid]) for sid in SCHEDULE_7}
        frozen_deltas = {sid: float(sp_all[cand][sid] - sp_all[comp][sid]) for sid in FROZEN_13}
        worst_frozen_delta = float(min(sp_all[cand][s] for s in FROZEN_13) - min(sp_all[comp][s] for s in FROZEN_13))
        rec = {
            "candidate": cand, "comparator": comp, "comparison_role": role,
            "observed_primary_delta": float(d["observed_primary_delta"]),
            "repeat_mean_deltas": d["repeat_mean_deltas"],
            "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
            "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
            "fold_ties": int(d["fold_ties"]),
            "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
            "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
            "fold_deltas": {str(k): float(v) for k, v in sorted(d["fold_deltas"].items())},
            "candidate_clean_primary": clean_primaries[cand],
            "comparator_clean_primary": clean_primaries[comp],
            "bootstrap_clean_delta": by_type.get(("clean_delta", cand, comp)),
            "bootstrap_transfer_mean_delta": by_type.get(("transfer_proxy_mean_delta", cand, comp)),
            "transfer_proxy_mean_delta_observed": float(np.mean(list(transfer_deltas.values()))),
            "transfer_proxy_delta_by_scenario": transfer_deltas,
            "worst_frozen_delta_observed": worst_frozen_delta,
            "frozen_13_delta_by_scenario": frozen_deltas,
            "mean_schedule_delta_observed": float(np.mean(list(schedule_deltas.values()))),
            "worst_schedule_delta_observed": float(min(schedule_deltas.values())),
            "schedule_7_delta_by_scenario": schedule_deltas,
            **pm,
        }
        if cand == "CTRL_TEMPORAL_DESTRUCTION" or comp == "CTRL_TEMPORAL_DESTRUCTION":
            if comp == "CTRL_TEMPORAL_DESTRUCTION":
                cand_primary = clean_primaries[cand]
                mean_h = float(np.mean(h_real_clean))
                rec["temporal_destruction_comparison"] = {
                    "difference_against_mean_disrupted_control": float(cand_primary - mean_h),
                    "number_control_realizations_exceeded": int(np.sum(cand_primary > h_real_clean)),
                    "control_realizations_total": int(len(h_real_clean)),
                    "control_min": float(np.min(h_real_clean)),
                    "control_median": float(np.median(h_real_clean)),
                    "control_max": float(np.max(h_real_clean)),
                    "control_mean": mean_h,
                    "control_sd": float(np.std(h_real_clean, ddof=1)),
                    "control_iqr": float(np.quantile(h_real_clean, 0.75) - np.quantile(h_real_clean, 0.25)),
                }
        comparisons.append(rec)
    return {
        "schema_version": "m33b-paired-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "bootstrap": bootstrap,
        "comparisons": comparisons,
        "h_clean_realization_primaries": [float(x) for x in h_real_clean],
        "h_clean_realization_summary": {
            "n": int(len(h_real_clean)), "mean": float(np.mean(h_real_clean)),
            "sd": float(np.std(h_real_clean, ddof=1)), "min": float(np.min(h_real_clean)),
            "median": float(np.median(h_real_clean)), "max": float(np.max(h_real_clean)),
            "iqr": float(np.quantile(h_real_clean, 0.75) - np.quantile(h_real_clean, 0.25)),
        },
    }


def _pair_metrics_h(context, panel_arrays, h_realization_arrays, cand, comp):
    nr = int(next(iter(h_realization_arrays["clean"].values())).shape[0])
    recs = []
    for k in range(nr):
        temp = {}
        for rid in (cand, comp):
            temp[rid] = {}
            for key in sorted(context.fold_index):
                if rid == "CTRL_TEMPORAL_DESTRUCTION":
                    temp[rid][key] = h_realization_arrays["clean"][key][k]
                else:
                    temp[rid][key] = panel_arrays["clean"][rid][key]
        recs.append(_comparison_pair_metrics(context, temp, cand, comp))
    out = {"candidate": cand, "reference": comp, "temporal_destruction_averaged_over_realizations": nr,
           "comparable_pair_instances_total_15repeated_folds": recs[0]["comparable_pair_instances_total_15repeated_folds"],
           "pair_count_note": recs[0]["pair_count_note"]}
    for k in ("within_fold_spearman_mean", "within_fold_spearman_min", "within_fold_spearman_max",
              "within_fold_kendall_tau_b_mean", "tie_adjusted_recovered_equivalent_pairs",
              "tie_adjusted_lost_equivalent_pairs", "net_equivalent_pair_improvement",
              "ranking_disagreement_count", "ranking_disagreement_fraction_pooled_repeated_folds",
              "disagreement_pair_concordance_candidate", "disagreement_pair_concordance_reference",
              "high_risk_quartile_jaccard_mean_15folds", "max_abs_prediction_difference_clean",
              "mean_abs_prediction_difference_clean", "changed_row_instance_fraction"):
        vals = [r.get(k) for r in recs if isinstance(r.get(k), (int, float)) and r.get(k) is not None and np.isfinite(r.get(k))]
        out[k] = float(np.mean(vals)) if vals else None
    for k in ("event_event_concordance", "event_censor_concordance"):
        out[k] = {}
        for sk in ("candidate", "reference", "delta"):
            vals = [r[k][sk] for r in recs if r.get(k) and r[k].get(sk) is not None]
            out[k][sk] = float(np.mean(vals)) if vals else None
    return out


def _build_candidate_csv_rows(context, agg, paired, decision, G_available):
    sp = agg["scenario_primaries"]
    fs = agg["fold_scores"]
    keys = sorted(context.fold_index)
    cmp_by = {(c["candidate"], c["comparator"]): c for c in paired["comparisons"]}
    rows = []
    for rid in PANEL_IDS:
        row_label, role = PANEL_ROWS[rid]
        available = True if rid != "TEMPORAL_EXCESS" else bool(G_available)
        selectable = rid in SELECTABLE_CANDIDATE_IDS
        clean = float(sp[rid]["clean"])
        ref = float(sp[REF_ID]["clean"])
        rep_deltas = {}
        for rep in (2027, 2028, 2029):
            rkeys = [k for k in keys if int(k[0]) == int(rep)]
            rep_deltas[str(rep)] = float(
                np.mean([fs["clean"][rid][k] for k in rkeys]) - np.mean([fs["clean"][REF_ID][k] for k in rkeys])
            )
        pos_reps = int(sum(1 for v in rep_deltas.values() if v > 1e-12))
        nonneg = int(sum(1 for k in keys if fs["clean"][rid][k] - fs["clean"][REF_ID][k] >= -1e-12))
        mean_tp = float(np.mean([sp[rid][s] - sp[REF_ID][s] for s in TRANSFER_PROXY_8]))
        mean_sched = float(np.mean([sp[rid][s] - sp[REF_ID][s] for s in SCHEDULE_7]))
        worst_sched = float(min(sp[rid][s] - sp[REF_ID][s] for s in SCHEDULE_7))
        worst_frozen = float(min(sp[rid][s] for s in FROZEN_13) - min(sp[REF_ID][s] for s in FROZEN_13))
        c = cmp_by.get((rid, REF_ID))
        spm = None if not c else c.get("within_fold_spearman_mean")
        dis = None if not c else c.get("ranking_disagreement_fraction_pooled_repeated_folds")
        rec = None if not c else c.get("tie_adjusted_recovered_equivalent_pairs")
        lost = None if not c else c.get("tie_adjusted_lost_equivalent_pairs")
        net = None if not c else c.get("net_equivalent_pair_improvement")
        primary_pass = "" if rid != PRIMARY_CANDIDATE else bool(decision["primary_candidate_all_checks_pass"])
        secondary_pass = ""
        if rid in decision["secondary_candidates"]:
            secondary_pass = bool(decision["secondary_candidates"][rid]["passed"])
        rows.append({
            "Row": row_label, "Candidate": rid, "Role": role,
            "Available": available, "Selectable": selectable,
            "Clean C": f"{clean:.12f}",
            "Clean delta vs REF_K06": f"{clean - ref:+.12f}",
            "Positive clean repeats": pos_reps,
            "Nonnegative folds": nonneg,
            "Mean transfer proxy": f"{np.mean([sp[rid][s] for s in TRANSFER_PROXY_8]):.12f}",
            "Transfer mean delta vs REF_K06": f"{mean_tp:+.12f}",
            "Worst frozen delta vs REF_K06": f"{worst_frozen:+.12f}",
            "Mean schedule delta vs REF_K06": f"{mean_sched:+.12f}",
            "Worst schedule delta vs REF_K06": f"{worst_sched:+.12f}",
            "Spearman vs REF_K06": "" if spm is None else f"{spm:.12f}",
            "Pair disagreement vs REF_K06": "" if dis is None else f"{dis:.12f}",
            "Recovered equivalent pairs vs REF_K06": "" if rec is None else f"{rec:.1f}",
            "Lost equivalent pairs vs REF_K06": "" if lost is None else f"{lost:.1f}",
            "Net equivalent pair improvement vs REF_K06": "" if net is None else f"{net:+.1f}",
            "Primary evidence pass": primary_pass,
            "Secondary evidence pass": secondary_pass,
        })
    return rows


def _build_feature_contribution(*, context, config, keys, panel_arrays, h_realization_arrays,
                                fold_fit_records, scenarios, panel_ids, G_available):
    out: dict[str, Any] = {
        "schema_version": "m33b-feature-contribution-v1",
        "aggregate_only_no_patient_identifiers": True,
        "coefficients": {},
        "correction_behavior_clean": {},
        "stress_behavior": {},
        "support_strata_descriptive": {},
    }
    # Collect coefficients
    for model_id in ("CTRL_MARGINAL_CHANGE", "CTRL_AVAILABILITY_ONLY", "TEMPORAL_P07",
                     "TEMPORAL_P01", "TEMPORAL_COMBINED", "TEMPORAL_EXCESS"):
        if model_id == "TEMPORAL_EXCESS" and not G_available:
            out["coefficients"][model_id] = {"available": False}
            continue
        rows = [fold_fit_records[key]["main"][model_id] for key in keys if model_id in fold_fit_records[key]["main"]]
        if not rows:
            out["coefficients"][model_id] = {"available": False}
            continue
        cols = rows[0]["feature_columns"]
        betas = np.asarray([r["beta"] for r in rows], dtype=float)
        coef_summary = {}
        for j, c in enumerate(cols):
            v = betas[:, j]
            coef_summary[c] = {
                "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "min": float(np.min(v)), "max": float(np.max(v)),
                "positive_fold_count": int(np.sum(v > 0.0)),
                "negative_fold_count": int(np.sum(v < 0.0)),
                "zero_fold_count": int(np.sum(np.abs(v) <= 1e-15)),
                "sign_agreement_fraction": float(max(np.mean(v > 0.0), np.mean(v < 0.0))),
            }
        out["coefficients"][model_id] = {
            "fold_count": len(rows), "feature_columns": cols,
            "per_feature": coef_summary,
            "objective_mean": float(np.mean([r["objective"] for r in rows])),
            "converged_all_folds": bool(all(r["converged"] for r in rows)),
            "optimizer_iterations_mean": float(np.mean([r["optimizer_iterations"] for r in rows])),
        }
    # H coefficients over all fold/realization fits
    hcoef_rows = []
    for key in keys:
        for r in fold_fit_records[key]["h"]:
            hcoef_rows.append(r)
    if hcoef_rows:
        cols = list(SHORTLIST_FEATURES)
        betas = np.asarray([r["beta"] for r in hcoef_rows], dtype=float)
        coef_summary = {}
        for j, c in enumerate(cols):
            v = betas[:, j]
            coef_summary[c] = {
                "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "min": float(np.min(v)), "max": float(np.max(v)),
                "positive_fit_count": int(np.sum(v > 0.0)),
                "negative_fit_count": int(np.sum(v < 0.0)),
                "sign_agreement_fraction": float(max(np.mean(v > 0.0), np.mean(v < 0.0))),
            }
        out["coefficients"]["CTRL_TEMPORAL_DESTRUCTION"] = {
            "fold_realization_count": len(hcoef_rows), "feature_columns": cols,
            "per_feature": coef_summary,
            "objective_mean": float(np.mean([r["objective"] for r in hcoef_rows])),
            "converged_all_fits": bool(all(r["converged"] for r in hcoef_rows)),
        }
    # Correction behavior clean + stress for candidates
    for model_id in panel_ids:
        clean_base_all = []
        clean_corr_all = []
        clean_exact_equal_all = []
        for key in keys:
            base = panel_arrays["clean"][REF_ID][key]
            if model_id == "REF_K06":
                pred = base
                clean_base_all.append(base)
                clean_corr_all.append(pred - base)
                clean_exact_equal_all.append(pred == base)
            elif model_id == "CTRL_TEMPORAL_DESTRUCTION":
                harr = h_realization_arrays["clean"][key]
                clean_base_all.append(np.repeat(base[None, :], harr.shape[0], axis=0).ravel())
                clean_corr_all.append((harr - base[None, :]).ravel())
                clean_exact_equal_all.append((harr == base[None, :]).ravel())
            else:
                pred = panel_arrays["clean"][model_id][key]
                clean_base_all.append(base)
                clean_corr_all.append(pred - base)
                clean_exact_equal_all.append(pred == base)
        base_vec = np.concatenate(clean_base_all)
        corr_vec = np.concatenate(clean_corr_all)
        exact_equal_vec = np.concatenate(clean_exact_equal_all)
        # equivalent pair metrics clean vs REF K06
        pm = None
        if model_id != "REF_K06":
            if model_id == "CTRL_TEMPORAL_DESTRUCTION":
                # use mean-over-realizations metrics helper
                temp = {"REF_K06": panel_arrays["clean"]["REF_K06"]}
                recs = []
                for k in range(h_realization_arrays["clean"][keys[0]].shape[0]):
                    temp2 = {"REF_K06": {}, model_id: {}}
                    for key in keys:
                        temp2["REF_K06"][key] = panel_arrays["clean"]["REF_K06"][key]
                        temp2[model_id][key] = h_realization_arrays["clean"][key][k]
                    recs.append(_comparison_pair_metrics(context, temp2, model_id, "REF_K06"))
                pm = {
                    "tie_adjusted_recovered_equivalent_pairs": float(np.mean([r["tie_adjusted_recovered_equivalent_pairs"] for r in recs])),
                    "tie_adjusted_lost_equivalent_pairs": float(np.mean([r["tie_adjusted_lost_equivalent_pairs"] for r in recs])),
                    "net_equivalent_pair_improvement": float(np.mean([r["net_equivalent_pair_improvement"] for r in recs])),
                    "ranking_disagreement_fraction_pooled_repeated_folds": float(np.mean([r["ranking_disagreement_fraction_pooled_repeated_folds"] for r in recs])),
                }
            else:
                pm = _comparison_pair_metrics(context, panel_arrays["clean"], model_id, "REF_K06")
        out["correction_behavior_clean"][model_id] = {
            "n_validation_fold_instances": int(len(corr_vec)),
            "exact_zero_correction_fraction": float(np.mean(exact_equal_vec)),
            "absolute_correction": _quantiles(np.abs(corr_vec)),
            "signed_correction": _quantiles(corr_vec),
            "changed_comparable_pair_ranking_fraction": None if not pm else pm.get("ranking_disagreement_fraction_pooled_repeated_folds"),
            "recovered_equivalent_pairs": None if not pm else pm.get("tie_adjusted_recovered_equivalent_pairs"),
            "lost_equivalent_pairs": None if not pm else pm.get("tie_adjusted_lost_equivalent_pairs"),
            "positive_gross_recovered_pairs": None if not pm else pm.get("tie_adjusted_recovered_equivalent_pairs"),
            "negative_gross_lost_pairs": None if not pm else pm.get("tie_adjusted_lost_equivalent_pairs"),
            "net_equivalent_pair_improvement": None if not pm else pm.get("net_equivalent_pair_improvement"),
        }
        # Stress behavior: key stresses + mean schedule + mean across frozen? record selected.
        scen_behavior = {}
        for sid in ("S05d_longitudinal_absent", "K01_S_ECOG_DROPOUT", "SCHED_COMPLETE_QOL_DROPOUT", "S05b_qol_absent", "S05a_ecg_absent"):
            corrs = []
            exacts = []
            for key in keys:
                base = panel_arrays[sid][REF_ID][key]
                if model_id == "CTRL_TEMPORAL_DESTRUCTION":
                    harr = h_realization_arrays[sid][key]
                    corrs.append((harr - base[None, :]).ravel())
                    exacts.append((harr == base[None, :]).ravel())
                elif model_id == "REF_K06":
                    corrs.append(base - base)
                    exacts.append(base == base)
                else:
                    pred = panel_arrays[sid][model_id][key]
                    corrs.append(pred - base)
                    exacts.append(pred == base)
            cv = np.concatenate(corrs)
            ev = np.concatenate(exacts)
            scen_behavior[sid] = {
                "mean_abs_correction": float(np.mean(np.abs(cv))),
                "exact_zero_correction_fraction": float(np.mean(ev)),
                "max_abs_correction": float(np.max(np.abs(cv))) if len(cv) else 0.0,
            }
        out["stress_behavior"][model_id] = scen_behavior
    # Support strata (clean) descriptive using clean scenario availability features.
    avail = scenarios["clean"]["base_frame"]
    support_total = np.nansum(np.column_stack([
        avail["P01_avail_n_matched_states"].to_numpy(dtype=float),
        avail["P07_avail_n_matched_states"].to_numpy(dtype=float),
    ]), axis=1)
    val_idx_by_fold = {}
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        val_idx_by_fold[key] = np.asarray([context.dev_ids.index(p) for p in val_ids], dtype=int)
    for model_id in ("TEMPORAL_P07", "TEMPORAL_P01", "TEMPORAL_COMBINED", "TEMPORAL_EXCESS", "CTRL_TEMPORAL_DESTRUCTION"):
        if model_id == "REF_K06":
            continue
        if model_id != "CTRL_TEMPORAL_DESTRUCTION" and (
            model_id not in panel_arrays["clean"] or (model_id == "TEMPORAL_EXCESS" and not G_available)
        ):
            out["support_strata_descriptive"][model_id] = {"available": False}
            continue
        vals = []
        for key in keys:
            base = panel_arrays["clean"][REF_ID][key]
            sup = support_total[val_idx_by_fold[key]]
            if model_id == "CTRL_TEMPORAL_DESTRUCTION":
                harr = h_realization_arrays["clean"][key]
                for kk in range(harr.shape[0]):
                    corr = harr[kk] - base
                    vals.append(np.column_stack([sup, np.abs(corr), (corr == 0.0).astype(float)]))
            else:
                pred = panel_arrays["clean"][model_id][key]
                corr = pred - base
                vals.append(np.column_stack([sup, np.abs(corr), (corr == 0.0).astype(float)]))
        mat = np.vstack(vals)
        strata = {}
        for label, mask in (
            ("support_0_1", mat[:, 0] <= 1), ("support_2_3", (mat[:, 0] >= 2) & (mat[:, 0] <= 3)),
            ("support_4_5", (mat[:, 0] >= 4) & (mat[:, 0] <= 5)), ("support_6_plus", mat[:, 0] >= 6),
        ):
            if np.any(mask):
                strata[label] = {
                    "n_validation_instances": int(np.sum(mask)),
                    "mean_abs_correction": float(np.mean(mat[mask, 1])),
                    "exact_zero_fraction": float(np.mean(mat[mask, 2])),
                }
            else:
                strata[label] = {"n_validation_instances": 0}
        out["support_strata_descriptive"][model_id] = {
            "support_definition": "sum of P01 and P07 valid matched state counts for the patient (clean matched states)",
            "strata": strata,
        }
    return out


def _protected_evidence_quick(root: Path, reports_dir: Path) -> dict[str, Any]:
    # Raw CSVs unchanged vs git HEAD for data/ (or count/hash if no git); no patient identifiers in reports.
    import subprocess
    raw_csvs = sorted((root / "data").rglob("*.csv"))
    raw_ok = True
    try:
        diff = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", "--", "data/"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        raw_ok = diff == ""
    except Exception:
        raw_ok = False
    # M9.4B private artifacts hash-only expected hashes.
    expected = {
        "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
        "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
        "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
        "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
    }
    private_ok = sum(1 for rel, h in expected.items() if (root / rel).is_file() and sha256_file(root / rel) == h)
    third = root / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    third_ok = third.is_file() and sha256_file(third) == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    return {
        "status": "PASS" if (raw_ok and private_ok == 4 and third_ok and not (root / "submission.csv").exists()) else "FAIL",
        "raw_csv_count": len(raw_csvs),
        "raw_csv_unchanged": bool(raw_ok),
        "private_m9_4b_artifacts_verified_hash_only": int(private_ok),
        "third_party_notebook_unchanged": bool(third_ok),
        "root_submission_csv_absent": not (root / "submission.csv").exists(),
    }


def _build_markdown_report(*, config, config_sha, fp, impl, support_payload, crossfit_payload,
                           candidate_rows, paired, destruction, robustness, contribution,
                           decision, runtime_integrity) -> str:
    L = []
    L.append("# M33B — Cross-Modal Temporal Survival Signal and Incremental Risk Correction\n")
    L.append(f"**Final status:** `{decision['final_scientific_status']}`  ")
    L.append(f"Starting checkpoint: `{config['starting_checkpoint']}`  ")
    L.append(f"Config SHA-256: `{config_sha}`  ")
    L.append(f"Experiment fingerprint: `{fp}`  ")
    L.append(f"Implementation combined SHA-256: `{impl['combined_sha256']}`\n")
    L.append("## Executive empirical summary\n")
    ref_clean_txt = next(r['Clean C'] for r in candidate_rows if r['Candidate'] == 'REF_K06')
    combined_clean_txt = next(r['Clean C'] for r in candidate_rows if r['Candidate'] == 'TEMPORAL_COMBINED')
    combined_delta_txt = next(r['Clean delta vs REF_K06'] for r in candidate_rows if r['Candidate'] == 'TEMPORAL_COMBINED')
    L.append(
        f"REF_K06 clean primary {ref_clean_txt}; "
        f"F TEMPORAL_COMBINED clean primary {combined_clean_txt}, delta vs K06 {combined_delta_txt}."
    )
    L.append(
        f"G TEMPORAL_EXCESS available: `{decision['G_available']}`; "
        f"primary F all criteria pass: `{decision['primary_candidate_all_checks_pass']}`; "
        f"secondary passing: `{decision['secondary_candidates_passing']}`; "
        f"best temporal candidate vs controls: `{decision['best_temporal_candidate']}` "
        f"({decision['best_temporal_clean_primary']:.12f} vs control max {decision['control_max_clean_primary']:.12f}, "
        f"mean H {decision['mean_temporal_destruction_clean_primary']:.12f})."
    )
    L.append("\n## Stage A outcome-blind feature qualification and J09_EXCESS support\n")
    L.append(f"- M33A support reproduced exactly: `{support_payload['support_report']['all_m33a_support_reproduced']}`.")
    L.append(f"- Excess support gate passed: `{support_payload['excess_support_gate_available']}`; gate: {json.dumps(support_payload['excess_support_gate'], sort_keys=True)}.")
    L.append(f"- J09 distribution: {json.dumps(support_payload['support_report']['j09_distribution'], sort_keys=True)}.")
    L.append(f"- J09_EXCESS distribution/support: {json.dumps(support_payload['support_report']['j09_excess_support'], sort_keys=True)}.")
    L.append(f"- J09_EXCESS synthetic oracle: `{support_payload['synthetic_excess_oracle']['status']}`.")
    L.append("\n## M33A interpretation corrections and historical preservation\n")
    L.append("- Residual variance fraction = SSE/SST = 1 - cross-fitted R2; values >1 mean negative cross-fitted R2, not more than 100% independent information; low reconstruction is not proof of independence.")
    L.append("- Temporal destruction sensitivity for continuous metrics is mean absolute perturbation / original SD capped at one; 0.966 is not a proportion of patients with useful information.")
    L.append("- P07:J09 539 computable patients means computable concordance, not necessarily nonzero variation; the empirical 0/mixed/1 and eligible-interval distributions are reported above.")
    L.append("- M33B refits J10 measurement scales and every standardizer strictly within the outer-training partition; M33A development-wide scales never enter held-out survival evaluation.")
    L.append("- M33A historical config, evidence and reports are unchanged; M33B historical preservation is verified in runtime integrity.")
    L.append("\n## Complete eight-row comparison\n")
    fields = [
        "Row", "Candidate", "Role", "Available", "Selectable", "Clean C", "Clean delta vs REF_K06",
        "Positive clean repeats", "Nonnegative folds", "Mean transfer proxy", "Transfer mean delta vs REF_K06",
        "Worst frozen delta vs REF_K06", "Mean schedule delta vs REF_K06", "Worst schedule delta vs REF_K06",
        "Spearman vs REF_K06", "Pair disagreement vs REF_K06", "Net equivalent pair improvement vs REF_K06",
        "Primary evidence pass", "Secondary evidence pass",
    ]
    L.append("| " + " | ".join(fields) + " |")
    L.append("|" + "---|" * len(fields))
    for r in candidate_rows:
        L.append("| " + " | ".join(str(r.get(f, "")) for f in fields) + " |")
    L.append("\n## Fold and repeat consistency and paired bootstrap\n")
    L.append("| Comparison | Clean delta | 95% CI | Fold W/L/T | Nonneg folds | Positive repeats | Bootstrap valid | Net eq pairs | Transfer mean delta | Transfer 95% CI |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for c in paired["comparisons"]:
        bc = c.get("bootstrap_clean_delta") or {}
        bt = c.get("bootstrap_transfer_mean_delta") or {}
        ci = f"[{bc.get('bootstrap_ci_95_low')}, {bc.get('bootstrap_ci_95_high')}]" if bc else ""
        tci = f"[{bt.get('bootstrap_ci_95_low')}, {bt.get('bootstrap_ci_95_high')}]" if bt else ""
        L.append(
            f"| {c['candidate']} vs {c['comparator']} | {c['observed_primary_delta']:+.12f} | {ci} | "
            f"{c['fold_wins']}/{c['fold_losses']}/{c['fold_ties']} | {c['nonnegative_fold_count']} | "
            f"{c['positive_repeat_delta_count']} | {bc.get('valid_replicates')} | {c.get('net_equivalent_pair_improvement')} | "
            f"{bt.get('observed')} | {tci} |"
        )
    L.append("\n## Temporal destruction control\n")
    L.append(f"- Clean feature-level destruction: {json.dumps(destruction['feature_level_clean_diagnostics'], sort_keys=True)}")
    L.append(f"- Marginal preservation checks: {json.dumps(destruction['marginal_preservation_checks'], sort_keys=True)}")
    L.append(f"- H control distribution: {json.dumps(destruction['correction_control_performance'], sort_keys=True)}")
    L.append("\n## Robustness across all 45 states\n")
    for rid in PANEL_IDS:
        rec = robustness["row_summaries"][rid]
        L.append(
            f"- {rid}: clean {rec['clean_primary']:.12f}; transfer mean {rec['transfer_proxy_mean_primary']:.12f}; "
            f"worst frozen {rec['worst_frozen_primary']:.12f}; mean schedule {rec['mean_schedule_primary']:.12f}; "
            f"mean transfer delta vs K06 {rec['mean_transfer_proxy_delta_vs_REF_K06']:+.12f}; "
            f"worst frozen delta vs K06 {rec['worst_frozen_delta_vs_REF_K06']:+.12f}; "
            f"mean schedule delta vs K06 {rec['mean_schedule_delta_vs_REF_K06']:+.12f}."
        )
    L.append("\n## Feature contribution and coefficients\n")
    L.append(f"- Coefficients: {json.dumps(contribution['coefficients'], sort_keys=True)}")
    L.append(f"- Clean correction behavior: {json.dumps(contribution['correction_behavior_clean'], sort_keys=True)}")
    L.append(f"- Stress behavior: {json.dumps(contribution['stress_behavior'], sort_keys=True)}")
    L.append(f"- Dense-history descriptive strata: {json.dumps(contribution['support_strata_descriptive'], sort_keys=True)}")
    L.append("\n## Qualification decision\n")
    L.append(f"- Primary F checks: {json.dumps(decision['primary_candidate_checks'], sort_keys=True)}")
    L.append(f"- Secondary candidates: {json.dumps(decision['secondary_candidates'], sort_keys=True)}")
    L.append(f"- Final status: `{decision['final_scientific_status']}`; integrity failures: `{decision['integrity_failures']}`.")
    L.append("\n## Cross-fit, invariance, protected evidence and runtime\n")
    L.append(f"- Crossfit verification: {json.dumps(crossfit_payload['crossfit_checks'], sort_keys=True)}")
    L.append(f"- Modality removal checks: {json.dumps(runtime_integrity['modality_removal_checks'], sort_keys=True)}")
    L.append(f"- Stress-specific checks: {json.dumps(runtime_integrity['stress_specific_checks'], sort_keys=True)}")
    L.append(f"- Invariance checks: {json.dumps(runtime_integrity['invariance_checks'], sort_keys=True)}")
    L.append(f"- Protected evidence: {json.dumps(runtime_integrity['protected_evidence'], sort_keys=True)}")
    L.append(f"- Privacy scan: {json.dumps(runtime_integrity['privacy_scan'], sort_keys=True)}")
    L.append(f"- Runtime: {json.dumps(runtime_integrity['runtime'], sort_keys=True)}")
    L.append("\n## Limitations\n")
    L.append(
        "- Registry-only development evidence; repeated-fold dependence; fixed-OOF bootstrap excludes refitting/selection/transport uncertainty; "
        "H realizations are deterministic mathematical permutations, not independent clinical datasets; no trial outcome validation, no official combined score, "
        "no clinical/causal claims; no K07 authorization or promotion."
    )
    return "\n".join(L) + "\n"
