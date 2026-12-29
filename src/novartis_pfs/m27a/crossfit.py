"""Cross-fitting, sample-splitting and nested validation geometry for M27A.

All preprocessing and baseline model fitting are performed on the specified
training partition only. No real patient data are loaded.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata

from .config import seed_for
from .cox import (
    CoxError,
    cox_ll_grad_info,
    fit_cox,
    harrell_c,
)
from .information import (
    heldout_ll_contributions,
    method_b_pooled_crossfitted_lrt,
    method_d_sample_split_test,
)
from .simulation import (
    apply_train_only_block_preprocessor,
    fit_train_only_block_preprocessor,
)


def _stream(cfg: dict[str, Any], name: str) -> int:
    return int(cfg["random_seeds"]["streams"][name])


def stratified_folds(
    event: np.ndarray,
    n_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic event-stratified fold assignment; returns (train, validation)."""
    e = np.asarray(event, dtype=np.int8).reshape(-1)
    n = e.size
    if n_folds < 2 or n_folds > n:
        raise ValueError("invalid n_folds")
    rng = np.random.default_rng(int(seed))
    fold_of = np.empty(n, dtype=np.int16)
    for cls in (0, 1):
        idx = np.flatnonzero(e == cls)
        if idx.size == 0:
            continue
        perm = rng.permutation(idx)
        fold_of[perm] = np.arange(perm.size, dtype=np.int16) % n_folds
    folds = []
    all_idx = np.arange(n)
    for k in range(n_folds):
        val = all_idx[fold_of == k]
        train = all_idx[fold_of != k]
        if val.size == 0 or train.size == 0:
            raise ValueError("empty fold generated")
        folds.append((train, val))
    return folds


def _fit_baseline_and_predict(
    time: np.ndarray,
    event: np.ndarray,
    B: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit baseline Cox model on training rows only and predict held-out rows."""
    fit = fit_cox(time[train_idx], event[train_idx], B[train_idx])
    if not fit.converged or fit.beta_full is None:
        raise CoxError(f"baseline model did not converge: {fit.status}")
    scores = B[test_idx] @ fit.beta_full
    return scores, {
        "status": fit.status,
        "loglik_train": fit.loglik,
        "effective_rank": fit.effective_rank,
        "iterations": fit.iterations,
        "beta_full": [float(x) for x in fit.beta_full],
    }


def fit_baseline_predict_heldout(
    time: np.ndarray,
    event: np.ndarray,
    B: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    return _fit_baseline_and_predict(time, event, B, train_idx, test_idx)


def _probit_rank_fold(scores: np.ndarray) -> np.ndarray:
    ranks = rankdata(scores, method="average")
    n = scores.size
    probs = (ranks - 0.5) / n
    probs = np.clip(probs, 1e-9, 1.0 - 1e-9)
    return norm.ppf(probs)


def method_b_pooled_scores(
    cfg: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    """Build repeated out-of-fold baseline scores and averaged probit-rank score."""
    time = np.asarray(dataset["time"], dtype=np.float64)
    event = np.asarray(dataset["event"], dtype=np.int8)
    B = dataset.get("baseline_features")
    if B is None:
        raise ValueError("Method B requires synthetic baseline_features")
    B = np.asarray(B, dtype=np.float64)
    rep_seeds = list(cfg["crossfit_geometry"]["method_B_repeat_seeds"])
    n = time.size
    repeat_scores = []
    fold_details = []
    for rep_seed in rep_seeds:
        folds = stratified_folds(
            event,
            int(cfg["crossfit_geometry"]["method_B_outer_folds"]),
            seed_for(_stream(cfg, "fold_construction"), "outer", int(rep_seed)),
        )
        oof = np.full(n, np.nan, dtype=np.float64)
        for fold_idx, (tr, va) in enumerate(folds):
            pred, detail = _fit_baseline_and_predict(time, event, B, tr, va)
            oof[va] = _probit_rank_fold(pred)
            fold_details.append(
                {
                    "repeat_seed": int(rep_seed),
                    "fold": int(fold_idx),
                    "n_train": int(tr.size),
                    "n_validation": int(va.size),
                    "events_train": int(np.sum(event[tr])),
                    "events_validation": int(np.sum(event[va])),
                    "baseline_status": detail["status"],
                    "baseline_rank": detail["effective_rank"],
                }
            )
        if not np.all(np.isfinite(oof)):
            raise CoxError("Method B OOF score construction incomplete")
        repeat_scores.append(oof)
    stacked = np.vstack(repeat_scores)
    pooled = np.mean(stacked, axis=0)
    return {
        "pooled_score": pooled,
        "repeat_scores": stacked,
        "n_repeats": int(stacked.shape[0]),
        "fold_details": fold_details,
        "all_folds_complete": len(fold_details) == len(rep_seeds) * int(cfg["crossfit_geometry"]["method_B_outer_folds"]),
    }


def method_b_replicate(
    cfg: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    scores = method_b_pooled_scores(cfg, dataset)
    Z = dataset["Z_observed"]
    if np.any(~np.isfinite(Z)):
        # Method B diagnostic uses the same outcome-free fixed-median oracle transform
        # in synthetic missingness scenarios; complete-case Method B is not the target.
        from .simulation import oracle_preprocess_with_indicators

        Z, _ = oracle_preprocess_with_indicators(Z, dataset["missing_mask"], fixed_median=0.0, include_indicators=True)
    out = method_b_pooled_crossfitted_lrt(
        dataset["time"], dataset["event"], scores["pooled_score"], Z
    )
    out["all_crossfit_folds_complete"] = bool(scores["all_folds_complete"])
    return out


def sample_split_indices(
    cfg: dict[str, Any],
    event: np.ndarray,
    scenario_id: str,
    replicate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic outcome-stratified 50/50 train/test split."""
    frac = float(cfg["crossfit_geometry"]["method_D_train_fraction"])
    e = np.asarray(event, dtype=np.int8).reshape(-1)
    n = e.size
    rng = np.random.default_rng(
        seed_for(_stream(cfg, "sample_split"), scenario_id, replicate)
    )
    train_parts = []
    test_parts = []
    for cls in (0, 1):
        idx = np.flatnonzero(e == cls)
        perm = rng.permutation(idx)
        n_train = int(round(frac * perm.size))
        n_train = max(1, min(perm.size - 1, n_train)) if perm.size > 1 else perm.size
        train_parts.append(perm[:n_train])
        test_parts.append(perm[n_train:])
    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.array([], dtype=int)
    test_idx = np.sort(np.concatenate(test_parts)) if test_parts else np.array([], dtype=int)
    if train_idx.size == 0 or test_idx.size == 0:
        raise CoxError("sample split produced empty partition")
    return train_idx, test_idx


def method_d_replicate(
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    *,
    scenario: dict[str, Any] | None = None,
    precomputed_split: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Predeclared sample-split nested Cox test with training-only nuisance fitting."""
    scenario = scenario or {}
    scenario_id = str(dataset.get("scenario_id", scenario.get("id", "unnamed")))
    replicate = int(dataset.get("replicate", 0))
    time = np.asarray(dataset["time"], dtype=np.float64)
    event = np.asarray(dataset["event"], dtype=np.int8)
    B = dataset.get("baseline_features")
    if B is None:
        # Use true baseline score as an already-fixed baseline score for Method D
        # diagnostics outside N3 estimated-baseline simulations.
        B = np.asarray(dataset["S_true"], dtype=np.float64).reshape(-1, 1)
        baseline_mode = "fixed_true_score_no_estimation"
    else:
        B = np.asarray(B, dtype=np.float64)
        baseline_mode = "estimated_training_only_cox"
    baseline_cols = scenario.get("baseline_feature_columns")
    if baseline_cols is not None:
        B = B[:, [int(i) for i in baseline_cols]]
    if precomputed_split is None:
        train_idx, test_idx = sample_split_indices(cfg, event, scenario_id, replicate)
    else:
        train_idx, test_idx = precomputed_split
    # Training-only baseline model and block preprocessing.
    s_test, base_detail = _fit_baseline_and_predict(time, event, B, train_idx, test_idx)
    Z = np.asarray(dataset["Z_observed"], dtype=np.float64)
    prep = fit_train_only_block_preprocessor(Z[train_idx], add_indicators=True)
    Z_test = apply_train_only_block_preprocessor(prep, Z[test_idx])
    result = method_d_sample_split_test(
        time[test_idx],
        event[test_idx],
        s_test,
        Z_test,
    )
    result.update(
        {
            "baseline_mode": baseline_mode,
            "baseline_detail": base_detail,
            "preprocessor_fit_rows": prep["fit_rows"],
            "preprocessor_fit_columns": prep["fit_columns"],
            "preprocessor_indicator_columns": prep["indicator_columns"],
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "events_train": int(np.sum(event[train_idx])),
            "events_test": int(np.sum(event[test_idx])),
            "training_only_isolation": True,
        }
    )
    return result


def method_c_replicate(
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    *,
    scenario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict nested cross-fitting geometry: 3 repeats x 5 outer x 3 inner folds."""
    scenario = scenario or {}
    time = np.asarray(dataset["time"], dtype=np.float64)
    event = np.asarray(dataset["event"], dtype=np.int8)
    B = dataset.get("baseline_features")
    if B is None:
        raise ValueError("Method C requires synthetic baseline_features")
    B = np.asarray(B, dtype=np.float64)
    Z_obs = np.asarray(dataset["Z_observed"], dtype=np.float64)
    n = time.size
    rep_seeds = list(cfg["crossfit_geometry"]["method_C_repeat_seeds"])
    n_outer = int(cfg["crossfit_geometry"]["method_C_outer_folds"])
    n_inner = int(cfg["crossfit_geometry"]["method_C_inner_folds"])
    inner_seed_offset = int(cfg["crossfit_geometry"].get("method_C_inner_seed_offset", 1000))
    fold_records = []
    failures = []
    for rep_seed in rep_seeds:
        outer_folds = stratified_folds(
            event,
            n_outer,
            seed_for(_stream(cfg, "fold_construction"), "outer", int(rep_seed)),
        )
        for outer_idx, (tr, va) in enumerate(outer_folds):
            try:
                # Inner cross-fitting on outer-training only.
                inner_folds = stratified_folds(
                    event[tr],
                    n_inner,
                    seed_for(
                        _stream(cfg, "fold_construction"),
                        "method_C_inner",
                        int(rep_seed),
                        int(outer_idx),
                    )
                    + inner_seed_offset,
                )
                s_inner_oof = np.full(tr.size, np.nan, dtype=np.float64)
                for inner_tr_local, inner_va_local in inner_folds:
                    inner_tr = tr[inner_tr_local]
                    inner_va = tr[inner_va_local]
                    pred, _ = _fit_baseline_and_predict(time, event, B, inner_tr, inner_va)
                    s_inner_oof[inner_va_local] = pred
                if not np.all(np.isfinite(s_inner_oof)):
                    raise CoxError("inner OOF baseline score incomplete")
                # Outer-training model/preprocessing fit only on outer-training.
                prep = fit_train_only_block_preprocessor(Z_obs[tr], add_indicators=True)
                Z_tr = apply_train_only_block_preprocessor(prep, Z_obs[tr])
                Z_va = apply_train_only_block_preprocessor(prep, Z_obs[va])
                fit0 = fit_cox(time[tr], event[tr], s_inner_oof.reshape(-1, 1))
                X1_tr = np.column_stack([s_inner_oof, Z_tr])
                fit1 = fit_cox(time[tr], event[tr], X1_tr)
                if not (fit0.converged and fit1.converged):
                    raise CoxError(f"nested Cox fit failed in outer fold: {fit0.status}/{fit1.status}")
                # Refit baseline estimator on complete outer-training and predict outer-validation.
                s_val, base_detail = _fit_baseline_and_predict(time, event, B, tr, va)
                X0_va = s_val.reshape(-1, 1)
                X1_va_full = np.column_stack([s_val, Z_va])
                # Apply frozen structural retained columns from outer-training fits.
                b0 = np.asarray(fit0.beta_kept, dtype=np.float64)
                kept0 = list(fit0.kept_indices)
                if kept0 != [0]:
                    # Baseline score constant/invalid on outer-training.
                    raise CoxError(f"unexpected null retained columns: {kept0}")
                X0_used = np.column_stack([X0_va[:, i] for i in kept0])
                X1_used = np.column_stack([X1_va_full[:, i] for i in fit1.kept_indices])
                b1 = np.asarray(fit1.beta_kept, dtype=np.float64)
                ll0 = float(cox_ll_grad_info(time[va], event[va], X0_used, b0)["loglik"])
                ll1 = float(cox_ll_grad_info(time[va], event[va], X1_used, b1)["loglik"])
                risk0 = X0_used @ b0
                risk1 = X1_used @ b1
                c0 = harrell_c(time[va], event[va], risk0)
                c1 = harrell_c(time[va], event[va], risk1)
                contrib0 = heldout_ll_contributions(time[va], event[va], X0_used, b0)
                contrib1 = heldout_ll_contributions(time[va], event[va], X1_used, b1)
                delta_contrib_vec = (
                    contrib1["contributions_by_observation"]
                    - contrib0["contributions_by_observation"]
                )
                contrib_fp = hashlib.sha256(
                    np.ascontiguousarray(delta_contrib_vec, dtype="<f8").tobytes()
                ).hexdigest()
                fold_records.append(
                    {
                        "repeat_seed": int(rep_seed),
                        "outer_fold": int(outer_idx),
                        "n_train": int(tr.size),
                        "n_validation": int(va.size),
                        "events_train": int(np.sum(event[tr])),
                        "events_validation": int(np.sum(event[va])),
                        "inner_folds": int(n_inner),
                        "baseline_refit_status": base_detail["status"],
                        "held_out_loglik_null": ll0,
                        "held_out_loglik_expanded": ll1,
                        "held_out_loglik_improvement": float(ll1 - ll0),
                        "held_out_c_baseline": c0,
                        "held_out_c_expanded": c1,
                        "held_out_delta_c": float(c1 - c0),
                        "nested_rank_null": int(fit0.effective_rank),
                        "nested_rank_alt": int(fit1.effective_rank),
                        "contribution_summary": {
                            "delta_sum": float(contrib1["sum"] - contrib0["sum"]),
                            "delta_abs_sum": float(np.sum(np.abs(delta_contrib_vec))),
                            "n_validation_events": int(contrib1["n_events"]),
                            "delta_contribution_vector_sha256": contrib_fp,
                            "per_event_contributions_recorded_private_checkpoint": True,
                        },
                        "fold_complete": True,
                        "training_only_preprocessing": True,
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "repeat_seed": int(rep_seed),
                        "outer_fold": int(outer_idx),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    expected = len(rep_seeds) * n_outer
    status = "OK" if (not failures and len(fold_records) == expected) else "FAILED"
    ll_imp = [r["held_out_loglik_improvement"] for r in fold_records]
    dc = [r["held_out_delta_c"] for r in fold_records]
    return {
        "method_id": "C_strict_nested_crossfit",
        "status": status,
        "expected_folds": int(expected),
        "completed_folds": int(len(fold_records)),
        "failures": failures,
        "fold_records": fold_records,
        "all_folds_complete": bool(status == "OK" and len(fold_records) == expected),
        "mean_held_out_loglik_improvement": float(np.mean(ll_imp)) if ll_imp else None,
        "mean_held_out_delta_c": float(np.mean(dc)) if dc else None,
        "no_naive_chi_square_on_held_out_ll": True,
        "repeated_folds_not_independent": True,
    }
