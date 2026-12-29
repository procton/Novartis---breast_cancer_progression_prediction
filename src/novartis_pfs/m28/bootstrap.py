"""M28 common-weight paired patient-level bootstrap with scenario mean/worst contrasts."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, DIAGNOSTIC_TEACHER_ID,
    ELIGIBLE_IDS, MATCHED_CONTROL_MAP, PANEL_IDS, PRIMARY_MATCHED_COMPARISONS,
    TRANSFER_PROXY_8,
)


class M28BootstrapError(RuntimeError):
    """Invalid bootstrap inputs or degenerate replicates."""


def _summarize(vals: np.ndarray, observed: float, n_requested: int) -> dict[str, Any]:
    return {
        "observed": float(observed),
        "bootstrap_mean": float(np.mean(vals)),
        "bootstrap_sd": float(np.std(vals, ddof=1)),
        "bootstrap_ci_90_low": float(np.percentile(vals, 5.0)),
        "bootstrap_ci_90_high": float(np.percentile(vals, 95.0)),
        "bootstrap_ci_95_low": float(np.percentile(vals, 2.5)),
        "bootstrap_ci_95_high": float(np.percentile(vals, 97.5)),
        "bootstrap_probability_positive_not_posterior": float(np.mean(vals > 0.0)),
        "valid_replicates": int(len(vals)),
        "invalid_or_skipped_replicates": int(n_requested - len(vals)),
        "requested_replicates": int(n_requested),
    }


def run_paired_bootstrap(
    *,
    context: Any,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows_clean = list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]
    rows_transfer = list(PANEL_IDS)
    cols = [("clean", r) for r in rows_clean] + [(sid, r) for sid in TRANSFER_PROXY_8 for r in rows_transfer]
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed
    )
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=np.float64)
    valid_mask = np.ones(replicates, dtype=bool)
    denom_zero_counts = {f"{k[0]}:{k[1]}": 0 for k in keys}
    for fi, key in enumerate(keys):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a_idx, b_idx = build_comparable_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M28BootstrapError(f"Bootstrap pair count mismatch at {key}")
        conc = np.empty((len(a_idx), n_cols), dtype=np.float64)
        tie = np.empty_like(conc)
        for ci, (sid, row) in enumerate(cols):
            pred = np.asarray(panel_arrays[sid][row][key], dtype=float)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M28BootstrapError(f"Invalid bootstrap predictions {row}:{sid}:{key}")
            diff = pred[a_idx] - pred[b_idx]
            conc[:, ci] = (diff > 0.0).astype(np.float64)
            tie[:, ci] = (diff == 0.0).astype(np.float64)
        for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom = pw.sum(axis=1)
            valid = denom > 0.0
            valid_mask[start:end] &= valid
            denom_zero_counts[f"{key[0]}:{key[1]}"] += int((~valid).sum())
            if valid.any():
                pv = pw[valid]
                num = pv @ conc + 0.5 * (pv @ tie)
                fold_c[start:end, fi, :][valid] = num / denom[valid, None]
    repeat_indices = sorted({int(context.fold_index[k]["repeat_index"]) for k in keys})
    rep_means = []
    for rep in repeat_indices:
        idxs = [i for i, k in enumerate(keys) if int(context.fold_index[k]["repeat_index"]) == rep]
        rep_means.append(np.mean(fold_c[:, idxs, :], axis=1))
    boot_primary = np.mean(np.stack(rep_means, axis=1), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M28BootstrapError("All M28 bootstrap replicates degenerate")
    boot_valid = boot_primary[valid_idx]

    def _col(row: str, sid: str) -> int:
        return col_index[(sid, row)]

    def _obs(row: str, sid: str) -> float:
        return float(scenario_primaries[row][sid])

    intervals = []

    def _add_clean(cand: str, comp: str, kind_label: str) -> None:
        vals = boot_valid[:, _col(cand, "clean")] - boot_valid[:, _col(comp, "clean")]
        obs = _obs(cand, "clean") - _obs(comp, "clean")
        intervals.append({
            "comparison_type": kind_label,
            "candidate": cand, "comparator": comp, "scenario": "clean",
            **_summarize(vals, obs, replicates),
        })

    def _add_transfer(cand: str, comp: str, agg: str, kind_label: str) -> None:
        c_cols = np.asarray([_col(cand, s) for s in TRANSFER_PROXY_8], dtype=int)
        r_cols = np.asarray([_col(comp, s) for s in TRANSFER_PROXY_8], dtype=int)
        cv = boot_valid[:, c_cols]
        rv = boot_valid[:, r_cols]
        if agg == "mean":
            vals = np.mean(cv, axis=1) - np.mean(rv, axis=1)
            obs = float(np.mean([_obs(cand, s) for s in TRANSFER_PROXY_8]) - np.mean([_obs(comp, s) for s in TRANSFER_PROXY_8]))
        else:
            vals = np.min(cv, axis=1) - np.min(rv, axis=1)
            obs = float(np.min([_obs(cand, s) for s in TRANSFER_PROXY_8]) - np.min([_obs(comp, s) for s in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": kind_label,
            "candidate": cand, "comparator": comp, "scenario_set": list(TRANSFER_PROXY_8),
            "aggregation": agg,
            "observed_aggregate_delta": obs,
            **_summarize(vals, obs, replicates),
        })

    for c in ELIGIBLE_IDS:
        mc = MATCHED_CONTROL_MAP[c]
        _add_clean(c, "REF_K05_P3", "clean_delta_vs_REF_K05_P3")
        _add_clean(c, mc, "clean_delta_vs_matched_control")
        _add_transfer(c, "REF_K05_P3", "mean", "mean_transfer_proxy_delta_vs_REF_K05_P3")
        _add_transfer(c, mc, "mean", "mean_transfer_proxy_delta_vs_matched_control")
        _add_transfer(c, "REF_K05_P3", "worst", "worst_transfer_proxy_delta_vs_REF_K05_P3")
    _add_clean("M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT", "diagnostic_clean_D1_vs_D2")
    _add_clean("M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID", "diagnostic_clean_D3_vs_D4")
    _add_clean(DIAGNOSTIC_TEACHER_ID, "REF_K05_P3", "diagnostic_normalized_teacher_vs_REF")
    _add_clean("CTRL_COMPACT_SUPERVISED", "REF_K05_P3", "diagnostic_control_S_vs_REF")
    _add_clean("CTRL_CONVENTIONAL_ENSEMBLE", "REF_K05_P3", "diagnostic_control_ensemble_vs_REF")
    return {
        "method": "accepted M3 paired patient-level stratified fixed-OOF bootstrap; common patient weights across all models/scenarios/folds/repeats; self-pairs excluded; tied-time conventions preserved; weighted comparable-pair denominators recomputed; worst transfer-proxy contrast recomputes scenario minima per replicate",
        "replicates": int(replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "valid_replicate_fraction": float(len(valid_idx) / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero_counts,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals_90_percentiles": [5.0, 95.0],
        "intervals_95_percentiles": [2.5, 97.5],
        "intervals": intervals,
    }
