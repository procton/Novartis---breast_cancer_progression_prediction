"""M29 common-weight paired patient-level fixed-OOF bootstrap."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, PANEL_IDS,
    REF_ID, T02_C7_ID, TRANSFER_PROXY_8,
)


class M29BootstrapError(RuntimeError):
    """Invalid M29 bootstrap input or degenerate replicate."""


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


def _repeat_primary(fold_c: np.ndarray, keys: list[tuple[int, int]], col: int) -> np.ndarray:
    reps = sorted({int(k[0]) for k in keys})
    rep_means = []
    for r in reps:
        idx = [i for i, k in enumerate(keys) if int(k[0]) == r]
        rep_means.append(np.mean(fold_c[:, idx, col], axis=1))
    return np.mean(np.stack(rep_means, axis=1), axis=1)


def _repeat_primary_observed(fold_vals: Mapping[tuple[int, int], float]) -> float:
    reps = sorted({int(k[0]) for k in fold_vals})
    return float(np.mean([np.mean([fold_vals[k] for k in fold_vals if int(k[0]) == r]) for r in reps]))


def _loro_bootstrap(
    *,
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    weights: np.ndarray,
    sorted_ids: Sequence[str],
    replicates: int,
) -> dict[str, Any]:
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    required_rows = [REF_ID, "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX", "T04_WITHIN_TREATMENT_RANKING", "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX"]
    records = []
    for key in sorted(fold_payloads):
        for rec in fold_payloads[key]["loro"]["evaluated_targets"]:
            records.append((key, rec))
    all_regimes = sorted({rec["target_regime"] for _, rec in records})
    supported_regimes = []
    obs_by_regime: dict[str, dict[str, float]] = {}
    boot_by_regime: dict[str, dict[str, np.ndarray]] = {}
    for r in all_regimes:
        recs = [(k, rec) for k, rec in records if rec["target_regime"] == r]
        # require at least one record in every fold key for coverage all three repeats
        if len(recs) != len(context.fold_index):
            continue
        keys = [k for k, _ in recs]
        if len(keys) != 15:
            continue
        supported_regimes.append(r)
        obs_fold = {row: {} for row in required_rows}
        fold_c = {row: np.full((replicates, len(recs)), np.nan, dtype=float) for row in required_rows}
        valid_mask = np.ones(replicates, dtype=bool)
        for fi, (key, rec) in enumerate(recs):
            ids = [str(p) for p in rec["target_validation_ids"]]
            dev_idx = np.asarray([id_to_index[p] for p in ids], dtype=int)
            events = np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float)
            a, b = build_comparable_pairs(events, times)
            if len(a) == 0:
                valid_mask[:] = False
                continue
            conc = {}
            for row in required_rows:
                pred = np.asarray(rec["predictions_private"][row], dtype=float)
                diff = pred[a] - pred[b]
                conc[row] = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
                obs_fold[row][key] = float(conc[row].mean()) if len(a) else 0.0
            for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
                end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
                w = weights[start:end, :][:, dev_idx].astype(float)
                pw = w[:, a] * w[:, b]
                denom = pw.sum(axis=1)
                good = denom > 0
                valid_mask[start:end] &= good
                for row in required_rows:
                    num = pw @ conc[row]
                    vals = np.full(end - start, np.nan, dtype=float)
                    vals[good] = num[good] / denom[good]
                    fold_c[row][start:end, fi] = vals
        for row in required_rows:
            obs_by_regime.setdefault(row, {})[r] = _repeat_primary_observed(obs_fold[row])
            boot_by_regime.setdefault(row, {})[r] = _repeat_primary(fold_c[row], keys, 0) if False else None
        # compute primary replicate arrays per row across supported records using fold averages
        for row in required_rows:
            # recs ordered keys sorted; compute repeat means as in _repeat_primary
            reps = sorted({int(k[0]) for k in keys})
            rep_means = []
            for rr in reps:
                idx = [i for i, k in enumerate(keys) if int(k[0]) == rr]
                rep_means.append(np.mean(fold_c[row][:, idx], axis=1))
            boot_by_regime.setdefault(row, {})[r] = np.mean(np.stack(rep_means, axis=1), axis=1)
    if not supported_regimes:
        return {"supported_target_regimes": [], "intervals": [], "note": "No target regime has coverage across all three repeats; LORO intervals not estimable."}
    intervals = []
    valid_all = np.ones(replicates, dtype=bool)
    for row in required_rows:
        for r in supported_regimes:
            # validity already reflected by nan; filter finite
            pass
    macro_boot = {}
    macro_obs = {}
    for row in required_rows:
        vals = np.stack([boot_by_regime[row][r] for r in supported_regimes], axis=1)
        boot_macro = np.nanmean(vals, axis=1).reshape(-1)
        ok = np.isfinite(boot_macro)
        macro_boot[row] = boot_macro[ok]
        macro_obs[row] = float(np.mean([obs_by_regime[row][r] for r in supported_regimes]))
    # Use valid replicas intersection approximated by rows all finite across REF and candidates.
    base_ok = np.ones(replicates, dtype=bool)
    for row in required_rows:
        arr = np.stack([boot_by_regime[row][r] for r in supported_regimes], axis=1)
        base_ok &= np.isfinite(arr).all(axis=1)
    n_valid = int(base_ok.sum())
    n_invalid = int(replicates - n_valid)
    if n_valid == 0:
        raise M29BootstrapError("All LORO bootstrap replicates degenerate")
    for row in required_rows:
        intervals.append({
            "comparison_type": "loro_macro_absolute", "candidate": row, "comparator": None,
            "aggregation": "macro_over_supported_target_regimes", "target_regimes": supported_regimes,
            **_summarize(macro_boot[row][base_ok], macro_obs[row], replicates),
        })
        if row != REF_ID:
            delta = macro_boot[row][base_ok] - macro_boot[REF_ID][base_ok]
            intervals.append({
                "comparison_type": "loro_macro_delta_vs_REF_K05_P3", "candidate": row, "comparator": REF_ID,
                "aggregation": "macro_over_supported_target_regimes", "target_regimes": supported_regimes,
                **_summarize(delta, macro_obs[row] - macro_obs[REF_ID], replicates),
            })
    return {
        "supported_target_regimes": supported_regimes,
        "intervals": intervals,
        "valid_replicates": n_valid,
        "invalid_or_skipped_replicates": n_invalid,
        "note": "LORO macro interval estimable over supported target regimes with full coverage; if fewer than two target regimes quantitative Route C support rule remains unmet.",
    }


def run_paired_bootstrap(
    *,
    context: Any,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows = list(PANEL_IDS) + [T02_C7_ID]
    # Build column list: (kind, row, scenario)
    cols: list[tuple[str, str, str]] = []
    col_meta = []
    for row in rows:
        cols.append(("clean", row, "clean")); col_meta.append({"kind": "clean", "row": row, "scenario": "clean", "mask": "all"})
    for sid in TRANSFER_PROXY_8:
        for row in rows:
            cols.append(("transfer", row, sid)); col_meta.append({"kind": "transfer", "row": row, "scenario": sid, "mask": "all"})
    for mask_name in ("p1_within", "p2_cross"):
        for row in PANEL_IDS:
            cols.append((mask_name, row, "clean")); col_meta.append({"kind": mask_name, "row": row, "scenario": "clean", "mask": mask_name})
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed,
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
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
            raise M29BootstrapError(f"Bootstrap pair count mismatch at {key}")
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        codes = np.asarray([context.regime_codes[i] for i in val_idx], dtype=object)
        comp = np.asarray([context.regime_complete[i] for i in val_idx], dtype=bool)
        p1_pairs = (comp[a_idx] & comp[b_idx]) & (codes[a_idx] == codes[b_idx])
        p2_pairs = (comp[a_idx] & comp[b_idx]) & (codes[a_idx] != codes[b_idx])
        units = np.zeros((len(a_idx), n_cols), dtype=float)
        # cache pair units per (row, scenario)
        cache: dict[tuple[str, str], np.ndarray] = {}
        def pair_units(row: str, sid: str) -> np.ndarray:
            ck = (row, sid)
            if ck not in cache:
                arr = panel_arrays[sid][row][key]
                diff = arr[a_idx] - arr[b_idx]
                cache[ck] = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
            return cache[ck]
        for ci, (kind, row, sid) in enumerate(cols):
            if kind in ("clean", "transfer"):
                units[:, ci] = pair_units(row, sid)
            elif kind == "p1_within":
                u = pair_units(row, sid)
                units[:, ci] = np.where(p1_pairs, u, 0.0)
            else:
                u = pair_units(row, sid)
                units[:, ci] = np.where(p2_pairs, u, 0.0)
        p1f = p1_pairs.astype(float); p2f = p2_pairs.astype(float)
        masks = np.asarray([m["mask"] for m in col_meta])
        for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            num = pw @ units
            den_all = pw.sum(axis=1)
            d1 = pw @ p1f
            d2 = pw @ p2f
            good = den_all > 0
            valid_mask[start:end] &= good
            if p1f.sum() > 0:
                valid_mask[start:end] &= (d1 > 0)
            if p2f.sum() > 0:
                valid_mask[start:end] &= (d2 > 0)
            denom_zero_counts[f"{key[0]}:{key[1]}"] += int((~good).sum())
            if good.any():
                vals = np.empty((end - start, n_cols), dtype=float)
                for ci in range(n_cols):
                    if masks[ci] == "all":
                        den = den_all
                    elif masks[ci] == "p1_within":
                        den = d1
                    else:
                        den = d2
                    vv = np.full(end - start, np.nan, dtype=float)
                    ok = good & (den > 0)
                    vv[ok] = num[ok, ci] / den[ok]
                    vals[:, ci] = vv
                fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M29BootstrapError("All M29 bootstrap replicates degenerate")
    # Compute primary replicate arrays per column.
    rep_col = {}
    for ci, col in enumerate(cols):
        rep_col[ci] = _repeat_primary(fold_c[valid_idx], keys, ci)
    # Observed within/cross fold C values and primary means.
    obs_within: dict[str, dict[tuple[int, int], float]] = {row: {} for row in PANEL_IDS}
    obs_cross: dict[str, dict[tuple[int, int], float]] = {row: {} for row in PANEL_IDS}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a, b = build_comparable_pairs(events, times)
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        codes = np.asarray([context.regime_codes[i] for i in val_idx], dtype=object)
        comp = np.asarray([context.regime_complete[i] for i in val_idx], dtype=bool)
        p1 = (comp[a] & comp[b]) & (codes[a] == codes[b])
        p2 = (comp[a] & comp[b]) & (codes[a] != codes[b])
        for row in PANEL_IDS:
            arr = panel_arrays["clean"][row][key]
            diff = arr[a] - arr[b]
            u = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
            obs_within[row][key] = float(u[p1].mean()) if p1.any() else float("nan")
            obs_cross[row][key] = float(u[p2].mean()) if p2.any() else float("nan")
    intervals = []
    valid_counts = int(len(valid_idx))
    def add_pair(kind: str, cand: str, comp: str, scenario: str, col_cand: tuple[str, str, str], col_comp: tuple[str, str, str], obs_c: float, obs_r: float):
        ci = col_index[col_cand]; cj = col_index[col_comp]
        delta = rep_col[ci] - rep_col[cj]
        intervals.append({
            "comparison_type": kind, "candidate": cand, "comparator": comp, "scenario": scenario,
            **_summarize(delta, obs_c - obs_r, replicates),
        })
    def add_abs(kind: str, row: str, scenario: str, col: tuple[str, str, str], obs_v: float):
        intervals.append({
            "comparison_type": kind, "candidate": row, "comparator": None, "scenario": scenario,
            **_summarize(rep_col[col_index[col]], obs_v, replicates),
        })
    # Absolute clean/transfer mean/within/cross intervals.
    for row in rows:
        add_abs("clean_primary_absolute", row, "clean", ("clean", row, "clean"), float(scenario_primaries[row]["clean"]))
        tr_cols = [col_index[("transfer", row, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot_mean = np.mean(np.stack([rep_col[ci] for ci in tr_cols], axis=1), axis=1)
        tr_obs = float(np.mean([scenario_primaries[row][sid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": row, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summarize(tr_boot_mean, tr_obs, replicates),
        })
        if row in PANEL_IDS:
            add_abs("within_treatment_concordance_absolute", row, "clean", ("p1_within", row, "clean"), float(_repeat_primary_observed(obs_within[row])))
            add_abs("cross_treatment_concordance_absolute", row, "clean", ("p2_cross", row, "clean"), float(_repeat_primary_observed(obs_cross[row])))
    # Candidate vs REF deltas and matched incremental comparisons.
    for row in PANEL_IDS[1:]:
        add_pair("clean_delta_vs_REF_K05_P3", row, REF_ID, "clean", ("clean", row, "clean"), ("clean", REF_ID, "clean"), float(scenario_primaries[row]["clean"]), float(scenario_primaries[REF_ID]["clean"]))
        add_pair("within_treatment_delta_vs_REF_K05_P3", row, REF_ID, "clean", ("p1_within", row, "clean"), ("p1_within", REF_ID, "clean"), float(_repeat_primary_observed(obs_within[row])), float(_repeat_primary_observed(obs_within[REF_ID])))
        add_pair("cross_treatment_delta_vs_REF_K05_P3", row, REF_ID, "clean", ("p2_cross", row, "clean"), ("p2_cross", REF_ID, "clean"), float(_repeat_primary_observed(obs_cross[row])), float(_repeat_primary_observed(obs_cross[REF_ID])))
        tr_c = np.mean(np.stack([rep_col[col_index[("transfer", row, sid)]] for sid in TRANSFER_PROXY_8], axis=1), axis=1)
        tr_r = np.mean(np.stack([rep_col[col_index[("transfer", REF_ID, sid)]] for sid in TRANSFER_PROXY_8], axis=1), axis=1)
        obs_c = float(np.mean([scenario_primaries[row][sid] for sid in TRANSFER_PROXY_8]))
        obs_r = float(np.mean([scenario_primaries[REF_ID][sid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "mean_transfer_proxy_delta_vs_REF_K05_P3", "candidate": row, "comparator": REF_ID,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summarize(tr_c - tr_r, obs_c - obs_r, replicates),
        })
        if row != T02_C7_ID:
            tr_abs = np.mean(np.stack([rep_col[col_index[("transfer", row, sid)]] for sid in TRANSFER_PROXY_8], axis=1), axis=1)
            intervals.append({
                "comparison_type": "mean_transfer_proxy_absolute", "candidate": row, "comparator": None,
                "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                **_summarize(tr_abs, obs_c, replicates),
            })
    # Matched incremental comparisons clean/within/cross/mean transfer.
    matched_pairs = [
        ("T03_TREATMENT_STRATIFIED_COX", "CTRL_UNSTRATIFIED_NEUTRAL_COX"),
        ("T04_WITHIN_TREATMENT_RANKING", T02_C7_ID),
        ("T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "T02_COMPLETE_BASELINE_THERAPY_ABLATION"),
    ]
    for cand, comp in matched_pairs:
        add_pair("matched_incremental_clean_delta", cand, comp, "clean", ("clean", cand, "clean"), ("clean", comp, "clean"), float(scenario_primaries[cand]["clean"]), float(scenario_primaries[comp]["clean"]))
        if cand in PANEL_IDS and comp in PANEL_IDS:
            add_pair("matched_incremental_within_treatment_delta", cand, comp, "clean", ("p1_within", cand, "clean"), ("p1_within", comp, "clean"), float(_repeat_primary_observed(obs_within[cand])), float(_repeat_primary_observed(obs_within[comp])))
            add_pair("matched_incremental_cross_treatment_delta", cand, comp, "clean", ("p2_cross", cand, "clean"), ("p2_cross", comp, "clean"), float(_repeat_primary_observed(obs_cross[cand])), float(_repeat_primary_observed(obs_cross[comp])))
        tr_c = np.mean(np.stack([rep_col[col_index[("transfer", cand, sid)]] for sid in TRANSFER_PROXY_8], axis=1), axis=1)
        tr_r = np.mean(np.stack([rep_col[col_index[("transfer", comp, sid)]] for sid in TRANSFER_PROXY_8], axis=1), axis=1)
        obs_c = float(np.mean([scenario_primaries[cand][sid] for sid in TRANSFER_PROXY_8]))
        obs_r = float(np.mean([scenario_primaries[comp][sid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "matched_incremental_mean_transfer_delta", "candidate": cand, "comparator": comp,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summarize(tr_c - tr_r, obs_c - obs_r, replicates),
        })
    loro = _loro_bootstrap(
        context=context, fold_payloads=fold_payloads, weights=weights,
        sorted_ids=sorted_ids, replicates=replicates,
    )
    return {
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; common patient weights across all candidates, folds, repeats, scenarios and subsets; self-pairs excluded; tied-time conventions preserved; weighted denominators recomputed per resample",
        "replicates": int(replicates), "seed": int(seed),
        "valid_replicates": valid_counts,
        "invalid_or_skipped_replicates": int(replicates - valid_counts),
        "valid_replicate_fraction": float(valid_counts / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero_counts,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals_90_percentiles": [5.0, 95.0],
        "intervals_95_percentiles": [2.5, 97.5],
        "intervals": intervals,
        "loro_macro": loro,
    }
