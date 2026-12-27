"""M20 paired patient-level bootstrap on fixed OOF predictions."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights, paired_patient_bootstrap

from .config import BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, OBJECTIVE_ORDER, PRIMARY_COMPARISONS
from .pairs import build_fold_pair_data


def run_primary_bootstrap_m20(
    *,
    context: Any,
    clean_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
    observed_primary_by_model: Mapping[str, float],
    comparisons: Sequence[tuple[str, str]] = PRIMARY_COMPARISONS,
) -> dict[str, Any]:
    """Accepted fixed-OOF paired patient bootstrap for primary mean-of-fold C."""

    labeled = context.bundle.labeled.set_index("USUBJID")
    dev_ids = list(context.dev_ids)
    event = np.asarray([context.dev_target_lookup[pid][0] for pid in dev_ids], dtype=int)
    time = np.asarray([context.dev_target_lookup[pid][1] for pid in dev_ids], dtype=float)
    strata = [str(labeled.loc[pid, "cell"]) for pid in dev_ids]
    fold_specs = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        fold_specs.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "validation_ids": val_ids,
                "event": [int(context.dev_target_lookup[p][0]) for p in val_ids],
                "time": [float(context.dev_target_lookup[p][1]) for p in val_ids],
                "predictions_by_model": {
                    mid: [float(v) for v in clean_predictions[key][mid]] for mid in OBJECTIVE_ORDER
                },
            }
        )
    return paired_patient_bootstrap(
        development_ids=dev_ids,
        event=event,
        time=time,
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model={mid: float(observed_primary_by_model[mid]) for mid in OBJECTIVE_ORDER},
        comparisons=[{"candidate": cand, "champion": ref} for cand, ref in comparisons],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        chunk_size=BOOTSTRAP_CHUNK_SIZE,
    )


def run_targeted_stratum_bootstrap_m20(
    *,
    context: Any,
    clean_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
    strata_to_evaluate: Sequence[str] = (
        "observed_gap_le_365",
        "short_event_event_le_365",
        "within_initial_stage_supported",
    ),
    comparisons: Sequence[tuple[str, str]] = PRIMARY_COMPARISONS,
) -> dict[str, Any]:
    """Paired patient bootstrap for targeted aggregate 15-fold pair strata.

    Uses the same stratified patient resampling weights as the primary accepted
    framework. Each replicate computes aggregate pair-instance weighted stratum
    concordance over all 15 outer folds. A replicate is valid for a stratum only
    if every outer fold has positive weighted pair support in that stratum.
    """

    labeled = context.bundle.labeled.set_index("USUBJID")
    dev_ids = list(context.dev_ids)
    event = np.asarray([context.dev_target_lookup[pid][0] for pid in dev_ids], dtype=int)
    time = np.asarray([context.dev_target_lookup[pid][1] for pid in dev_ids], dtype=float)
    strata = [str(labeled.loc[pid, "cell"]) for pid in dev_ids]
    sorted_ids, weights = build_bootstrap_weights(
        dev_ids, strata, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    id_to_sorted = {pid: i for i, pid in enumerate(sorted_ids)}
    models = list(OBJECTIVE_ORDER)
    strata_list = list(strata_to_evaluate)
    n_resamples = int(weights.shape[0])
    # Accumulators: total numerator/denominator across folds per replicate and stratum.
    total_num = {s: {m: np.zeros(n_resamples, dtype=np.float64) for m in models} for s in strata_list}
    total_den = {s: np.zeros(n_resamples, dtype=np.float64) for s in strata_list}
    fold_valid = {
        s: np.ones((len(context.fold_index), n_resamples), dtype=bool) for s in strata_list
    }
    fold_units_total = {s: {m: np.zeros(n_resamples, dtype=np.float64) for m in models} for s in strata_list}
    fold_pairs_total = {s: np.zeros(n_resamples, dtype=np.float64) for s in strata_list}
    observed_units_sum = {s: {m: 0.0 for m in models} for s in strata_list}
    observed_pairs_sum = {s: 0 for s in strata_list}

    fold_keys = sorted(context.fold_index)
    for fold_idx, key in enumerate(fold_keys):
        fd = build_fold_pair_data(context, key)
        dev_indices = np.asarray([id_to_sorted[p] for p in fd.val_ids], dtype=int)
        # Numeric units matrix [n_pairs, n_models].
        units = np.empty((len(fd.a_idx), len(models)), dtype=np.float64)
        for j, model in enumerate(models):
            pred = np.asarray(clean_predictions[key][model], dtype=float).reshape(-1)
            diff = pred[fd.a_idx] - pred[fd.b_idx]
            units[:, j] = (diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)
        masks = {s: fd.masks[s] for s in strata_list}
        for s in strata_list:
            mask_s = masks[s]
            count_s = int(mask_s.sum())
            if count_s == 0:
                raise ValueError(f"Targeted stratum {s} has zero pairs at {key}")
            observed_pairs_sum[s] += count_s
            for j, model in enumerate(models):
                observed_units_sum[s][model] += float(units[mask_s, j].sum())
        for start in range(0, n_resamples, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, n_resamples)
            w_chunk = weights[start:end, :][:, dev_indices].astype(np.float64)
            wp = w_chunk[:, fd.a_idx] * w_chunk[:, fd.b_idx]
            for s in strata_list:
                mask = masks[s]
                wp_s = wp[:, mask]
                den = wp_s.sum(axis=1)
                fold_pairs_total[s][start:end] += den
                fold_valid[s][fold_idx, start:end] &= den > 0.0
                num_all = wp_s @ units[mask, :]  # chunk x models
                total_den[s][start:end] += den
                for j, model in enumerate(models):
                    values = num_all[:, j]
                    fold_units_total[s][model][start:end] += values
                    total_num[s][model][start:end] += values
    results: dict[str, Any] = {
        "schema_version": "m20-targeted-stratum-bootstrap-v1",
        "method": "paired patient-level stratified bootstrap on fixed OOF predictions with common patient weights across all models and repeats",
        "bootstrap_replicates": n_resamples,
        "seed": BOOTSTRAP_SEED,
        "targeted_strata": {},
        "validation_note": "A replicate is valid for a stratum only if every frozen outer fold has positive weighted pair support in that stratum.",
    }
    for s in strata_list:
        valid_mask = np.ones(n_resamples, dtype=bool)
        for fold_idx in range(len(fold_keys)):
            valid_mask &= fold_valid[s][fold_idx, :]
        valid_count = int(valid_mask.sum())
        skipped = int(n_resamples - valid_count)
        if valid_count == 0:
            results["targeted_strata"][s] = {
                "valid_replicates": 0,
                "skipped_degenerate_replicates": skipped,
                "models": {},
                "comparisons": {},
                "note": "No valid replicates; targeted bootstrap unavailable.",
            }
            continue
        model_summary = {}
        replicates_by_model: dict[str, np.ndarray] = {}
        for m in models:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = np.where(total_den[s] > 0, total_num[s][m] / total_den[s], np.nan)
            vals = ratios[valid_mask]
            replicates_by_model[m] = ratios
            low, high = np.percentile(vals, [2.5, 97.5])
            model_summary[m] = {
                "observed_aggregate_15fold_stratum_concordance": float(
                    observed_units_sum[s][m] / observed_pairs_sum[s]
                ),
                "observed_pair_instances_15fold": int(observed_pairs_sum[s]),
                "bootstrap_mean": float(np.mean(vals)),
                "bootstrap_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "bootstrap_ci_95_low": float(low),
                "bootstrap_ci_95_high": float(high),
            }
        comparison_summary = {}
        for cand, ref in comparisons:
            if cand not in models or ref not in models:
                raise ValueError(f"Bootstrap comparison references unknown model: {cand} vs {ref}")
            deltas = (replicates_by_model[cand] - replicates_by_model[ref])[valid_mask]
            low, high = np.percentile(deltas, [2.5, 97.5])
            obs = model_summary[cand]["observed_aggregate_15fold_stratum_concordance"] - model_summary[ref][
                "observed_aggregate_15fold_stratum_concordance"
            ]
            comparison_summary[f"{cand}__minus__{ref}"] = {
                "candidate": cand,
                "reference": ref,
                "observed_aggregate_stratum_delta": float(obs),
                "bootstrap_delta_mean": float(np.mean(deltas)),
                "bootstrap_delta_sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "bootstrap_delta_ci_95_low": float(low),
                "bootstrap_delta_ci_95_high": float(high),
                "bootstrap_probability_delta_gt_zero": float(np.mean(deltas > 0.0)),
            }
        results["targeted_strata"][s] = {
            "valid_replicates": valid_count,
            "skipped_degenerate_replicates": skipped,
            "models": model_summary,
            "comparisons": comparison_summary,
        }
    return results
