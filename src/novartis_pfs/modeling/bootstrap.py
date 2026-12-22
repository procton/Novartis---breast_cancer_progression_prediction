"""Predeclared paired patient-level bootstrap for M4 fixed-OOF uncertainty."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.validation.metric import within_study_concordance

BOOTSTRAP_VERSION = "m4-paired-patient-bootstrap-v1"


def build_bootstrap_weights(
    patient_ids: Sequence[str],
    strata: Sequence[str],
    *,
    n_resamples: int = 2000,
    seed: int = 3201,
) -> tuple[list[str], np.ndarray]:
    """Stratified patient-level bootstrap counts aligned to sorted patient IDs.

    Sampling is with replacement within each event-status x time-stratum cell;
    each resample draws the same number of patients as the cell size.
    """

    ids = [str(pid) for pid in patient_ids]
    if len(ids) != len(strata):
        raise ValueError("patient_ids and strata lengths differ")
    if len(set(ids)) != len(ids):
        raise ValueError("patient_ids must be unique")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    order = np.argsort(np.asarray(ids, dtype=object)).astype(int)
    sorted_ids = [ids[i] for i in order]
    sorted_strata = [str(strata[i]) for i in order]
    if sorted_ids != sorted(set(ids)):
        raise ValueError("Patient ID sorting failed")
    strata_values = sorted(set(sorted_strata))
    if not strata_values:
        raise ValueError("No strata supplied")
    stratum_indices = {
        stratum: np.array(
            [idx for idx, value in enumerate(sorted_strata) if value == stratum],
            dtype=int,
        )
        for stratum in strata_values
    }
    weights = np.zeros((n_resamples, len(sorted_ids)), dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    for stratum in strata_values:
        idx = stratum_indices[stratum]
        size = len(idx)
        for replicate in range(n_resamples):
            draws = rng.integers(0, size, size=size)
            weights[replicate, idx] += np.bincount(draws, minlength=size).astype(np.int32)
    return sorted_ids, weights


def _admissible_pair_indices(
    event: np.ndarray,
    time: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(event, dtype=int) == 1
    times = np.asarray(time, dtype=float)
    event_a = observed[:, None]
    event_b = observed[None, :]
    time_a = times[:, None]
    time_b = times[None, :]
    admissible = event_a & (
        (event_b & (time_b > time_a)) | ((~event_b) & (time_b >= time_a))
    )
    a_idx, b_idx = np.nonzero(admissible)
    return a_idx.astype(int), b_idx.astype(int)


def paired_patient_bootstrap(
    *,
    development_ids: Sequence[str],
    event: Sequence[int],
    time: Sequence[float],
    strata: Sequence[str],
    fold_specs: Sequence[Mapping[str, Any]],
    observed_primary_by_model: Mapping[str, float],
    comparisons: Sequence[tuple[str, str] | Mapping[str, str]],
    n_resamples: int = 2000,
    seed: int = 3201,
    chunk_size: int = 100,
) -> dict[str, Any]:
    """Paired patient-level bootstrap on fixed OOF predictions across frozen folds.

    Each fold's admissible pair structure is preserved, weights are shared across all
    candidates and repeats, and candidate/champion differences use identical resampled
    patient multisets. Replicates with zero comparable pairs in any fold are skipped
    and counted. No model refitting or selection is resampled.
    """

    if len(development_ids) != len(event) or len(development_ids) != len(time):
        raise ValueError("Development ID/event/time lengths differ")
    if len(development_ids) != len(strata):
        raise ValueError("Development ID/strata lengths differ")
    sorted_ids, weights = build_bootstrap_weights(
        development_ids,
        strata,
        n_resamples=n_resamples,
        seed=seed,
    )
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    dense_event = np.asarray(event, dtype=int)[
        np.argsort(np.asarray([str(pid) for pid in development_ids], dtype=object)).astype(int)
    ]
    dense_time = np.asarray(time, dtype=float)[
        np.argsort(np.asarray([str(pid) for pid in development_ids], dtype=object)).astype(int)
    ]
    model_ids = sorted(observed_primary_by_model)

    # Ordinalize fold keys per repeat for aggregation; preserve actual repeat indices.
    repeat_keys = sorted({int(spec["repeat_index"]) for spec in fold_specs})
    fold_records: list[dict[str, Any]] = []
    denominators: list[np.ndarray] = []
    concordant_numerators: dict[str, list[np.ndarray]] = {
        model: [] for model in model_ids
    }
    tied_numerators: dict[str, list[np.ndarray]] = {model: [] for model in model_ids}
    fold_lookup: dict[str, list[tuple[int, int]]] = {model: [] for model in model_ids}

    for fold_spec in fold_specs:
        val_ids = [str(pid) for pid in fold_spec["validation_ids"]]
        if len(val_ids) != len(set(val_ids)):
            raise ValueError("Duplicate validation patient IDs in fold")
        missing = [pid for pid in val_ids if pid not in id_to_index]
        if missing:
            raise ValueError("Fold validation IDs not in development partition")
        event_val = np.asarray(fold_spec["event"], dtype=int)
        time_val = np.asarray(fold_spec["time"], dtype=float)
        if len(event_val) != len(val_ids) or len(time_val) != len(val_ids):
            raise ValueError("Fold outcome lengths differ from validation IDs")
        predictions_by_model = fold_spec["predictions_by_model"]
        for model in model_ids:
            if model not in predictions_by_model:
                raise ValueError(f"Fold missing predictions for model {model}")
            pred_arr = np.asarray(predictions_by_model[model], dtype=float).reshape(-1)
            if len(pred_arr) != len(val_ids):
                raise ValueError(f"Fold predictions length mismatch for model {model}")
            if not np.all(np.isfinite(pred_arr)):
                raise ValueError(f"Fold predictions non-finite for model {model}")
        # Sanity alignment against dense outcomes; fold outcomes must match development DataFrame.
        dev_indices = np.array([id_to_index[pid] for pid in val_ids], dtype=int)
        if not np.array_equal(event_val, dense_event[dev_indices]) or not np.allclose(
            time_val, dense_time[dev_indices], rtol=0.0, atol=0.0
        ):
            raise ValueError("Fold validation outcomes do not match development outcomes")
        a_idx, b_idx = _admissible_pair_indices(event_val, time_val)
        if len(a_idx) == 0:
            raise ValueError("Frozen fold has no admissible pairs")
        fold_records.append(
            {
                "fold": fold_spec,
                "dev_indices": dev_indices,
                "a_idx": a_idx,
                "b_idx": b_idx,
                "concordant": {},
                "tied": {},
            }
        )
        fold_record = fold_records[-1]
        for model in model_ids:
            pred = np.asarray(predictions_by_model[model], dtype=float).reshape(-1)
            pred_a = pred[a_idx]
            pred_b = pred[b_idx]
            # Competition prediction is risk; longer-survival b is concordant when lower risk.
            fold_record["concordant"][model] = (pred_b < pred_a).astype(np.float64)
            fold_record["tied"][model] = (pred_b == pred_a).astype(np.float64)
        fold_lookup = fold_lookup
        for model in model_ids:
            fold_lookup[model].append(
                (int(fold_spec["repeat_index"]), int(fold_spec["outer_fold"]))
            )

    # Allocate result arrays: [fold_idx][model] -> (numerator arrays per replicate)
    denom_by_fold: list[np.ndarray] = []
    conc_by_fold: dict[str, list[np.ndarray]] = {model: [] for model in model_ids}
    tie_by_fold: dict[str, list[np.ndarray]] = {model: [] for model in model_ids}
    chunk_ranges = [
        (start, min(start + chunk_size, n_resamples))
        for start in range(0, n_resamples, chunk_size)
    ]
    for fold_idx, record in enumerate(fold_records):
        dev_indices = record["dev_indices"]
        a_idx = record["a_idx"]
        b_idx = record["b_idx"]
        denom_full = np.zeros(n_resamples, dtype=np.float64)
        conc_full = {
            model: np.zeros(n_resamples, dtype=np.float64) for model in model_ids
        }
        tie_full = {
            model: np.zeros(n_resamples, dtype=np.float64) for model in model_ids
        }
        for start, end in chunk_ranges:
            w_chunk = weights[start:end, :][:, dev_indices].astype(np.float64)
            pair_weights = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom_full[start:end] = pair_weights.sum(axis=1)
            for model in model_ids:
                conc_full[model][start:end] = pair_weights @ record["concordant"][model]
                tie_full[model][start:end] = pair_weights @ record["tied"][model]
        denom_by_fold.append(denom_full)
        for model in model_ids:
            conc_by_fold[model].append(conc_full[model])
            tie_by_fold[model].append(tie_full[model])

    # A replicate is skipped if any frozen fold has zero comparable weighted pairs.
    valid_mask = np.ones(n_resamples, dtype=bool)
    for denom in denom_by_fold:
        valid_mask &= denom > 0
    valid_replicates = int(valid_mask.sum())
    skipped_replicates = int(n_resamples - valid_replicates)
    if valid_replicates == 0:
        raise ValueError("All bootstrap replicates are degenerate (no comparable pairs)")

    # Map fold indices to repeat groups.
    fold_repeat_indices = np.array(
        [int(record["fold"]["repeat_index"]) for record in fold_records], dtype=int
    )
    bootstrap_primary: dict[str, np.ndarray] = {}
    observed_fold_c: dict[str, list[tuple[int, int, float]]] = {}
    for model in model_ids:
        fold_c = np.full((n_resamples, len(fold_records)), np.nan, dtype=np.float64)
        for fold_idx in range(len(fold_records)):
            denom = denom_by_fold[fold_idx]
            conc = conc_by_fold[model][fold_idx]
            tie = tie_by_fold[model][fold_idx]
            positive = denom > 0
            fold_c[positive, fold_idx] = (
                conc[positive] + 0.5 * tie[positive]
            ) / denom[positive]
        repeat_means: list[np.ndarray] = []
        for repeat_index in repeat_keys:
            idxs = np.where(fold_repeat_indices == repeat_index)[0]
            # In valid replicates every fold has positive denom.
            repeat_means.append(np.mean(fold_c[valid_mask][:, idxs], axis=1))
        primary = np.mean(np.stack(repeat_means, axis=1), axis=1)
        bootstrap_primary[model] = primary
        observed_fold_c[model] = [
            (
                int(fold_records[idx]["fold"]["repeat_index"]),
                int(fold_records[idx]["fold"]["outer_fold"]),
                float(
                    within_study_concordance(
                        fold_records[idx]["fold"]["time"],
                        fold_records[idx]["fold"]["predictions_by_model"][model],
                        fold_records[idx]["fold"]["event"],
                        minimum_event_time=99.0,
                    ).c_index
                ),
            )
            for idx in range(len(fold_records))
        ]

    models_summary: dict[str, Any] = {}
    for model in model_ids:
        values = bootstrap_primary[model]
        observed = float(observed_primary_by_model[model])
        low, high = np.percentile(values, [2.5, 97.5])
        models_summary[model] = {
            "observed_primary_mean_outer_fold_c_index": observed,
            "bootstrap_primary_mean": float(np.mean(values)),
            "bootstrap_primary_sd": float(np.std(values, ddof=1)),
            "bootstrap_primary_ci_95_low": float(low),
            "bootstrap_primary_ci_95_high": float(high),
        }

    normalized_comparisons: list[dict[str, str]] = []
    for item in comparisons:
        if isinstance(item, Mapping):
            normalized_comparisons.append(
                {"candidate": str(item["candidate"]), "champion": str(item["champion"])}
            )
        else:
            normalized_comparisons.append({"candidate": str(item[0]), "champion": str(item[1])})
    comparison_results: list[dict[str, Any]] = []
    for comp in normalized_comparisons:
        cand = comp["candidate"]
        champ = comp["champion"]
        if cand not in bootstrap_primary or champ not in bootstrap_primary:
            raise ValueError("Comparison references unknown model")
        deltas = bootstrap_primary[cand] - bootstrap_primary[champ]
        low, high = np.percentile(deltas, [2.5, 97.5])
        observed_delta = float(
            observed_primary_by_model[cand] - observed_primary_by_model[champ]
        )
        comparison_results.append(
            {
                "candidate": cand,
                "champion": champ,
                "direction": "candidate_minus_champion",
                "observed_primary_delta": observed_delta,
                "bootstrap_delta_mean": float(np.mean(deltas)),
                "bootstrap_delta_sd": float(np.std(deltas, ddof=1)),
                "bootstrap_delta_ci_95_low": float(low),
                "bootstrap_delta_ci_95_high": float(high),
                "bootstrap_probability_delta_gt_zero": float(np.mean(deltas > 0)),
            }
        )

    return {
        "schema_version": BOOTSTRAP_VERSION,
        "method": "paired patient-level stratified bootstrap on fixed OOF predictions",
        "resampling_unit": "USUBJID; all linked records, outcomes, fold memberships and predictions move with patient",
        "stratification": "event status x five frozen observed-time strata within development partition",
        "paired_candidate_champion_resamples": True,
        "common_weights_across_models_and_repeats": True,
        "within_fold_pair_structure_preserved": True,
        "fixed_oof_resampling_not_refitting_or_selection": True,
        "bootstrap_replicates": int(n_resamples),
        "valid_replicates": valid_replicates,
        "skipped_degenerate_replicates": skipped_replicates,
        "seed": int(seed),
        "models": models_summary,
        "comparisons": comparison_results,
        "limitations": [
            "Fixed-OOF-prediction resampling does not include model refitting, hyperparameter-selection or preprocessing-estimation uncertainty.",
            "Repeated folds overlap and bootstrap resamples cannot make repeated-fold scores independent.",
            "Intervals do not address trial transportability, measurement shift, model misspecification or residual confounding.",
            "Confirmation partition is excluded from development resampling.",
            "Bootstrap intervals are descriptive uncertainty summaries, not causal or clinical evidence.",
        ],
    }
