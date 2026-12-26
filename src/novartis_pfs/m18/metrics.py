"""Shared domain-level metrics and paired patient-level bootstrap for M18."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance


def cindex_on_subset(ids: Sequence[str], targets_lookup: Mapping[str, tuple[int, float]], predictions: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(predictions, dtype=float).reshape(-1)
    if len(arr) != len(ids) or not np.isfinite(arr).all():
        raise ValueError("Invalid predictions for subset C-index")
    ev = np.asarray([targets_lookup[str(p)][0] for p in ids], dtype=int)
    tm = np.asarray([targets_lookup[str(p)][1] for p in ids], dtype=float)
    score = fold_registry_concordance(tm, arr, ev)
    return {
        "c_index": float(score.c_index),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
    }


def repeated_primary(rows: Sequence[tuple[int, float]]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = {}
    for seed, value in rows:
        by_rep.setdefault(int(seed), []).append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    if not rep_means:
        raise ValueError("No repeated measurements")
    return float(np.mean(list(rep_means.values()))), rep_means


def _bootstrap_weight_matrix(
    development_ids: Sequence[str],
    strata_by_id: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    seed: int = 3201,
) -> tuple[list[str], np.ndarray]:
    ids = [str(p) for p in development_ids]
    strata = [str(strata_by_id[p]) for p in ids]
    return build_bootstrap_weights(ids, strata, n_resamples=n_resamples, seed=seed)


def paired_domain_macro_bootstrap(
    *,
    development_ids: Sequence[str],
    strata_by_id: Mapping[str, str],
    records: Sequence[Mapping[str, Any]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    n_resamples: int = 2000,
    seed: int = 3201,
    chunk_size: int = 80,
) -> dict[str, Any]:
    """Paired patient-level bootstrap for equal-domain macro C-index comparisons.

    Each record is one (ordered domain or environment, repeat_seed, fold, target
    patient subset) with fixed predictions for all models. Common patient weights
    are shared across models and domains. Weighted comparable-pair C-index is
    computed per record; domain primary = mean over repeats of per-repeat mean
    over valid folds; macro = equal-domain mean over domains with valid replicate.
    No model is refitted.
    """

    if not records:
        raise ValueError("No records for bootstrap")
    sorted_ids, weights = _bootstrap_weight_matrix(
        development_ids, strata_by_id, n_resamples=n_resamples, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    model_ids = [str(m) for m in model_ids]
    B = int(n_resamples)

    # Precompute pair structure and concordance indicators for each record.
    prepared: list[dict[str, Any]] = []
    for rec in records:
        ids = [str(p) for p in rec["patient_ids"]]
        if not ids:
            raise ValueError("Empty patient subset in bootstrap record")
        missing = [p for p in ids if p not in id_to_index]
        if missing:
            raise ValueError("Record patient IDs absent from development partition")
        dev_idx = np.asarray([id_to_index[p] for p in ids], dtype=int)
        ev = np.asarray([int(strata_ev) for strata_ev in rec["events"]], dtype=int)
        tm = np.asarray(rec["times"], dtype=float)
        if len(ev) != len(ids) or len(tm) != len(ids):
            raise ValueError("Record outcome lengths mismatch")
        a_idx, b_idx = build_comparable_pairs(ev, tm)
        if len(a_idx) == 0:
            raise ValueError("Record has no comparable pairs")
        conc: dict[str, np.ndarray] = {}
        tie: dict[str, np.ndarray] = {}
        for model in model_ids:
            pred = np.asarray(rec["predictions"][model], dtype=float).reshape(-1)
            if len(pred) != len(ids) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid predictions for {model}")
            pa, pb = pred[a_idx], pred[b_idx]
            conc[model] = (pb < pa).astype(np.float64)
            tie[model] = (pb == pa).astype(np.float64)
        prepared.append(
            {
                "domain": str(rec["domain"]),
                "repeat_seed": int(rec["repeat_seed"]),
                "outer_fold": int(rec["outer_fold"]),
                "dev_idx": dev_idx,
                "a_idx": a_idx,
                "b_idx": b_idx,
                "n_pairs": int(len(a_idx)),
                "conc": conc,
                "tie": tie,
            }
        )

    domains = sorted({r["domain"] for r in prepared})
    repeats = sorted({r["repeat_seed"] for r in prepared})
    # fold_c[record_index][model] = array(B,)
    fold_c: dict[str, list[np.ndarray]] = {m: [] for m in model_ids}
    for model in model_ids:
        for _ in prepared:
            fold_c[model].append(np.full(B, np.nan, dtype=np.float64))

    chunk_ranges = [(s, min(s + chunk_size, B)) for s in range(0, B, chunk_size)]
    for rec_idx, rec in enumerate(prepared):
        dev_idx = rec["dev_idx"]
        a_idx, b_idx = rec["a_idx"], rec["b_idx"]
        for start, end in chunk_ranges:
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pair_w = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom = pair_w.sum(axis=1)
            positive = denom > 0
            if not np.any(positive):
                continue
            for model in model_ids:
                num = pair_w @ rec["conc"][model]
                ties = pair_w @ rec["tie"][model]
                vals = np.full(end - start, np.nan, dtype=np.float64)
                vals[positive] = (num[positive] + 0.5 * ties[positive]) / denom[positive]
                fold_c[model][rec_idx][start:end] = vals

    # Domain primary per model: mean over repeats of mean over folds (nan-aware).
    domain_primary: dict[str, dict[str, np.ndarray]] = {
        m: {d: np.full(B, np.nan, dtype=np.float64) for d in domains} for m in model_ids
    }
    for model in model_ids:
        for domain in domains:
            rec_indices = [i for i, r in enumerate(prepared) if r["domain"] == domain]
            rep_vals: list[np.ndarray] = []
            for repeat in repeats:
                idxs = [i for i in rec_indices if prepared[i]["repeat_seed"] == repeat]
                if not idxs:
                    continue
                stack = np.vstack([fold_c[model][i] for i in idxs])
                with np.errstate(all="ignore"):
                    rep_mean = np.nanmean(stack, axis=0)
                rep_vals.append(rep_mean)
            if rep_vals:
                with np.errstate(all="ignore"):
                    domain_primary[model][domain] = np.nanmean(np.vstack(rep_vals), axis=0)

    macro: dict[str, np.ndarray] = {}
    for model in model_ids:
        stack = np.vstack([domain_primary[model][d] for d in domains])
        with np.errstate(all="ignore"):
            macro[model] = np.nanmean(stack, axis=0)

    models_summary: dict[str, Any] = {}
    for model in model_ids:
        values = macro[model]
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            raise ValueError(f"No finite macro bootstrap replicates for {model}")
        low, high = np.percentile(finite, [2.5, 97.5])
        models_summary[model] = {
            "bootstrap_macro_mean": float(np.mean(finite)),
            "bootstrap_macro_sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "bootstrap_macro_ci95_low": float(low),
            "bootstrap_macro_ci95_high": float(high),
            "valid_macro_replicates": int(len(finite)),
            "requested_replicates": int(B),
        }

    comparisons_summary: list[dict[str, Any]] = []
    for cand, comp in comparisons:
        if cand not in macro or comp not in macro:
            raise ValueError(f"Unknown model in comparison: {cand} vs {comp}")
        diff = macro[cand] - macro[comp]
        valid = np.isfinite(diff)
        vals = diff[valid]
        if len(vals) == 0:
            raise ValueError("No valid bootstrap replicates for comparison")
        low, high = np.percentile(vals, [2.5, 97.5])
        # per-domain delta mean and fraction positive across bootstrap replicates
        per_domain = {}
        for domain in domains:
            dd = domain_primary[cand][domain] - domain_primary[comp][domain]
            v = dd[np.isfinite(dd)]
            per_domain[domain] = {
                "bootstrap_delta_mean": float(np.mean(v)) if len(v) else None,
                "bootstrap_probability_positive": float(np.mean(v > 0.0)) if len(v) else None,
                "valid_replicates": int(len(v)),
            }
        comparisons_summary.append(
            {
                "candidate": str(cand),
                "comparator": str(comp),
                "delta_definition": "equal-domain macro-average target C-index candidate minus comparator",
                "bootstrap_delta_mean": float(np.mean(vals)),
                "bootstrap_delta_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "bootstrap_ci95_low": float(low),
                "bootstrap_ci95_high": float(high),
                "bootstrap_probability_delta_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
                "valid_replicates": int(len(vals)),
                "requested_replicates": int(B),
                "skipped_replicates": int(B - len(vals)),
                "per_domain_bootstrap": per_domain,
            }
        )

    return {
        "method": "paired patient-level stratified bootstrap with common weights; weighted comparable-pair C-index; fixed predictions; no refitting",
        "bootstrap_resamples": int(B),
        "bootstrap_seed": int(seed),
        "strata": "accepted M3 event-status x observed-time-stratum labels",
        "domain_count": len(domains),
        "domains": domains,
        "repeat_seeds": repeats,
        "models": models_summary,
        "comparisons": comparisons_summary,
        "note": "Bootstrap frequencies are not posterior probabilities; replicates with degenerate and missing domain evidence are recorded by valid counts.",
    }
