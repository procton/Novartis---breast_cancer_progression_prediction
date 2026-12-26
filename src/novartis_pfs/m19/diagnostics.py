"""M19 evaluation aggregation, diversity, robustness, domain and bootstrap diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from novartis_pfs.m18.metrics import paired_domain_macro_bootstrap
from novartis_pfs.m9.support import pair_complementarity_metrics, within_fold_spearman
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance, within_study_concordance

from .config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    FACTORIAL_ORDER,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    RESIDUAL_ORDER,
)

MARGIN_BAND_EDGES = (0.0, 0.02, 0.05, 0.10, 0.20, math.inf)
MARGIN_BAND_LABELS = ("[0.00,0.02)", "[0.02,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,+inf)")


class M19DiagnosticsError(RuntimeError):
    """Evaluation aggregation or diagnostic contract failure."""


def score_predictions(
    context: Any,
    key: tuple[int, int],
    preds: Sequence[float] | np.ndarray,
    label: str,
) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(preds, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M19DiagnosticsError(f"{label}: invalid predictions at {key}")
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    score = fold_registry_concordance(times, arr, events)
    expected = meta["expected"]
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise M19DiagnosticsError(f"{label}: fold count mismatch {field}")
    return float(score.c_index)


def _primary(rows: Mapping[tuple[int, int], float]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = defaultdict(list)
    for (seed, _fold), value in rows.items():
        by_rep[int(seed)].append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    return float(np.mean(list(rep_means.values()))), rep_means


def aggregate_primary(context: Any, fold_scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if set(fold_scores) != set(keys):
        raise M19DiagnosticsError("Primary fold scores incomplete")
    ordered = {key: float(fold_scores[key]) for key in keys}
    primary, rep_means = _primary(ordered)
    weights = np.asarray(
        [int(context.fold_index[k]["expected"]["comparable_pairs"]) for k in keys], dtype=float
    )
    vals = np.asarray([ordered[k] for k in keys], dtype=float)
    pair_weighted = float(np.sum(weights * vals) / np.sum(weights))
    return {
        "primary_c_index": float(primary),
        "repeat_means": {str(k): v for k, v in sorted(rep_means.items())},
        "fold_scores": {f"{k[0]}:{k[1]}": ordered[k] for k in keys},
        "fold_sd_ddof1": float(np.std(vals, ddof=1)),
        "fold_min": float(np.min(vals)),
        "fold_max": float(np.max(vals)),
        "fold_range": float(np.max(vals) - np.min(vals)),
        "pair_count_weighted_sensitivity": pair_weighted,
        "fold_count": int(len(keys)),
        "repeat_count": int(len(rep_means)),
        "comparable_pairs_total": int(weights.sum()),
    }


def paired_delta_summary(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    c_folds = {k: float(v) for k, v in candidate["fold_scores"].items()}
    r_folds = {k: float(v) for k, v in reference["fold_scores"].items()}
    if set(c_folds) != set(r_folds):
        raise M19DiagnosticsError("Paired fold sets differ")
    deltas = {k: c_folds[k] - r_folds[k] for k in sorted(c_folds)}
    wins = sum(1 for v in deltas.values() if v > tolerance)
    losses = sum(1 for v in deltas.values() if v < -tolerance)
    ties = len(deltas) - wins - losses
    nonneg = sum(1 for v in deltas.values() if v >= -tolerance)
    by_rep: dict[str, list[float]] = defaultdict(list)
    for k, v in deltas.items():
        by_rep[k.split(":")[0]].append(v)
    repeat_deltas = {rep: float(np.mean(vals)) for rep, vals in sorted(by_rep.items())}
    return {
        "observed_primary_delta": float(candidate["primary_c_index"] - reference["primary_c_index"]),
        "fold_deltas": deltas,
        "fold_wins": int(wins),
        "fold_losses": int(losses),
        "fold_ties": int(ties),
        "nonnegative_folds": int(nonneg),
        "repeat_delta_means": repeat_deltas,
        "positive_repeat_deltas": int(sum(1 for v in repeat_deltas.values() if v > 0.0)),
        "fold_delta_mean": float(np.mean(list(deltas.values()))),
        "fold_delta_sd_ddof1": float(np.std(list(deltas.values()), ddof=1)),
    }


# ---------------------------------------------------------------------------
# Generic paired patient-level bootstrap with common weights (multi-model)
# ---------------------------------------------------------------------------


def paired_patient_bootstrap_multi(
    *,
    development_ids: Sequence[str],
    event: Sequence[int],
    time: Sequence[float],
    strata: Sequence[str],
    fold_specs: Sequence[Mapping[str, Any]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    contrast_specs: Sequence[Mapping[str, Any]] = (),
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    chunk_size: int = 100,
) -> dict[str, Any]:
    """Fixed-OOF paired stratified patient bootstrap with common weights.

    Returns per-model primary summaries plus pairwise delta CIs and arbitrary
    linear-combination contrast CIs (e.g. factorial interaction).
    """
    sorted_ids, weights = build_bootstrap_weights(
        [str(p) for p in development_ids], [str(s) for s in strata], n_resamples=n_resamples, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    models = [str(m) for m in model_ids]
    fold_records: list[dict[str, Any]] = []
    for spec in fold_specs:
        val_ids = [str(p) for p in spec["validation_ids"]]
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        ev = np.asarray(spec["event"], dtype=int)
        tm = np.asarray(spec["time"], dtype=float)
        a_idx, b_idx = build_comparable_pairs(ev, tm)
        if len(a_idx) == 0:
            raise M19DiagnosticsError("Fold has no comparable pairs for bootstrap")
        conc: dict[str, np.ndarray] = {}
        tie: dict[str, np.ndarray] = {}
        for m in models:
            pred = np.asarray(spec["predictions_by_model"][m], dtype=float).reshape(-1)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M19DiagnosticsError(f"Invalid bootstrap predictions for {m}")
            pa, pb = pred[a_idx], pred[b_idx]
            conc[m] = (pb < pa).astype(np.float64)
            tie[m] = (pb == pa).astype(np.float64)
        fold_records.append(
            {
                "repeat_index": int(spec["repeat_index"]),
                "outer_fold": int(spec["outer_fold"]),
                "dev_idx": dev_idx,
                "a_idx": a_idx,
                "b_idx": b_idx,
                "conc": conc,
                "tie": tie,
                "n_pairs": int(len(a_idx)),
            }
        )
    n_folds = len(fold_records)
    folds_per_rep = len(fold_records) // 3 if len(fold_records) % 3 == 0 else 5
    fold_c: dict[str, np.ndarray] = {m: np.full((n_resamples, n_folds), np.nan, dtype=float) for m in models}
    denom_all = np.zeros((n_resamples, n_folds), dtype=float)
    chunk_ranges = [(s, min(s + chunk_size, n_resamples)) for s in range(0, n_resamples, chunk_size)]
    for fi, rec in enumerate(fold_records):
        idx_dev = rec["dev_idx"]
        a_idx, b_idx = rec["a_idx"], rec["b_idx"]
        for start, end in chunk_ranges:
            w_chunk = weights[start:end, :][:, idx_dev].astype(np.float64)
            pair_w = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom = pair_w.sum(axis=1)
            denom_all[start:end, fi] = denom
            pos = denom > 0
            for m in models:
                num = pair_w @ rec["conc"][m]
                ties = pair_w @ rec["tie"][m]
                vals = np.full(end - start, np.nan, dtype=float)
                vals[pos] = (num[pos] + 0.5 * ties[pos]) / denom[pos]
                fold_c[m][start:end, fi] = vals
    valid_mask = np.isfinite(denom_all).all(axis=1) & (denom_all > 0).all(axis=1)
    valid_replicates = int(valid_mask.sum())
    if valid_replicates == 0:
        raise M19DiagnosticsError("All bootstrap replicates degenerate")
    repeat_indices = np.asarray([r["repeat_index"] for r in fold_records], dtype=int)
    repeat_groups = sorted(set(int(r) for r in repeat_indices))
    if len(repeat_groups) != 3:
        raise M19DiagnosticsError("Expected three repeated CV blocks in bootstrap")
    primary_boot: dict[str, np.ndarray] = {}
    for m in models:
        rep_means = []
        for r in repeat_groups:
            cols = np.where(repeat_indices == r)[0]
            rep_means.append(np.mean(fold_c[m][valid_mask][:, cols], axis=1))
        primary_boot[m] = np.mean(np.stack(rep_means, axis=1), axis=1)

    def summarize_series(series: np.ndarray) -> dict[str, Any]:
        vals = series[np.isfinite(series)]
        low, high = np.percentile(vals, [2.5, 97.5])
        return {
            "mean": float(np.mean(vals)),
            "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "probability_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
            "requested_replicates": int(n_resamples),
            "skipped_replicates": int(n_resamples - len(vals)),
        }

    model_summary = {m: summarize_series(primary_boot[m]) for m in models}
    comparison_results = []
    for cand, comp in comparisons:
        if cand not in primary_boot or comp not in primary_boot:
            raise M19DiagnosticsError("Unknown bootstrap comparison model")
        series = primary_boot[cand] - primary_boot[comp]
        item = {
            "candidate": str(cand),
            "comparator": str(comp),
            "direction": "candidate_minus_comparator",
            **summarize_series(series),
        }
        comparison_results.append(item)
    contrast_results = []
    for spec in contrast_specs:
        coeffs: Mapping[str, float] = spec["coefficients"]
        series = np.zeros(n_resamples, dtype=float)
        for m, coef in coeffs.items():
            if m not in primary_boot:
                raise M19DiagnosticsError(f"Unknown model in contrast: {m}")
            series = series + float(coef) * primary_boot[m]
        contrast_results.append(
            {
                "contrast_id": str(spec["contrast_id"]),
                "definition": str(spec.get("definition", "")),
                "coefficients": {str(k): float(v) for k, v in coeffs.items()},
                **summarize_series(series),
            }
        )
    observed: dict[str, float] = {}
    for spec in fold_specs:
        for m in models:
            pass
    return {
        "schema_version": "m19-paired-bootstrap-v1",
        "method": "paired patient-level stratified bootstrap on fixed OOF predictions with common weights across all models, candidates, repeats and domains",
        "resampling_unit": "USUBJID; all outcomes, fold memberships, predictions and folds move with patient",
        "stratification": "accepted M3 event-status x observed-time stratum labels",
        "paired_candidate_comparator_resamples": True,
        "common_weights_across_models_and_repeats": True,
        "within_fold_pair_structure_preserved": True,
        "fixed_oof_resampling_not_refitting_or_selection": True,
        "bootstrap_replicates": int(n_resamples),
        "valid_replicates": valid_replicates,
        "skipped_degenerate_replicates": int(n_resamples - valid_replicates),
        "seed": int(seed),
        "models": model_summary,
        "comparisons": comparison_results,
        "contrasts": contrast_results,
        "limitations": [
            "Exploratory research on repeatedly used frozen development folds; folds are dependent and not independent confirmation.",
            "Fixed-OOF bootstrap excludes refitting, prior candidate selection, preprocessing-estimation and hidden-population uncertainty.",
            "Bootstrap frequencies are descriptive frequencies, never posterior probabilities.",
            "Repeated CV repeats overlap and are not independent population samples.",
        ],
    }


# ---------------------------------------------------------------------------
# Complementarity and margin-band diagnostics
# ---------------------------------------------------------------------------


def complementarity_against_reference(
    context: Any,
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[int, int], Sequence[float]]],
    reference_id: str = "REF_K03",
) -> dict[str, Any]:
    by_candidate: dict[str, Any] = {}
    keys = sorted(context.fold_index)
    for cid, fold_preds in predictions_by_model.items():
        rows = []
        total_pairs = disagreement = 0
        recovered_sum = lost_sum = 0.0
        cand_conc_weighted = ref_conc_weighted = 0.0
        strict_rec = strict_lost = 0
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            cand = np.asarray(fold_preds[key], dtype=float).reshape(-1)
            ref = np.asarray(predictions_by_model[reference_id][key], dtype=float).reshape(-1)
            if len(cand) != len(val_ids) or len(ref) != len(val_ids):
                raise M19DiagnosticsError(f"Complementarity prediction length mismatch {cid}:{key}")
            if cid == reference_id:
                sp = 1.0
                kt = 1.0
            else:
                sp = within_fold_spearman(cand, ref)
                if len(cand) < 2 or float(np.std(cand)) == 0.0 or float(np.std(ref)) == 0.0:
                    kt = None
                else:
                    kt_val = kendalltau(cand, ref, variant="b").statistic
                    kt = float(kt_val) if kt_val is not None and math.isfinite(float(kt_val)) else None
            comp = pair_complementarity_metrics(candidate=cand, reference=ref, event=events, time=times)
            rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "n_patients": len(val_ids),
                    "within_fold_spearman_with_reference": sp,
                    "within_fold_kendall_tau_b_with_reference": kt,
                    **comp,
                }
            )
            total_pairs += int(comp["total_comparable_pairs"])
            disagreement += int(comp["pair_ranking_disagreement_count"])
            recovered_sum += float(comp["concordant_pairs_recovered_equivalent"])
            lost_sum += float(comp["concordant_pairs_lost_equivalent"])
            cand_conc_weighted += float(comp["candidate_concordance_on_ranking_disagreement_pairs"] or 0.0) * int(
                comp["pair_ranking_disagreement_count"]
            )
            ref_conc_weighted += float(comp["reference_concordance_on_ranking_disagreement_pairs"] or 0.0) * int(
                comp["pair_ranking_disagreement_count"]
            )
            strict_rec += int(comp["strictly_recovered_pairs"])
            strict_lost += int(comp["strictly_lost_pairs"])
        sps = [r["within_fold_spearman_with_reference"] for r in rows if r["within_fold_spearman_with_reference"] is not None]
        kts = [r["within_fold_kendall_tau_b_with_reference"] for r in rows if r["within_fold_kendall_tau_b_with_reference"] is not None]
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": reference_id,
            "fold_count": len(rows),
            "mean_within_fold_spearman_vs_reference": float(np.mean(sps)) if sps else None,
            "min_within_fold_spearman_vs_reference": float(np.min(sps)) if sps else None,
            "max_within_fold_spearman_vs_reference": float(np.max(sps)) if sps else None,
            "mean_within_fold_kendall_tau_b_vs_reference": float(np.mean(kts)) if kts else None,
            "total_comparable_pairs": int(total_pairs),
            "total_disagreement_pairs": int(disagreement),
            "fraction_comparable_pairs_with_rank_disagreement": float(disagreement / total_pairs) if total_pairs else None,
            "concordant_pairs_recovered_equivalent_total": float(recovered_sum),
            "concordant_pairs_lost_equivalent_total": float(lost_sum),
            "net_concordance_change_equivalent_pairs_total": float(recovered_sum - lost_sum),
            "strictly_recovered_pairs_total": int(strict_rec),
            "strictly_lost_pairs_total": int(strict_lost),
            "candidate_concordance_on_reference_disagreement_pairs_pooled": (
                float(cand_conc_weighted / disagreement) if disagreement else None
            ),
            "reference_concordance_on_disagreement_pairs_pooled": (
                float(ref_conc_weighted / disagreement) if disagreement else None
            ),
            "fold_details": rows,
        }
    return {
        "schema_version": "m19-complementarity-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "primary_reference": reference_id,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "comparable_pair_convention": "accepted official lifelines-compatible comparable pairs (earlier observed event vs later event/censored)",
            "no_ensemble_weight_optimization": True,
        },
        "by_candidate": by_candidate,
        "limitations": [
            "Complementarity metrics are descriptive development-partition analyses; no weights were optimized and no trial performance is implied.",
        ],
    }


def margin_band_diagnostics(
    *,
    k03: Sequence[float] | np.ndarray,
    candidate: Sequence[float] | np.ndarray,
    event: Sequence[int],
    time: Sequence[float],
) -> dict[str, Any]:
    k = np.asarray(k03, dtype=float).reshape(-1)
    c = np.asarray(candidate, dtype=float).reshape(-1)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) == 0:
        raise M19DiagnosticsError("Margin-band diagnostics require comparable pairs")
    dk = k[a_idx] - k[b_idx]
    dc = c[a_idx] - c[b_idx]
    abs_k03_margin = np.abs(dk)
    sk = (dk > 0.0).astype(float) + 0.5 * (dk == 0.0).astype(float)
    sc = (dc > 0.0).astype(float) + 0.5 * (dc == 0.0).astype(float)
    bands: dict[str, Any] = {}
    for j in range(len(MARGIN_BAND_LABELS)):
        lo, hi = MARGIN_BAND_EDGES[j], MARGIN_BAND_EDGES[j + 1]
        if math.isinf(hi):
            mask = (abs_k03_margin >= lo)
        else:
            mask = (abs_k03_margin >= lo) & (abs_k03_margin < hi)
        n_pairs = int(mask.sum())
        if n_pairs == 0:
            bands[MARGIN_BAND_LABELS[j]] = {
                "band": MARGIN_BAND_LABELS[j],
                "n_pairs": 0,
                "k03_concordance": None,
                "candidate_concordance": None,
                "delta": None,
                "recovered_equivalent": 0.0,
                "lost_equivalent": 0.0,
                "net_equivalent": 0.0,
            }
            continue
        sk_b = sk[mask]
        sc_b = sc[mask]
        recovered = float(np.sum(np.maximum(sc_b - sk_b, 0.0)))
        lost = float(np.sum(np.maximum(sk_b - sc_b, 0.0)))
        bands[MARGIN_BAND_LABELS[j]] = {
            "band": MARGIN_BAND_LABELS[j],
            "n_pairs": n_pairs,
            "k03_concordance": float(np.mean(sk_b)),
            "candidate_concordance": float(np.mean(sc_b)),
            "delta": float(np.mean(sc_b) - np.mean(sk_b)),
            "recovered_equivalent": recovered,
            "lost_equivalent": lost,
            "net_equivalent": float(recovered - lost),
            "reordered_fraction": float(
                np.mean(((dc[mask] > 0) != (dk[mask] > 0)) | ((dc[mask] < 0) != (dk[mask] < 0)))
            ),
        }
    return {
        "total_comparable_pairs": int(len(a_idx)),
        "bands": bands,
        "definition": "absolute original K03 pair-margin |k03_i - k03_j| fixed diagnostic bands; cannot drive selection, gating or threshold optimization",
    }


# ---------------------------------------------------------------------------
# Domain diagnostics
# ---------------------------------------------------------------------------


def domain_diagnostics(
    context: Any,
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[int, int], Sequence[float]]],
    model_ids: Sequence[str],
    reference_id: str = "REF_K03",
) -> dict[str, Any]:
    domain_names = list(context.domain_records.keys())
    keys = sorted(context.fold_index)
    dev_index = {pid: i for i, pid in enumerate(context.dev_ids)}
    # Evaluate fixed within-domain fold diagnostics using identical eligible masks.
    per_model: dict[str, Any] = {}
    domain_support = {d: dict(context.domain_records[d]) for d in domain_names}
    record_rows: list[dict[str, Any]] = []
    for cid in model_ids:
        model_domains: dict[str, Any] = {}
        for domain in domain_names:
            mask = np.asarray(context.domain_masks[domain], dtype=bool)
            fold_rows = []
            repeat_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for key in keys:
                meta = context.fold_index[key]
                val_ids = list(meta["val_ids"])
                idx = [dev_index[p] for p in val_ids]
                sub = mask[idx]
                if not bool(sub.any()):
                    continue
                ids_sub = [p for p, keep in zip(val_ids, sub) if keep]
                times = np.asarray([context.dev_target_lookup[p][1] for p in ids_sub], dtype=float)
                events = np.asarray([context.dev_target_lookup[p][0] for p in ids_sub], dtype=int)
                preds_all = np.asarray(predictions_by_model[cid][key], dtype=float).reshape(-1)
                preds = np.asarray(
                    [p for p, keep in zip(preds_all, sub) if keep], dtype=float
                )
                if int(events.sum()) == 0:
                    continue
                score = within_study_concordance(
                    times, preds, events, minimum_event_time=99.0
                )
                if int(score.comparable_pairs) == 0:
                    continue
                row = {
                    "repeat_index": int(meta["repeat_index"]),
                    "repeat_seed": int(meta["repeat_seed"]),
                    "outer_fold": int(meta["outer_fold"]),
                    "c_index": float(score.c_index),
                    "comparable_pairs": int(score.comparable_pairs),
                    "n_patients": int(score.n),
                    "events": int(score.events),
                    "censored": int(score.censored),
                }
                fold_rows.append(row)
                repeat_groups[int(meta["repeat_index"])].append(row)
            repeat_summaries = []
            for ri in sorted(repeat_groups):
                entries = repeat_groups[ri]
                repeat_summaries.append(
                    {
                        "repeat_index": int(ri),
                        "repeat_seed": int(context.fold_index[keys[0]]["repeat_seed"]) if False else int(entries[0]["repeat_seed"]),
                        "valid_fold_count": len(entries),
                        "expected_fold_count": 5,
                        "mean_subgroup_c_index": float(np.mean([e["c_index"] for e in entries])),
                        "fold_entries": entries,
                    }
                )
            avail = [r["mean_subgroup_c_index"] for r in repeat_summaries]
            model_domains[domain] = {
                "domain": domain,
                "mean_of_repeat_domain_c_indices": float(np.mean(avail)) if avail else None,
                "repeat_summaries": repeat_summaries,
                "valid_fold_count_total": len(fold_rows),
                "expected_fold_count_total": len(keys),
                "full_fold_support": len(fold_rows) == len(keys),
            }
        per_model[cid] = model_domains
    macro: dict[str, Any] = {}
    for cid in model_ids:
        vals = [per_model[cid][d]["mean_of_repeat_domain_c_indices"] for d in domain_names]
        if any(v is None for v in vals):
            raise M19DiagnosticsError(f"Incomplete eligible domain support for {cid}")
        macro[cid] = float(np.mean(vals))
    ref_domain = {d: per_model[reference_id][d]["mean_of_repeat_domain_c_indices"] for d in domain_names}
    # Build records for accepted paired domain macro bootstrap.
    all_models = list(model_ids)
    for domain in domain_names:
        mask = np.asarray(context.domain_masks[domain], dtype=bool)
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            idx = [dev_index[p] for p in val_ids]
            sub = mask[idx]
            if not bool(sub.any()):
                continue
            ids_sub = [p for p, keep in zip(val_ids, sub) if keep]
            events_sub = [int(context.dev_target_lookup[p][0]) for p in ids_sub]
            times_sub = [float(context.dev_target_lookup[p][1]) for p in ids_sub]
            if sum(events_sub) == 0:
                continue
            a_local, b_local = build_comparable_pairs(np.asarray(events_sub), np.asarray(times_sub))
            if len(a_local) == 0:
                continue
            preds_dict = {}
            for cid in all_models:
                arr = np.asarray(predictions_by_model[cid][key], dtype=float).reshape(-1)
                preds_dict[cid] = [float(v) for v, keep in zip(arr, sub) if keep]
            record_rows.append(
                {
                    "domain": domain,
                    "repeat_seed": int(meta["repeat_seed"]),
                    "outer_fold": int(meta["outer_fold"]),
                    "patient_ids": ids_sub,
                    "events": events_sub,
                    "times": times_sub,
                    "predictions": preds_dict,
                }
            )
    comparison_pairs = []
    for cid in model_ids:
        if cid != reference_id:
            comparison_pairs.append((cid, reference_id))
    for a, b in (("M19_A02_COX_TOX_ONLY", "M19_A01_BOTH_TOX_CONTROL"), ("M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY"), ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL"), ("M19_B01_LINEAR_TOX", "M19_B03_XGB_TOX")):
        if a in model_ids and b in model_ids:
            comparison_pairs.append((a, b))
    # De-duplicate pairs preserving order.
    seen_pairs: set[tuple[str, str]] = set()
    unique_pairs = []
    for p in comparison_pairs:
        if p not in seen_pairs:
            unique_pairs.append(p)
            seen_pairs.add(p)
    domain_boot = paired_domain_macro_bootstrap(
        development_ids=context.dev_ids,
        strata_by_id=context.strata_by_id,
        records=record_rows,
        model_ids=all_models,
        comparisons=unique_pairs,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        chunk_size=80,
    )
    per_candidate = {}
    for cid in model_ids:
        domain_c = {d: float(per_model[cid][d]["mean_of_repeat_domain_c_indices"]) for d in domain_names}
        domain_deltas = {d: float(domain_c[d] - ref_domain[d]) for d in domain_names}
        vals = [domain_c[d] for d in domain_names]
        worst_domain = min(domain_names, key=lambda d: (domain_c[d], d))
        worst_delta_domain = min(domain_names, key=lambda d: (domain_deltas[d], d))
        # Repeat-level macro deltas vs reference.
        repeat_macro: dict[str, dict[str, float]] = {}
        for ri in range(3):
            rep_vals_c, rep_vals_r = [], []
            for d in domain_names:
                rows_c = per_model[cid][d]["repeat_summaries"]
                rows_r = per_model[reference_id][d]["repeat_summaries"]
                entry_c = next((r for r in rows_c if int(r["repeat_index"]) == ri), None)
                entry_r = next((r for r in rows_r if int(r["repeat_index"]) == ri), None)
                if entry_c and entry_r:
                    rep_vals_c.append(entry_c["mean_subgroup_c_index"])
                    rep_vals_r.append(entry_r["mean_subgroup_c_index"])
            repeat_macro[str(ri)] = {
                "macro_domain_c_index": float(np.mean(rep_vals_c)),
                "macro_domain_delta_vs_k03": float(np.mean(rep_vals_c) - np.mean(rep_vals_r)),
                "domain_count": len(rep_vals_c),
            }
        positive_repeat_deltas = sum(
            1 for v in repeat_macro.values() if v["macro_domain_delta_vs_k03"] > 0.0
        )
        # Leave-one-domain-out macro delta (of domain-primary deltas).
        loo = {}
        for d in domain_names:
            remaining = [domain_deltas[x] for x in domain_names if x != d]
            loo[d] = float(np.mean(remaining)) if remaining else None
        positive_domain_fraction = float(sum(1 for v in domain_deltas.values() if v > 0.0) / len(domain_names))
        per_candidate[cid] = {
            "macro_domain_c_index": float(np.mean(vals)),
            "macro_domain_delta_vs_k03": float(np.mean(vals) - np.mean(list(ref_domain.values()))),
            "worst_domain": worst_domain,
            "worst_domain_c_index": float(domain_c[worst_domain]),
            "worst_domain_delta_vs_k03": float(domain_deltas[worst_domain]),
            "worst_delta_domain": worst_delta_domain,
            "worst_delta_domain_delta_vs_k03": float(domain_deltas[worst_delta_domain]),
            "domain_c_index": domain_c,
            "domain_deltas_vs_k03": domain_deltas,
            "positive_domain_count": int(sum(1 for v in domain_deltas.values() if v > 0.0)),
            "positive_domain_fraction": positive_domain_fraction,
            "repeat_macro_deltas_vs_k03": repeat_macro,
            "positive_repeat_macro_deltas": int(positive_repeat_deltas),
            "leave_one_domain_out_macro_delta_min": float(min(v for v in loo.values() if v is not None)),
            "leave_one_domain_out_macro_delta_max": float(max(v for v in loo.values() if v is not None)),
            "leave_one_domain_out_positive_all": bool(all(v is not None and v > 0.0 for v in loo.values())),
            "leave_one_domain_out_deltas": loo,
            "worst_eligible_domain": worst_domain,
        }
    # Difference in worst eligible domain C-index vs K03.
    ref_worst = min(ref_domain, key=lambda d: (ref_domain[d], d))
    for cid in model_ids:
        per_candidate[cid]["separate_worst_domain_difference_vs_k03"] = float(
            per_candidate[cid]["worst_domain_c_index"] - ref_domain[ref_worst]
        )
    return {
        "schema_version": "m19-domain-results-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "metric": "within-domain registry Harrell C-index on fixed M3 outer folds; macro average = equal-weight mean over ten predeclared M18 clinical environments",
        "domain_definitions_source": "accepted M8C/M18 outcome-independent clinical pseudo-domain protocol (five axes, both sides)",
        "domain_eligibility_rule": "identical fixed patient/fold/domain masks for all matched comparisons; all ten M18 environments eligible on frozen development partition",
        "domain_support": domain_support,
        "per_candidate": per_candidate,
        "reference_worst_domain": ref_worst,
        "reference_worst_domain_c_index": float(ref_domain[ref_worst]),
        "paired_domain_macro_bootstrap": domain_boot,
        "limitations": [
            "Overlapping clinical environments are registry proxies, not independent trial populations.",
            "Equal-domain macro averages are descriptive population-shift proxies; no trial performance or combined-score estimate is implied.",
            "All ten domains use identical eligibility masks across models to avoid denominator mixing.",
        ],
    }
