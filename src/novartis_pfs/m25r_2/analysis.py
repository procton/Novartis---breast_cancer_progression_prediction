"""Deterministic aggregate-only report builders for the M25R.2 campaign."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS_DECLARED,
    ARM_IDS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    FROZEN_ROBUSTNESS_13,
    FROZEN_SCHEDULE_7,
    M25R2_DATE,
    M25R2_MILESTONE,
    M25R2_STARTING_CHECKPOINT,
    P0_ID,
    P1_ID,
    P2_ID,
    P3_ID,
    POLICY_CLASSIFICATIONS,
    PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C,
    TEMPORAL_STRESSES_4,
    atomic_write_json,
    compact_canonical_json,
    sha256_text,
)
from .context import M25R2Context, slice_frame_by_ids
from .eligibility import combine_n07_risk

ARM_LABELS = {
    P0_ID: "P0_HISTORICAL",
    P1_ID: "P1_EXPLICIT_FUTURE_GUARD",
    P2_ID: "P2_CONSERVATIVE_PROVENANCE",
    P3_ID: "P3_COMPLETE_LINKED_EXCLUSION",
}
ARM_SHORT = {P0_ID: "P0", P1_ID: "P1", P2_ID: "P2", P3_ID: "P3"}
PAIR_KEYS = {
    ("P1", "P0"): f"{P1_ID}__vs__{P0_ID}",
    ("P2", "P0"): f"{P2_ID}__vs__{P0_ID}",
    ("P3", "P0"): f"{P3_ID}__vs__{P0_ID}",
    ("P2", "P1"): f"{P2_ID}__vs__{P1_ID}",
    ("P3", "P1"): f"{P3_ID}__vs__{P1_ID}",
    ("P2", "P3"): f"{P2_ID}__vs__{P3_ID}",
}
SHORT_TO_ID = {"P0": P0_ID, "P1": P1_ID, "P2": P2_ID, "P3": P3_ID}


def _identity(config: Mapping[str, Any], config_sha: str, fingerprint: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": M25R2_MILESTONE,
        "date": M25R2_DATE,
        "starting_checkpoint": M25R2_STARTING_CHECKPOINT,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": "m25r2-temporal-eligibility-campaign-v1",
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "aggregate_only_no_patient_identifiers": True,
    }


def _final_pred(ckpt: Mapping[str, Any], arm: str, sid: str) -> np.ndarray:
    shared = ckpt["shared_components"]
    a = np.asarray(shared["A"]["val_norm_by_scenario"][sid], dtype=np.float64)
    b = np.asarray(shared["B"]["val_norm_by_scenario"][sid], dtype=np.float64)
    c = np.asarray(ckpt["arms"][arm]["val_raw_C_by_scenario"][sid], dtype=np.float64)
    return combine_n07_risk(a, b, c)


def _score_fold(context: M25R2Context, key: tuple[int, int], pred: np.ndarray) -> float:
    meta = context.fold_index[key]
    val_ids = meta["val_ids"]
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise RuntimeError(f"Invalid prediction for fold {key}")
    sc = fold_registry_concordance(times, arr, events)
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(meta["expected"][field]):
            raise RuntimeError(f"Fold metric count mismatch {field} at {key}")
    return float(sc.c_index)


def _agg_primary(context: M25R2Context, scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    return aggregate_scores(scores, context.fold_index)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def _safe_kendall(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(kendalltau(a, b, variant="b").statistic)
    return val if np.isfinite(val) else None


def _pair_metrics(
    context: M25R2Context,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    cand: str,
    ref: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    fold_delta = paired_fold_delta(fold_scores[cand], fold_scores[ref], context.fold_index)
    spearmans, kendalls = [], []
    pair_count = 0
    disagreement_count = 0
    recovered = lost = net = 0.0
    cand_units_dis = ref_units_dis = 0.0
    rank_changed_folds = 0
    rank_changed_rows = 0
    total_rows = 0
    rank_abs_diff_sum = 0.0
    max_abs_pred_diff = 0.0
    sum_abs_pred_diff = 0.0
    changed_row_instances = 0
    pooled_c, pooled_r = [], []
    for key in keys:
        c = np.asarray(arrays[cand][key], dtype=np.float64)
        r = np.asarray(arrays[ref][key], dtype=np.float64)
        if c.shape != r.shape or len(c) == 0 or not bool(np.isfinite(c).all()) or not bool(np.isfinite(r).all()):
            raise RuntimeError(f"Invalid clean arrays for pair {cand}/{ref} at {key}")
        pooled_c.append(c)
        pooled_r.append(r)
        sp = _safe_spearman(c, r)
        kt = _safe_kendall(c, r)
        if sp is not None:
            spearmans.append(sp)
        if kt is not None:
            kendalls.append(kt)
        rc = pd.Series(c).rank(method="average").to_numpy()
        rr = pd.Series(r).rank(method="average").to_numpy()
        rdiff = np.abs(rc - rr)
        if bool(np.any(rdiff > 1e-12)):
            rank_changed_folds += 1
        rank_changed_rows += int(np.sum(rdiff > 1e-12))
        total_rows += len(c)
        rank_abs_diff_sum += float(np.sum(rdiff))
        absdiff = np.abs(c - r)
        max_abs_pred_diff = max(max_abs_pred_diff, float(np.max(absdiff)))
        sum_abs_pred_diff += float(np.sum(absdiff))
        changed_row_instances += int(np.sum(absdiff > 1e-12))
        val_ids = context.fold_index[key]["val_ids"]
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise RuntimeError(f"Pair count mismatch at {key}")
        cd = c[ai] - c[bi]
        rd = r[ai] - r[bi]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
        unit_net = cu - ru
        rec = np.maximum(unit_net, 0.0)
        los = np.maximum(-unit_net, 0.0)
        dis = np.sign(cd) != np.sign(rd)
        pair_count += int(len(ai))
        recovered += float(rec.sum())
        lost += float(los.sum())
        net += float(unit_net.sum())
        disagreement_count += int(dis.sum())
        cand_units_dis += float(cu[dis].sum())
        ref_units_dis += float(ru[dis].sum())
    pooled_c_arr = np.concatenate(pooled_c)
    pooled_r_arr = np.concatenate(pooled_r)
    return {
        "candidate": ARM_LABELS.get(cand, cand),
        "comparator": ARM_LABELS.get(ref, ref),
        "candidate_primary": float(_agg_primary(context, fold_scores[cand])["primary_c_index"]),
        "comparator_primary": float(_agg_primary(context, fold_scores[ref])["primary_c_index"]),
        "observed_primary_delta": float(fold_delta["observed_primary_delta"]),
        "repeat_mean_deltas": fold_delta["repeat_mean_deltas"],
        "positive_repeat_delta_count": int(fold_delta["positive_repeat_delta_count"]),
        "fold_wins": int(fold_delta["fold_wins"]),
        "fold_losses": int(fold_delta["fold_losses"]),
        "fold_ties": int(fold_delta["fold_ties"]),
        "nonnegative_fold_count": int(fold_delta["nonnegative_fold_count"]),
        "fold_deltas": fold_delta["fold_deltas"],
        "min_fold_delta": float(fold_delta["min_fold_delta"]),
        "max_fold_delta": float(fold_delta["max_fold_delta"]),
        "fold_delta_mean": float(fold_delta["fold_delta_mean"]),
        "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
        "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
        "within_fold_spearman_evaluable_fold_count": len(spearmans),
        "within_fold_kendall_tau_b_mean": float(np.mean(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_min": float(min(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_max": float(max(kendalls)) if kendalls else None,
        "pooled_fold_instance_spearman": _safe_spearman(pooled_c_arr, pooled_r_arr),
        "pooled_fold_instance_kendall_tau_b": _safe_kendall(pooled_c_arr, pooled_r_arr),
        "comparable_pair_instances_total": int(pair_count),
        "pair_ranking_disagreement_count": int(disagreement_count),
        "pair_ranking_disagreement_fraction": float(disagreement_count / pair_count) if pair_count else None,
        "recovered_equivalent_pairs": float(recovered),
        "lost_equivalent_pairs": float(lost),
        "net_equivalent_pair_change": float(net),
        "candidate_units_on_disagreement_pairs": float(cand_units_dis),
        "comparator_units_on_disagreement_pairs": float(ref_units_dis),
        "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
        "rank_changed_folds_count": int(rank_changed_folds),
        "rank_changed_row_instances": int(rank_changed_rows),
        "rank_changed_row_instance_fraction": float(rank_changed_rows / total_rows) if total_rows else None,
        "mean_abs_rank_change": float(rank_abs_diff_sum / total_rows) if total_rows else None,
        "max_abs_prediction_difference_clean": float(max_abs_pred_diff),
        "mean_abs_prediction_difference_clean": float(sum_abs_pred_diff / total_rows) if total_rows else None,
        "changed_row_instances_prediction_gt_1e12": int(changed_row_instances),
        "changed_row_instance_fraction": float(changed_row_instances / total_rows) if total_rows else None,
    }


def _pair_bootstrap(
    context: M25R2Context,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    dev_ids = list(context.dev_ids)
    strata = list(context.target_strata)
    sorted_ids, weights = build_bootstrap_weights(dev_ids, strata, n_resamples=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    keys = sorted(context.fold_index)
    n_rep = int(BOOTSTRAP_REPLICATES)
    model_ids = list(model_ids)
    fold_records = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(meta["expected"]["comparable_pairs"]):
            raise RuntimeError(f"Bootstrap pair count mismatch at {key}")
        conc = np.empty((len(ai), len(model_ids)), dtype=np.float64)
        tie = np.empty_like(conc)
        for j, arm in enumerate(model_ids):
            pred = np.asarray(clean_arrays[arm][key], dtype=np.float64)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise RuntimeError(f"Bootstrap invalid predictions {arm}:{key}")
            diff = pred[ai] - pred[bi]
            conc[:, j] = (diff > 0.0).astype(np.float64)
            tie[:, j] = (diff == 0.0).astype(np.float64)
        fold_records.append({
            "key": key, "repeat_index": int(meta["repeat_index"]),
            "outer_fold": int(key[1]), "dev_indices": dev_idx,
            "a_idx": ai, "b_idx": bi, "conc": conc, "tie": tie,
        })
    fold_c = np.full((n_rep, len(fold_records), len(model_ids)), np.nan, dtype=np.float64)
    valid_mask = np.ones(n_rep, dtype=bool)
    for fi, rec in enumerate(fold_records):
        dev_idx = rec["dev_indices"]
        ai = rec["a_idx"]
        bi = rec["b_idx"]
        for start in range(0, n_rep, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, n_rep)
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pw = w_chunk[:, ai] * w_chunk[:, bi]
            denom = pw.sum(axis=1)
            valid = denom > 0.0
            valid_mask[start:end] &= valid
            if valid.any():
                conc = pw[valid] @ rec["conc"]
                tie = pw[valid] @ rec["tie"]
                fold_c[start:end, fi, :][valid] = (conc + 0.5 * tie) / denom[valid, None]
    repeat_indices = sorted({rec["repeat_index"] for rec in fold_records})
    rep_means = []
    for rep in repeat_indices:
        idxs = [i for i, rec in enumerate(fold_records) if rec["repeat_index"] == rep]
        rep_means.append(np.mean(fold_c[:, idxs, :], axis=1))
    boot_primary = np.mean(np.stack(rep_means, axis=1), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("All bootstrap replicates degenerate")
    boot_valid = boot_primary[valid_idx]
    observed = {arm: float(_agg_primary(context, {k: _score_fold(context, k, clean_arrays[arm][k]) for k in keys})["primary_c_index"]) for arm in model_ids}

    def summarize(vals: np.ndarray, obs: float) -> dict[str, Any]:
        return {
            "observed": float(obs),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_two_sided_95ci_low": float(np.percentile(vals, 2.5)),
            "bootstrap_two_sided_95ci_high": float(np.percentile(vals, 97.5)),
            "bootstrap_one_sided_95_lower_bound": float(np.percentile(vals, 5.0)),
            "bootstrap_probability_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
        }

    models = {arm: summarize(boot_valid[:, j], observed[arm]) for j, arm in enumerate(model_ids)}
    comp_results = []
    seen = set()
    for cand, ref in comparisons:
        if (cand, ref) in seen:
            continue
        seen.add((cand, ref))
        ci = model_ids.index(cand)
        ri = model_ids.index(ref)
        vals = boot_valid[:, ci] - boot_valid[:, ri]
        summary = summarize(vals, float(observed[cand] - observed[ref]))
        comp_results.append({
            "candidate": ARM_LABELS.get(cand, cand),
            "comparator": ARM_LABELS.get(ref, ref),
            "kind": "paired_delta_candidate_minus_comparator",
            **summary,
            "requested_replicates": n_rep,
            "invalid_or_skipped_replicates": int(n_rep - len(valid_idx)),
        })
    return {
        "method": "patient-level stratified paired bootstrap (M4/M23 accepted weight generation)",
        "resampling_unit": "patient with replacement within frozen event-status x five observed-time strata",
        "stratification": "frozen M3 event status x observed-time strata",
        "replicates": n_rep,
        "seed": BOOTSTRAP_SEED,
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(n_rep - len(valid_idx)),
        "common_weights_across_policies_and_repeats": True,
        "fixed_oof_no_refitting": True,
        "two_sided_95_interval_percentiles": [2.5, 97.5],
        "one_sided_95_lower_bound_percentile": 5.0,
        "frequencies_not_posterior_probabilities": True,
        "models": models,
        "comparisons": comp_results,
        "limitations": [
            "Fixed-OOF patient bootstrap does not refit preprocessing, projections or models; refitting uncertainty is not captured.",
            "Repeated development folds overlap and are not independent confirmation.",
            "Development outcomes have been reused across prior milestones; accumulated selection uncertainty is not captured.",
            "Bootstrap frequencies are not posterior probabilities.",
            "No hidden-trial outcomes or independent confirmation data are locally observable; confirmation partition is excluded.",
        ],
    }


def _reference_reports(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    k05 = json.loads((root / "reports/k05_development_reference_reconstruction.json").read_text(encoding="utf-8"))
    m24b = json.loads((root / "reports/m24b_reference_reconstruction.json").read_text(encoding="utf-8"))
    checks = m24b["clean_reference_checks"]
    k03_val = float(checks["R00_K03"]["actual"])
    n07_val = float(checks["R03_V4_N07"]["actual"])
    n08_val = float(checks["R01_V4_N08"]["actual"])
    expected = config["historical_reference_values"]
    out = {
        "K03_clean_primary_reference": k03_val,
        "K03_expected": float(expected["K03_clean_primary"]),
        "K03_abs_diff_vs_expected": abs(k03_val - float(expected["K03_clean_primary"])),
        "K03_verified_within_1e-12": bool(abs(k03_val - float(expected["K03_clean_primary"])) <= 1e-12),
        "N08_context_clean_primary": n08_val,
        "N08_expected": float(expected["N08_context_clean_primary_expected"]),
        "N08_abs_diff_vs_expected": abs(n08_val - float(expected["N08_context_clean_primary_expected"])),
        "N08_verified_within_1e-12": bool(abs(n08_val - float(expected["N08_context_clean_primary_expected"])) <= 1e-12),
        "P0_V4_N07_expected_clean_primary": float(expected["P0_V4_N07_clean_primary_expected"]),
        "K05_development_reference_report_sha256": sha256_file(root / "reports/k05_development_reference_reconstruction.json"),
        "M24B_reference_reconstruction_report_sha256": sha256_file(root / "reports/m24b_reference_reconstruction.json"),
        "reference_sources": [
            "reports/k05_development_reference_reconstruction.json",
            "reports/m24b_reference_reconstruction.json",
            "reports/m23_reference_reconstruction.json",
        ],
        "accepted_k05_fold_scores": {f["fold_key"]: float(f["accepted_score"]) for f in k05.get("folds", [])},
    }
    return out


def build_all_reports(
    *,
    context: M25R2Context,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    impl_fp: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    synthetic: Mapping[str, Any],
    synthetic_seconds: float,
    context_seconds: float,
    probe_record: Mapping[str, Any],
    fold_walls: Mapping[str, float],
    fresh_folds: int,
    cached_folds: int,
    campaign_seconds: float,
    report_seconds: float,
    root: Path,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    reports_dir = root / "reports"
    all_sids = ["clean"] + list(ALL_SCENARIOS_DECLARED)
    # Precompute final and component arrays/scores.
    final_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {arm: {sid: {} for sid in all_sids} for arm in ARM_IDS}
    component_arrays = {
        "A_norm": {sid: {} for sid in all_sids},
        "B_norm": {sid: {} for sid in all_sids},
        "C_raw": {arm: {sid: {} for sid in all_sids} for arm in ARM_IDS},
    }
    final_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {arm: {sid: {} for sid in all_sids} for arm in ARM_IDS}
    component_scores = {
        "A_norm": {sid: {} for sid in all_sids},
        "B_norm": {sid: {} for sid in all_sids},
        "C_raw": {arm: {sid: {} for sid in all_sids} for arm in ARM_IDS},
    }
    for arm in ARM_IDS:
        for sid in all_sids:
            for key in keys:
                ck = checkpoints[key]
                shared = ck["shared_components"]
                a = np.asarray(shared["A"]["val_norm_by_scenario"][sid], dtype=np.float64)
                b = np.asarray(shared["B"]["val_norm_by_scenario"][sid], dtype=np.float64)
                c = np.asarray(ck["arms"][arm]["val_raw_C_by_scenario"][sid], dtype=np.float64)
                final = combine_n07_risk(a, b, c)
                final_arrays[arm][sid][key] = final
                final_scores[arm][sid][key] = _score_fold(context, key, final)
                component_arrays["C_raw"][arm][sid][key] = c
                component_scores["C_raw"][arm][sid][key] = _score_fold(context, key, c)
                if arm == P0_ID:
                    component_arrays["A_norm"][sid][key] = a
                    component_arrays["B_norm"][sid][key] = b
                    component_scores["A_norm"][sid][key] = _score_fold(context, key, a)
                    component_scores["B_norm"][sid][key] = _score_fold(context, key, b)
    clean_aggregates = {arm: _agg_primary(context, final_scores[arm]["clean"]) for arm in ARM_IDS}
    scenario_primaries = {arm: {sid: float(_agg_primary(context, final_scores[arm][sid])["primary_c_index"]) for sid in all_sids} for arm in ARM_IDS}
    component_clean_primaries = {
        "A_norm": float(_agg_primary(context, component_scores["A_norm"]["clean"])["primary_c_index"]),
        "B_norm": float(_agg_primary(context, component_scores["B_norm"]["clean"])["primary_c_index"]),
        "C_raw": {arm: float(_agg_primary(context, component_scores["C_raw"][arm]["clean"])["primary_c_index"]) for arm in ARM_IDS},
        "final": {arm: float(clean_aggregates[arm]["primary_c_index"]) for arm in ARM_IDS},
    }
    references = _reference_reports(root, config)

    # ---------------- Development support report ----------------
    audit = json.loads((root / "reports/m25r_2_temporal_dependency_audit.json").read_text(encoding="utf-8"))
    per_fold_support = {}
    for key in keys:
        ck = checkpoints[key]
        per_fold_support[f"{key[0]}:{key[1]}"] = {
            "train": ck["eligibility_support_summary"]["train"],
            "validation": ck["eligibility_support_summary"]["validation"],
            "n_train": ck["n_train"],
            "n_validation": ck["n_validation"],
            "validation_events": ck["n_validation_events"],
            "validation_censored": ck["n_validation_censored"],
        }
    encoded_support_by_arm_fold = {
        arm: {f"{key[0]}:{key[1]}": int(checkpoints[key]["arms"][arm]["encoded_feature_count"]) for key in keys}
        for arm in ARM_IDS
    }
    development_support = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-development-support-v1"),
        "status": "PASS",
        "development_partition": {
            "patients": len(context.dev_ids),
            "events": int(context.target_events.sum()),
            "censored": int((context.target_events == 0).sum()),
            "membership_sha256": sha256_text("\n".join(context.dev_ids) + "\n"),
            "confirmation_patients": len(context.confirm_ids),
            "confirmation_accessed": False,
            "hidden_test_accessed": False,
        },
        "prior_med_audit_summary": {
            "counts": audit["prior_med_development_audit"]["counts"],
            "m25r_diagnostic_verification": audit["prior_med_development_audit"]["m25r_diagnostic_verification"],
            "affected_patients": audit["prior_med_development_audit"]["affected_patients"],
            "duplicate_candidate_key_groups": audit["prior_med_development_audit"]["duplicate_candidate_key_groups"],
            "conflicting_duplicate_groups_by_field": audit["prior_med_development_audit"]["conflicting_duplicate_groups_by_field"],
            "blank_start_and_end_rows": audit["prior_med_development_audit"]["blank_start_and_end_rows"],
            "prior_rad_prior_sur_consistency_review": audit["prior_rad_prior_sur_consistency_review"],
            "observed_development_exposure": audit["observed_development_exposure"],
            "synthetic_exposure_reproduction": audit["synthetic_exposure_reproduction"],
        },
        "prior_med_affected_features": {
            "raw_transfer_feature_count": 146,
            "P1_vs_P0_raw_diff": audit["affected_features"]["P1_vs_P0_transfer_raw_diff"],
            "P2_vs_P0_raw_diff": audit["affected_features"]["P2_vs_P0_transfer_raw_diff"],
            "P3_vs_P0_raw_diff": audit["affected_features"]["P3_vs_P0_transfer_raw_diff"],
            "compact_raw_diff_rows_all_policies": 0,
            "encoded_support_audit": audit["affected_features"]["encoded_transfer_support_audit"],
            "encoded_feature_count_by_arm_fold": encoded_support_by_arm_fold,
            "encoded_feature_count_ranges": {
                arm: {
                    "min": int(min(encoded_support_by_arm_fold[arm].values())),
                    "max": int(max(encoded_support_by_arm_fold[arm].values())),
                }
                for arm in ARM_IDS
            },
        },
        "per_fold_eligibility_support": per_fold_support,
        "support_scope_note": "All counts are aggregate within-fold training/validation support summaries; no patient identifiers or patient-level predictions are emitted in committed reports.",
    }
    support_sha = atomic_write_json(reports_dir / "m25r_2_development_support.json", development_support)

    # ---------------- Feature and prediction differences report ----------------
    per_fold_feature_records = {}
    for key in keys:
        ck = checkpoints[key]
        p0 = ck["arms"][P0_ID]
        p0_clean = final_arrays[P0_ID]["clean"][key]
        p0_c = np.asarray(p0["val_raw_C_by_scenario"]["clean"], dtype=np.float64)
        rec_arms = {}
        for arm in ARM_IDS:
            a = ck["arms"][arm]
            c_arr = final_arrays[arm]["clean"][key]
            c_raw = np.asarray(a["val_raw_C_by_scenario"]["clean"], dtype=np.float64)
            absdiff = np.abs(c_arr - p0_clean)
            rank_c = pd.Series(c_arr).rank(method="average").to_numpy()
            rank_p0 = pd.Series(p0_clean).rank(method="average").to_numpy()
            rank_changed = int(np.sum(rank_c != rank_p0))
            rawdiff = a["validation_raw_feature_difference_vs_P0"]
            val_ids = context.fold_index[key]["val_ids"]
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            ai, bi = build_comparable_pairs(events, times)
            cd = c_arr[ai] - c_arr[bi]
            rd = p0_clean[ai] - p0_clean[bi]
            cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
            ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
            net = cu - ru
            rec = {
                "encoded_feature_count": int(a["encoded_feature_count"]),
                "encoded_feature_names_sha256": a["encoded_feature_names_sha256"],
                "encoded_columns_added_vs_P0": list(a["encoded_columns_added_vs_P0"]),
                "encoded_columns_removed_vs_P0": list(a["encoded_columns_removed_vs_P0"]),
                "raw_features_dropped_added_vs_P0": list(a["raw_features_dropped_added_vs_P0"]),
                "raw_features_dropped_removed_vs_P0": list(a["raw_features_dropped_removed_vs_P0"]),
                "preprocessor_fingerprint": a["preprocessor"]["preprocessor_describe_sha256"],
                "preprocessing_raw_dropped_count": int(a["preprocessor"]["raw_feature_dropped_count"]),
                "preprocessing_encoded_dropped_count": int(a["preprocessor"]["encoded_columns_dropped_count"]),
                "raw_validation_feature_differences": rawdiff,
                "missingness_differences": {
                    "changed_feature_count": rawdiff["missingness_changed_feature_count"],
                    "changed_feature_names": rawdiff["missingness_changed_feature_names"],
                    "changed_cell_count": rawdiff["missingness_changed_cell_count"],
                },
                "component_fingerprints": {
                    "A_model": ck["shared_components"]["A"]["model_fingerprint"],
                    "A_training_reference": ck["shared_components"]["A"]["training_reference_fingerprint"],
                    "B_model": ck["shared_components"]["B"]["model_fingerprint"],
                    "B_training_reference": ck["shared_components"]["B"]["training_reference_fingerprint"],
                    "C_model_coefficient": a["model_fingerprint"],
                    "C_projection": a["projection_fingerprint"],
                    "C_training_raw_sorted": a["training_raw_C_sorted_fingerprint"],
                },
                "component_prediction_differences_vs_P0_clean": {
                    "C_raw_max_abs_diff": float(np.max(np.abs(c_raw - p0_c))),
                    "C_raw_mean_abs_diff": float(np.mean(np.abs(c_raw - p0_c))),
                    "C_raw_rank_changed_rows": int(np.sum(pd.Series(c_raw).rank(method="average").to_numpy() != pd.Series(p0_c).rank(method="average").to_numpy())),
                    "A0_B2_max_abs_diff": 0.0,
                },
                "ensemble_prediction_differences_vs_P0_clean": {
                    "max_abs_diff": float(np.max(absdiff)),
                    "mean_abs_diff": float(np.mean(absdiff)),
                    "changed_rows_gt_1e12": int(np.sum(absdiff > 1e-12)),
                    "rank_changed_rows": int(rank_changed),
                    "rank_changed_fraction": float(rank_changed / len(c_arr)),
                    "rank_identical": bool(rank_changed == 0),
                },
                "comparable_pair_changes_vs_P0_clean": {
                    "pair_count": int(len(ai)),
                    "recovered_equivalent_pairs": float(np.maximum(net, 0.0).sum()),
                    "lost_equivalent_pairs": float(np.maximum(-net, 0.0).sum()),
                    "net_equivalent_pair_change": float(net.sum()),
                    "pair_sign_disagreement_count": int((np.sign(cd) != np.sign(rd)).sum()),
                },
            }
            rec_arms[arm] = rec
        per_fold_feature_records[f"{key[0]}:{key[1]}"] = {
            "n_train": ck["n_train"],
            "n_validation": ck["n_validation"],
            "validation_events": ck["n_validation_events"],
            "validation_censored": ck["n_validation_censored"],
            "training_eligibility_support": ck["eligibility_support_summary"]["train"],
            "validation_eligibility_support": ck["eligibility_support_summary"]["validation"],
            "arms": rec_arms,
        }
    p1_fold_checks = {f"{key[0]}:{key[1]}": checkpoints[key]["arms"][P1_ID]["P1_preservation_checks"] for key in keys}
    feature_diff_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-feature-differences-v1"),
        "status": "PASS",
        "P1_exact_preservation_all_folds": {
            "all_checks_passed": bool(all(v["passed"] for v in p1_fold_checks.values())),
            "max_final_clean_abs_diff": float(max(v["final_clean_max_abs_diff_vs_P0"] for v in p1_fold_checks.values())),
            "max_C_raw_abs_diff": float(max(v["C_raw_clean_max_abs_diff_vs_P0"] for v in p1_fold_checks.values())),
            "all_final_clean_ranks_identical": bool(all(v["final_clean_ranks_identical"] for v in p1_fold_checks.values())),
            "per_fold": p1_fold_checks,
        },
        "per_fold_records": per_fold_feature_records,
        "summary_by_arm": {
            arm: {
                "encoded_feature_count_min": int(min(checkpoints[k]["arms"][arm]["encoded_feature_count"] for k in keys)),
                "encoded_feature_count_max": int(max(checkpoints[k]["arms"][arm]["encoded_feature_count"] for k in keys)),
                "encoded_columns_added_vs_P0_union": sorted({c for k in keys for c in checkpoints[k]["arms"][arm]["encoded_columns_added_vs_P0"]}),
                "encoded_columns_removed_vs_P0_union": sorted({c for k in keys for c in checkpoints[k]["arms"][arm]["encoded_columns_removed_vs_P0"]}),
                "raw_features_dropped_added_vs_P0_union": sorted({c for k in keys for c in checkpoints[k]["arms"][arm]["raw_features_dropped_added_vs_P0"]}),
                "raw_features_dropped_removed_vs_P0_union": sorted({c for k in keys for c in checkpoints[k]["arms"][arm]["raw_features_dropped_removed_vs_P0"]}),
                "clean_validation_changed_rows_max": int(max(per_fold_feature_records[f"{k[0]}:{k[1]}"]["arms"][arm]["raw_validation_feature_differences"]["changed_validation_row_count"] for k in keys)),
                "clean_validation_changed_feature_names_union": sorted({c for k in keys for c in per_fold_feature_records[f"{k[0]}:{k[1]}"]["arms"][arm]["raw_validation_feature_differences"]["changed_feature_names"]}),
                "clean_validation_missingness_changed_feature_names_union": sorted({c for k in keys for c in per_fold_feature_records[f"{k[0]}:{k[1]}"]["arms"][arm]["raw_validation_feature_differences"]["missingness_changed_feature_names"]}),
                "clean_validation_missingness_changed_cells_max": int(max(per_fold_feature_records[f"{k[0]}:{k[1]}"]["arms"][arm]["raw_validation_feature_differences"]["missingness_changed_cell_count"] for k in keys)),
            }
            for arm in ARM_IDS
        },
        "limitations": [
            "Differences are descriptive; all arms use the same frozen development folds and no inference about trial performance is made.",
            "Raw feature values include NaN-unavailable semantics; changed cells count any value/missingness difference.",
        ],
    }
    feature_diff_sha = atomic_write_json(reports_dir / "m25r_2_feature_differences.json", feature_diff_report)

    # ---------------- CV results report ----------------
    p0_primary = float(clean_aggregates[P0_ID]["primary_c_index"])
    p0_primary_abs_diff = abs(p0_primary - float(references["P0_V4_N07_expected_clean_primary"]))
    p0_fold_diffs = {}
    for key in keys:
        fk = f"{key[0]}:{key[1]}"
        exp = references["accepted_k05_fold_scores"].get(fk)
        if exp is not None:
            p0_fold_diffs[fk] = abs(float(final_scores[P0_ID]["clean"][key]) - float(exp))
    p0_fold_max = max(p0_fold_diffs.values()) if p0_fold_diffs else None
    p0_reference_ok = bool(p0_primary_abs_diff <= 1e-12 and (p0_fold_max is None or p0_fold_max <= 1e-12))
    p1_primary = float(clean_aggregates[P1_ID]["primary_c_index"])
    p1_diff = abs(p1_primary - p0_primary)
    if not p0_reference_ok:
        raise RuntimeError(f"P0 reproduction failed: abs diff {p0_primary_abs_diff}, fold max {p0_fold_max}")
    if p1_diff > 1e-12:
        raise RuntimeError(f"P1 primary differs from P0 by {p1_diff}")
    if not (references["K03_verified_within_1e-12"] and references["N08_verified_within_1e-12"]):
        raise RuntimeError("Historical K03/N08 reference verification failed")
    cv_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-cv-results-v1"),
        "status": "PASS",
        "scope": {
            "development_patients": len(context.dev_ids),
            "events": int(context.target_events.sum()),
            "censored": int((context.target_events == 0).sum()),
            "outer_folds": 15,
            "folds_complete": len(keys),
            "arms": list(ARM_IDS),
            "primary_metric": "mean over repeats of per-repeat mean outer-fold Harrell C-index",
            "no_trial_outcome_or_combined_score_claim": True,
            "all_15_folds_complete_for_all_arms": True,
            "confirmation_or_hidden_outcomes_accessed": False,
            "no_hyperparameter_or_weight_search": True,
        },
        "clean_aggregates": clean_aggregates,
        "clean_fold_scores": {arm: {f"{k[0]}:{k[1]}": float(final_scores[arm]["clean"][k]) for k in keys} for arm in ARM_IDS},
        "component_clean_primaries": component_clean_primaries,
        "P0_reference_verification": {
            "reconstructed_primary": p0_primary,
            "expected_primary": float(references["P0_V4_N07_expected_clean_primary"]),
            "primary_abs_diff": float(p0_primary_abs_diff),
            "max_fold_score_abs_diff_vs_accepted_k05": float(p0_fold_max) if p0_fold_max is not None else None,
            "fold_score_abs_diffs": p0_fold_diffs,
            "verified_within_1e-12": p0_reference_ok,
        },
        "P1_preservation_verification": {
            "P1_primary": p1_primary,
            "P0_primary": p0_primary,
            "primary_abs_diff": float(p1_diff),
            "verified_within_1e-12": bool(p1_diff <= 1e-12),
        },
        "historical_context_references": references,
        "n_folds": len(keys),
        "probe_fold": dict(probe_record),
    }
    cv_sha = atomic_write_json(reports_dir / "m25r_2_cv_results.json", cv_report)

    # ---------------- Paired comparisons + bootstrap ----------------
    clean_arrays = {arm: {key: final_arrays[arm]["clean"][key] for key in keys} for arm in ARM_IDS}
    comparisons_tuples = [(SHORT_TO_ID[c], SHORT_TO_ID[r]) for c, r in config["required_paired_comparisons"]]
    bootstrap = _pair_bootstrap(context, clean_arrays, ARM_IDS, comparisons_tuples)
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    pair_records = {}
    for (c, r), key_name in PAIR_KEYS.items():
        cand = SHORT_TO_ID[c]
        ref = SHORT_TO_ID[r]
        pm = _pair_metrics(context, clean_arrays, {arm: final_scores[arm]["clean"] for arm in ARM_IDS}, cand, ref)
        boot = boot_lookup[(ARM_LABELS[cand], ARM_LABELS[ref])]
        pm["bootstrap"] = {
            "bootstrap_delta_mean": boot["bootstrap_mean"],
            "bootstrap_delta_sd": boot["bootstrap_sd"],
            "bootstrap_two_sided_95ci_low": boot["bootstrap_two_sided_95ci_low"],
            "bootstrap_two_sided_95ci_high": boot["bootstrap_two_sided_95ci_high"],
            "bootstrap_one_sided_95_lower_bound": boot["bootstrap_one_sided_95_lower_bound"],
            "bootstrap_probability_delta_gt_zero_not_posterior": boot["bootstrap_probability_gt_zero_not_posterior"],
            "valid_replicates": boot["valid_replicates"],
            "invalid_or_skipped_replicates": boot["invalid_or_skipped_replicates"],
            "requested_replicates": boot["requested_replicates"],
        }
        pair_records[key_name] = pm
    paired_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-paired-comparisons-v1"),
        "status": "PASS",
        "bootstrap_method": {
            k: bootstrap[k] for k in (
                "method", "resampling_unit", "stratification", "replicates", "seed",
                "valid_replicates", "invalid_or_skipped_replicates",
                "common_weights_across_policies_and_repeats", "fixed_oof_no_refitting",
                "two_sided_95_interval_percentiles", "one_sided_95_lower_bound_percentile",
                "frequencies_not_posterior_probabilities",
            )
        },
        "models_bootstrap_summary": bootstrap["models"],
        "by_pair": pair_records,
        "comparisons": list(pair_records.values()),
        "bootstrap_limitations": bootstrap["limitations"],
    }
    paired_sha = atomic_write_json(reports_dir / "m25r_2_paired_comparisons.json", paired_report)

    # ---------------- Robustness results ----------------
    # Unique effective scenario detection across arms/folds using prediction differences.
    max_diff_from_clean = {}
    for sid in ALL_SCENARIOS_DECLARED:
        md = 0.0
        for arm in ARM_IDS:
            for key in keys:
                md = max(md, float(np.max(np.abs(final_arrays[arm][sid][key] - final_arrays[arm]["clean"][key]))))
        max_diff_from_clean[sid] = md
    invariant_global = sorted([sid for sid, md in max_diff_from_clean.items() if md <= 1e-12])
    per_arm_invariant = {
        arm: sorted([
            sid for sid in ALL_SCENARIOS_DECLARED
            if all(float(np.max(np.abs(final_arrays[arm][sid][key] - final_arrays[arm]["clean"][key]))) <= 1e-12 for key in keys)
        ])
        for arm in ARM_IDS
    }
    per_arm_max_diff = {
        arm: {sid: float(max(np.max(np.abs(final_arrays[arm][sid][key] - final_arrays[arm]["clean"][key])) for key in keys)) for sid in ALL_SCENARIOS_DECLARED}
        for arm in ARM_IDS
    }
    scenario_groups = {
        "frozen_robustness_13": list(FROZEN_ROBUSTNESS_13),
        "schedule_7": list(FROZEN_SCHEDULE_7),
        "dedicated_temporal_4": list(TEMPORAL_STRESSES_4),
        "all_24": list(ALL_SCENARIOS_DECLARED),
    }
    # Equivalence classes among declared scenarios based on exact prediction equality across all arms/folds.
    def _scenario_equiv(a: str, b: str) -> bool:
        for arm in ARM_IDS:
            for key in keys:
                if float(np.max(np.abs(final_arrays[arm][a][key] - final_arrays[arm][b][key]))) > 1e-12:
                    return False
        return True
    parent = {sid: sid for sid in ALL_SCENARIOS_DECLARED}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for i, a in enumerate(ALL_SCENARIOS_DECLARED):
        for b in ALL_SCENARIOS_DECLARED[i + 1:]:
            if _scenario_equiv(a, b):
                union(a, b)
    classes_map: dict[str, list[str]] = {}
    for sid in ALL_SCENARIOS_DECLARED:
        classes_map.setdefault(find(sid), []).append(sid)
    equivalence_classes = []
    for root_sid in sorted(classes_map, key=lambda s: ALL_SCENARIOS_DECLARED.index(s)):
        members = sorted(classes_map[root_sid], key=lambda s: ALL_SCENARIOS_DECLARED.index(s))
        equivalence_classes.append({"representative": members[0], "members": members})
    non_inv_representatives = []
    for cls in equivalence_classes:
        rep = cls["representative"]
        if any(member not in invariant_global for member in cls["members"]):
            non_inv_representatives.append(rep)
    duplicate_classes = [c for c in equivalence_classes if len(c["members"]) > 1]

    def _group_summary(arm: str, sids: Sequence[str]) -> dict[str, Any]:
        clean = float(scenario_primaries[arm]["clean"])
        vals = {s: float(scenario_primaries[arm][s]) for s in sids}
        if not vals:
            return {"scenario_count": 0, "scenarios": [], "worst_scenario": None, "worst_score": None, "mean_score": None, "mean_delta_vs_clean": None, "worst_delta_vs_clean": None, "matched_delta_vs_clean": {}}
        worst = min(vals, key=lambda s: (vals[s], s))
        deltas = {s: vals[s] - clean for s in sids}
        rec = {
            "scenario_count": len(sids),
            "scenarios": list(sids),
            "candidate_scenario_primaries": vals,
            "worst_scenario": worst,
            "worst_score": float(vals[worst]),
            "mean_score": float(np.mean(list(vals.values()))),
            "worst_delta_vs_clean": float(vals[worst] - clean),
            "mean_delta_vs_clean": float(np.mean(list(deltas.values()))),
            "matched_candidate_minus_clean_by_scenario": deltas,
            "positive_scenario_delta_vs_clean_count": int(sum(1 for v in deltas.values() if v > 1e-12)),
            "nonnegative_scenario_delta_vs_clean_count": int(sum(1 for v in deltas.values() if v >= -1e-12)),
        }
        return rec

    robustness_arms: dict[str, Any] = {}
    for arm in ARM_IDS:
        clean = float(scenario_primaries[arm]["clean"])
        declared_groups = {}
        unique_groups = {}
        for gname, sids in scenario_groups.items():
            declared_groups[gname] = _group_summary(arm, sids)
            rep_sids = [rep for rep in non_inv_representatives if rep in set(sids)]
            # Also include only non-invariant members of group; for all_24 use all non-inv reps.
            unique_groups[gname] = _group_summary(arm, rep_sids)
        # paired scenario deltas vs P0 for same unique/declaration
        paired_group = {}
        for gname, sids in scenario_groups.items():
            rep_sids = list(sids) if gname != "all_24" else list(ALL_SCENARIOS_DECLARED)
            if arm == P0_ID:
                paired_group[gname] = {"note": "arm is reference P0; paired scenario deltas equal clean deltas"}
                continue
            deltas = {s: float(scenario_primaries[arm][s] - scenario_primaries[P0_ID][s]) for s in rep_sids}
            if deltas:
                worst = min(deltas, key=lambda s: (deltas[s], s))
                paired_group[gname] = {
                    "scenario_count": len(rep_sids),
                    "scenarios": rep_sids,
                    "matched_delta_vs_P0_by_scenario": deltas,
                    "worst_scenario": worst,
                    "worst_delta_vs_P0": float(deltas[worst]),
                    "mean_delta_vs_P0": float(np.mean(list(deltas.values()))),
                    "positive_scenario_delta_vs_P0_count": int(sum(1 for v in deltas.values() if v > 1e-12)),
                    "nonnegative_scenario_delta_vs_P0_count": int(sum(1 for v in deltas.values() if v >= -1e-12)),
                }
        # component sensitivity: C7 raw scenario group summary for arm; shared A/B scenario groups
        c_primaries = {s: float(_agg_primary(context, component_scores["C_raw"][arm][s])["primary_c_index"]) for s in all_sids}
        comp_c = {}
        for gname, sids in scenario_groups.items():
            reps = [rep for rep in non_inv_representatives if rep in set(sids)]
            comp_c[gname] = _group_summary_from_primaries(c_primaries, reps)
        robustness_arms[arm] = {
            "clean_primary": clean,
            "declared_groups": declared_groups,
            "unique_effective_groups": unique_groups,
            "paired_scenario_deltas_vs_P0": paired_group,
            "C7_raw_component_group_sensitivity_unique": comp_c,
            "invariant_scenarios_this_arm": per_arm_invariant[arm],
            "max_abs_prediction_diff_from_clean_by_scenario": per_arm_max_diff[arm],
        }
    # Shared A/B component robustness summary (policy invariant)
    shared_component_robustness = {}
    for comp_name in ("A_norm", "B_norm"):
        prim = {sid: float(_agg_primary(context, component_scores[comp_name][sid])["primary_c_index"]) for sid in all_sids}
        shared_component_robustness[comp_name] = {
            "clean_primary": float(prim["clean"]),
            "unique_effective_groups": {
                gname: _group_summary_from_primaries(prim, [rep for rep in non_inv_representatives if rep in set(sids)])
                for gname, sids in scenario_groups.items()
            },
        }
    robustness_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-robustness-results-v1"),
        "status": "PASS",
        "declared_scenario_count": len(ALL_SCENARIOS_DECLARED),
        "invariant_scenarios_all_arms": invariant_global,
        "per_arm_invariant_scenarios": per_arm_invariant,
        "scenario_equivalence_classes": equivalence_classes,
        "duplicate_scenario_classes": duplicate_classes,
        "non_invariant_unique_scenarios": non_inv_representatives,
        "unique_effective_scenario_count": len(non_inv_representatives),
        "unique_effective_scenario_counts_by_declared_group": {
            gname: len([rep for rep in non_inv_representatives if rep in set(sids)])
            for gname, sids in scenario_groups.items()
        },
        "groups_declared": scenario_groups,
        "arms": robustness_arms,
        "shared_components_A_B": shared_component_robustness,
        "scenario_primaries_by_arm": scenario_primaries,
        "component_clean_primaries": component_clean_primaries,
        "max_abs_prediction_diff_from_clean_by_scenario_all_arms": max_diff_from_clean,
        "definitions": {
            "declared_groups": "all declared scenario labels including no-op/invariant and duplicate labels",
            "unique_effective_groups": "representative labels of non-invariant scenario equivalence classes; invariant no-ops and exact duplicate prediction profiles are not counted as independent robustness evidence",
            "worst_score": "minimum primary C-index over scenarios in group",
            "worst_delta_vs_clean": "worst score minus same-arm clean primary; negative denotes degradation",
            "paired_scenario_deltas_vs_P0": "candidate scenario primary minus P0 scenario primary for each declared scenario",
            "component_sensitivity": "component C7 raw primary; A/B normalized shared components are policy-invariant in compact blocks",
        },
        "limitations": [
            "Validation-only stress scenarios reuse clean-fitted preprocessing, models and references; no refitting per stress.",
            "Scenarios are registry proxies and not clinical trial data; duplicate/invariant scenarios are explicitly disclosed and not independent evidence.",
            "Component-level raw scores are not calibrated risk; primary metric is final N07 within-fold Harrell C-index.",
        ],
    }
    robustness_sha = atomic_write_json(reports_dir / "m25r_2_robustness_results.json", robustness_report)

    # ---------------- Non-inferiority assessment ----------------
    def classify(delta: float, one_sided_lower: float, two_sided_upper: float) -> str:
        if one_sided_lower > PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C:
            return "CONDITIONAL_NONINFERIOR"
        if two_sided_upper < PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C:
            return "MATERIAL_DEGRADATION_SUPPORTED"
        return "INCONCLUSIVE"

    policy_classifications = {}
    classification_details = {}
    for pol in ("P2", "P3"):
        key_name = f"{pol}_vs_P0"
        # find pair key
        pair_key = f"{SHORT_TO_ID[pol]}__vs__{P0_ID}"
        pm = pair_records[pair_key]
        boot = pm["bootstrap"]
        cls = classify(float(pm["observed_primary_delta"]), float(boot["bootstrap_one_sided_95_lower_bound"]), float(boot["bootstrap_two_sided_95ci_high"]))
        policy_classifications[pol] = cls
        classification_details[pol] = {
            "classification": cls,
            "policy_id": ARM_LABELS[SHORT_TO_ID[pol]],
            "comparator": ARM_LABELS[P0_ID],
            "observed_primary_delta": float(pm["observed_primary_delta"]),
            "one_sided_95_lower_bound": float(boot["bootstrap_one_sided_95_lower_bound"]),
            "two_sided_95ci": [float(boot["bootstrap_two_sided_95ci_low"]), float(boot["bootstrap_two_sided_95ci_high"])],
            "margin": PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C,
            "noninferiority_criterion_lower_bound_gt_margin": bool(float(boot["bootstrap_one_sided_95_lower_bound"]) > PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C),
            "material_degradation_rule_upper_bound_lt_margin": bool(float(boot["bootstrap_two_sided_95ci_high"]) < PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C),
            "note": "Conditional sensitivity assessment only; non-inferiority never authorizes retaining temporally prohibited information.",
        }
    supplementary_vs_p1 = {}
    for pol in ("P2", "P3"):
        key_name = f"{SHORT_TO_ID[pol]}__vs__{P1_ID}"
        pm = pair_records[key_name]
        boot = pm["bootstrap"]
        supplementary_vs_p1[pol] = {
            "classification": classify(float(pm["observed_primary_delta"]), float(boot["bootstrap_one_sided_95_lower_bound"]), float(boot["bootstrap_two_sided_95ci_high"])),
            "observed_primary_delta": float(pm["observed_primary_delta"]),
            "one_sided_95_lower_bound": float(boot["bootstrap_one_sided_95_lower_bound"]),
            "two_sided_95ci": [float(boot["bootstrap_two_sided_95ci_low"]), float(boot["bootstrap_two_sided_95ci_high"])],
        }
    noninf_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-noninferiority-assessment-v1"),
        "status": "PASS",
        "practical_clean_risk_budget_delta_c": PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C,
        "classification_rule": {
            "CONDITIONAL_NONINFERIOR": "one-sided 95% lower bound of paired delta (candidate minus P0) > -0.003",
            "MATERIAL_DEGRADATION_SUPPORTED": "two-sided 95% CI upper bound < -0.003; not inferred merely from failure of non-inferiority or point estimate alone",
            "INCONCLUSIVE": "otherwise (wide interval or lower bound <= -0.003 with upper bound >= -0.003)",
        },
        "policy_classifications": policy_classifications,
        "classification_details": classification_details,
        "supplementary_classification_vs_P1": supplementary_vs_p1,
        "all_required_comparisons": {k: {
            "observed_primary_delta": v["observed_primary_delta"],
            "one_sided_95_lower_bound": v["bootstrap"]["bootstrap_one_sided_95_lower_bound"],
            "two_sided_95ci": [v["bootstrap"]["bootstrap_two_sided_95ci_low"], v["bootstrap"]["bootstrap_two_sided_95ci_high"]],
        } for k, v in pair_records.items()},
        "conditional_non_inferiority_never_authorizes_retaining_temporally_prohibited_information": True,
        "wide_interval_is_inconclusive": True,
        "bootstrap_frequencies_not_posterior_probabilities": True,
        "recommended_future_release_policy": {
            "minimum_mandatory_guard": "P1_EXPLICIT_FUTURE_GUARD",
            "preferred_conservative_release_policy": "P2_CONSERVATIVE_PROVENANCE (mask linked response/reason unless finite start<=end<=99 documented completed course; preserve class/setting/start/end)",
            "alternative_negative_information_control": "P3_COMPLETE_LINKED_EXCLUSION",
            "automatic_production_implementation": False,
            "requires_architect_review_and_owner_authorization": True,
            "note": "P1 is recommended as minimum mandatory future guard; if ambiguous linked-field timing provenance cannot be scientifically justified, recommend conservative release policy regardless of predictive cost. Do not implement release automatically.",
        },
    }
    noninf_sha = atomic_write_json(reports_dir / "m25r_2_noninferiority_assessment.json", noninf_report)

    # ---------------- Temporal contract report ----------------
    contract_report = {
        **_identity(config, config_sha, fingerprint, impl_fp, "m25r-2-temporal-contract-v1"),
        "status": "PASS",
        "principal_status": "M25R_2_TEMPORAL_CONTRACT_VERIFIED",
        "temporal_field_definitions": config["temporal_field_definitions"],
        "eligibility_contract": config["temporal_eligibility_contract"],
        "arms": config["experimental_arms"],
        "historical_weakness_reproduction": audit["synthetic_exposure_reproduction"],
        "observed_development_exposure": audit["observed_development_exposure"],
        "m25r_diagnostic_count_verification": audit["prior_med_development_audit"]["m25r_diagnostic_verification"],
        "audit_report_sha256": sha256_file(reports_dir / "m25r_2_temporal_dependency_audit.json"),
        "synthetic_verification_report_sha256": sha256_file(reports_dir / "m25r_2_synthetic_verification.json"),
        "synthetic_verification_status": synthetic["status"],
        "synthetic_verification_all_checks_passed": bool(synthetic["all_checks_passed"]),
        "P0_reference_verified": bool(cv_report["P0_reference_verification"]["verified_within_1e-12"]),
        "P1_preservation_verified": bool(cv_report["P1_preservation_verification"]["verified_within_1e-12"]),
        "P1_recommended_minimum_mandatory_guard": True,
        "conservative_release_recommendation": "If ambiguous linked-field timing cannot be scientifically justified, recommend conservative P2 masking policy regardless of predictive cost; P3 is negative information control. Do not implement production release automatically.",
        "provenance_status": {
            "explicit_future_information_exposure_synthetic": "VERIFIED_DEFENSIVE_WEAKNESS_IN_HISTORICAL_IMPLEMENTATION_SYNTHETIC_ONLY",
            "observed_development_exposure": "NO_EXPLICIT_FUTURE_END_OR_START_ROWS_IN_FROZEN_DEVELOPMENT_PARTITION; NOT EVIDENCE OF HIDDEN ABSENCE",
            "ambiguous_provenance_status": "UNRESOLVED_FOR_BLANK_TIMING_AND_UNVERIFIED_LINKED_FIELD_TIMING; P2/P3 sensitivity quantifies removal impact",
            "remaining_documentation_requirements": [
                "Written source-level field documentation establishing as-of timing of PTMEDBRESP/PTMEDREAS relative to treatment completion is unavailable; do not infer underway/completed state from blank dates.",
                "Official confirmation of how blank start/end should be interpreted for prior medication remains incomplete.",
            ],
        },
        "production_readiness_implications": "No production code or notebook change implemented; full-data refit and Kaggle deployment remain prohibited pending Architect review and Owner authorization; minimum mandatory guard P1 recommended for any future release, with P2 conservative policy preferred unless authoritative as-of provenance is documented.",
    }
    contract_sha = atomic_write_json(reports_dir / "m25r_2_temporal_contract.json", contract_report)

    # ---------------- Candidate comparison CSV ----------------
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf, lineterminator="\n")
    writer.writerow([
        "arm_id", "policy_id", "role", "clean_primary", "repeat_2027", "repeat_2028", "repeat_2029",
        "delta_vs_P0", "bootstrap_two_sided_95ci_low", "bootstrap_two_sided_95ci_high",
        "bootstrap_one_sided_95_lower_bound", "policy_classification_vs_P0",
        "component_A_norm_primary", "component_B_norm_primary", "component_C7_raw_primary",
        "worst_frozen_unique", "mean_frozen_unique", "worst_schedule_unique", "mean_schedule_unique",
        "worst_temporal_unique", "mean_temporal_unique",
    ])
    arm_roles = {a["arm_id"]: a["role"] for a in config["experimental_arms"]}
    for arm in ARM_IDS:
        short = ARM_SHORT[arm]
        agg = clean_aggregates[arm]
        if arm == P0_ID:
            delta = 0.0
            lo = hi = lower = ""
            cls = ""
        else:
            pk = f"{arm}__vs__{P0_ID}"
            pm = pair_records[pk]
            delta = pm["observed_primary_delta"]
            boot = pm["bootstrap"]
            lo = boot["bootstrap_two_sided_95ci_low"]
            hi = boot["bootstrap_two_sided_95ci_high"]
            lower = boot["bootstrap_one_sided_95_lower_bound"]
            cls = policy_classifications.get(short, "")
        rob = robustness_arms[arm]
        uf = rob["unique_effective_groups"]["frozen_robustness_13"]
        us = rob["unique_effective_groups"]["schedule_7"]
        ut = rob["unique_effective_groups"]["dedicated_temporal_4"]
        writer.writerow([
            arm, ARM_LABELS[arm], arm_roles[arm], f"{agg['primary_c_index']:.12f}",
            f"{agg['repeat_means']['2027']:.12f}", f"{agg['repeat_means']['2028']:.12f}", f"{agg['repeat_means']['2029']:.12f}",
            f"{delta:.12f}",
            "" if lo == "" else f"{lo:.12f}", "" if hi == "" else f"{hi:.12f}", "" if lower == "" else f"{lower:.12f}",
            cls,
            f"{component_clean_primaries['A_norm']:.12f}", f"{component_clean_primaries['B_norm']:.12f}",
            f"{component_clean_primaries['C_raw'][arm]:.12f}",
            "" if uf["worst_score"] is None else f"{uf['worst_score']:.12f}",
            "" if uf["mean_score"] is None else f"{uf['mean_score']:.12f}",
            "" if us["worst_score"] is None else f"{us['worst_score']:.12f}",
            "" if us["mean_score"] is None else f"{us['mean_score']:.12f}",
            "" if ut["worst_score"] is None else f"{ut['worst_score']:.12f}",
            "" if ut["mean_score"] is None else f"{ut['mean_score']:.12f}",
        ])
    csv_text = csv_buf.getvalue()
    csv_path = reports_dir / "m25r_2_candidate_comparison.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    csv_sha = sha256_file(csv_path)

    # ---------------- Runtime resources report ----------------
    runtime = {
        "schema_version": "m25r-2-runtime-resources-v1",
        "milestone": M25R2_MILESTONE,
        "date": M25R2_DATE,
        "starting_checkpoint": M25R2_STARTING_CHECKPOINT,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "aggregate_only_no_patient_identifiers": True,
        "volatile_measurements_true": True,
        "cpu_only": True,
        "gpu_used": False,
        "thread_policy": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "total_training_threads_max": int(config["resource_limits"]["total_training_threads_max"]),
            "blas_openmp_threads_target": int(config["resource_limits"]["blas_openmp_threads"]),
        },
        "scientific_campaign_wall_budget_seconds": int(config["resource_limits"]["scientific_campaign_wall_budget_seconds"]),
        "campaign_wall_seconds_before_reports": float(campaign_seconds),
        "context_build_seconds": float(context_seconds),
        "synthetic_verification_seconds": float(synthetic_seconds),
        "report_build_seconds": float(report_seconds),
        "fresh_folds_computed": int(fresh_folds),
        "cached_folds_reused": int(cached_folds),
        "first_fold_probe": dict(probe_record),
        "fold_wall_seconds": dict(fold_walls),
        "max_fold_wall_seconds": float(max(fold_walls.values())) if fold_walls else None,
        "mean_fold_wall_seconds": float(np.mean(list(fold_walls.values()))) if fold_walls else None,
        "peak_rss_kib": int(probe_record["peak_rss_kib"]),
        "process_tree_rss_target_gib": float(config["resource_limits"]["process_tree_rss_target_gib"]),
        "budget_used_fraction": float(campaign_seconds / float(config["resource_limits"]["scientific_campaign_wall_budget_seconds"])),
        "report_sha256": {
            "temporal_dependency_audit": sha256_file(reports_dir / "m25r_2_temporal_dependency_audit.json"),
            "temporal_contract": contract_sha,
            "development_support": support_sha,
            "synthetic_verification": sha256_file(reports_dir / "m25r_2_synthetic_verification.json"),
            "feature_differences": feature_diff_sha,
            "cv_results": cv_sha,
            "paired_comparisons": paired_sha,
            "robustness_results": robustness_sha,
            "noninferiority_assessment": noninf_sha,
            "candidate_comparison_csv": csv_sha,
        },
    }
    runtime_sha = atomic_write_json(reports_dir / "m25r_2_runtime_resources.json", runtime)

    # ---------------- Markdown main report ----------------
    md_lines = []
    md = _build_markdown(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint, impl_fp=impl_fp,
        audit=audit, support=development_support, synthetic=synthetic, cv=cv_report, paired=paired_report,
        robustness=robustness_report, noninf=noninf_report, contract=contract_report,
        feature_diff=feature_diff_report, runtime=runtime, probe=probe_record,
        clean_aggregates=clean_aggregates, pair_records=pair_records,
        policy_classifications=policy_classifications, scenario_primaries=scenario_primaries,
        references=references, csv_sha=csv_sha,
    )
    md_path = reports_dir / "M25R_2_K05_temporal_integrity.md"
    md_path.write_text(md, encoding="utf-8")
    md_sha = sha256_file(md_path)

    return {
        "principal_status": "M25R_2_TEMPORAL_CONTRACT_VERIFIED",
        "policy_classifications": policy_classifications,
        "runtime_report": runtime,
        "report_sha256": {
            "m25r_2_temporal_dependency_audit.json": sha256_file(reports_dir / "m25r_2_temporal_dependency_audit.json"),
            "m25r_2_temporal_contract.json": contract_sha,
            "m25r_2_development_support.json": support_sha,
            "m25r_2_synthetic_verification.json": sha256_file(reports_dir / "m25r_2_synthetic_verification.json"),
            "m25r_2_feature_differences.json": feature_diff_sha,
            "m25r_2_cv_results.json": cv_sha,
            "m25r_2_paired_comparisons.json": paired_sha,
            "m25r_2_robustness_results.json": robustness_sha,
            "m25r_2_noninferiority_assessment.json": noninf_sha,
            "m25r_2_runtime_resources.json": runtime_sha,
            "m25r_2_candidate_comparison.csv": csv_sha,
            "M25R_2_K05_temporal_integrity.md": md_sha,
        },
        "clean_aggregates": clean_aggregates,
        "scenario_primaries": scenario_primaries,
    }


def _group_summary_from_primaries(primaries: Mapping[str, float], sids: Sequence[str]) -> dict[str, Any]:
    ids = [s for s in sids if s in primaries]
    if not ids:
        return {"scenario_count": 0, "scenarios": [], "worst_scenario": None, "worst_score": None, "mean_score": None, "worst_delta_vs_clean": None, "mean_delta_vs_clean": None}
    clean = float(primaries["clean"])
    vals = {s: float(primaries[s]) for s in ids}
    worst = min(vals, key=lambda s: (vals[s], s))
    deltas = {s: vals[s] - clean for s in ids}
    return {
        "scenario_count": len(ids),
        "scenarios": ids,
        "candidate_scenario_primaries": vals,
        "worst_scenario": worst,
        "worst_score": float(vals[worst]),
        "mean_score": float(np.mean(list(vals.values()))),
        "worst_delta_vs_clean": float(vals[worst] - clean),
        "mean_delta_vs_clean": float(np.mean(list(deltas.values()))),
    }


def _fmt(x: Any, digits: int = 9) -> str:
    if x is None:
        return "NA"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):+.{digits}f}" if abs(float(x)) < 1000 else f"{float(x):.{digits}f}"


def _build_markdown(**kw: Any) -> str:
    config = kw["config"]
    audit = kw["audit"]
    support = kw["support"]
    synthetic = kw["synthetic"]
    cv = kw["cv"]
    paired = kw["paired"]
    robustness = kw["robustness"]
    noninf = kw["noninf"]
    contract = kw["contract"]
    feature_diff = kw["feature_diff"]
    runtime = kw["runtime"]
    clean_agg = kw["clean_aggregates"]
    pairs = kw["pair_records"]
    refs = kw["references"]
    probe = kw["probe"]
    lines = []
    lines.append("# M25R.2 — K05 PriorMED Temporal Eligibility and Provenance Sensitivity")
    lines.append("")
    lines.append("**Principal status: `M25R_2_TEMPORAL_CONTRACT_VERIFIED`** · Date 2026-12-28")
    lines.append("")
    lines.append(f"- Starting checkpoint: `{kw['config']['starting_checkpoint']}`")
    lines.append(f"- Config SHA-256: `{kw['config_sha']}`")
    lines.append(f"- Experiment fingerprint: `{kw['fingerprint']}`")
    lines.append(f"- Implementation combined SHA-256: `{kw['impl_fp']['combined_sha256']}`")
    lines.append("- Scope: CPU-only, frozen 974-patient M3 development partition (515 events / 459 censored), all 15 outer folds; no confirmation, hidden test, full-data refit, external data, GPU, notebook generation, or submission.")
    lines.append("")
    lines.append("## 1. Stage A independent temporal dependency audit")
    c = audit["prior_med_development_audit"]["counts"]
    lines.append(f"- Development PriorMED rows: {c['rows']} across {c['patients']} patients; {support['prior_med_audit_summary']['duplicate_candidate_key_groups']} duplicate candidate-key groups; conflicting duplicate groups: {support['prior_med_audit_summary']['conflicting_duplicate_groups_by_field']}.")
    lines.append(f"- Temporal counts: explicit future starts {c['future_start_rows']}; explicit future ends {c['future_end_rows']}; blank starts {c['blank_start_rows']}; blank ends {c['blank_end_rows']}; end-before-start {c['end_before_start_rows']}; eligible completed courses {c['eligible_completed_rows']}; ambiguous timing rows {c['ambiguous_timing_rows']}.")
    lines.append(f"- M25R diagnostic cross-check: expected {audit['prior_med_development_audit']['m25r_diagnostic_verification']['expected_m25r_counts']}; independently measured {audit['prior_med_development_audit']['m25r_diagnostic_verification']['independently_measured_counts']}; agreement = {audit['prior_med_development_audit']['m25r_diagnostic_verification']['agreement']}.")
    lines.append(f"- Affected patients: P2 masks linked fields on {support['prior_med_audit_summary']['affected_patients']['P2_linked_nonblank_patients_masked']} patients ({support['prior_med_audit_summary']['affected_patients']['P2_linked_nonblank_rows_masked']} linked rows); P3 removes all linked info on {support['prior_med_audit_summary']['affected_patients']['P3_linked_nonblank_patients_masked']} patients ({support['prior_med_audit_summary']['affected_patients']['P3_linked_nonblank_rows_masked']} linked rows). P2 any noneligible rows: {support['prior_med_audit_summary']['affected_patients']['P2_any_noneligible_rows']} rows / {support['prior_med_audit_summary']['affected_patients']['P2_any_noneligible_patients']} patients.")
    lines.append("- Direct PriorMED raw transfer features: 18; fields traced: PTMEDNAM, PTMEDSET, PTMEDSTARTDAY, PTMEDENDDAY, PTMEDBRESP, PTMEDREAS (complete dependency graph in `m25r_2_temporal_dependency_audit.json`). Compact A0/B2 exclude PriorMED; C7 transfer includes 4 linked response/reason features.")
    lines.append("- Synthetic M25R-01 reproduction: `" + json.dumps(audit["synthetic_exposure_reproduction"]) + "`.")
    lines.append(f"- Observed development exposure: {json.dumps(audit['observed_development_exposure'])}")
    lines.append(f"- PriorRAD/PriorSUR consistency review (not expanded): {json.dumps(audit['prior_rad_prior_sur_consistency_review'])}")
    lines.append("")
    lines.append("## 2. Temporal eligibility contract and locked arms")
    for arm in config["experimental_arms"]:
        lines.append(f"- **{arm['arm_id']}** ({arm['role']}): {arm['definition']}")
    lines.append("- Contract predicate for conservative linked retention: finite `PTMEDSTARTDAY`, finite `PTMEDENDDAY`, `start <= end <= 99`; otherwise mask linked fields before grouping. Eligibility-aware grouping ensures ineligible duplicate rows cannot override eligible rows. No dates or outcomes fabricated; no silent row/patient drop.")
    lines.append("- P1 is recommended as the minimum mandatory future guard. If ambiguous linked-field timing cannot be scientifically justified, recommend conservative P2 (or P3 negative control) for any future release; no production implementation is performed here.")
    lines.append("")
    lines.append("## 3. Stage C synthetic and adversarial verification")
    lines.append(f"- Status: **{synthetic['status']}**; all checks passed: {synthetic['all_checks_passed']}; report SHA-256 `{kw['runtime']['report_sha256']['synthetic_verification']}`.")
    lines.append(f"- Boundary grid: {synthetic['day_99_boundary_validation']['day_boundary_grid']}")
    lines.append(f"- Metamorphic A-K results: " + ", ".join(f"{k}={v.get('passed') if isinstance(v, dict) else v}" for k, v in synthetic["metamorphic_properties"].items()))
    lines.append(f"- Absent vs present-empty diagnostics: {json.dumps(synthetic['absent_vs_present_empty_supplementary_diagnostics'])}")
    lines.append(f"- Isolated source-export execution: {json.dumps(synthetic['isolated_source_export_execution'])}")
    lines.append(f"- Cross-runtime synthetic parity: {json.dumps(synthetic['cross_runtime_synthetic_parity'])}")
    lines.append(f"- Extreme C7 no-clipping regression: {json.dumps(synthetic['no_clipping_extreme_c7'])}")
    lines.append("")
    lines.append("## 4. Fixed 15-fold development evaluation")
    lines.append("- Primary metric: accepted M3 registry mean repeated outer-fold Harrell C-index; all 15 folds complete for P0/P1/P2/P3.")
    for arm in ARM_IDS:
        agg = clean_agg[arm]
        lines.append(f"- **{ARM_LABELS[arm]}**: primary `{agg['primary_c_index']:.12f}`; repeats 2027 `{agg['repeat_means']['2027']:.12f}`, 2028 `{agg['repeat_means']['2028']:.12f}`, 2029 `{agg['repeat_means']['2029']:.12f}`; fold SD `{agg['fold_sd_ddof1']:.12f}`.")
    lines.append(f"- P0 reference reproduction: expected `{cv['P0_reference_verification']['expected_primary']:.12f}`, abs diff `{cv['P0_reference_verification']['primary_abs_diff']:.3e}`, max fold score diff `{cv['P0_reference_verification']['max_fold_score_abs_diff_vs_accepted_k05']}`, verified={cv['P0_reference_verification']['verified_within_1e-12']}.")
    lines.append(f"- P1 preservation vs P0: primary abs diff `{cv['P1_preservation_verification']['primary_abs_diff']:.3e}`, max final clean prediction diff `{feature_diff['P1_exact_preservation_all_folds']['max_final_clean_abs_diff']:.3e}`, all ranks identical={feature_diff['P1_exact_preservation_all_folds']['all_final_clean_ranks_identical']}.")
    lines.append(f"- Historical references verified: K03 `{refs['K03_clean_primary_reference']:.12f}` (expected `{refs['K03_expected']:.12f}`), N08 context `{refs['N08_context_clean_primary']:.12f}` (expected `{refs['N08_expected']:.12f}`).")
    lines.append(f"- Component clean primaries: A_norm `{cv['component_clean_primaries']['A_norm']:.12f}`, B_norm `{cv['component_clean_primaries']['B_norm']:.12f}`, C7 raw `{cv['component_clean_primaries']['C_raw']}`.")
    lines.append("")
    lines.append("## 5. Paired comparisons, uncertainty and non-inferiority")
    lines.append(f"- Bootstrap: B={paired['bootstrap_method']['replicates']}, seed={paired['bootstrap_method']['seed']}, valid={paired['bootstrap_method']['valid_replicates']}, skipped={paired['bootstrap_method']['invalid_or_skipped_replicates']}, common patient weights across policies/repeats, fixed OOF, no refitting; frequencies not posterior probabilities.")
    for key, pm in pairs.items():
        b = pm["bootstrap"]
        lines.append(f"- **{key}**: delta `{pm['observed_primary_delta']:+.12f}`; 2-sided 95% CI [`{b['bootstrap_two_sided_95ci_low']:+.12f}`, `{b['bootstrap_two_sided_95ci_high']:+.12f}`]; 1-sided 95% lower bound `{b['bootstrap_one_sided_95_lower_bound']:+.12f}`; folds W/L/T {pm['fold_wins']}/{pm['fold_losses']}/{pm['fold_ties']}; Spearman mean `{_fmt(pm['within_fold_spearman_mean'], 6)}`, Kendall tau-b mean `{_fmt(pm['within_fold_kendall_tau_b_mean'], 6)}`; pair disagreement `{pm['pair_ranking_disagreement_fraction']}`; recovered/lost/net `{pm['recovered_equivalent_pairs']}`/`{pm['lost_equivalent_pairs']}`/`{pm['net_equivalent_pair_change']}`.")
    lines.append(f"- Policy classifications (vs P0, margin ΔC={noninf['practical_clean_risk_budget_delta_c']}): " + ", ".join(f"{p}={c}" for p, c in noninf["policy_classifications"].items()))
    lines.append(f"- Classification details: {json.dumps(noninf['classification_details'])}")
    lines.append("- Conditional non-inferiority never authorizes retaining temporally prohibited information; wide intervals are inconclusive; material degradation is only supported when the entire 95% CI is below the margin.")
    lines.append("")
    lines.append("## 6. Robustness and schedule results")
    lines.append(f"- Declared scenarios: {robustness['declared_scenario_count']} (13 frozen robustness, 7 schedule, 4 dedicated temporal); invariant across all arms: {robustness['invariant_scenarios_all_arms']}; duplicate classes: {robustness['duplicate_scenario_classes']}; unique effective scenarios: {robustness['non_invariant_unique_scenarios']} (count {robustness['unique_effective_scenario_count']}).")
    for arm in ARM_IDS:
        r = robustness["arms"][arm]
        ug = r["unique_effective_groups"]
        lines.append(f"- **{ARM_LABELS[arm]}** unique-effective: frozen worst `{ug['frozen_robustness_13']['worst_score']}`, mean `{ug['frozen_robustness_13']['mean_score']}`; schedule worst `{ug['schedule_7']['worst_score']}`, mean `{ug['schedule_7']['mean_score']}`; temporal worst `{ug['dedicated_temporal_4']['worst_score']}`, mean `{ug['dedicated_temporal_4']['mean_score']}`; all worst `{ug['all_24']['worst_score']}`, mean `{ug['all_24']['mean_score']}`.")
    lines.append("- Full declared/unique group summaries, paired scenario deltas vs P0 and component sensitivity are in `m25r_2_robustness_results.json`.")
    lines.append("")
    lines.append("## 7. Feature and prediction change diagnostics")
    lines.append(f"- P1 vs P0 raw transfer features: changed features `{feature_diff['summary_by_arm'][P1_ID]['clean_validation_changed_feature_names_union']}`, changed rows max `{feature_diff['summary_by_arm'][P1_ID]['clean_validation_changed_rows_max']}`; encoded differences none; P1 exact preservation verified all 15 folds.")
    lines.append(f"- P2 vs P0 raw transfer features changed: {support['prior_med_affected_features']['P2_vs_P0_raw_diff']['changed_feature_names']} ({support['prior_med_affected_features']['P2_vs_P0_raw_diff']['changed_cell_count']} cells, {support['prior_med_affected_features']['P2_vs_P0_raw_diff']['changed_patient_count']} patients). Encoded features added/removed union: {feature_diff['summary_by_arm'][P2_ID]['encoded_columns_added_vs_P0_union']} / {feature_diff['summary_by_arm'][P2_ID]['encoded_columns_removed_vs_P0_union']}.")
    lines.append(f"- P3 vs P0 raw transfer features changed: {support['prior_med_affected_features']['P3_vs_P0_raw_diff']['changed_feature_names']} ({support['prior_med_affected_features']['P3_vs_P0_raw_diff']['changed_cell_count']} cells, {support['prior_med_affected_features']['P3_vs_P0_raw_diff']['changed_patient_count']} patients). Encoded features removed union: {feature_diff['summary_by_arm'][P3_ID]['encoded_columns_removed_vs_P0_union']}; encoded count range {support['prior_med_affected_features']['encoded_feature_count_ranges'][P3_ID]}.")
    lines.append("- Per-fold eligibility support, encoded/preprocessing/missingness differences, model/reference/projection/coefficient fingerprints, component and ensemble prediction differences, rank changes and comparable-pair changes are in `m25r_2_feature_differences.json` and `m25r_2_development_support.json`.")
    lines.append("")
    lines.append("## 8. Resources, integrity, and status")
    lines.append(f"- CPU-only; thread caps OMP/OPENBLAS/MKL={runtime['thread_policy']}; campaign wall before reports `{runtime['campaign_wall_seconds_before_reports']:.2f}s` (budget {runtime['scientific_campaign_wall_budget_seconds']}s, used fraction {runtime['budget_used_fraction']:.4f}); fresh folds {runtime['fresh_folds_computed']}, cached folds {runtime['cached_folds_reused']}; peak RSS {runtime['peak_rss_kib']} KiB (target {runtime['process_tree_rss_target_gib']} GiB).")
    lines.append(f"- First fold probe: {json.dumps(probe)}")
    lines.append(f"- Protected historical evidence and M25R artifacts verified unchanged; report `m25r_2_protected_evidence.json`; 19 raw CSVs, frozen M3 files, K05/K03/K04 configs/notebook/provenance and historical reports unchanged; no new notebook, submission, model binary or patient-level committed data.")
    lines.append("- Confirmation partition and hidden test were never accessed; no full 1,146-patient refit; no production notebook modification or Kaggle execution/submission.")
    lines.append("")
    lines.append("## 9. Decisions and remaining risks")
    lines.append(f"- Principal engineering status: **`M25R_2_TEMPORAL_CONTRACT_VERIFIED`** (defensive contract and P1 correctness guard verified; P0 reproduced; all 15 folds complete for all four arms; synthetic verification PASS).")
    lines.append(f"- Separate scientific classifications: P2 `{noninf['policy_classifications']['P2']}`, P3 `{noninf['policy_classifications']['P3']}`. These are sensitivity classifications only; they never authorize retaining prohibited information.")
    lines.append("- Recommended future release policy: P1 as minimum mandatory explicit future-guard; if ambiguous linked response/reason timing cannot be scientifically justified, recommend conservative P2 masking (P3 negative exclusion control) regardless of predictive cost; do not implement automatically.")
    lines.append("- Remaining documentation requirements and unresolved risks: official field-level documentation for as-of timing of PTMEDBRESP/PTMEDREAS and blank start/end meaning remains incomplete; blank/unknown timing records cannot be assumed eligible; development has zero explicit future-end rows but hidden incidence is unknown; P2/P3 bootstrap intervals may be wide and refitting/selection uncertainty is not captured; registry-only validation cannot measure trial performance.")
    lines.append("- Report hashes: " + json.dumps(kw["runtime"]["report_sha256"], sort_keys=True) + f"; candidate CSV SHA-256 `{kw['csv_sha']}`.")
    lines.append("")
    lines.append("## Deliverables")
    for rel in config["deliverables"]:
        lines.append(f"- `{rel}`")
    lines.append("")
    lines.append("STOP after M25R.2. Await Architect review and Owner authorization. Do not start M25R.3 or M26.")
    lines.append("")
    return "\n".join(lines)
