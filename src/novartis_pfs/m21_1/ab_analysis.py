"""Stage I dedicated A/B complementarity and margin-bin audit for M21.1."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    ENSEMBLE_TO_RANKER,
    ENSEMBLE_IDS,
    MARGIN_BINS,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
)

STRATA = (
    "all",
    "event_event",
    "event_censor",
    "within_initial_stage_iv",
    "within_initial_stage_below_iv",
    "cross_initial_stage_supported",
    "short_observed_gap_le_365",
    "long_observed_gap_gt_365",
)


class M21_1ABError(RuntimeError):
    """Invalid A/B complementarity inputs or accounting."""


def _units(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = diff > 0.0
    neg = diff < 0.0
    tie = ~(pos | neg)
    units = pos.astype(np.float64) + 0.5 * tie.astype(np.float64)
    return units, pos, neg


def _empty_acc() -> dict[str, Any]:
    return {
        "pair_count": 0,
        "ab_units": 0.0,
        "c_units": 0.0,
        "k03_units": 0.0,
        "ensemble_units": 0.0,
        "c_concordance_on_ab_disagreement_units": 0.0,
        "ab_concordance_on_ab_disagreement_units": 0.0,
        "c_vs_ab_disagreement_count": 0,
        "c_vs_ab_disagreement_fraction": None,
        "c_corrects_incorrect_ab_count": 0,
        "c_reverses_correct_ab_count": 0,
        "c_preserves_correct_ab_count": 0,
        "c_both_correct_count": 0,
        "c_both_incorrect_count": 0,
        "c_agrees_with_ab_nonzero_ordering_count": 0,
        "c_creates_tie_count": 0,
        "c_removes_tie_count": 0,
        "c_both_tie_count": 0,
        "ensemble_corrects_incorrect_ab_count": 0,
        "ensemble_reverses_correct_ab_count": 0,
        "ensemble_preserves_correct_ab_count": 0,
        "ensemble_both_correct_count": 0,
        "ensemble_both_incorrect_count": 0,
        "ensemble_agrees_with_ab_nonzero_ordering_count": 0,
        "ensemble_creates_tie_count": 0,
        "ensemble_removes_tie_count": 0,
        "ensemble_both_tie_count": 0,
        "ensemble_vs_ab_recovered_equivalent_pairs": 0.0,
        "ensemble_vs_ab_lost_equivalent_pairs": 0.0,
        "ensemble_vs_ab_net_equivalent_pair_change": 0.0,
        "candidate_vs_ab_recovered_equivalent_pairs": 0.0,
        "candidate_vs_ab_lost_equivalent_pairs": 0.0,
        "candidate_vs_ab_net_equivalent_pair_change": 0.0,
        "ensemble_vs_k03_recovered_equivalent_pairs": 0.0,
        "ensemble_vs_k03_lost_equivalent_pairs": 0.0,
        "ensemble_vs_k03_net_equivalent_pair_change": 0.0,
        "candidate_prediction_tied_pairs": 0,
        "ab_prediction_tied_pairs": 0,
        "ensemble_prediction_tied_pairs": 0,
    }


def _accumulate(
    acc: dict[str, Any],
    mask: np.ndarray,
    *,
    ab_diff: np.ndarray,
    c_diff: np.ndarray,
    e_diff: np.ndarray,
    k_diff: np.ndarray,
) -> None:
    n = int(mask.sum())
    if n == 0:
        return
    a = ab_diff[mask]
    c = c_diff[mask]
    e = e_diff[mask]
    k = k_diff[mask]
    uab, ab_pos, ab_neg = _units(a)
    uc, c_pos, c_neg = _units(c)
    ue, e_pos, e_neg = _units(e)
    uk, _k_pos, _k_neg = _units(k)
    ab_tie = ~(ab_pos | ab_neg)
    c_tie = ~(c_pos | c_neg)
    e_tie = ~(e_pos | e_neg)
    acc["pair_count"] += n
    acc["ab_units"] += float(uab.sum())
    acc["c_units"] += float(uc.sum())
    acc["k03_units"] += float(uk.sum())
    acc["ensemble_units"] += float(ue.sum())
    acc["candidate_prediction_tied_pairs"] += int(c_tie.sum())
    acc["ab_prediction_tied_pairs"] += int(ab_tie.sum())
    acc["ensemble_prediction_tied_pairs"] += int(e_tie.sum())
    # C vs AB disagreement (including tie mismatch).
    disagree = (c_pos != ab_pos) | (c_neg != ab_neg)
    nd = int(disagree.sum())
    acc["c_vs_ab_disagreement_count"] += nd
    acc["c_concordance_on_ab_disagreement_units"] += float(uc[disagree].sum()) if nd else 0.0
    acc["ab_concordance_on_ab_disagreement_units"] += float(uab[disagree].sum()) if nd else 0.0
    # Standalone C vs AB behavior.
    acc["c_corrects_incorrect_ab_count"] += int(np.sum(ab_neg & c_pos))
    acc["c_reverses_correct_ab_count"] += int(np.sum(ab_pos & c_neg))
    acc["c_preserves_correct_ab_count"] += int(np.sum(ab_pos & c_pos))
    acc["c_both_correct_count"] += int(np.sum(ab_pos & c_pos))
    acc["c_both_incorrect_count"] += int(np.sum(ab_neg & c_neg))
    acc["c_agrees_with_ab_nonzero_ordering_count"] += int(np.sum((ab_pos & c_pos) | (ab_neg & c_neg)))
    acc["c_creates_tie_count"] += int(np.sum((~ab_tie) & c_tie))
    acc["c_removes_tie_count"] += int(np.sum(ab_tie & (~c_tie)))
    acc["c_both_tie_count"] += int(np.sum(ab_tie & c_tie))
    # Actual ensemble vs AB behavior (using actual arithmetic ensemble differences).
    acc["ensemble_corrects_incorrect_ab_count"] += int(np.sum(ab_neg & e_pos))
    acc["ensemble_reverses_correct_ab_count"] += int(np.sum(ab_pos & e_neg))
    acc["ensemble_preserves_correct_ab_count"] += int(np.sum(ab_pos & e_pos))
    acc["ensemble_both_correct_count"] += int(np.sum(ab_pos & e_pos))
    acc["ensemble_both_incorrect_count"] += int(np.sum(ab_neg & e_neg))
    acc["ensemble_agrees_with_ab_nonzero_ordering_count"] += int(np.sum((ab_pos & e_pos) | (ab_neg & e_neg)))
    acc["ensemble_creates_tie_count"] += int(np.sum((~ab_tie) & e_tie))
    acc["ensemble_removes_tie_count"] += int(np.sum(ab_tie & (~e_tie)))
    acc["ensemble_both_tie_count"] += int(np.sum(ab_tie & e_tie))
    acc["ensemble_vs_ab_recovered_equivalent_pairs"] += float(np.maximum(ue - uab, 0.0).sum())
    acc["ensemble_vs_ab_lost_equivalent_pairs"] += float(np.maximum(uab - ue, 0.0).sum())
    acc["ensemble_vs_ab_net_equivalent_pair_change"] += float((ue - uab).sum())
    acc["candidate_vs_ab_recovered_equivalent_pairs"] += float(np.maximum(uc - uab, 0.0).sum())
    acc["candidate_vs_ab_lost_equivalent_pairs"] += float(np.maximum(uab - uc, 0.0).sum())
    acc["candidate_vs_ab_net_equivalent_pair_change"] += float((uc - uab).sum())
    acc["ensemble_vs_k03_recovered_equivalent_pairs"] += float(np.maximum(ue - uk, 0.0).sum())
    acc["ensemble_vs_k03_lost_equivalent_pairs"] += float(np.maximum(uk - ue, 0.0).sum())
    acc["ensemble_vs_k03_net_equivalent_pair_change"] += float((ue - uk).sum())


def _finalize_acc(acc: dict[str, Any]) -> dict[str, Any]:
    n = int(acc["pair_count"])
    out = dict(acc)
    def _c(key: str) -> float | None:
        return float(acc[key] / n) if n > 0 else None
    out.update({
        "ab_concordance": _c("ab_units"),
        "candidate_concordance": _c("c_units"),
        "k03_concordance": _c("k03_units"),
        "ensemble_concordance": _c("ensemble_units"),
        "c_vs_ab_disagreement_fraction": (float(acc["c_vs_ab_disagreement_count"] / n) if n > 0 else None),
        "candidate_concordance_on_c_vs_ab_disagreement_pairs": (
            float(acc["c_concordance_on_ab_disagreement_units"] / acc["c_vs_ab_disagreement_count"])
            if acc["c_vs_ab_disagreement_count"] > 0 else None
        ),
        "ab_concordance_on_c_vs_ab_disagreement_pairs": (
            float(acc["ab_concordance_on_ab_disagreement_units"] / acc["c_vs_ab_disagreement_count"])
            if acc["c_vs_ab_disagreement_count"] > 0 else None
        ),
        "c_corrects_incorrect_ab_fraction": float(acc["c_corrects_incorrect_ab_count"] / n) if n > 0 else None,
        "c_reverses_correct_ab_fraction": float(acc["c_reverses_correct_ab_count"] / n) if n > 0 else None,
        "c_preserves_correct_ab_fraction": float(acc["c_both_correct_count"] / n) if n > 0 else None,
        "c_both_incorrect_fraction": float(acc["c_both_incorrect_count"] / n) if n > 0 else None,
        "c_agrees_with_ab_nonzero_ordering_fraction": float(acc["c_agrees_with_ab_nonzero_ordering_count"] / n) if n > 0 else None,
        "ensemble_corrects_incorrect_ab_fraction": float(acc["ensemble_corrects_incorrect_ab_count"] / n) if n > 0 else None,
        "ensemble_reverses_correct_ab_fraction": float(acc["ensemble_reverses_correct_ab_count"] / n) if n > 0 else None,
        "ensemble_preserves_correct_ab_fraction": float(acc["ensemble_both_correct_count"] / n) if n > 0 else None,
        "ensemble_both_incorrect_fraction": float(acc["ensemble_both_incorrect_count"] / n) if n > 0 else None,
        "ensemble_agrees_with_ab_nonzero_ordering_fraction": float(acc["ensemble_agrees_with_ab_nonzero_ordering_count"] / n) if n > 0 else None,
        "pair_ranking_disagreement_fraction_including_ties": float(acc["c_vs_ab_disagreement_count"] / n) if n > 0 else None,
    })
    return out


def build_ab_analysis(
    context: Any,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    fold_data: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = sorted(context.fold_index)
    fd_by_key = {fd.key: fd for fd in fold_data}
    # Accumulators per ranker: overall, per stratum, per margin bin.
    acc_overall = {rid: _empty_acc() for rid in RANKER_IDS}
    acc_strata = {rid: {s: _empty_acc() for s in STRATA} for rid in RANKER_IDS}
    acc_bins = {
        rid: {label: _empty_acc() for _, _, label in MARGIN_BINS}
        for rid in RANKER_IDS
    }
    # Pairwise disagreement with A, B, AB overall and per-fold Spearman.
    disagreement_ref = {rid: {ref: {"pairs": 0, "disagree": 0, "cand_units_disagree": 0.0, "ref_units_disagree": 0.0} for ref in ("A", "B", "AB")} for rid in RANKER_IDS}
    spearman_fold = {rid: {"vs_A": [], "vs_B": [], "vs_AB": []} for rid in RANKER_IDS}
    margin_abs_min = np.inf
    margin_abs_max = -np.inf
    total_pair_instances = 0
    for key in keys:
        ck = checkpoints[key]
        fd = fd_by_key[key]
        val_ids = list(fd.val_ids)
        if len(ck["ab_norm_clean"]["A_norm_clean"]) != len(val_ids):
            raise M21_1ABError(f"A/B checkpoint length mismatch at {key}")
        A = np.asarray(ck["ab_norm_clean"]["A_norm_clean"], dtype=np.float64)
        B = np.asarray(ck["ab_norm_clean"]["B_norm_clean"], dtype=np.float64)
        AB = 0.5 * (A + B)
        a_idx, b_idx = fd.a_idx, fd.b_idx
        if len(a_idx) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise M21_1ABError("Pair data count mismatch")
        total_pair_instances += len(a_idx)
        gap = np.asarray(fd.gap, dtype=np.float64)
        stratum_masks = {
            "all": np.ones(len(a_idx), dtype=bool),
            "event_event": np.asarray(fd.masks["event_event"], dtype=bool),
            "event_censor": np.asarray(fd.masks["event_censor"], dtype=bool),
            "within_initial_stage_iv": np.asarray(fd.masks["within_initial_stage_iv"], dtype=bool),
            "within_initial_stage_below_iv": np.asarray(fd.masks["within_initial_stage_below_iv"], dtype=bool),
            "cross_initial_stage_supported": np.asarray(fd.masks["cross_initial_stage_supported"], dtype=bool),
            "short_observed_gap_le_365": gap <= 365.0,
            "long_observed_gap_gt_365": gap > 365.0,
        }
        if not np.array_equal(stratum_masks["short_observed_gap_le_365"] | stratum_masks["long_observed_gap_gt_365"], stratum_masks["all"]):
            raise M21_1ABError("Short/long gap strata are not exhaustive")
        AB_diff = AB[a_idx] - AB[b_idx]
        A_diff = A[a_idx] - A[b_idx]
        B_diff = B[a_idx] - B[b_idx]
        abs_ab_margin = np.abs(AB_diff)
        margin_abs_min = min(margin_abs_min, float(abs_ab_margin.min()) if len(abs_ab_margin) else margin_abs_min)
        margin_abs_max = max(margin_abs_max, float(abs_ab_margin.max()) if len(abs_ab_margin) else margin_abs_max)
        bin_masks: dict[str, np.ndarray] = {}
        for lo, hi, label in MARGIN_BINS:
            if label == MARGIN_BINS[-1][2]:
                m = (abs_ab_margin >= float(lo)) & (abs_ab_margin <= float(hi))
            else:
                m = (abs_ab_margin >= float(lo)) & (abs_ab_margin < float(hi))
            bin_masks[label] = m
        union_bins = np.zeros(len(a_idx), dtype=bool)
        for label, m in bin_masks.items():
            if np.any(union_bins & m):
                raise M21_1ABError("Margin bins overlap")
            union_bins |= m
        if not np.all(union_bins):
            raise M21_1ABError(f"Margin bins do not cover all pairs at {key}")
        for rid in RANKER_IDS:
            C_norm = np.asarray(ck["ranker_predictions"]["normalized"][rid]["clean"], dtype=np.float64)
            E = np.asarray(ck["ensemble_predictions"][RANKER_TO_ENSEMBLE[rid]]["clean"], dtype=np.float64)
            K03 = np.asarray(ck["ensemble_predictions"]["E00"]["clean"], dtype=np.float64)
            C_diff = C_norm[a_idx] - C_norm[b_idx]
            E_diff = E[a_idx] - E[b_idx]
            K_diff = K03[a_idx] - K03[b_idx]
            # Disagreement with A/B/AB overall on all pairs.
            for ref_name, ref_arr in (("A", A), ("B", B), ("AB", AB)):
                ref_diff = ref_arr[a_idx] - ref_arr[b_idx]
                uc, c_pos, c_neg = _units(C_diff)
                ur, r_pos, r_neg = _units(ref_diff)
                disagree = (c_pos != r_pos) | (c_neg != r_neg)
                d = disagreement_ref[rid][ref_name]
                d["pairs"] += int(len(C_diff))
                nd = int(disagree.sum())
                d["disagree"] += nd
                if nd:
                    d["cand_units_disagree"] += float(uc[disagree].sum())
                    d["ref_units_disagree"] += float(ur[disagree].sum())
            # Spearman within fold.
            for ref_name, ref_vec in (("vs_A", A), ("vs_B", B), ("vs_AB", AB)):
                if np.std(C_norm) > 0 and np.std(ref_vec) > 0:
                    val = float(spearmanr(C_norm, ref_vec).statistic)
                    if np.isfinite(val):
                        spearman_fold[rid][ref_name].append(val)
            # Accumulate strata and bins.
            for label, mask in stratum_masks.items():
                _accumulate(
                    acc_strata[rid][label], mask,
                    ab_diff=AB_diff, c_diff=C_diff, e_diff=E_diff, k_diff=K_diff,
                )
                if label == "all":
                    _accumulate(acc_overall[rid], mask, ab_diff=AB_diff, c_diff=C_diff, e_diff=E_diff, k_diff=K_diff)
            for label, mask in bin_masks.items():
                _accumulate(
                    acc_bins[rid][label], mask,
                    ab_diff=AB_diff, c_diff=C_diff, e_diff=E_diff, k_diff=K_diff,
                )
    # Finalize structures.
    ranker_out: dict[str, Any] = {}
    bins_out: dict[str, Any] = {rid: {} for rid in RANKER_IDS}
    for rid in RANKER_IDS:
        overall = _finalize_acc(acc_overall[rid])
        strata_out = {s: _finalize_acc(acc_strata[rid][s]) for s in STRATA}
        # Internal consistency checks.
        if overall["pair_count"] != total_pair_instances:
            raise M21_1ABError(f"Overall pair count mismatch for {rid}")
        if strata_out["short_observed_gap_le_365"]["pair_count"] + strata_out["long_observed_gap_gt_365"]["pair_count"] != total_pair_instances:
            raise M21_1ABError("Short+long gap strata do not reconstruct total")
        if strata_out["event_event"]["pair_count"] + strata_out["event_censor"]["pair_count"] != total_pair_instances:
            raise M21_1ABError("Event-status strata do not reconstruct total")
        bins_rid = []
        bin_pair_sum = 0
        for lo, hi, label in MARGIN_BINS:
            fin = _finalize_acc(acc_bins[rid][label])
            if fin["pair_count"] == 0:
                continue
            bin_pair_sum += int(fin["pair_count"])
            bins_rid.append({
                "bin_label": label,
                "lower_abs_ab_average_score_margin": float(lo),
                "upper_abs_ab_average_score_margin": float(hi),
                "pair_support": int(fin["pair_count"]),
                "ab_concordance": fin["ab_concordance"],
                "candidate_concordance": fin["candidate_concordance"],
                "k03_concordance": fin["k03_concordance"],
                "candidate_ensemble_concordance": fin["ensemble_concordance"],
                "actual_recovered_equivalent_pairs_ensemble_vs_ab": fin["ensemble_vs_ab_recovered_equivalent_pairs"],
                "actual_lost_equivalent_pairs_ensemble_vs_ab": fin["ensemble_vs_ab_lost_equivalent_pairs"],
                "net_improvement_equivalent_pairs_ensemble_vs_ab": fin["ensemble_vs_ab_net_equivalent_pair_change"],
                "ensemble_corrects_incorrect_ab_count": fin["ensemble_corrects_incorrect_ab_count"],
                "ensemble_reverses_correct_ab_count": fin["ensemble_reverses_correct_ab_count"],
                "candidate_corrects_incorrect_ab_count": fin["c_corrects_incorrect_ab_count"],
                "candidate_reverses_correct_ab_count": fin["c_reverses_correct_ab_count"],
            })
        if bin_pair_sum != total_pair_instances:
            raise M21_1ABError(f"Margin bin pair support total mismatch for {rid}: {bin_pair_sum}")
        bins_out[rid] = {
            "total_pair_instances": total_pair_instances,
            "bin_pair_support_sum": bin_pair_sum,
            "bins": bins_rid,
        }
        dis = {}
        for ref_name, d in disagreement_ref[rid].items():
            pairs = int(d["pairs"])
            nd = int(d["disagree"])
            dis[ref_name] = {
                "pairs": pairs,
                "disagreement_count": nd,
                "disagreement_fraction": float(nd / pairs) if pairs else None,
                "candidate_concordance_on_disagreement_pairs": (
                    float(d["cand_units_disagree"] / nd) if nd else None
                ),
                "reference_concordance_on_disagreement_pairs": (
                    float(d["ref_units_disagree"] / nd) if nd else None
                ),
            }
        spearman_summary = {
            k: {
                "mean": float(np.mean(v)) if v else None,
                "min": float(np.min(v)) if v else None,
                "max": float(np.max(v)) if v else None,
                "fold_count": len(v),
            } for k, v in spearman_fold[rid].items()
        }
        ranker_out[rid] = {
            "ranker_id": rid,
            "corresponding_ensemble_id": RANKER_TO_ENSEMBLE[rid],
            "overall": overall,
            "strata": strata_out,
            "disagreement_with_A_B_AB": dis,
            "within_fold_spearman": spearman_summary,
        }
    ab_comp = {
        "schema_version": "m21-1-ab-complementarity-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "A_definition": "accepted unchanged K03 component A normalized prediction (training-reference step ECDF)",
            "B_definition": "accepted unchanged K03 component B normalized prediction (training-reference step ECDF)",
            "C_definition": "normalized candidate ranker Rk prediction under its own outer-training step ECDF reference",
            "AB_diagnostic_reference": "AB=(A+B)/2; strictly diagnostic, not a deployment candidate",
            "ensemble_definition": "E_k=(A+B+C)/3 using arithmetic ensemble scores for actual correction classification",
            "strata_overlap_warning": "event/stage/gap strata overlap and must not be summed; short+long and event_event+event_censor are exhaustive partitions.",
        },
        "definitions": {
            "margin_AB": "(A_i-A_j)+(B_i-B_j) = 2*(AB_i-AB_j)",
            "margin_C": "C_i-C_j",
            "margin_ensemble": "margin_AB+margin_C = 3*(E_i-E_j)",
            "ab_average_score_margin": "abs(AB_i-AB_j)=abs(margin_AB)/2 used for fixed margin bins",
            "correct": "positive prediction risk margin for earlier-event anchor i (concordance units 1, tie 0.5, incorrect 0)",
            "c_corrects_incorrect_ab": "margin_AB<0 and margin_C>0",
            "c_reverses_correct_ab": "margin_AB>0 and margin_C<0",
            "c_preserves_ab_order": "margin_AB and margin_C both nonzero with same sign",
            "creates_tie": "AB nonzero margin and C zero margin",
            "removes_tie": "AB zero margin and C nonzero margin",
            "actual_ensemble_corrections": "classified from actual arithmetic ensemble prediction difference vs AB difference",
            "equivalent_pairs": "sum of difference in pair concordance units; recovered=max(candidate-reference,0), lost=max(reference-candidate,0), net=recovered-lost",
        },
        "total_pair_instances_15fold": int(total_pair_instances),
        "absolute_ab_average_score_margin_min": float(margin_abs_min),
        "absolute_ab_average_score_margin_max": float(margin_abs_max),
        "rankers": ranker_out,
        "ensemble_to_ranker": dict(ENSEMBLE_TO_RANKER),
    }
    ab_margins = {
        "schema_version": "m21-1-ab-margin-decomposition-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definitions": ab_comp["definitions"],
        "scope": {
            "margin_bins_defined_on_ab_average_score_scale": True,
            "bins_fixed_before_survival_evaluation": True,
            "bins_not_used_for_fitting_weighting_or_routing": True,
            "pair_support_sum_equals_total": True,
        },
        "total_pair_instances_15fold": int(total_pair_instances),
        "by_ranker": bins_out,
    }
    return ab_comp, ab_margins
