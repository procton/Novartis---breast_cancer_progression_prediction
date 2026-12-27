"""M22 complementarity, AC margin-bin, subgroup and documentation sensitivity diagnostics."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    BASELINE_CONDITIONAL_COVARIATES,
    B00,
    B01,
    B02, B03, B04, B05, B06, B07, B08, B09, B10,
    B_TO_E,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    D01,
    DOCUMENTATION_STRATA,
    E_TO_B,
    ELIGIBLE_ENSEMBLES,
    ELIGIBLE_STANDALONE,
    ENSEMBLE_IDS,
    MARGIN_BINS,
    STANDALONE_IDS,
    SUBGROUP_ADEQUACY,
    VIEW_NAMES,
    VIEW_SLOT_INDICES,
)
from .scoring import aggregate_primary, reference_for_model
from .toxicity import parse_toxicity_raw_main


class M22PairDiagnosticsError(RuntimeError):
    """Invalid pair diagnostics inputs or accounting."""


def _units(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = diff > 0.0
    neg = diff < 0.0
    tie = ~(pos | neg)
    units = pos.astype(float) + 0.5 * tie.astype(float)
    return units, tie


def _acc_record() -> dict[str, float]:
    return {
        "pair_count": 0.0,
        "candidate_units": 0.0,
        "reference_units": 0.0,
        "recovered": 0.0,
        "lost": 0.0,
        "candidate_ties": 0.0,
        "reference_ties": 0.0,
        "disagreement_count": 0.0,
        "candidate_units_on_disagreement": 0.0,
        "reference_units_on_disagreement": 0.0,
    }


def _acc_add(
    acc: dict[str, float],
    mask: np.ndarray,
    cand_units: np.ndarray,
    ref_units: np.ndarray,
    cand_tie: np.ndarray,
    ref_tie: np.ndarray,
    cand_diff: np.ndarray,
    ref_diff: np.ndarray,
) -> None:
    n = int(mask.sum())
    if n == 0:
        return
    uc = cand_units[mask]
    ur = ref_units[mask]
    ct = cand_tie[mask]
    rt = ref_tie[mask]
    dc = np.sign(cand_diff[mask])
    dr = np.sign(ref_diff[mask])
    disagree = dc != dr
    acc["pair_count"] += n
    acc["candidate_units"] += float(uc.sum())
    acc["reference_units"] += float(ur.sum())
    acc["recovered"] += float(np.maximum(uc - ur, 0.0).sum())
    acc["lost"] += float(np.maximum(ur - uc, 0.0).sum())
    acc["candidate_ties"] += float(ct.sum())
    acc["reference_ties"] += float(rt.sum())
    nd = int(disagree.sum())
    acc["disagreement_count"] += nd
    if nd:
        acc["candidate_units_on_disagreement"] += float(uc[disagree].sum())
        acc["reference_units_on_disagreement"] += float(ur[disagree].sum())


def _finalize_acc(acc: Mapping[str, float], *, recovered_key: str = "recovered", lost_key: str = "lost") -> dict[str, Any]:
    n = int(acc["pair_count"])
    rec = float(acc[recovered_key]); lost = float(acc[lost_key])
    return {
        "pair_count": n,
        "candidate_concordance": float(acc["candidate_units"] / n) if n else None,
        "reference_concordance": float(acc["reference_units"] / n) if n else None,
        "recovered_equivalent_pairs": rec,
        "lost_equivalent_pairs": lost,
        "net_equivalent_pair_change": float(rec - lost),
        "candidate_prediction_tied_pairs": int(acc["candidate_ties"]),
        "reference_prediction_tied_pairs": int(acc["reference_ties"]),
        "prediction_tied_pair_fraction_candidate": float(acc["candidate_ties"] / n) if n else None,
        "prediction_tied_pair_fraction_reference": float(acc["reference_ties"] / n) if n else None,
        "disagreement_count": int(acc["disagreement_count"]),
        "disagreement_fraction": float(acc["disagreement_count"] / n) if n else None,
        "candidate_concordance_on_disagreement_pairs": (
            float(acc["candidate_units_on_disagreement"] / acc["disagreement_count"])
            if acc["disagreement_count"] > 0 else None
        ),
        "reference_concordance_on_disagreement_pairs": (
            float(acc["reference_units_on_disagreement"] / acc["disagreement_count"])
            if acc["disagreement_count"] > 0 else None
        ),
    }


def build_documentation_state_labels(context: Any) -> dict[str, str]:
    ids = list(context.dev_ids)
    raw = context.slice_raw(context.raw_main_clean, ids)
    table = parse_toxicity_raw_main(raw, ids)
    labels = {}
    for i, pid in enumerate(ids):
        Dc = table.totals["CTC"][i]; Ds = table.totals["SAE"][i]
        if not (np.isfinite(Dc) and np.isfinite(Ds)):
            labels[pid] = "unknown_or_missing_total"
            continue
        views = {g: table.views[g][i] for g in VIEW_NAMES}
        any_pos_detail = any(bool(np.any(np.isfinite(v) & (v > 0.0))) for v in views.values())
        any_tot_pos = bool(Dc > 0 or Ds > 0)
        if Dc == 0 and Ds == 0 and not any_pos_detail:
            labels[pid] = "documented_zero_no_positive_detail"
            continue
        complete = True
        positive_burden = any_tot_pos or any_pos_detail
        for fam_total, pair in ((Dc, ("CTCSOC", "CTCHLG")), (Ds, ("SAESOC", "SAEHLG"))):
            if fam_total > 0:
                for g in pair:
                    v = views[g]
                    if not bool(np.all(np.isfinite(v))):
                        complete = False
                        break
                    if not bool(np.any(np.isfinite(v) & (v > 0.0))):
                        complete = False
                        break
                if not complete:
                    break
            elif fam_total == 0:
                # positive detail with zero total is an inconsistency -> incomplete
                for g in pair:
                    if bool(np.any(np.isfinite(views[g]) & (views[g] > 0.0))):
                        complete = False
                        break
                if not complete:
                    break
        if positive_burden and complete:
            labels[pid] = "positive_complete_detail"
        else:
            labels[pid] = "positive_incomplete_detail"
    if set(labels.values()) - set(DOCUMENTATION_STRATA):
        raise M22PairDiagnosticsError("Unexpected documentation stratum label")
    return labels


def build_subgroup_masks(context: Any) -> dict[str, np.ndarray]:
    ids = list(context.dev_ids)
    raw = context.slice_raw(context.raw_main_clean, ids)
    table = parse_toxicity_raw_main(raw, ids)
    Dc = table.totals["CTC"]; Ds = table.totals["SAE"]
    ctc_pos = np.isfinite(Dc) & (Dc > 0.0)
    ctc_zero = np.isfinite(Dc) & (Dc == 0.0)
    sae_pos = np.isfinite(Ds) & (Ds > 0.0)
    sae_zero = np.isfinite(Ds) & (Ds == 0.0)
    docs = build_documentation_state_labels(context)
    labels = np.asarray([docs[p] for p in ids], dtype=object)
    # Full-development descriptive support map for rare-category subgroup definition.
    rare_support_map = {}
    for g in VIEW_NAMES:
        sup = []
        for j in range(table.views[g].shape[1]):
            sup.append(int(np.sum(np.isfinite(table.views[g][:, j]) & (table.views[g][:, j] > 0.0))))
        rare_support_map[g] = [j for j, s in enumerate(sup) if s < 10]
    rare_positive = np.zeros(len(ids), dtype=bool)
    for g, idx in rare_support_map.items():
        if idx:
            rare_positive |= np.any(np.isfinite(table.views[g][:, idx]) & (table.views[g][:, idx] > 0.0), axis=1)
    masks = {
        "CTC_positive": ctc_pos,
        "CTC_documented_zero": ctc_zero,
        "SAE_positive": sae_pos,
        "SAE_documented_zero": sae_zero,
        "CTC_and_SAE_positive": ctc_pos & sae_pos,
        "neither_documented_positive": ctc_zero & sae_zero,
        "positive_total_complete_retained_detail": labels == "positive_complete_detail",
        "positive_total_incomplete_retained_detail": labels == "positive_incomplete_detail",
        "positive_rare_category_mass": rare_positive,
        "no_positive_rare_category_mass": ~rare_positive,
        "unknown_or_insufficient_documentation": np.isin(labels, ["unknown_or_missing_total", "positive_incomplete_detail"]),
    }
    return masks


def _fold_pair_data(context: Any, collected: Mapping[str, Any]) -> list[dict[str, Any]]:
    folds = []
    for key in collected["keys"]:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a_idx, b_idx = build_comparable_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M22PairDiagnosticsError(f"Pair count mismatch at {key}")
        gap = times[b_idx] - times[a_idx]
        event_b = events[b_idx]
        stages_all = getattr(context.base, "stage_classes_by_id", {})
        if stages_all:
            stage_a = np.asarray([stages_all[p] for p in np.asarray(val_ids, dtype=object)[a_idx]], dtype=object)
            stage_b = np.asarray([stages_all[p] for p in np.asarray(val_ids, dtype=object)[b_idx]], dtype=object)
        else:
            stage_a = np.full(len(a_idx), "missing", dtype=object)
            stage_b = np.full(len(a_idx), "missing", dtype=object)
        iv_iv = (stage_a == "IV") & (stage_b == "IV")
        below = (stage_a == "below_IV") & (stage_b == "below_IV")
        cross = ((stage_a == "IV") & (stage_b == "below_IV")) | ((stage_a == "below_IV") & (stage_b == "IV"))
        unclass = ~(iv_iv | below | cross)
        strata_masks = {
            "all": np.ones(len(a_idx), dtype=bool),
            "event_event": event_b == 1,
            "event_censor": event_b == 0,
            "short_observed_gap_le_365": gap <= 365.0,
            "long_observed_gap_gt_365": gap > 365.0,
            "within_initial_stage_iv": iv_iv,
            "within_initial_stage_below_iv": below,
            "cross_initial_stage_supported": cross,
            "initial_stage_unclassified": unclass,
        }
        if not np.array_equal(strata_masks["short_observed_gap_le_365"] | strata_masks["long_observed_gap_gt_365"], strata_masks["all"]):
            raise M22PairDiagnosticsError("Short/long gap strata not exhaustive")
        if not np.array_equal(strata_masks["event_event"] | strata_masks["event_censor"], strata_masks["all"]):
            raise M22PairDiagnosticsError("Event strata not exhaustive")
        folds.append({
            "key": key, "val_ids": val_ids, "times": times, "events": events,
            "a_idx": a_idx, "b_idx": b_idx, "gap": gap, "strata_masks": strata_masks,
        })
    return folds


def build_ac_complementarity_and_margin(
    context: Any,
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    folds = _fold_pair_data(context, collected)
    keys = collected["keys"]
    # Per-fold AC margin arrays and bin masks.
    for fd in folds:
        key = fd["key"]
        AC = collected["ac_arrays"][key]
        a_idx, b_idx = fd["a_idx"], fd["b_idx"]
        diff = AC[a_idx] - AC[b_idx]
        absma = np.abs(diff)
        fd["abs_ac_margin"] = absma
        bins = {}
        for lo, hi, label in MARGIN_BINS:
            if label == MARGIN_BINS[-1][2]:
                m = (absma >= float(lo)) & (absma <= float(hi))
            else:
                m = (absma >= float(lo)) & (absma < float(hi))
            bins[label] = m
        union = np.zeros(len(a_idx), dtype=bool)
        for m in bins.values():
            if np.any(union & m):
                raise M22PairDiagnosticsError("AC margin bins overlap")
            union |= m
        if not np.all(union):
            raise M22PairDiagnosticsError("AC margin bins do not cover all pairs")
        fd["ac_bin_masks"] = bins
    # Spearman correlations within fold.
    spearman_vals: dict[str, dict[str, dict[str, list[float]]]] = {}
    for mid in ALL_MODEL_IDS:
        spearman_vals[mid] = {"standalone": {"vs_A": [], "vs_C": [], "vs_AC": []}, "ensemble": {"vs_A": [], "vs_C": [], "vs_AC": []}}
    for fd in folds:
        key = fd["key"]
        A = collected["reference_a"][key]; C = collected["reference_c"][key]; AC = collected["ac_arrays"][key]
        for mid in ALL_MODEL_IDS:
            B_id = E_TO_B[mid] if mid in ENSEMBLE_IDS else mid
            E_id = B_TO_E[B_id]
            for pred_kind, arr in (("standalone", collected["clean_arrays"][B_id][key]), ("ensemble", collected["clean_arrays"][E_id][key])):
                for rname, ref in (("vs_A", A), ("vs_C", C), ("vs_AC", AC)):
                    if len(arr) >= 2 and float(np.std(arr)) > 0 and float(np.std(ref)) > 0:
                        val = float(spearmanr(arr, ref).statistic)
                        if math.isfinite(val):
                            spearman_vals[mid][pred_kind][rname].append(val)
    # Pair metric accumulators per model and comparison type.
    combos = ("standalone_vs_AC", "ensemble_vs_AC", "standalone_vs_K03", "ensemble_vs_K03")
    acc_overall = {mid: {c: _acc_record() for c in combos} for mid in ALL_MODEL_IDS}
    acc_bins = {mid: {c: {label: _acc_record() for _, _, label in MARGIN_BINS} for c in combos} for mid in ALL_MODEL_IDS}
    strata_names = (
        "all", "event_event", "event_censor", "short_observed_gap_le_365", "long_observed_gap_gt_365",
        "within_initial_stage_iv", "within_initial_stage_below_iv", "cross_initial_stage_supported",
        "initial_stage_unclassified",
    )
    acc_strata = {mid: {c: {s: _acc_record() for s in strata_names} for c in combos} for mid in ALL_MODEL_IDS}
    total_pairs_all = 0
    for fd in folds:
        key = fd["key"]
        a_idx, b_idx = fd["a_idx"], fd["b_idx"]
        total_pairs_all += len(a_idx)
        AC = collected["ac_arrays"][key]
        K03 = collected["clean_arrays"]["E00"][key]
        diff_ac = AC[a_idx] - AC[b_idx]
        diff_k03 = K03[a_idx] - K03[b_idx]
        units_ac, tie_ac = _units(diff_ac)
        units_k03, tie_k03 = _units(diff_k03)
        for mid in ALL_MODEL_IDS:
            B_id = E_TO_B[mid] if mid in ENSEMBLE_IDS else mid
            E_id = B_TO_E[B_id]
            cand_preds = {
                "standalone": collected["clean_arrays"][B_id][key],
                "ensemble": collected["clean_arrays"][E_id][key],
            }
            for pred_kind in ("standalone", "ensemble"):
                p = cand_preds[pred_kind]
                diff_c = p[a_idx] - p[b_idx]
                units_c, tie_c = _units(diff_c)
                for ref_kind, ur, tr, dr, rkey in (
                    ("AC", units_ac, tie_ac, diff_ac, f"{pred_kind}_vs_AC"),
                    ("K03", units_k03, tie_k03, diff_k03, f"{pred_kind}_vs_K03"),
                ):
                    _acc_add(acc_overall[mid][rkey], fd["strata_masks"]["all"], units_c, ur, tie_c, tr, diff_c, dr)
                    for s in strata_names:
                        if s == "all":
                            continue
                        _acc_add(acc_strata[mid][rkey][s], fd["strata_masks"][s], units_c, ur, tie_c, tr, diff_c, dr)
                    for _, _, label in MARGIN_BINS:
                        _acc_add(acc_bins[mid][rkey][label], fd["ac_bin_masks"][label], units_c, ur, tie_c, tr, diff_c, dr)
    ac_primary = float(aggregate_primary(collected["ac_scores"], context.fold_index)["primary_c_index"])
    k03_primary = float(aggregate_primary(collected["clean_scores"]["E00"], context.fold_index)["primary_c_index"])
    per_model = {}
    per_model_bins = {}
    for mid in ALL_MODEL_IDS:
        B_id = E_TO_B[mid] if mid in ENSEMBLE_IDS else mid
        E_id = B_TO_E[B_id]
        B_primary = float(aggregate_primary(collected["clean_scores"][B_id], context.fold_index)["primary_c_index"])
        E_primary = float(aggregate_primary(collected["clean_scores"][E_id], context.fold_index)["primary_c_index"])
        overall = {c: _finalize_acc(acc_overall[mid][c]) for c in combos}
        strata_out = {
            c: {s: _finalize_acc(acc_strata[mid][c][s]) for s in strata_names}
            for c in combos
        }
        # verify strata sums equal overall pair counts for each combo
        for c in combos:
            for group_key, group_names in (
                ("event", ("event_event", "event_censor")),
                ("gap", ("short_observed_gap_le_365", "long_observed_gap_gt_365")),
                ("stage", ("within_initial_stage_iv", "within_initial_stage_below_iv", "cross_initial_stage_supported", "initial_stage_unclassified")),
            ):
                if sum(strata_out[c][s]["pair_count"] for s in group_names) != total_pairs_all:
                    raise M22PairDiagnosticsError(f"Strata pair count mismatch {mid}:{c}:{group_key}")
        bins_out = {}
        for c in combos:
            rows = []
            total_bin_pairs = 0
            for lo, hi, label in MARGIN_BINS:
                fin = _finalize_acc(acc_bins[mid][c][label])
                if fin["pair_count"] == 0:
                    continue
                total_bin_pairs += fin["pair_count"]
                row = {
                    "bin_label": label,
                    "lower_abs_ac_average_score_margin": float(lo),
                    "upper_abs_ac_average_score_margin": float(hi),
                    **fin,
                }
                rows.append(row)
            if total_bin_pairs != total_pairs_all:
                raise M22PairDiagnosticsError(f"Margin bin pair count mismatch {mid}:{c}")
            bins_out[c] = {
                "total_pair_instances": total_pairs_all,
                "bin_pair_support_sum": total_bin_pairs,
                "bins": rows,
            }
        per_model_bins[mid] = bins_out
        def _sp(pred_kind: str) -> dict[str, Any]:
            out = {}
            for rname, vals in spearman_vals[mid][pred_kind].items():
                out[rname] = {
                    "fold_count": len(vals),
                    "mean": float(np.mean(vals)) if vals else None,
                    "min": float(np.min(vals)) if vals else None,
                    "max": float(np.max(vals)) if vals else None,
                }
            return out
        per_model[mid] = {
            "model_id": mid,
            "panel_type": "ensemble" if mid in ENSEMBLE_IDS else "standalone_component_b",
            "corresponding_component_b": B_id,
            "corresponding_ensemble": E_id,
            "standalone_component_primary_concordance": B_primary,
            "final_ensemble_concordance": E_primary,
            "AC_diagnostic_primary_concordance": ac_primary,
            "K03_E00_primary_concordance": k03_primary,
            "marginal_contribution_vs_AC": {
                "standalone_score_minus_AC": float(B_primary - ac_primary),
                "ensemble_score_minus_AC": float(E_primary - ac_primary),
            },
            "marginal_contribution_vs_K03": {
                "standalone_score_minus_K03": float(B_primary - k03_primary),
                "ensemble_score_minus_K03": float(E_primary - k03_primary),
            },
            "within_fold_spearman_standalone": _sp("standalone"),
            "within_fold_spearman_ensemble": _sp("ensemble"),
            "versus_AC": {
                "standalone": overall["standalone_vs_AC"],
                "ensemble": overall["ensemble_vs_AC"],
            },
            "versus_K03": {
                "standalone": overall["standalone_vs_K03"],
                "ensemble": overall["ensemble_vs_K03"],
            },
            "strata": strata_out,
        }
    ac_report = {
        "schema_version": "m22-ac-complementarity-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "A_definition": "unchanged accepted K03 component A normalized training-reference step-ECDF prediction",
            "C_definition": "unchanged accepted K03 component C normalized training-reference step-ECDF prediction",
            "AC_diagnostic_reference": "AC=(A_norm+C_norm)/2; strictly diagnostic, never a feature, weight or routing rule",
            "K03_reference": "E00=(A_norm+B00_norm+C_norm)/3",
            "standalone_prediction": "candidate B_k training-reference step-ECDF normalized standalone risk",
            "ensemble_prediction": "E_k=(A_norm+B_k_norm+C_norm)/3 using actual final ensemble arithmetic",
            "equivalent_pair_units": "1 for correct strict risk ordering, 0.5 for tied prediction pair, 0 otherwise",
            "strata": "event/event, event/censor, observed gap <=365 vs >365 days, initial-stage IV/below-IV/cross/unclassified",
            "no_diagnostic_subgroup_or_margin_used_for_training_or_routing": True,
        },
        "AC_diagnostic_primary": ac_primary,
        "K03_reference_primary": k03_primary,
        "total_pair_instances_15fold": total_pairs_all,
        "per_model": per_model,
    }
    margin_report = {
        "schema_version": "m22-ac-margin-decomposition-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "margin_definition": "absolute difference in diagnostic AC average score |AC_i - AC_j| over comparable pair instances across 15 folds",
            "bins": [label for _, _, label in MARGIN_BINS],
            "bin_intervals": [[float(lo), float(hi), label] for lo, hi, label in MARGIN_BINS],
            "comparison_modes": list(combos),
            "strata": "all, event/event, event/censor, short/long observed gap, initial-stage IV/below-IV/cross/unclassified",
            "margin_bins_never_used_for_fitting_weighting_or_routing": True,
        },
        "per_model": per_model_bins,
    }
    return ac_report, margin_report


def build_clinical_domain_and_documentation(
    context: Any,
    collected: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    folds = _fold_pair_data(context, collected)
    ids = list(context.dev_ids)
    id_index = {pid: i for i, pid in enumerate(ids)}
    masks_global = build_subgroup_masks(context)
    doc_labels = build_documentation_state_labels(context)
    doc_labels_arr = np.asarray([doc_labels[p] for p in ids], dtype=object)
    events_dev = np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int)
    times_dev = np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float)
    base_compact = context.compact_frame("clean")
    # outcomes-independent baseline/ECOG summary per subgroup.
    baseline_desc = {}
    for sg_name, mask in masks_global.items():
        row = {}
        for col in ("age_group", "ecog_baseline", "stage_initial", "menopausal_status"):
            vals = pd.to_numeric(base_compact[col], errors="coerce").to_numpy(dtype=float)[mask]
            vals = vals[np.isfinite(vals)]
            row[col] = {
                "mean": float(vals.mean()) if len(vals) else None,
                "median": float(np.median(vals)) if len(vals) else None,
                "finite_count": int(len(vals)),
            }
        baseline_desc[sg_name] = row
    # Precompute fold membership arrays for each subgroup and doc state.
    sg_names = list(masks_global.keys())
    for fd in folds:
        val_ids = fd["val_ids"]
        sg_mem = {}
        for sg, mask in masks_global.items():
            sg_mem[sg] = np.asarray([bool(mask[id_index[p]]) for p in val_ids], dtype=bool)
        fd["sg_mem"] = sg_mem
        fd["doc_mem"] = np.asarray([doc_labels[p] for p in val_ids], dtype=object)
    # Precompute per-model per-fold pair units and reference units.
    model_ref = {mid: reference_for_model(mid) for mid in ALL_MODEL_IDS}
    pred_kind = {mid: ("ensemble" if mid in ENSEMBLE_IDS else "standalone") for mid in ALL_MODEL_IDS}
    # Subgroup accumulators.
    within_acc = {
        mid: {sg: {"pair_count": 0.0, "cand_units": 0.0, "ref_units": 0.0, "cand_fold_c": [], "ref_fold_c": []} for sg in sg_names}
        for mid in ALL_MODEL_IDS
    }
    cross_acc = {
        mid: {sg: {"pair_count": 0.0, "cand_units": 0.0, "ref_units": 0.0, "recovered": 0.0, "lost": 0.0,
                   "within_mask_pairs": 0, "within_recovered": 0.0, "within_lost": 0.0,
                   "involving_recovered": 0.0, "involving_lost": 0.0, "involving_net": 0.0}
              for sg in sg_names}
        for mid in ALL_MODEL_IDS
    }
    overall_acc = {mid: {"recovered": 0.0, "lost": 0.0, "net": 0.0, "pair_count": 0} for mid in ALL_MODEL_IDS}
    # Documentation warning accumulators.
    doc_acc = {mid: {"total_net": 0.0, "cross_net": 0.0, "within_net": 0.0, "cross_recovered": 0.0, "cross_lost": 0.0,
                     "total_recovered": 0.0, "total_lost": 0.0, "pair_count": 0, "cross_pair_count": 0} for mid in ALL_MODEL_IDS}
    for fd in folds:
        key = fd["key"]
        a_idx, b_idx = fd["a_idx"], fd["b_idx"]
        val_ids = fd["val_ids"]
        for mid in ALL_MODEL_IDS:
            B_id = E_TO_B[mid] if mid in ENSEMBLE_IDS else mid
            E_id = B_TO_E[B_id]
            cand_pred = collected["clean_arrays"][B_id if pred_kind[mid] == "standalone" else E_id][key]
            ref_id = model_ref[mid]
            ref_pred = collected["clean_arrays"][E_TO_B[ref_id] if ref_id in ENSEMBLE_IDS else ref_id][key]
            diff_c = cand_pred[a_idx] - cand_pred[b_idx]
            diff_r = ref_pred[a_idx] - ref_pred[b_idx]
            uc, tc = _units(diff_c)
            ur, tr = _units(diff_r)
            recovered = np.maximum(uc - ur, 0.0)
            lost = np.maximum(ur - uc, 0.0)
            net = uc - ur
            overall_acc[mid]["recovered"] += float(recovered.sum())
            overall_acc[mid]["lost"] += float(lost.sum())
            overall_acc[mid]["net"] += float(net.sum())
            overall_acc[mid]["pair_count"] += len(a_idx)
            # documentation decomposition
            doc_a = fd["doc_mem"][a_idx]; doc_b = fd["doc_mem"][b_idx]
            cross_doc = doc_a != doc_b
            doc_acc[mid]["total_net"] += float(net.sum())
            doc_acc[mid]["cross_net"] += float(net[cross_doc].sum())
            doc_acc[mid]["within_net"] += float(net[~cross_doc].sum())
            doc_acc[mid]["cross_recovered"] += float(recovered[cross_doc].sum())
            doc_acc[mid]["cross_lost"] += float(lost[cross_doc].sum())
            doc_acc[mid]["total_recovered"] += float(recovered.sum())
            doc_acc[mid]["total_lost"] += float(lost.sum())
            doc_acc[mid]["pair_count"] += len(a_idx)
            doc_acc[mid]["cross_pair_count"] += int(cross_doc.sum())
            # subgroup accumulation
            for sg in sg_names:
                mem = fd["sg_mem"][sg]
                mem_a = mem[a_idx]; mem_b = mem[b_idx]
                within_mask = mem_a & mem_b
                cross_mask = mem_a ^ mem_b
                inv_mask = mem_a | mem_b
                if within_mask.any():
                    wa = within_acc[mid][sg]
                    wa["pair_count"] += float(within_mask.sum())
                    wa["cand_units"] += float(uc[within_mask].sum())
                    wa["ref_units"] += float(ur[within_mask].sum())
                    # per-fold within-subgroup concordance from unique validation patients in subgroup
                    n_w = int(within_mask.sum())
                    # Fold c-index computed directly over subgroup validation patients:
                    idx_sub = np.where(mem)[0]
                    if len(idx_sub) >= 2:
                        ev_sub = fd["events"][idx_sub]; tm_sub = fd["times"][idx_sub]
                        sc_c = fold_registry_concordance(tm_sub, cand_pred[idx_sub], ev_sub)
                        if int(sc_c.comparable_pairs) > 0:
                            wa["cand_fold_c"].append(float(sc_c.c_index))
                            sc_r = fold_registry_concordance(tm_sub, ref_pred[idx_sub], ev_sub)
                            wa["ref_fold_c"].append(float(sc_r.c_index))
                ca = cross_acc[mid][sg]
                if cross_mask.any():
                    ca["pair_count"] += int(cross_mask.sum())
                    ca["cand_units"] += float(uc[cross_mask].sum())
                    ca["ref_units"] += float(ur[cross_mask].sum())
                    ca["recovered"] += float(recovered[cross_mask].sum())
                    ca["lost"] += float(lost[cross_mask].sum())
                if inv_mask.any():
                    ca["within_mask_pairs"] += int(within_mask.sum())
                    ca["within_recovered"] += float(recovered[within_mask].sum())
                    ca["within_lost"] += float(lost[within_mask].sum())
                    ca["involving_recovered"] += float(recovered[inv_mask].sum())
                    ca["involving_lost"] += float(lost[inv_mask].sum())
                    ca["involving_net"] += float(net[inv_mask].sum())
    # Subgroup adequacy and report rows.
    subgroup_defs = {k: f"predeclared descriptive toxicity/documentation subgroup: {k}" for k in sg_names}
    subgroup_support = {}
    for sg, mask in masks_global.items():
        ev = int(np.sum(events_dev[mask] == 1)); cens = int(np.sum(events_dev[mask] == 0)); n = int(mask.sum())
        pairs = 0
        if n > 0:
            pairs = len(build_comparable_pairs(events_dev[mask], times_dev[mask])[0])
        adequate = (
            n >= SUBGROUP_ADEQUACY["n_patients_min"] and ev >= SUBGROUP_ADEQUACY["events_min"]
            and cens >= SUBGROUP_ADEQUACY["censored_min"] and pairs >= SUBGROUP_ADEQUACY["comparable_pairs_min"]
        )
        subgroup_support[sg] = {
            "n_patients": n, "events": ev, "censored": cens, "comparable_pairs_full_development": int(pairs),
            "adequacy_rule": dict(SUBGROUP_ADEQUACY),
            "adequacy_status": "eligible_for_descriptive_subgroup_diagnostic" if adequate else "inadequate_descriptive_only",
            "descriptive_only": not adequate,
            "outcome_used_for_definition": False,
            "baseline_and_ecog_descriptive_associations": baseline_desc[sg],
        }
    model_subgroups = {}
    for mid in ALL_MODEL_IDS:
        sg_out = {}
        overall = overall_acc[mid]
        for sg in sg_names:
            wa = within_acc[mid][sg]; ca = cross_acc[mid][sg]
            n_w = int(wa["pair_count"])
            fold_delta = (
                float(np.mean(wa["cand_fold_c"]) - np.mean(wa["ref_fold_c"]))
                if wa["cand_fold_c"] and wa["ref_fold_c"] else None
            )
            sg_out[sg] = {
                **subgroup_support[sg],
                "definition": subgroup_defs[sg],
                "within_subgroup_pair_instances": n_w,
                "within_subgroup_pair_instance_concordance_candidate": float(wa["cand_units"] / n_w) if n_w else None,
                "within_subgroup_pair_instance_concordance_reference": float(wa["ref_units"] / n_w) if n_w else None,
                "within_subgroup_pair_instance_delta": float((wa["cand_units"] - wa["ref_units"]) / n_w) if n_w else None,
                "within_subgroup_valid_fold_count": len(wa["cand_fold_c"]),
                "within_subgroup_fold_mean_concordance_candidate": float(np.mean(wa["cand_fold_c"])) if wa["cand_fold_c"] else None,
                "within_subgroup_fold_mean_concordance_reference": float(np.mean(wa["ref_fold_c"])) if wa["ref_fold_c"] else None,
                "within_subgroup_fold_mean_delta": fold_delta,
                "cross_subgroup_pair_count": int(ca["pair_count"]),
                "cross_subgroup_concordance_candidate": float(ca["cand_units"] / ca["pair_count"]) if ca["pair_count"] else None,
                "cross_subgroup_concordance_reference": float(ca["ref_units"] / ca["pair_count"]) if ca["pair_count"] else None,
                "cross_subgroup_delta": float((ca["cand_units"] - ca["ref_units"]) / ca["pair_count"]) if ca["pair_count"] else None,
                "cross_subgroup_recovered_equivalent_pairs": float(ca["recovered"]),
                "cross_subgroup_lost_equivalent_pairs": float(ca["lost"]),
                "cross_subgroup_net_equivalent_pairs": float(ca["recovered"] - ca["lost"]),
                "within_subgroup_net_equivalent_pairs": float(ca["within_recovered"] - ca["within_lost"]),
                "involving_subgroup_recovered_equivalent_pairs": float(ca["involving_recovered"]),
                "involving_subgroup_lost_equivalent_pairs": float(ca["involving_lost"]),
                "involving_subgroup_net_equivalent_pairs": float(ca["involving_net"]),
                "overall_recovered_equivalent_pairs_model_vs_reference": float(overall["recovered"]),
                "overall_lost_equivalent_pairs_model_vs_reference": float(overall["lost"]),
                "overall_net_equivalent_pairs_model_vs_reference": float(overall["net"]),
                "involving_subgroup_share_of_positive_overall_net": (
                    float(ca["involving_net"] / overall["net"]) if overall["net"] > 1e-12 else None
                ),
            }
        model_subgroups[mid] = {
            "model_id": mid,
            "primary_prediction_kind": pred_kind[mid],
            "reference_model": model_ref[mid],
            "reference_prediction_kind": pred_kind[model_ref[mid]],
            "overall_pair_instances": overall["pair_count"],
            "overall_recovered_equivalent_pairs": float(overall["recovered"]),
            "overall_lost_equivalent_pairs": float(overall["lost"]),
            "overall_net_equivalent_pairs": float(overall["net"]),
            "subgroups": sg_out,
        }
    clinical_domain = {
        "schema_version": "m22-clinical-domain-diagnostics-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "prospective_descriptive_subpopulations_only": True,
            "no_model_selection_feature_exclusion_or_routing_by_subgroup": True,
            "no_treatment_effect_or_causal_claim": True,
            "no_transferability_claim_to_hidden_trial": True,
            "adequacy_rule": dict(SUBGROUP_ADEQUACY),
            "inadequate_subgroups_descriptive_only": True,
            "rare_category_subgroup_definition_note": "positive rare-category mass uses fixed full-development positive-support<10 map for descriptive subgroup definition only; modeling always uses fold-local support",
            "baseline_and_ecog_associations_descriptive_only": True,
        },
        "subgroup_definitions": subgroup_defs,
        "subgroup_support": subgroup_support,
        "per_model": model_subgroups,
    }
    # Documentation sensitivity and warning evaluation.
    clean_prim = {mid: float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"]) for mid in ALL_MODEL_IDS}
    detail_prim = {mid: float(scen_primaries[mid][COMPLETE_DETAIL_ABSENCE_SCENARIO]) for mid in ALL_MODEL_IDS}
    ed01_prim = clean_prim[B_TO_E[D01]]
    d01_prim = clean_prim[D01]
    doc_counts = {s: int(np.sum(doc_labels_arr == s)) for s in DOCUMENTATION_STRATA}
    per_candidate = {}
    for mid in ELIGIBLE_STANDALONE + ELIGIBLE_ENSEMBLES:
        ref_id = model_ref[mid]
        if mid in ENSEMBLE_IDS:
            B_id = E_TO_B[mid]
            ensemble_primary = clean_prim[mid]
            diagnostic_primary = ed01_prim
            diagnostic_comparison = float(ed01_prim - ensemble_primary)
            candidate_for_condition3 = ensemble_primary
        else:
            B_id = mid
            ensemble_primary = clean_prim[B_TO_E[mid]]
            diagnostic_primary = d01_prim
            diagnostic_comparison = float(d01_prim - clean_prim[mid])
            candidate_for_condition3 = clean_prim[mid]
        da = doc_acc[mid]
        total_net = da["total_net"]; cross_net = da["cross_net"]
        cond1_measurable = bool(total_net > 1e-12 and cross_net > 1e-12)
        cond1_ratio = float(cross_net / total_net) if cond1_measurable else None
        cond1 = bool(cond1_measurable and cond1_ratio is not None and cond1_ratio > 0.75)
        clean_delta_ref = float(clean_prim[mid] - clean_prim[ref_id])
        detail_delta_ref = float(detail_prim[mid] - detail_prim[ref_id])
        reduction_ref = float(clean_delta_ref - detail_delta_ref)
        reduction_k03 = float((clean_prim[mid] - clean_prim["E00"]) - (detail_prim[mid] - detail_prim["E00"]))
        reduction_candidate = float(clean_prim[mid] - detail_prim[mid])
        cond2 = bool(reduction_candidate > 0.005)
        cond3 = bool(diagnostic_primary >= candidate_for_condition3 - 0.0005)
        apparent_improvement = bool(clean_delta_ref > 0.0)
        warning = bool(apparent_improvement and (cond1 or cond2 or cond3))
        per_candidate[mid] = {
            "model_id": mid,
            "primary_reference": ref_id,
            "clean_primary": clean_prim[mid],
            "reference_clean_primary": clean_prim[ref_id],
            "clean_delta_vs_reference": clean_delta_ref,
            "apparent_positive_clean_improvement": apparent_improvement,
            "documentation_pair_decomposition": {
                "total_pair_instances": int(da["pair_count"]),
                "cross_documentation_state_pair_count": int(da["cross_pair_count"]),
                "total_net_equivalent_pair_change_vs_reference": float(total_net),
                "cross_documentation_state_net_equivalent_pair_change": float(cross_net),
                "within_documentation_state_net_equivalent_pair_change": float(da["within_net"]),
                "total_recovered": float(da["total_recovered"]),
                "total_lost": float(da["total_lost"]),
                "cross_state_recovered": float(da["cross_recovered"]),
                "cross_state_lost": float(da["cross_lost"]),
                "condition_1_positive_net_denominator_eligible": bool(total_net > 1e-12),
                "condition_1_cross_share_of_positive_net": cond1_ratio,
                "condition_1_triggered_gt_0.75": cond1,
                "note": "ratio reported only for positive net gain; null for zero or negative net gain",
            },
            "detail_removal": {
                "clean_primary": clean_prim[mid],
                "complete_detail_absence_primary": detail_prim[mid],
                "candidate_score_drop_under_detail_removal": reduction_candidate,
                "own_reference_relative_delta_reduction": reduction_ref,
                "k03_relative_delta_reduction": reduction_k03,
                "condition_2_triggered_gt_0.005": cond2,
            },
            "diagnostic_documentation_only_comparison": {
                "ensemble_clean_primary": ensemble_primary,
                "diagnostic_comparable_primary": diagnostic_primary,
                "diagnostic_minus_ensemble_primary": float(diagnostic_primary - ensemble_primary),
                "condition_3_triggered_within_0.0005": cond3,
            },
            "documentation_specialization_warning": warning,
            "warning_conditions_triggered": [i + 1 for i, flag in enumerate((cond1, cond2, cond3)) if flag],
        }
    doc_report = {
        "schema_version": "m22-documentation-sensitivity-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "documentation_strata": {
            "definitions": context.config["diagnostics_and_decision_rules"]["documentation_strata_definition"]["definitions"],
            "patient_counts": doc_counts,
            "nonoverlapping_exhaustive": all(sum(doc_counts.values()) == len(ids) for _ in [0]),
            "total_development_patients": len(ids),
        },
        "diagnostic_documentation_only_models": {
            "D01_standalone_primary": d01_prim,
            "ED01_ensemble_primary": ed01_prim,
            "E00_K03_primary": clean_prim["E00"],
            "ED01_minus_E00": float(ed01_prim - clean_prim["E00"]),
            "D01_minus_B00": float(d01_prim - clean_prim[B00]),
        },
        "warning_label": "M22_DOCUMENTATION_SPECIALIZATION_WARNING",
        "per_candidate": per_candidate,
        "warning_requires_apparent_positive_clean_improvement": True,
        "no_model_selection_or_routing_by_documentation_state": True,
    }
    return clinical_domain, doc_report
