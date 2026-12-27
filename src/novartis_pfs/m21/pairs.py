"""M21 comparable-pair diagnostics including anonymous joint-pattern strata."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.m20.pairs import ALL_PAIR_CATEGORIES as M20_PAIR_CATEGORIES
from novartis_pfs.m20.pairs import DISJOINT_PARTITIONS as M20_DISJOINT_PARTITIONS
from novartis_pfs.m20.pairs import build_fold_pair_data as build_m20_fold_pair_data

from .categorical import MISSING_CATEGORY, TUPLE_FIELD_NAMES
from .config import ALL_MODEL_IDS, ALL_PRIMARY_COMPARISONS, ENSEMBLE_TO_RANKER, ENSEMBLE_ORDER, RANKER_ORDER, TREE_CONTROL_IDS

M21_GROUPS = ("R", "M", "T", "S")
M21_CATEGORY_PREFIXES = tuple(
    f"m21_{g}_{kind}"
    for g in M21_GROUPS
    for kind in ("same_pattern", "different_pattern", "both_supported", "at_least_one_pooled", "at_least_one_unseen", "at_least_one_incomplete")
) + (
    "m21_all_groups_both_supported",
    "m21_any_group_at_least_one_pooled",
    "m21_any_group_at_least_one_unseen",
    "m21_any_group_at_least_one_incomplete",
)
ALL_M21_PAIR_CATEGORIES = tuple(M20_PAIR_CATEGORIES) + M21_CATEGORY_PREFIXES


class M21PairError(RuntimeError):
    """Invalid M21 pair diagnostics."""


def _raw_tuple_keys(frame: Any, group: str) -> tuple[list[str], np.ndarray]:
    cols = list(TUPLE_FIELD_NAMES[group])
    keys = []
    complete = []
    for row in frame.loc[:, cols].astype(str).itertuples(index=False, name=None):
        complete.append(all(v != MISSING_CATEGORY for v in row))
        keys.append("|".join(row))
    return keys, np.asarray(complete, dtype=bool)


def build_m21_fold_pair_data(context: Any, key: tuple[int, int], checkpoint: Mapping[str, Any]) -> Any:
    fd = build_m20_fold_pair_data(context, key)
    val_ids = list(fd.val_ids)
    frame = context.categorical_frame_clean.loc[val_ids]
    states_checkpoint = checkpoint.get("tuple_validation_states", {})
    a_idx, b_idx = fd.a_idx, fd.b_idx
    masks: dict[str, np.ndarray] = dict(fd.masks)
    group_stats: dict[str, dict[str, np.ndarray]] = {}
    for group in M21_GROUPS:
        if group not in states_checkpoint:
            raise M21PairError(f"Checkpoint missing tuple validation states for group {group}")
        states = list(states_checkpoint[group])
        if len(states) != len(val_ids):
            raise M21PairError("Tuple validation state length mismatch")
        keys, complete = _raw_tuple_keys(frame, group)
        key_arr = np.asarray(keys, dtype=object)
        state_arr = np.asarray(states, dtype=object)
        same_complete = complete[a_idx] & complete[b_idx] & (key_arr[a_idx] == key_arr[b_idx])
        diff_complete = complete[a_idx] & complete[b_idx] & (key_arr[a_idx] != key_arr[b_idx])
        sa, sb = state_arr[a_idx], state_arr[b_idx]
        both_supported = (sa == "supported") & (sb == "supported")
        at_pooled = (sa == "pooled") | (sb == "pooled")
        at_unseen = (sa == "unseen") | (sb == "unseen")
        at_incomplete = (sa == "incomplete") | (sb == "incomplete")
        masks[f"m21_{group}_same_pattern"] = same_complete
        masks[f"m21_{group}_different_pattern"] = diff_complete
        masks[f"m21_{group}_both_supported"] = both_supported
        masks[f"m21_{group}_at_least_one_pooled"] = at_pooled
        masks[f"m21_{group}_at_least_one_unseen"] = at_unseen
        masks[f"m21_{group}_at_least_one_incomplete"] = at_incomplete
        group_stats[group] = {
            "both_supported": both_supported, "at_pooled": at_pooled,
            "at_unseen": at_unseen, "at_incomplete": at_incomplete,
        }
    masks["m21_all_groups_both_supported"] = np.logical_and.reduce([group_stats[g]["both_supported"] for g in M21_GROUPS])
    for name, suffix in (
        ("m21_any_group_at_least_one_pooled", "at_pooled"),
        ("m21_any_group_at_least_one_unseen", "at_unseen"),
        ("m21_any_group_at_least_one_incomplete", "at_incomplete"),
    ):
        masks[name] = np.logical_or.reduce([group_stats[g][suffix] for g in M21_GROUPS])
    fd.masks = masks
    return fd


def _spearman_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    value = float(spearmanr(a, b).statistic)
    return value if math.isfinite(value) else None


def evaluate_pair_strata_m21(
    *,
    fold_data: Sequence[Any],
    primary_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
    model_ids: Sequence[str] = ALL_MODEL_IDS,
    comparisons: Sequence[tuple[str, str]] = ALL_PRIMARY_COMPARISONS,
) -> dict[str, Any]:
    ids = list(model_ids)
    cats = list(ALL_M21_PAIR_CATEGORIES)
    total_pairs = int(sum(len(fd.a_idx) for fd in fold_data))
    # Validate predictions.
    preds: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for fd in fold_data:
        preds[fd.key] = {}
        for mid in ids:
            if mid not in primary_predictions[fd.key]:
                raise M21PairError(f"Missing predictions for {mid}:{fd.key}")
            arr = np.asarray(primary_predictions[fd.key][mid], dtype=float).reshape(-1)
            if len(arr) != len(fd.val_ids) or not bool(np.isfinite(arr).all()):
                raise M21PairError(f"Invalid predictions for {mid}:{fd.key}")
            preds[fd.key][mid] = arr
    model_acc = {mid: {cat: {"count": 0, "units": 0.0, "ties": 0, "patients": set()} for cat in cats} for mid in ids}
    comp_acc = {
        (cand, ref): {cat: {
            "count": 0, "cand_units": 0.0, "ref_units": 0.0, "recovered": 0.0, "lost": 0.0,
            "cand_ties": 0, "ref_ties": 0, "disagree": 0, "cand_units_disagree": 0.0,
            "ref_units_disagree": 0.0, "strict_opposite": 0,
        } for cat in cats} for cand, ref in comparisons
    }
    fold_spearman: dict[tuple[str, str], list[float]] = {comp: [] for comp in comparisons}
    fold_scores: dict[str, list[dict[str, Any]]] = {mid: [] for mid in ids}
    pred_buffers: dict[str, list[np.ndarray]] = {mid: [] for mid in ids}
    for fd in fold_data:
        n_pair = len(fd.a_idx)
        units: dict[str, np.ndarray] = {}
        ties: dict[str, np.ndarray] = {}
        signs: dict[str, np.ndarray] = {}
        for mid in ids:
            arr = preds[fd.key][mid]
            pred_buffers[mid].append(arr.copy())
            diff = arr[fd.a_idx] - arr[fd.b_idx]
            u = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
            units[mid] = u
            ties[mid] = diff == 0.0
            signs[mid] = np.sign(diff)
        for cat in cats:
            mask = fd.masks.get(cat)
            if mask is None:
                continue
            count = int(np.sum(mask))
            if count == 0:
                continue
            endpoints = np.unique(np.concatenate([fd.a_idx[mask], fd.b_idx[mask]]))
            endpoint_ids = {fd.val_ids[int(i)] for i in endpoints}
            for mid in ids:
                acc = model_acc[mid][cat]
                acc["count"] += count
                acc["units"] += float(units[mid][mask].sum())
                acc["ties"] += int(ties[mid][mask].sum())
                acc["patients"].update(endpoint_ids)
            for comp in comparisons:
                cand, ref = comp
                cac = comp_acc[comp][cat]
                uc = units[cand][mask]
                ur = units[ref][mask]
                sc = signs[cand][mask]
                sr = signs[ref][mask]
                dis = sc != sr
                cac["count"] += count
                cac["cand_units"] += float(uc.sum())
                cac["ref_units"] += float(ur.sum())
                cac["recovered"] += float(np.maximum(uc - ur, 0.0).sum())
                cac["lost"] += float(np.maximum(ur - uc, 0.0).sum())
                cac["cand_ties"] += int(ties[cand][mask].sum())
                cac["ref_ties"] += int(ties[ref][mask].sum())
                cac["disagree"] += int(dis.sum())
                if dis.any():
                    cac["cand_units_disagree"] += float(uc[dis].sum())
                    cac["ref_units_disagree"] += float(ur[dis].sum())
                cac["strict_opposite"] += int(np.sum(((uc > 0.0) & (ur < 1.0)) | ((uc < 1.0) & (ur > 0.0))))
        for comp in comparisons:
            cand, ref = comp
            sp = _spearman_safe(preds[fd.key][cand], preds[fd.key][ref])
            if sp is not None:
                fold_spearman[comp].append(sp)
        # Per-model fold C structural score for sanity; primary CV scoring done elsewhere.
        for mid in ids:
            fold_scores[mid].append({"repeat_seed": int(fd.key[0]), "outer_fold": int(fd.key[1]), "comparable_pairs": int(n_pair)})
    model_diag: dict[str, Any] = {}
    for mid in ids:
        by_cat = {}
        for cat in cats:
            acc = model_acc[mid][cat]
            count = int(acc["count"])
            by_cat[cat] = {
                "eligible_pair_count_15fold_instances": count,
                "concordance_units": float(acc["units"]),
                "aggregate_15fold_pair_instance_weighted_concordance": float(acc["units"] / count) if count else None,
                "prediction_tied_pairs": int(acc["ties"]),
                "unique_contributing_development_patients_any_repeat": int(len(acc["patients"])),
                "overlapping_category": cat not in M20_PAIR_CATEGORIES[:15],
            }
        model_diag[mid] = {"model_id": mid, "categories": by_cat}
    comparison_diag: dict[str, Any] = {}
    all_pred_concat = {mid: np.concatenate(pred_buffers[mid]) for mid in ids}
    for comp in comparisons:
        cand, ref = comp
        key = f"{cand}__minus__{ref}"
        by_cat = {}
        total_all = int(model_acc[cand]["all"]["count"])
        for cat in cats:
            acc = comp_acc[comp][cat]
            n = int(acc["count"])
            cc = float(acc["cand_units"] / n) if n else None
            rc = float(acc["ref_units"] / n) if n else None
            net = float(acc["cand_units"] - acc["ref_units"])
            dis = int(acc["disagree"])
            by_cat[cat] = {
                "eligible_pair_count_15fold_instances": n,
                "candidate_concordance": cc,
                "reference_concordance": rc,
                "absolute_concordance_delta": (cc - rc) if cc is not None and rc is not None else None,
                "recovered_equivalent_pairs": float(acc["recovered"]),
                "lost_equivalent_pairs": float(acc["lost"]),
                "net_equivalent_pair_change": net,
                "contribution_to_aggregate_pair_weighted_improvement": float(net / total_all) if total_all else None,
                "candidate_prediction_tied_pairs": int(acc["cand_ties"]),
                "reference_prediction_tied_pairs": int(acc["ref_ties"]),
                "pair_ranking_disagreement_count": dis,
                "pair_ranking_disagreement_fraction": float(dis / n) if n else None,
                "candidate_concordance_on_disagreement_pairs": float(acc["cand_units_disagree"] / dis) if dis else None,
                "reference_concordance_on_disagreement_pairs": float(acc["ref_units_disagree"] / dis) if dis else None,
                "strict_opposite_order_disagreement_count": int(acc["strict_opposite"]),
                "global_pooled_oof_spearman": _spearman_safe(all_pred_concat[cand], all_pred_concat[ref]),
                "within_fold_spearman_mean": float(np.mean(fold_spearman[comp])) if fold_spearman[comp] else None,
                "within_fold_spearman_min": float(np.min(fold_spearman[comp])) if fold_spearman[comp] else None,
                "within_fold_spearman_max": float(np.max(fold_spearman[comp])) if fold_spearman[comp] else None,
            }
        comparison_diag[key] = by_cat
    # Disjoint partitions reconciliation for base M20 partitions only.
    reconciliation = {
        "total_pair_instances_15fold": total_pairs,
        "base_disjoint_partitions": {k: list(v) for k, v in M20_DISJOINT_PARTITIONS.items()},
        "per_model_base_partition_checks": {},
    }
    for mid in ids:
        checks = {}
        for pname, members in M20_DISJOINT_PARTITIONS.items():
            counts = [model_acc[mid][m]["count"] for m in members if m in model_acc[mid]]
            units = [model_acc[mid][m]["units"] for m in members if m in model_acc[mid]]
            total_count = int(model_acc[mid]["all"]["count"])
            all_units = float(model_acc[mid]["all"]["units"])
            checks[pname] = {
                "sum_pair_counts": int(sum(counts)),
                "all_pair_count": total_count,
                "pair_counts_reconstruct": int(sum(counts)) == total_count,
                "units_abs_diff": float(abs(sum(units) - all_units)),
                "concordance_reconstructs_within_1e-12": abs(sum(units) - all_units) <= 1e-12 * max(1.0, abs(all_units)),
            }
        reconciliation["per_model_base_partition_checks"][mid] = checks
    return {
        "model_diagnostics": model_diag,
        "comparison_diagnostics": comparison_diag,
        "disjoint_partition_reconciliation": reconciliation,
        "total_pair_instances_15fold": total_pairs,
    }


def evaluate_targeted_pair_results(
    context: Any,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    primary_predictions_by_fold: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
) -> dict[str, Any]:
    fold_data = [build_m21_fold_pair_data(context, key, checkpoints[key]) for key in sorted(context.fold_index)]
    evaluation = evaluate_pair_strata_m21(
        fold_data=fold_data,
        primary_predictions=primary_predictions_by_fold,
        model_ids=ALL_MODEL_IDS,
        comparisons=ALL_PRIMARY_COMPARISONS,
    )
    # Compact complementarity summary.
    complementarity: dict[str, Any] = {"comparisons_vs_primary_reference": {}, "mandatory_comparisons_overall": {}}
    for mid in ALL_MODEL_IDS:
        if mid == "C00_CTRL_ORIGINAL":
            ref = None
        elif mid in RANKER_ORDER:
            ref = "C00_CTRL_ORIGINAL"
        elif mid in TREE_CONTROL_IDS:
            ref = "TREE0_ORIGINAL" if mid == "TREE1_JOINT_APPEND" else "C00_CTRL_ORIGINAL"
        else:
            ref = "ENS_00" if mid != "ENS_00" else None
        if ref is not None:
            comp_key = f"{mid}__minus__{ref}"
            all_diag = evaluation["comparison_diagnostics"].get(comp_key, {}).get("all")
            complementarity["comparisons_vs_primary_reference"][mid] = {"reference_id": ref, **(all_diag or {})}
    for cand, ref in ALL_PRIMARY_COMPARISONS:
        comp_key = f"{cand}__minus__{ref}"
        complementarity["mandatory_comparisons_overall"][comp_key] = evaluation["comparison_diagnostics"][comp_key]["all"]
    evaluation["complementarity_summary"] = complementarity
    evaluation["definitions"] = {
        "category_note": "Base M20 comparable-pair categories plus M21 pattern strata. Overlapping categories must not be summed; only listed base disjoint partitions reconstruct total.",
        "pattern_equality": "Same/different pattern strata require both endpoints fully observed and compare unpooled raw opaque tuples; unrelated pooled OTHER levels are never treated as the same pattern.",
        "missing_gap_note": "For event/censor pairs observed gap is a lower bound on latent progression-time separation and is not a known progression-time difference.",
        "concordance_units": "pair concordance score in {0,0.5,1}; ties half credit",
        "recovered_equivalent_pairs": "sum max(candidate_score-reference_score,0)",
        "lost_equivalent_pairs": "sum max(reference_score-candidate_score,0)",
        "net_equivalent_pair_change": "recovered minus lost",
        "spearman": "pooled OOF concatenated folds and per-fold candidate-reference prediction Spearman; descriptive only",
    }
    return evaluation
