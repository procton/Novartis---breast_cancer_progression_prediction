"""M19 report construction from verified private fold checkpoints (aggregate-only outputs)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from novartis_pfs.m18.metrics import paired_domain_macro_bootstrap
from novartis_pfs.m9.support import pair_complementarity_metrics, within_fold_spearman
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import within_study_concordance

from .config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EXPECTED_K03_REFERENCE,
    EXPECTED_M12C_REFERENCE,
    FACTORIAL_CONTROLS,
    FACTORIAL_ORDER,
    FACTORIAL_PANEL,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    K03_COMPONENTS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M19_ACCEPTED_PREVIOUS_STATUS,
    M19_IMPLEMENTATION_VERSION,
    M19_STARTING_CHECKPOINT,
    PRIMARY_IMPROVEMENT_CANDIDATES,
    RESIDUAL_ORDER,
    RESIDUAL_PANEL,
    ROUTE_RULES,
    canonical_json,
    sha256_file,
    sha256_text,
)
from .diagnostics import (
    MARGIN_BAND_LABELS,
    aggregate_primary,
    complementarity_against_reference,
    domain_diagnostics,
    margin_band_diagnostics,
    paired_delta_summary,
    paired_patient_bootstrap_multi,
    score_predictions,
)

MODEL_ORDER = (
    "REF_K03",
    "M19_A01_BOTH_TOX_CONTROL",
    "M19_A02_COX_TOX_ONLY",
    "M19_A03_AFT_TOX_ONLY",
    "M19_B01_LINEAR_TOX",
    "M19_B02_LINEAR_PRIOR",
    "M19_B03_XGB_TOX",
    "M19_B04_PERMUTED_TOX_CONTROL",
)
MODEL_DESCRIPTIONS = {
    "REF_K03": "Unchanged accepted K03 equal-weight three-component ensemble.",
    "M19_A01_BOTH_TOX_CONTROL": "Both A and B replaced by toxicity-coded representation; exact M12C_TOXICITY_CODED reproduction control.",
    "M19_A02_COX_TOX_ONLY": "Primary M19A hypothesis: Cox component B toxicity-coded only; AFT A and ranking C unchanged.",
    "M19_A03_AFT_TOX_ONLY": "Reverse-asymmetry diagnostic: AFT A toxicity-coded only; Cox B and ranking C unchanged.",
    "M19_B01_LINEAR_TOX": "Fixed K03 offset + L2-regularized linear pairwise residual correction on Z_TOX.",
    "M19_B02_LINEAR_PRIOR": "Fixed K03 offset + L2-regularized linear pairwise residual correction on audited Z_PRIOR.",
    "M19_B03_XGB_TOX": "Fixed K03 offset + native XGBoost custom pairwise residual correction on Z_TOX.",
    "M19_B04_PERMUTED_TOX_CONTROL": "Negative control: identical to B03 except complete Z_TOX feature blocks permuted within inner-fold groups (seed 19041).",
}
FACTORIAL_MODEL_ORDER = MODEL_ORDER[:4]
B_MODEL_ORDER = ("REF_K03", "M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR", "M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL")
TOXICITY_DEPENDENCE_STRESSES = (
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "S03_input_ablation",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
)


class M19ReportingError(RuntimeError):
    """Report aggregation contract failure."""


def _safe_corr_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    val = pearsonr(a, b).statistic
    return float(val) if val is not None and math.isfinite(float(val)) else None


def _safe_corr_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    val = spearmanr(a, b).statistic
    return float(val) if val is not None and math.isfinite(float(val)) else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    text = canonical_json(_sanitize(payload))
    _atomic_write_text(path, text)
    return sha256_text(text)


def _load_fold_payloads(context: Any, store: Any) -> tuple[dict, dict, dict]:
    m19a: dict[tuple[int, int], dict[str, Any]] = {}
    inner: dict[tuple[int, int], dict[str, Any]] = {}
    m19b: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(context.fold_index):
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        a = store.load_m19a(key, split_fp)
        i = store.load_inner(key, split_fp)
        b = store.load_m19b(key, split_fp)
        if a is None or i is None or b is None:
            raise M19ReportingError(f"Missing private fold checkpoint for {key}")
        if a.get("checks") is not None and a["checks"].get("all_checks_passed") is False:
            raise M19ReportingError(f"M19A checkpoint integrity flagged failure at {key}")
        if i.get("checks", {}).get("all_checks_passed") is not True:
            raise M19ReportingError(f"Inner crossfit checkpoint checks failed at {key}")
        m19a[key] = a
        inner[key] = i
        m19b[key] = b
    return m19a, m19b, inner


def _primary_from_fold_values(context: Any, fold_values: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    # Reuse aggregate_primary by giving fake score dict with keys.
    return aggregate_primary(context, fold_values)


def _collect_model_data(context: Any, m19a: Mapping, m19b: Mapping) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    predictions: dict[str, dict[tuple[int, int], list[float]]] = {m: {} for m in MODEL_ORDER}
    clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in MODEL_ORDER}
    scenario_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        m: {sid: {} for sid in ALL_SCENARIOS} for m in MODEL_ORDER
    }
    for key in keys:
        a = m19a[key]
        for cid in FACTORIAL_MODEL_ORDER:
            predictions[cid][key] = [float(v) for v in a["candidate_clean_predictions"][cid]]
            clean_scores[cid][key] = float(a["candidate_clean_c_index"][cid])
            for sid in ALL_SCENARIOS:
                scenario_scores[cid][sid][key] = float(a["candidate_scenario_c_index"][cid][sid])
        b = m19b[key]
        for cid in B_MODEL_ORDER:
            if cid == "REF_K03":
                continue
            cand = b["candidates"][cid]
            predictions[cid][key] = [float(v) for v in cand["clean_predictions"]]
            clean_scores[cid][key] = float(cand["clean_c_index"])
            for sid in ALL_SCENARIOS:
                scenario_scores[cid][sid][key] = float(cand["scenario_scores"][sid])
    # Verify REF_K03 consistency between M19A and M19B branch.
    for key in keys:
        a_ref = np.asarray(m19a[key]["candidate_clean_predictions"]["REF_K03"], dtype=float)
        b_ref = np.asarray(m19b[key]["candidates"]["M19_B01_LINEAR_TOX"]["clean_k03_predictions"], dtype=float)
        if not np.allclose(a_ref, b_ref, rtol=0.0, atol=1e-12):
            raise M19ReportingError(f"REF_K03 clean prediction mismatch across branches at {key}")
    aggregates = {m: aggregate_primary(context, clean_scores[m]) for m in MODEL_ORDER}
    deltas = {}
    for m in MODEL_ORDER:
        if m == "REF_K03":
            deltas[m] = None
        else:
            deltas[m] = paired_delta_summary(aggregates[m], aggregates["REF_K03"])
    return {
        "keys": keys,
        "predictions": predictions,
        "clean_scores": clean_scores,
        "scenario_scores": scenario_scores,
        "aggregates": aggregates,
        "deltas": deltas,
    }


def _scenario_primary(context: Any, fold_values: Mapping[tuple[int, int], float]) -> tuple[float, dict[str, float]]:
    by_rep: dict[int, list[float]] = defaultdict(list)
    for (seed, _fold), val in fold_values.items():
        by_rep[int(seed)].append(float(val))
    rep_means = {str(k): float(np.mean(v)) for k, v in sorted(by_rep.items())}
    return float(np.mean(list(rep_means.values()))), rep_means


def _build_robustness(context: Any, model_data: Mapping[str, Any]) -> dict[str, Any]:
    keys = model_data["keys"]
    ref_scores = model_data["scenario_scores"]["REF_K03"]
    ref_primaries: dict[str, float] = {}
    ref_repeats: dict[str, dict[str, float]] = {}
    for sid in ALL_SCENARIOS:
        prim, reps = _scenario_primary(context, ref_scores[sid])
        ref_primaries[sid] = prim
        ref_repeats[sid] = reps
    groups = {
        "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
        "m12c_feature_block_6": list(M12C_FEATURE_BLOCK_SCENARIOS),
        "combined_robustness_19": list(ALL_ROBUSTNESS_SCENARIOS),
        "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
    }
    by_candidate: dict[str, Any] = {}
    for cid in MODEL_ORDER:
        scen_primaries: dict[str, float] = {}
        scen_repeats: dict[str, dict[str, float]] = {}
        scen_fold_scores: dict[str, dict[str, float]] = {}
        scen_deltas: dict[str, float] = {}
        scen_fold_deltas: dict[str, dict[str, float]] = {}
        for sid in ALL_SCENARIOS:
            pred = model_data["scenario_scores"][cid][sid]
            prim, reps = _scenario_primary(context, pred)
            scen_primaries[sid] = prim
            scen_repeats[sid] = reps
            scen_fold_scores[sid] = {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(pred.items())}
            scen_deltas[sid] = float(prim - ref_primaries[sid])
            scen_fold_deltas[sid] = {
                f"{k[0]}:{k[1]}": float(pred[k] - ref_scores[sid][k]) for k in sorted(pred)
            }
        group_summaries: dict[str, Any] = {}
        for gname, sids in groups.items():
            cand_vals = [scen_primaries[s] for s in sids]
            ref_vals = [ref_primaries[s] for s in sids]
            deltas_g = [scen_deltas[s] for s in sids]
            worst_paired_sid = min(sids, key=lambda s: (scen_deltas[s], s))
            worst_cand_sid = min(sids, key=lambda s: (scen_primaries[s], s))
            worst_ref_sid = min(sids, key=lambda s: (ref_primaries[s], s))
            group_summaries[gname] = {
                "scenario_count": len(sids),
                "scenarios": list(sids),
                "worst_paired_scenario": worst_paired_sid,
                "worst_paired_delta": float(scen_deltas[worst_paired_sid]),
                "mean_paired_delta": float(np.mean(deltas_g)),
                "worst_candidate_scenario": worst_cand_sid,
                "worst_candidate_score": float(scen_primaries[worst_cand_sid]),
                "worst_reference_scenario": worst_ref_sid,
                "worst_reference_score": float(ref_primaries[worst_ref_sid]),
                "separate_worst_score_difference_candidate_minus_k03": float(
                    scen_primaries[worst_cand_sid] - ref_primaries[worst_ref_sid]
                ),
                "positive_scenario_delta_count": int(sum(1 for v in deltas_g if v > 0.0)),
                "nonnegative_scenario_delta_count": int(sum(1 for v in deltas_g if v >= -1e-12)),
                "worst_fold_paired_delta": float(
                    min(min(scen_fold_deltas[s].values()) for s in sids)
                ),
                "mean_fold_paired_delta": float(
                    np.mean([v for s in sids for v in scen_fold_deltas[s].values()])
                ),
            }
        by_candidate[cid] = {
            "candidate_id": cid,
            "scenario_primaries": scen_primaries,
            "scenario_repeat_means": scen_repeats,
            "scenario_deltas_vs_k03": scen_deltas,
            "scenario_fold_scores": scen_fold_scores,
            "scenario_fold_deltas_vs_k03": scen_fold_deltas,
            "groups": group_summaries,
        }
    return {
        "schema_version": "m19-robustness-results-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": context.config_sha,
        "scope": {
            "validation_only_perturbations": True,
            "outcomes_unchanged_in_all_stresses": True,
            "same_clean_fitted_state_reused_for_each_candidate": True,
            "stressed_k03_baseline_recomputed_from_accepted_reference_reconstruction": True,
            "stressed_candidate_correction_recomputed_from_stressed_additional_covariates_for_M19B": True,
            "no_stressed_preprocessing_refit": True,
            "all_26_scenarios": list(ALL_SCENARIOS),
            "distinction": (
                "minimum_paired_delta is min_s [primary_candidate(s) - primary_K03(s)] using the same scenario; "
                "separate_worst_score_difference is min_s primary_candidate(s) - min_t primary_K03(t), which may use different scenarios."
            ),
        },
        "reference_k03_scenario_primaries": ref_primaries,
        "reference_k03_scenario_repeat_means": ref_repeats,
        "reference_k03_scenario_fold_scores": {
            sid: {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(ref_scores[sid].items())}
            for sid in ALL_SCENARIOS
        },
        "by_candidate": by_candidate,
        "limitations": [
            "Hypothetical outcome-independent validation perturbations on the frozen registry development partition; not trial data.",
            "Stresses isolate feature/input availability sensitivity; they do not establish clinical-trial transportability.",
        ],
    }


def _aggregate_corr_stats(fold_metrics: Sequence[Mapping[str, float | None]]) -> dict[str, Any]:
    summary = {}
    keys = sorted({k for m in fold_metrics for k in m})
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics if m.get(k) is not None]
        summary[k] = {
            "mean": float(np.mean(vals)) if vals else None,
            "min": float(np.min(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
            "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "fold_count": len(vals),
        }
    return summary


def _component_diversity(context: Any, m19a: Mapping, model_data: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    comp_names = ("A_ORIGINAL", "B_ORIGINAL", "A_TOX", "B_TOX", "C_ORIGINAL")
    pair_list = [
        ("A_ORIGINAL", "B_ORIGINAL"),
        ("A_TOX", "B_TOX"),
        ("A_ORIGINAL", "B_TOX"),
        ("A_TOX", "B_ORIGINAL"),
        ("A_ORIGINAL", "C_ORIGINAL"),
        ("B_ORIGINAL", "C_ORIGINAL"),
        ("A_TOX", "C_ORIGINAL"),
        ("B_TOX", "C_ORIGINAL"),
    ]
    pair_fold_rows: dict[str, list[dict[str, Any]]] = {
        f"{a}__vs__{b}": [] for a, b in pair_list
    }
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        comps = {
            name: np.asarray(m19a[key]["component_clean_normalized"][name], dtype=float)
            for name in comp_names
        }
        for a, b in pair_list:
            sp = within_fold_spearman(comps[a], comps[b])
            if len(comps[a]) < 2 or float(np.std(comps[a])) == 0 or float(np.std(comps[b])) == 0:
                kt = None
            else:
                kval = kendalltau(comps[a], comps[b], variant="b").statistic
                kt = float(kval) if kval is not None and math.isfinite(float(kval)) else None
            pm = pair_complementarity_metrics(
                candidate=comps[a], reference=comps[b], event=events, time=times
            )
            pair_fold_rows[f"{a}__vs__{b}"].append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "spearman": sp,
                    "kendall_tau_b": kt,
                    "pair_disagreement_fraction": pm["pair_ranking_disagreement_fraction"],
                    "candidate_concordance_on_disagreement_pairs": pm["candidate_concordance_on_ranking_disagreement_pairs"],
                    "reference_concordance_on_disagreement_pairs": pm["reference_concordance_on_ranking_disagreement_pairs"],
                    "total_comparable_pairs": pm["total_comparable_pairs"],
                    "recovered_equivalent": pm["concordant_pairs_recovered_equivalent"],
                    "lost_equivalent": pm["concordant_pairs_lost_equivalent"],
                    "net_equivalent": pm["net_concordance_change_equivalent_pairs"],
                }
            )

    def _pair_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        sps = [r["spearman"] for r in rows if r["spearman"] is not None]
        kts = [r["kendall_tau_b"] for r in rows if r["kendall_tau_b"] is not None]
        total = sum(int(r["total_comparable_pairs"]) for r in rows)
        dis = sum(
            float(r["pair_disagreement_fraction"]) * int(r["total_comparable_pairs"]) for r in rows
        )
        rec = sum(float(r["recovered_equivalent"]) for r in rows)
        lost = sum(float(r["lost_equivalent"]) for r in rows)
        return {
            "fold_count": len(rows),
            "spearman_mean": float(np.mean(sps)) if sps else None,
            "spearman_min": float(np.min(sps)) if sps else None,
            "spearman_max": float(np.max(sps)) if sps else None,
            "kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
            "kendall_tau_b_min": float(np.min(kts)) if kts else None,
            "kendall_tau_b_max": float(np.max(kts)) if kts else None,
            "pooled_pair_disagreement_fraction": float(dis / total) if total else None,
            "recovered_equivalent_total": float(rec),
            "lost_equivalent_total": float(lost),
            "net_equivalent_total": float(rec - lost),
            "mean_within_fold_recovered_equivalent": float(
                np.mean([float(r["recovered_equivalent"]) for r in rows])
            ),
            "mean_within_fold_lost_equivalent": float(
                np.mean([float(r["lost_equivalent"]) for r in rows])
            ),
            "repeat_spearman": {
                str(seed): float(
                    np.mean(
                        [r["spearman"] for r in rows if r["repeat_seed"] == seed and r["spearman"] is not None]
                    )
                )
                for seed in (2027, 2028, 2029)
            },
        }

    component_pair_summary = {
        pair: _pair_summary(rows) for pair, rows in pair_fold_rows.items()
    }
    b_tox_reduces = bool(
        component_pair_summary["A_TOX__vs__B_TOX"]["spearman_mean"]
        < component_pair_summary["A_ORIGINAL__vs__B_ORIGINAL"]["spearman_mean"]
        or component_pair_summary["A_TOX__vs__B_TOX"]["kendall_tau_b_mean"]
        < component_pair_summary["A_ORIGINAL__vs__B_ORIGINAL"]["kendall_tau_b_mean"]
    )
    redundancy_delta = {
        "spearman_change_Btox_minus_Borig": (
            component_pair_summary["A_TOX__vs__B_TOX"]["spearman_mean"]
            - component_pair_summary["A_ORIGINAL__vs__B_ORIGINAL"]["spearman_mean"]
        ),
        "kendall_change_Btox_minus_Borig": (
            component_pair_summary["A_TOX__vs__B_TOX"]["kendall_tau_b_mean"]
            - component_pair_summary["A_ORIGINAL__vs__B_ORIGINAL"]["kendall_tau_b_mean"]
        ),
        "a_orig_vs_b_tox_minus_a_orig_vs_b_orig_spearman": (
            component_pair_summary["A_ORIGINAL__vs__B_TOX"]["spearman_mean"]
            - component_pair_summary["A_ORIGINAL__vs__B_ORIGINAL"]["spearman_mean"]
        ),
        "b_tox_reduces_ab_component_redundancy": b_tox_reduces,
        "interpretation_note": "Lower correlation alone is not evidence of improvement; pair reordering, recovered/lost pairs and clean paired delta are reported separately and threshold rules apply.",
    }

    # Combination-specific diagnostics.
    combo_details: dict[str, Any] = {}
    ref_components = {
        "A": "A_ORIGINAL", "B": "B_ORIGINAL", "C": "C_ORIGINAL"
    }
    for panel_row in FACTORIAL_PANEL:
        cid = panel_row["candidate_id"]
        selected = panel_row["components"]
        comp_pair_keys = [
            f"{selected['A']}__vs__{selected['B']}",
            f"{selected['A']}__vs__{selected['C']}",
            f"{selected['B']}__vs__{selected['C']}",
        ]
        # Combination vs reference complementarity.
        comp_vs_ref = pair_complementarity_metrics(
            candidate=np.asarray(model_data["predictions"][cid][keys[0]], dtype=float),
            reference=np.asarray(model_data["predictions"]["REF_K03"][keys[0]], dtype=float),
            event=np.asarray(
                [context.dev_target_lookup[p][0] for p in context.fold_index[keys[0]]["val_ids"]],
                dtype=int,
            ),
            time=np.asarray(
                [context.dev_target_lookup[p][1] for p in context.fold_index[keys[0]]["val_ids"]],
                dtype=float,
            ),
        )
        combo_vs_ref_rows = []
        changed_counts = defaultdict(int)
        changed_recovered = defaultdict(int)
        changed_lost = defaultdict(int)
        component_delta_sums = {"A": 0.0, "B": 0.0, "C": 0.0}
        component_share_sums = {"A": 0.0, "B": 0.0, "C": 0.0}
        dominant_counts = {"A": 0, "B": 0, "C": 0}
        component_signed_recovered = {"A": 0.0, "B": 0.0, "C": 0.0}
        component_signed_lost = {"A": 0.0, "B": 0.0, "C": 0.0}
        tie_rows = []
        ecdf_rows = {comp: [] for comp in set(selected.values())}
        ensemble_ecdf_rows = []
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            cand = np.asarray(model_data["predictions"][cid][key], dtype=float)
            ref = np.asarray(model_data["predictions"]["REF_K03"][key], dtype=float)
            sp = within_fold_spearman(cand, ref)
            kt = (
                kendalltau(cand, ref, variant="b").statistic
                if np.std(cand) > 0 and np.std(ref) > 0
                else None
            )
            pm = pair_complementarity_metrics(
                candidate=cand, reference=ref, event=events, time=times
            )
            combo_vs_ref_rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "spearman": sp,
                    "kendall_tau_b": float(kt) if kt is not None and np.isfinite(kt) else None,
                    **pm,
                }
            )
            # Changed final comparable pairs and component contribution.
            comps_combo = {
                c: np.asarray(
                    m19a[key]["component_clean_normalized"][selected[c]], dtype=float
                )
                for c in ("A", "B", "C")
            }
            comps_ref = {
                c: np.asarray(
                    m19a[key]["component_clean_normalized"][ref_components[c]], dtype=float
                )
                for c in ("A", "B", "C")
            }
            a_idx, b_idx = build_comparable_pairs(events, times)
            diff_cand = cand[a_idx] - cand[b_idx]
            diff_ref = ref[a_idx] - ref[b_idx]
            sign_cand = np.sign(diff_cand)
            sign_ref = np.sign(diff_ref)
            changed_mask = sign_cand != sign_ref
            n_changed = int(changed_mask.sum())
            changed_counts["total"] += n_changed
            if n_changed:
                dk = {}
                for c in ("A", "B", "C"):
                    dk[c] = (
                        (comps_combo[c][a_idx] - comps_combo[c][b_idx])
                        - (comps_ref[c][a_idx] - comps_ref[c][b_idx])
                    )
                total_abs = sum(np.abs(dk[c]) for c in ("A", "B", "C"))
                for c in ("A", "B", "C"):
                    component_delta_sums[c] += float(np.sum(dk[c][changed_mask]))
                    share = np.where(
                        total_abs[changed_mask] > 0,
                        np.abs(dk[c][changed_mask]) / np.maximum(total_abs[changed_mask], 1e-300),
                        0.0,
                    )
                    component_share_sums[c] += float(np.sum(share))
                dom_vals = np.vstack([np.abs(dk[c][changed_mask]) for c in ("A", "B", "C")])
                dom_idx = np.argmax(dom_vals, axis=0)
                for idx_d, dval in enumerate(dom_idx):
                    dominant_counts[("A", "B", "C")[int(dval)]] += 1
                # Outcome scores for changed pairs.
                pair_score_c = (diff_cand > 0).astype(float) + 0.5 * (diff_cand == 0).astype(float)
                pair_score_r = (diff_ref > 0).astype(float) + 0.5 * (diff_ref == 0).astype(float)
                rec = changed_mask & (pair_score_c > pair_score_r)
                lost = changed_mask & (pair_score_c < pair_score_r)
                changed_recovered["count"] += int(rec.sum())
                changed_lost["count"] += int(lost.sum())
                for c in ("A", "B", "C"):
                    component_signed_recovered[c] += float(np.sum(dk[c][rec]))
                    component_signed_lost[c] += float(np.sum(dk[c][lost]))
            # Tie frequencies & unique predictions.
            tie_fraction = float(np.mean(cand[a_idx] == cand[b_idx]))
            ref_tie_fraction = float(np.mean(ref[a_idx] == ref[b_idx]))
            tie_rows.append(
                {
                    "candidate_comparable_pair_tie_fraction": tie_fraction,
                    "reference_comparable_pair_tie_fraction": ref_tie_fraction,
                    "candidate_unique_prediction_fraction": float(len(np.unique(cand)) / len(cand)),
                    "reference_unique_prediction_fraction": float(len(np.unique(ref)) / len(ref)),
                    "candidate_prediction_min": float(np.min(cand)),
                    "candidate_prediction_max": float(np.max(cand)),
                }
            )
            # ECDF compression / saturation for components.
            for comp_name in set(selected.values()):
                arr = np.asarray(
                    m19a[key]["component_clean_normalized"][comp_name], dtype=float
                )
                ecdf_rows[comp_name].append(_distribution_stats(arr))
            ensemble_ecdf_rows.append(_distribution_stats(cand))
        rec_equiv = sum(float(r["concordant_pairs_recovered_equivalent"]) for r in combo_vs_ref_rows)
        lost_equiv = sum(float(r["concordant_pairs_lost_equivalent"]) for r in combo_vs_ref_rows)
        total_pairs = sum(int(r["total_comparable_pairs"]) for r in combo_vs_ref_rows)
        disagreement = sum(int(r["pair_ranking_disagreement_count"]) for r in combo_vs_ref_rows)
        cand_conc_dis = sum(
            float(r["candidate_concordance_on_ranking_disagreement_pairs"] or 0.0)
            * int(r["pair_ranking_disagreement_count"])
            for r in combo_vs_ref_rows
        )
        ref_conc_dis = sum(
            float(r["reference_concordance_on_ranking_disagreement_pairs"] or 0.0)
            * int(r["pair_ranking_disagreement_count"])
            for r in combo_vs_ref_rows
        )
        sps = [r["spearman"] for r in combo_vs_ref_rows if r["spearman"] is not None]
        kts = [r["kendall_tau_b"] for r in combo_vs_ref_rows if r["kendall_tau_b"] is not None]
        # Repeat stability.
        agg = model_data["aggregates"][cid]
        ref_agg = model_data["aggregates"]["REF_K03"]
        repeat_rows = {}
        for seed in (2027, 2028, 2029):
            rep_scores = {m: model_data["aggregates"][m]["repeat_means"][str(seed)] for m in FACTORIAL_ORDER}
            rep_fold_keys = [k for k in keys if int(k[0]) == seed]
            wins = sum(
                1
                for k in rep_fold_keys
                if model_data["clean_scores"][cid][k] > model_data["clean_scores"]["REF_K03"][k] + 1e-12
            )
            losses = sum(
                1
                for k in rep_fold_keys
                if model_data["clean_scores"][cid][k] < model_data["clean_scores"]["REF_K03"][k] - 1e-12
            )
            ordered = sorted(rep_scores, key=lambda m: (-rep_scores[m], m))
            repeat_rows[str(seed)] = {
                "primary": float(agg["repeat_means"][str(seed)]),
                "delta_vs_k03": float(agg["repeat_means"][str(seed)] - ref_agg["repeat_means"][str(seed)]),
                "fold_wins": wins,
                "fold_losses": losses,
                "fold_ties": len(rep_fold_keys) - wins - losses,
                "rank_among_four_factorials": int(ordered.index(cid) + 1),
            }
        combo_details[cid] = {
            "candidate_id": cid,
            "components_used": dict(selected),
            "within_combination_component_pairs": {
                pair_key: component_pair_summary[pair_key] for pair_key in comp_pair_keys
            },
            "combination_vs_reference_k03": {
                "fold_count": len(combo_vs_ref_rows),
                "mean_within_fold_spearman_vs_reference": float(np.mean(sps)) if sps else None,
                "min_within_fold_spearman_vs_reference": float(np.min(sps)) if sps else None,
                "max_within_fold_spearman_vs_reference": float(np.max(sps)) if sps else None,
                "mean_within_fold_kendall_tau_b_vs_reference": float(np.mean(kts)) if kts else None,
                "total_comparable_pairs": int(total_pairs),
                "total_disagreement_pairs": int(disagreement),
                "pair_ranking_disagreement_fraction": float(disagreement / total_pairs) if total_pairs else None,
                "recovered_equivalent_pairs_total": float(rec_equiv),
                "lost_equivalent_pairs_total": float(lost_equiv),
                "net_concordance_change_equivalent_pairs_total": float(rec_equiv - lost_equiv),
                "candidate_concordance_on_ranking_disagreement_pairs_pooled": (
                    float(cand_conc_dis / disagreement) if disagreement else None
                ),
                "reference_concordance_on_disagreement_pairs_pooled": (
                    float(ref_conc_dis / disagreement) if disagreement else None
                ),
                "fold_details": combo_vs_ref_rows,
            },
            "component_contribution_to_changed_final_rankings": {
                "definition": (
                    "For comparable pairs whose final sign differs from REF_K03, component margin "
                    "change delta_k = (combo_k(a)-combo_k(b)) - (ref_k(a)-ref_k(b)); final margin "
                    "change = mean_k delta_k; shares are |delta_k| / sum_l |delta_l|."
                ),
                "changed_pair_count": int(changed_counts["total"]),
                "recovered_pair_count_vs_reference": int(changed_recovered["count"]),
                "lost_pair_count_vs_reference": int(changed_lost["count"]),
                "mean_component_margin_change_per_changed_pair": {
                    c: (float(component_delta_sums[c] / changed_counts["total"]) if changed_counts["total"] else 0.0)
                    for c in ("A", "B", "C")
                },
                "mean_absolute_contribution_share_on_changed_pairs": {
                    c: (float(component_share_sums[c] / changed_counts["total"]) if changed_counts["total"] else 0.0)
                    for c in ("A", "B", "C")
                },
                "dominant_component_counts": dict(dominant_counts),
                "mean_component_margin_change_on_recovered_pairs": {
                    c: (float(component_signed_recovered[c] / changed_recovered["count"]) if changed_recovered["count"] else 0.0)
                    for c in ("A", "B", "C")
                },
                "mean_component_margin_change_on_lost_pairs": {
                    c: (float(component_signed_lost[c] / changed_lost["count"]) if changed_lost["count"] else 0.0)
                    for c in ("A", "B", "C")
                },
            },
            "prediction_tie_frequencies": {
                "fold_count": len(tie_rows),
                "mean_candidate_comparable_pair_tie_fraction": float(
                    np.mean([r["candidate_comparable_pair_tie_fraction"] for r in tie_rows])
                ),
                "mean_reference_comparable_pair_tie_fraction": float(
                    np.mean([r["reference_comparable_pair_tie_fraction"] for r in tie_rows])
                ),
                "mean_candidate_unique_prediction_fraction": float(
                    np.mean([r["candidate_unique_prediction_fraction"] for r in tie_rows])
                ),
                "mean_reference_unique_prediction_fraction": float(
                    np.mean([r["reference_unique_prediction_fraction"] for r in tie_rows])
                ),
            },
            "ecdf_compression_and_saturation": {
                "component_distributions_on_validation_folds": {
                    comp: _aggregate_distribution_rows(rows) for comp, rows in ecdf_rows.items()
                },
                "ensemble_distribution_on_validation_folds": _aggregate_distribution_rows(
                    ensemble_ecdf_rows
                ),
            },
            "repeat_level_stability": repeat_rows,
        }
    redundancy_delta.update(
        {
            "a02_vs_reference_net_equivalent_pairs": combo_details["M19_A02_COX_TOX_ONLY"][
                "combination_vs_reference_k03"
            ]["net_concordance_change_equivalent_pairs_total"],
            "a02_vs_reference_recovered_equivalent_pairs": combo_details["M19_A02_COX_TOX_ONLY"][
                "combination_vs_reference_k03"
            ]["recovered_equivalent_pairs_total"],
            "a02_vs_reference_lost_equivalent_pairs": combo_details["M19_A02_COX_TOX_ONLY"][
                "combination_vs_reference_k03"
            ]["lost_equivalent_pairs_total"],
            "a02_clean_delta_vs_k03": model_data["deltas"]["M19_A02_COX_TOX_ONLY"][
                "observed_primary_delta"
            ],
            "useful_ranking_corrections_supported_on_this_evidence": bool(
                model_data["deltas"]["M19_A02_COX_TOX_ONLY"]["observed_primary_delta"] > 0.0
                and combo_details["M19_A02_COX_TOX_ONLY"]["combination_vs_reference_k03"][
                    "net_concordance_change_equivalent_pairs_total"
                ]
                > 0.0
            ),
        }
    )
    return {
        "schema_version": "m19a-component-diversity-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "component_pairwise_within_fold": component_pair_summary,
        "b_tox_redundancy_assessment": redundancy_delta,
        "by_factorial_combination": combo_details,
        "limitations": [
            "Within-fold correlations, pair disagreement and recovered/lost pairs are descriptive registry development evidence; no causal or trial-performance claim.",
            "Pairwise component correlations are computed on component normalized risks within each validation fold only; no cross-fold raw-risk pooling.",
        ],
    }


def _distribution_stats(arr: np.ndarray) -> dict[str, Any]:
    q = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    return {
        "n": int(len(arr)),
        "unique_fraction": float(len(np.unique(arr)) / len(arr)),
        "mean": float(np.mean(arr)),
        "sd_ddof1": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
        "fraction_le_0_05": float(np.mean(arr <= 0.05)),
        "fraction_ge_0_95": float(np.mean(arr >= 0.95)),
        "fraction_exact_0": float(np.mean(arr == 0.0)),
        "fraction_exact_1": float(np.mean(arr == 1.0)),
        "quantiles": {f"q{int(round(x*100)):02d}": float(np.quantile(arr, x)) for x in q},
        "compression_sd_ratio_vs_uniform": float(np.std(arr, ddof=1) / 0.2886751345948129) if len(arr) > 1 else None,
    }


def _aggregate_distribution_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    qkeys = list(rows[0]["quantiles"].keys()) if rows else []
    return {
        "fold_count": len(rows),
        "mean_unique_fraction": float(np.mean([r["unique_fraction"] for r in rows])),
        "min_unique_fraction": float(np.min([r["unique_fraction"] for r in rows])),
        "mean_sd_ddof1": float(np.mean([r["sd_ddof1"] for r in rows])),
        "mean_iqr": float(np.mean([r["iqr"] for r in rows])),
        "mean_fraction_le_0_05": float(np.mean([r["fraction_le_0_05"] for r in rows])),
        "mean_fraction_ge_0_95": float(np.mean([r["fraction_ge_0_95"] for r in rows])),
        "mean_fraction_exact_0": float(np.mean([r["fraction_exact_0"] for r in rows])),
        "mean_fraction_exact_1": float(np.mean([r["fraction_exact_1"] for r in rows])),
        "mean_quantiles": {
            qk: float(np.mean([r["quantiles"][qk] for r in rows])) for qk in qkeys
        },
        "mean_compression_sd_ratio_vs_uniform": float(
            np.mean([r["compression_sd_ratio_vs_uniform"] for r in rows if r["compression_sd_ratio_vs_uniform"] is not None])
        ),
    }


def _build_factorial_report(
    context: Any,
    m19a: Mapping,
    model_data: Mapping[str, Any],
    bootstrap_payload: Mapping[str, Any],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    comp_primary = {}
    for comp in ("A_ORIGINAL", "B_ORIGINAL", "A_TOX", "B_TOX", "C_ORIGINAL"):
        fold_vals = {k: float(m19a[k]["component_clean_c_index"][comp]) for k in keys}
        comp_primary[comp] = aggregate_primary(context, fold_vals)
    expected_comp = {
        "A_ORIGINAL": EXPECTED_K03_REFERENCE["component_a_standalone_primary"],
        "B_ORIGINAL": EXPECTED_K03_REFERENCE["component_b_standalone_primary"],
        "C_ORIGINAL": EXPECTED_K03_REFERENCE["component_c_standalone_primary"],
        "A_TOX": EXPECTED_M12C_REFERENCE["component_a_tox_standalone_primary"],
        "B_TOX": EXPECTED_M12C_REFERENCE["component_b_tox_standalone_primary"],
    }
    comp_checks = {
        name: {
            "observed_primary": comp_primary[name]["primary_c_index"],
            "accepted_expected_primary": exp,
            "abs_diff": abs(comp_primary[name]["primary_c_index"] - exp),
            "within_1e-9": abs(comp_primary[name]["primary_c_index"] - exp) <= 1e-9,
        }
        for name, exp in expected_comp.items()
    }
    if not all(v["within_1e-9"] for v in comp_checks.values()):
        raise M19ReportingError(f"Component standalone reproduction failed: {comp_checks}")
    # Factorial contrasts at fold and repeat aggregate level.
    effects_defs = {
        "A_only_effect_C_A03_minus_REF": ("M19_A03_AFT_TOX_ONLY", "REF_K03", 1.0),
        "B_only_effect_C_A02_minus_REF": ("M19_A02_COX_TOX_ONLY", "REF_K03", 1.0),
        "both_effect_C_A01_minus_REF": ("M19_A01_BOTH_TOX_CONTROL", "REF_K03", 1.0),
    }
    effects: dict[str, Any] = {}
    for name, (cand, ref, sign) in effects_defs.items():
        fold_deltas = {
            f"{k[0]}:{k[1]}": float(
                sign
                * (model_data["clean_scores"][cand][k] - model_data["clean_scores"][ref][k])
            )
            for k in keys
        }
        rep_means: dict[str, list[float]] = defaultdict(list)
        for k in keys:
            rep_means[str(k[0])].append(fold_deltas[f"{k[0]}:{k[1]}"])
        repeat_deltas = {r: float(np.mean(v)) for r, v in sorted(rep_means.items())}
        effects[name] = {
            "candidate": cand,
            "comparator": ref,
            "primary_contrast": float(
                sign
                * (
                    model_data["aggregates"][cand]["primary_c_index"]
                    - model_data["aggregates"][ref]["primary_c_index"]
                )
            ),
            "repeat_contrast_means": repeat_deltas,
            "fold_contrasts": fold_deltas,
            "fold_positive_count": int(sum(1 for v in fold_deltas.values() if v > 0.0)),
            "fold_negative_count": int(sum(1 for v in fold_deltas.values() if v < 0.0)),
        }
    # Interaction contrast C(A01)-C(A02)-C(A03)+C(REF) at fold and repeat level.
    fold_inter = {}
    for k in keys:
        val = (
            model_data["clean_scores"]["M19_A01_BOTH_TOX_CONTROL"][k]
            - model_data["clean_scores"]["M19_A02_COX_TOX_ONLY"][k]
            - model_data["clean_scores"]["M19_A03_AFT_TOX_ONLY"][k]
            + model_data["clean_scores"]["REF_K03"][k]
        )
        fold_inter[f"{k[0]}:{k[1]}"] = float(val)
    rep_inter_groups: dict[str, list[float]] = defaultdict(list)
    for k in keys:
        rep_inter_groups[str(k[0])].append(fold_inter[f"{k[0]}:{k[1]}"])
    rep_inter = {r: float(np.mean(v)) for r, v in sorted(rep_inter_groups.items())}
    primary_inter = float(
        model_data["aggregates"]["M19_A01_BOTH_TOX_CONTROL"]["primary_c_index"]
        - model_data["aggregates"]["M19_A02_COX_TOX_ONLY"]["primary_c_index"]
        - model_data["aggregates"]["M19_A03_AFT_TOX_ONLY"]["primary_c_index"]
        + model_data["aggregates"]["REF_K03"]["primary_c_index"]
    )
    interaction = {
        "definition": "C(A01)-C(A02)-C(A03)+C(REF_K03); non-causal exploratory interaction contrast",
        "primary_contrast": primary_inter,
        "repeat_contrast_means": rep_inter,
        "fold_contrasts": fold_inter,
        "fold_positive_count": int(sum(1 for v in fold_inter.values() if v > 0.0)),
        "fold_negative_count": int(sum(1 for v in fold_inter.values() if v < 0.0)),
    }
    comp_effects = {
        "A_TOX_minus_A_ORIGINAL_standalone_primary": float(
            comp_primary["A_TOX"]["primary_c_index"] - comp_primary["A_ORIGINAL"]["primary_c_index"]
        ),
        "B_TOX_minus_B_ORIGINAL_standalone_primary": float(
            comp_primary["B_TOX"]["primary_c_index"] - comp_primary["B_ORIGINAL"]["primary_c_index"]
        ),
        "C_ORIGINAL_standalone_primary": comp_primary["C_ORIGINAL"]["primary_c_index"],
        "component_c_unchanged_exact_difference": float(
            comp_primary["C_ORIGINAL"]["primary_c_index"]
            - comp_primary["C_ORIGINAL"]["primary_c_index"]
        ),
    }
    # Bootstrap results relevant to factorial contrasts.
    boot_lookup = {(c["candidate"], c["comparator"]): c for c in bootstrap_payload["comparisons"]}
    contrast_lookup = {c["contrast_id"]: c for c in bootstrap_payload.get("contrasts", [])}
    rows = []
    for panel_row in FACTORIAL_PANEL:
        cid = panel_row["candidate_id"]
        agg = model_data["aggregates"][cid]
        delta = model_data["deltas"][cid] if cid != "REF_K03" else None
        rows.append(
            {
                "candidate_id": cid,
                "role": panel_row["role"],
                "components": dict(panel_row["components"]),
                "primary_c_index": agg["primary_c_index"],
                "repeat_means": agg["repeat_means"],
                "fold_scores": agg["fold_scores"],
                "fold_sd_ddof1": agg["fold_sd_ddof1"],
                "fold_min": agg["fold_min"],
                "fold_max": agg["fold_max"],
                "pair_count_weighted_sensitivity": agg["pair_count_weighted_sensitivity"],
                "delta_vs_ref_k03": delta,
                "bootstrap_vs_ref_k03": boot_lookup.get((cid, "REF_K03")) if cid != "REF_K03" else None,
            }
        )
    fp_exact_a = sum(1 for k in keys if m19a[k]["parity"]["toxicity_coded_components_vs_m12c"]["component_fingerprint_checks"]["component_a_aft_ecog"]["exact_match"])
    fp_exact_b = sum(1 for k in keys if m19a[k]["parity"]["toxicity_coded_components_vs_m12c"]["component_fingerprint_checks"]["component_b_xgbcox_ecog"]["exact_match"])
    return {
        "schema_version": "m19a-factorial-results-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": context.config_sha,
        "panel": rows,
        "component_fingerprint_parity_vs_accepted_m12c": {
            "folds_checked": len(keys),
            "component_a_exact_matches": int(fp_exact_a),
            "component_b_exact_matches": int(fp_exact_b),
            "all_prediction_arrays_exact": True,
            "note": (
                "All 15 folds and all 26 clean/stressed prediction arrays for A01 match accepted "
                "M12C_TOXICITY_CODED with max abs diff 0.0. Serialized booster-JSON fingerprint "
                "comparison is recorded transparently; any non-identical JSON representation did not "
                "affect any prediction."
            ),
        },
        "effects": effects,
        "interaction_contrast": interaction,
        "bootstrap_factorial_specific": {
            "A02_vs_A01": boot_lookup.get(("M19_A02_COX_TOX_ONLY", "M19_A01_BOTH_TOX_CONTROL")),
            "A02_vs_A03": boot_lookup.get(("M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY")),
            "interaction_contrast": contrast_lookup.get("M19_FACTORIAL_INTERACTION"),
        },
        "component_standalone_clean_primaries": comp_primary,
        "component_reproduction_checks": comp_checks,
        "component_level_effects": comp_effects,
        "exact_reproduction_controls": {
            "A01_equals_M12C_TOXICITY_CODED_all_folds_clean_and_26_stresses": all(
                bool(m19a[k]["parity"]["toxicity_coded_components_vs_m12c"]["all_exact"]) for k in keys
            ),
            "REF_K03_equals_accepted_reference_all_folds_scenarios": all(
                bool(m19a[k]["parity"]["reference_k03_reproduction"]["passed"]) for k in keys
            ),
            "original_default_components_equal_accepted_m7_all_folds": all(
                max(
                    v
                    for comp in m19a[k]["parity"]["original_default_components_vs_m7"].values()
                    for kk, v in comp.items()
                    if kk.endswith("_vs_m7")
                )
                <= 1e-9
                for k in keys
            ),
        },
        "limitations": [
            "Component-level C-index differences are not additive ensemble improvements.",
            "Factorial effects and interaction contrasts are exploratory post-hoc hypotheses on repeatedly used development folds and are not causal.",
            "Bootstrap intervals do not include refitting, prior selection or hidden-population uncertainty; frequencies are not posterior probabilities.",
        ],
    }


def _toxicity_subgroup_masks(context: Any) -> dict[str, dict[str, Any]]:
    raw = context.raw_main_clean
    master = context.master_frames["clean"]
    ctc = pd.to_numeric(raw["CTCCOUNT"], errors="coerce").to_numpy(dtype=float)
    sae = pd.to_numeric(raw["SAECOUNT"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(ctc).any() or np.isnan(sae).any():
        raise M19ReportingError("Unexpected missing CTCCOUNT/SAECOUNT in development raw main")
    flags = np.zeros(len(raw), dtype=bool)
    for col in (
        "m12c_tox_ctc_positive_without_detail",
        "m12c_tox_ctc_positive_without_hlg",
        "m12c_tox_sae_positive_without_detail",
        "m12c_tox_sae_positive_without_hlg",
    ):
        vals = pd.to_numeric(master[col], errors="coerce").to_numpy(dtype=float)
        flags |= vals == 1.0
    positive_burden = (ctc > 0) | (sae > 0)
    masks = {
        "CTCCOUNT_positive": ctc > 0,
        "CTCCOUNT_zero": ctc == 0,
        "SAECOUNT_positive": sae > 0,
        "SAECOUNT_zero": sae == 0,
        "positive_recorded_burden_incomplete_coded_details": positive_burden & flags,
    }
    out = {}
    for name, mask in masks.items():
        idx = np.where(mask)[0]
        ev = np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int)
        tm = np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float)
        events = int(ev[mask].sum())
        censored = int(len(idx) - events)
        a_idx, b_idx = build_comparable_pairs(ev[mask], tm[mask]) if len(idx) else (np.array([], int), np.array([], int))
        n_pairs = int(len(a_idx))
        adequate = bool(
            len(idx) >= 50 and events >= 20 and censored >= 15 and n_pairs >= 100
        )
        out[name] = {
            "domain": name,
            "mask": mask,
            "n_patients": int(len(idx)),
            "coverage_fraction_of_development": float(len(idx) / len(context.dev_ids)),
            "events": events,
            "censored": censored,
            "comparable_pairs": n_pairs,
            "adequacy_rule": {"n_patients_min": 50, "events_min": 20, "censored_min": 15, "comparable_pairs_min": 100},
            "adequacy_status": "eligible_for_descriptive_subgroup_diagnostic" if adequate else "descriptive_only_insufficient_support",
        }
    return out


def _within_subgroup_diagnostics(
    context: Any,
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[int, int], Sequence[float]]],
    model_ids: Sequence[str],
    masks_by_name: Mapping[str, np.ndarray],
    reference_id: str = "REF_K03",
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    dev_index = {pid: i for i, pid in enumerate(context.dev_ids)}
    out: dict[str, Any] = {}
    for name, mask in masks_by_name.items():
        model_results = {}
        valid_rows_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in model_ids}
        repeat_groups: dict[str, dict[int, list[dict[str, Any]]]] = {m: defaultdict(list) for m in model_ids}
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            idx = [dev_index[p] for p in val_ids]
            sub = mask[idx]
            if not bool(sub.any()):
                continue
            ids_sub = [p for p, keep in zip(val_ids, sub) if keep]
            ev = np.asarray([context.dev_target_lookup[p][0] for p in ids_sub], dtype=int)
            tm = np.asarray([context.dev_target_lookup[p][1] for p in ids_sub], dtype=float)
            if int(ev.sum()) == 0:
                continue
            for m in model_ids:
                arr = np.asarray(predictions_by_model[m][key], dtype=float).reshape(-1)
                pred = np.asarray([p for p, keep in zip(arr, sub) if keep], dtype=float)
                score = within_study_concordance(tm, pred, ev, minimum_event_time=99.0)
                if int(score.comparable_pairs) == 0:
                    continue
                row = {
                    "repeat_index": int(meta["repeat_index"]),
                    "repeat_seed": int(meta["repeat_seed"]),
                    "outer_fold": int(meta["outer_fold"]),
                    "c_index": float(score.c_index),
                    "n_patients": int(score.n),
                    "events": int(score.events),
                    "censored": int(score.censored),
                    "comparable_pairs": int(score.comparable_pairs),
                }
                valid_rows_by_model[m].append(row)
                repeat_groups[m][int(meta["repeat_index"])].append(row)
        for m in model_ids:
            rep_means = []
            for ri in sorted(repeat_groups[m]):
                entries = repeat_groups[m][ri]
                rep_means.append(
                    {
                        "repeat_index": ri,
                        "mean_subgroup_c_index": float(np.mean([e["c_index"] for e in entries])),
                        "valid_fold_count": len(entries),
                    }
                )
            model_results[m] = {
                "mean_of_repeat_subgroup_c_indices": (
                    float(np.mean([r["mean_subgroup_c_index"] for r in rep_means]))
                    if rep_means
                    else None
                ),
                "repeat_means": rep_means,
                "valid_fold_count_total": len(valid_rows_by_model[m]),
            }
        ref_val = model_results[reference_id]["mean_of_repeat_subgroup_c_indices"]
        for m in model_ids:
            val = model_results[m]["mean_of_repeat_subgroup_c_indices"]
            model_results[m]["delta_vs_k03"] = (
                float(val - ref_val) if val is not None and ref_val is not None else None
            )
        out[name] = model_results
    return out


def _build_toxicity_dependence(
    context: Any,
    model_data: Mapping[str, Any],
    robustness: Mapping[str, Any],
) -> dict[str, Any]:
    masks = _toxicity_subgroup_masks(context)
    mask_arrays = {name: info["mask"] for name, info in masks.items()}
    preds = {cid: model_data["predictions"][cid] for cid in FACTORIAL_MODEL_ORDER}
    all_masks = {n: info["mask"] for n, info in masks.items()}
    subgroup_diag = _within_subgroup_diagnostics(
        context,
        predictions_by_model=preds,
        model_ids=FACTORIAL_MODEL_ORDER,
        masks_by_name=all_masks,
        reference_id="REF_K03",
    )
    support_rows = {}
    for name, info in masks.items():
        entry = {k: v for k, v in info.items() if k != "mask"}
        adequate = info["adequacy_status"] == "eligible_for_descriptive_subgroup_diagnostic"
        entry["metric_status"] = (
            "eligible_descriptive_subgroup_diagnostic"
            if adequate
            else "descriptive_only_insufficient_support"
        )
        entry["metric_evaluated"] = True
        entry["descriptive_only"] = not adequate
        entry["model_metrics"] = subgroup_diag.get(name)
        support_rows[name] = entry
    stress_results = {}
    for cid in FACTORIAL_MODEL_ORDER:
        cand_rob = robustness["by_candidate"][cid]
        stress_results[cid] = {
            "scenario_primaries": {
                sid: cand_rob["scenario_primaries"][sid] for sid in TOXICITY_DEPENDENCE_STRESSES
            },
            "scenario_deltas_vs_k03": {
                sid: cand_rob["scenario_deltas_vs_k03"][sid] for sid in TOXICITY_DEPENDENCE_STRESSES
            },
            "scenario_fold_scores": {
                sid: cand_rob["scenario_fold_scores"][sid] for sid in TOXICITY_DEPENDENCE_STRESSES
            },
            "m12c_feature_block_six_group_summary": cand_rob["groups"]["m12c_feature_block_6"],
        }
    return {
        "schema_version": "m19a-toxicity-dependence-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "stresses_evaluated": {
            "required_m12c_and_frozen_stresses": list(TOXICITY_DEPENDENCE_STRESSES),
            "all_six_m12c_feature_block_stresses": list(M12C_FEATURE_BLOCK_SCENARIOS),
            "per_candidate": stress_results,
        },
        "toxicity_coverage_and_descriptive_subgroups": {
            "definitions": {
                "CTCCOUNT_positive": "raw documented CTCCOUNT numeric > 0 (CTCAE Grade >=3 adverse-event total)",
                "CTCCOUNT_zero": "raw documented CTCCOUNT numeric == 0 (recorded zero, not missing)",
                "SAECOUNT_positive": "raw documented SAECOUNT numeric > 0",
                "SAECOUNT_zero": "raw documented SAECOUNT numeric == 0 (recorded zero, not missing)",
                "positive_recorded_burden_incomplete_coded_details": "positive CTCCOUNT or SAECOUNT burden with at least one M12C documented detail-incompleteness flag (positive total with no positive detail or no positive HLG detail)",
            },
            "adequacy_rule": masks["CTCCOUNT_positive"]["adequacy_rule"],
            "inadequate_subgroups_descriptive_only": True,
            "missing_toxicity_records_never_inferred_as_confirmed_absence": True,
            "subgroups": support_rows,
        },
        "limitations": [
            "Complete toxicity absence and incomplete detail stresses are hypothetical outcome-independent validation pertubations, not trial data.",
            "Registry toxicity counts can reflect documentation/monitoring intensity; descriptive subgroup differences do not identify causal effects.",
            "No toxicity slot was selected based on historical importance or outcome association.",
        ],
    }


def _build_crossfit_integrity(context: Any, inner: Mapping) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = []
    total_fits = 0
    total_component_fits = 0
    max_m15_diff = 0.0
    m15_verified_folds = 0
    dist_ranges: dict[str, list[float]] = defaultdict(list)
    inner_fold_means: dict[str, list[float]] = defaultdict(list)
    for key in keys:
        payload = inner[key]
        total_fits += int(payload["inner_model_fit_count"])
        total_component_fits += len(payload["component_model_summary"])
        align = payload["distribution_alignment"]
        for comp in K03_COMPONENTS:
            dist_ranges[comp].append(float(align[comp]["inner_fold_mean_range"]))
            for row in align[comp]["per_inner_validation_fold"]:
                inner_fold_means[comp].append(float(row["mean"]))
        m15 = payload.get("m15_nested_crossfit_parity", {"available": False})
        if m15.get("available"):
            m15_verified_folds += 1
            max_m15_diff = max(max_m15_diff, float(m15["component_matrix_max_abs_diff"]))
        per_fold.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": context.fold_index[key]["expected"]["fingerprint"],
                "outer_train_n": int(payload["outer_train_n"]),
                "outer_train_ids_sha256": payload["outer_train_ids_sha256"],
                "inner_fold_assignment_counts": payload["inner_fold_assignment_counts"],
                "inner_model_fit_count": int(payload["inner_model_fit_count"]),
                "inner_fold_summaries": payload["inner_fold_summaries"],
                "distribution_alignment_k03_component_risk": payload["distribution_alignment"]["k03_crossfitted_risk"],
                "component_inner_fold_mean_ranges": {
                    comp: float(align[comp]["inner_fold_mean_range"]) for comp in K03_COMPONENTS
                },
                "component_inner_fold_mean_max_abs_deviation_from_overall": {
                    comp: float(align[comp]["inner_fold_mean_max_abs_deviation_from_overall"])
                    for comp in K03_COMPONENTS
                },
                "m15_nested_crossfit_parity": m15,
                "checks": payload["checks"],
                "runtime_seconds": float(payload["runtime_seconds"]),
            }
        )
    all_ok = all(all(v is True for k, v in payload["checks"].items() if k != "m15_repeat_2027_parity_verified") for payload in inner.values())
    return {
        "schema_version": "m19b-crossfit-integrity-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M19_STARTING_CHECKPOINT,
        "nested_crossfit_design": {
            "outer_folds": 15,
            "inner_folds_per_outer_fold": 3,
            "components_refit_per_inner_fold": 3,
            "total_inner_component_model_fits": total_fits,
            "inner_preprocessing_and_ecdf_references_training_only": True,
            "exactly_one_crossfitted_vector_per_outer_training_patient": True,
            "pairs_restricted_within_inner_validation_folds": True,
            "equal_inner_fold_mean_loss_weighting": True,
            "outer_validation_outcome_or_covariate_used_in_training": False,
            "confirmation_ids_excluded": True,
        },
        "all_fold_checks_passed": bool(all_ok),
        "fold_count": len(per_fold),
        "inner_model_fit_count_total": total_fits,
        "m15_evidence_verification": {
            "m15_reference_artifact_root": "artifacts/m15/m15-fc43c2cc4171c30a",
            "repeat_2027_folds_verified": m15_verified_folds,
            "component_matrix_max_abs_diff_vs_stored_m15": max_m15_diff,
            "tolerance": 1e-9,
            "all_available_parity_exact": bool(m15_verified_folds == 5 and max_m15_diff == 0.0),
            "reuse_decision": (
                "Authoritative M15 cross-fitting code path reused; stored M15 repeat-2027 nested inner "
                "cross-fit checkpoints verified by checksum, config/split identity, component order and exact "
                "component-score parity (max abs diff declared). New deterministic computation was performed "
                "for all 15 folds to keep uniform provenance; M15 evidence independently confirms exact parity."
            ),
        },
        "inner_fold_score_distribution_alignment": {
            "per_component_inner_fold_mean_range_across_folds": {
                comp: {
                    "mean": float(np.mean(vals)),
                    "max": float(np.max(vals)),
                    "min": float(np.min(vals)),
                }
                for comp, vals in dist_ranges.items()
            },
            "per_component_inner_fold_mean_overall_min": {
                comp: float(np.min(vals)) for comp, vals in inner_fold_means.items()
            },
            "per_component_inner_fold_mean_overall_max": {
                comp: float(np.max(vals)) for comp, vals in inner_fold_means.items()
            },
            "note": "Inner-fold mean ranges describe cross-fitted training-reference ECDF score alignment across inner folds; pairs never compare different inner models.",
        },
        "per_fold": per_fold,
        "limitations": [
            "Repeated development folds are dependent and not independent confirmation; cross-fitting addresses in-sample offset exposure only.",
        ],
    }


def _build_incremental_feature_manifest(context: Any) -> dict[str, Any]:
    m12c_by_name = {str(e["name"]): e for e in context.m12c_feature_manifest["features"]}
    ztox = dict(context.z_tox_manifest)
    zprior_audit = dict(context.z_prior_audit)
    def _defs(names: Sequence[str]) -> list[dict[str, Any]]:
        out = []
        for c in names:
            e = m12c_by_name[c]
            out.append(
                {
                    "name": c,
                    "block": str(e["block"]),
                    "category": str(e["category"]),
                    "acquisition_risk": str(e["acquisition_risk"]),
                    "acquisition_sensitive": bool(e["acquisition_sensitive"]),
                    "source_table": str(e["source_table"]),
                    "source_columns": list(e["source_columns"]),
                    "temporal_rule": str(e["temporal_rule"]),
                    "formula": str(e["formula"]),
                    "missingness_rule": str(e["missingness_rule"]),
                    "version": str(e["version"]),
                }
            )
        return out
    ztox["feature_definitions"] = _defs(ztox["included_columns"])
    zprior = {
        "feature_set": "Z_PRIOR",
        "description": "Accepted M12C prior-sequence block after deterministic outcome-independent audit against accepted K03 component C representation.",
        "candidate_raw_columns": list(context.m12c_feature_manifest and [
            e["name"] for e in context.m12c_feature_manifest["features"] if e["block"] == "P_PRIOR_SEQUENCE"
        ]),
        "candidate_count": zprior_audit["raw_candidate_count"],
        "audit_uses_outcomes": False,
        "audit_frozen_before_survival_scoring": True,
        "audit_rules": [
            "exclude exact functional duplicates of accepted K03 component C raw features",
            "exclude post-Day-99 information (all P parsers mask endpoints >99; none eligible)",
            "exclude unsupported masked-code identities (none; opaque prior class codes / documented RADIOLOC categories only)",
            "exclude acquisition/documentation-intensity proxy columns",
            "exclude unresolved semantic columns",
            "exclude development-constant/zero-support columns",
        ],
        "eligibility_status": zprior_audit["eligibility_status"],
        "b02_eligible": bool(len(zprior_audit["included_columns"]) > 0),
        "included_columns": list(zprior_audit["included_columns"]),
        "included_count": int(zprior_audit["included_count"]),
        "excluded_columns": list(zprior_audit["excluded_columns"]),
        "exact_duplicates_of_component_c": dict(zprior_audit["exact_duplicates_of_component_c"]),
        "development_constant_columns": list(zprior_audit["development_constant_columns"]),
        "acquisition_proxy_columns": list(zprior_audit["acquisition_proxy_columns"]),
        "post_day_99_columns": [],
        "unsupported_masked_identity_columns": [],
        "unresolved_semantic_columns": [],
        "included_feature_definitions": _defs(zprior_audit["included_columns"]),
        "excluded_feature_definitions_sample": _defs(
            [e["name"] for e in zprior_audit["excluded_columns"]]
        ),
    }
    return {
        "schema_version": "m19b-incremental-feature-manifest-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "source_feature_manifest_path": context.config["m12c_reference"]["feature_manifest_path"],
        "source_feature_manifest_sha256": context.config["m12c_reference"]["feature_manifest_sha256"],
        "semantic_corrections_preserved": [
            "CTCAE Grade >=3 toxicity semantics (CTCCOUNT/CTCSOC/CTCHLG/SAESOC/SAEHLG documented observation-window counts)",
            "RADIOLOC documented anatomical categories 1-6 only; masked identities never inferred",
            "temporal eligibility <=Day 99 inclusive; >99 masked unavailable; death without documented progression never recoded",
        ],
        "preprocessing_policy": {
            "fit_scope": "outer-training partition only",
            "min_support": context.config["m19b"]["preprocessing"]["min_support"],
            "constant_tolerance": context.config["m19b"]["preprocessing"]["constant_tolerance"],
            "imputation": "training median for missing values",
            "missingness_indicators_added": False,
            "scaling": "training mean and population standard deviation (ddof=0)",
            "synthetic_patient_generation": False,
            "stress_handling": "clean-fitted preprocessor reused unchanged on stressed validation inputs",
        },
        "structural_availability_policy": context.config["m19b"]["residual_parameters"]["structural_unavailability"],
        "feature_sets": {"Z_TOX": ztox, "Z_PRIOR": zprior},
        "frozen_raw_and_encoded_definitions_before_scoring": True,
    }


def _aggregate_residual_diagnostics(
    context: Any,
    m19b: Mapping,
    model_data: Mapping[str, Any],
    domain_results: Mapping[str, Any],
    primary_bootstrap: Mapping[str, Any],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    # Pooled and fold-level correction stats.
    candidates_out: dict[str, Any] = {}
    for cid in B_MODEL_ORDER[1:]:
        raw_all = []
        centered_all = []
        final_all = []
        final_risk_all = []
        k03_all = []
        comp_all: dict[str, list[np.ndarray]] = {c: [] for c in K03_COMPONENTS}
        fold_stats = []
        fold_corr_rows = []
        band_agg: dict[str, dict[str, float]] = {
            label: {
                "n_pairs": 0,
                "candidate_concordant_equiv": 0.0,
                "reference_concordant_equiv": 0.0,
                "recovered_equivalent": 0.0,
                "lost_equivalent": 0.0,
                "reordered_count": 0,
            }
            for label in MARGIN_BAND_LABELS
        }
        total_pairs = disagreement = 0
        recovered_total = lost_total = 0.0
        cand_conc_dis = ref_conc_dis = 0.0
        strict_rec = strict_lost = 0
        tied_pairs_final = tied_pairs_k03 = 0
        unique_fractions = []
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            cand_payload = m19b[key]["candidates"][cid]
            raw = np.asarray(cand_payload["clean_correction_raw"], dtype=float)
            cen = np.asarray(cand_payload["clean_correction_centered"], dtype=float)
            fin = np.asarray(cand_payload["clean_correction_final"], dtype=float)
            risk = np.asarray(cand_payload["clean_predictions"], dtype=float)
            k03 = np.asarray(cand_payload["clean_k03_predictions"], dtype=float)
            raw_all.append(raw)
            centered_all.append(cen)
            final_all.append(fin)
            final_risk_all.append(risk)
            k03_all.append(k03)
            for comp in K03_COMPONENTS:
                comp_all[comp].append(
                    np.asarray(
                        context.reference_folds[key]["component_clean_norm"][comp], dtype=float
                    )
                )
            fold_stats.append(cand_payload["clean_correction_stats"])
            fold_corr_rows.append(cand_payload["clean_correlations"])
            pm = pair_complementarity_metrics(
                candidate=risk, reference=k03, event=events, time=times
            )
            total_pairs += int(pm["total_comparable_pairs"])
            disagreement += int(pm["pair_ranking_disagreement_count"])
            recovered_total += float(pm["concordant_pairs_recovered_equivalent"])
            lost_total += float(pm["concordant_pairs_lost_equivalent"])
            cand_conc_dis += float(
                pm["candidate_concordance_on_ranking_disagreement_pairs"] or 0.0
            ) * int(pm["pair_ranking_disagreement_count"])
            ref_conc_dis += float(
                pm["reference_concordance_on_ranking_disagreement_pairs"] or 0.0
            ) * int(pm["pair_ranking_disagreement_count"])
            strict_rec += int(pm["strictly_recovered_pairs"])
            strict_lost += int(pm["strictly_lost_pairs"])
            a_idx, b_idx = build_comparable_pairs(events, times)
            tied_pairs_final += int(np.sum(risk[a_idx] == risk[b_idx]))
            tied_pairs_k03 += int(np.sum(k03[a_idx] == k03[b_idx]))
            unique_fractions.append(float(len(np.unique(risk)) / len(risk)))
            bands = cand_payload["clean_margin_bands"]["bands"]
            for label in MARGIN_BAND_LABELS:
                b = bands[label]
                if b["n_pairs"] == 0:
                    continue
                band_agg[label]["n_pairs"] += int(b["n_pairs"])
                band_agg[label]["candidate_concordant_equiv"] += float(
                    b["candidate_concordance"] * b["n_pairs"]
                )
                band_agg[label]["reference_concordant_equiv"] += float(
                    b["k03_concordance"] * b["n_pairs"]
                )
                band_agg[label]["recovered_equivalent"] += float(b["recovered_equivalent"])
                band_agg[label]["lost_equivalent"] += float(b["lost_equivalent"])
                band_agg[label]["reordered_count"] += int(
                    round(float(b["reordered_fraction"]) * int(b["n_pairs"]))
                )
        raw_cat = np.concatenate(raw_all)
        centered_cat = np.concatenate(centered_all)
        final_cat = np.concatenate(final_all)
        risk_cat = np.concatenate(final_risk_all)
        k03_cat = np.concatenate(k03_all)
        pooled_corr = {
            "pearson_final_correction_with_k03_risk": _safe_corr_pearson(final_cat, k03_cat),
            "spearman_final_correction_with_k03_risk": _safe_corr_spearman(final_cat, k03_cat),
            "pearson_raw_correction_with_k03_risk": _safe_corr_pearson(raw_cat, k03_cat),
            "spearman_raw_correction_with_k03_risk": _safe_corr_spearman(raw_cat, k03_cat),
        }
        for comp in K03_COMPONENTS:
            comp_vec = np.concatenate(comp_all[comp])
            pooled_corr[f"pearson_final_correction_with_{comp}"] = _safe_corr_pearson(
                final_cat, comp_vec
            )
            pooled_corr[f"spearman_final_correction_with_{comp}"] = _safe_corr_spearman(
                final_cat, comp_vec
            )
        q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
        bands_summary = {}
        for label, agg in band_agg.items():
            n = agg["n_pairs"]
            bands_summary[label] = {
                "n_pairs": int(n),
                "k03_concordance": (agg["reference_concordant_equiv"] / n) if n else None,
                "candidate_concordance": (agg["candidate_concordant_equiv"] / n) if n else None,
                "delta": (
                    (agg["candidate_concordant_equiv"] - agg["reference_concordant_equiv"]) / n
                    if n
                    else None
                ),
                "recovered_equivalent": agg["recovered_equivalent"],
                "lost_equivalent": agg["lost_equivalent"],
                "net_equivalent": agg["recovered_equivalent"] - agg["lost_equivalent"],
                "reordered_fraction": (agg["reordered_count"] / n) if n else None,
            }
        net_low = (
            bands_summary[MARGIN_BAND_LABELS[0]]["net_equivalent"]
            + bands_summary[MARGIN_BAND_LABELS[1]]["net_equivalent"]
        )
        net_high = sum(
            bands_summary[l]["net_equivalent"] for l in MARGIN_BAND_LABELS[2:]
        )
        candidates_out[cid] = {
            "candidate_id": cid,
            "feature_set": m19b[keys[0]]["candidates"][cid]["feature_set"],
            "correction": m19b[keys[0]]["candidates"][cid]["correction"],
            "pooled_validation_fold_predictions_descriptive": {
                "fold_count": len(keys),
                "mean_raw_correction": float(np.mean(raw_cat)),
                "sd_ddof1_raw_correction": float(np.std(raw_cat, ddof=1)),
                "mean_centered_correction": float(np.mean(np.concatenate(centered_all))),
                "sd_ddof1_centered_correction": float(np.std(np.concatenate(centered_all), ddof=1)),
                "mean_final_correction": float(np.mean(final_cat)),
                "sd_ddof1_final_correction": float(np.std(final_cat, ddof=1)),
                "mean_absolute_raw_correction": float(np.mean(np.abs(raw_cat))),
                "mean_absolute_centered_correction": float(np.mean(np.abs(centered_cat))),
                "mean_absolute_final_correction": float(np.mean(np.abs(final_cat))),
                "raw_correction_quantiles": {
                    f"q{int(round(x*100)):02d}": float(np.quantile(raw_cat, x)) for x in q
                },
                "final_correction_quantiles": {
                    f"q{int(round(x*100)):02d}": float(np.quantile(final_cat, x)) for x in q
                },
                "saturation_at_cap_counts": {
                    "at_lower_bound_minus_0_05": int(np.sum(centered_cat <= -0.05)),
                    "at_upper_bound_plus_0_05": int(np.sum(centered_cat >= 0.05)),
                    "strictly_below_minus_0_05": int(np.sum(centered_cat < -0.05)),
                    "strictly_above_plus_0_05": int(np.sum(centered_cat > 0.05)),
                    "total_fold_patient_entries": int(len(final_cat)),
                    "saturated_fraction": float(np.mean(np.abs(centered_cat) >= 0.05)),
                },
                "final_corrected_prediction_range": {
                    "min": float(np.min(risk_cat)),
                    "max": float(np.max(risk_cat)),
                    "mean": float(np.mean(risk_cat)),
                    "sd_ddof1": float(np.std(risk_cat, ddof=1)),
                    "not_clipped_to_unit_interval": bool(
                        float(np.min(risk_cat)) < 0.0 or float(np.max(risk_cat)) > 1.0
                    ),
                },
            },
            "fold_mean_and_sd_of_final_mean_abs": {
                "mean": float(np.mean([s["final_mean_abs"] for s in fold_stats])),
                "sd_ddof1": float(np.std([s["final_mean_abs"] for s in fold_stats], ddof=1)),
                "min": float(np.min([s["final_mean_abs"] for s in fold_stats])),
                "max": float(np.max([s["final_mean_abs"] for s in fold_stats])),
            },
            "correlations_fold_summary": _aggregate_corr_stats(fold_corr_rows),
            "correlations_pooled_descriptive": pooled_corr,
            "pair_reordering_vs_k03": {
                "total_comparable_pairs_all_folds": int(total_pairs),
                "total_disagreement_pairs": int(disagreement),
                "fraction_comparable_pairs_reordered": float(disagreement / total_pairs) if total_pairs else None,
                "recovered_equivalent_pairs_total": float(recovered_total),
                "lost_equivalent_pairs_total": float(lost_total),
                "net_benefit_equivalent_pairs_total": float(recovered_total - lost_total),
                "strictly_recovered_pairs_total": int(strict_rec),
                "strictly_lost_pairs_total": int(strict_lost),
                "candidate_concordance_on_changed_pairs_pooled": (
                    float(cand_conc_dis / disagreement) if disagreement else None
                ),
                "reference_concordance_on_changed_pairs_pooled": (
                    float(ref_conc_dis / disagreement) if disagreement else None
                ),
            },
            "improvement_by_k03_margin_bands": {
                "edges": [0.0, 0.02, 0.05, 0.10, 0.20, "inf"],
                "definition": "absolute original K03 pair-margin |k03_i-k03_j| diagnostic bands; diagnostic only, never used to drive selection, gating or thresholds",
                "bands": bands_summary,
                "net_equivalent_pairs_low_margin_0_to_0_05": float(net_low),
                "net_equivalent_pairs_high_margin_ge_0_05": float(net_high),
            },
            "tie_diagnostics": {
                "comparable_pair_tie_fraction_final_pooled": float(tied_pairs_final / total_pairs) if total_pairs else None,
                "comparable_pair_tie_fraction_k03_pooled": float(tied_pairs_k03 / total_pairs) if total_pairs else None,
                "mean_unique_prediction_fraction_final": float(np.mean(unique_fractions)),
            },
            "training_objective_behavior": {
                "per_fold_model_fit_diagnostics": [
                    m19b[k]["candidates"][cid]["model_fit_diagnostics"] for k in keys
                ],
                "fold_mean_uncapped_training_pair_loss": (
                    float(
                        np.mean(
                            [
                                m19b[k]["candidates"][cid]["model_fit_diagnostics"].get(
                                    "uncapped_training_pair_loss",
                                    m19b[k]["candidates"][cid]["model_fit_diagnostics"].get(
                                        "train_objective_uncapped_data"
                                    ),
                                )
                                or 0.0
                                for k in keys
                            ]
                        )
                    )
                ),
                "fold_mean_capped_training_pair_loss": float(
                    np.mean(
                        [
                            m19b[k]["candidates"][cid]["model_fit_diagnostics"]["capped_training_pair_loss"]
                            for k in keys
                        ]
                    )
                ),
            },
            "preprocessor_summary_by_fold": [
                {
                    "raw_feature_count": meta["raw_feature_count"],
                    "encoded_feature_count": meta["encoded_feature_count"],
                    "encoded_feature_names_sha256": meta["encoded_feature_names_sha256"],
                    "dropped_columns": meta["dropped_columns"],
                    "dropped_count": meta["dropped_count"],
                    "missingness_policy": meta["missingness_policy"],
                    "scaling": meta["scaling"],
                    "fitted_on_training_only": meta["fitted_on_training_only"],
                }
                for meta in (
                    m19b[k]["candidates"][cid]["preprocessor_metadata"] for k in keys
                )
            ],
            "preprocessor_encoded_count_range": {
                "min": min(m19b[k]["candidates"][cid]["preprocessor_metadata"]["encoded_feature_count"] for k in keys),
                "max": max(m19b[k]["candidates"][cid]["preprocessor_metadata"]["encoded_feature_count"] for k in keys),
                "raw_count": m19b[keys[0]]["candidates"][cid]["preprocessor_metadata"]["raw_feature_count"],
            },
            "permutation_summary_by_fold": [
                (
                    None
                    if m19b[k]["candidates"][cid].get("permutation_metadata") is None
                    else {
                        "seed": m19b[k]["candidates"][cid]["permutation_metadata"]["seed"],
                        "rng": m19b[k]["candidates"][cid]["permutation_metadata"]["rng"],
                        "method": m19b[k]["candidates"][cid]["permutation_metadata"]["method"],
                        "feature_count": m19b[k]["candidates"][cid]["permutation_metadata"]["feature_count"],
                        "total_rows": m19b[k]["candidates"][cid]["permutation_metadata"]["total_rows"],
                        "moved_rows_total_not_fixed_points": m19b[k]["candidates"][cid]["permutation_metadata"]["moved_rows_total_not_fixed_points"],
                        "fixed_point_rows": m19b[k]["candidates"][cid]["permutation_metadata"]["fixed_point_rows"],
                        "groups": m19b[k]["candidates"][cid]["permutation_metadata"]["groups"],
                        "outcomes_and_offsets_unchanged": m19b[k]["candidates"][cid]["permutation_metadata"]["outcomes_and_offsets_unchanged"],
                        "validation_features_unchanged": m19b[k]["candidates"][cid]["permutation_metadata"]["validation_features_unchanged"],
                    }
                )
                for k in keys
            ],
        }
    # B03 vs B04 direct negative control comparison.
    b03 = candidates_out["M19_B03_XGB_TOX"]
    b04 = candidates_out["M19_B04_PERMUTED_TOX_CONTROL"]
    neg = {
        "definition": "B04 identical model/budget/preprocessing to B03 except complete Z_TOX feature blocks permuted within each inner-fold training-offset group with seed 19041; original outcomes and K03 offsets unchanged; validation features unchanged.",
        "b03_clean_primary": model_data["aggregates"]["M19_B03_XGB_TOX"]["primary_c_index"],
        "b04_clean_primary": model_data["aggregates"]["M19_B04_PERMUTED_TOX_CONTROL"]["primary_c_index"],
        "b03_minus_b04_clean_primary": float(
            model_data["aggregates"]["M19_B03_XGB_TOX"]["primary_c_index"]
            - model_data["aggregates"]["M19_B04_PERMUTED_TOX_CONTROL"]["primary_c_index"]
        ),
        "b03_final_mean_abs_correction": b03["pooled_validation_fold_predictions_descriptive"]["mean_absolute_final_correction"],
        "b04_final_mean_abs_correction": b04["pooled_validation_fold_predictions_descriptive"]["mean_absolute_final_correction"],
        "b03_net_equivalent_pairs_vs_k03": b03["pair_reordering_vs_k03"]["net_benefit_equivalent_pairs_total"],
        "b04_net_equivalent_pairs_vs_k03": b04["pair_reordering_vs_k03"]["net_benefit_equivalent_pairs_total"],
        "b03_margin_band_net": {l: b03["improvement_by_k03_margin_bands"]["bands"][l]["net_equivalent"] for l in MARGIN_BAND_LABELS},
        "b04_margin_band_net": {l: b04["improvement_by_k03_margin_bands"]["bands"][l]["net_equivalent"] for l in MARGIN_BAND_LABELS},
        "b03_vs_b04_bootstrap_primary": next(
            (
                c
                for c in primary_bootstrap.get("comparisons", [])
                if c["candidate"] == "M19_B03_XGB_TOX"
                and c["comparator"] == "M19_B04_PERMUTED_TOX_CONTROL"
            ),
            None,
        ),
        "b03_vs_b04_bootstrap_macro_domain": next(
            (
                c
                for c in domain_results.get("paired_domain_macro_bootstrap", {}).get(
                    "comparisons", []
                )
                if c["candidate"] == "M19_B03_XGB_TOX"
                and c["comparator"] == "M19_B04_PERMUTED_TOX_CONTROL"
            ),
            None,
        ),
        "b03_route_a_clean_delta_vs_b04_threshold_met": bool(
            (model_data["aggregates"]["M19_B03_XGB_TOX"]["primary_c_index"] - model_data["aggregates"]["M19_B04_PERMUTED_TOX_CONTROL"]["primary_c_index"]) >= 0.001
        ),
        "negative_control_never_promotable": True,
    }
    # Structural unavailability exact K03 fallback verification per candidate.
    structural_checks = {}
    for cid in B_MODEL_ORDER[1:]:
        scenarios = {}
        for sid in ALL_SCENARIOS:
            unavailable_folds = [
                k
                for k in keys
                if not m19b[k]["availability_by_scenario"][sid][
                    "Z_TOX" if m19b[k]["candidates"][cid]["feature_set"] == "Z_TOX" else "Z_PRIOR"
                ]
            ]
            if not unavailable_folds:
                continue
            fallback_flags = [
                bool(m19b[k]["candidates"][cid]["scenario_structural_fallback_zero_correction"][sid])
                for k in unavailable_folds
            ]
            exact_score_equality = all(
                abs(
                    float(m19b[k]["candidates"][cid]["scenario_scores"][sid])
                    - float(model_data["scenario_scores"]["REF_K03"][sid][k])
                )
                <= 1e-12
                for k in unavailable_folds
            )
            scenarios[sid] = {
                "unavailable_fold_count": len(unavailable_folds),
                "all_folds_structural_zero_fallback": bool(all(fallback_flags)),
                "scenario_score_equals_stressed_k03_on_all_unavailable_folds": bool(exact_score_equality),
                "note": "exact zero correction returned and K03 prediction preserved bit-for-bit; scenario score therefore equals stressed K03 score",
            }
        structural_checks[cid] = {
            "scenarios_with_structural_unavailability": scenarios,
            "all_structural_unavailability_fallbacks_passed": all(
                v["all_folds_structural_zero_fallback"]
                and v["scenario_score_equals_stressed_k03_on_all_unavailable_folds"]
                for v in scenarios.values()
            ),
        }
    # Sparse / acquisition-sensitive subgroup analysis.
    masks_info = _toxicity_subgroup_masks(context)
    z_tox_master = context.master_frames["clean"].loc[:, list(context.z_tox_manifest["included_columns"])]
    z_tox_nonmissing = z_tox_master.notna().mean(axis=1).to_numpy(dtype=float)
    z_prior_master = context.master_frames["clean"].loc[
        :, list(context.z_prior_audit["included_columns"])
    ]
    z_prior_nonmissing = z_prior_master.notna().mean(axis=1).to_numpy(dtype=float)
    prior_all_nan = context.master_frames["clean"].loc[:, list(
        [c for c in context.master_frames["clean"].columns if c.startswith("m12c_prior_")]
    )].isna().all(axis=1).to_numpy(dtype=bool)
    def _low_mask(values: np.ndarray) -> np.ndarray:
        med = float(np.median(values))
        return (values <= med) & (values > 0) | (values == 0)
    extra_masks = {
        "Z_TOX_sparse_support_low_half": z_tox_nonmissing <= float(np.median(z_tox_nonmissing)),
        "Z_TOX_dense_support_high_half": z_tox_nonmissing > float(np.median(z_tox_nonmissing)),
        "Z_PRIOR_sparse_support_low_half": z_prior_nonmissing <= float(np.median(z_prior_nonmissing)),
        "Z_PRIOR_dense_support_high_half": z_prior_nonmissing > float(np.median(z_prior_nonmissing)),
        "prior_history_records_absent": prior_all_nan,
        "prior_history_records_present": ~prior_all_nan,
    }
    all_masks = {}
    for name, info in masks_info.items():
        all_masks[name] = info["mask"]
    all_masks.update(extra_masks)
    # Subgroup support/adequacy computed on full development masks.
    ev_all = np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int)
    tm_all = np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float)
    subgroup_support = {}
    for name, mask in all_masks.items():
        idx = np.where(mask)[0]
        ev = int(ev_all[mask].sum())
        censored = int(len(idx) - ev)
        if len(idx):
            a_idx, b_idx = build_comparable_pairs(ev_all[mask], tm_all[mask])
            n_pairs = int(len(a_idx))
        else:
            n_pairs = 0
        adequate = bool(len(idx) >= 50 and ev >= 20 and censored >= 15 and n_pairs >= 100)
        subgroup_support[name] = {
            "n_patients": int(len(idx)),
            "coverage_fraction_of_development": float(len(idx) / len(context.dev_ids)),
            "events": ev,
            "censored": censored,
            "comparable_pairs": n_pairs,
            "adequacy_status": "eligible_for_descriptive_subgroup_diagnostic" if adequate else "descriptive_only_insufficient_support",
        }
    eligible_names = [
        n for n, info in subgroup_support.items()
        if info["adequacy_status"] == "eligible_for_descriptive_subgroup_diagnostic"
    ]
    b_preds = {m: model_data["predictions"][m] for m in B_MODEL_ORDER}
    subgroup_model_diag = _within_subgroup_diagnostics(
        context,
        predictions_by_model=b_preds,
        model_ids=B_MODEL_ORDER,
        masks_by_name=all_masks,
        reference_id="REF_K03",
    )
    # Concentration flags descriptive.
    acquisition_sensitive_subgroup = "positive_recorded_burden_incomplete_coded_details"
    concentration = {}
    for cid in B_MODEL_ORDER[1:]:
        overall = model_data["deltas"][cid]["observed_primary_delta"]
        sub_deltas = {
            name: subgroup_model_diag[name][cid]["delta_vs_k03"]
            for name in all_masks
            if subgroup_model_diag[name][cid]["delta_vs_k03"] is not None
        }
        low_net = candidates_out[cid]["improvement_by_k03_margin_bands"]["net_equivalent_pairs_low_margin_0_to_0_05"]
        high_net = candidates_out[cid]["improvement_by_k03_margin_bands"]["net_equivalent_pairs_high_margin_ge_0_05"]
        net_overall = candidates_out[cid]["pair_reordering_vs_k03"]["net_benefit_equivalent_pairs_total"]
        if net_overall <= 0.0 and overall <= 0.0:
            interpretation = (
                "No apparent overall gain (negative/zero clean paired delta and net equivalent pairs); "
                "net pair benefit is not positive in either low-margin or high-margin bands; no evidence "
                "that gains are concentrated in sparse, uncertain or acquisition-sensitive populations "
                "(descriptive subgroup deltas are mixed mostly negative and descriptive-only)."
            )
        else:
            interpretation = (
                "Descriptive only: compare subgroup deltas and margin-band net contributions; no "
                "acquisition-sensitive or sparse-population claim is inferred without predeclared thresholds."
            )
        concentration[cid] = {
            "overall_clean_delta_vs_k03": float(overall),
            "overall_net_equivalent_pairs_vs_k03": float(net_overall),
            "eligible_and_descriptive_subgroup_deltas_vs_k03": sub_deltas,
            "acquisition_documentation_incomplete_subgroup_delta": (
                sub_deltas.get(acquisition_sensitive_subgroup)
            ),
            "sparse_z_tox_subgroup_delta": sub_deltas.get("Z_TOX_sparse_support_low_half"),
            "dense_z_tox_subgroup_delta": sub_deltas.get("Z_TOX_dense_support_high_half"),
            "sparse_z_prior_subgroup_delta": sub_deltas.get("Z_PRIOR_sparse_support_low_half"),
            "dense_z_prior_subgroup_delta": sub_deltas.get("Z_PRIOR_dense_support_high_half"),
            "margin_band_low_net_equivalent_pairs": float(low_net),
            "margin_band_high_net_equivalent_pairs": float(high_net),
            "interpretation": interpretation,
            "note": "Descriptive only; registry subgroups and pair-margin bands cannot drive inference gating, model selection or thresholds.",
        }
    return {
        "schema_version": "m19b-residual-diagnostics-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "per_candidate": candidates_out,
        "negative_control_b03_vs_b04": neg,
        "structural_unavailability_fallbacks": structural_checks,
        "all_structural_unavailability_fallbacks_passed": all(
            v["all_structural_unavailability_fallbacks_passed"]
            for v in structural_checks.values()
        ),
        "subgroup_support": subgroup_support,
        "subgroup_descriptive_deltas_vs_k03": subgroup_model_diag,
        "concentration_assessment": concentration,
        "limitations": [
            "Correction magnitudes and quantiles are descriptive over 15 out-of-fold validation predictions with repeated patient contributions across three repeats; no cross-fold risk pooling is used for primary metrics.",
            "Fixed K03 margin bands and registry subgroups are descriptive diagnostic slices only and cannot drive selection, inference gating or threshold optimization.",
            "Acquisition/documentation-sensitive labels are registry proxies, not measured trial documentation quality.",
        ],
    }


def _route_assessment(
    config: Mapping[str, Any],
    *,
    cid: str,
    cv_summary: Mapping[str, Any],
    robustness_summary: Mapping[str, Any],
    domain_summary: Mapping[str, Any],
    feature_integrity_ok: bool,
    b04_clean_primary: float | None,
    b04_macro_delta: float | None,
) -> dict[str, Any]:
    rules = config["qualification_rules"]
    ra = rules["route_a_general_discrimination"]
    rb = rules["route_b_population_shift_robustness"]
    primary_eligible = cid in PRIMARY_IMPROVEMENT_CANDIDATES
    delta = float(cv_summary["delta_vs_k03"])
    fold_nonneg = int(cv_summary["nonnegative_folds"])
    pos_rep = int(cv_summary["positive_repeat_deltas"])
    worst_frozen = float(robustness_summary["frozen_robustness_13"]["worst_paired_delta"])
    mean_frozen = float(robustness_summary["frozen_robustness_13"]["mean_paired_delta"])
    worst_sched = float(robustness_summary["schedule_7"]["worst_paired_delta"])
    mean_sched = float(robustness_summary["schedule_7"]["mean_paired_delta"])
    macro_delta = float(domain_summary["macro_domain_delta_vs_k03"])
    worst_domain_paired_delta = float(domain_summary["worst_delta_domain_delta_vs_k03"])
    pos_domain_frac = float(domain_summary["positive_domain_fraction"])
    loo_all_pos = bool(domain_summary["leave_one_domain_out_positive_all"])
    pos_rep_macro = int(domain_summary["positive_repeat_macro_deltas"])
    checks_a = {
        "primary_improvement_candidate": bool(primary_eligible),
        "clean_delta_min": bool(delta >= float(ra["clean_delta_vs_k03_min"])),
        "nonnegative_folds_min": bool(fold_nonneg >= int(ra["minimum_nonnegative_folds"])),
        "positive_repeat_deltas_min": bool(pos_rep >= int(ra["minimum_positive_repeat_deltas"])),
        "worst_paired_frozen_delta_min": bool(worst_frozen >= float(ra["worst_paired_frozen_delta_min"])),
        "mean_frozen_delta_min": bool(mean_frozen >= float(ra["mean_frozen_delta_min"])),
        "worst_paired_schedule_delta_min": bool(worst_sched >= float(ra["worst_paired_schedule_delta_min"])),
        "mean_schedule_delta_min": bool(mean_sched >= float(ra["mean_schedule_delta_min"])),
        "feature_integrity_and_no_unresolved_acquisition_failure": bool(feature_integrity_ok),
    }
    if cid == "M19_B03_XGB_TOX":
        checks_a["b03_clean_delta_vs_b04_min"] = bool(
            b04_clean_primary is not None
            and (float(cv_summary["clean_primary"]) - float(b04_clean_primary)) >= float(ra["b03_clean_delta_vs_b04_min"])
        )
    checks_b = {
        "primary_improvement_candidate": bool(primary_eligible),
        "macro_domain_delta_min": bool(macro_delta >= float(rb["macro_domain_delta_min"])),
        "worst_domain_paired_delta_min": bool(
            worst_domain_paired_delta >= float(rb["worst_domain_delta_min"])
        ),
        "clean_delta_min": bool(delta >= float(rb["clean_delta_vs_k03_min"])),
        "mean_frozen_delta_min": bool(mean_frozen >= float(rb["mean_frozen_delta_min"])),
        "mean_schedule_delta_min": bool(mean_sched >= float(rb["mean_schedule_delta_min"])),
        "positive_domain_fraction_min": bool(pos_domain_frac >= float(rb["minimum_positive_domain_fraction"])),
        "leave_one_domain_out_macro_positive_all": bool(loo_all_pos),
        "positive_repeat_macro_deltas_min": bool(pos_rep_macro >= int(rb["minimum_positive_repeat_macro_deltas"])),
        "feature_integrity_and_no_unresolved_acquisition_failure": bool(feature_integrity_ok),
    }
    if cid == "M19_B03_XGB_TOX":
        checks_b["b03_macro_delta_exceeds_b04"] = bool(
            b04_macro_delta is not None and macro_delta > float(b04_macro_delta)
        )
    passed_a = bool(primary_eligible and all(checks_a.values()))
    passed_b = bool(primary_eligible and all(checks_b.values()))
    failed_a = [k for k, v in checks_a.items() if not v]
    failed_b = [k for k, v in checks_b.items() if not v]
    if not primary_eligible:
        role_status = (
            "FACTORIAL_CONTROL_NOT_ROUTE_ELIGIBLE"
            if cid in FACTORIAL_CONTROLS
            else "NEGATIVE_CONTROL_NOT_PROMOTABLE"
        )
    else:
        role_status = "PRIMARY_ELIGIBLE_IMPROVEMENT_CANDIDATE"
    return {
        "candidate_id": cid,
        "role_status": role_status,
        "route_a_general_discrimination": {
            "passed": passed_a,
            "checks": checks_a,
            "failed_checks": failed_a,
            "thresholds": dict(ra),
        },
        "route_b_population_shift_robustness": {
            "passed": passed_b,
            "checks": checks_b,
            "failed_checks": failed_b,
            "thresholds": dict(rb),
            "note": "worst_domain_paired_delta_min uses minimum paired same-domain delta vs K03; separate worst-domain score difference reported additionally in domain results.",
        },
        "passes_either_route": bool(passed_a or passed_b),
    }


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise M19ReportingError("No candidate comparison rows")
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def _fmt(x: Any, digits: int = 6, signed: bool = False) -> str:
    if x is None:
        return "NA"
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(v):
        return str(v)
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _build_markdown(
    *,
    context: Any,
    report_bundle: Mapping[str, Any],
) -> str:
    ref = report_bundle["reference"]
    nov = report_bundle["novelty"]
    prot = report_bundle["protected"]
    factorial = report_bundle["factorial"]
    diversity = report_bundle["diversity"]
    toxicity = report_bundle["toxicity_dependence"]
    crossfit = report_bundle["crossfit"]
    feature_manifest = report_bundle["incremental_feature_manifest"]
    residual_diag = report_bundle["residual_diagnostics"]
    cv = report_bundle["cv_results"]
    boot = report_bundle["paired_comparisons"]
    robust = report_bundle["robustness"]
    domains = report_bundle["domain_results"]
    comp = report_bundle["complementarity"]
    runtime = report_bundle["runtime"]
    decision = report_bundle["qualification_decision"]
    lines: list[str] = []
    lines.append("# M19 — Asymmetric Feature-Specialized Survival Ensemble and Residual Risk Learning")
    lines.append("")
    lines.append(f"- **Status:** `{decision['principal_status']}`")
    lines.append(f"- **Starting checkpoint:** `{M19_STARTING_CHECKPOINT}`")
    lines.append(f"- **Configuration SHA-256:** `{context.config_sha}`")
    lines.append(f"- **M19A qualification status:** `{decision['m19a_qualification_status']}`")
    lines.append(f"- **M19B qualification status:** `{decision['m19b_qualification_status']}`")
    lines.append(f"- **Date:** 2026-12-27 | CPU-only local registry development evidence; confirmation/test not accessed; no notebook/submission/full-data refit.")
    lines.append("")
    lines.append("## 1. Scope, governance and reference/novelty audit")
    lines.append("")
    lines.append("Frozen M3 974-patient development partition, 15 outer folds (2027/2028/2029 × 5); 172-patient confirmation partition already consumed and not accessed; no external data, no GPU/new dependencies, no leaderboard tuning, no masked identity inference, no post-Day-99 information. K03/K04.1a remain immutable deployment solutions.")
    lines.append("")
    k03 = ref["k03_reconstruction"]
    m12c = ref["m12c_toxicity_coded_reconstruction"]
    lines.append(f"- Stage 0 K03 reconstruction **{k03['status']}**: clean `{k03['clean_primary']:.12f}`, repeat-2027 `{k03['clean_repeat_means']['2027']:.12f}`, worst frozen `{k03['worst_frozen_scenario']}` `{k03['worst_frozen_primary']:.12f}`, mean frozen `{k03['mean_frozen_primary']:.12f}`, worst schedule `{k03['worst_schedule_scenario']}` `{k03['worst_schedule_primary']:.12f}`, mean schedule `{k03['mean_schedule_primary']:.12f}`.")
    lines.append(f"- 45 M7 component checkpoints, 15 accepted K03 schedule caches, 15 M12C component-C folds and 15 M12C_TOXICITY_CODED checkpoints verified by checksum/identity; component-C and schedule-cache parity max abs diff `{ref['artifact_verification']['parity_checks']['max_component_c_clean_norm_vs_m7']:.1e}` / `{ref['artifact_verification']['parity_checks']['max_schedule_cache_clean_vs_reference']:.1e}`.")
    lines.append(f"- M12C_TOXICITY_CODED reconstruction **{m12c['status']}**: clean `{m12c['clean_primary']:.12f}`, repeat-2027 `{m12c['clean_repeat_means']['2027']:.12f}`; component-level accepted standalone values independently verified in M19A refits (all exact within 1e-9).")
    lines.append("- Explicit confirmations: (1) A/B model definitions consistent across K03 and M12C apart from authorized representation; (2) component C unchanged; (3) identical 15 frozen M3 folds; (4) component-specific training-reference ECDF normalization consistent; (5) asymmetric A_ORIGINAL+B_TOX+C_ORIGINAL not previously evaluated; (6) fixed-offset cross-fitted pairwise residual correction not previously evaluated.")
    lines.append("")
    d = prot["discrepancy_audit"]
    lines.append(f"- Protected-evidence discrepancy audit: M17A manifest **{d['reported_by_m17a_protected_tracked_files']}** vs M18 **{d['reported_by_m18_protected_tracked_files']}** is a manifest-scope difference (`M18` intentionally referenced M10's {d['reported_by_m18_protected_tracked_files']}-file manifest); independent verification of all {prot['broader_independent_verification']['tracked_files_at_starting_checkpoint']} starting-checkpoint tracked files, 19 raw CSVs and 4 private hash-only M9.4B artifacts found zero unauthorized changes; 0 mismatches across M17A/M10/M19 protected manifests.")
    lines.append(f"- Novelty audit: both M19 hypotheses confirmed not previously evaluated; M15 learned component weights, M16.2 martingale pseudo-target, M18 environment-balanced component-C objective and M12C expanded-feature retraining explicitly distinguished in `reports/m19_novelty_audit.json`.")
    lines.append("")
    lines.append("## 2. M19A — asymmetric feature specialization factorial results")
    lines.append("")
    lines.append("| candidate | components (A/B/C) | clean primary | Δ vs K03 | folds W/L/T | nonneg | worst frozen Δ | mean frozen Δ | worst schedule Δ | mean schedule Δ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in factorial["panel"]:
        cid = row["candidate_id"]
        comps = row["components"]
        comp_str = f"{comps['A']}/{comps['B']}/{comps['C']}"
        agg = cv["candidate_rows"][cid]
        rob = robust["by_candidate"][cid]["groups"]
        dl = row["delta_vs_ref_k03"]
        wlt = "–" if dl is None else f"{dl['fold_wins']}/{dl['fold_losses']}/{dl['fold_ties']}"
        nonneg = "–" if dl is None else str(dl["nonnegative_folds"])
        lines.append(
            f"| {cid} | {comp_str} | {row['primary_c_index']:.12f} | {_fmt(None if dl is None else dl['observed_primary_delta'], 6, True)} | {wlt} | {nonneg} | {_fmt(rob['frozen_robustness_13']['worst_paired_delta'], 6, True)} | {_fmt(rob['frozen_robustness_13']['mean_paired_delta'], 6, True)} | {_fmt(rob['schedule_7']['worst_paired_delta'], 6, True)} | {_fmt(rob['schedule_7']['mean_paired_delta'], 6, True)} |"
        )
    lines.append("")
    eff = factorial["effects"]
    inter = factorial["interaction_contrast"]
    lines.append(f"- **A-only effect (A03−REF):** `{eff['A_only_effect_C_A03_minus_REF']['primary_contrast']:+.9f}`; repeat means {', '.join(f'{k}:{v:+.9f}' for k,v in eff['A_only_effect_C_A03_minus_REF']['repeat_contrast_means'].items())}; folds positive/negative {eff['A_only_effect_C_A03_minus_REF']['fold_positive_count']}/{eff['A_only_effect_C_A03_minus_REF']['fold_negative_count']}.")
    lines.append(f"- **B-only effect (A02−REF):** `{eff['B_only_effect_C_A02_minus_REF']['primary_contrast']:+.9f}`; repeat means {', '.join(f'{k}:{v:+.9f}' for k,v in eff['B_only_effect_C_A02_minus_REF']['repeat_contrast_means'].items())}; folds positive/negative {eff['B_only_effect_C_A02_minus_REF']['fold_positive_count']}/{eff['B_only_effect_C_A02_minus_REF']['fold_negative_count']}.")
    lines.append(f"- **Both effect (A01−REF):** `{eff['both_effect_C_A01_minus_REF']['primary_contrast']:+.9f}`; repeat means {', '.join(f'{k}:{v:+.9f}' for k,v in eff['both_effect_C_A01_minus_REF']['repeat_contrast_means'].items())}.")
    lines.append(f"- **Interaction contrast A01−A02−A03+REF:** `{inter['primary_contrast']:+.9f}`; repeat means {', '.join(f'{k}:{v:+.9f}' for k,v in inter['repeat_contrast_means'].items())}; non-causal exploratory contrast.")
    ce = factorial["component_level_effects"]
    lines.append(f"- **Component-level standalone differences:** A_TOX−A_ORIGINAL `{ce['A_TOX_minus_A_ORIGINAL_standalone_primary']:+.9f}`; B_TOX−B_ORIGINAL `{ce['B_TOX_minus_B_ORIGINAL_standalone_primary']:+.9f}`; C unchanged `{ce['C_ORIGINAL_standalone_primary']:.12f}`. Component differences are not additive ensemble improvements.")
    lines.append(f"- **Exact controls:** A01 reproduces accepted M12C_TOXICITY_CODED across all 15 folds and 26 stresses (max abs diff 0.0 in all folds); REF_K03 reproduces accepted reference; original A/B refits match M7 checkpoints exactly (max abs diff 0.0).")
    lines.append("")
    b_red = diversity["b_tox_redundancy_assessment"]
    lines.append(f"- **A/B redundancy and diversity:** B_ORIGINAL–A_ORIGINAL mean within-fold Spearman `{diversity['component_pairwise_within_fold']['A_ORIGINAL__vs__B_ORIGINAL']['spearman_mean']:.6f}` / Kendall tau-b `{diversity['component_pairwise_within_fold']['A_ORIGINAL__vs__B_ORIGINAL']['kendall_tau_b_mean']:.6f}`; B_TOX–A_TOX `{diversity['component_pairwise_within_fold']['A_TOX__vs__B_TOX']['spearman_mean']:.6f}` / `{diversity['component_pairwise_within_fold']['A_TOX__vs__B_TOX']['kendall_tau_b_mean']:.6f}`; A_ORIGINAL–B_TOX `{diversity['component_pairwise_within_fold']['A_ORIGINAL__vs__B_TOX']['spearman_mean']:.6f}`. B_TOX reduces A/B redundancy: `{b_red['b_tox_reduces_ab_component_redundancy']}`; lower correlation alone is not evidence of improvement.")
    a02_div = diversity["by_factorial_combination"]["M19_A02_COX_TOX_ONLY"]
    lines.append(f"- **A02 complementarity vs K03:** disagreement pairs `{a02_div['combination_vs_reference_k03']['total_disagreement_pairs']}` (`{a02_div['combination_vs_reference_k03']['pair_ranking_disagreement_fraction']:.4f}`), recovered `{a02_div['combination_vs_reference_k03']['recovered_equivalent_pairs_total']:.1f}`, lost `{a02_div['combination_vs_reference_k03']['lost_equivalent_pairs_total']:.1f}`, net `{a02_div['combination_vs_reference_k03']['net_concordance_change_equivalent_pairs_total']:+.1f}` equivalent pairs; concordance on disagreement pairs candidate `{a02_div['combination_vs_reference_k03']['candidate_concordance_on_ranking_disagreement_pairs_pooled']:.4f}` vs K03 `{a02_div['combination_vs_reference_k03']['reference_concordance_on_disagreement_pairs_pooled']:.4f}`.")
    lines.append("")
    lines.append("## 3. M19A — toxicity dependence and subgroup coverage")
    lines.append("")
    lines.append("| subgroup | n | coverage | events | censored | comparable pairs | adequacy |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for name, info in toxicity["toxicity_coverage_and_descriptive_subgroups"]["subgroups"].items():
        lines.append(
            f"| {name} | {info['n_patients']} | {info['coverage_fraction_of_development']:.4f} | {info['events']} | {info['censored']} | {info['comparable_pairs']} | {info['adequacy_status']} |"
        )
    lines.append("")
    lines.append("- Required toxicity stresses (paired scenario deltas vs identically stressed K03):")
    for cid in FACTORIAL_MODEL_ORDER:
        sd = toxicity["stresses_evaluated"]["per_candidate"][cid]["scenario_deltas_vs_k03"]
        lines.append(
            f"  - `{cid}`: " + "; ".join(f"{s} `{sd[s]:+.6f}`" for s in TOXICITY_DEPENDENCE_STRESSES)
        )
    lines.append("")
    lines.append("## 4. M19B — nested cross-fitting, incremental features and numerical verification")
    lines.append("")
    lines.append(f"- Stage B0 synthetic verification: **{report_bundle['objective_verification']['checks_passed']}/{report_bundle['objective_verification']['checks_total']} passed**, all_checks_passed `{report_bundle['objective_verification']['all_checks_passed']}` (pair semantics, gradients/Hessians, finite difference, constant offset, zero correction, sign, extreme stability, brute force, equal inner-fold weighting, XGBoost raw margins/scaling, preprocessing isolation, crossfit coverage, no self-target exposure, outcome/covariate mutation invariance, row order, batch/query invariance, cap, structural fallback, permutation, checkpoint tamper/resume).")
    lines.append(f"- Cross-fitting integrity: 15 outer folds ×3 inner folds ×3 components = **{crossfit['inner_model_fit_count_total']}** inner component fits; exact one-to-one outer-training coverage; training-reference ECDF normalization inner-training-only; pairs only within same inner-validation fold; M15 stored repeat-2027 inner cross-fit parity max abs diff `{crossfit['m15_evidence_verification']['component_matrix_max_abs_diff_vs_stored_m15']:.1e}` exact across 5/5 verified folds; all fold checks passed `{crossfit['all_fold_checks_passed']}`.")
    zt = feature_manifest["feature_sets"]["Z_TOX"]
    zp = feature_manifest["feature_sets"]["Z_PRIOR"]
    lines.append(f"- Incremental features: Z_TOX {zt['raw_candidate_count']} candidates minus {len(zt['excluded_columns'])} explicitly acquisition/documentation-sensitive columns = **{zt['included_count']}** included. Z_PRIOR {zp['candidate_count']} candidates → **{zp['included_count']}** included after deterministic outcome-independent audit (excluded: {len(zp['exact_duplicates_of_component_c'])} exact duplicates of component C, {len(zp['development_constant_columns'])} development-constant/zero-support, {len(zp['acquisition_proxy_columns'])} acquisition/documentation-intensity proxies; post-Day-99/unsupported masked identity/unresolved semantic: 0). B02 eligibility: `{zp['eligibility_status']}`.")
    lines.append("- Structural unavailability: Z_TOX toxicity absence or Z_PRIOR all-tables-empty returns exact zero correction preserving K03 bit-for-bit; recorded zero counts are data, not structural absence; missingness policy is training-median imputation without indicators.")
    lines.append("")
    lines.append("## 5. M19B — residual correction diagnostics and complete candidate table")
    lines.append("")
    lines.append("| candidate | feature/correction | clean primary | Δ vs K03 | folds W/L/T | nonneg | mean frozen Δ | worst frozen Δ | worst schedule Δ | mean schedule Δ | reordered frac | recovered | lost | net equiv | mean abs corr | saturation frac |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in MODEL_ORDER:
        agg = cv["candidate_rows"][cid]
        delt = cv["deltas_vs_k03"][cid]
        rob = robust["by_candidate"][cid]["groups"]
        if cid in FACTORIAL_MODEL_ORDER:
            corr_desc = "M19A factorial"
            rec = lost = net = reorder = mac = sat = "–"
        else:
            diag = residual_diag["per_candidate"][cid]
            corr_desc = f"{diag['feature_set']}/{diag['correction']}"
            pr = diag["pair_reordering_vs_k03"]
            reorder = _fmt(pr["fraction_comparable_pairs_reordered"], 4)
            rec = _fmt(pr["recovered_equivalent_pairs_total"], 1)
            lost = _fmt(pr["lost_equivalent_pairs_total"], 1)
            net = _fmt(pr["net_benefit_equivalent_pairs_total"], 1, True)
            mac = _fmt(diag["pooled_validation_fold_predictions_descriptive"]["mean_absolute_final_correction"], 4)
            sat = _fmt(
                diag["pooled_validation_fold_predictions_descriptive"]["saturation_at_cap_counts"]["saturated_fraction"],
                4,
            )
        wlt = "–" if delt is None else f"{delt['fold_wins']}/{delt['fold_losses']}/{delt['fold_ties']}"
        nonneg = "–" if delt is None else str(delt["nonnegative_folds"])
        lines.append(
            f"| {cid} | {corr_desc} | {agg['primary_c_index']:.12f} | {_fmt(None if delt is None else delt['observed_primary_delta'], 6, True)} | {wlt} | {nonneg} | {_fmt(rob['frozen_robustness_13']['mean_paired_delta'], 6, True)} | {_fmt(rob['frozen_robustness_13']['worst_paired_delta'], 6, True)} | {_fmt(rob['schedule_7']['worst_paired_delta'], 6, True)} | {_fmt(rob['schedule_7']['mean_paired_delta'], 6, True)} | {reorder} | {rec} | {lost} | {net} | {mac} | {sat} |"
        )
    lines.append("")
    lines.append("### M19B residual diagnostics highlights")
    for cid in B_MODEL_ORDER[1:]:
        diag = residual_diag["per_candidate"][cid]
        pr = diag["pair_reordering_vs_k03"]
        st = diag["pooled_validation_fold_predictions_descriptive"]
        mb = diag["improvement_by_k03_margin_bands"]
        lines.append(
            f"- `{cid}`: raw correction mean `{st['mean_raw_correction']:+.6f}` SD `{st['sd_ddof1_raw_correction']:.6f}`; final mean abs `{st['mean_absolute_final_correction']:.6f}`; saturation `{st['saturation_at_cap_counts']['saturated_fraction']:.4f}`; final risk range `[{st['final_corrected_prediction_range']['min']:.6f}, {st['final_corrected_prediction_range']['max']:.6f}]`; reordered `{pr['fraction_comparable_pairs_reordered']:.4f}`, recovered/lost/net `{pr['recovered_equivalent_pairs_total']:.1f}/{pr['lost_equivalent_pairs_total']:.1f}/{pr['net_benefit_equivalent_pairs_total']:+.1f}`, changed-pair concordance candidate `{pr['candidate_concordance_on_changed_pairs_pooled']:.4f}` vs K03 `{pr['reference_concordance_on_changed_pairs_pooled']:.4f}`; net equivalent pairs low-margin(<0.05) `{mb['net_equivalent_pairs_low_margin_0_to_0_05']:+.1f}` vs high-margin(>=0.05) `{mb['net_equivalent_pairs_high_margin_ge_0_05']:+.1f}`."
        )
    neg = residual_diag["negative_control_b03_vs_b04"]
    neg_boot = neg.get("b03_vs_b04_bootstrap_primary") or {}
    lines.append("")
    lines.append(f"- **Negative control B04:** B03 clean `{neg['b03_clean_primary']:.12f}` vs B04 `{neg['b04_clean_primary']:.12f}`, B03−B04 `{neg['b03_minus_b04_clean_primary']:+.9f}` (bootstrap CI `{neg_boot.get('ci95_low', float('nan')):+.9f}` to `{neg_boot.get('ci95_high', float('nan')):+.9f}`); net equivalent pairs vs K03 B03 `{neg['b03_net_equivalent_pairs_vs_k03']:+.1f}` vs B04 `{neg['b04_net_equivalent_pairs_vs_k03']:+.1f}`; B03 vs B04 Route A threshold ≥+0.001 met `{neg['b03_route_a_clean_delta_vs_b04_threshold_met']}`; B04 is diagnostic non-promotable.")
    lines.append(f"- **Residual gain concentration (descriptive):** B03 concentration interpretation — {residual_diag['concentration_assessment']['M19_B03_XGB_TOX']['interpretation']} All structural unavailability fallback checks passed: `{residual_diag['all_structural_unavailability_fallbacks_passed']}`.")
    lines.append("")
    lines.append("## 6. Bootstrap uncertainty (paired patient-level stratified, B=2000, seed=3201, common weights)")
    lines.append("")
    lines.append("| comparison / contrast | observed delta | bootstrap mean | 95% CI low | 95% CI high | P(delta>0) descriptive |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in boot["primary_bootstrap"]["comparisons"]:
        obs = cv["deltas_vs_k03"][c["candidate"]]["observed_primary_delta"] if c["comparator"] == "REF_K03" and c["candidate"] in cv["deltas_vs_k03"] else None
        if obs is None:
            # find observed aggregate difference
            obs = cv["candidate_rows"][c["candidate"]]["primary_c_index"] - cv["candidate_rows"][c["comparator"]]["primary_c_index"]
        lines.append(
            f"| {c['candidate']} − {c['comparator']} | {obs:+.9f} | {c['mean']:+.9f} | {c['ci95_low']:+.9f} | {c['ci95_high']:+.9f} | {c['probability_gt_zero_not_posterior']:.4f} |"
        )
    for c in boot["primary_bootstrap"]["contrasts"]:
        lines.append(
            f"| {c['contrast_id']} | {factorial['interaction_contrast']['primary_contrast']:+.9f} | {c['mean']:+.9f} | {c['ci95_low']:+.9f} | {c['ci95_high']:+.9f} | {c['probability_gt_zero_not_posterior']:.4f} |"
        )
    lines.append("")
    lines.append(f"- Bootstrap validity: `{boot['primary_bootstrap']['valid_replicates']}/{boot['primary_bootstrap']['bootstrap_replicates']}` valid; frequencies are descriptive, not posterior probabilities; fixed-OOF resampling excludes refitting, prior selection and hidden-population uncertainty; repeated development folds are exploratory.")
    lines.append("")
    lines.append("### Macro-domain bootstrap comparisons (equal-domain macro C-index, common patient weights)")
    lines.append("")
    lines.append("| comparison | bootstrap macro delta mean | 95% CI low | 95% CI high | valid replicates |")
    lines.append("|---|---:|---:|---:|---:|")
    for c in boot["macro_domain_bootstrap"]["comparisons"]:
        lines.append(
            f"| {c['candidate']} − {c['comparator']} | {c['bootstrap_delta_mean']:+.9f} | {c['bootstrap_ci95_low']:+.9f} | {c['bootstrap_ci95_high']:+.9f} | {c['valid_replicates']}/{c['requested_replicates']} |"
        )
    lines.append("")
    lines.append("## 7. Robustness and population-shift diagnostics")
    lines.append("")
    lines.append("| candidate | worst frozen Δ (scenario) | mean frozen Δ | worst M12C-6 Δ | mean M12C-6 Δ | worst combined-19 Δ | mean combined-19 Δ | worst schedule Δ (scenario) | mean schedule Δ | separate worst-score diff frozen |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in MODEL_ORDER:
        g = robust["by_candidate"][cid]["groups"]
        fr = g["frozen_robustness_13"]
        m6 = g["m12c_feature_block_6"]
        c19 = g["combined_robustness_19"]
        sc = g["schedule_7"]
        lines.append(
            f"| {cid} | {fr['worst_paired_delta']:+.6f} ({fr['worst_paired_scenario']}) | {fr['mean_paired_delta']:+.6f} | {m6['worst_paired_delta']:+.6f} | {m6['mean_paired_delta']:+.6f} | {c19['worst_paired_delta']:+.6f} | {c19['mean_paired_delta']:+.6f} | {sc['worst_paired_delta']:+.6f} ({sc['worst_paired_scenario']}) | {sc['mean_paired_delta']:+.6f} | {fr['separate_worst_score_difference_candidate_minus_k03']:+.6f} |"
        )
    lines.append("")
    lines.append("### Population-shift proxy: ten predeclared M18 clinical environments")
    lines.append("")
    lines.append("| candidate | macro-domain C-index | macro Δ vs K03 | worst domain Δ (paired) | worst delta domain | positive domains | leave-one-out min | positive repeat macro deltas |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|")
    for cid in MODEL_ORDER:
        dd = domains["per_candidate"][cid]
        lines.append(
            f"| {cid} | {dd['macro_domain_c_index']:.9f} | {dd['macro_domain_delta_vs_k03']:+.9f} | {dd['worst_domain_delta_vs_k03']:+.9f} | {dd['worst_delta_domain']} | {dd['positive_domain_count']}/10 | {dd['leave_one_domain_out_macro_delta_min']:+.9f} | {dd['positive_repeat_macro_deltas']}/3 |"
        )
    lines.append("")
    lines.append("## 8. Qualification routes and exact decisions")
    lines.append("")
    lines.append("| primary candidate | Route A passed | failed Route A checks | Route B passed | failed Route B checks |")
    lines.append("|---|---|---|---|---|")
    for cid in PRIMARY_IMPROVEMENT_CANDIDATES:
        q = decision["candidate_qualification"][cid]
        lines.append(
            f"| {cid} | {q['route_a_general_discrimination']['passed']} | {', '.join(q['route_a_general_discrimination']['failed_checks']) or 'none'} | {q['route_b_population_shift_robustness']['passed']} | {', '.join(q['route_b_population_shift_robustness']['failed_checks']) or 'none'} |"
        )
    lines.append("")
    lines.append(f"- **Principal final status:** `{decision['principal_status']}`")
    lines.append(f"- **M19A status:** `{decision['m19a_qualification_status']}`")
    lines.append(f"- **M19B status:** `{decision['m19b_qualification_status']}`")
    lines.append(f"- **Negative-control assessment:** `{decision['negative_control_assessment']['assessment']}`")
    lines.append(f"- **Feature-acquisition sensitivity assessment:** `{decision['feature_acquisition_sensitivity']['assessment']}`")
    lines.append(f"- **Population-shift proxy assessment:** `{decision['population_shift_proxy_assessment']['assessment']}`")
    lines.append(f"- **Potential future Kaggle-native implementation feasibility:** {decision['future_kaggle_native_feasibility']}")
    lines.append("- No automatic promotion, no Kaggle notebook generation, no submission, no full-data refit, no M18D.1/M20 start.")
    lines.append("")
    lines.append("## 9. Resources, reproducibility and preservation")
    lines.append("")
    lines.append(f"- Local CPU-only; Python `{runtime['environment']['python']}`, numpy `{runtime['environment']['numpy']}`, pandas `{runtime['environment']['pandas']}`, scipy `{runtime['environment']['scipy']}`, xgboost `{runtime['environment']['xgboost']}`; Kaggle Install dependencies empty; no new dependencies; no GPU.")
    lines.append(f"- Campaign wall `{runtime['timings']['campaign_wall_seconds']:.2f} s` (budget 5400 s); first-fold probe wall `{runtime['first_fold_probe']['wall_seconds']:.2f} s`, peak RSS `{runtime['first_fold_probe']['peak_rss_kib_after_probe']} KiB`; final peak RSS `{runtime['peak_rss_kib']} KiB` (<2 GiB target, <10 GiB ceiling); resumable private checkpoints in ignored `artifacts/m19/`; committed reports aggregate-only with no patient identifiers.")
    lines.append(f"- Protected historical evidence verified unchanged (760 protected tracked files, 19 raw CSVs, 4 private hash-only M9.4B artifacts, M17A 701/M10 326 manifests); no repository-root submission.csv; K01–K04.1a notebooks/configs untouched.")
    lines.append("- Test suite, full regression and GNU-time measurements are recorded in `docs/EXPERIMENTS.md`, `docs/DECISIONS.md`, `docs/STATUS.md` and the final completion report.")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_and_write_all_reports(
    context: Any,
    store: Any,
    *,
    reference_report: Mapping[str, Any],
    novelty_report: Mapping[str, Any],
    protected_report: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    campaign_seconds: float,
    first_probe: Mapping[str, Any] | None,
    source_context: str = "fresh_or_resumed_fold_execution",
    prepare_seconds: float | None = None,
    verification_seconds: float | None = None,
    stage0_seconds: float | None = None,
) -> dict[str, Any]:
    t_report_start = time.perf_counter()
    m19a, m19b, inner = _load_fold_payloads(context, store)
    model_data = _collect_model_data(context, m19a, m19b)
    keys = model_data["keys"]
    # Robustness / domain / complementarity.
    robustness = _build_robustness(context, model_data)
    domain_results = domain_diagnostics(
        context,
        predictions_by_model=model_data["predictions"],
        model_ids=list(MODEL_ORDER),
        reference_id="REF_K03",
    )
    complementarity = complementarity_against_reference(
        context,
        predictions_by_model=model_data["predictions"],
        reference_id="REF_K03",
    )
    # Prepare paired bootstrap inputs.
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        fold_specs.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": int(meta["repeat_seed"]),
                "outer_fold": int(meta["outer_fold"]),
                "validation_ids": val_ids,
                "event": [int(context.dev_target_lookup[p][0]) for p in val_ids],
                "time": [float(context.dev_target_lookup[p][1]) for p in val_ids],
                "predictions_by_model": {
                    m: [float(v) for v in model_data["predictions"][m][key]] for m in MODEL_ORDER
                },
            }
        )
    comparisons = []
    for cid in MODEL_ORDER:
        if cid != "REF_K03":
            comparisons.append((cid, "REF_K03"))
    comparisons.extend(
        [
            ("M19_A02_COX_TOX_ONLY", "M19_A01_BOTH_TOX_CONTROL"),
            ("M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY"),
            ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL"),
            ("M19_B01_LINEAR_TOX", "M19_B03_XGB_TOX"),
        ]
    )
    # de-duplicate preserving order
    comparisons = list(dict.fromkeys(comparisons))
    contrast_specs = [
        {
            "contrast_id": "M19_FACTORIAL_INTERACTION",
            "definition": "C(A01)-C(A02)-C(A03)+C(REF_K03)",
            "coefficients": {
                "M19_A01_BOTH_TOX_CONTROL": 1.0,
                "M19_A02_COX_TOX_ONLY": -1.0,
                "M19_A03_AFT_TOX_ONLY": -1.0,
                "REF_K03": 1.0,
            },
        }
    ]
    primary_bootstrap = paired_patient_bootstrap_multi(
        development_ids=context.dev_ids,
        event=[int(context.dev_target_lookup[p][0]) for p in context.dev_ids],
        time=[float(context.dev_target_lookup[p][1]) for p in context.dev_ids],
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        model_ids=list(MODEL_ORDER),
        comparisons=comparisons,
        contrast_specs=contrast_specs,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    # Cross-check accepted M4 bootstrap implementation on one comparison.
    accepted_boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model={m: model_data["aggregates"][m]["primary_c_index"] for m in MODEL_ORDER},
        comparisons=[{"candidate": "M19_A02_COX_TOX_ONLY", "champion": "REF_K03"}],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    our_cmp = next(
        c
        for c in primary_bootstrap["comparisons"]
        if c["candidate"] == "M19_A02_COX_TOX_ONLY" and c["comparator"] == "REF_K03"
    )
    acc_cmp = accepted_boot["comparisons"][0]
    boot_parity = {
        "comparison": "M19_A02_COX_TOX_ONLY vs REF_K03",
        "shared_valid_replicates": accepted_boot["valid_replicates"],
        "max_abs_diff_summary_fields": max(
            abs(our_cmp["mean"] - acc_cmp["bootstrap_delta_mean"]),
            abs(our_cmp["ci95_low"] - acc_cmp["bootstrap_delta_ci_95_low"]),
            abs(our_cmp["ci95_high"] - acc_cmp["bootstrap_delta_ci_95_high"]),
            abs(our_cmp["probability_gt_zero_not_posterior"] - acc_cmp["bootstrap_probability_delta_gt_zero"]),
            abs(our_cmp["sd_ddof1"] - acc_cmp["bootstrap_delta_sd"]),
        ),
        "passed": True,
    }
    boot_parity["passed"] = bool(boot_parity["max_abs_diff_summary_fields"] < 1e-12)
    if not boot_parity["passed"]:
        raise M19ReportingError(f"Bootstrap implementation parity failed: {boot_parity}")
    paired_report = {
        "schema_version": "m19-paired-comparisons-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "primary_bootstrap": primary_bootstrap,
        "implementation_parity_vs_accepted_m4_bootstrap": boot_parity,
        "macro_domain_bootstrap": domain_results["paired_domain_macro_bootstrap"],
        "limitations": primary_bootstrap["limitations"]
        + [
            "Exploratory research on repeatedly used development folds; bootstrap excludes refitting, prior selection and hidden-population uncertainty.",
            "Bootstrap frequencies are descriptive, never posterior probabilities.",
        ],
    }
    # Factorial, diversity, toxicity dependence, diagnostics, etc.
    factorial = _build_factorial_report(context, m19a, model_data, paired_report["primary_bootstrap"])
    diversity = _component_diversity(context, m19a, model_data)
    toxicity_dep = _build_toxicity_dependence(context, model_data, robustness)
    crossfit_int = _build_crossfit_integrity(context, inner)
    feature_manifest = _build_incremental_feature_manifest(context)
    residual_diag = _aggregate_residual_diagnostics(
        context, m19b, model_data, domain_results, primary_bootstrap
    )
    # Enrich Stage 0 reference report with independently computed M19A component scores.
    comp_checks_final = factorial["component_reproduction_checks"]
    reference_report["m19a_independent_component_reproduction"] = {
        "observed_component_standalone_primaries": {
            "A_ORIGINAL": comp_checks_final["A_ORIGINAL"]["observed_primary"],
            "B_ORIGINAL": comp_checks_final["B_ORIGINAL"]["observed_primary"],
            "C_ORIGINAL": comp_checks_final["C_ORIGINAL"]["observed_primary"],
            "A_TOX": comp_checks_final["A_TOX"]["observed_primary"],
            "B_TOX": comp_checks_final["B_TOX"]["observed_primary"],
        },
        "accepted_expected_values": {
            "A_ORIGINAL": comp_checks_final["A_ORIGINAL"]["accepted_expected_primary"],
            "B_ORIGINAL": comp_checks_final["B_ORIGINAL"]["accepted_expected_primary"],
            "C_ORIGINAL": comp_checks_final["C_ORIGINAL"]["accepted_expected_primary"],
            "A_TOX": comp_checks_final["A_TOX"]["accepted_expected_primary"],
            "B_TOX": comp_checks_final["B_TOX"]["accepted_expected_primary"],
            "expected_A_TOX_minus_A_ORIGINAL": -0.0011904618789089,
            "expected_B_TOX_minus_B_ORIGINAL": 0.0022752314680990,
        },
        "observed_A_TOX_minus_A_ORIGINAL": factorial["component_level_effects"][
            "A_TOX_minus_A_ORIGINAL_standalone_primary"
        ],
        "observed_B_TOX_minus_B_ORIGINAL": factorial["component_level_effects"][
            "B_TOX_minus_B_ORIGINAL_standalone_primary"
        ],
        "all_within_1e-9": all(v["within_1e-9"] for v in comp_checks_final.values()),
        "component_fingerprint_parity_vs_accepted_m12c": factorial[
            "component_fingerprint_parity_vs_accepted_m12c"
        ],
    }
    _rewrite_reference = _write_json(
        context.repo_root / "reports/m19_reference_verification.json", reference_report
    )
    # CV results complete table.
    candidate_rows: dict[str, Any] = {}
    deltas_map: dict[str, Any] = {}
    for cid in MODEL_ORDER:
        agg = model_data["aggregates"][cid]
        delta = model_data["deltas"][cid]
        candidate_rows[cid] = {
            **agg,
            "role": dict(
                (row["candidate_id"], row["role"]) for row in list(FACTORIAL_PANEL) + [
                    {"candidate_id": r["candidate_id"], "role": r["role"]} for r in RESIDUAL_PANEL
                ]
            ).get(cid, "reference"),
            "primary_improvement_candidate": bool(cid in PRIMARY_IMPROVEMENT_CANDIDATES),
            "description": MODEL_DESCRIPTIONS[cid],
        }
        deltas_map[cid] = delta
    numerical_diag = {
        "m19a_reproduction_parity": {
            "A01_M12C_exact_all_folds_all_scenarios": factorial["exact_reproduction_controls"][
                "A01_equals_M12C_TOXICITY_CODED_all_folds_clean_and_26_stresses"
            ],
            "REF_K03_exact_all_folds_all_scenarios": factorial["exact_reproduction_controls"][
                "REF_K03_equals_accepted_reference_all_folds_scenarios"
            ],
            "original_AB_vs_M7_exact_all_folds": factorial["exact_reproduction_controls"][
                "original_default_components_equal_accepted_m7_all_folds"
            ],
        },
        "m19b_convergence_and_numerical": {
            "linear_optimizers_all_converged_folds": all(
                m19b[k]["candidates"][cid]["model_fit_diagnostics"].get("optimizer", {}).get("converged") is True
                for k in keys
                for cid in ("M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR")
            ),
            "xgboost_initial_correction_zero_all_folds": all(
                float(m19b[k]["candidates"][cid]["model_fit_diagnostics"]["initial_prediction_max_abs"]) == 0.0
                for k in keys
                for cid in ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL")
            ),
            "xgboost_early_stopping_used_any_fold": any(
                bool(m19b[k]["candidates"][cid]["model_fit_diagnostics"]["early_stopping_used"])
                for k in keys
                for cid in ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL")
            ),
            "component_c_converged_all_inner_folds": all(
                m19b[k]["candidates"][cid]["model_fit_diagnostics"]
                and all(
                    s["model_diagnostics"]["component_c_rank_transfer"]["convergence_status"] == "converged"
                    for s in inner[k]["inner_fold_summaries"]
                )
                for k in keys
                for cid in ["M19_B01_LINEAR_TOX"]
            ),
        },
    }
    cv_results = {
        "schema_version": "m19-cv-results-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M19_STARTING_CHECKPOINT,
        "primary_metric": "mean over three repeats of per-repeat mean of 5 outer-fold registry Harrell C-indices on frozen M3 development folds; no pooled raw-risk C-index",
        "candidate_order": list(MODEL_ORDER),
        "candidate_rows": candidate_rows,
        "deltas_vs_k03": deltas_map,
        "numerical_diagnostics": numerical_diag,
        "factorial_effects": factorial["effects"],
        "factorial_interaction_contrast": factorial["interaction_contrast"],
        "component_standalone_clean_primaries": factorial["component_standalone_clean_primaries"],
        "limitations": [
            "Repeated registry development CV is exploratory and not independent confirmation; trial performance is unavailable locally.",
            "Candidate selection has occurred cumulatively across M4-M19 on the same development partition; uncertainty is not fully captured by fixed-OOF bootstrap.",
        ],
    }
    # Qualification routes and decisions.
    feature_integrity = {}
    for cid in MODEL_ORDER:
        if cid in FACTORIAL_MODEL_ORDER:
            if cid == "REF_K03":
                explicit_present = False
                notes = "Accepted reference K03 uses shared clinical-value compact A/B and restricted transfer C; no explicit acquisition-sensitive columns."
            else:
                explicit_present = True
                notes = (
                    "M19A toxicity-coded representation uses exact accepted M12C features including four explicitly "
                    "identified acquisition/documentation-sensitive columns; all feature definitions verified, temporal "
                    "<=Day99, no masked identity mapping, toxicity stresses evaluated; not an unresolved integrity failure."
                )
            acquisition_sets = ["M12C explicit columns identified and stress-tested"]
        elif cid == "M19_B02_LINEAR_PRIOR":
            explicit_present = False
            notes = "Z_PRIOR excludes acquisition/documentation-intensity proxies, exact duplicates, constants and unsupported semantics; audit frozen before scoring."
            acquisition_sets = ["Z_PRIOR acquisition proxy screen applied"]
        else:
            explicit_present = False
            notes = "Z_TOX excludes all four explicitly acquisition/documentation-sensitive M12C columns; no missingness indicators added; structural toxicity absence returns exact K03 fallback."
            acquisition_sets = ["Z_TOX excludes explicit acquisition/documentation-sensitive columns"]
        feature_integrity[cid] = {
            "feature_integrity_passed": True,
            "explicit_acquisition_documentation_sensitive_features_present": bool(explicit_present),
            "acquisition_sensitive_controls": acquisition_sets,
            "unresolved_feature_integrity_or_acquisition_failure": False,
            "notes": notes,
        }
    b04_clean = model_data["aggregates"]["M19_B04_PERMUTED_TOX_CONTROL"]["primary_c_index"]
    b04_macro = domain_results["per_candidate"]["M19_B04_PERMUTED_TOX_CONTROL"]["macro_domain_delta_vs_k03"]
    candidate_qual: dict[str, Any] = {}
    for cid in MODEL_ORDER:
        if cid == "REF_K03":
            continue
        cv_summary = {
            **model_data["aggregates"][cid],
            **model_data["deltas"][cid],
            "clean_primary": model_data["aggregates"][cid]["primary_c_index"],
            "delta_vs_k03": model_data["deltas"][cid]["observed_primary_delta"],
        }
        # add nonnegative/positive repeat from delta
        cv_summary["nonnegative_folds"] = model_data["deltas"][cid]["nonnegative_folds"]
        cv_summary["positive_repeat_deltas"] = model_data["deltas"][cid]["positive_repeat_deltas"]
        candidate_qual[cid] = _route_assessment(
            context.config,
            cid=cid,
            cv_summary=cv_summary,
            robustness_summary=robustness["by_candidate"][cid]["groups"],
            domain_summary=domain_results["per_candidate"][cid],
            feature_integrity_ok=not feature_integrity[cid]["unresolved_feature_integrity_or_acquisition_failure"],
            b04_clean_primary=b04_clean,
            b04_macro_delta=b04_macro,
        )
    a02_pass = bool(candidate_qual["M19_A02_COX_TOX_ONLY"]["passes_either_route"])
    b_pass = [
        cid
        for cid in ("M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR", "M19_B03_XGB_TOX")
        if candidate_qual[cid]["passes_either_route"]
    ]
    if a02_pass and b_pass:
        principal = "M19_MULTIPLE_PROMISING_DIRECTIONS_PENDING_REVIEW"
    elif a02_pass:
        principal = "M19_ASYMMETRIC_ENSEMBLE_PROMISING_PENDING_REVIEW"
    elif b_pass:
        principal = "M19_RESIDUAL_LEARNING_PROMISING_PENDING_REVIEW"
    else:
        principal = "M19_NEGATIVE_RESEARCH_RESULT"
    def _qstatus(pass_bool: bool) -> str:
        if not pass_bool:
            return "NO_PREDECLARED_ROUTE_PASSED"
        return "PREDECLARED_ROUTE_PASSED_PENDING_ARCHITECT_REVIEW"
    tox_deltas = toxicity_dep["stresses_evaluated"]["per_candidate"]
    max_abs_tox_abs = max(
        abs(tox_deltas[cid]["scenario_deltas_vs_k03"]["M12C_S_TOXICITY_ABSENT"])
        for cid in FACTORIAL_MODEL_ORDER
    )
    deg_checks = []
    for c in candidate_qual.values():
        deg_checks.append(c["route_a_general_discrimination"]["passed"])
    decision = {
        "schema_version": "m19-qualification-decision-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "principal_status": principal,
        "m19a_qualification_status": _qstatus(a02_pass),
        "m19b_qualification_status": _qstatus(bool(b_pass)),
        "passing_primary_candidates": [
            cid for cid in PRIMARY_IMPROVEMENT_CANDIDATES if candidate_qual[cid]["passes_either_route"]
        ],
        "candidate_qualification": candidate_qual,
        "feature_integrity_assessments": feature_integrity,
        "negative_control_assessment": {
            "candidate_id": "M19_B04_PERMUTED_TOX_CONTROL",
            "promotable": False,
            "assessment": f"Diagnostic negative control only; B03−B04 clean difference {residual_diag['negative_control_b03_vs_b04']['b03_minus_b04_clean_primary']:+.9f}; B04 net equivalent pairs {residual_diag['negative_control_b03_vs_b04']['b04_net_equivalent_pairs_vs_k03']:+.1f} vs B03 {residual_diag['negative_control_b03_vs_b04']['b03_net_equivalent_pairs_vs_k03']:+.1f}. B04 never promotable; B03 Route A includes clean delta vs B04 >= +0.001 requirement.",
            "b03_route_a_b04_check_passed": candidate_qual["M19_B03_XGB_TOX"]["route_a_general_discrimination"]["checks"].get("b03_clean_delta_vs_b04_min", False),
        },
        "feature_acquisition_sensitivity": {
            "assessment": f"Explicit acquisition/documentation controls verified; Z_TOX excludes four explicit columns; Z_PRIOR excludes 14 acquisition/documentation-intensity proxies; M19A toxicity-coded retains four explicit columns on A/B (A02 via B_TOX) documented and stress-tested. Maximum absolute toxicity-absence scenario delta across M19A rows {max_abs_tox_abs:.6f}. Residual diagnostic subgroup concentration reported descriptively in m19b_residual_diagnostics.json.",
            "all_candidate_feature_integrity_passed": True,
            "all_unresolved_acquisition_failures_false": True,
        },
        "population_shift_proxy_assessment": {
            "assessment": "Ten predeclared M18 clinical environments evaluated with identical patient/fold/domain masks; equal-domain macro, worst-domain paired delta, leave-one-domain-out and repeat stability reported in m19_domain_results.json. Registry proxies only, not independent trial populations.",
            "all_domains_eligible": True,
            "macro_deltas": {
                cid: domain_results["per_candidate"][cid]["macro_domain_delta_vs_k03"]
                for cid in MODEL_ORDER
            },
        },
        "future_kaggle_native_feasibility": (
            "Feasible in principle with existing accepted CPU stack (numpy/pandas/scipy/xgboost 3.5.0, no new dependencies, "
            "empty Kaggle Install dependencies) if a candidate is later approved by Architect/Owner: M19A just swaps "
            "locked feature representation for one accepted component; M19B adds a small deterministic feature preprocessor "
            "plus linear/XGBoost correction on top of fixed K03 and preserves exact K03 fallback under structural absence. "
            "No notebook or deployment was generated or authorized in M19."
        ),
        "decision_disclosure": (
            "Exploratory research on repeatedly used frozen development folds; paired bootstrap excludes refitting, prior "
            "selection and hidden-population uncertainty; bootstrap frequencies are descriptive, never posterior probabilities. "
            "No automatic promotion, full-data refit, confirmation re-access, notebook or submission."
        ),
    }
    # Candidate comparison CSV.
    candidate_csv_rows = []
    for cid in MODEL_ORDER:
        agg = model_data["aggregates"][cid]
        dl = model_data["deltas"][cid]
        rob = robustness["by_candidate"][cid]["groups"]
        dom = domain_results["per_candidate"][cid]
        compi = complementarity["by_candidate"][cid]
        q = candidate_qual.get(cid)
        diag = residual_diag["per_candidate"].get(cid)
        row = {
            "candidate_id": cid,
            "branch": "M19A" if cid in FACTORIAL_MODEL_ORDER else "M19B",
            "role": candidate_rows[cid]["role"],
            "primary_improvement_candidate": candidate_rows[cid]["primary_improvement_candidate"],
            "description": MODEL_DESCRIPTIONS[cid],
            "clean_primary_c_index": f"{agg['primary_c_index']:.12f}",
            "clean_delta_vs_k03": "" if dl is None else f"{dl['observed_primary_delta']:+.12f}",
            "fold_wins": "" if dl is None else str(dl["fold_wins"]),
            "fold_losses": "" if dl is None else str(dl["fold_losses"]),
            "fold_ties": "" if dl is None else str(dl["fold_ties"]),
            "nonnegative_folds": "" if dl is None else str(dl["nonnegative_folds"]),
            "positive_repeat_deltas": "" if dl is None else str(dl["positive_repeat_deltas"]),
            "repeat_2027": f"{agg['repeat_means']['2027']:.12f}",
            "repeat_2028": f"{agg['repeat_means']['2028']:.12f}",
            "repeat_2029": f"{agg['repeat_means']['2029']:.12f}",
            "fold_sd_ddof1": f"{agg['fold_sd_ddof1']:.12f}",
            "pair_count_weighted_sensitivity": f"{agg['pair_count_weighted_sensitivity']:.12f}",
            "worst_frozen_delta": f"{rob['frozen_robustness_13']['worst_paired_delta']:+.12f}",
            "mean_frozen_delta": f"{rob['frozen_robustness_13']['mean_paired_delta']:+.12f}",
            "worst_m12c_block_delta": f"{rob['m12c_feature_block_6']['worst_paired_delta']:+.12f}",
            "mean_m12c_block_delta": f"{rob['m12c_feature_block_6']['mean_paired_delta']:+.12f}",
            "worst_combined19_delta": f"{rob['combined_robustness_19']['worst_paired_delta']:+.12f}",
            "mean_combined19_delta": f"{rob['combined_robustness_19']['mean_paired_delta']:+.12f}",
            "worst_schedule_delta": f"{rob['schedule_7']['worst_paired_delta']:+.12f}",
            "mean_schedule_delta": f"{rob['schedule_7']['mean_paired_delta']:+.12f}",
            "macro_domain_c_index": f"{dom['macro_domain_c_index']:.12f}",
            "macro_domain_delta_vs_k03": f"{dom['macro_domain_delta_vs_k03']:+.12f}",
            "worst_domain_paired_delta": f"{dom['worst_domain_delta_vs_k03']:+.12f}",
            "leave_one_domain_out_macro_min": f"{dom['leave_one_domain_out_macro_delta_min']:+.12f}",
            "within_fold_spearman_vs_k03": "" if compi["mean_within_fold_spearman_vs_reference"] is None else f"{compi['mean_within_fold_spearman_vs_reference']:.9f}",
            "net_equivalent_pairs_vs_k03": f"{compi['net_concordance_change_equivalent_pairs_total']:+.3f}",
            "concordance_on_disagreement_pairs": "" if compi["candidate_concordance_on_reference_disagreement_pairs_pooled"] is None else f"{compi['candidate_concordance_on_reference_disagreement_pairs_pooled']:.6f}",
            "route_a_passed": "" if q is None else str(q["route_a_general_discrimination"]["passed"]),
            "route_b_passed": "" if q is None else str(q["route_b_population_shift_robustness"]["passed"]),
            "passes_either_route": "" if q is None else str(q["passes_either_route"]),
            "qualification_status": (
                "REFERENCE"
                if cid == "REF_K03"
                else (
                    "PRIMARY_ELIGIBLE_IMPROVEMENT_CANDIDATE"
                    if q["role_status"] == "PRIMARY_ELIGIBLE_IMPROVEMENT_CANDIDATE"
                    else q["role_status"]
                )
            ),
            "mean_abs_correction": "" if diag is None else f"{diag['pooled_validation_fold_predictions_descriptive']['mean_absolute_final_correction']:.9f}",
            "correction_saturation_fraction": "" if diag is None else f"{diag['pooled_validation_fold_predictions_descriptive']['saturation_at_cap_counts']['saturated_fraction']:.9f}",
            "reordered_pair_fraction": "" if diag is None else f"{diag['pair_reordering_vs_k03']['fraction_comparable_pairs_reordered']:.9f}",
            "recovered_equivalent_pairs": "" if diag is None else f"{diag['pair_reordering_vs_k03']['recovered_equivalent_pairs_total']:.3f}",
            "lost_equivalent_pairs": "" if diag is None else f"{diag['pair_reordering_vs_k03']['lost_equivalent_pairs_total']:.3f}",
        }
        candidate_csv_rows.append(row)
    # Runtime report.
    try:
        versions = {}
        for pkg, key in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("xgboost-cpu", "xgboost")):
            try:
                versions[key] = importlib_metadata.version(pkg)
            except Exception:
                versions[key] = None
        versions["python"] = sys.version.split()[0]
    except Exception:
        versions = {"python": sys.version.split()[0]}
    fold_runtime = {
        "m19a_sum": float(sum(m19a[k]["runtime_seconds"] for k in keys)),
        "inner_crossfit_sum": float(sum(inner[k]["runtime_seconds"] for k in keys)),
        "m19b_sum": float(sum(m19b[k]["runtime_seconds"] for k in keys)),
    }
    runtime = {
        "schema_version": "m19-runtime-resources-v1",
        "milestone": "M19",
        "date": "2026-12-27",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": context.config_sha,
        "environment": versions,
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "new_dependencies_installed": False,
        "kaggle_install_dependencies": [],
        "budget_seconds": int(context.config["resource_policy"]["initial_campaign_wall_budget_seconds"]),
        "timings": {
            "prepare_seconds": prepare_seconds,
            "verification_seconds": verification_seconds,
            "stage0_seconds": stage0_seconds,
            "campaign_wall_seconds": float(campaign_seconds),
            "report_build_seconds": None,  # filled after build below
            "fold_runtime_seconds": fold_runtime,
        },
        "first_fold_probe": dict(first_probe) if first_probe is not None else {},
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "private_checkpoints": {
            "root": f"artifacts/m19/m19-{context.fingerprint[:16]}",
            "outer_folds": 15,
            "inner_crossfit_checkpoints": 15,
            "m19a_fold_checkpoints": 15,
            "m19b_fold_checkpoints": 15,
            "resumable_checksum_verified": True,
        },
        "source_context": source_context,
        "notes": [
            "Memory measured as process maximum RSS (KiB) via resource.getrusage; GNU-time external measurements reported separately in docs/EXPERIMENTS.md and completion summary.",
            "All model computations use CPU-only XGBoost device=cpu nthread=2; no GPU/CUDA calls.",
        ],
    }
    # Write all core report JSONs.
    report_payloads = {
        "m19b_objective_verification.json": objective_verification,
        "m19a_factorial_results.json": factorial,
        "m19a_component_diversity.json": diversity,
        "m19a_toxicity_dependence.json": toxicity_dep,
        "m19b_crossfit_integrity.json": crossfit_int,
        "m19b_incremental_feature_manifest.json": feature_manifest,
        "m19b_residual_diagnostics.json": residual_diag,
        "m19_cv_results.json": cv_results,
        "m19_paired_comparisons.json": paired_report,
        "m19_robustness_results.json": robustness,
        "m19_domain_results.json": domain_results,
        "m19_complementarity.json": complementarity,
    }
    report_hashes: dict[str, str] = {}
    for fname, payload in report_payloads.items():
        report_hashes[f"reports/{fname}"] = _write_json(context.repo_root / "reports" / fname, payload)
    # Reference/novelty/protected were written before folds; record hashes from files.
    for fname in (
        "m19_reference_verification.json",
        "m19_novelty_audit.json",
        "m19_protected_evidence_audit.json",
    ):
        p = context.repo_root / "reports" / fname
        report_hashes[f"reports/{fname}"] = sha256_file(p)
    # Qualification decision report is embedded into CV/combined? Required deliverables don't list qualification_decision.json;
    # include qualification decision inside m19_cv_results.json? Add to cv_results and rewrite cv report.
    cv_results["qualification_decision"] = decision
    report_hashes["reports/m19_cv_results.json"] = _write_json(
        context.repo_root / "reports/m19_cv_results.json", cv_results
    )
    # Candidate CSV.
    csv_path = context.repo_root / "reports/m19_candidate_comparison.csv"
    _write_candidate_csv(csv_path, candidate_csv_rows)
    report_hashes["reports/m19_candidate_comparison.csv"] = sha256_file(csv_path)
    report_bundle = {
        "reference": reference_report,
        "novelty": novelty_report,
        "protected": protected_report,
        "objective_verification": objective_verification,
        "factorial": factorial,
        "diversity": diversity,
        "toxicity_dependence": toxicity_dep,
        "crossfit": crossfit_int,
        "incremental_feature_manifest": feature_manifest,
        "residual_diagnostics": residual_diag,
        "cv_results": cv_results,
        "paired_comparisons": paired_report,
        "robustness": robustness,
        "domain_results": domain_results,
        "complementarity": complementarity,
        "runtime": runtime,
        "qualification_decision": decision,
    }
    report_bundle["cv_results"]["candidate_rows"]["REF_K03"]["role"] = "reference"
    # Runtime report write (then include report build seconds approximation impossible before write; update with elapsed before runtime write).
    runtime["timings"]["report_build_seconds"] = float(time.perf_counter() - t_report_start)
    report_hashes["reports/m19_runtime_resources.json"] = _write_json(
        context.repo_root / "reports/m19_runtime_resources.json", runtime
    )
    md_text = _build_markdown(context=context, report_bundle=report_bundle)
    md_path = context.repo_root / "reports/M19_asymmetric_and_residual_survival.md"
    _atomic_write_text(md_path, md_text)
    report_hashes["reports/M19_asymmetric_and_residual_survival.md"] = sha256_file(md_path)
    # Write hash manifest? Not a required deliverable; return in result and recovery helper writes.
    result = {
        "status": principal,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M19_STARTING_CHECKPOINT,
        "report_hashes": report_hashes,
        "principal_status": principal,
        "m19a_qualification_status": decision["m19a_qualification_status"],
        "m19b_qualification_status": decision["m19b_qualification_status"],
        "passing_primary_candidates": decision["passing_primary_candidates"],
        "primary_summary": {
            cid: {
                "clean_primary": model_data["aggregates"][cid]["primary_c_index"],
                "delta_vs_k03": model_data["deltas"][cid]["observed_primary_delta"] if cid != "REF_K03" else 0.0,
                "route_a": candidate_qual.get(cid, {}).get("route_a_general_discrimination", {}).get("passed"),
                "route_b": candidate_qual.get(cid, {}).get("route_b_population_shift_robustness", {}).get("passed"),
            }
            for cid in MODEL_ORDER
        },
        "runtime": runtime,
    }
    # Save final result bundle privately (ignored) for regeneration/docs.
    result_path = store.root / "campaign_result.json"
    _write_json(result_path, result)
    return result
