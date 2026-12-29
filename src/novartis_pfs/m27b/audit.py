"""Outcome-independent ECOG novelty and support audits for M27B."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from novartis_pfs.features.m8c4_temporal import (
    ECOG_HARMONIZED_COLUMNS, WINDOW_DEFINITIONS, build_ecog_harmonized_features,
)

from .config import M27B_CONFIG_FILE_SHA256, STRESS_LEVELS, compact_canonical_json, sha256_text
from .ecog import (
    build_arm_raw_values, build_contrast_frame, ecog_availability_summary,
    parse_valid_patient_days, select_two_window_points,
)
from .reference import M27BContext


def _safe_corr(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
    both = np.isfinite(a) & np.isfinite(b)
    n = int(both.sum())
    if n < 3:
        return None, None
    aa, bb = a[both], b[both]
    if np.std(aa) <= 0.0 or np.std(bb) <= 0.0:
        return None, None
    try:
        p = float(pearsonr(aa, bb).statistic)
        if not np.isfinite(p):
            p = None
    except Exception:
        p = None
    try:
        s = float(spearmanr(aa, bb).statistic)
        if not np.isfinite(s):
            s = None
    except Exception:
        s = None
    return p, s


def _compare_vectors(a: np.ndarray, b: np.ndarray, name_b: str) -> dict[str, Any]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    fa = np.isfinite(aa)
    fb = np.isfinite(bb)
    both = fa & fb
    n_both = int(both.sum())
    union = int((fa | fb).sum())
    p, s = _safe_corr(aa, bb)
    out: dict[str, Any] = {
        "comparator_feature": name_b,
        "n_total": int(len(aa)),
        "n_a_available": int(fa.sum()),
        "n_b_available": int(fb.sum()),
        "both_available_count": n_both,
        "availability_overlap_fraction_of_a": float(n_both / fa.sum()) if fa.sum() else None,
        "availability_overlap_fraction_of_b": float(n_both / fb.sum()) if fb.sum() else None,
        "availability_jaccard": float(n_both / union) if union else None,
        "exact_equality_count": int(np.sum(aa[both] == bb[both])) if n_both else 0,
        "exact_equality_fraction": float(np.mean(aa[both] == bb[both])) if n_both else None,
        "pearson": p,
        "spearman": s,
    }
    if n_both:
        diff = aa[both] - bb[both]
        out.update({
            "difference_mean_a_minus_b": float(np.mean(diff)),
            "difference_sd_a_minus_b": float(np.std(diff, ddof=0)),
            "difference_max_abs": float(np.max(np.abs(diff))),
            "sign_disagreement_count": int(np.sum(np.sign(aa[both]) != np.sign(bb[both]))),
            "sign_disagreement_fraction": float(np.mean(np.sign(aa[both]) != np.sign(bb[both]))),
        })
    return out


def _ols_r2(y: np.ndarray, X: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    complete = np.isfinite(y) & np.isfinite(X).all(axis=1)
    n = int(complete.sum())
    if n < len(feature_names) + 3:
        return {"n_complete": n, "r2": None, "note": "insufficient complete cases"}
    yy = y[complete]
    XX = X[complete]
    design = np.column_stack([np.ones(n), XX])
    coef, *_ = np.linalg.lstsq(design, yy, rcond=None)
    fitted = design @ coef
    ss_res = float(np.sum((yy - fitted) ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    p = len(feature_names)
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1) if r2 is not None and n > p + 1 else None
    return {
        "n_complete": n,
        "predictors": feature_names,
        "r2": float(r2) if r2 is not None else None,
        "adjusted_r2": float(adj) if adj is not None else None,
        "residual_sd": float(np.sqrt(ss_res / n)),
        "coefficients_intercept_plus_predictors": [float(x) for x in coef],
    }


def build_novelty_audit(context: M27BContext) -> dict[str, Any]:
    ids = list(context.dev_ids)
    clean = context.contrast_frames["clean"].reindex(ids)
    change = clean["change"].to_numpy(dtype=float)
    latest_masked = clean["latest_masked"].to_numpy(dtype=float)
    compact = context.frames["clean"]["compact"].reset_index(drop=True)
    compact.index = ids
    transfer = context.frames["clean"]["transfer_p3"].reset_index(drop=True)
    transfer.index = ids
    ecog_compact_cols = [c for c in compact.columns if "ecog" in c.lower()]
    ecog_transfer_cols = [c for c in transfer.columns if "ecog" in c.lower()]
    if ecog_compact_cols != ecog_transfer_cols:
        raise RuntimeError("Compact and transfer ECOG columns differ unexpectedly")

    existing: dict[str, Any] = {}
    for col in ecog_compact_cols:
        b = compact[col].to_numpy(dtype=float)
        existing[col] = {
            "source_basis": "compact_30_and_transfer_p3_raw_feature",
            "vs_change": _compare_vectors(change, b, col),
            "vs_latest_late_window_masked": _compare_vectors(latest_masked, b, col),
        }
    # Disagreement with existing change features.
    existing_change = compact["ecog_change"].to_numpy(dtype=float)
    disagreement_change = _compare_vectors(change, existing_change, "ecog_change")
    imp_ours = np.where(np.isfinite(change), (change < 0.0).astype(float), np.nan)
    wor_ours = np.where(np.isfinite(change), (change > 0.0).astype(float), np.nan)
    disagreement_vs_improved = _compare_vectors(imp_ours, compact["ecog_improved"].to_numpy(dtype=float), "ecog_improved")
    disagreement_vs_worsened = _compare_vectors(wor_ours, compact["ecog_worsened"].to_numpy(dtype=float), "ecog_worsened")

    # M8C.4 harmonized ECOG features.
    m8c4 = build_ecog_harmonized_features(context.sources, ids)
    m8c4.index = ids
    m8c4_comparisons: dict[str, Any] = {}
    for col in ECOG_HARMONIZED_COLUMNS:
        m8c4_comparisons[col] = _compare_vectors(change, m8c4[col].to_numpy(dtype=float), col)

    # Observation-day selection comparison.
    points, _ = parse_valid_patient_days(context.ecog_dev_clean)
    rows = []
    for i, pid in enumerate(ids):
        pts = sorted(points.get(pid, []))
        base_pts = [(d, v) for d, v in pts if d <= 0.0]
        fu_pts = [(d, v) for d, v in pts if 0.0 < d <= 99.0]
        latest_pts = [(d, v) for d, v in pts if d <= 99.0]
        existing_base_day = base_pts[-1][0] if base_pts else np.nan
        existing_fu_day = fu_pts[-1][0] if fu_pts else np.nan
        existing_latest_day = latest_pts[-1][0] if latest_pts else np.nan
        early_day = clean.loc[pid, "early_day"]
        late_day = clean.loc[pid, "late_day"]
        # M8C.4 W56/W84 anchor-nearest days from raw points
        def _m8c4_day(wname: str) -> float:
            meta = WINDOW_DEFINITIONS[wname]
            cand = [(d, v) for d, v in pts if float(meta["lower"]) <= d <= float(meta["upper"])]
            if not cand:
                return float("nan")
            return float(min(cand, key=lambda x: (abs(x[0] - float(meta["anchor"])), x[0]))[0])
        rows.append({
            "early_day": early_day, "late_day": late_day,
            "existing_baseline_day": existing_base_day,
            "existing_followup_day": existing_fu_day,
            "existing_latest_day": existing_latest_day,
            "m8c4_w56_day": _m8c4_day("W56"),
            "m8c4_w84_day": _m8c4_day("W84"),
        })
    day_df = pd.DataFrame(rows)
    def _day_pair(a: str, b: str) -> dict[str, Any]:
        both = np.isfinite(day_df[a]) & np.isfinite(day_df[b])
        n = int(both.sum())
        if not n:
            return {"n_both": 0}
        diff = day_df.loc[both, a].to_numpy(float) - day_df.loc[both, b].to_numpy(float)
        ad = np.abs(diff)
        return {
            "n_both": n,
            "same_selected_day_count": int((ad == 0.0).sum()),
            "same_selected_day_fraction": float(np.mean(ad == 0.0)),
            "different_selected_day_count": int((ad > 0.0).sum()),
            "different_selected_day_fraction": float(np.mean(ad > 0.0)),
            "abs_day_difference_mean": float(np.mean(ad)),
            "abs_day_difference_p50": float(np.quantile(ad, 0.5)),
            "abs_day_difference_p90": float(np.quantile(ad, 0.9)),
            "abs_day_difference_max": float(np.max(ad)),
            "a_minus_b_mean": float(np.mean(diff)),
            "a_minus_b_median": float(np.median(diff)),
        }
    selected_day_comparisons = {
        "early_vs_existing_baseline_le0": _day_pair("early_day", "existing_baseline_day"),
        "early_vs_existing_latest_le99": _day_pair("early_day", "existing_latest_day"),
        "late_vs_existing_followup_gt0": _day_pair("late_day", "existing_followup_day"),
        "late_vs_existing_latest_le99": _day_pair("late_day", "existing_latest_day"),
        "early_vs_m8c4_w56_anchor": _day_pair("early_day", "m8c4_w56_day"),
        "late_vs_m8c4_w84_anchor": _day_pair("late_day", "m8c4_w84_day"),
    }

    # Linear redundancy with existing ECOG summaries.
    cont_cols = ["ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst"]
    all_cols = ecog_compact_cols
    X_cont = compact[cont_cols].to_numpy(dtype=float)
    X_all = compact[all_cols].to_numpy(dtype=float)
    linear_redundancy = {
        "change_on_existing_continuous_summaries": _ols_r2(change, X_cont, cont_cols),
        "change_on_all_seven_existing_ecog_features": _ols_r2(change, X_all, all_cols),
        "latest_masked_on_existing_continuous_summaries": _ols_r2(latest_masked, X_cont, cont_cols),
        "note": "Descriptive outcome-independent linear redundancy only; no outcome values used and no alternative definition selected.",
    }

    # Relationship assessment of the CHANGE contrast only (descriptive, not selection).
    max_spearman = 0.0
    max_abs_pearson = 0.0
    max_exact = 0.0
    for v in existing.values():
        c = v["vs_change"]
        if c["spearman"] is not None:
            max_spearman = max(max_spearman, abs(float(c["spearman"])))
        if c["pearson"] is not None:
            max_abs_pearson = max(max_abs_pearson, abs(float(c["pearson"])))
        if c["exact_equality_fraction"] is not None:
            max_exact = max(max_exact, float(c["exact_equality_fraction"]))
    for c in m8c4_comparisons.values():
        if c["spearman"] is not None:
            max_spearman = max(max_spearman, abs(float(c["spearman"])))
        if c["pearson"] is not None:
            max_abs_pearson = max(max_abs_pearson, abs(float(c["pearson"])))
        if c["exact_equality_fraction"] is not None:
            max_exact = max(max_exact, float(c["exact_equality_fraction"]))
    r2_all = linear_redundancy["change_on_all_seven_existing_ecog_features"]["r2"]
    latest_eq_fraction = existing["ecog_latest"]["vs_latest_late_window_masked"]["exact_equality_fraction"]
    relationship = {
        "identical_to_existing_feature": bool(max_exact >= 1.0),
        "deterministic_transformation_of_existing_features": bool(
            (r2_all is not None and r2_all >= 1.0 - 1e-12) and max_exact >= 1.0 - 1e-12
        ),
        "partially_redundant_descriptive": bool((r2_all is not None and r2_all >= 0.5) or max_spearman >= 0.5),
        "distinct_temporal_summarization": True,
        "max_exact_equality_fraction_any_existing_ecog_feature": float(max_exact),
        "max_abs_spearman_any_existing_ecog_feature": float(max_spearman),
        "max_abs_pearson_any_existing_ecog_feature": float(max_abs_pearson),
        "linear_r2_all_seven_existing_ecog_features": r2_all,
        "latest_control_note": "The LATEST_CONTROL raw value restricted to the exact two-window availability mask is compared separately to existing energy summaries; its overlap with ecog_latest has exact equality fraction "
        + str(latest_eq_fraction)
        + ". LATEST_CONTROL is a diagnostic control only, not the proposed change contrast.",
        "latest_late_window_masked_vs_ecog_latest_exact_equality_fraction": latest_eq_fraction,
        "information_novelty_note": "The change contrast is a fixed two-window latest-distinct-day change (early [0,30], late [31,99]) while existing features use baseline <=0 to follow-up >0 (M5) or nearest fixed window anchors (M8C.4); it is not exact to any existing feature. Even if partially redundant, the second-stage correction could still change risk ranking; this audit is descriptive only and does not select a definition.",
        "outcomes_used": False,
        "no_alternative_definition_selected": True,
    }

    # Complete source-based feature inventory.
    inventory: list[dict[str, Any]] = []
    common_dup = "accepted M5 ordinal_conflict patient-day rule: conflicting same-day grades unavailable; identical duplicates collapsed; Day-100+ rejected"
    common_missing = "missing endpoints remain missing; fold-training median imputation in reference preprocessing; new contrast uses exact zero contribution when missing"
    for feat in ecog_compact_cols:
        inventory.append({
            "system": "K05_P3",
            "feature": feat,
            "source_table": "ECOG.csv",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "valid patient-day grades <=99 inclusive; no future data",
            "baseline_definition": "latest valid patient-day grade <=0 for baseline-derived feature" if feat in ("ecog_baseline", "ecog_change", "ecog_improved", "ecog_worsened") else "summary over valid patient-day grades <=99 (or derived from baseline/follow-up summary)",
            "followup_definition": "latest valid patient-day grade in (0,99] for follow-up-derived change/improved/worsened" if feat in ("ecog_change", "ecog_improved", "ecog_worsened") else "includes all valid patient-day grades <=99 for best/worst/latest",
            "duplicate_conflict_handling": common_dup,
            "missingness_handling": common_missing,
            "mathematical_transformation": {
                "ecog_baseline": "latest valid patient-day grade <=0",
                "ecog_latest": "latest valid patient-day grade <=99",
                "ecog_change": "latest follow-up grade in (0,99] minus baseline grade <=0, requiring both",
                "ecog_best": "minimum valid patient-day grade <=99",
                "ecog_worst": "maximum valid patient-day grade <=99",
                "ecog_improved": "1 if ecog_change < 0 else 0 when change available; NaN otherwise",
                "ecog_worsened": "1 if ecog_change > 0 else 0 when change available; NaN otherwise",
            }[feat],
            "components_consuming": "K05_P3 component A compact AFT; K05_P3 component B2 compact Cox; K05_P3 component C7 P3 transfer raw; compact categorical baseline field via ecog_baseline" if feat == "ecog_baseline" else "K05_P3 component A compact AFT; K05_P3 component B2 compact Cox; K05_P3 component C7 P3 transfer raw",
            "relationship_to_proposed_contrast": "not identical; compared descriptively in existing_ecog_feature_comparisons",
        })
    for feat in ecog_compact_cols:
        inventory.append({
            "system": "M5",
            "feature": feat,
            "source_table": "ECOG.csv",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "valid patient-day grades <=99 inclusive; no future data",
            "baseline_definition": "latest valid patient-day grade <=0" if feat in ("ecog_baseline", "ecog_change", "ecog_improved", "ecog_worsened") else "patient-day summary through Day 99",
            "followup_definition": "latest valid patient-day grade in (0,99] for change/direction; full <=99 range for summaries",
            "duplicate_conflict_handling": common_dup,
            "missingness_handling": common_missing,
            "mathematical_transformation": "M5 clinical_value_focused ECOG block definition (legacy M4 baseline/latest/change plus best/worst/improved/worsened)",
            "components_consuming": "M5 compact clinical_baseline+ecog representation; downstream K01/K02/K03/K05 and M26/M27B reference components",
            "relationship_to_proposed_contrast": "existing summary feature; not identical to two-window contrast",
        })
    m8c4_transforms = {
        "m8c4_ecog_baseline": "latest valid patient-day grade <=0",
        "m8c4_ecog_w28": "valid grade in [14,42] closest to anchor 28 (tie earlier day)",
        "m8c4_ecog_w56": "valid grade in [43,69] closest to anchor 56 (tie earlier day)",
        "m8c4_ecog_w84": "valid grade in [70,99] closest to anchor 84.5 (tie earlier day)",
        "m8c4_ecog_change_w28": "w28 - baseline requiring both",
        "m8c4_ecog_change_w56": "w56 - baseline requiring both",
        "m8c4_ecog_change_w84": "w84 - baseline requiring both",
        "m8c4_ecog_early_late_change_delta": "change_w84 - change_w56 = w84 - w56 requiring both",
        "m8c4_ecog_worsened_w84": "1 if change_w84 > 0 else 0 when change available",
        "m8c4_ecog_improved_w84": "1 if change_w84 < 0 else 0 when change available",
        "m8c4_ecog_persistent_worsening": "1 if baseline, w56, w84 available and change_w56 >0 and change_w84 >0",
        "m8c4_ecog_recovery_after_worsening": "1 if baseline, w56, w84 available and change_w56 >0 and w84 < w56",
    }
    for feat in ECOG_HARMONIZED_COLUMNS:
        inventory.append({
            "system": "M8C.4",
            "feature": feat,
            "source_table": "ECOG.csv",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "valid patient-day grades <=99 inclusive; windows fixed within Day 99; no extrapolation",
            "baseline_definition": "latest valid patient-day grade <=0",
            "followup_definition": "anchor-nearest valid grade in W28 [14,42], W56 [43,69], W84 [70,99]",
            "duplicate_conflict_handling": common_dup + "; window selection anchor-nearest tie chooses earlier day",
            "missingness_handling": "missing window remains NaN; no forward fill or interpolation",
            "mathematical_transformation": m8c4_transforms[feat],
            "components_consuming": "M8C.4 temporal harmonization research branch only; not in K05_P3 or M26",
            "relationship_to_proposed_contrast": "distinct fixed-anchor windows; descriptive comparisons provided",
        })
    inventory.extend([
        {
            "system": "M16",
            "feature": "ECOG longitudinal observation channel (reconstruction/EB representation)",
            "source_table": "ECOG.csv",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "Day -28 through Day 99 inclusive; actual observation days preserved; records outside excluded",
            "baseline_definition": "observed longitudinal ECOG series used to reconstruct population trend and latent trajectory at Day 0",
            "followup_definition": "observed longitudinal ECOG series through Day 99; held-out forecasts use strictly earlier observations",
            "duplicate_conflict_handling": "conflicting same-day ECOG groups excluded; identical duplicates collapsed",
            "missingness_handling": "missing values ignored; missing channels use population expectation in EB representation",
            "mathematical_transformation": "ordinal 0-4 treated as continuous modeling approximation in independent and joint empirical Bayes longitudinal reconstruction; no visit count or observation-day predictor",
            "components_consuming": "M16 longitudinal reconstruction / empirical Bayes stage (Stage C gate failed; no M16 survival panel launched); not in K05_P3",
            "relationship_to_proposed_contrast": "uses complete -28..99 trajectory, not a two-window change contrast; distinct",
        },
        {
            "system": "M16.1",
            "feature": "indep_day0_level",
            "source_table": "ECOG.csv (+ QS1/QS2)",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "Day -28 through Day 99 inclusive",
            "baseline_definition": "posterior expected oriented measurement at Day 0 across six channels including ECOG",
            "followup_definition": "posterior expected Day-0 level from each patient's available longitudinal observations",
            "duplicate_conflict_handling": "M16 accepted conflict rule (ECOG conflicting same-day excluded; identical duplicates collapsed)",
            "missingness_handling": "missing channel uses fitted population expectation",
            "mathematical_transformation": "equal-weight mean across six channels of empirical Bayes posterior Day-0 level",
            "components_consuming": "M16.1 candidate model components A/B plus legacy K03 component C; not in K05_P3",
            "relationship_to_proposed_contrast": "level representation, distinct from latest-minus-earliest two-window change",
        },
        {
            "system": "M16.1",
            "feature": "indep_change_through_day99",
            "source_table": "ECOG.csv (+ QS1/QS2)",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "Day -28 through Day 99 inclusive",
            "baseline_definition": "posterior expected Day-0 level per channel",
            "followup_definition": "posterior expected change from Day 0 to Day 99 across six channels including ECOG",
            "duplicate_conflict_handling": "M16 accepted conflict rule",
            "missingness_handling": "missing channel uses fitted population expectation",
            "mathematical_transformation": "equal-weight mean across six channels of empirical Bayes posterior Day-0-to-Day-99 change",
            "components_consuming": "M16.1 candidate model components A/B; not in K05_P3",
            "relationship_to_proposed_contrast": "model-based posterior change across all channels/day-99 endpoint, distinct from raw two-window ECOG contrast",
        },
    ])
    for feat in ecog_compact_cols:
        inventory.append({
            "system": "M26",
            "feature": feat,
            "source_table": "ECOG.csv",
            "source_columns": ["USUBJID", "ECOGDAY", "ECOG"],
            "temporal_eligibility": "valid grades <=99 inclusive",
            "baseline_definition": "same compact feature definition as M5",
            "followup_definition": "same compact feature definition as M5",
            "duplicate_conflict_handling": common_dup,
            "missingness_handling": "fold-training median imputation/standardization in compact preprocessor; no missingness indicator as time axis",
            "mathematical_transformation": "reused compact M5 feature; ecog_worst additionally used as one of two predeclared piecewise time-interaction axes",
            "components_consuming": "M26 PH/TV hazard model compact feature matrix; reference reconstruction only",
            "relationship_to_proposed_contrast": "reuses compact ECOG features; no two-window late-minus-early contrast",
        })

    return {
        "schema_version": "m27b-ecog-novelty-audit-v1",
        "milestone": "M27B",
        "date": "2026-12-29",
        "config_file_sha256": M27B_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "outcomes_used": False,
        "definition_audit_scope": "development covariates only; descriptive novelty/redundancy audit; no alternative definition selected",
        "proposed_contrast": {
            "definition": "late - early; early latest valid distinct ECOG grade in [0,30], late latest valid distinct ECOG grade in [31,99], both mandatory",
            "valid_grades": [0, 1, 2, 3, 4],
        },
        "existing_k05_p3_ecog_features": {
            "compact_30_columns": ecog_compact_cols,
            "transfer_p3_146_columns": ecog_transfer_cols,
            "components_consuming_ecog": {
                "component_a": "compact 30 (7 ECOG raw features)",
                "component_b2": "compact 30 (7 ECOG raw features) plus toxicity burden",
                "component_c7": "P3 F_SHARED_TRANSFER_V2 146 raw columns (same 7 ECOG features) plus rare categorical baseline field including ecog_baseline",
            },
            "comparisons": existing,
            "disagreement_with_existing_change_features": {
                "ecog_change": disagreement_change,
                "ecog_improved_vs_proposed_improvement_flag": disagreement_vs_improved,
                "ecog_worsened_vs_proposed_deterioration_flag": disagreement_vs_worsened,
            },
        },
        "m8c4_harmonized_ecog_comparisons": m8c4_comparisons,
        "selected_observation_day_comparisons": selected_day_comparisons,
        "linear_redundancy": linear_redundancy,
        "relationship_assessment": relationship,
        "feature_inventory": inventory,
        "inventory_counts_by_system": {
            s: sum(1 for r in inventory if r["system"] == s)
            for s in sorted({r["system"] for r in inventory})
        },
    }


def build_support_report(context: M27BContext) -> dict[str, Any]:
    ids = list(context.dev_ids)
    clean_frame = context.contrast_frames["clean"].reindex(ids)
    clean_summary = ecog_availability_summary(clean_frame)
    scenarios: dict[str, Any] = {}
    for sid in STRESS_LEVELS:
        frame = context.contrast_frames[sid].reindex(ids)
        summ = ecog_availability_summary(frame)
        clean_change = clean_frame["change"].to_numpy(dtype=float)
        stress_change = frame["change"].to_numpy(dtype=float)
        clean_fin = np.isfinite(clean_change)
        stress_fin = np.isfinite(stress_change)
        both_fin = clean_fin & stress_fin
        changed = both_fin & (clean_change != stress_change)
        became_unavailable = clean_fin & ~stress_fin
        became_available = ~clean_fin & stress_fin
        rows = {
            "availability_and_change_summary": summ,
            "parse_stats": context.contrast_parse_stats[sid],
            "stress_metadata": context.stress_meta[sid],
            "relative_to_clean": {
                "clean_observed_count": int(clean_fin.sum()),
                "stress_observed_count": int(stress_fin.sum()),
                "both_clean_and_stress_observed_count": int(both_fin.sum()),
                "contrast_value_changed_count": int(changed.sum()),
                "contrast_value_unchanged_count": int((both_fin & ~changed).sum()),
                "contrast_became_unavailable_count": int(became_unavailable.sum()),
                "contrast_became_available_count": int(became_available.sum()),
                "contrast_still_unavailable_count": int((~clean_fin & ~stress_fin).sum()),
                "contrast_changed_fraction_of_clean_observed": float(changed.sum() / clean_fin.sum()) if clean_fin.sum() else None,
            },
        }
        scenarios[sid] = rows
    return {
        "schema_version": "m27b-ecog-support-v1",
        "milestone": "M27B",
        "date": "2026-12-29",
        "config_file_sha256": M27B_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "outcomes_used_for_support_audit": False,
        "development_population_n": len(ids),
        "disclosure_thresholds": {
            "source": "existing M3 S06 subgroup adequacy floor",
            "availability_performance_requires": {"n_patients": 100, "events": 30, "censored": 30, "comparable_pairs_positive": True},
            "aggregate_counts_reported_without_patient_identifiers": True,
        },
        "clean_ecog_parse_stats": context.contrast_parse_stats["clean"],
        "clean_availability": clean_summary,
        "informative_change_counts": {
            "improvement_change_lt_zero": clean_summary["improvement_count"],
            "stable_change_eq_zero": clean_summary["stable_count"],
            "deterioration_change_gt_zero": clean_summary["deterioration_count"],
            "total_observed_contrast": int(clean_summary["both_observations_count"]),
        },
        "stress_levels": scenarios,
        "noise_control_note": "noise realization is fixed independent standard normal by canonical sorted patient index; values are never committed; availability equals exact challenger two-window mask",
        "n_noise_realizations_generated": len(context.noise_map),
        "noise_mapping_sha256_private_fingerprint_only": context.noise_fingerprint,
    }
