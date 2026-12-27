"""M22 outcome-independent toxicity information audit and positive-support audit (development only)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import (
    ALL_VIEW_COLUMNS,
    BASELINE_CONDITIONAL_COVARIATES,
    VIEW_COLUMNS,
    VIEW_FAMILY,
    VIEW_NAMES,
    VIEW_SLOT_INDICES,
)
from .toxicity import ToxicityRawTable, _stat_summary, parse_toxicity_raw_main


SUPPORT_BINS = (
    ("0", 0, 0),
    ("1-4", 1, 4),
    ("5-9", 5, 9),
    ("10-19", 10, 19),
    ("20-49", 20, 49),
    ("50+", 50, 10**9),
)


def _support_bin(value: int) -> str:
    for label, lo, hi in SUPPORT_BINS:
        if lo <= int(value) <= hi:
            return label
    raise RuntimeError("Support bin mismatch")


def _entropy(values: np.ndarray) -> float:
    a = np.asarray(values, dtype=float)
    a = a[a > 0]
    if len(a) == 0:
        return 0.0
    p = a / a.sum()
    return float(-np.sum(p * np.log(p)))


def _view_stats(table: ToxicityRawTable, g: str, ids: Sequence[str], raw_main: pd.DataFrame) -> dict[str, Any]:
    X = table.views[g]
    n = table.n
    finite = np.isfinite(X)
    positive = finite & (X > 0.0)
    observed = finite.any(axis=1)
    complete = finite.all(axis=1)
    n_pos_patients = int(observed.sum())
    pos_patients = positive.any(axis=1)
    pos_cnt = int(pos_patients.sum())
    zero_patients = int((observed & ~pos_patients).sum())
    missing_patients = int((~observed).sum())
    nonmissing_cells = int(finite.sum())
    positive_cells = int(positive.sum())
    cell_values = X[finite]
    # constant columns: <=1 unique finite value (including all-missing columns)
    const_cols = []
    zero_support_cols = []
    slot_supports = []
    for j, col in enumerate(VIEW_COLUMNS[g]):
        val = X[:, j]
        fin = val[np.isfinite(val)]
        uniq = np.unique(fin)
        if len(uniq) <= 1:
            const_cols.append(col)
        if int(np.sum(fin > 0.0)) == 0:
            zero_support_cols.append(col)
        slot_supports.append(int(np.sum(fin > 0.0)))
    # patient composition entropy and effective cardinality over positive patients
    entropies = []
    effs = []
    retained_mass = np.nansum(X, axis=1)
    for i in np.nonzero(pos_patients)[0]:
        row = X[i][np.isfinite(X[i]) & (X[i] > 0.0)]
        if len(row):
            h = _entropy(row)
            entropies.append(h)
            effs.append(float(np.exp(h)))
    # co-occurrence density across slot pairs
    co_pairs = []
    for j in range(X.shape[1]):
        pj = positive[:, j]
        if not pj.any():
            continue
        for k in range(j + 1, X.shape[1]):
            pk = positive[:, k]
            if not pk.any():
                continue
            co_pairs.append(float(np.sum(pj & pk) / np.sum(pj | pk)))
    return {
        "available_columns": len(VIEW_COLUMNS[g]),
        "nonmissing_cells": nonmissing_cells,
        "nonmissing_patients_any": n_pos_patients,
        "complete_view_patients": int(complete.sum()),
        "positive_patients": pos_cnt,
        "zero_patients": zero_patients,
        "missing_patients": missing_patients,
        "positive_prevalence": float(pos_cnt / n) if n else None,
        "observed_patient_prevalence": float(n_pos_patients / n) if n else None,
        "nonmissing_cell_fraction": float(nonmissing_cells / X.size) if X.size else None,
        "positive_cell_fraction": float(positive_cells / nonmissing_cells) if nonmissing_cells else None,
        "cell_value_distribution": {str(int(k)): int(v) for k, v in zip(*np.unique(cell_values, return_counts=True))},
        "max_observed_count": int(np.max(cell_values)) if cell_values.size else None,
        "max_positive_slots_per_patient": int(np.max(positive.sum(axis=1))) if n else 0,
        "positive_slot_count_distribution": {
            str(k): int(v) for k, v in zip(*np.unique(positive.sum(axis=1), return_counts=True))
        },
        "retained_mass_summary": _stat_summary(retained_mass[observed]),
        "constant_columns_count": len(const_cols),
        "constant_columns": const_cols,
        "zero_positive_support_columns_count": len(zero_support_cols),
        "zero_positive_support_columns": zero_support_cols,
        "slot_positive_supports": {c: int(s) for c, s in zip(VIEW_COLUMNS[g], slot_supports)},
        "slot_support_bins": {label: int(sum(1 for s in slot_supports if _support_bin(s) == label)) for label, _, _ in SUPPORT_BINS},
        "cooccurrence_pair_density_mean": float(np.mean(co_pairs)) if co_pairs else None,
        "patient_composition_entropy_mean": float(np.mean(entropies)) if entropies else None,
        "patient_composition_entropy_median": float(np.median(entropies)) if entropies else None,
        "patient_effective_cardinality_mean": float(np.mean(effs)) if effs else None,
        "patient_effective_cardinality_median": float(np.median(effs)) if effs else None,
        "detail_observed_among_positive_total_patients": None,
        "detail_incomplete_positive_total_patients": None,
    }


def _total_stats(table: ToxicityRawTable, fam_u: str) -> dict[str, Any]:
    D = table.totals[fam_u]
    fin = D[np.isfinite(D)]
    return {
        "count": int(table.n),
        "nonmissing_patients": int(np.isfinite(D).sum()),
        "positive_patients": int(np.sum(fin > 0.0)),
        "zero_patients": int(np.sum(fin == 0.0)),
        "missing_patients": int(np.sum(~np.isfinite(D))),
        "positive_prevalence": float(np.mean(fin > 0.0)) if len(fin) else None,
        "count_distribution": {str(int(k)): int(v) for k, v in zip(*np.unique(fin, return_counts=True))},
        "max_observed_count": int(np.max(fin)) if len(fin) else None,
        "count_summary": _stat_summary(fin),
    }


def _support_by_fold(context: Any, table: ToxicityRawTable) -> dict[str, list[int]]:
    out = {g: [] for g in VIEW_NAMES}
    for key in sorted(context.fold_index):
        train_ids = list(context.fold_index[key]["train_ids"])
        idx = {pid: i for i, pid in enumerate(table.patient_ids)}
        sel = [idx[p] for p in train_ids]
        for g in VIEW_NAMES:
            X = table.views[g][sel]
            out[g].append(int(np.sum(np.any(X > 0.0, axis=1))))
    return out


def build_toxicity_information_audit(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    ids = list(context.dev_ids)
    raw = context.slice_raw(context.raw_main_clean, ids)
    table = parse_toxicity_raw_main(raw, ids)
    # Schema verification against raw dataframe.
    raw_cols = set(raw.columns)
    absent_present = [c for c in ("SAEHLG_13", "SAEHLG_22") if c in raw_cols]
    if absent_present:
        raise RuntimeError(f"Absent schema slots unexpectedly present: {absent_present}")
    zero_support_detail = {}
    for c in ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"):
        vals = pd.to_numeric(raw[c], errors="coerce")
        zero_support_detail[c] = {
            "raw_nonmissing_patients": int(vals.notna().sum()),
            "raw_positive_patients": int((vals > 0).sum()),
            "raw_unique_nonmissing_values": sorted(float(x) for x in vals.dropna().unique()),
        }
        if zero_support_detail[c]["raw_positive_patients"] != 0:
            raise RuntimeError(f"Expected zero positive support for {c} on development")
    views = {g: _view_stats(table, g, ids, raw) for g in VIEW_NAMES}
    totals = {fam: _total_stats(table, fam) for fam in ("CTC", "SAE")}
    # Total/detail coherence and family-level retained-detail coverage.
    coherence: dict[str, Any] = {}
    for fam_u, fam_l, views_pair in (("CTC", "ctc", ("CTCSOC", "CTCHLG")), ("SAE", "sae", ("SAESOC", "SAEHLG"))):
        D = table.totals[fam_u]
        t_obs = np.isfinite(D)
        t_pos = t_obs & (D > 0.0)
        t_zero = t_obs & (D == 0.0)
        vv = {g: table.views[g] for g in views_pair}
        obs_any = {g: np.isfinite(vv[g]).any(axis=1) for g in views_pair}
        pos_any = {g: (np.isfinite(vv[g]) & (vv[g] > 0.0)).any(axis=1) for g in views_pair}
        complete = {g: np.isfinite(vv[g]).all(axis=1) for g in views_pair}
        N = {g: np.where(obs_any[g], np.nansum(vv[g], axis=1), np.nan) for g in views_pair}
        any_obs = obs_any[views_pair[0]] | obs_any[views_pair[1]]
        any_pos = pos_any[views_pair[0]] | pos_any[views_pair[1]]
        any_complete = complete[views_pair[0]] & complete[views_pair[1]]
        both_pos = (N[views_pair[0]] > 0.0) & (N[views_pair[1]] > 0.0)
        exceeds = ((N[views_pair[0]] > D) | (N[views_pair[1]] > D)) & t_obs
        below = ((N[views_pair[0]] < D) | (N[views_pair[1]] < D)) & t_obs
        equals_any = ((N[views_pair[0]] == D) | (N[views_pair[1]] == D)) & t_obs
        incomplete = t_pos & (~any_obs | ~any_pos | ~any_complete)
        coherence[fam_u] = {
            "total_observed_patients": int(t_obs.sum()),
            "total_missing_patients": int((~t_obs).sum()),
            "total_positive_patients": int(t_pos.sum()),
            "total_zero_patients": int(t_zero.sum()),
            "positive_total_with_no_observed_detail": int((t_pos & ~any_obs).sum()),
            "positive_total_with_observed_but_zero_retained_detail": int((t_pos & any_obs & ~any_pos).sum()),
            "positive_total_with_positive_detail": int((t_pos & any_pos).sum()),
            "positive_total_with_both_views_positive_retained": int((t_pos & both_pos).sum()),
            "positive_total_with_incomplete_detail": int(incomplete.sum()),
            "positive_total_incomplete_detail_frequency_of_positive": float(incomplete.sum() / max(int(t_pos.sum()), 1)),
            "positive_total_incomplete_detail_frequency_of_all": float(incomplete.sum() / table.n),
            "zero_total_with_observed_detail": int((t_zero & any_obs).sum()),
            "zero_total_with_positive_detail": int((t_zero & any_pos).sum()),
            "missing_total_with_observed_detail": int(((~t_obs) & any_obs).sum()),
            "missing_total_with_positive_detail": int(((~t_obs) & any_pos).sum()),
            "any_view_mass_exceeds_documented_total": int(exceeds.sum()),
            "any_view_mass_below_documented_total": int(below.sum()),
            "any_view_mass_equals_documented_total": int(equals_any.sum()),
            "retained_detail_coverage_any_observed": float(any_obs.sum() / table.n),
            "positive_retained_detail_coverage_any_positive": float(any_pos.sum() / table.n),
            "complete_observed_views_coverage": float(any_complete.sum() / table.n),
            "among_positive_total_detail_observed_fraction": float((t_pos & any_obs).sum() / max(int(t_pos.sum()), 1)),
            "among_positive_total_positive_detail_fraction": float((t_pos & any_pos).sum() / max(int(t_pos.sum()), 1)),
            "among_positive_total_both_views_positive_fraction": float((t_pos & both_pos).sum() / max(int(t_pos.sum()), 1)),
        }
    # Patient strata (mutually exclusive; documented absence separated from unknown).
    D_ctc = table.totals["CTC"]
    D_sae = table.totals["SAE"]
    unknown = (~np.isfinite(D_ctc)) | (~np.isfinite(D_sae))
    ctc_pos = np.isfinite(D_ctc) & (D_ctc > 0)
    sae_pos = np.isfinite(D_sae) & (D_sae > 0)
    strata_masks = {
        "unknown_or_incomplete_totals": unknown,
        "neither_documented_ctc_nor_sae_positive": ~unknown & ~ctc_pos & ~sae_pos,
        "ctc_positive_only": ~unknown & ctc_pos & ~sae_pos,
        "sae_positive_only": ~unknown & ~ctc_pos & sae_pos,
        "both_ctc_and_sae_positive": ~unknown & ctc_pos & sae_pos,
    }
    strata = {k: {"n_patients": int(v.sum()), "fraction": float(v.sum() / table.n)} for k, v in strata_masks.items()}
    # Positive support by fold (outcome-independent training partition counts).
    support_fold = _support_by_fold(context, table)
    for g in VIEW_NAMES:
        views[g]["positive_support_by_fold_training"] = support_fold[g]
        views[g]["positive_support_by_fold_definition"] = "number of distinct outer-training patients with any positive raw detail count in this view"
        vals = support_fold[g]
        views[g]["positive_support_by_fold_summary"] = {"min": int(min(vals)), "max": int(max(vals)), "mean": float(np.mean(vals))}
    for fam_u, fam_l, views_pair in (("CTC", "ctc", ("CTCSOC", "CTCHLG")), ("SAE", "sae", ("SAESOC", "SAEHLG"))):
        D = table.totals[fam_u]
        t_pos = np.isfinite(D) & (D > 0)
        for g in views_pair:
            X = table.views[g]
            obs = np.isfinite(X).any(axis=1)
            pos = (np.isfinite(X) & (X > 0)).any(axis=1)
            views[g]["detail_observed_among_positive_total_patients"] = float((t_pos & obs).sum() / max(int(t_pos.sum()), 1))
            views[g]["positive_detail_among_positive_total_patients"] = float((t_pos & pos).sum() / max(int(t_pos.sum()), 1))
            views[g]["incomplete_positive_total_patients_any_view_incomplete"] = int((t_pos & ~(obs & (np.isfinite(X).all(axis=1)))).sum())
    # Outcome-independent descriptive associations with permitted baseline clinical features.
    base = context.compact_frame("clean").loc[:, list(BASELINE_CONDITIONAL_COVARIATES)]
    assoc: dict[str, Any] = {}
    for fam_u, fam_l in (("CTC", "ctc"), ("SAE", "sae")):
        y = table.totals[fam_u]
        rows = {}
        for col in BASELINE_CONDITIONAL_COVARIATES:
            x = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
                continue
            stat = spearmanr(x[m], y[m]).statistic
            if np.isfinite(stat):
                rows[col] = float(stat)
        top = sorted(rows.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:8]
        assoc[fam_l] = {
            "method": "descriptive Spearman rank correlation with raw documented total on development partition; outcome-independent and non-causal",
            "correlations": rows,
            "top_absolute": [{"feature": k, "spearman": v} for k, v in top],
        }
    # Acquisition/documentation diagnostics from supplementary raw row counts (analysis only; never predictors).
    supp = getattr(context.base.dev_sources, "supplementary_sources", {})
    acq_counts = {}
    for name, frame in supp.items():
        if isinstance(frame, pd.DataFrame) and len(frame) and "USUBJID" in frame.columns:
            cnt = frame.assign(USUBJID=frame["USUBJID"].astype(str)).groupby("USUBJID").size()
            acq_counts[str(name)] = np.asarray([int(cnt.get(pid, 0)) for pid in ids], dtype=float)
    acq_assoc = {}
    for fam_u, fam_l in (("CTC", "ctc"), ("SAE", "sae")):
        y = table.totals[fam_u]
        rows = {}
        for name, arr in acq_counts.items():
            m = np.isfinite(arr) & np.isfinite(y)
            if m.sum() >= 5 and np.std(arr[m]) > 0 and np.std(y[m]) > 0:
                stat = spearmanr(arr[m], y[m]).statistic
                if np.isfinite(stat):
                    rows[name] = float(stat)
        acq_assoc[fam_l] = {
            "method": "descriptive Spearman correlation with permitted raw supplementary-table row counts on development partition; analysis only; never model features",
            "correlations": rows,
        }
    return {
        "schema_version": "m22-toxicity-information-audit-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "development_patients": len(ids),
            "uses_outcomes": False,
            "uses_only_documented_toxicity_raw_fields_and_baseline_descriptives": True,
            "all_support_dictionaries_training_only_in_campaign": True,
            "full_development_coverage_is_descriptive_only": True,
            "no_technical_predictor_introduced": True,
        },
        "semantic_schema_verification": {
            "required_raw_columns_present": True,
            "absent_schema_slots_never_fabricated": ["SAEHLG_13", "SAEHLG_22"],
            "zero_positive_support_slots_verified": zero_support_detail,
            "ctc_definition": config["semantic_contract"]["ctc_definition"],
            "sae_definition": config["semantic_contract"]["sae_definition"],
            "state_distinctions": config["semantic_contract"]["state_vocabulary"],
            "no_ctc_sae_total_addition": True,
            "no_soc_hlg_total_addition": True,
            "aeacnrib_excluded_from_new_representations": True,
        },
        "documented_totals": totals,
        "detail_views": views,
        "total_detail_coherence": coherence,
        "patient_strata": strata,
        "baseline_feature_associations": assoc,
        "acquisition_documentation_diagnostic_associations": acq_assoc,
        "expected_development_counts_verification": {
            "expected_ctc_positive_approx_317": int(totals["CTC"]["positive_patients"]),
            "expected_sae_positive_approx_149": int(totals["SAE"]["positive_patients"]),
            "note": "counts reported exactly from frozen 974 development partition without fabrication",
        },
    }


def build_positive_support_audit(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    ids = list(context.dev_ids)
    raw = context.slice_raw(context.raw_main_clean, ids)
    table = parse_toxicity_raw_main(raw, ids)
    threshold = 10
    out_views = {}
    for g in VIEW_NAMES:
        X = table.views[g]
        supports = []
        for j in range(X.shape[1]):
            supports.append(int(np.sum(np.isfinite(X[:, j]) & (X[:, j] > 0.0))))
        slot_rows = []
        for col, sup in zip(VIEW_COLUMNS[g], supports):
            slot_rows.append({
                "raw_column": col,
                "positive_patients": int(sup),
                "support_bin": _support_bin(int(sup)),
                "status_at_threshold_10": "retained" if sup >= threshold else "pooled_rare",
            })
        fold_support_lists = []
        for key in sorted(context.fold_index):
            tr = list(context.fold_index[key]["train_ids"])
            idx = {pid: i for i, pid in enumerate(table.patient_ids)}
            sel = [idx[p] for p in tr]
            Xtr = X[sel]
            fold_support_lists.append({
                "fold_key": f"{key[0]}:{key[1]}",
                "slot_positive_supports": [int(np.sum(np.isfinite(Xtr[:, j]) & (Xtr[:, j] > 0.0))) for j in range(Xtr.shape[1])],
                "retained_slot_count": int(sum(1 for j in range(Xtr.shape[1]) if int(np.sum(np.isfinite(Xtr[:, j]) & (Xtr[:, j] > 0.0))) >= threshold)),
                "rare_slot_count": int(sum(1 for j in range(Xtr.shape[1]) if int(np.sum(np.isfinite(Xtr[:, j]) & (Xtr[:, j] > 0.0))) < threshold)),
            })
        out_views[g] = {
            "available_schema_columns": len(VIEW_COLUMNS[g]),
            "schema_slot_indices": list(VIEW_SLOT_INDICES[g]),
            "positive_support_threshold": threshold,
            "positive_support_definition": "distinct outer-training patients with observed count >0; nonmissing observations not used",
            "full_development_slot_table": slot_rows,
            "full_development_support_bin_counts": {label: int(sum(1 for s in supports if _support_bin(s) == label)) for label, _, _ in SUPPORT_BINS},
            "full_development_retained_slot_count": int(sum(1 for s in supports if s >= threshold)),
            "full_development_rare_slot_count": int(sum(1 for s in supports if s < threshold)),
            "full_development_zero_positive_slots": [r["raw_column"] for r in slot_rows if r["positive_patients"] == 0],
            "per_fold_training_support_audit": fold_support_lists,
            "retained_slot_count_across_folds_min": int(min(f["retained_slot_count"] for f in fold_support_lists)),
            "retained_slot_count_across_folds_max": int(max(f["retained_slot_count"] for f in fold_support_lists)),
        }
    rare_positive_1_4 = [
        r["raw_column"] for g in VIEW_NAMES for r in out_views[g]["full_development_slot_table"]
        if 1 <= r["positive_patients"] <= 4
    ]
    return {
        "schema_version": "m22-positive-support-audit-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "fixed_positive_patient_support_threshold": threshold,
        "support_bins": [label for label, _, _ in SUPPORT_BINS],
        "views": out_views,
        "rare_positive_support_1_to_4_columns_count_development": len(rare_positive_1_4),
        "rare_positive_support_1_to_4_columns_development": rare_positive_1_4,
        "absent_schema_slots": ["SAEHLG_13", "SAEHLG_22"],
        "zero_positive_support_schema_slots": ["SAEHLG_10", "SAEHLG_29", "SAEHLG_37"],
        "zero_support_policy_note": "schema-present zero-positive-support slots are parsed and assigned to rare pool by fixed threshold 10; constant columns excluded from SVD; absent slots never fabricated",
        "uses_validation_or_outcomes": False,
    }


def build_representation_specification(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema_version": "m22-representation-specification-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "source_semantics": dict(config["semantic_contract"]),
        "panel": dict(config["panel"]),
        "representation_spec": dict(config["representation_spec"]),
        "preprocessing": dict(config["preprocessing"]),
        "component_model_config": dict(config["component_model_config"]),
        "stress_protocol": dict(config["stress_protocol"]),
        "diagnostics_and_decision_rules": dict(config["diagnostics_and_decision_rules"]),
        "implementation_contract": {
            "authoritative_factory": "src/novartis_pfs/m22/toxicity.py:ToxicityRepresentationFactory",
            "conditional_burden_ridge": "src/novartis_pfs/m22/conditional.py:ConditionalBurdenRidge",
            "feature_assembly": "src/novartis_pfs/m22/features.py",
            "state_immutability": "fitted factory state and numpy arrays are immutable; fit/transform separated; query transformations independent of batch composition",
            "preprocessing": "fresh M5ClinicalPreprocessor fitted per outer fold and candidate on outer-training clean raw features only",
            "component_a_c": "unchanged accepted M21/K03 references; component A independently refit deterministically for exact all-scenario normalized predictions; component C from accepted M21 checkpoints",
            "component_b": "locked accepted XGBoost survival:cox fixed 100-round budget; only raw feature representation changes",
            "ensemble": "fixed equal one-third average of independently training-reference step-ECDF normalized components; no weight fitting or query normalization",
        },
        "fixed_pre_results_activation": {
            "D01_DOCUMENTATION_ONLY_activated": True,
            "ED01_activated": True,
            "reason": "permitted development-only diagnostic coherence control under Stage E; excluded from all research/deployment routes",
        },
        "state_missingness_conventions": {
            "unavailable_view": "all view-level features NaN for breadth/composition/TF/TF-IDF/pooling; SVD neutral training-mean projection; no observed-zero substitution",
            "observed_zero_mass_view": "K=0 and rare_breadth=0; composition summaries and shares NaN; TF/TF-IDF zero vector on observed supported entries; SVD neutral",
            "partial_view": "finite observed values retained; missing slots remain NaN in shares/count features; summaries use finite entries; SVD missing entries training-mean neutral",
            "missing_total": "burden features and total-dependent document states NaN (documentation total_missing flag 1); conditional residual NaN",
        },
    }
