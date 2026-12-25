"""M10 interpretation, permutation and audit support utilities.

All helpers are aggregate-only and deterministic. No helper loads patient
tables or confirmation data for model fitting/scoring.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m10.config import (
    M10_BLOCK_TO_GROUP,
    M10_COMPONENT_ORDER,
    M10_DEPLOYMENT_PACKAGES,
    M10_EXPECTED_REFERENCE_VALUES,
    M10_FEATURE_GROUPS,
    M10_FROZEN_SCENARIOS,
    M10_GROUP_LABELS,
    M10_SCHEDULE_SCENARIOS,
    M10_XGB_IMPORTANCE_TYPES,
)


class M10SupportError(ValueError):
    """Invalid M10 support input, lineage, importance or audit contract."""


# ---------------------------------------------------------------------------
# Canonical serialization, hashes and summary statistics


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_pretty(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_summary(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float).reshape(-1)
    if len(arr) == 0:
        return {
            "count": 0,
            "mean": None,
            "sd_ddof1": None,
            "min": None,
            "max": None,
            "median": None,
            "q1": None,
            "q3": None,
        }
    if not bool(np.isfinite(arr).all()):
        raise M10SupportError("Summary statistics require finite values")
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sd_ddof1": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q1": float(q1),
        "q3": float(q3),
    }


# ---------------------------------------------------------------------------
# Feature lineage and clinical-value classification


def classify_feature_spec(spec: Any) -> dict[str, str]:
    """Classify a locked feature spec without inferring masked field identity."""

    acq_sensitive = bool(getattr(spec, "acquisition_sensitive"))
    proxy_class = str(getattr(spec, "acquisition_proxy_class"))
    if acq_sensitive:
        raise M10SupportError(
            f"Acquisition-sensitive feature unexpectedly present in restricted locked space: {spec.name}"
        )
    if proxy_class == "none":
        classification = (
            "clinical_value_or_documented_clinical_derived_no_explicit_acquisition_proxy"
        )
    elif proxy_class == "partial_record_dependent":
        classification = (
            "prior_history_partial_record_dependent_restricted_transfer_space"
        )
    else:
        raise M10SupportError(
            f"Unrecognized acquisition proxy class for locked feature {spec.name}: {proxy_class}"
        )
    blocks = tuple(str(b) for b in getattr(spec, "blocks", ()))
    if "clinical_baseline" in blocks or "clinical_enhancements" in blocks:
        caveat = (
            "Static baseline/tumor/treatment field or baseline-derived enhancement; "
            "availability depends on baseline documentation only, not follow-up visits."
        )
    elif "ecog" in blocks:
        caveat = (
            "Requires recorded ECOG observations; latest/change/best/worst summaries "
            "depend on observed follow-up availability."
        )
    elif "vitals" in blocks:
        caveat = (
            "Requires recorded vital-sign observations; latest/change/slope/median "
            "summaries depend on observed visit availability."
        )
    elif "qs1" in blocks or "qs2" in blocks:
        caveat = (
            "Requires recorded quality-of-life questionnaires; latest/change/best/worst "
            "summaries depend on observed assessment availability."
        )
    elif "ecg" in blocks:
        caveat = (
            "Requires recorded ECG assessments; latest/change summaries depend on "
            "observed assessment availability."
        )
    elif "prior_med" in blocks or "prior_rad" in blocks or "prior_sur" in blocks:
        caveat = (
            "Partial record-dependent prior-history summary: missing records do not "
            "confirm absence of prior therapy/history; masked codes are never mapped."
        )
    else:
        raise M10SupportError(f"Unmapped locked block for feature {spec.name}: {blocks}")
    return {
        "clinical_value_vs_acquisition_sensitive_classification": classification,
        "availability_or_record_dependence_caveat": caveat,
    }


def _series_value(series: Any, key: str) -> float | None:
    if series is None:
        return None
    if isinstance(series, pd.Series):
        if key not in series.index:
            return None
        value = series.loc[key]
    elif isinstance(series, Mapping):
        value = series.get(key)
    else:
        return None
    if value is None:
        return None
    out = float(value)
    if not math.isfinite(out):
        raise M10SupportError(f"Non-finite preprocessor statistic for {key}")
    return out


def build_lineage(
    *,
    raw_feature_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    preprocessor: Any,
    specs: Mapping[str, Any],
) -> dict[str, Any]:
    """Build provenance-linked raw and encoded lineage for one fitted preprocessor."""

    raw_cols = [str(c) for c in raw_feature_columns]
    if len(set(raw_cols)) != len(raw_cols):
        raise M10SupportError("Raw feature columns contain duplicates")
    if set(map(str, feature_blocks)) != set(raw_cols):
        raise M10SupportError("Feature block map does not match raw feature columns")
    encoded_names = [str(name) for name in getattr(preprocessor, "encoded_feature_names", [])]
    if not encoded_names:
        encoded_names = [str(name) for name in getattr(preprocessor, "_output_columns", [])]
    if not encoded_names or len(set(encoded_names)) != len(encoded_names):
        raise M10SupportError("Encoded feature names missing or duplicated")
    origin = dict(getattr(preprocessor, "_encoded_origin_raw", {}))
    kinds = dict(getattr(preprocessor, "_encoded_kind", {}))
    dummy_map = dict(getattr(preprocessor, "_dummy_level_by_col", {}))
    missing_ind = dict(getattr(preprocessor, "_missing_indicator_by_feature", {}))
    cat_missing = dict(getattr(preprocessor, "_categorical_missing_level_by_feature", {}))
    encoded_cat_missing = dict(getattr(preprocessor, "_encoded_categorical_missing_level", {}))
    encoded_acq = dict(getattr(preprocessor, "_encoded_acquisition_sensitive", {}))
    means = getattr(preprocessor, "_means", None)
    scales = getattr(preprocessor, "_scales", None)
    raw_dropped = dict(getattr(preprocessor, "_raw_dropped", {}))
    encoded_dropped = dict(getattr(preprocessor, "_encoded_dropped", {}))
    numeric_medians = dict(getattr(preprocessor, "_numeric_medians", {}))
    categorical_levels = dict(getattr(preprocessor, "_categorical_levels", {}))

    raw_to_encoded: dict[str, list[str]] = {name: [] for name in raw_cols}
    encoded_lineage: list[dict[str, Any]] = []
    encoded_to_raw: dict[str, str] = {}
    encoded_to_kind: dict[str, str] = {}
    encoded_to_group: dict[str, str] = {}
    for enc in encoded_names:
        if enc not in origin or enc not in kinds:
            raise M10SupportError(f"Encoded feature missing origin/kind mapping: {enc}")
        raw = str(origin[enc])
        if raw not in raw_to_encoded:
            raise M10SupportError(f"Encoded feature origin not in raw columns: {enc} -> {raw}")
        block = str(feature_blocks[raw])
        if block not in M10_BLOCK_TO_GROUP:
            raise M10SupportError(f"Unmapped block for raw feature {raw}: {block}")
        group = M10_BLOCK_TO_GROUP[block]
        kind = str(kinds[enc])
        dummy = dummy_map.get(enc)
        if dummy is not None:
            dummy_out = {"raw_feature": str(dummy[0]), "level_code": str(dummy[1])}
        else:
            dummy_out = None
        entry = {
            "encoded_feature": enc,
            "raw_feature": raw,
            "raw_kind": str(specs[raw].raw_kind),
            "encoded_kind": kind,
            "block": block,
            "feature_group": group,
            "is_missing_indicator": bool(missing_ind.get(raw) == enc),
            "categorical_dummy_level": dummy_out,
            "categorical_missing_unseen_level_column": bool(encoded_cat_missing.get(enc, False)),
            "acquisition_sensitive": bool(encoded_acq.get(enc, False)),
            "standardized_preprocessing": bool(kind in {"numeric", "dummy"}),
            "training_mean_pre_scaling": _series_value(means, enc),
            "training_scale_std_ddof0": _series_value(scales, enc),
        }
        if entry["acquisition_sensitive"]:
            raise M10SupportError(f"Acquisition-sensitive encoded column present: {enc}")
        encoded_lineage.append(entry)
        raw_to_encoded[raw].append(enc)
        encoded_to_raw[enc] = raw
        encoded_to_kind[enc] = kind
        encoded_to_group[enc] = group

    raw_records: dict[str, dict[str, Any]] = {}
    for raw in raw_cols:
        if raw not in specs:
            raise M10SupportError(f"Unknown locked raw feature: {raw}")
        spec = specs[raw]
        block = str(feature_blocks[raw])
        group = M10_BLOCK_TO_GROUP[block]
        cls = classify_feature_spec(spec)
        enc_features = sorted(raw_to_encoded[raw])
        median = numeric_medians.get(raw)
        levels = categorical_levels.get(raw)
        raw_records[raw] = {
            "raw_feature": raw,
            "source_table": str(spec.source_table),
            "source_columns": [str(x) for x in spec.source_columns],
            "raw_kind": str(spec.raw_kind),
            "blocks": [str(b) for b in spec.blocks],
            "locked_feature_block": block,
            "feature_group": group,
            "feature_group_label": M10_GROUP_LABELS[group],
            "units_semantics": str(spec.units_semantics),
            "direction_semantics": str(spec.direction_semantics),
            "construction": str(spec.construction),
            "temporal_eligibility": str(spec.temporal_eligibility),
            "missingness_handling": str(spec.missingness_handling),
            "support_requirements": str(spec.support_requirements),
            "duplicate_policy": str(spec.duplicate_policy),
            "cross_domain_applicability": str(spec.cross_domain_applicability),
            "acquisition_proxy_class": str(spec.acquisition_proxy_class),
            "acquisition_sensitive": bool(spec.acquisition_sensitive),
            **cls,
            "masked_field_identity_inferred": False,
            "production_retained_in_encoded_space": bool(enc_features),
            "production_encoded_feature_count": int(len(enc_features)),
            "production_encoded_features": enc_features,
            "production_dropped_reason": (
                None
                if enc_features
                else (
                    str(raw_dropped[raw])
                    if raw in raw_dropped
                    else "no_retained_encoded_column_after_training_support_or_independence_filter"
                )
            ),
            "training_numeric_median_if_numeric": (
                float(median) if median is not None and math.isfinite(float(median)) else None
            ),
            "training_observed_categorical_levels_if_categorical": (
                [str(x) for x in levels] if levels is not None else None
            ),
        }

    return {
        "raw_features": raw_records,
        "encoded_lineage": encoded_lineage,
        "encoded_to_raw": encoded_to_raw,
        "encoded_to_kind": encoded_to_kind,
        "encoded_to_group": encoded_to_group,
        "raw_to_encoded": {k: sorted(v) for k, v in raw_to_encoded.items()},
        "dropped_raw_features": {str(k): str(v) for k, v in raw_dropped.items()},
        "dropped_encoded_columns": {str(k): str(v) for k, v in encoded_dropped.items()},
        "encoded_feature_count": int(len(encoded_names)),
        "raw_feature_count": int(len(raw_cols)),
    }


# ---------------------------------------------------------------------------
# Native model importance and coefficients


def extract_xgboost_importance(
    model: Any,
    encoded_columns: Sequence[str],
    *,
    context: str = "xgboost",
) -> dict[str, dict[str, float]]:
    booster = getattr(model, "booster", None)
    if booster is None:
        raise M10SupportError(f"{context}: model has no booster")
    columns = [str(c) for c in encoded_columns]
    expected_set = set(columns)
    names = getattr(booster, "feature_names", None)
    if names is not None:
        names = [str(x) for x in names]
        if len(names) != len(columns) or set(names) != expected_set:
            raise M10SupportError(f"{context}: booster feature names mismatch")
    out: dict[str, dict[str, float]] = {}
    for measure in M10_XGB_IMPORTANCE_TYPES:
        try:
            raw_scores = booster.get_score(importance_type=measure)
        except Exception as exc:
            raise M10SupportError(f"{context}: failed native importance {measure}") from exc
        values: dict[str, float] = {}
        for name in columns:
            val = float(raw_scores.get(name, 0.0))
            if not math.isfinite(val) or val < 0.0:
                raise M10SupportError(f"{context}: invalid {measure} importance for {name}")
            values[name] = val
        extra = set(map(str, raw_scores)) - expected_set
        if extra:
            raise M10SupportError(f"{context}: unexpected booster feature score names")
        out[measure] = values
    return out


def extract_linear_coefficients(
    model: Any,
    encoded_columns: Sequence[str],
    *,
    context: str = "pairwise_ranking",
) -> dict[str, float]:
    columns = [str(c) for c in encoded_columns]
    coef = getattr(model, "coef_", None)
    if coef is None:
        raise M10SupportError(f"{context}: model has no coefficients")
    if isinstance(coef, pd.Series):
        names = [str(x) for x in coef.index]
        values = coef.to_numpy(dtype=float)
    else:
        names = [str(x) for x in getattr(model, "feature_columns", [])]
        values = np.asarray(coef, dtype=float).reshape(-1)
    if len(names) != len(values) or len(names) != len(columns) or set(names) != set(columns):
        raise M10SupportError(f"{context}: coefficient names/order mismatch")
    if not bool(np.isfinite(values).all()):
        raise M10SupportError(f"{context}: non-finite linear coefficients")
    name_to_value = {name: float(val) for name, val in zip(names, values)}
    return {col: name_to_value[col] for col in columns}


def normalized_shares(values: Mapping[str, float]) -> dict[str, float]:
    total = float(sum(float(v) for v in values.values()))
    if not math.isfinite(total) or total < 0.0:
        raise M10SupportError("Invalid importance total for share normalization")
    if total == 0.0:
        return {str(k): 0.0 for k in values}
    return {str(k): float(v) / total for k, v in values.items()}


# ---------------------------------------------------------------------------
# Coherent patient-level block permutation


def permutation_for(seed: int, repeat_seed: int, outer_fold: int, n_rows: int) -> np.ndarray:
    if n_rows < 2:
        raise M10SupportError("Permutation requires at least two validation patients")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (seed, repeat_seed, outer_fold)):
        raise M10SupportError("Permutation seeds/fold keys must be integers")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(repeat_seed), int(outer_fold)])))
    perm = np.asarray(rng.permutation(int(n_rows)), dtype=int)
    if len(perm) != n_rows or not np.array_equal(np.sort(perm), np.arange(n_rows)):
        raise M10SupportError("Generated permutation is invalid")
    return perm


def apply_group_permutation(
    raw_frame: pd.DataFrame,
    group_columns: Sequence[str],
    permutation: Sequence[int],
    *,
    context: str = "permutation",
) -> pd.DataFrame:
    cols = [str(c) for c in group_columns]
    if not cols:
        raise M10SupportError(f"{context}: empty group column set")
    if len(set(cols)) != len(cols):
        raise M10SupportError(f"{context}: duplicate group columns")
    missing = [c for c in cols if c not in raw_frame.columns]
    if missing:
        raise M10SupportError(f"{context}: group columns missing: {missing}")
    perm = np.asarray(permutation, dtype=int).reshape(-1)
    n = len(raw_frame)
    if len(perm) != n or not np.array_equal(np.sort(perm), np.arange(n)):
        raise M10SupportError(f"{context}: permutation is not a patient-row permutation for frame size")
    out = raw_frame.copy(deep=True)
    for col in cols:
        original_values = raw_frame[col].to_numpy(copy=True)
        out[col] = original_values[perm]
    return out


# ---------------------------------------------------------------------------
# Stability and grouped summary helpers


def coefficient_stability_summary(
    fold_values: Sequence[Mapping[str, float]],
    encoded_names: Sequence[str],
    *,
    near_zero_threshold: float = 1e-12,
) -> dict[str, dict[str, Any]]:
    """Summarize signed linear coefficients across fold fits."""

    result: dict[str, dict[str, Any]] = {}
    for name in map(str, encoded_names):
        present = [float(f[name]) for f in fold_values if name in f]
        if any(not math.isfinite(v) for v in present):
            raise M10SupportError(f"Non-finite fold coefficient for {name}")
        if present:
            arr = np.asarray(present, dtype=float)
            nonzero = arr[np.abs(arr) > near_zero_threshold]
            pos = int(np.sum(nonzero > 0.0))
            neg = int(np.sum(nonzero < 0.0))
            mean_val = float(np.mean(arr))
            if pos + neg > 0:
                same_sign = arr[arr > 0.0] if mean_val >= 0.0 else arr[arr < 0.0]
                sign_agreement = float(len(same_sign) / (pos + neg))
            else:
                sign_agreement = None
            same_sign_all = bool(len(set(np.sign(nonzero).tolist())) <= 1) if len(nonzero) else True
            stats = numeric_summary(arr)
            result[name] = {
                "fold_availability_count": int(len(present)),
                "fold_mean": stats["mean"],
                "fold_sd_ddof1": stats["sd_ddof1"],
                "fold_min": stats["min"],
                "fold_max": stats["max"],
                "fold_median": stats["median"],
                "fold_mean_abs": float(np.mean(np.abs(arr))),
                "fold_positive_count": int(np.sum(arr > near_zero_threshold)),
                "fold_negative_count": int(np.sum(arr < -near_zero_threshold)),
                "fold_near_zero_count": int(np.sum(np.abs(arr) <= near_zero_threshold)),
                "sign_agreement_with_fold_mean_fraction": sign_agreement,
                "same_nonzero_sign_across_available_folds": same_sign_all,
                "near_zero_threshold": float(near_zero_threshold),
            }
        else:
            result[name] = {
                "fold_availability_count": 0,
                "fold_mean": None,
                "fold_sd_ddof1": None,
                "fold_min": None,
                "fold_max": None,
                "fold_median": None,
                "fold_mean_abs": None,
                "fold_positive_count": 0,
                "fold_negative_count": 0,
                "fold_near_zero_count": 0,
                "sign_agreement_with_fold_mean_fraction": None,
                "same_nonzero_sign_across_available_folds": None,
                "near_zero_threshold": float(near_zero_threshold),
            }
    return result


# ---------------------------------------------------------------------------
# Stage D robustness and failure-mode synthesis


SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "S01": "Raw-input masking invariant stress; clean-fitted pipeline predictions unchanged.",
    "S02_75pct": "Longitudinal observations thinned to retain approximately 75% per table.",
    "S02_50pct": "Longitudinal observations thinned to retain approximately 50% per table.",
    "S04": "Zero-support / unsupported-column structural exclusion invariant stress.",
    "S05a_ecg_absent": "All ECG assessments absent from validation features.",
    "S05b_qol_absent": "All quality-of-life (QS1/QS2) assessments absent from validation features.",
    "S05c_ecg_and_qol_absent": "Both ECG and quality-of-life assessments absent from validation features.",
    "S05d_longitudinal_absent": "All follow-up longitudinal assessments absent (baseline-only longitudinal summaries).",
    "S05e_prior_history_absent": "Prior medication/radiotherapy/surgery history tables absent from validation features.",
    "S03_input_ablation": "Preprocessing input-ablation stress applied to encoded validation features.",
    "K01_S_ECOG_DROPOUT": "ECOG observations dropped from validation features (ECOG availability stress).",
    "K01_S_ECOG_BASELINE_ONLY": "Only baseline ECOG retained; follow-up ECOG observations removed.",
    "K01_S_ECOG_FOLLOWUP_ONLY": "Only follow-up ECOG retained; baseline ECOG removed.",
    "SCHED_28D_CADENCE": "Deterministic selection/removal stress approximating 28-day follow-up windows.",
    "SCHED_56D_CADENCE": "Deterministic selection/removal stress approximating 56-day follow-up windows.",
    "SCHED_EARLY_FOLLOWUP_RETAINED": "Selection/removal schedule stress retaining early follow-up observations.",
    "SCHED_LATE_FOLLOWUP_RETAINED": "Selection/removal schedule stress retaining late follow-up observations.",
    "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY": "At most one follow-up observation retained per table modality.",
    "SCHED_MISSING_LATE_FOLLOWUP": "Late follow-up observations absent in the schedule stress.",
    "SCHED_COMPLETE_QOL_DROPOUT": "Complete quality-of-life dropout schedule stress.",
}


def synthesize_robustness_audit(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    dev_robustness: Mapping[str, Any],
    dev_schedule: Mapping[str, Any],
    original_k03_robustness: Mapping[str, Any],
    confirmation_evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble Stage D from accepted aggregate reports only."""

    ref = dev_robustness["panel_candidates"]["REF_K03"]
    clean = float(ref["clean_primary_mean_outer_fold_c_index"])
    scenarios = ref["scenarios"]
    expected_frozen = tuple(config["robustness_audit_sources"]["expected_frozen_scenario_ids"])
    if set(scenarios) != set(expected_frozen):
        raise M10SupportError("M10 development frozen scenario set mismatch")
    frozen_rows = []
    for sid in expected_frozen:
        val = float(scenarios[sid]["primary_mean_outer_fold_c_index"])
        delta = val - clean
        frozen_rows.append(
            {
                "scenario_id": sid,
                "description": SCENARIO_DESCRIPTIONS[sid],
                "c_index": val,
                "delta_vs_clean": float(delta),
                "degradation_clean_minus_stressed": float(clean - val),
                "fold_count": int(scenarios[sid].get("fold_count", 0)),
                "fold_min": float(scenarios[sid].get("fold_min_c_index", float("nan"))),
                "fold_max": float(scenarios[sid].get("fold_max_c_index", float("nan"))),
            }
        )
    if any(not math.isfinite(row["fold_min"]) or not math.isfinite(row["fold_max"]) for row in frozen_rows):
        raise M10SupportError("M10 frozen robustness fold range missing")
    # Cross-check original accepted K03 robustness report (rounded to 1e-9 tolerance).
    orig_scenarios = original_k03_robustness["ensemble_robustness"]["scenarios"]
    if set(orig_scenarios) != set(expected_frozen):
        raise M10SupportError("M10 original K03 robustness scenario set mismatch")
    max_orig_diff = 0.0
    for row in frozen_rows:
        orig_val = float(orig_scenarios[row["scenario_id"]]["stressed_primary_c_index"])
        diff = abs(orig_val - row["c_index"])
        max_orig_diff = max(max_orig_diff, diff)
        if diff > 1e-9:
            raise M10SupportError(
                f"M10 K03 robustness cross-source mismatch for {row['scenario_id']}: {diff}"
            )
    worst_row = min(frozen_rows, key=lambda r: (r["c_index"], r["scenario_id"]))
    best_row = max(frozen_rows, key=lambda r: (r["c_index"], r["scenario_id"]))
    mean_frozen = float(np.mean([r["c_index"] for r in frozen_rows]))
    ranked_frozen = sorted(frozen_rows, key=lambda r: (-r["degradation_clean_minus_stressed"], r["scenario_id"]))

    # Schedule stress.
    sched_ref = dev_schedule["panel_candidates"]["REF_K03"]
    sched_clean = float(sched_ref["clean_primary_mean_outer_fold_c_index"])
    if abs(sched_clean - clean) > 1e-9:
        raise M10SupportError("M10 schedule clean reference differs from frozen clean reference")
    sched_scenarios = sched_ref["scenarios"]
    expected_sched = tuple(config["robustness_audit_sources"]["expected_schedule_scenario_ids"])
    if set(sched_scenarios) != set(expected_sched):
        raise M10SupportError("M10 development schedule scenario set mismatch")
    schedule_rows = []
    for sid in expected_sched:
        val = float(sched_scenarios[sid]["primary_mean_outer_fold_c_index"])
        schedule_rows.append(
            {
                "scenario_id": sid,
                "description": SCENARIO_DESCRIPTIONS[sid],
                "c_index": val,
                "delta_vs_clean": float(val - clean),
                "degradation_clean_minus_stressed": float(clean - val),
            }
        )
    sched_worst = min(schedule_rows, key=lambda r: (r["c_index"], r["scenario_id"]))
    sched_best = max(schedule_rows, key=lambda r: (r["c_index"], r["scenario_id"]))
    mean_schedule = float(np.mean([r["c_index"] for r in schedule_rows]))
    ranked_schedule = sorted(
        schedule_rows, key=lambda r: (-r["degradation_clean_minus_stressed"], r["scenario_id"])
    )

    ecog_rows = [
        r
        for r in frozen_rows
        if r["scenario_id"] in {"K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY"}
    ]
    prior_abs_row = next(r for r in frozen_rows if r["scenario_id"] == "S05e_prior_history_absent")
    longitudinal_abs_row = next(r for r in frozen_rows if r["scenario_id"] == "S05d_longitudinal_absent")

    # Pseudo-domain clinical diagnostics.
    pseudo = dev_robustness["clinical_pseudo_domain_diagnostics"]
    metrics = pseudo["within_domain_oof"]["model_metrics"]["REF_K03"]
    if len(metrics) != int(config["robustness_audit_sources"]["expected_pseudo_domain_count"]):
        raise M10SupportError("M10 pseudo-domain count mismatch")
    eligible_status = str(config["robustness_audit_sources"]["pseudo_domain_metric_status_eligible"])
    insufficient_status = str(config["robustness_audit_sources"]["pseudo_domain_metric_status_insufficient"])
    eligible_domains = []
    insufficient_domains = []
    for domain in sorted(metrics):
        item = metrics[domain]
        status = str(item.get("metric_status"))
        support = item.get("support", {})
        if status == eligible_status:
            repeats = item.get("repeat_summaries", [])
            eligible_domains.append(
                {
                    "domain": domain,
                    "axis": support.get("axis"),
                    "axis_id": support.get("axis_id"),
                    "rule": support.get("rule"),
                    "definition_uses_outcome": bool(support.get("definition_uses_outcome", True)),
                    "n_patients": int(support.get("n_patients", -1)),
                    "events": int(support.get("events", -1)),
                    "censored": int(support.get("censored", -1)),
                    "comparable_pairs": int(support.get("comparable_pairs", -1)),
                    "mean_c_index": float(item["mean_of_available_repeat_domain_c_indices"]),
                    "repeat_mean_c_indices": [float(x["mean_subgroup_c_index"]) for x in repeats],
                    "full_fold_support": bool(item.get("full_fold_support", False)),
                    "metric_status": status,
                    "promotion_or_trial_claim": False,
                }
            )
        elif status == insufficient_status:
            insufficient_domains.append(
                {
                    "domain": domain,
                    "axis": support.get("axis"),
                    "axis_id": support.get("axis_id"),
                    "rule": support.get("rule"),
                    "n_patients": int(support.get("n_patients", -1)),
                    "events": int(support.get("events", -1)),
                    "censored": int(support.get("censored", -1)),
                    "comparable_pairs": int(support.get("comparable_pairs", -1)),
                    "metric_status": status,
                    "note": "Insufficient support; descriptive only, no subgroup metric or promotion claim.",
                }
            )
        else:
            raise M10SupportError(f"M10 unrecognized pseudo-domain status: {domain}: {status}")
    if len(eligible_domains) != 15 or len(insufficient_domains) != 1:
        raise M10SupportError("M10 pseudo-domain eligibility counts mismatch")
    computed_pseudo_mean = float(np.mean([d["mean_c_index"] for d in eligible_domains]))
    reported_pseudo_mean = float(pseudo["mean_eligible_within_domain_c_index"]["REF_K03"])
    if abs(computed_pseudo_mean - reported_pseudo_mean) > 1e-9:
        raise M10SupportError("M10 pseudo-domain mean mismatch")
    pseudo_best = max(eligible_domains, key=lambda d: (d["mean_c_index"], d["domain"]))
    pseudo_worst = min(eligible_domains, key=lambda d: (d["mean_c_index"], d["domain"]))

    # Prior committed confirmation aggregate context (read-only, no re-access).
    prim = confirmation_evaluation["primary_endpoint"]["models"]["CTRL_K03"]
    fr = confirmation_evaluation["frozen_robustness_summary"]
    sc = confirmation_evaluation["schedule_stress_summary"]
    subgroups = confirmation_evaluation["subgroup_adequacy"]["strata"]
    confirmation_context = {
        "source": "reports/m9_4_confirmation_evaluation.json",
        "status": "previously_committed_single_authorized_m9_4b_aggregate_only_no_new_access_or_scoring_in_m10",
        "primary_confirmation_c_index": float(prim["c_index"]),
        "confirmation_patients": int(prim["n_patients"]),
        "confirmation_events": int(prim["events"]),
        "confirmation_censored": int(prim["censored"]),
        "confirmation_comparable_pairs": int(prim["comparable_pairs"]),
        "frozen_worst_scenario": str(fr["k03_worst"]["scenario_id"]),
        "frozen_worst_c_index": float(fr["k03_worst"]["c_index"]),
        "frozen_mean_c_index": float(fr["k03_mean"]),
        "schedule_worst_scenario": str(sc["k03_worst"]["scenario_id"]),
        "schedule_worst_c_index": float(sc["k03_worst"]["c_index"]),
        "schedule_mean_c_index": float(sc["k03_mean"]),
        "subgroup_count": int(len(subgroups)),
        "all_subgroups_inadequate_descriptive_only": all(
            str(s.get("adequacy_status")) == "inadequate_descriptive_only" for s in subgroups
        ),
        "note": "Confirmation registry concordance is not clinical-trial performance or the official combined score; all confirmation subgroup rows are inadequate/descriptive only.",
    }
    if not confirmation_context["all_subgroups_inadequate_descriptive_only"]:
        raise M10SupportError("M10 expected all confirmation subgroups inadequate descriptive-only")

    structural_risks = [
        {
            "risk_id": "longitudinal_modality_absence",
            "description": "Loss of all follow-up longitudinal observations is the largest observed K03 development missing-modality degradation.",
            "evidence_status": "empirical_registry_development_sensitivity",
            "development_evidence": {
                "scenario_id": "S05d_longitudinal_absent",
                "c_index": longitudinal_abs_row["c_index"],
                "delta_vs_clean": longitudinal_abs_row["delta_vs_clean"],
            },
            "unsupported_generalization": "Cannot assert a specific clinical-trial follow-up availability rate or C_trial impact from registry-only data.",
        },
        {
            "risk_id": "prior_history_record_availability",
            "description": "Prior medication/radiotherapy/surgery history summaries are partial-record-dependent; missing history tables do not confirm absence.",
            "evidence_status": "empirical_registry_development_sensitivity",
            "development_evidence": {
                "scenario_id": "S05e_prior_history_absent",
                "c_index": prior_abs_row["c_index"],
                "delta_vs_clean": prior_abs_row["delta_vs_clean"],
            },
            "unsupported_generalization": "Trial prior-history documentation completeness is unknown; cannot claim trial performance preserved.",
        },
        {
            "risk_id": "ecog_availability",
            "description": "ECOG baseline/follow-up recording availability affects performance, including dropout and baseline/follow-up-only patterns.",
            "evidence_status": "empirical_registry_development_sensitivity",
            "development_evidence": {
                "scenarios": [
                    {
                        "scenario_id": r["scenario_id"],
                        "c_index": r["c_index"],
                        "delta_vs_clean": r["delta_vs_clean"],
                    }
                    for r in ecog_rows
                ]
            },
            "unsupported_generalization": "Trial ECOG assessment cadence/completeness is not observed locally; transfer is a hypothesis only.",
        },
        {
            "risk_id": "ecg_and_qol_availability",
            "description": "ECG and quality-of-life absence/modalities are tested individually and jointly as registry missingness sensitivity proxies.",
            "evidence_status": "empirical_registry_development_sensitivity",
            "development_evidence": {
                "scenarios": [
                    {
                        "scenario_id": r["scenario_id"],
                        "c_index": r["c_index"],
                        "delta_vs_clean": r["delta_vs_clean"],
                    }
                    for r in frozen_rows
                    if r["scenario_id"] in {"S05a_ecg_absent", "S05b_qol_absent", "S05c_ecg_and_qol_absent"}
                ]
            },
            "unsupported_generalization": "Does not establish clinical-trial ECG/QoL availability or outcomes.",
        },
        {
            "risk_id": "observation_schedule_shift",
            "description": "Follow-up assessment schedule selection/removal stresses show bounded sensitivity in the accepted registry development stress design.",
            "evidence_status": "empirical_registry_development_hypothetical_schedule_stress",
            "development_evidence": {
                "worst_scenario": sched_worst["scenario_id"],
                "worst_c_index": sched_worst["c_index"],
                "worst_delta_vs_clean": sched_worst["delta_vs_clean"],
                "mean_delta_vs_clean": float(mean_schedule - clean),
            },
            "unsupported_generalization": "Schedule stresses are deterministic selection/removal proxies, not actual hidden clinical-trial schedules.",
        },
        {
            "risk_id": "study_population_mix_and_trial_outcomes_unavailable",
            "description": "Training labels are registry STUDYTYPE=2 only; hidden evaluation includes clinical-trial subjects and no trial outcomes exist locally.",
            "evidence_status": "structural_limitation_not_empirically_testable_locally",
            "development_evidence": None,
            "unsupported_generalization": "C_trial and the official 0.5*C_trial + 0.5*C_registry score are unmeasured; no trial-generalization claim is supported.",
        },
        {
            "risk_id": "subgroup_sparsity_and_pseudo_domain_scope",
            "description": "Clinical pseudo-domain diagnostics are outcome-independent descriptive registry partitions, not trial subgroup evidence.",
            "evidence_status": "empirical_registry_descriptive_pseudo_domain_diagnostics",
            "development_evidence": {
                "eligible_domain_count": len(eligible_domains),
                "insufficient_domain_count": len(insufficient_domains),
                "mean_eligible_c_index": computed_pseudo_mean,
                "range_low": pseudo_worst["mean_c_index"],
                "range_high": pseudo_best["mean_c_index"],
            },
            "unsupported_generalization": "Sparse or inadequate strata cannot support subgroup claims; labels and multiplicity are not a prospective subgroup analysis.",
        },
        {
            "risk_id": "public_leaderboard_and_external_evidence",
            "description": "Owner-reported public leaderboard score 0.70 is supplementary external evidence on a mixed hidden population with unknown composition.",
            "evidence_status": "supplementary_external_evidence_only",
            "development_evidence": None,
            "unsupported_generalization": "Never a tuning oracle or proof of trial/registry component performance; public/private split uncertainty applies.",
        },
        {
            "risk_id": "confirmation_non_independence_after_future_full_refit",
            "description": "If a later authorized K04 fits all 1,146 labeled patients, the 172 confirmation patients enter training and are no longer an independent holdout.",
            "evidence_status": "prospective_protocol_limitation_not_executed_in_m10",
            "development_evidence": None,
            "unsupported_generalization": "Previously reported confirmation C-index cannot be treated as unbiased for a full-data refit model; future validation requires separate design.",
        },
    ]

    return {
        "schema_version": "m10-robustness-and-failure-modes-v1",
        "milestone": "M10",
        "config_sha256": config_sha,
        "scope": "Stage D reuse of accepted K03 development robustness, schedule-stress and eligible pseudo-domain evidence; no new stress optimization or confirmation access.",
        "development_clean_primary_c_index": clean,
        "development_frozen_stress": {
            "scenario_count": len(frozen_rows),
            "mean_c_index": mean_frozen,
            "mean_delta_vs_clean": float(mean_frozen - clean),
            "worst_scenario": worst_row["scenario_id"],
            "worst_c_index": worst_row["c_index"],
            "worst_delta_vs_clean": worst_row["delta_vs_clean"],
            "best_scenario": best_row["scenario_id"],
            "best_c_index": best_row["c_index"],
            "best_delta_vs_clean": best_row["delta_vs_clean"],
            "ranked_by_degradation": ranked_frozen,
            "scenarios": {r["scenario_id"]: r for r in frozen_rows},
            "cross_check_original_k03_report_max_abs_diff": float(max_orig_diff),
        },
        "most_consequential_missing_modalities": ranked_frozen[:5],
        "ecog_availability_sensitivity": {
            "scenarios": ecog_rows,
            "worst_scenario": min(ecog_rows, key=lambda r: (r["c_index"], r["scenario_id"]))["scenario_id"],
            "worst_delta_vs_clean": min(r["delta_vs_clean"] for r in ecog_rows),
        },
        "prior_history_availability_sensitivity": prior_abs_row,
        "longitudinal_absence_sensitivity": longitudinal_abs_row,
        "schedule_sensitivity": {
            "scenario_count": len(schedule_rows),
            "mean_c_index": mean_schedule,
            "mean_delta_vs_clean": float(mean_schedule - clean),
            "worst_scenario": sched_worst["scenario_id"],
            "worst_c_index": sched_worst["c_index"],
            "worst_delta_vs_clean": sched_worst["delta_vs_clean"],
            "best_scenario": sched_best["scenario_id"],
            "best_c_index": sched_best["c_index"],
            "best_delta_vs_clean": sched_best["delta_vs_clean"],
            "ranked_by_degradation": ranked_schedule,
            "scenarios": {r["scenario_id"]: r for r in schedule_rows},
        },
        "eligible_clinical_subgroup_pseudo_domain_performance": {
            "interpretation": "Outcome-independent clinical pseudo-domains evaluated within-domain on registry development folds; descriptive registry diagnostics only, not clinical-trial subgroup evidence.",
            "eligible_domain_count": len(eligible_domains),
            "mean_eligible_c_index": computed_pseudo_mean,
            "reported_mean_eligible_c_index": reported_pseudo_mean,
            "best_domain": pseudo_best["domain"],
            "best_domain_c_index": pseudo_best["mean_c_index"],
            "worst_domain": pseudo_worst["domain"],
            "worst_domain_c_index": pseudo_worst["mean_c_index"],
            "domains": eligible_domains,
            "insufficient_domains": insufficient_domains,
        },
        "structural_study_shift_risks": structural_risks,
        "committed_confirmation_aggregate_context": confirmation_context,
        "empirical_vs_unsupported_claim_boundaries": {
            "empirical_scope": [
                "Frozen 15-fold development registry sensitivity to predeclared stress scenarios",
                "Deterministic selection/removal schedule stress diagnostics on frozen registry folds",
                "Outcome-independent within-domain pseudo-domain registry diagnostics",
                "Owner-reported public leaderboard score as supplementary external evidence only",
                "Previously committed single-batch confirmation registry aggregate from M9.4B",
            ],
            "not_supported": [
                "Clinical-trial performance or C_trial value",
                "Official combined score estimate",
                "Causal effects of any feature or modality",
                "Treatment recommendations or clinical deployment claims",
                "Transfer guarantee under unseen trial documentation schedules or populations",
            ],
        },
        "limitations": [
            "Registry-only outcomes; no trial labels exist locally and hidden test outcomes are unavailable.",
            "Pseudo-domain and subgroup analyses are descriptive and not powered prospective claims.",
            "Schedule stresses use deterministic selection/removal of existing records, not actual trial schedules.",
            "Previously committed confirmation stress aggregates are conditional on the single authorized M9.4B access; no additional confirmation access or scoring is performed in M10.",
            "C-index differences do not imply causal feature effects; permutation/importance associations are predictive only.",
        ],
    }


# ---------------------------------------------------------------------------
# Stage E production-readiness assessment


def build_production_readiness_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    stage_a_summary: Mapping[str, Any],
    verified_counts: Mapping[str, Any],
    installed_environment: Mapping[str, Any],
    measured_resources: Mapping[str, Any],
    protected_summary: Mapping[str, Any],
) -> dict[str, Any]:
    contract = config["production_readiness_contract"]
    planned = contract["planned_k04_training_population"]
    if (
        int(verified_counts["total_labeled_patients"]) != int(planned["total_labeled_patients"])
        or int(verified_counts["observed_events"]) != int(planned["observed_events"])
        or int(verified_counts["right_censored_observations"]) != int(planned["right_censored_observations"])
    ):
        raise M10SupportError("M10 K04 verified population counts differ from locked contract")
    sums = verified_counts.get("consistency_sums", {})
    if not all(bool(v) for v in sums.values()):
        raise M10SupportError("M10 K04 population count consistency checks failed")
    deps_expected = dict(contract["deployment_dependencies"]["required_packages"])
    packages = dict(installed_environment.get("packages", {}))
    if packages != deps_expected:
        raise M10SupportError("M10 installed deployment package versions differ from locked pins")
    if installed_environment.get("python_minor_series_ok") is not True:
        raise M10SupportError("M10 Python version outside locked series")
    kernel = config["selected_architecture"]
    report = {
        "schema_version": "m10-production-readiness-v1",
        "milestone": "M10",
        "config_sha256": config_sha,
        "readiness_status": "READY_FOR_SEPARATE_K04_FULL_DATA_REFIT_AUTHORIZATION_WITH_DOCUMENTED_LIMITATIONS",
        "full_data_refit_executed_in_m10": False,
        "kaggle_notebook_generated_in_m10": False,
        "submission_created_in_m10": False,
        "selected_architecture_locked": {
            "candidate_id": kernel["candidate_id"],
            "k03_config_sha256": kernel["k03_config_sha256"],
            "component_order": list(kernel["component_order"]),
            "component_m7_ids": dict(kernel["component_m7_ids"]),
            "component_model_kinds": dict(kernel["component_model_kinds"]),
            "component_feature_specs": dict(kernel["component_feature_specs"]),
            "ensemble_weight_rule": kernel["ensemble_weight_rule"],
            "component_weights": dict(kernel["ensemble_weights"]),
            "normalization": dict(kernel["normalization"]),
            "risk_direction": kernel["risk_direction"],
            "production_model_fingerprints": dict(kernel["production_model_fingerprints"]),
        },
        "stage_a_and_integrity_verification": dict(stage_a_summary),
        "planned_k04_training_contract": {
            "planned_training_population": dict(planned),
            "verified_counts": dict(verified_counts),
            "current_locked_k03_fit_partition_patients": int(contract["current_locked_k03_fit_partition_patients"]),
            "confirmation_partition_patients_becoming_training_members": int(
                contract["confirmation_partition_patients_becoming_training_members"]
            ),
            "only_training_population_and_learned_parameters_change": True,
            "allowed_changes_after_full_data_refit": list(contract["allowed_changes_after_full_data_refit"]),
            "forbidden_changes": list(contract["forbidden_changes"]),
            "confirmation_patients_become_non_independent_after_refit": True,
            "previously_recorded_confirmation_estimate_remains_independent_for_refit_model": False,
            "confirmation_non_independence_note": str(
                contract["confirmation_non_independence_note"]
            ),
            "requires_separate_milestone_owner_authorization": True,
            "planned_refit_notes": [
                "Plan one deterministic full-data fit of each locked component on all 1,146 labeled registry patients only after separate Owner authorization for K04.",
                "Recompute training-only preprocessing parameters, model parameters, training-reference raw score distributions and empirical-CDF normalization references from that full training population only.",
                "Do not perform CV grid search, feature selection, hyperparameter/weight changes or outer-fold model averaging in K04.",
                "Preserve accepted feature definitions, objective functions, fixed boosting budget, pairwise-ranking regularization, component order and equal 1/3 weights.",
                "After refit, the 172 previously held-out confirmation patients are training members and no longer constitute an independent holdout; report that limitation explicitly.",
            ],
        },
        "deployment_dependencies": {
            "expected_python_series": contract["deployment_dependencies"]["python"],
            "installed_python": installed_environment["python"],
            "required_packages_pinned": deps_expected,
            "installed_packages": packages,
            "all_pinned_dependencies_match": True,
            "xgboost_cpu_backend_used": True,
            "lifelines_required_for_deployment": False,
            "torch_or_scikit_survival_required": False,
            "expected_runtime_environment": dict(contract["expected_runtime_environment"]),
            "dependency_notes": [
                "Components A and B use native CPU XGBoost (xgboost-cpu==3.5.0) with hist trees, device=cpu and fixed nthread=2.",
                "Component C uses NumPy/SciPy L-BFGS pairwise survival ranking; feature construction/preprocessing use NumPy and pandas.",
                "Actual Kaggle/cloud dependency availability and runtime are not verified in M10 and require separate release verification.",
            ],
        },
        "measured_local_resource_assessment": dict(measured_resources),
        "expected_cpu_gpu_needs_for_k04": {
            "cpu_only_sufficient": True,
            "gpu_required": False,
            "expected_memory_profile": "Low-to-moderate CPU memory; measured local production development fit and 15-fold audit are far below the local 10 GiB process-tree target.",
            "expected_runtime_profile": "CPU-only fit is expected to scale modestly with 1,146 vs 974 training rows; exact full-data runtime is not claimed until an authorized K04 run.",
            "model_device_configuration": {"xgboost_device": "cpu", "tree_method": "hist", "component_A_B_nthread": 2},
        },
        "protected_evidence_verification": dict(protected_summary),
        "readiness_checks": {
            "population_counts_verified": True,
            "k03_architecture_locked": True,
            "only_allowed_changes_documented": True,
            "confirmation_non_independence_recorded": True,
            "dependencies_pinned_and_locally_verified": True,
            "gpu_not_required": True,
            "no_full_data_refit_executed": True,
            "no_notebook_generated": True,
            "no_confirmation_reaccess": True,
            "all_checks_passed": True,
        },
        "required_future_authorization_and_prerequisites": [
            "Separate Architect review and Owner authorization for K04 full-data refit.",
            "Create a separate locked K04 configuration explicitly authorizing fit on all 1,146 labeled patients with unchanged model families, features, hyperparameters, objectives and weights.",
            "Regenerate any future submission notebook only from the exact authorized K04 commit/config under the established human-readable notebook architecture; M10 generates none.",
            "Re-verify pinned deployment dependencies in the target runtime before release.",
            "Record that the previous 172-patient confirmation estimate is no longer an independent holdout for the refitted model and that trial-component performance remains unmeasured.",
        ],
        "limitations": [
            "This is a readiness assessment, not an executed full-data refit; learned K04 parameters and normalization references do not yet exist.",
            "Local CPU timing/memory measurements are environment-specific and not cloud guarantees.",
            "After full-data refit the previously known confirmation C-index becomes in-sample/non-independent and must not be reported as independent validation.",
            "Registry-only outcomes and lack of trial labels continue to limit any combined-score or clinical-generalization claim.",
        ],
    }
    return report
