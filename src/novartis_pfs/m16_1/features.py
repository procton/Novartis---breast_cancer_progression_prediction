"""Locked feature definitions and fold-local preprocessing helpers for M16.1."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m14b.k03 import k03_preprocessing_config
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingError
from novartis_pfs.m16.eb import IndependentEBModel
from novartis_pfs.m16_1.config import (
    CHANNELS,
    CHANNEL_ORIENTATION,
    DAY_MAX,
    DAY_MIN,
    INDEPENDENT_BASIS,
    M16_1_MILESTONE,
    M16_1_REPORT_SCHEMA,
    PANEL_ORDER,
    REPORT_DATE,
)


class FeatureError(RuntimeError):
    """Invalid M16.1 feature/preprocessing contract."""


def build_candidate_preprocessor(
    raw_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    *,
    candidate_label: str,
) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = [str(c) for c in raw_columns]
    if len(set(cols)) != len(cols):
        raise FeatureError(f"Duplicate raw columns for {candidate_label}")
    kinds: dict[str, str] = {}
    blocks: dict[str, str] = {}
    for col in cols:
        if col in specs:
            kinds[col] = str(specs[col].raw_kind)
            blocks[col] = str(feature_blocks[col])
        elif col in INDEPENDENT_BASIS:
            kinds[col] = "numeric"
            blocks[col] = str(feature_blocks[col])
        else:
            raise FeatureError(f"Unknown raw feature for {candidate_label}: {col}")
    return M5ClinicalPreprocessor(
        kinds,
        cols,
        config=k03_preprocessing_config(),
        feature_blocks=blocks,
        acquisition_sensitive_raw_features=[],
        acquisition_restricted=True,
    )


def group_observations_by_patient(observations: pd.DataFrame) -> dict[str, list[tuple[str, float, float]]]:
    required = {"USUBJID", "channel", "day", "oriented_value"}
    if not required.issubset(observations.columns):
        raise FeatureError("Observations missing required columns")
    grouped: dict[str, list[tuple[str, float, float]]] = {}
    for rec in observations.itertuples(index=False):
        grouped.setdefault(str(rec.USUBJID), []).append(
            (str(rec.channel), float(rec.day), float(rec.oriented_value))
        )
    for pid in grouped:
        grouped[pid].sort(key=lambda z: (z[0], z[1]))
    return grouped


def compute_eb_feature_frame(
    model: IndependentEBModel,
    grouped_observations: Mapping[str, Sequence[tuple[str, float, float]]],
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    ids = [str(p) for p in patient_ids]
    cols = list(INDEPENDENT_BASIS)
    rows = []
    for pid in ids:
        obs_rows = list(grouped_observations.get(pid, []))
        summaries = model.patient_summaries_from_raw_rows(obs_rows)
        vals = [float(summaries["summaries"][name]) for name in cols]
        if not all(np.isfinite(v) for v in vals):
            raise FeatureError(f"Non-finite independent EB feature for patient row in {pid[:4]}...")
        rows.append(vals)
    return pd.DataFrame(rows, columns=cols, index=range(len(ids)))


def build_feature_manifest(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    base_columns: Sequence[str],
    legacy_qol_columns: Sequence[str],
    base_blocks: Mapping[str, str],
    qualification_summary: Mapping[str, Any],
) -> dict[str, Any]:
    specs = m5_feature_specs()
    def _feature_info(col: str) -> dict[str, Any]:
        if col in specs:
            sp = specs[col]
            return {
                "name": col,
                "kind": str(sp.raw_kind),
                "block": str(base_blocks[col]) if col in base_blocks else None,
                "source": "accepted M5 feature factory / K03 compact or QS1/QS2 clinical-value summaries",
            }
        if col in INDEPENDENT_BASIS:
            return {
                "name": col,
                "kind": "numeric",
                "block": "longitudinal_eb",
                "source": "M16 B1 independent empirical Bayes posterior summary (two-feature locked basis)",
            }
        raise FeatureError(f"Unknown feature in manifest: {col}")
    eb_info = {
        "indep_day0_level": {
            "definition": "equal-weight mean across six channels of posterior expected oriented measurement at Day 0 (t=0) from per-channel random-intercept/slope empirical Bayes using each patient's available observations; missing channels use population expectation",
            "orientation_convention": "higher oriented value represents poorer functional health or greater symptom burden (modeling convention only)",
            "primary_predictor": True,
        },
        "indep_change_through_day99": {
            "definition": "equal-weight mean across six channels of posterior expected oriented change from Day 0 to Day 99 (t=1) from the same per-channel empirical Bayes representation; missing channels use population expectation",
            "orientation_convention": "higher oriented value represents poorer functional health or greater symptom burden; higher change may represent worsening",
            "primary_predictor": True,
        },
    }
    manifest = {
        "schema_version": M16_1_REPORT_SCHEMA,
        "milestone": M16_1_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "starting_checkpoint": config["starting_checkpoint"],
        "status": "LOCKED_BEFORE_SURVIVAL_EVALUATION",
        "candidate_panel": list(PANEL_ORDER),
        "measurement_source_contract": {
            "channels": list(CHANNELS),
            "day_window_inclusive": [DAY_MIN, DAY_MAX],
            "orientation_map": CHANNEL_ORIENTATION,
            "actual_observation_days_preserved": True,
            "conflict_handling": config["independent_representation"]["conflict_handling"],
            "orientation_caveat": "Modeling convention only; higher oriented values represent poorer functional health or greater symptom burden; not clinical equivalence or causality.",
        },
        "base_k03_compact_features": {
            "count": len(base_columns),
            "columns": list(base_columns),
            "features": [_feature_info(c) for c in base_columns],
            "preserved_in_all_candidates": True,
        },
        "legacy_qol_control_features": {
            "count": len(legacy_qol_columns),
            "columns": list(legacy_qol_columns),
            "features": [_feature_info(c) for c in legacy_qol_columns],
            "source": "accepted M5 QS1/QS2 clinical-value summaries; added only to M16_1_LEGACY_QOL_CONTROL",
        },
        "independent_eb_features": {
            "count": len(INDEPENDENT_BASIS),
            "columns": list(INDEPENDENT_BASIS),
            "features": eb_info,
            "redundant_feature_excluded": "indep_day99_level = indep_day0_level + indep_change_through_day99 is deliberately excluded from all downstream model inputs",
            "source_model": "exact accepted M16 B1 IndependentEBModel; training-only standardization/population/covariance/noise EM; fold-local fitting on outer-training patients only",
            "posterior_inputs": "each patient's own permitted Day -28..99 observations only; actual treatment of observation times t=day/99; no outcomes used",
            "missing_channel_behavior": "fitted population expectation; never treated as observed normality",
        },
        "candidate_feature_maps": {
            "REF_K03": {"raw_columns": "unchanged accepted K03 components A/B/C definitions", "raw_feature_count": len(base_columns)},
            "M16_1_LEGACY_QOL_CONTROL": {
                "raw_columns": list(base_columns) + list(legacy_qol_columns),
                "raw_feature_count": len(base_columns) + len(legacy_qol_columns),
                "component_a_b_features": "K03 compact 30 + accepted M5 QoL 25",
                "component_c": "unchanged accepted K03 component C",
            },
            "M16_1_INDEPENDENT_EB": {
                "raw_columns": list(base_columns) + list(INDEPENDENT_BASIS),
                "raw_feature_count": len(base_columns) + len(INDEPENDENT_BASIS),
                "component_a_b_features": "K03 compact 30 + two locked independent EB basis features",
                "component_c": "unchanged accepted K03 component C",
            },
        },
        "preprocessing_contract": {
            "policy": "clinical_value_focused",
            "min_raw_support": 5,
            "min_encoded_support": 5,
            "scale": True,
            "winsorization": None,
            "fit_only_on_outer_training_clean_rows": True,
            "validation_stress_features_transformed_with_clean_fitted_preprocessor": True,
            "training_reference_ecdf": "TrainingReferenceECDF fitted only on outer-training raw model predictions per component",
            "s03_input_ablation": "accepted ablate_acquisition_inputs semantics applied to clean encoded validation matrix",
        },
        "forbidden_predictors_verified_absent": {
            "posterior_uncertainty": True,
            "observation_counts": True,
            "visit_frequency": True,
            "missingness_flags": True,
            "observation_day_summaries": True,
            "patient_identifiers_or_technical_metadata": True,
            "additional_latent_dimensions_or_channel_subsets": True,
            "new_aggregation_methods": True,
        },
        "qualification_reference": {
            "independent_model_qualified": bool(qualification_summary.get("independent_model_qualified")),
            "qualified_after_m16_measurement_evidence_before_survival_outcomes": True,
            "m16_negative_gate_preserved": True,
            "joint_branch_closed": True,
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    return manifest
