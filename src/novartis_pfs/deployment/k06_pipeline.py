"""K06 treatment-neutral T02 three-family survival ensemble production pipeline.

Release identifier: K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE.
Implements the accepted M29.1 T02_COMPLETE_BASELINE_THERAPY_ABLATION architecture:
- Component A: treatment-neutral XGBoost survival:AFT on 26 neutral compact features;
- Component B: treatment-neutral XGBoost survival:Cox on 26 neutral compact features
  plus 8 documented M22 B02_BURDEN toxicity features;
- Component C: treatment-neutral projected pairwise Ridge ranking on 141
  F_SHARED_TRANSFER_V2 features after removing all direct/derived baseline therapy
  features and categorical family T, using 15 accepted categorical fields for
  training-only rare encoding, scaling and projection geometry;
- Final N07 prediction = (A_training_reference_ecdf + B_training_reference_ecdf
  + C_raw_risk) / 3. C is never normalized, predictions are never clipped, and
  no study-dependent routing or calibration is implemented.

P3 PriorMED exclusions are applied fail-closed before feature construction. No
patient identifiers, outcomes, study type, row order, file paths or split metadata
are predictors.
"""

from __future__ import annotations

import hashlib
import importlib as _importlib
import importlib.metadata as _importlib_metadata
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
    K03PipelineError,
    sha256_bytes,
    sha256_file,
    sha256_text,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureFactoryError,
    M5FeatureSources,
    M5InferenceSources,
    M5_MAIN_COLUMNS,
    M5_SUPPLEMENTARY_COLUMNS,
    _select_columns,
    _validate_uid_series,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
    m5_feature_specs,
)
from novartis_pfs.m21.categorical import (
    FIELD_NAMES,
    RareCategoricalEncoder,
    build_categorical_field_frame,
)
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m22.config import B02, T05_SCENARIO as M22_T05_SCENARIO, VIEW_COLUMNS as M22_VIEW_COLUMNS
from novartis_pfs.m22.features import make_m22_preprocessor
from novartis_pfs.m22.toxicity import (
    ToxicityRepresentationFactory,
    feature_name_burden,
    parse_toxicity_raw_main,
)
from novartis_pfs.m25r_2.config import P3_ID
from novartis_pfs.m25r_2.eligibility import (
    PRIOR_MED_FEATURE_ORDER,
    PriorMedEligibilityError,
    apply_prior_med_policy,
    build_prior_med_block_with_policy,
    prior_med_temporal_status,
)
from novartis_pfs.m29.config import (
    CATEGORICAL_FAMILY_T,
    DIRECT_THERAPY_FEATURES,
    T02_REMOVED_TRANSFER,
    TREATMENT_ALL,
)
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets

K06_CONFIG_SCHEMA = "k06-treatment-neutral-ensemble-config-v1"
K06_CONFIG_VERSION = "1"
K06_PIPELINE_VERSION = "k06-treatment-neutral-production-refit-v1"
K06_MILESTONE = "K06"
K06_STARTING_CHECKPOINT = "1177057df7ed6352ef1f5fabbfc2031da883ca1d"
K06_RELEASE_ID = "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
K06_CANDIDATE_ID = "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
K06_SELECTED_RESEARCH_CANDIDATE = "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
K06_ACCEPTED_RESEARCH_STATUS = "M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED"

K06_COMPONENT_ORDER = (
    "component_a_aft_neutral",
    "component_b_xgbcox_burden_neutral",
    "component_c_projected_pairwise_rank_neutral",
)
K06_COMPONENT_M23_IDS = ("A0", "B2", "C7")
K06_DEFAULT_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
K06_DEFAULT_SUBMISSION_PATH = "/kaggle/working/submission.csv"
K06_NOTEBOOK_PATH = "notebooks/releases/k06_treatment_neutral_ensemble.ipynb"
K06_MAX_NOTEBOOK_SIZE_BYTES = 900000
K06_PREFERRED_NOTEBOOK_SIZE_BYTES = 700000
K06_KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = ()
K06_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "xgboost")
K06_TOXICITY_ZERO_SUPPORT_COLUMNS: tuple[str, ...] = ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37")
K06_TOXICITY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "CTCCOUNT", "SAECOUNT",
    *[f"CTCSOC_{i}" for i in range(1, 18)],
    *[f"CTCHLG_{i}" for i in range(1, 26)],
    *[f"SAESOC_{i}" for i in range(1, 18)],
    *[f"SAEHLG_{i}" for i in range(1, 42) if i not in (13, 22)],
)
K06_MAIN_SELECT_COLUMNS: tuple[str, ...] = (
    *M5_MAIN_COLUMNS,
    *K06_TOXICITY_ZERO_SUPPORT_COLUMNS,
    "THERAPY5",
)
K06_REQUIRED_NATIVE_IMPORT_CHECKS = (
    "numpy.char",
    "numpy.linalg.svd",
    "numpy.linalg.pinv",
    "scipy.linalg.cholesky",
    "scipy.optimize.minimize",
    "scipy.special.expit",
    "xgboost.DMatrix",
    "xgboost.train",
    "xgboost survival:cox",
    "xgboost survival:aft",
)
K06_RUNTIME_PROFILE_REGISTRY_PATH = "configs/kaggle_native_runtime_profile_registry.json"
K06_RUNTIME_PROFILE_REGISTRY_FILE_SHA256 = "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
K06_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256 = "c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb"
K06_SUBMISSION_COLUMNS = ("USUBJID", "prediction")
K06_TRAINING_TOTAL_PATIENTS = 1146
K06_TRAINING_EVENTS = 606
K06_TRAINING_CENSORED = 540
K06_TRAINING_STUDY_TYPE = "2"
K06_MIN_PROGRESSDAY_GT_DAYS = 99.0
K06_TRAINING_MEMBERSHIP_SHA256 = "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS = 172
K06_DEV_PATIENTS = 974
K06_DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
K06_DEV_EVENTS = 515
K06_DEV_CENSORED = 459
K06_RANK_ABS_TOL = 1e-10
K06_RANK_REL_TOL = 1e-10
K06_RARE_SUPPORT_MIN = 20
K06_PROJECTION_NEAR_THRESHOLDS = (0.95, 0.999, 0.9999)
K06_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE = 0.002
K06_CROSS_TOLERANCE_SPEARMAN_MIN = 0.999
K06_SAME_RUNTIME_TOLERANCE = 1e-12
K06_DEVELOPMENT_PARITY_PRIMARY = 0.6537023243669238
K06_DEVELOPMENT_PARITY_PRIMARY_TOL = 1e-10
K06_DEVELOPMENT_PARITY_PREDICTION_TOL = 1e-10
K06_ORACLE_ARTIFACTS_ROOT = "artifacts/m29_1/m29_1-e83fc8a06bc5cab3"
K06_SENTINEL_SCENARIOS = (
    "K01_S_ECOG_DROPOUT",
    "S05d_longitudinal_absent",
    "M12C_S_TOXICITY_ABSENT",
    "S05e_prior_history_absent",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "T05_RARE_DETAIL_PRUNED",
    "S03_input_ablation",
)
K06_RUNTIME_FAILURE_ACTION = (
    "Stop immediately, leave Kaggle Install dependencies completely empty, do not "
    "install, replace, upgrade or downgrade any native package, use only a K06 "
    "verified native runtime profile, and request Architect review."
)
K06_TRAINING_FILE_SHA256: dict[str, str] = {
    "train.csv": "8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56",
    "train/ECG.csv": "0193c52418ffa381ff161a1ee263689386eb038ccccdf65a2ce09852b1342772",
    "train/ECOG.csv": "a20716377bd8ae813aaa6369cc09aa7032bf793400220699e6952c9a9106642e",
    "train/PriorMED.csv": "425d19dcfef6ef94d63499460e4730479c611e77a4a20db5759b04f06b19022d",
    "train/PriorRAD.csv": "3da4a3c61bcd38ab2fa4cebeef14728ac3642e27e0dcf5573a5abe53892a4746",
    "train/PriorSUR.csv": "18cb2bd4e233d0ffe4e315cb0593536d5c65b86c5723374e50e9d20aea20e50b",
    "train/QS1.csv": "789b95703a738f657231423540a9542b68e79a0b94b74db8663118aceeca083f",
    "train/QS2.csv": "d2b7b70f413250ce87d7ea21839b1219839b3b7a0777ac28747634559c39a274",
    "train/VS.csv": "6ac931bf1a38c4134df9349fee93f1d74fb75200600a3037aa03b05702924613",
}
K06_BURDEN_COLUMNS = tuple(feature_name_burden())
K06_COMPACT_NEUTRAL_COLUMNS = tuple(
    c for c in (
        "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
        "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
        "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
        "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
        "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
        "histologic_grade_ordinal", "histologic_grade_unknown", "ecog_baseline",
        "ecog_latest", "ecog_change", "ecog_best", "ecog_worst", "ecog_improved", "ecog_worsened",
    )
    if c not in set(DIRECT_THERAPY_FEATURES)
)
K06_TRANSFER_T02_COLUMNS = (
    'age_group', 'menopausal_status', 'ethnicity', 'stage_initial', 'stage_baseline',
    'time_since_initial_diagnosis_days', 'metastatic_indicator', 'locoregional_indicator', 'metastatic_location_slot_1', 'metastatic_location_slot_2',
    'metastatic_location_slot_3', 'metastatic_location_slot_4', 'metastatic_location_slot_5', 'metastatic_location_slot_6', 'receptor_status_slot_1',
    'receptor_status_slot_2', 'receptor_status_slot_3', 'histologic_grade_ordinal', 'histologic_grade_unknown', 'metastatic_site_count',
    'stage_initial_baseline_gap', 'age_group_x_metastatic', 'ecog_baseline', 'ecog_latest', 'ecog_change',
    'ecog_best', 'ecog_worst', 'ecog_improved', 'ecog_worsened', 'vs_hrtrate_baseline',
    'vs_hrtrate_latest', 'vs_hrtrate_change', 'vs_diabp_baseline', 'vs_diabp_latest', 'vs_diabp_change',
    'vs_sysbp_baseline', 'vs_sysbp_latest', 'vs_sysbp_change', 'vs_weight_baseline', 'vs_weight_latest',
    'vs_weight_change', 'vs_height_baseline', 'vs_bmi_baseline', 'vs_bmi_latest', 'vs_bmi_change',
    'vs_pulse_pressure_baseline', 'vs_pulse_pressure_latest', 'vs_pulse_pressure_change', 'vs_hrtrate_rel_change_pct', 'vs_hrtrate_slope_per_day',
    'vs_hrtrate_median', 'vs_diabp_rel_change_pct', 'vs_diabp_slope_per_day', 'vs_diabp_median', 'vs_sysbp_rel_change_pct',
    'vs_sysbp_slope_per_day', 'vs_sysbp_median', 'vs_weight_rel_change_pct', 'vs_weight_slope_per_day', 'vs_weight_median',
    'vs_weight_min', 'vs_weight_max', 'qs1_global_health_baseline', 'qs1_global_health_latest', 'qs1_global_health_change',
    'qs1_function_baseline', 'qs1_function_latest', 'qs1_function_change', 'qs1_symptom_burden_baseline', 'qs1_symptom_burden_latest',
    'qs1_symptom_burden_change', 'qs1_global_health_worst', 'qs1_global_health_best', 'qs1_function_worst', 'qs1_function_best',
    'qs1_symptom_burden_worst', 'qs1_symptom_burden_best', 'qs2_symptoms_baseline', 'qs2_symptoms_latest', 'qs2_symptoms_change',
    'qs2_function_baseline', 'qs2_function_latest', 'qs2_function_change', 'qs2_symptoms_worst', 'qs2_symptoms_best',
    'qs2_function_worst', 'qs2_function_best', 'ecg_qtcftime_baseline', 'ecg_qtcftime_latest', 'ecg_qtcftime_change',
    'ecg_qtinterv_baseline', 'ecg_qtinterv_latest', 'ecg_qtinterv_change', 'ecg_qtc_category_baseline', 'ecg_qtc_category_latest',
    'ecg_rrinterv_baseline', 'ecg_rrinterv_latest', 'ecg_rrinterv_change', 'ecg_egheartrat_baseline', 'ecg_egheartrat_latest',
    'ecg_egheartrat_change', 'priormed_class_1', 'priormed_class_2', 'priormed_class_3', 'priormed_class_4',
    'priormed_class_5', 'priormed_class_6', 'priormed_recorded_class_count', 'priormed_setting_adjuvant', 'priormed_setting_neoadjuvant',
    'priormed_setting_other', 'priormed_response_favorable', 'priormed_response_progression', 'priormed_response_stable', 'priormed_reason_progression_induced',
    'priormed_valid_duration_max_days', 'priormed_valid_duration_median_days', 'priormed_days_since_latest_known_end', 'priormed_days_since_earliest_known_start', 'priorrad_recorded_start_day_count',
    'priorrad_distinct_location_count', 'priorrad_multiple_recorded_locations', 'priorrad_setting_adjuvant', 'priorrad_setting_neoadjuvant', 'priorrad_setting_other',
    'priorrad_location_1', 'priorrad_location_2', 'priorrad_location_3', 'priorrad_location_4', 'priorrad_location_5',
    'priorrad_location_6', 'priorrad_valid_duration_max_days', 'priorrad_valid_duration_median_days', 'priorrad_days_since_latest_known_end', 'priorrad_days_since_earliest_known_start',
    'priorsurgery_recorded_day_count', 'priorsurgery_days_since_latest_surgery', 'priorsurgery_residual_no_disease', 'priorsurgery_residual_yes_disease', 'priorsurgery_residual_not_applicable_98',
    'priorsurgery_residual_unknown_99',
)
K06_CATEGORICAL_T02_FIELDS = tuple(
    c for c in FIELD_NAMES if c not in set(CATEGORICAL_FAMILY_T)
)
K06_BURDEN_RAW_COLUMNS = K06_COMPACT_NEUTRAL_COLUMNS + K06_BURDEN_COLUMNS
K06_PROHIBITED_FEATURE_TOKENS = (
    "USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY",
    "qrsinterv", "printerv", "qrs_", "pr_",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5", "therapy_class_",
)
K06_EXCLUDED_TREATMENT_LINEAGE = tuple(sorted(set(DIRECT_THERAPY_FEATURES) | set(T02_REMOVED_TRANSFER) | set(CATEGORICAL_FAMILY_T) | set(TREATMENT_ALL)))
K06_CONFIG_FILE_SHA256 = "056a715a5e0f69d9e9790d55ae3017fd58055dc9df94485912f94b8c05019f9b"
K06_CONFIG_CANONICAL_SHA256 = "175fa788fb9f69d425d06ddf70eeeaff48dc4eba8293850dfc790fb0108e0379"
K06_SCIENTIFIC_DEFINITION_SHA256 = "fc5600f320807128cc8d0a45991a327315d431aee09283ef9165f5ec75a7b318"


class K06PipelineError(K03PipelineError):
    """Invalid K06 configuration, input, fit, temporal or inference state."""


class K06TemporalIntegrityError(K06PipelineError):
    """Explicit future/invalid timing detected in a K06 production feature path."""


class K06RuntimeProfileError(K06PipelineError):
    """Actual native runtime does not match a K06-verified profile."""


@dataclass
class K06ComponentArtifact:
    component_id: str
    m23_component_id: str
    family: str
    model_kind: str
    raw_feature_columns: tuple[str, ...]
    encoded_feature_columns: tuple[str, ...] | None
    preprocessor: Any
    extra_transform: Any
    model: Any
    model_params: dict[str, Any]
    diagnostics: dict[str, Any]
    model_fingerprint: str
    training_raw_predictions: np.ndarray
    normalizer: TrainingReferenceECDF | None
    normalization_mode: str
    training_reference_sorted: np.ndarray | None
    training_reference_fingerprint: str | None
    projection_B: np.ndarray | None = None
    projection_stats: dict[str, Any] | None = None
    projection_fingerprint: str | None = None
    coefficient_names: tuple[str, ...] | None = None
    coefficient_array: np.ndarray | None = None
    coefficient_fingerprint: str | None = None
    feature_manifest: dict[str, Any] = field(default_factory=dict)
    categorical_columns: tuple[str, ...] | None = None
    rare_encoder: Any = None
    scaler: Any = None


@dataclass
class K06TrainingArtifact:
    config: dict[str, Any]
    training_ids: tuple[str, ...]
    training_membership_sha256: str
    training_target_counts: dict[str, int]
    training_study_type_counts: dict[str, int]
    training_file_hashes_verified: bool
    training_file_sha256: dict[str, str]
    components: dict[str, K06ComponentArtifact]
    temporal_audit: dict[str, Any]
    treatment_lineage: dict[str, Any]
    full_data_fit: bool = True
    fit_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class K06InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    component_raw_predictions: dict[str, np.ndarray]
    component_normalized_or_n07_scores: dict[str, np.ndarray]
    ensemble_predictions: np.ndarray
    validation_summary: dict[str, Any]
    component_inference_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class K06RunResult:
    training: K06TrainingArtifact
    inference: K06InferenceResult
    submission_path: str | None
    submission_summary: dict[str, Any]
    sample_submission_summary: dict[str, Any]


@dataclass
class K06Frames:
    ids: tuple[str, ...]
    compact: pd.DataFrame
    transfer_p3: pd.DataFrame
    raw_main: pd.DataFrame
    categorical: pd.DataFrame
    compact_blocks: dict[str, str]
    transfer_blocks: dict[str, str]
    temporal_audit: dict[str, Any]
    p3_metadata: dict[str, Any]


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def k06_scientific_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "release_identifier": config.get("release_identifier"),
        "selected_research_candidate": config.get("selected_research_candidate"),
        "component_order": list(config.get("component_order", [])),
        "components": config.get("components", {}),
        "preprocessing": config.get("preprocessing", {}),
        "normalization": config.get("normalization", {}),
        "treatment_neutrality": config.get("treatment_neutrality", {}),
        "temporal_policy": config.get("temporal_policy", {}),
    }


def k06_scientific_definition_sha256(config: Mapping[str, Any]) -> str:
    return sha256_text(_canonical_json(k06_scientific_payload(config)))


def _k06_prep_config() -> M5PreprocessingConfig:
    return M5PreprocessingConfig(
        policy="clinical_value_focused", min_raw_support=5, min_encoded_support=5,
        constant_tolerance=1e-12, scale=True, winsorize_quantiles=None,
    )


def make_k06_compact_preprocessor(compact_columns: Sequence[str], compact_blocks: Mapping[str, str]) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = [str(c) for c in compact_columns]
    missing = [c for c in cols if c not in compact_blocks]
    if missing:
        raise K06PipelineError(f"Missing compact block metadata: {missing[:5]}")
    return M5ClinicalPreprocessor(
        {c: str(specs[c].raw_kind) for c in cols}, cols,
        config=_k06_prep_config(),
        feature_blocks={c: str(compact_blocks[c]) for c in cols},
        acquisition_sensitive_raw_features=[], acquisition_restricted=True,
    )


def make_k06_transfer_preprocessor(columns: Sequence[str], blocks: Mapping[str, str]) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = [str(c) for c in columns]
    missing = [c for c in cols if c not in blocks]
    if missing:
        raise K06PipelineError(f"Missing transfer block metadata: {missing[:5]}")
    return M5ClinicalPreprocessor(
        {c: str(specs[c].raw_kind) for c in cols}, cols,
        config=_k06_prep_config(),
        feature_blocks={c: str(blocks[c]) for c in cols},
        acquisition_sensitive_raw_features=[], acquisition_restricted=True,
    )


def _text_series(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    return obj.where(obj.notna(), "").astype(str).str.strip()


def _validate_day_column(series: pd.Series, column: str, *, context: str, allow_blank: bool, reject_gt: float | None = 99.0) -> dict[str, Any]:
    txt = _text_series(series)
    num = pd.to_numeric(txt, errors="coerce")
    bad_text = bool(((txt != "") & num.isna()).any())
    if bad_text:
        raise K06TemporalIntegrityError(f"{context}: {column} contains non-numeric nonblank values")
    blank_count = int((txt == "").sum())
    if not allow_blank and blank_count > 0:
        raise K06TemporalIntegrityError(f"{context}: {column} contains blank required timestamps ({blank_count} rows)")
    nonfinite = bool((~np.isfinite(num.to_numpy(dtype=float)) & (txt != "").to_numpy()).any())
    if nonfinite:
        raise K06TemporalIntegrityError(f"{context}: {column} contains non-finite timestamps")
    if reject_gt is None:
        gt_count = 0
    else:
        gt_mask = num > float(reject_gt)
        gt_count = int(gt_mask.sum())
        if gt_count > 0:
            raise K06TemporalIntegrityError(
                f"{context}: {column} >{float(reject_gt):g} rejected before feature construction ({gt_count} rows)"
            )
    return {
        "column": column, "rows": int(len(series)), "blank_rows": blank_count,
        "gt_99_rejected_rows": gt_count,
        "min_day": float(num.min()) if num.notna().any() else None,
        "max_day": float(num.max()) if num.notna().any() else None,
    }


def _validate_k06_temporal_tables(sources: Any, p3_metadata: Mapping[str, Any]) -> dict[str, Any]:
    main = sources.main_source
    supp = sources.supplementary_sources
    if "STAGEINITDAY" not in main.columns:
        raise K06TemporalIntegrityError("main table missing STAGEINITDAY for temporal validation")
    stage = _validate_day_column(main["STAGEINITDAY"], "STAGEINITDAY", context="main", allow_blank=True, reject_gt=99.0)
    prior_specs = {
        "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY"),
        "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY"),
        "PriorSUR": ("SURGERYDAY", None),
    }
    prior_summary = {}
    for table, (sc, ec) in prior_specs.items():
        frame = supp.get(table)
        if frame is None:
            raise K06TemporalIntegrityError(f"missing supplementary table for temporal validation: {table}")
        required = [sc] + ([ec] if ec is not None else [])
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise K06TemporalIntegrityError(f"{table} missing temporal columns: {missing}")
        start = _validate_day_column(frame[sc], sc, context=table, allow_blank=True, reject_gt=99.0)
        end = _validate_day_column(frame[ec], ec, context=table, allow_blank=True, reject_gt=None) if ec is not None else None
        prior_summary[table] = {
            "rows": int(len(frame)), "start_column": sc, "start_blank_rows": int(start["blank_rows"]),
            "explicit_future_start_rejected_rows": int(start["gt_99_rejected_rows"]),
            "end_column": ec, "end_blank_rows": int(end["blank_rows"]) if end else None,
            "end_known_ongoing_gt_99_rows": int(((pd.to_numeric(_text_series(frame[ec]), errors="coerce") > 99.0) & (_text_series(frame[ec]) != "")).sum()) if ec is not None else None,
            "unknown_timing_retained_fail_closed_masked_where_prohibited": True,
        }
    longitudinal = {}
    for table, cols in LONGITUDINAL_COLUMNS.items():
        frame = supp.get(table)
        if frame is None:
            raise K06TemporalIntegrityError(f"missing longitudinal table for temporal validation: {table}")
        day_col = cols[1]
        if len(frame) == 0:
            longitudinal[table] = {"rows": 0, "day_column": day_col, "blank_rows": 0, "gt_99_rejected_rows": 0}
            continue
        if day_col not in frame.columns:
            raise K06TemporalIntegrityError(f"{table} missing day column {day_col}")
        longitudinal[table] = _validate_day_column(frame[day_col], day_col, context=table, allow_blank=False, reject_gt=99.0)
    return {
        "status": "PASS",
        "policy_id": "k06_fail_closed_p3_temporal_v1",
        "p3_prior_med_policy": dict(p3_metadata),
        "stageinitday": stage,
        "prior_tables": prior_summary,
        "longitudinal_tables": longitudinal,
        "explicit_future_information_rejected": True,
        "day_99_included": True,
        "day_100_plus_rejected": True,
        "unknown_prior_timing_retained_with_p3_exclusions": True,
        "no_silent_feature_removal": True,
        "source_main_row_count": int(len(main)),
    }


def _with_transformed_prior(sources: Any, transformed_prior: pd.DataFrame) -> Any:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    supp["PriorMED"] = transformed_prior.reset_index(drop=True).copy(deep=True)
    if isinstance(sources, M5FeatureSources):
        legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
        return M5FeatureSources(
            main_source=sources.main_source.copy(deep=True),
            supplementary_sources=supp,
            targets=sources.targets,
            alignment=sources.alignment,
            metadata=sources.metadata,
            m4_legacy_supplementary_sources=legacy,
        )
    return M5InferenceSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        alignment=sources.alignment,
        metadata=sources.metadata,
        original_order_ids=sources.original_order_ids,
    )


def _drop_treatment_columns(frame: pd.DataFrame, removed: Sequence[str], label: str) -> pd.DataFrame:
    removed_set = set(str(c) for c in removed)
    cols = [str(c) for c in frame.columns]
    missing = removed_set - set(cols)
    if missing:
        raise K06PipelineError(f"{label} missing expected treatment columns: {sorted(missing)}")
    out = frame.loc[:, [c for c in cols if c not in removed_set]].copy(deep=True)
    if list(out.columns) != [c for c in cols if c not in removed_set] or len(out) != len(frame):
        raise K06PipelineError(f"{label} treatment ablation column selection mismatch")
    return out.reset_index(drop=True)


def _restrict_toxicity_raw(raw_main: pd.DataFrame, ids: Sequence[str]) -> pd.DataFrame:
    qids = [str(p) for p in ids]
    if not isinstance(raw_main, pd.DataFrame) or "USUBJID" not in raw_main.columns:
        raise K06PipelineError("raw_main missing USUBJID")
    missing = [c for c in K06_TOXICITY_REQUIRED_COLUMNS if c not in raw_main.columns]
    if missing:
        raise K06PipelineError(f"raw_main missing required toxicity columns: {missing[:8]}")
    work = raw_main.copy(deep=True)
    work["USUBJID"] = work["USUBJID"].astype(str)
    if work["USUBJID"].duplicated().any():
        raise K06PipelineError("raw_main contains duplicate USUBJID")
    if set(work["USUBJID"]) != set(qids):
        raise K06PipelineError("raw_main patient ID set differs from requested IDs")
    work = work.set_index("USUBJID").loc[qids].reset_index()
    return work.loc[:, ["USUBJID", *K06_TOXICITY_REQUIRED_COLUMNS]].reset_index(drop=True)


def build_k06_frames_from_sources(
    sources: M5FeatureSources | M5InferenceSources,
    *,
    raw_main: pd.DataFrame,
) -> K06Frames:
    ids = [str(p) for p in sources.alignment.patient_ids]
    raw_prior_original = sources.supplementary_sources.get("PriorMED")
    if raw_prior_original is None:
        raw_prior_original = pd.DataFrame(columns=["USUBJID", *PRIOR_MED_FEATURE_ORDER])
    try:
        if len(raw_prior_original) > 0:
            status = prior_med_temporal_status(raw_prior_original)
            future_linked = int(status["counts"].get("future_end_with_linked_rows", 0))
            if future_linked > 0:
                raise K06TemporalIntegrityError(
                    f"Explicit future PriorMED end >99 with nonblank linked response/reason rejected before feature construction (rows={future_linked})"
                )
        transformed_prior, p3_meta = apply_prior_med_policy(raw_prior_original, P3_ID)
    except PriorMedEligibilityError as exc:
        raise K06TemporalIntegrityError(f"P3 PriorMED eligibility failure: {exc}") from exc
    sources_p3 = _with_transformed_prior(sources, transformed_prior)
    temporal_audit = _validate_k06_temporal_tables(sources_p3, p3_meta)
    latest = isinstance(sources_p3, M5FeatureSources)
    if latest:
        compact_ds = build_m5_feature_dataset(sources_p3, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
        transfer_ds = build_m5_feature_dataset(sources_p3, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    else:
        compact_ds = build_m5_inference_features(sources_p3, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
        transfer_ds = build_m5_inference_features(sources_p3, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    if [str(v) for v in compact_ds.alignment.patient_ids] != ids or [str(v) for v in transfer_ds.alignment.patient_ids] != ids:
        raise K06PipelineError("K06 feature builder patient alignment mismatch")
    compact_full = compact_ds.X.reset_index(drop=True)
    compact = _drop_treatment_columns(compact_full, DIRECT_THERAPY_FEATURES, "compact neutral")
    if tuple(str(c) for c in compact.columns) != K06_COMPACT_NEUTRAL_COLUMNS:
        raise K06PipelineError("K06 compact neutral feature columns/order mismatch")
    compact_blocks_full = {str(k): str(v) for k, v in compact_ds.manifest["feature_blocks"].items()}
    compact_blocks = {str(c): compact_blocks_full[str(c)] for c in compact.columns}
    transfer_full = transfer_ds.X.reset_index(drop=True)
    try:
        versioned_prior = build_prior_med_block_with_policy(ids, raw_prior_original, P3_ID)
    except PriorMedEligibilityError as exc:
        raise K06TemporalIntegrityError(f"P3 PriorMED feature-block failure: {exc}") from exc
    for col in PRIOR_MED_FEATURE_ORDER:
        if col not in transfer_full.columns:
            raise K06PipelineError(f"K06 transfer frame missing expected PriorMED feature: {col}")
        transfer_full[col] = versioned_prior[col].to_numpy(dtype=float)
    transfer = _drop_treatment_columns(transfer_full, T02_REMOVED_TRANSFER, "transfer T02 neutral")
    if tuple(str(c) for c in transfer.columns) != K06_TRANSFER_T02_COLUMNS:
        raise K06PipelineError("K06 transfer T02 neutral feature columns/order mismatch")
    transfer_blocks_full = {str(k): str(v) for k, v in transfer_ds.manifest["feature_blocks"].items()}
    transfer_blocks = {str(c): transfer_blocks_full[str(c)] for c in transfer.columns}
    raw_main_for_cat = sources.main_source.reset_index(drop=True)
    if "USUBJID" not in raw_main_for_cat.columns or [str(v) for v in raw_main_for_cat["USUBJID"].astype(str)] != ids:
        raise K06PipelineError("K06 categorical raw main alignment mismatch")
    ecog_table = sources.supplementary_sources.get("ECOG")
    if ecog_table is None:
        ecog_table = pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"])
    categorical_full = build_categorical_field_frame(raw_main_for_cat, ids, ecog_table=ecog_table)
    categorical = _drop_treatment_columns(categorical_full.reset_index(drop=True), CATEGORICAL_FAMILY_T, "categorical T02 neutral")
    if tuple(str(c) for c in categorical.columns) != K06_CATEGORICAL_T02_FIELDS:
        raise K06PipelineError("K06 categorical T02 neutral fields/order mismatch")
    raw_main_tox = _restrict_toxicity_raw(raw_main, ids)
    if bool(np.isinf(compact.to_numpy(dtype=float)).any()) or bool(np.isinf(transfer.to_numpy(dtype=float)).any()):
        raise K06PipelineError("K06 neutral feature frames contain infinite values")
    return K06Frames(
        ids=tuple(ids), compact=compact, transfer_p3=transfer, raw_main=raw_main_tox,
        categorical=categorical, compact_blocks=compact_blocks, transfer_blocks=transfer_blocks,
        temporal_audit=temporal_audit, p3_metadata=p3_meta,
    )


def slice_k06_frames(frames: K06Frames, ids: Sequence[str]) -> K06Frames:
    qids = [str(p) for p in ids]
    index = {p: i for i, p in enumerate(frames.ids)}
    missing = [p for p in qids if p not in index]
    if missing:
        raise K06PipelineError(f"Requested {len(missing)} IDs absent from K06 frames")
    idx = [index[p] for p in qids]
    return K06Frames(
        ids=tuple(qids),
        compact=frames.compact.iloc[idx].reset_index(drop=True),
        transfer_p3=frames.transfer_p3.iloc[idx].reset_index(drop=True),
        raw_main=frames.raw_main.iloc[idx].reset_index(drop=True),
        categorical=frames.categorical.iloc[idx].reset_index(drop=True),
        compact_blocks=dict(frames.compact_blocks), transfer_blocks=dict(frames.transfer_blocks),
        temporal_audit=dict(frames.temporal_audit), p3_metadata=dict(frames.p3_metadata),
    )


def _validate_feature_columns(columns: Sequence[str], expected: Sequence[str], label: str) -> None:
    actual_list = [str(c) for c in columns]
    expected_list = [str(c) for c in expected]
    if actual_list != expected_list:
        raise K06PipelineError(f"K06 {label} raw feature columns/order mismatch")
    if len(set(actual_list)) != len(actual_list):
        raise K06PipelineError(f"K06 {label} raw feature columns contain duplicates")
    for col in actual_list:
        low = col.lower()
        if col in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY") or "qrsinterv" in low or "printerv" in low:
            raise K06PipelineError(f"K06 prohibited feature detected: {col}")
        if col in set(K06_EXCLUDED_TREATMENT_LINEAGE) or low.startswith("therapy_class_") or col.startswith("THERAPY"):
            raise K06PipelineError(f"K06 treatment-dependent feature detected in neutral contract: {col}")


def _array_fingerprint(arr: Any) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    if not bool(np.isfinite(a).all()):
        raise K06PipelineError("Cannot fingerprint non-finite array")
    return hashlib.sha256(a.tobytes()).hexdigest()


def _sorted_reference_fingerprint(arr: Any) -> str:
    return _array_fingerprint(np.sort(np.asarray(arr, dtype=np.float64)))


def _xgb_model_fingerprint(model: Any) -> str:
    try:
        raw = bytes(model.booster.save_raw(raw_format="json"))
    except Exception as exc:
        raise K06PipelineError(f"Could not serialize XGBoost model fingerprint: {type(exc).__name__}") from exc
    return hashlib.sha256(raw).hexdigest()


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(a) == 0 or not bool(np.isfinite(a).all()):
        raise K06PipelineError("Invalid array for K06 statistics")
    q = [float(x) for x in np.quantile(a, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], method="linear")]
    return {
        "n": int(len(a)), "min": float(np.min(a)), "max": float(np.max(a)),
        "mean": float(np.mean(a)), "std_ddof0": float(np.std(a, ddof=0)),
        "median": float(np.median(a)),
        "iqr": float(np.quantile(a, 0.75, method="linear") - np.quantile(a, 0.25, method="linear")),
        "quantiles_01_05_25_50_75_95_99": q,
        "unique_count": int(len(np.unique(a))),
        "exact_tie_pair_count": int(sum(int(c) * (int(c) - 1) // 2 for c in np.unique(a, return_counts=True)[1])),
        "negative_fraction": float(np.mean(a < 0.0)),
        "greater_than_one_fraction": float(np.mean(a > 1.0)),
    }


def _matrix_fingerprint(frame: Any) -> dict[str, Any]:
    arr = np.asarray(frame.to_numpy(dtype=np.float64) if hasattr(frame, "to_numpy") else frame, dtype=np.float64)
    if arr.ndim != 2:
        raise K06PipelineError("K06 matrix fingerprint expects 2-D input")
    cols = [str(c) for c in getattr(frame, "columns", range(arr.shape[1]))]
    isna = np.isnan(arr)
    safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "feature_names_sha256": sha256_text("\n".join(cols) + "\n"),
        "missing_cell_count": int(isna.sum()),
        "missing_mask_sha256": hashlib.sha256(np.ascontiguousarray(isna.astype(np.uint8)).tobytes()).hexdigest(),
        "values_sha256": hashlib.sha256(np.ascontiguousarray(safe).tobytes()).hexdigest(),
    }


def _preprocessor_fingerprint(pre: Any) -> str:
    return sha256_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":")))


def _rare_encoder_fingerprint(enc: Any) -> str:
    return sha256_text(_canonical_json({
        "categories_by_field": enc.categories_by_field,
        "support_counts_by_field": enc.support_counts_by_field,
        "rare_support_counts_by_field": enc.rare_support_counts_by_field,
        "probabilities_by_field": enc.probabilities_by_field,
    }))


def _scaler_fingerprint(scaler: Any) -> str:
    return sha256_text(_canonical_json(scaler.state_dict()))


def k06_validate_runtime_profile_registry(registry: Mapping[str, Any]) -> None:
    if not isinstance(registry, Mapping):
        raise K06RuntimeProfileError("K06 runtime profile registry must be an object")
    canonical_sha = sha256_bytes(_canonical_json(registry).encode("utf-8"))
    if canonical_sha != K06_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256:
        raise K06RuntimeProfileError("K06 runtime profile registry canonical hash mismatch")
    if registry.get("schema_version") != "kaggle-native-runtime-profile-registry-v1":
        raise K06RuntimeProfileError("K06 runtime profile registry schema mismatch")
    if registry.get("registry_version") != "1" or registry.get("native_runtime_policy") != "kaggle_native_runtime_first":
        raise K06RuntimeProfileError("K06 runtime profile registry version/policy mismatch")
    profiles = registry.get("profiles")
    expected_ids = [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]
    if not isinstance(profiles, list) or [p.get("profile_id") for p in profiles if isinstance(p, Mapping)] != expected_ids:
        raise K06RuntimeProfileError("K06 runtime profile registry profile ids mismatch")
    for profile in profiles:
        if profile.get("status") != "independently_validated" or profile.get("python_requirement") != ">=3.13,<3.14":
            raise K06RuntimeProfileError("K06 runtime profile validation/python contract mismatch")
        if profile.get("kaggle_install_dependencies") not in (None, []):
            raise K06RuntimeProfileError("K06 runtime profile Kaggle Install dependencies must be empty")
        if list(profile.get("xgboost_accepted_distribution_names", [])) != ["xgboost", "xgboost-cpu"]:
            raise K06RuntimeProfileError("K06 runtime profile XGBoost distribution contract mismatch")


def k06_inspect_native_environment() -> dict[str, Any]:
    loaded = {}
    for name in K06_REQUIRED_RUNTIME_MODULES:
        try:
            loaded[name] = _importlib.import_module(name)
        except Exception as exc:
            raise K06RuntimeProfileError(f"Required native module {name} could not be imported: {type(exc).__name__}: {exc}. {K06_RUNTIME_FAILURE_ACTION}") from exc
    versions = {}
    available = {}
    for name in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu"):
        try:
            versions[name] = str(_importlib_metadata.version(name))
            available[name] = True
        except _importlib_metadata.PackageNotFoundError:
            available[name] = False
    candidates = [name for name in ("xgboost", "xgboost-cpu") if available.get(name)]
    return {
        "python_version": platform.python_version(),
        "python_minor_series": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_executable": sys.executable,
        "distribution_available": available,
        "distribution_versions": versions,
        "imported_module_versions": {
            "numpy": str(loaded["numpy"].__version__),
            "pandas": str(loaded["pandas"].__version__),
            "scipy": str(loaded["scipy"].__version__),
            "xgboost": str(loaded["xgboost"].__version__),
        },
        "module_paths": {
            "numpy": str(Path(loaded["numpy"].__file__).resolve()),
            "pandas": str(Path(loaded["pandas"].__file__).resolve()),
            "scipy": str(Path(loaded["scipy"].__file__).resolve()),
            "xgboost": str(Path(loaded["xgboost"].__file__).resolve()),
        },
        "xgboost_distribution_candidates_checked": ["xgboost", "xgboost-cpu"],
        "xgboost_distribution_candidates_present": candidates,
        "xgboost_distribution_name": candidates[0] if len(candidates) == 1 else None,
        "xgboost_distribution_version": versions.get(candidates[0]) if len(candidates) == 1 else None,
        "kaggle_install_dependencies_required": [],
    }


def k06_identify_runtime_profile(registry: Mapping[str, Any]) -> tuple[dict[str, Any], Mapping[str, Any]]:
    k06_validate_runtime_profile_registry(registry)
    env = k06_inspect_native_environment()
    if env["python_minor_series"] != "3.13":
        raise K06RuntimeProfileError("Unsupported Python minor series; " + K06_RUNTIME_FAILURE_ACTION)
    if len(env["xgboost_distribution_candidates_present"]) != 1:
        raise K06RuntimeProfileError("K06 requires exactly one compatible native XGBoost distribution; " + K06_RUNTIME_FAILURE_ACTION)
    matching = []
    for profile in registry["profiles"]:
        ok = True
        for name, expected in profile["expected_distribution_versions"].items():
            if env["distribution_available"].get(name) is not True or env["distribution_versions"].get(name) != expected:
                ok = False
        for name, expected in profile["expected_module_versions"].items():
            if env["imported_module_versions"].get(name) != expected:
                ok = False
        xname = env["xgboost_distribution_candidates_present"][0]
        if xname not in profile["xgboost_accepted_distribution_names"] or env["distribution_versions"].get(xname) != profile["xgboost_expected_version"]:
            ok = False
        if ok:
            matching.append(profile)
    if len(matching) != 1:
        observed = f"python={env['python_version']}, distributions={env['distribution_versions']}, modules={env['imported_module_versions']}, xgb_candidates={env['xgboost_distribution_candidates_present']}"
        raise K06RuntimeProfileError(f"No unique validated native runtime profile matches observed runtime ({observed}); {K06_RUNTIME_FAILURE_ACTION}")
    return env, matching[0]


def k06_native_api_probe() -> dict[str, Any]:
    import numpy as np
    import numpy.char as np_char
    import scipy.linalg as scipy_linalg
    import scipy.optimize as scipy_optimize
    import scipy.special as scipy_special
    import xgboost as xgb
    checks = {}
    char_vals = np.asarray(np_char.str_len(np.asarray(["abc", "de"])), dtype=int)
    checks["numpy.char"] = bool(np.array_equal(char_vals, np.asarray([3, 2])))
    matrix = np.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=float)
    svd_u, svd_s, svd_vt = np.linalg.svd(matrix)
    svd_recon = float(np.max(np.abs(svd_u @ np.diag(svd_s) @ svd_vt - matrix)))
    checks["numpy.linalg.svd"] = bool(np.isfinite(svd_s).all() and svd_recon <= 1e-12)
    pinv = np.linalg.pinv(matrix)
    checks["numpy.linalg.pinv"] = bool(np.isfinite(pinv).all() and float(np.max(np.abs(pinv @ matrix @ pinv - pinv))) <= 1e-12)
    chol = np.asarray(scipy_linalg.cholesky(matrix, lower=True), dtype=float)
    checks["scipy.linalg.cholesky"] = bool(np.isfinite(chol).all() and float(np.max(np.abs(chol @ chol.T - matrix))) <= 1e-12)
    opt = scipy_optimize.minimize(lambda x: float((x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2), np.asarray([0.0, 0.0]), method="BFGS")
    checks["scipy.optimize.minimize"] = bool(opt.success and np.isfinite(opt.x).all() and float(np.max(np.abs(opt.x - np.asarray([1.0, -2.0])))) <= 1e-4)
    expit_vals = np.asarray(scipy_special.expit(np.asarray([-1.0, 0.0, 1.0])), dtype=float)
    checks["scipy.special.expit"] = bool(np.isfinite(expit_vals).all() and float(np.max(np.abs(expit_vals - np.asarray([0.2689414213699951, 0.5, 0.7310585786300049])))) <= 1e-12)
    X = np.asarray([[i * 0.1, (i % 5) * 0.2, (i % 7) * 0.05] for i in range(24)], dtype=float)
    times = np.asarray([100.0 + 12.0 * i for i in range(24)], dtype=float)
    events = np.asarray([1 if i % 2 == 0 else 0 for i in range(24)], dtype=int)
    params = {"objective": "survival:cox", "eval_metric": "cox-nloglik", "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 1, "verbosity": 0, "max_depth": 2, "eta": 0.1, "min_child_weight": 1.0, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0}
    dcox = xgb.DMatrix(X, label=np.where(events == 1, times, -times), feature_names=["f1", "f2", "f3"])
    cox = xgb.train(params, dcox, num_boost_round=2, verbose_eval=False)
    cox_pred = np.asarray(cox.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])), dtype=float).reshape(-1)
    checks["xgboost survival:cox"] = bool(np.isfinite(cox_pred).all())
    daft = xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])
    daft.set_float_info("label_lower_bound", times)
    daft.set_float_info("label_upper_bound", np.where(events == 1, times, np.inf))
    p_aft = dict(params); p_aft.update({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0})
    aft = xgb.train(p_aft, daft, num_boost_round=2, verbose_eval=False)
    aft_pred = np.asarray(aft.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])), dtype=float).reshape(-1)
    checks["xgboost survival:aft"] = bool(np.isfinite(aft_pred).all())
    checks["xgboost.DMatrix"] = bool(callable(getattr(xgb, "DMatrix", None)))
    checks["xgboost.train"] = bool(callable(getattr(xgb, "train", None)))
    backend = []
    for booster in (cox, aft):
        parsed = json.loads(booster.save_config())
        device = str(parsed["learner"]["generic_param"].get("device", ""))
        tm = str(parsed["learner"]["gradient_booster"]["gbtree_train_param"].get("tree_method", ""))
        if device != "cpu" or tm != "hist":
            raise K06RuntimeProfileError(f"XGBoost CPU backend mismatch device={device!r} tree_method={tm!r}; {K06_RUNTIME_FAILURE_ACTION}")
        backend.append({"device": device, "tree_method": tm})
    if not all(checks.values()):
        failed = sorted(k for k, v in checks.items() if not v)
        raise K06RuntimeProfileError("Required native API checks failed: " + ", ".join(failed) + "; " + K06_RUNTIME_FAILURE_ACTION)
    return {
        "required_apis_present": True,
        "api_checks": {k: {"passes": bool(v)} for k, v in checks.items()},
        "all_required_api_checks_passed": True,
        "predictions_finite": bool(np.isfinite(cox_pred).all() and np.isfinite(aft_pred).all()),
        "cpu_execution_verified": True,
        "booster_config_device": "cpu",
        "booster_config_tree_method": "hist",
        "gpu_used": False,
        "optional_research_dependency_imports": [],
    }


def verify_k06_native_runtime(config: Mapping[str, Any]) -> dict[str, Any]:
    registry = config["deployment"]["runtime_profile_registry"]
    k06_validate_runtime_profile_registry(registry)
    env, profile = k06_identify_runtime_profile(registry)
    probe = k06_native_api_probe()
    return {
        "status": "PASS",
        "runtime_profile_id": profile["profile_id"],
        "runtime_profile_version": profile["profile_version"],
        "runtime_profile_registry_path": config["deployment"]["runtime_profile_registry_path"],
        "runtime_profile_registry_file_sha256": config["deployment"]["runtime_profile_registry_file_sha256"],
        "runtime_profile_registry_canonical_sha256": config["deployment"]["runtime_profile_registry_canonical_sha256"],
        "accepted_profile_ids": [p["profile_id"] for p in registry["profiles"]],
        "matched_profile_count": 1,
        "native_runtime_policy": registry["native_runtime_policy"],
        "python_version": env["python_version"],
        "python_minor_series": env["python_minor_series"],
        "distribution_available": env["distribution_available"],
        "distribution_versions": env["distribution_versions"],
        "imported_module_versions": env["imported_module_versions"],
        "module_paths": env["module_paths"],
        "xgboost_distribution_name": env["xgboost_distribution_name"],
        "xgboost_distribution_version": env["xgboost_distribution_version"],
        "backend_probe": probe,
        "failure_action": K06_RUNTIME_FAILURE_ACTION,
        "automatic_profile_identification": True,
        "kaggle_install_dependencies_required": [],
    }


def load_k06_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = json.loads(json.dumps(config_or_path, sort_keys=True, allow_nan=False))
        config_sha = sha256_bytes(_canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K06PipelineError(f"K06 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        if K06_CONFIG_FILE_SHA256 != "PENDING" and config_sha != K06_CONFIG_FILE_SHA256:
            raise K06PipelineError("K06 configuration file SHA-256 mismatch (mutation guard)")
        try:
            config = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise K06PipelineError("K06 configuration is not valid UTF-8 JSON") from exc
    for key, expected in (
        ("schema_version", K06_CONFIG_SCHEMA),
        ("config_version", K06_CONFIG_VERSION),
        ("milestone", K06_MILESTONE),
        ("starting_checkpoint", K06_STARTING_CHECKPOINT),
        ("release_identifier", K06_RELEASE_ID),
        ("selected_research_candidate", K06_SELECTED_RESEARCH_CANDIDATE),
        ("accepted_research_status", K06_ACCEPTED_RESEARCH_STATUS),
    ):
        if config.get(key) != expected:
            raise K06PipelineError(f"K06 configuration {key} mismatch: {config.get(key)!r} != {expected!r}")
    for key in ("authorization", "accepted_research_evidence", "component_order", "components", "preprocessing", "normalization", "treatment_neutrality", "temporal_policy", "training_population", "development_reference_contract", "deployment", "runtime_profile_registry", "allowed_training_dependent_changes", "prohibited_modifications", "scientific_definition_sha256", "expected_deliverables"):
        if key not in config:
            raise K06PipelineError(f"K06 configuration missing key: {key}")
    auth = config["authorization"]
    for key in (
        "k06_production_implementation_authorized", "full_data_training_1146_authorized",
        "deterministic_refit_authorized", "native_runtime_compatibility_authorized",
        "notebook_generation_authorized", "local_notebook_execution_parity_authorized",
        "release_registry_integration_authorized", "commit_and_push_authorized",
        "experimental_release_only", "no_automatic_promotion",
        "no_automatic_kaggle_execution", "no_automatic_kaggle_submission",
        "no_confirmation_evaluation_or_rescoring", "no_hidden_test_access_or_adaptation",
        "no_full_data_model_selection", "no_hyperparameter_feature_seed_weight_search",
        "no_study_dependent_routing_or_weights", "no_external_data_or_pretrained_models",
        "no_gpu_required", "no_new_dependencies", "no_runtime_install",
        "preserve_historical_evidence", "no_leaderboard_tuning",
    ):
        if auth.get(key) is not True:
            raise K06PipelineError(f"K06 authorization guard must be true: {key}")
    if tuple(config["component_order"]) != K06_COMPONENT_ORDER:
        raise K06PipelineError("K06 component order mismatch")
    comps = config["components"]
    if set(comps) != set(K06_COMPONENT_ORDER):
        raise K06PipelineError("K06 component definitions mismatch")
    ca = comps["component_a_aft_neutral"]
    cb = comps["component_b_xgbcox_burden_neutral"]
    cc = comps["component_c_projected_pairwise_rank_neutral"]
    if ca.get("model_params") != K03_COMPONENT_A_PARAMS:
        raise K06PipelineError("K06 component A model parameters differ from accepted T02/AFT parameters")
    if cb.get("model_params") != K03_COMPONENT_B_PARAMS:
        raise K06PipelineError("K06 component B model parameters differ from accepted T02/Cox parameters")
    if list(ca.get("raw_feature_columns", [])) != list(K06_COMPACT_NEUTRAL_COLUMNS) or int(ca.get("raw_feature_count", -1)) != len(K06_COMPACT_NEUTRAL_COLUMNS):
        raise K06PipelineError("K06 component A raw feature contract mismatch")
    if list(cb.get("raw_feature_columns", [])) != list(K06_BURDEN_RAW_COLUMNS) or int(cb.get("raw_feature_count", -1)) != len(K06_BURDEN_RAW_COLUMNS):
        raise K06PipelineError("K06 component B raw feature contract mismatch")
    if list(cc.get("raw_feature_columns", [])) != list(K06_TRANSFER_T02_COLUMNS) or int(cc.get("raw_feature_count", -1)) != len(K06_TRANSFER_T02_COLUMNS):
        raise K06PipelineError("K06 component C raw feature contract mismatch")
    if list(cc.get("categorical_field_names", [])) != list(K06_CATEGORICAL_T02_FIELDS):
        raise K06PipelineError("K06 component C categorical field contract mismatch")
    if int(cc.get("ranker_contract", {}).get("l2", -1)) != 1 or int(cc.get("ranker_contract", {}).get("max_iter", -1)) != 400:
        raise K06PipelineError("K06 component C ranker hyperparameter contract mismatch")
    if list(cc.get("removed_transfer_columns", [])) != list(T02_REMOVED_TRANSFER) or list(cc.get("removed_categorical_columns", [])) != list(CATEGORICAL_FAMILY_T):
        raise K06PipelineError("K06 component C treatment-removal contract mismatch")
    norm = config["normalization"]
    if norm.get("method") != "N07_raw_c_surrogate_equal_thirds":
        raise K06PipelineError("K06 N07 normalization method mismatch")
    if norm.get("component_c_normalization") != "none_raw_c7_risk_score":
        raise K06PipelineError("K06 must not normalize Component C")
    if norm.get("clipping") is not False or norm.get("second_normalization") is not False or norm.get("query_dependent_transformation") is not False:
        raise K06PipelineError("K06 normalization/clipping contract mismatch")
    tp = config["training_population"]
    if (
        int(tp.get("total_labeled_patients", -1)) != K06_TRAINING_TOTAL_PATIENTS
        or int(tp.get("observed_events", -1)) != K06_TRAINING_EVENTS
        or int(tp.get("right_censored_observations", -1)) != K06_TRAINING_CENSORED
        or str(tp.get("study_type")) != K06_TRAINING_STUDY_TYPE
        or tp.get("training_membership_sha256") != K06_TRAINING_MEMBERSHIP_SHA256
        or dict(tp.get("training_data_integrity_sha256", {})) != K06_TRAINING_FILE_SHA256
    ):
        raise K06PipelineError("K06 full training population contract mismatch")
    if k06_scientific_definition_sha256(config) != config["scientific_definition_sha256"]:
        raise K06PipelineError("K06 scientific definition SHA-256 mismatch")
    if K06_SCIENTIFIC_DEFINITION_SHA256 != "PENDING" and config["scientific_definition_sha256"] != K06_SCIENTIFIC_DEFINITION_SHA256:
        raise K06PipelineError("K06 locked scientific definition constant mismatch")
    dep = config["deployment"]
    if (
        list(dep.get("kaggle_install_dependencies", ["bad"])) != []
        or dep.get("default_kaggle_competition_data_root") != K06_DEFAULT_COMPETITION_DATA_ROOT
        or dep.get("submission_path") != K06_DEFAULT_SUBMISSION_PATH
        or int(dep.get("max_notebook_size_bytes", -1)) != K06_MAX_NOTEBOOK_SIZE_BYTES
        or dep.get("notebook_path") != K06_NOTEBOOK_PATH
    ):
        raise K06PipelineError("K06 deployment contract mismatch")
    registry = config["runtime_profile_registry"]
    if not isinstance(registry, Mapping):
        raise K06PipelineError("K06 embedded runtime profile registry missing")
    k06_validate_runtime_profile_registry(registry)
    if list(dep.get("accepted_runtime_profile_ids", [])) != [p["profile_id"] for p in registry["profiles"]]:
        raise K06PipelineError("K06 accepted runtime profile ids mismatch")
    return config, config_sha


def _verify_k06_training_file_integrity(data_root: str | Path, config: Mapping[str, Any]) -> dict[str, str]:
    root = Path(data_root)
    hashes: dict[str, str] = {}
    expected = config["training_population"]["training_data_integrity_sha256"]
    for rel, expected_sha in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            raise K06PipelineError(f"K06 training file missing: {rel}")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise K06PipelineError(f"K06 training file integrity SHA-256 mismatch: {rel}")
        hashes[str(rel)] = actual
    return hashes


def load_k06_raw_main(data_root: str | Path, split: str, ids: Sequence[str]) -> pd.DataFrame:
    root = Path(data_root)
    path = root / f"{split}.csv"
    if not path.is_file():
        raise K06PipelineError(f"{split}.csv not found at {root}")
    raw = load_table(path)
    if "USUBJID" not in raw.columns:
        raise K06PipelineError(f"{split}.csv missing USUBJID")
    raw["USUBJID"] = raw["USUBJID"].astype(str)
    if raw["USUBJID"].duplicated().any():
        raise K06PipelineError(f"{split}.csv contains duplicate USUBJID")
    missing = [c for c in ("USUBJID", *K06_TOXICITY_REQUIRED_COLUMNS) if c not in raw.columns]
    if missing:
        raise K06PipelineError(f"{split}.csv missing required toxicity columns: {missing[:8]}")
    qids = [str(v) for v in ids]
    absent = set(qids) - set(raw["USUBJID"])
    if absent:
        raise K06PipelineError(f"{split}.csv missing requested patient identifiers ({len(absent)})")
    raw = raw.set_index("USUBJID").loc[qids].reset_index()
    if len(raw) != len(qids):
        raise K06PipelineError(f"{split}.csv row alignment mismatch")
    return raw


def load_k06_inference_sources(
    data_root: str | Path,
    *,
    split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> M5InferenceSources:
    root = Path(data_root)
    split_name = str(split)
    main_path = root / f"{split_name}.csv"
    if not main_path.is_file():
        raise K06PipelineError(f"Inference main table not found: {main_path.name}")
    raw_main = load_table(main_path)
    if "USUBJID" not in raw_main.columns:
        raise K06PipelineError(f"{split_name}.csv missing required USUBJID column")
    _validate_uid_series(raw_main["USUBJID"], f"{split_name}.csv", unique=True)
    if "STUDYTYPE" not in raw_main.columns:
        raise K06PipelineError(f"{split_name}.csv missing required STUDYTYPE column")
    if include_ids is not None:
        keep = [str(pid) for pid in include_ids]
        if len(set(keep)) != len(keep):
            raise K06PipelineError("include_ids contains duplicate patient identifiers")
        allowed_ids = set(keep)
        present = set(raw_main["USUBJID"].astype(str))
        missing = allowed_ids - present
        if missing:
            raise K06PipelineError(f"include_ids requests {len(missing)} patients absent from {split_name}.csv")
        raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(allowed_ids)].copy(deep=True)
    original_order_ids = tuple(str(pid) for pid in raw_main["USUBJID"].tolist())
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    alignment = PatientAlignment(patient_ids=tuple(str(v) for v in raw_main["USUBJID"]))
    metadata = StudyMetadata(study_type=tuple(str(v).strip() for v in raw_main["STUDYTYPE"]))
    main_source = _select_columns(raw_main, list(K06_MAIN_SELECT_COLUMNS), f"{split_name}.csv")
    allowed_for_supp = set(alignment.patient_ids)
    supplementary: dict[str, pd.DataFrame] = {}
    for table, columns in M5_SUPPLEMENTARY_COLUMNS.items():
        supp_path = root / split_name / f"{table}.csv"
        if not supp_path.is_file():
            raw_table = pd.DataFrame(columns=list(columns))
        else:
            try:
                raw_table = load_table(supp_path)
            except pd.errors.EmptyDataError:
                raw_table = pd.DataFrame(columns=list(columns))
            if len(raw_table) > 0:
                if "USUBJID" not in raw_table.columns:
                    raise K06PipelineError(f"{split_name}/{table}.csv missing required USUBJID column")
                _validate_uid_series(raw_table["USUBJID"], f"{split_name}/{table}.csv", unique=False)
                if include_ids is not None:
                    raw_table = raw_table.loc[raw_table["USUBJID"].astype(str).isin(allowed_for_supp)].copy(deep=True)
                outside = set(raw_table["USUBJID"].astype(str)) - allowed_for_supp
                if outside:
                    raise K06PipelineError(f"{split_name}/{table}.csv contains {len(outside)} patients absent from {split_name}.csv")
        supplementary[table] = _select_columns(raw_table, columns, f"{split_name}/{table}.csv")
    return M5InferenceSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        alignment=alignment,
        metadata=metadata,
        original_order_ids=original_order_ids,
    )


def _fit_k06_from_frames(
    frames: K06Frames,
    targets: SurvivalTargets,
    config: Mapping[str, Any],
    *,
    prefix: str = "K06",
) -> tuple[dict[str, K06ComponentArtifact], dict[str, Any]]:
    ids = list(frames.ids)
    n = len(ids)
    if n == 0 or len(targets.event) != n or len(targets.time) != n:
        raise K06PipelineError("K06 training frames/targets length mismatch")
    compact = frames.compact.reset_index(drop=True)
    transfer = frames.transfer_p3.reset_index(drop=True)
    categorical = frames.categorical.reset_index(drop=True)
    raw_main = frames.raw_main.reset_index(drop=True)
    _validate_feature_columns(compact.columns, K06_COMPACT_NEUTRAL_COLUMNS, "component A compact")
    _validate_feature_columns(transfer.columns, K06_TRANSFER_T02_COLUMNS, "component C transfer")
    if [str(c) for c in categorical.columns] != list(K06_CATEGORICAL_T02_FIELDS):
        raise K06PipelineError("K06 categorical T02 fields mismatch")

    # Component A: treatment-neutral XGBoost survival:AFT on 26 neutral compact features.
    t_a0 = time.perf_counter()
    pre_a = make_k06_compact_preprocessor(list(compact.columns), frames.compact_blocks)
    pre_a.fit(compact)
    X_a = pre_a.transform(compact).reset_index(drop=True)
    if tuple(str(c) for c in X_a.columns) != tuple(pre_a.encoded_feature_names):
        raise K06PipelineError("K06 component A encoded feature order mismatch")
    model_a = fit_xgboost_aft_model(
        X_a, targets, model_id=f"{prefix}_A_T02_NEUTRAL_AFT",
        config_id=f"{prefix}_A_T02_NEUTRAL_AFT_FIXED",
        params=dict(K03_COMPONENT_A_PARAMS), offset_days=K03_LOCKED_OFFSET_DAYS,
    )
    train_a_raw = np.asarray(model_a.predict(X_a), dtype=np.float64).reshape(-1)
    if len(train_a_raw) != n or not bool(np.isfinite(train_a_raw).all()):
        raise K06PipelineError("K06 component A training raw predictions invalid")
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    diag_a = dict(model_a.diagnostics)
    raw_info_a = _matrix_fingerprint(compact)
    enc_info_a = _matrix_fingerprint(X_a)
    diag_a.update({
        "k06_preprocessor_fingerprint": _preprocessor_fingerprint(pre_a),
        "k06_raw_feature_names_sha256": raw_info_a["feature_names_sha256"],
        "k06_raw_missingness_mask_sha256": raw_info_a["missing_mask_sha256"],
        "k06_raw_matrix_values_sha256": raw_info_a["values_sha256"],
        "k06_raw_missing_cell_count": raw_info_a["missing_cell_count"],
        "k06_encoded_feature_names_sha256": enc_info_a["feature_names_sha256"],
        "k06_encoded_matrix_values_sha256": enc_info_a["values_sha256"],
    })
    comp_a = K06ComponentArtifact(
        component_id="component_a_aft_neutral", m23_component_id="A0",
        family="xgboost_aft", model_kind="xgboost_aft",
        raw_feature_columns=tuple(str(c) for c in compact.columns),
        encoded_feature_columns=tuple(str(c) for c in X_a.columns),
        preprocessor=pre_a, extra_transform=None, model=model_a,
        model_params=dict(K03_COMPONENT_A_PARAMS), diagnostics=diag_a,
        model_fingerprint=_xgb_model_fingerprint(model_a),
        training_raw_predictions=train_a_raw.copy(), normalizer=norm_a,
        normalization_mode="training_reference_step_ecdf_midrank",
        training_reference_sorted=np.sort(train_a_raw.copy()),
        training_reference_fingerprint=_sorted_reference_fingerprint(train_a_raw),
        feature_manifest={"compact_blocks": dict(frames.compact_blocks)},
    )
    t_a1 = time.perf_counter()

    # Component B: treatment-neutral XGBoost survival:cox on 26 neutral compact + 8 B02 burden features.
    table_train = parse_toxicity_raw_main(raw_main, ids)
    tox_factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    blocks_train = tox_factory.compute_blocks(table_train)
    burden = blocks_train["burden"].reset_index(drop=True)
    raw_b = pd.concat([compact.reset_index(drop=True), burden], axis=1)
    _validate_feature_columns(raw_b.columns, K06_BURDEN_RAW_COLUMNS, "component B burden")
    pre_b = make_m22_preprocessor(B02, list(raw_b.columns), frames.compact_blocks)
    pre_b.fit(raw_b)
    X_b = pre_b.transform(raw_b).reset_index(drop=True)
    model_b = fit_xgboost_cox_model(
        X_b, targets, model_id=f"{prefix}_B2_T02_NEUTRAL_COX",
        config_id=f"{prefix}_B2_T02_NEUTRAL_COX_FIXED",
        params=dict(K03_COMPONENT_B_PARAMS),
    )
    train_b_raw = np.asarray(model_b.predict(X_b), dtype=np.float64).reshape(-1)
    if len(train_b_raw) != n or not bool(np.isfinite(train_b_raw).all()) or not bool((train_b_raw > 0.0).all()):
        raise K06PipelineError("K06 component B training raw predictions invalid")
    norm_b = TrainingReferenceECDF.fit(train_b_raw)
    diag_b = dict(model_b.diagnostics)
    raw_info_b = _matrix_fingerprint(raw_b)
    enc_info_b = _matrix_fingerprint(X_b)
    diag_b.update({
        "k06_preprocessor_fingerprint": _preprocessor_fingerprint(pre_b),
        "k06_raw_feature_names_sha256": raw_info_b["feature_names_sha256"],
        "k06_raw_missingness_mask_sha256": raw_info_b["missing_mask_sha256"],
        "k06_raw_matrix_values_sha256": raw_info_b["values_sha256"],
        "k06_raw_missing_cell_count": raw_info_b["missing_cell_count"],
        "k06_encoded_feature_names_sha256": enc_info_b["feature_names_sha256"],
        "k06_encoded_matrix_values_sha256": enc_info_b["values_sha256"],
        "k06_toxicity_factory_state_sha256": sha256_text(_canonical_json(tox_factory._state)),
    })
    comp_b = K06ComponentArtifact(
        component_id="component_b_xgbcox_burden_neutral", m23_component_id="B2",
        family="xgboost_cox", model_kind="xgboost_cox",
        raw_feature_columns=tuple(str(c) for c in raw_b.columns),
        encoded_feature_columns=tuple(str(c) for c in X_b.columns),
        preprocessor=pre_b, extra_transform=tox_factory, model=model_b,
        model_params=dict(K03_COMPONENT_B_PARAMS), diagnostics=diag_b,
        model_fingerprint=_xgb_model_fingerprint(model_b),
        training_raw_predictions=train_b_raw.copy(), normalizer=norm_b,
        normalization_mode="training_reference_step_ecdf_midrank",
        training_reference_sorted=np.sort(train_b_raw.copy()),
        training_reference_fingerprint=_sorted_reference_fingerprint(train_b_raw),
        feature_manifest=dict(frames.compact_blocks),
    )
    t_b1 = time.perf_counter()

    # Component C: treatment-neutral projected pairwise Ridge ranking on 141 neutral transfer + 15 fields.
    pre_c = make_k06_transfer_preprocessor(list(transfer.columns), frames.transfer_blocks)
    pre_c.fit(transfer)
    X_c = pre_c.transform(transfer).reset_index(drop=True)
    X_arr = X_c.to_numpy(dtype=np.float64)
    rare = RareCategoricalEncoder(support_min=K06_RARE_SUPPORT_MIN, field_names=tuple(K06_CATEGORICAL_T02_FIELDS)).fit(categorical)
    rare_tr = rare.transform(categorical)
    scaler = StandardizedAppendedBlock().fit(rare_tr)
    Z_tr = scaler.transform(rare_tr).reset_index(drop=True).to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_arr, Z_tr, rank_abs_tol=K06_RANK_ABS_TOL, rank_rel_tol=K06_RANK_REL_TOL,
        near_thresholds=K06_PROJECTION_NEAR_THRESHOLDS,
    )
    B = np.asarray(projection.B, dtype=np.float64)
    x_names = [str(c) for c in X_c.columns]
    design_names = x_names + [f"x_projected_geometry_{j:02d}" for j in range(B.shape[1])]
    D_tr = np.concatenate([X_arr, X_arr @ B], axis=1)
    if D_tr.shape[1] != len(design_names):
        raise K06PipelineError("K06 C7 projected design dimension mismatch")
    model_c = fit_pairwise_ranking_linear(
        pd.DataFrame(D_tr, columns=design_names), targets,
        model_id=f"{prefix}_C7_T02_NEUTRAL_PAIRWISE_RANK",
        config_id=f"{prefix}_C7_T02_NEUTRAL_PAIRWISE_RANK_FIXED",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]), max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    if model_c.diagnostics.get("convergence_status") != "converged":
        raise K06PipelineError("K06 C7 ranker did not converge")
    coef_c = np.asarray(model_c.coef_.to_numpy(), dtype=np.float64).reshape(-1)
    if len(coef_c) != D_tr.shape[1] or not bool(np.isfinite(coef_c).all()):
        raise K06PipelineError("K06 C7 coefficients invalid")
    train_c_raw = D_tr @ coef_c
    if len(train_c_raw) != n or not bool(np.isfinite(train_c_raw).all()):
        raise K06PipelineError("K06 C7 training raw predictions invalid")
    diag_c = dict(model_c.diagnostics)
    raw_info_c = _matrix_fingerprint(transfer)
    enc_info_c = _matrix_fingerprint(X_c)
    diag_c.update({
        "k06_preprocessor_fingerprint": _preprocessor_fingerprint(pre_c),
        "k06_rare_encoder_fingerprint": _rare_encoder_fingerprint(rare),
        "k06_scaler_fingerprint": _scaler_fingerprint(scaler),
        "k06_raw_feature_names_sha256": raw_info_c["feature_names_sha256"],
        "k06_raw_missingness_mask_sha256": raw_info_c["missing_mask_sha256"],
        "k06_raw_matrix_values_sha256": raw_info_c["values_sha256"],
        "k06_raw_missing_cell_count": raw_info_c["missing_cell_count"],
        "k06_encoded_feature_names_sha256": enc_info_c["feature_names_sha256"],
        "k06_encoded_matrix_values_sha256": enc_info_c["values_sha256"],
        "k06_projected_design_shape": [int(D_tr.shape[0]), int(D_tr.shape[1])],
        "k06_training_coefficient_l2_norm": float(np.linalg.norm(coef_c)),
        "k06_projection_B_shape": [int(B.shape[0]), int(B.shape[1])],
        "k06_projection_rank_x": int(projection.rank_x),
        "k06_projection_rank_z": int(projection.rank_z),
        "k06_projection_rank_w": int(projection.rank_w),
        "k06_projection_rank_z_parallel": int(projection.rank_z_parallel),
        "k06_projection_rank_z_residual": int(projection.rank_z_residual),
        "k06_projection_B_sha256": _array_fingerprint(B),
        "k06_coefficient_sha256": _array_fingerprint(coef_c),
        "k06_rare_encoder_categories": dict(rare.categories_by_field or {}),
    })
    comp_c = K06ComponentArtifact(
        component_id="component_c_projected_pairwise_rank_neutral", m23_component_id="C7",
        family="projected_pairwise_ranking", model_kind="projected_pairwise_ranking",
        raw_feature_columns=tuple(str(c) for c in transfer.columns),
        encoded_feature_columns=tuple(x_names),
        preprocessor=pre_c, extra_transform=scaler, model=model_c,
        model_params={
            "l2": float(K03_COMPONENT_C_PARAMS["l2"]),
            "max_iter": int(K03_COMPONENT_C_PARAMS["max_iter"]),
            "projection_rank_abs_tol": K06_RANK_ABS_TOL,
            "projection_rank_rel_tol": K06_RANK_REL_TOL,
            "projection_near_thresholds": list(K06_PROJECTION_NEAR_THRESHOLDS),
            "rare_support_min": K06_RARE_SUPPORT_MIN,
        },
        diagnostics=diag_c, model_fingerprint=_array_fingerprint(coef_c),
        training_raw_predictions=train_c_raw.copy(), normalizer=None,
        normalization_mode="none_raw_c7_risk_score",
        training_reference_sorted=None, training_reference_fingerprint=None,
        projection_B=B.copy(), projection_stats=dict(proj_stats),
        projection_fingerprint=_array_fingerprint(B),
        coefficient_names=tuple(design_names), coefficient_array=coef_c.copy(),
        coefficient_fingerprint=_array_fingerprint(coef_c),
        feature_manifest=dict(frames.transfer_blocks),
        categorical_columns=tuple(K06_CATEGORICAL_T02_FIELDS), rare_encoder=rare, scaler=scaler,
    )
    t_c1 = time.perf_counter()
    components = {
        "component_a_aft_neutral": comp_a,
        "component_b_xgbcox_burden_neutral": comp_b,
        "component_c_projected_pairwise_rank_neutral": comp_c,
    }
    diagnostics = {
        "component_a_fit_seconds": float(t_a1 - t_a0),
        "component_b_fit_seconds": float(t_b1 - t_a1),
        "component_c_fit_seconds": float(t_c1 - t_b1),
        "total_fit_seconds": float(t_c1 - t_a0),
        "encoded_feature_counts": {
            "component_a_aft_neutral": int(X_a.shape[1]),
            "component_b_xgbcox_burden_neutral": int(X_b.shape[1]),
            "component_c_projected_pairwise_rank_neutral": int(X_c.shape[1]),
        },
        "projected_design_dimensions": [int(D_tr.shape[0]), int(D_tr.shape[1])],
        "raw_feature_counts": {
            "component_a_aft_neutral": len(compact.columns),
            "component_b_xgbcox_burden_neutral": len(raw_b.columns),
            "component_c_projected_pairwise_rank_neutral": len(transfer.columns),
        },
        "categorical_field_count": len(K06_CATEGORICAL_T02_FIELDS),
        "ecdf_reference_sizes": {"component_a": int(len(train_a_raw)), "component_b": int(len(train_b_raw))},
        "training_final_n07_predictions": _array_stats(
            (np.asarray(norm_a.transform(train_a_raw)) + np.asarray(norm_b.transform(train_b_raw)) + train_c_raw) / 3.0
        ),
    }
    return components, diagnostics


def _treatment_lineage_from_frames(
    frames: K06Frames,
    components: Mapping[str, K06ComponentArtifact],
) -> dict[str, Any]:
    excluded_direct = list(DIRECT_THERAPY_FEATURES)
    excluded_derived = ["therapy_class_count"]
    excluded_categorical = list(CATEGORICAL_FAMILY_T)
    raw_columns = {
        "component_a_aft_neutral": list(components["component_a_aft_neutral"].raw_feature_columns),
        "component_b_xgbcox_burden_neutral": list(components["component_b_xgbcox_burden_neutral"].raw_feature_columns),
        "component_c_projected_pairwise_rank_neutral": list(components["component_c_projected_pairwise_rank_neutral"].raw_feature_columns),
    }
    encoded_columns = {
        cid: list(comp.encoded_feature_columns or ()) for cid, comp in components.items()
    }
    for cid, cols in raw_columns.items():
        for col in cols:
            if col in set(K06_EXCLUDED_TREATMENT_LINEAGE) or col.lower().startswith("therapy_class_") or col.startswith("THERAPY"):
                raise K06PipelineError(f"K06 treatment lineage leak in raw columns: {cid}:{col}")
    for cid, cols in encoded_columns.items():
        for col in cols:
            if col in set(K06_EXCLUDED_TREATMENT_LINEAGE) or col.lower().startswith("therapy_class_") or col.startswith("THERAPY"):
                raise K06PipelineError(f"K06 treatment lineage leak in encoded columns: {cid}:{col}")
    c_comp = components["component_c_projected_pairwise_rank_neutral"]
    for name in (c_comp.coefficient_names or ()):
        if name in set(K06_EXCLUDED_TREATMENT_LINEAGE) or name.lower().startswith("therapy_class_") or name.startswith("THERAPY"):
            raise K06PipelineError(f"K06 treatment lineage leak in C7 coefficient/design name: {name}")
    if list(c_comp.categorical_columns or ()) != list(K06_CATEGORICAL_T02_FIELDS):
        raise K06PipelineError("K06 treatment lineage categorical mismatch")
    return {
        "excluded_direct_therapy_columns": excluded_direct,
        "excluded_derived_therapy_columns": excluded_derived,
        "excluded_categorical_family_T_columns": excluded_categorical,
        "all_baseline_therapy_source_columns_excluded": list(TREATMENT_ALL),
        "treatment_derived_features_excluded": sorted(set(K06_EXCLUDED_TREATMENT_LINEAGE)),
        "preserved_p3_historical_features": [
            "priormed_class_1", "priormed_class_2", "priormed_class_3", "priormed_class_4",
            "priormed_class_5", "priormed_class_6", "priormed_recorded_class_count",
            "priormed_setting_adjuvant", "priormed_setting_neoadjuvant", "priormed_setting_other",
            "priormed_valid_duration_max_days", "priormed_valid_duration_median_days",
            "priormed_days_since_latest_known_end", "priormed_days_since_earliest_known_start",
            "priorrad_recorded_start_day_count", "priorrad_distinct_location_count",
            "priorrad_multiple_recorded_locations", "priorrad_setting_adjuvant",
            "priorrad_setting_neoadjuvant", "priorrad_setting_other",
            "priorrad_location_1", "priorrad_location_2", "priorrad_location_3",
            "priorrad_location_4", "priorrad_location_5", "priorrad_location_6",
            "priorrad_valid_duration_max_days", "priorrad_valid_duration_median_days",
            "priorrad_days_since_latest_known_end", "priorrad_days_since_earliest_known_start",
            "priorsurgery_recorded_day_count", "priorsurgery_days_since_latest_surgery",
            "priorsurgery_residual_no_disease", "priorsurgery_residual_yes_disease",
            "priorsurgery_residual_not_applicable_98", "priorsurgery_residual_unknown_99",
        ],
        "p3_excluded_linked_response_reason_features": [
            "priormed_response_favorable", "priormed_response_progression",
            "priormed_response_stable", "priormed_reason_progression_induced",
        ],
        "feature_columns_checked": {
            "component_a_aft_neutral": len(raw_columns["component_a_aft_neutral"]),
            "component_b_xgbcox_burden_neutral": len(raw_columns["component_b_xgbcox_burden_neutral"]),
            "component_c_projected_pairwise_rank_neutral": len(raw_columns["component_c_projected_pairwise_rank_neutral"]),
        },
        "encoded_feature_columns_checked": {
            "component_a_aft_neutral": len(encoded_columns["component_a_aft_neutral"]),
            "component_b_xgbcox_burden_neutral": len(encoded_columns["component_b_xgbcox_burden_neutral"]),
            "component_c_projected_pairwise_rank_neutral": len(encoded_columns["component_c_projected_pairwise_rank_neutral"]),
        },
        "projection_geometry_rebuilt_without_treatment_columns": True,
        "categorical_family_T_removed_from_projection_geometry": True,
        "studytype_predictor_or_routing_absent": True,
        "treatment_neutrality_verified": True,
    }


def fit_k06_frames(
    frames: K06Frames,
    targets: SurvivalTargets,
    k06_config: Mapping[str, Any] | str | Path,
    *,
    prefix: str = "K06",
) -> K06TrainingArtifact:
    config, _ = load_k06_config(k06_config)
    components, fit_diags = _fit_k06_from_frames(frames, targets, config, prefix=prefix)
    lineage = _treatment_lineage_from_frames(frames, components)
    lineage["temporal_audit_status"] = frames.temporal_audit.get("status")
    lineage["p3_prior_med_policy_status"] = frames.p3_metadata.get("status")
    ids = tuple(frames.ids)
    events = np.asarray(targets.event, dtype=int)
    members_sha = sha256_text("\n".join(sorted(ids)) + "\n")
    return K06TrainingArtifact(
        config=config, training_ids=ids, training_membership_sha256=members_sha,
        training_target_counts={
            "n_patients": int(len(ids)), "events": int(events.sum()),
            "censored": int((events == 0).sum()),
        },
        training_study_type_counts={}, training_file_hashes_verified=False,
        training_file_sha256={}, components=components,
        temporal_audit=frames.temporal_audit, treatment_lineage=lineage,
        full_data_fit=False, fit_diagnostics=fit_diags,
    )


def fit_k06_training_artifact(
    *,
    data_root: str | Path,
    k06_config: Mapping[str, Any] | str | Path,
    include_ids: Iterable[str] | None = None,
    full_data_mode: bool = True,
) -> K06TrainingArtifact:
    fit_timing_start = time.perf_counter()
    config, _ = load_k06_config(k06_config)
    root = Path(data_root)
    verified_hashes = _verify_k06_training_file_integrity(root, config) if full_data_mode else {}
    include_list = None if include_ids is None else sorted(str(v) for v in include_ids)
    sources = load_m5_feature_sources(root, include_ids=include_list)
    ids = [str(pid) for pid in sources.alignment.patient_ids]
    if len(set(ids)) != len(ids):
        raise K06PipelineError("K06 training membership duplicated identifiers")
    membership_sha = sha256_text("\n".join(sorted(ids)) + "\n")
    if full_data_mode:
        if len(ids) != K06_TRAINING_TOTAL_PATIENTS or membership_sha != K06_TRAINING_MEMBERSHIP_SHA256:
            raise K06PipelineError("K06 full training membership mismatch")
        study_counts: dict[str, int] = {}
        for val in sources.metadata.study_type:
            study_counts[str(val)] = study_counts.get(str(val), 0) + 1
        if study_counts != {K06_TRAINING_STUDY_TYPE: K06_TRAINING_TOTAL_PATIENTS}:
            raise K06PipelineError("K06 full training population must be STUDYTYPE=2")
        events = int(np.sum(sources.targets.event == 1))
        censored = int(np.sum(sources.targets.event == 0))
        if events != K06_TRAINING_EVENTS or censored != K06_TRAINING_CENSORED:
            raise K06PipelineError("K06 full training event/censoring counts mismatch")
        if not bool(np.all(sources.targets.time > K06_MIN_PROGRESSDAY_GT_DAYS)):
            raise K06PipelineError("K06 training Day-99 landmark contract mismatch")
    else:
        if len(ids) == 0:
            raise K06PipelineError("K06 development subset empty")
        events = int(np.sum(sources.targets.event == 1))
        censored = int(np.sum(sources.targets.event == 0))
        study_counts = {}
        for val in sources.metadata.study_type:
            study_counts[str(val)] = study_counts.get(str(val), 0) + 1
        if not bool(np.all(sources.targets.time > K06_MIN_PROGRESSDAY_GT_DAYS)):
            raise K06PipelineError("K06 subset Day-99 landmark contract mismatch")
    raw_main = load_k06_raw_main(root, "train", ids)
    frames = build_k06_frames_from_sources(sources, raw_main=raw_main)
    targets = SurvivalTargets(
        event=np.asarray(sources.targets.event, dtype=int),
        time=np.asarray(sources.targets.time, dtype=float),
    )
    components, fit_diags = _fit_k06_from_frames(frames, targets, config, prefix="K06_PRODUCTION")
    lineage = _treatment_lineage_from_frames(frames, components)
    lineage["temporal_audit_status"] = frames.temporal_audit.get("status")
    lineage["p3_prior_med_policy_status"] = frames.p3_metadata.get("status")
    fit_diags["source_load_temporal_feature_seconds"] = float(time.perf_counter() - fit_timing_start)
    return K06TrainingArtifact(
        config=config, training_ids=tuple(ids), training_membership_sha256=membership_sha,
        training_target_counts={"n_patients": int(len(ids)), "events": events, "censored": censored},
        training_study_type_counts=study_counts, training_file_hashes_verified=bool(full_data_mode),
        training_file_sha256=verified_hashes, components=components,
        temporal_audit=frames.temporal_audit, treatment_lineage=lineage,
        full_data_fit=bool(full_data_mode), fit_diagnostics=fit_diags,
    )


def predict_k06_from_frames(
    artifact: K06TrainingArtifact,
    frames: K06Frames,
    *,
    scenario_id: str = "clean",
) -> dict[str, Any]:
    ids = list(frames.ids)
    if len(ids) == 0 or len(ids) != len(set(ids)):
        raise K06PipelineError("K06 query IDs empty or duplicated")
    comp_a = artifact.components["component_a_aft_neutral"]
    comp_b = artifact.components["component_b_xgbcox_burden_neutral"]
    comp_c = artifact.components["component_c_projected_pairwise_rank_neutral"]
    _validate_feature_columns(frames.compact.columns, comp_a.raw_feature_columns, "component A inference")
    _validate_feature_columns(frames.transfer_p3.columns, comp_c.raw_feature_columns, "component C inference")
    if [str(c) for c in frames.categorical.columns] != list(comp_c.categorical_columns or ()):
        raise K06PipelineError("K06 component C categorical field order mismatch")
    # Explicit clean/diagnostic frame semantics: non-clean scenario inferences must carry their own frames.
    if scenario_id != "clean" and scenario_id not in K06_SENTINEL_SCENARIOS and scenario_id not in ("clean",):
        raise K06PipelineError(f"Unknown K06 scenario id: {scenario_id}")
    raw_main_ab = frames.raw_main.copy(deep=True)
    if scenario_id == M22_T05_SCENARIO:
        for g, rare_idx in comp_b.extra_transform.rare_indices.items():
            for j in rare_idx:
                col = M22_VIEW_COLUMNS[g][int(j)]
                if col not in raw_main_ab.columns:
                    raise K06PipelineError(f"T05 rare toxicity column missing: {col}")
                raw_main_ab[col] = ""
    X_a = comp_a.preprocessor.transform(frames.compact.reset_index(drop=True)).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_a = comp_a.preprocessor.ablate_acquisition_inputs(X_a).reset_index(drop=True)
    a_raw = np.asarray(comp_a.model.predict(X_a), dtype=np.float64).reshape(-1)
    a_norm = np.asarray(comp_a.normalizer.transform(a_raw), dtype=np.float64).reshape(-1)
    table = parse_toxicity_raw_main(raw_main_ab.reset_index(drop=True), ids)
    blocks = comp_b.extra_transform.compute_blocks(table)
    raw_b = pd.concat([frames.compact.reset_index(drop=True), blocks["burden"].reset_index(drop=True)], axis=1)
    _validate_feature_columns(raw_b.columns, comp_b.raw_feature_columns, "component B inference")
    X_b = comp_b.preprocessor.transform(raw_b).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_b = comp_b.preprocessor.ablate_acquisition_inputs(X_b).reset_index(drop=True)
    b_raw = np.asarray(comp_b.model.predict(X_b), dtype=np.float64).reshape(-1)
    b_norm = np.asarray(comp_b.normalizer.transform(b_raw), dtype=np.float64).reshape(-1)
    X_c = comp_c.preprocessor.transform(frames.transfer_p3.reset_index(drop=True)).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_c = comp_c.preprocessor.ablate_acquisition_inputs(X_c).reset_index(drop=True)
    if tuple(str(c) for c in X_c.columns) != tuple(comp_c.encoded_feature_columns or ()):
        raise K06PipelineError("K06 component C encoded feature order mismatch")
    X_arr = X_c.to_numpy(dtype=np.float64)
    D = np.concatenate([X_arr, X_arr @ np.asarray(comp_c.projection_B, dtype=np.float64)], axis=1)
    c_raw = D @ np.asarray(comp_c.coefficient_array, dtype=np.float64)
    ensemble = (a_norm + b_norm + c_raw) / 3.0
    for name, arr in (("a_raw", a_raw), ("a_norm", a_norm), ("b_raw", b_raw), ("b_norm", b_norm), ("c_raw", c_raw), ("ensemble", ensemble)):
        if len(arr) != len(ids) or not bool(np.isfinite(arr).all()):
            raise K06PipelineError(f"K06 non-finite or misaligned component: {name}")
    if bool((a_norm < -1e-12).any()) or bool((a_norm > 1.0 + 1e-12).any()):
        raise K06PipelineError("K06 component A normalized score outside [0,1]")
    if bool((b_norm < -1e-12).any()) or bool((b_norm > 1.0 + 1e-12).any()):
        raise K06PipelineError("K06 component B normalized score outside [0,1]")
    return {
        "ids": ids,
        "component_raw": {"component_a_aft_neutral": a_raw, "component_b_xgbcox_burden_neutral": b_raw, "component_c_projected_pairwise_rank_neutral": c_raw},
        "component_scores": {"component_a_aft_neutral": a_norm, "component_b_xgbcox_burden_neutral": b_norm, "component_c_projected_pairwise_rank_neutral": c_raw},
        "ensemble": ensemble,
        "design_shape": [int(D.shape[0]), int(D.shape[1])],
        "scenario_id": scenario_id,
        "ensemble_unclipped": True,
    }


def predict_k06_from_sources(
    artifact: K06TrainingArtifact,
    inference_sources: M5InferenceSources,
    *,
    raw_main: pd.DataFrame | None = None,
    scenario_id: str = "clean",
) -> dict[str, Any]:
    sorted_ids = [str(p) for p in inference_sources.alignment.patient_ids]
    original_ids = [str(p) for p in inference_sources.original_order_ids] if inference_sources.original_order_ids is not None else list(sorted_ids)
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K06PipelineError("K06 inference original order and alignment are inconsistent")
    raw_main_src = raw_main if raw_main is not None else inference_sources.main_source
    frames = build_k06_frames_from_sources(inference_sources, raw_main=raw_main_src)
    frames = slice_k06_frames(frames, sorted_ids)
    out = predict_k06_from_frames(artifact, frames, scenario_id=scenario_id)
    order_idx = {pid: i for i, pid in enumerate(sorted_ids)}
    reorder = np.asarray([order_idx[pid] for pid in original_ids], dtype=int)
    return {
        "sorted_ids": sorted_ids,
        "original_order_ids": original_ids,
        "component_raw_sorted": {cid: arr for cid, arr in out["component_raw"].items()},
        "component_scores_sorted": {cid: arr for cid, arr in out["component_scores"].items()},
        "ensemble_sorted": out["ensemble"],
        "reorder": reorder,
        "frames": frames,
    }


def predict_k06_inference(
    artifact: K06TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> K06InferenceResult:
    sources = load_k06_inference_sources(inference_root, split=inference_split, include_ids=include_ids)
    out = predict_k06_from_sources(artifact, sources)
    reorder = out["reorder"]
    a_raw = out["component_raw_sorted"]["component_a_aft_neutral"][reorder]
    b_raw = out["component_raw_sorted"]["component_b_xgbcox_burden_neutral"][reorder]
    c_raw = out["component_raw_sorted"]["component_c_projected_pairwise_rank_neutral"][reorder]
    a_norm = out["component_scores_sorted"]["component_a_aft_neutral"][reorder]
    b_norm = out["component_scores_sorted"]["component_b_xgbcox_burden_neutral"][reorder]
    c_score = out["component_scores_sorted"]["component_c_projected_pairwise_rank_neutral"][reorder]
    ensemble = (a_norm + b_norm + c_score) / 3.0
    for arr, label in ((a_raw, "A raw"), (a_norm, "A norm"), (b_raw, "B raw"), (b_norm, "B norm"), (c_raw, "C raw"), (ensemble, "N07 ensemble")):
        if len(arr) != len(out["original_order_ids"]) or not bool(np.isfinite(arr).all()):
            raise K06PipelineError(f"K06 inference {label} predictions invalid")
    ids_ordered = list(out["original_order_ids"])
    submission = pd.DataFrame({"USUBJID": ids_ordered, "prediction": ensemble.astype(float)})
    validation_summary = validate_submission_frame(submission, ids_ordered)
    validation_summary["n07_no_clipping"] = True
    validation_summary["n07_raw_c_unmodified"] = True
    validation_summary["finite_scores"] = True
    validation_summary["negative_or_greater_than_one_permitted"] = True
    frames = out["frames"]
    return K06InferenceResult(
        submission=submission,
        original_order_ids=tuple(ids_ordered),
        component_raw_predictions={
            "component_a_aft_neutral": a_raw,
            "component_b_xgbcox_burden_neutral": b_raw,
            "component_c_projected_pairwise_rank_neutral": c_raw,
        },
        component_normalized_or_n07_scores={
            "component_a_aft_neutral": a_norm,
            "component_b_xgbcox_burden_neutral": b_norm,
            "component_c_projected_pairwise_rank_neutral": c_score,
        },
        ensemble_predictions=ensemble,
        validation_summary=validation_summary,
        component_inference_diagnostics={
            "component_a_aft_neutral": {
                "raw_feature_info": _matrix_fingerprint(frames.compact),
                "encoded_info": _matrix_fingerprint(
                    artifact.components["component_a_aft_neutral"].preprocessor.transform(frames.compact.reset_index(drop=True)).reset_index(drop=True)
                ),
            },
            "component_b_xgbcox_burden_neutral": {
                "raw_feature_info": _matrix_fingerprint(frames.compact),
                "raw_toxicity_missing_cells": int(frames.raw_main[list(K06_TOXICITY_REQUIRED_COLUMNS)].isna().sum().sum()),
            },
            "component_c_projected_pairwise_rank_neutral": {
                "raw_feature_info": _matrix_fingerprint(frames.transfer_p3),
                "categorical_field_count": int(frames.categorical.shape[1]),
                "projected_design_shape": out.get("design_shape"),
            },
        },
    )


def verify_k06_treatment_neutrality_artifact(artifact: K06TrainingArtifact) -> dict[str, Any]:
    prohibited = set(K06_EXCLUDED_TREATMENT_LINEAGE)
    leaks: list[str] = []
    comps = artifact.components
    for cid, comp in comps.items():
        for field_name, cols in (
            ("raw_feature_columns", comp.raw_feature_columns),
            ("encoded_feature_columns", comp.encoded_feature_columns or ()),
            ("coefficient_names", comp.coefficient_names or ()),
        ):
            for col in cols:
                s = str(col)
                if s in prohibited or s.startswith("THERAPY") or s.lower().startswith("therapy_class_"):
                    leaks.append(f"{cid}:{field_name}:{s}")
    c = comps["component_c_projected_pairwise_rank_neutral"]
    for f in c.categorical_columns or ():
        if str(f) in set(CATEGORICAL_FAMILY_T):
            leaks.append(f"component_c:categorical:{f}")
    if leaks:
        raise K06PipelineError(f"K06 treatment-neutral feature leak: {leaks[:8]}")
    return {
        "status": "PASS",
        "all_checks_passed": True,
        "treatment_columns_absent_from_predictors": True,
        "treatment_columns_absent_from_encoded_features": True,
        "treatment_columns_absent_from_projection_and_coefficients": True,
        "categorical_family_T_absent": True,
        "component_raw_feature_counts": {cid: len(comp.raw_feature_columns) for cid, comp in comps.items()},
        "component_encoded_feature_counts": {cid: len(comp.encoded_feature_columns or ()) for cid, comp in comps.items()},
        "component_c_raw_feature_count": len(comps["component_c_projected_pairwise_rank_neutral"].raw_feature_columns),
        "component_c_categorical_field_count": len(comps["component_c_projected_pairwise_rank_neutral"].categorical_columns or ()),
        "p3_linked_exclusion_features_absent_or_masked": {
            "priormed_response_favorable": True,
            "priormed_response_progression": True,
            "priormed_response_stable": True,
            "priormed_reason_progression_induced": True,
        },
    }


def _perturb_treatment_main_source(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy(deep=True)
    for col in TREATMENT_ALL:
        if col not in out.columns:
            continue
        vals = []
        for raw in out[col].tolist():
            if raw is None:
                vals.append("1")
                continue
            try:
                if pd.isna(raw):
                    vals.append("1")
                    continue
            except Exception:
                pass
            txt = str(raw).strip()
            if txt == "0":
                vals.append("1")
            elif txt == "1":
                vals.append("0")
            else:
                vals.append("1" if txt == "" else txt)
        out[col] = vals
    return out


def verify_k06_treatment_neutrality_runtime(
    artifact: K06TrainingArtifact,
    inference_sources: M5InferenceSources,
    *,
    raw_main: pd.DataFrame | None = None,
) -> dict[str, Any]:
    base = verify_k06_treatment_neutrality_artifact(artifact)
    main0 = inference_sources.main_source.copy(deep=True)
    main_pert = _perturb_treatment_main_source(main0)
    sources_pert = M5InferenceSources(
        main_source=main_pert,
        supplementary_sources={k: v.copy(deep=True) for k, v in inference_sources.supplementary_sources.items()},
        alignment=inference_sources.alignment,
        metadata=inference_sources.metadata,
        original_order_ids=inference_sources.original_order_ids,
    )
    raw0 = raw_main if raw_main is not None else inference_sources.main_source
    frames0 = build_k06_frames_from_sources(inference_sources, raw_main=raw0)
    frames1 = build_k06_frames_from_sources(sources_pert, raw_main=main_pert if raw_main is None else raw_main)
    checks = {
        "compact_neutral_exact_equal": bool(frames0.compact.equals(frames1.compact)),
        "transfer_t02_neutral_exact_equal": bool(frames0.transfer_p3.equals(frames1.transfer_p3)),
        "categorical_t02_exact_equal": bool(frames0.categorical.equals(frames1.categorical)),
        "raw_toxicity_features_exact_equal": bool(frames0.raw_main.equals(frames1.raw_main)),
    }
    out0 = predict_k06_from_frames(artifact, frames0)
    out1 = predict_k06_from_frames(artifact, frames1)
    for cid in out0["component_raw"]:
        checks[f"{cid}_raw_prediction_exact_equal"] = bool(np.array_equal(out0["component_raw"][cid], out1["component_raw"][cid]))
        checks[f"{cid}_score_prediction_exact_equal"] = bool(np.array_equal(out0["component_scores"][cid], out1["component_scores"][cid]))
    checks["final_n07_prediction_exact_equal"] = bool(np.array_equal(out0["ensemble"], out1["ensemble"]))
    max_diff = float(np.max(np.abs(out0["ensemble"] - out1["ensemble"]))) if len(out0["ensemble"]) else 0.0
    passed = all(checks.values()) and max_diff == 0.0
    return {
        **base,
        "inference_treatment_perturbation_checks": checks,
        "inference_treatment_perturbation_all_exact_equal": bool(all(checks.values())),
        "inference_perturbation_max_abs_diff": max_diff,
        "inference_treatment_perturbation_passed": bool(passed),
        "status": "PASS" if passed else "FAIL",
    }


def run_k06_calibration(
    *,
    data_root: str | Path,
    k06_config: Mapping[str, Any] | str | Path,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
) -> K06RunResult:
    config, _ = load_k06_config(k06_config)
    artifact = fit_k06_training_artifact(data_root=data_root, k06_config=config, full_data_mode=True)
    inference_source_root = Path(inference_root) if inference_root is not None else Path(data_root)
    inference = predict_k06_inference(artifact, inference_source_root, inference_split=inference_split)
    sample_summary = validate_sample_submission_alignment(inference_source_root, inference.original_order_ids)
    submission_summary: dict[str, Any] = dict(inference.validation_summary)
    if output_path is not None:
        written = write_submission_csv(inference.submission, output_path, expected_ids=inference.original_order_ids)
        submission_summary = validate_submission_file(written, inference.original_order_ids)
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    return K06RunResult(
        training=artifact, inference=inference, submission_path=stored_path,
        submission_summary=submission_summary, sample_submission_summary=sample_summary,
    )


def aggregate_k06_run_summary(result: K06RunResult, runtime_verification: Mapping[str, Any] | None = None) -> dict[str, Any]:
    tr = result.training
    comp_summary: dict[str, Any] = {}
    for cid in tr.components:
        comp = tr.components[cid]
        enc = comp.encoded_feature_columns or ()
        stats = _array_stats(comp.training_raw_predictions)
        comp_summary[cid] = {
            "component_id": cid,
            "m23_component_id": comp.m23_component_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": len(enc),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
            "projection_fingerprint": comp.projection_fingerprint,
            "projection_rank_x": int(comp.projection_stats.get("rank_x")) if comp.projection_stats else None,
            "projection_rank_z": int(comp.projection_stats.get("rank_z")) if comp.projection_stats else None,
            "projection_rank_w": int(comp.projection_stats.get("rank_w")) if comp.projection_stats else None,
            "projection_B_shape": list(comp.projection_stats.get("B_shape", [])) if comp.projection_stats else None,
            "coefficient_fingerprint": comp.coefficient_fingerprint,
            "normalization_mode": comp.normalization_mode,
            "training_raw_prediction_stats": stats,
            "diagnostics": {
                "convergence_status": comp.diagnostics.get("convergence_status"),
                "num_boost_round": comp.diagnostics.get("num_boost_round"),
                "iterations": comp.diagnostics.get("iterations"),
                "objective_value": comp.diagnostics.get("objective_value"),
                "gradient_l2_norm": comp.diagnostics.get("gradient_l2_norm"),
                "optimizer_method": comp.diagnostics.get("optimizer_method"),
                "optimizer_success": comp.diagnostics.get("optimizer_success"),
                "solver_options": comp.diagnostics.get("solver_options"),
            },
        }
    inf = result.inference
    component_inference = {
        cid: {
            "raw_prediction_min": float(np.min(inf.component_raw_predictions[cid])),
            "raw_prediction_max": float(np.max(inf.component_raw_predictions[cid])),
            "n07_component_min": float(np.min(inf.component_normalized_or_n07_scores[cid])),
            "n07_component_max": float(np.max(inf.component_normalized_or_n07_scores[cid])),
            "finite": bool(np.isfinite(inf.component_raw_predictions[cid]).all()),
        }
        for cid in tr.components
    }
    ens = np.asarray(inf.ensemble_predictions, dtype=np.float64)
    return {
        "release_identifier": tr.config["release_identifier"],
        "selected_research_candidate": tr.config["selected_research_candidate"],
        "pipeline_version": K06_PIPELINE_VERSION,
        "milestone": K06_MILESTONE,
        "starting_checkpoint": tr.config["starting_checkpoint"],
        "scientific_definition_sha256": tr.config["scientific_definition_sha256"],
        "runtime_profile_id": (dict(runtime_verification).get("runtime_profile_id") if runtime_verification else None),
        "component_order": list(K06_COMPONENT_ORDER),
        "components": comp_summary,
        "training_population": {
            "total_patients": int(tr.training_target_counts["n_patients"]),
            "events": int(tr.training_target_counts["events"]),
            "censored": int(tr.training_target_counts["censored"]),
            "study_type_counts": dict(tr.training_study_type_counts),
            "training_membership_sha256": tr.training_membership_sha256,
            "training_file_hashes_verified": tr.training_file_hashes_verified,
            "temporal_validation_status": tr.temporal_audit["status"],
            "previously_held_out_confirmation_absorbed": K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
            "in_sample_concordance_computed": False,
            "historical_confirmation_not_independent_for_k06": True,
        },
        "normalization": {
            "method": "N07_raw_c_surrogate_equal_thirds",
            "formula": "prediction = (F_A_training(a_raw) + F_B_training(b_raw) + c7_raw) / 3",
            "component_a": "step_ecdf_midrank_training_reference",
            "component_b": "step_ecdf_midrank_training_reference",
            "component_c": "none_raw_c7_risk_score",
            "weights_equal_thirds": True,
            "no_clipping": True,
            "no_second_normalization": True,
            "higher_is_higher_risk": True,
        },
        "treatment_neutrality": dict(tr.treatment_lineage),
        "inference_patients": int(len(ens)),
        "ensemble_prediction_stats": _array_stats(ens),
        "components_inference": component_inference,
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }
