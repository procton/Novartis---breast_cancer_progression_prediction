"""K04 full-data production refit and dynamic inference pipeline.

Independent release entry point for the accepted K03 three-component ensemble
architecture (`ENS_K02_XGBCOX_RANK`). The K04 configuration differs
scientifically from K03 only in training-population membership (all 1,146
labeled registry patients instead of the frozen 974-patient development
partition) and the resulting deterministically learned preprocessing support,
model parameters and training-reference ECDF references. K03 is never
modified by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_M7_IDS,
    K03_COMPONENT_ORDER,
    K03_EXPECTED_COLUMNS,
    K03_EXPECTED_RAW_COUNTS,
    K03_LOCKED_OFFSET_DAYS,
    K03_LOCKED_POLICY,
    K03PipelineError,
    SubmissionValidationError,
    _build_component_dataset,
    _build_preprocessing_config,
    _diagnostics_compact,
    _fit_component_model,
    _training_reference_summary,
    _validate_component_config,
    _validate_component_inference_frame,
    development_membership_sha256,
    sha256_bytes,
    sha256_file,
    sha256_text,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.features.m5_factory import (
    M5_MAIN_COLUMNS,
    M5_SUPPLEMENTARY_COLUMNS,
    M5FeatureFactoryError,
    M5InferenceSources,
    _select_columns,
    _validate_uid_series,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.preprocessing_m5 import GuardedM5Preprocessor
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    PatientAlignment,
    StudyMetadata,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard

K04_CONFIG_SCHEMA = "k04-full-data-refit-config-v1"
K04_PIPELINE_VERSION = "k04-pipeline-v1"
K04_MILESTONE = "M11/K04"
K04_STARTING_CHECKPOINT = "502b77b063b6dd33adde8c99763b0eff059ae291"
K04_CANDIDATE_ID = "ENS_K02_XGBCOX_RANK"
K04_ENSEMBLE_ID = "ENS_K02_XGBCOX_RANK"
K04_ACCEPTED_K03_CONFIG_PATH = "configs/k03_calibration.json"
K04_ACCEPTED_K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
K04_ACCEPTED_M7_CONFIG_SHA256 = "97c0b02f2e11fced0f992d560adb9c31f9ecaf08ab122ff3ecad512c7d33a697"
K04_SCIENTIFIC_DEFINITION_SHA256 = "8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc"
K04_TRAINING_TOTAL_PATIENTS = 1146
K04_TRAINING_EVENTS = 606
K04_TRAINING_CENSORED = 540
K04_STUDY_TYPE = "2"
K04_MIN_PROGRESSDAY_GT_DAYS = 99.0
K04_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS = 172
K04_TRAINING_MEMBERSHIP_SHA256 = "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
K04_TRAINING_FILE_SHA256: dict[str, str] = {
    "train.csv": "8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56",
    "train/ECG.csv": "0193c52418ffa381ff161a1ee263689386eb038ccccdf65a2ce09852b1342772",
    "train/ECOG.csv": "a20716377bd8ae813aaa6369cc09aa7032bf793400220699e6952c9a9106642e",
    "train/QS1.csv": "789b95703a738f657231423540a9542b68e79a0b94b74db8663118aceeca083f",
    "train/QS2.csv": "d2b7b70f413250ce87d7ea21839b1219839b3b7a0777ac28747634559c39a274",
    "train/PriorMED.csv": "425d19dcfef6ef94d63499460e4730479c611e77a4a20db5759b04f06b19022d",
    "train/PriorRAD.csv": "3da4a3c61bcd38ab2fa4cebeef14728ac3642e27e0dcf5573a5abe53892a4746",
    "train/PriorSUR.csv": "18cb2bd4e233d0ffe4e315cb0593536d5c65b86c5723374e50e9d20aea20e50b",
    "train/VS.csv": "6ac931bf1a38c4134df9349fee93f1d74fb75200600a3037aa03b05702924613",
}
K04_EXPECTED_ROLE_REFERENCE = (
    "each component clean model predictions on the complete 1,146-patient "
    "authorized full-data training population"
)
K04_DEFAULT_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
K04_DEFAULT_SUBMISSION_PATH = "/kaggle/working/submission.csv"
K04_KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = (
    "numpy==2.5.5",
    "pandas==2.3.3",
    "scipy==1.18.1",
    "xgboost-cpu==3.5.0",
)
K04_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "xgboost")
K04_NOTEBOOK_PATH = "notebooks/k04_full_data_three_family_ensemble.ipynb"
K04_MAX_NOTEBOOK_SIZE_BYTES = 900000


class K04PipelineError(K03PipelineError):
    """Invalid K04 full-data configuration, training data, fit or inference contract."""


@dataclass
class K04ComponentTrainingArtifact:
    component_id: str
    m7_candidate_id: str
    family: str
    model_kind: str
    feature_space: str | None
    blocks: tuple[str, ...] | None
    policy: str
    raw_feature_columns: tuple[str, ...]
    feature_manifest: dict[str, Any]
    preprocessor: Any
    preprocessor_manifest: dict[str, Any]
    raw_training_features: pd.DataFrame
    encoded_training_matrix: pd.DataFrame
    model: Any
    model_diagnostics: dict[str, Any]
    model_params: dict[str, Any]
    model_fingerprint: str
    training_reference_scores: np.ndarray
    normalizer: TrainingReferenceECDF
    normalizer_metadata: dict[str, Any]
    training_reference_fingerprint: str
    training_reference_stats: dict[str, Any]


@dataclass
class K04TrainingArtifact:
    config: dict[str, Any]
    training_membership_sha256: str
    training_target_counts: dict[str, int]
    training_study_type_counts: dict[str, int]
    training_file_hashes_verified: bool
    training_file_sha256: dict[str, str]
    component_order: tuple[str, ...]
    components: dict[str, K04ComponentTrainingArtifact]
    previously_held_out_confirmation_patients_absorbed: int = K04_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS
    in_sample_concordance_computed: bool = False
    historical_confirmation_estimate_not_independent_for_k04: bool = True


@dataclass
class K04ComponentInferenceResult:
    component_id: str
    raw_feature_columns: tuple[str, ...]
    raw_features: pd.DataFrame
    encoded_features: pd.DataFrame
    raw_predictions: np.ndarray
    normalized_predictions: np.ndarray
    normalizer_metadata: dict[str, Any]


@dataclass
class K04InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    components: dict[str, K04ComponentInferenceResult]
    ensemble_predictions: np.ndarray
    validation_summary: dict[str, Any]


@dataclass
class K04RunResult:
    training: K04TrainingArtifact
    inference: K04InferenceResult
    submission_path: str | None
    submission_summary: dict[str, Any]
    sample_submission_summary: dict[str, Any]


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_training_population_contract(population: Mapping[str, Any]) -> None:
    required = (
        "fit_partition",
        "total_labeled_patients",
        "observed_events",
        "right_censored_observations",
        "study_type",
        "min_progressday_gt_days",
        "training_membership_sha256",
        "training_data_integrity_sha256",
        "confirmation_partition_patients_included_in_training",
        "used_development_and_confirmation_union",
        "verify_training_file_hashes_at_fit",
        "no_hidden_test_files_used_for_training",
    )
    for key in required:
        if key not in population:
            raise K04PipelineError(f"K04 training_population missing field: {key}")
    if population["fit_partition"] != "complete_1146_labeled_registry_training_population":
        raise K04PipelineError("K04 fit partition must be the complete 1,146-patient labeled registry population")
    if (
        int(population["total_labeled_patients"]) != K04_TRAINING_TOTAL_PATIENTS
        or int(population["observed_events"]) != K04_TRAINING_EVENTS
        or int(population["right_censored_observations"]) != K04_TRAINING_CENSORED
    ):
        raise K04PipelineError("K04 training population counts mismatch")
    if str(population["study_type"]) != K04_STUDY_TYPE:
        raise K04PipelineError("K04 training population must be registry STUDYTYPE=2")
    if float(population["min_progressday_gt_days"]) != K04_MIN_PROGRESSDAY_GT_DAYS:
        raise K04PipelineError("K04 training population Day-99 landmark contract mismatch")
    if population["training_membership_sha256"] != K04_TRAINING_MEMBERSHIP_SHA256:
        raise K04PipelineError("K04 training membership fingerprint mismatch")
    hashes = population["training_data_integrity_sha256"]
    if not isinstance(hashes, Mapping) or dict(hashes) != K04_TRAINING_FILE_SHA256:
        raise K04PipelineError("K04 locked training-file integrity map mismatch")
    if int(population["confirmation_partition_patients_included_in_training"]) != K04_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS:
        raise K04PipelineError("K04 must include the 172 previously held-out confirmation patients in training")
    if (
        population["used_development_and_confirmation_union"] is not True
        or population["verify_training_file_hashes_at_fit"] is not True
        or population["no_hidden_test_files_used_for_training"] is not True
    ):
        raise K04PipelineError("K04 training-population safety flags mismatch")


def _scientific_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    ensemble = config["ensemble"]
    normalization = ensemble["normalization"]
    return {
        "component_order": list(config["component_order"]),
        "components": config["components"],
        "preprocessing": config["preprocessing"],
        "ensemble_functional": {
            "method": ensemble["method"],
            "weights": ensemble["weights"],
            "normalization_method": normalization["method"],
            "normalization_formula": normalization["formula"],
            "fit_on_test_or_validation_data": normalization["fit_on_test_or_validation_data"],
            "higher_is_higher_risk": normalization["higher_is_higher_risk"],
            "component_prediction_semantics": ensemble["component_prediction_semantics"],
        },
    }


def k04_scientific_definition_sha256(config: Mapping[str, Any]) -> str:
    return sha256_text(_canonical_json(_scientific_payload(config)))


def load_k04_config(
    config_or_path: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Load and strictly validate the independent K04 full-data release config."""

    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K04PipelineError(f"K04 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise K04PipelineError("K04 configuration is not valid UTF-8 JSON") from exc
    if config.get("schema_version") != K04_CONFIG_SCHEMA:
        raise K04PipelineError("K04 configuration schema_version mismatch")
    if config.get("milestone") != K04_MILESTONE:
        raise K04PipelineError("K04 configuration milestone mismatch")
    if config.get("starting_checkpoint") != K04_STARTING_CHECKPOINT:
        raise K04PipelineError("K04 configuration starting_checkpoint mismatch")
    if config.get("candidate_id") != K04_CANDIDATE_ID or config.get("ensemble_id") != K04_ENSEMBLE_ID:
        raise K04PipelineError("K04 candidate/ensemble identity mismatch")
    if not str(config.get("date", "")).strip():
        raise K04PipelineError("K04 configuration date missing")
    required = (
        "authorization",
        "accepted_k03_reference",
        "training_population",
        "component_order",
        "components",
        "ensemble",
        "preprocessing",
        "deployment",
        "allowed_scientific_change",
    )
    for key in required:
        if key not in config:
            raise K04PipelineError(f"K04 configuration missing key: {key}")

    auth = config["authorization"]
    for key in (
        "model_research_closed",
        "no_model_search_or_optimization",
        "no_hyperparameter_or_weight_tuning",
        "no_outer_fold_model_averaging",
        "no_feature_search",
        "no_additional_confirmation_scoring",
        "no_in_sample_concordance_as_generalization_evidence",
        "no_k03_config_or_notebook_modification",
        "all_architecture_except_training_population_and_learned_parameters_locked",
    ):
        if auth.get(key) is not True:
            raise K04PipelineError(f"K04 authorization guard must be true: {key}")
    if auth.get("automatic_kaggle_submission_authorized") is not False:
        raise K04PipelineError("K04 automatic Kaggle submission is not authorized")
    if auth.get("full_1146_training_authorized") is not True:
        raise K04PipelineError("K04 full 1,146-patient training authorization missing")
    if not str(auth.get("owner_authorization_reference", "")).strip():
        raise K04PipelineError("K04 Owner authorization reference missing")

    accepted = config["accepted_k03_reference"]
    if (
        accepted.get("k03_config_path") != K04_ACCEPTED_K03_CONFIG_PATH
        or accepted.get("k03_config_sha256") != K04_ACCEPTED_K03_CONFIG_SHA256
        or accepted.get("m7_config_sha256") != K04_ACCEPTED_M7_CONFIG_SHA256
        or accepted.get("scientific_definition_sha256") != K04_SCIENTIFIC_DEFINITION_SHA256
    ):
        raise K04PipelineError("K04 accepted K03 reference contract mismatch")
    if accepted.get("historical_confirmation_is_independent_for_k04") is not False:
        raise K04PipelineError("K04 must record historical confirmation non-independence")
    if not str(accepted.get("historical_confirmation_note", "")).strip():
        raise K04PipelineError("K04 historical confirmation note missing")

    _validate_training_population_contract(config["training_population"])

    allowed = config["allowed_scientific_change"]
    expected_allowed = (
        "training-population membership only (all 1,146 labeled registry patients "
        "instead of the frozen 974-patient development partition), with deterministic "
        "changes in learned preprocessing support/parameters, encoded feature support, "
        "model parameters and training-reference ECDF distributions"
    )
    if allowed.get("only_training_population_membership_and_learned_parameters_change") is not True:
        raise K04PipelineError("K04 allowed-change contract missing")
    if allowed.get("allowed_difference_description") != expected_allowed:
        raise K04PipelineError("K04 allowed scientific difference description mismatch")
    if allowed.get("no_second_normalization_of_combined_score") is not True:
        raise K04PipelineError("K04 no-second-normalization guard missing")

    if tuple(config["component_order"]) != K03_COMPONENT_ORDER:
        raise K04PipelineError("K04 component order mismatch")
    components = config["components"]
    if not isinstance(components, Mapping) or set(components) != set(K03_COMPONENT_ORDER):
        raise K04PipelineError("K04 components set mismatch")
    for cid in K03_COMPONENT_ORDER:
        try:
            _validate_component_config(
                cid,
                components[cid],
                K03_COMPONENT_M7_IDS[cid],
                expected_raw_count=K03_EXPECTED_RAW_COUNTS[cid],
            )
        except K03PipelineError as exc:
            raise K04PipelineError(str(exc)) from exc
        raw_cols = list(components[cid]["raw_feature_columns"])
        if len(raw_cols) != K03_EXPECTED_RAW_COUNTS[cid] or len(set(raw_cols)) != len(raw_cols):
            raise K04PipelineError(f"K04 raw feature column contract mismatch: {cid}")

    ensemble = config["ensemble"]
    if ensemble.get("method") != "equal_weight_average_of_training_reference_ecdf_midrank_normalized_component_risks":
        raise K04PipelineError("K04 ensemble method mismatch")
    weights = ensemble.get("weights", {})
    if set(weights) != set(K03_COMPONENT_ORDER) or abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-12:
        raise K04PipelineError("K04 equal-weight ensemble contract mismatch")
    for cid in K03_COMPONENT_ORDER:
        if abs(float(weights[cid]) - (1.0 / 3.0)) > 1e-15:
            raise K04PipelineError("K04 component weights must be equal one-third each")
    norm = ensemble.get("normalization", {})
    if (
        norm.get("method") != "training_reference_empirical_cdf_midrank"
        or norm.get("formula") != "F(r) = (number of reference scores below r + 0.5 * number of reference scores equal to r) / number of reference scores"
        or norm.get("reference") != K04_EXPECTED_ROLE_REFERENCE
        or norm.get("fit_on_test_or_validation_data") is not False
        or norm.get("higher_is_higher_risk") is not True
    ):
        raise K04PipelineError("K04 ECDF normalization contract mismatch")
    if k04_scientific_definition_sha256(config) != K04_SCIENTIFIC_DEFINITION_SHA256:
        raise K04PipelineError(
            "K04 components/preprocessing/ensemble differ from accepted K03 scientific definition"
        )

    deployment = config["deployment"]
    if tuple(deployment.get("kaggle_install_dependencies", [])) != K04_KAGGLE_INSTALL_DEPENDENCIES:
        raise K04PipelineError("K04 Kaggle dependency pins mismatch")
    if tuple(deployment.get("required_runtime_modules", [])) != K04_REQUIRED_RUNTIME_MODULES:
        raise K04PipelineError("K04 required runtime modules mismatch")
    if (
        deployment.get("notebook_path") != K04_NOTEBOOK_PATH
        or deployment.get("default_kaggle_competition_data_root") != K04_DEFAULT_COMPETITION_DATA_ROOT
        or deployment.get("submission_path") != K04_DEFAULT_SUBMISSION_PATH
        or int(deployment.get("max_notebook_size_bytes", -1)) != K04_MAX_NOTEBOOK_SIZE_BYTES
    ):
        raise K04PipelineError("K04 deployment paths/size contract mismatch")
    for flag in (
        "runtime_dependency_diagnostics_required",
        "enforce_pinned_runtime_dependency_versions",
        "readable_plain_python_cells",
        "no_embedded_patient_records",
        "no_external_model_checkpoints_required",
        "dynamic_test_cohort_required",
        "sample_submission_alignment_required",
        "internet_access_prohibited",
    ):
        if deployment.get(flag) is not True:
            raise K04PipelineError(f"K04 deployment guard must be true: {flag}")
    for flag in (
        "runtime_install_commands_allowed",
        "runtime_dependency_bundles_allowed",
        "gpu_required",
        "automatic_submission_allowed",
        "hidden_test_rows_or_ids_hardcoded",
    ):
        if deployment.get(flag) is not False:
            raise K04PipelineError(f"K04 deployment guard must be false: {flag}")
    if list(deployment.get("env_overrides", [])) != [
        "K04_DATA_ROOT",
        "K04_INFERENCE_ROOT",
        "K04_INFERENCE_SPLIT",
        "K04_SUBMISSION_PATH",
    ]:
        raise K04PipelineError("K04 local environment override names mismatch")
    if list(deployment.get("submission_columns", [])) != list(K03_EXPECTED_COLUMNS):
        raise K04PipelineError("K04 submission column contract mismatch")
    return config, config_sha


def training_membership_sha256(patient_ids: Iterable[str]) -> str:
    return development_membership_sha256([str(pid) for pid in patient_ids])


def verify_k04_training_file_integrity(
    data_root: str | Path, k04_config: Mapping[str, Any]
) -> dict[str, str]:
    config, _ = load_k04_config(k04_config)
    root = Path(data_root)
    hashes: dict[str, str] = {}
    expected = config["training_population"]["training_data_integrity_sha256"]
    for rel, expected_sha in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            raise K04PipelineError(f"K04 training file missing: {rel}")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise K04PipelineError(f"K04 training file integrity SHA-256 mismatch: {rel}")
        hashes[str(rel)] = actual
    return hashes


def load_k04_inference_sources(
    data_root: str | Path,
    *,
    split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> M5InferenceSources:
    """Accepted dynamic inference loader with explicit missing-table handling.

    Feature semantics are identical to accepted M5 inference feature
    construction. Missing supplementary table files are treated as empty
    tables for the dynamic cohort; patients without records remain present.
    """

    root = Path(data_root)
    split_name = str(split)
    main_path = root / f"{split_name}.csv"
    if not main_path.is_file():
        raise FileNotFoundError(f"Inference main table not found: {main_path.name}")
    raw_main = load_table(main_path)
    _validate_uid_series(raw_main["USUBJID"], f"{split_name}.csv", unique=True)
    if "STUDYTYPE" not in raw_main.columns:
        raise M5FeatureFactoryError(f"{split_name}.csv missing required STUDYTYPE column")
    allowed_ids: set[str] | None = None
    if include_ids is not None:
        keep = [str(pid) for pid in include_ids]
        if len(set(keep)) != len(keep):
            raise M5FeatureFactoryError("include_ids contains duplicate patient identifiers")
        allowed_ids = set(keep)
        present = set(raw_main["USUBJID"].astype(str))
        missing = allowed_ids - present
        if missing:
            raise M5FeatureFactoryError(
                f"include_ids requests {len(missing)} patients absent from {split_name}.csv"
            )
        raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(allowed_ids)].copy(deep=True)
    original_order_ids = tuple(str(pid) for pid in raw_main["USUBJID"].tolist())
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    alignment = PatientAlignment(patient_ids=tuple(raw_main["USUBJID"].astype(str)))
    metadata = StudyMetadata(study_type=tuple(raw_main["STUDYTYPE"].astype(str).str.strip()))
    main_source = _select_columns(raw_main, M5_MAIN_COLUMNS, f"{split_name}.csv")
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
                    raise M5FeatureFactoryError(
                        f"{split_name}/{table}.csv missing required USUBJID column"
                    )
                _validate_uid_series(raw_table["USUBJID"], f"{split_name}/{table}.csv", unique=False)
                outside = set(raw_table["USUBJID"].astype(str)) - allowed_for_supp
                if outside:
                    raise M5FeatureFactoryError(
                        f"{split_name}/{table}.csv contains {len(outside)} patients absent from {split_name}.csv"
                    )
        supplementary[table] = _select_columns(
            raw_table, columns, f"{split_name}/{table}.csv"
        )
    return M5InferenceSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        alignment=alignment,
        metadata=metadata,
        original_order_ids=original_order_ids,
    )


def fit_k04_full_data_model(
    *,
    data_root: str | Path,
    k04_config: Mapping[str, Any] | str | Path,
) -> K04TrainingArtifact:
    """Fit the exact locked K03 architecture on all 1,146 labeled registry patients."""

    config, _ = load_k04_config(k04_config)
    root = Path(data_root)
    verified_file_hashes = verify_k04_training_file_integrity(root, config)
    sources = load_m5_feature_sources(root)
    ids = [str(pid) for pid in sources.alignment.patient_ids]
    if len(ids) != K04_TRAINING_TOTAL_PATIENTS or len(set(ids)) != len(ids):
        raise K04PipelineError("K04 training membership count/uniqueness mismatch")
    membership_sha = training_membership_sha256(ids)
    if membership_sha != K04_TRAINING_MEMBERSHIP_SHA256:
        raise K04PipelineError("K04 full training membership fingerprint mismatch")
    study_counts: dict[str, int] = {}
    for value in sources.metadata.study_type:
        study_counts[str(value)] = study_counts.get(str(value), 0) + 1
    if study_counts != {K04_STUDY_TYPE: K04_TRAINING_TOTAL_PATIENTS}:
        raise K04PipelineError("K04 training population must be uniformly registry STUDYTYPE=2")
    events = int(np.sum(sources.targets.event == 1))
    censored = int(np.sum(sources.targets.event == 0))
    if events != K04_TRAINING_EVENTS or censored != K04_TRAINING_CENSORED:
        raise K04PipelineError("K04 training event/censoring counts mismatch")
    if not bool(np.all(sources.targets.time > K04_MIN_PROGRESSDAY_GT_DAYS)):
        raise K04PipelineError("K04 training Day-99 landmark contract mismatch")
    target_counts = {
        "n_patients": int(len(ids)),
        "events": events,
        "censored": censored,
    }
    component_artifacts: dict[str, K04ComponentTrainingArtifact] = {}
    for component_id in K03_COMPONENT_ORDER:
        component_cfg = config["components"][component_id]
        dataset, kinds, prep_config, preprocessor = _build_component_dataset(
            sources, component_cfg, config
        )
        if len(dataset.X) != K04_TRAINING_TOTAL_PATIENTS:
            raise K04PipelineError(f"K04 component dataset row count mismatch: {component_id}")
        if list(dataset.X.columns) != list(component_cfg["raw_feature_columns"]):
            raise K04PipelineError(f"K04 component raw feature order mismatch: {component_id}")
        guard = FoldIsolationGuard(
            sources.alignment.patient_ids,
            protected_ids=(),
            stage=f"k04_full_data_fit:{component_id}",
        )
        guarded = GuardedM5Preprocessor(preprocessor, guard)
        train_partition = FoldPartition(
            X=dataset.X,
            targets=dataset.targets,
            alignment=dataset.alignment,
            metadata=dataset.metadata,
            role="train",
        )
        guarded.fit(train_partition)
        X_encoded = guarded.transform(dataset.X).reset_index(drop=True)
        model, diagnostics, model_params, model_fingerprint = _fit_component_model(
            component_cfg, X_encoded, dataset.targets
        )
        raw_train_predictions = np.asarray(model.predict(X_encoded), dtype=float).reshape(-1)
        if len(raw_train_predictions) != len(dataset.X) or not bool(np.isfinite(raw_train_predictions).all()):
            raise K04PipelineError(f"{component_id}: non-finite/mis-sized K04 training reference predictions")
        if component_id == "component_b_xgbcox_ecog" and not bool((raw_train_predictions > 0.0).all()):
            raise K04PipelineError("K04 component B training reference hazard predictions must be positive")
        normalizer = TrainingReferenceECDF.fit(raw_train_predictions)
        normalizer_metadata = normalizer.metadata()
        normalizer_metadata["reference_min"] = float(np.min(raw_train_predictions))
        normalizer_metadata["reference_max"] = float(np.max(raw_train_predictions))
        normalizer_metadata["reference_mean"] = float(np.mean(raw_train_predictions))
        ref_fp, ref_stats = _training_reference_summary(raw_train_predictions)
        component_artifacts[component_id] = K04ComponentTrainingArtifact(
            component_id=component_id,
            m7_candidate_id=str(component_cfg["m7_candidate_id"]),
            family=str(component_cfg["family"]),
            model_kind=str(component_cfg["model_kind"]),
            feature_space=component_cfg.get("feature_space"),
            blocks=tuple(component_cfg["blocks"]) if component_cfg.get("blocks") is not None else None,
            policy=str(component_cfg["policy"]),
            raw_feature_columns=tuple(dataset.X.columns),
            feature_manifest=dict(dataset.manifest),
            preprocessor=preprocessor,
            preprocessor_manifest=preprocessor.describe(),
            raw_training_features=dataset.X.reset_index(drop=True).copy(deep=True),
            encoded_training_matrix=X_encoded.copy(deep=True),
            model=model,
            model_diagnostics=diagnostics,
            model_params=model_params,
            model_fingerprint=model_fingerprint,
            training_reference_scores=raw_train_predictions.copy(),
            normalizer=normalizer,
            normalizer_metadata=normalizer_metadata,
            training_reference_fingerprint=ref_fp,
            training_reference_stats=ref_stats,
        )
    return K04TrainingArtifact(
        config=config,
        training_membership_sha256=membership_sha,
        training_target_counts=target_counts,
        training_study_type_counts=study_counts,
        training_file_hashes_verified=True,
        training_file_sha256=verified_file_hashes,
        component_order=K03_COMPONENT_ORDER,
        components=component_artifacts,
    )


def predict_k04_inference(
    artifact: K04TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K04InferenceResult:
    config = artifact.config
    inference_sources = load_k04_inference_sources(inference_root, split=inference_split)
    sorted_ids = list(inference_sources.alignment.patient_ids)
    original_ids = (
        list(inference_sources.original_order_ids)
        if inference_sources.original_order_ids is not None
        else sorted_ids
    )
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K04PipelineError("K04 inference original order and alignment are inconsistent")
    order_idx = {pid: i for i, pid in enumerate(sorted_ids)}
    reorder = np.asarray([order_idx[pid] for pid in original_ids], dtype=int)
    component_results: dict[str, K04ComponentInferenceResult] = {}
    for component_id in artifact.component_order:
        component_cfg = config["components"][component_id]
        component_artifact = artifact.components[component_id]
        raw_manifest = (
            build_m5_inference_features(
                inference_sources,
                feature_space=component_cfg.get("feature_space"),
                blocks=list(component_cfg["blocks"]) if component_cfg.get("blocks") is not None else None,
                acquisition_restricted=True,
            )
            if component_cfg.get("blocks") is not None
            else build_m5_inference_features(
                inference_sources,
                feature_space=component_cfg.get("feature_space"),
                acquisition_restricted=True,
            )
        )
        _validate_component_inference_frame(
            component_cfg,
            raw_manifest.manifest,
            raw_manifest.X.columns,
            component_id=f"k04_{component_id}",
        )
        sorted_X = raw_manifest.X.reset_index(drop=True)
        if len(sorted_X) != len(sorted_ids):
            raise K04PipelineError(f"{component_id}: inference feature row count mismatch")
        raw_ordered = sorted_X.iloc[reorder].reset_index(drop=True).copy(deep=True)
        if tuple(raw_ordered.columns) != component_artifact.raw_feature_columns:
            raise K04PipelineError(f"{component_id}: inference raw feature columns/order differ from K04 training")
        encoded_ordered = component_artifact.preprocessor.transform(raw_ordered).reset_index(drop=True)
        raw_predictions = np.asarray(
            component_artifact.model.predict(encoded_ordered), dtype=float
        ).reshape(-1)
        if len(raw_predictions) != len(original_ids) or not bool(np.isfinite(raw_predictions).all()):
            raise K04PipelineError(f"{component_id}: non-finite/mis-sized K04 inference predictions")
        if component_id == "component_b_xgbcox_ecog" and not bool((raw_predictions > 0.0).all()):
            raise K04PipelineError("K04 component B inference hazard predictions must be positive")
        normalized = np.asarray(
            component_artifact.normalizer.transform(raw_predictions), dtype=float
        ).reshape(-1)
        if len(normalized) != len(original_ids) or not bool(np.isfinite(normalized).all()):
            raise K04PipelineError(f"{component_id}: non-finite/mis-sized K04 normalized predictions")
        if bool(np.any(normalized < -1e-12)) or bool(np.any(normalized > 1.0 + 1e-12)):
            raise K04PipelineError(f"{component_id}: K04 normalized predictions outside [0,1]")
        component_results[component_id] = K04ComponentInferenceResult(
            component_id=component_id,
            raw_feature_columns=tuple(raw_ordered.columns),
            raw_features=raw_ordered,
            encoded_features=encoded_ordered,
            raw_predictions=raw_predictions,
            normalized_predictions=normalized,
            normalizer_metadata=dict(component_artifact.normalizer_metadata),
        )
    normalized_stack = np.vstack(
        [component_results[cid].normalized_predictions for cid in artifact.component_order]
    )
    ensemble_predictions = np.mean(normalized_stack, axis=0)
    if len(ensemble_predictions) != len(original_ids) or not bool(np.isfinite(ensemble_predictions).all()):
        raise K04PipelineError("K04 ensemble produced non-finite/mis-sized predictions")
    if bool(np.any(ensemble_predictions < -1e-12)) or bool(np.any(ensemble_predictions > 1.0 + 1e-12)):
        raise K04PipelineError("K04 ensemble normalized predictions outside [0,1]")
    submission = pd.DataFrame(
        {"USUBJID": list(original_ids), "prediction": ensemble_predictions.astype(float)}
    )
    validation_summary = validate_submission_frame(submission, original_ids)
    validation_summary["predictions_normalized_risk_in_unit_interval"] = True
    return K04InferenceResult(
        submission=submission,
        original_order_ids=tuple(original_ids),
        components=component_results,
        ensemble_predictions=ensemble_predictions,
        validation_summary=validation_summary,
    )


def run_k04_calibration(
    *,
    data_root: str | Path,
    k04_config: Mapping[str, Any] | str | Path,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K04RunResult:
    config, _ = load_k04_config(k04_config)
    artifact = fit_k04_full_data_model(data_root=data_root, k04_config=config)
    inference_source_root = Path(inference_root) if inference_root is not None else Path(data_root)
    inference_result = predict_k04_inference(
        artifact, inference_source_root, inference_split=inference_split
    )
    sample_summary = validate_sample_submission_alignment(
        inference_source_root, inference_result.original_order_ids
    )
    submission_summary: dict[str, Any] = dict(inference_result.validation_summary)
    if output_path is not None:
        written = write_submission_csv(
            inference_result.submission,
            output_path,
            expected_ids=inference_result.original_order_ids,
        )
        submission_summary = validate_submission_file(
            written, inference_result.original_order_ids
        )
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    return K04RunResult(
        training=artifact,
        inference=inference_result,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )


def aggregate_k04_run_summary(result: K04RunResult) -> dict[str, Any]:
    artifact = result.training
    comp_summary: dict[str, Any] = {}
    for component_id in artifact.component_order:
        comp = artifact.components[component_id]
        encoded = comp.encoded_training_matrix
        comp_summary[component_id] = {
            "component_id": component_id,
            "m7_candidate_id": comp.m7_candidate_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "feature_space": comp.feature_space,
            "blocks": list(comp.blocks) if comp.blocks is not None else [],
            "policy": comp.policy,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": int(encoded.shape[1]),
            "encoded_feature_names_sha256": comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "encoded_training_matrix_sha256": sha256_bytes(
                np.ascontiguousarray(encoded.to_numpy(dtype=float)).astype("<f8").tobytes()
            ),
            "raw_training_feature_count": int(comp.raw_training_features.shape[1]),
            "model_params": dict(comp.model_params),
            "model_diagnostics": dict(comp.model_diagnostics),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": dict(comp.training_reference_stats),
            "normalizer_metadata": dict(comp.normalizer_metadata),
            "preprocessor_manifest": dict(comp.preprocessor_manifest),
        }
    inf = result.inference
    component_inference = {
        cid: {
            "raw_feature_count": int(len(inf.components[cid].raw_feature_columns)),
            "encoded_feature_count": int(inf.components[cid].encoded_features.shape[1]),
            "raw_prediction_min": float(np.min(inf.components[cid].raw_predictions)),
            "raw_prediction_max": float(np.max(inf.components[cid].raw_predictions)),
            "normalized_prediction_min": float(np.min(inf.components[cid].normalized_predictions)),
            "normalized_prediction_max": float(np.max(inf.components[cid].normalized_predictions)),
            "normalized_predictions_finite": bool(
                np.isfinite(inf.components[cid].normalized_predictions).all()
            ),
        }
        for cid in artifact.component_order
    }
    ens = np.asarray(inf.ensemble_predictions, dtype=float)
    return {
        "candidate_id": artifact.config["candidate_id"],
        "ensemble_id": artifact.config["ensemble_id"],
        "pipeline_version": K04_PIPELINE_VERSION,
        "milestone": K04_MILESTONE,
        "starting_checkpoint": artifact.config["starting_checkpoint"],
        "component_order": list(artifact.component_order),
        "component_summaries": comp_summary,
        "ensemble": {
            "method": artifact.config["ensemble"]["method"],
            "weights": dict(artifact.config["ensemble"]["weights"]),
            "normalization": dict(artifact.config["ensemble"]["normalization"]),
            "equal_weights": True,
            "higher_is_higher_risk": True,
        },
        "training_population": {
            "fit_partition": artifact.config["training_population"]["fit_partition"],
            "training_patients": int(artifact.training_target_counts["n_patients"]),
            "training_events": int(artifact.training_target_counts["events"]),
            "training_censored": int(artifact.training_target_counts["censored"]),
            "training_study_type_counts": dict(artifact.training_study_type_counts),
            "training_membership_sha256": artifact.training_membership_sha256,
            "training_file_hashes_verified": artifact.training_file_hashes_verified,
            "previously_held_out_confirmation_patients_absorbed": int(
                artifact.previously_held_out_confirmation_patients_absorbed
            ),
            "in_sample_concordance_computed": artifact.in_sample_concordance_computed,
            "historical_confirmation_estimate_not_independent_for_k04": (
                artifact.historical_confirmation_estimate_not_independent_for_k04
            ),
        },
        "inference_patients": int(len(ens)),
        "ensemble_prediction_stats": {
            "min": float(np.min(ens)),
            "max": float(np.max(ens)),
            "mean": float(np.mean(ens)),
            "finite": bool(np.isfinite(ens).all()),
            "normalized_risk_in_unit_interval": bool(
                np.all(ens >= -1e-12) and np.all(ens <= 1.0 + 1e-12)
            ),
            "unique_count": int(len(np.unique(ens))),
        },
        "component_inference_stats": component_inference,
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }
