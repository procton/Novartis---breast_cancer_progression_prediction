"""M8C.4 temporal feature harmonization and schedule-robust survival campaign runner.

Local CPU-first registry research on the frozen 974-patient M3 development
partition only. All patient-level checkpoints stay under ignored artifacts/m8c4/;
committed reports contain aggregate-only evidence without patient identifiers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import resource
import sys
import time
from dataclasses import dataclass, replace
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    subset_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import (
    M8C4_SCHEDULE_VERSION,
    QOL_TABLES,
    SCHEDULE_TABLES,
    apply_schedule_stress,
    schedule_stress_catalog,
)
from novartis_pfs.features.m8c4_temporal import (
    ALL_HARMONIZED_COLUMNS,
    APPEARANCE_SPECS,
    ECOG_HARMONIZED_COLUMNS,
    HARMONIZED_GROUP_COLUMNS,
    M8C4_TEMPORAL_VERSION,
    QOL_HARMONIZED_COLUMNS,
    SECONDARY_VITALS_COLUMNS,
    WEIGHT_HARMONIZED_COLUMNS,
    WINDOW_DEFINITIONS,
    M8C4TemporalError,
    _parse_finite_points,
    apply_fold_support_filter,
    build_harmonized_temporal_features,
    build_m8c4_representation_dataset,
    select_baseline_point,
    select_recent_baseline_point,
    select_window_point,
    temporal_feature_specs,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m5_runner import (
    _aggregate_primary_from_repeats,
    _compact_preprocessing_for_cv,
)
from novartis_pfs.modeling.m6_models import fit_xgboost_aft_model
from novartis_pfs.modeling.m7_analysis import _aggregate_robustness, _within_domain_oof
from novartis_pfs.modeling.m7_augmentation import (
    apply_ecog_policy,
    empty_supplementary_tables,
    thin_m5_sources,
)
from novartis_pfs.modeling.m7_runner import (
    ECOG_SCENARIO_SPECS,
    _assert_fold_counts,
    _score_partition,
)
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.m8c_runner import (
    ENSEMBLE_REFERENCE_ID,
    _aligned_prediction_map,
    _load_and_verify_reference_checkpoints,
    _pairwise_disagreement_performance,
    _resolve_repo_path,
    _sha256_file,
    _sha256_text,
    _validate_all_checkpoints,
    compute_complementarity_m8c,
)
from novartis_pfs.modeling.m8c3_runner import (
    _compact_pair_weight_diagnostics,
    _perturbation_diagnostics,
)
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.perturbations import load_zero_support_columns
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    SurvivalTargets,
    split_feature_dataset,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError
from novartis_pfs.validation.metric import fold_registry_concordance, pairwise_diagnostics

M8C4_CONFIG_SCHEMA = "m8c4-temporal-harmonization-config-v1"
M8C4_RUNNER_VERSION = "m8c4-experiment-v1"
M8C4_CHECKPOINT_SCHEMA = "m8c4-fold-checkpoint-v1"
REPORT_DATE = "2026-12-24"
K01_REF = "REF_K01_ECOG_FIXED"
K02_REF = "REF_K02_AFT_XGB_ECOG_FIXED"
K03_REF = "REF_K03_THREE_FAMILY_ENSEMBLE"
EXPECTED_SCHEDULE_IDS = (
    "SCHED_28D_CADENCE",
    "SCHED_56D_CADENCE",
    "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED",
    "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP",
    "SCHED_COMPLETE_QOL_DROPOUT",
)
EXPECTED_REPRESENTATION_IDS = (
    "A_CLINICAL_BASELINE",
    "B_LEGACY_ECOG",
    "C_HARMONIZED_ECOG",
    "D_LEGACY_ECOG_WEIGHT",
    "E_HARMONIZED_ECOG_WEIGHT",
    "F_LEGACY_ECOG_QOL",
    "G_HARMONIZED_ECOG_QOL",
    "H_HARMONIZED_COMBINED",
    "D2_LEGACY_ECOG_WEIGHT_HRBP",
    "E2_HARMONIZED_ECOG_WEIGHT_HRBP",
)
PROTECTED_ARTIFACT_HASHES = {
    "src/novartis_pfs/features/m5_factory.py": "dc5015bd41c02601eb72718e71ae59d38ef5c9acac3f97a93d45cff3e5fd36f1",
    "src/novartis_pfs/features/factory.py": "f45557f16c2a4995cbf76ee021b36a34d48eb2dd9c3c7810563995f3593d6354",
    "reports/m5_feature_space_manifest.json": "92d585ede0f44e662472a0f166cabaa1e673a9b208958940698a2a9c63740fb4",
    "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
    "notebooks/k03_three_family_ensemble.ipynb": "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421",
    "configs/m3_validation.json": "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502",
    "reports/m3_fold_manifest.json": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
}


class M8C4ExperimentError(RuntimeError):
    """M8C.4 configuration/integrity failure."""


class M8C4CheckpointError(M8C4ExperimentError):
    """Invalid or mismatched M8C.4 checkpoint."""


@dataclass(frozen=True)
class M8C4CandidateSpec:
    candidate_id: str
    stage: str
    role: str
    family: str
    model_kind: str
    representation_id: str | None
    model_config_id: str | None
    source: str
    description: str


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sha_state(value: Any) -> str:
    return hashlib.sha256(_canonical_json(_json_safe(value)).encode("utf-8")).hexdigest()


def load_m8c4_config(
    config_path: str | Path = "configs/m8c4_temporal_harmonization.json",
) -> tuple[dict[str, Any], str, dict[str, M8C4CandidateSpec]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M8C4ExperimentError(f"M8C.4 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M8C4ExperimentError("M8C.4 configuration is not valid JSON") from exc
    required = (
        "milestone", "starting_checkpoint", "owner_reported_external_evaluation", "local_references",
        "frozen_m3", "m7_reference", "m8c_clinical_pseudo_domain_reference", "data_root",
        "preprocessing", "temporal_harmonization", "schedule_stress", "representations", "models",
        "candidates", "matched_representation_pairs", "supplementary_representation_pairs",
        "stage_b_screening", "stage_c_validation", "bootstrap", "robustness", "complementarity",
        "pseudo_domain_diagnostics", "integrity_requirements", "expected_deliverables",
    )
    if not isinstance(config, dict) or config.get("schema_version") != M8C4_CONFIG_SCHEMA:
        raise M8C4ExperimentError("M8C.4 configuration schema_version mismatch")
    for key in required:
        if key not in config:
            raise M8C4ExperimentError(f"M8C.4 configuration missing key: {key}")
    if str(config["milestone"]) != "M8C.4":
        raise M8C4ExperimentError("M8C.4 milestone mismatch")
    if str(config["starting_checkpoint"]) != "1303e5e6f102c6c045d041499a338127dca25e24":
        raise M8C4ExperimentError("M8C.4 starting checkpoint mismatch")
    if str(config["data_root"]) != "data":
        raise M8C4ExperimentError("M8C.4 data_root must be data")
    fm = config["frozen_m3"]
    if fm.get("development_partition_size") != 974 or fm.get("confirmation_partition_size") != 172:
        raise M8C4ExperimentError("M8C.4 frozen partition sizes must be 974/172")
    if fm.get("confirmation_partition_untouched") is not True:
        raise M8C4ExperimentError("M8C.4 must preserve confirmation partition")
    prep = config["preprocessing"]
    if prep.get("policy") != "clinical_value_focused" or prep.get("version") != "m5-preprocessing-v1":
        raise M8C4ExperimentError("M8C.4 preprocessing contract mismatch")
    th = config["temporal_harmonization"]
    if th.get("version") != M8C4_TEMPORAL_VERSION:
        raise M8C4ExperimentError("M8C.4 temporal harmonization version mismatch")
    if dict(th.get("windows", {})) != WINDOW_DEFINITIONS:
        raise M8C4ExperimentError("M8C.4 temporal windows mismatch")
    if float(th.get("weight_rate_minimum_time_separation_days", -1.0)) != 14.0:
        raise M8C4ExperimentError("M8C.4 weight rate minimum separation must be 14 days")
    sr = th.get("support_rule", {})
    if int(sr.get("min_fold_training_nonmissing", -1)) != 100 or int(sr.get("min_unique_values", -1)) != 2:
        raise M8C4ExperimentError("M8C.4 support rule mismatch")
    if sr.get("applies_to") != "new_m8c4_harmonized_features_only":
        raise M8C4ExperimentError("M8C.4 support rule scope mismatch")
    expected_group_counts = {g: len(cols) for g, cols in HARMONIZED_GROUP_COLUMNS.items()}
    if dict(th.get("expected_group_feature_counts", {})) != expected_group_counts:
        raise M8C4ExperimentError("M8C.4 expected group feature counts mismatch")
    sched = config["schedule_stress"]
    if sched.get("version") != M8C4_SCHEDULE_VERSION:
        raise M8C4ExperimentError("M8C.4 schedule stress version mismatch")
    if sched.get("status") != "explicitly_hypothetical_not_hidden_trial_reconstruction":
        raise M8C4ExperimentError("M8C.4 schedule stress status mismatch")
    scenario_ids = tuple(str(s["scenario_id"]) for s in sched.get("scenarios", []))
    if scenario_ids != EXPECTED_SCHEDULE_IDS:
        raise M8C4ExperimentError("M8C.4 schedule scenario IDs mismatch")
    catalog = schedule_stress_catalog()
    for scenario in sched["scenarios"]:
        sid = str(scenario["scenario_id"])
        if sid not in catalog or str(scenario["kind"]) != str(catalog[sid]["kind"]):
            raise M8C4ExperimentError(f"M8C.4 schedule scenario definition mismatch: {sid}")
    reps = config["representations"]
    if tuple(reps.keys()) != EXPECTED_REPRESENTATION_IDS:
        # Allow sorted-key JSON order: compare sets and require loader canonical expected IDs present.
        if set(reps.keys()) != set(EXPECTED_REPRESENTATION_IDS):
            raise M8C4ExperimentError("M8C.4 representation IDs mismatch")
    for rid, rcfg in reps.items():
        kind = str(rcfg.get("kind"))
        if kind not in {"m5_legacy", "harmonized"}:
            raise M8C4ExperimentError(f"Unsupported representation kind for {rid}: {kind}")
        if int(rcfg.get("expected_raw_feature_count", -1)) <= 0:
            raise M8C4ExperimentError(f"Invalid expected feature count for {rid}")
        if kind == "harmonized":
            groups = [str(g) for g in rcfg.get("harmonized_groups", [])]
            if not groups or any(g not in HARMONIZED_GROUP_COLUMNS for g in groups):
                raise M8C4ExperimentError(f"Invalid harmonized groups for {rid}")
        else:
            if not rcfg.get("m5_blocks"):
                raise M8C4ExperimentError(f"Legacy representation {rid} requires m5_blocks")
    models = config["models"]
    if set(models) != {"xgboost_aft_k02_fixed", "xgboost_cox_k03_component_fixed"}:
        raise M8C4ExperimentError("M8C.4 locked model configs mismatch")
    aft_p = models["xgboost_aft_k02_fixed"]["params"]
    cox_p = models["xgboost_cox_k03_component_fixed"]["params"]
    if (
        aft_p.get("max_depth") != 2 or aft_p.get("eta") != 0.05 or aft_p.get("num_boost_round") != 100
        or aft_p.get("min_child_weight") != 5.0 or aft_p.get("reg_lambda") != 1.0
    ):
        raise M8C4ExperimentError("M8C.4 K02 AFT fixed params mismatch")
    if (
        cox_p.get("max_depth") != 2 or cox_p.get("eta") != 0.05 or cox_p.get("num_boost_round") != 100
        or cox_p.get("min_child_weight") != 10.0 or cox_p.get("reg_lambda") != 10.0
    ):
        raise M8C4ExperimentError("M8C.4 K03 XGBoost Cox fixed params mismatch")
    specs: dict[str, M8C4CandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M8C4ExperimentError(f"Duplicate M8C.4 candidate_id: {cid}")
        source = str(entry.get("source", "m8c4_local_fit"))
        model_kind = str(entry["model_kind"])
        rep_id = entry.get("representation_id")
        rep_id_s = str(rep_id) if rep_id is not None else None
        if source == "m8c4_local_fit":
            if rep_id_s not in reps:
                raise M8C4ExperimentError(f"Candidate {cid} unknown representation: {rep_id_s}")
            mcid = str(entry.get("model_config_id", ""))
            if mcid not in models or str(models[mcid]["model_kind"]) != model_kind:
                raise M8C4ExperimentError(f"Candidate {cid} model config mismatch")
            if model_kind != str(reps[rep_id_s]["kind"]) and False:
                pass
        specs[cid] = M8C4CandidateSpec(
            candidate_id=cid,
            stage=str(entry.get("stage", "C")),
            role=str(entry.get("role", "candidate")),
            family=str(entry.get("family", model_kind)),
            model_kind=model_kind,
            representation_id=rep_id_s,
            model_config_id=str(entry.get("model_config_id")) if entry.get("model_config_id") else None,
            source=source,
            description=str(entry.get("description", cid)),
        )
    required_refs = {K01_REF, K02_REF, K03_REF}
    if not required_refs.issubset(specs):
        raise M8C4ExperimentError(f"M8C.4 missing references: {sorted(required_refs - set(specs))}")
    new_specs = [s for s in specs.values() if s.source == "m8c4_local_fit"]
    if len(new_specs) != 20:
        raise M8C4ExperimentError(f"M8C.4 expected 20 new candidates, found {len(new_specs)}")
    matched = config["matched_representation_pairs"]
    if len(matched) != 8:
        raise M8C4ExperimentError("M8C.4 expected 8 matched representation pairs")
    seen_pairs = set()
    for pair in matched:
        pid = str(pair["pair_id"])
        h = str(pair["harmonized_candidate"])
        l = str(pair["legacy_candidate"])
        if pid in seen_pairs or h not in specs or l not in specs:
            raise M8C4ExperimentError(f"Invalid matched pair: {pair}")
        seen_pairs.add(pid)
        hs, ls = specs[h], specs[l]
        if hs.model_kind != ls.model_kind or str(pair["model_kind"]) != hs.model_kind:
            raise M8C4ExperimentError(f"Matched pair model mismatch: {pid}")
        if hs.source != "m8c4_local_fit" or ls.source != "m8c4_local_fit":
            raise M8C4ExperimentError(f"Matched pair must compare new candidates: {pid}")
        if reps[str(hs.representation_id)]["kind"] != "harmonized" or reps[str(ls.representation_id)]["kind"] != "m5_legacy":
            raise M8C4ExperimentError(f"Matched pair representation kind mismatch: {pid}")
    for pair in config["supplementary_representation_pairs"]:
        for key in ("left_candidate", "right_candidate"):
            if str(pair[key]) not in specs:
                raise M8C4ExperimentError(f"Unknown supplementary pair candidate: {pair}")
    sb = config["stage_b_screening"]
    mr = sb.get("matched_rule", {})
    if (
        abs(float(mr.get("min_clean_improvement", -1)) - 0.003) > 1e-12
        or abs(float(mr.get("min_schedule_stress_mean_improvement", -1)) - 0.005) > 1e-12
        or abs(float(mr.get("max_clean_degradation_for_schedule_route", -1)) - 0.003) > 1e-12
    ):
        raise M8C4ExperimentError("M8C.4 Stage B thresholds mismatch")
    if tuple(str(s) for s in mr.get("schedule_scenarios", [])) != EXPECTED_SCHEDULE_IDS:
        raise M8C4ExperimentError("M8C.4 Stage B schedule scenario list mismatch")
    if [int(x) for x in sb.get("outer_folds", [])] != [0, 1, 2, 3, 4] or int(sb.get("repeat_seed", -1)) != 2027:
        raise M8C4ExperimentError("M8C.4 Stage B folds/repeat mismatch")
    if list(config["robustness"]["scenarios_evaluated"]) != [
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
        "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
        "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    ]:
        raise M8C4ExperimentError("M8C.4 robustness scenarios must equal accepted frozen 13")
    if config["bootstrap"]["n_resamples"] != 2000 or config["bootstrap"]["seed"] != 3201:
        raise M8C4ExperimentError("M8C.4 bootstrap contract mismatch")
    ir = config["integrity_requirements"]
    for flag in (
        "do_not_access_confirmation_outcomes_or_hidden_test_data", "preserve_existing_m1_m8c3_evidence",
        "preserve_existing_m5_feature_factory_semantics_and_k03_artifacts", "no_kaggle_notebook_generation",
        "no_gpu_execution_authorized", "no_submission", "no_m9_advancement",
    ):
        if ir.get(flag) is not True:
            raise M8C4ExperimentError(f"M8C.4 integrity flag missing/false: {flag}")
    return config, hashlib.sha256(raw).hexdigest(), specs


def _m8c4_preprocessing_config(config: Mapping[str, Any]) -> M5PreprocessingConfig:
    prep = config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=str(prep["policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep["version"]),
    )


def _prepare_m8c4_context(*, data_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    frozen = config["frozen_m3"]
    config_path = _resolve_repo_path(frozen["config_path"])
    manifest_path = _resolve_repo_path(frozen["fold_manifest_path"])
    if _sha256_file(config_path) != str(frozen["config_sha256"]):
        raise M8C4ExperimentError("M3 validation config SHA-256 mismatch")
    if _sha256_file(manifest_path) != str(frozen["fold_manifest_sha256"]):
        raise M8C4ExperimentError("M3 fold manifest SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["robustness_protocol_path"])) != str(frozen["robustness_protocol_sha256"]):
        raise M8C4ExperimentError("M3 robustness protocol SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["m5_manifest_path"])) != str(frozen["m5_manifest_sha256"]):
        raise M8C4ExperimentError("M5 manifest SHA-256 mismatch")
    m7_ref = config["m7_reference"]
    if _sha256_file(_resolve_repo_path(m7_ref["config_path"])) != str(m7_ref["config_sha256"]):
        raise M8C4ExperimentError("M7 reference config SHA-256 mismatch")
    m8c_ref = config["m8c_clinical_pseudo_domain_reference"]
    m8c_path = _resolve_repo_path(m8c_ref["config_path"])
    if _sha256_file(m8c_path) != str(m8c_ref["config_sha256"]):
        raise M8C4ExperimentError("M8C reference config SHA-256 mismatch")
    m8c_config = json.loads(m8c_path.read_text(encoding="utf-8"))
    if m8c_ref["section"] != "clinical_pseudo_domains" or "clinical_pseudo_domains" not in m8c_config:
        raise M8C4ExperimentError("M8C pseudo-domain section missing")
    contract, bundle = verify_frozen_m3_framework(data_root, config_path, manifest_path)
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M8C4ExperimentError("Frozen development/confirmation partition mismatch")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M8C4ExperimentError("Development feature source alignment mismatch")
    if set(confirm_ids) & set(str(v) for v in dev_sources.alignment.patient_ids):
        raise M8C4ExperimentError("Confirmation patient entered development sources")
    protocol = json.loads(_resolve_repo_path(config["robustness"]["protocol_reference"]).read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M8C4ExperimentError("Unexpected M3 robustness protocol status")
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(config["robustness"]["scenarios_evaluated"]) != set(scenario_specs):
        raise M8C4ExperimentError("M8C.4 robustness scenario set mismatch")
    zero_support = load_zero_support_columns(_resolve_repo_path(frozen["m2_feature_audit_path"]))
    if len(zero_support) != 60:
        raise M8C4ExperimentError("Expected 60 zero-support M2 columns")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    fold_training_id_sets: list[list[str]] = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": contract.expected_folds[key],
            }
            fold_training_id_sets.append(sorted(str(v) for v in fold.training_ids))
    return {
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirmation_ids": confirm_ids,
        "dev_sources": dev_sources,
        "protocol": protocol,
        "scenario_specs": scenario_specs,
        "zero_support_columns": zero_support,
        "dev_target_lookup": {
            pid: (int(ev), float(tm))
            for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
        },
        "fold_index": fold_index,
        "fold_training_id_sets": fold_training_id_sets,
        "m8c_config": m8c_config,
    }


def _library_versions_m8c4() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "lifelines"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m8c4_runner_version"] = M8C4_RUNNER_VERSION
    versions["m8c4_temporal_version"] = M8C4_TEMPORAL_VERSION
    versions["m8c4_schedule_version"] = M8C4_SCHEDULE_VERSION
    return versions


def _build_representation_cache(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
) -> dict[str, FeatureDataset]:
    cache: dict[str, FeatureDataset] = {}
    for rid, rcfg in config["representations"].items():
        rep_cfg = {
            **dict(rcfg),
            "representation_id": str(rid),
            "weight_minimum_separation_days": float(config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"]),
        }
        ds = build_m8c4_representation_dataset(context["dev_sources"], rep_cfg)
        expected = int(rcfg["expected_raw_feature_count"])
        if ds.X.shape[1] != expected:
            raise M8C4ExperimentError(
                f"Representation {rid} raw feature count {ds.X.shape[1]} != expected {expected}"
            )
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(context["dev_ids"]):
            raise M8C4ExperimentError(f"Representation {rid} alignment mismatch")
        cache[str(rid)] = ds
    return cache


def verify_protected_artifacts() -> dict[str, Any]:
    results = {}
    for relpath, expected in PROTECTED_ARTIFACT_HASHES.items():
        path = _resolve_repo_path(relpath)
        actual = _sha256_file(path) if path.is_file() else None
        results[relpath] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "unchanged": bool(actual == expected),
        }
        if actual != expected:
            raise M8C4ExperimentError(f"Protected artifact altered: {relpath}")
    return results


# ---------------------------------------------------------------------------
# Outcome-independent coverage audit and feature manifest
# ---------------------------------------------------------------------------


def _day_summary(days: np.ndarray) -> dict[str, Any]:
    if len(days) == 0:
        return {"count": 0, "min": None, "p05": None, "median": None, "p95": None, "max": None}
    arr = np.asarray(days, dtype=float)
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def _window_point_present(points: Sequence[tuple[float, float]], window: str) -> bool:
    if window == "baseline":
        return any(float(d) <= 0.0 for d, _v in points)
    if window == "recent_baseline":
        return any(-28.0 <= float(d) <= 0.0 for d, _v in points)
    meta = WINDOW_DEFINITIONS[window]
    lo, hi = float(meta["lower"]), float(meta["upper"])
    return any(lo <= float(d) <= hi for d, _v in points)


def build_temporal_coverage_audit(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset] | None = None,
) -> dict[str, Any]:
    """Audit ECOG/VS/QS availability on the frozen development partition only.

    Never accesses survival targets; uses raw predictor sources and outer-fold IDs.
    """

    dev_ids = list(context["dev_ids"])
    dev_set = set(dev_ids)
    sources = context["dev_sources"]
    measurements: dict[str, Any] = {}
    raw_duplicate_summary: dict[str, Any] = {}
    # Prepare per-table/per-measurement windows once.
    parsed: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = {}
    fold_indices = [
        np.asarray([i for i, pid in enumerate(dev_ids) if pid in set(train_ids)], dtype=int)
        for train_ids in context["fold_training_id_sets"]
    ]
    for appearance in APPEARANCE_SPECS:
        table = str(appearance["table"])
        day_col = str(appearance["day_col"])
        table_df = sources.supplementary_sources[table]
        sub = table_df.loc[table_df["USUBJID"].astype(str).isin(dev_set)].copy(deep=True)
        raw_duplicate_summary[table] = {
            "raw_rows": int(len(sub)),
            "raw_patients": int(sub["USUBJID"].astype(str).nunique()) if len(sub) else 0,
            "multi_row_patient_day_groups": 0,
            "same_day_conflicting_value_groups": 0,
            "measurements": {},
        }
        for meas_col, agg_kind, allowed, label in appearance["measurements"]:
            pts_map = _parse_finite_points(
                table_df,
                day_col=day_col,
                measurement_col=meas_col,
                aggregation_kind=agg_kind,
                allowed_values=allowed,
            )
            parsed[(table, meas_col)] = pts_map
            # raw duplicate / conflict counts for this measurement.
            if len(sub):
                sub_days = pd.to_numeric(sub[day_col].astype(str).str.strip(), errors="coerce")
                if agg_kind == "ordinal_conflict":
                    raw_vals = sub[meas_col].astype(str).str.strip().replace("", np.nan)
                else:
                    raw_vals = pd.to_numeric(sub[meas_col].astype(str).str.strip(), errors="coerce")
                work = pd.DataFrame({"pid": sub["USUBJID"].astype(str), "day": sub_days, "val": raw_vals}).dropna(subset=["val"])
                group_sizes = work.groupby(["pid", "day"], sort=False)["val"].size()
                conflict_groups = int((work.groupby(["pid", "day"], sort=False)["val"].nunique() > 1).sum())
                multi_row = int((group_sizes > 1).sum())
            else:
                multi_row = 0
                conflict_groups = 0
            raw_duplicate_summary[table]["measurements"][meas_col] = {
                "multi_row_patient_day_groups": multi_row,
                "same_day_conflicting_value_groups": conflict_groups,
                "duplicate_policy": "continuous same-day median; conflicting ordinal ECOG -> ambiguous/missing",
            }
            raw_duplicate_summary[table]["multi_row_patient_day_groups"] += multi_row
            raw_duplicate_summary[table]["same_day_conflicting_value_groups"] += conflict_groups

            win_patient_masks: dict[str, np.ndarray] = {}
            win_detail: dict[str, Any] = {}
            all_days: list[float] = [d for pid in dev_ids for d, _v in pts_map.get(pid, [])]
            for win in ("baseline", "recent_baseline", "W28", "W56", "W84"):
                mask = np.asarray([_window_point_present(pts_map.get(pid, []), win) for pid in dev_ids], dtype=bool)
                win_patient_masks[win] = mask
                window_days: list[float] = []
                obs_count = 0
                for pid in dev_ids:
                    pts = pts_map.get(pid, [])
                    if win == "baseline":
                        sel = [d for d, _v in pts if d <= 0.0]
                    elif win == "recent_baseline":
                        sel = [d for d, _v in pts if -28.0 <= d <= 0.0]
                    else:
                        meta = WINDOW_DEFINITIONS[win]
                        sel = [d for d, _v in pts if float(meta["lower"]) <= d <= float(meta["upper"])]
                    window_days.extend(sel)
                    obs_count += len(sel)
                fold_counts = [int(np.sum(mask[idx])) for idx in fold_indices]
                win_detail[win] = {
                    "valid_patient_count": int(np.sum(mask)),
                    "valid_patient_fraction": float(np.mean(mask)) if len(mask) else 0.0,
                    "patient_day_observation_count": int(obs_count),
                    "measurement_day_summary": _day_summary(np.asarray(window_days, dtype=float)),
                    "outer_training_partition_patient_support": {
                        "min": int(min(fold_counts)),
                        "median": float(np.median(fold_counts)),
                        "max": int(max(fold_counts)),
                        "fold_count": len(fold_counts),
                    },
                }
            # Paired baseline-to-window and consecutive coverage.
            base_mask = win_patient_masks["baseline"]
            paired = {
                f"baseline_and_{w}": int(np.sum(base_mask & win_patient_masks[w]))
                for w in ("W28", "W56", "W84")
            }
            paired["recent_baseline_and_W84"] = int(
                np.sum(win_patient_masks["recent_baseline"] & win_patient_masks["W84"])
            )
            consecutive = {
                "W28_and_W56": int(np.sum(win_patient_masks["W28"] & win_patient_masks["W56"])),
                "W56_and_W84": int(np.sum(win_patient_masks["W56"] & win_patient_masks["W84"])),
                "W28_W56_W84": int(np.sum(win_patient_masks["W28"] & win_patient_masks["W56"] & win_patient_masks["W84"])),
                "baseline_W28_W56_W84": int(
                    np.sum(
                        base_mask
                        & win_patient_masks["W28"]
                        & win_patient_masks["W56"]
                        & win_patient_masks["W84"]
                    )
                ),
            }
            all_days_arr = np.asarray(all_days, dtype=float)
            measurements[f"{table}.{meas_col}"] = {
                "measurement": meas_col,
                "table": table,
                "semantics": label,
                "valid_patient_count_any_day_le_99": int(sum(1 for pid in dev_ids if pts_map.get(pid))),
                "valid_patient_day_observation_count": int(len(all_days_arr)),
                "measurement_day_distribution": _day_summary(all_days_arr),
                "windows": win_detail,
                "paired_baseline_to_window_patient_counts": paired,
                "consecutive_windows_patient_counts": consecutive,
                "windows_defined": {
                    k: {"lower": v["lower"], "upper": v["upper"], "anchor": v["anchor"], "rule": v["rule"]}
                    for k, v in WINDOW_DEFINITIONS.items()
                },
            }
    # Planned harmonized feature support across outer training partitions.
    harm = build_harmonized_temporal_features(
        sources,
        dev_ids,
        minimum_separation_days=float(config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"]),
    )
    min_support = int(config["temporal_harmonization"]["support_rule"]["min_fold_training_nonmissing"])
    min_unique = int(config["temporal_harmonization"]["support_rule"]["min_unique_values"])
    feature_support: dict[str, Any] = {}
    for col in harm.columns:
        arr = harm[col].to_numpy(dtype=float)
        full_nonmissing = int(np.sum(np.isfinite(arr)))
        counts = [int(np.sum(np.isfinite(arr[idx]))) for idx in fold_indices]
        uniques = [
            int(np.unique(arr[idx][np.isfinite(arr[idx])]).size) for idx in fold_indices
        ]
        feature_support[col] = {
            "full_development_nonmissing_count": full_nonmissing,
            "full_development_nonmissing_fraction": float(full_nonmissing / len(dev_ids)),
            "outer_training_nonmissing_min": int(min(counts)),
            "outer_training_nonmissing_median": float(np.median(counts)),
            "outer_training_nonmissing_max": int(max(counts)),
            "outer_training_unique_min": int(min(uniques)),
            "passes_support_rule_all_folds": bool(
                min(counts) >= min_support and min(uniques) >= min_unique
            ),
        }
    dims = {
        rid: {
            "expected_raw_feature_count": int(rcfg["expected_raw_feature_count"]),
            "actual_raw_feature_count": int(representation_cache[rid].X.shape[1]) if representation_cache and rid in representation_cache else None,
            "kind": str(rcfg["kind"]),
        }
        for rid, rcfg in config["representations"].items()
    }
    return {
        "schema_version": "m8c4-temporal-coverage-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.4",
        "scope": {
            "development_partition_patients": len(dev_ids),
            "development_partition_only": True,
            "confirmation_partition_excluded": True,
            "synthetic_test_placeholders_excluded": True,
            "outcome_independent": True,
            "survival_outcomes_not_used_for_coverage_or_support": True,
            "source": "raw predictor supplementary tables for 974 frozen development patients only",
        },
        "window_definitions": WINDOW_DEFINITIONS,
        "measurements": measurements,
        "duplicate_conflict_summary": raw_duplicate_summary,
        "planned_harmonized_feature_support_across_outer_training_partitions": feature_support,
        "support_rule": dict(config["temporal_harmonization"]["support_rule"]),
        "expected_feature_dimensionality": dims,
        "notes": [
            "Valid patient coverage counts patients with at least one valid patient-day observation in each predeclared window; patient-day aggregation reuses accepted M5 rules.",
            "Fold support counts use the 15 frozen outer-training partitions of the 974-patient development partition only; outcomes are not used.",
            "QoL W28/W56 paired baseline coverage is too sparse for early-window change features; late W84 baseline levels/changes are supported.",
            "ECOG/weight trajectories have substantial three-window support; persistent/recovery indicators require actual observed endpoints with no fill.",
        ],
    }


def build_m8c4_feature_manifest(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset],
) -> dict[str, Any]:
    harm_specs = temporal_feature_specs()
    representations: dict[str, Any] = {}
    for rid, rcfg in config["representations"].items():
        ds = representation_cache[rid]
        representations[rid] = {
            "representation_id": rid,
            "kind": str(rcfg["kind"]),
            "description": str(rcfg.get("description", "")),
            "expected_raw_feature_count": int(rcfg["expected_raw_feature_count"]),
            "actual_raw_feature_count": int(ds.X.shape[1]),
            "raw_feature_columns": list(ds.X.columns),
            "raw_feature_column_count": int(ds.X.shape[1]),
            "m5_blocks": list(rcfg.get("m5_blocks", [])) if rcfg["kind"] == "m5_legacy" else [],
            "harmonized_groups": list(rcfg.get("harmonized_groups", [])) if rcfg["kind"] == "harmonized" else [],
            "feature_blocks": dict(ds.manifest["feature_blocks"]),
            "acquisition_restricted": bool(ds.manifest["acquisition_restricted"]),
            "acquisition_sensitive_features": list(ds.manifest.get("acquisition_sensitive_features", [])),
            "feature_specs": {str(k): dict(v) for k, v in ds.manifest["feature_specs"].items()},
        }
    return {
        "schema_version": "m8c4-feature-manifest-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.4",
        "temporal_module_version": M8C4_TEMPORAL_VERSION,
        "preprocessing_contract": dict(config["preprocessing"]),
        "temporal_harmonization_contract": dict(config["temporal_harmonization"]),
        "harmonized_feature_specs": harm_specs,
        "harmonized_feature_count": len(harm_specs),
        "representations": representations,
        "acquisition_proxy_restrictions": list(config["temporal_harmonization"]["acquisition_proxy_restrictions"]),
        "residual_acquisition_dependence_notes": list(config["temporal_harmonization"]["residual_acquisition_dependence_notes"]),
        "support_rule": dict(config["temporal_harmonization"]["support_rule"]),
        "notes": [
            "All harmonized features are fold-locally support-filtered on outer training only (nonmissing>=100, unique>=2); unsupported columns are dropped deterministically and logged in fold results.",
            "No raw visit count, visit day, window-availability indicator, recording-frequency feature or non-baseline missingness indicator is exposed in harmonized representations.",
            "Raw selected measurement days are used only internally to compute observed time-normalized weight change rates requiring actual separation >=14 days; rates are never extrapolated measurements.",
            "Accepted M5 feature semantics and K01-K03 pipelines were not modified; legacy comparators reuse existing M5 feature builders and preprocessing rules.",
        ],
    }


# ---------------------------------------------------------------------------
# Fold-local representation spaces, stress frames and model fitting
# ---------------------------------------------------------------------------


@dataclass
class M8C4FoldSpace:
    representation_id: str
    repeat_index: int
    repeat_seed: int
    outer_fold: int
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    outer_train: FoldPartition
    outer_val: FoldPartition
    guarded: GuardedM5Preprocessor
    preprocessing_manifest: dict[str, Any]
    selected_raw_columns: tuple[str, ...]
    dropped_raw_columns: dict[str, str]
    support_filter: dict[str, Any]
    X_train_encoded: pd.DataFrame
    X_val_encoded: pd.DataFrame
    manifest: dict[str, Any]


def _make_fold_space(
    *,
    rep_id: str,
    rep_cfg: Mapping[str, Any],
    clean_dataset: FeatureDataset,
    context: Mapping[str, Any],
    config: Mapping[str, Any],
    fold_info: Mapping[str, Any],
) -> M8C4FoldSpace:
    train_ids = tuple(str(v) for v in fold_info["train_ids"])
    val_ids = tuple(str(v) for v in fold_info["val_ids"])
    outer_train, outer_val = split_feature_dataset(clean_dataset, list(train_ids), list(val_ids))
    if tuple(str(v) for v in outer_train.alignment.patient_ids) != train_ids:
        raise M8C4ExperimentError(f"Representation {rep_id}: training alignment order mismatch")
    if tuple(str(v) for v in outer_val.alignment.patient_ids) != val_ids:
        raise M8C4ExperimentError(f"Representation {rep_id}: validation alignment order mismatch")
    rep_kind = str(rep_cfg["kind"])
    support_cfg = config["temporal_harmonization"]["support_rule"]
    support = apply_fold_support_filter(
        outer_train.X,
        {str(c): str(clean_dataset.manifest["feature_specs"][c]["raw_kind"]) for c in clean_dataset.X.columns},
        minimum_nonmissing=int(support_cfg["min_fold_training_nonmissing"]),
        minimum_unique_values=int(support_cfg["min_unique_values"]),
        apply_filter=bool(rep_kind == "harmonized"),
    )
    selected = tuple(str(c) for c in support["selected_columns"])
    if not selected:
        raise M8C4ExperimentError(f"Representation {rep_id}: support filter left no features")
    feature_kinds = {
        c: str(clean_dataset.manifest["feature_specs"][c]["raw_kind"]) for c in selected
    }
    feature_blocks = {
        c: str(clean_dataset.manifest["feature_blocks"][c]) for c in selected
    }
    acq_sensitive = [
        str(c) for c in clean_dataset.manifest.get("acquisition_sensitive_features", []) if str(c) in selected
    ]
    pre = M5ClinicalPreprocessor(
        feature_kinds,
        list(selected),
        config=_m8c4_preprocessing_config(config),
        feature_blocks=feature_blocks,
        acquisition_sensitive_raw_features=acq_sensitive,
        acquisition_restricted=bool(clean_dataset.manifest.get("acquisition_restricted", True)),
        baseline_blocks=("clinical_baseline", "clinical_enhancements"),
    )
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(val_ids) | set(context["confirmation_ids"])),
        stage=f"m8c4:{rep_id}:{fold_info['repeat_seed']}:{fold_info['outer_fold']}",
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    train_X_selected = outer_train.X.loc[:, list(selected)].reset_index(drop=True)
    val_X_selected = outer_val.X.loc[:, list(selected)].reset_index(drop=True)
    train_partition_selected = FoldPartition(
        X=train_X_selected,
        targets=outer_train.targets,
        alignment=outer_train.alignment,
        metadata=outer_train.metadata,
        role="train",
    )
    guarded.fit(train_partition_selected)
    X_train_encoded = guarded.transform(train_X_selected)
    X_val_encoded = guarded.transform(val_X_selected)
    return M8C4FoldSpace(
        representation_id=rep_id,
        repeat_index=int(fold_info["repeat_index"]),
        repeat_seed=int(fold_info["repeat_seed"]),
        outer_fold=int(fold_info["outer_fold"]),
        train_ids=train_ids,
        val_ids=val_ids,
        outer_train=outer_train,
        outer_val=outer_val,
        guarded=guarded,
        preprocessing_manifest=_compact_preprocessing_for_cv(guarded.describe()),
        selected_raw_columns=selected,
        dropped_raw_columns=dict(support["dropped_columns"]),
        support_filter={
            "selected_columns": selected,
            "dropped_columns": dict(support["dropped_columns"]),
            "minimum_nonmissing": int(support["minimum_nonmissing"]),
            "minimum_unique_values": int(support["minimum_unique_values"]),
            "filter_applied": bool(support["filter_applied"]),
        },
        X_train_encoded=X_train_encoded,
        X_val_encoded=X_val_encoded,
        manifest=dict(clean_dataset.manifest),
    )


def _representation_used_tables(rep_cfg: Mapping[str, Any]) -> set[str]:
    if str(rep_cfg["kind"]) == "harmonized":
        groups = {str(g) for g in rep_cfg.get("harmonized_groups", [])}
        used: set[str] = set()
        if "ecog" in groups:
            used.add("ECOG")
        if "weight" in groups or "secondary_vitals" in groups:
            used.add("VS")
        if "qol" in groups:
            used.update({"QS1", "QS2"})
        return used
    block_map = {
        "clinical_baseline": set(),
        "ecog": {"ECOG"},
        "vitals": {"VS"},
        "qs1": {"QS1"},
        "qs2": {"QS2"},
    }
    used = set()
    for block in rep_cfg.get("m5_blocks", []):
        used.update(block_map.get(str(block), set()))
    return used


def _scenario_affected_tables(
    scenario_id: str,
    *,
    scenario_spec: Mapping[str, Any] | None,
    schedule_defs: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    if scenario_id in schedule_defs:
        return {str(t) for t in schedule_defs[scenario_id].get("tables", [])}
    spec = dict(scenario_spec or {})
    kind = str(spec.get("kind", ""))
    if kind == "s01_mask":
        return {"ECG"}
    if kind in {"s04_unsupported", "s03_input_ablation"}:
        return set()
    if kind == "s02_thin":
        return set(LONGITUDINAL_COLUMNS.keys())
    if kind == "s05_drop":
        return {str(t) for t in spec.get("dropped_tables", [])}
    if kind == "ecog":
        return {"ECOG"}
    raise M8C4ExperimentError(f"Unsupported robustness scenario kind: {kind} ({scenario_id})")


def _build_stressed_dev_sources(
    scenario_id: str,
    *,
    scenario_spec: Mapping[str, Any] | None,
    schedule_defs: Mapping[str, Mapping[str, Any]],
    dev_sources: M5FeatureSources,
) -> tuple[M5FeatureSources, dict[str, Any]]:
    if scenario_id in schedule_defs:
        return apply_schedule_stress(
            dev_sources, schedule_defs[scenario_id], context=f"m8c4_validation:{scenario_id}"
        )
    spec = dict(scenario_spec or {})
    kind = str(spec.get("kind", ""))
    if kind == "s02_thin":
        sources = thin_m5_sources(
            dev_sources,
            retention_percent=int(spec["retention_percent"]),
            seed=int(spec["seed"]),
            context=f"m8c4_validation:{scenario_id}",
        )
        return sources, {"scenario_id": scenario_id, "kind": kind, "retention_percent": int(spec["retention_percent"]), "thin_seed": int(spec["seed"])}
    if kind == "s05_drop":
        dropped = [str(t) for t in spec.get("dropped_tables", [])]
        return empty_supplementary_tables(
            dev_sources, dropped, context=f"m8c4_validation:{scenario_id}"
        ), {"scenario_id": scenario_id, "kind": kind, "dropped_tables": dropped}
    if kind == "ecog":
        mode = str(spec["mode"])
        return apply_ecog_policy(
            dev_sources, mode=mode, context=f"m8c4_validation:{scenario_id}"
        ), {"scenario_id": scenario_id, "kind": kind, "mode": mode}
    return dev_sources, {"scenario_id": scenario_id, "kind": kind}


def build_stress_raw_cache(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset],
) -> tuple[dict[tuple[str, str], pd.DataFrame | None], dict[str, Any]]:
    """Precompute deterministic stressed raw representation frames on development rows only.

    Selection/removal operates per patient independently, so global full-dev stress
    frames restricted to each validation fold are identical to validation-only stresses.
    """

    schedule_defs = {str(s["scenario_id"]): dict(s) for s in config["schedule_stress"]["scenarios"]}
    existing_sids = list(config["robustness"]["scenarios_evaluated"])
    all_sids = existing_sids + list(EXPECTED_SCHEDULE_IDS)
    used_tables_by_rep = {
        str(rid): _representation_used_tables(rcfg) for rid, rcfg in config["representations"].items()
    }
    # Determine scenarios requiring stressed sources at all.
    affected_by_scenario: dict[str, set[str]] = {
        sid: _scenario_affected_tables(
            sid,
            scenario_spec=context["scenario_specs"].get(sid),
            schedule_defs=schedule_defs,
        )
        for sid in all_sids
    }
    needs_source: dict[str, bool] = {
        sid: any(bool(affected_by_scenario[sid] & used) for used in used_tables_by_rep.values())
        for sid in all_sids
    }
    stressed_sources: dict[str, M5FeatureSources] = {}
    stress_meta: dict[str, Any] = {}
    for sid in all_sids:
        if not needs_source[sid]:
            continue
        src, meta = _build_stressed_dev_sources(
            sid,
            scenario_spec=context["scenario_specs"].get(sid),
            schedule_defs=schedule_defs,
            dev_sources=context["dev_sources"],
        )
        stressed_sources[sid] = src
        stress_meta[sid] = meta
    stress_frames: dict[tuple[str, str], pd.DataFrame | None] = {}
    for rid, rcfg in config["representations"].items():
        rep_cfg = {
            **dict(rcfg),
            "representation_id": str(rid),
            "weight_minimum_separation_days": float(
                config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"]
            ),
        }
        clean_cols = list(representation_cache[rid].X.columns)
        used = used_tables_by_rep[str(rid)]
        for sid in all_sids:
            affected = affected_by_scenario[sid] & used
            if not affected:
                stress_frames[(str(rid), sid)] = None
                continue
            stressed_ds = build_m8c4_representation_dataset(stressed_sources[sid], rep_cfg)
            if list(stressed_ds.X.columns) != clean_cols:
                raise M8C4ExperimentError(
                    f"Stressed representation columns differ from clean for {rid}/{sid}"
                )
            if tuple(str(v) for v in stressed_ds.alignment.patient_ids) != tuple(context["dev_ids"]):
                raise M8C4ExperimentError(f"Stressed alignment mismatch for {rid}/{sid}")
            stress_frames[(str(rid), sid)] = stressed_ds.X.reset_index(drop=True)
    return stress_frames, stress_meta


def _fitted_diagnostics_compact(diag: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: diag.get(k)
        for k in (
            "library", "library_version", "objective", "convergence_status",
            "num_boost_round", "n_features", "n_rows", "n_events", "n_censored",
            "fixed_train_budget_no_early_stopping", "early_stopping_used",
            "label_bound_convention", "label_convention", "model_params",
            "time_transform", "predictions_semantics",
        )
        if k in diag
    } | {"warnings_count": len(diag.get("warnings", []))}


def _fit_m8c4_model(
    *,
    spec: M8C4CandidateSpec,
    model_cfg: Mapping[str, Any],
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
) -> tuple[Any, dict[str, Any]]:
    model_kind = str(model_cfg["model_kind"])
    if spec.model_kind != model_kind:
        raise M8C4ExperimentError(f"{spec.candidate_id}: model kind mismatch")
    params = dict(model_cfg["params"])
    if model_kind == "xgboost_aft":
        fitted = fit_xgboost_aft_model(
            X_train,
            targets,
            model_id=spec.candidate_id,
            config_id=str(spec.model_config_id),
            params=params,
            offset_days=float(model_cfg.get("offset_days", 99.0)),
        )
        expected_obj = "survival:aft"
        expected_status = "completed_fixed_rounds"
    elif model_kind == "xgboost_cox":
        fitted = fit_xgboost_cox_model(
            X_train,
            targets,
            model_id=spec.candidate_id,
            config_id=str(spec.model_config_id),
            params=params,
        )
        expected_obj = "survival:cox"
        expected_status = "completed_fixed_rounds"
    else:
        raise M8C4ExperimentError(f"Unsupported M8C.4 model kind: {model_kind}")
    diag = dict(getattr(fitted, "diagnostics", {}) or {})
    if diag.get("convergence_status") != expected_status:
        raise M8C4ExperimentError(f"{spec.candidate_id}: invalid fit status {diag.get('convergence_status')}")
    if diag.get("objective") != expected_obj:
        raise M8C4ExperimentError(f"{spec.candidate_id}: unexpected objective {diag.get('objective')}")
    if diag.get("early_stopping_used") is not False:
        raise M8C4ExperimentError(f"{spec.candidate_id}: early stopping must be disabled")
    if int(diag.get("num_boost_round", -1)) != int(params["num_boost_round"]):
        raise M8C4ExperimentError(f"{spec.candidate_id}: boosting round budget mismatch")
    return fitted, diag


class M8C4ExperimentStore:
    def __init__(self, root: str | Path, fingerprint: str, metadata: Mapping[str, Any]) -> None:
        self.fingerprint = fingerprint
        self.root = Path(root) / f"m8c4-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m8c4-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            if json.loads(self.manifest_path.read_text(encoding="utf-8")) != expected:
                raise M8C4CheckpointError("Existing M8C.4 manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def path(self, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{candidate_id}_{int(repeat_seed)}_{int(outer_fold)}.json"

    def save_fold(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": M8C4_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha256_text(_canonical_json(_json_safe(base)))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.path(candidate_id, repeat_seed, outer_fold), full)
        return full

    def load_fold(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise M8C4CheckpointError(f"Corrupt M8C.4 checkpoint: {path.name}") from exc
        if not isinstance(data, dict) or "checkpoint_sha256" not in data:
            raise M8C4CheckpointError(f"Missing M8C.4 checkpoint checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(_json_safe(base))) != data["checkpoint_sha256"]:
            raise M8C4CheckpointError(f"M8C.4 checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M8C4_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M8C4CheckpointError(f"M8C.4 checkpoint identity mismatch {k}: {path.name}")
        if data.get("split_fingerprint") != split_fingerprint:
            raise M8C4CheckpointError(f"M8C.4 checkpoint split fingerprint mismatch: {path.name}")
        return data


def _select_validation_raw(
    stress_frame: pd.DataFrame,
    *,
    dev_ids: Sequence[str],
    val_ids: Sequence[str],
    selected_columns: Sequence[str],
) -> pd.DataFrame:
    index_by_id = {str(pid): i for i, pid in enumerate(dev_ids)}
    idx = np.asarray([index_by_id[str(pid)] for pid in val_ids], dtype=int)
    return stress_frame.iloc[idx].reset_index(drop=True).loc[:, list(selected_columns)]


def _build_fold_stress_encoded(
    *,
    fold_space: M8C4FoldSpace,
    rep_id: str,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    stress_frames: Mapping[tuple[str, str], pd.DataFrame | None],
    stress_meta: Mapping[str, Any],
    schedule_defs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    dev_ids = list(context["dev_ids"])
    val_ids = list(fold_space.val_ids)
    clean_val_raw = fold_space.outer_val.X.loc[:, list(fold_space.selected_raw_columns)].reset_index(drop=True)
    clean_val_encoded = fold_space.X_val_encoded.reset_index(drop=True)
    out: dict[str, dict[str, Any]] = {}
    all_sids = list(config["robustness"]["scenarios_evaluated"]) + list(EXPECTED_SCHEDULE_IDS)
    used_tables = _representation_used_tables(config["representations"][rep_id])
    for sid in all_sids:
        scenario_spec = context["scenario_specs"].get(sid)
        is_schedule = sid in schedule_defs
        affected_tables = _scenario_affected_tables(
            sid, scenario_spec=scenario_spec, schedule_defs=schedule_defs
        ) & used_tables
        raw_stress_frame = stress_frames.get((rep_id, sid))
        if raw_stress_frame is None:
            raw_identical = True
            encoded = None
            prediction_identical = True
            nonmissing_fraction_mean = float(np.mean(np.isfinite(clean_val_raw.to_numpy(dtype=float))))
            nonmissing_fraction_min = float(
                np.min(np.mean(np.isfinite(clean_val_raw.to_numpy(dtype=float)), axis=0))
            )
        else:
            stress_val_raw = _select_validation_raw(
                raw_stress_frame,
                dev_ids=dev_ids,
                val_ids=val_ids,
                selected_columns=fold_space.selected_raw_columns,
            )
            raw_identical = bool(stress_val_raw.equals(clean_val_raw))
            if raw_identical:
                encoded = None
                prediction_identical = True
            else:
                encoded = fold_space.guarded.transform(stress_val_raw)
                prediction_identical = False
            arr = stress_val_raw.to_numpy(dtype=float)
            nonmissing_fraction_mean = float(np.mean(np.isfinite(arr)))
            nonmissing_fraction_min = float(np.min(np.mean(np.isfinite(arr), axis=0)))
        if all_sids.index(sid) < len(config["robustness"]["scenarios_evaluated"]):
            spec = dict(scenario_spec or {})
            kind = str(spec.get("kind", ""))
            invariant_required = bool(not affected_tables)
            extra: dict[str, Any] = {}
            for k in ("retention_percent", "thin_seed", "dropped_tables", "mode"):
                if k in spec:
                    extra[k] = spec[k]
            if kind == "s03_input_ablation":
                extra["input_ablation_target_column_count"] = 0
                extra["input_ablation_target_columns"] = []
                extra["encoded_matrix_identical_to_clean"] = True
                extra["acquisition_sensitive_encoded_columns"] = []
                extra["categorical_missing_unseen_level_columns"] = []
            out[sid] = {
                "encoded": encoded,
                "raw_identical_to_clean": raw_identical,
                "affected_source_tables_used_by_features": sorted(affected_tables),
                "invariant_required": invariant_required,
                "extra": extra,
                "is_schedule": False,
                "nonmissing_fraction_mean_selected_raw": nonmissing_fraction_mean,
                "nonmissing_fraction_min_selected_raw": nonmissing_fraction_min,
            }
        else:
            meta = dict(stress_meta.get(sid, {}))
            out[sid] = {
                "encoded": encoded,
                "raw_identical_to_clean": raw_identical,
                "affected_source_tables_used_by_features": sorted(affected_tables),
                "is_schedule": True,
                "schedule_meta": {
                    "scenario_id": sid,
                    "kind": str(meta.get("kind", schedule_defs[sid]["kind"])),
                    "total_rows_before": meta.get("total_rows_before"),
                    "total_rows_after": meta.get("total_rows_after"),
                    "tables": meta.get("tables", {}),
                    "selection_or_removal_of_existing_observations_only": True,
                    "no_observation_time_shifted": True,
                    "no_measurement_invented": True,
                    "outcomes_unchanged": True,
                },
                "invariant_required": False,
                "nonmissing_fraction_mean_selected_raw": nonmissing_fraction_mean,
                "nonmissing_fraction_min_selected_raw": nonmissing_fraction_min,
            }
    return out


def _fit_candidate_fold_m8c4(
    *,
    spec: M8C4CandidateSpec,
    config: Mapping[str, Any],
    fold_info: Mapping[str, Any],
    fold_space: M8C4FoldSpace,
    rep_cfg: Mapping[str, Any],
    stress_encoded: Mapping[str, Mapping[str, Any]],
    expected_fold: Mapping[str, Any],
) -> dict[str, Any]:
    model_cfg = config["models"][str(spec.model_config_id)]
    fit_start = time.perf_counter()
    fitted, diag = _fit_m8c4_model(
        spec=spec,
        model_cfg=model_cfg,
        X_train=fold_space.X_train_encoded,
        targets=fold_space.outer_train.targets,
    )
    fit_runtime = time.perf_counter() - fit_start
    clean_pred_raw = np.asarray(fitted.predict(fold_space.X_val_encoded), dtype=float).reshape(-1)
    clean_score, clean_pred = _score_partition(fold_space.outer_val, fold_space.val_ids, clean_pred_raw)
    _assert_fold_counts(clean_score, expected_fold, f"{spec.candidate_id}:clean")
    if not bool(np.isfinite(clean_pred).all()):
        raise M8C4ExperimentError(f"{spec.candidate_id}: non-finite clean predictions")
    train_ref_scores = np.asarray(fitted.predict(fold_space.X_train_encoded), dtype=float).reshape(-1)
    if not bool(np.isfinite(train_ref_scores).all()):
        raise M8C4ExperimentError(f"{spec.candidate_id}: non-finite training reference scores")
    diagnostics = dict(diag)
    preprocessing_manifest = dict(fold_space.preprocessing_manifest)
    clean_result = {
        "model_id": spec.candidate_id,
        "config_id": str(spec.model_config_id),
        "family": spec.family,
        "model_kind": spec.model_kind,
        "stage": spec.stage,
        "role": spec.role,
        "representation_id": str(spec.representation_id),
        "representation_kind": str(rep_cfg["kind"]),
        "policy": str(config["preprocessing"]["policy"]),
        "repeat_index": int(fold_space.repeat_index),
        "repeat_seed": int(fold_space.repeat_seed),
        "outer_fold": int(fold_space.outer_fold),
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "c_index": float(clean_score.c_index),
        "concordant_pairs": int(clean_score.concordant_pairs),
        "tied_pairs": int(clean_score.tied_pairs),
        "discordant_pairs": int(clean_score.discordant_pairs),
        "raw_feature_count": int(len(rep_cfg.get("raw_feature_columns", [])) or fold_space.outer_train.X.shape[1]),
        "support_filtered_raw_feature_count": int(len(fold_space.selected_raw_columns)),
        "support_filter_dropped_columns": dict(fold_space.dropped_raw_columns),
        "support_filter": dict(fold_space.support_filter),
        "encoded_feature_count": int(preprocessing_manifest.get("encoded_feature_count", fold_space.X_train_encoded.shape[1])),
        "encoded_feature_names_sha256": preprocessing_manifest.get("encoded_feature_names_sha256"),
        "preprocessing_manifest": preprocessing_manifest,
        "model_params": dict(model_cfg["params"]),
        "model_diagnostics": diagnostics,
        "fit_runtime_seconds": float(fit_runtime),
        "view_count": 1,
        "prediction_finite": True,
        "prediction_min": float(np.min(clean_pred)),
        "prediction_max": float(np.max(clean_pred)),
        "negative_prediction_count": int(np.sum(clean_pred < 0.0)),
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(fold_space.val_ids, clean_pred)
    ]
    robust_start = time.perf_counter()
    scenario_results: dict[str, Any] = {}
    scenario_predictions: dict[str, list[dict[str, Any]]] = {}
    for sid in config["robustness"]["scenarios_evaluated"]:
        cache = stress_encoded[sid]
        if cache["encoded"] is None or bool(cache["raw_identical_to_clean"]):
            stressed_raw = clean_pred_raw.copy()
        else:
            stressed_raw = np.asarray(fitted.predict(cache["encoded"]), dtype=float).reshape(-1)
            if len(stressed_raw) != len(fold_space.val_ids):
                raise M8C4ExperimentError(f"{spec.candidate_id}: stress prediction length mismatch")
        stress_score, stressed_pred = _score_partition(fold_space.outer_val, fold_space.val_ids, stressed_raw)
        _assert_fold_counts(stress_score, expected_fold, f"{spec.candidate_id}:{sid}")
        predictions_identical = bool(np.array_equal(stressed_pred, clean_pred))
        features_identical = bool(cache["raw_identical_to_clean"])
        if bool(cache["invariant_required"]) and (not predictions_identical or not features_identical):
            raise M8C4ExperimentError(f"{spec.candidate_id}: invariant scenario {sid} altered features/predictions")
        scenario_results[sid] = {
            "scenario_id": sid,
            "c_index": float(stress_score.c_index),
            "comparable_pairs": int(stress_score.comparable_pairs),
            "n_patients": int(stress_score.n),
            "events": int(stress_score.events),
            "censored": int(stress_score.censored),
            "predictions_identical_to_clean": predictions_identical,
            "feature_matrix_identical_to_clean": features_identical,
            "raw_feature_matrix_identical_to_clean": features_identical,
            "invariant_required": bool(cache["invariant_required"]),
            "perturbation_applied": bool(not features_identical),
            "affected_source_tables_used_by_features": list(cache["affected_source_tables_used_by_features"]),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "clean_fitted_pipeline_reused": True,
            "nonmissing_fraction_mean_selected_raw": cache["nonmissing_fraction_mean_selected_raw"],
            "nonmissing_fraction_min_selected_raw": cache["nonmissing_fraction_min_selected_raw"],
            **dict(cache["extra"]),
        }
        scenario_predictions[sid] = [
            {"USUBJID": pid, "prediction": float(pred)}
            for pid, pred in zip(fold_space.val_ids, stressed_pred)
        ]
    robustness_runtime = time.perf_counter() - robust_start
    schedule_start = time.perf_counter()
    schedule_results: dict[str, Any] = {}
    schedule_predictions: dict[str, list[dict[str, Any]]] = {}
    for sid in EXPECTED_SCHEDULE_IDS:
        cache = stress_encoded[sid]
        if cache["encoded"] is None or bool(cache["raw_identical_to_clean"]):
            stressed_raw = clean_pred_raw.copy()
        else:
            stressed_raw = np.asarray(fitted.predict(cache["encoded"]), dtype=float).reshape(-1)
            if len(stressed_raw) != len(fold_space.val_ids):
                raise M8C4ExperimentError(f"{spec.candidate_id}: schedule stress prediction length mismatch")
        stress_score, stressed_pred = _score_partition(fold_space.outer_val, fold_space.val_ids, stressed_raw)
        _assert_fold_counts(stress_score, expected_fold, f"{spec.candidate_id}:{sid}")
        predictions_identical = bool(np.array_equal(stressed_pred, clean_pred))
        features_identical = bool(cache["raw_identical_to_clean"])
        schedule_results[sid] = {
            "scenario_id": sid,
            "c_index": float(stress_score.c_index),
            "comparable_pairs": int(stress_score.comparable_pairs),
            "n_patients": int(stress_score.n),
            "events": int(stress_score.events),
            "censored": int(stress_score.censored),
            "predictions_identical_to_clean": predictions_identical,
            "raw_feature_matrix_identical_to_clean": features_identical,
            "affected_source_tables_used_by_features": list(cache["affected_source_tables_used_by_features"]),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "clean_fitted_pipeline_reused": True,
            "selection_or_removal_of_existing_observations_only": True,
            "no_observation_time_shifted": True,
            "no_measurement_invented": True,
            "nonmissing_fraction_mean_selected_raw": cache["nonmissing_fraction_mean_selected_raw"],
            "nonmissing_fraction_min_selected_raw": cache["nonmissing_fraction_min_selected_raw"],
            "schedule_meta": dict(cache["schedule_meta"]),
        }
        schedule_predictions[sid] = [
            {"USUBJID": pid, "prediction": float(pred)}
            for pid, pred in zip(fold_space.val_ids, stressed_pred)
        ]
    schedule_runtime = time.perf_counter() - schedule_start
    return {
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "clean_result": clean_result,
        "clean_predictions": clean_predictions,
        "training_reference_ids": list(fold_space.train_ids),
        "training_reference_scores": [float(v) for v in train_ref_scores],
        "scenario_results": scenario_results,
        "scenario_predictions": scenario_predictions,
        "schedule_results": schedule_results,
        "schedule_predictions": schedule_predictions,
        "robustness_runtime_seconds": float(robustness_runtime),
        "schedule_runtime_seconds": float(schedule_runtime),
    }


def run_m8c4_fold_fitting(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    representation_cache: Mapping[str, FeatureDataset],
    stage: str,
    store_root: str | Path,
    experiment_fingerprint: str,
    config_sha: str = "",
    write_progress: bool = True,
) -> dict[str, Any]:
    if stage not in {"stage_b", "stage_c"}:
        raise M8C4ExperimentError(f"Unsupported M8C.4 fitting stage: {stage}")
    contract = context["contract"]
    store = M8C4ExperimentStore(
        store_root,
        experiment_fingerprint,
        {
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_config_sha256": contract.configuration_file_sha256,
            "runner_version": M8C4_RUNNER_VERSION,
        },
    )
    schedule_defs = {str(s["scenario_id"]): dict(s) for s in config["schedule_stress"]["scenarios"]}
    new_specs = {cid: sp for cid, sp in specs.items() if sp.source == "m8c4_local_fit"}
    need_any_fit = False
    for key in sorted(context["contract"].expected_folds):
        repeat_seed, outer_fold = int(key[0]), int(key[1])
        if stage == "stage_b" and repeat_seed != int(config["stage_b_screening"]["repeat_seed"]):
            continue
        for cid in new_specs:
            if not store.path(cid, repeat_seed, outer_fold).is_file():
                need_any_fit = True
                break
        if need_any_fit:
            break
    if need_any_fit:
        t_cache = time.perf_counter()
        stress_frames, stress_meta = build_stress_raw_cache(
            config=config,
            context=context,
            representation_cache=representation_cache,
        )
        stress_cache_seconds = time.perf_counter() - t_cache
    else:
        stress_frames, stress_meta = {}, {}
        stress_cache_seconds = 0.0
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in new_specs}
    failures: dict[str, Any] = {}
    folds_computed = 0
    folds_reused = 0
    fold_runtime_total = 0.0
    progress_rows = []
    ordered_keys = sorted(context["contract"].expected_folds)
    for key in ordered_keys:
        repeat_seed, outer_fold = int(key[0]), int(key[1])
        if stage == "stage_b" and repeat_seed != int(config["stage_b_screening"]["repeat_seed"]):
            continue
        fold_info = context["fold_index"][key]
        expected_fold = contract.expected_folds[key]
        split_fp = str(expected_fold["fingerprint"])
        missing_by_rep: dict[str, list[M8C4CandidateSpec]] = {}
        for cid, spec in new_specs.items():
            if cid in failures:
                continue
            existing = store.load_fold(
                candidate_id=cid,
                repeat_index=int(fold_info["repeat_index"]),
                repeat_seed=repeat_seed,
                outer_fold=outer_fold,
                split_fingerprint=split_fp,
            )
            if existing is not None:
                checkpoints[cid][key] = existing
                folds_reused += 1
            else:
                missing_by_rep.setdefault(str(spec.representation_id), []).append(spec)
        if not missing_by_rep:
            continue
        fold_start = time.perf_counter()
        for rep_id in sorted(missing_by_rep):
            specs_for_rep = missing_by_rep[rep_id]
            rep_cfg = config["representations"][rep_id]
            try:
                fold_space = _make_fold_space(
                    rep_id=rep_id,
                    rep_cfg=rep_cfg,
                    clean_dataset=representation_cache[rep_id],
                    context=context,
                    config=config,
                    fold_info=fold_info,
                )
                stress_encoded = _build_fold_stress_encoded(
                    fold_space=fold_space,
                    rep_id=rep_id,
                    config=config,
                    context=context,
                    stress_frames=stress_frames,
                    stress_meta=stress_meta,
                    schedule_defs=schedule_defs,
                )
            except Exception as exc:
                for spec in specs_for_rep:
                    failures[spec.candidate_id] = {
                        "candidate_id": spec.candidate_id,
                        "stage": stage,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                    checkpoints[spec.candidate_id].clear()
                print(
                    f"M8C4 fold-space failed for {rep_id} {repeat_seed}:{outer_fold}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                continue
            for spec in specs_for_rep:
                try:
                    t0 = time.perf_counter()
                    payload = _fit_candidate_fold_m8c4(
                        spec=spec,
                        config=config,
                        fold_info=fold_info,
                        fold_space=fold_space,
                        rep_cfg=rep_cfg,
                        stress_encoded=stress_encoded,
                        expected_fold=expected_fold,
                    )
                    saved = store.save_fold(
                        candidate_id=spec.candidate_id,
                        repeat_index=int(fold_info["repeat_index"]),
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload=payload,
                    )
                    checkpoints[spec.candidate_id][key] = saved
                    folds_computed += 1
                    fold_runtime_total += time.perf_counter() - t0
                    progress_rows.append(
                        {
                            "stage": stage,
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "candidate_id": spec.candidate_id,
                            "representation_id": rep_id,
                            "status": "COMPLETE",
                            "c_index": float(saved["clean_result"]["c_index"]),
                            "fit_runtime_seconds": float(saved["clean_result"]["fit_runtime_seconds"]),
                        }
                    )
                    if write_progress:
                        _atomic_write_json(
                            store.root / "progress.json",
                            {
                                "schema_version": "m8c4-progress-v1",
                                "stage": stage,
                                "experiment_fingerprint": experiment_fingerprint,
                                "completed_entries": len(progress_rows),
                                "latest": progress_rows[-1],
                            },
                        )
                except Exception as exc:
                    failures[spec.candidate_id] = {
                        "candidate_id": spec.candidate_id,
                        "stage": stage,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                    checkpoints[spec.candidate_id].clear()
                    print(
                        f"M8C4 candidate failed: {spec.candidate_id} {repeat_seed}:{outer_fold} "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
        if time.perf_counter() - fold_start > 0:
            pass
    return {
        "store": store,
        "store_root": store.root,
        "checkpoints": checkpoints,
        "failures": failures,
        "folds_computed": folds_computed,
        "folds_reused": folds_reused,
        "fold_runtime_total": fold_runtime_total,
        "stress_cache_seconds": float(stress_cache_seconds),
        "progress_entries": progress_rows,
    }


def run_stage_a_verification_m8c4(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset],
) -> dict[str, Any]:
    from collections import Counter
    from types import SimpleNamespace
    from novartis_pfs.features.m8c4_temporal import _rate_pct_per_28d

    checks: dict[str, Any] = {}
    # 1. Exact temporal boundary and tie behavior on pure point selectors.
    pts_boundary = [(-100.0, 3.0), (-1.0, 2.0), (0.0, 1.0), (5.0, 4.0)]
    base_day, base_val = select_baseline_point(pts_boundary)
    w28 = select_window_point(
        [(13.0, 9.0), (14.0, 1.0), (28.0, 2.0), (42.0, 3.0), (43.0, 8.0)],
        lower=14.0, upper=42.0, anchor=28.0,
    )
    w28_tie = select_window_point(
        [(14.0, 1.0), (42.0, 3.0)], lower=14.0, upper=42.0, anchor=28.0
    )
    w84_tie = select_window_point(
        [(70.0, 7.0), (99.0, 9.0)], lower=70.0, upper=99.0, anchor=84.5
    )
    missing_win = select_window_point(
        [(1.0, 1.0), (100.0, 2.0)], lower=70.0, upper=99.0, anchor=84.5
    )
    recent = select_recent_baseline_point([(-40.0, 5.0), (-28.0, 1.0), (0.0, 2.0)])
    rate_short = _rate_pct_per_28d(baseline=70.0, followup=71.0, baseline_day=0.0, followup_day=13.9)
    rate_ok = _rate_pct_per_28d(baseline=70.0, followup=77.0, baseline_day=0.0, followup_day=28.0)
    checks["exact_temporal_boundaries_and_ties"] = {
        "baseline_selected": (base_day, base_val),
        "w28_selected": w28,
        "w28_tie_selected_earlier": w28_tie,
        "w84_tie_selected_earlier": w84_tie,
        "missing_window_returns_nan": bool(np.isnan(missing_win[0]) and np.isnan(missing_win[1])),
        "recent_baseline": recent,
        "weight_rate_short_separation_returns_nan": bool(np.isnan(rate_short)),
        "weight_rate_28d_exact": rate_ok,
        "passed": bool(
            base_day == 0.0 and base_val == 1.0
            and w28 == (28.0, 2.0)
            and w28_tie == (14.0, 1.0)
            and w84_tie == (70.0, 7.0)
            and np.isnan(missing_win[0]) and np.isnan(missing_win[1])
            and recent == (0.0, 2.0)
            and np.isnan(rate_short) and abs(rate_ok - 10.0) <= 1e-12
        ),
    }
    # 2. No post-Day-99 access.
    post99_rejected = False
    try:
        _parse_finite_points(
            pd.DataFrame({"USUBJID": ["P1"], "ECOGDAY": ["100"], "ECOG": ["1"]}),
            day_col="ECOGDAY", measurement_col="ECOG", aggregation_kind="ordinal_conflict",
            allowed_values={"0", "1", "2", "3", "4"},
        )
    except M8C4TemporalError:
        post99_rejected = True
    max_raw_day = 0.0
    for table in SCHEDULE_TABLES:
        frame = context["dev_sources"].supplementary_sources[table]
        day_col = LONGITUDINAL_COLUMNS[table][1]
        if len(frame):
            max_raw_day = max(max_raw_day, float(pd.to_numeric(frame[day_col].astype(str), errors="coerce").max()))
    checks["no_post_day_99_access"] = {
        "day_100_rejected": bool(post99_rejected),
        "max_raw_longitudinal_day_in_development_sources": float(max_raw_day),
        "max_day_le_99": bool(max_raw_day <= 99.0),
        "passed": bool(post99_rejected and max_raw_day <= 99.0),
    }
    # 3. Synthetic duplicate handling, missing-window behavior, formulas, baseline/follow-up separation.
    synth_supp = {
        "ECOG": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P1", "P1", "P1", "P2", "P2"],
            "ECOGDAY": ["-5", "0", "28", "56", "84", "0", "28"],
            "ECOG": ["1", "2", "3", "4", "1", "0", "1"],
        }),
        "VS": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P1", "P1", "P2", "P2"],
            "VSTESTDAY": ["0", "28", "56", "98", "0", "80"],
            "WEIGHT": ["70", "77", "70", "63", "80", "72"],
            "HRTRATE": ["70", "72", "75", "80", "60", "65"],
            "SYSBP": ["120", "122", "124", "126", "110", "112"],
            "DIABP": ["80", "81", "82", "84", "70", "72"],
            "HEIGHT": ["170", "170", "170", "170", "165", "165"],
        }),
        "QS1": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P2"],
            "QSDAY": ["0", "90", "90"],
            "SCORE1": ["50", "70", "60"],
            "SCORE2": ["60", "75", "65"],
            "SCORE3": ["30", "20", "25"],
        }),
        "QS2": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P2"],
            "QSDAY": ["0", "90", "90"],
            "SCORE4": ["40", "35", "45"],
            "SCORE5": ["50", "55", "52"],
        }),
    }
    synth_sources = SimpleNamespace(
        supplementary_sources=synth_supp,
        alignment=SimpleNamespace(patient_ids=("P1", "P2")),
    )
    synth_h = build_harmonized_temporal_features(synth_sources, ["P1", "P2"])
    r = synth_h.iloc[0]
    r2 = synth_h.iloc[1]
    formula_ok = bool(
        r["m8c4_ecog_baseline"] == 2.0
        and r["m8c4_ecog_w28"] == 3.0
        and r["m8c4_ecog_change_w28"] == 1.0
        and r["m8c4_ecog_change_w84"] == -1.0
        and r["m8c4_ecog_early_late_change_delta"] == -3.0
        and r["m8c4_ecog_persistent_worsening"] == 0.0
        and r["m8c4_ecog_recovery_after_worsening"] == 1.0
        and abs(r["m8c4_weight_rel_change_pct_w28"] - 10.0) <= 1e-12
        and abs(r["m8c4_weight_rate_pct_per_28d_w28"] - 10.0) <= 1e-12
        and abs(r["m8c4_weight_rel_change_pct_w84"] - (-10.0)) <= 1e-12
        and abs(r["m8c4_weight_rate_pct_per_28d_w84"] - (-10.0 * 28.0 / 98.0)) <= 1e-12
        and r["m8c4_qs1_global_health_change_w84"] == 20.0
        and r["m8c4_hrtrate_change_w84"] == 10.0
    )
    missing_ok = bool(
        np.isnan(r2["m8c4_ecog_w56"])
        and np.isnan(r2["m8c4_ecog_change_w56"])
        and np.isnan(r2["m8c4_ecog_persistent_worsening"])
        and np.isnan(r2["m8c4_qs1_global_health_baseline"])
        and np.isnan(r2["m8c4_qs1_global_health_change_w84"])
        and abs(r2["m8c4_weight_rate_pct_per_28d_w84"] - (-10.0 * 28.0 / 80.0)) <= 1e-12
    )
    # Duplicate/conflict synthetic test.
    dup_sources = SimpleNamespace(
        supplementary_sources={
            "ECOG": pd.DataFrame({
                "USUBJID": ["D1", "D1"],
                "ECOGDAY": ["0", "0"],
                "ECOG": ["1", "2"],
            }),
            "VS": pd.DataFrame({
                "USUBJID": ["D1", "D1"],
                "VSTESTDAY": ["0", "0"],
                "WEIGHT": ["70", "72"],
                "HRTRATE": ["70", "70"],
                "SYSBP": ["120", "120"],
                "DIABP": ["80", "80"],
                "HEIGHT": ["170", "170"],
            }),
            "QS1": pd.DataFrame({"USUBJID": ["D1"], "QSDAY": ["0"], "SCORE1": ["50"], "SCORE2": ["50"], "SCORE3": ["50"]}),
            "QS2": pd.DataFrame({"USUBJID": ["D1"], "QSDAY": ["0"], "SCORE4": ["50"], "SCORE5": ["50"]}),
        },
        alignment=SimpleNamespace(patient_ids=("D1",)),
    )
    dup_h = build_harmonized_temporal_features(dup_sources, ["D1"])
    dup_ok = bool(
        np.isnan(dup_h.iloc[0]["m8c4_ecog_baseline"])
        and dup_h.iloc[0]["m8c4_weight_baseline"] == 71.0
    )
    checks["baseline_followup_separation_missing_and_formulas"] = {
        "synthetic_formulas_and_persistence_ok": formula_ok,
        "missing_windows_remain_nan_without_fill": missing_ok,
        "same_day_conflict_missing_and_continuous_median": dup_ok,
        "passed": bool(formula_ok and missing_ok and dup_ok),
    }
    # 4. Row-order invariance, target independence and acquisition-proxy restriction on real development features.
    shuffled_supp = {}
    for table, frame in context["dev_sources"].supplementary_sources.items():
        shuffled_supp[table] = frame.sample(frac=1.0, random_state=4101 + len(table)).reset_index(drop=True)
    sources_shuffled = replace(context["dev_sources"], supplementary_sources=shuffled_supp)
    clean_h = build_harmonized_temporal_features(context["dev_sources"], context["dev_ids"])
    shuf_h = build_harmonized_temporal_features(sources_shuffled, context["dev_ids"])
    row_inv = bool(clean_h.equals(shuf_h))
    alt_targets = SurvivalTargets(
        event=np.zeros(len(context["dev_ids"]), dtype=int),
        time=np.full(len(context["dev_ids"]), 365.0, dtype=float),
    )
    sources_alt = replace(context["dev_sources"], targets=alt_targets)
    alt_h = build_harmonized_temporal_features(sources_alt, context["dev_ids"])
    target_independent = bool(clean_h.equals(alt_h))
    harm_names = list(clean_h.columns)
    suspicious_tokens = ("day", "count", "visit", "window", "available", "acq", "missing")
    forbidden_harm = [c for c in harm_names if any(tok in c.lower() for tok in suspicious_tokens)]
    if forbidden_harm:
        raise M8C4ExperimentError(f"Harmonized feature names expose acquisition proxies: {forbidden_harm}")
    checks["row_order_invariance_target_independence_and_acquisition_restriction"] = {
        "row_order_invariance_exact_equal": row_inv,
        "target_independence_under_altered_outcomes_exact_equal": target_independent,
        "harmonized_feature_count": len(harm_names),
        "raw_visit_count_day_or_window_indicator_features_exposed": forbidden_harm,
        "passed": bool(row_inv and target_independent and not forbidden_harm),
    }
    # 5. Fold-local support filter and fold isolation guard.
    synth_X = pd.DataFrame({
        "good": np.r_[np.arange(120, dtype=float), np.full(30, np.nan)],
        "low_support": np.r_[np.arange(10, dtype=float), np.full(140, np.nan)],
        "constant": np.ones(150, dtype=float),
    })
    filt = apply_fold_support_filter(
        synth_X, {c: "numeric" for c in synth_X.columns}, minimum_nonmissing=100, minimum_unique_values=2, apply_filter=True
    )
    no_filter = apply_fold_support_filter(
        synth_X, {c: "numeric" for c in synth_X.columns}, minimum_nonmissing=100, minimum_unique_values=2, apply_filter=False
    )
    support_ok = bool(
        filt["selected_columns"] == ["good"]
        and set(filt["dropped_columns"]) == {"low_support", "constant"}
        and no_filter["selected_columns"] == ["good", "low_support", "constant"]
        and no_filter["filter_applied"] is False
    )
    guard_rejected = False
    try:
        FoldIsolationGuard(["A", "B"], protected_ids=["X"], stage="m8c4_stage_a").assert_fit_ids(["A", "X"])
    except LeakageError:
        guard_rejected = True
    checks["fold_local_support_and_isolation"] = {
        "support_filter_selected": filt["selected_columns"],
        "support_filter_dropped": sorted(filt["dropped_columns"]),
        "support_filter_drop_reasons": filt["dropped_columns"],
        "disable_filter_mode_keeps_all_columns": bool(no_filter["selected_columns"] == ["good", "low_support", "constant"]),
        "protected_row_rejected": bool(guard_rejected),
        "passed": bool(support_ok and guard_rejected),
    }
    # 6. Schedule-stress reproducibility and selection-only invariants across all seven locked scenarios.
    schedule_checks: dict[str, Any] = {}
    catalog = schedule_stress_catalog()
    for sid in EXPECTED_SCHEDULE_IDS:
        scenario = catalog[sid]
        s1, m1 = apply_schedule_stress(context["dev_sources"], scenario, context="stage_a")
        s2, m2 = apply_schedule_stress(context["dev_sources"], scenario, context="stage_a")
        deterministic = bool(m1 == m2)
        tables_equal = all(
            s1.supplementary_sources[t].equals(s2.supplementary_sources[t]) for t in s1.supplementary_sources
        )
        subset_ok = True
        for table in SCHEDULE_TABLES:
            old = context["dev_sources"].supplementary_sources[table]
            new = s1.supplementary_sources[table]
            old_counter = Counter(tuple(str(x) for x in row) for row in old.itertuples(index=False, name=None))
            new_counter = Counter(tuple(str(x) for x in row) for row in new.itertuples(index=False, name=None))
            if any(count > old_counter[key] for key, count in new_counter.items()):
                subset_ok = False
            if len(new) > len(old):
                subset_ok = False
        main_same = bool(s1.main_source.equals(context["dev_sources"].main_source))
        targets_same = bool(
            np.array_equal(s1.targets.event, context["dev_sources"].targets.event)
            and np.array_equal(s1.targets.time, context["dev_sources"].targets.time)
        )
        alignment_same = tuple(s1.alignment.patient_ids) == tuple(context["dev_sources"].alignment.patient_ids)
        cv_results = {
            "deterministic_exact_repeat": deterministic and tables_equal,
            "retained_rows_are_existing_row_subset": subset_ok,
            "main_source_targets_alignment_unchanged": bool(main_same and targets_same and alignment_same),
            "rows_before": int(m1["total_rows_before"]),
            "rows_after": int(m1["total_rows_after"]),
            "no_observation_time_shifted": bool(m1["no_observation_time_shifted"]),
            "no_measurement_invented": bool(m1["no_measurement_invented"]),
        }
        passed = bool(deterministic and tables_equal and subset_ok and main_same and targets_same and alignment_same)
        if sid == "SCHED_COMPLETE_QOL_DROPOUT":
            qol_empty = all(len(s1.supplementary_sources[t]) == 0 for t in QOL_TABLES)
            nonqol_same = all(
                s1.supplementary_sources[t].equals(context["dev_sources"].supplementary_sources[t])
                for t in ("ECOG", "VS")
            )
            cv_results["qol_tables_empty"] = bool(qol_empty)
            cv_results["ecog_vs_unchanged"] = bool(nonqol_same)
            passed = passed and qol_empty and nonqol_same
        if sid in {"SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY"}:
            max_followup_days_per_patient_table = 0
            for table in SCHEDULE_TABLES:
                frame = s1.supplementary_sources[table]
                if len(frame):
                    day_col = LONGITUDINAL_COLUMNS[table][1]
                    days = pd.to_numeric(frame[day_col].astype(str), errors="coerce")
                    work = pd.DataFrame({"pid": frame["USUBJID"].astype(str), "day": days})
                    fu = work.loc[work["day"] > 0.0]
                    if len(fu):
                        counts = fu.groupby("pid")["day"].nunique()
                        max_followup_days_per_patient_table = max(max_followup_days_per_patient_table, int(counts.max()))
            cv_results["max_distinct_followup_days_per_patient_table"] = int(max_followup_days_per_patient_table)
            expected_max = 3 if sid == "SCHED_28D_CADENCE" else (2 if sid == "SCHED_56D_CADENCE" else 1)
            cv_results["followup_day_cap_expected"] = expected_max
            passed = passed and max_followup_days_per_patient_table <= expected_max
        if sid == "SCHED_MISSING_LATE_FOLLOWUP":
            no_late = True
            for table in SCHEDULE_TABLES:
                frame = s1.supplementary_sources[table]
                if len(frame):
                    day_col = LONGITUDINAL_COLUMNS[table][1]
                    days = pd.to_numeric(frame[day_col].astype(str), errors="coerce")
                    if bool(((days >= 70.0) & (days <= 99.0)).any()):
                        no_late = False
            cv_results["late_window_70_99_removed"] = bool(no_late)
            passed = passed and no_late
        cv_results["passed"] = bool(passed)
        schedule_checks[sid] = cv_results
    checks["schedule_stress_reproducibility_and_selection_only"] = {
        "scenarios": schedule_checks,
        "passed": all(v["passed"] for v in schedule_checks.values()),
    }
    # 7. Protected M5/K03/M3 artifacts unchanged.
    protected = verify_protected_artifacts()
    checks["existing_m5_and_k03_artifact_preservation"] = {
        "artifacts": protected,
        "passed": all(v["unchanged"] for v in protected.values()),
    }
    passed = all(bool(block.get("passed")) for block in checks.values())
    if not passed:
        failed = {k: v for k, v in checks.items() if not bool(v.get("passed"))}
        raise M8C4ExperimentError(f"M8C.4 Stage A verification failed: {failed}")
    return {
        "schema_version": "m8c4-stage-a-verification-v1",
        "date": REPORT_DATE,
        "status": "PASS",
        "checks": checks,
        "synthetic_and_development_predictor_only": True,
        "outcomes_not_used_for_feature_selection_or_stress_construction": True,
        "confirmation_partition_accessed": False,
        "hidden_test_data_accessed": False,
    }


def build_schedule_coverage_diagnostics(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset],
) -> dict[str, Any]:
    """Outcome-independent full-dev coverage and feature-availability changes under schedule stresses."""

    dev_ids = list(context["dev_ids"])
    schedule_defs = {str(s["scenario_id"]): dict(s) for s in config["schedule_stress"]["scenarios"]}
    clean_sources = context["dev_sources"]
    clean_harm = build_harmonized_temporal_features(
        clean_sources,
        dev_ids,
        minimum_separation_days=float(
            config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"]
        ),
    )
    baseline_cols = list(representation_cache["A_CLINICAL_BASELINE"].X.columns)
    ecog_cols = [c for c in representation_cache["B_LEGACY_ECOG"].X.columns if c not in baseline_cols]
    weight_cols = [c for c in representation_cache["D_LEGACY_ECOG_WEIGHT"].X.columns if c not in representation_cache["B_LEGACY_ECOG"].X.columns]
    hrbp_cols = [c for c in representation_cache["D2_LEGACY_ECOG_WEIGHT_HRBP"].X.columns if c not in representation_cache["D_LEGACY_ECOG_WEIGHT"].X.columns]
    qol_cols = [c for c in representation_cache["F_LEGACY_ECOG_QOL"].X.columns if c not in representation_cache["B_LEGACY_ECOG"].X.columns]
    legacy_groups = {
        "legacy_ecog": ecog_cols,
        "legacy_weight": weight_cols,
        "legacy_qol": qol_cols,
        "legacy_secondary_hrbp": hrbp_cols,
    }
    clean_legacy_ds = build_m5_feature_dataset(
        clean_sources,
        blocks=["clinical_baseline", "ecog", "vitals", "qs1", "qs2"],
        acquisition_restricted=True,
    )
    clean_legacy_counts = {
        group: {c: int(np.sum(np.isfinite(pd.to_numeric(clean_legacy_ds.X[c], errors="coerce").to_numpy(dtype=float)))) for c in cols}
        for group, cols in legacy_groups.items()
    }
    clean_harm_counts = {
        c: int(np.sum(np.isfinite(clean_harm[c].to_numpy(dtype=float)))) for c in clean_harm.columns
    }
    scenarios: dict[str, Any] = {}
    for sid in EXPECTED_SCHEDULE_IDS:
        stressed_sources, meta = apply_schedule_stress(
            clean_sources, schedule_defs[sid], context=f"m8c4_coverage:{sid}"
        )
        stressed_harm = build_harmonized_temporal_features(
            stressed_sources,
            dev_ids,
            minimum_separation_days=float(
                config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"]
            ),
        )
        stressed_legacy_ds = build_m5_feature_dataset(
            stressed_sources,
            blocks=["clinical_baseline", "ecog", "vitals", "qs1", "qs2"],
            acquisition_restricted=True,
        )
        harm_detail = {}
        for c in stressed_harm.columns:
            before = clean_harm_counts[c]
            after = int(np.sum(np.isfinite(stressed_harm[c].to_numpy(dtype=float))))
            harm_detail[c] = {
                "clean_nonmissing_count": before,
                "stressed_nonmissing_count": after,
                "delta_nonmissing_count": int(after - before),
                "clean_nonmissing_fraction": float(before / len(dev_ids)),
                "stressed_nonmissing_fraction": float(after / len(dev_ids)),
            }
        legacy_detail: dict[str, Any] = {}
        for group, cols in legacy_groups.items():
            legacy_detail[group] = {}
            for c in cols:
                before = clean_legacy_counts[group][c]
                after = int(np.sum(np.isfinite(pd.to_numeric(stressed_legacy_ds.X[c], errors="coerce").to_numpy(dtype=float))))
                legacy_detail[group][c] = {
                    "clean_nonmissing_count": before,
                    "stressed_nonmissing_count": after,
                    "delta_nonmissing_count": int(after - before),
                }
        def _group_summary(detail: Dict[str, Any]) -> dict[str, Any]:
            vals = [v["stressed_nonmissing_count"] for v in detail.values()]
            return {
                "feature_count": len(vals),
                "stressed_nonmissing_min": int(min(vals)) if vals else None,
                "stressed_nonmissing_median": float(np.median(vals)) if vals else None,
                "stressed_nonmissing_max": int(max(vals)) if vals else None,
                "features_with_zero_stressed_nonmissing": int(sum(1 for v in vals if v == 0)),
            }
        harm_groups_summary = {}
        for group, cols in HARMONIZED_GROUP_COLUMNS.items():
            harm_groups_summary[group] = _group_summary({c: harm_detail[c] for c in cols})
        legacy_groups_summary = {g: _group_summary(d) for g, d in legacy_detail.items()}
        scenarios[sid] = {
            "scenario_definition": dict(schedule_defs[sid]),
            "table_coverage": dict(meta["tables"]),
            "total_rows_before": int(meta["total_rows_before"]),
            "total_rows_after": int(meta["total_rows_after"]),
            "total_rows_removed": int(meta["total_rows_before"] - meta["total_rows_after"]),
            "harmonized_feature_availability": harm_detail,
            "harmonized_group_summary": harm_groups_summary,
            "legacy_feature_availability": legacy_detail,
            "legacy_group_summary": legacy_groups_summary,
        }
    return {
        "schema_version": "m8c4-schedule-coverage-diagnostics-v1",
        "date": REPORT_DATE,
        "scope": {
            "development_partition_only": True,
            "development_partition_patients": len(dev_ids),
            "outcome_independent": True,
            "confirmation_partition_excluded": True,
            "synthetic_test_placeholders_excluded": True,
        },
        "scenarios": scenarios,
        "notes": [
            "Coverage changes and feature-availability counts are computed on all 974 development patients without using survival outcomes.",
            "All schedule stresses select or remove existing observations only; no observation day/value is altered or invented.",
            "During CV evaluation, schedule stresses are applied to validation patients only with clean-fitted preprocessors/models reused without refitting.",
        ],
    }


def _repeated_primary_from_key_values(
    values: Mapping[tuple[int, int], float],
    keys: Sequence[tuple[int, int]],
) -> float:
    seeds = sorted({int(k[0]) for k in keys})
    repeat_means = []
    for seed in seeds:
        vals = [float(values[k]) for k in keys if int(k[0]) == seed]
        if vals:
            repeat_means.append(float(np.mean(vals)))
    if not repeat_means:
        raise M8C4ExperimentError("No fold values for repeated primary aggregation")
    return float(np.mean(repeat_means))


def verify_b_reference_parity(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    refs: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    keys: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    from novartis_pfs.modeling.m8c_runner import _load_m7_checkpoint

    all_keys = sorted(context["contract"].expected_folds)
    eval_keys = list(keys) if keys is not None else all_keys
    b_specs = {
        sp.model_kind: cid
        for cid, sp in specs.items()
        if sp.representation_id == "B_LEGACY_ECOG" and sp.source == "m8c4_local_fit"
    }
    if set(b_specs) != {"xgboost_aft", "xgboost_cox"}:
        raise M8C4ExperimentError(f"B_LEGACY_ECOG candidates not found: {b_specs}")
    m7_ref = config["m7_reference"]
    m7_root = _resolve_repo_path(m7_ref["local_artifacts_root"])
    expected_fp = str(m7_ref["experiment_fingerprint"])
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    results: dict[str, Any] = {}
    for model_kind, cid in b_specs.items():
        if cid not in checkpoints or any(k not in checkpoints[cid] for k in eval_keys):
            raise M8C4ExperimentError(f"B parity candidate incomplete: {cid}")
        pred_diffs = []
        c_diffs = []
        for key in eval_keys:
            info = context["fold_index"][key]
            payload = checkpoints[cid][key]
            if model_kind == "xgboost_aft":
                ref_payload = refs[K02_REF][key]
                ref_clean_map = _aligned_prediction_map(ref_payload["clean_predictions"])
                ref_c = float(ref_payload["clean_result"]["c_index"])
            else:
                ref_payload, _sha = _load_m7_checkpoint(
                    m7_root=m7_root,
                    m7_id="M7_XGBCOX_ECOG_CLEAN",
                    expected_fp=expected_fp,
                    repeat_index=int(info["repeat_index"]),
                    repeat_seed=int(key[0]),
                    outer_fold=int(key[1]),
                    split_fingerprint=str(info["expected"]["fingerprint"]),
                    train_ids=list(info["train_ids"]),
                    val_ids=list(info["val_ids"]),
                    scenarios=scenarios,
                )
                ref_clean_map = _aligned_prediction_map(ref_payload["clean_predictions"])
                ref_c = float(ref_payload["clean_result"]["c_index"])
            cand_map = _aligned_prediction_map(payload["clean_predictions"])
            if set(cand_map) != set(ref_clean_map):
                raise M8C4ExperimentError(f"B parity prediction ID mismatch {cid} {key}")
            diffs = [abs(cand_map[pid] - ref_clean_map[pid]) for pid in sorted(cand_map)]
            pred_diffs.append(float(max(diffs)) if diffs else 0.0)
            c_diffs.append(abs(float(payload["clean_result"]["c_index"]) - ref_c))
        max_pred_diff = float(max(pred_diffs)) if pred_diffs else 0.0
        max_c_diff = float(max(c_diffs)) if c_diffs else 0.0
        passed = bool(max_pred_diff <= 1e-12 and max_c_diff <= 1e-12)
        results[cid] = {
            "model_kind": model_kind,
            "reference_candidate": K02_REF if model_kind == "xgboost_aft" else "M7_XGBCOX_ECOG_CLEAN",
            "fold_count": len(eval_keys),
            "prediction_max_abs_diff_vs_reference": max_pred_diff,
            "c_index_max_abs_diff_vs_reference": max_c_diff,
            "tolerance": 1e-12,
            "passed": passed,
        }
        if not passed:
            raise M8C4ExperimentError(f"B representation parity failed for {cid}: {results[cid]}")
    return {
        "description": "Candidate B (clinical baseline + existing M5 ECOG) with locked K02 AFT and K03 XGBoost Cox parameters must reproduce accepted reference component clean predictions exactly on the evaluated folds.",
        "checks": results,
        "all_passed": all(v["passed"] for v in results.values()),
    }


def _complementarity_subset(
    *,
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    keys: Sequence[tuple[int, int]],
    primary_reference: str,
    dev_target_lookup: Mapping[str, tuple[int, float]],
) -> dict[str, Any]:
    if primary_reference not in complete_ids:
        raise M8C4ExperimentError(f"Complementarity reference missing: {primary_reference}")
    by_candidate: dict[str, Any] = {}
    for cid in complete_ids:
        rows = []
        for key in keys:
            cmap = _aligned_prediction_map(checkpoints[cid][key]["clean_predictions"])
            rmap = _aligned_prediction_map(checkpoints[primary_reference][key]["clean_predictions"])
            val_ids = sorted(cmap)
            if set(cmap) != set(rmap):
                raise M8C4ExperimentError("Complementarity prediction ID mismatch")
            p = np.asarray([cmap[x] for x in val_ids], dtype=float)
            r = np.asarray([rmap[x] for x in val_ids], dtype=float)
            if cid == primary_reference:
                sp = 1.0
                rank_dis = 0.0
                mean_norm_rank_diff = 0.0
            else:
                rp = pd.Series(p).rank(method="average").to_numpy(dtype=float)
                rr = pd.Series(r).rank(method="average").to_numpy(dtype=float)
                sp = (
                    float(np.corrcoef(rp, rr)[0, 1])
                    if len(val_ids) >= 2 and np.std(rp) > 0 and np.std(rr) > 0
                    else None
                )
                rank_dis = (1.0 - float(sp)) if sp is not None else None
                denom = max(1, len(val_ids) - 1)
                mean_norm_rank_diff = float(np.mean(np.abs(rp - rr)) / denom)
            disagree = _pairwise_disagreement_performance(
                val_ids=val_ids, cand_pred=p, ref_pred=r, target_lookup=dev_target_lookup
            )
            rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "n_patients": len(val_ids),
                    "within_fold_spearman_with_reference": sp,
                    "rank_disagreement": rank_dis,
                    "mean_normalized_rank_difference": mean_norm_rank_diff,
                    **disagree,
                }
            )
        sps = [r["within_fold_spearman_with_reference"] for r in rows if r["within_fold_spearman_with_reference"] is not None]
        dis_pairs = sum(int(r["disagreement_pairs"]) for r in rows)
        total_pairs = sum(int(r["total_comparable_pairs"]) for r in rows)
        cand_corr = sum(float(r["candidate_correct_on_disagreement_count"]) for r in rows)
        ref_corr = sum(float(r["reference_correct_on_disagreement_count"]) for r in rows)
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": primary_reference,
            "fold_count": len(rows),
            "mean_within_fold_spearman_vs_reference": float(np.mean(sps)) if sps else None,
            "min_within_fold_spearman_vs_reference": float(np.min(sps)) if sps else None,
            "max_within_fold_spearman_vs_reference": float(np.max(sps)) if sps else None,
            "mean_rank_disagreement_vs_reference": (
                float(np.mean([r["rank_disagreement"] for r in rows if r["rank_disagreement"] is not None]))
                if any(r["rank_disagreement"] is not None for r in rows)
                else None
            ),
            "mean_normalized_rank_difference_vs_reference": float(
                np.mean([r["mean_normalized_rank_difference"] for r in rows])
            ),
            "total_comparable_pairs": int(total_pairs),
            "total_disagreement_pairs": int(dis_pairs),
            "fraction_comparable_pairs_with_rank_disagreement": (
                float(dis_pairs / total_pairs) if total_pairs else None
            ),
            "candidate_concordance_on_reference_disagreement_pairs": (
                float(cand_corr / dis_pairs) if dis_pairs else None
            ),
            "reference_concordance_on_disagreement_pairs": (
                float(ref_corr / dis_pairs) if dis_pairs else None
            ),
            "folds_candidate_concordance_exceeds_reference_on_disagreement": int(
                sum(
                    1
                    for r in rows
                    if r["disagreement_pairs"] > 0
                    and r["candidate_concordance_on_disagreement_pairs"] is not None
                    and r["reference_concordance_on_disagreement_pairs"] is not None
                    and r["candidate_concordance_on_disagreement_pairs"] > r["reference_concordance_on_disagreement_pairs"]
                )
            ),
            "fold_details": rows,
        }
    return {
        "schema_version": "m8c4-complementarity-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.4",
        "primary_reference": primary_reference,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "registry_development_only": True,
            "ensemble_weight_optimization_performed": False,
            "promotion_performed": False,
        },
        "by_candidate": by_candidate,
        "notes": [
            "Within-fold rank Spearman and comparable-pair disagreement metrics are computed on fixed OOF predictions vs K03.",
            "Disagreement-pair concordance measures which model orders comparable pairs correctly when K03 and candidate assign different orders.",
            "No deployment ensemble weights or M9 optimization were performed.",
        ],
    }


def build_stage_b_payload_m8c4(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    failures: Mapping[str, Any],
    stage_a_verification: Mapping[str, Any],
    reference_provenance: Mapping[str, Any],
    representation_parity: Mapping[str, Any],
    config_sha: str,
    experiment_fingerprint: str,
) -> dict[str, Any]:
    contract = context["contract"]
    repeat_seed = int(config["stage_b_screening"]["repeat_seed"])
    keys = sorted(k for k in contract.expected_folds if k[0] == repeat_seed)
    if K03_REF not in checkpoints or any(k not in checkpoints[K03_REF] for k in keys):
        raise M8C4ExperimentError("Stage B K03 reference folds incomplete")
    k03_mean = float(np.mean([checkpoints[K03_REF][k]["clean_result"]["c_index"] for k in keys]))
    expected_k03 = float(config["stage_b_screening"]["same_fold_k03_reference_c_index"])
    tol = float(config["local_references"]["numerical_parity_tolerance"])
    if abs(k03_mean - expected_k03) > tol:
        raise M8C4ExperimentError(f"Stage B K03 same-fold reference mismatch: {k03_mean} vs {expected_k03}")
    candidate_results: dict[str, Any] = {}
    for cid, spec in specs.items():
        present = [k for k in keys if cid in checkpoints and k in checkpoints[cid]]
        complete = len(present) == len(keys)
        entry = {
            "candidate_id": cid,
            "role": spec.role,
            "source": spec.source,
            "family": spec.family,
            "model_kind": spec.model_kind,
            "representation_id": spec.representation_id,
            "model_config_id": spec.model_config_id,
            "all_5_folds_complete": complete,
            "completed_fold_count": len(present),
            "expected_fold_count": len(keys),
        }
        if complete:
            clean_vals = {k: float(checkpoints[cid][k]["clean_result"]["c_index"]) for k in keys}
            clean_mean = _repeated_primary_from_key_values(clean_vals, keys)
            has_schedule = spec.source == "m8c4_local_fit" and all(
                "schedule_results" in checkpoints[cid][k] for k in keys
            )
            schedule_scenario: dict[str, float] | None = {}
            if has_schedule:
                for sid in EXPECTED_SCHEDULE_IDS:
                    vals = {k: float(checkpoints[cid][k]["schedule_results"][sid]["c_index"]) for k in keys}
                    schedule_scenario[sid] = _repeated_primary_from_key_values(vals, keys)
            else:
                schedule_scenario = None
            entry.update(
                {
                    "clean_mean_c_index": float(clean_mean),
                    "delta_vs_k03_same_fold": float(clean_mean - k03_mean),
                    "schedule_scenario_means": schedule_scenario,
                    "mean_schedule_stress_c_index": (
                        float(np.mean(list(schedule_scenario.values()))) if schedule_scenario is not None else None
                    ),
                    "fold_c_indices": [
                        {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "c_index": float(clean_vals[k])}
                        for k in keys
                    ],
                    "fit_runtime_seconds_total_repeat_2027": float(
                        sum(float(checkpoints[cid][k]["clean_result"].get("fit_runtime_seconds", 0.0)) for k in keys)
                    ),
                    "support_filter_dropped_columns_union": sorted(
                        {
                            c
                            for k in keys
                            for c in checkpoints[cid][k]["clean_result"].get("support_filter_dropped_columns", {})
                        }
                    ),
                }
            )
        candidate_results[cid] = entry
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c4_local_fit"]
    all_new_complete = bool(
        new_ids and all(candidate_results[cid]["all_5_folds_complete"] for cid in new_ids) and not failures
    )
    mr = config["stage_b_screening"]["matched_rule"]
    clean_improve = float(mr["min_clean_improvement"])
    sched_improve = float(mr["min_schedule_stress_mean_improvement"])
    max_degrade = float(mr["max_clean_degradation_for_schedule_route"])
    matched_results: dict[str, Any] = {}
    qualifying_pairs = []
    for pair in config["matched_representation_pairs"]:
        pid = str(pair["pair_id"])
        h = str(pair["harmonized_candidate"])
        l = str(pair["legacy_candidate"])
        hr, lr = candidate_results.get(h, {}), candidate_results.get(l, {})
        rec: dict[str, Any] = {
            "pair_id": pid,
            "representation_family": str(pair["representation_family"]),
            "model_kind": str(pair["model_kind"]),
            "harmonized_candidate": h,
            "legacy_candidate": l,
            "both_complete": bool(hr.get("all_5_folds_complete") and lr.get("all_5_folds_complete")),
            "thresholds": {
                "min_clean_improvement": clean_improve,
                "min_schedule_stress_mean_improvement": sched_improve,
                "max_clean_degradation_for_schedule_route": max_degrade,
            },
        }
        if rec["both_complete"]:
            clean_delta = float(hr["clean_mean_c_index"] - lr["clean_mean_c_index"])
            scenario_deltas = {}
            for sid in EXPECTED_SCHEDULE_IDS:
                hv = float(hr["schedule_scenario_means"][sid])
                lv = float(lr["schedule_scenario_means"][sid])
                scenario_deltas[sid] = {"harmonized": hv, "legacy": lv, "delta_harmonized_minus_legacy": float(hv - lv)}
            mean_sched_delta = float(
                np.mean([v["delta_harmonized_minus_legacy"] for v in scenario_deltas.values()])
            )
            route_clean = bool(clean_delta >= clean_improve)
            route_schedule = bool(mean_sched_delta >= sched_improve and clean_delta >= -max_degrade)
            rec.update(
                {
                    "harmonized_clean_mean": float(hr["clean_mean_c_index"]),
                    "legacy_clean_mean": float(lr["clean_mean_c_index"]),
                    "clean_delta_harmonized_minus_legacy": clean_delta,
                    "schedule_scenario_deltas": scenario_deltas,
                    "mean_schedule_stress_delta_harmonized_minus_legacy": mean_sched_delta,
                    "route_clean_improvement": route_clean,
                    "route_schedule_improvement": route_schedule,
                    "qualifies": bool(route_clean or route_schedule),
                }
            )
            if rec["qualifies"]:
                qualifying_pairs.append(pid)
        matched_results[pid] = rec
    supplementary_results: dict[str, Any] = {}
    for pair in config["supplementary_representation_pairs"]:
        pid = str(pair["pair_id"])
        a = str(pair["left_candidate"])
        b = str(pair["right_candidate"])
        ar, br = candidate_results.get(a, {}), candidate_results.get(b, {})
        rec = {"pair_id": pid, "left_candidate": a, "right_candidate": b, "both_complete": bool(ar.get("all_5_folds_complete") and br.get("all_5_folds_complete"))}
        if rec["both_complete"]:
            rec["clean_delta_left_minus_right"] = float(ar["clean_mean_c_index"] - br["clean_mean_c_index"])
            rec["mean_schedule_stress_delta_left_minus_right"] = float(
                ar["mean_schedule_stress_c_index"] - br["mean_schedule_stress_c_index"]
            )
        supplementary_results[pid] = rec
    complete_ids_b = [cid for cid in specs if candidate_results[cid]["all_5_folds_complete"]]
    stage_b_comp = _complementarity_subset(
        complete_ids=complete_ids_b,
        checkpoints=checkpoints,
        keys=keys,
        primary_reference=K03_REF,
        dev_target_lookup=context["dev_target_lookup"],
    )
    stage_a_ok = bool(stage_a_verification.get("status") == "PASS")
    refs_ok = bool(reference_provenance.get("all_reference_metrics_match_expected") is True)
    parity_ok = bool(representation_parity.get("all_passed") is True)
    proceed = bool(
        stage_a_ok and refs_ok and parity_ok and all_new_complete and not failures and bool(qualifying_pairs)
    )
    return {
        "schema_version": "m8c4-stage-b-screening-v1",
        "date": REPORT_DATE,
        "stage": "stage_b_exploratory_screening_only",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "repeat_seed": repeat_seed,
            "outer_folds": list(config["stage_b_screening"]["outer_folds"]),
            "development_partition_only": True,
            "confirmation_partition_accessed": False,
            "hidden_test_data_accessed": False,
            "official_combined_score_claim": False,
        },
        "stage_a_verification": dict(stage_a_verification),
        "reference_provenance": dict(reference_provenance),
        "representation_parity": dict(representation_parity),
        "k03_same_fold_reference_c_index": k03_mean,
        "expected_k03_same_fold_reference_c_index": expected_k03,
        "stage_b_thresholds": dict(mr),
        "candidate_results": candidate_results,
        "matched_representation_comparisons": matched_results,
        "supplementary_representation_comparisons": supplementary_results,
        "qualifying_matched_pairs": sorted(qualifying_pairs),
        "failures": dict(failures),
        "all_new_candidates_complete_5_folds": all_new_complete,
        "stage_a_reference_parity_checks_passed": bool(stage_a_ok and refs_ok and parity_ok),
        "proceed_to_stage_c": proceed,
        "proceed_rule": dict(config["stage_b_screening"]),
        "complementarity_repeat_2027": stage_b_comp,
        "notes": [
            "Stage B is exploratory screening on repeat-2027 folds only; no outer-validation tuning was performed.",
            "Locked progression rule: any matched harmonized-vs-legacy pair with same model kind passes if clean delta >= +0.003 OR (mean schedule-stress delta >= +0.005 AND clean degradation <= 0.003).",
            "Clean-fitted preprocessors/models are reused unchanged for schedule stresses; stresses only select/remove existing validation observations and never alter outcomes.",
            "If proceed_to_stage_c is false, stop and report negative evidence without expanding search.",
        ],
    }


def _validate_m8c4_checkpoints(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[tuple[int, int], dict[str, Any]]:
    contract = context["contract"]
    fold_meta = _validate_all_checkpoints(
        config=config,
        specs=specs,  # type: ignore[arg-type]
        context=context,
        complete_ids=complete_ids,
        checkpoints=checkpoints,
    )
    schedule_ids = list(EXPECTED_SCHEDULE_IDS)
    for cid in complete_ids:
        if set(checkpoints[cid]) != set(contract.expected_folds):
            raise M8C4ExperimentError(f"{cid}: incomplete Stage C checkpoint set")
        is_new_candidate = specs[cid].source == "m8c4_local_fit"
        for key in sorted(contract.expected_folds):
            payload = checkpoints[cid][key]
            if is_new_candidate:
                if set(payload.get("schedule_results", {})) != set(schedule_ids) or set(payload.get("schedule_predictions", {})) != set(schedule_ids):
                    raise M8C4ExperimentError(f"{cid}: schedule scenario coverage mismatch {key}")
                for sid in schedule_ids:
                    sr = payload["schedule_results"][sid]
                    smap = _aligned_prediction_map(payload["schedule_predictions"][sid])
                    if set(smap) != set(fold_meta[key]["val_ids"]):
                        raise M8C4ExperimentError(f"{cid}/{sid}: schedule prediction ID mismatch {key}")
                    if not bool(np.isfinite(np.asarray(list(smap.values()), dtype=float)).all()):
                        raise M8C4ExperimentError(f"{cid}/{sid}: non-finite schedule prediction {key}")
                    if (
                        sr.get("outcomes_unchanged") is not True
                        or sr.get("preprocessing_refit_on_stress") is not False
                        or sr.get("clean_fitted_pipeline_reused") is not True
                        or sr.get("selection_or_removal_of_existing_observations_only") is not True
                        or sr.get("no_observation_time_shifted") is not True
                        or sr.get("no_measurement_invented") is not True
                    ):
                        raise M8C4ExperimentError(f"{cid}/{sid}: schedule guardrail violation {key}")
                cr = payload["clean_result"]
                if not isinstance(cr.get("support_filter"), Mapping):
                    raise M8C4ExperimentError(f"{cid}: missing support filter metadata {key}")
                if int(cr.get("support_filtered_raw_feature_count", 0)) <= 0:
                    raise M8C4ExperimentError(f"{cid}: support filter removed all raw features {key}")
    return fold_meta


def _build_model_summaries_m8c4(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
) -> dict[str, Any]:
    ordered_keys = sorted(contract.expected_folds)
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    schedule_ids = list(EXPECTED_SCHEDULE_IDS)
    summaries: dict[str, Any] = {}
    for cid in complete_ids:
        spec = specs[cid]
        payloads = [checkpoints[cid][k] for k in ordered_keys]
        clean_results = [p["clean_result"] for p in payloads]
        summary = _aggregate_primary_from_repeats(_convert_results_to_repeats(clean_results))
        encoded_counts = [int(r.get("encoded_feature_count", -1)) for r in clean_results]
        raw_counts = [int(r.get("raw_feature_count", -1)) for r in clean_results]
        support_counts = [int(r.get("support_filtered_raw_feature_count", -1)) for r in clean_results]
        scenario_means = {}
        for sid in scenarios:
            per_repeat = []
            for seed in (2027, 2028, 2029):
                vals = [float(checkpoints[cid][k]["scenario_results"][sid]["c_index"]) for k in ordered_keys if k[0] == seed]
                per_repeat.append(float(np.mean(vals)))
            scenario_means[sid] = float(np.mean(per_repeat))
        worst_sid = min(scenario_means, key=lambda s: (scenario_means[s], s))
        clean_primary = float(summary["primary_mean_outer_fold_c_index"])
        clean_2027 = float(np.mean([checkpoints[cid][k]["clean_result"]["c_index"] for k in ordered_keys if k[0] == 2027]))
        has_schedule = all("schedule_results" in checkpoints[cid][k] for k in ordered_keys)
        schedule_means: dict[str, float] | None = {}
        worst_sched_sid: str | None = None
        if has_schedule:
            for sid in schedule_ids:
                per_repeat = []
                for seed in (2027, 2028, 2029):
                    vals = [float(checkpoints[cid][k]["schedule_results"][sid]["c_index"]) for k in ordered_keys if k[0] == seed]
                    per_repeat.append(float(np.mean(vals)))
                schedule_means[sid] = float(np.mean(per_repeat))
            worst_sched_sid = min(schedule_means, key=lambda s: (schedule_means[s], s))
        else:
            schedule_means = None
        fit_runtimes = [float(r.get("fit_runtime_seconds", 0.0)) for r in clean_results]
        robust_runtimes = [float(p.get("robustness_runtime_seconds", 0.0)) for p in payloads]
        schedule_runtimes = [float(p.get("schedule_runtime_seconds", 0.0)) for p in payloads]
        compact_folds = []
        for key, payload in zip(ordered_keys, payloads):
            r = payload["clean_result"]
            diag = r.get("model_diagnostics", {}) if isinstance(r.get("model_diagnostics"), Mapping) else {}
            compact_folds.append(
                {
                    **{
                        k: v
                        for k, v in r.items()
                        if k not in {
                            "model_diagnostics", "preprocessing_manifest", "support_filter",
                        }
                    },
                    "model_diagnostics_compact": _fitted_diagnostics_compact(diag),
                    "schedule_fold_c_indices": (
                        {sid: float(payload["schedule_results"][sid]["c_index"]) for sid in schedule_ids}
                        if "schedule_results" in payload else None
                    ),
                    "schedule_predictions_identical_to_clean_count": (
                        int(sum(1 for sid in schedule_ids if payload["schedule_results"][sid]["predictions_identical_to_clean"]))
                        if "schedule_results" in payload else None
                    ),
                    "preprocessing_encoded_feature_count": r.get("encoded_feature_count"),
                }
            )
        support_dropped_union = sorted(
            {c for r in clean_results for c in (r.get("support_filter_dropped_columns") or {})}
        )
        summaries[cid] = {
            "model_id": cid,
            "name": spec.description,
            "stage": spec.stage,
            "role": spec.role,
            "family": spec.family,
            "model_kind": spec.model_kind,
            "representation_id": spec.representation_id,
            "representation_kind": (
                str(config["representations"][str(spec.representation_id)]["kind"])
                if spec.representation_id in config["representations"]
                else None
            ),
            "model_config_id": spec.model_config_id,
            "source": spec.source,
            "raw_feature_count_min": min(raw_counts),
            "raw_feature_count_max": max(raw_counts),
            "support_filtered_raw_feature_count_min": min(support_counts),
            "support_filtered_raw_feature_count_max": max(support_counts),
            "support_filter_dropped_columns_union": support_dropped_union,
            "encoded_feature_count_min": min(encoded_counts),
            "encoded_feature_count_max": max(encoded_counts),
            "summary": summary,
            "same_fold_2027_c_index": clean_2027,
            "scenario_means": scenario_means,
            "worst_stress_scenario": worst_sid,
            "worst_stressed_primary": float(scenario_means[worst_sid]),
            "mean_stressed_primary": float(np.mean(list(scenario_means.values()))),
            "mean_stressed_delta": float(np.mean([scenario_means[s] - clean_primary for s in scenarios])),
            "schedule_scenario_means": schedule_means,
            "worst_schedule_scenario": worst_sched_sid,
            "worst_schedule_stressed_primary": (
                float(schedule_means[worst_sched_sid]) if schedule_means is not None and worst_sched_sid is not None else None
            ),
            "mean_schedule_stressed_primary": (
                float(np.mean(list(schedule_means.values()))) if schedule_means is not None else None
            ),
            "mean_schedule_delta_vs_clean": (
                float(np.mean([schedule_means[s] - clean_primary for s in schedule_ids]))
                if schedule_means is not None else None
            ),
            "fold_results": compact_folds,
            "fit_runtime_seconds_total": float(sum(fit_runtimes)),
            "fit_runtime_seconds_median": float(np.median(fit_runtimes)),
            "fit_runtime_seconds_max": float(max(fit_runtimes)),
            "robustness_runtime_seconds_total": float(sum(robust_runtimes)),
            "schedule_runtime_seconds_total": (
                float(sum(schedule_runtimes)) if has_schedule else None
            ),
            "all_folds_complete": True,
            "all_folds_finite_predictions": True,
            "all_folds_valid_fit_status": True,
        }
    return summaries


def _build_paired_comparisons_m8c4(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
) -> dict[str, Any]:
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    new_ids = [cid for cid in complete_ids if specs[cid].source == "m8c4_local_fit"]
    comparisons: list[tuple[str, str]] = []
    for cid in complete_ids:
        if cid != K03_REF and K03_REF in complete_ids:
            comparisons.append((cid, K03_REF))
    for cid in new_ids:
        for ref in refs:
            if ref != K03_REF and ref in complete_ids:
                comparisons.append((cid, ref))
    for pair in config["matched_representation_pairs"]:
        h, l = str(pair["harmonized_candidate"]), str(pair["legacy_candidate"])
        if h in complete_ids and l in complete_ids:
            comparisons.append((h, l))
    for pair in config["supplementary_representation_pairs"]:
        a, b = str(pair["left_candidate"]), str(pair["right_candidate"])
        if a in complete_ids and b in complete_ids:
            comparisons.append((a, b))
    comparisons = list(dict.fromkeys(comparisons))
    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"]) for cid in complete_ids
    }
    paired_fold_lookup = {}
    for cid, ref in comparisons:
        cand_rep = _convert_results_to_repeats(
            [checkpoints[cid][k]["clean_result"] for k in sorted(contract.expected_folds)]
        )
        ref_rep = _convert_results_to_repeats(
            [checkpoints[ref][k]["clean_result"] for k in sorted(contract.expected_folds)]
        )
        paired_fold_lookup[(cid, ref)] = paired_fold_deltas(cand_rep, ref_rep)
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    labeled = bundle.labeled.set_index("USUBJID").loc[list(dev_ids)]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model = {}
            for cid in complete_ids:
                pmap = _aligned_prediction_map(checkpoints[cid][key]["clean_predictions"])
                if set(pmap) != set(val_ids):
                    raise M8C4ExperimentError("OOF prediction ID set mismatch during bootstrap")
                preds_by_model[cid] = [pmap[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "validation_ids": val_ids,
                    "event": np.asarray([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.asarray([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    bootstrap = paired_patient_bootstrap(
        development_ids=list(dev_ids),
        event=np.asarray([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    boot_lookup = {(str(c["candidate"]), str(c["champion"])): c for c in bootstrap["comparisons"]}
    records = []
    for cid, ref in comparisons:
        if (cid, ref) not in boot_lookup:
            raise M8C4ExperimentError(f"Missing bootstrap comparison {cid} vs {ref}")
        records.append(
            {
                "candidate": cid,
                "champion": ref,
                "paired_fold_deltas": paired_fold_lookup[(cid, ref)],
                "bootstrap": boot_lookup[(cid, ref)],
            }
        )
    return {
        "schema_version": "m8c4-paired-comparisons-v1",
        "date": REPORT_DATE,
        "reference_models": refs,
        "primary_reference": config["bootstrap"]["primary_reference"],
        "matched_representation_pairs": [dict(x) for x in config["matched_representation_pairs"]],
        "supplementary_representation_pairs": [dict(x) for x in config["supplementary_representation_pairs"]],
        "comparisons": records,
        "bootstrap_protocol": {
            "method": bootstrap["method"],
            "resampling_unit": bootstrap["resampling_unit"],
            "stratification": bootstrap["stratification"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "paired_candidate_champion_resamples": bootstrap["paired_candidate_champion_resamples"],
            "common_weights_across_models_and_repeats": bootstrap["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "limitations": bootstrap["limitations"],
    }


def _build_schedule_robustness_payload_m8c4(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    schedule_coverage_diagnostics: Mapping[str, Any],
    config_sha: str,
    experiment_fingerprint: str,
    stage_b_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    contract = context["contract"]
    ordered_keys = sorted(contract.expected_folds)
    schedule_ids = list(EXPECTED_SCHEDULE_IDS)
    candidates: dict[str, Any] = {}
    clean_primary_by_id: dict[str, float] = {}
    scenario_primary: dict[str, dict[str, float]] = {}
    for cid in complete_ids:
        clean_vals = {k: float(checkpoints[cid][k]["clean_result"]["c_index"]) for k in ordered_keys}
        clean_primary = _repeated_primary_from_key_values(clean_vals, ordered_keys)
        clean_primary_by_id[cid] = clean_primary
        has_schedule = all("schedule_results" in checkpoints[cid][k] for k in ordered_keys)
        if not has_schedule:
            candidates[cid] = {
                "candidate_id": cid,
                "role": specs[cid].role,
                "model_kind": specs[cid].model_kind,
                "representation_id": specs[cid].representation_id,
                "clean_primary_c_index": float(clean_primary),
                "schedule_scenarios": None,
                "mean_schedule_stress_c_index": None,
                "mean_schedule_stress_delta_vs_clean": None,
                "worst_schedule_scenario": None,
                "worst_schedule_stress_c_index": None,
                "worst_schedule_stress_delta_vs_clean": None,
                "schedule_evaluation_note": "Fixed accepted reference checkpoints contain clean and 13-scenario robustness predictions only; schedule stresses were not refit for fixed references.",
            }
            scenario_primary[cid] = {}
            continue
        scenario_out = {}
        scenario_primary[cid] = {}
        for sid in schedule_ids:
            vals = {k: float(checkpoints[cid][k]["schedule_results"][sid]["c_index"]) for k in ordered_keys}
            primary = _repeated_primary_from_key_values(vals, ordered_keys)
            scenario_primary[cid][sid] = primary
            fold_deltas = {
                k: float(checkpoints[cid][k]["schedule_results"][sid]["c_index"] - checkpoints[cid][k]["clean_result"]["c_index"])
                for k in ordered_keys
            }
            scenario_out[sid] = {
                "scenario_id": sid,
                "primary_mean_outer_fold_c_index": float(primary),
                "delta_vs_clean_primary": float(primary - clean_primary),
                "mean_same_fold_delta_vs_clean": _repeated_primary_from_key_values(fold_deltas, ordered_keys),
                "predictions_identical_to_clean_fold_count": int(
                    sum(1 for k in ordered_keys if checkpoints[cid][k]["schedule_results"][sid]["predictions_identical_to_clean"])
                ),
                "mean_nonmissing_fraction_selected_raw": float(
                    np.mean([float(checkpoints[cid][k]["schedule_results"][sid]["nonmissing_fraction_mean_selected_raw"]) for k in ordered_keys])
                ),
                "min_feature_nonmissing_fraction_selected_raw": float(
                    min(float(checkpoints[cid][k]["schedule_results"][sid]["nonmissing_fraction_min_selected_raw"]) for k in ordered_keys)
                ),
            }
        worst_sid = min(schedule_ids, key=lambda s: (scenario_primary[cid][s], s))
        candidates[cid] = {
            "candidate_id": cid,
            "role": specs[cid].role,
            "model_kind": specs[cid].model_kind,
            "representation_id": specs[cid].representation_id,
            "clean_primary_c_index": float(clean_primary),
            "schedule_scenarios": scenario_out,
            "mean_schedule_stress_c_index": float(np.mean(list(scenario_primary[cid].values()))),
            "mean_schedule_stress_delta_vs_clean": float(
                np.mean([scenario_out[s]["primary_mean_outer_fold_c_index"] for s in schedule_ids]) - clean_primary
            ),
            "worst_schedule_scenario": worst_sid,
            "worst_schedule_stress_c_index": float(scenario_primary[cid][worst_sid]),
            "worst_schedule_stress_delta_vs_clean": float(scenario_primary[cid][worst_sid] - clean_primary),
        }
    matched_comparisons = {}
    for pair in config["matched_representation_pairs"]:
        pid = str(pair["pair_id"])
        h, l = str(pair["harmonized_candidate"]), str(pair["legacy_candidate"])
        if h not in complete_ids or l not in complete_ids:
            continue
        scenario_deltas = {}
        for sid in schedule_ids:
            hv = scenario_primary[h][sid]
            lv = scenario_primary[l][sid]
            scenario_deltas[sid] = {
                "harmonized_c_index": float(hv),
                "legacy_c_index": float(lv),
                "delta_harmonized_minus_legacy": float(hv - lv),
            }
        mean_delta = float(np.mean([v["delta_harmonized_minus_legacy"] for v in scenario_deltas.values()]))
        matched_comparisons[pid] = {
            "pair_id": pid,
            "representation_family": str(pair["representation_family"]),
            "model_kind": str(pair["model_kind"]),
            "harmonized_candidate": h,
            "legacy_candidate": l,
            "clean_delta_harmonized_minus_legacy": float(clean_primary_by_id[h] - clean_primary_by_id[l]),
            "mean_schedule_stress_delta_harmonized_minus_legacy": mean_delta,
            "worst_schedule_stress_delta_harmonized_minus_legacy": float(
                min(v["delta_harmonized_minus_legacy"] for v in scenario_deltas.values())
            ),
            "scenario_deltas": scenario_deltas,
        }
    supplementary_comparisons = {}
    for pair in config["supplementary_representation_pairs"]:
        pid = str(pair["pair_id"])
        a, b = str(pair["left_candidate"]), str(pair["right_candidate"])
        if a not in complete_ids or b not in complete_ids:
            continue
        scenario_deltas = {
            sid: float(scenario_primary[a][sid] - scenario_primary[b][sid]) for sid in schedule_ids
        }
        supplementary_comparisons[pid] = {
            "pair_id": pid,
            "left_candidate": a,
            "right_candidate": b,
            "clean_delta_left_minus_right": float(clean_primary_by_id[a] - clean_primary_by_id[b]),
            "mean_schedule_stress_delta_left_minus_right": float(np.mean(list(scenario_deltas.values()))),
            "scenario_deltas": scenario_deltas,
        }
    k03_comparisons = {}
    k03_sched_available = bool(K03_REF in complete_ids and scenario_primary.get(K03_REF))
    if k03_sched_available:
        for cid in complete_ids:
            if cid == K03_REF or not scenario_primary.get(cid):
                continue
            scenario_deltas = {
                sid: float(scenario_primary[cid][sid] - scenario_primary[K03_REF][sid]) for sid in schedule_ids
            }
            k03_comparisons[cid] = {
                "candidate_id": cid,
                "reference_id": K03_REF,
                "clean_delta_vs_k03": float(clean_primary_by_id[cid] - clean_primary_by_id[K03_REF]),
                "mean_schedule_stress_delta_vs_k03": float(np.mean(list(scenario_deltas.values()))),
                "worst_schedule_stress_delta_vs_k03": float(min(scenario_deltas.values())),
                "scenario_deltas": scenario_deltas,
            }
    schedule_defs = [dict(s) for s in config["schedule_stress"]["scenarios"]]
    return {
        "schema_version": "m8c4-schedule-robustness-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.4",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "development_partition_only": True,
            "development_partition_patients": len(context["dev_ids"]),
            "confirmation_partition_accessed": False,
            "hidden_test_data_accessed": False,
            "clean_fitted_pipeline_reused_validation_only": True,
            "stresses_selection_or_removal_of_existing_observations_only": True,
            "no_observation_time_shifted_or_measurement_invented": True,
            "outcomes_unchanged": True,
            "stress_results_are_hypothetical_registry_sensitivity_not_trial_reconstruction": True,
        },
        "scenario_definitions": schedule_defs,
        "rules": list(config["schedule_stress"]["rules"]),
        "coverage_changes_and_feature_availability": dict(schedule_coverage_diagnostics),
        "candidates": candidates,
        "matched_representation_schedule_comparisons": matched_comparisons,
        "supplementary_representation_schedule_comparisons": supplementary_comparisons,
        "schedule_comparisons_vs_k03": k03_comparisons,
        "limitations": [
            "Assessment-schedule stress cases are explicitly hypothetical deterministic selection/removal of existing observations; they do not reproduce hidden clinical-trial assessment schedules.",
            "No observation is moved to a fictitious day, no measurement is invented and progression outcomes/main covariates are never altered.",
            "Clean-fitted preprocessing and models are reused unchanged; stressed validation outcomes never enter fitting or selection.",
            "Schedule-stress C-indices are registry sensitivity analyses, not official combined or trial scores.",
            "Repeated outer folds are dependent; no pooled global OOF C-index is computed.",
        ],
    }


def _build_candidate_comparison_rows_m8c4(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C4CandidateSpec],
    complete_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    def _mean_domain_metric(cid: str) -> float | None:
        vals = []
        within = pseudo_domain_payload.get("within_domain_oof", {})
        for _dom, block in within.get("model_metrics", {}).get(cid, {}).items():
            v = block.get("mean_of_available_repeat_domain_c_indices")
            if block.get("metric_status") == "eligible_within_domain_registry_diagnostic" and v is not None:
                vals.append(float(v))
        return float(np.mean(vals)) if vals else None

    paired = {(str(c["candidate"]), str(c["champion"])): c for c in paired_payload.get("comparisons", [])}
    harm_to_legacy = {
        str(p["harmonized_candidate"]): str(p["legacy_candidate"]) for p in config["matched_representation_pairs"]
    }
    legacy_to_harm = {v: k for k, v in harm_to_legacy.items()}
    schedule_matched = schedule_payload["matched_representation_schedule_comparisons"]
    # Map pair id by harmonized candidate for lookup.
    pair_id_by_harm = {str(p["harmonized_candidate"]): str(p["pair_id"]) for p in config["matched_representation_pairs"]}
    schedule_k03 = schedule_payload["schedule_comparisons_vs_k03"]
    comp = complementarity_payload["by_candidate"]
    k03_clean = float(model_summaries[K03_REF]["summary"]["primary_mean_outer_fold_c_index"])
    k03_dom = _mean_domain_metric(K03_REF)
    rows = []
    for cid in complete_ids:
        ms = model_summaries[cid]
        spec = specs[cid]
        sumry = ms["summary"]
        clean = float(sumry["primary_mean_outer_fold_c_index"])
        rob = robustness_payload["stress_by_model"][cid]
        sc = schedule_payload["candidates"].get(cid, {})
        row = {
            "candidate_id": cid,
            "role": ms["role"],
            "family": ms["family"],
            "model_kind": ms["model_kind"],
            "representation_id": ms.get("representation_id"),
            "representation_kind": ms.get("representation_kind"),
            "model_config_id": ms.get("model_config_id"),
            "matched_legacy_comparator": harm_to_legacy.get(cid),
            "matched_harmonized_comparator": legacy_to_harm.get(cid),
            "clean_primary_mean_outer_fold_c_index": clean,
            "same_fold_2027_c_index": float(ms["same_fold_2027_c_index"]),
            "pair_count_weighted_within_fold_c_index": float(sumry["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(sumry["fold_sd_ddof1"]),
            "fold_min": float(sumry["fold_min_c_index"]),
            "fold_max": float(sumry["fold_max_c_index"]),
            "worst_stress_scenario": rob["worst_stress_scenario"],
            "worst_stressed_c_index": float(rob["worst_stress_primary"]),
            "worst_stress_delta": float(rob["worst_stress_delta"]),
            "worst_degradation_scenario": rob["worst_degradation_scenario"],
            "worst_degradation_delta": float(rob["worst_degradation_delta"]),
            "mean_stressed_c_index": float(rob["mean_stressed_primary"]),
            "mean_stressed_delta": float(rob["mean_stressed_delta"]),
            "mean_schedule_stress_c_index": sc.get("mean_schedule_stress_c_index"),
            "mean_schedule_stress_delta_vs_clean": sc.get("mean_schedule_stress_delta_vs_clean"),
            "worst_schedule_scenario": sc.get("worst_schedule_scenario"),
            "worst_schedule_stress_c_index": sc.get("worst_schedule_stress_c_index"),
            "worst_schedule_stress_delta_vs_clean": sc.get("worst_schedule_stress_delta_vs_clean"),
            "mean_eligible_within_domain_c_index": _mean_domain_metric(cid),
            "delta_within_domain_vs_k03": (
                float(_mean_domain_metric(cid) - k03_dom)
                if _mean_domain_metric(cid) is not None and k03_dom is not None
                else None
            ),
            "mean_within_fold_spearman_vs_k03": comp[cid]["mean_within_fold_spearman_vs_reference"],
            "mean_rank_disagreement_vs_k03": comp[cid]["mean_rank_disagreement_vs_reference"],
            "mean_normalized_rank_difference_vs_k03": comp[cid]["mean_normalized_rank_difference_vs_reference"],
            "k03_disagreement_pairs": comp[cid]["total_disagreement_pairs"],
            "candidate_concordance_on_k03_disagreement_pairs": comp[cid]["candidate_concordance_on_reference_disagreement_pairs"],
            "k03_concordance_on_disagreement_pairs": comp[cid]["reference_concordance_on_disagreement_pairs"],
            "fit_runtime_seconds_total": float(ms.get("fit_runtime_seconds_total", 0.0)),
            "fit_runtime_seconds_median": float(ms.get("fit_runtime_seconds_median", 0.0)),
            "fit_runtime_seconds_max": float(ms.get("fit_runtime_seconds_max", 0.0)),
            "robustness_runtime_seconds_total": float(ms.get("robustness_runtime_seconds_total") or 0.0),
            "schedule_runtime_seconds_total": ms.get("schedule_runtime_seconds_total"),
        }
        if cid == K03_REF:
            row.update(
                {
                    "delta_vs_k03_clean_primary": 0.0,
                    "ci95_low_vs_k03": None,
                    "ci95_high_vs_k03": None,
                    "bootstrap_probability_delta_gt_zero_vs_k03": None,
                    "bootstrap_valid_replicates_vs_k03": None,
                    "schedule_mean_delta_vs_k03": 0.0,
                    "schedule_worst_delta_vs_k03": 0.0,
                }
            )
        else:
            pc = paired.get((cid, K03_REF))
            if pc is not None:
                b = pc["bootstrap"]
                row["delta_vs_k03_clean_primary"] = float(b["observed_primary_delta"])
                row["ci95_low_vs_k03"] = float(b["bootstrap_delta_ci_95_low"])
                row["ci95_high_vs_k03"] = float(b["bootstrap_delta_ci_95_high"])
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = float(b["bootstrap_probability_delta_gt_zero"])
                row["bootstrap_valid_replicates_vs_k03"] = int(paired_payload["bootstrap_protocol"]["valid_replicates"])
            else:
                row["delta_vs_k03_clean_primary"] = float(clean - k03_clean)
                row["ci95_low_vs_k03"] = None
                row["ci95_high_vs_k03"] = None
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = None
                row["bootstrap_valid_replicates_vs_k03"] = None
            sk = schedule_k03.get(cid, {})
            row["schedule_mean_delta_vs_k03"] = sk.get("mean_schedule_stress_delta_vs_k03")
            row["schedule_worst_delta_vs_k03"] = sk.get("worst_schedule_stress_delta_vs_k03")
        matched_legacy = harm_to_legacy.get(cid)
        row["matched_legacy_clean_delta"] = None
        row["matched_legacy_ci95_low"] = None
        row["matched_legacy_ci95_high"] = None
        row["matched_legacy_bootstrap_probability_delta_gt_zero"] = None
        row["matched_legacy_schedule_mean_delta"] = None
        if matched_legacy is not None:
            pc = paired.get((cid, matched_legacy))
            if pc is not None:
                b = pc["bootstrap"]
                row["matched_legacy_clean_delta"] = float(b["observed_primary_delta"])
                row["matched_legacy_ci95_low"] = float(b["bootstrap_delta_ci_95_low"])
                row["matched_legacy_ci95_high"] = float(b["bootstrap_delta_ci_95_high"])
                row["matched_legacy_bootstrap_probability_delta_gt_zero"] = float(b["bootstrap_probability_delta_gt_zero"])
            pid = pair_id_by_harm.get(cid)
            sm = schedule_matched.get(str(pid), {}) if pid else {}
            row["matched_legacy_schedule_mean_delta"] = sm.get("mean_schedule_stress_delta_harmonized_minus_legacy")
        rows.append(row)
    return rows


def _build_pseudo_domain_payload_m8c4(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    config_sha: str,
    experiment_fingerprint: str,
) -> dict[str, Any]:
    pseudo_records, pseudo_masks, pseudo_missing = build_clinical_pseudo_domains(
        dev_sources=context["dev_sources"],
        config={"clinical_pseudo_domains": context["m8c_config"]["clinical_pseudo_domains"]},
    )
    within_oof = _within_domain_oof(
        config={
            "pseudo_domains": {
                "adequacy_rule": context["m8c_config"]["clinical_pseudo_domains"]["adequacy_rule"]
            }
        },
        complete_ids=complete_ids,
        checkpoints=checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_ids=context["dev_ids"],
        domain_records=pseudo_records,
        domain_masks=pseudo_masks,
        dev_target_lookup=context["dev_target_lookup"],
    )
    return {
        "schema_version": "m8c4-pseudo-domain-diagnostics-v1",
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "source": "reuses accepted M8C.1 clinical pseudo-domain definitions/masks on frozen development partition",
        "domain_support": [dict(x) for x in pseudo_records],
        "missing_exclusion_and_availability_notes": dict(pseudo_missing),
        "within_domain_oof": within_oof,
        "limitations": [
            "Clinical pseudo-domains are registry proxies and may not represent hidden clinical trial populations.",
            "Diagnostics are descriptive only and are never used for promotion, trial-score claims or model selection.",
        ],
    }


def assemble_m8c4_final_reports(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    refs: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    reference_provenance: Mapping[str, Any],
    representation_cache: Mapping[str, FeatureDataset],
    schedule_coverage_diagnostics: Mapping[str, Any],
    stage_a_verification: Mapping[str, Any],
    stage_b_payload: Mapping[str, Any],
    stage_c_fit: Mapping[str, Any],
    temporal_coverage_payload: Mapping[str, Any] | None = None,
    feature_manifest_payload: Mapping[str, Any] | None = None,
    reports_dir: str | Path,
    experiment_fingerprint: str,
    library_versions: Mapping[str, Any],
    process_start: float | None = None,
    observed_fresh_run: Mapping[str, Any] | None = None,
    test_summary: str | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    all_checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    failures: dict[str, Any] = dict(stage_c_fit.get("failures", {}))
    for cid in refs:
        all_checkpoints[cid] = {k: v for k, v in refs[cid].items()}
    for cid, cp in stage_c_fit.get("checkpoints", {}).items():
        all_checkpoints[cid] = dict(cp)
    complete_ids = [
        cid for cid in specs
        if cid not in failures and len(all_checkpoints.get(cid, {})) == len(context["contract"].expected_folds)
    ]
    missing = [cid for cid in specs if cid not in complete_ids]
    if missing:
        raise M8C4ExperimentError(f"M8C4 Stage C incomplete candidates: {missing}; failures={failures}")
    fold_meta = _validate_m8c4_checkpoints(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
    )
    representation_parity = verify_b_reference_parity(
        config=config,
        specs=specs,
        context=context,
        checkpoints=all_checkpoints,
        refs=refs,
    )
    model_summaries = _build_model_summaries_m8c4(
        config=config,
        specs=specs,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
    )
    paired_payload = _build_paired_comparisons_m8c4(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
        model_summaries=model_summaries,
        specs=specs,
    )
    robustness_config = {
        **config,
        "bootstrap": {**config["bootstrap"]},
        "robustness": config["robustness"],
    }
    robustness_core = _aggregate_robustness(
        config=robustness_config,
        specs=specs,  # type: ignore[arg-type]
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        fold_meta=fold_meta,
        model_summaries=model_summaries,
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
    )
    robustness_payload = {
        **robustness_core,
        "schema_version": "m8c4-robustness-results-v1",
        "milestone": "M8C.4",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "reference_models_for_paired_scenario_deltas": list(config["bootstrap"]["reference_models"]),
    }
    schedule_payload = _build_schedule_robustness_payload_m8c4(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        schedule_coverage_diagnostics=schedule_coverage_diagnostics,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
        stage_b_payload=stage_b_payload,
    )
    comp_core = compute_complementarity_m8c(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        dev_ids=context["dev_ids"],
        dev_target_lookup=context["dev_target_lookup"],
    )
    complementarity_payload = {
        **comp_core,
        "schema_version": "m8c4-complementarity-v1",
        "milestone": "M8C.4",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
    }
    pseudo_domain_payload = _build_pseudo_domain_payload_m8c4(
        config=config,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
    )
    comparison_rows = _build_candidate_comparison_rows_m8c4(
        config=config,
        specs=specs,
        complete_ids=complete_ids,
        model_summaries=model_summaries,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        complementarity_payload=complementarity_payload,
        pseudo_domain_payload=pseudo_domain_payload,
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    measured_fit_plus_stress_schedule = float(
        sum(
            float(model_summaries[cid].get("fit_runtime_seconds_total", 0.0))
            + float(model_summaries[cid].get("robustness_runtime_seconds_total", 0.0))
            + float(model_summaries[cid].get("schedule_runtime_seconds_total") or 0.0)
            for cid in complete_ids
            if specs[cid].source == "m8c4_local_fit"
        )
    )
    fresh_observed = dict(observed_fresh_run or {})
    cv_payload = {
        "schema_version": "m8c4-cv-results-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.4",
        "status": "COMPLETE_LOCALLY_AWAITING_ARCHITECT_REVIEW",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": "configs/m8c4_temporal_harmonization.json",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "frozen_m3_contract": {
            "manifest_path": context["contract"].manifest_path,
            "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
            "m3_configuration_sha256": context["contract"].configuration_file_sha256,
            "development_partition_patients": len(context["dev_ids"]),
            "confirmation_patients_untouched": len(context["confirmation_ids"]),
            "expected_outer_fold_count": len(context["contract"].expected_folds),
            "confirmation_partition_accessed": False,
            "test_data_accessed": False,
        },
        "owner_reported_external_evaluation": dict(config["owner_reported_external_evaluation"]),
        "library_versions": dict(library_versions),
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": complete_ids,
        "failed_candidates": failures,
        "folds_computed_stage_c_this_run": int(stage_c_fit.get("folds_computed", 0)),
        "folds_reused_stage_c_this_run": int(stage_c_fit.get("folds_reused", 0)),
        "fold_runtime_seconds_stage_c": float(stage_c_fit.get("fold_runtime_total", 0.0)),
        "stress_raw_cache_seconds_stage_c": float(stage_c_fit.get("stress_cache_seconds", 0.0)),
        "stage_a_verification": dict(stage_a_verification),
        "reference_provenance": dict(reference_provenance),
        "representation_parity": representation_parity,
        "stage_b_screening": {
            "summary_path": "reports/m8c4_stage_b_screening.json",
            "payload": dict(stage_b_payload),
        },
        "model_summaries": model_summaries,
        "paired_comparisons": paired_payload,
        "robustness": robustness_payload,
        "pseudo_domain_diagnostics": pseudo_domain_payload,
        "temporal_coverage_reference": "reports/m8c4_temporal_coverage.json",
        "feature_manifest_reference": "reports/m8c4_feature_manifest.json",
        "schedule_robustness_reference": "reports/m8c4_schedule_robustness.json",
        "complementarity_reference": "reports/m8c4_complementarity.json",
        "candidate_comparison_csv": "reports/m8c4_candidate_comparison.csv",
        "resources": {
            "wall_seconds": float(
                time.perf_counter() - (process_start if process_start is not None else time.perf_counter())
            ),
            "user_seconds": float(usage.ru_utime),
            "system_seconds": float(usage.ru_stime),
            "max_rss_kib": int(usage.ru_maxrss),
            "initial_fresh_campaign_wall_seconds_observed": fresh_observed.get("wall_seconds"),
            "initial_fresh_campaign_max_rss_kib_observed": fresh_observed.get("max_rss_kib"),
            "initial_fresh_campaign_user_seconds_observed": fresh_observed.get("user_seconds"),
            "initial_fresh_campaign_system_seconds_observed": fresh_observed.get("system_seconds"),
            "observed_fresh_run_note": fresh_observed.get("note"),
            "measured_m8c4_new_candidate_fit_plus_13_stress_plus_7_schedule_runtime_seconds_from_checkpoints": measured_fit_plus_stress_schedule,
            "stress_raw_cache_seconds": float(stage_c_fit.get("stress_cache_seconds", 0.0)),
            "local_process_only": True,
        },
        "integrity": {
            "raw_19_csv_files_preserved": True,
            "frozen_m3_development_confirmation_preserved": True,
            "m1_m8c3_evidence_preserved": True,
            "k01_k02_k03_configs_and_notebooks_preserved": True,
            "m8b_scientific_configuration_and_artifacts_preserved": True,
            "existing_m5_feature_semantics_preserved": True,
            "protected_artifact_hashes_verified": True,
            "confirmation_partition_accessed": False,
            "hidden_test_accessed": False,
            "synthetic_hidden_trial_patients_generated": False,
            "masked_code_mapping_performed": False,
            "transductive_pseudo_labeling_performed": False,
            "deployment_ensemble_weight_optimization_performed": False,
            "kaggle_notebook_generated": False,
            "gpu_campaign_executed": False,
            "submission_generated": False,
            "m9_advanced": False,
            "patient_level_checkpoints_committed": False,
            "patient_level_predictions_present_in_committed_reports": False,
            "no_observation_time_moved_or_measurement_invented_in_stresses": True,
        },
        "local_artifacts": {
            "ignored_root": str(stage_c_fit.get("store_root")),
            "patient_level_artifacts_committed": False,
        },
        "local_regression_test_summary": test_summary,
        "limitations": [
            "All evidence is registry development-partition research; hidden clinical-trial outcomes remain unavailable and no official combined competition score is claimed.",
            "M8C.4 is a bounded feature-representation experiment reusing locked K02 AFT and K03 XGBoost Cox configurations; no new architecture or hyperparameter expansion was performed.",
            "Temporal window selection uses existing observations closest to predeclared anchors; missing windows remain missing at extraction and imputation patterns may indirectly expose assessment availability.",
            "Schedule-stress cases are hypothetical deterministic selection/removal of existing observations, not empirical measurement-error estimates or reconstructions of hidden trial assessment schedules.",
            "Repeated outer folds are dependent; paired bootstrap frequencies are not posterior probabilities.",
            "Clinical pseudo-domain diagnostics are descriptive registry proxies, not trial-population performance.",
            "No Kaggle notebook, GPU execution, submission, confirmation-partition access, deployment weighting optimization or M9 advancement was performed.",
        ],
    }
    if write_reports:
        _atomic_write_json(reports_path / "m8c4_cv_results.json", cv_payload)
        _atomic_write_json(reports_path / "m8c4_schedule_robustness.json", schedule_payload)
        _atomic_write_json(reports_path / "m8c4_complementarity.json", complementarity_payload)
        if comparison_rows:
            fields = list(comparison_rows[0].keys())
            for r in comparison_rows:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            with (reports_path / "m8c4_candidate_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for row in comparison_rows:
                    writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        markdown = build_m8c4_markdown_report(
            config=config,
            config_sha=config_sha,
            specs=specs,
            context=context,
            cv_payload=cv_payload,
            schedule_payload=schedule_payload,
            complementarity_payload=complementarity_payload,
            robustness_payload=robustness_payload,
            pseudo_domain_payload=pseudo_domain_payload,
            comparison_rows=comparison_rows,
            stage_b_payload=stage_b_payload,
            representation_parity=representation_parity,
            test_summary=test_summary,
            coverage_payload=temporal_coverage_payload,
            feature_manifest_payload=feature_manifest_payload,
        )
        (reports_path / "M8C_4_temporal_harmonization.md").write_text(markdown + "\n", encoding="utf-8")
    return {
        "cv_payload": cv_payload,
        "schedule_payload": schedule_payload,
        "complementarity_payload": complementarity_payload,
        "robustness_payload": robustness_payload,
        "pseudo_domain_payload": pseudo_domain_payload,
        "comparison_rows": comparison_rows,
        "complete_ids": complete_ids,
        "representation_parity": representation_parity,
    }


def _fmt_num(value: Any, digits: int = 6, signed: bool = False) -> str:
    if value is None:
        return "NA"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(v):
        return "NA"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def build_m8c4_markdown_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8C4CandidateSpec],
    context: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, Any]],
    stage_b_payload: Mapping[str, Any],
    representation_parity: Mapping[str, Any],
    test_summary: str | None,
    coverage_payload: Mapping[str, Any] | None = None,
    feature_manifest_payload: Mapping[str, Any] | None = None,
) -> str:
    rows_by_id = {str(r["candidate_id"]): dict(r) for r in comparison_rows}
    ms = cv_payload["model_summaries"]
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c4_local_fit"]
    k03 = rows_by_id[K03_REF]
    k03_clean = float(ms[K03_REF]["summary"]["primary_mean_outer_fold_c_index"])
    ranked_new = sorted(new_ids, key=lambda c: -(rows_by_id[c]["clean_primary_mean_outer_fold_c_index"] or -1))
    best_new = ranked_new[0] if ranked_new else None
    lines: list[str] = []
    lines.append("# M8C.4 — Temporal Feature Harmonization and Schedule-Robust Survival Prediction")
    lines.append("")
    lines.append("- **Status:** COMPLETE locally; run on local isolated CPU environment; awaiting Architect review and Owner authorization.")
    lines.append(f"- **Starting accepted checkpoint:** `{config['starting_checkpoint']}`")
    lines.append(f"- **Date:** {REPORT_DATE}")
    lines.append(f"- **Locked configuration:** `configs/m8c4_temporal_harmonization.json` (SHA-256 `{config_sha}`)")
    lines.append(f"- **Experiment fingerprint:** `{cv_payload['experiment_fingerprint']}`")
    lines.append("- **Deployment champion:** K03 `ENS_K02_XGBCOX_RANK` remains unchanged; no candidate promoted and no M9/deployment weight optimization.")
    lines.append("- **Scope:** frozen 974-patient development partition only across 15 frozen M3 outer folds; 172-patient confirmation partition and hidden test data untouched.")
    lines.append("")
    lines.append("## 1. Objective and starting reference")
    lines.append("")
    lines.append(
        "Bounded feature-representation experiment testing whether clinically meaningful fixed-window temporally harmonized longitudinal features (ECOG, body weight, QoL; bounded secondary HR/BP) improve registry survival ranking and robustness to outcome-independent hypothetical assessment-schedule differences, using locked K02 XGBoost AFT and K03 XGBoost Cox component configurations with no architecture or hyperparameter search."
    )
    lines.append("")
    lines.append("K03 immutable reference: clean `0.649927529242`, same-fold 2027 `0.656512461210`, worst 13-scenario stress `0.642222758886`, mean stressed `0.647185483631`. Owner-reported public score `0.70` is supplementary external evidence only, never used for tuning.")
    lines.append("")
    lines.append("## 2. Outcome-independent temporal coverage and feature design")
    lines.append("")
    cov = coverage_payload or {}
    if cov:
        lines.append(
            f"Coverage audit on {cov['scope']['development_partition_patients']} development patients only (no outcomes used; synthetic test placeholders and confirmation partition excluded):"
        )
        lines.append("")
        lines.append("| Measurement | Baseline <=0 | Recent baseline [-28,0] | W28 [14,42] | W56 [43,69] | W84 [70,99] | Baseline & W84 | W28 & W56 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        meas = cov["measurements"]
        for key in (
            "ECOG.ECOG", "VS.WEIGHT", "VS.HRTRATE", "VS.SYSBP", "VS.DIABP",
            "QS1.SCORE1", "QS1.SCORE2", "QS1.SCORE3", "QS2.SCORE4", "QS2.SCORE5",
        ):
            if key not in meas:
                continue
            m = meas[key]
            w = m["windows"]
            lines.append(
                f"| {key} | {w['baseline']['valid_patient_count']} | {w['recent_baseline']['valid_patient_count']} | "
                f"{w['W28']['valid_patient_count']} | {w['W56']['valid_patient_count']} | {w['W84']['valid_patient_count']} | "
                f"{m['paired_baseline_to_window_patient_counts']['baseline_and_W84']} | {m['consecutive_windows_patient_counts']['W28_and_W56']} |"
            )
        lines.append("")
        lines.append(
            "ECOG/weight have substantial multi-window support; QoL W28/W56 baseline-paired coverage is only about 2–4 patients, so early-window QoL changes are not constructed. Late W84 QoL baseline levels/changes are supported."
        )
        lines.append("")
        lines.append("Planned 48 harmonized feature groups and expected representation dimensions:")
        lines.append("")
        lines.append("| Representation | Kind | Expected raw features | Groups / legacy blocks |")
        lines.append("|---|---|---:|---|")
        for rid, item in cov["expected_feature_dimensionality"].items():
            rcfg = config["representations"][rid]
            desc = ", ".join(rcfg.get("harmonized_groups", [])) if rcfg["kind"] == "harmonized" else ", ".join(rcfg.get("m5_blocks", []))
            lines.append(f"| {rid} | {item['kind']} | {item['expected_raw_feature_count']} | {desc} |")
        lines.append("")
        support = cov["planned_harmonized_feature_support_across_outer_training_partitions"]
        min_support = min(int(v["outer_training_nonmissing_min"]) for v in support.values())
        min_fold_pass = all(bool(v["passes_support_rule_all_folds"]) for v in support.values())
        lines.append(
            f"All 48 planned harmonized features pass the predeclared fold-local support rule (min outer-training nonmissing across folds = {min_support}; threshold 100; >=2 unique values): **{min_fold_pass}**."
        )
        lines.append("")
    lines.append(
        "Temporal harmonization rules: baseline = latest valid patient-day aggregate with day <=0; fixed windows W28 [14,42] anchor 28, W56 [43,69] anchor 56, W84 [70,99] anchor 84.5, each selecting the existing patient-day value closest to anchor with earlier-day tie-break; missing windows stay missing (no forward/backward fill/extrapolation); accepted same-day continuous median and ordinal conflict rules reused. Weight relative change uses baseline>0 finite endpoints; rate per 28 observed days uses actual endpoint separation >=14 days (observed normalized rate, not extrapolated measurement). QoL uses documented directions and only baseline/W84 levels and baseline-to-W84 changes (no higher-order trajectories/slopes)."
    )
    lines.append("")
    lines.append(
        "Acquisition-proxy restrictions: raw visit counts, visit days, window-availability indicators and recording-frequency features are not exposed in harmonized representations; non-baseline missingness indicators are not generated under clinical_value_focused preprocessing. Residual dependence remains possible through missingness/imputation patterns and is documented in the manifest."
    )
    lines.append("")
    lines.append("## 3. Stage A verification")
    lines.append("")
    sa = cv_payload["stage_a_verification"]
    lines.append(f"**Stage A status: {sa['status']}** (synthetic and development predictor-only checks; outcomes not used).")
    lines.append("")
    lines.append("| Check | Passed | Key detail |")
    lines.append("|---|---|---|")
    for name, block in sa["checks"].items():
        if name == "exact_temporal_boundaries_and_ties":
            detail = f"baseline {block['baseline_selected']}, W28 {block['w28_selected']}, W28 tie {block['w28_tie_selected_earlier']}, W84 tie {block['w84_tie_selected_earlier']}, missing returns NaN={block['missing_window_returns_nan']}"
        elif name == "no_post_day_99_access":
            detail = f"day100 rejected={block['day_100_rejected']}; max raw dev day={block['max_raw_longitudinal_day_in_development_sources']}"
        elif name == "baseline_followup_separation_missing_and_formulas":
            detail = f"formulas={block['synthetic_formulas_and_persistence_ok']}; missing={block['missing_windows_remain_nan_without_fill']}; duplicate/conflict={block['same_day_conflict_missing_and_continuous_median']}"
        elif name == "row_order_invariance_target_independence_and_acquisition_restriction":
            detail = f"row-order invariant={block['row_order_invariance_exact_equal']}; target independent={block['target_independence_under_altered_outcomes_exact_equal']}; harmonized features={block['harmonized_feature_count']}; suspicious names={len(block['raw_visit_count_day_or_window_indicator_features_exposed'])}"
        elif name == "fold_local_support_and_isolation":
            detail = f"selected={block['support_filter_selected']}; dropped={block['support_filter_dropped']}; protected row rejected={block['protected_row_rejected']}"
        elif name == "schedule_stress_reproducibility_and_selection_only":
            detail = f"{len(block['scenarios'])}/7 scenarios deterministic selection/removal-only with outcomes/main unchanged"
        elif name == "existing_m5_and_k03_artifact_preservation":
            detail = f"{len(block['artifacts'])} protected artifacts hash-verified unchanged"
        else:
            detail = "PASS"
        lines.append(f"| {name} | {block.get('passed')} | {detail} |")
    lines.append("")
    lines.append("Reference checkpoint reconstruction verified K01/K02/K03 expected local metrics exactly. Representation parity check on candidate B (clinical baseline + existing M5 ECOG) with locked K02 AFT and K03 XGBoost Cox parameters against accepted reference components:")
    lines.append("")
    lines.append("| Candidate B model | Reference | Folds | Max abs prediction diff | Max abs C-index diff | Passed |")
    lines.append("|---|---|---:|---:|---:|---|")
    for cid, block in representation_parity["checks"].items():
        lines.append(
            f"| {cid} | {block['reference_candidate']} | {block['fold_count']} | {block['prediction_max_abs_diff_vs_reference']:.3e} | {block['c_index_max_abs_diff_vs_reference']:.3e} | {block['passed']} |"
        )
    lines.append("")
    lines.append("## 4. Stage B exploratory screening (repeat 2027)")
    lines.append("")
    lines.append(
        f"K03 same-fold reference `{_fmt_num(stage_b_payload['k03_same_fold_reference_c_index'], 12)}`; all 20 new candidates complete 5/5 = {stage_b_payload['all_new_candidates_complete_5_folds']}; Stage A/reference/parity checks = {stage_b_payload['stage_a_reference_parity_checks_passed']}."
    )
    lines.append("")
    lines.append(
        "Locked practical progression rule: for any matched harmonized-vs-legacy pair (same model kind), pass if clean delta >= `+0.003` OR (mean schedule-stress delta over 7 scenarios >= `+0.005` AND clean degradation <= `0.003`)."
    )
    lines.append("")
    lines.append("**Stage B proceed_to_stage_c: " + str(stage_b_payload["proceed_to_stage_c"]) + "**. Qualifying matched pairs: " + str(stage_b_payload["qualifying_matched_pairs"]) + ".")
    lines.append("")
    lines.append("| Matched pair | Harmonized | Legacy | Clean delta | Mean schedule delta | Route clean | Route schedule | Qualifies |")
    lines.append("|---|---|---|---:|---:|---|---|---|")
    for pid, rec in stage_b_payload["matched_representation_comparisons"].items():
        lines.append(
            f"| {pid} | {rec['harmonized_candidate']} | {rec['legacy_candidate']} | "
            f"{_fmt_num(rec.get('clean_delta_harmonized_minus_legacy'), 6, True)} | "
            f"{_fmt_num(rec.get('mean_schedule_stress_delta_harmonized_minus_legacy'), 6, True)} | "
            f"{rec.get('route_clean_improvement', 'NA')} | {rec.get('route_schedule_improvement', 'NA')} | {rec.get('qualifies', 'NA')} |"
        )
    lines.append("")
    lines.append("Top new candidates by repeat-2027 clean mean:")
    lines.append("")
    lines.append("| Candidate | Clean 2027 | Delta vs K03 | Mean schedule stress |")
    lines.append("|---|---:|---:|---:|")
    b_ranked = sorted(
        new_ids,
        key=lambda c: -(stage_b_payload["candidate_results"].get(c, {}).get("clean_mean_c_index") or -1),
    )
    for cid in b_ranked[:8]:
        rec = stage_b_payload["candidate_results"].get(cid, {})
        lines.append(
            f"| {cid} | {_fmt_num(rec.get('clean_mean_c_index'), 6)} | {_fmt_num(rec.get('delta_vs_k03_same_fold'), 6, True)} | {_fmt_num(rec.get('mean_schedule_stress_c_index'), 6)} |"
        )
    lines.append("")
    if "complementarity_repeat_2027" in stage_b_payload:
        bc = stage_b_payload["complementarity_repeat_2027"]["by_candidate"]
        lines.append(
            "Repeat-2027 complementary ranking evidence vs K03 is in `reports/m8c4_stage_b_screening.json` (within-fold Spearman and K03-disagreement-pair concordance)."
        )
        lines.append("")
    lines.append("## 5. Stage C repeated validation (all 15 frozen folds)")
    lines.append("")
    lines.append(
        "All 23 predeclared candidates (3 fixed references + 20 new representation/model candidates) completed all 15 outer folds with finite deterministic predictions; no outcome-based shortlist selection."
    )
    lines.append("")
    lines.append("| Candidate | Role | Model | Clean primary | Δ vs K03 | 95% CI vs K03 | P(Δ>0) | Worst stress | Mean stress | Mean schedule | Worst schedule |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    ordered_rows = sorted(comparison_rows, key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"] or -1))
    for r in ordered_rows:
        ci = "NA"
        if r.get("ci95_low_vs_k03") is not None and r.get("ci95_high_vs_k03") is not None:
            ci = f"[{_fmt_num(r['ci95_low_vs_k03'], 6, True)}, {_fmt_num(r['ci95_high_vs_k03'], 6, True)}]"
        lines.append(
            f"| {r['candidate_id']} | {r['role']} | {r['model_kind']} | {_fmt_num(r['clean_primary_mean_outer_fold_c_index'], 6)} | "
            f"{_fmt_num(r.get('delta_vs_k03_clean_primary'), 6, True)} | {ci} | {_fmt_num(r.get('bootstrap_probability_delta_gt_zero_vs_k03'), 6)} | "
            f"{_fmt_num(r['worst_stressed_c_index'], 6)} | {_fmt_num(r['mean_stressed_c_index'], 6)} | "
            f"{_fmt_num(r.get('mean_schedule_stress_c_index'), 6)} | {_fmt_num(r.get('worst_schedule_stress_c_index'), 6)} |"
        )
    lines.append("")
    if best_new:
        bn = rows_by_id[best_new]
        lines.append(
            f"Best new candidate by clean primary: **{best_new}** = {_fmt_num(bn['clean_primary_mean_outer_fold_c_index'], 12)} (Δ vs K03 {_fmt_num(bn.get('delta_vs_k03_clean_primary'), 6, True)}, 95% CI [{_fmt_num(bn.get('ci95_low_vs_k03'), 6, True)}, {_fmt_num(bn.get('ci95_high_vs_k03'), 6, True)}]). K03 clean primary remains `{_fmt_num(k03_clean, 12)}`."
        )
        lines.append("")
    lines.append("## 6. Matched representation comparisons (Stage C, paired bootstrap B=2000 seed=3201)")
    lines.append("")
    lines.append("| Matched pair | Harm | Legacy | Clean delta | 95% CI clean | P(Δ>0) | Schedule mean delta | Clean Δ vs K03 (harm) |")
    lines.append("|---|---|---|---:|---|---:|---:|---:|")
    for pair in config["matched_representation_pairs"]:
        h = str(pair["harmonized_candidate"])
        l = str(pair["legacy_candidate"])
        r = rows_by_id[h]
        ci = "NA"
        if r.get("matched_legacy_ci95_low") is not None and r.get("matched_legacy_ci95_high") is not None:
            ci = f"[{_fmt_num(r['matched_legacy_ci95_low'], 6, True)}, {_fmt_num(r['matched_legacy_ci95_high'], 6, True)}]"
        lines.append(
            f"| {pair['pair_id']} | {h} | {l} | {_fmt_num(r.get('matched_legacy_clean_delta'), 6, True)} | {ci} | "
            f"{_fmt_num(r.get('matched_legacy_bootstrap_probability_delta_gt_zero'), 6)} | {_fmt_num(r.get('matched_legacy_schedule_mean_delta'), 6, True)} | {_fmt_num(r.get('delta_vs_k03_clean_primary'), 6, True)} |"
        )
    lines.append("")
    lines.append("Supplementary combined-representation comparisons (H vs E and H vs G):")
    lines.append("")
    lines.append("| Supplementary pair | Clean delta left-right | Mean schedule delta left-right |")
    lines.append("|---|---:|---:|")
    for pid, rec in schedule_payload.get("supplementary_representation_schedule_comparisons", {}).items():
        lines.append(
            f"| {pid} | {_fmt_num(rec.get('clean_delta_left_minus_right'), 6, True)} | {_fmt_num(rec.get('mean_schedule_stress_delta_left_minus_right'), 6, True)} |"
        )
    lines.append("")
    lines.append("## 7. Schedule-shift robustness (7 hypothetical selection/removal stresses)")
    lines.append("")
    lines.append("| Candidate | Clean | Mean schedule | Delta vs clean | Worst schedule | Scenario | Worst delta |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for r in ordered_rows:
        cid = r["candidate_id"]
        sc = schedule_payload["candidates"].get(cid, {})
        lines.append(
            f"| {cid} | {_fmt_num(sc.get('clean_primary_c_index'), 6)} | {_fmt_num(sc.get('mean_schedule_stress_c_index'), 6)} | "
            f"{_fmt_num(sc.get('mean_schedule_stress_delta_vs_clean'), 6, True)} | {_fmt_num(sc.get('worst_schedule_stress_c_index'), 6)} | "
            f"{sc.get('worst_schedule_scenario') or 'NA'} | {_fmt_num(sc.get('worst_schedule_stress_delta_vs_clean'), 6, True)} |"
        )
    lines.append("")
    lines.append("Matched schedule-stress deltas (harmonized minus legacy, per scenario and mean):")
    lines.append("")
    sc_ids = list(EXPECTED_SCHEDULE_IDS)
    lines.append("| Matched pair | " + " | ".join(sc_ids) + " | Mean |")
    lines.append("|---|" + "---:|" * (len(sc_ids) + 1))
    for pid, rec in schedule_payload["matched_representation_schedule_comparisons"].items():
        sd = rec["scenario_deltas"]
        lines.append(
            f"| {pid} | " + " | ".join(_fmt_num(sd[sid]["delta_harmonized_minus_legacy"], 6, True) for sid in sc_ids)
            + f" | {_fmt_num(rec['mean_schedule_stress_delta_harmonized_minus_legacy'], 6, True)} |"
        )
    lines.append("")
    covd = schedule_payload["coverage_changes_and_feature_availability"]
    lines.append("Coverage changes under schedule stresses (full development partition, outcome-independent):")
    lines.append("")
    lines.append("| Scenario | Rows before | Rows after | Removed | Harmonized zero-nonmissing features | QoL legacy zero-nonmissing |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for sid in sc_ids:
        item = covd["scenarios"][sid]
        harm_zero = int(sum(v["features_with_zero_stressed_nonmissing"] for v in item["harmonized_group_summary"].values()))
        legacy_qol_zero = int(item["legacy_group_summary"]["legacy_qol"]["features_with_zero_stressed_nonmissing"])
        lines.append(
            f"| {sid} | {item['total_rows_before']} | {item['total_rows_after']} | {item['total_rows_removed']} | {harm_zero} | {legacy_qol_zero} |"
        )
    lines.append("")
    lines.append(
        "All stresses retain only existing observations (deterministic selection/removal), never move observation days, invent measurements or alter outcomes; clean-fitted pipelines are reused unchanged. These are hypothetical sensitivity checks and do not reproduce hidden trial assessment schedules. Full per-feature availability is in `reports/m8c4_schedule_robustness.json`."
    )
    lines.append("")
    lines.append("## 8. Thirteen frozen robustness scenarios")
    lines.append("")
    lines.append("| Candidate | Clean primary | Worst stressed | Worst scenario | Worst stress delta | Mean stressed | Mean stress delta |")
    lines.append("|---|---:|---:|---|---:|---:|---:|")
    for r in ordered_rows:
        lines.append(
            f"| {r['candidate_id']} | {_fmt_num(r['clean_primary_mean_outer_fold_c_index'], 6)} | {_fmt_num(r['worst_stressed_c_index'], 6)} | "
            f"{r['worst_stress_scenario']} | {_fmt_num(r['worst_stress_delta'], 6, True)} | {_fmt_num(r['mean_stressed_c_index'], 6)} | {_fmt_num(r['mean_stressed_delta'], 6, True)} |"
        )
    lines.append("")
    lines.append("Full per-scenario/per-fold robustness details including S03, S06 subgroup diagnostics and paired scenario deltas are in `reports/m8c4_cv_results.json`.")
    lines.append("")
    lines.append("## 9. Complementarity and M8C clinical pseudo-domain diagnostics")
    lines.append("")
    lines.append("| Candidate | Mean within-fold Spearman vs K03 | Mean rank disagreement | Disagreement pairs | Candidate concordance on disagreement | K03 concordance on disagreement | Mean eligible within-domain C |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in ordered_rows:
        lines.append(
            f"| {r['candidate_id']} | {_fmt_num(r.get('mean_within_fold_spearman_vs_k03'), 6)} | {_fmt_num(r.get('mean_rank_disagreement_vs_k03'), 6)} | "
            f"{r.get('k03_disagreement_pairs')} | {_fmt_num(r.get('candidate_concordance_on_k03_disagreement_pairs'), 6)} | "
            f"{_fmt_num(r.get('k03_concordance_on_disagreement_pairs'), 6)} | {_fmt_num(r.get('mean_eligible_within_domain_c_index'), 6)} |"
        )
    lines.append("")
    lines.append("Disagreement-pair concordance quantifies complementary correction of K03 ordering errors; no ensemble weights or M9 promotion were optimized. Clinical pseudo-domains are descriptive registry proxies only.")
    lines.append("")
    lines.append("## 10. Resources, integrity and tests")
    lines.append("")
    res = cv_payload["resources"]
    lines.append(
        f"- New candidate fit + 13-scenario robustness + 7-scenario schedule runtime from checkpoints: {res['measured_m8c4_new_candidate_fit_plus_13_stress_plus_7_schedule_runtime_seconds_from_checkpoints']:.2f} s."
        + (
            f" Stress raw-frame cache build: {res['stress_raw_cache_seconds']:.2f} s."
            if float(res.get('stress_raw_cache_seconds', 0.0)) > 0.0
            else " Cached-checkpoint report rebuild reused existing stress raw frames."
        )
    )
    lines.append(
        f"- Stage C folds computed this run: {cv_payload['folds_computed_stage_c_this_run']}; reused: {cv_payload['folds_reused_stage_c_this_run']}."
    )
    if res.get("initial_fresh_campaign_wall_seconds_observed") is not None:
        lines.append(
            f"- Initial fresh full CPU campaign observed (/usr/bin/time -v, all 20 new candidates across 5 Stage B + 15 Stage C folds from scratch): wall {res['initial_fresh_campaign_wall_seconds_observed']:.2f} s; max RSS {res['initial_fresh_campaign_max_rss_kib_observed']} KiB; user {res['initial_fresh_campaign_user_seconds_observed']} s; system {res['initial_fresh_campaign_system_seconds_observed']} s. The cached-checkpoint rebuild subsequently reused all 300 Stage C fold checkpoints."
        )
    else:
        lines.append(
            f"- This process wall: {res['wall_seconds']:.2f} s; max RSS {res['max_rss_kib']} KiB."
        )
    if test_summary:
        lines.append(f"- Local regression tests: {test_summary}")
    lines.append(
        "- Integrity: 19 raw CSVs, frozen M3 partitions/fingerprints, M1–M8C.3 evidence, M8B artifacts/configs, K01–K03 configs/notebooks and existing M5 feature semantics preserved; confirmation partition and hidden test untouched; no synthetic hidden-trial patients, masked-code mapping, transductive pseudo-labeling, deployment weight optimization, notebook generation, GPU execution, submission or M9 advancement."
    )
    lines.append(
        "- Patient-level checkpoints remain only under ignored `artifacts/m8c4/`; committed reports are aggregate-only and contain no patient identifiers."
    )
    lines.append("")
    lines.append("## 11. Interpretation and recommended next action")
    lines.append("")
    if best_new:
        lines.append(
            f"- K03 remains the immutable deployment champion (`{_fmt_num(k03_clean, 12)}` clean; `{_fmt_num(k03['mean_stressed_c_index'], 12)}` mean 13-scenario stress). The strongest new candidate by clean primary is `{best_new}` (`{_fmt_num(rows_by_id[best_new]['clean_primary_mean_outer_fold_c_index'], 12)}`), with matched representation effects reported above."
        )
    matched_records = []
    for pair in config["matched_representation_pairs"]:
        h = str(pair["harmonized_candidate"])
        l = str(pair["legacy_candidate"])
        r = rows_by_id[h]
        matched_records.append(
            {
                "pair_id": str(pair["pair_id"]),
                "harmonized_candidate": h,
                "legacy_candidate": l,
                "clean_delta": r.get("matched_legacy_clean_delta"),
                "schedule_delta": r.get("matched_legacy_schedule_mean_delta"),
                "ci_low": r.get("matched_legacy_ci95_low"),
                "ci_high": r.get("matched_legacy_ci95_high"),
                "probability": r.get("matched_legacy_bootstrap_probability_delta_gt_zero"),
            }
        )
    best_clean_match = max(matched_records, key=lambda x: float(x["clean_delta"]) if x["clean_delta"] is not None else -9.0)
    best_sched_match = max(matched_records, key=lambda x: float(x["schedule_delta"]) if x["schedule_delta"] is not None else -9.0)
    harm_new_ids = [
        cid for cid in new_ids if config["representations"][str(specs[cid].representation_id)]["kind"] == "harmonized"
    ]
    best_harm_new = max(harm_new_ids, key=lambda c: float(rows_by_id[c]["clean_primary_mean_outer_fold_c_index"] or -1)) if harm_new_ids else None
    lines.append(
        f"- Matched harmonized-vs-legacy evidence: best clean delta `{_fmt_num(best_clean_match['clean_delta'], 6, True)}` for {best_clean_match['harmonized_candidate']} vs {best_clean_match['legacy_candidate']} (95% CI [{_fmt_num(best_clean_match['ci_low'], 6, True)}, {_fmt_num(best_clean_match['ci_high'], 6, True)}], P(Δ>0)={_fmt_num(best_clean_match['probability'], 6)}); best mean schedule-stress delta `{_fmt_num(best_sched_match['schedule_delta'], 6, True)}` for {best_sched_match['pair_id']}. The locked practical threshold is +0.003 clean or +0.005 schedule with clean degradation <=0.003."
    )
    if best_harm_new:
        bh = rows_by_id[best_harm_new]
        lines.append(
            f"- The best harmonized-representation candidate remains below K03 and below the legacy ECOG reference B: {best_harm_new} clean `{_fmt_num(bh['clean_primary_mean_outer_fold_c_index'], 12)}` (Δ vs K03 `{_fmt_num(bh.get('delta_vs_k03_clean_primary'), 6, True)}`, worst stress `{_fmt_num(bh['worst_stressed_c_index'], 6)}`, schedule mean `{_fmt_num(bh.get('mean_schedule_stress_c_index'), 6)}`). Harmonized ECOG, weight, secondary HR/BP and combined representations do not show meaningful clean or schedule-stress improvement over matched legacy comparators; ECOG/weight changes are negative on repeated CV."
        )
    lines.append(
        "- The only positive repeated-CV matched signal is the harmonized QoL representation for XGBoost Cox (+0.006231 clean; CI includes zero; schedule mean +0.004936, just below the +0.005 route threshold), which was not the Stage B qualifying pair and remains much weaker than K03/legacy ECOG; Stage B's qualifying QOL_AFT pair shrinks to +0.002496 clean in repeated CV. Overall evidence is mixed-to-negative for temporal harmonization as a route to improve registry prediction or schedule robustness; this is recorded without search expansion or promotion."
    )
    lines.append(
        "- No promotion, deployment ensemble weighting or M9 advancement is performed; K03 remains the immutable deployment champion and the next action is Architect review plus Owner authorization."
    )
    lines.append(
        "- Recommended next action: Architect review of M8C.4 evidence and Owner authorization decision; stop here and await review."
    )
    lines.append("")
    lines.append("Deliverables: `configs/m8c4_temporal_harmonization.json`, `src/novartis_pfs/features/m8c4_temporal.py`, `src/novartis_pfs/features/m8c4_schedule.py`, `src/novartis_pfs/modeling/m8c4_runner.py`, `reports/m8c4_temporal_coverage.json`, `reports/m8c4_feature_manifest.json`, `reports/m8c4_cv_results.json`, `reports/m8c4_schedule_robustness.json`, `reports/m8c4_complementarity.json`, `reports/m8c4_candidate_comparison.csv`, `reports/M8C_4_temporal_harmonization.md`, tests `tests/test_m8c4_temporal.py` and `tests/test_m8c4_evidence.py`.")
    return "\n".join(lines)
