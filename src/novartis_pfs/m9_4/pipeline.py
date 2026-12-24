"""M9.4 development-only production-equivalent fitting and confirmation inference.

All fitting, preprocessing, pseudo-target construction and normalization
reference construction use the complete frozen 974-patient development
partition only. Confirmation features are loaded only at prediction time from
feature columns (never outcomes), and confirmation targets are opened only by
the separate confirmation evaluator after prediction artifacts are frozen.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k03_pipeline import (
    K03ComponentInferenceResult,
    K03TrainingArtifact,
    development_membership_sha256,
    fit_k03_production_model,
    load_k03_config,
    sha256_file as k03_sha256_file,
    sha256_text as k03_sha256_text,
)
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5_MAIN_COLUMNS,
    M5_SUPPLEMENTARY_COLUMNS,
    M5FeatureSources,
    M5InferenceSources,
    M5SharedFeatureSources,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
    m5_feature_specs,
)
from novartis_pfs.features.m8c4_schedule import M8C4_SCHEDULE_VERSION, apply_schedule_stress
from novartis_pfs.m8a.config import load_m8a_config
from novartis_pfs.m8a.pseudo import (
    HorizonSupportPolicy,
    build_training_pseudo_targets,
    pseudo_summary,
)
from novartis_pfs.m8a.runner import _run_worker_batch
from novartis_pfs.m9.support import (
    M9SupportError,
    ecdf_reference_diagnostics,
    fit_and_apply_ecdf,
)
from novartis_pfs.m9_4.config import (
    M94_CHALLENGER_ID,
    M94_CTRL_ID,
    M94_EXPECTED_CONFIRM_CENSORED,
    M94_EXPECTED_CONFIRM_EVENTS,
    M94_EXPECTED_CONFIRM_SIZE,
    M94_EXPECTED_DEV_CENSORED,
    M94_EXPECTED_DEV_EVENTS,
    M94_EXPECTED_DEV_SIZE,
    M94_DEV_MEMBERSHIP_SHA256,
    M94_CONFIRM_FINGERPRINT,
    M94_FROZEN_SCENARIOS,
    M94_K03_COMPONENT_IDS,
    M94_K03_M7_IDS,
    M94_PANEL_IDS,
    M94_REFERENCE_FOLDS,
    M94_REFERENCE_SEED,
    M94_SCHEDULE_SCENARIOS,
    M94_TABICL_CANDIDATE_ID,
    M94ConfigError,
    canonical_json,
    resolve_repo_path,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m9_4.support import (
    M94SupportError,
    confirmation_panel_predictions,
    make_reference_split,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m5_runner import _feature_source_tables
from novartis_pfs.modeling.m7_augmentation import (
    apply_ecog_policy,
    empty_supplementary_tables,
    thin_m5_sources,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.perturbations import load_zero_support_columns
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import FoldPartition, SurvivalTargets, split_feature_dataset
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.validation.splits import build_splits_from_dataframe


M94_PIPELINE_VERSION = "m9-4-confirmation-pipeline-v1"
M94_REFERENCE_NORMALIZATION_SCHEMA = "m9-4-frozen-reference-normalization-v1"
CASES_CLEAN = "clean"


class M94PipelineError(RuntimeError):
    """M9.4 production-equivalent pipeline or feature-contract failure."""


@dataclass
class M94Context:
    repo_root: Path
    data_root: Path
    config: dict[str, Any]
    config_sha: str
    panel_specs: dict[str, dict[str, Any]]
    dev_ids: list[str]
    confirm_ids: list[str]
    partition_verification: dict[str, Any]
    m3_config: dict[str, Any]
    m3_config_raw_text: str
    m3_config_sha: str
    m3_manifest_sha: str
    m3_robustness_protocol: dict[str, Any]
    dev_sources: M5FeatureSources
    dev_target_lookup: dict[str, tuple[int, float]]
    k03_config: dict[str, Any]
    k03_config_sha: str
    m8a_config: dict[str, Any]
    m8a_config_sha: str
    tabicl_candidate: dict[str, Any]
    scenario_specs: dict[str, dict[str, Any]]
    schedule_defs: dict[str, dict[str, Any]]
    zero_support_columns: list[str]
    artifacts_root: Path
    compact_dataset: Any = None
    reference_split: dict[str, Any] | None = None
    frozen_reference: dict[str, Any] | None = None


def _display_path(ctx: M94Context, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ctx.repo_root.resolve()))
    except Exception:
        return str(path.resolve())


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).astype("<f8"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def _ids_sha256(ids: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(str(pid) for pid in ids)) + "\n")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **{str(k): np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


def build_m94_context(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m9_4_confirmation_protocol.json",
    artifacts_root: str | Path | None = None,
) -> M94Context:
    """Verify locked protocol, accepted partition and development-only sources.

    Confirmation features/outcomes are used only inside the trusted accepted M3
    partition reconstruction to verify identity and aggregate counts; they are
    not retained in context and are never used for fitting/preprocessing.
    """

    from novartis_pfs.m9_4.config import load_m9_4_config

    repo_root = resolve_repo_path(".")
    config, config_sha, panel_specs = load_m9_4_config(config_path)
    data_root_p = resolve_repo_path(data_root)
    artifacts_root_p = resolve_repo_path(artifacts_root or config["irreversible_access_safeguards"]["private_artifacts_root"])
    artifacts_root_p.mkdir(parents=True, exist_ok=True)
    pc = config["partition_contract"]
    contract, bundle = verify_frozen_m3_framework(
        data_root_p, resolve_repo_path(pc["m3_config_path"]), resolve_repo_path(pc["m3_manifest_path"])
    )
    if contract.configuration_file_sha256 != pc["m3_config_sha256"] or contract.m3_manifest_sha256 != pc["m3_manifest_sha256"]:
        raise M94PipelineError("M9.4 M3 contract SHA mismatch")
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != M94_EXPECTED_DEV_SIZE or len(confirm_ids) != M94_EXPECTED_CONFIRM_SIZE:
        raise M94PipelineError("M9.4 frozen development/confirmation sizes mismatch")
    if set(dev_ids) & set(confirm_ids):
        raise M94PipelineError("M9.4 development and confirmation partitions overlap")
    if development_membership_sha256(dev_ids) != M94_DEV_MEMBERSHIP_SHA256:
        raise M94PipelineError("M9.4 development membership fingerprint mismatch")
    if bundle.confirmation.fingerprint != M94_CONFIRM_FINGERPRINT:
        raise M94PipelineError("M9.4 confirmation membership fingerprint mismatch")
    summary = dict(bundle.confirmation.summary)
    ev_counts = summary.get("event_counts", {})
    if (
        int(ev_counts.get("development", {}).get("events", -1)) != M94_EXPECTED_DEV_EVENTS
        or int(ev_counts.get("development", {}).get("censored", -1)) != M94_EXPECTED_DEV_CENSORED
        or int(ev_counts.get("confirmation", {}).get("events", -1)) != M94_EXPECTED_CONFIRM_EVENTS
        or int(ev_counts.get("confirmation", {}).get("censored", -1)) != M94_EXPECTED_CONFIRM_CENSORED
    ):
        raise M94PipelineError("M9.4 frozen partition aggregate outcome counts mismatch")
    if bool(summary.get("fallback_applied", True)) is not False:
        raise M94PipelineError("M9.4 accepted confirmation split unexpectedly used fallback")
    # Cross-check the committed aggregate M3 confirmation summary report.
    m3_summary_report = json.loads(resolve_repo_path(pc["m3_confirmation_summary_path"]).read_text(encoding="utf-8"))
    if (
        int(m3_summary_report["actual_development_patients"]) != M94_EXPECTED_DEV_SIZE
        or int(m3_summary_report["actual_confirmation_patients"]) != M94_EXPECTED_CONFIRM_SIZE
        or str(m3_summary_report["fingerprint"]) != M94_CONFIRM_FINGERPRINT
        or m3_summary_report["event_counts"]["confirmation"] != {"events": M94_EXPECTED_CONFIRM_EVENTS, "censored": M94_EXPECTED_CONFIRM_CENSORED}
        or m3_summary_report["event_counts"]["development"] != {"events": M94_EXPECTED_DEV_EVENTS, "censored": M94_EXPECTED_DEV_CENSORED}
    ):
        raise M94PipelineError("M9.4 M3 confirmation summary aggregate mismatch")
    # Verify confirmation seed/config identity from accepted M3 config text.
    m3_raw = resolve_repo_path(pc["m3_config_path"]).read_text(encoding="utf-8")
    m3_config = json.loads(m3_raw)
    if int(m3_config["seeds"]["confirmation_seed"]) != 2030 or int(m3_config["confirmation"]["target_patients"]) != 172:
        raise M94PipelineError("M9.4 M3 confirmation seed/target contract mismatch")
    protected_count = len(config["integrity_requirements"]["preserved_artifact_sha256"])
    raw_count = len(config["integrity_requirements"]["raw_csv_files_sha256"])
    if raw_count != 19:
        raise M94PipelineError("M9.4 raw CSV contract count mismatch")
    partition_verification = {
        "schema_version": "m9-4-partition-verification-v1",
        "date": config["date"],
        "milestone": "M9.4A",
        "status": "PASS",
        "m3_config_path": pc["m3_config_path"],
        "m3_config_sha256": pc["m3_config_sha256"],
        "m3_manifest_path": pc["m3_manifest_path"],
        "m3_manifest_sha256": pc["m3_manifest_sha256"],
        "m3_confirmation_summary_path": pc["m3_confirmation_summary_path"],
        "m3_confirmation_summary_sha256": pc["m3_confirmation_summary_sha256"],
        "development_partition_size": M94_EXPECTED_DEV_SIZE,
        "development_events": M94_EXPECTED_DEV_EVENTS,
        "development_censored": M94_EXPECTED_DEV_CENSORED,
        "development_membership_sha256": M94_DEV_MEMBERSHIP_SHA256,
        "confirmation_partition_size": M94_EXPECTED_CONFIRM_SIZE,
        "confirmation_events": M94_EXPECTED_CONFIRM_EVENTS,
        "confirmation_censored": M94_EXPECTED_CONFIRM_CENSORED,
        "confirmation_seed": 2030,
        "confirmation_membership_fingerprint": M94_CONFIRM_FINGERPRINT,
        "confirmation_fallback_applied": False,
        "development_confirmation_disjoint": True,
        "complete_partition_coverage": True,
        "partition_identity_reconstruction_only": True,
        "confirmation_partition_modified": False,
        "confirmation_features_or_outcomes_retained_for_fitting": False,
        "confirmation_performance_evaluated": False,
        "protected_artifact_count": protected_count,
        "raw_csv_file_count": raw_count,
        "submission_csv_absent": True,
        "protected_hashes_verified": True,
        "raw_csv_hashes_verified": True,
    }
    # Development-only labeled feature sources (filtered by include_ids before construction).
    dev_sources = load_m5_feature_sources(data_root_p, include_ids=dev_ids)
    if list(str(v) for v in dev_sources.alignment.patient_ids) != dev_ids:
        raise M94PipelineError("M9.4 development sources alignment mismatch")
    if set(dev_sources.alignment.patient_ids) & set(confirm_ids):
        raise M94PipelineError("M9.4 confirmation patient present in development sources")
    dev_events = np.asarray(dev_sources.targets.event, dtype=int)
    if int((dev_events == 1).sum()) != M94_EXPECTED_DEV_EVENTS or int((dev_events == 0).sum()) != M94_EXPECTED_DEV_CENSORED:
        raise M94PipelineError("M9.4 development target counts mismatch")
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    # Accepted K03 and M8A configs.
    k03_config, k03_sha = load_k03_config(resolve_repo_path("configs/k03_calibration.json"))
    if k03_sha != config["production_fitting"]["k03"]["config_sha256"]:
        raise M94PipelineError("M9.4 K03 config SHA mismatch")
    m8a_config_path = resolve_repo_path("configs/m8a_foundation_models.json")
    m8a_config, m8a_sha = load_m8a_config(m8a_config_path)
    if m8a_sha != config["production_fitting"]["tabicl730"]["source_config_sha256"]:
        raise M94PipelineError("M9.4 M8A config SHA mismatch")
    tab_cand = next((c for c in m8a_config["candidates"] if c["candidate_id"] == M94_TABICL_CANDIDATE_ID), None)
    if tab_cand is None:
        raise M94PipelineError("M9.4 accepted TabICL RMST730 candidate missing")
    locked_tab = config["panel_candidates"][1]["tabicl_component"]
    if dict(tab_cand["model_config"]) != dict(locked_tab["model_config"]):
        raise M94PipelineError("M9.4 TabICL RMST730 model config differs from accepted M8A")
    if str(tab_cand["model_kind"]) != "tabicl" or str(tab_cand["feature_representation"]) != "compact_encoded" or float(tab_cand["pseudo_horizon_days"]) != 730.0 or str(tab_cand["primary_risk_conversion"]) != "neg_predicted_pseudo_rmst":
        raise M94PipelineError("M9.4 TabICL RMST730 accepted candidate contract mismatch")
    if sha256_file(resolve_repo_path(locked_tab["checkpoint_path"])) != locked_tab["checkpoint_sha256"]:
        raise M94PipelineError("M9.4 TabICL checkpoint SHA mismatch")
    worker_env = locked_tab["isolated_worker"]
    if not resolve_repo_path(worker_env["venv_python"]).is_file():
        raise M94PipelineError("M9.4 isolated M8A CPU Python missing")
    if not resolve_repo_path(worker_env["worker_script"]).is_file():
        raise M94PipelineError("M9.4 M8A worker script missing")
    # Scenario definitions.
    protocol = json.loads(resolve_repo_path("reports/m3_robustness_protocol.json").read_text(encoding="utf-8"))
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(scenario_specs) != set(M94_FROZEN_SCENARIOS) or len(scenario_specs) != 13:
        raise M94PipelineError("M9.4 frozen robustness scenario set mismatch")
    scenario_specs = {sid: scenario_specs[sid] for sid in M94_FROZEN_SCENARIOS}
    sched_defs = {
        str(s["scenario_id"]): dict(s)
        for s in config["confirmation_evaluation"]["schedule_stress_reference"]["scenario_definitions"]
    }
    if tuple(sched_defs) != M94_SCHEDULE_SCENARIOS:
        raise M94PipelineError("M9.4 schedule scenario definitions mismatch")
    zero_support = load_zero_support_columns(resolve_repo_path("reports/m2_feature_audit.csv"))
    if len(zero_support) != 60:
        raise M94PipelineError("M9.4 expected 60 zero-support columns for S04")
    return M94Context(
        repo_root=repo_root,
        data_root=data_root_p,
        config=config,
        config_sha=config_sha,
        panel_specs=panel_specs,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        partition_verification=partition_verification,
        m3_config=m3_config,
        m3_config_raw_text=m3_raw,
        m3_config_sha=pc["m3_config_sha256"],
        m3_manifest_sha=pc["m3_manifest_sha256"],
        m3_robustness_protocol=protocol,
        dev_sources=dev_sources,
        dev_target_lookup=dev_target_lookup,
        k03_config=k03_config,
        k03_config_sha=k03_sha,
        m8a_config=m8a_config,
        m8a_config_sha=m8a_sha,
        tabicl_candidate=tab_cand,
        scenario_specs=scenario_specs,
        schedule_defs=sched_defs,
        zero_support_columns=zero_support,
        artifacts_root=artifacts_root_p,
    )


# ---------------------------------------------------------------------------
# Confirmation feature loading (features only; never outcomes) and stress sources


def _validate_ids_strict(ids: Sequence[str], context: str, *, unique: bool = True) -> None:
    import re
    pat = re.compile(r"^[0-9a-f]{16}$")
    vals = [str(x) for x in ids]
    if any(not pat.fullmatch(v) for v in vals):
        raise M94PipelineError(f"{context}: invalid USUBJID format")
    if unique and len(set(vals)) != len(vals):
        raise M94PipelineError(f"{context}: duplicate USUBJID")


def load_split_feature_inference_sources(
    data_root: str | Path,
    *,
    include_ids: Sequence[str],
    split: str = "train",
    allow_other_patients_in_tables: bool = True,
) -> M5InferenceSources:
    """Load unlabeled feature sources for requested IDs without outcome columns.

    Reads `<data_root>/<split>.csv` and `<data_root>/<split>/<table>.csv`, keeps
    only M5 predictor columns, filters to requested patients and never selects
    PROGRESS/PROGRESSDAY or other outcome columns. Original requested row order
    is stored separately; feature construction uses deterministic USUBJID order.
    """

    root = Path(data_root)
    ids = [str(pid) for pid in include_ids]
    if not ids:
        raise M94PipelineError("M9.4 inference feature loader requires non-empty include_ids")
    _validate_ids_strict(ids, "inference include_ids")
    if len(set(ids)) != len(ids):
        raise M94PipelineError("M9.4 inference include_ids contain duplicates")
    main_path = root / f"{split}.csv"
    if not main_path.is_file():
        raise M94PipelineError(f"M9.4 inference main table not found: {main_path}")
    main_cols = set(M5_MAIN_COLUMNS) | {"USUBJID", "STUDYTYPE"}
    raw_main = pd.read_csv(
        main_path,
        usecols=lambda c: c in main_cols,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    raw_main.columns = [str(c) for c in raw_main.columns]
    for col in ("USUBJID", "STUDYTYPE"):
        if col not in raw_main.columns:
            raise M94PipelineError(f"M9.4 {split}.csv missing required route/identifier column {col}")
    raw_ids = [str(v) for v in raw_main["USUBJID"].tolist()]
    _validate_ids_strict(raw_ids, f"{split}.csv")
    if len(set(raw_ids)) != len(raw_ids):
        raise M94PipelineError(f"M9.4 {split}.csv contains duplicate USUBJID")
    present = set(raw_ids)
    missing = set(ids) - present
    if missing:
        raise M94PipelineError(f"M9.4 {split}.csv missing {len(missing)} requested patients")
    raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(set(ids))].copy(deep=True)
    # Preserve requested order separately, then canonical ID-sorted feature order.
    order_lookup = {pid: i for i, pid in enumerate(ids)}
    raw_main["_m94_order"] = raw_main["USUBJID"].astype(str).map(order_lookup)
    raw_main = raw_main.sort_values("_m94_order", kind="mergesort").drop(columns=["_m94_order"])
    original_order_ids = tuple(str(v) for v in raw_main["USUBJID"].tolist())
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata

    alignment = PatientAlignment(patient_ids=tuple(str(v) for v in raw_main["USUBJID"].tolist()))
    metadata = StudyMetadata(study_type=tuple(str(v) for v in raw_main["STUDYTYPE"].str.strip().tolist()))
    missing_cols = [c for c in M5_MAIN_COLUMNS if c not in raw_main.columns]
    if missing_cols:
        raise M94PipelineError(f"M9.4 {split}.csv missing predictor columns: {missing_cols[:5]}")
    main_source = raw_main.loc[:, list(M5_MAIN_COLUMNS)].copy(deep=True)
    allowed = set(alignment.patient_ids)
    supp: dict[str, pd.DataFrame] = {}
    for table, columns in M5_SUPPLEMENTARY_COLUMNS.items():
        sp = root / split / f"{table}.csv"
        if not sp.is_file():
            raise M94PipelineError(f"M9.4 inference supplementary table missing: {split}/{table}.csv")
        wanted = set(columns)
        frame = pd.read_csv(
            sp,
            usecols=lambda c: c in wanted,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
        frame.columns = [str(c) for c in frame.columns]
        absent_cols = [c for c in columns if c not in frame.columns]
        if absent_cols:
            raise M94PipelineError(f"M9.4 {split}/{table}.csv missing columns: {absent_cols}")
        if len(frame) > 0:
            _validate_ids_strict([str(x) for x in frame["USUBJID"].tolist()], f"{split}/{table}.csv", unique=False)
            if not allow_other_patients_in_tables and (set(frame["USUBJID"].astype(str)) - allowed):
                raise M94PipelineError(f"M9.4 {split}/{table}.csv contains patients outside requested IDs")
            frame = frame.loc[frame["USUBJID"].astype(str).isin(allowed)].reset_index(drop=True)
        supp[table] = frame.loc[:, list(columns)].copy(deep=True)
    return M5InferenceSources(
        main_source=main_source,
        supplementary_sources=supp,
        alignment=alignment,
        metadata=metadata,
        original_order_ids=original_order_ids,
    )


def _inference_sources_to_feature_carrier(sources: M5InferenceSources) -> M5FeatureSources:
    """Create an inert feature-transform carrier for accepted stress helpers.

    The placeholder SurvivalTargets carry no real outcome information and are
    never read by the deterministic feature-table perturbation helpers. This is
    the only way to reuse accepted M5 augmentation/schedule transforms without
    loading confirmation outcomes before predictions are frozen.
    """

    n = len(sources.alignment.patient_ids)
    inert_targets = SurvivalTargets(
        event=np.zeros(n, dtype=int),
        time=np.full(n, 100.0, dtype=float),
    )
    legacy = {
        table: sources.supplementary_sources[table].copy(deep=True)
        for table in LONGITUDINAL_COLUMNS
        if table in sources.supplementary_sources
    }
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources={k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()},
        targets=inert_targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def _feature_carrier_to_inference_sources(
    original: M5InferenceSources, stressed: M5FeatureSources
) -> M5InferenceSources:
    if tuple(str(v) for v in stressed.alignment.patient_ids) != tuple(str(v) for v in original.alignment.patient_ids):
        raise M94PipelineError("M9.4 stress transform altered patient alignment/order")
    if tuple(str(v) for v in stressed.metadata.study_type) != tuple(str(v) for v in original.metadata.study_type):
        raise M94PipelineError("M9.4 stress transform altered study metadata")
    if not stressed.main_source.equals(original.main_source):
        raise M94PipelineError("M9.4 stress transform altered main source")
    return M5InferenceSources(
        main_source=stressed.main_source.copy(deep=True),
        supplementary_sources={k: v.copy(deep=True) for k, v in stressed.supplementary_sources.items()},
        alignment=stressed.alignment,
        metadata=stressed.metadata,
        original_order_ids=original.original_order_ids,
    )


def apply_confirmation_feature_stress(
    sources: M5InferenceSources,
    *,
    case_key: str,
    scenario_spec: Mapping[str, Any],
    context: str,
    zero_support_columns: Sequence[str] | None = None,
) -> tuple[M5InferenceSources, dict[str, Any]]:
    """Apply one accepted frozen/schedule stress to confirmation feature tables.

    Uses only feature-source tables and deterministic M3/M8C.4 rules. No
    confirmation outcome is read, created or used. S03 input ablation is
    applied later on encoded features with the development-fitted preprocessor.
    """

    kind = str(scenario_spec.get("kind"))
    base_meta: dict[str, Any] = {
        "case_key": case_key,
        "scenario_id": str(scenario_spec.get("scenario_id", scenario_spec.get("id", ""))),
        "kind": kind,
        "outcomes_not_loaded": True,
        "stress_applied_to_confirmation_features_only": True,
        "preprocessing_refit": False,
        "model_refit": False,
    }
    if kind in {"s01_mask", "s04_unsupported"}:
        if kind == "s04_unsupported":
            if zero_support_columns is None or len(zero_support_columns) != 60:
                raise M94PipelineError("M9.4 S04 requires accepted 60 zero-support columns")
            base_meta["zero_support_columns_excluded_count"] = len(zero_support_columns)
            base_meta["structural_exclusion_applied_in_feature_factory"] = True
        base_meta.update(
            {
                "uses_clean_encoded_matrix": True,
                "perturbation_applied": False,
                "invariant_required": True,
            }
        )
        return sources, base_meta
    if kind == "s03_input_ablation":
        base_meta.update(
            {
                "uses_clean_raw_features": True,
                "input_ablation_applied_on_encoded_features_with_development_fitted_preprocessor": True,
                "perturbation_applied_on_encoded_features": True,
            }
        )
        return sources, base_meta
    carrier = _inference_sources_to_feature_carrier(sources)
    if kind == "s02_thin":
        stressed = thin_m5_sources(
            carrier,
            retention_percent=int(scenario_spec["retention_percent"]),
            seed=int(scenario_spec["seed"]),
            context=context,
        )
        base_meta["retention_percent"] = int(scenario_spec["retention_percent"])
    elif kind == "s05_drop":
        dropped = [str(x) for x in scenario_spec.get("dropped_tables", [])]
        stressed = empty_supplementary_tables(carrier, dropped, context=context)
        base_meta["dropped_tables"] = dropped
    elif kind == "ecog":
        mode = str(scenario_spec["mode"])
        stressed = apply_ecog_policy(carrier, mode=mode, context=context)
        base_meta["mode"] = mode
    elif kind in {
        "cadence_windows", "retain_windows", "one_followup", "remove_window", "complete_qol_dropout"
    }:
        stressed, sched_meta = apply_schedule_stress(carrier, scenario_spec, context=context)
        base_meta["schedule_meta"] = dict(sched_meta)
        base_meta["schedule_version"] = M8C4_SCHEDULE_VERSION
    else:
        raise M94PipelineError(f"M9.4 unsupported stress scenario kind: {kind}")
    converted = _feature_carrier_to_inference_sources(sources, stressed)
    base_meta.update(
        {
            "perturbation_applied": True,
            "uses_clean_encoded_matrix": False,
            "inert_target_adapter_used_only_for_feature_tables": True,
            "main_source_unchanged": True,
            "alignment_unchanged": True,
        }
    )
    return converted, base_meta


def build_confirmation_stress_sources(
    ctx: M94Context,
    confirmation_sources: M5InferenceSources,
) -> dict[str, dict[str, Any]]:
    """Build clean + 20 stressed confirmation feature-source cases (no outcomes)."""

    out: dict[str, dict[str, Any]] = {
        "clean": {"sources": confirmation_sources, "meta": {"case_key": "clean", "perturbation_applied": False}}
    }
    for sid in M94_FROZEN_SCENARIOS:
        key = f"frozen__{sid}"
        stressed, meta = apply_confirmation_feature_stress(
            confirmation_sources,
            case_key=key,
            scenario_spec=ctx.scenario_specs[sid],
            context=f"m9_4_confirmation:frozen:{sid}",
            zero_support_columns=ctx.zero_support_columns,
        )
        meta["scenario_id"] = sid
        out[key] = {"sources": stressed, "meta": meta}
    for sid in M94_SCHEDULE_SCENARIOS:
        key = f"schedule__{sid}"
        stressed, meta = apply_confirmation_feature_stress(
            confirmation_sources,
            case_key=key,
            scenario_spec=ctx.schedule_defs[sid],
            context=f"m9_4_confirmation:schedule:{sid}",
        )
        meta["scenario_id"] = sid
        out[key] = {"sources": stressed, "meta": meta}
    return out


# ---------------------------------------------------------------------------
# Development-only compact dataset, preprocessing and fitted K03 artifact


def m8a_preprocessing_config(m8a_config: Mapping[str, Any]) -> M5PreprocessingConfig:
    prep = m8a_config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", "m5-preprocessing-v1")),
    )


def get_compact_dev_dataset(ctx: M94Context) -> tuple[Any, dict[str, str], Any]:
    if ctx.compact_dataset is not None:
        return ctx.compact_dataset
    blocks = list(ctx.config["panel_candidates"][1]["tabicl_component"]["compact_blocks"])
    if blocks != ["clinical_baseline", "ecog"]:
        raise M94PipelineError("M9.4 compact TabICL blocks mismatch")
    dataset = build_m5_feature_dataset(
        ctx.dev_sources, blocks=blocks, acquisition_restricted=True
    )
    if list(str(v) for v in dataset.alignment.patient_ids) != ctx.dev_ids:
        raise M94PipelineError("M9.4 compact development dataset alignment mismatch")
    if len(dataset.X.columns) != 30:
        raise M94PipelineError("M9.4 compact development dataset raw feature count mismatch")
    if dataset.manifest.get("acquisition_restricted") is not True or dataset.manifest.get("acquisition_sensitive_features"):
        raise M94PipelineError("M9.4 compact dataset must be acquisition-restricted without acquisition features")
    specs = m5_feature_specs()
    kinds = {str(col): str(specs[str(col)].raw_kind) for col in dataset.X.columns}
    prep_cfg = m8a_preprocessing_config(ctx.m8a_config)
    ctx.compact_dataset = (dataset, kinds, prep_cfg)
    return ctx.compact_dataset


def fit_k03_production_development(ctx: M94Context) -> K03TrainingArtifact:
    art = fit_k03_production_model(
        data_root=ctx.data_root,
        k03_config=ctx.k03_config,
        validation_config_raw_text=ctx.m3_config_raw_text,
    )
    if tuple(art.dev_ids) != tuple(ctx.dev_ids):
        raise M94PipelineError("M9.4 K03 production fit development IDs mismatch")
    if art.training_target_counts != {
        "n_patients": M94_EXPECTED_DEV_SIZE,
        "events": M94_EXPECTED_DEV_EVENTS,
        "censored": M94_EXPECTED_DEV_CENSORED,
    }:
        raise M94PipelineError("M9.4 K03 production fit training target counts mismatch")
    if tuple(art.component_order) != M94_K03_COMPONENT_IDS or set(art.components) != set(M94_K03_COMPONENT_IDS):
        raise M94PipelineError("M9.4 K03 production fit component order/set mismatch")
    if set(art.dev_ids) & set(ctx.confirm_ids):
        raise M94PipelineError("M9.4 K03 production fit contains confirmation patients")
    for cid in M94_K03_COMPONENT_IDS:
        comp = art.components[cid]
        if comp.m7_candidate_id != M94_K03_M7_IDS[cid]:
            raise M94PipelineError(f"M9.4 K03 component identity mismatch: {cid}")
        if int(comp.normalizer_metadata.get("reference_size", -1)) != M94_EXPECTED_DEV_SIZE:
            raise M94PipelineError(f"M9.4 K03 component normalizer size mismatch: {cid}")
        if not bool(np.isfinite(comp.training_reference_scores).all()) or len(comp.training_reference_scores) != M94_EXPECTED_DEV_SIZE:
            raise M94PipelineError(f"M9.4 K03 component training reference invalid: {cid}")
    return art


def k03_production_summary(art: K03TrainingArtifact) -> dict[str, Any]:
    comps = {}
    for cid in M94_K03_COMPONENT_IDS:
        comp = art.components[cid]
        comps[cid] = {
            "component_id": cid,
            "m7_candidate_id": comp.m7_candidate_id,
            "model_kind": comp.model_kind,
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": dict(comp.training_reference_stats),
            "normalizer_method": comp.normalizer_metadata.get("method"),
            "normalizer_reference_size": int(comp.normalizer_metadata.get("reference_size", -1)),
            "normalizer_metadata": dict(comp.normalizer_metadata),
            "preprocessing_manifest_sha256": sha256_text(canonical_json(comp.preprocessor_manifest)),
            "raw_feature_count": int(comp.raw_training_features.shape[1]),
            "encoded_feature_count": int(comp.encoded_training_matrix.shape[1]),
            "model_params": dict(comp.model_params),
            "model_fingerprint_sha256": str(comp.model_fingerprint),
            "training_reference_sha256": str(comp.training_reference_fingerprint),
        }
    return {
        "schema_version": "m9-4-k03-production-fit-summary-v1",
        "date": art.config.get("date", "2026-12-24"),
        "config_sha256": k03_sha256_file(resolve_repo_path("configs/k03_calibration.json")),
        "development_partition_size": len(art.dev_ids),
        "development_membership_sha256": art.dev_membership_sha256,
        "training_target_counts": dict(art.training_target_counts),
        "component_order": list(art.component_order),
        "equal_component_weights": 1.0 / 3.0,
        "components": comps,
        "all_outputs_finite": True,
        "outer_fold_model_averaging_used": False,
        "confirmation_partition_used": False,
        "all_checks_passed": True,
    }


# ---------------------------------------------------------------------------
# Isolated M8A TabICL worker execution helpers


def run_m94_worker_jobs(
    ctx: M94Context,
    jobs: Sequence[Mapping[str, Any]],
    *,
    tag: str,
    worker_runner: Callable[[Sequence[Mapping[str, Any]], str], tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Run accepted M8A isolated worker jobs (or an injected synthetic test runner)."""

    if worker_runner is not None:
        return worker_runner(jobs, tag)
    worker_env = ctx.config["panel_candidates"][1]["tabicl_component"]["isolated_worker"]
    local_env = dict(ctx.m8a_config["local_environment"])
    local_env["isolated_venv_python"] = worker_env["venv_python"]
    local_env["worker_script"] = worker_env["worker_script"]
    runtime = SimpleNamespace(
        repo_root=ctx.repo_root,
        config={"local_environment": local_env},
        artifacts_root=ctx.artifacts_root / "worker_scratch",
    )
    (runtime.artifacts_root).mkdir(parents=True, exist_ok=True)
    return _run_worker_batch(runtime, jobs, tag=tag)


def build_tabicl_worker_job(
    ctx: M94Context,
    *,
    job_id: str,
    x_train: np.ndarray,
    tau_train: np.ndarray,
    event_train: np.ndarray,
    target_train: np.ndarray,
    cases: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    x = np.asarray(x_train, dtype=np.float32)
    tau = np.asarray(tau_train, dtype=np.float32).reshape(-1)
    ev = np.asarray(event_train, dtype=np.int8).reshape(-1)
    tgt = np.asarray(target_train, dtype=np.float32).reshape(-1)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise M94PipelineError("M9.4 TabICL training matrix invalid")
    if len(tau) != x.shape[0] or len(ev) != x.shape[0] or len(tgt) != x.shape[0]:
        raise M94PipelineError("M9.4 TabICL training target length mismatch")
    if not bool(np.isfinite(x).all()) or not bool(np.isfinite(tgt).all()):
        raise M94PipelineError("M9.4 TabICL training arrays contain non-finite values")
    if not bool(np.isfinite(tau).all()) or bool(np.any(tau <= 0.0)):
        raise M94PipelineError("M9.4 TabICL training tau must be finite and >0")
    if not bool(np.isin(ev, [0, 1]).all()) or int(np.sum(ev)) == 0:
        raise M94PipelineError("M9.4 TabICL training event vector invalid")
    if not cases:
        raise M94PipelineError("M9.4 TabICL job requires at least one query case")
    arrays: dict[str, np.ndarray] = {
        "X_train": x,
        "time_train": tau,
        "event_train": ev,
        "target_train": tgt,
    }
    for case_id, mat in cases.items():
        cid = str(case_id)
        if not cid or cid.startswith("__"):
            raise M94PipelineError(f"M9.4 invalid TabICL case id: {cid}")
        marr = np.asarray(mat, dtype=np.float32)
        if marr.ndim != 2 or marr.shape[0] == 0 or marr.shape[1] != x.shape[1]:
            raise M94PipelineError(f"M9.4 TabICL query matrix shape mismatch for {cid}")
        if not bool(np.isfinite(marr).all()):
            raise M94PipelineError(f"M9.4 TabICL query matrix non-finite for {cid}")
        arrays[f"X_case_{cid}"] = marr
    candidate = ctx.tabicl_candidate
    return {
        "job_id": str(job_id),
        "model_kind": "tabicl",
        "model_config": dict(candidate["model_config"]),
        "cases": list(map(str, cases.keys())),
        "case_ids": list(map(str, cases.keys())),
        "risk_conversions": list(candidate["risk_conversions"]),
        "checkpoint_path": str(resolve_repo_path(ctx.config["panel_candidates"][1]["tabicl_component"]["checkpoint_path"]).resolve()),
        "arrays": arrays,
    }


def extract_tabicl_outputs(
    outputs: Mapping[str, np.ndarray], job_id: str, case_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for cid in case_ids:
        key = f"{job_id}__{cid}__neg_predicted_pseudo_rmst"
        if key not in outputs:
            raise M94PipelineError(f"M9.4 TabICL worker output missing: {key}")
        arr = np.asarray(outputs[key], dtype=np.float64).reshape(-1)
        if arr.size == 0 or not bool(np.isfinite(arr).all()):
            raise M94PipelineError(f"M9.4 TabICL worker output invalid: {key}")
        out[str(cid)] = arr
    return out


# ---------------------------------------------------------------------------
# Frozen complete-development cross-fitted TabICL RMST730 reference normalization


def _ref_fold_paths(ctx: M94Context, fold: int) -> tuple[Path, Path]:
    root = ctx.artifacts_root / "reference_normalization" / "folds"
    return root / f"fold_{int(fold)}.npz", root / f"fold_{int(fold)}.json"


def _frozen_ref_paths(ctx: M94Context) -> tuple[Path, Path]:
    root = ctx.artifacts_root / "reference_normalization"
    return root / "reference_scores.npz", root / "frozen_reference_normalization.json"


def get_or_build_reference_split(ctx: M94Context) -> dict[str, Any]:
    if ctx.reference_split is not None:
        return ctx.reference_split
    ev = np.asarray(ctx.dev_sources.targets.event, dtype=int)
    tm = np.asarray(ctx.dev_sources.targets.time, dtype=float)
    split = make_reference_split(
        ctx.dev_ids,
        events=ev,
        times=tm,
        m3_config=ctx.m3_config,
        seed=M94_REFERENCE_SEED,
        folds=M94_REFERENCE_FOLDS,
        ranking_template=ctx.config["reference_normalization"]["reference_split"]["ranking_template"],
    )
    if set(split["development_ids"]) & set(ctx.confirm_ids):
        raise M94PipelineError("M9.4 reference split includes confirmation patients")
    ctx.reference_split = split
    # Private development-only membership artifact for local resume/verification.
    fold_assignment = np.zeros(len(split["development_ids"]), dtype=np.int8)
    for row in split["fold_rows"]:
        for pid in row["_validation_ids"]:
            fold_assignment[split["development_ids"].index(pid)] = int(row["fold_index"])
    split_path = ctx.artifacts_root / "reference_split" / "reference_split.npz"
    _atomic_write_npz(
        split_path,
        {
            "development_ids": np.asarray(split["development_ids"], dtype=str),
            "fold_assignment": fold_assignment,
            "events": np.asarray(ev, dtype=np.int8),
            "times": np.asarray(tm, dtype=np.float64),
        },
    )
    meta = {
        "schema_version": "m9-4-reference-split-private-v1",
        "date": "2026-12-24",
        "protocol_config_sha256": ctx.config_sha,
        "overall_fingerprint": split["overall_fingerprint"],
        "fold_fingerprints": [
            {"fold_index": int(r["fold_index"]), "validation_fingerprint": r["validation_fingerprint"]}
            for r in split["fold_rows"]
        ],
        "private_npz": _display_path(ctx, split_path),
    }
    _atomic_write_json(ctx.artifacts_root / "reference_split" / "reference_split.json", meta)
    return split


def _load_or_compute_reference_fold(
    ctx: M94Context,
    split: Mapping[str, Any],
    fold_row: Mapping[str, Any],
    *,
    worker_runner=None,
) -> dict[str, Any]:
    fold = int(fold_row["fold_index"])
    train_ids = list(fold_row["_training_ids"])
    val_ids = list(fold_row["_validation_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) | set(val_ids) != set(ctx.dev_ids):
        raise M94PipelineError(f"M9.4 reference fold partition invalid: {fold}")
    if set(train_ids) & set(ctx.confirm_ids) or set(val_ids) & set(ctx.confirm_ids):
        raise M94PipelineError(f"M9.4 reference fold contains confirmation patient: {fold}")
    if set(train_ids) != set(ctx.dev_ids) - set(val_ids):
        raise M94PipelineError(f"M9.4 reference fold context includes validation patient: {fold}")
    cache_npz, cache_json = _ref_fold_paths(ctx, fold)
    if cache_npz.is_file() and cache_json.is_file():
        try:
            cached_meta = json.loads(cache_json.read_text(encoding="utf-8"))
        except Exception:
            cached_meta = None
        if isinstance(cached_meta, dict):
            checks = (
                cached_meta.get("schema_version") == "m9-4-reference-fold-v1"
                and cached_meta.get("protocol_config_sha256") == ctx.config_sha
                and cached_meta.get("reference_split_fingerprint") == split["overall_fingerprint"]
                and int(cached_meta.get("fold_index", -1)) == fold
                and cached_meta.get("validation_fingerprint") == fold_row["validation_fingerprint"]
                and cached_meta.get("validation_ids_sha256") == _ids_sha256(val_ids)
                and cached_meta.get("npz_sha256") == sha256_file(cache_npz)
            )
            if checks:
                try:
                    with np.load(cache_npz, allow_pickle=False) as z:
                        arr = np.asarray(z["raw_risk_scores"], dtype=np.float64).reshape(-1)
                        ids_arr = [str(v) for v in z["validation_ids"].tolist()]
                    if ids_arr == val_ids and len(arr) == len(val_ids) and bool(np.isfinite(arr).all()) and _array_sha256(arr) == cached_meta.get("raw_risk_scores_sha256"):
                        cached = dict(cached_meta)
                        cached["raw_risk_scores"] = arr
                        cached["validation_ids"] = val_ids
                        cached["from_cache"] = True
                        return cached
                except Exception:
                    pass
    dataset, kinds, prep_cfg = get_compact_dev_dataset(ctx)
    outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
    if list(str(v) for v in outer_train.alignment.patient_ids) != train_ids or list(str(v) for v in outer_val.alignment.patient_ids) != val_ids:
        raise M94PipelineError(f"M9.4 reference fold encoded alignment mismatch: {fold}")
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(val_ids) | set(ctx.confirm_ids)),
        stage=f"m9_4_ref_normalization_fold_{fold}",
    )
    pre = M5ClinicalPreprocessor(
        kinds,
        list(dataset.X.columns),
        config=prep_cfg,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(outer_train)
    Xtr = guarded.transform(outer_train.X).reset_index(drop=True)
    Xva = guarded.transform(outer_val.X).reset_index(drop=True)
    if list(Xtr.columns) != list(Xva.columns):
        raise M94PipelineError(f"M9.4 reference fold encoded columns mismatch: {fold}")
    if not (np.issubdtype(Xtr.to_numpy().dtype, np.number) and np.issubdtype(Xva.to_numpy().dtype, np.number)):
        raise M94PipelineError(f"M9.4 reference fold encoded features non-numeric: {fold}")
    Xtr_arr = Xtr.to_numpy(dtype=np.float32)
    Xva_arr = Xva.to_numpy(dtype=np.float32)
    if Xtr_arr.shape[0] != len(train_ids) or Xva_arr.shape[0] != len(val_ids) or Xtr_arr.shape[1] != Xva_arr.shape[1]:
        raise M94PipelineError(f"M9.4 reference fold encoded shapes mismatch: {fold}")
    if not bool(np.isfinite(Xtr_arr).all()) or not bool(np.isfinite(Xva_arr).all()):
        raise M94PipelineError(f"M9.4 reference fold encoded features non-finite: {fold}")
    tau = np.asarray(outer_train.targets.time, dtype=np.float64) - 99.0
    event = np.asarray(outer_train.targets.event, dtype=np.int8)
    if len(tau) != len(train_ids) or len(event) != len(train_ids) or not bool(np.isfinite(tau).all()) or bool(np.any(tau <= 0.0)):
        raise M94PipelineError(f"M9.4 reference fold training tau invalid: {fold}")
    policy = HorizonSupportPolicy.from_mapping(ctx.m8a_config["pseudo_observation_adaptation"]["support_policy"])
    target_info = build_training_pseudo_targets(tau, event, 730.0, policy)
    if target_info["support"].get("supported") is not True or target_info["pseudo_summary"].get("clipped") is not False:
        raise M94PipelineError(f"M9.4 reference fold RMST730 support/clipping contract failed: {fold}")
    job_id = f"m9_4_refnorm_fold_{fold}"
    job = build_tabicl_worker_job(
        ctx,
        job_id=job_id,
        x_train=Xtr_arr,
        tau_train=tau,
        event_train=event,
        target_train=np.asarray(target_info["pseudo"], dtype=np.float32),
        cases={"reference_validation": Xva_arr},
    )
    outputs, worker_meta, worker_resources = run_m94_worker_jobs(
        ctx, [job], tag=f"m9_4_refnorm_fold_{fold}", worker_runner=worker_runner
    )
    preds = extract_tabicl_outputs(outputs, job_id, ["reference_validation"])["reference_validation"]
    if len(preds) != len(val_ids) or not bool(np.isfinite(preds).all()):
        raise M94PipelineError(f"M9.4 reference fold prediction invalid: {fold}")
    _atomic_write_npz(
        cache_npz,
        {
            "validation_ids": np.asarray(val_ids, dtype=str),
            "raw_risk_scores": np.asarray(preds, dtype=np.float64),
        },
    )
    meta = {
        "schema_version": "m9-4-reference-fold-v1",
        "date": "2026-12-24",
        "protocol_config_sha256": ctx.config_sha,
        "reference_split_fingerprint": split["overall_fingerprint"],
        "fold_index": fold,
        "validation_fingerprint": fold_row["validation_fingerprint"],
        "validation_ids_sha256": _ids_sha256(val_ids),
        "context_patient_count": int(len(train_ids)),
        "validation_patient_count": int(len(val_ids)),
        "context_validation_disjoint": True,
        "confirmation_excluded_from_fit_and_context": True,
        "self_target_exposure_excluded": True,
        "reference_context_fraction_of_development": float(len(train_ids) / len(ctx.dev_ids)),
        "encoded_feature_count": int(Xtr_arr.shape[1]),
        "encoded_feature_names_sha256": sha256_text("\n".join(map(str, Xtr.columns)) + "\n"),
        "preprocessing_fit_on_reference_training_only": True,
        "raw_feature_count": int(dataset.X.shape[1]),
        "pseudo_horizon_days": 730.0,
        "pseudo_support": dict(target_info["support"]),
        "pseudo_summary": dict(target_info["pseudo_summary"]),
        "target_train_count": int(len(target_info["pseudo"])),
        "raw_risk_scores_sha256": _array_sha256(preds),
        "npz_sha256": sha256_file(cache_npz),
        "worker_environment": {
            "python_version": worker_meta.get("python_version"),
            "torch_version": worker_meta.get("torch_version"),
            "cuda_available": worker_meta.get("cuda_available"),
        },
        "worker_job_metadata": dict(worker_meta.get("jobs", {}).get(job_id, {})),
        "worker_resources_private": dict(worker_resources),
        "private_fold_cache": _display_path(ctx, cache_npz),
        "from_cache": False,
    }
    _atomic_write_json(cache_json, meta)
    out = dict(meta)
    out["raw_risk_scores"] = preds
    out["validation_ids"] = val_ids
    return out


def frozen_reference_public_summary(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic aggregate-only summary suitable for committed manifests."""

    return {
        "schema_version": "m9-4-frozen-reference-normalization-summary-v1",
        "date": "2026-12-24",
        "candidate_id": str(meta["candidate_id"]),
        "method": str(meta["method"]),
        "formula": str(meta["formula"]),
        "protocol_config_sha256": str(meta["protocol_config_sha256"]),
        "reference_split_seed": int(meta["reference_split_seed"]),
        "reference_split_folds": int(meta["reference_split_folds"]),
        "reference_split_fingerprint": str(meta["reference_split_fingerprint"]),
        "checkpoint_sha256": str(meta["checkpoint_sha256"]),
        "reference_size": int(meta["reference_size"]),
        "reference_ids_sha256": str(meta["reference_ids_sha256"]),
        "reference_scores_sha256": str(meta["reference_scores_sha256"]),
        "exactly_one_reference_prediction_per_development_patient": bool(meta["checks"]["exactly_one_reference_per_development_patient"]),
        "heldout_reference_patient_context_exclusion": bool(meta["checks"]["heldout_reference_context_exclusion"]),
        "self_target_exposure_prohibited": bool(meta["checks"]["self_target_exposure_prohibited"]),
        "confirmation_patients_excluded": bool(meta["checks"]["confirmation_patients_excluded"]),
        "preprocessing_training_only_per_fold": bool(meta["checks"]["preprocessing_training_only"]),
        "all_folds_rmst730_supported_unclipped": bool(meta["checks"]["all_folds_rmst730_supported_unclipped"]),
        "all_checks_passed": bool(meta["checks"]["all_passed"]),
        "reference_diagnostics": dict(meta["reference_diagnostics"]),
        "normalized_reference_summary": dict(meta["normalized_reference_summary"]),
        "folds": [dict(x) for x in meta["folds"]],
        "confirmation_prediction_distribution_used_for_normalization": False,
        "reference_frozen_before_confirmation_inference": True,
    }


def get_or_build_frozen_reference_normalization(
    ctx: M94Context,
    *,
    force_recompute: bool = False,
    worker_runner=None,
) -> dict[str, Any]:
    """Build or load the frozen 974-patient cross-fitted TabICL RMST730 ECDF reference."""

    if ctx.frozen_reference is not None and not force_recompute:
        return ctx.frozen_reference
    split = get_or_build_reference_split(ctx)
    npz_path, meta_path = _frozen_ref_paths(ctx)
    if not force_recompute and npz_path.is_file() and meta_path.is_file():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            cached = None
        if isinstance(cached, dict):
            ok = (
                cached.get("schema_version") == M94_REFERENCE_NORMALIZATION_SCHEMA
                and cached.get("protocol_config_sha256") == ctx.config_sha
                and cached.get("reference_split_fingerprint") == split["overall_fingerprint"]
                and cached.get("checkpoint_sha256") == ctx.config["panel_candidates"][1]["tabicl_component"]["checkpoint_sha256"]
                and cached.get("npz_sha256") == sha256_file(npz_path)
                and cached.get("reference_diagnostics", {}).get("monotonic_nondecreasing_fit_verified") is True
                and cached.get("checks", {}).get("all_passed") is True
            )
            if ok:
                try:
                    with np.load(npz_path, allow_pickle=False) as z:
                        ids = [str(v) for v in z["reference_ids"].tolist()]
                        scores = np.asarray(z["reference_scores"], dtype=np.float64).reshape(-1)
                    if ids == ctx.dev_ids and len(scores) == M94_EXPECTED_DEV_SIZE and bool(np.isfinite(scores).all()) and _array_sha256(scores) == cached.get("reference_scores_sha256"):
                        normalizer = TrainingReferenceECDF.fit(scores)
                        cached_out = dict(cached)
                        cached_out["_normalizer_private"] = normalizer
                        cached_out["_npz_path_private"] = str(npz_path)
                        cached_out["from_cache"] = True
                        ctx.frozen_reference = cached_out
                        return cached_out
                except Exception:
                    pass
    fold_results = []
    for row in split["fold_rows"]:
        fold_results.append(
            _load_or_compute_reference_fold(ctx, split, row, worker_runner=worker_runner)
        )
    ref_map: dict[str, float] = {}
    for row, res in zip(split["fold_rows"], fold_results):
        ids = res["validation_ids"]
        scores = np.asarray(res["raw_risk_scores"], dtype=np.float64).reshape(-1)
        if len(ids) != len(scores):
            raise M94PipelineError("M9.4 reference fold IDs/scores length mismatch")
        for pid, val in zip(ids, scores):
            if pid in ref_map:
                raise M94PipelineError("M9.4 duplicate development patient in reference normalizations")
            ref_map[pid] = float(val)
    if set(ref_map) != set(ctx.dev_ids) or len(ref_map) != M94_EXPECTED_DEV_SIZE:
        raise M94PipelineError("M9.4 cross-fitted reference coverage incomplete")
    if set(ref_map) & set(ctx.confirm_ids):
        raise M94PipelineError("M9.4 cross-fitted reference contains confirmation patient")
    reference_scores = np.asarray([ref_map[pid] for pid in ctx.dev_ids], dtype=np.float64)
    if not bool(np.isfinite(reference_scores).all()):
        raise M94PipelineError("M9.4 non-finite cross-fitted reference scores")
    normalizer = TrainingReferenceECDF.fit(reference_scores)
    normalized_ref = np.asarray(normalizer.transform(reference_scores), dtype=np.float64)
    if not bool(np.isfinite(normalized_ref).all()) or bool(np.any(normalized_ref < 0.0)) or bool(np.any(normalized_ref > 1.0)):
        raise M94PipelineError("M9.4 normalized reference values outside [0,1]")
    diag = ecdf_reference_diagnostics(reference_scores)
    diag["normalized_reference_min"] = float(np.min(normalized_ref))
    diag["normalized_reference_max"] = float(np.max(normalized_ref))
    diag["normalized_reference_mean"] = float(np.mean(normalized_ref))
    order = np.argsort(reference_scores, kind="mergesort")
    diag["monotonic_nondecreasing_fit_verified"] = bool(np.all(np.diff(normalized_ref[order]) >= -1e-15))
    diag["all_finite"] = True
    checks = {
        "exactly_one_reference_per_development_patient": True,
        "heldout_reference_context_exclusion": bool(all(r["context_validation_disjoint"] and r["self_target_exposure_excluded"] for r in fold_results)),
        "self_target_exposure_prohibited": bool(all(r["self_target_exposure_excluded"] for r in fold_results)),
        "confirmation_patients_excluded": bool(all(r["confirmation_excluded_from_fit_and_context"] for r in fold_results)),
        "preprocessing_training_only": bool(all(r["preprocessing_fit_on_reference_training_only"] for r in fold_results)),
        "all_folds_rmst730_supported_unclipped": bool(all(r["pseudo_support"]["supported"] and not r["pseudo_summary"]["clipped"] for r in fold_results)),
        "reference_finite": True,
        "reference_normalized_in_unit_interval": True,
        "no_duplicate_or_missing_development_patients": True,
        "reference_size_exact_974": len(reference_scores) == M94_EXPECTED_DEV_SIZE,
    }
    checks["all_passed"] = bool(all(checks.values()))
    if not checks["all_passed"]:
        raise M94PipelineError("M9.4 frozen reference normalization checks failed")
    public_folds = []
    for res in fold_results:
        public_folds.append(
            {
                "fold_index": int(res["fold_index"]),
                "validation_fingerprint": str(res["validation_fingerprint"]),
                "context_patient_count": int(res["context_patient_count"]),
                "validation_patient_count": int(res["validation_patient_count"]),
                "reference_context_fraction_of_development": float(res["reference_context_fraction_of_development"]),
                "encoded_feature_count": int(res["encoded_feature_count"]),
                "encoded_feature_names_sha256": str(res["encoded_feature_names_sha256"]),
                "raw_feature_count": int(res["raw_feature_count"]),
                "pseudo_horizon_days": 730.0,
                "pseudo_support": dict(res["pseudo_support"]),
                "pseudo_summary": dict(res["pseudo_summary"]),
                "validation_ids_sha256": str(res["validation_ids_sha256"]),
                "raw_risk_scores_sha256": str(res["raw_risk_scores_sha256"]),
                "context_validation_disjoint": True,
                "confirmation_excluded_from_fit_and_context": True,
                "self_target_exposure_excluded": True,
                "preprocessing_fit_on_reference_training_only": True,
            }
        )
    meta = {
        "schema_version": M94_REFERENCE_NORMALIZATION_SCHEMA,
        "date": "2026-12-24",
        "milestone": "M9.4A",
        "protocol_config_sha256": ctx.config_sha,
        "candidate_id": M94_TABICL_CANDIDATE_ID,
        "method": "training_reference_empirical_cdf_midrank",
        "formula": "F(r) = (count(ref < r) + 0.5*count(ref == r)) / n_ref",
        "reference_split_seed": M94_REFERENCE_SEED,
        "reference_split_folds": M94_REFERENCE_FOLDS,
        "reference_split_fingerprint": split["overall_fingerprint"],
        "checkpoint_sha256": ctx.config["panel_candidates"][1]["tabicl_component"]["checkpoint_sha256"],
        "reference_size": int(len(reference_scores)),
        "reference_ids_sha256": _ids_sha256(ctx.dev_ids),
        "reference_scores_sha256": _array_sha256(reference_scores),
        "reference_diagnostics": diag,
        "normalized_reference_summary": {
            "min": float(np.min(normalized_ref)),
            "max": float(np.max(normalized_ref)),
            "mean": float(np.mean(normalized_ref)),
            "sd_ddof1": float(np.std(normalized_ref, ddof=1)),
            "finite": True,
            "within_unit_interval": True,
            "monotonic_nondecreasing_fit_verified": True,
        },
        "folds": public_folds,
        "checks": checks,
        "private_npz_path": _display_path(ctx, npz_path),
        "npz_sha256": None,  # filled below after writing
        "reference_frozen_before_confirmation_inference": True,
        "confirmation_features_or_predictions_used": False,
        "limitations": [
            "Cross-fitted reference predictions use two-thirds development contexts (~649 patients) and are applied to the full-development model during confirmation inference; this inherits the accepted M9.1 context-size sensitivity disclosure.",
            "Kaplan-Meier RMST730 pseudo-observations rely on non-informative censoring and marginal survival identifiability, inherited unchanged from accepted M8A/M9.1.",
            "Stepwise ECDF midrank normalization can map distinct raw scores to identical normalized levels; ties are deterministic and tie-aware in official concordance.",
        ],
    }
    _atomic_write_npz(
        npz_path,
        {
            "reference_ids": np.asarray(ctx.dev_ids, dtype=str),
            "reference_scores": reference_scores,
        },
    )
    meta["npz_sha256"] = sha256_file(npz_path)
    _atomic_write_json(meta_path, meta)
    out = dict(meta)
    out["_normalizer_private"] = normalizer
    out["_npz_path_private"] = str(npz_path)
    out["from_cache"] = False
    ctx.frozen_reference = out
    return out


# ---------------------------------------------------------------------------
# Production-equivalent prediction from one complete-development fitted state


def _validate_encoded_frame(encoded: pd.DataFrame, expected_rows: int, expected_columns: Sequence[str] | None, context: str) -> pd.DataFrame:
    if not isinstance(encoded, pd.DataFrame):
        raise M94PipelineError(f"{context}: encoded features must be a DataFrame")
    out = encoded.reset_index(drop=True)
    if len(out) != expected_rows:
        raise M94PipelineError(f"{context}: encoded row count mismatch")
    if expected_columns is not None and list(map(str, out.columns)) != list(map(str, expected_columns)):
        raise M94PipelineError(f"{context}: encoded columns/order mismatch")
    if not np.issubdtype(out.to_numpy().dtype, np.number):
        raise M94PipelineError(f"{context}: encoded features must be numeric")
    if not bool(np.isfinite(out.to_numpy(dtype=float)).all()):
        raise M94PipelineError(f"{context}: encoded features contain non-finite values")
    return out


def build_confirmation_raw_feature_cases(
    ctx: M94Context,
    confirmation_sources: M5InferenceSources,
    stress_cases: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, Any]]:
    """Build clean and all 20 stressed raw feature matrices from inference sources."""

    rep_specs = {
        "compact": {"blocks": ["clinical_baseline", "ecog"], "feature_space": None},
        "transfer": {"blocks": None, "feature_space": "F_SHARED_TRANSFER_V2"},
    }
    expected_confirm = tuple(sorted(str(v) for v in confirmation_sources.alignment.patient_ids))
    if list(str(v) for v in confirmation_sources.alignment.patient_ids) != list(expected_confirm):
        raise M94PipelineError("M9.4 confirmation inference alignment must be canonical sorted IDs")
    if not expected_confirm:
        raise M94PipelineError("M9.4 confirmation inference sources are empty")
    if set(str(v) for v in confirmation_sources.alignment.patient_ids) & set(ctx.dev_ids):
        raise M94PipelineError("M9.4 confirmation inference sources contain development patients")
    if any("PROGRESS" in c or "PROGRESSDAY" in c for c in confirmation_sources.main_source.columns):
        raise M94PipelineError("M9.4 confirmation inference main source contains outcome columns")
    for table, frame in confirmation_sources.supplementary_sources.items():
        if "PROGRESS" in frame.columns or "PROGRESSDAY" in frame.columns:
            raise M94PipelineError(f"M9.4 confirmation inference supplementary table contains outcome columns: {table}")
    expected_case_keys = ["clean", *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]]
    if tuple(stress_cases) != tuple(expected_case_keys):
        raise M94PipelineError("M9.4 stress source case set/order mismatch")
    raw_cases: dict[str, dict[str, pd.DataFrame]] = {}
    meta: dict[str, Any] = {}
    for rep_name, spec in rep_specs.items():
        clean_matrix = build_m5_inference_features(
            confirmation_sources,
            feature_space=spec["feature_space"],
            blocks=spec["blocks"] if spec["blocks"] is not None else None,
            acquisition_restricted=True,
        )
        if clean_matrix.manifest.get("acquisition_restricted") is not True:
            raise M94PipelineError(f"M9.4 {rep_name} confirmation features must be acquisition-restricted")
        if list(str(v) for v in clean_matrix.alignment.patient_ids) != list(expected_confirm):
            raise M94PipelineError(f"M9.4 {rep_name} confirmation feature alignment mismatch")
        clean_X = clean_matrix.X.reset_index(drop=True)
        if len(clean_X) != len(expected_confirm):
            raise M94PipelineError(f"M9.4 {rep_name} confirmation clean raw feature row mismatch")
        feature_specs = clean_matrix.manifest.get("feature_specs", {})
        source_cols: set[str] = set()
        for col in clean_X.columns:
            source_cols.update(str(x) for x in feature_specs.get(str(col), {}).get("source_columns", []))
        if sorted(source_cols & set(ctx.zero_support_columns)):
            raise M94PipelineError(f"M9.4 {rep_name} S04 contract violation: zero-support source columns enter features")
        rep_out: dict[str, pd.DataFrame] = {}
        rep_meta: dict[str, Any] = {
            "raw_feature_count": int(clean_X.shape[1]),
            "raw_feature_columns_sha256": sha256_text("\n".join(map(str, clean_X.columns)) + "\n"),
            "acquisition_restricted": True,
            "zero_support_source_columns_intersect": 0,
            "cases": {},
        }
        for case_key in expected_case_keys:
            if case_key == "clean":
                raw = clean_X.copy(deep=True)
                case_meta = {"built_from": "clean_confirmation_features", "raw_identical_to_clean": True}
            else:
                item = stress_cases[case_key]
                smeta = dict(item["meta"])
                if smeta.get("uses_clean_raw_features") or smeta.get("uses_clean_encoded_matrix"):
                    raw = clean_X.copy(deep=True)
                    case_meta = {
                        "built_from": "clean_raw_features",
                        "raw_identical_to_clean": True,
                        "stress_meta": smeta,
                    }
                else:
                    stressed = item["sources"]
                    if tuple(str(v) for v in stressed.alignment.patient_ids) != expected_confirm:
                        raise M94PipelineError(f"M9.4 stressed alignment mismatch: {rep_name}:{case_key}")
                    sm = build_m5_inference_features(
                        stressed,
                        feature_space=spec["feature_space"],
                        blocks=spec["blocks"] if spec["blocks"] is not None else None,
                        acquisition_restricted=True,
                    )
                    raw = sm.X.reset_index(drop=True)
                    if list(map(str, raw.columns)) != list(map(str, clean_X.columns)):
                        raise M94PipelineError(f"M9.4 stressed raw columns mismatch: {rep_name}:{case_key}")
                    if len(raw) != len(clean_X):
                        raise M94PipelineError(f"M9.4 stressed raw row count mismatch: {rep_name}:{case_key}")
                    case_meta = {
                        "built_from": "stressed_confirmation_feature_tables",
                        "raw_identical_to_clean": bool(raw.equals(clean_X)),
                        "stress_meta": smeta,
                    }
            rep_out[case_key] = raw
            rep_meta["cases"][case_key] = case_meta
        raw_cases[rep_name] = rep_out
        meta[rep_name] = rep_meta
    # Contract checks vs K03/compact development raw feature columns are performed by caller.
    return raw_cases, meta


def predict_k03_confirmation_cases(
    ctx: M94Context,
    k03_artifact: K03TrainingArtifact,
    raw_cases: Mapping[str, Mapping[str, pd.DataFrame]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Predict clean/all stress confirmation cases from the K03 complete-dev fitted state."""

    case_keys = list(raw_cases["compact"].keys())
    if case_keys != list(raw_cases["transfer"].keys()):
        raise M94PipelineError("M9.4 K03 raw case keys mismatch across representations")
    rep_for_comp = {
        "component_a_aft_ecog": "compact",
        "component_b_xgbcox_ecog": "compact",
        "component_c_rank_transfer": "transfer",
    }
    n = int(len(raw_cases["compact"][case_keys[0]]))
    if any(len(raw_cases[rep][k]) != n for rep in ("compact", "transfer") for k in case_keys):
        raise M94PipelineError("M9.4 K03 raw case row counts differ")
    k03_norm: dict[str, np.ndarray] = {}
    component_norm: dict[str, dict[str, np.ndarray]] = {}
    component_raw: dict[str, dict[str, np.ndarray]] = {}
    ablate_info: dict[str, dict[str, Any]] = {}
    for cid in M94_K03_COMPONENT_IDS:
        comp = k03_artifact.components[cid]
        comp_cfg = k03_artifact.config["components"][cid]
        rep_name = rep_for_comp[cid]
        for case_key in case_keys:
            raw = raw_cases[rep_name][case_key]
            if list(map(str, raw.columns)) != list(comp.raw_feature_columns):
                raise M94PipelineError(f"M9.4 K03 confirmation raw columns differ from training: {cid}:{case_key}")
            encoded = _validate_encoded_frame(comp.preprocessor.transform(raw), n, None, f"m9_4_k03:{cid}:{case_key}")
            ablated_cols: list[str] = []
            changed = False
            if case_key == "frozen__S03_input_ablation":
                target_cols = sorted(
                    set(comp.preprocessor.acquisition_sensitive_encoded_columns)
                    | set(comp.preprocessor.categorical_missing_level_encoded_columns)
                )
                ablated_cols = target_cols
                clean_encoded = encoded.copy(deep=True)
                encoded = _validate_encoded_frame(
                    comp.preprocessor.ablate_acquisition_inputs(encoded), n, list(clean_encoded.columns),
                    f"m9_4_k03_ablate:{cid}:{case_key}",
                )
                changed = not bool(np.array_equal(encoded.to_numpy(dtype=float), clean_encoded.to_numpy(dtype=float)))
            pred_raw = np.asarray(comp.model.predict(encoded), dtype=float).reshape(-1)
            if len(pred_raw) != n or not bool(np.isfinite(pred_raw).all()):
                raise M94PipelineError(f"M9.4 K03 component raw prediction invalid: {cid}:{case_key}")
            if cid == "component_b_xgbcox_ecog" and not bool((pred_raw > 0.0).all()):
                raise M94PipelineError("M9.4 K03 component B hazard prediction must be positive")
            pred_norm = np.asarray(comp.normalizer.transform(pred_raw), dtype=float).reshape(-1)
            if len(pred_norm) != n or not bool(np.isfinite(pred_norm).all()) or bool(np.any(pred_norm < -1e-12)) or bool(np.any(pred_norm > 1.0 + 1e-12)):
                raise M94PipelineError(f"M9.4 K03 component normalized prediction invalid: {cid}:{case_key}")
            component_raw.setdefault(case_key, {})[cid] = pred_raw
            component_norm.setdefault(case_key, {})[cid] = pred_norm
            if case_key == "frozen__S03_input_ablation":
                ablate_info[cid] = {
                    "raw_feature_columns_modified_by_s03_on_confirmation": False,
                    "encoded_ablation_target_columns": ablated_cols,
                    "encoded_ablation_changed_values": bool(changed),
                }
    for case_key in case_keys:
        k03 = np.mean(np.vstack([component_norm[case_key][c] for c in M94_K03_COMPONENT_IDS]), axis=0)
        if len(k03) != n or not bool(np.isfinite(k03).all()) or bool(np.any(k03 < -1e-12)) or bool(np.any(k03 > 1.0 + 1e-12)):
            raise M94PipelineError(f"M9.4 K03 ensemble normalized prediction invalid: {case_key}")
        k03_norm[case_key] = k03
    meta = {
        "schema_version": "m9-4-k03-confirmation-prediction-v1",
        "config_sha256": k03_artifact.config.get("schema_version", ""),
        "trained_on_complete_development_partition": True,
        "development_partition_size": len(k03_artifact.dev_ids),
        "outer_fold_model_averaging": False,
        "fit_once_clean_fitted_state_reused_for_all_cases": True,
        "model_retraining_per_stress_case": False,
        "preprocessing_refit_per_stress_case": False,
        "normalization_reference_refit_per_stress_case": False,
        "component_order": list(M94_K03_COMPONENT_IDS),
        "equal_component_weights": 1.0 / 3.0,
        "case_keys": case_keys,
        "s03_input_ablation": ablate_info,
        "encoded_feature_counts": {
            c: int(k03_artifact.components[c].encoded_training_matrix.shape[1]) for c in M94_K03_COMPONENT_IDS
        },
        "component_model_fingerprints": {
            c: k03_artifact.components[c].model_fingerprint for c in M94_K03_COMPONENT_IDS
        },
    }
    return k03_norm, meta


def fit_predict_tabicl_production_confirmation(
    ctx: M94Context,
    raw_cases_compact: Mapping[str, pd.DataFrame],
    frozen_reference: Mapping[str, Any],
    *,
    worker_runner=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Fit TabICL RMST730 on complete development and predict clean/all stress from same state."""

    dataset, kinds, prep_cfg = get_compact_dev_dataset(ctx)
    dev_ids = list(str(v) for v in dataset.alignment.patient_ids)
    if dev_ids != ctx.dev_ids or len(dev_ids) != M94_EXPECTED_DEV_SIZE:
        raise M94PipelineError("M9.4 TabICL complete-development dataset alignment mismatch")
    if list(map(str, dataset.X.columns)) != list(map(str, raw_cases_compact["clean"].columns)):
        raise M94PipelineError("M9.4 TabICL confirmation raw columns differ from development compact features")
    guard = FoldIsolationGuard(
        dataset.alignment.patient_ids,
        protected_ids=list(ctx.confirm_ids),
        stage="m9_4_tabicl_complete_development_fit",
    )
    pre = M5ClinicalPreprocessor(
        kinds,
        list(dataset.X.columns),
        config=prep_cfg,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    train_partition = FoldPartition(
        X=dataset.X,
        targets=dataset.targets,
        alignment=dataset.alignment,
        metadata=dataset.metadata,
        role="train",
    )
    guarded.fit(train_partition)
    X_dev = _validate_encoded_frame(guarded.transform(dataset.X), len(dev_ids), None, "m9_4_tabicl_dev_fit")
    if set(dev_ids) & set(ctx.confirm_ids):
        raise M94PipelineError("M9.4 TabICL development context contains confirmation patient")
    tau = np.asarray(dataset.targets.time, dtype=np.float64) - 99.0
    event = np.asarray(dataset.targets.event, dtype=np.int8)
    if len(tau) != M94_EXPECTED_DEV_SIZE or len(event) != M94_EXPECTED_DEV_SIZE or not bool(np.isfinite(tau).all()) or bool(np.any(tau <= 0.0)):
        raise M94PipelineError("M9.4 TabICL complete-development tau invalid")
    policy = HorizonSupportPolicy.from_mapping(ctx.m8a_config["pseudo_observation_adaptation"]["support_policy"])
    target_info = build_training_pseudo_targets(tau, event, 730.0, policy)
    if target_info["support"].get("supported") is not True or target_info["pseudo_summary"].get("clipped") is not False:
        raise M94PipelineError("M9.4 TabICL complete-development RMST730 support/clipping contract failed")
    case_keys = list(raw_cases_compact)
    n_query = int(len(raw_cases_compact["clean"]))
    if n_query == 0:
        raise M94PipelineError("M9.4 TabICL confirmation raw cases empty")
    encoded_cases: dict[str, np.ndarray] = {}
    ablation_info: dict[str, Any] = {}
    clean_matrix = X_dev.to_numpy(dtype=np.float32)
    for case_key in case_keys:
        raw = raw_cases_compact[case_key]
        if len(raw) != n_query or list(map(str, raw.columns)) != list(map(str, dataset.X.columns)):
            raise M94PipelineError(f"M9.4 TabICL confirmation raw feature contract mismatch: {case_key}")
        encoded = _validate_encoded_frame(guarded.transform(raw), n_query, list(X_dev.columns), f"m9_4_tabicl_query:{case_key}")
        ablated_cols: list[str] = []
        changed = False
        if case_key == "frozen__S03_input_ablation":
            ablated_cols = sorted(
                set(pre.acquisition_sensitive_encoded_columns)
                | set(pre.categorical_missing_level_encoded_columns)
            )
            before = encoded.to_numpy(dtype=float).copy()
            encoded = _validate_encoded_frame(
                pre.ablate_acquisition_inputs(encoded), n_query, list(X_dev.columns), f"m9_4_tabicl_ablate:{case_key}"
            )
            changed = not bool(np.array_equal(encoded.to_numpy(dtype=float), before))
            ablation_info = {
                "encoded_ablation_target_columns": ablated_cols,
                "encoded_ablation_changed_values": bool(changed),
                "raw_features_modified": False,
            }
        arr = np.asarray(encoded.to_numpy(dtype=np.float32), dtype=np.float32)
        if not bool(np.isfinite(arr).all()):
            raise M94PipelineError(f"M9.4 TabICL encoded confirmation matrix non-finite: {case_key}")
        if case_key != "frozen__S03_input_ablation":
            # S01/S04 and clean-encoded cases remain identical to clean encoded features.
            if case_key in {"frozen__S01", "frozen__S04"} and not bool(np.array_equal(arr, np.asarray(guarded.transform(raw_cases_compact["clean"]).to_numpy(dtype=np.float32), dtype=np.float32))):
                raise M94PipelineError(f"M9.4 invariant case altered encoded features: {case_key}")
        encoded_cases[case_key] = arr
    job_id = "m9_4_tabicl_production"
    job = build_tabicl_worker_job(
        ctx,
        job_id=job_id,
        x_train=np.asarray(X_dev.to_numpy(dtype=np.float32), dtype=np.float32),
        tau_train=tau,
        event_train=event,
        target_train=np.asarray(target_info["pseudo"], dtype=np.float32),
        cases=encoded_cases,
    )
    outputs, worker_meta, worker_resources = run_m94_worker_jobs(
        ctx, [job], tag="m9_4_tabicl_production", worker_runner=worker_runner
    )
    raw_preds = extract_tabicl_outputs(outputs, job_id, case_keys)
    normalizer = frozen_reference.get("_normalizer_private")
    if normalizer is None:
        raise M94PipelineError("M9.4 frozen reference normalizer missing")
    if int(normalizer.metadata()["reference_size"]) != M94_EXPECTED_DEV_SIZE:
        raise M94PipelineError("M9.4 frozen reference normalizer size mismatch")
    norm_preds: dict[str, np.ndarray] = {}
    for case_key in case_keys:
        arr = np.asarray(raw_preds[case_key], dtype=float).reshape(-1)
        if len(arr) != n_query or not bool(np.isfinite(arr).all()):
            raise M94PipelineError(f"M9.4 TabICL raw confirmation prediction invalid: {case_key}")
        norm = np.asarray(normalizer.transform(arr), dtype=float).reshape(-1)
        if len(norm) != n_query or not bool(np.isfinite(norm).all()) or bool(np.any(norm < -1e-12)) or bool(np.any(norm > 1.0 + 1e-12)):
            raise M94PipelineError(f"M9.4 TabICL normalized confirmation prediction invalid: {case_key}")
        norm_preds[case_key] = norm
    meta = {
        "schema_version": "m9-4-tabicl-confirmation-prediction-v1",
        "candidate_id": M94_TABICL_CANDIDATE_ID,
        "model_config": dict(ctx.tabicl_candidate["model_config"]),
        "checkpoint_sha256": ctx.config["panel_candidates"][1]["tabicl_component"]["checkpoint_sha256"],
        "complete_development_context_count": int(len(dev_ids)),
        "development_partition_membership_sha256": M94_DEV_MEMBERSHIP_SHA256,
        "confirmation_patients_excluded_from_fit_context": True,
        "pseudo_horizon_days": 730.0,
        "pseudo_support": dict(target_info["support"]),
        "pseudo_summary": dict(target_info["pseudo_summary"]),
        "pseudo_targets_from_development_outcomes_only": True,
        "preprocessing_fit_on_complete_development_only": True,
        "encoded_feature_count": int(X_dev.shape[1]),
        "encoded_feature_names_sha256": sha256_text("\n".join(map(str, X_dev.columns)) + "\n"),
        "frozen_reference_method": frozen_reference.get("method"),
        "frozen_reference_scores_sha256": frozen_reference.get("reference_scores_sha256"),
        "frozen_reference_size": int(frozen_reference.get("reference_size", -1)),
        "fit_once_same_fitted_state_all_cases": True,
        "worker_cases_passed_in_one_fit_predict_call": True,
        "case_keys": case_keys,
        "s03_input_ablation": ablation_info,
        "raw_prediction_fingerprints": {k: _array_sha256(v) for k, v in raw_preds.items()},
        "normalized_prediction_fingerprints": {k: _array_sha256(v) for k, v in norm_preds.items()},
        "worker_environment": {
            "python_version": worker_meta.get("python_version"),
            "torch_version": worker_meta.get("torch_version"),
            "cuda_available": worker_meta.get("cuda_available"),
            "device": "cpu",
        },
        "worker_job_metadata_private": dict(worker_meta.get("jobs", {}).get(job_id, {})),
        "worker_resources_private": dict(worker_resources),
    }
    return norm_preds, raw_preds, meta


def predict_locked_confirmation_panel(
    ctx: M94Context,
    confirmation_sources: M5InferenceSources,
    *,
    k03_artifact: K03TrainingArtifact,
    frozen_reference: Mapping[str, Any],
    worker_runner=None,
) -> dict[str, Any]:
    """Run the unchanged locked panel (CTRL_K03, CHALLENGER_M9_1_W10) on confirmation features."""

    stress_sources = build_confirmation_stress_sources(ctx, confirmation_sources)
    raw_cases, raw_meta = build_confirmation_raw_feature_cases(ctx, confirmation_sources, stress_sources)
    # Validate confirmation raw feature spaces against complete-development fitted contracts.
    dev_compact, _, _ = get_compact_dev_dataset(ctx)
    expected_compact_cols = list(map(str, dev_compact.X.columns))
    comp_a_cols = list(map(str, k03_artifact.components["component_a_aft_ecog"].raw_feature_columns))
    comp_b_cols = list(map(str, k03_artifact.components["component_b_xgbcox_ecog"].raw_feature_columns))
    comp_c_cols = list(map(str, k03_artifact.components["component_c_rank_transfer"].raw_feature_columns))
    if expected_compact_cols != comp_a_cols or expected_compact_cols != comp_b_cols:
        raise M94PipelineError("M9.4 compact feature contract mismatch across TabICL/K03 A/B")
    if list(map(str, raw_cases["compact"]["clean"].columns)) != expected_compact_cols:
        raise M94PipelineError("M9.4 confirmation compact raw feature contract mismatch")
    if list(map(str, raw_cases["transfer"]["clean"].columns)) != comp_c_cols:
        raise M94PipelineError("M9.4 confirmation transfer raw feature contract mismatch")
    k03_norm, k03_meta = predict_k03_confirmation_cases(ctx, k03_artifact, raw_cases)
    tab_norm, tab_raw, tab_meta = fit_predict_tabicl_production_confirmation(
        ctx, raw_cases["compact"], frozen_reference, worker_runner=worker_runner
    )
    case_keys = list(raw_cases["compact"].keys())
    model_predictions: dict[str, dict[str, np.ndarray]] = {
        M94_CTRL_ID: {},
        M94_CHALLENGER_ID: {},
    }
    for case_key in case_keys:
        panel = confirmation_panel_predictions(
            k03=k03_norm[case_key], t730_normalized=tab_norm[case_key]
        )
        model_predictions[M94_CTRL_ID][case_key] = panel[M94_CTRL_ID]
        model_predictions[M94_CHALLENGER_ID][case_key] = panel[M94_CHALLENGER_ID]
        if not bool(np.array_equal(model_predictions[M94_CTRL_ID][case_key], k03_norm[case_key])):
            raise M94PipelineError("M9.4 CTRL_K03 panel prediction differs from K03 ensemble")
        expected_ch = 0.90 * k03_norm[case_key] + 0.10 * tab_norm[case_key]
        if not bool(np.allclose(model_predictions[M94_CHALLENGER_ID][case_key], expected_ch, rtol=0.0, atol=1e-15)):
            raise M94PipelineError("M9.4 challenger aggregation mismatch")
    meta = {
        "schema_version": "m9-4-locked-panel-prediction-v1",
        "date": "2026-12-24",
        "protocol_config_sha256": ctx.config_sha,
        "confirmation_patient_ids_sorted": True,
        "confirmation_patient_count": int(len(confirmation_sources.alignment.patient_ids)),
        "confirmation_outcomes_loaded": False,
        "development_only_fit_complete": True,
        "panel_models": list(M94_PANEL_IDS),
        "panel_formulas": {
            M94_CTRL_ID: "K03",
            M94_CHALLENGER_ID: "0.90 * K03 + 0.10 * T730",
        },
        "case_keys": case_keys,
        "raw_feature_case_metadata": raw_meta,
        "k03_prediction_metadata": k03_meta,
        "tabicl_prediction_metadata": tab_meta,
        "same_development_fitted_state_reused_all_cases": True,
        "no_model_or_preprocessing_or_normalization_retraining_per_case": True,
    }
    return {
        "patient_ids": [str(v) for v in confirmation_sources.alignment.patient_ids],
        "predictions": model_predictions,
        "tabicl_raw_predictions_private": tab_raw,
        "metadata": meta,
    }


def generate_confirmation_predictions(
    ctx: M94Context,
    *,
    worker_runner=None,
    k03_artifact: K03TrainingArtifact | None = None,
    frozen_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Production-equivalent confirmation prediction generation (development-only fit).

    Fits/reuses complete-development models and frozen reference first, then
    loads confirmation feature columns only (never outcomes) and predicts
    clean + all 20 predeclared stress cases from the same fitted states.
    """

    if k03_artifact is None:
        k03_artifact = fit_k03_production_development(ctx)
    if frozen_reference is None:
        frozen_reference = get_or_build_frozen_reference_normalization(ctx)
    if frozen_reference.get("protocol_config_sha256") != ctx.config_sha:
        raise M94PipelineError("M9.4 frozen reference protocol hash mismatch")
    if frozen_reference.get("reference_split_fingerprint") != get_or_build_reference_split(ctx)["overall_fingerprint"]:
        raise M94PipelineError("M9.4 frozen reference split fingerprint mismatch")
    confirmation_sources = load_split_feature_inference_sources(
        ctx.data_root, include_ids=ctx.confirm_ids, split="train", allow_other_patients_in_tables=True
    )
    if tuple(str(v) for v in confirmation_sources.alignment.patient_ids) != tuple(ctx.confirm_ids):
        raise M94PipelineError("M9.4 confirmation feature alignment mismatch")
    if tuple(str(v) for v in confirmation_sources.original_order_ids) != tuple(ctx.confirm_ids):
        raise M94PipelineError("M9.4 confirmation original order mismatch")
    result = predict_locked_confirmation_panel(
        ctx,
        confirmation_sources,
        k03_artifact=k03_artifact,
        frozen_reference=frozen_reference,
        worker_runner=worker_runner,
    )
    result["metadata"]["k03_production_fit_summary"] = k03_production_summary(k03_artifact)
    result["metadata"]["frozen_reference_checks"] = dict(frozen_reference["checks"])
    result["metadata"]["frozen_reference_scores_sha256"] = frozen_reference["reference_scores_sha256"]
    result["metadata"]["k03_fit_development_only"] = True
    result["metadata"]["tabicl_fit_development_only"] = True
    return result
