"""M16 CPU-only joint longitudinal health-state and empirical Bayes campaign runner.

Executes:
- Stage A outcome-independent longitudinal support audit (development patients only).
- Stage B locked latent-model specification report.
- Mandatory numerical/integrity verification on synthetic fixtures.
- Stage C outcome-independent measurement reconstruction gate on five frozen
  repeat-2027 outer folds. Population models are fitted strictly on outer-training
  patients; held-out latest distinct-day measurements are forecast from strictly
  earlier observations only.

If the Stage C gate fails, Stages D/E1/E2 are NOT activated and are recorded
explicitly as such; no survival model is fitted or evaluated. All patient-level
raw forecasts/fitted artifacts stay in ignored artifacts/m16/; committed reports
are aggregate-only without patient identifiers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)

import numpy as np

from novartis_pfs.m16.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALLOWED_STOP_CONDITIONS,
    CHANNELS,
    CHANNEL_ORIENTATION,
    COV_MIN_EIGENVALUE,
    COV_PRIOR_DIAG,
    COV_SHRINKAGE,
    DAY_MAX,
    DAY_MIN,
    DAY_SCALE,
    ECOG_ORDINAL_RMSE_MAX_RELATIVE_DEGRADATION,
    ECOG_STANDARDIZED_RMSE_MAX_RELATIVE_DEGRADATION,
    EM_CONVERGENCE_TOLERANCE,
    EM_LOGLIK_TOLERANCE,
    EXPECTED_DELIVERABLES,
    FIXED_EFFECT_RIDGE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    INDEPENDENT_BASIS,
    INDEPENDENT_SUMMARIES,
    JOINT_BASIS,
    JOINT_SUMMARIES,
    JOINT_IMPROVEMENT_MIN_RELATIVE,
    MAX_EM_ITERATIONS,
    MIN_FOLDS_JOINT_BETTER_THAN_BEST_SIMPLE,
    MIN_QOL_CHANNELS_WITH_SUPPORT,
    MIN_TOTAL_ELIGIBLE_FORECASTS,
    PANEL_ORDER,
    QOL_CHANNELS,
    REQUIRE_ECOG_FORECAST_SUPPORT,
    SIGMA2_FLOOR,
    SIGMA2_PRIOR_INIT,
    STAGE_C_FOLDS,
    M16ConfigError,
    M16_IMPLEMENTATION_VERSION,
    M16_MILESTONE,
    M16_REPORT_SCHEMA,
    M16_STARTING_CHECKPOINT,
    canonical_json,
    load_m16_config,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m16.eb import IndependentEBModel, JointEBModel
from novartis_pfs.m16.longitudinal import (
    build_longitudinal_support_audit,
    build_measurement_observations,
    load_raw_tables,
)
from novartis_pfs.m16.reconstruction import (
    ReconstructionError,
    evaluate_stage_c_gate,
    fit_population_trend,
    forecast_fold,
)
from novartis_pfs.m16.store import M16CheckpointError, M16Store, atomic_write_json, atomic_write_text, load_json
from novartis_pfs.m16.verify import run_numerical_verification
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

REPORT_DATE = "2026-12-28"


class M16ExperimentError(RuntimeError):
    """Invalid M16 campaign execution or contract failure."""


class M16IntegrityError(M16ExperimentError):
    """Protected-evidence or frozen-partition integrity failure."""


@dataclass
class M16Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    raw_tables: dict[str, Any]
    observations: Any
    handling_meta: dict[str, Any]
    store: M16Store
    timings: dict[str, float] = field(default_factory=dict)
    cache_hits: list[str] = field(default_factory=list)
    cache_misses: list[str] = field(default_factory=list)


class M16BudgetStop(M16ExperimentError):
    """Wall budget exceeded; checksums make completed folds resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "xgboost"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m16_implementation_version"] = M16_IMPLEMENTATION_VERSION
    return versions


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise M16ExperimentError("Non-finite numeric value in aggregate report")
        return float(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    raise M16ExperimentError(f"Unsupported report value type: {type(value).__name__}")


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integ = config["integrity_requirements"]
    mismatches: list[str] = []
    preserved = dict(integ["preserved_tracked_files_sha256"])
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in preserved.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    raw = dict(integ["raw_csv_files_sha256"])
    for rel, expected in raw.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for section in ("m15_reports_sha256", "m14b_reports_sha256", "private_reference_artifacts_sha256"):
        for rel, expected in dict(integ.get(section, {})).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != expected:
                mismatches.append(rel)
    for key in ("m3_config_sha256", "k03_config_sha256"):
        rel = integ.get(key.replace("_sha256", "_path"))
        if rel is not None:
            p = root / rel
            if p.is_file() and sha256_file(p) != integ[key]:
                mismatches.append(rel)
    if mismatches:
        raise M16IntegrityError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}"
        )
    if bool(integ.get("submission_csv_must_be_absent", True)) and (root / "submission.csv").exists():
        raise M16IntegrityError("Repository-root submission.csv must be absent")
    return {
        "protected_tracked_files_verified": len(preserved),
        "raw_csv_files_verified": len(raw),
        "m15_reports_verified": len(dict(integ.get("m15_reports_sha256", {}))),
        "m14b_reports_verified": len(dict(integ.get("m14b_reports_sha256", {}))),
        "private_reference_artifacts_verified": len(dict(integ.get("private_reference_artifacts_sha256", {}))),
    }


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_joint_longitudinal_modeling.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16",
) -> M16Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m16_config(cfg_path)
    verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M16_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    store = M16Store(art, fingerprint, config_sha)
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    contract, bundle = verify_frozen_m3_framework(
        data,
        root / config["validation"]["m3_config_path"],
        root / config["validation"]["m3_fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != int(config["validation"]["development_partition_size"]):
        raise M16ExperimentError("Development partition size mismatch")
    if len(confirm_ids) != int(config["validation"]["confirmation_partition_size"]):
        raise M16ExperimentError("Confirmation partition size mismatch")
    if set(dev_ids) & set(confirm_ids):
        raise M16ExperimentError("Development and confirmation partitions overlap")
    for path_key, sha_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / config["validation"][path_key]
        if sha256_file(p) != config["validation"][sha_key]:
            raise M16IntegrityError(f"M3 validation file hash mismatch: {path_key}")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "fingerprint": str(fold.fingerprint),
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M16IntegrityError("Frozen fold count mismatch")
    for key in STAGE_C_FOLDS:
        if key not in fold_index:
            raise M16IntegrityError(f"Required Stage C fold absent: {key}")
    raw_tables = load_raw_tables(data, dev_ids)
    observations, handling_meta = build_measurement_observations(raw_tables, dev_ids)
    return M16Context(
        repo_root=root,
        data_root=data,
        artifacts_root=art,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        fold_index=fold_index,
        raw_tables=raw_tables,
        observations=observations,
        handling_meta=handling_meta,
        store=store,
    )


def _base_report(context: M16Context) -> dict[str, Any]:
    return {
        "schema_version": M16_REPORT_SCHEMA,
        "milestone": M16_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M16_STARTING_CHECKPOINT,
        "experiment_fingerprint": context.fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def build_stage_a_report(context: M16Context) -> dict[str, Any]:
    report = build_longitudinal_support_audit(
        raw_tables=context.raw_tables,
        observations=context.observations,
        dev_ids=context.dev_ids,
        handling_meta=context.handling_meta,
    )
    report = dict(report)
    report.update(_base_report(context))
    report["schema_version"] = "m16-longitudinal-support-audit-v1"
    report["status"] = "COMPLETE"
    report["scope"] = {
        "development_patients_only": True,
        "n_development_patients": len(context.dev_ids),
        "confirmation_partition_accessed": False,
        "no_survival_outcomes_used": True,
        "authorized_pre_landmark_records_only": True,
    }
    return _jsonable(report)


def build_latent_model_specification(context: M16Context) -> dict[str, Any]:
    spec = {
        **_base_report(context),
        "schema_version": "m16-latent-model-specification-v1",
        "status": "LOCKED_BEFORE_SURVIVAL_EVALUATION",
        "spectrum": {
            "primary_channels": list(CHANNELS),
            "qol_channels": list(QOL_CHANNELS),
            "day_window_inclusive": [DAY_MIN, DAY_MAX],
            "day_time_scale": "t_ij = actual_observation_day / 99",
            "actual_observation_days_preserved": True,
            "no_moved_fabricated_or_extrapolated_records": True,
            "accepted_conflict_handling": context.config["measurement_contract"]["conflict_handling"],
            "orientation_map": CHANNEL_ORIENTATION,
            "orientation_caveat": "Orientation is a fixed modeling convention chosen so higher oriented values represent poorer functional health or greater symptom burden; it is not proof of clinical equivalence or causality.",
            "ecog_ordinal_approximation_explicit": True,
        },
        "standardization": {
            "training_only": True,
            "per_channel_mean_std": "oriented_value standardized with training observation mean and population sd (ddof=0), fixed floor 1e-8",
            "validation_or_stress_never_refit": True,
        },
        "models": {
            "B1_independent_empirical_bayes": {
                "formula": context.config["eb_models"]["independent_model_formula"],
                "per_channel": True,
                "random_effects": "(b_im0, b_im1) ~ N(0, D_m) fitted per channel",
                "residual_noise": "channel-specific sigma_m^2",
                "fit_method": context.config["eb_models"]["fit_method"],
                "posterior": "deterministic Gaussian posterior using the patient's available observations only and actual observation times",
                "summaries_recorded": list(INDEPENDENT_SUMMARIES),
                "downstream_independent_basis": list(INDEPENDENT_BASIS),
                "redundant_linear_combination_excluded_from_model_input": "indep_day99_level = indep_day0_level + indep_change_through_day99",
                "equal_channel_aggregation": context.config["eb_models"]["equal_channel_convention"],
                "missing_channel_behavior": "population expectation (posterior random-effect mean zero); never treated as observed normal value",
            },
            "B2_joint_empirical_bayes": {
                "formula": context.config["eb_models"]["joint_model_formula"],
                "shared_latent_dimensions": 2,
                "fixed_unit_loadings_after_channel_standardization": True,
                "residual_noise": "channel-specific sigma_m^2",
                "fit_method": context.config["eb_models"]["fit_method"],
                "posterior": "deterministic Gaussian posterior for (b_i0,b_i1) using the patient's available observations across all six channels only and actual observation times",
                "summaries_recorded": list(JOINT_SUMMARIES),
                "downstream_independent_basis": list(JOINT_BASIS),
                "redundant_linear_combination_excluded_from_model_input": "joint_day99_level = joint_day0_level + joint_change_through_day99",
                "missing_channel_behavior": "all-zero history yields population expectation (b=0); channels without observations contribute no observations and are never fabricated",
            },
        },
        "regularization_and_convergence": context.config["eb_models"]["regularization"],
        "regularization_semantics": {
            "covariance_prior_diagonal": list(COV_PRIOR_DIAG),
            "covariance_shrinkage_toward_prior": COV_SHRINKAGE,
            "minimum_covariance_eigenvalue": COV_MIN_EIGENVALUE,
            "residual_variance_floor": SIGMA2_FLOOR,
            "residual_variance_initial": SIGMA2_PRIOR_INIT,
            "fixed_effect_ridge": FIXED_EFFECT_RIDGE,
            "max_em_iterations": MAX_EM_ITERATIONS,
            "convergence_delta_tolerance": EM_CONVERGENCE_TOLERANCE,
            "relative_loglik_tolerance": EM_LOGLIK_TOLERANCE,
        },
        "downstream_usage_contract": {
            "independent_basis": list(INDEPENDENT_BASIS),
            "joint_basis": list(JOINT_BASIS),
            "posterior_uncertainty_diagnostic_only": True,
            "observation_counts_not_primary_predictors": True,
            "visit_frequency_not_primary_predictors": True,
            "missingness_flags_not_primary_predictors": True,
            "observation_day_summaries_not_primary_predictors": True,
            "patient_identifiers_or_technical_proxies_not_predictors": True,
            "training_only_population_parameters": True,
            "target_independent_fitting": True,
        },
        "stage_c_gate_contract": context.config["stage_c_measurement_gate"],
        "stage_d_locked_panel_if_gate_passes": {
            "panel_order": list(PANEL_ORDER),
            "candidate_definitions": context.config["candidate_panel"],
            "matched_control_map": {
                row["candidate_id"]: row.get("matched_control")
                for row in context.config["candidate_panel"]
                if row["candidate_id"] != "REF_K03"
            },
            "survival_modeling": context.config["survival_modeling"],
            "evaluation": context.config["evaluation"],
        },
        "stage_c_outcomes_used": False,
    }
    return _jsonable(spec)


def _fold_cache_key(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def run_stage_c(
    context: M16Context,
    *,
    budget_seconds: float,
    elapsed_before: float,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    payloads: dict[tuple[int, int], dict[str, Any]] = {}
    fold_timings: list[dict[str, Any]] = []
    first_fold_runtime: float | None = None
    stage_start = time.perf_counter()
    for key in STAGE_C_FOLDS:
        meta = context.fold_index[key]
        split_fp = str(meta["expected"]["fingerprint"])
        cached = context.store.load_reconstruction(key, split_fp)
        if cached is not None:
            context.cache_hits.append(_fold_cache_key(key))
            payloads[key] = cached
            fold_timings.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "fit_and_forecast_runtime_seconds": 0.0,
                    "runtime_seconds": 0.0,
                    "from_verified_checkpoint": True,
                    "n_eligible_forecasts": int(cached["fold_summary"]["n_eligible_forecasts"]),
                }
            )
            continue
        if elapsed_before + (time.perf_counter() - stage_start) > budget_seconds:
            raise M16BudgetStop("M16 campaign wall budget exceeded before Stage C fold")
        context.cache_misses.append(_fold_cache_key(key))
        t0 = time.perf_counter()
        train_set = set(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        train_ids = list(meta["train_ids"])
        train_obs = context.observations.loc[context.observations["USUBJID"].astype(str).isin(train_set)].reset_index(drop=True)
        model_indep = IndependentEBModel.fit(train_obs, train_ids)
        model_joint = JointEBModel.fit(train_obs, train_ids)
        population_trend = fit_population_trend(train_obs, train_ids, model_joint.standardization)
        rows, iso = forecast_fold(
            observations=context.observations,
            train_ids=train_ids,
            val_ids=val_ids,
            model_indep=model_indep,
            model_joint=model_joint,
            population_trend=population_trend,
            standardization=model_joint.standardization,
        )
        fit_converged = bool(model_indep.diagnostics["converged"] and model_joint.diagnostics["converged"])
        payload = {
            "n_train_patients": int(len(train_ids)),
            "n_validation_patients": int(len(val_ids)),
            "fold_summary": {"n_eligible_forecasts": int(len(rows))},
            "isolation_checks": iso["isolation_checks"],
            "isolation_checks_passed": bool(iso["isolation_checks_passed"]),
            "fit_converged": fit_converged,
            "model_fit_diagnostics": {
                "independent": model_indep.diagnostics,
                "joint": model_joint.diagnostics,
                "population_trend": population_trend,
            },
            "private_forecast_rows": rows,
        }
        saved = context.store.save_reconstruction(key, split_fp, payload)
        payloads[key] = saved
        dt = float(time.perf_counter() - t0)
        if first_fold_runtime is None:
            first_fold_runtime = dt
        fold_timings.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "fit_and_forecast_runtime_seconds": dt,
                "runtime_seconds": dt,
                "from_verified_checkpoint": False,
                "n_eligible_forecasts": int(len(rows)),
            }
        )
    return payloads, {
        "fold_timings": fold_timings,
        "first_fold_runtime_seconds": first_fold_runtime,
        "stage_c_total_runtime_seconds": float(
            sum(float(x["runtime_seconds"]) for x in fold_timings)
        ),
    }


def _write_report(context: M16Context, relative_path: str, payload: Mapping[str, Any]) -> Path:
    path = context.repo_root / relative_path
    atomic_write_json(path, _jsonable(payload))
    return path


def _conditional_not_activated_report(
    context: M16Context,
    *,
    schema_version: str,
    stage: str,
    gate_sha256: str,
    initiated_by: str,
) -> dict[str, Any]:
    return {
        **_base_report(context),
        "schema_version": schema_version,
        "stage": stage,
        "status": "NOT_ACTIVATED",
        "activated": False,
        "activation_condition": "Stage C outcome-independent measurement reconstruction gate must pass",
        "reason": "Stage C measurement reconstruction gate failed; survival experiments were not launched",
        "stage_c_gate_decision": "STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS",
        "stage_c_gate_report_path": "reports/m16_stage_c_gate.json",
        "stage_c_gate_report_sha256": gate_sha256,
        "survival_experiments_run": False,
        "candidates_evaluated": [],
        "rows": [],
        "initiated_by": initiated_by,
        "stop_condition": "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
    }


def build_markdown_report(
    *,
    context: M16Context,
    stage_a: Mapping[str, Any],
    stage_b: Mapping[str, Any],
    numerical: Mapping[str, Any],
    reconstruction: Mapping[str, Any],
    gate: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    pooled = reconstruction["pooled"]
    models = pooled["models"]
    support = pooled["support_by_channel"]
    folds = reconstruction["folds"]
    lines: list[str] = []
    lines.append("# M16 — Joint Longitudinal Health-State and Empirical Bayes Survival Modeling")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append("**COMPLETE LOCALLY — NEGATIVE MEASUREMENT RECONSTRUCTION GATE**")
    lines.append("")
    lines.append("- Stop condition: `M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION`")
    lines.append("- Stage D / Stage E1 / Stage E2: **NOT ACTIVATED** (explicitly recorded; no survival model was fitted or evaluated)")
    lines.append("- Starting checkpoint: `52a93d873d431906fd984bf7f8c963898be373c7`")
    lines.append(f"- Config: `configs/m16_joint_longitudinal_modeling.json` SHA-256 `{context.config_sha}`")
    lines.append("- Scope: CPU-only, frozen 974-patient development partition only; confirmation partition not accessed; no hidden-test access, external acquisition, GPU, notebook generation, submission, full-data refit or automatic promotion.")
    lines.append("- K03 and K04.1a remain unchanged accepted reference deployment solutions; M15 negative screening accepted and global/conditional stacking research closed.")
    lines.append("")
    lines.append("## Stage A — Longitudinal support audit (outcome-independent)")
    lines.append("")
    lines.append(f"- Development patients: {stage_a['development_patients']}")
    lines.append(f"- Primary channels: `{', '.join(CHANNELS)}` from Day -28 through Day 99 inclusive; actual observation days preserved; no moved/fabricated/extrapolated records.")
    for modality, cov in stage_a["modality_coverage"].items():
        ds = cov["distinct_observation_days_per_patient"]
        lines.append(
            f"- {modality}: {cov['valid_patient_day_observations']} canonical patient-day observations across {cov['patients_with_any_valid_observation']} patients; "
            f"{ds['patients_ge2_distinct_days']} patients with >=2 distinct days; "
            f"baseline (<=Day 0) {cov['baseline_and_followup_availability']['baseline_day_le0_patients']} patients, "
            f"follow-up (>0) {cov['baseline_and_followup_availability']['followup_day_gt0_patients']} patients."
        )
    lines.append(f"- Conflict policy: {stage_a['conflict_and_missing_handling']['conflicting_ecog_patient_days_excluded']} conflicting ECOG patient-day group(s) excluded; QoL same-day median groups applied: {stage_a['conflict_and_missing_handling']['qsv_same_day_median_applied_groups']}; records outside -28..99 excluded: {stage_a['conflict_and_missing_handling']['records_outside_window_excluded']}.")
    lines.append("- Orientation is a fixed modeling convention (higher oriented value = poorer functional health / greater symptom burden), not clinical equivalence or causality.")
    lines.append("- No survival outcomes were used in the audit.")
    lines.append("")
    lines.append("## Stage B — Locked hierarchical longitudinal models")
    lines.append("")
    lines.append("- B1 independent empirical Bayes: per-channel random intercept/slope using actual times `t = day / 99`, training-only standardization and EM; equal-weight six-channel aggregation; missing channels use population expectation.")
    lines.append("- B2 joint empirical Bayes: shared two-dimensional latent random effects `(b_i0,b_i1)` across six standardized channels with fixed unit loadings and channel-specific residual noise; deterministic regularized EM with covariance shrinkage/floor.")
    lines.append(f"- Downstream independent bases avoiding exact linear combinations: independent `{list(INDEPENDENT_BASIS)}`; joint `{list(JOINT_BASIS)}`.")
    lines.append("- Posterior uncertainty is diagnostic only; observation counts, visit frequency, missingness flags and day summaries are never primary predictors; patient identifiers/technical proxies are never predictors.")
    lines.append("- Model specification locked before any survival evaluation.")
    lines.append("")
    lines.append("## Mandatory numerical verification")
    lines.append("")
    lines.append(f"- All synthetic numerical/integrity checks passed: **{numerical['all_checks_passed']}**")
    lines.append("- Verified training-only population estimation, target independence, actual-day semantics, synthetic random-effect recovery, covariance positive definiteness, bounded EM convergence, row-order invariance, batch-composition invariance, sparse/empty-history determinism, Day-99 window rejection and patient-ID-label invariance.")
    lines.append(f"- Synthetic joint posterior recovery: b0 correlation {numerical['checks']['synthetic_random_effect_recovery']['joint_posterior_b0_correlation_with_truth']:.3f}, b1 correlation {numerical['checks']['synthetic_random_effect_recovery']['joint_posterior_b1_correlation_with_truth']:.3f}; both RMSE improved over zero prior.")
    lines.append("")
    lines.append("## Stage C — Outcome-independent measurement reconstruction gate")
    lines.append("")
    lines.append("Gate: **FAILED** (`STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS`). The joint empirical Bayes representation did not improve held-out measurement reconstruction over the best fixed simple comparator and materially degraded ECOG reconstruction. No survival-model experiments were launched.")
    lines.append("")
    lines.append(f"- Eligible held-out forecasts across five frozen repeat-2027 outer folds: **{pooled['n_eligible_forecasts']}** across {pooled['n_eligible_patients']} validation patient-fold rows; support by channel: `{support}`.")
    lines.append("- Held-out rule: for each validation patient-channel with >=2 distinct valid days, withhold latest distinct-day measurement; forecast strictly earlier observations only; all observations at held-out day or later across all channels excluded from posterior inference.")
    lines.append("")
    lines.append("| Model | Patient-balanced standardized RMSE | Patient-balanced standardized MAE | ECOG standardized RMSE | ECOG ordinal RMSE |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in ("population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb"):
        v = models[m]
        lines.append(
            f"| `{m}` | {v['patient_balanced_standardized_rmse']:.6f} | {v['patient_balanced_standardized_mae']:.6f} | "
            f"{v['ecog_ordinal_metrics']['standardized_rmse']:.6f} | {v['ecog_ordinal_metrics']['ordinal_rmse']:.6f} |"
        )
    lines.append("")
    lines.append(f"- Best fixed simple comparator (pooled): `{reconstruction['best_fixed_simple_comparator_pooled']}`; joint relative improvement: **{reconstruction['joint_vs_best_fixed_simple_relative_improvement']:.4%}** (required >= +2.0%).")
    lines.append(f"- Joint relative improvement versus independent empirical Bayes: **{reconstruction['joint_vs_independent_eb_relative_improvement']:.4%}**.")
    lines.append(f"- Folds where joint beat best simple comparator: **{reconstruction['fold_summary_comparison']['folds_joint_better_than_best_simple']}/5** (required >= 3).")
    ec = reconstruction["ecog_guardrail_reference"]
    lines.append(
        f"- ECOG guardrails: standardized RMSE relative degradation **{ec['joint_relative_degradation_standardized_rmse']:.4%}** (limit <= 2.0%); "
        f"ordinal RMSE relative degradation **{ec['joint_relative_degradation_ordinal_rmse']:.4%}** (limit <= 5.0%)."
    )
    lines.append("")
    lines.append("| Fold | Eligible forecasts | Best simple | Joint rel. improvement vs best simple |")
    lines.append("|---:|---:|---|---:|")
    for f in folds:
        rel = f["joint_relative_improvement_vs_best_simple"]
        lines.append(
            f"| {f['outer_fold']} | {f['n_eligible_forecasts']} | `{f['best_fixed_simple_comparator']}` | {rel:.4%} |"
        )
    lines.append("")
    lines.append("Gate checks:")
    lines.append("")
    for k, v in gate["checks"].items():
        lines.append(f"- `{k}`: **{v}**")
    lines.append("")
    lines.append("## Conditional stages D and E — explicitly NOT ACTIVATED")
    lines.append("")
    lines.append("- `reports/m16_stage_e1_screening.json`: NOT_ACTIVATED (no survival screening)")
    lines.append("- `reports/m16_cv_results.json`: NOT_ACTIVATED")
    lines.append("- `reports/m16_paired_comparisons.json`: NOT_ACTIVATED")
    lines.append("- `reports/m16_robustness_results.json`: NOT_ACTIVATED")
    lines.append("- `reports/m16_latent_feature_stability.json`: NOT_ACTIVATED")
    lines.append("- No candidate survival model was trained; no trial performance or combined-score claim is possible or made.")
    lines.append("")
    lines.append("## Runtime and resources")
    lines.append("")
    lines.append(f"- CPU-only; peak RSS {runtime['peak_rss_kib']:.0f} KiB ({runtime['peak_rss_gib']:.3f} GiB; target < 2 GiB, hard ceiling 10 GiB).")
    first_fold = runtime['stage_c']['first_fold_runtime_seconds']
    first_fold_str = f"{float(first_fold):.2f} s" if first_fold is not None else "reused from verified checkpoint"
    lines.append(f"- Total campaign wall {runtime['timings_seconds']['total_campaign_wall_seconds']:.2f} s; Stage C fresh folds {runtime['stage_c']['stage_c_total_runtime_seconds']:.2f} s; first-fold runtime recorded: {first_fold_str}.")
    xgb_ver = runtime['library_versions'].get('xgboost') or runtime['library_versions'].get('xgboost-cpu')
    lines.append(f"- Runtime: Python {runtime['library_versions']['python']}, numpy {runtime['library_versions']['numpy']}, pandas {runtime['library_versions']['pandas']}, scipy {runtime['library_versions']['scipy']}, xgboost {xgb_ver}; no new dependencies; Kaggle Install dependencies remain empty.")
    lines.append("")
    lines.append("## Evidence and limitations")
    lines.append("")
    lines.append("- Aggregate reports contain no patient identifiers; private per-fold forecast details and fitted diagnostics remain in ignored `artifacts/m16/` under checksum-verified checkpoints.")
    lines.append("- This gate tests measurement-model usefulness, not prognostic effectiveness; because the gate failed, survival prognostic benefit is untested under this milestone and no survival experiment is authorized from this result.")
    lines.append("- QoL measurements are sparse/irregular and ECOG is ordinal; continuous treatment of ECOG is an explicit modeling approximation, and ECOG ordinal reconstruction error was evaluated with clipping/rounding to valid grades 0-4.")
    lines.append("- Orientation is a modeling convention only; no clinical equivalence or causal claim is made.")
    lines.append("- Protected historical evidence was verified unchanged before execution; confirmation partition remained untouched.")
    lines.append("")
    lines.append("## Recommended next action")
    lines.append("")
    lines.append("Stop after M16 negative measurement reconstruction gate and await Architect review and Owner authorization. Do not launch Stage D survival experiments, expand the model panel, reopen historical branches or generate/submit a notebook on this result.")
    lines.append("")
    return "\n".join(lines)


def run_m16_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_joint_longitudinal_modeling.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16",
    budget_seconds: float = 3600.0,
) -> dict[str, Any]:
    t_campaign = time.perf_counter()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    context = prepare_context(
        repo_root=repo_root,
        config_path=config_path,
        data_root=data_root,
        artifacts_root=artifacts_root,
    )
    timings["prepare_context"] = float(time.perf_counter() - t0)

    # Stage A report.
    t0 = time.perf_counter()
    stage_a = build_stage_a_report(context)
    stage_a_path = _write_report(context, "reports/m16_longitudinal_support_audit.json", stage_a)
    timings["stage_a_audit"] = float(time.perf_counter() - t0)

    # Stage B locked model specification.
    t0 = time.perf_counter()
    stage_b = build_latent_model_specification(context)
    stage_b_path = _write_report(context, "reports/m16_latent_model_specification.json", stage_b)
    timings["stage_b_specification"] = float(time.perf_counter() - t0)

    # Mandatory numerical/integrity verification.
    t0 = time.perf_counter()
    numerical = run_numerical_verification()
    numerical_payload = {
        "schema_version": "m16-numerical-verification-v1",
        "milestone": M16_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M16_STARTING_CHECKPOINT,
        "experiment_fingerprint": context.fingerprint,
        **numerical,
    }
    numerical_path = _write_report(context, "reports/m16_numerical_verification.json", numerical_payload)
    timings["numerical_verification"] = float(time.perf_counter() - t0)

    # Stage C reconstruction gate.
    t0 = time.perf_counter()
    payloads, stage_c_timing = run_stage_c(
        context,
        budget_seconds=float(budget_seconds),
        elapsed_before=float(time.perf_counter() - t_campaign),
    )
    timings["stage_c_reconstruction"] = float(time.perf_counter() - t0)
    reconstruction_report, gate_report = evaluate_stage_c_gate(
        fold_payloads=payloads,
        numerical_verification=numerical,
        config=context.config,
    )
    reconstruction_report = {
        **_base_report(context),
        **reconstruction_report,
        "cache_hits_folds": list(context.cache_hits),
        "cache_misses_folds": list(context.cache_misses),
    }
    gate_report = {
        **_base_report(context),
        **gate_report,
        "numerical_verification_report_path": "reports/m16_numerical_verification.json",
        "numerical_verification_report_sha256": sha256_file(numerical_path),
        "stage_c_reconstruction_report_path": "reports/m16_measurement_reconstruction.json",
    }
    reconstruction_path = _write_report(context, "reports/m16_measurement_reconstruction.json", reconstruction_report)
    gate_report["stage_c_reconstruction_report_sha256"] = sha256_file(reconstruction_path)
    gate_path = _write_report(context, "reports/m16_stage_c_gate.json", gate_report)
    gate_sha = sha256_file(gate_path)

    if not bool(gate_report["gate_passed"]):
        stop_condition = "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION"
        if stop_condition not in ALLOWED_STOP_CONDITIONS:
            raise M16ExperimentError("Invalid stop condition")
        # Explicitly record non-activation of conditional stages.
        conditional_specs = {
            "reports/m16_stage_e1_screening.json": ("m16-stage-e1-screening-v1", "Stage E1 repeat-2027 five-fold survival screening"),
            "reports/m16_cv_results.json": ("m16-cv-results-v1", "Stage E2 15-fold survival validation / CV results"),
            "reports/m16_paired_comparisons.json": ("m16-paired-comparisons-v1", "Stage E2 paired patient-level bootstrap comparisons"),
            "reports/m16_robustness_results.json": ("m16-robustness-results-v1", "Stage E1/E2 frozen robustness, schedule and feature-block stress evaluation"),
            "reports/m16_latent_feature_stability.json": ("m16-latent-feature-stability-v1", "Stage E1 latent feature stability under measurement thinning"),
        }
        for rel, (schema, stage_name) in conditional_specs.items():
            _write_report(
                context,
                rel,
                _conditional_not_activated_report(
                    context,
                    schema_version=schema,
                    stage=stage_name,
                    gate_sha256=gate_sha,
                    initiated_by="run_m16_campaign",
                ),
            )
        total_wall = float(time.perf_counter() - t_campaign)
        peak_kib = _peak_rss_kib()
        runtime_report = {
            **_base_report(context),
            "schema_version": "m16-runtime-resources-v1",
            "status": "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
            "stop_condition": stop_condition,
            "cpu_only": True,
            "gpu_or_cuda_used": False,
            "platform": platform.platform(),
            "library_versions": _library_versions(),
            "thread_environment": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            "resource_policy_limits": context.config["resource_policy"],
            "timings_seconds": {
                **timings,
                "total_campaign_wall_seconds": total_wall,
            },
            "stage_c": stage_c_timing,
            "peak_rss_kib": float(peak_kib),
            "peak_rss_gib": float(peak_kib / (1024.0 * 1024.0)),
            "memory_targets_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 2.0),
            "hard_memory_ceiling_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 10.0),
            "wall_budget_seconds": float(budget_seconds),
            "wall_budget_satisfied": bool(total_wall <= float(budget_seconds)),
            "cache_hits_folds": list(context.cache_hits),
            "cache_misses_folds": list(context.cache_misses),
            "fresh_fold_count": len(context.cache_misses),
            "protected_evidence": verify_protected_evidence(context.repo_root, context.config),
            "deliverables_written": list(EXPECTED_DELIVERABLES),
            "conditional_stages_not_activated": True,
            "no_survival_experiments_run": True,
        }
        runtime_report = _jsonable(runtime_report)
        runtime_path = _write_report(context, "reports/m16_runtime_resources.json", runtime_report)
        markdown = build_markdown_report(
            context=context,
            stage_a=stage_a,
            stage_b=stage_b,
            numerical=numerical_payload,
            reconstruction=reconstruction_report,
            gate=gate_report,
            runtime=runtime_report,
        )
        md_path = context.repo_root / "reports/M16_joint_longitudinal_health_state.md"
        atomic_write_text(md_path, markdown)
        return {
            "status": "PARTIAL_STOPPED_AT_STAGE_C_GATE",
            "stop_condition": stop_condition,
            "gate_passed": False,
            "stage_c_reconstruction_report": str(reconstruction_path.relative_to(context.repo_root)),
            "stage_c_gate_report": str(gate_path.relative_to(context.repo_root)),
            "runtime_report": str(runtime_path.relative_to(context.repo_root)),
            "markdown_report": str(md_path.relative_to(context.repo_root)),
            "total_campaign_wall_seconds": total_wall,
            "peak_rss_kib": float(peak_kib),
        }

    raise M16ExperimentError(
        "Stage C measurement reconstruction gate unexpectedly passed; Stage D/E survival implementation is "
        "not activated by this executed negative-gate path. Stop and request Architect review."
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run M16 joint longitudinal health-state campaign")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m16_joint_longitudinal_modeling.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m16")
    parser.add_argument("--budget-seconds", type=float, default=3600.0)
    args = parser.parse_args(argv)
    result = run_m16_campaign(
        repo_root=args.repo_root,
        config_path=args.config,
        data_root=args.data_root,
        artifacts_root=args.artifacts_root,
        budget_seconds=args.budget_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
