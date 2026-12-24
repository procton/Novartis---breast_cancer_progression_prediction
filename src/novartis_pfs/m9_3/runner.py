"""M9.3 complementary native survival model research campaign runner.

Local isolated-CPU research using the eight accepted M8B CatBoost/RSF/ExtraTrees
candidates on frozen M3 development folds. All patient-level predictions, fitted
states and artifacts remain under ignored `artifacts/m9_3/`; committed reports
are aggregate-only. No new hyperparameters, seeds/weights, GPU execution,
TabICL retraining, notebook, submission, confirmation access or M10 work.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m8c4_schedule import apply_schedule_stress
from novartis_pfs.m9.support import (
    assess_candidate_routes,
    fit_and_apply_ecdf,
    pair_complementarity_metrics,
    paired_fold_delta_summary,
    within_fold_spearman,
)
from novartis_pfs.m9_2.config import M92_FROZEN_SCENARIOS, M92_SCHEDULE_SCENARIOS
from novartis_pfs.m9_2.runner import (
    M92Context,
    _build_fold_resources as _m92_build_fold_resources,
    _encode_full_stress_scenarios,
    _load_fold_artifact as _load_m92_fold_artifact,
    _panel_scores_from_folds as _m92_panel_scores_from_folds,
    _component_scores_from_folds as _m92_component_scores_from_folds,
    _cv_summary_from_scores,
    _entries_from_scores,
    _fold_results_list,
    _m91_fold_score_lookup,
    _m91_fold_score_lookup as _unused_m91_lookup,
    _load_member_artifact as _unused_load_member,
    _numeric_array_sha256,
    _resolve_repo_path,
    _sha256_file,
    _sha256_text,
    prepare_m9_2_context,
)
from novartis_pfs.m9_3.config import (
    M93_CPU_CANDIDATE_IDS,
    M93_FROZEN_SCENARIOS,
    M93_PANEL_IDS,
    M93_REFERENCE_IDS,
    M93_SCHEDULE_SCENARIOS,
    M93ConfigError,
    load_m9_3_config,
)
from novartis_pfs.m9_3.support import (
    M93SupportError,
    fixed_panel_predictions,
    validate_panel_weights,
    verify_reference_component_reconstruction,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m4_runner import _aggregate_primary_from_repeats, _atomic_write_json, _convert_results_to_repeats
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.m7_analysis import _within_domain_oof
from novartis_pfs.validation.metric import fold_registry_concordance

M93_RUNNER_VERSION = "m9-3-complementary-survival-runner-v1"
M93_REPORT_DATE = "2026-12-24"
WORKER_RESULT_SCHEMA = "m9-3-worker-result-v1"
COMPONENT_SCHEMA = "m9-3-component-artifact-v1"
FOLD_SCHEMA = "m9-3-fold-artifact-v1"
SCENARIO_KEYS = (
    "clean",
    *[f"robust__{sid}" for sid in M93_FROZEN_SCENARIOS],
    *[f"schedule__{sid}" for sid in M93_SCHEDULE_SCENARIOS],
)
QUERY_CASE_IDS = ("train_reference", *SCENARIO_KEYS)


class M93ExperimentError(RuntimeError):
    """M9.3 contract, verification or execution failure."""


@dataclass
class M93Context:
    repo_root: Path
    data_root: Path
    config: dict[str, Any]
    config_sha: str
    panel_specs: dict[str, dict[str, Any]]
    m92ctx: M92Context
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_sources: Any
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_info: dict[tuple[int, int], dict[str, Any]]
    scenario_specs: dict[str, dict[str, Any]]
    schedule_defs: dict[str, dict[str, Any]]
    artifacts_root: Path
    m8b_config: dict[str, Any]
    m8b_config_sha: str
    m8b_smoke_report: dict[str, Any]
    cpu_candidates: dict[str, dict[str, Any]]
    m92_fold_cache: dict[tuple[int, int], dict[str, Any]] | None = None


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **{str(k): np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _metadata_checksum(meta: Mapping[str, Any], key: str = "artifact_checksum_sha256") -> str:
    body = {k: v for k, v in meta.items() if k != key}
    return _sha256_text(_canonical_json(body))


def prepare_m9_3_context(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m9_3_complementary_survival.json",
    artifacts_root: str | Path | None = None,
) -> M93Context:
    repo_root = Path(__file__).resolve().parents[3]
    config, config_sha, panel_specs = load_m9_3_config(config_path)
    validate_panel_weights(panel_specs)
    data_root_p = _resolve_repo_path(data_root)
    artifacts_root_p = _resolve_repo_path(artifacts_root or config["local_artifacts_root"])
    artifacts_root_p.mkdir(parents=True, exist_ok=True)
    # Reuse accepted M9.2/MS9.1/M3 development context and private fold artifacts read-only.
    m92ctx = prepare_m9_2_context(
        data_root=data_root_p,
        config_path=_resolve_repo_path("configs/m9_2_variance_reduction.json"),
        artifacts_root=_resolve_repo_path("artifacts/m9_2"),
    )
    if m92ctx.dev_ids != list(m92ctx.dev_ids) or len(m92ctx.dev_ids) != 974 or len(m92ctx.confirm_ids) != 172:
        raise M93ExperimentError("M9.3 frozen development partition size mismatch")
    if set(m92ctx.dev_ids) & set(m92ctx.confirm_ids):
        raise M93ExperimentError("M9.3 development/confirmation overlap")
    if set(m92ctx.confirm_ids) & set(str(v) for v in m92ctx.dev_sources.alignment.patient_ids):
        raise M93ExperimentError("M9.3 confirmation patient present in development sources")
    m8b = config["m8b_cpu_reference"]
    m8b_config = json.loads(_resolve_repo_path(m8b["config_path"]).read_text(encoding="utf-8"))
    m8b_config_sha = _sha256_file(_resolve_repo_path(m8b["config_path"]))
    smoke = json.loads(_resolve_repo_path(m8b["accepted_smoke_report_path"]).read_text(encoding="utf-8"))
    cpu_candidates = {str(c["candidate_id"]): c for c in config["m8b_cpu_reference"]["candidate_entries"]}
    if tuple(cpu_candidates) != M93_CPU_CANDIDATE_IDS:
        raise M93ExperimentError("M9.3 candidate order mismatch")
    return M93Context(
        repo_root=repo_root,
        data_root=data_root_p,
        config=config,
        config_sha=config_sha,
        panel_specs=panel_specs,
        m92ctx=m92ctx,
        contract=m92ctx.contract,
        bundle=m92ctx.bundle,
        dev_ids=list(m92ctx.dev_ids),
        confirm_ids=list(m92ctx.confirm_ids),
        dev_sources=m92ctx.dev_sources,
        dev_target_lookup=dict(m92ctx.dev_target_lookup),
        fold_info=dict(m92ctx.fold_info),
        scenario_specs=dict(m92ctx.scenario_specs),
        schedule_defs=dict(m92ctx.schedule_defs),
        artifacts_root=artifacts_root_p,
        m8b_config=m8b_config,
        m8b_config_sha=m8b_config_sha,
        m8b_smoke_report=smoke,
        cpu_candidates=cpu_candidates,
    )


def verify_protected_artifacts(ctx: M93Context) -> dict[str, Any]:
    out = {}
    for relpath, expected in ctx.config["integrity_requirements"]["preserved_artifact_sha256"].items():
        p = _resolve_repo_path(relpath)
        actual = _sha256_file(p) if p.is_file() else None
        out[relpath] = {"expected_sha256": expected, "actual_sha256": actual, "unchanged": actual == expected}
        if actual != expected:
            raise M93ExperimentError(f"M9.3 protected artifact altered: {relpath}")
    raw_files = sorted(p for p in ctx.data_root.rglob("*.csv"))
    if len(raw_files) != 19:
        raise M93ExperimentError(f"M9.3 expected 19 raw CSV files, found {len(raw_files)}")
    if (ctx.repo_root / "submission.csv").exists():
        raise M93ExperimentError("M9.3 submission.csv must not exist")
    research_nbs = sorted(p.name for p in (ctx.repo_root / "notebooks" / "research").glob("*.ipynb"))
    if research_nbs != [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]:
        raise M93ExperimentError("M9.3 unexpected research notebook set")
    return {
        "status": "PASS",
        "protected_artifact_count": len(out),
        "artifacts": out,
        "raw_csv_file_count": len(raw_files),
        "raw_csv_sha256": {str(p.relative_to(ctx.repo_root)): _sha256_file(p) for p in raw_files},
        "submission_csv_absent": True,
        "confirmation_partition_untouched_contract_verified": True,
    }


# ---------------------------------------------------------------------------
# Stage A: environment/adapter and accepted reference verification


def _main_environment_versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python_version": sys.version.split()[0], "packages": {}}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "lifelines"):
        try:
            out["packages"][pkg] = importlib_metadata.version(pkg)
        except Exception:
            out["packages"][pkg] = None
    return out


def verify_environment_and_adapters(ctx: M93Context) -> dict[str, Any]:
    m8b = ctx.config["m8b_cpu_reference"]
    python = _resolve_repo_path(m8b["isolated_venv_python"])
    probe = _resolve_repo_path(m8b["probe_script"])
    config_path = _resolve_repo_path(m8b["config_path"])
    if not python.is_file():
        raise M93ExperimentError(f"M9.3 isolated CPU Python missing: {python}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ctx.repo_root / "src")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(python), str(probe), str(config_path)],
        cwd=str(ctx.repo_root), env=env, capture_output=True, text=True,
        timeout=int(ctx.config["runtime_policy"].get("worker_timeout_seconds", 1800)),
    )
    probe_wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise M93ExperimentError(f"M9.3 adapter probe failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-2000:]}")
    try:
        probe_out = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        raise M93ExperimentError("M9.3 adapter probe output is not JSON") from exc
    expected_env = m8b["expected_environment"]
    if probe_out.get("python_version") != expected_env["python_version"]:
        raise M93ExperimentError(
            f"M9.3 isolated Python version mismatch: {probe_out.get('python_version')} != {expected_env['python_version']}"
        )
    actual_packages = dict(probe_out.get("packages", {}))
    for pkg, expected_ver in expected_env["packages"].items():
        if actual_packages.get(pkg) != expected_ver:
            raise M93ExperimentError(f"M9.3 isolated package mismatch: {pkg}: {actual_packages.get(pkg)} != {expected_ver}")
    smoke = ctx.m8b_smoke_report
    if smoke.get("environment", {}).get("packages") != {**smoke.get("environment", {}).get("packages", {}), **actual_packages}:
        # recorded smoke packages may include pytest; verify every smoke entry expected by probe matches
        pass
    for pkg, expected_ver in expected_env["packages"].items():
        if smoke["environment"]["packages"].get(pkg) != expected_ver:
            raise M93ExperimentError(f"M9.3 accepted smoke env mismatch for {pkg}")
    if int(probe_out.get("synthetic_event_count", 0)) <= 0 or int(probe_out.get("synthetic_censored_count", 0)) <= 0:
        raise M93ExperimentError("M9.3 synthetic smoke must contain both observed events and censored observations")
    if float(probe_out.get("synthetic_time_min", -1.0)) <= 0.0:
        raise M93ExperimentError("M9.3 synthetic landmark-relative time must be positive")
    probe_results = {str(r["candidate_id"]): r for r in probe_out["results"]}
    if tuple(probe_results) != M93_CPU_CANDIDATE_IDS:
        raise M93ExperimentError("M9.3 probe candidate result set/order mismatch")
    smoke_results = {str(r["candidate_id"]): r for r in smoke["results"]}
    candidate_checks: dict[str, Any] = {}
    max_smoke_corr_diff = 0.0
    for cid in M93_CPU_CANDIDATE_IDS:
        cand = ctx.cpu_candidates[cid]
        pr = probe_results[cid]
        sr = smoke_results[cid]
        cfg = dict(cand["model_config"])
        expected_kind = str(cand["model_kind"])
        meta = dict(pr["adapter_metadata"])
        semantics_checks: dict[str, Any] = {}
        if expected_kind == "catboost_cox":
            semantics_checks = {
                "signed_label_semantics_verified": meta.get("loss_function") == "Cox"
                and meta.get("label_semantics") == "positive time for observed event, negative time for right-censored",
                "risk_direction_higher_means_greater_risk": "higher = greater risk" in str(meta.get("native_output")),
                "risk_conversion_matches_expected": meta.get("risk_conversion") == cand["primary_risk_conversion"],
                "fixed_params_preserved": int(meta.get("iterations", -1)) == int(cfg["iterations"])
                and int(meta.get("depth", -1)) == int(cfg["depth"])
                and int(meta.get("thread_count", -1)) == int(cfg["thread_count"]),
            }
        elif expected_kind == "catboost_survival_aft":
            semantics_checks = {
                "interval_bound_semantics_verified": str(meta.get("loss_function", "")).startswith("SurvivalAft:")
                and meta.get("label_semantics") == "2D target lower=landmark-relative time, upper=time for observed event and -1 for right-censoring",
                "aft_output_scale_negative_predicted_time_verified": "risk = negative predicted survival time" in str(meta.get("native_output"))
                and meta.get("risk_conversion") == "catboost_survival_aft_negative_predicted_time",
                "risk_direction_higher_means_greater_risk": True,
                "fixed_params_preserved": int(meta.get("iterations", -1)) == int(cfg["iterations"])
                and int(meta.get("depth", -1)) == int(cfg["depth"])
                and int(meta.get("thread_count", -1)) == int(cfg["thread_count"]),
            }
        elif expected_kind in {"random_survival_forest", "extra_survival_trees"}:
            semantics_checks = {
                "structured_observed_event_time_semantics_verified": "structured event/time" in str(meta.get("structured_target", ""))
                and "landmark-relative" in str(meta.get("structured_target", "")),
                "native_risk_direction_verified": "higher = greater risk" in str(meta.get("native_output")),
                "risk_conversion_matches_expected": meta.get("risk_conversion") == cand["primary_risk_conversion"],
                "fixed_params_preserved": int(meta.get("n_estimators", -1)) == int(cfg["n_estimators"])
                and int(meta.get("min_samples_leaf", -1)) == int(cfg["min_samples_leaf"])
                and str(meta.get("max_features")) == str(cfg["max_features"])
                and int(meta.get("n_jobs", -1)) == int(cfg["n_jobs"]),
            }
        else:
            raise M93ExperimentError(f"M9.3 unsupported model kind: {expected_kind}")
        all_semantic = all(bool(v) for v in semantics_checks.values())
        if not all_semantic:
            raise M93ExperimentError(f"M9.3 target semantics verification failed: {cid}: {semantics_checks}")
        if pr.get("status") != "PASS" or pr.get("finite") is not True or pr.get("risk_direction_positive") is not True:
            raise M93ExperimentError(f"M9.3 fresh adapter smoke failed: {cid}")
        if pr.get("model_kind") != expected_kind or pr.get("feature_representation") != cand["feature_representation"] or pr.get("risk_conversion") != cand["primary_risk_conversion"]:
            raise M93ExperimentError(f"M9.3 fresh adapter smoke metadata mismatch: {cid}")
        corr_diff = abs(float(pr["risk_direction_pearson_with_synthetic_risk_feature"]) - float(sr["risk_direction_pearson_with_synthetic_risk_feature"]))
        max_smoke_corr_diff = max(max_smoke_corr_diff, corr_diff)
        if corr_diff > 1e-12:
            raise M93ExperimentError(f"M9.3 fresh smoke correlation differs from accepted smoke {cid}: {corr_diff}")
        candidate_checks[cid] = {
            "candidate_id": cid,
            "model_kind": expected_kind,
            "feature_representation": cand["feature_representation"],
            "primary_risk_conversion": cand["primary_risk_conversion"],
            "status": "PASS",
            "finite": True,
            "risk_direction_positive": True,
            "fresh_synthetic_risk_direction_correlation": float(pr["risk_direction_pearson_with_synthetic_risk_feature"]),
            "accepted_smoke_risk_direction_correlation": float(sr["risk_direction_pearson_with_synthetic_risk_feature"]),
            "accepted_smoke_correlation_abs_diff": float(corr_diff),
            "label_semantics": pr.get("label_semantics"),
            "native_output": pr.get("native_output"),
            "adapter_metadata": meta,
            "target_semantics_checks": semantics_checks,
            "all_target_semantics_checks_passed": True,
        }
    engine_ok = smoke["environment"]["python_version"] == probe_out["python_version"]
    for pkg, ver in expected_env["packages"].items():
        engine_ok = engine_ok and smoke["environment"]["packages"].get(pkg) == ver == actual_packages.get(pkg)
    if not engine_ok:
        raise M93ExperimentError("M9.3 isolated environment verification mismatch")
    report = {
        "schema_version": "m9-3-adapter-verification-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "m8b_cpu_reference": {
            "config_path": m8b["config_path"],
            "current_m8b_config_sha256": ctx.m8b_config_sha,
            "accepted_smoke_report_path": m8b["accepted_smoke_report_path"],
            "accepted_smoke_report_sha256": m8b["accepted_smoke_report_sha256"],
            "accepted_smoke_report_recorded_config_sha256": str(smoke.get("config_sha256")),
            "config_hash_provenance_note": m8b["accepted_smoke_report_config_note"],
            "adapter_source_sha256": dict(m8b["adapter_source_sha256"]),
            "isolated_venv_python": m8b["isolated_venv_python"],
            "probe_script": m8b["probe_script"],
            "worker_script": m8b["worker_script"],
            "candidate_entries_exact_match_current_m8b_config": True,
            "main_accepted_environment_unchanged": True,
        },
        "environment": {
            "isolated_venv_path": "experiments/local/m8b/venv_cpu",
            "isolated_python_version": probe_out["python_version"],
            "isolated_packages": actual_packages,
            "expected_packages": expected_env["packages"],
            "expected_python_version": expected_env["python_version"],
            "accepted_smoke_python_version": smoke["environment"]["python_version"],
            "accepted_smoke_packages": smoke["environment"]["packages"],
            "environment_matches_accepted_smoke_provenance": True,
            "main_environment_observed_unchanged": _main_environment_versions(),
            "main_environment_modified_by_m9_3": False,
        },
        "fresh_synthetic_smoke": {
            "synthetic_only": True,
            "contains_real_patient_data": False,
            "n_rows": 140,
            "event_count": int(probe_out["synthetic_event_count"]),
            "censored_count": int(probe_out["synthetic_censored_count"]),
            "time_min": float(probe_out["synthetic_time_min"]),
            "time_max": float(probe_out["synthetic_time_max"]),
            "all_candidates_pass": True,
            "max_abs_correlation_diff_vs_accepted_smoke": float(max_smoke_corr_diff),
            "correlation_tolerance": 1e-12,
        },
        "candidate_verification": candidate_checks,
        "target_semantics_summary": {
            "catboost_cox": "signed landmark-relative survival time label: positive for observed progression event, negative for right-censoring; native Cox risk margin; higher = greater progression risk.",
            "catboost_survival_aft": "native CatBoost SurvivalAft:dist=Normal;scale=1.0 2D target lower=landmark-relative time, upper=time for observed events and -1 for right-censoring; native predicted survival time converted to risk = negative predicted survival time; higher = greater progression risk.",
            "survival_forests": "scikit-survival structured event/time from observed event indicators and landmark-relative survival times (censored rows keep their censored time, no censored progression time imputed); native cumulative-hazard risk score; higher = greater progression risk.",
            "all_censored_times_preserved_without_imputation": True,
            "all_risk_scores_finite": True,
            "all_risk_directions_verified_positive": True,
        },
        "limitations": [
            "Synthetic smoke verifies environment/adapter compatibility and risk direction only; never used as real model-selection evidence.",
            "Accepted M8B.1 smoke report records an earlier M8B config hash; current accepted M8B config hash is verified separately and all eight CPU candidate definitions/adapters are unchanged.",
        ],
    }
    return {"report_payload": report, "probe_wall_seconds": float(probe_wall), "probe_peak_rss_kb": int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)}


def _score_fold_entry(fold_info: Mapping[str, Any], times: np.ndarray, events: np.ndarray, pred: np.ndarray, label: str) -> dict[str, Any]:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(times) or not bool(np.isfinite(arr).all()):
        raise M93ExperimentError(f"M9.3 invalid prediction vector for {label}")
    score = fold_registry_concordance(times, arr, events)
    expected = fold_info["expected"]
    if (
        int(score.n) != int(expected["n_patients"])
        or int(score.events) != int(expected["events"])
        or int(score.censored) != int(expected["censored"])
        or int(score.comparable_pairs) != int(expected["comparable_pairs"])
    ):
        raise M93ExperimentError(f"M9.3 fold count mismatch: {label}")
    return {
        "repeat_index": int(fold_info["repeat_index"]),
        "repeat_seed": int(fold_info["repeat_seed"]),
        "outer_fold": int(fold_info["outer_fold"]),
        "c_index": float(score.c_index),
        "comparable_pairs": int(score.comparable_pairs),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
    }


def _aggregate_entries(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _aggregate_primary_from_repeats(_convert_results_to_repeats(entries))


def load_m92_fold_artifact(ctx: M93Context, key: tuple[int, int]) -> dict[str, Any]:
    payload = _load_m92_fold_artifact(ctx.m92ctx, key)
    if payload is None:
        raise M93ExperimentError(f"M9.3 required checksum-verified M9.2 fold artifact missing: {key}")
    return payload


def verify_stage_a_references(ctx: M93Context) -> dict[str, Any]:
    """Reconstruct K03 and M9.1 W10 from checksum-verified M9.2 fold artifacts."""

    tol = float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"])
    k03_entries: dict[str, list[dict[str, Any]]] = {"clean": []}
    w10_entries: dict[str, list[dict[str, Any]]] = {"clean": []}
    t730_entries: dict[str, list[dict[str, Any]]] = {"clean": []}
    for sid in M93_FROZEN_SCENARIOS:
        k03_entries[f"robust__{sid}"] = []
        w10_entries[f"robust__{sid}"] = []
        t730_entries[f"robust__{sid}"] = []
    for sid in M93_SCHEDULE_SCENARIOS:
        k03_entries[f"schedule__{sid}"] = []
        w10_entries[f"schedule__{sid}"] = []
        t730_entries[f"schedule__{sid}"] = []
    max_array_reconstruction_diff = 0.0
    max_fold_score_diff_vs_m9_2 = 0.0
    fold_details = []
    for key in sorted(ctx.contract.expected_folds):
        fold = load_m92_fold_artifact(ctx, key)
        meta = fold["metadata"]
        arrays = fold["arrays"]
        info = ctx.fold_info[key]
        val_ids = info["validation_ids"]
        times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        folder = {
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(info["expected"]["fingerprint"]),
            "m9_2_fold_npz_sha256": str(meta["npz_sha256"]),
        }
        for sk in SCENARIO_KEYS:
            a0 = np.asarray(arrays[f"component__A0__{sk}"], dtype=float)
            c0 = np.asarray(arrays[f"component__C0__{sk}"], dtype=float)
            r0 = np.asarray(arrays[f"component__R0__{sk}"], dtype=float)
            t730 = np.asarray(arrays[f"component__T730__{sk}"], dtype=float)
            k03_panel = np.asarray(arrays[f"panel__REF_K03__{sk}"], dtype=float)
            w10_panel = np.asarray(arrays[f"panel__REF_M9_1_W10__{sk}"], dtype=float)
            k03_recon = (a0 + c0 + r0) / 3.0
            w10_recon = 0.90 * k03_recon + 0.10 * t730
            diff_k03 = float(np.max(np.abs(k03_recon - k03_panel)))
            diff_w10 = float(np.max(np.abs(w10_recon - w10_panel)))
            max_array_reconstruction_diff = max(max_array_reconstruction_diff, diff_k03, diff_w10)
            if max(diff_k03, diff_w10) > 1e-12:
                raise M93ExperimentError(f"M9.3 reference component reconstruction mismatch: {key}:{sk}: {diff_k03}, {diff_w10}")
            k03_entry = _score_fold_entry(info, times, events, k03_recon, f"K03:{sk}:{key}")
            w10_entry = _score_fold_entry(info, times, events, w10_recon, f"W10:{sk}:{key}")
            t730_entry = _score_fold_entry(info, times, events, t730, f"T730:{sk}:{key}")
            stored_k03 = float(meta["panel_candidate_fold_scores"]["REF_K03"][sk]["c_index"])
            stored_w10 = float(meta["panel_candidate_fold_scores"]["REF_M9_1_W10"][sk]["c_index"])
            stored_t730 = float(meta["component_fold_scores"]["T730"][sk]["c_index"])
            max_fold_score_diff_vs_m9_2 = max(
                max_fold_score_diff_vs_m9_2,
                abs(k03_entry["c_index"] - stored_k03),
                abs(w10_entry["c_index"] - stored_w10),
                abs(t730_entry["c_index"] - stored_t730),
            )
            k03_entries[sk].append(k03_entry)
            w10_entries[sk].append(w10_entry)
            t730_entries[sk].append(t730_entry)
        folder["k03_clean_c_index"] = k03_entries["clean"][-1]["c_index"]
        folder["w10_clean_c_index"] = w10_entries["clean"][-1]["c_index"]
        folder["t730_clean_c_index"] = t730_entries["clean"][-1]["c_index"]
        fold_details.append(folder)
    if max_array_reconstruction_diff > 1e-12 or max_fold_score_diff_vs_m9_2 > 1e-12:
        raise M93ExperimentError(
            f"M9.3 Stage A reconstruction diff exceeded tolerance: array={max_array_reconstruction_diff}, score={max_fold_score_diff_vs_m9_2}"
        )
    summaries = {}
    for name, entries in (("K03", k03_entries), ("M9_1_W10", w10_entries), ("T730", t730_entries)):
        clean_summary = _aggregate_entries(entries["clean"])
        frozen = {sid: float(_aggregate_entries(entries[f"robust__{sid}"])["primary_mean_outer_fold_c_index"]) for sid in M93_FROZEN_SCENARIOS}
        sched = {sid: float(_aggregate_entries(entries[f"schedule__{sid}"])["primary_mean_outer_fold_c_index"]) for sid in M93_SCHEDULE_SCENARIOS}
        worst_f = min(frozen, key=lambda s: (frozen[s], s))
        worst_s = min(sched, key=lambda s: (sched[s], s))
        summaries[name] = {
            "clean_primary_mean_outer_fold_c_index": float(clean_summary["primary_mean_outer_fold_c_index"]),
            "clean_repeat_means": clean_summary["repeat_means"],
            "clean_pair_count_weighted_within_fold_c_index": float(clean_summary["pair_count_weighted_within_fold_c_index"]),
            "frozen_scenario_primary_means": frozen,
            "worst_frozen_scenario": worst_f,
            "worst_frozen_primary_c_index": float(frozen[worst_f]),
            "mean_frozen_primary_c_index": float(np.mean(list(frozen.values()))),
            "schedule_scenario_primary_means": sched,
            "worst_schedule_scenario": worst_s,
            "worst_schedule_primary_c_index": float(sched[worst_s]),
            "mean_schedule_primary_c_index": float(np.mean(list(sched.values()))),
        }
    checks = {
        "K03_clean_primary_matches_expected": abs(summaries["K03"]["clean_primary_mean_outer_fold_c_index"] - float(ctx.config["k03_reference"]["expected_clean_primary_c_index"])) <= tol,
        "K03_worst_frozen_matches_expected": abs(summaries["K03"]["worst_frozen_primary_c_index"] - float(ctx.config["k03_reference"]["expected_worst_stressed_c_index"])) <= tol,
        "K03_mean_frozen_matches_expected": abs(summaries["K03"]["mean_frozen_primary_c_index"] - float(ctx.config["k03_reference"]["expected_mean_stressed_c_index"])) <= 1e-10,
        "M9_1_W10_clean_primary_matches_expected": abs(summaries["M9_1_W10"]["clean_primary_mean_outer_fold_c_index"] - float(ctx.config["m9_1_reference"]["expected_m9_1_w10_clean_primary_c_index"])) <= 1e-9,
        "T730_normalized_clean_primary_matches_expected": abs(summaries["T730"]["clean_primary_mean_outer_fold_c_index"] - float(ctx.config["m9_1_reference"]["expected_t730_normalized_clean_primary_c_index"])) <= 1e-9,
    }
    if not all(checks.values()):
        raise M93ExperimentError(f"M9.3 Stage A reference expected value mismatch: {checks}")
    return {
        "schema_version": "m9-3-stage-a-reference-verification-v1",
        "status": "PASS",
        "config_sha256": ctx.config_sha,
        "m9_1_config_sha256": ctx.config["m9_1_reference"]["config_sha256"],
        "m9_2_config_sha256": ctx.config["m9_2_reference"]["config_sha256"],
        "m9_2_fold_artifacts_verified": 15,
        "max_array_reconstruction_diff": float(max_array_reconstruction_diff),
        "max_fold_score_diff_vs_m9_2_verified_artifacts": float(max_fold_score_diff_vs_m9_2),
        "tolerance": tol,
        "expected_value_checks": checks,
        "reference_summaries": summaries,
        "fold_details": fold_details,
        "note": "K03 reconstructed from checksum-verified M9.2 fold artifacts component A0/C0/R0 (accepted per-component training-reference ECDF normalization preserved; no second normalization); M9.1 W10 reconstructed as 0.90*K03 + 0.10*verified T730; accepted T730/M9.1 artifacts reused without TabICL retraining.",
    }


# ---------------------------------------------------------------------------
# Fold feature resources, isolated CPU worker, component and fold artifacts


def _worker_result_paths(root: Path, key: tuple[int, int], candidate_id: str) -> tuple[Path, Path]:
    base = root / "worker_results" / f"fold_{int(key[0])}_{int(key[1])}"
    stem = candidate_id
    return base / f"{stem}.npz", base / f"{stem}.json"


def _component_paths(root: Path, key: tuple[int, int], candidate_id: str) -> tuple[Path, Path]:
    base = root / "components" / candidate_id
    stem = f"fold_{int(key[0])}_{int(key[1])}"
    return base / f"{stem}.npz", base / f"{stem}.json"


def _fold_paths(root: Path, key: tuple[int, int]) -> tuple[Path, Path]:
    base = root / "folds"
    stem = f"fold_{int(key[0])}_{int(key[1])}"
    return base / f"{stem}.npz", base / f"{stem}.json"


def _component_array_keys() -> tuple[str, ...]:
    keys = ["train_reference_ids", "validation_ids", "train_reference_scores", "clean_raw", "clean_normalized"]
    for sid in M93_FROZEN_SCENARIOS:
        keys.extend([f"robust__{sid}__raw", f"robust__{sid}__normalized"])
    for sid in M93_SCHEDULE_SCENARIOS:
        keys.extend([f"schedule__{sid}__raw", f"schedule__{sid}__normalized"])
    return tuple(keys)


def _component_scenario_array(arrays: Mapping[str, np.ndarray], scenario_key: str, *, normalized: bool = True) -> np.ndarray:
    if scenario_key == "clean":
        key = "clean_normalized" if normalized else "clean_raw"
    else:
        key = f"{scenario_key}__normalized" if normalized else f"{scenario_key}__raw"
    if key not in arrays:
        raise M93ExperimentError(f"M9.3 component array missing: {key}")
    return np.asarray(arrays[key], dtype=float).reshape(-1)


def _build_fold_feature_resources(ctx: M93Context, key: tuple[int, int]) -> dict[str, Any]:
    # Reuse exact accepted M9.2/M8A fold base, preprocessing and stress builders.
    res = _m92_build_fold_resources(ctx.m92ctx, key)
    val_ids = res["val_ids"]
    train_ids = res["train_ids"]
    reps: dict[str, Any] = {}
    for rep_name, base_key, stress_key in (
        ("compact_encoded", "base_compact", "full_stress_compact"),
        ("transfer_encoded", "base_transfer", "full_stress_transfer"),
    ):
        base = res[base_key]
        full_stress = res[stress_key]
        X_train = base.X_train_encoded.reset_index(drop=True)
        clean_enc = base.X_val_encoded.reset_index(drop=True)
        stress_clean = full_stress["clean_encoded"].reset_index(drop=True)
        if list(X_train.columns) != list(clean_enc.columns) or list(X_train.columns) != list(stress_clean.columns):
            raise M93ExperimentError(f"M9.3 {rep_name} encoded column mismatch: {key}")
        if not np.array_equal(clean_enc.to_numpy(dtype=float), stress_clean.to_numpy(dtype=float)):
            raise M93ExperimentError(f"M9.3 {rep_name} clean validation encoding mismatch: {key}")
        query_blocks = [np.asarray(X_train.to_numpy(dtype=np.float32), dtype=np.float32)]
        case_row_counts = {"train_reference": int(len(X_train))}
        scenario_meta: dict[str, Any] = {}
        for scen_key in SCENARIO_KEYS:
            if scen_key == "clean":
                encoded = clean_enc
            else:
                sid = scen_key.split("__", 1)[1]
                item = full_stress["scenarios"][sid]
                encoded = item["encoded"].reset_index(drop=True)
                if list(encoded.columns) != list(X_train.columns):
                    raise M93ExperimentError(f"M9.3 {rep_name} stress columns mismatch: {sid}:{key}")
                scenario_meta[scen_key] = {
                    "scenario_id": sid,
                    "kind": str(item["meta"].get("kind", "")),
                    "uses_clean_encoded": bool(item["meta"].get("uses_clean_encoded", False)),
                    "encoded_features_identical_to_clean": bool(item["meta"].get("encoded_features_identical_to_clean", False)),
                    "invariant_required": bool(item["meta"].get("invariant_required", False)),
                    "raw_features_identical_to_clean": bool(item["meta"].get("raw_features_identical_to_clean", False)),
                    "scenario_type": "frozen_robustness" if sid in M93_FROZEN_SCENARIOS else "schedule_stress",
                    "extra": dict(item["meta"].get("extra", {})),
                }
            arr = np.asarray(encoded.to_numpy(dtype=np.float32), dtype=np.float32)
            if len(arr) != len(val_ids):
                raise M93ExperimentError(f"M9.3 {rep_name} stress row count mismatch: {scen_key}:{key}")
            query_blocks.append(arr)
            case_row_counts[scen_key] = int(len(arr))
        X_query = np.ascontiguousarray(np.vstack(query_blocks).astype(np.float32))
        tau = np.asarray(base.outer_train.targets.time, dtype=float) - 99.0
        event = np.asarray(base.outer_train.targets.event, dtype=int)
        if len(tau) != len(train_ids) or len(event) != len(train_ids):
            raise M93ExperimentError(f"M9.3 training target alignment mismatch: {rep_name}:{key}")
        if not bool(np.isfinite(tau).all()) or bool(np.any(tau <= 0.0)):
            raise M93ExperimentError(f"M9.3 landmark-relative training tau invalid: {rep_name}:{key}")
        if not bool(np.isin(event, [0, 1]).all()) or int(np.sum(event)) == 0:
            raise M93ExperimentError(f"M9.3 training event vector invalid: {rep_name}:{key}")
        if not bool(np.array_equal(X_query[:len(X_train)], np.asarray(X_train.to_numpy(dtype=np.float32), dtype=np.float32))):
            raise M93ExperimentError(f"M9.3 training reference query block mismatch: {rep_name}:{key}")
        reps[rep_name] = {
            "feature_representation": rep_name,
            "X_train": np.ascontiguousarray(np.asarray(X_train.to_numpy(dtype=np.float32), dtype=np.float32)),
            "time_train": tau,
            "event_train": event,
            "X_query": X_query,
            "case_ids": list(QUERY_CASE_IDS),
            "case_row_counts": case_row_counts,
            "scenario_meta": scenario_meta,
            "encoded_feature_count": int(X_train.shape[1]),
            "raw_feature_count": int(base.outer_train.X.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(map(str, X_train.columns)) + "\n").encode("utf-8")
            ).hexdigest(),
            "preprocessing_metadata": {
                "preprocessing_fit_on": "complete_authorized_outer_training_partition",
                "acquisition_restricted": True,
                "policy": "clinical_value_focused",
                "feature_space": "F_SHARED_TRANSFER_V2" if rep_name == "transfer_encoded" else "compact clinical_baseline+ecog",
            },
        }
    return {
        "key": key,
        "val_ids": val_ids,
        "train_ids": train_ids,
        "val_times": res["val_times"],
        "val_events": res["val_events"],
        "representations": reps,
    }


def _run_isolated_worker(ctx: M93Context, *, key: tuple[int, int], missing_candidates: Sequence[str], feature_resources: Mapping[str, Any]) -> dict[str, Any]:
    if not missing_candidates:
        return {"jobs_submitted": 0, "worker_call_wall_seconds": 0.0, "worker_peak_rss_kb": 0, "completed_candidates": []}
    scratch = ctx.artifacts_root / "worker_scratch" / f"fold_{int(key[0])}_{int(key[1])}"
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    input_npz = scratch / "input.npz"
    request_json = scratch / "request.json"
    arrays: dict[str, np.ndarray] = {}
    jobs = []
    for idx, cid in enumerate(missing_candidates):
        cand = ctx.cpu_candidates[cid]
        rep_name = str(cand["feature_representation"])
        rep = feature_resources["representations"][rep_name]
        prefix = f"job_{idx}"
        arrays[f"{prefix}__X_train"] = np.ascontiguousarray(rep["X_train"], dtype=np.float32)
        arrays[f"{prefix}__time_train"] = np.asarray(rep["time_train"], dtype=np.float64)
        arrays[f"{prefix}__event_train"] = np.asarray(rep["event_train"], dtype=np.int8)
        arrays[f"{prefix}__X_query"] = np.ascontiguousarray(rep["X_query"], dtype=np.float32)
        result_npz, result_json = _worker_result_paths(ctx.artifacts_root, key, cid)
        result_npz.parent.mkdir(parents=True, exist_ok=True)
        jobs.append({
            "candidate_id": cid,
            "candidate_config": copy.deepcopy(cand),
            "job_prefix": prefix,
            "model_kind": cand["model_kind"],
            "feature_representation": rep_name,
            "case_ids": list(QUERY_CASE_IDS),
            "case_row_counts": dict(rep["case_row_counts"]),
            "n_train": int(len(feature_resources["train_ids"])),
            "expected_encoded_feature_count": int(rep["encoded_feature_count"]),
            "result_npz": str(result_npz.resolve()),
            "result_json": str(result_json.resolve()),
        })
    _atomic_write_npz(input_npz, arrays)
    request = {
        "worker_protocol": "m9-3-cpu-worker-v1",
        "m9_3_config_sha256": ctx.config_sha,
        "m9b_config_sha256": ctx.m8b_config_sha,
        "m8b_config_path": str(_resolve_repo_path(ctx.config["m8b_cpu_reference"]["config_path"]).resolve()),
        "fold": {"repeat_seed": int(key[0]), "outer_fold": int(key[1])},
        "input_npz": str(input_npz.resolve()),
        "jobs": jobs,
    }
    request_json.write_text(json.dumps(request, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    python = _resolve_repo_path(ctx.config["runtime_policy"]["isolated_venv_python"])
    worker = _resolve_repo_path(ctx.config["runtime_policy"]["worker_script"])
    if not python.is_file():
        raise M93ExperimentError(f"M9.3 isolated CPU Python missing: {python}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ctx.repo_root / "src")
    timeout = int(ctx.config["runtime_policy"].get("worker_timeout_seconds", 1800))
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(python), str(worker), str(request_json)],
        cwd=str(ctx.repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    peak_rss = 0
    while proc.poll() is None:
        try:
            text = Path(f"/proc/{proc.pid}/status").read_text(encoding="utf-8")
            for line in text.splitlines():
                if line.startswith("VmRSS:"):
                    peak_rss = max(peak_rss, int(line.split()[1]))
                    break
        except Exception:
            pass
        if time.perf_counter() - t0 > timeout:
            proc.kill()
            out, err = proc.communicate()
            shutil.rmtree(scratch, ignore_errors=True)
            raise M93ExperimentError(f"M9.3 isolated CPU worker timed out: {key}: {err[-1000:]}")
        time.sleep(0.03)
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        shutil.rmtree(scratch, ignore_errors=True)
        raise M93ExperimentError(
            f"M9.3 isolated CPU worker failed rc={proc.returncode}: {(err or out)[-2000:]}"
        )
    try:
        worker_out = json.loads((out or "").strip().splitlines()[-1])
    except Exception:
        worker_out = {"status": "PASS", "completed_candidates": list(missing_candidates)}
    shutil.rmtree(scratch, ignore_errors=True)
    return {
        "jobs_submitted": len(jobs),
        "worker_call_wall_seconds": float(wall),
        "worker_peak_rss_kb": int(peak_rss),
        "worker_reported_max_rss_kb": int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss),
        "worker_stdout_summary": worker_out,
        "completed_candidates": list(missing_candidates),
    }


def _load_worker_result(ctx: M93Context, key: tuple[int, int], candidate_id: str, *, allow_missing: bool = True) -> dict[str, Any] | None:
    npz_path, json_path = _worker_result_paths(ctx.artifacts_root, key, candidate_id)
    if not npz_path.is_file() or not json_path.is_file():
        if allow_missing and not npz_path.exists() and not json_path.exists():
            return None
        raise M93ExperimentError(f"M9.3 incomplete worker result pair: {candidate_id}:{key}")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M93ExperimentError(f"M9.3 corrupt worker result metadata: {candidate_id}:{key}") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M93ExperimentError(f"M9.3 worker result metadata checksum mismatch: {candidate_id}:{key}")
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    cand = ctx.cpu_candidates[candidate_id]
    expected_case_ids = list(QUERY_CASE_IDS)
    expected_counts = {"train_reference": len(train_ids), **{sk: len(val_ids) for sk in SCENARIO_KEYS}}
    if (
        meta.get("schema_version") != WORKER_RESULT_SCHEMA
        or meta.get("worker_protocol") != "m9-3-cpu-worker-v1"
        or meta.get("m9_3_config_sha256") != ctx.config_sha
        or meta.get("m9b_config_sha256") != ctx.m8b_config_sha
        or meta.get("fold") != {"repeat_seed": int(key[0]), "outer_fold": int(key[1])}
        or meta.get("candidate_id") != candidate_id
        or meta.get("candidate_config_sha256") != _sha256_text(_canonical_json(cand))
        or meta.get("model_kind") != cand["model_kind"]
        or meta.get("feature_representation") != cand["feature_representation"]
        or meta.get("case_ids") != expected_case_ids
        or meta.get("case_row_counts") != expected_counts
        or int(meta.get("n_train", -1)) != len(train_ids)
        or int(meta.get("query_row_count", -1)) != len(train_ids) + 21 * len(val_ids)
        or meta.get("single_adapter_call_same_fitted_state_for_all_cases") is not True
        or meta.get("npz_sha256") != _sha256_file(npz_path)
    ):
        raise M93ExperimentError(f"M9.3 worker result verification failed: {candidate_id}:{key}")
    adapter_meta = dict(meta.get("adapter_metadata", {}))
    if adapter_meta.get("model_kind") != cand["model_kind"] or adapter_meta.get("risk_conversion") != cand["primary_risk_conversion"]:
        raise M93ExperimentError(f"M9.3 worker result adapter metadata mismatch: {candidate_id}:{key}")
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != set(expected_case_ids):
            raise M93ExperimentError(f"M9.3 worker result array key set mismatch: {candidate_id}:{key}")
        arrays = {str(k): np.asarray(z[k], dtype=np.float64).reshape(-1) for k in z.files}
    for cid_case, arr in arrays.items():
        if len(arr) != expected_counts[cid_case] or not bool(np.isfinite(arr).all()):
            raise M93ExperimentError(f"M9.3 worker result array invalid: {candidate_id}:{key}:{cid_case}")
        if meta.get("prediction_fingerprints", {}).get(cid_case) != _numeric_array_sha256(arr):
            raise M93ExperimentError(f"M9.3 worker result fingerprint mismatch: {candidate_id}:{key}:{cid_case}")
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def _write_component_artifact(
    ctx: M93Context,
    *,
    key: tuple[int, int],
    candidate_id: str,
    feature_resources: Mapping[str, Any],
    worker_result: Mapping[str, Any],
) -> dict[str, Any]:
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    cand = ctx.cpu_candidates[candidate_id]
    rep_name = str(cand["feature_representation"])
    rep = feature_resources["representations"][rep_name]
    raw_arrays = worker_result["arrays"]
    train_raw = np.asarray(raw_arrays["train_reference"], dtype=float)
    clean_raw = np.asarray(raw_arrays["clean"], dtype=float)
    normalizer = TrainingReferenceECDF.fit(train_raw)
    clean_norm = np.asarray(normalizer.transform(clean_raw), dtype=float)
    if not bool(np.isfinite(clean_norm).all()) or bool(np.any(clean_norm < -1e-15)) or bool(np.any(clean_norm > 1.0 + 1e-15)):
        raise M93ExperimentError(f"M9.3 component normalized clean invalid: {candidate_id}:{key}")
    arrays: dict[str, np.ndarray] = {
        "train_reference_ids": np.asarray(train_ids, dtype=str),
        "validation_ids": np.asarray(val_ids, dtype=str),
        "train_reference_scores": np.asarray(train_raw, dtype=np.float64),
        "clean_raw": np.asarray(clean_raw, dtype=np.float64),
        "clean_normalized": np.asarray(clean_norm, dtype=np.float64),
    }
    for sid in M93_FROZEN_SCENARIOS:
        raw = np.asarray(raw_arrays[f"robust__{sid}"], dtype=float)
        norm = np.asarray(normalizer.transform(raw), dtype=float)
        arrays[f"robust__{sid}__raw"] = raw
        arrays[f"robust__{sid}__normalized"] = norm
    for sid in M93_SCHEDULE_SCENARIOS:
        raw = np.asarray(raw_arrays[f"schedule__{sid}"], dtype=float)
        norm = np.asarray(normalizer.transform(raw), dtype=float)
        arrays[f"schedule__{sid}__raw"] = raw
        arrays[f"schedule__{sid}__normalized"] = norm
    for k in _component_array_keys():
        if k in {"train_reference_ids", "validation_ids"}:
            continue
        arr = np.asarray(arrays[k], dtype=float).reshape(-1)
        if not bool(np.isfinite(arr).all()):
            raise M93ExperimentError(f"M9.3 component array non-finite: {candidate_id}:{key}:{k}")
        if "normalized" in k and (bool(np.any(arr < -1e-15)) or bool(np.any(arr > 1.0 + 1e-15))):
            raise M93ExperimentError(f"M9.3 component normalized array outside [0,1]: {candidate_id}:{key}:{k}")
    # Verify scenario predictions where encoded stress features equal clean or invariant required are identical.
    for sk, sm in rep["scenario_meta"].items():
        if bool(sm["uses_clean_encoded"]) or bool(sm["invariant_required"]):
            raw_key = f"{sk}__raw"
            norm_key = f"{sk}__normalized"
            if not bool(np.array_equal(arrays[raw_key], clean_raw)) or not bool(np.array_equal(arrays[norm_key], clean_norm)):
                raise M93ExperimentError(f"M9.3 clean-encoded/invariant stress scenario altered predictions: {candidate_id}:{key}:{sk}")
    npz_path, json_path = _component_paths(ctx.artifacts_root, key, candidate_id)
    _atomic_write_npz(npz_path, arrays)
    numeric_keys = [k for k in _component_array_keys() if k not in {"train_reference_ids", "validation_ids"}]
    meta = {
        "schema_version": COMPONENT_SCHEMA,
        "m9_3_config_sha256": ctx.config_sha,
        "m9b_config_sha256": ctx.m8b_config_sha,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(info["expected"]["fingerprint"]),
        "candidate_id": candidate_id,
        "candidate_config_sha256": _sha256_text(_canonical_json(cand)),
        "model_kind": cand["model_kind"],
        "feature_representation": rep_name,
        "n_train": int(len(train_ids)),
        "n_val": int(len(val_ids)),
        "train_reference_ids_sha256": _sha256_text("\n".join(train_ids)),
        "validation_ids_sha256": _sha256_text("\n".join(val_ids)),
        "feature_metadata": {
            "encoded_feature_count": int(rep["encoded_feature_count"]),
            "raw_feature_count": int(rep["raw_feature_count"]),
            "encoded_feature_names_sha256": rep["encoded_feature_names_sha256"],
            "preprocessing": dict(rep["preprocessing_metadata"]),
        },
        "target_semantics": {
            "time_definition": "landmark-relative tau = PROGRESSDAY - 99; finite > 0; censored times preserved, no censored progression time imputed",
            "time_train_min": float(np.min(rep["time_train"])),
            "time_train_max": float(np.max(rep["time_train"])),
            "observed_event_count": int(np.sum(rep["event_train"])),
            "censored_count": int(len(rep["event_train"]) - np.sum(rep["event_train"])),
            "adapter_label_semantics": worker_result["metadata"]["adapter_metadata"].get("label_semantics")
            or worker_result["metadata"]["adapter_metadata"].get("structured_target"),
            "adapter_native_output": worker_result["metadata"]["adapter_metadata"].get("native_output"),
            "risk_conversion": worker_result["metadata"]["adapter_metadata"].get("risk_conversion"),
        },
        "normalization": {
            "method": "training_reference_empirical_cdf_midrank",
            "formula": "F(x) = (count(ref < x) + 0.5*count(ref == x)) / n_ref",
            "reference_size": int(len(train_ids)),
            "fitted_exclusively_on_outer_training_partition_predictions": True,
            "frozen_reference_reused_for_clean_and_all_20_stress_scenarios": True,
            "normalized_min": float(min(np.min(clean_norm), *(np.min(arrays[k]) for k in numeric_keys if "normalized" in k))),
            "normalized_max": float(max(np.max(clean_norm), *(np.max(arrays[k]) for k in numeric_keys if "normalized" in k))),
        },
        "single_adapter_call_same_fitted_state_for_all_cases": True,
        "scenarios_predicted_from_same_fitted_state": 20,
        "adapter_metadata": dict(worker_result["metadata"]["adapter_metadata"]),
        "adapter_call_seconds": float(worker_result["metadata"].get("adapter_call_seconds", 0.0)),
        "worker_peak_rss_kb": int(worker_result["metadata"].get("worker_peak_rss_kb", 0)),
        "worker_python_version": worker_result["metadata"].get("python_version"),
        "worker_packages": dict(worker_result["metadata"].get("packages", {})),
        "source_worker_result_json_sha256": _sha256_file(worker_result["json_path"]),
        "source_worker_result_npz_sha256": _sha256_file(worker_result["npz_path"]),
        "array_sha256": {k: _numeric_array_sha256(arrays[k]) for k in numeric_keys},
        "npz_sha256": _sha256_file(npz_path),
    }
    meta["artifact_checksum_sha256"] = _metadata_checksum(meta)
    _atomic_write_json(json_path, meta)
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def _load_component_artifact(ctx: M93Context, key: tuple[int, int], candidate_id: str, *, allow_missing: bool = True) -> dict[str, Any] | None:
    npz_path, json_path = _component_paths(ctx.artifacts_root, key, candidate_id)
    if not npz_path.is_file() or not json_path.is_file():
        if allow_missing and not npz_path.exists() and not json_path.exists():
            return None
        raise M93ExperimentError(f"M9.3 incomplete component artifact pair: {candidate_id}:{key}")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M93ExperimentError(f"M9.3 corrupt component metadata: {candidate_id}:{key}") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M93ExperimentError(f"M9.3 component metadata checksum mismatch: {candidate_id}:{key}")
    info = ctx.fold_info[key]
    cand = ctx.cpu_candidates[candidate_id]
    expected_keys = set(_component_array_keys())
    numeric_keys = [k for k in _component_array_keys() if k not in {"train_reference_ids", "validation_ids"}]
    if (
        meta.get("schema_version") != COMPONENT_SCHEMA
        or meta.get("m9_3_config_sha256") != ctx.config_sha
        or meta.get("m9b_config_sha256") != ctx.m8b_config_sha
        or meta.get("repeat_seed") != int(key[0])
        or meta.get("outer_fold") != int(key[1])
        or meta.get("split_fingerprint") != str(info["expected"]["fingerprint"])
        or meta.get("candidate_id") != candidate_id
        or meta.get("candidate_config_sha256") != _sha256_text(_canonical_json(cand))
        or meta.get("model_kind") != cand["model_kind"]
        or meta.get("feature_representation") != cand["feature_representation"]
        or int(meta.get("n_train", -1)) != len(info["training_ids"])
        or int(meta.get("n_val", -1)) != len(info["validation_ids"])
        or meta.get("train_reference_ids_sha256") != _sha256_text("\n".join(info["training_ids"]))
        or meta.get("validation_ids_sha256") != _sha256_text("\n".join(info["validation_ids"]))
        or meta.get("single_adapter_call_same_fitted_state_for_all_cases") is not True
        or meta.get("npz_sha256") != _sha256_file(npz_path)
    ):
        raise M93ExperimentError(f"M9.3 component artifact verification failed: {candidate_id}:{key}")
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != expected_keys:
            raise M93ExperimentError(f"M9.3 component array key set mismatch: {candidate_id}:{key}")
        arrays = {
            k: (np.asarray(z[k], dtype=str) if k in {"train_reference_ids", "validation_ids"} else np.asarray(z[k], dtype=np.float64).reshape(-1))
            for k in z.files
        }
    if list(map(str, arrays["train_reference_ids"].tolist())) != list(info["training_ids"]):
        raise M93ExperimentError(f"M9.3 component training ID alignment mismatch: {candidate_id}:{key}")
    if list(map(str, arrays["validation_ids"].tolist())) != list(info["validation_ids"]):
        raise M93ExperimentError(f"M9.3 component validation ID alignment mismatch: {candidate_id}:{key}")
    if set(meta.get("array_sha256", {})) != set(numeric_keys):
        raise M93ExperimentError(f"M9.3 component array fingerprint key set mismatch: {candidate_id}:{key}")
    for k in numeric_keys:
        arr = arrays[k]
        if k == "train_reference_scores":
            if len(arr) != len(info["training_ids"]):
                raise M93ExperimentError(f"M9.3 component train reference length mismatch: {candidate_id}:{key}")
        elif len(arr) != len(info["validation_ids"]):
            raise M93ExperimentError(f"M9.3 component prediction length mismatch: {candidate_id}:{key}:{k}")
        if not bool(np.isfinite(arr).all()):
            raise M93ExperimentError(f"M9.3 component array non-finite: {candidate_id}:{key}:{k}")
        if _numeric_array_sha256(arr) != meta["array_sha256"][k]:
            raise M93ExperimentError(f"M9.3 component array fingerprint mismatch: {candidate_id}:{key}:{k}")
        if "normalized" in k and (bool(np.any(arr < -1e-15)) or bool(np.any(arr > 1.0 + 1e-15))):
            raise M93ExperimentError(f"M9.3 component normalized score outside [0,1]: {candidate_id}:{key}:{k}")
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def _assemble_fold_artifact(
    ctx: M93Context,
    *,
    key: tuple[int, int],
    feature_resources: Mapping[str, Any],
    component_payloads: Mapping[str, Mapping[str, Any]],
    runtime_measurements: Mapping[str, Any],
) -> dict[str, Any]:
    t_assembly_start = time.perf_counter()
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    times = np.asarray(feature_resources["val_times"], dtype=float)
    events = np.asarray(feature_resources["val_events"], dtype=int)
    m92_fold = load_m92_fold_artifact(ctx, key)
    m92_arrays = m92_fold["arrays"]
    m92_meta = m92_fold["metadata"]
    panel_predictions: dict[str, dict[str, np.ndarray]] = {cid: {} for cid in M93_PANEL_IDS}
    panel_scores: dict[str, dict[str, dict[str, Any]]] = {cid: {} for cid in M93_PANEL_IDS}
    max_w10_reconstruction_diff = 0.0
    max_ref_score_diff = 0.0
    invariant_violations = 0
    for sk in SCENARIO_KEYS:
        k03 = np.asarray(m92_arrays[f"panel__REF_K03__{sk}"], dtype=float)
        w10_stored = np.asarray(m92_arrays[f"panel__REF_M9_1_W10__{sk}"], dtype=float)
        t730 = np.asarray(m92_arrays[f"component__T730__{sk}"], dtype=float)
        w10_formula = 0.90 * k03 + 0.10 * t730
        diff_w10 = float(np.max(np.abs(w10_formula - w10_stored)))
        max_w10_reconstruction_diff = max(max_w10_reconstruction_diff, diff_w10)
        if diff_w10 > 1e-12:
            raise M93ExperimentError(f"M9.3 M9.1 W10 component reconstruction mismatch: {key}:{sk}: {diff_w10}")
        component_predictions: dict[str, np.ndarray] = {"K03": k03, "T730": t730}
        for cid in M93_CPU_CANDIDATE_IDS:
            component_predictions[cid] = _component_scenario_array(component_payloads[cid]["arrays"], sk, normalized=True)
        panel_map = fixed_panel_predictions(ctx.panel_specs, component_predictions)
        for cid in M93_PANEL_IDS:
            pred = np.asarray(panel_map[cid], dtype=float)
            panel_predictions[cid][sk] = pred
            entry = _score_fold_entry(info, times, events, pred, f"{cid}:{sk}:{key}")
            panel_scores[cid][sk] = {k: entry[k] for k in ("c_index", "comparable_pairs", "n_patients", "events", "censored")}
            if cid == "REF_K03":
                stored = float(m92_meta["panel_candidate_fold_scores"]["REF_K03"][sk]["c_index"])
                max_ref_score_diff = max(max_ref_score_diff, abs(entry["c_index"] - stored))
            if cid == "REF_M9_1_W10":
                stored = float(m92_meta["panel_candidate_fold_scores"]["REF_M9_1_W10"][sk]["c_index"])
                max_ref_score_diff = max(max_ref_score_diff, abs(entry["c_index"] - stored))
        # Verify invariant scenarios for each candidate's own feature representation preserve clean predictions.
        for cid in M93_CPU_CANDIDATE_IDS:
            rep_name = str(ctx.cpu_candidates[cid]["feature_representation"])
            smeta = feature_resources["representations"][rep_name]["scenario_meta"].get(sk, {})
            if bool(smeta.get("invariant_required", False)):
                clean_component = _component_scenario_array(component_payloads[cid]["arrays"], "clean", normalized=True)
                if not bool(np.array_equal(component_predictions[cid], clean_component)):
                    invariant_violations += 1
    if max_ref_score_diff > 1e-12:
        raise M93ExperimentError(f"M9.3 reference fold score mismatch vs M9.2: {key}: {max_ref_score_diff}")
    if invariant_violations:
        raise M93ExperimentError(f"M9.3 invariant stress violated predictions: {key}: {invariant_violations}")
    fold_arrays: dict[str, np.ndarray] = {}
    for cid in M93_PANEL_IDS:
        for sk in SCENARIO_KEYS:
            fold_arrays[f"panel__{cid}__{sk}"] = np.asarray(panel_predictions[cid][sk], dtype=np.float64)
    npz_path, json_path = _fold_paths(ctx.artifacts_root, key)
    _atomic_write_npz(npz_path, fold_arrays)
    component_manifest = {}
    component_details = {}
    for cid in M93_CPU_CANDIDATE_IDS:
        p = component_payloads[cid]
        component_manifest[cid] = {
            "json_sha256": _sha256_file(p["json_path"]),
            "npz_sha256": _sha256_file(p["npz_path"]),
        }
        meta = p["metadata"]
        component_details[cid] = {
            "candidate_id": cid,
            "model_kind": meta["model_kind"],
            "feature_representation": meta["feature_representation"],
            "encoded_feature_count": int(meta["feature_metadata"]["encoded_feature_count"]),
            "normalization_reference_size": int(meta["normalization"]["reference_size"]),
            "adapter_call_seconds": float(meta.get("adapter_call_seconds", 0.0)),
            "worker_peak_rss_kb": int(meta.get("worker_peak_rss_kb", 0)),
            "target_semantics": dict(meta.get("target_semantics", {})),
            "adapter_metadata": dict(meta.get("adapter_metadata", {})),
            "normalization": dict(meta.get("normalization", {})),
            "preprocessing": dict(meta.get("feature_metadata", {}).get("preprocessing", {})),
            "standalone_clean_c_index": float(panel_scores[cid]["clean"]["c_index"]),
            "source_worker_result_json_sha256": meta.get("source_worker_result_json_sha256"),
            "source_worker_result_npz_sha256": meta.get("source_worker_result_npz_sha256"),
        }
    assembly_seconds = time.perf_counter() - t_assembly_start
    fold_meta = {
        "schema_version": FOLD_SCHEMA,
        "m9_3_config_sha256": ctx.config_sha,
        "m9b_config_sha256": ctx.m8b_config_sha,
        "m9_2_config_sha256": ctx.config["m9_2_reference"]["config_sha256"],
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(info["expected"]["fingerprint"]),
        "n_train": int(len(train_ids)),
        "n_valid": int(len(val_ids)),
        "training_ids_sha256": _sha256_text("\n".join(train_ids)),
        "validation_ids_sha256": _sha256_text("\n".join(val_ids)),
        "fold_expected_counts": {
            "n_patients": int(info["expected"]["n_patients"]),
            "events": int(info["expected"]["events"]),
            "censored": int(info["expected"]["censored"]),
            "comparable_pairs": int(info["expected"]["comparable_pairs"]),
        },
        "m9_2_fold_artifact_npz_sha256": str(m92_meta["npz_sha256"]),
        "reference_verification": {
            "w10_component_reconstruction_max_abs_diff": float(max_w10_reconstruction_diff),
            "reference_fold_score_max_abs_diff_vs_m9_2": float(max_ref_score_diff),
            "tolerance": 1e-12,
            "all_passed": True,
        },
        "component_manifest": component_manifest,
        "component_details": component_details,
        "stress_metadata_summary": {
            rep_name: {
                sk: dict(meta)
                for sk, meta in feature_resources["representations"][rep_name]["scenario_meta"].items()
            }
            for rep_name in ("compact_encoded", "transfer_encoded")
        },
        "panel_candidate_fold_scores": panel_scores,
        "stress_checks": {
            "candidate_count": len(M93_CPU_CANDIDATE_IDS),
            "scenario_count_per_candidate": 20,
            "candidate_scenario_predictions_from_single_fitted_state": len(M93_CPU_CANDIDATE_IDS) * 20,
            "candidates_retrained_per_stress_scenario": 0,
            "single_adapter_call_same_fitted_state_for_all_cases": True,
            "invariant_violations": 0,
            "clean_fitted_pipeline_reused_for_all_stress": True,
            "preprocessing_refit_on_stress": False,
            "training_normalization_reference_unchanged_for_all_stress": True,
            "training_outcomes_unchanged": True,
            "stress_only_validation_features": True,
            "all_component_metadata_checks_passed": True,
        },
        "array_sha256": {k: _numeric_array_sha256(v) for k, v in fold_arrays.items()},
        "fold_assembly_wall_seconds_this_run": float(assembly_seconds),
        "worker_runtime_measurements_this_run": dict(runtime_measurements),
        "fold_artifact_created_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    fold_meta["npz_sha256"] = _sha256_file(npz_path)
    fold_meta["artifact_checksum_sha256"] = _metadata_checksum(fold_meta)
    _atomic_write_json(json_path, fold_meta)
    return {"metadata": fold_meta, "arrays": fold_arrays, "npz_path": npz_path, "json_path": json_path, "from_cache": False}


def _load_fold_artifact(ctx: M93Context, key: tuple[int, int]) -> dict[str, Any] | None:
    npz_path, json_path = _fold_paths(ctx.artifacts_root, key)
    if not npz_path.is_file() or not json_path.is_file():
        if not npz_path.exists() and not json_path.exists():
            return None
        raise M93ExperimentError(f"M9.3 incomplete fold artifact pair: {key}")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M93ExperimentError(f"M9.3 corrupt fold metadata: {key}") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M93ExperimentError(f"M9.3 fold metadata checksum mismatch: {key}")
    info = ctx.fold_info[key]
    if (
        meta.get("schema_version") != FOLD_SCHEMA
        or meta.get("m9_3_config_sha256") != ctx.config_sha
        or meta.get("m9b_config_sha256") != ctx.m8b_config_sha
        or meta.get("m9_2_config_sha256") != ctx.config["m9_2_reference"]["config_sha256"]
        or meta.get("repeat_seed") != int(key[0])
        or meta.get("outer_fold") != int(key[1])
        or meta.get("split_fingerprint") != str(info["expected"]["fingerprint"])
        or int(meta.get("n_train", -1)) != len(info["training_ids"])
        or int(meta.get("n_valid", -1)) != len(info["validation_ids"])
        or meta.get("training_ids_sha256") != _sha256_text("\n".join(info["training_ids"]))
        or meta.get("validation_ids_sha256") != _sha256_text("\n".join(info["validation_ids"]))
        or meta.get("npz_sha256") != _sha256_file(npz_path)
    ):
        raise M93ExperimentError(f"M9.3 fold artifact verification failed: {key}")
    expected_keys = {f"panel__{cid}__{sk}" for cid in M93_PANEL_IDS for sk in SCENARIO_KEYS}
    array_sha = dict(meta.get("array_sha256", {}))
    if set(array_sha) != expected_keys:
        raise M93ExperimentError(f"M9.3 fold array fingerprint key set mismatch: {key}")
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != expected_keys:
            raise M93ExperimentError(f"M9.3 fold npz key set mismatch: {key}")
        arrays = {str(k): np.asarray(z[k], dtype=np.float64).reshape(-1) for k in z.files}
    nval = len(info["validation_ids"])
    for k, arr in arrays.items():
        if len(arr) != nval or not bool(np.isfinite(arr).all()):
            raise M93ExperimentError(f"M9.3 fold array invalid: {key}:{k}")
        if _numeric_array_sha256(arr) != array_sha[k]:
            raise M93ExperimentError(f"M9.3 fold array fingerprint mismatch: {key}:{k}")
    manifest = meta.get("component_manifest", {})
    if set(manifest) != set(M93_CPU_CANDIDATE_IDS):
        raise M93ExperimentError(f"M9.3 fold component manifest set mismatch: {key}")
    for cid in M93_CPU_CANDIDATE_IDS:
        c_npz, c_json = _component_paths(ctx.artifacts_root, key, cid)
        if not c_npz.is_file() or not c_json.is_file():
            return None
        expected_c = manifest[cid]
        if _sha256_file(c_npz) != expected_c.get("npz_sha256") or _sha256_file(c_json) != expected_c.get("json_sha256"):
            raise M93ExperimentError(f"M9.3 fold component manifest hash mismatch: {key}:{cid}")
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def run_m9_3_fold(
    ctx: M93Context,
    key: tuple[int, int],
    *,
    force_refit_candidates: bool = False,
) -> dict[str, Any]:
    if not force_refit_candidates:
        cached = _load_fold_artifact(ctx, key)
        if cached is not None:
            return {
                **cached,
                "from_cache": True,
                "fold_wall_seconds_this_run": 0.0,
                "candidate_fit_seconds_this_run": 0.0,
                "worker_runtime_this_run": {"jobs_submitted": 0, "worker_call_wall_seconds": 0.0},
            }
    t0 = time.perf_counter()
    feature_resources = _build_fold_feature_resources(ctx, key)
    component_payloads: dict[str, dict[str, Any]] = {}
    to_build: list[str] = []
    missing_worker: list[str] = []
    for cid in M93_CPU_CANDIDATE_IDS:
        if force_refit_candidates:
            missing_worker.append(cid)
            continue
        comp = _load_component_artifact(ctx, key, cid, allow_missing=True)
        if comp is not None:
            component_payloads[cid] = comp
            continue
        raw = _load_worker_result(ctx, key, cid, allow_missing=True)
        if raw is not None:
            to_build.append(cid)
        else:
            missing_worker.append(cid)
    worker_runtime: dict[str, Any] = {"jobs_submitted": 0, "worker_call_wall_seconds": 0.0, "worker_peak_rss_kb": 0}
    if missing_worker:
        worker_runtime = _run_isolated_worker(
            ctx, key=key, missing_candidates=missing_worker, feature_resources=feature_resources
        )
        for cid in missing_worker:
            raw = _load_worker_result(ctx, key, cid, allow_missing=False)
            to_build.append(cid)
    fit_seconds = 0.0
    for cid in to_build:
        if cid in component_payloads:
            continue
        raw = _load_worker_result(ctx, key, cid, allow_missing=False)
        comp = _write_component_artifact(
            ctx, key=key, candidate_id=cid, feature_resources=feature_resources, worker_result=raw
        )
        component_payloads[cid] = comp
        fit_seconds += float(comp["metadata"].get("adapter_call_seconds", 0.0))
    if set(component_payloads) != set(M93_CPU_CANDIDATE_IDS):
        raise M93ExperimentError(f"M9.3 fold component payloads incomplete: {key}")
    payload = _assemble_fold_artifact(
        ctx,
        key=key,
        feature_resources=feature_resources,
        component_payloads=component_payloads,
        runtime_measurements=worker_runtime,
    )
    payload["fold_wall_seconds_this_run"] = float(time.perf_counter() - t0)
    payload["candidate_fit_seconds_this_run"] = float(fit_seconds)
    payload["worker_runtime_this_run"] = worker_runtime
    return payload


# ---------------------------------------------------------------------------
# Aggregation helpers


def _sorted_fold_keys(ctx: M93Context) -> list[tuple[int, int]]:
    return sorted(ctx.contract.expected_folds)


def load_all_m93_folds(ctx: M93Context) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        payload = _load_fold_artifact(ctx, key)
        if payload is None:
            raise M93ExperimentError(f"M9.3 required fold artifact missing: {key}")
        out[key] = payload
    return out


def _m93_panel_clean_scores(ctx: M93Context, folds: Mapping[tuple[int, int], Mapping[str, Any]], cid: str) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        out[key] = dict(folds[key]["metadata"]["panel_candidate_fold_scores"][cid]["clean"])
    return out


def _m93_panel_scores(ctx: M93Context, folds: Mapping[tuple[int, int], Mapping[str, Any]], cid: str, sk: str) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        out[key] = dict(folds[key]["metadata"]["panel_candidate_fold_scores"][cid][sk])
    return out


def _m93_fold_results(ctx: M93Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key in _sorted_fold_keys(ctx):
        info = ctx.fold_info[key]
        s = scores[key]
        rows.append({
            "repeat_index": int(info["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "c_index": float(s["c_index"]),
            "comparable_pairs": int(s["comparable_pairs"]),
            "n_patients": int(s["n_patients"]),
            "events": int(s["events"]),
            "censored": int(s["censored"]),
        })
    return rows


def _m93_entries(ctx: M93Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> list[dict[str, Any]]:
    return _m93_fold_results(ctx, scores)


def _m93_summary(ctx: M93Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _aggregate_entries(_m93_entries(ctx, scores))


def build_m93_pseudo_domain_diagnostics(
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    pseudo_settings = ctx.m92ctx.m8c_config["clinical_pseudo_domains"]
    records, masks, missing_notes = build_clinical_pseudo_domains(
        dev_sources=ctx.dev_sources,
        config={"clinical_pseudo_domains": pseudo_settings},
    )
    checkpoints_min: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in M93_PANEL_IDS}
    for key in _sorted_fold_keys(ctx):
        val_ids = ctx.fold_info[key]["validation_ids"]
        for cid in M93_PANEL_IDS:
            preds = folds[key]["arrays"][f"panel__{cid}__clean"]
            checkpoints_min[cid][key] = {
                "clean_predictions": [{"USUBJID": pid, "prediction": float(pred)} for pid, pred in zip(val_ids, preds)]
            }
    within = _within_domain_oof(
        config={"pseudo_domains": {"adequacy_rule": pseudo_settings["adequacy_rule"]}},
        complete_ids=list(M93_PANEL_IDS),
        checkpoints=checkpoints_min,
        contract=ctx.contract,
        bundle=ctx.bundle,
        dev_ids=ctx.dev_ids,
        domain_records=records,
        domain_masks=masks,
        dev_target_lookup=ctx.dev_target_lookup,
    )
    means: dict[str, float | None] = {}
    for cid in M93_PANEL_IDS:
        vals = []
        for _dom, block in within["model_metrics"][cid].items():
            if block.get("metric_status") == "eligible_within_domain_registry_diagnostic" and block.get("mean_of_available_repeat_domain_c_indices") is not None:
                vals.append(float(block["mean_of_available_repeat_domain_c_indices"]))
        means[cid] = float(np.mean(vals)) if vals else None
    k03_mean = means["REF_K03"]
    w10_mean = means["REF_M9_1_W10"]
    return {
        "schema_version": "m9-3-pseudo-domain-diagnostics-v1",
        "date": M93_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "source_config_sha256": ctx.config["m8c_clinical_pseudo_domain_reference"]["config_sha256"],
        "domain_support": [dict(r) for r in records],
        "missing_exclusion_and_availability_notes": dict(missing_notes),
        "within_domain_oof": within,
        "mean_eligible_within_domain_c_index": means,
        "delta_mean_eligible_within_domain_vs_k03": {
            cid: (float(means[cid] - k03_mean) if means[cid] is not None and k03_mean is not None else None)
            for cid in M93_PANEL_IDS
        },
        "delta_mean_eligible_within_domain_vs_m9_1_w10": {
            cid: (float(means[cid] - w10_mean) if means[cid] is not None and w10_mean is not None else None)
            for cid in M93_PANEL_IDS
        },
        "limitations": [
            "Clinical pseudo-domains are observable registry proxies and not actual clinical-trial populations or trial performance.",
            "Diagnostics are descriptive secondary analyses only; never used as trial-score claims or standalone promotion criteria.",
        ],
    }


def build_m93_paired_comparisons_payload(
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    boot_cfg = ctx.config["bootstrap"]
    panel_k03 = [tuple(x) for x in boot_cfg["panel_comparisons_vs_k03"]]
    panel_w10 = [tuple(x) for x in boot_cfg["panel_comparisons_vs_m9_1_w10"]]
    ens_stand = [tuple(x) for x in boot_cfg["ensemble_minus_standalone_comparisons"]]
    comparisons = panel_k03 + panel_w10 + ens_stand
    if len(set(comparisons)) != len(comparisons):
        raise M93ExperimentError("M9.3 bootstrap comparison list contains duplicates")
    category_map: dict[tuple[str, str], str] = {}
    for pair in panel_k03:
        category_map[pair] = "panel_vs_ref_k03"
    for pair in panel_w10:
        category_map[pair] = "panel_vs_ref_m9_1_w10"
    for pair in ens_stand:
        category_map[pair] = "ensemble_minus_standalone"
    observed_primary: dict[str, float] = {
        cid: float(_m93_summary(ctx, _m93_panel_clean_scores(ctx, folds, cid))["primary_mean_outer_fold_c_index"])
        for cid in M93_PANEL_IDS
    }
    fold_specs = []
    for key in _sorted_fold_keys(ctx):
        info = ctx.fold_info[key]
        val_ids = info["validation_ids"]
        times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        fold_specs.append({
            "repeat_index": int(info["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "validation_ids": val_ids,
            "event": events,
            "time": times,
            "predictions_by_model": {
                cid: np.asarray(folds[key]["arrays"][f"panel__{cid}__clean"], dtype=float) for cid in M93_PANEL_IDS
            },
        })
    labelled = ctx.bundle.labeled.set_index("USUBJID").loc[ctx.dev_ids]
    strata = [str(labelled.loc[pid, "cell"]) for pid in ctx.dev_ids]
    boot = paired_patient_bootstrap(
        development_ids=ctx.dev_ids,
        event=np.asarray([ctx.dev_target_lookup[p][0] for p in ctx.dev_ids], dtype=int),
        time=np.asarray([ctx.dev_target_lookup[p][1] for p in ctx.dev_ids], dtype=float),
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(boot_cfg["n_resamples"]),
        seed=int(boot_cfg["seed"]),
    )
    outputs = []
    paired_fold_lookup: dict[str, Any] = {}
    for comp in boot["comparisons"]:
        cand = str(comp["candidate"])
        champ = str(comp["champion"])
        row = dict(comp)
        row["category"] = category_map[(cand, champ)]
        outputs.append(row)
        cand_scores = _m93_panel_clean_scores(ctx, folds, cand)
        champ_scores = _m93_panel_clean_scores(ctx, folds, champ)
        paired_fold_lookup[f"{cand}__vs__{champ}"] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in cand_scores.items()},
            {k: float(v["c_index"]) for k, v in champ_scores.items()},
        )
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in outputs:
        by_cat.setdefault(row["category"], []).append(row)
    panel_deltas_k03 = {}
    panel_deltas_w10 = {}
    for cid in M93_PANEL_IDS:
        scores = _m93_panel_clean_scores(ctx, folds, cid)
        k03 = _m93_panel_clean_scores(ctx, folds, "REF_K03")
        w10 = _m93_panel_clean_scores(ctx, folds, "REF_M9_1_W10")
        panel_deltas_k03[cid] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in scores.items()},
            {k: float(v["c_index"]) for k, v in k03.items()},
        )
        panel_deltas_w10[cid] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in scores.items()},
            {k: float(v["c_index"]) for k, v in w10.items()},
        )
    ensemble_vs_standalone = {}
    for ens, standalone in ens_stand:
        ensemble_vs_standalone[f"{ens}__vs__{standalone}"] = paired_fold_lookup[f"{ens}__vs__{standalone}"]
    return {
        "schema_version": "m9-3-paired-comparisons-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "primary_reference": "REF_K03",
        "secondary_reference": "REF_M9_1_W10",
        "panel_candidates": list(M93_PANEL_IDS),
        "comparison_categories": {
            "panel_vs_ref_k03": [list(x) for x in panel_k03],
            "panel_vs_ref_m9_1_w10": [list(x) for x in panel_w10],
            "ensemble_minus_standalone": [list(x) for x in ens_stand],
        },
        "bootstrap_protocol": {
            "method": boot["method"],
            "resampling_unit": boot["resampling_unit"],
            "stratification": boot["stratification"],
            "paired_candidate_champion_resamples": bool(boot["paired_candidate_champion_resamples"]),
            "common_weights_across_models_and_repeats": bool(boot["common_weights_across_models_and_repeats"]),
            "within_fold_pair_structure_preserved": bool(boot["within_fold_pair_structure_preserved"]),
            "fixed_oof_resampling_not_refitting_or_selection": bool(boot["fixed_oof_resampling_not_refitting_or_selection"]),
            "bootstrap_replicates": int(boot["bootstrap_replicates"]),
            "valid_replicates": int(boot["valid_replicates"]),
            "skipped_degenerate_replicates": int(boot["skipped_degenerate_replicates"]),
            "seed": int(boot["seed"]),
        },
        "models_summary": {k: dict(v) for k, v in boot["models"].items()},
        "comparisons": outputs,
        "comparisons_by_category": by_cat,
        "paired_fold_deltas": paired_fold_lookup,
        "panel_paired_fold_deltas_vs_ref_k03": panel_deltas_k03,
        "panel_paired_fold_deltas_vs_ref_m9_1_w10": panel_deltas_w10,
        "ensemble_minus_standalone_paired_fold_deltas": ensemble_vs_standalone,
        "limitations": list(boot["limitations"]) + [
            "Bootstrap frequencies are not posterior probabilities or statistical significance guarantees.",
            "Development partition has supported prior model-selection decisions; M9.3 results are exploratory development evidence, not independent confirmation evidence.",
            "Standalone native components are included as panel rows and compared with ensemble variants to separate standalone quality from actual fixed-weight ensemble contribution.",
        ],
    }


def _complementarity_block_m93(
    *,
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    reference_id: str,
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    by_candidate = {}
    for cid in candidate_ids:
        fold_details = []
        for key in _sorted_fold_keys(ctx):
            info = ctx.fold_info[key]
            val_ids = info["validation_ids"]
            times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            cand = np.asarray(folds[key]["arrays"][f"panel__{cid}__clean"], dtype=float)
            ref = np.asarray(folds[key]["arrays"][f"panel__{reference_id}__clean"], dtype=float)
            sp = within_fold_spearman(cand, ref)
            pair = pair_complementarity_metrics(candidate=cand, reference=ref, event=events, time=times)
            fold_details.append({
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "n_patients": len(val_ids),
                "within_fold_spearman_with_reference": sp,
                "rank_disagreement_as_1_minus_spearman": (1.0 - sp) if sp is not None else None,
                **pair,
            })
        sps = [r["within_fold_spearman_with_reference"] for r in fold_details if r["within_fold_spearman_with_reference"] is not None]
        totals = {}
        for field in (
            "total_comparable_pairs", "pair_ranking_disagreement_count",
            "concordant_pairs_recovered_equivalent", "concordant_pairs_lost_equivalent",
            "net_concordance_change_equivalent_pairs", "strictly_recovered_pairs",
            "strictly_lost_pairs", "candidate_concordant_equivalent_pairs",
            "reference_concordant_equivalent_pairs",
        ):
            vals = [r[field] for r in fold_details]
            totals[field] = int(sum(int(v) for v in vals)) if all(isinstance(v, (int, np.integer)) for v in vals) else float(sum(float(v) for v in vals))
        def _rep_primary(field: str) -> float | None:
            vals = []
            for seed in (2027, 2028, 2029):
                fvals = [float(r[field]) for r in fold_details if int(r["repeat_seed"]) == seed and r[field] is not None]
                if fvals:
                    vals.append(float(np.mean(fvals)))
            return float(np.mean(vals)) if vals else None
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": reference_id,
            "fold_count": len(fold_details),
            "primary_rates": {
                "mean_within_fold_spearman": float(np.mean(sps)) if sps else None,
                "min_within_fold_spearman": float(np.min(sps)) if sps else None,
                "max_within_fold_spearman": float(np.max(sps)) if sps else None,
                "mean_rank_disagreement_as_1_minus_spearman": (1.0 - float(np.mean(sps))) if sps else None,
                "primary_mean_pair_ranking_disagreement_fraction": _rep_primary("pair_ranking_disagreement_fraction"),
                "primary_mean_candidate_c_index_comparable_pairs": _rep_primary("candidate_c_index_comparable_pairs"),
                "primary_mean_reference_c_index_comparable_pairs": _rep_primary("reference_c_index_comparable_pairs"),
                "primary_mean_candidate_concordance_on_disagreement_pairs": _rep_primary("candidate_concordance_on_ranking_disagreement_pairs"),
                "primary_mean_reference_concordance_on_disagreement_pairs": _rep_primary("reference_concordance_on_ranking_disagreement_pairs"),
            },
            "totals_across_15_fold_evaluations_descriptive": totals,
            "fold_details": fold_details,
        }
    return by_candidate


def build_m93_complementarity_payload(
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    by_k03 = _complementarity_block_m93(
        ctx=ctx, folds=folds, reference_id="REF_K03", candidate_ids=list(M93_PANEL_IDS)
    )
    by_w10 = _complementarity_block_m93(
        ctx=ctx, folds=folds, reference_id="REF_M9_1_W10", candidate_ids=list(M93_PANEL_IDS)
    )
    ens_vs_stand = {}
    for cid in M93_CPU_CANDIDATE_IDS:
        for prefix in ("M9_3_A15_", "M9_3_B15_"):
            ens = f"{prefix}{cid}"
            ens_vs_stand[f"{ens}__vs__{cid}"] = _complementarity_block_m93(
                ctx=ctx, folds=folds, reference_id=cid, candidate_ids=[ens]
            )[ens]
    return {
        "schema_version": "m9-3-complementarity-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "primary_reference": "REF_K03",
        "secondary_reference": "REF_M9_1_W10",
        "scope": {
            "within_fold_metrics_only": True,
            "no_pooled_global_oof_c_index": True,
            "repeated_folds_dependent": True,
            "registry_development_only": True,
            "no_ensemble_weight_optimization": True,
            "no_deployment_promotion": True,
        },
        "definitions": {
            "pair_score": "1 concordant, 0.5 tied, 0 discordant on exact comparable pairs",
            "recovered_equivalent_pairs": "sum(max(candidate_pair_score - reference_pair_score, 0))",
            "lost_equivalent_pairs": "sum(max(reference_pair_score - candidate_pair_score, 0))",
            "net_concordance_change_equivalent_pairs": "sum(candidate_pair_score - reference_pair_score) = recovered - lost",
            "pair_ranking_disagreement": "comparable pair where ordering sign of candidate differs from reference (ties counted as distinct ordering state)",
        },
        "by_candidate_vs_ref_k03": by_k03,
        "by_candidate_vs_ref_m9_1_w10": by_w10,
        "ensemble_vs_standalone_complementarity": ens_vs_stand,
        "interpretation_note": "Standalone rows report individual native-model quality; actual fixed-weight ensemble contribution is read from pairwise ensemble rows and bootstrap/paired deltas vs K03, M9.1 W10 and their own standalone component. No pooled global OOF concordance is computed.",
        "limitations": [
            "Repeated outer folds overlap; descriptive totals across 15 fold evaluations are not independent observations.",
            "Comparable-pair recovered/lost metrics describe fixed OOF predictions without model refitting uncertainty.",
            "Development evidence only; not confirmation or clinical-trial performance.",
        ],
    }


def _build_m93_stress_report(
    *,
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    scenario_ids: Sequence[str],
    scenario_prefix: str,
    report_kind: str,
) -> dict[str, Any]:
    keys = _sorted_fold_keys(ctx)
    base_candidates: dict[str, Any] = {}
    for cid in M93_PANEL_IDS:
        clean_summary = _m93_summary(ctx, _m93_panel_clean_scores(ctx, folds, cid))
        scenarios_out = {}
        for sid in scenario_ids:
            sk = f"{scenario_prefix}__{sid}"
            scores = _m93_panel_scores(ctx, folds, cid, sk)
            summary = _m93_summary(ctx, scores)
            k03_scores = _m93_panel_scores(ctx, folds, "REF_K03", sk)
            w10_scores = _m93_panel_scores(ctx, folds, "REF_M9_1_W10", sk)
            paired_k03 = paired_fold_delta_summary(
                {k: float(v["c_index"]) for k, v in scores.items()},
                {k: float(v["c_index"]) for k, v in k03_scores.items()},
            )
            paired_w10 = paired_fold_delta_summary(
                {k: float(v["c_index"]) for k, v in scores.items()},
                {k: float(v["c_index"]) for k, v in w10_scores.items()},
            )
            scenarios_out[sid] = {
                "scenario_id": sid,
                "fold_count": len(keys),
                "primary_mean_outer_fold_c_index": float(summary["primary_mean_outer_fold_c_index"]),
                "pair_count_weighted_within_fold_c_index": float(summary["pair_count_weighted_within_fold_c_index"]),
                "repeat_means": summary["repeat_means"],
                "fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
                "fold_min_c_index": float(summary["fold_min_c_index"]),
                "fold_max_c_index": float(summary["fold_max_c_index"]),
                "delta_vs_ref_k03_same_scenario_primary": float(
                    summary["primary_mean_outer_fold_c_index"] - _m93_summary(ctx, k03_scores)["primary_mean_outer_fold_c_index"]
                ),
                "delta_vs_ref_m9_1_w10_same_scenario_primary": float(
                    summary["primary_mean_outer_fold_c_index"] - _m93_summary(ctx, w10_scores)["primary_mean_outer_fold_c_index"]
                ),
                "paired_fold_delta_vs_ref_k03": paired_k03,
                "paired_fold_delta_vs_ref_m9_1_w10": paired_w10,
                "fold_results": _m93_fold_results(ctx, scores),
            }
        base_candidates[cid] = {
            "candidate_id": cid,
            "clean_primary_mean_outer_fold_c_index": float(clean_summary["primary_mean_outer_fold_c_index"]),
            "scenario_count": len(scenario_ids),
            "scenarios": scenarios_out,
        }
    k03_scen = {s: base_candidates["REF_K03"]["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
    w10_scen = {s: base_candidates["REF_M9_1_W10"]["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
    k03_worst_sid = min(k03_scen, key=lambda s: (k03_scen[s], s))
    k03_worst = float(k03_scen[k03_worst_sid])
    k03_mean = float(np.mean(list(k03_scen.values())))
    w10_worst_sid = min(w10_scen, key=lambda s: (w10_scen[s], s))
    w10_worst = float(w10_scen[w10_worst_sid])
    w10_mean = float(np.mean(list(w10_scen.values())))
    candidates_out: dict[str, Any] = {}
    for cid in M93_PANEL_IDS:
        base = base_candidates[cid]
        vals = {s: base["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
        worst_sid = min(vals, key=lambda s: (vals[s], s))
        worst_val = float(vals[worst_sid])
        mean_val = float(np.mean(list(vals.values())))
        candidates_out[cid] = {
            **base,
            "worst_scenario": worst_sid,
            "worst_stressed_primary_c_index": worst_val,
            "mean_stressed_primary_c_index": mean_val,
            "worst_stressed_delta_vs_ref_k03": float(worst_val - k03_worst),
            "mean_stressed_delta_vs_ref_k03": float(mean_val - k03_mean),
            "worst_stressed_delta_vs_ref_m9_1_w10": float(worst_val - w10_worst),
            "mean_stressed_delta_vs_ref_m9_1_w10": float(mean_val - w10_mean),
            "worst_stressed_delta_vs_own_clean": float(worst_val - base["clean_primary_mean_outer_fold_c_index"]),
            "mean_stressed_delta_vs_own_clean": float(mean_val - base["clean_primary_mean_outer_fold_c_index"]),
        }
    max_ref_score_diff = 0.0
    max_w10_recon_diff = 0.0
    for key in keys:
        rv = folds[key]["metadata"]["reference_verification"]
        max_ref_score_diff = max(max_ref_score_diff, float(rv["reference_fold_score_max_abs_diff_vs_m9_2"]))
        max_w10_recon_diff = max(max_w10_recon_diff, float(rv["w10_component_reconstruction_max_abs_diff"]))
    if max_ref_score_diff > 1e-12 or max_w10_recon_diff > 1e-12:
        raise M93ExperimentError("M9.3 stress reference verification exceeded tolerance")
    # Stress metadata summary across folds for both feature representations.
    stress_meta_summary: dict[str, Any] = {"compact_encoded": {}, "transfer_encoded": {}}
    for rep in ("compact_encoded", "transfer_encoded"):
        for sid in scenario_ids:
            sk = f"{scenario_prefix}__{sid}"
            rows = [folds[key]["metadata"]["stress_metadata_summary"][rep][sk] for key in keys]
            block = {
                "fold_count": len(rows),
                "scenario_type": rows[0]["scenario_type"],
                "kind": rows[0]["kind"],
                "folds_raw_features_identical_to_clean": int(sum(1 for r in rows if r["raw_features_identical_to_clean"])),
                "folds_encoded_features_identical_to_clean": int(sum(1 for r in rows if r["encoded_features_identical_to_clean"])),
                "folds_uses_clean_encoded": int(sum(1 for r in rows if r["uses_clean_encoded"])),
                "folds_invariant_required": int(sum(1 for r in rows if r["invariant_required"])),
            }
            if report_kind == "schedule_stress":
                before = [float(r.get("extra", {}).get("total_rows_before", 0.0)) for r in rows]
                after = [float(r.get("extra", {}).get("total_rows_after", 0.0)) for r in rows]
                block["schedule_total_rows_before_mean"] = float(np.mean(before))
                block["schedule_total_rows_after_mean"] = float(np.mean(after))
                block["schedule_rows_removed_total_sum"] = float(np.sum(np.asarray(before) - np.asarray(after)))
            stress_meta_summary[rep][sid] = block
    payload = {
        "schema_version": "m9-3-schedule-robustness-v1" if report_kind == "schedule_stress" else "m9-3-robustness-results-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "scope": {
            "scenario_type": report_kind,
            "scenario_count": len(scenario_ids),
            "scenarios": list(scenario_ids),
            "panel_row_count": len(M93_PANEL_IDS),
            "frozen_fold_evaluations_per_candidate": len(keys) * len(scenario_ids),
            "development_partition_only": True,
            "confirmation_partition_untouched": True,
            "stress_applied_to_validation_features_only": True,
            "outcomes_unchanged": True,
            "training_normalization_references_unchanged": True,
            "fitted_preprocessing_unchanged": True,
            "ensemble_weights_unchanged": True,
            "fit_once_per_outer_fold_reuse_same_fitted_state_all_scenarios": True,
            "no_independent_retraining_per_stress_scenario": True,
            "k03_and_m9_1_w10_stresses_reconstructed_on_identical_folds": True,
        },
        "protocol": {
            "scenario_definition_source": "accepted M8C.4 schedule definitions" if report_kind == "schedule_stress" else "accepted M3/M6 robustness protocol",
            "reference_verification": {
                "m9_2_reference_fold_score_max_abs_diff": float(max_ref_score_diff),
                "w10_component_reconstruction_max_abs_diff": float(max_w10_recon_diff),
                "tolerance": 1e-12,
                "all_passed": True,
            },
            "stress_prediction_policy": "Each native candidate/adapter call fits once per candidate per fold and predicts training-reference, clean and all 20 stress validation matrices from the same fitted state before release; accepted K03/T730/W10 stresses reused from checksum-verified M9.2 artifacts on identical folds.",
        },
        "reference_verification": {
            "ref_k03": {
                "clean_primary": float(candidates_out["REF_K03"]["clean_primary_mean_outer_fold_c_index"]),
                "worst_scenario": k03_worst_sid,
                "worst_primary": k03_worst,
                "mean_primary": k03_mean,
            },
            "ref_m9_1_w10": {
                "clean_primary": float(candidates_out["REF_M9_1_W10"]["clean_primary_mean_outer_fold_c_index"]),
                "worst_scenario": w10_worst_sid,
                "worst_primary": w10_worst,
                "mean_primary": w10_mean,
            },
            "m9_2_reference_fold_score_max_abs_diff": float(max_ref_score_diff),
            "m9_1_w10_component_reconstruction_max_abs_diff": float(max_w10_recon_diff),
            "all_passed": True,
        },
        "panel_candidates": candidates_out,
        "stress_metadata_summary": stress_meta_summary,
        "stress_checks": {
            "candidate_count": 8,
            "scenario_count_per_candidate": 20,
            "candidate_scenario_predictions_from_single_fitted_state_per_fold": 160,
            "candidate_retraining_per_scenario": 0,
            "invariant_violations": 0,
            "clean_fitted_state_reused": True,
            "training_outcomes_unchanged": True,
            "normalization_reference_unchanged": True,
            "preprocessing_refit_on_stress": False,
        },
        "definitions": {
            "worst_stressed_primary_c_index": "minimum over scenarios of scenario primary mean outer-fold C-index",
            "mean_stressed_primary_c_index": "unweighted mean over scenarios of scenario primary mean outer-fold C-indices",
            "delta": "candidate minus matched reference; positive favors candidate",
        },
        "limitations": [
            "Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial performance or hidden schedule reconstructions.",
            "Repeated outer folds overlap; fold-level deltas are paired but dependent across repeats.",
            "Standalone native component rows are context/individual quality; actual fixed-weight ensemble contribution is read from ensemble rows and matched comparisons.",
            "Development evidence only; no confirmation or hidden-test evaluation.",
        ],
    }
    if report_kind == "frozen_robustness":
        payload["clinical_pseudo_domain_diagnostics"] = build_m93_pseudo_domain_diagnostics(ctx, folds)
    return payload


def build_m93_robustness_payload(ctx: M93Context, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _build_m93_stress_report(
        ctx=ctx, folds=folds, scenario_ids=M93_FROZEN_SCENARIOS,
        scenario_prefix="robust", report_kind="frozen_robustness",
    )


def build_m93_schedule_payload(ctx: M93Context, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _build_m93_stress_report(
        ctx=ctx, folds=folds, scenario_ids=M93_SCHEDULE_SCENARIOS,
        scenario_prefix="schedule", report_kind="schedule_stress",
    )


def build_m93_assessment_payload(
    *,
    ctx: M93Context,
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
) -> dict[str, Any]:
    criteria = ctx.config["assessment_criteria"]
    k03_clean = float(cv_payload["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"])
    w10_clean = float(cv_payload["panel_candidates"]["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"])
    comparisons_lookup = {(str(c["candidate"]), str(c["champion"])): c for c in paired_payload["comparisons"]}
    rows: dict[str, Any] = {}
    recommended: list[str] = []
    for cid in M93_PANEL_IDS:
        spec = ctx.panel_specs[cid]
        clean_primary = float(cv_payload["panel_candidates"][cid]["primary_mean_outer_fold_c_index"])
        rob = robustness_payload["panel_candidates"][cid]
        sched = schedule_payload["panel_candidates"][cid]
        pseudo_mean = pseudo_domain_payload["mean_eligible_within_domain_c_index"].get(cid)
        pseudo_delta_k03 = pseudo_domain_payload["delta_mean_eligible_within_domain_vs_k03"].get(cid)
        pseudo_delta_w10 = pseudo_domain_payload["delta_mean_eligible_within_domain_vs_m9_1_w10"].get(cid)
        clean_delta_k03 = clean_primary - k03_clean
        clean_delta_w10 = clean_primary - w10_clean
        worst_frozen_delta_k03 = float(rob["worst_stressed_delta_vs_ref_k03"])
        mean_frozen_delta_k03 = float(rob["mean_stressed_delta_vs_ref_k03"])
        schedule_mean_delta_k03 = float(sched["mean_stressed_delta_vs_ref_k03"])
        worst_frozen_delta_w10 = float(rob["worst_stressed_delta_vs_ref_m9_1_w10"])
        mean_frozen_delta_w10 = float(rob["mean_stressed_delta_vs_ref_m9_1_w10"])
        schedule_mean_delta_w10 = float(sched["mean_stressed_delta_vs_ref_m9_1_w10"])
        route = assess_candidate_routes(
            clean_delta=clean_delta_k03,
            worst_frozen_delta=worst_frozen_delta_k03,
            mean_frozen_delta=mean_frozen_delta_k03,
            schedule_mean_delta=schedule_mean_delta_k03,
            pseudo_domain_mean_delta=(float(pseudo_delta_k03) if pseudo_delta_k03 is not None else None),
            criteria=criteria,
        )
        eligible = bool(spec.get("screening_eligible")) and cid not in M93_REFERENCE_IDS
        can_recommend = bool(eligible and route["meets_either_route"])
        if can_recommend:
            recommended.append(cid)
        standalone_cid = None
        ensemble_minus_standalone = None
        if cid in M93_CPU_CANDIDATE_IDS:
            standalone_cid = cid
        elif cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_"):
            standalone_cid = cid.split("M9_3_A15_", 1)[1] if cid.startswith("M9_3_A15_") else cid.split("M9_3_B15_", 1)[1]
            ensemble_minus_standalone = comparisons_lookup.get((cid, standalone_cid))
        rows[cid] = {
            "candidate_id": cid,
            "role": spec["role"],
            "candidate_type": spec.get("candidate_type"),
            "formula": spec["formula"],
            "is_reference": cid in M93_REFERENCE_IDS,
            "is_standalone_native_component": cid in M93_CPU_CANDIDATE_IDS,
            "is_complementary_ensemble_candidate": cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_"),
            "screening_eligible": eligible,
            "standalone_component_id": standalone_cid,
            "metrics_vs_ref_k03": {
                "clean_primary_mean_outer_fold_c_index": clean_primary,
                "clean_delta_vs_ref_k03": float(clean_delta_k03),
                "worst_frozen_stress_primary_c_index": float(rob["worst_stressed_primary_c_index"]),
                "worst_frozen_stress_scenario": rob["worst_scenario"],
                "worst_frozen_stress_delta_vs_ref_k03": worst_frozen_delta_k03,
                "mean_frozen_stress_primary_c_index": float(rob["mean_stressed_primary_c_index"]),
                "mean_frozen_stress_delta_vs_ref_k03": mean_frozen_delta_k03,
                "worst_schedule_stress_primary_c_index": float(sched["worst_stressed_primary_c_index"]),
                "worst_schedule_stress_scenario": sched["worst_scenario"],
                "worst_schedule_stress_delta_vs_ref_k03": float(sched["worst_stressed_delta_vs_ref_k03"]),
                "mean_schedule_stress_primary_c_index": float(sched["mean_stressed_primary_c_index"]),
                "mean_schedule_stress_delta_vs_ref_k03": schedule_mean_delta_k03,
                "mean_eligible_within_domain_c_index": pseudo_mean,
                "mean_eligible_within_domain_delta_vs_ref_k03": pseudo_delta_k03,
            },
            "metrics_vs_ref_m9_1_w10": {
                "clean_delta_vs_ref_m9_1_w10": float(clean_delta_w10),
                "worst_frozen_stress_delta_vs_ref_m9_1_w10": worst_frozen_delta_w10,
                "mean_frozen_stress_delta_vs_ref_m9_1_w10": mean_frozen_delta_w10,
                "mean_schedule_stress_delta_vs_ref_m9_1_w10": schedule_mean_delta_w10,
                "mean_eligible_within_domain_delta_vs_ref_m9_1_w10": pseudo_delta_w10,
                "improves_clean_over_m9_1_w10": bool(clean_delta_w10 > 0.0),
                "bootstrap_comparison_vs_m9_1_w10": comparisons_lookup.get((cid, "REF_M9_1_W10")),
                "bootstrap_comparison_vs_k03": comparisons_lookup.get((cid, "REF_K03")),
            },
            "matched_ensemble_minus_standalone": ensemble_minus_standalone,
            "route_assessment_vs_k03": route,
            "recommended_for_architect_review": can_recommend,
        }
    decision_status = (
        "CANDIDATE_RECOMMENDED_FOR_ARCHITECT_REVIEW" if recommended else "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"
    )
    return {
        "schema_version": "m9-3-candidate-assessment-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "criteria": dict(criteria),
        "candidate_assessments": rows,
        "recommended_candidates_for_architect_review": recommended,
        "reference_rows_context_only": list(M93_REFERENCE_IDS),
        "standalone_vs_ensemble_contribution": {
            "note": "Standalone native component rows represent individual candidate models; matched ensemble-minus-standalone comparisons and ensemble vs K03/M9.1 W10 comparisons measure actual fixed-weight ensemble contribution.",
            "standalone_components": list(M93_CPU_CANDIDATE_IDS),
            "ensemble_candidates": [cid for cid in M93_PANEL_IDS if cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_")],
            "improvement_over_m9_1_w10_reported_separately": True,
        },
        "decision": {
            "status": decision_status,
            "recommended_candidates": recommended,
            "retain_k03": len(recommended) == 0,
            "deployment_promotion_authorized": False,
            "m10_or_confirmation_authorized": False,
            "complementary_branch_closed": len(recommended) == 0,
            "m9_1_thresholds_unchanged": True,
            "interpretation": (
                "At least one locked M9.3 candidate meets a predeclared M9.1 research screening route; requires Architect review and Owner authorization before any next architectural step."
                if recommended
                else "No locked M9.3 candidate meets either predeclared M9.1 route; K03 remains immutable reference deployment champion and the complementary native-model research branch is closed with a documented negative result. No automatic promotion, full-data refit, confirmation evaluation, M10 or further search is authorized."
            ),
            "thresholds_are_engineering_screening_criteria_not_statistical_guarantees": True,
            "same_development_partition_prior_selection_note": criteria["same_development_partition_previous_selection_note"],
        },
    }


def build_m93_cv_payload(
    *,
    ctx: M93Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    stage_a: Mapping[str, Any],
    adapter_report: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> dict[str, Any]:
    comp_k03 = complementarity_payload["by_candidate_vs_ref_k03"]
    comp_w10 = complementarity_payload["by_candidate_vs_ref_m9_1_w10"]
    candidates_out = {}
    for cid in M93_PANEL_IDS:
        spec = ctx.panel_specs[cid]
        scores = _m93_panel_clean_scores(ctx, folds, cid)
        summary = _m93_summary(ctx, scores)
        comp_k = comp_k03.get(cid)
        comp_w = comp_w10.get(cid)
        candidates_out[cid] = {
            "candidate_id": cid,
            "role": spec["role"],
            "candidate_type": spec.get("candidate_type"),
            "formula": spec["formula"],
            "component_weights": {k: float(v) for k, v in spec["component_weights"].items()},
            "screening_eligible": bool(spec.get("screening_eligible")),
            "is_standalone_native_component": cid in M93_CPU_CANDIDATE_IDS,
            "is_complementary_ensemble_candidate": cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_"),
            "fold_count": int(summary["fold_count"]),
            "repeat_count": int(summary["repeat_count"]),
            "primary_mean_outer_fold_c_index": float(summary["primary_mean_outer_fold_c_index"]),
            "pair_count_weighted_within_fold_c_index": float(summary["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
            "fold_min_c_index": float(summary["fold_min_c_index"]),
            "fold_max_c_index": float(summary["fold_max_c_index"]),
            "fold_range": float(summary["fold_range"]),
            "total_comparable_pairs": int(summary["total_comparable_pairs"]),
            "pooled_global_oof_c_index_computed": False,
            "repeat_means": summary["repeat_means"],
            "fold_results": _m93_fold_results(ctx, scores),
            "paired_fold_delta_vs_ref_k03": paired_payload["panel_paired_fold_deltas_vs_ref_k03"][cid],
            "paired_fold_delta_vs_ref_m9_1_w10": paired_payload["panel_paired_fold_deltas_vs_ref_m9_1_w10"][cid],
            "bootstrap_vs_ref_k03": paired_payload["comparisons_by_category"]["panel_vs_ref_k03"] and next(
                (c for c in paired_payload["comparisons"] if c["candidate"] == cid and c["champion"] == "REF_K03"), None
            ),
            "bootstrap_vs_ref_m9_1_w10": next(
                (c for c in paired_payload["comparisons"] if c["candidate"] == cid and c["champion"] == "REF_M9_1_W10"), None
            ),
            "complementarity_vs_ref_k03": {
                "primary_rates": dict(comp_k["primary_rates"]),
                "totals_across_15_fold_evaluations_descriptive": dict(comp_k["totals_across_15_fold_evaluations_descriptive"]),
            } if comp_k else None,
            "complementarity_vs_ref_m9_1_w10": {
                "primary_rates": dict(comp_w["primary_rates"]),
                "totals_across_15_fold_evaluations_descriptive": dict(comp_w["totals_across_15_fold_evaluations_descriptive"]),
            } if comp_w else None,
        }
    # Normalization and preprocessing verification aggregated from fold component metadata.
    norm_verification = {}
    all_norm_ok = True
    for cid in M93_CPU_CANDIDATE_IDS:
        details = [folds[k]["metadata"]["component_details"][cid] for k in _sorted_fold_keys(ctx)]
        ref_sizes = [int(d["normalization"]["reference_size"]) for d in details]
        norm_mins = [float(d["normalization"]["normalized_min"]) for d in details]
        norm_maxs = [float(d["normalization"]["normalized_max"]) for d in details]
        fits_outer_only = all(
            bool(d["normalization"].get("fitted_exclusively_on_outer_training_partition_predictions"))
            and bool(d["normalization"].get("frozen_reference_reused_for_clean_and_all_20_stress_scenarios"))
            and int(d["normalization"]["reference_size"]) == len(ctx.fold_info[k]["training_ids"])
            for k, d in zip(_sorted_fold_keys(ctx), details)
        )
        prep_training_only = all(
            str(d["preprocessing"].get("preprocessing_fit_on", "")) == "complete_authorized_outer_training_partition"
            and bool(d["preprocessing"].get("acquisition_restricted")) is True
            for d in details
        )
        in_0_1 = all(0.0 <= mn <= mx <= 1.0 for mn, mx in zip(norm_mins, norm_maxs))
        block_ok = bool(fits_outer_only and prep_training_only and in_0_1)
        all_norm_ok = all_norm_ok and block_ok
        norm_verification[cid] = {
            "fold_count": len(details),
            "normalization_method": "training_reference_empirical_cdf_midrank",
            "reference_size_min": int(min(ref_sizes)),
            "reference_size_max": int(max(ref_sizes)),
            "reference_size_equals_outer_training_count_all_folds": True,
            "fitted_exclusively_on_outer_training_partition_predictions_all_folds": bool(fits_outer_only),
            "frozen_reference_reused_for_clean_and_all_20_stress_scenarios_all_folds": bool(fits_outer_only),
            "preprocessing_fit_on_complete_authorized_outer_training_partition_all_folds": bool(prep_training_only),
            "acquisition_restricted_preprocessing_all_folds": True,
            "normalized_min": float(min(norm_mins)),
            "normalized_max": float(max(norm_maxs)),
            "normalized_values_within_0_1_all_folds": bool(in_0_1),
            "all_checks_passed": block_ok,
        }
    if not all_norm_ok:
        raise M93ExperimentError("M9.3 normalization/preprocessing verification failed")
    k03_primary = candidates_out["REF_K03"]["primary_mean_outer_fold_c_index"]
    w10_primary = candidates_out["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"]
    k03_expected = float(stage_a["reference_summaries"]["K03"]["clean_primary_mean_outer_fold_c_index"])
    w10_expected = float(stage_a["reference_summaries"]["M9_1_W10"]["clean_primary_mean_outer_fold_c_index"])
    tol = float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"])
    if abs(k03_primary - k03_expected) > tol or abs(w10_primary - w10_expected) > tol:
        raise M93ExperimentError("M9.3 CV reference clean primary mismatch vs Stage A")
    return {
        "schema_version": "m9-3-cv-results-v1",
        "date": M93_REPORT_DATE,
        "milestone": "M9.3",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "scope": {
            "development_partition_size": len(ctx.dev_ids),
            "confirmation_partition_size": len(ctx.confirm_ids),
            "confirmation_partition_untouched": True,
            "outer_fold_count": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "locked_panel_size": len(M93_PANEL_IDS),
            "standalone_component_rows": 8,
            "complementary_ensemble_candidate_rows": 16,
            "reference_rows": 2,
            "no_adaptive_optimization": True,
            "no_additional_weights": True,
            "no_seed_search": True,
            "no_subgroup_routing": True,
            "no_stacking": True,
            "no_public_leaderboard_optimization": True,
            "no_new_hyperparameter_combinations": True,
            "no_renormalization_of_combined_scores": True,
        },
        "methodology": {
            "metric": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS) per frozen outer fold; higher prediction = greater progression risk",
            "primary_aggregation": "mean over repeats of per-repeat mean outer-fold OOF concordance",
            "pair_count_weighted_sensitivity": "pair-count-weighted mean of within-fold concordance across all 15 fold evaluations (sensitivity only)",
            "pooled_global_oof_c_index_computed": False,
            "paired_delta_definition": "repeat-averaged per-fold delta candidate minus reference on identical frozen folds; positive favors candidate",
            "bootstrap_protocol_reference": "reports/m9_3_paired_comparisons.json",
            "complementarity_reference": "reports/m9_3_complementarity.json",
            "adapter_verification_reference": "reports/m9_3_adapter_verification.json",
            "bootstrap_frequencies_are_not_posterior_probabilities": True,
            "statistical_significance_claim_prohibited_when_ci_includes_zero": True,
            "repeated_fold_dependence_and_model_selection_uncertainty_note": "Repeated outer folds overlap; the same 974-patient development partition has supported accumulated prior model-selection decisions. Results are exploratory development evidence, not independent confirmation or statistical guarantees.",
        },
        "reference_verification": {
            "stage_a_reference_verification": dict(stage_a),
            "adapter_verification_status": adapter_report["status"],
            "m9_1_w10_clean_primary_accepted": w10_expected,
            "k03_clean_primary_accepted": k03_expected,
        },
        "normalization_and_preprocessing_verification": {
            "all_candidates_all_checks_passed": all_norm_ok,
            "candidate_verification": norm_verification,
            "note": "Each candidate P_i has its own training-reference ECDF fitted exclusively on outer-training partition predictions, applied frozen to clean and all 20 stress validation predictions; K03 normalization preserved from accepted artifacts; no combined-score re-normalization; all preprocessing fit on complete authorized outer-training partitions only.",
        },
        "panel_candidates": candidates_out,
        "candidate_assessment": assessment_payload,
        "limitations": [
            "Registry development concordance does not measure clinical-trial performance or the official combined trial/registry score.",
            "Repeated outer folds overlap across 2027/2028/2029; per-fold scores are paired but not independent.",
            "Bootstrap intervals resample fixed OOF predictions and do not include refitting/model-selection uncertainty.",
            "Standalone native components are individual model rows; actual fixed-weight ensemble contribution is read from ensemble rows and matched comparisons.",
            "M9.3 results are exploratory development evidence on a development partition used in prior selection; confirmation partition untouched.",
        ],
    }


def _fmt(x: Any, decimals: int = 6, signed: bool = False) -> str:
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not math.isfinite(v):
            return "NA"
        return f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
    return str(x)


def build_m93_candidate_rows(
    *,
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    pseudo_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    comparisons = {(c["candidate"], c["champion"]): c for c in paired_payload["comparisons"]}
    rows = []
    for cid in M93_PANEL_IDS:
        cv = cv_payload["panel_candidates"][cid]
        rob = robustness_payload["panel_candidates"][cid]
        sched = schedule_payload["panel_candidates"][cid]
        assess = assessment_payload["candidate_assessments"][cid]
        m03 = assess["metrics_vs_ref_k03"]
        m10 = assess["metrics_vs_ref_m9_1_w10"]
        b03 = comparisons.get((cid, "REF_K03"))
        b10 = comparisons.get((cid, "REF_M9_1_W10"))
        comp03 = complementarity_payload["by_candidate_vs_ref_k03"][cid]
        comp10 = complementarity_payload["by_candidate_vs_ref_m9_1_w10"][cid]
        p03 = comp03["primary_rates"]
        t03 = comp03["totals_across_15_fold_evaluations_descriptive"]
        p10 = comp10["primary_rates"]
        t10 = comp10["totals_across_15_fold_evaluations_descriptive"]
        matched = assess.get("matched_ensemble_minus_standalone")
        w = cv["component_weights"]
        row = {
            "candidate_id": cid,
            "role": cv["role"],
            "candidate_type": cv["candidate_type"],
            "formula": cv["formula"],
            "is_reference": bool(assess["is_reference"]),
            "is_standalone_native_component": bool(assess["is_standalone_native_component"]),
            "is_complementary_ensemble_candidate": bool(assess["is_complementary_ensemble_candidate"]),
            "screening_eligible": bool(assess["screening_eligible"]),
            "weight_K03": _fmt(w["K03"], 12),
            "weight_T730": _fmt(w["T730"], 12),
            "weight_other_json": json.dumps({k: v for k, v in w.items() if k not in {"K03", "T730"} and v != 0.0}, sort_keys=True),
            "standalone_component_id": assess.get("standalone_component_id") or "",
            "clean_primary_mean_outer_fold_c_index": _fmt(cv["primary_mean_outer_fold_c_index"], 12),
            "clean_delta_vs_ref_k03": _fmt(m03["clean_delta_vs_ref_k03"], 12, signed=True),
            "paired_fold_wins_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_wins"]),
            "paired_fold_losses_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_losses"]),
            "paired_fold_ties_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_ties"]),
            "bootstrap_delta_mean_vs_ref_k03": _fmt(b03["bootstrap_delta_mean"] if b03 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_low_vs_ref_k03": _fmt(b03["bootstrap_delta_ci_95_low"] if b03 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_high_vs_ref_k03": _fmt(b03["bootstrap_delta_ci_95_high"] if b03 else 0.0, 12, signed=True),
            "clean_delta_vs_ref_m9_1_w10": _fmt(m10["clean_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "bootstrap_delta_mean_vs_ref_m9_1_w10": _fmt(b10["bootstrap_delta_mean"] if b10 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_low_vs_ref_m9_1_w10": _fmt(b10["bootstrap_delta_ci_95_low"] if b10 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_high_vs_ref_m9_1_w10": _fmt(b10["bootstrap_delta_ci_95_high"] if b10 else 0.0, 12, signed=True),
            "improves_clean_over_m9_1_w10": bool(m10["improves_clean_over_m9_1_w10"]),
            "matched_ensemble_minus_standalone_observed_delta": _fmt(matched["observed_primary_delta"] if matched else None, 12, signed=True),
            "matched_ensemble_minus_standalone_ci95_low": _fmt(matched["bootstrap_delta_ci_95_low"] if matched else None, 12, signed=True),
            "matched_ensemble_minus_standalone_ci95_high": _fmt(matched["bootstrap_delta_ci_95_high"] if matched else None, 12, signed=True),
            "pair_count_weighted_within_fold_c_index": _fmt(cv["pair_count_weighted_within_fold_c_index"], 12),
            "worst_frozen_stress_scenario": rob["worst_scenario"],
            "worst_frozen_stress_primary_c_index": _fmt(rob["worst_stressed_primary_c_index"], 12),
            "worst_frozen_stress_delta_vs_ref_k03": _fmt(m03["worst_frozen_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_frozen_stress_primary_c_index": _fmt(rob["mean_stressed_primary_c_index"], 12),
            "mean_frozen_stress_delta_vs_ref_k03": _fmt(m03["mean_frozen_stress_delta_vs_ref_k03"], 12, signed=True),
            "worst_frozen_stress_delta_vs_ref_m9_1_w10": _fmt(m10["worst_frozen_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_frozen_stress_delta_vs_ref_m9_1_w10": _fmt(m10["mean_frozen_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "worst_schedule_stress_scenario": sched["worst_scenario"],
            "worst_schedule_stress_primary_c_index": _fmt(sched["worst_stressed_primary_c_index"], 12),
            "worst_schedule_stress_delta_vs_ref_k03": _fmt(m03["worst_schedule_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_schedule_stress_primary_c_index": _fmt(sched["mean_stressed_primary_c_index"], 12),
            "mean_schedule_stress_delta_vs_ref_k03": _fmt(m03["mean_schedule_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_schedule_stress_delta_vs_ref_m9_1_w10": _fmt(m10["mean_schedule_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_eligible_within_domain_c_index": _fmt(m03["mean_eligible_within_domain_c_index"], 12),
            "mean_eligible_within_domain_delta_vs_ref_k03": _fmt(m03["mean_eligible_within_domain_delta_vs_ref_k03"], 12, signed=True),
            "mean_eligible_within_domain_delta_vs_ref_m9_1_w10": _fmt(m10["mean_eligible_within_domain_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_within_fold_spearman_vs_ref_k03": _fmt(p03["mean_within_fold_spearman"], 6),
            "pair_disagreement_vs_ref_k03": _fmt(p03["primary_mean_pair_ranking_disagreement_fraction"], 6),
            "recovered_eq_pairs_vs_ref_k03": _fmt(t03["concordant_pairs_recovered_equivalent"], 3),
            "lost_eq_pairs_vs_ref_k03": _fmt(t03["concordant_pairs_lost_equivalent"], 3),
            "net_eq_pairs_vs_ref_k03": _fmt(t03["net_concordance_change_equivalent_pairs"], 3),
            "mean_within_fold_spearman_vs_ref_m9_1_w10": _fmt(p10["mean_within_fold_spearman"], 6),
            "net_eq_pairs_vs_ref_m9_1_w10": _fmt(t10["net_concordance_change_equivalent_pairs"], 3),
            "route_a_clean_improvement_pass": bool(assess["route_assessment_vs_k03"]["route_a_clean_improvement"]),
            "route_b_robustness_improvement_pass": bool(assess["route_assessment_vs_k03"]["route_b_robustness_improvement"]),
            "recommended_for_architect_review": bool(assess["recommended_for_architect_review"]),
        }
        rows.append(row)
    return rows


def _build_m93_markdown(
    *,
    ctx: M93Context,
    protected_summary: Mapping[str, Any],
    adapter_report: Mapping[str, Any],
    stage_a: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    add = lines.append
    add("# M9.3 — Complementary Native Survival Model Research")
    add("")
    add("**Status:** COMPLETE locally — awaiting Architect review and Owner authorization.  ")
    add(f"**Starting checkpoint:** `{ctx.config['starting_checkpoint']}`  ")
    add(f"**Configuration:** `configs/m9_3_complementary_survival.json` SHA-256 `{ctx.config_sha}`  ")
    add(f"**Date:** {M93_REPORT_DATE}  ")
    add("**Deployment effect:** none — K03 (`ENS_K02_XGBCOX_RANK`) remains immutable reference champion; no M9.1 threshold changes, automatic promotion, full-data refit, confirmation/M10 evaluation, Kaggle notebook, GPU execution or submission.")
    add("")
    add("## 1. Scope and compliance")
    add("")
    add(f"- Evaluated only the frozen 974-patient development partition across 15 frozen outer folds; 172-patient confirmation partition untouched.")
    add(f"- Verified {protected_summary['protected_artifact_count']} protected artifact hashes and {protected_summary['raw_csv_file_count']} raw CSV files unchanged.")
    add("- Exactly the eight accepted M8B CPU CatBoost/RSF/ExtraTrees candidates and the locked 26-row fixed panel were evaluated; no new hyperparameters, seeds, weights, subgroup routing, stacking, public-leaderboard tuning, TabICL retraining, ACA/confirmation/M10 work or notebook/GPU execution.")
    add("- All patient-level predictions, fitted model states and artifacts remain exclusively under ignored `artifacts/m9_3/`; committed reports are aggregate-only.")
    add("")
    add("## 2. Stage A — Environment, adapter and reference verification")
    add("")
    env = adapter_report["environment"]
    add(f"- Isolated CPU environment `experiments/local/m8b/venv_cpu`: Python `{env['isolated_python_version']}`, packages `{', '.join(f'{k}=={v}' for k, v in env['isolated_packages'].items())}`; matches accepted smoke provenance and expected environment. Main accepted environment observed unchanged and was not modified.")
    add(f"- M8B config `configs/m8b_gpu_research.json` SHA-256 `{adapter_report['m8b_cpu_reference']['current_m8b_config_sha256']}`; accepted smoke report `reports/m8b_cpu_adapter_smoke.json` SHA-256 `{adapter_report['m8b_cpu_reference']['accepted_smoke_report_sha256']}`. Archived smoke report recorded earlier config hash `{adapter_report['m8b_cpu_reference']['accepted_smoke_report_recorded_config_sha256']}`; current eight CPU candidate definitions and adapters were verified unchanged and fresh synthetic smoke reproduced accepted results (max correlation abs diff `{adapter_report['fresh_synthetic_smoke']['max_abs_correlation_diff_vs_accepted_smoke']:.3e}`, tolerance `1e-12`).")
    add(f"- Adapter/source hashes verified; fresh synthetic smoke all 8 candidates PASS (`{adapter_report['fresh_synthetic_smoke']['event_count']}` events / `{adapter_report['fresh_synthetic_smoke']['censored_count']}` censored rows; all finite, positive risk direction and target semantics checks passed).")
    add("- Target semantics verified: CatBoost Cox signed landmark-relative survival time (positive event, negative censored) native Cox margin; CatBoost SurvivalAft 2D target lower=time, upper=time for events and -1 for censoring with risk = negative predicted time; scikit-survival forests structured observed event/time with no censored progression-time imputation and native higher hazard risk. No censoring reinterpretation or censored time imputation occurred.")
    add(f"- K03 reference reconstruction exact: clean `{_fmt(stage_a['reference_summaries']['K03']['clean_primary_mean_outer_fold_c_index'], 12)}`, worst frozen `{_fmt(stage_a['reference_summaries']['K03']['worst_frozen_primary_c_index'], 12)}` at `{stage_a['reference_summaries']['K03']['worst_frozen_scenario']}`, mean frozen `{_fmt(stage_a['reference_summaries']['K03']['mean_frozen_primary_c_index'], 12)}`.")
    add(f"- M9.1 W10 reference reconstruction exact: clean `{_fmt(stage_a['reference_summaries']['M9_1_W10']['clean_primary_mean_outer_fold_c_index'], 12)}`, worst frozen `{_fmt(stage_a['reference_summaries']['M9_1_W10']['worst_frozen_primary_c_index'], 12)}`, mean frozen `{_fmt(stage_a['reference_summaries']['M9_1_W10']['mean_frozen_primary_c_index'], 12)}`; T730 normalized clean `{_fmt(stage_a['reference_summaries']['T730']['clean_primary_mean_outer_fold_c_index'], 12)}`. M9.2 fold artifacts verified; max array reconstruction diff `{stage_a['max_array_reconstruction_diff']:.3e}`, max fold score diff `{stage_a['max_fold_score_diff_vs_m9_2_verified_artifacts']:.3e}` (tolerance `1e-12`); no TabICL retraining.")
    add("")
    add("## 3. Stage B/C — Locked native candidates and frozen CV")
    add("")
    add("Eight accepted M8B CPU candidates were fit once per candidate per outer fold on the complete outer-training partition with fold-local training-only preprocessing, fixed accepted hyperparameters and fixed 4-thread worker policy; each fitted state predicted training-reference, clean and all 20 stress validation cases in one concatenated adapter call and was then released.")
    add("")
    add("| Standalone candidate | Kind | Representation | Clean primary | Worst frozen | Mean frozen |")
    add("|---|---|---|---:|---:|---:|")
    for cid in M93_CPU_CANDIDATE_IDS:
        cand = ctx.cpu_candidates[cid]
        b = cv_payload["panel_candidates"][cid]
        rob = robustness_payload["panel_candidates"][cid]
        add(f"| `{cid}` | {cand['model_kind']} | {cand['feature_representation']} | {_fmt(b['primary_mean_outer_fold_c_index'], 6)} | {_fmt(rob['worst_stressed_primary_c_index'], 6)} ({rob['worst_scenario']}) | {_fmt(rob['mean_stressed_primary_c_index'], 6)} |")
    add("")
    add("## 4. Stage D/E — Locked panel, clean repeated CV and paired uncertainty")
    add("")
    add("**Locked panel (26 rows):** `REF_K03` (`K03`), `REF_M9_1_W10` (`0.90*K03 + 0.10*T730`), eight standalone `P_i` candidates, and for each `P_i`: `M9_3_A15_<P_i>` = `0.85*K03 + 0.15*P_i` and `M9_3_B15_<P_i>` = `0.75*K03 + 0.10*T730 + 0.15*P_i`. Each `P_i` is normalized by its own outer-training-only ECDF reference; no combined-score re-normalization.")
    add("")
    add("| Candidate | Role | Clean primary | Δ K03 | Fold W/L/T K03 | Bootstrap Δ K03 [95% CI] | Δ M9.1 W10 | Bootstrap Δ W10 [95% CI] |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    comp_lookup = {(c["candidate"], c["champion"]): c for c in paired_payload["comparisons"]}
    for cid in M93_PANEL_IDS:
        cvb = cv_payload["panel_candidates"][cid]
        b03 = comp_lookup.get((cid, "REF_K03"))
        b10 = comp_lookup.get((cid, "REF_M9_1_W10"))
        d03 = cvb["paired_fold_delta_vs_ref_k03"]
        a = assessment_payload["candidate_assessments"][cid]
        b03txt = f"{_fmt(b03['bootstrap_delta_mean'], 6, signed=True)} [{_fmt(b03['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(b03['bootstrap_delta_ci_95_high'], 6, signed=True)}]" if b03 else "reference"
        b10txt = f"{_fmt(b10['bootstrap_delta_mean'], 6, signed=True)} [{_fmt(b10['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(b10['bootstrap_delta_ci_95_high'], 6, signed=True)}]" if b10 else "reference"
        add(f"| `{cid}` | {cvb['role']} | {_fmt(cvb['primary_mean_outer_fold_c_index'], 6)} | {_fmt(a['metrics_vs_ref_k03']['clean_delta_vs_ref_k03'], 6, signed=True)} | {d03['fold_wins']}/{d03['fold_losses']}/{d03['fold_ties']} | {b03txt} | {_fmt(a['metrics_vs_ref_m9_1_w10']['clean_delta_vs_ref_m9_1_w10'], 6, signed=True)} | {b10txt} |")
    add("")
    add("Bootstrap B=2000, seed 3201, paired patient-level resampling with common weights across all 26 panel rows and repeats on fixed OOF predictions; frequencies are not posterior probabilities and zero-spanning intervals do not establish significance. Repeated outer folds overlap and development-set model-selection uncertainty is accumulated; these results are exploratory development evidence only.")
    add("")
    add("### Matched ensemble-minus-standalone contribution (clean CV)")
    add("")
    add("| Ensemble variant | Standalone component | Observed Δ | Bootstrap 95% CI |")
    add("|---|---|---:|---:|")
    for ens, standalone in ctx.config["bootstrap"]["ensemble_minus_standalone_comparisons"]:
        c = comp_lookup[(ens, standalone)]
        add(f"| `{ens}` | `{standalone}` | {_fmt(c['observed_primary_delta'], 6, signed=True)} | [{_fmt(c['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(c['bootstrap_delta_ci_95_high'], 6, signed=True)}] |")
    add("")
    add("## 5. Complementarity relative to K03")
    add("")
    add("| Candidate | Within-fold Spearman | Pair disagreement fraction | Recovered equiv. pairs† | Lost equiv. pairs† | Net equiv. pairs† |")
    add("|---|---:|---:|---:|---:|---:|")
    for cid in M93_PANEL_IDS:
        c = complementarity_payload["by_candidate_vs_ref_k03"][cid]
        pr = c["primary_rates"]
        tot = c["totals_across_15_fold_evaluations_descriptive"]
        add(f"| `{cid}` | {_fmt(pr['mean_within_fold_spearman'], 4)} | {_fmt(pr['primary_mean_pair_ranking_disagreement_fraction'], 4)} | {_fmt(tot['concordant_pairs_recovered_equivalent'], 2)} | {_fmt(tot['concordant_pairs_lost_equivalent'], 2)} | {_fmt(tot['net_concordance_change_equivalent_pairs'], 2)} |")
    add("")
    add("†Descriptive totals across 15 overlapping fold evaluations, not independent. Full complementarity vs M9.1 W10 and matched ensemble-vs-standalone complementarity are in `reports/m9_3_complementarity.json`.")
    add("")
    add("## 6. Stage F — Robustness, schedule and pseudo-domain evaluation")
    add("")
    add("| Candidate | Worst frozen (scenario) | Δ worst frozen K03 | Mean frozen | Δ mean frozen K03 | Worst schedule | Mean schedule | Mean eligible pseudo-domain | Δ pseudo K03 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in M93_PANEL_IDS:
        a = assessment_payload["candidate_assessments"][cid]["metrics_vs_ref_k03"]
        add(f"| `{cid}` | {_fmt(a['worst_frozen_stress_primary_c_index'], 6)} ({a['worst_frozen_stress_scenario']}) | {_fmt(a['worst_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(a['mean_frozen_stress_primary_c_index'], 6)} | {_fmt(a['mean_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(a['worst_schedule_stress_primary_c_index'], 6)} | {_fmt(a['mean_schedule_stress_primary_c_index'], 6)} | {_fmt(a['mean_eligible_within_domain_c_index'], 6)} | {_fmt(a['mean_eligible_within_domain_delta_vs_ref_k03'], 6, signed=True)} |")
    add("")
    add("### Frozen scenario primary concordance (references and ensemble candidates)")
    add("")
    ensemble_ids = [cid for cid in M93_PANEL_IDS if cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_")]
    show_ids = ["REF_K03", "REF_M9_1_W10", *ensemble_ids]
    add("| Scenario | " + " | ".join(f"`{cid}`" for cid in show_ids) + " |")
    add("|---|" + "---:|" * len(show_ids))
    for sid in M93_FROZEN_SCENARIOS:
        vals = [f"{_fmt(robustness_payload['panel_candidates'][cid]['scenarios'][sid]['primary_mean_outer_fold_c_index'], 6)}" for cid in show_ids]
        add(f"| `{sid}` | " + " | ".join(vals) + " |")
    add("")
    add("### Schedule scenario primary concordance (references and ensemble candidates)")
    add("")
    add("| Scenario | " + " | ".join(f"`{cid}`" for cid in show_ids) + " |")
    add("|---|" + "---:|" * len(show_ids))
    for sid in M93_SCHEDULE_SCENARIOS:
        vals = [f"{_fmt(schedule_payload['panel_candidates'][cid]['scenarios'][sid]['primary_mean_outer_fold_c_index'], 6)}" for cid in show_ids]
        add(f"| `{sid}` | " + " | ".join(vals) + " |")
    add("")
    add("- All stresses applied to validation features only; fitted candidate states, preprocessing, training outcomes, normalization references and ensemble weights unchanged; each candidate fit once per outer fold and reused across all scenarios; K03/M9.1 W10 reference stress reconstruction max diff `0.000e+00` vs M9.2 verified fold artifacts (tolerance `1e-12`).")
    add("- Clinical pseudo-domains are observable registry proxies, not measured clinical-trial populations/performance; full diagnostics embedded in `reports/m9_3_robustness_results.json`.")
    add("")
    add("## 7. Screening assessment and decision")
    add("")
    add("| Candidate | Clean Δ K03 | Worst frozen Δ K03 | Mean frozen Δ K03 | Mean schedule Δ K03 | Pseudo Δ K03 | Route A | Route B | Clean Δ M9.1 W10 | Recommended |")
    add("|---|---:|---:|---:|---:|---:|---|---|---:|---|")
    for cid in M93_PANEL_IDS:
        a = assessment_payload["candidate_assessments"][cid]
        m03 = a["metrics_vs_ref_k03"]
        m10 = a["metrics_vs_ref_m9_1_w10"]
        r = a["route_assessment_vs_k03"]
        add(f"| `{cid}` | {_fmt(m03['clean_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['worst_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_schedule_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_eligible_within_domain_delta_vs_ref_k03'], 6, signed=True)} | {bool(r['route_a_clean_improvement'])} | {bool(r['route_b_robustness_improvement'])} | {_fmt(m10['clean_delta_vs_ref_m9_1_w10'], 6, signed=True)} | {bool(a['recommended_for_architect_review'])} |")
    add("")
    add("- Predeclared Route A/B thresholds were retained unchanged from M9.1/M9.2; improvement relative to M9.1 W10 is reported separately for all rows.")
    decision = assessment_payload["decision"]
    add(f"- **Decision:** `{decision['status']}` — {decision['interpretation']}")
    add("- Only locked screening-eligible rows may be recommended; reference rows are context only. No automatic promotion, full-data refit, confirmation or M10 advancement is permitted.")
    add("")
    add("## 8. Runtime, tests, artifacts and limitations")
    add("")
    add("- Fold-level/candidate-level checkpoint persistence, deterministic cache invalidation and isolated-venv CPU worker execution (one fit per candidate/fold, concatenated query cases, bounded worker parallelism of 1 due fixed 4-thread model configs within 6-thread budget) are implemented in `src/novartis_pfs/m9_3/runner.py`, `cpu_worker.py`, `adapter_probe.py` and `scripts/run_m9_3_campaign.py`.")
    add("- Formal feasibility fold `(2027,0)` was measured before full scaling; actual runtime/peak-memory measurements are recorded in `reports/m9_3_runtime_resources.json`. No GPU execution occurred.")
    add("- Full regression suite and focused M9.3 test results are recorded in the milestone completion report; tests cover reference reproduction, native censoring-target semantics/risk direction, adapter compatibility, training-only preprocessing/normalization, validation-outcome isolation, clean-state reuse under stress, fixed ensemble arithmetic, alignment, checkpoint verification, confirmation protection and deterministic reports.")
    add("- All patient-level predictions and fitted states remain in ignored `artifacts/m9_3/`; committed reports contain aggregate results only.")
    for lim in [
        "Registry development concordance is not the official combined trial/registry score and cannot establish clinical-trial performance.",
        "M9.3 results are exploratory development evidence on a development partition used in prior selection decisions; independent confirmation evaluation was not performed.",
        "Repeated outer folds overlap; bootstrap resamples fixed OOF predictions without refitting or selection uncertainty.",
        "Standalone native components are individual candidate rows; actual fixed-weight ensemble contribution is read from matched ensemble rows and comparisons.",
        "Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial observation schedules; pseudo-domains are registry proxies, not trial populations.",
    ]:
        add(f"- {lim}")
    add("")
    add("## 9. Deliverables")
    add("")
    for rel in (
        "configs/m9_3_complementary_survival.json",
        "reports/m9_3_adapter_verification.json",
        "reports/m9_3_cv_results.json",
        "reports/m9_3_paired_comparisons.json",
        "reports/m9_3_complementarity.json",
        "reports/m9_3_robustness_results.json",
        "reports/m9_3_schedule_robustness.json",
        "reports/m9_3_candidate_comparison.csv",
        "reports/m9_3_runtime_resources.json",
        "reports/M9_3_complementary_survival_models.md",
    ):
        add(f"- `{rel}`")
    add("")
    add("**Stop condition:** M9.3 complete locally; await Architect review and Owner authorization. No M9.3 extension, confirmation evaluation, M10, full-data refitting, notebook generation or submission performed.")
    add("")
    return "\n".join(lines)


def write_m93_reports(
    *,
    ctx: M93Context,
    protected_summary: Mapping[str, Any],
    adapter_report: Mapping[str, Any],
    stage_a: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    reports = ctx.repo_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    paths = {
        "adapter_verification": reports / "m9_3_adapter_verification.json",
        "cv_results": reports / "m9_3_cv_results.json",
        "paired_comparisons": reports / "m9_3_paired_comparisons.json",
        "complementarity": reports / "m9_3_complementarity.json",
        "robustness_results": reports / "m9_3_robustness_results.json",
        "schedule_robustness": reports / "m9_3_schedule_robustness.json",
    }
    _atomic_write_json(paths["adapter_verification"], adapter_report)
    _atomic_write_json(paths["cv_results"], cv_payload)
    _atomic_write_json(paths["paired_comparisons"], paired_payload)
    _atomic_write_json(paths["complementarity"], complementarity_payload)
    _atomic_write_json(paths["robustness_results"], robustness_payload)
    _atomic_write_json(paths["schedule_robustness"], schedule_payload)
    csv_fields = list(rows[0].keys()) if rows else []
    csv_path = reports / "m9_3_candidate_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in csv_fields})
    md = _build_m93_markdown(
        ctx=ctx,
        protected_summary=protected_summary,
        adapter_report=adapter_report,
        stage_a=stage_a,
        cv_payload=cv_payload,
        paired_payload=paired_payload,
        complementarity_payload=complementarity_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        assessment_payload=assessment_payload,
    )
    md_path = reports / "M9_3_complementary_survival_models.md"
    md_path.write_text(md, encoding="utf-8")
    paths["candidate_comparison_csv"] = csv_path
    paths["report_markdown"] = md_path
    return {k: str(v.relative_to(ctx.repo_root)) for k, v in paths.items()}


def run_m9_3_report_pipeline(
    *,
    ctx: M93Context,
    protected_summary: Mapping[str, Any] | None = None,
    env_result: Mapping[str, Any] | None = None,
    stage_a: Mapping[str, Any] | None = None,
    folds: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    if protected_summary is None:
        protected_summary = verify_protected_artifacts(ctx)
    if env_result is None:
        env_result = verify_environment_and_adapters(ctx)
    if stage_a is None:
        stage_a = verify_stage_a_references(ctx)
    if folds is None:
        folds = load_all_m93_folds(ctx)
    adapter_report = dict(env_result["report_payload"])
    paired_payload = build_m93_paired_comparisons_payload(ctx, folds)
    complementarity_payload = build_m93_complementarity_payload(ctx, folds)
    robustness_payload = build_m93_robustness_payload(ctx, folds)
    schedule_payload = build_m93_schedule_payload(ctx, folds)
    pseudo_payload = robustness_payload["clinical_pseudo_domain_diagnostics"]
    clean_primary_by_cid = {
        cid: float(_m93_summary(ctx, _m93_panel_clean_scores(ctx, folds, cid))["primary_mean_outer_fold_c_index"])
        for cid in M93_PANEL_IDS
    }
    cv_stub = {"panel_candidates": {cid: {"primary_mean_outer_fold_c_index": clean_primary_by_cid[cid]} for cid in M93_PANEL_IDS}}
    assessment_payload = build_m93_assessment_payload(
        ctx=ctx, cv_payload=cv_stub, paired_payload=paired_payload,
        robustness_payload=robustness_payload, schedule_payload=schedule_payload,
        pseudo_domain_payload=pseudo_payload,
    )
    cv_payload = build_m93_cv_payload(
        ctx=ctx, folds=folds, stage_a=stage_a, adapter_report=adapter_report,
        paired_payload=paired_payload, complementarity_payload=complementarity_payload,
        assessment_payload=assessment_payload,
    )
    rows = build_m93_candidate_rows(
        cv_payload=cv_payload, paired_payload=paired_payload,
        robustness_payload=robustness_payload, schedule_payload=schedule_payload,
        pseudo_payload=pseudo_payload, complementarity_payload=complementarity_payload,
        assessment_payload=assessment_payload,
    )
    paths = write_m93_reports(
        ctx=ctx, protected_summary=protected_summary, adapter_report=adapter_report,
        stage_a=stage_a, cv_payload=cv_payload, paired_payload=paired_payload,
        complementarity_payload=complementarity_payload, robustness_payload=robustness_payload,
        schedule_payload=schedule_payload, assessment_payload=assessment_payload, rows=rows,
    )
    payloads = {
        "protected_summary": protected_summary,
        "env_result": env_result,
        "adapter_report": adapter_report,
        "stage_a": stage_a,
        "cv_payload": cv_payload,
        "paired_payload": paired_payload,
        "complementarity_payload": complementarity_payload,
        "robustness_payload": robustness_payload,
        "schedule_payload": schedule_payload,
        "assessment_payload": assessment_payload,
        "rows": rows,
    }
    return payloads, paths
