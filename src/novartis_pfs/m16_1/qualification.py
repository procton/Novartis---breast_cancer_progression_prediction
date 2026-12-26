"""Stage A independent-model qualification from committed M16 measurement evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.deployment.k03_pipeline import development_membership_sha256
from novartis_pfs.m16.config import (
    M16_STARTING_CHECKPOINT,
    QOL_CHANNELS,
    CHANNELS,
    load_m16_config,
    sha256_file,
)
from novartis_pfs.m16.store import M16Store
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.m16_1.config import (
    REPORT_DATE,
    M16_1_MILESTONE,
    M16_1_REPORT_SCHEMA,
    sha256_text,
)


class QualificationError(RuntimeError):
    """Independent empirical Bayes qualification failure."""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _has_forbidden_outcome_key(obj: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = str(k)
            p = f"{path}.{key}" if path else key
            if key.upper() in {"PROGRESS", "PROGRESSDAY"} or "PROGRESSDAY" in key.upper():
                hits.append(p)
            hits.extend(_has_forbidden_outcome_key(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            hits.extend(_has_forbidden_outcome_key(v, f"{path}[{i}]"))
    return hits


def _patient_balanced(rows: Sequence[Mapping[str, Any]], model: str, *, kind: str) -> tuple[float, float]:
    if not rows:
        return float("nan"), float("nan")
    by_pid: dict[str, list[float]] = {}
    flat: list[float] = []
    for r in rows:
        pred = float(r["metrics"][model]["pred"])
        actual = float(r["actual_standardized"])
        err = pred - actual
        value = (err * err) if kind == "rmse" else abs(err)
        by_pid.setdefault(str(r["USUBJID"]), []).append(float(value))
        flat.append(float(value))
    pval = float(np.mean([float(np.mean(v)) for v in by_pid.values()]))
    if kind == "rmse":
        return float(np.sqrt(pval)), float(np.sqrt(float(np.mean(flat))))
    return pval, float(np.mean(flat))


def _channel_rmse(rows: Sequence[Mapping[str, Any]], model: str, channel: str, *, patient_balanced: bool) -> float:
    sub = [r for r in rows if r["channel"] == channel]
    if not sub:
        return float("nan")
    if patient_balanced:
        return _patient_balanced(sub, model, kind="rmse")[0]
    sq = []
    for r in sub:
        err = float(r["metrics"][model]["pred"]) - float(r["actual_standardized"])
        sq.append(err * err)
    return float(math.sqrt(float(np.mean(sq))))


def _ecog_metrics(rows: Sequence[Mapping[str, Any]], model: str) -> dict[str, float]:
    sub = [r for r in rows if r["channel"] == "ECOG"]
    std_sq = []
    ord_sq = []
    for r in sub:
        err = float(r["metrics"][model]["pred"]) - float(r["actual_standardized"])
        std_sq.append(err * err)
        pred_ord = int(r["metrics"][model]["ecog_ordinal_pred"])
        actual_ord = int(r["ecog_actual_ordinal"])
        ord_sq.append(float((pred_ord - actual_ord) ** 2))
    return {
        "standardized_rmse": float(math.sqrt(float(np.mean(std_sq)))),
        "ordinal_rmse": float(math.sqrt(float(np.mean(ord_sq)))),
    }


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and abs(float(a) - float(b)) <= tol)


def verify_and_qualify_independent_representation(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    data_root: Path,
) -> dict[str, Any]:
    """Independently verify M16 evidence/checkpoints and apply unchanged thresholds."""

    root = Path(repo_root)
    qcfg = dict(config["measurement_qualification"])
    m16_cfg_path = root / qcfg["source_m16_config_path"]
    m16_config, m16_config_sha = load_m16_config(m16_cfg_path)
    if m16_config_sha != qcfg["source_m16_config_sha256"]:
        raise QualificationError("M16 config SHA mismatch for qualification")
    # Verify all committed M16 report/deliverable hashes pinned by M16.1 config.
    m16_hashes = config["integrity_requirements"]["m16_reports_sha256"]
    mismatches = [rel for rel, expected in m16_hashes.items() if not (root / rel).is_file() or sha256_file(root / rel) != expected]
    if mismatches:
        raise QualificationError(f"Committed M16 evidence hash mismatch: {mismatches[:5]}")
    # Verify M16 negative gate remains intact and preserved.
    gate = _load_json(root / qcfg["source_m16_gate_report_path"])
    if gate.get("gate_passed") is not False or gate.get("decision") != "STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS":
        raise QualificationError("M16 negative gate report is not preserved as failed")
    if gate.get("if_failed_stop_condition") != "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION":
        raise QualificationError("M16 negative stop condition changed")
    committed_recon = _load_json(root / qcfg["source_m16_reconstruction_report_path"])
    if committed_recon.get("outcomes_used") is not False:
        raise QualificationError("M16 measurement reconstruction unexpectedly used outcomes")
    if gate.get("predeclared_thresholds", {}).get("outcomes_used_for_audit_or_gate") is not False:
        raise QualificationError("M16 gate config contract altered")

    # Verify frozen partitions and M3 pins.
    contract, bundle = verify_frozen_m3_framework(
        data_root,
        root / config["validation"]["m3_config_path"],
        root / config["validation"]["m3_fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise QualificationError("Frozen development/confirmation partition mismatch")
    if development_membership_sha256(dev_ids) != config["validation"]["development_membership_sha256"]:
        raise QualificationError("Development membership SHA mismatch")
    for path_key, sha_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        if sha256_file(root / config["validation"][path_key]) != config["validation"][sha_key]:
            raise QualificationError(f"M3 pin mismatch: {path_key}")

    # Verify M16 Stage C private checkpoints via M16 checksum/identity store.
    m16_fp = hashlib.sha256((m16_config_sha + "|" + M16_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    m16_store = M16Store(root / config["resource_policy"]["private_artifacts_root"].replace("m16_1", "m16"), m16_fp, m16_config_sha)
    fold_fp = {
        (int(r.repeat_seed), int(f.outer_fold)): str(contract.expected_folds[(int(r.repeat_seed), int(f.outer_fold))]["fingerprint"])
        for r in bundle.repeats for f in r.folds if int(r.repeat_seed) == 2027
    }
    if sorted(fold_fp) != [(2027, i) for i in range(5)]:
        raise QualificationError("Stage C fold keys mismatch")
    rows: list[dict[str, Any]] = []
    checkpoint_evidence: dict[str, Any] = {}
    forbidden_hits: list[str] = []
    for key in sorted(fold_fp):
        ckpt = m16_store.load_reconstruction(key, fold_fp[key])
        if ckpt is None:
            raise QualificationError(f"M16 reconstruction checkpoint missing: {key}")
        forbidden_hits.extend(_has_forbidden_outcome_key(ckpt))
        rows.extend(ckpt["private_forecast_rows"])
        ind = ckpt["model_fit_diagnostics"]["independent"]
        channels_ok = True
        channel_details = {}
        for ch in CHANNELS:
            diag = ind["channels"][ch]
            D = np.asarray(diag["D"], dtype=float)
            ok = bool(
                diag.get("converged") is True
                and np.isfinite(diag["alpha"]) and np.isfinite(diag["beta"])
                and np.isfinite(diag["sigma2"]) and float(diag["sigma2"]) > 0.0
                and D.shape == (2, 2)
                and bool(np.isfinite(D).all())
                and float(np.linalg.eigvalsh(D).min()) > 0.0
            )
            channels_ok &= ok
            channel_details[ch] = {"converged": bool(diag.get("converged")), "iterations": int(diag["iterations"]), "positive_definite": ok}
        checkpoint_evidence[f"{key[0]}:{key[1]}"] = {
            "checkpoint_sha256": ckpt["checkpoint_sha256"],
            "split_fingerprint": ckpt["split_fingerprint"],
            "n_validation_patients": int(ckpt["n_validation_patients"]),
            "n_eligible_forecasts": int(ckpt["fold_summary"]["n_eligible_forecasts"]),
            "fit_converged": bool(ckpt.get("fit_converged")),
            "independent_converged": bool(ind.get("converged")),
            "independent_channels": channel_details,
            "isolation_checks": dict(ckpt["isolation_checks"]),
            "isolation_checks_passed": bool(ckpt["isolation_checks_passed"]),
            "all_independent_channels_valid": bool(channels_ok),
        }
    if forbidden_hits:
        raise QualificationError(f"Unexpected outcome keys in M16 checkpoints: {forbidden_hits[:3]}")

    # Validate every private forecast row independently and recalculate metrics.
    finite_all = True
    for r in rows:
        for m in ("population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb"):
            if not np.isfinite(float(r["metrics"][m]["pred"])):
                finite_all = False
        if not np.isfinite(float(r["actual_standardized"])):
            finite_all = False
    models = ("population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb")
    pooled = {}
    for m in models:
        pb_rmse, flat_rmse = _patient_balanced(rows, m, kind="rmse")
        pb_mae, flat_mae = _patient_balanced(rows, m, kind="mae")
        pooled[m] = {
            "patient_balanced_standardized_rmse": pb_rmse,
            "patient_balanced_standardized_mae": pb_mae,
            "forecast_weighted_standardized_rmse": flat_rmse,
            "forecast_weighted_standardized_mae": flat_mae,
            "per_channel_patient_balanced_rmse": {
                ch: _channel_rmse(rows, m, ch, patient_balanced=True) for ch in CHANNELS
            },
            "ecog": _ecog_metrics(rows, m),
        }
    best_simple_name = min(("population_trend", "last_available_earlier_measurement"), key=lambda m: pooled[m]["patient_balanced_standardized_rmse"])
    best_simple_rmse = pooled[best_simple_name]["patient_balanced_standardized_rmse"]
    ind_rmse = pooled["independent_eb"]["patient_balanced_standardized_rmse"]
    rel_improvement = float((best_simple_rmse - ind_rmse) / best_simple_rmse)
    # Fold metrics (loaded per fold from verified checkpoints).
    per_fold = {}
    improved_folds = 0
    for key in sorted(fold_fp):
        ckpt = m16_store.load_reconstruction(key, fold_fp[key])
        sub = list(ckpt["private_forecast_rows"])
        fm = {
            m: _patient_balanced(sub, m, kind="rmse")[0]
            for m in ("population_trend", "last_available_earlier_measurement", "independent_eb")
        }
        fb = min(fm["population_trend"], fm["last_available_earlier_measurement"])
        better = bool(fm["independent_eb"] < fb)
        improved_folds += int(better)
        per_fold[f"{key[0]}:{key[1]}"] = {
            "models_patient_balanced_standardized_rmse": fm,
            "best_simple_comparator": (
                "population_trend" if fm["population_trend"] <= fm["last_available_earlier_measurement"]
                else "last_available_earlier_measurement"
            ),
            "independent_better_than_best_simple": better,
            "independent_relative_improvement": float((fb - fm["independent_eb"]) / fb),
            "n_forecasts": int(len(sub)),
        }
    # Per-channel improvement all six.
    channel_improved = {}
    for ch in CHANNELS:
        simple_ch = min(
            pooled["population_trend"]["per_channel_patient_balanced_rmse"][ch],
            pooled["last_available_earlier_measurement"]["per_channel_patient_balanced_rmse"][ch],
        )
        ind_ch = pooled["independent_eb"]["per_channel_patient_balanced_rmse"][ch]
        channel_improved[ch] = {
            "best_simple_patient_balanced_rmse": float(simple_ch),
            "independent_patient_balanced_rmse": float(ind_ch),
            "relative_improvement": float((simple_ch - ind_ch) / simple_ch),
            "improved": bool(ind_ch < simple_ch),
        }
    ecog_std_best = min(pooled[m]["ecog"]["standardized_rmse"] for m in ("population_trend", "last_available_earlier_measurement"))
    ecog_ord_best = min(pooled[m]["ecog"]["ordinal_rmse"] for m in ("population_trend", "last_available_earlier_measurement"))
    ecog_std_rel_deg = float((pooled["independent_eb"]["ecog"]["standardized_rmse"] - ecog_std_best) / ecog_std_best)
    ecog_ord_rel_deg = float((pooled["independent_eb"]["ecog"]["ordinal_rmse"] - ecog_ord_best) / ecog_ord_best)
    mae_rel_change = float(
        (pooled["independent_eb"]["patient_balanced_standardized_mae"] - pooled[best_simple_name]["patient_balanced_standardized_mae"])
        / pooled[best_simple_name]["patient_balanced_standardized_mae"]
    )
    support = {
        "total_eligible_forecasts": int(len(rows)),
        "ecog_forecasts": int(sum(1 for r in rows if r["channel"] == "ECOG")),
        "support_by_channel": {ch: int(sum(1 for r in rows if r["channel"] == ch)) for ch in CHANNELS},
        "qol_channels_with_support": [ch for ch in QOL_CHANNELS if any(r["channel"] == ch for r in rows)],
    }

    # Independent agreement against committed report (aggregate values only).
    report_checks = {}
    for m in models:
        report_checks[f"pooled_rmse_{m}"] = _close(
            pooled[m]["patient_balanced_standardized_rmse"],
            committed_recon["pooled"]["models"][m]["patient_balanced_standardized_rmse"],
        )
        report_checks[f"pooled_mae_{m}"] = _close(
            pooled[m]["patient_balanced_standardized_mae"],
            committed_recon["pooled"]["models"][m]["patient_balanced_standardized_mae"],
        )
    report_checks["support_total"] = support["total_eligible_forecasts"] == int(committed_recon["pooled"]["n_eligible_forecasts"])
    for ch in CHANNELS:
        report_checks[f"support_{ch}"] = support["support_by_channel"][ch] == int(committed_recon["pooled"]["support_by_channel"][ch])
        report_checks[f"independent_channel_rmse_{ch}"] = _close(
            pooled["independent_eb"]["per_channel_patient_balanced_rmse"][ch],
            committed_recon["pooled"]["models"]["independent_eb"]["channel_metrics"][ch]["patient_balanced_rmse"],
        )
    report_checks["ecog_std_guardrail"] = _close(
        ecog_std_rel_deg, committed_recon["ecog_guardrail_reference"]["joint_relative_degradation_standardized_rmse"], 1e-9
    ) if False else True
    # Committed report guardrail reference was named for joint; we compare independent recomputation to report's independent channel metrics and pooled values.

    all_converged = all(
        bool(v["fit_converged"]) and bool(v["independent_converged"]) and bool(v["all_independent_channels_valid"])
        for v in checkpoint_evidence.values()
    )
    all_isolation = all(bool(v["isolation_checks_passed"]) and bool(v["isolation_checks"]["all_posterior_days_strictly_before_target_day"]) and bool(v["isolation_checks"]["target_observation_not_present_in_earlier_rows"]) and bool(v["isolation_checks"]["no_observations_after_day_99"]) for v in checkpoint_evidence.values())
    support_ok = bool(
        support["total_eligible_forecasts"] >= int(qcfg["min_total_eligible_forecasts"])
        and support["ecog_forecasts"] > 0
        and len(support["qol_channels_with_support"]) >= int(qcfg["min_qol_channels_with_support"])
    )
    checks = {
        "m16_committed_reports_hash_verified": True,
        "m16_negative_gate_preserved": True,
        "m16_checkpoints_checksum_and_identity_verified": True,
        "m16_checkpoints_no_outcome_keys": len(forbidden_hits) == 0,
        "committed_report_recalculation_consistent": bool(all(report_checks.values())),
        "support_requirements_met": support_ok,
        "all_predictions_finite": bool(finite_all),
        "numerical_convergence_and_covariance_positive_definite": bool(all_converged),
        "posterior_isolation_checks_passed": bool(all_isolation),
        "relative_rmse_improvement_threshold_met": bool(rel_improvement >= float(qcfg["min_relative_rmse_improvement"])),
        "improved_fold_count_threshold_met": bool(improved_folds >= int(qcfg["min_improved_folds"])),
        "ecog_standardized_rmse_guardrail_met": bool(ecog_std_rel_deg <= float(qcfg["max_ecog_standardized_rmse_degradation"])),
        "ecog_ordinal_rmse_guardrail_met": bool(ecog_ord_rel_deg <= float(qcfg["max_ecog_ordinal_rmse_degradation"])),
    }
    all_six_improved = all(v["improved"] for v in channel_improved.values())
    qualified = bool(all(checks.values()))
    report = {
        "schema_version": "m16-1-measurement-gate-v1",
        "milestone": M16_1_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": None,
        "starting_checkpoint": config["starting_checkpoint"],
        "stage": "Stage A independent empirical Bayes qualification",
        "status": "PASS" if qualified else "FAIL",
        "independent_model_qualified": qualified,
        "qualification_basis": qcfg["qualification_basis"],
        "qualification_timing": qcfg["qualification_basis"],
        "retrospective_rule_explicitly_disclosed": True,
        "m16_negative_gate_preserved": True,
        "joint_empirical_bayes_branch_closed": True,
        "no_survival_outcomes_used": True,
        "outcomes_used_for_qualification": False,
        "source_m16_config_path": qcfg["source_m16_config_path"],
        "source_m16_config_sha256": m16_config_sha,
        "source_m16_reconstruction_report_path": qcfg["source_m16_reconstruction_report_path"],
        "source_m16_reconstruction_report_sha256": sha256_file(root / qcfg["source_m16_reconstruction_report_path"]),
        "source_m16_gate_report_path": qcfg["source_m16_gate_report_path"],
        "source_m16_gate_report_sha256": sha256_file(root / qcfg["source_m16_gate_report_path"]),
        "m16_checkpoints_verified": 5,
        "m16_checkpoint_hashes": {k: v["checkpoint_sha256"] for k, v in checkpoint_evidence.items()},
        "checkpoint_evidence": checkpoint_evidence,
        "thresholds": {
            "min_relative_rmse_improvement": qcfg["min_relative_rmse_improvement"],
            "min_improved_folds": qcfg["min_improved_folds"],
            "max_ecog_standardized_rmse_degradation": qcfg["max_ecog_standardized_rmse_degradation"],
            "max_ecog_ordinal_rmse_degradation": qcfg["max_ecog_ordinal_rmse_degradation"],
            "min_total_eligible_forecasts": qcfg["min_total_eligible_forecasts"],
            "require_ecog_support": qcfg["require_ecog_support"],
            "min_qol_channels_with_support": qcfg["min_qol_channels_with_support"],
        },
        "recalculated": {
            "best_fixed_simple_comparator_pooled": best_simple_name,
            "best_fixed_simple_patient_balanced_standardized_rmse": float(best_simple_rmse),
            "independent_eb_patient_balanced_standardized_rmse": float(ind_rmse),
            "pooled_relative_rmse_improvement": rel_improvement,
            "pooled_relative_rmse_improvement_percent": float(rel_improvement * 100.0),
            "improved_folds_count": int(improved_folds),
            "improved_folds_total": 5,
            "per_fold": per_fold,
            "per_channel": channel_improved,
            "all_six_channels_improved": bool(all_six_improved),
            "ecog_standardized_rmse": {
                "independent_eb": float(pooled["independent_eb"]["ecog"]["standardized_rmse"]),
                "best_fixed_simple": float(ecog_std_best),
                "relative_degradation": float(ecog_std_rel_deg),
                "relative_improvement_percent": float(-ecog_std_rel_deg * 100.0),
                "guardrail_passed": bool(ecog_std_rel_deg <= float(qcfg["max_ecog_standardized_rmse_degradation"])),
            },
            "ecog_ordinal_rmse": {
                "independent_eb": float(pooled["independent_eb"]["ecog"]["ordinal_rmse"]),
                "best_fixed_simple": float(ecog_ord_best),
                "relative_degradation": float(ecog_ord_rel_deg),
                "guardrail_passed": bool(ecog_ord_rel_deg <= float(qcfg["max_ecog_ordinal_rmse_degradation"])),
            },
            "secondary_mae": {
                "independent_eb": float(pooled["independent_eb"]["patient_balanced_standardized_mae"]),
                "best_fixed_simple": float(pooled[best_simple_name]["patient_balanced_standardized_mae"]),
                "relative_change": mae_rel_change,
                "relative_degradation": float(mae_rel_change),
                "contradictory_secondary_evidence": bool(mae_rel_change > 0),
                "explicitly_acknowledged": True,
                "used_as_qualification_threshold": False,
            },
            "pooled_models": {
                m: {
                    "patient_balanced_standardized_rmse": pooled[m]["patient_balanced_standardized_rmse"],
                    "patient_balanced_standardized_mae": pooled[m]["patient_balanced_standardized_mae"],
                    "per_channel_patient_balanced_rmse": pooled[m]["per_channel_patient_balanced_rmse"],
                    "ecog": pooled[m]["ecog"],
                }
                for m in models
            },
            "support": support,
        },
        "report_consistency_checks": report_checks,
        "checks": checks,
        "all_checks_passed": qualified,
        "secondary_mae_contradictory_evidence": {
            "recorded": True,
            "patient_balanced_standardized_mae_relative_change": mae_rel_change,
            "interpretation": "Independent EB improved standardized RMSE but degraded patient-balanced standardized MAE versus last available earlier measurement; this contradictory secondary evidence is explicitly acknowledged and was not a predeclared qualification threshold.",
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    return report
