"""M31B verification of accepted M30 reference checkpoints (no reference refit)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from novartis_pfs.m30.config import compact_canonical_json
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.m23.metrics import aggregate_scores

from .config import (
    EXPECTED_REF_K05_P3,
    EXPECTED_REF_K06,
    M30_CONFIG_FILE_SHA256,
    M30_EXPERIMENT_FINGERPRINT,
    M30_IMPLEMENTATION_COMBINED_SHA256,
    M30_REFERENCE_ROOT,
    M30_REFERENCE_SCHEMA,
    M30_REFERENCE_TOL,
    M31B_DATE,
    M31B_MILESTONE,
    REFERENCE_IDS,
    STRESS_STATES,
    sha256_file,
    sha256_text,
)


class M31BReferenceError(RuntimeError):
    """Missing, tampered or inconsistent M30 reference checkpoint."""


def load_verified_reference_panel(repo_root: str | Path, context: Any) -> tuple[dict[Any, dict[str, Any]], dict[str, Any]]:
    root = Path(repo_root).resolve()
    ref_root = root / M30_REFERENCE_ROOT
    keys = sorted(context.fold_index)
    if len(keys) != 15:
        raise M31BReferenceError("Expected 15 frozen outer folds")
    # Accepted M30 reports used for cross-check.
    ref_report_path = root / "reports/m30_reference_verification.json"
    rob_report_path = root / "reports/m30_robustness_results.json"
    m30_ref_report = json.loads(ref_report_path.read_text(encoding="utf-8"))
    m30_rob_report = json.loads(rob_report_path.read_text(encoding="utf-8"))
    fold_payloads: dict[Any, dict[str, Any]] = {}
    fold_scores = {ref: {} for ref in REFERENCE_IDS}
    scenario_preds = {ref: {sid: {} for sid in STRESS_STATES} for ref in REFERENCE_IDS}
    per_fold_records = []
    max_fold_diff = {ref: 0.0 for ref in REFERENCE_IDS}
    max_scenario_diff = {ref: 0.0 for ref in REFERENCE_IDS}
    max_m30_oracle_diff = 0.0
    for key in keys:
        p = ref_root / f"fold_{int(key[0])}_{int(key[1])}.json"
        if not p.is_file():
            raise M31BReferenceError(f"Missing accepted M30 reference checkpoint: {p.relative_to(root)}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M31BReferenceError(f"Reference checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != payload["checkpoint_sha256"]:
            raise M31BReferenceError(f"Reference checkpoint checksum mismatch: {p.name}")
        expected_identity = {
            "schema_version": M30_REFERENCE_SCHEMA,
            "config_sha256": M30_CONFIG_FILE_SHA256,
            "experiment_fingerprint": M30_EXPERIMENT_FINGERPRINT,
            "implementation_combined_sha256": M30_IMPLEMENTATION_COMBINED_SHA256,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "status": "COMPLETE",
            "aggregate_only_no_patient_identifiers": False,
        }
        for f, v in expected_identity.items():
            if payload.get(f) != v:
                raise M31BReferenceError(f"Reference checkpoint identity mismatch {f}: {p.name}")
        meta = context.fold_index[key]
        train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
        val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
        expected_fold = {
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "train_membership_sha256": train_sha,
            "val_membership_sha256": val_sha,
        }
        for f, v in expected_fold.items():
            if payload.get(f) != v:
                raise M31BReferenceError(f"Reference checkpoint split mismatch {f}: {p.name}")
        val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[q][0] for q in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[q][1] for q in val_ids], dtype=float)
        ref_clean_scores = {}
        for ref, block_key in (("REF_K05_P3", "k05_p3"), ("REF_K06", "k06")):
            block = payload.get(block_key)
            if not isinstance(block, dict) or not isinstance(block.get("scenario_pred"), dict):
                raise M31BReferenceError(f"Reference block missing {ref}: {p.name}")
            if set(block["scenario_pred"]) != set(STRESS_STATES):
                raise M31BReferenceError(f"Reference scenario set mismatch {ref}: {p.name}")
            for sid in STRESS_STATES:
                arr = np.asarray(block["scenario_pred"][sid], dtype=float).reshape(-1)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M31BReferenceError(f"Invalid reference prediction {ref}:{sid}:{key}")
                scenario_preds[ref][sid][key] = arr
            sc = fold_registry_concordance(times, scenario_preds[ref]["clean"][key], events)
            fold_scores[ref][key] = float(sc.c_index)
            ref_clean_scores[ref] = float(sc.c_index)
            expected_fold_score = float(m30_ref_report["fold_scores"][ref][f"{key[0]}:{key[1]}"])
            diff = abs(fold_scores[ref][key] - expected_fold_score)
            max_fold_diff[ref] = max(max_fold_diff[ref], diff)
            if diff > 1e-9:
                raise M31BReferenceError(f"Reference fold score mismatch {ref}:{key}: {diff}")
        # Cross-check M30 oracle diff fields if available.
        oracle_checks = payload.get("m29_1_oracle_checks", {})
        for field in ("k05_max_abs_prediction_diff_all_45_states", "k06_max_abs_prediction_diff_all_45_states"):
            if field in oracle_checks and oracle_checks[field] is not None:
                max_m30_oracle_diff = max(max_m30_oracle_diff, float(oracle_checks[field]))
        fold_payloads[key] = {
            "reference_predictions": {ref: {sid: scenario_preds[ref][sid][key] for sid in STRESS_STATES} for ref in REFERENCE_IDS},
            "ref_clean_scores": ref_clean_scores,
        }
        per_fold_records.append({
            "fold_key": f"{key[0]}:{key[1]}",
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "reference_clean_scores": ref_clean_scores,
            "checkpoint_relative_path": p.relative_to(root).as_posix(),
            "checkpoint_sha256": payload["checkpoint_sha256"],
        })
    # Primary scores and per-scenario reference primaries.
    primary = {}
    repeat_means = {}
    for ref in REFERENCE_IDS:
        agg = aggregate_scores(fold_scores[ref], context.fold_index)
        primary[ref] = float(agg["primary_c_index"])
        repeat_means[ref] = agg["repeat_means"]
    diffs = {
        "REF_K05_P3": abs(primary["REF_K05_P3"] - EXPECTED_REF_K05_P3),
        "REF_K06": abs(primary["REF_K06"] - EXPECTED_REF_K06),
    }
    if diffs["REF_K05_P3"] > M30_REFERENCE_TOL or diffs["REF_K06"] > M30_REFERENCE_TOL:
        raise M31BReferenceError(f"Reference primary mismatch: {primary} diffs={diffs}")
    scenario_primaries = {ref: {} for ref in REFERENCE_IDS}
    for ref in REFERENCE_IDS:
        for sid in STRESS_STATES:
            fs = {}
            for key in keys:
                val_ids = list(context.fold_index[key]["val_ids"])
                events = np.asarray([context.dev_target_lookup[q][0] for q in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[q][1] for q in val_ids], dtype=float)
                fs[key] = float(fold_registry_concordance(times, scenario_preds[ref][sid][key], events).c_index)
            sp = float(aggregate_scores(fs, context.fold_index)["primary_c_index"])
            scenario_primaries[ref][sid] = sp
            expected_sp = float(m30_rob_report["scenario_primaries_by_row"][ref][sid])
            d = abs(sp - expected_sp)
            max_scenario_diff[ref] = max(max_scenario_diff[ref], d)
            if d > M30_REFERENCE_TOL:
                raise M31BReferenceError(f"Reference scenario primary mismatch {ref}:{sid}: {d}")
    report = {
        "schema_version": "m31b-reference-verification-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "reference_source_mode": "reuse of checksum-verified accepted M30 reference checkpoints; no reference model refit performed in M31B",
        "m30_reference_root": M30_REFERENCE_ROOT,
        "m30_config_file_sha256": M30_CONFIG_FILE_SHA256,
        "m30_experiment_fingerprint": M30_EXPERIMENT_FINGERPRINT,
        "m30_implementation_combined_sha256": M30_IMPLEMENTATION_COMBINED_SHA256,
        "expected_clean_primaries": {"REF_K05_P3": EXPECTED_REF_K05_P3, "REF_K06": EXPECTED_REF_K06},
        "reconstructed_clean_primaries": primary,
        "primary_abs_diffs": diffs,
        "primary_tolerance": M30_REFERENCE_TOL,
        "repeat_means": repeat_means,
        "fold_scores": {ref: {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores[ref].items())} for ref in REFERENCE_IDS},
        "max_abs_fold_score_diff_vs_m30_report": max_fold_diff,
        "max_abs_scenario_primary_diff_vs_m30_robustness_report": max_scenario_diff,
        "m30_m29_1_oracle_max_abs_prediction_diff": float(max_m30_oracle_diff),
        "all_45_states_verified": True,
        "all_15_folds_complete": True,
        "per_fold_records": per_fold_records,
        "scenario_primaries": scenario_primaries,
        "all_checks_passed": True,
        "status": "PASS",
    }
    return fold_payloads, report
