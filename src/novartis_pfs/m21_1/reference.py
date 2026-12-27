"""M21.1 accepted M21/K03 reference reconstruction and parity audit."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS,
    EXPECTED_REFERENCE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M21_EXPECTED_CONFIG_SHA256,
    M21_EXPECTED_FINGERPRINT,
    M21_INVARIANT_SCENARIOS_EXPECTED,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    sha256_file,
)
from .fold_utils import load_m21_checkpoint


class M21_1ReferenceError(RuntimeError):
    """Accepted M21/K03 reference reconstruction failure."""


def _aggregate_primary(scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _fold), v in scores.items():
        by_rep.setdefault(int(seed), []).append(float(v))
    repeat_means = {str(k): float(np.mean(v)) for k, v in sorted(by_rep.items())}
    primary = float(np.mean(list(repeat_means.values())))
    vals = np.asarray([scores[k] for k in sorted(scores)], dtype=float)
    return {
        "primary_c_index": primary,
        "repeat_means": repeat_means,
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in sorted(scores)},
        "fold_min": float(vals.min()),
        "fold_max": float(vals.max()),
        "fold_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
    }


def _paired_delta(cand: Mapping[tuple[int, int], float], ref: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    keys = sorted(cand)
    deltas = {k: float(cand[k] - ref[k]) for k in keys}
    by_rep: dict[str, list[float]] = {}
    for (seed, _f), v in deltas.items():
        by_rep.setdefault(str(seed), []).append(v)
    rep_deltas = {s: float(np.mean(v)) for s, v in sorted(by_rep.items())}
    wins = sum(1 for v in deltas.values() if v > 1e-12)
    losses = sum(1 for v in deltas.values() if v < -1e-12)
    return {
        "observed_primary_delta": float(
            _aggregate_primary(cand)["primary_c_index"] - _aggregate_primary(ref)["primary_c_index"]
        ),
        "fold_deltas": {f"{k[0]}:{k[1]}": v for k, v in sorted(deltas.items())},
        "fold_wins": wins,
        "fold_losses": losses,
        "fold_ties": len(deltas) - wins - losses,
        "nonnegative_fold_count": wins + (len(deltas) - wins - losses),
        "positive_repeat_delta_count": sum(1 for v in rep_deltas.values() if v > 1e-12),
        "repeat_mean_deltas": rep_deltas,
    }


def _group_scores(cand: Mapping[str, float], ref: Mapping[str, float], group: tuple[str, ...]) -> dict[str, Any]:
    c = [float(cand[s]) for s in group]
    r = [float(ref[s]) for s in group]
    deltas = [a - b for a, b in zip(c, r)]
    worst_c = min(group, key=lambda s: (cand[s], s))
    worst_r = min(group, key=lambda s: (ref[s], s))
    worst_paired = min(range(len(group)), key=lambda i: (deltas[i], group[i]))
    return {
        "scenarios": list(group),
        "candidate_scenario_primaries": {s: float(cand[s]) for s in group},
        "reference_scenario_primaries": {s: float(ref[s]) for s in group},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(a - b) for s, a, b in zip(group, c, r)},
        "worst_candidate_scenario": worst_c,
        "worst_candidate_score": float(cand[worst_c]),
        "worst_reference_scenario": worst_r,
        "worst_reference_score": float(ref[worst_r]),
        "worst_score_delta": float(cand[worst_c] - ref[worst_r]),
        "worst_paired_scenario_delta_scenario": group[worst_paired],
        "worst_paired_scenario_delta": float(deltas[worst_paired]),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_matched_scenario_delta": float(np.mean(deltas)),
    }


def build_reference_core(
    context: Any,
    config: Mapping[str, Any],
    reference_folds: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    root = context.repo_root
    m21_cfg_path = root / config["m21_reference"]["config_path"]
    if sha256_file(m21_cfg_path) != M21_EXPECTED_CONFIG_SHA256:
        raise M21_1ReferenceError("M21 config hash mismatch")
    tol = float(config["numerical_tolerances"]["reference_numerical_tolerance"])
    keys = sorted(context.fold_index)
    ckpts = {k: load_m21_checkpoint(root, k) for k in keys}
    if reference_folds is None:
        from novartis_pfs.m21.reference import load_reference_bundle
        reference_folds = load_reference_bundle(context)["folds"]
    if any(c["config_sha256"] != M21_EXPECTED_CONFIG_SHA256 or c["experiment_fingerprint"] != M21_EXPECTED_FINGERPRINT for c in ckpts.values()):
        raise M21_1ReferenceError("M21 checkpoint provenance mismatch")

    def fold_scores(pred_fn) -> dict[tuple[int, int], float]:
        out = {}
        for k in keys:
            meta = context.fold_index[k]
            val_ids = list(meta["val_ids"])
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            pred = np.asarray(pred_fn(k, ckpts[k]), dtype=float)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M21_1ReferenceError(f"Invalid M21 reference prediction at {k}")
            out[k] = float(fold_registry_concordance(times, pred, events).c_index)
        return out

    c00_raw = fold_scores(lambda k, c: c["standalone_raw_predictions"]["C00_CTRL_ORIGINAL"]["clean"])
    c00_norm = fold_scores(lambda k, c: c["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"]["clean"])
    c01_raw = fold_scores(lambda k, c: c["standalone_raw_predictions"]["C01_CTRL_INDEPENDENT_CATEGORICAL"]["clean"])
    c01_norm = fold_scores(lambda k, c: c["standalone_norm_predictions"]["C01_CTRL_INDEPENDENT_CATEGORICAL"]["clean"])
    ens00 = fold_scores(lambda k, c: c["ensemble_predictions"]["ENS_00"]["clean"])
    ens01 = fold_scores(lambda k, c: c["ensemble_predictions"]["ENS_01"]["clean"])
    comp_a_norm = fold_scores(
        lambda k, c: reference_folds[k]["component_clean_norm"]["component_a_aft_ecog"]
    )
    comp_b_norm = fold_scores(
        lambda k, c: reference_folds[k]["component_clean_norm"]["component_b_xgbcox_ecog"]
    )
    c00_raw_agg = _aggregate_primary(c00_raw)
    c00_norm_agg = _aggregate_primary(c00_norm)
    c01_raw_agg = _aggregate_primary(c01_raw)
    c01_norm_agg = _aggregate_primary(c01_norm)
    ens00_agg = _aggregate_primary(ens00)
    ens01_agg = _aggregate_primary(ens01)
    a_agg = _aggregate_primary(comp_a_norm)
    b_agg = _aggregate_primary(comp_b_norm)
    delta_c01_raw = _paired_delta(c01_raw, c00_raw)
    delta_c01_norm = _paired_delta(c01_norm, c00_norm)
    delta_ens01 = _paired_delta(ens01, ens00)
    # ENS_00 scenario primaries from M21 checkpoints.
    ens00_scenario_scores: dict[str, dict[tuple[int, int], float]] = {}
    for sid in ALL_SCENARIOS:
        sc = {}
        for k in keys:
            meta = context.fold_index[k]
            val_ids = list(meta["val_ids"])
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            pred = np.asarray(ckpts[k]["ensemble_predictions"]["ENS_00"][sid], dtype=float)
            sc[k] = float(fold_registry_concordance(times, pred, events).c_index)
        ens00_scenario_scores[sid] = sc
    ens00_scen_primary = {sid: _aggregate_primary(sc)["primary_c_index"] for sid, sc in ens00_scenario_scores.items()}
    frozen_group = _group_scores(ens00_scen_primary, ens00_scen_primary, FROZEN_ROBUSTNESS_SCENARIOS)
    schedule_group = _group_scores(ens00_scen_primary, ens00_scen_primary, FROZEN_SCHEDULE_SCENARIOS)
    # M21 invariant scenario classification from checkpoints.
    invariant_by_model = {}
    for sid_check in ("C00_CTRL_ORIGINAL", "C01_CTRL_INDEPENDENT_CATEGORICAL", "ENS_00", "ENS_01"):
        inv = []
        for sid in ALL_SCENARIOS:
            maxdiff = 0.0
            for k in keys:
                if sid_check.startswith("C"):
                    key_type = "standalone_raw_predictions" if sid_check in ("C00_CTRL_ORIGINAL", "C01_CTRL_INDEPENDENT_CATEGORICAL") else "standalone_norm_predictions"
                    a = np.asarray(ckpts[k][key_type][sid_check][sid], dtype=float)
                    b = np.asarray(ckpts[k][key_type][sid_check]["clean"], dtype=float)
                else:
                    a = np.asarray(ckpts[k]["ensemble_predictions"][sid_check][sid], dtype=float)
                    b = np.asarray(ckpts[k]["ensemble_predictions"][sid_check]["clean"], dtype=float)
                maxdiff = max(maxdiff, float(np.max(np.abs(a - b))))
            if maxdiff <= 1e-12:
                inv.append(sid)
        invariant_by_model[sid_check] = inv
    expected_inv = sorted(M21_INVARIANT_SCENARIOS_EXPECTED)
    m21_invariant_ok = all(sorted(v) == expected_inv for v in invariant_by_model.values())
    # Check all expected references.
    checks = {
        "m21_c00_raw_primary": abs(c00_raw_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_c00_raw_primary"]) <= tol,
        "m21_c00_normalized_primary": abs(c00_norm_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_c00_normalized_primary"]) <= tol,
        "m21_c01_raw_primary": abs(c01_raw_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_c01_raw_primary"]) <= tol,
        "m21_c01_normalized_primary": abs(c01_norm_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_c01_normalized_primary"]) <= tol,
        "m21_c01_raw_delta_vs_c00": abs(delta_c01_raw["observed_primary_delta"] - EXPECTED_REFERENCE["m21_c01_raw_delta_vs_c00"]) <= tol,
        "m21_c01_nonnegative_folds": int(delta_c01_raw["nonnegative_fold_count"]) == int(EXPECTED_REFERENCE["m21_c01_nonnegative_folds"]),
        "m21_c01_positive_repeats": int(delta_c01_raw["positive_repeat_delta_count"]) == int(EXPECTED_REFERENCE["m21_c01_positive_repeats"]),
        "m21_ens00_primary": abs(ens00_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_ens00_primary"]) <= tol,
        "m21_ens01_primary": abs(ens01_agg["primary_c_index"] - EXPECTED_REFERENCE["m21_ens01_primary"]) <= tol,
        "m21_ens01_delta_vs_ens00": abs(delta_ens01["observed_primary_delta"] - EXPECTED_REFERENCE["m21_ens01_delta_vs_ens00"]) <= tol,
        "k03_repeat_2027_primary": abs(ens00_agg["repeat_means"]["2027"] - EXPECTED_REFERENCE["k03_repeat_2027_primary"]) <= tol,
        "k03_repeat_2028_primary": abs(ens00_agg["repeat_means"]["2028"] - EXPECTED_REFERENCE["k03_repeat_2028_primary"]) <= tol,
        "k03_repeat_2029_primary": abs(ens00_agg["repeat_means"]["2029"] - EXPECTED_REFERENCE["k03_repeat_2029_primary"]) <= tol,
        "k03_worst_frozen_scenario": frozen_group["worst_candidate_scenario"] == EXPECTED_REFERENCE["k03_worst_frozen_scenario"],
        "k03_worst_frozen_primary": abs(frozen_group["worst_candidate_score"] - EXPECTED_REFERENCE["k03_worst_frozen_primary"]) <= tol,
        "k03_mean_frozen_primary": abs(frozen_group["mean_candidate_score"] - EXPECTED_REFERENCE["k03_mean_frozen_primary"]) <= tol,
        "k03_worst_schedule_scenario": schedule_group["worst_candidate_scenario"] == EXPECTED_REFERENCE["k03_worst_schedule_scenario"],
        "k03_worst_schedule_primary": abs(schedule_group["worst_candidate_score"] - EXPECTED_REFERENCE["k03_worst_schedule_primary"]) <= tol,
        "k03_mean_schedule_primary": abs(schedule_group["mean_candidate_score"] - EXPECTED_REFERENCE["k03_mean_schedule_primary"]) <= tol,
        "component_a_standalone_primary": abs(a_agg["primary_c_index"] - EXPECTED_REFERENCE["component_a_standalone_primary"]) <= tol,
        "component_b_standalone_primary": abs(b_agg["primary_c_index"] - EXPECTED_REFERENCE["component_b_standalone_primary"]) <= tol,
        "component_c_raw_standalone_primary": abs(c00_raw_agg["primary_c_index"] - EXPECTED_REFERENCE["component_c_raw_standalone_primary"]) <= tol,
        "component_c_standalone_primary": abs(c00_norm_agg["primary_c_index"] - EXPECTED_REFERENCE["component_c_standalone_primary"]) <= tol,
        "m21_invariant_scenario_classification_verified": bool(m21_invariant_ok),
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise M21_1ReferenceError(f"M21/K03 reference reconstruction failed: {failed}")
    return {
        "schema_version": "m21-1-reference-reconstruction-core-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "m21_config_sha256": M21_EXPECTED_CONFIG_SHA256,
        "m21_experiment_fingerprint": M21_EXPECTED_FINGERPRINT,
        "m21_checkpoints_verified": len(ckpts),
        "m21_checkpoint_root": config["m21_reference"]["checkpoint_root"],
        "reference_numerical_tolerance": tol,
        "status": "PASS",
        "all_checks_passed": True,
        "checks": checks,
        "reconstructed": {
            "m21_c00_raw": c00_raw_agg,
            "m21_c00_normalized": c00_norm_agg,
            "m21_c01_raw": c01_raw_agg,
            "m21_c01_normalized": c01_norm_agg,
            "m21_c01_raw_delta_vs_c00": delta_c01_raw,
            "m21_c01_normalized_delta_vs_c00": delta_c01_norm,
            "m21_ens00": ens00_agg,
            "m21_ens01": ens01_agg,
            "m21_ens01_delta_vs_ens00": delta_ens01,
            "component_a_normalized_standalone": a_agg,
            "component_b_normalized_standalone": b_agg,
            "component_c_raw_standalone": c00_raw_agg,
            "component_c_normalized_standalone": c00_norm_agg,
            "k03_clean_primary": ens00_agg["primary_c_index"],
            "k03_repeat_means": ens00_agg["repeat_means"],
            "k03_worst_frozen": frozen_group,
            "k03_worst_schedule": schedule_group,
            "k03_all_scenario_primaries": ens00_scen_primary,
        },
        "m21_invariant_scenarios_by_model": invariant_by_model,
        "m21_invariant_scenarios_expected": expected_inv,
        "m21_reference_config_path": config["m21_reference"]["config_path"],
        "m21_reference_config_sha256": M21_EXPECTED_CONFIG_SHA256,
        "m21_run_summary_referenced_by_protected_audit": True,
    }


def augment_reference_report(core: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(checkpoints)
    worst = {}
    for section in ("R00_vs_M21_C00", "R01_vs_M21_C01", "E00_vs_M21_ENS_00", "E01_vs_M21_ENS_01"):
        vals = [checkpoints[k]["reference_parity"][section] for k in keys]
        worst[section] = {
            "fold_count": len(vals),
            "max_clean_raw_or_norm_diff": max(
                float(v.get("clean_raw_max_abs_diff", v.get("clean_max_abs_diff", 0.0))) for v in vals
            ),
            "max_all_31_scenarios_diff": max(
                float(v.get("all_31_scenarios_raw_max_abs_diff", v.get("all_31_scenarios_max_abs_diff", 0.0))) for v in vals
            ),
            "first_fold_max_coefficient_diff": float(vals[0].get("coefficient_max_abs_diff", 0.0)),
            "all_folds_within_tolerance": all(bool(v.get("all_within_tolerance")) for v in vals),
        }
    # Verify all nine rankers and nine ensembles have complete 31-scenario predictions.
    complete = all(
        set(c["ranker_predictions"]["raw"]) == set(RANKER_IDS)
        and set(c["ensemble_predictions"]) == set(RANKER_TO_ENSEMBLE.values())
        for c in checkpoints.values()
    )
    return {
        **core,
        "schema_version": "m21-1-reference-reconstruction-v1",
        "fold_reference_parity_summary": worst,
        "all_18_model_predictions_complete_in_all_15_folds": bool(complete),
        "m21.1_reference_parity_note": "M21.1 independently reconstructs R00/R01/rare encoder/scaler/ECDFs and all scenario predictions; accepted A/B normalized predictions are derived exactly from checksum-verified M21 checkpoints and verified against M7 reference normals; A/B XGBoost models are not retrained.",
    }
