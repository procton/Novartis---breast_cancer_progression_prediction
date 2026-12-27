"""M20 accepted K03 reference reconstruction and verification."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m19.reference import load_k03_references
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
)


class M20ReferenceError(RuntimeError):
    """Accepted K03 reference reconstruction failure."""


def _primary_from_rows(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[str, float]]:
    by_repeat: dict[int, list[float]] = {}
    for (seed, _fold), value in rows:
        by_repeat.setdefault(int(seed), []).append(float(value))
    repeat_means = {str(seed): float(np.mean(vals)) for seed, vals in sorted(by_repeat.items())}
    return float(np.mean(list(repeat_means.values()))), repeat_means


def load_reference_bundle(context: Any) -> dict[str, Any]:
    """Reconstruct accepted K03 clean, component and all-26-scenario references.

    Uses the accepted M19 loader for strict checksum/identity verification of
    the 45 M7 component checkpoints, 15 K03 schedule caches, 15 M12C component-C
    checkpoints and the M12C reproduction-control checkpoints. No historical
    artifact is modified.
    """
    shim = SimpleNamespace(
        repo_root=context.repo_root,
        config=context.config,
        fold_index=context.fold_index,
        dev_target_lookup=context.dev_target_lookup,
    )
    bundle = load_k03_references(shim)
    return bundle


def build_reference_report(context: Any, bundle: Mapping[str, Any]) -> dict[str, Any]:
    folds = bundle["folds"]
    comp_order = ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer")
    clean_rows: list[tuple[tuple[int, int], float]] = []
    comp_rows: dict[str, list[tuple[tuple[int, int], float]]] = {c: [] for c in comp_order}
    scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    fold_rows: dict[str, Any] = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        clean = np.asarray(folds[key]["clean"], dtype=float)
        s = fold_registry_concordance(times, clean, events)
        if int(s.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
            raise M20ReferenceError(f"Comparable-pair count mismatch at {key}")
        clean_rows.append((key, float(s.c_index)))
        comp_scores = {}
        for comp in comp_order:
            ps = fold_registry_concordance(
                times, np.asarray(folds[key]["component_clean_norm"][comp], dtype=float), events
            )
            comp_scores[comp] = float(ps.c_index)
            comp_rows[comp].append((key, float(ps.c_index)))
        scen_scores = {}
        for sid in ALL_SCENARIOS:
            sc = fold_registry_concordance(
                times, np.asarray(folds[key]["scenario_predictions"][sid], dtype=float), events
            )
            scen_scores[sid] = float(sc.c_index)
            scen_rows[sid].append((key, float(sc.c_index)))
        fold_rows[f"{key[0]}:{key[1]}"] = {
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "clean_c_index": float(s.c_index),
            "component_standalone_c_index": comp_scores,
            "scenario_c_index": scen_scores,
            "n_patients": int(s.n),
            "events": int(s.events),
            "censored": int(s.censored),
            "comparable_pairs": int(s.comparable_pairs),
        }
    clean_primary, clean_repeats = _primary_from_rows(clean_rows)
    comp_primaries = {}
    for comp in comp_order:
        primary, repeats = _primary_from_rows(comp_rows[comp])
        comp_primaries[comp] = {"primary": primary, "repeat_means": repeats}
    scen_primaries = {sid: _primary_from_rows(scen_rows[sid])[0] for sid in ALL_SCENARIOS}
    frozen_primaries = {sid: scen_primaries[sid] for sid in FROZEN_ROBUSTNESS_SCENARIOS}
    schedule_primaries = {sid: scen_primaries[sid] for sid in FROZEN_SCHEDULE_SCENARIOS}
    worst_frozen = min(frozen_primaries, key=lambda s: (frozen_primaries[s], s))
    worst_schedule = min(schedule_primaries, key=lambda s: (schedule_primaries[s], s))
    mean_frozen = float(np.mean(list(frozen_primaries.values())))
    mean_schedule = float(np.mean(list(schedule_primaries.values())))
    expected = context.config["expected_k03_reference"]
    tol = float(context.config["reference_k03"]["reference_numerical_tolerance"])
    checks = {
        "clean_primary": abs(clean_primary - float(expected["clean_primary"])) <= tol,
        "repeat_2027_primary": abs(clean_repeats["2027"] - float(expected["repeat_2027_primary"])) <= tol,
        "repeat_2028_primary": abs(clean_repeats["2028"] - float(expected["repeat_2028_primary"])) <= tol,
        "repeat_2029_primary": abs(clean_repeats["2029"] - float(expected["repeat_2029_primary"])) <= tol,
        "worst_frozen_scenario": worst_frozen == str(expected["worst_frozen_scenario"]),
        "worst_frozen_primary": abs(frozen_primaries[worst_frozen] - float(expected["worst_frozen_primary"])) <= tol,
        "mean_frozen_primary": abs(mean_frozen - float(expected["mean_frozen_primary"])) <= tol,
        "worst_schedule_scenario": worst_schedule == str(expected["worst_schedule_scenario"]),
        "worst_schedule_primary": abs(schedule_primaries[worst_schedule] - float(expected["worst_schedule_primary"])) <= tol,
        "mean_schedule_primary": abs(mean_schedule - float(expected["mean_schedule_primary"])) <= tol,
        "component_a_standalone_primary": abs(comp_primaries["component_a_aft_ecog"]["primary"] - float(expected["component_a_standalone_primary"])) <= tol,
        "component_b_standalone_primary": abs(comp_primaries["component_b_xgbcox_ecog"]["primary"] - float(expected["component_b_standalone_primary"])) <= tol,
        "component_c_standalone_primary": abs(comp_primaries["component_c_rank_transfer"]["primary"] - float(expected["component_c_standalone_primary"])) <= tol,
    }
    if not all(checks.values()):
        raise M20ReferenceError(f"Accepted K03 reference checks failed: {checks}")
    return {
        "schema_version": "m20-reference-reconstruction-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "tolerance": tol,
        "artifact_verification": bundle["counts"],
        "parity_checks": bundle["parity_checks"],
        "checks": checks,
        "reconstructed": {
            "clean_primary": clean_primary,
            "clean_repeat_means": clean_repeats,
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_primary": frozen_primaries[worst_frozen],
            "mean_frozen_primary": mean_frozen,
            "worst_schedule_scenario": worst_schedule,
            "worst_schedule_primary": schedule_primaries[worst_schedule],
            "mean_schedule_primary": mean_schedule,
            "component_standalone_primaries": comp_primaries,
            "scenario_primaries": scen_primaries,
        },
        "component_expected_reference": {
            "component_a_aft_ecog": expected["component_a_standalone_primary"],
            "component_b_xgbcox_ecog": expected["component_b_standalone_primary"],
            "component_c_rank_transfer": expected["component_c_standalone_primary"],
        },
        "fold_rows": fold_rows,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "confirmation_partition_used_for_modeling": False,
            "historical_artifacts_modified": False,
        },
    }
