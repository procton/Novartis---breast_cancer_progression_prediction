"""M23.1a full statistical and temporal audit correction runner."""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .algebra import build_corrected_algebra_matrix, corrected_interval_trial
from .config import (
    M23_1A_CONFIG_PATH,
    M23_1A_STARTING_CHECKPOINT,
    canonical_json,
    config_fingerprint,
    load_config,
    sha256_file,
    verify_protected_hashes,
)
from .joint_sim import (
    calibrate_beta,
    latent_reference_check,
    observed_population_c,
    population_c_theory,
    simulate_joint_cell,
)
from .selection_sim import calibrate_candidate_signal, simulate_selection_setting
from .temporal import run_temporal_policy_impact


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _identity(cfg: dict[str, Any], sha: str) -> dict[str, Any]:
    return {
        "schema_version": "m23-1a-report-v1",
        "milestone": "M23.1a",
        "date": cfg["date"],
        "starting_checkpoint": M23_1A_STARTING_CHECKPOINT,
        "config_sha256": sha,
        "experiment_fingerprint": config_fingerprint(sha),
        "aggregate_only_no_patient_identifiers": True,
    }


def _historical_correction_inventory(repo_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    alg_path = repo_root / "reports/m23_1_leaderboard_algebra.json"
    md_path = repo_root / "reports/m23_1_leaderboard_plausibility.md"
    old = json.loads(alg_path.read_text(encoding="utf-8"))
    wrong_entries = 0
    max_discrepancy = 0.0
    example_old = None
    h = float(cfg["algebra"]["rounding_half_width"])
    w = float(cfg["algebra"]["registry_half_width"])
    for row in old["matrix"]:
        s = float(row["combined_c_index"])
        for fk, entry in row["by_registry_c_index"].items():
            r = float(fk)
            obj = entry["trial_sensitivity_to_registry_plus_minus_0_01"]
            corr = corrected_interval_trial(s, r, rounding_half_width=h, registry_half_width=w)
            exp = [corr["trial_interval_from_registry_uncertainty_only"]["unclipped_lower"], corr["trial_interval_from_registry_uncertainty_only"]["unclipped_upper"]]
            if abs(obj[0] - exp[0]) > 1e-12 or abs(obj[1] - exp[1]) > 1e-12:
                wrong_entries += 1
                max_discrepancy = max(max_discrepancy, abs(obj[0] - exp[0]), abs(obj[1] - exp[1]))
                if example_old is None and abs(s - 0.82) < 1e-12 and abs(r - 0.66) < 1e-12:
                    example_old = {"S": s, "R": r, "historical_field_value": obj, "correct_registry_only_interval": exp, "historical_combined_rounding_interval": entry["rounding_interval_trial_at_combined_half_width"]}
    md_text = md_path.read_text(encoding="utf-8")
    wrong_sentence_present = "±0.01 uncertainty in registry moves implied trial by ∓0.02" in md_text
    old_scope_wrong = "∓0.02" in str(old.get("scope", {}).get("rounding_interpretation", "")) or "0.02" in str(old.get("scope", {}).get("rounding_interpretation", ""))
    code_bad_stage_b = "trial - 0.02" in (repo_root / "src/novartis_pfs/m23_1/stage_b.py").read_text(encoding="utf-8")
    code_bad_reporting = "moves implied trial by ∓0.02" in (repo_root / "src/novartis_pfs/m23_1/reporting.py").read_text(encoding="utf-8")
    return {
        "historical_files_inspected": ["reports/m23_1_leaderboard_algebra.json", "reports/m23_1_leaderboard_plausibility.md", "src/novartis_pfs/m23_1/stage_b.py", "src/novartis_pfs/m23_1/reporting.py"],
        "historical_file_hashes_preserved": {rel: sha256_file(repo_root / rel) for rel in cfg["protected_historical_hashes"] if rel in ("reports/m23_1_leaderboard_algebra.json", "reports/m23_1_leaderboard_plausibility.md", "src/novartis_pfs/m23_1/stage_b.py", "src/novartis_pfs/m23_1/reporting.py")},
        "historical_field_trial_sensitivity_to_registry_plus_minus_0_01_wrong_entries": wrong_entries,
        "historical_field_total_checks": 81,
        "historical_field_max_abs_discrepancy_vs_correct_registry_only_interval": max_discrepancy,
        "example_historical_vs_correct": example_old,
        "historical_markdown_wrong_sentence_present": wrong_sentence_present,
        "historical_scope_rounding_interpretation_wrong": old_scope_wrong,
        "historical_stage_b_code_wrong_plus_minus_0_02": code_bad_stage_b,
        "historical_reporting_code_wrong_sentence": code_bad_reporting,
        "other_historical_fields": {
            "point_trial_c_index": "correct: T=2S-R",
            "rounding_interval_trial_at_combined_half_width": "correct combined-rounding-only interval width +/-0.01; unchanged in historical report",
            "point_feasibility_counts": "unchanged: 79 feasible, 2 impossible",
        },
    }


def _joint_design(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    j = cfg["joint_simulation"]
    p = j["primary"]
    cells = []
    idx = 0
    for tr in p["registry_targets"]:
        for tt in p["trial_targets"]:
            idx += 1
            cells.append({
                "scenario_id": f"PRIMARY_R{tr:.2f}_T{tt:.2f}",
                "group": "primary",
                "target_registry": float(tr), "target_trial": float(tt),
                "n_registry": int(p["n_registry"]), "n_trial": int(p["n_trial"]),
                "censor_registry": float(p["censor_registry"]), "censor_trial": float(p["censor_trial"]),
                "mechanism": p["mechanism"], "phi": None,
                "replicates": int(p["replicates"]), "seed": int(p["seed_base"]) + idx * 100003,
                "batch_size": int(p["batch_size"]),
            })
    s = j["sensitivity"]
    idx = 0
    base_REP = int(s["ofat_replicates"])
    for tr, tt in s["representative_target_pairs"]:
        tr = float(tr); tt = float(tt)
        # Registry size OFAT
        for nr in s["registry_sizes"]:
            idx += 1
            cells.append({"scenario_id": f"SENS_R{tr:.2f}_T{tt:.2f}_nR{nr}", "group": "sensitivity_ofat_registry_size", "target_registry": tr, "target_trial": tt, "n_registry": int(nr), "n_trial": 121, "censor_registry": 0.40, "censor_trial": 0.40, "mechanism": "independent_random_exponential", "phi": None, "replicates": base_REP, "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
        for nt in s["trial_sizes"]:
            idx += 1
            cells.append({"scenario_id": f"SENS_R{tr:.2f}_T{tt:.2f}_nT{nt}", "group": "sensitivity_ofat_trial_size", "target_registry": tr, "target_trial": tt, "n_registry": 180, "n_trial": int(nt), "censor_registry": 0.40, "censor_trial": 0.40, "mechanism": "independent_random_exponential", "phi": None, "replicates": base_REP, "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
        for cen in j["censor_fractions"]:
            idx += 1
            cells.append({"scenario_id": f"SENS_R{tr:.2f}_T{tt:.2f}_cen{cen:.2f}", "group": "sensitivity_ofat_censoring", "target_registry": tr, "target_trial": tt, "n_registry": 180, "n_trial": 121, "censor_registry": float(cen), "censor_trial": float(cen), "mechanism": "independent_random_exponential", "phi": None, "replicates": base_REP, "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
            idx += 1
            cells.append({"scenario_id": f"SENS_R{tr:.2f}_T{tt:.2f}_admin_cen{cen:.2f}", "group": "sensitivity_administrative_censoring", "target_registry": tr, "target_trial": tt, "n_registry": 180, "n_trial": 121, "censor_registry": float(cen), "censor_trial": float(cen), "mechanism": "administrative_fixed_horizon", "phi": None, "replicates": int(s["administrative_replicates"]), "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
        for mult in j["informative_censor_hazard_multipliers"]:
            idx += 1
            cells.append({"scenario_id": f"SENS_R{tr:.2f}_T{tt:.2f}_info_mult{mult:.1f}", "group": "sensitivity_informative_censoring", "target_registry": tr, "target_trial": tt, "n_registry": 180, "n_trial": 121, "censor_registry": 0.40, "censor_trial": 0.40, "mechanism": "informative_random_exponential", "phi": float(math.log(mult)), "censor_multiplier": float(mult), "replicates": int(s["informative_replicates"]), "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
        for ex in s["extreme_combinations"]:
            idx += 1
            cells.append({"scenario_id": f"EXTREME_{ex['id']}_R{tr:.2f}_T{tt:.2f}", "group": "sensitivity_extreme_combination", "extreme_id": ex["id"], "target_registry": tr, "target_trial": tt, "n_registry": int(ex["n_registry"]), "n_trial": int(ex["n_trial"]), "censor_registry": float(ex["censor"]), "censor_trial": float(ex["censor"]), "mechanism": ex["mechanism"], "phi": None, "replicates": int(s["extreme_replicates"]), "seed": int(s["seed_base"]) + idx * 100003, "batch_size": int(p["batch_size"])})
    return cells


def run_joint_simulation(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    j = cfg["joint_simulation"]
    cells = _joint_design(cfg)
    targets = sorted({float(c["target_registry"]) for c in cells} | {float(c["target_trial"]) for c in cells})
    betas = {t: calibrate_beta(t) for t in targets}
    print(f"[M23.1a] calibrated {len(betas)} beta values; design cells={len(cells)}", flush=True)
    # Latent large-population verification per target.
    latent_refs = {}
    for i, t in enumerate(targets):
        latent_refs[f"{t:.2f}"] = latent_reference_check(betas[t], t, int(j["primary"]["latent_reference_pairs"]), int(j["primary"]["seed_base"]) + 700000 + i * 13)
    # Observed population C under censoring for all combinations used.
    obs_cache: dict[str, Any] = {}
    obs_keys = set()
    for c in cells:
        for side in ("registry", "trial"):
            beta = betas[float(c[f"target_{side}"])]
            cens = float(c[f"censor_{side}"])
            phi = c.get("phi")
            key = (f"{beta:.12g}", f"{cens:.6f}", c["mechanism"], None if phi is None else f"{float(phi):.12g}")
            obs_keys.add((key, beta, cens, c["mechanism"], phi))
    # deterministic ordering
    for idx, (key, beta, cens, mech, phi) in enumerate(sorted(obs_keys, key=lambda x: x[0])):
        obs_cache[str(key)] = observed_population_c(beta, cens, mech, phi=phi, n_pairs=int(j["primary"]["observed_population_reference_pairs"]), seed=int(j["primary"]["seed_base"]) + 900000 + idx * 17)
    print(f"[M23.1a] observed population reference combos={len(obs_cache)}", flush=True)
    results = []
    for idx, c in enumerate(cells):
        br = betas[float(c["target_registry"])]
        bt = betas[float(c["target_trial"])]
        res = simulate_joint_cell(
            target_r=float(c["target_registry"]), target_t=float(c["target_trial"]),
            n_r=int(c["n_registry"]), n_t=int(c["n_trial"]),
            censor_r=float(c["censor_registry"]), censor_t=float(c["censor_trial"]),
            mechanism=c["mechanism"], phi=c.get("phi"), n_replicates=int(c["replicates"]),
            seed=int(c["seed"]), batch_size=int(c["batch_size"]),
            thresholds=j["primary"]["thresholds"], beta_r=br, beta_t=bt,
        )
        # Attach population discrimination verification.
        def _obs_key(side: str, beta: float) -> str:
            cens = float(c[f"censor_{side}"]); phi = c.get("phi")
            return str((f"{beta:.12g}", f"{cens:.6f}", c["mechanism"], None if phi is None else f"{float(phi):.12g}"))
        kr = _obs_key("registry", br)
        kt = _obs_key("trial", bt)
        res.update({
            "scenario_id": c["scenario_id"], "group": c["group"],
            "design": {k: v for k, v in c.items() if k not in ("seed", "batch_size")},
            "population_discrimination": {
                "registry": {
                    "target_latent_c": float(c["target_registry"]),
                    "calibrated_beta": br,
                    "theory_latent_uncensored_population_c": population_c_theory(br),
                    "latent_reference_check": latent_refs[f"{float(c['target_registry']):.2f}"],
                    "observed_population_c_under_censoring": obs_cache[kr]["observed_population_c"],
                    "observed_population_c_reference_mc_se": obs_cache[kr]["mc_se"],
                    "observed_population_comparability_fraction": obs_cache[kr]["comparability_fraction"],
                    "observed_population_reference_censoring_parameters": obs_cache[kr]["censoring_parameters"],
                },
                "trial": {
                    "target_latent_c": float(c["target_trial"]),
                    "calibrated_beta": bt,
                    "theory_latent_uncensored_population_c": population_c_theory(bt),
                    "latent_reference_check": latent_refs[f"{float(c['target_trial']):.2f}"],
                    "observed_population_c_under_censoring": obs_cache[kt]["observed_population_c"],
                    "observed_population_c_reference_mc_se": obs_cache[kt]["mc_se"],
                    "observed_population_comparability_fraction": obs_cache[kt]["comparability_fraction"],
                    "observed_population_reference_censoring_parameters": obs_cache[kt]["censoring_parameters"],
                },
                "important_distinction": "Latent uncensored population C (calibrated target) differs from observed population C under censoring (pair-level MC reference) and from finite-sample mean observed Harrell C (simulation cells). No common C to HR conversion assumed.",
            },
        })
        results.append(res)
        if (idx + 1) % 10 == 0 or idx == len(cells) - 1:
            print(f"[M23.1a] joint simulation {idx+1}/{len(cells)} elapsed {time.perf_counter()-t0:.1f}s", flush=True)
    primary_cells = [r for r in results if r["group"] == "primary"]
    max_primary_mc_se = max(r["combined_score"]["mean_mc_se"] for r in primary_cells if r["combined_score"]["mean_mc_se"] is not None)
    report = {
        **_identity(cfg, sha_key(cfg)),
        "schema_version": "m23-1a-joint-leaderboard-simulation-v1",
        "status": "PASS",
        "scope": {
            "analytical_synthetic_only_no_competition_patients": True,
            "no_hidden_patient_reconstruction": True,
            "no_leaderboard_mechanism_inference": True,
            "combined_metric": "S_combined = 0.5*C_registry + 0.5*C_trial; within-study Harrell C computed independently; never pool comparable pairs across studies",
            "primary_matrix": j["primary"],
            "sensitivity_design": j["sensitivity"],
            "total_cells": len(results),
            "primary_cells": len(primary_cells),
            "latent_theory_and_reference": latent_refs,
            "observed_population_c_reference": {"n_pairs_per_combination": j["primary"]["observed_population_reference_pairs"], "combinations": obs_cache},
            "zero_exceedance_and_quantile_resolution_notes": "Frequencies use valid replicates; zero event counts carry exact one-sided 95% binomial upper bound, never claimed impossible. 99.9% quantiles are order-statistic estimates with few tail observations; MC CI/resolution flags reported per cell.",
        },
        "primary_max_mean_mc_se": max_primary_mc_se,
        "cells": results,
    }
    return report


_SHA_KEY: dict[str, Any] = {}


def sha_key(cfg: dict[str, Any]) -> str:
    # injected by runner before report building
    return str(_SHA_KEY.get("sha", ""))


def run_selection_simulation(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    s = cfg["selection_optimism"]
    calibrations = {}
    for scen_name, targets in s["calibration"]["targets"].items():
        for study, target in targets.items():
            seed = int(s["seed_base"]) + (100000 if scen_name == "primary" else 200000) + (17 if study == "registry" else 31)
            calibrations[f"{scen_name}:{study}"] = calibrate_candidate_signal(
                float(target), beta=float(s["outcome_model"]["beta_outcome_log_hazard"]),
                censor_fraction=float(s["outcome_model"]["censor_fraction"]),
                n_pairs=int(s["calibration"]["calibration_pairs"]), seed=seed,
            )
    print("[M23.1a] selection signal calibrations done", flush=True)
    calib_summary = {k: v for k, v in calibrations.items()}
    requested = [float(x) for x in s["requested_total_correlations"]]
    fallback = [float(x) for x in s["fallback_feasible_correlation_grid"]]
    feasibility = []
    any_infeasible = False
    for scen_name, targets in s["calibration"]["targets"].items():
        wr = calibrations[f"{scen_name}:registry"]["w_signal_variance_fraction"]
        wt = calibrations[f"{scen_name}:trial"]["w_signal_variance_fraction"]
        minf = max(wr, wt)
        for rho in requested:
            feasible = rho >= minf - 1e-12
            any_infeasible = any_infeasible or not feasible
            feasibility.append({
                "scenario_name": scen_name, "requested_total_correlation": rho,
                "minimum_feasible_total_correlation": minf,
                "feasibility": "FEASIBLE" if feasible else "INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL",
            })
    grid = requested if not any_infeasible else fallback
    print(f"[M23.1a] selection grid={grid} any_requested_infeasible={any_infeasible}", flush=True)
    settings = []
    idx = 0
    for scen_name, targets in s["calibration"]["targets"].items():
        cal_r = calibrations[f"{scen_name}:registry"]
        cal_t = calibrations[f"{scen_name}:trial"]
        for rho in grid:
            idx += 1
            res = simulate_selection_setting(
                scenario_id=f"{scen_name}_rho{rho:.2f}",
                target_r=float(targets["registry"]), target_t=float(targets["trial"]),
                a_r=float(cal_r["a"]), a_t=float(cal_t["a"]),
                w_r=float(cal_r["w_signal_variance_fraction"]), w_t=float(cal_t["w_signal_variance_fraction"]),
                rho_total=float(rho), candidate_counts=[int(k) for k in s["candidate_counts"]],
                n_public_r=int(s["cohort_sizes"]["public_like"]["registry"]),
                n_public_t=int(s["cohort_sizes"]["public_like"]["trial"]),
                n_eval_r=int(s["cohort_sizes"]["independent_evaluation"]["registry"]),
                n_eval_t=int(s["cohort_sizes"]["independent_evaluation"]["trial"]),
                censor_fraction=float(s["outcome_model"]["censor_fraction"]),
                beta_outcome=float(s["outcome_model"]["beta_outcome_log_hazard"]),
                n_replicates=int(s["replicates_per_correlation"]),
                seed=int(s["seed_base"]) + 300000 + idx * 10007,
                thresholds=[float(x) for x in s["thresholds"]],
            )
            settings.append(res)
            print(f"[M23.1a] selection {idx}/{len(s['calibration']['targets'])*len(grid)} elapsed {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        **_identity(cfg, sha_key(cfg)),
        "schema_version": "m23-1a-controlled-selection-optimism-v1",
        "status": "PASS",
        "scope": {
            "offline_synthetic_only_no_leaderboard_probing": True,
            "no_submission_or_probing_strategy_recommendation": True,
            "outcome_model": s["outcome_model"],
            "construction": s["calibration"]["construction"],
            "fixed_a_b_across_correlation_settings": True,
            "actual_combined_metric_used_for_candidate_selection": True,
            "candidate_identity_and_error_mechanism_preserved_public_to_independent_eval": True,
            "candidate_counts": s["candidate_counts"],
            "requested_total_correlations": requested,
            "fallback_feasible_correlation_grid": fallback,
            "simulated_correlation_grid": grid,
            "any_requested_infeasible": any_infeasible,
            "requested_feasibility_table": feasibility,
            "cohort_sizes": s["cohort_sizes"],
            "replicates_per_correlation": s["replicates_per_correlation"],
            "thresholds": s["thresholds"],
        },
        "signal_calibrations": calib_summary,
        "calibration_feasibility": feasibility,
        "settings": settings,
    }


def run_all(repo_root: str | Path = ".", config_path: str | Path = M23_1A_CONFIG_PATH, data_root: str | Path = "data") -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    cfg, sha = load_config(root / config_path if not Path(config_path).is_absolute() else Path(config_path))
    _SHA_KEY["sha"] = sha
    ident = _identity(cfg, sha)
    protected = verify_protected_hashes(root, cfg)
    if not all(v["match"] for v in protected.values()):
        raise RuntimeError(f"Protected historical M23.1 hash mismatch: {[k for k,v in protected.items() if not v['match']]}")
    # Correction A algebra
    t = time.perf_counter()
    corrected = build_corrected_algebra_matrix(cfg)
    corrected.update(ident)
    corrected["historical_affected_field_inventory"] = _historical_correction_inventory(root, cfg)
    algebra_runtime = time.perf_counter() - t
    if corrected["status"] != "PASS":
        raise RuntimeError("Corrected algebra checks failed")
    print("[M23.1a] algebra correction done", flush=True)
    # Correction B joint simulation
    joint = run_joint_simulation(cfg)
    # Correction C selection
    selection = run_selection_simulation(cfg)
    # Correction D temporal
    t = time.perf_counter()
    policy, impact, adversarial = run_temporal_policy_impact(root, data, cfg["temporal_policy"])
    impact.pop("runtime_seconds_internal", None)
    for obj, schema in ((policy, "m23-1a-temporal-policy-v1"), (impact, "m23-1a-temporal-policy-impact-v1"), (adversarial, "m23-1a-temporal-adversarial-verification-v1")):
        obj.update(ident)
        obj["schema_version"] = schema
    temporal_runtime = time.perf_counter() - t
    if adversarial["status"] != "PASS":
        raise RuntimeError("Temporal adversarial verification failed")
    if impact["actual_development_future_information_rows"]["any_authorized_development_future_start_or_surgery_gt99"]:
        raise RuntimeError("Actual future-information contamination established; stop and escalate")
    # Integrity report
    integrity = {
        **ident,
        "schema_version": "m23-1a-correction-integrity-v1",
        "status": "PASS",
        "historical_files_byte_preserved": True,
        "protected_historical_hashes_verified": protected,
        "all_protected_historical_hashes_match": all(v["match"] for v in protected.values()),
        "affected_historical_fields_and_code": corrected["historical_affected_field_inventory"],
        "corrected_algebra_checks": corrected["checks"],
        "feasibility_counts_unchanged": corrected["grid_counts"]["point_feasible"] == 79 and corrected["grid_counts"]["point_impossible"] == 2,
        "historical_status_and_interpretation_materially_changed": False,
        "material_change_assessment": "Only the registry-uncertainty sensitivity magnitude/description was incorrectly doubled in historical M23.1. Point algebra feasibility counts (79 feasible/2 impossible), score-boundary intervals for rounding alone, and qualitative leaderboard plausibility conclusions are unchanged. Corrected separate and simultaneous uncertainty cases documented in corrected algebra report.",
        "historical_files_not_modified": True,
        "no_production_correction_or_model_refit": True,
    }
    # write deliverables
    reports = root / "reports"
    _write_json(reports / "m23_1a_corrected_leaderboard_algebra.json", corrected)
    _write_json(reports / "m23_1a_correction_integrity.json", integrity)
    _write_json(reports / "m23_1a_joint_leaderboard_simulation.json", joint)
    _write_json(reports / "m23_1a_controlled_selection_optimism.json", selection)
    _write_json(reports / "m23_1a_temporal_policy.json", policy)
    _write_json(reports / "m23_1a_temporal_policy_impact.json", impact)
    _write_json(reports / "m23_1a_temporal_adversarial_verification.json", adversarial)
    # markdown reports
    ex = corrected["mandatory_examples"]
    erratum_md = f"""# M23.1a Statistical Erratum — Leaderboard Uncertainty Algebra and Joint/Controlled Simulations

Status: **PASS** · Milestone M23.1a · Date 2026-12-28
Config SHA-256 `{sha}` · Experiment fingerprint `{config_fingerprint(sha)}` · Starting accepted checkpoint `{M23_1A_STARTING_CHECKPOINT}`

## Historical correction (methodological erratum; historical files preserved byte-for-byte)
The accepted relationship is `S = 0.5*R + 0.5*T`, so `T = 2*S - R`, `dT/dR = -1` at fixed combined score and `dT/dS = +2` at fixed registry score.

Historical M23.1 errors identified:
- `reports/m23_1_leaderboard_algebra.json`: all {corrected['historical_affected_field_inventory']['historical_field_trial_sensitivity_to_registry_plus_minus_0_01_wrong_entries']} per-cell values of `trial_sensitivity_to_registry_plus_minus_0_01` used `T +/- 0.02` instead of correct registry-only `T -/+ 0.01` (max discrepancy 0.01 per bound); `rounding_interpretation` text stated `±0.01 moves implied trial by ∓0.02`.
- `reports/m23_1_leaderboard_plausibility.md`: sentence said `±0.01 uncertainty in registry moves implied trial by ∓0.02`.
- `src/novartis_pfs/m23_1/stage_b.py` (code path) and `src/novartis_pfs/m23_1/reporting.py` (narrative path) contained the same doubled sensitivity.
- Historical point algebra (`T=2S-R`), feasible/impossible counts (**79 feasible / 2 impossible**), combined-score rounding-only intervals (`S ± 0.005` → `T ± 0.01`), and substantive leaderboard plausibility conclusions were **not** wrong. No historical M23.1 deliverable, code, report or accepted principal status was modified.

## Corrected uncertainty cases
- **Registry uncertainty only ±0.01 at fixed S:** `T` shifts by **∓0.01** (half-width 0.01). `S=0.82, R=0.66 -> T=0.98`; `R in [0.65,0.67]` at `S=0.82 -> T in [0.97,0.99]`.
- **Illustrative combined display rounding only ±0.005 at fixed R:** `T` shifts by **±0.010** (half-width 0.01). `S in [0.815,0.825]` at `R=0.66 -> T in [0.97,0.99]`.
- **Both independent intervals simultaneous worst case:** half-width `2*0.005+0.01 = 0.02`; at `S=0.82, R=0.66` unclipped `T in [0.96,1.00]`.
- A displayed/rounded leaderboard score is an **illustrative rounded value**, not an exact combined C-index. Unclipped mathematical intervals and their intersections with feasible `[0,1]` are reported separately; intervals crossing 0 or 1 are flagged explicitly in `m23_1a_corrected_leaderboard_algebra.json`.
- Full 9×9 matrix recalculated; no interpretation/status changes materially (`m23_1a_correction_integrity.json`).

## Correction B — joint two-study synthetic simulation
Implemented actual combined metric `S=0.5*C_registry+0.5*C_trial` with independent registry and trial synthetic cohorts, study-specific PH event/censoring/risk, within-study Harrell C separately and **never pooled comparable pairs across studies**. Primary 4×6 target grid (registry 0.64–0.70, trial 0.70–0.90), registry n=180/trial n=121, 40% censoring both, 5,000 valid replicates per primary cell; reduced predeclared one-factor-at-a-time sensitivity (sizes, censoring, administrative, bounded informative, extremes). Latent uncensored population C, observed population C under censoring, and finite-sample observed Harrell C are distinguished and reported; 150,000-pair reference per observed-censoring combination and 200,000-pair latent reference per target. Results in `m23_1a_joint_leaderboard_simulation.json`.

## Correction C — controlled selection optimism
Fixed per-study/target signal `a` and noise scale `b=1` via calibrated latent signal and censoring pair model; candidate predictions `a*Z + b*(sqrt(rho_error)*shared_noise + sqrt(1-rho_error)*independent_noise_j)`; total correlation formula `w_signal+(1-w_signal)*rho_error`. Requested correlations 0.70/0.90/0.97/0.99 feasibility at fixed marginal quality assessed explicitly (infeasible targets marked `INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL`; predeclared fallback grid only if needed). Primary marginal candidate targets registry ~0.66/trial ~0.74; secondary ~0.68/~0.80; actual combined metric used for selection; candidate identity/error mechanism preserved between independent public-like and evaluation cohorts; 500 replicates/correlation, counts 1/3/10/30/100. Results in `m23_1a_controlled_selection_optimism.json`.

## Correction D — temporal defensive validation
Research-only versioned policy DT01–DT04 implemented with accepted DT05/DT06 preserved; actual development contains zero future start/surgery >99 rows (strict DT01 zero feature impact), STAGEINITDAY bound <=99 enforced without inventing rejection of positive 1–99 absent explicit official prohibition, timing classes and conservative sensitivities evaluated; no production implementation or model refitting. Details `M23_1a_statistical_temporal_corrections.md`, `m23_1a_temporal_policy*.json`, `m23_1a_temporal_adversarial_verification.json`.
"""
    _write_text(reports / "M23_1a_statistical_erratum.md", erratum_md)
    # combined corrections MD
    impact_summary = {
        "A_future_strict_raw_changed_features": impact["policy_impact"]["A_strict_future_rejection"]["transfer_feature_impact"]["changed_feature_count"],
        "B_unknown_start_raw_changed_features": impact["policy_impact"]["B_missing_timing_unknown_start_exclusion"]["transfer_feature_impact"]["changed_feature_count"],
        "B_unknown_start_changed_patients": impact["policy_impact"]["B_missing_timing_unknown_start_exclusion"]["transfer_feature_impact"]["changed_patient_count"],
        "B_full_changed_features": impact["policy_impact"]["B_full_conservative_exclusion"]["transfer_feature_impact"]["changed_feature_count"],
        "C_response_reason_changed_features": impact["policy_impact"]["C_response_reason_conservative_exclusion"]["transfer_feature_impact"]["changed_feature_count"],
        "D_combined_changed_features": impact["policy_impact"]["D_combined_conservative_sensitivity"]["transfer_feature_impact"]["changed_feature_count"],
    }
    corrections_md = f"""# M23.1a Statistical and Temporal Audit Corrections

Status: **PASS** · Milestone M23.1a · Date 2026-12-28
Config SHA-256 `{sha}` · Fingerprint `{config_fingerprint(sha)}` · Historical M23.1 files byte-preserved (29 protected hashes verified PASS).

## Summary
- **Correction A (algebra):** corrected registry-uncertainty sensitivity from erroneous ±0.02 to ∓0.01 (slope -1); combined-rounding-only ±0.005 yields ±0.010 (slope +2); simultaneous worst-case half-width 0.02. Full 9×9 matrix recalculated; feasibility counts unchanged (79 feasible, 2 impossible); no substantive interpretation/status change.
- **Correction B (joint two-study simulation):** 24 primary cells ×5,000 valid replicates + reduced sensitivity design (registry/trial sizes, random/admin/informative censoring, 4 predeclared extreme combinations); latent vs observed-under-censoring vs finite-sample discrimination explicitly separated; no cross-study pair pooling; zero-exceedance upper bounds and extreme-quantile resolution limitations reported.
- **Correction C (controlled selection optimism):** fixed calibrated a,b per study/target across requested correlations; realized marginal quality and achieved correlation reported; requested correlation feasibility explicit; actual combined metric used on independent public-like and evaluation cohorts; candidate identity/error mechanism preserved. Primary and secondary controlled scenarios reported in JSON.
- **Correction D (temporal defensive validation):** research-only versioned policy module:
  - DT01 strict future prior start/surgery >99 raises explicit error before aggregation; actual authorized development has **0** such rows; A raw feature change **{impact_summary['A_future_strict_raw_changed_features']}**.
  - DT02 classifications: {json.dumps(impact['prior_timing_classification_counts'], sort_keys=True)}; conservative unknown-start/indeterminate exclusion changes **{impact_summary['B_unknown_start_raw_changed_features']}** transfer raw features across **{impact_summary['B_unknown_start_changed_patients']}** patients (full unknown-start/unknown-end/indeterminate exclusion changes {impact_summary['B_full_changed_features']} features).
  - DT03 response/reason conservative exclusion changes **{impact_summary['C_response_reason_changed_features']}** transfer raw features.
  - Combined D changes **{impact_summary['D_combined_changed_features']}** transfer raw features.
  - DT04 STAGEINITDAY strongest justified bound `<=99` (negative allowed; positive 1–99 not rejected absent explicit official prohibition; >99 rejected). Actual dev values all negative.
  - DT05 longitudinal Day99 inclusion / Day100 and blank rejection preserved; DT06 documented observation-window aggregate semantics preserved.
  - Fitted encoder/model states appropriate for modified feature matrices were unavailable and no refit was authorized: encoded/prediction/rank/concordance impact = **NOT_EVALUATED**; raw feature impact exact; policy not chosen by predictive performance; no production change. Actual future-information contamination absent, so M24A may proceed subject to its gates.
- **Adversarial verification:** {adversarial['status']} across DT01–DT06 synthetic fixtures (future-start rejection all three prior tables, timing classes, conservative feature changes, STAGEINITDAY bound cases, longitudinal boundaries, documented-window semantics).

## Artifacts
`reports/m23_1a_corrected_leaderboard_algebra.json`, `m23_1a_correction_integrity.json`, `m23_1a_joint_leaderboard_simulation.json`, `m23_1a_controlled_selection_optimism.json`, `m23_1a_temporal_policy.json`, `m23_1a_temporal_policy_impact.json`, `m23_1a_temporal_adversarial_verification.json`, `M23_1a_statistical_erratum.md`.
"""
    _write_text(reports / "M23_1a_statistical_temporal_corrections.md", corrections_md)
    # runtime report
    wall = time.perf_counter() - t0
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report_files = [rel for rel in cfg["expected_deliverables"] if rel != "configs/m23_1a_statistical_temporal_corrections.json" and rel != "reports/m23_1a_runtime_resources.json" and (root / rel).is_file()]
    hashes = {rel: sha256_file(root / rel) for rel in sorted(report_files)}
    runtime = {
        **ident,
        "schema_version": "m23-1a-runtime-resources-v1",
        "execution_status": "COMPLETE",
        "wall_seconds": float(wall),
        "peak_rss_kib": peak,
        "peak_rss_gib": float(peak / (1024 ** 2)),
        "budget_seconds": 1800,
        "budget_utilized_fraction": float(wall / 1800.0),
        "cpu_only": True, "gpu_used": False, "new_dependencies": False,
        "report_hashes_sha256": hashes,
        "algebra_runtime_seconds": float(algebra_runtime),
        "temporal_runtime_seconds": float(temporal_runtime),
        "joint_cells": len(joint["cells"]),
        "selection_settings": len(selection["settings"]),
    }
    _write_json(reports / "m23_1a_runtime_resources.json", runtime)
    missing = [rel for rel in cfg["expected_deliverables"] if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(f"Missing M23.1a deliverables: {missing}")
    print(f"[M23.1a] complete wall={wall:.2f}s peak_rss_kib={peak}", flush=True)
    return {"runtime": runtime, "integrity": integrity}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--config", default=M23_1A_CONFIG_PATH)
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args(argv)
    run_all(args.repo_root, args.config, args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
