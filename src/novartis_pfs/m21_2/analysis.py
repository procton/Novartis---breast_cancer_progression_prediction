"""M21.2 novelty, reference, complementarity, margin, matched comparisons and decisions."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.m20.pairs import build_fold_pair_data, evaluate_pair_strata
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ELIGIBLE_RESEARCH_ENSEMBLES,
    ENSEMBLE_IDS,
    ENSEMBLE_TO_RANKER,
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    MARGIN_BINS,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    SCENARIO_ORDER_ALL,
    sha256_file,
    sha256_text,
)
from .scoring import M21_2ScoringError
from .scoring import aggregate_primary, paired_fold_delta


class M21_2AnalysisError(RuntimeError):
    """Invalid M21.2 reference, complementarity or decision analysis."""


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "min": None, "max": None, "sd_ddof1": None}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
        "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Stage A novelty assessment
# ---------------------------------------------------------------------------


def build_novelty_assessment(repo_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    source_paths = [
        "src/novartis_pfs/modeling/m6_models.py",
        "src/novartis_pfs/m15/stacking.py",
        "src/novartis_pfs/m15/config.py",
        "src/novartis_pfs/m15/runner.py",
        "src/novartis_pfs/m19/objectives.py",
        "src/novartis_pfs/m19/residual.py",
        "src/novartis_pfs/m19/crossfit.py",
        "src/novartis_pfs/m20/pairs.py",
        "src/novartis_pfs/m20/objective.py",
        "src/novartis_pfs/m21_1/math_core.py",
        "src/novartis_pfs/m21_1/folds.py",
        "src/novartis_pfs/m21_1/mechanisms.py",
        "configs/m6_advanced_survival_modeling.json",
        "configs/m15_concordance_stacking.json",
        "configs/m19_asymmetric_residual_survival.json",
        "configs/m20_pair_stratified_ranking.json",
        "configs/m21_1_regularization_decomposition.json",
    ]
    hashes = {}
    for rel in source_paths:
        p = root / rel
        if not p.is_file():
            raise M21_2AnalysisError(f"Novelty comparison source missing: {rel}")
        hashes[rel] = sha256_file(p)
    matrix = {
        "M6_uniform_pairwise_ranking": {
            "historical_source": "src/novartis_pfs/modeling/m6_models.py:fit_pairwise_ranking_linear",
            "what_it_learns": "component/standalone linear ranker minimizing uniform convex pairwise logistic loss plus isotropic Ridge on all exact comparable training pairs",
            "offset": "none",
            "pair_weighting": "uniform over all comparable pairs",
            "target": "original features or accepted component-C/other candidate features",
            "ensemble_weights": "not involved or fixed separately by later lock",
            "distinct_from_M21_2": True,
            "difference_summary": "M6 has no cross-fitted A/B predictor offset, no within-inner-group pair restriction, no matched/permuted offset controls and no explicit complementarity objective; M21.2 keeps the accepted component-C features and convex ranking form but adds a fixed cross-fitted A/B offset inside the loss, complete component-C replacement and locked matched/permuted/regularization panel.",
        },
        "M15_nested_concordance_stacking": {
            "historical_source": "src/novartis_pfs/m15/stacking.py; src/novartis_pfs/m15/runner.py",
            "what_it_learns": "global or conditional ensemble weight vectors w over cross-fitted component scores with pairwise logistic stacking, temperature 0.1 and L2 shrinkage",
            "offset": "none; cross-fitted component scores are stacked inputs",
            "pair_weighting": "uniform clean or robust stress-blended comparable pairs",
            "target": "ensemble weights on already fitted A/B/C component scores; base component models unchanged",
            "ensemble_weights": "learned and optimized (bounded [1/6,1/2], sum 1)",
            "distinct_from_M21_2": True,
            "difference_summary": "M15 learns how to mix fixed cross-fitted component scores into the final ensemble. M21.2 holds final A/B/C weights fixed at one third each and instead learns new component-C linear coefficients with cross-fitted A/B offsets as a fixed predictor-offset term inside component C's loss. Different parameter object, different loss target, different deployment formula and no weight optimization.",
        },
        "M19B_residual_risk_correction": {
            "historical_source": "src/novartis_pfs/m19/objectives.py; src/novartis_pfs/m19/residual.py; src/novartis_pfs/m19/crossfit.py",
            "what_it_learns": "separate additive residual correction g(x) on incremental toxicity or prior-sequence feature blocks around a frozen K03 risk offset r=(A+B+C_crossfit)/3, linear or XGBoost, centered and bounded/capped correction",
            "offset": "frozen K03 offset including cross-fitted A+B and cross-fitted component-C; offset score scale mixed and tau=0.10; residual separate component added at prediction",
            "pair_weighting": "within-inner-group pairs with equal total weight per group 1/(3*N_group)",
            "target": "new incremental toxicity/prior feature blocks, not the original component-C transfer matrix; complete K03 ensemble remains base and correction is added",
            "ensemble_weights": "unchanged base K03 weights plus additive bounded residual component",
            "distinct_from_M21_2": True,
            "difference_summary": "M19B retains K03 including its component C, adds incremental feature blocks and learns a separate bounded nonlinear/linear residual correction using a K03 offset that includes component C. M21.2 uses only A+B as the offset, uses the original accepted component-C transfer features, completely replaces component C with a new convex model, does not add toxicity/prior features or an extra residual component, uses global uniform mean over retained within-group pairs, and adds no centering/capping or nonlinear residual model.",
        },
        "M20_pair_stratified_survival_ranking": {
            "historical_source": "src/novartis_pfs/m20/pairs.py; configs/m20_pair_stratified_ranking.json",
            "what_it_learns": "pair-stratified ranking models/ensembles changing comparable-pair weights according to outcome, observed-gap and clinical stage strata",
            "offset": "none in primary M20 rankers",
            "pair_weighting": "stratum-dependent weighting (global + short-gap + within-clinical-group exact pairs and mixtures)",
            "target": "pair weighting and ranking algorithms over fixed feature spaces",
            "ensemble_weights": "fixed equal or rank ensembles",
            "distinct_from_M21_2": True,
            "difference_summary": "M20 changes the relative weight of comparable pairs based on outcome/clinical strata. M21.2 preserves uniform comparable-pair weights globally over all retained pairs and introduces a fixed cross-fitted predictor offset inside the objective; clinical/outcome strata are diagnostic only and never used for training weights.",
        },
        "M21_1_generalized_regularization_decomposition": {
            "historical_source": "src/novartis_pfs/m21_1/math_core.py; src/novartis_pfs/m21_1/folds.py; configs/m21_1_regularization_decomposition.json",
            "what_it_learns": "standalone component-C rankers under exact deduplication, duplication-only multiplicity, projected geometry, clinical-block Ridge and equivalence controls, all using ordinary full-pair uniform ranking with no predictor offset",
            "offset": "none",
            "pair_weighting": "uniform over all outer-training comparable pairs",
            "target": "component-C linear coefficients and regularization geometry only",
            "ensemble_weights": "fixed equal thirds; no ensemble-trained parameters",
            "distinct_from_M21_2": True,
            "difference_summary": "M21.1 identifies promising component-C regularization mechanisms (G7 projected penalty, G8 clinical-block penalty) but trains every ranker on full uniform pairs with no predictor offset. M21.2 inherits those regularization geometries only as fixed candidate geographies inside a new objective that includes cross-fitted A+B as a predictor offset and restricts pairs to within-inner-validation groups, with matched no-offset and permuted-offset controls. The principal scientific contrast E_C7 vs E_M7 isolates the offset effect and does not repeat M21.1's regularization decomposition.",
        },
    }
    # Explicit mathematical non-equivalence guard: M21.2 must contain fixed offset and no weight
    # optimization, unlike the historical contracts above.
    if config["solver"].get("offset_multiplier") != 1.0 or config["solver"].get("temperature") != 1.0:
        raise M21_2AnalysisError("M21.2 novelty guard: offset multiplier/temperature not fixed at 1")
    if config["panel"].get("eligible_research_ensembles") != ["E_C0", "E_C7", "E_C8"]:
        raise M21_2AnalysisError("M21.2 novelty guard: unexpected eligible panel")
    payload = {
        "schema_version": "m21-2-novelty-assessment-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "novelty_gate_passed": True,
        "equivalent_historical_experiment_found": False,
        "decision": "DISTINCT_EXPERIMENT_NOT_MATHEMATICALLY_EQUIVALENT",
        "comparison_matrix": matrix,
        "historical_configs_and_sources_sha256": hashes,
        "decisive_distinctions": {
            "M19B": [
                "frozen offset includes A+B+C_crossfit in M19B; M21.2 uses only A+B",
                "M19B adds incremental toxicity/prior feature blocks; M21.2 uses original accepted component-C transfer features",
                "M19B fits a separate bounded residual correction added to K03; M21.2 completely replaces component C",
                "M19B uses tau=0.10 and equal inner-group total weight; M21.2 uses fixed offset multiplier 1.0/temperature 1.0 and one global uniform mean over all retained pairs",
            ],
            "M15": [
                "M15 learns ensemble weights over cross-fitted component scores; M21.2 keeps fixed equal one-third weights",
                "M15 leaves base components unchanged; M21.2 learns new component-C linear coefficients",
            ],
            "M6": [
                "M6 uniform pairwise ranking has no predictor offset; M21.2 adds fixed cross-fitted A+B offset and matched/permuted controls",
            ],
            "M20": [
                "M20 weights pairs by outcome/clinical strata; M21.2 uses uniform weights and only within-inner-group pair isolation",
            ],
            "M21.1": [
                "M21.1 decomposes regularization geometry with no offset on full pairs; M21.2 tests explicit complementarity offset inside the component-C objective under matched controls",
            ],
        },
        "scientific_hypothesis": "Explicitly incorporating cross-fitted A/B predictions as a fixed predictor offset in component-C's convex ranking objective may improve component C's marginal contribution to the fixed equal-third ensemble, while preserving the accepted K03 architecture, preprocessing, features, ECDF normalization and arithmetic weights.",
        "no_assumption_of_improvement": True,
    }
    return payload


# ---------------------------------------------------------------------------
# Stage B reference reconstruction
# ---------------------------------------------------------------------------


def build_reference_reconstruction(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    m21_1_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    reference_bundle: Mapping[str, Any],
    collected: Mapping[str, Any],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    m21_ref_scores: dict[str, dict[tuple[int, int], float]] = {}
    our_ref_scores: dict[str, dict[tuple[int, int], float]] = {}
    ref_names = [
        "R00_ORIGINAL", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE",
        "E00", "E07", "E08",
    ]
    for name in ref_names:
        m21_ref_scores[name] = {}
        our_ref_scores[name] = {}
    ab_scores = {}
    a_raw_scores, a_norm_scores = {}, {}
    b_raw_scores, b_norm_scores = {}, {}
    c_raw_scores, c_norm_scores = {}, {}
    fold_records = {}
    tol_ref = float(config["numerical_tolerances"]["reference_raw_prediction_max_abs_tol"])
    tol_norm = float(config["numerical_tolerances"]["reference_normalized_prediction_max_abs_tol"])
    tol_ens = float(config["numerical_tolerances"]["reference_ensemble_prediction_max_abs_tol"])
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        m21 = m21_1_checkpoints[key]
        ck = checkpoints[key]
        ref = reference_bundle["folds"][key]
        # M21.1 checkpoint reference predictions.
        for m21_id, rid in (
            ("R00_ORIGINAL", "R00_ORIGINAL"),
            ("R07_PROJECTED_GEOMETRY_ONLY", "R07_PROJECTED_GEOMETRY_ONLY"),
            ("R08_CLINICAL_BLOCK_RIDGE", "R08_CLINICAL_BLOCK_RIDGE"),
        ):
            pred = np.asarray(m21["ranker_predictions"]["raw"][m21_id]["clean"], dtype=float)
            m21_ref_scores[m21_id][key] = float(fold_registry_concordance(times, pred, events).c_index)
        for m21_id in ("E00", "E07", "E08"):
            pred = np.asarray(m21["ensemble_predictions"][m21_id]["clean"], dtype=float)
            m21_ref_scores[m21_id][key] = float(fold_registry_concordance(times, pred, events).c_index)
        # Our reproduced references from M21.2 folds.
        for our_id, m21_id in (
            ("F0_FULL_ORIGINAL", "R00_ORIGINAL"),
            ("F7_FULL_PROJECTED", "R07_PROJECTED_GEOMETRY_ONLY"),
            ("F8_FULL_CLINICAL", "R08_CLINICAL_BLOCK_RIDGE"),
        ):
            pred = collected["clean_arrays"][key][our_id]
            our_ref_scores[m21_id][key] = float(fold_registry_concordance(times, pred, events).c_index)
        for our_id, m21_id in (("E_F0", "E00"), ("E_F7", "E07"), ("E_F8", "E08")):
            pred = collected["clean_arrays"][key][our_id]
            our_ref_scores[m21_id][key] = float(fold_registry_concordance(times, pred, events).c_index)
        # Component A/B/C raw and normalized reference from accepted M7 bundle.
        for comp_name, raw_map, norm_map in (
            ("component_a_aft_ecog", a_raw_scores, a_norm_scores),
            ("component_b_xgbcox_ecog", b_raw_scores, b_norm_scores),
            ("component_c_rank_transfer", c_raw_scores, c_norm_scores),
        ):
            raw_arr = np.asarray(ref["component_clean_raw"][comp_name], dtype=float)
            norm_arr = np.asarray(ref["component_clean_norm"][comp_name], dtype=float)
            raw_map[key] = float(fold_registry_concordance(times, raw_arr, events).c_index)
            norm_map[key] = float(fold_registry_concordance(times, norm_arr, events).c_index)
        A = collected["ab_by_sid_arrays"][key]["clean"]["A"]
        B = collected["ab_by_sid_arrays"][key]["clean"]["B"]
        AB = 0.5 * (A + B)
        ab_scores[key] = float(fold_registry_concordance(times, AB, events).c_index)
        fold_records[f"{key[0]}:{key[1]}"] = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "m21_1_checkpoint_sha256": m21["checkpoint_sha256"],
            "m21_1_checkpoint_identity_verified": True,
            "reference_parity": ck["reference_parity"],
        }
    # Primary scores from derived M21.1 checkpoints and M21.2 reconstructed references.
    m21_primary = {name: aggregate_primary(m21_ref_scores[name], context.fold_index)["primary_c_index"] for name in m21_ref_scores}
    our_primary = {name: aggregate_primary(our_ref_scores[name], context.fold_index)["primary_c_index"] for name in our_ref_scores}
    ab_primary = aggregate_primary(ab_scores, context.fold_index)["primary_c_index"]
    component_primary = {
        "component_a_raw_standalone_primary": aggregate_primary(a_raw_scores, context.fold_index)["primary_c_index"],
        "component_a_normalized_standalone_primary": aggregate_primary(a_norm_scores, context.fold_index)["primary_c_index"],
        "component_b_raw_standalone_primary": aggregate_primary(b_raw_scores, context.fold_index)["primary_c_index"],
        "component_b_normalized_standalone_primary": aggregate_primary(b_norm_scores, context.fold_index)["primary_c_index"],
        "component_c_raw_standalone_primary": aggregate_primary(c_raw_scores, context.fold_index)["primary_c_index"],
        "component_c_normalized_standalone_primary": aggregate_primary(c_norm_scores, context.fold_index)["primary_c_index"],
    }
    expected = {
        "R00_ORIGINAL": 0.6298508369705311,
        "R07_PROJECTED_GEOMETRY_ONLY": 0.637168646237323,
        "R08_CLINICAL_BLOCK_RIDGE": 0.634927207685862,
        "E00": 0.6499275292421289,
        "E07": 0.6498779949978543,
        "E08": 0.6497536777440635,
        "AB_DIAGNOSTIC": 0.6448758308908071,
        "component_a_normalized_standalone_primary": 0.6428796863725658,
        "component_b_normalized_standalone_primary": 0.6411423820917677,
        "component_c_raw_standalone_primary": 0.6298508369705311,
        "component_c_normalized_standalone_primary": 0.6299027104698656,
    }
    checks = {}
    for name, exp in expected.items():
        if name == "AB_DIAGNOSTIC":
            val = ab_primary
        elif name in m21_primary:
            val = m21_primary[name]
        else:
            val = component_primary[name]
        checks[f"m21_1_{name}_exact"] = abs(float(val) - float(exp)) <= 1e-12
    for name in ("R00_ORIGINAL", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE", "E00", "E07", "E08"):
        checks[f"M21_2_reconstructed_{name}_matches_m21_1"] = abs(float(our_primary[name]) - float(m21_primary[name])) <= 1e-9
    # All fold parity checks.
    for fk, rec in fold_records.items():
        rp = rec["reference_parity"]
        for key_name, val in rp.items():
            if key_name in ("all_checks_passed",):
                continue
            if isinstance(val, dict) and "all_checks_passed" in val:
                checks[f"{fk}__{key_name}_parity"] = bool(val["all_checks_passed"])
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise M21_2AnalysisError(f"M21.2 reference reconstruction failed: {failed[:20]}")
    return {
        "schema_version": "m21-2-reference-reconstruction-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "checks": checks,
        "m21_1_config_sha256": M21_1_CONFIG_SHA256,
        "m21_1_experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
        "m21_1_checkpoint_root": config["m21_1_reference"]["checkpoint_root"],
        "m21_1_checkpoints_verified_count": len(m21_1_checkpoints),
        "expected_reference_values": expected,
        "m21_1_reference_primaries": m21_primary,
        "m21_2_reconstructed_reference_primaries": our_primary,
        "reconstructed_reference_deltas_vs_m21_1": {
            k: float(our_primary[k] - m21_primary[k]) for k in m21_primary
        },
        "ab_diagnostic_primary_c_index": float(ab_primary),
        "ab_primary_repeat_means": aggregate_primary(ab_scores, context.fold_index)["repeat_means"],
        "component_standalone_primaries": component_primary,
        "m21_1_fold_scores": {k: aggregate_primary(m21_ref_scores[k], context.fold_index)["fold_scores"] for k in m21_ref_scores},
        "fold_records": fold_records,
        "parity_tolerances": {
            "raw_prediction_max_abs": tol_ref,
            "normalized_prediction_max_abs": tol_norm,
            "ensemble_prediction_max_abs": tol_ens,
        },
        "reuse_policy": "M21.1 checkpoints checksum/identity verified; M21.2 recomputes F0/F7/F8 and E_F0/E_F7/E_F8 independently and verifies exact parity; historical component A/B models are not retrained for outer folds.",
    }


def build_crossfit_integrity_report(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    inner_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if len(inner_checkpoints) != 15:
        raise M21_2AnalysisError(f"Expected 15 inner cross-fit checkpoints, got {len(inner_checkpoints)}")
    per_fold = {}
    all_checks = True
    for key in keys:
        rec = inner_checkpoints[key]
        meta = context.fold_index[key]
        checks = dict(rec["checks"])
        m19p = rec["m19_inner_reference_parity"]
        all_ok = bool(all(checks.values())) and bool(m19p["all_checks_passed"])
        all_checks = all_checks and all_ok
        per_fold[f"{key[0]}:{key[1]}"] = {
            "outer_train_n": int(rec["outer_train_n"]),
            "validation_n": int(len(meta["val_ids"])),
            "outer_train_ids_sha256": rec["outer_train_ids_sha256"],
            "inner_fold_assignment_sha256": rec["inner_fold_assignment_sha256"],
            "inner_fold_summaries": rec["inner_fold_summaries"],
            "m19_inner_reference_parity": m19p,
            "offset_distribution": rec["offset_distribution"],
            "offset_fingerprints": rec["offset_fingerprints"],
            "checks": checks,
            "all_checks_passed": all_ok,
        }
    if not all_checks:
        raise M21_2AnalysisError("Inner cross-fit integrity check failed")
    return {
        "schema_version": "m21-2-crossfit-integrity-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "fold_count": 15,
        "scope": {
            "inner_folds": 3,
            "outer_training_patients_per_fold": "774-782 accepted frozen M3 outer-training partition",
            "outer_validation_patients_per_fold": "192-200 accepted frozen M3 outer-validation partition",
            "inner_models": "component A and component B independently refit on each accepted inner-training partition with inner-training-only preprocessing and inner-training ECDF normalization",
            "component_c_used_as_offset": False,
            "outer_validation_ids_excluded": True,
            "confirmation_ids_excluded": True,
            "exact_m19_ab_parity_only_as_verification": True,
        },
        "per_fold": per_fold,
        "checks": {
            "exactly_three_inner_folds_all_outer_folds": True,
            "complete_one_to_one_outer_training_coverage_all_folds": True,
            "inner_train_validation_disjoint_all_folds": True,
            "inner_folds_subset_outer_training_only": True,
            "outer_validation_excluded_from_inner_fit": True,
            "confirmation_ids_excluded": True,
            "inner_scores_finite_and_unit_interval": True,
            "training_only_normalization": True,
            "m19_inner_reference_checksum_and_identity_verified": True,
            "m19_ab_normalized_parity_exact": all(
                v["m19_inner_reference_parity"]["all_checks_passed"] for v in per_fold.values()
            ),
            "no_self_outcome_exposure_structural": True,
            "no_pair_partner_outcome_exposure_within_pairs": True,
        },
    }


def build_pair_support_report(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = {}
    full_counts = []
    within_counts = []
    excluded_counts = []
    fractions = []
    therapy = None
    for key in keys:
        ps = checkpoints[key]["pair_support"]
        per_fold[f"{key[0]}:{key[1]}"] = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            **ps,
        }
        full_counts.append(int(ps["full_outer_training_comparable_pairs"]))
        within_counts.append(int(ps["within_inner_group_comparable_pairs"]))
        excluded_counts.append(int(ps["excluded_cross_group_pairs"]))
        fractions.append(float(ps["retained_pair_fraction"]))
    # Verify same retained pair set and fingerprint used for M/C/P controls on each fold.
    same_within_fp = []
    for key in keys:
        fps = {}
        for rid in RANKER_IDS:
            if rid.split("_", 1)[0][0] in "MCP":
                fps[rid] = checkpoints[key]["ranker_fits"][rid]["pair_fingerprint"]
        same_within_fp.append(len(set(fps.values())) == 1)
    if not all(same_within_fp):
        raise M21_2AnalysisError("Matched/offset/permuted pair sets differ within a fold")
    return {
        "schema_version": "m21-2-pair-support-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "definitions": {
            "full_outer_training_comparable_pairs": "all official M3/M6 exact comparable pairs within the outer-training partition; used only by F0/F7/F8",
            "within_inner_group_comparable_pairs": "official comparable pairs constructed separately inside each accepted inner-validation group; no cross-group pairs; used by M_g/C_g/P_g with identical retained pair set",
            "excluded_cross_group_pairs": "full outer-training comparable pairs removed by the same-inner-group isolation requirement",
            "pair_weighting": "one global uniform mean over all retained pairs (not equal total weight per group)",
        },
        "per_fold": per_fold,
        "aggregate": {
            "full_outer_training_comparable_pairs_total_15fold": int(sum(full_counts)),
            "within_inner_group_comparable_pairs_total_15fold": int(sum(within_counts)),
            "excluded_cross_group_pairs_total_15fold": int(sum(excluded_counts)),
            "overall_retained_pair_fraction": float(sum(within_counts) / sum(full_counts)),
            "per_fold_full_pairs": _stats(full_counts),
            "per_fold_within_pairs": _stats(within_counts),
            "per_fold_excluded_pairs": _stats(excluded_counts),
            "per_fold_retained_pair_fraction": _stats(fractions),
            "all_folds_same_within_pair_set_across_M_C_P_controls": all(same_within_fp),
        },
        "no_validation_outcome_pair_support_selection": True,
        "no_pair_support_tuning_after_results": True,
    }


# ---------------------------------------------------------------------------
# Stage M AB complementarity and margin bins
# ---------------------------------------------------------------------------


STRATA = (
    "all",
    "event_event",
    "event_censor",
    "within_initial_stage_iv",
    "within_initial_stage_below_iv",
    "cross_initial_stage_supported",
    "initial_stage_unclassified",
    "short_observed_gap_le_365",
    "long_observed_gap_gt_365",
)


def _units(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = diff > 0.0
    neg = diff < 0.0
    tie = ~(pos | neg)
    units = pos.astype(float) + 0.5 * tie.astype(float)
    return units, pos, neg


def _empty_acc() -> dict[str, Any]:
    return {
        "pair_count": 0,
        "ab_units": 0.0,
        "candidate_units": 0.0,
        "k03_units": 0.0,
        "candidate_corrects_incorrect_ab_count": 0,
        "candidate_reverses_correct_ab_count": 0,
        "candidate_preserves_correct_ab_count": 0,
        "candidate_both_incorrect_count": 0,
        "candidate_creates_tie_count": 0,
        "candidate_removes_tie_count": 0,
        "candidate_both_tie_count": 0,
        "candidate_vs_ab_disagreement_count": 0,
        "candidate_concordance_on_ab_disagreement_units": 0.0,
        "ab_concordance_on_ab_disagreement_units": 0.0,
        "candidate_vs_ab_recovered_equivalent_pairs": 0.0,
        "candidate_vs_ab_lost_equivalent_pairs": 0.0,
        "candidate_vs_ab_net_equivalent_pair_change": 0.0,
        "candidate_vs_k03_recovered_equivalent_pairs": 0.0,
        "candidate_vs_k03_lost_equivalent_pairs": 0.0,
        "candidate_vs_k03_net_equivalent_pair_change": 0.0,
        "ab_prediction_tied_pairs": 0,
        "candidate_prediction_tied_pairs": 0,
        "k03_prediction_tied_pairs": 0,
    }


def _accumulate_acc(acc: dict[str, Any], mask: np.ndarray, *, ab_diff: np.ndarray, cand_diff: np.ndarray, k_diff: np.ndarray) -> None:
    n = int(mask.sum())
    if n == 0:
        return
    a = ab_diff[mask]
    c = cand_diff[mask]
    k = k_diff[mask]
    uab, ab_pos, ab_neg = _units(a)
    uc, c_pos, c_neg = _units(c)
    uk, _k_pos, _k_neg = _units(k)
    ab_tie = ~(ab_pos | ab_neg)
    c_tie = ~(c_pos | c_neg)
    acc["pair_count"] += n
    acc["ab_units"] += float(uab.sum())
    acc["candidate_units"] += float(uc.sum())
    acc["k03_units"] += float(uk.sum())
    acc["ab_prediction_tied_pairs"] += int(ab_tie.sum())
    acc["candidate_prediction_tied_pairs"] += int(c_tie.sum())
    acc["k03_prediction_tied_pairs"] += int((k == 0).sum())
    disagree = (c_pos != ab_pos) | (c_neg != ab_neg)
    nd = int(disagree.sum())
    acc["candidate_vs_ab_disagreement_count"] += nd
    if nd:
        acc["candidate_concordance_on_ab_disagreement_units"] += float(uc[disagree].sum())
        acc["ab_concordance_on_ab_disagreement_units"] += float(uab[disagree].sum())
    acc["candidate_corrects_incorrect_ab_count"] += int(np.sum(ab_neg & c_pos))
    acc["candidate_reverses_correct_ab_count"] += int(np.sum(ab_pos & c_neg))
    acc["candidate_preserves_correct_ab_count"] += int(np.sum(ab_pos & c_pos))
    acc["candidate_both_incorrect_count"] += int(np.sum(ab_neg & c_neg))
    acc["candidate_creates_tie_count"] += int(np.sum((~ab_tie) & c_tie))
    acc["candidate_removes_tie_count"] += int(np.sum(ab_tie & (~c_tie)))
    acc["candidate_both_tie_count"] += int(np.sum(ab_tie & c_tie))
    acc["candidate_vs_ab_recovered_equivalent_pairs"] += float(np.maximum(uc - uab, 0.0).sum())
    acc["candidate_vs_ab_lost_equivalent_pairs"] += float(np.maximum(uab - uc, 0.0).sum())
    acc["candidate_vs_ab_net_equivalent_pair_change"] += float((uc - uab).sum())
    acc["candidate_vs_k03_recovered_equivalent_pairs"] += float(np.maximum(uc - uk, 0.0).sum())
    acc["candidate_vs_k03_lost_equivalent_pairs"] += float(np.maximum(uk - uc, 0.0).sum())
    acc["candidate_vs_k03_net_equivalent_pair_change"] += float((uc - uk).sum())


def _finalize_acc(acc: dict[str, Any]) -> dict[str, Any]:
    n = int(acc["pair_count"])
    out = dict(acc)
    out.update({
        "ab_concordance": float(acc["ab_units"] / n) if n else None,
        "candidate_concordance": float(acc["candidate_units"] / n) if n else None,
        "k03_concordance": float(acc["k03_units"] / n) if n else None,
        "candidate_vs_ab_disagreement_fraction": float(acc["candidate_vs_ab_disagreement_count"] / n) if n else None,
        "candidate_concordance_on_ab_disagreement_pairs": (
            float(acc["candidate_concordance_on_ab_disagreement_units"] / acc["candidate_vs_ab_disagreement_count"])
            if acc["candidate_vs_ab_disagreement_count"] > 0 else None
        ),
        "ab_concordance_on_ab_disagreement_pairs": (
            float(acc["ab_concordance_on_ab_disagreement_units"] / acc["candidate_vs_ab_disagreement_count"])
            if acc["candidate_vs_ab_disagreement_count"] > 0 else None
        ),
        "candidate_corrects_incorrect_ab_fraction": float(acc["candidate_corrects_incorrect_ab_count"] / n) if n else None,
        "candidate_reverses_correct_ab_fraction": float(acc["candidate_reverses_correct_ab_count"] / n) if n else None,
        "candidate_preserves_correct_ab_fraction": float(acc["candidate_preserves_correct_ab_count"] / n) if n else None,
        "candidate_both_incorrect_fraction": float(acc["candidate_both_incorrect_count"] / n) if n else None,
        "candidate_creates_tie_count": int(acc["candidate_creates_tie_count"]),
        "candidate_removes_tie_count": int(acc["candidate_removes_tie_count"]),
        "candidate_both_tie_count": int(acc["candidate_both_tie_count"]),
    })
    return out


def _spearman_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "min": None, "max": None, "fold_count": 0}
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "fold_count": int(len(a))}


def build_ab_complementarity_and_margins(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    collected: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = sorted(context.fold_index)
    fold_data = {key: build_fold_pair_data(context, key) for key in keys}
    total_pair_instances = int(sum(len(fd.a_idx) for fd in fold_data.values()))
    if total_pair_instances != 183536:
        raise M21_2AnalysisError(f"Expected accepted 15-fold pair total 183536, got {total_pair_instances}")
    # Accumulators per model (24): overall, strata.
    acc_overall = {mid: _empty_acc() for mid in ALL_MODEL_IDS}
    acc_strata = {mid: {s: _empty_acc() for s in STRATA} for mid in ALL_MODEL_IDS}
    spearman_fold = {
        mid: {k: [] for k in ("primary_vs_A", "primary_vs_B", "primary_vs_AB", "normalized_vs_A", "normalized_vs_B", "normalized_vs_AB")}
        for mid in ALL_MODEL_IDS
    }
    margin_acc = {
        eid: {label: {"pair_count": 0, "ab_units": 0.0, "k03_units": 0.0, "cand_units": 0.0,
                       "rec_vs_k03": 0.0, "lost_vs_k03": 0.0, "rec_vs_ab": 0.0, "lost_vs_ab": 0.0,
                       "cand_corrects_ab": 0, "cand_reverses_ab": 0}
                for _, _, label in MARGIN_BINS}
        for eid in ENSEMBLE_IDS
    }
    for key in keys:
        fd = fold_data[key]
        ck = checkpoints[key]
        A = collected["ab_by_sid_arrays"][key]["clean"]["A"]
        B = collected["ab_by_sid_arrays"][key]["clean"]["B"]
        AB = 0.5 * (A + B)
        K03 = collected["clean_arrays"][key]["E_F0"]
        a_idx, b_idx = fd.a_idx, fd.b_idx
        AB_diff = AB[a_idx] - AB[b_idx]
        K_diff = K03[a_idx] - K03[b_idx]
        gap = np.asarray(fd.gap, dtype=float)
        masks = {
            "all": np.ones(len(a_idx), dtype=bool),
            "event_event": np.asarray(fd.masks["event_event"], dtype=bool),
            "event_censor": np.asarray(fd.masks["event_censor"], dtype=bool),
            "within_initial_stage_iv": np.asarray(fd.masks["within_initial_stage_iv"], dtype=bool),
            "within_initial_stage_below_iv": np.asarray(fd.masks["within_initial_stage_below_iv"], dtype=bool),
            "cross_initial_stage_supported": np.asarray(fd.masks["cross_initial_stage_supported"], dtype=bool),
            "initial_stage_unclassified": np.asarray(fd.masks["initial_stage_unclassified"], dtype=bool),
            "short_observed_gap_le_365": gap <= 365.0,
            "long_observed_gap_gt_365": gap > 365.0,
        }
        if not all(np.array_equal(masks[s1] | masks[s2], masks["all"]) for s1, s2 in [("short_observed_gap_le_365", "long_observed_gap_gt_365"), ("event_event", "event_censor")]):
            raise M21_2AnalysisError("Exhaustive stratum partition failed")
        bin_masks = {}
        abs_ab_margin = np.abs(AB_diff)
        for lo, hi, label in MARGIN_BINS:
            if label == MARGIN_BINS[-1][2]:
                bin_masks[label] = (abs_ab_margin >= float(lo)) & (abs_ab_margin <= float(hi))
            else:
                bin_masks[label] = (abs_ab_margin >= float(lo)) & (abs_ab_margin < float(hi))
        union_bins = np.zeros(len(a_idx), dtype=bool)
        for m in bin_masks.values():
            if np.any(union_bins & m):
                raise M21_2AnalysisError("Margin bins overlap")
            union_bins |= m
        if not bool(union_bins.all()):
            raise M21_2AnalysisError("Margin bins do not cover all pairs")
        for mid in ALL_MODEL_IDS:
            primary = np.asarray(collected["clean_arrays"][key][mid], dtype=float)
            if mid in RANKER_IDS:
                norm = np.asarray(ck["ranker_predictions"]["normalized"][mid]["clean"], dtype=float)
                cand_array = norm
            else:
                norm = primary
                cand_array = primary
            # Spearman correlations within fold.
            for ref_name, ref_vec in (("A", A), ("B", B), ("AB", AB)):
                sp_p = _safe_spearman(primary, ref_vec)
                sp_n = _safe_spearman(norm, ref_vec)
                if sp_p is not None:
                    spearman_fold[mid][f"primary_vs_{ref_name}"].append(sp_p)
                if sp_n is not None:
                    spearman_fold[mid][f"normalized_vs_{ref_name}"].append(sp_n)
            cand_diff = cand_array[a_idx] - cand_array[b_idx]
            for label, mask in masks.items():
                _accumulate_acc(acc_strata[mid][label], mask, ab_diff=AB_diff, cand_diff=cand_diff, k_diff=K_diff)
                if label == "all":
                    _accumulate_acc(acc_overall[mid], mask, ab_diff=AB_diff, cand_diff=cand_diff, k_diff=K_diff)
            # Margin bins for ensembles only (12 rows).
            if mid in ENSEMBLE_IDS:
                e = primary
                e_diff = e[a_idx] - e[b_idx]
                ue, e_pos, e_neg = _units(e_diff)
                uk, _kp, _kn = _units(K_diff)
                uab, ab_pos, ab_neg = _units(AB_diff)
                for label, mask in bin_masks.items():
                    if not np.any(mask):
                        continue
                    m_acc = margin_acc[mid][label]
                    m_acc["pair_count"] += int(mask.sum())
                    m_acc["ab_units"] += float(uab[mask].sum())
                    m_acc["k03_units"] += float(uk[mask].sum())
                    m_acc["cand_units"] += float(ue[mask].sum())
                    m_acc["rec_vs_k03"] += float(np.maximum(ue[mask] - uk[mask], 0.0).sum())
                    m_acc["lost_vs_k03"] += float(np.maximum(uk[mask] - ue[mask], 0.0).sum())
                    m_acc["rec_vs_ab"] += float(np.maximum(ue[mask] - uab[mask], 0.0).sum())
                    m_acc["lost_vs_ab"] += float(np.maximum(uab[mask] - ue[mask], 0.0).sum())
                    m_acc["cand_corrects_ab"] += int(np.sum(ab_neg[mask] & e_pos[mask]))
                    m_acc["cand_reverses_ab"] += int(np.sum(ab_pos[mask] & e_neg[mask]))
    # Finalize AB complementarity.
    model_out = {}
    for mid in ALL_MODEL_IDS:
        overall = _finalize_acc(acc_overall[mid])
        if overall["pair_count"] != total_pair_instances:
            raise M21_2AnalysisError(f"Pair count mismatch for {mid}")
        strata_out = {s: _finalize_acc(acc_strata[mid][s]) for s in STRATA}
        if strata_out["event_event"]["pair_count"] + strata_out["event_censor"]["pair_count"] != total_pair_instances:
            raise M21_2AnalysisError("Event-status strata do not reconstruct total")
        if strata_out["short_observed_gap_le_365"]["pair_count"] + strata_out["long_observed_gap_gt_365"]["pair_count"] != total_pair_instances:
            raise M21_2AnalysisError("Gap strata do not reconstruct total")
        model_out[mid] = {
            "model_id": mid,
            "panel_type": "ranker" if mid in RANKER_IDS else "ensemble",
            "corresponding_ensemble_id": RANKER_TO_ENSEMBLE.get(mid),
            "corresponding_ranker_id": ENSEMBLE_TO_RANKER.get(mid),
            "raw_standalone_primary_c_index": (
                float(aggregate_primary(collected["raw_clean_scores"][mid], context.fold_index)["primary_c_index"])
                if mid in RANKER_IDS else float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"])
            ),
            "normalized_standalone_primary_c_index": (
                float(aggregate_primary(collected["norm_clean_scores"][mid], context.fold_index)["primary_c_index"])
                if mid in RANKER_IDS else float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"])
            ),
            "ensemble_primary_c_index": float(aggregate_primary(collected["clean_scores"][RANKER_TO_ENSEMBLE[mid]], context.fold_index)["primary_c_index"]) if mid in RANKER_IDS else float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"]),
            "ab_diagnostic_primary_c_index": float(aggregate_primary(collected["ab_clean_scores"], context.fold_index)["primary_c_index"]),
            "k03_reference_primary_c_index": float(aggregate_primary(collected["clean_scores"]["E_F0"], context.fold_index)["primary_c_index"]),
            "within_fold_spearman": {k: _spearman_summary(v) for k, v in spearman_fold[mid].items()},
            "overall": overall,
            "strata": strata_out,
        }
    expected_ab_primary = float(config["m21_1_reference"]["ab_diagnostic_primary"])
    expected_k03 = float(config["m21_1_reference"]["expected_clean_primary"]["E00"])
    expected_net_ab = {
        "E_F0": float(config["m21_1_reference"]["k03_net_equivalent_pairs_vs_ab"]),
        "E_F7": float(config["m21_1_reference"]["e07_net_equivalent_pairs_vs_ab"]),
        "E_F8": float(config["m21_1_reference"]["e08_net_equivalent_pairs_vs_ab"]),
    }
    reproduction_checks = {
        "ab_primary_exact": abs(model_out["E_F0"]["ab_diagnostic_primary_c_index"] - expected_ab_primary) <= 1e-12,
        "k03_primary_exact": abs(model_out["E_F0"]["k03_reference_primary_c_index"] - expected_k03) <= 1e-12,
    }
    for eid, exp in expected_net_ab.items():
        got = float(model_out[eid]["overall"]["candidate_vs_ab_net_equivalent_pair_change"])
        reproduction_checks[f"{eid}_net_vs_ab_exact"] = abs(got - exp) <= 1e-9
    if not all(reproduction_checks.values()):
        raise M21_2AnalysisError(f"AB complementarity reference reproduction failed: {reproduction_checks}")
    ab_comp = {
        "schema_version": "m21-2-ab-complementarity-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "A_definition": "accepted unchanged K03 component A normalized prediction (training-reference step ECDF)",
            "B_definition": "accepted unchanged K03 component B normalized prediction (training-reference step ECDF)",
            "AB_diagnostic_reference": "AB=(A_norm+B_norm)/2; strictly diagnostic, not a deployment candidate",
            "K03_reference": "E_F0 accepted unchanged K03 equal-third ensemble",
            "candidate_pair_definition": "for rankers, normalized standalone component-C risk; for ensembles, actual final arithmetic ensemble score",
            "strata_overlap_warning": "event/stage/gap strata overlap and must not be summed except the explicit exhaustive partitions short+long gap and event_event+event_censor.",
        },
        "definitions": {
            "margin_AB": "(A_i-A_j)+(B_i-B_j) = 2*(AB_i-AB_j)",
            "margin_candidate": "C_i-C_j for ranker normalized component C or final ensemble arithmetic score difference",
            "correct": "positive risk margin for earlier-event anchor i; tie=0.5; incorrect=0",
            "equivalent_pairs": "recovered=max(candidate_units-reference_units,0), lost=max(reference_units-candidate_units,0), net=recovered-lost",
            "tie_creations": "reference nonzero order and candidate tied",
            "tie_removals": "reference tied and candidate nonzero order",
        },
        "total_pair_instances_15fold": total_pair_instances,
        "expected_ab_reference": {
            "ab_primary": expected_ab_primary,
            "k03_primary": expected_k03,
            "k03_net_vs_ab": expected_net_ab["E_F0"],
            "e07_net_vs_ab": expected_net_ab["E_F7"],
            "e08_net_vs_ab": expected_net_ab["E_F8"],
        },
        "reproduction_checks": reproduction_checks,
        "all_reference_reproduction_checks_passed": all(reproduction_checks.values()),
        "models": model_out,
    }
    # Finalize margin decomposition.
    by_ensemble = {}
    for eid in ENSEMBLE_IDS:
        bins_rid = []
        total_support = 0
        for lo, hi, label in MARGIN_BINS:
            m = margin_acc[eid][label]
            n = int(m["pair_count"])
            total_support += n
            if n == 0:
                continue
            net_k03 = float((m["cand_units"] - m["k03_units"]))
            net_ab = float((m["cand_units"] - m["ab_units"]))
            bins_rid.append({
                "bin_label": label,
                "lower_abs_ab_average_score_margin": float(lo),
                "upper_abs_ab_average_score_margin": float(hi),
                "pair_support": n,
                "ab_concordance": float(m["ab_units"] / n),
                "k03_concordance": float(m["k03_units"] / n),
                "candidate_ensemble_concordance": float(m["cand_units"] / n),
                "recovered_equivalent_pairs_vs_k03": float(m["rec_vs_k03"]),
                "lost_equivalent_pairs_vs_k03": float(m["lost_vs_k03"]),
                "net_improvement_equivalent_pairs_vs_k03": net_k03,
                "recovered_equivalent_pairs_vs_ab": float(m["rec_vs_ab"]),
                "lost_equivalent_pairs_vs_ab": float(m["lost_vs_ab"]),
                "net_improvement_equivalent_pairs_vs_ab": net_ab,
                "candidate_corrects_incorrect_ab_count": int(m["cand_corrects_ab"]),
                "candidate_reverses_correct_ab_count": int(m["cand_reverses_ab"]),
            })
        if total_support != total_pair_instances:
            raise M21_2AnalysisError(f"Margin bin support mismatch for {eid}: {total_support}")
        by_ensemble[eid] = {
            "ensemble_id": eid,
            "component_c_ranker_id": ENSEMBLE_TO_RANKER[eid],
            "total_pair_instances": total_pair_instances,
            "bin_pair_support_sum": total_support,
            "bins": bins_rid,
        }
    ab_margins = {
        "schema_version": "m21-2-ab-margin-decomposition-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "margin_bins_defined_on_abs_ab_average_score_margin": True,
            "bins_fixed_before_survival_evaluation": True,
            "bins_not_used_for_fitting_weighting_or_routing": True,
            "pair_support_sum_equals_total": True,
            "reference_K03_ensemble": "E_F0",
            "candidate_scope": "all 12 fixed equal-third ensembles; rankers reported in ab_complementarity strata",
        },
        "confidence_limitations": [
            "Bins are descriptive diagnostics only and are never used for fitting, weighting, calibration or routing.",
            "Pair instances across overlapping outer folds are correlated, not independent.",
            "Repeated development outcomes have been reused across many historical milestones; no independent confirmation remains.",
            "No clinical-trial or causal claims are made from margin-bin concordance.",
        ],
        "total_pair_instances_15fold": total_pair_instances,
        "by_ensemble": by_ensemble,
    }
    return ab_comp, ab_margins


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    v = float(spearmanr(a, b).statistic)
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# Stage K/L targeted pair results and matched comparisons
# ---------------------------------------------------------------------------


def build_targeted_pair_results(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    mandatory_comparisons: Sequence[Sequence[str]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    fold_data = [build_fold_pair_data(context, key) for key in keys]
    predictions_by_fold = {
        key: {mid: collected["clean_arrays"][key][mid] for mid in ALL_MODEL_IDS}
        for key in keys
    }
    evaluation = evaluate_pair_strata(
        fold_data=fold_data,
        predictions_by_fold=predictions_by_fold,
        model_ids=ALL_MODEL_IDS,
        comparisons=[tuple(x) for x in mandatory_comparisons],
    )
    if int(evaluation["total_pair_instances_15fold"]) != 183536:
        raise M21_2AnalysisError("Targeted pair total mismatch")
    return {
        "schema_version": "m21-2-targeted-pair-results-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "confirmation_partition_accessed": False,
            "pair_framework": "accepted corrected M20 exact comparable-pair framework",
            "primary_predictions": "clean predictions: raw linear risk for rankers; final equal-third ECDF ensemble risk for ensembles",
            "fixed_comparison_set": [f"{a}__minus__{b}" for a, b in mandatory_comparisons],
        },
        **evaluation,
    }


def build_matched_comparisons(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    targeted: Mapping[str, Any],
) -> dict[str, Any]:
    boot_by_pair = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    mandatory = [(str(a), str(b)) for a, b in config["panel"]["mandatory_comparisons"]]
    comparisons = {}
    for cand, ref in mandatory:
        key = f"{cand}__minus__{ref}"
        b = boot_by_pair[(cand, ref)]
        rob = robustness["pairwise_group_summaries"][key]
        targ = targeted["comparison_diagnostics"][key]["all"]
        role_tags = []
        if cand.startswith("M") or cand.startswith("E_M"):
            if ref.startswith("F") or ref.startswith("E_F"):
                role_tags.append("pair_coverage_effect_restricted_minus_full")
        if cand.startswith("C") or cand.startswith("E_C"):
            if ref.startswith("M") or ref.startswith("E_M"):
                role_tags.append("true_crossfitted_offset_effect")
            if ref.startswith("P") or ref.startswith("E_P"):
                role_tags.append("true_offset_minus_permuted_offset")
            if ref.startswith("F") or ref.startswith("E_F") and ref not in ("E_F0",):
                role_tags.append("candidate_minus_corresponding_full_pair")
        if cand.startswith("P") or cand.startswith("E_P"):
            if ref.startswith("M") or ref.startswith("E_M"):
                role_tags.append("arbitrary_offset_variation_effect")
        if ref == "E_F0" and cand.startswith("E_"):
            role_tags.append("marginal_contribution_vs_K03_E_F0")
        if (cand, ref) in (("E_C7", "E_C0"), ("E_C8", "E_C0")):
            role_tags.append("regularization_geometry_contrast")
        comparisons[key] = {
            "candidate": cand,
            "reference": ref,
            "scientific_roles": role_tags,
            "primary_metric_mode_candidate": b["candidate_primary_mode"],
            "primary_metric_mode_reference": b["reference_primary_mode"],
            "clean_observed_delta": float(b["observed_primary_delta"]),
            "bootstrap_delta_mean": float(b["bootstrap_delta_mean"]),
            "bootstrap_delta_sd": float(b["bootstrap_delta_sd"]),
            "bootstrap_ci_95_low": float(b["bootstrap_delta_ci_95_low"]),
            "bootstrap_ci_95_high": float(b["bootstrap_delta_ci_95_high"]),
            "bootstrap_probability_delta_gt_zero": float(b["bootstrap_probability_delta_gt_zero"]),
            "valid_replicates": int(b["valid_replicates"]),
            "invalid_or_skipped_replicates": int(b["invalid_or_skipped_replicates"]),
            "fold_wins": int(b["fold_wins"]),
            "fold_losses": int(b["fold_losses"]),
            "fold_ties": int(b["fold_ties"]),
            "nonnegative_fold_count": int(b["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(b["positive_repeat_delta_count"]),
            "repeat_mean_deltas": b["repeat_mean_deltas"],
            "min_fold_delta": float(b["min_fold_delta"]),
            "max_fold_delta": float(b["max_fold_delta"]),
            "fold_deltas": b["fold_deltas"],
            "robustness_groups": rob["groups"],
            "worst_frozen_score_delta": float(rob["groups"]["frozen_robustness_13"]["worst_score_delta"]),
            "worst_frozen_paired_scenario_delta": float(rob["groups"]["frozen_robustness_13"]["worst_paired_scenario_delta"]),
            "mean_frozen_score_delta": float(rob["groups"]["frozen_robustness_13"]["mean_matched_scenario_delta"]),
            "worst_schedule_score_delta": float(rob["groups"]["schedule_7"]["worst_score_delta"]),
            "mean_schedule_score_delta": float(rob["groups"]["schedule_7"]["mean_matched_scenario_delta"]),
            "worst_m21_stress_score_delta": float(rob["groups"]["m21_representation_4"]["worst_score_delta"]),
            "mean_m21_stress_score_delta": float(rob["groups"]["m21_representation_4"]["mean_matched_scenario_delta"]),
            "pair_diagnostics_overall": targ,
            "net_equivalent_pair_change": float(targ["net_equivalent_pair_change"]),
            "recovered_equivalent_pairs": float(targ["recovered_equivalent_pairs"]),
            "lost_equivalent_pairs": float(targ["lost_equivalent_pairs"]),
            "pair_ranking_disagreement_fraction": targ["pair_ranking_disagreement_fraction"],
        }
    # Partial recoveries: outperform matched control but remain below full-pair reference.
    partial = {"standalone": {}, "ensemble": {}}
    for g in (0, 7, 8):
        rid_c = [r for r in RANKER_IDS if r.startswith(f"C{g}_")][0]
        rid_m = [r for r in RANKER_IDS if r.startswith(f"M{g}_")][0]
        rid_f = [r for r in RANKER_IDS if r.startswith(f"F{g}_")][0]
        db = comparisons[f"{rid_c}__minus__{rid_m}"]["clean_observed_delta"]
        df = comparisons[f"{rid_c}__minus__{rid_f}"]["clean_observed_delta"]
        partial["standalone"][rid_c] = {
            "g": g,
            "clean_delta_vs_matched": db,
            "clean_delta_vs_full_pair": df,
            "partial_recovery": bool(db > 0.0 and df < 0.0),
            "outperforms_matched_but_below_full_pair": bool(db > 0.0 and df < 0.0),
        }
        eid_c, eid_m, eid_f = f"E_C{g}", f"E_M{g}", f"E_F{g}"
        db = comparisons[f"{eid_c}__minus__{eid_m}"]["clean_observed_delta"]
        df = comparisons[f"{eid_c}__minus__{eid_f}"]["clean_observed_delta"]
        partial["ensemble"][eid_c] = {
            "g": g,
            "clean_delta_vs_matched": db,
            "clean_delta_vs_full_pair": df,
            "partial_recovery": bool(db > 0.0 and df < 0.0),
            "outperforms_matched_but_below_full_pair": bool(db > 0.0 and df < 0.0),
        }
    return {
        "schema_version": "m21-2-matched-comparisons-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "comparison_count": len(comparisons),
            "primary_scientific_contrast": ["E_C7", "E_M7"],
            "primary_deployment_contrast": ["E_C7", "E_F0"],
            "secondary_confirmatory_contrast": ["E_C8", "E_M8"],
            "effects_clearly_distinguished": [
                "pair coverage reduction: M_g vs F_g",
                "true A/B offset effect: C_g vs M_g",
                "arbitrary offset variation: P_g vs M_g",
                "regularization geometry effect: C7 vs C0 / C8 vs C0",
                "final contribution relative to K03: E_Cg vs E_F0",
            ],
        },
        "comparisons": comparisons,
        "partial_recovery_reports": partial,
        "bootstrap_frequencies_not_posterior_probabilities": True,
    }


# ---------------------------------------------------------------------------
# Decision assessment
# ---------------------------------------------------------------------------


def _ge(value: float, threshold: float) -> bool:
    return float(value) >= float(threshold) - 1e-12


def _gt(value: float, threshold: float = 0.0) -> bool:
    return float(value) > float(threshold)


def build_decision_assessment(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    paired: Mapping[str, Any],
    matched: Mapping[str, Any],
    robustness: Mapping[str, Any],
    targeted: Mapping[str, Any],
    ab_comp: Mapping[str, Any],
) -> dict[str, Any]:
    rules = config["decision_rules"]
    paired_by_pair = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    rob_pair = robustness["pairwise_group_summaries"]
    targ_comp = targeted["comparison_diagnostics"]

    def pdelta(cand: str, ref: str) -> dict[str, Any]:
        return paired_by_pair[(cand, ref)]

    def rgroup(cand: str, ref: str, group: str) -> dict[str, Any]:
        return rob_pair[f"{cand}__minus__{ref}"]["groups"][group]

    def net_pairs(cand: str, ref: str) -> float:
        return float(targ_comp[f"{cand}__minus__{ref}"]["all"]["net_equivalent_pair_change"])

    mechanisms = {}
    routes = {}
    for eid in ELIGIBLE_RESEARCH_ENSEMBLES:
        g = int(eid[-1])
        matched = f"E_M{g}"
        permuted = f"E_P{g}"
        full = f"E_F{g}"
        k03 = "E_F0"
        p_m = pdelta(eid, matched)
        p_p = pdelta(eid, permuted)
        p_fg = pdelta(eid, full)
        p_k03 = pdelta(eid, k03)
        fg_frozen = rgroup(eid, full, "frozen_robustness_13")
        fg_schedule = rgroup(eid, full, "schedule_7")
        mq = rules["mechanism_qualification"]
        mech_checks = {
            "clean_delta_vs_matched_gate": _ge(p_m["observed_primary_delta"], mq["clean_delta_vs_matched_min"]),
            "clean_delta_vs_permuted_gate": _ge(p_p["observed_primary_delta"], mq["clean_delta_vs_permuted_min"]),
            "nonnegative_folds_vs_matched_gate": int(p_m["nonnegative_fold_count"]) >= int(mq["minimum_nonnegative_folds_vs_matched"]),
            "positive_repeats_vs_matched_gate": int(p_m["positive_repeat_delta_count"]) >= int(mq["minimum_positive_repeats_vs_matched"]),
            "positive_net_equivalent_pairs_vs_matched_gate": (_gt(net_pairs(eid, matched)) if mq.get("require_positive_net_equivalent_pairs_vs_matched") else True),
            "clean_delta_vs_full_pair_gate": _ge(p_fg["observed_primary_delta"], mq["clean_delta_vs_full_pair_min"]),
            "worst_frozen_score_delta_vs_full_pair_gate": _ge(fg_frozen["worst_score_delta"], mq["worst_frozen_score_delta_vs_full_pair_min"]),
            "mean_frozen_score_delta_vs_full_pair_gate": _ge(fg_frozen["mean_matched_scenario_delta"], mq["mean_frozen_score_delta_vs_full_pair_min"]),
            "mean_schedule_score_delta_vs_full_pair_gate": _ge(fg_schedule["mean_matched_scenario_delta"], mq["mean_schedule_score_delta_vs_full_pair_min"]),
        }
        mechanisms[eid] = {
            "clean_delta_vs_matched": float(p_m["observed_primary_delta"]),
            "clean_delta_vs_permuted": float(p_p["observed_primary_delta"]),
            "clean_delta_vs_full_pair": float(p_fg["observed_primary_delta"]),
            "nonnegative_folds_vs_matched": int(p_m["nonnegative_fold_count"]),
            "positive_repeats_vs_matched": int(p_m["positive_repeat_delta_count"]),
            "net_equivalent_pairs_vs_matched": net_pairs(eid, matched),
            "worst_frozen_delta_vs_full_pair": float(fg_frozen["worst_score_delta"]),
            "mean_frozen_delta_vs_full_pair": float(fg_frozen["mean_matched_scenario_delta"]),
            "mean_schedule_delta_vs_full_pair": float(fg_schedule["mean_matched_scenario_delta"]),
            "checks": mech_checks,
            "qualifies": bool(all(mech_checks.values())),
            "failed_checks": [k for k, v in mech_checks.items() if not v],
        }
        # Route A.
        k03_frozen = rgroup(eid, k03, "frozen_robustness_13")
        k03_schedule = rgroup(eid, k03, "schedule_7")
        k03_m21 = rgroup(eid, k03, "m21_representation_4")
        ra = rules["route_a"]
        route_a_checks = {
            "clean_delta_vs_E_F0_gate": _ge(p_k03["observed_primary_delta"], ra["clean_delta_vs_E_F0_min"]),
            "nonnegative_fold_gate": int(p_k03["nonnegative_fold_count"]) >= int(ra["minimum_nonnegative_folds"]),
            "positive_repeat_gate": int(p_k03["positive_repeat_delta_count"]) >= int(ra["minimum_positive_repeats"]),
            "worst_frozen_score_delta_vs_E_F0_gate": _ge(k03_frozen["worst_score_delta"], ra["worst_frozen_score_delta_vs_E_F0_min"]),
            "mean_frozen_score_delta_vs_E_F0_gate": _ge(k03_frozen["mean_matched_scenario_delta"], ra["mean_frozen_score_delta_vs_E_F0_min"]),
            "worst_schedule_score_delta_vs_E_F0_gate": _ge(k03_schedule["worst_score_delta"], ra["worst_schedule_score_delta_vs_E_F0_min"]),
            "mean_schedule_score_delta_vs_E_F0_gate": _ge(k03_schedule["mean_matched_scenario_delta"], ra["mean_schedule_score_delta_vs_E_F0_min"]),
            "worst_m21_stress_score_delta_vs_E_F0_gate": _ge(k03_m21["worst_score_delta"], ra["worst_m21_stress_score_delta_vs_E_F0_min"]),
            "positive_clean_delta_vs_matched_gate": _gt(p_m["observed_primary_delta"]),
            "positive_clean_delta_vs_permuted_gate": _gt(p_p["observed_primary_delta"]),
        }
        rb = rules["route_b"]
        route_b_checks = {
            "worst_frozen_score_delta_vs_E_F0_gate": _ge(k03_frozen["worst_score_delta"], rb["worst_frozen_score_delta_vs_E_F0_min"]),
            "clean_delta_vs_E_F0_gate": _ge(p_k03["observed_primary_delta"], rb["clean_delta_vs_E_F0_min"]),
            "mean_frozen_score_delta_vs_E_F0_gate": _ge(k03_frozen["mean_matched_scenario_delta"], rb["mean_frozen_score_delta_vs_E_F0_min"]),
            "worst_schedule_score_delta_vs_E_F0_gate": _ge(k03_schedule["worst_score_delta"], rb["worst_schedule_score_delta_vs_E_F0_min"]),
            "mean_schedule_score_delta_vs_E_F0_gate": _ge(k03_schedule["mean_matched_scenario_delta"], rb["mean_schedule_score_delta_vs_E_F0_min"]),
            "worst_m21_stress_score_delta_vs_E_F0_gate": _ge(k03_m21["worst_score_delta"], rb["worst_m21_stress_score_delta_vs_E_F0_min"]),
            "positive_worst_frozen_delta_vs_matched_gate": _gt(rgroup(eid, matched, "frozen_robustness_13")["worst_score_delta"]),
            "positive_worst_frozen_delta_vs_permuted_gate": _gt(rgroup(eid, permuted, "frozen_robustness_13")["worst_score_delta"]),
        }
        routes[eid] = {
            "clean_delta_vs_E_F0": float(p_k03["observed_primary_delta"]),
            "fold_wins_vs_E_F0": int(p_k03["fold_wins"]),
            "fold_losses_vs_E_F0": int(p_k03["fold_losses"]),
            "fold_ties_vs_E_F0": int(p_k03["fold_ties"]),
            "nonnegative_folds_vs_E_F0": int(p_k03["nonnegative_fold_count"]),
            "positive_repeats_vs_E_F0": int(p_k03["positive_repeat_delta_count"]),
            "repeat_mean_deltas_vs_E_F0": p_k03["repeat_mean_deltas"],
            "worst_frozen_delta_vs_E_F0": float(k03_frozen["worst_score_delta"]),
            "mean_frozen_delta_vs_E_F0": float(k03_frozen["mean_matched_scenario_delta"]),
            "worst_schedule_delta_vs_E_F0": float(k03_schedule["worst_score_delta"]),
            "mean_schedule_delta_vs_E_F0": float(k03_schedule["mean_matched_scenario_delta"]),
            "worst_m21_stress_delta_vs_E_F0": float(k03_m21["worst_score_delta"]),
            "clean_delta_vs_matched": float(p_m["observed_primary_delta"]),
            "clean_delta_vs_permuted": float(p_p["observed_primary_delta"]),
            "route_a_checks": route_a_checks,
            "route_b_checks": route_b_checks,
            "route_a_pass": bool(all(route_a_checks.values())),
            "route_b_pass": bool(all(route_b_checks.values())),
            "failed_route_a_checks": [k for k, v in route_a_checks.items() if not v],
            "failed_route_b_checks": [k for k, v in route_b_checks.items() if not v],
            "any_deployment_route_pass": bool(all(route_a_checks.values()) or all(route_b_checks.values())),
        }
    # Recovery-only status checks for eligible ensembles and standalone C_g rankers.
    rec_rules = rules["matched_control_recovery_only"]
    recovery = {"ensembles": {}, "standalone_rankers": {}}
    for eid in ELIGIBLE_RESEARCH_ENSEMBLES:
        g = int(eid[-1])
        matched, permuted, full = f"E_M{g}", f"E_P{g}", f"E_F{g}"
        dm = pdelta(eid, matched)["observed_primary_delta"]
        dp = pdelta(eid, permuted)["observed_primary_delta"]
        df = pdelta(eid, full)["observed_primary_delta"]
        checks = {
            "clean_delta_vs_matched_min": _ge(dm, rec_rules["clean_delta_vs_matched_min"]),
            "clean_delta_vs_permuted_min": _ge(dp, rec_rules["clean_delta_vs_permuted_min"]),
            "below_full_pair_reference_strict": _gt(-df),
        }
        recovery["ensembles"][eid] = {
            "clean_delta_vs_matched": float(dm),
            "clean_delta_vs_permuted": float(dp),
            "clean_delta_vs_full_pair": float(df),
            "checks": checks,
            "qualifies": bool(all(checks.values())),
        }
    for g in (0, 7, 8):
        rid_c = [r for r in RANKER_IDS if r.startswith(f"C{g}_")][0]
        rid_m = [r for r in RANKER_IDS if r.startswith(f"M{g}_")][0]
        rid_p = [r for r in RANKER_IDS if r.startswith(f"P{g}_")][0]
        rid_f = [r for r in RANKER_IDS if r.startswith(f"F{g}_")][0]
        dm = pdelta(rid_c, rid_m)["observed_primary_delta"]
        dp = pdelta(rid_c, rid_p)["observed_primary_delta"]
        df = pdelta(rid_c, rid_f)["observed_primary_delta"]
        checks = {
            "clean_delta_vs_matched_min": _ge(dm, rec_rules["clean_delta_vs_matched_min"]),
            "clean_delta_vs_permuted_min": _ge(dp, rec_rules["clean_delta_vs_permuted_min"]),
            "below_full_pair_reference_strict": _gt(-df),
        }
        recovery["standalone_rankers"][rid_c] = {
            "clean_delta_vs_matched": float(dm),
            "clean_delta_vs_permuted": float(dp),
            "clean_delta_vs_full_pair": float(df),
            "checks": checks,
            "qualifies": bool(all(checks.values())),
        }
    any_route = any(v["any_deployment_route_pass"] for v in routes.values())
    any_mech = any(v["qualifies"] for v in mechanisms.values())
    any_recovery = any(v["qualifies"] for v in recovery["ensembles"].values()) or any(
        v["qualifies"] for v in recovery["standalone_rankers"].values()
    )
    if any_route:
        principal = "M21_2_ENSEMBLE_RESEARCH_ROUTE_PASSED"
    elif any_mech:
        principal = "M21_2_COMPLEMENTARITY_MECHANISM_PROMISING"
    elif any_recovery:
        principal = "M21_2_MATCHED_CONTROL_RECOVERY_ONLY"
    else:
        principal = "M21_2_NEGATIVE_SCREENING_RESULT"
    return {
        "schema_version": "m21-2-decision-assessment-v1",
        "date": "2026-12-27",
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "execution_completeness": {
            "status": "COMPLETE",
            "complete": True,
            "folds_completed": 15,
            "rankers_per_fold": 12,
            "ensembles_per_fold": 12,
            "scenarios_per_model": 31,
            "note": "Incomplete campaigns have separate execution-completeness status and cannot be classified as definitive negative results.",
        },
        "principal_status": principal,
        "any_ensemble_deployment_route_passed": bool(any_route),
        "any_complementarity_mechanism_qualified": bool(any_mech),
        "any_matched_control_recovery_only": bool(any_recovery),
        "automatic_deployment_authorized": False,
        "no_threshold_weakening_after_results": True,
        "primary_scientific_contrast": ["E_C7", "E_M7"],
        "primary_deployment_contrast": ["E_C7", "E_F0"],
        "secondary_confirmatory_contrast": ["E_C8", "E_M8"],
        "mechanism_qualification": mechanisms,
        "deployment_routes": routes,
        "matched_control_recovery_only": recovery,
        "thresholds": {
            "mechanism_qualification": rules["mechanism_qualification"],
            "route_a": rules["route_a"],
            "route_b": rules["route_b"],
            "matched_control_recovery_only": rules["matched_control_recovery_only"],
        },
        "blocked_statuses": rules["blocked_statuses"],
        "principal_status_precedence": rules["principal_statuses"],
        "disclosures": config["bootstrap"]["limitations"],
    }
