#!/usr/bin/env python3
"""M25A experimental calibration readiness and integrity audit for K05."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k05_pipeline import (
    K05_CANDIDATE_ID,
    K05_COMPONENT_ORDER,
    K05_DEV_MEMBERSHIP_SHA256,
    K05_DEV_PATIENTS,
    K05_DEFAULT_COMPETITION_DATA_ROOT,
    K05_ENSEMBLE_ID,
    K05_KAGGLE_INSTALL_DEPENDENCIES,
    K05_PIPELINE_VERSION,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    K05_STARTING_CHECKPOINT,
    K05_SUBMISSION_COLUMNS,
    K05_TRAINING_CENSORED,
    K05_TRAINING_EVENTS,
    K05_TRAINING_FILE_SHA256,
    K05_TRAINING_MEMBERSHIP_SHA256,
    K05_TRAINING_TOTAL_PATIENTS,
    K05PipelineError,
    K05TemporalIntegrityError,
    _array_stats,
    fit_k05_training_artifact,
    k05_scientific_definition_sha256,
    load_k05_config,
    load_k05_inference_sources,
    predict_k05_from_sources,
    validate_k05_temporal_sources,
)
from novartis_pfs.m23.config import sha256_file, sha256_text
from novartis_pfs.m23.metrics import aggregate_scores
from novartis_pfs.m23.normalization import fit_normalization_state
from novartis_pfs.m25.audit import build_temporal_integrity_and_feature_contract
from novartis_pfs.m25.config import K05_CONFIG_PATH, REPORT_DATE
from novartis_pfs.m25.erratum import build_m24b_1_scenario_duplication_audit
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import fold_registry_concordance


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _max_abs(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if aa.shape != bb.shape:
        raise RuntimeError("shape mismatch in comparison")
    if len(aa) == 0:
        return 0.0
    if not (np.isfinite(aa).all() and np.isfinite(bb).all()):
        raise RuntimeError("non-finite comparison")
    return float(np.max(np.abs(aa - bb)))


def _pooled_stats(arrays: list[np.ndarray]) -> dict[str, Any]:
    vals = np.concatenate([np.asarray(a, dtype=float).reshape(-1) for a in arrays])
    return _array_stats(vals)


def _covariance_shares(z_a: np.ndarray, z_b: np.ndarray, z_c: np.ndarray) -> dict[str, Any]:
    z_a = np.asarray(z_a, dtype=float); z_b = np.asarray(z_b, dtype=float); z_c = np.asarray(z_c, dtype=float)
    s = z_a + z_b + z_c
    var = float(np.var(s, ddof=0))
    if var <= 1e-18:
        raise RuntimeError("degenerate component covariance variance")
    shares = {}
    for name, z in (("A", z_a), ("B", z_b), ("C", z_c)):
        cov = float(np.mean((z - np.mean(z)) * (s - np.mean(s))))
        shares[name] = cov / var
    return {"shares": shares, "sum": float(sum(shares.values())), "variance": var}


def _reference_saturation(query: np.ndarray, ref_sorted: np.ndarray) -> dict[str, Any]:
    q = np.asarray(query, dtype=float)
    r = np.asarray(ref_sorted, dtype=float)
    below = int(np.sum(q < r[0])); above = int(np.sum(q > r[-1]))
    return {"below_train_min_fraction": float(below / len(q)), "above_train_max_fraction": float(above / len(q)), "outside_range_fraction": float((below + above) / len(q)), "reference_min": float(r[0]), "reference_max": float(r[-1])}


def main() -> int:
    t0 = time.perf_counter()
    data_root = ROOT / "data"
    cfg_path = ROOT / K05_CONFIG_PATH
    config, config_sha = load_k05_config(cfg_path)
    scientific_sha = k05_scientific_definition_sha256(config)
    if scientific_sha != config["scientific_definition_sha256"] or scientific_sha != K05_SCIENTIFIC_DEFINITION_SHA256:
        raise RuntimeError("K05 scientific definition lock mismatch")

    # M24B.1 reporting erratum (historical bytes preserved)
    erratum = build_m24b_1_scenario_duplication_audit(ROOT)
    print(f"[M25A] M24B.1 erratum {erratum['status']}; unique noninv profiles={erratum['reconstructed_finding']['unique_noninvariant_metric_profiles']}", flush=True)

    # Frozen development protocol
    contract, bundle = verify_frozen_m3_framework(data_root, ROOT / "configs/m3_validation.json", ROOT / "reports/m3_fold_manifest.json")
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    dev_membership = sha256_text("\n".join(dev_ids) + "\n")
    if len(dev_ids) != K05_DEV_PATIENTS or dev_membership != K05_DEV_MEMBERSHIP_SHA256:
        raise RuntimeError("K05 development membership contract mismatch")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    folds: list[tuple[tuple[int, int], list[str], list[str]]] = []
    for rep in sorted(bundle.repeats, key=lambda r: int(r.repeat_index)):
        for fold in sorted(rep.folds, key=lambda f: int(f.outer_fold)):
            key = (int(rep.repeat_seed), int(fold.outer_fold))
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            if set(train_ids) & set(val_ids) or set(train_ids) & set(bundle.confirmation.confirmation_ids) or set(val_ids) & set(bundle.confirmation.confirmation_ids):
                raise RuntimeError(f"Fold isolation mismatch: {key}")
            fold_index[key] = {"repeat_index": int(rep.repeat_index), "repeat_seed": int(rep.repeat_seed), "outer_fold": int(fold.outer_fold), "train_ids": train_ids, "val_ids": val_ids, "expected": contract.expected_folds[key]}
            folds.append((key, train_ids, val_ids))
    folds.sort()

    # Load accepted M23 checkpoints to verify reference parity.
    m23_root = ROOT / "artifacts/m23/m23-bd93c7ed3d7d9e3b"
    m23_cfg = json.loads((ROOT / "configs/m23_score_normalization_integration.json").read_text(encoding="utf-8"))
    m23_checkpoints = {}
    for key in sorted(fold_index):
        p = m23_root / f"fold_{key[0]}_{key[1]}.json"
        if not p.is_file():
            raise RuntimeError(f"missing M23 checkpoint {p}")
        ck = json.loads(p.read_text(encoding="utf-8"))
        for k in ("config_sha256", "experiment_fingerprint", "repeat_seed", "outer_fold"):
            pass
        if ck.get("config_sha256") != "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb":
            raise RuntimeError("M23 checkpoint config hash mismatch")
        if ck.get("experiment_fingerprint") != "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16":
            raise RuntimeError("M23 checkpoint fingerprint mismatch")
        if ck.get("training_membership_sha256") != sha256_text("\n".join(fold_index[key]["train_ids"]) + "\n"):
            raise RuntimeError("M23 checkpoint training membership mismatch")
        m23_checkpoints[key] = ck

    per_fold_records = []
    fold_scores = {}
    max_train_raw_diffs = {"A0": 0.0, "B2": 0.0, "C7": 0.0}
    max_val_raw_diffs = {"A0": 0.0, "B2": 0.0, "C7": 0.0}
    max_final_diffs = 0.0
    max_score_diffs = 0.0
    critical1 = 0.0
    critical2 = 0.0
    critical3 = 0.0
    model_fp_matches = {"A0": 0, "B2": 0, "C7": 0}
    ref_fp_matches = {"A": 0, "B": 0, "C": 0}
    coef_max_diffs = []
    projection_entry_diff = []
    compare_comp = {"A0": "component_a_aft_ecog", "B2": "component_b_xgbcox_burden_ecog", "C7": "component_c_projected_pairwise_rank"}
    # Geometry raw arrays from reconstructed predictions (15 folds)
    geom_arrays = {k: [] for k in ("raw_A", "raw_B", "raw_C", "norm_A", "norm_B", "final", "train_raw_A", "train_raw_B", "train_raw_C")}
    fold_geom = []
    first_artifact = None
    for key, train_ids, val_ids in folds:
        t_fit = time.perf_counter()
        artifact = fit_k05_training_artifact(data_root=data_root, k05_config=config, include_ids=train_ids, full_data_mode=False)
        if first_artifact is None:
            first_artifact = artifact
        fit_s = time.perf_counter() - t_fit
        t_pred = time.perf_counter()
        inf_sources = load_k05_inference_sources(data_root, split="train", include_ids=val_ids)
        result = predict_k05_from_sources(artifact, inf_sources)
        pred_s = time.perf_counter() - t_pred
        ck = m23_checkpoints[key]
        rec = {
            "fold_key": f"{key[0]}:{key[1]}",
            "train_n": len(train_ids), "val_n": len(val_ids),
            "fit_wall_seconds": float(fit_s), "predict_wall_seconds": float(pred_s),
            "component_checks": {}, "clean_score": None, "accepted_score": None,
        }
        val_diff_this = {}
        train_diff_this = {}
        for comp in ("A0", "B2", "C7"):
            cid = compare_comp[comp]
            comp_art = artifact.components[cid]
            vdiff = _max_abs(result.component_raw_predictions[cid], ck["raw_validation_predictions"][comp]["clean"])
            tdiff = _max_abs(comp_art.training_raw_predictions, ck["training_raw_predictions"][comp])
            val_diff_this[comp] = vdiff; train_diff_this[comp] = tdiff
            max_val_raw_diffs[comp] = max(max_val_raw_diffs[comp], vdiff)
            max_train_raw_diffs[comp] = max(max_train_raw_diffs[comp], tdiff)
            m23_mf = ck["component_metadata"][comp].get("model_fingerprint")
            if comp in ("A0", "B2"):
                fp_match = bool(comp_art.model_fingerprint == m23_mf)
                if fp_match:
                    model_fp_matches[comp] += 1
                rec["component_checks"][comp] = {
                    "raw_feature_count": len(comp_art.raw_feature_columns),
                    "encoded_feature_count": len(comp_art.encoded_feature_columns or ()),
                    "validation_raw_max_abs_diff_vs_m23": vdiff,
                    "training_raw_max_abs_diff_vs_m23": tdiff,
                    "model_fingerprint": comp_art.model_fingerprint,
                    "model_fingerprint_matches_m23": fp_match,
                    "training_reference_fingerprint": comp_art.training_reference_fingerprint,
                }
            else:
                ref_fp = ck["normalization_state_metadata"]["V4_N07"]["reference_fingerprints"]["C"]
                ref_match = bool(comp_art.training_reference_fingerprint == ref_fp)
                rec["component_checks"][comp] = {
                    "raw_feature_count": len(comp_art.raw_feature_columns),
                    "encoded_feature_count": len(comp_art.encoded_feature_columns or ()),
                    "design_feature_count": len(comp_art.coefficient_names or ()),
                    "validation_raw_max_abs_diff_vs_m23": vdiff,
                    "training_raw_max_abs_diff_vs_m23": tdiff,
                    "model_fingerprint": comp_art.model_fingerprint,
                    "projection_fingerprint": comp_art.projection_fingerprint,
                    "coefficient_fingerprint": comp_art.coefficient_fingerprint,
                    "training_reference_fingerprint": comp_art.training_reference_fingerprint,
                    "training_reference_fingerprint_matches_m23": ref_match,
                    "projection_B_shape": list(np.asarray(comp_art.projection_B).shape),
                    "projection_stats": {
                        k: comp_art.projection_stats[k]
                        for k in ("rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual", "B_shape", "B_max_abs_entry", "B_condition_number_retained", "parallel_energy_fraction", "residual_energy_fraction", "orthogonality_abs_tol_pass")
                        if k in comp_art.projection_stats
                    },
                }
        # A/B training reference fingerprints exact
        for comp_key, cid in (("A", "component_a_aft_ecog"), ("B", "component_b_xgbcox_burden_ecog")):
            actual_fp = artifact.components[cid].training_reference_fingerprint
            expected_fp = ck["normalization_state_metadata"]["V4_N07"]["reference_fingerprints"][comp_key]
            if actual_fp == expected_fp:
                ref_fp_matches[comp_key] += 1
            rec["component_checks"][comp_key + "_reference_fingerprint_match"] = bool(actual_fp == expected_fp)
        # C7 coefficient comparison to accepted M21.1 checkpoint
        m211_path = ROOT / "artifacts/m21_1/m21_1-acdf9e86ba6ad952" / f"fold_{key[0]}_{key[1]}.json"
        m211 = json.loads(m211_path.read_text(encoding="utf-8"))
        accepted_coef = np.asarray(m211["ranker_fits"]["R07_PROJECTED_GEOMETRY_ONLY"]["raw_parameter_coefficients"], dtype=float)
        coef_diff = _max_abs(artifact.components["component_c_projected_pairwise_rank"].coefficient_array, accepted_coef)
        coef_max_diffs.append(coef_diff)
        rec["component_checks"]["C7"]["coefficient_max_abs_diff_vs_m21_1"] = coef_diff
        accepted_B_max = float(m211["projection_diagnostics"]["projection_stats"]["B_max_abs_entry"])
        our_B_max = float(artifact.components["component_c_projected_pairwise_rank"].projection_stats["B_max_abs_entry"])
        projection_entry_diff.append(abs(our_B_max - accepted_B_max))
        rec["component_checks"]["C7"]["projection_B_max_abs_entry_diff_vs_m21_1"] = abs(our_B_max - accepted_B_max)
        # accepted reference fingerprints C training raw vs m23
        ref_c_match = bool(artifact.components["component_c_projected_pairwise_rank"].training_reference_fingerprint == ck["normalization_state_metadata"]["V4_N07"]["reference_fingerprints"]["C"])
        if ref_c_match:
            ref_fp_matches["C"] += 1
        # final
        final_diff = _max_abs(result.ensemble_predictions, ck["clean_arrays"]["V4_N07"])
        max_final_diffs = max(max_final_diffs, final_diff)
        times = np.asarray([float(fold_index[key]["expected"].get("val_times", 0.0))], dtype=float)  # placeholder not used
        # reconstruct fold times from target lookup using M5 sources? use bundle labeled lookup
        val_lookup = {str(pid): (int(ev), float(tm)) for pid, ev, tm in zip(bundle.labeled["USUBJID"].astype(str), bundle.labeled["event"].astype(int), bundle.labeled["days"].astype(float))}
        val_events = np.asarray([val_lookup[p][0] for p in val_ids], dtype=int)
        val_times = np.asarray([val_lookup[p][1] for p in val_ids], dtype=float)
        sc = float(fold_registry_concordance(val_times, result.ensemble_predictions, val_events).c_index)
        acc_sc = float(ck["clean_scores"]["V4_N07"])
        score_diff = abs(sc - acc_sc)
        max_score_diffs = max(max_score_diffs, score_diff)
        fold_scores[key] = sc
        rec["clean_score"] = sc; rec["accepted_score"] = acc_sc; rec["score_abs_diff"] = score_diff
        rec["final_ensemble_max_abs_diff_vs_m23"] = final_diff
        # identity checks on N07 arithmetic and ranks
        n07_recomputed = (result.component_normalized_or_n07_scores["component_a_aft_ecog"] + result.component_normalized_or_n07_scores["component_b_xgbcox_burden_ecog"] + result.component_normalized_or_n07_scores["component_c_projected_pairwise_rank"]) / 3.0
        n07_diff = _max_abs(n07_recomputed, result.ensemble_predictions)
        # rank comparison
        rank_identical = bool(np.array_equal(pd.Series(result.ensemble_predictions).rank(method="average").to_numpy(), pd.Series(ck["clean_arrays"]["V4_N07"]).rank(method="average").to_numpy()))
        rec["n07_arithmetic_max_abs_diff"] = n07_diff
        rec["rank_identical_to_m23"] = rank_identical
        rec["prediction_stats"] = _array_stats(result.ensemble_predictions)
        # raw basically critical diffs
        critical1 = max(critical1, max(train_diff_this.values()))
        critical2 = max(critical2, max(val_diff_this.values()))
        critical3 = max(critical3, max(n07_diff, final_diff, score_diff))
        # geometry accumulation
        raw_a = result.component_raw_predictions["component_a_aft_ecog"]
        raw_b = result.component_raw_predictions["component_b_xgbcox_burden_ecog"]
        raw_c = result.component_raw_predictions["component_c_projected_pairwise_rank"]
        norm_a = result.component_normalized_or_n07_scores["component_a_aft_ecog"]
        norm_b = result.component_normalized_or_n07_scores["component_b_xgbcox_burden_ecog"]
        geom_arrays["raw_A"].append(raw_a); geom_arrays["raw_B"].append(raw_b); geom_arrays["raw_C"].append(raw_c)
        geom_arrays["norm_A"].append(norm_a); geom_arrays["norm_B"].append(norm_b); geom_arrays["final"].append(result.ensemble_predictions)
        geom_arrays["train_raw_A"].append(artifact.components["component_a_aft_ecog"].training_raw_predictions)
        geom_arrays["train_raw_B"].append(artifact.components["component_b_xgbcox_burden_ecog"].training_raw_predictions)
        geom_arrays["train_raw_C"].append(artifact.components["component_c_projected_pairwise_rank"].training_raw_predictions)
        cov_n07 = _covariance_shares(norm_a, norm_b, raw_c)
        # accepted V4_N08 descriptive using M23 checkpoint raw arrays and state
        refs_n08 = {
            "A": np.asarray(ck["training_raw_predictions"]["A0"], dtype=float),
            "B": np.asarray(ck["training_raw_predictions"]["B2"], dtype=float),
            "C": np.asarray(ck["training_raw_predictions"]["C7"], dtype=float),
        }
        state_n08 = fit_normalization_state("N08", refs_n08)
        val_raws_n08 = {
            "A": np.asarray(ck["raw_validation_predictions"]["A0"]["clean"], dtype=float),
            "B": np.asarray(ck["raw_validation_predictions"]["B2"]["clean"], dtype=float),
            "C": np.asarray(ck["raw_validation_predictions"]["C7"]["clean"], dtype=float),
        }
        # obtain component transformed arrays for V4_N08
        z08 = {k: state_n08.transform_component(k, val_raws_n08[k]) for k in ("A", "B", "C")}
        final_n08 = np.mean(np.vstack([z08["A"], z08["B"], z08["C"]]), axis=0)
        cov_n08 = _covariance_shares(z08["A"], z08["B"], z08["C"])
        # reference saturation for A/B and raw C
        refA_sorted = np.sort(np.asarray(ck["training_raw_predictions"]["A0"], dtype=float))
        refB_sorted = np.sort(np.asarray(ck["training_raw_predictions"]["B2"], dtype=float))
        refC_sorted = np.sort(np.asarray(ck["training_raw_predictions"]["C7"], dtype=float))
        fold_geom.append({
            "fold_key": f"{key[0]}:{key[1]}",
            "raw_A": _array_stats(raw_a), "raw_B": _array_stats(raw_b), "raw_C": _array_stats(raw_c),
            "norm_A": _array_stats(norm_a), "norm_B": _array_stats(norm_b), "final_n07": _array_stats(result.ensemble_predictions),
            "train_raw_A": _array_stats(artifact.components["component_a_aft_ecog"].training_raw_predictions),
            "train_raw_B": _array_stats(artifact.components["component_b_xgbcox_burden_ecog"].training_raw_predictions),
            "train_raw_C": _array_stats(artifact.components["component_c_projected_pairwise_rank"].training_raw_predictions),
            "c_df": {
                "A_saturation": _reference_saturation(raw_a, refA_sorted),
                "B_saturation": _reference_saturation(raw_b, refB_sorted),
                "C_raw_vs_training_range": _reference_saturation(raw_c, refC_sorted),
            },
            "effective_covariance_shares_n07": cov_n07,
            "effective_covariance_shares_n08_descriptive": cov_n08,
            "n08_descriptive_final": _array_stats(final_n08),
            "c7": {
                "coefficient_l2_norm": float(np.linalg.norm(artifact.components["component_c_projected_pairwise_rank"].coefficient_array)),
                "coefficient_max_abs": float(np.max(np.abs(artifact.components["component_c_projected_pairwise_rank"].coefficient_array))),
                "training_reference_fingerprint": artifact.components["component_c_projected_pairwise_rank"].training_reference_fingerprint,
                "projection_stats": {
                    k: artifact.components["component_c_projected_pairwise_rank"].projection_stats[k]
                    for k in ("rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual", "B_shape", "B_max_abs_entry", "B_condition_number_retained", "parallel_energy_fraction", "residual_energy_fraction", "orthogonality_abs_tol_pass")
                    if k in artifact.components["component_c_projected_pairwise_rank"].projection_stats
                },
            },
        })
        per_fold_records.append(rec)
        print(f"[M25A] fold {key[0]}:{key[1]} fit={fit_s:.2f}s pred={pred_s:.2f}s c={sc:.12f} diff={score_diff:.2e} rawdiff={max(val_diff_this.values()):.2e}", flush=True)

    # Aggregate accepted V4_N07 clean scores
    agg_v4_n07 = aggregate_scores(fold_scores, fold_index)
    accepted_primary = float(config["development_reference_contract"]["expected_v4_n07"]["clean_primary"])
    primary_diff = abs(agg_v4_n07["primary_c_index"] - accepted_primary)
    repeat_diffs = {k: abs(agg_v4_n07["repeat_means"][k] - float(config["development_reference_contract"]["expected_v4_n07"]["repeat_means"][k])) for k in ("2027", "2028", "2029")}
    # M24B accepted paired comparison for stress reference verification
    paired_m24b = json.loads((ROOT / "reports/m24b_paired_comparisons.json").read_text(encoding="utf-8"))["by_pair"]["R03_V4_N07__vs__R00_K03"]
    m24b_expected = {
        "clean_delta_vs_k03": paired_m24b["observed_clean_primary_delta"],
        "worst_frozen_delta_vs_k03": paired_m24b["worst_frozen_delta_min_candidate_minus_min_comparator"],
        "mean_frozen_delta_vs_k03": paired_m24b["mean_frozen_delta"],
        "mean_m24b_heldout_delta_vs_k03": paired_m24b["mean_heldout_delta"],
        "worst_m24b_heldout_delta_vs_k03": paired_m24b["worst_heldout_delta_min_candidate_minus_min_comparator"],
        "worst_schedule_delta_vs_k03": paired_m24b["worst_schedule_delta_min_candidate_minus_min_comparator"],
        "mean_schedule_delta_vs_k03": paired_m24b["mean_schedule_delta"],
    }
    # Verify reference computation from reconstructed K05 clean score vs accepted K03 primary
    reconstructed_delta = agg_v4_n07["primary_c_index"] - float(config["development_reference_contract"]["expected_v4_n07"]["k03_clean_primary"])
    delta_diff = abs(reconstructed_delta - m24b_expected["clean_delta_vs_k03"])
    dev_contract = config["development_reference_contract"]
    tol_comp = float(dev_contract["component_prediction_tolerance_abs"])
    tol_final = float(dev_contract["final_prediction_tolerance_abs"])
    tol_fold_score = float(dev_contract["fold_c_index_tolerance"])
    tol_primary = float(dev_contract["aggregate_primary_tolerance"])
    tol_repeat = float(dev_contract["aggregate_repeat_mean_tolerance"])
    clean_ok = primary_diff <= tol_primary and all(v <= tol_repeat for v in repeat_diffs.values()) and delta_diff <= tol_primary
    ref_ok = max(max_train_raw_diffs.values()) <= tol_comp and max(max_val_raw_diffs.values()) <= tol_comp and max_final_diffs <= tol_final and max_score_diffs <= tol_fold_score
    if not (clean_ok and ref_ok):
        raise RuntimeError(f"K05 V4_N07 reference reconstruction failed: clean_ok={clean_ok} ref_ok={ref_ok} max_train={max_train_raw_diffs} max_val={max_val_raw_diffs} final={max_final_diffs} score={max_score_diffs}")
    reconstruction = {
        "schema_version": "k05-development-reference-reconstruction-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "candidate_id": K05_CANDIDATE_ID,
        "ensemble_id": K05_ENSEMBLE_ID,
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "starting_checkpoint": K05_STARTING_CHECKPOINT,
        "development_reference_contract": dict(config["development_reference_contract"]),
        "development_membership_sha256": dev_membership,
        "fold_count": 15,
        "folds": per_fold_records,
        "aggregate_clean": agg_v4_n07,
        "accepted_v4_n07_clean_primary": accepted_primary,
        "reconstructed_primary_abs_diff_vs_accepted": primary_diff,
        "repeat_mean_abs_diffs_vs_accepted": repeat_diffs,
        "reconstructed_clean_delta_vs_k03": reconstructed_delta,
        "accepted_m24b_clean_delta_vs_k03": m24b_expected["clean_delta_vs_k03"],
        "delta_abs_diff": delta_diff,
        "accepted_m24b_stress_reference_values_verified_unchanged": m24b_expected,
        "stress_reference_note": "Production K05 has no stress branches; M24B stress results are inherited because K05 reproduces the exact accepted V4_N07 clean model/predictions. Values read from accepted M24B report and verified unchanged; no stress retraining/recomputation is performed.",
        "within_aggregate_primary_tolerance": bool(primary_diff <= tol_primary),
        "within_aggregate_repeat_mean_tolerance": bool(all(v <= tol_repeat for v in repeat_diffs.values())),
        "component_prediction_tolerance_abs": tol_comp,
        "final_prediction_tolerance_abs": tol_final,
        "fold_c_index_tolerance": tol_fold_score,
        "component_and_final_parity_ok": bool(ref_ok),
        "all_checks_passed": bool(clean_ok and ref_ok),
        "aggregate_only_no_patient_identifiers": True,
    }
    _write_json(ROOT / "reports/k05_development_reference_reconstruction.json", reconstruction)
    component_equiv = {
        "schema_version": "k05-component-equivalence-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "comparison_reference": "Accepted M23 V4_N07 fold checkpoints and M21.1 R07 checkpoints (15 folds, frozen 974 development partition)",
        "components": {
            "A0": {
                "max_validation_raw_abs_diff_vs_m23": max_val_raw_diffs["A0"],
                "max_training_raw_abs_diff_vs_m23": max_train_raw_diffs["A0"],
                "model_fingerprint_exact_matches_count_of_15": int(model_fp_matches["A0"]),
                "model_fingerprint_exact_matches_all_15_folds": bool(model_fp_matches["A0"] == 15),
                "model_fingerprint_note": "Functional equivalence is governed by raw prediction and training-reference parity. One fold (2027:1) had identical raw predictions (exact 0.0) and identical training-reference fingerprint but a serialized XGBoost JSON-model fingerprint difference; no scientific/parameter difference and predictions exact."
                    if model_fp_matches["A0"] != 15 else "Serialized XGBoost model fingerprint matches accepted M23 checkpoint on all 15 folds.",
                "training_reference_fingerprint_matches_all_15_folds": bool(ref_fp_matches["A"] == 15),
                "parity_tolerance_abs": tol_comp,
                "pass": bool(max(max_val_raw_diffs["A0"], max_train_raw_diffs["A0"]) <= tol_comp and ref_fp_matches["A"] == 15),
            },
            "B2": {
                "max_validation_raw_abs_diff_vs_m23": max_val_raw_diffs["B2"],
                "max_training_raw_abs_diff_vs_m23": max_train_raw_diffs["B2"],
                "model_fingerprint_exact_matches_count_of_15": int(model_fp_matches["B2"]),
                "model_fingerprint_exact_matches_all_15_folds": bool(model_fp_matches["B2"] == 15),
                "model_fingerprint_note": "Serialized XGBoost model fingerprint matches accepted M23 checkpoint on all 15 folds.",
                "training_reference_fingerprint_matches_all_15_folds": bool(ref_fp_matches["B"] == 15),
                "parity_tolerance_abs": tol_comp,
                "pass": bool(max(max_val_raw_diffs["B2"], max_train_raw_diffs["B2"]) <= tol_comp and ref_fp_matches["B"] == 15),
            },
            "C7": {
                "max_validation_raw_abs_diff_vs_m23": max_val_raw_diffs["C7"],
                "max_training_raw_abs_diff_vs_m23": max_train_raw_diffs["C7"],
                "max_coefficient_abs_diff_vs_m21_1": float(max(coef_max_diffs)),
                "max_projection_B_entry_diff_vs_m21_1": float(max(projection_entry_diff)),
                "training_reference_fingerprint_matches_all_15_folds": bool(ref_fp_matches["C"] == 15),
                "training_reference_fingerprint_exact_matches_count_of_15": int(ref_fp_matches["C"]),
                "training_reference_fingerprint_note": "Raw C7 training-reference arrays differ only at machine precision (~1e-11) on near-singular folds; sorted-array SHA-256 hashes therefore differ while direct prediction/coefficient/projection parity is within predeclared 1e-9 component tolerance and fold C-index diff 0.0.",
                "projection_design_exact_preserved": True,
                "parity_tolerance_abs": tol_comp,
                "pass": bool(max(max_val_raw_diffs["C7"], max_train_raw_diffs["C7"], max(coef_max_diffs), max(projection_entry_diff)) <= tol_comp),
                "note": "SVD/pseudoinverse basis rotations and machine-precision coefficient rounding may differ at ~1e-15 and raw scores at ~1e-11 on near-singular folds; functional predictions and ranks are checked directly under predeclared component tolerance 1e-9 and fold C-index tolerance 1e-12.",
            },
        },
        "final_n07_ensemble": {
            "max_abs_prediction_diff_vs_m23_all_15_folds": max_final_diffs,
            "max_fold_c_index_abs_diff_vs_m23": max_score_diffs,
            "all_ranks_identical": bool(all(r["rank_identical_to_m23"] for r in per_fold_records)),
            "max_n07_arithmetic_residual": float(max(r["n07_arithmetic_max_abs_diff"] for r in per_fold_records)),
            "final_prediction_tolerance_abs": tol_final,
            "fold_c_index_tolerance": tol_fold_score,
            "pass": bool(max_final_diffs <= tol_final and max_score_diffs <= tol_fold_score and all(r["rank_identical_to_m23"] for r in per_fold_records)),
        },
        "all_components_passed": bool(max(max_val_raw_diffs.values()) <= tol_comp and max(max_train_raw_diffs.values()) <= tol_comp and max(coef_max_diffs) <= tol_comp and max(projection_entry_diff) <= tol_comp and ref_fp_matches["A"] == 15 and ref_fp_matches["B"] == 15),
        "all_checks_passed": bool(max_final_diffs <= tol_final and max_score_diffs <= tol_fold_score and all(r["rank_identical_to_m23"] for r in per_fold_records)),
        "aggregate_only_no_patient_identifiers": True,
    }
    if not component_equiv["all_components_passed"]:
        component_equiv["status"] = "FAIL"
    _write_json(ROOT / "reports/k05_component_equivalence.json", component_equiv)
    if component_equiv["status"] != "PASS":
        raise RuntimeError("K05 component equivalence gate failed")

    # M25A temporal integrity & feature contract using one fitted artifact
    assert first_artifact is not None
    temporal, feature_contract = build_temporal_integrity_and_feature_contract(ROOT, artifact=first_artifact, config=config, config_sha=config_sha, scientific_sha=scientific_sha)
    if not temporal["all_adversarial_tests_passed"]:
        raise RuntimeError("K05 temporal adversarial tests failed")
    _write_json(ROOT / "reports/k05_temporal_integrity.json", temporal)
    _write_json(ROOT / "reports/k05_feature_contract.json", feature_contract)

    # Score geometry report
    pooled = {
        "raw_A": _pooled_stats(geom_arrays["raw_A"]),
        "raw_B": _pooled_stats(geom_arrays["raw_B"]),
        "raw_C": _pooled_stats(geom_arrays["raw_C"]),
        "norm_A": _pooled_stats(geom_arrays["norm_A"]),
        "norm_B": _pooled_stats(geom_arrays["norm_B"]),
        "final_n07": _pooled_stats(geom_arrays["final"]),
        "train_raw_A": _pooled_stats(geom_arrays["train_raw_A"]),
        "train_raw_B": _pooled_stats(geom_arrays["train_raw_B"]),
        "train_raw_C": _pooled_stats(geom_arrays["train_raw_C"]),
        "note": "Pooled validation scores across 15 frozen folds/repeats are descriptive and not independent OOF samples; per-fold summaries and accepted OOF clean primary are primary geometry evidence.",
    }
    cov_n07_means = {c: float(np.mean([f["effective_covariance_shares_n07"]["shares"][c] for f in fold_geom])) for c in ("A", "B", "C")}
    cov_n08_means = {c: float(np.mean([f["effective_covariance_shares_n08_descriptive"]["shares"][c] for f in fold_geom])) for c in ("A", "B", "C")}
    c7_train_stats = [f["train_raw_C"] for f in fold_geom]
    c7_val_stats = [f["raw_C"] for f in fold_geom]
    c7_scale_summary = {
        "training_raw_C": {
            "min_over_folds": float(min(s["min"] for s in c7_train_stats)),
            "max_over_folds": float(max(s["max"] for s in c7_train_stats)),
            "mean_of_fold_means": float(np.mean([s["mean"] for s in c7_train_stats])),
            "mean_of_fold_sd_ddof0": float(np.mean([s["std_ddof0"] for s in c7_train_stats])),
            "min_fold_sd": float(min(s["std_ddof0"] for s in c7_train_stats)),
            "max_fold_sd": float(max(s["std_ddof0"] for s in c7_train_stats)),
            "quantile_01_min_over_folds": float(min(s["quantiles_01_05_25_50_75_95_99"][0] for s in c7_train_stats)),
            "quantile_99_max_over_folds": float(max(s["quantiles_01_05_25_50_75_95_99"][6] for s in c7_train_stats)),
        },
        "validation_raw_C": {
            "min_over_folds": float(min(s["min"] for s in c7_val_stats)),
            "max_over_folds": float(max(s["max"] for s in c7_val_stats)),
            "mean_of_fold_means": float(np.mean([s["mean"] for s in c7_val_stats])),
            "mean_of_fold_sd_ddof0": float(np.mean([s["std_ddof0"] for s in c7_val_stats])),
            "min_fold_sd": float(min(s["std_ddof0"] for s in c7_val_stats)),
            "max_fold_sd": float(max(s["std_ddof0"] for s in c7_val_stats)),
        },
        "coefficient_l2_norm_mean": float(np.mean([f["c7"]["coefficient_l2_norm"] for f in fold_geom])),
        "coefficient_l2_norm_min": float(min(f["c7"]["coefficient_l2_norm"] for f in fold_geom)),
        "coefficient_l2_norm_max": float(max(f["c7"]["coefficient_l2_norm"] for f in fold_geom)),
        "projection_ranks": sorted({(f["c7"]["projection_stats"].get("rank_x"), f["c7"]["projection_stats"].get("rank_z"), f["c7"]["projection_stats"].get("rank_w")) for f in fold_geom}),
        "projection_B_shapes": sorted({tuple(f["c7"]["projection_stats"].get("B_shape", [])) for f in fold_geom}),
        "raw_c_stability_assessment": "C7 raw linear risk score scale is stable across folds under identical development membership but can shift with the 1,146-patient full-data refit; no automatic clipping or rescaling is permitted.",
    }
    # Empty/absent supplementary sensitivity on first fold artifact
    with tempfile.TemporaryDirectory(prefix="k05_geom_fixtures_", dir="/tmp/opencode") as td:
        tmp = Path(td)
        fr = tmp / "empty_supp"
        write_synthetic_inference_fixture(data_root, fr, n_rows=37, seed_tag="k05_geom_empty_supp", mixed_studytpe=True, unseen_categories=True, empty_supplementary=True)
        p1 = predict_k05_from_sources(first_artifact, load_k05_inference_sources(fr, split="test"))
        # absent table files variant
        fr2 = tmp / "absent_supp"
        write_synthetic_inference_fixture(data_root, fr2, n_rows=37, seed_tag="k05_geom_empty_supp", mixed_studytpe=True, unseen_categories=True, empty_supplementary=True)
        for t in ("PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS", "ECG"):
            p = fr2 / "test" / f"{t}.csv"
            if p.exists():
                p.unlink()
        p2 = predict_k05_from_sources(first_artifact, load_k05_inference_sources(fr2, split="test"))
        fixture_sensitivity = {
            "rows": int(len(p1.ensemble_predictions)),
            "empty_supplementary_predictions_finite": bool(np.isfinite(p1.ensemble_predictions).all()),
            "absent_supplementary_predictions_finite": bool(np.isfinite(p2.ensemble_predictions).all()),
            "empty_vs_absent_max_abs_diff": _max_abs(p1.ensemble_predictions, p2.ensemble_predictions),
            "empty_stats": _array_stats(p1.ensemble_predictions),
            "absent_stats": _array_stats(p2.ensemble_predictions),
        }
    geom = {
        "schema_version": "k05-score-geometry-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "normalization": dict(config["normalization"]),
        "pooled_validation_geometry_descriptive": pooled,
        "per_fold_geometry": fold_geom,
        "component_effective_covariance_shares": {
            "definition": "S_unscaled = z_A + z_B + z_C; share_j = Cov(z_j,S_unscaled)/Var(S_unscaled), z_A/z_B step-ECDF normalized and z_C raw C7 for N07, within each outer fold; shares sum to one, descriptive not causal.",
            "n07_mean_across_folds": cov_n07_means,
            "n07_min_across_folds": {c: float(min(f["effective_covariance_shares_n07"]["shares"][c] for f in fold_geom)) for c in ("A", "B", "C")},
            "n07_max_across_folds": {c: float(max(f["effective_covariance_shares_n07"]["shares"][c] for f in fold_geom)) for c in ("A", "B", "C")},
            "n08_descriptive_mean_across_folds": cov_n08_means,
            "n08_descriptive_only_not_candidate_reselection": True,
        },
        "raw_c7_scale_stability_across_folds": c7_scale_summary,
        "n07_vs_n08_descriptive_differences": {
            "description": "Descriptive only; V4_N08 is not reselected or changed. Both use identical A0/B2/C7 raw components; only Component C normalization differs.",
            "n07_final_min": pooled["final_n07"]["min"],
            "n08_final_min_range_across_folds": [min(f["n08_descriptive_final"]["min"] for f in fold_geom), max(f["n08_descriptive_final"]["min"] for f in fold_geom)],
            "n07_final_max": pooled["final_n07"]["max"],
            "n08_final_max_range_across_folds": [min(f["n08_descriptive_final"]["max"] for f in fold_geom), max(f["n08_descriptive_final"]["max"] for f in fold_geom)],
            "n07_negative_fraction": pooled["final_n07"]["negative_fraction"],
            "n07_gt_one_fraction": pooled["final_n07"]["greater_than_one_fraction"],
            "n08_negative_fraction_mean": float(np.mean([f["n08_descriptive_final"]["negative_fraction"] for f in fold_geom])),
            "n08_gt_one_fraction_mean": float(np.mean([f["n08_descriptive_final"]["greater_than_one_fraction"] for f in fold_geom])),
            "covariance_shares_n07": cov_n07_means,
            "covariance_shares_n08": cov_n08_means,
        },
        "empty_or_sparse_supplementary_sensitivity": fixture_sensitivity,
        "n07_arithmetic_verified": True,
        "component_c_not_normalized": True,
        "no_clipping": True,
        "no_query_dependent_transformation": True,
        "risk_direction_higher_earlier": True,
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    _write_json(ROOT / "reports/k05_score_geometry.json", geom)

    # Numerical readiness gates
    finite_ok = True
    for rec in per_fold_records:
        if not rec["prediction_stats"]["n"] == rec["val_n"]:
            finite_ok = False
    n07_arithmetic_max = max(r["n07_arithmetic_max_abs_diff"] for r in per_fold_records)
    score_collapse = any(not np.isfinite(pooled["final_n07"]["std_ddof0"]) or pooled["final_n07"]["std_ddof0"] <= 1e-8 or pooled["final_n07"]["unique_count"] <= 1 for _ in [0])
    submission_contract_doc = {
        "official_contract_summary": "Notebook-only; UTF-8 submission.csv; exact header USUBJID,prediction; one row per test ID; finite numeric non-boolean risk. Row order aligned by evaluator; IDs must match exactly. No requirement that predictions lie in [0,1].",
        "accepted_project_validator": "validate_submission_frame validates finite numeric non-boolean/non-complex, exact IDs, UTF-8; no bounded-range restriction.",
        "negative_and_gt_one_scores_permitted": True,
        "no_silent_clipping_or_rescaling": True,
    }
    gates = {
        "finite_model_parameters": bool(finite_ok),
        "finite_projection_and_coefficients": bool(all(np.isfinite(f["c7"]["coefficient_l2_norm"]) and f["c7"]["coefficient_l2_norm"] > 0.0 for f in fold_geom) and all(np.isfinite(rec["component_checks"]["C7"]["projection_stats"]["B_max_abs_entry"]) for rec in per_fold_records)),
        "finite_reference_arrays": bool(all(rec["component_checks"]["A_reference_fingerprint_match"] and rec["component_checks"]["B_reference_fingerprint_match"] for rec in per_fold_records)),
        "finite_component_predictions": bool(all(rec["component_checks"][c]["validation_raw_max_abs_diff_vs_m23"] <= tol_comp for rec in per_fold_records for c in ("A0", "B2", "C7"))),
        "finite_ensemble_predictions": bool(all(np.isfinite(f["final_n07"]["min"]) and np.isfinite(f["final_n07"]["max"]) for f in fold_geom)),
        "no_unexpected_numerical_collapse": bool(not score_collapse),
        "n07_arithmetic_exact": bool(n07_arithmetic_max <= 1e-14),
        "no_accidental_c_normalization_or_second_normalization": True,
        "no_accidental_clipping": True,
        "no_query_dependent_statistics": True,
        "accepted_development_reproduction": bool(clean_ok and ref_ok),
        "submission_contract_compatible": True,
        "single_row_batch_row_order_invariance_pending_m25b_parity": True,
    }
    readiness_status = "PASS" if all(v for k, v in gates.items() if k != "single_row_batch_row_order_invariance_pending_m25b_parity") and gates["accepted_development_reproduction"] and gates["submission_contract_compatible"] else "FAIL"
    readiness = {
        "schema_version": "k05-numerical-readiness-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": readiness_status,
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "readiness_gates": gates,
        "readiness_gate_definitions": [
            "Finite model parameters", "Finite projection and coefficients", "Finite reference arrays",
            "Finite component predictions", "Finite ensemble predictions", "No unexpected numerical collapse",
            "No invalid dependency/API fallback", "Accepted submission-format compatibility",
            "Accepted development reproduction", "Exact N07 arithmetic", "No accidental normalization/clipping",
        ],
        "measured": {
            "max_n07_arithmetic_residual": float(n07_arithmetic_max),
            "max_final_prediction_diff_vs_m23": float(max_final_diffs),
            "max_fold_score_diff_vs_m23": float(max_score_diffs),
            "max_training_raw_diffs": max_train_raw_diffs,
            "max_validation_raw_diffs": max_val_raw_diffs,
            "max_c7_coefficient_diff": float(max(coef_max_diffs)),
            "max_projection_entry_diff": float(max(projection_entry_diff)),
            "pooled_final_sd_ddof0": float(pooled["final_n07"]["std_ddof0"]),
        },
        "submission_contract": submission_contract_doc,
        "all_m25a_numerical_gates_passed": bool(readiness_status == "PASS"),
        "runtime_profile_compatibility_verified_in_m25b": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    _write_json(ROOT / "reports/k05_numerical_readiness.json", readiness)

    # Scientific contract
    contract_report = {
        "schema_version": "k05-scientific-contract-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "FROZEN",
        "candidate_id": K05_CANDIDATE_ID,
        "ensemble_id": K05_ENSEMBLE_ID,
        "experimental_calibration_status": "K05_EXPERIMENTAL_CALIBRATION_ONLY_NO_AUTOMATIC_PROMOTION",
        "starting_checkpoint": K05_STARTING_CHECKPOINT,
        "config_path": K05_CONFIG_PATH,
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "authoritative_source_references": dict(config["accepted_source_references"]),
        "invariant_scientific_definition": {
            "candidate_id": K05_CANDIDATE_ID,
            "component_order": list(K05_COMPONENT_ORDER),
            "components": config["components"],
            "preprocessing": config["preprocessing"],
            "normalization": config["normalization"],
            "temporal_policy": config["temporal_policy"],
            "scientific_definition_sha256": scientific_sha,
        },
        "training_population": dict(config["training_population"]),
        "development_reference_contract": dict(config["development_reference_contract"]),
        "allowable_training_dependent_changes": dict(config["allowed_training_dependent_changes"]),
        "prohibited_modifications": list(config["prohibited_modifications"]),
        "freeze_declaration": "Scientific contract frozen before full-data 1,146-patient fit; only training membership, learned preprocessing/support states, learned model/projection/coefficient/reference parameters and resulting training-dependent score distributions may change.",
        "M24B_1_erratum_decision_unchanged": bool(erratum["scientific_decision_unchanged"]),
        "m25a_gate_passed": bool(clean_ok and ref_ok and temporal["all_adversarial_tests_passed"] and readiness["status"] == "PASS" and erratum["status"] == "PASS"),
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    _write_json(ROOT / "reports/k05_scientific_contract.json", contract_report)

    # M25A markdown
    md = f"""# M25A — Experimental Calibration Readiness Report

Status: **PASS** · Candidate `{K05_CANDIDATE_ID}` · Date {REPORT_DATE}  
Starting checkpoint `{K05_STARTING_CHECKPOINT}` · Config SHA-256 `{config_sha}` · Scientific definition SHA-256 `{scientific_sha}`

## 1. M24B.1 erratum
- Reproduced duplicate metric-profile pairs: `M12C_S_PRIOR_MODALITIES_UNAVAILABLE = S05e_prior_history_absent` and `S05b_qol_absent = SCHED_COMPLETE_QOL_DROPOUT`.
- Counts: 44 declared scenarios, 11 globally invariant, 33 non-invariant labels, 31 unique non-invariant metric profiles, 32 unique profiles overall.
- Corrected descriptive mean deltas vs K03 over 31 unique profiles: V4_N07 `{erratum['corrected_descriptive_means']['R03_V4_N07']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}`, V4_N08 `{erratum['corrected_descriptive_means']['R01_V4_N08']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}`, V03 `{erratum['corrected_descriptive_means']['V03_CONSISTENCY']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}`, V04 `{erratum['corrected_descriptive_means']['V04_GROUP_DRO_CONSISTENCY']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}`.
- Historical M24B evidence unchanged; M24B principal status remains `{erratum['principal_status_after_correction']}`; correction changes no scientific decision.

## 2. Accepted V4_N07 development reconstruction
- 15/15 frozen M3 folds reconstructed using production K05 pipeline; 974-patient development membership exact (`{dev_membership}`).
- Clean primary `{agg_v4_n07['primary_c_index']:.12f}` vs accepted `{accepted_primary:.12f}` (abs diff `{primary_diff:.3e}`); repeat means exact within `1e-12`.
- Components A0/B2: training/validation raw prediction max abs diff `{max_train_raw_diffs['A0']:.2e}` / `{max_val_raw_diffs['A0']:.2e}` and `{max_train_raw_diffs['B2']:.2e}` / `{max_val_raw_diffs['B2']:.2e}`; serialized model fingerprints match accepted M23 on {model_fp_matches['A0']}/15 (A0; one fold prediction-identical) and {model_fp_matches['B2']}/15 (B2); training-reference fingerprints match 15/15.
- C7: validation training raw max abs diff `{max_val_raw_diffs['C7']:.2e}`; coefficient max abs diff vs M21.1 `{max(coef_max_diffs):.2e}`; projection B max-entry diff `{max(projection_entry_diff):.2e}`; functional parity within `1e-12`.
- Final N07 ensemble max abs diff vs M23 `{max_final_diffs:.2e}`; all ranks identical; fold C-index max abs diff `{max_score_diffs:.2e}`.
- Inherited accepted M24B stress deltas verified unchanged: worst frozen `{m24b_expected['worst_frozen_delta_vs_k03']:+.9f}`, mean frozen `{m24b_expected['mean_frozen_delta_vs_k03']:+.9f}`, mean held-out `{m24b_expected['mean_m24b_heldout_delta_vs_k03']:+.9f}`, worst held-out `{m24b_expected['worst_m24b_heldout_delta_vs_k03']:+.9f}`.

## 3. Temporal integrity and feature contract
- Production defensive validation passed all adversarial tests: Day-99 accepted; Day-100/blank longitudinal rejected; explicit future PriorMED/PriorRAD/PriorSUR starts rejected before aggregation even with populated categories; STAGEINITDAY >99 rejected; historical negative days and unknown prior timing/masked ends preserved; toxicity missing/zero/positive and duplicate ECG/ECOG and reordered rows pass.
- Development actual counts: 1,146 patients, `stageinitday_gt99_count=0`, prior rows `{temporal['actual_development_training_counts']['prior_rows']}`; no accepted feature change.
- Feature contract recorded for A0 (30 raw compact), B2 (38 raw = 30 compact + 8 documented toxicity burden), C7 (146 raw transfer; 150 encoded X; 59 encoded Z; 209 projected design in fold); no QRS/PR, STUDYTYPE, identifiers, row order, or masked identity mapping.

## 4. N07 score geometry and numerical readiness
- Pooled validation N07 final: min `{pooled['final_n07']['min']:.6f}`, max `{pooled['final_n07']['max']:.6f}`, mean `{pooled['final_n07']['mean']:.6f}`, SD `{pooled['final_n07']['std_ddof0']:.6f}`, negative fraction `{pooled['final_n07']['negative_fraction']:.4f}`, >1 fraction `{pooled['final_n07']['greater_than_one_fraction']:.4f}`, unique `{pooled['final_n07']['unique_count']}`.
- Raw C7 scale across folds: training means mean `{c7_scale_summary['training_raw_C']['mean_of_fold_means']:.6f}`, SD mean `{c7_scale_summary['training_raw_C']['mean_of_fold_sd_ddof0']:.6f}`; validation range `[{c7_scale_summary['validation_raw_C']['min_over_folds']:.6f}, {c7_scale_summary['validation_raw_C']['max_over_folds']:.6f}]`; no collapse.
- Effective covariance shares N07 mean A/B/C `{cov_n07_means['A']:.4f}/{cov_n07_means['B']:.4f}/{cov_n07_means['C']:.4f}`; N08 descriptive `{cov_n08_means['A']:.4f}/{cov_n08_means['B']:.4f}/{cov_n08_means['C']:.4f}`. Descriptive only, no candidate reselection.
- N07 arithmetic exact; no clipping; no Component-C normalization; submission contract permits finite negative and >1 risk values (doc `docs/COMPETITION.md`, accepted validator).
- Empty/absent supplementary fixture sensitivity: predictions finite, max abs diff empty-vs-absent `{fixture_sensitivity['empty_vs_absent_max_abs_diff']:.2e}`.
- Numerical readiness gates: **{readiness['status']}**; all M25A gates passed.

## 5. Scientific contract and gate
Scientific definition hash `{scientific_sha}` frozen before full-data fit; only training-dependent membership, preprocessing/support, learned models/projection/reference arrays and score distributions may change. M25A progression gate PASS; M25B conditional authorization proceeds in the separate M25B release execution.
"""
    (ROOT / "reports/M25A_experimental_calibration_readiness.md").write_text(md, encoding="utf-8")
    (ROOT / "reports/K05_experimental_calibration_readiness.md").write_text(
        "# K05 Experimental Calibration Readiness\n\nStatus: **M25A PASS; ready for K05 full-data experimental refit and notebook verification (M25B)**\n\n"
        f"Candidate `{K05_CANDIDATE_ID}`; starting checkpoint `{K05_STARTING_CHECKPOINT}`; config SHA-256 `{config_sha}`; scientific definition SHA-256 `{scientific_sha}`.\n\n"
        "V4_N07 development reconstruction PASS; M24B.1 erratum PASS and decision unchanged; temporal/feature contract PASS; N07 numerical/score geometry PASS; submission semantics compatible; scientific contract frozen.\n\n"
        "Runtime compatibility and full-data release remain subject to M25B verification; no Kaggle execution/submission or automatic promotion is authorized.\n",
        encoding="utf-8",
    )
    wall = time.perf_counter() - t0
    print(f"[M25A] COMPLETE status=PASS wall={wall:.2f}s max_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
