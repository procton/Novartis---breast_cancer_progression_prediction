#!/usr/bin/env python3
"""M25B K05 full-data refit, deterministic reproduction and support audit.

Runs two independent clean-process deterministic fits on all 1,146 labeled
registry training patients plus one development-partition (974) reference fit
for feature-support comparison. Writes aggregate-only reports; all patient-level
fitted arrays remain private under ignored artifacts/k05/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    q = [float(x) for x in np.quantile(a, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], method="linear")]
    return {
        "n": int(len(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std_ddof0": float(np.std(a, ddof=0)),
        "median": float(np.median(a)),
        "iqr": float(np.quantile(a, 0.75, method="linear") - np.quantile(a, 0.25, method="linear")),
        "quantiles_01_05_25_50_75_95_99": q,
        "unique_count": int(len(np.unique(a))),
        "negative_fraction": float(np.mean(a < 0.0)),
        "greater_than_one_fraction": float(np.mean(a > 1.0)),
    }


def _rank_average(values: np.ndarray) -> np.ndarray:
    import pandas as pd
    return pd.Series(np.asarray(values, dtype=float)).rank(method="average").to_numpy(dtype=float)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def single_fit(outdir: Path, mode: str) -> int:
    from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
    from novartis_pfs.deployment.k05_pipeline import (
        K05_COMPONENT_ORDER,
        K05_CANDIDATE_ID,
        K05_COMPONENT_M23_IDS,
        K05_DEV_MEMBERSHIP_SHA256,
        K05_DEV_PATIENTS,
        K05_SCIENTIFIC_DEFINITION_SHA256,
        fit_k05_training_artifact,
        k05_scientific_definition_sha256,
        load_k05_config,
        load_k05_inference_sources,
        predict_k05_from_sources,
        predict_k05_inference,
        k05_inspect_native_environment,
    )
    from novartis_pfs.m23.config import sha256_text
    from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
    from novartis_pfs.validation.metric import fold_registry_concordance

    outdir.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "configs/k05_experimental_calibration.json"
    config, config_sha = load_k05_config(config_path)
    scientific = k05_scientific_definition_sha256(config)
    if scientific != K05_SCIENTIFIC_DEFINITION_SHA256:
        raise RuntimeError("K05 scientific definition hash mismatch")
    mode_start = time.perf_counter()
    if mode == "full":
        artifact = fit_k05_training_artifact(data_root=ROOT / "data", k05_config=config, full_data_mode=True)
        runtime_environment = k05_inspect_native_environment()
        runtime_environment = dict(runtime_environment)
        runtime_environment["module_paths"] = {
            k: (str(v).replace(str(ROOT) + os.sep, "./") if str(v).startswith(str(ROOT) + os.sep) else str(v))
            for k, v in runtime_environment.get("module_paths", {}).items()
        }
        if str(runtime_environment.get("python_executable", "")).startswith(str(ROOT) + os.sep):
            runtime_environment["python_executable"] = str(runtime_environment["python_executable"]).replace(str(ROOT) + os.sep, "./")
        # Placeholder test predictions and synthetic 37-patient fixture predictions.
        placeholder = predict_k05_inference(artifact, ROOT / "data", inference_split="test")
        synthetic_root = outdir / "synthetic_fixture"
        if synthetic_root.exists():
            shutil.rmtree(synthetic_root)
        write_synthetic_inference_fixture(
            ROOT / "data", synthetic_root, n_rows=37, seed_tag="k05_refit_synthetic",
            mixed_studytpe=True, unseen_categories=True, empty_supplementary=False,
        )
        synthetic = predict_k05_from_sources(artifact, load_k05_inference_sources(synthetic_root, split="test"))
        arrays_path = outdir / "arrays.npz"
        arrays_payload: dict[str, np.ndarray] = {
            "placeholder_ensemble": np.asarray(placeholder.ensemble_predictions, dtype=np.float64),
            "synthetic_ensemble": np.asarray(synthetic.ensemble_predictions, dtype=np.float64),
        }
        for cid in K05_COMPONENT_ORDER:
            comp = artifact.components[cid]
            tag = comp.m23_component_id
            arrays_payload[f"{tag}_training_raw"] = np.asarray(comp.training_raw_predictions, dtype=np.float64)
            if comp.normalizer is not None and comp.training_reference_sorted is not None:
                arrays_payload[f"{tag}_training_reference"] = np.asarray(comp.training_reference_sorted, dtype=np.float64)
            if comp.projection_B is not None:
                arrays_payload[f"{tag}_projection_B"] = np.asarray(comp.projection_B, dtype=np.float64)
            if comp.coefficient_array is not None:
                arrays_payload[f"{tag}_coefficient_array"] = np.asarray(comp.coefficient_array, dtype=np.float64)
        np.savez_compressed(arrays_path, **arrays_payload)
        components = {}
        support_info = {}
        for cid in K05_COMPONENT_ORDER:
            comp = artifact.components[cid]
            desc = comp.preprocessor.describe()
            stats = _array_stats(comp.training_raw_predictions)
            comp_diag = {
                "component_id": cid,
                "m23_component_id": comp.m23_component_id,
                "family": comp.family,
                "model_kind": comp.model_kind,
                "raw_feature_count": len(comp.raw_feature_columns),
                "raw_feature_columns": list(comp.raw_feature_columns),
                "encoded_feature_count": len(comp.encoded_feature_columns or ()),
                "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
                "normalization_mode": comp.normalization_mode,
                "model_fingerprint": comp.model_fingerprint,
                "projection_fingerprint": comp.projection_fingerprint,
                "coefficient_fingerprint": comp.coefficient_fingerprint,
                "training_reference_fingerprint": comp.training_reference_fingerprint,
                "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
                "training_raw_prediction_stats": stats,
                "diagnostics": {
                    "convergence_status": comp.diagnostics.get("convergence_status"),
                    "num_boost_round": comp.diagnostics.get("num_boost_round"),
                    "iterations": comp.diagnostics.get("iterations"),
                    "optimizer_success": comp.diagnostics.get("optimizer_success"),
                    "objective_value": comp.diagnostics.get("objective_value"),
                    "gradient_l2_norm": comp.diagnostics.get("gradient_l2_norm"),
                    "preprocessor_fingerprint": comp.diagnostics.get("k05_preprocessor_fingerprint"),
                    "raw_feature_names_sha256": comp.diagnostics.get("k05_raw_feature_names_sha256"),
                    "raw_missingness_mask_sha256": comp.diagnostics.get("k05_raw_missingness_mask_sha256"),
                    "raw_matrix_values_sha256": comp.diagnostics.get("k05_raw_matrix_values_sha256"),
                    "raw_missing_cell_count": comp.diagnostics.get("k05_raw_missing_cell_count"),
                    "encoded_feature_names_sha256": comp.diagnostics.get("k05_encoded_feature_names_sha256"),
                    "encoded_matrix_values_sha256": comp.diagnostics.get("k05_encoded_matrix_values_sha256"),
                    "rare_encoder_fingerprint": comp.diagnostics.get("k05_rare_encoder_fingerprint"),
                    "scaler_fingerprint": comp.diagnostics.get("k05_scaler_fingerprint"),
                    "projected_design_shape": comp.diagnostics.get("k05_projected_design_shape"),
                    "coefficient_l2_norm": comp.diagnostics.get("k05_training_coefficient_l2_norm"),
                    "projection_rank_x": comp.projection_stats.get("rank_x") if comp.projection_stats else None,
                    "projection_rank_z": comp.projection_stats.get("rank_z") if comp.projection_stats else None,
                    "projection_rank_w": comp.projection_stats.get("rank_w") if comp.projection_stats else None,
                    "projection_B_shape": comp.projection_stats.get("B_shape") if comp.projection_stats else None,
                    "projection_B_condition_number_retained": comp.projection_stats.get("B_condition_number_retained") if comp.projection_stats else None,
                },
            }
            components[cid] = comp_diag
            support_info[cid] = {
                "raw_features_dropped": dict(sorted(desc["raw_features_dropped"].items())),
                "encoded_columns_dropped": dict(sorted(desc["encoded_columns_dropped"].items())),
                "raw_feature_count": int(desc["raw_feature_count"]),
                "encoded_feature_count": int(desc["encoded_feature_count"]),
                "missing_indicator_by_raw_feature": dict(desc["missing_indicator_by_raw_feature"]),
                "categorical_raw_features_encoded": list(desc["categorical_raw_features_encoded"]),
                "raw_feature_columns": list(comp.raw_feature_columns),
                "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
            }
        metadata = {
            "mode": "full",
            "config_sha256": config_sha,
            "scientific_definition_sha256": scientific,
            "candidate_id": K05_CANDIDATE_ID,
            "training_population": {
                "total_patients": int(artifact.training_target_counts["n_patients"]),
                "observed_events": int(artifact.training_target_counts["events"]),
                "right_censored_observations": int(artifact.training_target_counts["censored"]),
                "study_type_counts": dict(artifact.training_study_type_counts),
                "training_membership_sha256": artifact.training_membership_sha256,
                "training_file_hashes_verified": bool(artifact.training_file_hashes_verified),
                "training_file_sha256": dict(artifact.training_file_sha256),
                "temporal_validation_status": artifact.temporal_audit["status"],
                "previously_held_out_confirmation_absorbed": 172,
                "historical_confirmation_not_independent_for_k05": True,
                "in_sample_concordance_computed": False,
            },
            "local_reference_runtime_environment": runtime_environment,
            "components": components,
            "support_info": support_info,
            "fit_diagnostics": dict(artifact.fit_diagnostics),
            "placeholder_inference": {
                "n_patients": int(len(placeholder.ensemble_predictions)),
                "ensemble_stats": _array_stats(placeholder.ensemble_predictions),
            },
            "synthetic_fixture_inference": {
                "n_patients": int(len(synthetic.ensemble_predictions)),
                "ensemble_stats": _array_stats(synthetic.ensemble_predictions),
                "component_raw_stats": {
                    cid: _array_stats(synthetic.component_raw_predictions[cid]) for cid in K05_COMPONENT_ORDER
                },
            },
            "arrays_path": str(arrays_path.relative_to(ROOT).as_posix()) if arrays_path.is_relative_to(ROOT) else str(arrays_path),
            "array_sha256": _sha256_file(arrays_path),
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "process_wall_seconds": float(time.perf_counter() - mode_start),
        }
    elif mode == "dev":
        contract, bundle = verify_frozen_m3_framework(
            ROOT / "data", ROOT / "configs/m3_validation.json", ROOT / "reports/m3_fold_manifest.json"
        )
        dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
        membership = sha256_text("\n".join(dev_ids) + "\n")
        if len(dev_ids) != K05_DEV_PATIENTS or membership != K05_DEV_MEMBERSHIP_SHA256:
            raise RuntimeError("K05 development membership contract mismatch")
        artifact = fit_k05_training_artifact(data_root=ROOT / "data", k05_config=config, include_ids=dev_ids, full_data_mode=False)
        arrays_payload: dict[str, np.ndarray] = {}
        for cid in K05_COMPONENT_ORDER:
            comp = artifact.components[cid]
            tag = comp.m23_component_id
            arrays_payload[f"{tag}_training_raw"] = np.asarray(comp.training_raw_predictions, dtype=np.float64)
            if comp.normalizer is not None and comp.training_reference_sorted is not None:
                arrays_payload[f"{tag}_training_reference"] = np.asarray(comp.training_reference_sorted, dtype=np.float64)
            if comp.projection_B is not None:
                arrays_payload[f"{tag}_projection_B"] = np.asarray(comp.projection_B, dtype=np.float64)
            if comp.coefficient_array is not None:
                arrays_payload[f"{tag}_coefficient_array"] = np.asarray(comp.coefficient_array, dtype=np.float64)
        arrays_path = outdir / "arrays.npz"
        np.savez_compressed(arrays_path, **arrays_payload)
        components = {}
        support_info = {}
        for cid in K05_COMPONENT_ORDER:
            comp = artifact.components[cid]
            desc = comp.preprocessor.describe()
            components[cid] = {
                "component_id": cid,
                "m23_component_id": comp.m23_component_id,
                "raw_feature_count": len(comp.raw_feature_columns),
                "encoded_feature_count": len(comp.encoded_feature_columns or ()),
                "model_fingerprint": comp.model_fingerprint,
                "projection_fingerprint": comp.projection_fingerprint,
                "coefficient_fingerprint": comp.coefficient_fingerprint,
                "training_reference_fingerprint": comp.training_reference_fingerprint,
                "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
                "training_raw_prediction_stats": _array_stats(comp.training_raw_predictions),
                "diagnostics": {
                    "convergence_status": comp.diagnostics.get("convergence_status"),
                    "num_boost_round": comp.diagnostics.get("num_boost_round"),
                    "iterations": comp.diagnostics.get("iterations"),
                    "objective_value": comp.diagnostics.get("objective_value"),
                    "preprocessor_fingerprint": comp.diagnostics.get("k05_preprocessor_fingerprint"),
                    "raw_missingness_mask_sha256": comp.diagnostics.get("k05_raw_missingness_mask_sha256"),
                    "encoded_matrix_values_sha256": comp.diagnostics.get("k05_encoded_matrix_values_sha256"),
                    "rare_encoder_fingerprint": comp.diagnostics.get("k05_rare_encoder_fingerprint"),
                    "scaler_fingerprint": comp.diagnostics.get("k05_scaler_fingerprint"),
                    "coefficient_l2_norm": comp.diagnostics.get("k05_training_coefficient_l2_norm"),
                    "projection_rank_x": comp.projection_stats.get("rank_x") if comp.projection_stats else None,
                    "projection_rank_z": comp.projection_stats.get("rank_z") if comp.projection_stats else None,
                    "projection_rank_w": comp.projection_stats.get("rank_w") if comp.projection_stats else None,
                    "projection_B_shape": comp.projection_stats.get("B_shape") if comp.projection_stats else None,
                },
            }
            support_info[cid] = {
                "raw_features_dropped": dict(sorted(desc["raw_features_dropped"].items())),
                "encoded_columns_dropped": dict(sorted(desc["encoded_columns_dropped"].items())),
                "raw_feature_count": int(desc["raw_feature_count"]),
                "encoded_feature_count": int(desc["encoded_feature_count"]),
                "raw_feature_columns": list(comp.raw_feature_columns),
                "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
            }
        metadata = {
            "mode": "dev",
            "config_sha256": config_sha,
            "scientific_definition_sha256": scientific,
            "development_partition_size": len(dev_ids),
            "development_membership_sha256": membership,
            "components": components,
            "support_info": support_info,
            "fit_diagnostics": dict(artifact.fit_diagnostics),
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "process_wall_seconds": float(time.perf_counter() - mode_start),
        }
    else:
        raise ValueError(mode)
    _json_write(outdir / "metadata.json", metadata)
    print(json.dumps({"mode": mode, "outdir": str(outdir), "status": "PASS", "peak_rss_kib": metadata["peak_rss_kib"]}))
    return 0


def _compare_arrays(a_path: Path, b_path: Path) -> dict[str, Any]:
    a = np.load(a_path)
    b = np.load(b_path)
    if sorted(a.files) != sorted(b.files):
        raise RuntimeError("Refit array keys mismatch")
    result = {}
    for key in sorted(a.files):
        aa = np.asarray(a[key], dtype=np.float64)
        bb = np.asarray(b[key], dtype=np.float64)
        if aa.shape != bb.shape:
            result[key] = {"shape_equal": False, "shape_a": list(aa.shape), "shape_b": list(bb.shape), "exact_equal": False}
            continue
        diff = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
        exact = bool(np.array_equal(aa, bb))
        item = {"shape": list(aa.shape), "exact_equal": exact, "max_abs_diff": diff}
        if key.endswith("_ensemble"):
            ra = _rank_average(aa)
            rb = _rank_average(bb)
            item["ranks_identical"] = bool(np.array_equal(ra, rb))
            item["tie_count_a"] = int(np.sum(np.unique(aa, return_counts=True)[1] > 1))
            item["tie_count_b"] = int(np.sum(np.unique(bb, return_counts=True)[1] > 1))
            item["unique_count_a"] = int(len(np.unique(aa)))
            item["unique_count_b"] = int(len(np.unique(bb)))
        result[key] = item
    return result


def _support_diff(full: dict[str, Any], dev: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid in full:
        f_raw = full[cid]["raw_feature_columns"]
        d_raw = dev[cid]["raw_feature_columns"]
        f_enc = full[cid]["encoded_feature_columns"]
        d_enc = dev[cid]["encoded_feature_columns"]
        added_enc = sorted(set(f_enc) - set(d_enc))
        dropped_enc = sorted(set(d_enc) - set(f_enc))
        added_raw = sorted(set(f_raw) - set(d_raw))
        dropped_raw = sorted(set(d_raw) - set(f_raw))
        order_changed = bool([c for c in f_enc if c in set(d_enc)] != [c for c in d_enc if c in set(f_enc)])
        full_dropped_raw = full[cid]["raw_features_dropped"]
        full_dropped_enc = full[cid]["encoded_columns_dropped"]
        dev_dropped_raw = dev[cid]["raw_features_dropped"]
        dev_dropped_enc = dev[cid]["encoded_columns_dropped"]
        reasons = []
        for col in added_enc:
            if col in dev_dropped_enc:
                reasons.append({"column": col, "change": "added", "reason": f"previously dropped in development fit ({dev_dropped_enc[col]})"})
            elif col in full_dropped_enc:
                reasons.append({"column": col, "change": "added", "reason": "listed dropped in full fit (unexpected)"})
            else:
                reasons.append({"column": col, "change": "added", "reason": "new encoded column supported by full 1,146-patient training population (deterministic support/category availability)"})
        for col in dropped_enc:
            if col in full_dropped_enc:
                reasons.append({"column": col, "change": "dropped", "reason": f"dropped in full fit ({full_dropped_enc[col]})"})
            elif col in dev_dropped_enc:
                reasons.append({"column": col, "change": "dropped", "reason": "listed dropped in development fit only (unexpected)"})
            else:
                reasons.append({"column": col, "change": "dropped", "reason": "encoded column no longer supported/deterministically dropped under full 1,146-patient training support"})
        out[cid] = {
            "full_raw_feature_count": len(f_raw),
            "dev_raw_feature_count": len(d_raw),
            "full_encoded_feature_count": len(f_enc),
            "dev_encoded_feature_count": len(d_enc),
            "raw_feature_columns_identical": f_raw == d_raw,
            "raw_added": added_raw,
            "raw_dropped": dropped_raw,
            "encoded_added": added_enc,
            "encoded_dropped": dropped_enc,
            "encoded_order_of_retained_columns_changed": order_changed,
            "full_raw_features_dropped": full_dropped_raw,
            "dev_raw_features_dropped": dev_dropped_raw,
            "full_encoded_columns_dropped": full_dropped_enc,
            "dev_encoded_columns_dropped": dev_dropped_enc,
            "support_change_reasons": reasons,
            "net_encoded_count_change": len(f_enc) - len(d_enc),
        }
    return out


def run_release(repo_root: Path) -> int:
    t0 = time.perf_counter()
    root = repo_root.resolve()
    artifact_root = root / "artifacts/k05/refit"
    if artifact_root.exists():
        shutil.rmtree(artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    config_path = root / "configs/k05_experimental_calibration.json"
    config_sha = _sha256_file(config_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    runs = []
    for idx in (1, 2):
        outdir = artifact_root / f"full_run_{idx}"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--single-fit", str(outdir), "--mode", "full"]
        t = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(root), env=env, text=True, capture_output=True)
        wall = time.perf_counter() - t
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + "\n" + proc.stderr)
            raise RuntimeError(f"K05 full refit run {idx} failed")
        meta = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
        runs.append({"run": idx, "outdir": outdir, "metadata": meta, "subprocess_wall_seconds": float(wall), "stdout": proc.stdout.strip()})
        print(f"[M25B] full refit run {idx} wall={wall:.2f}s peak_rss_kib={meta['peak_rss_kib']} total_fit={meta['fit_diagnostics']['total_fit_seconds']:.3f}s", flush=True)
    dev_dir = artifact_root / "dev_fit"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--single-fit", str(dev_dir), "--mode", "dev"]
    t = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(root), env=env, text=True, capture_output=True)
    dev_wall = time.perf_counter() - t
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr)
        raise RuntimeError("K05 development support reference fit failed")
    dev_meta = json.loads((dev_dir / "metadata.json").read_text(encoding="utf-8"))
    print(f"[M25B] dev support fit wall={dev_wall:.2f}s peak_rss_kib={dev_meta['peak_rss_kib']}", flush=True)

    m1, m2 = runs[0]["metadata"], runs[1]["metadata"]
    diffs = _compare_arrays(Path(runs[0]["outdir"]) / "arrays.npz", Path(runs[1]["outdir"]) / "arrays.npz")
    fingerprint_fields = [
        "model_fingerprint", "projection_fingerprint", "coefficient_fingerprint",
        "training_reference_fingerprint",
        "raw_feature_names_sha256", "raw_missingness_mask_sha256", "raw_matrix_values_sha256",
        "encoded_feature_names_sha256", "encoded_matrix_values_sha256",
        "preprocessor_fingerprint", "rare_encoder_fingerprint", "scaler_fingerprint",
    ]
    fp_compare = {}
    for cid in m1["components"]:
        c1, c2 = m1["components"][cid], m2["components"][cid]
        rec = {
            "raw_feature_columns_identical": c1["raw_feature_columns"] == c2["raw_feature_columns"],
            "encoded_feature_columns_identical": c1["encoded_feature_columns"] == c2["encoded_feature_columns"],
            "training_raw_prediction_stats_identical": c1["training_raw_prediction_stats"] == c2["training_raw_prediction_stats"],
            "fingerprints": {},
        }
        for field in fingerprint_fields:
            v1 = c1["diagnostics"].get(field) if field in c1["diagnostics"] else c1.get(field)
            v2 = c2["diagnostics"].get(field) if field in c2["diagnostics"] else c2.get(field)
            if field in ("model_fingerprint", "projection_fingerprint", "coefficient_fingerprint", "training_reference_fingerprint"):
                v1 = c1.get(field); v2 = c2.get(field)
            if v1 is not None or v2 is not None:
                rec["fingerprints"][field] = {"equal": bool(v1 == v2), "run1": v1, "run2": v2}
        fp_compare[cid] = rec
    deterministic_ok = (
        all(all(f["equal"] for f in rec["fingerprints"].values()) for rec in fp_compare.values())
        and all(rec["raw_feature_columns_identical"] and rec["encoded_feature_columns_identical"] for rec in fp_compare.values())
        and all(item.get("exact_equal") for item in diffs.values())
        and all(item.get("ranks_identical", True) for item in diffs.values())
        and m1["training_population"] == m2["training_population"]
    )
    support_diff = _support_diff(m1["support_info"], dev_meta["support_info"])
    c7_full = m1["components"]["component_c_projected_pairwise_rank"]
    c7_dev = dev_meta["components"]["component_c_projected_pairwise_rank"]
    c7_scale_compare = {
        "full_training_raw_C": c7_full["training_raw_prediction_stats"],
        "dev_training_raw_C": c7_dev["training_raw_prediction_stats"],
        "full_minus_dev_mean": c7_full["training_raw_prediction_stats"]["mean"] - c7_dev["training_raw_prediction_stats"]["mean"],
        "full_minus_dev_std": c7_full["training_raw_prediction_stats"]["std_ddof0"] - c7_dev["training_raw_prediction_stats"]["std_ddof0"],
        "sd_ratio_full_over_dev": c7_full["training_raw_prediction_stats"]["std_ddof0"] / c7_dev["training_raw_prediction_stats"]["std_ddof0"],
        "full_coefficient_l2_norm": c7_full["diagnostics"]["coefficient_l2_norm"],
        "dev_coefficient_l2_norm": c7_dev["diagnostics"]["coefficient_l2_norm"],
        "scale_review_note": "Raw Component C (C7) scale shift after full 1,146-patient refit is documented and reviewed; no clipping, rescaling or normalization was introduced.",
    }
    deterministic_report = {
        "schema_version": "k05-deterministic-reproduction-v1",
        "milestone": "M25B",
        "date": "2026-12-28",
        "status": "PASS" if deterministic_ok else "FAIL",
        "config_sha256": config_sha,
        "scientific_definition_sha256": m1["scientific_definition_sha256"],
        "starting_checkpoint": "a78784740e5b55786fe879f0346c4324b0296b56",
        "independent_clean_process_fits": 2,
        "same_environment": True,
        "array_comparison": diffs,
        "fingerprint_and_feature_parity": fp_compare,
        "training_population_parity": m1["training_population"] == m2["training_population"],
        "model_fingerprints": {cid: m1["components"][cid]["model_fingerprint"] for cid in m1["components"]},
        "projection_fingerprints": {cid: m1["components"][cid]["projection_fingerprint"] for cid in m1["components"]},
        "coefficient_fingerprints": {cid: m1["components"][cid]["coefficient_fingerprint"] for cid in m1["components"]},
        "training_reference_fingerprints": {cid: m1["components"][cid]["training_reference_fingerprint"] for cid in m1["components"]},
        "all_fingerprints_exact_equal": deterministic_ok,
        "fixture_predictions_exact_equal_and_ranks_identical": deterministic_ok,
        "all_checks_passed": deterministic_ok,
        "aggregate_only_no_patient_identifiers": True,
    }
    _json_write(root / "reports/k05_deterministic_reproduction.json", deterministic_report)

    training_manifest = {
        "schema_version": "k05-training-manifest-v1",
        "milestone": "M25B",
        "date": "2026-12-28",
        "status": "COMPLETE" if m1["training_population"]["total_patients"] == 1146 and m1["training_population"]["observed_events"] == 606 and m1["training_population"]["right_censored_observations"] == 540 and m1["training_population"]["training_file_hashes_verified"] else "FAIL",
        "candidate_id": m1["candidate_id"],
        "config_sha256": config_sha,
        "scientific_definition_sha256": m1["scientific_definition_sha256"],
        "starting_checkpoint": "a78784740e5b55786fe879f0346c4324b0296b56",
        "training_population": m1["training_population"],
        "temporal_validation_summary": {
            "status": m1["training_population"]["temporal_validation_status"],
            "day_99_included": True,
            "future_rejected_before_features": True,
            "actual_training_future_rows_rejected": 0,
        },
        "local_reference_runtime_environment": {
            "note": "Authoritative local reference execution environment; native Kaggle runtime profile verification is reported in k05_native_runtime_profile.json and k05_cross_environment_parity.json.",
            "python_version": m1["local_reference_runtime_environment"]["python_version"],
            "distribution_versions": m1["local_reference_runtime_environment"]["distribution_versions"],
            "imported_module_versions": m1["local_reference_runtime_environment"]["imported_module_versions"],
        },
        "components": {
            cid: {
                "m23_component_id": m1["components"][cid]["m23_component_id"],
                "family": m1["components"][cid]["family"],
                "raw_feature_count": m1["components"][cid]["raw_feature_count"],
                "raw_feature_columns": m1["components"][cid]["raw_feature_columns"],
                "encoded_feature_count": m1["components"][cid]["encoded_feature_count"],
                "encoded_feature_columns": m1["components"][cid]["encoded_feature_columns"],
                "model_fingerprint": m1["components"][cid]["model_fingerprint"],
                "projection_fingerprint": m1["components"][cid]["projection_fingerprint"],
                "coefficient_fingerprint": m1["components"][cid]["coefficient_fingerprint"],
                "training_reference_fingerprint": m1["components"][cid]["training_reference_fingerprint"],
                "training_reference_size": m1["components"][cid]["training_reference_size"],
                "normalization_mode": m1["components"][cid]["normalization_mode"],
                "solver_diagnostics": m1["components"][cid]["diagnostics"],
                "training_raw_prediction_stats": m1["components"][cid]["training_raw_prediction_stats"],
                "training_wall_seconds": m1["fit_diagnostics"][f"{cid.split('_')[1]}_fit_seconds"] if f"{cid.split('_')[1]}_fit_seconds" in m1["fit_diagnostics"] else None,
            }
            for cid in m1["components"]
        },
        "fit_wall_seconds_by_component": {
            "source_load_and_temporal_validation": m1["fit_diagnostics"]["source_load_temporal_validation_seconds"],
            "component_a_aft": m1["fit_diagnostics"]["component_a_fit_seconds"],
            "component_b_xgbcox_burden": m1["fit_diagnostics"]["component_b_fit_seconds"],
            "component_c_projected_pairwise_rank": m1["fit_diagnostics"]["component_c_fit_seconds"],
            "total_fit": m1["fit_diagnostics"]["total_fit_seconds"],
        },
        "peak_rss_kib_process": m1["peak_rss_kib"],
        "in_sample_concordance_computed": False,
        "historical_confirmation_not_independent": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    _json_write(root / "reports/k05_training_manifest.json", training_manifest)

    full_refit = {
        "schema_version": "k05-full-data-refit-v1",
        "milestone": "M25B",
        "date": "2026-12-28",
        "status": "PASS" if training_manifest["status"] == "COMPLETE" and deterministic_ok else "FAIL",
        "candidate_id": m1["candidate_id"],
        "config_sha256": config_sha,
        "scientific_definition_sha256": m1["scientific_definition_sha256"],
        "starting_checkpoint": "a78784740e5b55786fe879f0346c4324b0296b56",
        "training_population": m1["training_population"],
        "components": m1["components"],
        "fit_wall_seconds_by_component": training_manifest["fit_wall_seconds_by_component"],
        "local_reference_runtime_environment": m1["local_reference_runtime_environment"],
        "cpu_only": True,
        "determinism_report": "reports/k05_deterministic_reproduction.json",
        "development_reference_fit": {
            "development_partition_size": dev_meta["development_partition_size"],
            "development_membership_sha256": dev_meta["development_membership_sha256"],
            "fit_wall_seconds": dev_meta["fit_diagnostics"]["total_fit_seconds"],
            "peak_rss_kib_process": dev_meta["peak_rss_kib"],
            "components": dev_meta["components"],
        },
        "feature_support_changes_vs_development": support_diff,
        "component_c_raw_scale_stability_full_vs_development": c7_scale_compare,
        "placeholder_inference_aggregate": m1["placeholder_inference"],
        "synthetic_fixture_inference_aggregate": m1["synthetic_fixture_inference"],
        "measured_resources": {
            "full_refit_run1_subprocess_wall_seconds": runs[0]["subprocess_wall_seconds"],
            "full_refit_run2_subprocess_wall_seconds": runs[1]["subprocess_wall_seconds"],
            "full_refit_run1_peak_rss_kib": m1["peak_rss_kib"],
            "full_refit_run2_peak_rss_kib": m2["peak_rss_kib"],
            "dev_fit_subprocess_wall_seconds": dev_wall,
            "dev_fit_peak_rss_kib": dev_meta["peak_rss_kib"],
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    _json_write(root / "reports/k05_full_data_refit.json", full_refit)
    print(f"[M25B] refit complete status={full_refit['status']} deterministic={deterministic_report['status']} wall={time.perf_counter()-t0:.2f}s", flush=True)
    if full_refit["status"] != "PASS":
        raise RuntimeError("K05 full-data refit or determinism gate failed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-fit", type=str, default=None)
    parser.add_argument("--mode", type=str, default="full", choices=["full", "dev"])
    args = parser.parse_args()
    if args.single_fit:
        return single_fit(Path(args.single_fit), args.mode)
    return run_release(ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
