"""Local authoritative K06 pipeline worker for cross-environment and parity checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from novartis_pfs.deployment.k06_pipeline import (
    K06_COMPONENT_ORDER,
    K06PipelineError,
    K06TemporalIntegrityError,
    fit_k06_training_artifact,
    k06_inspect_native_environment,
    k06_scientific_definition_sha256,
    load_k06_config,
    predict_k06_inference,
    verify_k06_native_runtime,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _component_meta(comp: Any) -> dict[str, Any]:
    return {
        "component_id": comp.component_id,
        "m23_component_id": comp.m23_component_id,
        "family": comp.family,
        "model_kind": comp.model_kind,
        "raw_feature_columns": list(comp.raw_feature_columns),
        "raw_feature_count": len(comp.raw_feature_columns),
        "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
        "encoded_feature_count": len(comp.encoded_feature_columns or ()),
        "model_params": dict(comp.model_params),
        "model_fingerprint": comp.model_fingerprint,
        "projection_fingerprint": comp.projection_fingerprint,
        "coefficient_fingerprint": comp.coefficient_fingerprint,
        "training_reference_fingerprint": comp.training_reference_fingerprint,
        "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
        "normalization_mode": comp.normalization_mode,
        "training_raw_prediction_count": int(len(comp.training_raw_predictions)),
        "categorical_columns": list(comp.categorical_columns or ()),
        "diagnostics": {
            k: comp.diagnostics.get(k) for k in (
                "convergence_status", "num_boost_round", "iterations", "optimizer_success",
                "objective_value", "gradient_l2_norm", "k06_preprocessor_fingerprint",
                "k06_raw_feature_names_sha256", "k06_raw_missingness_mask_sha256",
                "k06_raw_matrix_values_sha256", "k06_raw_missing_cell_count",
                "k06_encoded_feature_names_sha256", "k06_encoded_matrix_values_sha256",
                "k06_rare_encoder_fingerprint", "k06_scaler_fingerprint",
                "k06_projected_design_shape", "k06_training_coefficient_l2_norm",
                "k06_toxicity_factory_state_sha256", "k06_projection_B_shape",
                "k06_projection_B_sha256", "k06_coefficient_sha256",
                "k06_projection_rank_x", "k06_projection_rank_z", "k06_projection_rank_w",
                "k06_projection_rank_z_parallel", "k06_projection_rank_z_residual",
            )
        },
        "projection_stats": {
            k: comp.projection_stats.get(k) for k in (
                "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                "B_shape", "B_max_abs_entry", "B_condition_number_retained",
                "x_rank_cutoff", "residual_rank_cutoff", "orthogonality_abs_tol_pass",
            )
        } if comp.projection_stats is not None else {},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fixture-manifest", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--verify-native", action="store_true")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.fixture_manifest).read_text(encoding="utf-8"))
    config, config_sha = load_k06_config(args.config)
    scientific = k06_scientific_definition_sha256(config)
    env_info = k06_inspect_native_environment()
    runtime_verification = verify_k06_native_runtime(config) if args.verify_native else None
    t0 = time.perf_counter()
    artifact = fit_k06_training_artifact(data_root=manifest["data_root"], k06_config=config, full_data_mode=True)
    fit_wall = time.perf_counter() - t0
    train_arrays: dict[str, np.ndarray] = {}
    components_meta: dict[str, Any] = {}
    for cid in K06_COMPONENT_ORDER:
        comp = artifact.components[cid]
        tag = comp.m23_component_id
        components_meta[cid] = _component_meta(comp)
        train_arrays[f"{tag}__training_raw_predictions"] = np.asarray(comp.training_raw_predictions, dtype=np.float64)
        if comp.training_reference_sorted is not None:
            train_arrays[f"{tag}__training_reference_sorted"] = np.asarray(comp.training_reference_sorted, dtype=np.float64)
        if comp.projection_B is not None:
            train_arrays[f"{tag}__projection_B"] = np.asarray(comp.projection_B, dtype=np.float64)
        if comp.coefficient_array is not None:
            train_arrays[f"{tag}__coefficient_array"] = np.asarray(comp.coefficient_array, dtype=np.float64)
    np.savez_compressed(outdir / "training_arrays.npz", **train_arrays)
    local_meta: dict[str, Any] = {
        "environment": env_info,
        "runtime_verification": runtime_verification,
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific,
        "training_population": {
            "total_patients": int(artifact.training_target_counts["n_patients"]),
            "observed_events": int(artifact.training_target_counts["events"]),
            "right_censored_observations": int(artifact.training_target_counts["censored"]),
            "study_type_counts": dict(artifact.training_study_type_counts),
            "training_membership_sha256": artifact.training_membership_sha256,
            "training_file_hashes_verified": bool(artifact.training_file_hashes_verified),
            "temporal_validation_status": artifact.temporal_audit["status"],
        },
        "fit_diagnostics": dict(artifact.fit_diagnostics),
        "treatment_lineage": dict(artifact.treatment_lineage),
        "fit_wall_seconds": float(fit_wall),
        "components": components_meta,
        "fixtures": {},
    }
    for fx in manifest["fixtures"]:
        name = str(fx["name"])
        expect_reject = bool(fx.get("expect_reject", False))
        rec: dict[str, Any] = {"name": name, "expect_reject": expect_reject}
        try:
            result = predict_k06_inference(artifact, fx["inference_root"], inference_split=str(fx.get("split", "test")))
            if expect_reject:
                rec["status"] = "FAILED_UNEXPECTED_SUCCESS"
                rec["error_type"] = None
                _write_json(outdir / f"fixture_{name}.json", rec)
                continue
            order_ids = list(result.original_order_ids)
            arrays: dict[str, np.ndarray] = {
                "original_order_ids": np.asarray(order_ids, dtype=str),
                "ensemble_predictions": np.asarray(result.ensemble_predictions, dtype=np.float64),
            }
            for cid in K06_COMPONENT_ORDER:
                tag = artifact.components[cid].m23_component_id
                arrays[f"{tag}__raw_predictions"] = np.asarray(result.component_raw_predictions[cid], dtype=np.float64)
                arrays[f"{tag}__n07_scores"] = np.asarray(result.component_normalized_or_n07_scores[cid], dtype=np.float64)
            np.savez_compressed(outdir / f"fixture_{name}.npz", **arrays)
            rec.update({
                "status": "PASS",
                "inference_patient_count": int(len(order_ids)),
                "inference_ids_sha256": hashlib.sha256(("\n".join(order_ids) + "\n").encode("utf-8")).hexdigest(),
                "validation_summary": dict(result.validation_summary),
                "component_inference_diagnostics": dict(result.component_inference_diagnostics),
                "arrays_file": f"fixture_{name}.npz",
            })
        except Exception as exc:  # noqa: BLE001
            rec["error_type"] = type(exc).__name__
            rec["error_message"] = str(exc)[:800]
            if expect_reject and isinstance(exc, K06TemporalIntegrityError):
                rec["status"] = "REJECTED"
            else:
                rec["status"] = "FAILED"
        _write_json(outdir / f"fixture_{name}.json", rec)
        local_meta["fixtures"][name] = rec
    local_meta["process_wall_seconds"] = float(time.perf_counter() - t0)
    local_meta["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    local_meta["training_arrays_file"] = "training_arrays.npz"
    _write_json(outdir / "local_result.json", local_meta)
    print(json.dumps({
        "status": "PASS",
        "environment_python": env_info["python_version"],
        "fixtures": {k: v.get("status") for k, v in local_meta["fixtures"].items()},
        "fit_wall_seconds": round(fit_wall, 3),
        "peak_rss_kib": local_meta["peak_rss_kib"],
    }, sort_keys=True))
    return 0 if all(v.get("status") in ("PASS", "REJECTED") for v in local_meta["fixtures"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
