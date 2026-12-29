#!/usr/bin/env python3
"""Standalone clean-process executor for the generated human-readable K06 notebook.

This worker intentionally imports only the Python standard library and executes
the notebook's plain-Python cells directly in a fresh namespace. It never adds
the local project repository to sys.path or imports novartis_pfs, so successful
execution independently verifies that the notebook is self-contained. Private
arrays are saved only under the caller's ignored output directory; stdout/status
metadata contain aggregate information only.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _truncate(text: str, limit: int = 1200) -> str:
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--inference-root", required=True)
    parser.add_argument("--inference-split", default="test")
    parser.add_argument("--submission-path", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--expect-reject", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    notebook_path = Path(args.notebook)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    saved_env = {}
    overrides = {
        "K06_DATA_ROOT": str(Path(args.data_root).resolve()),
        "K06_INFERENCE_ROOT": str(Path(args.inference_root).resolve()),
        "K06_INFERENCE_SPLIT": args.inference_split,
        "K06_SUBMISSION_PATH": str(Path(args.submission_path).resolve()),
    }
    for key, value in overrides.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = value
    namespace: dict[str, Any] = {"__name__": "__main__"}
    stdout_buffer = io.StringIO()
    start = time.perf_counter()
    error_type = None
    error_message = None
    status = "PASS"
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            for idx, source in enumerate(code_cells):
                code = compile(source, f"<k06-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
    except Exception as exc:  # noqa: BLE001 - worker records actionable failure evidence
        error_type = type(exc).__name__
        error_message = _truncate(str(exc))
        status = "REJECTED" if args.expect_reject else "FAILED"
        if args.expect_reject and error_type != "K06TemporalIntegrityError":
            status = "FAILED"
            error_message = "Expected K06TemporalIntegrityError but got " + error_type + ": " + error_message
    finally:
        wall = float(time.perf_counter() - start)
        for key, old in saved_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

    stdout_text = stdout_buffer.getvalue()
    if args.expect_reject:
        if status == "REJECTED":
            status = "REJECTED" if error_type == "K06TemporalIntegrityError" else "FAILED"
        elif status == "PASS":
            status = "FAILED_UNEXPECTED_SUCCESS"
    else:
        if status == "PASS":
            required_markers = [
                "K06_RUNTIME_VERIFIED", "K06_TRAINING_COMPLETE",
                "K06_TREATMENT_NEUTRALITY_VERIFIED", "K06_INFERENCE_COMPLETE",
                "K06_SUBMISSION_VALIDATED",
            ]
            missing = [m for m in required_markers if m not in stdout_text]
            if missing or namespace.get("K06_RUN_RESULT") is None:
                status = "FAILED"
                error_type = "NotebookMarkerOrResultMissing"
                error_message = "Missing markers: " + ",".join(missing)
            elif not Path(args.submission_path).is_file():
                status = "FAILED"
                error_type = "SubmissionFileMissing"
                error_message = "Notebook did not write expected submission file"

    meta: dict[str, Any] = {
        "status": status,
        "expect_reject": bool(args.expect_reject),
        "error_type": error_type,
        "error_message": error_message,
        "wall_seconds": wall,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "stdout": stdout_text,
        "stdout_markers": {
            m: (m in stdout_text)
            for m in (
                "K06_RUNTIME_VERIFIED", "K06_TRAINING_COMPLETE",
                "K06_TREATMENT_NEUTRALITY_VERIFIED", "K06_INFERENCE_COMPLETE",
                "K06_SUBMISSION_VALIDATED", "K06_NOTEBOOK_EXECUTION_COMPLETE",
            )
        },
        "local_project_import_present_in_sys_modules": bool(
            any(name == "novartis_pfs" or name.startswith("novartis_pfs.") for name in sys.modules)
        ),
        "submission_file_exists_after_execution": Path(args.submission_path).is_file(),
        "python_version": sys.version.split()[0],
        "outputs_written": [],
    }
    if status == "PASS" and not args.expect_reject:
        np = namespace.get("np")
        if np is None:
            meta["status"] = "FAILED"
            meta["error_type"] = "NumpyNamespaceMissing"
        else:
            artifact = namespace["K06_TRAINING_ARTIFACT"]
            inference = namespace["K06_INFERENCE_RESULT"]
            components_meta: dict[str, Any] = {}
            train_arrays: dict[str, Any] = {}
            for cid in artifact.components:
                comp = artifact.components[cid]
                tag = comp.m23_component_id
                comp_meta = {
                    "component_id": cid,
                    "m23_component_id": tag,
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
                        k: comp.diagnostics.get(k)
                        for k in (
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
                        k: comp.projection_stats.get(k)
                        for k in (
                            "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                            "B_shape", "B_max_abs_entry", "B_condition_number_retained",
                            "x_rank_cutoff", "residual_rank_cutoff", "orthogonality_abs_tol_pass",
                        )
                        if comp.projection_stats is not None
                    },
                }
                components_meta[cid] = comp_meta
                train_arrays[f"{tag}__training_raw_predictions"] = np.asarray(comp.training_raw_predictions, dtype=np.float64)
                if comp.training_reference_sorted is not None:
                    train_arrays[f"{tag}__training_reference_sorted"] = np.asarray(comp.training_reference_sorted, dtype=np.float64)
                if comp.projection_B is not None:
                    train_arrays[f"{tag}__projection_B"] = np.asarray(comp.projection_B, dtype=np.float64)
                if comp.coefficient_array is not None:
                    train_arrays[f"{tag}__coefficient_array"] = np.asarray(comp.coefficient_array, dtype=np.float64)
                if comp.coefficient_names is not None:
                    comp_meta["coefficient_names"] = list(comp.coefficient_names)
            order_ids = list(inference.original_order_ids)
            infer_arrays: dict[str, Any] = {
                "original_order_ids": np.asarray(order_ids, dtype=str),
                "ensemble_predictions": np.asarray(inference.ensemble_predictions, dtype=np.float64),
            }
            for cid in artifact.components:
                tag = artifact.components[cid].m23_component_id
                infer_arrays[f"{tag}__raw_predictions"] = np.asarray(inference.component_raw_predictions[cid], dtype=np.float64)
                infer_arrays[f"{tag}__n07_scores"] = np.asarray(inference.component_normalized_or_n07_scores[cid], dtype=np.float64)
            arrays_file = outdir / "arrays.npz"
            np.savez_compressed(arrays_file, **train_arrays, **infer_arrays)
            meta["outputs_written"].append(str(arrays_file))
            meta.update({
                "runtime_verification": {
                    k: namespace["K06_RUNTIME_VERIFICATION"].get(k)
                    for k in (
                        "status", "runtime_profile_id", "runtime_profile_version", "python_version",
                        "distribution_versions", "imported_module_versions", "module_paths",
                        "xgboost_distribution_name", "xgboost_distribution_version",
                    )
                },
                "runtime_api_checks_passed": bool(
                    namespace["K06_RUNTIME_VERIFICATION"].get("backend_probe", {}).get("all_required_api_checks_passed")
                ),
                "cpu_backend_verified": bool(
                    namespace["K06_RUNTIME_VERIFICATION"].get("backend_probe", {}).get("cpu_execution_verified")
                ),
                "scientific_definition_sha256": namespace.get("K06_SCIENTIFIC_DEFINITION_SHA256"),
                "locked_config_file_sha256": namespace.get("_EXPECTED_K06_CONFIG_FILE_SHA256"),
                "training_population": dict(artifact.training_target_counts),
                "training_study_type_counts": dict(artifact.training_study_type_counts),
                "training_membership_sha256": artifact.training_membership_sha256,
                "training_file_hashes_verified": bool(artifact.training_file_hashes_verified),
                "temporal_validation_status": artifact.temporal_audit.get("status"),
                "fit_diagnostics": dict(artifact.fit_diagnostics),
                "treatment_lineage": dict(artifact.treatment_lineage),
                "components": components_meta,
                "inference_patient_count": int(len(order_ids)),
                "validation_summary": dict(inference.validation_summary),
                "component_inference_diagnostics": dict(inference.component_inference_diagnostics),
                "submission_summary": dict(namespace.get("K06_SUBMISSION_SUMMARY", {})),
                "sample_submission_summary": dict(namespace.get("K06_SAMPLE_SUBMISSION_SUMMARY", {})),
                "aggregate_summary_present": bool(namespace.get("_aggregate_summary")),
            })
            # Aggregate-only dataset fingerprint (never expose patient IDs in metadata reports).
            import hashlib
            meta["inference_ids_sha256"] = hashlib.sha256(("\n".join(order_ids) + "\n").encode("utf-8")).hexdigest()
            try:
                import pandas as pd  # not needed; keep namespace untouched
            except Exception:
                pass
    elif status == "REJECTED":
        # Record that no submission should have been produced and no local package was imported.
        meta["expected_rejection"] = True
    elif status == "PASS" and args.expect_reject:
        meta["status"] = "FAILED_UNEXPECTED_SUCCESS"
    _atomic_json(outdir / "result.json", meta)
    print(json.dumps({
        "status": meta["status"],
        "error_type": meta.get("error_type"),
        "wall_seconds": round(meta["wall_seconds"], 3),
        "peak_rss_kib": meta["peak_rss_kib"],
        "local_project_import_present": meta["local_project_import_present_in_sys_modules"],
    }, sort_keys=True))
    if meta["status"] in ("PASS", "REJECTED"):
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
