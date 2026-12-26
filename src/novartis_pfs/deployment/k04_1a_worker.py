"""Isolated subprocess worker for K04.1a reference/native compatibility verification.

Runs unchanged K04 or K04.1a local/notebook pipelines in a selected interpreter
environment and writes private aggregate arrays/metadata for parity comparison.
No patient identifiers or predictions are printed to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from novartis_pfs.deployment.k03_pipeline import (
    sha256_file,
    validate_sample_submission_alignment,
    validate_submission_file,
    write_submission_csv,
)
from novartis_pfs.deployment.k04_1a_notebook import execute_k04_1a_notebook
from novartis_pfs.deployment.k04_1a_pipeline import (
    fit_k04_1a_full_data_model,
    inspect_native_environment,
    load_k04_1a_config,
    predict_k04_1a_inference,
    verify_k04_1a_native_runtime,
)
from novartis_pfs.deployment.k04_pipeline import (
    fit_k04_full_data_model,
    load_k04_config,
    predict_k04_inference,
)


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _save_training_artifact(
    artifact: Any,
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> None:
    components: dict[str, Any] = {}
    for cid in artifact.component_order:
        comp = artifact.components[cid]
        raw = comp.raw_training_features
        encoded = comp.encoded_training_matrix
        pre = comp.preprocessor
        raw_numeric = raw.astype(float).to_numpy(dtype=np.float64)
        arrays[f"train_raw__{cid}"] = np.ascontiguousarray(raw_numeric, dtype="<f8")
        arrays[f"train_raw_missing__{cid}"] = np.asarray(raw.isna().to_numpy(), dtype=np.bool_)
        arrays[f"train_enc__{cid}"] = np.ascontiguousarray(
            encoded.to_numpy(dtype=np.float64), dtype="<f8"
        )
        arrays[f"train_ref__{cid}"] = np.ascontiguousarray(
            np.asarray(comp.training_reference_scores, dtype=np.float64), dtype="<f8"
        )
        arrays[f"train_normref__{cid}"] = np.ascontiguousarray(
            np.asarray(comp.normalizer.reference_sorted, dtype=np.float64), dtype="<f8"
        )
        record = {
            "component_id": comp.component_id,
            "m7_candidate_id": comp.m7_candidate_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "feature_space": comp.feature_space,
            "blocks": list(comp.blocks) if comp.blocks is not None else None,
            "policy": comp.policy,
            "raw_feature_columns": list(comp.raw_feature_columns),
            "encoded_feature_columns": list(pre.encoded_feature_names),
            "model_params": dict(comp.model_params),
            "model_diagnostics": dict(comp.model_diagnostics),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": dict(comp.training_reference_stats),
            "normalizer_metadata": dict(comp.normalizer_metadata),
            "preprocessor_manifest": dict(comp.preprocessor_manifest),
            "preprocessing_state": {
                "numeric_medians": {str(k): float(v) for k, v in pre._numeric_medians.items()},
                "means": {str(k): float(v) for k, v in pre._means.items()},
                "scales": {str(k): float(v) for k, v in pre._scales.items()},
                "numeric_bounds": {
                    str(k): [float(x) for x in v] for k, v in dict(getattr(pre, "_numeric_bounds", {})).items()
                },
                "categorical_levels": {
                    str(k): [str(x) for x in v]
                    for k, v in dict(getattr(pre, "_categorical_levels", {})).items()
                },
                "dummy_level_by_col": {
                    str(k): [str(v[0]), str(v[1])]
                    for k, v in dict(getattr(pre, "_dummy_level_by_col", {})).items()
                },
                "missing_indicator_by_feature": {
                    str(k): v for k, v in dict(pre._missing_indicator_by_feature).items()
                },
                "categorical_missing_level_by_feature": {
                    str(k): v for k, v in dict(pre._categorical_missing_level_by_feature).items()
                },
                "encoded_origin_raw": dict(pre._encoded_origin_raw),
                "encoded_kind": dict(pre._encoded_kind),
                "raw_dropped": dict(pre._raw_dropped),
                "encoded_dropped": dict(pre._encoded_dropped),
            },
        }
        if cid == "component_c_rank_transfer":
            coef = comp.model.coef_
            if hasattr(coef, "to_dict"):
                names = [str(k) for k in coef.index]
                values = [float(v) for v in coef.to_numpy(dtype=float)]
            else:
                names = list(comp.model.feature_columns)
                values = [float(v) for v in np.asarray(coef, dtype=float).reshape(-1)]
            record["linear_coefficient_names"] = names
            arrays["train_coef__component_c_rank_transfer"] = np.ascontiguousarray(
                np.asarray(values, dtype=float), dtype="<f8"
            )
        components[cid] = record
    meta["training"] = {
        "component_order": list(artifact.component_order),
        "training_membership_sha256": artifact.training_membership_sha256,
        "training_target_counts": dict(artifact.training_target_counts),
        "training_study_type_counts": dict(artifact.training_study_type_counts),
        "training_file_hashes_verified": artifact.training_file_hashes_verified,
        "training_file_sha256": dict(artifact.training_file_sha256),
        "previously_held_out_confirmation_patients_absorbed": int(
            artifact.previously_held_out_confirmation_patients_absorbed
        ),
        "in_sample_concordance_computed": artifact.in_sample_concordance_computed,
        "historical_confirmation_estimate_not_independent_for_k04": (
            artifact.historical_confirmation_estimate_not_independent_for_k04
        ),
        "components": components,
    }


def _save_inference_result(
    inference: Any,
    cohort_name: str,
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    cohort_root: str,
) -> None:
    prefix = f"inf__{cohort_name}"
    for cid, comp in inference.components.items():
        raw = comp.raw_features
        arrays[f"{prefix}__raw__{cid}"] = np.ascontiguousarray(
            raw.astype(float).to_numpy(dtype=np.float64), dtype="<f8"
        )
        arrays[f"{prefix}__raw_missing__{cid}"] = np.asarray(raw.isna().to_numpy(), dtype=np.bool_)
        arrays[f"{prefix}__enc__{cid}"] = np.ascontiguousarray(
            comp.encoded_features.to_numpy(dtype=np.float64), dtype="<f8"
        )
        arrays[f"{prefix}__raw_pred__{cid}"] = np.ascontiguousarray(
            np.asarray(comp.raw_predictions, dtype=np.float64), dtype="<f8"
        )
        arrays[f"{prefix}__norm_pred__{cid}"] = np.ascontiguousarray(
            np.asarray(comp.normalized_predictions, dtype=np.float64), dtype="<f8"
        )
    arrays[f"{prefix}__ensemble"] = np.ascontiguousarray(
        np.asarray(inference.ensemble_predictions, dtype=np.float64), dtype="<f8"
    )
    sample = validate_sample_submission_alignment(cohort_root, inference.original_order_ids)
    meta.setdefault("cohorts", {})[cohort_name] = {
        "row_count": int(len(inference.original_order_ids)),
        "original_order_ids": list(inference.original_order_ids),
        "raw_feature_columns": {
            cid: list(comp.raw_feature_columns) for cid, comp in inference.components.items()
        },
        "encoded_feature_columns": {
            cid: list(comp.encoded_features.columns) for cid, comp in inference.components.items()
        },
        "normalizer_metadata": {
            cid: dict(comp.normalizer_metadata) for cid, comp in inference.components.items()
        },
        "validation_summary": dict(inference.validation_summary),
        "sample_submission_summary": sample,
    }


def _write_and_validate_submission(inference: Any, path: Path) -> dict[str, Any]:
    write_submission_csv(inference.submission, path, expected_ids=inference.original_order_ids)
    summary = validate_submission_file(path, inference.original_order_ids)
    summary.pop("submission_path", None)
    return summary


def run_worker(
    *,
    mode: str,
    repo_root: Path,
    data_root: Path,
    config_path: Path,
    notebook_path: Path | None,
    cohorts: Mapping[str, str],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "mode": mode,
        "python_executable": sys.executable,
        "environment_inspection": inspect_native_environment(),
        "cohort_roots": dict(cohorts),
    }
    timings: dict[str, Any] = {}
    if mode == "reference_local":
        config, config_sha = load_k04_config(config_path)
        t0 = time.perf_counter()
        artifact = fit_k04_full_data_model(data_root=data_root, k04_config=config)
        fit_wall = time.perf_counter() - t0
        meta["config_path"] = "configs/k04_full_data_refit.json"
        meta["config_sha256"] = config_sha
        _save_training_artifact(artifact, arrays, meta)
        for name, root in cohorts.items():
            inference = predict_k04_inference(artifact, root, inference_split="test")
            _save_inference_result(inference, name, arrays, meta, cohort_root=root)
            val = _write_and_validate_submission(
                inference, output_dir / f"reference_local__{name}_submission.csv"
            )
            meta["cohorts"][name]["submission_file_validation"] = val
        timings["fit_wall_seconds"] = float(fit_wall)
    elif mode in {"native_local", "native_notebook"}:
        config, config_sha = load_k04_1a_config(config_path)
        if mode == "native_local":
            t0 = time.perf_counter()
            artifact = fit_k04_1a_full_data_model(data_root=data_root, k04_1a_config=config)
            fit_wall = time.perf_counter() - t0
            runtime_verification = dict(artifact.runtime_profile_verification)
            meta["config_path"] = "configs/k04_1a_kaggle_native_runtime.json"
            meta["config_sha256"] = config_sha
            meta["runtime_verification"] = runtime_verification
            _save_training_artifact(artifact, arrays, meta)
            for name, root in cohorts.items():
                inference = predict_k04_1a_inference(artifact, root, inference_split="test")
                _save_inference_result(inference, name, arrays, meta, cohort_root=root)
                val = _write_and_validate_submission(
                    inference, output_dir / f"native_local__{name}_submission.csv"
                )
                meta["cohorts"][name]["submission_file_validation"] = val
            timings["fit_wall_seconds"] = float(fit_wall)
        else:
            if notebook_path is None:
                raise RuntimeError("native_notebook mode requires notebook_path")
            notebook_runs: dict[str, Any] = {}
            all_submission_validations: dict[str, Any] = {}
            for idx, (name, root) in enumerate(cohorts.items()):
                submission_path = output_dir / f"native_notebook__{name}_submission.csv"
                t0 = time.perf_counter()
                ns, stdout = execute_k04_1a_notebook(
                    notebook_path,
                    env_overrides={
                        "K04_1A_DATA_ROOT": str(data_root.resolve()),
                        "K04_1A_INFERENCE_ROOT": str(Path(root).resolve()),
                        "K04_1A_INFERENCE_SPLIT": "test",
                        "K04_1A_SUBMISSION_PATH": str(submission_path),
                    },
                )
                wall = time.perf_counter() - t0
                result = ns["K04_1A_RESULT"]
                runtime_verification = dict(ns["K04_1A_RUNTIME_VERIFICATION"])
                meta["runtime_verification"] = runtime_verification
                meta["config_path"] = "configs/k04_1a_kaggle_native_runtime.json"
                meta["config_sha256"] = config_sha
                all_submission_validations[name] = _write_and_validate_submission(
                    result.inference, submission_path
                )
                _save_inference_result(result.inference, name, arrays, meta, cohort_root=root)
                meta["cohorts"][name]["submission_file_validation"] = all_submission_validations[name]
                training_summary = {
                    "training_membership_sha256": result.training.training_membership_sha256,
                    "training_target_counts": dict(result.training.training_target_counts),
                    "training_study_type_counts": dict(result.training.training_study_type_counts),
                    "component_model_fingerprints": {
                        cid: result.training.components[cid].model_fingerprint
                        for cid in result.training.component_order
                    },
                    "component_training_reference_fingerprints": {
                        cid: result.training.components[cid].training_reference_fingerprint
                        for cid in result.training.component_order
                    },
                }
                diagnostic_lines = [
                    line
                    for line in stdout.splitlines()
                    if line.startswith(("DEPENDENCY_DIAGNOSTIC ", "NATIVE_RUNTIME_DIAGNOSTIC "))
                ]
                notebook_runs[name] = {
                    "wall_seconds": float(wall),
                    "training_summary": training_summary,
                    "runtime_verification_status": runtime_verification.get("status"),
                    "runtime_profile_id": runtime_verification.get("runtime_profile_id"),
                    "xgboost_distribution_name": runtime_verification.get("xgboost_distribution_name"),
                    "xgboost_module_version": runtime_verification.get("xgboost_module_version"),
                    "stdout_line_count": len(stdout.splitlines()),
                    "stdout_diagnostic_lines": diagnostic_lines,
                    "stdout_contains_patient_identifiers": any(
                        pid in stdout for pid in result.inference.original_order_ids
                    ),
                    "submission_file_validation": all_submission_validations[name],
                    "_first_run_result_training_metadata": training_summary if idx == 0 else None,
                    "_result_training_object_name": name if idx == 0 else None,
                }
                if idx == 0:
                    _save_training_artifact(result.training, arrays, meta)
                del ns, result
            meta["notebook_runs"] = notebook_runs
            timings["notebook_run_wall_seconds"] = {
                name: float(rec["wall_seconds"]) for name, rec in notebook_runs.items()
            }
            timings["notebook_total_wall_seconds"] = float(
                sum(rec["wall_seconds"] for rec in notebook_runs.values())
            )
    else:
        raise RuntimeError(f"Unsupported worker mode: {mode}")
    # Remove helper private key duplicates; notebook_runs training_summary already enough.
    if "notebook_runs" in meta:
        for rec in meta["notebook_runs"].values():
            rec.pop("_first_run_result_training_metadata", None)
            rec.pop("_result_training_object_name", None)
    meta["timings"] = timings
    meta["process_peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    meta["completed"] = True
    _atomic_write_text(output_dir / "meta.json", json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    np.savez_compressed(output_dir / "arrays.npz", **arrays)
    return {
        "mode": mode,
        "status": "PASS",
        "cohort_count": len(cohorts),
        "training_patients": meta.get("training", {}).get("training_target_counts", {}).get("n_patients"),
        "process_peak_rss_kb": meta["process_peak_rss_kb"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["reference_local", "native_local", "native_notebook"])
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--notebook", default=None)
    parser.add_argument("--cohorts-json", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cohorts = json.loads(Path(args.cohorts_json).read_text(encoding="utf-8"))
    result = run_worker(
        mode=args.mode,
        repo_root=Path(args.repo_root),
        data_root=Path(args.data_root),
        config_path=Path(args.config),
        notebook_path=Path(args.notebook) if args.notebook else None,
        cohorts={str(k): str(v) for k, v in cohorts.items()},
        output_dir=Path(args.output_dir),
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
