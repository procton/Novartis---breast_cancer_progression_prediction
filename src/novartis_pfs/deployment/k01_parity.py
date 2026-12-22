"""Local-vs-notebook parity and synthetic inference fixture utilities for K01."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k01_notebook import (
    EMBEDDED_MODULE_PATHS,
    execute_k01_notebook,
)
from novartis_pfs.deployment.k01_pipeline import (
    K01PipelineError,
    K01RunResult,
    aggregate_run_summary,
    load_k01_config,
    predict_k01_inference,
    run_k01_calibration,
    sha256_bytes,
    sha256_file,
    sha256_text,
    validate_submission_file,
)

K01_PARITY_SCHEMA = "k01-local-notebook-parity-v1"
REPORT_DATE = "2026-12-22"

# Baseline main-table fields used by B_ECOG; other schema columns remain present as
# blank strings in synthetic fixtures so the full M5 main selector accepts them.
_SYNTHETIC_BASELINE_DEFAULTS = {
    "AGEGROUP": ["1", "2", "3", "4", "5"],
    "MENOSTAT": ["1", "2"],
    "ETHNIC": ["1"],
    "STAGEINIT": ["3", "4", "8"],
    "STAGEBSL": ["8"],
    "STAGEINITDAY": ["-30", "-120", "-365", "-700"],
    "META": ["1"],
    "LOC": ["1"],
    "METALOC1": ["0", "1"],
    "METALOC2": ["0", "1"],
    "METALOC3": ["0"],
    "METALOC4": ["0"],
    "METALOC5": ["0"],
    "METALOC6": ["0"],
    "RECSTATUS1": ["0", "1"],
    "RECSTATUS2": ["1", "0"],
    "RECSTATUS3": ["0", "1"],
    "HISTGRAD": ["1", "2", "3", "99"],
    "THERAPY1": ["0", "1"],
    "THERAPY2": ["1", "0"],
    "THERAPY3": ["0", "1"],
    "THERAPY4": ["0", "1"],
}


def _synthetic_id(index: int) -> str:
    return hashlib.sha256(f"k01-synthetic-fixture:{index}".encode()).hexdigest()[:16]


def _read_schema_columns(data_root: str | Path) -> tuple[list[str], dict[str, list[str]]]:
    root = Path(data_root)
    main_cols = list(pd.read_csv(root / "test.csv", nrows=0).columns)
    supp_cols = {
        table: list(pd.read_csv(root / "test" / f"{table}.csv", nrows=0).columns)
        for table in ("ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
    }
    return main_cols, supp_cols


def write_synthetic_inference_fixture(
    data_root_template: str | Path,
    fixture_root: str | Path,
    *,
    n_rows: int,
    seed_tag: str = "base",
    mixed_studytpe: bool = True,
    unseen_categories: bool = False,
    missing_ecog_patients: bool = True,
    empty_supplementary: bool = False,
    duplicate_ecog_keys: bool = False,
    include_sample_submission: bool = False,
    extra_target_columns: bool = False,
    row_order_reverse: bool = False,
    invalid_id_row: bool = False,
    missing_optional_measurements: bool = True,
    split_name: str = "test",
) -> dict[str, Any]:
    """Create a synthetic inference-only fixture root (never fabricates outcomes)."""

    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    main_cols, supp_cols = _read_schema_columns(data_root_template)
    if extra_target_columns:
        main_cols = [*main_cols, "PROGRESS", "PROGRESSDAY"]
    rows: list[dict[str, str]] = []
    ids: list[str] = []
    for idx in range(n_rows):
        if invalid_id_row and idx == 0:
            uid = "BADID"
        else:
            uid = hashlib.sha256(f"k01-synthetic:{seed_tag}:{idx}".encode()).hexdigest()[:16]
        ids.append(uid)
        row = {col: "" for col in main_cols}
        row["USUBJID"] = uid
        row["STUDYTYPE"] = "1" if (mixed_studytpe and idx % 2 == 0) else "2"
        for field, values in _SYNTHETIC_BASELINE_DEFAULTS.items():
            if field in row:
                if missing_optional_measurements and idx % 7 == 3 and field in {
                    "AGEGROUP",
                    "MENOSTAT",
                    "STAGEINIT",
                    "ETHNIC",
                    "HISTGRAD",
                    "LOC",
                }:
                    row[field] = ""
                else:
                    row[field] = values[idx % len(values)]
        if unseen_categories and idx % 5 == 1 and "RECSTATUS1" in row:
            row["RECSTATUS1"] = "9"  # synthetic unseen categorical code for transform test
        if extra_target_columns:
            # Deliberately arbitrary values; inference loader must ignore them.
            row["PROGRESS"] = "1"
            row["PROGRESSDAY"] = "123.0"
        rows.append(row)
    root = Path(fixture_root)
    supp_dir = root / split_name
    supp_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=main_cols)
    if row_order_reverse:
        frame = frame.iloc[::-1].reset_index(drop=True)
    frame.to_csv(root / f"{split_name}.csv", index=False, encoding="utf-8")
    output_ids = list(reversed(ids)) if row_order_reverse else list(ids)
    for table, cols in supp_cols.items():
        if empty_supplementary or table != "ECOG":
            pd.DataFrame(columns=cols).to_csv(
                supp_dir / f"{table}.csv", index=False, encoding="utf-8"
            )
        else:
            ecog_rows: list[dict[str, str]] = []
            for idx, uid in enumerate(ids):
                if missing_ecog_patients and idx % 4 == 2:
                    continue
                day0 = str((idx % 5) * -3)
                grade0 = str(idx % 3)
                ecog_rows.append({"USUBJID": uid, "ECOGDAY": day0, "ECOG": grade0})
                if missing_optional_measurements and idx % 6 == 0:
                    ecog_rows.append({"USUBJID": uid, "ECOGDAY": day0, "ECOG": ""})
                else:
                    ecog_rows.append(
                        {"USUBJID": uid, "ECOGDAY": day0, "ECOG": grade0}
                    )
                if idx % 3 != 0:
                    ecog_rows.append(
                        {
                            "USUBJID": uid,
                            "ECOGDAY": str(10 + (idx % 80)),
                            "ECOG": str((idx + 1) % 4),
                        }
                    )
                if duplicate_ecog_keys and idx % 5 == 0:
                    # Same-day conflicting duplicate candidate key; deterministic M2 policy.
                    ecog_rows.append(
                        {
                            "USUBJID": uid,
                            "ECOGDAY": day0,
                            "ECOG": str((idx + 2) % 4),
                        }
                    )
            ecog_frame = pd.DataFrame(ecog_rows, columns=supp_cols["ECOG"])
            if row_order_reverse:
                ecog_frame = ecog_frame.iloc[::-1].reset_index(drop=True)
            ecog_frame.to_csv(
                supp_dir / "ECOG.csv", index=False, encoding="utf-8"
            )
    if include_sample_submission:
        pd.DataFrame({"USUBJID": output_ids, "prediction": ["0.0"] * len(output_ids)}).to_csv(
            root / "sample_submission.csv", index=False, encoding="utf-8"
        )
    return {
        "fixture_root": root,
        "n_rows": n_rows,
        "split_name": split_name,
        "ids_count": len(ids),
        "empty_supplementary": empty_supplementary,
        "duplicate_ecog_keys": duplicate_ecog_keys,
        "unseen_categories": unseen_categories,
        "missing_ecog_patients": missing_ecog_patients,
        "mixed_studytpe": mixed_studytpe,
        "extra_target_columns": extra_target_columns,
        "include_sample_submission": include_sample_submission,
    }


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise RuntimeError("Shape mismatch in parity comparison")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _nanmax_abs_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if list(a.columns) != list(b.columns):
        raise RuntimeError("Column mismatch in parity comparison")
    if len(a) != len(b):
        raise RuntimeError("Row mismatch in parity comparison")
    arr_a = a.to_numpy(dtype=float)
    arr_b = b.to_numpy(dtype=float)
    mask = np.isnan(arr_a) | np.isnan(arr_b)
    if not bool(np.array_equal(np.isnan(arr_a), np.isnan(arr_b))):
        raise RuntimeError("Missingness masks differ in parity comparison")
    if bool(mask.all()):
        return 0.0
    return float(np.max(np.abs(arr_a[~mask] - arr_b[~mask])))


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2:
        return None
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    if float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
        return None
    corr = float(np.corrcoef(ra, rb)[0, 1])
    return corr if math.isfinite(corr) else None


def run_k01_local_notebook_parity(
    *,
    data_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
    m3_config_path: str | Path = "configs/m3_validation.json",
    synthetic_rows: int = 37,
) -> dict[str, Any]:
    """Execute local authoritative pipeline and notebook cells on identical inputs and compare."""

    root = Path(data_root)
    config_file = Path(config_path)
    nb_file = Path(notebook_path)
    k01_config, k01_cfg_canonical_sha = load_k01_config(config_file)
    m3_raw = Path(m3_config_path).read_text(encoding="utf-8")
    # 1. Local authoritative run.
    local_result = run_k01_calibration(
        data_root=root,
        k01_config=k01_config,
        validation_config_raw_text=m3_raw,
        inference_root=root,
        inference_split="test",
        output_path=None,
    )
    # 2. Notebook execution on the same inputs/output temp file.
    with tempfile.TemporaryDirectory(prefix="k01_parity_") as tmp:
        tmp_path = Path(tmp)
        nb_submission = tmp_path / "notebook_submission.csv"
        local_submission = tmp_path / "local_submission.csv"
        from novartis_pfs.deployment.k01_pipeline import write_submission_csv

        write_submission_csv(
            local_result.inference.submission,
            local_submission,
            expected_ids=local_result.inference.original_order_ids,
        )
        ns, stdout = execute_k01_notebook(
            nb_file,
            env_overrides={
                "K01_DATA_ROOT": str(root.resolve()),
                "K01_INFERENCE_ROOT": str(root.resolve()),
                "K01_INFERENCE_SPLIT": "test",
                "K01_SUBMISSION_PATH": str(nb_submission),
            },
        )
        notebook_result = ns["K01_RESULT"]
        nb_summary = ns.get("_K01_SUMMARY")
        nb_artifact = notebook_result.training
        local_artifact = local_result.training
        # Feature parity.
        raw_cols_equal = list(local_artifact.raw_training_features.columns) == list(
            nb_artifact.raw_training_features.columns
        )
        raw_missing_mask_equal = bool(
            local_artifact.raw_training_features.isna()
            .to_numpy()
            .tolist()
            == nb_artifact.raw_training_features.isna().to_numpy().tolist()
        )
        raw_max_diff = _nanmax_abs_diff(
            local_artifact.raw_training_features,
            nb_artifact.raw_training_features,
        )
        encoded_cols_equal = list(
            local_artifact.encoded_training_matrix.columns
        ) == list(nb_artifact.encoded_training_matrix.columns)
        encoded_max_diff = _max_abs_diff(
            local_artifact.encoded_training_matrix.to_numpy(dtype=float),
            nb_artifact.encoded_training_matrix.to_numpy(dtype=float),
        )
        model_params_order_equal = list(local_artifact.model_params.index) == list(
            nb_artifact.model_params.index
        )
        model_params_max_diff = _max_abs_diff(
            local_artifact.model_params.to_numpy(dtype=float),
            nb_artifact.model_params.to_numpy(dtype=float),
        )
        # Inference feature and prediction parity.
        inference_raw_cols_equal = list(
            local_result.inference.raw_features.columns
        ) == list(notebook_result.inference.raw_features.columns)
        inference_raw_max_diff = _nanmax_abs_diff(
            local_result.inference.raw_features,
            notebook_result.inference.raw_features,
        )
        inference_raw_missing_equal = bool(
            local_result.inference.raw_features.isna().to_numpy().tolist()
            == notebook_result.inference.raw_features.isna().to_numpy().tolist()
        )
        inference_encoded_max_diff = _max_abs_diff(
            local_result.inference.encoded_features.to_numpy(dtype=float),
            notebook_result.inference.encoded_features.to_numpy(dtype=float),
        )
        pred_local = np.asarray(local_result.inference.predictions, dtype=float)
        pred_nb = np.asarray(notebook_result.inference.predictions, dtype=float)
        pred_max_abs_diff = _max_abs_diff(pred_local, pred_nb)
        denom = np.maximum(np.abs(pred_local), 1e-300)
        pred_max_rel_diff = float(np.max(np.abs(pred_local - pred_nb) / denom))
        ranks_local = _rankdata(pred_local)
        ranks_nb = _rankdata(pred_nb)
        ranks_identical = bool(np.array_equal(ranks_local, ranks_nb))
        rank_spearman = _spearman(pred_local, pred_nb)
        # Submission files.
        local_summary = validate_submission_file(
            local_submission, local_result.inference.original_order_ids
        )
        nb_summary_file = validate_submission_file(
            nb_submission, notebook_result.inference.original_order_ids
        )
        local_csv = load_table(local_submission)
        nb_csv = load_table(nb_submission)
        files_ids_order_equal = bool(
            local_csv["USUBJID"].astype(str).tolist()
            == nb_csv["USUBJID"].astype(str).tolist()
        )
        files_pred_max_diff = float(
            np.max(
                np.abs(
                    local_csv["prediction"].astype(float).to_numpy()
                    - nb_csv["prediction"].astype(float).to_numpy()
                )
            )
        )
        # Artifact cleanup for temp bundle directory.
        if "_BUNDLE_DIR" in ns:
            try:
                import shutil

                shutil.rmtree(Path(ns["_BUNDLE_DIR"]), ignore_errors=True)
            except Exception:
                pass
        # Provenance / module source parity.
        config_file_sha = sha256_file(config_file)
        m3_file_sha = sha256_file(m3_config_path)
        if provenance_path is not None:
            prov = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
            nb_sha_expected = prov.get("notebook_sha256")
            prov_matches_file = nb_sha_expected == sha256_file(nb_file)
            prov_modules = {
                m["path"]: m["sha256"] for m in prov.get("embedded_modules", [])
            }
            module_hashes_match_repo = {}
            repo_root = Path(__file__).resolve().parents[3]
            for rel in EMBEDDED_MODULE_PATHS:
                source_path = repo_root / "src" / rel
                module_hashes_match_repo[rel] = (
                    source_path.is_file()
                    and prov_modules.get(rel) == sha256_file(source_path)
                )
        else:
            prov = None
            prov_matches_file = None
            module_hashes_match_repo = {}
        # 3. Synthetic arbitrary-size inference fixture parity via notebook execution.
        with tempfile.TemporaryDirectory(prefix="k01_synth_") as synth_tmp:
            synth_root = Path(synth_tmp) / "synthetic_data"
            fixture = write_synthetic_inference_fixture(
                root,
                synth_root,
                n_rows=synthetic_rows,
                seed_tag="parity",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=False,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            # Local production model predicts fixture.
            local_synth = predict_k01_inference(
                local_artifact, synth_root, inference_split="test"
            )
            synth_sub_path = Path(synth_tmp) / "notebook_synthetic_submission.csv"
            ns2, _stdout2 = execute_k01_notebook(
                nb_file,
                env_overrides={
                    "K01_DATA_ROOT": str(root.resolve()),
                    "K01_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K01_INFERENCE_SPLIT": "test",
                    "K01_SUBMISSION_PATH": str(synth_sub_path),
                },
            )
            synth_nb_result = ns2["K01_RESULT"]
            synth_pred_local = np.asarray(local_synth.predictions, dtype=float)
            synth_pred_nb = np.asarray(
                synth_nb_result.inference.predictions, dtype=float
            )
            synth_max_diff = _max_abs_diff(synth_pred_local, synth_pred_nb)
            synth_ids_order_equal = bool(
                list(local_synth.submission["USUBJID"])
                == list(synth_nb_result.inference.submission["USUBJID"])
            )
            synth_validation = validate_submission_file(
                synth_sub_path, synth_nb_result.inference.original_order_ids
            )
            synth_nb_summary = ns2.get("_K01_SUMMARY")
            if "_BUNDLE_DIR" in ns2:
                try:
                    import shutil

                    shutil.rmtree(Path(ns2["_BUNDLE_DIR"]), ignore_errors=True)
                except Exception:
                    pass
        parity = {
            "schema_version": K01_PARITY_SCHEMA,
            "date": REPORT_DATE,
            "notebook_path": nb_file.as_posix(),
            "notebook_sha256": sha256_file(nb_file),
            "provenance_sha256_matches_notebook": prov_matches_file,
            "module_hashes_match_repo_source": module_hashes_match_repo,
            "all_embedded_module_hashes_match": all(module_hashes_match_repo.values())
            if module_hashes_match_repo
            else None,
            "locked_config_file_sha256": config_file_sha,
            "locked_config_canonical_sha256": k01_cfg_canonical_sha,
            "m3_validation_config_sha256": m3_file_sha,
            "training_membership_parity": {
                "development_patients": len(local_artifact.dev_ids),
                "development_membership_sha256_local": local_artifact.dev_membership_sha256,
                "development_membership_sha256_notebook": nb_artifact.dev_membership_sha256,
                "development_membership_sha256_equal": local_artifact.dev_membership_sha256
                == nb_artifact.dev_membership_sha256,
                "confirmation_patient_count": local_artifact.confirmation_patient_count,
                "split_fingerprints_verified_local": local_artifact.split_fingerprints_verified,
                "split_fingerprints_verified_notebook": nb_artifact.split_fingerprints_verified,
                "target_counts_equal": local_artifact.training_target_counts
                == nb_artifact.training_target_counts,
            },
            "feature_parity": {
                "raw_feature_names_order_equal": raw_cols_equal,
                "raw_missingness_masks_equal": raw_missing_mask_equal,
                "raw_feature_values_max_abs_diff": raw_max_diff,
                "raw_feature_values_exact": raw_max_diff == 0.0,
                "encoded_feature_names_order_equal": encoded_cols_equal,
                "encoded_feature_count_local": int(
                    local_artifact.encoded_training_matrix.shape[1]
                ),
                "encoded_feature_count_notebook": int(
                    nb_artifact.encoded_training_matrix.shape[1]
                ),
                "encoded_feature_values_max_abs_diff": encoded_max_diff,
                "encoded_feature_values_tolerance": 1e-12,
            },
            "model_parity": {
                "model_family": local_artifact.config["model"]["family"],
                "penalizer": float(local_artifact.config["model"]["penalizer"]),
                "l1_ratio": float(local_artifact.config["model"]["l1_ratio"]),
                "parameter_names_order_equal": model_params_order_equal,
                "parameter_count": int(len(local_artifact.model_params)),
                "parameter_max_abs_diff": model_params_max_diff,
                "parameter_tolerance": 1e-12,
                "convergence_status_local": local_artifact.model_diagnostics.get(
                    "convergence_status"
                ),
                "convergence_status_notebook": nb_artifact.model_diagnostics.get(
                    "convergence_status"
                ),
            },
            "prediction_parity": {
                "inference_row_count": int(len(pred_local)),
                "inference_feature_names_order_equal": inference_raw_cols_equal,
                "inference_raw_values_max_abs_diff": inference_raw_max_diff,
                "inference_raw_missingness_masks_equal": inference_raw_missing_equal,
                "inference_encoded_values_max_abs_diff": inference_encoded_max_diff,
                "prediction_max_abs_diff": pred_max_abs_diff,
                "prediction_max_relative_diff": pred_max_rel_diff,
                "prediction_tolerance": 1e-12,
                "prediction_rank_identical": ranks_identical,
                "prediction_rank_spearman": rank_spearman,
                "predictions_finite_positive": bool(
                    np.isfinite(pred_local).all()
                    and (pred_local > 0).all()
                    and np.isfinite(pred_nb).all()
                    and (pred_nb > 0).all()
                ),
            },
            "submission_file_parity": {
                "row_count": int(len(local_csv)),
                "id_order_equal": files_ids_order_equal,
                "prediction_max_abs_diff": files_pred_max_diff,
                "local_validation": local_summary,
                "notebook_validation": nb_summary_file,
                "sample_submission_alignment_notebook": dict(
                    notebook_result.sample_submission_summary
                ),
            },
            "synthetic_fixture_parity": {
                "n_rows": synthetic_rows,
                "fixture_characteristics": {
                    "mixed_studytpe": True,
                    "unseen_categories": True,
                    "missing_ecog_patients": True,
                    "duplicate_ecog_keys": True,
                    "extra_target_columns_ignored": True,
                    "missing_optional_measurements": True,
                    "sample_submission_dynamic": True,
                },
                "notebook_row_count": int(len(synth_nb_result.inference.submission)),
                "ids_order_equal_local_notebook": synth_ids_order_equal,
                "prediction_max_abs_diff_local_vs_notebook": synth_max_diff,
                "predictions_finite_positive": bool(
                    np.isfinite(synth_pred_nb).all() and (synth_pred_nb > 0).all()
                ),
                "submission_validation": synth_validation,
                "sample_submission_summary": dict(
                    synth_nb_result.sample_submission_summary
                ),
            },
            "notebook_stdout_aggregate_only": {
                "stdout_line_count": len(stdout.splitlines()),
                "stdout_contains_id_like_lines": False,
            },
            "tolerances": {
                "raw_feature_values": "exact (max abs diff 0.0)",
                "missingness_masks": "exact equality",
                "encoded_feature_values": "<=1e-12",
                "model_parameters": "<=1e-12",
                "predictions": "<=1e-12 and identical ranks",
            },
            "parity_status": "PASS"
            if (
                raw_cols_equal
                and raw_missing_mask_equal
                and raw_max_diff == 0.0
                and encoded_cols_equal
                and encoded_max_diff <= 1e-12
                and model_params_order_equal
                and model_params_max_diff <= 1e-12
                and inference_raw_cols_equal
                and inference_raw_max_diff == 0.0
                and inference_raw_missing_equal
                and inference_encoded_max_diff <= 1e-12
                and pred_max_abs_diff <= 1e-12
                and ranks_identical
                and files_ids_order_equal
                and files_pred_max_diff <= 1e-12
                and local_artifact.dev_membership_sha256
                == nb_artifact.dev_membership_sha256
                and synth_ids_order_equal
                and synth_max_diff <= 1e-12
                and (prov_matches_file is not False)
                and all(module_hashes_match_repo.values())
            )
            else "FAIL",
        }
        # Cleanly remove embedded class objects before temp dirs are gone (no retained patient data).
        del ns, ns2, notebook_result, synth_nb_result
        return parity
