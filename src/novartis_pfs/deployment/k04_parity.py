"""Local-vs-notebook parity, invariance and dynamic-cohort verification for K04."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_parity import (
    _array_max_abs_diff,
    _compare_component_inference,
    _compare_inference_pair,
    _copy_fixture_variant,
    _frame_numeric_compare,
    _map_max_abs_diff,
    _normalizer_reference_max_abs_diff,
    _predictions_by_id,
    _rankdata,
    _sanitize_validation,
    _spearman,
)
from novartis_pfs.deployment.k04_notebook import (
    build_k04_notebook,
    execute_k04_notebook,
    K04_MAX_NOTEBOOK_SIZE_BYTES,
)
from novartis_pfs.deployment.k04_pipeline import (
    K04InferenceResult,
    K04RunResult,
    load_k04_config,
    predict_k04_inference,
    run_k04_calibration,
    sha256_file,
    validate_submission_file,
    write_submission_csv,
)

K04_PARITY_SCHEMA = "k04-local-notebook-parity-v1"
REPORT_DATE = "2026-12-25"
PARITY_NUMERIC_TOLERANCE = 1e-12
_COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)


def _compare_component_training_k04(left: Any, right: Any) -> dict[str, Any]:
    raw_names_equal, raw_missing_equal, raw_max_diff, raw_shapes_equal = (
        _frame_numeric_compare(left.raw_training_features, right.raw_training_features)
    )
    enc_names_equal, enc_missing_equal, enc_max_diff, enc_shapes_equal = (
        _frame_numeric_compare(left.encoded_training_matrix, right.encoded_training_matrix)
    )
    normalizer_ref_diff = _normalizer_reference_max_abs_diff(left, right)
    params_equal = dict(left.model_params) == dict(right.model_params)
    diagnostics_equal = dict(left.model_diagnostics) == dict(right.model_diagnostics)
    id_fields_equal = all(
        getattr(left, field) == getattr(right, field)
        for field in (
            "component_id",
            "m7_candidate_id",
            "family",
            "model_kind",
            "feature_space",
            "blocks",
            "policy",
        )
    )
    ref_stats_equal = dict(left.training_reference_stats) == dict(right.training_reference_stats)
    normalizer_meta_equal = dict(left.normalizer_metadata) == dict(right.normalizer_metadata)
    preprocessor_meta_equal = dict(left.preprocessor_manifest) == dict(right.preprocessor_manifest)
    passes = bool(
        id_fields_equal
        and raw_shapes_equal
        and raw_names_equal
        and raw_missing_equal
        and raw_max_diff == 0.0
        and enc_shapes_equal
        and enc_names_equal
        and enc_missing_equal
        and enc_max_diff is not None
        and enc_max_diff <= PARITY_NUMERIC_TOLERANCE
        and params_equal
        and diagnostics_equal
        and left.model_fingerprint == right.model_fingerprint
        and left.training_reference_fingerprint == right.training_reference_fingerprint
        and ref_stats_equal
        and normalizer_meta_equal
        and normalizer_ref_diff == 0.0
        and preprocessor_meta_equal
    )
    return {
        "component_identity_equal": id_fields_equal,
        "raw_feature_names_order_equal": raw_names_equal,
        "raw_missingness_masks_equal": raw_missing_equal,
        "raw_feature_values_max_abs_diff": raw_max_diff,
        "raw_feature_values_exact": raw_max_diff == 0.0,
        "raw_training_shape_left": list(left.raw_training_features.shape),
        "raw_training_shape_right": list(right.raw_training_features.shape),
        "encoded_feature_names_order_equal": enc_names_equal,
        "encoded_missingness_masks_equal": enc_missing_equal,
        "encoded_feature_values_max_abs_diff": enc_max_diff,
        "encoded_feature_count_left": int(left.encoded_training_matrix.shape[1]),
        "encoded_feature_count_right": int(right.encoded_training_matrix.shape[1]),
        "model_params_equal": params_equal,
        "model_params_left": dict(left.model_params),
        "model_params_right": dict(right.model_params),
        "model_diagnostics_equal": diagnostics_equal,
        "model_diagnostics_left": dict(left.model_diagnostics),
        "model_diagnostics_right": dict(right.model_diagnostics),
        "model_fingerprint_left": left.model_fingerprint,
        "model_fingerprint_right": right.model_fingerprint,
        "model_fingerprint_equal": left.model_fingerprint == right.model_fingerprint,
        "training_reference_fingerprint_left": left.training_reference_fingerprint,
        "training_reference_fingerprint_right": right.training_reference_fingerprint,
        "training_reference_fingerprint_equal": (
            left.training_reference_fingerprint == right.training_reference_fingerprint
        ),
        "training_reference_stats_equal": ref_stats_equal,
        "training_reference_stats_left": dict(left.training_reference_stats),
        "training_reference_stats_right": dict(right.training_reference_stats),
        "normalizer_metadata_equal": normalizer_meta_equal,
        "normalizer_reference_sorted_max_abs_diff": normalizer_ref_diff,
        "preprocessor_manifest_equal": preprocessor_meta_equal,
        "component_pair_passes": passes,
    }


def _compare_training_artifacts_k04(left: Any, right: Any) -> dict[str, Any]:
    membership = {
        "training_patients_left": int(left.training_target_counts["n_patients"]),
        "training_patients_right": int(right.training_target_counts["n_patients"]),
        "training_membership_sha256_left": left.training_membership_sha256,
        "training_membership_sha256_right": right.training_membership_sha256,
        "training_membership_sha256_equal": (
            left.training_membership_sha256 == right.training_membership_sha256
        ),
        "training_target_counts_left": dict(left.training_target_counts),
        "training_target_counts_right": dict(right.training_target_counts),
        "training_target_counts_equal": left.training_target_counts == right.training_target_counts,
        "training_study_type_counts_left": dict(left.training_study_type_counts),
        "training_study_type_counts_right": dict(right.training_study_type_counts),
        "training_study_type_counts_equal": left.training_study_type_counts == right.training_study_type_counts,
        "training_file_hashes_verified_left": left.training_file_hashes_verified,
        "training_file_hashes_verified_right": right.training_file_hashes_verified,
        "training_file_sha256_equal": left.training_file_sha256 == right.training_file_sha256,
        "previously_held_out_confirmation_patients_absorbed_left": int(left.previously_held_out_confirmation_patients_absorbed),
        "previously_held_out_confirmation_patients_absorbed_right": int(right.previously_held_out_confirmation_patients_absorbed),
        "in_sample_concordance_computed_left": left.in_sample_concordance_computed,
        "in_sample_concordance_computed_right": right.in_sample_concordance_computed,
        "historical_confirmation_estimate_not_independent_left": left.historical_confirmation_estimate_not_independent_for_k04,
        "historical_confirmation_estimate_not_independent_right": right.historical_confirmation_estimate_not_independent_for_k04,
    }
    membership["membership_passes"] = bool(
        membership["training_patients_left"] == membership["training_patients_right"] == 1146
        and membership["training_target_counts_left"] == membership["training_target_counts_right"] == {"n_patients": 1146, "events": 606, "censored": 540}
        and membership["training_membership_sha256_equal"]
        and membership["training_target_counts_equal"]
        and membership["training_study_type_counts_equal"]
        and membership["training_study_type_counts_left"] == {"2": 1146}
        and membership["training_file_hashes_verified_left"] is True
        and membership["training_file_hashes_verified_right"] is True
        and membership["training_file_sha256_equal"]
        and membership["previously_held_out_confirmation_patients_absorbed_left"] == 172
        and membership["previously_held_out_confirmation_patients_absorbed_right"] == 172
        and membership["in_sample_concordance_computed_left"] is False
        and membership["in_sample_concordance_computed_right"] is False
        and membership["historical_confirmation_estimate_not_independent_left"] is True
        and membership["historical_confirmation_estimate_not_independent_right"] is True
    )
    comps = {
        cid: _compare_component_training_k04(left.components[cid], right.components[cid])
        for cid in _COMPONENT_IDS
    }
    return {
        "training_membership": membership,
        "component_training_parity": comps,
        "locked_config_equal": left.config == right.config,
        "training_pair_passes": bool(
            membership["membership_passes"]
            and all(v["component_pair_passes"] for v in comps.values())
            and left.config == right.config
        ),
    }


def _compare_run_pair_k04(
    left: K04RunResult,
    right: K04RunResult,
    *,
    left_csv_path: Path,
    right_csv_path: Path,
) -> dict[str, Any]:
    training = _compare_training_artifacts_k04(left.training, right.training)
    inference = _compare_inference_pair(
        left_inference=left.inference,
        right_inference=right.inference,
        left_csv_path=left_csv_path,
        right_csv_path=right_csv_path,
        expected_ids=left.inference.original_order_ids,
    )
    pair_passes = bool(
        training["training_pair_passes"]
        and inference["pair_passes"]
        and left.inference.original_order_ids == right.inference.original_order_ids
    )
    return {
        "training_membership": training["training_membership"],
        "component_training_parity": training["component_training_parity"],
        "locked_config_equal": training["locked_config_equal"],
        "component_inference_parity": inference["component_inference_parity"],
        "ensemble_and_submission_parity": inference["ensemble_and_submission_parity"],
        "prediction_parity": inference["ensemble_and_submission_parity"],
        "submission_validation": {
            "authoritative_local_pipeline": left.submission_summary,
            "generated_k04_notebook": right.submission_summary,
        },
        "sample_submission_summaries": {
            "authoritative_local_pipeline": dict(left.sample_submission_summary),
            "generated_k04_notebook": dict(right.sample_submission_summary),
        },
        "tolerance": PARITY_NUMERIC_TOLERANCE,
        "pair_passes": pair_passes,
    }


def _compare_inference_pair_k04(
    *,
    left_inference: K04InferenceResult,
    right_inference: K04InferenceResult,
    left_csv_path: Path,
    right_csv_path: Path,
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    return _compare_inference_pair(
        left_inference=left_inference,
        right_inference=right_inference,
        left_csv_path=left_csv_path,
        right_csv_path=right_csv_path,
        expected_ids=expected_ids,
    )


def verify_k04_provenance_against_repo(
    *,
    repo_root: Path,
    notebook_path: Path,
    provenance_path: Path,
) -> dict[str, Any]:
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook_sha_matches = prov.get("notebook_sha256") == sha256_file(notebook_path)
    source_definitions = list(prov.get("source_definitions", []))
    all_files_match = True
    all_definitions_match = True
    all_present_in_cells = True
    all_cell_mappings_valid = True
    seen_cell_ids = {
        cell["id"]: (index, cell)
        for index, cell in enumerate(notebook.get("cells", []))
    }
    for entry in source_definitions:
        source_rel = entry["source_file"]
        source_path = repo_root / source_rel
        lines = source_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(
            lines[entry["source_line_start"] - 1 : entry["source_line_end"]]
        )
        definition_sha = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
        if sha256_file(source_path) != entry["source_file_sha256"]:
            all_files_match = False
        if definition_sha != entry["source_definition_sha256"]:
            all_definitions_match = False
        cell_index = entry["notebook_cell_index"]
        cell_id = entry["notebook_cell_id"]
        mapping = seen_cell_ids.get(cell_id)
        if (
            mapping is None
            or mapping[0] != cell_index
            or mapping[1].get("cell_type") != "code"
        ):
            all_cell_mappings_valid = False
            all_present_in_cells = False
        else:
            cell_source = "".join(mapping[1].get("source", []))
            if snippet not in cell_source:
                all_present_in_cells = False
        for equivalent in entry.get("equivalent_source_definitions", []):
            eq_path = repo_root / equivalent["source_file"]
            eq_lines = eq_path.read_text(encoding="utf-8").splitlines()
            eq_snippet = "\n".join(
                eq_lines[equivalent["source_line_start"] - 1 : equivalent["source_line_end"]]
            )
            if sha256_file(eq_path) != equivalent["source_file_sha256"]:
                all_files_match = False
            if hashlib.sha256(eq_snippet.encode("utf-8")).hexdigest() != equivalent["source_definition_sha256"]:
                all_definitions_match = False
    scan = prov.get("source_payload_policy", {}).get("notebook_cell_validation_scan", {})
    size_ok = (
        int(prov.get("notebook_size_bytes", 10**12)) <= K04_MAX_NOTEBOOK_SIZE_BYTES
        and len(notebook_path.read_bytes()) <= K04_MAX_NOTEBOOK_SIZE_BYTES
    )
    return {
        "schema_version": prov.get("schema_version"),
        "notebook_sha256_matches_file": notebook_sha_matches,
        "source_file_count": len(prov.get("source_provenance", {}).get("source_files", [])),
        "source_definition_count": len(source_definitions),
        "source_file_hashes_match_repo": all_files_match,
        "source_definition_hashes_match_repo": all_definitions_match,
        "source_definitions_present_verbatim_in_mapped_cells": all_present_in_cells,
        "source_definition_cell_mappings_valid": all_cell_mappings_valid,
        "readable_source_policy_scan_passed": bool(scan.get("no_prohibited_source_mechanisms") is True),
        "notebook_size_within_900000_bytes": size_ok,
        "notebook_size_bytes": len(notebook_path.read_bytes()),
        "notebook_sha256": prov.get("notebook_sha256"),
        "locked_config_file_sha256": prov.get("locked_config_file_sha256"),
        "starting_repository_commit": prov.get("starting_repository_commit"),
        "provenance_checks_passed": bool(
            notebook_sha_matches
            and all_files_match
            and all_definitions_match
            and all_present_in_cells
            and all_cell_mappings_valid
            and scan.get("no_prohibited_source_mechanisms") is True
            and size_ok
        ),
    }


def _training_parity_snapshot(local_art: Any, nb_art: Any) -> dict[str, Any]:
    return {
        "training_membership_passes": _compare_training_artifacts_k04(local_art, nb_art)[
            "training_pair_passes"
        ],
        "component_model_fingerprints_equal": {
            cid: local_art.components[cid].model_fingerprint
            == nb_art.components[cid].model_fingerprint
            for cid in _COMPONENT_IDS
        },
        "component_training_reference_fingerprints_equal": {
            cid: local_art.components[cid].training_reference_fingerprint
            == nb_art.components[cid].training_reference_fingerprint
            for cid in _COMPONENT_IDS
        },
    }


def run_k04_local_notebook_parity(
    *,
    data_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
    synthetic_rows: int = 37,
    structural_rows: int = 23,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute authoritative K04 local pipeline and generated notebook and compare."""

    root = Path(data_root)
    config_file = Path(config_path)
    nb_file = Path(notebook_path)
    resolved_repo_root = (
        Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    )
    k04_config, k04_cfg_canonical_sha = load_k04_config(config_file)

    local_result = run_k04_calibration(
        data_root=root,
        k04_config=k04_config,
        inference_root=root,
        inference_split="test",
        output_path=None,
    )
    all_stdout: list[str] = []
    all_ids: list[str] = list(local_result.inference.original_order_ids)
    with tempfile.TemporaryDirectory(prefix="k04_parity_") as tmp:
        tmp_path = Path(tmp)
        local_submission = tmp_path / "local_submission.csv"
        notebook_submission = tmp_path / "k04_notebook_submission.csv"
        write_submission_csv(
            local_result.inference.submission,
            local_submission,
            expected_ids=local_result.inference.original_order_ids,
        )
        notebook_ns, notebook_stdout = execute_k04_notebook(
            nb_file,
            env_overrides={
                "K04_DATA_ROOT": str(root.resolve()),
                "K04_INFERENCE_ROOT": str(root.resolve()),
                "K04_INFERENCE_SPLIT": "test",
                "K04_SUBMISSION_PATH": str(notebook_submission),
            },
        )
        all_stdout.append(notebook_stdout)
        notebook_result = notebook_ns["K04_RESULT"]
        file_validations = {
            "authoritative_local_pipeline": _sanitize_validation(
                validate_submission_file(local_submission, local_result.inference.original_order_ids)
            ),
            "generated_k04_notebook": _sanitize_validation(
                validate_submission_file(notebook_submission, notebook_result.inference.original_order_ids)
            ),
        }
        placeholder_comparison = _compare_run_pair_k04(
            local_result,
            notebook_result,
            left_csv_path=local_submission,
            right_csv_path=notebook_submission,
        )
        placeholder_training = _training_parity_snapshot(local_result.training, notebook_result.training)

        # Synthetic 37-row dynamic-cohort parity.
        with tempfile.TemporaryDirectory(prefix="k04_synth_") as synth_tmp:
            synth_tmp_path = Path(synth_tmp)
            synth_root = synth_tmp_path / "synthetic_data"
            write_synthetic_inference_fixture(
                root,
                synth_root,
                n_rows=synthetic_rows,
                seed_tag="k04_parity",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=False,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            local_synth = predict_k04_inference(local_result.training, synth_root, inference_split="test")
            all_ids.extend(list(local_synth.original_order_ids))
            local_synth_submission = synth_tmp_path / "local_synth_submission.csv"
            notebook_synth_submission = synth_tmp_path / "k04_synth_submission.csv"
            write_submission_csv(
                local_synth.submission,
                local_synth_submission,
                expected_ids=local_synth.original_order_ids,
            )
            synth_ns, synth_stdout = execute_k04_notebook(
                nb_file,
                env_overrides={
                    "K04_DATA_ROOT": str(root.resolve()),
                    "K04_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K04_INFERENCE_SPLIT": "test",
                    "K04_SUBMISSION_PATH": str(notebook_synth_submission),
                },
            )
            all_stdout.append(synth_stdout)
            notebook_synth_result = synth_ns["K04_RESULT"]
            expected_ids = list(local_synth.original_order_ids)
            synth_pair = _compare_inference_pair_k04(
                left_inference=local_synth,
                right_inference=notebook_synth_result.inference,
                left_csv_path=local_synth_submission,
                right_csv_path=notebook_synth_submission,
                expected_ids=expected_ids,
            )
            synth_training_parity = _training_parity_snapshot(
                local_result.training, notebook_synth_result.training
            )
            synthetic_fixture_parity = {
                "n_rows": synthetic_rows,
                "fixture_characteristics": {
                    "mixed_studytpe": True,
                    "unseen_categories": True,
                    "missing_ecog_patients": True,
                    "duplicate_ecog_keys": True,
                    "extra_target_columns_ignored": True,
                    "missing_optional_measurements": True,
                    "sample_submission_dynamic": True,
                    "sparse_supplementary_tables": True,
                },
                "pairwise_comparisons": {
                    "authoritative_local_vs_generated_k04_notebook": synth_pair,
                },
                "training_parity_during_synthetic_notebook_run": synth_training_parity,
                "notebook_sample_submission_summary": dict(notebook_synth_result.sample_submission_summary),
                "all_pairs_pass": bool(
                    synth_pair["pair_passes"]
                    and synth_training_parity["training_membership_passes"]
                    and all(synth_training_parity["component_model_fingerprints_equal"].values())
                    and all(
                        synth_training_parity["component_training_reference_fingerprints_equal"].values()
                    )
                ),
            }

            # Structural trial-missingness fixture: all supplementary tables empty and several files absent.
            structural_root = synth_tmp_path / "structural_missing"
            write_synthetic_inference_fixture(
                root,
                structural_root,
                n_rows=structural_rows,
                seed_tag="k04_structural",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=True,
                duplicate_ecog_keys=False,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            for table_name in ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"):
                missing_path = structural_root / "test" / table_name
                if missing_path.is_file():
                    missing_path.unlink()
            local_structural = predict_k04_inference(
                local_result.training, structural_root, inference_split="test"
            )
            all_ids.extend(list(local_structural.original_order_ids))
            local_structural_submission = synth_tmp_path / "local_structural_submission.csv"
            notebook_structural_submission = synth_tmp_path / "k04_structural_submission.csv"
            write_submission_csv(
                local_structural.submission,
                local_structural_submission,
                expected_ids=local_structural.original_order_ids,
            )
            structural_ns, structural_stdout = execute_k04_notebook(
                nb_file,
                env_overrides={
                    "K04_DATA_ROOT": str(root.resolve()),
                    "K04_INFERENCE_ROOT": str(structural_root.resolve()),
                    "K04_INFERENCE_SPLIT": "test",
                    "K04_SUBMISSION_PATH": str(notebook_structural_submission),
                },
            )
            all_stdout.append(structural_stdout)
            notebook_structural_result = structural_ns["K04_RESULT"]
            structural_ids = list(local_structural.original_order_ids)
            structural_pair = _compare_inference_pair_k04(
                left_inference=local_structural,
                right_inference=notebook_structural_result.inference,
                left_csv_path=local_structural_submission,
                right_csv_path=notebook_structural_submission,
                expected_ids=structural_ids,
            )
            structural_training = _training_parity_snapshot(
                local_result.training, notebook_structural_result.training
            )
            structural_parity = {
                "n_rows": structural_rows,
                "characteristics": {
                    "mixed_studytpe": True,
                    "unseen_categories": True,
                    "all_supplementary_tables_empty_or_absent": True,
                    "absent_supplementary_table_files": ["PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"],
                    "missing_table_files_treated_as_empty": True,
                    "patients_without_longitudinal_or_prior_history_records_preserved": True,
                    "sample_submission_dynamic": True,
                },
                "row_count_left": int(len(local_structural.original_order_ids)),
                "row_count_right": int(len(notebook_structural_result.inference.original_order_ids)),
                "pairwise_comparison": structural_pair,
                "training_parity_during_structural_notebook_run": structural_training,
                "all_pairs_pass": bool(
                    structural_pair["pair_passes"]
                    and structural_training["training_membership_passes"]
                    and all(structural_training["component_model_fingerprints_equal"].values())
                    and all(
                        structural_training["component_training_reference_fingerprints_equal"].values()
                    )
                ),
            }

            # Row-order invariance fixture: permuted test rows + shuffled supplementary tables.
            local_synth_map = _predictions_by_id(local_synth)
            row_order_a = synth_tmp_path / "row_order_a"
            row_order_b = synth_tmp_path / "row_order_b"
            permuted_ids = _copy_fixture_variant(
                synth_root,
                row_order_a,
                permutation_seed=29,
                shuffle_supplementary=False,
            )
            reversed_ids = list(reversed(permuted_ids))
            _copy_fixture_variant(
                synth_root,
                row_order_b,
                subset_ids=reversed_ids,
                shuffle_supplementary=True,
            )
            local_row_a = predict_k04_inference(local_result.training, row_order_a, inference_split="test")
            local_row_b = predict_k04_inference(local_result.training, row_order_b, inference_split="test")
            row_a_csv = synth_tmp_path / "local_row_a.csv"
            row_b_csv = synth_tmp_path / "local_row_b.csv"
            write_submission_csv(local_row_a.submission, row_a_csv, expected_ids=local_row_a.original_order_ids)
            write_submission_csv(local_row_b.submission, row_b_csv, expected_ids=local_row_b.original_order_ids)
            row_a_nb_csv = synth_tmp_path / "nb_row_a.csv"
            row_b_nb_csv = synth_tmp_path / "nb_row_b.csv"
            row_a_ns, row_a_stdout = execute_k04_notebook(
                nb_file,
                env_overrides={
                    "K04_DATA_ROOT": str(root.resolve()),
                    "K04_INFERENCE_ROOT": str(row_order_a.resolve()),
                    "K04_INFERENCE_SPLIT": "test",
                    "K04_SUBMISSION_PATH": str(row_a_nb_csv),
                },
            )
            row_b_ns, row_b_stdout = execute_k04_notebook(
                nb_file,
                env_overrides={
                    "K04_DATA_ROOT": str(root.resolve()),
                    "K04_INFERENCE_ROOT": str(row_order_b.resolve()),
                    "K04_INFERENCE_SPLIT": "test",
                    "K04_SUBMISSION_PATH": str(row_b_nb_csv),
                },
            )
            all_stdout.extend([row_a_stdout, row_b_stdout])
            row_a_result = row_a_ns["K04_RESULT"]
            row_b_result = row_b_ns["K04_RESULT"]
            row_order_parity = {
                "permuted_fixture": {
                    "row_count": len(permuted_ids),
                    "submission_order_matches_permuted_input": (
                        list(row_a_result.inference.original_order_ids) == permuted_ids
                        and list(local_row_a.original_order_ids) == permuted_ids
                    ),
                    "local_vs_notebook": _compare_inference_pair_k04(
                        left_inference=local_row_a,
                        right_inference=row_a_result.inference,
                        left_csv_path=row_a_csv,
                        right_csv_path=row_a_nb_csv,
                        expected_ids=permuted_ids,
                    ),
                    "notebook_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(row_a_result.inference), local_synth_map
                    ),
                    "local_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(local_row_a), local_synth_map
                    ),
                },
                "reverse_order_and_shuffled_tables": {
                    "row_count": len(reversed_ids),
                    "submission_order_matches_reversed_input": (
                        list(row_b_result.inference.original_order_ids) == reversed_ids
                        and list(local_row_b.original_order_ids) == reversed_ids
                    ),
                    "local_vs_notebook": _compare_inference_pair_k04(
                        left_inference=local_row_b,
                        right_inference=row_b_result.inference,
                        left_csv_path=row_b_csv,
                        right_csv_path=row_b_nb_csv,
                        expected_ids=reversed_ids,
                    ),
                    "notebook_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(row_b_result.inference), local_synth_map
                    ),
                    "local_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(local_row_b), local_synth_map
                    ),
                    "supplementary_tables_shuffled_independently": True,
                },
            }
            row_order_parity["all_checks_pass"] = bool(
                row_order_parity["permuted_fixture"]["submission_order_matches_permuted_input"]
                and row_order_parity["permuted_fixture"]["local_vs_notebook"]["pair_passes"]
                and row_order_parity["permuted_fixture"]["notebook_prediction_max_abs_diff_vs_original_row_order"] <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["permuted_fixture"]["local_prediction_max_abs_diff_vs_original_row_order"] <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["reverse_order_and_shuffled_tables"]["submission_order_matches_reversed_input"]
                and row_order_parity["reverse_order_and_shuffled_tables"]["local_vs_notebook"]["pair_passes"]
                and row_order_parity["reverse_order_and_shuffled_tables"]["notebook_prediction_max_abs_diff_vs_original_row_order"] <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["reverse_order_and_shuffled_tables"]["local_prediction_max_abs_diff_vs_original_row_order"] <= PARITY_NUMERIC_TOLERANCE
            )

            # Batch-composition invariance: deterministic subsets of the 37-row fixture.
            full_ids = list(local_synth.original_order_ids)
            batch_sizes = (1, 5, 11)
            batch_records: dict[str, Any] = {}
            batch_pairs_pass = True
            for size in batch_sizes:
                subset_ids = full_ids[:size]
                subset_root = synth_tmp_path / f"batch_{size}"
                _copy_fixture_variant(synth_root, subset_root, subset_ids=subset_ids)
                subset_local = predict_k04_inference(
                    local_result.training, subset_root, inference_split="test"
                )
                subset_local_csv = synth_tmp_path / f"local_batch_{size}.csv"
                write_submission_csv(subset_local.submission, subset_local_csv, expected_ids=subset_ids)
                subset_map = _predictions_by_id(subset_local)
                diff_vs_full = _map_max_abs_diff(
                    {pid: subset_map[pid] for pid in subset_ids},
                    {pid: local_synth_map[pid] for pid in subset_ids},
                )
                record = {
                    "batch_size": size,
                    "submission_order_matches_input": list(subset_local.original_order_ids) == subset_ids,
                    "prediction_max_abs_diff_vs_full_cohort_same_patients": diff_vs_full,
                    "component_norm_max_abs_diff_vs_full_cohort": {},
                }
                for cid in _COMPONENT_IDS:
                    part = subset_local.components[cid]
                    full = local_synth.components[cid]
                    part_map = {pid: float(val) for pid, val in zip(subset_ids, part.normalized_predictions)}
                    full_map = {pid: float(val) for pid, val in zip(full_ids, full.normalized_predictions)}
                    record["component_norm_max_abs_diff_vs_full_cohort"][cid] = _map_max_abs_diff(
                        part_map, {p: full_map[p] for p in subset_ids}
                    )
                batch_passed = bool(
                    record["submission_order_matches_input"]
                    and diff_vs_full <= PARITY_NUMERIC_TOLERANCE
                    and all(v <= PARITY_NUMERIC_TOLERANCE for v in record["component_norm_max_abs_diff_vs_full_cohort"].values())
                )
                record["batch_invariance_passes"] = batch_passed
                batch_pairs_pass = batch_pairs_pass and batch_passed
                batch_records[f"batch_{size}"] = record
            subset_size = 11
            subset_ids = full_ids[:subset_size]
            subset_root = synth_tmp_path / f"nb_batch_{subset_size}"
            _copy_fixture_variant(synth_root, subset_root, subset_ids=subset_ids)
            subset_local = predict_k04_inference(local_result.training, subset_root, inference_split="test")
            subset_local_csv = synth_tmp_path / "local_nb_batch_11.csv"
            subset_nb_csv = synth_tmp_path / "nb_batch_11.csv"
            write_submission_csv(subset_local.submission, subset_local_csv, expected_ids=subset_ids)
            subset_ns, subset_stdout = execute_k04_notebook(
                nb_file,
                env_overrides={
                    "K04_DATA_ROOT": str(root.resolve()),
                    "K04_INFERENCE_ROOT": str(subset_root.resolve()),
                    "K04_INFERENCE_SPLIT": "test",
                    "K04_SUBMISSION_PATH": str(subset_nb_csv),
                },
            )
            all_stdout.append(subset_stdout)
            subset_result = subset_ns["K04_RESULT"]
            batch_nb_pair = _compare_inference_pair_k04(
                left_inference=subset_local,
                right_inference=subset_result.inference,
                left_csv_path=subset_local_csv,
                right_csv_path=subset_nb_csv,
                expected_ids=subset_ids,
            )
            batch_composition = {
                "subsets_tested": list(batch_sizes),
                "full_cohort_size": synthetic_rows,
                "invariance_records": batch_records,
                "notebook_subset_comparison": {
                    "subset_size": subset_size,
                    "submission_order_matches_input": list(subset_result.inference.original_order_ids) == subset_ids,
                    "local_vs_notebook": batch_nb_pair,
                },
                "all_checks_pass": bool(
                    batch_pairs_pass
                    and batch_nb_pair["pair_passes"]
                    and list(subset_result.inference.original_order_ids) == subset_ids
                ),
            }

        if provenance_path is not None:
            prov_file = Path(provenance_path)
            provenance_check = verify_k04_provenance_against_repo(
                repo_root=resolved_repo_root,
                notebook_path=nb_file,
                provenance_path=prov_file,
            )
            provenance_sha = sha256_file(prov_file)
        else:
            provenance_check = {
                "schema_version": None,
                "notebook_sha256_matches_file": False,
                "provenance_checks_passed": False,
            }
            provenance_sha = None

        with tempfile.TemporaryDirectory(prefix="k04_regen_") as regen_tmp:
            regen_path = Path(regen_tmp) / "k04_regenerated.ipynb"
            regen_prov = build_k04_notebook(
                repo_root=resolved_repo_root,
                config_path=config_file,
                notebook_path=regen_path,
                provenance_path=None,
            )
            regenerated_sha = sha256_file(regen_path)
            deterministic_regeneration_matches = bool(
                regenerated_sha == sha256_file(nb_file)
                and regen_prov.get("notebook_sha256") == sha256_file(nb_file)
            )

        comparisons_pass = bool(placeholder_comparison["pair_passes"])
        all_patients_no_ids_in_stdout = all(
            all(pid not in stdout for pid in all_ids) for stdout in all_stdout
        )
        stdout_all = "\n".join(all_stdout)
        notebook_display = (
            nb_file.resolve().relative_to(resolved_repo_root.resolve()).as_posix()
            if nb_file.resolve().is_relative_to(resolved_repo_root.resolve())
            else nb_file.as_posix()
        )
        dependency_diagnostic_lines = [
            line for line in notebook_stdout.splitlines() if line.startswith("DEPENDENCY_DIAGNOSTIC ")
        ]
        result = {
            "schema_version": K04_PARITY_SCHEMA,
            "date": REPORT_DATE,
            "notebook_path": notebook_display,
            "notebook_sha256": sha256_file(nb_file),
            "notebook_size_bytes": nb_file.stat().st_size,
            "notebook_size_limit_bytes": K04_MAX_NOTEBOOK_SIZE_BYTES,
            "notebook_size_within_limit": nb_file.stat().st_size <= K04_MAX_NOTEBOOK_SIZE_BYTES,
            "new_notebook_provenance_sha256": provenance_sha,
            "new_notebook_provenance": provenance_check,
            "deterministic_regeneration": {
                "regenerated_notebook_sha256": regenerated_sha,
                "matches_committed_notebook": deterministic_regeneration_matches,
                "generator_version": regen_prov.get("generator_version"),
                "source_exporter_version": regen_prov.get("source_exporter_version"),
            },
            "locked_config_file_sha256": sha256_file(config_file),
            "locked_config_canonical_sha256": k04_cfg_canonical_sha,
            "placeholder_six_patient_comparison": {
                "row_count": len(local_result.inference.original_order_ids),
                "comparison": placeholder_comparison,
                "training_parity": placeholder_training,
                "all_pairs_pass": bool(
                    placeholder_comparison["pair_passes"]
                    and placeholder_training["training_membership_passes"]
                    and all(placeholder_training["component_model_fingerprints_equal"].values())
                    and all(
                        placeholder_training["component_training_reference_fingerprints_equal"].values()
                    )
                ),
            },
            "pairwise_comparisons": {
                "authoritative_local_vs_generated_k04_notebook": placeholder_comparison,
            },
            "submission_validation": file_validations,
            "sample_submission_summaries": {
                "authoritative_local_pipeline": dict(local_result.sample_submission_summary),
                "generated_k04_notebook": dict(notebook_result.sample_submission_summary),
            },
            "synthetic_fixture_parity": synthetic_fixture_parity,
            "structural_trial_missingness_parity": structural_parity,
            "row_order_invariance_parity": row_order_parity,
            "batch_composition_invariance_parity": batch_composition,
            "notebook_stdout_aggregate_only": {
                "stdout_run_count": len(all_stdout),
                "stdout_line_counts": [len(s.splitlines()) for s in all_stdout],
                "stdout_contains_patient_identifiers": not all_patients_no_ids_in_stdout,
                "stdout_contains_locked_candidate_id": "ENS_K02_XGBCOX_RANK" in stdout_all,
                "stdout_contains_training_counts_1146_606_540": all(
                    token in stdout_all for token in ("1146", "606", "540")
                ),
                "explicit_dependency_diagnostic_lines_present": len(dependency_diagnostic_lines) == 4,
                "dependency_diagnostic_lines": dependency_diagnostic_lines,
                "pinned_dependency_verification_message_present": "Pinned K04 runtime dependencies verified" in notebook_stdout,
            },
            "tolerances": {
                "raw_feature_values": "exact (max abs diff 0.0)",
                "missingness_masks": "exact equality",
                "encoded_feature_values": "<=1e-12",
                "training_membership": "exact fingerprint equality (all 1,146 patients)",
                "model_parameters_fingerprint_diagnostics": "exact equality",
                "training_reference_scores_fingerprint": "exact equality",
                "normalizer_reference_sorted": "exact equality (max abs diff 0.0)",
                "raw_component_predictions": "<=1e-12 and identical ranks",
                "ecdf_normalized_component_predictions": "<=1e-12 and identical ranks",
                "ensemble_predictions": "<=1e-12 and identical ranks",
                "submission_id_order": "exact order equality",
                "row_order_and_batch_invariance": "<=1e-12 same patient IDs",
            },
            "parity_status": "PASS"
            if (
                comparisons_pass
                and placeholder_training["training_membership_passes"]
                and synthetic_fixture_parity["all_pairs_pass"]
                and structural_parity["all_pairs_pass"]
                and row_order_parity["all_checks_pass"]
                and batch_composition["all_checks_pass"]
                and provenance_check.get("provenance_checks_passed") is True
                and deterministic_regeneration_matches
                and all_patients_no_ids_in_stdout
                and len(dependency_diagnostic_lines) == 4
            )
            else "FAIL",
        }
        return result
