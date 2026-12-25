from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_parity import _copy_fixture_variant
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_ORDER,
    SubmissionValidationError,
    load_k03_config,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.deployment.k04_notebook import execute_k04_notebook
from novartis_pfs.deployment.k04_parity import _compare_training_artifacts_k04
from novartis_pfs.deployment.k04_pipeline import (
    K04_ACCEPTED_K03_CONFIG_SHA256,
    K04_KAGGLE_INSTALL_DEPENDENCIES,
    K04_MAX_NOTEBOOK_SIZE_BYTES,
    K04_SCIENTIFIC_DEFINITION_SHA256,
    K04_STARTING_CHECKPOINT,
    K04_TRAINING_CENSORED,
    K04_TRAINING_EVENTS,
    K04_TRAINING_FILE_SHA256,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
    K04PipelineError,
    fit_k04_full_data_model,
    k04_scientific_definition_sha256,
    load_k04_config,
    load_k04_inference_sources,
    predict_k04_inference,
    verify_k04_training_file_integrity,
)
from novartis_pfs.features.m5_factory import load_m5_inference_sources

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k04_full_data_refit.json"
K03_CONFIG_PATH = REPO_ROOT / "configs" / "k03_calibration.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k04_full_data_three_family_ensemble.ipynb"
COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
K04_MODEL_FINGERPRINTS = {
    "component_a_aft_ecog": "7e75a2fe2a70cbdde216875f436da655c2a909d57eaa7b413728f96a69dd39d1",
    "component_b_xgbcox_ecog": "d789adc7d0d3be365b744971c0964834e0330e0cf3267bc0283484bd45bdf26f",
    "component_c_rank_transfer": "6db1fe315ab244b6084d15d07dc845214d94b737fba043f628924c1c9effb102",
}
K04_REF_FINGERPRINTS = {
    "component_a_aft_ecog": "1bbe0f821b6123312dce5091d0be1f90feb4b4f0aa6348f140d82fc991c6f1fa",
    "component_b_xgbcox_ecog": "a1fe1bb8a2f8b84acb22ec20e46d3e7e82de9e8b3394c8193c5b8ca592eb5066",
    "component_c_rank_transfer": "7435d785fb509ff1a0df90084488329c3c56a65df3f41ee5eb658f7cbcc7322e",
}


@pytest.fixture(scope="module")
def k04_config_bundle():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    return load_k04_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def k04_artifact(k04_config_bundle):
    cfg, _ = k04_config_bundle
    return fit_k04_full_data_model(data_root=DATA_ROOT, k04_config=cfg)


def test_k04_config_scientific_equivalence_and_loader_mutations(k04_config_bundle) -> None:
    cfg, sha = k04_config_bundle
    assert len(sha) == 64
    assert cfg["schema_version"] == "k04-full-data-refit-config-v1"
    assert cfg["milestone"] == "M11/K04"
    assert cfg["starting_checkpoint"] == K04_STARTING_CHECKPOINT == "502b77b063b6dd33adde8c99763b0eff059ae291"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert cfg["accepted_k03_reference"]["k03_config_sha256"] == K04_ACCEPTED_K03_CONFIG_SHA256
    assert cfg["accepted_k03_reference"]["scientific_definition_sha256"] == K04_SCIENTIFIC_DEFINITION_SHA256
    assert k04_scientific_definition_sha256(cfg) == K04_SCIENTIFIC_DEFINITION_SHA256
    k03_cfg, _ = load_k03_config(K03_CONFIG_PATH)
    assert cfg["components"] == k03_cfg["components"]
    assert cfg["preprocessing"] == k03_cfg["preprocessing"]
    assert cfg["component_order"] == k03_cfg["component_order"] == list(COMPONENT_IDS)
    assert cfg["ensemble"]["weights"] == k03_cfg["ensemble"]["weights"]
    assert cfg["ensemble"]["method"] == k03_cfg["ensemble"]["method"]
    assert cfg["ensemble"]["component_prediction_semantics"] == k03_cfg["ensemble"]["component_prediction_semantics"]
    assert cfg["ensemble"]["normalization"]["method"] == k03_cfg["ensemble"]["normalization"]["method"]
    assert cfg["ensemble"]["normalization"]["formula"] == k03_cfg["ensemble"]["normalization"]["formula"]
    assert cfg["ensemble"]["normalization"]["fit_on_test_or_validation_data"] is False
    assert cfg["ensemble"]["normalization"]["higher_is_higher_risk"] is True
    assert "complete 1,146-patient" in cfg["ensemble"]["normalization"]["reference"]
    tp = cfg["training_population"]
    assert tp["total_labeled_patients"] == K04_TRAINING_TOTAL_PATIENTS == 1146
    assert tp["observed_events"] == K04_TRAINING_EVENTS == 606
    assert tp["right_censored_observations"] == K04_TRAINING_CENSORED == 540
    assert tp["study_type"] == "2"
    assert tp["min_progressday_gt_days"] == 99.0
    assert tp["training_membership_sha256"] == K04_TRAINING_MEMBERSHIP_SHA256
    assert tp["training_data_integrity_sha256"] == K04_TRAINING_FILE_SHA256
    assert tp["confirmation_partition_patients_included_in_training"] == 172
    assert cfg["authorization"]["full_1146_training_authorized"] is True
    assert cfg["authorization"]["automatic_kaggle_submission_authorized"] is False
    assert cfg["deployment"]["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert cfg["deployment"]["submission_path"] == "/kaggle/working/submission.csv"
    assert tuple(cfg["deployment"]["kaggle_install_dependencies"]) == K04_KAGGLE_INSTALL_DEPENDENCIES
    assert cfg["deployment"]["max_notebook_size_bytes"] == K04_MAX_NOTEBOOK_SIZE_BYTES == 900000

    mutations = []
    c = copy.deepcopy(cfg); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "M10"; mutations.append(c)
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["full_1146_training_authorized"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["automatic_kaggle_submission_authorized"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_hyperparameter_or_weight_tuning"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["owner_authorization_reference"] = ""; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["total_labeled_patients"] = 974; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["observed_events"] = 605; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["right_censored_observations"] = 541; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["study_type"] = "1"; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["min_progressday_gt_days"] = 50.0; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["training_membership_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["training_data_integrity_sha256"]["train.csv"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["confirmation_partition_patients_included_in_training"] = 0; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["verify_training_file_hashes_at_fit"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_a_aft_ecog"]["model_params"]["eta"] = 0.1; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_b_xgbcox_ecog"]["model_params"]["min_child_weight"] = 5.0; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_c_rank_transfer"]["model_params"]["l2"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_a_aft_ecog"]["raw_feature_columns"] = list(reversed(c["components"]["component_a_aft_ecog"]["raw_feature_columns"])); mutations.append(c)
    c = copy.deepcopy(cfg); c["component_order"] = list(reversed(c["component_order"])); mutations.append(c)
    c = copy.deepcopy(cfg); c["preprocessing"]["min_raw_support"] = 3; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["weights"]["component_a_aft_ecog"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["normalization"]["method"] = "rank"; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["normalization"]["fit_on_test_or_validation_data"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["normalization"]["reference"] = "frozen development"; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["method"] = "vote"; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["kaggle_install_dependencies"] = ["numpy"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["max_notebook_size_bytes"] = 1000000; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["runtime_install_commands_allowed"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["internet_access_prohibited"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["hidden_test_rows_or_ids_hardcoded"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["allowed_scientific_change"]["allowed_difference_description"] = "anything"; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(K04PipelineError):
            load_k04_config(mutated)


def test_k04_training_file_integrity_verification(k04_config_bundle, tmp_path) -> None:
    cfg, _ = k04_config_bundle
    hashes = verify_k04_training_file_integrity(DATA_ROOT, cfg)
    assert hashes == K04_TRAINING_FILE_SHA256
    missing_root = tmp_path / "missing"
    missing_root.mkdir()
    with pytest.raises(K04PipelineError):
        verify_k04_training_file_integrity(missing_root, cfg)
    bad_root = tmp_path / "bad"
    bad_root.mkdir()
    (bad_root / "train.csv").write_text("not the locked training file\n", encoding="utf-8")
    with pytest.raises(K04PipelineError):
        verify_k04_training_file_integrity(bad_root, cfg)


def test_k04_full_data_fit_membership_fingerprints_determinism_and_support(k04_config_bundle, k04_artifact) -> None:
    cfg, _ = k04_config_bundle
    art = k04_artifact
    assert art.training_membership_sha256 == K04_TRAINING_MEMBERSHIP_SHA256
    assert art.training_target_counts == {"n_patients": 1146, "events": 606, "censored": 540}
    assert art.training_study_type_counts == {"2": 1146}
    assert art.training_file_hashes_verified is True
    assert art.training_file_sha256 == K04_TRAINING_FILE_SHA256
    assert art.component_order == COMPONENT_IDS
    assert art.in_sample_concordance_computed is False
    assert art.historical_confirmation_estimate_not_independent_for_k04 is True
    assert art.previously_held_out_confirmation_patients_absorbed == 172
    assert art.config == cfg
    expected_enc_counts = {
        "component_a_aft_ecog": 39,
        "component_b_xgbcox_ecog": 39,
        "component_c_rank_transfer": 150,
    }
    for cid in COMPONENT_IDS:
        comp = art.components[cid]
        assert comp.model_fingerprint == K04_MODEL_FINGERPRINTS[cid]
        assert comp.training_reference_fingerprint == K04_REF_FINGERPRINTS[cid]
        assert comp.raw_training_features.shape == (1146, 30 if cid != "component_c_rank_transfer" else 146)
        assert comp.encoded_training_matrix.shape == (1146, expected_enc_counts[cid])
        assert bool(comp.raw_training_features.notna().any().any()) is True
        assert comp.preprocessor_manifest["acquisition_restricted"] is True
        assert comp.preprocessor_manifest.get("fit_uses_validation_or_test") is False
        assert comp.normalizer_metadata["reference_size"] == 1146
        assert comp.normalizer_metadata["method"] == "training_reference_empirical_cdf_midrank"
        assert comp.normalizer_metadata["fitted_on_training_only"] is True
        assert len(comp.normalizer.reference_sorted) == 1146
        assert np.isfinite(comp.normalizer.reference_sorted).all()
        assert np.all(np.diff(comp.normalizer.reference_sorted) >= 0.0)
        assert comp.model_diagnostics["convergence_status"] in {"completed_fixed_rounds", "converged"}
        assert comp.training_reference_stats["count"] == 1146
        assert comp.training_reference_stats["sha256_float64_little_endian_training_order"] == K04_REF_FINGERPRINTS[cid]
        if cid == "component_b_xgbcox_ecog":
            assert np.all(comp.training_reference_scores > 0.0)
    repeat = fit_k04_full_data_model(data_root=DATA_ROOT, k04_config=cfg)
    comparison = _compare_training_artifacts_k04(art, repeat)
    assert comparison["training_pair_passes"] is True
    assert comparison["training_membership"]["membership_passes"] is True
    for cid in COMPONENT_IDS:
        c = comparison["component_training_parity"][cid]
        assert c["component_pair_passes"] is True
        assert c["raw_feature_values_max_abs_diff"] == 0.0
        assert c["encoded_feature_values_max_abs_diff"] == 0.0
        assert c["normalizer_reference_sorted_max_abs_diff"] == 0.0
        assert c["model_fingerprint_equal"] is True
        assert c["training_reference_fingerprint_equal"] is True


def test_k04_dynamic_inference_submission_and_missing_tables(k04_artifact, k04_config_bundle, tmp_path) -> None:
    result = predict_k04_inference(k04_artifact, DATA_ROOT, inference_split="test")
    expected_ids = pd.read_csv(DATA_ROOT / "test.csv", usecols=["USUBJID"], dtype=str)["USUBJID"].tolist()
    assert len(result.original_order_ids) == 6 == len(expected_ids)
    assert list(result.original_order_ids) == expected_ids
    sub = result.submission
    assert list(sub.columns) == ["USUBJID", "prediction"]
    assert list(sub["USUBJID"]) == expected_ids
    assert np.isfinite(result.ensemble_predictions).all()
    assert np.all(result.ensemble_predictions >= 0.0) and np.all(result.ensemble_predictions <= 1.0)
    validation = validate_submission_frame(sub, expected_ids)
    assert validation["row_count"] == 6
    assert validation["ids_match_test"] is True and validation["predictions_finite_numeric"] is True
    for cid in COMPONENT_IDS:
        comp = result.components[cid]
        assert comp.raw_predictions.shape == (6,)
        assert comp.normalized_predictions.shape == (6,)
        assert np.isfinite(comp.raw_predictions).all() and np.isfinite(comp.normalized_predictions).all()
        assert np.all(comp.normalized_predictions >= 0.0) and np.all(comp.normalized_predictions <= 1.0)
        if cid == "component_b_xgbcox_ecog":
            assert np.all(comp.raw_predictions > 0.0)
        assert dict(comp.normalizer_metadata) == dict(k04_artifact.components[cid].normalizer_metadata)
    out_path = tmp_path / "submission.csv"
    written = write_submission_csv(sub, out_path, expected_ids=expected_ids)
    file_val = validate_submission_file(written, expected_ids)
    assert file_val["file_utf8_valid"] is True and file_val["row_count"] == 6
    assert out_path.read_text(encoding="utf-8").splitlines()[0] == "USUBJID,prediction"
    # Strict submission validation failures are loud.
    bad = sub.copy()
    bad.loc[0, "USUBJID"] = "BAD"
    with pytest.raises(SubmissionValidationError):
        validate_submission_frame(bad, expected_ids)
    bad_pred = sub.copy()
    bad_pred.loc[0, "prediction"] = np.nan
    with pytest.raises(SubmissionValidationError):
        validate_submission_frame(bad_pred, expected_ids)

    # Loader parity with accepted M5 inference loader when all files exist.
    accepted = load_m5_inference_sources(DATA_ROOT, split="test")
    k04_sources = load_k04_inference_sources(DATA_ROOT, split="test")
    assert list(k04_sources.alignment.patient_ids) == list(accepted.alignment.patient_ids)
    assert k04_sources.original_order_ids == accepted.original_order_ids
    assert k04_sources.main_source.equals(accepted.main_source)
    assert set(k04_sources.supplementary_sources) == set(accepted.supplementary_sources)
    for table in accepted.supplementary_sources:
        assert k04_sources.supplementary_sources[table].equals(accepted.supplementary_sources[table])
    assert k04_sources.metadata.study_type == accepted.metadata.study_type
    # Synthetic fixture with sparse/empty tables and missing table files/dir.
    synthetic_root = tmp_path / "synthetic_13"
    write_synthetic_inference_fixture(
        DATA_ROOT,
        synthetic_root,
        n_rows=13,
        seed_tag="k04_unit",
        mixed_studytpe=True,
        unseen_categories=True,
        missing_ecog_patients=True,
        empty_supplementary=True,
        duplicate_ecog_keys=True,
        include_sample_submission=True,
        extra_target_columns=True,
        missing_optional_measurements=True,
    )
    all_present = predict_k04_inference(k04_artifact, synthetic_root, inference_split="test")
    assert len(all_present.original_order_ids) == 13
    assert np.isfinite(all_present.ensemble_predictions).all()
    missing_root = tmp_path / "synthetic_missing"
    _copy_fixture_variant(synthetic_root, missing_root, permutation_seed=None)
    for table_name in ("ECOG.csv", "PriorMED.csv", "VS.csv"):
        (missing_root / "test" / table_name).unlink()
    missing_result = predict_k04_inference(k04_artifact, missing_root, inference_split="test")
    assert list(missing_result.original_order_ids) == list(all_present.original_order_ids)
    assert np.max(np.abs(missing_result.ensemble_predictions - all_present.ensemble_predictions)) <= 1e-12
    # Row-order invariance on the dynamic synthetic cohort.
    perm_root = tmp_path / "synthetic_permuted"
    perm_ids = _copy_fixture_variant(synthetic_root, perm_root, permutation_seed=17, shuffle_supplementary=True)
    perm_result = predict_k04_inference(k04_artifact, perm_root, inference_split="test")
    assert list(perm_result.original_order_ids) == perm_ids
    by_id = {pid: float(v) for pid, v in zip(all_present.original_order_ids, all_present.ensemble_predictions)}
    perm_by_id = {pid: float(v) for pid, v in zip(perm_result.original_order_ids, perm_result.ensemble_predictions)}
    assert max(abs(by_id[p] - perm_by_id[p]) for p in by_id) <= 1e-12


def test_k04_generated_notebook_executes_matches_local_and_is_deterministic(k04_config_bundle, tmp_path) -> None:
    cfg, _ = k04_config_bundle
    nb_path = NOTEBOOK_PATH
    assert nb_path.stat().st_size <= K04_MAX_NOTEBOOK_SIZE_BYTES
    local_art = fit_k04_full_data_model(data_root=DATA_ROOT, k04_config=cfg)
    local_pred = predict_k04_inference(local_art, DATA_ROOT, inference_split="test")
    out_path = tmp_path / "notebook_submission.csv"
    ns, stdout = execute_k04_notebook(
        nb_path,
        env_overrides={
            "K04_DATA_ROOT": str(DATA_ROOT.resolve()),
            "K04_INFERENCE_ROOT": str(DATA_ROOT.resolve()),
            "K04_INFERENCE_SPLIT": "test",
            "K04_SUBMISSION_PATH": str(out_path),
        },
    )
    result = ns["K04_RESULT"]
    assert result.training.training_membership_sha256 == K04_TRAINING_MEMBERSHIP_SHA256
    assert result.training.training_target_counts == {"n_patients": 1146, "events": 606, "censored": 540}
    for cid in COMPONENT_IDS:
        assert result.training.components[cid].model_fingerprint == K04_MODEL_FINGERPRINTS[cid]
        assert result.training.components[cid].training_reference_fingerprint == K04_REF_FINGERPRINTS[cid]
    assert list(result.inference.original_order_ids) == list(local_pred.original_order_ids)
    assert np.max(np.abs(result.inference.ensemble_predictions - local_pred.ensemble_predictions)) == 0.0
    for cid in COMPONENT_IDS:
        assert np.max(
            np.abs(
                result.inference.components[cid].normalized_predictions
                - local_pred.components[cid].normalized_predictions
            )
        ) == 0.0
    assert validate_submission_file(out_path, local_pred.original_order_ids)["ids_match_test"] is True
    assert all(pid not in stdout for pid in local_pred.original_order_ids)
    assert "ENS_K02_XGBCOX_RANK" in stdout
    assert "1146" in stdout and "606" in stdout and "540" in stdout
    assert len([line for line in stdout.splitlines() if line.startswith("DEPENDENCY_DIAGNOSTIC ")]) == 4
    assert "Pinned K04 runtime dependencies verified" in stdout
    # Plain readable source policy and no outputs/execution counts.
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells and all(c["execution_count"] is None and c["outputs"] == [] for c in code_cells)
    assert all("from __future__ import annotations" in "".join(c["source"]) for c in code_cells)
    full_text = "\n".join("".join(c["source"]) for c in code_cells)
    for forbidden in ("base64", "zlib", "subprocess", "zipfile", "zipimport", "exec(", "eval(", "__import__"):
        assert forbidden not in full_text
    assert "import novartis_pfs" not in full_text and "from novartis_pfs" not in full_text
