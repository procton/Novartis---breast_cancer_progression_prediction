from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k06_pipeline import (
    K06_CATEGORICAL_T02_FIELDS,
    K06_COMPACT_NEUTRAL_COLUMNS,
    K06_CONFIG_CANONICAL_SHA256,
    K06_CONFIG_FILE_SHA256,
    K06_DEVELOPMENT_PARITY_PRIMARY,
    K06_SCIENTIFIC_DEFINITION_SHA256,
    K06_TRAINING_CENSORED,
    K06_TRAINING_EVENTS,
    K06_TRAINING_MEMBERSHIP_SHA256,
    K06_TRAINING_TOTAL_PATIENTS,
    K06_TRANSFER_T02_COLUMNS,
    K06PipelineError,
    K06TemporalIntegrityError,
    build_k06_frames_from_sources,
    fit_k06_training_artifact,
    k06_scientific_definition_sha256,
    load_k06_config,
    load_k06_inference_sources,
    load_k06_raw_main,
    predict_k06_inference,
    k06_validate_runtime_profile_registry,
    verify_k06_treatment_neutrality_artifact,
    verify_k06_treatment_neutrality_runtime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs/k06_treatment_neutral_ensemble.json"


@pytest.fixture(scope="module")
def full_artifact():
    cfg, _ = load_k06_config(CONFIG_PATH)
    return cfg, fit_k06_training_artifact(data_root=DATA_ROOT, k06_config=cfg, full_data_mode=True)


def test_k06_locked_config_identity_and_tamper_rejection(tmp_path: Path) -> None:
    cfg, sha = load_k06_config(CONFIG_PATH)
    assert sha == K06_CONFIG_FILE_SHA256
    assert K06_CONFIG_CANONICAL_SHA256 == "175fa788fb9f69d425d06ddf70eeeaff48dc4eba8293850dfc790fb0108e0379"
    assert K06_SCIENTIFIC_DEFINITION_SHA256 == "fc5600f320807128cc8d0a45991a327315d431aee09283ef9165f5ec75a7b318"
    assert cfg["release_identifier"] == "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
    assert cfg["selected_research_candidate"] == "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
    assert cfg["accepted_research_status"] == "M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED"
    assert cfg["development_reference_contract"]["expected_t02_clean_primary"] == K06_DEVELOPMENT_PARITY_PRIMARY
    assert cfg["development_reference_contract"]["primary_tolerance_abs"] == 1e-10
    assert len(cfg["components"]["component_a_aft_neutral"]["raw_feature_columns"]) == 26
    assert len(cfg["components"]["component_b_xgbcox_burden_neutral"]["raw_feature_columns"]) == 34
    assert len(cfg["components"]["component_c_projected_pairwise_rank_neutral"]["raw_feature_columns"]) == 141
    assert cfg["components"]["component_c_projected_pairwise_rank_neutral"]["categorical_field_names"] == list(K06_CATEGORICAL_T02_FIELDS)
    assert tuple(cfg["component_order"]) == (
        "component_a_aft_neutral", "component_b_xgbcox_burden_neutral",
        "component_c_projected_pairwise_rank_neutral",
    )
    assert cfg["authorization"]["full_data_training_1146_authorized"] is True
    assert cfg["authorization"]["no_automatic_kaggle_execution"] is True
    assert cfg["authorization"]["no_automatic_kaggle_submission"] is True
    assert cfg["authorization"]["no_study_dependent_routing_or_weights"] is True
    assert cfg["deployment"]["kaggle_install_dependencies"] == []
    assert cfg["normalization"]["clipping"] is False and cfg["normalization"]["second_normalization"] is False
    assert k06_scientific_definition_sha256(cfg) == cfg["scientific_definition_sha256"]
    # Mapping mutation rejected by scientific hash.
    mutated = copy.deepcopy(cfg)
    mutated["normalization"]["clipping"] = True
    with pytest.raises(K06PipelineError):
        load_k06_config(mutated)
    # File mutation rejected by locked file SHA.
    bad = tmp_path / "k06_bad.json"
    raw = CONFIG_PATH.read_bytes()
    bad.write_bytes(raw + b"\n")
    with pytest.raises(K06PipelineError):
        load_k06_config(bad)
    # Scientific contract exactly mentions no statistical superiority/trial claim.
    assert cfg["accepted_research_evidence"]["statistical_superiority_or_trial_performance_claimed"] is False


def test_k06_full_data_fit_population_feature_contracts_and_treatment_neutrality(full_artifact) -> None:
    cfg, artifact = full_artifact
    assert artifact.full_data_fit is True
    assert artifact.training_target_counts == {
        "n_patients": K06_TRAINING_TOTAL_PATIENTS,
        "events": K06_TRAINING_EVENTS,
        "censored": K06_TRAINING_CENSORED,
    }
    assert artifact.training_study_type_counts == {"2": K06_TRAINING_TOTAL_PATIENTS}
    assert artifact.training_membership_sha256 == K06_TRAINING_MEMBERSHIP_SHA256
    assert artifact.training_file_hashes_verified is True
    assert len(artifact.training_file_sha256) == 9
    assert artifact.temporal_audit["status"] == "PASS"
    assert artifact.temporal_audit["p3_prior_med_policy"]["policy_id"] == "P3_COMPLETE_LINKED_EXCLUSION"
    a = artifact.components["component_a_aft_neutral"]
    b = artifact.components["component_b_xgbcox_burden_neutral"]
    c = artifact.components["component_c_projected_pairwise_rank_neutral"]
    assert a.m23_component_id == "A0" and b.m23_component_id == "B2" and c.m23_component_id == "C7"
    assert a.raw_feature_columns == K06_COMPACT_NEUTRAL_COLUMNS
    assert b.raw_feature_columns == K06_COMPACT_NEUTRAL_COLUMNS + (
        "m22_tox_ctc_total", "m22_tox_ctc_log1p", "m22_tox_ctc_positive", "m22_tox_ctc_ge2",
        "m22_tox_sae_total", "m22_tox_sae_log1p", "m22_tox_sae_positive", "m22_tox_sae_ge2",
    )
    assert c.raw_feature_columns == K06_TRANSFER_T02_COLUMNS
    assert c.categorical_columns == K06_CATEGORICAL_T02_FIELDS
    assert len(a.raw_feature_columns) == 26 and len(b.raw_feature_columns) == 34 and len(c.raw_feature_columns) == 141
    assert len(a.encoded_feature_columns or ()) > 26
    assert len(b.encoded_feature_columns or ()) > 34
    assert c.projection_B is not None and c.projection_B.shape[0] == len(c.encoded_feature_columns or ())
    assert len(c.coefficient_array) == len(c.encoded_feature_columns or ()) + c.projection_B.shape[1]
    assert a.normalizer is not None and b.normalizer is not None and c.normalizer is None
    assert len(a.training_reference_sorted) == 1146 and len(b.training_reference_sorted) == 1146
    assert c.training_reference_sorted is None and c.training_reference_fingerprint is None
    assert a.diagnostics["convergence_status"] == "completed_fixed_rounds" and a.diagnostics["num_boost_round"] == 100
    assert b.diagnostics["convergence_status"] == "completed_fixed_rounds" and b.diagnostics["num_boost_round"] == 100
    assert c.diagnostics["convergence_status"] == "converged" and int(c.diagnostics["iterations"]) > 0
    forbidden = {
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5", "therapy_class_serd",
        "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy", "therapy_class_count",
    }
    for comp in (a, b, c):
        raw = set(comp.raw_feature_columns)
        enc = set(comp.encoded_feature_columns or ())
        assert raw.isdisjoint(forbidden) and enc.isdisjoint(forbidden)
        for col in raw | enc:
            assert "therapy_class_" not in col.lower() and not col.startswith("THERAPY")
            assert col not in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY")
    for col in ("priormed_response_favorable", "priormed_response_progression", "priormed_response_stable", "priormed_reason_progression_induced"):
        assert col in c.raw_feature_columns
    for col in ("priormed_response_favorable", "priormed_response_progression", "priormed_response_stable", "priormed_reason_progression_induced"):
        # P3 masks all linked response/reason features; only missingness/encoded absence may exist.
        assert col in c.raw_feature_columns
    assert c.diagnostics["k06_rare_encoder_categories"]
    lineage_audit = verify_k06_treatment_neutrality_artifact(artifact)
    assert lineage_audit["status"] == "PASS" and lineage_audit["all_checks_passed"] is True
    assert lineage_audit["component_raw_feature_counts"] == {
        "component_a_aft_neutral": 26, "component_b_xgbcox_burden_neutral": 34,
        "component_c_projected_pairwise_rank_neutral": 141,
    }
    assert artifact.treatment_lineage["treatment_neutrality_verified"] is True
    # Placeholder inference: finite, unclipped, exact N07 arithmetic and treatment runtime neutrality.
    result = predict_k06_inference(artifact, DATA_ROOT, inference_split="test")
    assert len(result.ensemble_predictions) == 6
    assert np.isfinite(result.ensemble_predictions).all()
    a_s = result.component_normalized_or_n07_scores["component_a_aft_neutral"]
    b_s = result.component_normalized_or_n07_scores["component_b_xgbcox_burden_neutral"]
    c_s = result.component_raw_predictions["component_c_projected_pairwise_rank_neutral"]
    assert np.array_equal(c_s, result.component_normalized_or_n07_scores["component_c_projected_pairwise_rank_neutral"])
    assert float(np.max(np.abs((a_s + b_s + c_s) / 3.0 - result.ensemble_predictions))) <= 1e-12
    assert np.any(result.ensemble_predictions > 1.0) or np.any(result.ensemble_predictions < 0.0)
    assert result.validation_summary["ids_match_test"] is True and result.validation_summary["predictions_finite_numeric"] is True
    runtime = verify_k06_treatment_neutrality_runtime(artifact, load_k06_inference_sources(DATA_ROOT, split="test"))
    assert runtime["status"] == "PASS" and runtime["inference_perturbation_max_abs_diff"] == 0.0


def test_k06_p3_temporal_edges_and_future_rejection_and_native_runtime(full_artifact, tmp_path: Path) -> None:
    cfg, artifact = full_artifact
    k06_validate_runtime_profile_registry(cfg["runtime_profile_registry"])
    base = tmp_path / "base"
    write_synthetic_inference_fixture(
        DATA_ROOT, base, n_rows=7, seed_tag="k06_support_p3", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True,
    )
    src = load_k06_inference_sources(base, split="test")
    raw_main = load_k06_raw_main(base, "test", [str(p) for p in src.alignment.patient_ids])
    frames = build_k06_frames_from_sources(src, raw_main=raw_main)
    assert frames.compact.shape == (7, 26) and frames.transfer_p3.shape == (7, 141) and frames.categorical.shape == (7, 15)
    # P3 linked fields must not carry values from test PriorMED rows even if raw table contains them.
    prior = pd.read_csv(base / "test" / "PriorMED.csv", dtype=str, keep_default_na=False)
    prior_cols = ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]
    if list(prior.columns) != prior_cols:
        prior = pd.DataFrame(columns=prior_cols)
    pid = str(src.alignment.patient_ids[0])
    row = {c: "" for c in prior.columns}
    row.update({"USUBJID": pid, "PTMEDNAM": "2", "PTMEDSTARTDAY": "-30", "PTMEDENDDAY": "-10", "PTMEDSET": "1", "PTMEDBRESP": "4", "PTMEDREAS": "1"})
    pd.concat([prior, pd.DataFrame([row], columns=prior.columns)], ignore_index=True).to_csv(base / "test" / "PriorMED.csv", index=False, encoding="utf-8")
    src2 = load_k06_inference_sources(base, split="test")
    frames2 = build_k06_frames_from_sources(src2, raw_main=load_k06_raw_main(base, "test", [str(p) for p in src2.alignment.patient_ids]))
    for col in ("priormed_response_favorable", "priormed_response_progression", "priormed_response_stable", "priormed_reason_progression_induced"):
        assert bool(pd.isna(frames2.transfer_p3[col]).all())
    # Day-99 prior start accepted and finite predictions.
    assert np.isfinite(predict_k06_inference(artifact, base, inference_split="test").ensemble_predictions).all()
    # Future prior starts and linked future end rejected.
    for table, start_col, extra in (
        ("PriorMED", "PTMEDSTARTDAY", {"PTMEDENDDAY": "-20", "PTMEDBRESP": "1", "PTMEDREAS": "1", "PTMEDSET": "1", "PTMEDNAM": "1"}),
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "1"}),
    ):
        root_f = tmp_path / f"future_start_{table}"
        shutil.copytree(base, root_f)
        path = root_f / "test" / f"{table}.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        rowf = {c: "" for c in frame.columns}; rowf["USUBJID"] = pid; rowf[start_col] = "100"; rowf.update(extra)
        pd.concat([frame, pd.DataFrame([rowf], columns=frame.columns)], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
        with pytest.raises(K06TemporalIntegrityError):
            source_f = load_k06_inference_sources(root_f, split="test")
            build_k06_frames_from_sources(source_f, raw_main=load_k06_raw_main(root_f, "test", [str(p) for p in source_f.alignment.patient_ids]))
    # Linked future end rejected too.
    root_fe = tmp_path / "future_end_linked"
    shutil.copytree(base, root_fe)
    path = root_fe / "test" / "PriorMED.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    rowf = {c: "" for c in frame.columns}; rowf.update({"USUBJID": pid, "PTMEDNAM": "2", "PTMEDSTARTDAY": "-30", "PTMEDENDDAY": "100", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"})
    pd.concat([frame, pd.DataFrame([rowf], columns=frame.columns)], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
    with pytest.raises(K06TemporalIntegrityError):
        source_f = load_k06_inference_sources(root_fe, split="test")
        build_k06_frames_from_sources(source_f, raw_main=load_k06_raw_main(root_fe, "test", [str(p) for p in source_f.alignment.patient_ids]))
    # Day-100 longitudinal, blank required longitudinal day, and STAGEINITDAY>99 rejected.
    for label, mutate in (
        ("day100", lambda r: pd.concat([pd.read_csv(r / "test" / "ECOG.csv", dtype=str, keep_default_na=False), pd.DataFrame([{"USUBJID": pid, "ECOGDAY": "100", "ECOG": "1"}])], ignore_index=True).to_csv(r / "test" / "ECOG.csv", index=False, encoding="utf-8")),
        ("blank", lambda r: pd.read_csv(r / "test" / "ECOG.csv", dtype=str, keep_default_na=False).assign(ECOGDAY="").to_csv(r / "test" / "ECOG.csv", index=False, encoding="utf-8")),
        ("stage", lambda r: pd.read_csv(r / "test.csv", dtype=str, keep_default_na=False).assign(STAGEINITDAY="100").to_csv(r / "test.csv", index=False, encoding="utf-8")),
    ):
        root_t = tmp_path / f"future_{label}"
        shutil.copytree(base, root_t)
        mutate(root_t)
        with pytest.raises(K06TemporalIntegrityError):
            source_t = load_k06_inference_sources(root_t, split="test")
            build_k06_frames_from_sources(source_t, raw_main=load_k06_raw_main(root_t, "test", [str(p) for p in source_t.alignment.patient_ids]))
