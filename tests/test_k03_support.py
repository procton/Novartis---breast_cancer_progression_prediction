from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_parity import _copy_fixture_variant
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_EXPECTED_RAW_COUNTS,
    K03PipelineError,
    SubmissionValidationError,
    load_k03_config,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.deployment.k03_pipeline import (
    fit_k03_production_model,
    predict_k03_inference,
)
from novartis_pfs.features.m5_factory import m5_feature_manifest
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k03_calibration.json"
M7_CONFIG_PATH = REPO_ROOT / "configs" / "m7_domain_generalization.json"
K02_CONFIG_PATH = REPO_ROOT / "configs" / "k02_calibration.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}


@pytest.fixture(scope="module")
def k03_artifact():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, _ = load_k03_config(CONFIG_PATH)
    raw = M3_CONFIG_PATH.read_text(encoding="utf-8")
    return fit_k03_production_model(
        data_root=DATA_ROOT, k03_config=cfg, validation_config_raw_text=raw
    )


def test_k03_config_matches_accepted_m7_components_and_locked_contract() -> None:
    cfg, sha = load_k03_config(CONFIG_PATH)
    assert len(sha) == 64
    assert cfg["schema_version"] == "k03-calibration-config-v1"
    assert cfg["starting_checkpoint"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert cfg["component_order"] == list(COMPONENT_IDS)
    assert cfg["ensemble"]["normalization"]["method"] == "training_reference_empirical_cdf_midrank"
    assert cfg["ensemble"]["normalization"]["fit_on_test_or_validation_data"] is False
    assert cfg["ensemble"]["normalization"]["higher_is_higher_risk"] is True
    assert cfg["production_training"]["fit_partition"] == "frozen_development_partition"
    assert cfg["production_training"]["fit_development_patients"] == 974
    assert cfg["production_training"]["fit_grid_search"] is False
    assert cfg["production_training"]["normalization_fit_on_dev_training_predictions_only"] is True
    assert cfg["production_training"]["full_1146_refit_authorized"] is False
    assert cfg["production_training"]["confirmation_partition_used"] is False
    weights = cfg["ensemble"]["weights"]
    assert set(weights) == set(COMPONENT_IDS)
    assert all(weights[cid] == pytest.approx(1.0 / 3.0, abs=0.0) for cid in COMPONENT_IDS)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-15)
    m7 = json.loads(M7_CONFIG_PATH.read_text(encoding="utf-8"))
    k02 = json.loads(K02_CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = m5_feature_manifest()
    transfer_cols = list(manifest["spaces"]["F_SHARED_TRANSFER_V2"])
    assert len(transfer_cols) == 146
    for cid in COMPONENT_IDS:
        comp = cfg["components"][cid]
        m7_id = M7_IDS[cid]
        assert comp["component_id"] == cid
        assert comp["m7_candidate_id"] == m7_id
        assert comp["policy"] == "clinical_value_focused"
        assert comp["augmentation_plan"] == "clean"
        assert comp["training_mode"] == "clean"
        m7_cand = next(c for c in m7["candidates"] if c["candidate_id"] == m7_id)
        for key in ("family", "model_kind", "blocks", "feature_space", "policy", "model_params"):
            assert comp[key] == m7_cand[key], (cid, key)
        assert comp["raw_feature_count"] == K03_EXPECTED_RAW_COUNTS[cid]
        if cid in {"component_a_aft_ecog", "component_b_xgbcox_ecog"}:
            assert comp["blocks"] == ["clinical_baseline", "ecog"]
            assert comp["feature_space"] is None
            assert comp["raw_feature_columns"] == k02["raw_feature_columns"]
            assert len(comp["raw_feature_columns"]) == 30
        else:
            assert comp["blocks"] is None
            assert comp["feature_space"] == "F_SHARED_TRANSFER_V2"
            assert comp["raw_feature_columns"] == transfer_cols
            assert len(comp["raw_feature_columns"]) == 146
    assert cfg["components"]["component_a_aft_ecog"]["model_params"] == K03_COMPONENT_A_PARAMS
    assert cfg["components"]["component_b_xgbcox_ecog"]["model_params"] == K03_COMPONENT_B_PARAMS
    assert cfg["components"]["component_c_rank_transfer"]["model_params"] == K03_COMPONENT_C_PARAMS
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["max_depth"] == 2
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["eta"] == 0.05
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["num_boost_round"] == 100
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["min_child_weight"] == 5.0
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["reg_lambda"] == 1.0
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["aft_loss_distribution"] == "normal"
    assert cfg["components"]["component_a_aft_ecog"]["model_params"]["aft_loss_distribution_scale"] == 1.0
    assert cfg["components"]["component_b_xgbcox_ecog"]["model_params"]["min_child_weight"] == 10.0
    assert cfg["components"]["component_b_xgbcox_ecog"]["model_params"]["reg_lambda"] == 10.0
    assert cfg["components"]["component_c_rank_transfer"]["model_params"]["l2"] == 1.0
    assert cfg["components"]["component_c_rank_transfer"]["model_params"]["max_iter"] == 400
    assert cfg["notebook"]["include_availability_and_version_diagnostics"] is True
    assert cfg["notebook"]["runtime_install_commands_allowed"] is False
    assert cfg["notebook"]["runtime_dependency_bundles_allowed"] is False


def test_k03_config_loader_rejects_mutations() -> None:
    cfg, _ = load_k03_config(CONFIG_PATH)
    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["component_order"] = list(reversed(COMPONENT_IDS)); mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["weights"]["component_a_aft_ecog"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["normalization"]["fit_on_test_or_validation_data"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["ensemble"]["normalization"]["method"] = "rank"; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_a_aft_ecog"]["model_params"]["eta"] = 0.1; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_b_xgbcox_ecog"]["model_params"]["min_child_weight"] = 5.0; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_c_rank_transfer"]["model_params"]["l2"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_a_aft_ecog"]["raw_feature_count"] = 29; mutations.append(c)
    c = copy.deepcopy(cfg); c["production_training"]["full_1146_refit_authorized"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["production_training"]["fit_partition"] = "full_train"; mutations.append(c)
    c = copy.deepcopy(cfg); c["m7_reference"]["config_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["development_partition_size"] = 973; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(K03PipelineError):
            load_k03_config(mutated)


def test_k03_ecdf_tie_out_of_range_constant_and_finite_semantics() -> None:
    # Exact M7 midrank ECDF: F(r) = (#ref < r + 0.5*#ref == r) / n_ref.
    ref = [1.0, 2.0, 2.0, 4.0]
    ecdf = TrainingReferenceECDF.fit(ref)
    probe = np.array([-100.0, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 1000.0])
    got = ecdf.transform(probe)
    expected = np.array([0.0, 0.0, 0.125, 0.25, 0.5, 0.75, 0.75, 0.875, 1.0, 1.0])
    assert np.allclose(got, expected, atol=0.0, rtol=0.0)
    assert np.all(np.diff(got) >= 0.0)
    assert np.isfinite(got).all()
    assert (got >= 0.0).all() and (got <= 1.0).all()
    meta = ecdf.metadata()
    assert meta["reference_size"] == 4
    assert meta["method"] == "training_reference_empirical_cdf_midrank"
    assert meta["fitted_on_training_only"] is True
    # Ties at every reference value return the midrank.
    tied = TrainingReferenceECDF.fit([7.0, 7.0, 7.0])
    assert np.allclose(tied.transform([6.0, 7.0, 8.0]), [0.0, 0.5, 1.0], atol=0.0)
    # Constant reference: below -> 0, equal -> 0.5, above -> 1; finite.
    const = TrainingReferenceECDF.fit([3.0] * 10)
    out = const.transform([-1e9, 3.0, 1e9])
    assert np.allclose(out, [0.0, 0.5, 1.0], atol=0.0) and np.isfinite(out).all()
    # Non-finite / empty reference or query raises loudly.
    for bad_ref in ([], [1.0, np.nan], [1.0, np.inf], [np.nan]):
        with pytest.raises(Exception):
            TrainingReferenceECDF.fit(bad_ref)
    for bad_query in ([np.nan], [np.inf], [1.0, -np.inf]):
        with pytest.raises(Exception):
            ecdf.transform(bad_query)


def test_k03_production_fit_all_components_semantics_and_normalization(k03_artifact) -> None:
    cfg, _ = load_k03_config(CONFIG_PATH)
    art = k03_artifact
    assert len(art.dev_ids) == 974
    assert art.confirmation_patient_count == 172
    assert art.dev_membership_sha256 == cfg["validation"]["development_membership_sha256"]
    assert art.split_fingerprints_verified is True
    assert art.training_target_counts == {"n_patients": 974, "events": 515, "censored": 459}
    assert art.component_order == COMPONENT_IDS
    expected_fp = {
        "component_a_aft_ecog": "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6",
        "component_b_xgbcox_ecog": "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7",
        "component_c_rank_transfer": "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763",
    }
    expected_ref_fp = {
        "component_a_aft_ecog": "f7e4c4d45ec84c2874047d04c997f035e932a910896fed67e964d114b23fe74a",
        "component_b_xgbcox_ecog": "51434583d7f5c18cce428d9be30490d41c10d425203e42c254994946fc67c03e",
        "component_c_rank_transfer": "450c73062846dadab8fe3c3fe4f96d3c9a993faaac20000a377364b90d856a50",
    }
    for cid in COMPONENT_IDS:
        comp = art.components[cid]
        comp_cfg = cfg["components"][cid]
        assert comp.component_id == cid
        assert comp.m7_candidate_id == M7_IDS[cid]
        assert comp.policy == "clinical_value_focused"
        assert list(comp.raw_feature_columns) == comp_cfg["raw_feature_columns"]
        assert list(comp.raw_training_features.columns) == comp_cfg["raw_feature_columns"]
        for forbidden in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"):
            assert forbidden not in comp.raw_training_features.columns
        assert comp.raw_training_features.shape == (974, K03_EXPECTED_RAW_COUNTS[cid])
        assert comp.encoded_training_matrix.shape[0] == 974
        assert comp.model_fingerprint == expected_fp[cid]
        assert comp.training_reference_fingerprint == expected_ref_fp[cid]
        assert len(comp.model_fingerprint) == 64
        assert comp.preprocessor_manifest["acquisition_restricted"] is True
        assert comp.preprocessor_manifest.get("acquisition_sensitive_features") in (None, [], ())
        stats = comp.training_reference_stats
        assert stats["count"] == 974 and stats["ties_present"] in (True, False)
        assert math.isfinite(stats["min"]) and math.isfinite(stats["max"])
        assert comp.normalizer_metadata["method"] == "training_reference_empirical_cdf_midrank"
        assert comp.normalizer_metadata["reference_size"] == 974
        assert comp.normalizer_metadata["fitted_on_training_only"] is True
        normalized_ref = comp.normalizer.transform(comp.training_reference_scores)
        assert np.isfinite(normalized_ref).all()
        assert (normalized_ref >= 0.0).all() and (normalized_ref <= 1.0).all()
        assert np.allclose(np.mean(normalized_ref), 0.5, atol=1e-12)
        # Out-of-range probes and constant-like boundaries remain finite in [0,1].
        probe = np.array([stats["min"] - 1e6, stats["min"], stats["max"], stats["max"] + 1e6])
        probe_out = comp.normalizer.transform(probe)
        assert np.isfinite(probe_out).all()
        assert np.all(probe_out >= 0.0) and np.all(probe_out <= 1.0)
        assert probe_out[0] <= probe_out[-1]
    a = art.components["component_a_aft_ecog"]
    assert a.encoded_training_matrix.shape[1] == 39
    assert a.raw_training_features.shape == (974, 30)
    assert a.model_diagnostics["objective"] == "survival:aft"
    assert a.model_diagnostics["aft_loss_distribution"] == "normal"
    assert a.model_diagnostics["aft_loss_distribution_scale"] == 1.0
    assert a.model_diagnostics["convergence_status"] == "completed_fixed_rounds"
    assert a.model_diagnostics["early_stopping_used"] is False
    assert a.model_diagnostics["fixed_train_budget_no_early_stopping"] is True
    assert a.model_diagnostics["num_boost_round"] == 100
    assert a.model_diagnostics["n_rows"] == 974 and a.model_diagnostics["n_features"] == 39
    assert a.model_diagnostics["n_events"] == 515 and a.model_diagnostics["n_censored"] == 459
    assert a.model_params["objective"] == "survival:aft"
    assert a.model_params["time_offset_days"] == 99.0
    assert a.model_params["aft_loss_distribution"] == "normal"
    assert a.model_params["aft_loss_distribution_scale"] == 1.0
    for key in ("max_depth", "eta", "num_boost_round", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "nthread"):
        assert a.model_params[key] == K03_COMPONENT_A_PARAMS[key]
    assert a.model_diagnostics["model_params"] == {k: K03_COMPONENT_A_PARAMS[k] for k in ("max_depth", "eta", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "nthread")}
    assert a.training_reference_stats["unique_count"] == 918
    assert a.training_reference_stats["ties_present"] is True
    assert a.training_reference_stats["max"] < 0.0  # AFT risk = -predicted survival time
    b = art.components["component_b_xgbcox_ecog"]
    assert b.encoded_training_matrix.shape[1] == 39
    assert b.raw_training_features.shape == (974, 30)
    assert b.model_diagnostics["objective"] == "survival:cox"
    assert b.model_diagnostics["label_convention"] == "positive label = observed event time; negative label = right-censored time"
    assert b.model_diagnostics["convergence_status"] == "completed_fixed_rounds"
    assert b.model_diagnostics["early_stopping_used"] is False
    assert b.model_diagnostics["num_boost_round"] == 100
    assert b.model_diagnostics["n_rows"] == 974 and b.model_diagnostics["n_features"] == 39
    assert b.model_params["min_child_weight"] == 10.0
    assert b.model_params["reg_lambda"] == 10.0
    assert b.model_params["objective"] == "survival:cox"
    assert b.model_diagnostics["model_params"] == {k: K03_COMPONENT_B_PARAMS[k] for k in ("max_depth", "eta", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "nthread")}
    assert np.all(b.training_reference_scores > 0.0)
    assert b.training_reference_stats["unique_count"] == 892
    c = art.components["component_c_rank_transfer"]
    assert c.encoded_training_matrix.shape[1] == 151
    assert c.raw_training_features.shape == (974, 146)
    assert c.model_diagnostics["convergence_status"] == "converged"
    assert c.model_diagnostics["optimizer_success"] is True
    assert c.model_diagnostics["l2"] == 1.0
    assert c.model_diagnostics["pair_weighting"] == "uniform_unweighted_official_metric_pairs"
    assert c.model_params["l2"] == 1.0 and c.model_params["max_iter"] == 400
    assert c.model_params["n_features"] == 151
    assert c.training_reference_stats["unique_count"] == 974
    assert c.training_reference_stats["ties_present"] is False
    # Inference on dynamic test cohort: finite normalized risk in [0,1].
    inf = predict_k03_inference(art, DATA_ROOT)
    assert len(inf.original_order_ids) == 6
    assert len(inf.ensemble_predictions) == 6
    assert np.isfinite(inf.ensemble_predictions).all()
    assert np.all(inf.ensemble_predictions >= 0.0) and np.all(inf.ensemble_predictions <= 1.0)
    assert inf.validation_summary["row_count"] == 6
    assert inf.validation_summary["ids_match_test"] is True
    assert inf.validation_summary["predictions_finite_numeric"] is True
    assert inf.validation_summary["predictions_normalized_risk_in_unit_interval"] is True
    for cid in COMPONENT_IDS:
        r = inf.components[cid]
        assert tuple(r.raw_feature_columns) == tuple(cfg["components"][cid]["raw_feature_columns"])
        assert r.raw_features.shape == (6, K03_EXPECTED_RAW_COUNTS[cid])
        assert r.encoded_features.shape[0] == 6
        assert r.encoded_features.shape[1] == art.components[cid].encoded_training_matrix.shape[1]
        assert np.isfinite(r.raw_predictions).all()
        assert np.isfinite(r.normalized_predictions).all()
        assert np.all(r.normalized_predictions >= 0.0) and np.all(r.normalized_predictions <= 1.0)
        assert r.normalizer_metadata == art.components[cid].normalizer_metadata
    expected_mean = np.mean(
        np.vstack([inf.components[cid].normalized_predictions for cid in COMPONENT_IDS]), axis=0
    )
    assert np.array_equal(inf.ensemble_predictions, expected_mean)


def test_k03_inference_dynamic_sizes_rows_order_batch_composition_and_component_alignment(
    k03_artifact,
) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    with tempfile.TemporaryDirectory(prefix="k03_sizes_") as tmp:
        tmp_path = Path(tmp)
        sizes = {}
        for n in (1, 3, 17, 37):
            root = tmp_path / f"n{n}"
            write_synthetic_inference_fixture(
                DATA_ROOT,
                root,
                n_rows=n,
                seed_tag=f"k03_size{n}",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            inf = predict_k03_inference(k03_artifact, root)
            assert len(inf.submission) == n
            assert len(set(inf.submission["USUBJID"])) == n
            assert np.isfinite(inf.ensemble_predictions).all()
            assert np.all(inf.ensemble_predictions >= 0.0) and np.all(inf.ensemble_predictions <= 1.0)
            assert inf.validation_summary["row_count"] == n
            assert inf.validation_summary["ids_match_test"] is True
            test_ids = [str(x) for x in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]]
            assert list(inf.original_order_ids) == test_ids
            sample = validate_sample_submission_alignment(root, test_ids)
            assert sample["validated"] is True and sample["row_count"] == n
            for cid in COMPONENT_IDS:
                part = inf.components[cid]
                assert np.isfinite(part.raw_predictions).all()
                assert np.isfinite(part.normalized_predictions).all()
                assert np.all(part.normalized_predictions >= 0.0)
                assert np.all(part.normalized_predictions <= 1.0)
            sizes[n] = inf
        # Minimum safe finite outputs for all component normalized risks.
        for n, inf in sizes.items():
            assert len(inf.ensemble_predictions) == n
        # Row-order invariance: reversed test rows + independently shuffled supplementary tables.
        root_a = tmp_path / "order_a"
        root_b = tmp_path / "order_b"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_a, n_rows=15, seed_tag="k03_order", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
        )
        write_synthetic_inference_fixture(
            DATA_ROOT, root_b, n_rows=15, seed_tag="k03_order", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
            row_order_reverse=True,
        )
        for table in (root_b / "test").glob("*.csv"):
            frame = pd.read_csv(table, dtype=str, keep_default_na=False)
            if len(frame) > 1:
                frame.sample(frac=1.0, random_state=13).to_csv(table, index=False)
        res_a = predict_k03_inference(k03_artifact, root_a)
        res_b = predict_k03_inference(k03_artifact, root_b)
        map_a = dict(zip(res_a.original_order_ids, res_a.ensemble_predictions))
        map_b = dict(zip(res_b.original_order_ids, res_b.ensemble_predictions))
        assert set(map_a) == set(map_b)
        assert all(np.isclose(map_a[k], map_b[k], rtol=0.0, atol=1e-12) for k in map_a)
        assert list(res_b.original_order_ids) == list(pd.read_csv(root_b / "test.csv", dtype=str)["USUBJID"])
        assert list(res_a.original_order_ids) != list(res_b.original_order_ids)
        # Component alignment by patient identifier under row permutation.
        for cid in COMPONENT_IDS:
            comp_a = res_a.components[cid]
            comp_b = res_b.components[cid]
            a_norm = dict(zip(res_a.original_order_ids, comp_a.normalized_predictions))
            b_norm = dict(zip(res_b.original_order_ids, comp_b.normalized_predictions))
            a_raw = dict(zip(res_a.original_order_ids, comp_a.raw_predictions))
            b_raw = dict(zip(res_b.original_order_ids, comp_b.raw_predictions))
            assert all(np.isclose(a_norm[k], b_norm[k], rtol=0.0, atol=1e-12) for k in a_norm)
            assert all(np.isclose(a_raw[k], b_raw[k], rtol=0.0, atol=1e-12) for k in a_raw)
            assert list(comp_b.raw_features.index) == list(range(len(res_b.original_order_ids)))
        # Batch-size and batch-composition invariance (contiguous and non-contiguous subsets).
        full_root = tmp_path / "batch_full"
        write_synthetic_inference_fixture(
            DATA_ROOT, full_root, n_rows=23, seed_tag="k03_batch", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
        )
        full = predict_k03_inference(k03_artifact, full_root)
        full_ids = list(full.original_order_ids)
        full_ens = dict(zip(full_ids, full.ensemble_predictions))
        full_comp_norm = {
            cid: dict(zip(full_ids, full.components[cid].normalized_predictions))
            for cid in COMPONENT_IDS
        }
        full_comp_raw = {
            cid: dict(zip(full_ids, full.components[cid].raw_predictions))
            for cid in COMPONENT_IDS
        }
        subset_specs = {
            "size_1": full_ids[:1],
            "size_5": full_ids[:5],
            "size_11": full_ids[:11],
            "noncontiguous_8": [full_ids[i] for i in (0, 2, 5, 8, 11, 14, 17, 22)],
        }
        for name, subset_ids in subset_specs.items():
            subset_root = tmp_path / f"batch_{name}"
            _copy_fixture_variant(full_root, subset_root, subset_ids=subset_ids)
            part = predict_k03_inference(k03_artifact, subset_root)
            assert list(part.original_order_ids) == subset_ids
            assert len(part.ensemble_predictions) == len(subset_ids)
            part_ens = dict(zip(part.original_order_ids, part.ensemble_predictions))
            assert all(np.isclose(part_ens[k], full_ens[k], rtol=0.0, atol=1e-12) for k in subset_ids)
            for cid in COMPONENT_IDS:
                part_norm = dict(zip(part.original_order_ids, part.components[cid].normalized_predictions))
                part_raw = dict(zip(part.original_order_ids, part.components[cid].raw_predictions))
                assert all(np.isclose(part_norm[k], full_comp_norm[cid][k], rtol=0.0, atol=1e-12) for k in subset_ids)
                assert all(np.isclose(part_raw[k], full_comp_raw[cid][k], rtol=0.0, atol=1e-12) for k in subset_ids)


def test_k03_inference_handles_empty_tables_missing_ecog_and_unseen_categories(k03_artifact) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    with tempfile.TemporaryDirectory(prefix="k03_edge_") as tmp:
        root_empty = Path(tmp) / "empty"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_empty, n_rows=9, seed_tag="k03_empty", empty_supplementary=True
        )
        res_empty = predict_k03_inference(k03_artifact, root_empty)
        assert len(res_empty.submission) == 9
        assert np.isfinite(res_empty.ensemble_predictions).all()
        assert np.all(res_empty.ensemble_predictions >= 0.0)
        assert np.all(res_empty.ensemble_predictions <= 1.0)
        ecog_cols = [c for c in res_empty.components["component_a_aft_ecog"].raw_feature_columns if c.startswith("ecog_")]
        assert ecog_cols
        assert res_empty.components["component_a_aft_ecog"].raw_features[ecog_cols].isna().all().all()
        root_mixed = Path(tmp) / "mixed"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_mixed, n_rows=15, seed_tag="k03_mixed", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
        )
        res_mixed = predict_k03_inference(k03_artifact, root_mixed)
        assert len(res_mixed.submission) == 15
        assert np.isfinite(res_mixed.ensemble_predictions).all()
        a_raw = res_mixed.components["component_a_aft_ecog"].raw_features
        ecog_cols = [c for c in a_raw.columns if c.startswith("ecog_")]
        assert a_raw[ecog_cols].isna().all(axis=1).any()
        if "receptor_status_slot_1" in a_raw.columns:
            assert "9" in set(a_raw["receptor_status_slot_1"].astype(str))
        for cid in COMPONENT_IDS:
            part = res_mixed.components[cid]
            assert np.isfinite(part.encoded_features.to_numpy(dtype=float)).all()
            assert np.isfinite(part.normalized_predictions).all()
        root_dup = Path(tmp) / "dupid"
        write_synthetic_inference_fixture(DATA_ROOT, root_dup, n_rows=4, seed_tag="k03_dupid")
        main = pd.read_csv(root_dup / "test.csv", dtype=str, keep_default_na=False)
        pd.concat([main, main.iloc[[0]]], ignore_index=True).to_csv(root_dup / "test.csv", index=False)
        with pytest.raises(Exception):
            predict_k03_inference(k03_artifact, root_dup)


def test_k03_submission_contract_normalized_values_and_invalid_rejection(tmp_path: Path) -> None:
    ids = [f"{i:016x}" for i in range(1, 7)]
    values = [0.0, 0.125, 0.5, 0.875, 1.0, 1.0 / 3.0]
    valid = pd.DataFrame({"USUBJID": ids, "prediction": values})
    summary = validate_submission_frame(valid, ids)
    assert summary["row_count"] == 6
    assert summary["columns_exact"] is True
    assert summary["ids_unique"] is True
    assert summary["ids_match_test"] is True
    assert summary["ids_exact_string_preserved"] is True
    assert summary["predictions_finite_numeric"] is True
    assert summary["predictions_boolean_rejected"] is True
    assert summary["predictions_complex_rejected"] is True
    out = write_submission_csv(valid, tmp_path / "k03_sub.csv", expected_ids=ids)
    file_summary = validate_submission_file(out, ids)
    assert file_summary["file_utf8_valid"] is True
    assert file_summary["row_count"] == 6
    assert file_summary["ids_match_test"] is True
    raw_text = out.read_text(encoding="utf-8")
    assert raw_text.splitlines()[0] == "USUBJID,prediction"
    assert "\r" not in raw_text
    reread = pd.read_csv(out, dtype={"USUBJID": str})
    assert reread["USUBJID"].tolist() == ids
    assert np.allclose(reread["prediction"].to_numpy(dtype=float), values)
    # Leading-zero/exact string preservation.
    lead_ids = ["0000000000000001", "00000000000000ab", "00000000abcdef01"]
    lead = pd.DataFrame({"USUBJID": lead_ids, "prediction": [0.1, 0.5, 0.9]})
    lead_out = write_submission_csv(lead, tmp_path / "lead.csv", expected_ids=lead_ids)
    lead_read = pd.read_csv(lead_out, dtype=str, keep_default_na=False)
    assert lead_read["USUBJID"].tolist() == lead_ids
    bad_frames = [
        valid.rename(columns={"prediction": "risk"}),
        valid.assign(extra=1),
        valid.iloc[:-1],
        pd.concat([valid, valid.iloc[[0]]], ignore_index=True),
        valid.assign(USUBJID=[*ids[:-1], ids[0]]),
        valid.assign(prediction=[True, False, True, False, True, False]),
        valid.assign(prediction=pd.Series([True, False, True, False, True, False], dtype=bool)),
        valid.assign(prediction=[1 + 2j, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=[np.nan, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=[np.inf, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=["0.1", "0.2", "0.3", "0.4", "0.5", "0.6"]),
        valid.assign(USUBJID=["short", *ids[1:]]),
        valid.assign(USUBJID=[int(i, 16) for i in ids]),
        valid.assign(USUBJID=[f" {pid}" for pid in ids]),
    ]
    for bad in bad_frames:
        with pytest.raises(SubmissionValidationError):
            validate_submission_frame(bad, ids)
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("USUBJID,risk\n" + "\n".join(f"{i},0.5" for i in ids) + "\n", encoding="utf-8")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bad_header, ids)
    non_utf8 = tmp_path / "nonutf8.csv"
    non_utf8.write_bytes(b"USUBJID,prediction\n\xff\xfe")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(non_utf8, ids)
    bool_file = tmp_path / "bool.csv"
    bool_file.write_text("USUBJID,prediction\n" + "\n".join(f"{i},True" for i in ids) + "\n", encoding="utf-8")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bool_file, ids)
    with tempfile.TemporaryDirectory(prefix="k03_sample_") as tmpdir:
        root = Path(tmpdir)
        write_synthetic_inference_fixture(DATA_ROOT, root, n_rows=7, seed_tag="k03_sample")
        test_ids = [str(x) for x in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]]
        pd.DataFrame({"USUBJID": test_ids, "prediction": ["0.0"] * len(test_ids)}).to_csv(
            root / "sample_submission.csv", index=False
        )
        ok = validate_sample_submission_alignment(root, test_ids)
        assert ok["validated"] is True and ok["row_count"] == 7
        pd.DataFrame({"USUBJID": test_ids[:-1], "prediction": ["0.0"] * (len(test_ids) - 1)}).to_csv(
            root / "sample_submission.csv", index=False
        )
        with pytest.raises(SubmissionValidationError):
            validate_sample_submission_alignment(root, test_ids)


def test_k03_local_cli_inference_creates_valid_normalized_submission(tmp_path: Path) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.cli import main

    out = tmp_path / "k03_cli_submission.csv"
    rc = main(
        [
            "k03-infer",
            "--data-root",
            str(DATA_ROOT),
            "--inference-root",
            str(DATA_ROOT),
            "--inference-split",
            "test",
            "--config",
            str(CONFIG_PATH),
            "--validation-config",
            str(M3_CONFIG_PATH),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    assert out.is_file()
    test_ids = [str(x) for x in pd.read_csv(DATA_ROOT / "test.csv", dtype=str)["USUBJID"]]
    summary = validate_submission_file(out, test_ids)
    assert summary["row_count"] == 6
    assert summary["ids_match_test"] is True
    assert summary["predictions_finite_numeric"] is True
    frame = pd.read_csv(out, dtype={"USUBJID": str})
    assert frame["USUBJID"].tolist() == test_ids
    preds = frame["prediction"].to_numpy(dtype=float)
    assert np.isfinite(preds).all()
    assert np.all(preds >= 0.0) and np.all(preds <= 1.0)
    # CLI output matches the authoritative local pipeline predictions.
    cfg, _ = load_k03_config(CONFIG_PATH)
    art = fit_k03_production_model(
        data_root=DATA_ROOT, k03_config=cfg, validation_config_raw_text=M3_CONFIG_PATH.read_text(encoding="utf-8")
    )
    local = predict_k03_inference(art, DATA_ROOT)
    assert np.allclose(preds, local.ensemble_predictions, rtol=0.0, atol=1e-12)
