from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k02_pipeline import (
    K02_LOCKED_MODEL_PARAMS,
    SubmissionValidationError,
    aggregate_run_summary,
    build_aft_target_bounds_summary,
    fit_k02_production_model,
    load_k02_config,
    predict_k02_inference,
    run_k02_calibration,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.modeling.types import SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k02_calibration.json"
M6_CONFIG_PATH = REPO_ROOT / "configs" / "m6_advanced_survival_modeling.json"
K01_CONFIG_PATH = REPO_ROOT / "configs" / "k01_calibration.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"


@pytest.fixture(scope="module")
def k02_artifact():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, _ = load_k02_config(CONFIG_PATH)
    raw = M3_CONFIG_PATH.read_text(encoding="utf-8")
    return fit_k02_production_model(
        data_root=DATA_ROOT, k02_config=cfg, validation_config_raw_text=raw
    )


def test_k02_config_matches_m6_locked_parameters_and_k01_feature_contract() -> None:
    cfg, sha = load_k02_config(CONFIG_PATH)
    assert len(sha) == 64
    assert cfg["starting_checkpoint"] == "3a44841ddb71db028fb52d0e19cbd43dce128482"
    assert cfg["candidate_id"] == "C1_AFT_XGB_ECOG"
    assert cfg["locked_configuration_id"] == "aft_d2_eta0.05_n100"
    assert cfg["feature_blocks"] == ["clinical_baseline", "ecog"]
    assert cfg["missingness_policy"] == "clinical_value_focused"
    assert cfg["raw_feature_count"] == 30
    m6 = json.loads(M6_CONFIG_PATH.read_text(encoding="utf-8"))
    grid = m6["model_grids"]["aft_xgb"]
    locked = next(c for c in grid["configs"] if c["config_id"] == "aft_d2_eta0.05_n100")
    expected = dict(grid["shared_params"])
    for key, value in locked.items():
        if key not in {"config_id", "simplicity_rank"}:
            expected[key] = value
    model = cfg["model"]
    assert model["objective"] == "survival:aft"
    assert model["library"] == "xgboost-cpu"
    assert model["library_version"] == "3.5.0"
    assert float(model["time_offset_days"]) == float(grid["offset_days"]) == 99.0
    for key, expected_value in K02_LOCKED_MODEL_PARAMS.items():
        assert expected_value == expected[key]
        assert model[key] == expected[key]
    assert model["negative_predictions_allowed"] is True
    assert model["early_stopping_used"] is False
    assert cfg["production_training"]["fit_partition"] == "frozen_development_partition"
    assert cfg["production_training"]["fit_grid_search"] is False
    k01 = json.loads(K01_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["raw_feature_columns"] == k01["raw_feature_columns"]
    assert cfg["preprocessing"] == k01["preprocessing"]
    assert cfg["validation"] == k01["validation"]
    assert cfg["notebook"]["code_only"] is True
    assert cfg["model"]["target_transform"].startswith("tau = PROGRESSDAY - 99")
    assert "negative" in model["prediction_semantics"].lower()


def test_k02_target_bounds_helper_observed_censor_and_invalid_times() -> None:
    targets = SurvivalTargets(
        event=np.array([1, 1, 0, 0], dtype=int),
        time=np.array([100.0, 250.5, 99.1, 900.0], dtype=float),
    )
    summary = build_aft_target_bounds_summary(targets, offset_days=99.0)
    assert summary["n_rows"] == 4
    assert summary["n_events"] == 2 and summary["n_censored"] == 2
    assert summary["tau_min"] == pytest.approx(0.1)
    assert summary["tau_max"] == pytest.approx(801.0)
    assert summary["observed_lower_equals_upper_equals_tau"] is True
    assert summary["censored_lower_equals_tau"] is True
    assert summary["censored_upper_positive_inf"] is True
    assert summary["lower_bound_equals_tau_all"] is True
    with pytest.raises(Exception):
        build_aft_target_bounds_summary(
            SurvivalTargets(event=np.array([1]), time=np.array([99.0])),
            offset_days=99.0,
        )


def test_k02_production_fit_uses_frozen_dev_partition_and_aft_semantics(k02_artifact) -> None:
    cfg, _ = load_k02_config(CONFIG_PATH)
    art = k02_artifact
    assert len(art.dev_ids) == 974
    assert art.confirmation_patient_count == 172
    assert art.dev_membership_sha256 == cfg["validation"]["development_membership_sha256"]
    assert art.split_fingerprints_verified is True
    assert art.raw_training_features.shape == (974, 30)
    assert art.encoded_training_matrix.shape == (974, 39)
    assert list(art.raw_training_features.columns) == cfg["raw_feature_columns"]
    assert "USUBJID" not in art.raw_training_features.columns
    assert "PROGRESS" not in art.raw_training_features.columns
    assert "PROGRESSDAY" not in art.raw_training_features.columns
    assert "STUDYTYPE" not in art.raw_training_features.columns
    assert art.training_target_counts == {"n_patients": 974, "events": 515, "censored": 459}
    diag = art.model_diagnostics
    assert diag["objective"] == "survival:aft"
    assert diag["aft_loss_distribution"] == "normal"
    assert diag["aft_loss_distribution_scale"] == 1.0
    assert diag["time_offset_days"] == 99.0
    assert diag["time_transform"] == "tau = PROGRESSDAY - 99"
    assert diag["convergence_status"] == "completed_fixed_rounds"
    assert diag["early_stopping_used"] is False
    assert diag["fixed_train_budget_no_early_stopping"] is True
    assert diag["num_boost_round"] == 100
    assert diag["n_rows"] == 974 and diag["n_features"] == 39
    assert diag["n_events"] == 515 and diag["n_censored"] == 459
    assert diag["model_params"] == {
        "max_depth": 2,
        "eta": 0.05,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "seed": 0,
        "nthread": 2,
    }
    assert diag["booster_num_boosted_rounds"] == 100
    assert art.booster_num_boosted_rounds == 100
    assert art.model_params == diag["model_params"]
    assert len(art.model_structure_sha256) == 64
    tb = art.target_bounds
    assert tb["n_rows"] == 974 and tb["n_events"] == 515 and tb["n_censored"] == 459
    assert tb["offset_days"] == 99.0
    assert tb["tau_min"] == 1.0
    assert tb["observed_lower_equals_upper_equals_tau"] is True
    assert tb["observed_lower_equals_tau"] is True
    assert tb["observed_upper_equals_tau"] is True
    assert tb["censored_lower_equals_tau"] is True
    assert tb["censored_upper_positive_inf"] is True
    assert tb["lower_bound_equals_tau_all"] is True
    # Full development production predictions are finite and may be negative.
    inf = predict_k02_inference(art, DATA_ROOT)
    assert len(inf.predictions) == 6
    assert np.isfinite(inf.predictions).all()
    assert inf.validation_summary["predictions_may_be_negative"] is True
    assert inf.validation_summary["predictions_finite_numeric"] is True
    # Summary carries AFT semantics and finite prediction statement.
    from novartis_pfs.deployment.k02_pipeline import K02RunResult
    result = K02RunResult(
        training=art,
        inference=inf,
        submission_path=None,
        submission_summary=dict(inf.validation_summary),
        sample_submission_summary=validate_sample_submission_alignment(
            DATA_ROOT, inf.original_order_ids
        ),
    )
    summary = aggregate_run_summary(result)
    assert summary["objective"] == "survival:aft"
    assert summary["booster_num_boost_round"] == 100
    assert summary["negative_predictions_allowed"] is True
    assert summary["inference_predictions_finite_numeric"] is True
    assert summary["model_structure_sha256"] == art.model_structure_sha256
    assert summary["target_bounds"] == art.target_bounds


def test_k02_inference_dynamic_sizes_mixed_studytpe_and_row_order(k02_artifact) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    with tempfile.TemporaryDirectory(prefix="k02_sizes_") as tmp:
        sizes = {}
        for n in (1, 3, 17, 137):
            root = Path(tmp) / f"n{n}"
            write_synthetic_inference_fixture(
                DATA_ROOT,
                root,
                n_rows=n,
                seed_tag=f"k02_size{n}",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
            )
            inf = predict_k02_inference(k02_artifact, root)
            assert len(inf.submission) == n
            assert len(set(inf.submission["USUBJID"])) == n
            assert np.isfinite(inf.predictions).all()
            assert inf.validation_summary["row_count"] == n
            assert inf.validation_summary["ids_match_test"] is True
            assert inf.validation_summary["predictions_may_be_negative"] is True
            test_ids = [
                str(x)
                for x in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]
            ]
            assert list(inf.original_order_ids) == test_ids
            sample = validate_sample_submission_alignment(root, test_ids)
            assert sample["validated"] is True and sample["row_count"] == n
            sizes[n] = inf
        assert any(np.any(pred < 0) for pred in [x.predictions for x in sizes.values()])
        # Row-order invariance including shuffled supplementary tables / duplicate ECOG keys.
        root_a = Path(tmp) / "order_a"
        root_b = Path(tmp) / "order_b"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_a, n_rows=15, seed_tag="order", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
        )
        write_synthetic_inference_fixture(
            DATA_ROOT, root_b, n_rows=15, seed_tag="order", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
            row_order_reverse=True,
        )
        for table in (root_b / "test").glob("*.csv"):
            frame = pd.read_csv(table, dtype=str, keep_default_na=False)
            frame.sample(frac=1.0, random_state=11).to_csv(table, index=False)
        res_a = predict_k02_inference(k02_artifact, root_a)
        res_b = predict_k02_inference(k02_artifact, root_b)
        map_a = dict(zip(res_a.submission["USUBJID"], res_a.predictions))
        map_b = dict(zip(res_b.submission["USUBJID"], res_b.predictions))
        assert set(map_a) == set(map_b)
        assert all(np.isclose(map_a[k], map_b[k], rtol=0, atol=1e-12) for k in map_a)


def test_k02_inference_handles_empty_tables_missing_ecog_unseen_and_invalid_ids(k02_artifact) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    with tempfile.TemporaryDirectory(prefix="k02_edge_") as tmp:
        root_empty = Path(tmp) / "empty"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_empty, n_rows=9, seed_tag="empty", empty_supplementary=True
        )
        res_empty = predict_k02_inference(k02_artifact, root_empty)
        assert len(res_empty.submission) == 9
        assert np.isfinite(res_empty.predictions).all()
        ecog_cols = [c for c in res_empty.raw_feature_columns if c.startswith("ecog_")]
        assert res_empty.raw_features[ecog_cols].isna().all().all()
        root_mixed = Path(tmp) / "mixed"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_mixed, n_rows=15, seed_tag="mixed", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True,
            duplicate_ecog_keys=True, missing_optional_measurements=True,
        )
        res_mixed = predict_k02_inference(k02_artifact, root_mixed)
        assert len(res_mixed.submission) == 15
        assert np.isfinite(res_mixed.predictions).all()
        ecog_cols = [c for c in res_mixed.raw_feature_columns if c.startswith("ecog_")]
        assert res_mixed.raw_features[ecog_cols].isna().all(axis=1).any()
        assert "9" in set(res_mixed.raw_features["receptor_status_slot_1"].astype(str))
        assert np.isfinite(res_mixed.encoded_features.to_numpy(dtype=float)).all()
        root_bad = Path(tmp) / "badid"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_bad, n_rows=4, seed_tag="badid", invalid_id_row=True
        )
        with pytest.raises(Exception):
            predict_k02_inference(k02_artifact, root_bad)
        root_dup = Path(tmp) / "dupid"
        write_synthetic_inference_fixture(DATA_ROOT, root_dup, n_rows=4, seed_tag="dupid")
        main = pd.read_csv(root_dup / "test.csv", dtype=str, keep_default_na=False)
        pd.concat([main, main.iloc[[0]]], ignore_index=True).to_csv(
            root_dup / "test.csv", index=False
        )
        with pytest.raises(Exception):
            predict_k02_inference(k02_artifact, root_dup)


def test_k02_submission_contract_allows_negative_predictions_and_rejects_invalid(
    tmp_path: Path,
) -> None:
    ids = [f"{i:016x}" for i in range(1, 7)]
    negative_values = [-123.45, -0.0001, 0.0, 0.0001, 3.14, 999.0]
    valid = pd.DataFrame({"USUBJID": ids, "prediction": negative_values})
    summary = validate_submission_frame(valid, ids)
    assert summary["row_count"] == 6
    assert summary["predictions_may_be_negative"] is True
    assert summary["predictions_finite_numeric"] is True
    out = write_submission_csv(valid, tmp_path / "k02_sub.csv", expected_ids=ids)
    file_summary = validate_submission_file(out, ids)
    assert file_summary["file_utf8_valid"] is True
    assert file_summary["predictions_may_be_negative"] is True
    reread = pd.read_csv(out, dtype={"USUBJID": str})
    assert reread["USUBJID"].tolist() == ids
    assert np.allclose(reread["prediction"].to_numpy(), negative_values)
    # Leading-zero/id exact string preservation.
    ids_lead = ["0000000000000001", "000000000000000a", "00000000abcdef01"]
    frame_lead = pd.DataFrame(
        {"USUBJID": ids_lead, "prediction": [-1.0, -0.5, 2.0]}
    )
    out_lead = write_submission_csv(frame_lead, tmp_path / "lead.csv", expected_ids=ids_lead)
    reread_lead = pd.read_csv(out_lead, dtype=str, keep_default_na=False)
    assert reread_lead["USUBJID"].tolist() == ids_lead
    bad_frames = [
        valid.rename(columns={"prediction": "risk"}),
        valid.assign(extra=1),
        valid.iloc[:-1],
        pd.concat([valid, valid.iloc[[0]]], ignore_index=True),
        valid.assign(prediction=[True, False, True, False, True, False]),
        valid.assign(prediction=pd.Series([True, False, True, False, True, False], dtype=bool)),
        valid.assign(prediction=[1 + 2j, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=[np.nan, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=[np.inf, 0.2, 0.3, 0.4, 0.5, 0.6]),
        valid.assign(prediction=["0.1", "0.2", "0.3", "0.4", "0.5", "0.6"]),
        valid.assign(USUBJID=["short", *ids[1:]]),
        valid.assign(USUBJID=[int(i, 16) for i in ids]),
    ]
    for bad in bad_frames:
        with pytest.raises(SubmissionValidationError):
            validate_submission_frame(bad, ids)
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text(
        "USUBJID,risk\n" + "\n".join(f"{i},-1.0" for i in ids) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bad_header, ids)
    non_utf8 = tmp_path / "nonutf8.csv"
    non_utf8.write_bytes(b"USUBJID,prediction\n\xff\xfe")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(non_utf8, ids)
    bool_file = tmp_path / "bool.csv"
    bool_file.write_text(
        "USUBJID,prediction\n" + "\n".join(f"{i},True" for i in ids) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bool_file, ids)
    with tempfile.TemporaryDirectory(prefix="k02_sample_") as tmp:
        root = Path(tmp)
        write_synthetic_inference_fixture(DATA_ROOT, root, n_rows=7, seed_tag="sample_k02")
        test_ids = [
            str(x) for x in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]
        ]
        pd.DataFrame(
            {"USUBJID": test_ids, "prediction": ["0.0"] * len(test_ids)}
        ).to_csv(root / "sample_submission.csv", index=False)
        ok = validate_sample_submission_alignment(root, test_ids)
        assert ok["validated"] is True and ok["row_count"] == 7
        pd.DataFrame(
            {"USUBJID": test_ids[:-1], "prediction": ["0.0"] * (len(test_ids) - 1)}
        ).to_csv(root / "sample_submission.csv", index=False)
        with pytest.raises(SubmissionValidationError):
            validate_sample_submission_alignment(root, test_ids)


def test_k02_local_cli_inference_creates_valid_negative_prediction_submission(
    tmp_path: Path,
) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.cli import main

    out = tmp_path / "k02_cli_submission.csv"
    rc = main(
        [
            "k02-infer",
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
    test_ids = [
        str(x) for x in pd.read_csv(DATA_ROOT / "test.csv", dtype=str)["USUBJID"]
    ]
    summary = validate_submission_file(out, test_ids)
    assert summary["row_count"] == 6
    assert summary["ids_match_test"] is True
    assert summary["predictions_may_be_negative"] is True
    frame = pd.read_csv(out, dtype={"USUBJID": str})
    assert np.isfinite(frame["prediction"].to_numpy(dtype=float)).all()
    assert bool((frame["prediction"].to_numpy(dtype=float) < 0).any())
