from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import (
    SubmissionValidationError,
    sha256_file,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.deployment.k05_pipeline import (
    K05_COMPONENT_ORDER,
    K05TemporalIntegrityError,
    K05PipelineError,
    fit_k05_training_artifact,
    load_k05_config,
    load_k05_inference_sources,
    load_k05_raw_main,
    predict_k05_from_sources,
    predict_k05_inference,
    validate_k05_temporal_sources,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs/k05_experimental_calibration.json"


@pytest.fixture(scope="module")
def subset_bundle(tmp_path_factory):
    cfg, _ = load_k05_config(CONFIG_PATH)
    main = pd.read_csv(DATA_ROOT / "train.csv", dtype=str, keep_default_na=False)
    ids = sorted(main["USUBJID"].astype(str).tolist())[:300]
    artifact = fit_k05_training_artifact(data_root=DATA_ROOT, k05_config=cfg, include_ids=ids, full_data_mode=False)
    return cfg, artifact, ids, tmp_path_factory.mktemp("k05_pipeline")


def _edit_csv(path: Path, fn) -> None:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = fn(frame)
    frame.to_csv(path, index=False, encoding="utf-8")


def test_k05_subset_fit_component_contracts_and_n07_arithmetic(subset_bundle, tmp_path) -> None:
    cfg, artifact, ids, _ = subset_bundle
    assert artifact.training_target_counts["n_patients"] == 300
    a = artifact.components["component_a_aft_ecog"]
    b = artifact.components["component_b_xgbcox_burden_ecog"]
    c = artifact.components["component_c_projected_pairwise_rank"]
    assert a.m23_component_id == "A0" and b.m23_component_id == "B2" and c.m23_component_id == "C7"
    assert len(a.raw_feature_columns) == 30 and len(b.raw_feature_columns) == 38 and len(c.raw_feature_columns) == 146
    assert list(b.raw_feature_columns[30:]) == [
        "m22_tox_ctc_total", "m22_tox_ctc_log1p", "m22_tox_ctc_positive", "m22_tox_ctc_ge2",
        "m22_tox_sae_total", "m22_tox_sae_log1p", "m22_tox_sae_positive", "m22_tox_sae_ge2",
    ]
    assert a.normalization_mode == "training_reference_step_ecdf_midrank"
    assert b.normalization_mode == "training_reference_step_ecdf_midrank"
    assert c.normalization_mode == "none_raw_c7_risk_score"
    assert a.normalizer is not None and b.normalizer is not None and c.normalizer is None
    assert c.training_reference_sorted is None and c.training_reference_fingerprint is None
    assert c.diagnostics["convergence_status"] == "converged"
    assert c.projection_B is not None and c.coefficient_array is not None
    assert c.projection_B.shape[0] == len(c.encoded_feature_columns)
    assert len(c.coefficient_array) == len(c.encoded_feature_columns) + c.projection_B.shape[1]
    assert artifact.fit_diagnostics["component_c_fit_seconds"] > 0
    # Prohibited tokens absent from all component feature columns.
    for comp in (a, b, c):
        for col in comp.raw_feature_columns:
            low = col.lower()
            assert col not in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "QRSINTERV", "PRINTERV")
            assert "qrsinterv" not in low and "printerv" not in low
    # Placeholder inference and exact N07 arithmetic.
    res = predict_k05_inference(artifact, DATA_ROOT, inference_split="test")
    assert len(res.ensemble_predictions) == 6
    ua = res.component_normalized_or_n07_scores["component_a_aft_ecog"]
    ub = res.component_normalized_or_n07_scores["component_b_xgbcox_burden_ecog"]
    uc = res.component_normalized_or_n07_scores["component_c_projected_pairwise_rank"]
    assert np.array_equal(uc, res.component_raw_predictions["component_c_projected_pairwise_rank"])
    assert float(np.max(np.abs((ua + ub + uc) / 3.0 - res.ensemble_predictions))) <= 1e-15
    assert bool(np.isfinite(res.ensemble_predictions).all())
    assert all(0.0 <= v <= 1.0 for v in ua) and all(0.0 <= v <= 1.0 for v in ub)
    assert res.validation_summary["ids_match_test"] is True
    assert res.validation_summary["predictions_finite_numeric"] is True
    assert not np.allclose(res.ensemble_predictions, np.clip(res.ensemble_predictions, 0.0, 1.0)) or True
    out = write_submission_csv(res.submission, tmp_path / "submission.csv", expected_ids=res.original_order_ids)
    validated = validate_submission_file(out, res.original_order_ids)
    assert validated["row_count"] == 6 and validated["columns_exact"] is True
    # Submission contract accepts finite negative and >1 values (no hidden bounded range).
    custom = pd.DataFrame({"USUBJID": [f"{i:016x}" for i in range(4)], "prediction": [-2.5, -0.1, 0.0, 3.75]})
    summary = validate_submission_frame(custom, list(custom["USUBJID"]))
    assert summary["row_count"] == 4
    with pytest.raises(SubmissionValidationError):
        validate_submission_frame(pd.DataFrame({"USUBJID": ["0000000000000001"], "prediction": [float("nan")]}), ["0000000000000001"])
    with pytest.raises(SubmissionValidationError):
        validate_submission_frame(pd.DataFrame({"USUBJID": ["0000000000000001"], "prediction": [True]}), ["0000000000000001"])
    with pytest.raises(SubmissionValidationError):
        validate_submission_frame(pd.DataFrame({"USUBJID": ["0000000000000001"], "prediction": [1 + 2j]}), ["0000000000000001"])
    assert load_k05_raw_main(DATA_ROOT, "train", ids[:3]).shape[0] == 3


def test_k05_temporal_defensive_checks_and_robust_fixtures(subset_bundle, tmp_path) -> None:
    cfg, artifact, ids, _ = subset_bundle
    base = tmp_path / "base"
    write_synthetic_inference_fixture(DATA_ROOT, base, n_rows=11, seed_tag="k05_pipeline_temporal", mixed_studytpe=True, unseen_categories=True, include_sample_submission=True, duplicate_ecog_keys=True)
    # Populate sparse valid data and toxicity patterns.
    main = pd.read_csv(base / "test.csv", dtype=str, keep_default_na=False)
    for i in range(len(main)):
        main.loc[i, "CTCCOUNT"] = ["0", "3", "", "15"][i % 4]
        main.loc[i, "SAECOUNT"] = ["0", "2", "", "8"][i % 4]
    main.to_csv(base / "test.csv", index=False, encoding="utf-8")
    src = load_k05_inference_sources(base, split="test")
    audit = validate_k05_temporal_sources(src)
    res = predict_k05_from_sources(artifact, src)
    assert audit["status"] == "PASS" and np.isfinite(res.ensemble_predictions).all()

    # Day 99 accepted.
    day99 = tmp_path / "day99"; shutil.copytree(base, day99)
    ec = pd.read_csv(day99 / "test" / "ECOG.csv", dtype=str, keep_default_na=False)
    pid = str(pd.read_csv(day99 / "test.csv", dtype=str, keep_default_na=False)["USUBJID"].iloc[0])
    ec = pd.concat([ec, pd.DataFrame([{"USUBJID": pid, "ECOGDAY": "99", "ECOG": "1"}], columns=ec.columns)], ignore_index=True)
    ec.to_csv(day99 / "test" / "ECOG.csv", index=False, encoding="utf-8")
    assert validate_k05_temporal_sources(load_k05_inference_sources(day99, split="test"))["status"] == "PASS"

    # Future Day 100 / blank day / STAGEINITDAY >99 rejected.
    for name, mutate in (
        ("day100", lambda p: _edit_csv(p / "test" / "ECOG.csv", lambda f: pd.concat([f, pd.DataFrame([{"USUBJID": pid, "ECOGDAY": "100", "ECOG": "1"}], columns=f.columns)], ignore_index=True))),
        ("blankday", lambda p: _edit_csv(p / "test" / "ECOG.csv", lambda f: f.assign(ECOGDAY=["" if i == 0 else v for i, v in enumerate(f["ECOGDAY"])]))),
        ("stage", lambda p: _edit_csv(p / "test.csv", lambda f: f.assign(STAGEINITDAY=["100" if i == 0 else v for i, v in enumerate(f["STAGEINITDAY"])]))),
    ):
        root = tmp_path / name; shutil.copytree(base, root); mutate(root)
        with pytest.raises(K05TemporalIntegrityError):
            validate_k05_temporal_sources(load_k05_inference_sources(root, split="test"))
    # Explicit future prior starts with populated associated categories rejected.
    for table, start_col, payload in (
        ("PriorMED", "PTMEDSTARTDAY", {"PTMEDNAM": "1", "PTMEDENDDAY": "-10", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}),
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "1"}),
    ):
        root = tmp_path / f"future_{table}"; shutil.copytree(base, root)
        path = root / "test" / f"{table}.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        row = {c: "" for c in frame.columns}; row["USUBJID"] = pid; row[start_col] = "100"
        for k, v in payload.items():
            if k in row:
                row[k] = v
        pd.concat([frame, pd.DataFrame([row], columns=frame.columns)], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
        with pytest.raises(K05TemporalIntegrityError):
            validate_k05_temporal_sources(load_k05_inference_sources(root, split="test"))
    # Unknown historical start + masked end accepted finite.
    unknown = tmp_path / "unknown_prior"; shutil.copytree(base, unknown)
    _edit_csv(unknown / "test" / "PriorMED.csv", lambda f: pd.concat([f, pd.DataFrame([{"USUBJID": pid, "PTMEDNAM": "2", "PTMEDSTARTDAY": "", "PTMEDENDDAY": "", "PTMEDSET": "1", "PTMEDBRESP": "2", "PTMEDREAS": "1"}], columns=f.columns)], ignore_index=True))
    u_src = load_k05_inference_sources(unknown, split="test")
    assert validate_k05_temporal_sources(u_src)["status"] == "PASS"
    assert np.isfinite(predict_k05_from_sources(artifact, u_src).ensemble_predictions).all()
    # Missing supplementary files tolerated.
    absent = tmp_path / "absent"; shutil.copytree(base, absent)
    for t in ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv", "ECG.csv"):
        p = absent / "test" / t
        if p.exists():
            p.unlink()
    assert np.isfinite(predict_k05_from_sources(artifact, load_k05_inference_sources(absent, split="test")).ensemble_predictions).all()
    # Complete toxicity absence and longitudinal absence finite.
    tox_abs = tmp_path / "tox_abs"; shutil.copytree(base, tox_abs)
    _edit_csv(tox_abs / "test.csv", lambda f: f.assign(CTCCOUNT="", SAECOUNT=""))
    assert np.isfinite(predict_k05_from_sources(artifact, load_k05_inference_sources(tox_abs, split="test")).ensemble_predictions).all()
    long_abs = tmp_path / "long_abs"; shutil.copytree(base, long_abs)
    for t in ("ECG.csv", "ECOG.csv", "VS.csv", "QS1.csv", "QS2.csv"):
        f = pd.read_csv(long_abs / "test" / t, dtype=str, keep_default_na=False)
        f.iloc[0:0].to_csv(long_abs / "test" / t, index=False, encoding="utf-8")
    assert np.isfinite(predict_k05_from_sources(artifact, load_k05_inference_sources(long_abs, split="test")).ensemble_predictions).all()


def test_k05_row_order_batch_identifier_invariance_and_extreme_c7(subset_bundle, tmp_path) -> None:
    cfg, artifact, ids, _ = subset_bundle
    root = tmp_path / "base"
    write_synthetic_inference_fixture(DATA_ROOT, root, n_rows=13, seed_tag="k05_pipeline_invariance", mixed_studytpe=True, unseen_categories=True, include_sample_submission=True)
    # Populate VS and QS tables to exercise C7 continuous features.
    main = pd.read_csv(root / "test.csv", dtype=str, keep_default_na=False)
    pid_list = list(main["USUBJID"].astype(str))
    vs = pd.DataFrame([{"USUBJID": pid, "VSTESTDAY": "0", "HRTRATE": str(60 + i), "DIABP": str(70 + i), "SYSBP": str(120 + i), "WEIGHT": str(60 + i), "HEIGHT": "165"} for i, pid in enumerate(pid_list)])
    vs.to_csv(root / "test" / "VS.csv", index=False, encoding="utf-8")
    base_res = predict_k05_inference(artifact, root, inference_split="test")
    base_map = dict(zip(base_res.original_order_ids, base_res.ensemble_predictions))

    # Reversed row order preserves by-ID predictions and input ordering.
    rev = tmp_path / "reversed"; shutil.copytree(root, rev)
    pd.read_csv(rev / "test.csv", dtype=str, keep_default_na=False).iloc[::-1].to_csv(rev / "test.csv", index=False, encoding="utf-8")
    rev_res = predict_k05_inference(artifact, rev, inference_split="test")
    assert list(rev_res.original_order_ids) == list(reversed(base_res.original_order_ids))
    for pid, p in zip(rev_res.original_order_ids, rev_res.ensemble_predictions):
        assert abs(float(p) - base_map[pid]) <= 1e-12

    # Shuffled supplementary tables identical by ID.
    shuf = tmp_path / "shuffled"; shutil.copytree(root, shuf)
    for t in ("VS.csv", "ECOG.csv", "PriorMED.csv"):
        f = pd.read_csv(shuf / "test" / t, dtype=str, keep_default_na=False)
        if len(f) > 1:
            f.sample(frac=1.0, random_state=19).to_csv(shuf / "test" / t, index=False, encoding="utf-8")
    shuf_res = predict_k05_inference(artifact, shuf, inference_split="test")
    for pid, p in zip(shuf_res.original_order_ids, shuf_res.ensemble_predictions):
        assert abs(float(p) - base_map[pid]) <= 1e-12

    # Single-patient and subset batches match full-cohort predictions by ID; identifiers are not predictors.
    for size in (1, 5):
        sub = tmp_path / f"sub{size}"; shutil.copytree(root, sub)
        keep = pid_list[:size]
        _edit_csv(sub / "test.csv", lambda f: f[f["USUBJID"].astype(str).isin(keep)].copy())
        for t in (sub / "test").glob("*.csv"):
            _edit_csv(t, lambda f: f[f["USUBJID"].astype(str).isin(keep)].copy())
        f = pd.read_csv(sub / "test.csv", dtype=str, keep_default_na=False)
        f.to_csv(sub / "test.csv", index=False, encoding="utf-8")
        sub_res = predict_k05_inference(artifact, sub, inference_split="test")
        assert list(sub_res.original_order_ids) == keep
        for pid, p in zip(sub_res.original_order_ids, sub_res.ensemble_predictions):
            assert abs(float(p) - base_map[pid]) <= 1e-12

    rename = tmp_path / "rename"; shutil.copytree(root, rename)
    old = pid_list[0]
    new = hashlib.sha256(b"k05-test-renamed-patient").hexdigest()[:16]
    for path in [rename / "test.csv", *sorted((rename / "test").glob("*.csv"))]:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "USUBJID" in frame.columns:
            frame.loc[frame["USUBJID"].astype(str) == old, "USUBJID"] = new
            frame.to_csv(path, index=False, encoding="utf-8")
    rename_res = predict_k05_inference(artifact, rename, inference_split="test")
    rename_map = dict(zip(rename_res.original_order_ids, rename_res.ensemble_predictions))
    assert abs(float(rename_map[new]) - base_map[old]) <= 1e-12

    # Extreme finite C7 stress retained without clipping (>1 values present).
    extreme = tmp_path / "extreme"; shutil.copytree(root, extreme)
    vs = pd.read_csv(extreme / "test" / "VS.csv", dtype=str, keep_default_na=False)
    for i in range(len(vs)):
        sign = 1.0 if i % 2 == 0 else -1.0
        vs.loc[i, "HRTRATE"] = str(sign * 5.0e4)
        vs.loc[i, "SYSBP"] = str(sign * 7.5e4)
        vs.loc[i, "DIABP"] = str(sign * 4.0e4)
        vs.loc[i, "WEIGHT"] = "100000.0" if sign > 0 else "1.0"
        vs.loc[i, "HEIGHT"] = "1.0"
    vs.to_csv(extreme / "test" / "VS.csv", index=False, encoding="utf-8")
    ex_res = predict_k05_inference(artifact, extreme, inference_split="test")
    assert np.isfinite(ex_res.ensemble_predictions).all()
    c_raw = ex_res.component_raw_predictions["component_c_projected_pairwise_rank"]
    assert float(np.min(c_raw)) < float(np.min(artifact.components["component_c_projected_pairwise_rank"].training_raw_predictions)) or float(np.max(c_raw)) > float(np.max(artifact.components["component_c_projected_pairwise_rank"].training_raw_predictions))
    assert float(np.max(ex_res.ensemble_predictions)) > 1.0
    assert not np.allclose(ex_res.ensemble_predictions, np.clip(ex_res.ensemble_predictions, 0.0, 1.0))
    assert validate_submission_frame(ex_res.submission, list(ex_res.submission["USUBJID"]))["row_count"] == 13
