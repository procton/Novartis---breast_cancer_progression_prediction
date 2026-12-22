from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k01_pipeline import (
    K01RunResult,
    SubmissionValidationError,
    aggregate_run_summary,
    fit_k01_production_model,
    load_k01_config,
    predict_k01_inference,
    run_k01_calibration,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    M5InferenceSources,
    M5SharedFeatureSources,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
    load_m5_inference_sources,
    m5_feature_specs,
)
from novartis_pfs.features.factory import FeatureFactoryError
from novartis_pfs.modeling.types import (
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k01_calibration.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"


@pytest.fixture(scope="module")
def k01_artifact():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, _ = load_k01_config(CONFIG_PATH)
    raw = M3_CONFIG_PATH.read_text(encoding="utf-8")
    return fit_k01_production_model(
        data_root=DATA_ROOT, k01_config=cfg, validation_config_raw_text=raw
    )


def _labeled_sources_from_fixture(root: Path, split: str = "test") -> M5FeatureSources:
    inf = load_m5_inference_sources(root, split=split)
    n = len(inf.alignment.patient_ids)
    targets = SurvivalTargets(
        event=np.zeros(n, dtype=int),
        time=np.full(n, 200.0, dtype=float),
    )
    legacy = {
        table: inf.supplementary_sources[table].loc[:, list(cols)].copy(deep=True)
        for table, cols in __import__(
            "novartis_pfs.features.factory", fromlist=["LONGITUDINAL_COLUMNS"]
        ).LONGITUDINAL_COLUMNS.items()
        if table in inf.supplementary_sources
    }
    return M5FeatureSources(
        main_source=inf.main_source.copy(deep=True),
        supplementary_sources={k: v.copy(deep=True) for k, v in inf.supplementary_sources.items()},
        targets=targets,
        alignment=inf.alignment,
        metadata=inf.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def test_shared_source_abstraction_labels_optional_and_no_targets_for_inference() -> None:
    assert issubclass(M5FeatureSources, M5SharedFeatureSources)
    assert issubclass(M5InferenceSources, M5SharedFeatureSources)
    # Inference source class deliberately has no targets field at all.
    assert "targets" not in M5InferenceSources.__dataclass_fields__
    assert "targets" not in M5SharedFeatureSources.__dataclass_fields__
    assert "targets" in M5FeatureSources.__dataclass_fields__
    with tempfile.TemporaryDirectory(prefix="k01_shared_") as tmp:
        fixture = write_synthetic_inference_fixture(DATA_ROOT, tmp, n_rows=12, seed_tag="shared")
        inf_features = build_m5_inference_features(
            load_m5_inference_sources(tmp), blocks=["clinical_baseline", "ecog"]
        )
        assert not hasattr(inf_features, "targets")
        labeled = build_m5_feature_dataset(
            _labeled_sources_from_fixture(Path(tmp)), blocks=["clinical_baseline", "ecog"]
        )
        pd.testing.assert_frame_equal(labeled.X, inf_features.X)
        assert labeled.manifest["raw_feature_columns"] == inf_features.manifest["raw_feature_columns"]
        assert "USUBJID" not in inf_features.X.columns
        assert "PROGRESS" not in inf_features.X.columns
        assert "PROGRESSDAY" not in inf_features.X.columns
        assert "STUDYTYPE" not in inf_features.X.columns


def test_inference_loader_dynamic_sizes_mixed_studytpe_and_target_columns_ignored() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, _ = load_k01_config(CONFIG_PATH)
    with tempfile.TemporaryDirectory(prefix="k01_sizes_") as tmp:
        for n in (1, 3, 17):
            root = Path(tmp) / f"n{n}"
            fixture = write_synthetic_inference_fixture(
                DATA_ROOT,
                root,
                n_rows=n,
                seed_tag=f"size{n}",
                mixed_studytpe=True,
                extra_target_columns=True,
                include_sample_submission=True,
            )
            inf_sources = load_m5_inference_sources(root)
            assert len(inf_sources.alignment.patient_ids) == n
            assert "targets" not in inf_sources.__dataclass_fields__
            assert set(inf_sources.metadata.study_type) <= {"1", "2"}
            if n > 1:
                assert set(inf_sources.metadata.study_type) == {"1", "2"}
            inf_features = build_m5_inference_features(
                inf_sources, blocks=cfg["feature_blocks"]
            )
            assert inf_features.X.shape[0] == n
            assert list(inf_features.X.columns) == list(cfg["raw_feature_columns"])
            # Target columns in inference CSV must not become features or targets.
            assert not any(c in inf_features.X.columns for c in ("PROGRESS", "PROGRESSDAY", "STUDYTYPE"))
            # Compare with identical fixture lacking extra target columns.
            root2 = Path(tmp) / f"n{n}_notargets"
            write_synthetic_inference_fixture(
                DATA_ROOT,
                root2,
                n_rows=n,
                seed_tag=f"size{n}",
                mixed_studytpe=True,
                extra_target_columns=False,
                include_sample_submission=True,
            )
            inf2 = build_m5_inference_features(
                load_m5_inference_sources(root2), blocks=cfg["feature_blocks"]
            )
            pd.testing.assert_frame_equal(inf_features.X, inf2.X)
            sample_summary = validate_sample_submission_alignment(
                root, inf_sources.original_order_ids
            )
            assert sample_summary["validated"] is True
            assert sample_summary["row_count"] == n
            assert sample_summary["assumed_row_count"] is False


def test_inference_handles_empty_tables_missing_ecog_duplicates_unseen_missing_and_invalid_ids(
    k01_artifact,
) -> None:
    with tempfile.TemporaryDirectory(prefix="k01_edge_") as tmp:
        # Empty supplementary tables: valid predictions, all ECOG raw features missing.
        root_empty = Path(tmp) / "empty"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_empty, n_rows=11, seed_tag="empty", empty_supplementary=True
        )
        res_empty = predict_k01_inference(k01_artifact, root_empty)
        assert len(res_empty.submission) == 11
        assert np.isfinite(res_empty.predictions).all()
        assert res_empty.raw_features[[c for c in res_empty.raw_feature_columns if c.startswith("ecog_")]].isna().all().all()
        # Missing ECOG records + conflicting duplicate visit keys + missing optional measurements + unseen category.
        root_mixed = Path(tmp) / "mixed"
        write_synthetic_inference_fixture(
            DATA_ROOT,
            root_mixed,
            n_rows=15,
            seed_tag="mixed",
            mixed_studytpe=True,
            unseen_categories=True,
            missing_ecog_patients=True,
            duplicate_ecog_keys=True,
            missing_optional_measurements=True,
        )
        res_mixed = predict_k01_inference(k01_artifact, root_mixed)
        assert len(res_mixed.submission) == 15
        assert np.isfinite(res_mixed.predictions).all() and (res_mixed.predictions > 0).all()
        # At least one patient lacks all ECOG observations.
        ecog_cols = [c for c in res_mixed.raw_feature_columns if c.startswith("ecog_")]
        assert res_mixed.raw_features[ecog_cols].isna().all(axis=1).any()
        # Unseen receptor categorical value remains visible in raw feature and encodes finitely.
        assert "9" in set(res_mixed.raw_features["receptor_status_slot_1"].astype(str))
        assert np.isfinite(res_mixed.encoded_features.to_numpy(dtype=float)).all()
        # Row-order invariance on main and supplementary tables including duplicate keys.
        root_shuffled = Path(tmp) / "shuffled"
        write_synthetic_inference_fixture(
            DATA_ROOT,
            root_shuffled,
            n_rows=15,
            seed_tag="mixed",
            mixed_studytpe=True,
            unseen_categories=True,
            missing_ecog_patients=True,
            duplicate_ecog_keys=True,
            missing_optional_measurements=True,
            row_order_reverse=True,
        )
        # Explicitly shuffle all supplementary rows (including duplicate ECOG keys).
        for table_path in (root_shuffled / "test").glob("*.csv"):
            frame = pd.read_csv(table_path, dtype=str, keep_default_na=False)
            frame.sample(frac=1.0, random_state=17).to_csv(table_path, index=False)
        res_shuf = predict_k01_inference(k01_artifact, root_shuffled)
        map_a = dict(zip(res_mixed.submission["USUBJID"], res_mixed.submission["prediction"]))
        map_b = dict(zip(res_shuf.submission["USUBJID"], res_shuf.submission["prediction"]))
        assert set(map_a) == set(map_b)
        assert all(np.isclose(map_a[k], map_b[k], rtol=0, atol=1e-12) for k in map_a)
        # Invalid ID rejected loudly.
        root_bad = Path(tmp) / "badid"
        write_synthetic_inference_fixture(
            DATA_ROOT, root_bad, n_rows=4, seed_tag="badid", invalid_id_row=True
        )
        with pytest.raises(Exception):
            load_m5_inference_sources(root_bad)
        # Duplicate ID in inference main rejected.
        root_dup = Path(tmp) / "dupid"
        write_synthetic_inference_fixture(DATA_ROOT, root_dup, n_rows=4, seed_tag="dupid")
        main = pd.read_csv(root_dup / "test.csv", dtype=str, keep_default_na=False)
        main = pd.concat([main, main.iloc[[0]]], ignore_index=True)
        main.to_csv(root_dup / "test.csv", index=False)
        with pytest.raises(Exception):
            load_m5_inference_sources(root_dup)


def test_arbitrary_cohort_size_137_and_sample_submission_alignment(k01_artifact) -> None:
    with tempfile.TemporaryDirectory(prefix="k01_137_") as tmp:
        root = Path(tmp)
        write_synthetic_inference_fixture(
            DATA_ROOT,
            root,
            n_rows=137,
            seed_tag="large",
            mixed_studytpe=True,
            include_sample_submission=True,
        )
        res = predict_k01_inference(k01_artifact, root)
        assert len(res.submission) == 137
        assert len(set(res.submission["USUBJID"])) == 137
        assert np.isfinite(res.predictions).all()
        seq = res.original_order_ids
        test_ids = [str(x) for x in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]]
        assert list(seq) == test_ids
        assert res.validation_summary["row_count"] == 137


def test_submission_frame_and_file_validation_contract(tmp_path: Path) -> None:
    ids = [f"{i:016x}" for i in range(1, 6)]
    valid = pd.DataFrame({"USUBJID": ids, "prediction": [0.1, 0.2, 0.3, 0.4, 0.5]})
    summary = validate_submission_frame(valid, ids)
    assert summary["row_count"] == 5 and summary["ids_unique"] is True
    out = write_submission_csv(valid, tmp_path / "sub.csv", expected_ids=ids)
    file_summary = validate_submission_file(out, ids)
    assert file_summary["file_utf8_valid"] is True
    # Exact ID strings including leading zeros preserved.
    ids_lead = ["0000000000000001", "000000000000000a", "00000000abcdef01"]
    frame_lead = pd.DataFrame({"USUBJID": ids_lead, "prediction": [1.0, 2.0, 3.0]})
    out_lead = write_submission_csv(frame_lead, tmp_path / "lead.csv", expected_ids=ids_lead)
    reread = pd.read_csv(out_lead, dtype=str, keep_default_na=False)
    assert reread["USUBJID"].tolist() == ids_lead
    # Rejections.
    bad_frames = [
        valid.rename(columns={"prediction": "risk"}),
        valid.assign(extra=1),
        valid.iloc[:-1],
        pd.concat([valid, valid.iloc[[0]]], ignore_index=True),
        valid.assign(prediction=[True, False, True, False, True]),
        valid.assign(prediction=pd.Series([True, False, True, False, True], dtype=bool)),
        valid.assign(prediction=[1 + 2j, 0.2, 0.3, 0.4, 0.5]),
        valid.assign(prediction=[np.nan, 0.2, 0.3, 0.4, 0.5]),
        valid.assign(prediction=[np.inf, 0.2, 0.3, 0.4, 0.5]),
        valid.assign(prediction=[True, 0.2, 0.3, 0.4, 0.5]),
        valid.assign(prediction=["0.1", "0.2", "0.3", "0.4", "0.5"]),
        valid.assign(USUBJID=["short", *ids[1:]]),
        valid.assign(USUBJID=[int(i, 16) for i in ids]),
    ]
    for bad in bad_frames:
        with pytest.raises(SubmissionValidationError):
            validate_submission_frame(bad, ids)
    # File-level contract: exact header, UTF-8, no duplicate/extra/missing IDs, finite numeric.
    bad_path = tmp_path / "bad_header.csv"
    bad_path.write_text("USUBJID,risk\n" + "\n".join(f"{i},1.0" for i in ids) + "\n", encoding="utf-8")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bad_path, ids)
    non_utf8 = tmp_path / "nonutf8.csv"
    non_utf8.write_bytes(b"USUBJID,prediction\n" + b"\xff\xfe")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(non_utf8, ids)
    bool_file = tmp_path / "bool.csv"
    bool_file.write_text("USUBJID,prediction\n" + "\n".join(f"{i},True" for i in ids) + "\n", encoding="utf-8")
    with pytest.raises(SubmissionValidationError):
        validate_submission_file(bool_file, ids)
    # Sample submission alignment rejects mismatched dynamic cohort count.
    with tempfile.TemporaryDirectory(prefix="k01_sample_") as tmp:
        root = Path(tmp)
        write_synthetic_inference_fixture(DATA_ROOT, root, n_rows=7, seed_tag="s")
        sam = pd.read_csv(root / "sample_submission.csv", dtype=str) if (root / "sample_submission.csv").exists() else None
        # Build matching sample submission for 7 rows, then mismatch.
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


def test_local_cli_inference_creates_valid_submission(tmp_path: Path) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.cli import main

    out = tmp_path / "cli_submission.csv"
    rc = main(
        [
            "k01-infer",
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
