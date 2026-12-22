from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import (
    BASE_FEATURE_COLUMNS,
    DEFAULT_TEST_IDS,
    DEFAULT_TRAIN_IDS,
    TRAIN_COLUMNS,
    make_valid_dataset,
    read_csv,
    write_csv,
)
from novartis_pfs.cli import main as cli_main
from novartis_pfs.config import RuntimeLimits, apply_thread_caps
from novartis_pfs.data.inventory import inventory_dataset
from novartis_pfs.data.loader import load_table
from novartis_pfs.data.schema import DatasetExpectations

FIXTURE_EXPECTATIONS = DatasetExpectations(train_patients=None, test_patients=None)


def error_codes(result: dict) -> set[str]:
    return {issue["code"] for issue in result["errors"]}


def warning_codes(result: dict) -> set[str]:
    return {issue["code"] for issue in result["warnings"]}


def test_valid_fixture_inventory_ok(dataset_root: Path) -> None:
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert result["ok"], result["errors"]
    assert result["error_count"] == 0
    assert result["warning_count"] == 0
    assert result["expected_file_count"] == 19
    assert result["observed_file_count"] == 19
    train = result["splits"]["train"]
    test = result["splits"]["test"]
    assert train["patients"] == 3
    assert train["columns"] == 295
    assert train["progress"]["events"] == 2
    assert train["progress"]["censored"] == 1
    assert test["patients"] == 2
    assert test["columns"] == 293
    assert test["study_type_counts"] == {"1": 1, "2": 1}
    assert result["sample_submission"]["missing_test_ids"] == 0
    assert result["sample_submission"]["extra_ids"] == 0
    assert all(len(entry["sha256"]) == 64 for entry in result["files"])

    train_frame = load_table(dataset_root / "train.csv")
    assert train_frame["USUBJID"].tolist() == list(DEFAULT_TRAIN_IDS)
    assert train_frame.columns.tolist() == list(TRAIN_COLUMNS)


def test_variable_test_sizes_and_path_flexibility(tmp_path: Path) -> None:
    for test_count in (1, 5, 9):
        test_ids = tuple(f"abcdef012345{index:04x}" for index in range(test_count))
        root = make_valid_dataset(
            tmp_path / f"data_{test_count}",
            train_ids=DEFAULT_TRAIN_IDS,
            test_ids=test_ids,
        )
        result = inventory_dataset(str(root), expectations=FIXTURE_EXPECTATIONS)
        assert result["ok"], result["errors"]
        assert result["splits"]["test"]["patients"] == test_count
        assert result["splits"]["test"]["columns"] == 293
        assert result["sample_submission"]["rows"] == test_count
        test_frame = load_table(root / "test.csv")
        assert test_frame["USUBJID"].tolist() == list(test_ids)


def test_missing_file_reported(dataset_root: Path) -> None:
    (dataset_root / "train" / "ECG.csv").unlink()
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert not result["ok"]
    assert "missing_file" in error_codes(result)
    assert result["observed_file_count"] == 18
    assert not result["all_files_present"]
    assert result["splits"]["train"]["supplementary"]["ECG"] == {"available": False}


def test_header_mismatch_reported(dataset_root: Path) -> None:
    path = dataset_root / "test" / "ECOG.csv"
    rows = read_csv(path)
    rows[0] = ["USUBJID", "ECOGDAY", "WRONG"]
    write_csv(path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "header_mismatch" in error_codes(result)
    assert result["splits"]["test"]["supplementary"]["ECOG"]["header_ok"] is False


def test_main_column_count_and_train_test_schema_mismatch(dataset_root: Path) -> None:
    train_path = dataset_root / "train.csv"
    rows = read_csv(train_path)
    rows = [row + ["EXTRA"] for row in rows]
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "main_column_count_mismatch" in error_codes(result)
    assert "train_test_schema_mismatch" in error_codes(result)

    other_root = make_valid_dataset(dataset_root.parent / "other")
    test_path = other_root / "test.csv"
    test_rows = read_csv(test_path)
    # Swap two feature columns while keeping the column count at 293.
    for row in test_rows:
        row[3], row[4] = row[4], row[3]
    write_csv(test_path, test_rows)
    result = inventory_dataset(other_root, expectations=FIXTURE_EXPECTATIONS)
    assert "train_test_schema_mismatch" in error_codes(result)
    assert "main_column_count_mismatch" not in error_codes(result)


def test_duplicate_and_empty_patient_ids(dataset_root: Path) -> None:
    train_path = dataset_root / "train.csv"
    rows = read_csv(train_path)
    rows[2][0] = rows[1][0]
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "duplicate_patient_id" in error_codes(result)
    assert result["splits"]["train"]["duplicate_id_rows"] == 1
    serialized = json.dumps(result["errors"])
    assert DEFAULT_TRAIN_IDS[0] not in serialized

    empty_root = make_valid_dataset(dataset_root.parent / "empty_ids")
    empty_train = empty_root / "train.csv"
    empty_rows = read_csv(empty_train)
    empty_rows[1][0] = ""
    write_csv(empty_train, empty_rows)
    empty_result = inventory_dataset(empty_root, expectations=FIXTURE_EXPECTATIONS)
    assert "empty_patient_id" in error_codes(empty_result)
    assert empty_result["splits"]["train"]["empty_ids"] == 1


def test_day_boundaries_and_invalid_days(dataset_root: Path) -> None:
    ecg_path = dataset_root / "train" / "ECG.csv"
    rows = read_csv(ecg_path)
    day_index = rows[0].index("ECGDAY")
    rows[1][day_index] = "99"
    rows[2][day_index] = "-1"
    write_csv(ecg_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert result["ok"], result["errors"]

    rows[1][day_index] = "100"
    write_csv(ecg_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "feature_day_gt_99" in error_codes(result)
    assert result["splits"]["train"]["supplementary"]["ECG"]["days"]["ECGDAY"]["gt_99"] == 1

    rows[1][day_index] = "not-a-day"
    write_csv(ecg_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "feature_day_non_numeric" in error_codes(result)

    train_path = dataset_root / "train.csv"
    train_rows = read_csv(train_path)
    stage_index = train_rows[0].index("STAGEINITDAY")
    train_rows[1][stage_index] = "100.0"
    write_csv(train_path, train_rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "feature_day_gt_99" in error_codes(result)


def test_progress_and_progressday_checks(dataset_root: Path) -> None:
    train_path = dataset_root / "train.csv"
    rows = read_csv(train_path)
    progress_index = rows[0].index("PROGRESS")
    day_index = rows[0].index("PROGRESSDAY")

    rows[1][progress_index] = "2"
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "invalid_progress" in error_codes(result)
    assert result["splits"]["train"]["progress"]["invalid"] == 1

    rows = read_csv(train_path)
    rows[1][progress_index] = "1"
    rows[1][day_index] = "99.0"
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "progressday_le_99" in error_codes(result)
    assert result["splits"]["train"]["progressday"]["le_99"] == 1

    rows = read_csv(train_path)
    rows[1][day_index] = "100.0"
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert result["ok"], result["errors"]

    rows = read_csv(train_path)
    rows[1][day_index] = "not-a-number"
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "progressday_non_numeric" in error_codes(result)


def test_orphan_supplementary_patient_reported(dataset_root: Path) -> None:
    ecg_path = dataset_root / "train" / "ECG.csv"
    rows = read_csv(ecg_path)
    orphan_id = "ffffffffffffffff"
    orphan_row = [orphan_id] + rows[1][1:]
    rows.append(orphan_row)
    write_csv(ecg_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "orphan_patient_id" in error_codes(result)
    table = result["splits"]["train"]["supplementary"]["ECG"]
    assert table["orphan_rows"] == 1
    assert table["orphan_patients"] == 1
    assert orphan_id not in json.dumps(result["errors"])


def test_missing_optional_values_preserved(dataset_root: Path) -> None:
    med_path = dataset_root / "train" / "PriorMED.csv"
    rows = read_csv(med_path)
    index = {name: position for position, name in enumerate(rows[0])}
    rows[1][index["PTMEDNAM"]] = ""
    rows[1][index["PTMEDENDDAY"]] = ""
    rows[1][index["PTMEDBRESP"]] = ""
    rows[1][index["PTMEDREAS"]] = ""
    write_csv(med_path, rows)

    ecg_path = dataset_root / "train" / "ECG.csv"
    ecg_rows = read_csv(ecg_path)
    ecg_rows[1][ecg_rows[0].index("ECGDAY")] = ""
    write_csv(ecg_path, ecg_rows)

    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert result["ok"], result["errors"]
    med_frame = load_table(med_path)
    assert med_frame.loc[0, "PTMEDENDDAY"] == ""
    assert med_frame.loc[0, "PTMEDBRESP"] == ""
    assert len(med_frame) == 3
    ecg_frame = load_table(ecg_path)
    assert ecg_frame.loc[0, "ECGDAY"] == ""
    assert result["splits"]["train"]["supplementary"]["ECG"]["days"]["ECGDAY"]["blank"] == 1


def test_target_columns_only_in_train(dataset_root: Path) -> None:
    test_path = dataset_root / "test.csv"
    rows = read_csv(test_path)
    rows[0].append("PROGRESS")
    for row in rows[1:]:
        row.append("0")
    write_csv(test_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "target_column_in_test" in error_codes(result)

    train_root = make_valid_dataset(dataset_root.parent / "missing_target")
    train_path = train_root / "train.csv"
    train_rows = read_csv(train_path)
    target_index = train_rows[0].index("PROGRESSDAY")
    for row in train_rows:
        del row[target_index]
    write_csv(train_path, train_rows)
    result = inventory_dataset(train_root, expectations=FIXTURE_EXPECTATIONS)
    assert "missing_target_columns" in error_codes(result)
    assert "main_column_count_mismatch" in error_codes(result)


def test_duplicate_visit_key_warns_without_deduplication(dataset_root: Path) -> None:
    ecg_path = dataset_root / "train" / "ECG.csv"
    rows = read_csv(ecg_path)
    rows.append(list(rows[1]))
    write_csv(ecg_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert result["ok"], result["errors"]
    assert "duplicate_visit_key" in warning_codes(result)
    table = result["splits"]["train"]["supplementary"]["ECG"]
    assert table["duplicate_candidate_key_rows"] == 1
    assert table["rows"] == 4
    assert len(load_table(ecg_path)) == 4


def test_submission_schema_and_finite_numeric_checks(dataset_root: Path) -> None:
    submission_path = dataset_root / "sample_submission.csv"
    rows = read_csv(submission_path)
    rows[1][1] = "inf"
    rows[2][1] = "True"
    write_csv(submission_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "submission_invalid_prediction" in error_codes(result)
    assert result["sample_submission"]["prediction_checks"]["invalid"] == 2

    clean_root = make_valid_dataset(dataset_root.parent / "clean_sub")
    sub = clean_root / "sample_submission.csv"
    rows = read_csv(sub)
    rows.append(["ffffffffffffffff", "0.0"])
    write_csv(sub, rows)
    result = inventory_dataset(clean_root, expectations=FIXTURE_EXPECTATIONS)
    assert "submission_id_mismatch" in error_codes(result)
    assert result["sample_submission"]["extra_ids"] == 1

    rows = read_csv(sub)
    rows = [rows[0], rows[1]]
    write_csv(sub, rows)
    result = inventory_dataset(clean_root, expectations=FIXTURE_EXPECTATIONS)
    assert "submission_id_mismatch" in error_codes(result)
    assert result["sample_submission"]["missing_test_ids"] == 1

    write_csv(sub, [["USUBJID", "score"], ["00000000000000a1", "0.0"]])
    result = inventory_dataset(clean_root, expectations=FIXTURE_EXPECTATIONS)
    assert "submission_header_mismatch" in error_codes(result)


def test_patient_count_expectation_is_configurable(dataset_root: Path) -> None:
    result = inventory_dataset(
        dataset_root,
        expectations=DatasetExpectations(train_patients=1146),
    )
    assert "patient_count_mismatch" in error_codes(result)

    result = inventory_dataset(
        dataset_root,
        expectations=DatasetExpectations(train_patients=3, test_patients=2),
    )
    assert result["ok"], result["errors"]


def test_cli_writes_json_manifest_and_handles_errors(
    dataset_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out" / "inventory.json"
    manifest = tmp_path / "out" / "manifest.json"
    # Use CLI defaults only when expectations match; fixture uses 3 train rows,
    # so invoke directly with a matching root: real CLI default expects 1146.
    code = cli_main(
        [
            "inventory",
            "--data-root",
            str(dataset_root),
            "--output",
            str(output),
            "--manifest-output",
            str(manifest),
        ]
    )
    captured = capsys.readouterr().out
    assert code == 1
    assert "patient_count_mismatch" in captured
    assert output.is_file() and manifest.is_file()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["splits"]["train"]["patients"] == 3
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_payload["file_count"] == 19
    for patient_id in (*DEFAULT_TRAIN_IDS, *DEFAULT_TEST_IDS):
        assert patient_id not in output.read_text(encoding="utf-8")
        assert patient_id not in captured

    (dataset_root / "train" / "ECG.csv").unlink()
    code = cli_main(["inventory", "--data-root", str(dataset_root)])
    assert code == 1
    assert "missing_file" in capsys.readouterr().out


def test_runtime_limits_and_thread_caps() -> None:
    limits = RuntimeLimits()
    assert limits.max_workers == 4
    assert limits.max_threads == 6
    assert limits.memory_limit_gib == 10.0

    env = {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "16",
        "MKL_NUM_THREADS": "not-an-int",
    }
    effective = apply_thread_caps(limits, env)
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "6"
    assert env["MKL_NUM_THREADS"] == "6"
    assert env["NUMEXPR_NUM_THREADS"] == "6"
    assert effective["VECLIB_MAXIMUM_THREADS"] == "6"

    custom = RuntimeLimits.from_env(
        {
            "NOVARTIS_PFS_MAX_WORKERS": "2",
            "NOVARTIS_PFS_MAX_THREADS": "3",
            "NOVARTIS_PFS_MEMORY_LIMIT_GIB": "8.5",
        }
    )
    assert custom == RuntimeLimits(max_workers=2, max_threads=3, memory_limit_gib=8.5)

    with pytest.raises(ValueError):
        RuntimeLimits(max_workers=0)
    with pytest.raises(ValueError):
        RuntimeLimits(max_threads=0)
    with pytest.raises(ValueError):
        RuntimeLimits(memory_limit_gib=0)


def test_real_repository_data_inventory_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = repo_root / "data"
    if not (data_root / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    result = inventory_dataset(data_root)
    assert result["ok"], result["errors"]
    assert result["observed_file_count"] == 19
    assert result["splits"]["train"]["patients"] == 1146
    assert result["splits"]["train"]["columns"] == 295
    assert result["splits"]["train"]["unique_patients"] == 1146
    assert result["splits"]["test"]["columns"] == 293
    assert result["splits"]["test"]["patients"] >= 1
    assert result["sample_submission"]["header_ok"] is True
    assert result["sample_submission"]["missing_test_ids"] == 0
    assert result["sample_submission"]["extra_ids"] == 0
    assert result["splits"]["train"]["invalid_id_format_rows"] == 0
    assert result["splits"]["test"]["invalid_id_format_rows"] == 0
    assert result["cross_split_id_overlap_count"] == 0
    for split in ("train", "test"):
        assert len(result["splits"][split]["supplementary"]) == 8
        for table in result["splits"][split]["supplementary"].values():
            assert table["available"] is True


def test_blank_and_whitespace_progressday_rejected(dataset_root: Path) -> None:
    train_path = dataset_root / "train.csv"
    rows = read_csv(train_path)
    day_index = rows[0].index("PROGRESSDAY")
    rows[1][day_index] = ""
    rows[2][day_index] = "   \t  "
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert not result["ok"]
    assert error_codes(result) == {"progressday_blank"}
    progressday = result["splits"]["train"]["progressday"]
    assert progressday["blank"] == 2
    assert progressday["finite"] == 1
    assert "progressday_le_99" not in error_codes(result)
    assert "progressday_non_numeric" not in error_codes(result)
    assert rows[1][0] not in json.dumps(result["errors"])


def test_invalid_id_format_and_cross_split_overlap_reported(dataset_root: Path) -> None:
    train_path = dataset_root / "train.csv"
    rows = read_csv(train_path)
    invalid_id = "000000000000000A"  # uppercase hex fails documented lowercase format
    rows[1][0] = invalid_id
    write_csv(train_path, rows)
    result = inventory_dataset(dataset_root, expectations=FIXTURE_EXPECTATIONS)
    assert "invalid_id_format" in error_codes(result)
    assert result["splits"]["train"]["invalid_id_format_rows"] == 1
    assert invalid_id not in json.dumps(result["errors"])

    overlap_root = make_valid_dataset(dataset_root.parent / "overlap")
    test_path = overlap_root / "test.csv"
    test_rows = read_csv(test_path)
    overlapped_id = test_rows[1][0]
    test_rows[1][0] = DEFAULT_TRAIN_IDS[0]
    write_csv(test_path, test_rows)
    result = inventory_dataset(overlap_root, expectations=FIXTURE_EXPECTATIONS)
    assert "cross_split_id_overlap" in error_codes(result)
    assert result["cross_split_id_overlap_count"] == 1
    serialized = json.dumps(result["errors"])
    assert DEFAULT_TRAIN_IDS[0] not in serialized
    assert overlapped_id not in serialized
