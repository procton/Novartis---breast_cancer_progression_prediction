from __future__ import annotations

import csv
import hashlib
import json
from importlib import metadata as importlib_metadata
from pathlib import Path

import pytest

from novartis_pfs.validation.m3_runner import run_m3_freeze
from novartis_pfs.validation.splits import load_validation_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
M2_MANIFEST_PATH = REPO_ROOT / "reports" / "m2_feature_space_manifest.json"

EVIDENCE_FILES = (
    "M3_validation_framework.md",
    "m3_metric_verification.json",
    "m3_fold_manifest.json",
    "m3_fold_balance.csv",
    "m3_confirmation_partition_summary.json",
    "m3_robustness_protocol.json",
    "m3_feature_space_refinement.json",
)


@pytest.fixture(scope="module")
def m3_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    out_dir = tmp_path_factory.mktemp("m3_freeze")
    run_m3_freeze(
        data_root=DATA_ROOT,
        reports_dir=out_dir,
        config_path=CONFIG_PATH,
        m2_manifest_path=M2_MANIFEST_PATH,
    )
    return out_dir


def test_required_m3_evidence_and_report_sections(m3_dir: Path) -> None:
    for name in EVIDENCE_FILES:
        path = m3_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
    report = (m3_dir / "M3_validation_framework.md").read_text(encoding="utf-8")
    for heading in (
        "Environment and pinned dependencies",
        "Official competition metric and independent oracle",
        "Frozen confirmation partition",
        "Frozen repeated nested cross-validation",
        "Evaluation reporting methodology and fold isolation",
        "Refined feature-space governance",
        "Predeclared cross-domain robustness protocol",
        "Reproducibility commands and evidence paths",
    ):
        assert heading in report
    assert "Status: **COMPLETE**" in report
    assert "No predictive model was trained" in report
    assert "no confirmation performance measurement" in report.lower()


def test_metric_verification_evidence(m3_dir: Path) -> None:
    verification = json.loads(
        (m3_dir / "m3_metric_verification.json").read_text(encoding="utf-8")
    )
    assert verification["status"] == "passed"
    assert verification["deterministic_all_passed"] is True
    assert verification["deterministic_case_count"] == 21
    assert verification["deterministic_passed_count"] == 21
    assert len(verification["deterministic_cases"]) == 21
    assert all(case["passed"] for case in verification["deterministic_cases"])
    assert "concordance_index" in verification["authoritative_reference"]
    assert "-prediction" in verification["authoritative_reference"]
    assert verification["dependencies"]["lifelines"] == "0.30.3"
    assert verification["dependencies"]["pandas"] == "2.3.3"
    assert verification["dependencies"]["numpy"] == "2.5.5"
    assert verification["dependencies"]["python"] == "3.13.7"
    assert verification["dependencies"]["lifelines"] == importlib_metadata.version("lifelines")
    assert verification["dependencies"]["pandas"] == importlib_metadata.version("pandas")
    rnd = verification["randomized_differential"]
    assert rnd["within_study_trials"] == 200
    assert rnd["within_study_evaluated"] == 200
    assert rnd["within_study_failures"] == 0
    assert rnd["within_study_max_abs_diff"] <= verification["floating_tolerance"]
    assert rnd["within_study_passed"] is True
    assert rnd["domain_trials"] == 80
    assert rnd["domain_failures"] == 0
    assert rnd["domain_max_abs_diff"] <= verification["floating_tolerance"]
    assert rnd["domain_passed"] is True
    names = {case["name"] for case in verification["deterministic_cases"]}
    for required in (
        "two_events_different_times_concordant",
        "earlier_event_later_censor",
        "earlier_censor_later_event",
        "equal_time_event_and_censor",
        "equal_time_events_excluded",
        "two_censored_observations",
        "tied_predictions",
        "perfect_and_reversed_ranking",
        "constant_prediction",
        "prediction_direction_sign",
        "missing_study_stratum",
        "stratum_without_comparable_pairs",
        "invalid_event_indicators",
        "non_finite_and_boolean_inputs",
        "duplicate_and_mismatched_identifiers",
        "patient_row_order_invariance",
        "within_study_monotonic_transformation_invariance",
        "equal_50_50_domain_weighting",
        "comparable_pair_diagnostics_known_example",
    ):
        assert required in names


def test_fold_manifest_and_balance_evidence(m3_dir: Path) -> None:
    manifest = json.loads(
        (m3_dir / "m3_fold_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "m3-fold-manifest-v1"
    assert manifest["status"] == "frozen"
    assert manifest["patient_level_membership_committed"] is False
    assert all(manifest["invariant_checks"].values())
    assert manifest["configuration_file_sha256"] == hashlib.sha256(
        CONFIG_PATH.read_bytes()
    ).hexdigest()
    assert len(manifest["repeats"]) == 3
    assert [r["repeat_seed"] for r in manifest["repeats"]] == [2027, 2028, 2029]
    assert len(manifest["repeats"][0]["folds"]) == 5
    assert all(len(fold["inner_folds"]) == 3 for r in manifest["repeats"] for fold in r["folds"])
    assert manifest["split_fingerprints"]["confirmation_partition_sha256"] == (
        "d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e"
    )
    assert manifest["split_fingerprints"]["outer_repeat_sha256"] == {
        "2027": "da8be7afc47b49ed0d0d3fd53e553bd17ba85cd2afadaa3355f78a95be3fe355",
        "2028": "2bd9243731b74d5c49e4bfc69c6167515075adc9da5d6614abc9aeccbbe8f4be",
        "2029": "08aa667153b9ea60f92a177015520d2f5e60ac42c65c461866eef1124222f073",
    }
    assert len(manifest["split_fingerprints"]["outer_fold_sha256"]) == 15
    assert len(manifest["split_fingerprints"]["inner_fold_sha256"]) == 45
    assert len(manifest["raw_data_fingerprints"]) == 19
    for rel, fp in manifest["raw_data_fingerprints"].items():
        data = (DATA_ROOT / rel).read_bytes()
        assert fp["size_bytes"] == len(data)
        assert fp["sha256"] == hashlib.sha256(data).hexdigest()

    raw = (m3_dir / "m3_fold_balance.csv").read_bytes()
    assert b"\r\n" not in raw
    with (m3_dir / "m3_fold_balance.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    assert len(rows) == 62  # 1 confirmation + 1 development + 15 outer + 45 inner
    levels = {}
    for row in rows:
        levels[row["partition_level"]] = levels.get(row["partition_level"], 0) + 1
    assert levels == {
        "confirmation": 1,
        "development": 1,
        "outer_validation": 15,
        "inner_validation": 45,
    }
    assert all(int(row["comparable_pairs"]) > 0 for row in rows)
    assert all(row["fingerprint"] for row in rows)
    cell_columns = [col for col in fieldnames if col.startswith("cell_")]
    assert len(cell_columns) == 10
    for row in rows:
        assert sum(int(row[col]) for col in cell_columns) == int(row["n_patients"])
        assert int(row["events"]) + int(row["censored"]) == int(row["n_patients"])
    for seed in ("2027", "2028", "2029"):
        outer_rows = [
            row
            for row in rows
            if row["partition_level"] == "outer_validation" and row["repeat_seed"] == seed
        ]
        assert len(outer_rows) == 5
        assert sum(int(row["n_patients"]) for row in outer_rows) == 974
        assert sum(int(row["events"]) for row in outer_rows) == 515
        assert sum(int(row["censored"]) for row in outer_rows) == 459
    outer_rows = [row for row in rows if row["partition_level"] == "outer_validation"]
    for row in outer_rows:
        key = f"{row['repeat_seed']}:{row['outer_fold']}"
        assert row["fingerprint"] == manifest["split_fingerprints"]["outer_fold_sha256"][key]
        assert row["fallback_applied"] == "false"
    inner_rows = [row for row in rows if row["partition_level"] == "inner_validation"]
    for row in inner_rows:
        key = f"{row['repeat_seed']}:{row['outer_fold']}:{row['inner_fold']}"
        assert row["fingerprint"] == manifest["split_fingerprints"]["inner_fold_sha256"][key]
        assert row["fallback_applied"] == "false"


def test_confirmation_partition_summary_evidence(m3_dir: Path) -> None:
    summary = json.loads(
        (m3_dir / "m3_confirmation_partition_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (m3_dir / "m3_fold_manifest.json").read_text(encoding="utf-8")
    )
    assert summary == manifest["confirmation_partition"]
    assert summary["actual_confirmation_patients"] == 172
    assert summary["actual_development_patients"] == 974
    assert summary["stratum_strategy"] == "event_status_x_time_strata"
    assert summary["fallback_applied"] is False
    assert summary["event_counts"]["confirmation"] == {"events": 91, "censored": 81}
    assert summary["event_counts"]["development"] == {"events": 515, "censored": 459}
    assert sum(v["confirmation"] for v in summary["cells"].values()) == 172
    assert sum(v["development"] for v in summary["cells"].values()) == 974
    assert summary["comparable_pairs"]["confirmation"] > 0
    assert summary["comparable_pairs"]["development"] > 0
    assert summary["patient_level_membership_committed"] is False
    assert "no confirmation performance measurements" in summary["confirmation_access_status"]
    flattened = json.dumps(summary).lower()
    for forbidden_word in ("c_index", "concordance_index"):
        assert forbidden_word not in flattened


def test_robustness_protocol_evidence(m3_dir: Path) -> None:
    protocol = json.loads(
        (m3_dir / "m3_robustness_protocol.json").read_text(encoding="utf-8")
    )
    assert protocol["status"] == "predeclared_not_evaluated_in_M3"
    assert protocol["scope"]["trial_outcome_validation_available"] is False
    assert protocol["scope"]["synthetic_test_placeholders_used"] is False
    assert protocol["scope"]["predictive_models_trained_in_M3"] is False
    assert set(protocol["scenarios"]) == {"S01", "S02", "S03", "S04", "S05", "S06"}
    assert protocol["scenarios"]["S01"]["affected_source_variables"] == [
        "ECG.QRSINTERV",
        "ECG.PRINTERV",
    ]
    assert protocol["scenarios"]["S02"]["seed"] == 3101
    assert [level["retention_percent"] for level in protocol["scenarios"]["S02"]["levels"]] == [75, 50]
    assert protocol["data_support_snapshot"]["supported_acquisition_proxy_columns_count"] > 0
    s04 = protocol["scenarios"]["S04"]
    assert s04["zero_support_count"] == 60
    assert len(s04["zero_nonzero_support_columns"]) == 60
    assert s04["zero_or_missing_columns"] == ["SAEHLG_10", "SAEHLG_29", "SAEHLG_37"]
    s05_ids = {item["id"] for item in protocol["scenarios"]["S05"]["subscenarios"]}
    assert s05_ids == {
        "S05a_ecg_absent",
        "S05b_qol_absent",
        "S05c_ecg_and_qol_absent",
        "S05d_longitudinal_absent",
        "S05e_prior_history_absent",
    }
    s06 = protocol["scenarios"]["S06"]
    families = {item["family"] for item in s06["subgroups"]}
    assert {
        "age",
        "baseline_ecog",
        "initial_stage",
        "prior_treatment_availability",
    }.issubset(families)
    assert len(s06["subgroups"]) == 22
    eligible = [
        item
        for item in s06["subgroups"]
        if item["adequacy_status"] == "eligible_for_quantitative_diagnostic"
    ]
    descriptive = [
        item
        for item in s06["subgroups"]
        if item["adequacy_status"] == "descriptive_only_excluded_from_quantitative_promotion"
    ]
    assert len(eligible) == 18
    assert len(descriptive) == 4
    assert {item["subgroup"] for item in descriptive} == {
        "menopausal_missing",
        "initial_stage_missing",
        "baseline_stage_below_IV_sparse",
        "metastatic_no_sparse",
    }
    for item in s06["subgroups"]:
        assert item["n_patients"] == item["events"] + item["censored"]
        assert item["comparable_pairs"] >= 0
    assert protocol["uncertainty_and_pairing_protocol"]["bootstrap_resamples"] == 2000
    assert protocol["uncertainty_and_pairing_protocol"]["bootstrap_seed"] == 3201
    assert protocol["uncertainty_and_pairing_protocol"]["limitations"]
    assert protocol["reporting_contract"]["separate_clean_registry_cv"] is True
    assert protocol["reporting_contract"]["separate_stressed_registry_cv"] is True
    assert protocol["reporting_contract"]["trial_performance_status"] == "unavailable_locally"
    for scenario in protocol["scenarios"].values():
        assert "outcome_use" in scenario


def test_feature_space_refinement_evidence(m3_dir: Path) -> None:
    refinement = json.loads(
        (m3_dir / "m3_feature_space_refinement.json").read_text(encoding="utf-8")
    )
    m2 = json.loads(M2_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert refinement["status"] == "preliminary_candidate_specifications_not_implemented"
    assert refinement["source_registry"]["feature_manifest_version"] == "m2-feature-manifest-v0.1"
    assert refinement["source_registry"]["source_manifest_sha256"] == hashlib.sha256(
        M2_MANIFEST_PATH.read_bytes()
    ).hexdigest()
    spaces = refinement["spaces"]
    assert spaces["F_SHARED_CORE"]["feature_count"] == 57
    assert spaces["F_SHARED_CORE"]["feature_count"] == len(
        spaces["F_SHARED_CORE"]["feature_names"]
    )
    excluded_names = {
        item["name"]
        for item in spaces["F_SHARED_CORE"]["excluded_m2_shared_proxy_entries"]
    }
    assert excluded_names == {
        "prior_systemic_therapy_record_present",
        "prior_radiotherapy_record_present",
        "prior_surgery_record_present",
    }
    assert not (excluded_names & set(spaces["F_SHARED_CORE"]["feature_names"]))
    assert spaces["F_SHARED_EXTENDED"]["feature_count"] == len(
        spaces["F_SHARED_EXTENDED"]["feature_names"]
    )
    assert spaces["F_SHARED_EXTENDED"]["feature_count"] == 57 + 3 + 209 + 5
    assert spaces["F_REGISTRY"]["feature_count"] == m2["candidate_counts"]["F_REGISTRY"]
    assert spaces["F_HARMONIZED"]["feature_count"] == m2["candidate_counts"]["F_HARMONIZED"]
    assert spaces["F_SHARED_EXTENDED"]["acquisition_information"]["warning"]
    assert refinement["scope"]["empirical_trial_invariance_claimed"] is False
    assert refinement["scope"]["feature_matrix_implemented"] is False


def test_no_patient_ids_in_evidence_and_raw_files_unchanged(m3_dir: Path) -> None:
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    for path in sorted(m3_dir.iterdir()):
        text = path.read_text(encoding="utf-8")
        assert not any(patient_id in text for patient_id in ids), path.name


def test_m3_freeze_runner_reproducible(m3_dir: Path, tmp_path: Path) -> None:
    second = tmp_path / "rerun"
    run_m3_freeze(
        data_root=DATA_ROOT,
        reports_dir=second,
        config_path=CONFIG_PATH,
        m2_manifest_path=M2_MANIFEST_PATH,
    )
    for name in EVIDENCE_FILES:
        assert (m3_dir / name).read_bytes() == (second / name).read_bytes(), name
