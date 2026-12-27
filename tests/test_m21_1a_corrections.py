from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m21.categorical import FIELD_NAMES, RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.config import load_m21_1_config
from novartis_pfs.m21_1a.config import (
    IDENTITY_FIELDS,
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    M21_CONFIG_SHA256,
    M21_EXPECTED_FINGERPRINT,
)
from novartis_pfs.m21_1a.provenance import (
    M21_1AProvenanceError,
    apply_explicit_identity,
    build_equivalent_pair_arithmetic_audit,
    compare_scientific_payload,
    load_historical_reports,
    recursive_diff,
    validate_m21_1_identity,
)
from novartis_pfs.m21_1a.standardization import (
    _mutate_validation_categorical_frame,
    _mutate_validation_transfer_frame,
    matrix_standardization_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _sha(name: str) -> str:
    return hashlib.sha256((REPORTS / name).read_bytes()).hexdigest()


def test_m21_1a_required_deliverables_and_locked_identifiers() -> None:
    required = [
        "M21_1a_scientific_evidence_erratum.md",
        "m21_1a_ab_complementarity.json",
        "m21_1a_ab_margin_decomposition.json",
        "m21_1a_provenance_audit.json",
        "m21_1a_standardization_audit.json",
        "m21_1a_scientific_payload_comparison.json",
    ]
    for name in required:
        p = REPORTS / name
        assert p.is_file(), name
        assert p.stat().st_size > 0, name
    cfg_sha = hashlib.sha256((ROOT / "configs/m21_1_regularization_decomposition.json").read_bytes()).hexdigest()
    assert cfg_sha == M21_1_CONFIG_SHA256
    cfg, _ = load_m21_1_config(ROOT / "configs/m21_1_regularization_decomposition.json")
    assert cfg["milestone"] == "M21.1"
    assert M21_CONFIG_SHA256 == "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
    assert M21_EXPECTED_FINGERPRINT == "99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0"
    assert M21_1_EXPECTED_FINGERPRINT == "acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38"


def test_cross_milestone_identity_reuse_rejected_and_explicit_identity_enforced() -> None:
    # Simulate a payload produced from the historical M21 context.
    historical_payload = {
        "schema_version": "m21-1-ab-complementarity-v1",
        "milestone": "M21.1",
        "config_sha256": M21_CONFIG_SHA256,
        "experiment_fingerprint": M21_EXPECTED_FINGERPRINT,
        "scientific_value": 0.6499275292421289,
    }
    with pytest.raises(M21_1AProvenanceError):
        validate_m21_1_identity(M21_CONFIG_SHA256, M21_EXPECTED_FINGERPRINT)
    with pytest.raises(M21_1AProvenanceError):
        validate_m21_1_identity("not-the-config-sha", M21_1_EXPECTED_FINGERPRINT)
    with pytest.raises(M21_1AProvenanceError):
        apply_explicit_identity(
            historical_payload, config_sha=M21_CONFIG_SHA256, fingerprint=M21_EXPECTED_FINGERPRINT
        )
    corrected = apply_explicit_identity(
        historical_payload, config_sha=M21_1_CONFIG_SHA256, fingerprint=M21_1_EXPECTED_FINGERPRINT
    )
    assert corrected["config_sha256"] == M21_1_CONFIG_SHA256
    assert corrected["experiment_fingerprint"] == M21_1_EXPECTED_FINGERPRINT
    assert corrected["scientific_value"] == historical_payload["scientific_value"]
    # Original nested payload not mutated in place.
    assert historical_payload["config_sha256"] == M21_CONFIG_SHA256
    diff = compare_scientific_payload(historical_payload, corrected)
    assert diff["scientific_payload_identical"] is True
    assert diff["scientific_payload_change_count"] == 0
    assert {c["path"] for c in diff["all_changed_fields"]} == set(IDENTITY_FIELDS)


def test_corrected_reports_have_correct_identity_and_history_unchanged() -> None:
    # Historical reports retain their original bytes and incorrect historical identity.
    for name in (
        "m21_1_ab_complementarity.json",
        "m21_1_ab_margin_decomposition.json",
        "m21_1_reference_core_pre_survival.json",
        "m21_1_reference_reconstruction.json",
    ):
        hist = _load(name)
        assert hist["config_sha256"] == M21_CONFIG_SHA256, name
        assert hist["experiment_fingerprint"] == M21_EXPECTED_FINGERPRINT, name
    for name in (
        "m21_1a_ab_complementarity.json",
        "m21_1a_ab_margin_decomposition.json",
        "m21_1a_reference_core_pre_survival.json",
        "m21_1a_reference_reconstruction.json",
    ):
        corr = _load(name)
        assert corr["config_sha256"] == M21_1_CONFIG_SHA256, name
        assert corr["experiment_fingerprint"] == M21_1_EXPECTED_FINGERPRINT, name
        assert corr["milestone"] == "M21.1"
        assert corr["aggregate_only_no_patient_identifiers"] is True
    # Scientific payload equality for required corrected reports.
    mapping = {
        "m21_1_ab_complementarity.json": "m21_1a_ab_complementarity.json",
        "m21_1_ab_margin_decomposition.json": "m21_1a_ab_margin_decomposition.json",
        "m21_1_reference_core_pre_survival.json": "m21_1a_reference_core_pre_survival.json",
        "m21_1_reference_reconstruction.json": "m21_1a_reference_reconstruction.json",
    }
    comp = _load("m21_1a_scientific_payload_comparison.json")
    assert comp["all_scientific_payloads_unchanged"] is True
    assert comp["status"] == "PASS"
    for hist_name, corr_name in mapping.items():
        diff = compare_scientific_payload(_load(hist_name), _load(corr_name))
        assert diff["scientific_payload_identical"] is True
        assert {c["path"] for c in diff["all_changed_fields"]} <= set(IDENTITY_FIELDS)
        rec = next(x for x in comp["comparisons"] if x["historical_report"] == hist_name)
        assert rec["scientific_payload_identical"] is True
        assert rec["historical_sha256"] == _sha(hist_name)
        assert rec["corrected_sha256"] == _sha(corr_name)
    # Provenance audit reports all scanned M21.1 reports correctly classified, no unexplained errors.
    prov = _load("m21_1a_provenance_audit.json")
    assert prov["status"] == "PASS" and prov["all_checks_passed"] is True
    pa = prov["report_audit"]
    assert pa["unexpected_provenance_errors_remaining"] == 0
    assert set(pa["reports_with_incorrect_historical_m21_identity"]) == {
        "m21_1_ab_complementarity.json",
        "m21_1_ab_margin_decomposition.json",
        "m21_1_reference_core_pre_survival.json",
        "m21_1_reference_reconstruction.json",
    }
    assert prov["original_scientific_conclusions_valid"] is True
    assert prov["validation_leakage_detected"] is False


def test_equivalent_pair_arithmetic_reconstructed_from_canonical_evidence() -> None:
    ab = _load("m21_1a_ab_complementarity.json")
    audit = build_equivalent_pair_arithmetic_audit(ab)
    assert audit["all_checks_passed"] is True
    rows = {r["corresponding_ensemble_id"]: r for r in audit["canonical_rows"]}
    assert rows["E00"]["net_vs_ab"] == pytest.approx(935.5, abs=1e-12)
    assert rows["E01"]["net_vs_ab"] == pytest.approx(877.5, abs=1e-12)
    assert rows["E01"]["net_vs_k03_E00"] == pytest.approx(-58.0, abs=1e-12)
    assert rows["E03"]["net_vs_ab"] == pytest.approx(746.5, abs=1e-12)
    assert rows["E07"]["net_vs_ab"] == pytest.approx(919.5, abs=1e-12)
    assert rows["E08"]["net_vs_ab"] == pytest.approx(897.5, abs=1e-12)
    for row in audit["canonical_rows"]:
        assert row["recovered_vs_ab"] - row["lost_vs_ab"] == pytest.approx(row["net_vs_ab"], abs=1e-12)
    saved = _load("m21_1a_equivalent_pair_arithmetic_audit.json")
    assert saved["misattribution_identified"]["correct_attribution"] == {
        "E00_vs_AB_net_equivalent_pairs": 935.5,
        "E01_vs_AB_net_equivalent_pairs": 877.5,
        "E01_vs_E00_net_equivalent_pairs": -58.0,
    }


def test_standardization_audit_no_leakage_and_validation_not_forced_to_zero_one() -> None:
    audit = _load("m21_1a_standardization_audit.json")
    assert audit["status"] == "PASS"
    assert audit["validation_leakage_detected"] is False
    assert audit["fold_count"] == 15
    assert len(audit["by_fold"]) == 15
    for nm in ("X", "Z", "W"):
        s = audit["summary"][nm]
        assert s["train_max_abs_mean"]["max"] <= 1e-9
        assert s["train_max_abs_std_deviation_from_one"]["max"] <= 1e-9
        # Independent validation transformed by training scalers is not forced to mean 0/std 1.
        assert s["validation_max_abs_mean"]["max"] > 1e-3
        assert s["validation_max_abs_std_deviation_from_one"]["max"] > 1e-3
    for fold in audit["by_fold"].values():
        tfv = fold["train_only_fit_verification"]
        assert tfv["all_checks_passed"] is True
        assert all(tfv["checks"].values())
        assert tfv["validation_Z_frozen_training_affine_max_abs_diff"] == 0.0
        assert tfv["validation_X_frozen_training_preprocessor_max_abs_diff"] == 0.0
        adv = fold["adversarial_validation_mutation"]
        assert adv["all_checks_passed"] is True
        assert adv["checks"]["preprocessor_state_unchanged"] is True
        assert adv["checks"]["scaler_state_unchanged"] is True
        assert adv["checks"]["training_X_matrix_unchanged"] is True
        assert adv["checks"]["training_Z_matrix_unchanged"] is True
        assert adv["checks"]["validation_X_transform_changed"] is True
        assert adv["checks"]["validation_Z_transform_changed"] is True
        assert adv["training_X_max_abs_change"] == 0.0
        assert adv["training_Z_max_abs_change"] == 0.0


def test_adversarial_validation_mutation_leaves_training_preprocessing_state_unchanged() -> None:
    rng = np.random.default_rng(20261227)
    n_train, n_val = 80, 25
    train = pd.DataFrame({
        "USUBJID": [f"T{i:03d}" for i in range(n_train)],
        "num_a": rng.normal(size=n_train),
        "num_b": rng.integers(0, 4, size=n_train).astype(float),
        "cat_a": rng.choice(["A", "B", "C"], size=n_train),
        "cat_b": rng.choice(["X", "Y"], size=n_train),
        "UNUSED": ["same"] * n_train,
    })
    val = pd.DataFrame({
        "USUBJID": [f"V{i:03d}" for i in range(n_val)],
        "num_a": rng.normal(loc=3.0, size=n_val),
        "num_b": rng.integers(0, 4, size=n_val).astype(float),
        "cat_a": rng.choice(["A", "B", "D"], size=n_val),
        "cat_b": rng.choice(["X", "Z"], size=n_val),
        "UNUSED": ["same"] * n_val,
    })
    from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig

    cols = ["num_a", "num_b", "cat_a", "cat_b"]
    kinds = {"num_a": "numeric", "num_b": "numeric", "cat_a": "categorical", "cat_b": "categorical"}
    pre = M5ClinicalPreprocessor(
        kinds, cols,
        config=M5PreprocessingConfig(policy="clinical_value_focused", min_raw_support=5, min_encoded_support=5, scale=True),
        feature_blocks={c: "clinical_baseline" for c in cols},
        acquisition_restricted=True,
    )
    pre.fit(train[cols])
    train_x_before = pre.transform(train[cols]).to_numpy(dtype=float)
    val_x_before = pre.transform(val[cols]).to_numpy(dtype=float)
    desc_before = pre.describe()
    mutated_val = _mutate_validation_transfer_frame(val[cols])
    val_x_after = pre.transform(mutated_val).to_numpy(dtype=float)
    assert pre.describe() == desc_before
    assert np.array_equal(pre.transform(train[cols]).to_numpy(dtype=float), train_x_before)
    assert not np.array_equal(val_x_after, val_x_before)
    # Appended categorical block: training-only standardization.
    cat_train = pd.DataFrame({f: rng.choice(["A", "B", "C", "D"], size=n_train) for f in FIELD_NAMES})
    cat_val = pd.DataFrame({f: rng.choice(["A", "B", "E", "F"], size=n_val) for f in FIELD_NAMES})
    rare = RareCategoricalEncoder(support_min=20).fit(cat_train)
    scaler = StandardizedAppendedBlock().fit(rare.transform(cat_train))
    z_train_before = scaler.transform(rare.transform(cat_train)).to_numpy(dtype=float)
    z_val_before = scaler.transform(rare.transform(cat_val)).to_numpy(dtype=float)
    state_before = scaler.state_dict()
    mut_cat_val = _mutate_validation_categorical_frame(cat_val)
    z_val_after = scaler.transform(rare.transform(mut_cat_val)).to_numpy(dtype=float)
    assert scaler.state_dict() == state_before
    assert np.array_equal(scaler.transform(rare.transform(cat_train)).to_numpy(dtype=float), z_train_before)
    assert not np.array_equal(z_val_after, z_val_before)


def test_matrix_standardization_metrics_definitions() -> None:
    M = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    m = matrix_standardization_metrics(M)
    # Column means are 2 and 3; each column population std is sqrt(8/3).
    assert m["max_abs_mean"] == pytest.approx(3.0, abs=1e-15)
    assert m["median_abs_mean"] == pytest.approx(2.5, abs=1e-15)
    assert m["max_abs_std_deviation_from_one"] == pytest.approx(abs(np.sqrt(8.0 / 3.0) - 1.0), abs=1e-15)
    assert m["rows"] == 3 and m["columns"] == 2


def test_erratum_states_conclusions_remain_valid() -> None:
    text = (REPORTS / "M21_1a_scientific_evidence_erratum.md").read_text(encoding="utf-8")
    assert "original scientific conclusions remain valid" in text
    assert "E00 vs AB = +935.5" in text
    assert "E01 vs AB = +877.5" in text
    assert "E01 vs E00 = -58.0" in text
    assert M21_1_CONFIG_SHA256 in text
    assert M21_1_EXPECTED_FINGERPRINT in text
    assert "No validation leakage was found" in text
