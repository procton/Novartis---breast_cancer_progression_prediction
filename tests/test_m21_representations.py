from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m21.categorical import (
    FIELD_NAMES,
    MISSING_CATEGORY,
    JointTupleEncoder,
    RareCategoricalEncoder,
    build_base_ecog_values,
)
from novartis_pfs.m21.verification import run_representation_verification, synthetic_categorical_frame

ROOT = Path(__file__).resolve().parents[1]


def test_stage_d_representation_verification_all_checks_pass() -> None:
    report = run_representation_verification()
    assert report["all_checks_passed"] is True
    assert report["check_count"] >= 70
    for name, rec in report["checks"].items():
        assert rec["passed"] is True, name
    # Key quick sanity: strict target masking and finite-difference gradient checks must be explicitly present.
    for key in (
        "rare_category_boundary_20_kept_19_pooled_missing_preserved",
        "joint_tuple_boundary_20_kept_19_pooled",
        "mca_training_supplementary_coordinate_reproduction",
        "nmf_independent_query_projection_invariance",
        "lca_empty_observation_profile_returns_training_prior",
        "masked_reconstruction_strict_target_field_masking_no_shortcut",
        "masked_reconstruction_analytic_gradient_finite_difference",
        "masked_field_balanced_objective",
    ):
        assert key in report["checks"], key


def test_rare_and_tuple_encoders_respect_missing_unknown_and_row_order() -> None:
    frame = synthetic_categorical_frame(60)
    encoder = RareCategoricalEncoder(support_min=20).fit(frame)
    out1 = encoder.transform(frame)
    out2 = encoder.transform(frame.iloc[::-1].reset_index(drop=True))
    assert np.max(np.abs(out1.to_numpy() - out2.iloc[::-1].to_numpy())) <= 1e-12
    assert any(MISSING_CATEGORY in encoder.categories_by_field[f] for f in FIELD_NAMES)
    tuple_enc = JointTupleEncoder(support_min=20).fit(frame)
    t1 = tuple_enc.transform(frame)
    t2 = tuple_enc.transform(frame.iloc[::-1].reset_index(drop=True))
    assert np.max(np.abs(t1.to_numpy() - t2.iloc[::-1].to_numpy())) <= 1e-12
    # ECOG baseline excludes post-Day-0 values and preserves conflicting same-day missing.
    ecog = __import__("pandas").DataFrame({
        "USUBJID": ["p", "p", "q", "q", "r", "r"],
        "ECOGDAY": ["-1", "5", "0", "0", "0", "10"],
        "ECOG": ["1", "4", "2", "3", "0", "4"],
    })
    vals = build_base_ecog_values(ecog, ["p", "q", "r", "s"])
    assert vals == {"p": "1", "q": MISSING_CATEGORY, "r": "0", "s": MISSING_CATEGORY}


def test_verification_report_committed_matches_and_has_no_patient_ids() -> None:
    report = json.loads((ROOT / "reports/m21_representation_verification.json").read_text(encoding="utf-8"))
    assert report["all_checks_passed"] is True
    assert report["synthetic_fixture_only"] is True
    raw = (ROOT / "reports/m21_representation_verification.json").read_text(encoding="utf-8")
    import pandas as pd
    ids = set(pd.read_csv(ROOT / "data/train.csv", usecols=["USUBJID"], dtype=str)["USUBJID"].tolist())
    import re
    for token in re.findall(r"[0-9a-f]{16}", raw):
        assert token not in ids
