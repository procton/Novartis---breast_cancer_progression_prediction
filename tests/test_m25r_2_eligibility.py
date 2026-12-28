from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m25r_2.config import (
    ARM_IDS,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    M25R2_CONFIG_PATH,
    M25R2_STARTING_CHECKPOINT,
    PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C,
    load_m25r2_config,
    sha256_file,
)
from novartis_pfs.m25r_2.context import load_development_base
from novartis_pfs.m25r_2.eligibility import (
    P1_POLICY_ID,
    P2_POLICY_ID,
    P3_POLICY_ID,
    PriorMedEligibilityError,
    apply_prior_med_policy,
    clean_text_series,
    combine_n07_risk,
    prior_med_temporal_status,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / M25R2_CONFIG_PATH
DATA_ROOT = REPO_ROOT / "data"


def _row(pid="0000000000000001", *, cls="1", start="-100", end="-50", setting="1", resp="", reas=""):
    return {
        "USUBJID": pid, "PTMEDNAM": cls, "PTMEDSTARTDAY": start, "PTMEDENDDAY": end,
        "PTMEDSET": setting, "PTMEDBRESP": resp, "PTMEDREAS": reas,
    }


def _table(rows):
    cols = ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]
    return pd.DataFrame(list(rows), columns=cols)


def test_config_locked_fields_hashes_and_contract() -> None:
    cfg, sha = load_m25r2_config(CONFIG_PATH)
    assert cfg["schema_version"] == "m25r-2-temporal-integrity-config-v1"
    assert cfg["starting_checkpoint"] == M25R2_STARTING_CHECKPOINT
    assert [a["arm_id"] for a in cfg["experimental_arms"]] == list(ARM_IDS)
    assert cfg["bootstrap"]["replicates"] == BOOTSTRAP_REPLICATES == 2000
    assert cfg["bootstrap"]["seed"] == BOOTSTRAP_SEED == 3201
    assert cfg["practical_clean_risk_budget_delta_c"] == PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C == -0.003
    assert cfg["temporal_eligibility_contract"]["strict_validation_required"] is True
    assert cfg["temporal_eligibility_contract"]["no_fabricated_dates_or_outcomes"] is True
    assert cfg["temporal_eligibility_contract"]["no_silent_row_or_patient_drop"] is True
    assert len(cfg["scenario_protocol"]["frozen_robustness_13"]) == 13
    assert len(cfg["scenario_protocol"]["schedule_7"]) == 7
    assert len(cfg["scenario_protocol"]["dedicated_temporal_4"]) == 4
    assert cfg["resource_limits"]["cpu_only"] is True
    assert cfg["resource_limits"]["total_training_threads_max"] == 4
    assert cfg["resource_limits"]["process_tree_rss_target_gib"] == 2.0
    assert cfg["resource_limits"]["scientific_campaign_wall_budget_seconds"] == 2400
    for rel, expected in cfg["historical_reference_hashes"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    audit = REPO_ROOT / cfg["audit_reference"]["path"]
    assert audit.is_file()
    assert sha256_file(audit) == cfg["audit_reference"]["sha256"]
    assert cfg["audit_reference"]["historical_reference_phase1_sha256"] == "ec3275fdc918e7b9898c3ba54b19f0bde1d32f1e49e8088fcb741d3a9676d238"


def test_boundary_policy_rules_and_invalid_inputs_fail_closed() -> None:
    pid = "0000000000000001"
    # Future starts rejected under all corrected policies.
    for policy in (P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID):
        with pytest.raises(PriorMedEligibilityError):
            apply_prior_med_policy(_table([_row(pid, start="100")]), policy)
    # Future end with linked response/reason: P1 rejects; P2/P3 mask linked preserving rest.
    for kwargs in ({"resp": "1"}, {"reas": "1"}, {"resp": "1", "reas": "2"}):
        with pytest.raises(PriorMedEligibilityError):
            apply_prior_med_policy(_table([_row(pid, end="150", **kwargs)]), P1_POLICY_ID)
        for policy in (P2_POLICY_ID, P3_POLICY_ID):
            out, meta = apply_prior_med_policy(_table([_row(pid, end="150", **kwargs)]), policy)
            assert out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == ""
            assert out.loc[0, "PTMEDNAM"] == "1" and out.loc[0, "PTMEDSET"] == "1"
            assert out.loc[0, "PTMEDSTARTDAY"] == "-100" and out.loc[0, "PTMEDENDDAY"] == "150"
            assert meta["rows_removed"] == 0 and meta["patients_removed"] == 0
    # Future end with all linked blank permitted and preserves nondependent fields.
    for policy in (P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID):
        out, meta = apply_prior_med_policy(_table([_row(pid, end="150")]), policy)
        assert out.loc[0, "PTMEDNAM"] == "1" and out.loc[0, "PTMEDSET"] == "1"
        assert meta["rows_removed"] == 0
    # P2 retains linked only for finite start<=end<=99; masks blank start/end, end<start, future end.
    eligible = [(s, e) for s in ("-1", "0", "1", "98", "99") for e in ("-1", "0", "1", "98", "99") if float(s) <= float(e)]
    for s, e in eligible:
        out, _ = apply_prior_med_policy(_table([_row(pid, start=s, end=e, resp="1", reas="2")]), P2_POLICY_ID)
        assert out.loc[0, "PTMEDBRESP"] == "1" and out.loc[0, "PTMEDREAS"] == "2"
    for s, e in (("-100", ""), ("", "-10"), ("", ""), ("10", "5"), ("-100", "150")):
        out, _ = apply_prior_med_policy(_table([_row(pid, start=s, end=e, resp="1", reas="2")]), P2_POLICY_ID)
        assert out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == ""
        assert out.loc[0, "PTMEDSET"] == "1"
    # P1 preserves historical linked fields on permitted non-explicit-future records.
    out, _ = apply_prior_med_policy(_table([_row(pid, start="", end="", resp="1", reas="2")]), P1_POLICY_ID)
    assert out.loc[0, "PTMEDBRESP"] == "1" and out.loc[0, "PTMEDREAS"] == "2"
    # P3 always removes linked fields, preserves other fields.
    out, _ = apply_prior_med_policy(_table([_row(pid, start="-10", end="-1", resp="4", reas="1")]), P3_POLICY_ID)
    assert out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == ""
    assert out.loc[0, "PTMEDNAM"] == "1" and out.loc[0, "PTMEDSTARTDAY"] == "-10" and out.loc[0, "PTMEDENDDAY"] == "-1"
    # Invalid numeric / non-finite dates rejected fail-closed.
    for val in ("abc", "NaN", "inf", "-inf", "1e309"):
        for col in ("PTMEDSTARTDAY", "PTMEDENDDAY"):
            row = _row(pid)
            row[col] = val
            for policy in (P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID):
                with pytest.raises(PriorMedEligibilityError):
                    apply_prior_med_policy(_table([row]), policy)
    # Empty table accepted and columns preserved.
    empty = _table([])
    for policy in (P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID):
        out, meta = apply_prior_med_policy(empty, policy)
        assert len(out) == 0 and list(out.columns) == list(empty.columns)
        assert meta["rows_removed"] == 0


def test_development_counts_match_m25r_and_audit_report() -> None:
    base = load_development_base(REPO_ROOT, DATA_ROOT)
    audit = json.loads((REPO_ROOT / "reports/m25r_2_temporal_dependency_audit.json").read_text(encoding="utf-8"))
    prior = base["sources"].supplementary_sources["PriorMED"]
    status = prior_med_temporal_status(prior)
    c = status["counts"]
    assert c["future_end_rows"] == 0
    assert c["unknown_end_with_response_rows"] == 7
    assert c["unknown_end_with_reason_rows"] == 13
    assert c["unknown_start_with_response_or_reason_rows"] == 9
    assert c["future_start_rows"] == 0
    assert c["blank_start_rows"] == 18
    assert c["blank_end_rows"] == 41
    assert c["end_before_start_rows"] == 6
    assert c["eligible_completed_rows"] == 931
    assert audit["prior_med_development_audit"]["counts"] == c
    ver = audit["prior_med_development_audit"]["m25r_diagnostic_verification"]
    assert ver["agreement"] is True and not any(ver["discrepancy_by_item"].values())
    assert audit["synthetic_exposure_reproduction"]["historical_weakness_reproduced"] is True
    assert audit["observed_development_exposure"]["explicit_future_end_rows"] == 0
    assert set(audit["field_dependency_graph"]) == {"PTMEDNAM", "PTMEDSET", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDBRESP", "PTMEDREAS"}
    assert "PriorRAD" in audit["prior_rad_prior_sur_consistency_review"]
    assert "PriorSUR" in audit["prior_rad_prior_sur_consistency_review"]


def test_n07_unbounded_arithmetic_extreme_c7() -> None:
    a = np.asarray([0.0, 1.0, 0.25, 0.75])
    b = np.asarray([0.5, 0.25, 0.75, 0.0])
    c = np.asarray([-1.0e6, 1.0e6, 5.0e5, -5.0e5])
    out = combine_n07_risk(a, b, c)
    assert np.array_equal(out, (a + b + c) / 3.0)
    assert bool(np.isfinite(out).all())
    assert not np.array_equal(out, np.clip(out, 0.0, 1.0))
