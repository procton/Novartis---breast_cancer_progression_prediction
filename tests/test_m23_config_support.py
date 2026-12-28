"""M23 configuration, normalization mathematics and prerequisite support tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m22_1.correction import (
    EXPECTED_HISTORICAL_M22_REPORT_SHA256,
    EXPECTED_M22_DECISION_SHA256,
)
from novartis_pfs.m23.config import (
    ALL_CONFIG_IDS,
    M23A_CONFIG_IDS,
    M23B_CONFIG_IDS,
    M23_CONFIG_PATH,
    NORMALIZATION_SHORT_IDS,
    config_fingerprint,
    load_m23_config,
    parse_configuration_id,
    sha256_file,
)
from novartis_pfs.m23.normalization import (
    ContinuousECDF,
    GaussianQuantile,
    M23NormalizationError,
    MomentAffine,
    NormalizationState,
    RobustZScore,
    StandardZScore,
    StepECDF,
    fit_normalization_state,
    moment_matching_diagnostics,
)
from novartis_pfs.m23.verification import run_synthetic_verification

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_m23_config_contract_freeze_identity_and_constraints() -> None:
    cfg, sha = load_m23_config(ROOT / M23_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    assert sha == "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb"
    assert fp == "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16"
    assert cfg["starting_checkpoint"] == "0fd0dab0ac24758335c3985ec518d99b6fab1c76"
    assert cfg["candidate_panel"]["unique_configuration_count"] == 25
    assert tuple(cfg["candidate_panel"]["canonical_configuration_ids"]) == ALL_CONFIG_IDS
    assert tuple(cfg["candidate_panel"]["m23a_panel"]) == M23A_CONFIG_IDS
    assert set(cfg["candidate_panel"]["m23b_panel"]) == set(M23B_CONFIG_IDS)
    assert len(ALL_CONFIG_IDS) == 25 and len(set(ALL_CONFIG_IDS)) == 25
    assert len(M23A_CONFIG_IDS) == 10 and len(M23B_CONFIG_IDS) == 18
    assert "V0_N00" in M23A_CONFIG_IDS and "V0_N00" in M23B_CONFIG_IDS
    assert "V0_N07" in M23A_CONFIG_IDS and "V0_N07" in M23B_CONFIG_IDS
    assert "V0_N08" in M23A_CONFIG_IDS and "V0_N08" in M23B_CONFIG_IDS
    assert cfg["scope_and_constraints"]["cpu_only"] is True
    assert cfg["scope_and_constraints"]["gpu_or_cuda"] is False
    assert cfg["scope_and_constraints"]["new_dependencies_installed"] is False
    assert cfg["scope_and_constraints"]["kaggle_install_dependencies"] == []
    assert cfg["scope_and_constraints"]["no_automatic_promotion"] is True
    assert cfg["scope_and_constraints"]["no_modification_to_k03_or_k04_1a"] is True
    assert cfg["scope_and_constraints"]["m21_2_complementary_rankers_excluded"] is True
    assert cfg["scope_and_constraints"]["preserve_adr_057_adr_058_adr_075"] is True
    assert len(cfg["scenario_protocol"]["all_36"]) == 36
    assert cfg["comparison_protocol"]["primary_scientific_contrasts"] == [
        ["V0_N01", "V0_N00"], ["V0_N08", "V0_N00"], ["V0_N07", "V0_N09"], ["V4_N00", "V0_N00"]
    ]
    assert cfg["comparison_protocol"]["primary_deployment_contrast"] == ["V4_N08", "V0_N00"]
    assert cfg["comparison_protocol"]["secondary_deployment_contrast"] == ["V5_N08", "V0_N00"]
    assert cfg["decision_rules"]["principal_status_precedence"][0] == "M23_ENSEMBLE_RESEARCH_ROUTE_PASSED"
    assert cfg["decision_rules"]["principal_status_precedence"][-1] == "M23_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE"
    assert cfg["decision_rules"]["normalization_mechanism_qualification"]["clean_primary_delta_min"] == 0.001
    assert cfg["decision_rules"]["ensemble_route_a"]["clean_primary_delta_min"] == 0.003
    assert cfg["decision_rules"]["ensemble_route_b"]["worst_frozen_score_improvement_min"] == 0.005
    freeze = _load("reports/m23_config_freeze.json")
    assert freeze["config_sha256"] == sha and freeze["experiment_fingerprint"] == fp
    assert freeze["frozen_before_survival_campaign"] is True
    assert freeze["implementation_combined_sha256"] == hashlib.sha256(
        json.dumps(freeze["implementation_files_sha256"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    # Every configured implementation file matches the recorded snapshot, with exact
    # documented migration entries permitted for historical verification sources.
    from novartis_pfs.governance.historical_inventory import historical_file_matches
    for rel, expected in freeze["implementation_files_sha256"].items():
        assert historical_file_matches(ROOT, rel, expected), rel


def test_m23_configuration_ids_normalization_matrix() -> None:
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        assert vid in ("V0", "V1", "V2", "V3", "V4", "V5")
        assert nid in NORMALIZATION_SHORT_IDS
        assert len(comps) == 3
    assert parse_configuration_id("V0_N07") == ("V0", "N07", ("A0", "B0", "C0"))
    assert parse_configuration_id("V4_N08") == ("V4", "N08", ("A0", "B2", "C7"))
    assert parse_configuration_id("V5_N08") == ("V5", "N08", ("A0", "B2", "C8"))
    with pytest.raises(Exception):
        parse_configuration_id("V9_N00")
    with pytest.raises(Exception):
        parse_configuration_id("V0_N10")


def test_m23_normalization_mathematical_properties() -> None:
    ref = np.array([-2.0, -1.0, -1.0, 0.5, 1.0, 3.0, 3.0, 7.0])
    step = StepECDF.fit(ref)
    q = np.array([-10.0, -1.0, 0.0, 3.0, 10.0])
    expected = np.array([0.0, (1 + 0.5 * 2) / 8, (3 + 0.0) / 8, (5 + 0.5 * 2) / 8, 1.0])
    assert np.max(np.abs(step.transform(q) - expected)) <= 1e-15
    cont = ContinuousECDF.fit(ref)
    assert np.max(np.abs(cont.transform(cont.knots) - cont.y_knots)) <= 1e-15
    # Exponential tail formulas
    x0, xl = cont.knots[0], cont.knots[-1]
    y0, yl = cont.y_knots[0], cont.y_knots[-1]
    s = cont.tail_scale
    assert abs(cont.transform([x0 - 1.0])[0] - y0 * np.exp(-1.0 / s)) <= 1e-15
    assert abs(cont.transform([xl + 1.0])[0] - (yl + (1 - yl) * (1 - np.exp(-1.0 / s)))) <= 1e-15
    assert np.all(np.diff(cont.transform(np.linspace(-2, 7, 100))) >= 0)
    with pytest.raises(M23NormalizationError):
        ContinuousECDF.fit([4.0, 4.0, 4.0])
    g = GaussianQuantile.fit(ref)
    assert abs(g.epsilon - 0.5 / (len(ref) + 1)) <= 1e-18
    assert np.isfinite(g.transform(np.array([-1e12, 0.0, 1e12]))).all()
    z = StandardZScore.fit(ref)
    ztr = z.transform(ref)
    assert abs(np.mean(ztr)) <= 1e-14 and abs(np.std(ztr, ddof=0) - 1.0) <= 1e-14
    with pytest.raises(M23NormalizationError):
        StandardZScore.fit([2.0, 2.0])
    rz = RobustZScore.fit(ref)
    q25 = np.quantile(ref, 0.25, method="linear")
    q75 = np.quantile(ref, 0.75, method="linear")
    assert abs(rz.scale - (q75 - q25) / 1.3489795003921634) <= 1e-15
    with pytest.raises(M23NormalizationError):
        RobustZScore.fit([1.0, 1.0, 1.0])
    refs = {"A": ref, "B": ref + 1.0, "C": np.linspace(-4, 9, 23)}
    st7 = fit_normalization_state("N07", refs)
    st8 = fit_normalization_state("N08", refs)
    st9 = fit_normalization_state("N09", refs)
    qm = {"A": np.array([0.0, 1.0]), "B": np.array([1.0, 2.0]), "C": np.array([-1.0, 4.0])}
    assert np.allclose(st7.transform_component("C", qm["C"]), qm["C"])
    for nid, st in (("N08", st8), ("N09", st9)):
        diag = moment_matching_diagnostics(nid, st, refs)
        assert diag["mean_abs_error"] <= 1e-10
        assert diag["sd_abs_error"] <= 1e-10
    for nid in NORMALIZATION_SHORT_IDS:
        st = fit_normalization_state(nid, refs, crossfit=nid in ("N02", "N03"))
        empty = {k: np.zeros(0) for k in ("A", "B", "C")}
        assert st.ensemble(empty).shape == (0,)
        single = {k: np.array([0.2]) for k in ("A", "B", "C")}
        assert st.ensemble(single).shape == (1,)
        payload = st.to_state()
        reloaded = NormalizationState.from_state(payload)
        assert reloaded.fingerprint() == st.fingerprint()
        assert np.array_equal(st.ensemble(single), reloaded.ensemble(single))
        with pytest.raises(M23NormalizationError):
            st.transform_component("A", np.array([np.nan]))
    # Full mandatory synthetic check battery must pass.
    cfg, _ = load_m23_config(ROOT / M23_CONFIG_PATH)
    res = run_synthetic_verification(cfg)
    assert res["all_checks_passed"] is True and res["failed_count"] == 0
    assert res["check_count"] >= 28
    report = _load("reports/m23_mathematical_verification.json")
    assert report["all_checks_passed"] is True and report["failed_count"] == 0


def test_m22_1_preservation_and_m23_protected_runtime_prerequisites() -> None:
    hist = ROOT / "reports/m22_documentation_sensitivity.json"
    dec = ROOT / "reports/m22_decision_assessment.json"
    assert hashlib.sha256(hist.read_bytes()).hexdigest() == EXPECTED_HISTORICAL_M22_REPORT_SHA256
    assert hashlib.sha256(dec.read_bytes()).hexdigest() == EXPECTED_M22_DECISION_SHA256
    protected = _load("reports/m23_protected_evidence_audit.json")
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True
    assert protected["raw_csv_files_verified"] == 19
    assert protected["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert protected["private_artifact_contents_parsed"] is False
    assert protected["repository_root_submission_csv_absent"] is True
    assert protected["m22_reports_and_artifacts_verified"] >= 29
    assert protected["m22_1_correction_files_verified"] == 4
    assert protected["third_party_notebook_modified"] is False
    runtime = _load("reports/m23_runtime_resources.json")
    assert runtime["execution_status"] == "COMPLETE"
    assert runtime["cpu_only"] is True and runtime["gpu_or_cuda_used"] is False
    assert runtime["torch_or_tensorflow_used"] is False
    assert runtime["new_dependencies_installed"] is False
    assert runtime["kaggle_install_dependencies"] == []
    assert runtime["fresh_folds_completed"] == 15 and runtime["cached_folds_reused"] == 0
    assert runtime["principal_status"] == _load("reports/m23_decision_assessment.json")["principal_status"]
    assert runtime["peak_rss_gib"] < 2.0 and runtime["budget_utilized_fraction"] < 1.0
    assert runtime["budget_seconds"] == 3600
