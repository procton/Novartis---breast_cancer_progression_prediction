from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m31b.config import (
    CANDIDATE_IDS, EXPECTED_REF_K05_P3, EXPECTED_REF_K06, M31B_CONFIG_FILE_SHA256,
    M31B_CONFIG_PATH, M31B_DATE, M31B_MILESTONE, PANEL_IDS, REPORT_PATHS,
    STATUS_BLOCKED, STRESS_STATES, canonical_json, implementation_fingerprint,
    jsonable, load_m31b_config,
)
from novartis_pfs.m31b.evaluation import write_candidate_csv
from novartis_pfs.m31b.routing import run_synthetic_routing_verification
from novartis_pfs.m31b.verification import build_architecture_manifest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_STATUSES = {
    "M31B_MULTIPLE_COMPETITIVE_ARCHITECTURES_IDENTIFIED",
    "M31B_REGISTRY_IMPROVEMENT_IDENTIFIED",
    "M31B_PORTABILITY_CANDIDATE_IDENTIFIED",
    "M31B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
    "M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED",
    "M31B_PARTIAL_CAMPAIGN_RESUMABLE",
    "M31B_BLOCKED_INTEGRITY_OR_RUNTIME",
}


def _strict_json(path: Path) -> dict:
    def bad_constant(x):
        raise AssertionError(f"Non-finite JSON constant {x} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=bad_constant)


def test_m31b_required_reports_present_and_strict_json() -> None:
    assert len(REPORT_PATHS) == 22
    for rel in REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
        text = p.read_text(encoding="utf-8")
        # Privacy: no standalone 16-hex patient identifier tokens in aggregate reports.
        assert re.search(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])", text) is None, rel
        if rel.endswith(".json"):
            payload = _strict_json(p)
            assert isinstance(payload, dict), rel
            if rel == "reports/m31b_feature_manifest.json":
                assert "representations" in payload and "f3_metadata_snapshot" in payload
            else:
                assert payload.get("aggregate_only_no_patient_identifiers") is True, rel
    # No private per-patient artifacts committed under reports or repository root.
    assert not (ROOT / "submission.csv").exists()
    assert not any((ROOT / "reports").glob("m31b*fold*.json"))


def test_m31b_verification_reports_all_pass() -> None:
    for name in (
        "m31b_reference_verification.json", "m31b_numerical_verification.json",
        "m31b_inner_crossfit_integrity.json", "m31b_normalization_diagnostics.json",
        "m31b_study_routing_verification.json", "m31b_cross_report_consistency.json",
        "m31b_protected_evidence.json",
    ):
        payload = _strict_json(ROOT / "reports" / name)
        assert payload["status"] == "PASS", name
        assert payload["all_checks_passed"] is True, name
        assert not payload.get("failures", []), name
    num = _strict_json(ROOT / "reports/m31b_numerical_verification.json")
    assert num["fold_score_cells_checked"] == 45 * 10 * 15
    assert num["max_abs_fold_c_diff_vs_reported"] <= 1e-12
    assert num["max_abs_bootstrap_field_diff_vs_reported"] <= 1e-9
    assert num["independent_bootstrap_valid_replicates"] == 2000
    inner = _strict_json(ROOT / "reports/m31b_inner_crossfit_integrity.json")
    assert inner["components_checked"] == 43 and inner["folds_checked"] == 15
    assert inner["outer_fold_isolation_verified"] is True
    assert inner["confirmation_partition_excluded"] is True
    norm = _strict_json(ROOT / "reports/m31b_normalization_diagnostics.json")
    assert norm["synthetic_invariants"]["all_passed"] is True
    assert norm["all_panel_candidate_predictions_bounded_0_1"] is True
    assert norm["summary"]["all_reference_arrays_identical_between_continuous_and_step"] is True
    prot = _strict_json(ROOT / "reports/m31b_protected_evidence.json")
    assert prot["raw_csv_count"] == 19 and prot["raw_csv_unchanged"] is True
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_m9_4b_contents_parsed"] is False
    assert prot["third_party_notebooks_unchanged"] is True
    assert prot["third_party_notebooks_executed_or_committed"] is False
    assert prot["root_submission_csv_absent"] is True
    assert prot["m30_reference_root_unchanged"] is True
    assert prot["reports_scanned"] == len(REPORT_PATHS) - 1


def test_m31b_config_identity_manifest_and_deterministic_regeneration() -> None:
    cfg, sha = load_m31b_config(ROOT / M31B_CONFIG_PATH)
    assert sha == M31B_CONFIG_FILE_SHA256
    arch_path = ROOT / "reports/m31b_architecture_manifest.json"
    arch = _strict_json(arch_path)
    assert arch["config_file_sha256"] == M31B_CONFIG_FILE_SHA256
    assert arch["starting_checkpoint"] == "bc58c5ddf81552f7700eb711b0caa63cd109ba7c"
    assert arch["component_count"] == 43
    assert [r["candidate_id"] for r in arch["panel_rows"]] == list(PANEL_IDS)
    assert arch["implementation"] == implementation_fingerprint()
    # Deterministic architecture manifest regeneration.
    rebuilt = build_architecture_manifest(cfg, implementation_fingerprint())
    rebuilt["experiment_fingerprint"] = arch["experiment_fingerprint"]
    assert canonical_json(rebuilt) == arch_path.read_text(encoding="utf-8")
    # Runtime report must attest to the same implementation hash and locked config.
    rt = _strict_json(ROOT / "reports/m31b_runtime_resources.json")
    assert rt["cpu_only"] is True and rt["no_dependency_installation"] is True
    assert rt["no_gpu_cuda_torch_tensorflow_execution"] is True
    assert rt["main_rss_within_hard_limit"] is True and rt["worker_rss_within_hard_limit"] is True
    assert rt["deterministic_regeneration_and_checkpoint_identity"]["implementation_combined_sha256"] == arch["implementation"]["combined_sha256"]
    det = rt["deterministic_regeneration_and_checkpoint_identity"]
    assert det["config_sha256_locked"] == M31B_CONFIG_FILE_SHA256
    # Deterministic routing/verification report regeneration.
    routing = _strict_json(ROOT / "reports/m31b_study_routing_verification.json")
    rebuilt_routing = jsonable(run_synthetic_routing_verification())
    assert canonical_json(rebuilt_routing) == (ROOT / "reports/m31b_study_routing_verification.json").read_text(encoding="utf-8")
    assert routing["status"] == "PASS"


def test_m31b_reference_values_and_robustness_coverage() -> None:
    ref = _strict_json(ROOT / "reports/m31b_reference_verification.json")
    assert ref["reconstructed_clean_primaries"]["REF_K05_P3"] == pytest.approx(EXPECTED_REF_K05_P3, abs=1e-10)
    assert ref["reconstructed_clean_primaries"]["REF_K06"] == pytest.approx(EXPECTED_REF_K06, abs=1e-10)
    assert len(ref["fold_scores"]["REF_K05_P3"]) == 15 and len(ref["fold_scores"]["REF_K06"]) == 15
    for r in ("REF_K05_P3", "REF_K06"):
        assert len(ref["scenario_primaries"][r]) == 45
    rob = _strict_json(ROOT / "reports/m31b_robustness_results.json")
    assert len(rob["all_45_evaluated_states"]) == 45
    for rid in PANEL_IDS:
        assert len(rob["scenario_primaries_by_row"][rid]) == 45
        assert len(rob["fold_scores_by_scenario"]["clean"][rid]) == 15
        for sid in STRESS_STATES:
            assert len(rob["fold_scores_by_scenario"][sid][rid]) == 15
    cv = _strict_json(ROOT / "reports/m31b_cv_results.json")
    assert len(cv["rows"]) == 10
    assert [r["candidate_id"] for r in cv["rows"]] == list(PANEL_IDS)
    for row in cv["rows"]:
        assert len(row["fold_scores"]) == 15
        assert len(row["repeat_means"]) == 3
    csv_text = (ROOT / "reports/m31b_candidate_comparison.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 10
    assert [r["Candidate"] for r in rows] == list(PANEL_IDS)


def test_m31b_decision_routes_schema_and_deterministic_csv() -> None:
    cfg, _ = load_m31b_config(ROOT / M31B_CONFIG_PATH)
    dec = _strict_json(ROOT / "reports/m31b_qualification_decision.json")
    assert dec["milestone"] == M31B_MILESTONE and dec["date"] == M31B_DATE
    assert dec["final_scientific_status"] in ALLOWED_STATUSES
    assert dec["status_token"] == dec["final_scientific_status"]
    assert dec["automatic_promotion"] is False
    assert dec["production_routing_implemented"] is False
    assert dec["fixed_thresholds"]["route_a"]["clean_delta_vs_ref_min"] == 0.002
    assert dec["fixed_thresholds"]["route_b"]["mean_transfer_proxy_delta_min"] == 0.0025
    assert dec["fixed_thresholds"]["route_c"]["clean_delta_vs_ref_min"] == -0.0015
    assert sorted(dec["route_results"]) == sorted(CANDIDATE_IDS)
    assert set(dec["recommendations"]) == {
        "A_best_registry_candidate", "B_most_plausible_portable_candidate",
        "C_strongest_independent_challenger", "D_future_study_specialized_release_review",
        "E_future_unified_independent_release_review", "ranking_rules_locked_before_outcomes",
    }
    for rid in CANDIDATE_IDS:
        rr = dec["route_results"][rid]
        assert "route_a" in rr and "route_b" in rr
        if rid in cfg["routes"]["route_c"]["eligible"]:
            assert "route_c" in rr
        else:
            assert "route_c" not in rr
    # Rebuild candidate CSV exactly from machine-readable reports.
    cv = _strict_json(ROOT / "reports/m31b_cv_results.json")
    rob = _strict_json(ROOT / "reports/m31b_robustness_results.json")
    comp = _strict_json(ROOT / "reports/m31b_complementarity.json")
    rebuilt_csv = write_candidate_csv(cv, dec, rob, comp)
    assert rebuilt_csv == (ROOT / "reports/m31b_candidate_comparison.csv").read_text(encoding="utf-8")
    md = (ROOT / "reports/M31B_independent_study_ensembles.md").read_text(encoding="utf-8")
    assert dec["final_scientific_status"] in md
    assert "Trial outcomes are unavailable" in md
    assert "no official combined or trial score" in md.lower()


def test_m31b_treatment_portability_and_family_reports_shape() -> None:
    tr = _strict_json(ROOT / "reports/m31b_treatment_ablation.json")
    assert set(tr["matched_pairs"]) == {"R2_vs_R1", "T2_vs_T1"}
    assert tr["descriptive_only_no_causal_claim"] is True
    assert tr["treatment_feature_provenance"]["neutral_exclusions_verified"] is True
    port = _strict_json(ROOT / "reports/m31b_portability_assessment.json")
    assert port["trial_portable_branches_trained_only_on_registry_labels"] is True
    assert "Trial outcome validation is unavailable" in port["key_limitation"]
    assert all(rid in port["all_panel_rows_summary"] for rid in PANEL_IDS)
    fam = _strict_json(ROOT / "reports/m31b_family_diagnostics.json")
    assert fam["descriptive_only_no_family_promotion_or_new_ensemble"] is True
    assert len(fam["component_clean_c_index_by_fold"]) == 43
    for row in ("R1_REGISTRY_RICH_NEUTRAL", "R2_REGISTRY_RICH_TREATMENT", "T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT", "C1_INDEPENDENT_CONTINUOUS"):
        assert len(fam["family_clean_c_index"][row]) >= 4
        min_lofo = 3 if row.startswith(("T1_", "T2_")) else 4
        assert len(fam["leave_one_family_out_clean_c_index"][row]) >= min_lofo
