from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m32a.config import (
    CSV_REPORT_PATHS,
    DELIVERABLE_PATHS,
    EXPECTED_PUBLIC_NOTEBOOKS,
    M32A_CONFIG_FILE_SHA256,
    M32A_STATUS,
    REPORT_PATHS,
    REPORT_PATH_SET,
)
from novartis_pfs.m32a.runner import check_m32a_internal_consistency, run_m32a_audit

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _csv_rows(path: Path) -> int:
    return max(0, len(path.read_text(encoding="utf-8").strip().splitlines()) - 1)


def _consistency_kwargs():
    return dict(
        components=_load("m32a_public_component_inventory.json"),
        sources=_load("m32a_primary_sources.json"),
        kernels=_load("m32a_kernel_methodology_comparison.json"),
        feasibility=_load("m32a_cpu_gpu_feasibility.json"),
        ranked=_load("m32a_ranked_opportunities.json"),
        protocol=_load("m32b_proposed_protocol.json"),
        audit_coverage=_load("m32a_audit_coverage.json"),
        main_markdown=(REPORTS / "M32A_foundation_dependency_reassessment.md").read_text(encoding="utf-8"),
        csv_rows={
            "additional_shortlist": _csv_rows(REPORTS / "m32a_additional_model_shortlist.csv"),
            "survival_target_matrix": _csv_rows(REPORTS / "m32a_survival_target_matrix.csv"),
            "dependency_compatibility_matrix": _csv_rows(REPORTS / "m32a_dependency_compatibility_matrix.csv"),
            "license_eligibility_matrix": _csv_rows(REPORTS / "m32a_license_and_eligibility_matrix.csv"),
        },
        diagnostics=_load("m32a_kernel_methodology_comparison.json")["synthetic_diagnostics"],
    )


def test_m32a_all_deliverables_exist_config_hash_and_status():
    assert hashlib.sha256((ROOT / "configs/m32a_foundation_dependency_reassessment.json").read_bytes()).hexdigest() == M32A_CONFIG_FILE_SHA256
    for rel in DELIVERABLE_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    assert set(REPORT_PATHS) == REPORT_PATH_SET
    assert len(REPORT_PATHS) == 21
    ranked = _load("m32a_ranked_opportunities.json")
    assert ranked["final_status"] == M32A_STATUS
    assert ranked["status_selection"]["final_status"] == M32A_STATUS
    assert ranked["status_selection"]["status_token"] == M32A_STATUS
    assert ranked["hard_blocker_override_applied"] is True
    assert ranked["no_automatic_m32b_execution"] is True
    assert ranked["no_automatic_k06_ensemble_or_promotion"] is True
    assert ranked["category_answers"]["best_immediately_executable_cpu"]["candidate_id"] == "KERNEL_METHODOLOGY_CORRECTION_SAFE"
    assert ranked["category_answers"]["best_conditional_dependency"]["candidate_id"] == "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE"
    assert ranked["category_answers"]["best_conditional_gpu"]["qualified"] is False
    assert ranked["category_answers"]["scientifically_interesting_but_blocked"]["candidate_id"] == "TABPFN_V2"
    protocol = _load("m32b_proposed_protocol.json")
    assert protocol["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert protocol["hypothesis_count"] == 3
    assert protocol["authorization"]["requires_owner_authorization"] is True
    assert protocol["authorization"]["no_automatic_execution"] is True
    assert {h["prerequisite"] for h in protocol["hypotheses"]}
    main_md = (REPORTS / "M32A_foundation_dependency_reassessment.md").read_text(encoding="utf-8")
    assert M32A_STATUS in main_md
    for phrase in (
        "Executive answers", "CatBoost", "TabPFN", "SurvivalPFN", "M16.2", "GPU",
        "runtime diagnostic", "POLICY A", "POLICY B", "POLICY C", "POLICY D",
        "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
    ):
        assert phrase in main_md, phrase
    # Exact runtime diagnostic script embedded in main report equals deliverable file.
    script = (REPORTS / "m32a_kaggle_native_runtime_diagnostic.py").read_text(encoding="utf-8")
    assert script.rstrip() in main_md
    assert "def main() -> int:" in script
    assert "Read-only runtime diagnostic" in main_md
    # Individual markdown reports carry required model decisions.
    tabpfn_md = (REPORTS / "m32a_tabpfn_assessment.md").read_text(encoding="utf-8")
    assert "Prior Labs License 1.1" in tabpfn_md and "not eligible" in tabpfn_md.lower()
    assert "BLOCKED_LICENSE_OR_ASSET_CLEARANCE" in tabpfn_md
    surv_md = (REPORTS / "m32a_survivalpfn_assessment.md").read_text(encoding="utf-8")
    assert "0.607937" in surv_md and "no new experiment" in surv_md.lower()
    tm_md = (REPORTS / "m32a_tabicl_mitra_reassessment.md").read_text(encoding="utf-8")
    assert "0.642491" in tm_md and "CUDA GPU" in tm_md and "Do not reopen" in tm_md
    cat_md = (REPORTS / "m32a_catboost_assessment.md").read_text(encoding="utf-8")
    assert "Apache-2.0" in cat_md and "PASS_SYNTHETIC_ONLY" in cat_md and "97,111,368" in cat_md
    gov_md = (REPORTS / "m32a_governance_policy_reassessment.md").read_text(encoding="utf-8")
    for token in ("POLICY A", "POLICY B", "POLICY C", "POLICY D", "CatBoost", "TabPFN"):
        assert token in gov_md


def test_m32a_matrix_json_and_report_consistency():
    inv = _load("m32a_public_component_inventory.json")
    assert inv["component_count"] == 21
    assert inv["static_analysis_only"] is True
    assert inv["third_party_notebooks_executed_or_imported"] is False
    assert sum(inv["family_counts"].values()) == 21
    assert inv["composition_summary"]["tabpfn_v2_p_block_components"] == 4
    assert inv["composition_summary"]["catboost_components"] == 4
    assert inv["composition_summary"]["kernel_components"] == 5
    assert inv["third_party_notebooks"] == EXPECTED_PUBLIC_NOTEBOOKS
    sources = _load("m32a_primary_sources.json")
    assert sources["source_count"] == 30 and len(sources["sources"]) == 30
    assert sources["external_retrieved_count"] >= 15
    assert any("shell" in s["retrieval_status"] for s in sources["sources"])
    assert all(s["url"] and s["accessed"] == "2026-12-30" for s in sources["sources"])
    kernels = _load("m32a_kernel_methodology_comparison.json")
    assert kernels["m16_2_historical_evidence"]["stage_c1_kernel_cox"] == pytest.approx(0.6344157384162508)
    assert kernels["m16_2_historical_evidence"]["all_stage_c1_candidates_negative_vs_k03"] is True
    assert kernels["implementation_differences"]["kernel_family"]["material_difference"] is True
    syn = kernels["synthetic_diagnostics"]
    assert syn["centering_equivalence_max_abs_diff"] <= 1e-12
    assert syn["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"] is True
    assert syn["catboost_synthetic_probe"]["status"] == "PASS_SYNTHETIC_ONLY"
    feas = _load("m32a_cpu_gpu_feasibility.json")
    assert feas["local_hardware"]["nvidia_gpu_detected"] is False
    assert feas["gpu_assessment"]["gpu_justified_for_any_candidate"] is False
    assert len(feas["local_environments"]) == 5
    assert feas["catboost_accessibility_summary"]["kaggle_native_status"].startswith("UNVERIFIED")
    graph = _load("m32a_dependency_graph.json")
    assert graph["node_count"] == len(graph["nodes"])
    assert graph["edge_count"] == len(graph["edges"]) and graph["edge_count"] > 30
    node_ids = {n["node_id"] for n in graph["nodes"]}
    assert {"CATBOOST_1_2_10", "CATBOOST", "TABPFN_V2", "TABPFN", "SAFE_KERNEL_METHODOLOGY", "NUMPY", "SCIPY"}.issubset(node_ids)
    for edge in graph["edges"]:
        assert edge["from"] in node_ids and edge["to"] in node_ids
    # CSV row counts and required fields.
    assert _csv_rows(REPORTS / "m32a_additional_model_shortlist.csv") == 6
    assert _csv_rows(REPORTS / "m32a_survival_target_matrix.csv") == 19
    assert _csv_rows(REPORTS / "m32a_dependency_compatibility_matrix.csv") == 17
    assert _csv_rows(REPORTS / "m32a_license_and_eligibility_matrix.csv") == 12
    short = (REPORTS / "m32a_additional_model_shortlist.csv").read_text(encoding="utf-8")
    for mid in ("TABDPT_V1_3", "TABFM_1_1", "LIMIX_2", "SAP_RPT_1_OSS", "SURVFM_0_2", "CARTE_0_0_26"):
        assert mid in short
    targets = (REPORTS / "m32a_survival_target_matrix.csv").read_text(encoding="utf-8")
    assert "native_censored_survival" in targets and "horizon binary classification" in targets
    deps = (REPORTS / "m32a_dependency_compatibility_matrix.csv").read_text(encoding="utf-8")
    assert "catboost" in deps and "UNKNOWN_MUST_RUN_OWNER_RUNTIME_DIAGNOSTIC" in deps
    lic = (REPORTS / "m32a_license_and_eligibility_matrix.csv").read_text(encoding="utf-8")
    assert "Prior Labs License 1.1" in lic and "TabFM Non-Commercial License v1.0" in lic
    cov = _load("m32a_audit_coverage.json")
    assert cov["internal_consistency_final"]["status"] == "PASS"
    assert cov["synthetic_diagnostics_passed"] is True
    assert cov["public_components_inventoried"] == 21
    assert cov["models_assessed"] == 12
    assert cov["dependency_graph_nodes"] == graph["node_count"]
    assert cov["final_status"] == M32A_STATUS
    rt = _load("m32a_runtime_resources.json")
    assert rt["environment"]["cpu_only"] is True
    assert rt["environment"]["gpu_used"] is False
    assert rt["environment"]["no_dependency_installation"] is True
    assert rt["environment"]["real_patient_training"] is False
    assert rt["within_wall_budget"] is True
    assert rt["main_rss_within_hard_limit"] is True
    assert rt["campaign_wall_seconds"] <= 3600
    assert rt["peak_rss_kib"] > 0
    assert rt["status"] == "PASS"


def test_m32a_internal_consistency_and_mutation_detection():
    kw = _consistency_kwargs()
    assert check_m32a_internal_consistency(**kw)["status"] == "PASS"
    # Component count mutation.
    c2 = copy.deepcopy(kw); comp = copy.deepcopy(kw["components"]); comp["component_count"] = 999; c2["components"] = comp
    assert check_m32a_internal_consistency(**c2)["status"] == "FAIL"
    # Rubric arithmetic mutation.
    c3 = copy.deepcopy(kw); ranked = copy.deepcopy(kw["ranked"]); ranked["candidates"][0]["baseline_total"] += 1.0; c3["ranked"] = ranked
    assert check_m32a_internal_consistency(**c3)["status"] == "FAIL"
    # Hard-blocked model elevated status mutation.
    c4 = copy.deepcopy(kw); ranked4 = copy.deepcopy(kw["ranked"]); ranked4["model_specific_statuses"]["TABPFN_V2"] = "M32A_MODEL_IMMEDIATELY_CPU_TESTABLE"; c4["ranked"] = ranked4
    assert check_m32a_internal_consistency(**c4)["status"] == "FAIL"
    # Category answer mutation (blocked not immediate).
    c5 = copy.deepcopy(kw); ranked5 = copy.deepcopy(kw["ranked"]); ranked5["category_answers"]["best_immediately_executable_cpu"]["candidate_id"] = "TABPFN_V2"; c5["ranked"] = ranked5
    assert check_m32a_internal_consistency(**c5)["status"] == "FAIL"
    # Status mutation.
    c6 = copy.deepcopy(kw); ranked6 = copy.deepcopy(kw["ranked"]); ranked6["status_selection"]["final_status"] = "M32A_NO_MATERIAL_NEW_OPPORTUNITY"; c6["ranked"] = ranked6
    assert check_m32a_internal_consistency(**c6)["status"] == "FAIL"
    # Protocol count/schema mutation.
    c7 = copy.deepcopy(kw); prot = copy.deepcopy(kw["protocol"]); prot["hypotheses"] = prot["hypotheses"][:2]; prot["hypothesis_count"] = 2; c7["protocol"] = prot
    # Count still == len, allowed <=3; mutate missing field instead.
    prot["hypotheses"][0]["temporal_safeguards"] = ""
    assert check_m32a_internal_consistency(**c7)["status"] == "FAIL"
    # Diagnostics invariance mutation.
    c8 = copy.deepcopy(kw); d = copy.deepcopy(kw["diagnostics"]); d["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"] = False; c8["diagnostics"] = d
    assert check_m32a_internal_consistency(**c8)["status"] == "FAIL"
    # Main markdown status/script mutation.
    c9 = copy.deepcopy(kw); c9["main_markdown"] = kw["main_markdown"].replace(M32A_STATUS, "WRONG_STATUS")
    assert check_m32a_internal_consistency(**c9)["status"] == "FAIL"
    c10 = copy.deepcopy(kw); c10["main_markdown"] = kw["main_markdown"].replace("def main() -> int:", "def removed():")
    assert check_m32a_internal_consistency(**c10)["status"] == "FAIL"
    # Coverage count mutation.
    c11 = copy.deepcopy(kw); cov = copy.deepcopy(kw["audit_coverage"]); cov["models_assessed"] = 1; c11["audit_coverage"] = cov
    assert check_m32a_internal_consistency(**c11)["status"] == "FAIL"


def test_m32a_protected_evidence_privacy_and_regeneration():
    prot = _load("m32a_protected_evidence.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_present"] == 19
    assert prot["raw_csv_files_verified_unchanged_vs_starting_checkpoint"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_m9_4b_contents_parsed"] is False
    assert prot["third_party_notebooks_unchanged"] is True
    assert prot["third_party_notebooks_executed_or_committed"] is False
    assert prot["local_external_assets_unchanged"] is True
    assert prot["local_external_assets_deserialized_or_downloaded"] is False
    assert prot["root_submission_csv_absent"] is True
    assert prot["privacy_scan_standalone_16hex_clean"] is True
    assert prot["privacy_hits"] == [] and prot["protected_marker_hits"] == []
    assert prot["reports_scanned"] == len(REPORT_PATHS) - 1
    pat = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    for rel in REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert pat.search(text) is None, rel
        assert '"USUBJID"' not in text, rel
    assert not (ROOT / "submission.csv").exists()
    # Third-party notebooks remain untracked.
    import subprocess
    tracked_other = subprocess.run(["git", "-C", str(ROOT), "ls-files", "other"], capture_output=True, text=True, check=True).stdout.strip()
    assert tracked_other == ""
    # No arbitrary third-party code copied into M32A source.
    for p in (ROOT / "src/novartis_pfs/m32a").glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "load_module(" not in text
        assert "exec(compile(" not in text
    # Deterministic regeneration of all reports except runtime telemetry.
    deterministic_paths = sorted(
        set(DELIVERABLE_PATHS) - {"configs/m32a_foundation_dependency_reassessment.json", "scripts/run_m32a_audit.py"} - {"reports/m32a_runtime_resources.json"}
    )
    before = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in deterministic_paths if (ROOT / rel).is_file()}
    # Also verify config itself unchanged and script already present.
    run_m32a_audit(repo_root=ROOT)
    after = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in deterministic_paths if (ROOT / rel).is_file()}
    assert before == after
