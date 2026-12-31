from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m34a.audit import (
    build_execution_graph,
    build_traceability_rows,
    collect_source_audit,
)
from novartis_pfs.m34a.config import (
    CLASSIFICATIONS,
    M34A_CONFIG_PATH,
    M34A_CONFIG_SHA256,
    M34A_REFERENCE_NOTEBOOK_PATH,
    M34A_REFERENCE_SHA256,
    M34A_REPORT_PATHS,
    load_config,
    sha256_file,
)
from novartis_pfs.m34a.runner import run_m34a_audit
from novartis_pfs.m34a.verification import (
    PairEngine,
    cohort_composition_probe,
    day99_final_exact,
    final_adjustment_oracle,
    martingale_target,
    martingale_target_oracle,
    pair_engine_oracle,
    rank01,
    rmst_targets,
    rmst_targets_bruteforce_oracle,
    scores_of,
    source_constant_parity,
)

ROOT = Path(__file__).resolve().parents[1]
PATIENT_HEX_RE = __import__("re").compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _load_json(name: str):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_m34a_config_and_reference_identity_locked():
    cfg, cfg_sha = load_config(repo_root=ROOT)
    assert cfg_sha == M34A_CONFIG_SHA256 == sha256_file(ROOT / M34A_CONFIG_PATH)
    assert cfg["milestone"] == "M34A"
    assert cfg["starting_checkpoint"] == "d4d9dc64b397cf40399ffead9639bbab3266dae5"
    assert cfg["reference"]["local_path"] == M34A_REFERENCE_NOTEBOOK_PATH
    assert cfg["reference"]["expected_sha256"] == M34A_REFERENCE_SHA256
    assert cfg["reference"]["author"] == "goodpjw2008"
    assert cfg["reference"]["owner_reported_public_leaderboard"] == 0.74
    assert cfg["scope"]["cpu_only"] is True and cfg["scope"]["no_new_dependencies"] is True
    assert cfg["scope"]["no_kaggle_execution"] is True and cfg["scope"]["no_local_full_data_training"] is True
    assert len(cfg["deliverables"]) == 14
    ident = _load_json("m34a_reference_identity.json")
    assert ident["sha256"] == M34A_REFERENCE_SHA256
    assert ident["size_bytes"] == 344015
    assert ident["sha256_matches_m31a_m32a"] is True and ident["size_matches_expected"] is True
    assert ident["cell_count"] == 42 and ident["code_cell_count"] == 30 and ident["markdown_cell_count"] == 12
    assert ident["code_line_count"] == 3456 and ident["markdown_line_count"] == 259
    assert ident["outputs_aggregate_only"] is True
    assert ident["source_executed_or_imported_by_project"] is False
    assert ident["source_modified"] is False
    assert sha256_file(ROOT / M34A_REFERENCE_NOTEBOOK_PATH) == M34A_REFERENCE_SHA256
    assert ident["metadata_version_field_present"] is False
    assert ident["kaggle_metadata"]["accelerator"] == "none"
    assert ident["kaggle_metadata"]["isInternetEnabled"] is False
    assert ident["kaggle_metadata"]["isGpuEnabled"] is False
    assert len(ident["kaggle_metadata"]["dataSources"]) == 4


def test_static_audit_extracts_complete_source_structure_and_constants():
    cfg, _ = load_config(repo_root=ROOT)
    audit = collect_source_audit(ROOT, cfg)
    assert audit["code_cell_indices"] == [0, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 28, 30, 31, 32, 33, 34, 36, 38, 39, 40]
    const = audit["constants"]
    assert const["RESOLVED"] == cfg["reference_contracts_to_verify"]["resolved_coefficients"]
    assert const["RESOLVED"]["registry"]["V1"] == -0.6 and const["RESOLVED"]["registry"]["K"] == -0.383
    assert const["RESOLVED"]["trial"]["K"] == -0.523 and const["RESOLVED"]["trial"]["P"] == -0.31
    assert const["SHARES"]["registry"] == [0.39, 0.20, 0.19, 0.10, 0.05, 0.03, 0.04]
    assert const["SHARES"]["trial"] == [0.42, 0.21, 0.21, 0.08, 0.04, 0.02, 0.02]
    assert const["FREE_TIME"] == 0.30
    assert len(const["PROBIT_COLUMNS"]) == 140 and len(const["TIME_COLUMNS"]) == 31
    assert tuple(const["BLOCKS"]) == ("K", "W", "P")
    assert len(const["L26_R"]) == 10 and len(const["L26_T"]) == 11
    assert len(const["L26_HR"]) == 10 and len(const["L26_HT"]) == 11
    safety = audit["static_safety_scan"]
    assert safety["network_imports_detected"] == []
    assert safety["dynamic_execution_calls_detected"] == []
    assert safety["runtime_pip_or_subprocess_install_detected"] is True
    assert any(str(x.get("cell")) == "23" for x in safety["runtime_pip_evidence"])
    assert any(x["cell"] == 40 and x["call"] == "to_csv" for x in safety["file_write_operations"])
    assert audit["saved_outputs_have_standalone_16hex_identifier"] is False


def test_traceability_covers_all_code_cells_and_execution_graph_isolates_dead_code():
    cfg, _ = load_config(repo_root=ROOT)
    audit = collect_source_audit(ROOT, cfg)
    rows = build_traceability_rows(audit)
    assert len(rows) == 89
    assert {r["cell"] for r in rows} == set(audit["code_cell_indices"])
    assert all(r["classification"] in CLASSIFICATIONS for r in rows)
    assert all(r["operation_id"].startswith("OP-") for r in rows)
    graph = build_execution_graph(audit)
    ids = {n["node_id"] for n in graph["nodes"]}
    assert "OUT-SUBMISSION" in ids and "COMP-P" in ids and "CELL-40" in ids
    dead = set(graph["dead_or_unreachable_node_ids"])
    assert {"CELL-0", "DEAD-H081", "DEAD-PRIOR", "DEAD-STACK"} <= dead
    for edge in graph["edges"]:
        if edge["source"] in dead or edge["target"] == "CELL-0":
            assert edge["target"] != "OUT-SUBMISSION"
    assert graph["k07_generation"] == "BLOCKED_NOT_GENERATED"
    # dead test-row students have no path to the active submission
    active_edges = [(e["source"], e["target"]) for e in graph["edges"]]
    assert ("DEAD-H081", "OUT-SUBMISSION") not in active_edges
    assert ("DEAD-PRIOR", "OUT-SUBMISSION") not in active_edges


def test_deterministic_math_parity_against_independent_oracles():
    rng = np.random.default_rng(34)
    T = np.array([100.0, 120.0, 120.0, 200.0, 250.0, 300.0, 400.0])
    E = np.array([1, 1, 0, 1, 0, 0, 1], dtype=float)
    risk = rng.normal(size=len(T))
    assert PairEngine(T, E)(risk) == pytest.approx(pair_engine_oracle(T, E, risk), abs=1e-15)
    assert np.allclose(martingale_target(T, E), martingale_target_oracle(T, E), atol=1e-15)
    for h in (150.0, 300.0, 365.0):
        target = rmst_targets(T, E, horizons=(h,))[0]
        oracle = rmst_targets_bruteforce_oracle(T, E, h=h)
        assert np.max(np.abs(target - oracle)) <= 1e-12
    # final adjustment exact formulas for both studies
    n = 11
    stages = {"G": rank01(rng.normal(size=n)), "v17": rank01(rng.normal(size=n))}
    z = {"Free time": scores_of(rank01(rng.normal(size=n)))}
    g = scores_of(stages["G"])
    prev = scores_of(stages["v17"])
    for study in ("registry", "trial"):
        actual = day99_final_exact(stages, z, study)
        oracle = final_adjustment_oracle(g, prev, z["Free time"], study)
        assert np.max(np.abs(actual - oracle)) <= 1e-15
        assert actual.min() >= 0.0 and actual.max() <= 1.0
    # rank01/probit ties: average rank and clipped normal scores
    r = rank01(np.array([0.4, 0.4, 0.9, 0.1, 0.2]))
    assert r[0] == r[1] == 0.7
    assert np.all((r > 0) & (r <= 1))
    coeff = _load_json("m34a_numerical_parity.json")["cohort_composition_probe"]
    assert coeff["order_changed_shared"] is True
    assert coeff["max_abs_final_rank01_difference_shared"] > 0.0


def test_locked_contract_extraction_and_final_adjustment_constants_are_exact():
    cfg, _ = load_config(repo_root=ROOT)
    audit = collect_source_audit(ROOT, cfg)
    const = source_constant_parity(audit["constants"], cfg)
    assert const["all_source_constant_checks_passed"] is True
    assert const["resolved_exact"] is True
    assert const["shares_registry_exact"] is True
    assert const["l26_headers_exact"] is True
    assert const["l26_prior_exact"] is True
    assert const["probit_columns_count"] == 140 and const["time_columns_count"] == 31
    assert const["blocks_exact"] is True


def test_reports_internal_consistency_status_and_decision():
    ident = _load_json("m34a_reference_identity.json")
    dec = _load_json("m34a_replication_decision.json")
    par = _load_json("m34a_numerical_parity.json")
    comp = _load_json("m34a_compliance_assessment.json")
    deps = _load_json("m34a_dependency_manifest.json")
    assets = _load_json("m34a_external_asset_inventory.json")
    rt = _load_json("m34a_runtime_resources.json")
    assert dec["final_principal_status"] == "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION"
    assert dec["exact_reference_identified"] is True
    assert dec["all_mandatory_criteria_met"] is False
    assert dec["k07_generated"] is False and dec["k07_ready_for_manual_execution"] is False
    assert dec["notebook_release_registry_updated"] is False
    assert dec["scientific_deviations_applied"] == []
    assert len(dec["compliance_blockers"]) >= 5
    assert par["deterministic_math_all_checks_passed"] is True
    assert par["max_abs_numeric_error"] <= 1e-10
    assert par["source_constant_checks"]["all_source_constant_checks_passed"] is True
    assert par["overall_reproduction_parity_status"] == "BLOCKED"
    assert comp["any_material_compliance_blocker"] is True
    assert comp["status_counts"]["STATIC_PASS"] >= 1
    assert any(d["package"] == "tabpfn" and d["policy_decision"].startswith("BLOCKED") for d in deps["dependencies"])
    assert any(d["package"] == "survivalpfn" and d["policy_decision"].startswith("BLOCKED") for d in deps["dependencies"])
    assert any(a["asset_id"] == "competition_data" and a["status"] == "AUTHORIZED_EXISTING_COMPETITION_DATA" for a in assets["assets"])
    assert any(a["asset_id"] == "survivalpfn_v0_1_offline" and a["local_checkpoint_sha256_matches"] is True for a in assets["assets"])
    assert any(a["asset_id"] == "tabpfn_v2_models" and a["status"] == "BLOCKED_LICENSE_AND_ASSET_CLEARANCE" for a in assets["assets"])
    assert rt["privacy_scan"]["clean"] is True
    assert rt["within_wall_budget"] is True and rt["within_target_rss"] is True
    assert rt["third_party_notebook_executed_or_imported"] is False
    assert rt["no_local_full_data_training"] is True


def test_required_reports_exist_are_complete_and_privacy_clean():
    for rel in M34A_REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
        text = p.read_text(encoding="utf-8")
        assert PATIENT_HEX_RE.search(text) is None, rel
        assert all(ord(ch) >= 32 or ch in "\t\n\r" for ch in text), rel
        assert "github_pat_" not in text and "BEGIN PRIVATE KEY" not in text, rel
    md = (ROOT / "reports/M34A_competitive_reference_replication.md").read_text(encoding="utf-8")
    for heading in (
        "Executive completion answers", "Stage A", "Stage B", "Stage C", "Stage D", "Stage E", "Stage F",
    ):
        assert heading in md, heading
    manual = (ROOT / "reports/m34a_manual_kaggle_instructions.md").read_text(encoding="utf-8")
    for phrase in ("BLOCKED", "CPU", "Internet", "Install dependencies", "M34A-EX-01", "survivalpfn_v0.1.pt", "Prior Labs License 1.1", "submission.csv"):
        assert phrase in manual, phrase


def test_no_k07_notebook_or_release_registry_change_was_generated():
    assert not (ROOT / "notebooks/releases/k07_competitive_reference_replication.ipynb").exists()
    # The M34A decision explicitly records no K07 generation and no registry update.
    dec = _load_json("m34a_replication_decision.json")
    assert dec["k07_path_if_future_authorized"] == "notebooks/releases/k07_competitive_reference_replication.ipynb"
    assert dec["k07_generated"] is False and dec["notebook_release_registry_updated"] is False
    # Untracked reference notebook remains outside committed paths and has exact expected hash.
    assert sha256_file(ROOT / M34A_REFERENCE_NOTEBOOK_PATH) == M34A_REFERENCE_SHA256
    assert not (ROOT / "submission.csv").exists()


def test_report_generation_is_deterministic_except_runtime_telemetry():
    cfg, _ = load_config(repo_root=ROOT)
    a = run_m34a_audit(repo_root=ROOT, write_reports=False)
    b = run_m34a_audit(repo_root=ROOT, write_reports=False)
    assert a["final_status"] == b["final_status"] == "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION"
    assert a["implementation_combined_sha256"] == b["implementation_combined_sha256"]
    # deterministic core payloads (runtime telemetry excluded)
    assert a["numerical_parity"] == b["numerical_parity"]
    # Reports on disk agree with the latest deterministic audit outputs.
    comp = _load_json("m34a_compliance_assessment.json")
    assert comp["config_sha256"] == M34A_CONFIG_SHA256
    assert comp["implementation_combined_sha256"] == a["implementation_combined_sha256"]
