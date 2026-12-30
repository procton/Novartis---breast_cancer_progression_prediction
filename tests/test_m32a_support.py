from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import pytest

from novartis_pfs.m32a import data as D
from novartis_pfs.m32a.config import (
    ALLOWED_STATUSES,
    DELIVERABLE_PATHS,
    M32A_CONFIG_FILE_SHA256,
    M32A_CONFIG_PATH,
    M32A_STATUS,
    M32AConfigError,
    canonical_json,
    implementation_fingerprint,
    load_m32a_config,
)
from novartis_pfs.m32a.diagnostics import (
    KERNELS,
    _cox_loss_and_grad,
    _pairwise_loss_and_grad,
    run_synthetic_diagnostics,
)
from novartis_pfs.m32a.reports import (
    RUBRIC_CANDIDATES,
    RUBRIC_WEIGHTS,
    _compute_candidate_totals,
    _normalized_sensitivity_weights,
)
from novartis_pfs.m32a.reports import (
    build_cpu_gpu_feasibility,
    build_kernel_comparison,
    build_primary_sources,
    build_public_component_inventory,
    build_ranked_opportunities,
    select_final_status,
)
from novartis_pfs.m32a.runtime_diagnostic import RUNTIME_DIAGNOSTIC_SCRIPT

ROOT = Path(__file__).resolve().parents[1]


def test_m32a_config_locking_scope_and_mutation_rejection():
    cfg, sha = load_m32a_config(ROOT, M32A_CONFIG_PATH)
    assert sha == M32A_CONFIG_FILE_SHA256
    assert cfg["milestone"] == "M32A"
    assert cfg["starting_checkpoint"] == "13ef8ab7f1bba74ba7506fb553766807b87f647d"
    assert tuple(cfg["allowed_statuses"]) == ALLOWED_STATUSES
    assert cfg["status_precedence"][0]["status"] == "M32A_BLOCKED"
    assert cfg["scope"]["cpu_only"] is True
    assert cfg["scope"]["no_new_dependencies"] is True
    assert cfg["scope"]["no_real_patient_training"] is True
    assert cfg["scope"]["no_external_asset_download_or_execution"] is True
    assert cfg["rubric"]["predeclared_before_scoring"] is True
    assert cfg["rubric"]["hard_blocker_override"] is True
    assert sum(cfg["rubric"]["criteria_weights"].values()) == 100
    assert cfg["proposed_protocol"]["max_materially_distinct_hypotheses"] <= 3
    assert tuple(cfg["deliverable_paths"]) == DELIVERABLE_PATHS
    mutated = copy.deepcopy(cfg)
    mutated["scope"]["cpu_only"] = False
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m32a.json"
        p.write_text(canonical_json(mutated), encoding="utf-8")
        with pytest.raises(M32AConfigError):
            load_m32a_config(ROOT, p)
    mutated2 = copy.deepcopy(cfg)
    mutated2["allowed_statuses"] = ["M32A_BLOCKED"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m32a2.json"
        p.write_text(canonical_json(mutated2), encoding="utf-8")
        with pytest.raises(M32AConfigError):
            load_m32a_config(ROOT, p)


def test_m32a_curated_data_schema_coverage_and_safety():
    assert len(D.PUBLIC_COMPONENTS) == 21
    for comp in D.PUBLIC_COMPONENTS:
        for field in ("component_id", "family", "public_notebooks", "license_status", "native_runtime_status", "m32a_disposition"):
            assert comp.get(field), (comp.get("component_id"), field)
    assert set(D.CORE_MODEL_ORDER) == set(D.MODEL_ASSESSMENTS)
    for mid in D.CORE_MODEL_ORDER:
        m = D.MODEL_ASSESSMENTS[mid]
        for field in (
            "model_family", "code_license", "weight_license", "license_urls", "required_packages",
            "local_environment_presence", "native_profile_presence", "cpu_feasibility", "gpu_requirement",
            "historical_project_evidence", "public_notebook_usage", "material_differences",
            "hard_blocker", "model_status", "recommended_next_action",
        ):
            assert m.get(field) not in (None, "", []), (mid, field)
    assert len(D.ADDITIONAL_MODELS) == 6 and len(set(D.ADDITIONAL_MODELS)) == 6
    assert all(m in D.MODEL_ASSESSMENTS for m in D.ADDITIONAL_MODELS)
    assert len(D.DEPENDENCY_ROWS) == 17
    assert len(D.SURVIVAL_TARGET_ROWS) == 19
    assert len(D.LICENSE_MATRIX_ROWS) == 12
    assert len(D.PRIMARY_SOURCES) == 30
    assert len(D.M32B_HYPOTHESES) == 3
    assert all(h["status"].startswith("PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED") for h in D.M32B_HYPOTHESES)
    # Local environments are observed read-only; no dependency modification claims.
    assert {e["environment_id"] for e in D.LOCAL_ENVIRONMENTS} == {
        "MAIN_VENV", "M8A_ISOLATED_VENV", "M8B_CPU_ISOLATED_VENV",
        "K04_1_NATIVE_PROFILE_VENV", "K04_1A_NATIVE_PROFILE_VENV",
    }
    m8b = next(e for e in D.LOCAL_ENVIRONMENTS if e["environment_id"] == "M8B_CPU_ISOLATED_VENV")
    assert m8b["packages"]["catboost"] == "1.2.10"
    # TabPFN licensing and non-commercial blockers explicitly captured.
    tab = D.MODEL_ASSESSMENTS["TABPFN_V2"]
    assert tab["model_status"] == "M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE"
    assert "Prior Labs License 1.1" in tab["weight_license"]
    assert D.MODEL_ASSESSMENTS["TABPFN_V35"]["model_status"] == "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE"
    assert D.MODEL_ASSESSMENTS["CATBOOST_1_2_10"]["code_license"] == "Apache-2.0"
    assert D.MODEL_ASSESSMENTS["SURVIVALPFN_V01"]["model_status"] == "M32A_MODEL_ALREADY_EVALUATED_NEGATIVE"


def test_m32a_synthetic_diagnostics_kernels_preprocessing_objectives_and_probe():
    diag = run_synthetic_diagnostics(repo_root=ROOT)
    assert diag["synthetic_only_no_real_patient_data"] is True
    assert diag["no_new_dependencies_installed"] is True
    for name, info in diag["kernels"].items():
        assert info["psd_tolerance_1e_8"] is True, name
        assert info["symmetric"] is True and info["finite"] is True
    assert diag["m16_2_poly2_equivalence_max_abs_diff"] <= 1e-12
    assert diag["centering_equivalence_max_abs_diff"] <= 1e-12
    assert diag["m16_2_missing_kernel_differences"]["poly3"]["implemented_in_m16_2"] is False
    assert diag["m16_2_missing_kernel_differences"]["rbf"]["max_abs_diff_vs_m16_2_poly2"] > 1.0
    assert diag["m16_2_missing_kernel_differences"]["additive_pair"]["max_abs_diff_vs_m16_2_poly2"] > 0.1
    rg = diag["rank_gaussian_comparison"]
    assert rg["train_max_abs_diff"] > 0.01
    assert rg["query_max_abs_diff"] > 0.01
    assert rg["public_uses_raw_columns_before_encoding"] is True
    assert diag["transductive_rank01_batch_dependence"]["max_abs_change_in_existing_rows_after_appending_batch"] > 0.1
    assert diag["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"] is True
    assert diag["objective_gradient_checks"]["breslow_cox_finite_difference_max_error"] < 1e-5
    assert diag["objective_gradient_checks"]["pairwise_softplus_finite_difference_max_error"] < 1e-5
    probe = diag["catboost_synthetic_probe"]
    assert probe["status"] == "PASS_SYNTHETIC_ONLY"
    assert probe["real_patient_data_used"] is False
    assert probe["network_used"] is False
    assert probe["package_installation"] is False
    assert probe["cox_risk_corr_true_risk"] > 0.5
    assert probe["aft_negative_time_corr_true_risk"] > 0.5
    assert probe["classifier_proba_corr_true_risk"] > 0.3
    # Objective functions are finite at nonzero beta and sign-consistent.
    import numpy as np

    rng = np.random.default_rng(7)
    Z = rng.normal(size=(12, 3))
    T = rng.uniform(0.5, 5.0, size=12)
    E = rng.integers(0, 2, size=12)
    E[0] = 1
    loss, grad = _cox_loss_and_grad(np.array([0.1, -0.2, 0.05]), Z, T, E, 0.05)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    ploss, pgrad, count = _pairwise_loss_and_grad(np.array([0.1, -0.2, 0.05]), Z, T, E, 0.02)
    assert np.isfinite(ploss) and np.isfinite(pgrad).all() and count > 0


def test_m32a_rubric_arithmetic_sensitivity_and_status_selection():
    assert sum(RUBRIC_WEIGHTS.values()) == 100
    assert len(RUBRIC_CANDIDATES) == 13
    for scenario in ("baseline", "native_runtime_doubled", "evidence_and_novelty_doubled", "compliance_risk_penalized"):
        w = _normalized_sensitivity_weights(scenario)
        assert abs(sum(w.values()) - 100.0) <= 1e-9
        totals = _compute_candidate_totals(scenario)
        for c in RUBRIC_CANDIDATES:
            ratio = {k: float(c["scores"][k]) / float(RUBRIC_WEIGHTS[k]) for k in RUBRIC_WEIGHTS}
            expected = round(sum(w[k] * ratio[k] for k in RUBRIC_WEIGHTS), 6)
            assert totals[c["candidate_id"]] == pytest.approx(expected, abs=1e-6)
    diag = run_synthetic_diagnostics(repo_root=ROOT)
    fp = implementation_fingerprint()
    _, sha = load_m32a_config(ROOT, M32A_CONFIG_PATH)
    ranked = build_ranked_opportunities(sha, fp, external_verification_incomplete=True)
    assert ranked["status_selection"]["final_status"] == M32A_STATUS
    assert ranked["status_selection"]["status_token"] == M32A_STATUS
    by = {c["candidate_id"]: c for c in ranked["candidates"]}
    assert by["CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE"]["baseline_total"] == pytest.approx(71.0)
    assert by["KERNEL_METHODOLOGY_CORRECTION_SAFE"]["baseline_total"] == pytest.approx(68.0)
    assert by["TABPFN_V2"]["hard_blocker"] is True
    assert by["TABPFN_V2"]["model_status"] == "M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE"
    assert ranked["category_answers"]["best_immediately_executable_cpu"]["candidate_id"] == "KERNEL_METHODOLOGY_CORRECTION_SAFE"
    assert ranked["category_answers"]["best_conditional_dependency"]["candidate_id"] == "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE"
    assert ranked["category_answers"]["best_conditional_gpu"]["qualified"] is False
    assert ranked["category_answers"]["scientifically_interesting_but_blocked"]["candidate_id"] == "TABPFN_V2"
    assert ranked["sensitivity_rank_stability"]["top_non_blocked_candidate_by_scenario"]["baseline"] == "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE"
    # Direct status selector tests with synthetic inputs.
    minimal = []
    for c in RUBRIC_CANDIDATES:
        rec = {
            "candidate_id": c["candidate_id"],
            "total": float(sum(c["scores"].values())),
            "hard_blocker": c["hard_blocker"],
            "hard_blocker_reason": c["hard_blocker_reason"],
            "local_cpu_feasible": c["local_cpu_feasible"],
            "requires_gpu": c["requires_gpu"],
            "cpu_infeasible": c["cpu_infeasible"],
            "requires_owner_runtime_diagnostic": c["requires_owner_runtime_diagnostic"],
            "requires_new_optional_dependency_authorization": c["requires_new_optional_dependency_authorization"],
            "runtime_known": c["runtime_known"],
        }
        minimal.append(rec)
    assert select_final_status(minimal)["final_status"] == M32A_STATUS
    # If CatBoost runtime diagnostic were resolved and optional dependency authorized, status remains conditional dependency until score/qualification; simulate immediate opportunity instead.
    immediate = copy.deepcopy(minimal)
    for rec in immediate:
        if rec["candidate_id"] == "KERNEL_METHODOLOGY_CORRECTION_SAFE":
            rec["total"] = 72.0
    assert select_final_status(immediate)["final_status"] == "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED"
    # Hard-blocked high-score candidate must not become immediately executable.
    blocked_high = copy.deepcopy(minimal)
    for rec in blocked_high:
        if rec["candidate_id"] == "TABPFN_V2":
            rec["total"] = 95.0
    assert select_final_status(blocked_high)["final_status"] == M32A_STATUS
    # Without any qualifying candidate and complete external verification, returns no material opportunity.
    none = [r for r in minimal if r["candidate_id"] in ("SURVIVALPFN_V01", "TABICL_V2", "MITRA_V2", "SURVFM_0_2", "CARTE_0_0_26")]
    assert select_final_status(none, external_verification_incomplete=False)["final_status"] == "M32A_NO_MATERIAL_NEW_OPPORTUNITY"
    assert select_final_status(none, external_verification_incomplete=True)["final_status"] == "M32A_PARTIAL_EXTERNAL_VERIFICATION"


def test_m32a_runtime_diagnostic_script_standalone_read_only():
    assert "def main() -> int:" in RUNTIME_DIAGNOSTIC_SCRIPT
    for forbidden in ("pip install", "urllib.request", "requests.", "subprocess", "socket", "torch.load", "fit("):
        assert forbidden not in RUNTIME_DIAGNOSTIC_SCRIPT, forbidden
    assert Path(ROOT / "reports/m32a_kaggle_native_runtime_diagnostic.py").read_text(encoding="utf-8") == RUNTIME_DIAGNOSTIC_SCRIPT
    import subprocess
    import sys
    proc = subprocess.run(
        [sys.executable, str(ROOT / "reports/m32a_kaggle_native_runtime_diagnostic.py")],
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    payload = json.loads(proc.stdout)
    assert payload["schema_version"] == "m32a-kaggle-native-runtime-diagnostic-v1"
    assert payload["read_only"] is True
    assert payload["no_install_download_network_model_fit_or_config_change"] is True
    assert isinstance(payload["installed_distributions"], list)
    mods = payload["modules"]
    for key in ("numpy", "scipy", "pandas", "sklearn", "xgboost", "catboost", "torch", "tabpfn", "survivalpfn", "tabicl", "mitra_finetune", "tabdpt", "tabfm", "limix", "sap_rpt_1_oss", "survfm", "carte"):
        assert key in mods
        assert "matching_distributions" in mods[key]
        assert "apis" in mods[key]
    assert mods["numpy"]["imported"] is True
    assert mods["numpy"]["apis"]["linalg.eigh"] is True
    assert "environment" in payload and payload["environment"]["logical_cpu_count"] >= 1
    assert "sensitive_host_identifiers_omitted" in payload["environment"]
