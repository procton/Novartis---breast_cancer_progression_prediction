from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8a_foundation_models.json"
DATA_ROOT = REPO_ROOT / "data"

FROZEN_K03_CONFIG_SHA = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
FROZEN_K03_NOTEBOOK_SHA = "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421"
FROZEN_K02_NOTEBOOK_SHA = "589375af9602de014bd8bad66b64fe6989c0cf55200630e818924a38f46184ef"
FROZEN_K01_NOTEBOOK_SHA = "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f"
M8A_FILES = (
    "m8a_model_provenance_registry.json",
    "m8a_dependency_compatibility.json",
    "m8a_feasibility_results.json",
    "m8a_cv_results.json",
    "m8a_robustness_results.json",
    "m8a_complementarity.json",
    "m8a_recommended_shortlist.json",
    "M8A_foundation_model_research.md",
    "m8a_gpu_execution_plan.md",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _all_real_ids() -> set[str]:
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    return ids


def test_m8a_provenance_and_dependency_gate() -> None:
    prov = _load("m8a_model_provenance_registry.json")
    assert prov["schema_version"] == "m8a-model-provenance-registry-v1"
    assert prov["starting_checkpoint"] == "a6969d8cb51f98f4151f03c0d5074cf3d2a70598"
    sp = prov["candidates"]["SURVIVALPFN"]
    assert sp["source_revision"] == "cbf857878f4bed0116d6a724282fdcad52662ffd"
    assert sp["checkpoint"]["expected_sha256"] == "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
    assert sp["checkpoint"]["sha256_verified"] is True
    assert sp["licensing"]["source_code_license"] == "Apache-2.0"
    assert sp["licensing"]["checkpoint_license"] == "Apache-2.0"
    assert sp["competition_eligibility"]["status"] == "ELIGIBLE_PERMISSIVE_OPEN_SOURCE"
    assert sp["architecture_and_usage"]["native_censored_survival_understanding"] is True
    assert sp["architecture_and_usage"]["inductive_vs_transductive"].startswith("Inductive")
    sv = prov["candidates"]["SURVPFN"]
    assert sv["source_revision"] == "4f26fe31efd811f546a6a3a12acd28293828ca7e"
    assert sv["checkpoint"]["sha256_verified"] is True
    assert sv["licensing"]["source_code_license"] == sv["licensing"]["checkpoint_license"] == "MIT"
    assert "2-10" in sv["architecture_and_usage"]["supported_feature_dimensions"]
    tab = prov["candidates"]["TABICL_V2"]
    assert tab["source_revision"] == "cc0f8e375deb7f0de8452857fb9f7edfd15ab6c0"
    assert tab["checkpoint"]["sha256_verified"] is True
    assert tab["licensing"]["source_code_license"] == tab["licensing"]["checkpoint_license"] == "BSD-3-Clause"
    assert tab["architecture_and_usage"]["native_censored_survival_understanding"] is False
    tabpfn = prov["blocked_or_not_executed"]["TABPFN_V2"]
    assert tabpfn["status"] == "BLOCKED_PENDING_APPROVAL"
    assert tabpfn["download_or_execution_performed"] is False
    assert tabpfn["source_code_license"] == "Apache-2.0"
    assert "Prior Labs License 1.1" in tabpfn["checkpoint_weight_license"]
    assert "non-commercial" in tabpfn["reason"]
    trees = prov["blocked_or_not_executed"]["SURVIVAL_TREE_COMPARATORS"]
    assert trees["status"] == "BLOCKED_LOCAL_TOOLCHAIN"

    dep = _load("m8a_dependency_compatibility.json")
    assert dep["schema_version"] == "m8a-dependency-compatibility-v1"
    assert dep["main_accepted_environment_unchanged"]["isolated_from_research"] is True
    iso = dep["isolated_research_environment"]
    assert iso["available"] is True
    assert iso["python_version"] == "3.13.7"
    assert iso["packages"]["torch"] == "2.16.0+cpu"
    assert iso["packages"]["numpy"] == "2.5.5"
    assert iso["packages"]["pandas"] == "2.3.3"
    assert iso["packages"]["scipy"] == "1.18.1"
    assert iso["packages"]["scikit-learn"] == "1.8.0"
    assert iso["packages"]["scikit-survival"] is None
    assert iso["packages"]["survivalpfn"] == "0.1.0"
    assert iso["packages"]["tabicl"] == "2.2.1"
    assert iso["packages"]["tfmplayground"] == "0.0.1"
    assert iso["packages"]["pfns"] == "0.3.0"
    assert iso["upstream_pins"]["tfmplayground_source_commit"] == "4afd33e1c60928c8425ac979b9e1fd092ad0f216"
    assert dep["compatibility_matrix"]["tabpfn_v2"]["downloaded"] is False
    assert dep["compatibility_matrix"]["tabpfn_v2"]["status"] == "BLOCKED_PENDING_APPROVAL"
    assert dep["compatibility_matrix"]["survival_trees"]["status"] == "BLOCKED_LOCAL_TOOLCHAIN"
    assert dep["resource_policy"]["no_patient_data_transmitted"] is True
    assert dep["resource_policy"]["isolated_env_only"] is True


def test_m8a_feasibility_and_stage_a_smoke_evidence() -> None:
    feas = _load("m8a_feasibility_results.json")
    assert feas["schema_version"] == "m8a-feasibility-results-v1"
    assert feas["status"] == "PASS"
    smoke = feas["stage_a_synthetic_smoke"]
    assert smoke["status"] == "PASS"
    assert smoke["synthetic_only"] is True
    assert len(smoke["smoke_jobs"]) == 7
    for job in smoke["smoke_jobs"]:
        assert job["status"] == "PASS"
        assert job["worker_job_metadata"]["n_features"] > 0
        for conv in job["invariance_and_reproducibility"].values():
            assert conv["passed"] is True
            assert conv["all_finite"] is True
            assert conv["row_order_reversed_max_abs_diff"] == 0.0
            assert conv["repeat_inference_max_abs_diff"] == 0.0
            assert conv["batch_subset_max_abs_diff"] <= 1e-3
    fam = feas["model_family_feasibility"]
    assert fam["survivalpfn"]["feasibility"] == "EXECUTED_LOCALLY_CPU"
    assert fam["survpfn"]["feasibility"] == "EXECUTED_LOCALLY_CPU"
    assert fam["tabicl"]["feasibility"].startswith("EXECUTED_LOCALLY_CPU_COMPACT")
    assert fam["tabpfn_v2"]["feasibility"] == "BLOCKED_PENDING_APPROVAL"
    assert fam["survival_trees"]["feasibility"] == "BLOCKED_LOCAL_TOOLCHAIN"
    assert "max_num_features=100" in fam["survivalpfn"]["supported_feature_dimensions"]
    assert "2-10" in fam["survpfn"]["supported_feature_dimensions"]
    assert "774-782" in fam["tabicl"]["supported_context_size_local_validated"]
    assert "import_torch_seconds" in feas["measured_import_and_checkpoint_load_timings"]
    resources = feas["actual_fold_worker_resources"]
    assert len(resources) == 11
    for cid in (
        "TABICL_V2_PSEUDO_RMST730_COMPACT",
        "SURVIVALPFN_V01_COMPACT",
        "SURVPFN_NR_PCA8_COMPACT",
        "SURVPFN_NR_PCA8_TRANSFER",
        "COMP_DISCRETE_TIME_NN_COMPACT",
    ):
        assert resources[cid]["fold_artifact_count"] == 15
        assert all(0 < count <= 160 for count in resources[cid]["encoded_feature_counts"])
        assert resources[cid]["worker_peak_rss_kb"]["max"] > 0


def test_m8a_stage_b_and_c_cv_evidence() -> None:
    cv = _load("m8a_cv_results.json")
    assert cv["schema_version"] == "m8a-cv-results-v1"
    sb = cv["stage_b"]
    sc = cv["stage_c"]
    assert sb["status"] == "PASS"
    assert len(sb["candidates"]) == 11
    assert sb["confirmation_partition_used"] is False
    assert sb["full_fifteen_fold_aggregate_comparison_performed"] is False
    assert sb["k03_reference_same_folds"]["same_five_folds_k03_primary_mean"] == pytest.approx(
        0.6565124612100831, abs=1e-12
    )
    assert len(sb["k03_reference_same_folds"]["fold_scores"]) == 5
    for cid, summary in sb["candidates"].items():
        assert summary["status"] == "PASS", cid
        assert summary["primary_result"]["fold_count"] == 5
        assert summary["primary_result"]["all_folds_complete"] is True
        assert summary["primary_result"]["primary_mean_outer_fold_c_index"] < 0.6565124612100831
    assert sb["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]["primary_result"][
        "primary_mean_outer_fold_c_index"
    ] == pytest.approx(0.6435121419774984, abs=1e-12)
    assert sb["candidates"]["SURVIVALPFN_V01_COMPACT"]["primary_result"][
        "primary_mean_outer_fold_c_index"
    ] == pytest.approx(0.6108082159317506, abs=1e-12)
    assert len(sb["candidates"]["SURVIVALPFN_V01_COMPACT"]["risk_conversions"]) == 7

    assert sc["status"] == "PASS"
    assert sc["confirmation_partition_used"] is False
    assert len(sc["candidates"]) == 8
    assert sc["failures"] == {}
    assert sc["k03_reference_same_folds"]["primary_mean"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert len(sc["k03_reference_same_folds"]["fold_scores"]) == 15
    robust_tab = sc["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]
    assert robust_tab["status"] == "PASS"
    assert robust_tab["all_fifteen_folds_complete"] is True
    assert robust_tab["primary_mean_outer_fold_c_index"] == pytest.approx(0.642490582652651, abs=1e-12)
    assert robust_tab["delta_vs_k03_primary_mean"] == pytest.approx(-0.007436946589477911, abs=1e-12)
    bs = robust_tab["paired_bootstrap_vs_k03"]
    assert bs["bootstrap_replicates"] == 2000 and bs["valid_replicates"] == 2000
    assert bs["seed"] == 3201
    assert bs["comparison"]["bootstrap_delta_ci_95_low"] == pytest.approx(-0.01889222390741726, abs=1e-12)
    assert bs["comparison"]["bootstrap_delta_ci_95_high"] == pytest.approx(0.0039085943218436356, abs=1e-12)
    assert bs["comparison"]["bootstrap_probability_delta_gt_zero"] == pytest.approx(0.106, abs=1e-12)
    assert robust_tab["primary_result"]["fold_wins_over_k03"] == 4
    for cid, summary in sc["candidates"].items():
        assert summary["status"] == "PASS", cid
        assert summary["all_fifteen_folds_complete"] is True
        assert summary["fold_count"] == 15
        assert summary["delta_vs_k03_primary_mean"] < 0.0
        assert 0.5 < summary["primary_mean_outer_fold_c_index"] < 0.7
        assert summary["paired_bootstrap_vs_k03"]["valid_replicates"] == 2000
    sp = sc["candidates"]["SURVIVALPFN_V01_COMPACT"]
    assert sp["primary_mean_outer_fold_c_index"] == pytest.approx(0.607936658877536, abs=1e-12)
    assert set(sp["all_risk_conversion_variants"]) == {
        "neg_median", "neg_rmst_365", "neg_rmst_730", "neg_rmst_1095",
        "progression_prob_365", "progression_prob_730", "progression_prob_1095",
    }
    assert sp["all_risk_conversion_variants"]["neg_median"]["role"] == "primary_predeclared"
    assert sp["all_risk_conversion_variants"]["neg_rmst_365"]["role"] == "predeclared_exploratory_risk_conversion_variant"
    assert "neg_median" in sp["risk_conversion_notes"]
    pfn_surv = sc["candidates"]["SURVPFN_NR_PCA8_COMPACT"]
    assert pfn_surv["primary_mean_outer_fold_c_index"] == pytest.approx(0.600203168627334, abs=1e-12)
    assert "pseudo_observation_support_by_fold" not in pfn_surv
    tab_support = sc["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]
    assert len(tab_support["pseudo_observation_support_by_fold"]) == 15
    assert all(s["supported"] is True for s in tab_support["pseudo_observation_support_by_fold"])
    assert all(s["horizon_days"] == 730.0 for s in tab_support["pseudo_observation_support_by_fold"])
    assert all(s["min_at_risk_policy"] == 50 and s["min_events_policy"] == 20 for s in tab_support["pseudo_observation_support_by_fold"])


def test_m8a_robustness_and_complementarity_evidence() -> None:
    rob = _load("m8a_robustness_results.json")
    assert rob["schema_version"] == "m8a-robustness-results-v1"
    assert rob["status"] == "PASS"
    assert rob["failures"] == {}
    assert rob["scope"]["development_partition_only"] is True
    assert rob["scope"]["confirmation_partition_accessed"] is False
    assert rob["scope"]["outcomes_unchanged_in_all_scenarios"] is True
    assert rob["scope"]["clean_fitted_pipelines_reused_unchanged"] is True
    assert rob["scope"]["preprocessing_refit_on_stressed_validation"] is False
    assert len(rob["scenarios_evaluated"]) == 13
    expected_shortlist = {
        "TABICL_V2_PSEUDO_RMST730_COMPACT",
        "SURVIVALPFN_V01_COMPACT",
        "SURVPFN_NR_PCA8_COMPACT",
        "SURVPFN_NR_PCA8_TRANSFER",
        "COMP_DISCRETE_TIME_NN_COMPACT",
    }
    assert set(rob["candidates"]) == expected_shortlist
    cv = _load("m8a_cv_results.json")["stage_c"]["candidates"]
    assert rob["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]["clean_primary_c_index"] == pytest.approx(
        0.642490582652651, abs=1e-12
    )
    assert rob["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]["worst_stress_scenario"] == "K01_S_ECOG_DROPOUT"
    assert rob["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]["worst_stressed_primary_c_index"] == pytest.approx(
        0.638155, abs=1e-5
    )
    assert rob["candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]["mean_stressed_primary_c_index"] == pytest.approx(
        0.640991, abs=1e-5
    )
    assert rob["candidates"]["SURVIVALPFN_V01_COMPACT"]["worst_stress_scenario"] == "K01_S_ECOG_BASELINE_ONLY"
    assert rob["candidates"]["SURVPFN_NR_PCA8_TRANSFER"]["worst_stress_scenario"] == "S05e_prior_history_absent"
    assert rob["candidates"]["SURVPFN_NR_PCA8_TRANSFER"]["worst_stressed_delta"] == pytest.approx(
        -0.022787, abs=1e-5
    )
    assert rob["candidates"]["COMP_DISCRETE_TIME_NN_COMPACT"]["worst_stress_scenario"] == "S02_75pct"
    for cid, block in rob["candidates"].items():
        assert block["status"] == "PASS"
        assert block["fold_count"] == 15
        assert set(block["scenarios"]) == set(rob["scenarios_evaluated"])
        assert block["clean_primary_c_index"] == pytest.approx(cv[cid]["primary_mean_outer_fold_c_index"], abs=1e-12)
        assert block["clean_stage_c_primary_matches"] is True
        for sid, sc in block["scenarios"].items():
            assert sc["fold_count"] == 15
            assert sc["outcomes_unchanged"] is True
            assert sc["clean_fitted_pipeline_reused"] is True
            assert sc["preprocessing_refit_on_stress"] is False
            if sc["invariant_required"]:
                assert sc["all_folds_predictions_identical_to_clean"] is True
        assert block["scenarios"]["S01"]["all_folds_predictions_identical_to_clean"] is True
        assert block["scenarios"]["S04"]["all_folds_predictions_identical_to_clean"] is True

    comp = _load("m8a_complementarity.json")
    assert comp["schema_version"] == "m8a-complementarity-v1"
    assert comp["status"] == "PASS"
    assert len(comp["stage_c_candidates"]) == 8
    ctab = comp["stage_c_candidates"]["TABICL_V2_PSEUDO_RMST730_COMPACT"]
    assert ctab["k03_ensemble_mean_spearman"] == pytest.approx(0.8680609196553497, abs=1e-12)
    assert ctab["references"]["k03_ensemble"]["valid_fold_count"] == 15
    assert ctab["k03_ensemble_mean_rank_disagreement"] == pytest.approx(0.1319390803446503, abs=1e-12)
    ctr = comp["stage_c_candidates"]["SURVPFN_NR_PCA8_TRANSFER"]
    assert ctr["k03_ensemble_mean_spearman"] == pytest.approx(0.5339910640845495, abs=1e-12)
    assert "no pooled raw OOF" in ctr["references"]["k03_ensemble"]["note"]
    for block in comp["stage_c_candidates"].values():
        for ref in block["references"].values():
            assert ref["fold_count"] == 15
            assert ref["valid_fold_count"] == 15


def test_m8a_recommended_shortlist_no_promotion_and_no_patient_ids() -> None:
    shortlist = _load("m8a_recommended_shortlist.json")
    assert shortlist["schema_version"] == "m8a-recommended-shortlist-v1"
    assert shortlist["status"].startswith("NO_CANDIDATE_PROMOTED")
    assert shortlist["k03_reference_deployment_champion"]["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    tiers = shortlist["recommended_tiers"]
    assert tiers["tier_1_primary_exploratory_foundation_candidate"][0]["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT"
    assert {c["candidate_id"] for c in tiers["tier_2_native_survival_foundation_research_candidates"]} == {
        "SURVIVALPFN_V01_COMPACT",
        "SURVPFN_NR_PCA8_COMPACT",
        "SURVPFN_NR_PCA8_TRANSFER",
    }
    assert tiers["tier_3_local_comparator"][0]["candidate_id"] == "COMP_DISCRETE_TIME_NN_COMPACT"
    assert shortlist["blocked_or_deferred"]["TABPFN_V2"]["status"] == "BLOCKED_PENDING_APPROVAL"
    assert shortlist["m8b_gpu_recommendation"]["preconditions"]
    # Preservation and no new Kaggle notebook/submission generated in M8A.
    assert _sha(REPO_ROOT / "configs" / "k03_calibration.json") == FROZEN_K03_CONFIG_SHA
    assert _sha(REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb") == FROZEN_K03_NOTEBOOK_SHA
    assert _sha(REPO_ROOT / "notebooks" / "k02_xgb_aft_ecog.ipynb") == FROZEN_K02_NOTEBOOK_SHA
    assert _sha(REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb") == FROZEN_K01_NOTEBOOK_SHA
    notebooks = sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks == [
        "k01_ecog_calibration.ipynb",
        "k02_xgb_aft_ecog.ipynb",
        "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert not (REPO_ROOT / "submission.csv").exists()
    # No real patient IDs in committed M8A artifacts/docs.
    if (DATA_ROOT / "train.csv").is_file():
        ids = _all_real_ids()
        assert len(ids) == 1152
        files = [CONFIG_PATH] + [REPORTS / name for name in M8A_FILES]
        for extra in ("AGENTS.md", "README.md", "docs/ARCHITECTURE.md", "docs/DECISIONS.md", "docs/EXPERIMENTS.md", "docs/STATUS.md", "docs/VALIDATION.md"):
            p = REPO_ROOT / extra
            if p.is_file():
                files.append(p)
        for path in files:
            text = path.read_text(encoding="utf-8")
            tokens = set(re.findall(r"\b[0-9a-f]{16}\b", text))
            assert not (tokens & ids), path.name
    # Required M8A docs mention no Kaggle execution/submission and blocked TabPFN.
    research = (REPORTS / "M8A_foundation_model_research.md").read_text(encoding="utf-8")
    gpu_plan = (REPORTS / "m8a_gpu_execution_plan.md").read_text(encoding="utf-8")
    for token in ("BLOCKED_PENDING_APPROVAL", "0.642491", "0.649927529242", "No Kaggle notebook", "K03 remains"):
        assert token in research
    for token in ("No Kaggle notebook", "BLOCKED_PENDING_APPROVAL", "device=\"cuda\"", "internet"):
        assert token in gpu_plan
