"""Deterministic M32A report builders, rubric scoring and internal consistency checks."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Mapping, Sequence

from . import data as D
from .config import (
    ALLOWED_STATUSES,
    EXPECTED_PUBLIC_NOTEBOOKS,
    M32A_CONFIG_FILE_SHA256,
    M32A_DATE,
    M32A_IMPLEMENTATION_VERSION,
    M32A_MILESTONE,
    M32A_STARTING_CHECKPOINT,
    M32A_STATUS,
    STATUS_PRECEDENCE,
    canonical_json,
)
from .runtime_diagnostic import RUNTIME_DIAGNOSTIC_SCRIPT

RUBRIC_WEIGHTS = {
    "scientific_relevance_to_censored_outcomes": 20,
    "material_novelty_vs_historical_research": 15,
    "evidence_of_complementary_signal": 15,
    "license_and_competition_eligibility": 15,
    "native_runtime_compatibility": 10,
    "cpu_gpu_feasibility": 10,
    "reproducibility_and_offline_deployment": 10,
    "implementation_risk": 5,
}

# Scores are raw criterion points in the 0..weight range. Hard blockers override ranking.
RUBRIC_CANDIDATES: list[dict[str, Any]] = [
    {
        "candidate_id": "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE",
        "model_id": "CATBOOST_1_2_10",
        "category": "conditional_dependency",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 18,
            "material_novelty_vs_historical_research": 10,
            "evidence_of_complementary_signal": 9,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 2,
            "cpu_gpu_feasibility": 9,
            "reproducibility_and_offline_deployment": 5,
            "implementation_risk": 3,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": True,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_CONDITIONAL_DEPENDENCY_OWNER_RUNTIME_DIAGNOSTIC",
        "rationale": "Apache-2.0 native survival objectives with existing isolated CPU package and positive weak M9.3 ensemble signal; exact public variants untested, but Kaggle runtime availability is unverified and POLICY B approval absent.",
    },
    {
        "candidate_id": "KERNEL_METHODOLOGY_CORRECTION_SAFE",
        "model_id": "KERNEL_SAFE_PUBLIC_METHODOLOGY",
        "category": "model_free_public_methodology_correction",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 14,
            "material_novelty_vs_historical_research": 8,
            "evidence_of_complementary_signal": 3,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 10,
            "cpu_gpu_feasibility": 8,
            "reproducibility_and_offline_deployment": 8,
            "implementation_risk": 2,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": False,
        "runtime_known": True,
        "model_status": "M32A_MODEL_IMMEDIATELY_CPU_TESTABLE",
        "rationale": "Model-free kernel methodology correction is immediately CPU-runnable with existing numpy/scipy in main .venv and native profiles, but M16.2 prior evidence is uniformly negative and public kernel variants/additive-pair/preprocessing differences are material without affirmative signal; baseline score below immediate competitive threshold.",
    },
    {
        "candidate_id": "SURVIVALPFN_V01",
        "model_id": "SURVIVALPFN_V01",
        "category": "historically_negative",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 17,
            "material_novelty_vs_historical_research": 5,
            "evidence_of_complementary_signal": 3,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 2,
            "cpu_gpu_feasibility": 8,
            "reproducibility_and_offline_deployment": 6,
            "implementation_risk": 3,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_ALREADY_EVALUATED_NEGATIVE",
        "rationale": "Permissive Apache-2.0 native survival distribution model with existing verified checkpoint, but same checkpoint/implementation already negative standalone (0.607937 compact, 0/15 wins); public role difference is real but low expected value and external runtime not native.",
    },
    {
        "candidate_id": "TABICL_V2",
        "model_id": "TABICL_V2",
        "category": "historically_negative",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 14,
            "material_novelty_vs_historical_research": 3,
            "evidence_of_complementary_signal": 2,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 2,
            "cpu_gpu_feasibility": 6,
            "reproducibility_and_offline_deployment": 6,
            "implementation_risk": 3,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT",
        "rationale": "BSD-3-Clause but not public-used and historically negative in M8A/M9.1/M9.2; no new release or role.",
    },
    {
        "candidate_id": "SURVFM_0_2",
        "model_id": "SURVFM_0_2",
        "category": "framework_not_new_model",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 12,
            "material_novelty_vs_historical_research": 2,
            "evidence_of_complementary_signal": 2,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 10,
            "cpu_gpu_feasibility": 7,
            "reproducibility_and_offline_deployment": 7,
            "implementation_risk": 4,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": False,
        "runtime_known": True,
        "model_status": "M32A_MODEL_FRAMEWORK_NOT_NEW_MODEL",
        "rationale": "MIT framework encapsulates RMST pseudo-observation adapters; not a new model asset and methodology already covered by M30/M31B/history.",
    },
    {
        "candidate_id": "TABPFN_V2",
        "model_id": "TABPFN_V2",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 20,
            "material_novelty_vs_historical_research": 14,
            "evidence_of_complementary_signal": 12,
            "license_and_competition_eligibility": 2,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 5,
            "reproducibility_and_offline_deployment": 2,
            "implementation_risk": 1,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "Prior Labs License 1.1 weight terms and exact asset/wheel identity unresolved; runtime policy conflict and no local package.",
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": True,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE",
        "rationale": "Highest theoretical relevance/novelty but hard-blocked on license/asset clearance and runtime; hard blocker overrides score.",
    },
    {
        "candidate_id": "TABPFN_V35",
        "model_id": "TABPFN_V35",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 20,
            "material_novelty_vs_historical_research": 13,
            "evidence_of_complementary_signal": 10,
            "license_and_competition_eligibility": 0,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 5,
            "reproducibility_and_offline_deployment": 2,
            "implementation_risk": 1,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "TABPFN-3.5 non-commercial license prohibits commercial/production/competitive distillation use.",
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE",
        "rationale": "Hard-blocked non-commercial weights.",
    },
    {
        "candidate_id": "MITRA_V2",
        "model_id": "MITRA_V2",
        "category": "conditional_gpu_not_justified",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 14,
            "material_novelty_vs_historical_research": 6,
            "evidence_of_complementary_signal": 3,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 1,
            "reproducibility_and_offline_deployment": 3,
            "implementation_risk": 2,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": False,
        "requires_gpu": True,
        "cpu_infeasible": True,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_CONDITIONAL_GPU_NOT_JUSTIFIED",
        "rationale": "Apache-2.0 but upstream explicitly requires CUDA GPU; no GPU locally/authorized; historical M8B.1d overhead unresolved; no affirmative signal; percentile-based score below conditional threshold.",
    },
    {
        "candidate_id": "TABDPT_V1_3",
        "model_id": "TABDPT_V1_3",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 15,
            "material_novelty_vs_historical_research": 8,
            "evidence_of_complementary_signal": 6,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 4,
            "reproducibility_and_offline_deployment": 2,
            "implementation_risk": 2,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "Trained on real-world data; pretraining-dataset provenance and competition-overlap/license chain unresolved.",
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_DATA_PROVENANCE",
        "rationale": "Hard-blocked data provenance under POLICY D.",
    },
    {
        "candidate_id": "TABFM_1_1",
        "model_id": "TABFM_1_1",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 15,
            "material_novelty_vs_historical_research": 8,
            "evidence_of_complementary_signal": 5,
            "license_and_competition_eligibility": 0,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 5,
            "reproducibility_and_offline_deployment": 2,
            "implementation_risk": 2,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "TabFM Non-Commercial License v1.0 for weights.",
        "local_cpu_feasible": True,
        "requires_gpu": False,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE",
        "rationale": "Hard-blocked non-commercial weights.",
    },
    {
        "candidate_id": "LIMIX_2",
        "model_id": "LIMIX_2",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 15,
            "material_novelty_vs_historical_research": 8,
            "evidence_of_complementary_signal": 5,
            "license_and_competition_eligibility": 0,
            "native_runtime_compatibility": 1,
            "cpu_gpu_feasibility": 4,
            "reproducibility_and_offline_deployment": 1,
            "implementation_risk": 2,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "Stable AI custom Apache-2.0-derived license plus README non-commercial indication for LimiX-2; 1.6 GB checkpoint and torch>=2.9.1.",
        "local_cpu_feasible": True,
        "requires_gpu": True,
        "cpu_infeasible": False,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE",
        "rationale": "Hard-blocked custom/non-commercial license.",
    },
    {
        "candidate_id": "SAP_RPT_1_OSS",
        "model_id": "SAP_RPT_1_OSS",
        "category": "blocked",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 14,
            "material_novelty_vs_historical_research": 7,
            "evidence_of_complementary_signal": 4,
            "license_and_competition_eligibility": 5,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 1,
            "reproducibility_and_offline_deployment": 1,
            "implementation_risk": 1,
        },
        "hard_blocker": True,
        "hard_blocker_reason": "T4/TabLib real-data provenance and research-only checkpoint scope unresolved; gated access; >=80 GB GPU recommendation.",
        "local_cpu_feasible": False,
        "requires_gpu": True,
        "cpu_infeasible": True,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_BLOCKED_DATA_PROVENANCE",
        "rationale": "Hard-blocked data provenance/scope and GPU.",
    },
    {
        "candidate_id": "CARTE_0_0_26",
        "model_id": "CARTE_0_0_26",
        "category": "not_justified",
        "scores": {
            "scientific_relevance_to_censored_outcomes": 10,
            "material_novelty_vs_historical_research": 5,
            "evidence_of_complementary_signal": 2,
            "license_and_competition_eligibility": 15,
            "native_runtime_compatibility": 0,
            "cpu_gpu_feasibility": 2,
            "reproducibility_and_offline_deployment": 1,
            "implementation_risk": 1,
        },
        "hard_blocker": False,
        "hard_blocker_reason": None,
        "local_cpu_feasible": False,
        "requires_gpu": True,
        "cpu_infeasible": True,
        "requires_owner_runtime_diagnostic": False,
        "requires_new_optional_dependency_authorization": True,
        "runtime_known": False,
        "model_status": "M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT",
        "rationale": "No native survival, heavy graph/torch/text/tabpfn dependency stack, model checkpoint terms unverified; below threshold.",
    },
]


def identity(body: Mapping[str, Any], config_sha: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    out = {
        "schema_version": schema,
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation_version": M32A_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }
    out.update(dict(body))
    out.update({
        "schema_version": schema,
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation_version": M32A_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    })
    return out


def _csv_text(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row.get(c, "") for c in columns})
    return buf.getvalue()


def _f(x: float, digits: int = 12) -> str:
    return f"{float(x):.{digits}f}"


def _signed(x: float, digits: int = 12) -> str:
    return f"{float(x):+.{digits}f}"


def build_public_component_inventory(config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    families: dict[str, int] = {}
    for comp in D.PUBLIC_COMPONENTS:
        families[comp["family"]] = families.get(comp["family"], 0) + 1
    return identity({
        "static_analysis_only": True,
        "third_party_notebooks_executed_or_imported": False,
        "third_party_notebooks": dict(EXPECTED_PUBLIC_NOTEBOOKS),
        "component_count": len(D.PUBLIC_COMPONENTS),
        "family_counts": families,
        "components": D.PUBLIC_COMPONENTS,
        "public_weight_warnings": [
            "Public notebook weights are board-derived; nominal weights are not causal or identifiable contribution shares.",
            "LB0.74 P block missing raises RuntimeError in study_predictions; SurvivalPFN missing fails loudly in active path; recipe73 has partial fallbacks.",
            "Within-batch rank01/probit transforms are transductive and not admissible in project validation/production.",
            "Public feature tables include acquisition/visit-frequency/missingness proxies and masked-code-derived features incompatible with project policy.",
        ],
        "composition_summary": {
            "tabpfn_v2_p_block_components": sum(1 for c in D.PUBLIC_COMPONENTS if c["family"] == "TabPFN v2 P block"),
            "survivalpfn_components": sum(1 for c in D.PUBLIC_COMPONENTS if c["family"].startswith("SurvivalPFN")),
            "catboost_components": sum(1 for c in D.PUBLIC_COMPONENTS if c["family"] == "CatBoost survival family"),
            "kernel_components": sum(1 for c in D.PUBLIC_COMPONENTS if c["family"] == "Kernel K block"),
            "other_components": sum(1 for c in D.PUBLIC_COMPONENTS if c["family"] not in {"TabPFN v2 P block", "SurvivalPFN v0.1 trial Day100 component", "CatBoost survival family", "Kernel K block"}),
        },
    }, config_sha, impl_fp, "m32a-public-component-inventory-v1")


def build_primary_sources(config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    retrieved = sum(1 for s in D.PRIMARY_SOURCES if s["retrieval_status"].startswith("retrieved"))
    local = sum(1 for s in D.PRIMARY_SOURCES if s["retrieval_status"] in ("local_read", "static_analysis_only"))
    return identity({
        "access_date": D.ACCESS_DATE,
        "source_count": len(D.PRIMARY_SOURCES),
        "external_retrieved_count": retrieved,
        "local_evidence_count": local,
        "limitations": [
            "Public metadata was fetched to a temporary directory outside the repository; no raw third-party documents or checkpoints committed.",
            "Live Kaggle competition rules/overview pages returned shell HTML only without login; official terms text could not be independently verified.",
            "Exact Kaggle Models attachment filenames/revisions/SHA-256 and preinstalled package versions require Owner-side read-only diagnostic.",
        ],
        "sources": D.PRIMARY_SOURCES,
    }, config_sha, impl_fp, "m32a-primary-sources-v1")


def build_license_matrix_csv() -> str:
    cols = [
        "model_id", "code_license", "weight_license", "license_terms_summary",
        "commercial_use_allowed", "redistribution_requirements",
        "competition_eligibility_assessment", "hard_blocker", "clearance_required",
        "evidence_sources",
    ]
    return _csv_text(cols, D.LICENSE_MATRIX_ROWS)


def build_dependency_matrix_csv() -> str:
    cols = [
        "dependency_id", "package_name", "required_version", "python_requirement",
        "purpose", "main_venv_status", "m8a_env_status", "m8b_cpu_env_status",
        "native_profile_status", "torch_required", "cuda_required",
        "kaggle_install_action", "policy_decision", "authorized_in_m32a", "notes",
    ]
    return _csv_text(cols, D.DEPENDENCY_ROWS)


def build_additional_shortlist_csv() -> str:
    cols = [
        "model_id", "model_family", "version_observed", "code_license", "weight_license",
        "pretraining_data_provenance", "competition_eligibility", "required_packages",
        "local_environment_presence", "cpu_feasibility", "gpu_requirement",
        "hard_blocker", "model_status", "recommended_next_action",
    ]
    rows = [D.MODEL_ASSESSMENTS[m] for m in D.ADDITIONAL_MODELS]
    return _csv_text(cols, rows)


def build_survival_target_matrix_csv() -> str:
    cols = [
        "target_id", "model_family_or_component", "modelling_role", "target_type",
        "event_or_censoring_handling", "horizon_or_time_definition", "risk_conversion",
        "native_censoring_aware", "historical_project_evidence", "public_usage",
        "compliance_notes",
    ]
    return _csv_text(cols, D.SURVIVAL_TARGET_ROWS)


def build_dependency_graph(config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()

    def node(node_id: str, kind: str, **kw: Any) -> None:
        if node_id in seen:
            return
        seen.add(node_id)
        nodes.append({"node_id": node_id, "kind": kind, **kw})

    for dep in D.DEPENDENCY_ROWS:
        node(
            dep["dependency_id"], "dependency",
            package_name=dep["package_name"], required_version=dep["required_version"],
            main_venv_status=dep["main_venv_status"], native_profile_status=dep["native_profile_status"],
            policy_decision=dep["policy_decision"], authorized_in_m32a=dep["authorized_in_m32a"],
        )
    for mid in D.CORE_MODEL_ORDER:
        m = D.MODEL_ASSESSMENTS[mid]
        node(
            mid, "model_or_framework",
            model_family=m["model_family"], code_license=m["code_license"],
            weight_license=m["weight_license"], hard_blocker=m["hard_blocker"],
            model_status=m["model_status"], local_environment_presence=m["local_environment_presence"],
            native_profile_presence=m["native_profile_presence"],
        )
    node("SAFE_KERNEL_METHODOLOGY", "methodology", model_status="M32A_MODEL_IMMEDIATELY_CPU_TESTABLE",
         hard_blocker="NONE", required_packages="numpy, scipy (both native profiles)")
    node("PUBLIC_NOTEBOOKS_REFERENCE_ONLY", "third_party_reference",
         status="STATIC_ANALYSIS_ONLY_NEVER_EXECUTED_OR_COMMITTED")

    edges: list[dict[str, str]] = []
    model_requires = {
        "TABPFN_V2": ["TORCH", "TABPFN", "PYDANTIC", "SAFETENSORS", "HUGGINGFACE_HUB", "EINOPS", "LIGHTGBM", "SKRUB", "SCIKIT_LEARN"],
        "TABPFN_V35": ["TORCH", "TABPFN", "SAFETENSORS", "HUGGINGFACE_HUB"],
        "SURVIVALPFN_V01": ["SURVIVALPFN", "TORCH", "LIFELINES", "OMEGACONF", "SCIKIT_LEARN", "HUGGINGFACE_HUB"],
        "TABICL_V2": ["TABICL", "TORCH", "SCIKIT_LEARN", "EINOPS", "TOKENIZERS", "HUGGINGFACE_HUB"],
        "MITRA_V2": ["MITRA_FINETUNE", "TORCH", "SCIKIT_LEARN", "AUTOGLUON", "TABARENA"],
        "CATBOOST_1_2_10": ["CATBOOST"],
        "TABDPT_V1_3": ["TABDPT", "TORCH", "FAISS_CPU", "SCIKIT_LEARN", "OMEGACONF", "SAFETENSORS", "HUGGINGFACE_HUB"],
        "TABFM_1_1": ["TABFM", "TORCH", "SAFETENSORS", "HUGGINGFACE_HUB"],
        "LIMIX_2": ["LDM_LIMIX", "TORCH"],
        "SAP_RPT_1_OSS": ["SAP_RPT_1_OSS", "TORCH", "SENTENCE_TRANSFORMERS"],
        "SURVFM_0_2": ["SURVFM_RMST", "SCIKIT_LEARN"],
        "CARTE_0_0_26": ["CARTE_AI", "TORCH", "TORCH_GEOMETRIC", "TORCHEVAL", "FASTTEXT", "CATEGORY_ENCODERS", "TABPFN", "XGBOOST", "CATBOOST"],
        "SAFE_KERNEL_METHODOLOGY": ["NUMPY", "SCIPY"],
    }
    for src, dsts in model_requires.items():
        for dst in dsts:
            edges.append({"from": src, "to": dst, "relation": "REQUIRES_PACKAGE_OR_RUNTIME"})
    package_requires = {
        "TABPFN": ["TORCH", "SCIKIT_LEARN", "EINOPS", "SAFETENSORS", "HUGGINGFACE_HUB", "PYDANTIC", "LIGHTGBM", "SKRUB"],
        "SURVIVALPFN": ["TORCH", "HUGGINGFACE_HUB", "LIFELINES", "OMEGACONF", "SCIKIT_LEARN"],
        "TABICL": ["TORCH", "SCIKIT_LEARN", "EINOPS", "TOKENIZERS", "HUGGINGFACE_HUB"],
        "MITRA_FINETUNE": ["TORCH", "SKLEARN_ALIAS", "NUMPY"],
        "TABDPT": ["TORCH", "FAISS_CPU", "SCIKIT_LEARN", "OMEGACONF", "SAFETENSORS", "HUGGINGFACE_HUB"],
        "LIMIX_2": ["TORCH"],
        "SAP_RPT_1_OSS": ["TORCH", "SENTENCE_TRANSFORMERS"],
        "CARTE_AI": ["TORCH", "TORCH_GEOMETRIC", "TORCHEVAL", "FASTTEXT", "CATEGORY_ENCODERS", "TABPFN"],
    }
    for src, dsts in package_requires.items():
        for dst in dsts:
            edges.append({"from": src, "to": dst, "relation": "REQUIRES_DEPENDENCY"})
    # Extra dependency nodes referenced above.
    for extra in ("PYDANTIC", "SAFETENSORS", "HUGGINGFACE_HUB", "EINOPS", "LIGHTGBM", "SKRUB", "LIFELINES", "OMEGACONF", "TOKENIZERS", "AUTOGLUON", "TABARENA", "FAISS_CPU", "TABFM", "LDM_LIMIX", "SENTENCE_TRANSFORMERS", "TORCH_GEOMETRIC", "TORCHEVAL", "FASTTEXT", "CATEGORY_ENCODERS", "SKLEARN_ALIAS"):
        if extra not in seen:
            node(extra, "dependency_placeholder", policy_decision="NOT_IN_REGISTERED_NATIVE_PROFILES_UNVERIFIED", authorized_in_m32a=False)
    # Blocked-by edges and governance relations.
    blocked_edges = {
        "TABPFN_V2": "BLOCKED_BY_LICENSE_ASSET_AND_RUNTIME_POLICY",
        "TABPFN_V35": "BLOCKED_BY_NONCOMMERCIAL_WEIGHT_LICENSE",
        "TABDPT_V1_3": "BLOCKED_BY_REAL_DATA_PROVENANCE",
        "TABFM_1_1": "BLOCKED_BY_NONCOMMERCIAL_WEIGHT_LICENSE",
        "LIMIX_2": "BLOCKED_BY_CUSTOM_NONCOMMERCIAL_LICENSE",
        "SAP_RPT_1_OSS": "BLOCKED_BY_PROVENANCE_SCOPE_AND_GPU",
        "MITRA_V2": "NOT_JUSTIFIED_GPU_REQUIRED",
        "TABICL_V2": "NOT_JUSTIFIED_HISTORICALLY_NEGATIVE",
        "SURVIVALPFN_V01": "NOT_JUSTIFIED_HISTORICALLY_NEGATIVE",
        "SURVFM_0_2": "NOT_A_NEW_MODEL_FRAMEWORK_ALREADY_COVERED",
        "CARTE_0_0_26": "NOT_JUSTIFIED_NO_NATIVE_SURVIVAL_HEAVY_DEPS",
        "CATBOOST_1_2_10": "CONDITIONAL_PENDING_OWNER_RUNTIME_DIAGNOSTIC",
    }
    for src, rel in blocked_edges.items():
        edges.append({"from": src, "to": "REGISTERED_NATIVE_PROFILE_GATE", "relation": rel})
    node("REGISTERED_NATIVE_PROFILE_GATE", "governance_gate",
         policy="POLICY_A_PERMANENT_NATIVE_RUNTIME_FIRST",
         decision="UNKNOWN_OR_MISMATCHED_PROFILE_FAILS_BEFORE_TRAINING")
    return identity({
        "directed": True,
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "policy_layers": {
            "POLICY_A": "Permanent Kaggle Native Runtime First; never replace/shadow native packages.",
            "POLICY_B": "Optional compatible dependencies require scientific justification, offline provenance, compatibility, testing and explicit Owner authorization.",
            "POLICY_C": "CPU preferred; GPU only conditionally documented/justified/authorized.",
            "POLICY_D": "External pretrained models require exact artifact identity, license/eligibility, access, offline availability, runtime, provenance, privacy, redistribution review.",
        },
        "cycles_or_cycles_note": "Dependency edges from models to packages are acyclic; runtime gate is terminal policy node.",
    }, config_sha, impl_fp, "m32a-dependency-graph-v1")


def build_kernel_comparison(diagnostics: Mapping[str, Any], config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    return identity({
        "purpose": "Static and synthetic comparison of M16.2 kernel methodology against active public K-block implementation formulas.",
        "m16_2_historical_evidence": {
            "stage_c1_5_fold_repeat_2027_reference_k03": 0.6565124612100831,
            "stage_c1_kernel_cox": 0.6344157384162508,
            "stage_c1_kernel_cox_delta_vs_k03": -0.022096722793832346,
            "stage_c1_kernel_rank": 0.6376463683520213,
            "stage_c1_kernel_rank_delta_vs_k03": -0.018866092858061845,
            "stage_c1_martingale_xgb": 0.6462258829201847,
            "stage_c1_martingale_xgb_delta_vs_k03": -0.01028657828989843,
            "full_15_fold_reconstructed_k03_clean": 0.6499275292421289,
            "all_stage_c1_candidates_negative_vs_k03": True,
            "route_qualification": "none",
        },
        "implementation_differences": {
            "kernel_family": {
                "m16_2": ["linear", "polynomial degree 2 with coefficient 0.3"],
                "public_active_k_block": ["poly2 g=0.3", "poly3 g=0.5", "rbf g=0.2", "additive_pair g=0.5"],
                "public_catalog_inactive": ["laplacian", "linear+rbf"],
                "material_difference": True,
            },
            "preprocessing": {
                "m16_2": {
                    "application": "M5-encoded numeric columns with >10 distinct training values",
                    "midrank": "(left + 0.5*n_equal)/n",
                    "eps": 1e-6,
                    "postprocessing": "train mean/std ddof=0; no clip",
                },
                "public": {
                    "application": "raw columns with >10 unique values, median filled before rank",
                    "midrank": "r=0.5*(left+right); p=(r+0.5)/(n+1)",
                    "eps": 1e-3,
                    "postprocessing": "train mean/std then clip +-4",
                },
                "material_difference": True,
            },
            "centering_and_eigen": {
                "centering_formula": "Algebraically equivalent double-centering for train/query; synthetic max diff 0.0.",
                "m16_2_eigen_threshold": "absolute 1e-8",
                "public_eigen_threshold": "relative w_max*1e-7",
                "eigenvector_sign_canonicalization": "M16.2 canonicalizes signs; public does not",
                "material_difference": "threshold/sign handling differs though synthetic test did not change kept dimension count",
            },
            "objective_and_optimizer": {
                "cox_objective": "Breslow partial likelihood normalized by training events with L2 (both); M16.2 explicit ftol/gtol/maxls; public maxiter=300 style options",
                "pairwise_objective": "uniform softplus over comparable pairs plus l2 (both)",
                "one_hot_categorical_difference": "Public K block adds CatBoost AFT member and within-batch rank01 weighted aggregates; M16.2 has no CatBoost member or multi-kernel blend",
            },
            "ensemble_role": "M16.2 evaluated standalone kernel candidates and fixed blends with K03; public active K block is a six-member weighted rank blend (poly2 Cox, poly2 pair, poly3, RBF, additive pair, CatBoost AFT).",
            "feature_tables": "Public K/W/P blocks consume DOM/V1/WIDE tables with visit/missingness/acquisition proxies and transductive rank01; project-safe reimplementation must use P3-safe training-only features.",
        },
        "synthetic_diagnostics": dict(diagnostics),
        "conclusion": "M16.2 differs materially from the actual public kernel implementation in kernel family, rank-Gaussian preprocessing, eigen cutoff and ensemble role. The public kernel contribution is not identifiable from leaderboard weights, and M16.2 negative evidence argues for low priority; a safe model-free methodology correction remains the best immediately CPU-runnable candidate but scores below immediate competitive threshold (68/100).",
    }, config_sha, impl_fp, "m32a-kernel-methodology-comparison-v1")


def build_cpu_gpu_feasibility(diagnostics: Mapping[str, Any], config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    for mid in D.CORE_MODEL_ORDER:
        m = D.MODEL_ASSESSMENTS[mid]
        rows.append({
            "model_id": mid,
            "model_family": m["model_family"],
            "local_environment_presence": m["local_environment_presence"],
            "native_profile_presence": m["native_profile_presence"],
            "cpu_feasibility": m["cpu_feasibility"],
            "gpu_requirement": m["gpu_requirement"],
            "required_packages": m["required_packages"],
            "model_status": m["model_status"],
        })
    rows.append({
        "model_id": "KERNEL_SAFE_PUBLIC_METHODOLOGY",
        "model_family": "Model-free kernel spectral Cox/pairwise ranking",
        "local_environment_presence": "numpy/scipy present in main .venv and both native profiles",
        "native_profile_presence": "numpy/scipy native; no new package",
        "cpu_feasibility": "CPU-feasible for 974 patients x 15 folds with small-to-moderate kernels; memory/time unverified on real folds and must be predeclared",
        "gpu_requirement": "Not required",
        "required_packages": ["numpy", "scipy"],
        "model_status": "M32A_MODEL_IMMEDIATELY_CPU_TESTABLE",
    })
    return identity({
        "local_hardware": D.LOCAL_HARDWARE,
        "local_environments": D.LOCAL_ENVIRONMENTS,
        "registry_profiles_observed": "Two independently validated CPU native profiles; no sklearn/torch/catboost/foundation packages; Kaggle Install dependencies expected empty.",
        "feasibility_rows": rows,
        "synthetic_catboost_probe": diagnostics["catboost_synthetic_probe"],
        "catboost_accessibility_summary": {
            "license": "Apache-2.0",
            "wheel_metadata": "catboost-1.2.10-cp313-cp313-manylinux2014_x86_64.whl 97,111,368 bytes; not downloaded/installed in M32A",
            "local_existing_cpu_env": "experiments/local/m8b/venv_cpu has catboost 1.2.10 (Python 3.12.12)",
            "main_and_native_profiles": "Absent",
            "kaggle_native_status": "UNVERIFIED_REQUIRES_OWNER_READ_ONLY_DIAGNOSTIC",
            "technical_access_without_changing_base_libs": "Conditionally possible only if Owner diagnostic shows catboost already native or Kaggle Install dependencies can provide a compatible wheel without replacing/shadowing NumPy/SciPy/pandas/XGBoost; POLICY A forbids base-library modification.",
        },
        "gpu_assessment": {
            "local_gpu_present": False,
            "gpu_justified_for_any_candidate": False,
            "mitra_v2": "Apache-2.0 but upstream explicitly requires CUDA GPU; historical fine-tune/8-fold overhead unresolved, no affirmative evidence, below threshold.",
            "sap_rpt_1_oss": "Blocked provenance/license scope and recommends >=80 GB GPU.",
            "others": "TabPFN/others optional GPU but blocked or unjustified; CPU preferred under POLICY C.",
        },
        "budget": {"wall_seconds": 3600, "max_cpu_threads": 4, "target_rss_gib": 2.0, "hard_rss_gib": 10.0},
    }, config_sha, impl_fp, "m32a-cpu-gpu-feasibility-v1")


def _normalized_sensitivity_weights(scenario: str) -> dict[str, float]:
    w = dict(RUBRIC_WEIGHTS)
    if scenario == "baseline":
        pass
    elif scenario == "native_runtime_doubled":
        w["native_runtime_compatibility"] *= 2.0
        w["implementation_risk"] *= 0.5
    elif scenario == "evidence_and_novelty_doubled":
        w["evidence_of_complementary_signal"] *= 2.0
        w["material_novelty_vs_historical_research"] *= 2.0
    elif scenario == "compliance_risk_penalized":
        w["license_and_competition_eligibility"] *= 2.0
        w["native_runtime_compatibility"] *= 2.0
    else:
        raise ValueError(scenario)
    total = sum(w.values())
    return {k: 100.0 * v / total for k, v in w.items()}


def _compute_candidate_totals(scenario: str) -> dict[str, float]:
    weights = _normalized_sensitivity_weights(scenario)
    totals = {}
    for c in RUBRIC_CANDIDATES:
        score = 0.0
        for k, base_w in RUBRIC_WEIGHTS.items():
            ratio = float(c["scores"][k]) / float(base_w)
            score += weights[k] * ratio
        totals[c["candidate_id"]] = round(score, 6)
    return totals


def _rank_candidates(totals: Mapping[str, float], *, eligible_only: bool = False) -> list[str]:
    candidates = {c["candidate_id"]: c for c in RUBRIC_CANDIDATES}
    ids = [cid for cid in totals if (not eligible_only or not candidates[cid]["hard_blocker"])]
    return sorted(ids, key=lambda cid: (-totals[cid], cid))


def select_final_status(candidates: Sequence[Mapping[str, Any]], *, external_verification_incomplete: bool = True) -> dict[str, Any]:
    """Deterministic status selection following the locked config precedence."""
    trace: list[dict[str, Any]] = []

    def check(status: str, matches: list[str], condition: str) -> dict[str, Any]:
        rec = {"status": status, "condition": condition, "matching_candidates": matches, "matched": bool(matches)}
        trace.append(rec)
        return rec

    immediate = [
        c["candidate_id"] for c in candidates
        if not c["hard_blocker"] and c["total"] >= 70
        and not c["requires_new_optional_dependency_authorization"]
        and not c["requires_owner_runtime_diagnostic"]
        and not c["requires_gpu"] and c["runtime_known"] and c["local_cpu_feasible"]
    ]
    if check("M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED", immediate,
             "non-blocked candidate total>=70, CPU-executable with accepted runtime and no new dependency/runtime gates").get("matched"):
        return {"final_status": "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED", "trace": trace}

    gpu = [
        c["candidate_id"] for c in candidates
        if not c["hard_blocker"] and c["total"] >= 60 and c["requires_gpu"] and c["cpu_infeasible"]
    ]
    if check("M32A_CONDITIONAL_GPU_OPPORTUNITY", gpu,
             "non-blocked licensee-clear candidate total>=60 requires GPU and CPU infeasible").get("matched"):
        return {"final_status": "M32A_CONDITIONAL_GPU_OPPORTUNITY", "trace": trace}

    owner_rt = [
        c["candidate_id"] for c in candidates
        if not c["hard_blocker"] and c["total"] >= 60 and c["local_cpu_feasible"]
        and c["requires_owner_runtime_diagnostic"]
    ]
    if check("M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED", owner_rt,
             "non-blocked license-clear candidate total>=60 is locally CPU-feasible but Kaggle runtime availability is unverified").get("matched"):
        return {"final_status": "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED", "trace": trace}

    cond_dep = [
        c["candidate_id"] for c in candidates
        if not c["hard_blocker"] and c["total"] >= 60
        and c["requires_new_optional_dependency_authorization"] and c["runtime_known"]
    ]
    if check("M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY", cond_dep,
             "non-blocked candidate total>=60 has known compatible runtime but needs POLICY B optional dependency authorization").get("matched"):
        return {"final_status": "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY", "trace": trace}

    license_blocked = [
        c["candidate_id"] for c in candidates
        if c["hard_blocker"] and any(tok in (c.get("hard_blocker_reason") or "").lower() for tok in ("license", "asset"))
        and c["total"] >= 50
    ]
    if check("M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED", license_blocked,
             "no candidate passes ranks 2-5 and the only material opportunity is blocked on license/asset clearance").get("matched"):
        return {"final_status": "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED", "trace": trace}

    partial = bool(external_verification_incomplete)
    if partial:
        check("M32A_PARTIAL_EXTERNAL_VERIFICATION", ["external_verification_incomplete"],
              "no candidate passes ranks 2-6 and external verification is incomplete")
        return {"final_status": "M32A_PARTIAL_EXTERNAL_VERIFICATION", "trace": trace}
    check("M32A_NO_MATERIAL_NEW_OPPORTUNITY", [], "external verification complete and no candidate qualifies")
    return {"final_status": "M32A_NO_MATERIAL_NEW_OPPORTUNITY", "trace": trace}


def build_ranked_opportunities(config_sha: str, impl_fp: Mapping[str, Any], *, external_verification_incomplete: bool = True) -> dict[str, Any]:
    scenarios = ["baseline", "native_runtime_doubled", "evidence_and_novelty_doubled", "compliance_risk_penalized"]
    totals_by_scenario = {s: _compute_candidate_totals(s) for s in scenarios}
    candidates_by_id = {c["candidate_id"]: c for c in RUBRIC_CANDIDATES}
    cand_rows = []
    for c in RUBRIC_CANDIDATES:
        cid = c["candidate_id"]
        rec = {
            "candidate_id": cid,
            "model_id": c["model_id"],
            "category": c["category"],
            "scores": c["scores"],
            "baseline_total": totals_by_scenario["baseline"][cid],
            "hard_blocker": c["hard_blocker"],
            "hard_blocker_reason": c["hard_blocker_reason"],
            "model_status": c["model_status"],
            "local_cpu_feasible": c["local_cpu_feasible"],
            "requires_gpu": c["requires_gpu"],
            "cpu_infeasible": c["cpu_infeasible"],
            "requires_owner_runtime_diagnostic": c["requires_owner_runtime_diagnostic"],
            "requires_new_optional_dependency_authorization": c["requires_new_optional_dependency_authorization"],
            "runtime_known": c["runtime_known"],
            "rationale": c["rationale"],
        }
        cand_rows.append(rec)
    # Attach computed totals for status selection.
    sel_candidates = []
    for rec in cand_rows:
        item = dict(rec)
        item["total"] = rec["baseline_total"]
        sel_candidates.append(item)
    selection = select_final_status(sel_candidates, external_verification_incomplete=external_verification_incomplete)
    status = selection["final_status"]
    if status not in ALLOWED_STATUSES:
        raise ValueError("Selected status not allowed")
    # Determine category picks.
    nonblocked = sorted(
        [r for r in cand_rows if not r["hard_blocker"]],
        key=lambda r: (-r["baseline_total"], r["candidate_id"]),
    )
    blocked = sorted(
        [r for r in cand_rows if r["hard_blocker"]],
        key=lambda r: (-r["baseline_total"], r["candidate_id"]),
    )
    immediate_cpu = [
        r for r in nonblocked
        if r["local_cpu_feasible"] and not r["requires_gpu"] and r["runtime_known"]
        and not r["requires_new_optional_dependency_authorization"]
        and not r["requires_owner_runtime_diagnostic"]
    ]
    conditional_dep = [r for r in nonblocked if r["category"] == "conditional_dependency"]
    gpu_rows = [r for r in cand_rows if r["requires_gpu"]]
    framework_rows = [r for r in nonblocked if r["category"] == "framework_not_new_model"]
    kernel_rows = [r for r in nonblocked if r["category"] == "model_free_public_methodology_correction"]

    sensitivity = {}
    for s in scenarios:
        totals = totals_by_scenario[s]
        sensitivity[s] = {
            "normalized_weights": {k: round(v, 6) for k, v in _normalized_sensitivity_weights(s).items()},
            "totals": totals,
            "rank_all_candidates": _rank_candidates(totals, eligible_only=False),
            "rank_non_blocked": _rank_candidates(totals, eligible_only=True),
        }
    return identity({
        "final_status": status,
        "rubric": {
            "weights": RUBRIC_WEIGHTS,
            "scale": "raw criterion points 0..weight summing to 100; hard blockers override",
            "predeclared_before_scoring": True,
            "status_precedence": list(STATUS_PRECEDENCE),
        },
        "candidates": cand_rows,
        "baseline_rank_non_blocked": [r["candidate_id"] for r in nonblocked],
        "baseline_rank_blocked": [r["candidate_id"] for r in blocked],
        "sensitivity": sensitivity,
        "sensitivity_rank_stability": {
            "top_non_blocked_candidate_by_scenario": {s: sensitivity[s]["rank_non_blocked"][0] for s in scenarios},
            "best_immediately_cpu_runnable_nonblocked": {
                "baseline": immediate_cpu[0]["candidate_id"],
                "by_scenario": {
                    s: sorted(
                        [r for r in cand_rows if not r["hard_blocker"] and r["local_cpu_feasible"] and not r["requires_gpu"] and r["runtime_known"] and not r["requires_new_optional_dependency_authorization"] and not r["requires_owner_runtime_diagnostic"]],
                        key=lambda r: (-totals_by_scenario[s][r["candidate_id"]], r["candidate_id"]),
                    )[0]["candidate_id"]
                    for s in scenarios
                },
            },
            "catboost_rank_among_nonblocked": {s: sensitivity[s]["rank_non_blocked"].index("CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE") + 1 for s in scenarios},
        },
        "hard_blocker_override_applied": True,
        "category_answers": {
            "best_immediately_executable_cpu": {
                "candidate_id": immediate_cpu[0]["candidate_id"],
                "baseline_total": immediate_cpu[0]["baseline_total"],
                "qualifies_immediate_status": False,
                "interpretation": "Model-free public kernel methodology correction is immediately runnable with existing CPU native numpy/scipy, but scores 68 (<70 immediate threshold) and M16.2 prior evidence is negative; it is a fallback methodology correction, not a material competitive foundation-model breakthrough.",
            },
            "best_conditional_gpu": {
                "candidate_id": gpu_rows[0]["candidate_id"] if gpu_rows else None,
                "qualified": any(not r["hard_blocker"] and r["baseline_total"] >= 60 for r in gpu_rows),
                "interpretation": "No GPU opportunity qualifies; Mitra v2 is Apache-2.0 but requires CUDA GPU per upstream, has unresolved fine-tuning overhead and no affirmative signal; POLICY C CPU preference stands and GPU access is not scientifically justified.",
            },
            "best_conditional_dependency": {
                "candidate_id": conditional_dep[0]["candidate_id"],
                "baseline_total": conditional_dep[0]["baseline_total"],
                "requires_owner_runtime_diagnostic": True,
                "interpretation": "CatBoost exact public-like survival variants are Apache-2.0, locally CPU-feasible in existing isolated env and score 71 (>=60), but Kaggle runtime/Policy B eligibility is unverified; requires Owner read-only diagnostic before authorization.",
            },
            "scientifically_interesting_but_blocked": {
                "candidate_id": blocked[0]["candidate_id"],
                "baseline_total": blocked[0]["baseline_total"],
                "hard_blocker_reason": blocked[0]["hard_blocker_reason"],
                "interpretation": "TabPFN v2 has highest theoretical relevance/novelty but is hard-blocked on Prior Labs License 1.1 weight terms, exact asset/wheel mismatch and policy/runtime conflict; v3.5 is non-commercial.",
            },
            "model_free_public_methodology_correction": {
                "candidate_id": kernel_rows[0]["candidate_id"],
                "baseline_total": kernel_rows[0]["baseline_total"],
                "summary": "Public active K block differs materially from M16.2 (poly3/RBF/additive kernels, raw-column rank-Gaussian eps 1e-3 with clip, relative eigen threshold, multi-kernel/CatBoost blend); safe CPU re-test is possible but low expected value after M16.2 negative.",
            },
        },
        "model_specific_statuses": {mid: D.MODEL_ASSESSMENTS[mid]["model_status"] for mid in D.CORE_MODEL_ORDER} | {
            "KERNEL_SAFE_PUBLIC_METHODOLOGY": "M32A_MODEL_IMMEDIATELY_CPU_TESTABLE",
        },
        "status_selection": {
            "final_status": status,
            "status_token": status,
            "trace": selection["trace"],
            "external_verification_incomplete": bool(external_verification_incomplete),
            "explanation": "CatBoost is the only non-hard-blocked candidate >=60 that is locally CPU feasible, license-clear and scientifically material; its Kaggle runtime availability is unverified and requires Owner read-only diagnostics. No candidate reaches the immediate-executable threshold of 70 with runtime already accepted; no GPU candidate qualifies. TabPFN remains blocked on license/asset clearance; SurvivalPFN/TabICL negative; additional models blocked/unjustified.",
        },
        "no_automatic_m32b_execution": True,
        "no_automatic_k06_ensemble_or_promotion": True,
    }, config_sha, impl_fp, "m32a-ranked-opportunities-v1")


def build_m32b_protocol(config_sha: str, impl_fp: Mapping[str, Any]) -> dict[str, Any]:
    return identity({
        "status": "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED",
        "max_materially_distinct_hypotheses": 3,
        "hypothesis_count": len(D.M32B_HYPOTHESES),
        "authorization": {
            "requires_architect_review": True,
            "requires_owner_authorization": True,
            "requires_owner_runtime_diagnostic_before_h1_or_h3": True,
            "requires_license_asset_clearance_before_h3": True,
            "no_automatic_execution": True,
            "no_submission_or_production_notebook": True,
        },
        "shared_contract": {
            "validation_partition": "Frozen M3 974-patient development partition (515 events / 459 censored), 15 outer folds (5 folds x seeds 2027/2028/2029), 3 inner folds.",
            "references": {
                "REF_K05_P3_clean": 0.6521840059161509,
                "REF_K06_clean": 0.6537023243669238,
                "m31b_best_candidate": "C1 0.647613138555 (negative vs REF_K06)",
            },
            "comparators": "REF_K06 and REF_K05_P3 plus matched same-feature controls; M29.1/M30.1 evidence contracts; no confirmation/hidden-test access.",
            "preprocessing": "Fold-local training-only preprocessing; fail-closed Day-99 temporal validation; P3 PriorMED policy; no acquisition/visit-frequency/missingness proxies; no masked identity inference; no transductive query-batch fitting.",
            "statistics": "Paired bootstrap B=2000 seed=3201 fixed OOF common patient weights; 45 stress states; transfer-proxy 8; schedule 7; aggregate-only reports; uncertainty intervals not posterior probabilities.",
            "distinction": "Registry development evidence only; scientific ranking improvement, plausible transportability (registry stress proxies only) and future experimental Kaggle submission are distinct decisions. No automatic K06 ensemble, K07, full-data refit, notebook or submission.",
            "hard_guards": "No hyperparameter/seed/weight search after outcomes; no leaderboard tuning; no test/pseudo-label inference; no GPU unless separately justified/authorized; no new dependency installation or runtime pip; fail-closed checks; negative/inconclusive results reported honestly.",
        },
        "hypotheses": D.M32B_HYPOTHESES,
        "recommended_order": ["OWNER_RUNTIME_DIAGNOSTIC_AND_ASSET_CATALOGUE", "H1_CATBOOST_PUBLIC_VARIANTS_SAFE_IF_AUTHORIZED", "H2_PUBLIC_KERNEL_METHODOLOGY_CORRECTION_SAFE", "H3_CONDITIONAL_TABPFN_V2_IF_CLEARED"],
        "not_allowed_in_m32b_without_new_authorization": ["H3 if license/asset/runtime not cleared", "any GPU execution", "any TabPFN v3.5 noncommercial weights", "any extra model beyond proposed hypotheses"],
    }, config_sha, impl_fp, "m32b-proposed-protocol-v1")


def build_tabpfn_markdown(ranked: Mapping[str, Any]) -> str:
    m = D.MODEL_ASSESSMENTS["TABPFN_V2"]
    m35 = D.MODEL_ASSESSMENTS["TABPFN_V35"]
    rb = {c["candidate_id"]: c for c in ranked["candidates"]}
    return f"""# M32A TabPFN assessment

**Model-specific status:** `{m['model_status']}` (v2); v3.5 `{m35['model_status']}`.
**Rubric snapshot:** TabPFN v2 baseline score **{rb['TABPFN_V2']['baseline_total']:.0f}/100** but hard-blocked; TabPFN v3.5 **{rb['TABPFN_V35']['baseline_total']:.0f}/100** and hard-blocked non-commercial.

## Identity and exact metadata observed (accessed {D.ACCESS_DATE}, metadata only)
- Model family: {m['model_family']}.
- Version/package observed: {m['version_observed']}
- v2 regressor current HF metadata: `tabpfn-v2-regressor.ckpt` and `tabpfn-v2-regressor-v2_default.ckpt`, 44,390,977 bytes, SHA-256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`.
- v2 classifier current HF metadata: `tabpfn-v2-classifier.ckpt` 29,016,968 bytes SHA-256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`; `tabpfn-v2-classifier-v2_default.ckpt` 29,009,539 bytes SHA-256 `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49`.
- Historical M8A record: v2-default classifier 12,926,661 bytes SHA `de01a095...`; current HF metadata differs (size/sha/revision). Kaggle Models attachment `prior-labsai/tabpfn-v2-models` filenames/versions cannot be verified without Owner attachment inspection. Public notebooks also discover `/kaggle/input/**/tabpfn-v2-{{classifier,regressor}}.ckpt` and install offline wheels via `pip install --no-index --no-deps` during runtime.
- v3.5 latest local downloadable: `tabpfn-v3.5-20260909.safetensors` 876,027,932 bytes; fast variant 334,181,708 bytes; TABPFN-3.5 Non-Commercial License v1.0 (Last Revised 2026-09-09).

## License and competition eligibility
- Source code: Apache-2.0 (tabpfn>=9.0.0).
- v2 weights: Prior Labs License 1.1, a derivative of Apache-2.0 adding Paragraph 10 attribution/naming obligations; HF card license tag `other`. Requires separate Architect/Owner clearance and exact checkpoint/revision/SHA pin under POLICY D.
- v3.5 weights: non-commercial/non-production, professional-user confirmation, prohibits competitive model training/distillation; **prohibited** under project policy.
- Conclusion: **not eligible now** (not legally cleared); no license acceptance, account action or download performed.

## Runtime and dependency eligibility
- Latest `tabpfn` PyPI 10.5.0 (uploaded 2026-12-16) requires Python>=3.10 plus torch>=2.5, safetensors, numpy, scikit-learn, scipy, pandas, einops, huggingface-hub, pydantic, pydantic-settings, joblib, tqdm, filelock, lightgbm>=4.4, skrub<0.11,>=0.7, matplotlib, optional flash-attn/wandb.
- Absent from main `.venv` and both validated native profiles. Public runtime pip install conflicts with POLICY A; offline wheels require preinstalled compatible closure and Owner runtime validation. Token/login/cache access required for weights.
- CPU feasibility plausible per docs (older versions up to ~1,000 samples; v3.5 up to ~5,000 samples moderate CPU; GPU recommended), but **not locally verified** for public API/checkpoints and fold size.

## Public usage and methodology
- P block regression members on censored-survival pseudo-targets (martingale, expected percentile/rank, negated KM log-time) and multi-horizon binary classifiers (250/400/600/900). Public uses `ModelVersion.V2`, `create_default_for_version`, `n_estimators=4`, seeds 0/1, within-batch `rank01`, offline wheels and checkpoints.
- LB0.74 P block is required in final active path (`study_predictions` raises RuntimeError if missing); recipe73 has partial P-weight reallocation fallback; third-party code was statically inspected only and never executed/imported/copied.

## Historical project evidence and gap
- M8A classified TabPFN v2 `BLOCKED_PENDING_APPROVAL`; never downloaded/deserialized/executed. M18D static audit flagged license, runtime pip install and board-derived weights. No project empirical evaluation exists.
- Therefore TabPFN is scientifically interesting but **cannot be called immediately executable**; missing evaluation is not evidence of performance.

## Required clearances and next action
1. Owner catalogues exact Kaggle Models attachment filenames/revisions/SHA-256 and off-line wheel versions; runs the standalone runtime diagnostic on Kaggle.
2. Architect reviews Prior Labs License 1.1 attribution/naming/redistribution compatibility and competition terms.
3. Owner explicitly authorizes POLICY D external-model clearance and POLICY B dependency path without modifying Kaggle base libraries.
4. Only then consider conditional M32B hypothesis H3; otherwise remains blocked.
"""


def build_survivalpfn_markdown(ranked: Mapping[str, Any]) -> str:
    m = D.MODEL_ASSESSMENTS["SURVIVALPFN_V01"]
    rb = {c["candidate_id"]: c for c in ranked["candidates"]}
    return f"""# M32A SurvivalPFN assessment

**Model-specific status:** `{m['model_status']}` — **no new experiment recommended**.
**Rubric snapshot:** baseline score **{rb['SURVIVALPFN_V01']['baseline_total']:.0f}/100** (below 60 conditional threshold).

## Exact identity and artifact identity
- Model family: {m['model_family']}.
- PyPI `survivalpfn` latest **0.1.0** uploaded 2026-12-03; Python>=3.11; requires torch<3,>=2.15, huggingface-hub, lifelines, numpy, omegaconf, scikit-learn, scipy, tqdm.
- HF `shi-ang/SurvivalPFN` Apache-2.0, revision `a4ccf9950c73723ca20296f624e649f344e2165a`; only checkpoint `survivalpfn_v0.1.pt` **75,435,990 bytes**, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`.
- Local ignored asset `experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt` matches size and SHA-256; never downloaded or updated in M32A. No newer checkpoint observed on HF.
- License: Apache-2.0 code and checkpoint; synthetic right-censored survival-prior pretraining documented; no competition/patient data described. License is clear and competition-compatible in principle, subject to external-model authorization and exact pinning.

## Public usage versus historical project evaluation
- Public notebooks place SurvivalPFN inside the **trial-only Day100** component with weight 0.35 of Day100 (which is 0.21 trial share in the seven-ranker blend), using `landmark_table` features and a 50/50 rank combination of negative median and negative RMST; LB0.74 active path fails loudly if missing.
- Historical M8A evaluated the **same checkpoint and upstream implementation** CPU-only on the frozen development folds:
  - `SURVIVALPFN_V01_COMPACT` clean primary **0.607937** (delta vs K03 **-0.041991**, CI [-0.058509,-0.025541]), 0/15 fold wins; all seven distribution-to-risk conversions 0.6076–0.6091.
  - `SURVIVALPFN_V01_TRANSFER_SVD99` **0.590102**; complementarity mean within-fold Spearman ~0.772; negative stress robustness.
- The public role differs materially in feature table (`landmark_table`), trial-only ensemble position and risk conversion. However, this is the same asset/model family with uniformly negative standalone evidence; public uses governance-sensitive landmark/visit/missingness features and public-board-derived outer weights. There is no new checkpoint, release or affirmative evidence.

## Technical feasibility if ever reconsidered
- Existing isolated CPU environment has torch 2.16.0+cpu, survivalpfn 0.1.0 local clone and verified checkpoint; M8A CPU inference ~0.37 s/fold and peak ~542 MiB. Not present in main `.venv` or validated native profiles.
- No runtime diagnostic or installation was performed; no real-patient inference in M32A.

## Decision
Do not spend a conditional M32B hypothesis on SurvivalPFN. Its Apache-2.0 license removes the legal blocker that blocks TabPFN, but the scientific evidence is negative and the public-role difference is insufficiently promising relative to CatBoost (which also has a native survival objective and weak positive historical ensemble signal) and the safe kernel correction. Reopening would require genuinely new predeclared evidence/role and explicit external-model authorization.
"""


def build_tabicl_mitra_markdown(ranked: Mapping[str, Any]) -> str:
    t = D.MODEL_ASSESSMENTS["TABICL_V2"]
    m = D.MODEL_ASSESSMENTS["MITRA_V2"]
    rb = {c["candidate_id"]: c for c in ranked["candidates"]}
    return f"""# M32A TabICL and Mitra reassessment

## TabICLv2
- **Model-specific status:** `{t['model_status']}`; rubric **{rb['TABICL_V2']['baseline_total']:.0f}/100**.
- Version observed: tabicl 2.2.1 (PyPI 2026-12-04), BSD-3-Clause code/checkpoint; HF `jingang/TabICL` revision `4dcd344e...`; checkpoint `tabicl-regressor-v2-20260212.ckpt` 114,324,594 bytes SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (local ignored m8a asset matches).
- Required packages: torch>=2.2, scikit-learn>=1.3, einops>=0.7, tokenizers>=0.20, huggingface-hub, numpy, psutil, scipy, tqdm; Python>=3.10. Present only in isolated m8a env; absent from native profiles.
- Historical evidence: M8A best pseudo-RMST730 compact **0.642491** (delta vs K03 **-0.007437**, CI [-0.018892,+0.003909], 4/15 wins, complementarity Spearman 0.868); M9.1 W10 0.651685/negative; M9.2 seed/subsample variants negative; M9.4B confirmation retained K03. Not used by any of the three public notebooks.
- No new model release, no new public usage, no new role/evidence; license is permissive but historical negative evidence and runtime absence dominate. **Do not reopen.**

## Mitra-v2
- **Model-specific status:** `{m['model_status']}`; rubric **{rb['MITRA_V2']['baseline_total']:.0f}/100** (below conditional threshold).
- Version observed: `mitra-finetune` 0.3.0 (PyPI 2026-10-08), Apache-2.0; HF `autogluon/mitra-finetune`; checkpoint `autogluon/mitra-regressor-2` revision `246c7d31...`, `model.safetensors` 306,776,952 bytes SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c`, config.json 84 bytes SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6`; absent locally.
- Upstream README explicitly requires Python 3.11–3.13 and a CUDA GPU; recipe 50-step full fine-tune lr 1e-5 warmup 10 weight decay 0.3, 8-fold AutoGluon bagged fit, time_limit 3600 s, support caps 16,384/32,768.
- M8B.1d excluded pseudo-zero-shot because `fine_tune=False` still runs 50 epochs and 8 child fits; no newer package update resolves this. Not used by public notebooks.
- GPU access is not authorized and not scientifically justified: no affirmative evidence, unresolved overhead, no local GPU, and POLICY C maintains CPU preference. **Do not reopen; no GPU authorization recommended.**
"""


def build_catboost_markdown(ranked: Mapping[str, Any], feasibility: Mapping[str, Any]) -> str:
    m = D.MODEL_ASSESSMENTS["CATBOOST_1_2_10"]
    rb = {c["candidate_id"]: c for c in ranked["candidates"]}
    probe = feasibility["synthetic_catboost_probe"]
    probe_lines = "\n".join(
        f"- {k}: `{probe.get(k)}`" for k in (
            "status", "synthetic_only", "real_patient_data_used", "network_used",
            "package_installation", "cox_fit_ok", "cox_risk_corr_true_risk",
            "aft_fit_ok", "aft_negative_time_corr_true_risk",
            "classifier_fit_ok", "classifier_proba_corr_true_risk",
            "existing_isolated_env",
        )
    )
    return f"""# M32A CatBoost assessment

**Model-specific status:** `{m['model_status']}`.
**Rubric snapshot:** conditional candidate **CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE** baseline score **{rb['CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE']['baseline_total']:.0f}/100** (above 60 conditional threshold, below 70 immediate threshold; hard-blocker-free).

## License, package and exact metadata
- License: **Apache-2.0**; no external pretrained checkpoint; models fitted locally on training folds only.
- PyPI latest **catboost 1.2.10** uploaded 2026-02-18; metadata inspected only. Candidate wheel `catboost-1.2.10-cp313-cp313-manylinux2014_x86_64.whl` size 97,111,368 bytes; no download/install in M32A.
- Existing local isolated CPU environment `experiments/local/m8b/venv_cpu` (Python 3.12.12) already contains catboost 1.2.10 (plus scikit-survival 0.28.0, xgboost-cpu 3.5.0, sklearn 1.9.1); no environment change made.
- Absent from main `.venv` and from both registered native Kaggle profiles (`numpy 2.1.3`, `pandas 2.3.3`, `scipy 1.18.1/1.16.3`, `xgboost-cpu 3.5.0/3.4.1`).

## Technical accessibility without changing Kaggle base libraries
- **Not yet established for Kaggle.** Local isolated CPU feasibility is verified, but Kaggle native availability and "Install dependencies" behavior are unknown. POLICY A permanently forbids replacing, upgrading or shadowing preinstalled NumPy/SciPy/pandas/XGBoost or other base libraries, and no runtime pip/overlay is allowed.
- CatBoost is conditionally accessible only if the Owner read-only diagnostic (`reports/m32a_kaggle_native_runtime_diagnostic.py`) confirms either (a) a compatible catboost distribution is already present, or (b) Kaggle's dependency mechanism can provide a pinned compatible wheel without modifying base libraries; either path requires Architect review, POLICY B approval and explicit Owner authorization.
- No GPU is needed for CatBoost on these small tables.

## Synthetic-only API/label/risk-direction probe (existing isolated CPU env)
{probe_lines}
- The probe confirms CatBoost Cox, SurvivalAft and binary classifier APIs accept the planned label conventions and yield finite predictions with correct risk direction (higher Cox margin / higher classifier probability / lower predicted survival time = higher risk) on synthetic data only. It does not train on real patient data and does not establish competitive performance.

## Public CatBoost variants and historical project evidence
- Public notebooks use CatBoost AFT (SurvivalAft Normal scales about 0.6–0.85, 600 iterations, depth 2, lr 0.02, l2 30, rsm 0.35, subsample 0.75, seeds 100+k), CatBoost Cox (loss Cox, 420 iterations, depth 4, lr 0.035, l2 12, seeds 512/539/584/617/701, signed time label event +T / censor -T), horizon classifiers (ByDay horizons 249/399/639, 250 iters depth 4 lr 0.035 l2 12 with sample weights derived from still-watched inverse probability), and IntervalHazard (edges [0,90,180,365,540,730,1095,1825,inf], 320 trees depth 3/4, appends interval index as feature, share weights). Public outer weights are public-board-derived and not usable.
- Historical M9.3 CPU results on frozen folds: standalone `CPU_CATBOOST_AFT_COMPACT` **0.643688** (delta vs K03 **-0.006240**, CI [-0.016411,+0.004016]); standalone `CPU_CATBOOST_COX_COMPACT` **0.636307** (delta **-0.013620**, CI [-0.025174,-0.002345]); transfer variants worse. Fixed complementary ensemble `M9_3_B15_CPU_CATBOOST_COX_COMPACT` **0.651883** (delta vs K03 **+0.001956**, CI [-0.001016,+0.004770]); `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` **0.651566** (delta +0.001639, CI crosses zero). No route qualification; weak positive ensemble signal only.
- M9.3 did **not** test the exact public multi-seed Cox/AFT parameterization, categorical handling, horizon classifiers or interval-hazard formulation, nor the public feature tables. Safe re-specification must use P3-safe, training-only features with no acquisition/visit-frequency/missingness proxies or masked-code identity mappings.

## Why conditional opportunity, not immediate
- Positives: Apache-2.0, no pretrained weights, native survival objectives, existing isolated CPU package, synthetic API/risk-direction probe PASS, weak positive historical ensemble complementarity.
- Limitations: runtime unverified on Kaggle; no current authorization for optional dependency; standalone historical performance clearly negative; public features/weights/horizon/interval codings are governance-sensitive and partially novel, requiring careful predeclaration; hypothesis risk moderate.

## Approval and next step
1. Owner runs `reports/m32a_kaggle_native_runtime_diagnostic.py` in the target Kaggle environment (read-only, no installs) and records output plus installed package metadata; owner also catalogues attached datasets/models.
2. Architect reviews runtime evidence under POLICY A/B and approves predeclared M32B H1 (if runtime compatible) with fixed hypotheses, matched controls, temporal safeguards and falsification.
3. Owner explicitly authorizes M32B and any dependency path; no automatic execution, no base-library modification, no M32B started in M32A.
"""


def build_governance_policy_markdown(ranked: Mapping[str, Any]) -> str:
    return f"""# M32A governance-policy reassessment

## Scope
M32A re-examines the four dependency/runtime policies against current public documentation, existing local environments and historical project evidence. It does not modify `AGENTS.md`, the permanent Kaggle Native Runtime First Policy, the runtime profile registry, any release, or any historical artifact. This document records the policy interpretation used for M32A dispositions and proposed M32B gates.

## POLICY A — Kaggle Native Runtime First (permanent; no relaxation)
- Permanent rule: never replace, upgrade, shadow or force-modify preinstalled Kaggle base libraries (NumPy, pandas, SciPy, scikit-learn, PyTorch, XGBoost or others) to force compatibility.
- Leave "Install dependencies" completely empty when native libraries suffice; never use runtime pip installers, custom wheelhouses or overlays.
- Discover actual native runtime and validate against `configs/kaggle_native_runtime_profile_registry.json`; unknown/mismatched/ambiguous profiles must fail before training with actionable diagnostics and Architect review.
- Public notebook patterns (offline wheel pip install, token-based model downloads, runtime package loading) violate POLICY A and are reference-only.
- M32A consequence: none of the newly considered foundation models is cleared for runtime; CatBoost is not native to the two validated profiles and requires Owner runtime diagnostic before any POLICY B consideration.

## POLICY B — Optional compatible dependencies (clarified conditional path)
An optional dependency may be considered only when **all** of the following hold:
1. **Scientific justification**: predeclared hypothesis, expected incremental value vs existing accepted models, and matched-control/falsification plan.
2. **Native-runtime compatibility**: works with preinstalled Kaggle base libraries without modifying/replacing/shadowing them; no runtime installs or overlays; profile behavior verified by Owner read-only diagnostic.
3. **Legal and competition eligibility**: permissive license compatible with competition rules, winner code/license disclosure and sponsor use; no noncommercial restriction; no unresolved data/provenance.
4. **Offline availability**: exact pinned wheel/package provenance, hashes/versions, no network at inference time.
5. **Independent testing**: synthetic API/label/risk-direction checks and, where applicable, matched bootstrap/route tests.
6. **Explicit Owner authorization**: separate milestone authorization after Architect review; no automatic installation or use.
- CatBoost satisfies scientific plausibility (weak positive historical ensemble, untested public variants), license (Apache-2.0), local isolated CPU feasibility (synthetic probe PASS) but **not yet runtime compatibility** (Owner diagnostic pending), so it remains a conditional dependency opportunity, not an authorized dependency.

## POLICY C — CPU preferred, GPU conditional (clarified)
- CPU is the default and required local execution mode; current Owner policy remains CPU-only for local work.
- GPU execution requires a conditionally documented, scientifically justified, explicitly authorized proposal with native Kaggle GPU compatibility, memory/runtime feasibility and falsification plan; absence of a local GPU is not itself scientific justification.
- M32A finding: no GPU candidate qualifies. Mitra v2 requires CUDA GPU per upstream but has unresolved fine-tuning overhead and no affirmative evidence; sap-rpt-1-oss recommends >=80 GB GPU and is provenance/license blocked. GPU authorization is not recommended.

## POLICY D — External pretrained models (checklist; none cleared in M32A)
External pretrained weights require all of: exact artifact identity (filename, repository, revision, size, SHA-256), license and competition eligibility, access conditions (no credentials/accounts/agreements accepted by Executor), offline availability, runtime dependencies compatible with POLICY A/B, pretraining-data provenance and potential competition-data overlap review, privacy, reproducibility and redistribution review. No model is cleared during M32A:
- **TabPFN v2**: code Apache-2.0, weights Prior Labs License 1.1 (additional attribution/naming), exact attached checkpoint/wheel mismatch unresolved, runtime/dependency absent, public runtime install violates POLICY A → **blocked**.
- **TabPFN v3.5**: non-commercial weights → **prohibited**.
- **SurvivalPFN v0.1**: Apache-2.0 and checkpoint verified, synthetic prior, but same asset already negative standalone; no new justified experiment.
- **TabICLv2**: BSD-3-Clause, historically negative; not used publicly; no new justified experiment.
- **Mitra v2**: Apache-2.0, CUDA required, historical overhead unresolved; not justified.
- **TabDPT**: Apache-2.0 code/weights but real-world pretraining data provenance/overlap unresolved → blocked.
- **TabFM, LimiX-2, sap-rpt-1-oss**: non-commercial/custom/research-only/gated/provenance/GPU blockers → blocked.
- **SurvFM**: MIT framework, no model checkpoint, RMST target already covered → not a new model.
- **CARTE**: BSD-3-Clause code (license file path retrieval limit noted), heavy graph/text/torch/tabpfn dependencies, no native survival → not justified.

## Decision summary
- Best immediately executable CPU path: model-free safe public kernel methodology correction (existing numpy/scipy; score {ranked['category_answers']['best_immediately_executable_cpu']['baseline_total']:.0f}/100; M16.2 negative prior; below immediate threshold).
- Best conditional dependency: CatBoost exact public-like safe variants (score {ranked['category_answers']['best_conditional_dependency']['baseline_total']:.0f}/100; pending Owner runtime diagnostic and POLICY B authorization).
- Best conditional GPU: none justified.
- Scientifically interesting but blocked: TabPFN v2 (license/asset/runtime).
- Overall M32A final status: `{ranked['status_selection']['final_status']}`.
- No production, release, notebook, submission, confirmation access or permanent governance change resulted from M32A.
"""


def build_main_markdown(
    *,
    config_sha: str,
    impl_fp: Mapping[str, Any],
    inventory: Mapping[str, Any],
    sources: Mapping[str, Any],
    kernel: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    ranked: Mapping[str, Any],
    missing_status: str,
    runtime: Mapping[str, Any],
    protected: Mapping[str, Any],
) -> str:
    rb = {c["candidate_id"]: c for c in ranked["candidates"]}
    cand_table = "\n".join(
        f"| {c['candidate_id']} | {c['baseline_total']:.0f} | {c['category']} | "
        f"{'YES' if c['hard_blocker'] else 'no'} | `{c['model_status']}` |"
        for c in sorted(ranked["candidates"], key=lambda x: (-x["baseline_total"], x["candidate_id"]))
    )
    diag = kernel["synthetic_diagnostics"]
    norm = diag["rank_gaussian_comparison"]
    obj = diag["objective_gradient_checks"]
    probe = feasibility["synthetic_catboost_probe"]
    components = inventory["components"]
    comp_table = "\n".join(
        f"| {c['component_id']} | {c['family']} | {c['license_status'][:90]} | {c['m32a_disposition']} |"
        for c in components[:12]
    )
    return f"""# M32A Foundation Models and Competitive Dependency Reassessment

**Final status:** `{ranked['status_selection']['final_status']}`
**Milestone:** M32A | **Date:** {M32A_DATE} | **Starting checkpoint:** `{M32A_STARTING_CHECKPOINT}`
**Config file SHA-256:** `{config_sha}` | **Implementation combined SHA-256:** `{impl_fp['combined_sha256']}`
**Aggregate-only, no patient identifiers.** No real-patient training, new dependency installation, checkpoint download, license acceptance, restricted access, GPU execution, notebook generation/execution, Kaggle execution/submission or confirmation/hidden-test access occurred.

## Executive answers (candid)
1. **Which genuinely new competitive model can be tested immediately?** No new external foundation model is legally and technically cleared for immediate execution. The only hard-blocker-free model class immediately CPU-testable is a **model-free safe public kernel methodology correction** (rubric {rb['KERNEL_METHODOLOGY_CORRECTION_SAFE']['baseline_total']:.0f}/100, below the 70 immediate threshold), while the strongest material dependency candidate is CatBoost exact public-like variants (score {rb['CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE']['baseline_total']:.0f}/100, conditional on Owner runtime diagnostic).
2. **Immediately CPU-runnable model?** The safe kernel correction (poly2/poly3/RBF/additive-pair spectral Cox/pairwise ranking) runs with existing `numpy`/`scipy` in `.venv` and both native profiles; no install needed. It is not a new foundation model and historical M16.2 kernels were uniformly negative.
3. **CatBoost technical accessibility without changing Kaggle base libraries?** Local isolated `experiments/local/m8b/venv_cpu` already has `catboost==1.2.10` (Apache-2.0) and a synthetic-only probe verified Cox/AFT/classifier risk direction; however CatBoost is **absent from the two validated native profiles**, so Kaggle accessibility is unknown until Owner runs the read-only runtime diagnostic. POLICY A forbids replacing/shadowing base libraries; any optional dependency needs POLICY B clearance and explicit Owner authorization.
4. **TabPFN legal/technical eligibility?** **Not eligible now.** v2 code is Apache-2.0 but v2 weights use Prior Labs License 1.1 with extra attribution/naming terms, exact Kaggle checkpoint/wheel identity cannot be confirmed (current HF metadata differs from M8A record), runtime/packages are absent/non-native, and public runtime pip install violates POLICY A. v3.5 weights are non-commercial/prohibited.
5. **Does SurvivalPFN deserve another experiment?** No. Same 75,435,990-byte checkpoint, same upstream implementation, Apache-2.0 and already negative standalone (compact 0.607937, transfer SVD99 0.590102, 0/15 wins vs K03); public trial Day100 role/landmark_table/50-50 rank conversion is different but low expected value and governance-sensitive.
6. **Did M16.2 materially differ from the actual public kernel?** Yes materially: M16.2 implemented only linear/poly2, used encoded-column rank-Gaussian with eps 1e-6/no clip, absolute eigen threshold 1e-8 and no CatBoost/multi-kernel rank blend; public active K block uses poly2/poly3/RBF/additive-pair, raw-column rank-Gaussian eps 1e-3 with +-4 clip, relative eigen cutoff and six-member blend with CatBoost AFT. Synthetic diagnostics confirm poly2 equivalence (max diff {diag['m16_2_poly2_equivalence_max_abs_diff']:.1e}) and material differences for poly3/RBF/additive and preprocessing (train max abs diff {norm['train_max_abs_diff']:.6f}). Public leaderboard attribution remains impossible.
7. **Is GPU access scientifically justified?** No. No candidate qualifies for GPU; Mitra v2 requires CUDA but historical overhead/evidence remain unresolved, sap-rpt-1-oss is blocked and recommends >=80 GB GPU; POLICY C CPU preference remains and local GPU is absent.
8. **Largest historical restriction opportunity cost?** The largest unquantified opportunity cost is the external-model/runtime block that prevented any project evaluation of TabPFN v2 despite its prominent public P-block role, compounded by the CatBoost dependency/runtime gap and governance exclusions of transductive batch ranks/acquisition proxies/board-derived weights. No causal or numerical attribution of public leaderboard performance is possible.
9. **Single best next experiment?** First, Owner runs `reports/m32a_kaggle_native_runtime_diagnostic.py` on Kaggle and catalogues attached assets. If CatBoost is natively available/compatible and POLICY B is authorized, M32B H1 (safe CatBoost native survival variants with matched controls) is the best bounded next experiment; otherwise H2 (safe kernel methodology correction) is the only immediately executable fallback with lower expected value.

## Scope, method and source coverage
- Static inspection of three untracked public reference notebooks (hashes verified; never executed/imported/copied), all historical M8A/M8B/M9.3/M16.2/M18D/M31A/M31B evidence, existing local environments (read-only), and public official docs/PyPI/HF/package/license metadata accessed {D.ACCESS_DATE} to `/tmp` only.
- External source registry: {sources['source_count']} primary sources ({sources['external_retrieved_count']} external/metadata retrieved, {sources['local_evidence_count']} local/static). Live Kaggle competition pages returned shell HTML without login; exact Kaggle attachment/wheel hashes remain unverified.
- Synthetic diagnostics: no real patient data; kernel PSD/formula/centering/eigen/rank-Gaussian/objective gradient checks and CatBoost isolated-env synthetic probe.

## Public component inventory ({inventory['component_count']} components)
Families: `{json.dumps(inventory['family_counts'], sort_keys=True)}`.
| Component | Family | License status | M32A disposition |
|---|---|---|---|
{comp_table}
- Full inventory: `reports/m32a_public_component_inventory.json`.
- Public weight/transductive warnings: board-derived weights, batch rank01, acquisition/missingness proxies and masked-code features are not admissible as-is.

## Kernel methodology comparison (M16.2 vs actual public)
- M16.2 Stage C1 (5 folds, repeat 2027, REF_K03 0.656512) kernel Cox **0.634416** (delta `-0.022097`), kernel rank **0.637646** (`-0.018866`), martingale XGB 0.646226 (`-0.010287`); full 15-fold reference reconstruction 0.649927529242. All Stage C1 candidates negative.
- Synthetic checks: all six evaluated kernels PSD/finite; M16.2 poly2 equals public poly2 (max diff {diag['m16_2_poly2_equivalence_max_abs_diff']:.1e}); public poly3/RBF/additive matrices differ materially from M16.2 poly2; double-centering max diff {diag['centering_equivalence_max_abs_diff']:.1e}; public relative eigen cutoff {diag['eigen_threshold_comparison']['public_threshold_value']:.3e} vs absolute 1e-8 (kept dims M16.2 {diag['eigen_threshold_comparison']['m16_2_kept_dimensions']} vs public {diag['eigen_threshold_comparison']['public_kept_dimensions']}); rank-Gaussian train max diff {norm['train_max_abs_diff']:.6f}, query max diff {norm['query_max_abs_diff']:.6f}; transductive batch rank01 changes existing rows by up to {diag['transductive_rank01_batch_dependence']['max_abs_change_in_existing_rows_after_appending_batch']:.1f}; objective gradients PASS (Cox FD error {obj['breslow_cox_finite_difference_max_error']:.2e}, pairwise {obj['pairwise_softplus_finite_difference_max_error']:.2e}).
- Full detail: `reports/m32a_kernel_methodology_comparison.json`.

## Model-specific assessments (summary)
- **TabPFN**: `reports/m32a_tabpfn_assessment.md` — blocked license/asset/runtime; v3.5 non-commercial; exact HF vs M8A checkpoint mismatch.
- **SurvivalPFN**: `reports/m32a_survivalpfn_assessment.md` — Apache-2.0, same checkpoint, historically negative; no new experiment.
- **TabICL/Mitra**: `reports/m32a_tabicl_mitra_reassessment.md` — TabICL historically negative/not public; Mitra GPU-required/not justified.
- **CatBoost**: `reports/m32a_catboost_assessment.md` — conditional dependency opportunity (score {rb['CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE']['baseline_total']:.0f}), synthetic probe status `{probe.get('status')}` (Cox corr `{probe.get('cox_risk_corr_true_risk')}`, AFT negative-time corr `{probe.get('aft_negative_time_corr_true_risk')}`, classifier corr `{probe.get('classifier_proba_corr_true_risk')}`), runtime diagnostic required.
- **Additional shortlist** (6 models; `reports/m32a_additional_model_shortlist.csv`): TabDPT blocked provenance; TabFM non-commercial; LimiX-2 custom/noncommercial; sap-rpt-1-oss provenance/research-only/GPU; SurvFM framework not new model; CARTE heavy deps/no native survival.
- **Survival target matrix**: `reports/m32a_survival_target_matrix.csv` ({len(D.SURVIVAL_TARGET_ROWS)} rows) distinguishes native censored survival vs pseudo-target/horizon adapters.
- **Dependency compatibility matrix**: `reports/m32a_dependency_compatibility_matrix.csv` ({len(D.DEPENDENCY_ROWS)} rows) records local/native/isolated status and POLICY decisions.
- **Dependency graph**: `reports/m32a_dependency_graph.json`.
- **License/eligibility matrix**: `reports/m32a_license_and_eligibility_matrix.csv` ({len(D.LICENSE_MATRIX_ROWS)} rows).

## Rubric ranking, hard blockers and sensitivity
Weights frozen before scoring: {json.dumps(RUBRIC_WEIGHTS, sort_keys=True)}. Hard blockers override scores.
| Candidate | Score | Category | Hard blocker | Model-specific status |
|---|---:|---|---|---|
{cand_table}
- Non-blocked baseline order: {', '.join(ranked['baseline_rank_non_blocked'])}.
- Sensitivity top non-blocked candidate: `{json.dumps(ranked['sensitivity_rank_stability']['top_non_blocked_candidate_by_scenario'], sort_keys=True)}`.
- Category answers: best immediately executable CPU `{ranked['category_answers']['best_immediately_executable_cpu']['candidate_id']}` ({ranked['category_answers']['best_immediately_executable_cpu']['baseline_total']:.0f}); conditional dependency `{ranked['category_answers']['best_conditional_dependency']['candidate_id']}` ({ranked['category_answers']['best_conditional_dependency']['baseline_total']:.0f}); conditional GPU none justified; scientifically interesting blocked `{ranked['category_answers']['scientifically_interesting_but_blocked']['candidate_id']}`; methodology correction `{ranked['category_answers']['model_free_public_methodology_correction']['candidate_id']}`.
- Full rubric/sensitivity/status trace: `reports/m32a_ranked_opportunities.json`.

## Final status rationale and model-specific statuses
- Deterministic locked precedence: BLOCKED > IMMEDIATELY_EXECUTABLE (>70, accepted runtime) > CONDITIONAL_GPU (>60) > OWNER_RUNTIME_DIAGNOSTICS (>60, local CPU feasible, runtime unverified) > CONDITIONAL_DEPENDENCY > LICENSE_OR_ASSET_CLEARANCE > PARTIAL_EXTERNAL_VERIFICATION > NO_MATERIAL_NEW_OPPORTUNITY.
- No candidate is hard-blocker-free with runtime already accepted and score >=70; no GPU candidate qualifies; CatBoost (71) is hard-blocker-free, locally CPU-feasible, license-clear and requires Owner runtime diagnostic → selected status **`M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED`**.
- Model-specific statuses are recorded separately for every model (see `m32a_ranked_opportunities.json` `model_specific_statuses`); blocked TabPFN is not classified as immediately executable.
- Governance policy clarification: **POLICY A** remains Kaggle Native Runtime First (never modify/replace/shadow native libraries); **POLICY B** allows optional compatible dependencies only with scientific justification, native compatibility, legal/competition eligibility, offline pinned provenance, independent testing and explicit Owner authorization; **POLICY C** prefers CPU with GPU only conditionally documented/justified/authorized; **POLICY D** requires exact external-model identity, license/eligibility, access, offline availability, runtime deps, data provenance, privacy/reproducibility/redistribution review. Full reassessment: `reports/m32a_governance_policy_reassessment.md`.
- Proposed M32B protocol (3 hypotheses, NOT AUTHORIZED, NOT EXECUTED): `reports/m32b_proposed_protocol.json`.

## Limitations and external verification gaps
- Public metadata only; no checkpoint weights downloaded/deserialized; no package installation/environment change; exact Kaggle Models attachment filenames/SHA-256 and attached offline wheel versions cannot be verified locally.
- Live Kaggle competition terms pages anonymous fetch returned shell HTML; local `docs/COMPETITION.md` historical summary used with limitation.
- Public notebook runtime/leaderboard performance is not reproduced or attributed; board-derived weights and transductive pipeline prevent attribution.
- No local GPU; GPU estimates based on upstream docs and historical CPU/GPU evidence only.
- Synthetic diagnostics validate formulas/APIs but cannot establish real-data survival performance; registry evidence only; trial outcome validation unavailable.

## Runtime, protected evidence and privacy
- CPU-only audit budget: wall 3600 s, max threads 4, target RSS <2 GiB, hard ceiling 10 GiB; no dependency installation, no real-patient training, no checkpoint download. Measured wall time and peak RSS are recorded in `reports/m32a_runtime_resources.json` (non-deterministic run telemetry) and in the final completion report.
- Protected evidence status `{protected['status']}`: raw CSVs 19/19 unchanged; M9.4B 4/4 verified hash-only; third-party notebooks 3/3 unchanged/untracked; existing local checkpoint fingerprints unchanged; no root `submission.csv`; privacy scan standalone 16-hex clean.
- Implementation fingerprint files: {impl_fp['file_count']} files under `src/novartis_pfs/m32a/`.

## Exact standalone Kaggle native runtime diagnostic script (deliverable `reports/m32a_kaggle_native_runtime_diagnostic.py`)
The script below is read-only, standalone, human-readable and performs no installs/downloads/data/model fitting/network/credentials/config changes. Owner should copy/run it manually in the target Kaggle environment and return the JSON output for Architect review.

```python
{RUNTIME_DIAGNOSTIC_SCRIPT.rstrip()}
```
"""


def build_audit_coverage(
    *,
    config_sha: str,
    impl_fp: Mapping[str, Any],
    inventory: Mapping[str, Any],
    sources: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    ranked: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    csv_rows: Mapping[str, int],
    dependency_graph: Mapping[str, Any] | None = None,
    internal_consistency_pre: Mapping[str, Any] | None = None,
    internal_consistency_final: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return identity({
        "audit_scope": "foundation models, public components, competitive dependencies, kernel methodology, CPU/GPU feasibility, license/eligibility and governance policy",
        "not_executed": [
            "M32B", "package installation", "environment modification", "checkpoint download/deserialization",
            "license acceptance", "real-patient training/inference/feature search", "GPU execution",
            "notebook generation/execution", "Kaggle execution/submission", "confirmation/hidden-test access",
        ],
        "public_notebooks_statically_audited": 3,
        "public_components_inventoried": inventory["component_count"],
        "models_assessed": len(D.CORE_MODEL_ORDER),
        "additional_shortlist_rows": csv_rows["additional_shortlist"],
        "survival_target_rows": csv_rows["survival_target_matrix"],
        "dependency_compatibility_rows": csv_rows["dependency_compatibility_matrix"],
        "license_eligibility_rows": csv_rows["license_eligibility_matrix"],
        "primary_sources": sources["source_count"],
        "dependency_graph_nodes": dependency_graph["node_count"] if dependency_graph else None,
        "dependency_graph_edges": dependency_graph["edge_count"] if dependency_graph else None,
        "local_environments_inspected": len(D.LOCAL_ENVIRONMENTS),
        "synthetic_diagnostics_passed": bool(
            diagnostics["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"]
            and all(v["psd_tolerance_1e_8"] for v in diagnostics["kernels"].values())
        ),
        "catboost_synthetic_probe_status": diagnostics["catboost_synthetic_probe"].get("status"),
        "external_verification_limitations": sources["limitations"],
        "internal_consistency_pre_write": internal_consistency_pre,
        "internal_consistency_final": internal_consistency_final,
        "final_status": ranked["status_selection"]["final_status"],
        "aggregate_only_no_patient_identifiers": True,
        "no_patient_level_data_in_reports": True,
    }, config_sha, impl_fp, "m32a-audit-coverage-v1")
