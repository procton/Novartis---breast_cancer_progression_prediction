"""Deterministic M8B.1 provenance, dependency, Kaggle-input and campaign reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REPORT_DATE = "2026-12-24"


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_model_provenance_registry(config: Mapping[str, Any], config_sha: str) -> dict[str, Any]:
    pins = config["asset_pins"]
    blocked = config["blocked_candidate_configurations"]
    registry: dict[str, Any] = {
        "schema_version": "m8b-model-provenance-registry-v1",
        "date": REPORT_DATE,
        "milestone": "M8B.1",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": config_sha,
        "review_scope": (
            "M8B.1 compliance and provenance gate for GPU-first research candidates: public availability, "
            "competition eligibility, licensing (including sponsor internal business use), attribution, "
            "pretraining-data provenance/overlap, exact pinned revisions/checkpoints, offline loading and "
            "GPU resource estimates (explicitly unverified on the local CPU-only host)."
        ),
        "gpu_runtime_measured": False,
        "local_gpu_absent": True,
        "shared_compliance_notes": [
            "No patient data were transmitted to any third-party service, hosted inference endpoint or external API.",
            "Model weights and caches are never committed to Git; they are attached through Owner-approved private Kaggle inputs with SHA-256 verification before loading.",
            "Public availability is not treated as automatic eligibility; custom or non-commercial licenses require explicit Owner/Architect approval before download, license acceptance or execution.",
            "Blocked checkpoints remain disabled in generated notebooks; no blocked package is imported or installed by default.",
            "All GPU memory, runtime, flash-attention and BF16 statements in this registry are engineering estimates only and were not measured on local hardware.",
            "K03 remains the unchanged reference deployment champion; M8B.1 research notebooks never generate or submit a Kaggle submission.",
        ],
        "model_families": {},
        "blocked_or_disabled_models": {},
        "owner_approval_requests": [],
        "excluded_candidate_configurations": [
            {
                "candidate_id": x.get("candidate_id"),
                "model_kind": x.get("model_kind"),
                "status": x.get("status"),
                "execution_enabled": x.get("execution_enabled"),
                "exclusion_reason": x.get("exclusion_reason"),
                "investigation_ref": x.get("investigation_ref"),
            }
            for x in config.get("excluded_candidate_configurations", [])
        ],
        "mitra_zero_shot_investigation": dict(config.get("mitra_zero_shot_investigation", {})),
        "manual_attachment_and_execution": {
            "model_source_root_default": config["gpu_runtime"]["default_kaggle_model_source_root"],
            "model_source_root_override_env": config["gpu_runtime"]["model_source_root_override_env"],
            "canonical_model_workspace_root_default": config["gpu_runtime"]["default_kaggle_model_root"],
            "model_workspace_root_override_env": config["gpu_runtime"]["model_workspace_root_override_env"],
            "canonical_model_root_env_assignment": config["gpu_runtime"]["model_root_override_env"],
            "automatic_asset_resolution_policy": dict(config["gpu_runtime"]["model_asset_resolution_policy"]),
            "manual_symlink_creation_required": False,
            "manual_path_editing_required": False,
            "weights_never_committed_to_git": True,
            "runtime_downloads_prohibited": True,
            "offline_loading_requires_verified_sha256": True,
        },
    }
    families = registry["model_families"]
    families["MITRA_V2"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "mitra_v2"],
        "excluded_candidate_ids": [c["candidate_id"] for c in config.get("excluded_candidate_configurations", []) if c.get("family") == "mitra_v2"],
        "zero_shot_investigation": dict(config.get("mitra_zero_shot_investigation", {})),
        "status": "ELIGIBLE_APACHE_2_0_AWAITING_OWNER_ATTACHMENT",
        "execution_enabled": True,
        "model_family": "Mitra-v2 Regressor (second-generation 2D transformer tabular foundation model)",
        "official_model_repository": "https://huggingface.co/autogluon/mitra-regressor-2",
        "official_finetune_repository": "https://huggingface.co/autogluon/mitra-finetune",
        "technical_report": "https://arxiv.org/abs/2609.04540",
        "model_revision_sha": pins["mitra_v2"]["huggingface_revision_sha"],
        "finetune_source_revision_sha": pins["mitra_v2"]["source_revision_sha"],
        "finetune_package": pins["mitra_v2"]["source_package"],
        "checkpoint": {
            "filename": pins["mitra_v2"]["checkpoint_filename"],
            "huggingface_repo": pins["mitra_v2"]["huggingface_repo"],
            "huggingface_revision_sha": pins["mitra_v2"]["huggingface_revision_sha"],
            "size_bytes": pins["mitra_v2"]["checkpoint_size_bytes"],
            "sha256": pins["mitra_v2"]["checkpoint_sha256"],
            "config_filename": pins["mitra_v2"]["config_filename"],
            "config_size_bytes": pins["mitra_v2"]["config_size_bytes"],
            "config_sha256": pins["mitra_v2"]["config_sha256"],
            "not_committed_to_git": True,
            "downloaded_to_local_gpu_cache": False,
        },
        "licensing": {
            "source_code_license": "Apache-2.0",
            "checkpoint_license": "Apache-2.0",
            "model_card_license": "apache-2.0",
            "commercial_use_allowed": True,
            "sponsor_internal_business_use_compatible": True,
            "noncommercial_restriction": False,
            "attribution_requirements": "Retain Apache-2.0 copyright/license notices and NOTICE content if present; identify modifications if redistributed.",
            "redistribution_requirements": "Apache-2.0 permissive; include license/notices with redistributed code/weights.",
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_PERMISSIVE_OPEN_SOURCE_PENDING_OWNER_ATTACHMENT",
            "pretraining_data_provenance": "Official model card/technical report describe purely synthetic tabular data sampled from a mix of random regressors and Hybrid SCM prior; no competition or external patient-level datasets.",
            "competition_data_overlap_assessment": "No competition patient records or raw CSVs used in pretraining according to official documentation; no de-anonymization/linkage attempted.",
            "public_availability_documented": True,
            "source_and_weight_licenses_documented": True,
        },
        "architecture_and_usage": {
            "architecture": "12-layer 2D transformer (row and column attention), 76.7M parameters, 1,000-bin distributional regression head; output point prediction is mean of predicted distribution.",
            "native_censored_survival_understanding": False,
            "censoring_aware_adaptation": "Accepted training-only Kaplan-Meier jackknife RMST pseudo-observations (horizons 365/730/1095; primary 730); risk = negative predicted pseudo-RMST; never clip pseudo-observations.",
            "risk_direction": "higher prediction means greater progression risk after negation of predicted RMST",
            "supported_context_sizes": "Upstream cap: fine-tune support up to 20,480 rows regression; prediction support up to 32,768 rows; wide tables automatically SVD-reduced to 256 features for regression.",
            "supported_feature_dimensions": "Compact encoded ~39 columns and acquisition-restricted transfer encoded ~151 columns are both within the upstream wide-table cap (256) and need no reduction.",
            "missing_value_handling": "Authoritative fold-local M5 preprocessing supplies finite numeric encoded features; no missing-category mapping invented.",
            "offline_checkpoint_loading": "Point mitra-finetune to verified local attachment directory (config.json + model.safetensors); HF_HUB_OFFLINE=1 and no auto download; SHA-256/size verified before loading.",
            "fit_predict_lifecycle": "Upstream public mitra-finetune API (run_view / MitraFinetune) combines loading, fitting and prediction in one subprocess call and exposes no persistent fitted state across predict calls; M8B.1a uses a single-upstream-call per component with all required query cases concatenated into one query matrix (clean+stress+invariance cases same fitted state), splits predictions by case, then releases resources. No fitted-state reuse is simulated. Parent-process torch CUDA peak statistics are not reported as worker memory; device-global memory polling via torch.cuda.mem_get_info and total wall time are reported with explicit limitations; separate loading/fit/inference timing is not exposed by upstream and reported null.",
            "gpu_resource_measurement_limitations": "Upstream subprocess execution prevents parent-process per-process peak allocated/reserved telemetry; device-global polling can miss short peaks and includes co-resident activity; model-loading/fit/inference split times are not exposed by upstream API. Stage A preflight measures actual device memory/wall and reports limitations explicitly.",
            "supported_inference_blocks": [
                "zero-shot in-context via run_view(..., fine_tune=False) is EXCLUDED under M8B.1d because non-stock ViewSpec hooks patch max_epochs=50 and default bagging creates eight child fits; true zero-shot semantics are not established",
                "short strongly regularized fine-tuning (predeclared reduced steps/lr/weight-decay variant; upstream recipe reference recorded)",
                "bagged fine-tuning using official AutoGluon 8-fold bagged recipe with inner-training validation only",
                "zero-shot-containing equal-weight ensemble is EXCLUDED under M8B.1d; unrelated TabICLv2, Mitra fine-tuning and native survival candidates remain active",
            ],
            "upstream_recipe_reference": "50-step full fine-tune, lr 1e-5, warmup 10, weight decay 0.3, 8-fold bagging; upstream heldout-in-support behavior is disabled in M8B (MITRA_HELDOUT_IN_SUPPORT=0) so outer-validation patients never enter any support or calibration partition.",
            "validation_partition_guard": "Inner-training partitions used for fine-tuning/early stopping; outer-validation and confirmation outcomes never enter support, fine-tuning or calibration.",
        },
        "gpu_requirements_estimate": {
            "status": "UNVERIFIED_ESTIMATE_NO_LOCAL_GPU",
            "checkpoint_weights_gb": round(pins["mitra_v2"]["checkpoint_size_bytes"] / (1024**3), 3),
            "estimated_peak_gpu_memory_gib_range": [10.0, 20.0],
            "estimate_basis": "Provisional planning range until Stage A preflight measures actual device memory; 76.7M parameters plus full fine-tuning optimizer/gradient/activation states and bag children. Flash-attn optional and not assumed.",
            "recommended_gpu_memory_gib_min": 16,
        },
    }
    families["TABICL_V2"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "tabicl_v2"],
        "status": "ELIGIBLE_BSD_3_CLAUSE_LOCAL_CHECKPOINT_VERIFIED",
        "execution_enabled": True,
        "model_family": "TabICLv2 regressor",
        "official_code_repository": "https://github.com/soda-inria/tabicl",
        "paper": "https://arxiv.org/abs/2602.11139",
        "source_revision": pins["tabicl_v2"]["source_revision_sha"],
        "source_package": pins["tabicl_v2"]["source_package"],
        "checkpoint": {
            "filename": pins["tabicl_v2"]["checkpoint_filename"],
            "huggingface_repo": pins["tabicl_v2"]["huggingface_repo"],
            "huggingface_revision_sha": pins["tabicl_v2"]["huggingface_revision_sha"],
            "size_bytes": pins["tabicl_v2"]["checkpoint_size_bytes"],
            "sha256": pins["tabicl_v2"]["checkpoint_sha256"],
            "m8a_local_sha256_verified": True,
            "not_committed_to_git": True,
            "downloaded_to_local_gpu_cache": False,
        },
        "licensing": {
            "source_code_license": "BSD-3-Clause",
            "checkpoint_license": "BSD-3-Clause",
            "model_card_license": "bsd-3-clause",
            "commercial_use_allowed": True,
            "sponsor_internal_business_use_compatible": True,
            "noncommercial_restriction": False,
            "attribution_requirements": "Retain BSD-3-Clause copyright/license/disclaimer notices; do not use Soda/Inria names for endorsement without permission; cite TabICLv2 paper.",
            "redistribution_requirements": "BSD-3-Clause permissive; include copyright, conditions and disclaimer.",
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_PERMISSIVE_OPEN_SOURCE",
            "pretraining_data_provenance": "Synthetic tabular prior per official README/paper; no competition or external patient data described.",
            "competition_data_overlap_assessment": "Synthetic prior only; no competition data in pretraining; local M8A checkpoint SHA-256 verified.",
            "public_availability_documented": True,
            "source_and_weight_licenses_documented": True,
        },
        "architecture_and_usage": {
            "native_censored_survival_understanding": False,
            "censoring_aware_adaptation": "Accepted training-only KM jackknife RMST pseudo-observations at 365/730/1095 days; primary 730; risk = negative predicted pseudo-RMST.",
            "exact_m8a_reference_config": {
                "candidate_id": "TABICL_V2_PSEUDO_RMST730_COMPACT",
                "original_device": "cpu",
                "m8b_device": "cuda",
                "n_estimators": 8,
                "batch_size": 8,
                "kv_cache": False,
                "use_amp": False,
                "outlier_threshold": 4.0,
                "memory_budget_mb": 1024,
                "random_state": 0,
                "allow_auto_download": False,
            },
            "extended_configurations": [
                "zero-shot estimator counts 8, 16 and 32 on compact and transfer spaces",
                "strongly regularized fine-tuning with 10 epochs, lr 1e-5, weight_decay 0.1, grad clip 1.0, early stopping on frozen inner-training validation, multiple seeds [0,1,2]",
                "fine-tuning with deterministic training-only bagging (4 bags, 0.8 fraction) and multi-seed averaging",
                "predeclared horizons 365/730/1095 days; horizon 730 primary",
            ],
            "supported_context_sizes": "Upstream pretrained on 300-48K samples; development folds contain ~774-782 context rows.",
            "supported_feature_dimensions": "Upstream pretrained on 2-100 columns; compact ~39 columns within; transfer ~151 columns exploratory with documented guidance caveat.",
            "offline_checkpoint_loading": "Explicit verified local checkpoint path; allow_auto_download=False; torch weights_only loading; HF_HUB_OFFLINE=1.",
            "fit_predict_lifecycle": "Explicit initialize -> fit exactly once -> predict all required query cases from retained fitted object -> release CUDA resources (TabICLRegressor / FinetunedTabICLRegressor support this lifecycle). Model loading, fit, inference and release durations are measured separately; in-process torch CUDA peak allocated/reserved statistics are reported only for in-process execution.",
            "gpu_resource_measurement_limitations": "In-process torch peak allocated/reserved covers the notebook Python process only; actual Kaggle GPU behavior must be measured during Stage A preflight before scaling.",
            "upstream_api_2_2_1_configuration_compatibility": {
                "pinned_package": "tabicl==2.2.1",
                "actual_pypi_constructor_findings": "TabICLRegressor.__init__ supports batch_size/kv_cache/use_amp/inference_config but no memory_budget_mb kwarg; FinetunedTabICLRegressor.__init__ is keyword-only and supports amp plus extra_regressor_kwargs but no batch_size/kv_cache/use_amp/memory_budget_mb direct kwargs.",
                "resource_control_preservation": "memory_budget_mb=1024 is translated explicitly to supported InferenceConfig safety_factor fields on TabICLRegressor (COL_CONFIG/ROW_CONFIG/ICL_CONFIG), computed as min(1.0, max(1e-9, memory_budget_mb/device_total_memory_mb)) with locked 16 GiB target fallback when total memory is unavailable; no silent drop. For FinetunedTabICLRegressor, inner-inference controls batch_size/kv_cache/use_amp/translated inference_config are routed through supported extra_regressor_kwargs to inner TabICLRegressor and recorded in metadata.",
                "api_validation": "Constructor signatures and fit/predict signatures are inspected and bound at runtime; unsupported resource controls raise actionable ModelAdapterError rather than being dropped. Actual PyPI tabicl==2.2.1 wheel validated locally on CPU synthetic data for constructor + fit + predict (zero-shot and fine-tuning).",
            },
        },
        "gpu_requirements_estimate": {
            "status": "UNVERIFIED_ESTIMATE_NO_LOCAL_GPU",
            "checkpoint_weights_gb": round(pins["tabicl_v2"]["checkpoint_size_bytes"] / (1024**3), 3),
            "estimated_peak_gpu_memory_gib_range": [2.0, 8.0],
            "estimate_basis": "Provisional planning range until Stage A preflight measures actual device memory; 114 MB checkpoint plus up to 32 estimator members/context activations.",
            "recommended_gpu_memory_gib_min": 16,
        },
    }
    blocked_details = {
        "TABPFN_3_5": ("tabpfn_3_5", ["TABPFN_3_5_ZEROSHOT_RMST730_COMPACT", "TABPFN_3_5_FAST_ZEROSHOT_RMST730_COMPACT"], "tabpfn_3_5"),
        "TABPFN_V2_FALLBACK": ("tabpfn_v2_fallback", ["TABPFN_V2_FALLBACK_RMST730_COMPACT"], "tabpfn_v2_fallback"),
        "TABFM": ("tabfm", ["TABFM_V1_1_0_ZEROSHOT_RMST730_COMPACT"], "tabfm"),
        "TABDPT": ("tabdpt", ["TABDPT_V1_3_ZEROSHOT_RMST730_COMPACT"], "tabdpt"),
    }
    for label, (family_key, candidate_ids, asset_key) in blocked_details.items():
        comp = config["model_compliance"][family_key]
        pin = pins[asset_key]
        entry = {
            "candidate_ids": candidate_ids,
            "status": comp["status"],
            "execution_enabled": False,
            "owner_approval_required": True,
            "model_family": comp.get("license", ""),
            "official_repository": f"https://huggingface.co/{pin['huggingface_repo']}",
            "huggingface_repo": pin["huggingface_repo"],
            "huggingface_revision_sha": pin["huggingface_revision_sha"],
            "license": pin["license"],
            "files": [
                {
                    "filename": item["filename"],
                    "role": item.get("role"),
                    "size_bytes": item["size_bytes"],
                    "sha256": item["sha256"],
                }
                for item in pin["files"]
            ],
            "download_or_execution_performed": False,
            "checkpoint_attached": False,
            "pretraining_data_provenance": (
                "Official card/paper describe synthetic tabular priors for TabFM; TabDPT is pretrained on real-world tabular datasets and requires provenance/overlap assessment."
                if family_key in {"tabfm", "tabdpt"}
                else "Official TabPFN model card/paper describe synthetic tabular priors; v3.5 weights are gated with professional-user confirmation fields."
            ),
            "reason": comp["reason"],
            "required_owner_action": comp["required_action"],
        }
        if family_key == "tabpfn_3_5":
            entry["license_name"] = "TABPFN-3.5 Non-Commercial License v1.0"
            entry["license_findings"] = (
                "Custom prior-labs non-commercial license; permits research/internal evaluation and enumerates qualifying data-science-competition "
                "non-commercial purposes subject to conditions, but requires Owner confirmation of professional-user eligibility, prize-bearing competition "
                "participation, competition winner-delivery and offline model attachment/redistribution terms. No download, account acceptance or execution."
            )
            entry["gated_hub_acceptance"] = "Not accepted; requires Organization/Role/Use-case confirmation and professional-user license acceptance by Owner."
            registry["owner_approval_requests"].append(
                {
                    "request_id": "M8B-OWNER-APPROVAL-TABPFN-3.5",
                    "model_family": "TabPFN 3.5 and 3.5-Fast",
                    "pinned_revision": pin["huggingface_revision_sha"],
                    "specific_questions": [
                        "Confirm professional-user eligibility under the TABPFN-3.5 Non-Commercial License v1.0 for the Owner/team.",
                        "Confirm prize-bearing Kaggle competition participation and any winner-delivery/licensing obligations are compatible with this competition.",
                        "Confirm offline attachment and redistribution restrictions for submitted notebooks/model outputs.",
                        "Authorize exact checkpoint files and SHA-256 hashes to attach privately; do not enable until explicitly approved.",
                    ],
                    "cheaper_faster_variant": "tabpfn-v3.5-fast-20260909.safetensors (334,181,708 bytes) if approved alongside strongest checkpoint.",
                }
            )
        elif family_key == "tabpfn_v2_fallback":
            entry["license_findings"] = (
                "Prior Labs License 1.1 custom attribution/naming obligations; no specific pinned v2 checkpoint approved; latest tabpfn package default weights are v3.5 under non-commercial license and are not used."
            )
            registry["owner_approval_requests"].append(
                {
                    "request_id": "M8B-OWNER-APPROVAL-TABPFN-V2-FALLBACK",
                    "model_family": "TabPFN v2 regressor fallback",
                    "pinned_revision": pin["huggingface_revision_sha"],
                    "specific_questions": [
                        "Explicitly approve pinning tabpfn-v2-regressor-v2_default.ckpt with SHA-256 and confirm Prior Labs License 1.1 attribution/naming/redistribution compatibility.",
                        "Confirm fallback must never silently substitute another checkpoint version.",
                    ],
                }
            )
        elif family_key == "tabfm":
            entry["license_findings"] = (
                "Code is Apache-2.0, but model weights use the TabFM Non-Commercial License v1.0; commercial sponsor/prize competition use is not approved without separate terms."
            )
            registry["owner_approval_requests"].append(
                {
                    "request_id": "M8B-OWNER-APPROVAL-TABFM",
                    "model_family": "Google TabFM 1.1.0 PyTorch regression",
                    "pinned_revision": pin["huggingface_revision_sha"],
                    "specific_questions": [
                        "Confirm whether non-commercial model-weight license is acceptable for this prize-bearing competition or obtain separate terms.",
                        "Authorize attachment of regression/model.safetensors with pinned SHA-256; offline loading, context size and GPU memory remain unverified.",
                    ],
                }
            )
        elif family_key == "tabdpt":
            entry["license_findings"] = (
                "Model card and inference repository are Apache-2.0, but TabDPT is pretrained on real-world tabular datasets; provenance and potential competition-data overlap are not yet resolved."
            )
            registry["owner_approval_requests"].append(
                {
                    "request_id": "M8B-OWNER-APPROVAL-TABDPT",
                    "model_family": "TabDPT v1.3",
                    "pinned_revision": pin["huggingface_revision_sha"],
                    "specific_questions": [
                        "Provide/approve a documented real-world pretraining-data provenance and competition-overlap assessment.",
                        "Authorize attachment of tabdpt1_3.safetensors with pinned SHA-256 and confirm probabilistic output/GPU compatibility.",
                    ],
                }
            )
        registry["blocked_or_disabled_models"][label] = entry

    families["NATIVE_CENSORING_SURVIVAL"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "native_censoring_survival"],
        "status": "ELIGIBLE_LOCAL_ORIGINAL_CODE",
        "execution_enabled": True,
        "model_family": "Original M8B native block-attention discrete-time survival network",
        "source": "Original project implementation in src/novartis_pfs/m8b/native_survival.py; no external pretrained weights",
        "competition_eligibility": {
            "status": "ELIGIBLE_LOCAL_ORIGINAL_CODE",
            "pretraining_data_provenance": "No pretraining; trained from scratch inside each outer-training fold on authorized registry development data only.",
            "competition_data_overlap_assessment": "Not applicable (no external weights or datasets).",
        },
        "licensing": {
            "new_local_code_license": "Project repository research code; no third-party checkpoint",
            "runtime_dependency_license": "PyTorch (BSD-style) pinned in GPU dependency manifest",
        },
        "architecture_and_usage": {
            "purpose": "Task-specific censoring-aware architecture prioritizing information not fully captured by prior aggregated baselines: modality-block tokens from acquisition-restricted M5 transfer features (including longitudinal values through Day 99), explicit per-patient raw block-presence masks, learned missing-modality tokens, small block-attention encoder, discrete-time censoring-aware likelihood, optional comparable-pair ranking.",
            "censoring_aware_likelihood": "Observed event in bin k: log h_k + sum_{j<k} log(1-h_j); right-censored in bin k: sum_{j<=k} log(1-h_j); early-censored patients never labeled confirmed non-progressors.",
            "pairwise_ranking_auxiliary": "Optional mean softplus(-(s_i-s_j)) over comparable pairs with predeclared lambda=0.1 variant; primary lambda=0 variant also predeclared.",
            "risk_conversion": "negative trapezoidal RMST to 1095 days from mean interval hazards averaged over seeds [0,1,2]",
            "parameter_control": "Small model (d_model=32, 1 layer, 2 heads, feed-forward 64, dropout 0.2) under a predeclared 200k parameter budget; fixed 80 epochs, AdamW lr 0.002, weight decay 0.05, gradient clip 1.0, no outcome-based tuning.",
            "missing_modality_handling": "Explicit block presence flags computed from raw Day<=99 features without outcomes plus learned missing token; imputed numerical values do not erase missing-modality semantics.",
        },
        "gpu_requirements_estimate": {
            "status": "UNVERIFIED_ESTIMATE_NO_LOCAL_GPU",
            "estimated_peak_gpu_memory_gib_range": [0.5, 2.0],
            "estimate_basis": "Sub-200k parameter network, ~150 encoded features, 3 seeds sequentially; not measured.",
            "recommended_gpu_memory_gib_min": 8,
        },
    }
    families["CPU_CATBOOST_COX"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "cpu_catboost_cox"],
        "status": "ELIGIBLE_LOCAL_CPU_OPEN_SOURCE",
        "execution_enabled": True,
        "model_family": "CatBoost native Cox survival",
        "source_package": "catboost==1.2.10",
        "license": "Apache-2.0",
        "pretraining_data_provenance": "No pretrained weights; local CPU model fit on training folds only.",
        "label_semantics": "positive landmark-relative time for observed event, negative time for right-censoring; risk = native Cox margin",
        "local_execution_scope": "local isolated CPU environment; not included in GPU research notebooks",
    }
    families["CPU_CATBOOST_AFT"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "cpu_catboost_aft"],
        "status": "ELIGIBLE_LOCAL_CPU_OPEN_SOURCE",
        "execution_enabled": True,
        "model_family": "CatBoost native SurvivalAft",
        "source_package": "catboost==1.2.10",
        "license": "Apache-2.0",
        "pretraining_data_provenance": "No pretrained weights; local CPU model fit on training folds only.",
        "label_semantics": "2D target lower=landmark-relative time, upper=time for observed event and -1 for right-censoring; risk = negative predicted survival time",
        "local_execution_scope": "local isolated CPU environment; not included in GPU research notebooks",
    }
    families["CPU_SURVIVAL_FOREST"] = {
        "candidate_ids": [c["candidate_id"] for c in config["candidates"] if c["family"] == "cpu_survival_forest"],
        "status": "ELIGIBLE_LOCAL_CPU_RECOVERED_TOOLCHAIN",
        "execution_enabled": True,
        "model_family": "RandomSurvivalForest and ExtraSurvivalTrees",
        "source_package": "scikit-survival==0.28.0",
        "license": "GPL-3.0",
        "pretraining_data_provenance": "No pretrained weights; local CPU trees fit on training folds only using scikit-survival structured event/time targets.",
        "local_execution_scope": "local isolated Python 3.12 environment experiments/local/m8b/venv_cpu; not included in GPU research notebooks",
        "recovered_toolchain_note": "M8A local toolchain blockage resolved in separate isolated Python 3.12 environment (scikit-learn 1.9.1, scikit-survival 0.28.0, catboost 1.2.10); main accepted .venv unchanged.",
    }
    return registry


def build_dependency_manifest(config: Mapping[str, Any], config_sha: str) -> dict[str, Any]:
    dep = config["gpu_runtime_dependencies"]
    return {
        "schema_version": "m8b-gpu-dependency-manifest-v2",
        "date": REPORT_DATE,
        "milestone": "M8B.1",
        "runtime_profile_milestone": dep["runtime_profile_milestone"],
        "config_sha256": config_sha,
        "runtime_profile_id": dep["runtime_profile_id"],
        "runtime_profile_version": dep["runtime_profile_version"],
        "target_environment": dep["target_environment"],
        "python_requires": dep["python_requires"],
        "python_version_series": "3.13",
        "native_runtime_packages": dict(dep["native_runtime_packages"]),
        "additional_packages": dict(dep["additional_packages"]),
        "pinned_packages": dict(dep["pinned_packages"]),
        "additional_kaggle_install_dependencies": list(dep["additional_kaggle_install_dependencies"]),
        "kaggle_native_package_reinstall_prohibited": True,
        "kaggle_native_package_names_protected": list(dep["kaggle_native_package_names_protected"]),
        "kaggle_setup_policy": dep["kaggle_setup_policy"],
        "required_import_modules": list(dep["required_import_modules"]),
        "module_version_probes": dict(dep["module_version_probes"]),
        "modules_without_exposed_version": list(dep["modules_without_exposed_version"]),
        "torch_cuda_build_policy": dict(dep["torch_cuda_build_policy"]),
        "target_gpu_hardware": dict(dep["target_gpu_hardware"]),
        "fresh_process_import_diagnostics": dict(dep["fresh_process_import_diagnostics"]),
        "model_asset_resolution": {
            "default_source_root": config["gpu_runtime"]["default_kaggle_model_source_root"],
            "source_override_env": config["gpu_runtime"]["model_source_root_override_env"],
            "canonical_workspace_root_default": config["gpu_runtime"]["default_kaggle_model_root"],
            "workspace_override_env": config["gpu_runtime"]["model_workspace_root_override_env"],
            "canonical_env_assignment": config["gpu_runtime"]["model_root_override_env"],
            "policy": dict(config["gpu_runtime"]["model_asset_resolution_policy"]),
            "approved_files_from_locked_asset_pins": [
                {
                    "asset_id": "mitra_v2",
                    "filename": config["asset_pins"]["mitra_v2"]["checkpoint_filename"],
                    "size_bytes": config["asset_pins"]["mitra_v2"]["checkpoint_size_bytes"],
                    "sha256": config["asset_pins"]["mitra_v2"]["checkpoint_sha256"],
                    "canonical_relative_path": "mitra-v2/" + config["asset_pins"]["mitra_v2"]["checkpoint_filename"],
                },
                {
                    "asset_id": "mitra_v2",
                    "filename": config["asset_pins"]["mitra_v2"]["config_filename"],
                    "size_bytes": config["asset_pins"]["mitra_v2"]["config_size_bytes"],
                    "sha256": config["asset_pins"]["mitra_v2"]["config_sha256"],
                    "canonical_relative_path": "mitra-v2/" + config["asset_pins"]["mitra_v2"]["config_filename"],
                },
                {
                    "asset_id": "tabicl_v2",
                    "filename": config["asset_pins"]["tabicl_v2"]["checkpoint_filename"],
                    "size_bytes": config["asset_pins"]["tabicl_v2"]["checkpoint_size_bytes"],
                    "sha256": config["asset_pins"]["tabicl_v2"]["checkpoint_sha256"],
                    "canonical_relative_path": "tabicl-v2/" + config["asset_pins"]["tabicl_v2"]["checkpoint_filename"],
                },
            ],
        },
        "runtime_verification": {
            "verify_python_version_range_at_startup": True,
            "verify_package_distribution_metadata_versions_at_startup": True,
            "verify_imported_module_versions_at_startup": True,
            "distinguish_distribution_metadata_from_imported_module_versions": True,
            "verify_torch_cuda_build_suffix_explicitly": True,
            "verify_pytorch_cuda_availability": True,
            "verify_actual_gpu_tensor_execution": True,
            "run_fresh_process_import_diagnostics_in_preflight": True,
            "fresh_process_diagnostics_required_for_stage_b_gate": True,
            "fail_loud_on_missing_or_version_mismatch": True,
            "require_cuda_for_gpu_research_notebooks": True,
            "cpu_fallback_prohibited_for_gpu_notebooks": True,
            "detect_actual_gpu_name_compute_capability_and_memory": True,
            "bf16_or_flash_attention_assumed": False,
            "runtime_pip_install_commands_present": False,
            "custom_dependency_bundles": False,
            "internet_required_during_execution": False,
            "checkpoint_runtime_profile_invalidation": True,
        },
        "compatibility_evidence": {
            **dict(dep["compatibility_evidence"]),
            "direct_dependency_constraints": {
                "numpy==2.1.3": "requires_python>=3.10; cp313 manylinux x86_64 wheel available",
                "pandas==2.3.3": "requires_python>=3.9; numpy>=1.26 for Python>=3.12; satisfied by numpy 2.1.3",
                "scipy==1.16.3": "requires_python>=3.11; numpy<2.6,>=1.25.2; satisfied by numpy 2.1.3",
                "scikit-learn==1.6.1": "requires_python>=3.9; numpy>=1.19.5, scipy>=1.6.0, joblib>=1.2, threadpoolctl>=3.1; all satisfied",
                "torch==2.11.0+cu130": "requires_python>=3.10; cp313 linux x86_64 wheel metadata Version 2.11.0+cu130; CUDA toolkit 13.0.2 deps; no BF16/FlashAttention requirement",
                "mitra-finetune==0.3.0": "requires_python>=3.11; numpy>=1.24, scikit-learn>=1.4, torch>=2.1; satisfied",
                "autogluon.tabular[mitra]==1.6.4": "requires_python>=3.10,<3.14; numpy<2.6,>=1.25, scipy<1.19,>=1.5.4, pandas<2.4,>=2.0, scikit-learn<1.10,>=1.4, torch>=2.10,<2.14 for mitra extra; all satisfied",
                "tabarena==0.1.0": "requires_python>=3.11,<3.14; autogluon.tabular<1.7,>=1.6, autogluon.core[ray]<1.7,>=1.6; resolves cleanly with proposed pins",
                "tabicl==2.2.1": "requires_python>=3.10; torch>=2.2, scikit-learn>=1.3, einops>=0.7, tokenizers>=0.20; satisfied; top-level module does not expose __version__",
                "lifelines==0.30.3": "requires_python>=3.11; numpy>=1.14, scipy>=1.7, pandas<3.0,>=2.1; all satisfied",
            },
            "resolver_clean": True,
            "selected_key_transitives": dict(dep["compatibility_evidence"]["selected_key_transitives"]),
        },
        "compatibility_notes": [
            dep["torch_pin_rationale"],
            "Python 3.13 native profile uses Kaggle-native numpy==2.1.3, pandas==2.3.3, scipy==1.16.3, scikit-learn==1.6.1, torch==2.11.0+cu130; these packages must be verified in place and not replaced via Kaggle Install dependencies.",
            "Additional Kaggle Install dependencies are limited to mitra-finetune==0.3.0, autogluon.tabular[mitra]==1.6.4, tabarena==0.1.0, tabicl==2.2.1 and lifelines==0.30.3; none pins or upgrades a native scientific/CUDA package.",
            "autogluon.tabular[mitra]==1.6.4 constrains numpy<2.6, scipy<1.19, pandas<2.4, scikit-learn<1.10, torch>=2.10,<2.14; the native profile satisfies every constraint.",
            "tabarena==0.1.0 pulls autogluon.core[ray] and transitive packages (e.g. ray) but all direct constraints are satisfied by the native profile; resolver selected 151 packages cleanly with zero conflicts.",
            "tabicl==2.2.1 and tabarena==0.1.0 top-level modules do not expose __version__; their installed distribution metadata is strictly verified while the module import is verified by fresh-process diagnostics. All other pinned modules expose __version__ and are verified separately from distribution metadata.",
            "Torch 2.11.0+cu130 local PEP 440 CUDA build suffix is verified explicitly for distribution metadata and imported torch.__version__; base-only or other CUDA suffixes fail loudly without silent stripping.",
            "Tesla T4 compatibility does not require BF16 or FlashAttention; GPU tensor execution is verified on CUDA and the profile records runtime BF16 support without requiring it.",
            "Do not assume the local CPU torch 2.16.0+cpu or local accepted .venv numpy 2.5.5 environment exists on Kaggle; local .venv remains unchanged and is not the Kaggle runtime profile.",
        ],
        "kaggle_setup_instructions": {
            "mechanism": "Kaggle Notebook Settings -> Install dependencies",
            "native_runtime_package_versions_expected_preexisting": dict(dep["native_runtime_packages"]),
            "native_packages_do_not_reinstall": True,
            "additional_requirements_list_only": list(dep["additional_kaggle_install_dependencies"]),
            "do_not_add_to_install_dependencies": list(dep["kaggle_native_package_names_protected"]),
            "note": "Configure only additional_kaggle_install_dependencies; no runtime package installation commands or custom dependency bundles are present in generated notebooks. Native Python 3.13 scientific/CUDA packages must remain untouched.",
        },
        "blocked_or_conditional_packages": {
            "installed_by_default": False,
            "blocked_model_packages": {
                "tabpfn": {"candidate_pin_if_approved": "tabpfn==10.5.0", "downloaded": False, "installed": False, "status": "BLOCKED_PENDING_OWNER_APPROVAL"},
                "tabfm": {"candidate_pin_if_approved": "tabfm==1.0.1", "downloaded": False, "installed": False, "status": "BLOCKED_PENDING_APPROVAL"},
                "tabdpt": {"candidate_pin_if_approved": "tabdpt==1.3.2", "downloaded": False, "installed": False, "status": "BLOCKED_PENDING_APPROVAL"},
            },
            "note": "Do not install/import blocked packages in the default research notebooks; approval requires an explicit dependency/attachment update and provenance gate.",
        },
        "local_research_environment_preserved": {
            **dep["local_research_environment_preserved"],
            "main_accepted_venv_unchanged": True,
            "not_modified_by_m8b1b": True,
        },
        "local_cpu_isolated_environment": {
            **dep["local_cpu_isolated_env"],
            "isolated_from_main_accepted_venv": True,
            "main_accepted_venv_unchanged": True,
            "verified_symbols": ["sksurv.ensemble.RandomSurvivalForest", "sksurv.ensemble.ExtraSurvivalTrees", "catboost.CatBoostRegressor(loss_function='Cox'/'SurvivalAft')"],
        },
        "preflight_execution_policy": dict(config["gpu_runtime"].get("preflight_execution_policy", {})),
        "accelerated_screening_policy": dict(config["gpu_runtime"].get("accelerated_screening_policy", {})),
        "native_survival_preflight_policy": dict(config["gpu_runtime"].get("native_survival_preflight_policy", {})),
        "kaggle_environment_contract": {
            "exact_default_competition_data_root": "/kaggle/input/competitions/novartis-breastcancer",
            "local_data_root_override_env": "M8B_DATA_ROOT",
            "legacy_alternate_data_root_aliases": [],
            "runtime_profile_id": dep["runtime_profile_id"],
            "native_runtime_packages_not_replaced": True,
            "additional_dependencies_only_via_kaggle_install_dependencies": True,
            "fresh_process_import_diagnostics_required_in_preflight": True,
            "automatic_model_asset_resolution_required_in_preflight": True,
            "checkpoint_runtime_profile_invalidation": True,
            "internet_access_prohibited": True,
            "approved_checksum_verified_pretrained_checkpoints_only": True,
            "plain_human_readable_python_notebooks": True,
            "encoded_modules_or_dynamic_source_reconstruction_prohibited": True,
            "research_notebooks_must_not_access_competition_test_cohort_or_create_submission_file": True,
            "stage_a_preflight_required_before_stage_b": True,
            "candidate_level_preflight_eligibility_required": True,
            "partial_candidate_eligibility_allowed": True,
            "unverified_failed_blocked_candidates_never_admitted": True,
            "gpu_only_preflight_no_independent_cpu_training": True,
            "cpu_gpu_training_parity_status": "NOT_EVALUATED_GPU_ONLY",
            "stage_b_first_fold_result_and_resources_persisted_immediately": True,
            "stage_c_and_stage_d_require_explicit_architect_owner_authorization_after_stage_b_review": True,
            "blocked_models_never_downloaded_or_executed": True,
        },
        "verification_status": {
            "local_cpu_isolated_environment_verified": True,
            "local_research_environment_preserved": True,
            "profile_compatibility_static_resolution_verified": True,
            "owner_reported_t4_fresh_process_observation_external_only": True,
            "local_gpu_environment_verified": False,
            "kaggle_gpu_environment_verified": False,
            "gpu_runtime_and_memory_estimates_unverified": True,
            "stage_a_preflight_resource_measurement_required_before_scaling": True,
        },
        "host_hardware_statement": "Local host has no CUDA GPU; all GPU runtime/memory figures are estimates only until Owner executes the research notebooks on Kaggle. Owner-reported fresh-process T4 observation is external evidence only; final verification occurs in Stage A preflight on Kaggle.",
    }


def build_kaggle_input_manifest(config: Mapping[str, Any], config_sha: str) -> dict[str, Any]:
    pins = config["asset_pins"]
    gr = config["gpu_runtime"]
    model_source_root = gr["default_kaggle_model_source_root"]
    model_root = gr["default_kaggle_model_root"]
    assets: list[dict[str, Any]] = [
        {
            "attachment_id": "mitra_v2",
            "model_family": "Mitra-v2 Regressor",
            "status": "ELIGIBLE_REQUIRED_OWNER_ATTACHMENT",
            "attachment_enabled": True,
            "required_for_preflight": True,
            "source_repository": pins["mitra_v2"]["huggingface_repo"],
            "source_revision_sha": pins["mitra_v2"]["huggingface_revision_sha"],
            "license": pins["mitra_v2"]["license"],
            "source_url": f"https://huggingface.co/{pins['mitra_v2']['huggingface_repo']}/tree/{pins['mitra_v2']['huggingface_revision_sha']}",
            "files": [
                {
                    "filename": pins["mitra_v2"]["checkpoint_filename"],
                    "expected_source_filename": pins["mitra_v2"]["checkpoint_filename"],
                    "expected_source_mount": model_source_root,
                    "source_discovery": "recursive_by_locked_filename_size_sha256",
                    "expected_canonical_subpath": "mitra-v2/model.safetensors",
                    "expected_canonical_workspace_path": f"{model_root}/mitra-v2/model.safetensors",
                    "canonical_symlink_only": True,
                    "expected_size_bytes": pins["mitra_v2"]["checkpoint_size_bytes"],
                    "sha256": pins["mitra_v2"]["checkpoint_sha256"],
                    "role": "model_weights",
                },
                {
                    "filename": pins["mitra_v2"]["config_filename"],
                    "expected_source_filename": pins["mitra_v2"]["config_filename"],
                    "expected_source_mount": model_source_root,
                    "source_discovery": "recursive_by_locked_filename_size_sha256",
                    "expected_canonical_subpath": "mitra-v2/config.json",
                    "expected_canonical_workspace_path": f"{model_root}/mitra-v2/config.json",
                    "canonical_symlink_only": True,
                    "expected_size_bytes": pins["mitra_v2"]["config_size_bytes"],
                    "sha256": pins["mitra_v2"]["config_sha256"],
                    "role": "model_config_json",
                },
            ],
            "verification_before_load": "runtime SHA-256 and size verification of both files; mismatch fails loudly",
            "offline_loading_only": True,
            "allow_auto_download": False,
            "attribution_note": "Apache-2.0; retain license/notice information with the private attachment.",
        },
        {
            "attachment_id": "tabicl_v2",
            "model_family": "TabICLv2 regressor",
            "status": "ELIGIBLE_REQUIRED_OWNER_ATTACHMENT",
            "attachment_enabled": True,
            "required_for_preflight": True,
            "source_repository": pins["tabicl_v2"]["huggingface_repo"],
            "source_revision_sha": pins["tabicl_v2"]["huggingface_revision_sha"],
            "source_code_revision_sha": pins["tabicl_v2"]["source_revision_sha"],
            "license": pins["tabicl_v2"]["license"],
            "source_url": f"https://huggingface.co/{pins['tabicl_v2']['huggingface_repo']}/resolve/{pins['tabicl_v2']['huggingface_revision_sha']}/{pins['tabicl_v2']['checkpoint_filename']}",
            "files": [
                {
                    "filename": pins["tabicl_v2"]["checkpoint_filename"],
                    "expected_source_filename": pins["tabicl_v2"]["checkpoint_filename"],
                    "expected_source_mount": model_source_root,
                    "source_discovery": "recursive_by_locked_filename_size_sha256",
                    "expected_canonical_subpath": "tabicl-v2/tabicl-regressor-v2-20260212.ckpt",
                    "expected_canonical_workspace_path": f"{model_root}/tabicl-v2/tabicl-regressor-v2-20260212.ckpt",
                    "canonical_symlink_only": True,
                    "expected_size_bytes": pins["tabicl_v2"]["checkpoint_size_bytes"],
                    "sha256": pins["tabicl_v2"]["checkpoint_sha256"],
                    "role": "model_weights",
                    "m8a_local_sha256_verified": True,
                }
            ],
            "verification_before_load": "runtime SHA-256 and size verification; mismatch fails loudly",
            "offline_loading_only": True,
            "allow_auto_download": False,
            "attribution_note": "BSD-3-Clause; retain copyright/license/disclaimer notice with private attachment.",
        },
    ]
    for blocked_id, asset_key in (
        ("tabpfn_3_5", "tabpfn_3_5"),
        ("tabpfn_v2_fallback", "tabpfn_v2_fallback"),
        ("tabfm", "tabfm"),
        ("tabdpt", "tabdpt"),
    ):
        pin = pins[asset_key]
        files = [
            {
                "filename": item["filename"],
                "expected_canonical_subpath_if_approved": f"{blocked_id}/{item['filename']}",
                "expected_canonical_workspace_path_if_approved": f"{model_root}/{blocked_id}/{item['filename']}",
                "expected_size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
                "role": item.get("role"),
            }
            for item in pin["files"]
        ]
        assets.append(
            {
                "attachment_id": blocked_id,
                "model_family": pin["model_family"],
                "status": pin["status"],
                "attachment_enabled": False,
                "required_for_preflight": False,
                "do_not_attach_or_load_until_owner_approved": True,
                "source_repository": pin["huggingface_repo"],
                "source_revision_sha": pin["huggingface_revision_sha"],
                "license": pin["license"],
                "files": files,
                "verification_before_load": "not enabled; if separately approved, verify SHA-256/size before loading",
                "offline_loading_only": True,
                "allow_auto_download": False,
                "reason_disabled": pin["reason"],
            }
        )
    return {
        "schema_version": "m8b-kaggle-input-manifest-v1",
        "date": REPORT_DATE,
        "milestone": "M8B.1",
        "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
        "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
        "config_sha256": config_sha,
        "competition_data_input": {
            "default_kaggle_competition_data_root": config["gpu_runtime"]["default_kaggle_competition_data_root"],
            "exact_default_root_enforced": True,
            "legacy_alternate_data_root_aliases": list(config["gpu_runtime"]["kaggle_competition_data_root_aliases"]),
            "local_override_env": config["gpu_runtime"]["data_root_override_env"],
            "directory_structure": "identical to local data/ root (train.csv and train/ eight supplementary tables; test files exist in competition root but are prohibited for research notebooks)",
            "research_training_only_required_paths": [
                "train.csv",
                "train/ECG.csv",
                "train/ECOG.csv",
                "train/VS.csv",
                "train/QS1.csv",
                "train/QS2.csv",
                "train/PriorMED.csv",
                "train/PriorRAD.csv",
                "train/PriorSUR.csv",
            ],
            "forbidden_paths_for_research": ["test.csv", "test/"],
            "test_data_access_prohibited": True,
            "raw_competition_data_never_exported_by_notebooks": True,
        },
        "model_attachment_input": {
            "model_source_root_default": model_source_root,
            "model_source_root_override_env": gr["model_source_root_override_env"],
            "canonical_model_workspace_root_default": model_root,
            "model_workspace_root_override_env": gr["model_workspace_root_override_env"],
            "canonical_model_root_env_assignment": gr["model_root_override_env"],
            "model_asset_resolution_policy": dict(gr["model_asset_resolution_policy"]),
            "supported_source_layouts": ["flattened", "nested", "canonical_nested"],
            "manual_symlink_creation_required": False,
            "manual_path_editing_required": False,
            "weights_not_committed_to_git": True,
            "internet_disabled_during_execution": True,
            "runtime_download_prohibited": True,
            "checksum_verification_required_before_use": True,
            "attachment_assets": assets,
        },
        "owner_attachment_steps": [
            "Create/use a private Owner-controlled Kaggle dataset/input (never public) containing the three approved files (flattened or nested layout both supported).",
            "Attach the private dataset to the private research notebook so it mounts at `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT` to the actual mount/local source).",
            "The notebook automatically recursively locates the locked filenames, verifies locked size/SHA-256 and creates/reuses canonical symbolic links under `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`), then sets `M8B_MODEL_ROOT` automatically; no manual symlinks or path edits are needed.",
            "Do not attach any blocked checkpoint (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) until explicit Owner approval is recorded; blocked families are never discovered for execution or loaded.",
        ],
    }


def build_campaign_plan_markdown(config: Mapping[str, Any], config_sha: str) -> str:
    gpu = config["gpu_runtime"]
    lines = [
        "# M8B.1d — Accelerated GPU Research Campaign Plan",
        "",
        f"Date: {REPORT_DATE}",
        "Milestone: **M8B.1 / M8B.1b runtime alignment / M8B.1c automatic model-asset resolution / M8B.1d accelerated GPU research**",
        f"Starting accepted checkpoint: `{config['starting_checkpoint']}`",
        f"Config SHA-256: `{config_sha}`",
        "Status: **PREPARED LOCALLY — no Kaggle GPU execution or submission performed by Executor.** K03 remains the unchanged reference deployment champion.",
        "",
        "## 1. Scope and guardrails",
        "",
        f"- Kaggle-native runtime profile: `{config['gpu_runtime_dependencies']['runtime_profile_id']}` v{config['gpu_runtime_dependencies']['runtime_profile_version']} (Python 3.13; native packages verified in place, **not** reinstalled via Kaggle Install dependencies).",
        "- Exact additional Kaggle Install dependencies (only these): " + ", ".join(f"`{s}`" for s in config["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"]) + ".",
        "- Native runtime packages expected preexisting: " + ", ".join(f"`{p}=={v}`" for p, v in config["gpu_runtime_dependencies"]["native_runtime_packages"].items()) + "; strict verification checks distribution metadata separately from imported module __version__, including explicit torch `+cu130` CUDA suffix.",
        "- Stage A preflight runs fresh-process import diagnostics and a real CUDA tensor operation; incompatible checkpoints from previous profiles are rejected by explicit runtime profile identity and config SHA-256.",
        "- Automatic approved-model asset resolution: default read-only source `/kaggle/input/datasets/procton/m8b-approved-models` (override `M8B_MODEL_SOURCE_ROOT`), recursive lookup of the 3 locked files (flattened/nested), locked size/SHA-256 verification against `asset_pins`, canonical symlink-only workspace `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`) created/reused before model initialization, then `M8B_MODEL_ROOT` set to the canonical root. No manual symlinks or path edits; missing/invalid/ambiguous/conflicting assets fail loudly; source directory is never modified; blocked families are never discovered/loaded.",
        "- **M8B.1d GPU-only candidate-level preflight:** independent CPU foundation-model training was removed; CPU/GPU training parity is explicitly `NOT_EVALUATED_GPU_ONLY`; CUDA verification, finite predictions, risk direction, same-device reproducibility and query invariance remain mandatory. Candidate results and evidence are persisted immediately and resumed incrementally; compatible candidate/component evidence is reused; ensemble components are not retrained solely to verify deterministic aggregation; individually verified candidates can proceed without waiting for unrelated model families.",
        "- **M8B.1d Mitra zero-shot exclusion:** upstream mitra-finetune==0.3.0 non-stock ViewSpec hooks patch AutoGluon `max_epochs=view.steps` (50) and default bagging creates eight child fits, overriding `fine_tune=False`. The two Mitra zero-shot configs and zero-shot-containing ensemble are explicitly excluded (3 configs) and never executed; eligible Mitra fine-tuning, TabICLv2 and native survival candidates remain active.",
        "- **M8B.1d native survival corrections:** standardized `fit_predict_lifecycle` metadata; same-fitted-state CPU/GPU inference parity uses identical learned parameters; independent cross-device training sensitivity is reported separately as `NOT_EVALUATED_GPU_ONLY` with historical failure evidence preserved.",
        "- **M8B.1d.1 runtime hotfix:** `torch.cuda.mem_get_info()` correctly unpacked as `(free, total)` with physical consistency validation and invalid-sample rejection (zero memory delta is not execution proof); TabICLv2 adapters aligned to actual pinned PyPI 2.2.1 signatures, explicitly translating `memory_budget_mb` to supported inference-config safety factors and routing fine-tune inner controls via `extra_regressor_kwargs` without silent drops.",
        "- **M8B.1d.2 kernel-source size hotfix:** static config/validation/manifest metadata is loaded from the private research-input dataset (`/kaggle/input/datasets/procton/m8b-research-inputs`; override `M8B_RESEARCH_INPUT_ROOT`) with exact size/SHA-256 verification. `notebooks/research/m8b_gpu_foundation_screening.ipynb` is dedicated to Stage B only; Stage C/D use separate dedicated notebooks (`m8b_gpu_stage_c_validation.ipynb`, `m8b_gpu_stage_d_robustness.ipynb`). Every generated research notebook is <=900,000 serialized UTF-8 bytes; `CONFIG_FILE_SHA256` is defined from verified config contents before export use; existing Stage A preflight bundle `34e4b3c0...` remains acceptable without Stage A rerun.",
        "",
        "- **M8B.1d.2 kernel-source size hotfix:** attach the private research metadata dataset at `/kaggle/input/datasets/procton/m8b-research-inputs` (override `M8B_RESEARCH_INPUT_ROOT`); its exact six files are in `kaggle_datasets/m8b-research-inputs` and `reports/m8b_research_input_dataset_manifest.json`. Each notebook verifies exact sizes/pinned SHA-256 before use and fails loudly on missing/modified files. Stage B notebook is Stage B-only; Stage C/D each have their own dedicated notebooks. All research notebooks are <=900,000 bytes. Existing Stage A preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid without Stage A rerun.",
        "- Research notebooks only: never write `submission.csv`, never call Kaggle submission APIs, never generate leaderboard output.",
        "- Competition data root default: `/kaggle/input/competitions/novartis-breastcancer`; exact default enforced with local override `M8B_DATA_ROOT`.",
        "- Internet disabled; no hosted inference; no runtime `pip install`; no automatic model downloads; no blocked checkpoint use.",
        "- Read only `train.csv` and `train/` tables; `test.csv` and `test/` are prohibited and never accessed.",
        "- Frozen M3 validation reconstructed dynamically from `train.csv` and embedded locked M3 config/manifest: 974 development patients, 5 outer folds, repeat seeds 2027/2028/2029 (15 folds), frozen inner folds, 172 confirmation patients untouched.",
        "- Only training-partition data construct features, preprocessing, pseudo-targets, fine-tuning, early stopping, context selection and calibration references. Outer-validation outcomes score locked predictions only.",
        "- All GPU runtime, memory and wall-clock figures are **unverified engineering estimates** until the Owner executes and measures on Kaggle.",
        "",
        "## 2. Stage A — GPU preflight and profiling (`notebooks/research/m8b_gpu_preflight.ipynb`)",
        "",
        "For every active eligible GPU candidate in priority order (candidate-level results; excluded Mitra zero-shot/ensemble configs are absent):",
        "",
        "1. Verify Python 3.13 native profile packages without replacing them, distinguish distribution metadata from imported module versions, verify torch 2.11.0+cu130 suffix and CUDA runtime 13.0, run fresh-process import diagnostics, execute a real GPU tensor operation, verify Tesla T4-or-newer compute capability (BF16/FlashAttention not required), and fail loudly on any mismatch.",
        "2. Before model initialization automatically resolve approved model files recursively from the read-only source dataset, verify locked size/SHA-256, and create/reuse canonical symlinks in `/kaggle/working/m8b-approved-models`; reject missing/invalid/ambiguous/conflicting assets; never modify source directory; blocked models remain disabled and are never discovered/downloaded.",
        "3. Run deterministic synthetic examples (no real patient data) through fit-once/predict-many adapter lifecycles; check finite predictions and positive risk-direction Spearman.",
        "4. Measure GPU memory/wall with explicit backend telemetry limitations: Mitra upstream subprocess uses device-global free-memory polling (never parent-process torch peak stats); TabICL/native in-process uses torch CUDA peak allocated/reserved; loading/fit/inference/release timings are recorded where upstream APIs expose them (Mitra combined API reports null split times with limitations).",
        "5. Test query order/permutation/batch-composition invariance on the same fitted state, separately from a same-device complete model-refit reproducibility experiment; both use tolerance `1e-3`.",
        "6. Record CPU/GPU training parity explicitly as `NOT_EVALUATED_GPU_ONLY`; perform no independent CPU foundation-model training. Native survival additionally reports same-fitted-state CPU/GPU inference parity using identical learned parameters, separate from independent cross-device training sensitivity (`NOT_EVALUATED_GPU_ONLY`).",
        "7. Persist each completed candidate record immediately under `/kaggle/working/m8b_results/m8b_preflight_candidates`; resume valid candidate evidence on rerun; reuse valid component evidence for deterministic ensemble aggregation without retraining components solely for verification.",
        "8. Derive transparent campaign resource estimates from the actual measured preflight wall/memory values (`estimate_campaign_resources_from_preflight`), clearly labelled estimates with scaling assumptions and limitations.",
        "9. Export checksum-verifiable Stage A bundle to `/kaggle/working/m8b_results/m8b_preflight_results.json` with sidecar `.sha256`; partial candidate-level eligibility is allowed so verified candidates proceed while failed/unverified candidates are never admitted.",
        "",
        "Active GPU candidates: 14 eligible configs (Mitra-v2 fine-tuning, TabICLv2 zero-shot/fine-tuning, native block-attention network); 8 local CPU complementary configurations run only in the isolated local CPU environment. Excluded Mitra zero-shot/ensemble configs: 3, preserved verbatim in `excluded_candidate_configurations` with investigation evidence and never executed.",
        "",
        "## 3. Stage B — Initial five-fold screening (dedicated `notebooks/research/m8b_gpu_foundation_screening.ipynb`)",
        "",
        "- Requires a successful applicable Stage A GPU preflight bundle: the screening notebook verifies checksum, config/split fingerprints, and **candidate-level PASS** records for every requested candidate, verified checkpoint fingerprints, successful automatic model-asset symlink resolution and CUDA evidence before any fitting. Unverified/failed/blocked candidates are skipped and never executed; individually verified candidates proceed in priority order without waiting for unrelated model families. Provide `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` (or retain the default bundle path in same working directory).",
        "- Evaluate all 14 active eligible GPU Stage-B candidates on frozen repeat 2027 outer folds 0–4 only; exploratory registry development screening. For each eligible candidate: execute the first frozen fold, persist its result and resource measurements immediately, assess runtime feasibility, then continue remaining folds; per-candidate progress is persisted after every fold so budget stop is resumable.",
        "- Candidate priority is TabICLv2, eligible Mitra fine-tuning and native survival; excluded Mitra zero-shot/ensemble candidates are not evaluated.",
        "- Predeclared priority order (bounded budget; independently resumable per candidate/fold):",
        "",
    ]
    for idx, cid in enumerate(config["campaign_priority_order"], start=1):
        lines.append(f"  {idx}. `{cid}`")
    lines += [
        "",
        "- Fixed predeclared configurations and risk conversions; no outcome-based hyperparameter tuning.",
        "- Fine-tune configs fit only on frozen inner-training partitions and use inner validation for early stopping; strict partition-local pseudo targets: inner-training KM jackknife RMST uses inner-training outcomes only; inner-validation targets use the independent add-one estimator `(n_train+1)*RMST(training+patient_i)-n_train*RMST(training)` from the frozen inner-training reference; outer-validation outcomes never enter targets/preprocessing/fitting/calibration.",
        "- Fit-once/predict-many adapters: TabICLv2 initializes/fits once per seed/bag component then predicts all required query cases before release; Mitra-v2 upstream public API does not expose persistent fitted state, so each component concatenates all query cases into one official upstream fit/predict call (same fitted state for clean/stress/invariance cases) and releases resources. No fitted-state reuse is simulated.",
        "- Checkpoints stored under `/kaggle/working/m8b_results/checkpoints/` keyed by config SHA-256 and explicit runtime profile identity plus candidate, repeat seed, outer fold and split fingerprint; checkpoints from incompatible runtime profiles fail loudly and must be recomputed; tampered checkpoints fail loudly.",
        "- Conservative stage wall budget default target is below the 9-hour Kaggle limit; if budget is reached, phase stops gracefully with `RESUMABLE_BUDGET_STOP` and pending fold counts.",
        "- K03 comparison on exact same five folds is intentionally prepared for local private import using accepted local K03 OOF references (no patient-level reference committed/uploaded).",
        "",
        "## 4. Stage C — Extended 15-fold validation (dedicated `notebooks/research/m8b_gpu_stage_c_validation.ipynb`)",
        "",
        "- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE` only after approval.",
        "- Evaluate 8 active eligible GPU candidates on all 15 frozen folds; reuses valid 2027 fold checkpoints from Stage B and computes remaining 2028/2029 folds.",
        "- Candidates: Mitra bagged fine-tune compact, TabICL exact M8A reference E8/E16/E32, TabICL fine-tune, TabICL bagged fine-tune, native discrete-time network, native network with pairwise ranking auxiliary. Excluded Mitra zero-shot/ensemble configs are not included.",
        "- Primary summary is the frozen M3 mean over repeat seeds of per-repeat mean outer-fold registry C-index; paired bootstrap comparisons and K03 complementarity are prepared for local private tooling after download.",
        "",
        "## 5. Stage D — Robustness and ensemble readiness (dedicated `notebooks/research/m8b_gpu_stage_d_robustness.ipynb`)",
        "",
        "- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE`; also runs only for predeclared shortlisted candidates whose 15 clean fold checkpoints are complete; incomplete candidates are marked `NOT_READY_FOR_ROBUSTNESS` without fitting on stress data.",
        "- Stage D performs one deterministic clean-pipeline refit per component per fold, verifies its clean predictions reproduce accepted Stage C clean checkpoints within predeclared tolerance (`clean_refit_prediction_max_abs_tolerance`, `clean_refit_ranking_spearman_min`) and evaluates clean + all 13 stress queries from that same fitted state; mismatch marks the candidate failed/incomplete. Reports explicitly distinguish reused clean/robustness checkpoints from deterministic Stage D refits.",
        "- Evaluates all 13 frozen scenarios: S01, S02_75pct, S02_50pct, S04, S05a_ecog_absent, S05b_qol_absent, S05c_ecg_and_qol_absent, S05d_longitudinal_absent, S05e_prior_history_absent, S03_input_ablation, K01_S_ECOG_DROPOUT, K01_S_ECOG_BASELINE_ONLY, K01_S_ECOG_FOLLOWUP_ONLY.",
        "- Clean-fitted preprocessing pipelines are reused unchanged (no stress refit); outcomes unchanged; stress perturbations affect validation inputs only and are recorded as registry robustness proxies only.",
        "- S06 subgroup diagnostics run on the 974-patient development partition; inadequate subgroups are descriptive-only and excluded from quantitative promotion criteria.",
        "- Paired bootstrap and Spearman complementarity vs K03 and its three components are prepared as local private-import tooling using accepted local K03 OOF references; private OOF never enters public bundles or Git.",
        "- Leakage-safe cross-fitted training reference predictions are implemented as opt-in tooling; a query patient's own outcome never enters model context or calibration; M9 ensemble-weight optimization is out of scope.",
        "",
        "## 6. Runtime and memory estimates (must be derived from actual Stage A preflight measurements)",
        "",
        "Static preflight planning reference only (replace with measured Stage A outputs): Mitra-v2 checkpoint ~0.306 GB; TabICLv2 ~0.114 GB; native block-attention <200k parameters; CPU complements are local CPU only. Recommended GPU memory ≥16 GiB for Mitra-v2; do not assume BF16/FlashAttention.",
        "",
        "**Measured-anchored campaign estimate:** Stage A preflight computes `estimate_campaign_resources_from_preflight` from actual measured wall/memory per candidate-level PASS record (representative-kind fallback only for legacy bundles) and emits it in the bundle `preflight_metrics.campaign_resource_estimate`. It reports a measured-anchor lower wall estimate and a crude conservative linear context/query-row extrapolation, plus measured peak memory lower/upper estimates, per-stage component-fit counts and explicit limitations (Mitra split loading/fit/inference timings unavailable; subprocess device polling limitations). Owner must inspect Stage A measurements/estimates and measure Stage B first-fold timing/memory before scaling to Stage C/D.",
        "",
        "## 7. Result export/import and stopping rules",
        "",
        "- Public bundle `/kaggle/working/m8b_results/<bundle>.json` plus `.sha256` sidecar records config SHA-256, code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold C-index, aggregate metrics, runtime/GPU memory, failure and resume status. It contains no patient-level OOF, no raw data and no credentials.",
        "- Local import command verifies checksum, payload hash, config/split fingerprints and schema before writing to ignored `artifacts/m8b/imported/`.",
        "- Private patient-level checkpoints/optional OOF are kept only under explicit private/ignored paths with checksums and must never be published or committed.",
        "- Stop/escalate on: CUDA/dependency/version failure, checkpoint SHA-256 mismatch, blocked model requested, hidden test access attempt, fold/split mismatch, non-finite predictions, invalid submission-like output, or leakage-guard violation.",
        "- No automatic promotion: return bundles to Architect review. K03 remains reference deployment champion; M9 weight optimization is not performed.",
        "",
    ]
    return "\n".join(lines)


def build_readiness_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    notebook_provenance: Mapping[str, Mapping[str, Any]] | None = None,
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str | None = None,
) -> str:
    comp = config["model_compliance"]
    prov = notebook_provenance or {}
    hashes = artifact_hashes or {}
    preflight_hash = hashes.get("notebooks/research/m8b_gpu_preflight.ipynb", "generated locally")
    screening_hash = hashes.get("notebooks/research/m8b_gpu_foundation_screening.ipynb", "generated locally")
    stage_c_hash = hashes.get("notebooks/research/m8b_gpu_stage_c_validation.ipynb", "generated locally")
    stage_d_hash = hashes.get("notebooks/research/m8b_gpu_stage_d_robustness.ipynb", "generated locally")
    dataset_manifest_hash = hashes.get("reports/m8b_research_input_dataset_manifest.json", "generated locally")
    dep = config["gpu_runtime_dependencies"]
    native_list = ", ".join(f"`{p}=={v}`" for p, v in dep["native_runtime_packages"].items())
    additional_list = ", ".join(f"`{s}`" for s in dep["additional_kaggle_install_dependencies"])
    lines = [
        "# M8B.1d — Accelerated GPU Research Readiness Report",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — READY_FOR_ARCHITECT_REVIEW_AND_OWNER_MANUAL_KAGGLE_EXECUTION**",
        f"Starting accepted checkpoint: `{config['starting_checkpoint']}`",
        f"Locked M8B.1 config: `configs/m8b_gpu_research.json` (SHA-256 `{config_sha}`)",
        f"Kaggle-native runtime profile: `{dep['runtime_profile_id']}` v{dep['runtime_profile_version']} (Python 3.13; NVIDIA Tesla T4 compatible; BF16/FlashAttention not required).",
        "K03 reference deployment champion: **unchanged** (`ENS_K02_XGBCOX_RANK`; local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public `0.70`, rank `2068`; supplementary external evidence only).",
        "",
        "No Kaggle notebook was executed and no submission was made by the Executor. All GPU runtime/memory figures are explicit unverified estimates.",
        "",
        "## 1. Revised notebook architecture (implemented and regression-tested)",
        "",
        "| Notebook category | Purpose | Submission file / leaderboard authority |",
        "|---|---|---|",
        "| Research notebooks (`notebooks/research/`) | GPU feasibility/preflight, training, fine-tuning, frozen CV, robustness, research result export | Never generate a submission file; never submitted to leaderboard |",
        "| Submission notebooks (`notebooks/k01/k02/k03*.ipynb`) | Locked deployment candidate inference after Architect review and Owner approval | Only category allowed to generate submission output; Owner manually submits |",
        "",
        "Generated research notebooks contain ordinary, inspectable plain-Python source cells exported verbatim from authoritative local modules. No Base64/compressed payloads, embedded ZIP modules, runtime module reconstruction, dynamic `exec`/`eval`, runtime package installs, hosted inference, internet access or automatic model downloads are present. They enforce the exact Kaggle competition data root `/kaggle/input/competitions/novartis-breastcancer` with `M8B_DATA_ROOT` override, and only read training data.",
        "",
        "## 1a. M8B.1a scientific integrity and execution-efficiency corrections",
        "",
        "- Pseudo-target isolation: outer-training KM jackknife RMST pseudo targets use complete outer-training outcomes only; inner-training pseudo targets use inner-training outcomes only; inner-validation targets use the independent add-on estimator `pseudo_i = (n_train+1)*RMST(training+patient_i;H) - n_train*RMST(training;H)` from the frozen inner-training reference; cross-fitted and bagged paths follow the same isolation. Adversarial tests prove inner-validation outcome changes cannot alter inner-training or other validation pseudo-targets.",
        "- Fit-once/predict-many: TabICLv2 initializes/fits once per seed/bag component, predicts every required query case from retained fitted state, and releases CUDA resources; Mitra-v2 public upstream API cannot persist fitted state across predict calls, so each component performs one official upstream call on concatenated queries (same fitted state for all cases) and releases resources. No fitted-state reuse is simulated; mock tests verify fit counts independent of query-case count.",
        "- Stage D: one deterministic clean-pipeline refit per component per fold, verified against accepted Stage C clean predictions within predeclared tolerance (max abs `1e-3`, rank Spearman min `0.999`), then clean + all 13 stress queries are predicted from that same fitted state; mismatch marks candidate failed/incomplete. Checkpoint reuse vs deterministic refitting is explicitly recorded.",
        "- GPU telemetry: Mitra subprocess execution reports device-global free-memory polling with limitations and never parent-process torch peak stats; TabICL/native in-process execution reports torch peak allocated/reserved plus loading/fit/inference/release timing where upstream supports it. Stage A preflight computes campaign resource estimates from measured preflight results.",
        "- Execution gates: Stage B requires a checksum-valid, config-matched candidate-level PASS Stage A preflight eligibility with CUDA evidence; unverified/failed/blocked candidates are skipped and never admitted; Stages C and D require explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` only after Architect/Owner Stage B review.",
        "- See `reports/M8B_1a_scientific_integrity.md` for root causes, mathematical construction, adversarial test evidence, fit-count verification, telemetry limitations and unresolved upstream API limitations.",
        "",
        "## 1b. M8B.1b Kaggle-native runtime alignment",
        "",
        f"- **Observed issue and correction:** after replacing preinstalled scientific packages on first Kaggle GPU execution, a fresh Python subprocess imported all packages and executed a CUDA tensor operation on an NVIDIA Tesla T4, but after kernel restart runtime verification failed with `numpy expected 2.5.5, installed 2.1.3`. M8B.1b introduces the separate versioned native runtime profile `{dep['runtime_profile_id']}` and avoids reinstalling native Kaggle foundational/CUDA libraries.",
        f"- **Native preinstalled profile (verify in place, do not replace):** {native_list}.",
        f"- **Exact additional dependencies for Kaggle Install dependencies:** {additional_list}.",
        "- **Strict verification:** distribution metadata and imported module `__version__` are verified separately for all 10 pinned packages; torch base version and explicit `+cu130` local CUDA build suffix are enforced; CUDA runtime 13.0, CUDA availability and a real GPU tensor operation are verified; fresh-process import diagnostics run in Stage A preflight and are required for the Stage B gate.",
        "- **Compatibility evidence:** PyPI metadata constraints and Python 3.13 Linux x86_64 wheel availability verified for every pinned package; `uv pip compile` resolved 151 packages with zero conflicts; no BF16 or FlashAttention requirement. See `reports/M8B_1b_kaggle_native_runtime_alignment.md` and `reports/m8b_gpu_dependency_manifest.json`.",
        "- **Local environment preservation and invalidation:** existing accepted local `.venv` (Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; lifelines 0.30.3) and local CPU isolated environment remain unchanged; config SHA-256 and explicit runtime profile identity invalidate incompatible checkpoints and preflight bundles.",
        "",
        "## 1c. M8B.1c automatic approved-model asset resolution",
        "",
        f"- **Observed Kaggle layout mismatch:** Owner attached the approved private dataset at actual mount `/kaggle/input/datasets/procton/m8b-approved-models`; Kaggle file layout did not match fixed subdirectories expected previously, and a manual symbolic-link workaround was needed. M8B.1c makes this automatic and idempotent in both research notebooks.",
        f"- **Default source directory:** `{config['gpu_runtime']['default_kaggle_model_source_root']}`; explicit source override env `{config['gpu_runtime']['model_source_root_override_env']}` for alternatives/local development. Files are discovered recursively (flattened, nested or already-canonical source layouts supported) using only the locked `asset_pins` filenames/sizes/SHA-256; blocked model families are never discovered for execution or loaded.",
        f"- **Canonical workspace:** `{config['gpu_runtime']['default_kaggle_model_root']}` (local override `{config['gpu_runtime']['model_workspace_root_override_env']}`), containing `mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` as symbolic links to the verified read-only source files; `M8B_MODEL_ROOT` is set to this canonical root and `MODEL_ROOT = Path(os.environ['M8B_MODEL_ROOT'])`. No manual symlinks or path edits are required.",
        "- **Safety/idempotence:** existing symlinks are reused only after link-target and content verification; existing conflicting files/links, missing files, size/SHA-256 mismatches and ambiguous duplicate matches fail loudly; source directory is never modified; model files are never downloaded; checkpoint verification is not disabled; Stage B gate requires successful asset resolution metadata in the Stage A preflight bundle.",
        "- **Evidence:** see `reports/M8B_1c_model_asset_resolution.md` and `reports/m8b_kaggle_input_manifest.json` for the locked asset manifest, resolution algorithm, verification matrix and Owner execution instructions.",
        "",
        "## 1d. M8B.1d accelerated GPU research and native/zero-shot corrections",
        "",
        "- **GPU-only preflight:** independent CPU foundation-model training removed; CPU/GPU training parity explicitly recorded as `NOT_EVALUATED_GPU_ONLY`. CUDA verification, finite predictions, risk direction, same-device reproducibility and query invariance are preserved.",
        "- **Native survival:** standardized `fit_predict_lifecycle` metadata contract; same-fitted-state CPU/GPU inference parity uses an exact trained-state clone with identical learned parameters; independent cross-device training sensitivity is reported separately as `NOT_EVALUATED_GPU_ONLY`, with observed historical failure evidence preserved and no fabricated local metrics.",
        "- **Mitra zero-shot investigation:** verified upstream mitra-finetune==0.3.0 non-stock ViewSpec hooks patch AutoGluon `max_epochs=view.steps` (50) and default `num_bag_folds=8` creates eight fine-tuned child fits, overriding `fine_tune=False`. True zero-shot inference is not established; the two `mitra_zero_shot` configs and `mitra_ensemble` containing a zero-shot component are excluded (3 configs preserved verbatim in `excluded_candidate_configurations`) and never block unrelated candidates.",
        "- **Resumable candidate-level preflight:** each candidate record is persisted immediately; eligible candidates are determined per candidate; valid evidence resumes on rerun; identical execution signatures reuse evidence; deterministic ensemble aggregation reuses verified component evidence without retraining components solely for aggregation.",
        "- **Accelerated Stage B screening:** candidate-level PASS eligibility admits only verified candidates; priority order is TabICLv2, eligible Mitra fine-tuning and native survival; each eligible candidate executes the first frozen fold, persists its result/resources, records `first_fold_runtime_feasibility`, then continues remaining folds with incremental progress persistence.",
        "- **Evidence:** see `reports/M8B_1d_accelerated_gpu_research.md`; preserved M8B.1a/1b/1c reports remain unchanged.",
        "",
        "## 1e. M8B.1d.1 GPU runtime hotfix",
        "",
        "- **GPU memory telemetry fix (`src/novartis_pfs/m8b/adapters.py`):** `_SubprocessDeviceMemoryMonitor` and `collect_gpu_environment` now correctly unpack `torch.cuda.mem_get_info()` as `(free, total)` in initialization and polling paths. Every sample is physically validated (total > 0; 0 <= free <= total; used = total - free within [0,total]); invalid samples increment an invalid-counter and are never exposed as measured evidence. Invalid overall telemetry reports `NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES` and is rejected by preflight validation, result bundle validation and the Stage B gate. A zero device-global memory delta is explicitly recorded as NOT proof of actual model CUDA execution.",
        "- **TabICLv2 2.2.1 API compatibility:** inspected actual pinned PyPI wheel constructor/fit/predict signatures (`TabICLRegressor` lacks `memory_budget_mb`; `FinetunedTabICLRegressor` is keyword-only and lacks direct `batch_size`). `OfficialTabICLBackend` now validates signatures at runtime, passes supported NumPy inputs/output_type, translates `memory_budget_mb` explicitly to supported `inference_config` safety-factor fields (documented in metadata; no silent drop), routes inner fine-tune controls (`batch_size`, `kv_cache`, `use_amp`, translated `inference_config`) through `extra_regressor_kwargs`, and raises actionable errors if required controls cannot be preserved. Actual extracted PyPI wheel was validated locally on CPU synthetic data for zero-shot/fine-tune construction, fit and predict.",
        "- **Preserved scope:** no active config/exclusion/priority changes; GPU-only preflight, incremental eligibility, asset resolution, native runtime profile, frozen validation, K03 champion and compliance restrictions unchanged.",
        "",
        "## 1f. M8B.1d.2 Kaggle kernel-source size hotfix",
        "",
        "- **Observed failure:** Kaggle rejected the pre-hotfix screening notebook (1,501,552 serialized UTF-8 bytes; ~487 KB single embedded metadata cell) with `The kernel source must be less than 1 megabytes in size.` The six static configuration/validation/manifest resources are now loaded from the private research-input Kaggle dataset at default `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override), with exact sizes and independently pinned SHA-256 verification before use and loud failure on missing/modified files.",
        "- **Dedicated stage notebooks:** `notebooks/research/m8b_gpu_foundation_screening.ipynb` is now the dedicated Stage B notebook (Stage B closure only); Stage C and Stage D run in separate dedicated notebooks `notebooks/research/m8b_gpu_stage_c_validation.ipynb` and `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` with their explicit authorization gates preserved. All generated research notebooks are <=900,000 bytes; generator enforces the limit on serialized UTF-8 bytes and reports code-source vs serialized sizes separately. `CONFIG_FILE_SHA256` is defined from verified configuration contents before export use.",
        "- **Preserved preflight evidence:** locked config SHA-256, runtime profile, frozen validation fingerprints, checkpoint fingerprints, gates and automatic asset resolution unchanged; existing accepted Stage A preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted through the unchanged checksum/config/split/runtime gate without requiring Stage A rerun solely for packaging. See `reports/M8B_1d_2_kaggle_kernel_size_hotfix.md` and exact dataset manifest `reports/m8b_research_input_dataset_manifest.json` (`" + dataset_manifest_hash + "`).",
        "",
        "## 2. Research notebooks and provenance",
        "",
        f"- `notebooks/research/m8b_gpu_preflight.ipynb` — SHA-256 `{preflight_hash}`; provenance `reports/m8b_gpu_preflight_notebook_provenance.json`.",
        f"- `notebooks/research/m8b_gpu_foundation_screening.ipynb` — dedicated Stage B; SHA-256 `{screening_hash}`; provenance `reports/m8b_gpu_foundation_screening_notebook_provenance.json`.",
        f"- `notebooks/research/m8b_gpu_stage_c_validation.ipynb` — dedicated Stage C (explicit authorization); SHA-256 `{stage_c_hash}`; provenance `reports/m8b_gpu_stage_c_validation_notebook_provenance.json`.",
        f"- `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` — dedicated Stage D (explicit authorization); SHA-256 `{stage_d_hash}`; provenance `reports/m8b_gpu_stage_d_robustness_notebook_provenance.json`.",
        f"- Research metadata dataset preparation directory: `kaggle_datasets/m8b-research-inputs`; exact manifest `reports/m8b_research_input_dataset_manifest.json` SHA-256 `{dataset_manifest_hash}`; default Kaggle mount `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override).",
        "- Local verification: deterministic regeneration byte-exact; serialized UTF-8 size <=900,000 bytes for every research notebook; compile/policy scans PASS; prohibited mechanism scans PASS; provenance source-file/symbol/cell mapping verified against repository; exact external metadata byte/size/SHA-256 checks PASS; no literal submission-output token present.",
        "- Runtime verification is strict and actionable at notebook start: native profile packages are verified in place (distribution metadata vs imported module versions separately), additional packages are configured only via Kaggle Install dependencies, and fresh-process import diagnostics/CUDA tensor verification run before synthetic staging.",
        "",
        "## 3. Model compliance and provenance summary",
        "",
        "| Model family | Status | License | Execution enabled | Pinned checkpoint |",
        "|---|---|---|---|---|",
        "| Mitra-v2 (A, mandatory) | ELIGIBLE / awaiting Owner attachment; zero-shot/ensemble configs EXCLUDED under M8B.1d; fine-tuning active | Apache-2.0 | Yes (GPU fine-tuning only) | `model.safetensors` SHA-256 `8c90b8f2…` (306,776,952 B), `config.json` SHA-256 `f760c38c…` |",
        "| TabICLv2 (B, mandatory) | ELIGIBLE / M8A checkpoint verified | BSD-3-Clause | Yes (GPU) | `tabicl-regressor-v2-20260212.ckpt` SHA-256 `0db9cb53…` (114,324,594 B) |",
        "| TabPFN 3.5 / 3.5-Fast (C, conditional) | **BLOCKED_PENDING_OWNER_APPROVAL** | TABPFN-3.5 Non-Commercial License v1.0 | No | Files pinned, attachment disabled |",
        "| TabPFN v2 fallback | **BLOCKED_PENDING_APPROVAL** | Prior Labs License 1.1 | No | Pinned v2 regressor file, attachment disabled |",
        "| Google TabFM 1.1.0 (D, conditional) | **BLOCKED_PENDING_APPROVAL** | TabFM Non-Commercial License v1.0 (weights) | No | Regression file pinned, attachment disabled |",
        "| TabDPT v1.3 (E) | **BLOCKED_PENDING_APPROVAL** | Apache-2.0 model card/code; real-data provenance pending | No | v1.3 file pinned, attachment disabled |",
        "| Native censoring-aware neural survival (F) | ELIGIBLE original code | Project research code | Yes (GPU) | No external weights |",
        "| CatBoost Cox / SurvivalAft (G) | ELIGIBLE local CPU | Apache-2.0 package | Yes (isolated CPU only) | No pretrained weights |",
        "| Randomized/Extra Survival Trees (G) | ELIGIBLE local CPU, toolchain recovered | GPL-3.0 package | Yes (isolated CPU only) | No pretrained weights |",
        "",
        "Explicit Owner approval requests for blocked models are recorded in `reports/m8b_model_provenance_registry.json` (`owner_approval_requests`). Blocked weights were not downloaded, license-accepted or executed; blocked candidate configs remain `execution_enabled=false` and absent from generated notebooks.",
        "",
        "## 4. Implemented candidate configurations",
        "",
        f"- Total active predeclared candidate configs: **{len(config['candidates'])}** ({sum(1 for c in config['candidates'] if c.get('included_in_gpu_notebook'))} GPU research, 8 local CPU complementary); **3 excluded** Mitra zero-shot/ensemble configurations preserved separately and never executed.",
        f"- Stage B screening candidates: **{sum(1 for c in config['candidates'] if c.get('included_in_gpu_notebook') and c.get('stage_b_planned'))}**; Stage C validation: **{sum(1 for c in config['candidates'] if c.get('included_in_gpu_notebook') and c.get('stage_c_planned'))}**; Stage D shortlist: **{sum(1 for c in config['candidates'] if c.get('included_in_gpu_notebook') and c.get('stage_d_planned'))}**.",
        "- Mitra-v2 active: short regularized fine-tuning and 8-fold bagged fine-tuning; excluded: zero-shot compact/transfer and zero-shot-containing equal-weight ensemble because upstream `fine_tune=False` is overridden by non-stock ViewSpec hooks (50 epochs) and default 8-fold bagging. Upstream recipe remains documented; training-only frozen validation preserved.",
        "- TabICLv2: exact M8A reference compact E8 on GPU, extended E16/E32, transfer variant, strongly regularized multi-seed fine-tuning, training-only bagged fine-tuning, horizons 365/730/1095 with 730 primary.",
        "- Native survival: small original block-attention network on acquisition-restricted transfer modality tokens, explicit raw block-present masks and learned missing-modality token, discrete-time censoring-aware likelihood, optional pairwise ranking variant, 3-seed hazard averaging before RMST conversion, sub-200k parameter budget; standardized lifecycle metadata and same-fitted-state CPU/GPU inference parity with identical learned parameters.",
        "- CPU complementary: CatBoost native Cox, CatBoost native SurvivalAft, RandomSurvivalForest, ExtraSurvivalTrees on compact/transfer spaces (isolated Python 3.12 environment; local synthetic adapter smoke documented separately; full local CPU CV is optional future work and does not block GPU research).",
        "",
        "## 5. Censoring-aware targets",
        "",
        "- Adopted for foundation candidates: accepted training-only Kaplan-Meier jackknife RMST pseudo-observations (horizons 365/730/1095; prioritized 730/1095/365; support min at-risk 50/min events 20; never clipped; risk = negative predicted pseudo-RMST).",
        "- Integrated IPCW RMST alternative was investigated and implemented as a training-only cross-fitted aggregate diagnostic (`cross_fitted_ipcw_rmst_estimator`) but is **not adopted** as a candidate target. Documented assumptions: independent censoring working model, positivity `G_hat(T_i-)>0` failing loudly, unstabilized weights by default, discrete product-limit integration, extreme high-variance values near horizon; influence targets assign horizon value to censored observations and are not validated individual survival times. Early-censored patients are never treated as confirmed non-progressors.",
        "- Native/CPU survival candidates use observed event indicators and landmark-relative times directly.",
        "",
        "## 6. Frozen validation and integrity",
        "",
        "- Frozen M3 config SHA-256 `7b0e2f79…`, manifest SHA-256 `a6828e4b…`; 974 development patients, 5 outer folds × 3 repeat seeds (15 folds), frozen inner folds, confirmation 172 untouched.",
        "- Research protocol reconstructs splits from `train.csv` only and compares all frozen fingerprints dynamically; hidden `test.csv`/`test/` paths are prohibited and never referenced in executable research pipeline source.",
        "- All accepted M1–M7, K01–K03, M8A configs/notebooks/reports and 19 raw CSVs remain unchanged; K03 remains reference deployment champion.",
        "",
        "## 7. Result export/import tooling",
        "",
        "- Public bundle schema `m8b-research-result-bundle-v1` includes config/code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold and aggregate metrics, runtime/GPU memory, failure/resume status; no patient-level OOF, raw data or credentials.",
        "- Local checksum-verified import command:",
        "",
        "```bash",
        "novartis-pfs m8b-import-results \\",
        "  --bundle /path/to/m8b_research_results_stage_b_screen.json \\",
        "  --checksum /path/to/m8b_research_results_stage_b_screen.json.sha256 \\",
        "  --destination artifacts/m8b/imported \\",
        "  --config configs/m8b_gpu_research.json",
        "```",
        "",
        "- Optional private OOF import is refused without explicit `--allow-private-oof`; destination must be under ignored artifact/experiment roots; private OOF is never copied into public bundle JSON or committed. For preflight bundle use the same command with its bundle/checksum pair.",
        "- K03 same-fold paired bootstrap and component complementarity are prepared as local private analysis after private checkpoints are downloaded: `python scripts/analyze_m8b_private_results.py --checkpoint-root /path/to/private/m8b_results --candidate-id <CANDIDATE_ID>` writes aggregate-only JSON under ignored `artifacts/m8b/private_analysis/`; no patient-level reference is committed or uploaded.",
        "",
        "## 8. Exact Owner manual instructions (first GPU research execution)",
        "",
        "### 8.0 Attach the private research metadata dataset (M8B.1d.2 packaging hotfix)",
        "",
        "Create/use a private Owner-controlled Kaggle dataset containing the exact six static metadata files and relative paths under `kaggle_datasets/m8b-research-inputs` listed in `reports/m8b_research_input_dataset_manifest.json` (`configs/m8b_gpu_research.json`, `configs/m3_validation.json`, `reports/m8b_kaggle_input_manifest.json`, `reports/m8b_locked_m3_validation_reference.json`, `reports/m3_robustness_protocol.json`, `reports/m2_feature_audit.csv`). Attach it to every research notebook at the default mount `/kaggle/input/datasets/procton/m8b-research-inputs` (or set `M8B_RESEARCH_INPUT_ROOT`). Each notebook verifies exact file sizes and pinned SHA-256 values and fails loudly on missing, modified or corrupted files. Never put raw patient data, patient identifiers, model weights, credentials or Python source in this dataset.",
        "",
        "### 8.1 Attach approved checkpoints (private input only; automatic resolution)",
        "",
        "Create/use a private Owner-controlled Kaggle dataset/input (never public) containing the three approved files with exact locked sizes/SHA-256 (flattened or nested layout both supported):",
        "",
        "- `model.safetensors` — 306,776,952 bytes, SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c` (Mitra-v2)",
        "- `config.json` — 84 bytes, SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6` (Mitra-v2)",
        "- `tabicl-regressor-v2-20260212.ckpt` — 114,324,594 bytes, SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (TabICLv2)",
        "",
        "Attach the dataset so it mounts at the default `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT` to an alternative/local source). Before model initialization both notebooks automatically locate these files recursively, verify locked size/SHA-256, and create/reuse symbolic links under `/kaggle/working/m8b-approved-models` (`mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt`), then set `M8B_MODEL_ROOT` and `MODEL_ROOT` automatically. No manual symbolic links or path edits are required; local workspace override is `M8B_MODEL_WORKSPACE_ROOT`. Source directory is never modified; missing/invalid/ambiguous/conflicting files fail loudly and are never auto-downloaded. Do **not** attach blocked TabPFN/TabFM/TabDPT checkpoints.",
        "",
        "### 8.2 Configure dependencies and GPU runtime",
        "",
        "**Do not replace or upgrade Kaggle-native packages** (`" + native_list + "`). They must be verified in place. The native profile is Python 3.13 with `torch==2.11.0+cu130` (explicit CUDA 13.0 suffix verified).",
        "",
        "In Kaggle Notebook Settings -> **Install dependencies**, configure **only** the additional dependencies exactly as:",
        "",
        "```text",
        *[f"{spec}" for spec in dep["additional_kaggle_install_dependencies"]],
        "```",
        "",
        "- Do **not** add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, or any other native package replacement to the additional dependency list.",
        "- Select a **GPU runtime** (NVIDIA Tesla T4 compatible; ≥16 GiB recommended for Mitra-v2; estimate unverified), **internet disabled**, private notebook execution. Python runtime must satisfy `>=3.13,<3.14` (verified at startup); if the Kaggle image Python or native packages differ, stop and report instead of modifying packages at runtime.",
        "- FlashAttention and BF16 are not assumed or required (compatible with Tesla T4). Do not run `pip install` or add wheel bundles inside the notebook; if an upstream dependency cannot be installed through Kaggle's dependency mechanism, report it for a compliant solution.",
        "- Attach the competition data at the exact default root `/kaggle/input/competitions/novartis-breastcancer`; local path override `M8B_DATA_ROOT` is supported.",
        "",
        "### 8.3 Execute Stage A preflight first",
        "",
        "1. Open `notebooks/research/m8b_gpu_preflight.ipynb` privately on the GPU runtime (with both the research-input and approved-model datasets attached) and run all cells top-to-bottom. Candidate evidence is persisted incrementally under `/kaggle/working/m8b_results/m8b_preflight_candidates`; rerunning resumes valid evidence. The existing Owner-completed preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains acceptable without rerunning Stage A solely for the packaging hotfix.",
        "2. Confirm automatic model-asset resolution prints PASS with three verified symlinks in `/kaggle/working/m8b-approved-models` (source unmodified, blocked assets ignored), runtime profile verification prints (distribution metadata vs imported module versions separately, torch +cu130, CUDA tensor execution, fresh-process import diagnostics, GPU model/compute capability/memory), checkpoint verification PASS, candidate-level synthetic risk-direction/query-invariance/same-device-refit/lifecycle checks PASS, `cpu_gpu_training_parity.status == NOT_EVALUATED_GPU_ONLY` (no CPU training), native same-fitted-state CPU/GPU inference parity PASS with identical learned parameters, excluded Mitra zero-shot candidates absent, measured GPU memory/timing (with explicit backend limitations) and measured-anchored campaign resource estimate. A `GPU_PREFLIGHT_PARTIAL_PASS` with at least one eligible candidate is valid; failed/unverified candidates are never admitted. Inspect printed `eligible_candidate_ids`, `failed_candidate_ids` and per-candidate statuses.",
        "3. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and its `.sha256` sidecar; keep them private and attach them to Stage B as a private Kaggle input (e.g. `/kaggle/input/<private-m8b-preflight>/m8b_preflight_results.json`) or keep the same working directory. Partial candidate-level PASS bundles are accepted for verified candidates only.",
        "4. Run the local import command above for the preflight bundle and inspect the imported summary.",
        "",
        "### 8.4 Execute Stage B screening (requires verified Stage A preflight bundle)",
        "",
        "1. Open `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately. Attach the Stage A preflight bundle/sidecar or retain the default bundle path; set environment `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` if they are not at `/kaggle/working/m8b_results/m8b_preflight_results.json(.sha256)`.",
        "2. Run all cells top-to-bottom. This notebook is the dedicated Stage B notebook (`stage_b_screen` only; no phase selector). With both private datasets attached, the notebook first loads/verifies the six pinned publication metadata files, automatically resolves verified approved-model symlinks into `/kaggle/working/m8b-approved-models`, and fails before fitting unless the preflight bundle checksum/config/split/runtime-profile/fresh-diagnostics/CUDA-tensor/model-asset-resolution/checkpoint gate passes and at least one requested candidate has candidate-level PASS eligibility. Existing preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid; no Stage A rerun is required for packaging. Unverified/failed/blocked candidates are listed as skipped and never executed; set optional `M8B_CANDIDATE_IDS` to a comma-separated subset of verified candidate IDs if desired. Eligible candidates execute in priority order (TabICLv2, eligible Mitra fine-tuning, native survival); each persists its first frozen fold result/resource measurements and runtime feasibility assessment before continuing remaining folds, with incremental progress under `/kaggle/working/m8b_results/checkpoints/progress/`. Incompatible checkpoints from prior runtime profiles or configs are rejected loudly and must be recomputed in a clean results directory. Inspect the printed aggregate summary, phase status/reason, per-candidate first-fold feasibility and measured timings/memory before scaling.",
        "3. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` and `.sha256`; run the local checksum-verified import command. Retain `/kaggle/working/m8b_results/checkpoints` privately in the same Kaggle session if continuing; budget stop leaves completed folds resumable.",
        "4. Return the Stage B bundle for Architect review before authorizing Stage C or D.",
        "",
        "### 8.5 Execute Stage C / Stage D only after explicit authorization",
        "",
        "1. **Stage C** requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE=<approval reference>` only after approval, open the dedicated `notebooks/research/m8b_gpu_stage_c_validation.ipynb` in the same private session/working directory (or reattach private checkpoints under the same results root) so valid 2027 checkpoints are reused, and run all cells. Without both environment values the protocol refuses to execute. Never mix different config hashes.",
        "2. Download/import the Stage C bundle; return for Architect review before Stage D.",
        "3. **Stage D** requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, ensure Stage C clean checkpoints are complete in the same private results root, open the dedicated `notebooks/research/m8b_gpu_stage_d_robustness.ipynb`, run all cells and download/import the bundle. Incomplete shortlisted candidates are explicitly marked `NOT_READY_FOR_ROBUSTNESS`. Stage D performs one deterministic clean-pipeline refit per component, verifies clean reproduction against Stage C checkpoints within predeclared tolerance, and evaluates clean + all 13 stress queries from that same fitted state; mismatch marks candidate failed/incomplete.",
        "4. Do not edit locked configurations, feature spaces, seeds, threshold rules or candidates based on outcomes or leaderboard feedback. Do not submit any research notebook to the leaderboard; no submission file is produced.",
        "5. Keep any downloaded private OOF/checkpoint artifacts out of Git; never publish them. Return aggregate bundles and evidence paths for Architect review before any M9 or deployment decision.",
        "",
        "## 9. Local verification and limitations",
        "",
        "- Local CPU verification covers config lock/mutation guards, source/provenance determinism, notebook policy scans, adapter contracts with synthetic fake backends, native math, result bundle tamper/import tests, frozen M3 split reconstruction, resumable checkpoint behavior, stress scenario construction and S06/complementarity helpers, plus isolated CPU smoke of CatBoost/RSF/ExtraTrees where available (`reports/m8b_cpu_adapter_smoke.json`, synthetic-only aggregate PASS).",
        "- Local verification at M8B.1a completion (preserved evidence): 205 passed, 0 failed, 0 skipped; M8B.1a integrity report remains unchanged.",
        "- Local verification at M8B.1b completion (preserved evidence): M8B.1b Kaggle-native runtime alignment report remains unchanged.",
        f"- Local verification at M8B.1c completion (preserved evidence): M8B.1c report unchanged; full regression at that milestone 212 passed, 0 failed, 0 skipped.",
        f"- Local verification at M8B.1d completion: {test_summary or 'see docs/STATUS.md for the latest recorded full regression summary'}. `scripts/build_m8b_reports.py` completed locally; M8B.1a/1b/1c reports preserved unchanged; isolated CPU synthetic adapter smoke preserved at 8/8 PASS.",
        "- GPU execution, checkpoint loading on CUDA, real runtime/memory, native same-fitted-state CPU/GPU inference parity and any candidate performance on Kaggle GPU remain **unverified** until Owner executes. CPU/GPU training parity is explicitly `NOT_EVALUATED_GPU_ONLY` by design. No performance claim is made for any M8B.1 candidate.",
        "- Local validation remains registry development evidence only; hidden trial outcomes are unavailable and never inferred.",
        "",
    ]
    return "\n".join(lines)


def write_json_report(path: str | Path, payload: Mapping[str, Any]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_scientific_integrity_report_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str = "See docs/STATUS.md for current local test results.",
) -> str:
    hashes = artifact_hashes or {}
    lines = [
        "# M8B.1a — GPU Research Scientific Integrity and Execution Efficiency",
        "",
        "Date: 2026-12-23",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual GPU execution**",
        "Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`",
        f"Locked config: `configs/m8b_gpu_research.json` SHA-256 `{config_sha}`",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference champion (local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public 0.70/rank 2068 supplementary only). No Kaggle execution, submission or M9 advancement was performed.",
        "",
        "## 1. Root causes from Architect review of c17f86d and corrections",
        "",
        "| Finding | Root cause in c17f86d | Implemented correction |",
        "|---|---|---|",
        "| Inner pseudo-targets leaked outer/inner validation outcomes | `_pseudo_targets_for_fold` built KM jackknife pseudo-observations on the whole outer-training cohort then sliced inner-train/inner-val rows | Partition-local construction: outer targets use complete outer-training outcomes only; inner-training targets use inner-training outcomes only; inner-validation targets use the independent add-one estimator from the frozen inner-training reference; same isolation in cross-fitted references and bagged fine-tuning |",
        "| Adapters refit per query case | Mitra/TabICL adapters called upstream fit/predict per query case | TabICLv2 explicit initialize -> fit once -> predict all query cases -> release; Mitra upstream public API cannot persist fitted state across calls, so one official upstream call concatenates all query cases (same fitted state) then splits and releases; no simulated fitted-state reuse |",
        "| Stage D stress/clean state ambiguity | Stage D refit model then used saved clean checkpoint predictions for invariant scenarios and refit predictions for others | Stage D performs one deterministic clean-pipeline refit per component per fold, verifies clean reproduction against accepted Stage C checkpoint within predeclared tolerance, and predicts clean + all 13 stress scenarios from that same fitted state; mismatch marks candidate failed/incomplete; checkpoint reuse vs deterministic refitting explicitly recorded |",
        "| Mitra subprocess GPU memory misrepresentation risk | Parent-process torch CUDA peak stats were used as generic adapter telemetry | Mitra subprocess uses device-global free-memory polling via `torch.cuda.mem_get_info` with explicit limitations; parent-process peak stats are never presented as worker memory; in-process TabICL/native report torch allocated/reserved; loading/fit/inference/release timings reported where upstream exposes them |",
        "| Preflight mixed query invariance with repeat stability | Query order/subset diffs were computed on a second refit call and labeled repeat | Query-order/batch-composition invariance is tested within one adapter call/fitted state across all five query cases; independent complete model-refit reproducibility is a separate second-call experiment with separate fields/checks |",
        "| Campaign runtime assumed static estimates | Readiness/campaign plan used pre-execution heuristic ranges | Stage A preflight computes `estimate_campaign_resources_from_preflight` from actual measured wall/memory per representative model kind with measured lower anchor, conservative linear context/query extrapolation, per-stage component-fit counts and explicit limitations; static ranges marked provisional planning reference only |",
        "| Kaggle data root spelling mismatch | M8B.1 used a legacy non-hyphenated competition data root instead of the exact default | Exact default enforced everywhere: `/kaggle/input/competitions/novartis-breastcancer`; legacy alias removed; local override `M8B_DATA_ROOT` preserved; dependency/input manifests, notebooks and docs agree |",
        "| Missing stage gates | Stage B/C/D phase selector could run without gate enforcement | Stage B refuses without checksum-valid, config/split-matched, CUDA-certified PASS Stage A bundle covering applicable model kinds and verified checkpoint fingerprints; Stages C and D refuse unless explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE` are set after Stage B review; bundle schema records gate/authorization evidence |",
        "",
        "## 2. Partition-local pseudo-target mathematics and assumptions",
        "",
        "- **Outer-training targets (legitimate full-partition models only):** accepted Kaplan-Meier jackknife RMST pseudo-observation for each outer-training patient i, computed using complete outer-training outcomes only:",
        "  `pseudo_outer_i = n_outer * RMST_outer(H) - (n_outer - 1) * RMST_outer_without_i(H)`.",
        "- **Inner-training targets (fine-tune/bagged/cross-fitted training):** `build_candidate_pseudo_targets` called on the inner-training partition outcomes only; no inner-validation or outer-validation outcome enters `pseudo_inner_train`.",
        "- **Inner-validation targets (independent add-one estimator using frozen inner-training reference):** for each inner-validation patient i,",
        "  `pseudo_validation_i = (n_train + 1) * RMST(training ∪ {patient_i}; H) - n_train * RMST(training; H)`.",
        "  The reference `RMST(training; H)` and training outcomes are frozen; patient i uses only their own validation time/event plus the frozen inner-training outcomes. Other validation patients never enter patient i's target. No clipping is applied. Horizon-support policy (min at-risk 50, min events 20) is checked on the frozen inner-training reference; failures raise loudly.",
        "- **Assumptions/limitations:** marginal Kaplan-Meier assumes non-informative censoring and inner-training horizon support; add-one pseudo-observations can fall outside nominal `[0,H]` (early events/heavy censoring) and are never clipped; censored patients are never relabeled confirmed non-progressors; add-one targets are pseudo-observations for training loss/early stopping, not individual causal effects or confirmed survival times.",
        "- **Cross-fitted training references:** each frozen inner fold fits only on its inner-training rows; inner-training pseudo targets use inner-training outcomes; any nested fine-tune validation targets use the add-one estimator from sub-training outcomes only; the queried inner-validation fold's outcomes never enter any training context/calibration/target construction. Bagged fine-tune inner-training labels use only inner-training pseudo targets; inner-validation pseudo targets are frozen-reference add-one targets; outer-validation outcomes are never accessed during fitting, pseudo construction, preprocessing, calibration or early stopping.",
        "- **Adversarial leakage tests:** tests mutate inner-validation outcomes and assert inner-training and outer pseudo targets are bit-identical; mutate one inner-validation patient's outcome/time and assert every other validation patient's pseudo target is bit-identical; verify add-one brute-force formula equivalence, support-failure loud error, no clipping and cross-fitted context isolation.",
        "",
        "## 3. Fit-once/predict-many adapter lifecycle and mock fit-count verification",
        "",
        "- **TabICLv2:** official `TabICLRegressor` / `FinetunedTabICLRegressor` support explicit lifecycle: initialize/load checkpoint once -> fit/early-stop once -> predict every required query case from retained fitted object -> release + CUDA cache cleanup. Model loading, fit, inference (summed per query case) and release times are measured separately. Bag/seed combinations fit once each; fit count independent of query-case count.",
        "- **Mitra-v2:** upstream public API (`mitra_finetune.run_view` / `MitraFinetune`) combines loading, fitting and prediction in one subprocess call and exposes no persistent fitted object for repeated predict calls. Rather than simulating reuse, M8B.1a uses one official upstream call per component with all required query cases concatenated into one query matrix (same fitted state for clean, robustness, permutation, subset and cross-fitted query cases), then splits row predictions back to cases and releases resources. This is documented in config/metadata/checkpoint fields; it is not presented as persistent fitted-state reuse. Upstream split loading/fit/inference timing is not exposed and is explicitly reported as null with limitations.",
        "- **Mock backend tests:** fake Mitra/TabICL backends count initialize/fit/predict/release calls. Tests prove exact component fit counts are invariant to the number of query cases (1 vs 5 cases, ensemble components, seeds/bags) and that each fitted component is released after all query cases are predicted. Native multi-seed models and cross-fitted reference helpers follow the same fit-once-per-component/predict-all-queries pattern.",
        "- **Unresolved upstream API limitation:** Mitra-v2 cannot expose fitted state across separate upstream calls without modifying upstream or relying on unsupported internals; M8B.1a preserves compliance by using the documented single-upstream-call multi-query alternative, not marking Mitra blocked because the alternative is scientifically valid and deterministic for row-splitting/clean+stress state.",
        "",
        "## 4. Stage D scientific integrity and checkpoint/refit distinction",
        "",
        "- Stage D requires complete Stage C clean checkpoints for predeclared shortlisted candidates; missing folds mark candidate `NOT_READY_FOR_ROBUSTNESS` without fitting.",
        "- One deterministic refit per component per fold predicts clean + all 13 stress query cases from a single fitted state. Clean refit predictions are compared to accepted Stage C checkpoint predictions with predeclared tolerances: max absolute difference ≤ `1e-3` and rank Spearman ≥ `0.999`. Any mismatch marks the candidate `FAILED` with `failure_reason=clean_refit_reproduction_mismatch` and phase `PARTIAL`.",
        "- Invariant scenarios (e.g. S01/S04/S03 no-op) use that same refit clean prediction vector, not saved Stage C checkpoint vectors; stressed scenarios use outputs from the same fitted model call. Reports explicitly record `stage_d_deterministic_refit_fitted_this_run_folds`, `stage_d_robustness_checkpoints_reused_on_resume_folds`, `accepted_clean_checkpoint_used_for_stress_predictions=false`, and per-fold clean refit verification metrics.",
        "- Stage B/C clean runs reuse validated clean checkpoints on resume (cheap deterministic checkpoint reuse); Stage D on resume reuses validated robustness checkpoints containing the deterministic-refit verification metadata. The two mechanisms are clearly distinguished.",
        "",
        "## 5. GPU resource measurement semantics",
        "",
        "- `collect_gpu_environment()` reports actual GPU model, compute capability, total memory, free/available memory snapshot, CUDA/torch versions; BF16/FlashAttention are never assumed.",
        "- In-process adapters (TabICLv2/native) report PyTorch `max_memory_allocated`/`max_memory_reserved` for the notebook process, plus model-loading/fit/inference/release timings (where upstream APIs expose them).",
        "- Mitra-v2 runs in an upstream subprocess; parent-process torch peak statistics are **not** reported as worker GPU memory (`gpu_peak_allocated_bytes`/`gpu_peak_reserved_bytes` are null for this path). Instead a parent background thread polls device-global free memory via `torch.cuda.mem_get_info()` while the upstream subprocess runs and reports `gpu_peak_device_used_delta_bytes` with explicit limitations (device-global scope, sampling may miss short peaks, includes co-resident GPU activity).",
        "- Report fields include total wall time, available loading/fit/inference/release durations (or explicit null + limitation for Mitra), memory telemetry status/method/scope/limitations, and per-query-case fit/predict lifecycle counts. Preflight exports measured-anchored campaign estimates; Owner must check Stage B first-fold measurements before scaling.",
        "",
        "## 6. Kaggle environment and stage-gate contract",
        "",
        "- Exact default competition data root: `/kaggle/input/competitions/novartis-breastcancer`; local override `M8B_DATA_ROOT` preserved; legacy alias removed everywhere.",
        "- Internet disabled; dependencies configured only via Kaggle Install dependencies (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `torch==2.13.0`, `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`); no runtime install commands; no model downloads; only approved checksum-verified attached checkpoints; blocked models remain disabled.",
        "- Stage A GPU preflight (`notebooks/research/m8b_gpu_preflight.ipynb`) is independent and exports `m8b_preflight_results.json` + `.sha256`.",
        "- Stage B requires a successful applicable Stage A preflight bundle (`stage_b_screen`): verified checksum/payload/config/split fingerprints, synthetic-only PASS records for every applicable Stage B model kind, verified checkpoint fingerprints and measured CUDA telemetry.",
        "- Stages C (`stage_c_validation`) and D (`stage_d_robustness`) require explicit `M8B_STAGE_C_AUTHORIZED=1` / `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review; result bundles record preflight gate/authorization evidence. Checkpoints remain resumable and private bundles remain checksum-verified.",
        "",
        "## 7. Verification and updated artifact hashes",
        "",
        f"- Full regression test result: {test_summary}",
        "- Local tests include adversarial pseudo-target isolation, mock fit-count independence, result-bundle gate/authorization validation, tampered checkpoint/bundle rejection, frozen M3 train-only reconstruction, resumable budget stops, Stage D NOT_READY/integrity paths, notebook policy/provenance deterministic regeneration and isolated CPU synthetic adapter smoke.",
        "",
    ]
    if hashes:
        lines.append("| Artifact | SHA-256 |")
        lines.append("|---|---|")
        for name in sorted(hashes):
            lines.append(f"| `{name}` | `{hashes[name]}` |")
        lines.append("")
    lines += [
        "## 8. Exact Owner manual execution instructions",
        "",
        "1. **Attach checkpoints privately** under `/kaggle/input/m8b-approved-models`:",
        "   - `mitra-v2/model.safetensors` — SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c`, 306,776,952 B; `mitra-v2/config.json` — SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6`, 84 B.",
        "   - `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` — SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`, 114,324,594 B.",
        "   - Do not attach blocked models (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT). Set `M8B_MODEL_ROOT` if mounted elsewhere.",
        "2. **Configure dependencies** via Kaggle Notebook Settings -> Install dependencies using the exact pinned list above; choose a private GPU runtime (≥16 GiB recommended for Mitra; unverified estimate), internet disabled; exact data root `/kaggle/input/competitions/novartis-breastcancer` (or `M8B_DATA_ROOT` local override).",
        "3. **Run Stage A** `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom. Inspect dependency/GPU/free-memory detection, checkpoint verification, query-invariance vs independent-refit checks, fit-count lifecycle, measured memory/timing with limitations, campaign resource estimate. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private.",
        "4. **Run Stage B** `notebooks/research/m8b_gpu_foundation_screening.ipynb` with the Stage A bundle available (same working directory default or attach as private input and set `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`), phase `stage_b_screen`. Stage B fails loudly if the preflight gate is missing/invalid. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256`; retain checkpoints privately; return for Architect review.",
        "5. **Run Stage C only after explicit authorization following Stage B review:** set `M8B_STAGE_C_AUTHORIZED=1` and `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, select `stage_c_validation`, run top-to-bottom; download/import bundle.",
        "6. **Run Stage D only after explicit authorization:** set `M8B_STAGE_D_AUTHORIZED=1` and `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, select `stage_d_robustness` with complete Stage C clean checkpoints; download/import bundle.",
        "7. **Local import verification:**",
        "   `novartis-pfs m8b-import-results --bundle /path/to/bundle.json --checksum /path/to/bundle.json.sha256 --destination artifacts/m8b/imported --config configs/m8b_gpu_research.json`",
        "   For private downloaded checkpoints, `python scripts/analyze_m8b_private_results.py --checkpoint-root /path/to/private/m8b_results --candidate-id <CANDIDATE_ID>` writes aggregate-only K03 complementarity/bootstrap JSON under ignored `artifacts/m8b/private_analysis/`. Never commit/publish private checkpoints or OOF; no leaderboard submission; return aggregate bundles for review.",
        "",
        "## 9. Limitations and next action",
        "",
        "- Local host has no GPU: CUDA execution, real runtime/memory, CPU/GPU parity and candidate scores remain unverified until Owner executes Stages A/B (and authorized C/D).",
        "- **Unresolved upstream API limitations:** Mitra upstream API limitations prevent persistent multi-predict fitted state and separate loading/fit/inference timing; single-call multi-query strategy and device-global polling are explicit documented alternatives, not worker per-process measurements.",
        "- Stage A measurements are on synthetic small data; campaign resource estimates are measured-anchored ranges that require Stage B first-fold verification before scaling.",
        "- **Next action:** Architect review; Owner manual execution of Stage A then Stage B following instructions above; stop for review before Stage C/D; no automatic M9 or deployment advancement.",
    ]
    return "\n".join(lines)


def build_kaggle_native_runtime_alignment_report_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str = "See docs/STATUS.md for current local test results.",
) -> str:
    dep = config["gpu_runtime_dependencies"]
    compat = dep["compatibility_evidence"]
    hashes = artifact_hashes or {}
    native_rows = "\n".join(
        f"| `{pkg}` | `{ver}` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |"
        for pkg, ver in dep["native_runtime_packages"].items()
    )
    additional_rows = "\n".join(
        f"| `{spec}` |"
        for spec in dep["additional_kaggle_install_dependencies"]
    )
    transitive_rows = "\n".join(
        f"| `{pkg}` | `{ver}` |"
        for pkg, ver in compat["selected_key_transitives"].items()
    )
    lines = [
        "# M8B.1b — Kaggle Native Runtime Alignment",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle GPU execution**",
        f"Starting checkpoint: `d9c6d30d2ebfa28c0bc74799e60a80e8e712aeda` (M8B.1a)",
        f"Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `{config_sha}`",
        f"Runtime profile: `{dep['runtime_profile_id']}` version `{dep['runtime_profile_version']}` (milestone `{dep['runtime_profile_milestone']}`)",
        "",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion; no Kaggle notebook was executed by the Executor, no submission was created/uploaded, no confirmation/test partition was accessed, no checkpoint was downloaded, and no M9 or deployment advancement occurred.",
        "",
        "## 1. Observed issue and root cause",
        "",
        "- **Observed external issue:** the first Owner Kaggle GPU execution encountered NumPy import failures after replacing preinstalled scientific packages. A fresh Python subprocess imported all required packages and executed a CUDA tensor operation on an NVIDIA Tesla T4, but after restarting the notebook kernel runtime verification failed with:",
        "  `M8BRuntimeError: Research dependency version mismatch: numpy expected 2.5.5, installed 2.1.3`",
        "- **Root cause:** M8B.1/M8B.1a listed pinned foundational scientific/CUDA packages (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `torch==2.13.0`) in Kaggle Install dependencies, replacing preinstalled native packages and creating a mismatch between the dependency installation layer and the restarted kernel's native runtime.",
        "- **Correction:** M8B.1b establishes a separate explicitly versioned Kaggle-native runtime profile that verifies native Python 3.13 packages in place without reinstalling/upgrading them; only additional non-native research packages are configured through Kaggle Install dependencies. Strict verification of every pinned package remains in force, with distribution metadata and imported module versions checked separately.",
        "",
        "## 2. Locked Kaggle-native runtime profile",
        "",
        f"- **Profile ID/version:** `{dep['runtime_profile_id']}` / `{dep['runtime_profile_version']}`",
        f"- **Target environment:** {dep['target_environment']}",
        f"- **Python requirement:** `{dep['python_requires']}` (verified at runtime)",
        f"- **Target GPU contract:** {dep['target_gpu_hardware']['name']}; minimum compute capability `{dep['target_gpu_hardware']['minimum_compute_capability']}`; typical memory `{dep['target_gpu_hardware']['typical_memory_bytes']}` bytes; requires BF16 = `{dep['target_gpu_hardware']['requires_bf16']}`; requires FlashAttention = `{dep['target_gpu_hardware']['requires_flash_attention']}`.",
        "",
        "| Native Kaggle package | Expected version | Policy |",
        "|---|---|---|",
        native_rows,
        "",
        "### Exact additional dependency list to configure in Kaggle",
        "",
        "In Kaggle Notebook Settings -> **Install dependencies**, configure **only**:",
        "",
        "```text",
        *list(dep["additional_kaggle_install_dependencies"]),
        "```",
        "",
        "| Additional requirement |",
        "|---|",
        additional_rows,
        "",
        "Do **not** add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, or any other native package pin to this list. The additional packages resolve against native package versions that satisfy all constraints, avoiding replacement of the foundation/CUDA stack. Native packages are verified in place at notebook startup.",
        "",
        "## 3. Dependency compatibility evidence",
        "",
        "- **PyPI release metadata constraints verified for pinned releases:**",
        "  - `numpy==2.1.3`: requires Python `>=3.10`; cp313 manylinux x86_64 wheel available.",
        "  - `pandas==2.3.3`: requires Python `>=3.9`; requires `numpy>=1.26` for Python `>=3.12`, satisfied by `2.1.3`; cp313 manylinux wheel available.",
        "  - `scipy==1.16.3`: requires Python `>=3.11`; `numpy<2.6,>=1.25.2`, satisfied by `2.1.3`; cp313 manylinux wheel available.",
        "  - `scikit-learn==1.6.1`: requires `numpy>=1.19.5`, `scipy>=1.6.0`, `joblib>=1.2.0`, `threadpoolctl>=3.1.0`; all satisfied; cp313 manylinux wheel available.",
        "  - `torch==2.11.0+cu130`: official cu130 wheel metadata version `2.11.0+cu130`, cp313 manylinux_2_28 x86_64 wheel available, requires Python `>=3.10` and requests CUDA toolkit `13.0.2` dependencies; no BF16 or FlashAttention requirement.",
        "  - `mitra-finetune==0.3.0`: requires Python `>=3.11`, `numpy>=1.24`, `scikit-learn>=1.4`, `torch>=2.1`; satisfied.",
        "  - `autogluon.tabular[mitra]==1.6.4`: requires Python `>=3.10,<3.14`, `numpy<2.6,>=1.25`, `scipy<1.19,>=1.5.4`, `pandas<2.4,>=2.0`, `scikit-learn<1.10,>=1.4`, and for extra `mitra`: `torch<2.14,>=2.10`, `einops<0.9,>=0.7`, `transformers`, `huggingface_hub[torch]<2.0,>=1.3`, `loguru`, `einx`, `omegaconf`; all satisfied. (The separate `tabicl<2.2` constraint belongs only to autogluon's unrelated `tabicl` extra and is not selected.)",
        "  - `tabarena==0.1.0`: requires Python `>=3.11,<3.14`, `autogluon.tabular<1.7,>=1.6`, `autogluon.core[ray]<1.7,>=1.6`, `bencheval==0.1.0`, `openml>=0.14.1`, `numpy`, `pandas`; satisfied.",
        "  - `tabicl==2.2.1`: requires `torch>=2.2`, `scikit-learn>=1.3.0`, `einops>=0.7`, `tokenizers>=0.20`, `numpy`, `scipy`; satisfied.",
        "  - `lifelines==0.30.3`: requires Python `>=3.11`, `numpy>=1.14.0`, `scipy>=1.7.0`, `pandas<3.0,>=2.1`; satisfied.",
        f"- **Resolver compatibility:** `{compat['resolution_command']}` resolved **{compat['resolved_package_count']} packages** cleanly for Python `{compat['python_version']}` on `{compat['platform']}` with status `{compat['resolution_status']}` (zero dependency conflicts), including `torch==2.11.0+cu130` from the CUDA 13.0 index.",
        "- **Selected key transitive resolutions (metadata resolution evidence):**",
        "",
        "| Transitive package | Resolved version |",
        "|---|---|",
        transitive_rows,
        "",
        "- **Wheel availability:** Python 3.13 x86_64 Linux wheels available for all native pinned packages, including `torch-2.11.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl`; additional packages ship pure-Python wheels. No BF16 or FlashAttention wheel/feature is required.",
        f"- **Task-provided external Owner observation (not local execution and not a validation claim):** status `{compat['external_owner_observed_gpu_evidence']['status']}`; GPU `{compat['external_owner_observed_gpu_evidence']['gpu']}`; fresh-process import + CUDA tensor operation reported `{compat['external_owner_observed_gpu_evidence']['fresh_process_import_and_cuda_tensor_operation']}`; first-run post-restart failure recorded as `{compat['external_owner_observed_gpu_evidence']['post_kernel_restart_failure_observed_before_m8b1b']}`.",
        "",
        "## 4. Runtime verification architecture",
        "",
        "- **Separate metadata vs imported module versions:** for every pinned package the notebook records installed distribution metadata (`importlib.metadata.version`) separately from the imported module `__version__` attribute (e.g. `sklearn.__version__`, `autogluon.tabular.__version__`). Both are checked against pins; failures have distinct error messages. `tabarena` and `tabicl` top-level modules do not expose `__version__` in the pinned releases, so their distribution metadata is strictly verified and their import is verified; no fallback copies metadata into the imported-module field.",
        "- **CUDA build suffix:** `torch_cuda_build_policy` enforces exact base `2.11.0` plus explicit PEP 440 local suffix `+cu130` on both distribution metadata and imported `torch.__version__`, and verifies `torch.version.cuda == 13.0`. Missing or different suffixes fail loudly; base-only versions are not accepted and suffixes are never silently stripped.",
        "- **Actual GPU tensor execution:** `verify_torch_cuda_tensor_execution()` checks `torch.cuda.is_available()`, device name/capability/memory, optional BF16 runtime support (recorded only; not required), then executes a real CUDA tensor operation (`sum(tensor([1,2,3], device='cuda') * ones(3, device='cuda')) == 6.0`) and synchronizes before proceeding.",
        "- **Fresh-process import diagnostics:** `run_fresh_process_import_diagnostics()` spawns a fresh Python interpreter (`sys.executable`) with offline Hugging Face environment flags, imports every required direct module, reports distribution metadata and imported module versions separately, checks CUDA availability and repeats the real GPU tensor operation, returning structured JSON. It never installs packages, downloads checkpoints or accesses patient data. Stage A preflight includes the diagnostics; the Stage B gate requires a successful diagnostics/tensor execution result and matching runtime profile identity.",
        "- **Tesla T4 compatibility:** profile targets NVIDIA Tesla T4 (`sm_75`) and enforces compute capability `>= [7, 5]` when CUDA is required; `requires_bf16` and `requires_flash_attention` are explicitly `false`. No BF16/FlashAttention assumption or fallback reliance exists.",
        "- **Stage gates and safety unchanged:** Stage B still requires a checksum-valid, config/split-matched, CUDA-certified PASS Stage A preflight bundle plus fresh-process diagnostics/tensor execution and runtime-profile identity; Stages C and D still require explicit `M8B_STAGE_C_AUTHORIZED=1` / `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review. No runtime package install, network access, model download, test access or submission output is permitted.",
        "",
        "## 5. Preserved local environments and checkpoint invalidation",
        "",
        f"- **Existing local research environment preserved unchanged:** `.venv/bin/python` Python `{dep['local_research_environment_preserved']['python_version']}` with `numpy=={dep['local_research_environment_preserved']['packages']['numpy']}`, `pandas=={dep['local_research_environment_preserved']['packages']['pandas']}`, `scipy=={dep['local_research_environment_preserved']['packages']['scipy']}`, `lifelines=={dep['local_research_environment_preserved']['packages']['lifelines']}` and `pytest=={dep['local_research_environment_preserved']['packages']['pytest']}`. It is not the Kaggle native runtime profile and was not modified. The isolated local CPU recovery environment (`experiments/local/m8b/venv_cpu`, scikit-survival `0.28.0`, catboost `1.2.10`) is also unchanged.",
        "- **Scientific scope preserved:** no candidate scientific configuration, feature definition, pseudo-target rule, model hyperparameter, frozen fold/fingerprint, stage authorization gate, blocked-model rule or accepted K01–K03/M1–M8A evidence was changed.",
        "- **Checkpoint/bundle invalidation:** the locked config SHA-256 changes with the new runtime profile; clean and robustness checkpoints now additionally store and require explicit `runtime_profile_id` and `runtime_profile_version`. Checkpoints/bundles from prior profiles (M8B.1/M8B.1a) are rejected loudly and must be recomputed under the new profile; Stage B rejects preflight bundles lacking current profile identity and successful fresh-process/CUDA tensor diagnostics.",
        "",
        "## 6. Local verification and updated artifact hashes",
        "",
        f"- **Regression tests:** {test_summary}",
        "- Tests cover config-lock/mutation guards (including native package reinstall protection, profile ID/version, torch suffix policy, T4 contract, fresh diagnostics required), strict separate distribution vs imported module version checks, torch base/suffix failures, CPU/no-CUDA failure, fake T4 tensor execution pass/failure, real local fresh-process diagnostics against available local packages, preflight gate profile/fresh diagnostics/CUDA-tensor enforcement, checkpoint runtime-profile invalidation, notebook policy (subprocess allowed only without shell execution; no install/download/base64/zip/exec), deterministic regeneration and report/manifest preservation.",
        "",
    ]
    if hashes:
        lines += ["| Artifact | SHA-256 |", "|---|---|"]
        for name in sorted(hashes):
            lines.append(f"| `{name}` | `{hashes[name]}` |")
        lines.append("")
    lines += [
        "## 7. Exact Owner Kaggle setup instructions",
        "",
        "1. Use a private Kaggle notebook with a **GPU runtime** (NVIDIA Tesla T4 compatible; Python 3.13 native profile), **internet disabled**, and attach approved checkpoints privately under `/kaggle/input/m8b-approved-models` (or set `M8B_MODEL_ROOT`). Attach competition training data at exact default `/kaggle/input/competitions/novartis-breastcancer` (or set `M8B_DATA_ROOT`).",
        "2. **Do not replace native packages.** Do not add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch` or other native pins to Kaggle Install dependencies. Confirm the native environment provides Python 3.13, `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`.",
        "3. In Kaggle Notebook Settings -> **Install dependencies**, enter only the additional requirements:",
        "",
        "```text",
        *list(dep["additional_kaggle_install_dependencies"]),
        "```",
        "",
        "4. Run `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom in a fresh kernel. Verify distribution metadata and imported module versions print separately; `torch` base `2.11.0` and suffix `+cu130` match; CUDA tensor execution passes; fresh-process import diagnostics return PASS; Tesla T4 capability is accepted without BF16/FlashAttention; checkpoints hashes pass; synthetic preflight passes. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private.",
        "5. Run `notebooks/research/m8b_gpu_foundation_screening.ipynb` with the newly generated Stage A preflight bundle/sidecar (same working directory or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`), default phase `stage_b_screen`. Delete or ignore old pre-M8B.1b checkpoints in `/kaggle/working/m8b_results/checkpoints`—the preflight gate and checkpoint profile identity reject incompatible checkpoints; use a clean results directory. Return aggregate Stage B bundle for Architect review.",
        "6. Run Stage C only after explicit Architect/Owner authorization following Stage B review (`M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`), and Stage D only after explicit authorization with complete Stage C clean checkpoints (`M8B_STAGE_D_AUTHORIZED=1` plus reference). Never submit research notebooks to leaderboard; no submission file is generated.",
        "",
        "## 8. Unresolved GPU risks and limitations",
        "",
        "- Local host has no CUDA GPU: actual Kaggle native image behavior, CUDA execution, runtime/memory figures and candidate scores remain unverified locally until Owner runs Stage A preflight and Stage B. The earlier Tesla T4 fresh-subprocess observation is external, not local validation.",
        "- If Kaggle's native image differs from the proposed profile (Python version, native package version, CUDA build suffix, or if Kaggle Install dependencies attempts to replace a native package), strict startup verification will fail loudly; do not bypass or overlay native packages—escalate for a new locked runtime profile.",
        "- Additional dependencies pull a large transitive tree (including `ray`, `pyarrow`, `transformers`, `tokenizers`, `autogluon.core[ray]`, etc.). Metadata resolution was clean, but Kaggle's installer behavior and runtime import footprint must be confirmed by the fresh-process diagnostics and preflight on the actual GPU image.",
        "- `tabarena` and `tabicl` do not expose top-level `__version__`; their version verification relies on installed distribution metadata plus successful import. Torch CUDA suffix/version must match the native image exactly.",
        "- Existing checkpoints from M8B.1/M8B.1a are intentionally incompatible and must be recomputed; no pre-M8B.1b checkpoint or preflight bundle may be reused.",
        "- **Recommended next action:** Architect review of M8B.1b commit and report; Owner manual Stage A preflight on Kaggle with the exact additional dependency list, then Stage B with the new preflight bundle; return for review before Stage C/D; no autonomous M9 or deployment advance.",
    ]
    return "\n".join(lines)


def build_model_asset_resolution_report_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str = "See docs/STATUS.md for current local test results.",
) -> str:
    gr = config["gpu_runtime"]
    pins = config["asset_pins"]
    hashes = artifact_hashes or {}
    source_root = gr["default_kaggle_model_source_root"]
    workspace_root = gr["default_kaggle_model_root"]
    policy = gr["model_asset_resolution_policy"]
    rows = [
        ("mitra_v2 checkpoint", pins["mitra_v2"]["checkpoint_filename"], pins["mitra_v2"]["checkpoint_size_bytes"], pins["mitra_v2"]["checkpoint_sha256"], "mitra-v2/" + pins["mitra_v2"]["checkpoint_filename"]),
        ("mitra_v2 config", pins["mitra_v2"]["config_filename"], pins["mitra_v2"]["config_size_bytes"], pins["mitra_v2"]["config_sha256"], "mitra-v2/" + pins["mitra_v2"]["config_filename"]),
        ("tabicl_v2 checkpoint", pins["tabicl_v2"]["checkpoint_filename"], pins["tabicl_v2"]["checkpoint_size_bytes"], pins["tabicl_v2"]["checkpoint_sha256"], "tabicl-v2/" + pins["tabicl_v2"]["checkpoint_filename"]),
    ]
    lines = [
        "# M8B.1c — Automatic Approved-Model Asset Resolution",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle execution**",
        "Starting checkpoint: `921e6b68eb01696b8ed83421b034b48ea178e5cf` (M8B.1b)",
        f"Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `{config_sha}`",
        f"Runtime profile preserved: `{config['gpu_runtime_dependencies']['runtime_profile_id']}` v{config['gpu_runtime_dependencies']['runtime_profile_version']}",
        "",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion. No Kaggle notebook was executed by the Executor, no submission was created/uploaded, no hidden test/confirmation partition was accessed, no model was downloaded, and no M9/deployment advancement occurred.",
        "",
        "## 1. Observed Kaggle environment and correction",
        "",
        f"- **Observed environment:** the Owner attached the approved pretrained models as a private Kaggle dataset mounted at `{source_root}`. Kaggle's file layout did not match the previously expected directory structure, and a manual symbolic-link workaround was needed to verify all three checkpoint files.",
        f"- **Required correction implemented:** both research notebooks now automatically resolve the locked approved model files recursively from `{source_root}` (flattened or nested layouts), verify locked size/SHA-256, and construct the canonical symlink-only workspace at `{workspace_root}` before model initialization. The Owner can attach the existing private dataset and run either notebook top-to-bottom without manual path configuration or symlink creation.",
        "- **Preserved prior work:** the M8B.1a scientific integrity/preflight corrections and M8B.1b Kaggle-native runtime profile/dependency verification remain unchanged and active; all scientific configurations, validation partitions, security restrictions, model hyperparameters and Stage C/D authorization gates are preserved.",
        "",
        "## 2. Source directory, canonical workspace and environment overrides",
        "",
        f"- **Default source directory (read-only):** `{source_root}`",
        f"- **Source override environment variable:** `{gr['model_source_root_override_env']}` — explicit override for alternative attachment locations and local development.",
        f"- **Default canonical workspace:** `{workspace_root}`",
        f"- **Workspace override environment variable:** `{gr['model_workspace_root_override_env']}` — local-development override for the writable symlink workspace.",
        f"- **Canonical environment assignment:** both notebooks set `os.environ[\"{gr['model_root_override_env']}\"]` to the resolved canonical workspace root (default `{workspace_root}`), then set `MODEL_ROOT = Path(os.environ[\"{gr['model_root_override_env']}\"])`. No notebook edits or manual symlinks are required.",
        f"- **Canonical layout:** `{workspace_root}/mitra-v2/model.safetensors`, `{workspace_root}/mitra-v2/config.json`, `{workspace_root}/tabicl-v2/{pins['tabicl_v2']['checkpoint_filename']}`. All three entries are symbolic links to the verified original files in the read-only source directory; model files are never duplicated or downloaded.",
        "",
        "## 3. Locked approved model file manifest (authoritative source: `asset_pins`)",
        "",
        "| Role | Filename | Expected bytes | SHA-256 | Canonical workspace relative path |",
        "|---|---|---:|---|---|",
    ]
    for role, filename, size, sha, dest in rows:
        lines.append(f"| {role} | `{filename}` | {int(size)} | `{sha}` | `{dest}` |")
    lines += [
        "",
        "The implementation reads expected filenames/sizes/SHA-256 directly from the locked configuration `asset_pins` manifest; no independently maintained checksum constants are duplicated in resolution code or notebooks.",
        "",
        "## 4. Automatic resolution algorithm and safety rules",
        "",
        "- **Before model initialization:** each notebook's runtime verification cell calls `prepare_model_asset_workspace(...)` after resolving source/workspace roots and before any preflight/adapter/model initialization. The canonical `MODEL_ROOT` passed to adapter/checkpoint verification is the workspace root containing verified symlinks.",
        "- **Recursive discovery:** scans the source directory recursively (deterministic sorted order, no symlink-directory following) and considers files whose basename matches the locked approved filenames only. Flattened layout (`model.safetensors`, `config.json`, `tabicl-regressor-v2-20260212.ckpt` at source root), nested/mixed layout, and already-canonical nested source layout are all supported.",
        "- **Strict selection:** each candidate must match the locked expected byte size and SHA-256 (`verify_checkpoint_file`). Missing files, file-size mismatch, SHA-256 mismatch, any invalid candidate and more than one verified matching file (ambiguous duplicate) fail loudly with actionable messages; no file is silently selected.",
        "- **Symlink-only workspace:** creates `mitra-v2/` and `tabicl-v2/` directories and absolute symbolic links to the verified original source files. Existing destination symlinks are reused only after verifying the link resolves to the expected verified original file and the content still matches locked size/SHA-256. Broken symlinks, symlinks pointing elsewhere, or regular files/directories occupying a canonical destination path are rejected as conflicts; nothing is overwritten.",
        "- **Read-only source protection:** source directory is never modified (never written to), and a workspace path overlapping the source directory is rejected. Idempotent repeated execution in the same session reuses verified links (`reused_verified_symlink`) with no source modification or duplication.",
        "- **Blocked/no-download policy:** only the approved Mitra-v2 and TabICLv2 assets are resolved. Blocked model families (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) are never attached, discovered for execution or loaded. Runtime package installation/downloading and internet access remain prohibited; checkpoint verification is never disabled.",
        "- **Bundle/gate evidence:** Stage A preflight records the full resolution result (`status`, source/workspace roots, three verified symlink records/actions, source unmodified, blocked assets ignored, symlink-only) in the result bundle runtime environment. Stage B gate requires successful resolution metadata with all three verified symlinks/actions in the Stage A preflight bundle.",
        "",
        "## 5. Regression verification",
        "",
        f"- **Full local regression suite:** {test_summary}",
        "- **Required M8B.1c regression coverage added:** flattened asset directory; nested asset directory; already-correct directory structure; missing asset; incorrect file size; incorrect SHA-256; ambiguous matching files; conflicting symbolic links (and conflicting regular destination); repeated execution in the same session with link reuse; environment-variable overrides for source and workspace; source-directory immutability; blocked-family files ignored; workspace-overlaps-source rejection.",
        "- **Notebook regenerated and checked:** deterministic plain-Python generation; policy scan; provenance source/hash/cell mapping; both notebooks call `resolve_model_source_root`, `resolve_model_workspace_root`, `prepare_model_asset_workspace`, set `M8B_MODEL_ROOT` and `MODEL_ROOT = Path(os.environ[\"M8B_MODEL_ROOT\"])`, and have no manual symlink/config-edit requirement.",
        "- No scientific candidate/feature/hyperparameter/frozen-fold/stage-gate changes; local `.venv` and isolated CPU environment unchanged; M8B.1a/M8B.1b evidence preserved unchanged.",
        "",
    ]
    if hashes:
        lines += ["| Artifact | SHA-256 |", "|---|---|"]
        for name in sorted(hashes):
            lines.append(f"| `{name}` | `{hashes[name]}` |")
        lines.append("")
    lines += [
        "## 6. Owner execution instructions",
        "",
        "1. Attach the existing private approved-model dataset (never public) so it mounts at the default `/kaggle/input/datasets/procton/m8b-approved-models`; flattened or nested file layout is automatically supported. For an alternative mount/local development, set `M8B_MODEL_SOURCE_ROOT`; for a custom local writable workspace set `M8B_MODEL_WORKSPACE_ROOT`.",
        "2. Do not create manual symbolic links or edit paths. Before model initialization each notebook automatically resolves and verifies the three locked files and creates/reuses `/kaggle/working/m8b-approved-models/mitra-v2/model.safetensors`, `/kaggle/working/m8b-approved-models/mitra-v2/config.json`, and `/kaggle/working/m8b-approved-models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt`; `os.environ['M8B_MODEL_ROOT']` and `MODEL_ROOT` are then set automatically.",
        "3. Keep the M8B.1b native Kaggle dependency setup unchanged: do not replace native packages; configure only `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3` in Kaggle Install dependencies; run private GPU runtime with internet disabled.",
        "4. Run `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom. Confirm automatic model-asset resolution prints PASS with three verified symlinks and source unmodified; then confirm runtime/CUDA/fresh-process diagnostics, checkpoint hashes, synthetic checks and measured resource estimate. Download preflight bundle and sidecar; keep private.",
        "5. Run `notebooks/research/m8b_gpu_foundation_screening.ipynb` top-to-bottom with the newly generated preflight bundle (default same working directory or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`); default Stage B screening runs only after the gate validates current runtime profile, fresh diagnostics, CUDA tensor execution and automatic asset-resolution evidence. Use a clean results directory for current-profile checkpoints. Return Stage B bundle for Architect review; Stage C/D require explicit authorization. No submission file is produced.",
        "",
        "## 7. Limitations and unresolved risks",
        "",
        "- Local host remains CPU-only and has no full approved model asset set; unit tests verify the resolution algorithm using small synthetic files with test-specific locked sizes/hashes, while the real Kaggle dataset layout is verified by the automatic resolution metadata and fresh diagnostics when the Owner executes Stage A preflight.",
        "- If the private dataset contains duplicate verified copies of an approved filename (or unexpected conflicting files with the same locked filename), resolution fails loudly as required; the Owner should keep one copy of each approved file in the source dataset or point `M8B_MODEL_SOURCE_ROOT` to an unambiguous directory.",
        "- Existing canonical destination entries must be verified symlinks or absent; a stale conflicting symlink/regular file must be removed or use a clean `M8B_MODEL_WORKSPACE_ROOT` (workspace files under `/kaggle/working` are ephemeral per session).",
        "- Runtime/memory, GPU execution and candidate performance remain unverified locally until Owner executes the notebooks; no new scientific or submission claims are made.",
        "",
        "## 8. Recommended next action",
        "",
        "Architect review of this M8B.1c commit/report; Owner manually attaches the existing private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models`, runs Stage A preflight top-to-bottom without manual path/symlink changes, verifies automatic resolution/runtime/CUDA diagnostics, then runs Stage B with the new preflight bundle and returns for review before Stage C/D. No M9 or deployment advance.",
    ]
    return "\n".join(lines)

def build_m8b_1d_accelerated_gpu_research_report_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str = "See docs/STATUS.md for current local test results.",
) -> str:
    """Build the required M8B.1d accelerated GPU research report."""

    hashes = artifact_hashes or {}
    gr = config["gpu_runtime"]
    dep = config["gpu_runtime_dependencies"]
    inv = config.get("mitra_zero_shot_investigation", {})
    excluded = config.get("excluded_candidate_configurations", [])
    active_gpu = [c for c in config["candidates"] if c.get("included_in_gpu_notebook")]
    active_cpu = [c for c in config["candidates"] if not c.get("included_in_gpu_notebook")]
    lines = [
        "# M8B.1d — Complete Pending GPU Research Acceleration",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle GPU execution**",
        "Starting checkpoint: `0e8456c112ecaea882d76104084c44d4e55bd50c` (accepted M8B.1c); M8B.1d.1 hotfix starting checkpoint `b33f795c6042483450851682f85b4c7120abf6c1`",
        f"Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `{config_sha}`",
        f"Runtime profile preserved: `{dep['runtime_profile_id']}` v{dep['runtime_profile_version']}",
        "",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion (local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public `0.70`, rank `2068`; supplementary external evidence only). No Kaggle notebook was executed by the Executor, no submission was generated/uploaded, no confirmation/test partition was accessed, and no M9 or deployment advance occurred.",
        "",
        "## 1. Mandatory corrections implemented",
        "",
        "### 1.1 GPU-only preflight execution",
        "",
        "- Independent CPU foundation-model training was removed from `run_preflight_for_candidate`/`run_preflight_suite`; the legacy `check_cpu_parity` argument is accepted only as an explicitly recorded ignored compatibility argument.",
        "- Every candidate record and suite result explicitly records `cpu_gpu_training_parity.status = NOT_EVALUATED_GPU_ONLY` (also exposed as `cpu_gpu_parity` compatibility alias) with reason text and `independent_cpu_foundation_training_performed = false`.",
        "- Preserved mandatory checks: CUDA/runtime verification (M8B.1b unchanged), finite predictions, positive risk-direction Spearman, same-fitted-state query order/batch invariance, separate same-device independent model-refit reproducibility, fit/predict lifecycle recording, measured CUDA memory telemetry, checkpoint verification and invocation invariance.",
        "",
        "### 1.2 Native survival corrections",
        "",
        "- **Lifecycle metadata contract:** `fit_predict_native_torch` now returns standardized `fit_predict_lifecycle` (with initialize/fit/predict/release counts, query-case count, strategy and mechanism) in metadata/resources; `NativeSurvivalAdapter` normalizes this contract and retains a compatibility `lifecycle` alias.",
        "- **Same-fitted-state CPU/GPU inference parity:** after training each native seed on CUDA, the exact trained `state_dict` is cloned into a fresh CPU model (verified `max_abs_parameter_diff == 0.0`, `learned_parameters_identical == true`); the same query matrices are inferred on both devices. Parity reports hazard/risk max absolute differences, rank Spearman, tolerance `1e-3`, rank floor `0.999`, and status `PASS`/`FAILED`. This tests inference-device parity with identical learned parameters, not training-device parity.",
        "- **Independent cross-device training sensitivity:** reported separately as independent cross-device training sensitivity in `native_independent_cross_device_training_sensitivity` with status `NOT_EVALUATED_GPU_ONLY`; it is intentionally not re-trained in GPU-only preflight and is never conflated with same-fitted-state inference parity.",
        "- **Historical failure evidence:** the previously observed independent CPU/GPU native-training failure/sensitivity remains preserved as external historical evidence (recorded in the report/reference note without fabricating local numeric measurements). It is not claimed resolved by same-fitted-state inference parity.",
        "",
        "### 1.3 Mitra zero-shot investigation and exclusion",
        "",
        f"- **Status:** `{inv.get('status')}`.",
        "- **Verified upstream root cause (mitra-finetune==0.3.0 + autogluon.tabular[mitra]==1.6.4 + tabarena==0.1.0):**",
        "  1. `mitra_finetune.modes.ViewSpec` uses non-stock defaults `steps=50`, `lr=1e-5`, `warmup_steps=10`, `weight_decay=0.3` (AutoGluon stock defaults are `lr=1e-4`, `warmup_steps=1000`).",
        "  2. For a non-stock ViewSpec, `mitra_finetune.hooks.install_view` patches `MitraBase._create_config` and sets `cfg.hyperparams['max_epochs'] = view.steps` (50) when `view.steps` is not None, overriding AutoGluon's `fine_tune=False` branch that would set `max_epochs=0`.",
        "  3. `mitra_finetune.runner.run_view` / `MitraFinetune` require/pass `num_bag_folds` (MitraFinetune rejects `<2`; default 8) into AutoGluon bagging, producing eight bagged child fits, each running the patched 50-epoch schedule.",
        "  4. The M8B adapter called `run_view` with `ViewSpec(name='m8b_zero_shot_in_context')`, `fine_tune=False`, and no `num_bag_folds` override. Therefore prior logs showing 50 training epochs and eight child fits were regularized bagged fine-tuning (8 × 50 epochs), not true zero-shot inference.",
        "- **Decision:** true zero-shot inference cannot be established through the used upstream public API/combination. The three affected configurations are excluded from active candidates, preserved verbatim under `excluded_candidate_configurations` with `execution_enabled=false` and explicit investigation rationale:",
    ]
    for item in excluded:
        lines.append(f"  - `{item.get('candidate_id')}` ({item.get('model_kind')}) — `{item.get('status')}`")
    lines += [
        "- Adapters, asset verification, config execution guard and preflight reject excluded Mitra zero-shot/ensemble configurations loudly; unrelated TabICLv2, eligible Mitra fine-tuning and native survival candidates remain active and are never blocked by this exclusion.",
        "",
        "### 1.4 Redundant preflight computation eliminated; incremental candidate eligibility",
        "",
        "- `run_preflight_suite` produces candidate-level results for all active eligible GPU candidates (14) in campaign priority order and persists each candidate's JSON evidence immediately under the state directory (`m8b_preflight_candidates/candidate__<id>.json`) plus progress snapshot.",
        "- `run_preflight_suite` resumes valid PASS candidate records matching config fingerprint, implementation version, device and exact `preflight_execution_signature`; failed candidates are retried by default and never admitted.",
        "- Compatible evidence reuse: candidates sharing an exact execution signature reuse verified evidence; deterministic ensemble aggregation uses verified component evidence and recomputes weighted synthetic predictions twice without retraining components solely for aggregation (recorded as `component_evidence_reused=true`, `component_retraining_performed=false`), while retaining finite/direction/query-invariance/reproducibility/lifecycle/memory checks.",
        "- Suite status is `PASS` (all pass), `PARTIAL` (at least one eligible candidate passes) or `FAILED`; each candidate status is independently PASS/FAILED. `run_preflight_for_candidate` records failures loudly without fabricating checks.",
        "- Stage B gate is candidate-level: only candidates with explicit candidate-level PASS synthetic records, all checks true, explicit `NOT_EVALUATED_GPU_ONLY` training parity, CUDA device, measured GPU memory and matching checkpoint fingerprint are eligible. Explicitly requested unverified/failed/blocked candidates fail loudly; with default selection, eligible candidates proceed and ineligible ones are recorded as `SKIPPED` and never executed.",
        "",
        "### 1.5 Accelerated real-data screening",
        "",
        "- Active Stage B order prioritizes TabICLv2, eligible Mitra fine-tuning and native survival; excluded zero-shot/ensemble IDs are absent from active priority/config/counts.",
        "- For each eligible candidate `_run_stage_bc` executes frozen Stage B fold `(2027, 0)` first, saves clean checkpoint with predictions/resources atomically, writes incremental progress JSON, and computes `first_fold_runtime_feasibility` (measured first-fold wall, projected 5-fold/remaining-4-fold wall, remaining budget assessment, note that projection never skips folds). It then continues the remaining four frozen folds (2027:1–4) with per-fold persistence and resume support.",
        "- Frozen M3 split definitions, outcome-isolation requirements, fold-local preprocessing, partition-local pseudo-targets, full Stage C 15-fold scope and Stage D 13-scenario scope are unchanged. Stage C/D authorization gates remain enforced; Stage C count is 8 active eligible candidates and Stage D shortlist 7.",
        "",
        "## 2. Candidate eligibility rules (exact)",
        "",
        f"- Active candidate configs: **{len(config['candidates'])}** = **{len(active_gpu)} GPU research** + **{len(active_cpu)} local CPU complementary**.",
        f"- Excluded Mitra configurations: **{len(excluded)}** (never active, never executed, no affected zero-shot component admitted).",
        "- Stage B eligible candidate criteria (all required): active predeclared GPU Stage B candidate; candidate-level preflight record exists keyed by exact candidate ID; status `PASS`; every recorded check true; synthetic-only / no real patient data; model kind matches; device CUDA; `cpu_gpu_training_parity.status == NOT_EVALUATED_GPU_ONLY`; resources show measured GPU memory; external checkpoint fingerprint (Mitra/TabICL) matches locked expected SHA-256. Native same-fitted-state CPU/GPU inference parity must PASS in CUDA preflight.",
        "- If `candidate_ids` is supplied to Stage B, every requested ID must satisfy all eligibility criteria or execution fails before fitting. If omitted, only eligible candidates run; ineligible candidates appear with status `SKIPPED` and a reason, and the phase reports `PARTIAL` with reason `all_eligible_candidates_complete_unverified_candidates_skipped` when all executed candidates pass.",
        "- Blocked model families (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) remain disabled and are never attached, discovered, imported, downloaded or executed. Excluded Mitra zero-shot/ensemble configurations are likewise never admitted.",
        "",
        "## 3. Preserved accepted infrastructure",
        "",
        "- M8B.1c automatic asset resolution unchanged: default read-only source `/kaggle/input/datasets/procton/m8b-approved-models` (`M8B_MODEL_SOURCE_ROOT`), recursive locked filename/size/SHA-256 discovery (flattened/nested/canonical), canonical symlink-only workspace `/kaggle/working/m8b-approved-models` (`M8B_MODEL_WORKSPACE_ROOT`), automatic `os.environ['M8B_MODEL_ROOT']` and `MODEL_ROOT` assignment, no source modification, conflict/ambiguity/missing/invalid rejection, no downloads, blocked models ignored.",
        "- M8B.1b native runtime profile unchanged: `m8b-kaggle-native-python313-torch211-cu130-v1`; native packages verified in place (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`); exact additional Kaggle dependencies (`mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`); strict metadata/module version checks, torch CUDA suffix, CUDA tensor execution and fresh-process diagnostics preserved.",
        "- M8B.1a scientific integrity preserved: partition-local pseudo-target isolation, fit-once/predict-many adapter lifecycle, Stage D deterministic single-fitted-state clean/stress evaluation, honest Mitra subprocess telemetry, exact default competition data root `/kaggle/input/competitions/novartis-breastcancer` (`M8B_DATA_ROOT` override).",
        "- K03 reference champion unchanged; M3 frozen 974-patient development partition / 15 folds / 172-patient untouched confirmation partition unchanged; hidden test inputs prohibited; no submission output. Stage C/D explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review unchanged.",
        "- Accepted M8B.1a/1b/1c reports are preserved byte-unchanged: `reports/M8B_1a_scientific_integrity.md` (`882cd988...`), `reports/M8B_1b_kaggle_native_runtime_alignment.md` (`7ff63c94...`), `reports/M8B_1c_model_asset_resolution.md` (`099b9939...`).",
        "",
        "## 4. Regression tests and verification",
        "",
        f"- Full local regression suite: {test_summary}",
        "- M8B.1d regression coverage added/updated: GPU-only preflight no CPU training with `NOT_EVALUATED_GPU_ONLY`; native lifecycle metadata contract and same-fitted-state parity/independent-sensitivity fields; Mitra zero-shot/ensemble exclusion and adapter/config/asset guards; root-cause upstream evidence in config/registry; config active/excluded counts and priorities; resumable candidate-level state persistence/immediate write/resume/failed retry/reuse; benchmark of candidate-level eligibility gate accepting partial PASS, rejecting failed/blocked/unrequested/requested-unverified and skipping unverified without adapter invocation; component evidence reuse for ensemble deterministic aggregation without retraining; first-fold-first checkpoint/progress persistence and runtime feasibility assessment with budget stop/resume; report/notebook deterministic regeneration; M8B.1c asset resolution and M8B.1b runtime verification preserved; no patient IDs/forbidden output.",
        "- Report and notebook generation deterministic; both research notebooks regenerated with plain read-only source, policy/provenance scans PASS; config SHA and artifact hashes recorded below.",
        "",
        "## 4a. M8B.1d.1 final GPU runtime hotfix (post-Architect acceptance of M8B.1d)",
        "",
        "- **GPU memory telemetry:** `_SubprocessDeviceMemoryMonitor` and `collect_gpu_environment` now unpack `torch.cuda.mem_get_info()` correctly as `(free, total)` in initialization and polling paths. Physical consistency is enforced for every sample: total memory positive, free memory non-negative and <= total, used memory = total - free in [0,total], total memory stable across samples, peak used >= baseline and <= total, delta = peak - baseline. Invalid samples are counted, discarded and yield `NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES`; preflight validation, result bundle validation and Stage B gate reject invalid/missing physical memory telemetry. A zero device-global memory delta is explicitly marked `gpu_memory_delta_is_execution_proof = false` and is not proof of actual model CUDA execution.",
        "- **TabICLv2 pinned 2.2.1 API:** inspected actual PyPI `tabicl==2.2.1` wheel signatures (not just the older local M8A source mirror): `TabICLRegressor.__init__` has no `memory_budget_mb` kwarg but supports `batch_size`, `kv_cache`, `use_amp`, `checkpoint_version`, `inference_config`; `FinetunedTabICLRegressor.__init__` is keyword-only and supports `amp` plus `extra_regressor_kwargs` forwarded to inner `TabICLRegressor` (no direct `batch_size`, `kv_cache`, `use_amp` or `memory_budget_mb`). Adapter now inspects and binds constructor/fit/predict signatures at runtime; passes supported NumPy arrays and `output_type='mean'`; translates `memory_budget_mb=1024` explicitly to supported `InferenceConfig` `COL_CONFIG/ROW_CONFIG/ICL_CONFIG.safety_factor` fields (derived from requested budget and device total memory, with transparent mapping metadata and no silent drop); routes fine-tune inner inference controls via `extra_regressor_kwargs`; raises actionable `ModelAdapterError` if a required control cannot be preserved. Translation metadata is included in adapter/metadata records.",
        "- **Local actual-upstream validation (no Kaggle execution):** extracted the actual `tabicl==2.2.1` PyPI wheel in `/tmp/opencode/tabicl_wheel_extract` and ran in the existing isolated M8A CPU environment with a minimal `transformers` import stub for the unused fine-tune scheduler symbols. Actual `TabICLRegressor` constructor+fit+predict and actual `FinetunedTabICLRegressor` constructor+fit+predict completed successfully on tiny synthetic CPU data with finite predictions; constructor signatures matched the adapter translation/routing contract. Regression tests also cover exact 2.2.1 API signatures, unsupported-control failure, memory-budget translation, fine-tune `extra_regressor_kwargs` routing, realistic mocked CUDA memory values and invalid sample rejection.",
        "- **Scope preserved:** active candidate configurations, excluded Mitra zero-shot/ensemble configs, priority order, GPU-only preflight, incremental candidate eligibility, automatic asset resolution, Kaggle-native runtime profile, frozen M3 validation, K03 champion and compliance restrictions are unchanged.",
        "",
        "## 4b. M8B.1d.2 Kaggle kernel-source size hotfix (post-execution packaging correction)",
        "",
        "- **Root cause:** Kaggle rejected the pre-hotfix screening notebook (1,501,552 serialized UTF-8 bytes, including a ~487 KB embedded static-metadata cell) with `The kernel source must be less than 1 megabytes in size.`",
        "- **Externalized static metadata:** six static configuration/validation/manifest files are copied byte-identically under `kaggle_datasets/m8b-research-inputs` and loaded from the private Kaggle research-input dataset at default `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override), with exact sizes and pinned SHA-256 verified before use and loud failure on missing/corrupted/modified files. Exact manifest: `reports/m8b_research_input_dataset_manifest.json`.",
        "- **Dedicated stage notebooks:** `m8b_gpu_foundation_screening.ipynb` is Stage B only (`run_stage_b_screening_phase`); Stage C and Stage D run in separate `m8b_gpu_stage_c_validation.ipynb` (`run_stage_c_validation_phase`) and `m8b_gpu_stage_d_robustness.ipynb` (`run_stage_d_robustness_phase`) with explicit authorization gates preserved. Generator enforces serialized UTF-8 size <=900,000 bytes, reports code-source vs serialized size separately, remains deterministic and emits no outputs/execution counts; `CONFIG_FILE_SHA256` is defined from verified configuration contents before all export references.",
        "- **Preserved preflight evidence:** locked configuration SHA-256, runtime profile, frozen M3 fingerprints, checkpoint pins, scientific configurations and eligibility gates are unchanged; existing Stage A preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted by the unchanged gate without requiring Stage A rerun solely for packaging. See `reports/M8B_1d_2_kaggle_kernel_size_hotfix.md`.",
        "",
        "## 5. Exact Owner Kaggle execution instructions",
        "",
        "### 5.1 Dependencies and data/model attachments (unchanged from M8B.1b/1c)",
        "",
        "1. Use a private Kaggle notebook with a GPU runtime (NVIDIA Tesla T4 compatible; >=16 GiB recommended for Mitra; estimate unverified), internet disabled, and attach competition training data at exact `/kaggle/input/competitions/novartis-breastcancer` (local override `M8B_DATA_ROOT`). Also attach the private research metadata dataset at `/kaggle/input/datasets/procton/m8b-research-inputs` (override `M8B_RESEARCH_INPUT_ROOT`); exact six-file preparation directory is `kaggle_datasets/m8b-research-inputs` and manifest `reports/m8b_research_input_dataset_manifest.json` (never add raw patient data, identifiers, model weights or source code).",
        "2. **Do not replace/upgrade native Kaggle packages.** Verify native Python 3.13 has `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`. In Kaggle Notebook Settings -> Install dependencies configure only:",
        "",
        "```text",
        *list(dep["additional_kaggle_install_dependencies"]),
        "```",
        "",
        "3. Attach the existing private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT`); do not create manual symlinks—both notebooks automatically resolve locked files recursively and create/reuse symlinks in `/kaggle/working/m8b-approved-models` before model initialization. Never attach blocked checkpoints. Excluded Mitra zero-shot configs need no special action (they are not active).",
        "",
        "### 5.2 Run Stage A preflight (GPU-only candidate-level)",
        "",
        "1. Open `notebooks/research/m8b_gpu_preflight.ipynb` and run all cells top-to-bottom on the GPU runtime.",
        "2. Confirm runtime/model-asset checks PASS; inspect candidate-level statuses and `eligible_candidate_ids`. Confirm GPU-only policy: `cpu_gpu_training_parity.status == NOT_EVALUATED_GPU_ONLY`; no independent CPU training runs. For native candidates confirm `native_same_fitted_state_cpu_gpu_inference_parity.status == PASS` with identical learned parameters and separate `native_independent_cross_device_training_sensitivity.status == NOT_EVALUATED_GPU_ONLY`. Excluded Mitra zero-shot candidates are absent.",
        "3. Candidate evidence is persisted immediately under `/kaggle/working/m8b_results/m8b_preflight_candidates`. If interrupted, rerun top-to-bottom to resume valid candidate records; failed candidates retry and are never admitted. A `GPU_PREFLIGHT_PARTIAL_PASS` result with eligible candidates proceeds; a single failing family does not block unrelated eligible candidates.",
        "4. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private. Local import command:",
        "",
        "```bash",
        "novartis-pfs m8b-import-results \\",
        "  --bundle /path/to/m8b_preflight_results.json \\",
        "  --checksum /path/to/m8b_preflight_results.json.sha256 \\",
        "  --destination artifacts/m8b/imported \\",
        "  --config configs/m8b_gpu_research.json",
        "```",
        "",
        "### 5.3 Run Stage B accelerated screening",
        "",
        "1. Open the dedicated Stage B notebook `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately with research-input and approved-model datasets attached; attach/retain the Stage A bundle and `.sha256` (set `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH` if not at `/kaggle/working/m8b_results/m8b_preflight_results.json(.sha256)`). Existing bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid; no Stage A rerun is required for packaging. Use a clean results directory for current-profile checkpoints (`/kaggle/working/m8b_results/checkpoints`).",
        "2. This notebook executes Stage B only (`stage_b_screen`; no phase selector). Optionally set `M8B_CANDIDATE_IDS` to a comma-separated subset of eligible candidate IDs (for example the first eligible TabICLv2 candidate) for focused execution; any requested ineligible ID fails loudly. With default all selections, eligible candidates proceed in priority order while unverified/failed ones are skipped (`SKIPPED`) and never executed.",
        "3. For each eligible candidate the first frozen fold `(2027,0)` is executed first, checkpointed with resource telemetry, progress JSON written under `/kaggle/working/m8b_results/checkpoints/progress/stage_b_screen/`, runtime feasibility assessed, then remaining folds `(2027,1-4)` continue. If the wall budget stops execution, status is `RESUMABLE_BUDGET_STOP`; rerun in the same working directory to resume completed folds. Inspect `first_fold_runtime_feasibility` and measured timing/memory.",
        "4. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256`; run the local import command with `--bundle`/`--checksum` for Stage B. Keep checkpoints private and return aggregate bundle for Architect review.",
        "",
        "### 5.4 Stage C/D (only after explicit authorization following Stage B review)",
        "",
        "1. Stage C requires `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`; open the dedicated `notebooks/research/m8b_gpu_stage_c_validation.ipynb` in the same private results directory, reuse valid 2027 checkpoints, run remaining folds, return bundle for review.",
        "2. Stage D requires `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`, complete Stage C clean checkpoints, and uses the dedicated `notebooks/research/m8b_gpu_stage_d_robustness.ipynb`; deterministic single-fitted-state refit verification and 13 frozen stress scenarios unchanged.",
        "",
        "## 6. Realistic remaining limitations",
        "",
        "- Local host has no CUDA GPU and no full approved model asset set; actual GPU runtime/memory, native same-fitted-state CPU/GPU inference parity and real Stage B C-index results remain unverified until Owner executes the regenerated notebooks on Kaggle. No performance claim is made locally.",
        "- Mitra zero-shot/ensemble configurations are excluded rather than fixed; a future re-inclusion requires an upstream-verified true zero-shot path demonstrating zero epochs and no bagged child fits. Current active Mitra evidence covers fine-tuning only.",
        "- Stage B first-fold runtime feasibility is a crude linear single-fold projection; it is not a completion guarantee and never skips remaining folds except actual configured budget exhaustion. Owner must monitor real first-fold timing/memory.",
        "- Preflight synthetic fixture is small (96 support/96 query rows); resource estimates are measured-anchored planning ranges only and Stage B first-fold measurements govern scaling.",
        "- Historical independent native cross-device training failure/sensitivity evidence is preserved as external history; it was not locally reproducible or numerically fabricated, and same-fitted-state inference parity is explicitly distinct.",
        "- Stage B is five-fold repeat-2027 exploratory registry development screening only; registry CV is not the official combined leaderboard score, and hidden trial outcomes remain unavailable. Confirmation partition remains untouched; M9/deployment not advanced.",
        "",
    ]
    if hashes:
        lines += ["## 7. Artifact hashes", "", "| Artifact | SHA-256 |", "|---|---|"]
        for name in sorted(hashes):
            lines.append(f"| `{name}` | `{hashes[name]}` |")
        lines.append("")
    lines += [
        "## 8. Recommended next action",
        "",
        "Architect review of this M8B.1d commit/report; Owner manually runs the regenerated Stage A GPU-only preflight notebook, downloads its candidate-level bundle, runs Stage B accelerated screening (starting with TabICLv2/eligible Mitra fine-tuning/native in priority order) and returns the aggregate Stage B bundle for review before any Stage C/D authorization. No M9, deployment or submission advance.",
    ]
    return "\n".join(lines)


def build_m8b_1d_2_kaggle_kernel_size_hotfix_report_markdown(
    config: Mapping[str, Any],
    config_sha: str,
    *,
    notebook_provenance: Mapping[str, Mapping[str, Any]],
    research_input_manifest: Mapping[str, Any],
    artifact_hashes: Mapping[str, str] | None = None,
    test_summary: str = "See docs/STATUS.md for current local test results.",
) -> str:
    """Build the required M8B.1d.2 Kaggle kernel-source size hotfix report."""

    prov = notebook_provenance
    dataset_manifest = research_input_manifest
    hashes = artifact_hashes or {}
    dep = config["gpu_runtime_dependencies"]
    baseline_sizes = {
        "m8b_gpu_preflight.ipynb": {
            "serialized_size_bytes": 589758,
            "code_source_size_bytes": 475118,
            "markdown_source_size_bytes": 9342,
        },
        "m8b_gpu_foundation_screening.ipynb": {
            "serialized_size_bytes": 1501552,
            "code_source_size_bytes": 1252473,
            "markdown_source_size_bytes": 9819,
        },
        "m8b_gpu_stage_c_validation.ipynb": None,
        "m8b_gpu_stage_d_robustness.ipynb": None,
    }
    notebook_order = (
        ("preflight", "m8b_gpu_preflight.ipynb", "Stage A preflight"),
        ("screening", "m8b_gpu_foundation_screening.ipynb", "Stage B screening (dedicated)"),
        ("stage_c_validation", "m8b_gpu_stage_c_validation.ipynb", "Stage C validation (dedicated)"),
        ("stage_d_robustness", "m8b_gpu_stage_d_robustness.ipynb", "Stage D robustness (dedicated)"),
    )
    lines = [
        "# M8B.1d.2 — Kaggle Kernel Source Size Hotfix",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle execution**",
        "Starting checkpoint: `2fd819b` (accepted M8B.1d.1)",
        f"Locked configuration preserved byte-unchanged: `configs/m8b_gpu_research.json` SHA-256 `{config_sha}`",
        f"Runtime profile preserved: `{dep['runtime_profile_id']}` v{dep['runtime_profile_version']}",
        "Existing accepted Stage A preflight bundle file SHA-256 preserved for compatibility: `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a`.",
        "",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion; all scientific configurations, candidate counts/"
        "exclusions, frozen M3 validation fingerprints, runtime profile, approved checkpoint fingerprints, automatic approved-model asset "
        "resolution and Stage B/C/D gates are unchanged. No Kaggle notebook was executed, no submission was generated, no confirmation or hidden "
        "test data was accessed, and no M9/deployment advance occurred.",
        "",
        "## 1. Root cause and implemented correction",
        "",
        "- **Observed failure:** Kaggle Run/Commit rejected the generated screening notebook with `The kernel source must be less than 1 megabytes in size.` "
        "The pre-hotfix `notebooks/research/m8b_gpu_foundation_screening.ipynb` serialized to **1,501,552 UTF-8 bytes** (1,252,473 bytes code source + 9,819 bytes markdown source). "
        "A single embedded static-metadata cell alone was ~487 KB.",
        "- **Correction 1 — externalized static metadata:** the six static configuration/validation/manifest resources previously embedded as plain-text notebook cells "
        "are now loaded from a private Kaggle research-input dataset (default `/kaggle/input/datasets/procton/m8b-research-inputs`; override `M8B_RESEARCH_INPUT_ROOT`). "
        "The notebook loader independently pins exact sizes and SHA-256 fingerprints and fails loudly on missing, wrong-size, modified or non-UTF-8 files before use.",
        "- **Correction 2 — dedicated stage notebooks:** `notebooks/research/m8b_gpu_foundation_screening.ipynb` is now dedicated to Stage B (`run_stage_b_screening_phase`, "
        "Stage B source closure only). Stage C and Stage D execute in separate dedicated notebooks `notebooks/research/m8b_gpu_stage_c_validation.ipynb` "
        "(`run_stage_c_validation_phase`) and `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` (`run_stage_d_robustness_phase`), preserving explicit authorization gates. "
        "The existing combined `run_research_phase` API remains available for compatibility.",
        "- **Correction 3 — `CONFIG_FILE_SHA256` export defect:** all generated research notebooks define `CONFIG_FILE_SHA256` in the verified metadata loader cell from the "
        "exact verified configuration contents/bytes before any runtime or result-bundle export code references it. Regression tests execute the loader and inspect the "
        "generated export path order.",
        "- **Correction 4 — automated size enforcement:** the generator measures actual serialized UTF-8 bytes before writing, rejects any research notebook above "
        "`900,000` bytes with a loud `RuntimeError`, records code-source and markdown-source sizes separately from total serialized/envelope sizes, preserves deterministic "
        "generation and emits no stored outputs or execution counts.",
        "",
        "## 2. Exact notebook size measurements before and after",
        "",
        "| Notebook | Role | Before (bytes) | After serialized (bytes) | After code source (bytes) | After markdown source (bytes) | JSON envelope (bytes) | <=900,000 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for key, filename, role in notebook_order:
        p = prov.get(key, {})
        before = baseline_sizes.get(filename)
        before_text = f"{before['serialized_size_bytes']:,}" if before else "not present (new)"
        after = int(p.get("serialized_size_bytes", 0))
        env_bytes = after - int(p.get("code_source_size_bytes", 0)) - int(p.get("markdown_source_size_bytes", 0))
        lines.append(
            f"| `notebooks/research/{filename}` | {role} | {before_text} | {after:,} | "
            f"{int(p.get('code_source_size_bytes', 0)):,} | {int(p.get('markdown_source_size_bytes', 0)):,} | "
            f"{env_bytes:,} | {'YES' if after <= 900000 else 'NO'} |"
        )
    lines += [
        "",
        "All four generated notebooks remain strict JSON without stored outputs (`outputs: []`, `execution_count: null`) and are <= 900,000 UTF-8 bytes. "
        "Byte-exact deterministic regeneration and provenance/source-closure verification pass locally.",
        "",
        "## 3. Externalized static research metadata dataset",
        "",
        f"- **Preparation directory:** `{dataset_manifest['preparation_directory']}`",
        f"- **Exact dataset manifest:** `reports/m8b_research_input_dataset_manifest.json`",
        f"- **Default Kaggle attachment root:** `{dataset_manifest['default_kaggle_attachment_root']}`",
        f"- **Local/alternative override environment variable:** `{dataset_manifest['override_env']}`",
        f"- **Dataset file count:** {dataset_manifest['dataset_file_count']}",
        "- **Safety policy:** exact authoritative repository bytes and relative paths preserved; no raw patient data, patient identifiers, model weights, credentials or Python source; private Owner-controlled dataset only.",
        "",
        "| Relative path | Bytes | SHA-256 | Content class |",
        "|---|---:|---|---|",
    ]
    for item in dataset_manifest["files"]:
        lines.append(
            f"| `{item['relative_path']}` | {int(item['size_bytes']):,} | `{item['sha256']}` | `{item['content_class']}` |"
        )
    lines += [
        "",
        "All four notebooks load and verify all six files before use. The `configs/m8b_gpu_research.json` file in the dataset is byte-identical to the locked repository configuration and retains SHA-256 `" + config_sha + "`; "
        "every dataset file is verified byte-identical to its authoritative repository counterpart by automated tests.",
        "",
        "## 4. Notebook readability and policy compliance",
        "",
        "- All executable Python remains ordinary human-readable Python directly in notebook cells. No Base64/compressed source payloads, embedded ZIP archives, runtime "
        "source reconstruction, dynamic `exec`/`eval`/`compile`/`__import__`, external local-project imports, runtime package installation/downloads or obfuscation are present.",
        "- The generated metadata loader is ordinary readable Python using standard-library `pathlib`, `hashlib`, `json` and `os` with inline pinned relative paths, sizes and SHA-256 values; it imports no project modules.",
        "- Existing M8B.1c automatic approved-model asset resolution is unchanged: recursive locked filename/size/SHA-256 lookup from `/kaggle/input/datasets/procton/m8b-approved-models` "
        "(`M8B_MODEL_SOURCE_ROOT`), verified canonical symlink workspace `/kaggle/working/m8b-approved-models` (`M8B_MODEL_WORKSPACE_ROOT`), automatic `M8B_MODEL_ROOT`/`MODEL_ROOT`, "
        "no source modification, loud failure on missing/invalid/ambiguous/conflicting files, no downloads and blocked families ignored.",
        "- Notebook policy/provenance scans verify every code cell compiles, all section headings exist, no prohibited imports/calls/text patterns occur, no stored outputs or execution counts exist, "
        "and every exported source definition matches repository file/line/hash provenance.",
        "",
        "## 5. Stage specialization and preserved gates",
        "",
        "- **Stage A (`m8b_gpu_preflight.ipynb`):** externalizes configuration/input manifest, preserves GPU-only candidate-level preflight, incremental evidence persistence, automatic asset resolution, same-fitted-state/lifecycle checks and checksum-verifiable bundle export.",
        "- **Stage B (`m8b_gpu_foundation_screening.ipynb`):** dedicated `run_stage_b_screening_phase` only. It requires a checksum-valid, config/split/runtime-profile/fresh-diagnostics/CUDA-tensor/model-asset-resolution valid applicable Stage A bundle; only candidate-level PASS records are eligible, ineligible/failed/blocked candidates are skipped and never executed, priority order is TabICLv2, eligible Mitra fine-tuning, native survival, and each eligible candidate persists first-fold results/resources and runtime feasibility before remaining folds.",
        "- **Stage C (`m8b_gpu_stage_c_validation.ipynb`):** dedicated `run_stage_c_validation_phase`, requiring `M8B_STAGE_C_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE`; evaluates 15 frozen folds, reusing valid 2027 checkpoints when present.",
        "- **Stage D (`m8b_gpu_stage_d_robustness.ipynb`):** dedicated `run_stage_d_robustness_phase`, requiring `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE`; complete Stage C clean checkpoints are required; one deterministic clean-pipeline refit per component per fold is verified against accepted Stage C checkpoints and predicts clean + all 13 frozen stress scenarios from that same fitted state.",
        "- Stage C/D authorization gates, Stage B candidate-level eligibility, fold isolation, partition-local pseudo-targets, auto-approved model asset rules, blocked-model restrictions and confirmation/test prohibitions are unchanged. Stage C/D were not executed or advanced.",
        "",
        "## 6. Preserved accepted GPU preflight evidence",
        "",
        "- Scientific configuration file is byte-unchanged at SHA-256 `" + config_sha + "`; runtime profile is unchanged (`" + dep["runtime_profile_id"] + "` v" + str(dep["runtime_profile_version"]) + "`); frozen M3 validation fingerprints and approved checkpoint pins are unchanged.",
        "- The existing Owner-completed Stage A preflight bundle file SHA-256 `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted by the unchanged `verify_preflight_execution_gate` checksum/config/split/runtime-profile/CUDA/asset-resolution/candidate-level eligibility mechanism. Its payload was generated against the same config SHA and unchanged gate requirements; packaging the notebook differently does not invalidate it.",
        "- No supported eligibility check was removed or weakened. Stage A re-execution is **not** required solely because of this notebook packaging change; the Owner may attach the existing bundle/sidecar directly to Stage B. Re-running preflight is optional if desired.",
        "",
        "## 7. Automated verification",
        "",
        f"- Local regression/test verification: {test_summary}",
        "- Added/updated tests verify: every generated research notebook is <=900,000 UTF-8 bytes and policy/provenance provenance sizes match; deterministic byte-exact regeneration of all four notebooks; code-source and serialized sizes are reported separately; generator rejects oversized notebooks loudly; external metadata dataset files are byte-identical to authoritative repository files; loader succeeds only with exact verified files and fails loudly on missing/wrong-size/corrupted/non-UTF-8 metadata; `CONFIG_FILE_SHA256` is defined by the verified loader cell before all export references and equals the preserved locked config SHA; legacy preflight bundle/config compatibility at the unchanged gate; plain-readable policy and no prohibited mechanisms; Stage B notebook contains Stage B closure only (no Stage D/stress execution closure or phase selector) while Stage C/D notebooks retain explicit authorization gates; source/config/frozen validation preservation; no confirmation/test access; K03 remains unchanged champion.",
        "- Local generation/verification ran on CPU only; no full GPU campaign was executed locally.",
        "",
        "## 8. Exact Owner dataset upload and execution instructions",
        "",
        "1. **Upload the private research-input dataset:** create/update a private Owner-controlled Kaggle dataset with the exact files and relative paths under "
        f"`{dataset_manifest['preparation_directory']}` (six files listed in Section 3). Keep it private; do **not** add raw data, patient identifiers, model weights, credentials or Python source.",
        "2. **Attach it to each research notebook** so it mounts at the default `/kaggle/input/datasets/procton/m8b-research-inputs` (or set `M8B_RESEARCH_INPUT_ROOT` to an alternative/local mount). "
        "If the dataset layout does not match the pinned relative paths/sizes/SHA-256, the notebook fails loudly before model execution.",
        "3. **Keep the existing approved-model dataset attached** at `/kaggle/input/datasets/procton/m8b-approved-models` (or `M8B_MODEL_SOURCE_ROOT`) and keep the Kaggle-native dependency setup unchanged: "
        "never replace native packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`); configure only "
        "`mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3` in Kaggle Install dependencies; run private GPU runtime, internet disabled.",
        "4. **Stage A preflight:** the existing bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid; no Stage A rerun is required solely for notebook size. "
        "If a fresh preflight is run, use the updated `notebooks/research/m8b_gpu_preflight.ipynb` with both private datasets attached.",
        "5. **Stage B:** open updated `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately with the research-input dataset and approved-model dataset attached, and provide the existing preflight bundle/sidecar "
        "(same working directory default or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`). Run top-to-bottom; this notebook is Stage B only (no phase selector). Optionally set `M8B_CANDIDATE_IDS`. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256` and return for Architect review; retain private checkpoints if continuing in the same session.",
        "6. **Stage C/D only after explicit authorization following review:** use `notebooks/research/m8b_gpu_stage_c_validation.ipynb` with `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`, then `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` with `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage C clean checkpoints are complete. Download/import respective bundles with the documented local checksum-verified `novartis-pfs m8b-import-results` command. Never publish private checkpoints or OOF; no leaderboard submission.",
        "7. **Rebuild locally when needed:** `python scripts/build_m8b_reports.py` regenerates the metadata dataset preparation directory, exact dataset manifest, four notebooks/provenance files and reports deterministically; the generator refuses any notebook above 900,000 bytes.",
        "",
        "## 9. Limitations and unresolved items",
        "",
        "- Kaggle's actual runtime source-size enforcement is verified only after Owner uploads and executes a notebook on Kaggle; local measurements prove serialized UTF-8 size <=900,000 bytes (well below 1 MB), with the largest Stage D notebook at the measured size in Section 2.",
        "- The actual Owner-side Stage A preflight bundle file with SHA-256 `34e4b3c0...` is not committed to the repository (correctly kept private); compatibility is preserved structurally and locally tested against the unchanged checksum/config/split/runtime-profile/CUDA/asset-resolution gate and locked config SHA-256. The Owner should retain the original bundle and sidecar unchanged.",
        "- Local host is CPU-only without full approved model weights; real GPU execution, memory/timing and Stage B/C/D scientific results remain unverified until Owner manual Kaggle execution. No performance claim is made locally.",
        "- Stage C/D dedicated notebooks preserve resumability/checkpoint reuse when sharing the same private results directory/session; starting a fresh session requires reattaching private checkpoints or recomputation as before.",
        "- Registry development CV remains registry-only evidence; hidden trial outcomes remain unavailable; confirmation partition remains untouched; M9 and deployment advancement remain out of scope. No leaderboard/submission output exists.",
    ]
    if hashes:
        lines += ["", "## 10. Artifact hashes", "", "| Artifact | SHA-256 |", "|---|---|"]
        for name in sorted(hashes):
            lines.append(f"| `{name}` | `{hashes[name]}` |")
    lines += [
        "",
        "## 11. Recommended next action",
        "",
        "Architect review of this M8B.1d.2 hotfix commit/report. Owner uploads the exact private research-input dataset listed in Section 3, attaches it at `/kaggle/input/datasets/procton/m8b-research-inputs`, and runs the dedicated Stage B notebook with the preserved existing Stage A preflight bundle. Return the Stage B aggregate bundle for Architect review before separate explicitly authorized Stage C/D execution. No Kaggle submission or M9 advancement.",
    ]
    return "\n".join(lines)
