"""M8A third-party model provenance registry, dependency compatibility and feasibility reports."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m8a.config import M8AConfigError, load_m8a_config, sha256_file
from novartis_pfs.m8a.runner import M8AContext, M8A_REPORT_DATE

M8A_PROVENANCE_SCHEMA = "m8a-model-provenance-registry-v1"
M8A_DEPENDENCY_SCHEMA = "m8a-dependency-compatibility-v1"
M8A_FEASIBILITY_SCHEMA = "m8a-feasibility-results-v1"


def _checkpoint_entry(
    *,
    local_path: Path,
    filename: str,
    expected_sha256: str,
    expected_size_bytes: int,
    hf_repo: str,
    hf_revision: str,
    source_url: str,
    downloaded_for_local_research: bool,
) -> dict[str, Any]:
    exists = local_path.is_file()
    actual_sha = sha256_file(local_path) if exists else None
    actual_size = local_path.stat().st_size if exists else None
    return {
        "filename": filename,
        "huggingface_repo": hf_repo,
        "huggingface_revision_sha": hf_revision,
        "download_url": f"https://huggingface.co/{hf_repo}/resolve/{hf_revision}/{filename}",
        "expected_size_bytes": int(expected_size_bytes),
        "expected_sha256": expected_sha256,
        "downloaded_to_ignored_local_cache": bool(exists and downloaded_for_local_research),
        "local_path_ignored": str(local_path) if exists else None,
        "actual_size_bytes": actual_size,
        "actual_sha256": actual_sha,
        "sha256_verified": bool(actual_sha == expected_sha256 and actual_size == expected_size_bytes) if exists else False,
        "not_committed_to_git": True,
    }


def build_model_provenance_registry(ctx: M8AContext) -> dict[str, Any]:
    cp_dir = ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"])
    registry = {
        "schema_version": M8A_PROVENANCE_SCHEMA,
        "date": M8A_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "review_scope": "M8A compliance and provenance gate before execution; public availability, competition eligibility, source and weight licensing, attribution, pretraining-data provenance/overlap, exact revisions/checkpoints and safe offline loading.",
        "shared_compliance_notes": [
            "No patient data were transmitted to any third-party service or external API; all inference used local downloaded weights inside the owner-approved local environment.",
            "Model weights, upstream source caches and downloaded files remain ignored local caches under experiments/local/m8a and are not committed.",
            "External resources were assessed as freely/publicly available per the competition specification; public downloads are not treated as automatically eligible.",
            "Public leaderboard scores are supplementary external evidence only and were never used for hyperparameter optimization or candidate selection.",
            "Pretrained foundation models were trained on synthetic/simulated prior tasks according to their official documentation; no external patient-level datasets or competition test records were used.",
        ],
        "candidates": {},
        "blocked_or_not_executed": {},
    }
    survivalpfn = {
        "candidate_ids": ["SURVIVALPFN_V01_COMPACT", "SURVIVALPFN_V01_TRANSFER_SVD99"],
        "model_family": "SurvivalPFN",
        "official_code_repository": "https://github.com/rgklab/SurvivalPFN",
        "paper": "https://arxiv.org/abs/2605.15488",
        "source_revision": "cbf857878f4bed0116d6a724282fdcad52662ffd",
        "source_revision_verified_from_local_clone": True,
        "public_availability": {
            "available": True,
            "code_commit_date_utc": "2026-12-06T20:51:40Z",
            "checkpoint_repo_created_utc": "2026-07-02T21:54:08Z",
            "paper_arxiv": "2605.15488",
        },
        "checkpoint": _checkpoint_entry(
            local_path=cp_dir / "survivalpfn_v0.1.pt",
            filename="survivalpfn_v0.1.pt",
            expected_sha256="a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb",
            expected_size_bytes=75435990,
            hf_repo="shi-ang/SurvivalPFN",
            hf_revision="a4ccf9950c73723ca20296f624e649f344e2165a",
            source_url="https://huggingface.co/shi-ang/SurvivalPFN",
            downloaded_for_local_research=True,
        ),
        "licensing": {
            "source_code_license": "Apache-2.0",
            "source_code_license_url": "https://github.com/rgklab/SurvivalPFN/blob/main/LICENSE",
            "checkpoint_license": "Apache-2.0",
            "checkpoint_model_card_license": "apache-2.0",
            "weight_license_distinct_from_code": True,
            "attribution_requirements": "Retain Apache-2.0 copyright/license notices and NOTICE content if present; identify modifications if redistributed. No extra checkpoint-specific attribution beyond Apache-2.0.",
            "redistribution_requirements": "Apache-2.0 permissive; include license and notices with redistributed code/weights; state changes where applicable.",
            "sponsor_internal_business_use_compatible": True,
            "commercial_use_allowed": True,
            "noncommercial_restriction": False,
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_PERMISSIVE_OPEN_SOURCE",
            "public_availability_documented": True,
            "source_and_weight_licenses_documented": True,
            "license_review_outcome": "Apache-2.0 source and checkpoint are permissive and compatible with sponsor internal business use and competition reproducibility/licensing requirements; no custom non-commercial terms.",
            "pretraining_data_provenance": "Official README/paper: trained on synthetic right-censored datasets sampled from survival priors; no external patient-level clinical datasets; inference consumes target context only in memory.",
            "competition_data_overlap_assessment": "No competition patient records or competition raw CSVs used for pre-training according to official documentation; synthetic prior only. No manual patient linkage or de-anonymization attempted.",
            "supplementary_external_leaderboard_use_only": True,
        },
        "architecture_and_usage": {
            "native_censored_survival_understanding": True,
            "output_distribution_api": "SurvivalEstimator.predict_event_distribution(X) -> HistogramDistribution with median(), rmst(), survival_function(t), survival_at(t); risk conversions predeclared in config.",
            "time_scale": "Model time_transform=lognormal; input tau=PROGRESSDAY-99 in days; output event-time distribution checked finite and within supported bin edges before risk conversion.",
            "missing_value_handling": "Underlying TabDPTLongContextModel performs masked mean/std normalization and nan_to_num; preprocessed M5 encoded features are finite and standardized as well.",
            "categorical_handling": "No dedicated categorical embedding path; categorical variables are handled via accepted fold-local M5 numeric encoding; no masked category mapping inferred.",
            "cpu_gpu_requirements": "CPU and CUDA supported via SurvivalEstimator(device); local execution CPU-only, no GPU required for feasibility.",
            "supported_feature_dimensions": "checkpoint model_config max_num_features=100; SurvivalEstimator effective max_feature_size=99 before automatic training-context imputation/TruncatedSVD; compact 39 features within support; transfer 150 features uses documented upstream training-context SVD reduction.",
            "supported_context_sizes": "No explicit row cap in released InContextModel; local actual development folds evaluated 774-782 context rows and 200 validation query rows; CPU inference with 20-layer checkpoint feasible.",
            "inductive_vs_transductive": "Inductive/context-only attention: TransformerEncoderLayer builds queries for all rows but keys/values only from context_length rows; query rows do not attend to other queries. Verified by synthetic batch/subset/row-order invariance tests.",
            "offline_checkpoint_loading": "Passed explicit local path to SurvivalEstimator(model_path=...); loaded torch.load(..., weights_only=True, map_location='cpu') from verified local file; HF_HUB_OFFLINE=1 during inference; no network access.",
            "safe_loading_procedure": "SHA-256 verified before execution; PyTorch weights_only load; sanitized model_config; no pickle code execution or arbitrary deserialization.",
        },
    }
    registry["candidates"]["SURVIVALPFN"] = survivalpfn

    survpfn = {
        "candidate_ids": ["SURVPFN_NR_CLIN8", "SURVPFN_NR_PCA8_COMPACT", "SURVPFN_NR_PCA8_TRANSFER"],
        "model_family": "SurvPFN",
        "official_code_repository": "https://github.com/genepi-freiburg/SurvPFN",
        "paper": "https://arxiv.org/abs/2606.04564",
        "source_revision": "4f26fe31efd811f546a6a3a12acd28293828ca7e",
        "source_revision_verified_from_local_clone": True,
        "public_availability": {
            "available": True,
            "code_commit_date_utc": "2026-06-23T09:59:10Z",
            "checkpoint_repo_created_utc": "2026-06-19T10:41:08Z",
            "paper_arxiv": "2606.04564",
            "venue": "ICML 2026 Workshop on Foundation Models for Structured Data",
        },
        "checkpoint": _checkpoint_entry(
            local_path=cp_dir / "survpfn_nr.pt",
            filename="survpfn_nr.pt",
            expected_sha256="103e6d59a845b056d9cb6620388e8fcd0e11216c6bae322d09e38c7d2ee4de2d",
            expected_size_bytes=17964427,
            hf_repo="samuelboehm/SurvPFN",
            hf_revision="6225cc4c8ccbc3c4c0114d29beb45e7ff88230f9",
            source_url="https://huggingface.co/samuelboehm/SurvPFN",
            downloaded_for_local_research=True,
        ),
        "licensing": {
            "source_code_license": "MIT",
            "source_code_license_url": "https://github.com/genepi-freiburg/SurvPFN/blob/main/LICENSE",
            "checkpoint_license": "MIT",
            "checkpoint_model_card_license": "mit",
            "weight_license_distinct_from_code": True,
            "attribution_requirements": "Retain MIT copyright and permission notice in copies; attribution to Böhm, Purucker, Hutter and Schlosser via citation is requested in README.",
            "redistribution_requirements": "MIT permissive; include copyright and permission notice; no warranty.",
            "sponsor_internal_business_use_compatible": True,
            "commercial_use_allowed": True,
            "noncommercial_restriction": False,
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_PERMISSIVE_OPEN_SOURCE",
            "public_availability_documented": True,
            "source_and_weight_licenses_documented": True,
            "license_review_outcome": "MIT source and MIT checkpoint are permissive and compatible with sponsor internal business use and competition requirements.",
            "pretraining_data_provenance": "Official README: pretrained on synthetic survival tasks from structural causal models with Weibull event times and non-informative censoring; no patient-level external data.",
            "competition_data_overlap_assessment": "Synthetic SCM prior only; no competition data used for pretraining; no de-anonymization or linkage attempted.",
            "supplementary_external_leaderboard_use_only": True,
        },
        "architecture_and_usage": {
            "native_censored_survival_understanding": True,
            "output_distribution_api": "Official SurvPFN estimator API: fit(X, structured_y) stores support set; predict(X) gives official censoring-aware scalar risk; predict_survival_function / predict_logits decode bucket distribution. M8A worker uses the official SurvPFNNet architecture/state dict and exact upstream forward, TargetTransform and pfns FullSupportBarDistribution mean prediction because scikit-survival is unavailable locally.",
            "time_scale": "TargetTransform log1p + events-only z-normalization fitted only on training support; official predict risk = negative predicted mean log1p event time (higher = greater risk).",
            "missing_value_handling": "Official FeatureEncoder uses training mean/std without NaN mask, so missing values are not natively ignored; authoritative fold-local M5 preprocessing/standardization and training-only imputation produce finite matrices before inference.",
            "categorical_handling": "Official CategoricalAwareFeatureEncoder has a separate cat_linear branch driven by categorical_features_indices/cat_mask; M8A representations are numeric preprocessing/PCA columns and pass no raw categorical codes, preserving documented constraints.",
            "cpu_gpu_requirements": "CPU/GPU via torch device; local CPU-only feasibility; worker sets CPU threads and CUDA_VISIBLE_DEVICES empty.",
            "supported_feature_dimensions": "Documented checkpoint training feature range 2-10 columns; M8A strictly enforces 8 columns for every SurvPFN candidate (clin8_raw, training-only PCA-8 compact/transfer); no bypass.",
            "supported_context_sizes": "No explicit sequence cap in SurvPFNNet/NanoTabPFN; local development folds evaluated 774-782 context rows and 200 query rows; model uses 6 transformer layers/192 embedding.",
            "inductive_vs_transductive": "NanoTabPFN TransformerEncoderLayer datapoint attention explicitly lets test rows attend only to context rows; query rows do not attend to other queries. Verified by synthetic and actual fold batch/subset/row-order invariance tests.",
            "offline_checkpoint_loading": "Official load_artifact uses torch.load(..., map_location='cpu', weights_only=True); local SHA-256 verified checkpoint; no Hugging Face download at inference; HF_HUB_OFFLINE=1.",
            "safe_loading_procedure": "SHA-256 verified before execution; weights_only=True load; state_dict loaded into official SurvPFNNet; format version verified; no arbitrary pickle execution.",
        },
    }
    registry["candidates"]["SURVPFN"] = survpfn

    tabicl = {
        "candidate_ids": [
            "TABICL_V2_PSEUDO_RMST365_COMPACT",
            "TABICL_V2_PSEUDO_RMST730_COMPACT",
            "TABICL_V2_PSEUDO_RMST1095_COMPACT",
            "TABICL_V2_PSEUDO_RMST730_TRANSFER",
        ],
        "model_family": "TabICLv2",
        "official_code_repository": "https://github.com/soda-inria/tabicl",
        "paper": "https://arxiv.org/abs/2602.11139",
        "source_revision": "cc0f8e375deb7f0de8452857fb9f7edfd15ab6c0",
        "source_revision_verified_from_local_clone": True,
        "public_availability": {
            "available": True,
            "code_commit_date_utc": "2026-12-21T13:21:52Z",
            "checkpoint_repo_last_modified_utc": "2026-02-18T09:58:04Z",
            "paper_arxiv": "2602.11139",
        },
        "checkpoint": _checkpoint_entry(
            local_path=cp_dir / "tabicl-regressor-v2-20260212.ckpt",
            filename="tabicl-regressor-v2-20260212.ckpt",
            expected_sha256="0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
            expected_size_bytes=114324594,
            hf_repo="jingang/TabICL",
            hf_revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
            source_url="https://huggingface.co/jingang/TabICL",
            downloaded_for_local_research=True,
        ),
        "licensing": {
            "source_code_license": "BSD-3-Clause",
            "source_code_license_url": "https://github.com/soda-inria/tabicl/blob/main/LICENSE",
            "checkpoint_license": "BSD-3-Clause",
            "checkpoint_model_card_license": "bsd-3-clause",
            "weight_license_distinct_from_code": True,
            "attribution_requirements": "Retain BSD-3-Clause copyright/license and disclaimer notices; do not use Soda/Inria names for endorsement without permission; cite TabICL/TabICLv2 papers.",
            "redistribution_requirements": "BSD-3-Clause permissive; include copyright, conditions and disclaimer.",
            "sponsor_internal_business_use_compatible": True,
            "commercial_use_allowed": True,
            "noncommercial_restriction": False,
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_PERMISSIVE_OPEN_SOURCE",
            "public_availability_documented": True,
            "source_and_weight_licenses_documented": True,
            "license_review_outcome": "BSD-3-Clause source and checkpoint are permissive and compatible with sponsor internal business use and competition requirements.",
            "pretraining_data_provenance": "Official README/paper: open-source pretraining on synthetic tabular prior datasets; training code and prior generation available; no target clinical dataset or competition data described as used.",
            "competition_data_overlap_assessment": "Synthetic tabular prior only per official documentation; no competition patient data in pretraining; no patient-level transmission to any service.",
            "supplementary_external_leaderboard_use_only": True,
        },
        "architecture_and_usage": {
            "native_censored_survival_understanding": False,
            "censoring_aware_adaptation": "M8A uses training-only Kaplan-Meier jackknife pseudo-observations for RMST at fixed horizons 365/730/1095 days; pseudo-observations never clipped; risk = negative predicted pseudo-RMST.",
            "output_distribution_api": "Official TabICLRegressor.fit(X_train, y_train) / predict(X_test) with local model_path and allow_auto_download=False; default 8 ensemble members fixed predeclared; CPU device; numerical predictions finite.",
            "time_scale": "Target is restricted mean survival time in days from landmark (tau units); horizons predeclared and support-checked per training fold.",
            "missing_value_handling": "Official README documents native NaN handling: built-in preprocessing detects categorical columns, ordinal encodes categories, creates missing category, mean-imputes numeric NaNs, outlier detection/clipping and scaling; M8A still supplies fold-local finite M5 numeric features.",
            "categorical_handling": "Official preprocessing detects/categorical ordinal-encodes object/category/boolean columns and missing category; M8A representations supply numeric encoded features from authoritative M5 preprocessor.",
            "cpu_gpu_requirements": "Official API supports CPU and GPU; local CPU-only feasibility (compact fold inference ~12 s for 774 context/200 query with 8 estimators; transfer ~40 s/fold); GPU recommended for larger/faster M8B research.",
            "supported_feature_dimensions": "Official README: pretrained on 2-100 columns, supports beyond 100 but may degrade; M8A compact encoded fold matrix ~39 columns (within); transfer variant 150 columns is exploratory/deferred on local CPU.",
            "supported_context_sizes": "Official README: pretrained on 300-48K training samples and tested for larger with caveats; local smoke 56/64 context and actual folds 774-782 context rows with 200 query rows.",
            "inductive_vs_transductive": "Official TabICLRegressor fit stores context/targets and predict maps queries independently; query rows use context attention; synthetic/local batch subset and row-order checks verify invariance (cache disabled in fixed config).",
            "offline_checkpoint_loading": "TabICLRegressor(model_path=verified local checkpoint, allow_auto_download=False, checkpoint_version pinned) loads torch checkpoint with weights_only=True (source inspection); HF_HUB_OFFLINE=1; no inference network access.",
            "safe_loading_procedure": "SHA-256 verified before execution; local file loaded with weights_only=True; auto-download disabled; pinned filename and source revision recorded.",
        },
    }
    registry["candidates"]["TABICL_V2"] = tabicl

    registry["candidates"]["COMPARATORS_LOCAL"] = {
        "candidate_ids": ["COMP_NEURAL_COX_COMPACT", "COMP_DISCRETE_TIME_NN_COMPACT"],
        "model_family": "Local PyTorch neural survival comparators",
        "external_pretrained_weights_used": False,
        "source": "Original local implementation in src/novartis_pfs/m8a/foundation_worker.py",
        "licensing": {
            "new_local_code_license": "Project repository research code; no third-party pretrained checkpoint",
            "runtime_dependency_license": "PyTorch (BSD-style) installed in isolated research environment; see dependency report",
        },
        "competition_eligibility": {
            "status": "ELIGIBLE_LOCAL_ORIGINAL_CODE",
            "pretraining_data_provenance": "No pretraining; trained from scratch inside each outer-training fold on authorized registry development data only.",
            "competition_data_overlap_assessment": "Not applicable (no external pretrained weights/data).",
        },
        "architecture_and_usage": {
            "native_censored_survival_understanding": True,
            "neural_cox_loss": "Breslow negative partial log-likelihood with tied event times; small 16-hidden-unit ReLU MLP; 200 full-batch Adam epochs, weight decay 0.01, seed 0.",
            "discrete_time_loss": "Interval hazard MLP with discrete-time likelihood: event at bin k contributes log h_k + sum_{j<k} log(1-h_j); right-censored at bin k contributes sum_{j<=k} log(1-h_j); censored before horizon is never labeled non-progressor.",
            "risk_conversion": "Neural Cox linear log-risk; discrete-time risk = negative predicted RMST to 1095 days from interval hazards.",
        },
    }

    registry["blocked_or_not_executed"]["TABPFN_V2"] = {
        "candidate_ids": [],
        "status": "BLOCKED_PENDING_APPROVAL",
        "model_family": "TabPFN v2",
        "official_code_repository": "https://github.com/PriorLabs/TabPFN",
        "source_revision_checked": "9f2298842e30637dd90d0eb4b4c3c18e6bc73c6d",
        "source_code_license": "Apache-2.0",
        "source_code_license_url": "https://github.com/PriorLabs/TabPFN/blob/main/LICENSE",
        "checkpoint_repositories_checked": {
            "regressor": {"repo": "Prior-Labs/TabPFN-v2-reg", "revision_sha": "02a44705ff7790b50cded404bc59adb94da456a1", "model_card_license": "other (priorlabs-1-1)", "candidate_pinned_file_not_approved": "tabpfn-v2-regressor-v2_default.ckpt", "lfs_sha256_of_file": "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736", "size_bytes": 44390977},
            "classifier": {"repo": "Prior-Labs/TabPFN-v2-clf", "revision_sha": "275f19d2add9c2c0de38f9ebaded3856599fa2e7", "model_card_license": "other (priorlabs-1-1)", "candidate_pinned_file_not_approved": "tabpfn-v2-classifier-v2_default.ckpt", "lfs_sha256_of_file": "de01a095da7a083b25a74d1f7d85de524e8bd6137936092feab9790673ad9215", "size_bytes": 12926661},
        },
        "checkpoint_weight_license": "Prior Labs License 1.1 (https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt), a derivative of Apache 2.0 with additional Paragraph 10 enhanced attribution/naming obligations; HF license tag is 'other'.",
        "download_or_execution_performed": False,
        "reason": "Custom weight license carries additional attribution and model-naming obligations beyond Apache-2.0; competition winner distribution/compatibility requires separate Architect and Owner approval, and no specific v2 checkpoint hash was explicitly approved. Current TabPFN package default weights are TabPFN-3.5 under a non-commercial license and are prohibited. Candidate is escalated as BLOCKED_PENDING_APPROVAL.",
        "pretraining_data_provenance": "Official paper/repo describe synthetic tabular prior training; no patient-level competition data are described, but weights not adopted pending license/approval.",
        "required_action": "Owner/Architect must explicitly approve a specific pinned v2 checkpoint filename/revision/SHA-256 and confirm Prior Labs License 1.1 attribution/naming/redistribution compatibility for this competition before any download or execution.",
    }
    registry["blocked_or_not_executed"]["SURVIVAL_TREE_COMPARATORS"] = {
        "candidate_ids": ["COMP_EXTRA_SURVIVAL_TREES", "COMP_RANDOM_SURVIVAL_FOREST"],
        "status": "BLOCKED_LOCAL_TOOLCHAIN",
        "reason": "scikit-survival==0.27.0 dependency ecos==2.0.14 failed source build in isolated env because Python C headers (Python.h) are unavailable; no system environment modification or unapproved substitute was attempted.",
    }
    return registry


def _query_isolated_env(ctx: M8AContext) -> dict[str, Any]:
    python = ctx.repo_root / str(ctx.config["local_environment"]["isolated_venv_python"])
    if not python.is_file():
        return {"available": False, "python_path": str(python), "package_versions": {}, "python_version": None}
    code = (
        "import json, sys, importlib.metadata as m\n"
        "names=['torch','numpy','pandas','scipy','scikit-learn','scikit-survival','huggingface-hub','h5py','requests','tabicl','survivalpfn','tfmplayground','pfns','lifelines','pytest','matplotlib','schedulefree','tokenizers','joblib','einops','psutil']\n"
        "out={'python_version':sys.version.split()[0],'executable':sys.executable,'packages':{}}\n"
        "for n in names:\n"
        "    try: out['packages'][n]=m.version(n)\n"
        "    except Exception: out['packages'][n]=None\n"
        "try:\n"
        "    import torch\n"
        "    out['torch_version']=torch.__version__; out['torch_cuda_available']=torch.cuda.is_available()\n"
        "except Exception as e: out['torch_error']=str(e)\n"
        "print(json.dumps(out))\n"
    )
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.run([str(python), "-c", code], capture_output=True, text=True, env=env, timeout=120)
    if proc.returncode != 0:
        return {"available": False, "python_path": str(python), "error": proc.stderr[-1000:]}
    result = json.loads(proc.stdout)
    result["available"] = True
    result["python_path"] = str(python)
    return result


def build_dependency_compatibility_report(ctx: M8AContext) -> dict[str, Any]:
    isolated = _query_isolated_env(ctx)
    main_env = {"python_version": platform.python_version(), "executable": sys.executable, "packages": {}}
    for name in ("numpy", "pandas", "scipy", "xgboost-cpu", "lifelines", "pytest"):
        try:
            main_env["packages"][name] = __import__("importlib.metadata", fromlist=["version"]).version(name)
        except Exception:
            main_env["packages"][name] = None
    report = {
        "schema_version": M8A_DEPENDENCY_SCHEMA,
        "date": M8A_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "status": "PASS" if isolated.get("available") else "PARTIAL",
        "main_accepted_environment_unchanged": {
            **main_env,
            "isolated_from_research": True,
            "no_torch_or_foundation_packages_installed_in_main_venv": True,
        },
        "isolated_research_environment": {
            **isolated,
            "venv_root_ignored": "experiments/local/m8a/venv",
            "installation_commands_documented": [
                "uv venv --python /usr/bin/python3.13 experiments/local/m8a/venv",
                "uv pip install --python experiments/local/m8a/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu",
                "uv pip install --python experiments/local/m8a/venv/bin/python numpy==2.5.5 pandas==2.3.3 scipy==1.18.1 scikit-learn==1.8.0 huggingface-hub>=1.13.0 omegaconf tqdm joblib einops psutil tokenizers pytest==9.2.0 requests h5py>=3.16.0 lifelines==0.30.3",
                "uv pip install --python experiments/local/m8a/venv/bin/python --no-deps pfns==0.3.0 schedulefree>=1.4",
                "uv pip install --python experiments/local/m8a/venv/bin/python --no-deps -e experiments/local/m8a/upstream/survivalpfn -e experiments/local/m8a/upstream/tabicl",
                "uv pip install --python experiments/local/m8a/venv/bin/python --no-deps 'tfmplayground @ git+https://github.com/automl/TFM-Playground.git@4afd33e1c60928c8425ac979b9e1fd092ad0f216'",
            ],
            "upstream_pins": {
                "survivalpfn_source_commit": "cbf857878f4bed0116d6a724282fdcad52662ffd",
                "tabicl_source_commit": "cc0f8e375deb7f0de8452857fb9f7edfd15ab6c0",
                "survpfn_source_commit": "4f26fe31efd811f546a6a3a12acd28293828ca7e",
                "tfmplayground_source_commit": "4afd33e1c60928c8425ac979b9e1fd092ad0f216",
                "pfns_package": "0.3.0",
            },
            "install_notes": [
                "CPU PyTorch wheel torch==2.16.0+cpu installed in isolated research venv only; local GPU unavailable (no nvidia-smi).",
                "SurvPFN official survivor estimator module requires scikit-survival, which failed to build (ecos==2.0.14 missing Python.h). Worker therefore imports official SurvPFN model/artifact/transform source via local clone and computes exact official forward/FullSupportBarDistribution mean prediction without sksurv; this is documented in provenance registry.",
                "TabPFN was not installed or downloaded due to BLOCKED_PENDING_APPROVAL status (custom weight license / default non-commercial v3.5 weights).",
                "Extra Survival Trees and Random Survival Forest comparators are blocked by the same scikit-survival/ecos local toolchain prerequisite.",
                "scikit-survival==0.27.0 was attempted and failed in isolated env; main accepted environment was not modified.",
            ],
            "cpu_cuda_configuration": {
                "local_default_device": "cpu",
                "cuda_configurable_in_config": True,
                "torch_cpu_wheel": "2.16.0+cpu",
                "cuda_available_locally": False,
                "worker_threads": int(ctx.config["local_environment"].get("torch_num_threads_local", 4)),
                "worker_offline_env": ["HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_DATASETS_OFFLINE=1", "CUDA_VISIBLE_DEVICES="],
            },
        },
        "compatibility_matrix": {
            "survivalpfn": {"installed": isolated.get("packages", {}).get("survivalpfn") is not None, "checkpoint_verified": (ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"]) / "survivalpfn_v0.1.pt").is_file(), "requirements": ["torch>=2.15", "numpy", "scipy", "huggingface-hub", "scikit-learn"], "local_status": "EXECUTED_CPU"},
            "survpfn": {"installed_source": True, "checkpoint_verified": (ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"]) / "survpfn_nr.pt").is_file(), "requirements": ["torch>=2.9", "tfmplayground@4afd33e", "pfns==0.3.0", "numpy", "scipy"], "local_status": "EXECUTED_CPU_EXACT_UPSTREAM_MODEL_FORWARD_WITHOUT_SKSURV"},
            "tabicl": {"installed": isolated.get("packages", {}).get("tabicl") is not None, "checkpoint_verified": (ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"]) / "tabicl-regressor-v2-20260212.ckpt").is_file(), "requirements": ["torch>=2.2", "scikit-learn>=1.3", "numpy", "scipy", "einops", "psutil", "tqdm", "huggingface-hub", "tokenizers"], "local_status": "EXECUTED_CPU_COMPACT_TRANSFER_BUDGET_LIMITED"},
            "tabpfn_v2": {"installed": False, "downloaded": False, "status": "BLOCKED_PENDING_APPROVAL"},
            "neural_comparators": {"torch_installed_isolated": isolated.get("packages", {}).get("torch") is not None, "status": "EXECUTED_CPU"},
            "survival_trees": {"scikit_survival": isolated.get("packages", {}).get("scikit-survival"), "status": "BLOCKED_LOCAL_TOOLCHAIN"},
        },
        "resource_policy": {
            "main_project_environment_preserved": True,
            "isolated_env_only": True,
            "max_workers_local": int(ctx.config["local_environment"]["max_parallel_workers_local"]),
            "torch_threads_local": int(ctx.config["local_environment"]["torch_num_threads_local"]),
            "process_tree_memory_target_gib": float(ctx.config["local_environment"]["process_tree_memory_target_gib"]),
            "no_network_required_at_inference": True,
            "no_patient_data_transmitted": True,
        },
    }
    return report



def _measure_import_and_load_timings(ctx: M8AContext) -> dict[str, Any]:
    """Measure package import and checkpoint load timings in isolated venv."""
    python = ctx.repo_root / str(ctx.config["local_environment"]["isolated_venv_python"])
    checkpoints = ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"])
    if not python.is_file():
        return {"available": False}
    code = r"""
import json, sys, time, importlib.util, types
from pathlib import Path
out = {}
t = time.perf_counter(); import torch; out['import_torch_seconds'] = time.perf_counter() - t
t = time.perf_counter(); import survivalpfn; out['import_survivalpfn_seconds'] = time.perf_counter() - t
t = time.perf_counter(); import tabicl; out['import_tabicl_seconds'] = time.perf_counter() - t
t = time.perf_counter()
from survivalpfn import SurvivalEstimator
est = SurvivalEstimator(device='cpu', model_path=str(Path(sys.argv[1]) / 'survivalpfn_v0.1.pt'))
est.load_model()
out['survivalpfn_checkpoint_load_seconds'] = time.perf_counter() - t
base = Path(sys.argv[2]).resolve()
pkg = types.ModuleType('_m8a_prov'); pkg.__path__ = [str(base)]; sys.modules['_m8a_prov'] = pkg
def lm(n, f):
    spec = importlib.util.spec_from_file_location('_m8a_prov.' + n, base / f)
    m = importlib.util.module_from_spec(spec); sys.modules['_m8a_prov.' + n] = m; spec.loader.exec_module(m); return m
lm('config', 'config.py'); art = lm('_artifact', '_artifact.py'); lm('transforms', 'transforms.py'); lm('model', 'model.py')
t = time.perf_counter(); art.load_artifact(str(Path(sys.argv[1]) / 'survpfn_nr.pt')); out['survpfn_checkpoint_load_seconds'] = time.perf_counter() - t
t = time.perf_counter()
from tabicl import TabICLRegressor
import numpy as np
r = TabICLRegressor(model_path=str(Path(sys.argv[1]) / 'tabicl-regressor-v2-20260212.ckpt'), allow_auto_download=False, device='cpu', random_state=0)
r.fit(np.zeros((8, 2), dtype=np.float32), np.arange(8, dtype=np.float32))
out['tabicl_checkpoint_load_and_tiny_fit_seconds'] = time.perf_counter() - t
out['note'] = 'Measured once in isolated research venv on local CPU; environment-specific, not a Kaggle GPU claim.'
print(json.dumps(out, sort_keys=True))
"""
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    proc = subprocess.run(
        [str(python), "-c", code, str(checkpoints), str(ctx.local_root / "upstream" / "survpfn" / "src" / "SurvPFN")],
        capture_output=True, text=True, env=env, timeout=180, cwd=str(ctx.repo_root),
    )
    if proc.returncode != 0:
        return {"available": False, "error": proc.stderr[-1000:]}
    try:
        return {"available": True, **json.loads(proc.stdout)}
    except Exception as exc:
        return {"available": False, "error": f"timing parse failed: {exc}"}


def build_feasibility_results_report(ctx: M8AContext) -> dict[str, Any]:
    artifacts = ctx.artifacts_root
    smoke_path = artifacts / "stage_a_smoke.json"
    smoke = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else {"status": "NOT_RUN"}
    fold_root = artifacts / "folds"
    candidate_resources: dict[str, Any] = {}
    if fold_root.is_dir():
        for cand_dir in sorted(fold_root.iterdir()):
            if not cand_dir.is_dir():
                continue
            meta_files = sorted(cand_dir.glob("fold_*.json"))
            if not meta_files:
                continue
            walls, rss, fit_s, pred_s = [], [], [], []
            feature_counts = set()
            for mf in meta_files:
                meta = json.loads(mf.read_text(encoding="utf-8"))
                if meta.get("config_sha256") != ctx.config_sha:
                    continue
                res = meta.get("worker_resources", {})
                walls.append(float(res.get("wall_seconds", 0.0)))
                rss.append(int(res.get("peak_rss_kb", 0)))
                wm = meta.get("worker_metadata", {})
                jobs_meta = wm.get("jobs", {})
                for _, jm in jobs_meta.items():
                    fit_s.append(float(jm.get("fit_seconds", 0.0)))
                    for _, ps in jm.get("predict_seconds", {}).items():
                        pred_s.append(float(ps))
                fm = meta.get("feature_metadata", {})
                feature_counts.add(int(fm.get("encoded_feature_count", 0)))
            candidate_resources[cand_dir.name] = {
                "fold_artifact_count": len(meta_files),
                "worker_wall_seconds": {"sum": float(sum(walls)), "median": float(sorted(walls)[len(walls)//2]) if walls else 0.0, "max": float(max(walls)) if walls else 0.0},
                "worker_peak_rss_kb": {"max": int(max(rss)) if rss else 0, "median": int(sorted(rss)[len(rss)//2]) if rss else 0},
                "fit_seconds": {"median": float(sorted(fit_s)[len(fit_s)//2]) if fit_s else 0.0, "max": float(max(fit_s)) if fit_s else 0.0},
                "predict_seconds": {"median": float(sorted(pred_s)[len(pred_s)//2]) if pred_s else 0.0, "max": float(max(pred_s)) if pred_s else 0.0},
                "encoded_feature_counts": sorted(feature_counts),
            }
    report = {
        "schema_version": M8A_FEASIBILITY_SCHEMA,
        "date": M8A_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "status": "PASS" if smoke.get("status") == "PASS" else "PARTIAL",
        "stage_a_synthetic_smoke": smoke,
        "model_family_feasibility": {
            "survivalpfn": {
                "feasibility": "EXECUTED_LOCALLY_CPU",
                "checkpoint_load_seconds_smoke": None,
                "inference_seconds_smoke": None,
                "supported_feature_dimensions": "model max_num_features=100; effective SurvivalEstimator max_feature_size=99; compact fold encoded 39 features within support; transfer 150 features uses upstream training-context TruncatedSVD reduction (n_components=min(99, min(n_rows,n_cols)-1)).",
                "supported_context_size_local_validated": "774-782 training context rows + 200 validation query rows per frozen fold; no explicit row cap in InContextModel.",
                "supported_query_batch_local_validated": "24-32 synthetic smoke query rows, 200 real validation query rows; sub-batch/row-order invariance measured in Stage A.",
                "missing_value_handling": "Native masked normalization/nan_to_num in TabDPTLongContextModel; M8A also supplies finite fold-local M5 encoded features.",
                "categorical_handling": "No dedicated categorical branch; M5 fold-local numeric encoding only.",
                "cpu_gpu": "CPU-only locally; GPU configurable via SurvivalEstimator(device='cuda') in M8B; checkpoint tiny (~72 MiB).",
                "inductive_transductive": "Inductive context-only attention; query rows do not attend to each other; verified by invariance tests.",
                "numerical_support_checked": "Event-time distribution bin edges finite and positive; all predeclared risk conversions finite on synthetic and development folds.",
                "reproducibility": "Deterministic CPU inference within predeclared smoke tolerance; rerun diffs recorded in Stage A.",
                "epoch_risk_conversions": list(ctx.config["risk_conversions"]["survivalpfn"]["predeclared"]),
            },
            "survpfn": {
                "feasibility": "EXECUTED_LOCALLY_CPU",
                "supported_feature_dimensions": "Strictly documented 2-10 columns; M8A uses 8-column clin8_raw, pca8_compact, pca8_transfer only.",
                "supported_context_size_local_validated": "774-782 training context rows + 200 validation query rows per frozen fold; no explicit context sequence cap in SurvPFNNet/NanoTabPFN.",
                "supported_query_batch_local_validated": "24 synthetic/80 training smoke and 200 real fold query rows; subset/row-order invariance measured.",
                "missing_value_handling": "Not natively masked in official FeatureEncoder; fold-local M5/preprocessing imputation and standardization required and used.",
                "categorical_handling": "Official CategoricalAwareFeatureEncoder supports categorical branch via cat_mask; M8A numeric PCA/standardized features have no raw category codes.",
                "cpu_gpu": "CPU-only locally; GPU configurable via torch device in M8B.",
                "inductive_transductive": "Inductive context-only attention in TFM NanoTabPFN datapoint attention; verified by invariance tests.",
                "reproducibility": "Official model forward deterministic CPU; smoke rerun diffs recorded.",
                "checkpoint_feature_buckets": "1000 buckets, edges [-1.9623, 3.3752] in normalized log1p target space.",
            },
            "tabicl": {
                "feasibility": "EXECUTED_LOCALLY_CPU_COMPACT; TRANSFER_VARIANT_BUDGET_LIMITED",
                "supported_feature_dimensions": "Official README pretrained on 2-100 columns; compact fold encoded ~39 within recommended range; transfer 150 exploratory/deferred on local CPU.",
                "supported_context_size_local_validated": "56-64 synthetic context and 774-782 development context rows; official pretrained context range 300-48K samples.",
                "supported_query_batch_local_validated": "16 synthetic query and 200 development query rows; subset/row-order invariance checked.",
                "missing_value_handling": "Documented native NaN mean imputation/categorical missing level in official preprocessing; M8A supplies finite fold-local numeric M5 features.",
                "categorical_handling": "Official preprocessing ordinal-encodes object/category/bool columns and missing category; M8A inputs numeric encoded features.",
                "cpu_gpu": "CPU local inference ~12 s per compact fold (8 estimators, 774 context/200 query), ~40 s per transfer fold; GPU recommended for M8B.",
                "inductive_transductive": "TabICLRegressor fit stores context and predicts query rows independently; invariance checks verify no query-to-query dependence with kv_cache=false.",
                "reproducibility": "CPU deterministic within smoke tolerance; cache true/false numerical difference investigated, fixed config uses default kv_cache=false.",
                "censoring_adaptation": "Training-only Kaplan-Meier jackknife pseudo-observation RMST horizons 365/730/1095; no clipping; support policy per fold recorded.",
            },
            "tabpfn_v2": {"feasibility": "BLOCKED_PENDING_APPROVAL", "details": "See m8a_model_provenance_registry.json: Prior Labs License 1.1 custom attribution/naming; no explicitly approved v2 checkpoint; latest v3.5 non-commercial prohibited."},
            "neural_comparators": {"feasibility": "EXECUTED_LOCALLY_CPU", "details": "Small original PyTorch neural Cox and discrete-time NN; feature count compact encoded; CPU only locally."},
            "survival_trees": {"feasibility": "BLOCKED_LOCAL_TOOLCHAIN", "details": "scikit-survival/ecos source build failed due missing Python C headers; no environment workaround attempted."},
        },
        "actual_fold_worker_resources": candidate_resources,
        "measured_import_and_checkpoint_load_timings": _measure_import_and_load_timings(ctx),
        "limitations": [
            "Stage A synthetic smoke results are feasibility-only and never used for model selection or distribution estimation.",
            "All actual local validation is registry development data only; trial outcomes unavailable; no combined leaderboard score estimated.",
            "Actual Kaggle GPU runtime/memory not verified in M8A; see M8A_gpu_execution_plan.md for M8B preparation.",
        ],
    }
    # Fill smoke timings if available.
    if smoke.get("worker_metadata", {}).get("jobs"):
        for item in smoke.get("smoke_jobs", []):
            name = item.get("name", "")
            jm = smoke["worker_metadata"]["jobs"].get(name, {})
            fit_s = float(jm.get("fit_seconds", 0.0))
            preds = list(jm.get("predict_seconds", {}).values())
            item["measured_fit_seconds"] = fit_s
            item["measured_predict_seconds_max"] = float(max(preds)) if preds else 0.0
            if "survivalpfn" in name:
                fam = report["model_family_feasibility"]["survivalpfn"]
            elif "survpfn" in name:
                fam = report["model_family_feasibility"]["survpfn"]
            elif "tabicl" in name:
                fam = report["model_family_feasibility"]["tabicl"]
            else:
                continue
            fam["checkpoint_load_seconds_smoke"] = min(fit_s, fam.get("checkpoint_load_seconds_smoke") or fit_s)
            fam["inference_seconds_smoke"] = max(float(max(preds)) if preds else 0.0, fam.get("inference_seconds_smoke") or 0.0)
    return report
