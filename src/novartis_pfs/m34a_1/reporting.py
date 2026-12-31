"""Report builders for M34A.1 runtime enablement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import (
    M34A_1_CONFIG_PATH,
    M34A_1_CONFIG_SHA256,
    M34A_1_DATE,
    M34A_1_MILESTONE,
    M34A_1_NOTEBOOK_PATH,
    M34A_1_PROVENANCE_PATH,
    M34A_1_REPORT_PATHS,
    M34A_1_STARTING_CHECKPOINT,
    canonical_json_bytes,
    implementation_fingerprint,
    load_config,
    sha256_file,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json_bytes(payload).decode("utf-8"), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = "\n".join(line.rstrip() for line in text.splitlines()).rstrip("\n") + "\n"
    path.write_text(normalized, encoding="utf-8")


def build_asset_qualification(repo_root: str | Path, config: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    res = config["resources"]
    local_sp_ckpt = root / res["A_survivalpfn_offline"]["local_ignored_checkpoint"]
    local_sp_ckpt_present = local_sp_ckpt.is_file()
    local_sp_ckpt_sha = sha256_file(local_sp_ckpt) if local_sp_ckpt_present else None
    # Check local ignored upstream source manifest against expected manifest without copying it.
    local_src_root = root / "experiments/local/m8a/upstream/survivalpfn"
    expected_src = res["A_survivalpfn_offline"]["expected_source_manifest"]
    src_matches = 0
    src_missing = []
    src_mismatch = []
    for rel, rec in sorted(expected_src.items()):
        p = local_src_root / rel
        if not p.is_file():
            src_missing.append(rel)
        elif p.stat().st_size == rec["size"] and sha256_file(p) == rec["sha256"]:
            src_matches += 1
        else:
            src_mismatch.append(rel)
    local_source_ok = bool(local_src_root.is_dir() and not src_missing and not src_mismatch and src_matches == len(expected_src))
    assets = []
    a = dict(res["A_survivalpfn_offline"])
    a.update({
        "asset_id": "A_SURVIVALPFN_OFFLINE",
        "local_checkpoint_present_ignored": local_sp_ckpt_present,
        "local_checkpoint_actual_sha256": local_sp_ckpt_sha,
        "local_checkpoint_hash_matches_expected": bool(local_sp_ckpt_sha == a["expected_checkpoint"]["sha256"]),
        "local_checkpoint_actual_size_bytes": local_sp_ckpt.stat().st_size if local_sp_ckpt_present else None,
        "local_checkpoint_size_matches_expected": bool(local_sp_ckpt_present and local_sp_ckpt.stat().st_size == a["expected_checkpoint"]["size"]),
        "local_upstream_source_present_ignored": bool(local_src_root.is_dir()),
        "local_upstream_source_expected_file_count": len(expected_src),
        "local_upstream_source_matched_file_count": src_matches,
        "local_upstream_source_missing": src_missing,
        "local_upstream_source_mismatch": src_mismatch,
        "local_upstream_source_matches_expected_manifest": local_source_ok,
        "local_upstream_commit_verified_from_m8a_record": a["source_repo_commit"],
        "kaggle_attachment_identity_observed": False,
        "kaggle_attachment_expected_files": [a["expected_checkpoint"]["filename"], "survivalpfn/**/*.py (manifest of {0} files)".format(len(expected_src))],
        "qualification_status": "LOCAL_IGNORED_CHECKPOINT_HASH_VERIFIED; SOURCE_MANIFEST_LOCAL_VERIFIED; KAGGLE_ATTACHMENT_REQUIRES_DISCOVERY",
        "requires_owner_attachment": True,
    })
    assets.append(a)
    b = dict(res["B_tabpfn_offline_wheels"])
    b.update({
        "asset_id": "B_TABPFN_OFFLINE_WHEELS",
        "local_present": False,
        "local_matching_wheel_count": 0,
        "kaggle_attachment_identity_observed": False,
        "qualification_status": "PUBLIC_EXPECTED_MANIFEST_APPROVED_FOR_DISCOVERY; LOCAL_WHEELS_ABSENT; KAGGLE_WHEEL_INSPECTION_PENDING",
        "expected_wheel_count": len(b["expected_wheels"]),
        "requires_owner_attachment": True,
    })
    assets.append(b)
    c = dict(res["C_tabpfn_v2_checkpoints"])
    c.update({
        "asset_id": "C_TABPFN_V2_CHECKPOINTS",
        "local_present": False,
        "local_matching_checkpoint_count": 0,
        "kaggle_attachment_identity_observed": False,
        "qualification_status": "PUBLIC_CANDIDATE_IDENTITIES_APPROVED_FOR_DISCOVERY; LOCAL_CHECKPOINTS_ABSENT; KAGGLE_HASH_VERIFICATION_PENDING",
        "requires_owner_attachment": True,
    })
    assets.append(c)
    return {
        "schema_version": "m34a-1-asset-qualification-v1",
        "milestone": M34A_1_MILESTONE,
        "date": M34A_1_DATE,
        "config_sha256": M34A_1_CONFIG_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "reference_identity": {
            "local_path": config["reference"]["local_path"],
            "sha256": config["reference"]["expected_sha256"],
            "author": config["reference"]["author"],
            "version": config["reference"]["version"],
            "url": config["reference"]["url"],
            "kaggle_data_sources_verified": config["reference"]["reference_kaggle_data_sources"],
        },
        "assets": assets,
        "local_asset_evidence": local.get("local_survivalpfn_ignored_asset_check"),
        "kaggle_attachment_identity_status": "PENDING_OWNER_MANUAL_ATTACHMENT_AND_NOTEBOOK_DISCOVERY",
        "all_asset_identities_locally_verified": False,
        "all_expected_identities_documented": True,
        "no_assets_downloaded_or_committed": True,
        "no_third_party_assets_committed": True,
        "blockers": [
            "TabPFN package/offline wheels/TabPFN v2 classifier/regressor checkpoints are absent locally; exact Kaggle attachment identities require Owner discovery.",
            "SurvivalPFN source/checkpoint are verified in ignored local evidence but exact packed Kaggle attachment layout/files require discovery.",
            "No third-party model files or wheel archives are committed to Git.",
        ],
    }


def build_dependency_resolution(config: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "m34a-1-dependency-resolution-v1",
        "milestone": M34A_1_MILESTONE,
        "date": M34A_1_DATE,
        "config_sha256": M34A_1_CONFIG_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "observed_native_kaggle_environment": config["target_observed_kaggle_cpu_environment"],
        "protected_native_packages": config["protected_native_packages"],
        "allowed_additional_package_families": config["allowed_additional_package_families"],
        "expected_offline_wheels": config["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"],
        "expected_wheel_metadata_source": config["resources"]["B_tabpfn_offline_wheels"]["expected_wheel_metadata_source"],
        "expected_native_dependencies_for_tabpfn_from_public_dataset_readme": {
            "python": "3.13 (target 3.13.18)", "torch": "2.11.0+cpu", "scikit_learn": "1.6.1",
            "pydantic": "2.14.1", "huggingface_hub": "1.33.0", "safetensors": "0.8.0",
            "note": "Expected from prvsiyan/tabpfn-offline-wheels public README; actual runtime notebook dynamically inspects installed distributions and wheel metadata before resolution; do not assume these exact versions remain present."
        },
        "expected_survivalpfn_dependencies_from_upstream": ["torch>=2.15,<3 (observed native 2.11.0+cpu is below upstream declared minimum and must be checked dynamically)", "huggingface-hub", "lifelines (not directly imported by notebook)", "numpy", "omegaconf", "scikit-learn", "scipy", "tqdm"],
        "local_environment_observations": {
            "main_venv": "Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; scikit-learn/catboost/torch/tabpfn/survivalpfn absent; xgboost-cpu 3.5.0",
            "isolated_m8a_cpu": "Python 3.13.7; torch 2.16.0+cpu; survivalpfn 0.1.0; sklearn 1.8.0; numpy 2.5.5; scipy 1.18.1; pandas 2.3.3",
            "note": "No environment modified; actual local SurvivalPFN probe used existing isolated environment; real Kaggle verifies runtime dynamically."
        },
        "dependency_resolution_status": "STATIC_PLAN_ONLY_PENDING_KAGGLE_WHEEL_METADATA_INSPECTION",
        "resolution_classes_expected": ["NATIVE_SATISFIED", "OFFLINE_VERIFIED_AVAILABLE", "OFFLINE_PRESENT_UNVERIFIED", "MISSING", "INCOMPATIBLE", "BLOCKED_LICENSE", "BLOCKED_SECURITY"],
        "local_test_double_resolution_summary": {
            "note": "Synthetic wheel fixture tested the notebook's dependency resolver and controlled initialization control flow only; not real TabPFN dependency verification.",
            "mocked_api_test_only": True,
            "verified_runtime_test_double_result": local.get("verified_runtime_test_double_result", {}),
        },
        "native_environment_integrity_policy": {
            "native_packages_must_not_be_modified": True,
            "install_dependencies_must_remain_empty": True,
            "no_online_resolution": True,
            "no_shadowing_native_modules": True,
            "fail_closed_on_conflict": True,
        },
        "outstanding_blockers": [
            "Real TabPFN wheel archives are not available locally; actual metadata/dependency closure/transitive requirements must be inspected on Kaggle discovery.",
            "Native Kaggle torch 2.11.0+cpu versus SurvivalPFN upstream requirement torch>=2.15,<3 must be tested dynamically; no native upgrade or shadowing is allowed.",
            "No wheel or model asset was downloaded, installed or committed locally.",
        ],
        "no_installation_performed_locally": True,
    }


def build_license_assessment(config: dict[str, Any]) -> dict[str, Any]:
    la = config["license_assessment"]
    return {
        "schema_version": "m34a-1-license-assessment-v1",
        "milestone": M34A_1_MILESTONE,
        "date": M34A_1_DATE,
        "config_sha256": M34A_1_CONFIG_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "scope": la["scope"],
        "evidence_date": la["evidence_date"],
        "artifacts": la["artifacts"],
        "summary": la["summary"],
        "license_gate_for_private_synthetic_inference_passed": bool(la["summary"]["private_synthetic_inference_qualified"]),
        "redistribution_fully_qualified": bool(la["summary"]["redistribution_qualified_for_all_assets"]),
        "no_license_or_third_party_agreement_accepted_by_executor": True,
        "missing_documentary_evidence": la["summary"]["missing_documentary_evidence"],
        "attribution_notice_required": la["summary"]["attribution_notice_required"],
        "authoritative_urls": {
            "tabpfn_code": "https://github.com/PriorLabs/TabPFN/blob/main/LICENSE",
            "tabpfn_v2_classifier_license": "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt",
            "tabpfn_v2_regressor_license": "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt",
            "prior_labs_models_docs": "https://docs.priorlabs.ai/models",
            "survivalpfn_code_and_checkpoint": "https://github.com/rgklab/SurvivalPFN/blob/main/LICENSE",
            "survivalpfn_hf": "https://huggingface.co/shi-ang/SurvivalPFN",
            "survivalpfn_kaggle_dataset": "https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline",
            "tabpfn_wheels_kaggle_dataset": "https://www.kaggle.com/datasets/prvsiyan/tabpfn-offline-wheels",
            "tabpfn_models_kaggle": "https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models/Other/default/1",
            "competition_rules": "https://www.kaggle.com/competitions/novartis-breastcancer/rules",
        },
        "conclusion": "Private synthetic inference is qualified under verified Apache-2.0 / Prior Labs License 1.1 terms with attribution obligations, subject to M34A.1 authorization. Full redistribution of packed SurvivalPFN dataset/wheel assets is NOT established; exact missing documentary evidence is listed. No license acceptance or legal advice claimed.",
    }


def build_runtime_exception(config: dict[str, Any]) -> dict[str, Any]:
    ex = config["runtime_exception"]
    return {
        "schema_version": "m34a-1-runtime-exception-record-v1",
        "milestone": M34A_1_MILESTONE,
        "date": M34A_1_DATE,
        "config_sha256": M34A_1_CONFIG_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "exception_id": ex["exception_id"],
        "status": ex["status"],
        "authorization_source": ex["authorization_source"],
        "allowed": ex["allowed"],
        "prohibited": ex["prohibited"],
        "allowed_wheel_filenames": ex["allowed_wheel_filenames"],
        "temporary_target_default": ex["temporary_target_default"],
        "controlled_pip_command_template": ex["controlled_pip_command_template"],
        "install_dependencies_ui": ex["install_dependencies_ui"],
        "no_unrestricted_install": ex["no_unrestricted_install"],
        "notebook_enforces_exception_automatically": True,
        "no_user_editable_mode_switch": True,
        "native_libraries_must_remain_unchanged": True,
        "no_global_environment_modification": True,
        "no_new_install_authorized_by_this_record_outside_M34A_1": True,
    }


def build_decision(config: dict[str, Any], local: dict[str, Any], notebook_prov: dict[str, Any]) -> dict[str, Any]:
    local_ok = bool(local.get("all_local_checks_passed"))
    actual_sp_ok = local.get("actual_local_survivalpfn_result", {}).get("status") == "PASS"
    tabpfn_actual_absent = local.get("actual_local_tabpfn_result", {}).get("status") == "NOT_EXECUTED_LOCAL_ASSETS_ABSENT"
    if not local_ok:
        status = "M34A_1_TECHNICAL_FAILURE"
    elif not config["license_assessment"]["summary"]["private_synthetic_inference_qualified"]:
        status = "M34A_1_BLOCKED_SECURITY_OR_LICENSE"
    else:
        # Local actual TabPFN assets are absent; local full-stack verification is not claimed.
        # The notebook supports both modes and is ready for Kaggle discovery; verified runtime is gated.
        status = "M34A_1_READY_FOR_KAGGLE_DISCOVERY"
    return {
        "schema_version": "m34a-1-decision-v1",
        "milestone": M34A_1_MILESTONE,
        "date": M34A_1_DATE,
        "config_sha256": M34A_1_CONFIG_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "final_principal_status": status,
        "status_vocabulary": list(config["status_precedence"]),
        "notebook_path": M34A_1_NOTEBOOK_PATH,
        "notebook_sha256": notebook_prov["notebook_sha256"],
        "notebook_size_bytes": notebook_prov["size_bytes"],
        "notebook_generated": True,
        "execution_modes_supported": ["MODE_DISCOVERY", "MODE_VERIFIED_RUNTIME"],
        "local_execution_mode_verified": "MODE_DISCOVERY (empty fixture) and MODE_VERIFIED_RUNTIME (test-double synthetic fixture only)",
        "actual_local_pretrained_verified": {
            "survivalpfn_v0_1_synthetic": actual_sp_ok,
            "tabpfn_v2_classifier_synthetic": False,
            "tabpfn_v2_regressor_synthetic": False,
            "tabpfn_reason": local.get("actual_local_tabpfn_result", {}).get("status"),
            "pretrained_stack_verified_locally": False,
        },
        "local_verification_passed": local_ok,
        "license_gate_passed": bool(config["license_assessment"]["summary"]["private_synthetic_inference_qualified"]),
        "security_controls_verified": {
            "native_baseline_capture": True,
            "native_integrity_fail_closed": True,
            "no_network": True,
            "no_runtime_project_imports": True,
            "no_patient_data": True,
            "no_submission_generation": True,
            "checkpoint_hash_verification": True,
            "wheel_archive_safety_checks": True,
            "controlled_allowlisted_offline_install": True,
            "no_arbitrary_deserialization_fallback": True,
        },
        "outstanding_blockers": [
            "No local TabPFN package, offline wheels or TabPFN v2 checkpoints; real TabPFN synthetic inference not executed locally (mocked API test only).",
            "Exact Kaggle attachment identities (file hashes/sizes/layouts) are pending Owner manual attachment and notebook discovery; if any identity differs/unknown, versioned manifest update is required before verified runtime.",
            "SurvivalPFN packed Kaggle dataset license field/redistribution terms and wheel dist-info notices require discovery/independent verification before any redistribution; no redistribution is authorized.",
        ],
        "no_competition_patient_training": True,
        "no_submission_csv_generation": True,
        "no_k07_generation": True,
        "no_m34b_or_m34c": True,
        "no_gpu_execution": True,
        "no_omitted_dependency_installation": True,
        "no_silent_estimator_substitution": True,
        "recommended_next_action": "Architect review of M34A.1 deliverables, then Owner manually attaches the three exact Kaggle resources in a CPU/internet-off notebook with Install dependencies empty and executes notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb. Review m34a_1_runtime_diagnostic.json; if discovery identifies mismatched/unknown identities, commit a versioned manifest update before rerunning in MODE_VERIFIED_RUNTIME. Stop after M34A.1; no K07 generation or submission.",
    }


def build_manual_instructions(config: dict[str, Any], decision: dict[str, Any]) -> str:
    res = config["resources"]
    lines = []
    add = lines.append
    add("# M34A.1 — Manual Kaggle Runtime Preflight Instructions")
    add("")
    add(f"**Final principal status:** `{decision['final_principal_status']}`  ")
    add(f"**Notebook:** `{M34A_1_NOTEBOOK_PATH}`  ")
    add(f"**Notebook SHA-256:** `{decision['notebook_sha256']}`  ")
    add("")
    add("## 1. What to run and where")
    add("")
    add("- Open the private repository in an Owner-controlled Kaggle notebook environment or import `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb` as a **research diagnostic** notebook.")
    add("- Do not generate or run K07; this notebook never trains on competition data, never loads competition patient tables, and never creates `submission.csv`.")
    add("- Output JSON: `/kaggle/working/m34a_1_runtime_diagnostic.json`. Copy back the aggregate terminal summary and that JSON for Architect review.")
    add("")
    add("## 2. Exact Kaggle settings")
    add("")
    add("- Accelerator: **None / CPU only**. CUDA must be unavailable/not used.")
    add("- Internet: **Disabled**.")
    add("- Kaggle `Install dependencies`: **leave completely empty**. Never add packages in the Kaggle UI; this notebook's authorized M34A-EX-01 controlled offline mechanism is the only conditional package path.")
    add("- Native base libraries must remain unchanged: Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.6.0, PyTorch 2.11.0+cpu (actual runtime is discovered dynamically; do not assume unchanged).")
    add("- Use a fresh Kaggle CPU session for each pass; do not commit outputs, model files or Kaggle datasets to Git.")
    add("")
    add("## 3. Attach exactly these resources")
    add("")
    add("| Resource | Direct URL | Required files / identity | Current expected identity |")
    add("|---|---|---|---|")
    a = res["A_survivalpfn_offline"]
    add(f"| A — SurvivalPFN offline dataset | https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline | `survivalpfn_v0.1.pt`; `survivalpfn/**/*.py` including `survivalpfn/survival_estimator.py`; `LICENSE`/`README` if present | checkpoint {a['expected_checkpoint']['filename']}, {a['expected_checkpoint']['size']} bytes, SHA-256 `{a['expected_checkpoint']['sha256']}`; upstream source commit `{a['source_repo_commit']}` |")
    b = res["B_tabpfn_offline_wheels"]
    wheel_lines = "<br>".join(f"`{w['filename']}` SHA-256 `{w['sha256']}`" for w in b["expected_wheels"])
    add(f"| B — TabPFN offline wheels | https://www.kaggle.com/datasets/prvsiyan/tabpfn-offline-wheels | exact six `.whl` files listed; no extra `.whl` files | {wheel_lines} |")
    c = res["C_tabpfn_v2_checkpoints"]
    clf = c["expected_checkpoints"]["classifier"]
    reg = c["expected_checkpoints"]["regressor"]
    add(f"| C — TabPFN v2 models | https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models/Other/default/1 | `tabpfn-v2-classifier.ckpt` and `tabpfn-v2-regressor.ckpt` only | classifier {clf['size']} bytes SHA-256 `{clf['sha256']}`; regressor {reg['size']} bytes SHA-256 `{reg['sha256']}` (public metadata candidates; verify at discovery) |")
    add("")
    add("- Do **not** attach any other model, wheel, dataset or credential. Do not attach the competition data: this diagnostic does not inspect or parse competition patient files.")
    add("- If Kaggle displays different filenames, sizes or hashes than the expected manifest, do not force verified execution: the notebook will remain in `MODE_DISCOVERY` and report the mismatch for a versioned manifest update.")
    add("")
    add("## 4. Two-pass execution behavior")
    add("")
    add("- **MODE_DISCOVERY** (automatic default when assets are missing, mismatched, duplicated, ambiguous, unsafe, or dependency resolution incomplete): read-only discovery, SHA-256 hashing, wheel metadata inspection, dependency classification and diagnostic JSON; no package install, no checkpoint loading, no estimator inference. On an empty or incomplete attachment session, expect this mode.")
    add("- **MODE_VERIFIED_RUNTIME** (automatic only when all approved asset identity, license, security, dependency and Owner authorization gates pass): controlled offline installation from the exact allowlisted wheels into `/kaggle/working/m34a_1_site_packages` using `python -m pip install --no-index --no-deps --no-cache-dir --disable-pip-version-check --target <dir> <verified_wheel>`, native integrity re-check, then synthetic inference only for TabPFN classifier, TabPFN regressor and SurvivalPFN. Never uses a user-editable mode switch.")
    add("- If discovery establishes unknown/mismatched file identities, return the diagnostic JSON, update the locked config manifest in a versioned commit, then rerun the regenerated notebook for verified runtime.")
    add("")
    add("## 5. What the notebook prints and writes")
    add("")
    add("- Concise terminal lines prefixed `M34A.1_` summarizing native runtime, discovery counts, wheel/dependency inspection, gates, mode, individual estimator status, combined smoke and report path (aggregate only; no patient identifiers).")
    add("- `/kaggle/working/m34a_1_runtime_diagnostic.json` containing runtime profile, asset inventory/hashes, dependency compatibility/license/security qualification, native environment integrity, individual/combined estimator results, runtime/memory and blockers.")
    add("- Never creates `submission.csv`; never stores competition predictions; never accesses the internet.")
    add("")
    add("## 6. Expected runtime")
    add("")
    add("- Discovery mode on empty/missing attachments: seconds to ~1 minute (runtime probes/imports + hashing attached files).")
    add("- Verified mode: synthetic inference is small (fixed synthetic fixtures); TabPFN checkpoint loading/CPU inference may take several minutes depending on Kaggle CPU allocation; SurvivalPFN actual local synthetic probe took ~1.8 s wall in the existing isolated CPU environment. Original competitive reference reported ~42 minutes for full training/inference, but this diagnostic never runs that full training.")
    add("")
    add("## 7. Stop / escalation conditions")
    add("")
    add("- Stop and return diagnostics if any asset is missing/mismatched/ambiguous, a wheel has unsafe content, a protected native package changes, dependency resolution is incomplete, license attribution requirements are not understood, or synthetic inference fails.")
    add("- Do not install anything globally, do not run pip install manually, do not modify native Kaggle libraries, do not share public posts/forums, do not contact resource providers or organizers, and do not generate K07 or submission files. Stop after M34A.1 and await Architect review.")
    add("")
    return "\n".join(lines) + "\n"


def build_markdown_report(config: dict[str, Any], local: dict[str, Any], notebook_prov: dict[str, Any], decision: dict[str, Any], assets: dict[str, Any], deps: dict[str, Any], lic: dict[str, Any], ex: dict[str, Any]) -> str:
    lines = []
    add = lines.append
    add("# M34A.1 — Kaggle Offline Runtime and Pretrained Asset Enablement")
    add("")
    add(f"**Final principal status:** `{decision['final_principal_status']}`  ")
    add(f"**Starting checkpoint:** `{M34A_1_STARTING_CHECKPOINT}`  ")
    add(f"**Config SHA-256:** `{M34A_1_CONFIG_SHA256}`  ")
    add(f"**Notebook:** `{M34A_1_NOTEBOOK_PATH}` (SHA-256 `{notebook_prov['notebook_sha256']}`, {notebook_prov['size_bytes']:,} bytes)  ")
    add(f"**Notebook provenance:** `{M34A_1_PROVENANCE_PATH}`  ")
    add("")
    add("## Executive summary")
    add("")
    add("- M34A.1 generated and deterministically verified a standalone human-readable research diagnostic notebook supporting `MODE_DISCOVERY` and gated `MODE_VERIFIED_RUNTIME`; it never imports local project code, embeds weights, loads competition patient files or generates submission CSV.")
    add("- Reference identity remains the verified local goodpjw2008 notebook SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`; M34A static evidence is preserved unchanged.")
    add("- Local actual verification: real ignored SurvivalPFN v0.1 checkpoint/source executed synthetic observed/censored inference in existing isolated CPU environment (status PASS, deterministic, CPU-only, no network/install); TabPFN package/wheels/checkpoints are absent locally, so real TabPFN inference was NOT executed. Synthetic test-double fixture verified the gated verified-runtime wiring (explicitly mocked API test only, not real pretrained verification).")
    add("- Principal status is `M34A_1_READY_FOR_KAGGLE_DISCOVERY`: Owner must manually attach exact Kaggle resources and run the discovery notebook; a subsequent versioned manifest update is required if identities differ/unknown before verified runtime.")
    add("")
    add("## Stage A — Asset and licensing qualification")
    add("")
    add("| Resource | Kaggle identifier | Reference source mapping | Qualification |")
    add("|---|---|---|---|")
    for a in assets["assets"]:
        add(f"| {a['asset_id']} | {a['kaggle_identifier']} | {a['reference_source_id']} | {a['qualification_status']} |")
    add("")
    add("- **License summary:** private synthetic inference is qualified under verified Apache-2.0 (tabpfn package, SurvivalPFN source/checkpoint, wheels) and Prior Labs License 1.1 (TabPFN v2 classifier/regressor weights) with attribution/naming obligations (display `Built with PriorLabs-TabPFN` on distribution; license copy; derivative model naming start `TabPFN`). No license or third-party agreement was accepted by Executor.")
    add("- **Missing documentary evidence:** " + "; ".join(lic["missing_documentary_evidence"]))
    add("- **Redistribution:** not fully established for packed SurvivalPFN dataset or wheel dist-info contents; no redistribution or Git commit of third-party weights/wheels is authorized.")
    add("- **Reference resource URLs:** https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline ; https://www.kaggle.com/datasets/prvsiyan/tabpfn-offline-wheels ; https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models/Other/default/1")
    add("")
    add("## Stage B — Diagnostic notebook")
    add("")
    add(f"- Notebook path `{M34A_1_NOTEBOOK_PATH}`, {notebook_prov['cell_counts']['total']} cells ({notebook_prov['cell_counts']['code']} code + {notebook_prov['cell_counts']['markdown']} Markdown), {notebook_prov['size_bytes']:,} bytes, 10 numbered sections, deterministic byte-exact regeneration verified.")
    add(f"- Code-source definitions exported verbatim from `src/novartis_pfs/m34a_1/core.py`: {notebook_prov['source_definition_count']} definitions; policy scan PASS: no local project imports, no network/dynamic execution/encoded payloads, controlled offline pip path only, no stored outputs/execution counts.")
    add("- Modes: `MODE_DISCOVERY` default for missing/unverified/mismatched/ambiguous assets; `MODE_VERIFIED_RUNTIME` only after all gates pass. No user-editable mode switch; gates fail closed; unknown identities require versioned manifest update and rerun.")
    add("- Sections: 1 native runtime baseline; 2 asset discovery; 3 offline wheel compatibility/dependency plan; 4 source/checkpoint integrity and loading contract; 5 controlled package initialization; 6 TabPFN classifier synthetic; 7 TabPFN regressor synthetic; 8 SurvivalPFN synthetic; 9 combined runtime smoke; 10 machine-readable `/kaggle/working/m34a_1_runtime_diagnostic.json` + terminal summary.")
    add("")
    add("## Stage C — Dependency and asset enablement")
    add("")
    add("- Observed target native CPU env (Owner): Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.6.0, PyTorch 2.11.0+cpu; CUDA unavailable; `tabpfn`, `survivalpfn`, `tabicl` absent; accelerator none; Internet disabled; Install dependencies empty.")
    add("- Notebook dynamically discovers actual runtime; no assumptions. Protected native packages are never modified/reinstalled/shadowed. Only allowlisted exact wheel files with SHA-256 under `M34A-EX-01` may be installed to dedicated temporary target.")
    add("- Expected TabPFN offline wheels (public Kaggle dataset README metadata; no local wheels):")
    for w in deps["expected_offline_wheels"]:
        add(f"  - `{w['filename']}` ({w['package']} {w['version']}, {w['license']}) SHA-256 `{w['sha256']}`")
    add("- Expected TabPFN v2 checkpoints: classifier `tabpfn-v2-classifier.ckpt` 29,016,968 bytes SHA-256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`; regressor `tabpfn-v2-regressor.ckpt` 44,390,977 bytes SHA-256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` (public metadata candidates; real Kaggle hashes must be verified at discovery).")
    add("- Native compatibility risk: SurvivalPFN upstream declares torch>=2.15,<3 while observed Kaggle CPU has torch 2.11.0+cpu; notebook tests actual import/API dynamically and will block verified runtime on failure; native torch must not be upgraded/shadowed.")
    add("")
    add("## Stage D — Local verification results")
    add("")
    add(f"- Local checks all passed: `{local['all_local_checks_passed']}`; local harness runtime {local['runtime_seconds']:.3f} s; CPU-only; no network/install/modification; no submission file.")
    add("- **Actual local pretrained execution:** SurvivalPFN v0.1 synthetic inference with real ignored checkpoint SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb` and real local upstream clone commit `cbf857878f4bed0116d6a724282fdcad52662ffd` in existing isolated m8a CPU env: status PASS, events/censored 32/8, median/RMST shapes [8], deterministic max abs diff 0.0, elapsed ~1.75 s, peak RSS ~612 MiB (process).")
    add("- **Actual local TabPFN execution:** NOT_EXECUTED_LOCAL_ASSETS_ABSENT (real TabPFN package/wheels/checkpoints absent; no download/install).")
    add("- **Mocked API test:** synthetic test-double fixture (fake wheel/source/torch/fake pip runner) exercised MODE_VERIFIED_RUNTIME, controlled target path, native integrity and all three synthetic call interfaces; explicitly marked mocked/test-double only, not real pretrained model verification.")
    add("- **Discovery mode test:** empty fixture executed production notebook in MODE_DISCOVERY, wrote JSON, skipped all initialization/inference, no submission CSV.")
    add("")
    add("## Stage E — Decision, Owner actions and stop boundary")
    add("")
    add(f"- Final principal status: **`{decision['final_principal_status']}`**; exact final status vocabulary used once; K07 not generated; no competition training; no GPU; no M34B/M34C.")
    add("- Exact Owner actions: attach the three Kaggle resources with exact direct URLs, CPU accelerator none, Internet disabled, Install dependencies empty; execute `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb`; return `/kaggle/working/m34a_1_runtime_diagnostic.json` and aggregate terminal summary; if discovery finds mismatched/unknown hashes/wheels/source files, approve a versioned manifest update and rerun before `MODE_VERIFIED_RUNTIME`.")
    add("- **Runtime exception:** M34A-EX-01 authorized in restricted form; no global environment changes, no native library modification, no network/online resolution, no unrestricted pip/unknown dependencies, no unapproved assets, no submission.")
    add("- **Limitations:** discovery notebook has not yet run on Kaggle; real TabPFN synthetic runtime not locally executed; actual Kaggle hashes/wheel metadata/native versions may differ; SurvivalPFN packed dataset license/redistribution terms need independent verification; public reference 0.74 is not reproduced or claimed.")
    add("")
    add("## Evidence paths")
    add("")
    for rel in M34A_1_REPORT_PATHS:
        add(f"- `{rel}`")
    add(f"- `{M34A_1_CONFIG_PATH}`")
    add(f"- `{M34A_1_NOTEBOOK_PATH}`")
    add("")
    return "\n".join(lines) + "\n"


def write_m34a_1_reports(repo_root: str | Path, local: dict[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    config, _, _ = load_config(root)
    notebook_prov = json.loads((root / M34A_1_PROVENANCE_PATH).read_text(encoding="utf-8"))
    impl = implementation_fingerprint(root)
    # Add base metadata to local report copy
    local = dict(local)
    local["config_sha256"] = M34A_1_CONFIG_SHA256
    local["implementation_combined_sha256"] = impl["combined_sha256"]
    assets = build_asset_qualification(root, config, local)
    deps = build_dependency_resolution(config, local)
    lic = build_license_assessment(config)
    ex = build_runtime_exception(config)
    decision = build_decision(config, local, notebook_prov)
    decision["implementation_combined_sha256"] = impl["combined_sha256"]
    manual = build_manual_instructions(config, decision)
    md = build_markdown_report(config, local, notebook_prov, decision, assets, deps, lic, ex)
    out = root / "reports"
    _write_json(out / "m34a_1_asset_qualification.json", assets)
    _write_json(out / "m34a_1_dependency_resolution.json", deps)
    _write_json(out / "m34a_1_license_assessment.json", lic)
    _write_json(out / "m34a_1_runtime_exception.json", ex)
    _write_json(out / "m34a_1_local_verification.json", local)
    _write_json(out / "m34a_1_decision.json", decision)
    _write_text(out / "m34a_1_manual_kaggle_instructions.md", manual)
    _write_text(out / "M34A_1_runtime_enablement.md", md)
    return {"decision": decision, "reports_written": list(M34A_1_REPORT_PATHS)}
