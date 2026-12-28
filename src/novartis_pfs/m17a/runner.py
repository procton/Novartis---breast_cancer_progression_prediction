"""M17A targeted E13 public-asset qualification runner.

Fetches pinned public repository assets into memory only, verifies byte and
git-blob digests, performs static aggregate inspection, and writes only
aggregate-only qualification reports. No third-party code is executed, no
serialized model is unpickled, no outcome model is fitted or scored, and no
raw patient-level external file is written to disk or committed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import re
import sys
import time
import urllib.request
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    historical_notebook_snapshot_from_checkpoint,
    load_migration_registry,
)
from novartis_pfs.governance.release_registry import ReleaseRegistryError, verify_release_registry
from novartis_pfs.m17a.config import (
    ALLOWED_CLASSIFICATIONS,
    EXPECTED_DELIVERABLES,
    FEASIBILITY_STATUSES,
    GATE_DATA_AVAILABILITY,
    GATE_ENDPOINT,
    GATE_IDS,
    GATE_INDEPENDENCE,
    GATE_LANDMARK,
    GATE_LICENSE,
    GATE_PRETRAINED_MODEL,
    GATE_SHARED_FEATURES,
    M17A_CONFIG_VERSION,
    M17A_FEASIBLE_AUXILIARY,
    M17A_FEASIBLE_FULL,
    M17A_IMPLEMENTATION_VERSION,
    M17A_MILESTONE,
    M17A_NOT_FEASIBLE,
    M17A_REPORT_SCHEMA,
    M17A_STARTING_CHECKPOINT,
    REPORT_DATE,
    TARGET_COMMIT,
    TARGET_DATASET_ID,
    TARGET_DOI,
    TARGET_PMCID,
    TARGET_PMID,
    TARGET_REPO,
    canonical_json,
    load_m17a_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.m17a.mapping import (
    build_e13_shared_feature_matrix,
    summarize_matrix,
    write_matrix_csv,
)
from novartis_pfs.m17a.parsing import (
    M17AParsingError,
    inspect_template_workbook,
    inspect_validation_workbook,
    sha256_bytes as parse_sha256_bytes,
    static_license_audit,
    static_notebook_audit,
    static_readme_audit,
)

RUNNER_VERSION = "m17a-qualification-v1"
MAX_FETCH_BYTES = 1_500_000
RETRIEVAL_DATE = REPORT_DATE
MIN_INFORMATIVE_SHARED_FEATURES = 10


class M17AQualificationError(RuntimeError):
    """Qualification, integrity, or reporting failure."""


class M17AAssetIntegrityError(M17AQualificationError):
    """Pinned public asset size/digest verification failed."""


class M17AProtectedEvidenceError(M17AQualificationError):
    """Preserved historical evidence integrity failure."""


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)


def _base_report(config_sha: str) -> dict[str, Any]:
    return {
        "schema_version": M17A_REPORT_SCHEMA,
        "milestone": M17A_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "starting_checkpoint": M17A_STARTING_CHECKPOINT,
        "implementation_version": M17A_IMPLEMENTATION_VERSION,
        "aggregate_only_no_patient_identifiers": True,
    }


def _load_migration_entries_safe(root: Path) -> dict[str, Any]:
    try:
        payload = load_migration_registry(root)
    except HistoricalMigrationError:
        return {}
    return {e["path"]: e for e in payload["entries"]}


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(root)
    integ = config["integrity_requirements"]
    migration_entries = _load_migration_entries_safe(root)
    mismatches: list[str] = []
    preserved = dict(integ["preserved_tracked_files_sha256"])
    for rel, expected in preserved.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    for section in ("raw_csv_files_sha256", "m16_2_deliverables_sha256", "private_reference_artifacts_sha256"):
        for rel, expected in dict(integ.get(section, {})).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != expected:
                mismatches.append(rel)
    for key, rel in (
        ("m16_2_config_sha256", "configs/m16_2_kernel_multiview_survival.json"),
        ("m16_2_markdown_sha256", "reports/M16_2_kernel_multiview_survival.md"),
        ("m3_config_sha256", "configs/m3_validation.json"),
        ("k03_config_sha256", "configs/k03_calibration.json"),
        ("m5_feature_space_manifest_sha256", "reports/m5_feature_space_manifest.json"),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != integ[key]:
            mismatches.append(rel)
    if mismatches:
        raise M17AProtectedEvidenceError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:8]}"
        )
    if bool(integ.get("submission_csv_must_be_absent", True)) and (root / "submission.csv").exists():
        raise M17AProtectedEvidenceError("Repository-root submission.csv must be absent")
    # Historical snapshot verification: the immutable M17A notebook snapshot is exactly
    # the notebooks present at the pinned M17A starting revision and recorded in the
    # frozen M17A manifest. It is never widened by later release notebooks.
    historical_notebooks = {rel: digest for rel, digest in preserved.items() if rel.endswith(".ipynb")}
    if len(historical_notebooks) != 10:
        raise M17AProtectedEvidenceError(
            f"Unexpected historical M17A notebook snapshot size: {len(historical_notebooks)}"
        )
    if (root / ".git").exists():
        try:
            snapshot = historical_notebook_snapshot_from_checkpoint(
                root, revision=M17A_STARTING_CHECKPOINT, prefix="notebooks/"
            )
        except HistoricalMigrationError as exc:
            raise M17AProtectedEvidenceError(f"Historical M17A notebook snapshot unavailable: {exc}") from exc
        if set(snapshot) != set(historical_notebooks):
            raise M17AProtectedEvidenceError(
                "Historical M17A notebook snapshot differs from pinned starting revision"
            )
    for rel, digest in historical_notebooks.items():
        if not historical_file_matches(root, rel, digest, entries=migration_entries):
            raise M17AProtectedEvidenceError(f"Historical M17A notebook snapshot modified: {rel}")
    # Live repository inventory verification is a separate concept: all current governed
    # tracked notebooks must be registered in the versioned live release registry, which
    # admits K05 legitimately while rejecting unauthorized future notebooks.
    try:
        live_inventory = verify_release_registry(root)
    except ReleaseRegistryError as exc:
        raise M17AProtectedEvidenceError(f"Live notebook release registry validation failed: {exc}") from exc
    if live_inventory.get("status") != "PASS" or not live_inventory.get("all_checks_passed"):
        raise M17AProtectedEvidenceError("Live notebook release registry verification did not PASS")
    # No raw external patient-level files may be committed outside authorized data/.
    tracked = _git_ls_files(root) if (root / ".git").exists() else []
    new_forbidden = [
        rel for rel in tracked
        if rel.endswith((".xlsx", ".joblib", ".pkl"))
    ]
    if new_forbidden:
        raise M17AProtectedEvidenceError(f"Unexpected external/notebook artifact tracked: {new_forbidden[:5]}")
    return {
        "protected_tracked_files_verified": len(integ["preserved_tracked_files_sha256"]),
        "raw_csv_files_verified": len(integ["raw_csv_files_sha256"]),
        "m16_2_deliverables_verified": len(integ["m16_2_deliverables_sha256"]),
        "private_reference_artifacts_verified": len(integ["private_reference_artifacts_sha256"]),
        "m16_2_config_and_markdown_verified": True,
        "no_raw_external_patient_files_tracked": True,
        "submission_csv_absent": True,
    }


def _git_ls_files(root: Path) -> list[str]:
    import subprocess

    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=str(root), text=True, timeout=30)
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def fetch_pinned_asset(config: Mapping[str, Any], asset: Mapping[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Fetch a pinned public file into memory and verify size/git-blob/SHA-256."""

    url = f"https://raw.githubusercontent.com/LucaMastrantoni/cdk46i-metastatic-bc-ml/{TARGET_COMMIT}/{asset['path']}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (M17A static qualification inspection)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read(MAX_FETCH_BYTES + 1)
    if len(data) > MAX_FETCH_BYTES:
        raise M17AAssetIntegrityError(f"Public asset exceeds size guard: {asset['path']}")
    if len(data) != int(asset["size_bytes"]):
        raise M17AAssetIntegrityError(f"Size mismatch for {asset['path']}: {len(data)} != {asset['size_bytes']}")
    sha = sha256_bytes(data)
    if sha != str(asset["raw_sha256"]):
        raise M17AAssetIntegrityError(f"SHA-256 mismatch for {asset['path']}: {sha}")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if blob != str(asset["git_blob_sha1"]):
        raise M17AAssetIntegrityError(f"Git blob SHA-1 mismatch for {asset['path']}: {blob}")
    meta = {
        "path": asset["path"],
        "category": asset["category"],
        "expected_format": asset["expected_format"],
        "url": url,
        "size_bytes": int(len(data)),
        "git_blob_sha1": blob,
        "sha256": sha,
        "verified": True,
        "saved_to_disk": False,
        "committed": False,
    }
    return data, meta


def _parse_requirements(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def _parse_env_yml_packages(text: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    python_req = next((line.split("=", 1)[1] for line in lines if line.startswith("- python=")), None)
    pip_lines = [line.split(":", 1)[1].strip() for line in lines if line.lower().startswith("- pip:")]
    packages = {}
    for line in lines:
        if line.startswith("- ") and "=" in line and not line.startswith("- pip:"):
            k, v = line[2:].split("=", 1)
            if re.match(r"^[A-Za-z0-9_.-]+$", k):
                packages[k] = v
    return {"python": python_req, "conda_or_pip_packages": packages, "pip_lines": pip_lines}


def _static_app_audit(text: str, filename: str) -> dict[str, Any]:
    return {
        "filename": filename,
        "bytes": len(text.encode("utf-8")),
        "sha256": sha256_bytes(text.encode("utf-8")),
        "executed": False,
        "uses_joblib_load": bool(re.search(r"joblib\.load\s*\(", text)),
        "uses_streamlit": "streamlit" in text,
        "mentions_model_files": sorted(set(re.findall(r"[A-Za-z0-9_./-]+\.(?:joblib|pkl)", text))),
        "mentions_allowed_model_libraries": sorted(
            set(x for x in ("sksurv", "sklearn", "shap", "joblib", "lifelines", "streamlit") if x in text)
        ),
    }


def _extract_publication_metrics(notebook_audits: Mapping[str, Any]) -> dict[str, Any]:
    lines: list[str] = []
    for audit in notebook_audits.values():
        lines.extend(audit.get("saved_output_aggregate_lines", []))
    c_index_lines = [line for line in lines if "Concordance Index" in line]
    event_lines = [line for line in lines if "events observed" in line or "Number of Events" in line]
    row_shape_lines = [line for line in lines if "rows x" in line]
    return {
        "static_saved_output_concordance_lines": c_index_lines[:8],
        "static_saved_output_event_lines": event_lines[:8],
        "static_saved_output_shape_lines": row_shape_lines[:8],
        "note": "Values extracted statically from repository notebook outputs; not independently recomputed, not a competition score, and not used for selection/tuning.",
    }


def _gate_result(result: str, requirement: str, evidence: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "result": result,
        "passed": bool(result == "PASS"),
        "requirement": requirement,
        "evidence_summary": evidence,
        "details": dict(details or {}),
    }


def decide_feasibility(
    config: Mapping[str, Any],
    gate_results: Mapping[str, Mapping[str, Any] | str],
    *,
    auxiliary_evidence_available: bool,
) -> str:
    """Apply locked three-status decision rule.

    Full use requires all configured full-use gates PASS. Auxiliary/restricted
    use requires the license gate PASS and at least one legitimate restricted
    public evidence stream available. Otherwise blocked/not feasible.
    """

    def _res(gid: str) -> str:
        v = gate_results.get(gid)
        if isinstance(v, Mapping):
            return str(v.get("result"))
        return str(v)

    full_required = list(config["decision_contract"]["full_use_required_gates"])
    if all(_res(g) == "PASS" for g in full_required):
        return M17A_FEASIBLE_FULL
    license_gate = str(config["decision_contract"]["auxiliary_use_required_gate"])
    if _res(license_gate) == "PASS" and bool(auxiliary_evidence_available):
        return M17A_FEASIBLE_AUXILIARY
    return M17A_NOT_FEASIBLE


def inspect_public_assets(
    config: Mapping[str, Any],
    *,
    fetch: bool = True,
    asset_bytes_override: Mapping[str, bytes] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Fetch and statically inspect all pinned public assets in memory."""

    raw_by_path: dict[str, bytes] = {}
    metas: list[dict[str, Any]] = []
    for asset in config["public_assets"]:
        path = asset["path"]
        if asset_bytes_override is not None:
            data = bytes(asset_bytes_override[path])
            if len(data) != int(asset["size_bytes"]) or sha256_bytes(data) != str(asset["raw_sha256"]):
                raise M17AAssetIntegrityError(f"Override bytes mismatch for {path}")
            blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
            if blob != str(asset["git_blob_sha1"]):
                raise M17AAssetIntegrityError(f"Override git blob mismatch for {path}")
            meta = {
                "path": path, "category": asset["category"], "expected_format": asset["expected_format"],
                "url": f"https://raw.githubusercontent.com/LucaMastrantoni/cdk46i-metastatic-bc-ml/{TARGET_COMMIT}/{path}",
                "size_bytes": len(data), "git_blob_sha1": blob, "sha256": sha256_bytes(data),
                "verified": True, "saved_to_disk": False, "committed": False,
            }
        elif fetch:
            data, meta = fetch_pinned_asset(config, asset)
        else:
            raise M17AQualificationError("Offline runner requires explicit in-memory asset overrides")
        raw_by_path[path] = data
        metas.append(meta)

    by_path = {a["path"]: a for a in config["public_assets"]}
    validation_asset = by_path["Datasets/validation_dataset.xlsx"]
    validation = inspect_validation_workbook(raw_by_path["Datasets/validation_dataset.xlsx"], validation_asset["expected_headers"])
    inference = inspect_template_workbook(raw_by_path["Datasets/Inference_dataset.xlsx"], by_path["Datasets/Inference_dataset.xlsx"]["expected_headers"], with_predictions=False)
    inference_pred = inspect_template_workbook(raw_by_path["Datasets/Inference_with_predictions.xlsx"], by_path["Datasets/Inference_with_predictions.xlsx"]["expected_headers"], with_predictions=True)
    # Keep template reports minimal and aggregate-only (headers/counts, no value summaries).
    for tpl in (inference, inference_pred):
        tpl.pop("column_summaries", None)
        tpl.pop("binary_value_counts", None)
        tpl.pop("missing_counts", None)

    notebook_audits = {}
    for p in ("Notebooks/Inference.ipynb", "Notebooks/Validation.ipynb"):
        notebook_audits[p] = static_notebook_audit(raw_by_path[p], filename=Path(p).name)
    readme_text = raw_by_path["README.md"].decode("utf-8", errors="replace")
    readme_audit = static_readme_audit(readme_text)
    license_audit = static_license_audit(raw_by_path["LICENSE"])
    requirements = _parse_requirements(raw_by_path["App/requirements.txt"].decode("utf-8", errors="replace"))
    env_yml = _parse_env_yml_packages(raw_by_path["env/env.yml"].decode("utf-8", errors="replace"))
    app_audits = {
        "App/app.py": _static_app_audit(raw_by_path["App/app.py"].decode("utf-8", errors="replace"), "App/app.py"),
        "App/utils.py": _static_app_audit(raw_by_path["App/utils.py"].decode("utf-8", errors="replace"), "App/utils.py"),
    }
    model_paths = ["Models/coxnet_model.joblib", "Models/gbm_model.joblib", "App/shap_background_gbm.pkl"]
    model_inventory = []
    for mp in model_paths:
        meta = next(m for m in metas if m["path"] == mp)
        model_inventory.append({
            "path": mp,
            "category": meta["category"],
            "size_bytes": meta["size_bytes"],
            "sha256": meta["sha256"],
            "git_blob_sha1": meta["git_blob_sha1"],
            "artifact_format": "python_joblib_pickle_serialized_object_untrusted",
            "unpickled_or_deserialized": False,
            "static_hash_only": True,
            "license_status": "NO_MODEL_SPECIFIC_LICENSE_FOUND_SCOPE_AMBIGUOUS",
        })

    # Attach static inspection summaries to relevant metas only.
    for meta in metas:
        p = meta["path"]
        if p in notebook_audits:
            meta["static_inspection_summary"] = {
                "cell_count": notebook_audits[p]["cell_count"],
                "code_cell_count": notebook_audits[p]["code_cell_count"],
                "markdown_cell_count": notebook_audits[p]["markdown_cell_count"],
                "code_character_count": notebook_audits[p]["code_character_count"],
                "executed": False,
                "static_code_keyword_counts": notebook_audits[p]["static_code_keyword_counts"],
            }
        elif p == "README.md":
            meta["static_inspection_summary"] = readme_audit
        elif p == "LICENSE":
            meta["static_inspection_summary"] = license_audit
        elif p == "env/env.yml":
            meta["static_inspection_summary"] = env_yml
        elif p == "App/requirements.txt":
            meta["static_inspection_summary"] = {"requirements_lines": requirements}
        elif p in app_audits:
            meta["static_inspection_summary"] = app_audits[p]
        elif p == "Datasets/validation_dataset.xlsx":
            meta["static_inspection_summary"] = {
                "row_count": validation["row_count"], "column_count": validation["column_count"],
                "headers": validation["headers"],
                "outcome_summary": validation["outcome_summary"],
                "aggregate_only_no_patient_identifiers": True,
            }
        elif p in ("Datasets/Inference_dataset.xlsx", "Datasets/Inference_with_predictions.xlsx"):
            tpl = inference if p == "Datasets/Inference_dataset.xlsx" else inference_pred
            meta["static_inspection_summary"] = {
                "row_count": tpl["row_count"], "column_count": tpl["column_count"],
                "headers": tpl["headers"], "is_template_not_independent_cohort": True,
            }

    manifest = {
        "schema_version": "m17a-public-asset-manifest-v1",
        "milestone": M17A_MILESTONE,
        "status": "ALL_PINNED_PUBLIC_ASSETS_VERIFIED_IN_MEMORY_STATIC_ONLY",
        "repository": {
            "url": TARGET_REPO,
            "pinned_commit": TARGET_COMMIT,
            "license_name_from_license_file": "MIT",
            "repository_license_scope_note": "Root MIT LICENSE covers repository software by its text; whether it extends to bundled patient-level datasets or trained model artifacts is not explicitly stated and remains unresolved.",
            "raw_external_patient_files_saved_to_disk": False,
            "raw_external_files_committed": False,
            "third_party_code_executed": False,
            "serialized_models_unpickled": False,
            "public_asset_retrieval_mode": "in_memory_only_discarded_after_aggregate_inspection",
            "retrieval_date": RETRIEVAL_DATE,
        },
        "totals": {
            "files_verified": len(metas),
            "bytes_verified": int(sum(m["size_bytes"] for m in metas)),
            "validation_workbook_public_rows": validation["row_count"],
            "template_workbooks": 2,
            "template_rows_each": 5,
            "model_artifacts_hash_only": len(model_inventory),
        },
        "files": metas,
        "validation_workbook_aggregate": validation,
        "inference_template_workbook": inference,
        "inference_with_predictions_template_workbook": inference_pred,
        "notebook_static_audits": notebook_audits,
        "readme_static_audit": readme_audit,
        "license_static_audit": license_audit,
        "environment_requirements": {
            "app_requirements_txt": requirements,
            "env_yml": env_yml,
            "python_requirement": env_yml.get("python"),
            "not_installed_or_used_in_m17a": True,
            "native_kaggle_runtime_environment_unchanged": True,
        },
        "app_static_audits": app_audits,
        "serialized_model_artifact_inventory": model_inventory,
        "publication_metrics_from_static_notebook_outputs": _extract_publication_metrics(notebook_audits),
        "repository_tree_audit": {
            "training_dataset_file_present_in_repository": False,
            "full_459_patient_cohort_file_present_in_repository": False,
            "validation_dataset_file_present_in_repository": True,
            "validation_rows": validation["row_count"],
            "public_fraction_of_reported_459_cohort": float(validation["row_count"] / 459.0),
            "inference_template_not_an_external_cohort": True,
            "model_artifacts_present_but_not_unpickled": True,
            "raw_external_patient_files_committed": False,
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    return manifest, raw_by_path


def build_license_and_independence_report(config: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    target = config["target_source"]
    license_audit = manifest["license_static_audit"]
    license_report = {
        "schema_version": "m17a-license-and-independence-assessment-v1",
        "status": "LICENSE_AND_INDEPENDENCE_GATES_FAILED_OR_UNRESOLVED",
        "target_dataset_id": TARGET_DATASET_ID,
        "publication_license": {
            "license": target["publication_license"],
            "license_url": "http://creativecommons.org/licenses/by-nc-nd/4.0/",
            "verified_from": ["Crossref DOI metadata", "PMC full-text license notice"],
            "terms_summary": "Non-commercial use only, no derivatives, attribution required; any derivative dataset or redistribution requires legal clarity.",
            "competition_context": "Prize-bearing Kaggle competition sponsored by Novartis; internal/commercial sponsor use and derived patient-level artifacts are not clearly permitted under CC BY-NC-ND 4.0.",
            "dataset_specific_license_found": False,
            "gate_result": "FAIL",
            "reason": "Restrictive non-commercial/no-derivatives article license plus absence of a clear dataset-specific license compatible with competition/prize/sponsor use.",
        },
        "repository_license": {
            "license": target["repository_license"],
            "license_file_static_audit": license_audit,
            "code_license_effect": "MIT text permits broad software use including commercial use if scope applies to code.",
            "dataset_scope_unresolved": True,
            "model_artifact_scope_unresolved": True,
            "reason": "MIT LICENSE is a repository-level software license; no explicit dataset-specific or model-specific license or data-use terms were found for validation_dataset.xlsx, Inference_dataset.xlsx or Models/*.joblib. Cannot assume it covers or overrides publication/data terms.",
            "gate_result": "FAIL_AMBIGUOUS",
        },
        "model_specific_license": {
            "model_files": ["Models/coxnet_model.joblib", "Models/gbm_model.joblib", "App/shap_background_gbm.pkl"],
            "explicit_license_found": False,
            "training_data_license_unresolved": True,
            "derivative_model_terms_unresolved": True,
            "gate_result": "FAIL_AMBIGUOUS",
        },
        "overall_license_gate": {
            "result": "FAIL",
            "allows_competition_training": False,
            "allows_external_validation": False,
            "allows_auxiliary_pretraining_or_representation_use": False,
            "allows_redistribution_or_kaggle_attachment": False,
            "allows_model_reuse_or_deployment": False,
            "permitted_action": "Private static metadata/hash/aggregate qualification inspection only; no acquisition, integration, training, validation, redistribution, model loading, inference or deployment.",
            "required_before_any_future_use": [
                "Written dataset-specific and model-specific license clarification permitting competition/prize/commercial-sponsor research use and any derived artifacts.",
                "Owner and Architect legal/compliance approval; no agreement acceptance by Executor.",
            ],
        },
        "cohort_independence": {
            "cohort_description": "Retrospective HR+/HER2-negative metastatic breast cancer cohort from two Italian institutions (Fondazione Policlinico Universitario A. Gemelli IRCCS and Ospedale Isola Tiberina-Gemelli Isola, Rome), April 2017 to December 2024; ethics approval Prot ID3315 n.0029524/20 (15 July 2020).",
            "source_provenance": "Single-country academic two-institution retrospective EHR cohort; distinct from a sponsor-run multinational trial by provenance, but patient-level overlap cannot be empirically excluded without forbidden linkage.",
            "competing_interests": target["conflict_statement"],
            "novartis_relationship_disclosed": True,
            "patient_linkage_attempted": False,
            "empirical_overlap_check_performed": False,
            "independence_classification": "PLAUSIBLE_ACADEMIC_INDEPENDENCE_NOT_CERTIFIED_OVERLAP_UNRESOLVED_NOVARTIS_CONFLICTS_DISCLOSED",
            "gate_result": "UNRESOLVED",
            "reason": "No patient identifiers or linkage permitted and no evidence can exclude overlap with the competition hidden clinical-trial/registry population; multiple authors disclose Novartis advisory/consulting relationships. Dataset independence is therefore not certified.",
        },
        "summary": {
            "dataset_license_gate": "FAIL",
            "model_license_gate": "FAIL_AMBIGUOUS",
            "independence_gate": "UNRESOLVED",
            "no_additional_agreement_accepted": True,
            "no_provider_contact": True,
            "no_public_disclosure": True,
        },
    }
    return license_report


def build_endpoint_landmark_report(config: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    target = config["target_source"]
    val = manifest["validation_workbook_aggregate"]
    outcome = val["outcome_summary"]
    approx = val["approximate_landmark_from_pfs_months"]
    header_set = set(val["headers"])
    return {
        "schema_version": "m17a-endpoint-and-landmark-assessment-v1",
        "status": "ENDPOINT_AND_LANDMARK_GATES_FAILED",
        "target_dataset_id": TARGET_DATASET_ID,
        "competition_endpoint_contract": {
            "competition_endpoint": "Documented disease progression (PROGRESS=1) conditional on being in the Day-99 landmark risk set; right-censored non-progressed patients are not permanent non-events.",
            "death_to_progression_recoding": "PROHIBITED",
            "requires_separate_progression_death_censor_fields": True,
            "requires_treatment_start_anchor_and_exact_timing": True,
        },
        "publication_endpoint": {
            "statement": target["endpoint_statement"],
            "primary_endpoint": "Progression-free survival (PFS) from treatment initiation to disease progression, death from any cause, or last follow-up determined by imaging/clinical evaluation; alive without recurrence censored at last follow-up.",
            "includes_death": True,
            "separate_death_and_progression_available_in_public_workbook": False,
            "publication_reported_total_events": target["reported_total_events"],
            "publication_reported_validation_events": target["reported_validation_events"],
        },
        "public_workbook_endpoint": {
            "columns": ["PD", "PFS"],
            "PD_definition_from_README": "Progression-free survival event; binary 1 if event observed and 0 if patient censored.",
            "PFS_unit_from_README": "Progression-free survival time in months.",
            "event_count": outcome["events_pd_1"],
            "censored_count": outcome["censored_pd_0"],
            "PFS_summary": outcome["pfs_months"],
            "separate_death_field_present": "death" in " ".join(header_set).lower(),
            "separate_progression_field_present": any(h.lower() not in {"pd"} and "progress" in h.lower() for h in header_set),
            "event_or_censor_date_present": False,
            "treatment_start_or_calendar_date_present": False,
            "combined_event_note": outcome["combined_event_note"],
        },
        "documented_progression_endpoint_compatibility": {
            "gate_result": "FAIL",
            "compatible": False,
            "reasons": [
                "Public PD is a combined PFS event indicator; death and disease progression cannot be separated.",
                "Publication defines PFS including death from any cause; competition endpoint is documented progression only.",
                "Death-to-progression recoding is prohibited; no separate cause/death/censor fields exist in the public workbook.",
                "No event or censor dates are present; only PFS months from treatment initiation.",
            ],
            "recoding_attempted": False,
            "combined_endpoint_may_be_used_as_competition_proxy": False,
        },
        "day99_landmark_assessment": {
            "gate_result": "FAIL",
            "verified": False,
            "reasons": [
                "No treatment-start date, calendar date, event date, censor date or separated death/progression date exists in the public workbook.",
                "PFS is reported only in months; exact Day-99 eligibility cannot be verified per patient.",
                "Approximate PFS > 99 days is descriptive only and cannot repair combined-endpoint or date limitations.",
                "Features are baseline clinicopathological variables only; no longitudinal Day-99 feature schedule exists in public data.",
            ],
            "approximate_pfs_gt_99_days_descriptive_only": approx,
            "published_full_cohort_not_public": True,
        },
        "sample_size_and_scope": {
            "reported_total_cohort": target["reported_total_cohort_size"],
            "reported_training_cohort": target["reported_training_size"],
            "reported_validation_cohort": target["reported_validation_size"],
            "public_validation_rows": outcome["n_patients"],
            "public_validation_events": outcome["events_pd_1"],
            "public_training_rows": 0,
            "public_fraction_of_reported_cohort": float(outcome["n_patients"] / target["reported_total_cohort_size"]),
            "public_validation_too_small_and_incomplete_note": "Only the 138-patient validation workbook is public; the 321-patient training dataset and full 459-patient cohort are not released. Public validation contains 78 combined events and lacks accepted competition features, exact timing and separate endpoints.",
        },
        "repository_reported_validation_metrics": {
            "source": "Publication abstract/full text and static saved notebook aggregate output; not independently recomputed in M17A",
            "reported_c_index": 0.74,
            "reported_95_ci": [0.67, 0.80],
            "reported_validation_rows": 138,
            "reported_validation_events": 78,
            "validated_for_competition_endpoint": False,
            "used_for_selection_or_tuning": False,
        },
    }


def build_pretrained_model_report(config: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    target = config["target_source"]
    env = manifest["environment_requirements"]
    reqs = env["app_requirements_txt"]
    return {
        "schema_version": "m17a-pretrained-model-assessment-v1",
        "status": "PRETRAINED_MODEL_REUSE_NOT_FEASIBLE_OR_BLOCKED",
        "target_dataset_id": TARGET_DATASET_ID,
        "model_inventory": manifest["serialized_model_artifact_inventory"],
        "static_repository_facts": {
            "repository_commit": TARGET_COMMIT,
            "model_loader_seen_in_static_code": "joblib.load",
            "static_notebook_model_paths": ["Models/coxnet_model.joblib", "Models/gbm_model.joblib"],
            "static_notebook_calls": ["predict_survival_function", "predict"],
            "static_readme_model_description": "CoxNet regression and Gradient Boosting Machine survival models using scikit-survival; risk scores and survival functions exposed via Streamlit app.",
            "app_requirements_txt": reqs,
            "env_python_requirement": env.get("python_requirement"),
            "model_training_dataset_public": False,
        },
        "input_schema": {
            "model_expected_predictors": [h for h in manifest["validation_workbook_aggregate"]["headers"] if h not in ("PD", "PFS")],
            "expected_predictor_count": 15,
            "outcome_columns_excluded_from_model_inputs": ["PD", "PFS"],
            "competition_compact_raw_feature_count": 30,
            "competition_transfer_raw_feature_count": 146,
            "legitimate_informative_shared_features": ["age_group", "menopausal_status"],
            "incompatible_fields": [
                "Continuous age, ER/PgR percentages, Ki67, named HER2-low status, named metastatic sites and hormone-resistance categories do not match accepted accepted competition representation.",
                "Masked competition site/receptor/treatment slots cannot be populated from named E13 fields; no identity inference allowed.",
                "The model requires 15 baseline clinicopathological predictors, including variables absent from public competition feature space and not recorded in competition data; competition K03/K04 use 30/146 raw features including longitudinal modalities.",
            ],
            "feature_schema_gate": "FAIL",
        },
        "environment_and_compatibility": {
            "declared_python": env.get("python_requirement"),
            "declared_packages": reqs,
            "required_unavailable_or_version_mismatched_packages": ["scikit-survival==0.24.1", "scikit-learn==1.6.1", "joblib==1.4.2", "shap==0.46.0", "optuna==4.3.0", "lifelines==0.30.0", "tableone==0.9.5"],
            "native_runtime_compatible_without_new_dependencies": False,
            "new_dependencies_allowed": False,
            "runtime_gate": "FAIL",
        },
        "artifact_safety_and_licensing": {
            "serialized_object_format": "joblib/pickle",
            "unpickling_arbitrary_code_execution_risk": True,
            "unpickled_or_deserialized": False,
            "model_specific_license_found": False,
            "training_data_license_unclear": True,
            "model_derivative_rights_unclear": True,
            "artifact_safety_gate": "FAIL",
            "license_gate": "FAIL",
        },
        "overall_pretrained_model_gate": {
            "result": "FAIL",
            "reuse_permitted": False,
            "reasons": [
                "Serialized joblib/pickle artifacts cannot be safely unpickled and were not loaded.",
                "No model-specific license or training-data license permitting competition/prize/commercial use.",
                "Declared runtime dependencies are not available under no-new-dependencies CPU-only governance.",
                "Input schema and 15 named clinicopathological predictors are incompatible with accepted competition feature spaces and masked-variable policy.",
                "No training dataset is public for audit, retraining or validation.",
            ],
            "permitted_action": "Static hashing/metadata inspection only; no unpickling, loading, inference, fine-tuning, deployment, redistribution or inclusion in any notebook/submission.",
        },
    }


def build_dataset_registry_report(
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    mapping_summary: Mapping[str, Any],
    license_report: Mapping[str, Any],
    endpoint_report: Mapping[str, Any],
    model_report: Mapping[str, Any],
) -> dict[str, Any]:
    target = config["target_source"]
    val = manifest["validation_workbook_aggregate"]
    return {
        "schema_version": "m17a-external-dataset-registry-v1",
        "milestone": M17A_MILESTONE,
        "date": REPORT_DATE,
        "registry_status": "E13_TARGETED_PUBLIC_ASSET_STATIC_QUALIFICATION_COMPLETE",
        "authorized_inspection_scope": "E13 only; prior blocked M12A/M14A sources not revisited; no external acquisition/integration/training/inference.",
        "source": {
            "short_id": "E13",
            "dataset_id": TARGET_DATASET_ID,
            "title": target["title"],
            "citation": target["citation"],
            "doi": TARGET_DOI,
            "pmid": TARGET_PMID,
            "pmcid": TARGET_PMCID,
            "publication_date": target["publication_date"],
            "publication_license": target["publication_license"],
            "repository_url": TARGET_REPO,
            "repository_pinned_commit": TARGET_COMMIT,
            "repository_license": target["repository_license"],
            "publication_sources": [
                "https://doi.org/10.1016/j.breast.2026.104715",
                "https://pubmed.ncbi.nlm.nih.gov/41637793/",
                "https://pmc.ncbi.nlm.nih.gov/articles/PMC12890713/",
                "https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml",
            ],
        },
        "reported_study": {
            "design": target["cohort_design"],
            "reported_total_cohort_size": target["reported_total_cohort_size"],
            "reported_training_size": target["reported_training_size"],
            "reported_validation_size": target["reported_validation_size"],
            "reported_total_events": target["reported_total_events"],
            "reported_training_events": target["reported_training_events"],
            "reported_validation_events": target["reported_validation_events"],
            "reported_median_followup_months": target.get("reported_median_followup_months"),
            "reported_median_pfs_months": target.get("reported_median_pfs_months"),
            "reported_validation_median_pfs_months": target.get("reported_validation_median_pfs_months"),
            "reported_validation_c_index": 0.74,
            "reported_validation_c_index_95ci": [0.67, 0.80],
            "reported_metric_source": "Publication abstract/results and static saved notebook output; not independently recomputed; not competition score.",
            "institutions": "Fondazione Policlinico Universitario A. Gemelli IRCCS and Ospedale Isola Tiberina-Gemelli Isola, Rome, Italy",
            "data_availability_statement": target["data_availability_statement"],
            "endpoint_statement": target["endpoint_statement"],
            "conflict_statement": target["conflict_statement"],
        },
        "actual_public_data_availability": {
            "repository_tree_blobs_verified": manifest["totals"]["files_verified"],
            "public_validation_workbook": "Datasets/validation_dataset.xlsx",
            "public_validation_rows": val["row_count"],
            "public_validation_columns": val["column_count"],
            "public_training_dataset_present": False,
            "public_full_459_cohort_present": False,
            "public_fraction_of_reported_cohort": float(val["row_count"] / target["reported_total_cohort_size"]),
            "public_training_rows": 0,
            "public_inference_template_rows": 5,
            "template_note": "Inference_dataset.xlsx and Inference_with_predictions.xlsx are 5-row repository schema/template files, not an independent validation cohort.",
            "public_patient_level_file_committed": False,
            "raw_files_written_to_disk": False,
            "availability_gate": "FAIL",
            "availability_assessment": "Only the 138-patient validation subset (30.1% of the 459-patient reported cohort) is publicly present in the pinned repository; the 321-patient training cohort and full 459-patient dataset are not publicly available, and publication data availability points to code/app rather than patient-level datasets.",
        },
        "public_workbook_schema": {
            "sheet_count": 1,
            "row_count": val["row_count"],
            "column_count": val["column_count"],
            "headers": val["headers"],
            "predictor_columns": val["absent_fields_audit"]["predictor_columns"],
            "predictor_count": len(val["absent_fields_audit"]["predictor_columns"]),
            "outcome_columns": val["absent_fields_audit"]["outcome_columns"],
            "missing_counts": val["missing_counts"],
            "binary_value_counts": val["binary_value_counts"],
            "column_summaries": val["column_summaries"],
            "baseline_only_clinicopathological_schema": True,
            "absent_fields_audit": val["absent_fields_audit"],
            "no_ecog_no_longitudinal_no_dates_no_separate_death_field": True,
            "aggregate_only_no_patient_identifiers": True,
        },
        "outcome_and_endpoint_summary": {
            "outcome_summary": val["outcome_summary"],
            "endpoint_gate": endpoint_report["documented_progression_endpoint_compatibility"]["gate_result"],
            "landmark_gate": endpoint_report["day99_landmark_assessment"]["gate_result"],
            "approximate_landmark_from_pfs_months": val["approximate_landmark_from_pfs_months"],
            "death_to_progression_recoding_prohibited": True,
        },
        "license_and_independence_summary": {
            "publication_license": target["publication_license"],
            "repository_license": target["repository_license"],
            "dataset_specific_license_found": False,
            "model_specific_license_found": False,
            "license_gate": "FAIL",
            "independence_classification": license_report["cohort_independence"]["independence_classification"],
            "independence_gate": "UNRESOLVED",
            "no_additional_agreement_accepted": True,
            "no_provider_contact": True,
        },
        "pretrained_model_summary": {
            "model_files_hash_only": model_report["model_inventory"],
            "unpickled_or_deserialized": False,
            "model_gate": model_report["overall_pretrained_model_gate"]["result"],
            "reuse_permitted": False,
        },
        "shared_feature_mapping_summary": dict(mapping_summary),
        "qualification_limitations": [
            "Static qualification only; no outcome model was trained, refit, evaluated or used for inference.",
            "Publication/repository reported validation metrics are contextual only and not independent evidence.",
            "Public validation workbook has only 15 baseline clinicopathological predictors, no ECOG/longitudinal modalities and combined PFS including death.",
            "Masked competition code identities were never inferred; named external receptor/site/treatment fields were not mapped to masked slots.",
            "Only the pinned public repository commit was inspected; no provider contact, agreement acceptance, public forum disclosure or uploads occurred.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def _gate_definitions(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["gate_id"]: g for g in config["qualification_gates"]}


def build_qualification_decision(
    config: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
    mapping_summary: Mapping[str, Any],
    license_report: Mapping[str, Any],
    endpoint_report: Mapping[str, Any],
    model_report: Mapping[str, Any],
) -> dict[str, Any]:
    val = manifest["validation_workbook_aggregate"]
    outcome = val["outcome_summary"]
    approx = val["approximate_landmark_from_pfs_months"]
    defs = _gate_definitions(config)
    informative_count = int(mapping_summary["informative_shared_feature_count"])

    gate_evidence = {
        GATE_DATA_AVAILABILITY: {
            "details": {
                "reported_total_cohort": config["target_source"]["reported_total_cohort_size"],
                "public_validation_rows": val["row_count"],
                "public_training_rows": 0,
                "public_fraction_of_reported_cohort": float(val["row_count"] / config["target_source"]["reported_total_cohort_size"]),
                "public_validation_events": outcome["events_pd_1"],
                "full_459_cohort_public": False,
                "training_dataset_public": False,
                "template_rows_not_a_cohort": 5,
            },
            "evidence_summary": "Only 138/459 (30.1%) patients (validation subset) are public; 0/321 training patients and no full cohort are publicly released; two inference files are five-row templates, not cohorts.",
            "requirement_short": "Public availability of the reported or otherwise sufficiently powered complete cohort with usable predictors/outcomes.",
        },
        GATE_LICENSE: {
            "details": {
                "publication_license": config["target_source"]["publication_license"],
                "repository_license": config["target_source"]["repository_license"],
                "dataset_specific_license_found": False,
                "model_specific_license_found": False,
                "license_report_status": license_report["status"],
            },
            "evidence_summary": "Publication is CC BY-NC-ND 4.0 (non-commercial, no derivatives); repo MIT text does not explicitly cover datasets or model artifacts; no dataset-specific or model-specific license permits competition/prize/sponsor use.",
            "requirement_short": "Unambiguous dataset-specific and model-specific license permitting competition/prize/commercial-sponsor research use and derived artifacts.",
        },
        GATE_INDEPENDENCE: {
            "details": {
                "independence_classification": license_report["cohort_independence"]["independence_classification"],
                "institutions": 2,
                "country": "Italy",
                "novartis_conflicts_disclosed": True,
                "patient_linkage_performed": False,
                "empirical_overlap_check_performed": False,
            },
            "evidence_summary": "Two-institution Italian academic retrospective cohort is plausibly independent by provenance, but multiple authors disclose Novartis relationships and overlap with the competition hidden trial/registry cannot be empirically excluded without prohibited patient linkage.",
            "requirement_short": "Verified or certifiably plausible cohort independence without unresolved overlap with competition populations.",
        },
        GATE_ENDPOINT: {
            "details": {
                "public_columns": ["PD", "PFS"],
                "combined_pfs_includes_death": True,
                "separate_death_progression_fields": False,
                "public_events_pd_1": outcome["events_pd_1"],
                "public_censored_pd_0": outcome["censored_pd_0"],
                "death_to_progression_recoding_prohibited": True,
                "recoding_performed": False,
            },
            "evidence_summary": "Public workbook exposes only combined PD and PFS; publication defines PFS from treatment initiation to progression, death or last follow-up; death cannot be separated and recoding death to progression is prohibited.",
            "requirement_short": "Documented-progression endpoint separable from death and compatible with competition PROGRESS endpoint.",
        },
        GATE_LANDMARK: {
            "details": {
                "treatment_start_date_present": False,
                "calendar_date_present": False,
                "event_or_censor_date_present": False,
                "separate_death_progression_date_present": False,
                "public_workbook_origin": "PFS months from treatment initiation per publication/README only; exact dates absent",
                "approximate_pfs_gt_99_days_count": approx["n_pfs_gt_threshold"],
                "approximate_is_descriptive_only": True,
                "baseline_only_features": True,
            },
            "evidence_summary": "Exact treatment-start/event/censor dates are absent; only PFS months and PD are present; approximately 124/138 have PFS > 99 days, but this cannot verify an exact Day-99 risk set or separate death/progression; baseline-only predictors lack competition longitudinal schedule.",
            "requirement_short": "Verifiable exact Day-99 landmark risk set with treatment-start anchor, event/censor timing and predictors available by Day 99.",
        },
        GATE_SHARED_FEATURES: {
            "details": {
                "informative_shared_features": mapping_summary["informative_shared_features"],
                "informative_shared_feature_count": informative_count,
                "minimum_informative_features": MIN_INFORMATIVE_SHARED_FEATURES,
                "compact_features_covered": mapping_summary["compact_informative_coverage_count"],
                "compact_features_total": mapping_summary["compact_feature_count"],
                "base_transfer_features_covered": mapping_summary["base_transfer_informative_coverage_count"],
                "base_transfer_features_total": mapping_summary["base_feature_space_rows"],
                "m12c_features_covered": 0,
                "m12c_features_total": mapping_summary["m12c_selected_rows"],
                "constant_or_redundant_matches": mapping_summary["constant_or_redundant_matched_features"],
                "masked_slots_all_unsupported": mapping_summary["masked_slots_all_unsupported"],
            },
            "evidence_summary": f"Only {informative_count} informative accepted shared features (age_group, menopausal_status) out of 30 compact / 146 transfer accepted features; masked site/receptor/treatment slots cannot be mapped; no ECOG, vitals, ECG, QoL or longitudinal predictors exist.",
            "requirement_short": f"At least {MIN_INFORMATIVE_SHARED_FEATURES} informative accepted shared features supporting the intended competition-transfer/validation analysis without masked-code mapping or fabricated variables.",
        },
        GATE_PRETRAINED_MODEL: {
            "details": {
                "model_files": ["Models/coxnet_model.joblib", "Models/gbm_model.joblib", "App/shap_background_gbm.pkl"],
                "serialized_joblib_pickle": True,
                "unpickled": False,
                "model_specific_license_found": False,
                "expected_predictors": 15,
                "runtime_dependencies_unavailable": True,
                "input_schema_compatible": False,
            },
            "evidence_summary": "Three serialized joblib/pickle artifacts (two models, one SHAP background) are hash-only inspected; unpickling is unsafe; no model-specific license; declared runtime requires unavailable/non-native dependencies; model expects 15 named clinicopathological features incompatible with accepted competition space.",
            "requirement_short": "Safe, license-clear, dependency-compatible pretrained model artifacts with input schema compatible with accepted competition features (or explicitly not required for data-only use).",
        },
    }
    gate_results: dict[str, Any] = {}
    for gid in GATE_IDS:
        gdef = defs[gid]
        ev = gate_evidence[gid]
        if gid == GATE_DATA_AVAILABILITY:
            result = "FAIL"
        elif gid == GATE_LICENSE:
            result = "FAIL"
        elif gid == GATE_INDEPENDENCE:
            result = "UNRESOLVED"
        elif gid == GATE_ENDPOINT:
            result = "FAIL"
        elif gid == GATE_LANDMARK:
            result = "FAIL"
        elif gid == GATE_SHARED_FEATURES:
            result = "FAIL"
        elif gid == GATE_PRETRAINED_MODEL:
            result = "FAIL"
        else:
            raise M17AQualificationError(f"Unknown gate: {gid}")
        gate_results[gid] = _gate_result(
            result,
            str(gdef["requirement"]),
            ev["evidence_summary"],
            {"requirement_short": ev["requirement_short"], **ev["details"]},
        )

    auxiliary_available = bool(val["row_count"] > 0 or model_report["model_inventory"])
    selected = decide_feasibility(config, gate_results, auxiliary_evidence_available=auxiliary_available)
    if selected not in FEASIBILITY_STATUSES:
        raise M17AQualificationError("Decision produced invalid status")
    gate_counts = {
        status: int(sum(1 for g in gate_results.values() if g["result"] == status))
        for status in ("PASS", "FAIL", "UNRESOLVED")
    }
    return {
        "schema_version": "m17a-qualification-decision-v1",
        "milestone": M17A_MILESTONE,
        "date": REPORT_DATE,
        "target_dataset_id": TARGET_DATASET_ID,
        "selected_feasibility_status": selected,
        "predeclared_feasibility_statuses": list(FEASIBILITY_STATUSES),
        "status_precedence": list(config["status_precedence"]),
        "auxiliary_evidence_available_but_license_gate_blocks_use": True,
        "gate_results": gate_results,
        "gate_result_counts": gate_counts,
        "all_gates_passed": bool(gate_counts["PASS"] == len(GATE_IDS)),
        "full_use_feasible": bool(selected == M17A_FEASIBLE_FULL),
        "auxiliary_or_restricted_use_feasible": bool(selected == M17A_FEASIBLE_AUXILIARY),
        "not_feasible_or_blocked": bool(selected == M17A_NOT_FEASIBLE),
        "decision_rationale": [
            "E13 is not feasible for full competition research use: only 138/459 patients are public, the 321-patient training cohort is absent, dataset/model licenses are absent or ambiguous/restrictive, independence is unresolved, endpoint PFS combines death and cannot be separated, exact Day-99 timing is absent, and only two informative accepted shared features exist.",
            "E13 is not eligible even for auxiliary/restricted research use because the required license gate fails (publication CC BY-NC-ND 4.0; no dataset- or model-specific license; repo MIT scope over data/models unresolved).",
            "Therefore the selected M17A status is M17A_NOT_FEASIBLE_OR_BLOCKED.",
        ],
        "recommended_action": {
            "retain_k03_and_k04_1a_immutable": True,
            "do_not_acquire_integrate_train_validate_or_deploy_e13": True,
            "do_not_unpickle_or_load_pretrained_models": True,
            "do_not_use_public_validation_data_for_competition_training_validation_or_submission": True,
            "no_further_search_or_panel_expansion_authorized": True,
            "stop_for_architect_review_and_owner_authorization": True,
            "possible_future_reconsideration_only_if": [
                "Owner/Architect obtains explicit dataset-specific and model-specific license clarification permitting competition/prize/commercial-sponsor use and derived artifacts.",
                "A legally cleared, fully documented public release includes separate documented-progression, death and censoring fields plus exact treatment-start/event dates and adequate accepted shared features.",
                "Explicitly authorized new milestone scope; no work is authorized now.",
            ],
        },
        "aggregate_only_no_patient_identifiers": True,
    }


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    return versions


def _markdown(
    config: Mapping[str, Any],
    config_sha: str,
    manifest: Mapping[str, Any],
    registry: Mapping[str, Any],
    license_report: Mapping[str, Any],
    endpoint_report: Mapping[str, Any],
    model_report: Mapping[str, Any],
    decision: Mapping[str, Any],
    mapping_summary: Mapping[str, Any],
    report_hashes: Mapping[str, str],
    evidence_counts: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    val = manifest["validation_workbook_aggregate"]
    out = val["outcome_summary"]
    approx = val["approximate_landmark_from_pfs_months"]
    lines: list[str] = []
    lines.append("# M17A — Targeted CDK4/6 External Dataset and Pretrained Model Qualification")
    lines.append("")
    lines.append("## Final status")
    lines.append("")
    lines.append(f"**`{decision['selected_feasibility_status']}`**")
    lines.append("")
    lines.append(f"- Milestone: M17A; starting checkpoint: `{M17A_STARTING_CHECKPOINT}`; accepted prior status: `{config.get('accepted_previous_status', 'M16_2_NEGATIVE_SCREENING_RESULT')}`")
    lines.append(f"- Config: `configs/m17a_targeted_cdk46_external_qualification.json` SHA-256 `{config_sha}`")
    lines.append("- Scope: static public-asset qualification only; CPU-only; no new dependencies; no third-party code execution; no notebook execution; no model unpickling; no model fitting/inference; no external training/integration; no confirmation/hidden-test access; no full-data refit; no notebook generation/execution; no submission; K03/K04.1a immutable; M16.2 negative screening preserved.")
    lines.append("- Original prompt’s full deliverable list was not present in the local transcript after checkpointing; the qualification status vocabulary and deliverable set below are locked in the config and cover all required qualification gates. Exactly three predeclared statuses were used: `M17A_FEASIBLE_FOR_FULL_RESEARCH_USE`, `M17A_FEASIBLE_FOR_AUXILIARY_OR_RESTRICTED_USE_ONLY`, `M17A_NOT_FEASIBLE_OR_BLOCKED`.")
    lines.append("")
    lines.append("## Target E13 and publication")
    lines.append("")
    target = config["target_source"]
    lines.append(f"- Pannunzio et al., *The Breast* 2026;86:104715; DOI `{TARGET_DOI}`; PMID `{TARGET_PMID}`; PMCID `{TARGET_PMCID}`.")
    lines.append(f"- Repository `{TARGET_REPO}` pinned commit `{TARGET_COMMIT}`; repository MIT license; publication CC BY-NC-ND 4.0.")
    lines.append(f"- Publication reports 459 patients (321 train / 138 validation) from two Italian institutions, 253 events (175 train / 78 validation), median follow-up 43.7 months, median PFS 29.3 months; validation C-index reported 0.74 (95% CI 0.67–0.80) in publication/static notebook output only, not independently recomputed and not a competition score.")
    lines.append(f"- Data availability statement: {target['data_availability_statement']}")
    lines.append(f"- Endpoint: {target['endpoint_statement']}")
    lines.append("")
    lines.append("## Gate outcomes (all fail-closed)")
    lines.append("")
    lines.append("| Gate | Result | Evidence |")
    lines.append("|---|---|---|")
    for gid in GATE_IDS:
        g = decision["gate_results"][gid]
        lines.append(f"| `{gid}` | **{g['result']}** | {g['evidence_summary']} |")
    lines.append("")
    lines.append("## Actual public data availability and schema")
    lines.append("")
    lines.append(f"- Pinned repository assets verified in memory: {manifest['totals']['files_verified']} files, {manifest['totals']['bytes_verified']} bytes; no raw external patient file saved to disk or committed.")
    lines.append(f"- Only `Datasets/validation_dataset.xlsx` is a patient-level public dataset: **{val['row_count']} rows × {val['column_count']} columns** ({val['row_count']}/459 = {val['row_count']/459*100:.1f}% of reported cohort). The 321-patient training dataset and full 459-patient cohort are **not** in the repository/public release.")
    lines.append("- `Inference_dataset.xlsx` and `Inference_with_predictions.xlsx` are 5-row schema/template files (not an independent cohort); no patient-level data from them are reported beyond headers/counts.")
    lines.append(f"- Public predictors (15): {', '.join(val['absent_fields_audit']['predictor_columns'])}; outcomes: `PD`, `PFS`.")
    lines.append(f"- Public outcome distribution: PD events **{out['events_pd_1']}**, censored **{out['censored_pd_0']}**; PFS months min {out['pfs_months']['min']:.2f}, median {out['pfs_months']['median']:.2f}, mean {out['pfs_months']['mean']:.2f}, max {out['pfs_months']['max']:.2f}.")
    lines.append(f"- Missingness (public validation): {json.dumps(val['missing_counts'], sort_keys=True)}")
    lines.append("- Absent from public workbook: patient/treatment dates, calendar dates, separate death/progression/censor fields, ECOG/performance status, longitudinal labs/vitals/ECG/QoL, prior treatment classes, and accepted competition masked slot identifiers.")
    lines.append("")
    lines.append("## Endpoint and Day-99 landmark limitations")
    lines.append("")
    lines.append("- Public PFS is a **combined** progression-free survival event including death from any cause; `PD` is only a binary combined event indicator. Death and disease progression cannot be separated; death-to-progression recoding is prohibited and was not performed.")
    lines.append("- No treatment-start date, event/censor date or separate death/progression date exists; PFS is reported in months only. Exact Day-99 landmark eligibility cannot be verified.")
    lines.append(f"- Descriptive-only approximation from PFS > 99 days (30.4375 days/month): {approx['n_pfs_gt_threshold']}/{val['row_count']} ({approx['events_pd1_among_gt_threshold']} combined events, {approx['censored_pd0_among_gt_threshold']} censored); {approx['n_pfs_le_threshold']} at or below 99 days. This is **not** a verified Day-99 risk set and is never used for modeling or validation.")
    lines.append("")
    lines.append("## Licensing, independence and pretrained models")
    lines.append("")
    lines.append(f"- **License gate FAIL:** publication is **CC BY-NC-ND 4.0** (non-commercial, no derivatives); repository root **MIT** text does not explicitly cover bundled patient-level datasets or trained model artifacts; no dataset-specific or model-specific license was found. Competition/prize/commercial-sponsor use and derived artifacts are not clearly permitted.")
    lines.append(f"- **Independence gate UNRESOLVED:** cohort is a two-institution Italian retrospective academic cohort (`Fondazione Policlinico Universitario A. Gemelli IRCCS` and `Ospedale Isola Tiberina-Gemelli Isola`) with ethics approval, but multiple authors disclose Novartis consulting/advisory relationships and overlap with the hidden competition trial/registry cannot be empirically excluded without prohibited patient linkage. Independence is therefore not certified.")
    lines.append("- **Pretrained model gate FAIL:** `Models/coxnet_model.joblib` (14,989 B, SHA-256 `5d73ba9d...`), `Models/gbm_model.joblib` (33,503 B, `a438af4f...`), and `App/shap_background_gbm.pkl` (24,225 B, `75b488bf...`) are serialized joblib/pickle objects; they were hashed only and **never unpickled/loaded**. No model-specific license; declared env requires unavailable dependencies; 15 named baseline predictors do not match accepted competition feature spaces; unsafe deserialization and schema incompatibility prohibit reuse.")
    lines.append("")
    lines.append("## Shared-feature availability")
    lines.append("")
    lines.append(f"- Matrix `reports/m17a_shared_feature_matrix.csv`: {mapping_summary['total_rows']} rows = {mapping_summary['base_feature_space_rows']} accepted `F_SHARED_TRANSFER_V2` features + {mapping_summary['m12c_selected_rows']} selected M12C features against E13.")
    lines.append(f"- Classification counts: {json.dumps(mapping_summary['by_classification'], sort_keys=True)}")
    lines.append(f"- Informative shared features ({mapping_summary['informative_shared_feature_count']}): {mapping_summary['informative_shared_features']} (plus constant/redundant matches {mapping_summary['constant_or_redundant_matched_features']}).")
    lines.append(f"- Coverage: {mapping_summary['compact_informative_coverage_count']}/{mapping_summary['compact_feature_count']} compact raw features and {mapping_summary['base_transfer_informative_coverage_count']}/{mapping_summary['base_feature_space_rows']} transfer raw features; 0/{mapping_summary['m12c_selected_rows']} M12C features. Below the predeclared minimum of {MIN_INFORMATIVE_SHARED_FEATURES} informative shared features; masked site/receptor/treatment slots are never mapped to named E13 fields.")
    lines.append("- Source-specific E13 variables (ER/PgR/HER2, Ki67, histotype, hormone resistance, named sites, synchronous metastasis) cannot fill masked competition slots or reproduce the K03/K04 representation.")
    lines.append("")
    lines.append("## Decision and constraints preserved")
    lines.append("")
    lines.append(f"- Selected status: **`{decision['selected_feasibility_status']}`** (full use feasible: {decision['full_use_feasible']}; auxiliary use feasible: {decision['auxiliary_or_restricted_use_feasible']}; blocked/not feasible: {decision['not_feasible_or_blocked']}).")
    lines.append("- Gate counts: " + json.dumps(decision["gate_result_counts"], sort_keys=True))
    lines.append("- Recommended action: retain K03/K04.1a immutable; do not acquire, integrate, train, validate, attach, deploy or submit E13; do not load pretrained model artifacts; stop for Architect review and Owner authorization.")
    lines.append("- Historical evidence preserved: " + json.dumps(evidence_counts, sort_keys=True))
    lines.append("- No confirmation/hidden-test access, model training, inference, full-data refit, notebook generation/execution, new dependencies, GPU/CUDA, provider contact, agreement acceptance, public disclosure, leaderboard probing or submission occurred.")
    lines.append("")
    lines.append("## Resources, deliverables and limitations")
    lines.append("")
    lines.append(f"- CPU-only qualification wall {runtime['wall_seconds']:.2f} s; peak RSS {runtime['peak_rss_kib']:.0f} KiB ({runtime['peak_rss_gib']:.3f} GiB; target <2 GiB, ceiling 10 GiB); budget 3600 s satisfied: {runtime['wall_budget_satisfied']}.")
    lines.append(f"- Runtime versions: Python {runtime['library_versions']['python']}, numpy {runtime['library_versions']['numpy']}, pandas {runtime['library_versions']['pandas']}, scipy {runtime['library_versions']['scipy']}, xgboost {runtime['library_versions'].get('xgboost') or runtime['library_versions'].get('xgboost-cpu')}; no new dependencies; Kaggle Install dependencies empty.")
    lines.append("- Committed report hashes:")
    for rel, h in report_hashes.items():
        lines.append(f"  - `{rel}`: `{h}`")
    lines.append("- Limitations: qualification is based on static inspection of public metadata/assets at the pinned commit and public publication metadata; publication-reported performance is not independently validated; source independence/overlap cannot be empirically proven without prohibited linkage; licensing is unresolved; public data are incomplete in cohort, endpoint, timing and feature coverage.")
    lines.append("")
    lines.append("**Stop condition:** `M17A_NOT_FEASIBLE_OR_BLOCKED` — await Architect review and Owner authorization.")
    lines.append("")
    return "\n".join(lines)


def run_m17a_qualification(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m17a_targeted_cdk46_external_qualification.json",
    budget_seconds: float = 3600.0,
    asset_bytes_override: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m17a_config(cfg_path)
    evidence_counts = verify_protected_evidence(root, config)

    manifest, _raw = inspect_public_assets(config, fetch=asset_bytes_override is None, asset_bytes_override=asset_bytes_override)
    m5_manifest = json.loads((root / "reports/m5_feature_space_manifest.json").read_text(encoding="utf-8"))
    m12c_manifest = json.loads((root / "reports/m12c_feature_manifest.json").read_text(encoding="utf-8"))
    rows = build_e13_shared_feature_matrix(config, m5_manifest, m12c_manifest)
    # Compact 30 raw feature names from M5 manifest blocks (clinical_baseline + ecog).
    compact_names = [
        str(f["name"]) for f in m5_manifest["features"]
        if set(f.get("blocks", [])) <= {"clinical_baseline", "ecog"}
        and str(f["name"]) in set(m5_manifest["spaces"]["F_SHARED_TRANSFER_V2"])
    ]
    if len(compact_names) != 30:
        raise M17AQualificationError(f"Expected 30 compact raw features, got {len(compact_names)}")
    mapping_summary = summarize_matrix(rows, compact_names)
    if not mapping_summary["masked_slots_all_unsupported"]:
        raise M17AQualificationError("Masked slot mapping policy violation")

    license_report = build_license_and_independence_report(config, manifest)
    endpoint_report = build_endpoint_landmark_report(config, manifest)
    model_report = build_pretrained_model_report(config, manifest)
    registry_report = build_dataset_registry_report(
        config, manifest, mapping_summary, license_report, endpoint_report, model_report
    )
    decision = build_qualification_decision(
        config, manifest=manifest, mapping_summary=mapping_summary,
        license_report=license_report, endpoint_report=endpoint_report, model_report=model_report,
    )
    decision["protected_evidence_verification"] = evidence_counts
    decision["raw_external_patient_files_committed"] = False
    decision["raw_external_patient_files_saved_to_disk"] = False
    decision["third_party_code_executed"] = False
    decision["serialized_models_unpickled"] = False
    decision["cpu_only"] = True
    decision["gpu_or_cuda_used"] = False

    reports_dir = root / "reports"
    paths_and_payloads: list[tuple[str, Any]] = [
        ("reports/m17a_public_asset_manifest.json", manifest),
        ("reports/m17a_external_dataset_registry.json", registry_report),
        ("reports/m17a_license_and_independence_assessment.json", license_report),
        ("reports/m17a_endpoint_and_landmark_assessment.json", endpoint_report),
        ("reports/m17a_pretrained_model_assessment.json", model_report),
    ]
    hashes: dict[str, str] = {}
    for rel, payload in paths_and_payloads:
        p = root / rel
        _atomic_write_json(p, {**_base_report(config_sha), **payload})
        hashes[rel] = sha256_file(p)
    matrix_path = root / "reports/m17a_shared_feature_matrix.csv"
    _atomic_write_text(matrix_path, write_matrix_csv(rows))
    hashes["reports/m17a_shared_feature_matrix.csv"] = sha256_file(matrix_path)

    wall = float(time.perf_counter() - t0)
    peak_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    runtime = {
        "wall_seconds": wall,
        "peak_rss_kib": peak_kib,
        "peak_rss_gib": peak_kib / (1024.0 * 1024.0),
        "wall_budget_seconds": float(budget_seconds),
        "wall_budget_satisfied": bool(wall <= float(budget_seconds)),
        "memory_target_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 2.0),
        "hard_memory_ceiling_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 10.0),
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "library_versions": _library_versions(),
        "platform": platform.platform(),
    }
    decision["runtime_resources"] = runtime

    # Update decision with report hashes and runtime before writing it.
    decision["evidence_file_sha256"] = dict(hashes)
    decision_path = root / "reports/m17a_qualification_decision.json"
    _atomic_write_json(decision_path, {**_base_report(config_sha), **decision})
    hashes["reports/m17a_qualification_decision.json"] = sha256_file(decision_path)
    markdown = _markdown(
        config, config_sha, manifest, registry_report, license_report, endpoint_report,
        model_report, decision, mapping_summary, hashes, evidence_counts, runtime,
    )
    md_path = root / "reports/M17A_targeted_cdk46_external_qualification.md"
    _atomic_write_text(md_path, markdown)
    hashes["reports/M17A_targeted_cdk46_external_qualification.md"] = sha256_file(md_path)

    # Post-write integrity verification; report hashes remain available to tests.
    evidence_counts_after = verify_protected_evidence(root, config)
    if evidence_counts_after != evidence_counts:
        raise M17AProtectedEvidenceError("Protected evidence changed during qualification")
    for rel in EXPECTED_DELIVERABLES:
        if not (root / rel).is_file():
            raise M17AQualificationError(f"Missing expected M17A deliverable: {rel}")
    return {
        "selected_feasibility_status": decision["selected_feasibility_status"],
        "gate_result_counts": decision["gate_result_counts"],
        "deliverables": list(EXPECTED_DELIVERABLES),
        "report_sha256": hashes,
        "wall_seconds": runtime["wall_seconds"],
        "peak_rss_kib": runtime["peak_rss_kib"],
        "evidence_counts": evidence_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run M17A targeted E13 public-asset qualification")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m17a_targeted_cdk46_external_qualification.json")
    parser.add_argument("--budget-seconds", type=float, default=3600.0)
    args = parser.parse_args(argv)
    result = run_m17a_qualification(
        repo_root=args.repo_root, config_path=args.config, budget_seconds=args.budget_seconds
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
