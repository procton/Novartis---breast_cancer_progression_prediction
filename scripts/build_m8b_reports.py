#!/usr/bin/env python3
"""Build M8B.1 manifests, deterministic research notebooks/provenance and readiness reports."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.m8b.config import load_m8b_config, sha256_file  # noqa: E402
from novartis_pfs.m8b.notebook import (  # noqa: E402
    build_gpu_preflight_notebook,
    build_gpu_screening_notebook,
    build_gpu_stage_c_validation_notebook,
    build_gpu_stage_d_robustness_notebook,
    verify_research_notebook_policy,
    verify_research_notebook_provenance,
)
from novartis_pfs.m8b.provenance import (  # noqa: E402
    build_campaign_plan_markdown,
    build_dependency_manifest,
    build_kaggle_input_manifest,
    build_m8b_1d_2_kaggle_kernel_size_hotfix_report_markdown,
    build_model_provenance_registry,
    build_kaggle_native_runtime_alignment_report_markdown,
    build_model_asset_resolution_report_markdown,
    build_m8b_1d_accelerated_gpu_research_report_markdown,
    build_readiness_markdown,
    write_json_report,
)
from novartis_pfs.m8b.research_inputs import (  # noqa: E402
    prepare_research_input_dataset,
    verify_research_input_dataset,
)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test-summary", default="Local verification summary recorded in docs/STATUS.md.")
    args = parser.parse_args()
    config_path = REPO_ROOT / "configs" / "m8b_gpu_research.json"
    config, config_sha = load_m8b_config(config_path)
    reports = config["reports"]
    provenance_registry = build_model_provenance_registry(config, config_sha)
    write_json_report(REPO_ROOT / reports["provenance_registry"], provenance_registry)
    dependency_manifest = build_dependency_manifest(config, config_sha)
    write_json_report(REPO_ROOT / reports["dependency_manifest"], dependency_manifest)
    input_manifest = build_kaggle_input_manifest(config, config_sha)
    write_json_report(REPO_ROOT / reports["input_manifest"], input_manifest)

    # Build a trimmed locked M3 validation reference (aggregate only; omits raw test-file hashes)
    # used inside the readable screening notebook source; source manifest SHA-256 is pinned.
    import json as _json
    from novartis_pfs.m8b.config import sha256_file as _sha256_file
    m3_manifest_path = REPO_ROOT / "reports" / "m3_fold_manifest.json"
    m3_manifest = _json.loads(m3_manifest_path.read_text(encoding="utf-8"))
    locked_ref = {
        "schema_version": "m8b-locked-m3-validation-reference-v1",
        "source_m3_manifest_path": "reports/m3_fold_manifest.json",
        "source_m3_manifest_sha256": _sha256_file(m3_manifest_path),
        "confirmation_partition": m3_manifest["confirmation_partition"],
        "repeats": m3_manifest["repeats"],
        "split_fingerprints": m3_manifest["split_fingerprints"],
        "inner_seed_derivation": m3_manifest["inner_seed_derivation"],
        "cohort": m3_manifest["cohort"],
        "configuration": m3_manifest["configuration"],
        "invariant_checks": m3_manifest["invariant_checks"],
        "record_columns_never_split": m3_manifest["record_columns_never_split"],
        "split_fingerprints_format": m3_manifest["split_fingerprints_format"],
    }
    (REPO_ROOT / "reports" / "m8b_locked_m3_validation_reference.json").write_text(
        _json.dumps(locked_ref, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    research_input_dataset = prepare_research_input_dataset(REPO_ROOT)
    input_dataset_verify = verify_research_input_dataset(REPO_ROOT)

    preflight_prov = build_gpu_preflight_notebook(repo_root=REPO_ROOT)
    screening_prov = build_gpu_screening_notebook(repo_root=REPO_ROOT)
    stage_c_prov = build_gpu_stage_c_validation_notebook(repo_root=REPO_ROOT)
    stage_d_prov = build_gpu_stage_d_robustness_notebook(repo_root=REPO_ROOT)
    preflight_nb = REPO_ROOT / config["notebooks"]["preflight"]["path"]
    screening_nb = REPO_ROOT / config["notebooks"]["screening"]["path"]
    stage_c_nb = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_stage_c_validation.ipynb"
    stage_d_nb = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_stage_d_robustness.ipynb"
    preflight_prov_path = REPO_ROOT / config["notebooks"]["preflight"]["provenance_path"]
    screening_prov_path = REPO_ROOT / config["notebooks"]["screening"]["provenance_path"]
    stage_c_prov_path = REPO_ROOT / "reports" / "m8b_gpu_stage_c_validation_notebook_provenance.json"
    stage_d_prov_path = REPO_ROOT / "reports" / "m8b_gpu_stage_d_robustness_notebook_provenance.json"
    for nb, prov in (
        (preflight_nb, preflight_prov_path),
        (screening_nb, screening_prov_path),
        (stage_c_nb, stage_c_prov_path),
        (stage_d_nb, stage_d_prov_path),
    ):
        verify_research_notebook_policy(nb)
        verify_research_notebook_provenance(nb, prov, repo_root=REPO_ROOT)

    campaign_plan = build_campaign_plan_markdown(config, config_sha)
    (REPO_ROOT / reports["campaign_plan"]).write_text(campaign_plan + "\n", encoding="utf-8")
    research_input_manifest_path = REPO_ROOT / "reports" / "m8b_research_input_dataset_manifest.json"
    artifact_hashes = {
        "configs/m8b_gpu_research.json": sha256_file(config_path),
        "notebooks/research/m8b_gpu_preflight.ipynb": sha256_file(preflight_nb),
        "notebooks/research/m8b_gpu_foundation_screening.ipynb": sha256_file(screening_nb),
        "notebooks/research/m8b_gpu_stage_c_validation.ipynb": sha256_file(stage_c_nb),
        "notebooks/research/m8b_gpu_stage_d_robustness.ipynb": sha256_file(stage_d_nb),
        "reports/m8b_gpu_preflight_notebook_provenance.json": sha256_file(preflight_prov_path),
        "reports/m8b_gpu_foundation_screening_notebook_provenance.json": sha256_file(screening_prov_path),
        "reports/m8b_gpu_stage_c_validation_notebook_provenance.json": sha256_file(stage_c_prov_path),
        "reports/m8b_gpu_stage_d_robustness_notebook_provenance.json": sha256_file(stage_d_prov_path),
        "reports/m8b_research_input_dataset_manifest.json": sha256_file(research_input_manifest_path),
        "reports/m8b_model_provenance_registry.json": sha256_file(REPO_ROOT / reports["provenance_registry"]),
        "reports/m8b_gpu_dependency_manifest.json": sha256_file(REPO_ROOT / reports["dependency_manifest"]),
        "reports/m8b_kaggle_input_manifest.json": sha256_file(REPO_ROOT / reports["input_manifest"]),
    }
    runtime_alignment = build_kaggle_native_runtime_alignment_report_markdown(
        config,
        config_sha,
        artifact_hashes=artifact_hashes,
        test_summary=args.test_summary,
    )
    # Preserve accepted M8B.1b report unchanged (historical evidence); do not overwrite it.
    if not (REPO_ROOT / reports["kaggle_native_runtime_alignment"]).is_file():
        (REPO_ROOT / reports["kaggle_native_runtime_alignment"]).write_text(runtime_alignment + "\n", encoding="utf-8")
    artifact_hashes["reports/M8B_1b_kaggle_native_runtime_alignment.md"] = sha256_file(
        REPO_ROOT / reports["kaggle_native_runtime_alignment"]
    )
    model_asset_report = build_model_asset_resolution_report_markdown(
        config,
        config_sha,
        artifact_hashes=artifact_hashes,
        test_summary=args.test_summary,
    )
    # Preserve accepted M8B.1c report unchanged (historical evidence); do not overwrite it.
    if not (REPO_ROOT / reports["model_asset_resolution"]).is_file():
        (REPO_ROOT / reports["model_asset_resolution"]).write_text(model_asset_report + "\n", encoding="utf-8")
    artifact_hashes["reports/M8B_1c_model_asset_resolution.md"] = sha256_file(
        REPO_ROOT / reports["model_asset_resolution"]
    )
    accelerated_report = build_m8b_1d_accelerated_gpu_research_report_markdown(
        config,
        config_sha,
        artifact_hashes=artifact_hashes,
        test_summary=args.test_summary,
    )
    (REPO_ROOT / reports["accelerated_gpu_research"]).write_text(accelerated_report + "\n", encoding="utf-8")
    hotfix_report = build_m8b_1d_2_kaggle_kernel_size_hotfix_report_markdown(
        config,
        config_sha,
        notebook_provenance={
            "preflight": preflight_prov,
            "screening": screening_prov,
            "stage_c_validation": stage_c_prov,
            "stage_d_robustness": stage_d_prov,
        },
        research_input_manifest=research_input_dataset,
        artifact_hashes=artifact_hashes,
        test_summary=args.test_summary,
    )
    hotfix_report_path = REPO_ROOT / "reports" / "M8B_1d_2_kaggle_kernel_size_hotfix.md"
    hotfix_report_path.write_text(hotfix_report + "\n", encoding="utf-8")
    artifact_hashes["reports/M8B_1d_2_kaggle_kernel_size_hotfix.md"] = sha256_file(hotfix_report_path)
    readiness = build_readiness_markdown(
        config,
        config_sha,
        notebook_provenance={
            "preflight": preflight_prov,
            "screening": screening_prov,
            "stage_c_validation": stage_c_prov,
            "stage_d_robustness": stage_d_prov,
        },
        artifact_hashes=artifact_hashes,
        test_summary=args.test_summary,
    )
    (REPO_ROOT / reports["readiness"]).write_text(readiness + "\n", encoding="utf-8")
    print("M8B reports built:")
    print(f"config_sha256={config_sha}")
    print(f"research_input_dataset_verification={input_dataset_verify['status']}")
    for name, digest in sorted(artifact_hashes.items()):
        print(f"{digest}  {name}")
    print(
        "notebook_sizes_bytes="
        f"preflight:{preflight_prov['notebook_size_bytes']} "
        f"screening:{screening_prov['notebook_size_bytes']} "
        f"stage_c:{stage_c_prov['notebook_size_bytes']} "
        f"stage_d:{stage_d_prov['notebook_size_bytes']}"
    )
    print(
        "code_source_size_bytes="
        f"preflight:{preflight_prov['code_source_size_bytes']} "
        f"screening:{screening_prov['code_source_size_bytes']} "
        f"stage_c:{stage_c_prov['code_source_size_bytes']} "
        f"stage_d:{stage_d_prov['code_source_size_bytes']}"
    )
    print(f"notebook_cells=preflight:{preflight_prov['cell_counts']} screening:{screening_prov['cell_counts']} stage_c:{stage_c_prov['cell_counts']} stage_d:{stage_d_prov['cell_counts']}")
    print(
        "source_defs="
        f"preflight:{preflight_prov['source_provenance']['source_definition_count']} "
        f"screening:{screening_prov['source_provenance']['source_definition_count']} "
        f"stage_c:{stage_c_prov['source_provenance']['source_definition_count']} "
        f"stage_d:{stage_d_prov['source_provenance']['source_definition_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
