"""M12A audit runner: fail-closed integrity verification and deterministic report generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m12a.config import (
    M12A_EXPECTED_DELIVERABLES,
    load_m12a_config,
    sha256_file,
)
from novartis_pfs.m12a.support import (
    ELIGIBILITY_COLUMNS,
    HARMONIZATION_COLUMNS,
    M12ASupportError,
    build_augmentation_feasibility,
    build_external_registry,
    build_harmonization_matrix,
    build_markdown_report,
    build_stage_a_audit,
    build_validation_protocol,
    canonical_json,
    eligibility_rows,
    write_csv,
)


@dataclass
class M12AAuditResult:
    repo_root: Path
    config_path: Path
    config_sha256: str
    deliverables: dict[str, str]
    protected_files_verified: int
    raw_csvs_verified: int
    private_artifacts_verified: int
    stop_condition: str


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def verify_protected_evidence(repo_root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integrity = config["integrity_requirements"]
    protected = integrity["preserved_tracked_files_sha256"]
    missing: list[str] = []
    mismatches: list[str] = []
    for rel, expected in protected.items():
        path = repo_root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        if sha256_file(path) != expected:
            mismatches.append(rel)
    if missing or mismatches:
        raise M12ASupportError(
            f"M12A protected evidence integrity failure: missing={len(missing)} mismatched={len(mismatches)} "
            f"(first examples: {(missing + mismatches)[:5]})"
        )
    raw = integrity["raw_csv_files_sha256"]
    if len(raw) != 19:
        raise M12ASupportError("Raw competition CSV hash list must contain exactly 19 files")
    for rel, expected in raw.items():
        path = repo_root / rel
        if not path.is_file() or sha256_file(path) != expected:
            raise M12ASupportError(f"Raw competition CSV integrity failure: {rel}")
    private = integrity.get("private_confirmation_artifacts_sha256", {})
    private_verified = 0
    for rel, expected in private.items():
        path = repo_root / rel
        if path.is_file():
            if sha256_file(path) != expected:
                raise M12ASupportError(f"Private confirmation artifact integrity failure: {rel}")
            private_verified += 1
    if (repo_root / "submission.csv").exists():
        raise M12ASupportError("Repository-root submission.csv must not exist")
    return {
        "protected_files_verified": len(protected),
        "raw_csvs_verified": len(raw),
        "private_artifacts_verified": private_verified,
    }


def run_m12a_audit(
    repo_root: Path | str | None = None,
    config_path: Path | str | None = None,
) -> M12AAuditResult:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    cfg_path = Path(config_path) if config_path is not None else root / "configs" / "m12a_data_centric_research.json"
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m12a_config(cfg_path)
    counts = verify_protected_evidence(root, config)

    stage_a = build_stage_a_audit(root, config)
    registry = build_external_registry(config)
    harmonization = build_harmonization_matrix(config)
    augmentation = build_augmentation_feasibility(root, config)
    validation = build_validation_protocol(root, config)
    for payload in (stage_a, registry, harmonization, augmentation, validation):
        payload["config_sha256"] = config_sha

    report_paths = {
        "stage_a": root / "reports" / "m12a_existing_data_opportunity_audit.json",
        "registry": root / "reports" / "m12a_external_dataset_registry.json",
        "eligibility": root / "reports" / "m12a_external_data_eligibility.csv",
        "harmonization": root / "reports" / "m12a_clinical_harmonization_matrix.csv",
        "augmentation": root / "reports" / "m12a_augmentation_feasibility.json",
        "validation": root / "reports" / "m12a_validation_protocol.json",
    }
    _write_text(report_paths["stage_a"], canonical_json(stage_a))
    _write_text(report_paths["registry"], canonical_json(registry))
    _write_text(report_paths["augmentation"], canonical_json(augmentation))
    _write_text(report_paths["validation"], canonical_json(validation))
    write_csv(report_paths["eligibility"], eligibility_rows(config), ELIGIBILITY_COLUMNS)
    write_csv(report_paths["harmonization"], harmonization["matrix_rows"], HARMONIZATION_COLUMNS)

    deliverable_hashes = {
        "reports/m12a_existing_data_opportunity_audit.json": sha256_file(report_paths["stage_a"]),
        "reports/m12a_external_dataset_registry.json": sha256_file(report_paths["registry"]),
        "reports/m12a_external_data_eligibility.csv": sha256_file(report_paths["eligibility"]),
        "reports/m12a_clinical_harmonization_matrix.csv": sha256_file(report_paths["harmonization"]),
        "reports/m12a_augmentation_feasibility.json": sha256_file(report_paths["augmentation"]),
        "reports/m12a_validation_protocol.json": sha256_file(report_paths["validation"]),
    }
    md_path = root / "reports" / "M12A_data_centric_research_audit.md"
    md_text = build_markdown_report(
        config=config,
        config_sha=config_sha,
        stage_a=stage_a,
        registry=registry,
        harmonization=harmonization,
        augmentation=augmentation,
        validation=validation,
        deliverable_hashes=deliverable_hashes,
    )
    _write_text(md_path, md_text)
    deliverables = {
        "configs/m12a_data_centric_research.json": config_sha,
        **deliverable_hashes,
        "reports/M12A_data_centric_research_audit.md": sha256_file(md_path),
    }
    missing_expected = [rel for rel in M12A_EXPECTED_DELIVERABLES if rel not in deliverables]
    if missing_expected:
        raise M12ASupportError(f"Missing M12A deliverables: {missing_expected}")
    return M12AAuditResult(
        repo_root=root,
        config_path=cfg_path,
        config_sha256=config_sha,
        deliverables=deliverables,
        protected_files_verified=counts["protected_files_verified"],
        raw_csvs_verified=counts["raw_csvs_verified"],
        private_artifacts_verified=counts["private_artifacts_verified"],
        stop_condition=config["decision"]["stop_condition"],
    )
