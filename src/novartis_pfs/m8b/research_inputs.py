"""Externalized static research metadata dataset preparation and verification.

The research notebooks load static configuration, validation and manifest
metadata from a private Kaggle input dataset instead of embedding large text
payloads in notebook cells. The preparation directory preserves the exact
authoritative repository bytes and relative paths.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

RESEARCH_INPUT_DATASET_SCHEMA = "m8b-research-input-dataset-v1"
RESEARCH_INPUT_PREPARATION_DIR = "kaggle_datasets/m8b-research-inputs"
RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT = "/kaggle/input/datasets/procton/m8b-research-inputs"
RESEARCH_INPUT_ROOT_OVERRIDE_ENV = "M8B_RESEARCH_INPUT_ROOT"
RESEARCH_INPUT_MANIFEST_REPORT_PATH = "reports/m8b_research_input_dataset_manifest.json"
RESEARCH_INPUT_FILES: tuple[tuple[str, str], ...] = (
    ("configs/m8b_gpu_research.json", "static_locked_research_configuration"),
    ("reports/m8b_kaggle_input_manifest.json", "static_kaggle_attachment_manifest"),
    ("configs/m3_validation.json", "static_locked_m3_validation_configuration"),
    ("reports/m8b_locked_m3_validation_reference.json", "static_frozen_m3_validation_reference"),
    ("reports/m3_robustness_protocol.json", "static_frozen_m3_robustness_protocol"),
    ("reports/m2_feature_audit.csv", "static_feature_audit_metadata"),
)
RESEARCH_INPUT_RELATIVE_PATHS: tuple[str, ...] = tuple(path for path, _role in RESEARCH_INPUT_FILES)


class ResearchInputError(RuntimeError):
    """Invalid or missing externalized research metadata."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_research_input_records(
    repo_root: str | Path,
    relative_paths: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    root = Path(repo_root).resolve()
    wanted = list(RESEARCH_INPUT_RELATIVE_PATHS if relative_paths is None else relative_paths)
    roles = {path: role for path, role in RESEARCH_INPUT_FILES}
    records: list[dict[str, Any]] = []
    for relative in wanted:
        rel = str(relative).replace("\\", "/")
        if rel not in roles:
            raise ResearchInputError(f"Unlisted research input metadata file: {rel}")
        path = root / rel
        if not path.is_file():
            raise ResearchInputError(f"Missing authoritative research input metadata file: {path}")
        raw = path.read_bytes()
        records.append(
            {
                "relative_path": rel,
                "repo_path": rel,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "content_class": roles[rel],
                "contains_raw_patient_data": False,
                "contains_patient_identifiers": False,
                "contains_model_weights": False,
                "contains_python_source": False,
            }
        )
    return records


def build_research_input_manifest(
    repo_root: str | Path,
    *,
    relative_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    records = collect_research_input_records(repo_root, relative_paths)
    return {
        "schema_version": RESEARCH_INPUT_DATASET_SCHEMA,
        "preparation_directory": RESEARCH_INPUT_PREPARATION_DIR,
        "default_kaggle_attachment_root": RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
        "override_env": RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
        "dataset_file_count": len(records),
        "files": records,
        "safety_policy": {
            "preserve_exact_bytes_and_relative_paths": True,
            "contains_raw_patient_data": False,
            "contains_patient_identifiers": False,
            "contains_model_weights": False,
            "contains_python_source": False,
            "private_owner_dataset_only": True,
        },
        "loading_contract": {
            "notebook_default_root": RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
            "notebook_override_env": RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
            "verification": "Each file's exact size_bytes and SHA-256 from notebook-pinned manifest must match before reading/use; missing/corrupted/modified files fail loudly.",
            "notebook_input_use": {
                "notebooks/research/m8b_gpu_preflight.ipynb": list(RESEARCH_INPUT_RELATIVE_PATHS),
                "notebooks/research/m8b_gpu_foundation_screening.ipynb": list(RESEARCH_INPUT_RELATIVE_PATHS),
                "notebooks/research/m8b_gpu_stage_c_validation.ipynb": list(RESEARCH_INPUT_RELATIVE_PATHS),
                "notebooks/research/m8b_gpu_stage_d_robustness.ipynb": list(RESEARCH_INPUT_RELATIVE_PATHS),
            },
            "owner_upload_steps": [
                "Prepare exact-byte copies with `python scripts/build_m8b_reports.py` (materializes `kaggle_datasets/m8b-research-inputs` and verifies every file against this manifest).",
                "Create or update a private Owner-controlled Kaggle dataset containing the exact relative paths and contents listed above (never make it public).",
                "Attach the private dataset to each research notebook so its contents mount at the default root `/kaggle/input/datasets/procton/m8b-research-inputs` (or set `M8B_RESEARCH_INPUT_ROOT` for an alternative/local mount).",
                "Do not include raw patient data, patient identifiers, model weights, credentials or Python source in this dataset. Model weights remain in the separate approved-model dataset `/kaggle/input/datasets/procton/m8b-approved-models`.",
            ],
            "externalized_notebooks": [
                "notebooks/research/m8b_gpu_preflight.ipynb",
                "notebooks/research/m8b_gpu_foundation_screening.ipynb",
                "notebooks/research/m8b_gpu_stage_c_validation.ipynb",
                "notebooks/research/m8b_gpu_stage_d_robustness.ipynb",
            ],
        },
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare_research_input_dataset(
    repo_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    relative_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Materialize exact-byte static metadata in the Kaggle dataset prep directory."""

    root = Path(repo_root).resolve()
    out_root = Path(output_dir) if output_dir is not None else root / RESEARCH_INPUT_PREPARATION_DIR
    if not out_root.is_absolute():
        out_root = root / out_root
    manifest_file = Path(manifest_path) if manifest_path is not None else root / RESEARCH_INPUT_MANIFEST_REPORT_PATH
    if not manifest_file.is_absolute():
        manifest_file = root / manifest_file
    manifest = build_research_input_manifest(root, relative_paths=relative_paths)
    expected_paths = set()
    for item in manifest["files"]:
        rel = item["relative_path"]
        expected_paths.add(rel)
        src = root / rel
        dst = out_root / rel
        raw = src.read_bytes()
        if len(raw) != int(item["size_bytes"]) or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ResearchInputError(f"Authoritative research input changed during preparation: {rel}")
        _atomic_write_bytes(dst, raw)
        if dst.read_bytes() != raw:
            raise ResearchInputError(f"Prepared research input bytes differ from authoritative source: {rel}")
    # Remove stale files only within generated dataset metadata subdirectories? Do not delete unknown owner files;
    # reject unexpected regular files to preserve an exact dataset manifest.
    for path in sorted(out_root.rglob("*")):
        if path.is_file() or path.is_symlink():
            rel = path.relative_to(out_root).as_posix()
            if rel not in expected_paths:
                raise ResearchInputError(
                    f"Unexpected extra file in research input preparation directory: {rel}. "
                    f"Prepare into a clean directory matching the exact manifest."
                )
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_research_input_dataset(
    repo_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    out_root = Path(output_dir) if output_dir is not None else root / RESEARCH_INPUT_PREPARATION_DIR
    if not out_root.is_absolute():
        out_root = root / out_root
    manifest_file = Path(manifest_path) if manifest_path is not None else root / RESEARCH_INPUT_MANIFEST_REPORT_PATH
    if not manifest_file.is_absolute():
        manifest_file = root / manifest_file
    if not manifest_file.is_file():
        raise ResearchInputError(f"Research input dataset manifest missing: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != RESEARCH_INPUT_DATASET_SCHEMA:
        raise ResearchInputError("Research input dataset manifest schema mismatch")
    current = build_research_input_manifest(root, relative_paths=[item["relative_path"] for item in manifest.get("files", [])])
    if manifest.get("files") != current["files"]:
        raise ResearchInputError("Research input dataset manifest differs from authoritative repository files")
    expected = {item["relative_path"]: item for item in manifest["files"]}
    for rel, item in expected.items():
        src = root / rel
        dst = out_root / rel
        if not src.is_file() or not dst.is_file():
            raise ResearchInputError(f"Prepared research input metadata file missing: {rel}")
        raw_src = src.read_bytes()
        raw_dst = dst.read_bytes()
        if raw_src != raw_dst:
            raise ResearchInputError(f"Prepared research input metadata file is not byte-identical: {rel}")
        if len(raw_dst) != int(item["size_bytes"]) or hashlib.sha256(raw_dst).hexdigest() != item["sha256"]:
            raise ResearchInputError(f"Prepared research input metadata fingerprint mismatch: {rel}")
    actual_files = {p.relative_to(out_root).as_posix() for p in out_root.rglob("*") if p.is_file() or p.is_symlink()}
    if actual_files != set(expected):
        raise ResearchInputError(
            f"Research input preparation directory file set differs from exact manifest: "
            f"extra={sorted(actual_files - set(expected))}, missing={sorted(set(expected) - actual_files)}"
        )
    return {"status": "PASS", "manifest_path": str(manifest_file), "preparation_directory": str(out_root), "file_count": len(expected)}
