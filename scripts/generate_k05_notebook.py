#!/usr/bin/env python3
"""Generate and verify the deterministic human-readable K05 Kaggle notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.deployment.k03_pipeline import sha256_bytes, sha256_file
from novartis_pfs.deployment.k05_notebook import (
    build_k05_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.m25.release_inventory import (
    K05_EXPECTED_NOTEBOOK_SHA256,
    K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
    K05_RELEASE_NOTEBOOK_PATH,
)
from novartis_pfs.deployment.k05_pipeline import K05_SCIENTIFIC_DEFINITION_SHA256, load_k05_config


def verify_provenance(root: Path, notebook_path: Path, provenance_path: Path) -> dict[str, Any]:
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    issues: list[str] = []
    notebook_sha = sha256_file(notebook_path)
    if prov["notebook_sha256"] != notebook_sha:
        issues.append("notebook_sha256 mismatch")
    if prov["notebook_size_bytes"] != notebook_path.stat().st_size:
        issues.append("notebook_size_bytes mismatch")
    if prov["cell_counts"]["total"] != len(cells
        ) or prov["cell_counts"]["markdown"] != sum(1 for c in cells if c["cell_type"] == "markdown") or prov["cell_counts"]["code"] != len(code_cells):
        issues.append("cell counts mismatch")
    if any(c.get("outputs") for c in code_cells) or any(c.get("execution_count") is not None for c in code_cells):
        issues.append("stored outputs/execution counts present")
    scan = validate_readable_notebook_cells(cells)
    if not scan["no_prohibited_source_mechanisms"]:
        issues.append("readable source validation failed")
    # Verify every exported definition against the current repository source.
    source_files_ok = True
    definitions_ok = True
    cell_mappings_ok = True
    seen_cells = {c.get("id"): (i, c) for i, c in enumerate(cells)}
    for entry in prov["source_definitions"]:
        src_path = root / entry["source_file"]
        if sha256_file(src_path) != entry["source_file_sha256"]:
            source_files_ok = False
        lines = src_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(lines[entry["source_line_start"] - 1 : entry["source_line_end"]])
        if hashlib.sha256(snippet.encode("utf-8")).hexdigest() != entry["source_definition_sha256"]:
            definitions_ok = False
        mapping = seen_cells.get(entry["notebook_cell_id"])
        if mapping is None or mapping[0] != entry["notebook_cell_index"] or mapping[1].get("cell_type") != "code":
            cell_mappings_ok = False
        else:
            cell_text = "".join(mapping[1].get("source", []))
            if snippet not in cell_text:
                cell_mappings_ok = False
    if not source_files_ok:
        issues.append("source file hash mismatch")
    if not definitions_ok:
        issues.append("source definition hash mismatch")
    if not cell_mappings_ok:
        issues.append("cell mapping/source snippet mismatch")
    return {
        "notebook_sha256": notebook_sha,
        "notebook_size_bytes": notebook_path.stat().st_size,
        "provenance_sha256": sha256_file(provenance_path),
        "source_files_verified_against_repo": bool(source_files_ok),
        "source_definitions_verified_against_repo": bool(definitions_ok),
        "cell_mappings_verified": bool(cell_mappings_ok),
        "readable_source_scan_passed": bool(scan["no_prohibited_source_mechanisms"]),
        "stored_outputs_or_execution_counts_present": False,
        "issues": issues,
        "status": "PASS" if not issues else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(ROOT))
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    t0 = time.perf_counter()
    notebook_path = root / K05_RELEASE_NOTEBOOK_PATH
    provenance_path = root / "reports/k05_notebook_provenance.json"
    config_path = root / "configs/k05_experimental_calibration.json"
    config, config_sha = load_k05_config(config_path)
    if config["scientific_definition_sha256"] != K05_SCIENTIFIC_DEFINITION_SHA256:
        raise RuntimeError("K05 scientific definition mismatch before notebook generation")
    gen_start = time.perf_counter()
    provenance = build_k05_notebook(
        repo_root=root,
        config_path=config_path,
        notebook_path=notebook_path,
        provenance_path=provenance_path,
    )
    generation_seconds = time.perf_counter() - gen_start
    verification = verify_provenance(root, notebook_path, provenance_path)
    if verification["status"] != "PASS":
        raise RuntimeError("K05 notebook provenance verification failed: " + json.dumps(verification, sort_keys=True))
    # Deterministic byte-for-byte regeneration in a temporary directory.
    tmp_base = Path("/tmp/opencode")
    if not tmp_base.is_dir():
        tmp_base = None
    with tempfile.TemporaryDirectory(prefix="k05_notebook_regen_", dir=str(tmp_base) if tmp_base else None) as td:
        temp_root = Path(td)
        temp_nb = temp_root / K05_RELEASE_NOTEBOOK_PATH
        temp_prov = temp_root / "reports/k05_notebook_provenance.json"
        build_k05_notebook(
            repo_root=root,
            config_path=config_path,
            notebook_path=temp_nb,
            provenance_path=temp_prov,
        )
        first_bytes = notebook_path.read_bytes()
        second_bytes = temp_nb.read_bytes()
        deterministic = first_bytes == second_bytes
        regen_sha = sha256_bytes(second_bytes)
    if not deterministic:
        raise RuntimeError("K05 notebook deterministic regeneration mismatch")
    if provenance["notebook_sha256"] != K05_EXPECTED_NOTEBOOK_SHA256 or provenance["notebook_size_bytes"] != K05_EXPECTED_NOTEBOOK_SIZE_BYTES or sha256_file(notebook_path) != K05_EXPECTED_NOTEBOOK_SHA256 or notebook_path.stat().st_size != K05_EXPECTED_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError("Regenerated K05 notebook bytes/hash/size differ from accepted immutable identity")
    report = {
        "schema_version": "k05-notebook-generation-v1",
        "date": "2026-12-28",
        "status": "PASS",
        "notebook_path": K05_RELEASE_NOTEBOOK_PATH,
        "notebook_sha256": provenance["notebook_sha256"],
        "notebook_size_bytes": provenance["notebook_size_bytes"],
        "notebook_size_limit_bytes": provenance["notebook_size_limit_bytes"],
        "notebook_size_within_limit": provenance["notebook_size_within_limit"],
        "notebook_size_below_preferred": provenance["notebook_size_below_preferred"],
        "cell_counts": provenance["cell_counts"],
        "section_count": len(provenance["notebook_sections"]),
        "exported_authoritative_definition_count": provenance["source_provenance"]["source_definition_count"],
        "source_file_count": provenance["source_provenance"]["source_file_count"],
        "provenance_sha256": verification["provenance_sha256"],
        "locked_config_file_sha256": config_sha,
        "scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "deterministic_regeneration_byte_identical": bool(deterministic),
        "regenerated_notebook_sha256": regen_sha,
        "provenance_verification": verification,
        "generation_seconds": float(generation_seconds),
        "total_command_seconds": float(time.perf_counter() - t0),
        "code_source_utf8_bytes": int(sum(len("".join(c.get("source", [])).encode("utf-8")) for c in json.loads(notebook_path.read_text(encoding="utf-8"))["cells"])),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k05_notebook_generation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
