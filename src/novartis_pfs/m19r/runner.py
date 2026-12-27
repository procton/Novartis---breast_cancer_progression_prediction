"""Execute the bounded, aggregate-only M19R diagnostic audit."""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .diagnostics import (
    build_diagnostic_bundle,
    prepare_development_context,
    sha256_file,
    verify_protected_artifacts,
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def run_m19r_audit(
    repo_root: str | Path = ".",
    config_path: str | Path = "configs/m19r_independent_review.json",
) -> dict[str, Any]:
    started = time.perf_counter()
    root = Path(repo_root).resolve()
    context = prepare_development_context(root, config_path)
    protected_before = verify_protected_artifacts(context)
    bundle, coverage = build_diagnostic_bundle(context)
    protected_after = verify_protected_artifacts(context)
    if protected_before != protected_after:
        raise RuntimeError("Protected-artifact status changed during M19R diagnostics")
    bundle["protected_artifact_verification"] = protected_after
    elapsed = time.perf_counter() - started
    bundle["resources"] = {
        "cpu_only": True,
        "wall_seconds": elapsed,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "new_dependencies_installed": False,
        "gpu_used": False,
    }
    report_path = root / "reports/m19r_development_diagnostic_results.json"
    coverage_path = root / "reports/m19r_development_feature_coverage.csv"
    text = json.dumps(_json_safe(bundle), indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(report_path, text)
    csv_text = coverage.to_csv(index=False)
    _atomic_write(coverage_path, csv_text)
    manifest = {
        "schema_version": "m19r-diagnostic-manifest-v1",
        "report": {
            "path": str(report_path.relative_to(root)),
            "sha256": sha256_file(report_path),
            "bytes": report_path.stat().st_size,
        },
        "coverage": {
            "path": str(coverage_path.relative_to(root)),
            "sha256": sha256_file(coverage_path),
            "bytes": coverage_path.stat().st_size,
            "rows": int(len(coverage)),
        },
        "aggregate_only_no_patient_identifiers": True,
        "new_model_training": False,
        "confirmation_access": False,
        "wall_seconds": elapsed,
        "peak_rss_kib": bundle["resources"]["peak_rss_kib"],
    }
    manifest_path = root / "reports/m19r_development_diagnostic_manifest.json"
    _atomic_write(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


__all__ = ["run_m19r_audit"]
