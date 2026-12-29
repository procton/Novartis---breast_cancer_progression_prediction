"""Exact-path publication verification for the Owner-authorized M27A.R audit."""

import hashlib
import json
from pathlib import Path
import re

MANIFEST_PATH = "docs/governance/m27ar_authorized_artifacts.json"
STARTING_SHA = "496c522ad6d00345aba8573ef04e3bc594d9b5ab"
PHASE_ONE_PATH = "reports/m27ar/01_independent_statistical_formulation.md"
PHASE_ONE_SHA256 = "ffea3fb453dcac1532cd41705f2bd0b42760cc220dea45a401882f2bb5d80802"
ARTIFACT_PATHS = frozenset({
    "reports/M27AR_independent_statistical_review.md",
    PHASE_ONE_PATH,
    *("reports/m27ar/" + name for name in (
        "02_literature_and_theoretical_context.md",
        "03_estimand_and_identifiability.md",
        "04_cox_mathematical_review.md",
        "05_crossfit_and_sample_split_review.md",
        "06_multiplicity_and_decision_audit.md",
        "07_simulation_registration.json",
        "08_independent_numerical_checks.json",
        "09_independent_calibration_results.json",
        "10_power_and_sample_efficiency.md",
        "11_equivalence_and_information_exclusion.md",
        "12_proposed_block_review.md",
        "13_competitive_relevance.md",
        "14_findings_register.json",
        "15_recommended_method_comparison.md",
        "16_audit_coverage.json",
        "RECOMMENDED_NEXT_EXPERIMENT.md",
        "diagnostics/calibration.py",
        "diagnostics/cox_oracle.py",
        "diagnostics/numerical_checks.py",
    )),
})
_ARTIFACT_DIRECTORIES = {"reports/m27ar", "reports/m27ar/diagnostics"}
_PATIENT_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])", re.I)
_PROTECTED_MARKERS = re.compile(
    r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})"
)


def _path(root: Path, relative: str) -> Path:
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"symlink rejected: {relative}")
    if not path.is_file():
        raise ValueError(f"missing regular file: {relative}")
    return path


def verify_m27ar_artifacts(repo_root: str | Path = ".") -> dict:
    root = Path(repo_root).resolve()
    verified = []
    failures = []
    manifest_sha256 = None
    try:
        raw = _path(root, MANIFEST_PATH).read_bytes()
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or set(manifest) != {
            "schema", "authorization", "starting_git_sha", "frozen_phase1_sha256", "artifacts",
        }:
            raise ValueError("invalid M27A.R manifest fields")
        if (manifest["schema"] != "m27ar-authorized-artifacts-v1"
                or manifest["starting_git_sha"] != STARTING_SHA
                or manifest["frozen_phase1_sha256"] != PHASE_ONE_SHA256
                or manifest["authorization"] != "M27A.R Owner-authorized synthetic independent audit"):
            raise ValueError("invalid M27A.R manifest identity")
        entries = manifest["artifacts"]
        if not isinstance(entries, dict) or set(entries) != ARTIFACT_PATHS:
            raise ValueError("M27A.R artifact paths differ from exact authorization")
        for relative, expected in sorted(entries.items()):
            if (not isinstance(expected, dict) or set(expected) != {"sha256", "size_bytes"}
                    or not isinstance(expected["sha256"], str)
                    or not re.fullmatch(r"[a-f0-9]{64}", expected["sha256"])
                    or type(expected["size_bytes"]) is not int or expected["size_bytes"] < 1):
                raise ValueError(f"invalid artifact metadata: {relative}")
            data = _path(root, relative).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if len(data) != expected["size_bytes"] or digest != expected["sha256"]:
                raise ValueError(f"size or SHA-256 mismatch: {relative}")
            if relative == PHASE_ONE_PATH and digest != PHASE_ONE_SHA256:
                raise ValueError("frozen M27A.R Phase I changed")
            content = data.decode("utf-8")
            if (_PATIENT_PATTERN.search(content) or _PROTECTED_MARKERS.search(content)
                    or any(ord(char) < 32 and char not in "\t\n\r" for char in content)):
                raise ValueError(f"privacy or text-only policy rejected: {relative}")
            verified.append(relative)
        report_root = root / "reports"
        for path in report_root.iterdir():
            if path.name.lower().startswith("m27ar"):
                relative = path.relative_to(root).as_posix()
                if relative not in ARTIFACT_PATHS | _ARTIFACT_DIRECTORIES or path.is_symlink():
                    raise ValueError(f"unexpected audit path: {relative}")
        for path in (report_root / "m27ar").rglob("*"):
            relative = path.relative_to(root).as_posix()
            if relative not in ARTIFACT_PATHS | _ARTIFACT_DIRECTORIES or path.is_symlink():
                raise ValueError(f"unexpected audit path: {relative}")
    except (ValueError, OSError) as exc:
        failures.append(str(exc))
    return {
        "status": "FAIL" if failures else "PASS",
        "verified_count": len(verified),
        "registered_paths": [] if failures else verified,
        "manifest_sha256": manifest_sha256,
        "frozen_phase1_sha256": PHASE_ONE_SHA256,
        "failures": failures,
    }
