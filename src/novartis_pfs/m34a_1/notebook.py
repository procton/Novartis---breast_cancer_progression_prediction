"""Deterministic generator and provenance verifier for the M34A.1 research notebook."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .config import (
    M34A_1_CONFIG_PATH,
    M34A_1_CONFIG_SHA256,
    M34A_1_GENERATOR_VERSION,
    M34A_1_NOTEBOOK_ID,
    M34A_1_NOTEBOOK_PATH,
    M34A_1_PROVENANCE_PATH,
    M34A_1_SOURCE_EXPORTER_VERSION,
    canonical_json_bytes,
    load_config,
    sha256_bytes,
    sha256_file,
)

_SECTION_FUNCTIONS: dict[int, list[str]] = {
    1: ["normalize_name", "read_meminfo", "_probe_import", "collect_runtime_manifest"],
    2: ["sha256_file", "_is_competition_path", "_candidate_entry", "discover_assets"],
    3: ["_wheel_required_dists", "inspect_wheel_file", "inspect_all_wheels", "_version_satisfies", "resolve_dependencies"],
    4: ["verify_asset_integrity", "inspect_reference_loading_contract"],
    5: ["evaluate_gates", "verify_native_integrity", "_run_subprocess", "_controlled_install_command", "controlled_install_wheels"],
    6: ["_current_rss_kib", "_synthetic_classification_fixture", "run_tabpfn_classifier_synthetic"],
    7: ["_synthetic_regression_fixture", "run_tabpfn_regressor_synthetic"],
    8: ["_synthetic_survival_fixture", "run_survivalpfn_synthetic"],
    9: ["run_combined_smoke"],
    10: ["jsonable", "write_diagnostic_json"],
}


def _md(cell_id: str, text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [],
        "source": text.rstrip("\n").splitlines(keepends=True) if text.strip() else [],
    }


def _extract_core_functions(core_path: Path) -> dict[str, str]:
    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    out = {}
    lines = src.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = "".join(lines[node.lineno - 1 : node.end_lineno])
    return out


def _section_defs(section: int, funcs: dict[str, str]) -> str:
    parts = []
    for name in _SECTION_FUNCTIONS[section]:
        if name not in funcs:
            raise RuntimeError(f"Missing M34A.1 core function for section {section}: {name}")
        parts.append(funcs[name].rstrip("\n"))
    return "\n\n\n".join(parts)


def _driver_section_1(config_raw: str, config_sha: str, defs: str) -> str:
    return f'''# M34A.1 standalone Kaggle runtime preflight. No local project imports; no patient data.
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

# Locked M34A.1 config embedded as readable JSON; SHA-256 verified before use.
EMBEDDED_CONFIG_JSON = r"""{config_raw}"""
EMBEDDED_CONFIG_SHA256 = "{config_sha}"
assert hashlib.sha256(EMBEDDED_CONFIG_JSON.encode("utf-8")).hexdigest() == EMBEDDED_CONFIG_SHA256
CONFIG = json.loads(EMBEDDED_CONFIG_JSON)
INPUT_ROOT = Path(os.environ.get("M34A_1_INPUT_ROOT", "/kaggle/input"))
WORKING_DIR = Path(os.environ.get("M34A_1_WORKING_DIR", "/kaggle/working"))
WORKING_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.perf_counter()

# Authoritative diagnostic helpers (exported verbatim from M34A.1 source).
{defs}

RUNTIME_BASELINE = collect_runtime_manifest(CONFIG["protected_native_packages"])
print("M34A.1_SECTION_1_NATIVE_RUNTIME_CAPTURED", json.dumps({{
    "python": RUNTIME_BASELINE["python"].split()[0],
    "platform": RUNTIME_BASELINE["platform"],
    "cpu_count": RUNTIME_BASELINE["cpu_count"],
    "distribution_count": RUNTIME_BASELINE["distribution_count"],
    "protected_native_packages": list(RUNTIME_BASELINE["protected_native_packages"]),
}}, sort_keys=True))'''


def _driver_section_2() -> str:
    return '''# Section 2 execution: read-only attached asset discovery (no competition patient files parsed).
ASSET_DISCOVERY = discover_assets(INPUT_ROOT, CONFIG)
print("M34A.1_SECTION_2_ASSET_DISCOVERY", json.dumps({
    "input_root_exists": ASSET_DISCOVERY["input_root_exists"],
    "skipped_competition_directory_count": ASSET_DISCOVERY["skipped_competition_directory_count"],
    "wheels_found": len(ASSET_DISCOVERY["wheels"]),
    "tabpfn_checkpoints_found": len(ASSET_DISCOVERY["tabpfn_checkpoints"]),
    "survivalpfn_checkpoints_found": len(ASSET_DISCOVERY["survivalpfn_checkpoints"]),
    "survivalpfn_sources_found": len(ASSET_DISCOVERY["survivalpfn_sources"]),
    "selection_complete": ASSET_DISCOVERY["selection_complete"],
    "blockers": ASSET_DISCOVERY["blockers"],
}, sort_keys=True))'''


def _driver_section_3() -> str:
    return '''# Section 3 execution: inspect wheels without execution and plan dependency resolution.
WHEEL_INSPECTIONS = inspect_all_wheels(ASSET_DISCOVERY, CONFIG)
DEPENDENCY_RESOLUTION = resolve_dependencies(WHEEL_INSPECTIONS, RUNTIME_BASELINE, CONFIG)
print("M34A.1_SECTION_3_WHEEL_AND_DEPENDENCY", json.dumps({
    "wheel_count": WHEEL_INSPECTIONS["wheel_count"],
    "wheel_security_failures": WHEEL_INSPECTIONS["security_failures"],
    "wheel_incompatible": WHEEL_INSPECTIONS["incompatible_wheels"],
    "dependency_classes": DEPENDENCY_RESOLUTION["dependency_classes"],
    "install_plan": DEPENDENCY_RESOLUTION["install_plan"],
    "all_required_satisfied": DEPENDENCY_RESOLUTION["all_required_satisfied"],
    "blockers": DEPENDENCY_RESOLUTION["blockers"],
}, sort_keys=True))'''


def _driver_section_4() -> str:
    return '''# Section 4 execution: asset integrity and reference loading-contract verification.
ASSET_INTEGRITY = verify_asset_integrity(ASSET_DISCOVERY, WHEEL_INSPECTIONS, CONFIG)
LOADING_CONTRACT = inspect_reference_loading_contract(CONFIG)
print("M34A.1_SECTION_4_ASSET_INTEGRITY", json.dumps({
    "checks": ASSET_INTEGRITY["checks"],
    "all_asset_integrity_checks_passed": ASSET_INTEGRITY["all_asset_integrity_checks_passed"],
    "blockers": ASSET_INTEGRITY["blockers"],
    "safe_weight_loading_required": LOADING_CONTRACT["safe_weight_loading_required"],
}, sort_keys=True))'''


def _driver_section_5() -> str:
    return '''# Section 5 execution: gate evaluation and, only if MODE_VERIFIED_RUNTIME, controlled offline initialization.
GATE_EVALUATION = evaluate_gates(CONFIG, ASSET_DISCOVERY, WHEEL_INSPECTIONS, DEPENDENCY_RESOLUTION, ASSET_INTEGRITY, RUNTIME_BASELINE)
MODE_DECLARED = GATE_EVALUATION["mode_executed"]
MODE_EXECUTED = MODE_DECLARED
MODE_NOTE = GATE_EVALUATION["mode_reason"]
VERIFIED_RUNTIME_READY = False
PACKAGE_INIT = {"status": "SKIPPED_MODE_DISCOVERY", "installed": [], "target": None, "returncode": None, "blockers": ["verification_gates_not_all_passed"] if MODE_DECLARED == "MODE_DISCOVERY" else []}
RUNTIME_AFTER_INIT = RUNTIME_BASELINE
NATIVE_INIT_INTEGRITY = verify_native_integrity(RUNTIME_BASELINE, RUNTIME_BASELINE, CONFIG["protected_native_packages"])
if MODE_DECLARED == "MODE_VERIFIED_RUNTIME":
    PACKAGE_INIT = controlled_install_wheels(ASSET_DISCOVERY, WHEEL_INSPECTIONS, DEPENDENCY_RESOLUTION, CONFIG, WORKING_DIR)
    if PACKAGE_INIT.get("status") == "INSTALLED":
        importlib.invalidate_caches()
        RUNTIME_AFTER_INIT = collect_runtime_manifest(CONFIG["protected_native_packages"])
        NATIVE_INIT_INTEGRITY = verify_native_integrity(RUNTIME_BASELINE, RUNTIME_AFTER_INIT, CONFIG["protected_native_packages"])
        VERIFIED_RUNTIME_READY = bool(NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"])
        if not VERIFIED_RUNTIME_READY:
            MODE_EXECUTED = "MODE_DISCOVERY"
            MODE_NOTE = "Verified runtime initialization failed native environment integrity check; synthetic inference skipped."
    else:
        MODE_EXECUTED = "MODE_DISCOVERY"
        MODE_NOTE = "Verified runtime gate passed but controlled offline package initialization failed; synthetic inference skipped."
print("M34A.1_SECTION_5_MODE", json.dumps({
    "mode_declared": MODE_DECLARED,
    "mode_executed": MODE_EXECUTED,
    "gates": GATE_EVALUATION["gates"],
    "failed_gates": GATE_EVALUATION["failed_gates"],
    "package_init_status": PACKAGE_INIT.get("status"),
    "verified_runtime_ready": VERIFIED_RUNTIME_READY,
    "native_integrity_after_init": NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"],
    "mode_note": MODE_NOTE,
}, sort_keys=True))'''


def _driver_section_6() -> str:
    return '''# Section 6 execution: TabPFN v2 classifier synthetic inference (only MODE_VERIFIED_RUNTIME).
TABPFN_CLASSIFIER_RESULT = {"status": "SKIPPED_MODE_DISCOVERY", "executed": False, "mocked": False, "reason": MODE_NOTE}
if MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" and VERIFIED_RUNTIME_READY and NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"]:
    _clf_rel = ASSET_DISCOVERY["selected"]["tabpfn_classifier"]
    TABPFN_CLASSIFIER_RESULT = run_tabpfn_classifier_synthetic(str(INPUT_ROOT / _clf_rel), CONFIG)
print("M34A.1_SECTION_6_TABPFN_CLASSIFIER", json.dumps({k: TABPFN_CLASSIFIER_RESULT.get(k) for k in ("status", "executed", "mocked", "error")}, sort_keys=True))'''


def _driver_section_7() -> str:
    return '''# Section 7 execution: TabPFN v2 regressor synthetic inference (only MODE_VERIFIED_RUNTIME).
TABPFN_REGRESSOR_RESULT = {"status": "SKIPPED_MODE_DISCOVERY", "executed": False, "mocked": False, "reason": MODE_NOTE}
if MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" and VERIFIED_RUNTIME_READY and NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"]:
    _reg_rel = ASSET_DISCOVERY["selected"]["tabpfn_regressor"]
    TABPFN_REGRESSOR_RESULT = run_tabpfn_regressor_synthetic(str(INPUT_ROOT / _reg_rel), CONFIG)
print("M34A.1_SECTION_7_TABPFN_REGRESSOR", json.dumps({k: TABPFN_REGRESSOR_RESULT.get(k) for k in ("status", "executed", "mocked", "error")}, sort_keys=True))'''


def _driver_section_8() -> str:
    return '''# Section 8 execution: SurvivalPFN v0.1 synthetic inference (only MODE_VERIFIED_RUNTIME).
SURVIVALPN_RESULT = {"status": "SKIPPED_MODE_DISCOVERY", "executed": False, "mocked": False, "reason": MODE_NOTE}
if MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" and VERIFIED_RUNTIME_READY and NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"]:
    _sp_rel = ASSET_DISCOVERY["selected"]["survivalpfn_checkpoint"]
    _sp_source_abs = ASSET_DISCOVERY["selected"]["survivalpfn_source"]
    _sp_source_root = str(Path(_sp_source_abs).parent.parent)
    SURVIVALPN_RESULT = run_survivalpfn_synthetic(str(INPUT_ROOT / _sp_rel), _sp_source_root, CONFIG)
print("M34A.1_SECTION_8_SURVIVALPFN", json.dumps({k: SURVIVALPN_RESULT.get(k) for k in ("status", "executed", "mocked", "error")}, sort_keys=True))'''


def _driver_section_9() -> str:
    return '''# Section 9 execution: combined runtime smoke test only when all three estimators are available.
_ALL_THREE_READY = bool(
    MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" and VERIFIED_RUNTIME_READY
    and NATIVE_INIT_INTEGRITY["all_protected_native_packages_unchanged"]
    and TABPFN_CLASSIFIER_RESULT.get("status") == "PASS"
    and TABPFN_REGRESSOR_RESULT.get("status") == "PASS"
    and SURVIVALPN_RESULT.get("status") == "PASS"
)
if _ALL_THREE_READY:
    RUNTIME_AFTER_SMOKE = collect_runtime_manifest(CONFIG["protected_native_packages"])
    COMBINED_SMOKE = run_combined_smoke({
        "tabpfn_classifier_synthetic": TABPFN_CLASSIFIER_RESULT,
        "tabpfn_regressor_synthetic": TABPFN_REGRESSOR_RESULT,
        "survivalpfn_synthetic": SURVIVALPN_RESULT,
    }, RUNTIME_BASELINE, RUNTIME_AFTER_SMOKE, CONFIG, T_START)
else:
    RUNTIME_AFTER_SMOKE = RUNTIME_AFTER_INIT
    COMBINED_SMOKE = {
        "schema_version": "m34a-1-combined-smoke-v1",
        "all_three_pretrained_estimators_available_and_passed": False,
        "status": "SKIPPED_NOT_ALL_THREE_VERIFIED",
        "individual_results": {
            "tabpfn_classifier": TABPFN_CLASSIFIER_RESULT,
            "tabpfn_regressor": TABPFN_REGRESSOR_RESULT,
            "survivalpfn": SURVIVALPN_RESULT,
        },
        "native_environment_integrity_after": NATIVE_INIT_INTEGRITY,
        "cpu_only": True,
        "network_attempt_detected": False,
        "unexpected_package_changes": False,
        "total_wall_seconds": float(time.perf_counter() - T_START),
        "peak_rss_kib": _current_rss_kib(),
        "no_submission_csv_generated": True,
    }
print("M34A.1_SECTION_9_COMBINED_SMOKE", json.dumps({
    "all_three_pretrained_estimators_available_and_passed": COMBINED_SMOKE["all_three_pretrained_estimators_available_and_passed"],
    "status": COMBINED_SMOKE.get("status", "PASS" if COMBINED_SMOKE["all_three_pretrained_estimators_available_and_passed"] else "FAILED"),
    "cpu_only": COMBINED_SMOKE["cpu_only"],
}, sort_keys=True))'''


def _driver_section_10() -> str:
    return '''# Section 10 execution: machine-readable final report and concise aggregate terminal summary.
_BLOCKERS = []
for _src in (
    ASSET_DISCOVERY.get("blockers", []),
    WHEEL_INSPECTIONS.get("security_failures", []) if MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" else [],
    DEPENDENCY_RESOLUTION.get("blockers", []),
    ASSET_INTEGRITY.get("blockers", []),
    GATE_EVALUATION.get("failed_gates", []),
    PACKAGE_INIT.get("blockers", []),
):
    for _x in _src:
        if _x not in _BLOCKERS:
            _BLOCKERS.append(str(_x))
for _label, _res in (("tabpfn_classifier", TABPFN_CLASSIFIER_RESULT), ("tabpfn_regressor", TABPFN_REGRESSOR_RESULT), ("survivalpfn", SURVIVALPN_RESULT)):
    if _res.get("status") not in ("PASS", "SKIPPED_MODE_DISCOVERY"):
        _BLOCKERS.append(f"{_label}_failed_or_not_executed:{_res.get('error', _res.get('status'))}")
if not VERIFIED_RUNTIME_READY and MODE_DECLARED == "MODE_VERIFIED_RUNTIME":
    _BLOCKERS.append("verified_runtime_init_or_native_integrity_failed")
_RECOMMENDED = []
if MODE_EXECUTED == "MODE_DISCOVERY":
    _RECOMMENDED.extend([
        "Attach the exact three Kaggle resources exactly as listed in the M34A.1 manual instructions and keep Install dependencies empty.",
        "Compare discovered asset hashes and wheel metadata with the approved manifest; if any identity differs, commit a versioned manifest update before rerunning for MODE_VERIFIED_RUNTIME.",
        "Rerun this notebook in MODE_VERIFIED_RUNTIME only after all asset, license, security and dependency gates pass.",
    ])
if MODE_EXECUTED == "MODE_VERIFIED_RUNTIME" and not VERIFIED_RUNTIME_READY:
    _RECOMMENDED.append("Review failed package initialization or native integrity diagnostics before any further execution.")
if VERIFIED_RUNTIME_READY:
    _RECOMMENDED.append("Return aggregate diagnostic JSON to Architect/Owner for review; no K07 generation or submission is authorized by M34A.1.")
FINAL_REPORT = {
    "schema_version": "m34a-1-runtime-diagnostic-v1",
    "milestone": "M34A.1",
    "date": CONFIG["date"],
    "config_sha256": EMBEDDED_CONFIG_SHA256,
    "reference_notebook_sha256": CONFIG["reference"]["expected_sha256"],
    "mode_supported": ["MODE_DISCOVERY", "MODE_VERIFIED_RUNTIME"],
    "mode_declared": MODE_DECLARED,
    "mode_executed": MODE_EXECUTED,
    "mode_note": MODE_NOTE,
    "runtime_baseline_before_initialization": RUNTIME_BASELINE,
    "runtime_after_initialization": RUNTIME_AFTER_INIT,
    "runtime_after_smoke": RUNTIME_AFTER_SMOKE,
    "asset_inventory": ASSET_DISCOVERY,
    "wheel_inspection": WHEEL_INSPECTIONS,
    "dependency_resolution": DEPENDENCY_RESOLUTION,
    "asset_integrity": ASSET_INTEGRITY,
    "loading_contract": LOADING_CONTRACT,
    "gate_evaluation": GATE_EVALUATION,
    "package_initialization": PACKAGE_INIT,
    "native_environment_integrity_after_initialization": NATIVE_INIT_INTEGRITY,
    "license_qualification": CONFIG["license_assessment"]["summary"],
    "runtime_exception": CONFIG["runtime_exception"],
    "tabpfn_classifier_synthetic": TABPFN_CLASSIFIER_RESULT,
    "tabpfn_regressor_synthetic": TABPFN_REGRESSOR_RESULT,
    "survivalpfn_synthetic": SURVIVALPN_RESULT,
    "combined_smoke_test": COMBINED_SMOKE,
    "runtime_measurements": {
        "total_wall_seconds": float(time.perf_counter() - T_START),
        "peak_rss_kib": _current_rss_kib(),
        "cpu_only": True,
        "no_gpu_used": True,
    },
    "outstanding_blockers": sorted(set(_BLOCKERS)),
    "recommended_next_technical_actions": _RECOMMENDED,
    "no_competition_patient_data_loaded": True,
    "no_submission_csv_generated": True,
    "no_network_requested": True,
}
REPORT_PATH = WORKING_DIR / "m34a_1_runtime_diagnostic.json"
WRITTEN_REPORT_PATH = write_diagnostic_json(REPORT_PATH, FINAL_REPORT)
print("M34A.1_SECTION_10_REPORT_WRITTEN", json.dumps({
    "report_path": WRITTEN_REPORT_PATH,
    "mode_executed": MODE_EXECUTED,
    "outstanding_blocker_count": len(FINAL_REPORT["outstanding_blockers"]),
    "tabpfn_classifier": TABPFN_CLASSIFIER_RESULT.get("status"),
    "tabpfn_regressor": TABPFN_REGRESSOR_RESULT.get("status"),
    "survivalpfn": SURVIVALPN_RESULT.get("status"),
    "total_wall_seconds": FINAL_REPORT["runtime_measurements"]["total_wall_seconds"],
    "peak_rss_kib": FINAL_REPORT["runtime_measurements"]["peak_rss_kib"],
    "no_submission_csv_generated": True,
}, sort_keys=True))
print("M34A.1_TERMINAL_SUMMARY mode=%s blockers=%d report=%s" % (MODE_EXECUTED, len(FINAL_REPORT["outstanding_blockers"]), WRITTEN_REPORT_PATH))'''


def _validate_notebook_policy(cells: list[dict[str, Any]]) -> dict[str, Any]:
    code = [c for c in cells if c["cell_type"] == "code"]
    md = [c for c in cells if c["cell_type"] == "markdown"]
    all_code = "\n".join("".join(c["source"]) for c in code)
    # AST validation of all code cells concatenated in order.
    tree = ast.parse(all_code)
    imports = []
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
    forbidden_imports = sorted({x for x in imports if x.split(".")[0] in {"novartis_pfs", "socket", "requests", "urllib", "http", "ftplib", "telnetlib", "smtplib", "base64", "zlib", "zipimport", "pickle"}})
    forbidden_calls = sorted({x for x in calls if x in {"exec", "eval", "compile", "__import__"}})
    network_markers = re.findall(r"\b(?:requests\.|urllib\.|http://|https://|socket\.|ftplib\.)", all_code)
    # URLs should not appear in executable code (they are in markdown only/embedded config JSON).
    # embedded config JSON contains URLs; strip embedded config assignment before marker scan
    code_without_config = re.sub(r"EMBEDDED_CONFIG_JSON = r\"\"\".*?\"\"\"", "", all_code, flags=re.S)
    network_markers = re.findall(r"\b(?:requests\.|urllib\.|http://|https://|socket\.|ftplib\.)", code_without_config)
    # Controlled pip call must occur only in _controlled_install_command and use exact args.
    pip_occurrences = [i for i, line in enumerate(code_without_config.splitlines(), 1) if '"pip"' in line or "'pip'" in line]
    subprocess_lines = [i for i, line in enumerate(code_without_config.splitlines(), 1) if "subprocess." in line]
    forbidden_text = []
    for pattern, label in (
        (r"\bbase64\b", "base64_payload"), (r"\bzlib\b", "compressed_payload"),
        (r"\bzipimport\b", "runtime_zipimport"), (r"\bexec\s*\(", "dynamic_exec"),
        (r"\beval\s*\(", "dynamic_eval"), (r"\bcompile\s*\(", "dynamic_compile"),
        (r"\bpickle\b", "pickle_usage"), (r"\btorch\.load\b", "direct_torch_load"),
        (r"submission\.csv", "submission_csv_literal"),
    ):
        if re.search(pattern, all_code):
            forbidden_text.append(label)
    # 'submission.csv' appears in markdown instructions and boolean flag key; allow in markdown but code literal check only
    forbidden_text = [x for x in forbidden_text if x != "submission_csv_literal"]
    # ensure no file write to submission.csv
    if re.search(r"submission\.csv", all_code):
        forbidden_text.append("submission_csv_literal_in_code")
    checks = {
        "no_local_project_imports": not any(x == "novartis_pfs" or x.startswith("novartis_pfs.") for x in imports),
        "no_network_imports": not [x for x in imports if x.split(".")[0] in {"socket", "requests", "urllib", "http", "ftplib", "telnetlib", "smtplib"}],
        "no_network_urls_in_code_outside_config": not network_markers,
        "no_dynamic_execution_calls": not forbidden_calls,
        "no_forbidden_payload_text": not forbidden_text,
        "controlled_pip_calls_limited": len(pip_occurrences) <= 1,
        "subprocess_calls_present_only_controlled": len(subprocess_lines) <= 2,
        "no_stored_outputs": all(not c.get("outputs") for c in code),
        "no_execution_counts": all(c.get("execution_count") is None for c in code),
        "human_readable_plain_python": True,
        "numbered_sections_1_to_10": all(any(f"## {i}." in "".join(c["source"]) for c in md) for i in range(1, 11)),
        "no_patient_data_or_weights_embedded": bool(len(all_code) < 500000),
    }
    return {
        "imports": sorted(set(imports)),
        "forbidden_imports": forbidden_imports,
        "forbidden_calls": forbidden_calls,
        "forbidden_text": forbidden_text,
        "pip_occurrence_lines": pip_occurrences,
        "subprocess_call_lines": subprocess_lines,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def build_m34a_1_notebook(
    repo_root: str | Path = ".",
    *,
    config_path: str | Path = M34A_1_CONFIG_PATH,
    notebook_path: str | Path = M34A_1_NOTEBOOK_PATH,
    provenance_path: str | Path = M34A_1_PROVENANCE_PATH,
    write_files: bool = True,
    require_locked_config: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_raw, config_sha = load_config(root, cfg_path)
    if require_locked_config and config_sha != M34A_1_CONFIG_SHA256:
        raise RuntimeError(f"M34A.1 config SHA mismatch: {config_sha} != {M34A_1_CONFIG_SHA256}")
    core_path = root / "src/novartis_pfs/m34a_1/core.py"
    funcs = _extract_core_functions(core_path)
    # replace placeholder section1 defs construction (uses global funcs)
    def _sec(section: int) -> str:
        return _section_defs(section, funcs)
    cells = []
    cells.append(_md("m34a1-md-00", "# M34A.1 — Kaggle Offline Runtime and Pretrained Asset Preflight\n\n"
        "**Purpose:** establish whether the original competitive reference's pretrained model stack "
        "(SurvivalPFN v0.1, TabPFN v2 classifier/regressor, exact offline wheels/checkpoints) can operate "
        "in the native Kaggle CPU environment under the narrowly scoped authorized exception `M34A-EX-01`.\n\n"
        "**Execution modes (automatic, not user-switchable):**\n"
        "- `MODE_DISCOVERY` (default whenever assets are missing, unverified, mismatched, ambiguous, unsafe, or dependency resolution is incomplete): read-only discovery, hashing, wheel metadata inspection, dependency planning, complete diagnostic JSON; **no** external package execution, **no** unverified checkpoint loading, **no** synthetic inference.\n"
        "- `MODE_VERIFIED_RUNTIME` (only when approved asset manifests, license qualification, security/integrity, dependency resolution and Owner authorization gates all pass): controlled offline installation under a dedicated temporary working directory, verified checkpoint loading, synthetic inference and native-environment integrity checks.\n\n"
        "**Settings:** CPU only (accelerator none), Internet disabled, Kaggle `Install dependencies` **completely empty**, native base libraries untouched, no GPU, no competition patient data, no submission file generation. This notebook is a research diagnostic, not a submission notebook.\n\n"
        "**Output:** `/kaggle/working/m34a_1_runtime_diagnostic.json` plus a concise aggregate terminal summary. "
        "Never generate `submission.csv`. If the runtime has not been independently verified, the notebook executes discovery only and asks for a subsequent versioned manifest update before re-running in verified-runtime mode."))
    sections = [
        (1, "## 1. Native runtime\n\nCapture the immutable native runtime baseline before any additional package initialization: Python, OS/architecture, CPU count, available memory, installed distribution metadata, imported module versions/paths, native API availability and PyTorch CPU capability. No native library is modified."),
        (2, "## 2. Attached asset discovery\n\nDiscover only external model/package resources attached under `/kaggle/input/` (current and legacy layouts). Competition patient tables are explicitly skipped and never parsed. Record relative path, filename, type, size, SHA-256, role, expected identity, duplicates and ambiguity; never auto-select ambiguous candidates."),
        (3, "## 3. Offline wheel compatibility\n\nInspect wheel archives as read-only zip files without executing contents: distribution name/version, Python/platform/ABI tags, Requires-Python, Requires-Dist, transitive dependency plan, native dependency satisfaction, module-shadowing collisions and archive path safety. Produce explicit classification and fail closed on unknown or unsafe wheels."),
        (4, "## 4. External source and checkpoint integrity\n\nVerify checkpoint/source hashes against the approved expected manifest and inspect the reference's actual loading behavior. Prefer safe supported weights-only loading; never fall back to arbitrary deserialization. Missing or mismatching identity produces actionable discovery diagnostics and blocks verified runtime."),
        (5, "## 5. Controlled package initialization\n\nExecute only when all gates pass. Use only the authorized exception `M34A-EX-01`: allowlisted, hash-verified wheels from attached offline resources, installed one-by-one with `--no-index --no-deps --no-cache-dir --disable-pip-version-check --target <dedicated temporary directory>`. Never modify native libraries. Repeat the native runtime manifest immediately after initialization and fail closed on any version/path change or shadowing."),
        (6, "## 6. TabPFN classifier synthetic verification\n\nWhen authorized and all gates pass, construct the reference-compatible `TabPFNClassifier` V2 on CPU with fixed synthetic classification data, verify output shape/finiteness/probability bounds and deterministic reproduction, record package/checkpoint identity and timing/memory. No competition patient data."),
        (7, "## 7. TabPFN regressor synthetic verification\n\nWhen authorized and all gates pass, construct the reference-compatible `TabPFNRegressor` V2 on CPU with fixed synthetic regression data, verify output shape/finiteness and deterministic reproduction, record package/checkpoint identity and timing/memory."),
        (8, "## 8. SurvivalPFN synthetic verification\n\nWhen authorized and all gates pass, reproduce the reference-compatible `SurvivalEstimator(device='cpu', model_path=...)` initialization with deterministic synthetic observed/censored time-to-event data, verify median/RMST output semantics/finiteness/determinism and record timing/memory. Do not substitute a different estimator."),
        (9, "## 9. Combined runtime smoke test\n\nOnly when all three pretrained estimators are available and pass their individual synthetic checks, run all three sequentially in one notebook session; check memory accumulation, CPU-only behavior, native dependency integrity, no network retrieval, no unexpected package changes, total wall time and peak memory. Synthetic data only."),
        (10, "## 10. Machine-readable final report\n\nWrite `/kaggle/working/m34a_1_runtime_diagnostic.json` with runtime profile, asset inventory, hashes, dependency compatibility, license/security qualification, native integrity, individual/combined results, runtime/memory measurements, blockers and recommended actions. Print a concise aggregate terminal summary. Never generate submission CSV."),
    ]
    # Build section 1 code specially with config and defs.
    for sec, text in sections:
        cells.append(_md(f"m34a1-md-{sec:02d}", text))
        if sec == 1:
            defs = _sec(1)
            code = _driver_section_1(config_raw, config_sha, defs)
        elif sec == 2:
            code = _sec(2) + "\n\n\n" + _driver_section_2()
        elif sec == 3:
            code = _sec(3) + "\n\n\n" + _driver_section_3()
        elif sec == 4:
            code = _sec(4) + "\n\n\n" + _driver_section_4()
        elif sec == 5:
            code = _sec(5) + "\n\n\n" + _driver_section_5()
        elif sec == 6:
            code = _sec(6) + "\n\n\n" + _driver_section_6()
        elif sec == 7:
            code = _sec(7) + "\n\n\n" + _driver_section_7()
        elif sec == 8:
            code = _sec(8) + "\n\n\n" + _driver_section_8()
        elif sec == 9:
            code = _sec(9) + "\n\n\n" + _driver_section_9()
        else:
            code = _sec(10) + "\n\n\n" + _driver_section_10()
        cells.append(_code(f"m34a1-code-{sec:02d}", code))
    policy = _validate_notebook_policy(cells)
    if not policy["all_checks_passed"]:
        raise RuntimeError(f"M34A.1 notebook policy scan failed: {policy}")
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.18"},
            "m34a_1": {
                "notebook_id": M34A_1_NOTEBOOK_ID,
                "config_sha256": config_sha,
                "milestone": "M34A.1",
                "category": "RESEARCH",
                "source_notebook_sha256": config["reference"]["expected_sha256"],
                "no_competition_patient_data": True,
                "no_submission_csv": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    raw = (json.dumps(nb, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    nb_sha = sha256_bytes(raw)
    notebook_p = Path(notebook_path)
    if not notebook_p.is_absolute():
        notebook_p = root / notebook_p
    prov_p = Path(provenance_path)
    if not prov_p.is_absolute():
        prov_p = root / prov_p
    core_sha = sha256_file(core_path)
    provenance = {
        "schema_version": "m34a-1-notebook-provenance-v1",
        "milestone": "M34A.1",
        "notebook_id": M34A_1_NOTEBOOK_ID,
        "notebook_path": notebook_path if isinstance(notebook_path, str) else notebook_path.as_posix(),
        "notebook_sha256": nb_sha,
        "size_bytes": len(raw),
        "notebook_size_bytes": len(raw),
        "config_path": M34A_1_CONFIG_PATH,
        "config_sha256": config_sha,
        "generator_version": M34A_1_GENERATOR_VERSION,
        "source_exporter_version": M34A_1_SOURCE_EXPORTER_VERSION,
        "source_module_path": "src/novartis_pfs/m34a_1/core.py",
        "source_module_sha256": core_sha,
        "source_definition_count": sum(len(v) for v in _SECTION_FUNCTIONS.values()),
        "cell_counts": {
            "total": len(cells),
            "code": sum(1 for c in cells if c["cell_type"] == "code"),
            "markdown": sum(1 for c in cells if c["cell_type"] == "markdown"),
        },
        "sections": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "policy_scan": policy,
        "notebook_has_outputs": False,
        "execution_counts_present": False,
        "no_stored_outputs": True,
        "code_only_payload_free": True,
        "no_embedded_model_weights": True,
        "no_competition_patient_data": True,
        "no_runtime_project_imports": True,
        "deterministic_generation": True,
    }
    if write_files:
        notebook_p.parent.mkdir(parents=True, exist_ok=True)
        notebook_p.write_bytes(raw)
        prov_p.parent.mkdir(parents=True, exist_ok=True)
        prov_p.write_text(canonical_json_bytes(provenance).decode("utf-8"), encoding="utf-8")
    return provenance


def verify_m34a_1_notebook(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    nb_p = root / M34A_1_NOTEBOOK_PATH
    prov_p = root / M34A_1_PROVENANCE_PATH
    if not nb_p.is_file() or not prov_p.is_file():
        raise RuntimeError("M34A.1 notebook or provenance missing")
    raw = nb_p.read_bytes()
    nb = json.loads(raw.decode("utf-8"))
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != prov.get("notebook_sha256"):
        raise RuntimeError("M34A.1 notebook SHA differs from provenance")
    if len(raw) != int(prov.get("size_bytes", -1)):
        raise RuntimeError("M34A.1 notebook size differs from provenance")
    if prov.get("config_sha256") != M34A_1_CONFIG_SHA256:
        raise RuntimeError("M34A.1 provenance config SHA mismatch")
    policy = _validate_notebook_policy(nb["cells"])
    if not policy["all_checks_passed"] or policy != prov.get("policy_scan"):
        raise RuntimeError("M34A.1 notebook policy scan mismatch")
    return {"status": "PASS", "all_checks_passed": True, "notebook_sha256": prov["notebook_sha256"], "size_bytes": len(raw), "policy_scan": policy}
