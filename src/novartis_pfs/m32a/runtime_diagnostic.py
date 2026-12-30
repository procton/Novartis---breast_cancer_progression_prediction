"""Standalone read-only Kaggle/local runtime diagnostic script text for M32A."""

from __future__ import annotations

RUNTIME_DIAGNOSTIC_SCRIPT = r'''#!/usr/bin/env python3
"""Read-only runtime diagnostic for Kaggle/local dependency reassessment (M32A).

This script performs package/environment inspection only. It is standalone and
human-readable. It does not install, download, fit models, read competition data,
access the network, read credentials or modify configuration. It prints one JSON
object to stdout. Run it manually in the target Kaggle notebook or local shell.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import sys
from pathlib import Path

TARGET_MODULES = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "xgboost",
    "catboost",
    "torch",
    "tabpfn",
    "survivalpfn",
    "tabicl",
    "mitra_finetune",
    "tabdpt",
    "tabfm",
    "limix",
    "ldm_limix",
    "sap_rpt_1_oss",
    "survfm",
    "carte",
]

EXPECTED_DISTRIBUTIONS = {
    "numpy": ["numpy"],
    "scipy": ["scipy"],
    "pandas": ["pandas"],
    "sklearn": ["scikit-learn"],
    "xgboost": ["xgboost", "xgboost-cpu"],
    "catboost": ["catboost"],
    "torch": ["torch"],
    "tabpfn": ["tabpfn"],
    "survivalpfn": ["survivalpfn"],
    "tabicl": ["tabicl"],
    "mitra_finetune": ["mitra-finetune"],
    "tabdpt": ["tabdpt"],
    "tabfm": ["tabfm"],
    "limix": ["ldm-limix", "limix"],
    "ldm_limix": ["ldm-limix", "limix"],
    "sap_rpt_1_oss": ["sap-rpt-1-oss", "sap_rpt_1_oss"],
    "survfm": ["survfm-rmst", "survfm"],
    "carte": ["carte-ai", "carte"],
}

API_CHECKS = {
    "numpy": ["__version__", "asarray", "linalg.eigh", "linalg.svd", "isfinite"],
    "scipy": ["__version__", "linalg.eigh", "optimize.minimize", "special.ndtri", "stats"],
    "pandas": ["__version__", "DataFrame", "read_csv"],
    "sklearn": [
        "__version__",
        "ExtraTreesRegressor",
        "HistGradientBoostingRegressor",
        "SVR",
        "Ridge",
    ],
    "xgboost": ["__version__", "XGBRegressor", "XGBClassifier", "XGBRanker"],
    "catboost": ["__version__", "CatBoostRegressor", "CatBoostClassifier"],
    "torch": ["__version__", "tensor", "cuda.is_available", "cuda.device_count"],
    "tabpfn": ["TabPFNRegressor", "TabPFNClassifier", "constants.ModelVersion"],
    "survivalpfn": ["SurvivalEstimator"],
    "tabicl": ["TabICLRegressor", "TabICLClassifier"],
    "mitra_finetune": ["MitraFinetune"],
    "tabdpt": ["TabDPTRegressor", "TabDPTClassifier"],
    "tabfm": [],
    "limix": [],
    "ldm_limix": [],
    "sap_rpt_1_oss": [],
    "survfm": [],
    "carte": [],
}


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def _installed_distributions() -> list[dict[str, str | None]]:
    rows = []
    for dist in importlib.metadata.distributions():
        name = None
        try:
            name = dist.metadata.get("Name")
        except Exception:
            name = None
        rows.append({
            "name": name or getattr(dist, "name", None),
            "normalized_name": _normalize_dist_name(name or getattr(dist, "name", "")),
            "version": getattr(dist, "version", None),
        })
    rows.sort(key=lambda r: (str(r["normalized_name"]), str(r["name"])))
    return rows


def _resolve_api(obj, dotted: str) -> bool:
    cur = obj
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return True


def _inspect_module(module_name: str, dist_rows: list[dict[str, str | None]]) -> dict:
    info = {
        "module": module_name,
        "discoverable": False,
        "imported": False,
        "version": None,
        "module_path": None,
        "origin": None,
        "import_error_type": None,
        "import_error_message": None,
        "matching_distributions": [],
        "missing_distribution": False,
        "ambiguous_distribution": False,
        "apis": {},
    }
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception as exc:
        info["import_error_type"] = type(exc).__name__
        info["import_error_message"] = str(exc)[:300]
        spec = None
    expected = {_normalize_dist_name(x) for x in EXPECTED_DISTRIBUTIONS.get(module_name, [module_name])}
    matches = [d for d in dist_rows if d["normalized_name"] in expected]
    info["matching_distributions"] = [{"name": d["name"], "version": d["version"]} for d in matches]
    info["missing_distribution"] = len(matches) == 0
    info["ambiguous_distribution"] = len(matches) > 1
    if spec is None:
        return info
    info["discoverable"] = True
    info["origin"] = getattr(spec, "origin", None)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        info["import_error_type"] = type(exc).__name__
        info["import_error_message"] = str(exc)[:300]
        return info
    info["imported"] = True
    version = getattr(module, "__version__", None)
    if version is None and len(matches) == 1:
        version = matches[0]["version"]
    info["version"] = str(version) if version is not None else None
    try:
        info["module_path"] = getattr(module, "__file__", None)
    except Exception:
        info["module_path"] = None
    for dotted in API_CHECKS.get(module_name, []):
        try:
            info["apis"][dotted] = bool(_resolve_api(module, dotted))
        except Exception:
            info["apis"][dotted] = False
    if module_name == "torch":
        try:
            info["torch_cuda_available"] = bool(module.cuda.is_available())
            info["torch_cuda_device_count"] = int(module.cuda.device_count())
        except Exception as exc:
            info["torch_cuda_error_type"] = type(exc).__name__
            info["torch_cuda_error_message"] = str(exc)[:300]
    return info


def _cpu_memory_info() -> dict:
    out = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "platform_machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "sensitive_host_identifiers_omitted": True,
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        models = [line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.lower().startswith("model name")]
        if models:
            out["cpu_model"] = models[0]
    except Exception:
        out["cpu_model"] = None
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        total = None
        available = None
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1])
        out["mem_total_kib"] = total
        out["mem_available_kib"] = available
    except Exception:
        out["mem_total_kib"] = None
        out["mem_available_kib"] = None
    try:
        nvidia_nodes = sorted(p.name for p in Path("/dev").glob("nvidia*"))
    except Exception:
        nvidia_nodes = []
    out["nvidia_device_nodes"] = nvidia_nodes
    out["nvidia_device_nodes_present"] = bool(nvidia_nodes)
    return out


def main() -> int:
    dist_rows = _installed_distributions()
    modules = {}
    for name in TARGET_MODULES:
        modules[name] = _inspect_module(name, dist_rows)
    result = {
        "schema_version": "m32a-kaggle-native-runtime-diagnostic-v1",
        "read_only": True,
        "no_install_download_network_model_fit_or_config_change": True,
        "python_executable_kind": "venv_or_system_path_reported_without_hostname",
        "environment": _cpu_memory_info(),
        "installed_distributions": dist_rows,
        "modules": modules,
        "missing_modules": sorted(k for k, v in modules.items() if not v["imported"]),
        "import_errors": {
            k: {
                "type": v["import_error_type"],
                "message": v["import_error_message"],
            }
            for k, v in modules.items()
            if v["import_error_type"] is not None
        },
        "ambiguous_distributions": {
            k: v["matching_distributions"]
            for k, v in modules.items()
            if v["ambiguous_distribution"]
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
