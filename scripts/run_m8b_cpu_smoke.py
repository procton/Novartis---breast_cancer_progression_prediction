#!/usr/bin/env python3
"""Run synthetic CPU complementary adapter smoke in isolated venv_cpu and write aggregate report."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.m8b.config import load_m8b_config, sha256_file  # noqa: E402


WORKER = r"""
import json, sys, platform, importlib.metadata as md
import numpy as np
sys.path.insert(0, sys.argv[1])
from novartis_pfs.m8b.config import load_m8b_config
from novartis_pfs.m8b.cpu_survival import predict_cpu_candidate
cfg, sha = load_m8b_config(sys.argv[2])
rng = np.random.default_rng(20261223)
n = 140
out = {"python_version": platform.python_version(), "packages": {}, "results": []}
for p in ("numpy", "pandas", "scipy", "scikit-learn", "scikit-survival", "catboost", "xgboost-cpu", "pytest"):
    try: out["packages"][p] = md.version(p)
    except Exception: out["packages"][p] = None
for cand in cfg["candidates"]:
    if cand.get("execution_scope") != "local_cpu_isolated":
        continue
    d = 30 if cand["feature_representation"] == "compact_encoded" else 80
    X = rng.normal(size=(n, d)).astype(np.float32)
    signal = 0.8 * X[:, 0] + 0.3 * X[:, 1]
    event_time = np.exp(4.0 - 0.7 * signal + rng.normal(scale=0.2, size=n))
    censor_time = np.exp(5.0 + rng.normal(scale=0.3, size=n))
    time = np.maximum(np.minimum(event_time, censor_time), 0.1)
    event = (event_time <= censor_time).astype(int)
    event[:24] = 1
    res = predict_cpu_candidate(cand, X, time, event, X)
    pred = np.asarray(res["predictions"], dtype=float)
    corr = float(np.corrcoef(pred, X[:, 0])[0, 1])
    out["results"].append({
        "candidate_id": cand["candidate_id"],
        "model_kind": cand["model_kind"],
        "feature_representation": cand["feature_representation"],
        "n_synthetic_rows": n,
        "synthetic_feature_columns_simulated": d,
        "finite": bool(np.isfinite(pred).all()),
        "risk_direction_pearson_with_synthetic_risk_feature": corr,
        "risk_direction_positive": bool(corr > 0.0),
        "risk_conversion": res["metadata"].get("risk_conversion"),
        "label_semantics": res["metadata"].get("label_semantics") or res["metadata"].get("structured_target"),
        "status": "PASS" if (np.isfinite(pred).all() and corr > 0.0) else "FAIL",
    })
print(json.dumps(out, sort_keys=True))
"""


def main() -> int:
    config_path = REPO_ROOT / "configs" / "m8b_gpu_research.json"
    config, config_sha = load_m8b_config(config_path)
    python = REPO_ROOT / "experiments" / "local" / "m8b" / "venv_cpu" / "bin" / "python"
    if not python.is_file():
        print(f"Isolated M8B CPU environment missing: {python}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [str(python), "-c", WORKER, str(REPO_ROOT / "src"), str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        return 1
    worker_out = json.loads(proc.stdout.strip().splitlines()[-1])
    all_pass = all(item["status"] == "PASS" for item in worker_out["results"])
    report = {
        "schema_version": "m8b-cpu-adapter-smoke-v1",
        "date": "2026-12-23",
        "milestone": "M8B.1",
        "config_sha256": config_sha,
        "status": "PASS" if all_pass else "FAILED",
        "synthetic_only": True,
        "contains_real_patient_data": False,
        "contains_patient_identifiers": False,
        "scope": "Local isolated CPU complementary adapters only; not model-selection evidence, not Kaggle GPU evidence, and not candidate CV results.",
        "environment": {
            "python_version": worker_out["python_version"],
            "packages": worker_out["packages"],
            "isolated_venv_path": "experiments/local/m8b/venv_cpu",
            "main_accepted_venv_unchanged": True,
        },
        "results": worker_out["results"],
        "limitations": [
            "Synthetic data only; metrics are feasibility/sign checks, never real registry performance.",
            "Full CPU CV campaign is optional future work and was not executed in M8B.1.",
        ],
    }
    report_path = REPO_ROOT / "reports" / "m8b_cpu_adapter_smoke.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report_path": str(report_path), "sha256": sha256_file(report_path), "candidate_count": len(report["results"])}, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
