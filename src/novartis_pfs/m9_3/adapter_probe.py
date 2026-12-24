#!/usr/bin/env python3
"""Isolated-venv environment and synthetic CPU adapter verification probe for M9.3.

Executed with experiments/local/m8b/venv_cpu/bin/python and repository src on
PYTHONPATH. Writes a single JSON object to stdout. Never accesses real patient
data, checkpoints or external network.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: adapter_probe.py M8B_CONFIG_JSON")
    config_path = Path(sys.argv[1]).resolve()
    src_path = Path(__file__).resolve().parents[2]
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    from novartis_pfs.m8b.cpu_survival import predict_cpu_candidate

    config = json.loads(config_path.read_text(encoding="utf-8"))
    wanted = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-survival", "catboost", "xgboost-cpu")
    packages = {}
    for name in wanted:
        try:
            packages[name] = md.version(name)
        except Exception:
            packages[name] = None
    out: dict[str, object] = {
        "python_version": platform.python_version(),
        "packages": packages,
        "results": [],
        "synthetic_only": True,
        "contains_real_patient_data": False,
    }
    rng = np.random.default_rng(20261223)
    n = 140
    for cand in config["candidates"]:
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
        out["synthetic_event_count"] = int(np.sum(event))
        out["synthetic_censored_count"] = int(len(event) - np.sum(event))
        out["synthetic_time_min"] = float(np.min(time))
        out["synthetic_time_max"] = float(np.max(time))
        res = predict_cpu_candidate(cand, X, time, event, X)
        pred = np.asarray(res["predictions"], dtype=float)
        corr = float(np.corrcoef(pred, X[:, 0])[0, 1])
        out["results"].append({
            "candidate_id": cand["candidate_id"],
            "model_kind": cand["model_kind"],
            "feature_representation": cand["feature_representation"],
            "risk_conversion": res["metadata"].get("risk_conversion"),
            "finite": bool(np.isfinite(pred).all()),
            "risk_direction_pearson_with_synthetic_risk_feature": corr,
            "risk_direction_positive": bool(corr > 0.0),
            "label_semantics": res["metadata"].get("label_semantics") or res["metadata"].get("structured_target"),
            "loss_function": res["metadata"].get("loss_function"),
            "native_output": res["metadata"].get("native_output"),
            "adapter_metadata": res["metadata"],
            "status": "PASS" if (bool(np.isfinite(pred).all()) and corr > 0.0) else "FAIL",
        })
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
