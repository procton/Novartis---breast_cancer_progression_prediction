#!/usr/bin/env python3
"""Isolated-environment inference worker for M8A eligible foundation models.

Run only inside the pinned isolated research environment (not the accepted
M1-K03 production environment). It never downloads weights: checkpoint paths
must already exist locally and are verified by the parent orchestrator.

Protocol: JSON request (path passed as argv[1]) specifying input/output NPZ and
jobs; each job names a model family, fixed config, checkpoint path, training
arrays and evaluation-case arrays. Output NPZ stores risk-score arrays keyed
``<job_id>__<case_id>__<risk_conversion>``; metadata JSON records timings and
non-patient diagnostics. No patient identifiers are passed or written.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _load_survpfn_modules(src_dir: str):
    """Load official SurvPFN model/artifact code without importing sksurv-only estimator."""
    base = Path(src_dir).resolve()
    for required in ("config.py", "_artifact.py", "transforms.py", "model.py"):
        if not (base / required).is_file():
            raise RuntimeError(f"Official SurvPFN source file missing: {base / required}")
    pkg_name = "_m8a_official_survpfn"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(base)]
    sys.modules[pkg_name] = pkg

    def _load(name: str, file: Path):
        full = f"{pkg_name}.{name}"
        spec = importlib.util.spec_from_file_location(full, file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load SurvPFN module {name}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("config", base / "config.py")
    _load("_artifact", base / "_artifact.py")
    _load("transforms", base / "transforms.py")
    model_mod = _load("model", base / "model.py")
    artifact_mod = sys.modules[f"{pkg_name}._artifact"]
    transforms_mod = sys.modules[f"{pkg_name}.transforms"]
    return model_mod, artifact_mod, transforms_mod


def _survivalpfn_rmst(dist, horizon_days: float, step_days: float = 1.0) -> np.ndarray:
    import torch

    grid = torch.arange(0.0, float(horizon_days) + step_days * 0.5, float(step_days), dtype=torch.float32)
    if float(grid[-1].item()) != float(horizon_days):
        grid = torch.cat([grid, torch.tensor([float(horizon_days)], dtype=torch.float32)])
    surv = dist.survival_function(grid)
    if not bool(torch.isfinite(surv).all()):
        raise RuntimeError("SurvivalPFN survival_function produced non-finite values")
    rmst = torch.trapz(surv, grid, dim=-1)
    if not bool(torch.isfinite(rmst).all()):
        raise RuntimeError("SurvivalPFN RMST integration produced non-finite values")
    return rmst.detach().cpu().numpy().astype(np.float64)


def _run_survivalpfn(job: Mapping[str, Any], x_train, tau, event, cases: Mapping[str, np.ndarray]):
    import torch
    from survivalpfn import SurvivalEstimator

    cfg = dict(job["model_config"])
    device = str(cfg.get("device", "cpu"))
    checkpoint = str(job["checkpoint_path"])
    est = SurvivalEstimator(device=device, model_path=checkpoint)
    t0 = time.perf_counter()
    est.fit(np.asarray(x_train, dtype=np.float32), np.asarray(event, dtype=np.float32), np.asarray(tau, dtype=np.float32))
    fit_seconds = time.perf_counter() - t0
    conversions = list(job["risk_conversions"])
    out: dict[str, np.ndarray] = {}
    predict_times: dict[str, float] = {}
    for case_id, X_eval in cases.items():
        t1 = time.perf_counter()
        with torch.no_grad():
            dist = est.predict_event_distribution(np.asarray(X_eval, dtype=np.float32))
            for conv in conversions:
                if conv == "neg_median":
                    risk = -dist.median().detach().cpu().numpy().astype(np.float64)
                elif conv.startswith("neg_rmst_"):
                    h = float(conv.split("_")[-1])
                    risk = -_survivalpfn_rmst(dist, h, step_days=float(cfg.get("grid_step_days", 1.0)))
                elif conv.startswith("progression_prob_"):
                    h = float(conv.split("_")[-1])
                    s_t = dist.survival_function(torch.tensor([h], dtype=torch.float32))[:, 0]
                    risk = (1.0 - s_t).detach().cpu().numpy().astype(np.float64)
                else:
                    raise RuntimeError(f"Unsupported SurvivalPFN risk conversion: {conv}")
                if not bool(np.isfinite(risk).all()):
                    raise RuntimeError(f"SurvivalPFN produced non-finite risk for {conv}")
                out[f"{job['job_id']}__{case_id}__{conv}"] = risk
        predict_times[case_id] = time.perf_counter() - t1
    return out, {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_times,
        "upstream_max_feature_size": int(getattr(est, "max_feature_size", -1) or -1),
        "model_config_keys": sorted(map(str, est.icl_model.model_config.keys())),
        "time_transform": str(est.icl_model.model_config.get("time_transform")),
        "device": device,
    }


def _run_survpfn(job: Mapping[str, Any], x_train, tau, event, cases: Mapping[str, np.ndarray]):
    import torch

    cfg = dict(job["model_config"])
    device = str(cfg.get("device", "cpu"))
    x_train = np.asarray(x_train, dtype=np.float32)
    if x_train.ndim != 2 or not (2 <= x_train.shape[1] <= 10):
        raise RuntimeError(f"SurvPFN documented supported feature range is 2-10 columns; got {x_train.shape}")
    src_dir = job.get("survpfn_src")
    if not src_dir:
        raise RuntimeError("SurvPFN job missing survpfn_src")
    model_mod, artifact_mod, transforms_mod = _load_survpfn_modules(str(src_dir))
    t0 = time.perf_counter()
    sf_cfg, state_dict, bucket_edges, artifact_meta = artifact_mod.load_artifact(job["checkpoint_path"])
    model = model_mod.SurvPFNNet(
        embedding_size=sf_cfg.embedding_dim,
        num_attention_heads=sf_cfg.n_attention_heads,
        mlp_hidden_size=sf_cfg.hidden_dim,
        num_layers=sf_cfg.n_layers,
        num_outputs=sf_cfg.n_buckets,
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()
    target_transform = transforms_mod.TargetTransform().fit(
        torch.from_numpy(np.asarray(tau, dtype=np.float32)),
        torch.from_numpy(np.asarray(event, dtype=np.float32)),
    )
    network = model
    load_seconds = time.perf_counter() - t0
    n_train = int(x_train.shape[0])
    x_support = torch.from_numpy(x_train).to(device)
    ev_support = torch.from_numpy(np.asarray(event, dtype=np.float32)).to(device)
    y_norm = target_transform.transform(
        torch.from_numpy(np.asarray(tau, dtype=np.float32))
    ).to(device)
    cat_mask = torch.zeros(x_train.shape[1] + 1, dtype=torch.bool, device=device)
    cat_mask[-1] = True
    from pfns.bar_distribution import FullSupportBarDistribution

    dist = FullSupportBarDistribution(borders=bucket_edges.to(device))
    out: dict[str, np.ndarray] = {}
    predict_times: dict[str, float] = {}
    for case_id, X_eval in cases.items():
        X_eval = np.asarray(X_eval, dtype=np.float32)
        if X_eval.ndim != 2 or X_eval.shape[1] != x_train.shape[1]:
            raise RuntimeError(f"SurvPFN evaluation feature mismatch: {X_eval.shape}")
        t1 = time.perf_counter()
        with torch.no_grad():
            X_test = torch.from_numpy(X_eval).to(device)
            n_test = int(X_test.shape[0])
            x_full = torch.cat([x_support, X_test], dim=0).unsqueeze(0)
            event_col = torch.ones(1, n_train + n_test, 1, device=device, dtype=torch.float32)
            event_col[0, :n_train, 0] = ev_support
            x_full = torch.cat([x_full, event_col], dim=-1)
            logits = network(
                (x_full, y_norm.unsqueeze(0)),
                single_eval_pos=n_train,
                cat_mask=cat_mask,
            )[0]
            mean_norm = dist.mean(logits)
            mean_log = mean_norm * target_transform.std_.to(device) + target_transform.mean_.to(device)
            risk = (-mean_log).detach().cpu().numpy().astype(np.float64)
        if not bool(np.isfinite(risk).all()):
            raise RuntimeError("SurvPFN produced non-finite risk")
        out[f"{job['job_id']}__{case_id}__official_predict_risk"] = risk
        predict_times[case_id] = time.perf_counter() - t1
    meta = {
        "fit_seconds": load_seconds,
        "predict_seconds": predict_times,
        "survpfn_config": {
            "embedding_dim": int(sf_cfg.embedding_dim),
            "hidden_dim": int(sf_cfg.hidden_dim),
            "n_attention_heads": int(sf_cfg.n_attention_heads),
            "n_layers": int(sf_cfg.n_layers),
            "n_buckets": int(sf_cfg.n_buckets),
            "is_ablation": bool(sf_cfg.is_ablation),
        },
        "supported_feature_range": [2, 10],
        "bucket_edges_count": int(bucket_edges.numel()),
        "bucket_edge_min": float(bucket_edges.min().item()),
        "bucket_edge_max": float(bucket_edges.max().item()),
        "artifact_meta_keys": sorted(map(str, artifact_meta.keys())) if isinstance(artifact_meta, dict) else [],
        "device": device,
    }
    return out, meta


def _run_tabicl(job: Mapping[str, Any], x_train, target_train, cases: Mapping[str, np.ndarray]):
    cfg = dict(job["model_config"])
    from tabicl import TabICLRegressor

    t0 = time.perf_counter()
    reg = TabICLRegressor(
        model_path=str(job["checkpoint_path"]),
        allow_auto_download=False,
        checkpoint_version=str(cfg.get("checkpoint_filename", "tabicl-regressor-v2-20260212.ckpt")),
        device=str(cfg.get("device", "cpu")),
        random_state=int(cfg.get("random_state", 0)),
        n_estimators=int(cfg.get("n_estimators", 8)),
        batch_size=int(cfg.get("batch_size", 8)),
        kv_cache=cfg.get("kv_cache", False),
        use_amp=cfg.get("use_amp", False),
        outlier_threshold=float(cfg.get("outlier_threshold", 4.0)),
        memory_budget_mb=int(cfg.get("memory_budget_mb", 1024)),
    )
    reg.fit(np.asarray(x_train, dtype=np.float32), np.asarray(target_train, dtype=np.float32))
    fit_seconds = time.perf_counter() - t0
    out: dict[str, np.ndarray] = {}
    predict_times: dict[str, float] = {}
    case_items = [(str(cid), np.asarray(mat, dtype=np.float32)) for cid, mat in cases.items()]
    # Clean prediction is always evaluated as its own single-case call so it matches the
    # saved clean fold artifact exactly; stress cases may then be concatenated into one
    # predict call (query rows conditionally independent given context) to amortise CPU
    # context encoding cost. This does not change the fitted context/target or weights.
    batched_cases = False
    pending_items: list[tuple[str, np.ndarray]] = []
    if "clean" in cases and len(case_items) > 1:
        clean_mat = np.asarray(cases["clean"], dtype=np.float32)
        t1 = time.perf_counter()
        clean_pred = np.asarray(reg.predict(clean_mat), dtype=np.float64).reshape(-1)
        if not bool(np.isfinite(clean_pred).all()):
            raise RuntimeError("TabICL produced non-finite clean prediction")
        out[f"{job['job_id']}__clean__neg_predicted_pseudo_rmst"] = -clean_pred
        predict_times["clean"] = time.perf_counter() - t1
        batch_items = [(str(cid), np.asarray(mat, dtype=np.float32)) for cid, mat in cases.items() if str(cid) != "clean"]
    else:
        batch_items = case_items
    if len(batch_items) == 1:
        case_id, X_eval = batch_items[0]
        t1 = time.perf_counter()
        pred = np.asarray(reg.predict(X_eval), dtype=np.float64).reshape(-1)
        if not bool(np.isfinite(pred).all()):
            raise RuntimeError("TabICL produced non-finite prediction")
        out[f"{job['job_id']}__{case_id}__neg_predicted_pseudo_rmst"] = -pred
        predict_times[case_id] = time.perf_counter() - t1
    elif len(batch_items) > 1:
        t1 = time.perf_counter()
        lengths = [int(m.shape[0]) for _cid, m in batch_items]
        concatenated = np.concatenate([m for _cid, m in batch_items], axis=0)
        all_pred = np.asarray(reg.predict(concatenated), dtype=np.float64).reshape(-1)
        if all_pred.shape[0] != int(sum(lengths)) or not bool(np.isfinite(all_pred).all()):
            raise RuntimeError("TabICL batched-case prediction produced non-finite or missized output")
        elapsed = time.perf_counter() - t1
        offset = 0
        for (case_id, _m), length in zip(batch_items, lengths):
            pred = all_pred[offset : offset + length]
            offset += length
            out[f"{job['job_id']}__{case_id}__neg_predicted_pseudo_rmst"] = -pred
            predict_times[case_id] = elapsed
        batched_cases = True
    del reg
    gc.collect()
    return out, {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_times,
        "n_estimators": int(cfg.get("n_estimators", 8)),
        "kv_cache": cfg.get("kv_cache", False),
        "device": str(cfg.get("device", "cpu")),
        "allow_auto_download": False,
        "batched_query_across_cases": batched_cases,
        "total_query_rows": int(sum(int(m.shape[0]) for _cid, m in case_items)),
        "clean_predicted_separately_single_case": bool("clean" in cases and len(case_items) > 1),
    }


def _mlp(in_dim: int, hidden_dim: int, out_dim: int):
    import torch
    from torch import nn

    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))


def _breslow_neg_partial_log_likelihood(risk, time, event, group_first_idx, group_deaths):
    import torch
    import torch.nn.functional as F

    # time is pre-sorted ascending by outer helper; risk aligned to that order.
    event_sorted = event[torch.argsort(time, stable=True)]
    # Use explicit risk-set sums grouped by unique observed times.
    exp_risk = torch.exp(risk)
    rev_cumsum = torch.flip(torch.cumsum(torch.flip(exp_risk, dims=[0]), dim=0), dims=[0])
    terms = event_sorted * risk
    log_risk = torch.log(rev_cumsum[group_first_idx] + 1e-30)
    return -torch.sum(terms) + torch.sum(group_deaths * log_risk)


def _run_neural_cox(job: Mapping[str, Any], x_train, tau, event, cases: Mapping[str, np.ndarray]):
    import torch

    cfg = dict(job["model_config"])
    torch.set_num_threads(int(cfg.get("torch_num_threads", 1)))
    torch.manual_seed(int(cfg.get("seed", 0)))
    device = str(cfg.get("device", "cpu"))
    X = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(device)
    t = np.asarray(tau, dtype=np.float64).reshape(-1)
    e = np.asarray(event, dtype=np.float64).reshape(-1)
    if len(t) != len(X) or len(e) != len(X):
        raise RuntimeError("Neural Cox train/target length mismatch")
    sort_idx = np.argsort(t, kind="mergesort")
    t_sorted = t[sort_idx]
    e_sorted = e[sort_idx]
    unique_times, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    deaths = np.asarray([np.sum(e_sorted[first:first + count]) for first, count in zip(first_idx, counts)], dtype=float)
    event_group_first = torch.from_numpy(first_idx.astype(np.int64)).to(device)
    event_group_deaths = torch.from_numpy(deaths.astype(np.float32)).to(device)
    order_t = torch.from_numpy(sort_idx.astype(np.int64)).to(device)
    event_t = torch.from_numpy(e.astype(np.float32)).to(device)
    t0 = time.perf_counter()
    network = _mlp(X.shape[1], int(cfg.get("hidden_dim", 16)), 1).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=float(cfg.get("learning_rate", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
    final_loss = None
    for _epoch in range(int(cfg.get("epochs", 200))):
        optimizer.zero_grad()
        risk = network(X).squeeze(-1)
        risk_sorted = risk[order_t]
        loss = _breslow_neg_partial_log_likelihood(
            risk_sorted, torch.from_numpy(t_sorted.astype(np.float32)).to(device), event_t[order_t],
            event_group_first, event_group_deaths,
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Neural Cox produced non-finite loss")
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())
    fit_seconds = time.perf_counter() - t0
    out = {}
    predict_times = {}
    for case_id, X_eval in cases.items():
        t1 = time.perf_counter()
        with torch.no_grad():
            risk = network(torch.from_numpy(np.asarray(X_eval, dtype=np.float32)).to(device)).squeeze(-1)
            values = risk.detach().cpu().numpy().astype(np.float64)
        if not bool(np.isfinite(values).all()):
            raise RuntimeError("Neural Cox produced non-finite prediction")
        out[f"{job['job_id']}__{case_id}__neural_cox_linear_log_risk"] = values
        predict_times[case_id] = time.perf_counter() - t1
    return out, {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_times,
        "final_loss": final_loss,
        "epochs": int(cfg.get("epochs", 200)),
        "hidden_dim": int(cfg.get("hidden_dim", 16)),
        "device": device,
    }


def _run_discrete_time_nn(job: Mapping[str, Any], x_train, tau, event, cases: Mapping[str, np.ndarray]):
    import torch

    cfg = dict(job["model_config"])
    torch.set_num_threads(int(cfg.get("torch_num_threads", 1)))
    torch.manual_seed(int(cfg.get("seed", 0)))
    device = str(cfg.get("device", "cpu"))
    X = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(device)
    t = np.asarray(tau, dtype=np.float64).reshape(-1)
    e = np.asarray(event, dtype=np.float64).reshape(-1)
    edges = np.asarray(cfg["bins_days"], dtype=np.float64)
    if len(edges) < 3 or np.any(np.diff(edges) <= 0) or float(edges[0]) != 0.0:
        raise RuntimeError("Discrete-time bins must start at 0 and be strictly increasing")
    n_bins = len(edges) - 1
    bin_idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_bins - 1).astype(np.int64)
    bin_t = torch.from_numpy(bin_idx).to(device)
    event_t = torch.from_numpy(e.astype(np.float32)).to(device)
    T0 = time.perf_counter()
    network = _mlp(X.shape[1], int(cfg.get("hidden_dim", 16)), n_bins).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=float(cfg.get("learning_rate", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
    rows = torch.arange(len(t), device=device)
    final_loss = None
    for _epoch in range(int(cfg.get("epochs", 200))):
        optimizer.zero_grad()
        logits = network(X)
        log_h = torch.nn.functional.logsigmoid(logits)
        log_1mh = torch.nn.functional.logsigmoid(-logits)
        cum_log_1mh = torch.cumsum(log_1mh, dim=1)
        cum_before = torch.cat(
            [torch.zeros((logits.shape[0], 1), device=device), cum_log_1mh[:, :-1]], dim=1
        )
        event_term = log_h[rows, bin_t] + cum_before[rows, bin_t]
        censored_term = cum_log_1mh[rows, bin_t]
        ll = torch.where(event_t > 0.5, event_term, censored_term)
        loss = -torch.mean(ll)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Discrete-time NN produced non-finite loss")
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())
    fit_seconds = time.perf_counter() - T0
    horizon = float(cfg.get("risk_horizon_days", 1095.0))
    # Precompute interval widths to risk horizon for RMST risk conversion.
    widths = []
    for k in range(n_bins):
        start = float(edges[k])
        end = float(edges[k + 1]) if k < n_bins - 1 else float("inf")
        if start >= horizon:
            widths.append(0.0)
        else:
            widths.append(min(end, horizon) - start)
    widths_t = torch.tensor(widths, dtype=torch.float32, device=device)
    out = {}
    predict_times = {}
    for case_id, X_eval in cases.items():
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = network(torch.from_numpy(np.asarray(X_eval, dtype=np.float32)).to(device))
            hazards = torch.sigmoid(logits)
            survival_to_bin = torch.cumprod(1.0 - hazards, dim=1)
            survival_before = torch.cat(
                [torch.ones((hazards.shape[0], 1), device=device), survival_to_bin[:, :-1]], dim=1
            )
            rmst = torch.sum(survival_before * widths_t[None, :], dim=1)
            risk = (-rmst).detach().cpu().numpy().astype(np.float64)
        if not bool(np.isfinite(risk).all()):
            raise RuntimeError("Discrete-time NN produced non-finite risk")
        out[f"{job['job_id']}__{case_id}__neg_predicted_rmst_1095"] = risk
        predict_times[case_id] = time.perf_counter() - t1
    return out, {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_times,
        "final_loss": final_loss,
        "epochs": int(cfg.get("epochs", 200)),
        "bins": n_bins,
        "risk_horizon_days": horizon,
        "device": device,
    }


def run_request(request: Mapping[str, Any]) -> dict[str, Any]:
    input_npz = np.load(request["input_npz"], allow_pickle=False)
    outputs: dict[str, np.ndarray] = {}
    job_meta: dict[str, Any] = {}
    for job in request["jobs"]:
        prefix = str(job["array_prefix"])
        job_id = str(job["job_id"])
        model_kind = str(job["model_kind"])
        X_train = input_npz[f"{prefix}__X_train"]
        tau = input_npz[f"{prefix}__time_train"]
        event = input_npz[f"{prefix}__event_train"]
        target_train = input_npz[f"{prefix}__target_train"] if f"{prefix}__target_train" in input_npz.files else None
        cases = {
            str(case_id): input_npz[f"{prefix}__X_case_{case_id}"]
            for case_id in job["case_ids"]
        }
        t0 = time.perf_counter()
        if model_kind == "survivalpfn":
            out, meta = _run_survivalpfn(job, X_train, tau, event, cases)
        elif model_kind == "survpfn":
            out, meta = _run_survpfn(job, X_train, tau, event, cases)
        elif model_kind == "tabicl":
            if target_train is None:
                raise RuntimeError("TabICL job missing target_train (pseudo-observations)")
            out, meta = _run_tabicl(job, X_train, target_train, cases)
        elif model_kind == "neural_cox":
            out, meta = _run_neural_cox(job, X_train, tau, event, cases)
        elif model_kind == "discrete_time_nn":
            out, meta = _run_discrete_time_nn(job, X_train, tau, event, cases)
        else:
            raise RuntimeError(f"Unsupported M8A worker model_kind: {model_kind}")
        outputs.update(out)
        job_meta[job_id] = {
            **meta,
            "total_job_seconds": time.perf_counter() - t0,
            "n_train": int(X_train.shape[0]),
            "n_features": int(X_train.shape[1]),
            "n_cases": len(cases),
            "case_row_counts": {str(k): int(v.shape[0]) for k, v in cases.items()},
            "model_kind": model_kind,
        }
        gc.collect()
    np.savez_compressed(request["output_npz"], **outputs)
    metadata = {
        "worker_protocol": "m8a-worker-v1",
        "torch_version": None,
        "python_version": sys.version.split()[0],
        "jobs": job_meta,
    }
    try:
        import torch
        metadata["torch_version"] = str(torch.__version__)
        metadata["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    return metadata


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: foundation_worker.py REQUEST_JSON")
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    metadata = run_request(request)
    Path(request["metadata_json"]).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
