"""Original censoring-aware native discrete-time survival architecture.

The model is a small PyTorch block-attention network (kept lazy so the local
main environment without torch can still import and test the mathematical
contracts). It consumes authoritative M5 encoded features grouped into modality
blocks, explicit per-patient raw block-presence masks and missing-modality
tokens, and outputs interval hazards for a censoring-aware discrete-time
likelihood with optional comparable-pair ranking.

No external pretrained weights are used. Training happens only on authorized
training folds; outer validation outcomes are only used for scoring.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

NATIVE_DEFAULT_BINS_DAYS = (0, 90, 180, 365, 545, 730, 910, 1095, 1275, 1460, 1825, 2555, 3650)
NATIVE_BLOCK_ORDER = (
    "clinical_baseline",
    "clinical_enhancements",
    "ecog",
    "vitals",
    "qs1",
    "qs2",
    "ecg",
    "prior_med",
    "prior_rad",
    "prior_sur",
    "medical_history",
    "concomitant_med",
    "safety",
)


class NativeSurvivalError(RuntimeError):
    """Invalid native survival architecture/input contract."""


def assign_time_bins(times: Sequence[float] | np.ndarray, bin_edges: Sequence[float]) -> np.ndarray:
    edges = np.asarray(bin_edges, dtype=float).reshape(-1)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0.0):
        raise NativeSurvivalError("bin_edges must be strictly increasing with at least two edges")
    t = np.asarray(times, dtype=float).reshape(-1)
    if len(t) == 0 or not bool(np.isfinite(t).all()) or bool(np.any(t < 0.0)):
        raise NativeSurvivalError("times must be non-empty finite non-negative values")
    idx = np.searchsorted(edges, t, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2).astype(np.int64)


def _clip_hazards(hazards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(hazards, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise NativeSurvivalError("hazards must be a non-empty 2D array")
    if not bool(np.isfinite(arr).all()):
        raise NativeSurvivalError("hazards contain non-finite values")
    return np.clip(arr, eps, 1.0 - eps)


def discrete_time_negative_log_likelihood_numpy(
    hazards: Sequence[Sequence[float]] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    bin_edges: Sequence[float],
) -> float:
    """Censoring-aware discrete-time negative log-likelihood (mean over rows).

    An observed event in bin k contributes
    ``log h_k + sum_{j<k} log(1-h_j)``. A right-censored observation in bin k
    contributes ``sum_{j<=k} log(1-h_j)`` (survived through the censoring bin;
    censored patients are never treated as confirmed non-progressors).
    """

    h = _clip_hazards(hazards)
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    if len(t) != h.shape[0] or len(e) != h.shape[0]:
        raise NativeSurvivalError("hazards/time/event length mismatch")
    if not bool(np.isin(e, [0, 1]).all()):
        raise NativeSurvivalError("events must be binary 0/1")
    bins = assign_time_bins(t, bin_edges)
    if int(np.max(bins)) >= h.shape[1]:
        raise NativeSurvivalError("time bin index exceeds hazard columns")
    log_h = np.log(h)
    log_1mh = np.log(1.0 - h)
    cum_before = np.zeros_like(log_1mh)
    cum_before[:, 1:] = np.cumsum(log_1mh[:, :-1], axis=1)
    cum_incl = np.cumsum(log_1mh, axis=1)
    row_idx = np.arange(len(t))
    event_ll = log_h[row_idx, bins] + cum_before[row_idx, bins]
    censor_ll = cum_incl[row_idx, bins]
    ll = np.where(e == 1, event_ll, censor_ll)
    return float(-np.mean(ll))


def comparable_pair_mask(times: Sequence[float] | np.ndarray, events: Sequence[int] | np.ndarray) -> np.ndarray:
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    if len(t) != len(e):
        raise NativeSurvivalError("times/events length mismatch")
    if not bool(np.isin(e, [0, 1]).all()):
        raise NativeSurvivalError("events must be binary 0/1")
    return (e[:, None] == 1) & (t[:, None] < t[None, :])


def pairwise_ranking_loss_numpy(
    risk_scores: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
) -> float:
    s = np.asarray(risk_scores, dtype=float).reshape(-1)
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    if len(s) != len(t) or len(t) != len(e) or len(s) == 0:
        raise NativeSurvivalError("risk_scores/times/events length mismatch")
    if not bool(np.isfinite(s).all()):
        raise NativeSurvivalError("risk_scores must be finite")
    mask = comparable_pair_mask(t, e)
    if not bool(mask.any()):
        return 0.0
    diff = s[:, None] - s[None, :]
    # softplus(-(s_i - s_j)) = log(1 + exp(-(s_i - s_j)))
    soft = np.logaddexp(0.0, -diff[mask])
    return float(np.mean(soft))


def discrete_time_objective_numpy(
    hazards: Sequence[Sequence[float]] | np.ndarray,
    risk_scores: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    bin_edges: Sequence[float],
    pairwise_lambda: float = 0.0,
) -> dict[str, float]:
    nll = discrete_time_negative_log_likelihood_numpy(hazards, times, events, bin_edges)
    rank = pairwise_ranking_loss_numpy(risk_scores, times, events)
    lam = float(pairwise_lambda)
    if not np.isfinite(lam) or lam < 0.0:
        raise NativeSurvivalError("pairwise_lambda must be finite >= 0")
    return {"negative_log_likelihood": nll, "pairwise_ranking_loss": rank, "total_loss": nll + lam * rank}


def predict_rmst_from_hazards_numpy(
    hazards: Sequence[Sequence[float]] | np.ndarray,
    bin_edges: Sequence[float],
    horizon_days: float = 1095.0,
) -> np.ndarray:
    """Trapezoidal RMST over discrete-interval hazard survival endpoints.

    Within each bin interval survival is linearly interpolated between interval
    start/end survival values; beyond the last bin edge survival remains at its
    last endpoint if the horizon extends further.
    """

    h = _clip_hazards(hazards)
    edges = np.asarray(bin_edges, dtype=float).reshape(-1)
    if h.shape[1] != len(edges) - 1:
        raise NativeSurvivalError("hazards columns must equal len(bin_edges) - 1")
    horizon = float(horizon_days)
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise NativeSurvivalError("horizon_days must be finite and strictly positive")
    n = h.shape[0]
    survival_start = np.ones(n, dtype=float)
    rmst = np.zeros(n, dtype=float)
    for k in range(h.shape[1]):
        a = float(edges[k])
        b = float(edges[k + 1])
        if horizon <= a:
            break
        dur = b - a
        survival_end = survival_start * (1.0 - h[:, k])
        if horizon >= b:
            rmst += 0.5 * (survival_start + survival_end) * dur
            survival_start = survival_end
        else:
            frac = (horizon - a) / dur
            survival_h = survival_start * (1.0 - h[:, k] * frac)
            rmst += 0.5 * (survival_start + survival_h) * (horizon - a)
            survival_start = survival_h
            break
    last_edge = float(edges[-1])
    if horizon > last_edge:
        rmst += survival_start * (horizon - last_edge)
    if not bool(np.isfinite(rmst).all()):
        raise NativeSurvivalError("Non-finite native RMST")
    return rmst.astype(float)


def risk_from_interval_hazards_numpy(
    hazards: Sequence[Sequence[float]] | np.ndarray,
    bin_edges: Sequence[float],
    horizon_days: float = 1095.0,
) -> np.ndarray:
    return -predict_rmst_from_hazards_numpy(hazards, bin_edges, horizon_days)


def encoded_column_block_map(
    encoded_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    raw_feature_names: Sequence[str] | None = None,
) -> dict[str, str]:
    """Map M5 encoded columns to their authoritative raw feature block."""

    raw_names = list(feature_blocks) if raw_feature_names is None else [str(x) for x in raw_feature_names]
    raw_set = set(raw_names)
    blocks = {str(name): str(feature_blocks[name]) for name in raw_names if name in feature_blocks}
    if not encoded_columns:
        raise NativeSurvivalError("encoded_columns must be non-empty")
    # Longest raw name first avoids any prefix ambiguity.
    ordered_raw = sorted(blocks, key=lambda x: (-len(x), x))
    out: dict[str, str] = {}
    for col in encoded_columns:
        name = str(col)
        matched: str | None = None
        if name in raw_set and name in blocks:
            matched = name
        else:
            for raw in ordered_raw:
                if name == raw or name.startswith(raw + "__"):
                    matched = raw
                    break
        if matched is None:
            raise NativeSurvivalError(
                f"Encoded column {name!r} cannot be assigned to an authoritative M5 feature block"
            )
        out[name] = blocks[matched]
    return out


def build_block_layout(
    encoded_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    raw_feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    mapping = encoded_column_block_map(encoded_columns, feature_blocks, raw_feature_names)
    by_block: dict[str, list[int]] = {}
    for idx, col in enumerate(encoded_columns):
        block = mapping[str(col)]
        by_block.setdefault(block, []).append(idx)
    ordered_names = [b for b in NATIVE_BLOCK_ORDER if b in by_block]
    ordered_names += sorted(b for b in by_block if b not in ordered_names)
    return {
        "block_names": ordered_names,
        "block_column_indices": [by_block[b] for b in ordered_names],
        "encoded_column_to_block": mapping,
        "block_dims": [len(by_block[b]) for b in ordered_names],
    }


def compute_block_presence_masks(
    raw_frame: pd.DataFrame,
    raw_feature_blocks: Mapping[str, str],
    block_names: Sequence[str],
) -> np.ndarray:
    """Explicit per-patient block availability from raw features (no outcomes)."""

    if not isinstance(raw_frame, pd.DataFrame):
        raise NativeSurvivalError("raw_frame must be a pandas DataFrame")
    n = len(raw_frame)
    masks = np.zeros((n, len(block_names)), dtype=np.float32)
    for j, block in enumerate(block_names):
        cols = [str(c) for c in raw_frame.columns if str(raw_feature_blocks.get(str(c), "")) == str(block)]
        if not cols:
            continue
        observed = np.zeros(n, dtype=bool)
        for col in cols:
            series = raw_frame[col]
            if pd.api.types.is_numeric_dtype(series):
                nonmissing = np.isfinite(pd.to_numeric(series, errors="coerce").to_numpy(dtype=float))
            else:
                text = series.astype("string").str.strip()
                nonmissing = (series.notna() & text.ne("").fillna(False).to_numpy(dtype=bool)).to_numpy(dtype=bool)
            observed |= nonmissing
        masks[:, j] = observed.astype(np.float32)
    return masks


def _torch_rmst_from_hazards(hazards: Any, bin_edges: Sequence[float], horizon_days: float) -> Any:
    import torch

    edges = [float(x) for x in bin_edges]
    horizon = float(horizon_days)
    n = hazards.shape[0]
    survival_start = torch.ones(n, dtype=hazards.dtype, device=hazards.device)
    rmst = torch.zeros(n, dtype=hazards.dtype, device=hazards.device)
    for k in range(hazards.shape[1]):
        a, b = edges[k], edges[k + 1]
        if horizon <= a:
            break
        dur = b - a
        survival_end = survival_start * (1.0 - hazards[:, k])
        if horizon >= b:
            rmst = rmst + 0.5 * (survival_start + survival_end) * dur
            survival_start = survival_end
        else:
            frac = (horizon - a) / dur
            survival_h = survival_start * (1.0 - hazards[:, k] * frac)
            rmst = rmst + 0.5 * (survival_start + survival_h) * (horizon - a)
            survival_start = survival_h
            break
    last_edge = edges[-1]
    if horizon > last_edge:
        rmst = rmst + survival_start * (horizon - last_edge)
    return rmst


def torch_discrete_time_loss(
    hazards: Any,
    risk_scores: Any,
    times: Any,
    events: Any,
    bin_edges: Sequence[float],
    pairwise_lambda: float = 0.0,
) -> Any:
    """Torch censoring-aware discrete-time NLL with optional pairwise ranking."""

    import torch

    eps = 1e-6
    h = torch.clamp(hazards, eps, 1.0 - eps)
    edges = torch.tensor([float(x) for x in bin_edges], dtype=times.dtype, device=times.device)
    bins = torch.clamp(torch.searchsorted(edges, times, right=True) - 1, 0, h.shape[1] - 1).long()
    log_h = torch.log(h)
    log_1mh = torch.log(1.0 - h)
    row_idx = torch.arange(h.shape[0], device=h.device)
    cum_before = torch.zeros_like(log_1mh)
    if h.shape[1] > 1:
        cum_before[:, 1:] = torch.cumsum(log_1mh[:, :-1], dim=1)
    cum_incl = torch.cumsum(log_1mh, dim=1)
    event_ll = log_h[row_idx, bins] + cum_before[row_idx, bins]
    censor_ll = cum_incl[row_idx, bins]
    ll = torch.where(events > 0.5, event_ll, censor_ll)
    nll = -torch.mean(ll)
    lam = float(pairwise_lambda)
    if lam <= 0.0:
        return nll
    mask = (events[:, None] > 0.5) & (times[:, None] < times[None, :])
    if not bool(mask.any().item()):
        return nll
    diff = risk_scores[:, None] - risk_scores[None, :]
    rank = torch.logaddexp(torch.zeros_like(diff), -diff)
    return nll + lam * torch.mean(rank[mask])


def build_native_survival_model(block_dims: Sequence[int], config: Mapping[str, Any]) -> Any:
    """Instantiate the lazy PyTorch block-attention discrete-time survival net."""

    import torch
    from torch import nn

    dims = [int(d) for d in block_dims]
    if not dims or any(d <= 0 for d in dims):
        raise NativeSurvivalError("block_dims must be a non-empty positive integer sequence")
    n_bins = len(config["bins_days"]) - 1
    d_model = int(config["d_model"])
    n_heads = int(config["n_heads"])
    n_layers = int(config["n_layers"])
    dim_feedforward = int(config["dim_feedforward"])
    dropout = float(config["dropout"])
    activation = str(config.get("activation", "gelu"))
    if d_model % n_heads != 0:
        raise NativeSurvivalError("d_model must be divisible by n_heads")
    if n_bins <= 0:
        raise NativeSurvivalError("At least one discrete-time bin is required")

    class NativeBlockAttentionSurvivalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block_dims = dims
            self.n_bins = n_bins
            self.block_projections = nn.ModuleList([nn.Linear(d, d_model) for d in dims])
            self.block_embedding = nn.Embedding(len(dims), d_model)
            self.missing_token = nn.Parameter(torch.zeros(d_model))
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.input_norm = nn.LayerNorm(d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.output_norm = nn.LayerNorm(d_model)
            self.dropout_layer = nn.Dropout(dropout)
            self.hazard_head = nn.Linear(d_model, n_bins)

        def forward(self, features: Any, presence: Any) -> Any:
            batch = features.shape[0]
            tokens = []
            offset = 0
            for block_idx, dim in enumerate(self.block_dims):
                block_x = features[:, offset : offset + dim]
                offset += dim
                projected = self.block_projections[block_idx](block_x)
                modality = self.block_embedding.weight[block_idx].unsqueeze(0).expand(batch, -1)
                token = self.input_norm(projected + modality)
                missing = (presence[:, block_idx] <= 0.5).unsqueeze(-1)
                missing_value = (self.missing_token.unsqueeze(0) + modality).expand(batch, -1)
                token = torch.where(missing, missing_value, token)
                tokens.append(token.unsqueeze(1))
            cls = self.cls_token.expand(batch, -1, -1)
            sequence = torch.cat([cls] + tokens, dim=1)
            encoded = self.encoder(sequence)
            pooled = self.dropout_layer(self.output_norm(encoded[:, 0, :]))
            logits = self.hazard_head(pooled)
            return torch.sigmoid(logits)

    return NativeBlockAttentionSurvivalNet()


def fit_predict_native_torch(
    *,
    X_train: np.ndarray,
    presence_train: np.ndarray,
    time_train: Sequence[float] | np.ndarray,
    event_train: Sequence[int] | np.ndarray,
    query_matrices: Mapping[str, tuple[np.ndarray, np.ndarray]],
    block_dims: Sequence[int],
    config: Mapping[str, Any],
    device: str = "cuda",
) -> dict[str, Any]:
    """Fit multi-seed native networks on training rows only and predict queries.

    ``query_matrices`` maps a case id to ``(encoded_matrix, presence_matrix)``.
    Interval hazards are averaged over predeclared seeds before RMST conversion.
    """

    import time

    import torch

    started = time.perf_counter()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise NativeSurvivalError("Native model requires CUDA when configured for cuda device")
    dev = torch.device(device)
    Xtr = np.asarray(X_train, dtype=np.float32)
    Ptr = np.asarray(presence_train, dtype=np.float32)
    times_np = np.asarray(time_train, dtype=np.float64).reshape(-1)
    events_np = np.asarray(event_train, dtype=np.float64).reshape(-1)
    if Xtr.ndim != 2 or Xtr.shape[1] != sum(int(d) for d in block_dims):
        raise NativeSurvivalError("Training matrix block dimension mismatch")
    if Ptr.shape != (Xtr.shape[0], len(block_dims)):
        raise NativeSurvivalError("Training presence mask shape mismatch")
    if len(times_np) != Xtr.shape[0] or len(events_np) != Xtr.shape[0]:
        raise NativeSurvivalError("Training target length mismatch")
    if not bool(np.isfinite(Xtr).all()) or not bool(np.isfinite(times_np).all()):
        raise NativeSurvivalError("Training matrix/time has non-finite values")
    bins = list(float(x) for x in config["bins_days"])
    horizon = float(config["primary_risk_horizon_days"])
    pairwise_lambda = float(config.get("pairwise_rank_lambda", 0.0))
    seeds = [int(s) for s in config["seeds"]]
    if not seeds:
        raise NativeSurvivalError("Native model requires predeclared seeds")
    seed_hazards: dict[str, list[np.ndarray]] = {case_id: [] for case_id in query_matrices}
    trained_parameters: list[int] = []
    model_loading_seconds = 0.0
    fit_seconds = 0.0
    inference_seconds = 0.0
    release_seconds = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        load_start = time.perf_counter()
        model = build_native_survival_model(block_dims, config).to(dev)
        model_loading_seconds += time.perf_counter() - load_start
        if not trained_parameters:
            trained_parameters.append(int(sum(p.numel() for p in model.parameters())))
        fit_start = time.perf_counter()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )
        X_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
        P_t = torch.tensor(Ptr, dtype=torch.float32, device=dev)
        T_t = torch.tensor(times_np, dtype=torch.float32, device=dev)
        E_t = torch.tensor(events_np, dtype=torch.float32, device=dev)
        batch_size = int(config.get("batch_size", 256))
        generator = torch.Generator(device=dev)
        generator.manual_seed(seed)
        for _epoch in range(int(config["epochs"])):
            model.train()
            permutation = torch.randperm(len(Xtr), generator=generator, device=dev)
            for start in range(0, len(Xtr), batch_size):
                idx = permutation[start : start + batch_size]
                hazards = model(X_t[idx], P_t[idx])
                risk_scores = -_torch_rmst_from_hazards(hazards, bins, horizon)
                loss = torch_discrete_time_loss(
                    hazards,
                    risk_scores,
                    T_t[idx],
                    E_t[idx],
                    bins,
                    pairwise_lambda=pairwise_lambda,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("grad_clip", 1.0)))
                optimizer.step()
        fit_seconds += time.perf_counter() - fit_start
        model.eval()
        inf_start = time.perf_counter()
        with torch.no_grad():
            for case_id, (q_x, q_p) in query_matrices.items():
                q_arr = np.asarray(q_x, dtype=np.float32)
                q_pres = np.asarray(q_p, dtype=np.float32)
                if q_arr.ndim != 2 or q_arr.shape[1] != Xtr.shape[1]:
                    raise NativeSurvivalError(f"Query case {case_id} feature dimension mismatch")
                if q_pres.shape != (q_arr.shape[0], len(block_dims)):
                    raise NativeSurvivalError(f"Query case {case_id} presence mask shape mismatch")
                hazards_out = model(
                    torch.tensor(q_arr, dtype=torch.float32, device=dev),
                    torch.tensor(q_pres, dtype=torch.float32, device=dev),
                ).detach().cpu().numpy()
                seed_hazards[case_id].append(hazards_out)
        inference_seconds += time.perf_counter() - inf_start
        release_start = time.perf_counter()
        del model, optimizer, X_t, P_t, T_t, E_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        release_seconds += time.perf_counter() - release_start
    mean_hazards = {
        case_id: np.mean(np.stack(arrs, axis=0), axis=0)
        for case_id, arrs in seed_hazards.items()
    }
    case_risks = {
        case_id: risk_from_interval_hazards_numpy(hazards, bins, horizon)
        for case_id, hazards in mean_hazards.items()
    }
    gpu_peak_allocated = None
    gpu_peak_reserved = None
    if dev.type == "cuda":
        gpu_peak_allocated = int(torch.cuda.max_memory_allocated(dev))
        gpu_peak_reserved = int(torch.cuda.max_memory_reserved(dev))
        torch.cuda.reset_peak_memory_stats(dev)
    return {
        "case_predictions": case_risks,
        "case_hazards": mean_hazards,
        "metadata": {
            "architecture": config.get("architecture"),
            "seeds": seeds,
            "seed_ensemble_rule": config.get("seed_ensemble_rule"),
            "parameter_count": trained_parameters[0] if trained_parameters else None,
            "pairwise_rank_lambda": pairwise_lambda,
            "block_dims": [int(d) for d in block_dims],
            "n_blocks": len(block_dims),
            "primary_risk_horizon_days": horizon,
            "risk_conversion": "neg_predicted_rmst_1095_from_interval_hazards",
            "device": str(dev),
            "dtype": "float32",
            "runtime_seconds": float(time.perf_counter() - started),
            "total_wall_seconds": float(time.perf_counter() - started),
            "model_loading_seconds": float(model_loading_seconds),
            "fit_seconds": float(fit_seconds),
            "inference_seconds": float(inference_seconds),
            "release_seconds": float(release_seconds),
            "timing_measurement_status": "SEPARATE_MODEL_BUILD_FIT_INFERENCE_RELEASE_MEASURED",
            "fit_count": len(seeds),
            "predict_call_count": len(seeds) * len(query_matrices),
            "lifecycle": {
                "initialize_count": len(seeds),
                "fit_count": len(seeds),
                "predict_call_count": len(seeds) * len(query_matrices),
                "release_count": len(seeds),
                "multi_query_strategy": "one_fitted_seed_model_predicts_all_query_cases_then_released",
            },
            "gpu_peak_allocated_bytes": gpu_peak_allocated,
            "gpu_peak_reserved_bytes": gpu_peak_reserved,
        },
    }
