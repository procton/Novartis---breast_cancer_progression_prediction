"""Additional authoritative models for M16.2: Nelson-Aalen martingale XGBoost."""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import xgboost as xgb

from novartis_pfs.m16_2.config import MARTINGALE_PARAMS, compact_canonical_json


class MartingaleModelError(RuntimeError):
    """Invalid Nelson-Aalen or martingale regression computation."""


def nelson_aalen_cumulative_hazard(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Marginal Nelson-Aalen cumulative hazard estimated from training data only.

    H(t) = sum over unique event times u <= t of d(u) / Y(u), where Y(u) is the
    number of subjects with time >= u. Returns event-time table and a step
    function evaluator for arbitrary elapsed times.
    """

    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != len(tm) or len(ev) == 0:
        raise MartingaleModelError("Nelson-Aalen event/time length mismatch")
    if not bool(np.isin(ev, [0, 1]).all()):
        raise MartingaleModelError("Nelson-Aalen event indicator must be 0/1")
    if not bool(np.isfinite(tm).all()):
        raise MartingaleModelError("Nelson-Aalen time contains non-finite values")
    if int(np.sum(ev == 1)) == 0:
        raise MartingaleModelError("Nelson-Aalen requires at least one event")
    event_times = np.unique(tm[ev == 1])
    rows = []
    cumulative = 0.0
    for u in event_times:
        d_u = int(np.sum((ev == 1) & (tm == u)))
        y_u = int(np.sum(tm >= u))
        if y_u <= 0:
            raise MartingaleModelError("Non-positive risk set at event time")
        cumulative += float(d_u) / float(y_u)
        rows.append({"time": float(u), "events": d_u, "at_risk": y_u, "increment": float(d_u) / float(y_u), "cumulative_hazard": cumulative})
    return {
        "event_times": event_times,
        "cumulative_hazards": np.asarray([r["cumulative_hazard"] for r in rows], dtype=float),
        "table": rows,
    }


def nelson_aalen_evaluate(na: Mapping[str, Any], query_times: Sequence[float] | np.ndarray) -> np.ndarray:
    qt = np.asarray(query_times, dtype=float).reshape(-1)
    times = np.asarray(na["event_times"], dtype=float)
    hvals = np.asarray(na["cumulative_hazards"], dtype=float)
    pos = np.searchsorted(times, qt, side="right") - 1
    out = np.where(pos >= 0, hvals[np.maximum(pos, 0)], 0.0)
    return np.asarray(out, dtype=float)


def martingale_residual_targets(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    na = nelson_aalen_cumulative_hazard(ev, tm)
    H = nelson_aalen_evaluate(na, tm)
    target = ev.astype(float) - H
    if not bool(np.isfinite(target).all()):
        raise MartingaleModelError("Non-finite martingale targets")
    return target, {
        "n_subjects": int(len(ev)),
        "n_events": int(np.sum(ev == 1)),
        "n_unique_event_times": int(len(na["event_times"])),
        "max_cumulative_hazard": float(np.max(na["cumulative_hazards"])),
        "target_mean": float(np.mean(target)),
        "target_std": float(np.std(target, ddof=0)),
        "target_min": float(np.min(target)),
        "target_max": float(np.max(target)),
        "formula": "target_i = event_i - H(time_i)",
        "time_origin": "elapsed from Day-99 landmark = PROGRESSDAY - 99",
        "training_partition_only": True,
    }


@dataclass
class MartingaleXGBModel:
    booster: Any
    feature_dimension: int
    params: dict[str, Any]
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        X_train: Any,
        event: Sequence[int] | np.ndarray,
        time: Sequence[float] | np.ndarray,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> "MartingaleXGBModel":
        cfg = dict(MARTINGALE_PARAMS if params is None else params)
        X = np.asarray(X_train, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise MartingaleModelError("Martingale XGBoost X_train must be non-empty 2D")
        if not bool(np.isfinite(X).all()):
            raise MartingaleModelError("Martingale XGBoost X_train contains non-finite values")
        target, target_meta = martingale_residual_targets(event, time)
        if len(target) != X.shape[0]:
            raise MartingaleModelError("Martingale target row count mismatch")
        num_boost_round = int(cfg.pop("num_boost_round", 100))
        cfg.setdefault("objective", "reg:squarederror")
        t0 = _time.perf_counter()
        dtrain = xgb.DMatrix(X, label=target)
        booster = xgb.train(dict(cfg), dtrain, num_boost_round=num_boost_round)
        fit_seconds = float(_time.perf_counter() - t0)
        diag = {
            "model": "nelson_aalen_martingale_xgboost_squared_error",
            "params": {**dict(cfg), "num_boost_round": num_boost_round},
            "feature_dimension": int(X.shape[1]),
            "n_train_rows": int(X.shape[0]),
            "fit_seconds": fit_seconds,
            "target": target_meta,
            "risk_direction": "higher predicted martingale residual = greater progression risk",
            "validation_residual_targets_computed": False,
            "strong_regularization_note": "fixed shallow trees, min_child_weight=10, reg_lambda=5, eta=0.05, 100 rounds; no early stopping or validation tuning",
            "loss": "native xgboost reg:squarederror",
            "seed": int(cfg.get("seed", 0)),
        }
        return cls(booster=booster, feature_dimension=int(X.shape[1]), params=dict(cfg), diagnostics=diag)

    def predict_raw(self, X_query: Any) -> np.ndarray:
        X = np.asarray(X_query, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.feature_dimension:
            raise MartingaleModelError("Martingale query feature dimension mismatch")
        if not bool(np.isfinite(X).all()):
            raise MartingaleModelError("Martingale query contains non-finite values")
        out = np.asarray(self.booster.predict(xgb.DMatrix(X)), dtype=float).reshape(-1)
        if not bool(np.isfinite(out).all()):
            raise MartingaleModelError("Martingale model produced non-finite predictions")
        return out

    def state_fingerprint(self) -> str:
        raw = self.booster.predict(xgb.DMatrix(np.zeros((1, self.feature_dimension), dtype=float)))
        return compact_canonical_json({"diag": self.diagnostics, "probe": [float(v) for v in raw]})
