"""Local CPU complementary survival adapters (CatBoost, RandomSurvivalForest, ExtraSurvivalTrees).

Dependencies are imported lazily so the main accepted local environment remains
unchanged; the isolated CPU research environment (Python 3.12,
catboost==1.2.10, scikit-survival==0.28.0) is used for local execution.
All labels use observed event indicators and landmark-relative survival times.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


class CpuSurvivalError(RuntimeError):
    """Invalid CPU complementary survival model contract or dependency state."""


def _validate_native_arrays(
    X_train: np.ndarray,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xtr = np.asarray(X_train, dtype=np.float32)
    xq = np.asarray(X_query, dtype=np.float32)
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if xtr.ndim != 2 or xq.ndim != 2 or xtr.shape[0] == 0 or xq.shape[0] == 0:
        raise CpuSurvivalError("Training/query matrices must be non-empty 2D arrays")
    if xtr.shape[1] != xq.shape[1]:
        raise CpuSurvivalError("Training/query feature count mismatch")
    if len(t) != xtr.shape[0] or len(e) != xtr.shape[0]:
        raise CpuSurvivalError("Training time/event length mismatch")
    if not bool(np.isfinite(xtr).all() and np.isfinite(xq).all()):
        raise CpuSurvivalError("Feature matrices contain non-finite values")
    if not bool(np.isfinite(t).all()) or bool(np.any(t <= 0.0)):
        raise CpuSurvivalError("Landmark-relative survival times must be finite > 0")
    if not bool(np.isin(e, [0, 1]).all()):
        raise CpuSurvivalError("Event indicators must be binary 0/1")
    if not bool(np.any(e == 1)):
        raise CpuSurvivalError("At least one observed event is required in training partition")
    return xtr, t, e.astype(np.int8), xq


def fit_predict_catboost_cox(
    X_train: np.ndarray,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_query: np.ndarray,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    xtr, t, e, xq = _validate_native_arrays(X_train, time, event, X_query)
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise CpuSurvivalError(
            "CatBoost Cox adapter requires catboost==1.2.10 in the isolated CPU research environment"
        ) from exc
    signed_labels = np.where(e == 1, t, -t).astype(float)
    model = CatBoostRegressor(
        loss_function="Cox",
        iterations=int(config.get("iterations", 300)),
        depth=int(config.get("depth", 3)),
        learning_rate=float(config.get("learning_rate", 0.05)),
        l2_leaf_reg=float(config.get("l2_leaf_reg", 3.0)),
        random_seed=int(config.get("random_seed", 0)),
        thread_count=int(config.get("thread_count", 4)),
        allow_writing_files=bool(config.get("allow_writing_files", False)),
        verbose=bool(config.get("verbose", False)),
    )
    model.fit(xtr, signed_labels)
    pred = np.asarray(model.predict(xq), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred).all()):
        raise CpuSurvivalError("CatBoost Cox produced non-finite predictions")
    return {
        "predictions": pred,
        "metadata": {
            "model_kind": "catboost_cox",
            "loss_function": "Cox",
            "label_semantics": "positive time for observed event, negative time for right-censored",
            "native_output": "Cox risk margin; higher = greater risk",
            "risk_conversion": "catboost_cox_native_margin",
            "iterations": int(config.get("iterations", 300)),
            "depth": int(config.get("depth", 3)),
            "thread_count": int(config.get("thread_count", 4)),
        },
    }


def fit_predict_catboost_aft(
    X_train: np.ndarray,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_query: np.ndarray,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    xtr, t, e, xq = _validate_native_arrays(X_train, time, event, X_query)
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise CpuSurvivalError(
            "CatBoost SurvivalAft adapter requires catboost==1.2.10 in the isolated CPU research environment"
        ) from exc
    upper = np.where(e == 1, t, -1.0).astype(float)
    two_d_target = np.column_stack([t.astype(float), upper])
    dist = str(config.get("loss_dist", "Normal"))
    scale = float(config.get("loss_scale", 1.0))
    loss = f"SurvivalAft:dist={dist};scale={scale}"
    model = CatBoostRegressor(
        loss_function=loss,
        iterations=int(config.get("iterations", 300)),
        depth=int(config.get("depth", 3)),
        learning_rate=float(config.get("learning_rate", 0.05)),
        l2_leaf_reg=float(config.get("l2_leaf_reg", 3.0)),
        random_seed=int(config.get("random_seed", 0)),
        thread_count=int(config.get("thread_count", 4)),
        allow_writing_files=bool(config.get("allow_writing_files", False)),
        verbose=bool(config.get("verbose", False)),
    )
    model.fit(xtr, two_d_target)
    pred_time = np.asarray(model.predict(xq), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred_time).all()):
        raise CpuSurvivalError("CatBoost SurvivalAft produced non-finite predictions")
    risk = -pred_time
    return {
        "predictions": risk,
        "metadata": {
            "model_kind": "catboost_survival_aft",
            "loss_function": loss,
            "label_semantics": "2D target lower=landmark-relative time, upper=time for observed event and -1 for right-censoring",
            "native_output": "predicted survival time; risk = negative predicted survival time",
            "risk_conversion": "catboost_survival_aft_negative_predicted_time",
            "iterations": int(config.get("iterations", 300)),
            "depth": int(config.get("depth", 3)),
            "thread_count": int(config.get("thread_count", 4)),
        },
    }


def fit_predict_survival_forest(
    X_train: np.ndarray,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_query: np.ndarray,
    config: Mapping[str, Any],
    *,
    tree_kind: str = "random_survival_forest",
) -> dict[str, Any]:
    xtr, t, e, xq = _validate_native_arrays(X_train, time, event, X_query)
    if tree_kind not in {"random_survival_forest", "extra_survival_trees"}:
        raise CpuSurvivalError(f"Unsupported survival forest kind: {tree_kind}")
    try:
        from sksurv.ensemble import ExtraSurvivalTrees, RandomSurvivalForest
        from sksurv.util import Surv
    except ImportError as exc:
        raise CpuSurvivalError(
            "Survival forest adapter requires scikit-survival==0.28.0 in the isolated CPU research environment"
        ) from exc
    cls = RandomSurvivalForest if tree_kind == "random_survival_forest" else ExtraSurvivalTrees
    max_features = config.get("max_features", "sqrt")
    model = cls(
        n_estimators=int(config.get("n_estimators", 300)),
        min_samples_split=int(config.get("min_samples_split", 10)),
        min_samples_leaf=int(config.get("min_samples_leaf", 5)),
        max_features=max_features,
        n_jobs=int(config.get("n_jobs", 4)),
        random_state=int(config.get("random_state", 0)),
        oob_score=False,
    )
    structured_y = Surv.from_arrays(e.astype(bool), t.astype(float))
    model.fit(xtr, structured_y)
    risk = np.asarray(model.predict(xq), dtype=float).reshape(-1)
    if not bool(np.isfinite(risk).all()):
        raise CpuSurvivalError("Survival forest produced non-finite risk scores")
    return {
        "predictions": risk,
        "metadata": {
            "model_kind": tree_kind,
            "structured_target": "scikit-survival structured event/time directly from observed indicators and landmark-relative times",
            "native_output": "ensemble cumulative-hazard risk score (higher = greater risk)",
            "risk_conversion": "sksurv_native_risk_score_higher_is_higher_risk",
            "n_estimators": int(config.get("n_estimators", 300)),
            "min_samples_leaf": int(config.get("min_samples_leaf", 5)),
            "max_features": str(max_features),
            "n_jobs": int(config.get("n_jobs", 4)),
        },
    }


def predict_cpu_candidate(
    candidate: Mapping[str, Any],
    X_train: np.ndarray,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_query: np.ndarray,
) -> dict[str, Any]:
    kind = str(candidate.get("model_kind"))
    cfg = dict(candidate.get("model_config", {}))
    if kind == "catboost_cox":
        return fit_predict_catboost_cox(X_train, time, event, X_query, cfg)
    if kind == "catboost_survival_aft":
        return fit_predict_catboost_aft(X_train, time, event, X_query, cfg)
    if kind in {"random_survival_forest", "extra_survival_trees"}:
        return fit_predict_survival_forest(X_train, time, event, X_query, cfg, tree_kind=kind)
    raise CpuSurvivalError(f"Unsupported CPU survival candidate kind: {kind}")
