"""Pair-stratified linear survival ranking objectives for M20.

The implementation uses exact comparable pairs from the accepted M6 convention
and indexed risk differences with bincount aggregation; it never materializes a
pair-by-feature tensor.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs, fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets

from .config import RANKER_ORDER

OBJECTIVE_IDS = tuple(RANKER_ORDER)
SHORT_GAP_MAX_DAYS = 365.0
L2_LOCKED = 1.0
MAX_ITER_LOCKED = 400
OPTIMIZER_OPTIONS = {"maxiter": MAX_ITER_LOCKED, "ftol": 1e-13, "gtol": 1e-8, "maxls": 50}


class M20ObjectiveError(RuntimeError):
    """Invalid pair-stratified objective, stage labels, or numerical failure."""


@dataclass(frozen=True)
class PairStrataMasks:
    all: np.ndarray
    short_observed: np.ndarray
    short_event_event: np.ndarray
    within_initial_stage_supported: np.ndarray
    event_censor: np.ndarray
    event_event: np.ndarray
    within_initial_stage_iv: np.ndarray
    within_initial_stage_below_iv: np.ndarray
    cross_initial_stage_supported: np.ndarray
    initial_stage_unclassified: np.ndarray
    observed_gap_le_365: np.ndarray
    short_event_event_le_365: np.ndarray


@dataclass(frozen=True)
class ObjectivePairData:
    a_idx: np.ndarray
    b_idx: np.ndarray
    time_gap: np.ndarray
    event_b: np.ndarray
    stage_a: np.ndarray
    stage_b: np.ndarray
    masks: PairStrataMasks
    n_patients: int


@dataclass(frozen=True)
class PairStratifiedRanker:
    candidate_id: str
    feature_columns: tuple[str, ...]
    coef_: np.ndarray
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise M20ObjectiveError("Encoded feature columns/order mismatch at prediction")
        matrix = X.to_numpy(dtype=float)
        if not bool(np.isfinite(matrix).all()):
            raise M20ObjectiveError("Encoded feature matrix contains non-finite values")
        values = matrix @ self.coef_
        if not bool(np.isfinite(values).all()):
            raise M20ObjectiveError("Pair-stratified ranker produced non-finite risks")
        return np.asarray(values, dtype=float)


def normalize_stage_classes(values: Sequence[Any]) -> np.ndarray:
    """Map raw STAGEINIT values to IV/below_IV/missing without imputing missing."""

    out = np.full(len(values), "missing", dtype=object)
    for i, raw in enumerate(values):
        if raw is None:
            continue
        text = str(raw).strip()
        if text == "" or text.lower() in {"nan", "none"}:
            continue
        try:
            value = float(text)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if value == 8.0:
            out[i] = "IV"
        elif 0.0 <= value <= 7.0:
            out[i] = "below_IV"
    return out


def build_objective_pair_data(
    event: Sequence[int],
    time: Sequence[float],
    stage_classes: Sequence[Any],
    *,
    short_gap_max_days: float = SHORT_GAP_MAX_DAYS,
) -> ObjectivePairData:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    stages = np.asarray([str(v) for v in stage_classes], dtype=object).reshape(-1)
    if not (len(ev) == len(tm) == len(stages)) or len(ev) == 0:
        raise M20ObjectiveError("Objective pair input lengths differ or are empty")
    if not np.isfinite(tm).all() or not np.isin(ev, [0, 1]).all():
        raise M20ObjectiveError("Invalid event/time values for objective pair construction")
    if not set(stages.tolist()).issubset({"IV", "below_IV", "missing"}):
        raise M20ObjectiveError("Unsupported initial-stage group label")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) == 0:
        raise M20ObjectiveError("No exact comparable training pairs")
    gap = tm[b_idx] - tm[a_idx]
    if np.any(gap < 0.0):
        raise M20ObjectiveError("Comparable-pair time gap must be nonnegative")
    event_b = ev[b_idx]
    stage_a = stages[a_idx]
    stage_b = stages[b_idx]
    all_mask = np.ones(len(a_idx), dtype=bool)
    short_observed = gap <= float(short_gap_max_days)
    short_event_event = short_observed & (event_b == 1)
    iv_iv = (stage_a == "IV") & (stage_b == "IV")
    below_below = (stage_a == "below_IV") & (stage_b == "below_IV")
    within_supported = iv_iv | below_below
    cross_supported = (
        ((stage_a == "IV") & (stage_b == "below_IV"))
        | ((stage_a == "below_IV") & (stage_b == "IV"))
    )
    unclassified = ~(iv_iv | below_below | cross_supported)
    masks = PairStrataMasks(
        all=all_mask,
        short_observed=short_observed,
        short_event_event=short_event_event,
        within_initial_stage_supported=within_supported,
        event_censor=event_b == 0,
        event_event=event_b == 1,
        within_initial_stage_iv=iv_iv,
        within_initial_stage_below_iv=below_below,
        cross_initial_stage_supported=cross_supported,
        initial_stage_unclassified=unclassified,
        observed_gap_le_365=short_observed,
        short_event_event_le_365=short_event_event,
    )
    # Exhaustive disjoint decomposition invariants.
    if not np.array_equal(masks.event_event | masks.event_censor, all_mask):
        raise M20ObjectiveError("Event-status pair masks do not partition comparable pairs")
    if not np.array_equal(
        iv_iv | below_below | cross_supported | unclassified,
        all_mask,
    ):
        raise M20ObjectiveError("Initial-stage pair masks do not partition comparable pairs")
    return ObjectivePairData(
        a_idx=a_idx.astype(np.int64),
        b_idx=b_idx.astype(np.int64),
        time_gap=gap.astype(float),
        event_b=event_b.astype(int),
        stage_a=stage_a,
        stage_b=stage_b,
        masks=masks,
        n_patients=int(len(ev)),
    )


def component_mask(pair_data: ObjectivePairData, component: str) -> np.ndarray:
    mapping = {
        "global": pair_data.masks.all,
        "short_observed": pair_data.masks.short_observed,
        "short_event_event": pair_data.masks.short_event_event,
        "within_initial_stage_supported": pair_data.masks.within_initial_stage_supported,
    }
    if component not in mapping:
        raise M20ObjectiveError(f"Unknown objective component: {component}")
    return mapping[component]


def component_pair_counts(pair_data: ObjectivePairData) -> dict[str, int]:
    return {
        component: int(component_mask(pair_data, component).sum())
        for component in (
            "global",
            "short_observed",
            "short_event_event",
            "within_initial_stage_supported",
        )
    }


def validate_objective_weights(weights: Mapping[str, Any]) -> dict[str, float]:
    required = ("global", "short_observed", "short_event_event", "within_initial_stage_supported")
    if set(weights) != set(required):
        raise M20ObjectiveError("Objective weight keys mismatch")
    out = {key: float(weights[key]) for key in required}
    if any(value < 0.0 or not math.isfinite(value) for value in out.values()):
        raise M20ObjectiveError("Objective weights must be finite and nonnegative")
    if abs(sum(out.values()) - 1.0) > 1e-12:
        raise M20ObjectiveError("Objective weights must sum to one")
    return out


def pair_weight_vector(pair_data: ObjectivePairData, weights: Mapping[str, float]) -> np.ndarray:
    safe = validate_objective_weights(weights)
    n_pairs = len(pair_data.a_idx)
    out = np.zeros(n_pairs, dtype=float)
    for component, coefficient in safe.items():
        if coefficient == 0.0:
            continue
        mask = component_mask(pair_data, component)
        count = int(mask.sum())
        if count <= 0:
            raise M20ObjectiveError(f"Empty eligible pair stratum for active component {component}")
        out[mask] += coefficient / float(count)
    if not np.isfinite(out).all() or np.any(out < 0.0):
        raise M20ObjectiveError("Invalid negative/non-finite effective pair weights")
    if abs(float(out.sum()) - 1.0) > 1e-10:
        raise M20ObjectiveError("Effective pair weights do not sum to one")
    return out


def pair_weighted_loss_gradient(
    weights_vector: np.ndarray,
    X: np.ndarray,
    pair_data: ObjectivePairData,
    pair_weights: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Numerically stable weighted softplus pair loss and analytic gradient."""

    w = np.asarray(weights_vector, dtype=float)
    pw = np.asarray(pair_weights, dtype=float)
    if w.shape != (X.shape[1],):
        raise M20ObjectiveError("Weight vector shape mismatch")
    if pw.shape != (len(pair_data.a_idx),):
        raise M20ObjectiveError("Pair weight vector shape mismatch")
    if not np.isfinite(l2) or l2 < 0.0:
        raise M20ObjectiveError("L2 must be finite and nonnegative")
    scores = X @ w
    margins = scores[pair_data.b_idx] - scores[pair_data.a_idx]
    pair_loss = np.logaddexp(0.0, margins)
    loss = float(np.dot(pw, pair_loss)) + 0.5 * float(l2) * float(w @ w)
    probs = expit(margins) * pw
    accum_b = np.bincount(pair_data.b_idx, weights=probs, minlength=X.shape[0])
    accum_a = np.bincount(pair_data.a_idx, weights=probs, minlength=X.shape[0])
    gradient = X.T @ (accum_b - accum_a) + float(l2) * w
    if not math.isfinite(loss) or not bool(np.isfinite(gradient).all()):
        raise M20ObjectiveError("Non-finite weighted pair loss or gradient")
    return loss, np.asarray(gradient, dtype=float)


class PairObjective:
    """Locked weighted logistic-pair objective with one regularizer."""

    def __init__(
        self,
        X: pd.DataFrame,
        pair_data: ObjectivePairData,
        weights: Mapping[str, float],
        *,
        l2: float = L2_LOCKED,
    ) -> None:
        self.feature_columns = tuple(str(c) for c in X.columns)
        matrix = X.to_numpy(dtype=float)
        if not bool(np.isfinite(matrix).all()):
            raise M20ObjectiveError("Objective training matrix contains non-finite values")
        self.X = matrix
        self.pair_data = pair_data
        self.weights = validate_objective_weights(weights)
        self.l2 = float(l2)
        if not math.isfinite(self.l2) or self.l2 < 0.0:
            raise M20ObjectiveError("Invalid L2")
        self.pair_weights = pair_weight_vector(pair_data, self.weights)
        for component, coefficient in self.weights.items():
            if coefficient > 0.0 and int(component_mask(pair_data, component).sum()) <= 0:
                raise M20ObjectiveError(f"Empty eligible pair stratum for {component}")

    def components(self) -> list[tuple[str, float, np.ndarray]]:
        out = []
        for component, coefficient in self.weights.items():
            if coefficient == 0.0:
                continue
            mask = component_mask(self.pair_data, component)
            if int(mask.sum()) <= 0:
                raise M20ObjectiveError(f"Empty eligible pair stratum for {component}")
            out.append((component, float(coefficient), mask))
        return out

    def loss_gradient(self, weights_vector: np.ndarray) -> tuple[float, np.ndarray]:
        w = np.asarray(weights_vector, dtype=float)
        if w.shape != (self.X.shape[1],):
            raise M20ObjectiveError("Coefficient vector shape mismatch")
        scores = self.X @ w
        margins_all = scores[self.pair_data.b_idx] - scores[self.pair_data.a_idx]
        loss = 0.5 * self.l2 * float(w @ w)
        accum_b = np.zeros(self.X.shape[0], dtype=float)
        accum_a = np.zeros(self.X.shape[0], dtype=float)
        for _component, coefficient, mask in self.components():
            margins = margins_all[mask]
            count = float(mask.sum())
            loss += coefficient * float(np.mean(np.logaddexp(0.0, margins)))
            probs = expit(margins) * (coefficient / count)
            accum_b += np.bincount(
                self.pair_data.b_idx[mask], weights=probs, minlength=self.X.shape[0]
            )
            accum_a += np.bincount(
                self.pair_data.a_idx[mask], weights=probs, minlength=self.X.shape[0]
            )
        gradient = self.X.T @ (accum_b - accum_a) + self.l2 * w
        if not math.isfinite(loss) or not bool(np.isfinite(gradient).all()):
            raise M20ObjectiveError("Non-finite objective loss or gradient")
        return float(loss), np.asarray(gradient, dtype=float)

    def loss_from_pair_weights(self, weights_vector: np.ndarray) -> float:
        """Equivalent sum-over-pairs expression, used for regularizer/weight verification."""

        w = np.asarray(weights_vector, dtype=float)
        scores = self.X @ w
        margins = scores[self.pair_data.b_idx] - scores[self.pair_data.a_idx]
        simple = float(np.dot(self.pair_weights, np.logaddexp(0.0, margins))) + 0.5 * self.l2 * float(w @ w)
        return simple


def _coefficient_fingerprint(coef: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(coef, dtype="<f8").tobytes()).hexdigest()


def fit_pair_stratified_ranker(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    stage_classes: Sequence[Any],
    *,
    ranker_id: str,
    weights: Mapping[str, float],
    l2: float = L2_LOCKED,
    max_iter: int = MAX_ITER_LOCKED,
) -> PairStratifiedRanker:
    """Fit one locked M20 ranker. R0 delegates to accepted component C for exact parity."""

    if ranker_id not in OBJECTIVE_IDS:
        raise M20ObjectiveError(f"Unknown ranker id: {ranker_id}")
    if abs(float(l2) - L2_LOCKED) > 1e-15 or int(max_iter) != MAX_ITER_LOCKED:
        raise M20ObjectiveError("M20 ranker L2/max_iter must match locked accepted values")
    pair_data = build_objective_pair_data(targets.event, targets.time, stage_classes)
    pair_counts = component_pair_counts(pair_data)
    safe_weights = validate_objective_weights(weights)
    for component, coefficient in safe_weights.items():
        if coefficient > 0.0 and pair_counts[component] <= 0:
            raise M20ObjectiveError(f"Empty conditional stratum for {ranker_id}:{component}")
    objective = PairObjective(X, pair_data, safe_weights, l2=float(l2))
    X_matrix = objective.X

    if ranker_id == "R0_UNIFORM":
        # Use the exact authoritative accepted implementation for baseline parity.
        accepted = fit_pairwise_ranking_linear(
            X,
            targets,
            model_id=f"M20_{ranker_id}",
            config_id=f"M20_{ranker_id}_locked",
            l2=float(l2),
            max_iter=int(max_iter),
        )
        coef = accepted.coef_.to_numpy(dtype=float)
        fit_path = "accepted_m6_models_fit_pairwise_ranking_linear_exact_baseline"
        accepted_diag = dict(accepted.diagnostics)
        iterations = int(accepted_diag.get("iterations", 0))
        optimizer_success = bool(accepted_diag.get("optimizer_success", False))
        optimizer_message = str(accepted_diag.get("optimizer_message", ""))
        nit = iterations
        nfev = None
        accepted_objective = float(accepted_diag.get("objective_value", float("nan")))
    else:
        result = minimize(
            lambda w: objective.loss_gradient(w),
            np.zeros(X_matrix.shape[1], dtype=float),
            method="L-BFGS-B",
            jac=True,
            options=dict(OPTIMIZER_OPTIONS, maxiter=int(max_iter)),
        )
        coef = np.asarray(result.x, dtype=float).reshape(-1)
        fit_path = "m20_pair_stratified_lbfgsb"
        accepted_diag = {}
        iterations = int(getattr(result, "nit", 0))
        optimizer_success = bool(result.success)
        optimizer_message = str(getattr(result, "message", ""))[:300]
        nit = int(getattr(result, "nit", 0))
        nfev = int(getattr(result, "nfev", 0))
        accepted_objective = float(result.fun) if np.isfinite(result.fun) else float("nan")
        if not optimizer_success:
            raise M20ObjectiveError(
                f"{ranker_id} optimization did not converge: {optimizer_message}"
            )

    if len(coef) != X_matrix.shape[1] or not bool(np.isfinite(coef).all()):
        raise M20ObjectiveError(f"{ranker_id} produced invalid coefficients")
    loss_at_coef, grad_at_coef = objective.loss_gradient(coef)
    if not math.isfinite(loss_at_coef) or not bool(np.isfinite(grad_at_coef).all()):
        raise M20ObjectiveError(f"{ranker_id} final objective/gradient non-finite")
    if accepted_objective is not None and math.isfinite(accepted_objective):
        if abs(float(accepted_objective) - float(loss_at_coef)) > 1e-6 * max(1.0, abs(float(loss_at_coef))):
            raise M20ObjectiveError(
                f"{ranker_id} optimizer objective differs from recomputed objective: "
                f"{accepted_objective} vs {loss_at_coef}"
            )

    diagnostics = {
        "ranker_id": ranker_id,
        "fit_path": fit_path,
        "feature_count": int(X_matrix.shape[1]),
        "n_train_rows": int(X_matrix.shape[0]),
        "n_pairs_total": int(len(pair_data.a_idx)),
        "pair_counts_by_component": pair_counts,
        "locked_weights": safe_weights,
        "l2": float(l2),
        "max_iter": int(max_iter),
        "optimizer": {
            "method": "L-BFGS-B",
            "ftol": OPTIMIZER_OPTIONS["ftol"],
            "gtol": OPTIMIZER_OPTIONS["gtol"],
            "maxls": OPTIMIZER_OPTIONS["maxls"],
            "initial_weights": "zeros",
        },
        "optimizer_success": optimizer_success,
        "optimizer_message": optimizer_message,
        "convergence_status": "converged",
        "iterations": iterations,
        "nit": nit,
        "nfev": nfev,
        "objective_value_recomputed": float(loss_at_coef),
        "accepted_objective_value": float(accepted_objective) if accepted_objective is not None and math.isfinite(accepted_objective) else None,
        "gradient_inf_norm": float(np.max(np.abs(grad_at_coef))),
        "gradient_l2_norm": float(np.linalg.norm(grad_at_coef)),
        "coef_l2_norm": float(np.linalg.norm(coef)),
        "coef_l1_norm": float(np.sum(np.abs(coef))),
        "coef_min": float(np.min(coef)),
        "coef_max": float(np.max(coef)),
        "coef_fingerprint_float64_le": _coefficient_fingerprint(coef),
        "pair_weight_sum": float(objective.pair_weights.sum()),
        "pair_weight_min": float(objective.pair_weights.min()),
        "pair_weight_max": float(objective.pair_weights.max()),
    }
    diagnostics["coefficient_fingerprint"] = diagnostics["coef_fingerprint_float64_le"]
    diagnostics["objective_value"] = diagnostics["objective_value_recomputed"]
    return PairStratifiedRanker(
        candidate_id=ranker_id,
        feature_columns=tuple(str(c) for c in X.columns),
        coef_=coef,
        diagnostics=diagnostics,
    )


def _quantiles(values: np.ndarray, probabilities: Sequence[float] = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)) -> dict[str, float]:
    q = np.quantile(values, probabilities)
    return {f"q{int(round(p * 100)):02d}": float(v) for p, v in zip(probabilities, q)}


def gini_coefficient(values: Sequence[float]) -> float:
    x = np.asarray(values, dtype=float).reshape(-1)
    if len(x) == 0 or not bool(np.isfinite(x).all()) or np.any(x < 0.0):
        raise M20ObjectiveError("Gini input must be nonempty, finite and nonnegative")
    total = float(x.sum())
    if total <= 0.0:
        return 0.0
    n = len(x)
    sorted_x = np.sort(x)
    ranks = np.arange(1, n + 1, dtype=float)
    return float((2.0 * float(np.dot(ranks, sorted_x))) / (n * total) - (n + 1.0) / n)


def top_fraction_share(values: Sequence[float], fraction: float) -> float:
    x = np.asarray(values, dtype=float).reshape(-1)
    if len(x) == 0 or not 0.0 < fraction <= 1.0:
        raise M20ObjectiveError("Invalid top-share input/fraction")
    total = float(x.sum())
    if total <= 0.0:
        return 0.0
    k = max(1, int(math.ceil(fraction * len(x))))
    return float(np.sort(x)[::-1][:k].sum() / total)


def effective_weight_diagnostics(
    *,
    pair_data: ObjectivePairData,
    weights: Mapping[str, float],
    training_ids: Sequence[str],
    coef: np.ndarray,
) -> dict[str, Any]:
    """Aggregate effective pair-weight distribution and patient influence diagnostics."""

    w = pair_weight_vector(pair_data, weights)
    n_pairs = len(w)
    component_counts = component_pair_counts(pair_data)
    safe_weights = validate_objective_weights(weights)
    component_owned_weights = {
        component: float(coefficient) for component, coefficient in safe_weights.items()
    }
    if abs(sum(component_owned_weights.values()) - 1.0) > 1e-10:
        raise M20ObjectiveError("Component-owned effective weights do not sum to one")
    component_mask_total_weights = {
        component: float(w[component_mask(pair_data, component)].sum())
        for component in safe_weights
    }
    uniform = 1.0 / float(n_pairs)
    relative = w / uniform
    ess = 1.0 / float(np.dot(w, w))
    ess_fraction = ess / float(n_pairs)

    influence = np.bincount(pair_data.a_idx, weights=w, minlength=len(training_ids))
    influence += np.bincount(pair_data.b_idx, weights=w, minlength=len(training_ids))
    if abs(float(influence.sum()) - 2.0) > 1e-10:
        raise M20ObjectiveError("Patient cumulative pair influence does not sum to two")
    share = influence / float(influence.sum())

    event_event_share = float(w[pair_data.masks.event_event].sum())
    event_censor_share = float(w[pair_data.masks.event_censor].sum())
    stage_shares = {
        "within_initial_stage_iv_weight_share": float(w[pair_data.masks.within_initial_stage_iv].sum()),
        "within_initial_stage_below_iv_weight_share": float(w[pair_data.masks.within_initial_stage_below_iv].sum()),
        "cross_initial_stage_supported_weight_share": float(w[pair_data.masks.cross_initial_stage_supported].sum()),
        "initial_stage_unclassified_weight_share": float(w[pair_data.masks.initial_stage_unclassified].sum()),
    }
    if abs(sum(stage_shares.values()) - 1.0) > 1e-10:
        raise M20ObjectiveError("Stage total weight shares do not sum to one")

    return {
        "training_patient_count": int(len(training_ids)),
        "pair_count_total": int(n_pairs),
        "component_pair_counts": component_counts,
        "component_pair_fractions": {k: (0.0 if n_pairs == 0 else v / n_pairs) for k, v in component_counts.items()},
        "component_owned_effective_weight_sums": component_owned_weights,
        "eligible_mask_total_pair_weight_sums_including_overlaps_not_disjoint": component_mask_total_weights,
        "effective_pair_weight_sum": float(w.sum()),
        "uniform_pair_weight": float(uniform),
        "pair_weight_distribution": {
            "min": float(w.min()),
            "max": float(w.max()),
            "mean": float(w.mean()),
            "sd_ddof1": float(np.std(w, ddof=1)) if n_pairs > 1 else 0.0,
            "quantiles": _quantiles(w),
        },
        "relative_effective_pair_weight_distribution_vs_uniform": {
            "min": float(relative.min()),
            "max": float(relative.max()),
            "mean": float(relative.mean()),
            "sd_ddof1": float(np.std(relative, ddof=1)) if n_pairs > 1 else 0.0,
            "quantiles": _quantiles(relative),
        },
        "effective_pair_sample_size": float(ess),
        "effective_pair_sample_size_fraction_of_unweighted_pairs": float(ess_fraction),
        "patient_cumulative_pair_influence": {
            "definition": "sum of incident pair weights; each pair contributes its weight once to each endpoint; total=2",
            "sum": float(influence.sum()),
            "min": float(influence.min()),
            "max": float(influence.max()),
            "mean": float(influence.mean()),
            "sd_ddof1": float(np.std(influence, ddof=1)),
            "gini_coefficient": gini_coefficient(influence),
            "top_1pct_patient_influence_share": top_fraction_share(influence, 0.01),
            "top_5pct_patient_influence_share": top_fraction_share(influence, 0.05),
            "nonzero_patient_count": int((influence > 0.0).sum()),
        },
        "event_event_total_pair_weight_share": event_event_share,
        "event_censor_total_pair_weight_share": event_censor_share,
        **stage_shares,
        "coefficient_l2_norm": float(np.linalg.norm(coef)),
        "coefficient_l1_norm": float(np.sum(np.abs(coef))),
        "coefficient_fingerprint_float64_le": _coefficient_fingerprint(coef),
    }
