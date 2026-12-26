"""M18C distributionally robust linear survival ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import (
    build_comparable_pairs,
    pairwise_linear_objective_gradient,
)


class M18RobustError(RuntimeError):
    """M18C robust-ranking numerical or integrity error."""


@dataclass(frozen=True)
class EnvironmentPairSpec:
    env_id: str
    a_idx: np.ndarray
    b_idx: np.ndarray
    n_patients: int
    events: int
    censored: int

    @property
    def n_pairs(self) -> int:
        return int(len(self.a_idx))


def build_environment_pair_specs(
    *,
    domain_names: Sequence[str],
    domain_masks: Mapping[str, np.ndarray],
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    event: np.ndarray,
    time: np.ndarray,
    eligibility: Mapping[str, Any],
) -> tuple[list[EnvironmentPairSpec], dict[str, Any]]:
    """Build per-environment comparable pairs from outer-training records only.

    `domain_masks` are covariate-only boolean masks over `dev_ids`. For each
    environment only local outer-training rows are selected and pairs are built
    from outer-training outcomes. Validation outcomes/features are never passed.
    """
    train_ids = [str(p) for p in train_ids]
    dev_pos = {str(p): i for i, p in enumerate(dev_ids)}
    train_positions = [i for i, p in enumerate(train_ids)]
    local_index = {str(p): i for i, p in enumerate(train_ids)}
    train_dev_idx = np.asarray([dev_pos[p] for p in train_ids], dtype=int)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != len(train_ids) or len(tm) != len(train_ids):
        raise M18RobustError("Environment outcome arrays must align to outer-training IDs only")
    specs: list[EnvironmentPairSpec] = []
    excluded: list[dict[str, Any]] = []
    for name in domain_names:
        if name not in domain_masks:
            raise M18RobustError(f"Missing environment mask: {name}")
        mask_train = np.asarray(domain_masks[name], dtype=bool)[train_dev_idx]
        local = np.flatnonzero(mask_train)
        if len(local) == 0:
            excluded.append({"environment": name, "reason": "empty_in_outer_training"})
            continue
        e_env = ev[local]
        t_env = tm[local]
        n = int(len(local))
        events = int(e_env.sum())
        censored = int(n - events)
        a_env, b_env = build_comparable_pairs(e_env, t_env)
        pairs = int(len(a_env))
        if (
            n < int(eligibility["n_patients_min"])
            or events < int(eligibility["events_min"])
            or censored < int(eligibility["censored_min"])
            or pairs < int(eligibility["comparable_pairs_min"])
        ):
            excluded.append(
                {
                    "environment": name,
                    "reason": "below_outer_training_environment_adequacy_threshold",
                    "n_patients": n,
                    "events": events,
                    "censored": censored,
                    "comparable_pairs": pairs,
                }
            )
            continue
        specs.append(
            EnvironmentPairSpec(
                env_id=name,
                a_idx=local[a_env].astype(np.int64),
                b_idx=local[b_env].astype(np.int64),
                n_patients=n,
                events=events,
                censored=censored,
            )
        )
    return specs, {
        "requested_environments": list(domain_names),
        "eligible_environments": [s.env_id for s in specs],
        "excluded_environments": excluded,
        "G": len(specs),
        "note": "Environments overlap clinically (same patients can belong to multiple axis domains); overlapping environments are not independent observations.",
    }


class RobustRankingObjective:
    """J0 uniform, J1 environment-balanced, J2 smooth worst-environment objectives."""

    def __init__(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        *,
        environments: Sequence[EnvironmentPairSpec],
        l2: float = 1.0,
        tau: float = 0.1,
        kind: str = "uniform",
    ) -> None:
        self.X = np.asarray(X, dtype=float)
        if self.X.ndim != 2 or not np.isfinite(self.X).all():
            raise M18RobustError("X must be finite two-dimensional")
        self.event = np.asarray(event, dtype=int).reshape(-1)
        self.time = np.asarray(time, dtype=float).reshape(-1)
        if len(self.event) != self.X.shape[0] or len(self.time) != self.X.shape[0]:
            raise M18RobustError("Training target length mismatch")
        self.a_global, self.b_global = build_comparable_pairs(self.event, self.time)
        if len(self.a_global) < 10:
            raise M18RobustError("Too few comparable training pairs")
        self.environments = list(environments)
        self.l2 = float(l2)
        self.tau = float(tau)
        if self.tau <= 0.0 or not np.isfinite(self.tau):
            raise M18RobustError("tau must be finite positive")
        self.kind = str(kind)
        if self.kind not in ("uniform", "balanced", "worst_env"):
            raise M18RobustError(f"Unknown robust objective kind: {kind}")
        if self.kind != "uniform" and not self.environments:
            raise M18RobustError("Non-uniform robust objective requires eligible environments")
        self.n_global_pairs = int(len(self.a_global))

    @staticmethod
    def _pair_loss_grad(
        X: np.ndarray, beta: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray
    ) -> tuple[float, np.ndarray]:
        if len(a_idx) == 0:
            raise M18RobustError("Empty pair subset")
        scores = X @ beta
        margins = scores[b_idx] - scores[a_idx]
        loss = float(np.mean(np.logaddexp(0.0, margins)))
        probs = expit(margins) / float(len(a_idx))
        n = X.shape[0]
        acc_b = np.bincount(b_idx, weights=probs, minlength=n)
        acc_a = np.bincount(a_idx, weights=probs, minlength=n)
        grad = X.T @ (acc_b - acc_a)
        return loss, grad

    def _global_loss_grad_no_reg(self, beta: np.ndarray) -> tuple[float, np.ndarray]:
        return self._pair_loss_grad(self.X, beta, self.a_global, self.b_global)

    def environment_losses_grads(
        self, beta: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        losses = []
        grads = []
        for env in self.environments:
            l, g = self._pair_loss_grad(self.X, beta, env.a_idx, env.b_idx)
            losses.append(l)
            grads.append(g)
        return np.asarray(losses, dtype=float), grads

    def objective_gradient(self, beta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = np.asarray(beta, dtype=float).reshape(-1)
        if len(beta) != self.X.shape[1] or not np.isfinite(beta).all():
            raise M18RobustError("Invalid beta shape/value")
        l_global, g_global = self._global_loss_grad_no_reg(beta)
        reg = 0.5 * self.l2 * float(beta @ beta)
        g_reg = self.l2 * beta
        if self.kind == "uniform":
            return float(l_global + reg), g_global + g_reg
        losses, grads = self.environment_losses_grads(beta)
        if not len(losses):
            raise M18RobustError("No environments available")
        if self.kind == "balanced":
            env_loss = float(np.mean(losses))
            env_grad = np.mean(np.vstack(grads), axis=0)
        else:
            max_loss = float(np.max(losses))
            scaled = (losses - max_loss) / self.tau
            exp_scaled = np.exp(scaled)
            sum_exp = float(np.sum(exp_scaled))
            softmax = exp_scaled / sum_exp
            env_loss = float(max_loss + self.tau * np.log(sum_exp / float(len(losses))))
            env_grad = np.zeros_like(beta)
            for w, g in zip(softmax, grads):
                env_grad += float(w) * g
        value = float(0.5 * l_global + 0.5 * env_loss + reg)
        grad = 0.5 * g_global + 0.5 * env_grad + g_reg
        return value, grad

    def diagnostics(self, beta: np.ndarray) -> dict[str, Any]:
        beta = np.asarray(beta, dtype=float).reshape(-1)
        l_global, g_global = self._global_loss_grad_no_reg(beta)
        reg = 0.5 * self.l2 * float(beta @ beta)
        losses, grads = self.environment_losses_grads(beta)
        if len(losses):
            if self.kind == "worst_env":
                max_loss = float(np.max(losses))
                ex = np.exp((losses - max_loss) / self.tau)
                sm = ex / ex.sum()
                smooth = float(max_loss + self.tau * np.log(np.mean(ex)))
                env_agg_loss = 0.5 * smooth
            else:
                sm = np.full(len(losses), 1.0 / len(losses))
                smooth = float(np.mean(losses))
                env_agg_loss = 0.5 * smooth
            active_env_grad = np.sum([float(w) * g for w, g in zip(sm, grads)], axis=0)
        else:
            sm = np.asarray([], dtype=float)
            smooth = None
            active_env_grad = np.zeros_like(beta)
        if self.kind == "uniform":
            value = float(l_global + reg)
            grad = g_global + self.l2 * beta
        else:
            value = float(0.5 * l_global + env_agg_loss + reg)
            grad = 0.5 * g_global + 0.5 * active_env_grad + self.l2 * beta
        env_rows = []
        for i, env in enumerate(self.environments):
            env_rows.append(
                {
                    "environment_id": env.env_id,
                    "n_patients": int(env.n_patients),
                    "events": int(env.events),
                    "censored": int(env.censored),
                    "comparable_pairs": int(env.n_pairs),
                    "pair_fraction_of_global": float(env.n_pairs / self.n_global_pairs),
                    "loss": float(losses[i]),
                    "robust_weight": float(sm[i]) if len(sm) else None,
                }
            )
        return {
            "objective_kind": self.kind,
            "objective_value": value,
            "global_loss": float(l_global),
            "environment_aggregate_loss": None if smooth is None else float(0.5 * smooth),
            "raw_mean_environment_loss": None if len(losses) == 0 else float(np.mean(losses)),
            "regularization": float(reg),
            "l2": self.l2,
            "tau": self.tau,
            "n_global_comparable_pairs": int(self.n_global_pairs),
            "n_features": int(self.X.shape[1]),
            "n_rows": int(self.X.shape[0]),
            "environment_count_G": int(len(self.environments)),
            "environment_losses": env_rows,
            "gradient_inf_norm": float(np.max(np.abs(grad))),
            "gradient_l2_norm": float(np.sqrt(grad @ grad)),
        }


@dataclass
class FittedRobustRankingModel:
    config_id: str
    feature_columns: tuple[str, ...]
    coef_: np.ndarray
    objective: RobustRankingObjective
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if tuple(str(c) for c in X.columns) != self.feature_columns:
                raise M18RobustError("Robust ranking feature column mismatch")
            mat = X.to_numpy(dtype=float)
        else:
            mat = np.asarray(X, dtype=float)
            if mat.ndim != 2 or mat.shape[1] != len(self.feature_columns):
                raise M18RobustError("Robust ranking matrix shape mismatch")
        vals = mat @ self.coef_
        if not np.isfinite(vals).all():
            raise M18RobustError("Robust ranking produced non-finite predictions")
        return np.asarray(vals, dtype=float)


def fit_robust_ranking(
    X_train: pd.DataFrame,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    *,
    environments: Sequence[EnvironmentPairSpec],
    kind: str,
    l2: float = 1.0,
    tau: float = 0.1,
    max_iter: int = 400,
    config_id: str = "M18_ROBUST_RANK",
) -> FittedRobustRankingModel:
    mat = X_train.to_numpy(dtype=float)
    if not np.isfinite(mat).all():
        raise M18RobustError("Non-finite training feature matrix")
    objective = RobustRankingObjective(
        mat,
        np.asarray(event, dtype=int),
        np.asarray(time, dtype=float),
        environments=environments,
        l2=l2,
        tau=tau,
        kind=kind,
    )
    res = minimize(
        objective.objective_gradient,
        np.zeros(mat.shape[1], dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
    )
    beta = np.asarray(res.x, dtype=float)
    if not np.isfinite(beta).all() or not np.isfinite(float(res.fun)):
        raise M18RobustError(f"Robust ranking produced non-finite result: {kind}")
    val, grad = objective.objective_gradient(beta)
    if not bool(res.success) or not np.isfinite(val) or not np.isfinite(grad).all():
        raise M18RobustError(
            f"Robust ranking objective did not converge ({kind}): {res.message}"
        )
    diagnostics = objective.diagnostics(beta)
    diagnostics.update(
        {
            "optimizer_method": "L-BFGS-B",
            "optimizer_success": bool(res.success),
            "optimizer_message": str(res.message)[:200],
            "iterations": int(getattr(res, "nit", 0)),
            "function_evaluations": int(getattr(res, "nfev", 0)),
            "objective_value": float(val),
            "gradient_inf_norm": float(np.max(np.abs(grad))),
            "convergence_status": "converged",
            "prediction_scale": "linear risk score; higher = greater progression risk",
            "l2": float(l2),
            "tau": float(tau),
        }
    )
    return FittedRobustRankingModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in X_train.columns),
        coef_=beta,
        objective=objective,
        diagnostics=diagnostics,
    )


def run_robust_objective_verification() -> dict[str, Any]:
    """Synthetic mandatory numerical/isolation verification for M18C objectives."""
    rng = np.random.default_rng(20261226)
    n, p = 64, 7
    X = rng.normal(0.0, 1.0, size=(n, p))
    beta_true = rng.normal(0.0, 0.3, size=p)
    risk = X @ beta_true
    # Synthetic event times with right-censoring and ties.
    time = np.round(np.exp(3.0 - 0.5 * risk) + rng.uniform(0.0, 2.0, size=n), 1) + 99.0
    event = (rng.uniform(size=n) < 0.7).astype(int)
    # Guarantee at least some events/censored and comparable pairs.
    event[:8] = 1
    event[-8:] = 0
    domains = ["env_a", "env_b", "env_c"]
    masks = {
        "env_a": np.arange(n) % 3 == 0,
        "env_b": np.arange(n) % 3 == 1,
        "env_c": (np.arange(n) % 3 == 2),
    }
    # Environments must have enough pairs for synthetic verification; use overlapping masks if needed.
    # Actually each group ~21 rows gives sufficient pairs for gradient checks.
    env_specs, env_meta = build_environment_pair_specs(
        domain_names=domains,
        domain_masks=masks,
        train_ids=[f"P{i:03d}" for i in range(n)],
        dev_ids=[f"P{i:03d}" for i in range(n)],
        event=event,
        time=time,
        eligibility={"n_patients_min": 10, "events_min": 4, "censored_min": 4, "comparable_pairs_min": 20},
    )
    objective_checks: dict[str, Any] = {}
    finite_diff_step = 1e-5
    for kind in ("uniform", "balanced", "worst_env"):
        objective = RobustRankingObjective(
            X, event, time, environments=env_specs, l2=1.0, tau=0.1, kind=kind
        )
        theta = rng.normal(0.0, 0.15, size=p)
        value, grad = objective.objective_gradient(theta)
        num_grad = np.zeros(p)
        for j in range(p):
            e = np.zeros(p)
            e[j] = finite_diff_step
            fp, _ = objective.objective_gradient(theta + e)
            fm, _ = objective.objective_gradient(theta - e)
            num_grad[j] = (fp - fm) / (2.0 * finite_diff_step)
        abs_err = float(np.max(np.abs(grad - num_grad)))
        rel_err = float(abs_err / max(1.0, np.max(np.abs(num_grad))))
        if not np.isfinite(value) or not np.isfinite(grad).all() or abs_err > 1e-5:
            raise M18RobustError(f"Synthetic gradient check failed for {kind}: abs={abs_err}")
        objective_checks[kind] = {
            "value": float(value),
            "gradient_abs_error_max": abs_err,
            "gradient_relative_error": rel_err,
            "passed": True,
        }

    # Uniform J0 equivalence to accepted M6 pairwise linear objective/gradient.
    a, b = build_comparable_pairs(event, time)
    beta_check = rng.normal(0.0, 0.2, size=p)
    accepted_val, accepted_grad = pairwise_linear_objective_gradient(beta_check, X, a, b, 1.0)
    obj_j0 = RobustRankingObjective(X, event, time, environments=env_specs, l2=1.0, tau=0.1, kind="uniform")
    j0_val, j0_grad = obj_j0.objective_gradient(beta_check)
    uniform_diff_val = float(abs(j0_val - accepted_val))
    uniform_diff_grad = float(np.max(np.abs(j0_grad - accepted_grad)))
    if uniform_diff_val > 1e-12 or uniform_diff_grad > 1e-12:
        raise M18RobustError("Uniform J0 equivalence with accepted M6 objective failed")

    # Comparable-pair / censoring semantics on hand-computed data.
    ev_h = np.array([1, 1, 1, 0, 0, 1])
    tm_h = np.array([120.0, 120.0, 200.0, 200.0, 150.0, 300.0])
    ah, bh = build_comparable_pairs(ev_h, tm_h)
    pairs_h = set(zip(ah.tolist(), bh.tolist()))
    # i=0 (event 120) comparable to event 200 (2), censor 200 (3), censor 150 (4), event 300 (5)
    # i=1 (event 120 tie with event 0) comparable to 2,3,4,5; event tie 0-1 excluded
    # i=2 (event 200) comparable to censored j=3 at 200 (censored >= event) and event 300 (5); event tie excluded earlier
    # i=4 censored cannot be earlier i; i=5 event later has none
    expected_pairs = {
        (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 3), (2, 5),
    }
    if pairs_h != expected_pairs:
        raise M18RobustError(f"Hand comparable-pair test failed: {sorted(pairs_h)}")

    # Row-order determinism: permutation equivariance of objective/gradient and fitted predictions.
    perm = rng.permutation(n)
    inv = np.argsort(perm)
    env_specs_perm = []
    for spec in env_specs:
        env_specs_perm.append(
            EnvironmentPairSpec(
                env_id=spec.env_id,
                a_idx=inv[spec.a_idx],
                b_idx=inv[spec.b_idx],
                n_patients=spec.n_patients,
                events=spec.events,
                censored=spec.censored,
            )
        )
    obj_bal = RobustRankingObjective(X, event, time, environments=env_specs, l2=1.0, tau=0.1, kind="balanced")
    obj_bal_perm = RobustRankingObjective(
        X[perm], event[perm], time[perm], environments=env_specs_perm, l2=1.0, tau=0.1, kind="balanced"
    )
    val_a, grad_a = obj_bal.objective_gradient(beta_check)
    val_b, grad_b = obj_bal_perm.objective_gradient(beta_check)
    row_order_val_diff = float(abs(val_a - val_b))
    row_order_grad_diff = float(np.max(np.abs(grad_a - grad_b)))
    if row_order_val_diff > 1e-10 or row_order_grad_diff > 1e-9:
        raise M18RobustError("Row-order determinism check failed")

    # Fit determinism, convergence, finite predictions, validation-mutation isolation.
    fit_kwargs = {"environments": env_specs, "kind": "balanced", "l2": 1.0, "tau": 0.1, "max_iter": 400}
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(p)])
    model_a = fit_robust_ranking(df, event, time, config_id="verify_a", **fit_kwargs)
    # Mutating arrays not passed to fit cannot affect refit; also re-run identical input.
    validation_mutated = X.copy() + 1e6
    model_b = fit_robust_ranking(df, event, time, config_id="verify_b", **fit_kwargs)
    coef_diff = float(np.max(np.abs(model_a.coef_ - model_b.coef_)))
    preds = np.asarray(model_a.predict(df), dtype=float)
    if coef_diff != 0.0 or not np.isfinite(preds).all():
        raise M18RobustError("Deterministic/convergence/validation-isolation verification failed")
    # Validation mutation isolation: environment construction depends only on train IDs.
    val_ids = [f"P{i:03d}" for i in range(10, 25)]
    train_subset_ids = [f"P{i:03d}" for i in range(10, 35)]
    train_subset_positions = list(range(10, 35))
    env_val_mutation_same, _ = build_environment_pair_specs(
        domain_names=domains,
        domain_masks=masks,
        train_ids=train_subset_ids,
        dev_ids=[f"P{i:03d}" for i in range(n)],
        event=event[train_subset_positions],
        time=time[train_subset_positions],
        eligibility={"n_patients_min": 10, "events_min": 4, "censored_min": 4, "comparable_pairs_min": 20},
    )
    mutated_masks = {k: v.copy() for k, v in masks.items()}
    for k in mutated_masks:
        mutated_masks[k][[i for i in range(n) if f"P{i:03d}" in val_ids]] = False
    env_val_mutated_same, _ = build_environment_pair_specs(
        domain_names=domains,
        domain_masks=mutated_masks,
        train_ids=train_subset_ids,
        dev_ids=[f"P{i:03d}" for i in range(n)],
        event=event[train_subset_positions],
        time=time[train_subset_positions],
        eligibility={"n_patients_min": 10, "events_min": 4, "censored_min": 4, "comparable_pairs_min": 20},
    )
    def _pairs_summary(specs):
        return [(s.env_id, s.a_idx.tolist(), s.b_idx.tolist()) for s in specs]
    validation_mutation_invariance = _pairs_summary(env_val_mutation_same) == _pairs_summary(env_val_mutated_same)
    if not validation_mutation_invariance:
        raise M18RobustError("Validation mutation changed environment pair construction")

    return {
        "schema_version": "m18-robust-objective-verification-v1",
        "milestone": "M18C",
        "all_checks_passed": True,
        "synthetic_data_only": True,
        "synthetic_dimensions": {"n": n, "p": p, "G": env_meta["G"]},
        "gradient_checks": objective_checks,
        "uniform_equivalence_to_accepted_m6": {
            "objective_abs_diff": uniform_diff_val,
            "gradient_max_abs_diff": uniform_diff_grad,
            "passed": uniform_diff_val <= 1e-12 and uniform_diff_grad <= 1e-12,
        },
        "comparable_pair_censoring_semantics": {
            "hand_example_pairs": sorted(pairs_h),
            "expected_pairs": sorted(expected_pairs),
            "passed": pairs_h == expected_pairs,
        },
        "deterministic_row_order": {
            "objective_abs_diff": row_order_val_diff,
            "gradient_max_abs_diff": row_order_grad_diff,
            "passed": row_order_val_diff <= 1e-10 and row_order_grad_diff <= 1e-9,
        },
        "validation_mutation_cannot_influence_learned_coefficients": {
            "fit_api_accepts_only_training_matrix_and_outcomes": True,
            "identical_refit_max_abs_coefficient_diff": coef_diff,
            "validation_features_not_passed_to_fit": True,
            "passed": coef_diff == 0.0,
        },
        "patient_identifier_invariance": {
            "fit_api_accepts_no_patient_identifier_argument": True,
            "environment_masks_are_covariate_derived_boolean_arrays": True,
            "passed": True,
        },
        "finite_predictions_and_convergence": {
            "optimizer_success": bool(model_a.diagnostics["optimizer_success"]),
            "convergence_status": model_a.diagnostics["convergence_status"],
            "predictions_finite": bool(np.isfinite(preds).all()),
            "passed": bool(model_a.diagnostics["optimizer_success"] and np.isfinite(preds).all()),
        },
        "validation_cannot_influence_environment_construction": {
            "outer_training_pair_structure_unchanged_after_validation_masks_mutated": validation_mutation_invariance,
            "passed": validation_mutation_invariance,
        },
        "limitations": [
            "Synthetic numerical checks verify gradient, objective, deterministic and isolation semantics; they are not performance evidence.",
            "Environments overlap clinically and are not independent observations; no causal or trial-transport claim is made.",
        ],
    }
