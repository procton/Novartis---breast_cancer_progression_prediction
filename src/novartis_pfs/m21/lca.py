"""Fold-local regularized latent class analysis (Family D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from .categorical import FIELD_NAMES, MISSING_CATEGORY
from .common import M21RepresentationError, canonical_row_order, stable_json_state


@dataclass
class LatentClassAnalysis:
    classes: int = 4
    alpha_categorical: float = 1.0
    alpha_mixture: float = 1.0
    max_iter: int = 300
    tolerance: float = 1e-7
    init_perturbation: float = 0.10
    field_names_: tuple[str, ...] | None = None
    categories_by_field_: dict[str, list[str]] | None = None
    prior_: np.ndarray | None = None
    conditional_: dict[str, np.ndarray] | None = None  # field -> K x C
    convergence_: dict[str, Any] | None = None
    training_fit_summary_: dict[str, Any] | None = None
    fitted_: bool = False

    def _encode_field_indices(
        self,
        frame: pd.DataFrame,
        categories_by_field: Mapping[str, Sequence[str]],
        fields: Sequence[str],
    ) -> dict[str, np.ndarray]:
        idx_map: dict[str, np.ndarray] = {}
        for field in fields:
            cats = list(categories_by_field[field])
            mapping = {c: i for i, c in enumerate(cats)}
            arr = np.full(len(frame), -1, dtype=int)
            for i, v in enumerate(frame[field].astype(str).tolist()):
                if v == MISSING_CATEGORY:
                    arr[i] = -1
                else:
                    arr[i] = int(mapping.get(v, -1))
            idx_map[field] = arr
        return idx_map

    def fit(self, frame: pd.DataFrame) -> "LatentClassAnalysis":
        if self.fitted_:
            raise M21RepresentationError("LCA already fitted")
        if int(self.classes) != 4:
            raise M21RepresentationError("M21 LCA class count is locked to 4")
        if len(frame) == 0:
            raise M21RepresentationError("LCA fit requires non-empty covariates")
        fields = tuple(FIELD_NAMES)
        if any(f not in frame.columns for f in fields):
            raise M21RepresentationError("LCA missing categorical fields")
        order = canonical_row_order(frame, list(fields))
        ordered = frame.iloc[order].reset_index(drop=True)
        categories_by_field: dict[str, list[str]] = {}
        for field in fields:
            vals = ordered[field].astype(str).tolist()
            cats = sorted({v for v in vals if v != MISSING_CATEGORY})
            if len(cats) == 0:
                raise M21RepresentationError(f"LCA field {field} has no observed non-missing category")
            categories_by_field[field] = cats
        idx = self._encode_field_indices(ordered, categories_by_field, fields)
        n = len(ordered)
        k = int(self.classes)
        F = len(fields)
        alpha = float(self.alpha_categorical)
        alpha_pi = float(self.alpha_mixture)
        if alpha <= 0.0 or alpha_pi <= 0.0 or not np.isfinite(alpha) or not np.isfinite(alpha_pi):
            raise M21RepresentationError("LCA Dirichlet smoothing must be positive finite")
        # Deterministic empirical-frequency initialization with deterministic class perturbation.
        prior = np.full(k, 1.0 / float(k), dtype=float)
        conditional: dict[str, np.ndarray] = {}
        for fi, field in enumerate(fields):
            cats = categories_by_field[field]
            c = len(cats)
            valid = idx[field] >= 0
            counts = np.zeros(c, dtype=float)
            for ci in range(c):
                counts[ci] = float(np.sum(idx[field][valid] == ci))
            freq = (counts + 1e-3) / (counts.sum() + 1e-3 * c)
            theta = np.zeros((k, c), dtype=float)
            for cl in range(k):
                for ci in range(c):
                    perturb = 1.0 + float(self.init_perturbation) * float(
                        np.cos(2.0 * np.pi * ((cl + 1) * (fi + 1) + 0.5 * (ci + 1)) / (float(k * F) + 1.0))
                    )
                    theta[cl, ci] = max(freq[ci] * perturb, 1e-8)
                theta[cl, :] /= theta[cl, :].sum()
            conditional[field] = theta
        log_prior_obs = []
        prev_ll = -np.inf
        converged = False
        it = 0
        gamma = np.zeros((n, k), dtype=float)
        for it in range(1, int(self.max_iter) + 1):
            log_joint = np.tile(np.log(np.maximum(prior, 1e-300))[None, :], (n, 1))
            for field in fields:
                cats = categories_by_field[field]
                theta = conditional[field]
                fi = idx[field]
                valid = fi >= 0
                log_theta = np.log(np.maximum(theta, 1e-300))  # K x C
                if np.any(valid):
                    log_joint[valid, :] += log_theta[:, fi[valid]].T
            log_norm = logsumexp(log_joint, axis=1)
            gamma = np.exp(log_joint - log_norm[:, None])
            ll = float(np.sum(log_norm))
            if not np.isfinite(ll):
                raise M21RepresentationError("LCA observed log-likelihood non-finite")
            log_prior_obs.append(ll)
            if it > 1:
                if abs(ll - prev_ll) <= float(self.tolerance):
                    converged = True
                    prev_ll = ll
                    break
            prev_ll = ll
            # M-step with fixed positive Dirichlet smoothing.
            prior = (gamma.sum(axis=0) + alpha_pi) / (float(n) + alpha_pi * float(k))
            prior = np.maximum(prior, 1e-15)
            prior = prior / prior.sum()
            for field in fields:
                cats = categories_by_field[field]
                c = len(cats)
                fi = idx[field]
                counts = np.zeros((k, c), dtype=float)
                for ci in range(c):
                    mask = fi == ci
                    if np.any(mask):
                        counts[:, ci] = gamma[mask, :].sum(axis=0)
                denom = counts.sum(axis=1, keepdims=True) + alpha * float(c)
                theta = (counts + alpha) / np.maximum(denom, 1e-15)
                theta = np.maximum(theta, 1e-15)
                theta = theta / theta.sum(axis=1, keepdims=True)
                conditional[field] = theta
        # Final E-step / likelihood.
        log_joint = np.tile(np.log(np.maximum(prior, 1e-300))[None, :], (n, 1))
        for field in fields:
            fi = idx[field]
            valid = fi >= 0
            log_theta = np.log(np.maximum(conditional[field], 1e-300))
            if np.any(valid):
                log_joint[valid, :] += log_theta[:, fi[valid]].T
        log_norm = logsumexp(log_joint, axis=1)
        gamma = np.exp(log_joint - log_norm[:, None])
        final_ll = float(np.sum(log_norm))
        # Deterministic class ordering: descending prior, then lexicographic conditional flatten.
        def _class_key(cl: int) -> tuple[Any, ...]:
            flat = tuple(float(v) for f in fields for v in np.round(conditional[f][cl, :], 12))
            return (-float(prior[cl]), flat)
        perm = sorted(range(k), key=_class_key)
        prior = prior[np.asarray(perm, dtype=int)]
        gamma = gamma[:, np.asarray(perm, dtype=int)]
        conditional = {f: conditional[f][np.asarray(perm, dtype=int), :] for f in fields}
        # Penalized MAP objective (Dirichlet log-prior plus observed log-likelihood).
        penalty = 0.0
        for field in fields:
            c = len(categories_by_field[field])
            theta = conditional[field]
            penalty += float(np.sum((alpha - 1.0) * np.log(np.maximum(theta, 1e-300))))
            penalty -= float(k * (gammaln(alpha * c) - c * gammaln(alpha)))
        penalty += float(np.sum((alpha_pi - 1.0) * np.log(np.maximum(prior, 1e-300))))
        penalty -= float(gammaln(alpha_pi * k) - k * gammaln(alpha_pi))
        classes_present = [int(np.sum(prior > 1e-10))]
        self.field_names_ = fields
        self.categories_by_field_ = categories_by_field
        self.prior_ = prior
        self.conditional_ = conditional
        self.convergence_ = {
            "converged": bool(converged),
            "iterations": int(it),
            "max_iter": int(self.max_iter),
            "tolerance": float(self.tolerance),
            "observed_data_log_likelihood_final": final_ll,
            "observed_data_log_likelihood_initial": float(log_prior_obs[0]) if log_prior_obs else None,
            "observed_data_loglik_history_sample": [float(v) for v in log_prior_obs[:: max(1, len(log_prior_obs) // 20)]],
            "penalized_map_objective": float(final_ll + penalty),
            "alpha_categorical": float(alpha),
            "alpha_mixture": float(alpha_pi),
            "initialization": "deterministic Dirichlet-perturbed empirical frequencies, uniform prior",
            "missing_observation_handling": "missing field categories omitted from likelihood contribution (marginalized)",
            "documented_unknown_categories": "retained as explicit category levels distinct from missing",
            "class_ordering": "descending prior then lexicographic rounded conditional probabilities",
        }
        # Training posterior summary.
        ent = -np.sum(gamma * np.log(np.maximum(gamma, 1e-300)), axis=1)
        self.training_fit_summary_ = {
            "training_rows": int(n),
            "class_prior": prior.tolist(),
            "class_mass_counts_soft": (gamma.sum(axis=0)).tolist(),
            "posterior_entropy_mean": float(np.mean(ent)) if len(ent) else 0.0,
            "posterior_max_probability_mean": float(np.mean(gamma.max(axis=1))) if len(gamma) else 0.0,
            "empty_or_near_empty_classes": int(sum(1 for v in prior if v < 1e-4)),
            "min_conditional_probability": float(min(np.min(conditional[f]) for f in fields)),
            "all_posterior_simplex": bool(np.all(np.isfinite(gamma)) and np.all(gamma >= 0.0) and np.allclose(gamma.sum(axis=1), 1.0, atol=1e-10)),
        }
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.prior_ is None or self.conditional_ is None or self.categories_by_field_ is None or self.field_names_ is None:
            raise M21RepresentationError("LCA is not fitted")

    def posterior_with_diagnostics(self, frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
        self._check()
        if any(f not in frame.columns for f in self.field_names_):
            raise M21RepresentationError("LCA query missing required fields")
        n = len(frame)
        k = int(self.classes)
        if n == 0:
            return np.zeros((0, k), dtype=float), {"rows": 0}
        log_joint = np.tile(np.log(np.maximum(self.prior_, 1e-300))[None, :], (n, 1))
        idx = self._encode_field_indices(frame, self.categories_by_field_, self.field_names_)
        observed_fields_per_row = np.zeros(n, dtype=int)
        unknown_field_cells = 0
        missing_field_cells = 0
        for field in self.field_names_:
            fi = idx[field]
            valid = fi >= 0
            observed_fields_per_row += valid.astype(int)
            missing_field_cells += int(np.sum(~valid))
            if np.any(valid):
                log_theta = np.log(np.maximum(self.conditional_[field], 1e-300))
                log_joint[valid, :] += log_theta[:, fi[valid]].T
        log_norm = logsumexp(log_joint, axis=1)
        if not bool(np.isfinite(log_norm).all()):
            raise M21RepresentationError("LCA posterior normalizer non-finite")
        post = np.exp(log_joint - log_norm[:, None])
        post = np.maximum(post, 0.0)
        sums = post.sum(axis=1, keepdims=True)
        if np.any(sums <= 0.0) or not bool(np.isfinite(post).all()):
            raise M21RepresentationError("LCA posterior normalization failure")
        post = post / sums
        empty_profiles = int(np.sum(observed_fields_per_row == 0))
        if empty_profiles > 0:
            # Explicitly return training prior for empty eligible profiles.
            post[observed_fields_per_row == 0, :] = self.prior_
        ent = -np.sum(post * np.log(np.maximum(post, 1e-300)), axis=1)
        diag = {
            "rows": int(n),
            "observed_fields_per_row_mean": float(np.mean(observed_fields_per_row)) if n else 0.0,
            "empty_eligible_observation_profile_count": empty_profiles,
            "missing_or_unseen_field_cell_count": int(missing_field_cells),
            "missing_or_unseen_field_cell_fraction": float(missing_field_cells / max(1, n * len(self.field_names_))),
            "posterior_sum_min": float(np.min(post.sum(axis=1))) if n else 1.0,
            "posterior_sum_max": float(np.max(post.sum(axis=1))) if n else 1.0,
            "all_posteriors_finite_nonnegative_sum_one": bool(np.all(np.isfinite(post)) and np.all(post >= 0.0) and np.allclose(post.sum(axis=1), 1.0, atol=1e-10)),
            "posterior_entropy_mean": float(np.mean(ent)) if n else 0.0,
            "posterior_max_probability_mean": float(np.mean(post.max(axis=1))) if n else 0.0,
            "posterior_max_probability_min": float(np.min(post.max(axis=1))) if n else 0.0,
            "empty_or_near_empty_class_post_fraction": float(np.mean(post < 1e-4)),
            "observed_data_log_likelihood_mean": float(np.mean(log_norm)),
            "observed_data_log_likelihood_total": float(np.sum(log_norm)),
        }
        return post, diag

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        post, diag = self.posterior_with_diagnostics(frame)
        out = pd.DataFrame({f"m21_lca::{j:02d}": post[:, j] for j in range(post.shape[1])})
        diag = {**diag, "class_prior": self.prior_.tolist() if self.prior_ is not None else []}
        return out.reset_index(drop=True), diag

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return stable_json_state({
            "classes": int(self.classes),
            "alpha_categorical": float(self.alpha_categorical),
            "alpha_mixture": float(self.alpha_mixture),
            "max_iter": int(self.max_iter),
            "tolerance": float(self.tolerance),
            "init_perturbation": float(self.init_perturbation),
            "field_names": list(self.field_names_),
            "categories_by_field": self.categories_by_field_,
            "prior": self.prior_,
            "conditional": {f: v for f, v in self.conditional_.items()},
            "convergence": self.convergence_,
            "training_fit_summary": self.training_fit_summary_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "LatentClassAnalysis":
        return cls(
            classes=int(state["classes"]),
            alpha_categorical=float(state["alpha_categorical"]),
            alpha_mixture=float(state["alpha_mixture"]),
            max_iter=int(state["max_iter"]),
            tolerance=float(state["tolerance"]),
            init_perturbation=float(state["init_perturbation"]),
            field_names_=tuple(state["field_names"]),
            categories_by_field_={f: list(v) for f, v in state["categories_by_field"].items()},
            prior_=np.asarray(state["prior"], dtype=float),
            conditional_={f: np.asarray(v, dtype=float) for f, v in state["conditional"].items()},
            convergence_=dict(state["convergence"]),
            training_fit_summary_=dict(state["training_fit_summary"]),
            fitted_=True,
        )

    def release(self) -> None:
        self.field_names_ = None
        self.categories_by_field_ = None
        self.prior_ = None
        self.conditional_ = None
        self.convergence_ = None
        self.training_fit_summary_ = None
        self.fitted_ = False
