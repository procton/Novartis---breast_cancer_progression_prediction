"""Fold-local CPU-native masked categorical reconstruction (Family E).

A single hidden tanh layer produces a shared four-dimensional latent bottleneck
for each predeclared field mask. Field-specific linear softmax decoders predict
the masked field. All paths share the encoder, field masking is strict, and
deployment embeddings are the fixed arithmetic mean of the field-masked latents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .categorical import FIELD_NAMES, MISSING_CATEGORY
from .common import M21RepresentationError, canonical_row_order, stable_json_state


@dataclass
class MaskedCategoricalReconstructionEncoder:
    latent_dimension: int = 4
    l2_regularization: float = 1e-3
    max_iter: int = 1000
    ftol: float = 1e-12
    gtol: float = 1e-6
    weight_bound: float = 5.0
    conditional_alpha: float = 1.0
    field_names_: tuple[str, ...] | None = None
    input_categories_: dict[str, list[str]] | None = None
    output_categories_: dict[str, list[str]] | None = None
    input_slices_: list[tuple[int, int]] | None = None
    input_feature_count_: int | None = None
    params_: np.ndarray | None = None
    convergence_: dict[str, Any] | None = None
    marginal_probs_: dict[str, np.ndarray] | None = None
    conditional_parents_: dict[str, str] | None = None
    conditional_tables_: dict[str, np.ndarray] | None = None
    conditional_parent_categories_: dict[str, list[str]] | None = None
    training_reconstruction_: dict[str, Any] | None = None
    fitted_: bool = False

    # ---- architecture / parameter helpers ----
    def _unpack(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        self._check_shapes()
        k = int(self.latent_dimension)
        q = int(self.input_feature_count_)
        assert self.output_categories_ is not None and self.field_names_ is not None
        pos = 0
        W_enc = theta[pos:pos + q * k].reshape(q, k)
        pos += q * k
        b_enc = theta[pos:pos + k]
        pos += k
        W_dec: dict[str, np.ndarray] = {}
        b_dec: dict[str, np.ndarray] = {}
        for field in self.field_names_:
            c = len(self.output_categories_[field])
            W_dec[field] = theta[pos:pos + c * k].reshape(c, k)
            pos += c * k
            b_dec[field] = theta[pos:pos + c]
            pos += c
        if pos != len(theta):
            raise M21RepresentationError("Masked reconstruction parameter length mismatch")
        return W_enc, b_enc, W_dec, b_dec

    def _pack(
        self,
        W_enc: np.ndarray,
        b_enc: np.ndarray,
        W_dec: Mapping[str, np.ndarray],
        b_dec: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        self._check_shapes()
        assert self.field_names_ is not None
        pieces = [np.asarray(W_enc, dtype=float).reshape(-1), np.asarray(b_enc, dtype=float).reshape(-1)]
        for field in self.field_names_:
            pieces.append(np.asarray(W_dec[field], dtype=float).reshape(-1))
            pieces.append(np.asarray(b_dec[field], dtype=float).reshape(-1))
        return np.concatenate(pieces)

    def _param_count(self) -> int:
        self._check_shapes()
        assert self.input_feature_count_ is not None and self.output_categories_ is not None and self.field_names_ is not None
        return (
            int(self.input_feature_count_) * int(self.latent_dimension)
            + int(self.latent_dimension)
            + sum(len(self.output_categories_[f]) * int(self.latent_dimension) + len(self.output_categories_[f]) for f in self.field_names_)
        )

    def _check_shapes(self) -> None:
        if (
            self.field_names_ is None or self.input_categories_ is None or self.output_categories_ is None
            or self.input_slices_ is None or self.input_feature_count_ is None
        ):
            raise M21RepresentationError("Masked encoder schema is not initialized")

    def _check(self) -> None:
        if not self.fitted_ or self.params_ is None or self.convergence_ is None:
            raise M21RepresentationError("Masked reconstruction encoder is not fitted")

    def _initial_params(self) -> np.ndarray:
        n_params = self._param_count()
        k = int(self.latent_dimension)
        q = int(self.input_feature_count_ or 0)
        assert self.output_categories_ is not None and self.field_names_ is not None
        theta = np.zeros(n_params, dtype=float)
        # Deterministic, bounded small initialization formula (no RNG / seed search).
        for i in range(n_params):
            theta[i] = 0.05 * np.sin(0.37 * (i + 1)) + 0.02 * np.cos(0.11 * (i + 1))
        # Biases initialized exactly zero for deterministic centered start.
        pos = q * k
        theta[pos:pos + k] = 0.0
        pos += k
        for field in self.field_names_:
            c = len(self.output_categories_[field])
            pos += c * k
            theta[pos:pos + c] = 0.0
            pos += c
        return theta

    # ---- encoding ----
    def _fit_categories_from_frame(self, frame: pd.DataFrame) -> None:
        if any(f not in frame.columns for f in FIELD_NAMES):
            raise M21RepresentationError("Masked reconstruction frame missing required fields")
        input_categories: dict[str, list[str]] = {}
        output_categories: dict[str, list[str]] = {}
        for field in FIELD_NAMES:
            vals = frame[field].astype(str).tolist()
            observed = sorted({v for v in vals if v != MISSING_CATEGORY})
            if not observed:
                raise M21RepresentationError(f"Field {field} has no observed non-missing categories")
            input_cats = sorted(set(observed) | {MISSING_CATEGORY})
            input_categories[field] = input_cats
            output_categories[field] = observed
        self.field_names_ = tuple(FIELD_NAMES)
        self.input_categories_ = input_categories
        self.output_categories_ = output_categories
        slices: list[tuple[int, int]] = []
        pos = 0
        for field in self.field_names_:
            c = len(input_categories[field])
            slices.append((pos, pos + c))
            pos += c
        self.input_slices_ = slices
        self.input_feature_count_ = pos

    def _encode_inputs(self, frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
        self._check_shapes()
        assert self.field_names_ is not None and self.input_categories_ is not None and self.input_slices_ is not None
        n = len(frame)
        X = np.zeros((n, int(self.input_feature_count_ or 0)), dtype=float)
        unseen_counts: dict[str, int] = {}
        missing_counts: dict[str, int] = {}
        for field, (start, end) in zip(self.field_names_, self.input_slices_):
            cats = self.input_categories_[field]
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            unseen = 0
            missing = 0
            vals = frame[field].astype(str).tolist()
            for i, v in enumerate(vals):
                if v in cat_to_idx:
                    X[i, start + cat_to_idx[v]] = 1.0
                    if v == MISSING_CATEGORY:
                        missing += 1
                else:
                    unseen += 1
                    X[i, start + cat_to_idx[MISSING_CATEGORY]] = 1.0
            unseen_counts[field] = int(unseen)
            missing_counts[field] = int(missing)
        diag = {
            "unseen_rows_per_field": unseen_counts,
            "missing_rows_per_field": missing_counts,
            "unseen_row_fraction_mean": float(np.mean([unseen_counts[f] / max(1, n) for f in self.field_names_])) if n else 0.0,
        }
        return X, diag

    def _targets_and_valid(self, frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
        self._check_shapes()
        assert self.field_names_ is not None and self.output_categories_ is not None
        targets: dict[str, np.ndarray] = {}
        valid: dict[str, np.ndarray] = {}
        excluded_non_output: dict[str, int] = {}
        n = len(frame)
        for field in self.field_names_:
            cats = self.output_categories_[field]
            idx_map = {c: i for i, c in enumerate(cats)}
            vals = frame[field].astype(str).tolist()
            y = np.full(n, -1, dtype=int)
            valid_mask = np.zeros(n, dtype=bool)
            excluded = 0
            for i, v in enumerate(vals):
                if v == MISSING_CATEGORY or v not in idx_map:
                    if v != MISSING_CATEGORY:
                        excluded += 1
                    continue
                y[i] = idx_map[v]
                valid_mask[i] = True
            targets[field] = y
            valid[field] = valid_mask
            excluded_non_output[field] = int(excluded)
        return targets, valid, excluded_non_output

    def _masked_inputs(self, X: np.ndarray) -> list[np.ndarray]:
        self._check_shapes()
        assert self.input_slices_ is not None and self.field_names_ is not None
        out = []
        for start, end in self.input_slices_:
            A = X.copy()
            A[:, start:end] = 0.0
            out.append(A)
        return out

    def _loss_and_gradient_core(
        self,
        theta: np.ndarray,
        masked_inputs: Sequence[np.ndarray],
        target_indices: Mapping[str, np.ndarray],
        valid_masks: Mapping[str, np.ndarray],
        *,
        need_gradient: bool = True,
    ) -> tuple[float, np.ndarray | None, dict[str, Any]]:
        self._check_shapes()
        assert self.field_names_ is not None and self.output_categories_ is not None
        W_enc, b_enc, W_dec, b_dec = self._unpack(theta)
        k = int(self.latent_dimension)
        q = int(self.input_feature_count_ or 0)
        grad_W_enc = np.zeros_like(W_enc) if need_gradient else None
        grad_b_enc = np.zeros_like(b_enc) if need_gradient else None
        grad_W_dec = {f: np.zeros_like(W_dec[f]) for f in self.field_names_} if need_gradient else None
        grad_b_dec = {f: np.zeros_like(b_dec[f]) for f in self.field_names_} if need_gradient else None
        field_losses: dict[str, float] = {}
        field_accs: dict[str, float] = {}
        field_valid_counts: dict[str, int] = {}
        active_fields = 0
        for field, A in zip(self.field_names_, masked_inputs):
            y = target_indices[field]
            valid = valid_masks[field]
            n_valid = int(np.sum(valid))
            field_valid_counts[field] = n_valid
            if n_valid == 0:
                field_losses[field] = 0.0
                field_accs[field] = 0.0
                continue
            active_fields += 1
            h = np.tanh(A @ W_enc + b_enc)  # n x k
            logits = h @ W_dec[field].T + b_dec[field]  # n x C
            mx = np.max(logits, axis=1, keepdims=True)
            exps = np.exp(logits - mx)
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            yv = y[valid]
            pv = probs[valid, :]
            loss = float(-np.mean(np.log(np.maximum(pv[np.arange(n_valid), yv], 1e-300))))
            field_losses[field] = loss
            field_accs[field] = float(np.mean(np.argmax(pv, axis=1) == yv))
            if need_gradient:
                dlogits = probs.copy()
                valid_idx = np.where(valid)[0]
                dlogits[valid_idx, y[valid_idx]] -= 1.0
                dlogits[~valid, :] = 0.0
                dlogits *= 1.0 / (float(len(self.field_names_)) * float(n_valid))
                grad_W_dec[field] += dlogits.T @ h  # type: ignore[index]
                grad_b_dec[field] += dlogits.sum(axis=0)  # type: ignore[index]
                grad_h = dlogits @ W_dec[field]
                grad_preact = grad_h * (1.0 - h ** 2)
                grad_W_enc += A.T @ grad_preact  # type: ignore[operator]
                grad_b_enc += grad_preact.sum(axis=0)  # type: ignore[operator]
        if active_fields == 0:
            raise M21RepresentationError("No eligible observed reconstruction targets")
        loss_total = float(sum(field_losses.values()) / float(active_fields))
        lam = float(self.l2_regularization)
        if lam > 0.0:
            loss_total += float(0.5 * lam * (np.sum(W_enc ** 2) + sum(np.sum(W_dec[f] ** 2) for f in self.field_names_)))
        if not np.isfinite(loss_total):
            raise M21RepresentationError("Masked reconstruction loss non-finite")
        if need_gradient:
            grad_W_enc += lam * W_enc  # type: ignore[operator]
            for f in self.field_names_:
                grad_W_dec[f] += lam * W_dec[f]  # type: ignore[index]
            theta_grad = self._pack(grad_W_enc, grad_b_enc, grad_W_dec, grad_b_dec)  # type: ignore[arg-type]
            if not bool(np.isfinite(theta_grad).all()):
                raise M21RepresentationError("Masked reconstruction gradient non-finite")
        else:
            theta_grad = None
        info = {
            "field_losses": field_losses,
            "field_accuracies": field_accs,
            "field_valid_counts": field_valid_counts,
            "active_field_count": active_fields,
            "field_balanced_categorical_cross_entropy": float(sum(field_losses.values()) / float(active_fields)),
            "regularized_objective": loss_total,
        }
        return loss_total, theta_grad, info

    def loss_and_gradient(
        self,
        theta: np.ndarray,
        X_input: np.ndarray,
        target_indices: Mapping[str, np.ndarray],
        valid_masks: Mapping[str, np.ndarray],
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Public analytic loss/gradient entry point also used by finite-difference tests."""
        self._check_shapes()
        masked = self._masked_inputs(np.asarray(X_input, dtype=float))
        loss, grad, info = self._loss_and_gradient_core(theta, masked, target_indices, valid_masks, need_gradient=True)
        assert grad is not None
        return loss, grad, info

    def _fit_marginal_and_conditional_baselines(
        self,
        frame: pd.DataFrame,
        targets: Mapping[str, np.ndarray],
        valid: Mapping[str, np.ndarray],
    ) -> None:
        assert self.field_names_ is not None and self.output_categories_ is not None and self.input_categories_ is not None
        fields = self.field_names_
        n = len(frame)
        marginal: dict[str, np.ndarray] = {}
        for field in fields:
            c = len(self.output_categories_[field])
            counts = np.zeros(c, dtype=float)
            y = targets[field]
            v = valid[field]
            for ci in range(c):
                counts[ci] = float(np.sum(y[v] == ci))
            # Laplace smoothing alpha=1 only for strictly positive marginal baseline probabilities.
            probs = (counts + 1.0) / (counts.sum() + float(c))
            marginal[field] = probs / probs.sum()
        self.marginal_probs_ = marginal
        parents: dict[str, str] = {}
        tables: dict[str, np.ndarray] = {}
        parent_cats_store: dict[str, list[str]] = {}
        alpha = float(self.conditional_alpha)
        # Input category maps for all fields (includes explicit MISSING category).
        input_maps = {f: {c: i for i, c in enumerate(self.input_categories_[f])} for f in fields}
        for field in fields:
            y = targets[field]
            v = valid[field]
            # Deterministic outcome-independent parent selection by training mutual information.
            best_parent = None
            best_mi = -1.0
            for cand in fields:
                if cand == field:
                    continue
                pvals = frame[cand].astype(str).to_numpy()
                pidx = np.asarray([input_maps[cand].get(str(x), input_maps[cand][MISSING_CATEGORY]) for x in pvals], dtype=int)
                n_valid = int(np.sum(v))
                if n_valid == 0:
                    continue
                yv = y[v]
                pv = pidx[v]
                c_out = len(self.output_categories_[field])
                c_par = len(self.input_categories_[cand])
                table = np.zeros((c_par, c_out), dtype=float)
                for ii in range(n_valid):
                    table[pv[ii], yv[ii]] += 1.0
                py = table.sum(axis=0) / n_valid
                pp = table.sum(axis=1) / n_valid
                pxy = table / n_valid
                mi = 0.0
                for a in range(c_par):
                    for b in range(c_out):
                        if pxy[a, b] > 0 and pp[a] > 0 and py[b] > 0:
                            mi += float(pxy[a, b] * np.log(pxy[a, b] / (pp[a] * py[b])))
                if mi > best_mi + 1e-15 or (abs(mi - best_mi) <= 1e-15 and (best_parent is None or cand < best_parent)):
                    best_mi = mi
                    best_parent = cand
            if best_parent is None:
                raise M21RepresentationError(f"No conditional baseline parent available for {field}")
            c_par = len(self.input_categories_[best_parent])
            c_out = len(self.output_categories_[field])
            pidx = np.asarray([input_maps[best_parent].get(str(x), input_maps[best_parent][MISSING_CATEGORY]) for x in frame[best_parent].astype(str).tolist()], dtype=int)
            counts = np.zeros((c_par, c_out), dtype=float)
            y = targets[field]
            v = valid[field]
            for i in np.where(v)[0]:
                counts[pidx[i], y[i]] += 1.0
            table = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * float(c_out))
            # Fallback rows without training counts use training marginal.
            empty = counts.sum(axis=1) == 0
            if np.any(empty):
                table[empty, :] = marginal[field][None, :]
            parents[field] = str(best_parent)
            tables[field] = table
            parent_cats_store[field] = list(self.input_categories_[best_parent])
        self.conditional_parents_ = parents
        self.conditional_tables_ = tables
        self.conditional_parent_categories_ = parent_cats_store

    # ---- fit / transform ----
    def fit(self, frame: pd.DataFrame) -> "MaskedCategoricalReconstructionEncoder":
        if self.fitted_:
            raise M21RepresentationError("Masked reconstruction encoder already fitted")
        if int(self.latent_dimension) != 4:
            raise M21RepresentationError("M21 masked latent dimension is locked to 4")
        if len(frame) == 0:
            raise M21RepresentationError("Masked reconstruction requires non-empty covariates")
        order = canonical_row_order(frame, list(FIELD_NAMES))
        ordered = frame.iloc[order].reset_index(drop=True)
        self._fit_categories_from_frame(ordered)
        X, _ = self._encode_inputs(ordered)
        targets, valid, _ = self._targets_and_valid(ordered)
        masked = self._masked_inputs(X)
        theta0 = self._initial_params()
        bounds = [(-float(self.weight_bound), float(self.weight_bound))] * len(theta0)

        def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            loss, grad, _ = self._loss_and_gradient_core(theta, masked, targets, valid, need_gradient=True)
            assert grad is not None
            return loss, grad

        res = minimize(
            _obj,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(self.max_iter), "ftol": float(self.ftol), "gtol": float(self.gtol), "maxls": 50},
        )
        if not bool(res.success):
            raise M21RepresentationError(f"Masked reconstruction optimizer did not converge: {res.message}")
        theta = np.asarray(res.x, dtype=float)
        if len(theta) != len(theta0) or not bool(np.isfinite(theta).all()):
            raise M21RepresentationError("Masked reconstruction produced invalid parameters")
        max_abs_grad = float(np.max(np.abs(_obj(theta)[1])))
        self.params_ = theta
        self.convergence_ = {
            "optimizer": "L-BFGS-B",
            "optimizer_success": bool(res.success),
            "message": str(res.message)[:300],
            "iterations": int(getattr(res, "nit", 0)),
            "function_evaluations": int(getattr(res, "nfev", 0)),
            "objective_final": float(res.fun),
            "max_abs_gradient": max_abs_grad,
            "max_iter": int(self.max_iter),
            "ftol": float(self.ftol),
            "gtol": float(self.gtol),
            "weight_bound": float(self.weight_bound),
            "l2_regularization": float(self.l2_regularization),
            "initialization": "deterministic sinusoidal small weights, zero biases",
            "architecture": "shared one-hidden-layer tanh latent bottleneck (4) + field-specific softmax decoders",
            "field_balanced_loss": True,
            "missing_targets_excluded": True,
        }
        loss, _, _ = self._loss_and_gradient_core(theta, masked, targets, valid, need_gradient=False)
        if not np.isfinite(loss):
            raise M21RepresentationError("Final masked reconstruction objective non-finite")
        self._fit_marginal_and_conditional_baselines(ordered, targets, valid)
        self.fitted_ = True
        _, diag = self.transform_with_diagnostics(ordered, include_embedding=False)
        self.training_reconstruction_ = diag["reconstruction"]
        return self

    def _field_paths(self, frame: pd.DataFrame) -> tuple[list[np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        self._check()
        assert self.field_names_ is not None and self.output_categories_ is not None
        X, enc_diag = self._encode_inputs(frame)
        W_enc, b_enc, W_dec, b_dec = self._unpack(self.params_)  # type: ignore[arg-type]
        masked = self._masked_inputs(X)
        h_list: list[np.ndarray] = []
        probs: dict[str, np.ndarray] = {}
        logits_dict: dict[str, np.ndarray] = {}
        for field, A in zip(self.field_names_, masked):
            h = np.tanh(A @ W_enc + b_enc)
            logits = h @ W_dec[field].T + b_dec[field]
            mx = np.max(logits, axis=1, keepdims=True)
            exps = np.exp(logits - mx)
            p = exps / np.sum(exps, axis=1, keepdims=True)
            h_list.append(h)
            probs[field] = p
            logits_dict[field] = logits
        return h_list, probs, logits_dict, enc_diag

    def field_path(self, frame: pd.DataFrame, field: str) -> tuple[np.ndarray, np.ndarray]:
        """Return latent z_field and softmax probabilities for one masked field."""
        self._check()
        assert self.field_names_ is not None
        if field not in self.field_names_:
            raise M21RepresentationError("Unknown masked field")
        X, _ = self._encode_inputs(frame)
        W_enc, b_enc, W_dec, b_dec = self._unpack(self.params_)  # type: ignore[arg-type]
        idx = list(self.field_names_).index(field)
        A = self._masked_inputs(X)[idx]
        h = np.tanh(A @ W_enc + b_enc)
        logits = h @ W_dec[field].T + b_dec[field]
        mx = np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits - mx)
        p = exps / np.sum(exps, axis=1, keepdims=True)
        return h, p

    def _reconstruction_metrics_on_frame(self, frame: pd.DataFrame) -> dict[str, Any]:
        self._check()
        assert self.field_names_ is not None and self.output_categories_ is not None and self.marginal_probs_ is not None
        assert self.conditional_tables_ is not None and self.conditional_parents_ is not None and self.conditional_parent_categories_ is not None
        targets, valid, excluded_non_output = self._targets_and_valid(frame)
        h_list, probs, _, enc_diag = self._field_paths(frame)
        X, _ = self._encode_inputs(frame)
        n = len(frame)
        per_field: dict[str, Any] = {}
        model_losses = []
        marginal_losses = []
        conditional_losses = []
        model_accs = []
        marginal_accs = []
        conditional_accs = []
        for field in self.field_names_:
            cats = self.output_categories_[field]
            y = targets[field]
            v = valid[field]
            n_valid = int(np.sum(v))
            p = probs[field]
            marg = self.marginal_probs_[field]
            parent = self.conditional_parents_[field]
            p_cats = self.conditional_parent_categories_[field]
            p_map = {c: i for i, c in enumerate(p_cats)}
            table = self.conditional_tables_[field]
            if n_valid == 0:
                per_field[field] = {
                    "valid_targets": 0,
                    "missing_targets_excluded": int(n - n_valid),
                    "targets_excluded_non_output_category": int(excluded_non_output[field]),
                    "model_log_loss": None,
                    "marginal_log_loss": None,
                    "conditional_log_loss": None,
                }
                continue
            yv = y[v]
            pv = p[v, :]
            model_ll = -np.log(np.maximum(pv[np.arange(n_valid), yv], 1e-300))
            model_loss = float(np.mean(model_ll))
            marginal_pv = marg[yv]
            marginal_loss = float(np.mean(-np.log(np.maximum(marginal_pv, 1e-300))))
            # Conditional baseline lookup.
            parent_vals = frame.loc[v, parent].astype(str).tolist()
            cond_probs = np.zeros(n_valid, dtype=float)
            for ii, pval in enumerate(parent_vals):
                pi = p_map.get(pval, p_map[MISSING_CATEGORY])
                cond_probs[ii] = table[pi, yv[ii]]
            conditional_loss = float(np.mean(-np.log(np.maximum(cond_probs, 1e-300))))
            pred = np.argmax(pv, axis=1)
            cond_pred = np.argmax(table[[p_map.get(str(x), p_map[MISSING_CATEGORY]) for x in parent_vals], :], axis=1)
            model_acc = float(np.mean(pred == yv))
            marginal_pred = int(np.argmax(marg))
            marginal_acc = float(np.mean(yv == marginal_pred))
            cond_acc = float(np.mean(cond_pred == yv))
            # Macro-recall balanced accuracy over output classes present in validation targets.
            present_classes = sorted(set(yv.tolist()))
            recalls = []
            cond_recalls = []
            for ci in present_classes:
                mask_c = yv == ci
                if np.any(mask_c):
                    recalls.append(float(np.mean(pred[mask_c] == ci)))
                    cond_recalls.append(float(np.mean(cond_pred[mask_c] == ci)))
            balanced_acc = float(np.mean(recalls)) if recalls else None
            cond_balanced_acc = float(np.mean(cond_recalls)) if cond_recalls else None
            model_losses.append(model_loss)
            marginal_losses.append(marginal_loss)
            conditional_losses.append(conditional_loss)
            model_accs.append(model_acc)
            marginal_accs.append(marginal_acc)
            conditional_accs.append(cond_acc)
            per_field[field] = {
                "valid_targets": n_valid,
                "missing_targets_excluded": int(n - n_valid - excluded_non_output[field]),
                "targets_excluded_non_output_category": int(excluded_non_output[field]),
                "model_log_loss": model_loss,
                "marginal_log_loss": marginal_loss,
                "conditional_log_loss": conditional_loss,
                "model_minus_marginal_log_loss": float(model_loss - marginal_loss),
                "model_minus_conditional_log_loss": float(model_loss - conditional_loss),
                "model_accuracy": model_acc,
                "marginal_accuracy": marginal_acc,
                "conditional_accuracy": cond_acc,
                "model_balanced_accuracy": balanced_acc,
                "conditional_balanced_accuracy": cond_balanced_acc,
                "parent_field_for_conditional_baseline": parent,
                "cardinality_output": len(cats),
            }
        # Deployment embedding = mean of field-masked latents.
        h_stack = np.stack(h_list, axis=0)  # F x n x 4
        emb = h_stack.mean(axis=0) if h_stack.size else np.zeros((n, int(self.latent_dimension)))
        emb_var = np.var(emb, axis=0, ddof=0) if n else np.zeros(int(self.latent_dimension))
        if n > 1:
            cov = np.cov(emb, rowvar=False)
            eig = np.linalg.eigvalsh(np.atleast_2d(cov))
            eig = np.maximum(eig, 0.0)
            e_sum = float(np.sum(eig))
            eff_rank = float(np.exp(-np.sum((eig / e_sum) * np.log(np.maximum(eig / e_sum, 1e-300))))) if e_sum > 0 else 0.0
        else:
            eig = np.zeros(int(self.latent_dimension))
            eff_rank = 0.0
        # Latent collapse diagnostics across per-field masked latents.
        all_h = h_stack.reshape(-1, int(self.latent_dimension)) if h_stack.size else np.zeros((0, int(self.latent_dimension)))
        h_var = np.var(all_h, axis=0, ddof=0) if len(all_h) else np.zeros(int(self.latent_dimension))
        h_std = np.std(all_h, axis=0, ddof=0)
        latent_corr_max = 0.0
        if len(all_h) > 1 and int(self.latent_dimension) > 1:
            corr = np.corrcoef(all_h, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0)
            latent_corr_max = float(np.max(np.abs(corr - np.eye(corr.shape[0]))))
        mean_max_prob = float(np.mean([np.mean(np.max(probs[f], axis=1)) for f in self.field_names_])) if n else 0.0
        field_count_n = len(model_losses)
        recon = {
            "rows": int(n),
            "fields_evaluated": int(field_count_n),
            "field_balanced_log_loss_model": float(np.mean(model_losses)) if model_losses else None,
            "field_balanced_log_loss_training_marginal": float(np.mean(marginal_losses)) if marginal_losses else None,
            "field_balanced_log_loss_conditional_baseline": float(np.mean(conditional_losses)) if conditional_losses else None,
            "field_balanced_improvement_vs_marginal_log_loss": float(np.mean(marginal_losses) - np.mean(model_losses)) if model_losses else None,
            "field_balanced_improvement_vs_conditional_log_loss": float(np.mean(conditional_losses) - np.mean(model_losses)) if model_losses else None,
            "field_balanced_accuracy_model": float(np.mean(model_accs)) if model_accs else None,
            "field_balanced_accuracy_marginal": float(np.mean(marginal_accs)) if marginal_accs else None,
            "field_balanced_accuracy_conditional": float(np.mean(conditional_accs)) if conditional_accs else None,
            "total_missing_targets_excluded": int(sum(n - int(np.sum(valid[f])) for f in self.field_names_)),
            "total_non_output_targets_excluded": int(sum(excluded_non_output.values())),
            "per_field": per_field,
            "embedding_bottleneck_variance_mean": float(np.mean(emb_var)),
            "embedding_bottleneck_variance_per_dim": emb_var.tolist(),
            "embedding_effective_rank": float(eff_rank),
            "embedding_covariance_eigenvalues": eig.tolist(),
            "per_field_latent_variance_mean": float(np.mean(h_var)),
            "per_field_latent_std_min": float(np.min(h_std)),
            "per_field_latent_dimensions_variance_below_1e-8": int(np.sum(h_var < 1e-8)),
            "latent_dimension_max_abs_correlation": latent_corr_max,
            "mean_max_softmax_probability": mean_max_prob,
            "reconstruction_collapse_detected": bool(int(np.sum(h_var < 1e-8)) > 0 or mean_max_prob > 0.9999),
        }
        return {"embedding": emb, "reconstruction": recon, "encoding": enc_diag, "probs": probs}

    def transform_with_diagnostics(
        self,
        frame: pd.DataFrame,
        *,
        include_embedding: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        metrics = self._reconstruction_metrics_on_frame(frame)
        emb = metrics["embedding"]
        out = pd.DataFrame({f"m21_masked::{j:02d}": emb[:, j] for j in range(emb.shape[1])})
        diag = {
            "encoding": metrics["encoding"],
            "reconstruction": metrics["reconstruction"],
            "field_masked_embedding": "arithmetic_mean_of_19_field_masked_latent_vectors",
            "strict_target_field_masking": True,
            "embedding_available": bool(include_embedding),
        }
        return out.reset_index(drop=True), diag

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def transform_df_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        return self.transform_with_diagnostics(frame)

    def state_dict(self) -> dict[str, Any]:
        self._check()
        assert self.field_names_ is not None and self.input_categories_ is not None and self.output_categories_ is not None
        assert self.input_slices_ is not None and self.params_ is not None
        return stable_json_state({
            "latent_dimension": int(self.latent_dimension),
            "l2_regularization": float(self.l2_regularization),
            "max_iter": int(self.max_iter),
            "ftol": float(self.ftol),
            "gtol": float(self.gtol),
            "weight_bound": float(self.weight_bound),
            "conditional_alpha": float(self.conditional_alpha),
            "field_names": list(self.field_names_),
            "input_categories": self.input_categories_,
            "output_categories": self.output_categories_,
            "input_slices": [list(x) for x in self.input_slices_],
            "input_feature_count": int(self.input_feature_count_ or 0),
            "params": self.params_,
            "convergence": self.convergence_,
            "marginal_probs": self.marginal_probs_,
            "conditional_parents": self.conditional_parents_,
            "conditional_tables": self.conditional_tables_,
            "conditional_parent_categories": self.conditional_parent_categories_,
            "training_reconstruction": self.training_reconstruction_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "MaskedCategoricalReconstructionEncoder":
        obj = cls(
            latent_dimension=int(state["latent_dimension"]),
            l2_regularization=float(state["l2_regularization"]),
            max_iter=int(state["max_iter"]),
            ftol=float(state["ftol"]),
            gtol=float(state["gtol"]),
            weight_bound=float(state["weight_bound"]),
            conditional_alpha=float(state["conditional_alpha"]),
            field_names_=tuple(state["field_names"]),
            input_categories_={k: list(v) for k, v in state["input_categories"].items()},
            output_categories_={k: list(v) for k, v in state["output_categories"].items()},
            input_slices_=[(int(a), int(b)) for a, b in state["input_slices"]],
            input_feature_count_=int(state["input_feature_count"]),
            params_=np.asarray(state["params"], dtype=float),
            convergence_=dict(state["convergence"]),
            marginal_probs_={k: np.asarray(v, dtype=float) for k, v in state["marginal_probs"].items()},
            conditional_parents_=dict(state["conditional_parents"]),
            conditional_tables_={k: np.asarray(v, dtype=float) for k, v in state["conditional_tables"].items()},
            conditional_parent_categories_={k: list(v) for k, v in state["conditional_parent_categories"].items()},
            training_reconstruction_=dict(state["training_reconstruction"]) if state.get("training_reconstruction") is not None else None,
            fitted_=True,
        )
        return obj

    def release(self) -> None:
        self.field_names_ = None
        self.input_categories_ = None
        self.output_categories_ = None
        self.input_slices_ = None
        self.input_feature_count_ = None
        self.params_ = None
        self.convergence_ = None
        self.marginal_probs_ = None
        self.conditional_parents_ = None
        self.conditional_tables_ = None
        self.conditional_parent_categories_ = None
        self.training_reconstruction_ = None
        self.fitted_ = False
