"""Fold-local deterministic Multiple Correspondence Analysis (Family B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .categorical import RareCategoricalEncoder
from .common import M21RepresentationError, stable_json_state


@dataclass
class MultipleCorrespondenceAnalysis:
    dimension: int = 4
    support_min: int = 20
    encoder_: RareCategoricalEncoder | None = None
    category_columns_: list[str] | None = None
    column_masses_: np.ndarray | None = None
    right_vectors_: np.ndarray | None = None
    singular_values_: np.ndarray | None = None
    singular_values_all_: np.ndarray | None = None
    explained_inertia_: float | None = None
    effective_rank_: int | None = None
    field_count_: int | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "MultipleCorrespondenceAnalysis":
        if self.fitted_:
            raise M21RepresentationError("MCA already fitted")
        if int(self.dimension) != 4:
            raise M21RepresentationError("M21 MCA dimension is locked to 4")
        if len(frame) == 0:
            raise M21RepresentationError("MCA fit requires non-empty covariates")
        enc = RareCategoricalEncoder(support_min=int(self.support_min)).fit(frame)
        design = enc.transform(frame)
        Z = design.to_numpy(dtype=float)
        Z = Z[np.lexsort([Z[:, j] for j in range(Z.shape[1] - 1, -1, -1)])] if Z.shape[1] > 0 else Z
        if Z.ndim != 2 or Z.shape[0] == 0 or Z.shape[1] < 1:
            raise M21RepresentationError("MCA design matrix invalid")
        if not bool(np.isfinite(Z).all()) or np.any(Z < -1e-12):
            raise M21RepresentationError("MCA disjunctive matrix must be finite nonnegative")
        fields = int(len(enc.field_names))
        n = Z.shape[0]
        row_sums = Z.sum(axis=1)
        if not np.allclose(row_sums, float(fields), atol=1e-10, rtol=0.0):
            raise M21RepresentationError("MCA disjunctive rows must sum to field count")
        col_sums = Z.sum(axis=0)
        keep = col_sums > 0.0
        if not np.any(keep):
            raise M21RepresentationError("MCA has no positive-mass categories")
        Z = Z[:, keep]
        columns = [c for c, k in zip(design.columns, keep) if k]
        col_sums = col_sums[keep]
        m = Z.shape[1]
        if m < 2:
            raise M21RepresentationError("MCA requires at least two positive-mass categories")
        n_total = float(n * fields)
        col_masses = col_sums / n_total
        if np.any(col_masses <= 0.0) or not bool(np.isfinite(col_masses).all()):
            raise M21RepresentationError("MCA zero/non-finite category mass")
        row_profiles = Z / float(fields)
        residual = (row_profiles - col_masses[None, :]) / np.sqrt(col_masses)[None, :]
        standard_residual = restd = residual * np.sqrt(float(n))
        u, s, vt = np.linalg.svd(standard_residual, full_matrices=False)
        k = min(int(self.dimension), len(s))
        v = np.zeros((m, int(self.dimension)), dtype=float)
        s_sel = np.zeros(int(self.dimension), dtype=float)
        s_sel[:k] = s[:k]
        v[:, :k] = vt[:k, :].T
        # Deterministic sign: first maximum absolute loading positive.
        for dim in range(int(self.dimension)):
            col = v[:, dim].copy()
            if float(np.max(np.abs(col))) <= 1e-14:
                v[:, dim] = 0.0
                continue
            idx = int(np.argmax(np.abs(col)))
            if col[idx] < 0.0:
                col = -col
            v[:, dim] = col
        # Degenerate singular directions are explicitly zeroed.
        s0 = float(s[0]) if len(s) else 0.0
        degenerate = np.zeros(int(self.dimension), dtype=bool)
        for dim in range(int(self.dimension)):
            if s_sel[dim] <= max(1e-12, 1e-12 * s0):
                degenerate[dim] = True
                v[:, dim] = 0.0
                s_sel[dim] = 0.0
        all_energy = float(np.sum(s ** 2))
        sel_energy = float(np.sum(s_sel ** 2))
        explained = float(sel_energy / all_energy) if all_energy > 0 else 0.0
        effective_rank = int(np.sum(s > max(1e-12, 1e-12 * s0))) if len(s) else 0
        self.encoder_ = enc
        self.category_columns_ = list(columns)
        self.column_masses_ = np.asarray(col_masses, dtype=float)
        self.right_vectors_ = v
        self.singular_values_ = s_sel
        self.singular_values_all_ = np.asarray(s, dtype=float)
        self.explained_inertia_ = explained
        self.effective_rank_ = effective_rank
        self.field_count_ = fields
        self.fitted_ = True
        # Reject any non-finite state immediately.
        if not bool(np.isfinite(self.right_vectors_).all()) or not bool(np.isfinite(self.column_masses_).all()):
            raise M21RepresentationError("MCA produced non-finite fitted state")
        return self

    def _check(self) -> None:
        if (
            not self.fitted_ or self.encoder_ is None or self.right_vectors_ is None
            or self.column_masses_ is None or self.singular_values_ is None
            or self.field_count_ is None
        ):
            raise M21RepresentationError("MCA is not fitted")

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        design, rdiag = self.encoder_.transform_with_diagnostics(frame)
        design = design.loc[:, list(self.category_columns_)]
        Z = design.to_numpy(dtype=float)
        if len(Z) == 0:
            out = pd.DataFrame({f"m21_mca::{j:02d}": np.zeros(0, dtype=float) for j in range(int(self.dimension))})
            return out, {"rows": 0, **rdiag}
        fields = int(self.field_count_)
        row_sums = Z.sum(axis=1)
        if not np.allclose(row_sums, float(fields), atol=1e-8, rtol=0.0):
            raise M21RepresentationError("MCA query rows do not preserve field mass")
        row_profiles = Z / float(fields)
        coords = ((row_profiles - self.column_masses_[None, :]) / np.sqrt(self.column_masses_)[None, :]) @ self.right_vectors_
        if not bool(np.isfinite(coords).all()):
            raise M21RepresentationError("MCA produced non-finite query coordinates")
        out = pd.DataFrame({f"m21_mca::{j:02d}": coords[:, j] for j in range(int(self.dimension))})
        train_coords = self._training_coords()
        diag = {
            **rdiag,
            "dimension": int(self.dimension),
            "singular_values": self.singular_values_.tolist(),
            "effective_rank": int(self.effective_rank_ or 0),
            "explained_inertia": float(self.explained_inertia_ or 0.0),
            "max_abs_training_coordinate": float(np.max(np.abs(train_coords))) if train_coords.size else 0.0,
            "max_abs_query_coordinate": float(np.max(np.abs(coords))) if len(coords) else 0.0,
            "out_of_support_rate": float(rdiag.get("out_of_support_rate_by_field_cell", 0.0)),
        }
        return out.reset_index(drop=True), diag

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def training_diagnostics(self, frame: pd.DataFrame) -> dict[str, Any]:
        self._check()
        design = self.encoder_.transform(frame)
        design = design.loc[:, list(self.category_columns_)]
        Z = design.to_numpy(dtype=float)
        fields = int(self.field_count_)
        row_profiles = Z / float(fields)
        coords = ((row_profiles - self.column_masses_[None, :]) / np.sqrt(self.column_masses_)[None, :]) @ self.right_vectors_
        if not bool(np.isfinite(coords).all()):
            raise M21RepresentationError("MCA training coordinate non-finite")
        # Reconstruction of fitted residual (not original categories).
        approx = coords @ self.right_vectors_.T
        full_res = (row_profiles - self.column_masses_[None, :]) / np.sqrt(self.column_masses_)[None, :]
        relative_error = float(
            np.linalg.norm(full_res - approx) / max(1e-12, np.linalg.norm(full_res))
        ) if np.linalg.norm(full_res) > 0 else 0.0
        self._train_coords = coords
        return {
            "training_dimensions": int(coords.shape[1]),
            "training_rows": int(coords.shape[0]),
            "category_count": int(Z.shape[1]),
            "effective_rank": int(self.effective_rank_ or 0),
            "singular_values": self.singular_values_.tolist(),
            "singular_values_all_top10": self.singular_values_all_[:10].tolist() if self.singular_values_all_ is not None else [],
            "explained_inertia": float(self.explained_inertia_ or 0.0),
            "max_abs_training_coordinate": float(np.max(np.abs(coords))) if len(coords) else 0.0,
            "training_coordinate_mean": coords.mean(axis=0).tolist(),
            "training_coordinate_std_ddof0": coords.std(axis=0, ddof=0).tolist(),
            "residual_relative_reconstruction_error": relative_error,
            "maximum_coordinate_magnitude": float(np.max(np.abs(coords))) if len(coords) else 0.0,
            "degenerate_dimension_count": int(np.sum(self.singular_values_ <= 1e-12)),
            "positive_mass_category_count": int(len(self.category_columns_ or ())),
            "zero_mass_categories_excluded": True,
        }

    def _training_coords(self) -> np.ndarray:
        return getattr(self, "_train_coords", np.zeros((0, int(self.dimension))))

    def category_coordinates(self) -> np.ndarray:
        self._check()
        # Standard category coordinates for potential fold alignment diagnostics.
        return self.right_vectors_ * self.singular_values_[None, :]

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return stable_json_state({
            "dimension": int(self.dimension),
            "support_min": int(self.support_min),
            "encoder": self.encoder_.state_dict(),
            "category_columns": self.category_columns_,
            "column_masses": self.column_masses_,
            "right_vectors": self.right_vectors_,
            "singular_values": self.singular_values_,
            "singular_values_all": self.singular_values_all_,
            "explained_inertia": self.explained_inertia_,
            "effective_rank": self.effective_rank_,
            "field_count": self.field_count_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "MultipleCorrespondenceAnalysis":
        obj = cls(
            dimension=int(state["dimension"]),
            support_min=int(state["support_min"]),
            encoder_=RareCategoricalEncoder.from_state(state["encoder"]),
            category_columns_=list(state["category_columns"]),
            column_masses_=np.asarray(state["column_masses"], dtype=float),
            right_vectors_=np.asarray(state["right_vectors"], dtype=float),
            singular_values_=np.asarray(state["singular_values"], dtype=float),
            singular_values_all_=np.asarray(state["singular_values_all"], dtype=float),
            explained_inertia_=float(state["explained_inertia"]),
            effective_rank_=int(state["effective_rank"]),
            field_count_=int(state["field_count"]),
            fitted_=True,
        )
        return obj

    def release(self) -> None:
        self.encoder_ = None
        self.category_columns_ = None
        self.column_masses_ = None
        self.right_vectors_ = None
        self.singular_values_ = None
        self.singular_values_all_ = None
        self.explained_inertia_ = None
        self.effective_rank_ = None
        self.field_count_ = None
        self._train_coords = None
        self.fitted_ = False
