"""Matched-control projections for M21 categorical inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .common import M21RepresentationError, stable_json_state


@dataclass
class CenteredSVD4Projector:
    dimension: int = 4
    encoder_: Any | None = None
    columns_: list[str] | None = None
    mean_: np.ndarray | None = None
    components_: np.ndarray | None = None
    singular_values_: np.ndarray | None = None
    effective_rank_: int | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "CenteredSVD4Projector":
        from .categorical import RareCategoricalEncoder
        if self.fitted_:
            raise M21RepresentationError("CenteredSVD4Projector already fitted")
        if len(frame) == 0:
            raise M21RepresentationError("SVD4 requires non-empty training covariates")
        enc = RareCategoricalEncoder(support_min=20).fit(frame)
        design = enc.transform(frame)
        X = design.to_numpy(dtype=float)
        if not bool(np.isfinite(X).all()):
            raise M21RepresentationError("SVD4 design non-finite")
        mean = X.mean(axis=0)
        centered = X - mean[None, :]
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(int(self.dimension), vt.shape[0])
        comp = np.zeros((int(self.dimension), X.shape[1]), dtype=float)
        comp[:k, :] = vt[:k, :]
        # Deterministic sign: largest absolute loading positive.
        for j in range(int(self.dimension)):
            row = comp[j, :].copy()
            if float(np.max(np.abs(row))) <= 1e-14:
                comp[j, :] = 0.0
                continue
            idx = int(np.argmax(np.abs(row)))
            if row[idx] < 0.0:
                row = -row
            comp[j, :] = row
        self.encoder_ = enc
        self.columns_ = list(design.columns)
        self.mean_ = np.asarray(mean, dtype=float)
        self.components_ = comp
        self.singular_values_ = np.asarray(s[:k], dtype=float)
        self.effective_rank_ = int(np.sum(s > 1e-12 * max(1.0, float(s[0])))) if len(s) else 0
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.encoder_ is None or self.components_ is None or self.mean_ is None or self.columns_ is None:
            raise M21RepresentationError("SVD4 projector not fitted")

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        design, rdiag = self.encoder_.transform_with_diagnostics(frame)
        design = design.loc[:, list(self.columns_)]
        X = design.to_numpy(dtype=float)
        scores = (X - self.mean_[None, :]) @ self.components_.T
        if not bool(np.isfinite(scores).all()):
            raise M21RepresentationError("SVD4 projection non-finite")
        out = pd.DataFrame({f"m21_svd4::{j:02d}": scores[:, j] for j in range(scores.shape[1])})
        return out.reset_index(drop=True), {**rdiag, "singular_values": self.singular_values_.tolist() if self.singular_values_ is not None else [], "effective_rank": int(self.effective_rank_ or 0)}

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return stable_json_state({
            "dimension": int(self.dimension), "encoder": self.encoder_.state_dict(),
            "columns": self.columns_, "mean": self.mean_, "components": self.components_,
            "singular_values": self.singular_values_, "effective_rank": self.effective_rank_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "CenteredSVD4Projector":
        from .categorical import RareCategoricalEncoder
        return cls(
            dimension=int(state["dimension"]),
            encoder_=RareCategoricalEncoder.from_state(state["encoder"]),
            columns_=list(state["columns"]), mean_=np.asarray(state["mean"], dtype=float),
            components_=np.asarray(state["components"], dtype=float),
            singular_values_=np.asarray(state["singular_values"], dtype=float),
            effective_rank_=int(state["effective_rank"]), fitted_=True,
        )

    def release(self) -> None:
        self.encoder_ = None; self.columns_ = None; self.mean_ = None; self.components_ = None
        self.singular_values_ = None; self.effective_rank_ = None; self.fitted_ = False


@dataclass
class RandomProjection4:
    dimension: int = 4
    seed: int = 20261227
    encoder_: Any | None = None
    columns_: list[str] | None = None
    projection_: np.ndarray | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "RandomProjection4":
        from .categorical import RareCategoricalEncoder
        if self.fitted_:
            raise M21RepresentationError("RandomProjection4 already fitted")
        if len(frame) == 0:
            raise M21RepresentationError("Random projection requires non-empty training covariates")
        enc = RareCategoricalEncoder(support_min=20).fit(frame)
        design = enc.transform(frame)
        q = design.shape[1]
        rng = np.random.default_rng(int(self.seed))
        proj = rng.normal(0.0, 1.0 / np.sqrt(float(self.dimension)), size=(q, int(self.dimension)))
        if not bool(np.isfinite(proj).all()):
            raise M21RepresentationError("Random projection matrix non-finite")
        self.encoder_ = enc
        self.columns_ = list(design.columns)
        self.projection_ = np.asarray(proj, dtype=float)
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.encoder_ is None or self.projection_ is None or self.columns_ is None:
            raise M21RepresentationError("RandomProjection4 not fitted")

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        design, rdiag = self.encoder_.transform_with_diagnostics(frame)
        design = design.loc[:, list(self.columns_)]
        X = design.to_numpy(dtype=float)
        scores = X @ self.projection_
        if not bool(np.isfinite(scores).all()):
            raise M21RepresentationError("Random projection non-finite")
        out = pd.DataFrame({f"m21_random4::{j:02d}": scores[:, j] for j in range(scores.shape[1])})
        return out.reset_index(drop=True), {**rdiag, "projection_seed": int(self.seed)}

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return stable_json_state({
            "dimension": int(self.dimension), "seed": int(self.seed),
            "encoder": self.encoder_.state_dict(), "columns": self.columns_,
            "projection": self.projection_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "RandomProjection4":
        from .categorical import RareCategoricalEncoder
        return cls(
            dimension=int(state["dimension"]), seed=int(state["seed"]),
            encoder_=RareCategoricalEncoder.from_state(state["encoder"]),
            columns_=list(state["columns"]), projection_=np.asarray(state["projection"], dtype=float),
            fitted_=True,
        )

    def release(self) -> None:
        self.encoder_ = None; self.columns_ = None; self.projection_ = None; self.fitted_ = False
