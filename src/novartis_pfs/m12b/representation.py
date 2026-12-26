"""Fold-local CPU low-rank masked-feature representation for M12B method D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

M12B_REPRESENTATION_VERSION = "m12b-masked-lowrank-v1"


class M12BRepresentationError(RuntimeError):
    """Invalid representation dimensions, inputs or transform outputs."""


@dataclass
class LowRankMaskedRepresentation:
    """Fold-local median-imputed standardized low-rank reconstruction representation.

    Fit strictly on real outer-training covariates without outcomes. Categorical
    columns remain in the original downstream feature matrix; the latent
    representation is derived from numeric columns only. Reconstructed feature
    values are never inserted into the raw clinical feature matrix.
    """

    rank: int
    numeric_columns: tuple[str, ...]
    medians_: dict[str, float]
    means_: dict[str, float]
    scales_: dict[str, float]
    components_: np.ndarray  # rank x n_numeric
    singular_values_: np.ndarray
    variance_explained_fraction_: float
    fit_diagnostics_: dict[str, Any]

    @classmethod
    def fit(
        cls,
        X_train: pd.DataFrame,
        *,
        rank: int,
        numeric_columns: Sequence[str],
    ) -> "LowRankMaskedRepresentation":
        if int(rank) <= 0:
            raise M12BRepresentationError("Low-rank representation rank must be positive")
        cols = [str(c) for c in numeric_columns]
        if not cols:
            raise M12BRepresentationError("Low-rank representation requires numeric columns")
        frame = X_train.loc[:, cols]
        num = frame.apply(pd.to_numeric, errors="coerce")
        medians = num.median(axis=0, skipna=True).fillna(0.0)
        imputed = num.fillna(medians)
        means = imputed.mean(axis=0)
        scales = imputed.std(axis=0, ddof=0).replace(0.0, 1.0)
        scales = scales.where(scales > 1e-12, 1.0)
        Z = ((imputed - means) / scales).to_numpy(dtype=float)
        if not bool(np.isfinite(Z).all()):
            raise M12BRepresentationError("Non-finite standardized training matrix in representation fit")
        # Deterministic truncated SVD; rank capped by dimensions.
        u, s, vt = np.linalg.svd(Z, full_matrices=False)
        r = min(int(rank), len(s))
        components = vt[:r].copy()
        # Deterministic sign convention for row-order/repeated-fit invariance.
        for row_idx in range(components.shape[0]):
            pivot = int(np.argmax(np.abs(components[row_idx])))
            if components[row_idx, pivot] < 0:
                components[row_idx] *= -1.0
        singular = s[:r].copy()
        total_var = float(np.sum(s ** 2))
        explained = float(np.sum(singular ** 2) / total_var) if total_var > 0 else 0.0
        recon = (u[:, :r] * singular) @ components
        rmse = float(np.sqrt(np.mean((Z - recon) ** 2)))
        fit_diag = {
            "rank_requested": int(rank),
            "rank_effective": int(r),
            "n_numeric_columns": len(cols),
            "n_train_rows": int(len(frame)),
            "training_variance_explained_fraction": explained,
            "training_reconstruction_rmse_standardized": rmse,
            "top_singular_values": [float(x) for x in singular],
            "outcomes_used_in_fit": False,
            "categorical_columns_preserved_unmodified_in_original_matrix": True,
            "reconstructed_values_not_inserted_as_observed_clinical_measurements": True,
            "version": M12B_REPRESENTATION_VERSION,
        }
        return cls(
            rank=int(rank),
            numeric_columns=tuple(cols),
            medians_={str(k): float(v) for k, v in medians.items()},
            means_={str(k): float(v) for k, v in means.items()},
            scales_={str(k): float(v) for k, v in scales.items()},
            components_=components,
            singular_values_=singular,
            variance_explained_fraction_=explained,
            fit_diagnostics_=fit_diag,
        )

    def transform(self, X: pd.DataFrame, *, include_original: bool = True) -> pd.DataFrame:
        if list(X.columns)[: len(self.medians_)] != list(self.medians_) and not set(self.medians_).issubset(set(X.columns)):
            missing = [c for c in self.medians_ if c not in X.columns]
            if missing:
                raise M12BRepresentationError(f"Representation transform missing columns: {missing[:5]}")
        num = X.loc[:, list(self.medians_)].apply(pd.to_numeric, errors="coerce")
        med = pd.Series(self.medians_)
        imputed = num.fillna(med)
        means = pd.Series(self.means_)
        scales = pd.Series(self.scales_)
        Z = ((imputed - means) / scales).to_numpy(dtype=float)
        if not bool(np.isfinite(Z).all()):
            raise M12BRepresentationError("Non-finite transform matrix in representation")
        latent = Z @ self.components_.T
        latent_df = pd.DataFrame(
            latent,
            columns=[f"m12b_latent_{i + 1}" for i in range(latent.shape[1])],
            index=X.index,
        )
        if not include_original:
            return latent_df
        base = X.reset_index(drop=True).copy(deep=True)
        return pd.concat([base, latent_df.reset_index(drop=True)], axis=1)
