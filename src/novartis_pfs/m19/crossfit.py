"""Nested inner-fold cross-fitting for M19B residual base-risk offsets.

For every frozen M3 outer fold, all three accepted K03 components are refit
independently on each of the three accepted inner-training partitions using
strictly inner-training-only preprocessing and training-reference ECDF
normalization, then used to score the corresponding inner-validation
partition. Exactly one cross-fitted component score vector exists for every
outer-training patient. Outer-validation/confirmation outcomes and features
never enter inner fits or normalization.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.m14b.k03 import (
    fit_component_a,
    fit_component_b,
    fit_component_c_linear,
)
from novartis_pfs.m19.objectives import ResidualObjectiveData  # noqa: F401  (typing re-export)
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard

from .config import K03_COMPONENTS, compact_canonical_json, sha256_text
from .features import (
    M19FeatureError,
    make_compact_preprocessor,
    make_transfer_preprocessor,
    slice_by_ids,
)

K03_COMPONENT_ORDER = K03_COMPONENTS
M15_REFERENCE_ARTIFACT_ROOT = "artifacts/m15/m15-fc43c2cc4171c30a"
M15_REFERENCE_FINGERPRINT = "fc43c2cc4171c30a20c75b168bd1ba3e7a5e5fddc757581792bb1a9569fc3fba"
M15_INNER_SCHEMA = "m15-inner-crossfit-v1"


class M19CrossfitError(RuntimeError):
    """Nested cross-fitting integrity failure."""


def validate_inner_assignment(
    outer_train_ids: Sequence[str],
    inner_folds: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Validate exact disjoint one-to-one nested inner-fold coverage."""
    outer = [str(p) for p in outer_train_ids]
    if len(set(outer)) != len(outer):
        raise M19CrossfitError("Duplicate outer-training IDs")
    outer_set = set(outer)
    if len(inner_folds) != 3:
        raise M19CrossfitError("Exactly three accepted inner folds are required")
    labels = sorted(int(f["inner_fold"]) for f in inner_folds)
    if labels != [0, 1, 2]:
        raise M19CrossfitError(f"Unexpected inner fold labels: {labels}")
    assignment: dict[str, int] = {}
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        lab = int(fold["inner_fold"])
        tr = [str(p) for p in fold["train_ids"]]
        va = [str(p) for p in fold["val_ids"]]
        if set(tr) & set(va):
            raise M19CrossfitError(f"Inner fold {lab} train/validation overlap")
        if not set(tr).issubset(outer_set) or not set(va).issubset(outer_set):
            raise M19CrossfitError(f"Inner fold {lab} escapes outer-training partition")
        if len(set(va)) != len(va):
            raise M19CrossfitError(f"Inner fold {lab} duplicate validation IDs")
        for pid in va:
            if pid in assignment:
                raise M19CrossfitError(f"Outer-training patient assigned to multiple inner validation folds: {lab}")
            assignment[pid] = lab
    if set(assignment) != outer_set or len(assignment) != len(outer):
        missing = len(outer_set - set(assignment))
        raise M19CrossfitError(f"Inner cross-fit coverage mismatch; missing={missing}")
    return assignment


def run_inner_crossfit_with_fitter(
    *,
    outer_train_ids: Sequence[str],
    inner_folds: Sequence[Mapping[str, Any]],
    fitter: Callable[[list[str], list[str], int], Mapping[str, Sequence[float]]],
    component_names: Sequence[str] = K03_COMPONENT_ORDER,
) -> dict[str, Any]:
    """Generic nested cross-fit executor used by tests and verification.

    The fitter receives (inner_train_ids, inner_validation_ids, inner_fold) and
    returns normalized scores per component aligned to validation IDs. The
    fitter never receives outer-validation IDs or targets.
    """
    outer = [str(p) for p in outer_train_ids]
    assignment = validate_inner_assignment(outer, inner_folds)
    components = [str(c) for c in component_names]
    collected: dict[str, dict[str, float]] = {c: {} for c in components}
    calls: list[dict[str, Any]] = []
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        tr = [str(p) for p in fold["train_ids"]]
        va = [str(p) for p in fold["val_ids"]]
        label = int(fold["inner_fold"])
        if set(tr) & set(va):
            raise M19CrossfitError("Fitter train/validation overlap")
        out = fitter(tr, va, label)
        calls.append({"inner_fold": label, "n_train": len(tr), "n_validation": len(va)})
        for comp in components:
            if comp not in out:
                raise M19CrossfitError(f"Fitter did not return component {comp}")
            arr = np.asarray(out[comp], dtype=float).reshape(-1)
            if len(arr) != len(va) or not bool(np.isfinite(arr).all()):
                raise M19CrossfitError(f"Invalid fitter scores for component {comp} fold {label}")
            if float(arr.min()) < -1e-12 or float(arr.max()) > 1.0 + 1e-12:
                raise M19CrossfitError(f"Fitter scores outside [0,1] component {comp} fold {label}")
            for pid, value in zip(va, arr):
                if pid in collected[comp]:
                    raise M19CrossfitError("Duplicate patient score assignment")
                collected[comp][pid] = float(value)
    for comp in components:
        if set(collected[comp]) != set(outer) or len(collected[comp]) != len(outer):
            raise M19CrossfitError(f"Incomplete cross-fitted coverage for {comp}")
    matrix = np.empty((len(outer), len(components)), dtype=float)
    for i, pid in enumerate(outer):
        for j, comp in enumerate(components):
            matrix[i, j] = collected[comp][pid]
    return {
        "outer_train_ids": outer,
        "components": components,
        "component_matrix": matrix,
        "inner_validation_fold_by_id": assignment,
        "fitter_calls": calls,
        "fit_count": len(calls),
    }


def _fingerprint_xgb_model(model: Any) -> str:
    raw = model.booster.save_raw(raw_format="json")
    return hashlib.sha256(bytes(raw)).hexdigest()


def _fingerprint_linear_model(model: Any) -> str:
    vals = {str(k): float(v) for k, v in model.coef_.items()}
    return sha256_text(compact_canonical_json(vals))


def _load_m15_inner_reference(
    repo_root: Path, key: tuple[int, int], split_fp: str
) -> dict[str, Any] | None:
    path = repo_root / M15_REFERENCE_ARTIFACT_ROOT / f"inner_crossfit_{key[0]}_{key[1]}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in data:
        raise M19CrossfitError(f"M15 inner cross-fit checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    compact = compact_canonical_json(base)
    pretty = json.dumps(base, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if data["checkpoint_sha256"] not in (sha256_text(compact), sha256_text(pretty)):
        raise M19CrossfitError(f"M15 inner cross-fit checkpoint checksum mismatch: {path.name}")
    expected = {
        "schema_version": M15_INNER_SCHEMA,
        "experiment_fingerprint": M15_REFERENCE_FINGERPRINT,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": split_fp,
    }
    for k, v in expected.items():
        if data.get(k) != v:
            raise M19CrossfitError(f"M15 inner cross-fit identity mismatch {k}: {path.name}")
    if list(data.get("component_order", [])) != list(K03_COMPONENTS):
        raise M19CrossfitError("M15 inner cross-fit component order mismatch")
    if int(data.get("inner_model_fit_count", -1)) != 9:
        raise M19CrossfitError("M15 inner cross-fit model fit count mismatch")
    checks = data.get("checks", {})
    if checks.get("exactly_three_inner_folds") is not True or checks.get(
        "outer_training_patient_exactly_one_crossfit_vector"
    ) is not True:
        raise M19CrossfitError("M15 inner cross-fit recorded checks invalid")
    return {
        "path": str(path.relative_to(repo_root)),
        "outer_train_ids": [str(p) for p in data["outer_train_ids"]],
        "component_matrix": np.asarray(data["clean_component_scores"], dtype=float),
        "checkpoint_sha256": data["checkpoint_sha256"],
    }


def _distribution_alignment(
    component_scores: np.ndarray,
    inner_group_for_row: np.ndarray,
    components: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for j, comp in enumerate(components):
        vals = np.asarray(component_scores[:, j], dtype=float)
        per_inner: list[dict[str, Any]] = []
        for g in (0, 1, 2):
            idx = inner_group_for_row == g
            sub = vals[idx]
            per_inner.append(
                {
                    "inner_fold": int(g),
                    "n": int(len(sub)),
                    "mean": float(np.mean(sub)) if len(sub) else None,
                    "sd_ddof0": float(np.std(sub, ddof=0)) if len(sub) else None,
                    "min": float(np.min(sub)) if len(sub) else None,
                    "max": float(np.max(sub)) if len(sub) else None,
                    "q10": float(np.quantile(sub, 0.10)) if len(sub) else None,
                    "median": float(np.median(sub)) if len(sub) else None,
                    "q90": float(np.quantile(sub, 0.90)) if len(sub) else None,
                }
            )
        means = [row["mean"] for row in per_inner if row["mean"] is not None]
        out[comp] = {
            "overall_mean": float(np.mean(vals)),
            "overall_sd_ddof0": float(np.std(vals, ddof=0)),
            "overall_min": float(np.min(vals)),
            "overall_max": float(np.max(vals)),
            "per_inner_validation_fold": per_inner,
            "inner_fold_mean_range": float(max(means) - min(means)) if means else None,
            "inner_fold_mean_max_abs_deviation_from_overall": (
                float(max(abs(m - float(np.mean(vals))) for m in means)) if means else None
            ),
        }
    risk = vals_mean = np.mean(component_scores, axis=1)
    out["k03_crossfitted_risk"] = {
        "mean": float(np.mean(vals_mean)),
        "sd_ddof0": float(np.std(vals_mean, ddof=0)),
        "min": float(np.min(vals_mean)),
        "max": float(np.max(vals_mean)),
        "unique_count": int(len(np.unique(vals_mean))),
    }
    return out


def ensure_inner_crossfit(context: Any, store: Any, key: tuple[int, int]) -> dict[str, Any]:
    """Compute or load checksum-verified nested inner cross-fit for one outer fold."""
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_inner(key, split_fp)
    if cached is not None:
        if cached.get("checks", {}).get("all_checks_passed") is not True:
            raise M19CrossfitError(f"Cached M19 inner cross-fit checks failed: {key}")
        return cached
    t0 = time.perf_counter()
    outer_train_ids = [str(p) for p in meta["train_ids"]]
    outer_val_ids = [str(p) for p in meta["val_ids"]]
    inner_folds = list(meta["inner_folds"])
    assignment = validate_inner_assignment(outer_train_ids, inner_folds)
    if set(outer_train_ids) & set(outer_val_ids):
        raise M19CrossfitError("Outer training/validation overlap")
    collected: dict[str, dict[str, float]] = {c: {} for c in K03_COMPONENT_ORDER}
    inner_summaries: list[dict[str, Any]] = []
    component_models: list[dict[str, Any]] = []
    predicted_by: dict[str, int] = {}
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        label = int(fold["inner_fold"])
        tr_ids = [str(p) for p in fold["train_ids"]]
        va_ids = [str(p) for p in fold["val_ids"]]
        guard = FoldIsolationGuard(
            tr_ids,
            protected_ids=context.confirm_ids + outer_val_ids + va_ids,
            stage=f"m19_inner_crossfit:{key[0]}:{key[1]}:{label}",
        )
        guard.assert_fit_ids(tr_ids)
        compact_train = slice_by_ids(context.compact_frames["clean"], tr_ids, context.dev_ids)
        transfer_train = slice_by_ids(context.transfer_frames["clean"], tr_ids, context.dev_ids)
        compact_val = slice_by_ids(context.compact_frames["clean"], va_ids, context.dev_ids)
        transfer_val = slice_by_ids(context.transfer_frames["clean"], va_ids, context.dev_ids)

        targets = SurvivalTargets(
            event=np.asarray([context.dev_target_lookup[p][0] for p in tr_ids], dtype=int),
            time=np.asarray([context.dev_target_lookup[p][1] for p in tr_ids], dtype=float),
        )
        # Component A/B on accepted compact representation.
        pre_ab = make_compact_preprocessor(context.compact_blocks)
        pre_ab.fit(compact_train)
        Xtr_ab = pre_ab.transform(compact_train).reset_index(drop=True)
        Xva_ab = pre_ab.transform(compact_val).reset_index(drop=True)
        model_a = fit_component_a(Xtr_ab, targets, prefix=f"M19_INNER_{key[0]}_{key[1]}_{label}_A")
        train_a = np.asarray(model_a.predict(Xtr_ab), dtype=float).reshape(-1)
        ecdf_a = TrainingReferenceECDF.fit(train_a)
        if ecdf_a.reference_size != len(tr_ids):
            raise M19CrossfitError("Component A inner ECDF reference size mismatch")
        model_b = fit_component_b(Xtr_ab, targets, prefix=f"M19_INNER_{key[0]}_{key[1]}_{label}_B")
        train_b = np.asarray(model_b.predict(Xtr_ab), dtype=float).reshape(-1)
        ecdf_b = TrainingReferenceECDF.fit(train_b)
        if ecdf_b.reference_size != len(tr_ids):
            raise M19CrossfitError("Component B inner ECDF reference size mismatch")
        # Component C on accepted transfer representation.
        pre_c = make_transfer_preprocessor(list(transfer_train.columns), context.transfer_blocks)
        pre_c.fit(transfer_train)
        Xtr_c = pre_c.transform(transfer_train).reset_index(drop=True)
        Xva_c = pre_c.transform(transfer_val).reset_index(drop=True)
        model_c = fit_component_c_linear(
            Xtr_c, targets, prefix=f"M19_INNER_{key[0]}_{key[1]}_{label}_C"
        )
        train_c = np.asarray(model_c.predict(Xtr_c), dtype=float).reshape(-1)
        ecdf_c = TrainingReferenceECDF.fit(train_c)
        if ecdf_c.reference_size != len(tr_ids):
            raise M19CrossfitError("Component C inner ECDF reference size mismatch")

        raw_val = {
            "component_a_aft_ecog": np.asarray(model_a.predict(Xva_ab), dtype=float).reshape(-1),
            "component_b_xgbcox_ecog": np.asarray(model_b.predict(Xva_ab), dtype=float).reshape(-1),
            "component_c_rank_transfer": np.asarray(model_c.predict(Xva_c), dtype=float).reshape(-1),
        }
        normalizers = {
            "component_a_aft_ecog": ecdf_a,
            "component_b_xgbcox_ecog": ecdf_b,
            "component_c_rank_transfer": ecdf_c,
        }
        for pid in va_ids:
            if pid in predicted_by:
                raise M19CrossfitError("Patient scored by multiple inner models")
            predicted_by[pid] = label
        for comp in K03_COMPONENT_ORDER:
            norm = np.asarray(normalizers[comp].transform(raw_val[comp]), dtype=float)
            if len(norm) != len(va_ids) or not bool(np.isfinite(norm).all()):
                raise M19CrossfitError(f"Invalid inner normalized score {comp}:{key}:{label}")
            if float(norm.min()) < -1e-12 or float(norm.max()) > 1.0 + 1e-12:
                raise M19CrossfitError(f"Inner normalized score outside [0,1] {comp}:{key}:{label}")
            for pid, value in zip(va_ids, norm):
                if pid in collected[comp]:
                    raise M19CrossfitError("Duplicate patient inner score")
                collected[comp][pid] = float(value)
        inner_summaries.append(
            {
                "inner_fold": label,
                "n_train": len(tr_ids),
                "n_validation": len(va_ids),
                "training_reference_sizes": {
                    "component_a_aft_ecog": ecdf_a.reference_size,
                    "component_b_xgbcox_ecog": ecdf_b.reference_size,
                    "component_c_rank_transfer": ecdf_c.reference_size,
                },
                "encoded_feature_counts": {
                    "compact_a_b": int(Xtr_ab.shape[1]),
                    "transfer_c": int(Xtr_c.shape[1]),
                },
                "model_diagnostics": {
                    "component_a_aft_ecog": {
                        "objective": model_a.diagnostics.get("objective"),
                        "convergence_status": model_a.diagnostics.get("convergence_status"),
                        "num_boost_round": model_a.diagnostics.get("num_boost_round"),
                        "n_rows": int(model_a.diagnostics.get("n_rows", len(tr_ids))),
                    },
                    "component_b_xgbcox_ecog": {
                        "objective": model_b.diagnostics.get("objective"),
                        "convergence_status": model_b.diagnostics.get("convergence_status"),
                        "num_boost_round": model_b.diagnostics.get("num_boost_round"),
                        "n_rows": int(model_b.diagnostics.get("n_rows", len(tr_ids))),
                    },
                    "component_c_rank_transfer": {
                        "objective": model_c.diagnostics.get("objective"),
                        "convergence_status": model_c.diagnostics.get("convergence_status"),
                        "iterations": model_c.diagnostics.get("iterations"),
                        "n_pairs": model_c.diagnostics.get("n_pairs"),
                        "n_rows": int(model_c.diagnostics.get("n_rows", len(tr_ids))),
                    },
                },
                "inner_train_validation_disjoint": True,
                "inner_ids_subset_outer_training_only": True,
                "outer_validation_ids_excluded_from_fit": True,
                "normalization_reference_training_only": True,
                "component_model_fingerprints": {
                    "component_a_aft_ecog": _fingerprint_xgb_model(model_a),
                    "component_b_xgbcox_ecog": _fingerprint_xgb_model(model_b),
                    "component_c_rank_transfer": _fingerprint_linear_model(model_c),
                },
            }
        )
        component_models.append(
            {
                "inner_fold": label,
                "compact_encoded": int(Xtr_ab.shape[1]),
                "transfer_encoded": int(Xtr_c.shape[1]),
            }
        )

    if set(predicted_by) != set(outer_train_ids) or len(predicted_by) != len(outer_train_ids):
        raise M19CrossfitError("Inner cross-fit does not assign each outer-training patient exactly once")
    matrix = np.empty((len(outer_train_ids), 3), dtype=float)
    for i, pid in enumerate(outer_train_ids):
        for j, comp in enumerate(K03_COMPONENT_ORDER):
            if pid not in collected[comp]:
                raise M19CrossfitError("Missing cross-fitted score")
            matrix[i, j] = collected[comp][pid]
    if not bool(np.isfinite(matrix).all()) or float(matrix.min()) < -1e-12 or float(matrix.max()) > 1.0 + 1e-12:
        raise M19CrossfitError("Invalid cross-fitted component matrix")
    inner_group = np.asarray([assignment[pid] for pid in outer_train_ids], dtype=int)
    alignment = _distribution_alignment(matrix, inner_group, K03_COMPONENT_ORDER)

    # Verify stored M15 nested cross-fit evidence for repeat-2027 folds when available.
    m15_parity: dict[str, Any] = {"available": False}
    if int(key[0]) == 2027:
        ref = _load_m15_inner_reference(context.repo_root, key, split_fp)
        if ref is not None:
            if set(ref["outer_train_ids"]) != set(outer_train_ids):
                raise M19CrossfitError("M15 inner cross-fit outer training IDs mismatch")
            ref_index = {pid: i for i, pid in enumerate(ref["outer_train_ids"])}
            ref_mat = np.asarray(ref["component_matrix"], dtype=float)
            ours = np.asarray(
                [matrix[i] for i in range(len(outer_train_ids))], dtype=float
            )
            # Align both matrices to sorted outer_train_ids ordering.
            order_ref = np.asarray([ref_index[pid] for pid in outer_train_ids], dtype=int)
            ref_aligned = ref_mat[order_ref]
            max_diff = float(np.max(np.abs(ours - ref_aligned)))
            if ref_mat.shape != matrix.shape or max_diff > 1e-9:
                raise M19CrossfitError(f"M15 inner cross-fit parity failed {key}: max_diff={max_diff}")
            m15_parity = {
                "available": True,
                "path": ref["path"],
                "checkpoint_sha256": ref["checkpoint_sha256"],
                "component_matrix_max_abs_diff": max_diff,
                "parity_tolerance": 1e-9,
                "verified_exact": max_diff == 0.0,
                "all_checks_passed": max_diff <= 1e-9,
            }
    checks = {
        "exactly_three_inner_folds": len(inner_summaries) == 3,
        "outer_training_patient_exactly_one_crossfit_vector": True,
        "inner_train_validation_disjoint": True,
        "inner_folds_subset_outer_training_only": True,
        "outer_validation_ids_excluded_from_inner_fit_and_validation": True,
        "confirmation_ids_excluded": True,
        "normalized_scores_unit_interval_finite": True,
        "normalization_references_inner_training_only": True,
        "no_insample_base_predictions_as_offsets": True,
        "m15_repeat_2027_parity_verified": m15_parity.get("all_checks_passed") is True,
        "all_checks_passed": True,
    }
    if m15_parity.get("available") and m15_parity.get("all_checks_passed") is not True:
        checks["all_checks_passed"] = False
    payload = {
        "outer_train_n": len(outer_train_ids),
        "outer_train_ids_sha256": sha256_text("\n".join(outer_train_ids) + "\n"),
        "component_order": list(K03_COMPONENT_ORDER),
        "component_scores": matrix.tolist(),
        "k03_crossfit_risk": np.mean(matrix, axis=1).tolist(),
        "inner_fold_assignment_counts": {
            str(g): int(np.sum(inner_group == g)) for g in (0, 1, 2)
        },
        "inner_group_values": inner_group.tolist(),
        "inner_fold_assignment_sha256": sha256_text(
            compact_canonical_json(
                [[str(pid), int(assignment[str(pid)])] for pid in outer_train_ids]
            )
        ),
        "inner_fold_summaries": inner_summaries,
        "component_model_summary": component_models,
        "distribution_alignment": alignment,
        "m15_nested_crossfit_parity": m15_parity,
        "checks": checks,
        "inner_model_fit_count": 9,
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    saved = store.save_inner(key, split_fp, payload)
    return saved
