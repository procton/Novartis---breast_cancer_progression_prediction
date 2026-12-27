"""Nested inner A/B cross-fitting and deterministic A+B offset construction for M21.2."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.crossfit import _fingerprint_xgb_model, validate_inner_assignment
from novartis_pfs.m19.features import make_compact_preprocessor, slice_by_ids
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard

from .config import (
    M19_CONFIG_SHA256,
    M19_EXPECTED_FINGERPRINT,
    M19_INNER_ROOT,
    compact_canonical_json,
    sha256_text,
)


class M21_2CrossfitError(RuntimeError):
    """Invalid inner A/B cross-fit, coverage, isolation or historical parity."""


def inner_folds_for_key(context: Any, key: tuple[int, int]) -> list[dict[str, Any]]:
    """Return accepted M3 inner-fold training/validation IDs for one outer fold."""
    for repeat in context.bundle.repeats:
        if int(repeat.repeat_seed) != int(key[0]):
            continue
        for fold in repeat.folds:
            if int(fold.outer_fold) != int(key[1]):
                continue
            if int(fold.outer_fold) == int(key[1]):
                out = []
                for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                    out.append({
                        "inner_fold": int(inner.inner_fold),
                        "train_ids": sorted(str(v) for v in inner.training_ids),
                        "val_ids": sorted(str(v) for v in inner.validation_ids),
                    })
                if len(out) != 3:
                    raise M21_2CrossfitError(f"Expected three accepted inner folds for {key}, got {len(out)}")
                return out
    raise M21_2CrossfitError(f"Outer fold missing from M3 bundle: {key}")


def _preprocessor_state_fingerprint(pre: Any) -> tuple[str, dict[str, Any]]:
    state: dict[str, Any] = {
        "feature_order": list(getattr(pre, "feature_order", ())),
        "feature_kinds": dict(getattr(pre, "feature_kinds", {})),
        "feature_blocks": dict(getattr(pre, "feature_blocks", {})),
        "encoded_feature_names": list(pre.encoded_feature_names),
        "raw_features_dropped": dict(getattr(pre, "_raw_dropped", {})),
        "encoded_columns_dropped": dict(getattr(pre, "_encoded_dropped", {})),
        "numeric_medians": {str(k): float(v) for k, v in getattr(pre, "_numeric_medians", {}).items()},
        "numeric_bounds": {str(k): [float(x) for x in v] for k, v in getattr(pre, "_numeric_bounds", {}).items()},
        "categorical_levels": {str(k): list(v) for k, v in getattr(pre, "_categorical_levels", {}).items()},
        "encoded_origin_raw": dict(getattr(pre, "_encoded_origin_raw", {})),
        "encoded_kind": dict(getattr(pre, "_encoded_kind", {})),
        "missing_indicator_by_feature": dict(getattr(pre, "_missing_indicator_by_feature", {})),
        "categorical_missing_level_by_feature": dict(getattr(pre, "_categorical_missing_level_by_feature", {})),
        "output_columns": list(getattr(pre, "_output_columns", [])),
    }
    means = getattr(pre, "_means", None)
    scales = getattr(pre, "_scales", None)
    if means is not None and hasattr(means, "to_dict"):
        state["means"] = {str(k): float(v) for k, v in means.to_dict().items()}
    if scales is not None and hasattr(scales, "to_dict"):
        state["scales"] = {str(k): float(v) for k, v in scales.to_dict().items()}
    return sha256_text(compact_canonical_json(state)), state


def _load_m19_inner_reference(repo_root: Path, key: tuple[int, int]) -> dict[str, Any]:
    path = Path(repo_root) / M19_INNER_ROOT / f"inner_crossfit_{key[0]}_{key[1]}.json"
    if not path.is_file():
        raise M21_2CrossfitError(f"M19 inner reference missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in data:
        raise M21_2CrossfitError(f"M19 inner reference missing checksum: {path.name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    compact = compact_canonical_json(base)
    pretty = json.dumps(base, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if data["checkpoint_sha256"] not in (sha256_text(compact), sha256_text(pretty)):
        raise M21_2CrossfitError(f"M19 inner reference checksum mismatch: {path.name}")
    expected = {
        "schema_version": "m19-inner-crossfit-v1",
        "experiment_fingerprint": M19_EXPECTED_FINGERPRINT,
        "config_sha256": M19_CONFIG_SHA256,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
    }
    for k, v in expected.items():
        if data.get(k) != v:
            raise M21_2CrossfitError(f"M19 inner reference identity mismatch {k}: {path.name}")
    if list(data.get("component_order", []))[:2] != ["component_a_aft_ecog", "component_b_xgbcox_ecog"]:
        raise M21_2CrossfitError("M19 inner reference component order lacks A/B")
    if int(data.get("inner_model_fit_count", -1)) != 9:
        raise M21_2CrossfitError("M19 inner reference model fit count mismatch")
    if data.get("checks", {}).get("all_checks_passed") is not True:
        raise M21_2CrossfitError("M19 inner reference checks not passed")
    return data


def compute_inner_ab_crossfit(
    *,
    context: Any,
    key: tuple[int, int],
    repo_root: str | Path,
) -> dict[str, Any]:
    """Independently compute inner-fold A/B offsets and verify exact M19 parity."""
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    outer_train_ids = [str(p) for p in meta["train_ids"]]
    outer_val_ids = [str(p) for p in meta["val_ids"]]
    inner_folds = inner_folds_for_key(context, key)
    split_fp = str(meta["expected"]["fingerprint"])
    if set(outer_train_ids) & set(outer_val_ids):
        raise M21_2CrossfitError("Outer training/validation overlap")
    if not set(outer_train_ids).isdisjoint(context.confirm_ids) or not set(outer_val_ids).isdisjoint(context.confirm_ids):
        raise M21_2CrossfitError("Confirmation IDs in outer fold")
    assignment = validate_inner_assignment(outer_train_ids, inner_folds)
    expected_outer_ids_sha = sha256_text("\n".join(outer_train_ids) + "\n")
    collected: dict[str, dict[str, float]] = {
        "component_a_aft_ecog": {}, "component_b_xgbcox_ecog": {}
    }
    inner_summaries: list[dict[str, Any]] = []
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        label = int(fold["inner_fold"])
        tr_ids = [str(p) for p in fold["train_ids"]]
        va_ids = [str(p) for p in fold["val_ids"]]
        if set(tr_ids) & set(va_ids):
            raise M21_2CrossfitError("Inner train/validation overlap")
        if not set(tr_ids).issubset(set(outer_train_ids)) or not set(va_ids).issubset(set(outer_train_ids)):
            raise M21_2CrossfitError("Inner fold escapes outer-training partition")
        guard = FoldIsolationGuard(
            tr_ids,
            protected_ids=context.confirm_ids + outer_val_ids + va_ids,
            stage=f"m21_2_inner_crossfit:{key[0]}:{key[1]}:{label}",
        )
        guard.assert_fit_ids(tr_ids)
        compact_train = slice_by_ids(context.compact_frames["clean"], tr_ids, context.dev_ids)
        compact_val = slice_by_ids(context.compact_frames["clean"], va_ids, context.dev_ids)
        pre = make_compact_preprocessor(context.compact_blocks)
        pre.fit(compact_train)
        pre_fp, pre_state = _preprocessor_state_fingerprint(pre)
        Xtr = pre.transform(compact_train).reset_index(drop=True)
        Xva = pre.transform(compact_val).reset_index(drop=True)
        if tuple(str(c) for c in Xtr.columns) != tuple(str(c) for c in Xva.columns):
            raise M21_2CrossfitError("Inner feature order mismatch")
        if not bool(np.isfinite(Xtr.to_numpy(dtype=float)).all()) or not bool(np.isfinite(Xva.to_numpy(dtype=float)).all()):
            raise M21_2CrossfitError("Non-finite inner A/B design")
        targets = SurvivalTargets(
            event=np.asarray([context.dev_target_lookup[p][0] for p in tr_ids], dtype=int),
            time=np.asarray([context.dev_target_lookup[p][1] for p in tr_ids], dtype=float),
        )
        model_a = fit_component_a(Xtr, targets, prefix=f"M21_2_INNER_{key[0]}_{key[1]}_{label}_A")
        model_b = fit_component_b(Xtr, targets, prefix=f"M21_2_INNER_{key[0]}_{key[1]}_{label}_B")
        train_a = np.asarray(model_a.predict(Xtr), dtype=float).reshape(-1)
        train_b = np.asarray(model_b.predict(Xtr), dtype=float).reshape(-1)
        ecdf_a = TrainingReferenceECDF.fit(train_a)
        ecdf_b = TrainingReferenceECDF.fit(train_b)
        if ecdf_a.reference_size != len(tr_ids) or ecdf_b.reference_size != len(tr_ids):
            raise M21_2CrossfitError("Inner ECDF reference size mismatch")
        raw_a = np.asarray(model_a.predict(Xva), dtype=float).reshape(-1)
        raw_b = np.asarray(model_b.predict(Xva), dtype=float).reshape(-1)
        a_val = np.asarray(ecdf_a.transform(raw_a), dtype=float)
        b_val = np.asarray(ecdf_b.transform(raw_b), dtype=float)
        if len(a_val) != len(va_ids) or len(b_val) != len(va_ids):
            raise M21_2CrossfitError("Inner validation prediction length mismatch")
        if not bool(np.isfinite(a_val).all()) or not bool(np.isfinite(b_val).all()):
            raise M21_2CrossfitError("Non-finite inner normalized offsets")
        if float(a_val.min()) < -1e-12 or float(a_val.max()) > 1.0 + 1e-12 or float(b_val.min()) < -1e-12 or float(b_val.max()) > 1.0 + 1e-12:
            raise M21_2CrossfitError("Inner normalized offsets outside [0,1]")
        for pid, av, bv in zip(va_ids, a_val, b_val):
            if pid in collected["component_a_aft_ecog"]:
                raise M21_2CrossfitError("Patient scored by multiple inner A models")
            collected["component_a_aft_ecog"][pid] = float(av)
            collected["component_b_xgbcox_ecog"][pid] = float(bv)
        inner_summaries.append({
            "inner_fold": label,
            "n_train": len(tr_ids),
            "n_validation": len(va_ids),
            "encoded_feature_count": int(Xtr.shape[1]),
            "feature_order_sha256": sha256_text("\n".join(str(c) for c in Xtr.columns) + "\n"),
            "preprocessor_state_fingerprint": pre_fp,
            "training_reference_sizes": {
                "component_a_aft_ecog": int(ecdf_a.reference_size),
                "component_b_xgbcox_ecog": int(ecdf_b.reference_size),
            },
            "component_model_fingerprints": {
                "component_a_aft_ecog": _fingerprint_xgb_model(model_a),
                "component_b_xgbcox_ecog": _fingerprint_xgb_model(model_b),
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
            },
            "inner_train_validation_disjoint": True,
            "inner_ids_subset_outer_training_only": True,
            "outer_validation_ids_excluded_from_inner_fit_and_validation": True,
            "normalization_reference_training_only": True,
        })
    n_outer = len(outer_train_ids)
    if set(collected["component_a_aft_ecog"]) != set(outer_train_ids) or len(collected["component_a_aft_ecog"]) != n_outer:
        raise M21_2CrossfitError("Incomplete inner cross-fit coverage for A")
    if set(collected["component_b_xgbcox_ecog"]) != set(outer_train_ids) or len(collected["component_b_xgbcox_ecog"]) != n_outer:
        raise M21_2CrossfitError("Incomplete inner cross-fit coverage for B")
    a = np.asarray([collected["component_a_aft_ecog"][p] for p in outer_train_ids], dtype=np.float64)
    b = np.asarray([collected["component_b_xgbcox_ecog"][p] for p in outer_train_ids], dtype=np.float64)
    o = a + b
    if not bool(np.isfinite(o).all()) or float(o.min()) < -1e-12 or float(o.max()) > 2.0 + 1e-12:
        raise M21_2CrossfitError("A+B offsets outside [0,2]")
    inner_group = np.asarray([assignment[p] for p in outer_train_ids], dtype=int)
    # Historical M19 inner reference exact verification (A/B only; component C never used).
    m19 = _load_m19_inner_reference(Path(repo_root), key)
    outer_ids_sha = sha256_text("\n".join(outer_train_ids) + "\n")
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
        "m19_inner_reference_checksum_valid": True,
    }
    m19_parity: dict[str, Any]
    if int(m19.get("outer_train_n", -1)) != n_outer or m19.get("outer_train_ids_sha256") != outer_ids_sha:
        raise M21_2CrossfitError("M19 inner reference outer-training membership/sha mismatch")
    m19_scores = np.asarray(m19["component_scores"], dtype=float)
    if m19_scores.shape[0] != n_outer or m19_scores.shape[1] < 2:
        raise M21_2CrossfitError("M19 inner component score shape mismatch")
    m19_a = m19_scores[:, 0]
    m19_b = m19_scores[:, 1]
    a_diff = float(np.max(np.abs(a - m19_a)))
    b_diff = float(np.max(np.abs(b - m19_b)))
    m19_groups = np.asarray(m19["inner_group_values"], dtype=int)
    group_match = bool(np.array_equal(inner_group, m19_groups))
    # Compare per-inner-fold model fingerprints and assignment.
    m19_assignment_sha = m19.get("inner_fold_assignment_sha256")
    our_assignment_sha = sha256_text(compact_canonical_json([[pid, int(assignment[pid])] for pid in outer_train_ids]))
    assignment_sha_match = m19_assignment_sha == our_assignment_sha
    m19_summaries = {int(x["inner_fold"]): x for x in m19["inner_fold_summaries"]}
    model_fp_checks = {"component_a_aft_ecog": True, "component_b_xgbcox_ecog": True}
    encoded_count_checks = True
    for rec in inner_summaries:
        label = int(rec["inner_fold"])
        if label not in m19_summaries:
            raise M21_2CrossfitError("M19 inner summary fold missing")
        hist = m19_summaries[label]
        for comp in ("component_a_aft_ecog", "component_b_xgbcox_ecog"):
            if hist["component_model_fingerprints"].get(comp) != rec["component_model_fingerprints"][comp]:
                model_fp_checks[comp] = False
        if int(hist.get("encoded_feature_counts", {}).get("compact_a_b", -1)) != int(rec["encoded_feature_count"]):
            encoded_count_checks = False
    m19_parity = {
        "available": True,
        "path": f"{M19_INNER_ROOT}/inner_crossfit_{key[0]}_{key[1]}.json",
        "checkpoint_sha256": m19["checkpoint_sha256"],
        "outer_train_ids_sha256_match": True,
        "inner_group_values_match": group_match,
        "inner_fold_assignment_sha256_match": assignment_sha_match,
        "component_a_normalized_max_abs_diff_vs_m19": a_diff,
        "component_b_normalized_max_abs_diff_vs_m19": b_diff,
        "normalized_parity_tolerance": 1e-12,
        "component_model_fingerprint_match_by_component": model_fp_checks,
        "encoded_feature_count_match_all_inner_folds": encoded_count_checks,
        "component_c_used_as_offset": False,
        "all_checks_passed": bool(
            group_match and assignment_sha_match and a_diff <= 1e-12 and b_diff <= 1e-12
            and all(model_fp_checks.values()) and encoded_count_checks
        ),
    }
    if not m19_parity["all_checks_passed"]:
        raise M21_2CrossfitError(f"M19 inner A/B parity failed at {key}: {m19_parity}")
    checks["m19_ab_exact_parity_verified"] = True
    checks["all_checks_passed"] = bool(all(checks.values()))
    a_fp = hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()
    b_fp = hashlib.sha256(np.ascontiguousarray(b, dtype=np.float64).tobytes()).hexdigest()
    o_fp = hashlib.sha256(np.ascontiguousarray(o, dtype=np.float64).tobytes()).hexdigest()
    return {
        "outer_train_n": n_outer,
        "outer_train_ids_sha256": outer_ids_sha,
        "outer_train_membership_sha256": outer_ids_sha,
        "inner_group_values": inner_group.tolist(),
        "inner_fold_assignment_sha256": our_assignment_sha,
        "offset_a": a.tolist(),
        "offset_b": b.tolist(),
        "offset_o": o.tolist(),
        "offset_fingerprints": {
            "a_sha256": a_fp, "b_sha256": b_fp, "o_sha256": o_fp,
            "definition": "raw float64 little-endian contiguous arrays aligned to outer_train_ids sorted order",
        },
        "offset_distribution": {
            "a": {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "sd_ddof0": float(a.std(ddof=0))},
            "b": {"min": float(b.min()), "max": float(b.max()), "mean": float(b.mean()), "sd_ddof0": float(b.std(ddof=0))},
            "o": {"min": float(o.min()), "max": float(o.max()), "mean": float(o.mean()), "sd_ddof0": float(o.std(ddof=0))},
        },
        "inner_fold_summaries": inner_summaries,
        "m19_inner_reference_parity": m19_parity,
        "checks": checks,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def ensure_inner_ab_crossfit(
    *,
    context: Any,
    key: tuple[int, int],
    store: Any,
    repo_root: str | Path,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_inner(key, split_fp)
    if cached is not None:
        if cached.get("checks", {}).get("all_checks_passed") is not True:
            raise M21_2CrossfitError(f"Cached inner cross-fit checks failed: {key}")
        return cached
    payload = compute_inner_ab_crossfit(context=context, key=key, repo_root=repo_root)
    return store.save_inner(key, split_fp, payload)
