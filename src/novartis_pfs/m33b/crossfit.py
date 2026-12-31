"""K06 outer prediction recovery and strict K06 inner cross-fitting for M33B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m29.config import T02_ID
from novartis_pfs.m30.references import _build_k06_frames
from novartis_pfs.deployment.k06_pipeline import (
    fit_k06_frames,
    load_k06_config,
    predict_k06_from_frames,
)
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m24b.config import HELDOUT_SHIFT_SCENARIOS, M21_REPRESENTATION_STRESSES, TOXICITY_SPECIFIC_SCENARIOS
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import SHORTLIST_FEATURES, compact_canonical_json, sha256_text


class M33BCrossfitError(RuntimeError):
    """Invalid K06 reference, inner cross-fit isolation or inner OOF prediction."""


def array_fingerprint(values: Any) -> str:
    import hashlib
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if not bool(np.isfinite(arr).all()):
        raise M33BCrossfitError("Cannot fingerprint non-finite array")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def fold_score(events: Sequence[int], times: Sequence[float], pred: np.ndarray) -> dict[str, Any]:
    sc = fold_registry_concordance(np.asarray(times, dtype=float), np.asarray(pred, dtype=float), np.asarray(events, dtype=int))
    return {
        "c_index": float(sc.c_index),
        "n_patients": int(sc.n),
        "events": int(sc.events),
        "censored": int(sc.censored),
        "comparable_pairs": int(sc.comparable_pairs),
    }


def _load_m29_1_checkpoint(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise M33BCrossfitError(f"Required M29.1 checkpoint missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
        raise M33BCrossfitError(f"M29.1 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
    actual = sha256_text(compact_canonical_json(base))
    if actual != payload["checkpoint_sha256"]:
        raise M33BCrossfitError(f"M29.1 checkpoint checksum mismatch: {path.name}")
    if payload.get("config_sha256") != config["reference_k06"]["m29_1_config_sha256"]:
        raise M33BCrossfitError(f"M29.1 checkpoint config identity mismatch: {path.name}")
    if payload.get("experiment_fingerprint") != config["reference_k06"]["m29_1_experiment_fingerprint"]:
        raise M33BCrossfitError(f"M29.1 checkpoint fingerprint mismatch: {path.name}")
    return payload


def load_verified_outer_k06(
    context: Any,
    config: Mapping[str, Any],
) -> tuple[dict[str, dict[tuple[int, int], np.ndarray]], dict[str, Any]]:
    """Load and verify accepted T02(K06) outer predictions all 45 states from M29.1 checkpoints."""
    root = Path(context.repo_root)
    ck_root = root / config["reference_k06"]["m29_1_checkpoint_root"]
    panel_id = str(config["reference_k06"]["m29_1_panel_id"])
    from .config import STRESS_STATES
    keys = sorted(context.fold_index)
    if len(keys) != 15:
        raise M33BCrossfitError("Expected 15 frozen outer folds")
    preds: dict[str, dict[tuple[int, int], np.ndarray]] = {sid: {} for sid in STRESS_STATES}
    fold_records = []
    fold_scores: dict[tuple[int, int], float] = {}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ck = _load_m29_1_checkpoint(ck_root / f"fold_{key[0]}_{key[1]}.json", config)
        if int(ck.get("repeat_seed", -1)) != int(key[0]) or int(ck.get("outer_fold", -1)) != int(key[1]):
            raise M33BCrossfitError(f"M29.1 checkpoint fold identity mismatch at {key}")
        if ck.get("val_membership_sha256") != sha256_text("\n".join(val_ids) + "\n"):
            raise M33BCrossfitError(f"M29.1 validation membership hash mismatch at {key}")
        panel = ck.get("scenario_panel_predictions", {})
        for sid in STRESS_STATES:
            if sid not in panel or panel_id not in panel[sid]:
                raise M33BCrossfitError(f"M29.1 checkpoint missing {panel_id} prediction at {key}:{sid}")
            arr = np.asarray(panel[sid][panel_id], dtype=float).reshape(-1)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M33BCrossfitError(f"Invalid K06 outer prediction at {key}:{sid}")
            preds[sid][key] = arr
        sc = fold_score(events, times, preds["clean"][key])
        exp = meta["expected"]
        for field, actual in (("n_patients", sc["n_patients"]), ("events", sc["events"]), ("censored", sc["censored"]), ("comparable_pairs", sc["comparable_pairs"])):
            if int(actual) != int(exp[field]):
                raise M33BCrossfitError(f"Fold count mismatch {field} at {key}")
        fold_scores[key] = float(sc["c_index"])
        fold_records.append({
            "fold_key": f"{key[0]}:{key[1]}",
            "checkpoint_relative_path": str((ck_root / f"fold_{key[0]}_{key[1]}.json").relative_to(root)),
            "checkpoint_sha256": ck["checkpoint_sha256"],
            "val_membership_sha256": ck["val_membership_sha256"],
            "n_validation": len(val_ids),
            "events": int(sc["events"]),
            "censored": int(sc["censored"]),
            "comparable_pairs": int(sc["comparable_pairs"]),
            "clean_c_index": float(sc["c_index"]),
            "clean_prediction_fingerprint": array_fingerprint(preds["clean"][key]),
            "all_45_states_finite_and_aligned": True,
        })
    per_repeat: dict[str, list[float]] = {}
    for (seed, _fold), v in sorted(fold_scores.items()):
        per_repeat.setdefault(str(seed), []).append(float(v))
    repeat_means = {k: float(np.mean(v)) for k, v in sorted(per_repeat.items())}
    primary = float(np.mean(list(repeat_means.values())))
    expected = float(config["reference_k06"]["expected_clean_primary"])
    tol = float(config["reference_k06"]["primary_tolerance"])
    if abs(primary - expected) > tol:
        raise M33BCrossfitError(f"REF_K06 clean primary mismatch: {primary} vs {expected}")
    return preds, {
        "schema_version": "m33b-reference-k06-verification-v1",
        "status": "PASS",
        "all_checks_passed": True,
        "reference_id": "REF_K06",
        "accepted_panel_id": panel_id,
        "expected_clean_primary": expected,
        "reconstructed_clean_primary": primary,
        "primary_abs_diff": float(abs(primary - expected)),
        "primary_tolerance": tol,
        "repeat_means": repeat_means,
        "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores.items())},
        "fold_count": len(fold_records),
        "states_per_fold": len(STRESS_STATES),
        "all_45_states_loaded_and_verified": True,
        "outer_validation_outcome_isolation": True,
        "per_fold": fold_records,
    }


def inner_folds_for_key(context: Any, key: tuple[int, int]) -> list[dict[str, Any]]:
    for repeat in context.bundle.repeats:
        if int(repeat.repeat_seed) != int(key[0]):
            continue
        for fold in repeat.folds:
            if int(fold.outer_fold) != int(key[1]):
                continue
            out = []
            for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                out.append({
                    "inner_fold": int(inner.inner_fold),
                    "inner_seed": int(inner.summary["inner_seed"]),
                    "fingerprint": str(inner.fingerprint),
                    "train_ids": sorted(str(v) for v in inner.training_ids),
                    "val_ids": sorted(str(v) for v in inner.validation_ids),
                })
            if len(out) != 3:
                raise M33BCrossfitError(f"Expected exactly three inner folds for {key}")
            return out
    raise M33BCrossfitError(f"Frozen outer fold missing from bundle: {key}")


def ensure_inner_oof_k06(
    *,
    context: Any,
    key: tuple[int, int],
    config: Mapping[str, Any],
    store: Any,
) -> dict[str, Any]:
    """Generate/recover inner-OOF K06 predictions on outer-training via frozen inner folds."""
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    rel = f"inner_oof/fold_{key[0]}_{key[1]}.json"
    train_sha = sha256_text("\n".join(train_ids) + "\n")
    existing = store.read_json(rel)
    if existing is not None:
        if existing.get("train_membership_sha256") != train_sha or existing.get("fold_key") != f"{key[0]}:{key[1]}":
            raise M33BCrossfitError(f"Inner OOF checkpoint identity mismatch at {key}")
        arr = np.asarray(existing.get("inner_oof_predictions", []), dtype=float)
        if arr.shape != (len(train_ids),) or not bool(np.isfinite(arr).all()):
            raise M33BCrossfitError(f"Inner OOF checkpoint array invalid at {key}")
        if array_fingerprint(arr) != existing.get("inner_oof_fingerprint"):
            raise M33BCrossfitError(f"Inner OOF checkpoint fingerprint invalid at {key}")
        return existing
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M33BCrossfitError(f"Outer fold isolation failure at {key}")
    inner = inner_folds_for_key(context, key)
    train_set = set(train_ids)
    outer_pos = {pid: i for i, pid in enumerate(train_ids)}
    oof = np.full(len(train_ids), np.nan, dtype=float)
    seen = np.zeros(len(train_ids), dtype=int)
    records = []
    t_start = time.perf_counter()
    k06_config_path = config["reference_k06"]["k06_config_path"]
    fill_seconds = 0.0
    for item in inner:
        itrain = list(item["train_ids"])
        ival = list(item["val_ids"])
        if set(itrain) & set(ival) or set(itrain) | set(ival) != train_set:
            raise M33BCrossfitError(f"Frozen inner partition does not cover outer training at {key}")
        if set(itrain) & set(val_ids) or set(ival) & set(val_ids) or set(itrain) & set(context.confirm_ids) or set(ival) & set(context.confirm_ids):
            raise M33BCrossfitError(f"Inner partition leaks outer validation/confirmation at {key}")
        t_i = time.perf_counter()
        frames_tr = _build_k06_frames(context, "clean", itrain)
        events_i = np.asarray([context.dev_target_lookup[p][0] for p in itrain], dtype=int)
        times_i = np.asarray([context.dev_target_lookup[p][1] for p in itrain], dtype=float)
        targets_i = SurvivalTargets(event=events_i, time=times_i)
        art = fit_k06_frames(
            frames_tr, targets_i, k06_config_path,
            prefix=f"M33B_INNER_{key[0]}_{key[1]}_{item['inner_fold']}",
        )
        frames_va = _build_k06_frames(context, "clean", ival)
        out = predict_k06_from_frames(art, frames_va, scenario_id="clean")
        pred = np.asarray(out["ensemble"], dtype=float).reshape(-1)
        if len(pred) != len(ival) or not bool(np.isfinite(pred).all()):
            raise M33BCrossfitError(f"Invalid inner validation K06 prediction at {key} inner {item['inner_fold']}")
        for pid, value in zip(ival, pred):
            pos = outer_pos[pid]
            if np.isfinite(oof[pos]):
                raise M33BCrossfitError(f"Duplicate inner OOF assignment at {key}")
            oof[pos] = float(value)
            seen[pos] += 1
        elapsed_i = time.perf_counter() - t_i
        fill_seconds += elapsed_i
        qs = np.quantile(pred, [0.0, 0.25, 0.5, 0.75, 1.0])
        records.append({
            "inner_fold": int(item["inner_fold"]),
            "inner_seed": int(item["inner_seed"]),
            "inner_fingerprint": str(item["fingerprint"]),
            "n_inner_train": len(itrain),
            "n_inner_validation": len(ival),
            "train_membership_sha256": sha256_text("\n".join(itrain) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(ival) + "\n"),
            "disjoint_and_cover_outer_training": True,
            "disjoint_from_outer_validation_and_confirmation": True,
            "inner_validation_prediction_fingerprint": array_fingerprint(pred),
            "inner_validation_prediction_mean": float(np.mean(pred)),
            "inner_validation_prediction_std": float(np.std(pred, ddof=0)),
            "inner_validation_prediction_quantiles": {"min": float(qs[0]), "p25": float(qs[1]), "median": float(qs[2]), "p75": float(qs[3]), "max": float(qs[4])},
            "component_model_fingerprints": {cid: comp.model_fingerprint for cid, comp in art.components.items()},
            "fit_and_predict_seconds": float(elapsed_i),
        })
    if not bool(np.isfinite(oof).all()) or not bool((seen == 1).all()):
        raise M33BCrossfitError(f"Inner OOF incomplete/duplicated at {key}")
    payload = {
        "schema_version": "m33b-inner-oof-k06-v1",
        "config_sha256": store.config_sha256,
        "experiment_fingerprint": store.fingerprint,
        "fold_key": f"{key[0]}:{key[1]}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "train_membership_sha256": train_sha,
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_outer_train": len(train_ids),
        "n_outer_validation": len(val_ids),
        "inner_fold_count": 3,
        "inner_oof_coverage_count": int(np.sum(seen == 1)),
        "inner_oof_predictions": [float(x) for x in oof],
        "inner_oof_fingerprint": array_fingerprint(oof),
        "inner_oof_mean": float(np.mean(oof)),
        "inner_oof_std": float(np.std(oof, ddof=0)),
        "inner_records": records,
        "fit_and_predict_seconds": float(fill_seconds),
        "total_seconds": float(time.perf_counter() - t_start),
        "private_local_checkpoint_only": True,
        "aggregate_only_no_patient_identifiers": False,
    }
    store.write_json(rel, payload)
    return store.read_json(rel)


def scenario_longitudinal_sources(context: Any, scenario_id: str) -> Any:
    m21 = context.m28.m24b.m21
    heldout = context.m28.m24b.transform_frames["heldout"]
    sid = str(scenario_id)
    if sid == "clean":
        return m21.dev_sources
    if sid in HELDOUT_SHIFT_SCENARIOS:
        return heldout[sid]["sources"]
    if sid in m21.stress_inputs:
        return m21.stress_inputs[sid]["sources"]
    if sid in M21_REPRESENTATION_STRESSES or sid in TOXICITY_SPECIFIC_SCENARIOS:
        return m21.dev_sources
    raise M33BCrossfitError(f"Unresolved scenario longitudinal sources: {sid}")


def scenario_points(context: Any, scenario_id: str) -> dict[str, dict[str, list[tuple[float, float]]]]:
    from .features import build_clean_modality_points
    sources = scenario_longitudinal_sources(context, scenario_id)
    eco = sources.supplementary_sources["ECOG"]
    vs = sources.supplementary_sources["VS"]
    return build_clean_modality_points(eco, vs)


def diagnostic_modality_removal_points(
    context: Any,
    remove: str,
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    from .features import build_clean_modality_points
    sources = context.m28.m24b.m21.dev_sources
    eco = sources.supplementary_sources["ECOG"]
    vs = sources.supplementary_sources["VS"]
    if remove == "VS":
        vs = vs.iloc[0:0].copy(deep=True)
    elif remove == "ECOG":
        eco = eco.iloc[0:0].copy(deep=True)
    elif remove == "ECG":
        # temporal features depend only on ECOG and VS; ECG removal has no direct effect
        pass
    else:
        raise M33BCrossfitError(f"Unknown modality removal diagnostic: {remove}")
    return build_clean_modality_points(eco, vs)
