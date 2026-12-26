"""M19A asymmetric feature-specialization factorial fold execution."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m12c.features import BASE_COMPACT_COLUMNS, TOX_CODED_COLUMNS, TOX_COMPACT_COLUMNS
from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard

from .config import ALL_SCENARIOS, FACTORIAL_PANEL
from .features import (
    make_compact_preprocessor,
    make_toxicity_preprocessor,
    slice_by_ids,
)


class M19AsymmetricError(RuntimeError):
    """M19A component refit or factorial reproduction failure."""


def _fingerprint_xgb(model: Any) -> str:
    raw = model.booster.save_raw(raw_format="json")
    return hashlib.sha256(bytes(raw)).hexdigest()


def _score(context: Any, key: tuple[int, int], preds: np.ndarray, label: str) -> float:
    from .reference import _score_fold

    return float(_score_fold(context, key, preds, label)["c_index"])


def _fit_and_predict_component_pair(
    *,
    context: Any,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    feature_frame_clean: pd.DataFrame,
    feature_frame_by_scenario: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    preprocessor_factory: Any,
    prefix: str,
    s03_ablation: bool,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    guard = FoldIsolationGuard(
        train_ids,
        protected_ids=context.confirm_ids + val_ids,
        stage=f"m19a:{prefix}:{key}",
    )
    guard.assert_fit_ids(train_ids)
    cols = list(columns)
    clean = feature_frame_clean.loc[:, cols]
    train_raw = slice_by_ids(clean, train_ids, context.dev_ids)
    pre = preprocessor_factory()
    pre.fit(train_raw)
    X_train = pre.transform(train_raw).reset_index(drop=True)
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    model_a = fit_component_a(X_train, targets, prefix=f"{prefix}_A")
    train_ref_a = np.asarray(model_a.predict(X_train), dtype=float).reshape(-1)
    ecdf_a = TrainingReferenceECDF.fit(train_ref_a)
    model_b = fit_component_b(X_train, targets, prefix=f"{prefix}_B")
    train_ref_b = np.asarray(model_b.predict(X_train), dtype=float).reshape(-1)
    ecdf_b = TrainingReferenceECDF.fit(train_ref_b)
    if ecdf_a.reference_size != len(train_ids) or ecdf_b.reference_size != len(train_ids):
        raise M19AsymmetricError("Component A/B training reference size mismatch")
    norm_a: dict[str, np.ndarray] = {}
    norm_b: dict[str, np.ndarray] = {}
    raw_a: dict[str, np.ndarray] = {}
    raw_b: dict[str, np.ndarray] = {}
    for sid in ["clean", *ALL_SCENARIOS]:
        frame = feature_frame_by_scenario[sid] if sid != "clean" else feature_frame_clean
        val_raw = slice_by_ids(frame.loc[:, cols], val_ids, context.dev_ids)
        X_val = pre.transform(val_raw).reset_index(drop=True)
        if sid == "S03_input_ablation" and s03_ablation:
            X_val = pre.ablate_acquisition_inputs(X_val)
        ra = np.asarray(model_a.predict(X_val), dtype=float).reshape(-1)
        rb = np.asarray(model_b.predict(X_val), dtype=float).reshape(-1)
        if not bool(np.isfinite(ra).all()) or not bool(np.isfinite(rb).all()):
            raise M19AsymmetricError(f"Non-finite component prediction {prefix}:{sid}:{key}")
        raw_a[sid] = ra
        raw_b[sid] = rb
        norm_a[sid] = np.asarray(ecdf_a.transform(ra), dtype=float)
        norm_b[sid] = np.asarray(ecdf_b.transform(rb), dtype=float)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "preprocessor": pre,
        "normalizer_a": ecdf_a,
        "normalizer_b": ecdf_b,
        "raw_a": raw_a,
        "raw_b": raw_b,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "train_ref_a": train_ref_a,
        "train_ref_b": train_ref_b,
        "X_train": X_train,
    }


def ensure_m19a_fold(context: Any, store: Any, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_m19a(key, split_fp)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    ref_fold = context.reference_folds[key]
    tol = 1e-9

    # Original compact component A/B refit with accepted K03 definitions.
    orig_ab = _fit_and_predict_component_pair(
        context=context,
        key=key,
        train_ids=train_ids,
        val_ids=val_ids,
        feature_frame_clean=context.compact_frames["clean"],
        feature_frame_by_scenario={
            sid: context.compact_frames[sid] for sid in ALL_SCENARIOS
        },
        columns=list(BASE_COMPACT_COLUMNS),
        preprocessor_factory=lambda: make_compact_preprocessor(context.compact_blocks),
        prefix=f"M19A_ORIG_{key[0]}_{key[1]}",
        s03_ablation=False,
    )
    parity_orig: dict[str, Any] = {}
    for name, comp_key in (("component_a", "component_a_aft_ecog"), ("component_b", "component_b_xgbcox_ecog")):
        norm = orig_ab[f"norm_{name[-1]}"]
        raw = orig_ab[f"raw_{name[-1]}"]
        train_ref = orig_ab[f"train_ref_{name[-1]}"]
        accepted_norm_clean = np.asarray(ref_fold["component_clean_norm"][comp_key], dtype=float)
        accepted_raw_clean = np.asarray(ref_fold["component_clean_raw"][comp_key], dtype=float)
        accepted_train_ref = np.asarray(ref_fold["component_train_ref"][comp_key], dtype=float)
        clean_diff = float(np.max(np.abs(norm["clean"] - accepted_norm_clean)))
        raw_diff = float(np.max(np.abs(raw["clean"] - accepted_raw_clean)))
        train_ref_diff = float(np.max(np.abs(train_ref - accepted_train_ref)))
        frozen_diff = 0.0
        for sid in ref_fold["component_frozen_norm"]:
            frozen_diff = max(
                frozen_diff,
                float(np.max(np.abs(norm[sid] - np.asarray(ref_fold["component_frozen_norm"][sid][comp_key], dtype=float)))),
            )
        if max(clean_diff, raw_diff, train_ref_diff, frozen_diff) > tol:
            raise M19AsymmetricError(
                f"Original component parity failed {name}:{key}: "
                f"clean={clean_diff}, raw={raw_diff}, train_ref={train_ref_diff}, frozen={frozen_diff}"
            )
        parity_orig[comp_key] = {
            "clean_normalized_max_abs_diff_vs_m7": clean_diff,
            "clean_raw_max_abs_diff_vs_m7": raw_diff,
            "training_reference_max_abs_diff_vs_m7": train_ref_diff,
            "frozen_scenario_normalized_max_abs_diff_vs_m7": frozen_diff,
            "model_fingerprint": _fingerprint_xgb(orig_ab[f"model_{name[-1]}"]),
            "encoded_feature_count": int(orig_ab["X_train"].shape[1]),
        }

    # Toxicity-coded component A/B refit with exact accepted M12C representation.
    tox_cols = list(BASE_COMPACT_COLUMNS) + list(TOX_COMPACT_COLUMNS) + list(TOX_CODED_COLUMNS)
    tox_ab = _fit_and_predict_component_pair(
        context=context,
        key=key,
        train_ids=train_ids,
        val_ids=val_ids,
        feature_frame_clean=context.master_frames["clean"],
        feature_frame_by_scenario={
            sid: context.master_frames[sid] for sid in ALL_SCENARIOS
        },
        columns=tox_cols,
        preprocessor_factory=make_toxicity_preprocessor,
        prefix=f"M19A_TOX_{key[0]}_{key[1]}",
        s03_ablation=True,
    )

    c_clean = np.asarray(ref_fold["component_clean_norm"]["component_c_rank_transfer"], dtype=float)
    c_scen = {
        sid: np.asarray(ref_fold["component_c_scenario_norm"][sid], dtype=float)
        for sid in ALL_SCENARIOS
    }
    components = {
        "A_ORIGINAL": {"clean": orig_ab["norm_a"]["clean"], **{sid: orig_ab["norm_a"][sid] for sid in ALL_SCENARIOS}},
        "B_ORIGINAL": {"clean": orig_ab["norm_b"]["clean"], **{sid: orig_ab["norm_b"][sid] for sid in ALL_SCENARIOS}},
        "A_TOX": {"clean": tox_ab["norm_a"]["clean"], **{sid: tox_ab["norm_a"][sid] for sid in ALL_SCENARIOS}},
        "B_TOX": {"clean": tox_ab["norm_b"]["clean"], **{sid: tox_ab["norm_b"][sid] for sid in ALL_SCENARIOS}},
        "C_ORIGINAL": {"clean": c_clean, **c_scen},
    }
    for comp_name, arrs in components.items():
        for sid, arr in arrs.items():
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M19AsymmetricError(f"Invalid component normalized predictions {comp_name}:{sid}:{key}")
            if float(arr.min()) < -1e-12 or float(arr.max()) > 1.0 + 1e-12:
                raise M19AsymmetricError(f"Component normalized prediction outside [0,1] {comp_name}:{sid}:{key}")

    # Exact reproduction checks for A01 control against accepted M12C checkpoints.
    m12c_cand = context.m12c_candidate_folds[key]
    a01_clean = (
        components["A_TOX"]["clean"] + components["B_TOX"]["clean"] + components["C_ORIGINAL"]["clean"]
    ) / 3.0
    clean_m12c_diff = float(np.max(np.abs(a01_clean - np.asarray(m12c_cand["clean"], dtype=float))))
    scen_m12c_diffs: dict[str, float] = {}
    for sid in ALL_SCENARIOS:
        ens = (
            components["A_TOX"][sid] + components["B_TOX"][sid] + components["C_ORIGINAL"][sid]
        ) / 3.0
        scen_m12c_diffs[sid] = float(
            np.max(np.abs(ens - np.asarray(m12c_cand["scenario_predictions"][sid], dtype=float)))
        )
    max_scen = max(scen_m12c_diffs.values()) if scen_m12c_diffs else 0.0
    if max(clean_m12c_diff, max_scen) > tol:
        raise M19AsymmetricError(
            f"M12C_TOXICITY_CODED reproduction failed {key}: clean={clean_m12c_diff}, scenario={max_scen}"
        )
    # Component model fingerprints against M12C checkpoint metadata where available.
    m12c_ckpt_path = (
        context.repo_root
        / context.config["m12c_reference"]["artifact_root"]
        / f"fold_M12C_TOXICITY_CODED_{key[0]}_{key[1]}.json"
    )
    import json as _json

    m12c_ckpt = _json.loads(m12c_ckpt_path.read_text(encoding="utf-8"))
    fp_checks = {}
    for comp_name, model_name in (("component_a_aft_ecog", "a"), ("component_b_xgbcox_ecog", "b")):
        expected_fp = str(m12c_ckpt["components"][comp_name]["model_fingerprint"])
        actual_fp = _fingerprint_xgb(tox_ab[f"model_{model_name}"])
        fp_checks[comp_name] = {
            "expected": expected_fp,
            "actual": actual_fp,
            "exact_match": bool(expected_fp == actual_fp),
        }
    tox_parity = {
        "m12c_clean_ensemble_max_abs_diff": clean_m12c_diff,
        "m12c_scenario_ensemble_max_abs_diff": max_scen,
        "m12c_scenario_ensemble_max_abs_diff_by_scenario": scen_m12c_diffs,
        "component_fingerprint_checks": fp_checks,
        "component_fingerprints_exact_all": bool(all(v["exact_match"] for v in fp_checks.values())),
        "prediction_parity_passed": bool(max(clean_m12c_diff, max_scen) <= tol),
        "all_exact": bool(max(clean_m12c_diff, max_scen) <= tol),
    }
    # Exact K03 reference clean/frozen/scenario reproduction for REF_K03.
    ref_clean_pred = (
        components["A_ORIGINAL"]["clean"] + components["B_ORIGINAL"]["clean"] + components["C_ORIGINAL"]["clean"]
    ) / 3.0
    ref_clean_diff = float(np.max(np.abs(ref_clean_pred - np.asarray(ref_fold["clean"], dtype=float))))
    ref_scen_diffs = {}
    for sid in ALL_SCENARIOS:
        ens = (
            components["A_ORIGINAL"][sid] + components["B_ORIGINAL"][sid] + components["C_ORIGINAL"][sid]
        ) / 3.0
        ref_scen_diffs[sid] = float(
            np.max(np.abs(ens - np.asarray(ref_fold["scenario_predictions"][sid], dtype=float)))
        )
    if max(ref_clean_diff, max(ref_scen_diffs.values())) > tol:
        raise M19AsymmetricError(
            f"REF_K03 reproduction failed {key}: clean={ref_clean_diff}, "
            f"scenario={max(ref_scen_diffs.values())}"
        )
    ref_parity = {
        "clean_max_abs_diff_vs_accepted_reference": ref_clean_diff,
        "scenario_max_abs_diff_vs_accepted_reference": max(ref_scen_diffs.values()),
        "passed": True,
    }

    candidate_clean_predictions: dict[str, list[float]] = {}
    candidate_scenario_c_index: dict[str, dict[str, float]] = {}
    candidate_clean_c_index: dict[str, float] = {}
    for row in FACTORIAL_PANEL:
        cid = row["candidate_id"]
        cmap_comp = row["components"]
        ens_clean = (
            components[cmap_comp["A"]]["clean"]
            + components[cmap_comp["B"]]["clean"]
            + components[cmap_comp["C"]]["clean"]
        ) / 3.0
        candidate_clean_predictions[cid] = [float(v) for v in ens_clean]
        candidate_clean_c_index[cid] = _score(context, key, ens_clean, f"{cid}:clean:{key}")
        scenario_scores: dict[str, float] = {}
        for sid in ALL_SCENARIOS:
            ens_s = (
                components[cmap_comp["A"]][sid]
                + components[cmap_comp["B"]][sid]
                + components[cmap_comp["C"]][sid]
            ) / 3.0
            scenario_scores[sid] = _score(context, key, ens_s, f"{cid}:{sid}:{key}")
        candidate_scenario_c_index[cid] = scenario_scores
    component_clean_scores = {
        comp: _score(context, key, arrs["clean"], f"comp:{comp}:{key}")
        for comp, arrs in components.items()
    }
    runtime = float(time.perf_counter() - t0)
    payload = {
        "component_clean_normalized": {
            comp: [float(v) for v in arrs["clean"]] for comp, arrs in components.items()
        },
        "component_clean_c_index": component_clean_scores,
        "candidate_clean_predictions": candidate_clean_predictions,
        "candidate_clean_c_index": candidate_clean_c_index,
        "candidate_scenario_c_index": candidate_scenario_c_index,
        "parity": {
            "original_default_components_vs_m7": parity_orig,
            "toxicity_coded_components_vs_m12c": tox_parity,
            "reference_k03_reproduction": ref_parity,
            "tolerance": tol,
        },
        "diagnostics": {
            "component_model_fingerprints": {
                "A_ORIGINAL": parity_orig["component_a_aft_ecog"]["model_fingerprint"],
                "B_ORIGINAL": parity_orig["component_b_xgbcox_ecog"]["model_fingerprint"],
                "A_TOX": fp_checks["component_a_aft_ecog"]["actual"],
                "B_TOX": fp_checks["component_b_xgbcox_ecog"]["actual"],
                "C_ORIGINAL": "fixed accepted M12C/M7 component C",
            },
            "encoded_feature_counts": {
                "original_compact": int(orig_ab["X_train"].shape[1]),
                "toxicity_coded": int(tox_ab["X_train"].shape[1]),
            },
            "toxicity_preprocessor": {
                "encoded_feature_count": int(tox_ab["X_train"].shape[1]),
                "acquisition_sensitive_raw_features": list(
                    tox_ab["preprocessor"].acquisition_sensitive_raw_features
                ),
                "acquisition_sensitive_encoded_columns": list(
                    tox_ab["preprocessor"].acquisition_sensitive_encoded_columns
                ),
                "categorical_missing_level_columns": list(
                    tox_ab["preprocessor"].categorical_missing_level_encoded_columns
                ),
                "raw_features_dropped": list(tox_ab["preprocessor"].describe()["raw_features_dropped"]),
                "encoded_columns_dropped_count": len(
                    tox_ab["preprocessor"].describe()["encoded_columns_dropped"]
                ),
            },
            "original_preprocessor": {
                "encoded_feature_count": int(orig_ab["X_train"].shape[1]),
                "encoded_columns_dropped_count": len(
                    orig_ab["preprocessor"].describe()["encoded_columns_dropped"]
                ),
            },
        },
        "runtime_seconds": runtime,
    }
    return store.save_m19a(key, split_fp, payload)
