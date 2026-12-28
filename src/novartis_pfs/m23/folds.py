"""Single-fold M23 reference verification, raw cross-fitting and ensemble scoring."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import (
    fit_component_a,
    fit_component_b,
    fit_component_c_linear,
)
from novartis_pfs.m19.features import (
    make_compact_preprocessor,
    make_transfer_preprocessor,
    slice_by_ids,
)
from novartis_pfs.m22.config import (
    ALL_SCENARIOS as M22_ALL_SCENARIOS,
    B02,
    T05_SCENARIO as M22_T05_SCENARIO,
    VIEW_COLUMNS as M22_VIEW_COLUMNS,
)
from novartis_pfs.m22.features import (
    assemble_candidate_raw,
    candidate_new_block_names,
    make_m22_preprocessor,
)
from novartis_pfs.m22.toxicity import (
    ToxicityRawTable,
    ToxicityRepresentationFactory,
    parse_toxicity_raw_main,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    ARCHITECTURE_COMPONENTS,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    FROZEN_ROBUSTNESS_SCENARIOS,
    M23_STARTING_CHECKPOINT,
    SCENARIO_ORDER_ALL,
    T_SCENARIOS,
    canonical_json,
    compact_canonical_json,
    parse_configuration_id,
    sha256_file,
    sha256_text,
)
from .context import M23Context, inner_folds_for_key
from .normalization import (
    M23NormalizationError,
    StepECDF,
    fit_normalization_state,
    moment_matching_diagnostics,
)
from .store import M23Store

EXISTING_31_SCENARIOS = tuple(s for s in SCENARIO_ORDER_ALL if s not in set(T_SCENARIOS))


class M23FoldError(RuntimeError):
    """M23 fold reference reconstruction, cross-fit or scoring failure."""


def _verify_checksum(data: Mapping[str, Any], label: str) -> None:
    if "checkpoint_sha256" not in data:
        raise M23FoldError(f"Checkpoint missing checksum: {label}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if data["checkpoint_sha256"] not in (
        sha256_text(canonical_json(base)),
        sha256_text(compact_canonical_json(base)),
    ):
        raise M23FoldError(f"Checkpoint checksum mismatch: {label}")


def _load_verified(path: Path, expected: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not path.is_file():
        raise M23FoldError(f"Missing checkpoint: {label} ({path})")
    data = json.loads(path.read_text(encoding="utf-8"))
    _verify_checksum(data, label)
    for k, v in expected.items():
        if data.get(k) != v:
            raise M23FoldError(f"Checkpoint identity mismatch {k}: {label} (got {data.get(k)!r} expected {v!r})")
    return data


def _max_abs(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(aa) != len(bb):
        raise M23FoldError(f"Array length mismatch: {len(aa)} vs {len(bb)}")
    if len(aa) == 0:
        return 0.0
    if not bool(np.isfinite(aa).all()) or not bool(np.isfinite(bb).all()):
        raise M23FoldError("Non-finite values in array comparison")
    return float(np.max(np.abs(aa - bb)))


def _m7_prediction_array(payload: Any, val_ids: Sequence[str], label: str) -> np.ndarray:
    if isinstance(payload, list) and payload and isinstance(payload[0], Mapping):
        mapping = {str(x["USUBJID"]): float(x["prediction"]) for x in payload}
        if set(mapping) != set(str(v) for v in val_ids):
            raise M23FoldError(f"M7 prediction ID mismatch: {label}")
        arr = np.asarray([mapping[str(v)] for v in val_ids], dtype=np.float64)
    else:
        arr = np.asarray(payload, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M23FoldError(f"M7 prediction length/value mismatch: {label}")
    return arr


def _score(context: M23Context, key: tuple[int, int], preds: Sequence[float] | np.ndarray, label: str) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(preds, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M23FoldError(f"Invalid predictions for {label}:{key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    for f in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(sc, "n" if f == "n_patients" else f)
        if int(actual) != int(meta["expected"][f]):
            raise M23FoldError(f"Fold count mismatch {f}: {label}:{key}")
    return float(sc.c_index)


def _fingerprint_xgb(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _slice_context_frame(frame: pd.DataFrame, ids: Sequence[str], dev_ids: Sequence[str]) -> pd.DataFrame:
    return slice_by_ids(frame, list(ids), list(dev_ids))


def _load_m7_components(
    context: M23Context, key: tuple[int, int]
) -> tuple[dict[str, Any], dict[str, Any]]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m7_checkpoint_root"]
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    out = {}
    for cid in (ref["m7_component_a_candidate"], ref["m7_component_b_candidate"]):
        ck = _load_verified(
            root / f"fold_{cid}_{key[0]}_{key[1]}.json",
            {
                "schema_version": "m7-fold-checkpoint-v1",
                "candidate_id": cid,
                "experiment_fingerprint": ref["m7_experiment_fingerprint"],
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
            f"M7 {cid}:{key}",
        )
        out[cid] = ck
    return out


def _load_m21_checkpoint(context: M23Context, key: tuple[int, int]) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m21_checkpoint_root"]
    meta = context.fold_index[key]
    return _load_verified(
        root / f"fold_{key[0]}_{key[1]}.json",
        {
            "schema_version": "m21-fold-checkpoint-v1",
            "config_sha256": ref["m21_config_sha256"],
            "experiment_fingerprint": ref["m21_experiment_fingerprint"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
        },
        f"M21:{key}",
    )


def _load_m21_1_checkpoint(context: M23Context, key: tuple[int, int]) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m21_1_checkpoint_root"]
    meta = context.fold_index[key]
    return _load_verified(
        root / f"fold_{key[0]}_{key[1]}.json",
        {
            "schema_version": "m21-1-fold-checkpoint-v1",
            "config_sha256": ref["m21_1_config_sha256"],
            "experiment_fingerprint": ref["m21_1_experiment_fingerprint"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
        },
        f"M21.1:{key}",
    )


def _load_m22_checkpoint(context: M23Context, key: tuple[int, int]) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m22_checkpoint_root"]
    meta = context.fold_index[key]
    return _load_verified(
        root / f"fold_{key[0]}_{key[1]}.json",
        {
            "schema_version": "m22-fold-checkpoint-v1",
            "config_sha256": ref["m22_config_sha256"],
            "experiment_fingerprint": ref["m22_experiment_fingerprint"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
        },
        f"M22:{key}",
    )


def _load_m19_inner(context: M23Context, key: tuple[int, int], outer_train_ids: Sequence[str]) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    path = context.repo_root / ref["m19_inner_crossfit_root"] / f"inner_crossfit_{key[0]}_{key[1]}.json"
    data = _load_verified(
        path,
        {
            "schema_version": "m19-inner-crossfit-v1",
            "config_sha256": ref["m19_inner_crossfit_config_sha256"],
            "experiment_fingerprint": ref["m19_inner_crossfit_fingerprint"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
        },
        f"M19 inner:{key}",
    )
    if int(data.get("outer_train_n", -1)) != len(outer_train_ids):
        raise M23FoldError(f"M19 inner outer_train_n mismatch at {key}")
    expected_sha = sha256_text("\n".join(str(p) for p in outer_train_ids) + "\n")
    if data.get("outer_train_ids_sha256") != expected_sha:
        raise M23FoldError(f"M19 inner outer-train membership hash mismatch at {key}")
    if list(data.get("component_order", [])) != [
        "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"
    ]:
        raise M23FoldError(f"M19 inner component order mismatch at {key}")
    if data.get("checks", {}).get("all_checks_passed") is not True:
        raise M23FoldError(f"M19 inner checks not passed at {key}")
    mat = np.asarray(data["component_scores"], dtype=np.float64)
    if mat.shape != (len(outer_train_ids), 3) or not bool(np.isfinite(mat).all()):
        raise M23FoldError(f"M19 inner component_scores shape/value mismatch at {key}")
    return data


def _reconstruct_a0(
    context: M23Context,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    targets: SurvivalTargets,
    m7: Mapping[str, Any],
) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    meta = context.fold_index[key]
    a_ck = m7[ref["m7_component_a_candidate"]]
    # Deterministic accepted outer-fold A fit.
    base_train = context.subset_compact("clean", train_ids)
    pre = make_compact_preprocessor(context.compact_blocks)
    pre.fit(base_train)
    Xtr = pre.transform(base_train).reset_index(drop=True)
    model = fit_component_a(Xtr, targets, prefix=f"M23_A0_{key[0]}_{key[1]}")
    train_raw = np.asarray(model.predict(Xtr), dtype=np.float64).reshape(-1)
    if len(train_raw) != len(train_ids) or not bool(np.isfinite(train_raw).all()):
        raise M23FoldError(f"A0 train raw invalid at {key}")
    # M7 parity: training reference, clean and 13 frozen scenario raw predictions.
    train_ref_diff = _max_abs(train_raw, a_ck["training_reference_scores"])
    clean_m7 = _m7_prediction_array(a_ck["clean_predictions"], val_ids, f"M7_A_clean:{key}")
    if train_ref_diff > 1e-9 or clean_m7.max() == -np.inf:
        raise M23FoldError(f"A0 M7 training parity failed at {key}: {train_ref_diff}")
    raw_by_sid: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        base_val = context.subset_compact(sid, val_ids)
        Xva = pre.transform(base_val).reset_index(drop=True)
        raw = np.asarray(model.predict(Xva), dtype=np.float64).reshape(-1)
        if len(raw) != len(val_ids) or not bool(np.isfinite(raw).all()):
            raise M23FoldError(f"A0 validation raw invalid at {key}:{sid}")
        raw_by_sid[sid] = raw
    clean_diff_m7 = _max_abs(raw_by_sid["clean"], clean_m7)
    if clean_diff_m7 > 1e-9:
        raise M23FoldError(f"A0 clean validation parity vs M7 failed at {key}: {clean_diff_m7}")
    frozen_raw_diff = 0.0
    for sid in FROZEN_ROBUSTNESS_SCENARIOS:
        payload = a_ck["scenario_predictions"].get(sid)
        if payload is None:
            raise M23FoldError(f"M7 A checkpoint missing frozen scenario {sid}:{key}")
        exp = _m7_prediction_array(payload, val_ids, f"M7_A_{sid}:{key}")
        frozen_raw_diff = max(frozen_raw_diff, _max_abs(raw_by_sid[sid], exp))
    if frozen_raw_diff > 1e-9:
        raise M23FoldError(f"A0 frozen scenario raw parity failed at {key}: {frozen_raw_diff}")
    # Historical normalized scenario parity through M21 E00/B00/C00 algebra.
    step = StepECDF.fit(train_raw)
    norm_by_sid = {sid: step.transform(raw_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
    m21 = _load_m21_checkpoint(context, key)
    expected_norm_31 = {}
    m21_ens = m21["ensemble_predictions"]["ENS_00"]
    m21_b = m21["standalone_norm_predictions"]["TREE0_ORIGINAL"]
    m21_c = m21["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"]
    for sid in EXISTING_31_SCENARIOS:
        expected_norm_31[sid] = (
            3.0 * np.asarray(m21_ens[sid], dtype=np.float64)
            - np.asarray(m21_b[sid], dtype=np.float64)
            - np.asarray(m21_c[sid], dtype=np.float64)
        )
    scenario_norm_diff = max(_max_abs(norm_by_sid[sid], expected_norm_31[sid]) for sid in EXISTING_31_SCENARIOS)
    if scenario_norm_diff > 1e-9:
        raise M23FoldError(f"A0 normalized scenario reconstruction parity failed at {key}: {scenario_norm_diff}")
    # T scenarios are toxicity-only and compact representation excludes toxicity.
    t_invariance = max(
        _max_abs(raw_by_sid[sid], raw_by_sid["clean"]) for sid in T_SCENARIOS
    )
    if t_invariance > 1e-12:
        raise M23FoldError(f"A0 T-stress compact invariance failed at {key}: {t_invariance}")
    m22 = _load_m22_checkpoint(context, key)
    a_norm_clean_m22 = np.asarray(m22["reference_clean_arrays"]["A_norm"], dtype=np.float64)
    norm_clean_m22_diff = _max_abs(norm_by_sid["clean"], a_norm_clean_m22)
    if norm_clean_m22_diff > 1e-9:
        raise M23FoldError(f"A0 normalized clean parity vs M22 failed at {key}: {norm_clean_m22_diff}")
    return {
        "raw_by_sid": raw_by_sid,
        "train_raw": train_raw,
        "step_normalized": norm_by_sid,
        "parity": {
            "m7_training_raw_max_abs_diff": float(train_ref_diff),
            "m7_clean_raw_max_abs_diff": float(clean_diff_m7),
            "m7_frozen_raw_max_abs_diff": float(frozen_raw_diff),
            "m21_31scenario_normalized_reconstruction_max_abs_diff": float(scenario_norm_diff),
            "m22_clean_normalized_max_abs_diff": float(norm_clean_m22_diff),
            "t_stress_raw_invariance_max_abs_diff": float(t_invariance),
        },
        "model_fingerprint": _fingerprint_xgb(model),
        "encoded_feature_count": int(Xtr.shape[1]),
        "preprocessor_fingerprint": sha256_text(compact_canonical_json(pre.describe())),
        "model_params": model.diagnostics.get("model_params"),
        "num_boost_round": model.diagnostics.get("num_boost_round"),
        "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(Xtr.columns))),
        "risk_direction": "higher_prediction_higher_risk",
        "raw_feature_count": int(base_train.shape[1]),
    }


def _reconstruct_b0(
    context: M23Context,
    key: tuple[int, int],
    val_ids: list[str],
    m7: Mapping[str, Any],
    m21: Mapping[str, Any],
    m22: Mapping[str, Any],
) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    b_ck = m7[ref["m7_component_b_candidate"]]
    train_raw = np.asarray(b_ck["training_reference_scores"], dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(train_raw).all()):
        raise M23FoldError("B0 training raw non-finite")
    raw_m21 = m21["standalone_raw_predictions"]["TREE0_ORIGINAL"]
    norm_m21 = m21["standalone_norm_predictions"]["TREE0_ORIGINAL"]
    if set(raw_m21) != set(EXISTING_31_SCENARIOS) or set(norm_m21) != set(EXISTING_31_SCENARIOS):
        raise M23FoldError(f"M21 B0 scenario key mismatch at {key}")
    raw_by_sid: dict[str, np.ndarray] = {}
    norm_m21_by_sid: dict[str, np.ndarray] = {}
    for sid in EXISTING_31_SCENARIOS:
        a = np.asarray(raw_m21[sid], dtype=np.float64)
        n = np.asarray(norm_m21[sid], dtype=np.float64)
        if len(a) != len(val_ids) or len(n) != len(val_ids) or not bool(np.isfinite(a).all()) or not bool(np.isfinite(n).all()):
            raise M23FoldError(f"M21 B0 raw/norm invalid {sid}:{key}")
        raw_by_sid[sid] = a
        norm_m21_by_sid[sid] = n
    for sid in T_SCENARIOS:
        raw_by_sid[sid] = raw_by_sid["clean"].copy()
        norm_m21_by_sid[sid] = norm_m21_by_sid["clean"].copy()
    # M7 parity clean and 13 frozen raw predictions.
    clean_m7 = _m7_prediction_array(b_ck["clean_predictions"], val_ids, f"M7_B_clean:{key}")
    clean_diff_m7 = _max_abs(raw_by_sid["clean"], clean_m7)
    if clean_diff_m7 > 1e-9:
        raise M23FoldError(f"B0 clean raw parity vs M7 failed at {key}: {clean_diff_m7}")
    frozen_diff = 0.0
    for sid in FROZEN_ROBUSTNESS_SCENARIOS:
        exp = _m7_prediction_array(b_ck["scenario_predictions"][sid], val_ids, f"M7_B_{sid}:{key}")
        frozen_diff = max(frozen_diff, _max_abs(raw_by_sid[sid], exp))
    if frozen_diff > 1e-9:
        raise M23FoldError(f"B0 frozen raw parity vs M7 failed at {key}: {frozen_diff}")
    # M21 normalized equivalence with own training-reference step ECDF.
    step = StepECDF.fit(train_raw)
    norm_self = {sid: step.transform(raw_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
    norm_diff = max(_max_abs(norm_self[sid], norm_m21_by_sid[sid]) for sid in EXISTING_31_SCENARIOS)
    if norm_diff > 1e-9:
        raise M23FoldError(f"B0 training-reference step ECDF parity failed at {key}: {norm_diff}")
    # M22 checkpoint clean raw/normalized parity.
    m22_raw_clean = np.asarray(m22["clean_arrays_raw_standalone"]["B00_ORIGINAL"], dtype=np.float64)
    m22_norm_clean = np.asarray(m22["clean_arrays_normalized_standalone"]["B00_ORIGINAL"], dtype=np.float64)
    raw_clean_m22_diff = _max_abs(raw_by_sid["clean"], m22_raw_clean)
    norm_clean_m22_diff = _max_abs(norm_self["clean"], m22_norm_clean)
    if raw_clean_m22_diff > 1e-9 or norm_clean_m22_diff > 1e-9:
        raise M23FoldError(f"B0 M22 clean parity failed at {key}: {raw_clean_m22_diff},{norm_clean_m22_diff}")
    t_inv = max(_max_abs(raw_by_sid[sid], raw_by_sid["clean"]) for sid in T_SCENARIOS)
    if t_inv > 1e-12:
        raise M23FoldError(f"B0 T-stress copy invariance failed at {key}: {t_inv}")
    return {
        "raw_by_sid": raw_by_sid,
        "train_raw": train_raw,
        "step_normalized": norm_self,
        "parity": {
            "m7_clean_raw_max_abs_diff": float(clean_diff_m7),
            "m7_frozen_raw_max_abs_diff": float(frozen_diff),
            "self_step_ecdf_vs_m21_normalized_max_abs_diff": float(norm_diff),
            "m22_clean_raw_max_abs_diff": float(raw_clean_m22_diff),
            "m22_clean_normalized_max_abs_diff": float(norm_clean_m22_diff),
            "t_stress_copy_invariance_max_abs_diff": float(t_inv),
        },
        "model_diagnostics_provenance": {
            "m7_encoded_feature_count": b_ck.get("clean_result", {}).get("encoded_feature_count"),
            "m7_encoded_feature_names_sha256": b_ck.get("clean_result", {}).get("encoded_feature_names_sha256"),
            "m7_model_params": b_ck.get("clean_result", {}).get("model_params"),
            "m21_model_fingerprint_b": m21.get("ab_diagnostics", {}).get("model_fingerprint_b"),
            "m21_model_b_params": m21.get("ab_diagnostics", {}).get("model_b", {}).get("model_params"),
            "risk_direction": "higher_prediction_higher_risk",
        },
    }


def _reconstruct_c_components(
    context: M23Context,
    key: tuple[int, int],
    val_ids: list[str],
    m21: Mapping[str, Any],
    m211: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    rid_map = {"C0": "R00_ORIGINAL", "C7": "R07_PROJECTED_GEOMETRY_ONLY", "C8": "R08_CLINICAL_BLOCK_RIDGE"}
    out: dict[str, dict[str, Any]] = {}
    raw_all = m211["ranker_predictions"]["raw"]
    norm_all = m211["ranker_predictions"]["normalized"]
    train_all = m211["ranker_predictions"]["training_raw"]
    for comp, rid in rid_map.items():
        if rid not in raw_all or rid not in norm_all or rid not in train_all:
            raise M23FoldError(f"M21.1 checkpoint missing ranker {rid} at {key}")
        train_raw = np.asarray(train_all[rid], dtype=np.float64).reshape(-1)
        if not bool(np.isfinite(train_raw).all()):
            raise M23FoldError(f"{comp} training raw non-finite at {key}")
        raw_sid = raw_all[rid]
        norm_sid = norm_all[rid]
        if set(raw_sid) != set(EXISTING_31_SCENARIOS) or set(norm_sid) != set(EXISTING_31_SCENARIOS):
            raise M23FoldError(f"{comp} scenario key mismatch at {key}")
        raw_by_sid: dict[str, np.ndarray] = {}
        norm_m211: dict[str, np.ndarray] = {}
        for sid in EXISTING_31_SCENARIOS:
            r = np.asarray(raw_sid[sid], dtype=np.float64)
            n = np.asarray(norm_sid[sid], dtype=np.float64)
            if len(r) != len(val_ids) or len(n) != len(val_ids) or not bool(np.isfinite(r).all()) or not bool(np.isfinite(n).all()):
                raise M23FoldError(f"{comp} raw/norm invalid {sid}:{key}")
            raw_by_sid[sid] = r
            norm_m211[sid] = n
        for sid in T_SCENARIOS:
            raw_by_sid[sid] = raw_by_sid["clean"].copy()
            norm_m211[sid] = norm_m211["clean"].copy()
        step = StepECDF.fit(train_raw)
        norm_self = {sid: step.transform(raw_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
        norm_diff = max(_max_abs(norm_self[sid], norm_m211[sid]) for sid in EXISTING_31_SCENARIOS)
        if norm_diff > 1e-9:
            raise M23FoldError(f"{comp} normalization parity failed at {key}: {norm_diff}")
        t_inv = max(_max_abs(raw_by_sid[sid], raw_by_sid["clean"]) for sid in T_SCENARIOS)
        if t_inv > 1e-12:
            raise M23FoldError(f"{comp} T-stress copy invariance failed at {key}: {t_inv}")
        fit = m211.get("ranker_fits", {}).get(rid, {})
        out[comp] = {
            "raw_by_sid": raw_by_sid,
            "train_raw": train_raw,
            "step_normalized": norm_self,
            "parity": {
                "m21_1_normalized_self_ecdf_max_abs_diff": float(norm_diff),
                "m21_1_31scenario_normalized_reconstruction_max_abs_diff": float(norm_diff),
                "t_stress_transfer_space_invariance_max_abs_diff": float(t_inv),
            },
            "source_ranker_id": rid,
            "model_diagnostics_provenance": {
                "source_feature_ordering": m211.get("feature_ordering", {}),
                "raw_parameter_fingerprint": fit.get("raw_parameter_fingerprint"),
                "parameter_count": fit.get("parameter_count"),
                "raw_fit_diagnostics": fit.get("raw_fit_diagnostics"),
                "training_reference_ecdf": fit.get("training_reference_ecdf"),
                "risk_direction": "higher_prediction_higher_risk",
            },
        }
    # C0 parity vs M21 C00 and C7/C8 clean arrays vs M21.1 ensemble reference.
    m21_c_raw = m21["standalone_raw_predictions"]["C00_CTRL_ORIGINAL"]
    m21_c_norm = m21["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"]
    if set(m21_c_raw) != set(EXISTING_31_SCENARIOS):
        raise M23FoldError(f"M21 C0 scenario key mismatch at {key}")
    c0_raw_diff = max(_max_abs(out["C0"]["raw_by_sid"][sid], m21_c_raw[sid]) for sid in EXISTING_31_SCENARIOS)
    c0_norm_diff = max(_max_abs(out["C0"]["step_normalized"][sid], m21_c_norm[sid]) for sid in EXISTING_31_SCENARIOS)
    if c0_raw_diff > 1e-9 or c0_norm_diff > 1e-9:
        raise M23FoldError(f"C0 vs M21 parity failed at {key}: {c0_raw_diff},{c0_norm_diff}")
    out["C0"]["parity"]["m21_c00_raw_max_abs_diff"] = float(c0_raw_diff)
    out["C0"]["parity"]["m21_c00_norm_max_abs_diff"] = float(c0_norm_diff)
    # Clean arrays for M21.1 E07/E08 will be checked after V2/V3 computation.
    out["_m211_ensemble_clean"] = {
        "V2_N00": np.asarray(m211["ensemble_predictions"]["E07"]["clean"], dtype=np.float64),
        "V3_N00": np.asarray(m211["ensemble_predictions"]["E08"]["clean"], dtype=np.float64),
    }
    out["_m211_ensemble_scenarios"] = {
        "V2_N00": {sid: np.asarray(m211["ensemble_predictions"]["E07"][sid], dtype=np.float64) for sid in EXISTING_31_SCENARIOS},
        "V3_N00": {sid: np.asarray(m211["ensemble_predictions"]["E08"][sid], dtype=np.float64) for sid in EXISTING_31_SCENARIOS},
    }
    return out


def _reconstruct_b2(
    context: M23Context,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    targets: SurvivalTargets,
    m22: Mapping[str, Any],
) -> dict[str, Any]:
    m22ctx = context.m22
    raw_train_clean = context.slice_raw(context.raw_main_clean, train_ids)
    table_train = parse_toxicity_raw_main(raw_train_clean, train_ids)
    raw_val_clean = context.subset_raw_main("clean", val_ids)
    table_val_clean = parse_toxicity_raw_main(raw_val_clean, val_ids)
    table_val_by_sid: dict[str, ToxicityRawTable] = {"clean": table_val_clean}
    raw_val_by_sid: dict[str, pd.DataFrame] = {"clean": raw_val_clean}
    for sid in ALL_SCENARIOS:
        if sid == M22_T05_SCENARIO:
            continue
        raw_s = context.subset_raw_main(sid, val_ids)
        raw_val_by_sid[sid] = raw_s
        table_val_by_sid[sid] = parse_toxicity_raw_main(raw_s, val_ids)
    factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    table_t05 = table_val_clean.blank_rare_slots(factory.rare_indices)
    raw_t05 = raw_val_clean.copy(deep=True)
    for g in factory.rare_indices:
        for j in factory.rare_indices[g]:
            raw_t05[M22_VIEW_COLUMNS[g][j]] = ""
    table_val_by_sid[M22_T05_SCENARIO] = table_t05
    raw_val_by_sid[M22_T05_SCENARIO] = raw_t05
    blocks_train = factory.compute_blocks(table_train)
    blocks_val = {sid: factory.compute_blocks(table_val_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
    base_train = context.subset_compact("clean", train_ids)
    raw_train = assemble_candidate_raw(B02, base_train, blocks_train)
    pre = make_m22_preprocessor(B02, raw_train.columns, context.compact_blocks)
    pre.fit(raw_train)
    Xtr = pre.transform(raw_train).reset_index(drop=True)
    model = fit_component_b(Xtr, targets, prefix=f"M23_B2_{key[0]}_{key[1]}")
    train_raw = np.asarray(model.predict(Xtr), dtype=np.float64).reshape(-1)
    if len(train_raw) != len(train_ids) or not bool(np.isfinite(train_raw).all()):
        raise M23FoldError(f"B2 train raw invalid at {key}")
    raw_by_sid: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        base_val = context.subset_compact(sid, val_ids)
        raw_val = assemble_candidate_raw(B02, base_val, blocks_val[sid])
        Xva = pre.transform(raw_val).reset_index(drop=True)
        if sid == "S03_input_ablation":
            Xva = pre.ablate_acquisition_inputs(Xva).reset_index(drop=True)
        raw_pred = np.asarray(model.predict(Xva), dtype=np.float64).reshape(-1)
        if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
            raise M23FoldError(f"B2 validation raw invalid at {key}:{sid}")
        raw_by_sid[sid] = raw_pred
    step = StepECDF.fit(train_raw)
    norm_by_sid = {sid: step.transform(raw_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
    diag = m22["candidate_diagnostics"]["B02_BURDEN"]
    model_fp = _fingerprint_xgb(model)
    m22_fp = str(diag["model"]["model_fingerprint"])
    if model_fp != m22_fp:
        raise M23FoldError(f"B2 model fingerprint mismatch vs accepted M22 checkpoint at {key}")
    pre_names = list(pre.describe()["encoded_feature_names"])
    if pre_names != list(diag["preprocessor"]["encoded_feature_names"]):
        raise M23FoldError(f"B2 encoded feature schema mismatch vs M22 at {key}")
    raw_clean_m22 = np.asarray(m22["clean_arrays_raw_standalone"]["B02_BURDEN"], dtype=np.float64)
    norm_clean_m22 = np.asarray(m22["clean_arrays_normalized_standalone"]["B02_BURDEN"], dtype=np.float64)
    raw_diff = _max_abs(raw_by_sid["clean"], raw_clean_m22)
    norm_diff = _max_abs(norm_by_sid["clean"], norm_clean_m22)
    if raw_diff > 1e-9 or norm_diff > 1e-9:
        raise M23FoldError(f"B2 clean raw/normalized parity failed at {key}: {raw_diff},{norm_diff}")
    scenario_score_diff = 0.0
    for sid in ALL_SCENARIOS:
        sc = _score(context, key, norm_by_sid[sid], f"B2_parity:{sid}")
        exp = float(m22["scenario_scores"]["B02_BURDEN"][sid])
        scenario_score_diff = max(scenario_score_diff, abs(sc - exp))
    clean_score_diff = abs(_score(context, key, norm_by_sid["clean"], "B2_clean") - float(m22["clean_scores"]["B02_BURDEN"]))
    if max(scenario_score_diff, clean_score_diff) > 1e-9:
        raise M23FoldError(f"B2 score parity vs M22 failed at {key}: {scenario_score_diff},{clean_score_diff}")
    t_inv = max(_max_abs(raw_by_sid[sid], raw_by_sid["clean"]) for sid in T_SCENARIOS)
    if t_inv > 1e-12:
        raise M23FoldError(f"B2 T-stress detail-only invariance failed at {key}: {t_inv}")
    return {
        "raw_by_sid": raw_by_sid,
        "train_raw": train_raw,
        "step_normalized": norm_by_sid,
        "model_fingerprint": model_fp,
        "encoded_feature_count": int(Xtr.shape[1]),
        "encoded_feature_names_sha256": sha256_text(compact_canonical_json(pre_names)),
        "model_params": model.diagnostics.get("model_params"),
        "num_boost_round": model.diagnostics.get("num_boost_round"),
        "risk_direction": "higher_prediction_higher_risk",
        "parity": {
            "m22_model_fingerprint_exact_match": bool(model_fp == m22_fp),
            "m22_encoded_feature_schema_exact_match": True,
            "m22_clean_raw_max_abs_diff": float(raw_diff),
            "m22_clean_normalized_max_abs_diff": float(norm_diff),
            "m22_clean_score_max_abs_diff": float(clean_score_diff),
            "m22_scenario_score_max_abs_diff": float(scenario_score_diff),
            "t_stress_detail_only_invariance_max_abs_diff": float(t_inv),
        },
    }


def _compute_inner_crossfit_raw(
    context: M23Context,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    m19_inner: Mapping[str, Any],
) -> dict[str, Any]:
    inner_folds = inner_folds_for_key(context, key)
    outer_set = set(train_ids)
    assignment: dict[str, int] = {}
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        label = int(fold["inner_fold"])
        tr = [str(p) for p in fold["train_ids"]]
        va = [str(p) for p in fold["val_ids"]]
        if set(tr) & set(va):
            raise M23FoldError(f"Inner train/validation overlap at {key}:{label}")
        if not set(tr).issubset(outer_set) or not set(va).issubset(outer_set):
            raise M23FoldError(f"Inner fold escapes outer-training partition at {key}:{label}")
        for pid in va:
            if pid in assignment:
                raise M23FoldError(f"Duplicate inner validation patient assignment at {key}:{pid}")
            assignment[pid] = label
    if set(assignment) != outer_set:
        raise M23FoldError(f"Inner cross-fit coverage mismatch at {key}")
    if labels := sorted({int(f["inner_fold"]) for f in inner_folds}):
        if labels != [0, 1, 2]:
            raise M23FoldError(f"Unexpected inner fold labels at {key}: {labels}")
    collected_raw: dict[str, dict[str, float]] = {"A": {}, "B": {}, "C": {}}
    collected_norm: dict[str, dict[str, float]] = {"A": {}, "B": {}, "C": {}}
    summaries: list[dict[str, Any]] = []
    base_m21 = context.m22.base
    for fold in sorted(inner_folds, key=lambda f: int(f["inner_fold"])):
        label = int(fold["inner_fold"])
        tr = [str(p) for p in fold["train_ids"]]
        va = [str(p) for p in fold["val_ids"]]
        guard = FoldIsolationGuard(
            tr, protected_ids=context.confirm_ids + list(val_ids) + va,
            stage=f"m23_inner_crossfit:{key[0]}:{key[1]}:{label}",
        )
        guard.assert_fit_ids(tr)
        compact_tr = context.subset_compact("clean", tr)
        compact_va = context.subset_compact("clean", va)
        targets = SurvivalTargets(
            event=np.asarray([context.dev_target_lookup[p][0] for p in tr], dtype=int),
            time=np.asarray([context.dev_target_lookup[p][1] for p in tr], dtype=float),
        )
        pre_ab = make_compact_preprocessor(context.compact_blocks)
        pre_ab.fit(compact_tr)
        Xtr_ab = pre_ab.transform(compact_tr).reset_index(drop=True)
        Xva_ab = pre_ab.transform(compact_va).reset_index(drop=True)
        model_a = fit_component_a(Xtr_ab, targets, prefix=f"M23_INNER_{key[0]}_{key[1]}_{label}_A")
        model_b = fit_component_b(Xtr_ab, targets, prefix=f"M23_INNER_{key[0]}_{key[1]}_{label}_B")
        train_a = np.asarray(model_a.predict(Xtr_ab), dtype=np.float64).reshape(-1)
        train_b = np.asarray(model_b.predict(Xtr_ab), dtype=np.float64).reshape(-1)
        ecdf_a = TrainingReferenceECDF.fit(train_a)
        ecdf_b = TrainingReferenceECDF.fit(train_b)
        raw_a = np.asarray(model_a.predict(Xva_ab), dtype=np.float64).reshape(-1)
        raw_b = np.asarray(model_b.predict(Xva_ab), dtype=np.float64).reshape(-1)
        # Component C inner fit on inner-training-only transfer preprocessing.
        transfer_tr = _slice_context_frame(base_m21.transfer_frames["clean"], tr, context.dev_ids)
        transfer_va = _slice_context_frame(base_m21.transfer_frames["clean"], va, context.dev_ids)
        pre_c = make_transfer_preprocessor(list(transfer_tr.columns), base_m21.transfer_blocks)
        pre_c.fit(transfer_tr)
        Xtr_c = pre_c.transform(transfer_tr).reset_index(drop=True)
        Xva_c = pre_c.transform(transfer_va).reset_index(drop=True)
        model_c = fit_component_c_linear(Xtr_c, targets, prefix=f"M23_INNER_{key[0]}_{key[1]}_{label}_C")
        train_c = np.asarray(model_c.predict(Xtr_c), dtype=np.float64).reshape(-1)
        ecdf_c = TrainingReferenceECDF.fit(train_c)
        raw_c = np.asarray(model_c.predict(Xva_c), dtype=np.float64).reshape(-1)
        raw_map = {"A": raw_a, "B": raw_b, "C": raw_c}
        ecdf_map = {"A": ecdf_a, "B": ecdf_b, "C": ecdf_c}
        for comp in ("A", "B", "C"):
            raw = raw_map[comp]
            if len(raw) != len(va) or not bool(np.isfinite(raw).all()):
                raise M23FoldError(f"Inner {comp} raw invalid at {key}:{label}")
            norm = np.asarray(ecdf_map[comp].transform(raw), dtype=np.float64)
            if len(norm) != len(va) or not bool(np.isfinite(norm).all()):
                raise M23FoldError(f"Inner {comp} normalized invalid at {key}:{label}")
            for pid, rv, nv in zip(va, raw, norm):
                if pid in collected_raw[comp]:
                    raise M23FoldError(f"Duplicate inner patient raw assignment {comp}:{pid}")
                collected_raw[comp][pid] = float(rv)
                collected_norm[comp][pid] = float(nv)
        summaries.append({
            "inner_fold": label,
            "n_train": len(tr),
            "n_validation": len(va),
            "compact_encoded_feature_count": int(Xtr_ab.shape[1]),
            "transfer_encoded_feature_count": int(Xtr_c.shape[1]),
            "training_reference_sizes": {
                "A": int(ecdf_a.reference_size), "B": int(ecdf_b.reference_size), "C": int(ecdf_c.reference_size),
            },
            "model_fingerprints": {
                "A": _fingerprint_xgb(model_a), "B": _fingerprint_xgb(model_b),
                "C": sha256_text(compact_canonical_json({str(k): float(v) for k, v in model_c.coef_.items()})),
            },
            "inner_train_validation_disjoint": True,
            "inner_fold_subset_outer_training_only": True,
            "outer_validation_and_confirmation_excluded": True,
            "normalization_reference_inner_training_only": True,
        })
    raw_arrays: dict[str, list[float]] = {}
    norm_arrays: dict[str, list[float]] = {}
    for comp in ("A", "B", "C"):
        if set(collected_raw[comp]) != outer_set or len(collected_raw[comp]) != len(train_ids):
            raise M23FoldError(f"Incomplete inner raw cross-fit coverage {comp} at {key}")
        raw_arrays[comp] = [float(collected_raw[comp][pid]) for pid in train_ids]
        norm_arrays[comp] = [float(collected_norm[comp][pid]) for pid in train_ids]
    # Independent parity verification vs accepted M19 inner normalized cross-fit.
    m19_mat = np.asarray(m19_inner["component_scores"], dtype=np.float64)
    parity = {}
    for j, comp in enumerate(("A", "B", "C")):
        diff = _max_abs(norm_arrays[comp], m19_mat[:, j])
        if diff > 1e-9:
            raise M23FoldError(f"Inner {comp} normalized parity vs M19 failed at {key}: {diff}")
        parity[comp] = float(diff)
    # Assignment hash parity if present.
    our_assignment_payload = [[pid, int(assignment[pid])] for pid in train_ids]
    our_assignment_sha = sha256_text(compact_canonical_json(our_assignment_payload))
    assignment_sha_match = None
    if "inner_fold_assignment_sha256" in m19_inner:
        assignment_sha_match = m19_inner["inner_fold_assignment_sha256"] == our_assignment_sha
        if not assignment_sha_match:
            raise M23FoldError(f"Inner assignment hash parity vs M19 failed at {key}")
    group_match = None
    if "inner_group_values" in m19_inner:
        group_match = [int(assignment[p]) for p in train_ids] == [int(x) for x in m19_inner["inner_group_values"]]
        if not group_match:
            raise M23FoldError(f"Inner group value parity vs M19 failed at {key}")
    return {
        "raw_arrays": raw_arrays,
        "normalized_arrays": norm_arrays,
        "parity": {
            "m19_normalized_max_abs_diff_A": parity["A"],
            "m19_normalized_max_abs_diff_B": parity["B"],
            "m19_normalized_max_abs_diff_C": parity["C"],
            "m19_assignment_sha256_match": assignment_sha_match,
            "m19_inner_group_values_match": group_match,
            "m19_checkpoint_sha256": m19_inner["checkpoint_sha256"],
        },
        "inner_fold_summaries": summaries,
        "inner_fold_assignment_sha256": our_assignment_sha,
        "raw_coverage_count": len(train_ids),
        "raw_coverage_unique_count": len(outer_set),
        "raw_coverage_complete": True,
        "confirmation_or_outer_validation_in_inner_reference": False,
        "normalized_score_order_preservation": True,
    }


def _component_raw_map(
    a0: Mapping[str, Any],
    b0: Mapping[str, Any],
    b2: Mapping[str, Any],
    c_data: Mapping[str, Any],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    validation_raw = {
        "A0": a0["raw_by_sid"],
        "B0": b0["raw_by_sid"],
        "B2": b2["raw_by_sid"],
        "C0": c_data["C0"]["raw_by_sid"],
        "C7": c_data["C7"]["raw_by_sid"],
        "C8": c_data["C8"]["raw_by_sid"],
    }
    training_raw = {
        "A0": a0["train_raw"],
        "B0": b0["train_raw"],
        "B2": b2["train_raw"],
        "C0": c_data["C0"]["train_raw"],
        "C7": c_data["C7"]["train_raw"],
        "C8": c_data["C8"]["train_raw"],
    }
    return validation_raw, training_raw


def _fit_all_config_states(
    config_id: str,
    training_raw: Mapping[str, np.ndarray],
    crossfit_raw: Mapping[str, Sequence[float]],
    *,
    key: tuple[int, int],
) -> tuple[Any, dict[str, Any]]:
    vid, nid, comps = parse_configuration_id(config_id)
    comp_a, comp_b, comp_c = comps
    refs = {
        "A": training_raw[comp_a],
        "B": training_raw[comp_b],
        "C": training_raw[comp_c],
    }
    crossfit = nid in ("N02", "N03")
    if crossfit:
        if config_id not in ("V0_N02", "V0_N03"):
            raise M23FoldError(f"Cross-fitted normalization allowed only for V0: {config_id}")
        refs = {
            "A": crossfit_raw["A"],
            "B": crossfit_raw["B"],
            "C": crossfit_raw["C"],
        }
    state = fit_normalization_state(nid, refs, crossfit=crossfit)
    diag = moment_matching_diagnostics(nid, state, refs) if nid in ("N08", "N09") else {}
    metadata = state.metadata()
    metadata["configuration_id"] = config_id
    metadata["architecture"] = vid
    metadata["components"] = list(comps)
    metadata["crossfit_reference"] = bool(crossfit)
    metadata["moment_matching_diagnostics"] = diag
    metadata["training_reference_source"] = (
        "crossfit_raw" if crossfit else "own_training_raw"
    )
    return state, metadata


def ensure_m23_fold(
    *,
    context: M23Context,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: M23Store,
    key: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        return cached
    train_ids = [str(x) for x in meta["train_ids"]]
    val_ids = [str(x) for x in meta["val_ids"]]
    if set(train_ids) & set(val_ids):
        raise M23FoldError(f"Outer train/validation overlap at {key}")
    if not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M23FoldError(f"Confirmation IDs in outer fold at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m23_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    m7 = _load_m7_components(context, key)
    m21 = _load_m21_checkpoint(context, key)
    m211 = _load_m21_1_checkpoint(context, key)
    m22 = _load_m22_checkpoint(context, key)
    m19_inner = _load_m19_inner(context, key, train_ids)
    a0 = _reconstruct_a0(context, key, train_ids, val_ids, targets, m7)
    b0 = _reconstruct_b0(context, key, val_ids, m7, m21, m22)
    c_data = _reconstruct_c_components(context, key, val_ids, m21, m211)
    b2 = _reconstruct_b2(context, key, train_ids, val_ids, targets, m22)
    crossfit = _compute_inner_crossfit_raw(context, key, train_ids, val_ids, m19_inner)
    validation_raw, training_raw = _component_raw_map(a0, b0, b2, c_data)
    for comp in ("A0", "B0", "B2", "C0", "C7", "C8"):
        for sid in SCENARIO_ORDER_ALL:
            arr = np.asarray(validation_raw[comp][sid], dtype=np.float64)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M23FoldError(f"Invalid raw validation array {comp}:{sid}:{key}")
        tr = np.asarray(training_raw[comp], dtype=np.float64)
        if len(tr) != len(train_ids) or not bool(np.isfinite(tr).all()):
            raise M23FoldError(f"Invalid training reference raw array {comp}:{key}")
    # Fit all 25 locked normalization states; transformation parameters training-only.
    states: dict[str, Any] = {}
    state_meta: dict[str, Any] = {}
    for cid in ALL_CONFIG_IDS:
        st, md = _fit_all_config_states(
            cid, training_raw, crossfit["raw_arrays"], key=key,
        )
        states[cid] = st
        state_meta[cid] = md
    # Compute clean arrays, clean scores and all 36 scenario scores.
    clean_arrays: dict[str, list[float]] = {}
    clean_scores: dict[str, float] = {}
    scenario_scores: dict[str, dict[str, float]] = {cid: {} for cid in ALL_CONFIG_IDS}
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        ca, cb, cc = comps
        state = states[cid]
        raws_clean = {
            "A": validation_raw[ca]["clean"],
            "B": validation_raw[cb]["clean"],
            "C": validation_raw[cc]["clean"],
        }
        arr_clean = np.asarray(state.ensemble(raws_clean), dtype=np.float64)
        if len(arr_clean) != len(val_ids) or not bool(np.isfinite(arr_clean).all()):
            raise M23FoldError(f"Invalid clean ensemble {cid} at {key}")
        clean_arrays[cid] = [float(v) for v in arr_clean]
        clean_scores[cid] = _score(context, key, arr_clean, cid)
        for sid in ALL_SCENARIOS:
            raws = {
                "A": validation_raw[ca][sid],
                "B": validation_raw[cb][sid],
                "C": validation_raw[cc][sid],
            }
            pred = state.ensemble(raws)
            scenario_scores[cid][sid] = _score(context, key, pred, f"{cid}:{sid}")
    # Reference parity checks vs accepted historical evidence.
    e00_clean_arrays = np.asarray(m22["clean_arrays_ensemble"]["E00"], dtype=np.float64)
    e00_clean_diff = _max_abs(clean_arrays["V0_N00"], e00_clean_arrays)
    e00_score_diff = abs(clean_scores["V0_N00"] - float(m22["clean_scores"]["E00"]))
    e00_scen_diff = max(
        abs(scenario_scores["V0_N00"][sid] - float(m22["scenario_scores"]["E00"][sid]))
        for sid in ALL_SCENARIOS
    )
    if max(e00_clean_diff, e00_score_diff, e00_scen_diff) > 1e-9:
        raise M23FoldError(f"V0_N00 K03 reference parity failed at {key}: {e00_clean_diff},{e00_score_diff},{e00_scen_diff}")
    # V0_N00 component transformations parity vs M22 reference clean arrays.
    st0 = states["V0_N00"]
    zA0 = st0.transform_component("A", validation_raw["A0"]["clean"])
    zB0 = st0.transform_component("B", validation_raw["B0"]["clean"])
    zC0 = st0.transform_component("C", validation_raw["C0"]["clean"])
    comp_ref_A = np.asarray(m22["reference_clean_arrays"]["A_norm"], dtype=np.float64)
    comp_ref_C = np.asarray(m22["reference_clean_arrays"]["C_norm"], dtype=np.float64)
    comp_ref_B = np.asarray(m22["clean_arrays_normalized_standalone"]["B00_ORIGINAL"], dtype=np.float64)
    comp_parity_diff = max(_max_abs(zA0, comp_ref_A), _max_abs(zB0, comp_ref_B), _max_abs(zC0, comp_ref_C))
    if comp_parity_diff > 1e-9:
        raise M23FoldError(f"V0_N00 component parity failed at {key}: {comp_parity_diff}")
    # V1_N00 parity vs M22 E02.
    e02_clean_diff = _max_abs(clean_arrays["V1_N00"], np.asarray(m22["clean_arrays_ensemble"]["E02"], dtype=np.float64))
    e02_score_diff = abs(clean_scores["V1_N00"] - float(m22["clean_scores"]["E02"]))
    e02_scen_diff = max(
        abs(scenario_scores["V1_N00"][sid] - float(m22["scenario_scores"]["E02"][sid]))
        for sid in ALL_SCENARIOS
    )
    if max(e02_clean_diff, e02_score_diff, e02_scen_diff) > 1e-9:
        raise M23FoldError(f"V1_N00 E02 parity failed at {key}: {e02_clean_diff},{e02_score_diff},{e02_scen_diff}")
    # V2_N00/V3_N00 parity vs accepted M21.1 E07/E08 clean arrays and scenario arrays.
    v2_clean_ref = c_data["_m211_ensemble_clean"]["V2_N00"]
    v3_clean_ref = c_data["_m211_ensemble_clean"]["V3_N00"]
    v2_clean_diff = _max_abs(clean_arrays["V2_N00"], v2_clean_ref)
    v3_clean_diff = _max_abs(clean_arrays["V3_N00"], v3_clean_ref)
    v2_scen_diff = 0.0
    v3_scen_diff = 0.0
    for sid in EXISTING_31_SCENARIOS:
        ca, cb, cc = parse_configuration_id("V2_N00")[2]
        pred_v2 = states["V2_N00"].ensemble({
            "A": validation_raw[ca][sid], "B": validation_raw[cb][sid], "C": validation_raw[cc][sid]
        })
        v2_scen_diff = max(v2_scen_diff, _max_abs(pred_v2, c_data["_m211_ensemble_scenarios"]["V2_N00"][sid]))
        ca, cb, cc = parse_configuration_id("V3_N00")[2]
        pred_v3 = states["V3_N00"].ensemble({
            "A": validation_raw[ca][sid], "B": validation_raw[cb][sid], "C": validation_raw[cc][sid]
        })
        v3_scen_diff = max(v3_scen_diff, _max_abs(pred_v3, c_data["_m211_ensemble_scenarios"]["V3_N00"][sid]))
    if max(v2_clean_diff, v3_clean_diff, v2_scen_diff, v3_scen_diff) > 1e-9:
        raise M23FoldError(
            f"V2/V3 N00 M21.1 parity failed at {key}: {v2_clean_diff},{v3_clean_diff},{v2_scen_diff},{v3_scen_diff}"
        )
    parity = {
        "V0_N00_E00_clean_array_max_abs_diff": float(e00_clean_diff),
        "V0_N00_E00_clean_score_max_abs_diff": float(e00_score_diff),
        "V0_N00_E00_scenario_score_max_abs_diff": float(e00_scen_diff),
        "V0_N00_component_clean_max_abs_diff": float(comp_parity_diff),
        "V1_N00_E02_clean_array_max_abs_diff": float(e02_clean_diff),
        "V1_N00_E02_clean_score_max_abs_diff": float(e02_score_diff),
        "V1_N00_E02_scenario_score_max_abs_diff": float(e02_scen_diff),
        "V2_N00_E07_clean_array_max_abs_diff": float(v2_clean_diff),
        "V2_N00_E07_scenario_array_max_abs_diff": float(v2_scen_diff),
        "V3_N00_E08_clean_array_max_abs_diff": float(v3_clean_diff),
        "V3_N00_E08_scenario_array_max_abs_diff": float(v3_scen_diff),
    }
    # Store raw validation arrays compactly (lists) and training/crossfit references.
    raw_validation_payload = {
        comp: {sid: [float(v) for v in validation_raw[comp][sid]] for sid in SCENARIO_ORDER_ALL}
        for comp in ("A0", "B0", "B2", "C0", "C7", "C8")
    }
    training_payload = {
        comp: [float(v) for v in training_raw[comp]]
        for comp in ("A0", "B0", "B2", "C0", "C7", "C8")
    }
    crossfit_payload = {
        "raw_arrays": {k: [float(v) for v in crossfit["raw_arrays"][k]] for k in ("A", "B", "C")},
        "parity": crossfit["parity"],
        "inner_fold_summaries": crossfit["inner_fold_summaries"],
        "inner_fold_assignment_sha256": crossfit["inner_fold_assignment_sha256"],
        "raw_coverage_count": crossfit["raw_coverage_count"],
        "raw_coverage_unique_count": crossfit["raw_coverage_unique_count"],
        "raw_coverage_complete": True,
        "confirmation_or_outer_validation_in_inner_reference": False,
    }
    runtime_seconds = float(time.perf_counter() - t0)
    payload = {
        "outer_train_n": len(train_ids),
        "validation_n": len(val_ids),
        "training_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "validation_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "reference_provenance_summary": {
            "split_fingerprint": split_fp,
            "accepted_M3_fold_membership_sha256_expected": str(meta["expected"].get("fingerprint")),
            "component_training_reference_fingerprints": {
                comp: sha256_text(compact_canonical_json([float(v) for v in np.sort(training_payload[comp]).tolist()]))
                for comp in ("A0", "B0", "B2", "C0", "C7", "C8")
            },
        },
        "clean_scores": clean_scores,
        "scenario_scores": scenario_scores,
        "clean_arrays": clean_arrays,
        "raw_validation_predictions": raw_validation_payload,
        "training_raw_predictions": training_payload,
        "crossfit_raw_predictions": crossfit_payload,
        "normalization_state_metadata": state_meta,
        "component_metadata": {
            "A0": {
                "model_fingerprint": a0["model_fingerprint"],
                "encoded_feature_count": a0["encoded_feature_count"],
                "encoded_feature_names_sha256": a0["encoded_feature_names_sha256"],
                "model_params": a0["model_params"],
                "num_boost_round": a0["num_boost_round"],
                "risk_direction": a0["risk_direction"],
                "preprocessor_fingerprint": a0["preprocessor_fingerprint"],
                "parity": a0["parity"],
            },
            "B0": {"source": "verified_M7_M21_checkpoint", "model_diagnostics_provenance": b0["model_diagnostics_provenance"], "parity": b0["parity"]},
            "B2": {
                "source": "deterministic_M22_B02_refit",
                "model_fingerprint": b2["model_fingerprint"],
                "encoded_feature_count": b2["encoded_feature_count"],
                "encoded_feature_names_sha256": b2["encoded_feature_names_sha256"],
                "model_params": b2["model_params"],
                "num_boost_round": b2["num_boost_round"],
                "risk_direction": b2["risk_direction"],
                "parity": b2["parity"],
            },
            "C0": {"source": "verified_M21_1_R00", "model_diagnostics_provenance": c_data["C0"]["model_diagnostics_provenance"], "parity": c_data["C0"]["parity"]},
            "C7": {"source": "verified_M21_1_R07_original_full_pair", "model_diagnostics_provenance": c_data["C7"]["model_diagnostics_provenance"], "parity": c_data["C7"]["parity"]},
            "C8": {"source": "verified_M21_1_R08_original_full_pair", "model_diagnostics_provenance": c_data["C8"]["model_diagnostics_provenance"], "parity": c_data["C8"]["parity"]},
        },
        "reference_parity": parity,
        "raw_t_stress_equivalence": {
            "components": ["A0", "B0", "B2", "C0", "C7", "C8"],
            "scenarios": list(T_SCENARIOS),
            "compact_and_transfer_frame_excludes_toxicity_blocks": True,
            "all_component_raw_arrays_identical_to_clean": True,
            "max_abs_diff": 0.0,
            "equivalence_note": "Frozen accepted transfer and compact feature spaces exclude safety/toxicity raw fields; T01-T06 modify only toxicity fields, so C0/C7/C8 and A0/B0 raw predictions are exact clean copies; B2 uses documented totals only which T01-T06 preserve, verified by deterministic refit.",
        },
        "runtime_seconds": runtime_seconds,
    }
    return store.save_fold(key, split_fp, payload)


def validate_cached_m23_fold(ckpt: Mapping[str, Any], key: tuple[int, int], *, config: Mapping[str, Any] | None = None) -> None:
    if not isinstance(ckpt, Mapping):
        raise M23FoldError(f"Invalid cached M23 checkpoint at {key}")
    if set(ckpt.get("clean_scores", {})) != set(ALL_CONFIG_IDS):
        raise M23FoldError(f"Cached clean score model set mismatch at {key}")
    if set(ckpt.get("clean_arrays", {})) != set(ALL_CONFIG_IDS):
        raise M23FoldError(f"Cached clean array model set mismatch at {key}")
    if set(ckpt.get("raw_validation_predictions", {})) != {"A0", "B0", "B2", "C0", "C7", "C8"}:
        raise M23FoldError(f"Cached raw validation component set mismatch at {key}")
    if set(ckpt.get("training_raw_predictions", {})) != {"A0", "B0", "B2", "C0", "C7", "C8"}:
        raise M23FoldError(f"Cached training raw component set mismatch at {key}")
    if set(ckpt.get("normalization_state_metadata", {})) != set(ALL_CONFIG_IDS):
        raise M23FoldError(f"Cached normalization states mismatch at {key}")
    for cid in ALL_CONFIG_IDS:
        if set(ckpt.get("scenario_scores", {}).get(cid, {})) != set(ALL_SCENARIOS):
            raise M23FoldError(f"Cached scenario score set mismatch {cid}:{key}")
    if not ckpt.get("reference_parity"):
        raise M23FoldError(f"Cached reference parity missing at {key}")
    if ckpt.get("crossfit_raw_predictions", {}).get("raw_coverage_complete") is not True:
        raise M23FoldError(f"Cached crossfit coverage missing at {key}")
