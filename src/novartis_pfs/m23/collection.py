"""Collect verified M23 fold checkpoints and reconstruct normalization states."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    COMPONENT_IDS,
    SCENARIO_ORDER_ALL,
    parse_configuration_id,
)
from .normalization import fit_normalization_state, moment_matching_diagnostics


class M23CollectionError(RuntimeError):
    """M23 checkpoint collection inconsistency."""


def fit_state_from_collected(
    *,
    config_id: str,
    context: Any,
    collected: Mapping[str, Any],
    key: tuple[int, int],
) -> tuple[Any, dict[str, Any]]:
    vid, nid, comps = parse_configuration_id(config_id)
    comp_a, comp_b, comp_c = comps
    if nid in ("N02", "N03"):
        refs = {
            "A": collected["crossfit_raw"]["A"][key],
            "B": collected["crossfit_raw"]["B"][key],
            "C": collected["crossfit_raw"]["C"][key],
        }
        crossfit = True
    else:
        refs = {
            "A": collected["training_raw"][comp_a][key],
            "B": collected["training_raw"][comp_b][key],
            "C": collected["training_raw"][comp_c][key],
        }
        crossfit = False
    state = fit_normalization_state(nid, refs, crossfit=crossfit)
    meta = dict(collected["state_meta"][config_id][key])
    if meta.get("state_fingerprint") != state.fingerprint():
        raise M23CollectionError(f"Reconstructed state fingerprint mismatch {config_id}:{key}")
    md = state.metadata()
    md["configuration_id"] = config_id
    md["architecture"] = vid
    md["components"] = list(comps)
    md["crossfit_reference"] = crossfit
    md["moment_matching_diagnostics"] = (
        moment_matching_diagnostics(nid, state, refs) if nid in ("N08", "N09") else {}
    )
    return state, md


def collect_all(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]], *, reconstruct_states: bool = True) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if set(keys) != set(checkpoints):
        raise M23CollectionError("Checkpoint fold set mismatch")
    clean_scores = {cid: {} for cid in ALL_CONFIG_IDS}
    clean_arrays = {cid: {} for cid in ALL_CONFIG_IDS}
    scenario_scores = {cid: {sid: {} for sid in ALL_SCENARIOS} for cid in ALL_CONFIG_IDS}
    raw_val = {comp: {sid: {} for sid in SCENARIO_ORDER_ALL} for comp in COMPONENT_IDS}
    training_raw = {comp: {} for comp in COMPONENT_IDS}
    crossfit_raw = {c: {} for c in ("A", "B", "C")}
    state_meta = {cid: {} for cid in ALL_CONFIG_IDS}
    for key in keys:
        ck = checkpoints[key]
        val_ids = list(context.fold_index[key]["val_ids"])
        train_ids = list(context.fold_index[key]["train_ids"])
        for cid in ALL_CONFIG_IDS:
            arr = np.asarray(ck["clean_arrays"][cid], dtype=np.float64)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M23CollectionError(f"Invalid clean array {cid}:{key}")
            clean_arrays[cid][key] = arr
            clean_scores[cid][key] = float(ck["clean_scores"][cid])
            state_meta[cid][key] = dict(ck["normalization_state_metadata"][cid])
            if set(ck["scenario_scores"][cid]) != set(ALL_SCENARIOS):
                raise M23CollectionError(f"Scenario score set mismatch {cid}:{key}")
            for sid in ALL_SCENARIOS:
                scenario_scores[cid][sid][key] = float(ck["scenario_scores"][cid][sid])
        for comp in COMPONENT_IDS:
            tr = np.asarray(ck["training_raw_predictions"][comp], dtype=np.float64)
            if len(tr) != len(train_ids) or not bool(np.isfinite(tr).all()):
                raise M23CollectionError(f"Invalid training raw {comp}:{key}")
            training_raw[comp][key] = tr
            for sid in SCENARIO_ORDER_ALL:
                arr = np.asarray(ck["raw_validation_predictions"][comp][sid], dtype=np.float64)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M23CollectionError(f"Invalid raw validation {comp}:{sid}:{key}")
                raw_val[comp][sid][key] = arr
        for comp in ("A", "B", "C"):
            arr = np.asarray(ck["crossfit_raw_predictions"]["raw_arrays"][comp], dtype=np.float64)
            if len(arr) != len(train_ids) or not bool(np.isfinite(arr).all()):
                raise M23CollectionError(f"Invalid crossfit raw {comp}:{key}")
            crossfit_raw[comp][key] = arr
    collected: dict[str, Any] = {
        "keys": keys,
        "_checkpoints": checkpoints,
        "clean_scores": clean_scores,
        "clean_arrays": clean_arrays,
        "scenario_scores": scenario_scores,
        "raw_val": raw_val,
        "training_raw": training_raw,
        "crossfit_raw": crossfit_raw,
        "state_meta": state_meta,
        "states": {},
        "state_metadata": {},
    }
    if reconstruct_states:
        for key in keys:
            collected["states"][key] = {}
            collected["state_metadata"][key] = {}
            for cid in ALL_CONFIG_IDS:
                st, md = fit_state_from_collected(config_id=cid, context=context, collected=collected, key=key)
                collected["states"][key][cid] = st
                collected["state_metadata"][key][cid] = md
    return collected


def scenario_primaries_map(collected: Mapping[str, Any], key: tuple[int, int]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for cid in ALL_CONFIG_IDS:
        out[cid] = {sid: float(collected["scenario_scores"][cid][sid][key]) for sid in ALL_SCENARIOS}
    return out


def primaries_all_scenarios(collected: Mapping[str, Any], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    from .metrics import aggregate_scores
    out = {}
    for cid in ALL_CONFIG_IDS:
        out[cid] = {
            sid: float(aggregate_scores(collected["scenario_scores"][cid][sid], fold_index)["primary_c_index"])
            for sid in ALL_SCENARIOS
        }
    return out


def clean_primaries(collected: Mapping[str, Any], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    from .metrics import aggregate_scores
    return {cid: aggregate_scores(collected["clean_scores"][cid], fold_index) for cid in ALL_CONFIG_IDS}
