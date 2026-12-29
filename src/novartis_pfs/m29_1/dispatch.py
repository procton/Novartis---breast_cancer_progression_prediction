"""Fail-closed explicit scenario input resolution and corrected M29.1 prediction dispatch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m22.config import T05_SCENARIO as M22_T05_SCENARIO, VIEW_COLUMNS as M22_VIEW_COLUMNS
from novartis_pfs.m29.config import (
    CTRL_ID, PANEL_IDS, REF_ID, T01_ID, T02_C7_ID, T02_ID, T03_ID, T04_ID,
    T05_ID, T06_ID,
)
from novartis_pfs.m29.context import compact_neutral, slice_frame_by_ids, transfer_t01, transfer_t02
from novartis_pfs.m29.models import apply_ecdf, predict_neutral_ab, predict_neutral_c7
from novartis_pfs.m29.reference import array_fingerprint

from .config import sha256_text


class M29_1DispatchError(RuntimeError):
    """Missing, unknown, misaligned or provenance-inconsistent scenario inputs."""


REQUIRED_FRAME_KEYS = ("compact", "transfer_p3", "raw_main", "categorical")


@dataclass(frozen=True)
class ResolvedScenarioInputs:
    scenario_id: str
    query_ids: tuple[str, ...]
    compact: pd.DataFrame
    transfer_p3: pd.DataFrame
    raw_main: pd.DataFrame
    categorical: pd.DataFrame
    provenance: str
    fingerprints: Mapping[str, str]


def _frame_content_hash(frame: pd.DataFrame) -> str:
    columns = [str(c) for c in frame.columns]
    try:
        arr = frame.to_numpy(dtype=np.float64)
        safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
        payload = str(arr.shape) + "|" + "\n".join(columns) + "|" + safe.tobytes().hex()
    except Exception:
        payload = str(frame.shape) + "|" + "\n".join(columns) + "|" + frame.astype(str).to_json(orient="split")
    return sha256_text(payload)


def _validate_frame_columns(frame: pd.DataFrame, expected: Sequence[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise M29_1DispatchError(f"{label} is not a DataFrame")
    cols = [str(c) for c in frame.columns]
    exp = [str(c) for c in expected]
    if cols != exp:
        missing = [c for c in exp if c not in cols]
        extra = [c for c in cols if c not in exp]
        raise M29_1DispatchError(
            f"{label} feature-view provenance mismatch: missing={missing[:5]} extra={extra[:5]} order_equal={cols==exp}"
        )


def _validate_query_alignment(frame: pd.DataFrame, query_ids: Sequence[str], label: str) -> None:
    qids = [str(p) for p in query_ids]
    if len(frame) != len(qids):
        raise M29_1DispatchError(f"{label} row count mismatch: {len(frame)} != {len(qids)}")
    if "USUBJID" in frame.columns:
        got = [str(v) for v in frame["USUBJID"].tolist()]
        if got != qids:
            raise M29_1DispatchError(f"{label} patient ordering/membership mismatch")
    if len(qids) != len(set(qids)):
        raise M29_1DispatchError("Duplicate query patient identifiers")


def resolve_scenario_inputs(
    context: Any,
    scenario_id: str,
    query_ids: Sequence[str],
    *,
    explicit_frames: Mapping[str, pd.DataFrame] | None = None,
    allow_explicit_overrides: bool = False,
) -> ResolvedScenarioInputs:
    """Resolve and validate explicit scenario frames; never silently use clean for a stress."""
    sid = str(scenario_id)
    qids = tuple(str(p) for p in query_ids)
    if not qids or len(qids) != len(set(qids)):
        raise M29_1DispatchError("Query IDs empty or duplicated")
    if explicit_frames is not None:
        if sid != "clean":
            raise M29_1DispatchError("Explicit override frames are only permitted for clean diagnostic perturbations")
        if not allow_explicit_overrides:
            raise M29_1DispatchError("Explicit frame overrides require allow_explicit_overrides=True")
        missing_keys = [k for k in REQUIRED_FRAME_KEYS if k not in explicit_frames]
        if missing_keys:
            raise M29_1DispatchError(f"Explicit scenario inputs missing required keys: {missing_keys}")
        src_frames = explicit_frames
        provenance = "explicit_clean_diagnostic_frames"
    else:
        if sid not in context.frames:
            raise M29_1DispatchError(f"Unknown scenario identifier: {sid}")
        src_frames = context.frames[sid]
        missing_keys = [k for k in REQUIRED_FRAME_KEYS if k not in src_frames]
        if missing_keys:
            raise M29_1DispatchError(f"Context scenario {sid} missing required views: {missing_keys}")
        provenance = f"context.frames[{sid}]"
    compact_full = src_frames["compact"]
    transfer_full = src_frames["transfer_p3"]
    raw_full = src_frames["raw_main"]
    cat_full = src_frames["categorical"]
    _validate_frame_columns(compact_full, context.compact_columns, f"{sid}:compact")
    _validate_frame_columns(transfer_full, context.transfer_columns, f"{sid}:transfer_p3")
    _validate_frame_columns(cat_full, context.categorical_columns, f"{sid}:categorical")
    if "USUBJID" not in raw_full.columns:
        raise M29_1DispatchError(f"{sid}:raw_main missing USUBJID")
    def _select(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        if len(frame) == len(context.dev_ids):
            out = slice_frame_by_ids(frame, qids, context.dev_ids)
        elif len(frame) == len(qids):
            out = frame.reset_index(drop=True).copy(deep=True)
        else:
            raise M29_1DispatchError(f"{label} row count matches neither full development cohort nor query cohort")
        return out.reset_index(drop=True)

    compact = _select(compact_full, f"{sid}:compact")
    transfer = _select(transfer_full, f"{sid}:transfer_p3")
    raw = _select(raw_full, f"{sid}:raw_main")
    categorical = _select(cat_full, f"{sid}:categorical")
    _validate_query_alignment(compact, qids, f"{sid}:compact")
    _validate_query_alignment(transfer, qids, f"{sid}:transfer_p3")
    _validate_query_alignment(raw, qids, f"{sid}:raw_main")
    _validate_query_alignment(categorical, qids, f"{sid}:categorical")
    if bool(np.isinf(compact.to_numpy(dtype=float)).any()) or bool(np.isinf(transfer.to_numpy(dtype=float)).any()):
        raise M29_1DispatchError(f"{sid} contains infinite raw feature values")
    fingerprints = {
        "compact": _frame_content_hash(compact),
        "transfer_p3": _frame_content_hash(transfer),
        "raw_main": _frame_content_hash(raw),
        "categorical": _frame_content_hash(categorical),
    }
    return ResolvedScenarioInputs(
        scenario_id=sid, query_ids=qids, compact=compact, transfer_p3=transfer,
        raw_main=raw, categorical=categorical, provenance=provenance,
        fingerprints=fingerprints,
    )


def predict_bundle_explicit(
    context: Any,
    bundle: Mapping[str, Any],
    *,
    scenario_id: str,
    query_ids: Sequence[str],
    ref_raw_pred: np.ndarray,
    resolved: ResolvedScenarioInputs,
) -> dict[str, Any]:
    """Corrected explicit prediction path; rejects mismatched scenario/query inputs."""
    qids = [str(p) for p in query_ids]
    if resolved.scenario_id != str(scenario_id):
        raise M29_1DispatchError("Resolved scenario id differs from requested scenario id")
    if list(resolved.query_ids) != qids:
        raise M29_1DispatchError("Resolved query IDs differ from requested query IDs")
    if resolved.provenance == f"context.frames[{scenario_id}]" and scenario_id != "clean":
        if scenario_id not in context.frames:
            raise M29_1DispatchError("Stress scenario absent from context")
    neutral_compact = compact_neutral(resolved.compact)
    ref_raw = np.asarray(ref_raw_pred, dtype=float).reshape(-1)
    if len(ref_raw) != len(qids) or not bool(np.isfinite(ref_raw).all()):
        raise M29_1DispatchError("REF raw prediction invalid for explicit scenario prediction")
    raw_main_for_ab = resolved.raw_main.copy(deep=True)
    if scenario_id == M22_T05_SCENARIO:
        # Accepted M22/M23/M29 rare-detail semantics: blank rare toxicity slots using
        # outer-training-fitted support indices before toxicity parsing.
        for g, rare_idx in bundle["ab"].tox_factory.rare_indices.items():
            for j in rare_idx:
                col = M22_VIEW_COLUMNS[g][int(j)]
                if col not in raw_main_for_ab.columns:
                    raise M29_1DispatchError(f"T05 rare toxicity column missing: {col}")
                raw_main_for_ab[col] = ""
    ab_pred = predict_neutral_ab(
        bundle["ab"], context, compact=neutral_compact, raw_main=raw_main_for_ab,
        ids=qids, scenario_tag=scenario_id,
    )
    X_compact = bundle["pre_compact"].transform(neutral_compact).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_compact = bundle["pre_compact"].ablate_acquisition_inputs(X_compact).reset_index(drop=True)
    t03 = np.asarray(bundle["t03"].predict_linear(X_compact), dtype=float)
    ctrl = np.asarray(bundle["ctrl"].predict_linear(X_compact), dtype=float)
    c7_01_raw, _ = predict_neutral_c7(
        bundle["c7_t01"], context, transfer=transfer_t01(resolved.transfer_p3),
        ids=qids, scenario_tag=scenario_id,
    )
    c7_02_raw, D02 = predict_neutral_c7(
        bundle["c7_t02"], context, transfer=transfer_t02(resolved.transfer_p3),
        ids=qids, scenario_tag=scenario_id,
    )
    t04_raw = np.asarray(bundle["t04"].predict(D02), dtype=float).reshape(-1)
    a_norm = np.asarray(ab_pred["A0_norm"], dtype=float)
    b_norm = np.asarray(ab_pred["B2_norm"], dtype=float)
    t01_raw = (a_norm + b_norm + c7_01_raw) / 3.0
    t02_raw = (a_norm + b_norm + c7_02_raw) / 3.0
    norm_t02 = apply_ecdf(bundle["ref_T02"], t02_raw)
    norm_t04 = apply_ecdf(bundle["ref_T04"], t04_raw)
    t05 = None
    if bundle.get("ref_T") is not None:
        norm_ref = apply_ecdf(bundle["ref_T"], ref_raw)
        t05 = 0.5 * norm_ref + 0.5 * norm_t02
    t06 = 0.5 * norm_t02 + 0.5 * norm_t04
    panel = {
        REF_ID: ref_raw, T01_ID: t01_raw, T02_ID: t02_raw, T03_ID: t03,
        T04_ID: t04_raw, T06_ID: t06, CTRL_ID: ctrl, T02_C7_ID: c7_02_raw,
    }
    if t05 is not None:
        panel[T05_ID] = t05
    for rid, arr in panel.items():
        if len(arr) != len(qids) or not bool(np.isfinite(arr).all()):
            raise M29_1DispatchError(f"Invalid corrected panel prediction: {rid}")
    comps = {
        "A0_norm": a_norm, "B2_norm": b_norm, "C7_T01_raw": c7_01_raw,
        "C7_T02_raw": c7_02_raw, "T02_T04_design": D02,
        "t03": t03, "ctrl": ctrl, "t02_norm": norm_t02, "t04_norm": norm_t04,
    }
    return {"panel": panel, "components": comps, "input_provenance": resolved.provenance, "input_fingerprints": dict(resolved.fingerprints)}
