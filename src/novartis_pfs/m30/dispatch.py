"""Fail-closed explicit M30 scenario frame resolution and independent provenance verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m30.config import (
    M30_DATE, M30_MILESTONE, REPRESENTATION_NAMES, STRESS_STATES,
    TREATMENT_ABLATION_SCENARIO, sha256_text,
)
from novartis_pfs.m30.features import F3_COLUMNS, frame_content_hash


class M30DispatchError(RuntimeError):
    """Unknown, missing, misaligned or misrouted scenario input."""


@dataclass(frozen=True)
class ResolvedRepresentationInputs:
    scenario_id: str
    representation: str
    query_ids: tuple[str, ...]
    frame: pd.DataFrame
    provenance: str
    fingerprint: str
    columns: tuple[str, ...]


def _validate_query_ids(query_ids: Sequence[str]) -> tuple[str, ...]:
    qids = tuple(str(p) for p in query_ids)
    if not qids or len(qids) != len(set(qids)):
        raise M30DispatchError("Query IDs empty or duplicated")
    return qids


def _slice_by_ids(frame: pd.DataFrame, qids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    if len(frame) == len(all_ids):
        index = {str(p): i for i, p in enumerate(all_ids)}
        if not set(qids).issubset(index):
            raise M30DispatchError("Query ID absent from full development frame")
        idx = [index[str(p)] for p in qids]
        return frame.iloc[idx].reset_index(drop=True).copy(deep=True)
    raise M30DispatchError("Scenario frame does not cover the frozen development cohort")


def _validate_columns(frame: pd.DataFrame, expected: Sequence[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise M30DispatchError(f"{label} is not a DataFrame")
    cols = [str(c) for c in frame.columns]
    exp = [str(c) for c in expected]
    if cols != exp:
        missing = [c for c in exp if c not in cols]
        extra = [c for c in cols if c not in exp]
        raise M30DispatchError(
            f"{label} frame provenance mismatch: missing={missing[:5]} extra={extra[:5]} order_equal={cols == exp}"
        )


def resolve_representation_inputs(
    context: Any,
    f3_frames: Mapping[str, pd.DataFrame],
    scenario_id: str,
    representation: str,
    query_ids: Sequence[str],
    *,
    explicit_frame: pd.DataFrame | None = None,
    allow_explicit_override: bool = False,
) -> ResolvedRepresentationInputs:
    """Resolve explicit scenario representation frames; never fall back to clean."""
    sid = str(scenario_id)
    rep = str(representation)
    qids = _validate_query_ids(query_ids)
    dev_ids = [str(p) for p in context.dev_ids]
    if rep not in REPRESENTATION_NAMES:
        raise M30DispatchError(f"Unknown representation: {rep}")
    if explicit_frame is not None:
        if sid != "clean" or not allow_explicit_override:
            raise M30DispatchError("Explicit frame override only permitted for clean with explicit permission")
        frame_full = explicit_frame
        provenance = "explicit_clean_diagnostic_frame"
    else:
        if sid == TREATMENT_ABLATION_SCENARIO:
            raise M30DispatchError("Treatment ablation frame must be passed explicitly")
        if sid not in STRESS_STATES:
            raise M30DispatchError(f"Unknown scenario identifier: {sid}")
        if rep == "F1_COMPACT":
            frame_full = context.frames[sid]["compact"]
            expected = context.compact_columns
        elif rep == "F2_SHARED_TRANSFER":
            frame_full = context.frames[sid]["transfer_p3"]
            expected = context.transfer_columns
        else:
            if sid not in f3_frames:
                raise M30DispatchError(f"Scenario absent from F3 frames: {sid}")
            frame_full = f3_frames[sid]
            expected = list(F3_COLUMNS)
        _validate_columns(frame_full, expected, f"{sid}:{rep}")
        if len(frame_full) != len(dev_ids):
            raise M30DispatchError(f"{sid}:{rep} full-development row count mismatch")
        if rep == "F1_COMPACT":
            provenance = f"context.frames[{sid}].compact"
        elif rep == "F2_SHARED_TRANSFER":
            provenance = f"context.frames[{sid}].transfer_p3"
        else:
            provenance = f"m30.f3_frames[{sid}]"
        frame_full = frame_full.copy(deep=True)
    expected_cols = (
        list(context.compact_columns) if rep == "F1_COMPACT"
        else list(context.transfer_columns) if rep == "F2_SHARED_TRANSFER"
        else list(F3_COLUMNS)
    )
    _validate_columns(frame_full, expected_cols, f"{sid}:{rep}:resolved")
    if len(frame_full) == len(dev_ids):
        sliced = _slice_by_ids(frame_full, qids, dev_ids)
    elif explicit_frame is not None and len(frame_full) == len(qids):
        sliced = frame_full.reset_index(drop=True).copy(deep=True)
    else:
        raise M30DispatchError(f"{sid}:{rep} row count mismatch for explicit resolution")
    if len(sliced) != len(qids):
        raise M30DispatchError(f"{sid}:{rep} query slice length mismatch")
    arr = sliced.to_numpy(dtype=float)
    if bool(np.isinf(arr).any()):
        raise M30DispatchError(f"{sid}:{rep} contains infinite feature values")
    return ResolvedRepresentationInputs(
        scenario_id=sid, representation=rep, query_ids=qids, frame=sliced,
        provenance=provenance, fingerprint=frame_content_hash(sliced),
        columns=tuple(expected_cols),
    )


def resolve_reference_frames(
    context: Any,
    scenario_id: str,
    query_ids: Sequence[str],
    *,
    explicit_frames: Mapping[str, pd.DataFrame] | None = None,
    allow_explicit_overrides: bool = False,
) -> dict[str, Any]:
    """Resolve explicit reference scenario frames (compact/transfer_p3/raw_main/categorical)."""
    sid = str(scenario_id)
    qids = _validate_query_ids(query_ids)
    dev_ids = [str(p) for p in context.dev_ids]
    if explicit_frames is not None:
        if sid != "clean" or not allow_explicit_overrides:
            raise M30DispatchError("Reference explicit frames only permitted for clean diagnostic override")
        src = explicit_frames
        if not {"compact", "transfer_p3", "raw_main", "categorical"}.issubset(set(src)):
            raise M30DispatchError("Reference explicit frames missing required views")
        provenance = "explicit_clean_reference_frames"
    else:
        if sid not in STRESS_STATES:
            raise M30DispatchError(f"Unknown reference scenario identifier: {sid}")
        src = context.frames[sid]
        provenance = f"context.frames[{sid}]"
    expected_map = {
        "compact": context.compact_columns,
        "transfer_p3": context.transfer_columns,
        "categorical": list(context.frames["clean"]["categorical"].columns),
    }
    out: dict[str, Any] = {"scenario_id": sid, "query_ids": qids, "provenance": provenance, "fingerprints": {}}
    for view, expected in expected_map.items():
        frame = src[view]
        _validate_columns(frame, expected, f"{sid}:reference:{view}")
        sliced = _slice_by_ids(frame, qids, dev_ids)
        out[view] = sliced
        out["fingerprints"][view] = frame_content_hash(sliced)
    raw = src["raw_main"]
    if "USUBJID" not in raw.columns:
        raise M30DispatchError(f"{sid}:reference:raw_main missing USUBJID")
    if len(raw) != len(dev_ids):
        raise M30DispatchError(f"{sid}:reference:raw_main row count mismatch")
    raw_idx = {str(v): i for i, v in enumerate(raw["USUBJID"].astype(str).tolist())}
    if not set(qids).issubset(raw_idx):
        raise M30DispatchError(f"{sid}:reference:raw_main query ID absent")
    raw_sliced = raw.iloc[[raw_idx[p] for p in qids]].reset_index(drop=True).copy(deep=True)
    out["raw_main"] = raw_sliced
    out["fingerprints"]["raw_main"] = frame_content_hash(
        raw_sliced.select_dtypes(include=[np.number])
    ) if len(raw_sliced.select_dtypes(include=[np.number]).columns) else frame_content_hash(
        pd.DataFrame({"USUBJID": raw_sliced["USUBJID"].astype(str)})
    )
    return out


def independent_expected_fingerprints(
    context: Any,
    f3_frames: Mapping[str, pd.DataFrame],
    scenario_id: str,
    query_ids: Sequence[str],
    representation: str,
) -> str:
    """Independent direct lookup/slice fingerprint used by dispatch verification."""
    sid = str(scenario_id)
    qids = [str(p) for p in query_ids]
    dev_ids = [str(p) for p in context.dev_ids]
    pos = {str(p): i for i, p in enumerate(dev_ids)}
    idx = [pos[p] for p in qids]
    if representation == "F1_COMPACT":
        full = context.frames[sid]["compact"]
    elif representation == "F2_SHARED_TRANSFER":
        full = context.frames[sid]["transfer_p3"]
    elif representation == "F3_PUBLIC_REFERENCE_SAFE":
        full = f3_frames[sid]
    else:
        raise M30DispatchError(f"Unknown representation: {representation}")
    return frame_content_hash(full.iloc[idx].reset_index(drop=True))


def validate_dispatch_record(
    *,
    scenario_id: str,
    query_ids: Sequence[str],
    representation: str,
    recorded: Mapping[str, Any],
    independent_expected: str,
    clean_independent_expected: str,
    clean_fingerprint: str,
) -> list[str]:
    """Return failures; detects clean-frame substitution for non-clean scenarios."""
    failures: list[str] = []
    sid = str(scenario_id)
    if str(recorded.get("scenario_id")) != sid:
        failures.append(f"scenario_id_mismatch:{sid}:{representation}")
    qhash = sha256_text("\n".join(str(p) for p in query_ids) + "\n")
    if str(recorded.get("query_ids_sha256")) != qhash:
        failures.append(f"query_ids_mismatch:{sid}:{representation}")
    fp = recorded.get("fingerprint")
    if fp != independent_expected:
        failures.append(f"fingerprint_mismatch:{sid}:{representation}")
    prov = str(recorded.get("provenance", ""))
    expected_prov = (
        f"context.frames[{sid}].compact" if representation == "F1_COMPACT"
        else f"context.frames[{sid}].transfer_p3" if representation == "F2_SHARED_TRANSFER"
        else f"m30.f3_frames[{sid}]"
    )
    if prov != expected_prov:
        failures.append(f"provenance_mismatch:{sid}:{representation}:{prov}")
    if sid != "clean":
        # If scenario genuinely differs from clean independently, a clean frame is invalid.
        if independent_expected != clean_independent_expected:
            if fp == clean_fingerprint or fp == clean_independent_expected:
                failures.append(f"clean_frame_substitution_detected:{sid}:{representation}")
    return failures


def build_dispatch_verification(
    context: Any,
    f3_frames: Mapping[str, pd.DataFrame],
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    failures: list[str] = []
    records_checked = 0
    sentinel_probe = {}
    per_scenario: dict[str, Any] = {}
    rep_to_key = {
        "F1_COMPACT": "F1_COMPACT", "F2_SHARED_TRANSFER": "F2_SHARED_TRANSFER",
        "F3_PUBLIC_REFERENCE_SAFE": "F3_PUBLIC_REFERENCE_SAFE",
    }
    for sid in STRESS_STATES:
        per_scenario[sid] = {"folds_checked": 0, "representations_checked": 0, "changed_vs_clean_by_rep": {r: 0 for r in REPRESENTATION_NAMES}}
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        payload = fold_payloads[key]
        prov_root = payload.get("scenario_input_provenance", {})
        for sid in STRESS_STATES:
            for rep in REPRESENTATION_NAMES:
                rec = prov_root.get(sid, {}).get(rep)
                if rec is None:
                    failures.append(f"missing_dispatch_record:{key[0]}:{key[1]}:{sid}:{rep}")
                    continue
                indep = independent_expected_fingerprints(context, f3_frames, sid, val_ids, rep)
                clean_indep = independent_expected_fingerprints(context, f3_frames, "clean", val_ids, rep)
                clean_rec = prov_root.get("clean", {}).get(rep, {})
                clean_fp = clean_rec.get("fingerprint")
                fs = validate_dispatch_record(
                    scenario_id=sid, query_ids=val_ids, representation=rep,
                    recorded=rec, independent_expected=indep,
                    clean_independent_expected=clean_indep,
                    clean_fingerprint=str(clean_fp),
                )
                failures.extend(f"{e}:fold={key[0]}:{key[1]}" for e in fs)
                records_checked += 1
                per_scenario[sid]["folds_checked"] += 1
                if sid == "clean":
                    per_scenario[sid]["representations_checked"] += 1
                else:
                    per_scenario[sid]["representations_checked"] += 1
                    if indep != clean_indep:
                        per_scenario[sid]["changed_vs_clean_by_rep"][rep] += 1
                if key == keys[0] and sid == "S05d_longitudinal_absent" and rep in ("F2_SHARED_TRANSFER", "F3_PUBLIC_REFERENCE_SAFE"):
                    sentinel_probe[rep] = {
                        "independent_expected": indep,
                        "clean_independent_expected": clean_indep,
                        "genuinely_differs_from_clean": bool(indep != clean_indep),
                    }
    # Mutation-style probe: clean-frame substitution must be rejected independently.
    probe_failures: list[str] = []
    probe_key = keys[0]
    val_ids = list(context.fold_index[probe_key]["val_ids"])
    sid_probe = "S05d_longitudinal_absent"
    for rep in ("F2_SHARED_TRANSFER", "F3_PUBLIC_REFERENCE_SAFE"):
        clean_rec = dict(fold_payloads[probe_key]["scenario_input_provenance"]["clean"][rep])
        indep = independent_expected_fingerprints(context, f3_frames, sid_probe, val_ids, rep)
        clean_indep = independent_expected_fingerprints(context, f3_frames, "clean", val_ids, rep)
        if indep != clean_indep:
            detected = validate_dispatch_record(
                scenario_id=sid_probe, query_ids=val_ids, representation=rep,
                recorded={**clean_rec, "scenario_id": sid_probe},
                independent_expected=indep,
                clean_independent_expected=clean_indep,
                clean_fingerprint=str(clean_rec.get("fingerprint")),
            )
            probe_failures.append(f"{rep}:detected={bool(detected)}:failures={detected}")
            if not detected:
                failures.append(f"mutation_probe_failed:{rep}")
    return {
        "schema_version": "m30-scenario-dispatch-verification-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "folds_checked": len(keys),
        "states_checked": len(STRESS_STATES),
        "representations_checked": len(REPRESENTATION_NAMES),
        "total_dispatch_records_checked": records_checked,
        "per_scenario": per_scenario,
        "sentinel_mutation_probe": {"probe_scenario": sid_probe, "probes": probe_failures},
        "failures": failures,
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }
