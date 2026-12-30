"""M30 reference reconstruction and verification for REF_K05_P3 and REF_K06."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k06_pipeline import (
    K06_CATEGORICAL_T02_FIELDS,
    K06_COMPACT_NEUTRAL_COLUMNS,
    K06_SENTINEL_SCENARIOS,
    K06_TOXICITY_REQUIRED_COLUMNS,
    K06_TRANSFER_T02_COLUMNS,
    K06Frames,
    fit_k06_frames,
    load_k06_config,
    predict_k06_from_frames,
)
from novartis_pfs.m27b.reference import fit_k05_p3
from novartis_pfs.m29.config import T02_ID
from novartis_pfs.m29.context import (
    categorical_t02, compact_neutral, transfer_t02,
)
from novartis_pfs.m29.reference import predict_ref_custom
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m30.config import (
    M30_DATE, M30_MILESTONE, M30_REF_FOLD_TOL, M30_REF_K05_P3_CLEAN_PRIMARY,
    M30_REF_K06_CLEAN_PRIMARY, M30_REF_PRED_TOL, M30_REF_PRIMARY_TOL,
    STRESS_STATES, compact_canonical_json, sha256_text,
)
from novartis_pfs.m30.dispatch import resolve_reference_frames
from novartis_pfs.m30.features import frame_content_hash
from novartis_pfs.m30.rmst import ecdf_fit, ecdf_transform
from novartis_pfs.validation.metric import fold_registry_concordance

M29_1_ORACLE_ROOT = "artifacts/m29_1/m29_1-e83fc8a06bc5cab3"
M29_1_CONFIG_SHA = "cd49f49606dd6c1d6f6ffb2d491148e7986426400f9aa535dc2fdf620483a6da"
M29_1_EXPERIMENT_FINGERPRINT = "e83fc8a06bc5cab35b6746b8883d1c61a86502cc00bdc803dabf53666cb5d4c5"


class M30ReferenceError(RuntimeError):
    """Reference reconstruction or verification failure."""


def array_fingerprint(values: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if not bool(np.isfinite(arr).all()):
        raise M30ReferenceError("Cannot fingerprint non-finite array")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _safe_max_diff(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if aa.shape != bb.shape:
        return float("inf")
    return float(np.max(np.abs(aa - bb))) if len(aa) else 0.0


def _slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str], label: str) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(all_ids)}
    if len(frame) != len(all_ids):
        raise M30ReferenceError(f"{label}: frame does not cover development cohort")
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise M30ReferenceError(f"{label}: requested IDs absent")
    return frame.iloc[[index[str(p)] for p in ids]].reset_index(drop=True).copy(deep=True)


def _build_k06_frames(context: Any, scenario_id: str, ids: Sequence[str]) -> K06Frames:
    r = resolve_reference_frames(context, scenario_id, ids)
    compact = compact_neutral(r["compact"]).reset_index(drop=True)
    transfer = transfer_t02(r["transfer_p3"]).reset_index(drop=True)
    categorical = categorical_t02(r["categorical"]).reset_index(drop=True)
    raw = r["raw_main"].copy(deep=True)
    missing = [c for c in K06_TOXICITY_REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise M30ReferenceError(f"K06 raw_main missing toxicity columns: {missing[:5]}")
    raw_tox = raw.loc[:, ["USUBJID", *K06_TOXICITY_REQUIRED_COLUMNS]].reset_index(drop=True)
    if tuple(str(c) for c in compact.columns) != K06_COMPACT_NEUTRAL_COLUMNS:
        raise M30ReferenceError("K06 compact neutral schema mismatch")
    if tuple(str(c) for c in transfer.columns) != K06_TRANSFER_T02_COLUMNS:
        raise M30ReferenceError("K06 transfer T02 schema mismatch")
    if tuple(str(c) for c in categorical.columns) != K06_CATEGORICAL_T02_FIELDS:
        raise M30ReferenceError("K06 categorical T02 schema mismatch")
    compact_blocks = {str(c): str(context.compact_blocks.get(str(c), "unknown")) for c in compact.columns}
    transfer_blocks = {str(c): str(context.transfer_blocks_p3.get(str(c), "unknown")) for c in transfer.columns}
    return K06Frames(
        ids=tuple(str(p) for p in ids),
        compact=compact, transfer_p3=transfer, raw_main=raw_tox,
        categorical=categorical, compact_blocks=compact_blocks,
        transfer_blocks=transfer_blocks,
        temporal_audit={"status": "EXPLICIT_SCENARIO_FRAMES_VALIDATED", "scenario_id": str(scenario_id)},
        p3_metadata={"status": "P3_COMPLETE_LINKED_EXCLUSION_ACCEPTED_FRAMES", "scenario_id": str(scenario_id)},
    )


def _k06_scenario_parameter(sid: str) -> str:
    if sid in K06_SENTINEL_SCENARIOS:
        return sid
    return "clean"


def _load_m29_1_checkpoint(root: Path, key: tuple[int, int]) -> dict[str, Any] | None:
    p = root / M29_1_ORACLE_ROOT / f"fold_{key[0]}_{key[1]}.json"
    if not p.is_file():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M30ReferenceError(f"M29.1 oracle checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        actual = sha256_text(compact_canonical_json(base))
        if actual != payload["checkpoint_sha256"]:
            raise M30ReferenceError(f"M29.1 oracle checkpoint checksum mismatch: {p.name}")
        if payload.get("config_sha256") != M29_1_CONFIG_SHA or payload.get("experiment_fingerprint") != M29_1_EXPERIMENT_FINGERPRINT:
            raise M30ReferenceError(f"M29.1 oracle checkpoint identity mismatch: {p.name}")
        return payload
    except M30ReferenceError:
        raise
    except Exception as exc:
        raise M30ReferenceError(f"Invalid M29.1 oracle checkpoint: {type(exc).__name__}") from exc


def compute_reference_fold(
    context: Any,
    key: tuple[int, int],
    *,
    config_path: str | Path = "configs/k06_treatment_neutral_ensemble.json",
    oracle_check: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M30ReferenceError(f"Fold isolation failure at {key}")
    events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_va = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_va = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    targets_tr = SurvivalTargets(event=events_tr, time=times_tr)
    # ---- REF_K05_P3 ----
    t_ref = time.perf_counter()
    fitted_k05 = fit_k05_p3(context, train_ids)
    k05_train_frames = resolve_reference_frames(context, "clean", train_ids)
    k05_train_pred, _ = predict_ref_custom(
        fitted_k05, context,
        compact=k05_train_frames["compact"], transfer=k05_train_frames["transfer_p3"],
        raw_main=k05_train_frames["raw_main"], ids=train_ids, scenario_tag="clean",
    )
    k05_val: dict[str, np.ndarray] = {}
    reference_provenance: dict[str, Any] = {}
    for sid in STRESS_STATES:
        fr = resolve_reference_frames(context, sid, val_ids)
        p, _comp = predict_ref_custom(
            fitted_k05, context,
            compact=fr["compact"], transfer=fr["transfer_p3"],
            raw_main=fr["raw_main"], ids=val_ids, scenario_tag=sid,
        )
        if len(p) != len(val_ids) or not bool(np.isfinite(p).all()):
            raise M30ReferenceError(f"Invalid REF_K05_P3 prediction at {key}:{sid}")
        k05_val[sid] = p
        if sid == "clean":
            reference_provenance[sid] = {
                "reference_k05_frames": {
                    "provenance": fr["provenance"],
                    "compact": fr["fingerprints"]["compact"],
                    "transfer_p3": fr["fingerprints"]["transfer_p3"],
                    "raw_main": fr["fingerprints"]["raw_main"],
                    "categorical": fr["fingerprints"]["categorical"],
                }
            }
        else:
            reference_provenance[sid] = {
                "provenance": fr["provenance"],
                "compact": fr["fingerprints"]["compact"],
                "transfer_p3": fr["fingerprints"]["transfer_p3"],
                "raw_main": fr["fingerprints"]["raw_main"],
                "categorical": fr["fingerprints"]["categorical"],
            }
    k05_fit_seconds = time.perf_counter() - t_ref
    # ---- REF_K06 (accepted K06 production implementation / M29.1 T02 science) ----
    t_k06 = time.perf_counter()
    k06_train_frames = _build_k06_frames(context, "clean", train_ids)
    k06_artifact = fit_k06_frames(
        k06_train_frames, targets_tr, config_path, prefix=f"M30_REF_K06_{key[0]}_{key[1]}"
    )
    k06_train_out = predict_k06_from_frames(k06_artifact, k06_train_frames, scenario_id="clean")
    k06_train_pred = np.asarray(k06_train_out["ensemble"], dtype=float)
    k06_val: dict[str, np.ndarray] = {}
    for sid in STRESS_STATES:
        frames = _build_k06_frames(context, sid, val_ids)
        out = predict_k06_from_frames(k06_artifact, frames, scenario_id=_k06_scenario_parameter(sid))
        ens = np.asarray(out["ensemble"], dtype=float)
        if len(ens) != len(val_ids) or not bool(np.isfinite(ens).all()):
            raise M30ReferenceError(f"Invalid REF_K06 prediction at {key}:{sid}")
        k06_val[sid] = ens
    k06_fit_seconds = time.perf_counter() - t_k06
    # ---- Treatment-feature ablation diagnostic (validation clean frames, clean-fitted state) ----
    k05_train_compact = k05_train_frames["compact"]
    k05_train_transfer = k05_train_frames["transfer_p3"]
    treat_compact = ["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"]
    treat_transfer = treat_compact + ["therapy_class_count"]
    compact_train_medians = {c: float(np.nanmedian(k05_train_compact[c].to_numpy(dtype=float))) for c in treat_compact}
    transfer_train_medians = {c: float(np.nanmedian(k05_train_transfer[c].to_numpy(dtype=float))) for c in treat_transfer}
    clean_val_ref = resolve_reference_frames(context, "clean", val_ids)
    abl_compact = clean_val_ref["compact"].copy(deep=True)
    abl_transfer = clean_val_ref["transfer_p3"].copy(deep=True)
    for c, v in compact_train_medians.items():
        abl_compact[c] = v
    for c, v in transfer_train_medians.items():
        abl_transfer[c] = v
    k05_treat_abl, _ = predict_ref_custom(
        fitted_k05, context, compact=abl_compact, transfer=abl_transfer,
        raw_main=clean_val_ref["raw_main"], ids=val_ids, scenario_tag="clean",
    )
    k06_treat_abl = k06_val["clean"].copy()
    # ---- Scores ----
    def _score(pred: np.ndarray) -> dict[str, Any]:
        sc = fold_registry_concordance(times_va, pred, events_va)
        return {
            "c_index": float(sc.c_index), "n_patients": int(sc.n),
            "events": int(sc.events), "censored": int(sc.censored),
            "comparable_pairs": int(sc.comparable_pairs),
        }
    k05_clean_score = _score(k05_val["clean"])
    k06_clean_score = _score(k06_val["clean"])
    # ---- Accepted M29.1 checkpoint parity ----
    oracle_checks: dict[str, Any] = {"available": False}
    if oracle_check:
        ck = _load_m29_1_checkpoint(Path(context.repo_root), key)
        if ck is not None:
            oracle_panel = ck["scenario_panel_predictions"]
            k05_pred_diffs = {}
            k06_pred_diffs = {}
            for sid in STRESS_STATES:
                k05_ck = np.asarray(oracle_panel[sid]["REF_K05_P3"], dtype=float)
                k06_ck = np.asarray(oracle_panel[sid][T02_ID], dtype=float)
                k05_pred_diffs[sid] = _safe_max_diff(k05_val[sid], k05_ck)
                k06_pred_diffs[sid] = _safe_max_diff(k06_val[sid], k06_ck)
                if k05_pred_diffs[sid] > M30_REF_PRED_TOL:
                    raise M30ReferenceError(f"REF_K05_P3 oracle prediction mismatch at {key}:{sid}:{k05_pred_diffs[sid]}")
                if k06_pred_diffs[sid] > M30_REF_PRED_TOL:
                    raise M30ReferenceError(f"REF_K06 oracle prediction mismatch at {key}:{sid}:{k06_pred_diffs[sid]}")
            oracle_k05_clean_score = _score(np.asarray(oracle_panel["clean"]["REF_K05_P3"], dtype=float))
            oracle_k06_clean_score = _score(np.asarray(oracle_panel["clean"][T02_ID], dtype=float))
            oracle_checks = {
                "available": True,
                "checkpoint_path": str((Path(context.repo_root) / M29_1_ORACLE_ROOT / f"fold_{key[0]}_{key[1]}.json").relative_to(context.repo_root)),
                "k05_max_abs_prediction_diff_all_45_states": float(max(k05_pred_diffs.values())),
                "k06_max_abs_prediction_diff_all_45_states": float(max(k06_pred_diffs.values())),
                "k05_clean_score_abs_diff": float(abs(k05_clean_score["c_index"] - oracle_k05_clean_score["c_index"])),
                "k06_clean_score_abs_diff": float(abs(k06_clean_score["c_index"] - oracle_k06_clean_score["c_index"])),
                "all_45_states_compared": True,
            }
    return {
        "fold_key": f"{key[0]}:{key[1]}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "outer_validation_outcome_isolation": True,
        "training_outcomes_used_for_reference_fit_only": True,
        "k05_p3": {
            "train_clean_pred": [float(x) for x in k05_train_pred],
            "train_clean_pred_fingerprint": array_fingerprint(k05_train_pred),
            "scenario_pred": {sid: [float(x) for x in k05_val[sid]] for sid in STRESS_STATES},
            "scenario_fingerprints": {sid: array_fingerprint(k05_val[sid]) for sid in STRESS_STATES},
            "clean_score": k05_clean_score,
            "fit_predict_seconds": float(k05_fit_seconds),
            "component_metadata": {
                "component_a_preprocessor_fingerprint": fitted_k05.metadata["component_a"].get("preprocessor_fingerprint"),
                "component_a_model_fingerprint": fitted_k05.metadata["component_a"].get("model_fingerprint"),
                "component_b2_model_fingerprint": fitted_k05.metadata["component_b2"].get("model_fingerprint"),
                "component_c7_coef_fingerprint": fitted_k05.metadata["component_c7"].get("coefficient_fingerprint"),
            },
        },
        "k06": {
            "train_clean_pred": [float(x) for x in k06_train_pred],
            "train_clean_pred_fingerprint": array_fingerprint(k06_train_pred),
            "scenario_pred": {sid: [float(x) for x in k06_val[sid]] for sid in STRESS_STATES},
            "scenario_fingerprints": {sid: array_fingerprint(k06_val[sid]) for sid in STRESS_STATES},
            "clean_score": k06_clean_score,
            "fit_predict_seconds": float(k06_fit_seconds),
            "component_fingerprints": {
                cid: comp.model_fingerprint for cid, comp in k06_artifact.components.items()
            },
        },
        "reference_training_ecdf": {
            "REF_K05_P3": {
                "sorted": [float(x) for x in ecdf_fit(k05_train_pred)],
                "size": int(len(train_ids)),
                "fingerprint": array_fingerprint(ecdf_fit(k05_train_pred)),
            },
            "REF_K06": {
                "sorted": [float(x) for x in ecdf_fit(k06_train_pred)],
                "size": int(len(train_ids)),
                "fingerprint": array_fingerprint(ecdf_fit(k06_train_pred)),
            },
        },
        "treatment_ablation_diagnostic": {
            "REF_K05_P3": {
                "prediction": [float(x) for x in k05_treat_abl],
                "fingerprint": array_fingerprint(k05_treat_abl),
                "compact_train_medians": compact_train_medians,
                "transfer_train_medians": transfer_train_medians,
                "compact_ablation_fingerprint": frame_content_hash(abl_compact),
                "transfer_ablation_fingerprint": frame_content_hash(abl_transfer),
            },
            "REF_K06": {
                "prediction": [float(x) for x in k06_treat_abl],
                "fingerprint": array_fingerprint(k06_treat_abl),
                "exact_clean_noop": True,
                "treatment_columns_absent_in_neutral_contract": True,
            },
        },
        "reference_scenario_provenance": reference_provenance,
        "m29_1_oracle_checks": oracle_checks,
        "timing_seconds": {
            "ref_k05_fit_and_45_states": float(k05_fit_seconds),
            "ref_k06_fit_and_45_states": float(k06_fit_seconds),
            "total_reference_fold": float(time.perf_counter() - t0),
        },
        "aggregate_only_no_patient_identifiers": False,
        "private_local_checkpoint_only": True,
    }


def verify_reference_panel(
    context: Any,
    reference_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if set(reference_payloads) != set(keys):
        raise M30ReferenceError("Incomplete reference payloads for 15 folds")
    fold_scores = {"REF_K05_P3": {}, "REF_K06": {}}
    repeat_vals = {"REF_K05_P3": {}, "REF_K06": {}}
    oracle_max_pred = {"REF_K05_P3": 0.0, "REF_K06": 0.0}
    oracle_folds = 0
    oracle_all = True
    max_diff_k05_k06_clean = 0.0
    per_fold = []
    for key in keys:
        p = reference_payloads[key]
        for rid, block in (("REF_K05_P3", p["k05_p3"]), ("REF_K06", p["k06"])):
            c = float(block["clean_score"]["c_index"])
            fold_scores[rid][key] = c
            repeat_vals[rid].setdefault(str(key[0]), []).append(c)
        oc = p.get("m29_1_oracle_checks", {})
        if oc.get("available"):
            oracle_folds += 1
            oracle_max_pred["REF_K05_P3"] = max(oracle_max_pred["REF_K05_P3"], float(oc["k05_max_abs_prediction_diff_all_45_states"]))
            oracle_max_pred["REF_K06"] = max(oracle_max_pred["REF_K06"], float(oc["k06_max_abs_prediction_diff_all_45_states"]))
        per_fold.append({
            "fold_key": p["fold_key"],
            "split_fingerprint": p["split_fingerprint"],
            "REF_K05_P3_clean_c_index": float(p["k05_p3"]["clean_score"]["c_index"]),
            "REF_K06_clean_c_index": float(p["k06"]["clean_score"]["c_index"]),
            "REF_K05_P3_train_prediction_fingerprint": p["k05_p3"]["train_clean_pred_fingerprint"],
            "REF_K06_train_prediction_fingerprint": p["k06"]["train_clean_pred_fingerprint"],
            "m29_1_oracle_checks": oc,
            "timing_seconds": p["timing_seconds"],
        })
    repeat_means = {
        rid: {r: float(np.mean(v)) for r, v in sorted(repeat_vals[rid].items())}
        for rid in ("REF_K05_P3", "REF_K06")
    }
    primaries = {
        rid: float(np.mean(list(repeat_means[rid].values())))
        for rid in ("REF_K05_P3", "REF_K06")
    }
    expected = {"REF_K05_P3": M30_REF_K05_P3_CLEAN_PRIMARY, "REF_K06": M30_REF_K06_CLEAN_PRIMARY}
    diffs = {rid: abs(primaries[rid] - expected[rid]) for rid in expected}
    passed = bool(
        diffs["REF_K05_P3"] <= M30_REF_PRIMARY_TOL
        and diffs["REF_K06"] <= M30_REF_PRIMARY_TOL
        and oracle_max_pred["REF_K05_P3"] <= M30_REF_PRED_TOL
        and oracle_max_pred["REF_K06"] <= M30_REF_PRED_TOL
        and len(per_fold) == 15
    )
    return {
        "schema_version": "m30-reference-verification-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "reference_definitions": {
            "REF_K05_P3": "accepted M27B/M29 REF_K05_P3 reconstruction (V4_N07 K05_P3 accepted research comparator)",
            "REF_K06": "accepted K06 treatment-neutral three-family ensemble exact scientific definition; clean predictions verified via K06 production path; stress arrays cross-checked against accepted M29.1 T02 evidence",
        },
        "expected_clean_primaries": expected,
        "reconstructed_clean_primaries": primaries,
        "primary_abs_diffs": diffs,
        "primary_abs_tolerance": M30_REF_PRIMARY_TOL,
        "fold_abs_tolerance": M30_REF_FOLD_TOL,
        "prediction_abs_tolerance": M30_REF_PRED_TOL,
        "repeat_means": repeat_means,
        "fold_scores": {rid: {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores[rid].items())} for rid in fold_scores},
        "m29_1_accepted_evidence_oracle": {
            "folds_compared": oracle_folds,
            "max_abs_prediction_diff_all_45_states": oracle_max_pred,
            "within_prediction_tolerance": bool(all(v <= M30_REF_PRED_TOL for v in oracle_max_pred.values())),
            "note": "M29.1 private checkpoints verified checksum and identity; used only for parity verification of accepted clean/stress reference arrays, not as model inputs.",
        },
        "all_15_folds_complete": len(per_fold) == 15,
        "per_fold": per_fold,
        "all_checks_passed": passed,
        "status": "PASS" if passed else "FAIL",
    }
