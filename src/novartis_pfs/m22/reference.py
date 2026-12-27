"""M22 Stage A historical novelty and reference reconstruction (checksum-verified)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    EXPECTED_K03_REFERENCE,
    EXPECTED_M12C_CODED,
    EXPECTED_M19A_A02,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    SCENARIO_ORDER_ALL,
    TOXICITY_SPECIFIC_SCENARIOS,
    canonical_json,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)


class M22ReferenceError(RuntimeError):
    """Reference checkpoint/parity/reconstruction failure."""


def _verify_checksum(data: Mapping[str, Any], name: str) -> None:
    if "checkpoint_sha256" not in data:
        raise M22ReferenceError(f"Checkpoint missing checksum: {name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    candidates = {
        sha256_text(canonical_json(base)),
        sha256_text(compact_canonical_json(base)),
    }
    if data["checkpoint_sha256"] not in candidates:
        raise M22ReferenceError(f"Checkpoint checksum mismatch: {name}")


def _load_json_ckpt(path: Path, expected: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not path.is_file():
        raise M22ReferenceError(f"Missing checkpoint: {label} ({path.name})")
    data = json.loads(path.read_text(encoding="utf-8"))
    _verify_checksum(data, label)
    for k, v in expected.items():
        if data.get(k) != v:
            raise M22ReferenceError(f"Checkpoint identity mismatch {k}: {label}")
    return data


def load_m21_checkpoints(context: Any) -> dict[tuple[int, int], dict[str, Any]]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m21_checkpoint_root"]
    out = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        split_fp = str(meta["expected"]["fingerprint"])
        p = root / f"fold_{key[0]}_{key[1]}.json"
        data = _load_json_ckpt(
            p,
            {
                "schema_version": "m21-fold-checkpoint-v1",
                "config_sha256": ref["m21_config_sha256"],
                "experiment_fingerprint": ref["m21_experiment_fingerprint"],
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
            f"M21 checkpoint {key}",
        )
        parity = data.get("parity", {})
        for section in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "c00_reference_component_c", "ens00_reference_k03", "tree0_component_b"):
            if parity.get(section, {}).get("all_within_tolerance") is not True:
                raise M22ReferenceError(f"M21 parity section not pass: {section}:{key}")
        expected_scenarios = {"clean", *FROZEN_ROBUSTNESS_SCENARIOS, *M12C_FEATURE_BLOCK_SCENARIOS, *FROZEN_SCHEDULE_SCENARIOS, *M21_REPRESENTATION_STRESSES}
        for mid in ("C00_CTRL_ORIGINAL", "TREE0_ORIGINAL"):
            if set(data["standalone_norm_predictions"][mid]) != expected_scenarios or set(data["standalone_raw_predictions"][mid]) != expected_scenarios:
                raise M22ReferenceError(f"M21 standalone scenarios mismatch: {mid}:{key}")
        if set(data["ensemble_predictions"]["ENS_00"]) != expected_scenarios:
            raise M22ReferenceError(f"M21 ENS_00 scenarios mismatch: {key}")
        out[key] = data
    if len(out) != 15:
        raise M22ReferenceError("Expected 15 M21 checkpoints")
    return out


def load_m21_1_checkpoints(context: Any) -> dict[tuple[int, int], dict[str, Any]]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m21_1_checkpoint_root"]
    out = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        p = root / f"fold_{key[0]}_{key[1]}.json"
        data = _load_json_ckpt(
            p,
            {
                "schema_version": "m21-1-fold-checkpoint-v1",
                "config_sha256": ref["m21_1_config_sha256"],
                "experiment_fingerprint": ref["m21_1_experiment_fingerprint"],
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": str(meta["expected"]["fingerprint"]),
            },
            f"M21.1 checkpoint {key}",
        )
        out[key] = data
    if len(out) != 15:
        raise M22ReferenceError("Expected 15 M21.1 checkpoints")
    return out


def load_m19_a_checkpoints(context: Any) -> dict[tuple[int, int], dict[str, Any]]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m19_checkpoint_root"]
    out = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        p = root / f"m19a_fold_{key[0]}_{key[1]}.json"
        data = _load_json_ckpt(
            p,
            {
                "schema_version": "m19a-fold-checkpoint-v1",
                "config_sha256": ref["m19_config_sha256"],
                "experiment_fingerprint": ref["m19_expected_fingerprint"],
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": str(meta["expected"]["fingerprint"]),
            },
            f"M19A checkpoint {key}",
        )
        for comp in ("A_ORIGINAL", "B_ORIGINAL", "C_ORIGINAL", "A_TOX", "B_TOX"):
            if comp not in data.get("component_clean_normalized", {}):
                raise M22ReferenceError(f"M19A checkpoint missing component {comp}:{key}")
        out[key] = data
    if len(out) != 15:
        raise M22ReferenceError("Expected 15 M19A checkpoints")
    return out


def load_m12c_checkpoint(context: Any, candidate_id: str, key: tuple[int, int]) -> dict[str, Any]:
    ref = context.config["reference_contract"]
    root = context.repo_root / ref["m12c_checkpoint_root"]
    p = root / f"fold_{candidate_id}_{key[0]}_{key[1]}.json"
    meta = context.fold_index[key]
    return _load_json_ckpt(
        p,
        {
            "schema_version": "m12c-fold-checkpoint-v1",
            "candidate_id": candidate_id,
            "experiment_fingerprint": ref["m12c_experiment_fingerprint"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
        },
        f"M12C checkpoint {candidate_id}:{key}",
    )


def _pred_array(payload: Any, val_ids: Sequence[str], label: str) -> np.ndarray:
    if isinstance(payload, Mapping):
        payload = payload.get("clean_predictions", payload)
    if isinstance(payload, list) and len(payload) > 0 and isinstance(payload[0], Mapping):
        mapping = {str(x["USUBJID"]): float(x["prediction"]) for x in payload}
        if set(mapping) != set(str(v) for v in val_ids):
            raise M22ReferenceError(f"Prediction ID mismatch: {label}")
        return np.asarray([mapping[str(v)] for v in val_ids], dtype=float)
    arr = np.asarray(payload, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M22ReferenceError(f"Prediction payload length/value mismatch: {label}")
    return arr


def _score(context: Any, key: tuple[int, int], preds: Sequence[float] | np.ndarray, label: str) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(preds, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M22ReferenceError(f"Invalid predictions: {label}:{key}")
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    score = fold_registry_concordance(times, arr, events)
    expected = meta["expected"]
    for f in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if f == "n_patients" else f)
        if int(actual) != int(expected[f]):
            raise M22ReferenceError(f"Fold count mismatch {f}: {label}:{key}")
    return float(score.c_index)


def aggregate_primary(scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    keys = sorted(scores)
    by_rep: dict[int, list[float]] = {}
    for (seed, _f), v in scores.items():
        by_rep.setdefault(int(seed), []).append(float(v))
    rep_means = {str(k): float(np.mean(v)) for k, v in sorted(by_rep.items())}
    vals = np.asarray([scores[k] for k in keys], dtype=float)
    return {
        "primary_c_index": float(np.mean(list(rep_means.values()))),
        "repeat_means": rep_means,
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in keys},
        "fold_count": len(keys),
        "fold_min": float(vals.min()),
        "fold_max": float(vals.max()),
        "fold_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "fold_range": float(vals.max() - vals.min()),
    }


def build_reference_reconstruction(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Load/verify historical references and return report plus per-fold reference arrays."""
    m21_ckpts = load_m21_checkpoints(context)
    m21_1_ckpts = load_m21_1_checkpoints(context)
    m19_ckpts = load_m19_a_checkpoints(context)
    m12c_coded = {k: load_m12c_checkpoint(context, "M12C_TOXICITY_CODED", k) for k in sorted(context.fold_index)}
    # Historical compact exists only on five repeat-2027 folds.
    compact_keys = [(2027, f) for f in range(5)]
    m12c_compact = {k: load_m12c_checkpoint(context, "M12C_TOXICITY_COMPACT", k) for k in compact_keys}
    tol = float(config["numerical_tolerances"]["reference_component_tol"])
    ref_folds: dict[tuple[int, int], dict[str, Any]] = {}
    scores: dict[str, dict[tuple[int, int], float]] = {
        name: {} for name in (
            "A_norm", "B00_raw", "B00_norm", "C_raw", "C_norm", "E00",
            "B_TOX_norm", "A_TOX_norm", "M19_A02", "M12C_CODED",
            "M12C_COMPACT_HIST_5FOLD",
        )
    }
    scenario_primaries: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        "E00": {sid: {} for sid in SCENARIO_ORDER_ALL},
        "B00_norm": {sid: {} for sid in SCENARIO_ORDER_ALL},
        "B_TOX_norm": {sid: {} for sid in ["clean", *FROZEN_ROBUSTNESS_SCENARIOS, *M12C_FEATURE_BLOCK_SCENARIOS, *FROZEN_SCHEDULE_SCENARIOS]},
    }
    parity_summary = {
        "m21_checkpoints_verified": len(m21_ckpts),
        "m21_1_checkpoints_verified": len(m21_1_ckpts),
        "m19a_checkpoints_verified": len(m19_ckpts),
        "m12c_coded_checkpoints_verified": len(m12c_coded),
        "m12c_compact_checkpoints_verified_5fold_only": len(m12c_compact),
        "max_abs_A_clean_vs_m21_1": 0.0,
        "max_abs_B00_clean_vs_m21_1": 0.0,
        "max_abs_E00_clean_vs_m21_1": 0.0,
        "max_abs_A_clean_vs_m19a_A_ORIGINAL": 0.0,
        "max_abs_B00_clean_vs_m19a_B_ORIGINAL": 0.0,
        "max_abs_C_clean_vs_m19a_C_ORIGINAL": 0.0,
        "max_abs_A_tox_clean_component_parity": 0.0,
        "max_abs_M12C_CODED_clean_reconstruction": 0.0,
        "max_abs_M19_A02_clean_reconstruction": 0.0,
        "max_abs_E00_new_T_stress_equals_clean": 0.0,
    }
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        m21 = m21_ckpts[key]
        m211 = m21_1_ckpts[key]
        m19 = m19_ckpts[key]
        m12c = m12c_coded[key]
        B00_raw = {sid: np.asarray(m21["standalone_raw_predictions"]["TREE0_ORIGINAL"][sid], dtype=float) for sid in SCENARIO_ORDER_ALL if sid in m21["standalone_raw_predictions"]["TREE0_ORIGINAL"]}
        B00_norm = {sid: np.asarray(m21["standalone_norm_predictions"]["TREE0_ORIGINAL"][sid], dtype=float) for sid in SCENARIO_ORDER_ALL if sid in m21["standalone_norm_predictions"]["TREE0_ORIGINAL"]}
        C_raw = {sid: np.asarray(m21["standalone_raw_predictions"]["C00_CTRL_ORIGINAL"][sid], dtype=float) for sid in SCENARIO_ORDER_ALL if sid in m21["standalone_raw_predictions"]["C00_CTRL_ORIGINAL"]}
        C_norm = {sid: np.asarray(m21["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"][sid], dtype=float) for sid in SCENARIO_ORDER_ALL if sid in m21["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"]}
        E00 = {sid: np.asarray(m21["ensemble_predictions"]["ENS_00"][sid], dtype=float) for sid in SCENARIO_ORDER_ALL if sid in m21["ensemble_predictions"]["ENS_00"]}
        # Exact accepted clean A normalized array from M21.1 checkpoint (avoids 1e-16
        # tie-breaking noise from the algebraic 3*E00-B-C inverse). Scenario A arrays
        # are independently reproduced by deterministic accepted component-A refit in folds.
        a_m211 = np.asarray(m211["ab_norm_clean"]["A_norm_clean"], dtype=float)
        if len(a_m211) != len(val_ids) or not bool(np.isfinite(a_m211).all()):
            raise M22ReferenceError(f"Invalid M21.1 A_norm_clean at {key}")
        A_norm = {"clean": a_m211}
        # New six toxicity stresses: A/B00/C/E00 unchanged because no toxicity fields enter them.
        for sid in TOXICITY_SPECIFIC_SCENARIOS:
            if sid not in E00:
                B00_raw[sid] = B00_raw["clean"].copy()
                B00_norm[sid] = B00_norm["clean"].copy()
                C_raw[sid] = C_raw["clean"].copy()
                C_norm[sid] = C_norm["clean"].copy()
                E00[sid] = E00["clean"].copy()
            parity_summary["max_abs_E00_new_T_stress_equals_clean"] = max(
                parity_summary["max_abs_E00_new_T_stress_equals_clean"],
                float(np.max(np.abs(E00[sid] - E00["clean"]))),
            )
        # M21.1 parity on clean A/B/E00.
        b_m211 = np.asarray(m211["ab_norm_clean"]["B_norm_clean"], dtype=float)
        e0_m211 = np.asarray(m211["ensemble_predictions"]["E00"]["clean"], dtype=float)
        dA = float(np.max(np.abs(A_norm["clean"] - a_m211)))
        dB = float(np.max(np.abs(B00_norm["clean"] - b_m211)))
        dE = float(np.max(np.abs(E00["clean"] - e0_m211)))
        if max(dA, dB, dE) > 1e-9:
            raise M22ReferenceError(f"M21.1 clean parity failed at {key}: {dA},{dB},{dE}")
        parity_summary["max_abs_A_clean_vs_m21_1"] = max(parity_summary["max_abs_A_clean_vs_m21_1"], dA)
        parity_summary["max_abs_B00_clean_vs_m21_1"] = max(parity_summary["max_abs_B00_clean_vs_m21_1"], dB)
        parity_summary["max_abs_E00_clean_vs_m21_1"] = max(parity_summary["max_abs_E00_clean_vs_m21_1"], dE)
        # M19A component parity.
        m19_comp = m19["component_clean_normalized"]
        for name, our in (("A_ORIGINAL", A_norm["clean"]), ("B_ORIGINAL", B00_norm["clean"]), ("C_ORIGINAL", C_norm["clean"])):
            diff = float(np.max(np.abs(our - np.asarray(m19_comp[name], dtype=float))))
            keyname = {"A_ORIGINAL": "max_abs_A_clean_vs_m19a_A_ORIGINAL", "B_ORIGINAL": "max_abs_B00_clean_vs_m19a_B_ORIGINAL", "C_ORIGINAL": "max_abs_C_clean_vs_m19a_C_ORIGINAL"}[name]
            parity_summary[keyname] = max(parity_summary[keyname], diff)
            if diff > tol:
                raise M22ReferenceError(f"M19A component parity failed {name}:{key}: {diff}")
        a_tox = np.asarray(m19_comp["A_TOX"], dtype=float)
        b_tox = np.asarray(m19_comp["B_TOX"], dtype=float)
        c_orig = np.asarray(m19_comp["C_ORIGINAL"], dtype=float)
        # M12C clean reconstruction = (A_TOX + B_TOX + C_ORIGINAL)/3; compare stored clean_predictions.
        m12c_clean = _pred_array(m12c["clean_predictions"], val_ids, f"M12C_CODED:{key}")
        m12c_recon = (a_tox + b_tox + c_orig) / 3.0
        d_m12c = float(np.max(np.abs(m12c_recon - m12c_clean)))
        if d_m12c > 1e-9:
            raise M22ReferenceError(f"M12C coded clean reconstruction failed {key}: {d_m12c}")
        parity_summary["max_abs_M12C_CODED_clean_reconstruction"] = max(parity_summary["max_abs_M12C_CODED_clean_reconstruction"], d_m12c)
        # M19 A02 reconstruction = (A_ORIGINAL + B_TOX + C_ORIGINAL)/3 vs stored candidate_clean_predictions.
        a02_recon = (np.asarray(m19_comp["A_ORIGINAL"], dtype=float) + b_tox + c_orig) / 3.0
        a02_stored = np.asarray(m19["candidate_clean_predictions"]["M19_A02_COX_TOX_ONLY"], dtype=float)
        d_a02 = float(np.max(np.abs(a02_recon - a02_stored)))
        if d_a02 > 1e-9:
            raise M22ReferenceError(f"M19 A02 clean reconstruction failed {key}: {d_a02}")
        parity_summary["max_abs_M19_A02_clean_reconstruction"] = max(parity_summary["max_abs_M19_A02_clean_reconstruction"], d_a02)
        # Scores.
        scores["A_norm"][key] = _score(context, key, A_norm["clean"], "A_norm")
        scores["B00_raw"][key] = _score(context, key, B00_raw["clean"], "B00_raw")
        scores["B00_norm"][key] = _score(context, key, B00_norm["clean"], "B00_norm")
        scores["C_raw"][key] = _score(context, key, C_raw["clean"], "C_raw")
        scores["C_norm"][key] = _score(context, key, C_norm["clean"], "C_norm")
        scores["E00"][key] = _score(context, key, E00["clean"], "E00")
        scores["B_TOX_norm"][key] = _score(context, key, b_tox, "B_TOX_norm")
        scores["A_TOX_norm"][key] = _score(context, key, a_tox, "A_TOX_norm")
        scores["M19_A02"][key] = _score(context, key, a02_stored, "M19_A02")
        scores["M12C_CODED"][key] = _score(context, key, m12c_clean, "M12C_CODED")
        # Scenario scores for cleaned references.
        b_tox_sids = set(scenario_primaries["B_TOX_norm"].keys())
        for sid in SCENARIO_ORDER_ALL:
            scenario_primaries["E00"][sid][key] = _score(context, key, E00[sid], f"E00:{sid}")
            scenario_primaries["B00_norm"][sid][key] = _score(context, key, B00_norm[sid], f"B00:{sid}")
        # Historical M19A candidate scenario c_index values are stored aggregate per fold (26 scenarios).
        # We record them separately below for E01 reproduction checks; here only M12C/B_TOX clean available.
        ref_folds[key] = {
            "val_ids": val_ids,
            "A_norm": A_norm,
            "B00_raw": B00_raw,
            "B00_norm": B00_norm,
            "C_raw": C_raw,
            "C_norm": C_norm,
            "E00": E00,
            "B_TOX_clean_norm": b_tox,
            "A_TOX_clean_norm": a_tox,
            "M19_A02_clean": a02_stored,
            "M12C_CODED_clean": m12c_clean,
            "M19A_candidate_scenario_c_index_A02": {k: float(v) for k, v in m19["candidate_scenario_c_index"]["M19_A02_COX_TOX_ONLY"].items()},
            "M19A_B_TOX_scenario_available": False,
        }
    # Historical compact 5-fold clean scores (never fabricate 15-fold).
    compact_scores = []
    for key, ck in sorted(m12c_compact.items()):
        val_ids = list(context.fold_index[key]["val_ids"])
        pred = _pred_array(ck["clean_predictions"], val_ids, f"M12C_COMPACT:{key}")
        sc = _score(context, key, pred, "M12C_COMPACT")
        scores["M12C_COMPACT_HIST_5FOLD"][key] = sc
        compact_scores.append(sc)
    primary = {name: aggregate_primary(sc)["primary_c_index"] for name, sc in scores.items() if scores[name]}
    # Expected reference checks.
    exp = EXPECTED_K03_REFERENCE
    checks = {
        "E00_clean_primary_exact": abs(primary["E00"] - exp["clean_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "E00_repeat_2027_exact": abs(aggregate_primary(scores["E00"])["repeat_means"]["2027"] - exp["repeat_2027_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "A_norm_clean_primary_exact": abs(primary["A_norm"] - exp["component_a_standalone_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "B00_norm_clean_primary_exact": abs(primary["B00_norm"] - exp["component_b_standalone_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "C_raw_clean_primary_exact": abs(primary["C_raw"] - exp["component_c_raw_standalone_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "C_norm_clean_primary_exact": abs(primary["C_norm"] - exp["component_c_standardized_primary"]) <= float(config["numerical_tolerances"]["reference_score_primary_tol"]),
        "B_TOX_clean_primary_exact": abs(primary["B_TOX_norm"] - EXPECTED_M12C_CODED["component_b_tox_primary"]) <= 1e-12,
        "A_TOX_clean_primary_exact": abs(primary["A_TOX_norm"] - EXPECTED_M12C_CODED["component_a_tox_primary"]) <= 1e-12,
        "M12C_CODED_clean_primary_exact": abs(primary["M12C_CODED"] - EXPECTED_M12C_CODED["clean_primary"]) <= 1e-12,
        "M19_A02_clean_primary_exact": abs(primary["M19_A02"] - EXPECTED_M19A_A02["clean_primary"]) <= 1e-12,
        "M21_1_clean_AB_parity": max(parity_summary["max_abs_A_clean_vs_m21_1"], parity_summary["max_abs_B00_clean_vs_m21_1"]) <= 1e-12,
        "M19A_component_clean_parity": max(parity_summary["max_abs_A_clean_vs_m19a_A_ORIGINAL"], parity_summary["max_abs_B00_clean_vs_m19a_B_ORIGINAL"], parity_summary["max_abs_C_clean_vs_m19a_C_ORIGINAL"]) <= tol,
        "new_T_stress_E00_invariant": parity_summary["max_abs_E00_new_T_stress_equals_clean"] <= 1e-12,
    }
    # Reference E00 scenario groups expected K03 exact checks.
    e0_scen_primary = {sid: aggregate_primary(sc)["primary_c_index"] for sid, sc in scenario_primaries["E00"].items()}
    frozen_scores = {s: e0_scen_primary[s] for s in FROZEN_ROBUSTNESS_SCENARIOS}
    schedule_scores = {s: e0_scen_primary[s] for s in FROZEN_SCHEDULE_SCENARIOS}
    worst_frozen = min(frozen_scores, key=lambda s: (frozen_scores[s], s))
    worst_schedule = min(schedule_scores, key=lambda s: (schedule_scores[s], s))
    checks.update({
        "E00_worst_frozen_scenario_exact": worst_frozen == exp["worst_frozen_scenario"],
        "E00_worst_frozen_primary_exact": abs(frozen_scores[worst_frozen] - exp["worst_frozen_primary"]) <= 1e-12,
        "E00_mean_frozen_primary_exact": abs(float(np.mean(list(frozen_scores.values()))) - exp["mean_frozen_primary"]) <= 1e-12,
        "E00_worst_schedule_scenario_exact": worst_schedule == exp["worst_schedule_scenario"],
        "E00_worst_schedule_primary_exact": abs(schedule_scores[worst_schedule] - exp["worst_schedule_primary"]) <= 1e-12,
        "E00_mean_schedule_primary_exact": abs(float(np.mean(list(schedule_scores.values()))) - exp["mean_schedule_primary"]) <= 1e-12,
    })
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise M22ReferenceError(f"Reference checks failed: {failed}")
    # Historical compact evidence block (5 folds only).
    compact_primary_hist = float(np.mean(compact_scores)) if compact_scores else None
    report = {
        "schema_version": "m22-reference-reconstruction-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "checks": checks,
        "parity_summary": parity_summary,
        "reference_primaries": primary,
        "reference_aggregates": {name: aggregate_primary(sc) for name, sc in scores.items() if scores[name]},
        "k03_reference": {
            "clean_primary": primary["E00"],
            "repeat_means": aggregate_primary(scores["E00"])["repeat_means"],
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_primary": frozen_scores[worst_frozen],
            "mean_frozen_primary": float(np.mean(list(frozen_scores.values()))),
            "worst_schedule_scenario": worst_schedule,
            "worst_schedule_primary": schedule_scores[worst_schedule],
            "mean_schedule_primary": float(np.mean(list(schedule_scores.values()))),
            "all_scenario_primaries": e0_scen_primary,
            "scenario_fold_scores": {sid: {f"{k[0]}:{k[1]}": float(v) for k, v in sc.items()} for sid, sc in scenario_primaries["E00"].items()},
        },
        "component_reference_primaries": {
            "A_norm": primary["A_norm"], "B00_raw": primary["B00_raw"], "B00_norm": primary["B00_norm"],
            "C_raw": primary["C_raw"], "C_norm": primary["C_norm"],
            "A_TOX_norm": primary["A_TOX_norm"], "B_TOX_norm": primary["B_TOX_norm"],
        },
        "historical_references": {
            "M12C_TOXICITY_CODED": {
                "clean_primary": primary["M12C_CODED"],
                "clean_repeat_means": aggregate_primary(scores["M12C_CODED"])["repeat_means"],
                "component_b_tox_primary": primary["B_TOX_norm"],
                "component_a_tox_primary": primary["A_TOX_norm"],
                "scope": "accepted 15-fold historical M12C evidence reconstructed from checksum-verified M19A/M12C checkpoints; not newly trained in M22",
            },
            "M12C_TOXICITY_COMPACT": {
                "historical_scope": "five frozen repeat-2027 folds only; no 15-fold historical evidence exists and none fabricated",
                "fold_keys": [f"{k[0]}:{k[1]}" for k in sorted(scores["M12C_COMPACT_HIST_5FOLD"])],
                "clean_fold_c_index": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(scores["M12C_COMPACT_HIST_5FOLD"].items())},
                "mean_of_five_fold_clean_c_index": compact_primary_hist,
                "definition_note": "historical M12C compact toxicity feature block direct feature-definition audit uses the accepted M12C builder; no M22 survival model is trained from this historical definition",
            },
            "M19_A02_COX_TOX_ONLY": {
                "clean_primary": primary["M19_A02"],
                "clean_repeat_means": aggregate_primary(scores["M19_A02"])["repeat_means"],
                "scope": "historical B-only coded-toxicity replacement ensemble (A_ORIGINAL + B_TOX + C_ORIGINAL)/3; exact M22 B01/E01 clean parity is verified in the fold campaign",
            },
        },
        "m21_checkpoint_root": config["reference_contract"]["m21_checkpoint_root"],
        "m21_1_checkpoint_root": config["reference_contract"]["m21_1_checkpoint_root"],
        "m19_checkpoint_root": config["reference_contract"]["m19_checkpoint_root"],
        "m12c_checkpoint_root": config["reference_contract"]["m12c_checkpoint_root"],
        "historical_fold_scenario_A02_c_index_present": True,
        "reference_fold_data_private_only": True,
    }
    return report, ref_folds


def build_novelty_assessment(repo_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    sources = list(config.get("novelty_matrix_sources", []))
    extra = [
        "src/novartis_pfs/m12c/stress.py",
        "src/novartis_pfs/m19/objectives.py",
        "src/novartis_pfs/m21_1/math_core.py",
        "configs/m12c_clinical_information_recovery.json",
        "configs/m19_asymmetric_residual_survival.json",
        "configs/m21_anonymous_phenotype_learning.json",
        "reports/m12c_feature_manifest.json",
        "reports/m19a_factorial_results.json",
    ]
    hashes = {}
    for rel in sorted(set(sources + extra)):
        p = root / rel
        if not p.is_file():
            raise M22ReferenceError(f"Novelty source file missing: {rel}")
        hashes[rel] = sha256_file(p)
    matrix = {
        "M5_toxicity_and_history_processing": {
            "historical_sources": ["src/novartis_pfs/features/m5_factory.py"],
            "what_was_tested": "coarse safety/history/concomitant-medication summaries and acquisition proxies; toxicity slots excluded from restricted transfer spaces",
            "toxicity_representation": "compact counts/coherence/longitudinal summaries; no support-aware prevalence pooling, TF-IDF, empirical composition shrinkage, masked-set rank-2 SVD or baseline-adjusted residuals",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M5 did not model sparse toxicity category composition or positive-patient support thresholds.",
        },
        "M12C_TOXICITY_COMPACT_and_CODED": {
            "historical_sources": ["src/novartis_pfs/m12c/features.py", "src/novartis_pfs/m12c/runner.py", "configs/m12c_clinical_information_recovery.json"],
            "what_was_tested": "M12C_TOXICITY_COMPACT (21 T_COMPACT features incl. totals/logs/multi/flags/AEACNRIB/documentation flags) and M12C_TOXICITY_CODED (95 supported independent masked slot counts plus T_COMPACT and documentation flags); both components A and B refit together; 15-fold coded Stage C evaluated; compact Stage B five-fold only",
            "toxicity_representation": "independent sparse raw-slot count columns and coherence flags without positive-support pooling or sample-normalized composition/TF-IDF/SVD/conditional-burden residuals",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M22 B01 preserves historical coded features exactly only as diagnostic comparator; M22 B02-B10 use separate fit/transform operations with fixed positive-support=10 rare pooling, TF/TF-IDF, empirical shrinkage, rank-2 SVD, and baseline Ridge residuals. M22 never adds AEACNRIB to new representations.",
        },
        "M19A_asymmetric_toxicity_replacement": {
            "historical_sources": ["src/novartis_pfs/m19/asymmetric.py", "src/novartis_pfs/m19/features.py", "reports/m19a_factorial_results.json"],
            "what_was_tested": "factorial replacement of component A and/or B with M12C CODED toxicity features; A02 replaced only component B; A01 reproduced M12C; A03 replaced only component A",
            "toxicity_representation": "same historical M12C T_COMPACT+T_CODED independent slots with four documentation-sensitive flags and AEACNRIB; preprocessing M19 make_toxicity_preprocessor",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M19A A02 is historical reference only. M22 tests nine new representations in a matched ladder against B00 original and B01 historical coded, including new support-aware pooling, composition, TF/TF-IDF, shrinkage, SVD2, conditional burden and documentation-only diagnostic D01; new 36-scenario robustness includes six toxicity-specific stresses.",
        },
        "M19B_residual_toxicity_correction": {
            "historical_sources": ["src/novartis_pfs/m19/residual.py", "src/novartis_pfs/m19/objectives.py", "src/novartis_pfs/m19/crossfit.py"],
            "what_was_tested": "nested cross-fitted residual risk correction added to frozen K03 around A+B+C_crossfit offset using Z_TOX (M12C T_COMPACT+T_CODED excluding 4 documentation flags) or prior-sequence features, linear or XGBoost, centered/capped correction",
            "toxicity_representation": "M12C toxicity features enter a separate additive residual model; survival model is not component B replacement; component B unchanged",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M22 B02-B10 replace component B directly inside the fixed equal-third K03 arithmetic and never learn a K03 residual correction or survival-offset objective. M22 B10 baseline-adjusted documented burden is auxiliary Ridge target residual (log1p total on clinical baseline covariates), not a survival residual correction.",
        },
        "M19R_H3_proposal": {
            "historical_sources": ["reports/m19r_original_research_hypotheses.md", "reports/M19R_independent_scientific_review.md"],
            "what_was_tested": "proposal only; H3 had never been executed in any prior campaign",
            "toxicity_representation": "proposed support-aware burden/composition/breadth/rank-2 masked-set reconstruction",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M22 is the first execution of H3 in locked mathematical form: fixed support threshold 10, rare pooling, empirical shrinkage alpha=2, fixed rank-2 neutral-imputed SVD, matched non-latent controls B03/B05, six toxicity-specific stresses, full 15 folds.",
        },
        "M21_categorical_representation_learning": {
            "historical_sources": ["src/novartis_pfs/m21/fold.py", "src/novartis_pfs/m21/categorical.py", "configs/m21_anonymous_phenotype_learning.json"],
            "what_was_tested": "anonymous baseline categorical R/M/T/S tuple, MCA4, NMF4, LCA4, masked shared 4-d reconstruction, independent categorical control and random projection; component C replacement",
            "toxicity_representation": "none; categories were baseline receptor/metastatic/therapy/stage fields; toxicity fields were not represented",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M22 applies low-rank/set/composition ideas to sparse toxicity detail views inside component B, with separate support-aware pooling, TF-IDF, shrinkage, rank-2 SVD2 and conditional baseline burden; not a re-run of M21 categorical phenotype families or component C replacement.",
        },
        "M21_1_regularization_decomposition": {
            "historical_sources": ["src/novartis_pfs/m21_1/math_core.py", "configs/m21_1_regularization_decomposition.json"],
            "what_was_tested": "component-C linear ranker regularization/duplication/projection geometry; no toxicity features; no component B replacement",
            "same_mathematical_form_as_M22": False,
            "distinctness": "No overlap; M22 does not combine M21.1 regularization with toxicity or change component C.",
        },
        "M21_2_explicit_complementarity": {
            "historical_sources": ["src/novartis_pfs/m21_2/objective.py", "configs/m21_2_explicit_complementarity.json"],
            "what_was_tested": "component-C convex complementarity objective with cross-fitted A+B offsets; no toxicity features; fixed equal ensemble weights",
            "same_mathematical_form_as_M22": False,
            "distinctness": "M22 does not modify component C, objective or weights; complementarity analysis in M22 is purely diagnostic of fixed A/C vs candidate B replacement, not an optimized objective.",
        },
    }
    novel_mechanisms = [
        "positive-patient support threshold 10 applied separately per view for rare pooling (vs nonmissing support or unfiltered slots)",
        "support-aware log-count representation with pooled rare mass and separate rare-breadth feature (B04)",
        "within-view support-aware composition shares with pooled rare category and deterministic entropy/effective breadth/Simpson summaries (B05) and matched unpooled breadth control (B03)",
        "term-frequency-only L2-normalized per-view representation (B06) and training-only IDF-weighted variant (B07) with rare support computed as union patient count",
        "deterministic empirical within-view composition shrinkage alpha=2.0 toward training marginal composition (B08)",
        "fixed rank-2 truncated SVD of log1p masked toxicity detail matrix with training-mean neutral imputation, deterministic sign/order, constant-column exclusion and supplementary-row projection (B09)",
        "baseline-adjusted documented burden residuals from cross-fitted ordinary Ridge on 24 compact baseline clinical covariates only (B10)",
        "separate documentation-only diagnostic coherence block D01 and ED01 excluded from promotion routes",
        "six new toxicity-specific validation stress operators T01-T06 including training-support rare pruning and deterministic patient-field hash thinning",
    ]
    return {
        "schema_version": "m22-novelty-assessment-v1",
        "date": config["date"],
        "milestone": "M22",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "novelty_gate_passed": True,
        "equivalent_historical_experiment_found": False,
        "decision": "DISTINCT_MATHEMATICAL_FORM_AND_PANEL_NOT_EQUIVALENT_TO_PRIOR_CAMPAIGNS",
        "comparison_matrix": matrix,
        "novel_mechanisms": novel_mechanisms,
        "source_hashes_sha256": hashes,
        "conclusion": "Existing M5/M12C/M19A/M19B/M21/M21_1/M21_2 toxicity processing did not test this support-aware masked-set representation ladder, fixed rank-2 toxicity-detail SVD, TF-IDF control, empirical shrinkage, conditional baseline burden residuals, or six toxicity-specific stresses. B01 is an explicitly labeled historical reproduction comparator and is not counted as a novel M22 mechanism.",
        "no_assumption_of_improvement": True,
    }
