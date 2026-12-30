"""Strict scenario resolution and checkpoint validation for M30.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    M30_CHECKPOINT_SCHEMA,
    M30_CONFIG_FILE_SHA256,
    M30_EXPERIMENT_FINGERPRINT,
    M30_IMPLEMENTATION_COMBINED_SHA256,
    M30_PRIVATE_ARTIFACTS_ROOT,
    PANEL_IDS,
    STRESS_STATES,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)


class M301ScenarioError(RuntimeError):
    """Missing, unknown, misaligned or substituted M30 scenario evidence."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise M301ScenarioError(f"Missing checkpoint: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M301ScenarioError(f"Unreadable checkpoint {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise M301ScenarioError(f"Checkpoint is not an object: {path.name}")
    return payload


def verify_m30_checkpoint(payload: Mapping[str, Any], key: tuple[int, int], *, context: Any) -> None:
    """Verify checksum, identity and frozen membership of one M30 fold checkpoint."""
    if "checkpoint_sha256" not in payload:
        raise M301ScenarioError(f"Fold {key} checkpoint missing checksum")
    body = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
    actual = sha256_text(compact_canonical_json(body))
    if actual != payload.get("checkpoint_sha256"):
        raise M301ScenarioError(f"Fold {key} checkpoint checksum mismatch (tampered)")
    expected = {
        "schema_version": M30_CHECKPOINT_SCHEMA,
        "config_sha256": M30_CONFIG_FILE_SHA256,
        "experiment_fingerprint": M30_EXPERIMENT_FINGERPRINT,
        "implementation_combined_sha256": M30_IMPLEMENTATION_COMBINED_SHA256,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "fold_key": f"{int(key[0])}:{int(key[1])}",
        "status": "COMPLETE",
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise M301ScenarioError(f"Fold {key} checkpoint identity mismatch ({field})")
    meta = context.fold_index.get(key)
    if meta is None:
        raise M301ScenarioError(f"Fold {key} is not present in frozen context")
    split = str(payload.get("split_fingerprint"))
    if split != str(meta["expected"]["fingerprint"]):
        raise M301ScenarioError(f"Fold {key} split fingerprint mismatch")
    train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
    val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
    if payload.get("repeat_index") != int(meta.get("repeat_index", payload.get("repeat_index", -1))):
        raise M301ScenarioError(f"Fold {key} checkpoint repeat_index mismatch")
    if payload.get("train_membership_sha256") != train_sha:
        raise M301ScenarioError(f"Fold {key} train membership hash mismatch")
    if payload.get("val_membership_sha256") != val_sha:
        raise M301ScenarioError(f"Fold {key} validation membership hash mismatch")


def load_m30_fold_payloads(
    repo_root: str | Path,
    context: Any,
    *,
    artifacts_root: str | Path = M30_PRIVATE_ARTIFACTS_ROOT,
) -> dict[tuple[int, int], dict[str, Any]]:
    root = Path(repo_root).resolve()
    base = Path(artifacts_root)
    if not base.is_absolute():
        base = root / base
    keys = sorted(context.fold_index)
    if len(keys) != 15:
        raise M301ScenarioError(f"Expected 15 frozen folds, got {len(keys)}")
    payloads: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        p = base / "folds" / f"fold_{int(key[0])}_{int(key[1])}.json"
        payload = _load_json(p)
        verify_m30_checkpoint(payload, key, context=context)
        payloads[key] = payload
    return payloads


def resolve_scenario_predictions(
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    scenario_id: str,
    expected_panel_ids: Sequence[str] = PANEL_IDS,
    expected_rows: int | None = None,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Resolve one named scenario strictly from scenario-specific checkpoint arrays.

    Missing or unknown scenarios, malformed arrays, row misalignment, duplicate/missing
    candidates and clean-frame substitution without provenance are rejected.
    """
    if scenario_id not in STRESS_STATES:
        raise M301ScenarioError(f"Unknown scenario id: {scenario_id}")
    keys = sorted(fold_payloads)
    if not keys:
        raise M301ScenarioError("No fold payloads supplied")
    out: dict[str, dict[tuple[int, int], np.ndarray]] = {rid: {} for rid in expected_panel_ids}
    seen_ids: set[tuple[int, int]] = set()
    for key in keys:
        if key in seen_ids:
            raise M301ScenarioError(f"Duplicate fold key {key}")
        seen_ids.add(key)
        payload = fold_payloads[key]
        panels = payload.get("scenario_panel_predictions")
        provenance = payload.get("scenario_input_provenance")
        if not isinstance(panels, dict) or not isinstance(provenance, dict):
            raise M301ScenarioError(f"Fold {key} missing scenario panels/provenance")
        if set(panels) != set(STRESS_STATES):
            missing = sorted(set(STRESS_STATES) - set(panels))
            extra = sorted(set(panels) - set(STRESS_STATES))
            raise M301ScenarioError(f"Fold {key} scenario set mismatch missing={missing} extra={extra}")
        if set(provenance) != set(STRESS_STATES):
            raise M301ScenarioError(f"Fold {key} scenario provenance set mismatch")
        if scenario_id not in panels:
            raise M301ScenarioError(f"Missing scenario {scenario_id} in fold {key}")
        prov = provenance[scenario_id]
        if not isinstance(prov, dict):
            raise M301ScenarioError(f"Scenario provenance malformed {scenario_id}:{key}")
        for rep, rec in prov.items():
            if not isinstance(rec, dict):
                raise M301ScenarioError(f"Scenario provenance record malformed {scenario_id}:{key}:{rep}")
            if rec.get("scenario_id") != scenario_id:
                raise M301ScenarioError(
                    f"Scenario provenance identity mismatch {scenario_id}:{key}:{rep}: {rec.get('scenario_id')}"
                )
            if rec.get("query_ids_sha256") != payload.get("val_membership_sha256"):
                raise M301ScenarioError(f"Scenario query alignment mismatch {scenario_id}:{key}:{rep}")
        if scenario_id != "clean" and "clean" in provenance and isinstance(provenance["clean"], dict):
            # A non-clean scenario may share an identical input frame (legitimate no-op), but
            # it must carry its own scenario provenance record, never a copy of clean metadata.
            if prov == provenance["clean"]:
                raise M301ScenarioError(f"Scenario provenance copied from clean frame: {scenario_id}:{key}")
        row_map = panels[scenario_id]
        if not isinstance(row_map, dict):
            raise M301ScenarioError(f"Scenario panel malformed {scenario_id}:{key}")
        if set(row_map) != set(expected_panel_ids):
            missing = sorted(set(expected_panel_ids) - set(row_map))
            extra = sorted(set(row_map) - set(expected_panel_ids))
            raise M301ScenarioError(f"Scenario panel row mismatch {scenario_id}:{key} missing={missing} extra={extra}")
        for rid in expected_panel_ids:
            raw = np.asarray(row_map[rid], dtype=float)
            if raw.ndim != 1:
                raise M301ScenarioError(f"Scenario array not 1D {scenario_id}:{rid}:{key}")
            if expected_rows is not None and len(raw) != expected_rows:
                raise M301ScenarioError(
                    f"Scenario array row mismatch {scenario_id}:{rid}:{key}: {len(raw)} != {expected_rows}"
                )
            if len(raw) == 0 or not bool(np.isfinite(raw).all()):
                raise M301ScenarioError(f"Non-finite/empty scenario array {scenario_id}:{rid}:{key}")
            out[rid][key] = raw.copy()
    return out


def validate_scenario_panel_integrity(
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed scenario integrity audit across all folds.

    Checks complete 45-state scenario sets, aligned panel rows, per-scenario provenance
    identity and detects clean-frame substitution: when a non-clean scenario changes any
    representation input relative to clean, its panel predictions cannot be identical to
    clean for every row and every fold. Legitimate identical-input no-op scenarios are
    allowed and recorded separately.
    """
    keys = sorted(fold_payloads)
    # Resolve every scenario strictly; fold validation row counts differ by fold.
    all_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for sid in STRESS_STATES:
        all_arrays[sid] = resolve_scenario_predictions(fold_payloads, scenario_id=sid)
    changed_input: list[str] = []
    identical_input: list[str] = []
    all_equal_clean: list[str] = []
    per_scenario: dict[str, Any] = {}
    for sid in STRESS_STATES:
        if sid == "clean":
            continue
        input_changed_folds = 0
        for key in keys:
            cl = fold_payloads[key]["scenario_input_provenance"]["clean"]
            sp = fold_payloads[key]["scenario_input_provenance"][sid]
            if any(sp[r].get("frame_sha256") != cl[r].get("frame_sha256") for r in cl):
                input_changed_folds += 1
        all_eq = True
        changed_rows: set[str] = set()
        for rid in PANEL_IDS:
            for key in keys:
                if not np.array_equal(all_arrays[sid][rid][key], all_arrays["clean"][rid][key]):
                    all_eq = False
                    changed_rows.add(rid)
        if input_changed_folds:
            changed_input.append(sid)
        else:
            identical_input.append(sid)
        if all_eq:
            all_equal_clean.append(sid)
        if input_changed_folds and all_eq:
            raise M301ScenarioError(
                f"Scenario {sid} changes inputs in {input_changed_folds} folds but predictions are identical to clean"
            )
        per_scenario[sid] = {
            "input_changed_fold_count": input_changed_folds,
            "all_predictions_identical_to_clean": bool(all_eq),
            "rows_with_any_prediction_change": sorted(changed_rows),
        }
    return {
        "status": "PASS",
        "all_checks_passed": True,
        "fold_count": len(keys),
        "scenario_count": len(STRESS_STATES),
        "panel_row_count": len(PANEL_IDS),
        "rows_per_fold_min": min(len(all_arrays["clean"][PANEL_IDS[0]][k]) for k in keys),
        "rows_per_fold_max": max(len(all_arrays["clean"][PANEL_IDS[0]][k]) for k in keys),
        "changed_input_scenarios": changed_input,
        "identical_input_legitimate_noop_scenarios": identical_input,
        "all_predictions_equal_clean_scenarios": all_equal_clean,
        "clean_frame_substitution_detected": False,
        "per_scenario": per_scenario,
    }


def assert_no_accidental_clean_substitution(
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    scenario_id: str,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    *,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]] | None = None,
) -> None:
    """Reject passing the clean panel under a non-clean scenario label."""
    if scenario_id == "clean":
        return
    if clean_arrays is None:
        clean_arrays = resolve_scenario_predictions(fold_payloads, scenario_id="clean")
    keys = sorted(fold_payloads)
    # If the panel equals clean everywhere, require explicit identical input provenance.
    all_equal = all(
        np.array_equal(np.asarray(arrays[rid][key]), np.asarray(clean_arrays[rid][key]))
        for rid in arrays for key in keys
    )
    if not all_equal:
        return
    for key in keys:
        cl = fold_payloads[key]["scenario_input_provenance"]["clean"]
        sp = fold_payloads[key]["scenario_input_provenance"][scenario_id]
        if any(sp[r].get("frame_sha256") != cl[r].get("frame_sha256") for r in cl):
            raise M301ScenarioError(
                f"Clean frame substituted for changed-input scenario {scenario_id} at fold {key}"
            )
