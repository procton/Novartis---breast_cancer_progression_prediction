"""M9.4B predeclared confirmation evaluation and irreversible-access safeguards.

Not authorized or executed in M9.4A. The state machine requires explicit Owner
authorization env vars and the locked protocol SHA-256. Primary execution:

1. acquires an exclusive persistent-on-crash execution lock;
2. generates and freezes/checksums clean + all 20 stress predictions;
3. loads and verifies frozen arrays/patient alignment from disk;
4. exclusively persists a confirmation access-intent marker BEFORE invoking
   the confirmation target loader;
5. scores exclusively from the verified frozen arrays loaded from disk;
6. writes aggregate reports then exclusively writes an immutable receipt.

The access-intent marker remains on target/scoring/reporting failure and no
new primary execution may start while marker or receipt exists. ``--verify-only``
requires an existing valid completed receipt before any target access and runs
exact reproduction in isolated temporary directories without modifying any
original artifact. Production execution enforces canonical protocol marker/
receipt/output paths; explicitly isolated test-only roots remain available for
synthetic tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m9_4.config import (
    M94_AUTH_FLAG,
    M94_AUTH_REFERENCE,
    M94_CHALLENGER_ID,
    M94_CTRL_ID,
    M94_EXPECTED_CONFIRM_CENSORED,
    M94_EXPECTED_CONFIRM_EVENTS,
    M94_EXPECTED_CONFIRM_SIZE,
    M94_FROZEN_SCENARIOS,
    M94_LOCKED_SHA_ENV,
    M94_PANEL_IDS,
    M94_SCHEDULE_SCENARIOS,
    canonical_json,
    resolve_repo_path,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m9_4.support import evaluate_predictions_on_targets

M94_FROZEN_PREDICTION_SCHEMA = "m9-4-frozen-confirmation-predictions-v2"
M94_ACCESS_INTENT_SCHEMA = "m9-4-confirmation-access-intent-v1"
M94_RECEIPT_SCHEMA = "m9-4-confirmation-evaluation-receipt-v1"
M94_LOCK_FILENAME = "evaluation_execution.lock"


class M94AuthorizationError(RuntimeError):
    """Missing/invalid explicit confirmation authorization or protocol hash."""


class M94ConfirmationAccessError(RuntimeError):
    """Confirmation access ordering, canonical location, lock, receipt or immutable-reproduction violation."""


def _sanitize_prediction_metadata(value: Any) -> Any:
    """Remove volatile execution-only fields so frozen prediction checksums are deterministic."""

    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            k = str(key)
            if "private" in k or k.endswith("_seconds") or "timestamp" in k or k.endswith("_rss_kb") or k == "wall_seconds":
                continue
            out[k] = _sanitize_prediction_metadata(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_prediction_metadata(v) for v in value]
    return value


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).astype("<f8"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def _ids_sha256(ids: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(str(x) for x in ids)) + "\n")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _exclusive_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Create path exclusively with fsync; existing files are never overwritten."""

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise M94ConfirmationAccessError(f"M9.4 exclusive artifact already exists: {path.name}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        # Leave any partially written exclusive artifact behind: persistent fail-closed intent.
        raise


def _metadata_checksum(meta: Mapping[str, Any], key: str = "artifact_checksum_sha256") -> str:
    body = {k: v for k, v in meta.items() if k != key}
    return sha256_text(canonical_json(body))


def _receipt_checksum(receipt: Mapping[str, Any], key: str = "receipt_checksum_sha256") -> str:
    body = {k: v for k, v in receipt.items() if k != key}
    return sha256_text(canonical_json(body))


def require_confirmation_authorization(
    config_sha: str,
    *,
    expected_protocol_sha256: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed Owner authorization and locked protocol hash gate."""

    env_map = os.environ if env is None else env
    flag = env_map.get(M94_AUTH_FLAG)
    if flag != "1":
        raise M94AuthorizationError(
            f"M9.4 EXECUTE_CONFIRMATION not authorized: set {M94_AUTH_FLAG}=1 after explicit Owner authorization"
        )
    ref = str(env_map.get(M94_AUTH_REFERENCE, "")).strip()
    if not ref:
        raise M94AuthorizationError(
            f"M9.4 EXECUTE_CONFIRMATION requires non-empty {M94_AUTH_REFERENCE}"
        )
    env_sha = str(env_map.get(M94_LOCKED_SHA_ENV, "")).strip()
    arg_sha = str(expected_protocol_sha256 or "").strip()
    if not env_sha and not arg_sha:
        raise M94AuthorizationError(
            f"M9.4 EXECUTE_CONFIRMATION requires locked protocol SHA-256 via {M94_LOCKED_SHA_ENV} or --expected-protocol-sha256"
        )
    if env_sha and env_sha != config_sha:
        raise M94AuthorizationError("M9.4 locked protocol SHA-256 env mismatch")
    if arg_sha and arg_sha != config_sha:
        raise M94AuthorizationError("M9.4 --expected-protocol-sha256 mismatch")
    if env_sha and arg_sha and env_sha != arg_sha:
        raise M94AuthorizationError("M9.4 env/argument locked protocol SHA-256 differ")
    return {
        "authorized": True,
        "authorization_reference": ref,
        "authorization_reference_sha256": sha256_text(ref),
        "protocol_sha256": config_sha,
    }


def _canonical_locations(config: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    safeguards = config["irreversible_access_safeguards"]
    root = resolve_repo_path(safeguards["prediction_artifact_root"]).resolve()
    marker = resolve_repo_path(safeguards["access_marker_path"]).resolve()
    receipt = resolve_repo_path(safeguards["receipt_path"]).resolve()
    if marker.parent != root or receipt.parent != root:
        raise M94ConfirmationAccessError("M9.4 protocol canonical marker/receipt paths are inconsistent with output root")
    return root, marker, receipt


def freeze_prediction_artifact(
    *,
    patient_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Sequence[float] | np.ndarray]],
    metadata: Mapping[str, Any],
    output_root: str | Path,
    protocol_config_sha256: str,
) -> dict[str, Any]:
    """Persist and checksum all clean/stress predictions with patient IDs inside the private artifact."""

    ids = [str(x) for x in patient_ids]
    if not ids or len(set(ids)) != len(ids):
        raise M94ConfirmationAccessError("M9.4 prediction freeze requires unique non-empty patient IDs")
    if ids != sorted(ids):
        raise M94ConfirmationAccessError("M9.4 prediction freeze requires canonical sorted patient IDs")
    if len(ids) != M94_EXPECTED_CONFIRM_SIZE:
        raise M94ConfirmationAccessError("M9.4 prediction freeze must contain exactly 172 confirmation patients")
    if set(predictions) != set(M94_PANEL_IDS):
        raise M94ConfirmationAccessError("M9.4 prediction freeze must contain exactly the two locked panel models")
    expected_cases = ["clean", *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]]
    arrays: dict[str, np.ndarray] = {}
    array_hashes: dict[str, str] = {}
    for cid in M94_PANEL_IDS:
        cases = predictions[cid]
        if tuple(cases) != tuple(expected_cases):
            raise M94ConfirmationAccessError(f"M9.4 prediction freeze case order/set mismatch: {cid}")
        for case_key in expected_cases:
            arr = np.asarray(cases[case_key], dtype=np.float64).reshape(-1)
            if len(arr) != len(ids) or not bool(np.isfinite(arr).all()):
                raise M94ConfirmationAccessError(f"M9.4 prediction freeze invalid array: {cid}:{case_key}")
            arrays[f"{case_key}__{cid}"] = arr
            array_hashes[f"{case_key}__{cid}"] = _array_sha256(arr)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    npz_path = root / "confirmation_predictions.npz"
    meta_path = root / "confirmation_predictions_manifest.json"
    tmp = npz_path.with_name(npz_path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        __patient_ids__=np.asarray(ids, dtype=str),
        **arrays,
    )
    tmp.replace(npz_path)
    meta: dict[str, Any] = {
        "schema_version": M94_FROZEN_PREDICTION_SCHEMA,
        "date": "2026-12-24",
        "protocol_config_sha256": str(protocol_config_sha256),
        "patient_ids_sorted_unique": True,
        "patient_ids_stored_in_private_npz": True,
        "patient_id_count": int(len(ids)),
        "patient_ids_sha256": _ids_sha256(ids),
        "panel_models": list(M94_PANEL_IDS),
        "case_keys": expected_cases,
        "case_count": len(expected_cases),
        "array_sha256": array_hashes,
        "predictions_npz_filename": npz_path.name,
        "predictions_npz_sha256": sha256_file(npz_path),
        "confirmation_outcomes_in_artifact": False,
        "targets_opened_before_freeze": False,
        "metadata": _sanitize_prediction_metadata(dict(metadata)),
    }
    meta["artifact_checksum_sha256"] = _metadata_checksum(meta)
    _atomic_write_json(meta_path, meta)
    return {
        "npz_path": npz_path,
        "manifest_path": meta_path,
        "metadata": meta,
        "checksum_sha256": meta["artifact_checksum_sha256"],
        "npz_sha256": meta["predictions_npz_sha256"],
        "patient_ids": ids,
    }


def _predictions_from_verified(verified: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    expected_cases = ["clean", *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]]
    predictions: dict[str, dict[str, np.ndarray]] = {cid: {} for cid in M94_PANEL_IDS}
    for key, arr in verified["arrays"].items():
        if "__" not in key:
            raise M94ConfirmationAccessError("M9.4 verified frozen array key invalid")
        case_key, cid = key.rsplit("__", 1)
        if cid not in predictions or case_key not in expected_cases:
            raise M94ConfirmationAccessError(f"M9.4 verified frozen array key unknown: {key}")
        predictions[cid][case_key] = np.asarray(arr, dtype=np.float64).reshape(-1)
    ordered: dict[str, dict[str, np.ndarray]] = {}
    for cid in M94_PANEL_IDS:
        if set(predictions[cid]) != set(expected_cases):
            raise M94ConfirmationAccessError(f"M9.4 verified frozen predictions incomplete for {cid}")
        ordered[cid] = {case_key: predictions[cid][case_key] for case_key in expected_cases}
    return ordered


def load_verified_prediction_artifact(
    freeze_paths: Mapping[str, Any],
    *,
    expected_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    npz_path = Path(freeze_paths["npz_path"])
    meta_path = Path(freeze_paths["manifest_path"])
    if not npz_path.is_file() or not meta_path.is_file():
        raise M94ConfirmationAccessError("M9.4 frozen prediction artifact files missing")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M94ConfirmationAccessError("M9.4 prediction manifest corrupt") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M94ConfirmationAccessError("M9.4 prediction manifest checksum mismatch")
    if meta.get("schema_version") != M94_FROZEN_PREDICTION_SCHEMA:
        raise M94ConfirmationAccessError("M9.4 prediction manifest schema mismatch")
    if sha256_file(npz_path) != meta.get("predictions_npz_sha256"):
        raise M94ConfirmationAccessError("M9.4 prediction NPZ checksum mismatch")
    if expected_protocol_sha256 is not None and meta.get("protocol_config_sha256") != expected_protocol_sha256:
        raise M94ConfirmationAccessError("M9.4 frozen prediction protocol hash mismatch")
    expected_cases = ["clean", *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]]
    expected_keys = {f"{case}__{cid}" for case in expected_cases for cid in M94_PANEL_IDS}
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != expected_keys | {"__patient_ids__"}:
            raise M94ConfirmationAccessError("M9.4 prediction NPZ key set mismatch")
        ids = [str(v) for v in np.asarray(z["__patient_ids__"]).reshape(-1).tolist()]
        arrays = {k: np.asarray(z[k], dtype=np.float64).reshape(-1) for k in expected_keys}
    n = int(meta.get("patient_id_count", -1))
    if n != M94_EXPECTED_CONFIRM_SIZE or len(ids) != n:
        raise M94ConfirmationAccessError("M9.4 frozen prediction patient count mismatch")
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise M94ConfirmationAccessError("M9.4 frozen prediction patient alignment not canonical unique sorted")
    if _ids_sha256(ids) != meta.get("patient_ids_sha256") or meta.get("patient_ids_sorted_unique") is not True:
        raise M94ConfirmationAccessError("M9.4 frozen prediction patient alignment hash mismatch")
    for key, arr in arrays.items():
        if len(arr) != n or not bool(np.isfinite(arr).all()):
            raise M94ConfirmationAccessError(f"M9.4 frozen prediction invalid array: {key}")
        if _array_sha256(arr) != meta["array_sha256"].get(key):
            raise M94ConfirmationAccessError(f"M9.4 frozen prediction array hash mismatch: {key}")
    verified = {"metadata": meta, "ids": ids, "arrays": arrays, "npz_path": npz_path, "manifest_path": meta_path}
    verified["predictions"] = _predictions_from_verified(verified)
    return verified


def load_confirmation_targets(
    data_root: str | Path,
    confirm_ids: Sequence[str],
    *,
    m3_config: Mapping[str, Any] | None = None,
    expected_ids_sha256: str | None = None,
) -> dict[str, Any]:
    """Open confirmation target columns only after predictions are frozen and intent persisted."""

    ids = [str(pid) for pid in confirm_ids]
    if len(ids) != M94_EXPECTED_CONFIRM_SIZE or len(set(ids)) != len(ids):
        raise M94ConfirmationAccessError("M9.4 confirmation target ID contract mismatch")
    if expected_ids_sha256 is not None and _ids_sha256(ids) != expected_ids_sha256:
        raise M94ConfirmationAccessError("M9.4 confirmation target ID hash mismatch vs frozen predictions")
    path = Path(data_root) / "train.csv"
    if not path.is_file():
        raise M94ConfirmationAccessError("M9.4 train.csv not found for confirmation targets")
    frame = pd.read_csv(
        path,
        usecols=["USUBJID", "PROGRESS", "PROGRESSDAY"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    frame.columns = [str(c) for c in frame.columns]
    if "USUBJID" not in frame.columns or "PROGRESS" not in frame.columns or "PROGRESSDAY" not in frame.columns:
        raise M94ConfirmationAccessError("M9.4 target columns missing from train.csv")
    frame = frame.loc[frame["USUBJID"].astype(str).isin(set(ids))].copy(deep=True)
    if len(frame) != len(ids):
        raise M94ConfirmationAccessError("M9.4 confirmation target rows missing/duplicated")
    if set(frame["USUBJID"].astype(str)) != set(ids):
        raise M94ConfirmationAccessError("M9.4 confirmation target ID set mismatch")
    frame["_order"] = frame["USUBJID"].astype(str).map({pid: i for i, pid in enumerate(ids)})
    frame = frame.sort_values("_order", kind="mergesort").reset_index(drop=True)
    if [str(v) for v in frame["USUBJID"].tolist()] != ids:
        raise M94ConfirmationAccessError("M9.4 confirmation target alignment mismatch")
    try:
        ev = pd.to_numeric(frame["PROGRESS"], errors="raise").astype(int).to_numpy()
        tm = pd.to_numeric(frame["PROGRESSDAY"], errors="raise").astype(float).to_numpy()
    except Exception as exc:
        raise M94ConfirmationAccessError("M9.4 confirmation target values non-numeric") from exc
    if not bool(np.isin(ev, [0, 1]).all()) or not bool(np.isfinite(tm).all()) or bool(np.any(tm <= 99.0)):
        raise M94ConfirmationAccessError("M9.4 confirmation target values violate Day-99 binary survival contract")
    if int((ev == 1).sum()) != M94_EXPECTED_CONFIRM_EVENTS or int((ev == 0).sum()) != M94_EXPECTED_CONFIRM_CENSORED:
        raise M94ConfirmationAccessError("M9.4 confirmation target event counts differ from locked 91/81 contract")
    return {
        "patient_ids": ids,
        "events": ev.astype(int),
        "times": tm.astype(float),
        "target_ids_sha256": _ids_sha256(ids),
        "n_patients": int(len(ids)),
        "events_count": int((ev == 1).sum()),
        "censored_count": int((ev == 0).sum()),
        "opened_after_prediction_freeze": True,
    }


def _validate_targets_alignment(
    targets: Mapping[str, Any], verified: Mapping[str, Any], *, context: str
) -> None:
    ids = list(verified["ids"])
    target_ids = [str(x) for x in targets.get("patient_ids", [])]
    if target_ids != ids:
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target alignment differs from verified frozen patient IDs")
    if targets.get("target_ids_sha256") not in (None, verified["metadata"]["patient_ids_sha256"]):
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target ID hash mismatch")
    ev = np.asarray(targets.get("events"), dtype=int).reshape(-1)
    tm = np.asarray(targets.get("times"), dtype=float).reshape(-1)
    if len(ev) != len(ids) or len(tm) != len(ids):
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target outcome length mismatch")
    if not bool(np.isin(ev, [0, 1]).all()) or not bool(np.isfinite(tm).all()) or bool(np.any(tm <= 99.0)):
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target outcomes violate Day-99 contract")
    if int((ev == 1).sum()) != M94_EXPECTED_CONFIRM_EVENTS or int((ev == 0).sum()) != M94_EXPECTED_CONFIRM_CENSORED:
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target counts mismatch")
    if int(targets.get("n_patients", -1)) != M94_EXPECTED_CONFIRM_SIZE or int(targets.get("events_count", -1)) != M94_EXPECTED_CONFIRM_EVENTS or int(targets.get("censored_count", -1)) != M94_EXPECTED_CONFIRM_CENSORED:
        raise M94ConfirmationAccessError(f"M9.4 {context}: confirmation target summary counts mismatch")


def _report_markdown(scoring: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    prim = scoring["primary_endpoint"]
    boot = scoring["paired_confidence_interval"]
    rob = scoring["frozen_robustness_summary"]
    sch = scoring["schedule_stress_summary"]
    rec = scoring["recommendation"]
    add("# M9.4B — Independent Confirmation Evaluation")
    add("")
    add("**Status:** COMPLETED under separate explicit Owner authorization.  ")
    add(f"**Protocol config SHA-256:** `{scoring['protocol_shas'].get('protocol_config_sha256')}`  ")
    add("**Deployment effect:** recommendation only; no automatic promotion.")
    add("")
    add("## 1. Primary endpoint (complete 172-patient confirmation partition)")
    add("")
    k = prim["models"][M94_CTRL_ID]
    w = prim["models"][M94_CHALLENGER_ID]
    add(f"- `CTRL_K03`: C-index `{k['c_index']:.6f}` ({k['events']} events / {k['censored']} censored / {k['comparable_pairs']} comparable pairs).")
    add(f"- `CHALLENGER_M9_1_W10`: C-index `{w['c_index']:.6f}` ({w['events']} events / {w['censored']} censored / {w['comparable_pairs']} comparable pairs).")
    add(f"- Paired delta (challenger minus K03): `{prim['delta_challenger_minus_k03']:+.6f}`.")
    add(f"- Paired patient-level bootstrap 95% CI (B={boot['bootstrap_replicates']}, seed={boot['seed']}, valid={boot['valid_replicates']}): `[{boot['bootstrap_delta_ci_95_low']:+.6f}, {boot['bootstrap_delta_ci_95_high']:+.6f}]`, bootstrap mean `{boot['bootstrap_delta_mean']:+.6f}`.")
    add("- Bootstrap interval is conditional on frozen predictions and does not include refitting/selection uncertainty; probabilities are not posterior probabilities; no significance claim if CI includes zero.")
    add("")
    add("## 2. Rank agreement and comparable pairs")
    add("")
    rank = scoring["prediction_rank_agreement"]
    comp = scoring["pair_complementarity_challenger_vs_k03"]
    add(f"- Spearman `{rank['spearman']}`; Kendall tau-b `{rank['kendall_tau_b']}`.")
    add(f"- Pair ranking disagreement: `{comp['pair_ranking_disagreement_count']}` pairs (`{comp['pair_ranking_disagreement_fraction']:.6f}`).")
    add(f"- Recovered equivalent pairs: `{comp['concordant_pairs_recovered_equivalent']:.2f}`; lost: `{comp['concordant_pairs_lost_equivalent']:.2f}`; net: `{comp['net_concordance_change_equivalent_pairs']:.2f}`.")
    add("")
    add("## 3. Frozen robustness and schedule stress")
    add("")
    add(f"- Frozen scenarios: K03 worst `{rob['k03_worst']['c_index']:.6f}` (`{rob['k03_worst']['scenario_id']}`), challenger worst `{rob['challenger_worst']['c_index']:.6f}` (`{rob['challenger_worst']['scenario_id']}`); worst delta `{rob['worst_delta_challenger_minus_k03']:+.6f}`; mean delta `{rob['mean_delta_challenger_minus_k03']:+.6f}`.")
    add(f"- Schedule stresses: K03 worst `{sch['k03_worst']['c_index']:.6f}` (`{sch['k03_worst']['scenario_id']}`), challenger worst `{sch['challenger_worst']['c_index']:.6f}` (`{sch['challenger_worst']['scenario_id']}`); worst delta `{sch['worst_delta_challenger_minus_k03']:+.6f}`; mean delta `{sch['mean_delta_challenger_minus_k03']:+.6f}`.")
    add("- All stresses were applied to confirmation features only using the development-fitted state; no model/preprocessing/reference/weight refit occurred. Confirmation registry concordance and stresses are not clinical-trial performance.")
    add("")
    add("## 4. Recommendation")
    add("")
    add(f"- **Recommendation:** `{rec['recommendation']}`")
    add(f"- Criteria met: `{rec['criteria_met']}`; inconclusive: `{rec['inconclusive']}`; retain K03: `{rec['retain_k03']}`; automatic promotion authorized: `False`.")
    add(f"- {rec['interpretation']}")
    for note in rec["uncertainty_notes"]:
        add(f"- {note}")
    add("")
    add("## 5. Access receipt and limitations")
    add("")
    add(f"- Prediction artifact frozen/checksummed and access-intent marker persisted before targets opened: `True`; access marker SHA-256: `{receipt.get('access_marker_sha256')}`; immutable receipt path: `artifacts/m9_4/confirmation_execution/evaluation_receipt.json`.")
    add("- Aggregated registry confirmation evaluation only; no clinical-trial outcomes available locally; no deployment promotion or full-data refit occurred.")
    for lim in scoring.get("limitations", []):
        add(f"- {lim}")
    add("")
    return "\n".join(lines)


def _write_evaluation_reports(
    scoring: Mapping[str, Any],
    *,
    reports_dir: Path,
    receipt: Mapping[str, Any],
) -> dict[str, str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "m9_4_confirmation_evaluation.json"
    md_path = reports_dir / "M9_4B_confirmation_evaluation.md"
    json_payload = dict(scoring)
    json_payload["evaluation_receipt_summary"] = {
        "access_marker_sha256": receipt.get("access_marker_sha256"),
        "prediction_artifact_checksum_sha256": receipt.get("prediction_artifact_checksum_sha256"),
        "confirmation_partition_accessed": True,
        "targets_opened_after_prediction_freeze": True,
        "aggregate_only_no_patient_ids": True,
    }
    canonical = json.dumps(json_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    json_path.write_text(canonical, encoding="utf-8")
    md_path.write_text(_report_markdown(json_payload, receipt), encoding="utf-8")
    return {
        "evaluation_json": str(json_path),
        "evaluation_markdown": str(md_path),
        "evaluation_json_sha256": sha256_file(json_path),
        "evaluation_markdown_sha256": sha256_file(md_path),
    }


def verify_evaluation_receipt(receipt_path: str | Path) -> dict[str, Any]:
    p = Path(receipt_path)
    if not p.is_file():
        raise M94ConfirmationAccessError("M9.4 evaluation receipt not found")
    try:
        receipt = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M94ConfirmationAccessError("M9.4 evaluation receipt corrupt") from exc
    if receipt.get("schema_version") != M94_RECEIPT_SCHEMA:
        raise M94ConfirmationAccessError("M9.4 evaluation receipt schema mismatch")
    if receipt.get("receipt_checksum_sha256") != _receipt_checksum(receipt):
        raise M94ConfirmationAccessError("M9.4 evaluation receipt checksum mismatch")
    if receipt.get("status") != "COMPLETED" or receipt.get("immutable") is not True:
        raise M94ConfirmationAccessError("M9.4 evaluation receipt is not a completed immutable receipt")
    if receipt.get("confirmation_partition_accessed") is not True or receipt.get("targets_opened_after_prediction_freeze") is not True:
        raise M94ConfirmationAccessError("M9.4 evaluation receipt access contract mismatch")
    if receipt.get("access_intent_marker_persisted_before_target_loader") is not True:
        raise M94ConfirmationAccessError("M9.4 evaluation receipt missing access-intent safeguard")
    return receipt


def _marker_checksum_valid(marker: Mapping[str, Any]) -> bool:
    return marker.get("artifact_checksum_sha256") == _metadata_checksum(marker)


def _artifact_snapshot(paths: Sequence[str | Path]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in paths:
        path = Path(p)
        try:
            key = str(path.resolve())
        except Exception:
            key = str(path)
        out[key] = sha256_file(path) if path.is_file() else None
    return out


def _verify_original_snapshot_unchanged(before: Mapping[str, str | None], paths: Sequence[str | Path]) -> None:
    after = _artifact_snapshot(paths)
    if after != dict(before):
        raise M94ConfirmationAccessError("M9.4 verify-only reproduction modified an original frozen artifact")


def _load_and_verify_original_artifacts(
    *,
    prediction_dir: Path,
    marker_path: Path,
    receipt_path: Path,
    config_sha: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[Path]]:
    original_receipt = verify_evaluation_receipt(receipt_path)
    if original_receipt.get("protocol_config_sha256") != config_sha:
        raise M94ConfirmationAccessError("M9.4 existing receipt protocol hash mismatch")
    if not marker_path.is_file():
        raise M94ConfirmationAccessError("M9.4 completed receipt requires persistent access-intent marker; marker missing")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M94ConfirmationAccessError("M9.4 access-intent marker corrupt") from exc
    if marker.get("schema_version") != M94_ACCESS_INTENT_SCHEMA or not _marker_checksum_valid(marker):
        raise M94ConfirmationAccessError("M9.4 access-intent marker schema/checksum invalid")
    if marker.get("protocol_config_sha256") != config_sha or marker.get("confirmation_partition_access_intent") is not True or marker.get("access_intent_persisted_before_target_loader") is not True:
        raise M94ConfirmationAccessError("M9.4 access-intent marker contract invalid")
    if marker.get("artifact_checksum_sha256") != original_receipt.get("access_marker_sha256"):
        raise M94ConfirmationAccessError("M9.4 receipt access marker checksum mismatch")
    if Path(original_receipt.get("access_marker_path", "")).resolve() != marker_path.resolve():
        raise M94ConfirmationAccessError("M9.4 receipt access marker path mismatch")
    if marker.get("prediction_artifact_checksum_sha256") != original_receipt.get("prediction_artifact_checksum_sha256") or marker.get("prediction_npz_sha256") != original_receipt.get("prediction_npz_sha256"):
        raise M94ConfirmationAccessError("M9.4 marker/receipt prediction checksum mismatch")
    if marker.get("patient_ids_sha256") != original_receipt.get("patient_ids_sha256"):
        raise M94ConfirmationAccessError("M9.4 marker/receipt patient alignment hash mismatch")
    verified = load_verified_prediction_artifact(
        {
            "npz_path": prediction_dir / "confirmation_predictions.npz",
            "manifest_path": prediction_dir / "confirmation_predictions_manifest.json",
        },
        expected_protocol_sha256=config_sha,
    )
    if verified["metadata"]["artifact_checksum_sha256"] != original_receipt.get("prediction_artifact_checksum_sha256") or verified["metadata"]["predictions_npz_sha256"] != original_receipt.get("prediction_npz_sha256"):
        raise M94ConfirmationAccessError("M9.4 original frozen prediction artifact differs from receipt")
    if verified["metadata"]["patient_ids_sha256"] != original_receipt.get("patient_ids_sha256"):
        raise M94ConfirmationAccessError("M9.4 original frozen prediction patient alignment differs from receipt")
    reports = original_receipt.get("aggregate_reports", {})
    for path_key, hash_key in (("evaluation_json", "evaluation_json_sha256"), ("evaluation_markdown", "evaluation_markdown_sha256")):
        rp = Path(str(reports.get(path_key, "")))
        if not rp.is_file() or sha256_file(rp) != reports.get(hash_key):
            raise M94ConfirmationAccessError(f"M9.4 original aggregate report missing/mismatched: {path_key}")
    original_paths = [
        prediction_dir / "confirmation_predictions.npz",
        prediction_dir / "confirmation_predictions_manifest.json",
        marker_path,
        receipt_path,
        Path(reports["evaluation_json"]),
        Path(reports["evaluation_markdown"]),
    ]
    return original_receipt, marker, verified, original_paths


def _score_verified_frozen_predictions(
    *,
    verified: Mapping[str, Any],
    targets: Mapping[str, Any],
    config: Mapping[str, Any],
    protocol_shas: Mapping[str, Any],
    m3_config: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_targets_alignment(targets, verified, context="scoring")
    predictions = _predictions_from_verified(verified)
    scoring = evaluate_predictions_on_targets(
        model_predictions=predictions,
        patient_ids=verified["ids"],
        events=np.asarray(targets["events"], dtype=int),
        times=np.asarray(targets["times"], dtype=float),
        m3_config=m3_config,
        protocol_shas=protocol_shas,
        config=config,
    )
    # Ensure aggregate scoring payload contains no patient-keyed field names.
    scoring_json = canonical_json(scoring)
    if "USUBJID" in scoring_json:
        raise M94ConfirmationAccessError("M9.4 aggregate scoring payload contains USUBJID field")
    return scoring


def _acquire_primary_lock(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise M94ConfirmationAccessError(
            "M9.4 concurrent or previously interrupted primary evaluation lock exists; fail closed"
        ) from exc
    payload = {
        "schema_version": "m9-4-confirmation-execution-lock-v1",
        "pid": int(os.getpid()),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _release_primary_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        # Leaving the exclusive lock behind is fail-closed and blocks future primary runs.
        pass


def _execute_exact_reproduction(
    *,
    original_receipt: Mapping[str, Any],
    original_marker: Mapping[str, Any],
    original_verified: Mapping[str, Any],
    config: Mapping[str, Any],
    config_sha: str,
    protocol_shas: Mapping[str, Any],
    prediction_factory: Callable[[], Mapping[str, Any]],
    target_loader: Callable[[Sequence[str], str], Mapping[str, Any]],
    m3_config: Mapping[str, Any],
    original_paths: Sequence[Path],
) -> dict[str, Any]:
    before = _artifact_snapshot(original_paths)
    try:
        with tempfile.TemporaryDirectory(prefix="m9_4_verify_reproduction_") as tmp:
            tmp_root = Path(tmp)
            repro_pred_result = prediction_factory()
            repro_freeze = freeze_prediction_artifact(
                patient_ids=repro_pred_result["patient_ids"],
                predictions=repro_pred_result["predictions"],
                metadata=repro_pred_result.get("metadata", {}),
                output_root=tmp_root / "predictions",
                protocol_config_sha256=config_sha,
            )
            if (
                repro_freeze["checksum_sha256"] != original_receipt["prediction_artifact_checksum_sha256"]
                or repro_freeze["npz_sha256"] != original_receipt["prediction_npz_sha256"]
                or repro_freeze["metadata"] != original_verified["metadata"]
            ):
                raise M94ConfirmationAccessError("M9.4 reproduction prediction artifact differs from original frozen artifact")
            repro_verified = load_verified_prediction_artifact(
                repro_freeze, expected_protocol_sha256=config_sha
            )
            if repro_verified["ids"] != original_verified["ids"]:
                raise M94ConfirmationAccessError("M9.4 reproduction patient alignment differs from original frozen artifact")
            targets = target_loader(repro_verified["ids"], repro_verified["metadata"]["patient_ids_sha256"])
            scoring = _score_verified_frozen_predictions(
                verified=repro_verified,
                targets=targets,
                config=config,
                protocol_shas=protocol_shas,
                m3_config=m3_config,
            )
            scoring_hash = sha256_text(canonical_json(scoring))
            if scoring_hash != original_receipt.get("scoring_payload_sha256"):
                raise M94ConfirmationAccessError("M9.4 reproduction scoring differs from original receipt")
            # Reproduce aggregate reports only in the isolated temporary directory and verify hashes.
            repro_pre_receipt = {
                "access_marker_sha256": original_marker["artifact_checksum_sha256"],
                "prediction_artifact_checksum_sha256": original_receipt["prediction_artifact_checksum_sha256"],
            }
            repro_reports = _write_evaluation_reports(
                scoring, reports_dir=tmp_root / "reports", receipt=repro_pre_receipt
            )
            orig_reports = original_receipt["aggregate_reports"]
            for path_key, hash_key in (
                ("evaluation_json", "evaluation_json_sha256"),
                ("evaluation_markdown", "evaluation_markdown_sha256"),
            ):
                if repro_reports.get(hash_key) != orig_reports.get(hash_key):
                    raise M94ConfirmationAccessError(f"M9.4 reproduction aggregate report differs: {path_key}")
        _verify_original_snapshot_unchanged(before, original_paths)
        return {
            "status": "VERIFIED_EXACT_REPRODUCTION",
            "receipt_verified": dict(original_receipt),
            "scoring": scoring,
            "reproduction_location": "isolated_temporary_directory_removed",
            "original_artifact_hashes_verified_before_and_after": True,
            "original_artifacts_unmodified": True,
        }
    except Exception as exc:
        after = _artifact_snapshot(original_paths)
        if after != before:
            raise M94ConfirmationAccessError(
                "M9.4 verify-only reproduction modified an original frozen artifact"
            ) from exc
        raise


def run_confirmation_evaluation_state_machine(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    protocol_shas: Mapping[str, Any],
    prediction_factory: Callable[[], Mapping[str, Any]],
    target_loader: Callable[[Sequence[str], str], Mapping[str, Any]],
    output_root: str | Path,
    reports_dir: str | Path,
    m3_config: Mapping[str, Any],
    authorization_env: Mapping[str, str] | None = None,
    expected_protocol_sha256: str | None = None,
    verify_only: bool = False,
    test_only_root: bool = False,
) -> dict[str, Any]:
    """Fail-closed confirmation evaluation state machine with irreversible access safeguards."""

    auth = require_confirmation_authorization(
        config_sha, expected_protocol_sha256=expected_protocol_sha256, env=authorization_env
    )
    canonical_root, canonical_marker, canonical_receipt = _canonical_locations(config)
    out_root = Path(output_root).resolve()
    if test_only_root:
        if out_root == canonical_root or canonical_root in out_root.parents:
            raise M94ConfirmationAccessError(
                "M9.4 test-only root must be explicitly isolated outside the canonical production execution root"
            )
        marker_path = out_root / "confirmation_access_marker.json"
        receipt_path = out_root / "evaluation_receipt.json"
    else:
        if out_root != canonical_root:
            raise M94ConfirmationAccessError(
                "M9.4 production confirmation execution must use the canonical protocol output/marker/receipt location"
            )
        marker_path = canonical_marker
        receipt_path = canonical_receipt
    prediction_dir = out_root / "predictions"
    lock_path = out_root / M94_LOCK_FILENAME
    # --- Verify-only path: never falls through to primary execution. ---
    if verify_only:
        if lock_path.exists():
            raise M94ConfirmationAccessError("M9.4 verify-only refused while primary execution lock exists")
        if not receipt_path.is_file():
            raise M94ConfirmationAccessError(
                "M9.4 --verify-only requires an existing valid completed evaluation receipt; refusing before target access"
            )
        original_receipt, original_marker, original_verified, original_paths = _load_and_verify_original_artifacts(
            prediction_dir=prediction_dir,
            marker_path=marker_path,
            receipt_path=receipt_path,
            config_sha=config_sha,
        )
        return _execute_exact_reproduction(
            original_receipt=original_receipt,
            original_marker=original_marker,
            original_verified=original_verified,
            config=config,
            config_sha=config_sha,
            protocol_shas=protocol_shas,
            prediction_factory=prediction_factory,
            target_loader=target_loader,
            m3_config=m3_config,
            original_paths=original_paths,
        )
    # --- Primary path: fail closed if access intent or receipt already exists. ---
    if marker_path.exists() or receipt_path.exists():
        raise M94ConfirmationAccessError(
            "M9.4 confirmation access intent/receipt already exists; no new primary evaluation may be started"
        )
    out_root.mkdir(parents=True, exist_ok=True)
    _acquire_primary_lock(lock_path)
    try:
        if marker_path.exists() or receipt_path.exists():
            raise M94ConfirmationAccessError(
                "M9.4 confirmation access intent/receipt appeared concurrently; refusing primary evaluation"
            )
        pred_result = prediction_factory()
        freeze = freeze_prediction_artifact(
            patient_ids=pred_result["patient_ids"],
            predictions=pred_result["predictions"],
            metadata=pred_result.get("metadata", {}),
            output_root=prediction_dir,
            protocol_config_sha256=config_sha,
        )
        verified = load_verified_prediction_artifact(freeze, expected_protocol_sha256=config_sha)
        # Exclusively persist persistent access-intent marker BEFORE invoking target loader.
        intent_marker: dict[str, Any] = {
            "schema_version": M94_ACCESS_INTENT_SCHEMA,
            "date": "2026-12-24",
            "protocol_config_sha256": config_sha,
            "authorization_reference_sha256": auth["authorization_reference_sha256"],
            "prediction_artifact_checksum_sha256": verified["metadata"]["artifact_checksum_sha256"],
            "prediction_npz_sha256": verified["metadata"]["predictions_npz_sha256"],
            "patient_ids_sha256": verified["metadata"]["patient_ids_sha256"],
            "prediction_frozen_and_verified_before_intent": True,
            "access_intent_persisted_before_target_loader": True,
            "access_intent_persistent_on_failure": True,
            "confirmation_partition_access_intent": True,
            "target_loader_must_be_invoked_only_after_intent": True,
            "exclusive_marker_creation": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        intent_marker["artifact_checksum_sha256"] = _metadata_checksum(intent_marker)
        _exclusive_write_json(marker_path, intent_marker)
        # Target loader is invoked only after persistent access-intent marker exists.
        targets = target_loader(verified["ids"], verified["metadata"]["patient_ids_sha256"])
        # Re-load and verify frozen predictions from disk after targets opened; score only these arrays.
        verified_after = load_verified_prediction_artifact(freeze, expected_protocol_sha256=config_sha)
        if verified_after["metadata"]["artifact_checksum_sha256"] != verified["metadata"]["artifact_checksum_sha256"]:
            raise M94ConfirmationAccessError("M9.4 frozen prediction artifact changed before scoring")
        if verified_after["ids"] != verified["ids"]:
            raise M94ConfirmationAccessError("M9.4 frozen prediction patient alignment changed before scoring")
        scoring = _score_verified_frozen_predictions(
            verified=verified_after,
            targets=targets,
            config=config,
            protocol_shas=protocol_shas,
            m3_config=m3_config,
        )
        pre_receipt = {
            "access_marker_sha256": intent_marker["artifact_checksum_sha256"],
            "prediction_artifact_checksum_sha256": verified_after["metadata"]["artifact_checksum_sha256"],
        }
        report_paths = _write_evaluation_reports(scoring, reports_dir=Path(reports_dir), receipt=pre_receipt)
        scoring_hash = sha256_text(canonical_json(scoring))
        receipt: dict[str, Any] = {
            "schema_version": M94_RECEIPT_SCHEMA,
            "date": "2026-12-24",
            "milestone": "M9.4B",
            "status": "COMPLETED",
            "protocol_config_sha256": config_sha,
            "authorization_reference": auth["authorization_reference"],
            "authorization_reference_sha256": auth["authorization_reference_sha256"],
            "locked_protocol_sha256_verified": True,
            "panel_models": list(M94_PANEL_IDS),
            "confirmation_partition_accessed": True,
            "confirmation_partition_marked_accessed": True,
            "prediction_frozen_verified_before_access_intent": True,
            "access_intent_marker_persisted_before_target_loader": True,
            "targets_opened_after_prediction_freeze": True,
            "prediction_artifact_checksum_sha256": verified_after["metadata"]["artifact_checksum_sha256"],
            "prediction_npz_sha256": verified_after["metadata"]["predictions_npz_sha256"],
            "prediction_npz_path": str(verified_after["npz_path"]),
            "prediction_manifest_path": str(verified_after["manifest_path"]),
            "patient_ids_sha256": verified_after["metadata"]["patient_ids_sha256"],
            "access_marker_path": str(marker_path),
            "access_marker_sha256": intent_marker["artifact_checksum_sha256"],
            "target_ids_sha256": targets.get("target_ids_sha256"),
            "aggregate_reports": report_paths,
            "scoring_payload_sha256": scoring_hash,
            "recommendation": scoring["recommendation"]["recommendation"],
            "recommendation_summary": {
                "criteria_met": scoring["recommendation"]["criteria_met"],
                "inconclusive": scoring["recommendation"]["inconclusive"],
                "retain_k03": scoring["recommendation"]["retain_k03"],
                "automatic_promotion_authorized": False,
            },
            "immutable": True,
            "subsequent_exact_reproduction_verification_only": True,
            "no_modified_candidate_or_confirmation_tuning": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        receipt["receipt_checksum_sha256"] = _receipt_checksum(receipt)
        if receipt_path.exists():
            raise M94ConfirmationAccessError("M9.4 evaluation receipt already exists; refusing overwrite")
        _exclusive_write_json(receipt_path, receipt)
        return {
            "status": "COMPLETED",
            "receipt": receipt,
            "scoring": scoring,
            "prediction_freeze": freeze,
            "report_paths": report_paths,
            "access_marker": intent_marker,
        }
    finally:
        _release_primary_lock(lock_path)


def execute_confirmation_evaluation(
    ctx: Any,
    *,
    authorization_env: Mapping[str, str] | None = None,
    expected_protocol_sha256: str | None = None,
    output_root: str | Path | None = None,
    reports_dir: str | Path | None = None,
    worker_runner=None,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute M9.4B confirmation evaluation under explicit Owner authorization.

    Production wrapper enforces canonical protocol output/marker/receipt and
    aggregate-report locations and never enables test-only roots. Not authorized
    or called during M9.4A. Fails closed at authorization gate before loading
    confirmation features or outcomes / fitting models.
    """

    auth = require_confirmation_authorization(
        ctx.config_sha,
        expected_protocol_sha256=expected_protocol_sha256,
        env=authorization_env,
    )
    canonical_root, _, _ = _canonical_locations(ctx.config)
    requested_root = canonical_root if output_root is None else Path(output_root).resolve()
    if requested_root != canonical_root:
        raise M94ConfirmationAccessError(
            "M9.4 production execution refused non-canonical output root; marker/receipt bypass prohibited"
        )
    expected_reports_dir = resolve_repo_path(
        ctx.config["expected_m9_4b_reports"]["evaluation_json"]
    ).parent.resolve()
    requested_reports = expected_reports_dir if reports_dir is None else Path(reports_dir).resolve()
    if requested_reports != expected_reports_dir:
        raise M94ConfirmationAccessError(
            "M9.4 production execution refused non-canonical aggregate report directory"
        )
    protocol_shas = {
        "protocol_config_sha256": ctx.config_sha,
        "candidate_lock_sha256": sha256_file(resolve_repo_path("reports/m9_4_candidate_lock.json")),
        "reference_split_manifest_sha256": sha256_file(resolve_repo_path("reports/m9_4_reference_split_manifest.json")),
    }

    def _prediction_factory():
        from novartis_pfs.m9_4.pipeline import generate_confirmation_predictions

        res = generate_confirmation_predictions(ctx, worker_runner=worker_runner)
        return {
            "patient_ids": res["patient_ids"],
            "predictions": res["predictions"],
            "metadata": res["metadata"],
        }

    def _target_loader(confirm_ids, expected_ids_sha):
        return load_confirmation_targets(
            ctx.data_root,
            confirm_ids,
            m3_config=ctx.m3_config,
            expected_ids_sha256=expected_ids_sha,
        )

    return run_confirmation_evaluation_state_machine(
        config=ctx.config,
        config_sha=ctx.config_sha,
        protocol_shas=protocol_shas,
        prediction_factory=_prediction_factory,
        target_loader=_target_loader,
        output_root=canonical_root,
        reports_dir=expected_reports_dir,
        m3_config=ctx.m3_config,
        authorization_env=authorization_env,
        expected_protocol_sha256=expected_protocol_sha256,
        verify_only=verify_only,
        test_only_root=False,
    )
