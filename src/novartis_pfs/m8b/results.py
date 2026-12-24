"""Research result bundle export, checksum verification and local import.

Public bundles contain aggregate results, config/code/checkpoint/split
fingerprints, runtime/GPU memory and failure/resume status. Patient-level OOF
predictions are never included in public bundle JSON; optional private OOF is
written only to explicit private/ignored directories with its own checksum.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m8b.config import M8BConfigError, load_m8b_config

RESULT_BUNDLE_SCHEMA = "m8b-research-result-bundle-v1"
RESULT_BUNDLE_TYPES = ("research_campaign", "gpu_preflight")
RESULT_WRITER_VERSION = "m8b-result-bundle-writer-v1"
_FORBIDDEN_PAYLOAD_KEYS = {
    "raw_data", "raw_competition_data", "credentials", "tokens", "secrets",
    "patient_ids", "usubjid", "USUBJID", "oof_predictions", "patient_level_predictions",
}
_REQUIRED_COMMON_KEYS = (
    "schema_version", "bundle_type", "milestone", "config_sha256", "code_provenance",
    "checkpoint_fingerprints", "split_fingerprints", "runtime_environment",
    "candidates", "aggregate_metrics", "failures", "resume_status",
)


class ResultBundleError(RuntimeError):
    """Invalid, tampered or non-compliant research result bundle."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def payload_digest(payload: Mapping[str, Any]) -> str:
    try:
        return sha256_bytes(canonical_json_bytes(payload))
    except (TypeError, ValueError) as exc:
        raise ResultBundleError(f"Result payload is not strictly finite JSON-serializable: {exc}") from exc


def _scan_forbidden_keys(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if key_str in _FORBIDDEN_PAYLOAD_KEYS or key_str.lower() in {k.lower() for k in _FORBIDDEN_PAYLOAD_KEYS}:
                raise ResultBundleError(f"Public result bundle contains forbidden patient-level/secret key at {path}.{key_str}")
            _scan_forbidden_keys(item, f"{path}.{key_str}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _scan_forbidden_keys(item, f"{path}[{idx}]")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(float(value)))


def _valid_hex_digest(value: Any) -> bool:
    text = str(value)
    return bool(re.fullmatch(r"[0-9a-f]{64}", text)) and text != "0" * 64


def validate_public_payload(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping):
        raise ResultBundleError("Result payload must be a JSON object")
    if payload.get("schema_version") != RESULT_BUNDLE_SCHEMA:
        raise ResultBundleError("Result payload schema_version mismatch")
    if payload.get("bundle_type") not in RESULT_BUNDLE_TYPES:
        raise ResultBundleError(f"Unsupported result bundle_type: {payload.get('bundle_type')}")
    if payload.get("milestone") != "M8B.1":
        raise ResultBundleError("Result bundle milestone must be M8B.1")
    for key in _REQUIRED_COMMON_KEYS:
        if key not in payload:
            raise ResultBundleError(f"Result payload missing required key: {key}")
    _scan_forbidden_keys(payload)
    cfg_sha = str(payload.get("config_sha256", ""))
    if not _valid_hex_digest(cfg_sha):
        raise ResultBundleError("Result payload config_sha256 must be 64 lowercase hex characters")
    cp = payload.get("code_provenance")
    if not isinstance(cp, Mapping):
        raise ResultBundleError("code_provenance must be an object")
    for key in ("notebook_name", "notebook_sha256", "writer_version", "starting_checkpoint", "library_versions"):
        if key not in cp:
            raise ResultBundleError(f"code_provenance missing {key}")
    if not isinstance(cp["library_versions"], Mapping):
        raise ResultBundleError("code_provenance.library_versions must be an object")
    split = payload.get("split_fingerprints")
    if not isinstance(split, Mapping):
        raise ResultBundleError("split_fingerprints must be an object")
    for key in ("m3_config_sha256", "m3_manifest_sha256", "development_membership_sha256", "confirmation_partition_sha256"):
        if not _valid_hex_digest(split.get(key)):
            raise ResultBundleError(f"split_fingerprints.{key} must be 64-hex")
    if split.get("confirmation_partition_used") is not False:
        raise ResultBundleError("Confirmation partition must be marked unused")
    if split.get("test_data_accessed") is not False:
        raise ResultBundleError("Test data access must be marked false")
    if not isinstance(payload.get("checkpoint_fingerprints"), Mapping):
        raise ResultBundleError("checkpoint_fingerprints must be an object")
    if not isinstance(payload.get("runtime_environment"), Mapping):
        raise ResultBundleError("runtime_environment must be an object")
    if not isinstance(payload.get("candidates"), Mapping):
        raise ResultBundleError("candidates must be an object")
    if not isinstance(payload.get("failures"), Mapping):
        raise ResultBundleError("failures must be an object")
    if not isinstance(payload.get("resume_status"), Mapping):
        raise ResultBundleError("resume_status must be an object")
    _validate_bundle_type_specific(payload)


def _validate_fold_record(fold: Mapping[str, Any], phase: str) -> None:
    for key in ("repeat_seed", "outer_fold", "split_fingerprint", "status"):
        if key not in fold:
            raise ResultBundleError(f"{phase}: fold record missing {key}")
    if not _valid_hex_digest(fold["split_fingerprint"]):
        raise ResultBundleError(f"{phase}: fold split_fingerprint must be 64-hex")
    if fold.get("status") == "COMPLETE":
        c_idx = fold.get("c_index")
        if not _is_finite_number(c_idx) or not (0.0 <= float(c_idx) <= 1.0):
            raise ResultBundleError(f"{phase}: fold c_index must be finite in [0,1]")
        for key in ("n_patients", "events", "censored", "comparable_pairs"):
            val = fold.get(key)
            if not isinstance(val, int) or isinstance(val, bool):
                raise ResultBundleError(f"{phase}: fold {key} must be integer")
        if fold["n_patients"] <= 0 or fold["events"] < 0 or fold["censored"] < 0:
            raise ResultBundleError(f"{phase}: invalid fold patient/event counts")
        if fold["events"] + fold["censored"] != fold["n_patients"]:
            raise ResultBundleError(f"{phase}: fold event+censored != n_patients")
        if fold["comparable_pairs"] <= 0:
            raise ResultBundleError(f"{phase}: fold comparable_pairs must be positive")


def _validate_measured_gpu_memory_resources(resources: Mapping[str, Any], device: str) -> bool:
    """Validate physical consistency of measured GPU memory telemetry."""

    if not str(device).startswith("cuda"):
        return True

    def _nonneg_int(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            return None
        iv = int(value)
        return iv if iv >= 0 else None

    status = str(resources.get("gpu_memory_measurement_status", ""))
    if "MEASURED_IN_PROCESS" in status:
        if resources.get("gpu_memory_measurement_valid") is False:
            return False
        allocated = _nonneg_int(resources.get("gpu_peak_allocated_bytes"))
        reserved = _nonneg_int(resources.get("gpu_peak_reserved_bytes"))
        return allocated is not None and reserved is not None and reserved >= allocated
    if "MEASURED_DEVICE_GLOBAL_POLLING" in status:
        if resources.get("gpu_memory_measurement_valid") is False:
            return False
        invalid_count = resources.get("gpu_memory_measurement_invalid_sample_count", 0)
        if not isinstance(invalid_count, int) or isinstance(invalid_count, bool) or invalid_count != 0:
            return False
        total = _nonneg_int(resources.get("gpu_device_total_memory_bytes"))
        baseline = _nonneg_int(resources.get("gpu_device_baseline_used_bytes"))
        peak = _nonneg_int(resources.get("gpu_peak_device_used_bytes"))
        delta = _nonneg_int(resources.get("gpu_peak_device_used_delta_bytes"))
        if total is None or total <= 0 or baseline is None or peak is None or delta is None:
            return False
        if baseline > total or peak > total or peak < baseline or delta != int(peak - baseline):
            return False
        free = resources.get("gpu_device_free_memory_bytes")
        if free is not None:
            free_i = _nonneg_int(free)
            if free_i is None or free_i > total or int(free_i + baseline) != total:
                return False
        min_free = resources.get("gpu_min_free_memory_bytes")
        if min_free is not None:
            min_free_i = _nonneg_int(min_free)
            if min_free_i is None or min_free_i > total or int(min_free_i + peak) != total:
                return False
        samples = resources.get("gpu_poll_samples")
        if samples is not None and (
            not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0
        ):
            return False
        return True
    return False


def _validate_candidate_record(cid: str, cand: Mapping[str, Any], phase: str) -> None:
    if not isinstance(cand, Mapping):
        raise ResultBundleError(f"Candidate {cid} must be an object")
    if "status" not in cand:
        raise ResultBundleError(f"Candidate {cid} missing status")
    status = str(cand["status"])
    if status not in {
        "PASS", "COMPLETE", "PARTIAL", "FAILED", "RESUMABLE_BUDGET_STOP",
        "NOT_READY_FOR_ROBUSTNESS", "MISSING", "BLOCKED", "SKIPPED",
    }:
        raise ResultBundleError(f"Candidate {cid} has invalid status {status}")
    if phase == "stage_b_screen":
        folds = cand.get("folds", [])
        if status == "PASS":
            if len(folds) != 5:
                raise ResultBundleError(f"Candidate {cid}: Stage B PASS requires exactly five folds")
            cindices = []
            for fold in folds:
                _validate_fold_record(fold, f"{cid}:stage_b")
                cindices.append(float(fold["c_index"]))
            agg = cand.get("aggregate_metrics", {})
            primary = agg.get("primary_mean_outer_fold_c_index")
            if not _is_finite_number(primary):
                raise ResultBundleError(f"Candidate {cid}: missing primary aggregate metric")
            if abs(float(primary) - float(np.mean(cindices))) > 1e-12:
                raise ResultBundleError(f"Candidate {cid}: Stage B aggregate mean inconsistent with folds")
    elif phase == "stage_c_validation":
        folds = cand.get("folds", [])
        if status == "PASS":
            if len(folds) != 15:
                raise ResultBundleError(f"Candidate {cid}: Stage C PASS requires exactly 15 folds")
            keys = set()
            by_repeat: dict[int, list[float]] = {}
            for fold in folds:
                _validate_fold_record(fold, f"{cid}:stage_c")
                key = (int(fold["repeat_seed"]), int(fold["outer_fold"]))
                if key in keys:
                    raise ResultBundleError(f"Candidate {cid}: duplicate fold {key}")
                keys.add(key)
                by_repeat.setdefault(key[0], []).append(float(fold["c_index"]))
            if keys != {(s, f) for s in (2027, 2028, 2029) for f in range(5)}:
                raise ResultBundleError(f"Candidate {cid}: Stage C frozen fold set mismatch")
            primary = float(np.mean([np.mean(v) for _, v in sorted(by_repeat.items())]))
            agg = cand.get("aggregate_metrics", {})
            reported = agg.get("primary_mean_outer_fold_c_index")
            if not _is_finite_number(reported) or abs(float(reported) - primary) > 1e-12:
                raise ResultBundleError(f"Candidate {cid}: Stage C aggregate metric inconsistent with folds")
    elif phase == "stage_d_robustness":
        if status == "PASS":
            scenarios = cand.get("scenarios", {})
            if len(scenarios) != 13:
                raise ResultBundleError(f"Candidate {cid}: Stage D PASS requires 13 scenarios")
            for sid, scenario in scenarios.items():
                if not isinstance(scenario, Mapping):
                    raise ResultBundleError(f"Candidate {cid}: scenario {sid} malformed")
                if "folds" in scenario:
                    for fold in scenario["folds"]:
                        _validate_fold_record(fold, f"{cid}:stage_d:{sid}")
                if scenario.get("outcomes_unchanged") is not True:
                    raise ResultBundleError(f"Candidate {cid}: scenario {sid} must keep outcomes unchanged")
                if scenario.get("clean_fitted_pipeline_reused") is not True:
                    raise ResultBundleError(f"Candidate {cid}: scenario {sid} must reuse clean-fitted pipeline")
    if phase == "gpu_preflight":
        checks = cand.get("checks", {})
        if status == "PASS":
            if not isinstance(checks, Mapping) or not checks or not all(bool(v) for v in checks.values()):
                raise ResultBundleError(f"Preflight candidate {cid}: PASS requires all checks true")
            if cand.get("synthetic_only") is not True or cand.get("uses_real_patient_data") is not False:
                raise ResultBundleError(f"Preflight candidate {cid}: must be synthetic-only")
            parity = cand.get("cpu_gpu_training_parity")
            if not isinstance(parity, Mapping):
                parity = cand.get("cpu_gpu_parity")
            if not isinstance(parity, Mapping) or parity.get("status") != "NOT_EVALUATED_GPU_ONLY":
                raise ResultBundleError(
                    f"Preflight candidate {cid}: PASS requires explicit CPU/GPU training parity status NOT_EVALUATED_GPU_ONLY"
                )
            resources = cand.get("resources", {})
            if not isinstance(resources, Mapping):
                raise ResultBundleError(f"Preflight candidate {cid}: resources must be an object")
            if not _validate_measured_gpu_memory_resources(resources, str(cand.get("device", "cuda"))):
                raise ResultBundleError(
                    f"Preflight candidate {cid}: PASS requires physically consistent measured GPU memory telemetry"
                )


def _validate_bundle_type_specific(payload: Mapping[str, Any]) -> None:
    btype = str(payload.get("bundle_type"))
    phase = payload.get("campaign_phase") or ("gpu_preflight" if btype == "gpu_preflight" else None)
    candidates = payload.get("candidates", {})
    if not isinstance(candidates, Mapping) or not candidates:
        raise ResultBundleError("Result bundle candidates must be non-empty")
    if btype == "gpu_preflight":
        if payload.get("synthetic_only") is not True or payload.get("contains_real_patient_data") is not False:
            raise ResultBundleError("Preflight bundle must be marked synthetic-only/no real patient data")
        for cid, cand in candidates.items():
            _validate_candidate_record(str(cid), cand, "gpu_preflight")
    else:
        if phase not in {"stage_b_screen", "stage_c_validation", "stage_d_robustness"}:
            raise ResultBundleError(f"Campaign bundle has invalid phase: {phase}")
        if payload.get("synthetic_only") is not False:
            raise ResultBundleError("Research campaign bundle must not be marked synthetic-only")
        if phase == "stage_b_screen":
            gate = payload.get("preflight_gate")
            if not isinstance(gate, Mapping) or gate.get("verified") is not True:
                raise ResultBundleError("Stage B bundle must include a verified Stage A GPU preflight gate")
            if not _valid_hex_digest(gate.get("preflight_bundle_file_sha256")):
                raise ResultBundleError("Stage B preflight_gate missing bundle file SHA-256")
            if not isinstance(gate.get("applicable_model_kinds"), list) or not gate.get("applicable_model_kinds"):
                raise ResultBundleError("Stage B preflight_gate missing applicable model kinds")
        if phase in {"stage_c_validation", "stage_d_robustness"}:
            auth = payload.get("phase_authorization")
            if not isinstance(auth, Mapping) or auth.get("authorized") is not True:
                raise ResultBundleError(f"{phase} bundle requires explicit phase_authorization after Stage B review")
            if not str(auth.get("authorization_reference", "")).strip() or not bool(auth.get("requires_stage_b_review")):
                raise ResultBundleError(f"{phase} phase_authorization missing reference/Stage B review flag")
        for cid, cand in candidates.items():
            _validate_candidate_record(str(cid), cand, str(phase))
            if phase == "stage_d_robustness" and cand.get("status") == "PASS":
                if cand.get("fit_state_strategy") != "deterministic_refit_once_per_component_single_fit_state_for_clean_and_all_stress_queries":
                    raise ResultBundleError(f"Stage D candidate {cid} missing deterministic single fitted-state strategy")
                reuse = cand.get("checkpoint_reuse_vs_deterministic_refit")
                if not isinstance(reuse, Mapping) or reuse.get("stress_and_clean_predictions_share_same_fitted_state_per_fold") is not True:
                    raise ResultBundleError(f"Stage D candidate {cid} missing fitted-state reuse distinction")


def build_result_bundle_payload(
    data: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    code_provenance: Mapping[str, Any],
    runtime_environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble and validate a public research result payload."""

    payload = {
        "schema_version": RESULT_BUNDLE_SCHEMA,
        "bundle_type": data["bundle_type"],
        "milestone": "M8B.1",
        "config_sha256": str(config_sha256),
        "code_provenance": dict(code_provenance),
        "checkpoint_fingerprints": dict(data.get("checkpoint_fingerprints", {})),
        "split_fingerprints": {
            "m3_config_sha256": str(config["validation"]["m3_config_sha256"]),
            "m3_manifest_sha256": str(config["validation"]["m3_manifest_sha256"]),
            "development_membership_sha256": str(config["validation"]["development_membership_sha256"]),
            "confirmation_partition_sha256": str(config["validation"]["confirmation_partition_sha256"]),
            "confirmation_partition_used": False,
            "test_data_accessed": False,
            "outer_fold_count": 15,
            "outer_fold_sha256": dict(config["validation"]["outer_fold_sha256"]),
            "outer_repeat_sha256": dict(config["validation"]["outer_repeat_sha256"]),
            "stage_b_repeat_seed": int(config["validation"]["stage_b"]["repeat_seed"]),
            "stage_b_outer_folds": list(config["validation"]["stage_b"]["outer_folds"]),
            "stage_c_repeat_seeds": list(config["validation"]["stage_c"]["repeat_seeds"]),
            "stage_c_total_folds": int(config["validation"]["stage_c"]["total_folds"]),
        },
        "runtime_environment": dict(runtime_environment),
        "candidates": dict(data["candidates"]),
        "aggregate_metrics": dict(data.get("aggregate_metrics", {})),
        "failures": dict(data.get("failures", {})),
        "resume_status": dict(data.get("resume_status", {})),
        "blocked_models": dict(data.get("blocked_models", {})),
        "notes": list(data.get("notes", [])),
        "preflight_gate": dict(data.get("preflight_gate") or {}),
        "phase_authorization": dict(data.get("phase_authorization") or {}),
    }
    if "bundle_type" in data:
        payload["bundle_type"] = data["bundle_type"]
    if data["bundle_type"] == "gpu_preflight":
        payload["campaign_phase"] = "phase_1_preflight"
        payload["synthetic_only"] = True
        payload["contains_real_patient_data"] = False
        payload["preflight_metrics"] = dict(data.get("preflight_metrics", {}))
    else:
        payload["campaign_phase"] = str(data["campaign_phase"])
        payload["synthetic_only"] = False
        payload["contains_real_patient_data"] = True
        payload["private_oof_manifest"] = dict(data.get("private_oof_manifest", {}))
        payload["phase_status"] = str(data.get("phase_status", "PASS"))
        payload["budget"] = dict(data.get("budget", {}))
    if payload.get("private_oof_manifest") is None:
        payload["private_oof_manifest"] = {}
    validate_public_payload(payload)
    return payload


def wrap_bundle_file(payload: Mapping[str, Any], *, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    validate_public_payload(payload)
    return {
        "schema_version": RESULT_BUNDLE_SCHEMA,
        "payload_sha256": payload_digest(payload),
        "payload": dict(payload),
        "envelope_metadata": dict(metadata or {}),
    }


def write_result_bundle(
    payload: Mapping[str, Any],
    output_path: str | Path,
    *,
    checksum_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write checksum-verifiable public result bundle and sidecar."""

    validate_public_payload(payload)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    envelope = wrap_bundle_file(payload, metadata=metadata)
    raw = (json.dumps(envelope, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = out.with_name(out.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(raw)
    tmp.replace(out)
    file_sha = sha256_bytes(raw)
    sidecar = Path(checksum_path) if checksum_path is not None else out.with_name(out.name + ".sha256")
    sidecar.write_text(f"{file_sha}  {out.name}\n", encoding="utf-8")
    return {
        "bundle_path": str(out),
        "checksum_path": str(sidecar),
        "bundle_file_sha256": file_sha,
        "payload_sha256": envelope["payload_sha256"],
        "size_bytes": len(raw),
    }


def _read_expected_sidecar_sha(checksum_path: Path, bundle_name: str) -> str:
    if not checksum_path.is_file():
        raise ResultBundleError(f"Required checksum sidecar not found: {checksum_path}")
    text = checksum_path.read_text(encoding="utf-8").strip()
    parts = text.split()
    if not parts or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
        raise ResultBundleError(f"Invalid checksum sidecar format: {checksum_path}")
    if len(parts) >= 2 and parts[1] != bundle_name:
        raise ResultBundleError(
            f"Checksum sidecar filename mismatch: expected {bundle_name!r}, found {parts[1]!r}"
        )
    return parts[0]


def verify_result_bundle_file(
    bundle_path: str | Path,
    *,
    checksum_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle = Path(bundle_path)
    if not bundle.is_file():
        raise ResultBundleError(f"Result bundle not found: {bundle}")
    sidecar = Path(checksum_path) if checksum_path is not None else bundle.with_name(bundle.name + ".sha256")
    expected_file_sha = _read_expected_sidecar_sha(sidecar, bundle.name)
    raw = bundle.read_bytes()
    actual_file_sha = sha256_bytes(raw)
    if actual_file_sha != expected_file_sha:
        raise ResultBundleError(
            f"Result bundle checksum mismatch: expected {expected_file_sha}, got {actual_file_sha}"
        )
    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResultBundleError("Result bundle is not valid UTF-8 JSON") from exc
    if not isinstance(envelope, dict) or envelope.get("schema_version") != RESULT_BUNDLE_SCHEMA:
        raise ResultBundleError("Result bundle envelope schema_version mismatch")
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        raise ResultBundleError("Result bundle envelope missing payload object")
    actual_payload_sha = payload_digest(payload)
    if actual_payload_sha != envelope.get("payload_sha256"):
        raise ResultBundleError("Result bundle embedded payload_sha256 mismatch")
    validate_public_payload(payload)
    return payload


def verify_payload_against_local_config(payload: Mapping[str, Any], config: Mapping[str, Any], config_sha: str) -> None:
    if str(payload.get("config_sha256")) != str(config_sha):
        raise ResultBundleError(
            f"Result bundle config fingerprint does not match local locked config: {payload.get('config_sha256')} != {config_sha}"
        )
    split = payload["split_fingerprints"]
    expected = config["validation"]
    for key, cfg_key in (
        ("m3_config_sha256", "m3_config_sha256"),
        ("m3_manifest_sha256", "m3_manifest_sha256"),
        ("development_membership_sha256", "development_membership_sha256"),
        ("confirmation_partition_sha256", "confirmation_partition_sha256"),
    ):
        if str(split.get(key)) != str(expected[cfg_key]):
            raise ResultBundleError(f"Result bundle split fingerprint mismatch: {key}")
    if split.get("outer_fold_sha256") != expected["outer_fold_sha256"]:
        raise ResultBundleError("Result bundle outer fold fingerprints mismatch local locked M3")
    if split.get("outer_repeat_sha256") != expected["outer_repeat_sha256"]:
        raise ResultBundleError("Result bundle outer repeat fingerprints mismatch local locked M3")
    if split.get("confirmation_partition_used") is not False or split.get("test_data_accessed") is not False:
        raise ResultBundleError("Result bundle must certify confirmation untouched and test unaccessed")


def _ensure_destination_policy(destination: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        rel = destination.resolve().relative_to(repo_root)
    except ValueError:
        return
    first = rel.parts[0] if rel.parts else ""
    if first not in {"artifacts", "experiments", "submissions"}:
        raise ResultBundleError(
            f"Imported research artifacts may only be written under ignored artifact/experiment roots; got {rel.as_posix()}"
        )


def import_result_bundle(
    bundle_path: str | Path,
    *,
    destination: str | Path = "artifacts/m8b/imported",
    checksum_path: str | Path | None = None,
    config_path: str | Path = "configs/m8b_gpu_research.json",
    allow_private_oof: bool = False,
    private_oof_file: str | Path | None = None,
    private_oof_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify a downloaded research bundle, validate fingerprints, import aggregate locally."""

    dest = Path(destination)
    if not dest.is_absolute():
        dest = Path(__file__).resolve().parents[3] / dest
    _ensure_destination_policy(dest)
    payload = verify_result_bundle_file(bundle_path, checksum_path=checksum_path)
    try:
        config, config_sha = load_m8b_config(config_path)
    except M8BConfigError as exc:
        raise ResultBundleError(str(exc)) from exc
    verify_payload_against_local_config(payload, config, config_sha)
    dest.mkdir(parents=True, exist_ok=True)
    summary = {
        "import_schema_version": "m8b-imported-result-summary-v1",
        "source_bundle_name": Path(bundle_path).name,
        "source_bundle_file_sha256": sha256_file(bundle_path),
        "payload_sha256": payload_digest(payload),
        "config_sha256": payload["config_sha256"],
        "bundle_type": payload["bundle_type"],
        "campaign_phase": payload.get("campaign_phase"),
        "candidate_count": len(payload["candidates"]),
        "candidate_ids": sorted(payload["candidates"]),
        "failures_count": len(payload["failures"]),
        "public_bundle_validated": True,
        "patient_level_oof_imported": False,
        "private_oof_note": "Public bundle contains no patient-level OOF; optional private OOF kept separate and never committed.",
    }
    private_manifest = None
    if allow_private_oof and private_oof_file is not None:
        private_manifest = verify_and_import_private_oof(
            private_oof_file,
            destination=dest / "private",
            expected_sha256=private_oof_sha256,
        )
        summary["patient_level_oof_imported"] = True
        summary["private_oof_manifest"] = private_manifest
    elif private_oof_file is not None and not allow_private_oof:
        raise ResultBundleError(
            "Private OOF file supplied without explicit --allow-private-oof authorization flag"
        )
    tmp = dest / "imported_result_summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(dest / "imported_result_summary.json")
    validated_payload_path = dest / "imported_public_payload.json"
    validated_payload_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"summary": summary, "destination": str(dest), "payload": payload}


def write_private_oof_artifact(
    *,
    predictions_by_candidate: Mapping[str, Mapping[str, Sequence[float]]],
    patient_ids: Sequence[str],
    destination_dir: str | Path,
    config_sha256: str,
    checksum_name: str = "private_oof_predictions.npz",
) -> dict[str, Any]:
    """Write private patient-level OOF to an explicitly private/ignored directory.

    Never call with a committed/public path. The companion checksum is recorded
    as a manifest entry; OOF data are not embedded in public result JSON.
    """

    dest = Path(destination_dir)
    if "private" not in dest.parts:
        raise ResultBundleError("Private OOF must be written under an explicit private directory")
    dest.mkdir(parents=True, exist_ok=True)
    ids = [str(x) for x in patient_ids]
    arrays: dict[str, np.ndarray] = {"patient_ids": np.asarray(ids, dtype="<U32")}
    for cid, folds in predictions_by_candidate.items():
        for key, values in folds.items():
            arr = np.asarray(values, dtype=np.float64).reshape(-1)
            if not bool(np.isfinite(arr).all()):
                raise ResultBundleError(f"Private OOF for {cid}:{key} contains non-finite values")
            arrays[f"{cid}__{key}"] = arr
    out = dest / str(checksum_name)
    with out.open("wb") as handle:
        np.savez(handle, **arrays)
    digest = sha256_file(out)
    manifest = {
        "filename": out.name,
        "sha256": digest,
        "size_bytes": int(out.stat().st_size),
        "private_patient_level_oof": True,
        "must_never_be_committed_or_published": True,
        "config_sha256": str(config_sha256),
    }
    (dest / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    return manifest


def verify_and_import_private_oof(
    private_oof_file: str | Path,
    *,
    destination: str | Path,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    src = Path(private_oof_file)
    if not src.is_file():
        raise ResultBundleError(f"Private OOF artifact not found: {src}")
    actual = sha256_file(src)
    if expected_sha256 is not None and str(expected_sha256) != actual:
        raise ResultBundleError("Private OOF SHA-256 mismatch")
    sidecar = src.with_name(src.name + ".sha256")
    if sidecar.is_file():
        expected = _read_expected_sidecar_sha(sidecar, src.name)
        if expected != actual:
            raise ResultBundleError("Private OOF sidecar checksum mismatch")
    elif expected_sha256 is None:
        raise ResultBundleError("Private OOF requires sidecar checksum or expected SHA-256")
    dest = Path(destination)
    _ensure_destination_policy(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / src.name
    target.write_bytes(src.read_bytes())
    return {
        "filename": target.name,
        "destination": str(target),
        "sha256": actual,
        "size_bytes": int(target.stat().st_size),
        "private_only": True,
        "committed_or_published": False,
    }
