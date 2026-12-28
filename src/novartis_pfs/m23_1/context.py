"""Development-only context and checksum-verified M23 evidence loading for M23.1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    M23_1_CONFIG_PATH,
    M23_1_STARTING_CHECKPOINT,
    config_fingerprint,
    load_m23_1_config,
    sha256_file,
    sha256_text,
)


class M23_1ContextError(RuntimeError):
    """Invalid audit context, frozen evidence or checkpoint identity."""


def _verify_checkpoint_checksum(data: Mapping[str, Any], label: str) -> None:
    from .config import canonical_json, compact_canonical_json
    if "checkpoint_sha256" not in data:
        raise M23_1ContextError(f"Checkpoint missing checksum: {label}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if data["checkpoint_sha256"] not in (
        sha256_text(canonical_json(base)),
        sha256_text(compact_canonical_json(base)),
    ):
        raise M23_1ContextError(f"Checkpoint checksum mismatch: {label}")


def load_m23_checkpoints(
    root: Path,
    *,
    expected_config_sha: str,
    expected_fingerprint: str,
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[tuple[int, int], dict[str, Any]]:
    ck_root = root / "artifacts/m23/m23-bd93c7ed3d7d9e3b"
    if not ck_root.is_dir():
        raise M23_1ContextError(f"Accepted M23 private checkpoint directory missing: {ck_root}")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(fold_index):
        p = ck_root / f"fold_{key[0]}_{key[1]}.json"
        if not p.is_file():
            raise M23_1ContextError(f"Missing M23 checkpoint: {p.name}")
        data = json.loads(p.read_text(encoding="utf-8"))
        _verify_checkpoint_checksum(data, p.name)
        expected = {
            "schema_version": "m23-fold-checkpoint-v1",
            "config_sha256": expected_config_sha,
            "experiment_fingerprint": expected_fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(fold_index[key]["expected"]["fingerprint"]),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M23_1ContextError(f"M23 checkpoint identity mismatch {k}: {p.name}")
        out[key] = data
    if len(out) != 15:
        raise M23_1ContextError(f"Expected 15 M23 checkpoints; got {len(out)}")
    return out


@dataclass
class AuditContext:
    repo_root: Path
    data_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    audit_context: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    bundle: Any
    m23_checkpoints: dict[tuple[int, int], dict[str, Any]]
    m23_reports: dict[str, Any]
    raw_sources: Any | None = None


def prepare_audit_context(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M23_1_CONFIG_PATH,
    data_root: str | Path = "data",
    load_raw_sources: bool = True,
) -> AuditContext:
    from novartis_pfs.m23.context import prepare_m23_context
    from novartis_pfs.features.m5_factory import load_m5_feature_sources

    root = Path(repo_root).resolve()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m23_1_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, M23_1_STARTING_CHECKPOINT)
    ref = config["reference_contract"]
    # Verify locked reference report hashes before use.
    for key, hkey in (
        ("m23_runtime_report_path", "m23_runtime_report_sha256"),
        ("m23_reference_report_path", "m23_reference_report_sha256"),
        ("m23_decision_report_path", "m23_decision_report_sha256"),
        ("m23_robustness_report_path", "m23_robustness_report_sha256"),
        ("m23_ab_margin_report_path", "m23_ab_margin_report_sha256"),
        ("m23_candidate_comparison_path", "m23_candidate_comparison_sha256"),
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / ref[key]
        if not p.is_file() or sha256_file(p) != ref[hkey]:
            raise M23_1ContextError(f"Protected reference missing/hash mismatch: {ref[key]}")
    if sha256_file(root / ref["m23_config_path"]) != ref["m23_config_sha256"]:
        raise M23_1ContextError("M23 config hash mismatch")
    for rel, expected in ref["m22_1_corrected_reports_sha256"].items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M23_1ContextError(f"M22.1 corrected report hash mismatch: {rel}")
    # Prepare the accepted M23 context (development-only; no confirmation access).
    ctx = prepare_m23_context(
        repo_root=root,
        config_path=root / "configs/m23_score_normalization_integration.json",
        data_root=Path(data_root),
        artifacts_root=Path("artifacts/m23"),
    )
    dev_ids = list(ctx.dev_ids)
    confirm_ids = list(ctx.confirm_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M23_1ContextError("Frozen 974/172 split mismatch")
    checkpoints = load_m23_checkpoints(
        root,
        expected_config_sha=ref["m23_config_sha256"],
        expected_fingerprint=ref["m23_experiment_fingerprint"],
        fold_index=ctx.fold_index,
    )
    reports = {}
    for name in (
        "m23_reference_reconstruction.json", "m23_decision_assessment.json",
        "m23_robustness_results.json", "m23_ab_margin_decomposition.json",
        "m23_candidate_comparison.csv", "m23_runtime_resources.json",
        "m23_component_influence.json", "m23_schedule_results.json",
        "m23_toxicity_sensitivity.json", "m23_paired_comparisons.json",
        "m23_score_geometry_diagnostics.json",
    ):
        p = root / "reports" / name
        if name.endswith(".csv"):
            reports[name] = p.read_text(encoding="utf-8")
        else:
            reports[name] = json.loads(p.read_text(encoding="utf-8"))
    raw_sources = None
    if load_raw_sources:
        raw_sources = load_m5_feature_sources(Path(data_root) if Path(data_root).is_absolute() else root / data_root, include_ids=dev_ids)
    return AuditContext(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / Path(data_root),
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        audit_context=ctx,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        fold_index=dict(ctx.fold_index),
        dev_target_lookup=dict(ctx.dev_target_lookup),
        bundle=ctx.bundle,
        m23_checkpoints=checkpoints,
        m23_reports=reports,
        raw_sources=raw_sources,
    )
