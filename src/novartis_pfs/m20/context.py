"""M20 frozen development context, scenario inputs and feature frames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.m19.features import (
    build_scenario_definitions,
    build_stress_inputs,
    build_transfer_frames_by_scenario,
    make_compact_preprocessor,
    make_transfer_preprocessor,
    slice_by_ids,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains

from .config import (
    ALL_SCENARIOS,
    M20_CONFIG_PATH,
    M20_STARTING_CHECKPOINT,
    config_fingerprint,
    load_m20_config,
    sha256_file,
)
from .objective import normalize_stage_classes

M8C_CONFIG_PATH = "configs/m8c_clinical_domain_generalization.json"
M8C_CONFIG_SHA256 = "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"


class M20ContextError(RuntimeError):
    """Invalid M20 frozen context or input alignment failure."""


@dataclass
class M20Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    raw_main_clean: pd.DataFrame
    dev_sources: M5FeatureSources
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    scenario_defs: dict[str, Any]
    stress_inputs: dict[str, dict[str, Any]]
    transfer_frames: dict[str, pd.DataFrame]
    transfer_same_as_clean: dict[str, bool]
    transfer_columns: list[str]
    transfer_blocks: dict[str, str]
    compact_frames: dict[str, pd.DataFrame]
    compact_columns: list[str]
    compact_blocks: dict[str, str]
    stage_classes_by_id: dict[str, str]
    domain_masks: dict[str, np.ndarray]
    domain_records: dict[str, dict[str, Any]]
    domain_axis: dict[str, str]
    axis_domains: dict[str, tuple[str, str]]
    domain_names: list[str]


def _build_compact_frames(
    *,
    dev_sources: M5FeatureSources,
    stress_inputs: Mapping[str, Mapping[str, Any]],
    dev_ids: list[str],
) -> tuple[dict[str, pd.DataFrame], list[str], dict[str, str]]:
    clean_ds = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    columns = list(clean_ds.X.columns)
    blocks = {str(k): str(v) for k, v in clean_ds.manifest["feature_blocks"].items()}
    if tuple(str(v) for v in clean_ds.alignment.patient_ids) != tuple(dev_ids):
        raise M20ContextError("Compact feature patient alignment mismatch")
    frames: dict[str, pd.DataFrame] = {"clean": clean_ds.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds = build_m5_feature_dataset(
            stress_inputs[sid]["sources"], blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
        )
        frame = ds.X.reset_index(drop=True)
        if list(frame.columns) != columns:
            raise M20ContextError(f"Compact stress columns mismatch: {sid}")
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(dev_ids):
            raise M20ContextError(f"Compact stress alignment mismatch: {sid}")
        frames[sid] = frame
    return frames, columns, blocks


def _build_domain_masks(
    repo_root: Path,
    dev_sources: M5FeatureSources,
    config: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, str], dict[str, tuple[str, str]], list[str]]:
    path = repo_root / M8C_CONFIG_PATH
    if not path.is_file() or sha256_file(path) != M8C_CONFIG_SHA256:
        raise M20ContextError("M8C pseudo-domain configuration missing or hash mismatch")
    m8c_config = json.loads(path.read_text(encoding="utf-8"))
    records, masks, notes = build_clinical_pseudo_domains(
        dev_sources=dev_sources, config=m8c_config
    )
    selected: list[str] = []
    domain_axis: dict[str, str] = {}
    axis_domains: dict[str, tuple[str, str]] = {}
    for axis_spec in config["pseudo_domain_protocol"]["axes"]:
        aid = str(axis_spec["axis_id"])
        domains = tuple(str(d) for d in axis_spec["domains"])
        if aid not in {
            "age_at_diagnosis", "baseline_ecog_severity", "initial_metastatic_stage",
            "histologic_grade", "documented_nsai_therapy_class",
        }:
            raise M20ContextError(f"Unexpected pseudo-domain axis: {aid}")
        axis_domains[aid] = (domains[0], domains[1])
        for d in domains:
            domain_axis[d] = aid
            selected.append(d)
    missing = sorted(set(selected) - set(masks))
    if missing:
        raise M20ContextError(f"Selected pseudo-domain definitions missing from masks: {missing}")
    selected_masks = {d: np.asarray(masks[d], dtype=bool) for d in selected}
    selected_records = {str(r["domain"]): dict(r) for r in records if str(r["domain"]) in selected_masks}
    for d in selected:
        if str(selected_records[d].get("adequacy_status")) != "eligible_for_pseudo_domain_diagnostic":
            raise M20ContextError(f"M20 selected pseudo-domain unexpectedly inadequate: {d}")
    return selected_masks, selected_records, domain_axis, axis_domains, selected


def prepare_context(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M20_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m20",
) -> M20Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m20_config(cfg_path)
    if config.get("starting_checkpoint") != M20_STARTING_CHECKPOINT:
        raise M20ContextError("M20 starting checkpoint mismatch")
    fingerprint = config_fingerprint(config_sha, M20_STARTING_CHECKPOINT)
    validation = config["validation"]
    for cfg_key, hash_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / validation[cfg_key]
        if not p.is_file() or sha256_file(p) != validation[hash_key]:
            raise M20ContextError(f"Frozen M3 file missing or hash mismatch: {validation[cfg_key]}")
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    contract, bundle = verify_frozen_m3_framework(
        data, root / validation["m3_config_path"], root / validation["m3_fold_manifest_path"]
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M20ContextError("Frozen 974/172 development/confirmation split mismatch")
    if set(dev_ids) & set(confirm_ids):
        raise M20ContextError("Development and confirmation overlap")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M20ContextError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame(
        [raw_map[p] for p in dev_ids], columns=list(raw_main.columns)
    ).reset_index(drop=True)
    if len(raw_main_clean) != 974 or set(raw_main_clean["USUBJID"]) != set(dev_ids):
        raise M20ContextError("Raw development main-table alignment mismatch")
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda item: int(item.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda item: int(item.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            if key in fold_index:
                raise M20ContextError("Duplicate frozen fold key")
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            if not set(train_ids).issubset(dev_ids) or not set(val_ids).issubset(dev_ids):
                raise M20ContextError(f"Non-development patient in frozen fold {key}")
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": int(repeat.repeat_seed),
                "outer_fold": int(fold.outer_fold),
                "train_ids": train_ids,
                "val_ids": val_ids,
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M20ContextError("Expected exactly 15 frozen outer folds")
    scenario_defs = build_scenario_definitions(
        root, root / validation["m3_robustness_protocol_path"]
    )
    stress_inputs = build_stress_inputs(
        dev_sources=dev_sources,
        raw_main_clean=raw_main_clean,
        scenario_specs=scenario_defs["scenario_specs"],
        schedule_defs=scenario_defs["schedule_defs"],
    )
    transfer_frames, transfer_same, transfer_blocks = build_transfer_frames_by_scenario(
        stress_inputs=stress_inputs, patient_ids=dev_ids
    )
    transfer_columns = list(transfer_frames["clean"].columns)
    if len(transfer_columns) != 146:
        raise M20ContextError("F_SHARED_TRANSFER_V2 raw feature count mismatch")
    compact_frames, compact_columns, compact_blocks = _build_compact_frames(
        dev_sources=dev_sources, stress_inputs=stress_inputs, dev_ids=dev_ids
    )
    if len(compact_columns) != 30:
        raise M20ContextError("Accepted compact component A/B raw feature count mismatch")
    # Stage grouping from raw documented STAGEINIT, aligned to dev_ids.
    stage_values = raw_main_clean.set_index("USUBJID").loc[dev_ids, "STAGEINIT"].tolist()
    stage_classes = normalize_stage_classes(stage_values)
    stage_classes_by_id = {pid: str(cls) for pid, cls in zip(dev_ids, stage_classes)}
    domain_masks, domain_records, domain_axis, axis_domains, domain_names = _build_domain_masks(
        root, dev_sources, config
    )
    return M20Context(
        repo_root=root,
        data_root=data,
        artifacts_root=(Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root),
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        raw_main_clean=raw_main_clean,
        dev_sources=dev_sources,
        dev_target_lookup=dev_target_lookup,
        fold_index=fold_index,
        scenario_defs=scenario_defs,
        stress_inputs=stress_inputs,
        transfer_frames=transfer_frames,
        transfer_same_as_clean=transfer_same,
        transfer_columns=transfer_columns,
        transfer_blocks=transfer_blocks,
        compact_frames=compact_frames,
        compact_columns=compact_columns,
        compact_blocks=compact_blocks,
        stage_classes_by_id=stage_classes_by_id,
        domain_masks=domain_masks,
        domain_records=domain_records,
        domain_axis=domain_axis,
        axis_domains=axis_domains,
        domain_names=domain_names,
    )


def stage_classes_for_ids(context: M20Context, ids: list[str]) -> np.ndarray:
    return np.asarray([context.stage_classes_by_id[str(pid)] for pid in ids], dtype=object)


def make_transfer_preprocessor_for_context(context: M20Context):
    return make_transfer_preprocessor(context.transfer_columns, context.transfer_blocks)


def make_compact_preprocessor_for_context(context: M20Context):
    return make_compact_preprocessor(context.compact_blocks)


def slice_frame(frame: pd.DataFrame, ids: list[str], all_ids: list[str]) -> pd.DataFrame:
    return slice_by_ids(frame, ids, all_ids)
