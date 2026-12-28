"""Frozen development context, source transformations, and feature-frame builders for M25R.2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k05_pipeline import validate_k05_temporal_sources
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m19.features import build_scenario_definitions
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

from .config import (
    DEV_MEMBERSHIP_SHA256,
    DEV_N,
    FROZEN_ROBUSTNESS_13,
    FROZEN_SCHEDULE_7,
    M3_CONFIG_PATH,
    M3_CONFIG_SHA256,
    M3_FOLD_MANIFEST_PATH,
    M3_FOLD_MANIFEST_SHA256,
    M3_ROBUSTNESS_PROTOCOL_PATH,
    M3_ROBUSTNESS_PROTOCOL_SHA256,
    P0_ID,
    P1_ID,
    P2_ID,
    P3_ID,
    TEMPORAL_STRESSES_4,
    sha256_file,
    sha256_text,
)
from .eligibility import (
    CORRECTED_POLICY_IDS,
    PRIOR_MED_FEATURE_ORDER,
    PriorMedEligibilityError,
    apply_prior_med_policy,
    build_prior_med_block_with_policy,
)


class M25R2ContextError(RuntimeError):
    """Invalid frozen partition, source transformation, or feature build."""


@dataclass
class M25R2Context:
    repo_root: Path
    data_root: Path
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    sources: M5FeatureSources
    raw_main_clean: pd.DataFrame
    ecog_dev: pd.DataFrame
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    scenario_specs: dict[str, Any]
    schedule_defs: dict[str, Any]
    historical_stress_inputs: dict[str, dict[str, Any]]
    compact_clean: pd.DataFrame
    compact_blocks: dict[str, str]
    compact_frames: dict[str, pd.DataFrame]
    transfer_clean_by_policy: dict[str, pd.DataFrame]
    transfer_blocks: dict[str, str]
    transfer_frames: dict[str, dict[str, pd.DataFrame]]
    categorical_frame_clean: pd.DataFrame
    target_events: np.ndarray
    target_times: np.ndarray
    target_strata: list[str]


def _verify_frozen_files(root: Path) -> None:
    for rel, expected in (
        (M3_CONFIG_PATH, M3_CONFIG_SHA256),
        (M3_FOLD_MANIFEST_PATH, M3_FOLD_MANIFEST_SHA256),
        (M3_ROBUSTNESS_PROTOCOL_PATH, M3_ROBUSTNESS_PROTOCOL_SHA256),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M25R2ContextError(f"Frozen M3 file missing or SHA-256 mismatch: {rel}")


def load_development_base(repo_root: str | Path, data_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    data = Path(data_root)
    if not data.is_absolute():
        data = root / data
    _verify_frozen_files(root)
    contract, bundle = verify_frozen_m3_framework(
        data, root / M3_CONFIG_PATH, root / M3_FOLD_MANIFEST_PATH
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != DEV_N or sha256_text("\n".join(dev_ids) + "\n") != DEV_MEMBERSHIP_SHA256:
        raise M25R2ContextError("Frozen development membership mismatch")
    if len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M25R2ContextError("Frozen development/confirmation partition mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M25R2ContextError("Development feature-source alignment mismatch")
    raw_main = load_table(data / "train.csv")
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    if raw_main["USUBJID"].duplicated().any():
        raise M25R2ContextError("Duplicate USUBJID in training main table")
    raw_main_clean = raw_main.set_index("USUBJID").loc[dev_ids].reset_index()
    ecog_all = load_table(data / "train" / "ECOG.csv")
    ecog_all["USUBJID"] = ecog_all["USUBJID"].astype(str)
    ecog_dev = ecog_all.loc[ecog_all["USUBJID"].isin(set(dev_ids))].copy().reset_index(drop=True)
    events = np.asarray(dev_sources.targets.event, dtype=int)
    if int(events.sum()) != 515 or int((events == 0).sum()) != 459:
        raise M25R2ContextError("Frozen development event/censoring counts mismatch")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda r: int(r.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda f: int(f.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(confirm_ids) or not set(val_ids).isdisjoint(confirm_ids):
                raise M25R2ContextError(f"Fold isolation failure at {key}")
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": int(repeat.repeat_seed),
                "outer_fold": int(fold.outer_fold),
                "train_ids": train_ids,
                "val_ids": val_ids,
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M25R2ContextError("Expected 15 frozen outer folds")
    labeled = bundle.labeled.set_index("USUBJID")
    target_events = np.asarray([int(labeled.loc[p, "event"]) for p in dev_ids], dtype=int)
    target_times = np.asarray([float(labeled.loc[p, "days"]) for p in dev_ids], dtype=float)
    target_strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]
    dev_target_lookup = {p: (int(e), float(t)) for p, e, t in zip(dev_ids, target_events, target_times)}
    return {
        "repo_root": root,
        "data_root": data,
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirm_ids": confirm_ids,
        "sources": dev_sources,
        "raw_main_clean": raw_main_clean,
        "ecog_dev": ecog_dev,
        "dev_target_lookup": dev_target_lookup,
        "fold_index": fold_index,
        "target_events": target_events,
        "target_times": target_times,
        "target_strata": target_strata,
    }


def _copy_sources_with_prior(sources: M5FeatureSources, prior_table: pd.DataFrame) -> M5FeatureSources:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    supp["PriorMED"] = prior_table.reset_index(drop=True).copy(deep=True)
    legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def apply_policy_to_sources(sources: M5FeatureSources, policy_id: str) -> tuple[M5FeatureSources, dict[str, Any]]:
    """Apply a policy before feature construction with mandatory validation.

    P0_HISTORICAL is the unmodified accepted K05/M5 behavioral path and only runs
    the historical K05 temporal validator. Corrected policies P1/P2/P3 always run
    the new eligibility validator/transform first and then the existing K05
    temporal validation on the resulting sources.
    """
    prior = sources.supplementary_sources.get("PriorMED")
    if prior is None:
        raise M25R2ContextError("PriorMED supplementary table missing")
    if policy_id == P0_ID:
        meta = {"policy_id": P0_ID, "path": "historical_unmodified_m5_k05", "transformed": False}
        out = sources
    elif policy_id in CORRECTED_POLICY_IDS:
        transformed_prior, meta = apply_prior_med_policy(prior, policy_id)
        out = _copy_sources_with_prior(sources, transformed_prior)
        meta = {**meta, "path": "versioned_prior_med_eligibility_layer", "transformed": True}
    else:
        raise M25R2ContextError(f"Unknown policy_id: {policy_id!r}")
    temporal = validate_k05_temporal_sources(out)
    meta = {**meta, "k05_temporal_validation_status": temporal["status"]}
    return out, meta


def build_historical_stress_inputs(
    repo_root: Path,
    sources: M5FeatureSources,
    raw_main_clean: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    scenario_defs = build_scenario_definitions(repo_root, repo_root / M3_ROBUSTNESS_PROTOCOL_PATH)
    scenario_specs = scenario_defs["scenario_specs"]
    schedule_defs = scenario_defs["schedule_defs"]
    inputs: dict[str, dict[str, Any]] = {}
    for sid in FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7:
        stressed_sources, stressed_raw, meta = apply_m12c_stress(
            dev_sources=sources,
            raw_main_clean=raw_main_clean,
            scenario_id=sid,
            scenario_specs=scenario_specs,
            schedule_defs=schedule_defs,
        )
        inputs[sid] = {"sources": stressed_sources, "raw_main": stressed_raw, "meta": meta}
    return scenario_specs, schedule_defs, inputs


def temporal_stress_prior_table(base_prior: pd.DataFrame, scenario_id: str) -> pd.DataFrame:
    if scenario_id not in TEMPORAL_STRESSES_4:
        raise M25R2ContextError(f"Unknown temporal stress: {scenario_id}")
    out = base_prior.copy(deep=True).reset_index(drop=True)
    if scenario_id == "M25R2_T_LINKED_FIELDS_UNAVAILABLE":
        out["PTMEDBRESP"] = ""
        out["PTMEDREAS"] = ""
    elif scenario_id == "M25R2_T_END_DATES_UNAVAILABLE":
        out["PTMEDENDDAY"] = ""
    elif scenario_id == "M25R2_T_PRIORMED_UNAVAILABLE":
        out = out.iloc[0:0].copy(deep=True)
    elif scenario_id == "M25R2_T_CLASS_SETTING_COMPLETION_UNAVAILABLE":
        out["PTMEDENDDAY"] = ""
        out["PTMEDBRESP"] = ""
        out["PTMEDREAS"] = ""
    return out


def build_policy_sources_for_scenario(
    base_ctx: M25R2Context,
    policy_id: str,
    scenario_id: str,
) -> tuple[M5FeatureSources, dict[str, Any]]:
    if scenario_id == "clean":
        return apply_policy_to_sources(base_ctx.sources, policy_id)
    if scenario_id in FROZEN_ROBUSTNESS_13 or scenario_id in FROZEN_SCHEDULE_7:
        stressed = base_ctx.historical_stress_inputs[scenario_id]["sources"]
        return apply_policy_to_sources(stressed, policy_id)
    if scenario_id in TEMPORAL_STRESSES_4:
        stressed_prior = temporal_stress_prior_table(base_ctx.sources.supplementary_sources["PriorMED"], scenario_id)
        stressed = _copy_sources_with_prior(base_ctx.sources, stressed_prior)
        return apply_policy_to_sources(stressed, policy_id)
    raise M25R2ContextError(f"Unknown scenario: {scenario_id}")


def build_transfer_frame(sources: M5FeatureSources, expected_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    ds = build_m5_feature_dataset(sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    frame = ds.X.reset_index(drop=True)
    if expected_columns is not None and list(frame.columns) != list(expected_columns):
        raise M25R2ContextError("Transfer feature columns mismatch")
    if frame.shape[1] != 146:
        raise M25R2ContextError(f"Expected 146 transfer raw columns, got {frame.shape[1]}")
    return frame, {str(k): str(v) for k, v in ds.manifest["feature_blocks"].items()}


def build_compact_frame(sources: M5FeatureSources, expected_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    ds = build_m5_feature_dataset(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
    frame = ds.X.reset_index(drop=True)
    if expected_columns is not None and list(frame.columns) != list(expected_columns):
        raise M25R2ContextError("Compact feature columns mismatch")
    if frame.shape[1] != 30:
        raise M25R2ContextError(f"Expected 30 compact raw columns, got {frame.shape[1]}")
    return frame, {str(k): str(v) for k, v in ds.manifest["feature_blocks"].items()}


def slice_frame_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    pos = {str(p): i for i, p in enumerate(all_ids)}
    missing = [str(p) for p in ids if str(p) not in pos]
    if missing:
        raise M25R2ContextError(f"Requested {len(missing)} IDs absent from aligned frame")
    return frame.iloc[[pos[str(p)] for p in ids]].reset_index(drop=True)


def build_full_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M25R2Context:
    """Construct all frozen context data, scenarios, and policy feature frames once."""
    root = Path(repo_root).resolve()
    base = load_development_base(root, data_root)
    data = base["data_root"]
    dev_ids = base["dev_ids"]
    sources = base["sources"]
    raw_main_clean = base["raw_main_clean"]
    scenario_specs, schedule_defs, historical_inputs = build_historical_stress_inputs(
        root, sources, raw_main_clean
    )
    compact_clean, compact_blocks = build_compact_frame(sources)
    compact_frames: dict[str, pd.DataFrame] = {"clean": compact_clean}
    for sid in FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7:
        frame, _ = build_compact_frame(historical_inputs[sid]["sources"], expected_columns=list(compact_clean.columns))
        compact_frames[sid] = frame
    for sid in TEMPORAL_STRESSES_4:
        compact_frames[sid] = compact_clean
    # Categorical baseline frame uses only raw main + baseline ECOG; never PriorMED.
    from novartis_pfs.m21.categorical import build_categorical_field_frame

    categorical_clean = build_categorical_field_frame(raw_main_clean, dev_ids, ecog_table=base["ecog_dev"])
    all_sids = ["clean"] + list(FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7 + TEMPORAL_STRESSES_4)
    raw_sources_by_sid: dict[str, M5FeatureSources] = {
        sid: raw_sources_for_scenario(sources, historical_inputs, sid) for sid in all_sids
    }
    transfer_frames: dict[str, dict[str, pd.DataFrame]] = {}
    transfer_blocks: dict[str, str] = {}
    transfer_clean_by_policy: dict[str, pd.DataFrame] = {}
    frames_by_policy_source_id: dict[tuple[str, int], pd.DataFrame] = {}
    p0_frames: dict[str, pd.DataFrame] = {}
    for policy in (P0_ID, P1_ID, P2_ID, P3_ID):
        frames_for_policy: dict[str, pd.DataFrame] = {}
        for sid in all_sids:
            raw_src = raw_sources_by_sid[sid]
            expected_cols = list(p0_frames["clean"].columns) if p0_frames else None
            src_id = id(raw_src)
            cache_key = (policy, src_id)
            if policy == P1_ID:
                # Validate P1; P1 must never mutate valid tables. Reuse P0 frame only when
                # the transformed table equals P0 raw prior exactly, otherwise build and compare.
                transformed, _ = apply_policy_to_sources(raw_src, P1_ID)
                prior_p0 = raw_src.supplementary_sources["PriorMED"].reset_index(drop=True)
                prior_p1 = transformed.supplementary_sources["PriorMED"].reset_index(drop=True)
                if prior_p0.equals(prior_p1):
                    frame = p0_frames[sid].copy(deep=True)
                    blocks = transfer_blocks
                else:
                    frame, blocks, _ = build_policy_transfer_frame(raw_src, P1_ID, expected_columns=expected_cols)
                if sid == "clean":
                    transfer_clean_by_policy[policy] = frame
                frames_for_policy[sid] = frame
                continue
            if cache_key in frames_by_policy_source_id and policy in (P0_ID, P2_ID, P3_ID):
                frame = frames_by_policy_source_id[cache_key]
                blocks = transfer_blocks
            else:
                frame, blocks, _ = build_policy_transfer_frame(raw_src, policy, expected_columns=expected_cols)
                frames_by_policy_source_id[cache_key] = frame
            if policy == P0_ID:
                if sid == "clean":
                    transfer_blocks = blocks
                    transfer_clean_by_policy[policy] = frame
                p0_frames[sid] = frame
            if sid == "clean":
                transfer_clean_by_policy[policy] = frame
            frames_for_policy[sid] = frame
        transfer_frames[policy] = frames_for_policy
    return M25R2Context(
        repo_root=root,
        data_root=data,
        contract=base["contract"],
        bundle=base["bundle"],
        dev_ids=dev_ids,
        confirm_ids=base["confirm_ids"],
        sources=sources,
        raw_main_clean=raw_main_clean,
        ecog_dev=base["ecog_dev"],
        dev_target_lookup=base["dev_target_lookup"],
        fold_index=base["fold_index"],
        scenario_specs=scenario_specs,
        schedule_defs=schedule_defs,
        historical_stress_inputs=historical_inputs,
        compact_clean=compact_clean,
        compact_blocks=compact_blocks,
        compact_frames=compact_frames,
        transfer_clean_by_policy=transfer_clean_by_policy,
        transfer_blocks=transfer_blocks,
        transfer_frames=transfer_frames,
        categorical_frame_clean=categorical_clean,
        target_events=base["target_events"],
        target_times=base["target_times"],
        target_strata=base["target_strata"],
    )

def build_guarded_transfer_features(
    sources: M5FeatureSources,
    policy_id: str,
    *,
    expected_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, Any]]:
    """Mandatory single entry point for corrected transfer feature construction.

    Validation/transformation happens before the feature builder is called; no
    skip-validation flag exists for P1/P2/P3 paths.
    """
    return build_policy_transfer_frame(sources, policy_id, expected_columns=expected_columns)


def inspect_k05_inference_table_availability(
    data_root: str | Path,
    *,
    split: str = "test",
) -> dict[str, Any]:
    """Distinguish absent vs present-but-empty vs present rows for inference tables."""
    from novartis_pfs.features.m5_factory import M5_SUPPLEMENTARY_COLUMNS

    root = Path(data_root)
    split_name = str(split)
    main_path = root / f"{split_name}.csv"
    tables: dict[str, Any] = {}
    for table in M5_SUPPLEMENTARY_COLUMNS:
        path = root / split_name / f"{table}.csv"
        if not path.is_file():
            tables[table] = {
                "availability": "ABSENT",
                "path_exists": False,
                "size_bytes": None,
                "record_rows": None,
                "diagnostic_reason": "file_absent",
            }
            continue
        size = int(path.stat().st_size)
        if size == 0:
            tables[table] = {
                "availability": "PRESENT_EMPTY",
                "path_exists": True,
                "size_bytes": 0,
                "record_rows": 0,
                "diagnostic_reason": "zero_byte_file",
            }
            continue
        frame = load_table(path)
        rows = int(len(frame))
        tables[table] = {
            "availability": "PRESENT_EMPTY" if rows == 0 else "PRESENT_NONEMPTY",
            "path_exists": True,
            "size_bytes": size,
            "record_rows": rows,
            "diagnostic_reason": "header_only_empty_rows" if rows == 0 else "present_records",
        }
    return {
        "schema_version": "m25r2-inference-availability-v1",
        "split": split_name,
        "main_path": str(main_path),
        "main_exists": bool(main_path.is_file()),
        "main_size_bytes": int(main_path.stat().st_size) if main_path.is_file() else None,
        "tables": tables,
        "absent_tables": sorted(k for k, v in tables.items() if v["availability"] == "ABSENT"),
        "present_empty_tables": sorted(k for k, v in tables.items() if v["availability"] == "PRESENT_EMPTY"),
        "present_nonempty_tables": sorted(k for k, v in tables.items() if v["availability"] == "PRESENT_NONEMPTY"),
    }

def build_policy_transfer_frame(
    raw_sources: M5FeatureSources,
    policy_id: str,
    *,
    expected_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, Any]]:
    """Build transfer features under a policy with pre-grouping eligibility.

    For P2/P3, validation and raw-table masking run before M5 grouping, and the
    versioned PriorMED block computes linked response/reason consensus only over
    rows eligible for linked completion information so an ineligible duplicate
    row cannot override an eligible row. All nonlinked features are identical to
    the historical M5 block. P0/P1 use the unmodified historical M5 block.
    """
    raw_prior = raw_sources.supplementary_sources.get("PriorMED")
    if raw_prior is None:
        raise M25R2ContextError("PriorMED supplementary table missing")
    transformed, meta = apply_policy_to_sources(raw_sources, policy_id)
    ds = build_m5_feature_dataset(transformed, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    frame = ds.X.reset_index(drop=True)
    if expected_columns is not None and list(frame.columns) != list(expected_columns):
        raise M25R2ContextError("Transfer feature columns mismatch")
    if frame.shape[1] != 146:
        raise M25R2ContextError(f"Expected 146 transfer raw columns, got {frame.shape[1]}")
    blocks = {str(k): str(v) for k, v in ds.manifest["feature_blocks"].items()}
    if policy_id in (P2_ID, P3_ID):
        if not all(c in frame.columns for c in PRIOR_MED_FEATURE_ORDER):
            raise M25R2ContextError("Transfer frame missing expected PriorMED columns")
        ids = [str(v) for v in ds.alignment.patient_ids]
        versioned = build_prior_med_block_with_policy(ids, raw_prior, policy_id)
        for col in PRIOR_MED_FEATURE_ORDER:
            frame[col] = versioned[col].to_numpy(dtype=float)
        meta = {**meta, "versioned_eligibility_aware_prior_med_block": True, "raw_prior_rows_preserved": int(len(raw_prior))}
    else:
        meta = {**meta, "versioned_eligibility_aware_prior_med_block": False}
    return frame, blocks, meta


def raw_sources_for_scenario(
    sources: M5FeatureSources,
    historical_inputs: Mapping[str, Mapping[str, Any]],
    scenario_id: str,
) -> M5FeatureSources:
    if scenario_id == "clean":
        return sources
    if scenario_id in historical_inputs:
        return historical_inputs[scenario_id]["sources"]
    if scenario_id in TEMPORAL_STRESSES_4:
        stressed_prior = temporal_stress_prior_table(sources.supplementary_sources["PriorMED"], scenario_id)
        return _copy_sources_with_prior(sources, stressed_prior)
    raise M25R2ContextError(f"Unknown scenario: {scenario_id}")

