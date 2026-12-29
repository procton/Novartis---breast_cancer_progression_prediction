"""M28 frozen development context, all 45 scenario feature frames and audit inputs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import M5FeatureSources, m5_feature_specs
from novartis_pfs.m21.categorical import build_categorical_field_frame
from novartis_pfs.m21.config import STRESS_BLANK_COLUMNS
from novartis_pfs.m21.context import _copy_dev_sources_with_blanked_main
from novartis_pfs.m22.config import VIEW_COLUMNS as M22_VIEW_COLUMNS, VIEW_NAMES as M22_VIEW_NAMES
from novartis_pfs.m24b.config import (
    ALL_STRESS_SCENARIOS, HELDOUT_SHIFT_SCENARIOS, HISTORICAL_36_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS, M21_REPRESENTATION_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS, FROZEN_SCHEDULE_SCENARIOS,
    TOXICITY_SPECIFIC_SCENARIOS,
)
from novartis_pfs.m24b.context import prepare_context as prepare_m24b_context
from novartis_pfs.m24b.transforms import build_transfer_compact_frames
from novartis_pfs.m25r_2.config import P3_ID
from novartis_pfs.m25r_2.context import build_policy_transfer_frame, slice_frame_by_ids

from .config import (
    ALL_44, DEV_MEMBERSHIP_SHA256, DEV_N, HO_SCENARIOS, M3_CONFIG_SHA256,
    M3_FOLD_MANIFEST_SHA256, M3_ROBUSTNESS_PROTOCOL_SHA256, STRESS_STATES,
    TRANSFER_PROXY_8, sha256_file, sha256_text,
)


class M28ContextError(RuntimeError):
    """Invalid frozen context, scenario frame or feature alignment."""


@dataclass
class M28Context:
    repo_root: Path
    data_root: Path
    m24b: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    dev_target_strata: list[str]
    dev_target_events: np.ndarray
    dev_target_times: np.ndarray
    compact_columns: list[str]
    compact_blocks: dict[str, str]
    transfer_columns: list[str]
    transfer_blocks_p3: dict[str, str]
    frames: dict[str, dict[str, Any]]
    raw_main_clean: pd.DataFrame
    sources_clean: M5FeatureSources
    m8c_records: list[dict[str, Any]]
    m8c_masks: dict[str, np.ndarray]
    m8c_meta: dict[str, Any]
    feature_contract: dict[str, Any]
    build_wall_seconds: float

    @property
    def bundle(self) -> Any:
        return self.m24b.bundle

    @property
    def dev_sources(self) -> Any:
        return self.m24b.m21.dev_sources


def _verify_frozen(root: Path) -> None:
    for rel, expected in (
        ("configs/m3_validation.json", M3_CONFIG_SHA256),
        ("reports/m3_fold_manifest.json", M3_FOLD_MANIFEST_SHA256),
        ("reports/m3_robustness_protocol.json", M3_ROBUSTNESS_PROTOCOL_SHA256),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M28ContextError(f"Frozen M3 file missing/hash mismatch: {rel}")


def _frame_hash(frame: pd.DataFrame) -> str:
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
    return sha256_text(str(arr.shape) + "|" + "\n".join(str(c) for c in frame.columns) + "|" + safe.tobytes().hex())


def _validate_frame_alignment(frame: pd.DataFrame, ids: Sequence[str], label: str) -> None:
    if len(frame) != len(ids):
        raise M28ContextError(f"Frame row count mismatch: {label}")
    vals = frame.to_numpy(dtype=float)
    if bool(np.isinf(vals).any()):
        raise M28ContextError(f"Infinite feature values in {label}")


def _build_feature_contract(context_m24b: Any, clean_compact: pd.DataFrame, clean_transfer_p3: pd.DataFrame, clean_categorical: pd.DataFrame, raw_main_clean: pd.DataFrame) -> dict[str, Any]:
    specs = m5_feature_specs()
    compact_cols = [str(c) for c in clean_compact.columns]
    transfer_cols = [str(c) for c in clean_transfer_p3.columns]
    transfer_only = [c for c in transfer_cols if c not in set(compact_cols)]
    spec_block = {c: str(specs[c].blocks[0]) if c in specs else "unknown" for c in transfer_cols}
    exclusive_by_block: dict[str, list[str]] = {}
    for c in transfer_only:
        exclusive_by_block.setdefault(spec_block.get(c, "other"), []).append(c)
    compact_by_block: dict[str, list[str]] = {}
    for c in compact_cols:
        compact_by_block.setdefault(spec_block.get(c, "other"), []).append(c)
    toxicity_raw_cols = ["CTCCOUNT", "SAECOUNT", "AEACNRIB"] + [c for g in M22_VIEW_NAMES for c in M22_VIEW_COLUMNS[g]]
    categorical_fields = [str(c) for c in clean_categorical.columns]
    prohibited = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
    if any(c in prohibited for c in compact_cols + transfer_cols + categorical_fields):
        raise M28ContextError("Prohibited identifier/outcome column present in teacher/student feature contract")
    if len(compact_cols) != 30 or list(compact_cols) != [
        "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
        "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
        "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
        "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
        "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
        "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
        "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
        "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
        "ecog_improved", "ecog_worsened",
    ]:
        raise M28ContextError("Compact 30-feature contract mismatch")
    prior_cols = sorted([c for c in transfer_only if any(t in c for t in ("prior", "priormed", "priorrad", "priorsur"))])
    vital_cols = sorted([c for c in transfer_only if c.startswith("vs_")])
    ecg_cols = sorted([c for c in transfer_only if c.startswith("ecg_")])
    qol_cols = sorted([c for c in transfer_only if c.startswith("qs1_") or c.startswith("qs2_")])
    other_cols = sorted(set(transfer_only) - set(prior_cols + vital_cols + ecg_cols + qol_cols))
    categories = {
        "baseline_clinical_values": sorted([c for c in compact_cols if c not in {"ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst", "ecog_improved", "ecog_worsened"}]),
        "ecog": ["ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst", "ecog_improved", "ecog_worsened"],
        "toxicity": toxicity_raw_cols,
        "prior_treatment": prior_cols,
        "vital_signs": vital_cols,
        "ecg": ecg_cols,
        "qol": qol_cols,
        "other_teacher_exclusive": other_cols,
    }
    return {
        "schema_version": "m28-feature-contract-v1",
        "milestone": "M28",
        "date": "2026-12-29",
        "aggregate_only_no_patient_identifiers": True,
        "prohibited_features_absent": True,
        "student_feature_space": {
            "name": "compact_30_clinical_baseline_plus_ecog",
            "authoritative_source": "src/novartis_pfs/features/m5_factory.py build_m5_feature_dataset(blocks=['clinical_baseline','ecog'], acquisition_restricted=True)",
            "raw_columns": compact_cols,
            "raw_count": len(compact_cols),
            "blocks": dict(context_m24b.m23.compact_blocks),
            "block_membership": compact_by_block,
            "student_allowed_columns_exact": compact_cols,
            "student_forbidden_teacher_exclusive_blocks": [
                "toxicity", "detailed_prior_medication_representation",
                "prior_radiotherapy_surgery_outside_compact", "ecg", "qol",
                "vital_signs", "extended_longitudinal_features",
            ],
        },
        "teacher_k05_p3_feature_sources": {
            "component_a0": {"feature_space": "compact 30 raw", "raw_count": 30},
            "component_b2": {
                "feature_space": "compact 30 raw plus toxicity burden features from M22 B02",
                "compact_raw_count": 30,
                "toxicity_raw_columns_used_by_parser": toxicity_raw_cols,
                "toxicity_raw_column_count": len(toxicity_raw_cols),
            },
            "component_c7": {
                "feature_space": "P3 F_SHARED_TRANSFER_V2 146 raw plus rare-categorical baseline fields for projection geometry",
                "transfer_raw_columns": transfer_cols,
                "transfer_raw_count": len(transfer_cols),
                "rare_categorical_field_names": categorical_fields,
                "rare_categorical_field_count": len(categorical_fields),
                "baseline_ecog_categorical_derived_from": "latest distinct valid ECOG day <=0 with conflicts missing",
            },
        },
        "shared_features": {
            "compact_30_shared_by_student_and_teacher_components_a0_b2_and_c7": compact_cols,
            "categories": categories,
        },
        "teacher_exclusive_features": {
            "transfer_only_columns_not_in_compact": transfer_only,
            "transfer_only_count": len(transfer_only),
            "by_block": {k: sorted(v) for k, v in sorted(exclusive_by_block.items())},
            "counts_by_block": {k: len(v) for k, v in sorted(exclusive_by_block.items())},
            "toxicity_burden_source_columns": toxicity_raw_cols,
            "categories": {k: categories[k] for k in ("toxicity", "prior_treatment", "vital_signs", "ecg", "qol", "other_teacher_exclusive")},
            "category_counts": {k: len(categories[k]) for k in ("toxicity", "prior_treatment", "vital_signs", "ecg", "qol", "other_teacher_exclusive")},
        },
        "representation_difference_summary": {
            "student_uses_only_compact_30": True,
            "teacher_uses_compact_30_plus_toxicity_burden_plus_transfer_146_plus_categorical_baseline": True,
            "teacher_exclusive_feature_groups": list(exclusive_by_block.keys()),
            "no_prohibited_feature_introduced": True,
            "no_masked_identity_inference": True,
            "no_studytpe_predictor_or_routing": True,
            "no_acquisition_frequency_or_documentation_proxy_added": True,
        },
    }


def build_m28_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M28Context:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    _verify_frozen(root)
    m24b = prepare_m24b_context(repo_root=root, data_root=Path(data_root))
    dev_ids = list(m24b.dev_ids)
    confirm_ids = list(m24b.confirm_ids)
    if len(dev_ids) != DEV_N or sha256_text("\n".join(dev_ids) + "\n") != DEV_MEMBERSHIP_SHA256:
        raise M28ContextError("Frozen development membership mismatch")
    if len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M28ContextError("Frozen development/confirmation split mismatch")
    # Verify authoritative scenario lists from M24B config match locked M28 config.
    if tuple(FROZEN_ROBUSTNESS_SCENARIOS) != ("S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent", "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY"):
        raise M28ContextError("Authoritative frozen scenario identities mismatch")
    if tuple(ALL_STRESS_SCENARIOS) != tuple(ALL_44):
        raise M28ContextError("Authoritative 44-scenario identity mismatch")
    if tuple(HELDOUT_SHIFT_SCENARIOS) != tuple(HO_SCENARIOS):
        raise M28ContextError("Authoritative heldout 8 scenario identity mismatch")
    if len(TRANSFER_PROXY_8) != 8 or not set(TRANSFER_PROXY_8).issubset(set(ALL_STRESS_SCENARIOS)):
        raise M28ContextError("Transfer proxy identity mismatch")

    labeled = m24b.bundle.labeled.set_index("USUBJID")
    events = np.asarray([m24b.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    times = np.asarray([m24b.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]

    clean_sources = m24b.m21.dev_sources
    clean_compact = m24b.m23.m22.compact_frames["clean"].reset_index(drop=True).copy(deep=True)
    clean_transfer_orig = m24b.m21.transfer_frames["clean"].reset_index(drop=True).copy(deep=True)
    clean_transfer_p3, transfer_blocks_p3, _meta = build_policy_transfer_frame(clean_sources, P3_ID)
    clean_transfer_p3 = clean_transfer_p3.reset_index(drop=True)
    if list(clean_transfer_p3.columns) != list(clean_transfer_orig.columns):
        raise M28ContextError("P3 transfer column schema differs from accepted clean transfer schema")
    clean_raw_main = m24b.m23.raw_main_clean.reset_index(drop=True).copy(deep=True)
    if tuple(clean_raw_main["USUBJID"].astype(str)) != tuple(dev_ids):
        raise M28ContextError("Clean raw_main alignment mismatch")
    clean_categorical = m24b.m21.categorical_frame("clean").reset_index(drop=True).copy(deep=True)
    compact_columns = [str(c) for c in clean_compact.columns]
    transfer_columns = [str(c) for c in clean_transfer_p3.columns]
    compact_blocks = {str(k): str(v) for k, v in m24b.m23.compact_blocks.items()}

    # Build all 45 scenario frames. T toxicity scenarios use clean transfer P3 (accepted M24B mapping).
    frames: dict[str, dict[str, Any]] = {}
    transfer_cache_by_id: dict[int, pd.DataFrame] = {}
    def _build_transfer_p3(sources: M5FeatureSources, label: str) -> pd.DataFrame:
        key = id(sources)
        if key in transfer_cache_by_id:
            return transfer_cache_by_id[key].copy(deep=True)
        frame, _blocks, _m = build_policy_transfer_frame(sources, P3_ID, expected_columns=transfer_columns)
        frame = frame.reset_index(drop=True)
        if tuple(frame.shape) != (len(dev_ids), len(transfer_columns)):
            raise M28ContextError(f"P3 transfer shape mismatch: {label}")
        if frame.to_numpy(dtype=float).shape != (len(dev_ids), len(transfer_columns)) or bool(np.isinf(frame.to_numpy(dtype=float)).any()):
            raise M28ContextError(f"P3 transfer values invalid: {label}")
        transfer_cache_by_id[key] = frame.copy(deep=True)
        return frame

    transfer_cache_by_id[id(clean_sources)] = clean_transfer_p3.copy(deep=True)
    # Clean.
    frames["clean"] = {
        "compact": clean_compact.copy(deep=True),
        "transfer_p3": clean_transfer_p3.copy(deep=True),
        "raw_main": clean_raw_main.copy(deep=True),
        "categorical": clean_categorical.copy(deep=True),
        "scenario_metadata": {"scenario_id": "clean", "outcomes_unchanged": True},
    }
    # Historical 36.
    for sid in HISTORICAL_36_SCENARIOS:
        compact = m24b.m23.m22.compact_frames[sid].reset_index(drop=True).copy(deep=True)
        raw_main = m24b.m23.m22.raw_main_frames[sid].reset_index(drop=True).copy(deep=True)
        if tuple(raw_main["USUBJID"].astype(str)) != tuple(dev_ids):
            raise M28ContextError(f"Raw main alignment mismatch: {sid}")
        if sid in M21_REPRESENTATION_STRESSES:
            stressed_sources, _m = _copy_dev_sources_with_blanked_main(clean_sources, STRESS_BLANK_COLUMNS[sid])
            transfer = _build_transfer_p3(stressed_sources, sid)
            categorical = m24b.m21.categorical_frame(sid).reset_index(drop=True).copy(deep=True)
        elif sid in TOXICITY_SPECIFIC_SCENARIOS:
            transfer = clean_transfer_p3.copy(deep=True)
            categorical = clean_categorical.copy(deep=True)
        else:
            if sid not in m24b.m21.stress_inputs:
                raise M28ContextError(f"Historical scenario source missing: {sid}")
            src = m24b.m21.stress_inputs[sid]["sources"]
            transfer = _build_transfer_p3(src, sid)
            categorical = m24b.m21.categorical_frame(sid).reset_index(drop=True).copy(deep=True)
        if list(transfer.columns) != transfer_columns:
            raise M28ContextError(f"P3 transfer columns mismatch: {sid}")
        if list(compact.columns) != compact_columns:
            raise M28ContextError(f"Compact columns mismatch: {sid}")
        frames[sid] = {
            "compact": compact, "transfer_p3": transfer, "raw_main": raw_main,
            "categorical": categorical, "scenario_metadata": dict(m24b.m23.m22.scenario_metadata.get(sid, {})),
        }
    # Heldout HO01-HO08.
    held = m24b.transform_frames["heldout"]
    for sid in HELDOUT_SHIFT_SCENARIOS:
        item = held[sid]
        src = item["sources"]
        raw_main = item["raw_main"].reset_index(drop=True).copy(deep=True)
        if tuple(raw_main["USUBJID"].astype(str)) != tuple(dev_ids):
            raise M28ContextError(f"HO raw_main alignment mismatch: {sid}")
        compact = item["compact_raw"].reset_index(drop=True).copy(deep=True)
        transfer = _build_transfer_p3(src, sid)
        ecog_table = src.supplementary_sources["ECOG"]
        categorical = build_categorical_field_frame(raw_main, dev_ids, ecog_table=ecog_table).reset_index(drop=True)
        if list(compact.columns) != compact_columns or list(transfer.columns) != transfer_columns:
            raise M28ContextError(f"HO feature columns mismatch: {sid}")
        frames[sid] = {
            "compact": compact, "transfer_p3": transfer, "raw_main": raw_main,
            "categorical": categorical, "scenario_metadata": dict(item.get("metadata", {})),
        }
    if set(frames) != set(STRESS_STATES):
        raise M28ContextError("Scenario frame set does not equal clean+44")
    for sid, item in frames.items():
        for key in ("compact", "transfer_p3"):
            _validate_frame_alignment(item[key], dev_ids, f"{sid}:{key}")
        raw = item["raw_main"]
        if len(raw) != len(dev_ids) or tuple(raw["USUBJID"].astype(str)) != tuple(dev_ids):
            raise M28ContextError(f"Raw main row alignment mismatch: {sid}")
        if bool(np.isinf(item["compact"].to_numpy(dtype=float)).any()) or bool(np.isinf(item["transfer_p3"].to_numpy(dtype=float)).any()):
            raise M28ContextError(f"Infinite feature value in scenario {sid}")

    feature_contract = _build_feature_contract(
        m24b, clean_compact, clean_transfer_p3, clean_categorical, clean_raw_main
    )
    elapsed = time.perf_counter() - t0
    return M28Context(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / data_root,
        m24b=m24b,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        fold_index=dict(m24b.fold_index),
        dev_target_lookup=dict(m24b.dev_target_lookup),
        dev_target_strata=strata,
        dev_target_events=events,
        dev_target_times=times,
        compact_columns=compact_columns,
        compact_blocks=compact_blocks,
        transfer_columns=transfer_columns,
        transfer_blocks_p3=transfer_blocks_p3,
        frames=frames,
        raw_main_clean=clean_raw_main,
        sources_clean=clean_sources,
        m8c_records=list(m24b.m8c_records),
        m8c_masks={k: np.asarray(v, dtype=bool) for k, v in m24b.m8c_masks.items()},
        m8c_meta=dict(m24b.m8c_meta),
        feature_contract=feature_contract,
        build_wall_seconds=float(elapsed),
    )
