"""M22 frozen development context, scenario frames and nested fold helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.m21.context import prepare_context as prepare_m21_context
from novartis_pfs.m21.config import ALL_SCENARIOS as M21_ALL_SCENARIOS, M21_CONFIG_PATH

from .config import (
    ALL_SCENARIOS,
    BASELINE_CONDITIONAL_COVARIATES,
    BASE_COMPACT_COLUMNS,
    M22_CONFIG_PATH,
    M22_STARTING_CHECKPOINT,
    REQUIRED_RAW_COLUMNS,
    SCENARIO_ORDER_ALL,
    THINNING_PREFIX,
    THINNING_SEED,
    TOXICITY_SPECIFIC_SCENARIOS,
    VIEW_COLUMNS,
    config_fingerprint,
    load_m22_config,
    sha256_file,
)
from .toxicity import _parse_nonnegative_numeric


class M22ContextError(RuntimeError):
    """Invalid M22 context, frozen split or scenario alignment."""


def _blank_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy(deep=True)
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise M22ContextError(f"Raw main missing stress columns: {missing[:8]}")
    for c in cols:
        out[c] = ""
    return out


def _thinning_raw_main(raw_main: pd.DataFrame, ids: list[str], seed: int, prefix: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = raw_main.copy(deep=True)
    out["USUBJID"] = out["USUBJID"].astype(str)
    out = out.set_index("USUBJID").loc[ids].reset_index()
    detail_cols = [c for g in VIEW_COLUMNS for c in VIEW_COLUMNS[g]]
    parsed = {}
    for c in detail_cols:
        parsed[c] = _parse_nonnegative_numeric(out[c], c, require_integer=True)
    total_pos = 0
    removed = 0
    per_view = {g: {"positive_entries": 0, "removed_entries": 0} for g in VIEW_COLUMNS}
    for g, cols in VIEW_COLUMNS.items():
        for c in cols:
            arr = parsed[c]
            for i, pid in enumerate(ids):
                v = arr[i]
                if np.isfinite(v) and v > 0.0:
                    total_pos += 1
                    per_view[g]["positive_entries"] += 1
                    digest = hashlib.sha256(f"{prefix}|seed={int(seed)}|{pid}|{c}".encode("utf-8")).digest()
                    if int.from_bytes(digest[:8], "big") % 2 == 0:
                        out.at[out.index[i], c] = ""
                        removed += 1
                        per_view[g]["removed_entries"] += 1
    meta = {
        "scenario_id": "T06_DETERMINISTIC_DETAIL_THINNING",
        "operator": "stable patient-field hash blanks observed positive detail cells; documented totals preserved; no fabricated values",
        "hash_rule": f"SHA-256('{prefix}|seed={int(seed)}|USUBJID|column') first 8 bytes big-endian even => blank entry",
        "seed": int(seed),
        "positive_detail_entries_total": int(total_pos),
        "removed_entries": int(removed),
        "retained_entries": int(total_pos - removed),
        "removed_fraction": float(removed / total_pos) if total_pos else 0.0,
        "per_view": per_view,
        "outcomes_unchanged": True,
        "patient_ids_used_only_inside_stress_operator": True,
    }
    return out, meta


def inner_folds_for_key(context: "M22Context", key: tuple[int, int]) -> list[dict[str, Any]]:
    for repeat in context.bundle.repeats:
        if int(repeat.repeat_seed) != int(key[0]):
            continue
        for fold in repeat.folds:
            if int(fold.outer_fold) == int(key[1]):
                out = []
                for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                    out.append({
                        "inner_fold": int(inner.inner_fold),
                        "train_ids": sorted(str(v) for v in inner.training_ids),
                        "val_ids": sorted(str(v) for v in inner.validation_ids),
                    })
                if len(out) != 3:
                    raise M22ContextError(f"Expected three accepted inner folds for {key}")
                return out
    raise M22ContextError(f"Outer fold missing from frozen M3 bundle: {key}")


@dataclass
class M22Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    base: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    raw_main_clean: pd.DataFrame
    compact_frames: dict[str, pd.DataFrame]
    compact_blocks: dict[str, str]
    raw_main_frames: dict[str, pd.DataFrame]
    scenario_metadata: dict[str, dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    bundle: Any
    contract: Any
    _raw_main_cache: dict[str, pd.DataFrame] = field(default_factory=dict)

    def compact_frame(self, sid: str) -> pd.DataFrame:
        if sid not in self.compact_frames:
            raise M22ContextError(f"Unknown compact frame scenario: {sid}")
        return self.compact_frames[sid]

    def raw_main_frame(self, sid: str) -> pd.DataFrame:
        if sid not in self.raw_main_frames:
            raise M22ContextError(f"Unknown raw_main scenario: {sid}")
        return self.raw_main_frames[sid]

    def baseline_covariates(self, sid: str) -> pd.DataFrame:
        frame = self.compact_frame(sid)
        return frame.loc[:, list(BASELINE_CONDITIONAL_COVARIATES)].reset_index(drop=True).copy()

    def subset_raw_main(self, sid: str, ids: list[str]) -> pd.DataFrame:
        frame = self.raw_main_frame(sid)
        work = frame.copy(deep=True)
        work["USUBJID"] = work["USUBJID"].astype(str)
        req = [str(v) for v in ids]
        if len(set(req)) != len(req) or not set(req).issubset(set(work["USUBJID"])):
            raise M22ContextError(f"raw_main subset ID mismatch for {sid}")
        return work.set_index("USUBJID").loc[req].reset_index()

    def subset_compact(self, sid: str, ids: list[str]) -> pd.DataFrame:
        frame = self.compact_frame(sid)
        ids_all = self.dev_ids
        idx = {p: i for i, p in enumerate(ids_all)}
        if len(frame) != len(ids_all):
            raise M22ContextError("compact frame row count mismatch")
        order = [idx[str(p)] for p in ids]
        return frame.iloc[order].reset_index(drop=True)

    def slice_raw(self, frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
        work = frame.copy(deep=True)
        work["USUBJID"] = work["USUBJID"].astype(str)
        req = [str(v) for v in ids]
        if len(set(req)) != len(req) or not set(req).issubset(set(work["USUBJID"])):
            raise M22ContextError("raw frame slice ID mismatch")
        return work.set_index("USUBJID").loc[req].reset_index()


def prepare_m22_context(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M22_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m22",
) -> M22Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m22_config(cfg_path)
    if config.get("starting_checkpoint") != M22_STARTING_CHECKPOINT:
        raise M22ContextError("M22 starting checkpoint mismatch")
    fingerprint = config_fingerprint(config_sha, M22_STARTING_CHECKPOINT)
    # Frozen M3 files/hashes are validated explicitly before loading historical M21 context.
    validation = config["validation"]
    for pkey, hkey in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / validation[pkey]
        if not p.is_file() or sha256_file(p) != validation[hkey]:
            raise M22ContextError(f"Frozen M3 file missing/hash mismatch: {validation[pkey]}")
    base = prepare_m21_context(
        repo_root=root,
        config_path=root / M21_CONFIG_PATH,
        data_root=Path(data_root),
        artifacts_root=Path(artifacts_root),
    )
    dev_ids = list(base.dev_ids)
    confirm_ids = list(base.confirm_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M22ContextError("Frozen 974/172 development/confirmation split mismatch")
    raw_clean = base.raw_main_clean.copy(deep=True)
    raw_clean["USUBJID"] = raw_clean["USUBJID"].astype(str)
    if tuple(raw_clean["USUBJID"]) != tuple(dev_ids):
        raise M22ContextError("Raw clean main-table development alignment mismatch")
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in raw_clean.columns]
    if missing_cols:
        raise M22ContextError(f"Raw schema missing required M22 toxicity fields: {missing_cols[:8]}")
    for absent in ("SAEHLG_13", "SAEHLG_22"):
        if absent in raw_clean.columns:
            raise M22ContextError(f"Unexpected raw schema absent slot present: {absent}")
    # Compact frames for 30 existing M21 scenarios + new 6 toxicity scenarios (base unaffected).
    compact_frames: dict[str, pd.DataFrame] = {"clean": base.compact_frames["clean"].reset_index(drop=True)}
    for sid in M21_ALL_SCENARIOS:
        if sid in base.compact_frames:
            compact_frames[sid] = base.compact_frames[sid].reset_index(drop=True)
        elif sid in base.m21_stress_compact_frames:
            compact_frames[sid] = base.m21_stress_compact_frames[sid].reset_index(drop=True)
        else:
            raise M22ContextError(f"Missing M21 compact frame for scenario: {sid}")
    for sid in TOXICITY_SPECIFIC_SCENARIOS:
        compact_frames[sid] = compact_frames["clean"]
    for sid, frame in compact_frames.items():
        if list(frame.columns) != list(BASE_COMPACT_COLUMNS):
            raise M22ContextError(f"Compact frame columns mismatch: {sid}")
        vals = frame.to_numpy(dtype=float)
        if len(frame) != len(dev_ids) or bool(np.isinf(vals).any()):
            raise M22ContextError(f"Compact frame finite/alignment failure: {sid}")
    compact_blocks = {str(k): str(v) for k, v in base.compact_blocks.items()}
    if set(compact_blocks) != set(BASE_COMPACT_COLUMNS):
        raise M22ContextError("Compact feature block map mismatch")
    # Raw main frames for clean + all 30 existing scenarios.
    raw_frames: dict[str, pd.DataFrame] = {"clean": raw_clean.copy(deep=True)}
    scenario_meta: dict[str, dict[str, Any]] = {"clean": {"scenario_id": "clean", "outcomes_unchanged": True}}
    for sid in M21_ALL_SCENARIOS:
        if sid in base.stress_inputs:
            raw = base.stress_inputs[sid]["raw_main"]
            raw_frames[sid] = raw.copy(deep=True)
            scenario_meta[sid] = dict(base.stress_inputs[sid]["meta"])
        elif sid in base.m21_stress_metadata:
            meta = dict(base.m21_stress_metadata[sid])
            cols = list(meta["blanked_source_columns"])
            raw_frames[sid] = _blank_columns(raw_clean, cols)
            scenario_meta[sid] = meta
        else:
            raise M22ContextError(f"Missing scenario raw input: {sid}")
    # New M22 toxicity-specific raw_main scenarios. T05 is fold-local (rare slots blanked
    # for validation using fold training support); placeholder equals clean for context only.
    ctc_detail = list(VIEW_COLUMNS["CTCSOC"]) + list(VIEW_COLUMNS["CTCHLG"])
    sae_detail = list(VIEW_COLUMNS["SAESOC"]) + list(VIEW_COLUMNS["SAEHLG"])
    hlg_detail = list(VIEW_COLUMNS["CTCHLG"]) + list(VIEW_COLUMNS["SAEHLG"])
    soc_detail = list(VIEW_COLUMNS["CTCSOC"]) + list(VIEW_COLUMNS["SAESOC"])
    new_specs = {
        "T01_CTC_DETAIL_ABSENT": ("blank all CTCSOC and CTCHLG detail fields; preserve CTCCOUNT and SAE family", ctc_detail),
        "T02_SAE_DETAIL_ABSENT": ("blank all SAESOC and existing SAEHLG detail fields; preserve SAECOUNT and CTC family", sae_detail),
        "T03_SOC_ONLY": ("blank CTCHLG and SAEHLG HLG views; preserve SOC views and documented totals", hlg_detail),
        "T04_HLG_ONLY": ("blank CTCSOC and SAESOC SOC views; preserve HLG views and documented totals", soc_detail),
    }
    for sid, (desc, cols) in new_specs.items():
        raw_frames[sid] = _blank_columns(raw_clean, cols)
        scenario_meta[sid] = {
            "scenario_id": sid,
            "operator": desc,
            "blanked_columns_count": len(cols),
            "outcomes_unchanged": True,
            "no_fabricated_values": True,
            "validation_only_representation_perturbation": True,
        }
    thinned_raw, thinning_meta = _thinning_raw_main(raw_clean, dev_ids, THINNING_SEED, THINNING_PREFIX)
    raw_frames["T06_DETERMINISTIC_DETAIL_THINNING"] = thinned_raw
    scenario_meta["T06_DETERMINISTIC_DETAIL_THINNING"] = thinning_meta
    raw_frames["T05_RARE_DETAIL_PRUNED"] = raw_clean.copy(deep=True)
    scenario_meta["T05_RARE_DETAIL_PRUNED"] = {
        "scenario_id": "T05_RARE_DETAIL_PRUNED",
        "operator": "fold-specific: blank validation raw detail slots whose clean outer-training positive-patient support < 10 in each view; preserve totals and supported categories",
        "training_derived_rare_status_only": True,
        "outcomes_unchanged": True,
        "no_fabricated_values": True,
        "validation_only_representation_perturbation": True,
    }
    for sid in SCENARIO_ORDER_ALL:
        if sid not in raw_frames or sid not in compact_frames:
            raise M22ContextError(f"Scenario frame missing: {sid}")
        raw = raw_frames[sid]
        if list(raw.columns) != list(raw_clean.columns) or len(raw) != len(dev_ids):
            raise M22ContextError(f"Raw scenario column/row mismatch: {sid}")
        if tuple(raw["USUBJID"].astype(str)) != tuple(dev_ids):
            raise M22ContextError(f"Raw scenario ID order mismatch: {sid}")
    return M22Context(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / data_root,
        artifacts_root=Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / Path(artifacts_root),
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        base=base,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        raw_main_clean=raw_clean,
        compact_frames=compact_frames,
        compact_blocks=compact_blocks,
        raw_main_frames=raw_frames,
        scenario_metadata=scenario_meta,
        dev_target_lookup=base.dev_target_lookup,
        fold_index=base.fold_index,
        bundle=base.bundle,
        contract=base.contract,
    )
