"""M29 frozen context extending the accepted M28 context with treatment regimes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m28.context import M28Context, _frame_hash, build_m28_context

from .config import (
    CATEGORICAL_FAMILY_T, DIRECT_THERAPY_FEATURES, INCOMPLETE_REGIME,
    M29_PRIVATE_ARTIFACTS_ROOT, T02_REMOVED_TRANSFER, TREATMENT_INDICATORS,
    sha256_file, sha256_text,
)


class M29ContextError(RuntimeError):
    """Invalid frozen M29 context or treatment regime metadata."""


@dataclass
class M29Context:
    repo_root: Path
    data_root: Path
    m28: M28Context
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    dev_target_strata: list[str]
    dev_target_events: np.ndarray
    dev_target_times: np.ndarray
    compact_columns: list[str]
    compact_neutral_columns: list[str]
    compact_blocks: dict[str, str]
    transfer_columns: list[str]
    transfer_t01_columns: list[str]
    transfer_t02_columns: list[str]
    transfer_blocks_p3: dict[str, str]
    categorical_columns: list[str]
    categorical_t02_columns: list[str]
    regime_codes: list[str]
    regime_complete: np.ndarray
    clinical_strata: list[str]
    raw_main_clean: pd.DataFrame
    build_wall_seconds: float

    @property
    def frames(self) -> dict[str, dict[str, Any]]:
        return self.m28.frames

    @property
    def bundle(self) -> Any:
        return self.m28.bundle


def parse_regime_tuple(row: Mapping[str, Any]) -> tuple[str, tuple[str, ...] | None]:
    vals: list[str] = []
    for col in TREATMENT_INDICATORS:
        raw = row.get(col)
        if raw is None:
            return INCOMPLETE_REGIME, None
        try:
            if pd.isna(raw):
                return INCOMPLETE_REGIME, None
        except (TypeError, ValueError):
            pass
        text = str(raw).strip()
        if text in {"0", "1"}:
            vals.append(text)
            continue
        try:
            v = float(text)
        except ValueError:
            return INCOMPLETE_REGIME, None
        if not np.isfinite(v) or v not in (0.0, 1.0):
            return INCOMPLETE_REGIME, None
        vals.append(str(int(v)))
    return "".join(vals), tuple(vals)


def drop_treatment_columns(frame: pd.DataFrame, removed: Sequence[str], label: str) -> pd.DataFrame:
    removed_set = set(str(c) for c in removed)
    cols = [str(c) for c in frame.columns]
    missing = removed_set - set(cols)
    if missing:
        raise M29ContextError(f"{label} missing expected treatment columns: {sorted(missing)}")
    out = frame.loc[:, [c for c in cols if c not in removed_set]].copy(deep=True)
    if list(out.columns) != [c for c in cols if c not in removed_set] or len(out) != len(frame):
        raise M29ContextError(f"{label} treatment ablation column selection mismatch")
    return out.reset_index(drop=True)


def compact_neutral(frame: pd.DataFrame) -> pd.DataFrame:
    return drop_treatment_columns(frame, DIRECT_THERAPY_FEATURES, "compact neutral")


def transfer_t01(frame: pd.DataFrame) -> pd.DataFrame:
    return drop_treatment_columns(frame, DIRECT_THERAPY_FEATURES, "transfer T01")


def transfer_t02(frame: pd.DataFrame) -> pd.DataFrame:
    return drop_treatment_columns(frame, T02_REMOVED_TRANSFER, "transfer T02")


def categorical_t02(frame: pd.DataFrame) -> pd.DataFrame:
    return drop_treatment_columns(frame, CATEGORICAL_FAMILY_T, "categorical T02")


def _clinical_stratum(row: Mapping[str, Any]) -> str:
    men = row.get("menopausal_status")
    meta = row.get("metastatic_indicator")
    ecog = row.get("ecog_baseline")
    def clean_text(x: Any) -> str:
        if x is None:
            return "missing"
        try:
            if pd.isna(x):
                return "missing"
        except (TypeError, ValueError):
            pass
        t = str(x).strip()
        return "missing" if t == "" or t.lower() in {"nan", "none"} else t
    men_s = clean_text(men)
    meta_s = clean_text(meta)
    try:
        ef = float(ecog)
        if not np.isfinite(ef):
            ecog_s = "unavailable"
        elif ef <= 1.0:
            ecog_s = "0_1"
        else:
            ecog_s = "2_plus"
    except (TypeError, ValueError):
        ecog_s = "unavailable"
    return f"men={men_s}|meta={meta_s}|ecog={ecog_s}"


def build_m29_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M29Context:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    m28 = build_m28_context(repo_root=root, data_root=data_root)
    dev_ids = list(m28.dev_ids)
    raw = m28.raw_main_clean.reset_index(drop=True).copy(deep=True)
    if tuple(raw["USUBJID"].astype(str)) != tuple(dev_ids):
        raise M29ContextError("M29 raw main alignment mismatch")
    missing_cols = [c for c in ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5") if c not in raw.columns]
    if missing_cols:
        raise M29ContextError(f"M29 raw main missing therapy columns: {missing_cols}")
    codes = []
    complete = []
    for _, row in raw.iterrows():
        code, tup = parse_regime_tuple(row)
        codes.append(code)
        complete.append(tup is not None)
    complete_arr = np.asarray(complete, dtype=bool)
    if len(codes) != len(dev_ids):
        raise M29ContextError("M29 regime row length mismatch")
    compact_cols = list(m28.compact_columns)
    compact_neutral = [c for c in compact_cols if c not in set(DIRECT_THERAPY_FEATURES)]
    transfer_cols = list(m28.transfer_columns)
    transfer_t01_cols = [c for c in transfer_cols if c not in set(DIRECT_THERAPY_FEATURES)]
    transfer_t02_cols = [c for c in transfer_cols if c not in set(T02_REMOVED_TRANSFER)]
    categorical_cols = list(m28.frames["clean"]["categorical"].columns)
    categorical_t02_cols = [c for c in categorical_cols if c not in set(CATEGORICAL_FAMILY_T)]
    if len(compact_neutral) != 26 or len(transfer_t01_cols) != 142 or len(transfer_t02_cols) != 141 or len(categorical_t02_cols) != 15:
        raise M29ContextError(
            f"Unexpected M29 neutral feature counts: compact={len(compact_neutral)}, "
            f"transfer_t01={len(transfer_t01_cols)}, transfer_t02={len(transfer_t02_cols)}, categorical_t02={len(categorical_t02_cols)}"
        )
    clean_compact = m28.frames["clean"]["compact"].reset_index(drop=True)
    strata = [_clinical_stratum(clean_compact.iloc[i]) for i in range(len(dev_ids))]
    elapsed = time.perf_counter() - t0
    return M29Context(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / data_root,
        m28=m28,
        dev_ids=dev_ids,
        confirm_ids=list(m28.confirm_ids),
        fold_index=dict(m28.fold_index),
        dev_target_lookup=dict(m28.dev_target_lookup),
        dev_target_strata=list(m28.dev_target_strata),
        dev_target_events=np.asarray(m28.dev_target_events, dtype=int).copy(),
        dev_target_times=np.asarray(m28.dev_target_times, dtype=float).copy(),
        compact_columns=compact_cols,
        compact_neutral_columns=compact_neutral,
        compact_blocks=dict(m28.compact_blocks),
        transfer_columns=transfer_cols,
        transfer_t01_columns=transfer_t01_cols,
        transfer_t02_columns=transfer_t02_cols,
        transfer_blocks_p3=dict(m28.transfer_blocks_p3),
        categorical_columns=categorical_cols,
        categorical_t02_columns=categorical_t02_cols,
        regime_codes=codes,
        regime_complete=complete_arr,
        clinical_strata=strata,
        raw_main_clean=raw,
        build_wall_seconds=float(elapsed),
    )


def slice_frame_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(all_ids)}
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise M29ContextError(f"Requested IDs absent from M29 frame: {len(missing)}")
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


def regime_by_id(context: M29Context) -> dict[str, str]:
    return {p: str(c) for p, c in zip(context.dev_ids, context.regime_codes)}
