"""M12C outcome-independent feature-block stress operators.

All stresses operate by deterministic removal/blanking of existing documented raw
fields or existing records only. No measurement is moved, resampled, invented or
reconstructed, and outcomes/main targets/alignment are never changed. Stressed
validation features are scored with the clean-fitted preprocessor/model.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    CMATC_COLUMNS,
    CTCSOC_COLUMNS,
    CTCHLG_COLUMNS,
    MHHLG_COLUMNS,
    MHSOC_COLUMNS,
    SAEHLG_COLUMNS,
    SAESOC_COLUMNS,
    M5FeatureSources,
)
from novartis_pfs.features.m8c4_schedule import apply_schedule_stress
from novartis_pfs.m12c.config import (
    FROZEN_ROBUSTNESS_SCENARIOS,
    NEW_FEATURE_BLOCK_SCENARIOS,
)
from novartis_pfs.modeling.m7_augmentation import (
    apply_ecog_policy,
    empty_supplementary_tables,
    thin_m5_sources,
)
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS


class M12CStressError(RuntimeError):
    """Invalid stress scenario or integrity violation."""


def _copy_sources(
    sources: M5FeatureSources,
    *,
    supplementary_sources: Mapping[str, pd.DataFrame],
    legacy_supplementary_sources: Mapping[str, pd.DataFrame],
) -> M5FeatureSources:
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources={k: v.copy(deep=True) for k, v in supplementary_sources.items()},
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources={
            k: v.copy(deep=True) for k, v in legacy_supplementary_sources.items()
        },
    )


def _blank_main_columns(raw_main: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = raw_main.copy(deep=True)
    missing = [c for c in columns if c not in out.columns]
    if missing:
        raise M12CStressError(f"Stress columns missing from raw main: {missing[:8]}")
    for c in columns:
        out[c] = ""
    return out


def _deterministic_prior_degrade_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return selected rows keeping even 0-based canonical ordinals per patient."""
    if frame is None or len(frame) == 0:
        return frame.copy(deep=True), np.zeros(0, dtype=bool)
    if "USUBJID" not in frame.columns:
        raise M12CStressError("Prior table missing USUBJID")
    cols = list(frame.columns)
    text = frame[cols].astype(object).copy()
    for c in cols:
        text[c] = text[c].map(lambda v: "" if pd.isna(v) else str(v).strip())
    text["__pos__"] = np.arange(len(frame), dtype=int)
    # Sort lexicographically by all raw columns converted to string (row-order invariant).
    sort_cols = cols
    ordered = text.sort_values(sort_cols, kind="mergesort")
    keep_positions: list[int] = []
    for _, grp in ordered.groupby("USUBJID", sort=False, dropna=False):
        for ordinal, (_, row) in enumerate(grp.iterrows()):
            if ordinal % 2 == 0:
                keep_positions.append(int(row["__pos__"]))
    keep_positions = sorted(keep_positions)
    new = frame.iloc[keep_positions].reset_index(drop=True).copy(deep=True)
    return new, np.asarray(keep_positions, dtype=int)


def degrade_prior_sequence_sources(sources: M5FeatureSources) -> tuple[M5FeatureSources, dict[str, Any]]:
    if not isinstance(sources, M5FeatureSources):
        raise M12CStressError("degrade_prior_sequence_sources requires M5FeatureSources")
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
    meta: dict[str, Any] = {}
    for table in ("PriorMED", "PriorRAD", "PriorSUR"):
        if table not in supp:
            raise M12CStressError(f"Missing prior table {table}")
        original = supp[table]
        new_frame, kept_positions = _deterministic_prior_degrade_table(original)
        supp[table] = new_frame
        if table in legacy:
            leg = legacy[table]
            if len(leg) == len(original):
                legacy[table] = leg.iloc[kept_positions].reset_index(drop=True).copy(deep=True)
            else:
                legacy[table] = leg.iloc[0:0].copy(deep=True)
        meta[table] = {
            "rows_before": int(len(original)),
            "rows_after": int(len(new_frame)),
            "patients_before": int(original["USUBJID"].astype(str).nunique()) if len(original) else 0,
            "patients_after": int(new_frame["USUBJID"].astype(str).nunique()) if len(new_frame) else 0,
        }
    return _copy_sources(sources, supplementary_sources=supp, legacy_supplementary_sources=legacy), {
        "scenario_id": "M12C_S_PRIOR_SEQUENCE_DEGRADED",
        "operator": "canonical per-patient even-ordinal retention (50% deterministic record removal) in PriorMED/PriorRAD/PriorSUR; no modification/invention",
        "tables": meta,
        "outcomes_unchanged": True,
        "main_source_unchanged": True,
    }


def apply_m12c_stress(
    *,
    dev_sources: M5FeatureSources,
    raw_main_clean: pd.DataFrame,
    scenario_id: str,
    scenario_specs: Mapping[str, Mapping[str, Any]],
    schedule_defs: Mapping[str, Mapping[str, Any]],
) -> tuple[M5FeatureSources, pd.DataFrame, dict[str, Any]]:
    """Return (stressed_sources, stressed_raw_main, aggregate_metadata)."""

    if scenario_id in NEW_FEATURE_BLOCK_SCENARIOS:
        if scenario_id == "M12C_S_TOX_DETAIL_UNAVAILABLE":
            cols = list(CTCSOC_COLUMNS) + list(CTCHLG_COLUMNS) + list(SAESOC_COLUMNS) + list(SAEHLG_COLUMNS)
            raw = _blank_main_columns(raw_main_clean, cols)
            return dev_sources, raw, {
                "scenario_id": scenario_id,
                "operator": "blank all toxicity category-detail slots; totals CTCCOUNT/SAECOUNT/AEACNRIB unchanged",
                "blanked_columns_count": len(cols),
                "outcomes_unchanged": True,
                "no_fabricated_values": True,
            }
        if scenario_id == "M12C_S_TOXICITY_ABSENT":
            cols = ["CTCCOUNT", "SAECOUNT", "AEACNRIB", *CTCSOC_COLUMNS, *CTCHLG_COLUMNS, *SAESOC_COLUMNS, *SAEHLG_COLUMNS]
            raw = _blank_main_columns(raw_main_clean, list(cols))
            return dev_sources, raw, {
                "scenario_id": scenario_id,
                "operator": "blank complete toxicity block (totals, AEACNRIB, all toxicity detail slots)",
                "blanked_columns_count": len(cols),
                "outcomes_unchanged": True,
                "no_fabricated_values": True,
            }
        if scenario_id == "M12C_S_MH_DETAIL_ABSENT":
            cols = list(MHSOC_COLUMNS) + list(MHHLG_COLUMNS)
            raw = _blank_main_columns(raw_main_clean, cols)
            return dev_sources, raw, {
                "scenario_id": scenario_id,
                "operator": "blank MHSOC/MHHLG category-detail slots; MHCOUNT unchanged",
                "blanked_columns_count": len(cols),
                "outcomes_unchanged": True,
                "no_fabricated_values": True,
            }
        if scenario_id == "M12C_S_CM_DETAIL_ABSENT":
            cols = [f"CMATC_{i}" for i in range(1, 71) if i != 65 if f"CMATC_{i}" in raw_main_clean.columns]
            raw = _blank_main_columns(raw_main_clean, cols)
            return dev_sources, raw, {
                "scenario_id": scenario_id,
                "operator": "blank CMATC category-detail slots; CMCOUNT unchanged",
                "blanked_columns_count": len(cols),
                "outcomes_unchanged": True,
                "no_fabricated_values": True,
            }
        if scenario_id == "M12C_S_PRIOR_SEQUENCE_DEGRADED":
            stressed, meta = degrade_prior_sequence_sources(dev_sources)
            return stressed, raw_main_clean.copy(deep=True), meta
        if scenario_id == "M12C_S_PRIOR_MODALITIES_UNAVAILABLE":
            stressed = empty_supplementary_tables(
                dev_sources, ["PriorMED", "PriorRAD", "PriorSUR"], context="m12c:prior_modalities_unavailable"
            )
            return stressed, raw_main_clean.copy(deep=True), {
                "scenario_id": scenario_id,
                "operator": "PriorMED/PriorRAD/PriorSUR emptied (0 rows); no fabricated records",
                "outcomes_unchanged": True,
                "no_fabricated_values": True,
            }
        raise M12CStressError(f"Unknown new M12C stress: {scenario_id}")

    # Existing accepted frozen/schedule stresses.
    if scenario_id in ("S01", "S03_input_ablation", "S04"):
        return dev_sources, raw_main_clean.copy(deep=True), {
            "scenario_id": scenario_id,
            "operator": "accepted accepted-scenario semantics; features unaffected by QRS/PR/unsupported zero-support or acquisition-ablation inputs handled at encoded-matrix stage",
            "outcomes_unchanged": True,
        }
    if scenario_id in schedule_defs:
        stressed, meta = apply_schedule_stress(dev_sources, schedule_defs[scenario_id], context=f"m12c_schedule:{scenario_id}")
        return stressed, raw_main_clean.copy(deep=True), {"scenario_id": scenario_id, "operator": "accepted M8C4 schedule stress", "outcomes_unchanged": True, **meta}
    spec = dict(scenario_specs.get(scenario_id, {}))
    kind = str(spec.get("kind", ""))
    if kind == "s02_thin":
        stressed = thin_m5_sources(
            dev_sources, retention_percent=int(spec["retention_percent"]), seed=int(spec["seed"]), context=f"m12c_frozen:{scenario_id}"
        )
        return stressed, raw_main_clean.copy(deep=True), {"scenario_id": scenario_id, "operator": "accepted S02 deterministic thinning", "outcomes_unchanged": True}
    if kind == "s05_drop":
        stressed = empty_supplementary_tables(
            dev_sources, [str(t) for t in spec.get("dropped_tables", [])], context=f"m12c_frozen:{scenario_id}"
        )
        return stressed, raw_main_clean.copy(deep=True), {"scenario_id": scenario_id, "operator": "accepted S05 table absence", "outcomes_unchanged": True}
    if kind == "ecog":
        stressed = apply_ecog_policy(dev_sources, mode=str(spec["mode"]), context=f"m12c_frozen:{scenario_id}")
        return stressed, raw_main_clean.copy(deep=True), {"scenario_id": scenario_id, "operator": "accepted ECOG scenario", "outcomes_unchanged": True}
    raise M12CStressError(f"Unsupported or unknown stress scenario: {scenario_id}")
