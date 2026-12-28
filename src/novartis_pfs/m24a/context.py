"""M24A development-only context: ECG features, scenarios and verified M23/M21 references."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from novartis_pfs.m21.config import load_m21_config, ALL_SCENARIOS as M21_ALL_SCENARIOS
from novartis_pfs.m21_1.config import load_m21_1_config
from novartis_pfs.m23.config import ALL_SCENARIOS as M23_ALL_SCENARIOS, FROZEN_ROBUSTNESS_SCENARIOS, M12C_FEATURE_BLOCK_SCENARIOS, FROZEN_SCHEDULE_SCENARIOS, M21_REPRESENTATION_STRESSES, TOXICITY_SPECIFIC_SCENARIOS
from novartis_pfs.m23.context import prepare_m23_context
from novartis_pfs.m23_1.context import load_m23_checkpoints
from novartis_pfs.features.m5_factory import M5_SUPPLEMENTARY_COLUMNS

from .ecg import (
    M24AECGError,
    load_raw_ecg_dev,
    build_ecg_block,
    qrs_pr_measure_defs,
    control_measure_defs,
    PREFERRED_CONTROL_SOURCES,
    FALLBACK_CONTROL_SOURCES,
    thin_raw_ecg,
    _validate_day,
)

NEW_ECG_STRESSES = ("E01_QRS_UNAVAILABLE", "E02_PR_UNAVAILABLE", "E03_QRS_PR_UNAVAILABLE", "E04_QRS_PR_BASELINE_ONLY", "E05_QRS_PR_FOLLOWUP_ONLY", "E06_ALL_ECG_UNAVAILABLE")
ALL_M24A_SCENARIOS = tuple(M23_ALL_SCENARIOS) + NEW_ECG_STRESSES
ALL_M24A_SCENARIO_ORDER = ("clean",) + ALL_M24A_SCENARIOS


class M24AContextError(RuntimeError):
    """Invalid M24A context/reference state."""


def _empty_like(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.iloc[0:0].copy().reset_index(drop=True)


def _filter_days(raw: pd.DataFrame, *, min_day: float | None = None, max_day: float | None = None, min_exclusive: bool = False) -> pd.DataFrame:
    if len(raw) == 0:
        return raw.copy()
    work = raw.copy(deep=True)
    day = _validate_day(work["ECGDAY"])
    keep = np.ones(len(work), dtype=bool)
    if min_day is not None:
        keep &= (day > float(min_day)) if min_exclusive else (day >= float(min_day))
    if max_day is not None:
        keep &= day <= float(max_day)
    return work.loc[keep].reset_index(drop=True).copy()


@dataclass
class M24AContext:
    repo_root: Path
    data_root: Path
    m23: Any
    m21: Any
    m23_config: dict[str, Any]
    m21_config: dict[str, Any]
    m21_1_config: dict[str, Any]
    m23_checkpoints: dict[tuple[int, int], dict[str, Any]]
    m21_1_checkpoint_root: Path
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    raw_ecg_dev: pd.DataFrame
    qrspr_features: dict[str, pd.DataFrame]
    control_preferred_features: dict[str, pd.DataFrame]
    control_fallback_features: dict[str, pd.DataFrame]
    scenario_feature_diagnostics: dict[str, Any]

    @property
    def bundle(self) -> Any:
        return self.m23.bundle

    @property
    def dev_sources(self) -> Any:
        return self.m21.dev_sources

    def transfer_raw_clean(self) -> pd.DataFrame:
        return self.m21.transfer_frames["clean"]

    def raw_ecg_for_scenario(self, sid: str) -> pd.DataFrame:
        return _raw_ecg_for_scenario(self, sid)


def _raw_ecg_for_scenario(context: M24AContext, sid: str) -> pd.DataFrame:
    raw = context.raw_ecg_dev
    if sid == "clean" or sid in TOXICITY_SPECIFIC_SCENARIOS or sid in NEW_ECG_STRESSES:
        if sid == "E06_ALL_ECG_UNAVAILABLE":
            return _empty_like(raw)
        return raw.copy()
    m21 = context.m21
    if sid in M21_REPRESENTATION_STRESSES or sid not in m21.stress_inputs:
        return raw.copy()
    clean_m5 = m21.dev_sources.supplementary_sources["ECG"]
    stress = m21.stress_inputs[sid]["sources"].supplementary_sources["ECG"]
    if len(stress) == 0:
        return _empty_like(raw)
    if stress.equals(clean_m5):
        return raw.copy()
    if sid in ("S02_75pct", "S02_50pct"):
        spec = m21.scenario_defs["scenario_specs"][sid]
        selected = thin_raw_ecg(raw, int(spec["retention_percent"]), int(spec["seed"]))
        if len(selected) != len(stress):
            raise M24AContextError(f"Thinned raw ECG row count mismatch for {sid}: {len(selected)} vs {len(stress)}")
        return selected
    raise M24AContextError(f"Unsupported ECG table modification for scenario {sid}: rows stress={len(stress)} clean={len(clean_m5)}")


def prepare_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M24AContext:
    root = Path(repo_root).resolve()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    m23 = prepare_m23_context(repo_root=root, data_root=data, artifacts_root=Path("artifacts/m23"))
    m21 = m23.m22.base
    m21_config, _ = load_m21_config(root / "configs/m21_anonymous_phenotype_learning.json")
    m21_1_config, _ = load_m21_1_config(root / "configs/m21_1_regularization_decomposition.json")
    dev_ids = list(m23.dev_ids)
    checkpoints = load_m23_checkpoints(root, expected_config_sha=m23.config_sha, expected_fingerprint=m23.fingerprint, fold_index=m23.fold_index)
    raw_ecg = load_raw_ecg_dev(data, dev_ids)
    ctx = M24AContext(
        repo_root=root, data_root=data, m23=m23, m21=m21,
        m23_config=m23.config, m21_config=m21_config, m21_1_config=m21_1_config,
        m23_checkpoints=checkpoints,
        m21_1_checkpoint_root=root / m23.config["reference_contract"]["m21_1_checkpoint_root"],
        dev_ids=dev_ids, confirm_ids=list(m23.confirm_ids), fold_index=dict(m23.fold_index),
        dev_target_lookup=dict(m23.dev_target_lookup), raw_ecg_dev=raw_ecg,
        qrspr_features={}, control_preferred_features={}, control_fallback_features={},
        scenario_feature_diagnostics={},
    )
    qrspr: dict[str, pd.DataFrame] = {}
    ctrl_pref: dict[str, pd.DataFrame] = {}
    ctrl_fall: dict[str, pd.DataFrame] = {}
    diag: dict[str, Any] = {}
    clean_qrs, clean_q_diag = build_ecg_block(raw_ecg, dev_ids, qrs_pr_measure_defs())
    clean_pref, _ = build_ecg_block(raw_ecg, dev_ids, control_measure_defs(PREFERRED_CONTROL_SOURCES))
    clean_fall, _ = build_ecg_block(raw_ecg, dev_ids, control_measure_defs(FALLBACK_CONTROL_SOURCES))
    qrspr["clean"] = clean_qrs
    ctrl_pref["clean"] = clean_pref
    ctrl_fall["clean"] = clean_fall
    diag["clean"] = {"rows_raw_ecg_used": int(len(raw_ecg)), "qrs_pr_feature_diagnostics": clean_q_diag}
    for sid in M23_ALL_SCENARIOS:
        raw_s = _raw_ecg_for_scenario(ctx, sid)
        q, qdiag = build_ecg_block(raw_s, dev_ids, qrs_pr_measure_defs())
        p, _ = build_ecg_block(raw_s, dev_ids, control_measure_defs(PREFERRED_CONTROL_SOURCES))
        f, _ = build_ecg_block(raw_s, dev_ids, control_measure_defs(FALLBACK_CONTROL_SOURCES))
        qrspr[sid] = q; ctrl_pref[sid] = p; ctrl_fall[sid] = f
        diag[sid] = {"rows_raw_ecg_used": int(len(raw_s)), "source_scenario": sid}
    # New validation-only ECG stresses.
    # E01 QRS unavailable
    q = clean_qrs.copy(); q[["qrs_baseline_ms", "qrs_latest_ms", "qrs_change_ms"]] = np.nan
    qrspr["E01_QRS_UNAVAILABLE"] = q
    # E02 PR unavailable
    q = clean_qrs.copy(); q[["pr_baseline_ms", "pr_latest_ms", "pr_change_ms"]] = np.nan
    qrspr["E02_PR_UNAVAILABLE"] = q
    # E03 QRS+PR unavailable
    q = clean_qrs.copy(); q[["qrs_baseline_ms", "qrs_latest_ms", "qrs_change_ms", "pr_baseline_ms", "pr_latest_ms", "pr_change_ms"]] = np.nan
    qrspr["E03_QRS_PR_UNAVAILABLE"] = q
    # E04 QRS/PR baseline only (rows day<=0)
    raw_base = _filter_days(raw_ecg, max_day=0.0)
    q4, _ = build_ecg_block(raw_base, dev_ids, qrs_pr_measure_defs())
    qrspr["E04_QRS_PR_BASELINE_ONLY"] = q4
    # E05 QRS/PR follow-up only (rows day>0)
    raw_fu = _filter_days(raw_ecg, min_day=0.0, min_exclusive=True)
    q5, _ = build_ecg_block(raw_fu, dev_ids, qrs_pr_measure_defs())
    qrspr["E05_QRS_PR_FOLLOWUP_ONLY"] = q5
    # E06 all ECG modalities unavailable: new blocks all missing; base handled in fold via S05a.
    nan_q = clean_qrs.copy(); nan_q[:] = np.nan
    nan_p = clean_pref.copy(); nan_p[:] = np.nan
    nan_f = clean_fall.copy(); nan_f[:] = np.nan
    qrspr["E06_ALL_ECG_UNAVAILABLE"] = nan_q
    for sid in ("E01_QRS_UNAVAILABLE", "E02_PR_UNAVAILABLE", "E03_QRS_PR_UNAVAILABLE", "E04_QRS_PR_BASELINE_ONLY", "E05_QRS_PR_FOLLOWUP_ONLY"):
        # controls remain clean except E06
        ctrl_pref[sid] = clean_pref.copy(); ctrl_fall[sid] = clean_fall.copy()
        diag[sid] = {"new_validation_only_ecg_stress": True}
    ctrl_pref["E06_ALL_ECG_UNAVAILABLE"] = nan_p
    ctrl_fall["E06_ALL_ECG_UNAVAILABLE"] = nan_f
    diag["E06_ALL_ECG_UNAVAILABLE"] = {"new_validation_only_ecg_stress": True, "base_feature_scenario": "S05a_ecg_absent", "all_new_ecg_features_missing": True}
    ctx.qrspr_features = qrspr
    ctx.control_preferred_features = ctrl_pref
    ctx.control_fallback_features = ctrl_fall
    ctx.scenario_feature_diagnostics = diag
    return ctx
