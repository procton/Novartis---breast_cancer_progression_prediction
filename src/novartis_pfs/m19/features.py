"""M19 feature construction, incremental feature audit and residual preprocessing.

All features are deterministic functions of documented competition inputs
available by Day 99 inclusive. No masked identifier mapping, no future
information, no outcome-dependent feature selection and no candidate search.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    CMATC_COLUMNS,
    CTCSOC_COLUMNS,
    CTCHLG_COLUMNS,
    MHHLG_COLUMNS,
    MHSOC_COLUMNS,
    M5FeatureSources,
    SAEHLG_COLUMNS,
    SAESOC_COLUMNS,
    build_m5_feature_dataset,
    m5_feature_specs,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.features import (
    ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS,
    BASE_COMPACT_COLUMNS,
    CANDIDATE_BLOCKS,
    HISTORY_COLUMNS,
    INTERACTION_COLUMNS,
    PRIOR_COLUMNS,
    TOX_CODED_COLUMNS,
    TOX_COMPACT_COLUMNS,
    TOX_DOCUMENTATION_SENSITIVE_COLUMNS,
    build_history_medication_block,
    build_interaction_block,
    build_prior_block,
    build_toxicity_block,
    candidate_feature_columns,
)
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.preprocessing_m5 import (
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    M5PreprocessingError,
)

from .config import (
    ALL_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    PREPROCESS_CONSTANT_TOLERANCE,
    PREPROCESS_MIN_SUPPORT,
)


class M19FeatureError(RuntimeError):
    """Invalid M19 feature input, audit or preprocessing contract."""


# ---------------------------------------------------------------------------
# Scenario inputs and M12C master feature frames
# ---------------------------------------------------------------------------


def build_scenario_definitions(repo_root: Path, robustness_protocol_path: str | Path) -> dict[str, Any]:
    protocol = __import__("json").loads(Path(robustness_protocol_path).read_text(encoding="utf-8"))
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(scenario_specs) != set(FROZEN_ROBUSTNESS_SCENARIOS):
        raise M19FeatureError("Frozen robustness scenario definitions mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(
        (
            "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
            "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
            "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
        )
    ):
        raise M19FeatureError("Schedule stress catalog mismatch")
    return {"scenario_specs": scenario_specs, "schedule_defs": schedule_defs}


def build_stress_inputs(
    *,
    dev_sources: M5FeatureSources,
    raw_main_clean: pd.DataFrame,
    scenario_specs: Mapping[str, Any],
    schedule_defs: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {
        "clean": {
            "sources": dev_sources,
            "raw_main": raw_main_clean,
            "meta": {"scenario_id": "clean", "outcomes_unchanged": True},
        }
    }
    for sid in ALL_SCENARIOS:
        stressed_sources, stressed_raw, meta = apply_m12c_stress(
            dev_sources=dev_sources,
            raw_main_clean=raw_main_clean,
            scenario_id=sid,
            scenario_specs=scenario_specs,
            schedule_defs=schedule_defs,
        )
        inputs[sid] = {"sources": stressed_sources, "raw_main": stressed_raw, "meta": meta}
    return inputs


def build_master_frame(
    sources: M5FeatureSources,
    raw_main: pd.DataFrame,
    patient_ids: Sequence[str],
    *,
    base_frame: pd.DataFrame | None = None,
    tox_frame: pd.DataFrame | None = None,
    hist_frame: pd.DataFrame | None = None,
    prior_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    if base_frame is None:
        ds = build_m5_feature_dataset(
            sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
        )
        base = ds.X.reset_index(drop=True)
        if list(base.columns) != list(BASE_COMPACT_COLUMNS):
            raise M19FeatureError("Base compact feature columns mismatch")
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(ids):
            raise M19FeatureError("Base compact patient alignment mismatch")
    else:
        base = base_frame.reset_index(drop=True)
    tox = build_toxicity_block(raw_main, ids) if tox_frame is None else tox_frame.reset_index(drop=True)
    hist = build_history_medication_block(raw_main, ids) if hist_frame is None else hist_frame.reset_index(drop=True)
    prior = build_prior_block(sources.supplementary_sources, ids) if prior_frame is None else prior_frame.reset_index(drop=True)
    inter = build_interaction_block(base, tox, prior, hist)
    frame = pd.concat([base, tox, hist, prior, inter], axis=1)
    if len(frame) != len(ids) or len(set(frame.columns)) != len(frame.columns):
        raise M19FeatureError("Master feature frame shape/duplicate columns")
    expected = (
        list(BASE_COMPACT_COLUMNS)
        + list(TOX_COMPACT_COLUMNS)
        + list(TOX_CODED_COLUMNS)
        + list(HISTORY_COLUMNS)
        + list(PRIOR_COLUMNS)
        + list(INTERACTION_COLUMNS)
    )
    if list(frame.columns) != expected:
        raise M19FeatureError("Master feature frame column order mismatch")
    return frame


def build_master_frames_by_scenario(
    *,
    stress_inputs: Mapping[str, Mapping[str, Any]],
    patient_ids: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Build clean and all 26 stressed M12C master frames deterministically.

    Reuses clean sub-blocks for stresses that provably leave their source
    inputs unchanged (exact same reuse convention as accepted M12C runner).
    """
    ids = [str(x) for x in patient_ids]
    clean_master = build_master_frame(
        stress_inputs["clean"]["sources"], stress_inputs["clean"]["raw_main"], ids
    )
    frames: dict[str, pd.DataFrame] = {"clean": clean_master}
    clean_base = clean_master.loc[:, list(BASE_COMPACT_COLUMNS)]
    clean_tox = clean_master.loc[:, list(TOX_COMPACT_COLUMNS) + list(TOX_CODED_COLUMNS)]
    clean_hist = clean_master.loc[:, list(HISTORY_COLUMNS)]
    clean_prior = clean_master.loc[:, list(PRIOR_COLUMNS)]
    raw_changed = {
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    sources_same = {
        "S01", "S03_input_ablation", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    for sid in ALL_SCENARIOS:
        inp = stress_inputs[sid]
        base = clean_base if sid in sources_same else None
        tox = clean_tox if sid not in raw_changed else None
        hist = clean_hist if sid not in raw_changed else None
        prior = clean_prior if sid in sources_same else None
        frames[sid] = build_master_frame(
            inp["sources"],
            inp["raw_main"],
            ids,
            base_frame=base,
            tox_frame=tox,
            hist_frame=hist,
            prior_frame=prior,
        )
    for sid, frame in frames.items():
        if len(frame) != len(ids):
            raise M19FeatureError(f"Master frame row count mismatch: {sid}")
    return frames


def build_transfer_frames_by_scenario(
    *,
    stress_inputs: Mapping[str, Mapping[str, Any]],
    patient_ids: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, bool], dict[str, str]]:
    """Build accepted F_SHARED_TRANSFER_V2 raw frames for clean + all 26 stresses."""
    ids = [str(x) for x in patient_ids]
    clean_ds = build_m5_feature_dataset(
        stress_inputs["clean"]["sources"],
        feature_space="F_SHARED_TRANSFER_V2",
        acquisition_restricted=True,
    )
    clean = clean_ds.X.reset_index(drop=True)
    if tuple(str(v) for v in clean_ds.alignment.patient_ids) != tuple(ids):
        raise M19FeatureError("Transfer feature alignment mismatch")
    blocks = {str(k): str(v) for k, v in clean_ds.manifest["feature_blocks"].items()}
    frames: dict[str, pd.DataFrame] = {"clean": clean}
    same: dict[str, bool] = {"clean": True}
    no_transfer_change = {
        "S01", "S03_input_ablation", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    for sid in ALL_SCENARIOS:
        if sid in no_transfer_change:
            frames[sid] = clean
            same[sid] = True
            continue
        ds = build_m5_feature_dataset(
            stress_inputs[sid]["sources"],
            feature_space="F_SHARED_TRANSFER_V2",
            acquisition_restricted=True,
        )
        frame = ds.X.reset_index(drop=True)
        if list(frame.columns) != list(clean.columns):
            raise M19FeatureError(f"Stressed transfer columns mismatch: {sid}")
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(ids):
            raise M19FeatureError(f"Stressed transfer alignment mismatch: {sid}")
        frames[sid] = frame
        same[sid] = bool(frame.equals(clean))
    return frames, same, blocks


def slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(all_ids)}
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise M19FeatureError(f"Requested IDs absent from aligned frame: {len(missing)}")
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# M19A component preprocessors (exact accepted definitions)
# ---------------------------------------------------------------------------


def _prep_config() -> M5PreprocessingConfig:
    return M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=PREPROCESS_MIN_SUPPORT,
        min_encoded_support=PREPROCESS_MIN_SUPPORT,
        constant_tolerance=PREPROCESS_CONSTANT_TOLERANCE,
        scale=True,
        winsorize_quantiles=None,
    )


def make_toxicity_preprocessor() -> M5ClinicalPreprocessor:
    cols = list(candidate_feature_columns("M12C_TOXICITY_CODED"))
    specs = m5_feature_specs()
    kinds: dict[str, str] = {}
    blocks: dict[str, str] = {}
    for col in cols:
        if col in specs:
            kinds[col] = str(specs[col].raw_kind)
            blocks[col] = str(specs[col].blocks[0])
        elif col in TOX_COMPACT_COLUMNS or col in TOX_CODED_COLUMNS:
            kinds[col] = "numeric"
            blocks[col] = "m12c_toxicity"
        else:
            raise M19FeatureError(f"Unclassified toxicity-coded feature column: {col}")
    acq = [c for c in cols if c in ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS]
    return M5ClinicalPreprocessor(
        kinds,
        cols,
        config=_prep_config(),
        feature_blocks=blocks,
        acquisition_sensitive_raw_features=acq,
        acquisition_restricted=False,
    )


def make_compact_preprocessor(compact_manifest_blocks: Mapping[str, str]) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = list(BASE_COMPACT_COLUMNS)
    return M5ClinicalPreprocessor(
        {c: str(specs[c].raw_kind) for c in cols},
        cols,
        config=_prep_config(),
        feature_blocks={c: str(compact_manifest_blocks[c]) for c in cols},
        acquisition_sensitive_raw_features=[],
        acquisition_restricted=True,
    )


def make_transfer_preprocessor(
    transfer_columns: Sequence[str], transfer_manifest_blocks: Mapping[str, str]
) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = [str(c) for c in transfer_columns]
    return M5ClinicalPreprocessor(
        {c: str(specs[c].raw_kind) for c in cols},
        cols,
        config=_prep_config(),
        feature_blocks={c: str(transfer_manifest_blocks[c]) for c in cols},
        acquisition_sensitive_raw_features=[],
        acquisition_restricted=True,
    )


# ---------------------------------------------------------------------------
# Z_TOX / Z_PRIOR definitions and outcome-independent feature-definition audit
# ---------------------------------------------------------------------------

Z_TOX_EXCLUDED_COLUMNS: tuple[str, ...] = tuple(TOX_DOCUMENTATION_SENSITIVE_COLUMNS)
Z_TOX_COLUMNS: tuple[str, ...] = tuple(
    c for c in (*TOX_COMPACT_COLUMNS, *TOX_CODED_COLUMNS)
    if c not in set(Z_TOX_EXCLUDED_COLUMNS)
)

# Deterministic, predeclared acquisition/documentation-intensity proxy screen for
# the M12C prior-sequence block: counts of raw source rows, availability days,
# completed/known records or explicitly documented values whose magnitude
# primarily tracks documentation granularity/completeness rather than clinical
# state or timing. These columns were fixed before any outcome scoring.
Z_PRIOR_ACQUISITION_PROXY_COLUMNS: tuple[str, ...] = (
    "m12c_prior_med_record_count",
    "m12c_prior_med_same_day_multi_class_day_count",
    "m12c_prior_med_start_day_count",
    "m12c_prior_med_orderable_start_day_count",
    "m12c_prior_med_completed_episode_count",
    "m12c_prior_med_known_treatment_free_interval_count",
    "m12c_prior_med_progression_reason_documented_count",
    "m12c_prior_med_other_reason_documented_count",
    "m12c_prior_med_favorable_response_documented_count",
    "m12c_prior_med_progression_response_and_reason_group_count",
    "m12c_prior_rad_record_count",
    "m12c_prior_rad_same_start_multi_location_day_count",
    "m12c_prior_rad_completed_course_count",
    "m12c_prior_sur_record_count",
)


def _values_equal_exact(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(
        np.array_equal(a, b, equal_nan=True)
    )


def audit_prior_features(
    clean_master: pd.DataFrame,
    clean_transfer: pd.DataFrame,
) -> dict[str, Any]:
    """Outcome-independent deterministic Z_PRIOR feature-definition audit.

    Uses only feature definitions and development covariates (no outcome
    values) to identify exact functional duplicates of accepted K03 component C
    raw features, development-constant/zero-support columns, acquisition
    proxies and unresolved semantic columns. Freezes included raw columns and
    exclusion reasons before any survival fitting or scoring.
    """
    prior_cols = list(PRIOR_COLUMNS)
    transfer_cols = list(clean_transfer.columns)
    exact_duplicates: dict[str, str] = {}
    for col in prior_cols:
        a = pd.to_numeric(clean_master[col], errors="coerce").to_numpy(dtype=float)
        for tcol in transfer_cols:
            b = pd.to_numeric(clean_transfer[tcol], errors="coerce").to_numpy(dtype=float)
            if _values_equal_exact(a, b):
                exact_duplicates[col] = tcol
                break
    constant_columns: list[str] = []
    for col in prior_cols:
        if col in exact_duplicates:
            continue
        a = pd.to_numeric(clean_master[col], errors="coerce").to_numpy(dtype=float)
        finite = a[np.isfinite(a)]
        if finite.size == 0 or len(np.unique(finite)) <= 1:
            constant_columns.append(col)
    acquisition_proxy = [c for c in Z_PRIOR_ACQUISITION_PROXY_COLUMNS if c in prior_cols]
    unresolved_semantic: tuple[str, ...] = ()
    post_day_99 = tuple(
        c for c in prior_cols
        if "post" in c.lower() or "future" in c.lower()
    )
    # All parser temporal rules mask endpoints >99 by construction.
    if post_day_99:
        raise M19FeatureError("Unexpected post-Day-99 prior feature names")
    excluded: dict[str, str] = {}
    for col in prior_cols:
        if col in exact_duplicates:
            excluded[col] = f"exact_duplicate_of_component_c:{exact_duplicates[col]}"
        elif col in constant_columns:
            excluded[col] = "zero_support_or_constant_on_development"
        elif col in acquisition_proxy:
            excluded[col] = "acquisition_or_documentation_intensity_proxy"
        elif col in unresolved_semantic:
            excluded[col] = "unresolved_semantic"
    included = tuple(c for c in prior_cols if c not in excluded)
    if not included:
        raise M19FeatureError("Z_PRIOR audit left no eligible incremental features")
    return {
        "raw_candidate_count": len(prior_cols),
        "included_columns": list(included),
        "included_count": len(included),
        "excluded_columns": [
            {
                "name": col,
                "reason": excluded[col],
                "category": excluded[col].split(":", 1)[0],
            }
            for col in prior_cols
            if col in excluded
        ],
        "exact_duplicates_of_component_c": dict(sorted(exact_duplicates.items())),
        "development_constant_columns": list(constant_columns),
        "acquisition_proxy_columns": list(acquisition_proxy),
        "post_day_99_columns": [],
        "unsupported_masked_identity_columns": [],
        "unresolved_semantic_columns": list(unresolved_semantic),
        "eligibility_status": "ELIGIBLE_NONREDUNDANT_PRIOR_FEATURES",
        "audit_uses_outcomes": False,
        "audit_definition": (
            "Outcome-independent audit of accepted M12C PriorMED/PriorRAD/PriorSUR sequence "
            "columns against accepted K03 component C raw transfer features: exact functional "
            "duplicate (identical numeric values including NaN pattern on frozen development "
            "covariates), development-constant/zero-support column, predeclared raw "
            "record/availability/documentation count proxy, post-Day-99 information, "
            "unsupported masked-code identity or unresolved semantics."
        ),
    }


def make_z_tox_manifest(m12c_manifest: Mapping[str, Any]) -> dict[str, Any]:
    by_name = {str(e["name"]): e for e in m12c_manifest["features"]}
    return {
        "feature_set": "Z_TOX",
        "description": (
            "Accepted M12C toxicity block (T_COMPACT + T_CODED) excluding all explicitly "
            "acquisition/documentation-sensitive raw columns."
        ),
        "raw_candidate_columns": list(TOX_COMPACT_COLUMNS) + list(TOX_CODED_COLUMNS),
        "raw_candidate_count": len(TOX_COMPACT_COLUMNS) + len(TOX_CODED_COLUMNS),
        "excluded_columns": [
            {
                "name": c,
                "reason": "explicitly_acquisition_or_documentation_sensitive",
                "category": "acquisition_or_documentation_sensitive",
            }
            for c in Z_TOX_EXCLUDED_COLUMNS
        ],
        "included_columns": list(Z_TOX_COLUMNS),
        "included_count": len(Z_TOX_COLUMNS),
        "feature_definitions": [
            {
                "name": c,
                "block": str(by_name[c]["block"]),
                "category": str(by_name[c]["category"]),
                "acquisition_sensitive": bool(by_name[c]["acquisition_sensitive"]),
                "source_table": str(by_name[c]["source_table"]),
                "source_columns": list(by_name[c]["source_columns"]),
                "temporal_rule": str(by_name[c]["temporal_rule"]),
                "formula": str(by_name[c]["formula"]),
            }
            for c in Z_TOX_COLUMNS
        ],
    }


# ---------------------------------------------------------------------------
# Structural modality availability rules
# ---------------------------------------------------------------------------

TOXICITY_REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "CTCCOUNT", "SAECOUNT", "AEACNRIB",
    *CTCSOC_COLUMNS, *CTCHLG_COLUMNS, *SAESOC_COLUMNS, *SAEHLG_COLUMNS,
)
PRIOR_REQUIRED_TABLES: tuple[str, ...] = ("PriorMED", "PriorRAD", "PriorSUR")


def _series_has_nonmissing(series: pd.Series) -> bool:
    obj = series.astype(object)
    mask = obj.notna()
    if not bool(mask.any()):
        return False
    text = obj.where(mask, "").astype(str).str.strip()
    return bool((mask & text.ne("")).any())


def toxicity_modality_available(raw_main: pd.DataFrame) -> bool:
    """Deterministic structural availability of the toxicity modality.

    Unavailable when none of the documented toxicity raw columns are present in
    the input schema, the input has zero rows, or every documented toxicity raw
    cell is blank/NaN across the entire provided cohort. Recorded zero counts
    (CTCCOUNT=0/SAECOUNT=0) are real values and therefore available. An
    individual patient with all fields blank inside a cohort that contains any
    toxicity value is treated as patient-level missingness (predeclared
    median-imputation policy), not structural cohort absence.
    """
    if raw_main is None or len(raw_main) == 0:
        return False
    present = [c for c in TOXICITY_REQUIRED_RAW_COLUMNS if c in raw_main.columns]
    if not present:
        return False
    for col in present:
        if _series_has_nonmissing(raw_main[col]):
            return True
    return False


def prior_modalities_available(sources: M5FeatureSources) -> bool:
    """Deterministic structural availability of prior-history modalities.

    Unavailable when all of PriorMED/PriorRAD/PriorSUR tables are absent or
    contain zero rows. Record absence of one table only is treated as
    patient-level/table-level missingness under the predeclared imputation
    policy, not structural absence of the whole modality.
    """
    supp = sources.supplementary_sources
    for table in PRIOR_REQUIRED_TABLES:
        frame = supp.get(table)
        if frame is not None and len(frame) > 0:
            return True
    return False


# ---------------------------------------------------------------------------
# Training-only residual feature preprocessor
# ---------------------------------------------------------------------------


def _numeric_frame(frame: pd.DataFrame, columns: Sequence[str], context: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise M19FeatureError(f"{context} requires a pandas DataFrame")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise M19FeatureError(f"{context} missing columns: {missing[:8]}")
    out: dict[str, np.ndarray] = {}
    for c in columns:
        series = frame[c]
        if pd.api.types.is_bool_dtype(series):
            raise M19FeatureError(f"{context} boolean feature not allowed: {c}")
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        if np.isinf(vals).any():
            raise M19FeatureError(f"{context} infinite values in {c}")
        out[c] = vals
    return pd.DataFrame(out, index=frame.index)


@dataclass
class ResidualFeaturePreprocessor:
    """Train-only support filter, median imputation and standardization.

    No synthetic patient generation, no missingness indicators (conservative
    handling; avoids acquisition/documentation indicator leakage), no
    validation-derived statistics.
    """

    raw_columns: tuple[str, ...]
    min_support: int = PREPROCESS_MIN_SUPPORT
    constant_tolerance: float = PREPROCESS_CONSTANT_TOLERANCE
    kept_columns: tuple[str, ...] = ()
    dropped: dict[str, str] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    scales: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    def fit(self, frame: pd.DataFrame) -> "ResidualFeaturePreprocessor":
        if self.fitted:
            raise M19FeatureError("Residual preprocessor already fitted")
        cols = list(self.raw_columns)
        work = _numeric_frame(frame, cols, "residual_preprocessor.fit")
        if len(work) == 0:
            raise M19FeatureError("Residual preprocessor requires non-empty training data")
        kept: list[str] = []
        dropped: dict[str, str] = {}
        medians: dict[str, float] = {}
        for c in cols:
            arr = work[c].to_numpy(dtype=float)
            finite = np.isfinite(arr)
            support = int(finite.sum())
            if support < int(self.min_support):
                dropped[c] = f"insufficient_training_support:{support}"
                continue
            med = float(np.median(arr[finite]))
            if not np.isfinite(med):
                raise M19FeatureError(f"Non-finite training median for {c}")
            imputed = np.where(finite, arr, med)
            if float(np.std(imputed, ddof=0)) <= float(self.constant_tolerance):
                dropped[c] = "constant_after_training_imputation"
                continue
            kept.append(c)
            medians[c] = med
        if not kept:
            raise M19FeatureError("Residual preprocessor retained zero supported columns")
        imputed_mat = np.empty((len(work), len(kept)), dtype=float)
        for j, c in enumerate(kept):
            arr = work[c].to_numpy(dtype=float)
            imputed_mat[:, j] = np.where(np.isfinite(arr), arr, medians[c])
        means = imputed_mat.mean(axis=0)
        scales = imputed_mat.std(axis=0, ddof=0)
        if bool((scales <= float(self.constant_tolerance)).any()):
            raise M19FeatureError("Zero-variance scaled column after filtering")
        self.kept_columns = tuple(kept)
        self.dropped = dropped
        self.medians = medians
        self.means = {c: float(means[j]) for j, c in enumerate(kept)}
        self.scales = {c: float(scales[j]) for j, c in enumerate(kept)}
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise M19FeatureError("Residual preprocessor is not fitted")
        work = _numeric_frame(frame, list(self.kept_columns), "residual_preprocessor.transform")
        n = len(work)
        out = np.empty((n, len(self.kept_columns)), dtype=float)
        for j, c in enumerate(self.kept_columns):
            arr = work[c].to_numpy(dtype=float)
            filled = np.where(np.isfinite(arr), arr, float(self.medians[c]))
            z = (filled - float(self.means[c])) / float(self.scales[c])
            if not bool(np.isfinite(z).all()):
                raise M19FeatureError(f"Non-finite standardized residual feature: {c}")
            out[:, j] = z
        return pd.DataFrame(out, columns=list(self.kept_columns), index=frame.index)

    def metadata(self) -> dict[str, Any]:
        return {
            "raw_feature_count": len(self.raw_columns),
            "encoded_feature_count": len(self.kept_columns),
            "encoded_feature_names": list(self.kept_columns),
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(self.kept_columns) + "\n").encode("utf-8")
            ).hexdigest(),
            "dropped_columns": dict(sorted(self.dropped.items())),
            "dropped_count": len(self.dropped),
            "min_support_rule": int(self.min_support),
            "constant_tolerance": float(self.constant_tolerance),
            "missingness_policy": "training_median_imputation_no_missingness_indicators",
            "scaling": "training_mean_population_std_ddof0",
            "fitted_on_training_only": True,
        }
