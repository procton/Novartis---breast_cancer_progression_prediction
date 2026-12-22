"""Modular deterministic M5 feature factory.

Implements independently activatable feature blocks for:
- legacy M4 baseline/shared-core spaces (exact reuse for reference reproducibility),
- clinical baseline enhancements,
- ECOG, vital signs, QS1, QS2, shared ECG value extensions,
- prior antineoplastic treatment history (PriorMED/PriorRAD/PriorSUR),
- compact safety, medical-history and concomitant-medication summaries,
- explicit acquisition/availability proxies.

All transformations are fixed, deterministic and outcome-independent. Temporal
eligibility is Day <= 99 only. Patients without supplementary records are preserved.
Masked categories are never mapped or reconstructed. Every feature carries metadata
including source columns/table, temporal rule, missingness semantics, duplicate policy,
cross-domain applicability, acquisition-proxy classification and version.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.features.factory import (
    BASELINE_FEATURE_NAMES,
    BASELINE_SOURCE_COLUMNS,
    FEATURE_FACTORY_VERSION as M4_FEATURE_FACTORY_VERSION,
    LONGITUDINAL_COLUMNS,
    LONGITUDINAL_SPECS,
    SPACE_CLINICAL,
    SPACE_SHARED,
    FeatureFactoryError,
    FeatureSpec as M4FeatureSpec,
    FeatureSources as M4FeatureSources,
    _build_baseline_features,
    _build_longitudinal_features,
    _clean_strings,
    _patient_day_aggregate,
    _parse_categorical,
    _parse_numeric,
    build_feature_dataset as m4_build_feature_dataset,
    feature_manifest as m4_feature_manifest,
    feature_specs as m4_feature_specs,
    load_feature_sources as m4_load_feature_sources,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
)
from novartis_pfs.validation.isolation import assert_no_forbidden_feature_columns

M5_FEATURE_FACTORY_VERSION = "m5-features-v1"
M5_FEATURE_MANIFEST_VERSION = "m5-feature-manifest-v1"

# Blocks that are not blocked as acquisition proxies. Explicit acquisition-sensitive
# blocks are tagged separately and excluded from restricted transfer spaces.
BLOCK_CLINICAL_BASELINE = "clinical_baseline"
BLOCK_CLINICAL_ENHANCEMENTS = "clinical_enhancements"
BLOCK_ECOG = "ecog"
BLOCK_VITALS = "vitals"
BLOCK_QS1 = "qs1"
BLOCK_QS2 = "qs2"
BLOCK_ECG = "ecg"
BLOCK_PRIOR_MED = "prior_med"
BLOCK_PRIOR_RAD = "prior_rad"
BLOCK_PRIOR_SUR = "prior_sur"
BLOCK_SAFETY = "safety"
BLOCK_MEDICAL_HISTORY = "medical_history"
BLOCK_CONCOMITANT_MED = "concomitant_med"
BLOCK_ACQUISITION = "acquisition"
BLOCK_LEGACY_SHARED_LONGITUDINAL = "legacy_shared_longitudinal"

M5_BLOCKS = (
    BLOCK_CLINICAL_BASELINE,
    BLOCK_CLINICAL_ENHANCEMENTS,
    BLOCK_ECOG,
    BLOCK_VITALS,
    BLOCK_QS1,
    BLOCK_QS2,
    BLOCK_ECG,
    BLOCK_PRIOR_MED,
    BLOCK_PRIOR_RAD,
    BLOCK_PRIOR_SUR,
    BLOCK_SAFETY,
    BLOCK_MEDICAL_HISTORY,
    BLOCK_CONCOMITANT_MED,
    BLOCK_ACQUISITION,
)

ACQUISITION_SENSITIVE_BLOCKS = frozenset(
    {BLOCK_SAFETY, BLOCK_MEDICAL_HISTORY, BLOCK_CONCOMITANT_MED, BLOCK_ACQUISITION}
)
BASELINE_BLOCKS = frozenset({BLOCK_CLINICAL_BASELINE, BLOCK_CLINICAL_ENHANCEMENTS})

# Explicit acquisition-proxy/availability blocks. These features are tagged
# acquisition_sensitive=True and never enter restricted transfer spaces.
EXPLICIT_ACQUISITION_FEATURE_PREFIXES = ("acq_",)

# Supported main-table detail columns: excludes M2 zero-support columns and
# schema-absent slots. The list is fixed from the accepted M2 audit.
_SUPPORTED_CMATC_SLOTS = (1, 12, 17, 20, 21, 23, 26, 36, 37, 40, 57, 59, 62)
SAESOC_COLUMNS = tuple(f"SAESOC_{i}" for i in range(1, 18))
SAEHLG_COLUMNS = tuple(f"SAEHLG_{i}" for i in range(1, 42) if i not in {13, 22, 10, 29, 37})
CTCSOC_COLUMNS = tuple(f"CTCSOC_{i}" for i in range(1, 18))
CTCHLG_COLUMNS = tuple(f"CTCHLG_{i}" for i in range(1, 26))
MHSOC_COLUMNS = tuple(f"MHSOC_{i}" for i in range(1, 25))
MHHLG_COLUMNS = tuple(f"MHHLG_{i}" for i in range(1, 73))
CMATC_COLUMNS = tuple(f"CMATC_{i}" for i in _SUPPORTED_CMATC_SLOTS)

SAFETY_MH_CM_SOURCE_COLUMNS = (
    "SAECOUNT",
    *SAESOC_COLUMNS,
    *SAEHLG_COLUMNS,
    "CTCCOUNT",
    *CTCSOC_COLUMNS,
    *CTCHLG_COLUMNS,
    "MHCOUNT",
    *MHSOC_COLUMNS,
    *MHHLG_COLUMNS,
    "CMCOUNT",
    *CMATC_COLUMNS,
)

# Expected M2 zero-support list (validated in tests against reports/m2_feature_audit.csv).
_ALL_PRESENT_CMATC = [f"CMATC_{i}" for i in range(1, 71) if i != 65]
ZERO_SUPPORT_RAW_COLUMNS = tuple(
    sorted(
        {
            "THERAPY5",
            "SAEHLG_10",
            "SAEHLG_29",
            "SAEHLG_37",
            *[c for c in _ALL_PRESENT_CMATC if c not in set(CMATC_COLUMNS)],
        }
    )
)

PRIOR_MED_COLUMNS = (
    "USUBJID",
    "PTMEDNAM",
    "PTMEDSTARTDAY",
    "PTMEDENDDAY",
    "PTMEDSET",
    "PTMEDBRESP",
    "PTMEDREAS",
)
PRIOR_RAD_COLUMNS = (
    "USUBJID",
    "RADIOSTARTDAY",
    "RADIOENDDAY",
    "RADIOSET",
    "RADIOLOC",
)
PRIOR_SUR_COLUMNS = ("USUBJID", "SURGERYDAY", "SURGERYRESIDIS")

M5_SUPPLEMENTARY_COLUMNS: dict[str, tuple[str, ...]] = {
    **LONGITUDINAL_COLUMNS,
    "PriorMED": PRIOR_MED_COLUMNS,
    "PriorRAD": PRIOR_RAD_COLUMNS,
    "PriorSUR": PRIOR_SUR_COLUMNS,
}

M5_MAIN_COLUMNS = (
    "USUBJID",
    *BASELINE_SOURCE_COLUMNS,
    *SAFETY_MH_CM_SOURCE_COLUMNS,
)

M5_SPACES: dict[str, dict[str, Any]] = {
    "F_CLINICAL_BASELINE": {
        "blocks": [BLOCK_CLINICAL_BASELINE],
        "legacy_m4_space": SPACE_CLINICAL,
        "acquisition_restricted": True,
        "description": "Exact M4 legacy clinical baseline space (23 raw features).",
    },
    "F_SHARED_CORE_V1": {
        "blocks": [BLOCK_CLINICAL_BASELINE, BLOCK_LEGACY_SHARED_LONGITUDINAL],
        "legacy_m4_space": SPACE_SHARED,
        "acquisition_restricted": True,
        "description": "Exact M4 legacy shared-core space (68 raw features).",
    },
    "F_CLINICAL_V2": {
        "blocks": [BLOCK_CLINICAL_BASELINE, BLOCK_CLINICAL_ENHANCEMENTS],
        "acquisition_restricted": True,
        "description": "Clinical baseline plus compact clinically motivated enhancements.",
    },
    "F_LONGITUDINAL_VALUE_V2": {
        "blocks": [
            BLOCK_CLINICAL_BASELINE,
            BLOCK_CLINICAL_ENHANCEMENTS,
            BLOCK_ECOG,
            BLOCK_VITALS,
            BLOCK_QS1,
            BLOCK_QS2,
            BLOCK_ECG,
        ],
        "acquisition_restricted": True,
        "description": "Transfer-oriented clinical + value-focused longitudinal representation.",
    },
    "F_PRIOR_HISTORY_V1": {
        "blocks": [
            BLOCK_CLINICAL_BASELINE,
            BLOCK_CLINICAL_ENHANCEMENTS,
            BLOCK_PRIOR_MED,
            BLOCK_PRIOR_RAD,
            BLOCK_PRIOR_SUR,
        ],
        "acquisition_restricted": True,
        "description": "Clinical representation plus conflict-aware prior treatment summaries.",
    },
    "F_SAFETY_HISTORY_V1": {
        "blocks": [
            BLOCK_CLINICAL_BASELINE,
            BLOCK_CLINICAL_ENHANCEMENTS,
            BLOCK_SAFETY,
            BLOCK_MEDICAL_HISTORY,
            BLOCK_CONCOMITANT_MED,
        ],
        "acquisition_restricted": False,
        "description": "Explicit acquisition-sensitive compact safety/medical-history/concomitant-med summaries.",
    },
    "F_SHARED_TRANSFER_V2": {
        "blocks": [
            BLOCK_CLINICAL_BASELINE,
            BLOCK_CLINICAL_ENHANCEMENTS,
            BLOCK_ECOG,
            BLOCK_VITALS,
            BLOCK_QS1,
            BLOCK_QS2,
            BLOCK_ECG,
            BLOCK_PRIOR_MED,
            BLOCK_PRIOR_RAD,
            BLOCK_PRIOR_SUR,
        ],
        "acquisition_restricted": True,
        "description": "Recommended transfer-oriented space: clinical values, value-focused longitudinal and prior-history summaries; no explicit acquisition proxies.",
    },
    "F_ACQUISITION_EXTENDED_V1": {
        "blocks": [
            BLOCK_CLINICAL_BASELINE,
            BLOCK_CLINICAL_ENHANCEMENTS,
            BLOCK_ECOG,
            BLOCK_VITALS,
            BLOCK_QS1,
            BLOCK_QS2,
            BLOCK_ECG,
            BLOCK_PRIOR_MED,
            BLOCK_PRIOR_RAD,
            BLOCK_PRIOR_SUR,
            BLOCK_SAFETY,
            BLOCK_MEDICAL_HISTORY,
            BLOCK_CONCOMITANT_MED,
            BLOCK_ACQUISITION,
        ],
        "acquisition_restricted": False,
        "description": "Explicit acquisition-aware extended representation including availability and main-table safety/history proxies.",
    },
}


class M5FeatureFactoryError(ValueError):
    """Invalid M5 feature-factory input or contract violation."""


@dataclass(frozen=True)
class M5FeatureSpec:
    name: str
    feature_spaces: tuple[str, ...]
    blocks: tuple[str, ...]
    source_table: str
    source_columns: tuple[str, ...]
    raw_kind: str  # numeric | categorical
    units_semantics: str
    direction_semantics: str
    construction: str
    temporal_eligibility: str
    missingness_handling: str
    support_requirements: str
    duplicate_policy: str
    cross_domain_applicability: str
    acquisition_proxy_class: str  # none | partial_record_dependent | explicit_acquisition_proxy
    acquisition_sensitive: bool
    version: str = M5_FEATURE_FACTORY_VERSION


@dataclass(frozen=True)
class M5SharedFeatureSources:
    """Shared raw feature-source abstraction for labeled and unlabeled inputs.

    Contains only predictor source tables, patient alignment identifiers and study
    metadata. Survival targets are deliberately absent from this base so unlabeled
    inference input never requires or fabricates targets.
    """

    main_source: pd.DataFrame
    supplementary_sources: dict[str, pd.DataFrame]
    alignment: PatientAlignment
    metadata: StudyMetadata


@dataclass(frozen=True)
class M5FeatureSources(M5SharedFeatureSources):
    """Labeled training feature sources: shared raw inputs plus survival targets."""

    targets: SurvivalTargets
    m4_legacy_supplementary_sources: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class M5InferenceSources(M5SharedFeatureSources):
    """Unlabeled inference feature sources with no survival targets."""

    original_order_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class InferenceFeatureMatrix:
    """Unlabeled inference feature matrix kept separate from identifiers/metadata."""

    X: pd.DataFrame
    alignment: PatientAlignment
    metadata: StudyMetadata
    feature_space: str
    manifest: dict[str, Any]


def _validate_uid_series(series: pd.Series, context: str, *, unique: bool) -> None:
    values = series.astype(str)
    if bool((values.str.strip() == "").any()):
        raise M5FeatureFactoryError(f"{context}: empty USUBJID values")
    if unique and bool(values.duplicated().any()):
        raise M5FeatureFactoryError(f"{context}: duplicate USUBJID values")
    if not bool(values.str.fullmatch(r"[0-9a-f]{16}").all()):
        raise M5FeatureFactoryError(
            f"{context}: USUBJID values must be 16-character lowercase hex strings"
        )


def _select_columns(frame: pd.DataFrame, columns: Sequence[str], context: str) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise M5FeatureFactoryError(f"{context} missing required columns: {', '.join(missing)}")
    return frame.loc[:, list(columns)].copy(deep=True)


def _filter_table_by_ids(
    table: pd.DataFrame, allowed_ids: set[str], context: str
) -> pd.DataFrame:
    if table is None or len(table) == 0:
        return table.copy(deep=True)
    if "USUBJID" not in table.columns:
        raise M5FeatureFactoryError(f"{context} missing required USUBJID column")
    ids = table["USUBJID"].astype(str)
    return table.loc[ids.isin(allowed_ids)].copy(deep=True)


def load_m5_feature_sources(
    data_root: str | Path,
    *,
    include_ids: Iterable[str] | None = None,
) -> M5FeatureSources:
    """Load labeled training sources, optionally restricted to a patient subset.

    When include_ids is supplied (e.g. frozen development patients only), rows from
    outside the subset are excluded before targets, alignment, feature sources or
    supplementary tables are constructed. This keeps the confirmation partition out
    of production fitting and preprocessing.
    """

    root = Path(data_root)
    raw_main = load_table(root / "train.csv")
    _validate_uid_series(raw_main["USUBJID"], "train.csv", unique=True)
    allowed_ids: set[str] | None = None
    if include_ids is not None:
        keep = [str(pid) for pid in include_ids]
        if len(set(keep)) != len(keep):
            raise M5FeatureFactoryError("include_ids contains duplicate patient identifiers")
        allowed_ids = set(keep)
        present = set(raw_main["USUBJID"].astype(str))
        missing = allowed_ids - present
        if missing:
            raise M5FeatureFactoryError(
                f"include_ids requests {len(missing)} patients absent from train.csv"
            )
        raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(allowed_ids)].copy(deep=True)
        if len(raw_main) != len(allowed_ids):
            raise M5FeatureFactoryError("include_ids filter produced unexpected row count")
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    targets = SurvivalTargets.from_raw(raw_main)
    alignment = PatientAlignment(patient_ids=tuple(raw_main["USUBJID"].astype(str)))
    metadata = StudyMetadata(study_type=tuple(raw_main["STUDYTYPE"].astype(str).str.strip()))
    main_source = _select_columns(raw_main, M5_MAIN_COLUMNS, "train.csv")
    supplementary: dict[str, pd.DataFrame] = {}
    legacy_supplementary: dict[str, pd.DataFrame] = {}
    for table, columns in M5_SUPPLEMENTARY_COLUMNS.items():
        raw_table = load_table(root / "train" / f"{table}.csv")
        if len(raw_table) > 0:
            _validate_uid_series(raw_table["USUBJID"], f"train/{table}.csv", unique=False)
        if allowed_ids is not None:
            raw_table = _filter_table_by_ids(raw_table, allowed_ids, f"train/{table}.csv")
        selected = _select_columns(raw_table, columns, f"train/{table}.csv")
        supplementary[table] = selected
        if table in LONGITUDINAL_COLUMNS:
            legacy_supplementary[table] = _select_columns(
                raw_table, LONGITUDINAL_COLUMNS[table], f"train/{table}.csv"
            )
    return M5FeatureSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        targets=targets,
        alignment=alignment,
        metadata=metadata,
        m4_legacy_supplementary_sources=legacy_supplementary,
    )


def load_m5_inference_sources(
    data_root: str | Path,
    *,
    split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> M5InferenceSources:
    """Load unlabeled inference sources dynamically without constructing targets.

    Reads `<data_root>/<split>.csv` and `<data_root>/<split>/<table>.csv` for all
    required supplementary tables. No survival target columns are required or read;
    target-like extra columns are ignored. Empty/sparse supplementary tables are
    handled dynamically. Original row order is retained separately in
    original_order_ids while feature construction uses a deterministic ID-sorted
    main source; predictions can be emitted in the original input order.
    """

    root = Path(data_root)
    split_name = str(split)
    main_path = root / f"{split_name}.csv"
    if not main_path.is_file():
        raise FileNotFoundError(f"Inference main table not found: {main_path.name}")
    raw_main = load_table(main_path)
    _validate_uid_series(raw_main["USUBJID"], f"{split_name}.csv", unique=True)
    if "STUDYTYPE" not in raw_main.columns:
        raise M5FeatureFactoryError(f"{split_name}.csv missing required STUDYTYPE column")
    allowed_ids: set[str] | None = None
    if include_ids is not None:
        keep = [str(pid) for pid in include_ids]
        if len(set(keep)) != len(keep):
            raise M5FeatureFactoryError("include_ids contains duplicate patient identifiers")
        allowed_ids = set(keep)
        present = set(raw_main["USUBJID"].astype(str))
        missing = allowed_ids - present
        if missing:
            raise M5FeatureFactoryError(
                f"include_ids requests {len(missing)} patients absent from {split_name}.csv"
            )
        raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(allowed_ids)].copy(deep=True)
    original_order_ids = tuple(str(pid) for pid in raw_main["USUBJID"].tolist())
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    alignment = PatientAlignment(patient_ids=tuple(raw_main["USUBJID"].astype(str)))
    metadata = StudyMetadata(study_type=tuple(raw_main["STUDYTYPE"].astype(str).str.strip()))
    main_source = _select_columns(raw_main, M5_MAIN_COLUMNS, f"{split_name}.csv")
    allowed_for_supp = set(alignment.patient_ids)
    supplementary: dict[str, pd.DataFrame] = {}
    for table, columns in M5_SUPPLEMENTARY_COLUMNS.items():
        supp_path = root / split_name / f"{table}.csv"
        if not supp_path.is_file():
            raise FileNotFoundError(
                f"Inference supplementary table not found: {split_name}/{table}.csv"
            )
        raw_table = load_table(supp_path)
        if len(raw_table) > 0:
            _validate_uid_series(raw_table["USUBJID"], f"{split_name}/{table}.csv", unique=False)
            outside = set(raw_table["USUBJID"].astype(str)) - allowed_for_supp
            if outside:
                raise M5FeatureFactoryError(
                    f"{split_name}/{table}.csv contains {len(outside)} patients absent from {split_name}.csv"
                )
        supplementary[table] = _select_columns(
            raw_table, columns, f"{split_name}/{table}.csv"
        )
    return M5InferenceSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        alignment=alignment,
        metadata=metadata,
        original_order_ids=original_order_ids,
    )


def subset_m5_feature_sources(
    sources: M5FeatureSources, keep_ids: Iterable[str]
) -> M5FeatureSources:
    keep = [str(pid) for pid in keep_ids]
    keep_set = set(keep)
    available = list(sources.alignment.patient_ids)
    missing = keep_set - set(available)
    if missing:
        raise M5FeatureFactoryError(
            f"subset requested {len(missing)} patients not present in sources"
        )
    idx = np.asarray([i for i, pid in enumerate(available) if pid in keep_set], dtype=int)
    main = sources.main_source.iloc[idx].reset_index(drop=True).copy(deep=True)
    supp = {
        table: frame.loc[frame["USUBJID"].astype(str).isin(keep_set)]
        .sort_values(["USUBJID"], kind="mergesort")
        .reset_index(drop=True)
        .copy(deep=True)
        for table, frame in sources.supplementary_sources.items()
    }
    legacy_supp = {
        table: frame.loc[frame["USUBJID"].astype(str).isin(keep_set)]
        .sort_values(["USUBJID"], kind="mergesort")
        .reset_index(drop=True)
        .copy(deep=True)
        for table, frame in sources.m4_legacy_supplementary_sources.items()
    }
    return M5FeatureSources(
        main_source=main,
        supplementary_sources=supp,
        targets=sources.targets.take(idx),
        alignment=sources.alignment.take(idx),
        metadata=sources.metadata.take(idx),
        m4_legacy_supplementary_sources=legacy_supp,
    )


class _SpecCollector:
    def __init__(self) -> None:
        self._specs: dict[str, M5FeatureSpec] = {}

    def add(
        self,
        *,
        name: str,
        block: str,
        source_table: str,
        source_columns: Sequence[str],
        raw_kind: str,
        units_semantics: str,
        direction_semantics: str,
        construction: str,
        temporal_eligibility: str,
        missingness_handling: str,
        duplicate_policy: str,
        cross_domain_applicability: str = "transfer_oriented",
        acquisition_proxy_class: str = "none",
        acquisition_sensitive: bool = False,
        support_requirements: str = (
            "Fold-local training support >= min_raw_support; constant/single-value raw features dropped; "
            "encoded columns require >= min_encoded_support and non-duplicate linear independence."
        ),
    ) -> None:
        if name in self._specs:
            raise M5FeatureFactoryError(f"Duplicate M5 feature name: {name}")
        self._specs[name] = M5FeatureSpec(
            name=name,
            feature_spaces=(),
            blocks=(block,),
            source_table=source_table,
            source_columns=tuple(source_columns),
            raw_kind=raw_kind,
            units_semantics=units_semantics,
            direction_semantics=direction_semantics,
            construction=construction,
            temporal_eligibility=temporal_eligibility,
            missingness_handling=missingness_handling,
            support_requirements=support_requirements,
            duplicate_policy=duplicate_policy,
            cross_domain_applicability=cross_domain_applicability,
            acquisition_proxy_class=acquisition_proxy_class,
            acquisition_sensitive=acquisition_sensitive,
        )

    def get(self, name: str) -> M5FeatureSpec:
        return self._specs[name]

    def specs(self) -> dict[str, M5FeatureSpec]:
        return dict(self._specs)


# ---------------------------------------------------------------------------
# Temporal helpers
# ---------------------------------------------------------------------------

NO_FUTURE_RULE = (
    "Only raw feature days <=99 used; negative days represent prior history; "
    "no extrapolation, fabrication or endpoint imputation."
)
LONG_DUP_POLICY = (
    "M2 conflict-aware: continuous same patient-day values median; conflicting same-day "
    "ordinal/categorical values ambiguous/missing; never row-order selected; raw rows preserved."
)


def _day_series_map(
    table_df: pd.DataFrame,
    day_col: str,
    measurement_col: str,
    aggregation_kind: str,
    *,
    allowed_values: set[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    grouped = _patient_day_aggregate(
        table_df,
        day_col,
        measurement_col,
        aggregation_kind,
        allowed_values,
    )
    if grouped.empty:
        return {}
    grouped = grouped.sort_values(["USUBJID", "day"], kind="mergesort")
    out: dict[str, list[tuple[float, float]]] = {}
    for pid, sub in grouped.groupby("USUBJID", sort=False):
        out[str(pid)] = [
            (float(day), float(val))
            for day, val in zip(sub["day"].to_numpy(), sub["value"].to_numpy())
            if isinstance(val, (int, float, np.integer, np.floating)) and np.isfinite(float(val))
        ]
    return out


def _trajectory(
    patient_ids: Sequence[str], points_by_patient: Mapping[str, list[tuple[float, float]]]
) -> dict[str, pd.Series]:
    base: dict[str, float] = {}
    latest: dict[str, float] = {}
    followup: dict[str, float] = {}
    for pid in patient_ids:
        pts = points_by_patient.get(pid, [])
        if not pts:
            continue
        pts = sorted(pts, key=lambda item: item[0])
        base_recs = [(d, v) for d, v in pts if d <= 0.0]
        if base_recs:
            base[pid] = base_recs[-1][1]
        latest_recs = [(d, v) for d, v in pts if d <= 99.0]
        if latest_recs:
            latest[pid] = latest_recs[-1][1]
        fu_recs = [(d, v) for d, v in pts if 0.0 < d <= 99.0]
        if fu_recs:
            followup[pid] = fu_recs[-1][1]
    out_baseline = pd.Series([base.get(pid, np.nan) for pid in patient_ids], dtype=float)
    out_latest = pd.Series([latest.get(pid, np.nan) for pid in patient_ids], dtype=float)
    change_vals: list[float] = []
    for pid in patient_ids:
        if pid in base and pid in followup:
            change_vals.append(float(followup[pid]) - float(base[pid]))
        else:
            change_vals.append(np.nan)
    out_change = pd.Series(change_vals, dtype=float)
    return {"baseline": out_baseline, "latest": out_latest, "change": out_change}


def _summaries_from_points(
    patient_ids: Sequence[str],
    points_by_patient: Mapping[str, list[tuple[float, float]]],
) -> dict[str, pd.Series]:
    min_vals: list[float] = []
    max_vals: list[float] = []
    median_vals: list[float] = []
    slope_vals: list[float] = []
    for pid in patient_ids:
        pts = sorted(points_by_patient.get(pid, []), key=lambda item: item[0])
        values = [v for _, v in pts]
        if values:
            min_vals.append(float(min(values)))
            max_vals.append(float(max(values)))
            median_vals.append(float(np.median(values)))
        else:
            min_vals.extend([np.nan])
            max_vals.extend([np.nan])
            median_vals.extend([np.nan])
        if len(pts) >= 2 and pts[-1][0] > pts[0][0]:
            slope_vals.append(float(pts[-1][1] - pts[0][1]) / float(pts[-1][0] - pts[0][0]))
        else:
            slope_vals.append(np.nan)
    return {
        "min": pd.Series(min_vals, dtype=float),
        "max": pd.Series(max_vals, dtype=float),
        "median": pd.Series(median_vals, dtype=float),
        "slope": pd.Series(slope_vals, dtype=float),
    }


def _paired_day_map(
    left: Mapping[str, list[tuple[float, float]]],
    right: Mapping[str, list[tuple[float, float]]],
    operation: str,
) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for pid in set(left) & set(right):
        l_map = {day: val for day, val in left[pid]}
        r_map = {day: val for day, val in right[pid]}
        pts: list[tuple[float, float]] = []
        for day in sorted(set(l_map) & set(r_map)):
            lv, rv = l_map[day], r_map[day]
            if operation == "bmi":
                if rv > 0 and lv > 0:
                    pts.append((day, float(lv) / ((float(rv) / 100.0) ** 2)))
            elif operation == "pulse_pressure":
                pts.append((day, float(lv) - float(rv)))
            else:
                raise M5FeatureFactoryError(f"Unknown paired operation: {operation}")
        if pts:
            out[pid] = pts
    return out


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------


def _legacy_baseline_specs(specs: _SpecCollector) -> None:
    m4_manifest = m4_feature_manifest(SPACE_CLINICAL)
    for entry in m4_manifest["features"]:
        specs.add(
            name=str(entry["name"]),
            block=BLOCK_CLINICAL_BASELINE,
            source_table=str(entry["source_table"]),
            source_columns=[str(c) for c in entry["source_columns"]],
            raw_kind=str(entry["raw_kind"]),
            units_semantics=str(entry["units_semantics"]),
            direction_semantics=str(entry["direction_semantics"]),
            construction=str(entry["construction"]) + " (exact M4 legacy definition reused.)",
            temporal_eligibility=(
                f"{entry['temporal_rule']} Only days <=99; negative baseline/prior days allowed."
            ),
            missingness_handling=str(entry["missingness_semantics"]),
            duplicate_policy="Baseline static main-table field (one row per patient).",
            cross_domain_applicability="transfer_oriented",
            acquisition_proxy_class="none",
            acquisition_sensitive=False,
        )


def _legacy_longitudinal_specs(
    specs: _SpecCollector,
    allowed_blocks: set[str] | None = None,
) -> None:
    m4_manifest = m4_feature_manifest(SPACE_SHARED)
    baseline_names = set(BASELINE_FEATURE_NAMES)
    for entry in m4_manifest["features"]:
        name = str(entry["name"])
        if name in baseline_names:
            continue
        if name.startswith("ecog_"):
            block = BLOCK_ECOG
        elif name.startswith("qs1_"):
            block = BLOCK_QS1
        elif name.startswith("qs2_"):
            block = BLOCK_QS2
        elif name.startswith("vs_"):
            block = BLOCK_VITALS
        elif name.startswith("ecg_"):
            block = BLOCK_ECG
        else:
            raise M5FeatureFactoryError(f"Unexpected legacy longitudinal feature: {name}")
        if allowed_blocks is not None and block not in allowed_blocks:
            continue
        specs.add(
            name=name,
            block=block,
            source_table=str(entry["source_table"]),
            source_columns=[str(c) for c in entry["source_columns"]],
            raw_kind=str(entry["raw_kind"]),
            units_semantics=str(entry["units_semantics"]),
            direction_semantics=str(entry["direction_semantics"]),
            construction=str(entry["construction"]) + " (exact M4 legacy definition reused.)",
            temporal_eligibility=str(entry["temporal_rule"]) + " " + NO_FUTURE_RULE,
            missingness_handling=str(entry["missingness_semantics"]),
            duplicate_policy=LONG_DUP_POLICY,
            cross_domain_applicability="transfer_oriented",
            acquisition_proxy_class="none",
            acquisition_sensitive=False,
        )


def _add_ecog_m5_specs(specs: _SpecCollector) -> None:
    """Register new M5 ECOG summary/direction metadata (authoritative source)."""

    for suffix, meaning in (
        ("best", "minimum valid patient-day ECOG grade through Day 99 (lower/better)"),
        ("worst", "maximum valid patient-day ECOG grade through Day 99 (higher/worse)"),
    ):
        specs.add(
            name=f"ecog_{suffix}",
            block=BLOCK_ECOG,
            source_table="ECOG.csv",
            source_columns=["ECOGDAY", "ECOG"],
            raw_kind="numeric",
            units_semantics=f"ECOG grade 0-4 {meaning}",
            direction_semantics="higher ECOG worse; descriptive trajectory summary",
            construction=f"Across unambiguous patient-day ECOG grades <=99, take {suffix}.",
            temporal_eligibility="All valid patient-day grades <=99; no future data.",
            missingness_handling="NaN when no unambiguous ECOG grade; fold-local median imputation only.",
            duplicate_policy=LONG_DUP_POLICY,
        )
    for name, direction, comparison in (
        ("ecog_improved", "1 if valid follow-up change < 0 (ECOG grade decreased = improvement)", "negative change"),
        ("ecog_worsened", "1 if valid follow-up change > 0 (ECOG grade increased = deterioration)", "positive change"),
    ):
        specs.add(
            name=name,
            block=BLOCK_ECOG,
            source_table="ECOG.csv",
            source_columns=["ECOGDAY", "ECOG"],
            raw_kind="numeric",
            units_semantics="binary direction indicator for valid ECOG baseline-to-follow-up change",
            direction_semantics=direction,
            construction=f"Derived from valid change requiring baseline <=0 and follow-up >0; 1 for {comparison}, 0 for opposite/zero, NaN when change unavailable.",
            temporal_eligibility="Baseline <=0 and follow-up >0 through Day 99 on distinct days.",
            missingness_handling="NaN unless valid change exists; 0 is a genuine non-improved/non-worsened value for observed change.",
            duplicate_policy=LONG_DUP_POLICY,
        )


def _add_m5_block_specs(specs: _SpecCollector) -> None:
    """Register metadata for all new non-legacy M5 features."""

    # --- Clinical enhancements ---
    specs.add(
        name="metastatic_site_count",
        block=BLOCK_CLINICAL_ENHANCEMENTS,
        source_table="train.csv",
        source_columns=[f"METALOC{i}" for i in range(1, 7)],
        raw_kind="numeric",
        units_semantics="count of recorded masked metastatic-site indicator slots equal to 1 (0-6)",
        direction_semantics="more recorded metastatic-site indicators; no anatomical mapping inferred",
        construction="Sum of binary METALOC1-6; missing if any slot missing (no partial zero fill).",
        temporal_eligibility="Baseline static field available by Day 0/99.",
        missingness_handling="NaN if any constituent slot missing; fold-local median imputation only.",
        duplicate_policy="One row per patient.",
    )
    specs.add(
        name="stage_initial_baseline_gap",
        block=BLOCK_CLINICAL_ENHANCEMENTS,
        source_table="train.csv",
        source_columns=["STAGEBSL", "STAGEINIT"],
        raw_kind="numeric",
        units_semantics="ordinal AJCC stage units: STAGEBSL minus STAGEINIT",
        direction_semantics="positive = higher documented ordinal stage at baseline than initial staging",
        construction="STAGEBSL numeric ordinal minus STAGEINIT numeric ordinal; requires both observed.",
        temporal_eligibility="Baseline static staging fields.",
        missingness_handling="NaN if either stage missing; no code mapping inferred.",
        duplicate_policy="One row per patient.",
    )
    specs.add(
        name="therapy_class_count",
        block=BLOCK_CLINICAL_ENHANCEMENTS,
        source_table="train.csv",
        source_columns=["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"],
        raw_kind="numeric",
        units_semantics="count of supported baseline therapy-class indicators equal to 1 (0-4)",
        direction_semantics="more recorded supported therapy classes; no causal claim",
        construction="Sum of binary THERAPY1-4 (THERAPY5 zero-support excluded); NaN if any missing.",
        temporal_eligibility="Baseline static fields.",
        missingness_handling="NaN if any constituent missing; no blanket zero fill.",
        duplicate_policy="One row per patient.",
    )
    specs.add(
        name="age_group_x_metastatic",
        block=BLOCK_CLINICAL_ENHANCEMENTS,
        source_table="train.csv",
        source_columns=["AGEGROUP", "META"],
        raw_kind="numeric",
        units_semantics="product of AGEGROUP ordinal code and META binary indicator",
        direction_semantics="explicitly justified baseline age-group by metastatic-disease interaction; no causal claim",
        construction="AGEGROUP (1-5) multiplied by META (0/1); NaN if either missing.",
        temporal_eligibility="Baseline static fields.",
        missingness_handling="NaN if either factor missing; no arbitrary fill.",
        duplicate_policy="One row per patient.",
    )

    _add_ecog_m5_specs(specs)

    # --- Vitals new features ---
    for name, source_cols, units, direction in (
        (
            "vs_bmi_baseline",
            ["VSTESTDAY", "WEIGHT", "HEIGHT"],
            "BMI kg/m^2 at latest baseline patient-day with paired valid weight and height",
            "higher BMI; no monotone risk direction asserted",
        ),
        (
            "vs_bmi_latest",
            ["VSTESTDAY", "WEIGHT", "HEIGHT"],
            "BMI kg/m^2 at latest patient-day <=99 with paired valid weight and height",
            "higher BMI; no monotone risk direction asserted",
        ),
        (
            "vs_bmi_change",
            ["VSTESTDAY", "WEIGHT", "HEIGHT"],
            "latest follow-up (>0) BMI minus baseline (<=0) BMI (kg/m^2)",
            "positive = BMI increase",
        ),
        (
            "vs_pulse_pressure_baseline",
            ["VSTESTDAY", "SYSBP", "DIABP"],
            "pulse pressure mmHg (SYSBP - DIABP) at latest baseline paired patient-day",
            "higher pulse pressure; no monotone risk direction asserted",
        ),
        (
            "vs_pulse_pressure_latest",
            ["VSTESTDAY", "SYSBP", "DIABP"],
            "pulse pressure mmHg at latest paired patient-day <=99",
            "higher pulse pressure; no monotone risk direction asserted",
        ),
        (
            "vs_pulse_pressure_change",
            ["VSTESTDAY", "SYSBP", "DIABP"],
            "latest follow-up (>0) pulse pressure minus baseline (<=0) pulse pressure (mmHg)",
            "positive = pulse pressure increase",
        ),
    ):
        specs.add(
            name=name,
            block=BLOCK_VITALS,
            source_table="VS.csv",
            source_columns=source_cols,
            raw_kind="numeric",
            units_semantics=units,
            direction_semantics=direction,
            construction=(
                "Derived only on patient-days where both required measurements are finite and valid "
                "(height > 0 and weight > 0 for BMI; both SYSBP and DIABP finite for pulse pressure); "
                "baseline/latest/change follow the shared temporal rule."
            ),
            temporal_eligibility="Patient-day aggregates <=99; baseline <=0; follow-up change >0 requires both endpoints on distinct days.",
            missingness_handling="NaN unless paired valid same-day measurements exist at required endpoints; no fabrication or division by zero.",
            duplicate_policy=LONG_DUP_POLICY,
        )
    for name, base_name, units in (
        ("vs_hrtrate_rel_change_pct", "vs_hrtrate_change", "percent change in heart rate relative to baseline"),
        ("vs_diabp_rel_change_pct", "vs_diabp_change", "percent change in diastolic BP relative to baseline"),
        ("vs_sysbp_rel_change_pct", "vs_sysbp_change", "percent change in systolic BP relative to baseline"),
        ("vs_weight_rel_change_pct", "vs_weight_change", "percent change in weight relative to baseline"),
    ):
        meas = base_name.replace("vs_", "").replace("_change", "")
        specs.add(
            name=name,
            block=BLOCK_VITALS,
            source_table="VS.csv",
            source_columns=["VSTESTDAY", meas.upper() if meas != "hrtrate" else "HRTRATE"],
            raw_kind="numeric",
            units_semantics=f"{units} ((change / baseline) * 100)",
            direction_semantics="positive = increase relative to baseline value",
            construction="100 * valid absolute change / baseline; requires finite valid change and finite baseline > 0; no division by zero.",
            temporal_eligibility="Baseline <=0 and follow-up >0 through Day 99; distinct days.",
            missingness_handling="NaN when change unavailable or baseline <=0/non-finite.",
            duplicate_policy=LONG_DUP_POLICY,
        )
    for name, meas, units in (
        ("vs_hrtrate_slope_per_day", "HRTRATE", "heart rate slope bpm/day"),
        ("vs_diabp_slope_per_day", "DIABP", "diastolic BP slope mmHg/day"),
        ("vs_sysbp_slope_per_day", "SYSBP", "systolic BP slope mmHg/day"),
        ("vs_weight_slope_per_day", "WEIGHT", "weight slope kg/day"),
    ):
        specs.add(
            name=name,
            block=BLOCK_VITALS,
            source_table="VS.csv",
            source_columns=["VSTESTDAY", meas],
            raw_kind="numeric",
            units_semantics=f"endpoint time-normalized slope over valid patient-day aggregates ({units})",
            direction_semantics="positive = increase over observed time; no causal claim",
            construction="(latest valid <=99 patient-day value - earliest valid patient-day value) / (latest day - earliest day); requires at least two distinct valid patient-days with day span > 0; never extrapolated.",
            temporal_eligibility="At least two distinct valid patient-days <=99.",
            missingness_handling="NaN with fewer than two distinct valid days or zero day span.",
            duplicate_policy=LONG_DUP_POLICY,
        )
    for name, meas, units in (
        ("vs_hrtrate_median", "HRTRATE", "median valid patient-day heart rate bpm through Day 99"),
        ("vs_diabp_median", "DIABP", "median valid patient-day diastolic BP mmHg through Day 99"),
        ("vs_sysbp_median", "SYSBP", "median valid patient-day systolic BP mmHg through Day 99"),
        ("vs_weight_median", "WEIGHT", "median valid patient-day weight kg through Day 99"),
    ):
        specs.add(
            name=name,
            block=BLOCK_VITALS,
            source_table="VS.csv",
            source_columns=["VSTESTDAY", meas],
            raw_kind="numeric",
            units_semantics=units,
            direction_semantics="robust within-patient trajectory location summary",
            construction="Median of valid patient-day aggregates (same-day continuous median) across days <=99.",
            temporal_eligibility="All valid patient-days <=99.",
            missingness_handling="NaN when no valid measurement; no fabricated baseline.",
            duplicate_policy=LONG_DUP_POLICY,
        )
    for name, meas, fn, units, direction in (
        ("vs_weight_min", "WEIGHT", "min", "minimum valid patient-day weight kg through Day 99", "lowest recorded weight; no clinical threshold asserted"),
        ("vs_weight_max", "WEIGHT", "max", "maximum valid patient-day weight kg through Day 99", "highest recorded weight; no clinical threshold asserted"),
    ):
        specs.add(
            name=name,
            block=BLOCK_VITALS,
            source_table="VS.csv",
            source_columns=["VSTESTDAY", meas],
            raw_kind="numeric",
            units_semantics=units,
            direction_semantics=direction,
            construction=f"{fn} over valid patient-day weight aggregates <=99.",
            temporal_eligibility="All valid patient-days <=99.",
            missingness_handling="NaN when no valid weight measurement.",
            duplicate_policy=LONG_DUP_POLICY,
        )

    # --- QoL new worst/best features ---
    qol_defs = [
        ("qs1", "QS1.csv", "QSDAY", "SCORE1", "qs1_global_health", "0-100 EORTC QLQ-C30 global health/QoL", "higher better", ["worst_min", "best_max"]),
        ("qs1", "QS1.csv", "QSDAY", "SCORE2", "qs1_function", "0-100 EORTC QLQ-C30 function", "higher better", ["worst_min", "best_max"]),
        ("qs1", "QS1.csv", "QSDAY", "SCORE3", "qs1_symptom_burden", "0-100 EORTC QLQ-C30 symptom burden", "higher worse", ["worst_max", "best_min"]),
        ("qs2", "QS2.csv", "QSDAY", "SCORE4", "qs2_symptoms", "0-100 EORTC QLQ-BR23 symptoms", "higher worse", ["worst_max", "best_min"]),
        ("qs2", "QS2.csv", "QSDAY", "SCORE5", "qs2_function", "0-100 EORTC QLQ-BR23 function", "higher better", ["worst_min", "best_max"]),
    ]
    for block_prefix, table, day_col, score_col, prefix, units, direction, suffix_defs in qol_defs:
        block = BLOCK_QS1 if block_prefix == "qs1" else BLOCK_QS2
        for suffix_def in suffix_defs:
            kind, op = suffix_def.split("_")
            suffix = kind  # worst or best
            agg = "max" if op == "max" else "min"
            specs.add(
                name=f"{prefix}_{suffix}",
                block=block,
                source_table=table,
                source_columns=[day_col, score_col],
                raw_kind="numeric",
                units_semantics=f"{units}; {suffix} valid patient-day score through Day 99 ({agg})",
                direction_semantics=f"{direction}; {suffix} score uses clinically documented direction",
                construction=f"{agg} over valid patient-day aggregates <=99 ({'same-day median' if True else 'median'}).",
                temporal_eligibility="All valid patient-days <=99; no future data.",
                missingness_handling="NaN when no valid score; questionnaire unavailability is not treated as good or poor health.",
                duplicate_policy=LONG_DUP_POLICY,
            )

    # --- New per-patient detail metadata for prior/safety/acquisition constructed in builders ---
    # We register them after building static templates to keep source lists explicit.
    _add_prior_and_safety_specs(specs)


def _add_prior_and_safety_specs(specs: _SpecCollector) -> None:
    # PriorMED
    for i in range(1, 7):
        specs.add(
            name=f"priormed_class_{i}",
            block=BLOCK_PRIOR_MED,
            source_table="PriorMED.csv",
            source_columns=["PTMEDNAM"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for masked PTMEDNAM class {i}",
            direction_semantics="recorded exposure class; no mapping inference; class 6 documented but unobserved in training",
            construction=f"1 if any row has PTMEDNAM=={i}; 0 if patient has PriorMED records but not this class; NaN if no PriorMED records; conflicting/duplicate keys do not alter ever-class presence.",
            temporal_eligibility="PriorMED rows; start/end endpoints used only if <=99; no future fabrication.",
            missingness_handling="NaN when no records; absence of records is not equated with confirmed no prior therapy.",
            duplicate_policy="M2 default: duplicate candidate keys preserved; ever-class presence set-based and row-order invariant.",
            acquisition_proxy_class="partial_record_dependent",
            acquisition_sensitive=False,
        )
    specs.add(
        name="priormed_recorded_class_count",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM"],
        raw_kind="numeric",
        units_semantics="count of distinct masked PTMEDNAM class codes recorded per patient (recorded evidence, not confirmed courses)",
        direction_semantics="more recorded distinct prior systemic therapy classes",
        construction="Number of distinct observed PTMEDNAM values across rows; NaN if no records or no observed class codes.",
        temporal_eligibility="All PriorMED rows (within source table; no post-landmark reconstruction).",
        missingness_handling="NaN when no records/class codes; never infer unrecorded classes.",
        duplicate_policy="Set-based distinct class count; invariant to duplicate rows and row order.",
        acquisition_proxy_class="partial_record_dependent",
        acquisition_sensitive=False,
    )
    for cat_name, code, label in (
        ("priormed_setting_adjuvant", "1", "adjuvant"),
        ("priormed_setting_neoadjuvant", "2", "neoadjuvant"),
        ("priormed_setting_other", "3", "other"),
    ):
        specs.add(
            name=cat_name,
            block=BLOCK_PRIOR_MED,
            source_table="PriorMED.csv",
            source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDSET"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for documented PTMEDSET {code}={label}",
            direction_semantics="recorded clinical setting; no inferred mapping beyond documented codes",
            construction=f"Consider unique PTMEDNAM/start-day candidate-key groups with unambiguous PTMEDSET; 1 if any group has {code}, 0 if known setting groups exist but not {code}, NaN if no known setting.",
            temporal_eligibility="PriorMED rows; candidate-key chronology <=99; no future endpoint imputation.",
            missingness_handling="NaN when no records or setting unavailable/ambiguous; blank/conflict preserved as unavailable.",
            duplicate_policy="Conflicting setting values within a candidate-key group treated as ambiguous and excluded; never row-order chosen.",
            acquisition_proxy_class="partial_record_dependent",
        )
    for name, codes, label in (
        ("priormed_response_favorable", {"1", "2"}, "CR/PR favorable documented response codes"),
        ("priormed_response_progression", {"4"}, "documented progression response code"),
        ("priormed_response_stable", {"3"}, "documented stable response code"),
    ):
        specs.add(
            name=name,
            block=BLOCK_PRIOR_MED,
            source_table="PriorMED.csv",
            source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDBRESP"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for {label}",
            direction_semantics="recorded treatment response category; blank response never interpreted as lack of response",
            construction=f"Among unique candidate-key groups with unambiguous PTMEDBRESP, 1 if any has code in {sorted(codes)}, 0 if known responses exist but none matches, NaN if no known response (including all-blank or all-conflicting).",
            temporal_eligibility="PriorMED rows; response masked fields preserved as unavailable; no future reconstruction.",
            missingness_handling="NaN when response unavailable/ambiguous; never impute post-landmark response/reason.",
            duplicate_policy="Conflicting response within a candidate-key group is ambiguous and excluded; row-order invariant.",
            acquisition_proxy_class="partial_record_dependent",
        )
    specs.add(
        name="priormed_reason_progression_induced",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDREAS"],
        raw_kind="numeric",
        units_semantics="recorded-evidence indicator for documented PTMEDREAS 1=progression-induced",
        direction_semantics="recorded discontinuation reason category; blank/masked reason not inferred",
        construction="Among unique candidate-key groups with unambiguous PTMEDREAS, 1 if any group has code 1, 0 if other known reason exists, NaN if reason unavailable/ambiguous.",
        temporal_eligibility="PriorMED rows; masked future reason fields preserved as unavailable.",
        missingness_handling="NaN when reason unavailable/ambiguous; no imputation.",
        duplicate_policy="Conflicting reason within candidate-key group excluded as ambiguous; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priormed_valid_duration_max_days",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"],
        raw_kind="numeric",
        units_semantics="maximum valid recorded prior systemic therapy duration in days",
        direction_semantics="longer recorded treatment exposure; no monotone risk claim",
        construction="Per candidate-key group (patient, class, start day), duration=end-start used only if all group rows agree on nonblank endpoint and end>=start; patient feature is maximum valid group duration; negative/conflicting durations excluded and flagged in acquisition block.",
        temporal_eligibility="Known start/end days <=99; no endpoint extrapolation or imputation.",
        missingness_handling="NaN when no valid unambiguous duration endpoint pair.",
        duplicate_policy="M2 conflict-aware: candidate-key group endpoints must agree; conflicting endpoints make duration ambiguous/missing, never row-order selected.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priormed_valid_duration_median_days",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"],
        raw_kind="numeric",
        units_semantics="median valid recorded prior systemic therapy duration in days across unique candidate-key groups",
        direction_semantics="typical recorded treatment duration; descriptive",
        construction="Median of valid unambiguous candidate-key group durations (end>=start); NaN if none.",
        temporal_eligibility="Known start/end days <=99.",
        missingness_handling="NaN when no valid duration.",
        duplicate_policy="Candidate-key group conflict-aware endpoint aggregation; no row-order selection.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priormed_days_since_latest_known_end",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"],
        raw_kind="numeric",
        units_semantics="elapsed days from latest unambiguous known prior-med end day to Day 0 (-max_end_day)",
        direction_semantics="larger = longer since recorded treatment end; negative means recorded end after Day 0 within window",
        construction="Across unambiguous candidate-key groups with known end day <=99, use -max(end_day); NaN if no unambiguous known end.",
        temporal_eligibility="Known end days <=99; blank/masked end preserved as unavailable.",
        missingness_handling="NaN when end unavailable/ambiguous; never impute masked future end.",
        duplicate_policy="Candidate-key groups with conflicting endpoints excluded; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priormed_days_since_earliest_known_start",
        block=BLOCK_PRIOR_MED,
        source_table="PriorMED.csv",
        source_columns=["PTMEDNAM", "PTMEDSTARTDAY"],
        raw_kind="numeric",
        units_semantics="elapsed days from earliest recorded known prior-med start day to Day 0 (-min_start_day)",
        direction_semantics="larger = longer recorded prior treatment history",
        construction="Across candidate-key groups with known start day <=99, use -min(start_day); NaN if none.",
        temporal_eligibility="Known start days <=99.",
        missingness_handling="NaN when no known start.",
        duplicate_policy="Candidate-key group duplicate rows do not change distinct earliest start; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )

    # PriorRAD
    specs.add(
        name="priorrad_recorded_start_day_count",
        block=BLOCK_PRIOR_RAD,
        source_table="PriorRAD.csv",
        source_columns=["RADIOSTARTDAY"],
        raw_kind="numeric",
        units_semantics="count of distinct recorded radiotherapy start days (recorded evidence, not confirmed courses)",
        direction_semantics="more distinct recorded start days; multi-location same-start rows not counted as separate courses",
        construction="Number of distinct known RADIOSTARTDAY values per patient; NaN if no records or no known start day.",
        temporal_eligibility="Known start days <=99.",
        missingness_handling="NaN when absent/unknown; absence of records not proof of no radiotherapy.",
        duplicate_policy="Multi-location rows sharing start day retained; distinct start-day count set-based; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priorrad_distinct_location_count",
        block=BLOCK_PRIOR_RAD,
        source_table="PriorRAD.csv",
        source_columns=["RADIOLOC"],
        raw_kind="numeric",
        units_semantics="count of distinct documented RADIOLOC site codes recorded",
        direction_semantics="more recorded anatomical sites; no code-ordinal interpretation",
        construction="Number of distinct RADIOLOC values across rows; NaN if no records/no location.",
        temporal_eligibility="PriorRAD rows; no future data.",
        missingness_handling="NaN when no records; no inferred site mapping.",
        duplicate_policy="Multi-site rows preserved as set of sites; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priorrad_multiple_recorded_locations",
        block=BLOCK_PRIOR_RAD,
        source_table="PriorRAD.csv",
        source_columns=["RADIOLOC"],
        raw_kind="numeric",
        units_semantics="indicator that >=2 distinct RADIOLOC sites were recorded",
        direction_semantics="multi-site recorded radiotherapy information",
        construction="1 if rowset has >=2 distinct RADIOLOC codes, 0 if exactly one, NaN if location unavailable.",
        temporal_eligibility="PriorRAD rows; no future data.",
        missingness_handling="NaN when no records/location.",
        duplicate_policy="Set-based across rows; never treat sites as separate courses.",
        acquisition_proxy_class="partial_record_dependent",
    )
    for code, label in (("1", "adjuvant"), ("2", "neoadjuvant"), ("3", "other")):
        specs.add(
            name=f"priorrad_setting_{label}",
            block=BLOCK_PRIOR_RAD,
            source_table="PriorRAD.csv",
            source_columns=["RADIOSTARTDAY", "RADIOSET"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for documented RADIOSET {code}={label}",
            direction_semantics="recorded clinical setting category",
            construction=f"Consider same-start-day groups with unambiguous RADIOSET; 1 if any group has {code}, 0 if known setting exists but not {code}, NaN if unavailable/ambiguous.",
            temporal_eligibility="PriorRAD rows; start days <=99.",
            missingness_handling="NaN when setting unavailable or conflicting; blank/conflict not inferred as absence.",
            duplicate_policy="M2 policy: conflicting/blank RADIOSET within a same-start group is ambiguous and excluded; row-order invariant.",
            acquisition_proxy_class="partial_record_dependent",
        )
    for code, label in (
        ("1", "nodes"),
        ("2", "breast"),
        ("3", "brain"),
        ("4", "thorax"),
        ("5", "abdomen"),
        ("6", "other"),
    ):
        specs.add(
            name=f"priorrad_location_{code}",
            block=BLOCK_PRIOR_RAD,
            source_table="PriorRAD.csv",
            source_columns=["RADIOLOC"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for documented RADIOLOC {code}={label}",
            direction_semantics="recorded anatomical site; site 5 unobserved in training",
            construction=f"1 if any row has RADIOLOC=={code}, 0 if records with location exist but not this site, NaN if no records/location.",
            temporal_eligibility="PriorRAD rows; no future data.",
            missingness_handling="NaN when no records; unobserved documented site 5 has zero training support and is dropped by fold support filter without mapping inference.",
            duplicate_policy="Set-based presence across multi-site rows; row-order invariant.",
            acquisition_proxy_class="partial_record_dependent",
        )
    for name in ("priorrad_valid_duration_max_days", "priorrad_valid_duration_median_days"):
        specs.add(
            name=name,
            block=BLOCK_PRIOR_RAD,
            source_table="PriorRAD.csv",
            source_columns=["RADIOSTARTDAY", "RADIOENDDAY"],
            raw_kind="numeric",
            units_semantics=(
                "maximum" if name.endswith("max_days") else "median"
            )
            + " row-level valid recorded radiotherapy duration in days",
            direction_semantics="longer recorded radiotherapy duration; descriptive",
            construction="Row-level duration = RADIOENDDAY - RADIOSTARTDAY used only when both known <=99 and duration >=0; patient feature aggregates valid row-level durations; negative durations excluded and flagged in acquisition block.",
            temporal_eligibility="Known start/end days <=99.",
            missingness_handling="NaN when no valid known duration; blanks not imputed.",
            duplicate_policy="M2 policy: rows sharing start day retained for row-level durations; conflicting end dates flagged; no row-order picking.",
            acquisition_proxy_class="partial_record_dependent",
        )
    for name in ("priorrad_days_since_latest_known_end", "priorrad_days_since_earliest_known_start"):
        specs.add(
            name=name,
            block=BLOCK_PRIOR_RAD,
            source_table="PriorRAD.csv",
            source_columns=["RADIOSTARTDAY", "RADIOENDDAY"],
            raw_kind="numeric",
            units_semantics=(
                "elapsed days from latest recorded known radiotherapy end to Day 0 (-max_end_day)"
                if name.endswith("latest_known_end")
                else "elapsed days from earliest recorded known radiotherapy start to Day 0 (-min_start_day)"
            ),
            direction_semantics="larger = longer elapsed; recorded chronology only",
            construction=(
                "Use -max(RADIOENDDAY) over known end days <=99"
                if name.endswith("latest_known_end")
                else "Use -min(RADIOSTARTDAY) over known start days <=99"
            )
            + "; NaN if no known endpoint.",
            temporal_eligibility="Known endpoints <=99; no future extrapolation.",
            missingness_handling="NaN when endpoint unavailable; never impute.",
            duplicate_policy="Known row-level endpoints aggregated without row-order selection; conflicting end groups flagged in acquisition block.",
            acquisition_proxy_class="partial_record_dependent",
        )

    # PriorSUR
    specs.add(
        name="priorsurgery_recorded_day_count",
        block=BLOCK_PRIOR_SUR,
        source_table="PriorSUR.csv",
        source_columns=["SURGERYDAY"],
        raw_kind="numeric",
        units_semantics="count of distinct recorded prior surgery days (recorded evidence, not confirmed surgeries)",
        direction_semantics="more recorded surgery days; descriptive",
        construction="Number of distinct known SURGERYDAY values per patient; NaN if no records/known days.",
        temporal_eligibility="Known surgery days <=99.",
        missingness_handling="NaN when absent/unknown; no record absence inference.",
        duplicate_policy="Distinct-day count; duplicate same-day rows do not increment; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    specs.add(
        name="priorsurgery_days_since_latest_surgery",
        block=BLOCK_PRIOR_SUR,
        source_table="PriorSUR.csv",
        source_columns=["SURGERYDAY"],
        raw_kind="numeric",
        units_semantics="elapsed days from latest recorded prior surgery to Day 0 (-max_surgery_day)",
        direction_semantics="larger = longer since recorded surgery",
        construction="Use -max(SURGERYDAY) over known days <=99; NaN if none.",
        temporal_eligibility="Known surgery days <=99.",
        missingness_handling="NaN when surgery day unavailable; never impute.",
        duplicate_policy="Max over known days; duplicate rows invariant; row-order invariant.",
        acquisition_proxy_class="partial_record_dependent",
    )
    for name, label, code in (
        ("priorsurgery_residual_no_disease", "documented residual code 0=no residual disease", "0"),
        ("priorsurgery_residual_yes_disease", "documented residual code 1=residual disease", "1"),
        ("priorsurgery_residual_not_applicable_98", "documented residual code 98=not applicable", "98"),
        ("priorsurgery_residual_unknown_99", "documented residual code 99=unknown", "99"),
    ):
        specs.add(
            name=name,
            block=BLOCK_PRIOR_SUR,
            source_table="PriorSUR.csv",
            source_columns=["SURGERYDAY", "SURGERYRESIDIS"],
            raw_kind="numeric",
            units_semantics=f"recorded-evidence indicator for {label}",
            direction_semantics="distinct clinical residual-disease category; 98/99 not conflated with binary 0/1 or missing",
            construction=f"Use same-day groups whose nonblank residual values agree with no blank/unknown conflict; 1 if any unambiguous group has code {code}, 0 if unambiguous residual groups exist but none has {code}, NaN if no unambiguous residual group.",
            temporal_eligibility="Surgery day <=99 where present; no future data.",
            missingness_handling="NaN when residual unavailable/ambiguous; blank/unknown conflict never selected by row order.",
            duplicate_policy="M2 policy: conflicting/blank same-day residual group ambiguous and excluded; never pick by row order.",
            acquisition_proxy_class="partial_record_dependent",
        )

    # Safety (SAE + CTC coded AE domains)
    for name, count_col, soc_cols, hlg_cols, label in (
        (
            "sae",
            "SAECOUNT",
            SAESOC_COLUMNS,
            SAEHLG_COLUMNS,
            "serious adverse event",
        ),
        (
            "ctc",
            "CTCCOUNT",
            CTCSOC_COLUMNS,
            CTCHLG_COLUMNS,
            "CTC-coded adverse event (schema has no explicit grade field; grade 3+ not derived)",
        ),
    ):
        specs.add(
            name=f"{name}_count_total",
            block=BLOCK_SAFETY,
            source_table="train.csv",
            source_columns=[count_col],
            raw_kind="numeric",
            units_semantics=f"recorded {label} total count ({count_col})",
            direction_semantics="higher recorded event count; collection-dependent acquisition proxy",
            construction=f"Parse numeric {count_col} as recorded total; 0 preserved as recorded count, blank not zero-filled.",
            temporal_eligibility="Main-table observation-window summary available by Day 99.",
            missingness_handling="Blank -> NaN; count 0 preserved distinct from unavailable detail slots.",
            duplicate_policy="One row per patient main-table summary.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )
        specs.add(
            name=f"{name}_soc_nonzero_slot_count",
            block=BLOCK_SAFETY,
            source_table="train.csv",
            source_columns=soc_cols,
            raw_kind="numeric",
            units_semantics=f"count of supported nonzero {name.upper()} SOC detail slots (recorded coded detail breadth)",
            direction_semantics="more recorded coded SOC categories; sparse masked codes not mapped",
            construction=f"Count supported {name.upper()} SOC slots with numeric value > 0; blank and literal 0 contribute 0.",
            temporal_eligibility="Main-table summary.",
            missingness_handling="0 when no coded slot >0; positive count without coded slots is recorded separately as pruned/unavailable detail.",
            duplicate_policy="One row per patient.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )
        specs.add(
            name=f"{name}_hlg_nonzero_slot_count",
            block=BLOCK_SAFETY,
            source_table="train.csv",
            source_columns=hlg_cols,
            raw_kind="numeric",
            units_semantics=f"count of supported nonzero {name.upper()} HLG detail slots",
            direction_semantics="more recorded coded HLG slots; no code mapping inference",
            construction=f"Count supported {name.upper()} HLG slots with value > 0 (zero-support/schema-absent slots excluded).",
            temporal_eligibility="Main-table summary.",
            missingness_handling="0 when none nonzero; no reconstruction of pruned codes.",
            duplicate_policy="One row per patient.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )
        specs.add(
            name=f"{name}_detail_any_nonzero",
            block=BLOCK_SAFETY,
            source_table="train.csv",
            source_columns=(*soc_cols, *hlg_cols),
            raw_kind="numeric",
            units_semantics=f"binary indicator that any supported {name.upper()} detail slot is >0",
            direction_semantics="availability/breadth of coded detail; acquisition proxy",
            construction="1 if any supported SOC or HLG detail slot >0 else 0.",
            temporal_eligibility="Main-table summary.",
            missingness_handling="0 when no nonzero coded detail; does not imply zero clinical events when total >0.",
            duplicate_policy="One row per patient.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )
        specs.add(
            name=f"{name}_count_positive_without_nonzero_detail",
            block=BLOCK_SAFETY,
            source_table="train.csv",
            source_columns=(count_col, *soc_cols, *hlg_cols),
            raw_kind="numeric",
            units_semantics=f"indicator: {name.upper()} total >0 but no supported nonzero coded detail slot",
            direction_semantics="pruned/unavailable coded detail diagnostic; acquisition proxy",
            construction="1 if total>0 and all supported detail slots are blank/zero, 0 otherwise (0 when total==0).",
            temporal_eligibility="Main-table summary.",
            missingness_handling="Missing total -> NaN; never interpret as zero events.",
            duplicate_policy="One row per patient.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )
    specs.add(
        name="sae_count_positive_with_all_detail_blank",
        block=BLOCK_SAFETY,
        source_table="train.csv",
        source_columns=("SAECOUNT", *SAESOC_COLUMNS, *SAEHLG_COLUMNS),
        raw_kind="numeric",
        units_semantics="indicator: SAECOUNT>0 and every supported SAE detail slot is blank",
        direction_semantics="pruned/unavailable detail diagnostic; acquisition proxy",
        construction="1 if SAECOUNT>0 and all supported SAESOC/SAEHLG slots blank; 0 otherwise.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="Missing SAECOUNT -> NaN; positive count with blank details recorded, not zero-filled.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="ctc_count_positive_without_hlg_nonzero",
        block=BLOCK_SAFETY,
        source_table="train.csv",
        source_columns=("CTCCOUNT", *CTCHLG_COLUMNS),
        raw_kind="numeric",
        units_semantics="indicator: CTCCOUNT>0 and no supported nonzero CTCHLG slot",
        direction_semantics="coded HLG detail unavailable diagnostic; acquisition proxy",
        construction="1 if CTCCOUNT>0 and no CTCHLG slot >0, 0 otherwise.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="Missing count -> NaN; not equated with zero events.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )

    # Medical history
    specs.add(
        name="mh_count_total",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=["MHCOUNT"],
        raw_kind="numeric",
        units_semantics="recorded medical-history total count (MHCOUNT)",
        direction_semantics="higher recorded history count; collection-dependent acquisition proxy",
        construction="Parse numeric MHCOUNT; 0 preserved as recorded zero count.",
        temporal_eligibility="Main-table baseline/history summary.",
        missingness_handling="Blank -> NaN; 0 preserved.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="mh_soc_nonzero_slot_count",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=MHSOC_COLUMNS,
        raw_kind="numeric",
        units_semantics="count of supported nonzero MHSOC detail slots",
        direction_semantics="recorded coded history breadth; acquisition proxy",
        construction="Count MHSOC slots >0; blank or 0 contribute 0.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="0 when none nonzero; no masked code mapping.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="mh_hlg_nonzero_slot_count",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=MHHLG_COLUMNS,
        raw_kind="numeric",
        units_semantics="count of supported nonzero MHHLG detail slots",
        direction_semantics="recorded coded history breadth; acquisition proxy",
        construction="Count MHHLG slots >0; blank or 0 contribute 0.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="0 when none nonzero; no masked code mapping.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="mh_detail_any_nonzero",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=(*MHSOC_COLUMNS, *MHHLG_COLUMNS),
        raw_kind="numeric",
        units_semantics="binary indicator any supported MH detail slot >0",
        direction_semantics="coded detail availability; acquisition proxy",
        construction="1 if any supported MHSOC/MHHLG slot >0 else 0.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="0 when no nonzero coded detail.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="mh_count_positive_without_any_nonzero_detail",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=("MHCOUNT", *MHSOC_COLUMNS, *MHHLG_COLUMNS),
        raw_kind="numeric",
        units_semantics="indicator: MHCOUNT>0 and no supported nonzero detail slot",
        direction_semantics="unavailable coded detail diagnostic; acquisition proxy",
        construction="1 if MHCOUNT>0 and all supported detail slots blank/zero, 0 otherwise.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="Missing count -> NaN; never treated as zero events.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="mh_count_positive_without_hlg_nonzero",
        block=BLOCK_MEDICAL_HISTORY,
        source_table="train.csv",
        source_columns=("MHCOUNT", *MHHLG_COLUMNS),
        raw_kind="numeric",
        units_semantics="indicator: MHCOUNT>0 and no supported nonzero MHHLG slot",
        direction_semantics="unavailable HLG coded detail diagnostic; acquisition proxy",
        construction="1 if MHCOUNT>0 and no MHHLG slot >0, 0 otherwise.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="Missing count -> NaN.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )

    # Concomitant medication
    specs.add(
        name="cm_count_total",
        block=BLOCK_CONCOMITANT_MED,
        source_table="train.csv",
        source_columns=["CMCOUNT"],
        raw_kind="numeric",
        units_semantics="recorded concomitant-medication total count (CMCOUNT)",
        direction_semantics="higher recorded count; collection-dependent acquisition proxy",
        construction="Parse numeric CMCOUNT; 0 preserved as recorded zero count.",
        temporal_eligibility="Main-table observation summary.",
        missingness_handling="Blank -> NaN; 0 preserved.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )
    specs.add(
        name="cm_atc_nonzero_slot_count",
        block=BLOCK_CONCOMITANT_MED,
        source_table="train.csv",
        source_columns=CMATC_COLUMNS,
        raw_kind="numeric",
        units_semantics="count of supported nonzero CMATC slots (recorded ATC detail breadth)",
        direction_semantics="breadth of recorded ATC categories; acquisition proxy; no masked mapping",
        construction="Count supported CMATC slots with value >0; zero-support slots excluded; literal 0 counts as zero.",
        temporal_eligibility="Main-table summary.",
        missingness_handling="0 when no nonzero supported slot; no inferred ATC meaning.",
        duplicate_policy="One row per patient.",
        cross_domain_applicability="registry_acquisition_sensitive",
        acquisition_proxy_class="explicit_acquisition_proxy",
        acquisition_sensitive=True,
    )

    # Acquisition block
    for table in ("ecg", "ecog", "vs", "qs1", "qs2"):
        upper = {"ecg": "ECG", "ecog": "ECOG", "vs": "VS", "qs1": "QS1", "qs2": "QS2"}[table]
        for suffix, semantics in (
            ("table_present", "1 if >=1 recorded row in table, else 0 (acquisition proxy; not clinical absence)"),
            ("record_count", "number of recorded rows in table (acquisition proxy)"),
            ("distinct_observed_day_count", "number of distinct recorded numeric observation days <=99"),
            ("first_observed_day", "earliest recorded observation day <=99"),
            ("last_observed_day", "latest recorded observation day <=99"),
            ("observed_day_span", "last minus first recorded observation day (NaN if none)"),
        ):
            name = f"acq_{table}_{suffix}"
            specs.add(
                name=name,
                block=BLOCK_ACQUISITION,
                source_table=f"{upper}.csv",
                source_columns=["USUBJID", {"ECG": "ECGDAY", "ECOG": "ECOGDAY", "VS": "VSTESTDAY", "QS1": "QSDAY", "QS2": "QSDAY"}[upper]],
                raw_kind="numeric",
                units_semantics=semantics,
                direction_semantics="acquisition/observation availability proxy; never interpreted as clinical severity",
                construction="Computed directly from canonicalized raw rows per patient using only days <=99; counts include all recorded rows (even if measurements blank).",
                temporal_eligibility="Observation days <=99; no future records.",
                missingness_handling="present/count are 0 when no rows; day endpoints/spans NaN when no recorded days.",
                duplicate_policy="Record availability count from preserved raw rows; independent of row order.",
                cross_domain_applicability="registry_acquisition_sensitive",
                acquisition_proxy_class="explicit_acquisition_proxy",
                acquisition_sensitive=True,
            )
    for table, upper in (("priormed", "PriorMED"), ("priorrad", "PriorRAD"), ("priorsur", "PriorSUR")):
        for suffix, semantics in (
            ("table_present", f"1 if >=1 recorded row in {upper}.csv, else 0 (acquisition/record-presence proxy; not proof of absence)"),
            ("record_count", f"number of recorded rows in {upper}.csv (acquisition/record-count proxy)"),
        ):
            specs.add(
                name=f"acq_{table}_{suffix}",
                block=BLOCK_ACQUISITION,
                source_table=f"{upper}.csv",
                source_columns=["USUBJID"],
                raw_kind="numeric",
                units_semantics=semantics,
                direction_semantics="acquisition/record-presence proxy; absence of records is not confirmed clinical absence",
                construction=f"Count of raw rows per patient in {upper}.csv; 0 when absent.",
                temporal_eligibility="Source table rows preserved; no future endpoint inference.",
                missingness_handling="0 when no rows; explicit availability only.",
                duplicate_policy="All raw rows counted; row-order invariant.",
                cross_domain_applicability="registry_acquisition_sensitive",
                acquisition_proxy_class="explicit_acquisition_proxy",
                acquisition_sensitive=True,
            )
    conflict_specs = [
        ("acq_priormed_conflicting_end_group_count", "PriorMED", ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"], "count of PriorMED candidate-key groups with conflicting/blank-ambiguous recorded end dates"),
        ("acq_priormed_ambiguous_response_group_count", "PriorMED", ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDBRESP"], "count of PriorMED candidate-key groups with conflicting nonblank recorded response values"),
        ("acq_priormed_ambiguous_reason_group_count", "PriorMED", ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDREAS"], "count of PriorMED candidate-key groups with conflicting nonblank recorded reason values"),
        ("acq_priormed_ambiguous_setting_group_count", "PriorMED", ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDSET"], "count of PriorMED candidate-key groups with conflicting nonblank recorded setting values"),
        ("acq_priormed_negative_duration_group_count", "PriorMED", ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"], "count of unambiguous PriorMED candidate-key groups with end<start negative duration"),
        ("acq_priorrad_conflicting_end_group_count", "PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], "count of PriorRAD same-start groups with differing known or blank/known end dates"),
        ("acq_priorrad_conflicting_setting_group_count", "PriorRAD", ["RADIOSTARTDAY", "RADIOSET"], "count of PriorRAD same-start groups with ambiguous/conflicting setting"),
        ("acq_priorrad_negative_duration_row_count", "PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], "count of PriorRAD rows with known end<start negative duration"),
        ("acq_priorsur_conflicting_residual_group_count", "PriorSUR", ["SURGERYDAY", "SURGERYRESIDIS"], "count of PriorSUR same-day groups with conflicting/blank residual status"),
    ]
    for name, table, cols, semantics in conflict_specs:
        specs.add(
            name=name,
            block=BLOCK_ACQUISITION,
            source_table=f"{table}.csv",
            source_columns=cols,
            raw_kind="numeric",
            units_semantics=semantics,
            direction_semantics="data-quality/conflict diagnostic; acquisition-sensitive conflict flag; not clinical severity",
            construction="Deterministic group-conflict count per patient using canonical sort; conflicts are preserved as ambiguity and never resolved by row order.",
            temporal_eligibility="Known endpoints <=99; conflicting/missing endpoints are not fabricated.",
            missingness_handling="0 when patient has no conflicting group; presence does not imply outcome.",
            duplicate_policy="M2 conflict-aware duplicate candidate-key policy; conflicts counted, excluded from ambiguous clinical endpoints.",
            cross_domain_applicability="registry_acquisition_sensitive",
            acquisition_proxy_class="explicit_acquisition_proxy",
            acquisition_sensitive=True,
        )


def _initialize_all_specs() -> dict[str, M5FeatureSpec]:
    collector = _SpecCollector()
    _legacy_baseline_specs(collector)
    _legacy_longitudinal_specs(collector)
    _add_m5_block_specs(collector)
    return collector.specs()


_ALL_SPECS: dict[str, M5FeatureSpec] | None = None


def m5_feature_specs() -> dict[str, M5FeatureSpec]:
    global _ALL_SPECS
    if _ALL_SPECS is None:
        _ALL_SPECS = _initialize_all_specs()
    return dict(_ALL_SPECS)


def m5_feature_spec(name: str) -> M5FeatureSpec:
    specs = m5_feature_specs()
    if name not in specs:
        raise M5FeatureFactoryError(f"Unknown M5 feature: {name}")
    return specs[name]


def m5_feature_specs_for_k01_blocks(blocks: Sequence[str]) -> dict[str, M5FeatureSpec]:
    """Return readable feature specs only for the locked K01 blocks.

    Restricted to the K01 candidate blocks (clinical_baseline + ecog); the full
    M5 factory metadata remains authoritative for research campaigns.
    """

    block_set = {str(b) for b in blocks}
    supported = {BLOCK_CLINICAL_BASELINE, BLOCK_ECOG}
    if not block_set or not block_set.issubset(supported):
        raise M5FeatureFactoryError("K01 spec selector supports only clinical_baseline and ecog")
    collector = _SpecCollector()
    _legacy_baseline_specs(collector)
    legacy_blocks = block_set & {BLOCK_ECOG}
    if legacy_blocks:
        _legacy_longitudinal_specs(collector, allowed_blocks=legacy_blocks)
    if BLOCK_ECOG in block_set:
        _add_ecog_m5_specs(collector)
    return collector.specs()


def _parse_day_prior(series: pd.Series, column: str) -> pd.Series:
    text = _clean_strings(series)
    parsed = pd.to_numeric(text, errors="coerce")
    if bool((text.notna() & parsed.isna()).any()):
        raise M5FeatureFactoryError(f"{column} contains non-numeric nonblank values")
    parsed = parsed.astype(float)
    if bool((text.notna() & ~np.isfinite(parsed)).any()):
        raise M5FeatureFactoryError(f"{column} contains non-finite values")
    # Endpoints after Day 99 are masked/unavailable for feature construction.
    parsed = parsed.where(parsed <= 99.0, np.nan)
    return parsed


def _parse_code(series: pd.Series, column: str, allowed: set[str], *, allow_blank: bool = True) -> pd.Series:
    text = _clean_strings(series)
    nonmissing = text.dropna()
    invalid = ~nonmissing.isin(allowed)
    if bool(invalid.any()):
        raise M5FeatureFactoryError(f"{column} contains values outside documented encoding")
    if not allow_blank and bool(text.isna().any()):
        raise M5FeatureFactoryError(f"{column} contains unexpected blank values")
    return text


def _build_clinical_enhancements(
    main_source: pd.DataFrame, patient_ids: Sequence[str]
) -> pd.DataFrame:
    base = _build_baseline_features(main_source)
    age = base["age_group"].to_numpy(dtype=float)
    meta = base["metastatic_indicator"].to_numpy(dtype=float)
    out = {
        "metastatic_site_count": base[
            [f"metastatic_location_slot_{i}" for i in range(1, 7)]
        ].sum(axis=1, skipna=False),
        "stage_initial_baseline_gap": base["stage_baseline"] - base["stage_initial"],
        "therapy_class_count": base[
            [
                "therapy_class_serd",
                "therapy_class_nsai",
                "therapy_class_sai",
                "therapy_class_chemotherapy",
            ]
        ].sum(axis=1, skipna=False),
        "age_group_x_metastatic": pd.Series(
            [a * m if np.isfinite(a) and np.isfinite(m) else np.nan for a, m in zip(age, meta)],
            index=base.index,
            dtype=float,
        ),
    }
    return pd.DataFrame(out, index=base.index)


def _ecog_features_from_legacy_series(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    baseline_series: Sequence[float],
    latest_series: Sequence[float],
    change_series: Sequence[float],
) -> pd.DataFrame:
    out = {
        "ecog_baseline": pd.Series(baseline_series, dtype=float).reset_index(drop=True),
        "ecog_latest": pd.Series(latest_series, dtype=float).reset_index(drop=True),
        "ecog_change": pd.Series(change_series, dtype=float).reset_index(drop=True),
    }
    points = _day_series_map(
        supp["ECOG"], "ECOGDAY", "ECOG", "ordinal_conflict", allowed_values={"0", "1", "2", "3", "4"}
    )
    summaries = _summaries_from_points(patient_ids, points)
    out["ecog_best"] = summaries["min"]
    out["ecog_worst"] = summaries["max"]
    change = out["ecog_change"].to_numpy(dtype=float)
    out["ecog_improved"] = [1.0 if np.isfinite(v) and v < 0 else (0.0 if np.isfinite(v) else np.nan) for v in change]
    out["ecog_worsened"] = [1.0 if np.isfinite(v) and v > 0 else (0.0 if np.isfinite(v) else np.nan) for v in change]
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def _build_ecog_block(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    legacy_long: pd.DataFrame,
) -> pd.DataFrame:
    legacy_cols = ["ecog_baseline", "ecog_latest", "ecog_change"]
    return _ecog_features_from_legacy_series(
        patient_ids,
        supp,
        legacy_long["ecog_baseline"].reset_index(drop=True),
        legacy_long["ecog_latest"].reset_index(drop=True),
        legacy_long["ecog_change"].reset_index(drop=True),
    )


def _build_ecog_block_direct(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    points = _day_series_map(
        supp["ECOG"], "ECOGDAY", "ECOG", "ordinal_conflict", allowed_values={"0", "1", "2", "3", "4"}
    )
    trajectory = _trajectory(patient_ids, points)
    return _ecog_features_from_legacy_series(
        patient_ids,
        supp,
        trajectory["baseline"],
        trajectory["latest"],
        trajectory["change"],
    )


def _build_vitals_block(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    legacy_long: pd.DataFrame,
) -> pd.DataFrame:
    legacy_cols = [
        "vs_hrtrate_baseline",
        "vs_hrtrate_latest",
        "vs_hrtrate_change",
        "vs_diabp_baseline",
        "vs_diabp_latest",
        "vs_diabp_change",
        "vs_sysbp_baseline",
        "vs_sysbp_latest",
        "vs_sysbp_change",
        "vs_weight_baseline",
        "vs_weight_latest",
        "vs_weight_change",
        "vs_height_baseline",
    ]
    out: dict[str, Any] = {name: legacy_long[name].reset_index(drop=True) for name in legacy_cols}
    vs = supp["VS"]
    maps = {
        "HRTRATE": _day_series_map(vs, "VSTESTDAY", "HRTRATE", "continuous_median"),
        "DIABP": _day_series_map(vs, "VSTESTDAY", "DIABP", "continuous_median"),
        "SYSBP": _day_series_map(vs, "VSTESTDAY", "SYSBP", "continuous_median"),
        "WEIGHT": _day_series_map(vs, "VSTESTDAY", "WEIGHT", "continuous_median"),
        "HEIGHT": _day_series_map(vs, "VSTESTDAY", "HEIGHT", "continuous_median"),
    }
    # BMI & pulse pressure trajectories.
    bmi_points = _paired_day_map(maps["WEIGHT"], maps["HEIGHT"], "bmi")
    bmi = _trajectory(patient_ids, bmi_points)
    out["vs_bmi_baseline"] = bmi["baseline"]
    out["vs_bmi_latest"] = bmi["latest"]
    out["vs_bmi_change"] = bmi["change"]
    pp_points = _paired_day_map(maps["SYSBP"], maps["DIABP"], "pulse_pressure")
    pp = _trajectory(patient_ids, pp_points)
    out["vs_pulse_pressure_baseline"] = pp["baseline"]
    out["vs_pulse_pressure_latest"] = pp["latest"]
    out["vs_pulse_pressure_change"] = pp["change"]

    for prefix, meas in (
        ("hrtrate", "HRTRATE"),
        ("diabp", "DIABP"),
        ("sysbp", "SYSBP"),
        ("weight", "WEIGHT"),
    ):
        base_vals = out[f"vs_{prefix}_baseline"].to_numpy(dtype=float)
        change_vals = out[f"vs_{prefix}_change"].to_numpy(dtype=float)
        rel: list[float] = []
        for base_v, ch in zip(base_vals, change_vals):
            if np.isfinite(base_v) and np.isfinite(ch) and base_v > 0:
                rel.append(100.0 * float(ch) / float(base_v))
            else:
                rel.append(np.nan)
        out[f"vs_{prefix}_rel_change_pct"] = pd.Series(rel, dtype=float)
        summaries = _summaries_from_points(patient_ids, maps[meas])
        out[f"vs_{prefix}_slope_per_day"] = summaries["slope"]
        out[f"vs_{prefix}_median"] = summaries["median"]
        if prefix == "weight":
            out["vs_weight_min"] = summaries["min"]
            out["vs_weight_max"] = summaries["max"]
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def _build_qol_block(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    legacy_long: pd.DataFrame,
    block: str,
) -> pd.DataFrame:
    if block == BLOCK_QS1:
        legacy_cols = [
            "qs1_global_health_baseline",
            "qs1_global_health_latest",
            "qs1_global_health_change",
            "qs1_function_baseline",
            "qs1_function_latest",
            "qs1_function_change",
            "qs1_symptom_burden_baseline",
            "qs1_symptom_burden_latest",
            "qs1_symptom_burden_change",
        ]
        spec_defs = [
            ("qs1_global_health", "SCORE1", "better"),
            ("qs1_function", "SCORE2", "better"),
            ("qs1_symptom_burden", "SCORE3", "worse"),
        ]
        table = "QS1"
    else:
        legacy_cols = [
            "qs2_symptoms_baseline",
            "qs2_symptoms_latest",
            "qs2_symptoms_change",
            "qs2_function_baseline",
            "qs2_function_latest",
            "qs2_function_change",
        ]
        spec_defs = [
            ("qs2_symptoms", "SCORE4", "worse"),
            ("qs2_function", "SCORE5", "better"),
        ]
        table = "QS2"
    out: dict[str, Any] = {name: legacy_long[name].reset_index(drop=True) for name in legacy_cols}
    for prefix, score_col, direction in spec_defs:
        points = _day_series_map(supp[table], "QSDAY", score_col, "continuous_median")
        summaries = _summaries_from_points(patient_ids, points)
        if direction == "better":
            out[f"{prefix}_worst"] = summaries["min"]
            out[f"{prefix}_best"] = summaries["max"]
        else:
            out[f"{prefix}_worst"] = summaries["max"]
            out[f"{prefix}_best"] = summaries["min"]
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def _build_ecg_block(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    legacy_long: pd.DataFrame,
) -> pd.DataFrame:
    legacy_cols = [
        "ecg_qtcftime_baseline",
        "ecg_qtcftime_latest",
        "ecg_qtcftime_change",
        "ecg_qtinterv_baseline",
        "ecg_qtinterv_latest",
        "ecg_qtinterv_change",
        "ecg_qtc_category_baseline",
        "ecg_qtc_category_latest",
        "ecg_rrinterv_baseline",
        "ecg_rrinterv_latest",
        "ecg_rrinterv_change",
        "ecg_egheartrat_baseline",
        "ecg_egheartrat_latest",
        "ecg_egheartrat_change",
    ]
    out: dict[str, Any] = {name: legacy_long[name].reset_index(drop=True) for name in legacy_cols}
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def _canonical_group_key(
    class_series: pd.Series,
    start_series: pd.Series,
) -> pd.Series:
    class_text = class_series.astype(object).where(class_series.notna(), "__BLANK__").astype(str)
    start_num = pd.to_numeric(start_series, errors="coerce")
    start_text = [
        f"{v:.10g}" if pd.notna(v) and np.isfinite(float(v)) else "__BLANK__"
        for v in start_num
    ]
    return class_text + "|" + pd.Series(start_text, index=class_series.index, dtype=object)


def _group_status(values: Sequence[Any], *, allow_blank_conflict: bool = True) -> tuple[str | None, bool]:
    """Return (unambiguous value or None, conflict flag)."""

    normalized: list[str | None] = []
    for v in values:
        if pd.isna(v):
            normalized.append(None)
        else:
            text = str(v).strip()
            normalized.append(text if text else None)
    nonblank = {v for v in normalized if v is not None}
    has_blank = any(v is None for v in normalized)
    if len(nonblank) == 0:
        return None, False
    if len(nonblank) > 1:
        return None, True
    # Single distinct nonblank value.
    if allow_blank_conflict and has_blank and len(normalized) > 1:
        return None, True
    return next(iter(nonblank)), False


def _build_prior_med_block(
    patient_ids: Sequence[str],
    table_df: pd.DataFrame,
) -> pd.DataFrame:
    n = len(patient_ids)
    cols = {
        "classes": {f"priormed_class_{i}": [np.nan] * n for i in range(1, 7)},
    }
    arrays: dict[str, list[float]] = {
        "priormed_class_1": [np.nan] * n,
        "priormed_class_2": [np.nan] * n,
        "priormed_class_3": [np.nan] * n,
        "priormed_class_4": [np.nan] * n,
        "priormed_class_5": [np.nan] * n,
        "priormed_class_6": [np.nan] * n,
        "priormed_recorded_class_count": [np.nan] * n,
        "priormed_setting_adjuvant": [np.nan] * n,
        "priormed_setting_neoadjuvant": [np.nan] * n,
        "priormed_setting_other": [np.nan] * n,
        "priormed_response_favorable": [np.nan] * n,
        "priormed_response_progression": [np.nan] * n,
        "priormed_response_stable": [np.nan] * n,
        "priormed_reason_progression_induced": [np.nan] * n,
        "priormed_valid_duration_max_days": [np.nan] * n,
        "priormed_valid_duration_median_days": [np.nan] * n,
        "priormed_days_since_latest_known_end": [np.nan] * n,
        "priormed_days_since_earliest_known_start": [np.nan] * n,
    }
    by_patient: dict[str, list[dict[str, Any]]] = {}
    if len(table_df) > 0:
        cls = _parse_code(table_df["PTMEDNAM"], "PTMEDNAM", {str(i) for i in range(1, 7)}, allow_blank=False)
        start = _parse_day_prior(table_df["PTMEDSTARTDAY"], "PTMEDSTARTDAY")
        end = _parse_day_prior(table_df["PTMEDENDDAY"], "PTMEDENDDAY")
        setting = _parse_code(table_df["PTMEDSET"], "PTMEDSET", {"1", "2", "3"})
        resp = _parse_code(table_df["PTMEDBRESP"], "PTMEDBRESP", {"1", "2", "3", "4"})
        reason = _parse_code(table_df["PTMEDREAS"], "PTMEDREAS", {"1", "2"})
        for i in range(len(table_df)):
            pid = str(table_df["USUBJID"].iloc[i])
            by_patient.setdefault(pid, []).append(
                {
                    "class": str(cls.iloc[i]),
                    "start": float(start.iloc[i]) if pd.notna(start.iloc[i]) else np.nan,
                    "end": float(end.iloc[i]) if pd.notna(end.iloc[i]) else np.nan,
                    "setting": setting.iloc[i],
                    "resp": resp.iloc[i],
                    "reason": reason.iloc[i],
                    "row_index": i,
                }
            )
    for idx, pid in enumerate(patient_ids):
        rows = by_patient.get(pid, [])
        if not rows:
            continue
        classes = {str(r["class"]) for r in rows}
        for i in range(1, 7):
            arrays[f"priormed_class_{i}"][idx] = 1.0 if str(i) in classes else 0.0
        arrays["priormed_recorded_class_count"][idx] = float(len(classes))
        # Candidate-key groups: (class, start token).
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            token = f"{r['class']}|" + (
                f"{r['start']:.10g}" if np.isfinite(r["start"]) else "__BLANK__"
            )
            groups.setdefault(token, []).append(r)
        # Unambiguous setting/response/reason per group.
        setting_known: list[str] = []
        resp_known: list[str] = []
        reason_known: list[str] = []
        start_days: list[float] = []
        end_days: list[float] = []
        valid_durations: list[float] = []
        for grp in groups.values():
            # start is in candidate key; use numeric start only when all group rows share it.
            start_nums = [float(r["start"]) for r in grp if np.isfinite(r["start"])]
            s_val_num = (
                start_nums[0]
                if len(start_nums) == len(grp) and len(set(start_nums)) == 1
                else None
            )
            # use explicit per-row start values for earliest start evidence.
            for r in grp:
                if np.isfinite(r["start"]):
                    start_days.append(float(r["start"]))
            setting_val, _ = _group_status([r["setting"] for r in grp], allow_blank_conflict=True)
            if setting_val is not None:
                setting_known.append(setting_val)
            resp_val, _ = _group_status([r["resp"] for r in grp], allow_blank_conflict=True)
            if resp_val is not None:
                resp_known.append(resp_val)
            reason_val, _ = _group_status([r["reason"] for r in grp], allow_blank_conflict=True)
            if reason_val is not None:
                reason_known.append(reason_val)
            # Endpoints must be identical nonblank across all group rows to be usable.
            end_raw = [r["end"] for r in grp]
            if all(np.isfinite(v) for v in end_raw) and len(set(float(v) for v in end_raw)) == 1:
                end_val = float(end_raw[0])
                end_days.append(end_val)
                if s_val_num is not None:
                    duration = end_val - float(s_val_num)
                    if duration >= 0:
                        valid_durations.append(duration)
        if setting_known:
            arrays["priormed_setting_adjuvant"][idx] = 1.0 if "1" in setting_known else 0.0
            arrays["priormed_setting_neoadjuvant"][idx] = 1.0 if "2" in setting_known else 0.0
            arrays["priormed_setting_other"][idx] = 1.0 if "3" in setting_known else 0.0
        if resp_known:
            arrays["priormed_response_favorable"][idx] = 1.0 if any(v in {"1", "2"} for v in resp_known) else 0.0
            arrays["priormed_response_progression"][idx] = 1.0 if "4" in resp_known else 0.0
            arrays["priormed_response_stable"][idx] = 1.0 if "3" in resp_known else 0.0
        if reason_known:
            arrays["priormed_reason_progression_induced"][idx] = 1.0 if "1" in reason_known else 0.0
        if valid_durations:
            arrays["priormed_valid_duration_max_days"][idx] = float(max(valid_durations))
            arrays["priormed_valid_duration_median_days"][idx] = float(np.median(valid_durations))
        if end_days:
            arrays["priormed_days_since_latest_known_end"][idx] = -float(max(end_days))
        if start_days:
            arrays["priormed_days_since_earliest_known_start"][idx] = -float(min(start_days))
    return pd.DataFrame(arrays, index=pd.RangeIndex(n))


def _build_prior_rad_block(
    patient_ids: Sequence[str],
    table_df: pd.DataFrame,
) -> pd.DataFrame:
    n = len(patient_ids)
    feature_names = [
        "priorrad_recorded_start_day_count",
        "priorrad_distinct_location_count",
        "priorrad_multiple_recorded_locations",
        "priorrad_setting_adjuvant",
        "priorrad_setting_neoadjuvant",
        "priorrad_setting_other",
        "priorrad_location_1",
        "priorrad_location_2",
        "priorrad_location_3",
        "priorrad_location_4",
        "priorrad_location_5",
        "priorrad_location_6",
        "priorrad_valid_duration_max_days",
        "priorrad_valid_duration_median_days",
        "priorrad_days_since_latest_known_end",
        "priorrad_days_since_earliest_known_start",
    ]
    arrays: dict[str, list[float]] = {name: [np.nan] * n for name in feature_names}
    by_patient: dict[str, list[dict[str, Any]]] = {}
    if len(table_df) > 0:
        start = _parse_day_prior(table_df["RADIOSTARTDAY"], "RADIOSTARTDAY")
        end = _parse_day_prior(table_df["RADIOENDDAY"], "RADIOENDDAY")
        setting = _parse_code(table_df["RADIOSET"], "RADIOSET", {"1", "2", "3"})
        loc = _parse_code(table_df["RADIOLOC"], "RADIOLOC", {str(i) for i in range(1, 7)})
        for i in range(len(table_df)):
            pid = str(table_df["USUBJID"].iloc[i])
            by_patient.setdefault(pid, []).append(
                {
                    "start": float(start.iloc[i]) if pd.notna(start.iloc[i]) else np.nan,
                    "end": float(end.iloc[i]) if pd.notna(end.iloc[i]) else np.nan,
                    "setting": setting.iloc[i],
                    "loc": loc.iloc[i],
                }
            )
    for idx, pid in enumerate(patient_ids):
        rows = by_patient.get(pid, [])
        if not rows:
            continue
        starts = [r["start"] for r in rows if np.isfinite(r["start"])]
        ends = [r["end"] for r in rows if np.isfinite(r["end"])]
        locs = {str(r["loc"]) for r in rows if pd.notna(r["loc"])}
        if starts:
            arrays["priorrad_recorded_start_day_count"][idx] = float(len(set(starts)))
        if locs:
            arrays["priorrad_distinct_location_count"][idx] = float(len(locs))
            arrays["priorrad_multiple_recorded_locations"][idx] = 1.0 if len(locs) >= 2 else 0.0
            for i in range(1, 7):
                arrays[f"priorrad_location_{i}"][idx] = 1.0 if str(i) in locs else 0.0
        # Setting per same-start-day group; conflicting/blank group is ambiguous.
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            token = f"{r['start']:.10g}" if np.isfinite(r["start"]) else "__BLANK__"
            groups.setdefault(token, []).append(r)
        setting_known: list[str] = []
        for grp in groups.values():
            val, _ = _group_status([r["setting"] for r in grp], allow_blank_conflict=True)
            if val is not None:
                setting_known.append(val)
        if setting_known:
            arrays["priorrad_setting_adjuvant"][idx] = 1.0 if "1" in setting_known else 0.0
            arrays["priorrad_setting_neoadjuvant"][idx] = 1.0 if "2" in setting_known else 0.0
            arrays["priorrad_setting_other"][idx] = 1.0 if "3" in setting_known else 0.0
        durations: list[float] = []
        for r in rows:
            if np.isfinite(r["start"]) and np.isfinite(r["end"]):
                d = float(r["end"]) - float(r["start"])
                if d >= 0:
                    durations.append(d)
        if durations:
            arrays["priorrad_valid_duration_max_days"][idx] = float(max(durations))
            arrays["priorrad_valid_duration_median_days"][idx] = float(np.median(durations))
        if ends:
            arrays["priorrad_days_since_latest_known_end"][idx] = -float(max(ends))
        if starts:
            arrays["priorrad_days_since_earliest_known_start"][idx] = -float(min(starts))
    return pd.DataFrame(arrays, index=pd.RangeIndex(n))


def _build_prior_sur_block(
    patient_ids: Sequence[str],
    table_df: pd.DataFrame,
) -> pd.DataFrame:
    n = len(patient_ids)
    feature_names = [
        "priorsurgery_recorded_day_count",
        "priorsurgery_days_since_latest_surgery",
        "priorsurgery_residual_no_disease",
        "priorsurgery_residual_yes_disease",
        "priorsurgery_residual_not_applicable_98",
        "priorsurgery_residual_unknown_99",
    ]
    arrays: dict[str, list[float]] = {name: [np.nan] * n for name in feature_names}
    by_patient: dict[str, list[dict[str, Any]]] = {}
    if len(table_df) > 0:
        day = _parse_day_prior(table_df["SURGERYDAY"], "SURGERYDAY")
        res = _parse_code(table_df["SURGERYRESIDIS"], "SURGERYRESIDIS", {"0", "1", "98", "99"})
        for i in range(len(table_df)):
            pid = str(table_df["USUBJID"].iloc[i])
            by_patient.setdefault(pid, []).append(
                {
                    "day": float(day.iloc[i]) if pd.notna(day.iloc[i]) else np.nan,
                    "res": res.iloc[i],
                }
            )
    for idx, pid in enumerate(patient_ids):
        rows = by_patient.get(pid, [])
        if not rows:
            continue
        days = [r["day"] for r in rows if np.isfinite(r["day"])]
        if days:
            arrays["priorsurgery_recorded_day_count"][idx] = float(len(set(days)))
            arrays["priorsurgery_days_since_latest_surgery"][idx] = -float(max(days))
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            token = f"{r['day']:.10g}" if np.isfinite(r["day"]) else "__BLANK__"
            groups.setdefault(token, []).append(r)
        known_codes: list[str] = []
        for grp in groups.values():
            vals = [r["res"] for r in grp]
            # All rows in same-day group must have identical nonblank code.
            if any(pd.isna(v) for v in vals):
                continue
            distinct = {str(v) for v in vals}
            if len(distinct) != 1:
                continue
            known_codes.append(next(iter(distinct)))
        if known_codes:
            arrays["priorsurgery_residual_no_disease"][idx] = 1.0 if "0" in known_codes else 0.0
            arrays["priorsurgery_residual_yes_disease"][idx] = 1.0 if "1" in known_codes else 0.0
            arrays["priorsurgery_residual_not_applicable_98"][idx] = 1.0 if "98" in known_codes else 0.0
            arrays["priorsurgery_residual_unknown_99"][idx] = 1.0 if "99" in known_codes else 0.0
    return pd.DataFrame(arrays, index=pd.RangeIndex(n))


def _build_safety_block(main_source: pd.DataFrame) -> pd.DataFrame:
    def numeric_col(col: str) -> pd.Series:
        return _parse_numeric(main_source[col], col)

    def detail_matrix(columns: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        parsed = pd.DataFrame(
            {col: pd.to_numeric(_clean_strings(main_source[col]), errors="coerce") for col in columns}
        )
        # Validate no nonnumeric nonblank.
        for col in columns:
            raw = _clean_strings(main_source[col])
            bad = raw.notna() & parsed[col].isna()
            if bool(bad.any()):
                raise M5FeatureFactoryError(f"{col} contains non-numeric nonblank values")
        nonblank = pd.DataFrame({col: _clean_strings(main_source[col]).notna() for col in columns})
        return parsed, nonblank

    sae_count = numeric_col("SAECOUNT")
    soc_parsed, soc_nonblank = detail_matrix(SAESOC_COLUMNS)
    hlg_parsed, hlg_nonblank = detail_matrix(SAEHLG_COLUMNS)
    sae_detail_any = ((soc_parsed > 0).any(axis=1)) | ((hlg_parsed > 0).any(axis=1))
    sae_any_nonblank = soc_nonblank.any(axis=1) | hlg_nonblank.any(axis=1)

    ctc_count = numeric_col("CTCCOUNT")
    ctc_soc_parsed, _ = detail_matrix(CTCSOC_COLUMNS)
    ctc_hlg_parsed, _ = detail_matrix(CTCHLG_COLUMNS)
    ctc_detail_any = ((ctc_soc_parsed > 0).any(axis=1)) | ((ctc_hlg_parsed > 0).any(axis=1))
    ctc_hlg_any = (ctc_hlg_parsed > 0).any(axis=1)

    out = {
        "sae_count_total": sae_count,
        "sae_soc_nonzero_slot_count": (soc_parsed > 0).sum(axis=1).astype(float),
        "sae_hlg_nonzero_slot_count": (hlg_parsed > 0).sum(axis=1).astype(float),
        "sae_detail_any_nonzero": sae_detail_any.astype(float),
        "sae_count_positive_without_nonzero_detail": (
            (sae_count > 0) & (~sae_detail_any)
        ).astype(float),
        "sae_count_positive_with_all_detail_blank": (
            (sae_count > 0) & (~sae_any_nonblank)
        ).astype(float),
        "ctc_count_total": ctc_count,
        "ctc_soc_nonzero_slot_count": (ctc_soc_parsed > 0).sum(axis=1).astype(float),
        "ctc_hlg_nonzero_slot_count": (ctc_hlg_parsed > 0).sum(axis=1).astype(float),
        "ctc_detail_any_nonzero": ctc_detail_any.astype(float),
        "ctc_count_positive_without_nonzero_detail": (
            (ctc_count > 0) & (~ctc_detail_any)
        ).astype(float),
        "ctc_count_positive_without_hlg_nonzero": (
            (ctc_count > 0) & (~ctc_hlg_any)
        ).astype(float),
    }
    return pd.DataFrame(out, index=pd.RangeIndex(len(main_source)))


def _build_mh_block(main_source: pd.DataFrame) -> pd.DataFrame:
    def numeric_col(col: str) -> pd.Series:
        return _parse_numeric(main_source[col], col)

    def parsed_detail(columns: Sequence[str]) -> pd.DataFrame:
        parsed = pd.DataFrame(
            {col: pd.to_numeric(_clean_strings(main_source[col]), errors="coerce") for col in columns}
        )
        return parsed

    mh_count = numeric_col("MHCOUNT")
    soc = parsed_detail(MHSOC_COLUMNS)
    hlg = parsed_detail(MHHLG_COLUMNS)
    any_nonzero = ((soc > 0).any(axis=1)) | ((hlg > 0).any(axis=1))
    hlg_any = (hlg > 0).any(axis=1)
    out = {
        "mh_count_total": mh_count,
        "mh_soc_nonzero_slot_count": (soc > 0).sum(axis=1).astype(float),
        "mh_hlg_nonzero_slot_count": (hlg > 0).sum(axis=1).astype(float),
        "mh_detail_any_nonzero": any_nonzero.astype(float),
        "mh_count_positive_without_any_nonzero_detail": (
            (mh_count > 0) & (~any_nonzero)
        ).astype(float),
        "mh_count_positive_without_hlg_nonzero": (
            (mh_count > 0) & (~hlg_any)
        ).astype(float),
    }
    return pd.DataFrame(out, index=pd.RangeIndex(len(main_source)))


def _build_cm_block(main_source: pd.DataFrame) -> pd.DataFrame:
    cm_count = _parse_numeric(main_source["CMCOUNT"], "CMCOUNT")
    parsed = pd.DataFrame(
        {col: pd.to_numeric(_clean_strings(main_source[col]), errors="coerce") for col in CMATC_COLUMNS}
    )
    return pd.DataFrame(
        {
            "cm_count_total": cm_count,
            "cm_atc_nonzero_slot_count": (parsed > 0).sum(axis=1).astype(float),
        },
        index=pd.RangeIndex(len(main_source)),
    )


def _build_acquisition_block(
    patient_ids: Sequence[str],
    supp: Mapping[str, pd.DataFrame],
    per_patient_main: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    n = len(patient_ids)
    id_to_idx = {pid: i for i, pid in enumerate(patient_ids)}
    arrays: dict[str, list[float]] = {}
    day_cols = {
        "ecg": ("ECG", "ECGDAY"),
        "ecog": ("ECOG", "ECOGDAY"),
        "vs": ("VS", "VSTESTDAY"),
        "qs1": ("QS1", "QSDAY"),
        "qs2": ("QS2", "QSDAY"),
    }
    for table, (upper, day_col) in day_cols.items():
        present = [0.0] * n
        counts = [0.0] * n
        distinct = [0.0] * n
        first = [np.nan] * n
        last = [np.nan] * n
        span = [np.nan] * n
        frame = supp[upper]
        if len(frame) > 0:
            days = _parse_day_prior(frame[day_col], day_col)
            work = pd.DataFrame(
                {
                    "pid": frame["USUBJID"].astype(str).to_numpy(),
                    "day": days.to_numpy(dtype=float),
                }
            )
            for pid, sub in work.groupby("pid", sort=False):
                if pid not in id_to_idx:
                    continue
                i = id_to_idx[str(pid)]
                present[i] = 1.0
                counts[i] = float(len(sub))
                known = sub["day"].dropna()
                if len(known) > 0:
                    distinct[i] = float(known.nunique())
                    first[i] = float(known.min())
                    last[i] = float(known.max())
                    span[i] = float(known.max() - known.min())
        arrays[f"acq_{table}_table_present"] = present
        arrays[f"acq_{table}_record_count"] = counts
        arrays[f"acq_{table}_distinct_observed_day_count"] = distinct
        arrays[f"acq_{table}_first_observed_day"] = first
        arrays[f"acq_{table}_last_observed_day"] = last
        arrays[f"acq_{table}_observed_day_span"] = span
    for table, upper in (("priormed", "PriorMED"), ("priorrad", "PriorRAD"), ("priorsur", "PriorSUR")):
        present = [0.0] * n
        counts = [0.0] * n
        frame = supp[upper]
        if len(frame) > 0:
            for pid, sub in frame.groupby(frame["USUBJID"].astype(str), sort=False):
                if pid not in id_to_idx:
                    continue
                i = id_to_idx[str(pid)]
                present[i] = 1.0
                counts[i] = float(len(sub))
        arrays[f"acq_{table}_table_present"] = present
        arrays[f"acq_{table}_record_count"] = counts

    conflict_names = [
        "acq_priormed_conflicting_end_group_count",
        "acq_priormed_ambiguous_response_group_count",
        "acq_priormed_ambiguous_reason_group_count",
        "acq_priormed_ambiguous_setting_group_count",
        "acq_priormed_negative_duration_group_count",
        "acq_priorrad_conflicting_end_group_count",
        "acq_priorrad_conflicting_setting_group_count",
        "acq_priorrad_negative_duration_row_count",
        "acq_priorsur_conflicting_residual_group_count",
    ]
    for name in conflict_names:
        arrays[name] = [0.0] * n

    # PriorMED group conflicts and invalid durations.
    pm = supp["PriorMED"]
    if len(pm) > 0:
        cls = _parse_code(pm["PTMEDNAM"], "PTMEDNAM", {str(i) for i in range(1, 7)}, allow_blank=False)
        start = _parse_day_prior(pm["PTMEDSTARTDAY"], "PTMEDSTARTDAY")
        end = _parse_day_prior(pm["PTMEDENDDAY"], "PTMEDENDDAY")
        resp = _parse_code(pm["PTMEDBRESP"], "PTMEDBRESP", {"1", "2", "3", "4"})
        reason = _parse_code(pm["PTMEDREAS"], "PTMEDREAS", {"1", "2"})
        setting = _parse_code(pm["PTMEDSET"], "PTMEDSET", {"1", "2", "3"})
        keys = _canonical_group_key(cls, start)
        work = pd.DataFrame(
            {
                "pid": pm["USUBJID"].astype(str).to_numpy(),
                "key": keys.to_numpy(),
                "start": start.to_numpy(dtype=float),
                "end": end.to_numpy(dtype=float),
                "resp": resp.to_numpy(dtype=object),
                "reason": reason.to_numpy(dtype=object),
                "setting": setting.to_numpy(dtype=object),
            }
        )
        for (pid, _key), grp in work.groupby(["pid", "key"], sort=False):
            if pid not in id_to_idx:
                continue
            i = id_to_idx[str(pid)]
            # Ambiguous end if not all rows share identical nonblank end value (all blank is unavailable, not conflict).
            end_vals = list(grp["end"])
            nonblank_end = {float(v) for v in end_vals if np.isfinite(float(v))}
            has_blank_end = any(not np.isfinite(float(v)) for v in end_vals)
            if len(nonblank_end) > 1 or (len(nonblank_end) == 1 and has_blank_end and len(end_vals) > 1):
                arrays["acq_priormed_conflicting_end_group_count"][i] += 1.0
            elif len(nonblank_end) == 1:
                e = next(iter(nonblank_end))
                s_vals = [float(v) for v in grp["start"] if np.isfinite(float(v))]
                if s_vals and e - min(s_vals) < 0:
                    arrays["acq_priormed_negative_duration_group_count"][i] += 1.0
            for field, out_name in (
                ("resp", "acq_priormed_ambiguous_response_group_count"),
                ("reason", "acq_priormed_ambiguous_reason_group_count"),
                ("setting", "acq_priormed_ambiguous_setting_group_count"),
            ):
                vals = [str(v).strip() for v in grp[field] if pd.notna(v) and str(v).strip() != ""]
                if len(set(vals)) > 1:
                    arrays[out_name][i] += 1.0

    # PriorRAD group conflicts.
    pr = supp["PriorRAD"]
    if len(pr) > 0:
        start = _parse_day_prior(pr["RADIOSTARTDAY"], "RADIOSTARTDAY")
        end = _parse_day_prior(pr["RADIOENDDAY"], "RADIOENDDAY")
        setting = _parse_code(pr["RADIOSET"], "RADIOSET", {"1", "2", "3"})
        work = pd.DataFrame(
            {
                "pid": pr["USUBJID"].astype(str).to_numpy(),
                "start": start.to_numpy(dtype=float),
                "end": end.to_numpy(dtype=float),
                "setting": setting.to_numpy(dtype=object),
            }
        )
        start_token = [
            f"{float(v):.10g}" if np.isfinite(float(v)) else "__BLANK__"
            for v in work["start"]
        ]
        work["group"] = start_token
        for (pid, _g), grp in work.groupby(["pid", "group"], sort=False):
            if pid not in id_to_idx:
                continue
            i = id_to_idx[str(pid)]
            end_vals = [float(v) for v in grp["end"]]
            known = {v for v in end_vals if np.isfinite(v)}
            has_blank = any(not np.isfinite(v) for v in end_vals)
            if len(known) > 1 or (len(known) == 1 and has_blank):
                arrays["acq_priorrad_conflicting_end_group_count"][i] += 1.0
            setting_vals = [grp["setting"].iloc[j] for j in range(len(grp))]
            nonblank = [str(v).strip() for v in setting_vals if pd.notna(v) and str(v).strip() != ""]
            has_blank_set = any(pd.isna(v) or str(v).strip() == "" for v in setting_vals)
            if len(set(nonblank)) > 1 or (len(set(nonblank)) == 1 and has_blank_set and len(setting_vals) > 1):
                arrays["acq_priorrad_conflicting_setting_group_count"][i] += 1.0
            for s_v, e_v in zip(grp["start"], grp["end"]):
                if np.isfinite(float(s_v)) and np.isfinite(float(e_v)) and float(e_v) < float(s_v):
                    arrays["acq_priorrad_negative_duration_row_count"][i] += 1.0

    # PriorSUR same-day residual conflicts.
    ps = supp["PriorSUR"]
    if len(ps) > 0:
        day = _parse_day_prior(ps["SURGERYDAY"], "SURGERYDAY")
        res = _parse_code(ps["SURGERYRESIDIS"], "SURGERYRESIDIS", {"0", "1", "98", "99"})
        work = pd.DataFrame(
            {
                "pid": ps["USUBJID"].astype(str).to_numpy(),
                "day": day.to_numpy(dtype=float),
                "res": res.to_numpy(dtype=object),
            }
        )
        group_token = [
            f"{float(v):.10g}" if np.isfinite(float(v)) else "__BLANK__"
            for v in work["day"]
        ]
        work["group"] = group_token
        for (pid, _g), grp in work.groupby(["pid", "group"], sort=False):
            if pid not in id_to_idx:
                continue
            i = id_to_idx[str(pid)]
            vals = list(grp["res"])
            # Conflict if any blank present or >1 distinct nonblank code.
            nonblank = [str(v).strip() for v in vals if pd.notna(v) and str(v).strip() != ""]
            has_blank = any(pd.isna(v) or str(v).strip() == "" for v in vals)
            if has_blank or len(set(nonblank)) > 1:
                arrays["acq_priorsur_conflicting_residual_group_count"][i] += 1.0

    return pd.DataFrame(arrays, index=pd.RangeIndex(n))


def _build_legacy_shared_longitudinal(
    patient_ids: Sequence[str],
    legacy_supp: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    return _build_longitudinal_features(legacy_supp, patient_ids)


def _legacy_longitudinal_tables(supplementary_sources: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # M4 longitudinal builder reads only the five approved columns/tables; ignore extra M5 tables/columns.
    return {
        table: supplementary_sources[table].loc[:, list(LONGITUDINAL_COLUMNS[table])]
        for table in LONGITUDINAL_COLUMNS
    }


def _space_names_for_features(
    blocks: Sequence[str],
    specs: Mapping[str, M5FeatureSpec],
    feature_names: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    # Compute named spaces containing each feature from its blocks/subset.
    out: dict[str, list[str]] = {name: [] for name in feature_names}
    block_set = set(blocks)
    for space_name, meta in M5_SPACES.items():
        space_blocks = set(meta["blocks"])
        if not set(blocks).issubset(space_blocks) and not space_blocks.issubset(set(blocks)):
            # only deterministic exact named spaces match exact block set
            pass
        if space_blocks == block_set:
            for name in feature_names:
                out[name].append(space_name)
    return {name: tuple(sorted(v)) for name, v in out.items()}


def _finalize_m5_feature_frame(
    frame: pd.DataFrame,
    block_list: Sequence[str],
    restricted: bool,
    feature_space: str | None,
    patient_ids: Sequence[str],
    all_specs: Mapping[str, M5FeatureSpec],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Validate columns & metadata coverage.
    if frame.shape[0] != len(patient_ids):
        raise M5FeatureFactoryError("M5 feature matrix row count mismatch")
    if len(set(frame.columns)) != len(frame.columns):
        raise M5FeatureFactoryError("M5 feature matrix contains duplicate columns")
    for column in frame.columns:
        if column not in all_specs:
            raise M5FeatureFactoryError(f"M5 feature lacks documented metadata: {column}")
    assert_no_forbidden_feature_columns(frame.columns)
    # Enforce acquisition restriction: restricted space must contain no acquisition-sensitive raw feature.
    acquisition_sensitive_features = sorted(
        c for c in frame.columns if all_specs[c].acquisition_sensitive
    )
    if restricted and acquisition_sensitive_features:
        raise M5FeatureFactoryError(
            "Acquisition-sensitive features cannot enter a restricted feature space: "
            + ", ".join(acquisition_sensitive_features)
        )
    # JSON-serializable metadata.
    feature_blocks = {}
    feature_specs_payload = {}
    for column in frame.columns:
        spec = all_specs[column]
        # Record blocks actually selected (a feature belongs to one block).
        feature_blocks[column] = spec.blocks[0]
        feature_specs_payload[column] = {
            "feature_spaces": list(
                _space_names_for_features(block_list, all_specs, frame.columns).get(column, ())
            ),
            "blocks": list(spec.blocks),
            "source_table": spec.source_table,
            "source_columns": list(spec.source_columns),
            "raw_kind": spec.raw_kind,
            "units_semantics": spec.units_semantics,
            "direction_semantics": spec.direction_semantics,
            "construction": spec.construction,
            "temporal_eligibility": spec.temporal_eligibility,
            "missingness_handling": spec.missingness_handling,
            "support_requirements": spec.support_requirements,
            "duplicate_policy": spec.duplicate_policy,
            "cross_domain_applicability": spec.cross_domain_applicability,
            "acquisition_proxy_class": spec.acquisition_proxy_class,
            "acquisition_sensitive": spec.acquisition_sensitive,
            "version": spec.version,
        }
    manifest = {
        "schema_version": M5_FEATURE_MANIFEST_VERSION,
        "factory_version": M5_FEATURE_FACTORY_VERSION,
        "feature_space": feature_space or "CUSTOM_BLOCKS:" + "+".join(block_list),
        "blocks": list(block_list),
        "acquisition_restricted": restricted,
        "feature_count": int(frame.shape[1]),
        "raw_feature_columns": list(frame.columns),
        "feature_blocks": feature_blocks,
        "acquisition_sensitive_features": acquisition_sensitive_features,
        "feature_specs": feature_specs_payload,
        "one_row_per_patient": int(frame.shape[0]) == len(patient_ids),
    }
    return frame.reset_index(drop=True), manifest


def _build_m5_feature_frame(
    sources: M5SharedFeatureSources,
    feature_space: str | None = None,
    *,
    blocks: Sequence[str] | None = None,
    acquisition_restricted: bool | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Shared deterministic feature construction for labeled and unlabeled sources."""

    if not isinstance(sources, M5SharedFeatureSources):
        raise M5FeatureFactoryError("Feature sources must be M5FeatureSources or M5InferenceSources")
    patient_ids = list(sources.alignment.patient_ids)
    main = sources.main_source
    if list(main["USUBJID"].astype(str)) != patient_ids:
        raise M5FeatureFactoryError("FeatureSources main_source alignment differs from patient identifiers")
    if feature_space is not None and feature_space not in M5_SPACES:
        raise M5FeatureFactoryError(f"Unknown M5 feature space: {feature_space}")
    if blocks is None:
        if feature_space is None:
            raise M5FeatureFactoryError("Either feature_space or blocks must be supplied")
        space_meta = M5_SPACES[feature_space]
        block_list = list(space_meta["blocks"])
        default_restricted = bool(space_meta["acquisition_restricted"])
    else:
        block_list = [str(b) for b in blocks]
        default_restricted = not any(b in ACQUISITION_SENSITIVE_BLOCKS for b in block_list)
        if feature_space is not None:
            # Explicit blocks override named block set; still validate known blocks.
            pass
    for block in block_list:
        if block not in M5_BLOCKS and block != BLOCK_LEGACY_SHARED_LONGITUDINAL:
            raise M5FeatureFactoryError(f"Unknown M5 feature block: {block}")
    if len(set(block_list)) != len(block_list):
        raise M5FeatureFactoryError("Duplicate feature blocks requested")
    restricted = default_restricted if acquisition_restricted is None else bool(acquisition_restricted)
    all_specs = m5_feature_specs()

    # Legacy exact paths preserve M4 column order/definitions exactly.
    if block_list == [BLOCK_CLINICAL_BASELINE] and not any(
        b in block_list for b in (BLOCK_CLINICAL_ENHANCEMENTS,)
    ):
        base_frame = _build_baseline_features(main)
        legacy_order = list(BASELINE_FEATURE_NAMES)
        frame = pd.DataFrame({name: base_frame[name] for name in legacy_order}).reset_index(drop=True)
    elif block_list == [BLOCK_CLINICAL_BASELINE, BLOCK_LEGACY_SHARED_LONGITUDINAL]:
        base_frame = _build_baseline_features(main)
        legacy_long = _build_legacy_shared_longitudinal(
            patient_ids, _legacy_longitudinal_tables(sources.supplementary_sources)
        )
        legacy_long = legacy_long.reset_index(drop=True)
        frame = pd.concat([base_frame.reset_index(drop=True), legacy_long], axis=1)
    else:
        if BLOCK_LEGACY_SHARED_LONGITUDINAL in block_list:
            raise M5FeatureFactoryError(
                "legacy_shared_longitudinal block is only valid for exact legacy spaces"
            )
        pieces: list[pd.DataFrame] = []
        # Legacy longitudinal support for blocks that include legacy features.
        needs_legacy_long = any(
            b in {BLOCK_ECOG, BLOCK_VITALS, BLOCK_QS1, BLOCK_QS2, BLOCK_ECG} for b in block_list
        )
        legacy_long = (
            _build_legacy_shared_longitudinal(
                patient_ids, _legacy_longitudinal_tables(sources.supplementary_sources)
            ).reset_index(drop=True)
            if needs_legacy_long
            else None
        )
        if BLOCK_CLINICAL_BASELINE in block_list:
            pieces.append(_build_baseline_features(main).reset_index(drop=True))
        if BLOCK_CLINICAL_ENHANCEMENTS in block_list:
            pieces.append(_build_clinical_enhancements(main, patient_ids).reset_index(drop=True))
        if BLOCK_ECOG in block_list:
            assert legacy_long is not None
            pieces.append(_build_ecog_block(patient_ids, sources.supplementary_sources, legacy_long).reset_index(drop=True))
        if BLOCK_VITALS in block_list:
            assert legacy_long is not None
            pieces.append(_build_vitals_block(patient_ids, sources.supplementary_sources, legacy_long).reset_index(drop=True))
        if BLOCK_QS1 in block_list:
            assert legacy_long is not None
            pieces.append(_build_qol_block(patient_ids, sources.supplementary_sources, legacy_long, BLOCK_QS1).reset_index(drop=True))
        if BLOCK_QS2 in block_list:
            assert legacy_long is not None
            pieces.append(_build_qol_block(patient_ids, sources.supplementary_sources, legacy_long, BLOCK_QS2).reset_index(drop=True))
        if BLOCK_ECG in block_list:
            assert legacy_long is not None
            pieces.append(_build_ecg_block(patient_ids, sources.supplementary_sources, legacy_long).reset_index(drop=True))
        if BLOCK_PRIOR_MED in block_list:
            pieces.append(_build_prior_med_block(patient_ids, sources.supplementary_sources["PriorMED"]).reset_index(drop=True))
        if BLOCK_PRIOR_RAD in block_list:
            pieces.append(_build_prior_rad_block(patient_ids, sources.supplementary_sources["PriorRAD"]).reset_index(drop=True))
        if BLOCK_PRIOR_SUR in block_list:
            pieces.append(_build_prior_sur_block(patient_ids, sources.supplementary_sources["PriorSUR"]).reset_index(drop=True))
        if BLOCK_SAFETY in block_list:
            pieces.append(_build_safety_block(main).reset_index(drop=True))
        if BLOCK_MEDICAL_HISTORY in block_list:
            pieces.append(_build_mh_block(main).reset_index(drop=True))
        if BLOCK_CONCOMITANT_MED in block_list:
            pieces.append(_build_cm_block(main).reset_index(drop=True))
        if BLOCK_ACQUISITION in block_list:
            pieces.append(
                _build_acquisition_block(patient_ids, sources.supplementary_sources, {}).reset_index(drop=True)
            )
        frame = pd.concat(pieces, axis=1)
    return _finalize_m5_feature_frame(
        frame,
        block_list,
        restricted,
        feature_space,
        patient_ids,
        all_specs,
    )


def build_m5_feature_dataset(
    sources: M5FeatureSources,
    feature_space: str | None = None,
    *,
    blocks: Sequence[str] | None = None,
    acquisition_restricted: bool | None = None,
) -> FeatureDataset:
    """Build one-row-per-patient M5 feature matrix plus separated targets/IDs/metadata."""

    if not isinstance(sources, M5FeatureSources):
        raise M5FeatureFactoryError("build_m5_feature_dataset requires M5FeatureSources")
    frame, manifest = _build_m5_feature_frame(
        sources,
        feature_space=feature_space,
        blocks=blocks,
        acquisition_restricted=acquisition_restricted,
    )
    return FeatureDataset(
        X=frame,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        feature_space=manifest["feature_space"],
        manifest=manifest,
    )


def build_m5_inference_features(
    sources: M5InferenceSources,
    feature_space: str | None = None,
    *,
    blocks: Sequence[str] | None = None,
    acquisition_restricted: bool | None = None,
) -> InferenceFeatureMatrix:
    """Build unlabeled inference features using the exact shared M5 construction."""

    if not isinstance(sources, M5InferenceSources):
        raise M5FeatureFactoryError("build_m5_inference_features requires M5InferenceSources")
    frame, manifest = _build_m5_feature_frame(
        sources,
        feature_space=feature_space,
        blocks=blocks,
        acquisition_restricted=acquisition_restricted,
    )
    return InferenceFeatureMatrix(
        X=frame,
        alignment=sources.alignment,
        metadata=sources.metadata,
        feature_space=manifest["feature_space"],
        manifest=manifest,
    )


def _build_k01_ecog_frame(
    main_source: pd.DataFrame,
    supplementary_sources: Mapping[str, pd.DataFrame],
    patient_ids: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Authoritative locked B_ECOG frame: clinical baseline + ECOG block only."""

    block_list = [BLOCK_CLINICAL_BASELINE, BLOCK_ECOG]
    all_specs = m5_feature_specs_for_k01_blocks(block_list)
    baseline_frame = _build_baseline_features(main_source).reset_index(drop=True)
    ecog_frame = _build_ecog_block_direct(
        patient_ids, supplementary_sources
    ).reset_index(drop=True)
    frame = pd.concat([baseline_frame, ecog_frame], axis=1)
    return _finalize_m5_feature_frame(
        frame,
        block_list,
        True,
        "CUSTOM_BLOCKS:" + "+".join(block_list),
        patient_ids,
        all_specs,
    )


def build_k01_ecog_feature_dataset(sources: M5FeatureSources) -> FeatureDataset:
    """Build locked K01 development features using authoritative M5 definitions."""

    if not isinstance(sources, M5FeatureSources):
        raise M5FeatureFactoryError("build_k01_ecog_feature_dataset requires M5FeatureSources")
    frame, manifest = _build_k01_ecog_frame(
        sources.main_source,
        sources.supplementary_sources,
        list(sources.alignment.patient_ids),
    )
    return FeatureDataset(
        X=frame,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        feature_space=manifest["feature_space"],
        manifest=manifest,
    )


def build_k01_ecog_inference_features(sources: M5InferenceSources) -> InferenceFeatureMatrix:
    """Build locked K01 unlabeled inference features with the same M5 definitions."""

    if not isinstance(sources, M5InferenceSources):
        raise M5FeatureFactoryError("build_k01_ecog_inference_features requires M5InferenceSources")
    frame, manifest = _build_k01_ecog_frame(
        sources.main_source,
        sources.supplementary_sources,
        list(sources.alignment.patient_ids),
    )
    return InferenceFeatureMatrix(
        X=frame,
        alignment=sources.alignment,
        metadata=sources.metadata,
        feature_space=manifest["feature_space"],
        manifest=manifest,
    )


def block_feature_order(block: str) -> tuple[str, ...]:
    """Canonical column order produced by each block builder."""

    legacy = m4_feature_manifest(SPACE_SHARED)
    legacy_long_order = [n for n in legacy["spaces"][SPACE_SHARED] if n not in set(BASELINE_FEATURE_NAMES)]

    def _legacy_for(prefix: str) -> list[str]:
        return [n for n in legacy_long_order if n.startswith(prefix)]

    if block == BLOCK_CLINICAL_BASELINE:
        return tuple(BASELINE_FEATURE_NAMES)
    if block == BLOCK_CLINICAL_ENHANCEMENTS:
        return (
            "metastatic_site_count",
            "stage_initial_baseline_gap",
            "therapy_class_count",
            "age_group_x_metastatic",
        )
    if block == BLOCK_LEGACY_SHARED_LONGITUDINAL:
        return tuple(legacy_long_order)
    if block == BLOCK_ECOG:
        return (
            *_legacy_for("ecog_"),
            "ecog_best",
            "ecog_worst",
            "ecog_improved",
            "ecog_worsened",
        )
    if block == BLOCK_VITALS:
        order = [*_legacy_for("vs_")]
        order.extend(
            [
                "vs_bmi_baseline",
                "vs_bmi_latest",
                "vs_bmi_change",
                "vs_pulse_pressure_baseline",
                "vs_pulse_pressure_latest",
                "vs_pulse_pressure_change",
            ]
        )
        for prefix in ("hrtrate", "diabp", "sysbp", "weight"):
            order.extend(
                [
                    f"vs_{prefix}_rel_change_pct",
                    f"vs_{prefix}_slope_per_day",
                    f"vs_{prefix}_median",
                ]
            )
            if prefix == "weight":
                order.extend(["vs_weight_min", "vs_weight_max"])
        return tuple(order)
    if block == BLOCK_QS1:
        order = [*_legacy_for("qs1_")]
        for prefix in ("qs1_global_health", "qs1_function", "qs1_symptom_burden"):
            order.extend([f"{prefix}_worst", f"{prefix}_best"])
        return tuple(order)
    if block == BLOCK_QS2:
        order = [*_legacy_for("qs2_")]
        for prefix in ("qs2_symptoms", "qs2_function"):
            order.extend([f"{prefix}_worst", f"{prefix}_best"])
        return tuple(order)
    if block == BLOCK_ECG:
        return tuple(_legacy_for("ecg_"))
    if block == BLOCK_PRIOR_MED:
        return (
            "priormed_class_1",
            "priormed_class_2",
            "priormed_class_3",
            "priormed_class_4",
            "priormed_class_5",
            "priormed_class_6",
            "priormed_recorded_class_count",
            "priormed_setting_adjuvant",
            "priormed_setting_neoadjuvant",
            "priormed_setting_other",
            "priormed_response_favorable",
            "priormed_response_progression",
            "priormed_response_stable",
            "priormed_reason_progression_induced",
            "priormed_valid_duration_max_days",
            "priormed_valid_duration_median_days",
            "priormed_days_since_latest_known_end",
            "priormed_days_since_earliest_known_start",
        )
    if block == BLOCK_PRIOR_RAD:
        return (
            "priorrad_recorded_start_day_count",
            "priorrad_distinct_location_count",
            "priorrad_multiple_recorded_locations",
            "priorrad_setting_adjuvant",
            "priorrad_setting_neoadjuvant",
            "priorrad_setting_other",
            "priorrad_location_1",
            "priorrad_location_2",
            "priorrad_location_3",
            "priorrad_location_4",
            "priorrad_location_5",
            "priorrad_location_6",
            "priorrad_valid_duration_max_days",
            "priorrad_valid_duration_median_days",
            "priorrad_days_since_latest_known_end",
            "priorrad_days_since_earliest_known_start",
        )
    if block == BLOCK_PRIOR_SUR:
        return (
            "priorsurgery_recorded_day_count",
            "priorsurgery_days_since_latest_surgery",
            "priorsurgery_residual_no_disease",
            "priorsurgery_residual_yes_disease",
            "priorsurgery_residual_not_applicable_98",
            "priorsurgery_residual_unknown_99",
        )
    if block == BLOCK_SAFETY:
        return (
            "sae_count_total",
            "sae_soc_nonzero_slot_count",
            "sae_hlg_nonzero_slot_count",
            "sae_detail_any_nonzero",
            "sae_count_positive_without_nonzero_detail",
            "sae_count_positive_with_all_detail_blank",
            "ctc_count_total",
            "ctc_soc_nonzero_slot_count",
            "ctc_hlg_nonzero_slot_count",
            "ctc_detail_any_nonzero",
            "ctc_count_positive_without_nonzero_detail",
            "ctc_count_positive_without_hlg_nonzero",
        )
    if block == BLOCK_MEDICAL_HISTORY:
        return (
            "mh_count_total",
            "mh_soc_nonzero_slot_count",
            "mh_hlg_nonzero_slot_count",
            "mh_detail_any_nonzero",
            "mh_count_positive_without_any_nonzero_detail",
            "mh_count_positive_without_hlg_nonzero",
        )
    if block == BLOCK_CONCOMITANT_MED:
        return ("cm_count_total", "cm_atc_nonzero_slot_count")
    if block == BLOCK_ACQUISITION:
        order: list[str] = []
        for table in ("ecg", "ecog", "vs", "qs1", "qs2"):
            order.extend(
                [
                    f"acq_{table}_table_present",
                    f"acq_{table}_record_count",
                    f"acq_{table}_distinct_observed_day_count",
                    f"acq_{table}_first_observed_day",
                    f"acq_{table}_last_observed_day",
                    f"acq_{table}_observed_day_span",
                ]
            )
        for table in ("priormed", "priorrad", "priorsur"):
            order.extend([f"acq_{table}_table_present", f"acq_{table}_record_count"])
        order.extend(
            [
                "acq_priormed_conflicting_end_group_count",
                "acq_priormed_ambiguous_response_group_count",
                "acq_priormed_ambiguous_reason_group_count",
                "acq_priormed_ambiguous_setting_group_count",
                "acq_priormed_negative_duration_group_count",
                "acq_priorrad_conflicting_end_group_count",
                "acq_priorrad_conflicting_setting_group_count",
                "acq_priorrad_negative_duration_row_count",
                "acq_priorsur_conflicting_residual_group_count",
            ]
        )
        return tuple(order)
    raise M5FeatureFactoryError(f"Unknown block for feature order: {block}")


def m5_feature_manifest() -> dict[str, Any]:
    specs = m5_feature_specs()
    spaces: dict[str, list[str]] = {}
    for space_name, meta in M5_SPACES.items():
        if space_name == "F_CLINICAL_BASELINE":
            spaces[space_name] = list(BASELINE_FEATURE_NAMES)
        elif space_name == "F_SHARED_CORE_V1":
            spaces[space_name] = list(
                m4_feature_manifest(SPACE_SHARED)["spaces"][SPACE_SHARED]
            )
        else:
            ordered: list[str] = []
            for block in meta["blocks"]:
                ordered.extend(block_feature_order(block))
            spaces[space_name] = ordered
    # Verify every listed feature has a spec and is in a known block.
    for space_name, names in spaces.items():
        for name in names:
            if name not in specs:
                raise M5FeatureFactoryError(f"Manifest space {space_name} references unknown feature {name}")
    feature_to_spaces: dict[str, list[str]] = {name: [] for name in specs}
    for space_name, names in spaces.items():
        for name in names:
            feature_to_spaces[name].append(space_name)
    features_payload = []
    for name, spec in specs.items():
        features_payload.append(
            {
                "name": name,
                "blocks": list(spec.blocks),
                "feature_spaces": feature_to_spaces.get(name, []),
                "source_table": spec.source_table,
                "source_columns": list(spec.source_columns),
                "raw_kind": spec.raw_kind,
                "units_semantics": spec.units_semantics,
                "direction_semantics": spec.direction_semantics,
                "construction": spec.construction,
                "temporal_eligibility": spec.temporal_eligibility,
                "missingness_handling": spec.missingness_handling,
                "support_requirements": spec.support_requirements,
                "duplicate_policy": spec.duplicate_policy,
                "cross_domain_applicability": spec.cross_domain_applicability,
                "acquisition_proxy_class": spec.acquisition_proxy_class,
                "acquisition_sensitive": spec.acquisition_sensitive,
                "version": spec.version,
            }
        )
    return {
        "schema_version": M5_FEATURE_MANIFEST_VERSION,
        "factory_version": M5_FEATURE_FACTORY_VERSION,
        "status": "implemented_modular_deterministic_m5_features",
        "spaces": spaces,
        "space_feature_counts": {name: len(names) for name, names in spaces.items()},
        "space_acquisition_restricted": {
            name: bool(meta["acquisition_restricted"]) for name, meta in M5_SPACES.items()
        },
        "features": features_payload,
        "feature_count_total_unique": len(features_payload),
        "acquisition_sensitive_feature_names": sorted(
            name for name, spec in specs.items() if spec.acquisition_sensitive
        ),
        "zero_support_raw_columns_excluded_count": len(ZERO_SUPPORT_RAW_COLUMNS),
        "zero_support_raw_columns_excluded": list(ZERO_SUPPORT_RAW_COLUMNS),
        "documented_policy_notes": [
            "All temporal rules use features/source days <=99 only; negative days are prior history.",
            "QRSINTERV/PRINTERV are structurally absent in trial and are never loaded as features.",
            "Masked clinical codes (PTMEDNAM, RECSTATUS, METALOC, AEACNRIB, MedDRA/ATC slots) are never mapped.",
            "AEACNRIB is excluded from compact clinical feature blocks because its 1/2 codes are masked and lack documented clinical semantics; only collection-dependent proxies would remain.",
            "Schema has no explicit AE grade field; no grade-3+ derivation is performed; CTCCODED totals are labeled as CTC-coded adverse event counts only.",
            "Prior-history record counts are counts of recorded evidence, never confirmed numbers of treatment courses; absence of records is never proof of no prior therapy.",
            "Explicit acquisition/availability proxies (main-table safety/CTC/MH/CM columns, longitudinal row/day/presence statistics, prior-table presence/counts and conflict diagnostics) are tagged acquisition_sensitive and excluded from restricted transfer spaces.",
            "Partial record-dependent prior-history content features are documented with acquisition_proxy_class='partial_record_dependent'; they are not explicit longitudinal acquisition proxies.",
            "Patients without supplementary records are preserved; missing values are never zero-filled in the feature factory.",
        ],
    }
