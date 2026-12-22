"""Deterministic documented clinical feature factory for F_CLINICAL_BASELINE and F_SHARED_CORE_V1.

The factory produces one row per patient with validated left joins, preserves patients
without supplementary records, and physically separates the predictor matrix X from
survival targets, patient identifiers, and study metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.modeling.types import (
    FeatureDataset,
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
)
from novartis_pfs.validation.isolation import assert_no_forbidden_feature_columns

FEATURE_MANIFEST_VERSION = "m4-feature-manifest-v1"
FEATURE_FACTORY_VERSION = "m4-features-v1"
SPACE_CLINICAL = "F_CLINICAL_BASELINE"
SPACE_SHARED = "F_SHARED_CORE_V1"
FEATURE_SPACES = (SPACE_CLINICAL, SPACE_SHARED)

BASELINE_SOURCE_COLUMNS = (
    "AGEGROUP",
    "MENOSTAT",
    "ETHNIC",
    "STAGEINIT",
    "STAGEBSL",
    "STAGEINITDAY",
    "META",
    "LOC",
    "METALOC1",
    "METALOC2",
    "METALOC3",
    "METALOC4",
    "METALOC5",
    "METALOC6",
    "RECSTATUS1",
    "RECSTATUS2",
    "RECSTATUS3",
    "HISTGRAD",
    "THERAPY1",
    "THERAPY2",
    "THERAPY3",
    "THERAPY4",
)

LONGITUDINAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "ECOG": ("USUBJID", "ECOGDAY", "ECOG"),
    "ECG": (
        "USUBJID",
        "ECGDAY",
        "QTCFTIME",
        "QTINTERV",
        "QTINTERCAT",
        "RRINTERV",
        "EGHEARTRAT",
    ),
    "VS": (
        "USUBJID",
        "VSTESTDAY",
        "HRTRATE",
        "DIABP",
        "SYSBP",
        "WEIGHT",
        "HEIGHT",
    ),
    "QS1": ("USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"),
    "QS2": ("USUBJID", "QSDAY", "SCORE4", "SCORE5"),
}


class FeatureFactoryError(ValueError):
    """Invalid raw input or feature-factory contract violation."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    feature_spaces: tuple[str, ...]
    source_table: str
    source_columns: tuple[str, ...]
    raw_kind: str
    units_semantics: str
    direction_semantics: str
    construction: str
    temporal_rule: str
    missingness_semantics: str
    learned_or_fixed: str = "fixed"
    version: str = FEATURE_FACTORY_VERSION


@dataclass(frozen=True)
class LongitudinalSpec:
    prefix: str
    table: str
    day_column: str
    measurement_column: str
    aggregation_kind: str  # continuous_median | ordinal_conflict | categorical_conflict
    mode: str  # trajectory | baseline_only | categorical_trajectory
    raw_kind: str
    units_semantics: str
    direction_semantics: str
    missingness_semantics: str


LONGITUDINAL_SPECS: tuple[LongitudinalSpec, ...] = (
    LongitudinalSpec(
        "ecog", "ECOG", "ECOGDAY", "ECOG", "ordinal_conflict", "trajectory", "numeric",
        "ordinal grade 0-4",
        "higher worse (increase = deterioration)",
        "same-day conflicting grades -> missing/ambiguous, not median or row-order pick",
    ),
    LongitudinalSpec(
        "qs1_global_health", "QS1", "QSDAY", "SCORE1", "continuous_median", "trajectory", "numeric",
        "0-100 EORTC QLQ-C30 global health/QoL",
        "higher better; change = latest follow-up minus baseline (positive = improvement)",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "qs1_function", "QS1", "QSDAY", "SCORE2", "continuous_median", "trajectory", "numeric",
        "0-100 EORTC QLQ-C30 function",
        "higher better; change positive = improvement",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "qs1_symptom_burden", "QS1", "QSDAY", "SCORE3", "continuous_median", "trajectory", "numeric",
        "0-100 EORTC QLQ-C30 symptom burden",
        "higher worse; change positive = worsening",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "qs2_symptoms", "QS2", "QSDAY", "SCORE4", "continuous_median", "trajectory", "numeric",
        "0-100 EORTC QLQ-BR23 symptoms",
        "higher worse; change positive = worsening",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "qs2_function", "QS2", "QSDAY", "SCORE5", "continuous_median", "trajectory", "numeric",
        "0-100 EORTC QLQ-BR23 function",
        "higher better; change positive = improvement",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "vs_hrtrate", "VS", "VSTESTDAY", "HRTRATE", "continuous_median", "trajectory", "numeric",
        "heart rate bpm",
        "no simple monotone risk direction asserted; change positive = increase from baseline",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "vs_diabp", "VS", "VSTESTDAY", "DIABP", "continuous_median", "trajectory", "numeric",
        "diastolic blood pressure mmHg",
        "no simple monotone risk direction asserted; change positive = increase from baseline",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "vs_sysbp", "VS", "VSTESTDAY", "SYSBP", "continuous_median", "trajectory", "numeric",
        "systolic blood pressure mmHg",
        "no simple monotone risk direction asserted; change positive = increase from baseline",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "vs_weight", "VS", "VSTESTDAY", "WEIGHT", "continuous_median", "trajectory", "numeric",
        "weight kg",
        "no simple monotone risk direction asserted; change positive = weight gain",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "vs_height", "VS", "VSTESTDAY", "HEIGHT", "continuous_median", "baseline_only", "numeric",
        "baseline height cm",
        "baseline height only; change/slope not clinically meaningful and deferred",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "ecg_qtcftime", "ECG", "ECGDAY", "QTCFTIME", "continuous_median", "trajectory", "numeric",
        "QTcF interval ms",
        "extreme high QTcF outliers retained as recorded; no forced clipping",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "ecg_qtinterv", "ECG", "ECGDAY", "QTINTERV", "continuous_median", "trajectory", "numeric",
        "QT interval ms",
        "interval measurement; change positive = increase",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "ecg_qtc_category", "ECG", "ECGDAY", "QTINTERCAT", "categorical_conflict", "categorical_trajectory", "categorical",
        "documented categorical 1 <480, 2 480-500, 3 >500 ms",
        "categorical QT interval category; no numeric change/slope; no mapping inferred beyond documented categories",
        "blank missing; conflicting same-day categories -> missing/ambiguous",
    ),
    LongitudinalSpec(
        "ecg_rrinterv", "ECG", "ECGDAY", "RRINTERV", "continuous_median", "trajectory", "numeric",
        "RR interval ms",
        "interval measurement; change positive = increase",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
    LongitudinalSpec(
        "ecg_egheartrat", "ECG", "ECGDAY", "EGHEARTRAT", "continuous_median", "trajectory", "numeric",
        "heart rate bpm",
        "no simple monotone risk direction asserted; change positive = increase",
        "blank missing; same-day repeats median; no imputation at factory",
    ),
)

BASELINE_FEATURE_NAMES: tuple[str, ...] = (
    "age_group",
    "menopausal_status",
    "ethnicity",
    "stage_initial",
    "stage_baseline",
    "time_since_initial_diagnosis_days",
    "metastatic_indicator",
    "locoregional_indicator",
    "metastatic_location_slot_1",
    "metastatic_location_slot_2",
    "metastatic_location_slot_3",
    "metastatic_location_slot_4",
    "metastatic_location_slot_5",
    "metastatic_location_slot_6",
    "receptor_status_slot_1",
    "receptor_status_slot_2",
    "receptor_status_slot_3",
    "histologic_grade_ordinal",
    "histologic_grade_unknown",
    "therapy_class_serd",
    "therapy_class_nsai",
    "therapy_class_sai",
    "therapy_class_chemotherapy",
)


def _long_feature_names(spec: LongitudinalSpec) -> list[str]:
    if spec.mode == "baseline_only":
        return [f"{spec.prefix}_baseline"]
    if spec.mode == "categorical_trajectory":
        return [f"{spec.prefix}_baseline", f"{spec.prefix}_latest"]
    return [
        f"{spec.prefix}_baseline",
        f"{spec.prefix}_latest",
        f"{spec.prefix}_change",
    ]


SHARED_LONGITUDINAL_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for spec in LONGITUDINAL_SPECS for name in _long_feature_names(spec)
)

SPACE_FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    SPACE_CLINICAL: BASELINE_FEATURE_NAMES,
    SPACE_SHARED: BASELINE_FEATURE_NAMES + SHARED_LONGITUDINAL_FEATURE_NAMES,
}

CategoricalFeature = str  # marker for readable manifest table


def feature_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    baseline_spaces = (SPACE_CLINICAL, SPACE_SHARED)
    baseline_defs = {
        "age_group": (
            ("AGEGROUP",), "numeric", "ordinal age group 1=<50, 2=50-<60, 3=60-<70, 4=70-<80, 5=>=80",
            "older category; no monotone risk direction asserted",
            "Parse documented AGEGROUP ordinal code 1-5 as numeric; do not derive exact age.",
            "baseline static field; no temporal extrapolation.",
            "blank -> missing; fold-local median imputation + training-observed missing indicator.",
        ),
        "menopausal_status": (
            ("MENOSTAT",), "categorical", "categorical 1=pre/peri, 2=post",
            "categorical; not ordinal",
            "Encode documented categories 1/2 as categorical strings; blank missing.",
            "baseline static field.",
            "blank -> missing; fold-local category encoding with explicit missing indicator if training missing.",
        ),
        "ethnicity": (
            ("ETHNIC",), "categorical", "categorical 1,2,3,97 unknown,98 other",
            "categorical; 97/98 are explicit unknown/other codes, not ordinal measurements",
            "Encode documented ETHNIC categories as categorical; blank missing.",
            "baseline static field.",
            "blank -> missing; documented 97/98 kept as explicit categories; no identity inference.",
        ),
        "stage_initial": (
            ("STAGEINIT",), "numeric", "ordinal AJCC stage 0-8",
            "ordinal stage; 0=0, 1=IA ... 8=IV",
            "Parse documented STAGEINIT code 0-8 as ordinal numeric.",
            "initial diagnosis staging field.",
            "blank -> missing; fold-local median imputation + missing indicator.",
        ),
        "stage_baseline": (
            ("STAGEBSL",), "numeric", "ordinal AJCC stage 0-8",
            "ordinal stage; 0=0, 1=IA ... 8=IV",
            "Parse documented STAGEBSL code 0-8 as ordinal numeric.",
            "baseline staging field.",
            "blank -> missing; fold-local median imputation + missing indicator.",
        ),
        "time_since_initial_diagnosis_days": (
            ("STAGEINITDAY",), "numeric", "days before baseline since initial staging",
            "positive days elapsed before baseline; no monotone risk direction asserted",
            "Fixed documented mapping = -STAGEINITDAY (raw day of initial staging <=99, negative prior history); blank -> missing.",
            "uses raw feature day <=99; negative raw days become positive elapsed prior days; no future/after-Day-99 data.",
            "blank -> missing; no fabricated date; fold-local median imputation + missing indicator.",
        ),
        "metastatic_indicator": (
            ("META",), "numeric", "binary indicator 0/1",
            "metastatic disease indicator; no monotone causal claim",
            "Parse binary META 0/1 as numeric; blank -> missing.",
            "baseline static field.",
            "blank -> missing; never zero-filled at factory.",
        ),
        "locoregional_indicator": (
            ("LOC",), "numeric", "binary indicator 0/1",
            "locoregional indicator; no monotone causal claim",
            "Parse binary LOC 0/1 as numeric; blank -> missing.",
            "baseline static field.",
            "blank -> missing; never zero-filled at factory.",
        ),
        "histologic_grade_ordinal": (
            ("HISTGRAD",), "numeric", "ordinal grade 1-4",
            "higher grade worse (documented order 1-4); 99 unknown not ordinal",
            "Parse HISTGRAD 1-4 as ordinal numeric; 99 and blank -> missing ordinal.",
            "baseline static field.",
            "99 unknown handled explicitly via histologic_grade_unknown; blank missing; no ordinal imputation at factory.",
        ),
        "histologic_grade_unknown": (
            ("HISTGRAD",), "numeric", "binary unknown flag",
            "explicit unknown indicator for HISTGRAD=99",
            "Fixed flag 1 if HISTGRAD==99, 0 if documented grade 1-4, missing if blank.",
            "baseline static field.",
            "blank -> missing; separate from ordinal grade; no mapping inference.",
        ),
        "therapy_class_serd": (
            ("THERAPY1",), "numeric", "binary therapy-class indicator 0/1",
            "class indicator; no monotone causal claim",
            "Parse documented THERAPY1 binary (SERD/Fulvestrant class) 0/1.",
            "baseline documented class indicator.",
            "blank -> missing; THERAPY5 excluded due zero training support.",
        ),
        "therapy_class_nsai": (
            ("THERAPY2",), "numeric", "binary therapy-class indicator 0/1",
            "class indicator; no monotone causal claim",
            "Parse documented THERAPY2 binary (non-steroidal AI class) 0/1.",
            "baseline documented class indicator.",
            "blank -> missing.",
        ),
        "therapy_class_sai": (
            ("THERAPY3",), "numeric", "binary therapy-class indicator 0/1",
            "class indicator; no monotone causal claim",
            "Parse documented THERAPY3 binary (steroidal AI class) 0/1.",
            "baseline documented class indicator.",
            "blank -> missing.",
        ),
        "therapy_class_chemotherapy": (
            ("THERAPY4",), "numeric", "binary therapy-class indicator 0/1",
            "class indicator; no monotone causal claim",
            "Parse documented THERAPY4 binary (chemotherapy class) 0/1.",
            "baseline documented class indicator.",
            "blank -> missing.",
        ),
    }
    for name in BASELINE_FEATURE_NAMES:
        if name in baseline_defs:
            cols, kind, units, direction, construction, temporal, miss = baseline_defs[name]
            specs.append(
                FeatureSpec(
                    name=name,
                    feature_spaces=baseline_spaces,
                    source_table="train.csv",
                    source_columns=cols,
                    raw_kind=kind,
                    units_semantics=units,
                    direction_semantics=direction,
                    construction=construction,
                    temporal_rule=temporal,
                    missingness_semantics=miss,
                )
            )
        elif name.startswith("metastatic_location_slot_"):
            slot = name.rsplit("_", 1)[1]
            specs.append(
                FeatureSpec(
                    name=name,
                    feature_spaces=baseline_spaces,
                    source_table="train.csv",
                    source_columns=(f"METALOC{slot}",),
                    raw_kind="numeric",
                    units_semantics="binary masked metastatic-site slot 0/1",
                    direction_semantics="masked site indicator; no anatomical code mapping inferred",
                    construction=f"Parse binary METALOC{slot} 0/1 as numeric; blank -> missing.",
                    temporal_rule="baseline static field.",
                    missingness_semantics="blank -> missing; no mask mapping or zero-fill at factory.",
                )
            )
        elif name.startswith("receptor_status_slot_"):
            slot = name.rsplit("_", 1)[1]
            specs.append(
                FeatureSpec(
                    name=name,
                    feature_spaces=baseline_spaces,
                    source_table="train.csv",
                    source_columns=(f"RECSTATUS{slot}",),
                    raw_kind="categorical",
                    units_semantics="masked categorical receptor-status slot",
                    direction_semantics="categorical masked receptor slot; no code mapping or ordinality inferred",
                    construction=f"Treat RECSTATUS{slot} stripped value as categorical string; blank -> missing.",
                    temporal_rule="baseline static field.",
                    missingness_semantics="blank -> missing; no receptor code mapping inferred.",
                )
            )
        else:
            raise FeatureFactoryError(f"Missing baseline feature definition: {name}")

    for long_spec in LONGITUDINAL_SPECS:
        names = _long_feature_names(long_spec)
        for name in names:
            suffix = name[len(long_spec.prefix) + 1 :]
            if suffix == "baseline":
                temporal = (
                    "patient-day aggregate on the latest distinct valid observation day <=0 "
                    "(Day 0 included; negative days prior history); post-Day-0 never labeled baseline."
                )
            elif suffix == "latest":
                temporal = (
                    "patient-day aggregate on the latest distinct valid observation day <=99 "
                    "(all records <=99); timing relative to Day 0 retained."
                )
            elif suffix == "change":
                temporal = (
                    "Valid follow-up patient-day aggregate (0<day<=99) minus valid baseline aggregate "
                    "(day<=0), requiring both endpoints on distinct days; no extrapolation or endpoint imputation."
                )
            else:
                raise FeatureFactoryError(f"Unexpected longitudinal suffix: {suffix}")
            construction = long_spec.units_semantics
            if long_spec.aggregation_kind == "continuous_median":
                day_agg = "same patient-day finite continuous values aggregated by median"
            elif long_spec.aggregation_kind == "ordinal_conflict":
                day_agg = "same patient-day conflicting ordinal categories -> ambiguous/missing"
            else:
                day_agg = "same patient-day conflicting categories -> ambiguous/missing"
            if suffix == "change":
                construction = f"{long_spec.units_semantics}; fixed difference latest follow-up minus baseline"
            specs.append(
                FeatureSpec(
                    name=name,
                    feature_spaces=(SPACE_SHARED,),
                    source_table=f"{long_spec.table}.csv",
                    source_columns=(long_spec.measurement_column, long_spec.day_column),
                    raw_kind=long_spec.raw_kind,
                    units_semantics=long_spec.units_semantics,
                    direction_semantics=long_spec.direction_semantics,
                    construction=f"{construction}; {day_agg}.",
                    temporal_rule=temporal,
                    missingness_semantics=long_spec.missingness_semantics,
                )
            )
    return tuple(specs)


def feature_manifest(feature_space: str | None = None) -> dict[str, Any]:
    if feature_space is not None and feature_space not in FEATURE_SPACES:
        raise FeatureFactoryError(f"Unknown feature space: {feature_space}")
    specs = [
        spec
        for spec in feature_specs()
        if feature_space is None or feature_space in spec.feature_spaces
    ]
    return {
        "schema_version": FEATURE_MANIFEST_VERSION,
        "factory_version": FEATURE_FACTORY_VERSION,
        "status": "implemented_deterministic_fixed_transformations",
        "spaces": {
            SPACE_CLINICAL: list(SPACE_FEATURE_NAMES[SPACE_CLINICAL]),
            SPACE_SHARED: list(SPACE_FEATURE_NAMES[SPACE_SHARED]),
        },
        "space_feature_counts": {
            space: len(names) for space, names in SPACE_FEATURE_NAMES.items()
        },
        "features": [
            {
                "name": spec.name,
                "feature_spaces": list(spec.feature_spaces),
                "source_table": spec.source_table,
                "source_columns": list(spec.source_columns),
                "raw_kind": spec.raw_kind,
                "units_semantics": spec.units_semantics,
                "direction_semantics": spec.direction_semantics,
                "construction": spec.construction,
                "temporal_rule": spec.temporal_rule,
                "missingness_semantics": spec.missingness_semantics,
                "learned_or_fixed": spec.learned_or_fixed,
                "version": spec.version,
            }
            for spec in specs
        ],
        "longitudinal_aggregation_rules": {
            "patient_day_continuous": "median of finite same-day continuous measurements",
            "patient_day_ordinal_or_categorical": "unique valid value; conflicting same-day values -> missing/ambiguous (never row-order selected)",
            "baseline": "latest valid patient-day aggregate with day <= 0 (Day 0 included; negative allowed)",
            "latest": "latest valid patient-day aggregate with day <= 99",
            "followup_for_change": "latest valid patient-day aggregate with 0 < day <= 99",
            "change": "follow-up aggregate minus baseline aggregate requiring both endpoints and distinct days",
            "row_order_invariance": "all aggregations and joins sort/group deterministically independent of raw row order",
            "no_future_data": "records >99 rejected; no extrapolation, endpoint fabrication or endpoint imputation",
        },
        "excluded_or_deferred": {
            "excluded_structural_trial_absent_ecg": ["QRSINTERV", "PRINTERV"],
            "excluded_zero_training_support": ["THERAPY5"],
            "excluded_acquisition_proxies": [
                "visit-frequency, record-count, table-presence and missingness indicators"
            ],
            "deferred_to_M5": [
                "slopes",
                "extensive interactions",
                "prior-treatment feature expansions (PriorMED/PriorRAD/PriorSUR)",
                "detailed safety/medical-history encodings",
            ],
            "technical_target_columns_never_features": [
                "USUBJID",
                "STUDYTYPE",
                "PROGRESS",
                "PROGRESSDAY",
            ],
        },
        "preprocessing_contract": {
            "fit_location": "training partition only, fresh instance per inner/outer fit",
            "numeric_missing": "fold-local training median imputation plus missing indicator when present in training; never zero-fill missing clinical measurements",
            "categorical_encoding": "fold-local one-hot with sorted observed training categories, first as reference; missing indicator when present in training; unseen/missing at transform deterministically map to reference or missing indicator",
            "low_support_and_constant_filtering": "fit on training only; drop raw features with training support below minimum and encoded columns that are constant/low-support or duplicated",
            "scaling": "fold-local training mean/std standardization after imputation/encoding",
            "values_fit_on_validation_or_test": False,
        },
    }


@dataclass(frozen=True)
class FeatureSources:
    """Separated raw source inputs plus targets/alignment/metadata."""

    main_source: pd.DataFrame  # USUBJID join key + source feature columns only (no targets/STUDYTYPE)
    supplementary_sources: dict[str, pd.DataFrame]  # USUBJID + day/measurement columns only
    targets: SurvivalTargets
    alignment: PatientAlignment
    metadata: StudyMetadata


def _validate_uid_series(series: pd.Series, context: str) -> None:
    values = series.astype(str)
    if bool((values.str.strip() == "").any()):
        raise FeatureFactoryError(f"{context}: empty USUBJID values")
    if bool(values.duplicated().any()):
        raise FeatureFactoryError(f"{context}: duplicate USUBJID values")
    if not bool(values.str.fullmatch(r"[0-9a-f]{16}").all()):
        raise FeatureFactoryError(
            f"{context}: USUBJID values must be 16-character lowercase hex strings"
        )


def _select_columns(
    frame: pd.DataFrame, columns: Sequence[str], context: str
) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise FeatureFactoryError(
            f"{context} missing required columns: {', '.join(missing)}"
        )
    return frame.loc[:, list(columns)].copy(deep=True)


def load_feature_sources(data_root: str | Path) -> FeatureSources:
    root = Path(data_root)
    raw_main = load_table(root / "train.csv")
    _validate_uid_series(raw_main["USUBJID"], "train.csv")
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    targets = SurvivalTargets.from_raw(raw_main)
    alignment = PatientAlignment(patient_ids=tuple(raw_main["USUBJID"].astype(str)))
    metadata = StudyMetadata(
        study_type=tuple(raw_main["STUDYTYPE"].astype(str).str.strip())
    )
    main_source = _select_columns(
        raw_main, ("USUBJID", *BASELINE_SOURCE_COLUMNS), "train.csv"
    )
    supplementary: dict[str, pd.DataFrame] = {}
    for table, columns in LONGITUDINAL_COLUMNS.items():
        raw_table = load_table(root / "train" / f"{table}.csv")
        if len(raw_table) > 0:
            # Supplementary files may legitimately repeat patient IDs across rows.
            if bool((raw_table["USUBJID"].astype(str).str.strip() == "").any()):
                raise FeatureFactoryError(
                    f"train/{table}.csv contains empty USUBJID values"
                )
        supplementary[table] = _select_columns(
            raw_table, columns, f"train/{table}.csv"
        )
    return FeatureSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        targets=targets,
        alignment=alignment,
        metadata=metadata,
    )


def subset_feature_sources(
    sources: FeatureSources,
    keep_ids: Iterable[str],
) -> FeatureSources:
    keep = [str(pid) for pid in keep_ids]
    keep_set = set(keep)
    available = list(sources.alignment.patient_ids)
    missing = keep_set - set(available)
    if missing:
        raise FeatureFactoryError(
            f"subset requested {len(missing)} patients not present in sources"
        )
    indices = [
        idx for idx, pid in enumerate(available) if pid in keep_set
    ]
    idx_arr = np.asarray(indices, dtype=int)
    sub_main = sources.main_source.iloc[idx_arr].reset_index(drop=True).copy(deep=True)
    sub_supp = {
        table: frame.loc[frame["USUBJID"].isin(keep_set)].reset_index(drop=True).copy(deep=True)
        for table, frame in sources.supplementary_sources.items()
    }
    return FeatureSources(
        main_source=sub_main,
        supplementary_sources=sub_supp,
        targets=sources.targets.take(idx_arr),
        alignment=sources.alignment.take(idx_arr),
        metadata=sources.metadata.take(idx_arr),
    )


def _clean_strings(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    missing = obj.isna()
    text = obj.where(~missing, "").astype(str).str.strip()
    return text.mask(text.eq(""), np.nan)


def _parse_numeric(
    series: pd.Series,
    column: str,
    *,
    allowed: set[str] | None = None,
) -> pd.Series:
    text = _clean_strings(series)
    if allowed is not None:
        nonmissing = text.dropna()
        invalid = ~nonmissing.isin(allowed)
        if bool(invalid.any()):
            raise FeatureFactoryError(
                f"{column} contains {int(invalid.sum())} values outside documented encoding"
            )
    parsed = pd.to_numeric(text, errors="coerce")
    nonmissing = text.notna()
    if bool((nonmissing & parsed.isna()).any()):
        raise FeatureFactoryError(f"{column} contains non-numeric nonblank values")
    parsed = parsed.astype(float)
    if bool((nonmissing & ~np.isfinite(parsed)).any()):
        raise FeatureFactoryError(f"{column} contains non-finite values")
    return parsed


def _parse_categorical(
    series: pd.Series,
    column: str,
    *,
    allowed: set[str] | None = None,
) -> pd.Series:
    text = _clean_strings(series)
    if allowed is not None:
        nonmissing = text.dropna()
        invalid = ~nonmissing.isin(allowed)
        if bool(invalid.any()):
            raise FeatureFactoryError(
                f"{column} contains {int(invalid.sum())} values outside documented encoding"
            )
    return text


def _build_baseline_features(main_source: pd.DataFrame) -> pd.DataFrame:
    df = main_source
    out: dict[str, pd.Series] = {}
    out["age_group"] = _parse_numeric(df["AGEGROUP"], "AGEGROUP", allowed={"1", "2", "3", "4", "5"})
    out["menopausal_status"] = _parse_categorical(df["MENOSTAT"], "MENOSTAT", allowed={"1", "2"})
    out["ethnicity"] = _parse_categorical(
        df["ETHNIC"], "ETHNIC", allowed={"1", "2", "3", "97", "98"}
    )
    out["stage_initial"] = _parse_numeric(
        df["STAGEINIT"], "STAGEINIT", allowed={"0", "1", "2", "3", "4", "5", "6", "7", "8"}
    )
    out["stage_baseline"] = _parse_numeric(
        df["STAGEBSL"], "STAGEBSL", allowed={"0", "1", "2", "3", "4", "5", "6", "7", "8"}
    )
    out["time_since_initial_diagnosis_days"] = -_parse_numeric(
        df["STAGEINITDAY"], "STAGEINITDAY"
    )
    out["metastatic_indicator"] = _parse_numeric(df["META"], "META", allowed={"0", "1"})
    out["locoregional_indicator"] = _parse_numeric(df["LOC"], "LOC", allowed={"0", "1"})
    for slot in range(1, 7):
        col = f"METALOC{slot}"
        out[f"metastatic_location_slot_{slot}"] = _parse_numeric(
            df[col], col, allowed={"0", "1"}
        )
    for slot in range(1, 4):
        col = f"RECSTATUS{slot}"
        out[f"receptor_status_slot_{slot}"] = _parse_categorical(df[col], col)
    hist_raw = _parse_numeric(
        df["HISTGRAD"], "HISTGRAD", allowed={"1", "2", "3", "4", "99"}
    )
    out["histologic_grade_ordinal"] = hist_raw.where(hist_raw.isin([1.0, 2.0, 3.0, 4.0]))
    out["histologic_grade_unknown"] = pd.Series(
        np.where(hist_raw.eq(99.0), 1.0, np.where(hist_raw.isin([1.0, 2.0, 3.0, 4.0]), 0.0, np.nan)),
        index=df.index,
        dtype=float,
    )
    out["therapy_class_serd"] = _parse_numeric(df["THERAPY1"], "THERAPY1", allowed={"0", "1"})
    out["therapy_class_nsai"] = _parse_numeric(df["THERAPY2"], "THERAPY2", allowed={"0", "1"})
    out["therapy_class_sai"] = _parse_numeric(df["THERAPY3"], "THERAPY3", allowed={"0", "1"})
    out["therapy_class_chemotherapy"] = _parse_numeric(
        df["THERAPY4"], "THERAPY4", allowed={"0", "1"}
    )
    return pd.DataFrame({name: out[name] for name in BASELINE_FEATURE_NAMES})


def _patient_day_aggregate(
    table_df: pd.DataFrame,
    day_column: str,
    measurement_column: str,
    aggregation_kind: str,
    allowed: set[str] | None = None,
) -> pd.DataFrame:
    """Return columns USUBJID, day, value with one row per valid patient-day."""

    if table_df.empty:
        return pd.DataFrame(
            {
                "USUBJID": pd.Series(dtype=str),
                "day": pd.Series(dtype=float),
                "value": pd.Series(dtype=float),
            }
        )
    ids = table_df["USUBJID"].astype(str)
    days_raw = _clean_strings(table_df[day_column])
    if bool(days_raw.isna().any()):
        raise FeatureFactoryError(f"{day_column} contains blank values")
    days = pd.to_numeric(days_raw, errors="coerce")
    if bool(days.isna().any()) or bool((~np.isfinite(days)).any()):
        raise FeatureFactoryError(f"{day_column} contains non-numeric/non-finite values")
    if bool((days > 99).any()):
        raise FeatureFactoryError(f"{day_column} contains values >99")
    work = pd.DataFrame(
        {"USUBJID": ids.to_numpy(), "day": days.to_numpy(dtype=float)}
    )
    if aggregation_kind == "continuous_median":
        values = _parse_numeric(table_df[measurement_column], measurement_column)
        work["value"] = values.to_numpy(dtype=float)
        work = work.dropna(subset=["value"])
        if work.empty:
            return pd.DataFrame(
                {
                    "USUBJID": pd.Series(dtype=str),
                    "day": pd.Series(dtype=float),
                    "value": pd.Series(dtype=float),
                }
            )
        grouped = (
            work.groupby(["USUBJID", "day"], sort=True)["value"]
            .median()
            .reset_index()
        )
        return grouped
    if aggregation_kind == "ordinal_conflict":
        raw_values = _clean_strings(table_df[measurement_column])
        if allowed is not None:
            nonmissing = raw_values.dropna()
            invalid = ~nonmissing.isin(allowed)
            if bool(invalid.any()):
                raise FeatureFactoryError(
                    f"{measurement_column} contains {int(invalid.sum())} values outside documented encoding"
                )
        work["value"] = raw_values.to_numpy(dtype=object)
        work = work.dropna(subset=["value"])
        if work.empty:
            return pd.DataFrame(
                {
                    "USUBJID": pd.Series(dtype=str),
                    "day": pd.Series(dtype=float),
                    "value": pd.Series(dtype=float),
                }
            )
        grouped = work.groupby(["USUBJID", "day"], sort=True)["value"].agg(
            lambda values: values.iloc[0] if values.nunique() == 1 else np.nan
        ).reset_index()
        grouped["value"] = pd.to_numeric(grouped["value"], errors="coerce")
        grouped = grouped.dropna(subset=["value"])
        return grouped
    if aggregation_kind == "categorical_conflict":
        values = _parse_categorical(table_df[measurement_column], measurement_column, allowed=allowed)
        work["value"] = values.to_numpy(dtype=object)
        work = work.dropna(subset=["value"])
        if work.empty:
            return pd.DataFrame(
                {
                    "USUBJID": pd.Series(dtype=str),
                    "day": pd.Series(dtype=float),
                    "value": pd.Series(dtype=object),
                }
            )
        grouped = work.groupby(["USUBJID", "day"], sort=True)["value"].agg(
            lambda values: values.iloc[0] if values.nunique() == 1 else np.nan
        ).reset_index()
        grouped = grouped.dropna(subset=["value"])
        return grouped
    raise FeatureFactoryError(f"Unknown aggregation kind: {aggregation_kind}")


def _aggregate_longitudinal_patient_table(
    patient_ids: Sequence[str],
    spec: LongitudinalSpec,
    table_df: pd.DataFrame,
) -> pd.DataFrame:
    allowed = {"0", "1", "2", "3", "4"} if spec.prefix == "ecog" else (
        {"1", "2", "3"} if spec.measurement_column == "QTINTERCAT" else None
    )
    grouped = _patient_day_aggregate(
        table_df,
        spec.day_column,
        spec.measurement_column,
        spec.aggregation_kind,
        allowed=allowed,
    )
    baseline: dict[str, Any] = {}
    latest: dict[str, Any] = {}
    followup: dict[str, Any] = {}
    if len(grouped) > 0:
        for pid, group in grouped.groupby("USUBJID", sort=False):
            records = sorted(
                ((float(day), value) for day, value in zip(group["day"], group["value"])),
                key=lambda item: item[0],
            )
            baseline_records = [item for item in records if item[0] <= 0.0]
            if baseline_records:
                baseline[str(pid)] = baseline_records[-1][1]
            latest_records = [item for item in records if item[0] <= 99.0]
            if latest_records:
                latest[str(pid)] = latest_records[-1][1]
            followup_records = [
                item for item in records if 0.0 < item[0] <= 99.0
            ]
            if followup_records:
                followup[str(pid)] = followup_records[-1][1]
    output: dict[str, Any] = {}
    names = _long_feature_names(spec)
    for name in names:
        suffix = name[len(spec.prefix) + 1 :]
        if suffix == "baseline":
            default = np.nan if spec.raw_kind == "numeric" else None
            output[name] = [baseline.get(pid, default) for pid in patient_ids]
        elif suffix == "latest":
            default = np.nan if spec.raw_kind == "numeric" else None
            output[name] = [latest.get(pid, default) for pid in patient_ids]
        elif suffix == "change":
            values: list[float] = []
            for pid in patient_ids:
                if pid in baseline and pid in followup:
                    base_value = baseline[pid]
                    final_value = followup[pid]
                    if isinstance(base_value, (int, float, np.floating)) and isinstance(
                        final_value, (int, float, np.floating)
                    ):
                        values.append(float(final_value) - float(base_value))
                    else:
                        values.append(np.nan)
                else:
                    values.append(np.nan)
            output[name] = values
        else:
            raise FeatureFactoryError(f"Unknown longitudinal feature suffix: {suffix}")
    return pd.DataFrame(output)


def _build_longitudinal_features(
    supplementary_sources: Mapping[str, pd.DataFrame],
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    output_columns: dict[str, pd.Series] = {}
    for spec in LONGITUDINAL_SPECS:
        if spec.table not in supplementary_sources:
            raise FeatureFactoryError(f"Missing supplementary source table: {spec.table}")
        table_df = supplementary_sources[spec.table]
        if len(table_df) > 0:
            table_ids = set(table_df["USUBJID"].astype(str))
            unknown = table_ids - set(patient_ids)
            if unknown:
                raise FeatureFactoryError(
                    f"{spec.table} contains {len(unknown)} patients outside the requested cohort"
                )
        frame = _aggregate_longitudinal_patient_table(patient_ids, spec, table_df)
        for name in _long_feature_names(spec):
            output_columns[name] = frame[name]
    return pd.DataFrame({name: output_columns[name] for name in SHARED_LONGITUDINAL_FEATURE_NAMES})


def build_feature_dataset(
    sources: FeatureSources,
    feature_space: str,
) -> FeatureDataset:
    if feature_space not in FEATURE_SPACES:
        raise FeatureFactoryError(f"Unknown feature space: {feature_space}")
    patient_ids = list(sources.alignment.patient_ids)
    main = sources.main_source
    if list(main["USUBJID"].astype(str)) != patient_ids:
        raise FeatureFactoryError(
            "FeatureSources main_source alignment differs from patient identifiers"
        )
    baseline = _build_baseline_features(main)
    if feature_space == SPACE_CLINICAL:
        features = baseline
    else:
        longitudinal = _build_longitudinal_features(
            sources.supplementary_sources, patient_ids
        )
        features = pd.concat([baseline, longitudinal], axis=1)
    expected = SPACE_FEATURE_NAMES[feature_space]
    if tuple(features.columns) != expected:
        raise FeatureFactoryError("Feature factory column order/content mismatch")
    features = features.reset_index(drop=True)
    numeric_cols = [
        col for col in features.columns
        if not (feature_space == SPACE_SHARED and col.startswith("ecg_qtc_category"))
        and col not in {"menopausal_status", "ethnicity"}
        and not col.startswith("receptor_status_slot_")
    ]
    for col in numeric_cols:
        values = pd.to_numeric(features[col], errors="coerce")
        if bool((~np.isfinite(values) & features[col].notna()).any()):
            raise FeatureFactoryError(f"Feature {col} contains non-finite values")
    assert_no_forbidden_feature_columns(features.columns)
    return FeatureDataset(
        X=features,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        feature_space=feature_space,
        manifest={
            "schema_version": FEATURE_MANIFEST_VERSION,
            "factory_version": FEATURE_FACTORY_VERSION,
            "feature_space": feature_space,
            "feature_count": int(features.shape[1]),
            "raw_feature_columns": list(features.columns),
            "source_tables": ["train.csv", *LONGITUDINAL_COLUMNS.keys()],
            "one_row_per_patient": int(features.shape[0]) == len(patient_ids),
        },
    )
