"""Strict shared common clinical representation for M14B (E10 <-> registry).

Only four defensible clinical concepts enter the primary shared space:
age group (documented Novartis boundaries), baseline ECOG performance status
common-support impairment indicator, histological grade with explicit
documented unknown/unavailable flag, and baseline BMI with verified units.

All unsupported-category and missing-value handling is predeclared and
deterministic. Preprocessing parameters (medians) are fitted on the current
training partition only; BMI clipping bounds are the fixed external landmark
observations predeclared before any fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.config import BMI_CLIP_BOUNDS, COMMON_FEATURES, M14BConfigError


class CommonFeatureError(ValueError):
    """Invalid shared common-feature construction or preprocessing."""


def _numeric(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        raise CommonFeatureError(f"Boolean values are not valid for {name}")
    if series.dtype == object:
        if any(isinstance(v, (bool, np.bool_)) for v in series.dropna().tolist()):
            raise CommonFeatureError(f"Boolean values are not valid for {name}")
    return pd.to_numeric(series, errors="coerce").astype(float)


def build_registry_common_raw(
    raw_m5_frame: pd.DataFrame,
    *,
    unsupported_as_missing_diagnostic: bool = False,
) -> pd.DataFrame:
    """Map accepted M5 raw feature columns to the strict common representation.

    Required input columns: age_group, ecog_baseline, histologic_grade_ordinal,
    histologic_grade_unknown, vs_bmi_baseline. No patient identifiers are used or
    emitted. With ``unsupported_as_missing_diagnostic`` registry categories beyond
    external E10 support are set missing (instead of deterministic collapse/clip)
    purely for the predeclared validation-only source-transfer diagnostic.
    """

    required = [
        "age_group",
        "ecog_baseline",
        "histologic_grade_ordinal",
        "histologic_grade_unknown",
        "vs_bmi_baseline",
    ]
    missing = [c for c in required if c not in raw_m5_frame.columns]
    if missing:
        raise CommonFeatureError(f"Registry raw frame missing columns: {missing}")

    age_raw = _numeric(raw_m5_frame["age_group"], "age_group")
    if bool((~age_raw.isna() & ~age_raw.isin([1.0, 2.0, 3.0, 4.0, 5.0])).any()):
        raise CommonFeatureError("Registry age_group contains undocumented values")

    ecog_raw = _numeric(raw_m5_frame["ecog_baseline"], "ecog_baseline")
    if bool((~ecog_raw.isna() & ~ecog_raw.isin([0.0, 1.0, 2.0, 3.0, 4.0])).any()):
        raise CommonFeatureError("Registry ecog_baseline contains undocumented values")

    grade_raw = _numeric(raw_m5_frame["histologic_grade_ordinal"], "histologic_grade_ordinal")
    if bool((~grade_raw.isna() & ~grade_raw.isin([1.0, 2.0, 3.0, 4.0])).any()):
        raise CommonFeatureError("Registry histologic_grade_ordinal contains undocumented values")
    unknown_flag = _numeric(raw_m5_frame["histologic_grade_unknown"], "histologic_grade_unknown")
    if bool((~unknown_flag.isna() & ~unknown_flag.isin([0.0, 1.0])).any()):
        raise CommonFeatureError("Registry histologic_grade_unknown flag must be 0/1/blank")
    if bool(((unknown_flag == 1.0) & grade_raw.notna()).any()):
        raise CommonFeatureError("Registry grade unknown flag conflicts with known ordinal grade")

    bmi_raw = _numeric(raw_m5_frame["vs_bmi_baseline"], "vs_bmi_baseline")

    if unsupported_as_missing_diagnostic:
        age = age_raw.mask(age_raw == 5.0)
        ecog_imp = np.where(ecog_raw == 0.0, 0.0, np.where(ecog_raw >= 1.0, 1.0, np.nan))
        ecog = pd.Series(ecog_imp, index=raw_m5_frame.index, dtype=float)
        ecog = ecog.mask(ecog_raw >= 2.0)
        grade = grade_raw.mask(grade_raw == 4.0)
        bmi = bmi_raw.mask((bmi_raw < BMI_CLIP_BOUNDS[0]) | (bmi_raw > BMI_CLIP_BOUNDS[1]))
        grade_unknown = grade_raw.isna().astype(float)
    else:
        age = age_raw.mask(age_raw == 5.0, 4.0)
        ecog = np.where(ecog_raw.isna(), np.nan, np.where(ecog_raw == 0.0, 0.0, 1.0))
        ecog = pd.Series(ecog, index=raw_m5_frame.index, dtype=float)
        # Grade 4 is outside external E10 support (I/II/III only); collapse to 3.
        grade = grade_raw.mask(grade_raw == 4.0, 3.0)
        bmi = bmi_raw
        # Documented unknown (code 99) and blank both mean grade is unavailable.
        grade_unknown = grade_raw.isna().astype(float)

    out = pd.DataFrame(
        {
            "age_group_common": age.astype(float).to_numpy(),
            "ecog_impaired_common": ecog.astype(float).to_numpy(),
            "grade_ordinal_common": grade.astype(float).to_numpy(),
            "grade_unknown_common": grade_unknown.astype(float).to_numpy(),
            "bmi_common": bmi.astype(float).to_numpy(),
        },
        columns=list(COMMON_FEATURES),
    )
    return out.reset_index(drop=True)


def build_e10_common_raw(adsl_frame: pd.DataFrame) -> pd.DataFrame:
    """Map E10 ADSL baseline fields to the strict common representation.

    Age uses exactly the documented competition AGEGROUP boundaries:
    1=<50, 2=50-<60, 3=60-<70, 4=70-<80, 5=>=80. E10 observed ages are 20-75,
    so only groups 1-4 occur. ECOG BLECOG observed only 0/1. MHTOPGR uses
    I/II/III with explicit unknown ('不详').
    """

    required = ["AGE", "BLECOG", "MHTOPGR", "BLBMI"]
    missing = [c for c in required if c not in adsl_frame.columns]
    if missing:
        raise CommonFeatureError(f"E10 ADSL frame missing columns: {missing}")

    age = _numeric(adsl_frame["AGE"], "AGE")
    if bool((age.isna() | (age < 0) | (age > 120)).any()):
        raise CommonFeatureError("E10 AGE has missing or implausible values")
    age_group = pd.cut(
        age,
        bins=[-np.inf, 50.0, 60.0, 70.0, 80.0, np.inf],
        right=False,
        labels=[1, 2, 3, 4, 5],
    ).astype(float)
    # No >=80 patients in E10; cap deterministic if present.
    age_group = age_group.mask(age_group == 5.0, 4.0)

    ecog_raw = _numeric(adsl_frame["BLECOG"], "BLECOG")
    if bool(ecog_raw.isna().any()) or bool((~ecog_raw.isin([0.0, 1.0, 2.0, 3.0, 4.0])).any()):
        raise CommonFeatureError("E10 BLECOG missing or outside 0-4")
    ecog_imp = (ecog_raw >= 1.0).astype(float)

    grade_text = adsl_frame["MHTOPGR"].astype(object)
    grade_map = {
        "Ⅰ": 1.0, "I": 1.0, "1": 1.0,
        "Ⅱ": 2.0, "II": 2.0, "2": 2.0,
        "Ⅲ": 3.0, "III": 3.0, "3": 3.0,
        "不详": np.nan, "UNKNOWN": np.nan, "unknown": np.nan,
    }
    grade_vals: list[float] = []
    for value in grade_text.tolist():
        if pd.isna(value) or str(value).strip() == "":
            grade_vals.append(float("nan"))
            continue
        key = str(value).strip()
        if key not in grade_map:
            raise CommonFeatureError(f"E10 MHTOPGR contains unrecognized grade label: {key!r}")
        grade_vals.append(float(grade_map[key]))
    grade = pd.Series(grade_vals, index=adsl_frame.index, dtype=float)
    grade_unknown = (grade.isna()).astype(float)

    bmi = _numeric(adsl_frame["BLBMI"], "BLBMI")
    if bool(bmi.isna().any()):
        raise CommonFeatureError("E10 BLBMI has missing values in landmark cohort")
    if bool((bmi <= 0).any()):
        raise CommonFeatureError("E10 BLBMI must be positive kg/m^2")

    out = pd.DataFrame(
        {
            "age_group_common": age_group.astype(float).to_numpy(),
            "ecog_impaired_common": ecog_imp.to_numpy(dtype=float),
            "grade_ordinal_common": grade.to_numpy(dtype=float),
            "grade_unknown_common": grade_unknown.to_numpy(dtype=float),
            "bmi_common": bmi.to_numpy(dtype=float),
        },
        columns=list(COMMON_FEATURES),
    )
    return out.reset_index(drop=True)


@dataclass
class CommonFeaturePreprocessor:
    """Fold-local median imputation with fixed predeclared BMI clipping bounds.

    No scaling is applied here: XGBoost is scale-invariant on axis splits and the
    accepted Cox solvers standardize internally using training-partition means and
    standard deviations. This keeps transferred external Cox coefficients on
    directly equivalent raw common-feature units.
    """

    bmi_bounds: tuple[float, float] = BMI_CLIP_BOUNDS
    feature_order: tuple[str, ...] = COMMON_FEATURES
    medians_: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if tuple(self.feature_order) != tuple(COMMON_FEATURES):
            raise CommonFeatureError("CommonFeaturePreprocessor feature order mismatch")
        lo, hi = float(self.bmi_bounds[0]), float(self.bmi_bounds[1])
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
            raise CommonFeatureError("Invalid BMI clipping bounds")

    def _validate(self, frame: pd.DataFrame, role: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise CommonFeatureError(f"{role} features must be a pandas DataFrame")
        cols = [str(c) for c in frame.columns]
        if cols != list(self.feature_order):
            raise CommonFeatureError(f"{role} feature columns/order mismatch: {cols}")
        if len(frame) == 0:
            raise CommonFeatureError(f"{role} frame is empty")
        out = frame.astype(float).copy(deep=True)
        if bool(np.isinf(out.to_numpy(dtype=float)).any()):
            raise CommonFeatureError(f"{role} features contain infinite values")
        return out

    def _clip_bmi(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy(deep=True)
        lo, hi = float(self.bmi_bounds[0]), float(self.bmi_bounds[1])
        out["bmi_common"] = out["bmi_common"].clip(lower=lo, upper=hi)
        return out

    def fit(self, X_train: pd.DataFrame) -> "CommonFeaturePreprocessor":
        if self.medians_ is not None:
            raise CommonFeatureError("CommonFeaturePreprocessor must be refit with a fresh instance")
        frame = self._validate(X_train, "training")
        frame = self._clip_bmi(frame)
        medians: dict[str, float] = {}
        for col in self.feature_order:
            series = frame[col]
            nonmissing = series.dropna()
            if len(nonmissing) == 0:
                raise CommonFeatureError(f"Training feature {col} has no non-missing values")
            med = float(nonmissing.median())
            if not np.isfinite(med):
                raise CommonFeatureError(f"Non-finite training median for {col}")
            medians[col] = med
            self._require_valid_categories(col, nonmissing.to_numpy(dtype=float))
        self.medians_ = medians
        return self

    @staticmethod
    def _require_valid_categories(col: str, values: np.ndarray) -> None:
        finite = values[np.isfinite(values)]
        if col == "age_group_common" and not np.all(np.isin(finite, [1.0, 2.0, 3.0, 4.0])):
            raise CommonFeatureError("Common age_group values outside 1-4 common support")
        if col == "ecog_impaired_common" and not np.all(np.isin(finite, [0.0, 1.0])):
            raise CommonFeatureError("Common ecog_impaired values must be 0/1")
        if col == "grade_ordinal_common" and not np.all(np.isin(finite, [1.0, 2.0, 3.0])):
            raise CommonFeatureError("Common grade ordinal values outside 1-3 external support")
        if col == "grade_unknown_common" and not np.all(np.isin(finite, [0.0, 1.0])):
            raise CommonFeatureError("Common grade_unknown values must be 0/1")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.medians_ is None:
            raise CommonFeatureError("CommonFeaturePreprocessor must be fitted before transform")
        frame = self._validate(X, "transform")
        frame = self._clip_bmi(frame)
        out = {}
        for col in self.feature_order:
            values = frame[col].to_numpy(dtype=float)
            missing = ~np.isfinite(values)
            filled = np.where(missing, float(self.medians_[col]), values).astype(float)
            self._require_valid_categories(col, filled)
            out[col] = filled
        result = pd.DataFrame(out, columns=list(self.feature_order))
        if not bool(np.isfinite(result.to_numpy(dtype=float)).all()):
            raise CommonFeatureError("CommonFeaturePreprocessor produced non-finite values")
        return result

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    def describe(self) -> dict[str, Any]:
        if self.medians_ is None:
            raise CommonFeatureError("Cannot describe unfitted preprocessor")
        return {
            "feature_order": list(self.feature_order),
            "bmi_clipping_bounds": [float(self.bmi_bounds[0]), float(self.bmi_bounds[1])],
            "training_medians": {k: float(v) for k, v in self.medians_.items()},
            "imputation": "fold_local_training_median_after_fixed_bmi_clip",
            "scaling": "identity; Cox solvers standardize internally on training partition",
            "missingness_indicators": False,
            "fit_on_validation_or_test": False,
        }


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    nonmissing = values.dropna()
    out: dict[str, Any] = {
        "nonmissing": int(len(nonmissing)),
        "missing": int(values.isna().sum()),
    }
    if len(nonmissing):
        out.update(
            {
                "min": float(nonmissing.min()),
                "q25": float(nonmissing.quantile(0.25)),
                "median": float(nonmissing.median()),
                "q75": float(nonmissing.quantile(0.75)),
                "max": float(nonmissing.max()),
                "mean": float(nonmissing.mean()),
            }
        )
    return out


def build_common_support_diagnostics(
    *,
    registry_raw_m5_frame: pd.DataFrame,
    e10_landmark_adsl: pd.DataFrame,
) -> dict[str, Any]:
    """Aggregate source vs target support diagnostics (no patient identifiers)."""

    reg = registry_raw_m5_frame
    e10 = e10_landmark_adsl
    reg_age = _numeric(reg["age_group"], "age_group")
    reg_ecog = _numeric(reg["ecog_baseline"], "ecog_baseline")
    reg_grade = _numeric(reg["histologic_grade_ordinal"], "histologic_grade_ordinal")
    reg_grade_unknown = _numeric(reg["histologic_grade_unknown"], "histologic_grade_unknown")
    reg_bmi = _numeric(reg["vs_bmi_baseline"], "vs_bmi_baseline")

    e10_age = _numeric(e10["AGE"], "AGE")
    e10_age_group = pd.cut(
        e10_age, bins=[-np.inf, 50.0, 60.0, 70.0, 80.0, np.inf], right=False, labels=[1, 2, 3, 4, 5]
    ).astype(float)
    e10_ecog = _numeric(e10["BLECOG"], "BLECOG")
    e10_grade_raw = e10["MHTOPGR"].astype(str).str.strip()
    e10_grade_counts = {str(k): int(v) for k, v in e10_grade_raw.value_counts(dropna=False).items()}
    e10_bmi = _numeric(e10["BLBMI"], "BLBMI")

    reg_age_common = reg_age.mask(reg_age == 5.0, 4.0)
    reg_ecog_common = np.where(reg_ecog.isna(), np.nan, np.where(reg_ecog == 0.0, 0.0, 1.0))
    reg_grade_common = reg_grade.mask(reg_grade == 4.0, 3.0)
    reg_grade_unknown_common = reg_grade.isna().astype(float)

    lo, hi = BMI_CLIP_BOUNDS
    return {
        "schema_version": "m14b-common-support-diagnostics-v1",
        "milestone": "M14B",
        "date": "2026-12-26",
        "registry_development_patients": int(len(reg)),
        "e10_landmark_patients": int(len(e10)),
        "registry_source_partition": "frozen 974-patient M3 development partition only",
        "e10_source_partition": "E10 eligible Day-99 treatment-start landmark cohort (primary 20250530)",
        "support_by_feature": {
            "age_group_common": {
                "mapping": "registry AGEGROUP 1-4 kept; AGEGROUP 5 (>=80) deterministically collapsed to 4; E10 AGE <50/50-<60/60-<70/70-<80 mapped to 1-4 (no >=80 in E10)",
                "registry_raw_age_group_counts": {str(int(k)): int(v) for k, v in reg_age.dropna().value_counts().sort_index().items()},
                "registry_raw_missing": int(reg_age.isna().sum()),
                "registry_unsupported_category_5_count": int((reg_age == 5.0).sum()),
                "registry_common_counts": {str(int(k)): int(v) for k, v in pd.Series(reg_age_common).dropna().value_counts().sort_index().items()},
                "e10_age_summary": _numeric_summary(e10_age),
                "e10_age_group_counts": {str(int(k)): int(v) for k, v in e10_age_group.value_counts(dropna=False).dropna().sort_index().items()},
                "unsupported_handling": "deterministic_collapse_to_highest_common_support_band_no_extrapolation",
            },
            "ecog_impaired_common": {
                "mapping": "binary ECOG 0 vs >=1; registry BLECOG grades 2-4 collapse to impaired=1; missing imputed with fold-local training median",
                "registry_raw_ecog_counts": {str(int(k)): int(v) for k, v in reg_ecog.dropna().value_counts().sort_index().items()},
                "registry_raw_missing": int(reg_ecog.isna().sum()),
                "registry_grades_beyond_external_support_2_3_4_count": int(reg_ecog.isin([2.0, 3.0, 4.0]).sum()),
                "registry_common_impaired_counts_before_imputation": {str(int(k)): int(v) for k, v in pd.Series(reg_ecog_common).dropna().value_counts().sort_index().items()},
                "e10_raw_ecog_counts": {str(int(k)): int(v) for k, v in e10_ecog.value_counts(dropna=False).sort_index().items()},
                "e10_raw_missing": int(e10_ecog.isna().sum()),
                "unsupported_handling": "unsupported_higher_ecog_grades_collapsed_to_impaired_binary; target_missing_imputed_fold_local_training_median",
            },
            "grade_ordinal_common": {
                "mapping": "registry HISTGRAD ordinal 1-3 kept; grade 4 deterministically collapsed to 3; HISTGRAD 99/blank missing; E10 MHTOPGR I/II/III -> 1/2/3, unknown ('不详') missing",
                "registry_raw_grade_counts": {str(int(k)): int(v) for k, v in reg_grade.dropna().value_counts().sort_index().items()},
                "registry_raw_missing": int(reg_grade.isna().sum()),
                "registry_grade_4_count": int((reg_grade == 4.0).sum()),
                "registry_documented_unknown_flag_99_count": int((reg_grade_unknown == 1.0).sum()),
                "registry_common_ordinal_counts_before_imputation": {str(int(k)): int(v) for k, v in pd.Series(reg_grade_common).dropna().value_counts().sort_index().items()},
                "e10_raw_grade_counts": e10_grade_counts,
                "e10_known_grade_count": int(e10_grade_raw.isin(["Ⅰ", "Ⅱ", "Ⅲ"]).sum()),
                "e10_unknown_grade_count": int(e10_grade_raw.eq("不详").sum()),
                "unsupported_handling": "external_support_only_1_2_3; registry_grade_4_collapsed_to_3; ordinal_missing_imputed_fold_local_training_median",
            },
            "grade_unknown_common": {
                "mapping": "explicit documented unknown/unavailable grade indicator: 1 whenever ordinal grade is unavailable (HISTGRAD 99/blank in registry; MHTOPGR unknown/missing in E10), 0 for documented known grade",
                "registry_common_counts": {str(int(k)): int(v) for k, v in pd.Series(reg_grade_unknown_common).value_counts(dropna=False).sort_index().items()},
                "registry_composition": {
                    "documented_unknown_code_99": int((reg_grade_unknown == 1.0).sum()),
                    "blank_grade": int(reg_grade.isna().sum() - (reg_grade_unknown == 1.0).sum()),
                },
                "e10_common_counts": {
                    "0": int(e10_grade_raw.isin(["Ⅰ", "Ⅱ", "Ⅲ"]).sum()),
                    "1": int((~e10_grade_raw.isin(["Ⅰ", "Ⅱ", "Ⅲ"])).sum()),
                },
                "unsupported_handling": "explicit_unknown_unavailable_indicator_never_treated_as_ordinal_grade",
            },
            "bmi_common": {
                "mapping": "registry VS baseline BMI (weight/height paired baseline derivation) vs E10 recorded BLBMI labelled kg/m^2; both in kg/m^2 units",
                "registry_summary": _numeric_summary(reg_bmi),
                "e10_summary": _numeric_summary(e10_bmi),
                "predeclared_clip_bounds": [float(lo), float(hi)],
                "registry_below_lower_bound_count": int((reg_bmi < lo).sum()),
                "registry_above_upper_bound_count": int((reg_bmi > hi).sum()),
                "registry_common_nonmissing_after_clip": int(reg_bmi.notna().sum()),
                "e10_within_bounds_count": int(((e10_bmi >= lo) & (e10_bmi <= hi)).sum()),
                "unsupported_handling": "clip_to_fixed_E10_landmark_observed_bounds_before_imputation; missing_imputed_fold_local_training_median",
            },
        },
        "deterministic_unsupported_handling_predeclared": {
            "age_group_5": "collapse_to_4",
            "ecog_grades_2_3_4": "collapse_to_impaired_binary_1",
            "grade_4": "collapse_to_3",
            "grade_unknown_or_blank": "ordinal_missing_plus_grade_unknown_common_1",
            "bmi_outside_external_bounds": "clip_to_fixed_E10_landmark_min_max",
            "missing_numeric": "fold_local_training_median_only_no_missingness_indicator_predictor",
            "no_extrapolation_beyond_external_support": True,
            "no_masked_code_identity_inference": True,
        },
        "extended_representation_decision": {
            "admitted": False,
            "stage_baseline": "rejected: AJCCDX/IDAJCCDX baseline staging timing relative to Day-0/treatment start not documented by an independent staging date",
            "metastatic_site_count": "rejected: different anatomical site taxonomy and range (E10 VISMN 0-8 vs six masked registry METALOC slots), not semantically interchangeable",
            "therapy_class_chemotherapy": "rejected: E10 THERAPY4 means baseline combination chemotherapy, not prior adjuvant/neoadjuvant chemotherapy",
            "prior_treatment_free_interval": "rejected: TFIM/prior recency lacks identical temporal semantics to accepted prior-medication interval features",
            "recurrent_equals_metastatic": "rejected: trial eligibility recurrent-or-metastatic disease is not confirmed distant metastatic disease",
        },
        "limitations": [
            "E10 is a HER2-positive Chinese trial cohort with pyrotinib/placebo plus trastuzumab/docetaxel; registry is a predominantly metastatic general registry with unknown/mixed therapies.",
            "Support counts are aggregate feasibility diagnostics, not evidence of clinical transportability or trial equivalence.",
            "BMI recorded in E10 is labelled kg/m^2 and correlates strongly with weight/height^2; small recorded-vs-derived rounding discrepancies are retained as recorded.",
        ],
    }
