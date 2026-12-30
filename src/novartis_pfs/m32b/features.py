"""M32B locked feature representations F1-F4 and manifests."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m30.features import F3_COLUMNS, F3_TREATMENT_COLUMNS, build_f3_frames_all_scenarios
from novartis_pfs.m31b.features import RepresentationStore

from .config import STRESS_STATES


class M32BFeatureError(RuntimeError):
    """Invalid M32B feature representation or metadata."""


REP_MAP = {
    "F1_COMPACT_NEUTRAL": ("COMPACT_NEUTRAL", 26),
    "F2_COMPACT_NEUTRAL_TOX": ("COMPACT_NEUTRAL_TOX", 34),
    "F3_TRANSFER_NEUTRAL": ("TRANSFER_NEUTRAL", 141),
    "F4_KERNEL_PUBLIC_SAFE": ("PUBLIC_SAFE_NEUTRAL", 44),
}

F4_METADATA_GROUPS = {
    "f3_age_group": ("MAIN", "AGEGROUP", "Day<=99 baseline; documented age group", "ordinal/numeric code", "public landmark_table safe reconstruction"),
    "f3_menopausal_status": ("MAIN", "MENOSTAT", "Day<=99 baseline", "nominal categorical code", "public landmark_table safe reconstruction"),
    "f3_metastatic_indicator": ("MAIN", "META", "Day<=99 baseline", "binary", "public landmark_table safe reconstruction"),
    "f3_locoregional_indicator": ("MAIN", "LOC", "Day<=99 baseline", "binary", "public landmark_table safe reconstruction"),
    "f3_grade_high": ("MAIN", "HISTGRAD", "Day<=99 baseline; valid grades 1-4", "binary", "public landmark_table safe reconstruction"),
    "f3_denovo": ("MAIN", "STAGEINIT", "Day<=99 baseline", "binary", "public landmark_table safe reconstruction"),
    "f3_n_mloc": ("MAIN", "METALOC1..6", "Day<=99 baseline documented slot sum", "count", "public landmark_table safe reconstruction"),
    "f3_since_log_years": ("MAIN", "STAGEINITDAY", "Days <=99 landmark; clamp negative days at 0", "continuous log transform", "public landmark_table safe reconstruction"),
    "f3_prior": ("PriorMED(P3)", "PTMEDSTARTDAY", "Historical prior medication start <=0 under P3", "binary", "public landmark_table safe reconstruction; linked PriorMED response/reason excluded"),
    "f3_n_prior_med_classes": ("PriorMED(P3)", "PTMEDNAM", "Historical prior medication start <=0 under P3", "count", "public landmark_table safe reconstruction; no linked fields"),
    "f3_free_log_years": ("PriorMED(P3)", "PTMEDENDDAY", "Historical prior medication end <=0 under P3", "continuous log transform", "public landmark_table safe reconstruction; no linked fields"),
    "f3_ecog_base": ("ECOG", "ECOGDAY,ECOG", "Landmark early window (-45,14] days", "ordinal scaled 0-1", "public landmark_table safe reconstruction"),
    "f3_ecog_last": ("ECOG", "ECOGDAY,ECOG", "Landmark late window (56,99] days", "ordinal scaled 0-1", "public landmark_table safe reconstruction"),
    "f3_burden_base": ("QS1/QS2", "QSDAY,SCORE1..5", "Landmark early window (-45,14] days", "continuous mean scaled 0-1", "public landmark_table safe reconstruction"),
    "f3_burden_last": ("QS1/QS2", "QSDAY,SCORE1..5", "Landmark late window (56,99] days", "continuous mean scaled 0-1", "public landmark_table safe reconstruction"),
    "f3_burden_change": ("QS1/QS2", "QSDAY,SCORE1..5", "Late minus early landmark window", "continuous difference", "public landmark_table safe reconstruction"),
    "f3_weight_change": ("VS", "VSTESTDAY,WEIGHT", "Landmark early/late windows", "continuous relative change", "public physiology_table safe reconstruction"),
}


def _f4_description(col: str) -> dict[str, Any]:
    if col.startswith("f3_metastatic_location_slot_"):
        return {
            "source_table": "MAIN", "source_columns": col.replace("f3_", "").upper(),
            "temporal_eligibility": "Day<=99 baseline; documented slot value without masked identity inference",
            "semantic_type": "nominal categorical slot code", "availability": "all clean/stressed frames via explicit scenario sources",
            "public_correspondence": "public landmark_table METALOC slot safe reconstruction",
        }
    if col.startswith("f3_receptor_status_slot_"):
        return {
            "source_table": "MAIN", "source_columns": col.replace("f3_", "").upper(),
            "temporal_eligibility": "Day<=99 baseline; documented slot value without masked identity inference",
            "semantic_type": "nominal categorical slot code", "availability": "all clean/stressed frames via explicit scenario sources",
            "public_correspondence": "public landmark_table RECSTATUS slot safe reconstruction",
        }
    if col in F4_METADATA_GROUPS:
        table, cols, temporal, sem, corr = F4_METADATA_GROUPS[col]
        return {
            "source_table": table, "source_columns": cols, "temporal_eligibility": temporal,
            "semantic_type": sem, "availability": "all clean/stressed frames via explicit scenario sources",
            "public_correspondence": corr,
        }
    for prefix, source_table, cols, window, sem in (
        ("f3_pulse_", "VS", "VSTESTDAY,SYSBP,DIABP", "early(-45,14]/late(56,99] windows", "continuous physiology"),
        ("f3_arterial_", "VS", "VSTESTDAY,SYSBP,DIABP", "early/late landmark windows", "continuous physiology"),
        ("f3_shock_", "VS", "VSTESTDAY,HRTRATE,SYSBP", "early/late landmark windows", "continuous physiology"),
        ("f3_bmi_", "VS", "VSTESTDAY,WEIGHT,HEIGHT", "early/late landmark windows", "continuous physiology"),
        ("f3_qtc_", "ECG", "ECGDAY,QTINTERV,RRINTERV", "early/late landmark windows", "continuous physiology"),
        ("f3_rate_", "ECG", "ECGDAY,EGHEARTRAT", "early/late landmark windows", "continuous physiology"),
    ):
        if col.startswith(prefix):
            return {
                "source_table": source_table, "source_columns": cols,
                "temporal_eligibility": "Day<=99 landmark windows only; " + window,
                "semantic_type": sem, "availability": "all clean/stressed frames via explicit scenario sources",
                "public_correspondence": "public physiology_table early/late/change safe reconstruction",
            }
    raise M32BFeatureError(f"Missing F4 metadata for column: {col}")


class M32BFeatureStore:
    """Authoritative M32B feature store wrapping accepted M31B/M30 builders."""

    def __init__(self, context: Any, f3_frames: Mapping[str, pd.DataFrame], f3_metadata: Mapping[str, Any]) -> None:
        self.context = context
        self.f3_metadata = dict(f3_metadata)
        self.base_store = RepresentationStore(context, f3_frames)
        self.rep_keys = {k: v[0] for k, v in REP_MAP.items()}
        self._arrays: dict[str, dict[str, np.ndarray]] = {}
        for rep, (_, expected) in REP_MAP.items():
            cols = self.base_store.columns[self.rep_keys[rep]]
            if len(cols) != expected:
                raise M32BFeatureError(f"Representation {rep} expected {expected} columns, got {len(cols)}")
            self._arrays[rep] = self.base_store.build_rep_arrays(self.rep_keys[rep])
        self.nominal_columns = [
            "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
            "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
            "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
            "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3", "ecog_baseline",
        ]
        for rep in ("F1_COMPACT_NEUTRAL", "F2_COMPACT_NEUTRAL_TOX"):
            missing = [c for c in self.nominal_columns if c not in self.columns(rep)]
            if missing:
                raise M32BFeatureError(f"Nominal categorical columns absent from {rep}: {missing}")

    def columns(self, rep: str) -> list[str]:
        if rep not in REP_MAP:
            raise M32BFeatureError(f"Unknown M32B representation: {rep}")
        return list(self.base_store.columns[self.rep_keys[rep]])

    def schema(self, rep: str) -> dict[str, Any]:
        return self.base_store.schema(self.rep_keys[rep])

    def arrays(self, rep: str, scenario: str) -> np.ndarray:
        if scenario not in self._arrays[rep]:
            raise M32BFeatureError(f"Unknown scenario {scenario} for {rep}")
        arr = self._arrays[rep][scenario]
        if arr.shape != (len(self.context.dev_ids), len(self.columns(rep))) or bool(np.isinf(arr).any()):
            raise M32BFeatureError(f"Invalid feature array {rep}:{scenario}: {arr.shape}")
        return arr

    def valid_feature_metadata(self, rep: str) -> dict[str, dict[str, Any]]:
        cols = self.columns(rep)
        schema = self.schema(rep)
        out: dict[str, dict[str, Any]] = {}
        for c in cols:
            kind = str(schema["kinds"].get(c, "numeric"))
            block = str(schema["blocks"].get(c, "unknown"))
            if rep == "F4_KERNEL_PUBLIC_SAFE":
                desc = _f4_description(c)
                semantic = desc["semantic_type"]
                if kind == "categorical":
                    semantic = "categorical"
            else:
                desc = {
                    "source_table": "accepted M5/M30/M31B feature builders",
                    "source_columns": c,
                    "temporal_eligibility": "Day<=99 inclusive; accepted P3 temporal contract; no post-Day-99/future values; no linked PriorMED response/reason",
                    "semantic_type": kind,
                    "availability": "all 45 scenario frames via explicit M29.1/M30 accepted builders",
                    "public_correspondence": "accepted project representation; not a public kernel input by design",
                }
                semantic = kind
            out[c] = {
                **desc,
                "semantic_type": semantic,
                "block": block,
                "missingness_handling": (
                    "matched preprocessing: numeric training median + standardization; nominal native __MISSING__ or training one-hot; kernel prep training median/rank-Gaussian"
                    if rep != "F4_KERNEL_PUBLIC_SAFE" else
                    "fold-local training median fill then public-style rank-Gaussian for >10 distinct training values; binary/ordinal low-cardinality columns preserve raw semantics then standardize; no validation/test fit"
                ),
                "treatment_neutral": True,
                "difference_from_historical_implementation": (
                    "F4 reuses the 44 neutral public-safe M30/M31B columns as a bounded public kernel-safe space; distinct from F1 (26), F2 (34), F3 (141); historical M16.2 used M5-encoded transfer features, poly2/linear kernels, eps1e-6/no clip and absolute eigen cutoff; M32B uses public prep and relative eigen cutoff for selectable kernels."
                ),
                "public_source_methodological_correspondence": desc["public_correspondence"],
                "excluded_governance_sensitive": "no patient identifiers, STUDYTYPE, outcome/future features, P3 linked fields, inferred masked-category identities, visit-frequency/acquisition/missingness proxies, leaderboard or test-cohort features",
            }
        return out

    def manifest_payload(self) -> dict[str, Any]:
        reps = {}
        for rep, (_, expected) in REP_MAP.items():
            cols = self.columns(rep)
            schema = self.schema(rep)
            block_counts: dict[str, int] = {}
            for c in cols:
                b = str(schema["blocks"].get(c, "unknown"))
                block_counts[b] = block_counts.get(b, 0) + 1
            reps[rep] = {
                "raw_feature_count": len(cols),
                "expected_raw_feature_count": expected,
                "columns": cols,
                "columns_sha256": hashlib.sha256("\n".join(cols).encode()).hexdigest(),
                "kinds": {c: str(schema["kinds"].get(c, "numeric")) for c in cols},
                "blocks": {c: str(schema["blocks"].get(c, "unknown")) for c in cols},
                "block_counts": block_counts,
                "feature_metadata": self.valid_feature_metadata(rep),
                "treatment_neutral": True,
            }
        return {
            "schema_version": "m32b-feature-manifest-v1",
            "milestone": "M32B",
            "date": "2026-12-30",
            "aggregate_only_no_patient_identifiers": True,
            "representations": reps,
            "nominal_categorical_columns": list(self.nominal_columns),
            "feature_governance": {
                "all_features_have_source_temporal_semantic_missingness_availability_treatment_neutrality_difference_and_public_correspondence_metadata": True,
                "no_patient_identifiers_or_outcomes_or_studytpe": True,
                "no_post_day99_or_future_observations": True,
                "no_p3_linked_prior_med_fields": True,
                "no_inferred_masked_identity_mapping": True,
                "no_visit_frequency_or_acquisition_or_missingness_proxies": True,
                "no_leaderboard_or_test_cohort_features": True,
                "all_preprocessing_fit_on_training_partition_only": True,
                "preprocessing_specifications": {
                    "matched_numeric_categorical": "see config preprocessing.matched_fold_local",
                    "public_kernel_prep": "see config preprocessing.public_kernel_prep",
                    "m16_style_kernel_prep": "see config preprocessing.m16_style_kernel_prep",
                },
                "f4_public_safe_note": "F4 uses the accepted 44-column neutral public-safe reconstruction as the bounded public kernel input space, avoiding a redundant duplicate feature definition while differing from F1/F2/F3 in content and purpose.",
            },
            "f3_metadata_snapshot": {
                sid: {
                    "frame_sha256": rec.get("frame_sha256"),
                    "p3_status": rec.get("p3_status"),
                    "rows": rec.get("rows"),
                }
                for sid, rec in self.f3_metadata.items()
            },
        }


def build_m32b_feature_store(context: Any) -> tuple[M32BFeatureStore, dict[str, Any], dict[str, Any]]:
    f3_frames, f3_metadata, f3_internal = build_f3_frames_all_scenarios(context, list(STRESS_STATES))
    store = M32BFeatureStore(context, f3_frames, f3_metadata)
    return store, store.manifest_payload(), f3_internal
