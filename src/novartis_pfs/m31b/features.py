"""M31B locked feature representations and scenario-specific bases."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m22.toxicity import feature_name_burden, parse_toxicity_raw_main
from novartis_pfs.m30.features import F3_COLUMNS, F3_TREATMENT_COLUMNS

DIRECT_THERAPY_FEATURES = (
    "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
)
DERIVED_THERAPY_FEATURES = ("therapy_class_count",)
PORTABLE_EXTRA_COLUMNS = (
    "metastatic_site_count", "stage_initial_baseline_gap", "age_group_x_metastatic",
    "vs_hrtrate_baseline", "vs_hrtrate_latest", "vs_hrtrate_change",
    "vs_sysbp_baseline", "vs_sysbp_latest", "vs_sysbp_change",
    "vs_diabp_baseline", "vs_diabp_latest", "vs_diabp_change",
    "vs_weight_baseline", "vs_weight_latest", "vs_weight_change",
    "vs_bmi_baseline", "vs_bmi_latest", "vs_bmi_change",
    "vs_pulse_pressure_baseline", "vs_pulse_pressure_latest", "vs_pulse_pressure_change",
    "ecg_qtcftime_baseline", "ecg_qtcftime_latest", "ecg_qtcftime_change",
    "ecg_egheartrat_baseline", "ecg_egheartrat_latest", "ecg_egheartrat_change",
    "qs1_global_health_baseline", "qs1_global_health_latest", "qs1_global_health_change",
    "qs1_function_baseline", "qs1_function_latest", "qs1_function_change",
    "qs2_symptoms_baseline", "qs2_symptoms_latest", "qs2_symptoms_change",
    "qs2_function_baseline", "qs2_function_latest", "qs2_function_change",
    "priormed_recorded_class_count", "priormed_setting_adjuvant", "priormed_setting_neoadjuvant",
    "priormed_setting_other", "priormed_valid_duration_max_days", "priormed_days_since_latest_known_end",
    "priorrad_distinct_location_count", "priorrad_setting_adjuvant", "priorrad_days_since_latest_known_end",
    "priorsurgery_days_since_latest_surgery", "priorsurgery_residual_yes_disease", "priorsurgery_residual_unknown_99",
)
assert len(PORTABLE_EXTRA_COLUMNS) == 51
TRAJECTORY_PREFIXES = ("ecog_", "vs_", "ecg_", "qs1_", "qs2_")
FIXED_INTERACTION_COLUMNS = (
    "ix_age_x_meno", "ix_ecog_base_x_change", "ix_ecog_latest_x_weight_change",
    "ix_ecog_latest_x_qol_change", "ix_pulse_latest_x_age", "ix_grade_x_prior_med_count",
    "ix_met_sites_x_ecog_base", "ix_stage_init_x_ecog_base", "ix_qol_last_x_age",
    "ix_pulse_latest_x_ecog_latest", "ix_weight_change_x_age", "ix_prior_med_count_x_ecog_latest",
)
assert len(FIXED_INTERACTION_COLUMNS) == 12
REPRESENTATION_EXPECTED_COUNTS = {
    "COMPACT_NEUTRAL": 26,
    "COMPACT_TREATMENT": 30,
    "COMPACT_NEUTRAL_TOX": 34,
    "COMPACT_TREATMENT_TOX": 38,
    "TRANSFER_NEUTRAL": 141,
    "TRANSFER_TREATMENT": 146,
    "PUBLIC_SAFE_NEUTRAL": 44,
    "PUBLIC_SAFE_TREATMENT": 48,
    "TRAJECTORY": 79,
    "TOXICITY_BURDEN": 8,
    "FIXED_INTERACTIONS": 12,
    "PORTABLE_NEUTRAL": 85,
    "PORTABLE_TREATMENT": 90,
    "EXTENDED_NEUTRAL": 205,
    "EXTENDED_TREATMENT": 214,
}


class M31BFeatureError(RuntimeError):
    """Invalid M31B feature schema, temporal alignment or prohibited column."""


def _safe_numeric_frame(frame: pd.DataFrame, columns: Sequence[str], label: str) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise M31BFeatureError(f"{label} missing columns: {missing[:8]}")
    out = frame.loc[:, list(columns)].astype(float).copy(deep=True)
    if bool(np.isinf(out.to_numpy(dtype=float)).any()):
        raise M31BFeatureError(f"{label} contains infinite values")
    return out.reset_index(drop=True)


def build_toxicity_burden_frame(raw_main: pd.DataFrame, ids: Sequence[str]) -> pd.DataFrame:
    """Documented M22 CTC/SAE burden features computed deterministically from raw_main."""
    id_list = [str(p) for p in ids]
    raw = raw_main.reset_index(drop=True).copy(deep=True)
    if "USUBJID" not in raw.columns:
        raise M31BFeatureError("Toxicity burden raw_main missing USUBJID")
    raw["USUBJID"] = raw["USUBJID"].astype(str)
    idx = {p: i for i, p in enumerate(raw["USUBJID"].tolist())}
    if any(p not in idx for p in id_list):
        raise M31BFeatureError("Toxicity burden requested patient absent from raw_main")
    raw_aligned = raw.iloc[[idx[p] for p in id_list]].reset_index(drop=True)
    table = parse_toxicity_raw_main(raw_aligned, id_list)
    out: dict[str, np.ndarray] = {}
    for fam_l, fam_u in (("ctc", "CTC"), ("sae", "SAE")):
        D = np.asarray(table.totals[fam_u], dtype=float)
        finite = np.isfinite(D)
        out[f"m22_tox_{fam_l}_total"] = D
        out[f"m22_tox_{fam_l}_log1p"] = np.where(finite, np.log1p(D), np.nan)
        out[f"m22_tox_{fam_l}_positive"] = np.where(finite, (D > 0.0).astype(float), np.nan)
        out[f"m22_tox_{fam_l}_ge2"] = np.where(finite, (D >= 2.0).astype(float), np.nan)
    cols = list(feature_name_burden())
    return pd.DataFrame({c: np.asarray(out[c], dtype=float) for c in cols}, columns=cols)


def build_fixed_interactions_frame(transfer: pd.DataFrame, f3: pd.DataFrame) -> pd.DataFrame:
    """Twelve predeclared P3-safe clinical interactions (no treatment/masked identity)."""
    def col(name: str, frame: pd.DataFrame) -> np.ndarray:
        if name not in frame.columns:
            raise M31BFeatureError(f"Interaction constituent absent: {name}")
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = a * b
        out[~np.isfinite(out)] = np.nan
        return out
    age = col("age_group", transfer)
    meno = col("menopausal_status", transfer)
    ecog_b = col("ecog_baseline", transfer)
    ecog_l = col("ecog_latest", transfer)
    ecog_c = col("ecog_change", transfer)
    wt_c = col("f3_weight_change", f3)
    qol_c = col("f3_burden_change", f3)
    qol_l = col("f3_burden_last", f3)
    pulse = col("vs_pulse_pressure_latest", transfer)
    grade = col("histologic_grade_ordinal", transfer)
    pmed_n = col("priormed_recorded_class_count", transfer)
    met_n = col("metastatic_site_count", transfer)
    stage = col("stage_initial", transfer)
    vals = {
        "ix_age_x_meno": mul(age, meno),
        "ix_ecog_base_x_change": mul(ecog_b, ecog_c),
        "ix_ecog_latest_x_weight_change": mul(ecog_l, wt_c),
        "ix_ecog_latest_x_qol_change": mul(ecog_l, qol_c),
        "ix_pulse_latest_x_age": mul(pulse, age),
        "ix_grade_x_prior_med_count": mul(grade, pmed_n),
        "ix_met_sites_x_ecog_base": mul(met_n, ecog_b),
        "ix_stage_init_x_ecog_base": mul(stage, ecog_b),
        "ix_qol_last_x_age": mul(qol_l, age),
        "ix_pulse_latest_x_ecog_latest": mul(pulse, ecog_l),
        "ix_weight_change_x_age": mul(wt_c, age),
        "ix_prior_med_count_x_ecog_latest": mul(pmed_n, ecog_l),
    }
    return pd.DataFrame({c: vals[c] for c in FIXED_INTERACTION_COLUMNS}, columns=list(FIXED_INTERACTION_COLUMNS))


def validate_no_prohibited(feature_names: Sequence[str], label: str, *, neutral: bool = False) -> None:
    prohibited_tokens = ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "qrsinterv", "printerv", "qrs_", "pr_")
    for c in feature_names:
        low = str(c).lower()
        if low in {"usubjid", "studytype", "progress", "progressday"} or low.startswith(("qrsinterv", "printerv")):
            raise M31BFeatureError(f"Prohibited feature in {label}: {c}")
        if str(c) in {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}:
            raise M31BFeatureError(f"Prohibited feature in {label}: {c}")
        if neutral and ("therapy_class_" in str(c) or str(c) in {"THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5"}):
            raise M31BFeatureError(f"Treatment feature in neutral representation {label}: {c}")


class RepresentationStore:
    """Scenario-specific base arrays and locked feature selectors.

    Base arrays are stored once per scenario (compact 30, transfer 146, F3 48,
    toxicity burden 8, interactions 12); representation frames are assembled by
    column selection without duplicating storage.
    """

    def __init__(self, context: Any, f3_frames: Mapping[str, pd.DataFrame], *, ids: Sequence[str] | None = None) -> None:
        self.context = context
        self.dev_ids = [str(p) for p in (ids if ids is not None else context.dev_ids)]
        if self.dev_ids != [str(p) for p in context.dev_ids]:
            raise M31BFeatureError("RepresentationStore ids must match frozen development order")
        self.f3_frames = f3_frames
        self.compact_columns = list(context.compact_columns)
        self.transfer_columns = list(context.transfer_columns)
        self.compact_neutral_columns = [c for c in self.compact_columns if c not in set(DIRECT_THERAPY_FEATURES)]
        self.compact_treatment_columns = list(self.compact_columns)
        self.transfer_neutral_columns = list(context.transfer_t02_columns)
        self.transfer_treatment_columns = list(self.transfer_columns)
        self.public_safe_treatment_columns = list(F3_COLUMNS)
        self.public_safe_neutral_columns = [c for c in F3_COLUMNS if c not in set(F3_TREATMENT_COLUMNS)]
        self.trajectory_columns = [c for c in self.transfer_neutral_columns if c.startswith(TRAJECTORY_PREFIXES)]
        self.tox_columns = list(feature_name_burden())
        self.interaction_columns = list(FIXED_INTERACTION_COLUMNS)
        self.portable_neutral_columns = (
            self.compact_neutral_columns + list(PORTABLE_EXTRA_COLUMNS) + self.tox_columns
        )
        self.portable_treatment_columns = (
            self.compact_treatment_columns + ["therapy_class_count"] + list(PORTABLE_EXTRA_COLUMNS) + self.tox_columns
        )
        self.extended_neutral_columns = (
            self.transfer_neutral_columns + self.public_safe_neutral_columns
            + self.tox_columns + self.interaction_columns
        )
        self.extended_treatment_columns = (
            self.transfer_treatment_columns + self.public_safe_treatment_columns
            + self.tox_columns + self.interaction_columns
        )
        self.columns: dict[str, list[str]] = {
            "COMPACT_NEUTRAL": self.compact_neutral_columns,
            "COMPACT_TREATMENT": self.compact_treatment_columns,
            "COMPACT_NEUTRAL_TOX": self.compact_neutral_columns + self.tox_columns,
            "COMPACT_TREATMENT_TOX": self.compact_treatment_columns + self.tox_columns,
            "TRANSFER_NEUTRAL": self.transfer_neutral_columns,
            "TRANSFER_TREATMENT": self.transfer_treatment_columns,
            "PUBLIC_SAFE_NEUTRAL": self.public_safe_neutral_columns,
            "PUBLIC_SAFE_TREATMENT": self.public_safe_treatment_columns,
            "TRAJECTORY": self.trajectory_columns,
            "TOXICITY_BURDEN": self.tox_columns,
            "FIXED_INTERACTIONS": self.interaction_columns,
            "PORTABLE_NEUTRAL": self.portable_neutral_columns,
            "PORTABLE_TREATMENT": self.portable_treatment_columns,
            "EXTENDED_NEUTRAL": self.extended_neutral_columns,
            "EXTENDED_TREATMENT": self.extended_treatment_columns,
        }
        for rep, expected in REPRESENTATION_EXPECTED_COUNTS.items():
            cols = self.columns[rep]
            if len(cols) != expected or len(set(cols)) != expected:
                raise M31BFeatureError(
                    f"Representation {rep} count/duplicate mismatch: {len(cols)} expected {expected} unique {len(set(cols))}"
                )
            validate_no_prohibited(cols, rep, neutral=("NEUTRAL" in rep or rep in {"TRAJECTORY", "TOXICITY_BURDEN", "FIXED_INTERACTIONS"}))
        # Required build bases.
        self.base_arrays: dict[str, dict[str, np.ndarray]] = {}
        self.base_frames: dict[str, dict[str, pd.DataFrame]] = {}
        self._col_index: dict[str, dict[str, int]] = {}
        for sid in self.context.frames:
            compact = _safe_numeric_frame(
                self.context.frames[sid]["compact"], self.compact_columns, f"{sid}:compact_treatment"
            )
            transfer = _safe_numeric_frame(
                self.context.frames[sid]["transfer_p3"], self.transfer_columns, f"{sid}:transfer_treatment"
            )
            f3 = _safe_numeric_frame(self.f3_frames[sid], self.public_safe_treatment_columns, f"{sid}:f3")
            raw_main = self.context.frames[sid]["raw_main"]
            tox = build_toxicity_burden_frame(raw_main, self.dev_ids)
            inter = build_fixed_interactions_frame(transfer, f3)
            self.base_frames[sid] = {
                "compact": compact, "transfer": transfer, "f3": f3, "tox": tox, "inter": inter,
            }
            self.base_arrays[sid] = {
                "compact": compact.to_numpy(dtype=np.float64, copy=False),
                "transfer": transfer.to_numpy(dtype=np.float64, copy=False),
                "f3": f3.to_numpy(dtype=np.float64, copy=False),
                "tox": tox.to_numpy(dtype=np.float64, copy=False),
                "inter": inter.to_numpy(dtype=np.float64, copy=False),
            }
        for key in ("compact", "transfer", "f3", "tox", "inter"):
            cols = self.base_frames["clean"][key].columns.tolist()
            self._col_index[key] = {c: i for i, c in enumerate(cols)}
        # Global column provenance map.
        self.column_base: dict[str, str] = {}
        for key in ("compact", "transfer", "f3", "tox", "inter"):
            for c in self._col_index[key]:
                if c in self.column_base and self.column_base[c] != key:
                    # compact and transfer share names; transfer is authoritative for neutral/treatment.
                    continue
                self.column_base[c] = key
        # Build block/kind schema for each representation.
        specs = m5_feature_specs()
        self.schemas: dict[str, dict[str, Any]] = {}
        for rep, cols in self.columns.items():
            kinds: dict[str, str] = {}
            blocks: dict[str, str] = {}
            for c in cols:
                key = self._column_source(rep, c)
                if key == "compact":
                    kinds[c] = str(specs[c].raw_kind) if c in specs else "numeric"
                    blocks[c] = str(self.context.compact_blocks.get(c, "clinical_baseline"))
                elif key == "transfer":
                    kinds[c] = str(specs[c].raw_kind) if c in specs else "numeric"
                    blocks[c] = str(self.context.transfer_blocks_p3.get(c, "transfer"))
                elif key == "f3":
                    kinds[c] = "numeric"
                    blocks[c] = "public_safe"
                elif key == "tox":
                    kinds[c] = "numeric"
                    blocks[c] = "toxicity"
                elif key == "inter":
                    kinds[c] = "numeric"
                    blocks[c] = "interactions"
                else:  # pragma: no cover
                    raise M31BFeatureError(f"Unknown base source for {rep}:{c}")
            self.schemas[rep] = {"columns": list(cols), "kinds": kinds, "blocks": blocks}
        self._rep_cache: dict[str, dict[str, np.ndarray]] = {}

    def _column_source(self, rep: str, c: str) -> str:
        if c in self._col_index["tox"] and (c.startswith("m22_tox_") or rep == "TOXICITY_BURDEN"):
            return "tox"
        if c in self._col_index["inter"] and c.startswith("ix_"):
            return "inter"
        if rep.startswith("COMPACT"):
            return "compact"
        if rep.startswith("PORTABLE"):
            return "compact" if c in self._col_index["compact"] else ("transfer" if c in self._col_index["transfer"] else "tox")
        if rep.startswith("PUBLIC_SAFE"):
            return "f3"
        if rep in ("TRANSFER_NEUTRAL", "TRANSFER_TREATMENT", "TRAJECTORY"):
            return "transfer"
        if rep == "TOXICITY_BURDEN":
            return "tox"
        if rep == "FIXED_INTERACTIONS":
            return "inter"
        if rep.startswith("EXTENDED"):
            if c in self._col_index["transfer"]:
                return "transfer"
            if c in self._col_index["f3"]:
                return "f3"
            if c in self._col_index["tox"]:
                return "tox"
            if c in self._col_index["inter"]:
                return "inter"
        raise M31BFeatureError(f"Unknown base source for {rep}:{c}")

    def representation_columns(self, rep: str) -> list[str]:
        if rep not in self.columns:
            raise M31BFeatureError(f"Unknown representation: {rep}")
        return list(self.columns[rep])

    def schema(self, rep: str) -> dict[str, Any]:
        if rep not in self.schemas:
            raise M31BFeatureError(f"Unknown representation schema: {rep}")
        return self.schemas[rep]

    def categorical_frame(self, sid: str, ids: Sequence[str] | None = None, *, mode: str) -> pd.DataFrame:
        if sid not in self.context.frames:
            raise M31BFeatureError(f"Unknown scenario for categorical frame: {sid}")
        if mode == "neutral":
            cols = list(self.context.categorical_t02_columns)
        elif mode == "treatment":
            cols = list(self.context.categorical_columns)
        else:
            raise M31BFeatureError(f"Unknown categorical mode: {mode}")
        frame = self.context.frames[sid]["categorical"]
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise M31BFeatureError(f"Categorical columns missing at {sid}: {missing[:5]}")
        if ids is None:
            return frame.loc[:, cols].reset_index(drop=True).copy(deep=True)
        index = {str(p): i for i, p in enumerate(self.context.dev_ids)}
        qids = [str(p) for p in ids]
        if any(p not in index for p in qids):
            raise M31BFeatureError("Categorical requested IDs absent from development cohort")
        idx = [index[p] for p in qids]
        return frame.iloc[idx].loc[:, cols].reset_index(drop=True).copy(deep=True)

    def build_rep_arrays(self, rep: str, *, scenarios: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Assemble full-development arrays for one representation (cached per store)."""
        if rep not in self.columns:
            raise M31BFeatureError(f"Unknown representation: {rep}")
        if rep in self._rep_cache:
            cached = self._rep_cache[rep]
            if scenarios is None:
                return cached
            return {s: cached[s] for s in scenarios}
        cols = self.columns[rep]
        sids = list(self.context.frames) if scenarios is None else list(scenarios)
        out: dict[str, np.ndarray] = {}
        for sid in sids:
            parts = []
            for c in cols:
                key = self._column_source(rep, c)
                parts.append(self.base_arrays[sid][key][:, self._col_index[key][c]])
            arr = np.column_stack(parts).astype(np.float64, copy=False)
            if arr.shape != (len(self.dev_ids), len(cols)) or bool(np.isinf(arr).any()):
                raise M31BFeatureError(f"Invalid representation array {rep}:{sid}: {arr.shape}")
            out[sid] = arr
        if scenarios is None:
            self._rep_cache[rep] = out
        return out

    def frame_from_rows(self, rep: str, rows: np.ndarray) -> pd.DataFrame:
        cols = self.representation_columns(rep)
        arr = np.asarray(rows, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(cols) or bool(np.isinf(arr).any()):
            raise M31BFeatureError(f"Invalid rows for representation DataFrame {rep}")
        return pd.DataFrame(arr.copy(), columns=cols)

    def feature_manifest_payload(self, f3_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        specs = m5_feature_specs()
        rep_info = {}
        for rep, cols in self.columns.items():
            kinds = self.schemas[rep]["kinds"]
            blocks = self.schemas[rep]["blocks"]
            block_counts: dict[str, int] = {}
            for c in cols:
                b = blocks[c]
                block_counts[b] = block_counts.get(b, 0) + 1
            rep_info[rep] = {
                "raw_feature_count": len(cols),
                "columns": list(cols),
                "blocks": {c: blocks[c] for c in cols},
                "kinds": {c: kinds[c] for c in cols},
                "block_counts": block_counts,
                "columns_sha256": hashlib.sha256(("\n".join(cols)).encode("utf-8")).hexdigest(),
                "overlap_note": (
                    "TRAJECTORY columns are a strict subset of TRANSFER columns and are not duplicated when EXTENDED is assembled."
                    if rep in ("TRAJECTORY", "EXTENDED_NEUTRAL", "EXTENDED_TREATMENT") else None
                ),
            }
        treatment_provenance = {
            "direct_therapy_columns": list(DIRECT_THERAPY_FEATURES),
            "derived_therapy_columns": list(DERIVED_THERAPY_FEATURES),
            "f3_treatment_columns": list(F3_TREATMENT_COLUMNS),
            "neutral_exclusions_verified": True,
            "treatment_difference_counts": {
                "COMPACT": len(self.compact_treatment_columns) - len(self.compact_neutral_columns),
                "TRANSFER": len(self.transfer_treatment_columns) - len(self.transfer_neutral_columns),
                "PUBLIC_SAFE": len(self.public_safe_treatment_columns) - len(self.public_safe_neutral_columns),
                "PORTABLE": len(self.portable_treatment_columns) - len(self.portable_neutral_columns),
                "EXTENDED": len(self.extended_treatment_columns) - len(self.extended_neutral_columns),
            },
        }
        prohibited = ["USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"]
        return {
            "representations": rep_info,
            "portable_extra_columns": list(PORTABLE_EXTRA_COLUMNS),
            "portable_extra_count": len(PORTABLE_EXTRA_COLUMNS),
            "fixed_interactions": list(FIXED_INTERACTION_COLUMNS),
            "fixed_interaction_count": len(FIXED_INTERACTION_COLUMNS),
            "toxicity_burden_columns": list(self.tox_columns),
            "trajectory_columns": list(self.trajectory_columns),
            "prohibited_columns_absent": prohibited,
            "treatment_provenance": treatment_provenance,
            "temporal_policy": "P3 complete linked PriorMED exclusion; Day<=99 authoritative feature frames; no post-Day-99 values; no acquisition-frequency predictors in primary reps",
            "f3_metadata_snapshot": {
                sid: {
                    "frame_sha256": rec.get("frame_sha256"),
                    "p3_status": rec.get("p3_status"),
                    "columns": rec.get("columns"),
                    "rows": rec.get("rows"),
                }
                for sid, rec in (f3_metadata or {}).items()
            },
        }
