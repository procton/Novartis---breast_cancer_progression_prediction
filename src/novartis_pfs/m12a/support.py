"""M12A audit builders: Stage A inventory, external-data registry, harmonization, augmentation and validation design.

All outputs are aggregate-only. No patient identifiers are read into or written to reports;
only aggregate file/row/column counts are computed from the raw training tables.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from novartis_pfs.m12a.config import M12A_REPORT_SCHEMA, sha256_file


class M12ASupportError(RuntimeError):
    """Raised when M12A evidence assembly or invariants fail."""


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _f(value: Any) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise M12ASupportError("Non-finite numeric value in M12A evidence")
    return out


def _round(value: float, ndigits: int = 12) -> float:
    return float(round(float(value), ndigits))


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise M12ASupportError("Cannot average empty sequence")
    return float(sum(values) / len(values))


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    return str(value)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: _csv_cell(row.get(col)) for col in columns})


def raw_modality_counts(repo_root: Path) -> dict[str, Any]:
    train_main = pd.read_csv(repo_root / "data" / "train.csv", dtype=str)
    tables: list[dict[str, Any]] = []
    semantics = {
        "VS.csv": ("vital signs", "longitudinal vital signs: heart rate, diastolic/systolic blood pressure, weight, height", "practice-standard vitals; mostly genuine clinical measurements, observation frequency is acquisition-sensitive"),
        "ECOG.csv": ("ECOG performance status", "longitudinal ECOG grade 0-4", "genuine clinician-reported functional status; assessment timing/frequency acquisition-dependent"),
        "ECG.csv": ("ECG/QTc", "longitudinal ECG intervals/category and heart rate", "genuine clinical measurements; QRSINTERV/PRINTERV structurally absent in trial; assessment schedule acquisition-dependent"),
        "QS1.csv": ("EORTC QLQ-C30 patient-reported outcomes", "global health, function, symptom burden (0-100)", "genuine patient-reported outcomes; collection burden and schedule acquisition-dependent"),
        "QS2.csv": ("EORTC QLQ-BR23 patient-reported outcomes", "breast-cancer symptoms and function (0-100)", "genuine patient-reported outcomes; collection schedule acquisition-dependent"),
        "PriorMED.csv": ("prior systemic medication history", "masked class 1-5, setting, response, reason, start/end days", "genuine prior-treatment history values; record presence and masking (end>99 masked) are acquisition-sensitive; masked identities never inferred"),
        "PriorRAD.csv": ("prior radiotherapy history", "masked location, setting, start/end days", "genuine prior-treatment history; multi-location/duplicate visits and record presence acquisition-sensitive"),
        "PriorSUR.csv": ("prior surgery history", "surgery day and residual-disease code", "genuine prior-treatment history; record presence acquisition-sensitive"),
    }
    for path in sorted((repo_root / "data" / "train").glob("*.csv")):
        df = pd.read_csv(path, dtype=str)
        name = path.name
        label, content, assessment = semantics[name]
        day_cols = [c for c in df.columns if "DAY" in c.upper()]
        tables.append(
            {
                "table": name,
                "modality": label,
                "content": content,
                "clinical_vs_acquisition_assessment": assessment,
                "rows_train": int(len(df)),
                "unique_patients_train": int(df["USUBJID"].nunique()),
                "patient_coverage_fraction_of_1146": _round(df["USUBJID"].nunique() / len(train_main)),
                "columns": int(df.shape[1]),
                "column_names": [str(c) for c in df.columns],
                "day_or_date_columns": day_cols,
                "duplicate_visit_notes": "M2 documented duplicate candidate keys preserved with conflict-aware deterministic policies; never row-order selected.",
            }
        )
    return {
        "main_table": {
            "table": "train.csv",
            "rows": int(len(train_main)),
            "columns": int(train_main.shape[1]),
            "unique_patients": int(train_main["USUBJID"].nunique()),
            "non_target_columns_audited_in_m2": 293,
            "content": "patient-level baseline/tumor/treatment/demographic/main-table safety/medical-history/concomitant-medication columns plus PROGRESS/PROGRESSDAY targets; no longitudinal visit rows",
            "synthetic_test_fixture_excluded": True,
        },
        "supplementary_tables": tables,
        "provenance": {
            "raw_counts_source": "data/train.csv and data/train/*.csv aggregate counts only",
            "schema_governance": "docs/DATA_SCHEMA.md; reports/m2_feature_audit.csv; reports/m2_longitudinal_audit.json; reports/m2_missingness_audit.json",
            "no_patient_identifiers_emitted": True,
        },
    }


def _load_comparison(repo_root: Path, name: str) -> list[dict[str, str]]:
    return load_csv_rows(repo_root / "reports" / name)


def _row_by_id(rows: Sequence[Mapping[str, str]], candidate_id: str) -> Mapping[str, str]:
    for row in rows:
        if row.get("candidate_id") == candidate_id:
            return row
    raise M12ASupportError(f"Candidate record not found: {candidate_id}")


def build_stage_a_audit(repo_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    m5_manifest = load_json(repo_root / "reports" / "m5_feature_space_manifest.json")
    m5_rows = _load_comparison(repo_root, "m5_candidate_comparison.csv")
    m6_rows = _load_comparison(repo_root, "m6_candidate_comparison.csv")
    m7_rows = _load_comparison(repo_root, "m7_candidate_comparison.csv")
    m8c_rows = _load_comparison(repo_root, "m8c_candidate_comparison.csv")
    m8c3_rows = _load_comparison(repo_root, "m8c3_candidate_comparison.csv")
    m8c4_rows = _load_comparison(repo_root, "m8c4_candidate_comparison.csv")
    m9_rows = _load_comparison(repo_root, "m9_candidate_comparison.csv")
    m9_2_rows = _load_comparison(repo_root, "m9_2_candidate_comparison.csv")
    m9_3_rows = _load_comparison(repo_root, "m9_3_candidate_comparison.csv")
    k04_config = load_json(repo_root / "configs" / "k04_full_data_refit.json")
    m10_registry = load_json(repo_root / "reports" / "m10_feature_interpretation_registry.json")
    m10_importance = load_json(repo_root / "reports" / "m10_component_importance.json")
    m10_perm = load_json(repo_root / "reports" / "m10_grouped_permutation_importance.json")
    m9_4b = load_json(repo_root / "reports" / "m9_4_confirmation_evaluation.json")
    m7_config = load_json(repo_root / "configs" / "m7_domain_generalization.json")
    m7_audit = load_json(repo_root / "reports" / "m7_domain_shift_audit.json")

    features = m5_manifest["features"]
    from collections import Counter, defaultdict

    block_counts: Counter[str] = Counter()
    block_acq: dict[str, Counter[str]] = defaultdict(Counter)
    block_names: dict[str, list[str]] = defaultdict(list)
    for feat in features:
        cls = feat["acquisition_proxy_class"]
        for block in feat["blocks"]:
            block_counts[block] += 1
            block_acq[block][cls] += 1
            block_names[block].append(feat["name"])
    acq_counts = Counter(f["acquisition_proxy_class"] for f in features)

    component_summaries: dict[str, Any] = {}
    for cid in k04_config["component_order"]:
        comp = k04_config["components"][cid]
        reg = m10_registry["components"][cid]
        raw_cols = list(comp["raw_feature_columns"])
        raw_sources = Counter(
            reg["raw_features"][name]["source_table"] for name in raw_cols
        )
        component_summaries[cid] = {
            "m7_candidate_id": comp["m7_candidate_id"],
            "family": comp["family"],
            "model_kind": comp["model_kind"],
            "blocks": comp.get("blocks"),
            "feature_space": comp.get("feature_space"),
            "policy": comp["policy"],
            "raw_feature_count": len(raw_cols),
            "production_encoded_feature_count": reg["component_metadata"]["encoded_feature_count"],
            "fold_encoded_union_count": reg["fold_encoded_feature_union_count"],
            "raw_feature_columns": raw_cols,
            "raw_feature_source_tables": dict(sorted(raw_sources.items())),
            "acquisition_classification_counts": reg[
                "clinical_value_vs_acquisition_classification_counts_raw_features"
            ],
            "production_dropped_raw_features": reg.get("production_dropped_raw_features", []),
            "production_dropped_encoded_columns": reg.get("production_dropped_encoded_columns", []),
            "fold_only_encoded_features": reg.get("fold_only_encoded_features", []),
            "model_fingerprint": reg["component_metadata"]["model_fingerprint"],
        }

    top_importance: dict[str, Any] = {}
    for cid in ("component_a_aft_ecog", "component_b_xgbcox_ecog"):
        by_raw = m10_importance["components"][cid]["by_raw_feature"]
        ranked = sorted(
            (
                {
                    "raw_feature": name,
                    "feature_group": rec["feature_group"],
                    "fold_mean_gain_share": rec["measures"]["gain"]["fold_share_summary"]["mean"],
                }
                for name, rec in by_raw.items()
            ),
            key=lambda r: (-float(r["fold_mean_gain_share"]), r["raw_feature"]),
        )
        top_importance[cid] = {
            "importance_type": "xgboost native gain magnitude only; no direction inferred",
            "top_10_by_fold_mean_gain_share": ranked[:10],
        }
    by_raw_c = m10_importance["components"]["component_c_rank_transfer"]["by_raw_feature"]
    ranked_c = sorted(
        (
            {
                "raw_feature": name,
                "feature_group": rec["feature_group"],
                "fold_mean_signed_coefficient": rec["fold_sum_signed_coefficient_summary"]["mean"],
                "fold_mean_sum_abs_coefficient": rec["fold_sum_abs_coefficient_summary"]["mean"],
                "fold_coefficient_available_count": rec["fold_sum_signed_coefficient_summary"]["count"],
            }
            for name, rec in by_raw_c.items()
            if rec["fold_sum_signed_coefficient_summary"].get("count", 0) > 0
            and rec["fold_sum_signed_coefficient_summary"].get("mean") is not None
        ),
        key=lambda r: (-abs(float(r["fold_mean_signed_coefficient"])), r["raw_feature"]),
    )
    top_importance["component_c_rank_transfer"] = {
        "importance_type": "signed standardized linear ranking coefficients; signs reflect model score orientation, categorical dummy sums are not single raw effects",
        "top_10_by_abs_fold_mean_signed_coefficient": ranked_c[:10],
    }

    permutation_summary = {}
    for gid, rec in m10_perm["groups"].items():
        permutation_summary[gid] = {
            "label": rec["group_label"],
            "accepted_raw_blocks": rec["accepted_raw_blocks"],
            "mean_clean_minus_permuted_c_index": rec["mean_importance_drop_clean_minus_permuted"],
            "mean_permuted_c_index": rec["mean_permuted_c_index"],
            "fold_positive_mean_drop_count": rec["fold_positive_mean_drop_count"],
            "eligible_fold_count": rec["eligible_fold_count"],
        }

    m5_best = {
        row["candidate_id"]: {
            "stage": row["stage"],
            "feature_space": row["feature_space"],
            "blocks": row["blocks"],
            "policy": row["policy"],
            "primary": _f(row["primary_mean_outer_fold_c_index"]),
            "worst_stress_scenario": row.get("worst_stress_scenario") or None,
            "worst_stress_delta": (
                _f(row["worst_stress_delta"]) if row.get("worst_stress_delta") else None
            ),
        }
        for row in m5_rows
    }
    m6_best = {
        row["candidate_id"]: {
            "model_kind": row["model_kind"],
            "feature_space": row["feature_space"],
            "primary": _f(row["primary_mean_outer_fold_c_index"]),
            "worst_stress_scenario": row.get("worst_stress_scenario") or None,
            "worst_stress_delta": (
                _f(row["worst_stress_delta"]) if row.get("worst_stress_delta") else None
            ),
        }
        for row in m6_rows
    }
    m7_summary = {
        row["candidate_id"]: {
            "family": row["family"],
            "model_kind": row["model_kind"],
            "augmentation_plan": row["augmentation_plan"],
            "training_mode": row["training_mode"],
            "primary": _f(row["primary_mean_outer_fold_c_index"]),
            "worst_stress_scenario": row.get("worst_stress_scenario") or None,
            "worst_stress_delta": (
                _f(row["worst_stress_delta"]) if row.get("worst_stress_delta") else None
            ),
            "mean_stressed_delta": (
                _f(row["mean_stressed_delta"]) if row.get("mean_stressed_delta") else None
            ),
        }
        for row in m7_rows
    }
    m8c_summary = {
        row["candidate_id"]: {
            "role": row["role"],
            "family": row["family"],
            "feature_representation": row["feature_representation"],
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "delta_vs_k03": _f(row["delta_vs_k03_clean_primary"]),
        }
        for row in m8c_rows
    }
    m8c3_summary = {
        row["candidate_id"]: {
            "role": row["role"],
            "family": row["family"],
            "pair_weighting": row["pair_weighting"],
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "delta_vs_k03": _f(row["delta_vs_k03_clean_primary"]),
        }
        for row in m8c3_rows
    }
    m8c4_summary = {
        row["candidate_id"]: {
            "family": row["family"],
            "representation_id": row["representation_id"],
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "delta_vs_k03": _f(row["delta_vs_k03_clean_primary"]),
        }
        for row in m8c4_rows
    }
    m9_summary = {
        row["candidate_id"]: {
            "formula": row["formula"],
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "clean_delta_vs_k03": _f(row["clean_delta_vs_ref_k03"]),
        }
        for row in m9_rows
    }
    m9_2_summary = {
        row["candidate_id"]: {
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "clean_delta_vs_k03": _f(row["clean_delta_vs_ref_k03"]),
        }
        for row in m9_2_rows
    }
    m9_3_summary = {
        row["candidate_id"]: {
            "role": row["role"],
            "candidate_type": row["candidate_type"],
            "clean_primary": _f(row["clean_primary_mean_outer_fold_c_index"]),
            "clean_delta_vs_k03": _f(row["clean_delta_vs_ref_k03"]),
        }
        for row in m9_3_rows
    }
    m8c_new = [v for v in m8c_summary.values() if v["role"] != "reference"]
    m8c3_new = [v for v in m8c3_summary.values() if v["role"] == "candidate"]
    m9_3_new = [v for v in m9_3_summary.values() if v["role"] != "reference"]
    m8c_best_new = max(m8c_new, key=lambda v: v["clean_primary"])
    m8c3_best_new = max(m8c3_new, key=lambda v: v["clean_primary"])
    m9_3_best_new = max(m9_3_new, key=lambda v: v["clean_primary"])

    augmented_rows = [
        row for row in m7_rows if row.get("augmentation_plan") in ("moderate", "strong")
    ]
    augmentation_history = {
        "source": "M7 domain generalization (accepted locally; reports/m7_candidate_comparison.csv; configs/m7_domain_generalization.json)",
        "what_was_attempted": {
            "policy_ids": sorted(m7_config["augmentation"]["policies"].keys()),
            "plan_view_counts": {k: len(v) for k, v in m7_config["augmentation"]["plans"].items()},
            "description": "Deterministic row-removal/filter-only observation augmentation on outer-training sources before feature engineering (longitudinal thinning, ECOG availability dropout/baseline-only/follow-up-only/patient-mix, prior-history absence, combined); outcomes unchanged; weighted-stack AFT or single-view replicas with training-reference ECDF averaging.",
            "no_new_measurements_or_synthetic_records": True,
            "not_the_same_as_m12b_methods": "M12B methods A-D add perturbed/interpolated/statistically generated records or self-supervised representations, which M7 did not test.",
        },
        "measured_outcomes": {
            row["candidate_id"]: {
                "plan": row["augmentation_plan"],
                "training_mode": row["training_mode"],
                "primary": _f(row["primary_mean_outer_fold_c_index"]),
                "delta_vs_k02": (
                    _f(row["delta_vs_REF_K02_AFT_ECOG_CLEAN"])
                    if row.get("delta_vs_REF_K02_AFT_ECOG_CLEAN")
                    else None
                ),
                "worst_stress_delta": (
                    _f(row["worst_stress_delta"]) if row.get("worst_stress_delta") else None
                ),
                "mean_stressed_delta": (
                    _f(row["mean_stressed_delta"]) if row.get("mean_stressed_delta") else None
                ),
            }
            for row in augmented_rows
        },
        "conclusion": "Observation removal thinning/dropout yielded at best marginal non-significant M7 AFT MOD gain over K02 (+0.000412, CI includes zero) and degraded several models; no promotion. This motivates testing genuinely different augmentation mechanisms (feature perturbation, local interpolation, statistical synthetic cohorts, self-supervised masked representation) while retaining strict fold-local controls.",
        "other_previous_perturbation_work": {
            "M5_S02_thinning": "Registry stress test only: deterministic 75%/50% longitudinal observation thinning; K03 S02 75% delta -0.00688, 50% delta -0.00587 (stress robustness, not training augmentation).",
            "M8C4_schedule_stress": "7 deterministic selection/removal-only schedule stresses for validation robustness, not training augmentation.",
            "M8C3_timing_perturbation": "Hypothetical patient-keyed timing perturbations evaluating pair weighting; not augmentation.",
        },
    }

    hypotheses = [
        {
            "hypothesis_id": "H01_baseline_clinical_signal",
            "hypothesis": "Static baseline clinical/tumor/treatment features carry the dominant progression-risk signal.",
            "status": "strongly_supported_in_registry_development",
            "evidence": {
                "m10_grouped_permutation_mean_drop": permutation_summary["clinical_baseline"]["mean_clean_minus_permuted_c_index"],
                "positive_folds": f"{permutation_summary['clinical_baseline']['fold_positive_mean_drop_count']}/15",
                "m5_B01_primary": m5_best["B01"]["primary"],
                "m4_B01_baseline": 0.615587,
            },
            "implication": "K03 components A/B rely on clinical_baseline+ECOG; component C adds longitudinal/prior blocks but baseline group dominates permutation sensitivity.",
        },
        {
            "hypothesis_id": "H02_ecog_adds_signal",
            "hypothesis": "ECOG performance-status summaries improve registry C-index over baseline clinical features alone.",
            "status": "supported_in_registry_development",
            "evidence": {
                "m5_B_ECOG_primary": m5_best["B_ECOG"]["primary"],
                "m5_B01_primary": m5_best["B01"]["primary"],
                "k01_fixed_primary": 0.628566167345,
                "k02_fixed_primary": 0.642866029254,
                "m10_ecog_permutation_mean_drop": permutation_summary["ecog"]["mean_clean_minus_permuted_c_index"],
                "positive_folds_ecog": f"{permutation_summary['ecog']['fold_positive_mean_drop_count']}/15",
                "ecog_stress": "K03 K01_S_ECOG_BASELINE_ONLY delta -0.004217; ECOG_DROPOUT delta -0.004050; ECOG_FOLLOWUP_ONLY -0.001270",
            },
            "implication": "ECOG is present in all three K03 components and is the strongest non-baseline modality; external cohorts lacking ECOG have material feature-domain gap.",
        },
        {
            "hypothesis_id": "H03_longitudinal_values_add_incremental_signal",
            "hypothesis": "Routine longitudinal values (vitals, ECG, QoL) add reliable incremental signal beyond baseline+ECOG.",
            "status": "mixed_weak_high_stress_sensitivity",
            "evidence": {
                "m5_B_VITALS": m5_best["B_VITALS"]["primary"],
                "m5_B_QS1": m5_best["B_QS1"]["primary"],
                "m5_B_QS2": m5_best["B_QS2"]["primary"],
                "m5_B_ECG": m5_best["B_ECG"]["primary"],
                "m4_B02_vs_B01_primary": 0.622172443966,
                "m10_permutation_groups": {
                    g: permutation_summary[g]["mean_clean_minus_permuted_c_index"]
                    for g in ("vitals", "quality_of_life", "ecg")
                },
                "k03_longitudinal_absent": -0.007704770356,
                "k03_thinning_75pct": -0.006880242230,
                "k03_ecg_and_qol_absent": -0.001292430226,
            },
            "implication": "Longitudinal features contribute to component C and registry stress effects, but individual modality gains are small and observation-process/schedule sensitive; M8C.4 harmonized windows did not outperform legacy representations overall.",
        },
        {
            "hypothesis_id": "H04_prior_medication_radiotherapy_history_adds_signal",
            "hypothesis": "Prior medication/radiotherapy/surgery history adds robust incremental signal.",
            "status": "weak_nominal_signal_but_material_absence_stress",
            "evidence": {
                "m5_B_PRIORMED": m5_best["B_PRIORMED"]["primary"],
                "m5_B_PRIORRAD": m5_best["B_PRIORRAD"]["primary"],
                "m5_B_PRIORSUR": m5_best["B_PRIORSUR"]["primary"],
                "m6_A_ECOG_PRIORMED": m6_best["A_ECOG_PRIORMED"]["primary"],
                "m7_M7_COX_PRIORMED_STRONG": m7_summary["M7_COX_PRIORMED_STRONG"]["primary"],
                "m10_prior_medication_permutation_drop": permutation_summary["prior_medication"]["mean_clean_minus_permuted_c_index"],
                "m10_prior_radiotherapy_permutation_drop": permutation_summary["prior_radiotherapy"]["mean_clean_minus_permuted_c_index"],
                "m10_prior_surgery_permutation_drop": permutation_summary["prior_surgery"]["mean_clean_minus_permuted_c_index"],
                "m7_prior_history_absence_worst_deltas": {
                    "M7_COX_PRIORMED_STRONG": m7_summary["M7_COX_PRIORMED_STRONG"]["worst_stress_delta"],
                    "M7_AFT_TRANSFER_CLEAN": m7_summary["M7_AFT_TRANSFER_CLEAN"]["worst_stress_delta"],
                },
                "k03_prior_history_absent": -0.003036588561,
            },
            "implication": "Prior-history summaries are in component C (40 partial-record-dependent features); individual procedure groups show small positive sensitivity except prior surgery, but record absence and masking materially affect performance. Only aggregate summaries were tested; ordered treatment sequences remain unexplored.",
        },
        {
            "hypothesis_id": "H05_safety_medical_history_concomitant_med_signal",
            "hypothesis": "Safety/SAE, medical-history and concomitant-medication coded summaries add transferable clinical signal.",
            "status": "not_supported_so_far_under_restricted_linear_evaluation_but_confounded",
            "evidence": {
                "m5_B_SAFETY": m5_best["B_SAFETY"]["primary"],
                "m5_B_MEDICAL_HISTORY": m5_best["B_MEDICAL_HISTORY"]["primary"],
                "m5_B_CONCOMITANT_MED": m5_best["B_CONCOMITANT_MED"]["primary"],
                "m5_C_SAFETY_HISTORY_V1": m5_best["C_SAFETY_HISTORY_V1"]["primary"],
                "m5_B01_reference": m5_best["B01"]["primary"],
                "acquisition_proxy_tag": "All safety/medical-history/concomitant-medication block features are tagged explicit_acquisition_proxy in M5 manifest and excluded from restricted transfer spaces.",
            },
            "implication": "Evaluated only with compact Ridge Cox block ablations in M5; counts/detail-slot breadth may reflect documentation/monitoring intensity rather than biology. Not in deployed K03/K04 components. Grade >=3 AE cannot be derived because the schema lacks explicit grade fields; SAE/CTC code slots are masked details and SAE totals can be positive with pruned/blank details.",
        },
        {
            "hypothesis_id": "H06_missingness_and_acquisition_proxies",
            "hypothesis": "Record availability/missingness indicators capture transferable signal.",
            "status": "nominal_signal_but_acquisition_confounded_excluded_from_deployment",
            "evidence": {
                "m5_B02_m4_compatible": m5_best["B02"]["primary"],
                "m5_A_B02_clinical_value": m5_best["A_B02_CLINICAL_VALUE"]["primary"],
                "m5_A_B02_acquisition_aware": m5_best["A_B02_ACQUISITION_AWARE"]["primary"],
                "m5_C_SHARED_TRANSFER_V2": m5_best["C_SHARED_TRANSFER_V2"]["primary"],
                "m5_C_ACQUISITION_EXTENDED_V1": m5_best["C_ACQUISITION_EXTENDED_V1"]["primary"],
                "m5_C_ACQUISITION_EXTENDED_worst_stress_delta": m5_best["C_ACQUISITION_EXTENDED_V1"]["worst_stress_delta"],
                "m5_S03_diagnostics": "Separate input-ablation and retrained-without-acquisition experiments documented in M5; acquisition-restricted spaces contain zero explicit acquisition-sensitive encoded columns.",
            },
            "implication": "Generic missingness indicators inflate registry CV (~+0.005 between M4-style and value-focused B02) but are acquisition proxies and excluded from transfer spaces/deployed components A/B and restricted component C.",
        },
        {
            "hypothesis_id": "H07_foundation_model_transfer",
            "hypothesis": "Pretrained tabular/foundation models add transferable survival signal beyond K03.",
            "status": "negative_in_available_CPU_evidence",
            "evidence": {
                "m8a_best_TABICL_V2_PSEUDO_RMST730_COMPACT": 0.642490582653,
                "m8a_best_delta_vs_k03": -0.007436946589,
                "m8a_other_compact": {"SURVIVALPFN_V01_COMPACT": 0.607937, "SURVPFN_NR_PCA8_COMPACT": 0.600203, "COMP_DISCRETE_TIME_NN_COMPACT": 0.618738},
                "m9_best_component_normalized_TABICL730": 0.642519950438,
                "m9_best_ensemble_W10": 0.651638516494,
                "m9_1_route_assessment": "No candidate met predeclared Route A/B; best clean delta +0.001711 (CI includes zero), modest robustness deltas; negative decision.",
                "m9_2_best_new": 0.650372434030,
                "m9_3_best_new": m9_3_best_new["clean_primary"],
                "m9_4b_confirmation_k03": m9_4b["primary_endpoint"]["models"]["CTRL_K03"]["c_index"],
                "m9_4b_confirmation_challenger": m9_4b["primary_endpoint"]["models"]["CHALLENGER_M9_1_W10"]["c_index"],
                "m9_4b_recommendation": m9_4b["recommendation"]["recommended_decision"] if "recommended_decision" in m9_4b["recommendation"] else "RECOMMEND_RETAIN_K03",
            },
            "implication": "No foundation-model or ensemble candidate demonstrated credible improvement; M8B GPU foundation-model research notebooks remain unexecuted locally (no GPU claims); TabPFN-class blocked models were not used.",
        },
        {
            "hypothesis_id": "H08_clinical_prior_regularization_and_domain_transfer",
            "hypothesis": "Weak clinical priors and pseudo-domain transfer improve generalization.",
            "status": "neutral_to_negative",
            "evidence": {
                "m8c_best_new": m8c_best_new,
                "m8c_compact_prior_delta": 0.000323,
                "m8c_extended_prior_delta": -0.005095,
                "m8c_soft_directional_delta": 0.001116,
                "m8c_transfer_vs_size_matched": {"compact_prior": -0.013582, "extended_prior": -0.012752, "soft_directional": -0.011817},
                "m8c_complementarity": "New candidates had low concordance on K03 disagreement pairs and did not beat K03 standalone; no M9 component established.",
            },
            "implication": "Weak directional priors did not improve K03; source-restricted transfer underperformed size-matched controls.",
        },
        {
            "hypothesis_id": "H09_uncertainty_aware_pair_weighting",
            "hypothesis": "Weighting comparable pairs by observed/time-gap heuristics improves ranking and timing robustness.",
            "status": "negligible_or_negative",
            "evidence": {
                "m8c3_best_new": m8c3_best_new,
                "m8c3_matched_weighted_vs_uniform_clean_deltas": "-0.000590 to +0.000161 (all CIs include zero per evidence)",
                "m8c3_matched_weighted_vs_uniform_timing_stress_mean_deltas": "-0.000562 to +0.000146",
                "m8c3_pair_weight_diagnostics": "mean ESS fraction ~0.990-1.000; event-censored pair share ~57%; no material timing robustness gain.",
            },
            "implication": "Hypothetical timing-gap weighting added complexity without consistent gain.",
        },
        {
            "hypothesis_id": "H10_temporal_window_harmonization",
            "hypothesis": "Fixed-window temporal harmonization (W28/W56/W84) improves robustness over legacy baseline/latest/change/slope summaries.",
            "status": "mixed_negative_overall",
            "evidence": {
                "m8c4_best_new_overall_M8C4_B_LEGACY_ECOG_AFT": 0.642866029254,
                "m8c4_best_harmonized_M8C4_C_HARMONIZED_ECOG_XGBCOX": 0.637848233291,
                "m8c4_matched_clean_deltas": {"ECOG_AFT": -0.005741, "ECOG_XGBCOX": -0.003290, "weight_AFT": -0.001145, "weight_XGBCOX": -0.004056, "secondary_HR_AFT": -0.001121, "secondary_HR_XGBCOX": -0.004197, "QoL_AFT": 0.002496, "QoL_XGBCOX": 0.006231},
                "m8c4_QoL_CI_note": "QoL matched CIs included zero; combined representation mean schedule improvement +0.004936 below +0.005 and worst schedule delta -0.003206 under complete QoL dropout.",
            },
            "implication": "Windows did not consistently beat legacy features; QoL coverage is sparse (baseline 446, W28 68, W56 13, W84 499 among 974 development patients) and schedule sensitivity remains.",
        },
        {
            "hypothesis_id": "H11_observation_dropout_thinning_augmentation",
            "hypothesis": "Training-time observation removal/thinning/dropout augmentation improves robustness.",
            "status": "weak_or_negative",
            "evidence": {
                "M7_AFT_ECOG_MOD": m7_summary["M7_AFT_ECOG_MOD"],
                "M7_AFT_ECOG_STRONG": m7_summary["M7_AFT_ECOG_STRONG"],
                "M7_AFT_TRANSFER_MOD": m7_summary["M7_AFT_TRANSFER_MOD"],
                "M7_XGBCOX_ECOG_STRONG": m7_summary["M7_XGBCOX_ECOG_STRONG"],
            },
            "implication": "No meaningful clean improvement and mixed stress effects; M12B should test genuinely new augmentation mechanisms rather than repeat thinning/dropout.",
        },
        {
            "hypothesis_id": "H12_variance_reduction_bagging_subsampling",
            "hypothesis": "Seed-averaging/bagging or subsample bagging reduces variance and improves C-index.",
            "status": "negative",
            "evidence": {
                "m9_2_best_new": 0.650372434030,
                "m9_2_delta_vs_m9_1_w10": -0.001266082464,
                "m9_2_seed16_clean": 0.649282409904,
                "m9_2_full16_clean": 0.649446029131,
                "m9_2_route_decision": "No candidate met Route A/B; branch closed.",
            },
            "implication": "More bagging/subsampling seeds did not improve; avoid endless seed search.",
        },
    ]

    # M8A shortlist info for completeness
    m8a_shortlist = load_json(repo_root / "reports" / "m8a_recommended_shortlist.json")
    m8a_blocked = m8a_shortlist.get("blocked_or_deferred", {})

    stage_a = {
        "schema_version": M12A_REPORT_SCHEMA,
        "milestone": "M12A",
        "stage": "A_existing_data_and_experiment_opportunity_audit",
        "date": config["date"],
        "config_sha256": None,  # filled by runner
        "scope": {
            "training_data_only": True,
            "confirmation_outcomes_accessed": False,
            "new_models_trained": False,
            "data_sources": "Accepted M1-M11 aggregate reports/configs plus aggregate counts from raw training files; no patient-level examples or identifiers emitted.",
            "raw_competition_data_unchanged": True,
        },
        "baseline_dataset_summary": {
            "training_patients": 1146,
            "training_events": 606,
            "training_censored": 540,
            "development_patients": 974,
            "development_events": 515,
            "development_censored": 459,
            "confirmation_patients": 172,
            "confirmation_events": 91,
            "confirmation_censored": 81,
            "observed_event_time_range_days": [100, 2515],
            "feature_days_bounded_le_99_inclusive": True,
            "study_types": {"STUDYTYPE_2_registry": "training only", "STUDYTYPE_1_trial": "hidden test only; no training labels locally"},
            "test_rows_local_synthetic_schema_placeholders_excluded": True,
            "note": "All subjects are in the Day-99 risk set (PROGRESSDAY > 99); negative feature days are prior history. Confirmation partition consumed/rescored in M9.4B and included in K04 training; cannot be reopened.",
        },
        "available_modalities": raw_modality_counts(repo_root),
        "deployed_architecture_inventory": {
            "references": {
                "k03": "Immutable accepted three-family ensemble ENS_K02_XGBCOX_RANK; development reference (974 patients).",
                "k04_1a": "Immutable accepted production native-runtime K03 ensemble; trained on all 1,146 labeled registry patients (confirmation patients are training members after K04 refit); no independent confirmation remaining.",
            },
            "components": component_summaries,
            "all_deployed_raw_features_union": sorted({f for c in component_summaries.values() for f in c["raw_feature_columns"]}),
            "deployed_blocks_union": ["clinical_baseline", "clinical_enhancements", "ecog", "vitals", "qs1", "qs2", "ecg", "prior_med", "prior_rad", "prior_sur"],
            "blocks_not_in_deployed_architecture": {
                "safety": {"feature_count": block_counts["safety"], "reason": "Explicit acquisition/monitoring-sensitive coded counts; M5 block ablation near baseline reference, no durable signal; excluded from restricted transfer spaces; schema lacks explicit CTCAE grade to derive grade >=3."},
                "medical_history": {"feature_count": block_counts["medical_history"], "reason": "Explicit acquisition-sensitive coded count/breadth; M5 block ablation below baseline reference; recency/acquisition confounded."},
                "concomitant_med": {"feature_count": block_counts["concomitant_med"], "reason": "Only two coarse total/slot-count features, explicit acquisition-sensitive; M5 block ablation weak; repeated prescription/monitoring proxy risk."},
                "acquisition": {"feature_count": block_counts["acquisition"], "reason": "45 explicit acquisition-frequency/record-presence/availability features; prohibited as transferable predictors and excluded from clinical_value_focused restricted spaces."},
            },
            "model_families_in_deployed_ensemble": ["XGBoost AFT on clinical_baseline+ecog (component A)", "XGBoost native Cox on clinical_baseline+ecog (component B)", "Pairwise ranking linear model on F_SHARED_TRANSFER_V2 (component C)"],
            "interpretation_evidence": {
                "permutation_importance": permutation_summary,
                "component_top_features": top_importance,
                "importance_cautions": "Permutation drops are predictive sensitivity only, not causal; XGBoost importance magnitude-only (no direction); categorical dummy coefficients not single raw effects; masked clinical code identities never inferred.",
            },
        },
        "feature_inventory_and_exclusions": {
            "m5_documented_unique_features": int(m5_manifest["feature_count_total_unique"]),
            "m5_space_counts": m5_manifest["space_feature_counts"],
            "m5_block_feature_counts": dict(sorted(block_counts.items())),
            "acquisition_proxy_class_counts": dict(sorted(acq_counts.items())),
            "block_acquisition_class_counts": {k: dict(sorted(v.items())) for k, v in sorted(block_acq.items())},
            "acquisition_sensitive_feature_count": int(len(m5_manifest["acquisition_sensitive_feature_names"])),
            "zero_support_raw_columns_excluded_count": int(len(m5_manifest["zero_support_raw_columns_excluded"])),
            "zero_support_raw_columns_excluded": list(m5_manifest["zero_support_raw_columns_excluded"]),
            "excluded_or_restricted_feature_groups": [
                {"group": "zero-support raw columns", "count": 60, "reason": "No nonzero training support (57 constant-zero columns including THERAPY5 and 56 CMATC slots; 3 zero-or-missing SAEHLG slots); no guessing mappings.", "examples_policy": "zero-support names listed in M5 manifest; no patient-level values."},
                {"group": "QRSINTERV / PRINTERV", "count": 2, "reason": "Structurally absent in trial; excluded from shared spaces."},
                {"group": "explicit acquisition proxies", "count": 65, "reason": "Documented acquisition-frequency/availability/missingness proxies; excluded from restricted transfer spaces and K03/K04 components (except none)."},
                {"group": "safety/medical-history/concomitant-medication aggregate blocks", "count": 20, "reason": "Tagged explicit acquisition proxies; not in deployed components; evaluated only in M5 compact linear ablations."},
                {"group": "masked clinical code identity mappings", "count": None, "reason": "Prohibited: masked receptor, metastatic-site, prior-treatment and ATC/SAE codes are never mapped to named identities; code slots remain opaque categorical/binary indicators."},
                {"group": "grade >=3 adverse events", "count": None, "reason": "Not derivable: schema lacks explicit CTCAE grade field; SAE/CTC SOC/HLG slots are masked coded details, not grade evidence. No grade-3+ feature was constructed."},
                {"group": "patient identifiers/technical proxies", "count": 4, "reason": "USUBJID, STUDYTYPE, PROGRESS, PROGRESSDAY and row/order/file metadata forbidden as predictors."},
                {"group": "prior-history record absence treated as confirmed absence", "count": None, "reason": "Prohibited: PriorMED/PriorRAD/PriorSUR absence may reflect documentation, not confirmed clinical absence; partial_record_dependent features flagged and stress-tested (S05e)."},
            ],
            "partial_record_dependent_features_count": 40,
            "clinical_value_without_explicit_acquisition_proxy_count": 106,
        },
        "underutilized_clinical_information_assessment": [
            {
                "domain": "Serious adverse events (SAE) and adverse events (AE)",
                "available_raw_structure": "SAECOUNT plus 17 SAESOC slots and 38 supported SAEHLG slots; schema has no temporal AE onset day and no explicit CTCAE grade; SAE details can be pruned/blank despite positive SAECOUNT.",
                "what_was_evaluated": "M5 safety block: 12 aggregate count/breadth/blank-detail indicators under compact Ridge Cox block ablation (B_SAFETY 0.618299 vs B01 0.615587; C_SAFETY_HISTORY_V1 0.615132); explicit acquisition-sensitive tag; never in nonlinear/sequence models or deployed ensemble.",
                "genuine_clinical_vs_acquisition": "Mixed: SAE occurrence could be clinically meaningful toxicity burden, but recorded detail breadth/count and missing coded slots strongly reflect documentation/pruning/monitoring frequency. Without onset day/grade, temporal relation to landmark and severity are unavailable.",
                "underutilized_opportunity": "Only potentially genuine signal is coarse toxicity occurrence/burden; cannot resolve grade >=3, organ class identities, or timing; better representation likely limited without new schema information; must be treated as acquisition-risk unless external datasets provide dated CTCAE-graded AEs.",
                "recommended_audit_status": "LOW_PRIORITY_WITHIN_COMPETITION_DATA / external cohorts with graded dated AEs may inform auxiliary tasks; do not re-enter acquisition proxies silently."
            },
            {
                "domain": "Grade >=3 adverse events",
                "available_raw_structure": "No explicit CTCAE grade field in competition schema; CTCHLG/slots and SAEHLG codes are masked high-level group details, not documented grade; CTCCOUNT/SAECOUNT have no grade stratification.",
                "what_was_evaluated": "Not evaluated; M5 correctly refused to infer grade >=3 or map masked HLG codes.",
                "genuine_clinical_vs_acquisition": "Cannot distinguish genuine severity from acquisition/coding; attempting derivation would fabricate semantics.",
                "underutilized_opportunity": "Not recoverable from current schema without violating no-identity-inference governance. Potential external cohorts with CTCAE grades (if approved) could support auxiliary toxicity tasks, not direct feature transfer.",
                "recommended_audit_status": "NOT_RECOVERABLE_FROM_COMPETITION_SCHEMA; document as data limitation."
            },
            {
                "domain": "Medical history (MH)",
                "available_raw_structure": "MHCOUNT, 24 MHSOC slots, 72 MHHLG slots; counts/breadth with blank/pruned details; no dates/onset.",
                "what_was_evaluated": "M5 medical-history block 6 aggregate features; B_MEDICAL_HISTORY 0.612146 (below baseline reference 0.615587), weak/negative under compact linear model; explicit acquisition-sensitive; not deployed.",
                "genuine_clinical_vs_acquisition": "Mostly acquisition/coding breadth proxy in current representation; comorbidity burden could be clinical but cannot distinguish true comorbidity from documentation intensity or map masked SOC/HLG identities.",
                "underutilized_opportunity": "Nonlinear/ordinal structured representations of masked code occurrence patterns could be tested as sensitivity analyses, but risk of learning acquisition/site/registry coding differences is high; should be treated as exploratory with stress controls, not promoted by registry gain alone.",
                "recommended_audit_status": "LOW_PRIORITY_EXPLORATORY_ONLY_ACQUISITION_CONFOUNDED"
            },
            {
                "domain": "Concomitant medication (CM)",
                "available_raw_structure": "CMCOUNT and 70 CMATC slots (some zero-support, one schema-absent); binary ATC-slot indicators partially masked; no dose/duration/start-day.",
                "what_was_evaluated": "M5 concomitant-medication block with only 2 compact features (CMCOUNT and supported nonzero ATC slot count); B_CONCOMITANT_MED 0.619280, explicit acquisition-sensitive; not deployed.",
                "genuine_clinical_vs_acquisition": "Supportive-care/comedication burden could carry clinical meaning (e.g., toxicity management), but coarse count and code-slot presence largely reflects documentation/pharmacy recording and masked-class breadth; no timing/dose.",
                "underutilized_opportunity": "Only coarse summary tested; masked ATC-slot pattern could be modeled as regularized multi-label representation, but identities cannot be inferred and acquisition confounding is severe; low translational priority unless combined with temporal/grade context.",
                "recommended_audit_status": "LOW_PRIORITY_ACQUISITION_CONFOUNDED"
            },
            {
                "domain": "Prior treatment sequences",
                "available_raw_structure": "PriorMED rows with masked class 1-5, setting (adjuvant/neoadjuvant/other), response (CR/PR/stable/progression), reason (progression-induced/other), start/end days; PriorRAD locations/settings/dates; PriorSUR day/residual code. Multiple rows per patient; duplicate keys/conflicts exist; end/response/reason masked if end>99.",
                "what_was_evaluated": "M5 prior-history aggregate features (PriorMED 18, PriorRAD 16, PriorSUR 6) used in compact linear block ablations and in component C; M6 A_ECOG_PRIORMED; M7 prior-medication strong Cox and transfer rank/AFT; prior history absent stress S05e (K03 -0.00304; M7 transfer much larger degradation). No ordered-line sequence model, no transition/response-to-next-therapy feature, no duration-weighted cumulative exposure, no interaction with current-line partner or masked class pattern ordering.",
                "genuine_clinical_vs_acquisition": "Prior treatment class/setting/response/reason/duration is genuine clinical history, but record presence, masking of ongoing/post-landmark fields, conflicting duplicate records and documentation completeness are acquisition-sensitive. Partial_record_dependent tag (40 features) is appropriate.",
                "underutilized_opportunity": "High-value data-centric direction inside competition data: represent each patient's prior treatment history as an ordered sequence (using only days <=99 and no fabricated masked values), with missingness-aware encoder/regularized multi-task summary (class sequence, response/reason trajectory, treatment-free interval, sequence length, class duration/exposure) and stress tests for record absence/masking. Must remain acquisition-restricted, stress-tested, and evaluated under frozen folds; no masked identity inference.",
                "recommended_audit_status": "HIGH_PRIORITY_UNDERUTILIZED_GENUINE_CLINICAL_WITH_ACQUISITION_CAUTION"
            },
            {
                "domain": "Longitudinal clinical measurements",
                "available_raw_structure": "VS (4,632 rows/1,120 patients), ECOG (4,311/1,041), ECG (2,324/930), QS1 (1,336/889), QS2 (1,335/887), all feature days <=99; baseline <=0, latest <=99, change/slope/min/max summaries currently used; irregular visit timing, missing visits, schedule differences across study type are major sources of shift.",
                "what_was_evaluated": "M4 B02, M5 block ablations and missingness policies, M6/M7 AFT/Cox/ranking variants, M8C.4 fixed-window harmonization (48 features; ECOG/weight/HR/QoL windows), M8C.3 timing perturbations, M9.1/M9.2/M9.3 foundation/tree components using compact encoded features. Negative or mixed results for window harmonization and timing weighting; performance drops under longitudinal absence/thinning (K03 S05d -0.00770, S02 75% -0.00688, S02 50% -0.00587, ECOG dropout -0.00405).",
                "genuine_clinical_vs_acquisition": "Measurement values (ECOG, weight, BP, ECG intervals, QoL) are genuine clinical/PRO data; their availability, visit frequency and sampling schedule are acquisition/schedule-dependent. M5 distinguishes clinical value summaries from acquisition indicators; M8C4 temporal windows reduce schedule dependence conceptually but lost signal in practice due sparse windows and missingness.",
                "underutilized_opportunity": "Not-yet-evaluated representations: irregular-time trajectory summaries (e.g., area-under-curve/slope with time-weighting, measurement variability, threshold crossings, joint ECOG-weight-QoL trajectories), clinically meaningful interaction/deterioration composite features, and survival-aware imputation/representation learning within folds. Must avoid acquisition-frequency/count proxies and evaluate under all schedule/robustness stresses; modest sample size (974) limits high-capacity sequence models.",
                "recommended_audit_status": "HIGH_SCIENTIFIC_VALUE_BUT_PRIOR_ATTEMPTS_WEAK; focus on clinically constrained, low-dimensional representations plus stress robustness"
            },
            {
                "domain": "Clinical combinations/interactions not yet evaluated",
                "available_raw_structure": "Rich baseline tumor burden/stage/receptor/grade/therapy classes plus ECOG/longitudinal trajectories and prior treatment history; limited labeled n=974 development; many variables masked/categorical.",
                "what_was_evaluated": "Single block ablations, a few compact combinations, regularized linear/GBM models, clinical prior regularization, fixed-window harmonization, pairwise ranking; minimal explicit interaction engineering (only age_group_x_metastatic in M5 enhancements; tree models learn interactions implicitly but on compact features in A/B; component C linear has no nonlinear interactions).",
                "genuine_clinical_vs_acquisition": "Clinical interactions (e.g., ECOG trajectory × prior-line burden × metastatic-site pattern × age/menopausal status) could be genuine but high-dimensional and overfit-prone; masked site/receptor slots prohibit named clinical interpretation; acquisition proxies must not enter.",
                "underutilized_opportunity": "Low-dimensional predeclared clinical interaction hypotheses (e.g., baseline ECOG × weight change; prior-treatment line/response context × current-line early ECOG/weight/QoL change; visceral/bone metastatic burden only as masked slots/count without identity mapping) with strict regularization and stress tests; or tree/representation models over acquisition-restricted features only; avoid combinatorial search to prevent overfitting.",
                "recommended_audit_status": "MODERATE_PRIORITY_HYPOTHESIS_DRIVEN_SMALL_PANEL"
            }
        ],
        "features_evaluated_only_in_restricted_model_families": [
            {"feature_family": "safety/medical-history/concomitant-medication blocks", "models_tested": "M5 compact Ridge Cox block ablations only; not in nonlinear/tree/sequence or deployed models", "limitation": "Acquisition-confounded, schema lacks grade/time; restricted evaluation means genuine nonlinear signal cannot be ruled out but translational value is low and acquisition risk high."},
            {"feature_family": "prior treatment history sequences", "models_tested": "Aggregate summary features tested in M5 Ridge Cox, M6 compact Cox, M7 Cox/AFT/ranking, component C linear pairwise ranking; no ordered sequence model", "limitation": "Only summary counts/classes/durations; ordering/transitions/exposure timing interactions untested."},
            {"feature_family": "longitudinal vitals/QoL/ECG trajectories", "models_tested": "M5 Ridge Cox blocks, M6/M7 AFT/Cox/ranking variants, M8C4 fixed-window harmonization with AFT/XGBoost Cox, M8C3 timing-weighted ranking; no irregular-time representation learning or joint trajectory model", "limitation": "Only summary/change/slope/window statistics; important trajectory shapes and joint modality interactions remain under-tested; sample size limited."},
            {"feature_family": "categorical/masked code slot patterns (receptor/metastatic sites/therapy classes)", "models_tested": "Dummy/indicator features in linear/tree models; component A/B trees and component C regularized linear; no explicit pattern-level clinical representation or interactions beyond age×metastatic", "limitation": "Masked identities cannot be inferred; slot co-occurrence patterns may be explored only as opaque categorical patterns with caution and no identity claims."},
            {"feature_family": "clinically constrained feature perturbation/interpolation/copula/representation augmentation", "models_tested": "Not evaluated anywhere in accepted evidence; M7 tested only observation removal/thinning/dropout", "limitation": "M12B opportunity requiring separate authorization; do not confuse prior thinning with synthetic augmentation."},
            {"feature_family": "external clinical cohorts", "models_tested": "None (no external data acquired or used in M1-M11/M12A)", "limitation": "External transfer/pretraining untested; licensing/independence/endpoint harmonization unresolved."},
        ],
        "unexplored_interactions_and_representations": [
            "Ordered prior treatment sequence encoder from masked classes/settings/responses/reasons/durations/intervals (no identity mapping).",
            "Predeclared low-dimensional clinical interactions among ECOG trajectory, weight/BMI change, QoL change, prior-treatment burden, baseline stage/site count and age/menopausal status; strict regularization and robustness evaluation.",
            "Irregular-time longitudinal representation (time-weighted area/variability/threshold crossing/joint modality change) without visit-count or observation-presence features.",
            "Self-supervised masked-feature reconstruction / low-rank representation learning on training folds only (method D in M12B proposal).",
            "Survival-aware synthetic augmentation: clinically constrained perturbation, local interpolation within same event status, conditional empirical/copula generators with explicit censoring (methods A-C in M12B proposal).",
            "External shared-feature pretraining/auxiliary-task learning only if an independent licensed cohort is approved (M12C provisional).",
            "Deep generative tabular methods (CTGAN/TVAE/diffusion) not evaluated; currently infeasible/unjustified under verified CPU runtime and dependency policy.",
        ],
        "hypothesis_evidence_register": hypotheses,
        "previous_negative_or_weak_findings_summary": {
            "negative_or_weak_areas": [
                "missingness/acquisition indicator signal (confounded; excluded)",
                "safety/medical-history/concomitant-medication coarse aggregates (weak; acquisition-tagged; not deployed)",
                "foundation-model standalone/compact transfer (M8A below K03; M9/M9.2/M9.3 no Route A/B; M9.4B confirmation negative)",
                "clinical priori regularization and pseudo-domain transfer (neutral/worse; M8C)",
                "uncertainty/timing gap pair weighting (negligible; M8C3)",
                "temporal window harmonization (mixed; legacy often better; M8C4)",
                "observation thinning/dropout augmentation (M7 weak/negative)",
                "seed/bagging/subsample variance reduction (M9.2 negative)",
                "native CatBoost/RSF/ExtraTrees complement ensembles (M9.3 below Route A/B; branch closed)",
                "blocked foundation models TabPFN/TabFM/TabDPT (license/provenance; not downloaded/executed)",
                "M8B GPU research notebooks unexecuted; TabPFN-class blocked; no GPU claims",
            ],
            "under_tested_or_incomplete": [
                "prior treatment sequence ordering/transitions/exposure",
                "joint longitudinal trajectory interactions and irregular-time representations",
                "safety/medical-history/CM nonlinear representations (low priority due acquisition confounding and schema limitations)",
                "clinically constrained feature perturbation/local interpolation/copula synthetic cohorts",
                "self-supervised masked-feature representation learning",
                "external independent cohort harmonization/transfer (blocked by licensing/access/endpoint issues)",
                "deep generative models (deferred, dependency/runtime/justification absent)",
            ],
        },
        "incomplete_earlier_research_relevance": [
            {"item": "M8B GPU foundation-model research", "status": "local research infrastructure complete; Kaggle GPU execution not evidenced/performed; blocked/limited models remain blocked", "relevance": "No GPU execution allowed in M12; not a prerequisite for data-centric CPU augmentation; future separate authorization only."},
            {"item": "M8C clinical priors/transfer", "status": "negative/neutral overall; priors not transferred", "relevance": "Weak published priors alone insufficient; richer clinically structured data/sequence representations and better data augmentation remain distinct untested levers."},
            {"item": "M8C4 temporal harmonization", "status": "mixed/negative; QoL harmonization weak positive but CI includes zero and sparse coverage", "relevance": "Schedule sensitivity is real; proposed augmentation must preserve temporal consistency and be evaluated under schedule stresses."},
            {"item": "M9.4 confirmation results", "status": "locked challenger failed to beat K03 and was inconclusive; confirmation consumed/in K04 training", "relevance": "Cannot be reused as fresh validation/confirmation; any new method must use development folds exploratorily and seek genuinely independent external validation."},
        ],
        "prioritized_opportunity_assessment": {
            "highest_priority_data_centric_opportunities": [
                "Bounded survival-aware synthetic/constrained augmentation (M12B methods A-C) with rigorous fold-local generator fit and clinical constraints; distinct from failed M7 observation removal.",
                "Clinically structured representations of underused within-cohort information: ordered prior-treatment sequences and low-dimensional joint longitudinal trajectories/interactions, with acquisition-restricted controls.",
                "Self-supervised masked-feature representation learning (CPU/SciPy/NumPy) as auxiliary fold-local representation.",
                "Conditional on license/access resolution: shared-feature external pretraining/auxiliary tasks using E01/E02, and external validation; currently blocked.",
            ],
            "lowest_priority_or_not_recommended": [
                "Further seed/bagging/ranking-weight/temporal-window/prior-regularization sweeps of same data (previously negative/negligible).",
                "Unconstrained deep generative synthetic models in current CPU/dependency sandbox.",
                "Safety/medical-history/CM coarse count proxies and missingness indicators as direct predictors.",
                "Any external controlled/overlap-prone trial IPD or public redistribution of external clinical data.",
            ],
            "what_not_to_do": [
                "Do not run arbitrary hyperparameter searches or tune on public leaderboard.",
                "Do not reopen confirmation outcomes or treat K04 in-sample scores as validation.",
                "Do not infer masked identities or fabricate grade >=3/timestamps.",
                "Do not let synthetic data enter validation or pretend synthetic outcomes are clinical evidence.",
            ],
        },
        "evidence_provenance": {
            "files": {
                rel: sha256_file(repo_root / rel)
                for rel in config["stage_a_specification"]["source_reports"]
            },
            "config_path": "configs/m12a_data_centric_research.json",
            "accepted_m7_shortlist_note": "M7 accepted evidence documented in reports/M7_domain_generalization.md; robustness and shortlist files preserved unchanged.",
            "m8a_shortlist_blocked_or_deferred_summary_present": bool(m8a_blocked is not None),
            "m7_audit_candidate_count": len(m7_audit.get("candidate_audit", {})),
        },
        "limitations": [
            "Audit relies on accepted aggregate reports plus aggregate raw-training counts; no new statistical model fitting or patient-level inspection.",
            "Permutation importance is predictive sensitivity, not causal; correlated features and component correlation make attribution non-additive.",
            "Absence of statistical signal in under-tested blocks does not prove zero biological effect; schema masking, acquisition confounding and sample size limit conclusions.",
            "External cohort counts from publications may differ by release/definition and are explicitly separated into verified vs reported/estimated.",
            "No external patient-level data were downloaded; open-file endpoint contents remain unverified where noted.",
        ],
    }
    return stage_a


def build_external_registry(config: Mapping[str, Any]) -> dict[str, Any]:
    sources = config["external_discovery"]["sources"]
    classification_counts: dict[str, int] = {}
    for src in sources:
        cls = src["classification"]
        classification_counts[cls] = classification_counts.get(cls, 0) + 1
    return {
        "schema_version": M12A_REPORT_SCHEMA,
        "milestone": "M12A",
        "stage": "B_C_external_clinical_data_discovery_and_eligibility",
        "date": config["date"],
        "config_sha256": None,
        "search_date": config["external_discovery"]["search_date"],
        "search_method": "Public web search, primary publications, data portals/APIs, data guides and license documents only; no patient-level downloads; no agreements accepted; no accounts created.",
        "search_queries_log": config["external_discovery"]["search_queries_log"],
        "unsuccessful_searches": config["external_discovery"]["unsuccessful_searches"],
        "sources": sources,
        "classification_counts": dict(sorted(classification_counts.items())),
        "verified_vs_estimated_counts_policy": "Each source records usable_population_size_verified with provenance and usable_population_size_estimated items tagged publication-reported/unverified. Verified Day-99 usable cohort counts are not available for any source because no patient-level data were acquired.",
        "ranking": config["decision"]["ranked_external_dataset_shortlist"],
        "ranking_rationale": config["decision"]["shortlist_rationale"],
        "compliance_summary": {
            "competition_external_data_allowance": "Freely and publicly available external resources allowed subject to full rules, accessibility, licensing and reasonableness; sponsor internal business use compatibility must be reviewed; no external assets before approval (docs/COMPETITION.md).",
            "no_source_approved_for_acquisition": True,
            "unresolved_license_or_access_sources": [
                src["dataset_id"]
                for src in sources
                if src["classification"]
                in ("REQUIRES_LICENSE_CLARIFICATION", "RESTRICTED_ACCESS")
            ],
            "eligible_pending_approval_sources": [
                src["dataset_id"]
                for src in sources
                if src["classification"] == "ELIGIBLE_PENDING_ARCHITECT_APPROVAL"
            ],
            "clinically_incompatible_or_rejected_sources": [
                src["dataset_id"]
                for src in sources
                if src["classification"] in ("CLINICALLY_INCOMPATIBLE", "REJECTED")
            ],
            "no_patient_identification_or_linkage_performed": True,
            "no_external_terms_or_agreements_accepted": True,
        },
        "limitations": [
            "Metadata/portal views can change; all findings are dated 2026-12-26 and must be re-verified before any future acquisition.",
            "Public search may miss non-indexed or application-only datasets; recorded unsuccessful searches document the bounded search performed.",
            "Source independence from the competition registry/trial cannot be proven without linkage, which is prohibited; independence assessments are structural/provenance-based only.",
            "E02/E01 possible patient overlap is documented from the MSK-CHORD publication; do not combine them as independent cohorts.",
            "No external patient-level data were downloaded, linked, transformed or redistributed in M12A.",
        ],
    }


ELIGIBILITY_COLUMNS = [
    "rank",
    "dataset_id",
    "priority_source_id",
    "name",
    "classification",
    "classification_reason",
    "access_requirements",
    "registration_required",
    "license_name",
    "license_evidence",
    "public_availability",
    "cost",
    "redistribution_restrictions",
    "competition_use_assessment",
    "kaggle_attachment_assessment",
    "independence_assessment",
    "endpoint_definition",
    "progression_vs_censoring_separable",
    "day99_landmark_feasibility",
    "verified_population_size_json",
    "estimated_population_size_json",
    "verification_status",
    "source_links_json",
    "blockers_json",
    "recommended_use_json",
]

HARMONIZATION_COLUMNS = [
    "dataset_id",
    "classification",
    "treatment_start_time_origin",
    "day99_landmark_feasible",
    "verified_sample_size",
    "estimated_day99_eligible_size",
    "baseline_clinical_covariates",
    "features_available_by_day99",
    "documented_progression_indicator",
    "event_vs_censoring_distinguishable",
    "treatment_class_available",
    "source_domain_indicator",
    "missingness_and_endpoint_quality_metadata",
    "endpoint_compatibility",
    "shared_feature_compatibility",
    "incompatible_or_unavailable_variables",
    "recommended_use",
    "blocker",
]


def eligibility_rows(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for src in sorted(config["external_discovery"]["sources"], key=lambda s: int(s.get("rank", 999))):
        rows.append(
            {
                **{k: src.get(k) for k in ELIGIBILITY_COLUMNS if k in src},
                "verified_population_size_json": src.get("usable_population_size_verified"),
                "estimated_population_size_json": src.get("usable_population_size_estimated"),
                "source_links_json": src.get("source_links"),
                "blockers_json": src.get("blockers"),
                "recommended_use_json": src.get("recommended_use"),
            }
        )
    return rows


def build_harmonization_matrix(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": M12A_REPORT_SCHEMA,
        "milestone": "M12A",
        "stage": "D_clinical_and_survival_harmonization_feasibility",
        "date": config["date"],
        "config_sha256": None,
        "prospective_canonical_representation": config["validation_protocol"]["m12c_external_transfer_design"]["prospective_canonical_representation"],
        "endpoint_harmonization_rules": config["validation_protocol"]["m12c_external_transfer_design"]["endpoint_harmonization_rules"],
        "matrix_rows": config["harmonization_matrix"],
        "global_harmonization_findings": [
            "No candidate source has a verified Day-99 landmark-eligible documented-progression cohort count; all counts beyond published total cohorts are unestimated/unverified.",
            "Treatment start can in principle be defined for E01/E02/E03, but E01/E02 require access and release/curation review, and E03 per-patient timing is unverified.",
            "Progression vs death/censoring separation is incomplete in published endpoint definitions (E03 PFS includes death; E01 reference pipeline converts terminal death to PFS event; E02 PRISSMM PFS requires event-rule audit). Death must never be silently recoded as documented progression.",
            "Shared features are limited primarily to baseline clinical/subtype/stage/metastatic/site/treatment variables; ECOG is available in E01/per documented E03 baseline, not documented in E02 public guide; competition ECG/QoL/longitudinal-vitals/prior-history-detail/safety slots are not shared.",
            "Masked Novartis receptor, metastatic-site and prior-treatment identifiers must not be mapped to named external variables; harmonization uses documented shared semantics only.",
            "External dataset use cases are conditional: E01/E02 shared-feature pretraining/auxiliary tasks/external validation after written clearance; E03 external validation/feasibility only after endpoint verification; E04/E05/E08 unsuitable/restricted; E06/E07 clinically incompatible; E09 rejected.",
        ],
        "limitations": [
            "Harmonization assessment is prospective and metadata-based; no external records were accessed or harmonized.",
            "Questionable endpoint definitions and potential cross-source overlap require explicit resolution before any data integration.",
        ],
    }


def build_augmentation_feasibility(
    repo_root: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    m7_rows = _load_comparison(repo_root, "m7_candidate_comparison.csv")
    measured = {}
    for row in m7_rows:
        if row.get("augmentation_plan") in ("moderate", "strong"):
            measured[row["candidate_id"]] = {
                "plan": row["augmentation_plan"],
                "training_mode": row["training_mode"],
                "primary": _f(row["primary_mean_outer_fold_c_index"]),
                "delta_vs_ref_k02": (
                    _f(row["delta_vs_REF_K02_AFT_ECOG_CLEAN"])
                    if row.get("delta_vs_REF_K02_AFT_ECOG_CLEAN")
                    else None
                ),
                "worst_stress_scenario": row.get("worst_stress_scenario") or None,
                "worst_stress_delta": (
                    _f(row["worst_stress_delta"]) if row.get("worst_stress_delta") else None
                ),
                "mean_stressed_delta": (
                    _f(row["mean_stressed_delta"]) if row.get("mean_stressed_delta") else None
                ),
            }
    return {
        "schema_version": M12A_REPORT_SCHEMA,
        "milestone": "M12A",
        "stage": "E_survival_aware_synthetic_data_feasibility",
        "date": config["date"],
        "config_sha256": None,
        "status": config["augmentation_feasibility"]["status"],
        "experiments_executed_in_m12a": False,
        "cpu_only": True,
        "allowed_packages_for_recommended_methods": ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"],
        "bounded_ratio_panel": config["augmentation_feasibility"]["bounded_ratio_panel"],
        "ratio_panel_notes": config["augmentation_feasibility"]["ratio_panel_notes"],
        "prior_augmentation_evidence": config["augmentation_feasibility"]["prior_augmentation_evidence"],
        "prior_augmentation_measured_outcomes_extracted": measured,
        "methods": config["augmentation_feasibility"]["methods"],
        "bounded_m12b_candidate_panel": config["augmentation_feasibility"]["bounded_m12b_candidate_panel"],
        "m12b_screening_and_progression": config["augmentation_feasibility"]["m12b_screening_and_progression"],
        "synthetic_quality_and_privacy_diagnostics": config["augmentation_feasibility"]["synthetic_quality_and_privacy_diagnostics"],
        "estimated_implementation_cost_and_resources": config["augmentation_feasibility"]["estimated_implementation_cost_and_resources"],
        "explicitly_not_evaluated": config["augmentation_feasibility"]["explicitly_not_evaluated"],
        "recommended_methods_summary": {
            "recommended_first_wave": ["A_clinically_constrained_feature_perturbation", "C_conditional_empirical_or_mixed_copula_with_explicit_censoring", "B_survival_aware_local_interpolation", "D_self_supervised_masked_representation"],
            "deferred_or_not_recommended": ["E_CTGAN_TVAE_diffusion: infeasible without dependency approval and unjustified before A-D"],
            "why_standard_cpu_tools": "All recommended first-wave methods can be implemented with Python stdlib/NumPy/pandas/SciPy plus existing XGBoost; no new dependency or GPU is needed and Kaggle Install dependencies can remain empty.",
        },
        "limitations": [
            "Feasibility design only; no synthetic records generated, no model trained, no performance claim.",
            "Synthetic outcomes are not observed clinical evidence and cannot substitute for external validation.",
            "Copula/conditional generators may distort complex censoring and nonlinear dependencies; diagnostics and fold-isolated validation are mandatory.",
            "Estimated resources are rough CPU projections based on accepted M7/K03 measured runtimes, not M12B measurements.",
        ],
    }


def build_validation_protocol(repo_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    m9_4b = load_json(repo_root / "reports" / "m9_4_confirmation_evaluation.json")
    return {
        "schema_version": M12A_REPORT_SCHEMA,
        "milestone": "M12A",
        "stage": "F_validation_and_research_design",
        "date": config["date"],
        "config_sha256": None,
        **config["validation_protocol"],
        "historical_confirmation_record": {
            "evaluation_report_sha256": sha256_file(repo_root / "reports" / "m9_4_confirmation_evaluation.json"),
            "evaluation_markdown_sha256": sha256_file(repo_root / "reports" / "M9_4B_confirmation_evaluation.md"),
            "recommendation": m9_4b.get("recommendation", {}),
            "note": "Historical aggregate context only; confirmation outcomes must not be reopened/rescored and are not independent for K04.",
        },
        "proposed_m12b_m12c_scope_after_review": {
            "M12B": "CPU-only bounded augmentation feasibility panel on frozen 974-patient development partition / 15 frozen folds; methods A-D ratios 0/1/3; no GPU, no Kaggle notebook, no submission; exploratory.",
            "M12C": "Blocked until written external license/competition-use/independence/data-handling approval; then bounded shared-feature external validation/pretraining/auxiliary/representation panel only.",
            "no_automatic_promotion": True,
        },
    }


def build_markdown_report(
    config: Mapping[str, Any],
    config_sha: str,
    stage_a: Mapping[str, Any],
    registry: Mapping[str, Any],
    harmonization: Mapping[str, Any],
    augmentation: Mapping[str, Any],
    validation: Mapping[str, Any],
    deliverable_hashes: Mapping[str, str],
) -> str:
    sources = registry["sources"]
    lines: list[str] = []
    lines.append("# M12A — Data-Centric Survival Learning: External Data and Augmentation Feasibility Audit")
    lines.append("")
    lines.append(f"Date: {config['date']} | Milestone: M12A | Status: **COMPLETE locally (audit only)**")
    lines.append("")
    lines.append(f"- Starting checkpoint: `{config['starting_checkpoint']}`")
    lines.append(f"- Config: `configs/m12a_data_centric_research.json` SHA-256 `{config_sha}`")
    lines.append(f"- Stop condition: **`{config['decision']['stop_condition']}`**")
    lines.append("- Scope: CPU-only documentation/metadata audit; no model training, synthetic-data execution, external patient-level download, confirmation/test access, GPU execution, Kaggle notebook generation/execution or submission.")
    lines.append("")
    lines.append("## 1. Competitive context and immutable references")
    lines.append("")
    lb = config["owner_reported_leaderboard_context"]
    lines.append(f"Owner-reported public leaderboard ({lb['date']}, supplementary only): K01 0.66, K02 0.66, K03 0.70, K04.1a 0.70; best observed 0.82; nominal gap 0.12. The public leaderboard is not a tuning oracle; no leaderboard probing or hyperparameter search is authorized.")
    lines.append("")
    lines.append("K03 (`ENS_K02_XGBCOX_RANK`) and K04.1a remain immutable reference deployment solutions. K04.1a was trained on all 1,146 labeled registry patients, including the former 172-patient confirmation partition; no independent confirmation partition remains. Historical M9.4B confirmation aggregate evidence is not independent for K04 and must not be rescored.")
    lines.append("")
    lines.append("## 2. Stage A — Existing data and experiment opportunity audit")
    lines.append("")
    lines.append("### 2.1 Available modalities")
    lines.append("")
    lines.append("| Modality/table | Train rows | Patients (of 1,146) | Coverage | Content and clinical vs acquisition assessment |")
    lines.append("|---|---:|---:|---:|---|")
    main = stage_a["baseline_dataset_summary"]
    lines.append(f"| `train.csv` main table | {stage_a['available_modalities']['main_table']['rows']} | {stage_a['available_modalities']['main_table']['unique_patients']} | 100.0% | Baseline/tumor/treatment/main-table safety/medical-history/concomitant-medication columns plus targets; 293 non-target columns audited in M2 |")
    for t in stage_a["available_modalities"]["supplementary_tables"]:
        lines.append(f"| `{t['table']}` ({t['modality']}) | {t['rows_train']} | {t['unique_patients_train']} | {t['patient_coverage_fraction_of_1146']:.4f} | {t['content']}; {t['clinical_vs_acquisition_assessment']} |")
    lines.append("")
    lines.append("All feature days are \u226499 inclusive; Day 0 is included in baseline, negative days are prior history; no extrapolation. The six local test rows are synthetic schema fixtures excluded from all estimates. 1,146 registry training patients: 606 events / 540 censored; 974 development: 515/459; 172 confirmation: 91/81 (consumed).")
    lines.append("")
    lines.append("### 2.2 Deployed K03/K04.1a architecture feature inventory")
    lines.append("")
    lines.append("| Component | Family | Raw features | Production encoded | Blocks / space | Key source tables |")
    lines.append("|---|---|---:|---:|---|---|")
    for cid, comp in stage_a["deployed_architecture_inventory"]["components"].items():
        blocks = ", ".join(comp["blocks"]) if comp["blocks"] else str(comp["feature_space"])
        srcs = ", ".join(f"{k} ({v})" for k, v in comp["raw_feature_source_tables"].items())
        lines.append(f"| `{cid}` ({comp['m7_candidate_id']}) | {comp['model_kind']} | {comp['raw_feature_count']} | {comp['production_encoded_feature_count']} | {blocks} | {srcs} |")
    lines.append("")
    deployed = stage_a["deployed_architecture_inventory"]
    lines.append("Components A/B use only `clinical_baseline + ecog` (30 raw features; clinical_value_focused). Component C uses `F_SHARED_TRANSFER_V2` (146 raw features: clinical_baseline, enhancements, ECOG, vitals, QLQ-C30/BR23, ECG, and aggregated prior medication/radiotherapy/surgery summaries; 40 of 146 features are `partial_record_dependent`). **Not deployed:** safety/SAE, medical-history, concomitant-medication blocks (20 features, all explicit acquisition proxies) and 45 explicit acquisition diagnostic features.")
    lines.append("")
    lines.append("Deployed blocks: " + ", ".join(deployed["deployed_blocks_union"]) + ".")
    lines.append("")
    lines.append("### 2.3 Feature exclusions (and reasons)")
    lines.append("")
    for item in stage_a["feature_inventory_and_exclusions"]["excluded_or_restricted_feature_groups"]:
        lines.append(f"- **{item['group']}** ({item['count'] if item['count'] is not None else 'n/a'}): {item['reason']}")
    lines.append("")
    lines.append("M5 documents 211 unique features: 106 `none`, 65 `explicit_acquisition_proxy`, 40 `partial_record_dependent`. Acquisition-sensitive explicit features are excluded from all restricted transfer spaces; regression tests enforce zero acquisition-sensitive encoded columns under `clinical_value_focused`.")
    lines.append("")
    lines.append("### 2.4 Underutilized clinical information assessment")
    lines.append("")
    for item in stage_a["underutilized_clinical_information_assessment"]:
        lines.append(f"**{item['domain']}**")
        lines.append("")
        lines.append(f"- Available: {item['available_raw_structure']}")
        lines.append(f"- Evaluated: {item['what_was_evaluated']}")
        lines.append(f"- Clinical vs acquisition: {item['genuine_clinical_vs_acquisition']}")
        lines.append(f"- Opportunity/limitation: {item['underutilized_opportunity']}")
        lines.append(f"- Status: `{item['recommended_audit_status']}`")
        lines.append("")
    lines.append("### 2.5 Feature families evaluated only in restricted model families")
    lines.append("")
    for item in stage_a["features_evaluated_only_in_restricted_model_families"]:
        lines.append(f"- **{item['feature_family']}** — tested: {item['models_tested']}; limitation: {item['limitation']}")
    lines.append("")
    lines.append("### 2.6 Hypothesis / evidence register (rejected, weak, supported and incomplete)")
    lines.append("")
    lines.append("| Hypothesis | Status | Key evidence | Implication |")
    lines.append("|---|---|---|---|")
    for h in stage_a["hypothesis_evidence_register"]:
        ev = h["evidence"]
        # compact evidence string
        parts = []
        for k in list(ev.keys())[:6]:
            v = ev[k]
            if isinstance(v, dict):
                v = "; ".join(f"{kk}={vv}" for kk, vv in list(v.items())[:4])
            parts.append(f"{k}={v}")
        ev_text = "; ".join(parts).replace("|", "/")
        lines.append(f"| {h['hypothesis_id']}: {h['hypothesis']} | {h['status']} | {ev_text} | {h['implication']} |")
    lines.append("")
    lines.append("### 2.7 Unexplored interactions/representations and priorities")
    lines.append("")
    for item in stage_a["unexplored_interactions_and_representations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Highest-priority data-centric opportunities:")
    for item in stage_a["prioritized_opportunity_assessment"]["highest_priority_data_centric_opportunities"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Not to do / low priority:")
    for item in stage_a["prioritized_opportunity_assessment"]["lowest_priority_or_not_recommended"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### 2.8 Permutation/importance context (M10 accepted aggregate evidence)")
    lines.append("")
    lines.append("| Feature group | Mean clean−permuted C-index drop | Positive folds |")
    lines.append("|---|---:|---:|")
    for gid, rec in stage_a["deployed_architecture_inventory"]["interpretation_evidence"]["permutation_importance"].items():
        lines.append(f"| {gid} ({rec['label']}) | {rec['mean_clean_minus_permuted_c_index']:.6f} | {rec['fold_positive_mean_drop_count']}/{rec['eligible_fold_count']} |")
    lines.append("")
    lines.append("Permutation drops are predictive sensitivity, not causal or significance tests. Prior-history and longitudinal groups have small marginal permutation sensitivity relative to clinical baseline and ECOG, while longitudinal absence/thinning stresses cause material degradation; careful data-centric representations must address stability and acquisition/schedule confounding.")
    lines.append("")
    lines.append("## 3. Stage B/C — External clinical data discovery, compliance and licensing")
    lines.append("")
    lines.append(f"Search date: {registry['search_date']}. Method: {registry['search_method']}")
    lines.append("")
    lines.append("| Rank | Dataset | Classification | Verified size | Estimated/usable size | License/access blocker | Recommended use |")
    lines.append("|---:|---|---|---:|---|---|---|")
    for src in sorted(sources, key=lambda s: int(s["rank"])):
        verified = src["usable_population_size_verified"]
        est_items = src["usable_population_size_estimated"]
        est_str = "; ".join(
            f"{e['value'] if e['value'] is not None else 'unverified'} {e['unit']} ({e['provenance_type']})"
            for e in est_items[:2]
        )
        blockers = "; ".join(src["blockers"][:3]).replace("|", "/")
        rec = "; ".join(src["recommended_use"]).replace("|", "/")
        lines.append(f"| {src['rank']} | {src['name']} | `{src['classification']}` | {verified['value'] if verified['value'] is not None else 'unverified'} {verified['unit']} ({verified['provenance_type']}) | {est_str} | {blockers} | {rec} |")
    lines.append("")
    lines.append("Classification counts: " + ", ".join(f"{k}: {v}" for k, v in registry["classification_counts"].items()))
    lines.append("")
    lines.append("**Licensing and competition-compliance blockers:**")
    lines.append("- E01 MSK-CHORD: CC BY-NC-ND 4.0 — non-commercial + no-derivatives conflict with prize-bearing competition, sponsor business use and derived data sharing; exact release (commit `c3b2da6168ae72c3b9ced75912d9c5d105c3f70a`, 2024-11-19 per mbc-pfs) differs from current cBioPortal release; no acquisition or license acceptance authorized.")
    lines.append("- E02 GENIE BPC BRCA v1.0-public: Synapse controlled access, Terms of Use no-identification/no-redistribution, PRISSMM research-only notice; complete data restricted; possible overlap with E01 MSK patients; no access accepted.")
    lines.append("- E04 Project Data Sphere / E05 controlled trial IPD platforms: registration/custom platform agreements, no redistribution; competition/prize use unresolved; no modern CDK4/6 advanced breast cancer dataset identified; overlap risk with hidden interventional trial for controlled/sponsor trial IPD.")
    lines.append("- E03 Figshare 13365521: open spreadsheet is CC0 (verified via Figshare API), article CC BY 4.0; n=45 evaluable, PFS includes death, open file unverified without downloading; separate clinicopathological dataset restricted.")
    lines.append("- E06 METABRIC/E07 TCGA: public but clinically incompatible; E08 OPAL no public patient-level data; E09 Zenodo unverified rejected.")
    lines.append("")
    lines.append("Search queries and outcomes are recorded in `reports/m12a_external_dataset_registry.json` (`search_queries_log`, `unsuccessful_searches`).")
    lines.append("")
    lines.append("## 4. Stage D — Clinical and survival harmonization feasibility")
    lines.append("")
    lines.append("| Dataset | Classification | Treatment start identifiable | Day-99 landmark | Documented progression vs death/censoring | Shared feature compatibility | Recommended use |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in harmonization["matrix_rows"]:
        lines.append(f"| {row['dataset_id']} | `{row['classification']}` | {row['treatment_start_time_origin']} | {row['day99_landmark_feasible']} | {row['documented_progression_indicator']}; {row['event_vs_censoring_distinguishable']} | {row['shared_feature_compatibility']} | {row['recommended_use']} |")
    lines.append("")
    for finding in harmonization["global_harmonization_findings"]:
        lines.append(f"- {finding}")
    lines.append("")
    lines.append("Prospective canonical representation fields: treatment-start Day 0 origin, Day-99 eligibility flag, baseline covariates, Day-99 bounded features, documented progression flag/day, censoring/last-observation flag/day, event or censor time, treatment line/class/CDK4/6 exposure, source-domain indicator, feature missingness/endpoint-quality metadata. Full specification is in `reports/m12a_validation_protocol.json` and `reports/m12a_clinical_harmonization_matrix.csv`.")
    lines.append("")
    lines.append("## 5. Stage E — Survival-aware synthetic data feasibility (design only; not executed)")
    lines.append("")
    lines.append(f"Bounded ratio panel: {augmentation['bounded_ratio_panel']} (0 = clean; 1x and 3x synthetic-to-real records within each outer-training partition). Higher ratios deferred unless 3x shows consistent benefit and quality diagnostics pass. No synthetic data were generated in M12A.")
    lines.append("")
    lines.append("M7 prior augmentation was observation removal/thinning/dropout only (no synthetic values/records): M7_AFT_ECOG_MOD clean 0.643278 (+0.000412 vs K02, CI includes zero), M7_AFT_ECOG_STRONG 0.640784, transfer AFT worse (0.622264/0.616241, worst stress up to -0.0317), rank transfer ~0.631; no durable gain. M12B methods A-D are distinct new mechanisms.")
    lines.append("")
    lines.append("| ID | Method | CPU feasibility | Dependencies | Role / assessment |")
    lines.append("|---|---|---|---|---|")
    for m in augmentation["methods"]:
        deps = ", ".join(m["required_packages"])
        lines.append(f"| {m['method_id']} | {m['name']} | {m['cpu_compatible']} | {deps} | {m['description'][:180]}... |")
    lines.append("")
    lines.append("Recommended first-wave methods:")
    for m in augmentation["recommended_methods_summary"]["recommended_first_wave"]:
        lines.append(f"- {m}")
    lines.append(f"- Deferred: {augmentation['recommended_methods_summary']['deferred_or_not_recommended'][0]}")
    lines.append("")
    lines.append("Bounded M12B candidate panel (7 predeclared candidates; locked K03 architecture for A-C; D fixed representation adapter; no hyperparameter search):")
    for c in augmentation["bounded_m12b_candidate_panel"]:
        lines.append(f"- `{c['candidate_id']}`: method {c['method']}, ratio {c['synthetic_ratio']} — {c['description']}")
    lines.append("")
    lines.append("Mandatory synthetic quality/privacy guards: generator fit strictly outer-training-only; zero hard clinical-constraint violations; exact duplicate rejection; nearest-neighbor and real-vs-synthetic discriminator diagnostics; event fraction/KM/censoring comparison; synthetic flag; no validation/confirmation/test generation or inference use; per-patient weight normalization where supported.")
    lines.append("")
    lines.append("## 6. Stage F — Validation and research design")
    lines.append("")
    vp = validation
    lines.append("- Frozen development population: 974 patients (515 events / 459 censored), 15 outer folds (5 folds × 3 repeat seeds 2027/2028/2029), 3 inner folds; M3 config SHA-256 `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`.")
    lines.append("- Confirmation partition (172 patients, 91/81) is consumed and now in K04 training; **do not reopen or rescore**. All new development results are exploratory because development folds have been used extensively.")
    lines.append("- Development reference: K03 clean 0.649927529242; worst frozen S05d 0.642222758886; mean frozen 0.647185483631; worst schedule 0.645894920163; mean schedule 0.648129485001; same-fold 2027 reference 0.656512461210. K04.1a production reference is immutable and cannot be evaluated on development folds in-sample.")
    lines.append("- Metric: official within-study lifelines concordance; local primary registry repeat-averaged within-fold C-index; no pooled global OOF; paired bootstrap B=2000 seed=3201 fixed OOF; clinical-trial outcomes unavailable locally so official combined score cannot be claimed.")
    lines.append("- M12B design: 7-candidate panel; Stage B repeat-2027 five-fold screen vs K03 same-fold; Stage C all 15 folds + 13 frozen robustness + 7 schedule stresses + pseudo-domain diagnostics + paired bootstrap; predeclared progression rules mirror accepted M9 Route A/B gates; no promotion from M12B alone and close branch if negative.")
    lines.append("- M12C design (conditional on approval): shared-feature external validation/pretraining/auxiliary-task/unsupervised-representation panel only; explicit endpoint harmonization; no death-to-progression recoding; no masked-code mapping; no combining E01/E02 as independent; separate external validation required.")
    lines.append("")
    lines.append("## 7. Decision report")
    lines.append("")
    lines.append("### 7.1 Ranked external-dataset shortlist")
    for i, sid in enumerate(config["decision"]["ranked_external_dataset_shortlist"], 1):
        src = next(s for s in sources if s["dataset_id"] == sid)
        lines.append(f"{i}. **{sid}** — classification `{src['classification']}`; {src['classification_reason']}")
    lines.append("")
    lines.append("### 7.2 Verified versus estimated cohort sizes")
    lines.append("- Verified from public metadata/publications only: E01 MSK-CHORD 5,368 breast cancer patients; E01 mbc-pfs derived metastatic cohort 2,881 patients / 8,791 lines (reported in public manuscript, not independently recomputed); E01 first-line CDK4/6 HR+/HER2- 1,690 (conference abstract only); E02 BPC BRCA v1.0-public 1,130 patients; E02 abstract 1,045 analyzed/818 metastatic (different release/analysis); E03 45 evaluable of 50 enrolled; E08 623 first-line published registry patients; E06 2,509 primary patients.")
    lines.append("- **No verified Day-99 landmark-eligible documented-progression cohort count exists for any external source** because no patient-level data were downloaded or harmonized.")
    lines.append("")
    lines.append("### 7.3 Licensing and compliance blockers")
    lines.append("- No external source is cleared for acquisition/integration in M12A. E01 requires written CC BY-NC-ND/commercial/no-derivatives clarification; E02 requires written permission for no-redistribution/competition-use/PRISSMM terms; E03 is CC0 open but endpoint/content unverified and n=45; E04/E05/E08 restricted/no public IPD; E06/E07 incompatible; E09 rejected.")
    lines.append("- Do not accept licenses/data-use agreements on Owner's behalf; do not download external patient-level data; do not create external Kaggle datasets; do not redistribute source material.")
    lines.append("")
    lines.append("### 7.4 Clinical and survival compatibility summary")
    lines.append("- E01 has the richest compatible advanced breast cancer treatment/progression/ECOG timeline but endpoint pipeline death recoding must be removed and release pinned; shared features limited vs full competition schema.")
    lines.append("- E02 has treatment intervals and PRISSMM PFS/OS but limited shared features (no ECOG/QoL/vitals/ECG documented), controlled terms and possible MSK patient overlap with E01.")
    lines.append("- E03 has baseline clinical/ECOG-type variables and ctDNA, but combined PFS including death, tiny n, single-center design and unverified open-file columns; external feasibility only if approved.")
    lines.append("- Progression/censoring separation is not established for any candidate; all require explicit documented-progression derivation and no death-only recoding.")
    lines.append("")
    lines.append("### 7.5 Recommended CPU-compatible augmentation methods")
    lines.append("- First wave: A clinically constrained perturbation (with recomputed temporal features); C conditional empirical/mixed-copula synthetic cohorts with explicit event/censoring generation; B survival-aware local interpolation only within same-event-status comparable training pairs; D self-supervised masked-feature low-rank representation without held-out outcomes.")
    lines.append("- Deferred: E CTGAN/TVAE/tabular diffusion (dependency/runtime/justification absent; not allowed without separate Architect approval).")
    lines.append("")
    lines.append("### 7.6 Estimated implementation cost and computational resources")
    for k, v in augmentation["estimated_implementation_cost_and_resources"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("- M12A local audit execution itself is lightweight CPU-only metadata/report generation; no model training; runtime and peak RSS measured in execution log.")
    lines.append("")
    lines.append("### 7.7 Bounded experimental proposal for M12B and M12C")
    lines.append("- M12B: 7-candidate 0/1x/3x augmentation panel on frozen development 15 folds; Stage B 2027 screen then Stage C full evaluation; strict fold-local generator fitting; synthetic quality diagnostics; no GPU/notebook/submission; close branch on negative.")
    lines.append("- M12C: gated on written license/access/independence/data-handling clearance; bounded 4-use-case shared-feature external panel; private approved storage only; no acquisition until approved; separate external validation requirement.")
    lines.append("")
    lines.append("### 7.8 Explicitly rejected/previously exhausted hypotheses")
    for h in stage_a["hypothesis_evidence_register"]:
        if h["status"] in ("negative_in_available_CPU_evidence", "neutral_to_negative", "negligible_or_negative", "mixed_negative_overall", "weak_or_negative", "negative", "mixed_weak_high_stress_sensitivity", "weak_nominal_signal_but_material_absence_stress", "not_supported_so_far_under_restricted_linear_evaluation_but_confounded"):
            lines.append(f"- {h['hypothesis_id']} ({h['status']}): {h['hypothesis']}")
    lines.append("- Observation thinning/dropout augmentation (M7) is exhausted; M12B must not repeat it.")
    lines.append("- Foundation-model standalone/bagging/seed/complementary ablation branches (M8A/M9.x) closed negative; no arbitrary hyperparameter/seed sweeps.")
    lines.append("- Missingness/acquisition proxies are rejected as transferable predictors; safety/MH/CM coarse counts low priority.")
    lines.append("")
    lines.append("### 7.9 Integrity and preservation")
    lines.append(f"- Protected tracked files verified by SHA-256: {len(config['integrity_requirements']['preserved_tracked_files_sha256'])}; raw competition CSVs: {len(config['integrity_requirements']['raw_csv_files_sha256'])}/19; M3 config and manifest hashes verified; K01-K04.1a configs/notebooks and M10/M11/M9.4B evidence preserved; no root `submission.csv`.")
    lines.append("- Committed reports are aggregate-only; no patient identifiers; no external patient-level data downloaded or stored.")
    lines.append("")
    lines.append("### 7.10 Deliverable hashes")
    for rel, digest in deliverable_hashes.items():
        lines.append(f"- `{rel}`: SHA-256 `{digest}`")
    lines.append(f"- `configs/m12a_data_centric_research.json`: SHA-256 `{config_sha}`")
    lines.append("")
    lines.append("## 8. Stop condition and next action")
    lines.append("")
    lines.append(f"**{config['decision']['stop_condition']}**")
    lines.append("")
    lines.append(config["decision"]["recommended_disposition"])
    lines.append("")
    lines.append("No external patient-level dataset acquisition, synthetic-data campaign, model training, GPU execution, notebook generation, Kaggle submission or autonomous milestone advancement occurred or is authorized in M12A. Commit/push this audit and await Architect review and separate Owner authorization.")
    lines.append("")
    return "\n".join(lines)
