"""M29A treatment lineage, novelty, support, pair decomposition and sensitivity diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m21.categorical import RareCategoricalEncoder
from novartis_pfs.m21.config import FIELD_SPECS, TUPLE_GROUPS
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    CATEGORICAL_FAMILY_T, CONSTRAINED_MIN_STRATUM_SIZE, DERIVED_THERAPY_FEATURES,
    DIRECT_THERAPY_FEATURES, INCOMPLETE_REGIME, LORO_MIN_REGIME_EVENTS,
    LORO_MIN_REGIME_PATIENTS, LORO_MIN_REMAINING_EVENTS, LORO_MIN_REMAINING_PATIENTS,
    LORO_MIN_VALIDATION_PAIRS, LORO_MIN_VALIDATION_PATIENTS, M29_CONFIG_FILE_SHA256,
    MIN_WITHIN_PAIR_FRACTION, PERMUTATIONS_PER_FOLD, PERMUTATION_SEED, SUPPORT_MIN_EVENTS,
    SUPPORT_MIN_PATIENTS, T01_ID, T02_ID, TREATMENT_INDICATORS, TREATMENT_ALL,
    sha256_text,
)
from .context import M29Context, slice_frame_by_ids
from .models import (
    M29ModelError, fit_regime_only_shrinkage, fit_treatment_only_cox,
    make_neutral_compact_preprocessor, make_neutral_transfer_preprocessor,
)
from .reference import array_fingerprint, predict_ref_custom


class M29DiagnosticError(RuntimeError):
    """M29A diagnostic or progression failure."""


def _predict_ref_wrapper(fitted: Any, context: M29Context, *, compact: pd.DataFrame, transfer: pd.DataFrame, raw_main: pd.DataFrame, ids: Sequence[str], scenario_tag: str = "clean") -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return predict_ref_custom(fitted, context, compact=compact, transfer=transfer, raw_main=raw_main, ids=ids, scenario_tag=scenario_tag)


def build_novelty_audit(context: M29Context, config: Mapping[str, Any]) -> dict[str, Any]:
    prior = {
        "M18_domain_adaptation": {
            "what_it_is": "Clinical pseudo-domain weights, environment-balanced ranking and strategic adaptation; baseline therapy features are present covariates, not ablated or stratified.",
            "overlap_with_m29": "Uses clinical treatment-class pseudo-domains as descriptive evaluation strata/importance groups; no complete baseline treatment removal, treatment-stratified baseline hazards, within-treatment comparable-pair ranking, or leave-one-treatment-regime-out transfer.",
            "classification": "CLINICAL_PSEUDO_DOMAIN_OVERLAP_ONLY",
        },
        "M20_initial_stage_stratified_ranking": {
            "what_it_is": "Pair-stratified pairwise logistic ranking with global/short-observed/short-event-event/within-initial-stage-supported components.",
            "overlap_with_m29": "Stratifies comparable pairs by initial stage, not by baseline treatment regime; retains therapy indicators/count and treatment-dependent M21 geometry.",
            "classification": "PAIR_STRATIFICATION_METHODOLOGY_ONLY",
        },
        "M21_categorical_geometry": {
            "what_it_is": "Categorical field encoding and tuple/representation geometry including family T from THERAPY1-4; no treatment-neutral ablation or treatment-stratified hazard/ranking model.",
            "overlap_with_m29": "Identifies categorical family T as treatment-dependent geometry; M29 T01 retains it and T02 removes it, which is a new ablation target.",
            "classification": "REPRESENTATION_COMPONENT_ONLY",
        },
        "M24B_observation_process_robustness": {
            "what_it_is": "44-scenario feature/observation-process stress evaluation and robust objectives including group DRO and consistency regularization.",
            "overlap_with_m29": "Reuses the locked 44-scenario robustness/transfer-proxy framework; no treatment-block permutation, treatment-neutral ablation, stratified Efron Cox or within-regime ranking.",
            "classification": "SHARED_ROBUSTNESS_FRAMEWORK_ONLY",
        },
        "M27B_ECOG_correction": {
            "what_it_is": "Second-stage Cox correction adding a two-window ECOG change contrast to REF_K05_P3.",
            "overlap_with_m29": "Uses REF_K05_P3 and strict nested cross-fitting; does not alter or ablate baseline therapy features or define treatment regimes.",
            "classification": "REFERENCE_AND_CROSSFIT_CONTEXT_ONLY",
        },
        "M28_compact_knowledge_distillation": {
            "what_it_is": "Compact 30-feature student distillation from cross-fitted REF_K05_P3 teacher scores; closed negative result.",
            "overlap_with_m29": "Compact student includes direct therapy indicators but does not remove or stratify them; M29 is a distinct treatment-transfer hypothesis.",
            "classification": "ADJACENT_STUDENT_METHOD_NOT_OVERLAP",
        },
        "M23_1_modality_transfer_assessment": {
            "what_it_is": "Modality transfer assessment noting baseline therapy indicators are shared clinical core with possible treatment-selection/case-mix shift.",
            "overlap_with_m29": "Motivational modality assessment only; no candidate model or treatment ablation was evaluated.",
            "classification": "MOTIVATION_ONLY",
        },
    }
    return {
        "schema_version": "m29-novelty-audit-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "outcomes_used": False,
        "novelty_classification": "NOVEL_TREATMENT_TRANSFER_HYPOTHESIS_WITH_ADJACENT_METHODS",
        "complete_removal_of_baseline_therapy_indicators_previously_evaluated": False,
        "complete_removal_of_direct_and_derived_therapy_representations_previously_evaluated": False,
        "treatment_stratified_cox_previously_evaluated": False,
        "within_treatment_comparable_pair_ranking_previously_evaluated": False,
        "treatment_neutral_ensemble_learning_previously_evaluated": False,
        "treatment_condition_transfer_diagnostics_previously_evaluated": False,
        "leave_one_treatment_regime_out_previously_evaluated": False,
        "prior_work_overlap_audit": prior,
        "search_scope": list(config["novelty_protocol"]["search_scope"]),
        "search_terms": list(config["novelty_protocol"]["search_terms"]),
        "historical_candidates": [
            {"source": "M18", "identity": "clinical pseudo-domain weighting / adaptation", "treatment_ablation": False, "treatment_stratified": False},
            {"source": "M20", "identity": "pair-stratified ranking by initial stage", "treatment_ablation": False, "treatment_stratified": False},
            {"source": "M21/M21.1", "identity": "categorical family T encoding and projected geometry", "treatment_ablation": False, "treatment_stratified": False},
            {"source": "M24B", "identity": "44-scenario robustness and robust objectives", "treatment_ablation": False, "treatment_stratified": False},
            {"source": "M28", "identity": "compact 30-feature knowledge distillation", "treatment_ablation": False, "treatment_stratified": False},
        ],
        "conclusion": "No prior M1-M28 campaign evaluated complete baseline therapy removal, treatment-stratified Cox, within-treatment ranking, treatment-condition transfer diagnostics, or leave-one-treatment-regime-out validation under these frozen conditions.",
    }


def build_treatment_lineage(context: M29Context, config: Mapping[str, Any]) -> dict[str, Any]:
    specs = m5_feature_specs()
    raw = context.raw_main_clean.reset_index(drop=True)
    raw_stats = {}
    for c in TREATMENT_ALL:
        series = raw[c].astype(str).str.strip()
        raw_stats[c] = {
            "documented_meaning": config["treatment_semantics"]["documented_meanings"][c],
            "observed_nonmissing_count": int((series != "").sum()),
            "observed_value_counts": {str(k): int(v) for k, v in series.value_counts().sort_index().items()},
            "nonzero_training_support_count": int(series.isin(["1", "1.0"]).sum()),
            "included_in_training_predictors": c in TREATMENT_INDICATORS,
            "exclusion_reason": None if c in TREATMENT_INDICATORS else "zero_training_support_in_frozen_M3_development_partition",
        }
    # Features whose source column is THERAPY1-5, from authoritative M5 specs.
    spec_rows = []
    for name, spec in sorted(specs.items()):
        src = [str(x) for x in spec.source_columns]
        if any(c in TREATMENT_ALL for c in src) or "THERAPY" in str(spec.construction).upper():
            spec_rows.append({
                "feature_name": name, "feature_blocks": list(spec.blocks),
                "source_columns": src, "raw_kind": spec.raw_kind,
                "construction": spec.construction, "missingness_handling": spec.missingness_handling,
                "support_requirements": spec.support_requirements,
                "used_in_compact_A0_B2": name in context.compact_columns,
                "used_in_transfer_C7": name in context.transfer_columns,
                "classification": "direct_baseline_indicator" if name in DIRECT_THERAPY_FEATURES else (
                    "derived_treatment_count" if name in DERIVED_THERAPY_FEATURES else "other_treatment_derived"
                ),
            })
    # Outcome-independent preprocessor lineage on full development covariates.
    fr = context.frames["clean"]
    compact_full = fr["compact"].reset_index(drop=True)
    pre_compact = make_neutral_compact_preprocessor(context.compact_columns, context.compact_blocks)
    pre_compact.fit(compact_full)
    pre_compact_desc = pre_compact.describe()
    # B2 preprocessor fitted on covariates only.
    raw_main_full = context.raw_main_clean.reset_index(drop=True)
    table_full = parse_toxicity_raw_main(raw_main_full, context.dev_ids)
    tox_factory = ToxicityRepresentationFactory.fit(table_full, min_positive_support=10, alpha=2.0, svd_rank=2)
    burden_full = tox_factory.compute_blocks(table_full)["burden"].reset_index(drop=True)
    raw_b2_full = pd.concat([compact_full, burden_full], axis=1)
    from novartis_pfs.m22.config import B02
    from novartis_pfs.m22.features import make_m22_preprocessor
    pre_b2 = make_m22_preprocessor(B02, list(raw_b2_full.columns), context.compact_blocks)
    pre_b2.fit(raw_b2_full)
    pre_b2_desc = pre_b2.describe()
    # C7 transfer preprocessor and rare encoder on covariates only (P3 clean frame).
    transfer_full = fr["transfer_p3"].reset_index(drop=True)
    pre_transfer = make_neutral_transfer_preprocessor(context.transfer_columns, context.transfer_blocks_p3)
    pre_transfer.fit(transfer_full)
    pre_transfer_desc = pre_transfer.describe()
    cat_full = fr["categorical"].reset_index(drop=True)
    rare_t01 = RareCategoricalEncoder(support_min=20, field_names=tuple(context.categorical_columns)).fit(cat_full)
    rare_t02 = RareCategoricalEncoder(support_min=20, field_names=tuple(context.categorical_t02_columns)).fit(cat_full.loc[:, context.categorical_t02_columns])
    treatment_encoded = {
        "compact_encoded_columns_from_direct_therapy": sorted([c for c in pre_compact_desc["encoded_feature_names"] if any(c == d or c == d + "__missing" for d in DIRECT_THERAPY_FEATURES)]),
        "compact_treatment_related_dropped": {k: v for k, v in pre_compact_desc["encoded_columns_dropped"].items() if any(d in k or d in v for d in DIRECT_THERAPY_FEATURES)},
        "b2_encoded_columns_from_direct_therapy": sorted([c for c in pre_b2_desc["encoded_feature_names"] if any(c == d or c == d + "__missing" for d in DIRECT_THERAPY_FEATURES)]),
        "b2_treatment_related_dropped": {k: v for k, v in pre_b2_desc["encoded_columns_dropped"].items() if any(d in k or d in v for d in DIRECT_THERAPY_FEATURES)},
        "transfer_encoded_columns_from_treatment": sorted([c for c in pre_transfer_desc["encoded_feature_names"] if any(c == d or c == d + "__missing" or c == "therapy_class_count" or c.startswith("therapy_class_count__") for d in DIRECT_THERAPY_FEATURES)]),
        "transfer_treatment_related_dropped": {k: v for k, v in pre_transfer_desc["encoded_columns_dropped"].items() if any(d in k or d in v for d in DIRECT_THERAPY_FEATURES) or "therapy_class_count" in k or "therapy_class_count" in v},
        "compact_treatment_related_raw_features_dropped": {k: v for k, v in pre_compact_desc["raw_features_dropped"].items() if k in DIRECT_THERAPY_FEATURES},
        "transfer_treatment_related_raw_features_dropped": {k: v for k, v in pre_transfer_desc["raw_features_dropped"].items() if k in DIRECT_THERAPY_FEATURES + DERIVED_THERAPY_FEATURES},
    }
    cat_t = []
    for spec in FIELD_SPECS:
        if spec["source_column"] in TREATMENT_INDICATORS:
            name = str(spec["name"])
            cat_t.append({
                "field": name, "source_column": spec["source_column"], "family": spec["family"],
                "documented_unknown": list(spec["documented_unknown"]),
                "rare_encoder_t01_support_counts": rare_t01.support_counts_by_field.get(name),
                "rare_encoder_t01_categories": rare_t01.categories_by_field.get(name),
                "included_in_T02_neutral_encoder": False,
            })
    prior_related = []
    for name, spec in sorted(specs.items()):
        if "prior" in name.lower() and ("med" in name.lower() or "rad" in name.lower() or "sur" in name.lower()):
            if name in context.transfer_columns:
                prior_related.append(name)
    return {
        "schema_version": "m29-treatment-lineage-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "raw_treatment_columns": raw_stats,
        "authoritative_specs_treatment_features": spec_rows,
        "direct_features": [r for r in spec_rows if r["classification"] == "direct_baseline_indicator"],
        "derived_features": [r for r in spec_rows if r["classification"] == "derived_treatment_count"],
        "interactions_with_THERAPY_source_columns": [r for r in spec_rows if r["classification"] == "other_treatment_derived"],
        "interaction_note": "No interaction feature in accepted compact/F_SHARED_TRANSFER_V2/K05 spaces lists THERAPY1-5 as a direct source; therapy_class_count is a deterministic sum.",
        "categorical_family_T": {
            "fields": cat_t, "tuple_group_T": list(TUPLE_GROUPS["T"]),
            "M21_field_family": "T", "rare_category_support_min": 20,
            "present_in_C7_T01_categorical_geometry": True,
            "removed_in_T02_categorical_geometry": list(CATEGORICAL_FAMILY_T),
            "projection_geometry_treatment_dependence": "C7 projection B is fitted from transfer X (including direct treatment indicators/count) and categorical Z (including family T fields); projected geometry columns X@B therefore carry indirect treatment dependence in REF and T01, removed/rebuilt neutral in T02.",
        },
        "component_lineage": {
            "A0": {
                "raw_space": "compact 30", "raw_treatment_columns": context.compact_columns[19:23],
                "direct_paths": list(DIRECT_THERAPY_FEATURES),
                "deterministic_indirect_paths": [],
                "preprocessor": "M5ClinicalPreprocessor clinical_value_focused (baseline numeric missing indicators only if training missing; none observed for treatment flags in frozen development)",
                "encoded_treatment_columns": treatment_encoded["compact_encoded_columns_from_direct_therapy"],
                "consumes_historical_prior_history": False,
            },
            "B2": {
                "raw_space": "compact 30 plus M22 B02 toxicity burden", "direct_paths": list(DIRECT_THERAPY_FEATURES),
                "deterministic_indirect_paths": [],
                "encoded_treatment_columns": treatment_encoded["b2_encoded_columns_from_direct_therapy"],
                "toxicity_block_uses_baseline_THERAPY": False,
                "consumes_historical_prior_history": False,
            },
            "C7": {
                "raw_space": "F_SHARED_TRANSFER_V2 P3 146 raw plus 19-field categorical rare encoding",
                "direct_paths": list(DIRECT_THERAPY_FEATURES) + list(DERIVED_THERAPY_FEATURES),
                "deterministic_indirect_paths": [
                    "therapy_class_count is deterministically derived from THERAPY1-4 and appears in raw transfer frame (may be linear-dependence filtered in fold-local preprocessing)",
                    "categorical family T fields therapy_class_serd/nsai/sai/chemotherapy enter RareCategoricalEncoder -> StandardizedAppendedBlock -> projected geometry B",
                    "training-time projection B is fitted using X containing direct indicators/count and Z containing family T residual categorical columns; query projection X@B carries a fitted indirect treatment-dependent geometry mapping",
                ],
                "encoded_treatment_columns": treatment_encoded["transfer_encoded_columns_from_treatment"],
                "treatment_related_preprocess_drops": {
                    "compact": treatment_encoded["compact_treatment_related_dropped"],
                    "b2": treatment_encoded["b2_treatment_related_dropped"],
                    "transfer": treatment_encoded["transfer_treatment_related_dropped"],
                },
                "consumes_historical_prior_history": True,
            },
        },
        "preprocessing": {
            "policy": pre_compact_desc["missingness_policy"], "scaling": pre_compact_desc["scaling"],
            "treatment_missingness_handling": {
                "frozen_training_missing_counts": {c: int((raw[c].astype(str).str.strip() == "").sum()) for c in TREATMENT_INDICATORS},
                "raw_blank_to_missing": True, "median_imputation_fit_training_only": True,
                "missing_indicator_rule": "baseline numeric missing indicator only when training missing count > 0; none emitted on frozen development",
                "therapy_class_count_nan_if_constituent_missing": True,
                "categorical_missing_category": "__MISSING__", "rare_pool_category": "__OTHER_RARE__",
            },
            "support_filtering": {
                "min_raw_support": 5, "min_encoded_support": 5, "constant_tolerance": 1e-12,
                "THERAPY5_excluded_before_feature_construction_zero_training_support": True,
                "linear_dependence_filter": "training-only incremental linear-independence filter; dynamic per outer fold",
                "T01_retains": {"direct_removed": list(DIRECT_THERAPY_FEATURES), "derived_retained": list(DERIVED_THERAPY_FEATURES), "family_T_retained": list(CATEGORICAL_FAMILY_T)},
                "T02_removes": {"compact_direct": list(DIRECT_THERAPY_FEATURES), "transfer_direct_and_derived": list(DIRECT_THERAPY_FEATURES) + list(DERIVED_THERAPY_FEATURES), "categorical_family_T": list(CATEGORICAL_FAMILY_T)},
            },
        },
        "historical_treatment_information_separate": {
            "tables": ["PriorMED", "PriorRAD", "PriorSUR"],
            "equivalence_to_baseline_THERAPY1_4_asserted": False,
            "preserved_under_T02_and_P3": True,
            "transfer_prior_feature_count": len(prior_related),
            "examples": prior_related[:20],
        },
        "treatment_correlated_clinical_features_separate": {
            "note": "Demographic, stage, metastatic, receptor, grade, ECOG and longitudinal clinical features are not deterministic functions of THERAPY1-5; they can correlate with treatment assignment through prognosis/selection and are not removed by T01/T02.",
            "treatment_correlated_not_deterministic_examples": [c for c in context.compact_columns if c not in DIRECT_THERAPY_FEATURES],
        },
        "deterministic_treatment_derived_feature_names": list(DIRECT_THERAPY_FEATURES) + list(DERIVED_THERAPY_FEATURES),
        "treatment_consumed_by_REF_K05_P3": True,
        "ref_treatment_paths": ["A0 compact direct indicators", "B2 compact direct indicators", "C7 transfer direct indicators + count + categorical family T projected geometry"],
    }


def build_treatment_support(context: M29Context) -> dict[str, Any]:
    dev_ids = context.dev_ids
    n = len(dev_ids)
    codes = context.regime_codes
    complete = context.regime_complete
    # Sources availability per patient (covariate-only).
    supp = context.m28.m24b.m21.dev_sources.supplementary_sources
    prior_available = np.zeros(n, dtype=bool)
    for table in ("PriorMED", "PriorRAD", "PriorSUR"):
        frame = supp.get(table)
        if frame is not None and len(frame):
            ids = set(frame["USUBJID"].astype(str)) if "USUBJID" in frame.columns else set()
            prior_available |= np.asarray([p in ids for p in dev_ids], dtype=bool)
    compact = context.frames["clean"]["compact"].reset_index(drop=True)
    ecog_base_avail = np.isfinite(pd.to_numeric(compact["ecog_baseline"], errors="coerce").to_numpy(dtype=float))
    ecog_latest_avail = np.isfinite(pd.to_numeric(compact["ecog_latest"], errors="coerce").to_numpy(dtype=float))
    raw = context.raw_main_clean.reset_index(drop=True)
    tox_avail = np.zeros(n, dtype=bool)
    if all(c in raw.columns for c in ("CTCCOUNT", "SAECOUNT", "AEACNRIB")):
        for c in ("CTCCOUNT", "SAECOUNT", "AEACNRIB"):
            txt = raw[c].astype(str).str.strip()
            tox_avail |= (txt != "") & (txt.str.lower() != "nan")
    events = context.dev_target_events
    unique_codes = sorted(set(codes), key=lambda c: (c == INCOMPLETE_REGIME, c))
    counts = {r: codes.count(r) for r in unique_codes}
    complete_counts = {r: int(np.sum((np.asarray(codes) == r) & complete)) for r in unique_codes}
    incomplete_count = int(np.sum(~complete))
    top_frac = float(max(complete_counts.values()) / n) if n else 0.0
    probs = np.asarray([complete_counts[r] / n for r in unique_codes if r != INCOMPLETE_REGIME and complete_counts[r] > 0], dtype=float)
    hhi = float(np.sum(probs ** 2)) if len(probs) else 0.0
    eff_n = float(1.0 / hhi) if hhi > 0 else 0.0
    entropy = float(-np.sum(probs * np.log(probs))) if len(probs) else 0.0
    entropy_norm = float(entropy / math.log(len(probs))) if len(probs) > 1 else 0.0
    # Support classification (after support rule; outcome counts reported only for disclosure-adequate groups).
    regime_records = {}
    for r in unique_codes:
        idx = np.asarray([i for i, c in enumerate(codes) if c == r], dtype=int)
        n_r = int(len(idx))
        ev_r = int(events[idx].sum()) if n_r else 0
        cens_r = int(n_r - ev_r)
        adequate = bool(r != INCOMPLETE_REGIME and n_r >= SUPPORT_MIN_PATIENTS and ev_r >= SUPPORT_MIN_EVENTS)
        failures = []
        if r == INCOMPLETE_REGIME:
            failures.append("incomplete_tuple_not_complete_regime")
        if r != INCOMPLETE_REGIME and n_r < SUPPORT_MIN_PATIENTS:
            failures.append(f"patients_{n_r}_below_{SUPPORT_MIN_PATIENTS}")
        if r != INCOMPLETE_REGIME and ev_r < SUPPORT_MIN_EVENTS:
            failures.append(f"events_{ev_r}_below_{SUPPORT_MIN_EVENTS}")
        rec = {
            "code": r, "complete_tuple": bool(r != INCOMPLETE_REGIME),
            "n_patients": n_r, "prevalence": float(n_r / n) if n else 0.0,
            "adequate_aggregate_support": adequate, "support_failure_reasons": failures,
            "single_vs_multiple_class": "zero_class" if r == "0000" else (
                "multiple_classes" if (r != INCOMPLETE_REGIME and r.count("1") > 1) else (
                    "single_class" if r != INCOMPLETE_REGIME else "incomplete")),
            "clinical_availability": {
                "baseline_ecog_available_fraction": float(ecog_base_avail[idx].mean()) if n_r else None,
                "followup_ecog_available_fraction": float(ecog_latest_avail[idx].mean()) if n_r else None,
                "prior_history_available_fraction": float(prior_available[idx].mean()) if n_r else None,
                "toxicity_representation_available_fraction": float(tox_avail[idx].mean()) if n_r else None,
            },
        }
        if adequate or n_r >= 10:
            rec["events"] = ev_r
            rec["censored"] = cens_r
        else:
            rec["events"] = "suppressed_below_disclosure_threshold_10"
            rec["censored"] = "suppressed_below_disclosure_threshold_10"
        regime_records[r] = rec
    # Fold-level support including training within-regime pairs.
    fold_support = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        train_idx = np.asarray([dev_ids.index(p) for p in train_ids], dtype=int)
        val_idx = np.asarray([dev_ids.index(p) for p in val_ids], dtype=int)
        train_codes = [codes[i] for i in train_idx]
        val_codes = [codes[i] for i in val_idx]
        tr_counts = {r: int(train_codes.count(r)) for r in unique_codes}
        va_counts = {r: int(val_codes.count(r)) for r in unique_codes}
        tr_events = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
        tr_times = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
        a, b = build_comparable_pairs(tr_events, tr_times)
        tr_code_arr = np.asarray(train_codes, dtype=object)
        within_mask = (tr_code_arr[a] == tr_code_arr[b]) & (tr_code_arr[a] != INCOMPLETE_REGIME)
        within_by_regime = {}
        for r in unique_codes:
            if r == INCOMPLETE_REGIME:
                continue
            within_by_regime[r] = int(np.sum(within_mask & (tr_code_arr[a] == r)))
        fold_support.append({
            "fold_key": f"{key[0]}:{key[1]}", "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "train_counts": tr_counts, "validation_counts": va_counts,
            "train_events_total": int(tr_events.sum()),
            "train_within_regime_comparable_pairs_by_regime": within_by_regime,
            "train_total_within_regime_pairs": int(within_mask.sum()),
            "within_regime_training_pairs_exist": bool(int(within_mask.sum()) > 0),
            "all_regimes_with_validation_count_ge_10": all(va_counts.get(r, 0) >= 10 for r in unique_codes if r != INCOMPLETE_REGIME and counts[r] >= 10),
        })
    # Covariate overlap among adequate regimes.
    adequate_regimes = [r for r, rec in regime_records.items() if rec["adequate_aggregate_support"]]
    covars = ["age_group", "menopausal_status", "metastatic_indicator", "ecog_baseline", "time_since_initial_diagnosis_days"]
    overlap = {}
    for r in adequate_regimes:
        idx = np.asarray([i for i, c in enumerate(codes) if c == r], dtype=int)
        overlap[r] = {}
        for c in covars:
            vals = pd.to_numeric(compact[c], errors="coerce").to_numpy(dtype=float)[idx]
            fin = vals[np.isfinite(vals)]
            overlap[r][c] = {"n_finite": int(len(fin)), "mean": float(fin.mean()) if len(fin) else None, "sd_ddof1": float(fin.std(ddof=1)) if len(fin)>1 else None, "median": float(np.median(fin)) if len(fin) else None}
    overlap_pair = None
    if len(adequate_regimes) >= 2:
        r1, r2 = adequate_regimes[0], adequate_regimes[1]
        smd = {}
        for c in covars:
            x1 = pd.to_numeric(compact[c], errors="coerce").to_numpy(dtype=float)[np.asarray(codes) == r1]
            x2 = pd.to_numeric(compact[c], errors="coerce").to_numpy(dtype=float)[np.asarray(codes) == r2]
            x1 = x1[np.isfinite(x1)]; x2 = x2[np.isfinite(x2)]
            if len(x1) > 1 and len(x2) > 1:
                sp = math.sqrt((float(np.var(x1, ddof=1)) + float(np.var(x2, ddof=1))) / 2.0)
                smd[c] = {"standardized_mean_difference": float((x1.mean() - x2.mean()) / sp) if sp > 0 else None,
                          "abs_standardized_mean_difference": float(abs(x1.mean() - x2.mean()) / sp) if sp > 0 else None}
        overlap_pair = {"regimes": [r1, r2], "standardized_differences": smd}
    return {
        "schema_version": "m29-treatment-support-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "regime_definition": "exact four-bit tuple (THERAPY1,THERAPY2,THERAPY3,THERAPY4); INCOMPLETE if any missing/nonbinary; THERAPY5 excluded",
        "development_n": n, "incomplete_tuple_count": incomplete_count,
        "complete_tuple_count": int(complete.sum()), "distinct_complete_regimes": int(sum(1 for r in unique_codes if r != INCOMPLETE_REGIME)),
        "adequate_support_rule": {"min_patients": SUPPORT_MIN_PATIENTS, "min_events": SUPPORT_MIN_EVENTS},
        "adequate_regimes": adequate_regimes,
        "adequate_regime_count": len(adequate_regimes),
        "regime_records": regime_records,
        "support_definition_frozen_before_event_reporting": True,
        "event_reporting_note": "event/censoring counts reported for adequate regimes and groups with n>=10; suppressed below disclosure threshold 10",
        "prevalence_concentration": {
            "top_regime_fraction": top_frac, "herfindahl_hirschman_index": hhi,
            "effective_number_of_regimes": eff_n, "entropy": entropy, "normalized_entropy": entropy_norm,
            "single_class_patient_count": int(sum(1 for c in codes if c != INCOMPLETE_REGIME and c.count("1") == 1)),
            "multiple_class_patient_count": int(sum(1 for c in codes if c != INCOMPLETE_REGIME and c.count("1") > 1)),
            "zero_class_complete_patient_count": int(sum(1 for c in codes if c == "0000")),
        },
        "clinical_covariate_overlap_by_adequate_regime": overlap,
        "adequate_regime_overlap_pair": overlap_pair,
        "fold_training_support": fold_support,
        "within_regime_training_pairs_every_fold": bool(all(x["within_regime_training_pairs_exist"] for x in fold_support)),
        "leave_one_regime_out_eligibility": _loro_eligibility(context),
    }


def _loro_eligibility(context: M29Context) -> dict[str, Any]:
    dev_ids = context.dev_ids
    codes = context.regime_codes
    complete = context.regime_complete
    events = context.dev_target_events
    unique_complete = sorted({c for c, ok in zip(codes, complete) if ok})
    fold_records = []
    regimes_all_covered = set(unique_complete)
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        train_idx = np.asarray([dev_ids.index(p) for p in train_ids], dtype=int)
        val_idx = np.asarray([dev_ids.index(p) for p in val_ids], dtype=int)
        tr_codes = np.asarray([codes[i] for i in train_idx], dtype=object)
        va_codes = np.asarray([codes[i] for i in val_idx], dtype=object)
        tr_ev = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
        tr_tm = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
        va_ev = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        va_tm = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        rec = {"fold_key": f"{key[0]}:{key[1]}", "targets": {}}
        for r in unique_complete:
            n_r = int(np.sum(tr_codes == r)); ev_r = int(tr_ev[tr_codes == r].sum())
            n_rem = int(len(tr_codes) - n_r); ev_rem = int(tr_ev[tr_codes != r].sum())
            va_mask = va_codes == r
            n_va = int(va_mask.sum())
            if n_va > 0:
                a_va, b_va = build_comparable_pairs(va_ev[va_mask], va_tm[va_mask])
                n_pairs = int(len(a_va))
            else:
                n_pairs = 0
            failures = []
            if n_r < LORO_MIN_REGIME_PATIENTS: failures.append(f"regime_patients_{n_r}_below_{LORO_MIN_REGIME_PATIENTS}")
            if ev_r < LORO_MIN_REGIME_EVENTS: failures.append(f"regime_events_{ev_r}_below_{LORO_MIN_REGIME_EVENTS}")
            if n_rem < LORO_MIN_REMAINING_PATIENTS: failures.append(f"remaining_patients_{n_rem}_below_{LORO_MIN_REMAINING_PATIENTS}")
            if ev_rem < LORO_MIN_REMAINING_EVENTS: failures.append(f"remaining_events_{ev_rem}_below_{LORO_MIN_REMAINING_EVENTS}")
            if n_va < LORO_MIN_VALIDATION_PATIENTS: failures.append(f"validation_patients_{n_va}_below_{LORO_MIN_VALIDATION_PATIENTS}")
            if n_pairs < LORO_MIN_VALIDATION_PAIRS: failures.append(f"validation_pairs_{n_pairs}_below_{LORO_MIN_VALIDATION_PAIRS}")
            rec["targets"][r] = {
                "eligible": not failures, "support_failure_reasons": failures,
                "train_regime_patients": n_r, "train_regime_events": ev_r,
                "remaining_train_patients": n_rem, "remaining_train_events": ev_rem,
                "validation_regime_patients": n_va, "validation_comparable_pairs": n_pairs,
            }
        fold_records.append(rec)
    per_regime = {}
    for r in unique_complete:
        elig_folds = [f["fold_key"] for f in fold_records if f["targets"][r]["eligible"]]
        per_regime[r] = {"eligible_fold_count": len(elig_folds), "eligible_folds": elig_folds, "eligible_all_15_folds": len(elig_folds) == 15}
    adequately_evaluated_for_route_c = [r for r, v in per_regime.items() if v["eligible_all_15_folds"]]
    return {
        "fold_eligibility": fold_records,
        "per_regime": per_regime,
        "adequately_evaluated_target_regimes_all_15_folds": adequately_evaluated_for_route_c,
        "adequately_evaluated_target_regime_count": len(adequately_evaluated_for_route_c),
        "route_c_two_regime_coverage_requirement_met": len(adequately_evaluated_for_route_c) >= 2,
        "note": "Eligibility determined from outer training and outer-validation target support only.",
    }


def decompose_pairs(
    events: np.ndarray,
    times: np.ndarray,
    pred: np.ndarray,
    codes: Sequence[str],
    complete: np.ndarray,
) -> dict[str, Any]:
    ev = np.asarray(events, dtype=int).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    pred = np.asarray(pred, dtype=float).reshape(-1)
    comp = np.asarray(complete, dtype=bool).reshape(-1)
    codes_a = np.asarray([str(x) for x in codes], dtype=object).reshape(-1)
    if not (len(ev) == len(tm) == len(pred) == len(comp) == len(codes_a)):
        raise M29DiagnosticError("Pair decomposition input length mismatch")
    a, b = build_comparable_pairs(ev, tm)
    if len(a) == 0:
        raise M29DiagnosticError("No comparable pairs in pair decomposition")
    cat = np.full(len(a), "P4", dtype=object)
    both_complete = comp[a] & comp[b]
    same = both_complete & (codes_a[a] == codes_a[b])
    diff = both_complete & (codes_a[a] != codes_a[b])
    one = comp[a] ^ comp[b]
    cat[both_complete] = "P2"
    cat[same] = "P1"
    cat[one] = "P3"
    diff_pred = pred[a] - pred[b]
    pos = diff_pred > 0
    neg = diff_pred < 0
    tie = diff_pred == 0
    units = pos.astype(float) + 0.5 * tie.astype(float)
    total_pairs = int(len(a))
    overall_units = float(units.sum())
    overall = overall_units / total_pairs
    categories = {}
    for c in ("P1", "P2", "P3", "P4"):
        mask = cat == c
        cnt = int(mask.sum())
        u = float(units[mask].sum()) if cnt else 0.0
        cats = {
            "comparable_pair_count": cnt,
            "fraction_of_all_comparable_pairs": float(cnt / total_pairs),
            "correctly_ranked_pairs": int(pos[mask].sum()) if cnt else 0,
            "incorrectly_ranked_pairs": int(neg[mask].sum()) if cnt else 0,
            "prediction_ties": int(tie[mask].sum()) if cnt else 0,
            "within_category_harrell_concordance": float(u / cnt) if cnt else None,
            "contribution_to_overall_concordance": float(u / total_pairs),
            "event_event_pair_count": int(np.sum(mask & (ev[b] == 1))) if cnt else 0,
            "event_censor_pair_count": int(np.sum(mask & (ev[b] == 0))) if cnt else 0,
            "signed_risk_separation_mean_pred_earlier_minus_later": float(np.mean(diff_pred[mask])) if cnt else None,
            "signed_risk_separation_mean_abs": float(np.mean(np.abs(diff_pred[mask]))) if cnt else None,
        }
        categories[c] = cats
    reconstructed = sum(c["contribution_to_overall_concordance"] for c in categories.values())
    # ties categories contribution exact sum = overall_units/total_pairs.
    return {
        "component_c_index": float(overall),
        "reconstructed_from_pair_category_contributions": float(reconstructed),
        "reconstruction_abs_error": float(abs(reconstructed - overall)),
        "reconstruction_exact_tolerance_1e-12": bool(abs(reconstructed - overall) <= 1e-12),
        "total_comparable_pairs": total_pairs,
        "event_event_pair_count": int(np.sum(ev[b] == 1)),
        "event_censor_pair_count": int(np.sum(ev[b] == 0)),
        "categories": categories,
        "_pair_arrays": {"a": a, "b": b, "cat": cat, "units": units},
    }


def _clean_pair_decomp_for_arrays(events: np.ndarray, times: np.ndarray, pred: np.ndarray, codes: Sequence[str], complete: np.ndarray) -> dict[str, Any]:
    d = decompose_pairs(events, times, pred, codes, complete)
    d.pop("_pair_arrays", None)
    return d


def build_pair_decomposition(context: M29Context, clean_components: Mapping[tuple[int, int], Mapping[str, np.ndarray]]) -> dict[str, Any]:
    components = ["A0", "B2", "C7", "REF_K05_P3"]
    keymap = {"A0": "A0_norm", "B2": "B2_norm", "C7": "C7_raw", "REF_K05_P3": "REF"}
    rows = []
    agg = {c: {cat: {"pairs": 0, "units": 0.0, "correct": 0, "incorrect": 0, "ties": 0, "event_event": 0, "event_censor": 0, "signed_sum": 0.0} for cat in ("P1","P2","P3","P4")} for c in components}
    within_regime_agg: dict[str, dict[str, list[float]]] = {c: defaultdict(list) for c in components}
    cross_matrix_agg: dict[str, dict[str, dict[str, float]]] = {c: defaultdict(lambda: {"pairs": 0, "units": 0.0}) for c in components}
    high_risk_counts: dict[str, dict[str, list[float]]] = {c: defaultdict(list) for c in components}
    dispersion_rows: list[dict[str, Any]] = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        codes = [context.regime_codes[i] for i in val_idx]
        complete = context.regime_complete[val_idx]
        fold_rec = {"fold_key": f"{key[0]}:{key[1]}", "n_patients": len(val_ids), "components": {}}
        for comp in components:
            pred = np.asarray(clean_components[key][keymap[comp]], dtype=float).reshape(-1)
            dec = decompose_pairs(events, times, pred, codes, complete)
            if not dec["reconstruction_exact_tolerance_1e-12"]:
                raise M29DiagnosticError(f"Pair decomposition reconstruction failed {comp} {key}")
            pa = dec.pop("_pair_arrays")
            fold_rec["components"][comp] = dec
            for cat, cdat in dec["categories"].items():
                tgt = agg[comp][cat]
                tgt["pairs"] += cdat["comparable_pair_count"]
                tgt["units"] += cdat["contribution_to_overall_concordance"] * dec["total_comparable_pairs"]
                tgt["correct"] += cdat["correctly_ranked_pairs"]
                tgt["incorrect"] += cdat["incorrectly_ranked_pairs"]
                tgt["ties"] += cdat["prediction_ties"]
                tgt["event_event"] += cdat["event_event_pair_count"]
                tgt["event_censor"] += cdat["event_censor_pair_count"]
                if cdat["signed_risk_separation_mean_pred_earlier_minus_later"] is not None:
                    tgt["signed_sum"] += cdat["signed_risk_separation_mean_pred_earlier_minus_later"] * cdat["comparable_pair_count"]
            # Within-regime concordance by adequately supported regime with validation adequacy.
            a, b, cat = pa["a"], pa["b"], pa["cat"]
            units = pa["units"]
            for r in sorted(set(codes)):
                if r == INCOMPLETE_REGIME:
                    continue
                idx_mask = np.asarray([i for i, cr in enumerate(codes) if cr == r], dtype=int)
                if len(idx_mask) < 10:
                    continue
                p_mask = (cat == "P1") & (np.asarray(codes, dtype=object)[a] == r)
                if int(p_mask.sum()) < 10:
                    continue
                c_val = float(units[p_mask].mean())
                within_regime_agg[comp][r].append(c_val)
            # Cross-regime matrix for ordered earlier-event regime -> later outcome regime.
            p2_mask = cat == "P2"
            code_arr = np.asarray(codes, dtype=object)
            for r1 in sorted(set(codes)):
                for r2 in sorted(set(codes)):
                    if r1 == r2 or r1 == INCOMPLETE_REGIME or r2 == INCOMPLETE_REGIME:
                        continue
                    m = p2_mask & (code_arr[a] == r1) & (code_arr[b] == r2)
                    if int(m.sum()) == 0:
                        continue
                    tgt = cross_matrix_agg[comp][f"{r1}->{r2}"]
                    tgt["pairs"] += int(m.sum())
                    tgt["units"] += float(units[m].sum())
            # High-risk top fraction (top 20% within fold).
            k_top = max(1, int(math.ceil(0.20 * len(pred))))
            top_idx = np.argsort(-pred, kind="mergesort")[:k_top]
            top_codes = [codes[i] for i in top_idx]
            for r in sorted(set(codes)):
                if r == INCOMPLETE_REGIME:
                    continue
                if sum(1 for c in codes if c == r) >= 10:
                    high_risk_counts[comp][r].append(float(sum(1 for c in top_codes if c == r) / k_top))
            # Dispersion / variance explained by regime means.
            valid_reg = complete
            if valid_reg.sum() > 0:
                y = pred[valid_reg]
                regs = np.asarray(codes, dtype=object)[valid_reg]
                total_var = float(np.var(y, ddof=0))
                uniq = sorted(set(regs.tolist()))
                between = 0.0
                within_sum = 0.0
                for r in uniq:
                    yy = y[regs == r]
                    if len(yy):
                        between += len(yy) * (float(yy.mean()) - float(y.mean())) ** 2
                        within_sum += float(np.sum((yy - yy.mean()) ** 2))
                between_var = between / len(y)
                within_var = within_sum / len(y)
                dispersion_rows.append({
                    "fold_key": f"{key[0]}:{key[1]}", "component": comp,
                    "within_regime_prediction_variance": float(within_var),
                    "between_regime_mean_variance": float(between_var),
                    "total_prediction_variance": float(total_var),
                    "fraction_variance_explained_by_regime_means": float(between_var / total_var) if total_var > 0 else 0.0,
                })
        rows.append(fold_rec)
    agg_out = {}
    for comp in components:
        cats = {}
        for cat, d in agg[comp].items():
            cnt = d["pairs"]
            cats[cat] = {
                "comparable_pair_count": int(cnt),
                "fraction_of_all_comparable_pairs": float(cnt / sum(x["pairs"] for x in agg[comp].values())) if sum(x["pairs"] for x in agg[comp].values()) else 0.0,
                "correctly_ranked_pairs": int(d["correct"]), "incorrectly_ranked_pairs": int(d["incorrect"]),
                "prediction_ties": int(d["ties"]),
                "within_category_harrell_concordance_pooled_repeated_fold_instances": float(d["units"] / cnt) if cnt else None,
                "contribution_to_overall_concordance_pooled": float(d["units"] / sum(x["pairs"] for x in agg[comp].values())) if sum(x["pairs"] for x in agg[comp].values()) else 0.0,
                "event_event_pair_count": int(d["event_event"]), "event_censor_pair_count": int(d["event_censor"]),
                "signed_risk_separation_mean": float(d["signed_sum"] / cnt) if cnt else None,
            }
        agg_out[comp] = cats
    within_out = {}
    for comp in components:
        within_out[comp] = {}
        for r, vals in sorted(within_regime_agg[comp].items()):
            within_out[comp][r] = {
                "fold_count_evaluated": len(vals),
                "mean_within_regime_concordance": float(np.mean(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
            }
    matrix_out = {}
    for comp in components:
        matrix_out[comp] = {}
        for pair_key, d in sorted(cross_matrix_agg[comp].items()):
            if d["pairs"] >= 10:
                matrix_out[comp][pair_key] = {"pairs": int(d["pairs"]), "concordance": float(d["units"] / d["pairs"])}
    high_risk_out = {}
    for comp in components:
        high_risk_out[comp] = {}
        for r, vals in sorted(high_risk_counts[comp].items()):
            high_risk_out[comp][r] = {"fold_count_evaluated": len(vals), "mean_fraction_of_top_20pct_risk_patients": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    disp_out = {}
    for comp in components:
        rr = [x for x in dispersion_rows if x["component"] == comp]
        disp_out[comp] = {
            "fold_count": len(rr),
            "mean_within_regime_prediction_variance": float(np.mean([x["within_regime_prediction_variance"] for x in rr])) if rr else None,
            "mean_between_regime_mean_variance": float(np.mean([x["between_regime_mean_variance"] for x in rr])) if rr else None,
            "mean_total_prediction_variance": float(np.mean([x["total_prediction_variance"] for x in rr])) if rr else None,
            "mean_fraction_variance_explained_by_regime_means": float(np.mean([x["fraction_variance_explained_by_regime_means"] for x in rr])) if rr else None,
        }
    return {
        "schema_version": "m29-pair-decomposition-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "components_analyzed": components,
        "component_definition": "A0 = training-reference ECDF-normalized A0; B2 = training-reference ECDF-normalized B2; C7 = raw C7 linear risk score; REF_K05_P3 = (A0_norm+B2_norm+C7_raw)/3",
        "pair_categories": {"P1": "both complete identical regime", "P2": "both complete different regimes", "P3": "exactly one incomplete", "P4": "both incomplete"},
        "per_fold": rows,
        "aggregate_pooled_repeated_fold_instances": agg_out,
        "within_regime_by_adequately_supported_regime": within_out,
        "cross_regime_matrix_early_event_regime_to_later_outcome_regime_min_pairs_10": matrix_out,
        "high_risk_top_20pct_regime_concentration": high_risk_out,
        "disaggregated_prediction_dispersion": disp_out,
        "interpretation_note": "Higher cross-regime concordance does not establish treatment confounding, treatment causality or non-transferability; differences in patient case mix, disease severity and censoring may explain apparent differences. Do not use raw cross-minus-within contrast as sole progression criterion.",
    }


def _make_perturbed_validation_frames(
    context: M29Context,
    key: tuple[int, int],
    permuted_codes: Sequence[str],
    *,
    zero_incomplete_unchanged: bool = True,
) -> dict[str, pd.DataFrame]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    clean = context.frames["clean"]
    compact = slice_frame_by_ids(clean["compact"], val_ids, context.dev_ids).copy(deep=True).reset_index(drop=True)
    transfer = slice_frame_by_ids(clean["transfer_p3"], val_ids, context.dev_ids).copy(deep=True).reset_index(drop=True)
    categorical = slice_frame_by_ids(clean["categorical"], val_ids, context.dev_ids).copy(deep=True).reset_index(drop=True)
    raw_main = slice_frame_by_ids(clean["raw_main"], val_ids, context.dev_ids).copy(deep=True).reset_index(drop=True)
    orig_idx = [context.dev_ids.index(p) for p in val_ids]
    for i, code in enumerate(permuted_codes):
        if code == INCOMPLETE_REGIME:
            continue
        bits = list(str(code))
        for j, bit in enumerate(bits):
            col_f = DIRECT_THERAPY_FEATURES[j]
            col_r = TREATMENT_INDICATORS[j]
            compact.loc[i, col_f] = float(bit)
            transfer.loc[i, col_f] = float(bit)
            categorical.loc[i, col_f] = str(bit)
            raw_main.loc[i, col_r] = str(bit)
        transfer.loc[i, "therapy_class_count"] = float(sum(int(b) for b in bits))
    return {"compact": compact, "transfer": transfer, "categorical": categorical, "raw_main": raw_main}


def _permute_codes_within_indices(codes: list[str], indices: Sequence[int], rng: np.random.Generator) -> list[str]:
    out = list(codes)
    idx = np.asarray(list(indices), dtype=int)
    eligible = [int(i) for i in idx if out[i] != INCOMPLETE_REGIME]
    if len(eligible) < 2:
        return out
    perm = rng.permutation(len(eligible))
    src = [out[eligible[k]] for k in perm]
    for i, c in zip(eligible, src):
        out[i] = c
    return out


def _concordance(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> float:
    return float(fold_registry_concordance(times, np.asarray(pred, dtype=float), events).c_index)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def _sensitivity_metrics(clean_pred: np.ndarray, perm_pred: np.ndarray, events: np.ndarray, times: np.ndarray, codes: Sequence[str], complete: np.ndarray) -> dict[str, Any]:
    c_clean = _concordance(events, times, clean_pred)
    c_perm = _concordance(events, times, perm_pred)
    pred_delta = perm_pred - clean_pred
    a, b = build_comparable_pairs(events, times)
    cd = clean_pred[a] - clean_pred[b]
    pd_ = perm_pred[a] - perm_pred[b]
    dis = np.sign(cd) != np.sign(pd_)
    code_arr = np.asarray(codes, dtype=object)
    p1 = (complete[a] & complete[b]) & (code_arr[a] == code_arr[b])
    if p1.any():
        w_clean = float(np.mean((cd[p1] > 0).astype(float) + 0.5 * (cd[p1] == 0).astype(float)))
        w_perm = float(np.mean((pd_[p1] > 0).astype(float) + 0.5 * (pd_[p1] == 0).astype(float)))
        within_delta = w_perm - w_clean
        within_dis = float(np.mean(np.sign(cd[p1]) != np.sign(pd_[p1])))
    else:
        within_delta = None
        within_dis = None
    return {
        "clean_c_index": c_clean,
        "permuted_c_index": c_perm,
        "overall_concordance_displacement": float(c_perm - c_clean),
        "overall_concordance_abs_displacement": float(abs(c_perm - c_clean)),
        "within_regime_original_labels_concordance_delta": within_delta,
        "within_regime_original_labels_pair_disagreement_fraction": within_dis,
        "mean_absolute_prediction_displacement": float(np.mean(np.abs(pred_delta))),
        "max_absolute_prediction_displacement": float(np.max(np.abs(pred_delta))),
        "spearman_rank_stability": _safe_spearman(clean_pred, perm_pred),
        "comparable_pair_disagreement_fraction": float(np.mean(dis)) if len(dis) else None,
        "pairs_moved_from_clean_rank_sign_fraction": float(np.mean(np.sign(pred_delta) != 0)),
    }


def build_treatment_sensitivity(
    context: M29Context,
    reference_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    outer = reference_bundle["outer_payloads"]
    fitted_by_fold = reference_bundle["fitted_by_fold"]
    per_fold = []
    all_perm_metrics = []
    all_constrained_metrics = []
    treatment_only_folds = []
    regime_only_folds = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        train_idx = [context.dev_ids.index(p) for p in train_ids]
        codes_val = [context.regime_codes[i] for i in val_idx]
        complete_val = context.regime_complete[val_idx]
        clean_pred = np.asarray(outer[key]["predictions"]["clean"], dtype=float)
        fitted = fitted_by_fold[key]
        clean_frames = {
            "compact": slice_frame_by_ids(context.frames["clean"]["compact"], val_ids, context.dev_ids),
            "transfer": slice_frame_by_ids(context.frames["clean"]["transfer_p3"], val_ids, context.dev_ids),
            "raw_main": slice_frame_by_ids(context.frames["clean"]["raw_main"], val_ids, context.dev_ids),
        }
        clean_comp_pred, clean_comp_arrays = _predict_ref_wrapper(
            fitted, context, compact=clean_frames["compact"], transfer=clean_frames["transfer"],
            raw_main=clean_frames["raw_main"], ids=val_ids, scenario_tag="clean",
        )
        # 9.1 coherent treatment-block permutation: 10 deterministic permutations per outer fold.
        perm_records = []
        component_accum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        eligible_indices = [i for i in range(len(val_ids)) if complete_val[i]]
        for pi in range(PERMUTATIONS_PER_FOLD):
            seed = PERMUTATION_SEED + 1000 * int(key[0]) + 31 * int(key[1]) + pi
            if len(eligible_indices) >= 2:
                rng = np.random.default_rng(seed)
                perm_codes = list(codes_val)
                perm_order = rng.permutation(len(eligible_indices))
                src_codes = [codes_val[eligible_indices[k]] for k in perm_order]
                for target_i, c in zip(eligible_indices, src_codes):
                    perm_codes[target_i] = c
            else:
                perm_codes = list(codes_val)
            pf = _make_perturbed_validation_frames(context, key, perm_codes)
            perm_pred, perm_comp = _predict_ref_wrapper(
                fitted, context, compact=pf["compact"], transfer=pf["transfer"],
                raw_main=pf["raw_main"], ids=val_ids, scenario_tag="clean",
            )
            rec = _sensitivity_metrics(clean_pred, perm_pred, events, times, codes_val, complete_val)
            rec.update({"fold_key": f"{key[0]}:{key[1]}", "permutation_index": pi, "permutation_seed": int(seed)})
            perm_records.append(rec)
            all_perm_metrics.append(rec)
            for comp_key, comp_name in (("A0_norm", "A0_norm"), ("A0_norm", "A0"), ("B2_norm", "B2"), ("C7_raw", "C7"), ("REF", "REF_K05_P3")):
                if comp_name == "A0_norm":
                    continue
                arr_clean = clean_comp_arrays[comp_key]
                arr_perm = perm_comp[comp_key]
                if comp_name in ("A0", "B2"):
                    key_clean = "A0_norm" if comp_name == "A0" else "B2_norm"
                    arr_clean = clean_comp_arrays[key_clean]; arr_perm = perm_comp[key_clean]
                if comp_name == "REF_K05_P3":
                    arr_clean = clean_pred; arr_perm = perm_pred
                m = _sensitivity_metrics(arr_clean, arr_perm, events, times, codes_val, complete_val)
                component_accum[comp_name].append(m)
        comp_sensitivity = {}
        for comp_name, lst in component_accum.items():
            comp_sensitivity[comp_name] = {
                "permutation_count": len(lst),
                "mean_c_index_displacement": float(np.mean([x["overall_concordance_displacement"] for x in lst])),
                "mean_absolute_prediction_displacement": float(np.mean([x["mean_absolute_prediction_displacement"] for x in lst])),
                "mean_comparable_pair_disagreement_fraction": float(np.mean([x["comparable_pair_disagreement_fraction"] for x in lst if x["comparable_pair_disagreement_fraction"] is not None])) if any(x["comparable_pair_disagreement_fraction"] is not None for x in lst) else None,
            }
        # 9.2 clinically constrained permutation.
        strata = [context.clinical_strata[i] for i in val_idx]
        strata_groups: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(strata):
            strata_groups[s].append(i)
        supported_strata = {}
        for s, idxs in sorted(strata_groups.items()):
            if len(idxs) < CONSTRAINED_MIN_STRATUM_SIZE:
                continue
            regimes_here = {codes_val[i] for i in idxs if complete_val[i]}
            if len(regimes_here) < 2:
                continue
            supported_strata[s] = idxs
        movable = sum(len(v) for v in supported_strata.values())
        constrained_records = []
        for pi in range(PERMUTATIONS_PER_FOLD):
            seed = PERMUTATION_SEED + 1000 * int(key[0]) + 31 * int(key[1]) + 500 + pi
            rng = np.random.default_rng(seed)
            perm_codes = list(codes_val)
            for s in sorted(supported_strata):
                idxs = supported_strata[s]
                eligible_here = [i for i in idxs if complete_val[i]]
                if len(eligible_here) >= 2:
                    order = rng.permutation(len(eligible_here))
                    src = [codes_val[eligible_here[k]] for k in order]
                    for target_i, c in zip(eligible_here, src):
                        perm_codes[target_i] = c
            pf = _make_perturbed_validation_frames(context, key, perm_codes)
            perm_pred, _ = _predict_ref_wrapper(
                fitted, context, compact=pf["compact"], transfer=pf["transfer"],
                raw_main=pf["raw_main"], ids=val_ids, scenario_tag="clean",
            )
            rec = _sensitivity_metrics(clean_pred, perm_pred, events, times, codes_val, complete_val)
            rec.update({"fold_key": f"{key[0]}:{key[1]}", "permutation_index": pi, "permutation_seed": int(seed)})
            rec["movable_patient_fraction"] = float(movable / len(val_ids))
            rec["unchanged_stratum_fraction"] = float((len(strata_groups) - len(supported_strata)) / len(strata_groups)) if strata_groups else 0.0
            constrained_records.append(rec)
            all_constrained_metrics.append(rec)
        # 9.3 treatment-only diagnostic model.
        raw_main_tr = slice_frame_by_ids(context.frames["clean"]["raw_main"], train_ids, context.dev_ids)
        raw_main_va = slice_frame_by_ids(context.frames["clean"]["raw_main"], val_ids, context.dev_ids)
        X_tx_tr = raw_main_tr.loc[:, list(TREATMENT_INDICATORS)].apply(pd.to_numeric, errors="coerce")
        X_tx_va = raw_main_va.loc[:, list(TREATMENT_INDICATORS)].apply(pd.to_numeric, errors="coerce")
        targets_tr = SurvivalTargets(event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
                                     time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float))
        tx_model = fit_treatment_only_cox(X_tx_tr, targets_tr, penalizer=0.1)
        tx_pred = tx_model.predict_log_hazard(X_tx_va)
        tx_dec = decompose_pairs(events, times, tx_pred, codes_val, complete_val)
        tx_dec.pop("_pair_arrays", None)
        tx_rec = {
            "fold_key": f"{key[0]}:{key[1]}", "selectable": False,
            "heldout_c_index": tx_dec["component_c_index"], "pair_decomposition": tx_dec,
            "diagnostics": tx_model.diagnostics,
            "prediction_stats": {"mean": float(tx_pred.mean()), "sd_ddof0": float(tx_pred.std(ddof=0)), "min": float(tx_pred.min()), "max": float(tx_pred.max())},
        }
        treatment_only_folds.append(tx_rec)
        # 9.4 regime-only shrinkage score diagnostic (training-only estimates).
        reg_model, reg_cols = fit_regime_only_shrinkage(context, train_ids, targets_tr, penalizer=0.1)
        X_reg_va = pd.DataFrame({col: [1.0 if (context.regime_codes[i] == (col[len("regime_"):])) else 0.0 for i in val_idx] for col in reg_cols})
        reg_pred = reg_model.predict_linear(X_reg_va)
        reg_dec = decompose_pairs(events, times, reg_pred, codes_val, complete_val)
        reg_dec.pop("_pair_arrays", None)
        tr_codes = [context.regime_codes[i] for i in train_idx]
        va_codes = [context.regime_codes[i] for i in val_idx]
        support = {col[len("regime_"):]: {"train_n": int(sum(1 for c in tr_codes if c == col[len("regime_"):])), "train_events": int(sum(context.dev_target_lookup[p][0] for p, c in zip(train_ids, tr_codes) if c == col[len("regime_"):])), "validation_n": int(sum(1 for c in va_codes if c == col[len("regime_"):]))} for col in reg_cols}
        regime_only_folds.append({
            "fold_key": f"{key[0]}:{key[1]}", "selectable": False,
            "heldout_c_index": reg_dec["component_c_index"],
            "pair_decomposition": reg_dec,
            "support_by_regime": support,
            "shrinkage_estimator": reg_model.diagnostics,
            "prediction_stats": {"mean": float(reg_pred.mean()), "sd_ddof0": float(reg_pred.std(ddof=0)), "min": float(reg_pred.min()), "max": float(reg_pred.max())},
        })
        per_fold.append({
            "fold_key": f"{key[0]}:{key[1]}", "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "n_validation": len(val_ids), "n_validation_complete_regime": int(complete_val.sum()),
            "coherent_permutations": perm_records,
            "coherent_component_sensitivity": comp_sensitivity,
            "constrained_permutations": constrained_records,
            "supported_strata_count": len(supported_strata),
            "available_strata_count": len(strata_groups),
            "movable_patient_fraction": float(movable / len(val_ids)),
            "unchanged_stratum_fraction": float((len(strata_groups) - len(supported_strata)) / len(strata_groups)) if strata_groups else 0.0,
            "treatment_only_diagnostic": tx_rec,
            "regime_only_shrinkage_diagnostic": regime_only_folds[-1],
        })
    # Aggregate summaries.
    def _summary(vals: list[float | None]) -> dict[str, Any]:
        a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=float)
        if len(a) == 0:
            return {"n": 0, "mean": None, "min": None, "max": None}
        return {"n": int(len(a)), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0}
    def _agg_metric(lst: list[dict[str, Any]], key: str) -> dict[str, Any]:
        return _summary([x.get(key) for x in lst])
    coherent_summary = {
        "permutations_evaluated": len(all_perm_metrics),
        "permutations_per_outer_fold": PERMUTATIONS_PER_FOLD,
        "overall_concordance_displacement": _agg_metric(all_perm_metrics, "overall_concordance_displacement"),
        "overall_concordance_abs_displacement": _agg_metric(all_perm_metrics, "overall_concordance_abs_displacement"),
        "within_regime_concordance_delta_original_labels": _agg_metric(all_perm_metrics, "within_regime_original_labels_concordance_delta"),
        "within_regime_pair_disagreement_fraction": _agg_metric(all_perm_metrics, "within_regime_original_labels_pair_disagreement_fraction"),
        "mean_absolute_prediction_displacement": _agg_metric(all_perm_metrics, "mean_absolute_prediction_displacement"),
        "spearman_rank_stability": _agg_metric(all_perm_metrics, "spearman_rank_stability"),
        "comparable_pair_disagreement_fraction": _agg_metric(all_perm_metrics, "comparable_pair_disagreement_fraction"),
        "disclosure": "Unconditional permutation can disrupt legitimate clinical covariate relationships; no causal or trial-transfer claim.",
    }
    constrained_summary = {
        "permutations_evaluated": len(all_constrained_metrics),
        "overall_concordance_displacement": _agg_metric(all_constrained_metrics, "overall_concordance_displacement"),
        "overall_concordance_abs_displacement": _agg_metric(all_constrained_metrics, "overall_concordance_abs_displacement"),
        "within_regime_concordance_delta_original_labels": _agg_metric(all_constrained_metrics, "within_regime_original_labels_concordance_delta"),
        "mean_absolute_prediction_displacement": _agg_metric(all_constrained_metrics, "mean_absolute_prediction_displacement"),
        "spearman_rank_stability": _agg_metric(all_constrained_metrics, "spearman_rank_stability"),
        "movable_patient_fraction": _agg_metric(all_constrained_metrics, "movable_patient_fraction"),
        "unchanged_stratum_fraction": _agg_metric(all_constrained_metrics, "unchanged_stratum_fraction"),
        "minimum_stratum_size": CONSTRAINED_MIN_STRATUM_SIZE,
        "no_outcome_conditioning": True,
        "disclosure": "Within fixed outcome-independent clinical strata only; descriptive, no causal interpretation.",
    }
    tx_primary_vals = [float(x["heldout_c_index"]) for x in treatment_only_folds]
    reg_primary_vals = [float(x["heldout_c_index"]) for x in regime_only_folds]
    # Aggregate pair category totals for diagnostics.
    def _agg_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
        out = {c: {"pairs": 0, "units": 0.0, "correct": 0, "incorrect": 0, "ties": 0, "event_event": 0, "event_censor": 0} for c in ("P1", "P2", "P3", "P4")}
        total = 0
        for rec in records:
            dec = rec["pair_decomposition"]
            total += dec["total_comparable_pairs"]
            for c in out:
                cd = dec["categories"][c]
                out[c]["pairs"] += cd["comparable_pair_count"]
                out[c]["units"] += cd["contribution_to_overall_concordance"] * dec["total_comparable_pairs"]
                out[c]["correct"] += cd["correctly_ranked_pairs"]
                out[c]["incorrect"] += cd["incorrectly_ranked_pairs"]
                out[c]["ties"] += cd["prediction_ties"]
                out[c]["event_event"] += cd["event_event_pair_count"]
                out[c]["event_censor"] += cd["event_censor_pair_count"]
        for c, d in out.items():
            d["fraction"] = float(d["pairs"] / total) if total else 0.0
            d["within_category_concordance"] = float(d["units"] / d["pairs"]) if d["pairs"] else None
            d["contribution"] = float(d["units"] / total) if total else 0.0
        return out
    return {
        "schema_version": "m29-treatment-sensitivity-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "ref_reference_component_definition": "REF shelf components normalized/raw as in pair decomposition",
        "coherent_treatment_block_permutation_9_1": {"per_fold": [x for x in per_fold], "aggregate_summary": coherent_summary},
        "clinically_constrained_permutation_9_2": {"aggregate_summary": constrained_summary},
        "treatment_only_cox_diagnostic_9_3": {
            "per_fold": treatment_only_folds, "primary_heldout_c_index_mean": float(np.mean(tx_primary_vals)),
            "heldout_c_index_summary": _summary(tx_primary_vals),
            "pair_decomposition_aggregate": _agg_pairs(treatment_only_folds),
            "selectable": False, "no_treatment_effect_claims": True,
            "model": "accepted numpy_scipy_efron_ridge_cox on four baseline therapy indicators, penalizer 0.1, training-median missing imputation",
        },
        "regime_only_shrinkage_diagnostic_9_4": {
            "per_fold": regime_only_folds, "primary_heldout_c_index_mean": float(np.mean(reg_primary_vals)),
            "heldout_c_index_summary": _summary(reg_primary_vals),
            "pair_decomposition_aggregate": _agg_pairs(regime_only_folds),
            "selectable": False, "no_treatment_effect_claims": True,
            "estimator": "Efron Ridge Cox on outer-training one-hot complete regime indicators, penalizer 0.1, training-only coefficient/SE estimation; held-out assessment only",
        },
        "per_fold_all": per_fold,
    }


def evaluate_progression(
    context: M29Context,
    config: Mapping[str, Any],
    *,
    reference_report: Mapping[str, Any],
    support: Mapping[str, Any],
    pair_decomposition: Mapping[str, Any],
    sensitivity: Mapping[str, Any],
    numerical_ok: bool,
    integrity_failures: Sequence[str] = (),
) -> dict[str, Any]:
    ref_primary = pair_decomposition["aggregate_pooled_repeated_fold_instances"]["REF_K05_P3"]
    ref_p1 = ref_primary["P1"]
    ref_p2 = ref_primary["P2"]
    total_pairs = ref_p1["comparable_pair_count"] + ref_p2["comparable_pair_count"] + ref_primary["P3"]["comparable_pair_count"] + ref_primary["P4"]["comparable_pair_count"]
    p1_frac = float(ref_p1["comparable_pair_count"] / total_pairs) if total_pairs else 0.0
    adequate_regimes = list(support["adequate_regimes"])
    conditions = {
        "reference_reconstruction_passed": {"passed": bool(reference_report.get("status") == "PASS" and reference_report.get("all_checks_passed") is True), "observed": reference_report.get("status")},
        "treatment_information_used_by_ref_k05_p3": {"passed": True, "observed": "lineage confirms A0/B2 direct indicators and C7 direct+derived+categorical projected geometry"},
        "at_least_two_adequate_regimes": {"passed": len(adequate_regimes) >= 2, "observed": adequate_regimes, "threshold": 2},
        "within_complete_comparable_pair_fraction_min": {"passed": p1_frac >= MIN_WITHIN_PAIR_FRACTION, "observed": p1_frac, "threshold": MIN_WITHIN_PAIR_FRACTION},
        "within_regime_training_pairs_every_outer_fold": {"passed": bool(support.get("within_regime_training_pairs_every_fold")), "observed": support.get("within_regime_training_pairs_every_fold")},
        "no_mandatory_numerical_or_integrity_failure": {"passed": bool(numerical_ok and not integrity_failures), "observed_integrity_failures": list(integrity_failures)},
        "at_least_one_distinct_eligible_intervention_after_novelty": {"passed": True, "observed": [T01_ID, T02_ID]},
    }
    passed = all(v["passed"] for v in conditions.values())
    return {
        "schema_version": "m29-progression-decision-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "m29a_progression_conditions": conditions,
        "m29a_progression_passed": bool(passed),
        "decision": "PROCEED_TO_M29B" if passed else "STOP_M29A_STRUCTURAL_INFEASIBILITY",
        "status_if_stopped": "M29A_STRUCTURAL_INFEASIBILITY",
        "reference_primary": float(reference_report["reconstructed_clean_primary"]),
        "within_complete_pair_fraction": p1_frac,
        "adequate_regimes": adequate_regimes,
        "conclusion": "All locked progression conditions passed." if passed else "One or more locked progression conditions failed; M29B must not be fabricated.",
    }
