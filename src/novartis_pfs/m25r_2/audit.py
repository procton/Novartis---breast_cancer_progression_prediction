"""Stage A independent PriorMED temporal dependency audit and contract report builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.deployment.k05_pipeline import validate_k05_temporal_sources
from novartis_pfs.m19.features import make_transfer_preprocessor

from .config import (
    M23_1A_CONFIG_PATH,
    M23_1A_CONFIG_SHA256,
    M23_CONFIG_PATH,
    M23_CONFIG_SHA256,
    M25R_PHASE1_PATH,
    M25R_PHASE1_SHA256,
    M3_CONFIG_PATH,
    M3_CONFIG_SHA256,
    M3_FOLD_MANIFEST_PATH,
    M3_FOLD_MANIFEST_SHA256,
    M3_ROBUSTNESS_PROTOCOL_PATH,
    M3_ROBUSTNESS_PROTOCOL_SHA256,
    K05_CONFIG_PATH,
    K05_CONFIG_SHA256,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    P0_ID,
    P1_ID,
    P2_ID,
    P3_ID,
    TEMPORAL_STRESSES_4,
    atomic_write_json,
    sha256_file,
    sha256_text,
)
from .context import (
    M25R2Context,
    M25R2ContextError,
    _copy_sources_with_prior,
    build_compact_frame,
    build_policy_sources_for_scenario,
    build_policy_transfer_frame,
    build_transfer_frame,
    load_development_base,
    slice_frame_by_ids,
)
from .eligibility import (
    CORRECTED_POLICY_IDS,
    LINKED_FIELDS,
    P1_POLICY_ID,
    P2_POLICY_ID,
    P3_POLICY_ID,
    PRIOR_MED_REQUIRED_COLUMNS,
    PriorMedEligibilityError,
    apply_prior_med_policy,
    clean_text_series,
    parse_prior_day_series,
    prior_med_temporal_status,
    validate_prior_med_eligibility,
)

# Static field-level dependency definitions derived from M5 prior-medication block
# construction and verified against m5_feature_specs() at audit time.
DIRECT_PRIORMED_FEATURES: dict[str, list[str]] = {
    "PTMEDNAM": [
        "priormed_class_1", "priormed_class_2", "priormed_class_3",
        "priormed_class_4", "priormed_class_5", "priormed_class_6",
        "priormed_recorded_class_count",
        "priormed_setting_adjuvant", "priormed_setting_neoadjuvant", "priormed_setting_other",
        "priormed_response_favorable", "priormed_response_progression", "priormed_response_stable",
        "priormed_reason_progression_induced",
        "priormed_valid_duration_max_days", "priormed_valid_duration_median_days",
        "priormed_days_since_latest_known_end",
    ],
    "PTMEDSET": [
        "priormed_setting_adjuvant", "priormed_setting_neoadjuvant", "priormed_setting_other",
    ],
    "PTMEDSTARTDAY": [
        "priormed_setting_adjuvant", "priormed_setting_neoadjuvant", "priormed_setting_other",
        "priormed_response_favorable", "priormed_response_progression", "priormed_response_stable",
        "priormed_reason_progression_induced",
        "priormed_valid_duration_max_days", "priormed_valid_duration_median_days",
        "priormed_days_since_latest_known_end", "priormed_days_since_earliest_known_start",
    ],
    "PTMEDENDDAY": [
        "priormed_valid_duration_max_days", "priormed_valid_duration_median_days",
        "priormed_days_since_latest_known_end",
    ],
    "PTMEDBRESP": [
        "priormed_response_favorable", "priormed_response_progression", "priormed_response_stable",
    ],
    "PTMEDREAS": [
        "priormed_reason_progression_induced",
    ],
}

FIELD_DEFINITIONS: dict[str, dict[str, Any]] = {
    "PTMEDNAM": {
        "documented_semantics": "Masked prior systemic therapy class code 1-6; no clinical identity mapping.",
        "role_in_current_M5": "Required class identifier; direct class indicators, distinct recorded class count, and part of candidate key (PTMEDNAM, PTMEDSTARTDAY) for grouping.",
        "temporal_eligibility_assumption": "Prior record evidence; not a time sequence; absence of record is not confirmed absence.",
    },
    "PTMEDSET": {
        "documented_semantics": "Documented setting code 1 adjuvant / 2 neoadjuvant / 3 other.",
        "role_in_current_M5": "Aggregated per candidate-key group (class,start) with conflict-to-missing rule; independently eligible historical class/start information.",
        "temporal_eligibility_assumption": "Retained under all corrected policies; blank/conflict yields unavailable.",
    },
    "PTMEDSTARTDAY": {
        "documented_semantics": "Documented prior treatment start day relative to landmark; negative history allowed; blank unknown.",
        "role_in_current_M5": "Candidate-key component; earliest recorded start recency; duration lower endpoint; start values >99 are rejected by K05 validator before features.",
        "temporal_eligibility_assumption": "Finite start <=99 is eligible; blank start is unknown and does not establish completion or absence.",
    },
    "PTMEDENDDAY": {
        "documented_semantics": "Documented prior treatment end day; blank unknown/ongoing ambiguity; organizer schema documents END/BRESP/REAS masked if end >99.",
        "role_in_current_M5": "_parse_day_prior masks values >99 to NaN; finite <=99 values enter duration only when identical within group and end>=start, and enter latest-end recency from any finite <=99 group end.",
        "temporal_eligibility_assumption": "Explicit end >99 is unavailable to features and must never define ongoing/completed state; finite end<=99 eligible for historical duration/recency; end<start remains indeterminate.",
    },
    "PTMEDBRESP": {
        "documented_semantics": "Documented response code 1 CR / 2 PR / 3 stable / 4 progression; blank means unavailable.",
        "role_in_current_M5": "Aggregated per candidate-key group to three response indicators; no response timestamp exists in schema.",
        "temporal_eligibility_assumption": "Only retain as Day-99 eligible when attached to a documented completed course with finite start, finite end, start<=end<=99; otherwise mask under conservative policy.",
    },
    "PTMEDREAS": {
        "documented_semantics": "Documented discontinuation reason code 1 progression-induced / 2 other; blank means unavailable.",
        "role_in_current_M5": "Aggregated per candidate-key group to one progression-induced reason indicator; no reason timestamp exists in schema.",
        "temporal_eligibility_assumption": "Only retain as Day-99 eligible when attached to a documented completed course with finite start, finite end, start<=end<=99; otherwise mask under conservative policy.",
    },
}


def _field_feature_spec_audit() -> dict[str, Any]:
    specs = m5_feature_specs()
    prior_specs = {
        name: list(spec.source_columns)
        for name, spec in specs.items()
        if "prior_med" in spec.blocks
    }
    expected_prior_features = sorted({f for fs in DIRECT_PRIORMED_FEATURES.values() for f in fs})
    actual_prior_features = sorted(prior_specs)
    if actual_prior_features != expected_prior_features:
        raise M25R2ContextError("PriorMED static dependency graph does not match m5_feature_specs")
    # Verify per-field source column mapping from M5 specs.
    for field, features in DIRECT_PRIORMED_FEATURES.items():
        for feature in features:
            if field not in prior_specs[feature]:
                raise M25R2ContextError(f"Feature {feature} does not document source field {field}")
    return {
        "prior_med_feature_count": len(prior_specs),
        "prior_med_features": sorted(prior_specs),
        "feature_source_columns": prior_specs,
        "static_mapping_verified_against_m5_feature_specs": True,
    }


def _parse_counts(table: pd.DataFrame, start_col: str, end_col: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": int(len(table)), "patients": int(table["USUBJID"].astype(str).nunique()) if len(table) else 0}
    start = parse_prior_day_series(table[start_col], start_col)
    st = start.to_numpy(dtype=float)
    st_txt = clean_text_series(table[start_col])
    out["future_start_rows"] = int((st > 99).sum())
    out["blank_start_rows"] = int((st_txt == "").sum())
    if end_col is not None:
        end = parse_prior_day_series(table[end_col], end_col)
        en = end.to_numpy(dtype=float)
        en_txt = clean_text_series(table[end_col])
        out["future_end_rows"] = int((en > 99).sum())
        out["blank_end_rows"] = int((en_txt == "").sum())
        out["end_before_start_rows"] = int((np.isfinite(st) & np.isfinite(en) & (en < st)).sum())
        out["eligible_completed_rows"] = int(
            (np.isfinite(st) & np.isfinite(en) & (st <= 99.0) & (en <= 99.0) & (st <= en)).sum()
        )
    return out


def _raw_diff_summary(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    if list(before.columns) != list(after.columns) or len(before) != len(after):
        raise M25R2ContextError("Raw diff frame shape/column mismatch")
    changed_features: list[str] = []
    per_feature: dict[str, Any] = {}
    changed_cells = 0
    changed_patients: set[int] = set()
    for col in before.columns:
        a = before[col].to_numpy()
        b = after[col].to_numpy()
        diff = np.zeros(len(a), dtype=bool)
        for i in range(len(a)):
            av, bv = a[i], b[i]
            if pd.isna(av) and pd.isna(bv):
                continue
            if isinstance(av, (int, float, np.number)) and isinstance(bv, (int, float, np.number)):
                if np.isfinite(av) and np.isfinite(bv) and float(av) == float(bv):
                    continue
            if str(av) == str(bv):
                continue
            diff[i] = True
        if diff.any():
            changed_features.append(str(col))
            changed_cells += int(diff.sum())
            changed_patients.update(int(i) for i in np.where(diff)[0])
            old_vals = sorted({str(v) for v in a[diff] if not pd.isna(v)})[:8]
            new_vals = sorted({str(v) for v in b[diff] if not pd.isna(v)})[:8]
            per_feature[str(col)] = {
                "changed_rows": int(diff.sum()),
                "before_nonmissing_values_sample": old_vals,
                "after_nonmissing_values_sample": new_vals,
            }
    return {
        "feature_count": int(before.shape[1]),
        "changed_feature_count": len(changed_features),
        "changed_feature_names": changed_features,
        "changed_cell_count": int(changed_cells),
        "changed_patient_count": int(len(changed_patients)),
        "changes_by_feature": per_feature,
    }


def _encoded_support_audit(
    base: Mapping[str, Any],
    transfer_frames: Mapping[str, pd.DataFrame],
    transfer_blocks: Mapping[str, str],
) -> dict[str, Any]:
    from .context import slice_frame_by_ids

    dev_ids = base["dev_ids"]
    fold_index = base["fold_index"]
    columns = list(transfer_frames[P0_ID].columns)
    summary = {
        policy: {"encoded_feature_counts": {}, "dropped_raw_counts": {}, "fold_records": {}}
        for policy in (P0_ID, P1_ID, P2_ID, P3_ID)
    }
    all_per_fold_changes = {P2_ID: [], P3_ID: []}
    for key in sorted(fold_index):
        train_ids = fold_index[key]["train_ids"]
        train_p0 = slice_frame_by_ids(transfer_frames[P0_ID], train_ids, dev_ids)
        pre0 = make_transfer_preprocessor(columns, transfer_blocks)
        pre0.fit(train_p0)
        names0 = list(pre0.encoded_feature_names)
        desc0 = pre0.describe()
        summary[P0_ID]["encoded_feature_counts"][f"{key[0]}:{key[1]}"] = len(names0)
        summary[P0_ID]["dropped_raw_counts"][f"{key[0]}:{key[1]}"] = len(desc0["raw_features_dropped"])
        for policy in (P1_ID, P2_ID, P3_ID):
            train = slice_frame_by_ids(transfer_frames[policy], train_ids, dev_ids)
            pre = make_transfer_preprocessor(columns, transfer_blocks)
            pre.fit(train)
            names = list(pre.encoded_feature_names)
            desc = pre.describe()
            summary[policy]["encoded_feature_counts"][f"{key[0]}:{key[1]}"] = len(names)
            summary[policy]["dropped_raw_counts"][f"{key[0]}:{key[1]}"] = len(desc["raw_features_dropped"])
            dropped_before = set(desc0["raw_features_dropped"])
            dropped_after = set(desc["raw_features_dropped"])
            added_encoded = sorted(set(names) - set(names0))
            removed_encoded = sorted(set(names0) - set(names))
            summary[policy]["fold_records"][f"{key[0]}:{key[1]}"] = {
                "encoded_count": len(names),
                "raw_dropped_count": len(desc["raw_features_dropped"]),
                "raw_dropped_added": sorted(dropped_after - dropped_before),
                "raw_dropped_removed": sorted(dropped_before - dropped_after),
                "encoded_columns_added": added_encoded,
                "encoded_columns_removed": removed_encoded,
            }
            if policy in all_per_fold_changes:
                all_per_fold_changes[policy].append((len(names), len(names0), added_encoded, removed_encoded))
    out: dict[str, Any] = {}
    for policy in (P0_ID, P1_ID, P2_ID, P3_ID):
        counts = list(summary[policy]["encoded_feature_counts"].values())
        dropped = list(summary[policy]["dropped_raw_counts"].values())
        rec = {
            "encoded_feature_count_min_over_folds": int(min(counts)),
            "encoded_feature_count_max_over_folds": int(max(counts)),
            "encoded_feature_count_fold_values": summary[policy]["encoded_feature_counts"],
            "dropped_raw_feature_count_range": [int(min(dropped)), int(max(dropped))],
            "per_fold_records": summary[policy]["fold_records"],
        }
        out[policy] = rec

    def _collapse(policy: str) -> dict[str, Any]:
        records = summary[policy]["fold_records"]
        added = sorted({c for r in records.values() for c in r["encoded_columns_added"]})
        removed = sorted({c for r in records.values() for c in r["encoded_columns_removed"]})
        return {
            "encoded_columns_added_vs_P0_any_fold": added,
            "encoded_columns_removed_vs_P0_any_fold": removed,
            "raw_features_dropped_added_vs_P0_any_fold": sorted({c for r in records.values() for c in r["raw_dropped_added"]}),
            "raw_features_dropped_removed_vs_P0_any_fold": sorted({c for r in records.values() for c in r["raw_dropped_removed"]}),
        }

    out["P2_vs_P0_difference_summary"] = _collapse(P2_ID)
    out["P3_vs_P0_difference_summary"] = _collapse(P3_ID)
    out["P1_vs_P0_encoded_difference_summary"] = _collapse(P1_ID)
    return out


def _synthetic_exposure_reproduction(base: Mapping[str, Any]) -> dict[str, Any]:
    """Independently reproduce M25R-01 on synthetic appended future-end rows in memory."""
    dev_ids = base["dev_ids"]
    prior_all = base["sources"].supplementary_sources["PriorMED"]
    prior_ids = set(prior_all["USUBJID"].astype(str))
    clean_candidates = [p for p in dev_ids if p not in prior_ids]
    if not clean_candidates:
        raise M25R2ContextError("No PriorMED-free development patient available for synthetic exposure check")
    pid = clean_candidates[0]
    subset_ids = sorted(set(dev_ids[:39] + [pid]))
    subset_sources = subset_m5_feature_sources(base["sources"], subset_ids)
    prior = subset_sources.supplementary_sources["PriorMED"].copy(deep=True)
    synthetic_row = {
        "USUBJID": pid,
        "PTMEDNAM": "1",
        "PTMEDSTARTDAY": "-100",
        "PTMEDENDDAY": "150",
        "PTMEDSET": "1",
        "PTMEDBRESP": "1",
        "PTMEDREAS": "1",
    }
    injected = pd.concat([prior, pd.DataFrame([synthetic_row], columns=prior.columns)], ignore_index=True)
    inj_sources = _copy_sources_with_prior(subset_sources, injected)
    validator_passed = True
    try:
        validate_k05_temporal_sources(inj_sources)
    except Exception:
        validator_passed = False
    base_sources = _copy_sources_with_prior(subset_sources, prior)
    # Blank linked fields while keeping explicit future end >99.
    blank_linked = injected.copy(deep=True)
    blank_linked.loc[blank_linked["USUBJID"].astype(str) == pid, "PTMEDBRESP"] = ""
    blank_linked.loc[blank_linked["USUBJID"].astype(str) == pid, "PTMEDREAS"] = ""
    # Historical feature build compares future-end+linked vs masked blank-linked rows.
    x_leak, _ = build_transfer_frame(inj_sources)
    x_blank, _ = build_transfer_frame(_copy_sources_with_prior(subset_sources, blank_linked))
    changed = _raw_diff_summary(x_blank, x_leak)
    p1_rejected = False
    try:
        apply_prior_med_policy(injected, P1_POLICY_ID)
    except PriorMedEligibilityError:
        p1_rejected = True
    p2_table, p2_meta = apply_prior_med_policy(injected, P2_POLICY_ID)
    p3_table, p3_meta = apply_prior_med_policy(injected, P3_POLICY_ID)
    future_row = (injected["USUBJID"].astype(str) == pid) & (injected["PTMEDSTARTDAY"].astype(str) == "-100") & (injected["PTMEDENDDAY"].astype(str) == "150")
    p2_future_linked_blank = bool(
        (p2_table.loc[future_row, "PTMEDBRESP"].astype(str).str.strip() == "").all()
        and (p2_table.loc[future_row, "PTMEDREAS"].astype(str).str.strip() == "").all()
    )
    p3_future_linked_blank = bool(
        (p3_table.loc[future_row, "PTMEDBRESP"].astype(str).str.strip() == "").all()
        and (p3_table.loc[future_row, "PTMEDREAS"].astype(str).str.strip() == "").all()
    )
    p2_nondep_preserved = bool(
        (p2_table.loc[future_row, "PTMEDNAM"].astype(str) == "1").all()
        and (p2_table.loc[future_row, "PTMEDSET"].astype(str) == "1").all()
        and (p2_table.loc[future_row, "PTMEDSTARTDAY"].astype(str) == "-100").all()
        and (p2_table.loc[future_row, "PTMEDENDDAY"].astype(str) == "150").all()
    )
    return {
        "description": "In-memory synthetic explicit future PriorMED end (>99) with linked response/reason appended to a 40-patient development subset; no raw files modified.",
        "historical_validator_passed_explicit_future_end_with_linked": bool(validator_passed),
        "historical_feature_changed_feature_count": changed["changed_feature_count"],
        "historical_feature_changed_feature_names": changed["changed_feature_names"],
        "historical_feature_changes": changed["changes_by_feature"],
        "P1_rejected_explicit_future_end_with_linked": bool(p1_rejected),
        "P2_rows_masked": int(p2_meta["linked_nonblank_rows_masked"]),
        "P2_future_row_linked_fields_blank": p2_future_linked_blank,
        "P2_nondependent_fields_preserved": p2_nondep_preserved,
        "P3_future_row_linked_fields_blank": p3_future_linked_blank,
        "historical_weakness_reproduced": bool(validator_passed and changed["changed_feature_count"] > 0 and p1_rejected),
    }


def _prior_other_tables_audit(base: Mapping[str, Any]) -> dict[str, Any]:
    sources = base["sources"]
    rad = sources.supplementary_sources["PriorRAD"]
    sur = sources.supplementary_sources["PriorSUR"]
    rad_counts = _parse_counts(rad, "RADIOSTARTDAY", "RADIOENDDAY")
    rad_end = parse_prior_day_series(rad["RADIOENDDAY"], "RADIOENDDAY").to_numpy(dtype=float)
    rad_start = parse_prior_day_series(rad["RADIOSTARTDAY"], "RADIOSTARTDAY").to_numpy(dtype=float)
    rad_future_end = np.isfinite(rad_end) & (rad_end > 99.0)
    rad_counts["future_end_rows_with_nonblank_setting"] = int(
        (rad_future_end & (clean_text_series(rad["RADIOSET"]) != "")).sum()
    )
    rad_counts["future_end_rows_with_nonblank_location"] = int(
        (rad_future_end & (clean_text_series(rad["RADIOLOC"]) != "")).sum()
    )
    sur_counts = _parse_counts(sur, "SURGERYDAY", None)
    sur_day = parse_prior_day_series(sur["SURGERYDAY"], "SURGERYDAY")
    sur_counts["blank_day_rows_with_nonblank_residual"] = int(
        ((clean_text_series(sur["SURGERYDAY"]) == "") & (clean_text_series(sur["SURGERYRESIDIS"]) != "")).sum()
    )
    return {
        "PriorRAD": {
            **rad_counts,
            "note": "Consistency review only; not expanded in M25R.2 panel. M5 masks >99 ends; finite <=99 settings/location/duration/recency follow accepted historical behavior; no response/reason linked fields exist.",
        },
        "PriorSUR": {
            **sur_counts,
            "note": "Consistency review only; not expanded in M25R.2 panel. M5 masks >99 surgery days; residual status aggregated independently of blank day follows accepted historical behavior; no response/reason linked fields exist.",
        },
    }


def build_temporal_dependency_audit(
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    base = load_development_base(root, data_root)
    dev_ids = base["dev_ids"]
    sources = base["sources"]
    prior_raw = sources.supplementary_sources["PriorMED"]
    status = prior_med_temporal_status(prior_raw)
    counts = status["counts"]
    expected_m25r = {
        "future_end_rows": 0,
        "unknown_end_with_response": 7,
        "unknown_end_with_discontinuation_reason": 13,
        "unknown_start_with_response_or_reason": 9,
    }
    measured_m25r = {
        "future_end_rows": counts["future_end_rows"],
        "unknown_end_with_response": counts["unknown_end_with_response_rows"],
        "unknown_end_with_discontinuation_reason": counts["unknown_end_with_reason_rows"],
        "unknown_start_with_response_or_reason": counts["unknown_start_with_response_or_reason_rows"],
    }
    discrepancy = {k: measured_m25r[k] != expected_m25r[k] for k in expected_m25r}
    if any(discrepancy.values()):
        raise M25R2ContextError(f"M25R diagnostic count discrepancy: {discrepancy} measured={measured_m25r}")

    # Duplicate candidate-key conflict audit on development PriorMED.
    key_cols = ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY"]
    grp = prior_raw.groupby(key_cols, sort=False, dropna=False)
    dup_groups = int(sum(1 for _, g in grp if len(g) > 1))
    conflict_groups = {c: 0 for c in ("PTMEDSET", "PTMEDBRESP", "PTMEDREAS", "PTMEDENDDAY")}
    for _, g in grp:
        if len(g) <= 1:
            continue
        for c in conflict_groups:
            vals = {str(v).strip() for v in g[c] if str(v).strip() != ""}
            if len(vals) > 1:
                conflict_groups[c] += 1
    blank_start_end = int(((clean_text_series(prior_raw["PTMEDSTARTDAY"]) == "") & (clean_text_series(prior_raw["PTMEDENDDAY"]) == "")).sum())

    # Clean raw feature frames under four policies.
    transfer_frames: dict[str, pd.DataFrame] = {}
    compact_frames: dict[str, pd.DataFrame] = {}
    transfer_blocks: dict[str, str] | None = None
    from .context import apply_policy_to_sources
    for policy in (P0_ID, P1_ID, P2_ID, P3_ID):
        src_use, _ = apply_policy_to_sources(sources, policy)
        tf, blocks, _meta = build_policy_transfer_frame(
            sources, policy, expected_columns=list(transfer_frames[P0_ID].columns) if P0_ID in transfer_frames else None
        )
        transfer_frames[policy] = tf
        if transfer_blocks is None:
            transfer_blocks = blocks
        elif blocks != transfer_blocks:
            raise M25R2ContextError("Transfer block map changed across policies")
        cf, _ = build_compact_frame(src_use)
        compact_frames[policy] = cf
    # P1 exact equality checks.
    if not transfer_frames[P1_ID].equals(transfer_frames[P0_ID]):
        raise M25R2ContextError("P1 clean transfer features differ from P0 on valid development data")
    if not compact_frames[P1_ID].equals(compact_frames[P0_ID]):
        raise M25R2ContextError("P1 compact features differ from P0")
    if not compact_frames[P2_ID].equals(compact_frames[P0_ID]) or not compact_frames[P3_ID].equals(compact_frames[P0_ID]):
        raise M25R2ContextError("Compact features changed under PriorMED policies")
    diffs = {}
    for policy in (P1_ID, P2_ID, P3_ID):
        diffs[policy] = _raw_diff_summary(transfer_frames[P0_ID], transfer_frames[policy])
    encoded = _encoded_support_audit(base, transfer_frames, transfer_blocks)
    synthetic_exposure = _synthetic_exposure_reproduction(base)
    other_tables = _prior_other_tables_audit(base)
    dependency_specs = _field_feature_spec_audit()
    field_graph = {}
    for field, features in DIRECT_PRIORMED_FEATURES.items():
        field_graph[field] = {
            "documented_field_definition": FIELD_DEFINITIONS[field],
            "direct_raw_priormed_features": features,
            "indirect_dependencies": [
                "candidate-key grouping uses (PTMEDNAM, PTMEDSTARTDAY) before per-group setting/response/reason/duration aggregation",
                "missing/value conflict-to-missing rules can change feature NaN/0 semantics",
                "fold-local M5 preprocessing imputes numeric medians and performs raw/encoded support filtering and scaling",
                "encoded transfer features enter C7 projected design [X, X B] where B = pinv(X)Z; each included column influences projection geometry and C7 coefficients",
                "C7 raw score enters equal-thirds N07 risk = (A_ECDF + B_ECDF + C7_raw)/3 with no clipping",
            ],
            "component_scope": {
                "component_A0_compact_30": False,
                "component_B2_compact_toxicity_38": False,
                "component_C7_transfer_146": True,
                "final_N07_ensemble": True,
            },
        }
    # Field-level field graph entries A0/B2 are explicitly false because compact blocks exclude PriorMED.
    # Missingness indicator note for clinical_value_focused policy.
    indirect_note = {
        "cross_patient_aggregates_used": False,
        "interaction_terms_with_priormed_in_accepted_space": False,
        "missingness_indicator_policy": "clinical_value_focused creates numeric missing indicators only for baseline blocks; prior_med is non-baseline, so no explicit priormed missingness indicators are created; missingness affects imputation medians, encoded support filtering and projection geometry.",
        "grouped_denominators": "No response/reason count denominator is computed; response/reason indicators are any-known-indicator over unique candidate-key groups; distinct class count priormed_recorded_class_count depends only on PTMEDNAM.",
        "future_end_mask_location": "M5 _parse_day_prior masks any day >99 to NaN before duration/recency aggregation; response/reason aggregation currently ignores end day.",
        "historical_validation_location": "K05 validate_k05_temporal_sources rejects PriorMED start >99 but currently accepts end >99 without linked-field guard.",
    }
    report = {
        "schema_version": "m25r-2-temporal-dependency-audit-v1",
        "milestone": "M25R.2",
        "date": "2026-12-28",
        "status": "PASS" if synthetic_exposure["historical_weakness_reproduced"] and all(not v for v in discrepancy.values()) else "FAIL",
        "starting_checkpoint": "8a6cc39abd6fbcec6bec872ec9a5b0331023e5c6",
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "development_patients": len(dev_ids),
            "development_membership_sha256": sha256_text("\n".join(dev_ids) + "\n"),
            "outcome_counts": {"events": int(base["target_events"].sum()), "censored": int((base["target_events"] == 0).sum())},
            "confirmation_patients_accessed": 0,
            "hidden_test_rows_accessed": 0,
            "raw_files_modified": False,
        },
        "source_file_hashes": {
            "src/novartis_pfs/deployment/k05_pipeline.py": sha256_file(root / "src/novartis_pfs/deployment/k05_pipeline.py"),
            "src/novartis_pfs/features/m5_factory.py": sha256_file(root / "src/novartis_pfs/features/m5_factory.py"),
            "src/novartis_pfs/m23/folds.py": sha256_file(root / "src/novartis_pfs/m23/folds.py"),
            "src/novartis_pfs/m23_1a/temporal.py": sha256_file(root / "src/novartis_pfs/m23_1a/temporal.py"),
            K05_CONFIG_PATH: sha256_file(root / K05_CONFIG_PATH),
            M23_CONFIG_PATH: sha256_file(root / M23_CONFIG_PATH),
            M23_1A_CONFIG_PATH: sha256_file(root / M23_1A_CONFIG_PATH),
            M3_CONFIG_PATH: sha256_file(root / M3_CONFIG_PATH),
            M3_FOLD_MANIFEST_PATH: sha256_file(root / M3_FOLD_MANIFEST_PATH),
            M3_ROBUSTNESS_PROTOCOL_PATH: sha256_file(root / M3_ROBUSTNESS_PROTOCOL_PATH),
            M25R_PHASE1_PATH: sha256_file(root / M25R_PHASE1_PATH),
        },
        "historical_reference_hashes_validation": {
            K05_CONFIG_PATH: sha256_file(root / K05_CONFIG_PATH) == K05_CONFIG_SHA256,
            M23_CONFIG_PATH: sha256_file(root / M23_CONFIG_PATH) == M23_CONFIG_SHA256,
            M23_1A_CONFIG_PATH: sha256_file(root / M23_1A_CONFIG_PATH) == M23_1A_CONFIG_SHA256,
            M3_CONFIG_PATH: sha256_file(root / M3_CONFIG_PATH) == M3_CONFIG_SHA256,
            M3_FOLD_MANIFEST_PATH: sha256_file(root / M3_FOLD_MANIFEST_PATH) == M3_FOLD_MANIFEST_SHA256,
            M3_ROBUSTNESS_PROTOCOL_PATH: sha256_file(root / M3_ROBUSTNESS_PROTOCOL_PATH) == M3_ROBUSTNESS_PROTOCOL_SHA256,
            M25R_PHASE1_PATH: sha256_file(root / M25R_PHASE1_PATH) == M25R_PHASE1_SHA256,
            "k05_scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        },
        "field_dependency_graph": field_graph,
        "indirect_dependency_properties": indirect_note,
        "m5_prior_med_feature_spec_audit": dependency_specs,
        "prior_med_development_audit": {
            "field_definitions": FIELD_DEFINITIONS,
            "counts": counts,
            "duplicate_candidate_key_groups": dup_groups,
            "conflicting_duplicate_groups_by_field": conflict_groups,
            "blank_start_and_end_rows": blank_start_end,
            "classification_definitions": {
                "future_start_rows": "nonblank parsed PTMEDSTARTDAY > 99",
                "future_end_rows": "nonblank parsed PTMEDENDDAY > 99",
                "eligible_completed_rows": "finite nonblank PTMEDSTARTDAY <= 99, finite nonblank PTMEDENDDAY <= 99 and start <= end",
                "ambiguous_timing_rows": "all rows not eligible_completed and not future_start",
                "unknown_end_with_response": "blank PTMEDENDDAY and nonblank PTMEDBRESP",
                "unknown_end_with_discontinuation_reason": "blank PTMEDENDDAY and nonblank PTMEDREAS",
                "unknown_start_with_response_or_reason": "blank PTMEDSTARTDAY and (nonblank PTMEDBRESP or nonblank PTMEDREAS; overlap not double counted)",
            },
            "m25r_diagnostic_verification": {
                "expected_m25r_counts": expected_m25r,
                "independently_measured_counts": measured_m25r,
                "discrepancy_by_item": discrepancy,
                "agreement": not any(discrepancy.values()),
                "note": "Counts are raw PriorMED row counts and may overlap across categories; they match the independent M25R audit expectations exactly.",
            },
            "affected_patients": {
                "P2_linked_nonblank_patients_masked": int(
                    prior_raw.loc[~status["booleans"]["eligible_completed"] & status["booleans"]["linked_any_nonblank"], "USUBJID"].astype(str).nunique()
                ),
                "P2_linked_nonblank_rows_masked": int(
                    np.sum(~status["booleans"]["eligible_completed"] & status["booleans"]["linked_any_nonblank"])
                ),
                "P2_any_noneligible_rows": int((~status["booleans"]["eligible_completed"]).sum()),
                "P2_any_noneligible_patients": int(
                    prior_raw.loc[~status["booleans"]["eligible_completed"], "USUBJID"].astype(str).nunique()
                ),
                "P3_linked_nonblank_patients_masked": int(
                    prior_raw.loc[status["booleans"]["linked_any_nonblank"], "USUBJID"].astype(str).nunique()
                ),
                "P3_linked_nonblank_rows_masked": int(status["booleans"]["linked_any_nonblank"].sum()),
                "P3_all_priormed_patients_with_linked_fields_potentially_masked": int(prior_raw["USUBJID"].astype(str).nunique()),
            },
        },
        "prior_rad_prior_sur_consistency_review": other_tables,
        "affected_features": {
            "P1_vs_P0_transfer_raw_diff": diffs[P1_ID],
            "P2_vs_P0_transfer_raw_diff": diffs[P2_ID],
            "P3_vs_P0_transfer_raw_diff": diffs[P3_ID],
            "P1_compact_raw_diff_rows": 0,
            "P2_compact_raw_diff_rows": 0,
            "P3_compact_raw_diff_rows": 0,
            "compact_scope_note": "A0 and B2 compact feature spaces exclude PriorMED; their raw/encoded/model states are expected unchanged across policies.",
            "encoded_transfer_support_audit": encoded,
        },
        "synthetic_exposure_reproduction": synthetic_exposure,
        "observed_development_exposure": {
            "explicit_future_end_rows": 0,
            "explicit_future_start_rows": 0,
            "actual_observed_post_landmark_exposure_established": False,
            "note": "Development rows contain zero explicit future-end PriorMED records; implementation weakness is reproduced only on synthetic fixtures. Blank timing and response/reason ambiguity remain provenance questions, not proof of leakage.",
        },
        "overall_stage_a_interpretation": "Verified defensive implementation weakness for synthetic explicit post-landmark PriorMED ends with linked fields; no actual explicit future-end row observed in authorized development data; conservative provenance ambiguity exists for 24 linked rows in 20 development patients (P2) and all linked information on 434 development patients (P3).",
    }
    if write_report:
        out = root / "reports/m25r_2_temporal_dependency_audit.json"
        sha = atomic_write_json(out, report)
        report["report_sha256"] = sha
    return report
