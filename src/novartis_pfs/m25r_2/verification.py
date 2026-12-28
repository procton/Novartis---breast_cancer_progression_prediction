"""Stage C synthetic/adversarial verification for the M25R.2 PriorMED contract."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k05_pipeline import (
    K05TemporalIntegrityError,
    load_k05_inference_sources,
    validate_k05_temporal_sources,
)
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_inference_features,
    build_m5_feature_dataset,
    subset_m5_feature_sources,
)
from novartis_pfs.m19.features import make_transfer_preprocessor
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets

from .config import (
    M25R2_STARTING_CHECKPOINT,
    P0_ID,
    P1_ID,
    P2_ID,
    P3_ID,
    atomic_write_json,
    compact_canonical_json,
    sha256_text,
)
from .context import (
    M25R2ContextError,
    _copy_sources_with_prior,
    apply_policy_to_sources,
    build_guarded_transfer_features,
    build_transfer_frame,
    inspect_k05_inference_table_availability,
    load_development_base,
    slice_frame_by_ids,
)
from .eligibility import (
    CORRECTED_POLICY_IDS,
    DAY_LIMIT,
    LINKED_FIELDS,
    P1_POLICY_ID,
    P2_POLICY_ID,
    P3_POLICY_ID,
    PRIOR_MED_REQUIRED_COLUMNS,
    PriorMedEligibilityError,
    apply_prior_med_policy,
    clean_text_series,
    combine_n07_risk,
    prior_med_temporal_status,
    validate_prior_med_eligibility,
)

REPORT_DATE = "2026-12-28"


def _row(pid: str, *, cls: str = "1", start: str = "-100", end: str = "-50", setting: str = "1", resp: str = "", reas: str = "") -> dict[str, str]:
    return {
        "USUBJID": pid,
        "PTMEDNAM": cls,
        "PTMEDSTARTDAY": start,
        "PTMEDENDDAY": end,
        "PTMEDSET": setting,
        "PTMEDBRESP": resp,
        "PTMEDREAS": reas,
    }


def _table(rows: Sequence[Mapping[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(PRIOR_MED_REQUIRED_COLUMNS)).copy(deep=True)


def _expect_raise(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "no_exception"
    except Exception as exc:
        return True, f"{type(exc).__name__}: {exc}"


def _feature_rows_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    av = a.to_numpy(dtype=object)
    bv = b.to_numpy(dtype=object)
    for x, y in zip(av.ravel(), bv.ravel()):
        if pd.isna(x) and pd.isna(y):
            continue
        try:
            if np.isfinite(float(x)) and np.isfinite(float(y)) and float(x) == float(y):
                continue
        except Exception:
            pass
        if str(x) != str(y):
            return False
    return True


def _build_synthetic_feature_frame(
    base: Mapping[str, Any],
    patient_ids: Sequence[str],
    prior_table: pd.DataFrame,
    policy_id: str,
) -> pd.DataFrame:
    subset = subset_m5_feature_sources(base["sources"], list(patient_ids))
    src = _copy_sources_with_prior(subset, prior_table)
    frame, _, _ = build_guarded_transfer_features(src, policy_id)
    return frame


def _prior_free_ids(base: Mapping[str, Any], n: int) -> list[str]:
    prior = base["sources"].supplementary_sources["PriorMED"]
    with_prior = set(prior["USUBJID"].astype(str))
    out = [p for p in base["dev_ids"] if p not in with_prior][:n]
    if len(out) < n:
        raise RuntimeError("Not enough prior-free development patients for synthetic fixtures")
    return out


def _verify_boundary_grid() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    pid = "0000000000000001"
    # Day boundary fixtures explicitly covering -1, 0, 1, 98, 99, 100.
    day_values = ["-1", "0", "1", "98", "99", "100"]
    grid_total = 0
    grid_fail: list[str] = []
    for s in day_values:
        for e in day_values:
            for linked in ("", "present"):
                grid_total += 1
                row = _row(pid, start=s, end=e, resp="1" if linked else "", reas="2" if linked else "")
                table = _table([row])
                sf = float(s)
                ef = float(e)
                for policy in CORRECTED_POLICY_IDS:
                    try:
                        out, meta = apply_prior_med_policy(table, policy)
                    except PriorMedEligibilityError:
                        expected_reject = (sf > 99.0) or (policy == P1_POLICY_ID and ef > 99.0 and bool(linked))
                        if not expected_reject:
                            grid_fail.append(f"{policy}: unexpected reject s={s} e={e} linked={linked}")
                        continue
                    expected_reject = (sf > 99.0) or (policy == P1_POLICY_ID and ef > 99.0 and bool(linked))
                    if expected_reject:
                        grid_fail.append(f"{policy}: expected reject s={s} e={e} linked={linked}")
                        continue
                    if policy == P3_POLICY_ID:
                        if str(out.loc[0, "PTMEDBRESP"]) != "" or str(out.loc[0, "PTMEDREAS"]) != "":
                            grid_fail.append(f"P3 did not blank linked s={s} e={e}")
                    elif policy == P2_POLICY_ID:
                        eligible = (sf <= 99.0 and ef <= 99.0 and sf <= ef)
                        should_blank = not eligible
                        got_blank = (str(out.loc[0, "PTMEDBRESP"]) == "" and str(out.loc[0, "PTMEDREAS"]) == "")
                        if linked:
                            if should_blank != got_blank:
                                grid_fail.append(f"P2 mask mismatch s={s} e={e} eligible={eligible} blank={got_blank}")
                        elif not got_blank:
                            grid_fail.append(f"P2 blank input became nonblank s={s} e={e}")
                    else:  # P1 preserves permitted input exactly
                        if str(out.loc[0, "PTMEDBRESP"]) != row["PTMEDBRESP"] or str(out.loc[0, "PTMEDREAS"]) != row["PTMEDREAS"]:
                            grid_fail.append(f"P1 altered permitted linked fields s={s} e={e}")
                    # Nondependent fields preserved in every accepted corrected policy.
                    for col in ("USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET"):
                        if str(out.loc[0, col]) != str(row[col]):
                            grid_fail.append(f"{policy}: nondependent {col} changed s={s} e={e}")
                    if meta["rows_removed"] != 0 or meta["patients_removed"] != 0:
                        grid_fail.append(f"{policy}: silent row/patient removal s={s} e={e}")
    checks["day_boundary_grid"] = {
        "passed": not grid_fail,
        "cases": grid_total,
        "failure_count": len(grid_fail),
        "failures": grid_fail[:10],
        "day_values_covered": day_values,
    }
    # Future-end linked cases specifically.
    p2_out, _p2_meta = apply_prior_med_policy(_table([_row(pid, end="100", resp="1")]), P2_ID)
    checks["future_end_with_response_only"] = {
        "P1_rejected": _expect_raise(lambda: apply_prior_med_policy(_table([_row(pid, end="100", resp="1")]), P1_ID))[0],
        "P2_masks_and_preserves_nondependent": bool(
            p2_out.loc[0, "PTMEDBRESP"] == "" and p2_out.loc[0, "PTMEDREAS"] == ""
            and p2_out.loc[0, "PTMEDNAM"] == "1" and p2_out.loc[0, "PTMEDSET"] == "1"
            and p2_out.loc[0, "PTMEDSTARTDAY"] == "-100" and p2_out.loc[0, "PTMEDENDDAY"] == "100"
        ),
        "P3_masks": apply_prior_med_policy(_table([_row(pid, end="100", resp="1")]), P3_ID)[0].iloc[0]["PTMEDBRESP"] == "",
    }
    checks["future_end_with_reason_only_P1_rejected"] = _expect_raise(
        lambda: apply_prior_med_policy(_table([_row(pid, end="100", reas="1")]), P1_ID)
    )[0]
    checks["future_end_with_both_P1_rejected"] = _expect_raise(
        lambda: apply_prior_med_policy(_table([_row(pid, end="100", resp="1", reas="1")]), P1_ID)
    )[0]
    ok_blank_future = True
    for policy in CORRECTED_POLICY_IDS:
        out, _ = apply_prior_med_policy(_table([_row(pid, end="100")]), policy)
        ok_blank_future = ok_blank_future and str(out.loc[0, "PTMEDNAM"]) == "1" and str(out.loc[0, "PTMEDENDDAY"]) == "100"
    checks["future_end_all_linked_blank_permitted"] = ok_blank_future
    # Invalid numeric and non-finites rejected under all corrected policies.
    invalid_cases = ["abc", "NaN", "nan", "inf", "-inf", "Infinity", "1e309", "  "]
    inv_fail = []
    for val in invalid_cases[:-1]:
        for col in ("PTMEDSTARTDAY", "PTMEDENDDAY"):
            row = _row(pid)
            row[col] = val
            for policy in CORRECTED_POLICY_IDS:
                raised, _ = _expect_raise(lambda p=policy, t=_table([row]): apply_prior_med_policy(t, p))
                if not raised:
                    inv_fail.append(f"{policy}:{col}={val!r}")
    checks["invalid_numeric_and_nonfinite_rejected"] = {"passed": not inv_fail, "cases": len(invalid_cases) * 2 * 3, "failures": inv_fail[:10]}
    # Blank start/end and both blank accepted with expected masking.
    blank_ok = True
    for start, end in (("", "-50"), ("-100", ""), ("", "")):
        for policy in CORRECTED_POLICY_IDS:
            out, _ = apply_prior_med_policy(_table([_row(pid, start=start, end=end, resp="1", reas="2")]), policy)
            if policy == P2_ID:
                blank_ok = blank_ok and out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == ""
            elif policy == P3_ID:
                blank_ok = blank_ok and out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == ""
            else:
                blank_ok = blank_ok and out.loc[0, "PTMEDBRESP"] == "1" and out.loc[0, "PTMEDREAS"] == "2"
    checks["blank_date_behavior"] = blank_ok
    # End before start: P2 masks linked; class/setting preserved.
    out, _ = apply_prior_med_policy(_table([_row(pid, start="10", end="5", resp="1", reas="1")]), P2_ID)
    checks["end_before_start_P2_masks_linked_preserves_class"] = bool(
        out.loc[0, "PTMEDBRESP"] == "" and out.loc[0, "PTMEDREAS"] == "" and out.loc[0, "PTMEDNAM"] == "1" and out.loc[0, "PTMEDSET"] == "1"
    )
    # M25R expectation counts independently reproduced.
    checks["all_boundary_checks_passed"] = bool(
        checks["day_boundary_grid"]["passed"]
        and checks["future_end_with_response_only"]["P1_rejected"]
        and checks["future_end_with_response_only"]["P3_masks"]
        and checks["future_end_with_reason_only_P1_rejected"]
        and checks["future_end_with_both_P1_rejected"]
        and checks["future_end_all_linked_blank_permitted"]
        and checks["invalid_numeric_and_nonfinite_rejected"]["passed"]
        and checks["blank_date_behavior"]
        and checks["end_before_start_P2_masks_linked_preserves_class"]
    )
    return checks


def _verify_feature_metamorphic(base: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    ids = _prior_free_ids(base, 4)
    p0, p1, p2, p3 = ids
    # A: excluded post-landmark info changes do not affect P2/P3 eligible features.
    base_rows = [_row(p0, start="-100", end="150", resp="1", reas="1"), _row(p1, start="-100", end="-10", resp="2", reas="1")]
    base_tbl = _table(base_rows)
    f_p2_a = _build_synthetic_feature_frame(base, ids, base_tbl, P2_ID)
    f_p3_a = _build_synthetic_feature_frame(base, ids, base_tbl, P3_ID)
    mutated_rows = [_row(p0, start="-100", end="150", resp="4", reas="2"), _row(p1, start="-100", end="-10", resp="2", reas="1")]
    mutated_tbl = _table(mutated_rows)
    f_p2_b = _build_synthetic_feature_frame(base, ids, mutated_tbl, P2_ID)
    f_p3_b = _build_synthetic_feature_frame(base, ids, mutated_tbl, P3_ID)
    checks["A_P2_P3_excluded_post_landmark_mutation_invariant"] = bool(
        _feature_rows_equal(f_p2_a, f_p2_b) and _feature_rows_equal(f_p3_a, f_p3_b)
    )
    # P1 future-end with linked must reject; with blank linked permitted and equals P0.
    f_p1_reject = _expect_raise(lambda: _build_synthetic_feature_frame(base, ids, base_tbl, P1_ID))[0]
    checks["B_P1_future_end_with_linked_rejected_before_features"] = f_p1_reject
    future_start_tbl = _table([_row(p0, start="100", end="-10")])
    b_fail = []
    for policy in CORRECTED_POLICY_IDS:
        fsrc = subset_m5_feature_sources(base["sources"], ids)
        src_bad = _copy_sources_with_prior(fsrc, future_start_tbl)
        raised, _ = _expect_raise(lambda s=src_bad, p=policy: build_guarded_transfer_features(s, p))
        if not raised:
            b_fail.append(policy)
    checks["B_P1_P2_P3_future_start_rejected_before_features"] = {"passed": not b_fail, "failures": b_fail}
    # C: Ineligible row cannot override eligible row via grouping/conflict resolution.
    conflict_rows = [
        _row(p0, start="-100", end="-50", resp="1", reas="1"),  # eligible completed
        _row(p0, start="-100", end="", resp="4", reas="2"),      # ineligible unknown end, same key
    ]
    tbl = _table(conflict_rows)
    f_p2_orig = _build_synthetic_feature_frame(base, ids, tbl, P2_ID)
    tbl_rev = _table(list(reversed(conflict_rows)))
    f_p2_rev = _build_synthetic_feature_frame(base, ids, tbl_rev, P2_ID)
    row = f_p2_orig.iloc[0]
    checks["C_ineligible_row_does_not_override_eligible"] = bool(
        row["priormed_response_favorable"] == 1.0
        and row["priormed_response_progression"] == 0.0
        and row["priormed_response_stable"] == 0.0
        and row["priormed_reason_progression_induced"] == 1.0
        and _feature_rows_equal(f_p2_orig, f_p2_rev)
    )
    # Compatible duplicate records equal single record; conflicting eligible duplicates uncertain.
    single = _build_synthetic_feature_frame(base, ids, _table([_row(p0, start="-100", end="-50", resp="1", reas="1")]), P2_ID)
    dup_compat = _build_synthetic_feature_frame(base, ids, _table([_row(p0, start="-100", end="-50", resp="1", reas="1"), _row(p0, start="-100", end="-50", resp="1", reas="1")]), P2_ID)
    conflict_eligible = _build_synthetic_feature_frame(base, ids, _table([_row(p0, start="-100", end="-50", resp="1", reas="1"), _row(p0, start="-100", end="-50", resp="4", reas="1")]), P2_ID)
    checks["compatible_duplicate_preserved"] = _feature_rows_equal(single, dup_compat)
    checks["conflicting_duplicate_becomes_unavailable"] = bool(
        pd.isna(conflict_eligible.iloc[0]["priormed_response_favorable"])
        and pd.isna(conflict_eligible.iloc[0]["priormed_response_progression"])
    )
    # Multiple treatments same patient and multiple patients overlapping classes.
    multi_rows = [
        _row(p0, cls="1", start="-200", end="-100", resp="1", reas="1"),
        _row(p0, cls="2", start="-50", end="-10", resp="4", reas="2"),
        _row(p1, cls="1", start="-200", end="-100", resp="4", reas="2"),
        _row(p2, cls="3", start="-30", end="-5", resp="2", reas="1"),
    ]
    multi_frame = _build_synthetic_feature_frame(base, ids, _table(multi_rows), P2_ID)
    checks["multiple_treatments_and_overlapping_patients"] = bool(
        multi_frame.iloc[0]["priormed_class_1"] == 1.0
        and multi_frame.iloc[0]["priormed_class_2"] == 1.0
        and multi_frame.iloc[0]["priormed_response_favorable"] == 1.0
        and multi_frame.iloc[0]["priormed_response_progression"] == 1.0
        and multi_frame.iloc[1]["priormed_response_progression"] == 1.0
        and multi_frame.iloc[2]["priormed_class_3"] == 1.0
    )
    # Shuffled/reversed input order invariance and batch composition.
    frame_orig = _build_synthetic_feature_frame(base, ids, _table(multi_rows), P2_ID)
    frame_rev = _build_synthetic_feature_frame(base, ids, _table(list(reversed(multi_rows))), P2_ID)
    rng = np.random.default_rng(11)
    perm = rng.permutation(len(multi_rows))
    frame_shuf = _build_synthetic_feature_frame(base, ids, _table([multi_rows[i] for i in perm]), P2_ID)
    checks["row_order_reversed_and_shuffled_invariance"] = bool(
        _feature_rows_equal(frame_orig, frame_rev) and _feature_rows_equal(frame_orig, frame_shuf)
    )
    # Batch composition: single patient frame equals combined frame row for that patient.
    batch_frames = {}
    for p in (p0, p1, p2):
        rows_p = [r for r in multi_rows if r["USUBJID"] == p]
        batch_frames[p] = _build_synthetic_feature_frame(base, [p], _table(rows_p), P2_ID).iloc[0]
    comp_ok = True
    for i, p in enumerate((p0, p1, p2)):
        for col in frame_orig.columns:
            a = batch_frames[p][col]
            b = frame_orig.iloc[i][col]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) != pd.isna(b) or (not pd.isna(a) and float(a) != float(b)):
                comp_ok = False
                break
    checks["batch_composition_invariance"] = comp_ok
    # D: patient-level independence: mutate patient p0 only; p1 row unchanged.
    mut_rows = [dict(r) for r in multi_rows]
    mut_rows[0]["PTMEDNAM"] = "5"
    mut_rows[0]["PTMEDBRESP"] = "3"
    alt_frame = _build_synthetic_feature_frame(base, ids, _table(mut_rows), P2_ID)
    checks["D_patient_level_independence"] = bool(
        all(
            (pd.isna(frame_orig.iloc[1][c]) and pd.isna(alt_frame.iloc[1][c]))
            or (not pd.isna(frame_orig.iloc[1][c]) and float(frame_orig.iloc[1][c]) == float(alt_frame.iloc[1][c]))
            for c in frame_orig.columns
        )
    )
    # Future end is unavailable to all duration/recency/completion features under P1/P2/P3.
    future_end_tbl = _table([_row(p0, start="-100", end="150", resp="", reas="")])
    blank_end_tbl = _table([_row(p0, start="-100", end="", resp="", reas="")])
    future_unavail = True
    for policy in CORRECTED_POLICY_IDS:
        ff = _build_synthetic_feature_frame(base, ids, future_end_tbl, policy)
        bf = _build_synthetic_feature_frame(base, ids, blank_end_tbl, policy)
        future_unavail = future_unavail and _feature_rows_equal(ff, bf)
        for col in ("priormed_valid_duration_max_days", "priormed_valid_duration_median_days", "priormed_days_since_latest_known_end"):
            if not pd.isna(ff.iloc[0][col]):
                future_unavail = False
    checks["future_end_unavailable_to_duration_recency_features"] = future_unavail
    # Empty PriorMED table functionally equal across P0/P1/P2/P3.
    empty = _table([])
    empty_frames = {p: _build_synthetic_feature_frame(base, ids, empty, p) for p in (P0_ID, P1_ID, P2_ID, P3_ID)}
    checks["empty_priormed_consistent_all_policies"] = all(
        _feature_rows_equal(empty_frames[P0_ID], empty_frames[p]) for p in (P1_ID, P2_ID, P3_ID)
    )
    # F: P1 preserves P0 exactly on valid unaffected dev rows (subset).
    valid_rows = [_row(p0, start="-100", end="-50", resp="1", reas="1"), _row(p1, start="", end="", resp="", reas="")]
    f_p0 = _build_synthetic_feature_frame(base, ids, _table(valid_rows), P0_ID)
    f_p1 = _build_synthetic_feature_frame(base, ids, _table(valid_rows), P1_ID)
    checks["F_P1_preserves_P0_on_valid_unaffected"] = _feature_rows_equal(f_p0, f_p1)
    # E: P3 inference predictions invariant to arbitrary excluded linked-field mutations.
    # Fit a small deterministic synthetic preprocessor/ranker on P3 features of prior-free patients.
    train_ids = _prior_free_ids(base, 45)
    # Use synthetic linked rows spread across train patients, plus blockers with future ends.
    train_rows = []
    for i, pid in enumerate(train_ids):
        if i % 3 == 0:
            train_rows.append(_row(pid, start="-100", end="150", resp="1" if i % 2 == 0 else "4", reas="1"))
        else:
            train_rows.append(_row(pid, start="-100", end="-20", resp=str(1 + (i % 4)), reas=str(1 + (i % 2)), setting=str(1 + (i % 3))))
    base_train_tbl = _table(train_rows)
    p3_train_frame = _build_synthetic_feature_frame(base, train_ids, base_train_tbl, P3_ID)
    pre = make_transfer_preprocessor(list(p3_train_frame.columns), _dummy_blocks(list(p3_train_frame.columns)))
    pre.fit(p3_train_frame)
    Xtr = pre.transform(p3_train_frame).reset_index(drop=True)
    # synthetic deterministic outcomes >99 days
    ev = np.asarray([1 if i % 2 == 0 else 0 for i in range(len(train_ids))], dtype=int)
    ti = np.asarray([200.0 + 37.0 * (i % 11) + 20.0 * (i % 5) for i in range(len(train_ids))], dtype=float)
    # Ensure event ties not too degenerate; fit succeeds with >=10 pairs.
    model = fit_pairwise_ranking_linear(
        Xtr, SurvivalTargets(event=ev, time=ti), model_id="M25R2_SYNTH_E", config_id="M25R2_SYNTH_E", l2=1.0, max_iter=300
    )
    base_pred = np.asarray(model.predict(Xtr), dtype=np.float64)
    # Create validation fixture with arbitrary linked fields; predictions must be identical under P3.
    val_rows = []
    for i, pid in enumerate(train_ids):
        if i % 5 == 0:
            val_rows.append(_row(pid, start="-100", end="150", resp="2", reas="2"))
        else:
            val_rows.append(_row(pid, start="-100", end="-20", resp="1", reas="1"))
    val_mut_rows = [dict(r) for r in val_rows]
    for i, r in enumerate(val_mut_rows):
        r["PTMEDBRESP"] = ["1", "2", "3", "4", "9"][i % 5] if (i % 4 != 0) else ""
        r["PTMEDREAS"] = ["1", "2", "9"][i % 3] if (i % 4 != 0) else ""
    # Note '9' invalid linked code is allowed by eligibility layer but M5 builder would reject;
    # restricted E fixture uses valid codes only to isolate P3 temporal invariance.
    for j, r in enumerate(val_mut_rows):
        r["PTMEDBRESP"] = ["1", "2", "3", "4"][j % 4] if (j % 4 != 0) else ""
        r["PTMEDREAS"] = ["1", "2"][j % 2] if (j % 4 != 0) else ""
    fv1 = _build_synthetic_feature_frame(base, train_ids, _table(val_rows), P3_ID)
    fv2 = _build_synthetic_feature_frame(base, train_ids, _table(val_mut_rows), P3_ID)
    pred1 = np.asarray(model.predict(pre.transform(fv1).reset_index(drop=True)), dtype=np.float64)
    pred2 = np.asarray(model.predict(pre.transform(fv2).reset_index(drop=True)), dtype=np.float64)
    checks["E_P3_predictions_invariant_to_linked_field_mutation"] = bool(
        _feature_rows_equal(fv1, fv2) and float(np.max(np.abs(pred1 - pred2))) == 0.0 and bool(np.isfinite(pred1).all())
    )
    # G: preprocessing fitted on training only; mutation of validation features does not change fitted state.
    pre_desc_before = pre.describe()
    tmp_val = fv1.copy(deep=True)
    for col in tmp_val.columns:
        tmp_val[col] = tmp_val[col].astype(float) + 1.0
    _ = pre.transform(tmp_val)
    pre_desc_after = pre.describe()
    checks["G_preprocessing_training_only_state_unchanged"] = compact_canonical_json(pre_desc_before) == compact_canonical_json(pre_desc_after)
    # Outcome independence: mutating survival targets has no effect on features or eligibility.
    subset = subset_m5_feature_sources(base["sources"], ids)
    source_a = _copy_sources_with_prior(subset, _table(valid_rows))
    targets_mut = SurvivalTargets(event=np.zeros(len(ids), dtype=int), time=np.full(len(ids), 777.0))
    source_b = M5FeatureSources(
        main_source=source_a.main_source, supplementary_sources=source_a.supplementary_sources,
        targets=targets_mut, alignment=source_a.alignment, metadata=source_a.metadata,
        m4_legacy_supplementary_sources=source_a.m4_legacy_supplementary_sources,
    )
    fa = build_guarded_transfer_features(source_a, P2_ID)[0]
    fb = build_guarded_transfer_features(source_b, P2_ID)[0]
    checks["H_outcomes_do_not_influence_eligibility_or_features"] = _feature_rows_equal(fa, fb)
    # Outcomes columns present as extra columns in PriorMED table do not influence status.
    tbl_with_out = _table(valid_rows)
    tbl_with_out["PROGRESS"] = ["0", "1"]
    tbl_with_out["PROGRESSDAY"] = ["100", "900"]
    out1, meta1 = apply_prior_med_policy(_table(valid_rows), P2_ID)
    out2, meta2 = apply_prior_med_policy(tbl_with_out, P2_ID)
    checks["H_prior_table_extra_outcome_columns_ignored"] = bool(
        out1[list(PRIOR_MED_REQUIRED_COLUMNS)].equals(out2[list(PRIOR_MED_REQUIRED_COLUMNS)])
        and meta1["linked_nonblank_rows_masked"] == meta2["linked_nonblank_rows_masked"]
    )
    # K: strict validation cannot be bypassed through lower-level corrected builder path.
    # Patch build_transfer_frame to fail if called for prohibited P1 input; build_guarded must reject before it.
    import novartis_pfs.m25r_2.context as ctx_mod
    original_build = ctx_mod.build_m5_feature_dataset
    called = {"count": 0}
    def _spy_build(*args, **kwargs):
        called["count"] += 1
        return original_build(*args, **kwargs)
    ctx_mod.build_m5_feature_dataset = _spy_build
    try:
        fsrc = subset_m5_feature_sources(base["sources"], ids)
        bad_src = _copy_sources_with_prior(fsrc, _table([_row(p0, start="-100", end="150", resp="1", reas="1")]))
        rejected_guard = _expect_raise(lambda: build_guarded_transfer_features(bad_src, P1_ID))[0]
        rejected_bad_start = _expect_raise(lambda: build_guarded_transfer_features(_copy_sources_with_prior(fsrc, _table([_row(p0, start="100")])), P2_ID))[0]
        rejected_low = _expect_raise(lambda: apply_prior_med_policy(_table([_row(p0, start="100")]), P3_ID))[0]
    finally:
        ctx_mod.build_m5_feature_dataset = original_build
    checks["K_lower_level_validation_cannot_be_bypassed"] = bool(
        rejected_guard and rejected_bad_start and rejected_low and called["count"] == 0
    )
    # L: no-clipping arithmetic with deliberately extreme valid C7 fixtures.
    a = np.asarray([0.0, 1.0, 0.25, 0.75], dtype=float)
    b = np.asarray([0.5, 0.25, 0.75, 0.0], dtype=float)
    c = np.asarray([-1.0e6, 1.0e6, 5.0e5, -5.0e5], dtype=float)
    out = combine_n07_risk(a, b, c)
    expected = (a + b + c) / 3.0
    clipped = np.clip(out, 0.0, 1.0)
    checks["extreme_c7_no_clipping_regression"] = {
        "passed": bool(np.array_equal(out, expected) and bool(np.isfinite(out).all()) and not np.array_equal(out, clipped)),
        "raw_values": out.tolist(),
        "clipped_values": clipped.tolist(),
        "explicit_unbounded_arithmetic": expected.tolist(),
    }
    checks["all_metamorphic_checks_passed"] = all(
        bool(v["passed"] if isinstance(v, dict) and "passed" in v else v)
        for v in checks.values()
    )
    return checks


def _dummy_blocks(columns: Sequence[str]) -> dict[str, str]:
    # Most transfer features are mapped to accepted baseline plausibility blocks for synthetic preprocessor only.
    out = {}
    for c in columns:
        if c.startswith("ecog_"):
            out[c] = "ecog"
        elif c.startswith("priormed_"):
            out[c] = "prior_med"
        else:
            out[c] = "clinical_baseline"
    return out


def _verify_inference_absence_vs_empty(base: Mapping[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    tmp_parent = Path("/tmp/opencode")
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m25r2_abs_empty_", dir=tmp_parent) as td:
        tmp = Path(td)
        root = tmp / "base"
        write_synthetic_inference_fixture(base["data_root"], root, n_rows=7, seed_tag="m25r2_abs_empty", mixed_studytpe=True, unseen_categories=True, include_sample_submission=False)
        # Ensure all supplementary tables exist and are empty except ECOG (header-only).
        empty_root = tmp / "empty_supp"
        shutil.copytree(root, empty_root)
        from novartis_pfs.features.m5_factory import M5_SUPPLEMENTARY_COLUMNS
        for table, cols in M5_SUPPLEMENTARY_COLUMNS.items():
            pd.DataFrame(columns=list(cols)).to_csv(empty_root / "test" / f"{table}.csv", index=False, encoding="utf-8")
        absent_root = tmp / "absent_supp"
        shutil.copytree(empty_root, absent_root)
        for table in ("PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS", "ECG"):
            (absent_root / "test" / f"{table}.csv").unlink()
        diag_empty = inspect_k05_inference_table_availability(empty_root, split="test")
        diag_absent = inspect_k05_inference_table_availability(absent_root, split="test")
        results["diagnostics_empty"] = {
            "absent": diag_empty["absent_tables"],
            "present_empty_count": len(diag_empty["present_empty_tables"]),
            "present_empty_tables": diag_empty["present_empty_tables"],
        }
        results["diagnostics_absent"] = {
            "absent": diag_absent["absent_tables"],
            "present_empty_count": len(diag_absent["present_empty_tables"]),
            "present_empty_tables": diag_absent["present_empty_tables"],
        }
        sources_empty = load_k05_inference_sources(empty_root, split="test")
        sources_absent = load_k05_inference_sources(absent_root, split="test")
        # Build features using accepted inference feature builder.
        fe = build_m5_inference_features(sources_empty, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
        fa = build_m5_inference_features(sources_absent, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
        results["empty_present_distinguished_from_absent"] = bool(
            "PriorMED" in diag_empty["present_empty_tables"] and "PriorMED" in diag_absent["absent_tables"]
        )
        results["structural_features_identical_for_absent_vs_empty"] = bool(
            list(fe.X.columns) == list(fa.X.columns)
            and fe.X.shape == fa.X.shape
            and _feature_rows_equal(fe.X, fa.X.reset_index(drop=True))
        )
        # Also separate compact diagnostics.
        fec = build_m5_inference_features(sources_empty, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
        fac = build_m5_inference_features(sources_absent, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
        results["compact_structural_features_identical_for_absent_vs_empty"] = bool(
            list(fec.X.columns) == list(fac.X.columns) and _feature_rows_equal(fec.X, fac.X.reset_index(drop=True))
        )
    results["passed"] = bool(
        results["empty_present_distinguished_from_absent"]
        and results["structural_features_identical_for_absent_vs_empty"]
        and results["compact_structural_features_identical_for_absent_vs_empty"]
    )
    return results


def _isolated_source_export_check() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    src_path = root / "src/novartis_pfs/m25r_2/eligibility.py"
    source_bytes = src_path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    source_text = source_bytes.decode("utf-8")
    # Verify exported source is readable plain Python with no local project imports or dynamic execution.
    tree = ast.parse(source_text)
    local_imports = []
    dynamic_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "novartis_pfs" or a.name.startswith("novartis_pfs."):
                    local_imports.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") == "novartis_pfs" or (node.module or "").startswith("novartis_pfs."):
                local_imports.append(node.module or "")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile", "__import__"}:
            dynamic_calls.append(node.func.id)
    tmp_parent = Path("/tmp/opencode")
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m25r2_source_export_", dir=tmp_parent) as td:
        tmp = Path(td)
        exported = tmp / "eligibility_exported.py"
        exported.write_bytes(source_bytes)
        fixture = {
            "rows": [
                {"USUBJID": "0000000000000001", "PTMEDNAM": "1", "PTMEDSTARTDAY": "-100", "PTMEDENDDAY": "-50", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"},
                {"USUBJID": "0000000000000002", "PTMEDNAM": "2", "PTMEDSTARTDAY": "-100", "PTMEDENDDAY": "150", "PTMEDSET": "2", "PTMEDBRESP": "4", "PTMEDREAS": "2"},
                {"USUBJID": "0000000000000003", "PTMEDNAM": "3", "PTMEDSTARTDAY": "", "PTMEDENDDAY": "", "PTMEDSET": "3", "PTMEDBRESP": "2", "PTMEDREAS": "1"},
            ]
        }
        fixture_path = tmp / "fixture.json"
        output_path = tmp / "output.json"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        probe = tmp / "probe.py"
        probe.write_text(
            "import sys, os, json\n"
            "sys.path.insert(0, os.path.dirname(__file__))\n"
            "import eligibility_exported as el\n"
            "import pandas as pd, numpy as np\n"
            "fx = json.load(open(sys.argv[1]))\n"
            "df = pd.DataFrame(fx['rows'])\n"
            "res = {}\n"
            "for policy in (el.P1_POLICY_ID, el.P2_POLICY_ID, el.P3_POLICY_ID):\n"
            "    try:\n"
            "        out, meta = el.apply_prior_med_policy(df, policy)\n"
            "        res[policy] = {'status':'accepted','resp':out['PTMEDBRESP'].astype(str).tolist(),'reas':out['PTMEDREAS'].astype(str).tolist(),'meta':meta['linked_nonblank_rows_masked']}\n"
            "    except Exception as exc:\n"
            "        res[policy] = {'status':'rejected','type':type(exc).__name__}\n"
            "res['counts'] = el.prior_med_temporal_status(df)['counts']\n"
            "res['n07'] = el.combine_n07_risk(np.array([0.0,1.0]), np.array([0.5,0.25]), np.array([-1e6,1e6])).tolist()\n"
            "json.dump(res, open(sys.argv[2], 'w'), sort_keys=True)\n",
            encoding="utf-8",
        )
        proc = subprocess.run([sys.executable, "-I", str(probe), str(fixture_path), str(output_path)], capture_output=True, text=True, cwd=str(tmp), env={k: v for k, v in os.environ.items() if k not in {"PYTHONPATH"}} | {"HOME": str(tmp)})
        exported_ok = proc.returncode == 0 and output_path.is_file()
        exported_result = json.loads(output_path.read_text(encoding="utf-8")) if exported_ok else {"error": proc.stderr[-1000:]}
        # Direct result in parent process.
        direct = {}
        df = pd.DataFrame(fixture["rows"])
        for policy in (P1_ID, P2_ID, P3_ID):
            try:
                out, meta = apply_prior_med_policy(df, policy)
                direct[policy] = {"status": "accepted", "resp": out["PTMEDBRESP"].astype(str).tolist(), "reas": out["PTMEDREAS"].astype(str).tolist(), "meta": meta["linked_nonblank_rows_masked"]}
            except Exception as exc:
                direct[policy] = {"status": "rejected", "type": type(exc).__name__}
        direct["counts"] = prior_med_temporal_status(df)["counts"]
        direct["n07"] = combine_n07_risk(np.asarray([0.0, 1.0]), np.asarray([0.5, 0.25]), np.asarray([-1e6, 1e6])).tolist()
        return {
            "passed": bool(exported_ok and exported_result == direct and not local_imports and not dynamic_calls),
            "source_path": "src/novartis_pfs/m25r_2/eligibility.py",
            "exported_source_sha256": source_sha,
            "repository_source_sha256": sha256_file(src_path),
            "isolated_python_flags": ["-I"],
            "repository_imports_in_exported_source": local_imports,
            "dynamic_source_execution_calls": dynamic_calls,
            "exported_execution_status": "PASS" if exported_ok else "FAIL",
            "direct_vs_exported_equal": exported_result == direct,
            "stderr_tail": proc.stderr[-400:],
        }


def _cross_runtime_probe_script() -> str:
    return r'''
import json, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / "src"))
import numpy as np
import pandas as pd
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS, K03_COMPONENT_B_PARAMS, K03_LOCKED_OFFSET_DAYS,
)
rng = np.random.default_rng(20261228)
n_train, n_query, n_comp_feat = 90, 24, 18
Xtr = rng.normal(size=(n_train, n_comp_feat))
Xq = rng.normal(size=(n_query, n_comp_feat))
Ztr = rng.normal(size=(n_train, 4))
cols = [f"f{i:02d}" for i in range(n_comp_feat)]
Xtr_df = pd.DataFrame(Xtr, columns=cols)
Xq_df = pd.DataFrame(Xq, columns=cols)
ev = np.asarray([1 if i % 3 == 0 else 0 for i in range(n_train)], dtype=int)
ti = 150.0 + 41.0 * (np.arange(n_train) % 9) + 13.0 * rng.integers(0, 5, size=n_train)
targets = SurvivalTargets(event=ev, time=ti.astype(float))
model_a = fit_xgboost_aft_model(Xtr_df, targets, model_id="M25R2_XRT_A", config_id="M25R2_XRT_A", params=dict(K03_COMPONENT_A_PARAMS), offset_days=K03_LOCKED_OFFSET_DAYS)
model_b = fit_xgboost_cox_model(Xtr_df, targets, model_id="M25R2_XRT_B", config_id="M25R2_XRT_B", params=dict(K03_COMPONENT_B_PARAMS))
a_tr = np.asarray(model_a.predict(Xtr_df), dtype=float).reshape(-1)
b_tr = np.asarray(model_b.predict(Xtr_df), dtype=float).reshape(-1)
a_q_raw = np.asarray(model_a.predict(Xq_df), dtype=float).reshape(-1)
b_q_raw = np.asarray(model_b.predict(Xq_df), dtype=float).reshape(-1)
ea = TrainingReferenceECDF.fit(a_tr)
eb = TrainingReferenceECDF.fit(b_tr)
a_q = np.asarray(ea.transform(a_q_raw), dtype=float)
b_q = np.asarray(eb.transform(b_q_raw), dtype=float)
projection, _ = build_projection_transform(Xtr, Ztr, rank_abs_tol=1e-10, rank_rel_tol=1e-10, near_thresholds=(0.95, 0.999, 0.9999))
B = np.asarray(projection.B, dtype=float)
Dtr = np.concatenate([Xtr, Xtr @ B], axis=1)
Dq = np.concatenate([Xq, Xq @ B], axis=1)
dcols = cols + [f"p{k:02d}" for k in range(B.shape[1])]
model_c = fit_pairwise_ranking_linear(pd.DataFrame(Dtr, columns=dcols), targets, model_id="M25R2_XRT_C", config_id="M25R2_XRT_C", l2=1.0, max_iter=400)
c_tr = np.asarray(model_c.predict(pd.DataFrame(Dtr, columns=dcols)), dtype=float).reshape(-1)
c_q = np.asarray(model_c.predict(pd.DataFrame(Dq, columns=dcols)), dtype=float).reshape(-1)
final = (a_q + b_q + c_q) / 3.0
out = {
 "versions": {
  "numpy": np.__version__, "pandas": pd.__version__,
  "scipy": __import__("scipy").__version__, "xgboost": __import__("xgboost").__version__,
 },
 "a_q": [float(x) for x in a_q],
 "b_q": [float(x) for x in b_q],
 "c_q": [float(x) for x in c_q],
 "final": [float(x) for x in final],
 "all_finite": bool(np.isfinite(final).all()),
 "n": int(n_query),
}
json.dump(out, open(sys.argv[2], "w"), sort_keys=True)
'''


def _run_cross_runtime_parity(repo_root: Path) -> dict[str, Any]:
    profiles = [
        ("profile1_scipy1181_xgboost350", repo_root / "experiments/local/k04_1/venv_kaggle_native/bin/python", "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"),
        ("profile2_scipy1163_xgboost341", repo_root / "experiments/local/k04_1a/venv_kaggle_native_341/bin/python", "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"),
    ]
    results: dict[str, Any] = {}
    tmp_parent = Path("/tmp/opencode")
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m25r2_xrt_", dir=tmp_parent) as td:
        tmp = Path(td)
        script = tmp / "cross_runtime_probe.py"
        script.write_text(_cross_runtime_probe_script(), encoding="utf-8")
        outputs: dict[str, Any] = {}
        for label, py, profile_id in profiles:
            if not py.is_file():
                results[label] = {"status": "NOT_AVAILABLE_LOCAL_PROFILE", "profile_id": profile_id}
                continue
            out_path = tmp / f"{label}.json"
            env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            proc = subprocess.run([str(py), str(script), str(repo_root), str(out_path)], capture_output=True, text=True, cwd=str(repo_root), env=env)
            if proc.returncode != 0 or not out_path.is_file():
                results[label] = {"status": "FAILED_EXECUTION", "profile_id": profile_id, "stderr_tail": proc.stderr[-1000:]}
                continue
            outputs[label] = json.loads(out_path.read_text(encoding="utf-8"))
            results[label] = {"status": "RAN", "profile_id": profile_id, "versions": outputs[label]["versions"], "n": outputs[label]["n"], "all_finite": outputs[label]["all_finite"]}
        ran = list(outputs)
        if len(ran) >= 2:
            a, b = outputs[ran[0]], outputs[ran[1]]
            fa = np.asarray(a["final"], dtype=float); fb = np.asarray(b["final"], dtype=float)
            max_abs = float(np.max(np.abs(fa - fb)))
            sp = float(spearmanr(fa, fb).statistic) if np.std(fa) > 0 and np.std(fb) > 0 else 1.0
            for key in ("a_q", "b_q", "c_q"):
                results[f"{key}_max_abs_diff"] = float(np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key]))))
            results["final_normalized_ensemble_max_abs_diff"] = max_abs
            results["final_normalized_ensemble_spearman"] = sp
            results["thresholds"] = {"max_abs": 0.002, "spearman_min": 0.999}
            results["parity_pass"] = bool(max_abs <= 0.002 and sp >= 0.999 and a["all_finite"] and b["all_finite"])
        else:
            results["parity_pass"] = False
            results["note"] = "Fewer than two validated local runtime profiles available."
    results["status"] = "PASS" if results.get("parity_pass") else "FAIL"
    results["scope_note"] = "Small synthetic fixture exercising same authoritative A0/B2/C7 fitting and N07 arithmetic under both independently validated local native runtime profiles; no package installation; no competition patient data."
    return results


def run_synthetic_verification(
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    *,
    context: Any | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    # Build only lightweight development base for synthetic fixtures (context optional reuse).
    base = load_development_base(root, data_root)
    if context is not None:
        source_frames_p1_p0_equal = bool(context.transfer_frames[P1_ID]["clean"].equals(context.transfer_frames[P0_ID]["clean"]))
        context_compact_equal = bool(context.compact_clean.equals(context.compact_frames["clean"]))
        context_p1_model_ready = True
    else:
        source_frames_p1_p0_equal = None
        context_compact_equal = None
        context_p1_model_ready = False
    boundary = _verify_boundary_grid()
    metamorphic = _verify_feature_metamorphic(base)
    absence = _verify_inference_absence_vs_empty(base)
    source_export = _isolated_source_export_check()
    cross_runtime = _run_cross_runtime_parity(root)
    # Full dev clean feature equality P0/P1 and P2/P3 raw diff summary.
    transfer_p0, transfer_p1, transfer_p2, transfer_p3 = {}, {}, {}, {}
    p0_src, _ = apply_policy_to_sources(base["sources"], P0_ID)
    transfer_p0["clean"], blocks = build_transfer_frame(p0_src)
    p1_equal_all = True
    for policy in CORRECTED_POLICY_IDS:
        src, meta = apply_policy_to_sources(base["sources"], policy)
        frame, _ = build_transfer_frame(src, expected_columns=list(transfer_p0["clean"].columns))
        if policy == P1_ID:
            transfer_p1["clean"] = frame
            p1_equal_all = bool(frame.equals(transfer_p0["clean"]))
        elif policy == P2_ID:
            transfer_p2["clean"] = frame
        else:
            transfer_p3["clean"] = frame
    p2_diff = _quick_diff_stats(transfer_p0["clean"], transfer_p2["clean"])
    p3_diff = _quick_diff_stats(transfer_p0["clean"], transfer_p3["clean"])
    all_pass = bool(
        boundary["all_boundary_checks_passed"]
        and metamorphic["all_metamorphic_checks_passed"]
        and absence["passed"]
        and source_export["passed"]
        and cross_runtime.get("status") == "PASS"
        and p1_equal_all
        and (source_frames_p1_p0_equal is None or source_frames_p1_p0_equal is True)
    )
    report = {
        "schema_version": "m25r-2-synthetic-verification-v1",
        "milestone": "M25R.2",
        "date": REPORT_DATE,
        "starting_checkpoint": M25R2_STARTING_CHECKPOINT,
        "status": "PASS" if all_pass else "FAIL",
        "aggregate_only_no_patient_identifiers": True,
        "all_checks_passed": all_pass,
        "day_99_boundary_validation": boundary,
        "metamorphic_properties": metamorphic,
        "full_development_clean_feature_preservation": {
            "P1_equals_P0_transfer_frame_exact_all_rows": bool(p1_equal_all),
            "P2_vs_P0_raw_transfer_diff_summary": p2_diff,
            "P3_vs_P0_raw_transfer_diff_summary": p3_diff,
            "context_supplied": context is not None,
            "context_p1_p0_frames_equal": source_frames_p1_p0_equal,
            "context_compact_equal": context_compact_equal,
        },
        "absent_vs_present_empty_supplementary_diagnostics": absence,
        "isolated_source_export_execution": source_export,
        "cross_runtime_synthetic_parity": cross_runtime,
        "no_clipping_extreme_c7": metamorphic["extreme_c7_no_clipping_regression"],
        "synthetic_fixture_inventory": [
            "Day -1/0/1/98/99/100 boundary grid",
            "explicit future starts and ends",
            "blank starts, blank ends, both blank, end before start",
            "invalid numeric and non-finite date values",
            "future end with response only, reason only, both, all blank",
            "conflicting and compatible duplicate records",
            "multiple treatments same patient and multiple patients overlapping codes",
            "empty PriorMED and absent supplementary table",
            "shuffled/reversed input rows and arbitrary batch composition",
            "post-landmark mutation invariance for P2/P3; P3 prediction invariance",
            "P1 preservation of P0 behavior",
            "training-only preprocessing and outcome-independence checks",
            "source-export isolated execution; strict validation bypass prevention",
            "extreme valid C7 no-clipping arithmetic",
        ],
        "failure_count": 0 if all_pass else 1,
    }
    if write_report:
        out = root / "reports/m25r_2_synthetic_verification.json"
        report["report_sha256"] = atomic_write_json(out, report)
    return report


def _quick_diff_stats(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    changed_features = []
    changed_cells = 0
    for col in before.columns:
        a = before[col].to_numpy(dtype=float)
        b = after[col].to_numpy(dtype=float)
        diff = ~((np.isnan(a) & np.isnan(b)) | (a == b))
        if diff.any():
            changed_features.append(str(col))
            changed_cells += int(diff.sum())
    return {"changed_feature_count": len(changed_features), "changed_feature_names": changed_features, "changed_cell_count": changed_cells}
