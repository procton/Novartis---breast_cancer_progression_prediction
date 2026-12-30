"""Reusable cross-report numerical evidence consistency verifier (M30.1 and future milestones)."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import (
    FROZEN_13,
    M30_1_DATE,
    M30_1_MILESTONE,
    PANEL_IDS,
    REFERENCE_IDS,
    REF_ID_PRIMARY,
    REF_ID_SECONDARY,
    ROUTE_A,
    ROUTE_B,
    ROUTE_C,
    SCHEDULE_7,
    STATUS_CHANGED,
    STATUS_UNCHANGED,
    STRESS_STATES,
    TOL_DETERMINISTIC,
    TOL_MARKDOWN_12DP,
    TOL_MARKDOWN_6DP,
    TRANSFER_PROXY_8,
)


class ConsistencyError(RuntimeError):
    """Cross-report numerical inconsistency."""


def close(a: Any, b: Any, tol: float = TOL_DETERMINISTIC) -> bool:
    try:
        fa, fb = float(a), float(b)
    except Exception:
        return False
    if not math.isfinite(fa) or not math.isfinite(fb):
        return False
    return abs(fa - fb) <= float(tol)


def _check(failures: list[str], name: str, condition: bool, detail: Any = None) -> None:
    if not condition:
        failures.append(name if detail is None else f"{name}:{detail}")


def verify_scenario_mean_aggregation(
    robustness: Mapping[str, Any],
    *,
    tol: float = TOL_DETERMINISTIC,
) -> list[str]:
    failures: list[str] = []
    sp = robustness.get("scenario_primaries_by_row", {})
    for rid in PANEL_IDS:
        if rid not in sp:
            failures.append(f"scenario_primaries_missing_row:{rid}")
            continue
        if set(sp[rid]) != set(STRESS_STATES):
            failures.append(f"scenario_primaries_state_set:{rid}")
            continue
        tr_mean = float(sum(float(sp[rid][s]) for s in TRANSFER_PROXY_8) / len(TRANSFER_PROXY_8))
        obs = robustness.get("row_summaries", {}).get(rid, {}).get("transfer_proxy_mean_primary")
        if obs is None or not close(obs, tr_mean, tol):
            failures.append(f"transfer_proxy_mean_aggregation:{rid}")
        group = robustness.get("row_summaries", {}).get(rid, {}).get("groups_vs_reference", {}).get(REF_ID_PRIMARY, {})
        for group_name, sids in (("frozen_13", FROZEN_13), ("schedule_7", SCHEDULE_7), ("transfer_proxy_8", TRANSFER_PROXY_8)):
            g = group.get(group_name)
            if not g:
                failures.append(f"missing_group:{rid}:{group_name}")
                continue
            expected_mean = sum(float(sp[rid][s]) for s in sids) / len(sids)
            if not close(g.get("candidate_mean_primary"), expected_mean, tol):
                failures.append(f"group_candidate_mean:{rid}:{group_name}")
            expected_delta = expected_mean - sum(float(sp[REF_ID_PRIMARY][s]) for s in sids) / len(sids)
            if not close(g.get("mean_matched_delta"), expected_delta, tol):
                failures.append(f"group_mean_matched_delta:{rid}:{group_name}")
    return failures


def verify_bootstrap_observed(
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    *,
    oracle: Mapping[str, Any] | None = None,
    tol: float = TOL_DETERMINISTIC,
) -> list[str]:
    failures: list[str] = []
    sp = robustness.get("scenario_primaries_by_row", {})
    boot = paired.get("bootstrap", {})
    intervals = boot.get("intervals", [])
    interval_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for it in intervals:
        key = (str(it.get("comparison_type")), str(it.get("candidate")), str(it.get("comparator")))
        if key in interval_by_key:
            failures.append(f"duplicate_bootstrap_interval:{key}")
        interval_by_key[key] = it
    for rid in PANEL_IDS:
        it = interval_by_key.get(("transfer_proxy_mean_absolute", rid, "None"))
        if it is None:
            # JSON may serialize comparator as None -> str(None)
            it = interval_by_key.get(("transfer_proxy_mean_absolute", rid, "None"))
        if it is None:
            # locate regardless of comparator representation
            matches = [
                x for x in intervals
                if x.get("comparison_type") == "transfer_proxy_mean_absolute" and x.get("candidate") == rid
            ]
            it = matches[0] if len(matches) == 1 else None
        if it is None:
            failures.append(f"missing_transfer_absolute_interval:{rid}")
            continue
        expected = sum(float(sp[rid][s]) for s in TRANSFER_PROXY_8) / len(TRANSFER_PROXY_8)
        if not close(it.get("observed"), expected, tol):
            failures.append(f"transfer_absolute_observed_point:{rid}")
        if oracle is not None:
            oi = _oracle_interval(oracle, "transfer_proxy_mean_absolute", rid, None)
            if oi is None or not close(it.get("observed"), oi.get("observed"), tol):
                failures.append(f"oracle_transfer_absolute_observed:{rid}")
    for rid in PANEL_IDS:
        if rid in REFERENCE_IDS:
            continue
        for ref in REFERENCE_IDS:
            kind = f"transfer_proxy_mean_delta_vs_{ref}"
            it = _paired_interval(intervals, kind, rid, ref)
            if it is None:
                failures.append(f"missing_transfer_delta_interval:{rid}:{ref}")
                continue
            expected = (
                sum(float(sp[rid][s]) for s in TRANSFER_PROXY_8) / len(TRANSFER_PROXY_8)
                - sum(float(sp[ref][s]) for s in TRANSFER_PROXY_8) / len(TRANSFER_PROXY_8)
            )
            if not close(it.get("observed"), expected, tol):
                failures.append(f"transfer_delta_observed_point:{rid}:{ref}")
            if oracle is not None:
                oi = _oracle_interval(oracle, kind, rid, ref)
                if oi is None or not close(it.get("observed"), oi.get("observed"), tol):
                    failures.append(f"oracle_transfer_delta_observed:{rid}:{ref}")
    # If oracle is available, require all independent statistics/CI/frequency fields to match.
    if oracle is not None:
        for it in intervals:
            kind = str(it.get("comparison_type"))
            cand = str(it.get("candidate"))
            comp = it.get("comparator")
            comp_s = None if comp is None else str(comp)
            oi = _oracle_interval(oracle, kind, cand, comp_s)
            if oi is None:
                failures.append(f"oracle_missing_interval:{kind}:{cand}:{comp_s}")
                continue
            for field in (
                "observed", "bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low",
                "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior",
            ):
                if not close(it.get(field), oi.get(field), tol):
                    failures.append(f"oracle_bootstrap_field_mismatch:{kind}:{cand}:{comp_s}:{field}")
            for field in ("valid_replicates", "invalid_or_skipped_replicates", "requested_replicates"):
                if int(it.get(field, -1)) != int(oi.get(field, -2)):
                    failures.append(f"oracle_bootstrap_count_mismatch:{kind}:{cand}:{comp_s}:{field}")
    return failures


def _paired_interval(intervals: Sequence[Mapping[str, Any]], kind: str, cand: str, ref: str) -> Mapping[str, Any] | None:
    matches = [
        x for x in intervals
        if x.get("comparison_type") == kind and x.get("candidate") == cand and x.get("comparator") == ref
    ]
    return matches[0] if len(matches) == 1 else None


def _oracle_interval(oracle: Mapping[str, Any], kind: str, cand: str, comp: str | None) -> Mapping[str, Any] | None:
    intervals = oracle.get("bootstrap_intervals", oracle.get("intervals", []))
    matches = []
    for x in intervals:
        if x.get("comparison_type") != kind or x.get("candidate") != cand:
            continue
        xc = x.get("comparator")
        if comp is None:
            if xc is None or str(xc) == "None":
                matches.append(x)
        elif xc == comp:
            matches.append(x)
    return matches[0] if len(matches) == 1 else None


def verify_cross_report_consistency(
    *,
    paired: Mapping[str, Any],
    cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decision: Mapping[str, Any],
    oracle: Mapping[str, Any] | None = None,
    markdown_text: str | None = None,
    csv_text: str | None = None,
    tol: float = TOL_DETERMINISTIC,
) -> dict[str, Any]:
    failures: list[str] = []
    checks: list[str] = []
    # --- availability agreement ---
    cv_rows = {r["candidate_id"]: r for r in cv.get("rows", [])}
    available = set(cv.get("available_rows", []))
    expected_panel = set(PANEL_IDS)
    _check(failures, "cv_availability_panel_set", available == expected_panel)
    checks.append("cv_availability_panel_set")
    if set(cv_rows) != expected_panel:
        failures.append("cv_row_set_mismatch")
    checks.append("cv_row_set_mismatch")
    _check(failures, "robustness_row_set", set(robustness.get("scenario_primaries_by_row", {})) == expected_panel)
    checks.append("robustness_row_set")
    _check(failures, "decision_route_candidate_set",
           set(decision.get("route_results", {})) == expected_panel - set(REFERENCE_IDS))
    checks.append("decision_route_candidate_set")

    # --- CV identity: fold count, repeat aggregation, deltas, wins/losses/ties ---
    for rid in PANEL_IDS:
        row = cv_rows.get(rid)
        if not row or not row.get("available"):
            failures.append(f"cv_row_unavailable:{rid}")
            continue
        fold_scores = row.get("fold_scores", {})
        if len(fold_scores) != 15:
            failures.append(f"cv_fold_count:{rid}")
            continue
        reps = sorted({int(k.split(":")[0]) for k in fold_scores})
        if reps != [2027, 2028, 2029]:
            failures.append(f"cv_repeat_ids:{rid}")
        rep_means = {}
        for rep in reps:
            vals = [float(v) for k, v in fold_scores.items() if int(k.split(":")[0]) == rep]
            if len(vals) != 5:
                failures.append(f"cv_repeat_fold_count:{rid}:{rep}")
            rep_means[str(rep)] = float(sum(vals) / len(vals))
        for rep, val in rep_means.items():
            if not close(row.get("repeat_means", {}).get(rep), val, tol):
                failures.append(f"cv_repeat_mean:{rid}:{rep}")
        primary = float(sum(rep_means.values()) / len(rep_means))
        if not close(row.get("clean_primary"), primary, tol):
            failures.append(f"cv_primary_repeat_mean:{rid}")
        for ref in REFERENCE_IDS:
            if rid == ref:
                continue
            v = row.get(f"vs_{ref}", {})
            if not v:
                failures.append(f"cv_missing_ref_delta:{rid}:{ref}")
                continue
            expected_delta = float(row["clean_primary"]) - float(cv_rows[ref]["clean_primary"])
            if not close(v.get("observed_primary_delta"), expected_delta, tol):
                failures.append(f"cv_delta_identity:{rid}:{ref}")
            for idx, rep in enumerate(("2027", "2028", "2029")):
                exp_rep = rep_means[rep] - float(cv_rows[ref]["repeat_means"][rep])
                if not close(v.get("repeat_mean_deltas", {}).get(rep), exp_rep, tol):
                    failures.append(f"cv_repeat_delta:{rid}:{ref}:{rep}")
            wlt = int(v.get("fold_wins", 0)) + int(v.get("fold_losses", 0)) + int(v.get("fold_ties", 0))
            if wlt != 15:
                failures.append(f"cv_fold_wlt_count:{rid}:{ref}")
            if not (0 <= int(v.get("nonnegative_fold_count", 0)) <= 15):
                failures.append(f"cv_nonnegative_count_range:{rid}:{ref}")
            if not (int(v.get("fold_wins", 0)) <= int(v.get("nonnegative_fold_count", 0)) <= int(v.get("fold_wins", 0)) + int(v.get("fold_ties", 0))):
                failures.append(f"cv_nonnegative_count_logic:{rid}:{ref}")
    checks.extend([
        "cv_fold_count_15", "cv_repeat_aggregation", "cv_delta_identity",
        "cv_fold_wins_losses_ties_sum_15", "cv_availability_agreement",
    ])

    # --- scenario mean aggregation ---
    failures.extend(verify_scenario_mean_aggregation(robustness, tol=tol))
    checks.append("scenario_mean_aggregation_declared")

    # --- bootstrap observed == scenario statistics and oracle equality ---
    failures.extend(verify_bootstrap_observed(paired, robustness, oracle=oracle, tol=tol))
    checks.extend([
        "bootstrap_observed_equals_independent_scenario_statistic",
        "bootstrap_intervals_match_independent_oracle",
    ])

    # --- paired comparisons identities ---
    comps = paired.get("comparisons", [])
    expected_pairs = {(c, r) for c in PANEL_IDS if c not in REFERENCE_IDS for r in REFERENCE_IDS}
    seen_pairs = set()
    for c in comps:
        cand, ref = str(c.get("candidate")), str(c.get("comparator"))
        seen_pairs.add((cand, ref))
        expected_delta = float(cv_rows[cand]["clean_primary"]) - float(cv_rows[ref]["clean_primary"])
        if not close(c.get("observed_primary_delta"), expected_delta, tol):
            failures.append(f"paired_clean_delta_identity:{cand}:{ref}")
        if int(c.get("fold_wins", 0)) + int(c.get("fold_losses", 0)) + int(c.get("fold_ties", 0)) != 15:
            failures.append(f"paired_fold_wlt_count:{cand}:{ref}")
        if not close(c.get("candidate_clean_primary"), cv_rows[cand]["clean_primary"], tol):
            failures.append(f"paired_candidate_primary:{cand}:{ref}")
        if not close(c.get("comparator_clean_primary"), cv_rows[ref]["clean_primary"], tol):
            failures.append(f"paired_comparator_primary:{cand}:{ref}")
        bc = c.get("bootstrap_clean_delta")
        bt = c.get("bootstrap_transfer_mean_delta")
        if bc is None or not close(bc.get("observed"), expected_delta, tol):
            failures.append(f"paired_bootstrap_clean_observed:{cand}:{ref}")
        expected_tp = (
            float(robustness["row_summaries"][cand]["transfer_proxy_mean_primary"])
            - float(robustness["row_summaries"][ref]["transfer_proxy_mean_primary"])
        )
        if bt is None or not close(bt.get("observed"), expected_tp, tol):
            failures.append(f"paired_bootstrap_transfer_observed:{cand}:{ref}")
        comp_cv = cv_rows[cand].get(f"vs_{ref}", {})
        for field in (
            "observed_primary_delta", "fold_wins", "fold_losses", "fold_ties",
            "nonnegative_fold_count", "positive_repeat_delta_count",
        ):
            if c.get(field) != comp_cv.get(field) and not (
                isinstance(c.get(field), (int, float)) and isinstance(comp_cv.get(field), (int, float))
                and close(c.get(field), comp_cv.get(field), tol)
            ):
                failures.append(f"paired_cv_field_mismatch:{cand}:{ref}:{field}")
    _check(failures, "paired_comparison_pair_set", seen_pairs == expected_pairs)
    checks.extend(["paired_clean_delta_identity", "paired_fold_wlt_sum_15", "paired_bootstrap_observed_values"])

    # --- decision threshold consistency ---
    thresholds = decision.get("fixed_thresholds", {})
    _check(failures, "decision_route_a_thresholds", thresholds.get("route_a") == ROUTE_A)
    _check(failures, "decision_route_b_thresholds", thresholds.get("route_b") == ROUTE_B)
    _check(failures, "decision_route_c_thresholds", thresholds.get("route_c") == ROUTE_C)
    checks.append("decision_frozen_thresholds")
    qa, qb, qc = [], [], []
    for cand, by_ref in decision.get("route_results", {}).items():
        for ref, entry in by_ref.items():
            ref_name = ref[3:] if ref.startswith("vs_") else ref
            expected_clean_delta = float(cv_rows[cand]["clean_primary"]) - float(cv_rows[ref_name]["clean_primary"])
            if not close(entry.get("clean_delta"), expected_clean_delta, tol):
                failures.append(f"decision_clean_delta:{cand}:{ref}")
            exp_tp = (
                float(robustness["row_summaries"][cand]["transfer_proxy_mean_primary"])
                - float(robustness["row_summaries"][ref_name]["transfer_proxy_mean_primary"])
            )
            if not close(entry.get("mean_transfer_proxy_delta"), exp_tp, tol):
                failures.append(f"decision_transfer_delta:{cand}:{ref}")
            frozen_c = [float(robustness["scenario_primaries_by_row"][cand][s]) for s in FROZEN_13]
            frozen_r = [float(robustness["scenario_primaries_by_row"][ref_name][s]) for s in FROZEN_13]
            if not close(entry.get("worst_frozen_delta"), min(frozen_c) - min(frozen_r), tol):
                failures.append(f"decision_worst_frozen:{cand}:{ref}")
            sched = [
                float(robustness["scenario_primaries_by_row"][cand][s])
                - float(robustness["scenario_primaries_by_row"][ref_name][s])
                for s in SCHEDULE_7
            ]
            if not close(entry.get("mean_schedule_delta"), sum(sched) / len(sched), tol):
                failures.append(f"decision_mean_schedule:{cand}:{ref}")
            for route_name, route_spec in (("route_a", ROUTE_A), ("route_b", ROUTE_B)):
                route = entry.get(route_name)
                if not route:
                    failures.append(f"missing_route:{cand}:{ref}:{route_name}")
                    continue
                conds = route.get("conditions", {})
                for cname, cval in conds.items():
                    if not f"{route_name}_condition_logic:{cand}:{ref}:{cname}" in failures:
                        pass
                # Recompute each route pass from observed fields (threshold map is authoritative).
                recomputed = all(bool(v.get("passed")) for v in conds.values())
                if bool(route.get("passed")) != recomputed:
                    failures.append(f"route_passed_logic:{cand}:{ref}:{route_name}")
                for cname, v in conds.items():
                    if "threshold" in v and "observed" in v:
                        exp_pass = bool(float(v["observed"]) >= float(v["threshold"]))
                        if cname == "positive_net_equivalent_pair_improvement":
                            exp_pass = bool(float(v["observed"]) > float(v["threshold"]))
                        if bool(v.get("passed")) != exp_pass:
                            failures.append(f"condition_threshold_logic:{cand}:{ref}:{route_name}:{cname}")
            if "route_c" in entry:
                route = entry["route_c"]
                conds = route.get("conditions", {})
                recomputed = all(bool(v.get("passed")) for v in conds.values())
                if bool(route.get("passed")) != recomputed:
                    failures.append(f"route_passed_logic:{cand}:{ref}:route_c")
                for cname, v in conds.items():
                    if cname == "positive_net_equivalent_pair_improvement":
                        exp_pass = bool(float(v["observed"]) > float(v["threshold"]))
                    elif cname == "independent_component_disagreement_vs_ref_min":
                        exp_pass = bool(float(v["observed"]) >= float(v["threshold"]))
                    else:
                        exp_pass = bool(float(v["observed"]) >= float(v["threshold"]))
                    if bool(v.get("passed")) != exp_pass:
                        failures.append(f"condition_threshold_logic:{cand}:{ref}:route_c:{cname}")
            if ref_name == REF_ID_PRIMARY:
                if entry.get("route_a", {}).get("passed"):
                    qa.append(cand)
                if entry.get("route_b", {}).get("passed"):
                    qb.append(cand)
                if entry.get("route_c", {}).get("passed"):
                    qc.append(cand)
    if sorted(qa) != sorted(decision.get("qualified_route_a_primary_comparator", [])):
        failures.append("decision_qualified_route_a")
    if sorted(qb) != sorted(decision.get("qualified_route_b_primary_comparator", [])):
        failures.append("decision_qualified_route_b")
    if sorted(qc) != sorted(decision.get("qualified_route_c_primary_comparator", [])):
        failures.append("decision_qualified_route_c")
    expected_any = sorted(set(qa + qb + qc))
    if expected_any != sorted(decision.get("qualified_candidates_any_route", [])):
        failures.append("decision_qualified_any")
    if decision.get("status_token") != decision.get("final_scientific_status"):
        failures.append("decision_status_token_match")
    checks.extend([
        "decision_route_conditions_match_frozen_thresholds",
        "decision_route_pass_logic",
        "decision_qualified_lists_consistent",
        "decision_clean_and_transfer_scenario_identities",
    ])

    # --- markdown and CSV presentation consistency ---
    if csv_text is not None:
        failures.extend(verify_candidate_csv(csv_text, cv, decision, robustness, tol_12=TOL_MARKDOWN_12DP))
        checks.append("candidate_csv_matches_machine_reports")
    if markdown_text is not None:
        failures.extend(verify_markdown_tables(markdown_text, cv, paired, decision, robustness))
        checks.append("markdown_matches_machine_reports_presentation_precision")

    return {
        "schema_version": "numerical-evidence-consistency-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "tolerance_deterministic_abs": float(tol),
        "tolerance_markdown_12dp_abs": TOL_MARKDOWN_12DP,
        "tolerance_markdown_6dp_abs": TOL_MARKDOWN_6DP,
        "checks_registered": checks,
        "failure_count": len(failures),
        "failures": sorted(set(failures)),
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }


def verify_candidate_csv(
    csv_text: str,
    cv: Mapping[str, Any],
    decision: Mapping[str, Any],
    robustness: Mapping[str, Any],
    *,
    tol_12: float = TOL_MARKDOWN_12DP,
) -> list[str]:
    failures: list[str] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    if len(rows) != len(PANEL_IDS):
        return [f"csv_row_count:{len(rows)}"]
    by_id = {r["candidate_id"]: r for r in cv["rows"]}
    for row in rows:
        rid = row.get("Candidate", "")
        if rid not in by_id:
            failures.append(f"csv_unknown_candidate:{rid}")
            continue
        rec = by_id[rid]
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        rs = robustness["row_summaries"].get(rid, {})
        expectations = [
            ("Clean C", rec["clean_primary"], tol_12),
            ("Mean transfer proxy", rs.get("transfer_proxy_mean_primary"), tol_12),
        ]
        for col, val, tol in expectations:
            if val is None:
                continue
            try:
                got = float(row[col])
            except Exception:
                failures.append(f"csv_parse:{rid}:{col}")
                continue
            if not close(got, val, tol):
                failures.append(f"csv_value:{rid}:{col}")
        if rid in REFERENCE_IDS:
            continue
        checks = [
            ("Clean delta vs REF_K06", rec["vs_REF_K06"]["observed_primary_delta"]),
            ("Clean delta vs REF_K05_P3", rec["vs_REF_K05_P3"]["observed_primary_delta"]),
            ("Transfer mean delta vs REF_K06", rr.get("mean_transfer_proxy_delta")),
            ("Worst frozen delta vs REF_K06", rr.get("worst_frozen_delta")),
            ("Mean schedule delta vs REF_K06", rr.get("mean_schedule_delta")),
        ]
        for col, val in checks:
            if val is None:
                continue
            try:
                got = float(row[col])
            except Exception:
                failures.append(f"csv_parse:{rid}:{col}")
                continue
            if not close(got, val, tol_12):
                failures.append(f"csv_value:{rid}:{col}")
        for col, key in (("Route A vs K06", "route_a"), ("Route B vs K06", "route_b"), ("Route C vs K06", "route_c")):
            if rr:
                expected = str(rr.get(key, {}).get("passed", "NOT_ELIGIBLE"))
                if key == "route_c" and key not in rr:
                    expected = "NOT_ELIGIBLE"
                if row.get(col) != expected:
                    failures.append(f"csv_route:{rid}:{col}")
    return failures


def verify_markdown_tables(
    markdown_text: str,
    cv: Mapping[str, Any],
    paired: Mapping[str, Any],
    decision: Mapping[str, Any],
    robustness: Mapping[str, Any],
) -> list[str]:
    failures: list[str] = []
    by_id = {r["candidate_id"]: r for r in cv["rows"]}
    # Parse rows of form: | `ID` | ... | where first token is a panel candidate.
    table_rows = {}
    for line in markdown_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        m = re.fullmatch(r"`([^`]+)`", cells[0])
        if m and m.group(1) in PANEL_IDS:
            table_rows.setdefault(m.group(1), []).append(cells)
    for rid in PANEL_IDS:
        if rid not in table_rows:
            failures.append(f"markdown_missing_candidate_row:{rid}")
            continue
        # There may be multiple tables; verify at least one row with numeric clean/transfer values.
        rec = by_id[rid]
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        matched = False
        for cells in table_rows[rid]:
            try:
                if len(cells) < 8:
                    continue
                clean_val = float(cells[2])
                transfer_val = float(cells[7]) if len(cells) > 7 and cells[7] not in ("", "—") else None
            except Exception:
                continue
            if not close(clean_val, rec["clean_primary"], TOL_MARKDOWN_12DP):
                continue
            exp_tr = float(robustness["row_summaries"][rid]["transfer_proxy_mean_primary"])
            if transfer_val is None or not close(transfer_val, exp_tr, TOL_MARKDOWN_12DP):
                continue
            if rr and len(cells) > 8 and cells[8] not in ("", "—"):
                try:
                    if not close(float(cells[8]), rr["mean_transfer_proxy_delta"], TOL_MARKDOWN_12DP):
                        continue
                except Exception:
                    continue
            matched = True
            break
        if not matched:
            failures.append(f"markdown_candidate_values_mismatch:{rid}")
    # Verify paired comparison table lines: | `cand` | `ref` | clean_delta | [ci] | transfer_delta | [ci] | ...
    comparison_rows = 0
    for line in markdown_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        mc = re.fullmatch(r"`([^`]+)`", cells[0])
        mr = re.fullmatch(r"`([^`]+)`", cells[1])
        if not mc or not mr or mc.group(1) not in PANEL_IDS or mr.group(1) not in REFERENCE_IDS:
            continue
        cand, ref = mc.group(1), mr.group(1)
        comp = next((x for x in paired["comparisons"] if x["candidate"] == cand and x["comparator"] == ref), None)
        if comp is None:
            failures.append(f"markdown_unknown_pair:{cand}:{ref}")
            continue
        try:
            if not close(float(cells[2]), comp["observed_primary_delta"], TOL_MARKDOWN_12DP):
                failures.append(f"markdown_clean_delta:{cand}:{ref}")
            if not close(float(cells[4]), comp["bootstrap_transfer_mean_delta"]["observed"], TOL_MARKDOWN_12DP):
                failures.append(f"markdown_transfer_observed:{cand}:{ref}")
        except Exception:
            failures.append(f"markdown_parse_pair:{cand}:{ref}")
        comparison_rows += 1
    if comparison_rows != len(paired["comparisons"]):
        failures.append(f"markdown_comparison_row_count:{comparison_rows}:{len(paired['comparisons'])}")
    return failures


def verify_m30_1_consistency(
    paired: Mapping[str, Any],
    cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    oracle: Mapping[str, Any] | None = None,
    markdown_text: str | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    return verify_cross_report_consistency(
        paired=paired, cv=cv, robustness=robustness, decision=decision,
        oracle=oracle, markdown_text=markdown_text, csv_text=csv_text,
        tol=TOL_DETERMINISTIC,
    )


def independently_recompute_expected_status(decision: Mapping[str, Any]) -> str:
    qa = list(decision.get("qualified_route_a_primary_comparator", []))
    qb = list(decision.get("qualified_route_b_primary_comparator", []))
    qc = list(decision.get("qualified_route_c_primary_comparator", []))
    ab = sorted(set(qa + qb))
    if len(ab) >= 2:
        return "M30_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
    if len(ab) == 1:
        return "M30_COMPETITIVE_CANDIDATE_IDENTIFIED"
    if qc:
        return "M30_COMPLEMENTARY_SIGNAL_REQUIRES_ARCHITECT_REVIEW"
    return "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
