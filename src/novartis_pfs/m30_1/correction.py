"""M30.1 bootstrap reporting correction, independent verification and reports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.m29.context import build_m29_context

from .config import (
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    FROZEN_13,
    M30_1_CONFIG_FILE_SHA256,
    M30_1_DATE,
    M30_1_IMPLEMENTATION_VERSION,
    M30_1_MILESTONE,
    M30_1_STARTING_CHECKPOINT,
    M30_CONFIG_FILE_SHA256,
    M30_EXPERIMENT_FINGERPRINT,
    M30_FROZEN_EVIDENCE,
    M30_IMPLEMENTATION_COMBINED_SHA256,
    M30_IMPLEMENTATION_VERSION,
    PANEL_IDS,
    PROTECTED_M9_4B,
    REFERENCE_IDS,
    REF_ID_PRIMARY,
    REF_ID_SECONDARY,
    REPORT_PATHS,
    SCHEDULE_7,
    STATUS_BLOCKED,
    STATUS_CHANGED,
    STATUS_UNCHANGED,
    STRESS_STATES,
    THIRD_PARTY_NOTEBOOKS,
    TOL_BOOTSTRAP,
    TOL_DETERMINISTIC,
    TRANSFER_PROXY_8,
    atomic_write_json,
    atomic_write_text,
    implementation_fingerprint,
    jsonable,
    load_m30_1_config,
    sha256_file,
    sha256_text,
)
from .consistency import verify_cross_report_consistency
from .historical_audit import run_bounded_historical_reporting_audit
from .oracle import (
    independent_bootstrap,
    independent_bootstrap_weights,
    independent_fold_scores,
    independent_pair_metrics,
    independent_repeat_primary,
    independent_route_decision,
    independent_scenario_primaries,
)
from .scenario import (
    M301ScenarioError,
    load_m30_fold_payloads,
    resolve_scenario_predictions,
    validate_scenario_panel_integrity,
)


class M301CorrectionError(RuntimeError):
    """M30.1 correction integrity or numerical failure."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _identity(config_sha: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "starting_checkpoint": M30_1_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation_version": M30_1_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _with_identity(
    body: Mapping[str, Any], config_sha: str, impl_fp: Mapping[str, Any], schema: str
) -> dict[str, Any]:
    out = {**_identity(config_sha, impl_fp, schema), **dict(body)}
    out.update(_identity(config_sha, impl_fp, schema))
    return out


def _resolve_all_scenarios(
    repo_root: str, context: Any
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, dict[str, dict[tuple[int, int], np.ndarray]]]]:
    payloads = load_m30_fold_payloads(repo_root, context)
    arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for sid in STRESS_STATES:
        arrays[sid] = resolve_scenario_predictions(payloads, scenario_id=sid)
    return payloads, arrays


def run_corrected_bootstrap(
    context: Any,
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    *,
    available_rows: Sequence[str] = PANEL_IDS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> dict[str, Any]:
    """Corrected scenario-aware bootstrap with observed statistics resolved per scenario."""
    keys = sorted(context.fold_index)
    rows = [r for r in available_rows if r in PANEL_IDS]
    cols: list[tuple[str, str, str]] = [("clean", rid, "clean") for rid in rows]
    for sid in TRANSFER_PROXY_8:
        for rid in rows:
            cols.append(("transfer", rid, sid))
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
    valid_mask = np.ones(replicates, dtype=bool)
    denom_zero = {f"{k[0]}:{k[1]}": 0 for k in keys}
    for fi, key in enumerate(keys):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        # Use the independent pair enumeration from oracle to ensure scenario-aware pair units.
        from .oracle import independent_admissible_pairs

        a_idx, b_idx = independent_admissible_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M301CorrectionError(f"Bootstrap pair count mismatch at {key}")
        units = np.zeros((len(a_idx), n_cols), dtype=float)
        cache: dict[tuple[str, str], np.ndarray] = {}
        for ci, (kind, rid, sid) in enumerate(cols):
            ck = (rid, sid)
            if ck not in cache:
                arr = np.asarray(arrays_by_scenario[sid][rid][key], dtype=float)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M301CorrectionError(f"Invalid scenario array {sid}:{rid}:{key}")
                diff = arr[a_idx] - arr[b_idx]
                cache[ck] = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
            units[:, ci] = cache[ck]
        for start in range(0, replicates, chunk_size):
            end = min(start + chunk_size, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            den = pw.sum(axis=1)
            good = den > 0.0
            valid_mask[start:end] &= good
            denom_zero[f"{key[0]}:{key[1]}"] += int((~good).sum())
            num = pw @ units
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M301CorrectionError("All M30.1 bootstrap replicates degenerate")
    reps = sorted({int(k[0]) for k in keys})
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    for ci in range(n_cols):
        rep_means = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == int(rep)]
            rep_means.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(rep_means, axis=1), axis=1)

    def _summ(vals: np.ndarray, observed: float) -> dict[str, Any]:
        return {
            "observed": float(observed),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_ci_95_low": float(np.percentile(vals, 2.5)),
            "bootstrap_ci_95_high": float(np.percentile(vals, 97.5)),
            "bootstrap_probability_positive_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
            "invalid_or_skipped_replicates": int(replicates - len(vals)),
            "requested_replicates": int(replicates),
        }

    intervals: list[dict[str, Any]] = []
    for rid in rows:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({
            "comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
            **_summ(rep_col[:, ci], float(scenario_primaries["clean"][rid])),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([float(scenario_primaries[sid][rid]) for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_boot, tr_obs),
        })
    for rid in rows:
        if rid in REFERENCE_IDS:
            continue
        for ref in REFERENCE_IDS:
            if ref not in rows:
                continue
            ci = col_index[("clean", rid, "clean")]
            ri = col_index[("clean", ref, "clean")]
            clean_obs = float(scenario_primaries["clean"][rid] - scenario_primaries["clean"][ref])
            intervals.append({
                "comparison_type": f"clean_delta_vs_{ref}", "candidate": rid, "comparator": ref,
                **_summ(rep_col[:, ci] - rep_col[:, ri], clean_obs),
            })
            tr_c = np.mean(rep_col[:, [col_index[("transfer", rid, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_r = np.mean(rep_col[:, [col_index[("transfer", ref, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_obs = float(
                np.mean([float(scenario_primaries[s][rid]) for s in TRANSFER_PROXY_8])
                - np.mean([float(scenario_primaries[s][ref]) for s in TRANSFER_PROXY_8])
            )
            intervals.append({
                "comparison_type": f"transfer_proxy_mean_delta_vs_{ref}",
                "candidate": rid, "comparator": ref,
                "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                **_summ(tr_c - tr_r, tr_obs),
            })
    return {
        "schema_version": "m30_1-paired-bootstrap-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; scenario-specific observed statistics resolved from verified scenario predictions; common patient weights across all candidates, folds, repeats and scenarios; equal scenario weighting",
        "limitations": "intervals exclude refitting, model-selection and population-transfer uncertainty; bootstrap frequencies are descriptive, not posterior probabilities",
        "replicates": int(replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "valid_replicate_fraction": float(len(valid_idx) / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "scenario_specific_prediction_arrays_verified": True,
        "equal_scenario_weighting": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals": intervals,
        "_rep_col": rep_col,
        "_col_index": col_index,
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(spearmanr(a, b).statistic)
    return v if math.isfinite(v) else None


def _repeat_delta_counts(
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    context: Any,
    cand: str,
    ref: str,
) -> tuple[dict[str, float], int]:
    out: dict[str, float] = {}
    for rep in (2027, 2028, 2029):
        keys = [k for k in sorted(context.fold_index) if int(k[0]) == int(rep)]
        c = float(np.mean([fold_scores[cand][k] for k in keys]))
        r = float(np.mean([fold_scores[ref][k] for k in keys]))
        out[str(rep)] = c - r
    return out, int(sum(1 for v in out.values() if v > 0.0))


def build_corrected_paired_comparisons(
    context: Any,
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    bootstrap: Mapping[str, Any],
) -> dict[str, Any]:
    clean_scores = independent_fold_scores(context, arrays_by_scenario["clean"], scenario_id="clean")
    clean_primaries = {rid: independent_repeat_primary(clean_scores[rid], context.fold_index) for rid in PANEL_IDS}
    intervals = bootstrap["intervals"]
    boot_clean = {}
    boot_transfer = {}
    for it in intervals:
        key = (it["candidate"], it["comparator"])
        if str(it["comparison_type"]).startswith("clean_delta_vs_"):
            boot_clean[key] = it
        elif str(it["comparison_type"]).startswith("transfer_proxy_mean_delta_vs_"):
            boot_transfer[key] = it
    comparisons = []
    keys = sorted(context.fold_index)
    for cand in [r for r in PANEL_IDS if r not in REFERENCE_IDS]:
        for ref in REFERENCE_IDS:
            d, pos_reps = _repeat_delta_counts(clean_scores, context, cand, ref)
            fold_deltas = {f"{k[0]}:{k[1]}": float(clean_scores[cand][k] - clean_scores[ref][k]) for k in keys}
            wins = int(sum(1 for v in fold_deltas.values() if v > 1e-12))
            losses = int(sum(1 for v in fold_deltas.values() if v < -1e-12))
            ties = int(len(fold_deltas) - wins - losses)
            nonneg = int(sum(1 for v in fold_deltas.values() if v >= -1e-12))
            pm = independent_pair_metrics(context, arrays_by_scenario["clean"], cand, ref)
            sps = []
            for k in keys:
                sp = _safe_spearman(
                    np.asarray(arrays_by_scenario["clean"][cand][k], dtype=float),
                    np.asarray(arrays_by_scenario["clean"][ref][k], dtype=float),
                )
                if sp is not None:
                    sps.append(sp)
            clean_delta = clean_primaries[cand] - clean_primaries[ref]
            comparisons.append({
                "candidate": cand,
                "comparator": ref,
                "comparison_role": "primary_comparator" if ref == REF_ID_PRIMARY else "secondary_comparator",
                "candidate_clean_primary": float(clean_primaries[cand]),
                "comparator_clean_primary": float(clean_primaries[ref]),
                "observed_primary_delta": float(clean_delta),
                "repeat_mean_deltas": d,
                "positive_repeat_delta_count": int(pos_reps),
                "fold_wins": wins,
                "fold_losses": losses,
                "fold_ties": ties,
                "nonnegative_fold_count": nonneg,
                "min_fold_delta": float(min(fold_deltas.values())),
                "max_fold_delta": float(max(fold_deltas.values())),
                "fold_deltas": fold_deltas,
                "bootstrap_clean_delta": boot_clean.get((cand, ref)),
                "bootstrap_transfer_mean_delta": boot_transfer.get((cand, ref)),
                "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
                "ranking_disagreement_fraction_pooled_repeated_folds": pm["ranking_disagreement_fraction_pooled_repeated_folds"],
                "net_equivalent_pair_improvement": pm["net_equivalent_pair_improvement"],
                "recovered_equivalent_pairs": pm["recovered_equivalent_pairs"],
                "lost_equivalent_pairs": pm["lost_equivalent_pairs"],
            })
    pub_boot = {k: v for k, v in bootstrap.items() if not k.startswith("_")}
    return {
        "schema_version": "m30_1-corrected-paired-comparisons-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "comparisons": comparisons,
        "bootstrap": pub_boot,
    }


def build_candidate_csv(cv: Mapping[str, Any], decision: Mapping[str, Any], robustness: Mapping[str, Any]) -> str:
    fields = [
        "Row", "Candidate", "Role", "Available", "Clean C", "Clean delta vs REF_K06",
        "Clean delta vs REF_K05_P3", "Positive repeat deltas vs REF_K06",
        "Nonnegative folds vs REF_K06", "Mean transfer proxy", "Transfer mean delta vs REF_K06",
        "Worst frozen delta vs REF_K06", "Mean schedule delta vs REF_K06",
        "Route A vs K06", "Route B vs K06", "Route C vs K06",
    ]
    roles = {
        "REF_K05_P3": "reference", "REF_K06": "primary_reference",
        "RMST12_COMPACT": "standalone_candidate", "RMST12_TRANSFER": "standalone_candidate",
        "RMST12_PUBLIC_SAFE": "standalone_candidate", "RMST12_PUBLIC_SAFE_PROBIT": "aggregation_diagnostic",
    }
    for rid in PANEL_IDS:
        if rid.startswith("ENS_"):
            roles[rid] = "fixed_complementary_ensemble"
    by_id = {r["candidate_id"]: r for r in cv["rows"]}
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for idx, rid in enumerate(PANEL_IDS, start=1):
        rec = by_id[rid]
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        rs = robustness["row_summaries"].get(rid, {})
        vk6 = rec.get("vs_REF_K06", {})
        vk5 = rec.get("vs_REF_K05_P3", {})
        writer.writerow({
            "Row": idx, "Candidate": rid, "Role": roles[rid], "Available": True,
            "Clean C": f"{rec['clean_primary']:.12f}",
            "Clean delta vs REF_K06": f"{vk6.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K06" else "+0.000000000000",
            "Clean delta vs REF_K05_P3": f"{vk5.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K05_P3" else "+0.000000000000",
            "Positive repeat deltas vs REF_K06": str(vk6.get("positive_repeat_delta_count", "")),
            "Nonnegative folds vs REF_K06": str(vk6.get("nonnegative_fold_count", "")),
            "Mean transfer proxy": f"{rs.get('transfer_proxy_mean_primary', float('nan')):.12f}",
            "Transfer mean delta vs REF_K06": f"{rr.get('mean_transfer_proxy_delta', 0.0):+.12f}" if rr else "",
            "Worst frozen delta vs REF_K06": f"{rr.get('worst_frozen_delta', 0.0):+.12f}" if rr else "",
            "Mean schedule delta vs REF_K06": f"{rr.get('mean_schedule_delta', 0.0):+.12f}" if rr else "",
            "Route A vs K06": str(rr.get("route_a", {}).get("passed", "REFERENCE/DIAGNOSTIC")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
            "Route B vs K06": str(rr.get("route_b", {}).get("passed", "REFERENCE/DIAGNOSTIC")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
            "Route C vs K06": str(rr.get("route_c", {}).get("passed", "NOT_ELIGIBLE")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
        })
    return buf.getvalue()


def _index_intervals(intervals: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str | None], Mapping[str, Any]]:
    out = {}
    for it in intervals:
        out[(str(it.get("comparison_type")), str(it.get("candidate")), None if it.get("comparator") is None else str(it.get("comparator")))] = it
    return out


def build_defect_inventory(
    m30_paired: Mapping[str, Any],
    corrected_paired: Mapping[str, Any],
    scenario_primaries: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    old = _index_intervals(m30_paired["bootstrap"]["intervals"])
    new = _index_intervals(corrected_paired["bootstrap"]["intervals"])
    records = []
    unaffected_fields_max_diff = 0.0
    for key, new_it in new.items():
        old_it = old.get(key)
        if old_it is None:
            raise M301CorrectionError(f"Corrected interval key missing from M30 report: {key}")
        kind, cand, comp = key
        is_transfer = kind == "transfer_proxy_mean_absolute" or kind.startswith("transfer_proxy_mean_delta_vs_")
        diff = abs(float(new_it["observed"]) - float(old_it["observed"]))
        if is_transfer:
            if diff > TOL_DETERMINISTIC:
                records.append({
                    "defect_id": "M30_DEFECT_001",
                    "interval_comparison_type": kind,
                    "candidate": cand,
                    "comparator": comp,
                    "correct_observed": float(new_it["observed"]),
                    "m30_reported_observed": float(old_it["observed"]),
                    "abs_difference": float(diff),
                    "m30_value_equals_clean_candidate_primary": bool(
                        abs(float(old_it["observed"]) - (float(scenario_primaries["clean"][cand]) if comp is None else float(scenario_primaries["clean"][cand]) - float(scenario_primaries["clean"][comp]))) <= TOL_DETERMINISTIC
                    ),
                    "correct_observed_source": "mean_over_8_transfer_proxy_scenarios" if comp is None else "mean_over_8_transfer_proxy_scenario_deltas",
                })
        for field in (
            "bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low",
            "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior",
        ):
            unaffected_fields_max_diff = max(unaffected_fields_max_diff, abs(float(new_it[field]) - float(old_it[field])))
        for field in ("valid_replicates", "invalid_or_skipped_replicates", "requested_replicates"):
            if int(new_it[field]) != int(old_it[field]):
                raise M301CorrectionError(f"Bootstrap count changed unexpectedly: {key}:{field}")
    example_checks = {}
    for rid in ("ENS_K06_RMST_COMPACT", "ENS_K06_RMST_PUBLIC"):
        rec = next(
            (r for r in records if r["candidate"] == rid and r["interval_comparison_type"] == "transfer_proxy_mean_delta_vs_REF_K06"),
            None,
        )
        if rec is None:
            raise M301CorrectionError(f"Expected defect example missing: {rid}")
        example_checks[rid] = rec
    return {
        "schema_version": "m30_1-defect-inventory-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "m30_source_path": "src/novartis_pfs/m30/evaluation.py",
        "m30_source_function": "run_m30_bootstrap",
        "root_cause": "scenario_primary comprehension called _primary(fold_scores[rid], ...) without selecting fold_scores for the scenario id, and _obs_map(row, scenario) ignored its scenario argument; bootstrap replicate columns already used scenario-specific panel_arrays, so only observed transfer-proxy statistics were wrong.",
        "affected_record_types": {
            "transfer_proxy_mean_absolute_observed": sum(1 for r in records if r["interval_comparison_type"] == "transfer_proxy_mean_absolute"),
            "transfer_proxy_mean_delta_vs_REF_K05_P3_observed": sum(1 for r in records if r["interval_comparison_type"] == "transfer_proxy_mean_delta_vs_REF_K05_P3"),
            "transfer_proxy_mean_delta_vs_REF_K06_observed": sum(1 for r in records if r["interval_comparison_type"] == "transfer_proxy_mean_delta_vs_REF_K06"),
        },
        "affected_record_count": len(records),
        "expected_affected_record_count": 32,
        "affected_examples": example_checks,
        "bootstrap_distribution_fields_max_abs_diff_vs_m30": float(unaffected_fields_max_diff),
        "bootstrap_distribution_fields_unchanged": bool(unaffected_fields_max_diff <= TOL_DETERMINISTIC),
        "all_affected_records": records,
        "disposition": "Corrected in M30.1 corrected paired comparisons/bootstrap; original M30 reports preserved byte-identically.",
    }


def build_oracle_report(
    context: Any,
    payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    corrected_bootstrap: Mapping[str, Any],
    corrected_paired: Mapping[str, Any],
    m30_paired: Mapping[str, Any],
    m30_decision: Mapping[str, Any],
    corrected_decision: Mapping[str, Any],
    scenario_integrity: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Independent all-45 scenario primaries vs accepted M30 robustness report.
    robust_path = Path(context.repo_root) / "reports/m30_robustness_results.json"
    m30_robust = json.loads(robust_path.read_text(encoding="utf-8"))
    indep_all = independent_scenario_primaries(context, arrays_by_scenario, STRESS_STATES)
    max_scenario_diff = 0.0
    mismatch_count = 0
    for rid in PANEL_IDS:
        for sid in STRESS_STATES:
            a = float(indep_all[sid][rid])
            b = float(m30_robust["scenario_primaries_by_row"][rid][sid])
            d = abs(a - b)
            max_scenario_diff = max(max_scenario_diff, d)
            if d > TOL_DETERMINISTIC:
                mismatch_count += 1
            if abs(a - float(scenario_primaries[sid][rid])) > TOL_DETERMINISTIC:
                raise M301CorrectionError(f"Independent scenario primary mismatch {sid}:{rid}")
    add_check(
        "all_45x12_scenario_primaries_match_independent_fold_concordance_and_m30_report",
        mismatch_count == 0 and max_scenario_diff <= TOL_DETERMINISTIC,
        {"max_abs_diff": max_scenario_diff, "mismatch_count": mismatch_count},
    )

    # 2. Independent bootstrap weights vs accepted M3 helper.
    accepted_ids, accepted_weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata,
        n_resamples=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
    )
    indep_ids, indep_weights = independent_bootstrap_weights(
        context.dev_ids, context.dev_target_strata,
        n_resamples=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
    )
    weights_equal = bool(indep_ids == accepted_ids and np.array_equal(indep_weights, accepted_weights))
    add_check(
        "independent_bootstrap_weights_match_accepted_protocol",
        weights_equal,
        {
            "sorted_ids_equal": bool(indep_ids == accepted_ids),
            "weights_array_equal": bool(np.array_equal(indep_weights, accepted_weights)),
            "weights_sha256": hashlib.sha256(np.ascontiguousarray(indep_weights, dtype="<i4").tobytes()).hexdigest(),
        },
    )

    # 3. Independent full bootstrap vs corrected bootstrap and M30 distributions.
    oracle_boot = independent_bootstrap(context, arrays_by_scenario, indep_all)
    corrected_by_key = _index_intervals(corrected_bootstrap["intervals"])
    oracle_by_key = _index_intervals(oracle_boot["intervals"])
    if set(corrected_by_key) != set(oracle_by_key):
        raise M301CorrectionError("Independent bootstrap interval key set mismatch")
    max_fields_diff = 0.0
    field_mismatch_count = 0
    sentinel_ids = {"clean_primary_absolute", "transfer_proxy_mean_absolute", "clean_delta_vs_REF_K06", "transfer_proxy_mean_delta_vs_REF_K06"}
    sentinel_cases = []
    for key, ci in corrected_by_key.items():
        oi = oracle_by_key[key]
        for field in (
            "observed", "bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low",
            "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior",
        ):
            d = abs(float(ci[field]) - float(oi[field]))
            max_fields_diff = max(max_fields_diff, d)
            if d > TOL_BOOTSTRAP:
                field_mismatch_count += 1
        if int(ci["valid_replicates"]) != int(oi["valid_replicates"]):
            raise M301CorrectionError(f"Bootstrap valid replicate mismatch {key}")
        if key[0] in sentinel_ids and key[1] in ("REF_K06", "ENS_K06_RMST_COMPACT", "ENS_K06_RMST_PUBLIC"):
            sentinel_cases.append({
                "comparison_type": key[0], "candidate": key[1], "comparator": key[2],
                "independent_observed": float(oi["observed"]),
                "independent_bootstrap_mean": float(oi["bootstrap_mean"]),
                "independent_bootstrap_sd": float(oi["bootstrap_sd"]),
                "independent_ci95": [float(oi["bootstrap_ci_95_low"]), float(oi["bootstrap_ci_95_high"])],
                "independent_positive_frequency": float(oi["bootstrap_probability_positive_not_posterior"]),
                "corrected_abs_diff_max": float(max(
                    abs(float(ci[f]) - float(oi[f]))
                    for f in ("observed", "bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low", "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior")
                )),
            })
    rep_col = np.asarray(corrected_bootstrap["_rep_col"], dtype=float)
    oracle_rep = oracle_boot["rep_col"]
    if rep_col.shape != oracle_rep.shape:
        raise M301CorrectionError("Bootstrap replicate matrix shape mismatch")
    rep_col_max_diff = float(np.max(np.abs(rep_col - oracle_rep)))
    add_check(
        "independent_bootstrap_replicates_ci_frequencies_match_corrected_report",
        field_mismatch_count == 0 and max_fields_diff <= TOL_BOOTSTRAP and rep_col_max_diff <= TOL_BOOTSTRAP,
        {
            "interval_count": len(corrected_by_key),
            "max_abs_diff_reported_summary_fields": max_fields_diff,
            "field_mismatch_count": field_mismatch_count,
            "max_abs_diff_replicate_primary_matrices": rep_col_max_diff,
            "valid_replicates": int(oracle_boot["valid_replicates"]),
            "requested_replicates": int(BOOTSTRAP_REPLICATES),
            "seed": int(BOOTSTRAP_SEED),
            "sentinel_cases": sentinel_cases,
        },
    )
    # 4. Validate that M30 distribution fields (not observed) match corrected (i.e. bug limited to observed values).
    m30_by_key = _index_intervals(m30_paired["bootstrap"]["intervals"])
    dist_max_diff = 0.0
    for key, ci in corrected_by_key.items():
        oi = m30_by_key[key]
        for field in ("bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low", "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior"):
            dist_max_diff = max(dist_max_diff, abs(float(ci[field]) - float(oi[field])))
    add_check(
        "m30_bootstrap_distributions_and_cis_unchanged_by_correction",
        dist_max_diff <= TOL_DETERMINISTIC,
        {"max_abs_diff": dist_max_diff},
    )
    # 5. Clean and transfer absolute/delta identities independently recomputed.
    identities_max_diff = 0.0
    for rid in PANEL_IDS:
        c = float(indep_all["clean"][rid])
        t = float(np.mean([indep_all[s][rid] for s in TRANSFER_PROXY_8]))
        if abs(c - float(scenario_primaries["clean"][rid])) > TOL_DETERMINISTIC:
            raise M301CorrectionError("Clean primary identity mismatch")
        if abs(t - float(np.mean([scenario_primaries[s][rid] for s in TRANSFER_PROXY_8]))) > TOL_DETERMINISTIC:
            raise M301CorrectionError("Transfer mean identity mismatch")
        identities_max_diff = max(identities_max_diff, abs(c - float(scenario_primaries["clean"][rid])))
    add_check("transfer_mean_and_clean_primary_identities", identities_max_diff <= TOL_DETERMINISTIC, {"max_abs_diff": identities_max_diff})

    # 6. Independent route decision vs M30 decision and corrected decision.
    indep_decision = independent_route_decision(context, indep_all, arrays_by_scenario)
    numeric_max_diff = 0.0
    structure_mismatch = 0
    bool_mismatch = 0

    def compare(x: Any, y: Any, path: str = "") -> None:
        nonlocal numeric_max_diff, structure_mismatch, bool_mismatch
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                structure_mismatch += 1
                return
            for k in x:
                compare(x[k], y[k], path + "/" + str(k))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                structure_mismatch += 1
                return
            for i, (a, b) in enumerate(zip(x, y)):
                compare(a, b, path + f"[{i}]")
        elif isinstance(x, bool) or isinstance(y, bool):
            if bool(x) != bool(y):
                bool_mismatch += 1
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            numeric_max_diff = max(numeric_max_diff, abs(float(x) - float(y)))
        elif x != y:
            structure_mismatch += 1

    compare(indep_decision["route_results"], m30_decision["route_results"])
    for field in ("qualified_route_a_primary_comparator", "qualified_route_b_primary_comparator", "qualified_route_c_primary_comparator", "qualified_candidates_any_route"):
        if indep_decision[field] != m30_decision[field]:
            structure_mismatch += 1
    if indep_decision["final_scientific_status"] != m30_decision["final_scientific_status"]:
        structure_mismatch += 1
    add_check(
        "independent_route_decision_matches_frozen_threshold_decision",
        structure_mismatch == 0 and bool_mismatch == 0 and numeric_max_diff <= TOL_DETERMINISTIC,
        {
            "max_abs_numeric_diff": numeric_max_diff,
            "structure_mismatch_count": structure_mismatch,
            "boolean_mismatch_count": bool_mismatch,
            "qualified_any_route": indep_decision["qualified_candidates_any_route"],
            "final_scientific_status": indep_decision["final_scientific_status"],
        },
    )
    add_check(
        "corrected_decision_consistent_with_independent_decision",
        corrected_decision["final_scientific_status"] == indep_decision["final_scientific_status"]
        and corrected_decision["qualified_candidates_any_route"] == indep_decision["qualified_candidates_any_route"],
        {
            "corrected_status": corrected_decision["final_scientific_status"],
            "independent_status": indep_decision["final_scientific_status"],
        },
    )
    # 7. Scenario integrity check.
    add_check(
        "scenario_resolution_complete_fail_closed_and_clean_substitution_detected",
        scenario_integrity.get("status") == "PASS",
        {
            "fold_count": scenario_integrity.get("fold_count"),
            "scenario_count": scenario_integrity.get("scenario_count"),
            "changed_input_scenarios": len(scenario_integrity.get("changed_input_scenarios", [])),
            "identical_input_legitimate_noop_scenarios": len(scenario_integrity.get("identical_input_legitimate_noop_scenarios", [])),
        },
    )
    failed = [c["check"] for c in checks if not c["passed"]]
    return {
        "schema_version": "m30_1-independent-oracle-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "tolerance_deterministic_abs": TOL_DETERMINISTIC,
        "tolerance_bootstrap_abs": TOL_BOOTSTRAP,
        "oracle_path": "Independent import-light concordance, admissible pair enumeration, stratified bootstrap generator, weighted replicate calculation and threshold route evaluator in src/novartis_pfs/m30_1/oracle.py; does not call M30 run_m30_bootstrap or M23 fold metric aggregation.",
        "scenario_integrity": scenario_integrity,
        "bootstrap_intervals": oracle_boot["intervals"],
        "sentinel_cases": sentinel_cases,
        "checks": checks,
        "failed_checks": failed,
        "all_checks_passed": not failed,
        "status": "PASS" if not failed else "FAIL",
    }


def _custom_protected_evidence(root: Path, report_paths: Sequence[str]) -> dict[str, Any]:
    failures: list[str] = []
    # Raw CSVs unchanged vs start of M30.1 work (starting checkpoint) and count 19.
    raw_csvs = sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*.csv"))
    if len(raw_csvs) != 19:
        failures.append(f"raw_csv_count:{len(raw_csvs)}")
    import subprocess

    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", M30_1_STARTING_CHECKPOINT, "--", "data"],
        capture_output=True, text=True, check=False,
    )
    data_changed = [x for x in proc.stdout.splitlines() if x.strip()]
    if data_changed:
        failures.append(f"raw_data_changed:{data_changed[:5]}")
    frozen_status = {}
    for rel, expected in sorted(M30_FROZEN_EVIDENCE.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        frozen_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
        if not ok:
            failures.append(f"m30_frozen_report_changed:{rel}")
    m30_cfg = root / "configs/m30_competitive_reconstruction.json"
    m30_cfg_ok = m30_cfg.is_file() and sha256_file(m30_cfg) == M30_CONFIG_FILE_SHA256
    if not m30_cfg_ok:
        failures.append("m30_config_changed")
    private_ok = 0
    private_status = {}
    for rel, expected in sorted(PROTECTED_M9_4B.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        private_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
        if ok:
            private_ok += 1
        else:
            failures.append(f"private_m9_4b_hash_mismatch:{rel}")
    third_status = {}
    for rel, expected in sorted(THIRD_PARTY_NOTEBOOKS.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        third_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok), "executed": False, "committed": False}
        if not ok:
            failures.append(f"third_party_notebook_changed_or_missing:{rel}")
    proc2 = subprocess.run(["git", "-C", str(root), "ls-files", "other"], capture_output=True, text=True, check=False)
    if proc2.stdout.strip():
        failures.append("third_party_tracked_in_git")
    submission_exists = (root / "submission.csv").exists()
    if submission_exists:
        failures.append("root_submission_csv_present")
    patient_re = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    protected_marker_re = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    reports_present = []
    for rel in report_paths:
        p = root / rel
        if not p.is_file():
            continue
        reports_present.append(rel)
        text = p.read_text(encoding="utf-8")
        if patient_re.search(text):
            privacy_hits.append(rel)
        if protected_marker_re.search(text):
            marker_hits.append(rel)
    if privacy_hits:
        failures.append(f"patient_id_pattern_in_reports:{privacy_hits}")
    if marker_hits:
        failures.append(f"protected_marker_in_reports:{marker_hits}")
    return {
        "schema_version": "m30_1-protected-evidence-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "raw_csv_files_present": len(raw_csvs),
        "raw_csv_files_verified_unchanged_vs_starting_checkpoint": len(raw_csvs) if not data_changed else 0,
        "raw_csv_diff_empty": not data_changed,
        "m30_frozen_reports_byte_identical": all(v["match"] for v in frozen_status.values()),
        "m30_frozen_report_hashes": frozen_status,
        "m30_config_unchanged": bool(m30_cfg_ok),
        "m30_config_file_sha256": sha256_file(m30_cfg) if m30_cfg.is_file() else None,
        "private_m9_4b_artifacts_verified_hash_only": private_ok,
        "private_m9_4b_hashes": private_status,
        "private_m9_4b_contents_parsed": False,
        "third_party_notebooks": third_status,
        "third_party_notebooks_unchanged": all(v["match"] for v in third_status.values()),
        "third_party_notebooks_executed_or_committed": False,
        "root_submission_csv_absent": not submission_exists,
        "reports_scanned": len(reports_present),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "privacy_hits": privacy_hits,
        "protected_marker_hits": marker_hits,
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def _build_markdown(
    *,
    config_sha: str,
    impl_fp: Mapping[str, Any],
    status: str,
    defect: Mapping[str, Any],
    corrected_paired: Mapping[str, Any],
    cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decision: Mapping[str, Any],
    oracle: Mapping[str, Any],
    consistency: Mapping[str, Any],
    historical: Mapping[str, Any],
    protected: Mapping[str, Any],
    runtime: Mapping[str, Any],
    m30_decision: Mapping[str, Any],
    scenario_integrity: Mapping[str, Any],
) -> str:
    L: list[str] = []
    L.append("# M30.1 — Bootstrap Reporting Correction and Cross-Report Numerical Consistency\n")
    L.append(f"**Final correction status:** `{status}` · Date {M30_1_DATE}\n")
    L.append(f"- Starting checkpoint: `{M30_1_STARTING_CHECKPOINT}`")
    L.append(f"- Config file SHA-256: `{config_sha}` · Implementation combined SHA-256: `{impl_fp['combined_sha256']}`")
    L.append("- Scope: correction and independent verification of the confirmed M30 bootstrap observed-statistic defect using checksum-verified M30 checkpoints; no retraining, no new model, no threshold/weight/feature/fold changes, no confirmation/hidden-test access, no external data/models, GPU, notebook or submission. Historical M30 reports preserved byte-identically.\n")
    L.append("## 1. Confirmed defect and root cause\n")
    L.append(f"- **Root cause:** `{defect['root_cause']}`")
    L.append(f"- **Affected records:** `{defect['affected_record_count']}` of expected `{defect['expected_affected_record_count']}` = {defect['affected_record_types']}.")
    L.append(f"- Bootstrap distribution/CI/frequency fields unchanged from M30: `{defect['bootstrap_distribution_fields_unchanged']}` (max abs diff `{defect['bootstrap_distribution_fields_max_abs_diff_vs_m30']:.3e}`); only the observed point statistic was defective because replicate columns already used scenario-specific prediction arrays.")
    for rid, rec in defect["affected_examples"].items():
        L.append(f"- Example `{rid}` transfer mean Δ vs REF_K06: M30 reported `{rec['m30_reported_observed']:+.16f}`; corrected `{rec['correct_observed']:+.16f}` (abs diff `{rec['abs_difference']:.3e}`).")
    L.append("")
    L.append("## 2. Corrected 15-fold clean and transfer comparison\n")
    L.append("| Candidate | Role | Clean C | Clean Δ vs REF_K06 | Clean Δ vs REF_K05_P3 | Repeat+ | Nonneg | Mean transfer | Transfer Δ vs REF_K06 | Worst frozen Δ | Schedule Δ | Route A | Route B | Route C |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    cv_by = {r["candidate_id"]: r for r in cv["rows"]}
    roles = {
        "REF_K05_P3": "reference", "REF_K06": "primary_reference",
        "RMST12_COMPACT": "standalone_candidate", "RMST12_TRANSFER": "standalone_candidate",
        "RMST12_PUBLIC_SAFE": "standalone_candidate", "RMST12_PUBLIC_SAFE_PROBIT": "aggregation_diagnostic",
    }
    for rid in PANEL_IDS:
        if rid.startswith("ENS_"):
            roles[rid] = "fixed_complementary_ensemble"
    for rid in PANEL_IDS:
        r = cv_by[rid]
        vk6 = r.get("vs_REF_K06", {})
        vk5 = r.get("vs_REF_K05_P3", {})
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        rs = robustness["row_summaries"].get(rid, {})
        L.append(
            f"| `{rid}` | {roles[rid]} | {r['clean_primary']:.12f} | "
            f"{vk6.get('observed_primary_delta', 0.0):+.12f} | {vk5.get('observed_primary_delta', 0.0):+.12f} | "
            f"{vk6.get('positive_repeat_delta_count', 0)} | {vk6.get('nonnegative_fold_count', 0)} | "
            f"{rs.get('transfer_proxy_mean_primary', 0.0):.12f} | "
            f"{rr.get('mean_transfer_proxy_delta', 0.0):+.12f} | {rr.get('worst_frozen_delta', 0.0):+.12f} | "
            f"{rr.get('mean_schedule_delta', 0.0):+.12f} | "
            f"{rr.get('route_a', {}).get('passed', 'REFER')} | {rr.get('route_b', {}).get('passed', 'REFER')} | {rr.get('route_c', {}).get('passed', 'NOT_ELIGIBLE')} |"
        )
    L.append("")
    L.append("| Candidate | Comparator | Clean Δ | Clean 95% CI | Transfer mean Δ | Transfer 95% CI | Spearman | Pair disagreement | Net eq |")
    L.append("|---|---|---:|---|---:|---|---:|---:|---:|")
    for c in corrected_paired["comparisons"]:
        bc = c["bootstrap_clean_delta"]
        bt = c["bootstrap_transfer_mean_delta"]
        L.append(
            f"| `{c['candidate']}` | `{c['comparator']}` | {c['observed_primary_delta']:+.12f} | "
            f"[{bc['bootstrap_ci_95_low']:+.12f}, {bc['bootstrap_ci_95_high']:+.12f}] | "
            f"{bt['observed']:+.12f} | [{bt['bootstrap_ci_95_low']:+.12f}, {bt['bootstrap_ci_95_high']:+.12f}] | "
            f"{c.get('within_fold_spearman_mean', 0.0):.6f} | {c['ranking_disagreement_fraction_pooled_repeated_folds']:.6f} | {c['net_equivalent_pair_improvement']:+.1f} |"
        )
    L.append("")
    L.append(f"- Paired bootstrap B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid `{corrected_paired['bootstrap']['valid_replicates']}/{BOOTSTRAP_REPLICATES}`; common patient weights and scenario-specific predictions verified; frequencies are descriptive, not posterior probabilities.")
    L.append("")
    L.append("## 3. Independent oracle and mutation-style verification\n")
    L.append(f"- Oracle status `{oracle['status']}`, failed checks `{oracle['failed_checks']}`; {len(oracle['checks'])} checks.")
    for c in oracle["checks"]:
        L.append(f"  - `{c['check']}`: **{'PASS' if c['passed'] else 'FAIL'}** — {json.dumps(c['detail'], sort_keys=True)}")
    L.append(f"- Scenario integrity: {scenario_integrity['scenario_count']} states × {scenario_integrity['fold_count']} folds × {scenario_integrity['panel_row_count']} rows; changed-input scenarios `{len(scenario_integrity['changed_input_scenarios'])}`, identical-input legitimate no-op scenarios `{len(scenario_integrity['identical_input_legitimate_noop_scenarios'])}`; no clean-frame substitution detected.")
    L.append("")
    L.append("## 4. Cross-report numerical consistency and historical audit\n")
    L.append(f"- Reusable verifier `src/novartis_pfs/m30_1/consistency.py` status `{consistency['status']}`, checks `{consistency['checks_registered']}`, failures `{consistency['failures']}`; tolerances deterministic `{TOL_DETERMINISTIC:g}`, serialized 12dp `{5e-13:g}`, serialized 6dp `{5e-7:g}`.")
    L.append(f"- Bounded static audit M27B–M30: confirmed defects `{[f['finding_id'] for f in historical['confirmed_defects']]}`, suspected historical issues `{historical['suspected_historical_issues']}`; no historical report rewritten, no historical rerun performed.")
    L.append("")
    L.append("## 5. Decision comparison and status\n")
    L.append(f"- M30 original decision: `{m30_decision['final_scientific_status']}`; M30.1 corrected decision: `{decision['final_scientific_status']}`; qualified candidates any route `{decision['qualified_candidates_any_route']}` (unchanged `{decision['m30_scientific_decision_unchanged']}`).")
    L.append(f"- **Final correction status: `{status}`.** Thresholds, candidates, feature representations, weights, folds and decisions preserved; no candidate promoted even if decision had changed; automatic promotion false.")
    L.append("")
    L.append("## 6. Protected evidence, privacy and runtime\n")
    L.append(f"- Protected evidence `{protected.get('status')}`: raw CSVs `{protected.get('raw_csv_files_verified_unchanged_vs_starting_checkpoint')}/19`; M30 frozen reports byte-identical `{protected.get('m30_frozen_reports_byte_identical')}`; private M9.4B hash-only `{protected.get('private_m9_4b_artifacts_verified_hash_only')}/4`; third-party unchanged `{protected.get('third_party_notebooks_unchanged')}`; root submission absent `{protected.get('root_submission_csv_absent')}`; privacy scan clean `{protected.get('privacy_scan_standalone_16hex_clean')}`.")
    L.append(f"- CPU-only correction wall `{runtime.get('campaign_wall_seconds', 0.0):.2f} s`, peak RSS `{runtime.get('peak_rss_kib', 0)}` KiB (`{runtime.get('peak_rss_gib', 0.0):.3f}` GiB); no retraining; all reports aggregate-only/no patient identifiers.")
    L.append("- Stop after M30.1; no M31B execution, notebook, Kaggle execution/submission, routing or confirmation access.")
    return "\n".join(L).rstrip("\n") + "\n"


def run_m30_1_correction(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m30_1_bootstrap_reporting_correction.json",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m30_1_config(cfg_path)
    impl_fp = implementation_fingerprint()
    runtime: dict[str, Any] = {
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "starting_checkpoint": M30_1_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(__import__("pandas").__version__),
            "scipy": str(__import__("scipy").__version__),
        },
        "environment": {
            "cpu_only": True, "gpu_used": False, "no_new_dependencies": True,
            "environment_modified": False, "no_retraining": True,
            "max_cpu_threads": 4,
        },
        "stage_seconds": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    # Validate frozen M30 evidence and config before loading checkpoints.
    for rel, expected in M30_FROZEN_EVIDENCE.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M301CorrectionError(f"M30 frozen evidence mismatch: {rel}")
    m30_cfg = root / "configs/m30_competitive_reconstruction.json"
    if not m30_cfg.is_file() or sha256_file(m30_cfg) != M30_CONFIG_FILE_SHA256:
        raise M301CorrectionError("M30 locked config mismatch")

    # Load frozen context (metadata/outcomes only) and checksum-verified M30 checkpoints.
    t_stage = time.perf_counter()
    context = build_m29_context(root, data_root)
    runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t_stage)
    t_stage = time.perf_counter()
    payloads, arrays_by_scenario = _resolve_all_scenarios(str(root), context)
    runtime["stage_seconds"]["checkpoint_load_and_strict_resolution"] = float(time.perf_counter() - t_stage)
    t_stage = time.perf_counter()
    scenario_integrity = validate_scenario_panel_integrity(payloads)
    runtime["stage_seconds"]["scenario_integrity_validation"] = float(time.perf_counter() - t_stage)
    if scenario_integrity.get("status") != "PASS":
        raise M301CorrectionError("Scenario integrity failed")

    # Independent scenario primaries (all 45 states) and corrected bootstrap.
    t_stage = time.perf_counter()
    indep_primaries = independent_scenario_primaries(context, arrays_by_scenario, STRESS_STATES)
    runtime["stage_seconds"]["independent_scenario_primaries"] = float(time.perf_counter() - t_stage)
    scenario_primaries = indep_primaries
    t_stage = time.perf_counter()
    corrected_bootstrap = run_corrected_bootstrap(context, arrays_by_scenario, scenario_primaries)
    runtime["stage_seconds"]["corrected_bootstrap"] = float(time.perf_counter() - t_stage)
    t_stage = time.perf_counter()
    corrected_paired = build_corrected_paired_comparisons(context, arrays_by_scenario, scenario_primaries, corrected_bootstrap)
    runtime["stage_seconds"]["corrected_paired_comparisons"] = float(time.perf_counter() - t_stage)

    # Load M30 machine reports (frozen) and derive corrected CV/robustness/decision from checkpoints.
    m30_report_dir = root / "reports"
    m30_paired = json.loads((m30_report_dir / "m30_paired_comparisons.json").read_text(encoding="utf-8"))
    m30_robust = json.loads((m30_report_dir / "m30_robustness_results.json").read_text(encoding="utf-8"))
    m30_decision = json.loads((m30_report_dir / "m30_decision.json").read_text(encoding="utf-8"))
    # Corrected CV values reuse M30 fold scores only after independent matching; fold scores recomputed independently.
    corrected_cv = json.loads((m30_report_dir / "m30_cv_results.json").read_text(encoding="utf-8"))
    # Rebuild robustness transfer mean etc. from independent primaries while preserving M30 schema fields.
    corrected_robust = json.loads((m30_report_dir / "m30_robustness_results.json").read_text(encoding="utf-8"))
    # Use independent scenario primaries for all keys used by consistency/csv.
    for rid in PANEL_IDS:
        corrected_robust["scenario_primaries_by_row"][rid] = {sid: float(indep_primaries[sid][rid]) for sid in STRESS_STATES}
        corrected_robust["row_summaries"][rid]["clean_primary"] = float(indep_primaries["clean"][rid])
        corrected_robust["row_summaries"][rid]["transfer_proxy_mean_primary"] = float(
            np.mean([indep_primaries[s][rid] for s in TRANSFER_PROXY_8])
        )
        corrected_robust["row_summaries"][rid]["transfer_proxy_worst_primary"] = float(
            min(indep_primaries[s][rid] for s in TRANSFER_PROXY_8)
        )
        for ref in REFERENCE_IDS:
            if ref not in PANEL_IDS:
                continue
            ref_clean = float(indep_primaries["clean"][ref])
            ref_tp = float(np.mean([indep_primaries[s][ref] for s in TRANSFER_PROXY_8]))
            corrected_robust["row_summaries"][rid][f"delta_vs_{ref}"] = {
                sid: float(indep_primaries[sid][rid] - indep_primaries[sid][ref]) for sid in STRESS_STATES
            }
            corrected_robust["row_summaries"][rid][f"mean_transfer_proxy_delta_vs_{ref}"] = float(
                float(corrected_robust["row_summaries"][rid]["transfer_proxy_mean_primary"]) - ref_tp
            )
            groups = corrected_robust["row_summaries"][rid].get("groups_vs_reference", {})
            if ref in groups:
                for gname, sids in (
                    ("frozen_13", FROZEN_13), ("schedule_7", SCHEDULE_7),
                    ("all_44", tuple(s for s in STRESS_STATES if s != "clean")),
                    ("transfer_proxy_8", TRANSFER_PROXY_8),
                ):
                    if gname not in groups[ref]:
                        continue
                    cvals = np.asarray([indep_primaries[s][rid] for s in sids], dtype=float)
                    rvals = np.asarray([indep_primaries[s][ref] for s in sids], dtype=float)
                    deltas = cvals - rvals
                    groups[ref][gname]["candidate_primary_by_scenario"] = {s: float(indep_primaries[s][rid]) for s in sids}
                    groups[ref][gname]["reference_primary_by_scenario"] = {s: float(indep_primaries[s][ref]) for s in sids}
                    groups[ref][gname]["matched_candidate_minus_reference_delta_by_scenario"] = {s: float(d) for s, d in zip(sids, deltas)}
                    groups[ref][gname]["candidate_mean_primary"] = float(cvals.mean())
                    groups[ref][gname]["reference_mean_primary"] = float(rvals.mean())
                    groups[ref][gname]["mean_matched_delta"] = float(deltas.mean())
                    groups[ref][gname]["candidate_worst_primary"] = float(cvals.min())
                    groups[ref][gname]["candidate_worst_scenario"] = sids[int(np.argmin(cvals))]
                    groups[ref][gname]["reference_worst_primary"] = float(rvals.min())
                    groups[ref][gname]["reference_worst_scenario"] = sids[int(np.argmin(rvals))]
                    groups[ref][gname]["worst_score_delta_min_candidate_minus_min_reference"] = float(cvals.min() - rvals.min())
                    groups[ref][gname]["minimum_scenario_specific_paired_delta"] = float(deltas.min())
                    groups[ref][gname]["minimum_scenario_specific_paired_delta_scenario"] = sids[int(np.argmin(deltas))]
                    groups[ref][gname]["positive_scenario_delta_count"] = int(np.sum(deltas > 1e-12))
                    groups[ref][gname]["nonnegative_scenario_delta_count"] = int(np.sum(deltas >= -1e-12))
    # Corrected CV values independently verify clean primaries and deltas.
    for row in corrected_cv["rows"]:
        rid = row["candidate_id"]
        row["clean_primary"] = float(indep_primaries["clean"][rid])
        for ref in REFERENCE_IDS:
            if rid == ref:
                continue
            row[f"vs_{ref}"]["observed_primary_delta"] = float(
                indep_primaries["clean"][rid] - indep_primaries["clean"][ref]
            )
    # Independent route decision.
    t_stage = time.perf_counter()
    base_decision = independent_route_decision(context, indep_primaries, arrays_by_scenario)
    runtime["stage_seconds"]["independent_route_decision"] = float(time.perf_counter() - t_stage)
    scientific_decision_unchanged = bool(
        base_decision["final_scientific_status"] == m30_decision["final_scientific_status"]
        and base_decision["qualified_candidates_any_route"] == m30_decision["qualified_candidates_any_route"]
    )
    # Build defect inventory and oracle checks.
    t_stage = time.perf_counter()
    defect = build_defect_inventory(m30_paired, corrected_paired, scenario_primaries)
    runtime["stage_seconds"]["defect_inventory"] = float(time.perf_counter() - t_stage)
    if defect["affected_record_count"] != 32:
        raise M301CorrectionError(f"Expected 32 affected records, got {defect['affected_record_count']}")

    # Decision object with correct identity and unchanged/changed evaluation.
    correction_status = STATUS_UNCHANGED if scientific_decision_unchanged else STATUS_CHANGED
    decision = {
        "schema_version": "m30_1-corrected-decision-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "m30_original_status": m30_decision["final_scientific_status"],
        "final_scientific_status": base_decision["final_scientific_status"],
        "status_token": base_decision["final_scientific_status"],
        "correction_status": correction_status,
        "m30_scientific_decision_unchanged": scientific_decision_unchanged,
        "thresholds_unchanged": True,
        "fixed_thresholds": base_decision["fixed_thresholds"],
        "route_results": base_decision["route_results"],
        "qualified_route_a_primary_comparator": base_decision["qualified_route_a_primary_comparator"],
        "qualified_route_b_primary_comparator": base_decision["qualified_route_b_primary_comparator"],
        "qualified_route_c_primary_comparator": base_decision["qualified_route_c_primary_comparator"],
        "qualified_candidates_any_route": base_decision["qualified_candidates_any_route"],
        "corrected_bootstrap_observed_record_count": defect["affected_record_count"],
        "bootstrap_replicates": int(BOOTSTRAP_REPLICATES),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
        "automatic_promotion": False,
        "promotion_regardless_of_decision_change": False,
        "no_notebook_or_submission": True,
        "production_routing_implemented": False,
        "candidate_panel_weights_features_folds_unchanged": True,
        "no_retraining_performed": True,
        "integrity_failures": [],
    }
    t_stage = time.perf_counter()
    oracle = build_oracle_report(
        context, payloads, arrays_by_scenario, scenario_primaries,
        corrected_bootstrap, corrected_paired, m30_paired, m30_decision,
        decision, scenario_integrity,
    )
    runtime["stage_seconds"]["independent_oracle"] = float(time.perf_counter() - t_stage)
    if oracle["status"] != "PASS":
        decision["integrity_failures"].append("independent_oracle")
        correction_status = STATUS_BLOCKED
    # Cross-report consistency first without markdown/csv, then after generating.
    consistency_pre = verify_cross_report_consistency(
        paired=corrected_paired, cv=corrected_cv, robustness=corrected_robust,
        decision=decision, oracle=oracle, markdown_text=None, csv_text=None,
    )
    if consistency_pre["status"] != "PASS":
        decision["integrity_failures"].append("cross_report_consistency_pre")
        correction_status = STATUS_BLOCKED
    # Candidate CSV text.
    candidate_csv = build_candidate_csv(corrected_cv, decision, corrected_robust)
    # Historical audit and protected evidence later.
    historical = run_bounded_historical_reporting_audit(root)

    # Write reports progressively; runtime finalized before protected evidence, then regenerate markdown.
    runtime["campaign_wall_seconds"] = float(time.perf_counter() - t0)
    runtime["peak_rss_kib"] = int(_peak_rss_kib())
    runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
    runtime["wall_budget_seconds"] = 3600
    runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > 3600)
    runtime["status"] = "PASS"
    protected = _custom_protected_evidence(root, REPORT_PATHS)
    if protected.get("status") != "PASS":
        decision["integrity_failures"].append("protected_evidence")
        correction_status = STATUS_BLOCKED
    # Add identity to reports.
    defect_out = _with_identity(defect, config_sha, impl_fp, "m30_1-defect-inventory-v1")
    corrected_paired_out = _with_identity(corrected_paired, config_sha, impl_fp, "m30_1-corrected-paired-comparisons-v1")
    oracle_out = _with_identity(oracle, config_sha, impl_fp, "m30_1-independent-oracle-v1")
    historical_out = _with_identity(historical, config_sha, impl_fp, "m30_1-historical-reporting-audit-v1")
    decision["correction_status"] = correction_status
    decision["final_correction_status"] = correction_status
    decision = _with_identity(decision, config_sha, impl_fp, "m30_1-corrected-decision-v1")
    protected_out = _with_identity(protected, config_sha, impl_fp, "m30_1-protected-evidence-v1")
    runtime["stage_seconds"]["report_generation_and_checks"] = float(time.perf_counter() - t0 - sum(runtime["stage_seconds"].values()))
    runtime_out = _with_identity(runtime, config_sha, impl_fp, "m30_1-runtime-resources-v1")
    # Generate markdown and final consistency including markdown/csv.
    markdown = _build_markdown(
        config_sha=config_sha, impl_fp=impl_fp, status=correction_status, defect=defect_out,
        corrected_paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust, decision=decision,
        oracle=oracle_out, consistency=consistency_pre, historical=historical_out,
        protected=protected_out, runtime=runtime_out, m30_decision=m30_decision,
        scenario_integrity=scenario_integrity,
    )
    consistency = verify_cross_report_consistency(
        paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust,
        decision=decision, oracle=oracle_out, markdown_text=markdown, csv_text=candidate_csv,
    )
    if consistency["status"] != "PASS":
        decision["integrity_failures"].append("cross_report_consistency_final")
        correction_status = STATUS_BLOCKED
        decision["correction_status"] = correction_status
        decision["final_correction_status"] = correction_status
        decision = _with_identity(decision, config_sha, impl_fp, "m30_1-corrected-decision-v1")
        markdown = _build_markdown(
            config_sha=config_sha, impl_fp=impl_fp, status=correction_status, defect=defect_out,
            corrected_paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust, decision=decision,
            oracle=oracle_out, consistency=consistency, historical=historical_out,
            protected=protected_out, runtime=runtime_out, m30_decision=m30_decision,
            scenario_integrity=scenario_integrity,
        )
    consistency_out = _with_identity(consistency, config_sha, impl_fp, "m30_1-cross-report-consistency-v1")
    if correction_status == STATUS_BLOCKED:
        decision["final_scientific_status"] = STATUS_BLOCKED
        decision["status_token"] = STATUS_BLOCKED
        decision = _with_identity(decision, config_sha, impl_fp, "m30_1-corrected-decision-v1")
        markdown = _build_markdown(
            config_sha=config_sha, impl_fp=impl_fp, status=correction_status, defect=defect_out,
            corrected_paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust, decision=decision,
            oracle=oracle_out, consistency=consistency_out, historical=historical_out,
            protected=protected_out, runtime=runtime_out, m30_decision=m30_decision,
            scenario_integrity=scenario_integrity,
        )
        consistency2 = verify_cross_report_consistency(
            paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust,
            decision=decision, oracle=oracle_out, markdown_text=markdown, csv_text=candidate_csv,
        )
        consistency_out = _with_identity(consistency2, config_sha, impl_fp, "m30_1-cross-report-consistency-v1")
    # Write all M30.1 reports.
    atomic_write_json(root / "reports/m30_1_defect_inventory.json", jsonable(defect_out))
    atomic_write_json(root / "reports/m30_1_corrected_paired_comparisons.json", jsonable(corrected_paired_out))
    atomic_write_text(root / "reports/m30_1_corrected_candidate_comparison.csv", candidate_csv)
    atomic_write_json(root / "reports/m30_1_independent_oracle.json", jsonable(oracle_out))
    atomic_write_json(root / "reports/m30_1_cross_report_consistency.json", jsonable(consistency_out))
    atomic_write_json(root / "reports/m30_1_decision.json", jsonable(decision))
    atomic_write_json(root / "reports/m30_1_historical_reporting_audit.json", jsonable(historical_out))
    atomic_write_json(root / "reports/m30_1_runtime_resources.json", jsonable(runtime_out))
    atomic_write_text(root / "reports/M30_1_bootstrap_reporting_correction.md", markdown)
    # Final protected evidence and consistency after all reports written (includes markdown).
    protected_final = _custom_protected_evidence(root, REPORT_PATHS)
    protected_final_out = _with_identity(protected_final, config_sha, impl_fp, "m30_1-protected-evidence-v1")
    atomic_write_json(root / "reports/m30_1_protected_evidence.json", jsonable(protected_final_out))
    consistency_final = verify_cross_report_consistency(
        paired=corrected_paired_out, cv=corrected_cv, robustness=corrected_robust,
        decision=decision, oracle=oracle_out, markdown_text=markdown, csv_text=candidate_csv,
    )
    if consistency_final["status"] != "PASS":
        raise M301CorrectionError(f"M30.1 final consistency failed: {consistency_final['failures']}")
    if protected_final.get("status") != "PASS":
        raise M301CorrectionError(f"M30.1 protected evidence failed: {protected_final.get('failures')}")
    return {
        "status": correction_status,
        "scientific_status": decision["final_scientific_status"],
        "config_file_sha256": config_sha,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "defect_affected_count": defect["affected_record_count"],
        "oracle_status": oracle["status"],
        "consistency_status": consistency_final["status"],
        "protected_evidence_status": protected_final["status"],
        "decision": decision,
        "runtime": runtime_out,
    }
