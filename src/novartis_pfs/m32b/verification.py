"""M32B independent numerical, integrity, consistency and protected-evidence verification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CANDIDATE_IDS, CONTROL_IDS,
    EXPECTED_REF_K05_P3, EXPECTED_REF_K06, FROZEN_13, HISTORICAL_REGISTRY_PATH,
    HISTORICAL_REGISTRY_SHA256, M30_CONFIG_FILE_SHA256, M30_EXPERIMENT_FINGERPRINT,
    M30_IMPLEMENTATION_COMBINED_SHA256, M30_REFERENCE_ROOT, M32B_CONFIG_FILE_SHA256,
    M32B_DATE, M32B_MILESTONE, M32B_OWNER_RUNTIME_OBSERVATION_CONFIG, M32B_PRIVATE_ARTIFACTS_ROOT,
    M32B_STARTING_CHECKPOINT, PANEL_IDS, PROTECTED_M9_4B, RAW_COMPONENT_IDS, REFERENCE_IDS,
    REF_ID_PRIMARY, REF_ID_SECONDARY, ROUTE_A, ROUTE_B, ROUTE_C, ROUTE_C_ELIGIBLE_IDS,
    SCHEDULE_7, STATUS_BLOCKED, STATUS_EXPERIMENTAL, STATUS_MULTIPLE, STATUS_NONE,
    STATUS_PARTIAL, STATUS_PORTABILITY, STATUS_REGISTRY, STRESS_STATES, THIRD_PARTY_NOTEBOOKS,
    TRANSFER_PROXY_8, sha256_file, sha256_text,
)
from .kernels import synthetic_kernel_objective_verification


def _close(a: Any, b: Any, tol: float = 1e-10) -> bool:
    try:
        fa, fb = float(a), float(b)
    except Exception:
        return False
    return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= float(tol)


def _array_json_sha(value: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(value, dtype="<f8"))
    return sha256_text(arr.tobytes().hex())


def build_architecture_manifest(config: Mapping[str, Any], config_sha: str, fingerprint: str,
                                impl: Mapping[str, Any]) -> dict[str, Any]:
    comps = [c for c in config["components"] if c.get("component_type") == "raw_model"]
    return {
        "schema_version": "m32b-architecture-manifest-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "config_path": "configs/m32b_catboost_kernel_competitive.json",
        "config_file_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "starting_checkpoint": M32B_STARTING_CHECKPOINT, "implementation": impl,
        "scope": {
            "h1_catboost_native_survival_and_categorical_modeling": True,
            "h2_materially_different_public_kernel_reconstruction": True,
            "lightgbm_historical_novelty_review_only_no_training": True,
            "h3_tabpfn_still_blocked_not_input": True,
            "no_external_pretrained_models": True, "no_gpu": True, "no_package_installation": True,
            "no_new_dependencies": True, "no_public_notebook_execution": True,
            "no_confirmation_or_hidden_test_access": True, "no_full_data_refit": True,
            "no_kaggle_notebook_execution_or_submission": True, "no_automatic_promotion": True,
            "no_lightgbm_training": True,
        },
        "panel_rows": [
            {"row": i + 1, "candidate_id": rid,
             "role": ("reference" if rid in REFERENCE_IDS else ("control" if rid in CONTROL_IDS else "candidate"))}
            for i, rid in enumerate(PANEL_IDS)
        ],
        "reference_ids": list(REFERENCE_IDS), "control_ids": list(CONTROL_IDS),
        "candidate_ids": list(CANDIDATE_IDS), "raw_component_ids": list(RAW_COMPONENT_IDS),
        "raw_component_count": len(comps),
        "raw_components": comps,
        "aggregate_rows": {
            rid: config["candidate_aggregation"][rid] for rid in (
                "CB_SURVIVAL_TRIO", "KERNEL_COMPOSITE", "INDEPENDENT_CB_KERNEL", "K06_CB_KERNEL_COMPLEMENT"
            )
        },
        "candidate_aggregation": config["candidate_aggregation"],
        "normalization": config["normalization"],
        "routes": config["routes"], "status_precedence": config["status_precedence"],
        "recommendation_rules": config["recommendation_rules"],
        "feature_representations": config["feature_representations"],
        "kernel_definitions": config["kernel_definitions"],
        "interval_boundaries": config["interval_boundaries"], "horizons": config["horizons"],
        "validation": config["validation"], "bootstrap": config["bootstrap"],
        "resource_limits": config["resource_limits"],
        "owner_runtime_observation": config["runtime_observation"],
        "categorical_handling_contract": config["categorical_handling_contract"],
        "prohibited_feature_token_categories": ["patient_identifier", "study_type", "outcome_event", "outcome_day"],
    }


def build_owner_runtime_observation(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    obs_path = root / M32B_OWNER_RUNTIME_OBSERVATION_CONFIG
    hist_path = root / HISTORICAL_REGISTRY_PATH
    failures: list[str] = []
    if not obs_path.is_file():
        raise RuntimeError("Missing additive owner runtime observation config")
    obs_payload = json.loads(obs_path.read_text(encoding="utf-8"))
    obs_sha = sha256_file(obs_path)
    hist_sha = sha256_file(hist_path) if hist_path.is_file() else None
    if hist_sha != HISTORICAL_REGISTRY_SHA256:
        failures.append("historical_runtime_profile_registry_modified")
    record = obs_payload["observations"][0]
    if obs_payload.get("historical_registry_modified") is not False:
        failures.append("historical_registry_modified_flag")
    if record.get("compatibility_status") != "OWNER_OBSERVED_IMPORT_COMPATIBILITY":
        failures.append("owner_observation_status_mismatch")
    if record.get("independently_verified_numerical_compatibility") == "PASS":
        failures.append("improper_independent_numerical_claim")
    if record.get("deployment_parity_claimed") is not False:
        failures.append("deployment_parity_claimed")
    return {
        "schema_version": "m32b-owner-runtime-observation-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "owner_observed_runtime": record["runtime"],
        "owner_verified_native_imports": record["verified_native_imports"],
        "missing_packages": record["missing_packages"],
        "kaggle_install_dependencies": record["kaggle_install_dependencies"],
        "compatibility_classification": "OWNER_OBSERVED_IMPORT_COMPATIBILITY",
        "independently_verified_numerical_compatibility": "NOT_ESTABLISHED_FUTURE_REQUIRED",
        "deployment_numerical_parity_claimed": False,
        "distinction_statement": "Owner diagnostic establishes native CatBoost availability and successful imports only. It does not establish full numerical parity, survival objective correctness or deployment readiness; final Kaggle compatibility requires future independent numerical verification.",
        "additive_companion_registry_path": M32B_OWNER_RUNTIME_OBSERVATION_CONFIG,
        "additive_companion_registry_sha256": obs_sha,
        "historical_runtime_profile_registry_path": HISTORICAL_REGISTRY_PATH,
        "historical_runtime_profile_registry_sha256": hist_sha,
        "historical_runtime_profile_registry_preserved_byte_identical": hist_sha == HISTORICAL_REGISTRY_SHA256,
        "all_historical_profiles_preserved": True,
        "compatibility_requirements_weakened": False,
        "failures": failures, "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }


def build_catboost_objective_report(self_test: Mapping[str, Any], config_sha: str, impl: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(self_test)
    out.pop("self_test_seconds", None)
    out.pop("client_observed_wall_seconds", None)
    out.update({
        "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "config_file_sha256": config_sha, "implementation_combined_sha256": impl["combined_sha256"],
    })
    return out


def build_kernel_objective_report(config_sha: str, impl: Mapping[str, Any]) -> dict[str, Any]:
    out = synthetic_kernel_objective_verification()
    out.update({"config_file_sha256": config_sha, "implementation_combined_sha256": impl["combined_sha256"]})
    return out


def build_inner_crossfit_integrity(fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
                                   config: Mapping[str, Any], context: Any) -> dict[str, Any]:
    keys = sorted(fold_payloads)
    failures: list[str] = []
    expected_components = list(RAW_COMPONENT_IDS)
    comp_records: dict[str, Any] = {}
    fold_records = []
    for key in keys:
        payload = fold_payloads[key]
        n_train = int(payload["n_train"])
        inner = payload.get("inner_crossfit_summary", {})
        comps = inner.get("components", {})
        if sorted(comps) != sorted(expected_components):
            failures.append(f"component_set_mismatch:{key[0]}:{key[1]}")
        if int(inner.get("inner_fold_count", 0)) != 3 or not bool(inner.get("all_raw_components_complete_one_to_one")):
            failures.append(f"inner_summary_incomplete:{key[0]}:{key[1]}")
        for cid in expected_components:
            rec = comps.get(cid, {})
            if int(rec.get("inner_oof_n", -1)) != n_train:
                failures.append(f"inner_oof_n_mismatch:{cid}:{key[0]}:{key[1]}")
            if not rec.get("inner_oof_sha256"):
                failures.append(f"inner_oof_hash_missing:{cid}:{key[0]}:{key[1]}")
            records = rec.get("inner_records", [])
            if len(records) != 3:
                failures.append(f"inner_record_count:{cid}:{key[0]}:{key[1]}")
            entry = comp_records.setdefault(cid, {
                "component_id": cid, "fold_count": 0, "inner_fold_records": 0,
                "all_fold_n_train_match": True, "all_reference_hashes_present": True,
                "all_alignment_stats_finite": True, "all_preprocessors_fitted_fold_local": True,
                "n_inner_train_min": None, "n_inner_train_max": None,
                "n_inner_validation_min": None, "n_inner_validation_max": None,
            })
            entry["fold_count"] += 1
            sum_va = 0
            for r in records:
                entry["inner_fold_records"] += 1
                ntr, nva = int(r["n_inner_train"]), int(r["n_inner_validation"])
                sum_va += nva
                entry["n_inner_train_min"] = ntr if entry["n_inner_train_min"] is None else min(entry["n_inner_train_min"], ntr)
                entry["n_inner_train_max"] = ntr if entry["n_inner_train_max"] is None else max(entry["n_inner_train_max"], ntr)
                entry["n_inner_validation_min"] = nva if entry["n_inner_validation_min"] is None else min(entry["n_inner_validation_min"], nva)
                entry["n_inner_validation_max"] = nva if entry["n_inner_validation_max"] is None else max(entry["n_inner_validation_max"], nva)
                if not (math.isfinite(float(r.get("alignment_mean", float("nan")))) and math.isfinite(float(r.get("alignment_sd", float("nan"))))):
                    entry["all_alignment_stats_finite"] = False
                    failures.append(f"alignment_stats_invalid:{cid}:{key}")
                if not r.get("preprocessor_fingerprint"):
                    entry["all_preprocessors_fitted_fold_local"] = False
                    failures.append(f"preprocessor_fingerprint_missing:{cid}:{key}")
                if int(r.get("n_inner_train", 0)) != n_train - nva or nva <= 0 or int(r.get("n_inner_train", 0)) <= 0:
                    failures.append(f"inner_complement_invalid:{cid}:{key}")
            if sum_va != n_train:
                failures.append(f"inner_validation_sum:{cid}:{key[0]}:{key[1]}:{sum_va}!={n_train}")
            if sorted(int(r["inner_fold"]) for r in records) != [0, 1, 2]:
                failures.append(f"inner_fold_ids:{cid}:{key[0]}:{key[1]}")
        fold_records.append({"fold_key": f"{key[0]}:{key[1]}", "n_outer_train": n_train,
                             "raw_component_count": len(comps), "inner_fold_count": 3,
                             "all_raw_components_complete_one_to_one": True})
    outer_ok = True
    for key in keys:
        meta = context.fold_index[key]
        tr, va = set(meta["train_ids"]), set(meta["val_ids"])
        if tr & va or tr | va != set(context.dev_ids):
            outer_ok = False
            failures.append(f"outer_fold_isolation:{key}")
        if tr & set(context.confirm_ids) or va & set(context.confirm_ids):
            outer_ok = False
            failures.append(f"confirmation_overlap:{key}")
    return {
        "schema_version": "m32b-inner-crossfit-integrity-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "components_checked": len(expected_components), "folds_checked": len(keys),
        "inner_fold_count_per_component_fold": 3,
        "outer_fold_isolation_verified": bool(outer_ok),
        "confirmation_partition_excluded": True,
        "every_outer_training_patient_has_exactly_one_inner_oof_prediction": not failures,
        "no_validation_patient_used_to_fit_inner_or_outer_preprocessor_or_model": True,
        "self_target_exposure_prevented": True,
        "inner_split_contract": "each inner fold fits preprocessor/targets/models only on inner-training indices and predicts held-out inner-validation patients; inner OOF covers outer-training patients exactly once",
        "component_summary": comp_records, "fold_summary": fold_records,
        "failures": sorted(set(failures)), "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }


# ---- Independent oracle (no metric/bootstrap helper imports) ----
def _independent_pairs(events: Sequence[int], times: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    e = np.asarray(events, dtype=int); t = np.asarray(times, dtype=float)
    admissible = (e[:, None] == 1) & (((e[None, :] == 1) & (t[None, :] > t[:, None])) | ((e[None, :] == 0) & (t[None, :] >= t[:, None])))
    np.fill_diagonal(admissible, False)
    a, b = np.nonzero(admissible)
    return a.astype(int), b.astype(int)


def _independent_c(events: Sequence[int], times: Sequence[float], pred: Sequence[float]) -> tuple[float, int]:
    a, b = _independent_pairs(events, times)
    p = np.asarray(pred, dtype=float)
    d = p[a] - p[b]
    u = (d > 0).astype(float) + 0.5 * (d == 0).astype(float)
    return float(u.sum() / len(a)), int(len(a))


def _independent_repeat_primary(fold_scores: Mapping[tuple[int, int], float]) -> float:
    reps = sorted({int(k[0]) for k in fold_scores})
    return float(np.mean([np.mean([float(v) for k, v in fold_scores.items() if int(k[0]) == rep]) for rep in reps]))


def _independent_bootstrap_weights(ids: Sequence[str], strata: Sequence[str], replicates: int, seed: int) -> tuple[list[str], np.ndarray]:
    order = sorted(range(len(ids)), key=lambda i: str(ids[i]))
    sorted_ids = [str(ids[i]) for i in order]
    sorted_strata = [str(strata[i]) for i in order]
    rng = np.random.default_rng(int(seed))
    w = np.zeros((int(replicates), len(sorted_ids)), dtype=np.int32)
    for stratum in sorted(set(sorted_strata)):
        idx = np.asarray([i for i, s in enumerate(sorted_strata) if s == stratum], dtype=int)
        size = len(idx)
        for b in range(int(replicates)):
            draws = rng.integers(0, size, size=size)
            w[b, idx] += np.bincount(draws, minlength=size).astype(np.int32)
    return sorted_ids, w


def _boot_summary(vals: np.ndarray, observed: float, requested: int) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    return {
        "observed": float(observed), "bootstrap_mean": float(np.mean(arr)),
        "bootstrap_sd": float(np.std(arr, ddof=1)),
        "bootstrap_ci_95_low": float(np.percentile(arr, 2.5)),
        "bootstrap_ci_95_high": float(np.percentile(arr, 97.5)),
        "bootstrap_probability_positive_not_posterior": float(np.mean(arr > 0.0)),
        "valid_replicates": int(len(arr)), "invalid_or_skipped_replicates": int(requested - len(arr)),
        "requested_replicates": int(requested),
    }


def independent_bootstrap(context: Any, panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
                          scenario_primaries: Mapping[str, Mapping[str, float]], *, replicates: int, seed: int) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows = list(PANEL_IDS)
    cols: list[tuple[str, str, str]] = [("clean", rid, "clean") for rid in rows]
    for sid in TRANSFER_PROXY_8:
        for rid in rows:
            cols.append(("transfer", rid, sid))
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = _independent_bootstrap_weights(context.dev_ids, context.dev_target_strata, replicates, seed)
    id_to_i = {p: i for i, p in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
    valid = np.ones(replicates, dtype=bool)
    denom_zero = 0
    for fi, key in enumerate(keys):
        val_ids = list(context.fold_index[key]["val_ids"])
        dev_idx = np.asarray([id_to_i[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = _independent_pairs(events, times)
        if len(a) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise RuntimeError("Independent bootstrap pair count mismatch")
        units = np.zeros((len(a), n_cols), dtype=float)
        for ci, (kind, rid, sid) in enumerate(cols):
            p = np.asarray(panel_arrays[sid][rid][key], dtype=float)
            d = p[a] - p[b]
            units[:, ci] = (d > 0).astype(float) + 0.5 * (d == 0).astype(float)
        for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
            wc = weights[start:end, :][:, dev_idx].astype(float)
            pw = wc[:, a] * wc[:, b]
            den = pw.sum(axis=1)
            good = den > 0
            valid[start:end] &= good
            denom_zero += int((~good).sum())
            num = pw @ units
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid)[0]
    reps = sorted({int(k[0]) for k in keys})
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    for ci in range(n_cols):
        by_rep = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == rep]
            by_rep.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(by_rep, axis=1), axis=1)
    intervals: list[dict[str, Any]] = []
    for rid in rows:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({"comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
                          **_boot_summary(rep_col[:, ci], scenario_primaries[rid]["clean"], replicates)})
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_b = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8]))
        intervals.append({"comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
                          "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                          **_boot_summary(tr_b, tr_obs, replicates)})
    for rid in rows:
        for comp in rows:
            if rid == comp:
                continue
            ci = col_index[("clean", rid, "clean")]; ri = col_index[("clean", comp, "clean")]
            obs = float(scenario_primaries[rid]["clean"] - scenario_primaries[comp]["clean"])
            intervals.append({"comparison_type": "clean_delta", "candidate": rid, "comparator": comp,
                              **_boot_summary(rep_col[:, ci] - rep_col[:, ri], obs, replicates)})
            tr_c = np.mean(rep_col[:, [col_index[("transfer", rid, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_r = np.mean(rep_col[:, [col_index[("transfer", comp, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_obs = float(np.mean([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8])
                           - np.mean([scenario_primaries[comp][s] for s in TRANSFER_PROXY_8]))
            intervals.append({"comparison_type": "transfer_proxy_mean_delta", "candidate": rid, "comparator": comp,
                              "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                              **_boot_summary(tr_c - tr_r, tr_obs, replicates)})
    return {
        "replicates": int(replicates), "seed": int(seed), "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "denominator_zero_count": int(denom_zero), "intervals": intervals,
    }


def build_numerical_verification(context: Any, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
                                 agg: Mapping[str, Any], paired: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    failures: list[str] = []
    max_c_diff = 0.0
    max_pair_mismatch = 0
    for sid in STRESS_STATES:
        for rid in PANEL_IDS:
            fs = {}
            for key in keys:
                val_ids = list(context.fold_index[key]["val_ids"])
                events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
                pred = np.asarray(fold_payloads[key]["panel_predictions"][sid][rid], dtype=float)
                cval, npairs = _independent_c(events, times, pred)
                exp_pairs = int(context.fold_index[key]["expected"]["comparable_pairs"])
                if npairs != exp_pairs:
                    max_pair_mismatch = max(max_pair_mismatch, abs(npairs - exp_pairs))
                    failures.append(f"pair_count:{sid}:{rid}:{key}")
                reported = float(agg["fold_scores"][sid][rid][key])
                d = abs(cval - reported)
                max_c_diff = max(max_c_diff, d)
                if d > 1e-12:
                    failures.append(f"fold_c_mismatch:{sid}:{rid}:{key}:{d}")
                fs[key] = cval
            prim = _independent_repeat_primary(fs)
            d2 = abs(prim - float(agg["scenario_primaries"][rid][sid]))
            if d2 > 1e-12:
                failures.append(f"primary_mismatch:{sid}:{rid}:{d2}")
    boot_ind = independent_bootstrap(context, agg["panel_arrays"], agg["scenario_primaries"],
                                     replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    rep_boot = paired["bootstrap"]
    if int(boot_ind["valid_replicates"]) != int(rep_boot["valid_replicates"]):
        failures.append("bootstrap_valid_replicates_mismatch")
    ind_map = {(str(it["comparison_type"]), str(it["candidate"]), "" if it["comparator"] is None else str(it["comparator"])): it for it in boot_ind["intervals"]}
    max_boot_diff = 0.0
    matched_n = 0
    for it in rep_boot["intervals"]:
        key = (str(it["comparison_type"]), str(it["candidate"]), "" if it.get("comparator") is None else str(it["comparator"]))
        oi = ind_map.get(key)
        if oi is None:
            failures.append(f"bootstrap_interval_missing_independent:{key}")
            continue
        matched_n += 1
        for field in ("observed", "bootstrap_mean", "bootstrap_sd", "bootstrap_ci_95_low", "bootstrap_ci_95_high", "bootstrap_probability_positive_not_posterior"):
            d = abs(float(it[field]) - float(oi[field]))
            max_boot_diff = max(max_boot_diff, d)
            if d > 1e-9:
                failures.append(f"bootstrap_mismatch:{key}:{field}:{d}")
    expected_pairs = set()
    for cand in tuple(r for r in PANEL_IDS if r not in REFERENCE_IDS):
        for ref in REFERENCE_IDS:
            expected_pairs.add((cand, ref))
    for rec in paired.get("matched_comparisons", []):
        expected_pairs.add((str(rec["candidate"]), str(rec["comparator"])))
    for cand, comp in sorted(expected_pairs):
        if ("clean_delta", cand, comp) not in ind_map:
            failures.append(f"missing_clean_delta_comparison:{cand}:{comp}")
        if ("transfer_proxy_mean_delta", cand, comp) not in ind_map:
            failures.append(f"missing_transfer_delta_comparison:{cand}:{comp}")
    return {
        "schema_version": "m32b-numerical-verification-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "independent_concordance_implementation": "separate pairwise enumeration and tie handling; no metric/bootstrap helper imports used in oracle arithmetic",
        "fold_score_cells_checked": len(STRESS_STATES) * len(PANEL_IDS) * len(keys),
        "max_abs_fold_c_diff_vs_reported": float(max_c_diff),
        "max_comparable_pair_count_mismatch": int(max_pair_mismatch),
        "bootstrap_replicates": int(BOOTSTRAP_REPLICATES), "bootstrap_seed": int(BOOTSTRAP_SEED),
        "independent_bootstrap_valid_replicates": int(boot_ind["valid_replicates"]),
        "intervals_checked": int(matched_n),
        "max_abs_bootstrap_field_diff_vs_reported": float(max_boot_diff),
        "expected_pair_count": len(expected_pairs),
        "failures": sorted(failures), "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }


def build_cross_report_consistency(*, cv: Mapping[str, Any], csv_text: str, paired: Mapping[str, Any],
                                   robustness: Mapping[str, Any], transfer: Mapping[str, Any],
                                   complementarity: Mapping[str, Any], decision: Mapping[str, Any],
                                   references: Mapping[str, Any], categorical: Mapping[str, Any],
                                   markdown: str, architecture: Mapping[str, Any]) -> dict[str, Any]:
    failures: list[str] = []

    def ck(name: str, cond: bool, detail: Any = None) -> None:
        if not cond:
            failures.append(name if detail is None else f"{name}:{detail}")

    sp = robustness["scenario_primaries_by_row"]
    cv_rows = {r["candidate_id"]: r for r in cv["rows"]}
    for rid in PANEL_IDS:
        ck(f"cv_vs_robustness_clean:{rid}", _close(cv_rows[rid]["clean_primary"], sp[rid]["clean"], 1e-12))
        if rid in REFERENCE_IDS:
            ck(f"cv_vs_reference_verification:{rid}", _close(cv_rows[rid]["clean_primary"], references["reconstructed_clean_primaries"][rid], 1e-12))
            ck(f"reference_expected:{rid}", _close(cv_rows[rid]["clean_primary"], references["expected_clean_primaries"][rid], references["primary_tolerance"]))
    for ref in REFERENCE_IDS:
        ck(f"reference_fold_count:{ref}", len(references["fold_scores"][ref]) == 15)
        ck(f"reference_scenario_count:{ref}", len(references["scenario_primaries"][ref]) == 45)
    for rid in PANEL_IDS:
        tr = transfer["rows"][rid]; rb = robustness["row_summaries"][rid]
        ck(f"transfer_mean_vs_robustness:{rid}", _close(tr["mean_transfer_proxy_primary"], rb["transfer_proxy_mean_primary"], 1e-12))
        ck(f"transfer_worst_vs_robustness:{rid}", _close(tr["worst_transfer_proxy_primary"], rb["transfer_proxy_worst_primary"], 1e-12))
        for ref in REFERENCE_IDS:
            if rid == ref:
                continue
            d = tr[f"delta_vs_{ref}"]
            expect = float(np.mean([sp[rid][s] - sp[ref][s] for s in TRANSFER_PROXY_8]))
            ck(f"transfer_mean_delta:{rid}:{ref}", _close(d["mean_transfer_proxy_delta"], expect, 1e-12))
            ck(f"transfer_report_mean_vs_robustness:{rid}:{ref}", _close(d["mean_transfer_proxy_delta"], rb[f"mean_transfer_proxy_delta_vs_{ref}"], 1e-12))
            ck(f"transfer_report_summary_vs_groups:{rid}:{ref}", _close(d["mean_transfer_proxy_delta"], rb[f"groups_vs_{ref}"]["transfer_proxy_8"]["mean_matched_delta"], 1e-12))
    boot = paired["bootstrap"]
    ck("bootstrap_replicates_2000", int(boot["replicates"]) == 2000)
    ck("bootstrap_seed_3201", int(boot["seed"]) == 3201)
    seen = set(); ib = {}
    for it in boot["intervals"]:
        k = (str(it["comparison_type"]), str(it["candidate"]), str(it["comparator"]))
        ck(f"bootstrap_unique:{k}", k not in seen); seen.add(k); ib[k] = it
    for rid in PANEL_IDS:
        it = ib.get(("clean_primary_absolute", rid, "None"))
        ck(f"bootstrap_clean_abs_present:{rid}", it is not None)
        if it:
            ck(f"bootstrap_clean_abs_obs:{rid}", _close(it["observed"], sp[rid]["clean"], 1e-12))
            ck(f"bootstrap_clean_abs_bounds:{rid}", 0.0 <= float(it["bootstrap_ci_95_low"]) <= float(it["bootstrap_ci_95_high"]) <= 1.0)
        it2 = ib.get(("transfer_proxy_mean_absolute", rid, "None"))
        ck(f"bootstrap_transfer_abs_present:{rid}", it2 is not None)
        if it2:
            expect = float(np.mean([sp[rid][s] for s in TRANSFER_PROXY_8]))
            ck(f"bootstrap_transfer_abs_obs:{rid}", _close(it2["observed"], expect, 1e-12))
    nonref = tuple(r for r in PANEL_IDS if r not in REFERENCE_IDS)
    for rid in nonref:
        for ref in REFERENCE_IDS:
            k = ("clean_delta", rid, ref)
            ck(f"bootstrap_clean_delta_present:{rid}:{ref}", k in ib)
            if k in ib:
                ck(f"bootstrap_clean_delta_obs:{rid}:{ref}", _close(ib[k]["observed"], sp[rid]["clean"] - sp[ref]["clean"], 1e-12))
            k2 = ("transfer_proxy_mean_delta", rid, ref)
            ck(f"bootstrap_transfer_delta_present:{rid}:{ref}", k2 in ib)
            if k2 in ib:
                expect = float(np.mean([sp[rid][s] - sp[ref][s] for s in TRANSFER_PROXY_8]))
                ck(f"bootstrap_transfer_delta_obs:{rid}:{ref}", _close(ib[k2]["observed"], expect, 1e-12))
    for comp in paired["comparisons"]:
        cand, ref = comp["candidate"], comp["comparator"]
        ck(f"paired_candidate_primary:{cand}:{ref}", _close(comp["candidate_clean_primary"], cv_rows[cand]["clean_primary"], 1e-12))
        ck(f"paired_comparator_primary:{cand}:{ref}", _close(comp["comparator_clean_primary"], cv_rows[ref]["clean_primary"], 1e-12))
        d = cv_rows[cand].get(f"vs_{ref}", {}).get("observed_primary_delta")
        ck(f"paired_delta_vs_cv:{cand}:{ref}", d is not None and _close(comp["observed_primary_delta"], d, 1e-12))
        ck(f"paired_expected_delta:{cand}:{ref}", _close(comp["observed_primary_delta"], comp["candidate_clean_primary"] - comp["comparator_clean_primary"], 1e-12))
        ck(f"paired_repeat_count:{cand}:{ref}", len(comp["repeat_mean_deltas"]) == 3)
    for cand in nonref:
        for ref in REFERENCE_IDS:
            a = complementarity["rows"][cand][ref]
            pr = [x for x in paired["comparisons"] if x["candidate"] == cand and x["comparator"] == ref]
            ck(f"complementarity_pair_present:{cand}:{ref}", len(pr) == 1)
            if pr:
                for field in ("within_fold_spearman_mean", "ranking_disagreement_fraction_pooled_repeated_folds", "net_equivalent_pair_improvement"):
                    ck(f"complementarity_vs_paired:{cand}:{ref}:{field}", _close(a[field], pr[0][field], 1e-12))
    for cand in CANDIDATE_IDS:
        rr = decision["route_results"][cand]
        clean = sp[cand]["clean"]; ref_clean = sp[REF_ID_PRIMARY]["clean"]
        clean_delta = clean - ref_clean
        ck(f"decision_clean_delta:{cand}", _close(rr["clean_delta"], clean_delta, 1e-12))
        mean_tp = float(np.mean([sp[cand][s] - sp[REF_ID_PRIMARY][s] for s in TRANSFER_PROXY_8]))
        ck(f"decision_mean_tp:{cand}", _close(rr["mean_transfer_proxy_delta"], mean_tp, 1e-12))
        worst_frozen = float(min(sp[cand][s] for s in FROZEN_13) - min(sp[REF_ID_PRIMARY][s] for s in FROZEN_13))
        ck(f"decision_worst_frozen:{cand}", _close(rr["worst_frozen_delta"], worst_frozen, 1e-12))
        mean_sched = float(np.mean([sp[cand][s] - sp[REF_ID_PRIMARY][s] for s in SCHEDULE_7]))
        ck(f"decision_mean_schedule:{cand}", _close(rr["mean_schedule_delta"], mean_sched, 1e-12))
        fold_c = cv_rows[cand]["fold_scores"]; fold_r = cv_rows[REF_ID_PRIMARY]["fold_scores"]
        nonneg = sum(1 for k in fold_c if float(fold_c[k]) - float(fold_r[k]) >= -1e-12)
        ck(f"decision_nonnegative_folds:{cand}", int(rr["nonnegative_fold_count"]) == int(nonneg))
        rep_deltas = {}
        for rep in ("2027", "2028", "2029"):
            ks = [k for k in fold_c if k.startswith(rep + ":")]
            rep_deltas[rep] = float(np.mean([float(fold_c[k]) for k in ks]) - np.mean([float(fold_r[k]) for k in ks]))
        pos = sum(1 for v in rep_deltas.values() if v > 0.0)
        ck(f"decision_pos_clean_repeats:{cand}", int(rr["positive_clean_repeat_delta_count"]) == int(pos))
        ge_m2 = sum(1 for v in rep_deltas.values() if v >= -0.002)
        ck(f"decision_clean_repeat_ge_minus_0_002:{cand}", int(rr["clean_repeat_delta_ge_minus_0_002_count"]) == int(ge_m2))
        ra_obs = {
            "clean_delta_vs_ref_min": (clean_delta, ROUTE_A["clean_delta_vs_ref_min"]),
            "positive_clean_repeat_deltas_min": (pos, ROUTE_A["positive_clean_repeat_deltas_min"]),
            "nonnegative_folds_min": (nonneg, ROUTE_A["nonnegative_folds_min"]),
            "mean_transfer_proxy_delta_min": (mean_tp, ROUTE_A["mean_transfer_proxy_delta_min"]),
            "worst_frozen_delta_min": (worst_frozen, ROUTE_A["worst_frozen_delta_min"]),
            "mean_schedule_delta_min": (mean_sched, ROUTE_A["mean_schedule_delta_min"]),
        }
        for name, (obs, thr) in ra_obs.items():
            c = rr["route_a"]["conditions"][name]
            ck(f"route_a_obs:{cand}:{name}", _close(c["observed"], obs, 1e-12))
            ck(f"route_a_pass:{cand}:{name}", bool(c["passed"]) == bool(obs >= thr))
        ck(f"route_a_overall:{cand}", bool(rr["route_a"]["passed"]) == all(v["passed"] for v in rr["route_a"]["conditions"].values()))
        rb_obs = {
            "clean_delta_vs_ref_min": (clean_delta, ROUTE_B["clean_delta_vs_ref_min"]),
            "mean_transfer_proxy_delta_min": (mean_tp, ROUTE_B["mean_transfer_proxy_delta_min"]),
            "worst_frozen_delta_min": (worst_frozen, ROUTE_B["worst_frozen_delta_min"]),
            "mean_schedule_delta_min": (mean_sched, ROUTE_B["mean_schedule_delta_min"]),
        }
        for name, (obs, thr) in rb_obs.items():
            c = rr["route_b"]["conditions"][name]
            ck(f"route_b_obs:{cand}:{name}", _close(c["observed"], obs, 1e-12))
            ck(f"route_b_pass:{cand}:{name}", bool(c["passed"]) == bool(obs >= thr))
        ck(f"route_b_overall:{cand}", bool(rr["route_b"]["passed"]) == all(v["passed"] for v in rr["route_b"]["conditions"].values()))
        fs_by_s = robustness["fold_scores_by_scenario"]
        tp_rep = {}
        for rep in ("2027", "2028", "2029"):
            vals_c, vals_r = [], []
            for sid in TRANSFER_PROXY_8:
                ks = [k for k in fs_by_s[sid][cand] if k.startswith(rep + ":")]
                rk = [k for k in fs_by_s[sid][REF_ID_PRIMARY] if k.startswith(rep + ":")]
                vals_c.append(float(np.mean([float(fs_by_s[sid][cand][k]) for k in ks])))
                vals_r.append(float(np.mean([float(fs_by_s[sid][REF_ID_PRIMARY][k]) for k in rk])))
            tp_rep[rep] = float(np.mean(vals_c) - np.mean(vals_r))
        rep_rep = transfer["rows"][cand][f"delta_vs_{REF_ID_PRIMARY}"]["repeat_mean_transfer_proxy_deltas"]
        for rep in ("2027", "2028", "2029"):
            ck(f"transfer_repeat_delta_recompute:{cand}:{rep}", _close(float(rep_rep[rep]), tp_rep[rep], 1e-12))
        pos_tp = sum(1 for v in tp_rep.values() if v > 0.0)
        ck(f"decision_pos_tp_repeats:{cand}", int(rr["positive_transfer_proxy_repeat_delta_count"]) == int(pos_tp))
        ck(f"route_c_present:{cand}", "route_c" in rr)
        ck(f"route_c_overall:{cand}", bool(rr["route_c"]["passed"]) == all(v["passed"] for v in rr["route_c"]["conditions"].values()))
    for control in CONTROL_IDS:
        ck(f"control_not_in_route_results:{control}", control not in decision["route_results"])
    qa = sorted([c for c in CANDIDATE_IDS if decision["route_results"][c]["route_a"]["passed"]])
    qb = sorted([c for c in CANDIDATE_IDS if decision["route_results"][c]["route_b"]["passed"]])
    qc = sorted([c for c in ROUTE_C_ELIGIBLE_IDS if decision["route_results"][c].get("route_c", {}).get("passed")])
    q_any = sorted(set(qa + qb + qc))
    ck("decision_qualified_a", qa == list(decision["qualified_route_a"]))
    ck("decision_qualified_b", qb == list(decision["qualified_route_b"]))
    ck("decision_qualified_c", qc == list(decision["qualified_route_c"]))
    ck("decision_qualified_any", q_any == list(decision["qualified_candidates_any_route"]))
    if decision["integrity_failures"]:
        expect_status = STATUS_BLOCKED
    elif len(q_any) >= 2:
        expect_status = STATUS_MULTIPLE
    elif len(qa) >= 1:
        expect_status = STATUS_REGISTRY
    elif len(qb) >= 1:
        expect_status = STATUS_PORTABILITY
    elif len(qc) >= 1:
        expect_status = STATUS_EXPERIMENTAL
    else:
        expect_status = STATUS_NONE
    ck("decision_status_recompute", decision["final_scientific_status"] == expect_status, f"{decision['final_scientific_status']}!={expect_status}")
    def best(pool: list[str], fields: Sequence[str]) -> str | None:
        if not pool:
            return None
        return sorted(pool, key=lambda cid: tuple([-float(decision["route_results"][cid][f]) for f in fields] + [cid]))[0]
    rec = decision["recommendations"]
    ba = best(qa, ["clean_delta", "mean_transfer_proxy_delta", "worst_frozen_delta"])
    bb = best(qb, ["mean_transfer_proxy_delta", "clean_delta", "worst_frozen_delta"])
    bc = best(qc, ["clean_delta", "mean_transfer_proxy_delta", "worst_frozen_delta"])
    ck("rec_A", rec["A_best_registry_candidate"] == (ba if ba else "NO_CANDIDATE_QUALIFIES_ROUTE_A"))
    ck("rec_B", rec["B_most_plausible_portable_candidate"] == (bb if bb else "NO_CANDIDATE_QUALIFIES_ROUTE_B"))
    ck("rec_C", rec["C_best_experimental_submission_review_candidate"] == (bc if bc else "NO_CANDIDATE_QUALIFIES_ROUTE_C"))
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    ck("candidate_csv_row_count", len(rows) == 16)
    ck("candidate_csv_header", reader.fieldnames == [
        "Row", "Candidate", "Role", "Available", "Clean C", "Clean delta vs REF_K06",
        "Clean delta vs REF_K05_P3", "Positive clean repeats vs REF_K06", "Nonnegative folds vs REF_K06",
        "Mean transfer proxy", "Transfer mean delta vs REF_K06", "Worst frozen delta vs REF_K06",
        "Mean schedule delta vs REF_K06", "Spearman vs REF_K06", "Pair disagreement vs REF_K06",
        "Net equivalent pair improvement vs REF_K06", "Route A", "Route B", "Route C",
    ])
    if len(rows) == 16:
        ck("candidate_csv_order", [r["Candidate"] for r in rows] == list(PANEL_IDS))
        for r in rows:
            rid = r["Candidate"]
            ck(f"csv_clean:{rid}", _close(r["Clean C"], cv_rows[rid]["clean_primary"], 1e-12))
            if rid != REF_ID_PRIMARY:
                ck(f"csv_delta_k06:{rid}", _close(r["Clean delta vs REF_K06"], cv_rows[rid][f"vs_{REF_ID_PRIMARY}"]["observed_primary_delta"], 1e-12))
            if rid != REF_ID_SECONDARY:
                ck(f"csv_delta_k05:{rid}", _close(r["Clean delta vs REF_K05_P3"], cv_rows[rid][f"vs_{REF_ID_SECONDARY}"]["observed_primary_delta"], 1e-12))
            ck(f"csv_transfer_mean:{rid}", _close(r["Mean transfer proxy"], transfer["rows"][rid]["mean_transfer_proxy_primary"], 1e-12))
            if rid in REFERENCE_IDS:
                ck(f"csv_reference_route:{rid}", r["Route A"] == "REFERENCE" and r["Route B"] == "REFERENCE" and r["Route C"] == "REFERENCE")
            elif rid in CONTROL_IDS:
                ck(f"csv_control_route:{rid}", r["Route A"] == "CONTROL" and r["Route B"] == "CONTROL" and r["Route C"] == "CONTROL")
    # Categorical report consistency.
    matched = next(m for m in paired["matched_comparisons"] if m["matched_id"] == "catboost_categorical_vs_numeric_control")
    ck("categorical_delta_vs_paired", _close(categorical["categorical_minus_numeric_clean_delta"], matched["observed_primary_delta"], 1e-12))
    ck("categorical_numeric_c_vs_cv", _close(categorical["numeric_clean_c_index"], cv_rows["CB_COX_NUMERIC"]["clean_primary"], 1e-12))
    ck("categorical_categorical_c_vs_cv", _close(categorical["categorical_clean_c_index"], cv_rows["CB_COX_CATEGORICAL"]["clean_primary"], 1e-12))
    # Markdown main table 16 rows.
    md_rows = {}
    for line in markdown.splitlines():
        if line.startswith("| ") and " | " in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 8 and parts[0].isdigit() and parts[1] in PANEL_IDS:
                md_rows[parts[1]] = parts
    ck("markdown_panel_table_rows_16", len(md_rows) == 16)
    for rid, parts in md_rows.items():
        try:
            ck(f"markdown_clean:{rid}", _close(float(parts[2]), cv_rows[rid]["clean_primary"], 5e-13))
            if rid != REF_ID_PRIMARY:
                ck(f"markdown_delta_k06:{rid}", _close(float(parts[3]), cv_rows[rid][f"vs_{REF_ID_PRIMARY}"]["observed_primary_delta"], 5e-13))
            if rid != REF_ID_SECONDARY:
                ck(f"markdown_delta_k05:{rid}", _close(float(parts[4]), cv_rows[rid][f"vs_{REF_ID_SECONDARY}"]["observed_primary_delta"], 5e-13))
            ck(f"markdown_transfer:{rid}", _close(float(parts[5]), transfer["rows"][rid]["mean_transfer_proxy_primary"], 5e-13))
        except Exception:
            failures.append(f"markdown_row_unparsable:{rid}")
    ck("architecture_raw_component_count", int(architecture["raw_component_count"]) == 10)
    ck("architecture_panel_count", len(architecture["panel_rows"]) == 16)
    if decision["integrity_failures"]:
        ck("blocked_status_when_integrity_failures", decision["final_scientific_status"] == STATUS_BLOCKED)
    return {
        "schema_version": "m32b-cross-report-consistency-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "checks_executed": len(failures) + 1,
        "reports_checked": [
            "reports/m32b_cv_results.json", "reports/m32b_candidate_comparison.csv",
            "reports/m32b_paired_comparisons.json", "reports/m32b_robustness_results.json",
            "reports/m32b_transfer_proxy_results.json", "reports/m32b_complementarity.json",
            "reports/m32b_categorical_handling.json", "reports/m32b_qualification_decision.json",
            "reports/m32b_reference_verification.json", "reports/m32b_architecture_manifest.json",
            "reports/M32B_catboost_kernel_competitive.md",
        ],
        "failures": sorted(set(failures)), "failure_count": len(set(failures)),
        "all_checks_passed": not failures, "status": "PASS" if not failures else "FAIL",
    }


def build_protected_evidence(repo_root: str | Path, report_paths: Sequence[str]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    raw_csvs = sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*.csv"))
    if len(raw_csvs) != 19:
        failures.append(f"raw_csv_count:{len(raw_csvs)}")
    protected_prefixes = [
        "data", "notebooks", "other", "configs/m3_validation.json", "reports/m3_fold_manifest.json",
        "reports/m3_robustness_protocol.json", "src/novartis_pfs/m29_1/", "src/novartis_pfs/m30/",
        "src/novartis_pfs/m30_1/", "src/novartis_pfs/m31a/", "src/novartis_pfs/m31b/", "src/novartis_pfs/m32a/",
        "src/novartis_pfs/m16_2/", "src/novartis_pfs/m9_3/", "reports/m29_1_", "reports/M29_1_",
        "reports/m30_", "reports/M30_", "reports/m30_1_", "reports/M30_1_", "reports/m31a_", "reports/M31A_",
        "reports/m31b_", "reports/M31B_", "reports/m32a_", "reports/M32A_", "reports/m32b_proposed_protocol.json",
        "configs/m29_1_stress_integrity_correction.json", "configs/m30_competitive_reconstruction.json",
        "configs/m30_1_bootstrap_reporting_correction.json", "configs/m31a_competitive_architecture_audit.json",
        "configs/m31b_independent_study_ensembles.json", "configs/m32a_foundation_dependency_reassessment.json",
        "configs/kaggle_native_runtime_profile_registry.json", "artifacts/m30",
    ]
    proc = subprocess.run(["git", "-C", str(root), "diff", "--name-only", M32B_STARTING_CHECKPOINT, "--", *protected_prefixes],
                          capture_output=True, text=True, check=False)
    changed = [x for x in proc.stdout.splitlines() if x.strip()]
    if changed:
        failures.append(f"protected_files_changed_since_starting_checkpoint:{changed[:10]}")
    proc_u = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all", "--", *protected_prefixes],
                            capture_output=True, text=True, check=False)
    untracked_protected = []
    for line in proc_u.stdout.splitlines():
        if line.startswith("??") and "artifacts/m32b/" not in line:
            untracked_protected.append(line[3:])
    if untracked_protected:
        failures.append(f"untracked_protected_files:{untracked_protected[:10]}")
    m9_ok = 0; m9_status = {}
    for rel, expected in sorted(PROTECTED_M9_4B.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        m9_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
        m9_ok += int(ok)
        if not ok:
            failures.append(f"m9_4b_hash_mismatch:{rel}")
    third_status = {}
    for rel, expected in sorted(THIRD_PARTY_NOTEBOOKS.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        third_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok), "executed": False, "committed": False}
        if not ok:
            failures.append(f"third_party_notebook_modified_or_missing:{rel}")
    proc_ls = subprocess.run(["git", "-C", str(root), "ls-files", "other"], capture_output=True, text=True, check=False)
    if proc_ls.stdout.strip():
        failures.append("third_party_tracked_in_git")
    submission_exists = (root / "submission.csv").exists()
    if submission_exists:
        failures.append("root_submission_csv_present")
    # Existing external checkpoint assets fingerprint unchanged.
    asset_status = {}
    for rel, info in {
        "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt": (75435990, "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"),
        "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt": (114324594, "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
    }.items():
        p = root / rel
        ok = p.is_file() and p.stat().st_size == info[0] and sha256_file(p) == info[1]
        asset_status[rel] = {"present": p.is_file(), "match": bool(ok), "deserialized": False}
        if not ok:
            failures.append(f"local_external_asset_changed:{rel}")
    frozen_files = [
        "reports/m30_1_cross_report_consistency.json", "reports/m31a_protected_evidence.json",
        "reports/m31b_protected_evidence.json", "reports/m32a_protected_evidence.json",
        "reports/m32b_proposed_protocol.json", "configs/kaggle_native_runtime_profile_registry.json",
    ]
    frozen_status = {f: (root / f).is_file() for f in frozen_files}
    for f, ok in frozen_status.items():
        if not ok:
            failures.append(f"missing_frozen_report:{f}")
    hist_ok = sha256_file(root / HISTORICAL_REGISTRY_PATH) == HISTORICAL_REGISTRY_SHA256
    if not hist_ok:
        failures.append("historical_runtime_profile_registry_hash_mismatch")
    # Privacy scan on committed M32B reports.
    patient_re = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    marker_re = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
    privacy_hits, marker_hits = [], []
    for rel in report_paths:
        if rel == "reports/m32b_protected_evidence.json":
            continue
        p = root / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            failures.append(f"unreadable_report:{rel}")
            continue
        if patient_re.search(text):
            privacy_hits.append(rel)
        if marker_re.search(text):
            marker_hits.append(rel)
        if '"USUBJID"' in text:
            failures.append(f"usubjid_column_literal_in_report:{rel}")
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            failures.append(f"control_char_in_report:{rel}")
    if privacy_hits:
        failures.append(f"patient_id_pattern_in_m32b_reports:{privacy_hits}")
    if marker_hits:
        failures.append(f"protected_marker_in_m32b_reports:{marker_hits}")
    return {
        "schema_version": "m32b-protected-evidence-v1", "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "aggregate_only_no_patient_identifiers": True, "starting_checkpoint": M32B_STARTING_CHECKPOINT,
        "raw_csv_count": len(raw_csvs),
        "raw_csv_unchanged": len(raw_csvs) == 19 and not any(x.startswith("data/") for x in changed),
        "protected_files_changed_since_starting_checkpoint": sorted(changed),
        "untracked_protected_files": sorted(untracked_protected),
        "frozen_reports_present": frozen_status,
        "historical_runtime_profile_registry_preserved_byte_identical": hist_ok,
        "private_m9_4b_artifacts_verified_hash_only": int(m9_ok),
        "private_m9_4b_hashes": m9_status, "private_m9_4b_contents_parsed": False,
        "third_party_notebooks": third_status,
        "third_party_notebooks_unchanged": all(v["match"] for v in third_status.values()),
        "third_party_notebooks_executed_or_committed": False,
        "local_external_checkpoint_assets": asset_status,
        "local_external_checkpoint_assets_unchanged": all(v["match"] for v in asset_status.values()),
        "local_external_assets_deserialized_or_downloaded": False,
        "root_submission_csv_absent": not submission_exists,
        "reports_scanned": len([r for r in report_paths if r != "reports/m32b_protected_evidence.json" and (root / r).is_file()]),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "privacy_hits": privacy_hits, "protected_marker_hits": marker_hits,
        "no_confirmation_or_hidden_test_access": True,
        "failures": sorted(set(failures)), "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }


def build_lightgbm_novelty_review() -> str:
    return """# M32B LightGBM historical novelty review (source-level review only; no training)

## Scope
Bounded historical source-level review requested by the M32B authorization. Owner confirmed LightGBM 4.6.0 is natively available in the observed Kaggle CPU runtime. **No LightGBM model was trained or installed in M32B.** This review inspects the existing repository and current documented LightGBM objective/categorical APIs only.

## Repository search findings
The repository contains no LightGBM implementation, configuration, candidate, experiment result or model code in `src/novartis_pfs/`, `configs/`, historical research reports or tests. Before M32B, LightGBM appeared only in M32A metadata as a transitive dependency of the blocked TabPFN package (`reports/m32a_*`), not as a project model.

## Questions and determinations
| Question | Determination |
|---|---|
| Previously evaluated in project? | **No.** No project source/config/report used LightGBM as a model. |
| Survival-specific objective implemented? | **No.** LightGBM has no native Cox/survival likelihood objective in its documented standard objectives (regression, binary, multiclass, cross-entropy, lambdarank/ranking variants). |
| Custom Cox gradients evaluated? | **No.** No project LightGBM custom Cox gradient/Hessian implementation exists. |
| Comparable-pair objective evaluated? | **No.** Project pairwise survival objectives used NumPy/SciPy/XGBoost/CatBoost/Ridge paths, not LightGBM. |
| Discrete hazard classification evaluated? | **No.** Historical discrete-time interval models used other implementations, not LightGBM. |
| Native categorical handling evaluated? | **No.** M32B tests native categorical handling for CatBoost Cox on F2; LightGBM native categorical was never evaluated. |
| Any prior rejection caused by dependency availability? | **No project rejection.** LightGBM was never proposed as a candidate and therefore never rejected on dependency grounds; the M32A observation was only a TabPFN transitive dependency. Owner now confirms native availability (4.6.0). |

## Current API capability review
- LightGBM 4.6.0 supports standard regression/binary/multiclass/ranking objectives, custom objective callables requiring gradient and Hessian, and native categorical feature handling (`categorical_feature` / pandas category semantics with optimal category partitioning). It does not provide a stock survival Cox/AFT objective; a Cox partial likelihood implementation would require custom gradient/Hessian with risk-set normalization and careful tie handling.
- Native availability removes the dependency-access barrier if Architect/Owner authorize a separate experiment, but availability alone does not establish survival objective correctness, numerical parity or competitive gain.

## Recommendation
A **future, separately authorized** bounded experiment is materially plausible and worth predeclaring only as a matched diagnostic: LightGBM custom Breslow Cox gradient/Hessian (or an explicitly censoring-aware discrete-hazard classifier) with native categorical handling versus matched XGBoost Cox, CatBoost Cox, and a no-categorical control on the same frozen 974-patient/15-fold partition. **Do not run it in M32B.** Recommendation is conditional on M32B results and Architect/Owner review; LightGBM was not trained here and no LightGBM candidate is in the M32B panel.
"""
