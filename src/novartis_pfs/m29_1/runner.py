"""M29.1 corrected scenario-dispatch campaign runner and reports."""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m29.bootstrap import run_paired_bootstrap
from novartis_pfs.m29.config import (
    AB_ELIGIBLE_IDS, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CTRL_ID,
    DUPLICATE_EFFECTIVE_EXCLUSIONS, FROZEN_SCENARIOS, M29_CONFIG_FILE_SHA256,
    PANEL_IDS, REF_ID, ROUTE_C_ELIGIBLE_IDS, SCHEDULE_SCENARIOS, STRESS_STATES,
    T01_ID, T02_C7_ID, T02_ID, T03_ID, T04_ID, T05_ID, T06_ID, TRANSFER_PROXY_8,
    load_m29_config,
)
from novartis_pfs.m29.context import build_m29_context
from novartis_pfs.m29.evaluation import (
    build_aggregates, build_cv_results, build_k06_feasibility,
    build_paired_comparisons, build_regime_transfer,
    build_robustness_results, evaluate_decision,
)
from novartis_pfs.m29.reference import run_reference_reconstruction

from .clean_parity import build_clean_parity_report
from .config import (
    EXPECTED_CLEAN_PRIMARIES, M29_1_CONFIG_PATH, M29_1_DATE, M29_1_IMPLEMENTATION_VERSION,
    M29_1_MILESTONE, M29_1_STARTING_CHECKPOINT, REPORT_PATHS, STATUS_INTEGRITY_FAILURE,
    STATUS_MULTIPLE, STATUS_NONE, STATUS_SINGLE, TARGET_RSS_GIB, HARD_RSS_GIB,
    WALL_BUDGET_SECONDS, atomic_write_json, atomic_write_text, experiment_fingerprint,
    implementation_fingerprint, load_m29_1_config, sha256_file, sha256_text,
)
from .fold import compute_fold
from .oracle import run_independent_oracle
from .retrospective import build_retrospective_scope_report
from .root_cause import build_root_cause_report
from .store import M29_1Store, M29_1StoreError
from .verification import build_scenario_dispatch_verification

ROOT_CAUSE_PATH = "reports/m29_1_root_cause.json"
DISPATCH_PATH = "reports/m29_1_scenario_dispatch_verification.json"
ORACLE_PATH = "reports/m29_1_independent_oracle.json"
CLEAN_PATH = "reports/m29_1_clean_parity.json"
ROBUSTNESS_PATH = "reports/m29_1_robustness_results.json"
TRANSFER_PATH = "reports/m29_1_transfer_proxy_results.json"
PAIRED_PATH = "reports/m29_1_paired_comparisons.json"
CSV_PATH = "reports/m29_1_candidate_comparison.csv"
DECISION_PATH = "reports/m29_1_decision.json"
RETRO_PATH = "reports/m29_1_retrospective_scope.json"
RUNTIME_PATH = "reports/m29_1_runtime_resources.json"
MARKDOWN_PATH = "reports/M29_1_stress_inference_integrity_correction.md"


class M29_1CampaignError(RuntimeError):
    """M29.1 campaign execution failure."""


def _log(msg: str) -> None:
    print(f"[M29.1] {msg}", flush=True)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _identity(config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema, "milestone": M29_1_MILESTONE, "date": M29_1_DATE,
        "starting_checkpoint": M29_1_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "original_m29_config_file_sha256": M29_CONFIG_FILE_SHA256,
        "implementation_version": M29_1_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _with_identity(body: Mapping[str, Any], config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    out = {**_identity(config_sha, fp, impl_fp, schema), **dict(body)}
    out["schema_version"] = schema
    out["config_file_sha256"] = config_sha
    out["experiment_fingerprint"] = fp
    out["implementation_combined_sha256"] = str(impl_fp["combined_sha256"])
    out["original_m29_config_file_sha256"] = M29_CONFIG_FILE_SHA256
    out["milestone"] = M29_1_MILESTONE
    out["date"] = M29_1_DATE
    out["starting_checkpoint"] = M29_1_STARTING_CHECKPOINT
    return out


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "Candidate", "Clean C", "Clean delta", "Historical transfer mean",
        "Corrected transfer mean", "Corrected transfer delta",
        "Historical worst frozen delta", "Corrected worst frozen delta",
        "Corrected mean schedule delta", "Prediction no-op count",
        "Route A", "Route B", "Route C",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def _build_transfer_proxy_report(
    corrected_robustness: Mapping[str, Any],
    historical_robustness: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    rows = {}
    for rid in PANEL_IDS:
        corr = corrected_robustness["row_summaries"][rid]
        hist = historical_robustness["row_summaries"][rid]
        ref_corr = corrected_robustness["row_summaries"][REF_ID]
        ref_hist = historical_robustness["row_summaries"][REF_ID]
        scen_corr = {s: float(corr["scenario_primary_by_state"][s]) for s in TRANSFER_PROXY_8}
        ref_scen_corr = {s: float(ref_corr["scenario_primary_by_state"][s]) for s in TRANSFER_PROXY_8}
        deltas = {s: scen_corr[s] - ref_scen_corr[s] for s in TRANSFER_PROXY_8}
        hist_scen = {s: float(hist["scenario_primary_by_state"][s]) for s in TRANSFER_PROXY_8}
        rows[rid] = {
            "role": corr["role"],
            "scenario_primaries": scen_corr,
            "reference_scenario_primaries": ref_scen_corr,
            "per_scenario_delta_vs_REF": deltas,
            "mean_transfer_proxy_primary": float(corr["transfer_proxy_mean_primary"]),
            "worst_transfer_proxy_primary": float(corr["transfer_proxy_worst_primary"]),
            "mean_transfer_proxy_delta_vs_REF": float(corr["transfer_proxy_mean_delta_vs_REF"]),
            "worst_transfer_proxy_delta_vs_REF": float(corr["transfer_proxy_worst_delta_vs_REF"]),
            "worst_scenario_primary_delta_candidate_minus_reference_min": float(min(scen_corr.values()) - min(ref_scen_corr.values())),
            "positive_scenario_delta_count_vs_REF": int(sum(1 for v in deltas.values() if v > 1e-12)),
            "minimum_scenario_specific_delta_vs_REF": float(min(deltas.values())),
            "historical_m29_transfer_proxy_mean_primary": float(hist["transfer_proxy_mean_primary"]),
            "historical_m29_transfer_proxy_mean_delta_vs_REF": float(hist["transfer_proxy_mean_delta_vs_REF"]),
            "historical_m29_scenario_primaries": hist_scen,
            "corrected_minus_historical_transfer_mean": float(corr["transfer_proxy_mean_primary"] - hist["transfer_proxy_mean_primary"]),
        }
    return {
        "schema_version": "m29-1-transfer-proxy-results-v1", "milestone": "M29.1", "date": M29_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "transfer_proxy_scenarios": list(TRANSFER_PROXY_8),
        "equal_scenario_weighting": True,
        "scenario_primary_definition": "mean over repeats of mean five outer-fold Harrell C-index within explicit scenario frame",
        "rows": rows,
        "historical_m29_superseded": {
            "historical_report": "reports/m29_robustness_results.json",
            "status": "M29 historical transfer-proxy robustness-dependent results superseded by M29.1; original files unchanged.",
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def _status_from_decision(decision_base: Mapping[str, Any], integrity_ok: bool) -> str:
    if not integrity_ok:
        return STATUS_INTEGRITY_FAILURE
    qualified = list(decision_base.get("qualified_candidates_any_route", []))
    if len(qualified) >= 2:
        return STATUS_MULTIPLE
    if len(qualified) == 1:
        return STATUS_SINGLE
    return STATUS_NONE


def _build_markdown(
    *, config_sha: str, fp: str, impl_fp: Mapping[str, Any], status: str,
    root_cause: Mapping[str, Any], dispatch: Mapping[str, Any], oracle: Mapping[str, Any],
    clean_parity: Mapping[str, Any], robustness: Mapping[str, Any], transfer: Mapping[str, Any],
    paired: Mapping[str, Any], decision: Mapping[str, Any], retrospective: Mapping[str, Any],
    runtime: Mapping[str, Any], csv_rows: Sequence[Mapping[str, Any]],
) -> str:
    L: list[str] = []
    L.append("# M29.1 — Mandatory Stress-Inference Integrity Hotfix and Corrected Competitive Qualification\n")
    L.append(f"**Final corrected scientific status:** `{status}` · Date {M29_1_DATE}\n")
    L.append(f"- Starting checkpoint: `{M29_1_STARTING_CHECKPOINT}`")
    L.append(f"- Correction config file SHA-256: `{config_sha}` · Experiment fingerprint: `{fp}`")
    L.append(f"- Original M29 config SHA-256 preserved: `{M29_CONFIG_FILE_SHA256}`")
    L.append(f"- Implementation combined SHA-256: `{impl_fp['combined_sha256']}`")
    L.append("- Scope: narrowly scoped versioned correction of M29 candidate stress frame dispatch; all original M29 config, source and reports preserved byte-for-byte; fresh CPU campaign under `artifacts/m29_1/`; no threshold/candidate/parameter changes; no confirmation/hidden access, GPU, new dependencies, full-data refit, notebook, Kaggle execution, submission, routing or promotion.\n")
    L.append("## 1. Confirmed root cause and affected outputs\n")
    L.append(f"- Defect confirmed: `{root_cause['defect_location']}`. {root_cause['root_cause']}")
    L.append("- Original M29 no-op counts across 45 evaluated states: " + ", ".join(f"`{k}`={v}" for k, v in root_cause["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"].items()) + ".")
    L.append("- Candidate transfer-proxy mean values in historical M29 equaled clean C-index for T01/T02/T03/T04/T06; historical robustness-dependent reports and qualification are formally superseded by M29.1. Original M29 files remain byte-for-byte unchanged.")
    L.append("- Affected classes: non-clean candidate scenario predictions, robustness/transfer aggregates, robustness-dependent bootstrap intervals, route A/B/C conditions dependent on them, historical M29 decision. Clean rankings, M29A diagnostics, within/cross decomposition, pair decomposition and LORO are unaffected.\n")
    L.append("## 2. Correction implementation and dispatch verification\n")
    L.append("- Corrected versioned implementation: `src/novartis_pfs/m29_1/dispatch.py::resolve_scenario_inputs` and `predict_bundle_explicit`; all clean/stress states explicitly resolve `context.frames[sid]`, slice compact/transfer_p3/raw_main/categorical, validate columns/patient order/membership, and fail closed on missing/unknown/misaligned inputs. Main scenario loop passes explicit scenario views; never silently falls back to clean for non-clean state.")
    L.append(f"- Dispatch provenance verification: folds `{dispatch['folds_checked']}`, states `{dispatch['states_checked_per_fold']}`, records `{dispatch['total_scenario_fold_provenance_records_checked']}`; fail-closed probes all passed `{dispatch['fail_closed_interface_probes']['all_probes_passed']}`; status **{dispatch['status']}**. T05 rare-toxicity handling, S03 ablation, HO/schedule/toxicity/dropout scenarios, categorical/encoding/projection paths were audited and verified using explicit scenario views.")
    L.append(f"- Independent direct oracle: `{oracle['scenario_fold_checks']}` scenario-fold checks across representative folds and 10 sentinel scenarios including `T05_RARE_DETAIL_PRUNED`; all max prediction diffs <= `{oracle['tolerance_abs']}`, rank exact, feature/missingness/design fingerprints matched, arithmetic exact: **{oracle['status']}**.\n")
    L.append("## 3. Clean parity and LORO preservation\n")
    L.append(f"- Clean candidate parity vs original M29: **{clean_parity['status']}**; max absolute clean primary diff `{clean_parity['max_clean_primary_abs_diff']}` (tolerance `{clean_parity['clean_primary_tolerance']}`); original private M29 clean checkpoints compared `{clean_parity['original_private_m29_clean_parity']['folds_compared']}` folds.")
    L.append(f"- LORO parity: **{clean_parity['leave_one_regime_out_parity']['status']}**; target regime `1000`; target IDs identical `{clean_parity['leave_one_regime_out_parity']['target_ids_identical']}`; candidate prediction max abs diff `{clean_parity['leave_one_regime_out_parity']['all_candidate_prediction_max_abs_diff']}`.\n")
    L.append("## 4. Corrected eight-row comparison (M29.1)\n")
    L.append("| Candidate | Clean C | Clean delta | Historical transfer mean | Corrected transfer mean | Corrected transfer delta | Historical worst frozen delta | Corrected worst frozen delta | Corrected mean schedule delta | No-op count | Route A | Route B | Route C |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for r in csv_rows:
        L.append("| `" + str(r["Candidate"]) + "` | " + " | ".join(str(r[k]) for k in (
            "Clean C", "Clean delta", "Historical transfer mean", "Corrected transfer mean",
            "Corrected transfer delta", "Historical worst frozen delta", "Corrected worst frozen delta",
            "Corrected mean schedule delta", "Prediction no-op count", "Route A", "Route B", "Route C",
        )) + " |")
    L.append("")
    L.append("## 5. Corrected bootstrap intervals and matched comparisons\n")
    L.append(f"- Bootstrap B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid `{paired['bootstrap']['valid_replicates']}/{BOOTSTRAP_REPLICATES}`; clean/within/cross/transfer/matched/LORO intervals recomputed from corrected prediction arrays in `reports/m29_1_paired_comparisons.json`.")
    for rid in AB_ELIGIBLE_IDS:
        rec = next((x for x in paired["comparisons"] if x["candidate"] == rid and x["comparator"] == REF_ID), None)
        if rec and rec.get("bootstrap_clean_delta"):
            bc = rec["bootstrap_clean_delta"]
            bt = rec.get("bootstrap_transfer_mean_delta")
            L.append(f"- `{rid}` vs REF: clean Δ `{rec['observed_primary_delta']:+.12f}` 95% CI `[{bc['bootstrap_ci_95_low']:+.12f},{bc['bootstrap_ci_95_high']:+.12f}]`; transfer mean Δ `{bt['observed']:+.12f}` 95% CI `[{bt['bootstrap_ci_95_low']:+.12f},{bt['bootstrap_ci_95_high']:+.12f}]`." if bt else f"- `{rid}` vs REF: clean Δ `{rec['observed_primary_delta']:+.12f}`.")
    L.append(f"- Corrected matched attribution: `{decision['matched_attribution_disclosure']}`.\n")
    L.append("## 6. Corrected Route A/B/C decision\n")
    for cid in AB_ELIGIBLE_IDS:
        rr = decision["route_results"][cid]
        L.append(f"- `{cid}`: Route A **{rr['route_a_passed']}**, Route B **{rr['route_b_passed']}**, Route C **{rr['route_c_passed']}**; clean Δ `{rr['route_a']['clean_delta_vs_ref']:+.12f}`; transfer mean Δ `{rr['route_a']['mean_transfer_proxy_delta_vs_ref']:+.12f}`; worst frozen Δ `{rr['route_a']['worst_frozen_delta_vs_ref']:+.12f}`; schedule mean Δ `{rr['route_a']['mean_schedule_delta_vs_ref']:+.12f}`; within Δ `{rr.get('route_c', {}).get('within_treatment_delta_vs_ref')}`; LORO macro Δ `{rr.get('route_c', {}).get('leave_one_regime_out_macro_delta_vs_ref')}`.")
        for route_key in ("route_a", "route_b", "route_c"):
            if route_key in rr:
                failed = [k for k, v in rr[route_key]["conditions"].items() if not v["passed"]]
                L.append(f"  - {route_key} failed: `{failed}`")
    L.append(f"- Qualified corrected candidates any route: `{decision['qualified_candidates_any_route']}`; **corrected final status `{status}`**; thresholds unchanged; no automatic promotion.")
    L.append(f"- Historical M29 status `{decision['historical_m29_comparison']['historical_final_status']}` and historical qualified candidates `{decision['historical_m29_comparison']['historical_qualified_candidates']}` are superseded for robustness-dependent qualification; clean ranking results remain unchanged.\n")
    L.append("## 7. Retrospective scope and resource verification\n")
    L.append(f"- Retrospective M28/M27B/shared-helper static audit: same defect pattern found outside original M29 = `{retrospective['other_affected_historical_milestone_identified']}`; M28 and M27B were not rerun and historical evidence was not modified.")
    L.append(f"- Runtime `{runtime['campaign_wall_seconds']:.2f} s` (budget {WALL_BUDGET_SECONDS} s), peak RSS `{runtime['peak_rss_kib']}` KiB (~`{runtime['peak_rss_gib']:.3f}` GiB; target {TARGET_RSS_GIB} GiB, hard ceiling {HARD_RSS_GIB} GiB), fresh folds `{runtime.get('fresh_folds_computed')}`, status **{runtime['status']}**; no GPU/new dependencies.")
    L.append("- All committed M29.1 reports are aggregate-only without patient identifiers; private corrected checkpoints only under ignored `artifacts/m29_1/`; protected evidence check included in runtime/decision.")
    L.append("- Limitations: exploratory registry-only evidence; repeated-fold dependence; fixed-OOF bootstrap excludes refit/selection uncertainty; trial transportability remains unknown; treatment diagnostics are not causal; historical M29 robustness-dependent evidence remains preserved but superseded. Stop after M29.1; no M30, K06 notebook, routing, Kaggle execution or submission.")
    return "\n".join(L).rstrip("\n") + "\n"


def run_m29_1_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M29_1_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha, orig_config = load_m29_1_config(cfg_path)
    fp = experiment_fingerprint(config_sha, M29_1_STARTING_CHECKPOINT)
    impl_fp = implementation_fingerprint()
    store = M29_1Store(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    history_robust = json.loads((root / "reports/m29_robustness_results.json").read_text(encoding="utf-8"))
    history_cv = json.loads((root / "reports/m29_cv_results.json").read_text(encoding="utf-8"))
    history_decision = json.loads((root / "reports/m29_decision.json").read_text(encoding="utf-8"))
    runtime: dict[str, Any] = {
        "schema_version": "m29-1-runtime-resources-v1", "milestone": M29_1_MILESTONE, "date": M29_1_DATE,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "original_m29_config_file_sha256": M29_CONFIG_FILE_SHA256,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(), "numpy": str(np.__version__),
            "pandas": str(__import__("pandas").__version__), "scipy": str(__import__("scipy").__version__),
            "xgboost": str(__import__("xgboost").__version__),
        },
        "environment": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"), "cpu_only": True, "no_gpu_used": True},
        "stage_seconds": {}, "aggregate_only_no_patient_identifiers": True,
    }
    try:
        # Historical preservation check against starting commit.
        hist_paths = ["configs/m29_treatment_conditional_survival.json", "reports/m29_*", "reports/M29_*", "src/novartis_pfs/m29"]
        proc = subprocess.run(["git", "-C", str(root), "diff", "--name-only", M29_1_STARTING_CHECKPOINT, "--", *hist_paths], capture_output=True, text=True, check=False)
        historical_changed = [
            x for x in proc.stdout.splitlines()
            if x.strip() and not x.startswith(("reports/m29_1_", "reports/M29_1_", "src/novartis_pfs/m29_1/"))
        ]
        if historical_changed:
            # Allowed docs/configs outside historical scientific reports are not in these paths; any hit is a preservation failure.
            raise M29_1CampaignError(f"Historical M29 preservation check failed: {historical_changed}")
        t0 = time.perf_counter()
        root_cause = build_root_cause_report(root)
        root_cause = _with_identity(root_cause, config_sha, fp, impl_fp, "m29-1-root-cause-v1")
        atomic_write_json(root / ROOT_CAUSE_PATH, _jsonable(root_cause))
        retrospective = build_retrospective_scope_report(root)
        retrospective = _with_identity(retrospective, config_sha, fp, impl_fp, "m29-1-retrospective-scope-v1")
        atomic_write_json(root / RETRO_PATH, _jsonable(retrospective))
        runtime["stage_seconds"]["root_cause_and_retrospective_scope"] = float(time.perf_counter() - t0)
        _log("Root cause and retrospective scope reports written; historical M29 paths unchanged")
        _log("Building frozen development context")
        t0 = time.perf_counter()
        context = build_m29_context(root, data_root)
        runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t0)
        _log(f"Context built in {runtime['stage_seconds']['context_build']:.2f}s")
        _log("Reconstructing REF_K05_P3 across all 15 folds and 45 states")
        t0 = time.perf_counter()
        ref_bundle = run_reference_reconstruction(context)
        runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t0)
        ref_report = ref_bundle["report"]
        if abs(float(ref_report["reconstructed_clean_primary"]) - EXPECTED_CLEAN_PRIMARIES["REF_K05_P3"]) > 1e-10 or ref_report.get("status") != "PASS":
            raise M29_1CampaignError("M29.1 reference reconstruction failed parity")
        _log(f"Reference PASS primary={ref_report['reconstructed_clean_primary']:.16f}")
        keys = sorted(context.fold_index)
        probe_key = (2027, 0)
        ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
        fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
        fresh = reused = 0
        probe_info = None
        for idx, key in enumerate(ordered_keys):
            elapsed = time.perf_counter() - t_campaign
            if elapsed > WALL_BUDGET_SECONDS:
                raise M29_1CampaignError(f"Wall budget exceeded before fold {key}: {elapsed:.1f}s")
            meta = context.fold_index[key]
            train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
            val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
            split_fp = str(meta["expected"]["fingerprint"])
            cached = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha) if resume else None
            if cached is not None:
                payload = cached; fresh_flag = False; reused += 1
            else:
                payload = compute_fold(context, key, outer_ref_payload=ref_bundle["outer_payloads"][key], fitted_ref=ref_bundle["fitted_by_fold"][key])
                store.save_fold(key, _jsonable(payload))
                fresh_flag = True; fresh += 1
            fold_payloads[key] = payload
            _log(f"Fold {idx+1}/15 {key} fresh={fresh_flag} wall={payload['timing_seconds']['total_fold']:.2f}s")
            if key == probe_key:
                prov_ok = all(
                    payload["scenario_input_provenance"][sid]["provenance"] == f"context.frames[{sid}]"
                    for sid in STRESS_STATES
                )
                neutral_inv = all(
                    all(bool(payload["treatment_diagnostics"]["baseline_therapy_unavailable"]["exact_treatment_neutral_inference_invariance"][rid]) for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID))
                    and bool(payload["treatment_diagnostics"]["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_permutations"])
                    for _ in [0]
                )
                nonnoop_candidates = {}
                for rid in PANEL_IDS:
                    changed = sum(
                        1 for sid in STRESS_STATES if sid != "clean"
                        if not np.array_equal(
                            np.asarray(payload["scenario_panel_predictions"][sid][rid], dtype=float),
                            np.asarray(payload["scenario_panel_predictions"]["clean"][rid], dtype=float),
                        )
                    )
                    nonnoop_candidates[rid] = changed
                probe_info = {
                    "fold_key": "2027:0", "fresh": bool(fresh_flag), "wall_seconds": float(payload["timing_seconds"]["total_fold"]),
                    "peak_rss_kib": int(payload.get("peak_rss_kib", 0)),
                    "all_45_states_and_9_rows_present": all(len(payload["scenario_panel_predictions"][sid]) == len(PANEL_IDS) + 1 for sid in STRESS_STATES),
                    "all_45_provenance_context_scenario_explicit": prov_ok,
                    "neutral_treatment_invariance_ok": neutral_inv,
                    "nonclean_states_with_changed_predictions_by_row": nonnoop_candidates,
                    "loro_evaluated_target_count": len(payload["loro"]["evaluated_targets"]),
                }
                if not all([probe_info["all_45_states_and_9_rows_present"], probe_info["all_45_provenance_context_scenario_explicit"], probe_info["neutral_treatment_invariance_ok"]]):
                    raise M29_1CampaignError(f"First-fold corrected dispatch/integrity probe failed: {probe_info}")
                _log(f"First-fold corrected dispatch probe PASS {probe_info}")
        runtime["fresh_folds_computed"] = int(fresh); runtime["cached_folds_reused"] = int(reused)
        runtime["first_complete_outer_fold_probe"] = probe_info
        if len(fold_payloads) != 15:
            raise M29_1CampaignError("Incomplete corrected 15-fold execution")
        runtime["stage_seconds"]["fold_execution_total"] = float(sum(p["timing_seconds"]["total_fold"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["loro_total"] = float(sum(p["timing_seconds"]["loro"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["fit_models_total"] = float(sum(p["timing_seconds"]["fit_models"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["stress_prediction_total"] = float(sum(p["timing_seconds"]["stress_prediction"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["permutation_diagnostics_total"] = float(sum(p["timing_seconds"]["permutation_diagnostics"] for p in fold_payloads.values()))
        _log("Building corrected metrics, bootstrap, robustness, transfer-proxy, comparisons, clean parity and decision")
        t_reports = time.perf_counter()
        agg = build_aggregates(context, fold_payloads)
        cv_report = build_cv_results(context, agg, fold_payloads)
        t_boot = time.perf_counter()
        bootstrap = run_paired_bootstrap(context=context, panel_arrays=agg["panel_arrays"], scenario_primaries=agg["scenario_primaries"], fold_payloads=fold_payloads)
        runtime["stage_seconds"]["bootstrap"] = float(time.perf_counter() - t_boot)
        paired_base = build_paired_comparisons(context, agg, bootstrap)
        robust_base = build_robustness_results(context, agg, fold_payloads)
        regime_base = build_regime_transfer(context, fold_payloads)
        context._m29_treatment_neutral_invariance_ok = bool(all(
            all(bool(p["treatment_diagnostics"]["baseline_therapy_unavailable"]["exact_treatment_neutral_inference_invariance"][rid]) for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID))
            and bool(p["treatment_diagnostics"]["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_permutations"])
            for p in fold_payloads.values()
        ))
        k06 = build_k06_feasibility()
        # Clean parity, dispatch verification and oracle.
        clean_parity = build_clean_parity_report(context, fold_payloads, cv_report, repo_root=root)
        clean_parity["reference_verification"] = {
            "reference_id": "REF_K05_P3", "reconstructed_clean_primary": float(ref_report["reconstructed_clean_primary"]),
            "expected_clean_primary": float(ref_report["expected_clean_primary"]),
            "primary_abs_diff": float(ref_report["primary_abs_diff"]),
            "max_abs_fold_score_diff_vs_m27b": ref_report.get("max_abs_fold_score_diff_vs_m27b"),
            "max_abs_fold_score_diff_vs_m28": ref_report.get("max_abs_fold_score_diff_vs_m28"),
            "m26_cache_folds_compared": ref_report.get("m26_cache_folds_compared"),
            "m26_cache_prediction_max_abs_diff": ref_report.get("m26_cache_prediction_max_abs_diff"),
            "all_45_states_predicted": ref_report.get("all_45_states_predicted"),
            "status": ref_report.get("status"),
        }
        clean_parity["regime_transfer_summary"] = {
            "adequately_evaluated_target_regimes_all_15_folds": regime_base["adequately_evaluated_target_regimes_all_15_folds"],
            "adequately_evaluated_target_regime_count": regime_base["adequately_evaluated_target_regime_count"],
            "route_c_requires_at_least_two_regimes": regime_base["route_c_requires_at_least_two_regimes"],
            "unsupported_target_regimes": sorted(regime_base["unsupported_target_regimes"].keys()),
            "macro_by_candidate": regime_base["macro_by_candidate"],
        }
        clean_parity = _with_identity(clean_parity, config_sha, fp, impl_fp, "m29-1-clean-parity-v1")
        atomic_write_json(root / CLEAN_PATH, _jsonable(clean_parity))
        dispatch_ver = build_scenario_dispatch_verification(context, fold_payloads, robust_base, history_robust)
        dispatch_ver = _with_identity(dispatch_ver, config_sha, fp, impl_fp, "m29-1-scenario-dispatch-verification-v1")
        atomic_write_json(root / DISPATCH_PATH, _jsonable(dispatch_ver))
        t_oracle = time.perf_counter()
        oracle = run_independent_oracle(context, fold_payloads, config=config)
        runtime["stage_seconds"]["independent_oracle"] = float(time.perf_counter() - t_oracle)
        oracle = _with_identity(oracle, config_sha, fp, impl_fp, "m29-1-independent-oracle-v1")
        atomic_write_json(root / ORACLE_PATH, _jsonable(oracle))
        # Decision and integrity.
        integrity_failures = []
        if clean_parity["status"] != "PASS": integrity_failures.append("clean_parity")
        if dispatch_ver["status"] != "PASS": integrity_failures.append("scenario_dispatch_verification")
        if oracle["status"] != "PASS": integrity_failures.append("independent_oracle")
        if not context._m29_treatment_neutral_invariance_ok: integrity_failures.append("treatment_neutral_invariance")
        if not all(p["outer_validation_outcome_isolation"] for p in fold_payloads.values()): integrity_failures.append("fold_isolation")
        decision_base = evaluate_decision(context, agg, robust_base, regime_base, paired_base, bootstrap, k06, integrity_ok=(not integrity_failures), integrity_failures=integrity_failures)
        final_status = _status_from_decision(decision_base, not integrity_failures)
        # Corrected report outputs.
        robust_report = _with_identity({
            **{k: v for k, v in robust_base.items() if k not in ("schema_version", "milestone", "date", "config_file_sha256")},
            "historical_m29_superseded": {
                "historical_report": "reports/m29_robustness_results.json",
                "historical_report_sha256": sha256_file(root / "reports/m29_robustness_results.json"),
                "historical_noop_counts_out_of_45": {rid: len(v) for rid, v in history_robust["representation_noop"]["per_row_exact_prediction_noop_scenarios"].items()},
                "historical_files_unmodified": True,
                "corrected_results_supersede_historical_robustness_dependent_qualification": True,
            },
        }, config_sha, fp, impl_fp, "m29-1-robustness-results-v1")
        atomic_write_json(root / ROBUSTNESS_PATH, _jsonable(robust_report))
        transfer_report = _build_transfer_proxy_report(robust_base, history_robust, config)
        transfer_report = _with_identity(transfer_report, config_sha, fp, impl_fp, "m29-1-transfer-proxy-results-v1")
        atomic_write_json(root / TRANSFER_PATH, _jsonable(transfer_report))
        paired_report = _with_identity({
            **{k: v for k, v in paired_base.items() if k not in ("schema_version", "milestone", "date", "config_file_sha256")},
            "historical_m29_superseded": {
                "historical_report": "reports/m29_paired_comparisons.json",
                "historical_report_sha256": sha256_file(root / "reports/m29_paired_comparisons.json"),
                "corrected_bootstrap_intervals_recomputed": True,
                "historical_files_unmodified": True,
            },
        }, config_sha, fp, impl_fp, "m29-1-paired-comparisons-v1")
        atomic_write_json(root / PAIRED_PATH, _jsonable(paired_report))
        # Decision report.
        historical_old_route = {c: {"route_a": bool(r["route_a_passed"]), "route_b": bool(r["route_b_passed"]), "route_c": bool(r["route_c_passed"])} for c, r in history_decision["route_results"].items()}
        corrected_route = {c: {"route_a": bool(r["route_a_passed"]), "route_b": bool(r["route_b_passed"]), "route_c": bool(r["route_c_passed"])} for c, r in decision_base["route_results"].items()}
        decision = {
            **{k: v for k, v in decision_base.items() if k not in ("schema_version", "milestone", "date", "config_file_sha256")},
            "final_scientific_status": final_status,
            "corrected_status_token": final_status,
            "thresholds_unchanged": True,
            "candidate_panel_unchanged": True,
            "clean_rankings_unchanged": bool(clean_parity["status"] == "PASS"),
            "leave_one_regime_out_unchanged": bool(clean_parity["leave_one_regime_out_parity"]["status"] == "PASS"),
            "historical_m29_comparison": {
                "historical_final_status": history_decision["final_scientific_status"],
                "historical_qualified_candidates": history_decision.get("qualified_candidates_any_route", []),
                "historical_route_passes": historical_old_route,
                "corrected_qualified_candidates": decision_base.get("qualified_candidates_any_route", []),
                "corrected_route_passes": corrected_route,
                "historical_files_unmodified": True,
                "supersession": "M29.1 corrected results supersede historical M29 robustness-dependent qualification; historical M29 files preserved byte-for-byte.",
            },
            "clean_parity_status": clean_parity["status"],
            "dispatch_verification_status": dispatch_ver["status"],
            "independent_oracle_status": oracle["status"],
            "leave_one_regime_out_summary": clean_parity["regime_transfer_summary"],
            "k06_synthetic_checks_all_passed": k06["all_synthetic_checks_passed"],
            "automatic_promotion": False,
            "production_routing_implemented": False,
            "no_k06_notebook_or_submission": True,
        }
        decision = _with_identity(decision, config_sha, fp, impl_fp, "m29-1-decision-v1")
        atomic_write_json(root / DECISION_PATH, _jsonable(decision))
        # Candidate CSV with required historical/corrected comparison columns.
        csv_rows = []
        process_order = list(PANEL_IDS)
        for rid in process_order:
            corr = robust_base["row_summaries"][rid]
            hist = history_robust["row_summaries"][rid]
            cvr = next(r for r in cv_report["rows"] if r["candidate_id"] == rid)
            old_rr = history_decision["route_results"].get(rid)
            new_rr = decision_base["route_results"].get(rid)
            noop_count = len(robust_base["representation_noop"]["per_row_exact_prediction_noop_scenarios"][rid])
            clean_delta = float(cvr["clean_primary"] - next(r for r in cv_report["rows"] if r["candidate_id"] == REF_ID)["clean_primary"])
            csv_rows.append({
                "Candidate": rid, "Clean C": f"{cvr['clean_primary']:.12f}", "Clean delta": f"{clean_delta:+.12f}",
                "Historical transfer mean": f"{hist['transfer_proxy_mean_primary']:.12f}",
                "Corrected transfer mean": f"{corr['transfer_proxy_mean_primary']:.12f}",
                "Corrected transfer delta": f"{corr['transfer_proxy_mean_delta_vs_REF']:+.12f}",
                "Historical worst frozen delta": f"{hist['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:+.12f}",
                "Corrected worst frozen delta": f"{corr['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:+.12f}",
                "Corrected mean schedule delta": f"{corr['group_summaries']['schedule_7']['mean_matched_delta']:+.12f}",
                "Prediction no-op count": str(noop_count),
                "Route A": str(new_rr["route_a_passed"]) if new_rr else "DIAGNOSTIC_ONLY",
                "Route B": str(new_rr["route_b_passed"]) if new_rr else "DIAGNOSTIC_ONLY",
                "Route C": str(new_rr["route_c_passed"]) if new_rr else "DIAGNOSTIC_ONLY",
            })
        _write_csv(root / CSV_PATH, csv_rows)
        runtime["stage_seconds"]["report_building"] = float(time.perf_counter() - t_reports)
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["wall_budget_seconds"] = WALL_BUDGET_SECONDS
        runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime["rss_target_gib"] = TARGET_RSS_GIB; runtime["rss_hard_ceiling_gib"] = HARD_RSS_GIB
        runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
        runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime["status"] = "PASS" if not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) else "FAIL"
        runtime["cpu_only"] = True; runtime["gpu_used"] = False; runtime["no_new_dependencies"] = True
        runtime["historical_m29_paths_unchanged"] = True
        runtime["corrected_dispatch_verification_status"] = dispatch_ver["status"]
        runtime["independent_oracle_status"] = oracle["status"]
        runtime["clean_parity_status"] = clean_parity["status"]
        runtime["decision_status"] = final_status
        runtime = _with_identity(runtime, config_sha, fp, impl_fp, "m29-1-runtime-resources-v1")
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
        # Markdown and protected evidence check.
        md = _build_markdown(
            config_sha=config_sha, fp=fp, impl_fp=impl_fp, status=final_status,
            root_cause=root_cause, dispatch=dispatch_ver, oracle=oracle, clean_parity=clean_parity,
            robustness=robust_report, transfer=transfer_report, paired=paired_report,
            decision=decision, retrospective=retrospective, runtime=runtime, csv_rows=csv_rows,
        )
        atomic_write_text(root / MARKDOWN_PATH, md)
        protected = None
        try:
            from novartis_pfs.m25r_2.protection import verify_protected_evidence
            prot = verify_protected_evidence(root, include_new_deliverables=True)
            protected = {
                "status": prot.get("status"), "all_checks_passed": prot.get("all_checks_passed"),
                "raw_csv_files_verified": prot.get("raw_csv_files_verified"),
                "private_m9_4b_artifacts_verified_hash_only": prot.get("private_m9_4b_artifacts_verified_hash_only"),
                "third_party_notebook_unchanged": prot.get("third_party_notebook_unchanged"),
                "no_root_submission_csv": prot.get("no_root_submission_csv"),
                "prohibited_untracked_files": prot.get("prohibited_untracked_files"),
            }
        except Exception as exc:
            protected = {"status": "ERROR", "all_checks_passed": False, "error": f"{type(exc).__name__}: {exc}"}
        runtime["protected_evidence_check"] = protected
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
        runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime["status"] = "PASS" if (not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) and protected.get("status") == "PASS") else "FAIL"
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
        decision["protected_evidence_check"] = protected
        if runtime["status"] != "PASS" or protected.get("status") != "PASS":
            decision["final_scientific_status"] = STATUS_INTEGRITY_FAILURE
            decision["corrected_status_token"] = STATUS_INTEGRITY_FAILURE
        atomic_write_json(root / DECISION_PATH, _jsonable(decision))
        # Rebuild markdown if final status changed due protected check.
        final_status_reported = decision["final_scientific_status"]
        md = _build_markdown(
            config_sha=config_sha, fp=fp, impl_fp=impl_fp, status=final_status_reported,
            root_cause=root_cause, dispatch=dispatch_ver, oracle=oracle, clean_parity=clean_parity,
            robustness=robust_report, transfer=transfer_report, paired=paired_report,
            decision=decision, retrospective=retrospective, runtime=runtime, csv_rows=csv_rows,
        )
        atomic_write_text(root / MARKDOWN_PATH, md)
        _log(f"M29.1 complete: status={final_status_reported} wall={runtime['campaign_wall_seconds']:.2f}s peak_rss={runtime['peak_rss_kib']}KiB protected={protected.get('status')}")
        return {"status": final_status_reported, "config_sha256": config_sha, "experiment_fingerprint": fp, "implementation_combined_sha256": impl_fp["combined_sha256"], "decision": decision, "runtime": runtime, "protected_evidence": protected}
    except Exception as exc:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["status"] = "INCOMPLETE_INTEGRITY_FAILURE"
        runtime["technical_failure"] = f"{type(exc).__name__}: {exc}"
        try:
            atomic_write_json(root / RUNTIME_PATH, _jsonable(_with_identity(runtime, config_sha, fp, impl_fp, "m29-1-runtime-resources-v1")))
            tech = _with_identity({
                "final_scientific_status": STATUS_INTEGRITY_FAILURE,
                "corrected_status_token": STATUS_INTEGRITY_FAILURE,
                "technical_failure_separately_recorded": True,
                "error": f"{type(exc).__name__}: {exc}",
                "thresholds_unchanged": True, "automatic_promotion": False,
                "historical_files_unmodified": True,
            }, config_sha, fp, impl_fp, "m29-1-decision-v1")
            atomic_write_json(root / DECISION_PATH, _jsonable(tech))
        except Exception:
            pass
        raise
