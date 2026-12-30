"""M30 campaign runner: Stage A/B audit, numerical verification, 15-fold reconstruction and reports."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m23.metrics import aggregate_scores
from novartis_pfs.m29.context import build_m29_context
from novartis_pfs.m30.audit import write_stage_a_b_reports
from novartis_pfs.m30.config import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, FROZEN_13, M12C_6, M30_CONFIG_PATH,
    M30_DATE, M30_IMPLEMENTATION_VERSION, M30_MILESTONE, M30_PRIVATE_ARTIFACTS_ROOT,
    M30_REF_K05_P3_CLEAN_PRIMARY, M30_REF_K06_CLEAN_PRIMARY, M30_STARTING_CHECKPOINT,
    PANEL_IDS, REFERENCE_IDS, REPORT_PATHS, REPRESENTATION_NAMES, RMST_WORKER_PYTHON,
    ROUTE_A, ROUTE_B, ROUTE_C, SCHEDULE_7, STATUS_BLOCKED, STATUS_COMPLEMENTARY,
    STATUS_COMPETITIVE, STATUS_MULTIPLE, STATUS_NONE, STATUS_PARTIAL, STRESS_STATES,
    TARGET_RSS_GIB, HARD_RSS_GIB, TRANSFER_PROXY_8, TREATMENT_ABLATION_SCENARIO,
    WALL_BUDGET_SECONDS, atomic_write_json, atomic_write_text, experiment_fingerprint,
    implementation_fingerprint, load_m30_config, sha256_file, sha256_text,
)
from novartis_pfs.m30.dispatch import build_dispatch_verification
from novartis_pfs.m30.evaluation import (
    M30EvaluationError, _primary, build_complementarity, build_component_diagnostics,
    build_cv_results, build_paired_comparisons, build_robustness_results,
    build_transfer_proxy_results, evaluate_decision, extract_panel_arrays,
    fold_scores_for_arrays, run_m30_bootstrap, write_candidate_csv,
)
from novartis_pfs.m30.features import build_f3_frames_all_scenarios, build_feature_manifest
from novartis_pfs.m30.fold import M30FoldError, compute_fold
from novartis_pfs.m30.references import (
    M30ReferenceError, compute_reference_fold, verify_reference_panel,
)
from novartis_pfs.m30.store import M30Store, M30StoreError
from novartis_pfs.m30.verification import run_m30_numerical_verification
from novartis_pfs.m30.worker_client import worker_environment_info

PROTECTED_M9_4B = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
THIRD_PARTY_HASHES = {
    "other/23-recipe73.ipynb": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
}


class M30CampaignError(RuntimeError):
    """M30 campaign execution or integrity failure."""


class M30BudgetStop(RuntimeError):
    """Resumable wall-budget stop."""


def _log(msg: str) -> None:
    print(f"[M30] {msg}", flush=True)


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
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _identity(config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "starting_checkpoint": M30_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_version": M30_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _with_identity(body: Mapping[str, Any], config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    out = {**_identity(config_sha, fp, impl_fp, schema), **dict(body)}
    out.update({
        "schema_version": schema,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "starting_checkpoint": M30_STARTING_CHECKPOINT,
        "aggregate_only_no_patient_identifiers": True,
    })
    return out


def _build_aggregates(context: Any, panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {}
    scenario_primaries: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    scenario_primaries_available: dict[str, dict[str, float]] = {}
    for sid in STRESS_STATES:
        scores = fold_scores_for_arrays(context, panel_arrays[sid])
        fold_scores[sid] = scores
        for rid in scores:
            if rid not in scenario_primaries:
                scenario_primaries[rid] = {}
            p = float(aggregate_scores(scores[rid], context.fold_index)["primary_c_index"])
            scenario_primaries.setdefault(rid, {})[sid] = p
    clean_aggregates = {
        rid: aggregate_scores(fold_scores["clean"][rid], context.fold_index)
        for rid in fold_scores["clean"]
    }
    return {
        "keys": keys,
        "panel_arrays": panel_arrays,
        "fold_scores": fold_scores,
        "scenario_primaries": scenario_primaries,
        "clean_aggregates": clean_aggregates,
    }


def _custom_protected_evidence(root: Path, report_paths: Sequence[str], available_reports: Sequence[str]) -> dict[str, Any]:
    import re
    import subprocess

    failures: list[str] = []
    # Raw CSV files unchanged vs starting commit (git diff empty) and 19 present.
    raw_dir = root / "data"
    raw_csvs = sorted(p.relative_to(root).as_posix() for p in raw_dir.rglob("*.csv"))
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", M30_STARTING_CHECKPOINT, "--", "data"],
        capture_output=True, text=True, check=False,
    )
    data_changed = [x for x in proc.stdout.splitlines() if x.strip()]
    if len(raw_csvs) != 19:
        failures.append(f"raw_csv_count:{len(raw_csvs)}")
    if data_changed:
        failures.append(f"raw_data_changed:{data_changed[:5]}")
    raw_hashes = {rel: sha256_file(root / rel) for rel in raw_csvs if (root / rel).is_file()}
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
    third_party_status = {}
    for rel, expected in sorted(THIRD_PARTY_HASHES.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        third_party_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok), "executed": False, "committed": False}
        if not ok:
            failures.append(f"third_party_notebook_changed_or_missing:{rel}")
    submission_exists = (root / "submission.csv").exists()
    if submission_exists:
        failures.append("root_submission_csv_present")
    # Privacy scan of committed-to-be M30 reports.
    patient_re = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    protected_marker_re = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
    privacy_hits = []
    marker_hits = []
    reports_present = []
    for rel in report_paths:
        p = root / rel
        if not p.is_file():
            continue
        reports_present.append(rel)
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            failures.append(f"unreadable_report:{rel}")
            continue
        if patient_re.search(text):
            privacy_hits.append(rel)
        if protected_marker_re.search(text):
            marker_hits.append(rel)
    if privacy_hits:
        failures.append(f"patient_id_pattern_in_reports:{privacy_hits}")
    if marker_hits:
        failures.append(f"protected_marker_in_reports:{marker_hits}")
    # No third-party notebooks tracked/added via git.
    proc2 = subprocess.run(
        ["git", "-C", str(root), "ls-files", "other"], capture_output=True, text=True, check=False
    )
    if proc2.stdout.strip():
        failures.append("third_party_tracked_in_git")
    return {
        "schema_version": "m30-protected-evidence-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "raw_csv_files_present": len(raw_csvs),
        "raw_csv_files_verified_unchanged_vs_starting_checkpoint": len(raw_csvs) if not data_changed else 0,
        "raw_csv_diff_empty": not data_changed,
        "raw_csv_aggregate_sha256": sha256_text("\n".join(f"{k}:{raw_hashes[k]}" for k in sorted(raw_hashes))),
        "private_m9_4b_artifacts_verified_hash_only": private_ok,
        "private_m9_4b_hashes": private_status,
        "private_m9_4b_contents_parsed": False,
        "third_party_notebooks": third_party_status,
        "third_party_notebooks_unchanged": all(v["match"] for v in third_party_status.values()),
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
    *, config_sha: str, fp: str, impl_fp: Mapping[str, Any], status: str,
    inventory: Mapping[str, Any], audit: Mapping[str, Any], matrix_rows: list[dict[str, Any]],
    ref_report: Mapping[str, Any], num_report: Mapping[str, Any], dispatch: Mapping[str, Any],
    cv_report: Mapping[str, Any], paired: Mapping[str, Any], robustness: Mapping[str, Any],
    transfer: Mapping[str, Any], complementarity: Mapping[str, Any], component_diag: Mapping[str, Any],
    decision: Mapping[str, Any], runtime: Mapping[str, Any], protected: Mapping[str, Any],
    worker_info: Mapping[str, Any],
) -> str:
    L: list[str] = []
    L.append("# M30 — Competitive Reference Reconstruction and Independent Model Diversification\n")
    L.append(f"**Final scientific status:** `{status}` · Date {M30_DATE}\n")
    L.append(f"- Starting checkpoint: `{M30_STARTING_CHECKPOINT}`")
    L.append(f"- Config file SHA-256: `{config_sha}` · Experiment fingerprint: `{fp}`")
    L.append(f"- Implementation combined SHA-256: `{impl_fp['combined_sha256']}`")
    L.append("- Scope: bounded CPU-only frozen 974-patient M3 development partition (515 events/459 censored), all 15 frozen outer folds, all 45 accepted stress states (clean + 44 stresses) plus validation-only treatment-feature ablation diagnostic; no confirmation/hidden-test access, external patient data, new dependencies/install, environment changes, GPU/CUDA/Torch/TensorFlow execution, full-data 1,146 refit, notebook generation, Kaggle execution, submission, leaderboard probing/tuning, study-specific routing or automatic promotion.\n")
    L.append("## 1. Stage A — Public notebook forensic inventory\n")
    for e in inventory["notebooks_present"]:
        L.append(f"- `{e['relative_path']}` — {e['title']}; {e['size_bytes']} bytes; SHA-256 `{e['sha256']}`; matches expected `{e['sha256_matches_expected']}`; not executed, imported, copied or committed.")
    ms = inventory["expected_but_missing"][0]
    L.append(f"- **Missing source:** `{ms['expected_filename']}` ({ms['title']}, {ms['url']}) — **MISSING_LOCALLY**; not reconstructed; recorded explicitly as missing. The available LB 0.74 notebook is a distinct goodpjw2008 edition of the Roman M Day 99 pipeline, not a reconstruction of the two-study blend notebook.")
    L.append("- All third-party notebook contents were treated as untrusted; embedded instructions were not followed. Production source is an independent clean-room implementation.\n")
    L.append("## 2. Stage B — Differential methodology audit and difference matrix\n")
    counts: dict[str, int] = {}
    for row in matrix_rows:
        counts[row["comparison_status"]] = counts.get(row["comparison_status"], 0) + 1
    L.append(f"- Locked methodology difference matrix: {len(matrix_rows)} techniques; status counts `{counts}`.")
    key_rows = ["R01_MULTI_HORIZON_KM_JACKKNIFE_RMST", "R02_HETEROGENEOUS_4_FAMILY_REGRESSION_ENSEMBLE", "R03_SVR_KERNEL_REGRESSION_ON_RMST", "R04_EXTRATREES_REGRESSION_ON_RMST", "R05_HIST_GRADIENT_BOOSTING_REGRESSION", "R06_GAUSSIAN_PROBIT_RANK_AGGREGATION", "R17_M16_2_APPROXIMATED_PUBLIC_KERNEL_RECIPES"]
    by_id = {r["technique_id"]: r for r in matrix_rows}
    for rid in key_rows:
        r = by_id[rid]
        L.append(f"- `{rid}` — **{r['comparison_status']}**: {r['technique']}. {r['rationale']}")
    L.append("- Rejected/prohibited external behaviors: public-leaderboard-solved weights (including negative coefficients), live trial transductive Gibbs/SLSQP weight solver, test-cohort rank/percentile normalization, test-row fitted students, masked-code identity inference, P3-linked PriorMED response/reason use, runtime pip wheel installation and blocked external checkpoints. None were reproduced in selectable candidates.\n")
    L.append("## 3. Stage C — Primary reconstruction and numerical/integrity verification\n")
    L.append("- Verified source methodology: public `ProgressionFreeTime` uses landmark-relative times `max(PROGRESSDAY-99,0)`, horizons 365/730/1095, Kaplan-Meier jackknife RMST pseudo-observations `(n*RMST_full-(n-1)*RMST_without_i)/h` with no clipping, training-only 15% support/constant removal/1st-99th percentile clipping/median imputation/standardization, and 12 regressors Ridge(alpha=25.0), ExtraTreesRegressor(160, min_samples_leaf=10, max_features=0.7, random_state=19+j), HistGradientBoostingRegressor(max_iter=130,max_leaf_nodes=7,min_samples_leaf=25,learning_rate=0.04,l2_regularization=7.0,random_state=19+j), SVR(C=0.35,epsilon=0.12).")
    L.append("- Independent implementation: `src/novartis_pfs/m30/`; fold-local outer-training/inner-training fits; inner 3-fold cross-fitted training-reference ECDF per regressor; no validation outcomes in targets/references/preprocessing; no self-target exposure; per-row deterministic transforms; no clipping of RMST pseudo-observations; risk direction higher=greater risk via ECDF of negative predicted pseudo-RMST.")
    L.append("- Representations: F1_COMPACT (30 columns), F2_SHARED_TRANSFER (146 P3 columns), F3_PUBLIC_REFERENCE_SAFE (48 columns: 30 safe public landmark features + 18 public physiology features; public linked PriorMED feature `pd` excluded under P3; unified non-study-specific view; no masked identity inference).")
    L.append(f"- Worker runtime: main `.venv` lacks scikit-learn (no installation/environment change performed); existing unchanged local CPU interpreter `{RMST_WORKER_PYTHON}` used with sklearn {worker_info.get('worker_probe', {}).get('sklearn_version') if worker_info else None}; worker imports only numpy/pandas/scipy/sklearn + pure M30 rmst module; torch/tensorflow/xgboost attestations False; no estimator substitution.")
    L.append(f"- RMST numerical verification: {num_report['check_count']} checks, failed `{num_report['failed_checks']}`, status **{num_report['status']}** (KM oracle, naive leave-one-out, ties/censoring/boundaries/truncation/landmark, preprocessing/constant/missing/unsupported/finite, row-order/batch invariance, deterministic equal weights, probit endpoints, fold-local isolation, cross-fitting partitions, dispatch fail-closed/mutation).")
    L.append(f"- Reference verification: **{ref_report['status']}**; REF_K05_P3 clean `{ref_report['reconstructed_clean_primaries']['REF_K05_P3']:.16f}` (Δ `{ref_report['primary_abs_diffs']['REF_K05_P3']:.3e}`); REF_K06 clean `{ref_report['reconstructed_clean_primaries']['REF_K06']:.16f}` (Δ `{ref_report['primary_abs_diffs']['REF_K06']:.3e}`); M29.1 oracle checked {ref_report['m29_1_accepted_evidence_oracle']['folds_compared']} folds, max all-45-state prediction diffs `{ref_report['m29_1_accepted_evidence_oracle']['max_abs_prediction_diff_all_45_states']}`.")
    L.append(f"- Scenario dispatch verification: **{dispatch['status']}**; {dispatch['total_dispatch_records_checked']} fold×state×representation records checked independently; fail-closed explicit frames; mutation probe detects clean-frame substitution for genuinely changed scenarios.\n")
    L.append("## 4. Clean 15-fold comparison (all 12 locked rows; primary comparator REF_K06)\n")
    L.append("| Row | Candidate | Clean C | Δ vs REF_K06 | Δ vs REF_K05_P3 | Positive repeats vs K06 | Nonneg folds vs K06 | Mean transfer | Transfer Δ vs K06 | Worst frozen Δ vs K06 | Mean schedule Δ vs K06 | Route A | Route B | Route C |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    cv_by = {r["candidate_id"]: r for r in cv_report["rows"]}
    for idx, rid in enumerate(PANEL_IDS, start=1):
        r = cv_by.get(rid)
        if r is None or not r.get("available", True):
            L.append(f"| {idx} | `{rid}` | UNAVAILABLE | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        vk6 = r.get("vs_REF_K06", {})
        vk5 = r.get("vs_REF_K05_P3", {})
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        rs = robustness["row_summaries"].get(rid, {})
        L.append(
            f"| {idx} | `{rid}` | {r['clean_primary']:.12f} | "
            f"{vk6.get('observed_primary_delta', 0.0):+.12f} | {vk5.get('observed_primary_delta', 0.0):+.12f} | "
            f"{vk6.get('positive_repeat_delta_count', '')} | {vk6.get('nonnegative_fold_count', '')} | "
            f"{rs.get('transfer_proxy_mean_primary', float('nan')):.12f} | {rr.get('mean_transfer_proxy_delta', 0.0):+.12f} | "
            f"{rr.get('worst_frozen_delta', 0.0):+.12f} | {rr.get('mean_schedule_delta', 0.0):+.12f} | "
            f"{rr.get('route_a', {}).get('passed', 'REF/DIAG')} | {rr.get('route_b', {}).get('passed', 'REF/DIAG')} | {rr.get('route_c', {}).get('passed', 'NOT_ELIGIBLE/REF')} |"
        )
    L.append("")
    L.append("| Candidate | Comparator | Clean Δ | 95% CI | Transfer mean Δ | 95% CI | Spearman | Pair disagreement | Recovered/Lost net eq |")
    L.append("|---|---|---:|---|---:|---|---:|---:|---:|")
    for c in paired["comparisons"]:
        bc = c.get("bootstrap_clean_delta")
        bt = c.get("bootstrap_transfer_mean_delta")
        bcs = f"[{bc['bootstrap_ci_95_low']:+.12f}, {bc['bootstrap_ci_95_high']:+.12f}]" if bc else "—"
        bts = f"[{bt['bootstrap_ci_95_low']:+.12f}, {bt['bootstrap_ci_95_high']:+.12f}]" if bt else "—"
        L.append(
            f"| `{c['candidate']}` | `{c['comparator']}` | {c['observed_primary_delta']:+.12f} | {bcs} | "
            f"{bt['observed']:+.12f} | {bts} | {c['within_fold_spearman_mean']:.6f} | "
            f"{c['ranking_disagreement_fraction_pooled_repeated_folds']:.6f} | {c['net_equivalent_pair_improvement']:+.1f} |"
        )
    L.append(f"\n- Paired bootstrap B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid `{paired['bootstrap']['valid_replicates']}/{BOOTSTRAP_REPLICATES}`; common patient-level resampling weights; fixed OOF predictions. Intervals exclude refitting, model-selection and population-transfer uncertainty; improvement frequencies are descriptive, not posterior probabilities.\n")
    L.append("## 5. Robustness, transfer-proxy, pseudo-domain and complementarity\n")
    L.append("- Evaluated all 45 accepted states (clean + 13 frozen + 6 M12C + 7 schedule + 4 M21 + 6 M22 toxicity + 8 held-out shift) validation-only with clean-fitted states; all eight M29.1 transfer-proxy scenarios reported separately; accepted M8C pseudo-domain diagnostics computed descriptively.")
    L.append("- Group scenario primaries, per-scenario deltas, rank stability, no-op scenarios and treatment-feature ablation diagnostic are in `reports/m30_robustness_results.json`, `reports/m30_transfer_proxy_results.json` and `reports/m30_complementarity.json`.")
    L.append(f"- Complementarity rows: {len(complementarity['rows'])} candidates × both references; metrics include within-fold Spearman/Kendall, disagreement fraction, recovered/lost/net equivalent pairs, disagreement-pair concordance, event/event and event/censor concordance, follow-up interval strata, missing-modality stability, treatment-feature ablation and transfer-proxy sensitivity.")
    L.append(f"- Component diagnostics: {len(component_diag['representations'])} representations × 15 folds; individual regressor, horizon mean, family mean, leave-one-regressor-out and leave-one-horizon-out descriptive C-indices recorded; no selection or additional ensembles constructed.\n")
    L.append("## 6. Predeclared routes and final status\n")
    L.append(f"- Primary comparator: `REF_K06` (accepted clean `{M30_REF_K06_CLEAN_PRIMARY:.16f}` verified); secondary comparator: `REF_K05_P3` (accepted clean `{M30_REF_K05_P3_CLEAN_PRIMARY:.16f}` verified).")
    L.append(f"- Fixed thresholds: Route A `{ROUTE_A}`; Route B `{ROUTE_B}`; Route C `{ROUTE_C}` (ensembles only).")
    L.append(f"- Qualified Route A vs K06: `{decision['qualified_route_a_primary_comparator']}`; Route B: `{decision['qualified_route_b_primary_comparator']}`; Route C: `{decision['qualified_route_c_primary_comparator']}`; any route: `{decision['qualified_candidates_any_route']}`.")
    L.append(f"- **Final scientific status: `{status}`**. Thresholds were exploratory decision rules, not significance tests; failing them is not proof that the underlying hypothesis is false; no automatic promotion or production routing.\n")
    L.append("## 7. Runtime, memory, protected evidence and limitations\n")
    L.append(f"- CPU-only campaign wall `{runtime['campaign_wall_seconds']:.2f} s` (budget {WALL_BUDGET_SECONDS} s), peak main-process RSS `{runtime['peak_rss_kib']}` KiB (~`{runtime['peak_rss_gib']:.3f}` GiB; target {TARGET_RSS_GIB} GiB, hard ceiling {HARD_RSS_GIB} GiB); stage/timing breakdown in `reports/m30_runtime_resources.json`; first-fold feasibility recorded before remaining folds.")
    L.append(f"- Protected evidence: **{protected.get('status')}**; raw CSV files `{protected.get('raw_csv_files_verified_unchanged_vs_starting_checkpoint')}/19` unchanged; private M9.4B hash-only artifacts `{protected.get('private_m9_4b_artifacts_verified_hash_only')}/4`; third-party notebooks unchanged `{protected.get('third_party_notebooks_unchanged')}`; root submission absent `{protected.get('root_submission_csv_absent')}`; report privacy scan clean `{protected.get('privacy_scan_standalone_16hex_clean')}`.")
    L.append("- All committed reports are aggregate-only with no patient identifiers; patient-level predictions/checkpoints live only under ignored `artifacts/m30/`.")
    L.append("- Limitations: registry development evidence only; repeated-fold dependence and accumulated development reuse; fixed-OOF bootstrap excludes refitting/selection/transfer uncertainty; registry-to-trial transportability remains the principal uncertainty; public leaderboard 0.70/0.86 referenced only as external context, never as tuning target; trial outcomes unavailable locally; no public notebook executed, imported or adopted; missing two-study LB 0.71 notebook not reconstructed.")
    L.append("- Stop after M30: no K07, full-data refit, Kaggle execution, submission, production routing or M31 without separate Owner authorization.\n")
    return "\n".join(L).rstrip("\n") + "\n"


def _write_partial_or_blocked(
    root: Path, *, config_sha: str, fp: str, impl_fp: Mapping[str, Any], status: str,
    reason: str, runtime: Mapping[str, Any], extra_reports: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "final_scientific_status": status,
        "reason": reason,
        "routes_evaluated": False,
        "automatic_promotion": False,
    }
    dec = _with_identity(body, config_sha, fp, impl_fp, "m30-decision-v1")
    atomic_write_json(root / "reports/m30_decision.json", _jsonable(dec))
    rt = _with_identity(dict(runtime), config_sha, fp, impl_fp, "m30-runtime-resources-v1")
    atomic_write_json(root / "reports/m30_runtime_resources.json", _jsonable(rt))
    if extra_reports:
        for rel, payload in extra_reports.items():
            atomic_write_json(root / rel, _jsonable(payload))
    return dec


def run_m30_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M30_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m30_config(cfg_path)
    fp = experiment_fingerprint(config_sha)
    impl_fp = implementation_fingerprint()
    store = M30Store(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    runtime: dict[str, Any] = {
        "milestone": M30_MILESTONE, "date": M30_DATE,
        "starting_checkpoint": M30_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(), "numpy": str(np.__version__),
            "pandas": str(__import__("pandas").__version__),
            "scipy": str(__import__("scipy").__version__),
            "xgboost": str(__import__("xgboost").__version__),
        },
        "environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "cpu_only": True, "gpu_used": False,
            "no_new_dependencies": True, "environment_modified": False,
            "max_cpu_threads": 4,
        },
        "stage_seconds": {},
        "timing_categories": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    try:
        # ---- Stage A/B static forensic reports ----
        t0 = time.perf_counter()
        stage_ab = write_stage_a_b_reports(root)
        runtime["stage_seconds"]["stage_ab_audit_reports"] = float(time.perf_counter() - t0)
        _log("Stage A/B public notebook inventory, audit and difference matrix written")
        # ---- Synthetic numerical verification ----
        t0 = time.perf_counter()
        num_report = run_m30_numerical_verification(None)
        runtime["stage_seconds"]["numerical_verification_synthetic"] = float(time.perf_counter() - t0)
        if not num_report["all_checks_passed"]:
            raise M30CampaignError(f"Synthetic numerical verification failed: {num_report['failed_checks']}")
        _log(f"Synthetic numerical verification PASS ({num_report['check_count']} checks)")
        # ---- Frozen context and F3 features ----
        t0 = time.perf_counter()
        context = build_m29_context(root, data_root)
        runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t0)
        _log(f"Frozen M29/M28 context built in {runtime['stage_seconds']['context_build']:.1f}s")
        t0 = time.perf_counter()
        num_report = run_m30_numerical_verification(context)
        runtime["stage_seconds"]["numerical_verification_with_context"] = float(time.perf_counter() - t0)
        num_report = _with_identity(num_report, config_sha, fp, impl_fp, "m30-rmst-numerical-verification-v1")
        atomic_write_json(root / "reports/m30_rmst_numerical_verification.json", _jsonable(num_report))
        if not num_report["all_checks_passed"]:
            raise M30CampaignError(f"Numerical verification failed: {num_report['failed_checks']}")
        _log(f"Numerical verification incl. real inner-fold coverage PASS ({num_report['check_count']} checks)")
        t0 = time.perf_counter()
        f3_frames, f3_meta, f3_seconds = build_f3_frames_all_scenarios(context, STRESS_STATES)
        runtime["stage_seconds"]["f3_feature_construction"] = float(time.perf_counter() - t0)
        runtime["timing_categories"]["feature_construction_seconds"] = float(runtime["stage_seconds"]["f3_feature_construction"])
        feature_manifest = build_feature_manifest(context, f3_meta)
        feature_manifest = _with_identity(feature_manifest, config_sha, fp, impl_fp, "m30-feature-manifest-v1")
        atomic_write_json(root / "reports/m30_feature_manifest.json", _jsonable(feature_manifest))
        _log(f"F3 frames built for {len(f3_frames)} states in {runtime['stage_seconds']['f3_feature_construction']:.2f}s")
        # Worker environment.
        worker_info = worker_environment_info(root)
        runtime["worker_environment"] = worker_info
        worker_available = bool(worker_info.get("worker_sklearn_available"))
        if not worker_available:
            _log(f"WORKER UNAVAILABLE: {worker_info.get('blocker')}")
        else:
            _log(
                "RMST worker available: "
                f"{worker_info.get('worker_probe', {}).get('sklearn_version')} at {RMST_WORKER_PYTHON} "
                "(unchanged; torch/tensorflow not imported)"
            )
        # ---- Reference reconstruction ----
        keys = sorted(context.fold_index)
        probe_key = (2027, 0)
        ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
        ref_payloads: dict[tuple[int, int], dict[str, Any]] = {}
        t_ref_start = time.perf_counter()
        ref_fresh = ref_reused = 0
        for key in keys:
            meta = context.fold_index[key]
            train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
            val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
            cached = store.load_reference(
                key, split_fingerprint=str(meta["expected"]["fingerprint"]),
                train_membership_sha256=train_sha, val_membership_sha256=val_sha,
            ) if resume else None
            if cached is not None:
                payload = cached
                ref_reused += 1
            else:
                payload = compute_reference_fold(context, key, config_path=root / "configs/k06_treatment_neutral_ensemble.json")
                payload["split_fingerprint"] = str(meta["expected"]["fingerprint"])
                payload["train_membership_sha256"] = train_sha
                payload["val_membership_sha256"] = val_sha
                store.save_reference(key, _jsonable(payload))
                ref_fresh += 1
            ref_payloads[key] = payload
        runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t_ref_start)
        runtime["timing_categories"]["reference_reconstruction_seconds"] = float(runtime["stage_seconds"]["reference_reconstruction"])
        runtime["reference_folds_fresh"] = ref_fresh
        runtime["reference_folds_reused"] = ref_reused
        ref_report = verify_reference_panel(context, ref_payloads)
        ref_report = _with_identity(ref_report, config_sha, fp, impl_fp, "m30-reference-verification-v1")
        atomic_write_json(root / "reports/m30_reference_verification.json", _jsonable(ref_report))
        if not ref_report["all_checks_passed"]:
            raise M30CampaignError("Reference verification failed")
        _log(
            "Reference verification PASS: "
            f"REF_K05_P3={ref_report['reconstructed_clean_primaries']['REF_K05_P3']:.16f} "
            f"REF_K06={ref_report['reconstructed_clean_primaries']['REF_K06']:.16f}"
        )
        # ---- Worker-unavailable branch (independent stages retained) ----
        if not worker_available:
            runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
            runtime["peak_rss_kib"] = int(_peak_rss_kib())
            runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
            dec = _write_partial_or_blocked(
                root, config_sha=config_sha, fp=fp, impl_fp=impl_fp,
                status=STATUS_BLOCKED, reason=str(worker_info.get("blocker")),
                runtime=runtime,
            )
            protected = _custom_protected_evidence(root, REPORT_PATHS, [])
            protected = _with_identity(protected, config_sha, fp, impl_fp, "m30-protected-evidence-v1")
            atomic_write_json(root / "reports/m30_protected_evidence.json", _jsonable(protected))
            return {
                "status": STATUS_BLOCKED, "config_sha256": config_sha,
                "experiment_fingerprint": fp, "implementation_combined_sha256": impl_fp["combined_sha256"],
                "decision": dec, "runtime": runtime, "protected_evidence": protected,
            }
        # ---- Fold execution with first-fold feasibility ----
        fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
        fresh = reused = 0
        t_folds = time.perf_counter()
        for idx, key in enumerate(ordered_keys):
            elapsed = time.perf_counter() - t_campaign
            if elapsed > WALL_BUDGET_SECONDS:
                raise M30BudgetStop(f"Wall budget exceeded before fold {key}: {elapsed:.1f}s")
            meta = context.fold_index[key]
            train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
            val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
            cached = store.load_fold(
                key, split_fingerprint=str(meta["expected"]["fingerprint"]),
                train_membership_sha256=train_sha, val_membership_sha256=val_sha,
            ) if resume else None
            if cached is not None:
                payload = cached
                reused += 1
                fresh_flag = False
            else:
                t_f = time.perf_counter()
                payload = compute_fold(
                    context, f3_frames, key,
                    reference_payload=ref_payloads[key],
                    repo_root=str(root),
                    worker_job_dir=str(store.root / "jobs"),
                    worker_available=True,
                )
                store.save_fold(key, _jsonable(payload))
                fresh += 1
                fresh_flag = True
                payload["_compute_wall_seconds"] = float(time.perf_counter() - t_f)
            fold_payloads[key] = payload
            _log(
                f"Fold {idx + 1}/15 {key} fresh={fresh_flag} "
                f"wall={payload.get('_compute_wall_seconds', 0.0):.2f}s "
                f"worker={payload.get('timing_seconds', {}).get('worker_internal_total', 0.0):.2f}s"
            )
            if key == probe_key and idx == 0:
                runtime["first_fold_feasibility"] = {
                    "fold_key": "2027:0",
                    "fresh": bool(fresh_flag),
                    "compute_wall_seconds": float(payload.get("_compute_wall_seconds", 0.0)),
                    "worker_internal_seconds": float(payload.get("timing_seconds", {}).get("worker_internal_total", 0.0)),
                    "timing_seconds": payload.get("timing_seconds", {}),
                    "peak_rss_kib_main_process": int(_peak_rss_kib()),
                    "feasibility_complete_before_remaining_folds": True,
                    "worker_environment": payload.get("worker_environment", {}),
                }
                _log(f"First complete outer-fold feasibility recorded: {runtime['first_fold_feasibility']}")
        runtime["stage_seconds"]["fold_execution_total"] = float(time.perf_counter() - t_folds)
        runtime["fresh_folds_computed"] = int(fresh)
        runtime["cached_folds_reused"] = int(reused)
        runtime["timing_categories"]["fold_actual_seconds_including_fresh_only"] = float(
            sum(p.get("_compute_wall_seconds", 0.0) for p in fold_payloads.values())
        )
        # Aggregate detailed timings across all folds.
        for k in (
            "feature_construction", "inner_cross_fitting", "rmst_target_computation",
            "estimator_fitting", "stress_inference", "worker_internal_total",
        ):
            runtime["timing_categories"][f"{k}_seconds_sum_15folds"] = float(
                sum(float(p.get("timing_seconds", {}).get(k, 0.0)) for p in fold_payloads.values())
            )
        # ---- Evaluation reports ----
        _log("Building aggregates, bootstrap, robustness, transfer, complementarity and component diagnostics")
        t_eval = time.perf_counter()
        available_rows = list(PANEL_IDS)
        all_scenario_arrays = extract_panel_arrays(context, fold_payloads, scenario_key="scenario_panel_predictions")
        agg = _build_aggregates(context, all_scenario_arrays)
        treatment_arrays = extract_panel_arrays(context, fold_payloads, scenario_key="treatment_ablation_panel_predictions")
        treatment_arrays_single = {
            rid: {key: treatment_arrays[TREATMENT_ABLATION_SCENARIO][rid][key] for key in keys}
            for rid in available_rows
        }
        treatment_scores = {
            rid: fold_scores_for_arrays(context, {rid: treatment_arrays_single[rid]})[rid]
            for rid in available_rows
        }
        cv_report = build_cv_results(context, agg, agg["panel_arrays"], available_rows=available_rows)
        cv_report = _with_identity(cv_report, config_sha, fp, impl_fp, "m30-cv-results-v1")
        t_boot = time.perf_counter()
        bootstrap = run_m30_bootstrap(
            context, agg["panel_arrays"], agg["fold_scores"]["clean"],
            available_rows=available_rows,
        )
        runtime["stage_seconds"]["bootstrap"] = float(time.perf_counter() - t_boot)
        runtime["timing_categories"]["bootstrap_seconds"] = float(runtime["stage_seconds"]["bootstrap"])
        paired = build_paired_comparisons(context, agg, bootstrap, available_rows=available_rows)
        paired = _with_identity(paired, config_sha, fp, impl_fp, "m30-paired-comparisons-v1")
        robustness = build_robustness_results(
            context, agg, available_rows=available_rows,
            treatment_fold_scores=treatment_scores,
        )
        robustness = _with_identity(robustness, config_sha, fp, impl_fp, "m30-robustness-results-v1")
        transfer = build_transfer_proxy_results(context, agg, robustness, available_rows=available_rows)
        transfer = _with_identity(transfer, config_sha, fp, impl_fp, "m30-transfer-proxy-results-v1")
        complementarity = build_complementarity(
            context, agg, robustness, available_rows=available_rows,
            treatment_arrays=treatment_arrays_single, treatment_scores=treatment_scores,
        )
        complementarity = _with_identity(complementarity, config_sha, fp, impl_fp, "m30-complementarity-v1")
        component_diag = build_component_diagnostics(context, fold_payloads, available_rows=available_rows)
        component_diag = _with_identity(component_diag, config_sha, fp, impl_fp, "m30-component-diagnostics-v1")
        dispatch = build_dispatch_verification(context, f3_frames, fold_payloads)
        dispatch = _with_identity(dispatch, config_sha, fp, impl_fp, "m30-scenario-dispatch-verification-v1")
        integrity_failures = []
        if ref_report.get("status") != "PASS":
            integrity_failures.append("reference_verification")
        if num_report.get("status") != "PASS":
            integrity_failures.append("numerical_verification")
        if dispatch.get("status") != "PASS":
            integrity_failures.append("scenario_dispatch_verification")
        decision = evaluate_decision(
            context, agg, robustness, complementarity, cv_report,
            available_rows=available_rows, integrity_failures=integrity_failures,
        )
        final_status = str(decision["final_scientific_status"])
        decision = _with_identity(decision, config_sha, fp, impl_fp, "m30-decision-v1")
        final_status = str(decision["final_scientific_status"])
        # Write reports.
        t_rep = time.perf_counter()
        atomic_write_json(root / "reports/m30_cv_results.json", _jsonable(cv_report))
        atomic_write_json(root / "reports/m30_paired_comparisons.json", _jsonable(paired))
        atomic_write_json(root / "reports/m30_robustness_results.json", _jsonable(robustness))
        atomic_write_json(root / "reports/m30_transfer_proxy_results.json", _jsonable(transfer))
        atomic_write_json(root / "reports/m30_complementarity.json", _jsonable(complementarity))
        atomic_write_json(root / "reports/m30_component_diagnostics.json", _jsonable(component_diag))
        write_candidate_csv(
            str(root / "reports/m30_candidate_comparison.csv"),
            cv_report, decision, robustness, complementarity,
        )
        runtime["stage_seconds"]["evaluation_and_reports"] = float(time.perf_counter() - t_eval)
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["wall_budget_seconds"] = WALL_BUDGET_SECONDS
        runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime["rss_target_gib"] = TARGET_RSS_GIB
        runtime["rss_hard_ceiling_gib"] = HARD_RSS_GIB
        runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
        runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime["status"] = "PASS" if not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) else "FAIL"
        runtime["worker_peak_rss_kib_max"] = int(max(
            int(p.get("worker_peak_rss_kib", 0)) for p in fold_payloads.values()
        )) if fold_payloads else 0
        runtime = _with_identity(runtime, config_sha, fp, impl_fp, "m30-runtime-resources-v1")
        atomic_write_json(root / "reports/m30_runtime_resources.json", _jsonable(runtime))
        # Protected evidence and final decision report.
        protected = _custom_protected_evidence(root, REPORT_PATHS, REPORT_PATHS)
        protected = _with_identity(protected, config_sha, fp, impl_fp, "m30-protected-evidence-v1")
        atomic_write_json(root / "reports/m30_protected_evidence.json", _jsonable(protected))
        if protected.get("status") != "PASS" or runtime.get("status") != "PASS":
            decision["final_scientific_status"] = STATUS_BLOCKED
            decision["status_token"] = STATUS_BLOCKED
            decision["integrity_failures"] = list(decision.get("integrity_failures", [])) + [
                "protected_evidence_or_resources"
            ]
            final_status = STATUS_BLOCKED
        decision["protected_evidence_check"] = {
            "status": protected.get("status"),
            "raw_csv_files_verified": protected.get("raw_csv_files_verified_unchanged_vs_starting_checkpoint"),
            "private_m9_4b_verified": protected.get("private_m9_4b_artifacts_verified_hash_only"),
            "third_party_unchanged": protected.get("third_party_notebooks_unchanged"),
            "privacy_clean": protected.get("privacy_scan_standalone_16hex_clean"),
        }
        atomic_write_json(root / "reports/m30_decision.json", _jsonable(decision))
        # Markdown report.
        matrix_rows = []
        with (root / "reports/m30_methodology_difference_matrix.csv").open(newline="", encoding="utf-8") as fh:
            matrix_rows = list(csv.DictReader(fh))
        md = _build_markdown(
            config_sha=config_sha, fp=fp, impl_fp=impl_fp, status=final_status,
            inventory=stage_ab["inventory"], audit=stage_ab["audit"], matrix_rows=matrix_rows,
            ref_report=ref_report, num_report=num_report, dispatch=dispatch,
            cv_report=cv_report, paired=paired, robustness=robustness, transfer=transfer,
            complementarity=complementarity, component_diag=component_diag,
            decision=decision, runtime=runtime, protected=protected, worker_info=worker_info,
        )
        atomic_write_text(root / "reports/M30_competitive_reference_reconstruction.md", md)
        runtime["stage_seconds"]["final_markdown_generation"] = float(time.perf_counter() - t_rep)
        runtime["timing_categories"]["report_generation_seconds"] = float(runtime["stage_seconds"]["evaluation_and_reports"])
        runtime = _with_identity(runtime, config_sha, fp, impl_fp, "m30-runtime-resources-v1")
        atomic_write_json(root / "reports/m30_runtime_resources.json", _jsonable(runtime))
        # Re-run protected evidence after markdown write (it scans reports).
        protected = _custom_protected_evidence(root, REPORT_PATHS, REPORT_PATHS)
        protected = _with_identity(protected, config_sha, fp, impl_fp, "m30-protected-evidence-v1")
        atomic_write_json(root / "reports/m30_protected_evidence.json", _jsonable(protected))
        if protected.get("status") != "PASS" and decision["final_scientific_status"] != STATUS_BLOCKED:
            decision["final_scientific_status"] = STATUS_BLOCKED
            decision["status_token"] = STATUS_BLOCKED
            final_status = STATUS_BLOCKED
            atomic_write_json(root / "reports/m30_decision.json", _jsonable(decision))
        _log(
            f"M30 complete: status={final_status} wall={runtime['campaign_wall_seconds']:.2f}s "
            f"peak_rss={runtime['peak_rss_kib']}KiB protected={protected.get('status')}"
        )
        return {
            "status": final_status,
            "config_sha256": config_sha,
            "experiment_fingerprint": fp,
            "implementation_combined_sha256": impl_fp["combined_sha256"],
            "decision": decision,
            "runtime": runtime,
            "protected_evidence": protected,
        }
    except M30BudgetStop as exc:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["status"] = "PARTIAL_CAMPAIGN_RESUMABLE"
        runtime["technical_failure"] = f"Budget stop: {exc}"
        _write_partial_or_blocked(
            root, config_sha=config_sha, fp=fp, impl_fp=impl_fp,
            status=STATUS_PARTIAL, reason=f"Budget stop: {exc}", runtime=runtime,
        )
        return {"status": STATUS_PARTIAL, "config_sha256": config_sha, "experiment_fingerprint": fp,
                "implementation_combined_sha256": impl_fp["combined_sha256"], "runtime": runtime}
    except Exception as exc:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["status"] = "FAILED_INTEGRITY_OR_EXECUTION"
        runtime["technical_failure"] = f"{type(exc).__name__}: {exc}"
        try:
            atomic_write_json(root / "reports/m30_runtime_resources.json", _jsonable(_with_identity(runtime, config_sha, fp, impl_fp, "m30-runtime-resources-v1")))
            tech = _with_identity({
                "final_scientific_status": STATUS_BLOCKED,
                "status_token": STATUS_BLOCKED,
                "technical_failure": f"{type(exc).__name__}: {exc}",
                "thresholds_unchanged": True,
                "automatic_promotion": False,
            }, config_sha, fp, impl_fp, "m30-decision-v1")
            atomic_write_json(root / "reports/m30_decision.json", _jsonable(tech))
        except Exception:
            pass
        raise
