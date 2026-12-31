"""Scoped versioned M33B temporal survival correction deliverable verification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import fmean
from typing import Any

M33B_AUDIT_IDENTIFIER = "M33B"
M33B_STARTING_GIT_SHA = "9c725a3ffbe4d1aad77f4196ab786b150ae90a0e"
M33B_CONFIG_PATH = "configs/m33b_temporal_survival_correction.json"
M33B_CONFIG_SHA256 = "976d013455cbfa0f34671042b770ef7b843794a179909fee1d289f6f9d49502d"
M33B_SCRIPT_PATH = "scripts/run_m33b_temporal_campaign.py"
M33B_SOURCE_PREFIX = "src/novartis_pfs/m33b/"
M33B_TEST_PREFIX = "tests/test_m33b_"
M33B_REPORT_MD = "reports/M33B_temporal_survival_correction.md"
M33B_FEATURE_SUPPORT_JSON = "reports/m33b_feature_support.json"
M33B_CROSSFIT_VERIFICATION_JSON = "reports/m33b_crossfit_verification.json"
M33B_CANDIDATE_COMPARISON_CSV = "reports/m33b_candidate_comparison.csv"
M33B_PAIRED_COMPARISONS_JSON = "reports/m33b_paired_comparisons.json"
M33B_TEMPORAL_DESTRUCTION_JSON = "reports/m33b_temporal_destruction.json"
M33B_ROBUSTNESS_JSON = "reports/m33b_robustness.json"
M33B_FEATURE_CONTRIBUTION_JSON = "reports/m33b_feature_contribution.json"
M33B_QUALIFICATION_DECISION_JSON = "reports/m33b_qualification_decision.json"
M33B_RUNTIME_INTEGRITY_JSON = "reports/m33b_runtime_integrity.json"
M33B_AUTHORIZED_REPORT_PATHS = (
    M33B_REPORT_MD,
    M33B_FEATURE_SUPPORT_JSON,
    M33B_CROSSFIT_VERIFICATION_JSON,
    M33B_CANDIDATE_COMPARISON_CSV,
    M33B_PAIRED_COMPARISONS_JSON,
    M33B_TEMPORAL_DESTRUCTION_JSON,
    M33B_ROBUSTNESS_JSON,
    M33B_FEATURE_CONTRIBUTION_JSON,
    M33B_QUALIFICATION_DECISION_JSON,
    M33B_RUNTIME_INTEGRITY_JSON,
)
M33B_AUTHORIZED_EXACT = (
    M33B_CONFIG_PATH,
    M33B_SCRIPT_PATH,
    *M33B_AUTHORIZED_REPORT_PATHS,
)
M33B_AUTHORIZED_NEW_PREFIXES = (
    M33B_SOURCE_PREFIX,
    M33B_TEST_PREFIX,
)
M33B_ALLOWED_NEW_CSV = frozenset({M33B_CANDIDATE_COMPARISON_CSV})
M33B_ALLOWED_FINAL_STATUSES = frozenset({
    "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED",
    "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW",
    "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN",
    "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS",
    "M33B_PARTIAL_CAMPAIGN_RESUMABLE",
    "M33B_BLOCKED_INTEGRITY_OR_RUNTIME",
})
ALLOWED_FINAL_STATUSES = M33B_ALLOWED_FINAL_STATUSES
PANEL_IDS = (
    "REF_K06",
    "CTRL_MARGINAL_CHANGE",
    "CTRL_AVAILABILITY_ONLY",
    "TEMPORAL_P07",
    "TEMPORAL_P01",
    "TEMPORAL_COMBINED",
    "TEMPORAL_EXCESS",
    "CTRL_TEMPORAL_DESTRUCTION",
)
PROHIBITED_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors",
)
FORBIDDEN_PREFIXES = (
    "data/", "notebooks/", "artifacts/", "experiments/", "kaggle_datasets/",
    "other/", ".git/", ".venv/", "submissions/",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(
    r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})"
)
_REQUIRED_HEADINGS = (
    "Executive empirical summary",
    "Stage A outcome-blind feature qualification and J09_EXCESS support",
    "M33A interpretation corrections and historical preservation",
    "Complete eight-row comparison",
    "Fold and repeat consistency and paired bootstrap",
    "Temporal destruction control",
    "Robustness across all 45 states",
    "Feature contribution and coefficients",
    "Qualification decision",
    "Cross-fit, invariance, protected evidence and runtime",
    "Limitations",
)


class M33BAuthorizationError(ValueError):
    """Invalid or unauthorized M33B deliverable layout."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_symlink_component(root: Path, rel: str) -> bool:
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def authorize_new_path(rel: str) -> bool:
    if not isinstance(rel, str) or not rel:
        return False
    if "\\\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M33B_ALLOWED_NEW_CSV:
        return False
    if rel in M33B_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M33B_AUTHORIZED_NEW_PREFIXES)


def _close(a: Any, b: Any, tol: float = 5e-12) -> bool:
    try:
        x, y = float(a), float(b)
    except Exception:
        return False
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tol


def verify_m33b_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    internal_failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []

    for rel in M33B_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m33b_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m33b_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m33b_") or name.startswith("M33B_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M33B_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m33b_report_path:{rel}")

    for base_rel in ("src/novartis_pfs/m33b", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if base_rel == "tests" and not p.name.startswith("test_m33b_"):
                continue
            if p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
                continue
            if p.suffix.lower() in PROHIBITED_SUFFIXES and rel not in M33B_ALLOWED_NEW_CSV:
                failures.append(f"prohibited_suffix:{rel}")

    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M33B_AUTHORIZED_REPORT_PATHS:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            failures.append(f"unreadable_report:{rel}")
            continue
        if _PATIENT_ID_RE.search(text):
            privacy_hits.append(rel)
        if _PROTECTED_MARKERS.search(text):
            marker_hits.append(rel)
        if "USUBJID" in text:
            failures.append(f"usubjid_literal_in_m33b_report:{rel}")
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m33b_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m33b_report:{rel}")

    def _json(rel: str) -> dict[str, Any] | None:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    def _internal_fail(code: str) -> None:
        internal_failures.append(code)

    cfg_path = root / M33B_CONFIG_PATH
    cfg: dict[str, Any] = {}
    if not cfg_path.is_file() or cfg_path.is_symlink():
        if require_complete:
            failures.append("m33b_config_missing")
    else:
        actual_cfg_sha = _sha256_file(cfg_path)
        if actual_cfg_sha != M33B_CONFIG_SHA256:
            failures.append("m33b_config_sha_mismatch")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            failures.append("m33b_config_unreadable")
            cfg = {}
        if cfg:
            if cfg.get("milestone") != M33B_AUDIT_IDENTIFIER or cfg.get("starting_checkpoint") != M33B_STARTING_GIT_SHA:
                _internal_fail("m33b_config_identity_mismatch")
            if len(cfg.get("panel", [])) != 8 or [r.get("id") for r in cfg.get("panel", [])] != list(PANEL_IDS):
                _internal_fail("m33b_config_panel_mismatch")
            eval_cfg = cfg.get("evaluation", {})
            if eval_cfg.get("bootstrap_replicates") != 2000 or eval_cfg.get("bootstrap_seed") != 3201:
                _internal_fail("m33b_config_bootstrap_lock_mismatch")
            cm = cfg.get("correction_model", {})
            if not (_close(cm.get("temperature"), 0.10) and _close(cm.get("lambda"), 0.10) and _close(cm.get("k06_coefficient_fixed"), 1.0)):
                _internal_fail("m33b_config_correction_lock_mismatch")
            td_cfg = cfg.get("temporal_destruction", {})
            if td_cfg.get("realizations") != 20 or td_cfg.get("seed_base") != 3301 or td_cfg.get("seed_step") != 37:
                _internal_fail("m33b_config_destruction_lock_mismatch")
            scope = cfg.get("scope", {})
            for key in (
                "cpu_only", "no_gpu", "no_new_dependencies", "no_environment_modification",
                "no_confirmation_access", "no_hidden_test_access", "no_full_data_refit",
                "no_kaggle_execution", "no_notebook_generation", "no_submission",
                "no_m34_advancement", "preserve_historical_artifacts",
                "aggregate_only_committed_reports",
            ):
                if scope.get(key) is not True:
                    _internal_fail(f"m33b_scope_guard_failed:{key}")

    try:
        from novartis_pfs.m33b.config import experiment_fingerprint, implementation_fingerprint

        impl_actual = implementation_fingerprint(root)
        actual_fp = experiment_fingerprint(M33B_CONFIG_SHA256)
    except Exception:
        impl_actual = {}
        actual_fp = ""
        _internal_fail("m33b_implementation_fingerprint_unavailable")

    support = _json(M33B_FEATURE_SUPPORT_JSON)
    crossfit = _json(M33B_CROSSFIT_VERIFICATION_JSON)
    paired = _json(M33B_PAIRED_COMPARISONS_JSON)
    destruction = _json(M33B_TEMPORAL_DESTRUCTION_JSON)
    robustness = _json(M33B_ROBUSTNESS_JSON)
    contribution = _json(M33B_FEATURE_CONTRIBUTION_JSON)
    decision = _json(M33B_QUALIFICATION_DECISION_JSON)
    runtime = _json(M33B_RUNTIME_INTEGRITY_JSON)

    for label, payload in (
        ("feature_support", support), ("crossfit_verification", crossfit),
        ("paired_comparisons", paired), ("temporal_destruction", destruction),
        ("robustness", robustness), ("feature_contribution", contribution),
        ("qualification_decision", decision), ("runtime_integrity", runtime),
    ):
        if payload is None:
            if require_complete:
                failures.append(f"m33b_report_missing_or_unreadable:{label}")

    # Stage A feature support and excess gate.
    if support is not None:
        sr = support.get("support_report", {})
        if sr.get("all_m33a_support_reproduced") is not True:
            _internal_fail("m33b_m33a_support_not_reproduced")
        gate = support.get("excess_support_gate", {})
        if gate.get("min_patients_ge2") != 100 or gate.get("min_nonzero") != 50:
            _internal_fail("m33b_excess_support_gate_definition_mismatch")
        if gate.get("passes") is not True or support.get("excess_support_gate_available") is not True:
            _internal_fail("m33b_excess_support_gate_not_passed")
        checks = sr.get("m33a_feature_checks", {})
        for feat, expected_nm, expected_nt in (
            ("P07_J09", 539, 539), ("P07_J10", 686, 677),
            ("P01_J11", 716, 414), ("P01_J03", 716, 64), ("P01_J01", 716, 51),
        ):
            rec = checks.get(feat, {})
            if rec.get("observed_nonmissing") != expected_nm or rec.get("observed_nontrivial") != expected_nt:
                _internal_fail(f"m33b_m33a_feature_support_mismatch:{feat}")
        j09 = sr.get("j09_distribution", {})
        if j09.get("n_computable") != 539 or j09.get("count_equal_0") != 131 or j09.get("count_between_0_and_1") != 251 or j09.get("count_equal_1") != 157:
            _internal_fail("m33b_j09_distribution_mismatch")
        ex = sr.get("j09_excess_support", {})
        if ex.get("n_patients_ge2_eligible_intervals") != 351 or ex.get("n_patients_nonzero_excess") != 182:
            _internal_fail("m33b_j09_excess_support_mismatch")
        synth = support.get("synthetic_excess_oracle", {})
        if synth.get("status") != "PASS" or synth.get("all_checks_passed") is not True:
            _internal_fail("m33b_excess_oracle_not_pass")
        corr = support.get("m33a_interpretation_corrections", {})
        for key in ("residual_variance_fraction", "temporal_destruction_sensitivity", "j09_support", "outcome_independent_scaling", "historical_preservation"):
            if not isinstance(corr.get(key), str) or not corr[key]:
                _internal_fail(f"m33b_m33a_interpretation_correction_missing:{key}")
        if support.get("aggregate_only_no_patient_identifiers") is not True:
            _internal_fail("m33b_feature_support_privacy_flag")

    # Cross-fit isolation and reference identity.
    if crossfit is not None:
        if crossfit.get("status") != "PASS" or crossfit.get("all_checks_passed") is not True:
            _internal_fail("m33b_crossfit_not_pass")
        cchecks = crossfit.get("crossfit_checks", {})
        for key in (
            "all_15_outer_folds_verified", "all_45_states_verified", "all_inner_folds_equal_3",
            "every_outer_training_patient_exactly_one_inner_oof",
            "inner_split_disjoint_cover_outer_training",
            "inner_split_disjoint_from_outer_validation_and_confirmation",
            "no_in_sample_k06_training_predictions", "no_k05_inner_substitution",
            "no_pooled_outer_oof_shortcut", "reference_k06_outer_primary_exact",
        ):
            if cchecks.get(key) is not True:
                _internal_fail(f"m33b_crossfit_check_failed:{key}")
        if cchecks.get("outer_fold_count") != 15:
            _internal_fail("m33b_crossfit_outer_fold_count")
        ref = crossfit.get("reference_k06_verification", {})
        if ref.get("status") != "PASS" or ref.get("all_checks_passed") is not True:
            _internal_fail("m33b_reference_not_pass")
        if not _close(ref.get("reconstructed_clean_primary"), 0.6537023243669238, 1e-12):
            _internal_fail("m33b_reference_primary_mismatch")
        if ref.get("primary_abs_diff") != 0.0 or ref.get("fold_count") != 15:
            _internal_fail("m33b_reference_fold_or_diff_mismatch")

    # Robustness panel, independent clean-primary aggregation, comparison and bootstrap arithmetic.
    panel_primaries: dict[str, dict[str, float]] = {}
    if robustness is not None:
        sp = robustness.get("scenario_primaries_by_row", {})
        if set(sp.keys()) != set(PANEL_IDS):
            _internal_fail("m33b_robustness_panel_mismatch")
        if len(robustness.get("all_45_evaluated_states", [])) != 45:
            _internal_fail("m33b_robustness_state_count")
        for rid in PANEL_IDS:
            if rid not in sp or len(sp[rid]) != 45:
                _internal_fail(f"m33b_robustness_scenarios_missing:{rid}")
                continue
            panel_primaries[rid] = {str(k): float(v) for k, v in sp[rid].items()}
            fs = robustness.get("fold_scores_by_scenario", {}).get("clean", {}).get(rid, {})
            if len(fs) != 15:
                _internal_fail(f"m33b_robustness_clean_fold_count:{rid}")
                continue
            rep_means = []
            for rep in ("2027", "2028", "2029"):
                vals = [float(v) for k, v in fs.items() if k.split(":")[0] == rep]
                if len(vals) != 5:
                    _internal_fail(f"m33b_robustness_repeat_fold_count:{rid}:{rep}")
                    break
                rep_means.append(fmean(vals))
            else:
                independent = fmean(rep_means)
                if not _close(independent, panel_primaries[rid].get("clean"), 1e-11):
                    _internal_fail(f"m33b_robustness_clean_primary_mismatch:{rid}")
            summary = robustness.get("row_summaries", {}).get(rid, {})
            if summary and not _close(summary.get("clean_primary"), panel_primaries[rid].get("clean"), 1e-11):
                _internal_fail(f"m33b_robustness_summary_clean_mismatch:{rid}")

    csv_rows: list[dict[str, str]] = []
    csv_path = root / M33B_CANDIDATE_COMPARISON_CSV
    if csv_path.is_file() and not csv_path.is_symlink():
        try:
            with csv_path.open(encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
        except Exception:
            failures.append("m33b_candidate_csv_unreadable")
        if len(csv_rows) != 8:
            _internal_fail("m33b_candidate_csv_row_count")
        elif [r.get("Candidate") for r in csv_rows] != list(PANEL_IDS):
            _internal_fail("m33b_candidate_csv_panel_mismatch")
        elif panel_primaries:
            for row in csv_rows:
                rid = row.get("Candidate", "")
                if not _close(row.get("Clean C"), panel_primaries.get(rid, {}).get("clean"), 1e-11):
                    _internal_fail(f"m33b_candidate_csv_clean_mismatch:{rid}")
                if not _close(
                    row.get("Clean delta vs REF_K06"),
                    float(panel_primaries.get(rid, {}).get("clean", float("nan"))) - float(panel_primaries.get("REF_K06", {}).get("clean", float("nan"))),
                    1e-11,
                ):
                    _internal_fail(f"m33b_candidate_csv_delta_mismatch:{rid}")
    elif require_complete:
        failures.append("m33b_candidate_csv_missing")

    if paired is not None:
        boot = paired.get("bootstrap", {})
        if boot.get("replicates") != 2000 or boot.get("valid_replicates") != 2000 or boot.get("invalid_or_skipped_replicates") != 0:
            _internal_fail("m33b_bootstrap_validity_counts")
        if boot.get("common_weights_across_all_models_scenarios_folds_repeats") is not True:
            _internal_fail("m33b_bootstrap_common_weights_flag")
        by_interval = {
            (str(i.get("comparison_type")), str(i.get("candidate")), i.get("comparator")): i
            for i in boot.get("intervals", [])
        }
        comparisons = paired.get("comparisons", [])
        required_pairs: list[tuple[str, str]] = []
        for role in ("primary", "secondary", "attribution"):
            for pair in cfg.get("evaluation", {}).get("required_comparisons", {}).get(role, []):
                if isinstance(pair, list) and len(pair) == 2:
                    required_pairs.append((str(pair[0]), str(pair[1])))
        if not required_pairs:
            _internal_fail("m33b_required_comparisons_missing_from_config")
        actual_pairs = {(str(c.get("candidate")), str(c.get("comparator"))) for c in comparisons}
        if len(comparisons) != len(required_pairs) or not set(required_pairs).issubset(actual_pairs):
            _internal_fail("m33b_required_comparison_set_mismatch")
        for comp in comparisons:
            cand, ref = str(comp.get("candidate")), str(comp.get("comparator"))
            if not _close(comp.get("observed_primary_delta"), float(comp.get("candidate_clean_primary")) - float(comp.get("comparator_clean_primary")), 1e-11):
                _internal_fail(f"m33b_paired_delta_mismatch:{cand}:{ref}")
            if cand in panel_primaries and not _close(comp.get("candidate_clean_primary"), panel_primaries[cand].get("clean"), 1e-11):
                _internal_fail(f"m33b_paired_candidate_primary_mismatch:{cand}:{ref}")
            if ref in panel_primaries and not _close(comp.get("comparator_clean_primary"), panel_primaries[ref].get("clean"), 1e-11):
                _internal_fail(f"m33b_paired_comparator_primary_mismatch:{cand}:{ref}")
            iv = by_interval.get(("clean_delta", cand, ref))
            if not iv:
                _internal_fail(f"m33b_bootstrap_clean_delta_interval_missing:{cand}:{ref}")
            else:
                if not _close(iv.get("observed"), comp.get("observed_primary_delta"), 1e-11):
                    _internal_fail(f"m33b_bootstrap_clean_delta_observed_mismatch:{cand}:{ref}")
                if iv.get("valid_replicates") != 2000 or iv.get("invalid_or_skipped_replicates") != 0:
                    _internal_fail(f"m33b_bootstrap_clean_delta_validity:{cand}:{ref}")
            tr = comp.get("bootstrap_transfer_mean_delta")
            if not isinstance(tr, dict) or not _close(tr.get("observed"), comp.get("transfer_proxy_mean_delta_observed"), 1e-11):
                _internal_fail(f"m33b_bootstrap_transfer_observed_mismatch:{cand}:{ref}")
        if panel_primaries:
            h_primary = panel_primaries.get("CTRL_TEMPORAL_DESTRUCTION", {}).get("clean")
            h_iv = by_interval.get(("clean_primary_absolute", "CTRL_TEMPORAL_DESTRUCTION", None))
            if not h_iv or not _close(h_iv.get("observed"), h_primary, 1e-11):
                _internal_fail("m33b_bootstrap_h_observed_mismatch")
            fh = next((c for c in comparisons if c.get("candidate") == "TEMPORAL_COMBINED" and c.get("comparator") == "CTRL_TEMPORAL_DESTRUCTION"), None)
            if fh is None or not _close(fh.get("observed_primary_delta"), float(panel_primaries.get("TEMPORAL_COMBINED", {}).get("clean")) - float(h_primary), 1e-11):
                _internal_fail("m33b_f_h_mean_arithmetic_mismatch")

    if destruction is not None:
        ccp = destruction.get("correction_control_performance", {})
        h_list = ccp.get("h_clean_realization_primaries", [])
        if len(h_list) != 20:
            _internal_fail("m33b_destruction_realization_count")
        else:
            h_mean = fmean(float(x) for x in h_list)
            h_primary = panel_primaries.get("CTRL_TEMPORAL_DESTRUCTION", {}).get("clean")
            if h_primary is not None and not _close(h_mean, h_primary, 1e-11):
                _internal_fail("m33b_destruction_h_mean_mismatch")
            if not _close(ccp.get("F_minus_mean_H"), float(ccp.get("F_clean_primary")) - h_mean, 1e-11):
                _internal_fail("m33b_destruction_f_minus_mean_h_mismatch")
            if ccp.get("F_realizations_exceeded") != sum(1 for x in h_list if float(ccp.get("F_clean_primary")) > float(x)):
                _internal_fail("m33b_destruction_f_exceeded_count_mismatch")
            if ccp.get("F_realizations_total") != 20:
                _internal_fail("m33b_destruction_f_total_mismatch")
            if ccp.get("F_clean_primary") is not None and panel_primaries and not _close(ccp.get("F_clean_primary"), panel_primaries.get("TEMPORAL_COMBINED", {}).get("clean"), 1e-11):
                _internal_fail("m33b_destruction_f_clean_mismatch")
        mpc = destruction.get("marginal_preservation_checks", {})
        if mpc.get("total_violations_across_45_scenarios_all_realizations") != 0 or mpc.get("exact_multiset_preservation") is not True:
            _internal_fail("m33b_destruction_marginal_preservation_failed")
        fld = destruction.get("feature_level_clean_diagnostics", {})
        if fld.get("realizations") != 20 or fld.get("marginal_preservation_exact") is not True:
            _internal_fail("m33b_destruction_feature_level_support_failed")

    if contribution is not None:
        if contribution.get("aggregate_only_no_patient_identifiers") is not True:
            _internal_fail("m33b_feature_contribution_privacy_flag")
        for key in ("coefficients", "correction_behavior_clean", "support_strata_descriptive"):
            if not isinstance(contribution.get(key), dict) or not contribution[key]:
                _internal_fail(f"m33b_feature_contribution_missing_section:{key}")

    if decision is not None:
        status = decision.get("final_scientific_status")
        if status not in M33B_ALLOWED_FINAL_STATUSES:
            _internal_fail("m33b_decision_status_invalid")
        if decision.get("status_token") != status:
            _internal_fail("m33b_decision_status_token_mismatch")
        precedence = cfg.get("status_precedence", [])
        if decision.get("status_precedence") != precedence:
            _internal_fail("m33b_decision_precedence_mismatch")
        primary_checks = decision.get("primary_candidate_checks", {})
        primary_pass = bool(primary_checks) and all(bool(v.get("passed")) for v in primary_checks.values())
        if decision.get("primary_candidate_all_checks_pass") is not primary_pass:
            _internal_fail("m33b_decision_primary_pass_inconsistent")
        secondary = decision.get("secondary_candidates", {})
        secondary_passing = [k for k, v in secondary.items() if v.get("passed") is True]
        if sorted(decision.get("secondary_candidates_passing", [])) != sorted(secondary_passing):
            _internal_fail("m33b_decision_secondary_passing_inconsistent")
        integrity = decision.get("integrity_failures", [])
        if integrity:
            expected_status = "M33B_BLOCKED_INTEGRITY_OR_RUNTIME"
        elif decision.get("partial_campaign") is True:
            expected_status = "M33B_PARTIAL_CAMPAIGN_RESUMABLE"
        elif primary_pass:
            expected_status = "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED"
        elif secondary_passing:
            expected_status = "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW"
        elif decision.get("temporal_signal_explained_by_controls") is True:
            expected_status = "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS"
        else:
            expected_status = "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN"
        if status != expected_status:
            _internal_fail("m33b_decision_precedence_application_inconsistent")
        if decision.get("automatic_k07_authorization") is not False or decision.get("no_automatic_promotion") is not True:
            _internal_fail("m33b_decision_automatic_promotion_guard_failed")
        if decision.get("no_notebook_or_submission") is not True:
            _internal_fail("m33b_decision_notebook_submission_guard_failed")

    if runtime is not None:
        if runtime.get("integrity_failures") != []:
            _internal_fail("m33b_runtime_integrity_failures_nonempty")
        if runtime.get("status_token") != (decision or {}).get("final_scientific_status") or runtime.get("final_status") != (decision or {}).get("final_scientific_status"):
            _internal_fail("m33b_runtime_status_mismatch")
        if runtime.get("config_sha256") != M33B_CONFIG_SHA256 or runtime.get("starting_checkpoint") != M33B_STARTING_GIT_SHA:
            _internal_fail("m33b_runtime_config_or_checkpoint_mismatch")
        if runtime.get("experiment_fingerprint") != actual_fp:
            _internal_fail("m33b_runtime_experiment_fingerprint_mismatch")
        if impl_actual and runtime.get("implementation", {}).get("combined_sha256") != impl_actual.get("combined_sha256"):
            _internal_fail("m33b_runtime_implementation_sha_mismatch")
        if impl_actual and runtime.get("implementation", {}).get("files") != impl_actual.get("files"):
            _internal_fail("m33b_runtime_implementation_files_mismatch")
        if runtime.get("cpu_only") is not True or runtime.get("no_gpu") is not True or runtime.get("no_new_dependencies") is not True:
            _internal_fail("m33b_runtime_cpu_dependency_guard_failed")
        if runtime.get("environment_modified") is not False:
            _internal_fail("m33b_runtime_environment_modified")
        if runtime.get("no_confirmation_or_hidden_access") is not True or runtime.get("no_full_data_refit") is not True or runtime.get("no_notebook_or_submission") is not True:
            _internal_fail("m33b_runtime_scope_guard_failed")
        run = runtime.get("runtime", {})
        if not (run.get("within_wall_budget") is True and run.get("within_hard_rss_limit") is True and run.get("within_target_rss") is True):
            _internal_fail("m33b_runtime_budget_or_rss_flag_failed")
        if run.get("max_cpu_threads") != 4 or not _close(run.get("wall_budget_seconds"), 2400, 1e-9) or not _close(run.get("hard_rss_gib"), 10.0, 1e-9):
            _internal_fail("m33b_runtime_limit_contract_mismatch")
        try:
            if float(run.get("wall_seconds")) > float(run.get("wall_budget_seconds")) or float(run.get("peak_rss_gib")) > float(run.get("hard_rss_gib")):
                _internal_fail("m33b_runtime_budget_exceeded")
        except Exception:
            _internal_fail("m33b_runtime_values_unreadable")
        if len(run.get("per_fold_timings", [])) != 15:
            _internal_fail("m33b_runtime_fold_timing_count")
        synth = runtime.get("synthetic_numerical_verification", {})
        if synth.get("status") != "PASS" or synth.get("all_checks_passed") is not True:
            _internal_fail("m33b_runtime_synthetic_verification_not_pass")
        for key in ("stress_specific_checks", "invariance_checks"):
            vals = runtime.get(key, {})
            if not isinstance(vals, dict) or not vals or not all(v is True for v in vals.values()):
                _internal_fail(f"m33b_runtime_{key}_failed")
        for key in ("DIAG_REMOVE_VS", "DIAG_REMOVE_ECOG", "DIAG_REMOVE_ECG"):
            checks = runtime.get("modality_removal_checks", {}).get(key, {})
            bools = [v for v in checks.values() if isinstance(v, bool)]
            if not bools or not all(bools):
                _internal_fail(f"m33b_runtime_modality_removal_failed:{key}")
        protected = runtime.get("protected_evidence", {})
        if protected.get("status") != "PASS" or protected.get("raw_csv_unchanged") is not True or protected.get("raw_csv_count") != 19 or protected.get("private_m9_4b_artifacts_verified_hash_only") != 4 or protected.get("third_party_notebook_unchanged") is not True or protected.get("root_submission_csv_absent") is not True:
            _internal_fail("m33b_runtime_protected_evidence_failed")
        privacy = runtime.get("privacy_scan", {})
        if privacy.get("clean") is not True or privacy.get("standalone_16hex_identifier_hits") != 0:
            _internal_fail("m33b_runtime_privacy_scan_failed")

    md_path = root / M33B_REPORT_MD
    md_status = None
    if not md_path.is_file():
        if require_complete:
            failures.append("m33b_markdown_report_missing")
    else:
        try:
            md_text = md_path.read_text(encoding="utf-8")
            for heading in _REQUIRED_HEADINGS:
                if heading not in md_text:
                    failures.append(f"m33b_markdown_heading_missing:{heading}")
            if "**Final status:**" not in md_text:
                failures.append("m33b_markdown_status_missing")
            for status in M33B_ALLOWED_FINAL_STATUSES:
                if status in md_text:
                    md_status = status
                    break
            if md_status is None:
                failures.append("m33b_markdown_status_token_missing")
            if (decision or {}).get("final_scientific_status") not in (None, md_status):
                _internal_fail("m33b_markdown_status_mismatch")
        except Exception:
            failures.append("m33b_markdown_report_unreadable")

    failures.extend(sorted(set(internal_failures)))
    protected_status = "PASS" if runtime is not None and runtime.get("protected_evidence", {}).get("status") == "PASS" and not any(
        f.startswith("m33b_runtime_protected_evidence") for f in internal_failures
    ) else "FAIL"
    internal_status = "PASS" if not internal_failures else "FAIL"
    passed = not failures
    return {
        "schema_version": "m33b-deliverable-verification-v1",
        "audit_identifier": M33B_AUDIT_IDENTIFIER,
        "starting_git_sha": M33B_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M33B_AUTHORIZED_EXACT),
        "registered_report_count": len(M33B_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M33B_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "internal_consistency_status": internal_status,
        "protected_evidence_status": protected_status,
        "final_status": (decision or {}).get("final_status") or (decision or {}).get("final_scientific_status"),
        "markdown_status": md_status,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }
