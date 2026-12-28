"""Deterministic M23 aggregate report writers and Markdown completion report."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import (
    ALL_CONFIG_IDS,
    M23_CONFIG_PATH,
    M23_STARTING_CHECKPOINT,
    M23A_CONFIG_IDS,
    M23B_CONFIG_IDS,
    canonical_json,
    parse_configuration_id,
)


class M23ReportingError(RuntimeError):
    """Invalid M23 report serialization or identity contract."""


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    if "config_sha256" not in payload or "experiment_fingerprint" not in payload:
        raise M23ReportingError(f"Report missing M23 identity: {path.name}")
    if payload.get("aggregate_only_no_patient_identifiers") is not True:
        raise M23ReportingError(f"Report missing aggregate-only flag: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise M23ReportingError("Empty candidate comparison rows")
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue(), encoding="utf-8")


def _fmt(v: Any, digits: int = 6) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def build_answers(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    matched = reports["m23_matched_comparisons.json"]["by_pair_key"]
    boot = {(e["candidate"], e["comparator"]): e for e in reports["m23_paired_comparisons.json"]["comparisons"]}
    font = reports["m23_factorial_interactions.json"]
    dec = reports["m23_decision_assessment.json"]
    tie = reports["m23_pair_tie_diagnostics.json"]
    mismatch = reports["m23_reference_distribution_mismatch.json"]
    tox = reports["m23_toxicity_sensitivity.json"]
    robust = reports["m23_robustness_results.json"]
    prim = dec["candidate_clean_primaries"]

    def delta(a: str, b: str) -> float:
        return float(matched[f"{a}__vs__{b}"]["observed_clean_primary_delta"]) if f"{a}__vs__{b}" in matched else float(prim[a] - prim[b])
    def boot_ci(a: str, b: str) -> str:
        e = boot.get((a, b))
        if not e:
            return "CI NA"
        return f"CI [{e['bootstrap_delta_ci_95_low']:+.6f}, {e['bootstrap_delta_ci_95_high']:+.6f}]"
    def row(a: str, b: str) -> Mapping[str, Any]:
        return matched[f"{a}__vs__{b}"]
    # Q1
    ic = tie["interpolation_comparison"]
    n01 = row("V0_N01", "V0_N00")
    q1 = (
        f"Continuous N01 removed {ic['V0_N01_vs_V0_N00']['new_ties_removed_by_continuous_interpolation']} newly introduced component-tie pair instances relative to step N00 "
        f"(step new ties sum {ic['V0_N01_vs_V0_N00']['step_new_ties_sum_components']} vs continuous {ic['V0_N01_vs_V0_N00']['continuous_new_ties_sum_components']}); "
        f"N01 clean delta vs N00 {n01['observed_clean_primary_delta']:+.6f} ({boot_ci('V0_N01','V0_N00')}), nonnegative folds {n01['nonnegative_fold_count']}/15. "
        f"Technical interpolation qualification: {dec['H4_original_m19r_assessment']['interpolation_technical_assessment']['technical_qualification']}; "
        f"normalization mechanism N01 qualified: {dec['normalization_mechanism_qualification']['V0_N01']['qualified']}. "
        + ("Continuous interpolation removed expected ties and showed a positive clean concordance change, but qualification additionally depends on the predeclared gates." if n01['observed_clean_primary_delta'] > 0 else "Continuous interpolation removed expected ties but did not improve clean concordance.")
    )
    # Q2
    cf = dec["H4_original_m19r_assessment"]["crossfit_reference_assessment"]
    q2 = (
        f"Crossfit lower mean KS than in-sample on {cf['components_with_crossfit_lower_mean_ks_count']}/3 components (required {cf['required_components']}); "
        f"mean KS insample vs validation: A0 {mismatch['crossfit_vs_insample_targeted_summary']['A0']['mean_ks_insample_vs_validation']:.4f} → crossfit {mismatch['crossfit_vs_insample_targeted_summary']['A0']['mean_ks_crossfit_vs_validation']:.4f}, "
        f"B0 {mismatch['crossfit_vs_insample_targeted_summary']['B0']['mean_ks_insample_vs_validation']:.4f} → {mismatch['crossfit_vs_insample_targeted_summary']['B0']['mean_ks_crossfit_vs_validation']:.4f}, "
        f"C0 {mismatch['crossfit_vs_insample_targeted_summary']['C0']['mean_ks_insample_vs_validation']:.4f} → {mismatch['crossfit_vs_insample_targeted_summary']['C0']['mean_ks_crossfit_vs_validation']:.4f}. "
        f"Predictive matched clean deltas: N02−N00 {delta('V0_N02','V0_N00'):+.6f} ({boot_ci('V0_N02','V0_N00')}); N03−N01 {delta('V0_N03','V0_N01'):+.6f} ({boot_ci('V0_N03','V0_N01')}); "
        f"crossfit reference qualification: {cf['crossfit_reference_qualification']}."
    )
    # Q3
    q3 = (
        f"Raw-geometry effects: at ECDF scale N08−N00 {delta('V0_N08','V0_N00'):+.6f} ({boot_ci('V0_N08','V0_N00')}); at raw scale N07−N09 {delta('V0_N07','V0_N09'):+.6f} ({boot_ci('V0_N07','V0_N09')}). "
        f"Scale effects: with ECDF geometry N09−N00 {delta('V0_N09','V0_N00'):+.6f} ({boot_ci('V0_N09','V0_N00')}); with raw geometry N07−N08 {delta('V0_N07','V0_N08'):+.6f} ({boot_ci('V0_N07','V0_N08')}). "
        f"Geometry×scale interaction contrast {font['interactions'][1]['observed_primary_interaction']:+.6f} ({font['interactions'][1]['bootstrap']['bootstrap_ci_95_low']:+.6f}, {font['interactions'][1]['bootstrap']['bootstrap_ci_95_high']:+.6f}). "
        + "The matched scale contrasts versus geometry contrasts determine whether relative scale or score geometry dominates; effective influence diagnostics are reported separately and are not new clinical information."
    )
    # Q4
    n08 = row("V0_N08", "V0_N00")
    q4 = (
        f"V0_N08 variance-matched raw C vs V0_N00: clean delta {n08['observed_clean_primary_delta']:+.6f} ({boot_ci('V0_N08','V0_N00')}), nonnegative folds {n08['nonnegative_fold_count']}/15, "
        f"worst frozen delta {n08['worst_frozen_score_delta']:+.6f}, mean frozen {n08['mean_frozen_score_delta']:+.6f}, worst/mean schedule {n08['worst_schedule_score_delta']:+.6f}/{n08['mean_schedule_score_delta']:+.6f}; "
        f"mechanism qualified: {dec['normalization_mechanism_qualification']['V0_N08']['qualified']}."
    )
    # Q5
    n09 = row("V0_N09", "V0_N00")
    q5 = (
        f"V0_N09 variance-matched ECDF C vs V0_N00: clean delta {n09['observed_clean_primary_delta']:+.6f} ({boot_ci('V0_N09','V0_N00')}), nonnegative folds {n09['nonnegative_fold_count']}/15, "
        f"mean frozen {n09['mean_frozen_score_delta']:+.6f}, mean schedule {n09['mean_schedule_score_delta']:+.6f}, mechanism qualified: {dec['normalization_mechanism_qualification']['V0_N09']['qualified']}. "
        f"Compare N08−N00 {delta('V0_N08','V0_N00'):+.6f} and N07−N09 {delta('V0_N07','V0_N09'):+.6f} to assess whether raw geometry adds beyond ECDF geometry at matched scale."
    )
    # Q6
    q6 = (
        f"Standard Z N05−N00 {delta('V0_N05','V0_N00'):+.6f} ({boot_ci('V0_N05','V0_N00')}), qualified {dec['normalization_mechanism_qualification']['V0_N05']['qualified']}; "
        f"robust Z N06−N00 {delta('V0_N06','V0_N00'):+.6f} ({boot_ci('V0_N06','V0_N00')}), N06−N05 {delta('V0_N06','V0_N05'):+.6f} ({boot_ci('V0_N06','V0_N05')}), qualified {dec['normalization_mechanism_qualification']['V0_N06']['qualified']}. "
        f"Worst frozen deltas N05 {row('V0_N05','V0_N00')['worst_frozen_score_delta']:+.6f}, N06 {row('V0_N06','V0_N00')['worst_frozen_score_delta']:+.6f}; worst schedule deltas {row('V0_N05','V0_N00')['worst_schedule_score_delta']:+.6f}/{row('V0_N06','V0_N00')['worst_schedule_score_delta']:+.6f}."
    )
    # Q7
    n04 = row("V0_N04", "V0_N00")
    q7 = (
        f"Gaussian quantile N04−N00 clean delta {n04['observed_clean_primary_delta']:+.6f} ({boot_ci('V0_N04','V0_N00')}), N04−N01 {delta('V0_N04','V0_N01'):+.6f} ({boot_ci('V0_N04','V0_N01')}), "
        f"qualified {dec['normalization_mechanism_qualification']['V0_N04']['qualified']}, worst frozen {n04['worst_frozen_score_delta']:+.6f}, worst schedule {n04['worst_schedule_score_delta']:+.6f}. "
        "Gaussian clipping rates and boundary ties are reported in the geometry diagnostics."
    )
    # Q8 / Q9
    v4e = row("V4_N08", "V0_N00")
    v4n = row("V4_N00", "V0_N00")
    q8 = (
        f"B02_BURDEN + R07 projected geometry: primary deployment V4_N08−V0_N00 clean delta {v4e['observed_clean_primary_delta']:+.6f} ({boot_ci('V4_N08','V0_N00')}), "
        f"worst frozen {v4e['worst_frozen_score_delta']:+.6f}, mean frozen {v4e['mean_frozen_score_delta']:+.6f}, complete toxicity absence delta {v4e['complete_toxicity_absence_delta_vs_comparator']:+.6f}, "
        f"Route A/B {dec['ensemble_routes']['V4_N08']['route_a_pass']}/{dec['ensemble_routes']['V4_N08']['route_b_pass']}; "
        f"V4_N00−V0_N00 {v4n['observed_clean_primary_delta']:+.6f} ({boot_ci('V4_N00','V0_N00')}), integration gate qualified {dec['component_integration_qualification']['V4_N08']['qualified']} (N08), {dec['component_integration_qualification']['V4_N00']['qualified']} (N00)."
    )
    v5e = row("V5_N08", "V0_N00")
    v5n = row("V5_N00", "V0_N00")
    q9 = (
        f"B02_BURDEN + R08 clinical-block Ridge: secondary V5_N08−V0_N00 clean delta {v5e['observed_clean_primary_delta']:+.6f} ({boot_ci('V5_N08','V0_N00')}), "
        f"worst frozen {v5e['worst_frozen_score_delta']:+.6f}, mean frozen {v5e['mean_frozen_score_delta']:+.6f}, complete toxicity absence delta {v5e['complete_toxicity_absence_delta_vs_comparator']:+.6f}, "
        f"Route A/B {dec['ensemble_routes']['V5_N08']['route_a_pass']}/{dec['ensemble_routes']['V5_N08']['route_b_pass']}; "
        f"V5_N00−V0_N00 {v5n['observed_clean_primary_delta']:+.6f} ({boot_ci('V5_N00','V0_N00')}), integration gate qualified {dec['component_integration_qualification']['V5_N08']['qualified']} (N08), {dec['component_integration_qualification']['V5_N00']['qualified']} (N00)."
    )
    # Q10
    inter_lines = []
    for name, rec in ((r["name"], r) for r in font["interactions"]):
        inter_lines.append(f"{name} {rec['observed_primary_interaction']:+.6f} (CI [{rec['bootstrap']['bootstrap_ci_95_low']:+.6f},{rec['bootstrap']['bootstrap_ci_95_high']:+.6f}])")
    q10 = (
        "Component factorial interaction estimates (paired folds, common-weight bootstrap): " + "; ".join(inter_lines) + ". "
        "Positive interactions favor additive/complementary joint replacement; negative interactions indicate antagonism/redundancy. "
        "Single-component B2/C7/C8 effects and matched architecture comparisons are in the factorial and matched reports; no architecture is selected post hoc."
    )
    # Q11
    tox_models = tox["per_configuration"]
    sorted_by_tox = sorted(ALL_CONFIG_IDS, key=lambda c: (-tox_models[c]["complete_toxicity_absence_primary"], c))
    q11 = "Complete toxicity-absence performance (scenario M12C_S_TOXICITY_ABSENT) and delta vs V0_N00 for all configurations: " + "; ".join(
        f"{c} {tox_models[c]['complete_toxicity_absence_primary']:.6f} ({tox_models[c]['complete_toxicity_absence_delta_vs_V0_N00']:+.6f})" for c in sorted_by_tox[:8]
    ) + ". Complete ranking for all 25 configurations is in m23_toxicity_sensitivity.json. B2-containing configurations are paired with matched no-B2 controls in that report."
    # Q12
    routes = dec["route_passed_candidates"]
    q12 = (
        (f"Under the locked rules Route A/B passed for: {', '.join(routes)}; this would justify only a separately authorized deployment investigation, never automatic submission." if routes else
         f"No. No candidate passed Route A or Route B; principal status is {dec['principal_status']}. K03 and K04.1a remain immutable deployment references; no Kaggle deployment authorization, notebook or submission is justified by M23.")
    )
    # Q13 contradictions
    contradictions = []
    if dec["principal_status"] == "M23_NEGATIVE_SCREENING_RESULT":
        contradictions.append("the locked panel produced no qualifying predictive route")
    if not dec["normalization_mechanism_qualification"]["V0_N08"]["qualified"]:
        contradictions.append("variance-matched raw C did not meet normalization qualification gates")
    if not dec["normalization_mechanism_qualification"]["V0_N09"]["qualified"]:
        contradictions.append("variance-matched ECDF C did not meet normalization qualification gates")
    if not dec["H4_original_m19r_assessment"]["crossfit_reference_assessment"]["crossfit_reference_qualification"]:
        contradictions.append("cross-fitted references did not qualify predictively even if KS mismatch changed")
    if not dec["H4_original_m19r_assessment"]["H4_mechanism_predictively_supported"]:
        contradictions.append("original H4 reference-provenance predictive qualification was not supported")
    for cid in ("V4_N08", "V5_N08"):
        if not (dec["ensemble_routes"][cid]["route_a_pass"] or dec["ensemble_routes"][cid]["route_b_pass"]):
            contradictions.append(f"{cid} did not pass an ensemble Route")
    if delta("V0_N04", "V0_N00") <= 0:
        contradictions.append("Gaussian quantile normalization did not improve clean concordance")
    if delta("V0_N05", "V0_N00") <= 0 and delta("V0_N06", "V0_N00") <= 0:
        contradictions.append("neither standard nor robust Z-score improved clean concordance")
    if all(r["observed_primary_interaction"] <= 0 for r in font["interactions"] if r["name"].startswith("I_B2_")):
        contradictions.append("B2×C7 and B2×C8 interactions were nonpositive at all normalizations")
    q13 = "Observations that contradict an expectation of automatic improvement: " + "; ".join(contradictions) + ". Condition-specific numerical values and intervals are in the canonical JSON reports; negative results are scientifically acceptable and do not trigger automatic promotion."
    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7, "Q8": q8, "Q9": q9, "Q10": q10, "Q11": q11, "Q12": q12, "Q13": q13}


def build_markdown(
    context: Any,
    config: Mapping[str, Any],
    reports: Mapping[str, Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
    candidate_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = []
    def p(s: str = "") -> None:
        lines.append(s)
    dec = reports["m23_decision_assessment.json"]
    ref = reports["m23_reference_reconstruction.json"]
    mathv = reports["m23_mathematical_verification.json"]
    crossfit = reports["m23_crossfit_integrity.json"]
    dist = reports["m23_score_distribution_audit.json"]
    mismatch = reports["m23_reference_distribution_mismatch.json"]
    a = reports["m23a_normalization_cv_results.json"]
    b = reports["m23b_component_integration_results.json"]
    fact = reports["m23_factorial_interactions.json"]
    comp = reports["m23_complementarity.json"]
    infl = reports["m23_component_influence.json"]
    tie = reports["m23_pair_tie_diagnostics.json"]
    margin = reports["m23_ab_margin_decomposition.json"]
    rob = reports["m23_robustness_results.json"]
    sched = reports["m23_schedule_results.json"]
    tox = reports["m23_toxicity_sensitivity.json"]
    paired = reports["m23_paired_comparisons.json"]
    protected = reports["m23_protected_evidence_audit.json"]
    runtime = reports.get("m23_runtime_resources.json")
    by_pair = reports["m23_matched_comparisons.json"]["by_pair_key"]
    answers = build_answers(reports)

    p("# M23 — Score Normalization, Distribution Geometry and Ensemble Integration")
    p()
    p(f"- **Principal scientific status:** `{dec['principal_status']}`")
    p(f"- **Execution completeness:** `{dec['execution_status']}`")
    p(f"- **Starting checkpoint:** `{M23_STARTING_CHECKPOINT}`")
    p(f"- **Locked configuration:** `{M23_CONFIG_PATH}`")
    p(f"- **Config SHA-256:** `{config_sha}`")
    p(f"- **Experiment fingerprint:** `{fingerprint}`")
    p(f"- **Date:** {config['date']}")
    p("- **Deployment disposition:** K03/K04.1a remain immutable; no automatic promotion, notebook, Kaggle execution or submission")
    p()
    p("## 1. Executive summary")
    p()
    p(f"Principal status: **`{dec['principal_status']}`** — {dec['principal_status_reason']} All 25 locked unique configurations (10 M23A normalizations × shared V0 + 18 M23B architecture×normalization rows = 25 unique) were evaluated directly on all 15 frozen M3 outer folds and all 36 validation-only stresses. Integrity: protected `{protected['status']}`, reference `{ref['status']}`, synthetic mathematical verification {mathv['passed_count']}/{mathv['check_count']} PASS, crossfit integrity `{crossfit['status']}`, paired bootstrap {paired['valid_replicates']}/{paired['resamples']} valid.")
    p()
    p("## 2. Reference reconstruction")
    p()
    p(f"Status: `{ref['status']}`; all checks passed: `{ref['all_checks_passed']}`. Component primaries (raw / step-ECDF normalized):")
    p()
    p("| Component | Raw primary | Step-ECDF primary |")
    p("|---|---:|---:|")
    for comp_id in ("A0", "B0", "B2", "C0", "C7", "C8"):
        p(f"| {comp_id} | {_fmt(ref['component_reference_primaries']['raw'][comp_id])} | {_fmt(ref['component_reference_primaries']['step_ecdf_normalized'][comp_id])} |")
    p()
    p(f"Reference targets within tolerance: `{ref['checks']['all_reference_targets_within_tolerance']}`; B2 model fingerprint/schema exact all folds: `{ref['B2_model_fingerprint_and_schema_exact_all_folds']}`. Full target checks are in `reports/m23_reference_reconstruction.json`.")
    p()
    p("## 3. Score distribution audit (descriptive only; training-only fit)")
    p()
    p(f"Quantiles: {', '.join(str(q) for q in config['diagnostic_protocol']['quantiles'])}. Training reference and clean validation per component/fold statistics, raw ties, normalized ties, boundary saturation, out-of-range fractions, correlations and comparable-pair margins are in `reports/m23_score_distribution_audit.json`.")
    p()
    p("Mean validation-vs-training mean KS statistics (insample vs validation / crossfit vs validation for A/B/C):")
    p()
    p("| Component | Mean KS insample→validation | Mean KS crossfit→validation |")
    p("|---|---:|---:|")
    for comp_id in ("A0", "B0", "C0", "B2", "C7", "C8"):
        s = mismatch["summary"][comp_id]
        cf_ks = s.get("crossfit_vs_validation", {}).get("ks") if s.get("crossfit_vs_validation") else None
        p(f"| {comp_id} | {_fmt(s['insample_vs_validation']['ks'], 6)} | {_fmt(cf_ks, 6)} |")
    p()
    p(f"Crossfit lower mean KS on {mismatch['components_with_crossfit_lower_mean_ks_count']}/3 required components (qualification met: `{mismatch['distribution_mismatch_reduction_qualification_met']}`).")
    p()
    p("## 4. Exact normalization definitions")
    p()
    for nid, spec in config["normalization_definitions"].items():
        if not isinstance(spec, dict):
            continue
        p(f"- **{nid}**: {spec.get('method', '')}. Reference: {spec.get('reference', spec.get('C_definitions', ''))}. Aggregation: {spec.get('aggregation', '')}. Tail/epsilon/quantile details: {spec.get('tail_scale', spec.get('epsilon', spec.get('quantile_method', spec.get('scale', ''))))}.")
    p()
    p("All transforms are fitted on permitted training-reference raw predictions only; no validation/query-derived fit or jitter is used.")
    p()
    p("## 5. Cross-fitted reference integrity")
    p()
    p(f"Status `{crossfit['status']}`, checks `{crossfit['checks']}`. Max normalized parity differences against accepted M19 inner crossfit: {json.dumps(crossfit['max_normalized_abs_diff_vs_accepted_M19_inner_crossfit'])}. Raw inner-validation predictions (not normalized ECDF values) are used for N02/N03; 135 inner component fits (15 folds × 3 inner folds × A/B/C) with strict inner-training-only preprocessing/models and complete one-to-one coverage.")
    p()
    p("## 6. Mathematical and isolation verification")
    p()
    p(f"{mathv['passed_count']}/{mathv['check_count']} synthetic checks passed; failed count `{mathv['failed_count']}`. Checks include exact midrank ECDF, duplicates, knots, monotonicity, exponential lower/upper tails, extreme finite scores, degenerate failures, Gaussian/Z/robust conventions, moment matching, affine/scaling behavior, raw-C surrogate, equal weights, training-only fit, serialization immutability, empty/single/batch/row-order/ID invariance, non-finite rejection and crossfit coverage.")
    p()
    p("## 7. M23A normalization results")
    p()
    p("| Configuration | Normalization | Clean primary | Δ vs V0_N00 | CI low | CI high | Nonneg folds | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Normalization qualified |")
    p("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for cid in M23A_CONFIG_IDS:
        r = a["candidates"][cid]
        b_ = r["bootstrap_vs_V0_N00"]
        q = dec["normalization_mechanism_qualification"].get(cid)
        p(f"| {cid} | {r['normalization_id']} | {_fmt(r['primary']['primary_c_index'])} | {_fmt(r['clean_primary_delta_vs_V0_N00'])} | {_fmt(b_['bootstrap_delta_ci_95_low'] if b_ else 0.0)} | {_fmt(b_['bootstrap_delta_ci_95_high'] if b_ else 0.0)} | {r['paired_delta_vs_V0_N00']['nonnegative_fold_count'] if r['paired_delta_vs_V0_N00'] else 15} | {_fmt(by_pair.get(cid+'__vs__V0_N00',{}).get('worst_frozen_score_delta'))} | {_fmt(by_pair.get(cid+'__vs__V0_N00',{}).get('mean_frozen_score_delta'))} | {_fmt(by_pair.get(cid+'__vs__V0_N00',{}).get('worst_schedule_score_delta'))} | {_fmt(by_pair.get(cid+'__vs__V0_N00',{}).get('mean_schedule_score_delta'))} | {q['qualified'] if q else 'reference'} |")
    p()
    p("## 8. M23B component integration results")
    p()
    p("| Configuration | Architecture | Components | Normalization | Clean primary | Δ vs matched V0 | Δ vs V0_N00 | Worst frozen Δ vs V0 | Mean frozen Δ | Complete toxicity absence Δ vs V0 | Integration qualified |")
    p("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for cid in M23B_CONFIG_IDS:
        r = b["candidates"][cid]
        rowv0 = by_pair.get(f"{cid}__vs__V0_N00")
        matched_v0 = by_pair.get(f"{cid}__vs__V0_{r['normalization_id']}")
        p(f"| {cid} | {r['architecture_id']} | {','.join(r['components'])} | {r['normalization_id']} | {_fmt(r['primary']['primary_c_index'])} | {_fmt(r['clean_delta_vs_same_architecture_N00'])} | {_fmt(r['clean_delta_vs_V0_N00'])} | {_fmt(rowv0['worst_frozen_score_delta'] if rowv0 else None)} | {_fmt(rowv0['mean_frozen_score_delta'] if rowv0 else None)} | {_fmt(matched_v0['complete_toxicity_absence_delta_vs_comparator'] if matched_v0 else 0.0)} | {dec['component_integration_qualification'].get(cid, {}).get('qualified', 'not_applicable')} |")
    p()
    p("## 9. Factorial interactions")
    p()
    p("| Interaction | Observed primary | Bootstrap CI low | Bootstrap CI high | Fold positive count |")
    p("|---|---:|---:|---:|---:|")
    for rec in fact["interactions"]:
        p(f"| {rec['name']} | {_fmt(rec['observed_primary_interaction'])} | {_fmt(rec['bootstrap']['bootstrap_ci_95_low'])} | {_fmt(rec['bootstrap']['bootstrap_ci_95_high'])} | {rec['fold_positive_count']}/15 |")
    p()
    p("## 10. Original H4 and raw geometry / scale decomposition")
    p()
    h4 = dec["H4_original_m19r_assessment"]
    p(f"- Original four-cell H4 interpolation/reference factorial: `{h4['original_H4_four_condition_interpolation_reference_experiment']['cells']}`; interaction `I_reference_interpolation = {h4['original_H4_four_condition_interpolation_reference_experiment']['interaction']['observed_primary_interaction']:+.6f}`.")
    p(f"- Interpolation technical qualification: `{h4['interpolation_technical_assessment']['technical_qualification']}` (new ties reduced `{h4['interpolation_technical_assessment']['newly_introduced_ties_reduced']}`, raw ordering preserved `{h4['interpolation_technical_assessment']['raw_ordering_preserved']}`, finite `{h4['interpolation_technical_assessment']['all_predictions_finite']}`, clean regression gate `{h4['interpolation_technical_assessment']['clean_regression_gate_passed']}`).")
    p(f"- Crossfit reference qualification: `{h4['crossfit_reference_assessment']['crossfit_reference_qualification']}`; H4 technically supported `{h4['H4_mechanism_technically_supported']}`; predictively supported `{h4['H4_mechanism_predictively_supported']}`.")
    p("")
    p("Raw-C geometry × scale 2×2 table: N00 ECDF geometry/ECDF scale, N09 ECDF geometry/raw scale, N08 raw geometry/ECDF scale, N07 raw geometry/raw scale. Matched effects and interaction are in `reports/m23_factorial_interactions.json` and `reports/m23_matched_comparisons.json`. Location matching is not a predictive mechanism.")
    p()
    p("## 11. Effective component influence")
    p()
    p("| Config | Share A mean | Share B mean | Share C mean | Share sum range | Dominant any fraction |")
    p("|---|---:|---:|---:|---|---:|")
    for cid in ALL_CONFIG_IDS:
        r = infl["per_configuration"][cid]
        p(f"| {cid} | {_fmt(r['covariance_share_mean_across_folds']['A'],4)} | {_fmt(r['covariance_share_mean_across_folds']['B'],4)} | {_fmt(r['covariance_share_mean_across_folds']['C'],4)} | [{_fmt(r['shares_sum_min'],4)}, {_fmt(r['shares_sum_max'],4)}] | {_fmt(r['dominant_by_any_single_component_fraction_mean'],4)} |")
    p()
    p("Covariance shares are descriptive, sum to one, may be negative, and are not causal; leave-one-component-out arithmetic scores are reported without retraining.")
    p()
    p("## 12. Pair ties, AB margin bins and complementarity")
    p()
    p(f"Total comparable pair instances across 15 folds: {tie['scope']['total_pair_instances_15fold']}. Interpolation comparison: {json.dumps(tie['interpolation_comparison'])}. All configurations' raw/transformed component tie counts, newly introduced ties, ensemble ties and by-stratum decompositions are in `reports/m23_pair_tie_diagnostics.json`; fixed historical K03 AB margin bins and by-stratum bin decompositions are in `reports/m23_ab_margin_decomposition.json`; recovered/lost/net equivalent pairs and Spearman vs K03 are in `reports/m23_complementarity.json`; A/B/C ordering cases and extreme-tail diagnostics are in `reports/m23_targeted_pair_results.json`.")
    p()
    p("Example key complementarities:")
    p()
    p("| Config | Net equivalent pairs vs K03 | Recovered | Lost | Disagreement fraction | Spearman mean |")
    p("|---|---:|---:|---:|---:|---:|")
    for cid in ALL_CONFIG_IDS:
        c = comp["per_configuration"][cid]["versus_K03_V0_N00"]
        p(f"| {cid} | {_fmt(c['net_equivalent_pair_change'],1)} | {_fmt(c['recovered_equivalent_pairs'],1)} | {_fmt(c['lost_equivalent_pairs'],1)} | {_fmt(c['disagreement_fraction'],4)} | {_fmt(c['within_fold_spearman_with_K03']['mean'],4)} |")
    p()
    p("## 13. Toxicity-absence sensitivity")
    p()
    p("| Config | Clean primary | Complete toxicity absence primary | Δ vs V0_N00 | Complete detail absence Δ vs V0_N00 | T01–T06 invariant scenarios |")
    p("|---|---:|---:|---:|---:|---|")
    for cid in ALL_CONFIG_IDS:
        r = tox["per_configuration"][cid]
        p(f"| {cid} | {_fmt(r['clean_primary'])} | {_fmt(r['complete_toxicity_absence_primary'])} | {_fmt(r['complete_toxicity_absence_delta_vs_V0_N00'])} | {_fmt(r['complete_detail_absence_delta_vs_V0_N00'])} | {len(r['toxicity_specific_invariant_scenarios'])}/6 |")
    p()
    p("## 14. Frozen, extended and schedule robustness")
    p()
    p("| Config | Worst frozen | Mean frozen | Worst schedule | Mean schedule | Worst M21 stress | Worst toxicity stress |")
    p("|---|---:|---:|---:|---:|---:|---:|")
    for cid in ALL_CONFIG_IDS:
        r = rob["per_model"][cid]
        g = r["groups"]
        p(f"| {cid} | {_fmt(g['frozen_robustness_13']['worst_candidate_score'])} | {_fmt(g['frozen_robustness_13']['mean_matched_delta'])} | {_fmt(g['schedule_7']['worst_candidate_score'])} | {_fmt(g['schedule_7']['mean_matched_delta'])} | {_fmt(g['m21_representation_4']['worst_candidate_score'])} | {_fmt(g['toxicity_specific_6']['worst_candidate_score'])} |")
    p()
    p("Invariant scenarios are verified from actual predictions and are not counted as independent robustness evidence. Schedule and full robustness group summaries are in `reports/m23_robustness_results.json`, `reports/m23_schedule_results.json`, `reports/m23_toxicity_sensitivity.json`.")
    p()
    p("## 15. Paired bootstrap uncertainty")
    p()
    p(f"Method `{paired['bootstrap_method']}`; resamples {paired['resamples']}, seed {paired['seed']}, valid {paired['valid_replicates']}/{paired['resamples']}, skipped {paired['invalid_or_skipped_replicates']}. All mandatory matched comparisons and interaction contrasts use common patient resampling weights; frequencies are not posterior probabilities. Detailed results are in `reports/m23_paired_comparisons.json` and `reports/m23_matched_comparisons.json`.")
    p()
    p("## 16. Qualification decisions and principal status")
    p()
    p(f"- Principal status: **`{dec['principal_status']}`**.")
    p(f"- Qualified normalization mechanisms: {dec['qualified_normalization_mechanisms'] if dec['qualified_normalization_mechanisms'] else 'none'}.")
    p(f"- Qualified component integrations: {dec['qualified_component_integrations'] if dec['qualified_component_integrations'] else 'none'}.")
    p(f"- Ensemble Route A/B passed candidates: {dec['route_passed_candidates'] if dec['route_passed_candidates'] else 'none'}.")
    p(f"- Original H4 interpolation technical / crossfit predictive: `{h4['H4_mechanism_technically_supported']}` / `{h4['H4_mechanism_predictively_supported']}`.")
    p(f"- Automatic promotion: False; deployment authorized: False; no next milestone started.")
    p()
    p("## 17. Candidate comparison table (25 unique configurations)")
    p()
    p("| Candidate | Panel | Clean primary | Δ vs V0_N00 | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Complete tox absence Δ | Route A | Route B | Status |")
    p("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for r in candidate_rows:
        p(f"| {r['candidate_id']} | {r['panel_membership']} | {_fmt(r['clean_primary'])} | {_fmt(r['clean_delta_vs_V0_N00'])} | {_fmt(r['worst_frozen_score_delta_vs_V0_N00'])} | {_fmt(r['mean_frozen_score_delta_vs_V0_N00'])} | {_fmt(r['worst_schedule_score_delta_vs_V0_N00'])} | {_fmt(r['mean_schedule_score_delta_vs_V0_N00'])} | {_fmt(r['complete_toxicity_absence_delta_vs_V0_N00'])} | {r['route_a_pass']} | {r['route_b_pass']} | {r['principal_status']} |")
    p()
    p("## 18. Architect questions Q1–Q13")
    p()
    for q in [f"Q{i}" for i in range(1, 14)]:
        p(f"**{q}.** {answers[q]}")
        p()
    p("## 19. Limitations and scientific boundary")
    p()
    for lim in dec["uncertainty_disclosures"]:
        p(f"- {lim}")
    p("- M23 is development-only exploratory research on the frozen 974-patient registry partition; confirmation partition remains consumed and unavailable. No official combined score, trial performance or causal clinical claim is made. No automatic promotion.")
    p()
    p("## 20. Evidence paths")
    p()
    for rel in config["expected_deliverables"]:
        p(f"- `{rel}`")
    p("- `reports/m23_config_freeze.json`")
    p()
    return "\n".join(lines) + "\n"
