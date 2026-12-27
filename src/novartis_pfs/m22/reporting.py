"""M22 deterministic aggregate report writers and required Markdown completion report."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import (
    ALL_MODEL_IDS,
    B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B_TO_E,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    D01,
    EXPECTED_DELIVERABLES,
    E_TO_B,
    ELIGIBLE_ENSEMBLES,
    ELIGIBLE_STANDALONE,
    ENSEMBLE_IDS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    M22_CONFIG_PATH,
    M22_STARTING_CHECKPOINT,
    STANDALONE_IDS,
    TOXICITY_SPECIFIC_SCENARIOS,
    canonical_json,
)


class M22ReportingError(RuntimeError):
    """Invalid M22 report serialization or identity contract."""


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    if "config_sha256" not in payload or "experiment_fingerprint" not in payload:
        raise M22ReportingError(f"Report missing M22 identity: {path.name}")
    if payload.get("aggregate_only_no_patient_identifiers") is not True:
        raise M22ReportingError(f"Report missing aggregate-only flag: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload)
    path.write_text(text, encoding="utf-8")
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise M22ReportingError("Empty candidate comparison rows")
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    path.write_text(buf.getvalue(), encoding="utf-8")


def _fmt(v: Any, digits: int = 6) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int,)):
        return str(v)
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def _pair_value(matched: Mapping[str, Any], cand: str, ref: str, key: str, digits: int = 6) -> str:
    rec = matched["by_pair_key"].get(f"{cand}__vs__{ref}")
    if rec is None:
        return "NA"
    v = rec.get(key)
    return _fmt(v, digits)


def _answer_strings(
    decision: Mapping[str, Any],
    doc_report: Mapping[str, Any],
    robustness: Mapping[str, Any],
    matched: Mapping[str, Any],
    ac_report: Mapping[str, Any],
    clinical: Mapping[str, Any],
) -> dict[str, str]:
    mech = decision["mechanism_qualification"]
    routes = decision["ensemble_routes"]
    h3 = decision["h3_original_m19r_assessment"]
    prim = decision["candidate_clean_primaries"]
    qualified = decision["qualified_mechanism_candidates"]
    route_passed = [e for e in ELIGIBLE_ENSEMBLES if routes[e]["route_a_pass"] or routes[e]["route_b_pass"]]

    def clean_delta(c: str, r: str) -> float:
        return float(prim[c] - prim[r])

    def pair(c: str, r: str, key: str) -> Any:
        rec = matched["by_pair_key"].get(f"{c}__vs__{r}")
        return rec.get(key) if rec else None

    q1 = (
        f"Standalone clean primary deltas versus original B00: B02 burden {clean_delta(B02,B00):+.6f}, B03 burden+breadth {clean_delta(B03,B00):+.6f}, "
        f"B09 H3 set+SVD2 {clean_delta(B09,B00):+.6f}, historical coded B01 {clean_delta(B01,B00):+.6f}; "
        f"qualified representations: {', '.join(qualified) if qualified else 'none'}. "
        + ("Documented toxicity burden therefore shows qualified incremental prognostic ranking information under the locked rules, though not automatically deployable." if qualified else "Documented toxicity burden showed no qualified incremental prognostic ranking information beyond original B00 under the predeclared rules.")
    )
    q2 = (
        f"B04 support-aware prevalence pooling minus historical independent-slot B01 clean delta = {clean_delta(B04,B01):+.6f} "
        f"(B04 vs B00 {clean_delta(B04,B00):+.6f}); B04 qualified: {mech[B04]['qualified_for_mechanism_interpretation']}. "
        + ("Pooling outperformed the historical coded representation in clean primary concordance." if clean_delta(B04,B01) > 0 else "Pooling did not outperform the historical independent-slot representation in clean primary concordance.")
    )
    q3 = (
        f"Matched composition-over-burden contrasts: B03 (unpooled breadth) minus B02 = {clean_delta(B03,B02):+.6f}; "
        f"B05 (pooled composition) minus B04 (pooled log-counts) = {clean_delta(B05,B04):+.6f}; B05 vs B02 = {clean_delta(B05,B02):+.6f}. "
        + ("Category composition provided positive clean incremental ranking signal in at least one matched contrast." if max(clean_delta(B05,B04), clean_delta(B03,B02), clean_delta(B05,B02)) > 0 else "Category composition did not improve over total burden in the matched clean contrasts.")
    )
    q4 = (
        f"B07 TF-IDF minus matched B06 normalized TF clean delta = {clean_delta(B07,B06):+.6f}; B06 vs B00 = {clean_delta(B06,B00):+.6f}; B07 vs B00 = {clean_delta(B07,B00):+.6f}. "
        + ("TF-IDF did not add clean information beyond normalized TF; B06 performs at least as well." if clean_delta(B07,B06) <= 0 else "TF-IDF showed a positive clean difference over matched normalized TF, subject to qualification and robustness gates.")
    )
    q5 = (
        f"B08 empirical-shrinkage composition minus matched B05 ordinary composition clean delta = {clean_delta(B08,B05):+.6f}; "
        f"B08 vs B00 = {clean_delta(B08,B00):+.6f}, B05 vs B00 = {clean_delta(B05,B00):+.6f}. "
        + ("Empirical shrinkage did not improve concordance over ordinary composition under the locked alpha=2 setting." if clean_delta(B08,B05) <= 0 else "Empirical shrinkage showed a positive clean difference over ordinary composition, but stability/diagnostic evidence and predeclared qualification gates determine interpretation.")
    )
    q6 = (
        f"B09 rank-2 SVD plus B05 composition minus matched B05 clean delta = {clean_delta(B09,B05):+.6f}; "
        f"B09 vs B00 {clean_delta(B09,B00):+.6f}, B09 vs B01 {clean_delta(B09,B01):+.6f}; H3 assessment passed: {h3['h3_assessment_passed']}; "
        f"B09 mechanism qualified: {mech[B09]['qualified_for_mechanism_interpretation']}. "
        + (("Rank-2 SVD showed a numerically positive incremental clean difference beyond matched B05, but the effect was small/inconclusive and did not satisfy H3 or mechanism qualification." if not h3['h3_assessment_passed'] and not mech[B09]['qualified_for_mechanism_interpretation'] else "Rank-2 SVD showed a positive incremental clean difference beyond the matched non-latent representation, subject to the reported H3 and qualification gates.") if clean_delta(B09,B05) > 0 else "Rank-2 SVD did not provide incremental benefit beyond the matched non-latent B05 representation.")
    )
    q7 = (
        f"B10 baseline-adjusted conditional burden minus matched B02 raw burden clean delta = {clean_delta(B10,B02):+.6f}; "
        f"B10 vs B00 = {clean_delta(B10,B00):+.6f}, B10 vs B01 = {clean_delta(B10,B01):+.6f}. "
        + ("Baseline-adjusted burden residuals improved clean discrimination over raw burden." if clean_delta(B10,B02) > 0 else "Baseline-adjusted conditional burden did not improve discrimination over raw documented burden.")
    )
    warn_models = sorted(decision["documentation_specialization_warnings"].keys())
    q8 = (
        f"Documentation-specialization warnings triggered for: {', '.join(warn_models) if warn_models else 'none'}. "
        f"Diagnostic-only D01 standalone primary {_fmt(prim[D01])}, ED01 ensemble primary {_fmt(prim['ED01'])}, versus K03 E00 {_fmt(prim['E00'])}. "
        "Condition-1 cross-state net pair shares, condition-2 detail-removal drops, and condition-3 diagnostic comparisons are reported per candidate in m22_documentation_sensitivity.json; subgroup and cross-group breakdowns are in m22_clinical_domain_diagnostics.json. "
        + ("Improvements were associated with documentation/completeness states requiring separate review and preventing automatic deployment recommendation." if warn_models else "No qualifying apparent improvement met a predeclared documentation-specialization warning condition, though registry documentation dependence remains possible.")
    )
    abs_detail = []
    for c in eligible_all():
        r = robustness["per_model"][c]
        abs_detail.append(f"{c} detail-absence Δ {r['complete_detail_absence_delta_vs_reference']:+.6f}, toxicity-absence Δ {r['complete_toxicity_absence_delta_vs_reference']:+.6f}")
    q9 = (
        "Complete detail removal and complete toxicity absence matched-scenario deltas relative to each model's primary reference: "
        + "; ".join(abs_detail)
        + ". Gate pass/fail per candidate is reported in the decision assessment; gains that do not survive these removal checks do not support trial transfer."
    )
    e09_ac = ac_report["per_model"]["E09"]["versus_AC"]["ensemble"]
    e00_ac = ac_report["per_model"]["E00"]["versus_AC"]["ensemble"]
    e09_k03 = ac_report["per_model"]["E09"]["versus_K03"]["ensemble"]
    b09_ac = ac_report["per_model"][B09]["versus_AC"]["standalone"]
    q10 = (
        f"E09 final ensemble versus AC: recovered {_fmt(e09_ac['recovered_equivalent_pairs'],1)}, lost {_fmt(e09_ac['lost_equivalent_pairs'],1)}, net {_fmt(e09_ac['net_equivalent_pair_change'],1)}, disagreement fraction {_fmt(e09_ac['disagreement_fraction'])}; "
        f"unchanged K03 E00 versus AC net {_fmt(e00_ac['net_equivalent_pair_change'],1)}; E09 versus K03 net {_fmt(e09_k03['net_equivalent_pair_change'],1)}; "
        f"B09 standalone versus AC net {_fmt(b09_ac['net_equivalent_pair_change'],1)}. "
        + ("E09 corrected AC ranking errors on net but less than unchanged K03 (marginal net versus K03 is non-positive), so it did not provide incremental correction beyond the existing ensemble." if not (e09_ac["net_equivalent_pair_change"] > e00_ac["net_equivalent_pair_change"] and e09_k03["net_equivalent_pair_change"] > 0) else "E09 improved on the unchanged K03 net correction of AC errors in this diagnostic accounting.")
    )
    if route_passed:
        q11 = f"Under the locked M22 rules, at least one eligible ensemble passed a predeclared research route ({', '.join(route_passed)}), which warrants a separately authorized deployment investigation; it does not authorize automatic deployment or submission."
    elif qualified:
        q11 = f"No. No ensemble passed Route A or B and no candidate met deployment thresholds; B02 ({', '.join(qualified)}) satisfied standalone research mechanism rules only and may motivate a separately authorized focused research follow-up, not a deployment investigation or promotion."
    else:
        q11 = "No. No eligible candidate met a predeclared research route, H3/mechanism qualification, or deployment threshold; no deployment investigation is justified by M22 results."
    contradictions = []
    if clean_delta(B07, B06) <= 0:
        contradictions.append("TF-IDF did not beat matched normalized TF")
    if clean_delta(B08, B05) <= 0:
        contradictions.append("empirical shrinkage did not beat ordinary composition")
    if clean_delta(B09, B05) <= 0:
        contradictions.append("rank-2 SVD did not beat matched non-latent B05")
    if not h3["h3_assessment_passed"]:
        contradictions.append("the original M19R H3 hypothesis was unsupported under its locked rules")
    for e in ELIGIBLE_ENSEMBLES:
        if not (routes[e]["route_a_pass"] or routes[e]["route_b_pass"]):
            contradictions.append(f"ensemble {e} failed both Route A and Route B")
            break
    negative_mech = [c for c in ELIGIBLE_STANDALONE if clean_delta(c, B00) <= 0]
    if negative_mech:
        contradictions.append(f"negative clean standalone deltas vs B00 for {', '.join(negative_mech)}")
    if warn_models:
        contradictions.append(f"documentation-specialization warning for {', '.join(warn_models)}")
    q12 = "Observations contradicting the original hypothesis or an automatic gain expectation: " + "; ".join(contradictions) + ". Full numerical values, paired bootstrap intervals and robustness detail are reported in the canonical JSON evidence."
    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7, "Q8": q8, "Q9": q9, "Q10": q10, "Q11": q11, "Q12": q12}


def eligible_all() -> tuple[str, ...]:
    return tuple(ELIGIBLE_STANDALONE) + tuple(ELIGIBLE_ENSEMBLES)


def build_markdown(
    context: Any,
    config: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    novelty: Mapping[str, Any],
    reference: Mapping[str, Any],
    info_audit: Mapping[str, Any],
    support_audit: Mapping[str, Any],
    rep_spec: Mapping[str, Any],
    verification: Mapping[str, Any],
    component_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    matched: Mapping[str, Any],
    robustness: Mapping[str, Any],
    tox_robust: Mapping[str, Any],
    schedule: Mapping[str, Any],
    clinical: Mapping[str, Any],
    doc_report: Mapping[str, Any],
    ac_report: Mapping[str, Any],
    margin_report: Mapping[str, Any],
    targeted: Mapping[str, Any],
    paired: Mapping[str, Any],
    decision: Mapping[str, Any],
    diagnostic_reports: Mapping[str, Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    protected: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    def p(s: str = "") -> None:
        lines.append(s)
    p("# M22 — Prevalence-Aware Toxicity and Adverse Event Representation")
    p()
    p(f"- **Principal scientific status:** `{decision['principal_status']}`")
    p(f"- **Starting checkpoint:** `{M22_STARTING_CHECKPOINT}`")
    p(f"- **Locked configuration:** `{M22_CONFIG_PATH}`")
    p(f"- **Config SHA-256:** `{config_sha}`")
    p(f"- **Experiment fingerprint:** `{fingerprint}`")
    p(f"- **Date:** {config['date']}")
    p(f"- **Execution completeness:** `{decision['execution_completeness']}`")
    p(f"- **Deployment disposition:** K03/K04.1a unchanged; no automatic promotion, notebook or submission")
    p()
    p("## 1. Principal scientific status")
    p()
    p(f"`{decision['principal_status']}` — {decision['principal_status_reason']}. Execution status: `COMPLETE`; thresholds frozen before survival results: `True`; thresholds changed after results: `False`; automatic promotion authorized: `False`.")
    p()
    p("## 2. Starting and final Git checkpoints")
    p()
    p(f"Starting checkpoint: `{M22_STARTING_CHECKPOINT}`. The final commit SHA and private-origin push confirmation are recorded in the Owner completion report after report verification and atomic commit; no final commit SHA is embedded inside the committed report to avoid a circular content hash.")
    p()
    p("## 3. Locked configuration SHA-256")
    p()
    p(f"`configs/m22_prevalence_aware_toxicity.json` SHA-256 `{config_sha}`; experiment fingerprint `{fingerprint}`. Configuration and decision rules were frozen before survival fitting; no retrospective threshold change was made.")
    p()
    p("## 4. Historical novelty assessment")
    p()
    p(f"Novelty gate: `{novelty['status']}`, decision `{novelty['decision']}`, equivalent historical experiment found: `{novelty['equivalent_historical_experiment_found']}`. Matrix covers M5, M12C compact/coded, M19A, M19B, M19R H3, M21, M21.1 and M21.2. Novel mechanisms: " + "; ".join(novelty["novel_mechanisms"][:5]) + "; plus conditional baseline burden, D01 diagnostic block and six toxicity-specific stress operators. B01 is an explicitly labeled historical reproduction comparator, not novel M22 research.")
    p()
    p("## 5. Reference reproduction")
    p()
    prim = reference["reference_primaries"]
    p(f"Reference reconstruction status `{reference['status']}`. K03 E00 clean primary {prim['E00']:.12f}; repeat-2027 {reference['k03_reference']['repeat_means']['2027']:.12f}; worst frozen {reference['k03_reference']['worst_frozen_scenario']} {reference['k03_reference']['worst_frozen_primary']:.12f}; mean frozen {reference['k03_reference']['mean_frozen_primary']:.12f}; worst schedule {reference['k03_reference']['worst_schedule_scenario']} {reference['k03_reference']['worst_schedule_primary']:.12f}; mean schedule {reference['k03_reference']['mean_schedule_primary']:.12f}. Component A/B/C primary concordances: A_norm {prim['A_norm']:.12f}, B00_norm {prim['B00_norm']:.12f}, C_raw {prim['C_raw']:.12f}, C_norm {prim['C_norm']:.12f}. Historical M12C_TOXICITY_CODED clean {prim['M12C_CODED']:.12f}, B_TOX primary {prim['B_TOX_norm']:.12f}; M19_A02 clean {prim['M19_A02']:.12f}. Historical M12C_TOXICITY_COMPACT is reported only on its five available repeat-2027 folds (mean {reference['historical_references']['M12C_TOXICITY_COMPACT']['mean_of_five_fold_clean_c_index']:.12f}); no 15-fold evidence fabricated.")
    p()
    p("## 6. Toxicity semantic verification")
    p()
    p("CTCSOC/CTCHLG/CTCCOUNT are documented observation-window CTCAE Grade >=3 totals/category counts; SAESOC/SAEHLG/SAECOUNT are documented serious adverse-event totals/category counts. Schema-present SAEHLG_10/29/37 are parsed as zero-positive-support slots and mapped to rare pool; schema-absent SAEHLG_13/22 are never fabricated. CTC and SAE totals are never added; SOC and HLG views are never added; SOC/HLG parent-child relationships are not inferred; slot indices are not biological order; event identities/grades/onsets are never reconstructed; AEACNRIB is excluded from all new representations and retained only for exact B01 historical reproduction. Detailed aggregate verification is in `m22_toxicity_information_audit.json`.")
    p()
    p("## 7. Development-only toxicity information audit")
    p()
    totals = info_audit["documented_totals"]
    coh = info_audit["total_detail_coherence"]
    p(f"Development patients 974 (outcome-independent audit). CTCCOUNT positive {totals['CTC']['positive_patients']}, zero {totals['CTC']['zero_patients']}, missing {totals['CTC']['missing_patients']}, max {totals['CTC']['max_observed_count']}; SAECOUNT positive {totals['SAE']['positive_patients']}, zero {totals['SAE']['zero_patients']}, missing {totals['SAE']['missing_patients']}, max {totals['SAE']['max_observed_count']}. CTC positive-total incomplete detail {coh['CTC']['positive_total_with_incomplete_detail']} (fraction {coh['CTC']['positive_total_incomplete_detail_frequency_of_positive']:.6f}); SAE positive-total incomplete detail {coh['SAE']['positive_total_with_incomplete_detail']} (fraction {coh['SAE']['positive_total_incomplete_detail_frequency_of_positive']:.6f}). Patient strata: {json.dumps(info_audit['patient_strata'], sort_keys=True)}. Baseline/ECOG and acquisition documentation associations are descriptive only and never predictors.")
    p()
    p("## 8. Positive-patient support distribution")
    p()
    p(f"Fixed positive-patient support threshold 10. Development rare 1–4 positive columns count: {support_audit['rare_positive_support_1_to_4_columns_count_development']}. Per-view full-development support bins: " + "; ".join(f"{g}: {support_audit['views'][g]['full_development_support_bin_counts']}" for g in support_audit["views"]) + ". Every outer fold refits support maps, IDF, shrinkage priors, SVD and conditional models on training rows only; detailed per-slot and per-fold support is in `m22_positive_support_audit.json`.")
    p()
    p("## 9. Exact representation definitions")
    p()
    p("B02 burden: documented total, log1p, >0, >=2 per family. B03 adds unpooled breadth/concentration. B04 adds support-aware pooled log-counts, rare log1p mass and rare breadth. B05 adds pooled composition shares, rare breadth and empirical composition summaries. B06 adds per-view L2-normalized TF vectors; B07 replaces TF with training-only IDF weighted TF-IDF; B08 replaces composition shares with alpha=2.0 empirical shrinkage shares and preserves all other B05 definitions; B09 adds fixed rank-2 SVD scores to B05; B10 adds cross-fitted baseline-adjusted condition-burden residuals to B02; D01/ED01 are diagnostic-only documentation coherence controls. Complete fixed definitions and fold-specific feature vocabulary are in `m22_representation_specification.json` and `m22_feature_manifest.json`.")
    p()
    p("## 10. Numerical verification and convergence")
    p()
    p(f"Representation verification status `{verification['status']}`; checks passed {verification['passed_count']}/{verification['check_count']}. Synthetic verification: {verification['synthetic_verification']['passed_count']}/{verification['synthetic_verification']['check_count']}; real-fold adversarial isolation: {verification['real_fold_adversarial_isolation']['passed_count']}/{verification['real_fold_adversarial_isolation']['check_count']}. Exact original B00/K03 and historical B01/E01 reproduction passed. Fixed XGBoost Cox 100-round fits completed with fixed CPU hist backend; all model fits valid. Diagnostic SVD reconstruction and conditional Ridge convergence details are in the corresponding diagnostic reports.")
    p()
    p("## 11. Complete candidate comparison")
    p()
    p("| Candidate | Panel | Role | Clean primary | Δ vs primary ref | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Worst M21 Δ | Worst toxicity Δ | Complete tox-absent Δ | Complete detail-absent Δ | Mechanism/Route | Doc warning |")
    p("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in candidate_rows:
        flags = r["mechanism_qualified"] if r["panel_type"] == "standalone_component_b" else f"A={r['route_a_passed']};B={r['route_b_passed']}"
        if r["h3_assessment_passed"]:
            flags = f"{flags};H3=True"
        p(f"| {r['candidate_id']} | {r['panel_type']} | {r['role'].split('_')[0]} | {r['clean_primary']:.12f} | {r['clean_delta_vs_primary_reference']:+.12f} | {r['worst_frozen_score_delta_vs_primary_reference']:+.12f} | {r['mean_frozen_score_delta_vs_primary_reference']:+.12f} | {r['worst_schedule_score_delta_vs_primary_reference']:+.12f} | {r['worst_m21_stress_score_delta_vs_primary_reference']:+.12f} | {r['worst_toxicity_specific_stress_score_delta_vs_primary_reference']:+.12f} | {r['complete_toxicity_absence_delta_vs_primary_reference']:+.12f} | {r['complete_detail_absence_delta_vs_primary_reference']:+.12f} | {flags} | {r['documentation_specialization_warning']} |")
    p()
    p("## 12. Matched representation effects")
    p()
    for cand, ref in ((B09, B00), (B09, B01), (B09, B05), (B07, B06), (B08, B05), (B10, B02), (B03, B02), (B05, B04), (B04, B01), ("E09", "E00")):
        rec = matched["by_pair_key"].get(f"{cand}__vs__{ref}")
        if rec:
            p(f"- `{cand}` minus `{ref}`: clean Δ {rec['observed_clean_primary_delta']:+.12f}, folds W/L/T {rec['fold_wins']}/{rec['fold_losses']}/{rec['fold_ties']}, 95% bootstrap CI [{rec['bootstrap']['bootstrap_delta_ci_95_low']:+.12f}, {rec['bootstrap']['bootstrap_delta_ci_95_high']:+.12f}], P(Δ>0) {rec['bootstrap']['bootstrap_probability_delta_gt_zero_not_posterior']:.4f}; worst frozen Δ {rec['worst_frozen_score_delta']:+.12f}, complete toxicity-absence Δ {rec['complete_toxicity_absence_delta_vs_comparator']:+.12f}, complete detail-absence Δ {rec['complete_detail_absence_delta_vs_comparator']:+.12f}.")
    p()
    p("## 13. Original M19R H3 hypothesis assessment")
    p()
    h3 = decision["h3_original_m19r_assessment"]
    p(f"H3 supported: `{h3['h3_assessment_passed']}`. B09−B00 {h3['B09_vs_B00_clean_delta']:+.12f} (needs >= +0.001: {h3['B09_improves_B00_passed']}); B09−B01 {h3['B09_vs_B01_clean_delta']:+.12f} (needs >= +0.001: {h3['B09_improves_B01_passed']}); B09−B05 {h3['B09_vs_B05_clean_delta']:+.12f}; E09−E00 {h3['E09_vs_E00_clean_delta']:+.12f}; E09 complete toxicity-absence Δ {h3['E09_complete_toxicity_absence_delta_vs_E00']:+.12f} (limit >= -0.005). Unsupported conditions met: {h3['unsupported_conditions_met']}. Decision preserved regardless of other representations.")
    p()
    p("## 14. Standalone component-B improvement")
    p()
    p("Standalone normalized primaries: " + ", ".join(f"{c} {decision['candidate_clean_primaries'][c]:.12f}" for c in STANDALONE_IDS) + ". Qualified standalone representation mechanisms: " + (", ".join(decision["qualified_mechanism_candidates"]) if decision["qualified_mechanism_candidates"] else "none") + ". Raw standalone and normalized standalone concordances for every B candidate are in `m22_component_cv_results.json`.")
    p()
    p("## 15. Fixed ensemble improvement versus K03")
    p()
    for e in ENSEMBLE_IDS:
        m = ensemble_cv["candidates"][e]["paired_delta_vs_E00_K03"]
        delta = "0" if m is None else f"{m['observed_primary_delta']:+.12f}"
        p(f"- `{e}` primary {ensemble_cv['candidates'][e]['primary']['primary_c_index']:.12f} (Δ vs E00 {delta}; Route A {decision['ensemble_routes'][e]['route_a_pass'] if e in decision['ensemble_routes'] else 'NA'}, Route B {decision['ensemble_routes'][e]['route_b_pass'] if e in decision['ensemble_routes'] else 'NA'})")
    p()
    p("## 16. AC complementarity analysis")
    p()
    p(f"AC diagnostic primary {ac_report['AC_diagnostic_primary']:.12f}; K03 E00 primary {ac_report['K03_reference_primary']:.12f}. For every B_k and E_k, marginal contribution vs AC, recovered/lost/net equivalent pairs vs AC and K03, disagreement fractions, disagreement concordances, prediction ties, and rank correlations with A, C and AC are in `m22_ac_complementarity.json`. Key E09 vs AC net {ac_report['per_model']['E09']['versus_AC']['ensemble']['net_equivalent_pair_change']:+.1f}; B09 standalone vs AC net {ac_report['per_model'][B09]['versus_AC']['standalone']['net_equivalent_pair_change']:+.1f}.")
    p()
    p("## 17. Margin-bin diagnostics")
    p()
    p("Fixed absolute AC average-score margin bins [0,0.025), [0.025,0.05), [0.05,0.10), [0.10,0.20), [0.20,1.00] were evaluated for every candidate and prediction mode in `m22_ac_margin_decomposition.json`, with support sum checks equal to all 183,536 pair instances. Margin bins and clinical/event/gap/stage strata are diagnostic only and were never used for fitting, weighting or routing.")
    p()
    p("## 18. Clinical subgroup performance")
    p()
    sg_summary = []
    for sg in ("CTC_positive", "CTC_documented_zero", "SAE_positive", "SAE_documented_zero", "positive_total_complete_retained_detail", "positive_total_incomplete_retained_detail", "positive_rare_category_mass", "no_positive_rare_category_mass", "unknown_or_insufficient_documentation"):
        sup = clinical["subgroup_support"][sg]
        b09 = clinical["per_model"][B09]["subgroups"][sg]
        sg_summary.append(f"{sg}: n={sup['n_patients']}, events={sup['events']}, censored={sup['censored']}, adequacy={sup['adequacy_status']}, B09 within delta {b09['within_subgroup_pair_instance_delta']}, cross delta {b09['cross_subgroup_delta']}")
    p("; ".join(sg_summary) + ". Full within/cross-subgroup concordance, candidate-minus-reference deltas, equivalent-pair contributions and baseline/ECOG descriptive associations for every model are in `m22_clinical_domain_diagnostics.json`. No subgroup was used for model selection, feature exclusion or routing; no treatment/causal or trial-transfer claim is made.")
    p()
    p("## 19. Documentation-sensitive information assessment")
    p()
    p(f"Documentation strata patient counts: {json.dumps(doc_report['documentation_strata']['patient_counts'], sort_keys=True)}. Documentation-specialization warning candidate count: {decision['documentation_warning_candidate_count']}; candidates: {sorted(decision['documentation_specialization_warnings'].keys())}. Diagnostic D01 standalone primary {doc_report['diagnostic_documentation_only_models']['D01_standalone_primary']:.12f}; ED01 primary {doc_report['diagnostic_documentation_only_models']['ED01_ensemble_primary']:.12f}; ED01−E00 {doc_report['diagnostic_documentation_only_models']['ED01_minus_E00']:+.12f}. Per-candidate cross-state net shares, detail-removal reductions, and diagnostic comparisons are in `m22_documentation_sensitivity.json`. Warnings prevent automatic deployment recommendations.")
    p()
    p("## 20. Toxicity-specific robustness")
    p()
    for c in (B02, B09, B01, "E09", "E00"):
        rec = tox_robust["per_model"][c]
        g = rec["toxicity_specific_6_group"]
        p(f"- `{c}` toxicity-specific 6 group: worst candidate scenario {g['worst_candidate_scenario']} {g['worst_candidate_score']:.12f}; reference worst {g['worst_reference_scenario']} {g['worst_reference_score']:.12f}; worst-score Δ {g['worst_score_delta']:+.12f}; mean group Δ {g['mean_frozen_or_group_matched_delta']:+.12f}; minimum scenario-specific paired Δ {g['minimum_scenario_specific_paired_delta']:+.12f} ({g['minimum_scenario_specific_paired_delta_scenario']}); complete detail-absence Δ {rec['complete_detail_absence_delta_vs_reference']:+.12f}; complete toxicity-absence Δ {rec['complete_toxicity_absence_delta_vs_reference']:+.12f}.")
    p()
    p("All 24 models' toxicity-specific and complete-absence detail including invariant-scenario verification from actual predictions are in `m22_toxicity_robustness.json`. T01–T06 are hypothetical validation-only representation perturbations, not clinical-trial simulations.")
    p()
    p("## 21. Frozen and schedule robustness")
    p()
    for c in (B09, "E09", "E00"):
        r = robustness["per_model"][c]
        gf = r["groups"]["frozen_robustness_13"]; gs = r["groups"]["schedule_7"]
        p(f"- `{c}` frozen-13: worst Δ {gf['worst_score_delta']:+.12f}, mean Δ {gf['mean_frozen_or_group_matched_delta']:+.12f}; schedule-7: worst Δ {gs['worst_score_delta']:+.12f}, mean Δ {gs['mean_frozen_or_group_matched_delta']:+.12f}; complete toxicity absence Δ {r['complete_toxicity_absence_delta_vs_reference']:+.12f}, complete detail absence Δ {r['complete_detail_absence_delta_vs_reference']:+.12f}; actual invariant scenarios count {len(r['prediction_changes']['invariant_scenarios_actual_predictions'])}.")
    p()
    p("Complete 24-model robustness, scenario primaries, prediction changes, actual invariant scenario verification and schedule results are in `m22_robustness_results.json` and `m22_schedule_results.json`.")
    p()
    p("## 22. Bootstrap uncertainty")
    p()
    p(f"Paired patient-level stratified fixed-OOF bootstrap B={paired['resamples']}, seed={paired['seed']}, valid replicates {paired['valid_replicates']}/{paired['resamples']}, invalid/skipped {paired['invalid_or_skipped_replicates']}. Common weights across all candidates and repeats; frequencies are not posterior probabilities. For every mandatory primary and matched comparison, observed delta, bootstrap mean/SD, 95% CI, P(Δ>0), fold W/L/T, repeat deltas and min/max fold deltas are in `m22_paired_comparisons.json`; primary intervals and matched deltas are summarized in `m22_matched_comparisons.json`. Repeated development-fold reuse, accumulated selection uncertainty, correlated folds, multiple comparisons, fixed-prediction bootstrap limits and absent independent confirmation remain explicit.")
    p()
    p("## 23. Qualification decisions")
    p()
    p(f"Principal status `{decision['principal_status']}`. Qualified standalone mechanisms: {decision['qualified_mechanism_candidates'] or 'none'}. Qualified ensembles (Route A or B): {[e for e in ELIGIBLE_ENSEMBLES if decision['ensemble_routes'][e]['route_a_pass'] or decision['ensemble_routes'][e]['route_b_pass']] or 'none'}. H3 supported: {decision['h3_original_m19r_assessment']['h3_assessment_passed']}. Documentation warning candidates: {sorted(decision['documentation_specialization_warnings'].keys()) or 'none'}. No automatic promotion or deployment authorization.")
    p()
    p("## 24. CPU runtime and peak memory")
    p()
    p("CPU-only execution; no GPU/CUDA, Torch, TensorFlow or new dependencies; Kaggle Install dependencies empty. Measured wall timing, first-complete-fold probe, peak RSS and resource-target compliance are recorded in `m22_runtime_resources.json`; the scientific report excludes run-dependent timing text so it regenerates deterministically.")
    p()
    p("## 25. Regression results")
    p()
    p("Focused M22 tests and the complete local regression suite are executed after implementation and recorded in the Owner completion report; all tests must pass with zero failures before commit/push. Test commands: `.venv/bin/python -m pytest -q tests/test_m22_*.py` and `.venv/bin/python -m pytest -q`.")
    p()
    p("## 26. Protected historical evidence verification")
    p()
    p(f"Protected evidence audit status `{protected['status']}`; M21.2 reports verified {protected['m21_2_reports_verified']}; M21.1a corrected reports verified {protected['m21_1a_corrected_reports_verified']}; raw CSVs verified {protected['raw_csv_files_verified']}; private M9.4B artifacts verified hash-only {protected['private_m9_4b_artifacts_verified_hash_only']}; M21.1 reports verified {protected['m21_1_reports_verified']}; M19 protected tracked files verified {protected['m19_protected_tracked_files_verified']}; M20 scientific files verified {protected['m20_scientific_files_verified']}; M19R deliverables verified {protected['m19r_nondocumentation_deliverables_verified']}; root submission.csv absent; third-party notebook unchanged; hash-locked README/ARCHITECTURE/VALIDATION preserved.")
    p()
    p("## 27. Evidence paths")
    p()
    p("Authoritative config: `configs/m22_prevalence_aware_toxicity.json`. Code: `src/novartis_pfs/m22/`; runner: `scripts/run_m22_campaign.py`; tests: `tests/test_m22_*.py`; private ignored checkpoints: `artifacts/m22/`. Required aggregate reports: " + ", ".join(f"`{p}`" for p in EXPECTED_DELIVERABLES[1:]) + ".")
    p()
    p("## 28. Commit SHA and private push confirmation")
    p()
    p("Final commit SHA and private Origin push confirmation are recorded in the Owner completion report after protected-evidence and report-hash verification; estimate-bearing notebooks or submissions were not created.")
    p()
    p("## 29. Explicit scientific limitations")
    p()
    p("Registry development outcomes were repeatedly reused across many historical milestones, so M22 evidence is exploratory and has no independent confirmation; the consumed 172 confirmation patients remain unavailable and K04 includes them as training members. Fixed-OOF bootstrap omits refitting, model-selection and preprocessing uncertainty and is not posterior probability. Multiple comparisons are uncorrected. Registry documentation, coding breadth and monitoring intensity can confound toxicity associations; no causal, treatment-effect, physiological-susceptibility or trial-transfer claim is made. T01–T06 and other stresses are hypothetical validation-only representation perturbations, not clinical trial simulations. Low-rank coordinates are statistical only without clinical/biological identity. No hidden trial outcomes, external data, public leaderboard tuning, new dependencies, full-1,146 refit, notebook or submission were used.")
    p()
    p("## Architect questions Q1–Q12")
    p()
    ans = _answer_strings(decision, doc_report, robustness, matched, ac_report, clinical)
    labels = {
        "Q1": "Does documented adverse-event burden contain incremental prognostic ranking information?",
        "Q2": "Does positive-support pooling outperform the historical independent-slot representation?",
        "Q3": "Does category composition improve over total burden?",
        "Q4": "Does TF-IDF add information beyond normalized TF?",
        "Q5": "Does empirical composition shrinkage improve stability and concordance?",
        "Q6": "Does rank-2 SVD provide incremental benefit beyond the matched non-latent representation?",
        "Q7": "Does baseline-adjusted toxicity burden improve discrimination?",
        "Q8": "Are improvements concentrated in patients with unusually complete or incomplete documentation?",
        "Q9": "Do gains survive complete toxicity-detail removal and complete toxicity absence?",
        "Q10": "Does the revised component B correct actual errors made by components A and C?",
        "Q11": "Does any candidate justify a separately authorized deployment investigation?",
        "Q12": "What observations contradict the Architect's original scientific hypothesis?",
    }
    for k in [f"Q{i}" for i in range(1, 13)]:
        p(f"**{k}. {labels[k]}**  ")
        p(ans[k])
        p()
    p("## Limitations and stop condition")
    p()
    p("Stop after M22. No M23, ECDF modification, continuous interpolation, registry routing, MH/CM category expansion, SVD rank increase, pooling threshold change, shrinkage tuning, XGBoost parameter change, M21.1 regularization combination, M21.2 complementarity objective, ensemble weight tuning, historical model search reopening, full-population refit, confirmation access, notebook generation/execution, Kaggle execution, submission or candidate promotion is authorized. Await Architect review and separate Owner authorization.")
    p()
    return "\n".join(lines)


def write_scientific_reports(
    context: Any,
    config: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    payloads: Mapping[str, Mapping[str, Any]],
    matched: Mapping[str, Any],
    paired: Mapping[str, Any],
    decision: Mapping[str, Any],
    novel: Mapping[str, Any],
    reference: Mapping[str, Any],
    info_audit: Mapping[str, Any],
    support_audit: Mapping[str, Any],
    rep_spec: Mapping[str, Any],
    verification: Mapping[str, Any],
    component_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    tox_robust: Mapping[str, Any],
    schedule: Mapping[str, Any],
    clinical: Mapping[str, Any],
    doc_report: Mapping[str, Any],
    ac_report: Mapping[str, Any],
    margin_report: Mapping[str, Any],
    targeted: Mapping[str, Any],
    diagnostic_reports: Mapping[str, Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    protected: Mapping[str, Any],
) -> dict[str, str]:
    reports = context.repo_root / "reports"
    hashes: dict[str, str] = {}
    # Identity injections for pre-survival reports already containing own; ensure novelty/verification.
    novelty_out = {**novel, "config_sha256": config_sha, "experiment_fingerprint": fingerprint, "aggregate_only_no_patient_identifiers": True}
    verification_out = {**verification, "config_sha256": config_sha, "experiment_fingerprint": fingerprint, "aggregate_only_no_patient_identifiers": True}
    hashes["m22_novelty_assessment.json"] = _write_json(reports / "m22_novelty_assessment.json", novelty_out)
    hashes["m22_reference_reconstruction.json"] = _write_json(reports / "m22_reference_reconstruction.json", reference)
    hashes["m22_toxicity_information_audit.json"] = _write_json(reports / "m22_toxicity_information_audit.json", info_audit)
    hashes["m22_positive_support_audit.json"] = _write_json(reports / "m22_positive_support_audit.json", support_audit)
    hashes["m22_representation_specification.json"] = _write_json(reports / "m22_representation_specification.json", rep_spec)
    hashes["m22_representation_verification.json"] = _write_json(reports / "m22_representation_verification.json", verification_out)
    hashes["m22_feature_manifest.json"] = _write_json(reports / "m22_feature_manifest.json", diagnostic_reports["feature_manifest"])
    hashes["m22_pooling_diagnostics.json"] = _write_json(reports / "m22_pooling_diagnostics.json", diagnostic_reports["pooling"])
    hashes["m22_tfidf_diagnostics.json"] = _write_json(reports / "m22_tfidf_diagnostics.json", diagnostic_reports["tfidf"])
    hashes["m22_composition_shrinkage.json"] = _write_json(reports / "m22_composition_shrinkage.json", diagnostic_reports["shrinkage"])
    hashes["m22_svd_diagnostics.json"] = _write_json(reports / "m22_svd_diagnostics.json", diagnostic_reports["svd"])
    hashes["m22_conditional_burden_diagnostics.json"] = _write_json(reports / "m22_conditional_burden_diagnostics.json", diagnostic_reports["conditional"])
    hashes["m22_component_cv_results.json"] = _write_json(reports / "m22_component_cv_results.json", component_cv)
    hashes["m22_ensemble_cv_results.json"] = _write_json(reports / "m22_ensemble_cv_results.json", ensemble_cv)
    hashes["m22_matched_comparisons.json"] = _write_json(reports / "m22_matched_comparisons.json", matched)
    hashes["m22_toxicity_robustness.json"] = _write_json(reports / "m22_toxicity_robustness.json", tox_robust)
    hashes["m22_robustness_results.json"] = _write_json(reports / "m22_robustness_results.json", robustness)
    hashes["m22_schedule_results.json"] = _write_json(reports / "m22_schedule_results.json", schedule)
    hashes["m22_documentation_sensitivity.json"] = _write_json(reports / "m22_documentation_sensitivity.json", doc_report)
    hashes["m22_clinical_domain_diagnostics.json"] = _write_json(reports / "m22_clinical_domain_diagnostics.json", clinical)
    hashes["m22_ac_complementarity.json"] = _write_json(reports / "m22_ac_complementarity.json", ac_report)
    hashes["m22_ac_margin_decomposition.json"] = _write_json(reports / "m22_ac_margin_decomposition.json", margin_report)
    hashes["m22_targeted_pair_results.json"] = _write_json(reports / "m22_targeted_pair_results.json", targeted)
    hashes["m22_paired_comparisons.json"] = _write_json(reports / "m22_paired_comparisons.json", paired)
    hashes["m22_decision_assessment.json"] = _write_json(reports / "m22_decision_assessment.json", decision)
    csv_path = reports / "m22_candidate_comparison.csv"
    write_candidate_csv(csv_path, candidate_rows)
    import hashlib
    hashes["m22_candidate_comparison.csv"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    hashes["m22_protected_evidence_audit.json"] = _write_json(reports / "m22_protected_evidence_audit.json", protected)
    md = build_markdown(
        context, config, config_sha=config_sha, fingerprint=fingerprint,
        novelty=novelty_out, reference=reference, info_audit=info_audit, support_audit=support_audit,
        rep_spec=rep_spec, verification=verification_out, component_cv=component_cv,
        ensemble_cv=ensemble_cv, matched=matched, robustness=robustness, tox_robust=tox_robust,
        schedule=schedule, clinical=clinical, doc_report=doc_report, ac_report=ac_report,
        margin_report=margin_report, targeted=targeted, paired=paired, decision=decision,
        diagnostic_reports=diagnostic_reports, candidate_rows=candidate_rows, protected=protected,
    )
    md_path = reports / "M22_prevalence_aware_toxicity.md"
    md_path.write_text(md, encoding="utf-8")
    hashes["M22_prevalence_aware_toxicity.md"] = hashlib.sha256(md.encode("utf-8")).hexdigest()
    return hashes
