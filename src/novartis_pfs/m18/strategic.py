"""M18A strategic audit, M17A reconciliation, M18D integrated audit/proposal, M18E synthesis helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def build_m17a_reconciliation_markdown(config: Mapping[str, Any]) -> str:
    """Versioned correction record; historical M17A files are never modified."""
    rec = config["m18a"]["m17a_reconciliation"]
    lines = [
        "# M17A.1 — Versioned Protocol Reconciliation (does not modify historical M17A files)",
        "",
        f"- **Date:** {config.get('date', '2026-12-26')}",
        f"- **Milestone:** M18A / M17A.1 reconciliation",
        "- **Status:** versioned correction only; historical M17A config, reports and decision are preserved byte-unchanged.",
        "",
        "## 1. E13 preservation",
        "",
        "E13 (Pannunzio et al. / `cdk46i-metastatic-bc-ml`, pinned commit `5be448c1f4f6d4d2220cae2367487dc6b7705a25`) remains **`M17A_NOT_FEASIBLE_OR_BLOCKED`** for the historical qualification decision and is not authorized for acquisition, integration, model reuse, training, validation, notebook or submission. The corrected record below does not alter that outcome.",
        "",
        "E13 remains unqualified because of substantively unresolved, independent gates:",
        "",
        "- **Endpoint:** publication/public files expose combined PFS including death or combined PD; death-to-progression recoding is prohibited and the documented-progression endpoint for the competition cannot be verified from the available public file.",
        "- **Day-99 landmark:** date fields are absent in the public validation workbook; exact Day-99 landmark eligibility cannot be verified (descriptive PFS>99-day approximation is not a verified risk set).",
        "- **Feature compatibility:** only two informative compatible shared predictor concepts were available under the project's current spaces (`age_group`, `menopausal_status`), below even the corrected minimum of five; all masked site/receptor/treatment slots and many modalities are unsupported and cannot be mapped.",
        "- **Licensing/independence:** unresolved dataset/model-specific licensing and unexcluded overlap/independence concerns remain unresolved.",
        "",
        "## 2. Corrected requirement and partial-availability interpretation",
        "",
        "- The original Architect requirement was **at least five informative compatible predictor concepts**, not ten. The historical M17A configuration/report recorded a minimum of 10; that historical record is preserved, but the reconciliation supersedes it for future interpretation.",
        "- Under the corrected minimum of 5, E13 would still fail the feature-compatibility gate because only 2 informative shared predictor concepts were found; the other failing gates independently prevent qualification.",
        "- **Partial public cohort availability is not automatically disqualifying.** The historical M17A public validation workbook contained 138/459 reported patients (30.1%) and no separate training file; partial availability alone is not the reason E13 is blocked. The endpoint, landmark, feature-compatibility and licensing/independence failures are the substantive reasons.",
        "",
        "## 3. Sources not assessed due to incomplete original prompt",
        "",
        "The original M17A prompt body available in the local session was incomplete, causing E14 and E15 not to be assessed in M17A:",
        "",
        "- **E14:** Zenodo record `10055012` — classification **`NOT_EVALUATED`**; adequate existing locally authorized metadata evidence was not available, no new external search or acquisition is performed in M18, and it remains outside authorized patient-level research scope.",
        "- **E15:** Mendeley Data DOI `10.17632/6xhbthd425.1` — classification **`NOT_EVALUATED`**; adequate existing locally authorized metadata evidence was not available, no new external search or acquisition is performed in M18, and it remains outside authorized patient-level research scope.",
        "",
        "No broad external-data search is launched; main M18 research is not delayed for these sources. No external patient-level data acquisition, provider contact, license acceptance or pretrained model execution is authorized.",
        "",
        "## 4. Preservation",
        "",
        "- Historical M17A config/report/Markdown/JSON/CSV files remain byte-unchanged.",
        "- This reconciliation is recorded via `reports/M17A_1_protocol_reconciliation.md` and `reports/m18_strategic_audit.json`; it does not overwrite prior scientific decisions.",
        f"- Historical configuration: `{rec['historical_config_path']}`; preserved historical reports: {', '.join(f'`{p}`' for p in rec['historical_report_paths'])}.",
        "",
    ]
    return "\n".join(lines)


def _clean_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def build_historical_opportunity_matrix(repo_root: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Extract practical-effect aggregate evidence from existing reports only."""
    columns = [
        "milestone", "candidate_id", "role", "family", "feature_representation",
        "clean_primary_c_index", "clean_delta_vs_k03", "worst_frozen_delta_vs_k03",
        "mean_frozen_delta_vs_k03", "worst_schedule_delta_vs_k03", "mean_schedule_delta_vs_k03",
        "mean_domain_c_index", "delta_within_domain_vs_k03", "complementarity_spearman_mean_vs_k03",
        "rank_disagreement_mean_vs_k03", "candidate_concordance_on_k03_disagreement_pairs",
        "k03_concordance_on_disagreement_pairs", "net_equivalent_pairs_total",
        "practical_effect_note", "source_report",
    ]
    rows: list[dict[str, Any]] = []

    def add_row(**kwargs: Any) -> None:
        base = {c: kwargs.get(c) for c in columns}
        rows.append(base)

    # M7 candidate comparison.
    p = repo_root / "reports/m7_candidate_comparison.csv"
    if p.is_file():
        with p.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                add_row(
                    milestone="M7", candidate_id=r.get("candidate_id"), role=r.get("role"),
                    family=r.get("family") or r.get("model_kind"), feature_representation=r.get("feature_space") or r.get("blocks"),
                    clean_primary_c_index=_clean_float(r.get("primary_mean_outer_fold_c_index")),
                    clean_delta_vs_k03=_clean_float(_first_present(r, ["delta_vs_REF_K02_AFT_ECOG_CLEAN", "delta_vs_REF_K01_ECOG_CLEAN"])),
                    worst_frozen_delta_vs_k03=_clean_float(r.get("worst_stress_delta")),
                    mean_frozen_delta_vs_k03=_clean_float(r.get("mean_stressed_delta")),
                    source_report="reports/m7_candidate_comparison.csv",
                )

    # M8C / M8C.3 / M8C.4 candidate comparison CSVs share a common schema family.
    for fname, milestone, prefix in (
        ("m8c_candidate_comparison.csv", "M8C.1-2", "M8C"),
        ("m8c3_candidate_comparison.csv", "M8C.3", "M8C3"),
        ("m8c4_candidate_comparison.csv", "M8C.4", "M8C4"),
    ):
        p = repo_root / "reports" / fname
        if not p.is_file():
            continue
        with p.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                top_timing = _clean_float(r.get("mean_timing_stress_delta_vs_clean"))
                schedule_mean = _clean_float(r.get("mean_schedule_stress_delta_vs_clean"))
                add_row(
                    milestone=milestone,
                    candidate_id=r.get("candidate_id"),
                    role=r.get("role"),
                    family=r.get("family") or r.get("model_kind"),
                    feature_representation=r.get("feature_representation") or r.get("representation_id"),
                    clean_primary_c_index=_clean_float(_first_present(r, ["clean_primary_mean_outer_fold_c_index"])),
                    clean_delta_vs_k03=_clean_float(_first_present(r, ["delta_vs_k03_clean_primary"])),
                    worst_frozen_delta_vs_k03=_clean_float(_first_present(r, ["worst_stress_delta", "worst_degradation_delta"])),
                    mean_frozen_delta_vs_k03=_clean_float(r.get("mean_stressed_delta")),
                    worst_schedule_delta_vs_k03=_clean_float(_first_present(r, ["worst_schedule_stress_delta_vs_clean", "worst_timing_stress_delta_vs_clean"])),
                    mean_schedule_delta_vs_k03=_clean_float(_first_present(r, ["mean_schedule_stress_delta_vs_clean", "mean_timing_stress_delta_vs_clean"])),
                    mean_domain_c_index=_clean_float(r.get("mean_eligible_within_domain_c_index")),
                    delta_within_domain_vs_k03=_clean_float(r.get("delta_within_domain_vs_k03")),
                    complementarity_spearman_mean_vs_k03=_clean_float(r.get("mean_within_fold_spearman_vs_k03")),
                    rank_disagreement_mean_vs_k03=_clean_float(r.get("mean_rank_disagreement_vs_k03")),
                    candidate_concordance_on_k03_disagreement_pairs=_clean_float(r.get("candidate_concordance_on_k03_disagreement_pairs")),
                    k03_concordance_on_disagreement_pairs=_clean_float(r.get("k03_concordance_on_disagreement_pairs")),
                    practical_effect_note=(
                        f"clean-robustness contrast={top_timing if top_timing is not None else schedule_mean}"
                        if (top_timing is not None or schedule_mean is not None) else None
                    ),
                    source_report=f"reports/{fname}",
                )

    # M12B / M12C / M13 / M14B / M16.2 candidate comparison CSVs.
    for fname, milestone in (
        ("m12b_candidate_comparison.csv", "M12B"),
        ("m12c_candidate_comparison.csv", "M12C"),
        ("m13_candidate_comparison.csv", "M13"),
        ("m14b_candidate_comparison.csv", "M14B"),
        ("m16_2_candidate_comparison.csv", "M16.2"),
    ):
        p = repo_root / "reports" / fname
        if not p.is_file():
            continue
        with p.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                clean_delta = _clean_float(_first_present(r, [
                    "clean_delta_vs_k03", "stage_b_clean_delta_vs_k03", "stage_c1_delta_vs_k03",
                    "delta_vs_k03_clean",
                ]))
                clean_primary = _clean_float(_first_present(r, [
                    "clean_primary_c_index", "stage_b_clean_primary", "stage_c1_clean_primary",
                    "stage_c_clean_primary",
                ]))
                worst_frozen = _clean_float(_first_present(r, [
                    "worst_frozen_delta_vs_k03", "stage_b_worst_frozen_delta", "stage_b_worst_robustness_delta",
                    "stage_c1_worst_frozen_delta_vs_k03", "stage_c1_worst_robustness_delta_vs_k03",
                ]))
                mean_frozen = _clean_float(_first_present(r, [
                    "mean_frozen_delta_vs_k03", "stage_b_mean_frozen_delta", "stage_b_mean_robustness_delta",
                    "stage_c1_mean_robustness_delta_vs_k03",
                ]))
                worst_sched = _clean_float(_first_present(r, [
                    "stage_b_worst_schedule_delta", "stage_c1_worst_schedule_delta_vs_k03", "worst_schedule_delta_vs_k03",
                ]))
                mean_sched = _clean_float(_first_present(r, [
                    "stage_b_mean_schedule_delta", "stage_c1_mean_schedule_delta_vs_k03", "mean_schedule_delta_vs_k03",
                ]))
                add_row(
                    milestone=milestone,
                    candidate_id=r.get("candidate_id"),
                    role=r.get("role"),
                    family=r.get("family") or r.get("method") or r.get("representation"),
                    feature_representation=r.get("representation") or r.get("feature_representation") or r.get("blocks"),
                    clean_primary_c_index=clean_primary,
                    clean_delta_vs_k03=clean_delta,
                    worst_frozen_delta_vs_k03=worst_frozen,
                    mean_frozen_delta_vs_k03=mean_frozen,
                    worst_schedule_delta_vs_k03=worst_sched,
                    mean_schedule_delta_vs_k03=mean_sched,
                    mean_domain_c_index=_clean_float(_first_present(r, ["mean_eligible_within_domain_c_index", "mean_eligible_within_domain_c_index"])),
                    delta_within_domain_vs_k03=_clean_float(_first_present(r, ["stage_b_worst_feature_block_delta", "stage_c_pseudo_domain_mean_delta_vs_k03"])),
                    source_report=f"reports/{fname}",
                )

    # M9.2 / M9.3 candidate comparison CSVs.
    for fname, milestone in (("m9_2_candidate_comparison.csv", "M9.2"), ("m9_3_candidate_comparison.csv", "M9.3")):
        p = repo_root / "reports" / fname
        if not p.is_file():
            continue
        with p.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                add_row(
                    milestone=milestone,
                    candidate_id=r.get("candidate_id"),
                    role=r.get("role"),
                    family=r.get("candidate_type") or r.get("formula"),
                    feature_representation=r.get("standalone_component_id") or r.get("formula"),
                    clean_primary_c_index=_clean_float(r.get("clean_primary_mean_outer_fold_c_index")),
                    clean_delta_vs_k03=_clean_float(_first_present(r, ["clean_delta_vs_ref_k03", "clean_delta_vs_ref_k03"])),
                    worst_frozen_delta_vs_k03=_clean_float(r.get("worst_frozen_stress_delta_vs_ref_k03")),
                    mean_frozen_delta_vs_k03=_clean_float(r.get("mean_frozen_stress_delta_vs_ref_k03")),
                    worst_schedule_delta_vs_k03=_clean_float(r.get("worst_schedule_stress_delta_vs_ref_k03")),
                    mean_schedule_delta_vs_k03=_clean_float(r.get("mean_schedule_stress_delta_vs_ref_k03")),
                    mean_domain_c_index=_clean_float(r.get("mean_eligible_within_domain_c_index")),
                    delta_within_domain_vs_k03=_clean_float(r.get("mean_eligible_within_domain_delta_vs_ref_k03")),
                    complementarity_spearman_mean_vs_k03=_clean_float(r.get("mean_within_fold_spearman_vs_ref_k03")),
                    rank_disagreement_mean_vs_k03=_clean_float(r.get("pair_disagreement_vs_ref_k03")),
                    net_equivalent_pairs_total=_clean_float(_first_present(r, ["net_concordance_change_equivalent_pairs_total_15fold_descriptive_vs_ref_k03", "net_eq_pairs_vs_ref_k03"])),
                    source_report=f"reports/{fname}",
                )

    # M15 Stage C1 screening JSON.
    p = repo_root / "reports/m15_stage_c1_screening.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        for cid, rec in sorted(d.get("candidates", {}).items()):
            add_row(
                milestone="M15", candidate_id=cid, role="candidate", family="conditionally_weighted_stack",
                feature_representation="three accepted K03 components",
                clean_primary_c_index=_clean_float(rec.get("clean_primary_c_index")),
                clean_delta_vs_k03=_clean_float(rec.get("clean_delta_vs_k03")),
                worst_frozen_delta_vs_k03=_clean_float(rec.get("worst_robustness_delta_vs_k03")),
                mean_frozen_delta_vs_k03=_clean_float(rec.get("mean_robustness_delta_vs_k03")),
                source_report="reports/m15_stage_c1_screening.json",
            )

    # M16.1 Stage B screening JSON.
    p = repo_root / "reports/m16_1_screening_results.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        for cid, rec in sorted(d.get("aggregates", {}).items()):
            add_row(
                milestone="M16.1", candidate_id=cid, role="reference_or_candidate",
                family="independent_empirical_bayes" if "INDEPENDENT" in cid else ("legacy_qol_control" if "LEGACY" in cid else "reference"),
                feature_representation="K03 A/B + EB/legacy features" if cid != "REF_K03" else "K03 reference",
                clean_primary_c_index=_clean_float(rec.get("clean_primary_c_index")),
                clean_delta_vs_k03=_clean_float(rec.get("delta_vs_k03_clean")),
                worst_frozen_delta_vs_k03=_clean_float(rec.get("worst_frozen_delta_vs_k03")),
                mean_frozen_delta_vs_k03=_clean_float(rec.get("mean_frozen_delta_vs_k03")),
                worst_schedule_delta_vs_k03=_clean_float(rec.get("worst_schedule_delta_vs_k03")),
                mean_schedule_delta_vs_k03=_clean_float(rec.get("mean_schedule_delta_vs_k03")),
                source_report="reports/m16_1_screening_results.json",
            )

    # Add practical effect notes for agents.
    for row in rows:
        cd = row.get("clean_delta_vs_k03")
        wf = row.get("worst_frozen_delta_vs_k03")
        mf = row.get("mean_frozen_delta_vs_k03")
        dw = row.get("delta_within_domain_vs_k03")
        notes = []
        if cd is not None and -0.005 <= cd < 0.003:
            notes.append("small_clean_loss_or_flat")
        if cd is not None and cd >= 0.003:
            notes.append("registry_wide_gain")
        if wf is not None and wf >= 0.0:
            notes.append("nonnegative_worst_robustness_delta")
        if mf is not None and mf >= 0.0:
            notes.append("nonnegative_mean_robustness_delta")
        if dw is not None and dw >= 0.0:
            notes.append("nonnegative_within_domain_delta")
        cand = row.get("candidate_concordance_on_k03_disagreement_pairs")
        refc = row.get("k03_concordance_on_disagreement_pairs")
        if cand is not None and refc is not None and cand > refc:
            notes.append("higher_disagreement_pair_concordance_than_k03")
        if notes:
            existing = row.get("practical_effect_note")
            row["practical_effect_note"] = ";".join(([existing] if existing else []) + notes)

    # Summary opportunity statistics.
    with_clean = [r for r in rows if r["clean_delta_vs_k03"] is not None]
    small_clean = [r for r in with_clean if -0.01 <= float(r["clean_delta_vs_k03"]) < 0.001]
    positive_rob = [r for r in with_clean if r["mean_frozen_delta_vs_k03"] is not None and float(r["mean_frozen_delta_vs_k03"]) >= 0.0]
    positive_macro = [r for r in with_clean if r["delta_within_domain_vs_k03"] is not None and float(r["delta_within_domain_vs_k03"]) >= 0.0]
    summary = {
        "rows": len(rows),
        "rows_with_clean_delta": len(with_clean),
        "small_clean_loss_within_0p01_count": len(small_clean),
        "nonnegative_mean_robustness_count": len(positive_rob),
        "nonnegative_within_domain_count": len(positive_macro),
        "stable_candidates_small_clean_loss_and_nonnegative_robustness": sorted(
            {r["candidate_id"] for r in small_clean if r["mean_frozen_delta_vs_k03"] is not None and float(r["mean_frozen_delta_vs_k03"]) >= 0.0}
        )[:30],
        "feature_block_utility_variation_evidence": [
            "M8C/M8C3/M8C4 and M12C aggregate reports document representation/domain-dependent effect sizes; no new unrestricted feature search was performed.",
            "M8C source-restricted transfer source-vs-size-matched control deltas were below controls; M8C.4 harmonized representations changed clean and schedule metrics modestly without passing routes.",
            "M12C added documented clinical blocks and TOXICITY_CODED produced a small clean gain (+0.000470 on 15 folds) but failed research routes; feature-block stress deltas varied.",
        ],
        "pooled_vs_within_population_note": "Pooled OOF concordance is never computed; previous reports use repeated within-fold C-index and within-domain C-index separately. Pooled patient discrimination can hide between-population calibration/ranking differences and is not comparable to trial C-index.",
        "practical_effect_size_note": "All entries are aggregate effect sizes from existing reports (no p-value-only interpretation); no historical decisions are rewritten.",
    }
    return rows, columns, summary


def build_validation_gap_analysis(
    config: Mapping[str, Any], opportunity_summary: Mapping[str, Any]
) -> dict[str, Any]:
    levels = [
        {
            "level_id": "in_distribution_registry_discrimination",
            "definition": "Official within-registry Harrell C-index on frozen M3 development folds (primary repeated means over repeats/folds).",
            "observable_locally": True,
            "local_measure": "repeated outer-fold registry C-index; no pooled global OOF C-index",
            "limitation": "Measures average ranking within registry patients only; blind to trial population differences and conditional subgroup harm.",
        },
        {
            "level_id": "generalization_under_observable_registry_population_shifts",
            "definition": "Discrimination within observable clinical/treatment strata and across ordered source-to-target domain shifts using outcome-independent registry proxies.",
            "observable_locally": True,
            "local_measure": "M8C/M18B within-domain and equal-domain macro-average C-index, worst eligible domain, paired matched controls",
            "limitation": "Pseudo-domains are registry proxies with covariate overlap limitations; overlapping axes are not independent populations and do not reconstruct the hidden trial.",
        },
        {
            "level_id": "robustness_to_acquisition_and_documentation_changes",
            "definition": "Sensitivity to thinning, missing tables/modalities, ECOG availability, schedule changes and feature-block unavailability.",
            "observable_locally": True,
            "local_measure": "13 frozen robustness, 7 schedule and 6 M12C feature-block stresses on validation features using clean-fitted states",
            "limitation": "Hypothetical stress perturbations are not measured trial acquisition schedules; stress definitions can only approximate transportability.",
        },
        {
            "level_id": "conditional_subgroup_discrimination",
            "definition": "Discrimination within predeclared clinical subgroups and population case-mix compositions.",
            "observable_locally": True,
            "local_measure": "M8C S06 subgroup metrics (adequate groups only; inadequate descriptive-only), domain conditional metrics, case-mix sensitivity summaries",
            "limitation": "Small subgroup sizes yield weak statistical support; inadequate subgroups are descriptive-only; repeated folds share patients.",
        },
        {
            "level_id": "clinical_trial_discrimination",
            "definition": "Official Harrell C-index on hidden clinical-trial population, which contributes half of the competition objective.",
            "observable_locally": False,
            "local_measure": None,
            "limitation": "No trial labels locally; cannot be estimated from registry labels; no proxy-domain result is a trial performance estimate; any future STUDYTYPE routing requires separate rule verification and authorization.",
        },
    ]
    gates = [
        {
            "gate_id": "repeat_2027_clean_delta_and_folds",
            "historical_use": "M9.x/M13/M14B/M15/M16.x used repeat-2027 five folds with clean delta thresholds and fold nonnegativity as screening.",
            "potentially_rejects_useful_transfer_candidate": True,
            "reason": "A model whose benefit is concentrated in shifted/robust subpopulations but average registry discrimination is flat can fail a clean average delta threshold and fold nonnegativity even when macro-domain or worst-domain evidence is positive. M18B and M18C therefore evaluate all 15 folds and add equal-domain macro/worst-domain criteria instead of using repeat-2027 clean mean as the sole elimination gate.",
        },
        {
            "gate_id": "worst_and_mean_frozen_stress_guardrails",
            "historical_use": "M15/M16.2 required worst frozen/robustness and schedule stress deltas near zero relative to K03.",
            "potentially_rejects_useful_transfer_candidate": True,
            "reason": "These guardrails are necessary for robustness, but combined with a clean-primary gate they can reject a candidate that trades a small clean loss for improved population-shift robustness. M18C keeps guardrails within Route A and defines separate Route B with explicit allowable clean degradation and required macro/worst-domain gains.",
        },
        {
            "gate_id": "single_component_or_single_aspect_thresholds",
            "historical_use": "Individual phenotype/feature-block/ensemble screens often require positive average improvement across all folds/targets.",
            "potentially_rejects_useful_transfer_candidate": True,
            "reason": "Aggregated single-number thresholds can hide clinically heterogeneous domain effects; M18B/M18C require matched controls, domain-level effects, overlap/ESS safeguards and worst-domain criteria plus uncertainty reporting.",
        },
        {
            "gate_id": "no_trial_label_proxy_substitution",
            "historical_use": "All accepted local gates evaluated registry outcomes only despite official equal trial/registry weighting.",
            "potentially_rejects_useful_transfer_candidate": True,
            "reason": "Registry-wide concordance is an incomplete proxy for the competition objective. Equal-domain and worst-domain proxy criteria are added only as research qualification, never as substitute trial estimates.",
        },
        {
            "gate_id": "complementarity_or_novelty_only",
            "historical_use": "Complementarity and novelty reports have been descriptive; no automatic promotion on novelty/complementarity alone.",
            "potentially_rejects_useful_transfer_candidate": False,
            "reason": "Retained: complementarity/novelty alone does not qualify a model.",
        },
    ]
    return {
        "schema_version": "m18-validation-gap-analysis-v1",
        "milestone": "M18A",
        "config_sha256": None,  # filled by runner once config hash known
        "scope": "Conceptual validation-objective review; no new outcomes or selection performed in this document.",
        "objective_levels": levels,
        "historical_selection_gates_and_transfer_blind_spots": gates,
        "local_registry_proxy_limit": (
            "Local labels cover only 974 registry development patients. Trial concordance cannot be estimated locally; "
            "M18B/C proxy-domain results establish at most usefulness under simulated registry shifts."
        ),
        "no_retroactive_rewrite": True,
        "opportunity_summary": dict(opportunity_summary),
        "M18_design_response": {
            "M18B": "Equal-domain macro-average adapted-minus-matched-source-only improvement, 60% positive ordered domains, worst domain deterioration limit and overlap/ESS safeguards.",
            "M18C": "Separate Route A general discrimination and Route B population-shift robustness with macro/worst domain improvements and non-concentration conditions.",
            "no_automatic_promotion": True,
        },
    }


def build_integrated_notebook_audit(
    config: Mapping[str, Any], existing_audit: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": "m18-public-notebook-integrated-audit-v1",
        "milestone": "M18D",
        "status": "AVAILABLE_LOCAL_VERIFIED_STATIC_AUDIT_COMPLETE_NOT_ADOPTED",
        "source_availability": {
            "available_locally": True,
            "status": "AVAILABLE_LOCAL_VERIFIED",
            "status_enum_used": "AVAILABLE_LOCAL_VERIFIED",
            "source_unavailable_status_not_triggered": config["m18d"]["source_not_available_status"],
            "local_path": config["m18d"]["local_path"],
            "expected_sha256": config["m18d"]["expected_sha256"],
            "observed_sha256": existing_audit["source_integrity"]["sha256"],
            "previously_recorded_sha256": existing_audit["source_integrity"]["previously_recorded_sha256"],
            "hash_discrepancy": False,
            "file_unmodified": True,
            "executed_by_executor": False,
            "committed_to_repository": False,
            "excluded_from_commit": True,
            "prior_detailed_audit_path": "reports/m18d_static_methodology_audit.json",
            "prior_detailed_audit_sha256": config["m18d"]["source_integrity_previous_audit_sha256"],
            "prior_markdown_report_path": "reports/M18D_public_notebook_static_methodology_audit.md",
            "reported_public_leaderboard_score_contextual_only": 0.73,
            "leaderboard_score_used_for_selection_or_tuning": False,
        },
        "static_pipeline_audit": {
            "structure": existing_audit["notebook_metadata"],
            "runtime_and_dependencies": {
                "kaggle_metadata": existing_audit["environment_runtime_audit"]["declared_kaggle_environment"],
                "imports": existing_audit["environment_runtime_audit"]["imported_modules"],
                "runtime_pip_install_present": existing_audit["environment_runtime_audit"]["runtime_package_installation_present"],
                "native_runtime_policy_compatible": existing_audit["environment_runtime_audit"]["native_kaggle_runtime_first_policy_compatible"],
                "external_models": existing_audit["environment_runtime_audit"]["external_model_or_weight_attachments_required"],
                "network_calls_detected": existing_audit["environment_runtime_audit"]["network_calls_detected_in_code"],
            },
            "feature_engineering_summary": {
                "saved_run_feature_counts": existing_audit["feature_engineering_audit"]["saved_run_feature_counts"],
                "feature_sources": existing_audit["feature_engineering_audit"]["feature_sources"],
                "temporal_contract_reliance": existing_audit["input_data_access_and_boundary_audit"]["data_contract_note"],
                "raw_day_boundary_check_all_le_99": existing_audit["input_data_access_and_boundary_audit"]["raw_aggregate_day_boundary_check"]["all_feature_day_values_le_99"],
                "training_only_preprocessing_present": False,
                "preprocessing_issues": existing_audit["feature_engineering_audit"]["training_only_preprocessing_violations"],
            },
            "masked_identifier_audit": existing_audit["feature_engineering_audit"]["masked_variable_handling"],
            "validation_and_transduction_audit": existing_audit["validation_and_transduction_audit"],
            "normalization_and_blending_audit": {
                "within_study_rank_normalization": True,
                "rank01_based_blending": True,
                "leaderboard_dependent_weights": existing_audit["ensemble_weights_and_public_leaderboard_audit"],
                "live_trial_weight_solver": existing_audit["ensemble_weights_and_public_leaderboard_audit"]["weighted_public_score_usage_chain"] if "weighted_public_score_usage_chain" in existing_audit["ensemble_weights_and_public_leaderboard_audit"] else existing_audit["ensemble_weights_and_public_leaderboard_audit"]["public_leaderboard_usage_summary"],
                "fallback_behavior": existing_audit["submission_contract_and_runtime_failure_audit"]["failure_handling_and_fallback"],
            },
            "censoring_handling_audit": {
                "competition_endpoint_orientation": "higher prediction = earlier progression risk; Harrell comparable pairs; XGBoost AFT uses landmark-relative tau = PROGRESSDAY - 99 with censored upper bound +inf; SurvivalPFN receives T-99 and event indicator.",
                "pair_construction": "Accurate official comparable-pair logic appears implemented in PairEngine; ties count one half; censoring preserved in survival objectives.",
                "limitations": "SurvivalPFN and TabPFN external models not verified locally; intermediate landmark binary models exclude censored-before-horizon patients with reweighting; no calibration of survival probabilities is attempted.",
            },
        },
        "methodological_differences_vs_project": [
            "Uses full 1,146 labelled training patients for final fit, whereas current development research requires frozen 974-patient development partition and untouched consumed confirmation partition.",
            "No frozen M3 repeated nested CV or local validation protocol; internal folds only bag models and store unused OOF c-index.",
            "Offline weights and live trial solver depend on public leaderboard scores/order and hidden-test-cohort rank correlations; project forbids leaderboard probing/score-driven optimization and test-time transductive fitting.",
            "Infers masked clinical identities (METALOC liver/bone/visceral, RECSTATUS PR/ER, PriorMED class endocrine/chemo); project forbids inferred mappings.",
            "Uses test-cohort percentile ranks in domain_pair_table and within-study rank normalization; project requires train-only preprocessing.",
            "Uses runtime pip install offline TabPFN wheels and attaches TabPFN v2/SurvivalPFN model assets; project requires empty Kaggle Install dependencies and has TabPFN v2 blocked pending license; SurvivalPFN already evaluated negative in M8A/M8B.",
            "Heterogeneous missingness/scaling policies across models including missingness flags; project M5 clinical_value_focused/acquisition-restricted spaces avoid generic missingness proxies.",
            "Fail-open broad try/except fallback routes can export a valid file from reduced/backup models; project requires fail-closed behavior.",
            "Combines seven-model public recipe plus secondary rankings with multiple feature tables and rank ensembles; project has not tested this specific integrated multi-family architecture end-to-end.",
        ],
        "legitimate_predictive_mechanisms_separated_from_leaderboard_procedures": {
            "legitimate_or_hypothesis_worthy": [
                "PSD kernel / polynomial / RBF / additive survival rankers with training-only rank-Gaussian features (M16.2 tested polynomial kernel controls negatively; other families remain hypotheses only).",
                "Multi-family rank averaging across heterogeneous survival objectives and feature views (requires clean independent implementation and matched controls; prior M15 stacking negative, not this exact family combination).",
                "Interval-horizon discrete hazard classifiers with censoring-aware horizon weighting (related to M13 IPCW/PWE but distinct tree/classifier implementation; hypothesis only).",
                "Conditional KM log-time imputation and martingale/rank pseudo-target regression (martingale XGB tested negatively M16.2; conditional log-time target untested).",
                "Leave-one-visit-table-out view averaging (fixed five-view K03 already tested negatively M16.2).",
            ],
            "leaderboard_dependent_or_prohibited": [
                "Offline WEIGHTS solved from public leaderboard scores; embedded 15 historical score observations + 7 constraints at 0.72; 5 board-order constraints; 2 sent weight vectors.",
                "Live l26 Bayesian GP/Gibbs latent score posterior + SLSQP trial weight solver using public scores and hidden-trial rank correlations (min 100 trial rows; shrink 0.85/0.15; cap=2.0; neg=4.0).",
                "REGISTRY_PULL=0.08 and V1LP 0.14/0.04 probe constants tuned from board feedback.",
                "Inferred masked code identity mappings (METALOC/RECSTATUS/PTMEDNAM) and clinical composites built from them.",
                "Test-cohort rank(pct=True) count features and inference-time correlation/rank adaptation.",
                "Runtime pip installation and blocked TabPFN v2 checkpoints/Prior Labs License; SurvivalPFN re-execution without new hypothesis.",
                "Broad exception fallback that can silently export backup Cox or fixed-weight route.",
            ],
        },
        "interactions_never_evaluated_in_project": [
            {
                "interaction_id": "I01_MULTIFAMILY_VIEW_RANK_STACK",
                "description": "Combining tree survival models (XGBoost AFT/Cox), linear Ridge Cox, pairwise rankers (linear/kernel), and interval-hazard discrete classifiers across multiple clean feature views via fixed within-study rank averaging.",
                "prior_evidence": "K03 combines only XGBoost AFT + XGBoost Cox + linear pairwise ranker on two fixed representations; M15 learned stacking of only those three components failed; M16.2 tested kernel/martingale/multiview additions individually and fixed K03 ensembles negatively.",
                "why_not_tested": "The specific multi-family multi-view integrated architecture with rank-averaged heterogeneous survival objectives and view-specific representations has not been reimplemented identically.",
            },
            {
                "interaction_id": "I02_INTERVAL_HAZARD_PLUS_TREE_SURVIVAL",
                "description": "Combining discrete interval-hazard classifiers (with known-status weighting and early-interval emphasis) with continuous-time tree survival and pairwise ranking models.",
                "prior_evidence": "M13 tested IPCW multi-horizon XGBoost, Poisson PWE XGBoost and pseudo-RMST XGBoost standalone and 2/3-K03 fixed ensembles; no bagged interval-hazard classifier rank-averaged with tree survival/Cox/ranking families was tested.",
                "why_not_tested": "Different objective formulation and feature-view coupling; hypothesis only, requires clean independent implementation and matched controls.",
            },
            {
                "interaction_id": "I03_MULTI_VIEW_OMISSION_RANK_AVERAGING_BEYOND_K03",
                "description": "Leave-one-visit-table-out five-view rank averaging applied to a broader multi-family ensemble rather than only K03 fixed models.",
                "prior_evidence": "M16.2 evaluated five-view K03 inference only (negative); M7/M9 stress robustness used omissions as perturbations, not as an expanded multi-family inference ensemble.",
                "why_not_tested": "Only fixed K03 states were tested; broader family interaction not evaluated.",
            },
            {
                "interaction_id": "I04_CONDITIONAL_KM_TARGET_REGRESSION",
                "description": "Conditional Kaplan-Meier log-time imputation target and martingale/residual rank blends in the integrated multi-family stack.",
                "prior_evidence": "M8A/M9 used KM jackknife RMST pseudo-observations; M16.2 tested martingale XGBoost; conditional KM log-time XGBoost was not in the locked panel.",
                "why_not_tested": "Hypothesis not previously in locked panel; requires independent implementation and clean validation.",
            },
        ],
        "audit_decision": {
            "notebook_executed": True if False else False,
            "not_adopted": True,
            "source_is_available_and_hash_verified": True,
            "no_third_party_code_or_weights_copied": True,
            "benchmark_launch_authorized": False,
            "limitations": existing_audit["limitations"],
        },
    }


def build_integrated_benchmark_proposal(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "m18-public-notebook-benchmark-proposal-v1",
        "milestone": "M18D",
        "status": "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED",
        "source_not_available_enum_not_triggered": config["m18d"]["source_not_available_status"],
        "source_integrity_requirement": {
            "filename": config["m18d"]["filename"],
            "expected_sha256": config["m18d"]["expected_sha256"],
            "prior_static_audit": "reports/m18d_static_methodology_audit.json",
            "must_not_execute_third_party_notebook": True,
        },
        "authorization_required": [
            "Architect review of this complete specification",
            "Separate Owner authorization before any execution",
            "No benchmark execution, model fitting or evaluation performed in M18D",
        ],
        "research_question": (
            "Does a clean, independently implemented integrated architecture inspired by the public notebook's "
            "legitimate multi-family/multi-view rank-averaging interactions improve registry-wide or population-shift "
            "survival ranking versus predeclared matched controls under the project's leakage-free frozen protocol?"
        ),
        "dependency_contract": {
            "cpu_only": True,
            "no_gpu_or_cuda": True,
            "kaggle_install_dependencies": [],
            "allowed_runtime_packages": ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"],
            "no_runtime_pip_or_package_replacement": True,
            "no_external_checkpoints_weights_or_downloads": True,
            "blocked_or_deferred": {
                "tabpfn_v2": "BLOCKED_PENDING_APPROVAL (Prior Labs License; not acquired/executed)",
                "survivalpfn": "not included in clean benchmark (M8A/M8B negative and external asset); no re-run without new hypothesis",
                "catboost_survivalaft_and_classifiers": "deferred pending separate Owner dependency authorization and isolated environment contract; not silently substituted",
                "astroid_leaderboard_solver_and_public_score_weights": "permanently excluded",
            },
            "native_runtime_policy": "Follows ADR-057/ADR-058: preserve native libraries, empty Install dependencies, no runtime installs.",
        },
        "data_and_validation_contract": {
            "development_partition_only": True,
            "development_patients": 974,
            "frozen_m3_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_never_reopened_or_rescored": True,
            "hidden_test_never_accessed": True,
            "no_leaderboard_probing_or_public_score_feedback": True,
            "all_preprocessing_fitted_on_outer_training_only": True,
            "all_normalization_references_fitted_on_outer_training_predictions_only": True,
            "no_inferred_masked_identifier_mappings": True,
            "studietype_never_predictor_or_routing_in_local_registry_experiment": True,
            "feature_days_all_le_99_and_no_post_day99_features": True,
        },
        "clean_architecture_specification": {
            "inspiration_only": "Independent implementation of general methodological interactions; no notebook code, constants, weights, leaderboard data or inferred semantic mappings copied.",
            "feature_views": [
                {
                    "view_id": "COMPACT_ACCEPTED",
                    "source": "Accepted M5 clinical_baseline + ecog raw features (30 features); train-only clinical_value_focused preprocessing",
                    "allowed": True,
                },
                {
                    "view_id": "TRANSFER_ACCEPTED",
                    "source": "Accepted M5 F_SHARED_TRANSFER_V2 (146 raw features); acquisition_restricted=True; train-only clinical_value_focused preprocessing",
                    "allowed": True,
                },
                {
                    "view_id": "LANDMARK_TRAJECTORY_ACCEPTED",
                    "source": "Fixed documented M5/M8C4 harmonized temporal features only if predeclared; no new inferred composite semantics and no masked code mappings",
                    "allowed": "Requires explicit predeclared fixed list before any execution",
                },
            ],
            "model_families": [
                {
                    "family_id": "BM_XGB_AFT",
                    "implementation": "Accepted K02 fixed XGBoost AFT on compact representation (must reproduce accepted K02 component behavior as sanity anchor).",
                    "matched_control_role": "control_and_component",
                },
                {
                    "family_id": "BM_XGB_COX",
                    "implementation": "Accepted K03 component B fixed XGBoost Cox on compact representation.",
                    "matched_control_role": "control_and_component",
                },
                {
                    "family_id": "BM_LINEAR_RANK",
                    "implementation": "Accepted K03 component C linear pairwise ranking on F_SHARED_TRANSFER_V2 (l2=1.0, max_iter=400).",
                    "matched_control_role": "control_and_component",
                },
                {
                    "family_id": "BM_KERNEL_RANK",
                    "implementation": "Clean polynomial/RBF pairwise ranking with training-only rank-Gaussian preprocessing following accepted M16.2 patterns; fixed predeclared kernel and L2.",
                    "matched_control_role": "component_with_rank_gaussian_control",
                },
                {
                    "family_id": "BM_INTERVAL_HAZARD",
                    "implementation": "Clean independent discrete-time interval-hazard model using permitted XGBoost binary:logistic across fixed accepted intervals/horizons, training-only censoring-aware sample weights; no CatBoost and no new feature semantics.",
                    "matched_control_role": "component_with_unweighted_horizon_control",
                },
                {
                    "family_id": "BM_LOG_TARGET_XGB",
                    "implementation": "Clean conditional-KM log-time pseudo-target XGBoost regressor on compact representation with training-only target construction.",
                    "matched_control_role": "component_with_alternative_target_control",
                },
            ],
            "excluded_components_and_procedures": [
                "All leaderboard-derived weights, public score lists, board order constraints, sent weight vectors, registry pull/probe constants and live test-cohort GP/SLSQP solver.",
                "All inferred masked identifier mappings and derived clinical products from MetALOC/RECSTATUS/PTMEDNAM semantic guesses.",
                "Test-cohort percentile rank features, transductive rank normalization and hidden-test-cohort correlation adaptation.",
                "Runtime package installation, TabPFN v2 weights/wheels, SurvivalPFN re-run, unqualified external checkpoints, external patient data.",
                "Broad try/except fallback exporting reduced models without explicit fail-closed stop; any hidden-score inference.",
                "STUDYTYPE predictor or trial-specific weight optimization in local registry development.",
            ],
            "integrated_candidates_predeclared": [
                {
                    "candidate_id": "M18D_CLEAN_EQ_K03",
                    "definition": "Predeclared control: exact accepted equal-weight K03 ensemble reference.",
                    "role": "reference",
                },
                {
                    "candidate_id": "M18D_CLEAN_MULTIFAMILY_EQUAL",
                    "definition": "Fixed equal-weight within-study rank average of clean standalone models BM_XGB_AFT, BM_XGB_COX, BM_LINEAR_RANK, BM_KERNEL_RANK, BM_INTERVAL_HAZARD and BM_LOG_TARGET_XGB (weights fixed a priori, no optimization).",
                    "role": "candidate",
                },
                {
                    "candidate_id": "M18D_CLEAN_TREE_PLUS_RANK",
                    "definition": "Fixed equal-weight average of BM_XGB_AFT/BM_XGB_COX/BM_LINEAR_RANK/BM_KERNEL_RANK only, isolating tree+linear/kernel interaction without added hazards/log-target.",
                    "role": "candidate",
                },
                {
                    "candidate_id": "M18D_CLEAN_HAZARD_PLUS_K03",
                    "definition": "Fixed 2/3 K03 + 1/3 BM_INTERVAL_HAZARD normalized rank average, matching accepted fixed-complementary-ensemble style.",
                    "role": "candidate",
                },
                {
                    "candidate_id": "M18D_CLEAN_LOGTARGET_PLUS_K03",
                    "definition": "Fixed 2/3 K03 + 1/3 BM_LOG_TARGET_XGB normalized rank average.",
                    "role": "candidate",
                },
                {
                    "candidate_id": "M18D_CLEAN_VIEW_OMISSION_MULTIFAMILY",
                    "definition": "Predeclared fixed multi-view inference averaging clean multifamily predictions across clean view plus deterministic omission views (fixed equal weights), only if Architect approves view definitions before execution.",
                    "role": "candidate",
                },
            ],
            "matched_controls": [
                {"candidate_component": "BM_KERNEL_RANK", "matched_control": "linear ranker with standard preprocessing and linear ranker with rank-Gaussian preprocessing (no kernel)", "isolates": "kernel nonlinearity vs preprocessing"},
                {"candidate_component": "BM_INTERVAL_HAZARD", "matched_control": "unweighted horizon classifier and accepted multi-horizon comparator where available", "isolates": "weighting/hazard formulation"},
                {"candidate_component": "BM_LOG_TARGET_XGB", "matched_control": "accepted pseudo-RMST/martingale XGBoost comparator where reproducible", "isolates": "pseudo-target choice"},
                {"candidate_component": "M18D_CLEAN_MULTIFAMILY_EQUAL", "matched_control": "each standalone family and M18D_CLEAN_TREE_PLUS_RANK", "isolates": "adding hazard and log-target families"},
                {"candidate_component": "M18D_CLEAN_HAZARD_PLUS_K03", "matched_control": "REF_K03 and BM_INTERVAL_HAZARD standalone", "isolates": "complementary ensemble effect"},
                {"candidate_component": "M18D_CLEAN_LOGTARGET_PLUS_K03", "matched_control": "REF_K03 and BM_LOG_TARGET_XGB standalone", "isolates": "complementary ensemble effect"},
            ],
        },
        "proposed_evaluation_protocol_if_authorized": {
            "folds": "all 15 frozen M3 outer folds; no Stage B repeat-2027-only elimination gate",
            "primary_metrics": [
                "clean primary repeated registry C-index",
                "equal-domain macro-average C-index across eligible M8B/M8C clinical domains",
                "worst eligible domain C-index and paired domain deltas vs K03",
                "all 13 frozen robustness, 7 schedule and 6 M12C feature-block stresses on clean-fitted state",
            ],
            "routes": {
                "Route_A_general_discrimination": "clean delta vs K03 >= +0.003 with accepted robustness/schedule guardrails (same guardrails as M18C Route A)",
                "Route_B_population_shift_robustness": "macro-domain delta >= +0.003, worst-domain delta >= +0.005, clean delta >= -0.005, mean frozen/schedule deltas >= -0.002, non-concentration criteria",
            },
            "uncertainty": "Paired patient-level stratified bootstrap B=2000 seed=3201 fixed OOF common weights; frequencies not posterior probabilities; domain macro bootstrap too.",
            "resource_budget_proposed": "CPU-only; measured first-fold probe before scaling; initial wall budget <= 90 minutes; target peak memory < 2 GiB; persist checksum-verified checkpoints incrementally under ignored artifacts/m18d_benchmark/ and resume safely.",
            "fail_closed": True,
            "no_automatic_promotion": True,
            "stop_conditions": [
                "M18D_BENCHMARK_BLOCKED_INTEGRITY_OR_PROTOCOL",
                "M18D_BENCHMARK_PARTIAL_RESUMABLE",
                "M18D_BENCHMARK_NO_QUALIFIED_CANDIDATE",
                "M18D_BENCHMARK_CANDIDATE_QUALIFIED_PENDING_REVIEW",
            ],
        },
        "excluded_ranking_list_confirmed": config["m18d"]["benchmark_dependency_contract"]["exclude_ranking_list"],
        "smoke_and_verification_requirements_if_authorized": [
            "Unit tests for every clean component objective, gradient, comparable-pair semantics, training-only preprocessing and deterministic row order.",
            "Exact reproduction checks for anchor components (accepted K02 XGB AFT, K03 component B/C) before new candidate scoring.",
            "Validation mutation isolation, no-validation-in-preprocessing, no-post-Day99 features, no masked code mappings, no runtime installation, empty dependency contract.",
            "Checkpoint checksum and resume verification; no benchmark result may be reported until all 15 folds complete.",
        ],
        "limitations": [
            "Proposal only; no component of this benchmark has been implemented or executed in M18D.",
            "No claim that notebook-inspired interactions will improve performance; prior related campaigns were negative.",
            "No clinical-trial performance estimate is possible from local registry data.",
        ],
    }
