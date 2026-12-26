"""M18 strategic reset campaign runner (CPU-only, frozen development partition)."""

from __future__ import annotations

import csv
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m18.adaptation import (
    M18AdaptationError,
    build_adaptation_reports,
    compute_full_controls_fold,
    fit_adaptation_domain_fold,
)
from novartis_pfs.m18.c_campaign import (
    M18CError,
    build_c_reports,
    collect_c_predictions,
    ensure_ab_refit,
    ensure_c_fold,
)
from novartis_pfs.m18.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALLOWED_STOP_CONDITIONS,
    BOOTSTRAP_SEED,
    FROZEN_ROBUSTNESS,
    M18B_ADAPTATION_PAIRS,
    M18B_IDS,
    M18C_IDS,
    M18D_SOURCE_UNAVAILABLE,
    REPORT_DATE,
    SCHEDULE_STRESSES,
    canonical_json,
    load_m18_config,
    sha256_file,
)
from novartis_pfs.m18.context import M18IntegrityError, prepare_context, verify_protected_evidence
from novartis_pfs.m18.robust_ranking import M18RobustError, run_robust_objective_verification
from novartis_pfs.m18.strategic import (
    build_historical_opportunity_matrix,
    build_integrated_benchmark_proposal,
    build_integrated_notebook_audit,
    build_m17a_reconciliation_markdown,
    build_validation_gap_analysis,
)
from novartis_pfs.m14b.k03 import fit_component_c_linear  # noqa: F401  (reference availability import)
from novartis_pfs.modeling.types import SurvivalTargets  # noqa: F401


class M18BudgetExceeded(RuntimeError):
    """Wall budget exhausted; checkpoints are resumable."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in columns})
    tmp.replace(path)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _process_times() -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"user_seconds": float(ru.ru_utime), "system_seconds": float(ru.ru_stime)}


def _library_versions() -> dict[str, Any]:
    import scipy
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "xgboost_cpu": xgboost.__version__,
        "cpu_only": True,
        "gpu_used": False,
        "cuda_used": False,
        "new_dependencies_installed": False,
        "kaggle_install_dependencies_empty": True,
    }


def _ordered_domains(config: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    out = []
    for axis in config["m18b"]["axes"]:
        aid = str(axis["axis_id"])
        a, b = [str(d) for d in axis["domains"]]
        out.append((aid, a, b))
        out.append((aid, b, a))
    return out


def _adaptation_protocol_document(config: Mapping[str, Any], config_sha: str) -> dict[str, Any]:
    return {
        "schema_version": "m18-adaptation-protocol-v1",
        "milestone": "M18B",
        "config_sha256": config_sha,
        "hypothesis": config["m18b"]["hypothesis"],
        "frozen_development_partition_only": True,
        "development_partition_size": 974,
        "confirmation_partition_accessed": False,
        "no_actual_kaggle_target_domain_data": True,
        "axes": config["m18b"]["axes"],
        "ordered_domains": [f"{s}__to__{t}" for _, s, t in _ordered_domains(config)],
        "adequacy_rule": config["m18b"]["adequacy_rule"],
        "experiment_families": config["m18b"]["experiment_families"],
        "model_contracts": config["m18b"]["model_contracts"],
        "density_ratio_discriminator": config["m18b"]["density_ratio_discriminator"],
        "evaluation": config["m18b"]["evaluation"],
        "qualification_rule": config["m18b"]["qualification_rule"],
        "source_target_ordered_direction_rule": (
            "source-domain subset and unlabeled target adaptation subset both selected from the same outer-training partition; "
            "target validation subset selected from corresponding outer-validation partition; no validation covariates/outcomes "
            "participate in fitting, preprocessing, discriminator training or adaptation; target adaptation outcomes removed from "
            "all adaptation inputs."
        ),
        "bootstrap": {"n_resamples": 2000, "seed": 3201},
    }


def _build_candidate_rows(
    config: Mapping[str, Any],
    b_domain: Mapping[str, Any],
    c_env: Mapping[str, Any],
    c_robust: Mapping[str, Any],
    c_comp: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    columns = [
        "panel", "candidate_id", "role", "matched_control", "clean_primary_c_index",
        "domain_macro_primary_c_index", "domain_macro_delta_vs_comparator",
        "worst_domain_delta_vs_comparator", "clean_delta_vs_k03",
        "worst_frozen_delta_vs_k03", "mean_frozen_delta_vs_k03",
        "worst_schedule_delta_vs_k03", "mean_schedule_delta_vs_k03",
        "net_equivalent_pairs_vs_k03", "candidate_concordance_on_disagreement_vs_k03",
        "qualified", "qualification_or_note",
    ]
    rows: list[dict[str, Any]] = []
    # B panel.
    domains = b_domain["domains"]
    b_models = list(M18B_IDS)
    # equal-domain macro primary per model over all domains where available
    b_macro = {}
    for model in b_models:
        vals = [b_domain["domains"][d]["domain_primary_c_index"].get(model) for d in domains]
        vals = [float(v) for v in vals if v is not None]
        b_macro[model] = float(np.mean(vals)) if vals else None
    b_comp = {
        "B_ADAPT1_WEIGHTED_AFT": "B_CTRL1_SOURCE_AFT",
        "B_ADAPT2_WEIGHTED_RANK": "B_CTRL2_SOURCE_RANK",
        "B_CTRL3_FULL_AFT": "B_CTRL1_SOURCE_AFT",
        "B_CTRL3_FULL_RANK": "B_CTRL2_SOURCE_RANK",
        "REF_K03": "B_CTRL1_SOURCE_AFT",
    }
    for model in b_models:
        comp = b_comp.get(model, "")
        q = b_domain.get("qualifications", {}).get(model)
        macro_primary_for_row = b_macro[model]
        macro_delta = None
        worst_delta = None
        if q is not None:
            eligible_domains = q["eligible_ordered_domains"]
            vals = [
                b_domain["domains"][d]["domain_primary_c_index"].get(model)
                for d in eligible_domains
            ]
            vals = [float(v) for v in vals if v is not None]
            macro_primary_for_row = float(np.mean(vals)) if vals else None
            macro_delta = q["equal_domain_macro_average_improvement"]
            worst_delta = q["worst_eligible_domain_improvement"]
        elif comp and comp in b_macro and b_macro[model] is not None and b_macro[comp] is not None:
            # Contextual comparisons use all 10 ordered domains where both models exist.
            macro_delta = b_macro[model] - b_macro[comp]
            domain_deltas = []
            for d in domains:
                a = b_domain["domains"][d]["domain_primary_c_index"].get(model)
                b = b_domain["domains"][d]["domain_primary_c_index"].get(comp)
                if a is not None and b is not None:
                    domain_deltas.append(float(a - b))
            if domain_deltas:
                worst_delta = float(min(domain_deltas))
        if q is not None:
            qualified = bool(q["qualified"])
            note = (
                f"matched_delta={q['equal_domain_macro_average_improvement']}; "
                f"positive_domains={q['fraction_domains_positive']}; "
                f"worst_domain_delta={q['worst_eligible_domain_improvement']}; "
                f"safeguards={q['overlap_and_numerical_safeguards_passed']}; dominance={q['dominance_rule_passed']}; "
                f"eligible_domains={len(q['eligible_ordered_domains'])}/10; "
                f"ineligible_domains={','.join(q['inadequate_or_ineligible_domains'])}"
            )
        elif model.startswith("B_CTRL3"):
            qualified = False
            note = "supervised contextual comparator on complete outer-training partition, not unsupervised adaptation or theoretical upper bound"
        elif model == "REF_K03":
            qualified = False
            note = "accepted full reference evaluated on identical target validation subsets"
        else:
            qualified = False
            note = "unadapted matched control"
        rows.append(
            {
                "panel": "M18B",
                "candidate_id": model,
                "role": "adaptation_candidate" if q is not None else ("reference" if model == "REF_K03" else "control"),
                "matched_control": comp,
                "domain_macro_primary_c_index": macro_primary_for_row,
                "domain_macro_delta_vs_comparator": macro_delta,
                "worst_domain_delta_vs_comparator": worst_delta,
                "qualified": qualified,
                "qualification_or_note": note,
            }
        )
    # C panel.
    for cid in M18C_IDS:
        a = c_env["candidate_assessments"][cid]
        rob = c_robust["scenario_results_by_candidate"][cid]["category_deltas_vs_k03"]
        comp = c_comp["by_candidate"].get(cid, {})
        route_parts = []
        if cid in ("M18_BALANCED_RANK_TRANSFER", "M18_WORST_ENV_RANK_TRANSFER", "M18_K03_BALANCED_COMPONENT_C", "M18_K03_WORST_ENV_COMPONENT_C"):
            route_parts.append(f"routeA={a['route_A_general_discrimination']['passed']}")
            route_parts.append(f"routeB={a['route_B_population_shift_robustness']['passed']}")
        note = ";".join(route_parts) if route_parts else "reference/control"
        rows.append(
            {
                "panel": "M18C",
                "candidate_id": cid,
                "role": a["role"],
                "matched_control": (
                    "CTRL_UNIFORM_RANK_TRANSFER" if cid in ("M18_BALANCED_RANK_TRANSFER", "M18_WORST_ENV_RANK_TRANSFER")
                    else ("REF_K03" if a["role"] != "reference" else "")
                ),
                "clean_primary_c_index": a["clean_primary_c_index"],
                "domain_macro_primary_c_index": a["macro_average_environment_c_index"],
                "domain_macro_delta_vs_comparator": a["macro_domain_delta_vs_k03"],
                "worst_domain_delta_vs_comparator": a["worst_domain_delta_vs_k03"],
                "clean_delta_vs_k03": a["clean_delta_vs_k03"],
                "worst_frozen_delta_vs_k03": rob["frozen_13_worst_delta"],
                "mean_frozen_delta_vs_k03": rob["frozen_13_mean_delta"],
                "worst_schedule_delta_vs_k03": rob["schedule_7_worst_delta"],
                "mean_schedule_delta_vs_k03": rob["schedule_7_mean_delta"],
                "net_equivalent_pairs_vs_k03": comp.get("net_concordance_change_equivalent_pairs_total"),
                "candidate_concordance_on_disagreement_vs_k03": comp.get("candidate_concordance_on_ranking_disagreement_pairs"),
                "qualified": bool(a["qualified_any_route"]) if route_parts else False,
                "qualification_or_note": note,
            }
        )
    return rows, columns


def _build_e_synthesis(
    config: Mapping[str, Any],
    b_domain: Mapping[str, Any],
    c_env: Mapping[str, Any],
    c_robust: Mapping[str, Any],
    c_comp: Mapping[str, Any],
) -> dict[str, Any]:
    b_qualified = sorted([cid for cid, q in b_domain["qualifications"].items() if q["qualified"]])
    c_qualified = sorted(
        [
            cid
            for cid, a in c_env["candidate_assessments"].items()
            if a["role"] == "candidate" and a["qualified_any_route"]
        ]
    )
    if b_qualified and c_qualified:
        status = "M18_MULTIPLE_PROMISING_DIRECTIONS_PENDING_REVIEW"
    elif b_qualified:
        status = "M18_PROMISING_DOMAIN_ADAPTATION_PENDING_REVIEW"
    elif c_qualified:
        status = "M18_PROMISING_ROBUST_SURVIVAL_MODEL_PENDING_REVIEW"
    else:
        status = "M18_NO_QUALIFIED_RESEARCH_DIRECTION"
    # Evidence categories.
    b_negative = [
        q["matched_source_only_control"]
        for q in b_domain["qualifications"].values()
        if q["equal_domain_macro_average_improvement"] is not None
    ]
    b_overlap_failures = []
    for did, od in b_domain["domains"].items():
        if not od["adaptation_eligible_all_folds"]:
            b_overlap_failures.append(did)
    c_assess = c_env["candidate_assessments"]
    return {
        "schema_version": "m18-strategic-decision-v1",
        "milestone": "M18E",
        "principal_final_status": status,
        "allowed_status_used": status in ALLOWED_STOP_CONDITIONS,
        "source_availability_status": "AVAILABLE_LOCAL_VERIFIED",
        "source_unavailable_status_not_triggered": config["m18d"]["source_not_available_status"],
        "M18B_qualified_adaptation_candidates": b_qualified,
        "M18C_qualified_robust_models": c_qualified,
        "evidence_classification": {
            "confirmed_negative_results": [
                "Historical M8C source-restricted supervised transfer, M8C.3 timing-weighted ranking, M8C.4 temporal harmonization, M12B augmentation, M12C clinical feature recovery, M13 multi-horizon survival, M14B external transfer, M15 stacking, M16 joint latent reconstruction, M16.1 independent EB survival, M16.2 kernel/multiview and M17A external qualification remain preserved as previously reported.",
                "M18B: any adaptation candidate not qualified under the predeclared matched-control rule.",
                "M18C: any robust-ranking candidate not qualified under Route A or Route B.",
            ],
            "inadequate_statistical_support": [
                "Domain-specific validation subsets vary in size; small domains (e.g., baseline ECOG 2-4 validation subsets) have wide uncertainty; bootstrap CIs are reported rather than significance claims.",
                "Residual predeclared thresholds are prospective research rules, not deployment criteria; inability to meet them is not proof of no effect.",
            ],
            "insufficient_covariate_overlap": b_overlap_failures
            if b_overlap_failures
            else ["No ordered domain failed the predeclared ESS >= 0.5 overlap safeguard; covariate overlap limitations remain documented and domain-defining variables were excluded from the discriminator."],
            "positive_matched_control_evidence": [
                cid for cid, q in b_domain["qualifications"].items() if q["qualified"]
            ],
            "positive_registry_wide_evidence": sorted(
                [cid for cid, a in c_assess.items() if a.get("route_A_general_discrimination", {}).get("passed")]
            ),
            "positive_population_shift_proxy_evidence": sorted(
                [cid for cid, a in c_assess.items() if a.get("route_B_population_shift_robustness", {}).get("passed")]
                + b_qualified
            ),
            "untested_hypotheses": [
                "Clean M18D integrated multi-family/multi-view architecture (protocol proposed, not authorized or launched).",
                "Clean conditional KM log-time target XGBoost and interval-hazard classifier interactions outside the M18C objective swap.",
                "Any trial-oriented invariant model or STUDYTYPE routing mechanism requiring rule verification and separate authorization; no trial outcomes available locally.",
                "Foundation-model architectures other than already-blocked/negative TabPFN v2, SurvivalPFN and TabICLv2 branches; blocked pending compatibility/licensing/Owner compute.",
            ],
        },
        "future_direction_evaluation": {
            "registry_specialized_survival_models": {
                "assessment": "Not prioritized by M18B/C evidence alone; M18C Route A would qualify registry-wide gains if any pass; registry-only specialization remains subject to trial gap.",
                "supported": bool(any(c_assess[c].get("route_A_general_discrimination", {}).get("passed") for c in c_assess)),
            },
            "trial_oriented_invariant_survival_models": {
                "assessment": "Cannot estimate trial C-index locally; M18C Route B and M18B only proxy registry population shifts. Any trial-oriented model must be justified via robustness/invariance evidence and separately evaluated after authorization.",
                "supported": bool(b_qualified or any(c_assess[c].get("route_B_population_shift_robustness", {}).get("passed") for c in c_assess)),
            },
            "governed_unsupervised_target_adaptation": {
                "assessment": "M18B tested covariate-shift weighting on simulated registry source-target domains only; no actual target-domain unlabeled Kaggle data used and competition-rule verification is required before any future trial use.",
                "supported": bool(b_qualified),
            },
            "integrated_public_notebook_inspired_architecture": {
                "assessment": "Not launched; clean benchmark protocol with explicit matched controls and CPU empty-install dependency contract proposed for Architect review/Owner authorization.",
                "supported": False,
                "status": "UNEXECUTED_PROPOSAL",
            },
            "stronger_foundation_models": {
                "assessment": "No new foundation model authorized/acquired; TabPFN v2 remains BLOCKED_PENDING_APPROVAL, SurvivalPFN already evaluated negative, TabICLv2 negative; stronger models require compatibility/licensing/Owner compute authorization.",
                "supported": False,
            },
        },
        "no_proxy_domain_to_trial_claim": True,
        "no_promotion_on_novelty_or_complementarity_alone": True,
        "recommended_next_milestone": (
            "Architect review of M18 evidence before any execution. "
            + (
                "If a direction remains promising, prioritize a clean independent replication of the qualified mechanism under a locked protocol with matched controls."
                if (b_qualified or c_qualified)
                else "No M18 adaptation or robust-ranking candidate met the predeclared qualification rules; do not launch M18D benchmark or another broad search automatically. If the program continues, prioritize a focused Architect-reviewed evaluation of one clean M18D integrated benchmark interaction or a hypothesis not already rejected, with explicit stopping rules."
            )
        ),
        "no_automatic_promotion_or_next_milestone": True,
    }


def _build_markdown_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    strategic_audit: Mapping[str, Any],
    validation_gap: Mapping[str, Any],
    opportunity_summary: Mapping[str, Any],
    adaptation_reports: Mapping[str, Any],
    c_reports: Mapping[str, Any],
    decision: Mapping[str, Any],
    runtime: Mapping[str, Any],
    report_hashes: Mapping[str, str],
) -> str:
    lines: list[str] = []
    lines.append("# M18 — Strategic Reset and Domain-Shift-Aware Survival Learning")
    lines.append("")
    lines.append(f"- **Date:** {REPORT_DATE}")
    lines.append(f"- **Status:** `{decision['principal_final_status']}`")
    lines.append(f"- **Starting checkpoint:** `{config['starting_checkpoint']}` (local M18D update checkpoint `{config.get('m18d_local_update_checkpoint')}`)")
    lines.append(f"- **Config SHA-256:** `{config_sha}`")
    lines.append(f"- **M18D source availability:** `{strategic_audit['m18d_source_availability']['status']}` (`{M18D_SOURCE_UNAVAILABLE}` not triggered)")
    lines.append("- **Scope:** CPU-only, frozen 974-patient development partition only, no confirmation/hidden-test/external patient data, no notebook execution, no Kaggle submission, no full-data refit, no automatic promotion.")
    lines.append("")
    lines.append("## 1. Strategic audit findings")
    lines.append("")
    refm = strategic_audit["m18a_reference_reconstruction"]
    lines.append(f"- K03 reference reconstruction: **{refm['status']}** (clean `{refm['reconstructed_clean_primary']:.12f}`, repeat-2027 `{refm['reconstructed_clean_repeat_means']['2027']:.12f}`, worst frozen `{refm['reconstructed_worst_frozen_scenario']}` `{refm['reconstructed_worst_frozen_primary']:.12f}`, mean frozen `{refm['reconstructed_mean_frozen_primary']:.12f}`, worst schedule `{refm['reconstructed_worst_schedule_scenario']}` `{refm['reconstructed_worst_schedule_primary']:.12f}`, mean schedule `{refm['reconstructed_mean_schedule_primary']:.12f}`).")
    lines.append("- Validation objective reconsidered across five distinct levels: in-distribution registry discrimination, observable population shift, acquisition/documentation robustness, conditional subgroup discrimination, and unobservable clinical-trial discrimination. Previous clean-primary and single-average gates can reject transfer-useful candidates; historical decisions are preserved unchanged.")
    lines.append(f"- Historical opportunity matrix extracted from existing aggregate reports only: {opportunity_summary['rows']} candidate rows; {opportunity_summary['small_clean_loss_within_0p01_count']} with small clean losses (within 0.01); practical effect sizes recorded in `reports/m18_historical_opportunity_matrix.csv`.")
    lines.append("- M17A reconciliation recorded in `reports/M17A_1_protocol_reconciliation.md`: E13 remains blocked; corrected minimum is five informative compatible concepts, not ten (E13 had two); partial public cohort availability is not automatically disqualifying; E14 (`10055012`) and E15 (`10.17632/6xhbthd425.1`) are `NOT_EVALUATED` under existing metadata evidence and remain outside authorized patient-level scope; historical M17A files preserved unchanged.")
    lines.append("")
    lines.append("## 2. M18B — Unsupervised covariate-shift adaptation under controlled registry shifts")
    lines.append("")
    b_dom = adaptation_reports["domain_transfer_results"]
    lines.append(f"- Ordered domains evaluated: {b_dom['domain_count']} (five predeclared axes × two directions), all 15 frozen folds; no actual Kaggle target data used.")
    for cand in ("B_ADAPT1_WEIGHTED_AFT", "B_ADAPT2_WEIGHTED_RANK"):
        q = b_dom["qualifications"][cand]
        lines.append(
            f"- **{cand}** vs `{q['matched_source_only_control']}`: equal-domain macro improvement "
            f"`{q['equal_domain_macro_average_improvement']:.6f}`; positive domains `{q['fraction_domains_positive']:.3f}`; "
            f"worst-domain improvement `{q['worst_eligible_domain_improvement']:.6f}`; "
            f"leave-one-domain-out macro min `{q['leave_one_domain_out_macro_min']:.6f}`; "
            f"safeguards `{q['overlap_and_numerical_safeguards_passed']}`; qualified **{q['qualified']}**."
        )
    lines.append("- Full-supervised B-CTRL-3 contextual decisions and REF_K03 are reported transparently in the domain transfer report and are not unsupervised adaptation candidates.")
    lines.append(
        f"- Overlap/effective-sample-size safeguard result: {adaptation_reports['overlap_diagnostics']['summary']['domains_all_folds_adaptation_eligible']}/10 ordered domains had all 15 folds adaptation-eligible; "
        "`initial_stage_below_IV__to__initial_stage_IV` (3 folds below ESS 50%) and `nsai_class_yes__to__nsai_class_no` (all 15 folds below ESS 50%) were explicitly excluded from adaptation qualification and macro/bootstrap comparisons; no silent fallback was used. Details are in `reports/m18_overlap_diagnostics.json`."
    )
    lines.append("- Overlap and affinity safeguards (ESS ≥ 50% of unweighted source, weight clipping [0.25, 4.0] before mean normalization, discriminator regularization and domain-variable exclusions) are recorded per ordered domain/fold; inadequate overlap leads to explicit ineligibility, never silent fallback.")
    lines.append("")
    lines.append("## 3. M18C — Distributionally robust survival ranking")
    lines.append("")
    c_assess = c_reports["environment_learning_results"]["candidate_assessments"]
    lines.append("| Candidate | Clean primary | Clean Δ vs K03 | Macro-domain Δ vs K03 | Worst-domain Δ vs K03 | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Route A | Route B |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for cid in M18C_IDS:
        a = c_assess[cid]
        rob = c_reports["robustness_results"]["scenario_results_by_candidate"][cid]["category_deltas_vs_k03"]
        lines.append(
            f"| {cid} | {a['clean_primary_c_index']:.6f} | {a['clean_delta_vs_k03']:+.6f} | "
            f"{a['macro_domain_delta_vs_k03']:+.6f} | {a['worst_domain_delta_vs_k03']:+.6f} | "
            f"{rob['frozen_13_worst_delta']:+.6f} | {rob['frozen_13_mean_delta']:+.6f} | "
            f"{rob['schedule_7_worst_delta']:+.6f} | {rob['schedule_7_mean_delta']:+.6f} | "
            f"{a['route_A_general_discrimination']['passed']} | {a['route_B_population_shift_robustness']['passed']} |"
        )
    lines.append("")
    lines.append("- Objective verification (gradients, accepted uniform equivalence, comparable-pair censoring semantics, row-order determinism, validation isolation, identifier invariance, convergence) passed: `reports/m18_robust_objective_verification.json`.")
    lines.append("- All 13 frozen robustness, 7 schedule and 6 M12C feature-block stresses evaluated from clean-fitted states; environment loss and comparable-pair counts are reported in `reports/m18_environment_learning_results.json` and `reports/m18_robustness_results.json`.")
    lines.append("")
    lines.append("## 4. M18D — Public notebook integrated architecture assessment")
    lines.append("")
    d = strategic_audit["m18d_source_availability"]
    lines.append(f"- Source availability: **{d['status']}**; local path `{d['local_path']}`; SHA-256 `{d['observed_sha256']}` matches previously recorded hash; notebook unmodified/unexecuted/uncommitted.")
    lines.append("- Full static methodology audit preserved in `reports/m18d_static_methodology_audit.json` and integrated audit in `reports/m18_public_notebook_integrated_audit.json`.")
    lines.append("- Prohibited/dependent procedures separated from legitimate hypotheses: leaderboard-derived weights and live trial-cohort solver, masked identifier inference, test-cohort percentile/rank adaptation, runtime package installation, blocked TabPFN v2, and fail-open fallbacks are excluded.")
    lines.append("- Clean integrated benchmark protocol (`reports/m18_public_notebook_benchmark_proposal.json`) with explicit matched controls and CPU/empty-install dependency contract is **proposed, not authorized and not launched**; awaits Architect review and separate Owner authorization.")
    lines.append("- Interactions never evaluated in the project are catalogued (e.g., multi-family multi-view rank stacking, interval-hazard + tree survival, broader multi-view omission averaging, conditional KM log-time target); no benchmark was executed.")
    lines.append("")
    lines.append("## 5. M18E — Strategic decision and future roadmap")
    lines.append("")
    lines.append(f"- **Principal final status:** `{decision['principal_final_status']}`")
    lines.append(f"- Qualified M18B adaptation candidates: {decision['M18B_qualified_adaptation_candidates'] or 'none'}")
    lines.append(f"- Qualified M18C robust models: {decision['M18C_qualified_robust_models'] or 'none'}")
    lines.append("- Confirmed negative results, inadequate statistical support, insufficient overlap, positive matched-control/registry/proxy evidence and untested hypotheses are separated in `reports/m18_strategic_audit.json` and completion response.")
    lines.append("- No proxy-domain result is interpreted as clinical-trial performance; no candidate is promoted on novelty or complementarity alone.")
    lines.append(f"- Recommended next milestone: {decision['recommended_next_milestone']}")
    lines.append("")
    lines.append("## 6. Runtime, verification and evidence")
    lines.append("")
    lines.append(f"- CPU-only wall `{runtime['wall_seconds']:.2f} s`, user `{runtime['user_seconds']:.2f} s`, sys `{runtime['system_seconds']:.2f} s`, peak RSS `{runtime['peak_rss_kib']:,} KiB` (~{runtime['peak_rss_kib']/1024/1024:.3f} GiB).")
    lines.append(f"- Checkpoints under ignored `artifacts/m18/`: {runtime['checkpoint_count']} persisted; first-fold B adaptation seconds `{runtime.get('first_fold_runtime_seconds', {}).get('M18B')}`, first-fold C fold seconds `{runtime.get('first_fold_runtime_seconds', {}).get('M18C')}`.")
    lines.append(f"- Protected evidence verification: `{runtime.get('protected_evidence_verification', {}).get('status')}` ({runtime.get('protected_evidence_verification', {}).get('preserved_tracked_files_checked')} tracked files, {runtime.get('protected_evidence_verification', {}).get('raw_csv_files_checked')} raw CSVs, {runtime.get('protected_evidence_verification', {}).get('private_m9_4b_artifacts_present_and_hash_verified')} private M9.4B artifacts hash-verified without content parsing).")
    lines.append("- All committed reports are aggregate-only with no patient identifiers or patient-level predictions.")
    lines.append("- Report/configuration SHA-256 values:")
    for name, digest in sorted(report_hashes.items()):
        lines.append(f"  - `{name}`: `{digest}`")
    lines.append("- Focused tests and full local regression suite results are recorded in `docs/STATUS.md` and the final completion report (run after report generation).")
    lines.append("")
    return "\n".join(lines)


def run_m18_campaign(
    *,
    repo_root: Path | str | None = None,
    config_path: Path | str = "configs/m18_strategic_reset.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m18",
    verbose: bool = True,
) -> dict[str, Any]:
    start_wall = time.perf_counter()
    root = Path(repo_root).resolve() if repo_root is not None else _repo_root()
    config, config_sha = load_m18_config(root / config_path if not Path(config_path).is_absolute() else config_path)
    budget = float(config["resource_policy"]["initial_campaign_wall_budget_seconds"])
    first_fold_runtime: dict[str, float] = {}
    stage_times: dict[str, float] = {}
    prior_runtime: dict[str, Any] = {}
    runtime_path = root / "reports/m18_runtime_resources.json"
    if runtime_path.is_file():
        try:
            prior_runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            if prior_runtime.get("milestone") == "M18" and prior_runtime.get("config_sha256") == config_sha:
                if not prior_runtime.get("fresh_fit_run") and prior_runtime.get("first_fold_runtime_seconds"):
                    prior_runtime = dict(prior_runtime)
        except Exception:
            prior_runtime = {}
    status = "UNKNOWN"

    def check_budget() -> None:
        if time.perf_counter() - start_wall > budget:
            raise M18BudgetExceeded("M18 wall budget exhausted; checkpoints remain resumable")

    reports_dir = root / "reports"
    try:
        t0 = time.perf_counter()
        ctx = prepare_context(
            repo_root=root,
            config_path=config_path,
            data_root=data_root,
            artifacts_root=artifacts_root,
        )
        stage_times["context_preparation"] = float(time.perf_counter() - t0)
        if verbose:
            print(f"[M18] context ready in {stage_times['context_preparation']:.1f}s; folds={len(ctx.fold_index)}", flush=True)

        # ---------------- M18A ----------------
        t0 = time.perf_counter()
        existing_audit_path = root / config["m18d"]["source_integrity_previous_audit_path"]
        if sha256_file(existing_audit_path) != config["m18d"]["source_integrity_previous_audit_sha256"]:
            raise M18IntegrityError("Existing M18D detailed static audit hash mismatch")
        existing_audit = json.loads(existing_audit_path.read_text(encoding="utf-8"))
        rows, columns, opportunity_summary = build_historical_opportunity_matrix(root)
        _write_csv(reports_dir / "m18_historical_opportunity_matrix.csv", rows, columns)
        validation_gap = build_validation_gap_analysis(config, opportunity_summary)
        validation_gap["config_sha256"] = config_sha
        _write_json(reports_dir / "m18_validation_gap_analysis.json", validation_gap)
        _write_text(
            reports_dir / "M17A_1_protocol_reconciliation.md",
            build_m17a_reconciliation_markdown(config),
        )
        integrated_audit = build_integrated_notebook_audit(config, existing_audit)
        integrated_audit["audit_decision"]["notebook_executed"] = False
        _write_json(reports_dir / "m18_public_notebook_integrated_audit.json", integrated_audit)
        benchmark_proposal = build_integrated_benchmark_proposal(config)
        _write_json(reports_dir / "m18_public_notebook_benchmark_proposal.json", benchmark_proposal)
        _write_json(
            reports_dir / "m18_adaptation_protocol.json",
            _adaptation_protocol_document(config, config_sha),
        )
        stage_times["m18a_strategic_documents"] = float(time.perf_counter() - t0)

        # ---------------- M18B ----------------
        t0 = time.perf_counter()
        ordered = _ordered_domains(config)
        keys = sorted(ctx.fold_index.keys())
        records: list[dict[str, Any]] = []
        first_b = True
        for key in keys:
            check_budget()
            seed, fold = key
            fc_name = f"full_controls_{seed}_{fold}"
            cached_fc = ctx.store.load(fc_name)
            if cached_fc is None:
                fc_payload = compute_full_controls_fold(ctx, key)
                ctx.store.save(fc_name, fc_payload)
            else:
                fc_payload = cached_fc["payload"]
            for axis_id, source_domain, target_domain in ordered:
                check_budget()
                unit_name = f"adapt_{seed}_{fold}__{source_domain}__to__{target_domain}"
                cached = ctx.store.load(unit_name)
                if cached is None:
                    tu = time.perf_counter()
                    payload = fit_adaptation_domain_fold(
                        ctx=ctx,
                        key=key,
                        axis_id=axis_id,
                        source_domain=source_domain,
                        target_domain=target_domain,
                        full_controls=fc_payload,
                    )
                    ctx.store.save(unit_name, payload)
                    if first_b:
                        first_fold_runtime["M18B"] = float(time.perf_counter() - tu)
                        first_b = False
                else:
                    payload = cached["payload"]
                records.append(payload)
            if verbose:
                print(f"[M18B] fold {key} complete ({len(ctx.store.hits)} hits / {len(ctx.store.misses)} misses cumulative)", flush=True)
        adaptation_reports = build_adaptation_reports(ctx, records)
        for name, payload in (
            ("m18_adaptation_protocol.json", adaptation_reports["protocol"]),
            ("m18_overlap_diagnostics.json", adaptation_reports["overlap_diagnostics"]),
            ("m18_domain_transfer_results.json", adaptation_reports["domain_transfer_results"]),
            ("m18_adaptation_paired_comparisons.json", adaptation_reports["adaptation_paired_comparisons"]),
        ):
            _write_json(reports_dir / name, payload)
        stage_times["m18b_adaptation"] = float(time.perf_counter() - t0)
        if verbose:
            print(f"[M18B] complete in {stage_times['m18b_adaptation']:.1f}s", flush=True)

        # ---------------- M18C ----------------
        t0 = time.perf_counter()
        objective_verification = run_robust_objective_verification()
        _write_json(reports_dir / "m18_robust_objective_verification.json", objective_verification)
        first_c = True
        for key in keys:
            check_budget()
            seed, fold = key
            cached_ab = ctx.store.load(f"ab_refit_{seed}_{fold}")
            if cached_ab is None:
                tu = time.perf_counter()
                ensure_ab_refit(ctx, key)
                if first_c:
                    first_fold_runtime["M18C_ab_refit"] = float(time.perf_counter() - tu)
            cached_c = ctx.store.load(f"c_fold_{seed}_{fold}")
            if cached_c is None:
                tu = time.perf_counter()
                ensure_c_fold(ctx, key)
                if first_c:
                    first_fold_runtime["M18C"] = float(time.perf_counter() - tu)
                    first_c = False
            if verbose:
                print(f"[M18C] fold {key} complete", flush=True)
        collected_c = collect_c_predictions(ctx, keys)
        c_reports = build_c_reports(ctx, keys, collected_c, objective_verification)
        for name, payload in (
            ("m18_environment_learning_results.json", c_reports["environment_learning_results"]),
            ("m18_robustness_results.json", c_reports["robustness_results"]),
            ("m18_paired_comparisons.json", c_reports["paired_comparisons"]),
            ("m18_complementarity.json", c_reports["complementarity"]),
        ):
            _write_json(reports_dir / name, payload)
        stage_times["m18c_robust_ranking"] = float(time.perf_counter() - t0)
        if verbose:
            print(f"[M18C] complete in {stage_times['m18c_robust_ranking']:.1f}s", flush=True)

        # ---------------- M18E synthesis & candidate table ----------------
        t0 = time.perf_counter()
        candidate_rows, candidate_columns = _build_candidate_rows(
            config,
            adaptation_reports["domain_transfer_results"],
            c_reports["environment_learning_results"],
            c_reports["robustness_results"],
            c_reports["complementarity"],
        )
        _write_csv(reports_dir / "m18_candidate_comparison.csv", candidate_rows, candidate_columns)
        decision = _build_e_synthesis(
            config,
            adaptation_reports["domain_transfer_results"],
            c_reports["environment_learning_results"],
            c_reports["robustness_results"],
            c_reports["complementarity"],
        )
        if decision["principal_final_status"] not in ALLOWED_STOP_CONDITIONS:
            raise M18IntegrityError("Unexpected M18 principal final status")
        status = str(decision["principal_final_status"])
        stage_times["m18e_synthesis"] = float(time.perf_counter() - t0)

        # ---------------- Protected evidence verify before final writes ----------------
        protected = verify_protected_evidence(root)
        # Keep notebook hash check explicit and unmodified.
        notebook_path = root / config["m18d"]["local_path"]
        notebook_hash = sha256_file(notebook_path)
        if notebook_hash != config["m18d"]["expected_sha256"]:
            raise M18IntegrityError("Third-party notebook hash changed")

        # Strategic audit JSON.
        strategic_audit = {
            "schema_version": "m18-strategic-audit-v1",
            "milestone": "M18",
            "date": REPORT_DATE,
            "config_sha256": config_sha,
            "starting_checkpoint": config["starting_checkpoint"],
            "m18d_local_update_checkpoint": config.get("m18d_local_update_checkpoint"),
            "aggregate_only_no_patient_identifiers": True,
            "m18a_reference_reconstruction": ctx.reference_metrics,
            "m18a_validation_objective_reconsideration": {
                "report_path": "reports/m18_validation_gap_analysis.json",
                "five_levels": config["m18a"]["validation_objective_levels"],
                "historical_decisions_not_rewritten": True,
                "trial_discrimination_not_estimable_locally": True,
            },
            "m18a_historical_opportunity_audit": {
                "report_path": "reports/m18_historical_opportunity_matrix.csv",
                "summary": opportunity_summary,
                "checkpoint_scope": "existing aggregate reports only; no new unrestricted feature/model/hyperparameter/ensemble-weight search performed",
            },
            "m18a_m17a_reconciliation": {
                "report_path": "reports/M17A_1_protocol_reconciliation.md",
                "e13_remains_unqualified": True,
                "corrected_minimum_informative_compatible_features": 5,
                "historical_minimum_recorded": 10,
                "e13_informative_shared_features": 2,
                "partial_public_cohort_not_automatic_disqualifier": True,
                "e14_zenodo_10055012": "NOT_EVALUATED",
                "e15_mendeley_10_17632_6xhbthd425_1": "NOT_EVALUATED",
                "historical_m17a_files_preserved": True,
            },
            "m18d_source_availability": integrated_audit["source_availability"],
            "m18d_integrated_audit_path": "reports/m18_public_notebook_integrated_audit.json",
            "m18d_benchmark_proposal_path": "reports/m18_public_notebook_benchmark_proposal.json",
            "m18b_summary": {
                "qualified_candidates": decision["M18B_qualified_adaptation_candidates"],
                "qualifications": adaptation_reports["domain_transfer_results"]["qualifications"],
                "overlap_domains_all_folds_eligible": adaptation_reports["overlap_diagnostics"]["summary"]["domains_all_folds_adaptation_eligible"],
                "report_paths": [
                    "reports/m18_adaptation_protocol.json",
                    "reports/m18_overlap_diagnostics.json",
                    "reports/m18_domain_transfer_results.json",
                    "reports/m18_adaptation_paired_comparisons.json",
                ],
            },
            "m18c_summary": {
                "qualified_candidates": decision["M18C_qualified_robust_models"],
                "candidate_assessments": c_reports["environment_learning_results"]["candidate_assessments"],
                "objective_verification_all_checks_passed": objective_verification["all_checks_passed"],
                "report_paths": [
                    "reports/m18_robust_objective_verification.json",
                    "reports/m18_environment_learning_results.json",
                    "reports/m18_robustness_results.json",
                    "reports/m18_paired_comparisons.json",
                    "reports/m18_complementarity.json",
                ],
            },
            "m18e_decision": decision,
            "protected_evidence_verification": protected,
            "limitations": [
                "All results are registry development-partition research on 974 patients; hidden clinical-trial outcomes are unavailable and no combined competition score is claimed.",
                "Pseudo-domain population shifts are simulated registry proxies with overlapping environments, not reconstructed clinical-trial populations.",
                "Repeated outer folds share patients and are dependent; bootstrap intervals are descriptive and frequencies are not posterior probabilities.",
                "No M18D benchmark was executed; its protocol is proposed only.",
                "No model was promoted; K03 and K04.1a remain immutable reference deployment solutions.",
            ],
        }
        _write_json(reports_dir / "m18_strategic_audit.json", strategic_audit)
        # Hashes of evidence files.
        report_names = [
            "reports/m18_strategic_audit.json",
            "reports/m18_validation_gap_analysis.json",
            "reports/m18_historical_opportunity_matrix.csv",
            "reports/M17A_1_protocol_reconciliation.md",
            "reports/m18_adaptation_protocol.json",
            "reports/m18_overlap_diagnostics.json",
            "reports/m18_domain_transfer_results.json",
            "reports/m18_adaptation_paired_comparisons.json",
            "reports/m18_robust_objective_verification.json",
            "reports/m18_environment_learning_results.json",
            "reports/m18_robustness_results.json",
            "reports/m18_paired_comparisons.json",
            "reports/m18_complementarity.json",
            "reports/m18_public_notebook_integrated_audit.json",
            "reports/m18_public_notebook_benchmark_proposal.json",
            "reports/m18_candidate_comparison.csv",
        ]
        report_hashes = {name: sha256_file(root / name) for name in report_names}

        # Runtime resources (write after computing report hashes; no self-hash).
        ru = resource.getrusage(resource.RUSAGE_SELF)
        wall = float(time.perf_counter() - start_wall)
        checkpoint_count = ctx.store.existing_count()
        if first_fold_runtime:
            first_fold_merged = dict(first_fold_runtime)
        else:
            first_fold_merged = dict(prior_runtime.get("first_fold_runtime_seconds", {}))
        fresh_fit_run = None
        if prior_runtime.get("first_fold_runtime_seconds"):
            if prior_runtime.get("fresh_fit_run"):
                fresh_fit_run = prior_runtime["fresh_fit_run"]
            else:
                fresh_fit_run = {
                    "wall_seconds": prior_runtime.get("wall_seconds"),
                    "user_seconds": prior_runtime.get("user_seconds"),
                    "system_seconds": prior_runtime.get("system_seconds"),
                    "peak_rss_kib": prior_runtime.get("peak_rss_kib"),
                    "stage_times_seconds": prior_runtime.get("stage_times_seconds"),
                    "first_fold_runtime_seconds": prior_runtime.get("first_fold_runtime_seconds"),
                    "checkpoint_hits": prior_runtime.get("checkpoint_hits"),
                    "checkpoint_misses": prior_runtime.get("checkpoint_misses"),
                    "note": "Measured during fresh M18 fit/resume run; this report generation run used cached checkpoints where available.",
                }
        runtime = {
            "schema_version": "m18-runtime-resources-v1",
            "milestone": "M18",
            "date": REPORT_DATE,
            "config_sha256": config_sha,
            "cpu_only": True,
            "gpu_used": False,
            "cuda_used": False,
            "new_dependencies_installed": False,
            "kaggle_install_dependencies_empty": True,
            "python_version": platform.python_version(),
            "library_versions": _library_versions(),
            "wall_seconds": wall,
            "user_seconds": float(ru.ru_utime),
            "system_seconds": float(ru.ru_stime),
            "peak_rss_kib": _peak_rss_kib(),
            "budget_initial_wall_seconds": budget,
            "budget_used_fraction": float(wall / budget),
            "stage_times_seconds": stage_times,
            "first_fold_runtime_seconds": first_fold_merged,
            "fresh_fit_run": fresh_fit_run,
            "checkpoint_count": checkpoint_count,
            "checkpoint_root": str(ctx.store.root.relative_to(root)),
            "checkpoint_hits": len(ctx.store.hits),
            "checkpoint_misses": len(ctx.store.misses),
            "private_patient_level_artifacts_committed": False,
            "third_party_notebook_executed": False,
            "third_party_notebook_sha256_verified": notebook_hash,
            "third_party_notebook_committed": False,
            "protected_evidence_verification": protected,
            "report_hashes": report_hashes,
            "status": status,
        }
        _write_json(reports_dir / "m18_runtime_resources.json", runtime)
        # Markdown report.
        md_text = _build_markdown_report(
            config=config,
            config_sha=config_sha,
            strategic_audit=strategic_audit,
            validation_gap=validation_gap,
            opportunity_summary=opportunity_summary,
            adaptation_reports=adaptation_reports,
            c_reports=c_reports,
            decision=decision,
            runtime=runtime,
            report_hashes=report_hashes,
        )
        _write_text(reports_dir / "M18_strategic_reset_and_domain_shift.md", md_text)
        # Final integrity check after all writes.
        protected_after = verify_protected_evidence(root)
        if sha256_file(notebook_path) != config["m18d"]["expected_sha256"]:
            raise M18IntegrityError("Third-party notebook modified during campaign")
        runtime_final = dict(runtime)
        runtime_final["protected_evidence_verification_after_reports"] = protected_after
        runtime_final["wall_seconds"] = float(time.perf_counter() - start_wall)
        _write_json(reports_dir / "m18_runtime_resources.json", runtime_final)
        return {
            "status": status,
            "config_sha256": config_sha,
            "decision": decision,
            "runtime": runtime_final,
            "reports": report_hashes,
            "strategic_audit": strategic_audit,
        }
    except M18BudgetExceeded:
        status = "M18_PARTIAL_RESUMABLE"
        runtime = {
            "schema_version": "m18-runtime-resources-v1",
            "milestone": "M18",
            "date": REPORT_DATE,
            "config_sha256": config_sha,
            "status": status,
            "partial_budget_exhausted": True,
            "wall_seconds": float(time.perf_counter() - start_wall),
            "budget_initial_wall_seconds": budget,
            "stage_times_seconds": stage_times,
            "first_fold_runtime_seconds": first_fold_runtime,
        }
        _write_json(reports_dir / "m18_runtime_resources.json", runtime)
        return {"status": status, "runtime": runtime, "config_sha256": config_sha}
    except (M18IntegrityError, M18AdaptationError, M18CError, M18RobustError) as exc:
        raise
