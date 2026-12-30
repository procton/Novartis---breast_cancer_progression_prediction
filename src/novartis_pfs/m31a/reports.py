"""Deterministic report builders for M31A."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Mapping

from .config import (
    EXPECTED_NOTEBOOKS,
    M31A_DATE,
    M31A_IMPLEMENTATION_VERSION,
    M31A_MILESTONE,
    M31A_STATUS,
    MISSING_PRIMARY_ALT,
    PRIMARY_NOTEBOOK,
)
from .curated import BRANCHES, BRANCH_COLUMNS, PRIMARY
from .curated_arch import (
    ARCHITECTURES,
    FINDINGS,
    FOUNDATION_MODELS,
    M31B_PROTOCOL,
    OPPORTUNITIES,
    RUBRIC_BASIS,
    RUBRIC_SCORES,
    compute_rubric_rankings,
)
from .curated_coverage import COVERAGE_CLASSES, COVERAGE_COLUMNS, COVERAGE_ROWS
from .curated_features import FEATURE_COLUMNS, FEATURE_ROWS
from .curated_restrictions import RESTRICTION_COLUMNS, RESTRICTIONS


def identity(body: Mapping[str, Any], config_sha: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    out = {
        "schema_version": schema,
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "starting_checkpoint": "3c847e34620f2717f53495d53960a1abe10899f5",
        "config_file_sha256": config_sha,
        "implementation_version": M31A_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }
    out.update(dict(body))
    out.update({
        "schema_version": schema,
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "config_file_sha256": config_sha,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    })
    return out


def _csv_text(columns: list[str], rows: list[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row.get(c, "") for c in columns})
    return buf.getvalue()


def build_computational_graph(notebook_inventory: Mapping[str, Any]) -> dict[str, Any]:
    active_primary = [b for b in BRANCHES if b["notebook"] == PRIMARY and b["active_execution_path"]]
    nodes = []
    edges = []
    nodes.extend([
        {"node_id": "RAW_TRAIN_TEST", "stage": "raw_inputs", "label": "Competition train/test CSVs + 8 supplemental tables", "active": True},
        {"node_id": "TEMPORAL_FEATURE_TABLES", "stage": "feature_extraction", "label": "Public feature tables (wide, probit, trio, domain_pair, recency, landmark, physiology, reduced)", "active": True},
        {"node_id": "SEVEN_RANKER_BLEND", "stage": "intermediate_ensemble", "label": "StudyEnsemble seven-ranker blended ranking", "active": True},
        {"node_id": "PFT_FREE_TIME", "stage": "prediction_branch", "label": "ProgressionFreeTime RMST12 ranking", "active": True},
        {"node_id": "K_W_P_RANKINGS", "stage": "intermediate_ranking", "label": "Kernel K, Wide W, TabPFN P rankings", "active": True},
        {"node_id": "RESOLVED_V15", "stage": "intermediate_ensemble", "label": "RESOLVED public-board stack v15", "active": True},
        {"node_id": "TRIAL_LIVE_SOLVER", "stage": "study_specific_branch", "label": "Trial live weight solver / fixed core / checks", "active": True},
        {"node_id": "FINAL_DAY99_ADJUSTMENT", "stage": "final_ranking", "label": "day99_final capped registry shift / trial median agreement", "active": True},
        {"node_id": "SUBMISSION", "stage": "submission", "label": "USUBJID,prediction submission.csv", "active": True},
    ])
    for b in active_primary:
        if b["branch_id"] in ("L074_FIGURE_PUBLIC_EXPERIMENT", "L074_RANK_NORMALIZATION"):
            continue
        nodes.append({
            "node_id": b["branch_id"], "stage": "prediction_branch",
            "label": b["branch_name"], "cell_or_region": b["cell_or_region"],
            "study_applicability": b["study_applicability"],
            "aggregation_weight": b["aggregation_weight"],
            "external_asset_requirements": b["external_asset_requirements"],
            "active": True,
        })
    edges.extend([
        {"from": "RAW_TRAIN_TEST", "to": "TEMPORAL_FEATURE_TABLES", "label": "read + Day<=99 feature construction"},
        {"from": "TEMPORAL_FEATURE_TABLES", "to": "SEVEN_RANKER_BLEND", "label": "six component feature views"},
        {"from": "TEMPORAL_FEATURE_TABLES", "to": "PFT_FREE_TIME", "label": "landmark_table + physiology_table (study-specific)"},
    ])
    for b in active_primary:
        bid = b["branch_id"]
        if bid in ("L074_CORE_CLINICAL_PANEL", "L074_CORE_COX_TRIO", "L074_CORE_DAY100", "L074_CORE_PROBIT", "L074_CORE_CLINICAL_PAIRS", "L074_CORE_STUDY_MODEL"):
            edges.append({"from": "TEMPORAL_FEATURE_TABLES", "to": bid, "label": "component features"})
            edges.append({"from": bid, "to": "SEVEN_RANKER_BLEND", "label": "rank01 component -> SHARES"})
        elif bid in ("L074_SHARES_SEVEN_BLEND", "L074_PROBIT_MEMBERS"):
            continue
        elif bid in ("L074_KERNEL_K_BLOCK", "L074_WIDE_W_BLOCK", "L074_P_TABPFN_BLOCK"):
            edges.append({"from": "TEMPORAL_FEATURE_TABLES", "to": bid, "label": "DOM/V1/WIDE table"})
            edges.append({"from": bid, "to": "K_W_P_RANKINGS", "label": "rank01 weighted block"})
        elif bid in ("L074_STACK_WEIGHTS_V15", "L074_STACK_CORE_WEIGHTS", "L074_TRIAL_V17", "L074_TRIAL_CHECKS", "L074_FINAL_ADJUSTMENT"):
            continue
    edges.extend([
        {"from": "SEVEN_RANKER_BLEND", "to": "RESOLVED_V15", "label": "ranking vote blend"},
        {"from": "PFT_FREE_TIME", "to": "RESOLVED_V15", "label": "Free time ranking"},
        {"from": "K_W_P_RANKINGS", "to": "RESOLVED_V15", "label": "K/W/P rankings"},
        {"from": "RESOLVED_V15", "to": "TRIAL_LIVE_SOLVER", "label": "fixed core -> trial live solver / checks; registry unchanged"},
        {"from": "TRIAL_LIVE_SOLVER", "to": "FINAL_DAY99_ADJUSTMENT", "label": "G stage + v17 + Free time"},
        {"from": "FINAL_DAY99_ADJUSTMENT", "to": "SUBMISSION", "label": "rank01 within study"},
    ])
    intermediate_ensembles = [
        {
            "ensemble_id": "SEVEN_RANKER_BLEND", "inputs": ["Clinical panel", "Cox trio", "Day 100", "Probit", "Interval hazard", "Clinical pairs", "Study model"],
            "weights_registry": [0.39, 0.20, 0.19, 0.10, 0.05, 0.03, 0.04],
            "weights_trial": [0.42, 0.21, 0.21, 0.08, 0.04, 0.02, 0.02],
            "transformation": "rank01 component scores then weighted sum then rank01",
            "effective_linear_coefficients_valid": True,
            "linear_space": "within-study rank01 component space; not raw model outputs",
            "nonlinearity_note": "Each component is independently rank01/within-batch transformed before this linear sum; raw-output linear coefficients not unique.",
        },
        {
            "ensemble_id": "PROBIT_ENSEMBLE", "inputs": ["kernel", "kernel far pairs", "splines", "elastic net", "Ridge Cox", "CatBoost failure time"],
            "weights": [0.26, 0.16, 0.10, 0.08, 0.10, 0.30],
            "transformation": "probit(within-batch rank) per bagged/full member then weighted sum then rank01",
            "effective_linear_coefficients_valid": True,
            "linear_space": "probit normal-score space of members; nonlinear rank/probit before stacking",
            "nonlinearity_note": "No single raw-prediction linear coefficient; bag/half-weight probit composition is nonlinear.",
        },
        {
            "ensemble_id": "K_BLOCK", "inputs": ["poly2 Cox", "poly2 pair", "poly3", "RBF", "additive pair", "CatBoost AFT"],
            "weights": [0.20, 0.20, 0.10, 0.15, 0.15, 0.20],
            "transformation": "member rank01 then weighted sum then rank01",
            "effective_linear_coefficients_valid": True, "linear_space": "rank01 member space",
            "nonlinearity_note": "Kernel matrices and rank transforms are nonlinear in raw predictions.",
        },
        {
            "ensemble_id": "W_BLOCK", "inputs": ["Ridge Cox", "XGBoost Cox", "ExtraTrees martingale", "linear kernel", "CatBoost AFT"],
            "weights": [0.20, 0.20, 0.15, 0.20, 0.25],
            "transformation": "member rank01 then weighted sum then rank01",
            "effective_linear_coefficients_valid": True, "linear_space": "rank01 member space",
            "nonlinearity_note": "Rank/martingale transforms nonlinear in raw outcomes.",
        },
        {
            "ensemble_id": "P_BLOCK", "inputs": ["PFN martingale clinical", "PFN martingale patient/prior", "PFN rank DOM", "PFN logt DOM", "PFNC horizon classifier"],
            "weights": {"per_seed": [0.25, 0.25, 0.17, 0.165], "pfn_seed_weight": 0.5, "pfn_seeds": [0, 1], "classifier": 0.165},
            "transformation": "mean member rank01 across PFN seeds then weighted sum then rank01",
            "effective_linear_coefficients_valid": True, "linear_space": "rank01 member space",
            "nonlinearity_note": "PFN target transforms and within-batch rank are nonlinear; fallback missing P reallocates to K outside P ensemble.",
        },
        {
            "ensemble_id": "RESOLVED_V15", "inputs": ["blend", "F", "V1", "Y", "K", "P", "Free time", "C", "W", "M", "V1LP"],
            "weights_registry": {"blend": 1.535, "F": 0.223, "V1": -0.600, "Y": 0.181, "K": -0.383, "P": -0.157, "Free time": 0.202},
            "weights_trial": {"blend": 1.144, "C": 0.732, "V1": -0.137, "K": -0.523, "W": -0.230, "P": -0.310, "Free time": 0.323},
            "transformation": "scores_of(rank) normal scores then linear combination then rank01",
            "effective_linear_coefficients_valid": True,
            "linear_space": "normal-score space of rankings; effective influence on final ranks depends on nonlinear downstream checks/final cap",
            "nonlinearity_note": "Weights are public-board-derived and not science-identified; nominal coefficients do not equal feature/model importance.",
        },
        {
            "ensemble_id": "CORE_WEIGHTS_STACK", "inputs": ["blend", "F", "V1", "M", "Y", "K", "P", "C", "W", "V1LP"],
            "weights_registry": {"blend": 1.665, "F": 0.106, "V1": -0.588, "M": 1.008, "Y": -0.304, "K": -0.631, "P": -0.256},
            "weights_trial": {"blend": 2.297, "C": 1.622, "F": -0.605, "V1": 0.849, "Y": -0.177, "M": -1.805, "K": 0.232, "W": -0.222, "P": -0.134, "V1LP": -1.056},
            "transformation": "probit normal scores linear combination then rank01; trial subsequent live solver replaces/updates",
            "effective_linear_coefficients_valid": True,
            "linear_space": "normal-score ranking space before trial live solver/G/final",
            "nonlinearity_note": "Negative public-board coefficients; trial live solver and checks are nonlinear/data-dependent.",
        },
        {
            "ensemble_id": "G_STEP_AND_FINAL", "inputs": ["core/checks ranking", "Free time", "v17 (trial agreement)"],
            "weights": "G_STEP public weights per study; final shift caps 0.12*(±0.75) registry and 0.22*(±0.50) trial median agreement",
            "transformation": "normal-score additive G step, then capped/median shift, then rank01",
            "effective_linear_coefficients_valid": False,
            "linear_space": "no single effective linear coefficient due clipping/median/branching and subsequent rank01",
            "nonlinearity_note": "Capped and trial median-agreement operations make local derivative input/state-dependent; avoid single linear attribution.",
        },
    ]
    return {
        "schema_version": "m31a-computational-graph-v1",
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_reference_notebook": PRIMARY_NOTEBOOK,
        "source_coverage": {
            "available_notebooks": list(EXPECTED_NOTEBOOKS),
            "missing_expected_notebook": MISSING_PRIMARY_ALT,
        },
        "trace": [
            "Raw competition inputs -> table loading (thread pool) -> Day<=99 temporal/feature extraction (wide/probit/trio/domain_pair/recency/landmark/physiology/reduced)",
            "Target construction -> 7-rank blend, ProbitEnsemble, interval hazard, Cox trio, SurvivalPFN Day100, kernel K/W/P blocks, ProgressionFreeTime RMST12",
            "Within-study rank01/probit normalization -> published study-specific stacks (SHARES, WEIGHTS/RESOLVED, CORE_WEIGHTS) -> trial live solver/checks -> G_STEP -> day99_final capped registry or trial median agreement -> rank01 per study -> submission.csv",
        ],
        "nodes": nodes,
        "edges": edges,
        "intermediate_ensembles": intermediate_ensembles,
        "nominal_vs_effective_weight_warnings": [
            "Public weights are optimized/fitted using public leaderboard feedback and negative coefficients; they are not scientifically interpretable coefficients.",
            "Normalization/fallback/downstream rank transforms mean nominal component weights are not direct contribution shares; probe missing TabPFN reallocates P weight to K in recipe73 only.",
            "Trial live solver updates weights from test trial row vote correlations; effective coefficients vary across hidden cohorts and cannot be fixed constants.",
            "Do not estimate predictive contribution from model weights alone; use controlled ablations/matched controls.",
        ],
        "fallback_behavior": {
            "LB0.74_TabPFN_missing": "fit_blocks drops P block with warning, but study_predictions raises RuntimeError if P absent -> final submission requires P/TabPFN.",
            "recipe73_TabPFN_missing": "P block dropped; stack/solved adds P weight to K; SurvivalPFN missing warns and shifts share; still completes.",
            "second_opinion_backup": "Baseline Ridge Cox always fitted/exported as backup; progressive overrides by PublicBlend/OldRankings; final warnings if reduced model used.",
            "SurvivalPFN_missing_LB074": "No try/except around StudyEnsemble SurvivalPFN fit/predict in active path; missing asset fails loudly.",
        },
        "active_vs_dead_code": {
            "LB0.74_dead_or_unreachable": ["h081_* test-row student functions (cell 32)", "prior_records student (cell 33)", "stack fallback (unreachable for both known studies because solved uses RESOLVED)", "cell 0 diagnostic figure only"],
            "LB0.74_active_entrypoint": "StackedBlend.fit -> prepare -> study_predictions -> save_submission (cells 38-40)",
            "second_opinion_active_entrypoint": "Cox backup -> PublicBlend/OldRankings -> WEIGHTS/l26/registry_adjust -> export (cells 35-39)",
            "recipe73_active_entrypoint": "public_recipe73.answer(train,tabs,test,test_tabs) (cell 3)",
        },
        "study_specific_behavior": {
            "optimization_metric": "Official score 0.5*C_trial + 0.5*C_registry; studies scored separately never pooled",
            "public_study_branches": "Registry and trial differ in feature tables (PFT trial landmark vs registry +physiology), seven-rank SHARES, Cox trio mix, Day100 path (registry annual vs trial SurvivalPFN), WEIGHTS/RESOLVED/CORE/G_STEP coefficients, trial live solver/checks, final adjustment formula",
        },
    }


def build_architecture_diagrams(graph: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# M31A — Architecture Diagrams and Computational Graph (Mermaid)\n")
    L.append("All diagrams are derived from static notebook parsing without executing or importing third-party code. Node labels are summaries; exact branch metadata is in `reports/m31a_computational_graph.json` and `reports/m31a_prediction_branch_inventory.csv`.\n")
    L.append("## 1. Primary reference — LB 0.74 no-test-row-fits (goodpjw2008 edition)\n")
    L.append("```mermaid")
    L.append("flowchart TD")
    L.append("  RAW[Raw competition train/test + 8 supplemental tables] --> FEAT[Day<=99 feature tables: wide/probit/trio/domain_pair/recency/landmark/physiology/reduced]")
    L.append("  FEAT --> SEVEN[Seven-ranker study blend SHARES]")
    L.append("  FEAT --> K[Kernel K block]")
    L.append("  FEAT --> W[Wide W block]")
    L.append("  FEAT --> P[TabPFN v2 P block]")
    L.append("  FEAT --> PFT[ProgressionFreeTime RMST12]")
    L.append("  FEAT --> PROBIT[Probit ensemble 6 members]")
    L.append("  FEAT --> HAZ[Interval hazard bagged CatBoost]")
    L.append("  FEAT --> TRIO[Cox trio CatBoost/line/classifiers]")
    L.append("  FEAT --> CLIN[Clinical panel + clinical pairs + study model]")
    L.append("  PFT --> V15[RESOLVED public-weight stack v15]")
    L.append("  SEVEN --> V15")
    L.append("  K --> V15")
    L.append("  W --> V15")
    L.append("  P --> V15")
    L.append("  V15 --> TRIAL[Trial: live weight solver + checks / Registry: fixed core]")
    L.append("  TRIAL --> G[G_STEP public normal-score adjustment]")
    L.append("  PFT --> FINAL[day99_final capped registry shift / trial median agreement]")
    L.append("  G --> FINAL")
    L.append("  FINAL --> SUB[rank01 within each study -> submission.csv]")
    L.append("  P -->|missing fallback recipe73 only| K")
    L.append("  SEVEN --> PROBIT")
    L.append("  PROBIT --> SEVEN")
    L.append("  TRIO --> SEVEN")
    L.append("  HAZ --> SEVEN")
    L.append("  CLIN --> SEVEN")
    L.append("  K --> SEVEN")
    L.append("  W --> SEVEN")
    L.append("  P --> SEVEN")
    L.append("```\n")
    L.append("**Active vs dead code:** active path is cells 38–40 (`StackedBlend.fit`, `prepare`, `study_predictions`, `save_submission`). `h081_*` test-row student functions, `prior_records` student and `stack` fallback are dead/unreachable in LB0.74; cell 0 figure is diagnostic only. Public `no-test-row-fits` refers only to the two removed test-row students; other transductive ranks/public-board weights remain active.\n")
    L.append("## 2. Recipe73 (embedded public_recipe73 module)\n")
    L.append("```mermaid")
    L.append("flowchart LR")
    L.append("  R0[Recipe73 cell3 answer] --> R1[load train/test tables]")
    L.append("  R1 --> R2[StackedBlend.fit: seven rankers + PFT + K/W/P blocks]")
    L.append("  R2 --> R3[rankings per study]")
    L.append("  R3 --> R4[solved: RESOLVED public weights]")
    L.append("  R4 --> R5[submission.csv]")
    L.append("  R2 -. missing TabPFN .-> R6[drop P; add P weight to K]")
    L.append("  R2 -. missing SurvivalPFN .-> R7[warn/shift trial share]")
    L.append("```\n")
    L.append("## 3. Second opinion beyond 0.73 (experimental trial consensus)\n")
    L.append("```mermaid")
    L.append("flowchart TD")
    L.append("  S0[Backup Ridge Cox 0.25] --> S1[export backup prediction]")
    L.append("  S1 --> S2[PublicBlend seven-model fit]")
    L.append("  S2 --> S3[OldRankings: M/K/W/P/F/C/Y/V1LP etc]")
    L.append("  S3 --> S4[fixed WEIGHTS mix]")
    L.append("  S4 --> S5[Trial: 85/15 correlation live solver]")
    L.append("  S4 --> S6[Registry: registry_adjust pull 0.08]")
    L.append("  S5 --> S7[export final submission]")
    L.append("  S6 --> S7")
    L.append("  S0 -. exception/fallback .-> S7")
    L.append("```\n")
    L.append("## 4. Feature-to-branch lineage (primary reference)\n")
    L.append("```mermaid")
    L.append("flowchart LR")
    L.append("  B[Main baseline / prior tables] --> WIDE[Wide trajectory features]")
    L.append("  V[VS/ECG/ECOG/QS1/QS2] --> WIDE")
    L.append("  P[PriorMED/RAD/SUR] --> WIDE")
    L.append("  P --> P3[P3-safe accepted transfer in K05/K06]")
    L.append("  WIDE --> PROBIT[PROBIT_COLUMNS ~140]")
    L.append("  WIDE --> TRIO[trio core/full/compact/tree/raw]")
    L.append("  WIDE --> DOM[domain_pair_table + reduced]")
    L.append("  WIDE --> LAND[landmark_table + physiology_table]")
    L.append("  LAND --> PFT[PFT RMST12 trial/registry]")
    L.append("  LAND --> SPFN[SurvivalPFN trial Day100]")
    L.append("  B --> M30F3[M30 safe F3 48 cols]")
    L.append("  V --> M30F3")
    L.append("  P --> M30F3")
    L.append("  WIDE --> K06[K06 neutral/transfer/burden features]")
    L.append("```\n")
    return "\n".join(L).rstrip() + "\n"


def build_feature_matrix_csv() -> str:
    return _csv_text(FEATURE_COLUMNS, FEATURE_ROWS)


def build_restriction_review_csv() -> str:
    return _csv_text(RESTRICTION_COLUMNS, RESTRICTIONS)


def build_historical_coverage_csv() -> str:
    allowed = set(COVERAGE_CLASSES)
    for row in COVERAGE_ROWS:
        assert row["coverage_classification"] in allowed, row["coverage_classification"]
    return _csv_text(COVERAGE_COLUMNS, COVERAGE_ROWS)


def build_branch_inventory_csv() -> str:
    return _csv_text(BRANCH_COLUMNS, BRANCHES)


def build_foundation_assessment() -> dict[str, Any]:
    return dict(FOUNDATION_MODELS)


def build_study_mathematics_markdown(diag: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# M31A — Study-Specific Architecture Mathematics and Synthetic Diagnostics\n")
    L.append("**Scope:** mathematical analysis and synthetic-data verification only. No real-patient training, hidden-test inference or production routing was performed. The local project has registry outcomes only; trial C-index cannot be computed locally.\n")
    L.append("## 1. Official metric structure\n")
    L.append("- Official score is `0.5 * C_trial + 0.5 * C_registry`, where each study is scored separately by Harrell's C-index using `PROGRESSDAY`, `-prediction`, `PROGRESS`. Studies are never pooled. The equal 50/50 weighting makes trial ranking quality as important as registry even though labeled registry data are 1,146 vs zero labeled trial outcomes locally.")
    L.append("- Within a study, Harrell's C-index depends only on pairwise ordering of predictions among comparable pairs (ties contribute 0.5). Therefore any fixed strictly increasing transformation of final predictions within that study preserves C-index exactly. Cross-study score comparability is irrelevant to the metric: no requirement exists for registry and trial predictions to share a calibrated scale or range, as long as each study's final ordering is meaningful.")
    L.append("- Ranking transformations are not harmless when applied to individual component scores *before* a weighted ensemble: rank normalization is nonlinear and depends on the cohort distribution, so changing which patients are in the batch can change component relative scales and thus the ensemble ordering.")
    L.append("")
    L.append("## 2. Synthetic diagnostic results\n")
    inv = diag["metric_invariance_to_within_study_monotone_transform"]
    L.append("### 2.1 Invariance to fixed monotone within-study transformation\n")
    L.append("| Transform | Study A C | Study B C | Max |Δ| vs identity |")
    L.append("|---|---:|---:|---:|")
    for name, v in inv.items():
        if name == "risk_sign_reversal_negative_control":
            continue
        L.append(f"| `{name}` | {v['study_a_c']:.12f} | {v['study_b_c']:.12f} | {v['max_abs_diff']:.3e} |")
    neg = inv["risk_sign_reversal_negative_control"]
    L.append(f"- Negative control (risk sign reversal): Study A `{neg['study_a_c']:.12f}` (Δ `{neg['delta_vs_identity_a']:+.12f}`), Study B `{neg['study_b_c']:.12f}` (Δ `{neg['delta_vs_identity_b']:+.12f}`); non-monotone sign reversal destroys ranking as expected.")
    sp = diag["separate_vs_pooled_models_synthetic"]
    L.append("\n### 2.2 Separate vs pooled inductive models (synthetic only)\n")
    L.append(f"- Synthetic n per study `{sp['synthetic_n_per_study']}`, alternating train/holdout split; pooled holdout mean C `{sp['pooled_holdout_mean_c']:.6f}`; separate inductive models holdout mean C `{sp['separate_holdout_mean_c']:.6f}`; synthetic true-coefficient oracle mean C `{sp['true_coefficients_only_synthetic_oracle_mean_c']:.6f}`.")
    L.append(f"- Study A pooled/separate `{sp['pooled_model_holdout_c']['study_a']:.6f}`/`{sp['separate_inductive_models_holdout_c']['study_a']:.6f}`; Study B pooled/separate `{sp['pooled_model_holdout_c']['study_b']:.6f}`/`{sp['separate_inductive_models_holdout_c']['study_b']:.6f}`.")
    L.append("- **Crucial limitation:** Study B has synthetic labels in this diagnostic; in the real project no trial outcomes exist. A trial-supervised separate branch cannot be fitted or validated locally. A legitimate trial branch must be fitted on registry labels using a predeclared portable feature/model configuration and evaluated only on registry stress proxies; it cannot be claimed empirically validated on trial.")
    br = diag["batch_rank_vs_post_ensemble_monotone"]
    L.append("\n### 2.3 Pre-ensemble batch rank vs post-ensemble fixed transform\n")
    L.append(f"- Subset size `{br['subset_size']}`; full-batch pre-ensemble rank-sum vs subset-recomputed rank-sum produced `{br['full_batch_pre_ensemble_pair_order_flips_on_subset']}` pair-order flips out of `{br['full_batch_pre_ensemble_pair_total']}` pairs on the same patients.")
    L.append(f"- Applying a fixed monotone `rank01` after final ensemble preserves subset pairwise ordering exactly: `{br['post_ensemble_monotone_transform_preserves_subset_pair_order']}`.")
    L.append(f"- Adding other hypothetical batch rows with synthetic outliers changed original-subset pair order in `{br['added_outlier_pair_order_flips_in_original_subset_after_pre_ensemble_batch_rank']}` pairs in this constructed example; the first subset test already demonstrates composition dependence.")
    qb = diag["query_batch_preprocessing_dependence"]
    L.append("\n### 2.4 Fitting preprocessing on hidden test rows\n")
    L.append(f"- Synthetic query-fit scaling: adding other batch rows changed existing query feature values by max abs `{qb['max_abs_change_in_existing_query_features_after_adding_other_batch_rows']:.6f}`. Conclusions are batch-dependent even without labels; this is transductive and prohibited for project inference.")
    L.append("\n## 3. Operations A–E distinguished\n")
    L.append("| Operation | Leakage/validity risk | Mathematical/scientific implication | Governance position |")
    L.append("|---|---|---|---|")
    for op in diag["operations_comparison"]:
        L.append(f"| {op['operation']} | {op['leakage_risk']} | {op['scientific_implication']} | {op['governance']} |")
    L.append("\n## 4. Conclusions\n")
    for c in diag["conclusions"]:
        L.append(f"- {c}")
    L.append("\n- **Practical design consequences:** (i) per-study post-hoc rank normalization of final predictions is metric-invariant and harmless if fixed and not tuned; (ii) the public notebooks' within-study rank/probit normalization of *components before ensembling* is not equivalent and depends on test cohort; (iii) study-specific branches are mathematically feasible but only legitimate as predeclared inductive models trained on available labels; (iv) no local estimate of trial C-index exists; public board feedback cannot be decomposed into study C-indices.")
    return "\n".join(L).rstrip() + "\n"


def build_adversarial_review_markdown() -> str:
    L: list[str] = []
    L.append("# M31A — Adversarial Review of Current K05/K06 Architecture\n")
    L.append("**Evidence base:** committed K05/K06 configs, M24B/M25R2/M27B/M28/M29/M29.1/M30 evidence, M31A public notebook audit and synthetic diagnostics. Classification labels distinguish verified implementation fact, mathematical consequence, empirical evidence, plausible hypothesis and unsupported speculation.\n")
    items = [
        ("1. Is the three-family architecture unnecessarily correlated or restrictive?",
         [("Verified implementation fact", "HIGH", "K06 is A0 XGBoost AFT on 26 neutral compact features + B2 XGBoost Cox on 34 compact/burden features + C7 projected pairwise Ridge on 141 P3 transfer features, equal thirds with training-reference ECDF A/B and raw C7; A0/B2 share compact features and tree family, C7 is different feature space/family."),
          ("Empirical evidence", "MEDIUM", "M29.1 T02 clean 0.653702 vs REF_K05_P3 0.652184 (+0.001518) and M30 reference reconstruction exact; M30 complementarity shows K06 distinct from RMST components but none qualified. Component correlations not exhaustively quantified for all K06 components; M30 Spearman of ensembles vs K06 0.98-0.99."),
          ("Plausible hypothesis", "MEDIUM", "Three-family design may be under-diversified relative to public LB0.74's 7+ block/multi-target ensemble and could benefit from continuous normalization/additional independent families; but adding more correlated weak families can also harm."),
          ("Mathematical consequence", "HIGH", "Equal-weight averaging reduces variance but cannot create diversity if component errors are strongly correlated; raw C7 scale is unnormalized and may dominate effective variance.")]),
        ("2. Does the equal-weight design limit diversification?",
         [("Verified implementation fact", "HIGH", "K06 N07 final = (step_ECDF_A + step_ECDF_B + c7_raw)/3; equal component weights are fixed, not learned."),
          ("Mathematical consequence", "HIGH", "Equal weights are not optimal for arbitrary covariance/scale; raw C7 unnormalized can have disproportionate effective influence relative to bounded ECDF outputs."),
          ("Empirical evidence", "MEDIUM", "M23/M29 compared normalization variants and accepted equal thirds; public uses multiple study-specific weights, mostly public-board fitted. No valid predeclared optimal-weight evidence exists under non-leaderboard constraints."),
          ("Plausible hypothesis", "MEDIUM", "Predeclared fixed weights or rank-normalized components can improve robustness without searching; equal weight is conservative and defensible, not obviously broken.")]),
        ("3. Does ECDF normalization destroy useful ranking information through stepwise ties?",
         [("Verified implementation fact", "HIGH", "K06 A/B use training-reference step ECDF midrank; final K06 prediction tie fraction in M30 15-fold tie stats is 0.0 because continuous raw C7 breaks final ties, but component-level A/B values are collapsed into steps."),
          ("Mathematical consequence", "HIGH", "Step ECDF maps distinct model scores within an interval to identical values, discarding within-step ranking resolution; subsequent averaging with C7 can lose A/B ordering information."),
          ("Empirical evidence", "MEDIUM", "M30 RMST12_PUBLIC_SAFE arithmetic step-ECDF aggregation 0.632498 vs probit 0.633745 (+0.001247) with zero ties for probit; M23 evaluated continuous/step references; small positive but below K06. M30 ENS_K06_RMST_PUBLIC 0.653024 (Δ K06 -0.000678) did not qualify."),
          ("Plausible hypothesis", "MEDIUM", "Continuous/midrank reference normalization could recover modest ranking resolution, but magnitude likely small (~0.001 or less) and must be tested as separate candidate.")]),
        ("4. Do fixed feature spaces prevent useful model specialization?",
         [("Verified implementation fact", "HIGH", "K06 fixes neutral 26 compact, 34 B2, 141 transfer + 15 categorical; public LB0.74 makes separate wide/probit/trio/domain_pair/recency/landmark/physiology tables per block."),
          ("Empirical evidence", "MEDIUM", "M30 F3 safe public features RMST standalone 0.6325-0.6337 below K06 0.6537, but component-level public physiology/trajectory/prior not tested in broad ensemble; M12C/M22 feature research produced mixed/negative routes."),
          ("Plausible hypothesis", "MEDIUM", "Feature/model specialization likely contributes in public solution; K06's fixed spaces may leave documented signals unused (especially treatment, physiology formulas, broad trajectory aggregates).")]),
        ("5. Is the same model for registry and trial patients an unjustified architectural assumption?",
         [("Verified implementation fact", "HIGH", "K05/K06 apply one unified inference pipeline to both studies; public LB0.74 branches feature tables, model mixes, weights and final formulas by documented STUDYTPE."),
          ("Mathematical consequence", "HIGH", "Official metric averages separate study C-indices; there is no requirement for one shared model or shared prediction scale, only within-study ranking per study."),
          ("Empirical evidence", "LOW", "No local trial outcomes exist; public LB0.74 publicly reports 0.74 but cannot be decomposed into trial/registry; same displayed 0.70 for K03-K06 suggests unified architecture plateau but public score is noisy/rounded and not local evidence."),
          ("Plausible hypothesis", "MEDIUM", "Study-specific routing could improve transportability by using portable features/regularization in trial while exploiting rich registry documentation; equally could overfit unverified trial assumptions.")]),
        ("6. Do treatment-feature exclusions improve portability or remove useful prognostic information?",
         [("Verified implementation fact", "HIGH", "K06 excludes THERAPY1-4, derived therapy_class_* count/family T and treatment-dependent projection lineage; public LB0.74 uses THERAPY extensively in wide/probit/trio/domain and baseline treatment indicators."),
          ("Empirical evidence", "MEDIUM", "M29.1 T02 treatment-neutral clean 0.653702 vs REF_K05_P3 0.652184 (+0.001518); T01 direct ablation 0.653717; no adjacent test of treatment-aware vs neutral within broader ensemble; M10 permutation found clinical baseline most important but did not isolate therapy."),
          ("Mathematical consequence", "HIGH", "If baseline therapy is prognostic and documented similarly, removing it loses valid signal; if trial treatment distribution/documentation differs, including it can hurt portability."),
          ("Plausible hypothesis", "MEDIUM", "Treatment-aware branch paired with neutral control is worth explicit test; K06 neutrality was small gain not proof treatment useless.")]),
        ("7. Does our validation framework favor registry-specific models disproportionately?",
         [("Verified implementation fact", "HIGH", "All local outcomes are registry STUDYTYPE=2; trial labels absent; public leaderboard is external context only; 15-fold CV and 45 stress states are registry proxies."),
          ("Mathematical consequence", "HIGH", "Registry CV can reward documentation-heavy features and cannot measure trial C-index; official combined metric weights trial 0.5."),
          ("Empirical evidence", "MEDIUM", "K03-K06 local registry differences did not visibly change public 0.70; public author reports registry holdout gains not transferring public; transfer proxies emphasize portability but are simulated registry transforms, not trial labels."),
          ("Plausible hypothesis", "HIGH", "Validation is inevitably registry-biased; study-specific architecture with portable trial branch can partially address without pretending validation; all M31B claims must remain registry/stress only.")]),
        ("8. Do current robustness gates systematically disadvantage alternative architectures?",
         [("Verified implementation fact", "HIGH", "Routes A/B/C use fixed thresholds: clean delta +0.002, positive repeats/folds, transfer mean 0, worst frozen -0.003, schedule -0.002; Route C requires 5% disagreement and positive net pairs; thresholds unchanged since M30 config."),
          ("Empirical evidence", "MEDIUM", "Many exploratory candidates failed routes with small positive deltas (e.g., M30 best ENS_K06_RMST_COMPACT -0.000609; M9.1 +0.001757; M9.3 +0.001955; M29 T02 +0.001518 passed Route A); strict gates rejected them. M28 matched controls made negative attribution explicit."),
          ("Plausible hypothesis", "MEDIUM", "Thresholds calibrated on historical exploration may be too strict for small but real gains and not aligned with separate trial metric; however loosening post-hoc would increase false promotion risk."),
          ("Mathematical consequence", "HIGH", "Fixed thresholds are decision rules, not significance tests; failure is not proof hypothesis false; passing small threshold with repeated folds still carries selection optimism.")]),
        ("9. Were historical negative results obtained with inappropriate matched controls?",
         [("Verified implementation fact", "HIGH", "M28 included matched controls; M15/M16.2 approximated public kernel recipes and closed them; M30 difference matrix marks M16.2 approximate public recipes INSUFFICIENT_EVIDENCE; M13/M9.1/M9.3 tested different targets/models."),
          ("Empirical evidence", "MEDIUM", "Some historical negative conclusions are valid for the exact tested configurations; but treating them as evidence against the complete public LB0.74 architecture is a false equivalence (e.g., single RMST model vs public 12-regressor study blend; CatBoost not tested; TabPFN never tested)."),
          ("Plausible hypothesis", "MEDIUM", "Exact public feature tables/interactions and multi-stage ensemble interactions were never reproduced safely; some hypotheses abandoned for engineering/dependency reasons rather than clean scientific falsification.")]),
        ("10. Does our inference design impose restrictions absent from legitimate competitive solutions?",
         [("Verified implementation fact", "HIGH", "Project forbids test-row fitting, within-test-batch pre-ensemble ranks, public-leaderboard-derived weights/tuning, external models without approval, study-specific routing; public LB0.74 uses test-batch ranks, live trial solver/public score priors, public-board-solved/negative weights, TabPFN/SurvivalPFN."),
          ("Mathematical consequence", "HIGH", "Fixed final monotone transforms preserve metric; batch-dependent component ranks and test-row fitting do not; public's score cannot be compared as if same constraints."),
          ("Empirical evidence", "MEDIUM", "Public notebook warns public/private disagreement and local registry gain did not transfer; project restrictions are not merely conservative engineering but central to legitimate generalizable inference; some restrictions (treatment exclusion, ECDF step) are more debatable."),
          ("Plausible hypothesis", "MEDIUM", "A legitimate safe architecture can still close some gap through study specialization, safer public features, normalization and multi-family diversity; public 0.74/0.86 should not be treated as target achievable legitimately.")]),
        ("11. Do public solutions exploit interactions between model families that isolated experiments failed to reproduce?",
         [("Verified implementation fact", "HIGH", "Public LB0.74 is a multi-stage ensemble: seven rankers, probit, kernel K/W/P, PFT, nested stacks, trial solver, final cap; individual component weights and interactions are nonlinear (rank normalization, capped median)."),
          ("Empirical evidence", "MEDIUM", "M30 tested only RMST12 plus 0.75/0.25 reference blends; M29 tested isolated treatment variants; M16.2 approximate kernels; no historically locked multi-stage public-equivalent safe ensemble."),
          ("Plausible hypothesis", "MEDIUM", "Ensemble interactions/diversity can produce gains not visible in isolated component tests; however public's largest score might still be driven by forbidden leaderboard weights/external pretrained models rather than legitimate interactions.")]),
        ("12. Does preserving K06 as the dominant ensemble component prevent meaningful diversity?",
         [("Verified implementation fact", "HIGH", "K06 is deployed baseline and reference; M30 fixed ENS_K06 rows use 0.25 new/0.75 K06; no new candidate allowed to omit K06 under current panel patterns except M30 standalone RMST12/ENS_K05 pairs still include reference or not? M30 standalone independent rows existed but weaker; future architecture C explicitly requires no K05/K06 component."),
          ("Mathematical consequence", "HIGH", "High-weight anchoring to K06 limits maximum achievable rank displacement; small gains can be masked if new component only modest and correlated."),
          ("Empirical evidence", "MEDIUM", "M30 ENS_K06_RMST_COMPONENT delta K06 -0.0006 despite RMST standalone 0.640; 0.25 weight kept close to K06 but did not improve. M9.1/M9.3 small blend weights also modest gains; no reliable evidence anchoring always necessary."),
          ("Plausible hypothesis", "HIGH", "A genuinely independent challenger (Architecture C) could reveal larger diversity/gain than anchored 0.25 blends; must be tested against K06 with matched controls.")]),
    ]
    for title, findings in items:
        L.append(f"## {title}\n")
        for kind, conf, text in findings:
            L.append(f"- **[{kind}; confidence {conf}]** {text}")
        L.append("")
    L.append("## Overall adversarial conclusion\n")
    L.append("- K05/K06 are internally coherent, reproducible, and have honest validation evidence, but they are not obviously optimal for the official separate-study metric. The largest verified architectural gap versus public LB0.74 is study-specific routing plus broad documented feature/model differentiation; the largest compliance gaps are public-board weights, transductive batch ranks/test-row steps, external pretrained dependencies, masked identity features, and benchmark-unavailable CatBoost.")
    L.append("- Several self-imposed restrictions are scientific design choices, not competition rules: treatment-feature neutrality, acquisition/visit-frequency/missingness exclusion, step ECDF only, no study-specific routing, no external models, and strict route thresholds. Some are justified by leakage/transportability; others should be reviewed explicitly rather than treated as permanent truths.")
    L.append("- No public leaderboard score attribution is claimed; no single change is estimated to yield a specific score gain.")
    return "\n".join(L).rstrip() + "\n"


def build_score_attribution_markdown(notebook_inventory: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# M31A — Competitive Score Attribution and Source Provenance Analysis\n")
    L.append("**Evidence scope:** static source inspection, existing aggregate project evidence and synthetic diagnostics only. No hidden-test inference, leaderboard probing, outcome reconstruction, patient linkage or external acquisition occurred. Public scores are author-reported for public notebooks and Owner-reported for internal submissions; none is independently verified by the Executor.\n")
    L.append("## 1. What the available public sources claim\n")
    L.append("- **LB0.74 (primary):** author reports public LB 0.74 for the no-test-row-fits edition and states Day 99 v19 *with* the two test-row steps also displayed 0.74. The figure text reports that adding chumajin's registry model improved a 300-patient holdout registry C-index from 0.637 to 0.665 but cost 0.01–0.02 on the public board (0.74→0.73→0.72), and warns public/private ordering may differ because public board is ~35% of test and much of v19 was tuned on public scores.")
    L.append("- **Recipe73:** author explicitly calls it a public-score-only test, not a final pick; states solved weights were fitted to public scores of earlier submissions and do worse on held-out patients; deployed uses RESOLVED public-score-derived weights.")
    L.append("- **Second opinion beyond 0.73:** describes an experimental 85/15 observed/reference correlation trial optimizer and registry pull with public-board score priors/order; says previous version scored 0.73; progressive fallback route can export backup Cox if advanced stages fail.")
    L.append("- **Missing LB 0.71 notebook:** not locally present; credited as registry study model source in other notebooks; its own architecture/weights cannot be audited. Do not confuse it with LB 0.74 edition.")
    L.append("")
    L.append("## 2. Attribution categories (source-supported vs unsupported)\n")
    L.append("| Source of score | Evidence from source/project | Attribution verdict |")
    L.append("|---|---|---|")
    L.append("| Predictive signal learned from training data (clinical/prior/visit features) | All models fit on 1,146 labeled registry patients; K05/K06 local registry CV shows real survival signal; public uses same competition data | **Verified legitimate signal** but exact public contribution not isolated |")
    L.append("| Model diversity / multi-family ensemble | Public uses 7-rank blend, probit, kernel K/W/P, PFT12, CatBoost/TabPFN/SurvivalPFN; M29/M30 show ensemble improvements over standalone components in some cases | **Supported architectural mechanism**, magnitude not attributable from weights alone |")
    L.append("| Feature diversity / broad public feature engineering | Public uses trajectories, physiology, QoL, prior response/reason/`pd`, toxicity sparse slots, interactions; some overlap with accepted M5/M12C/M29/M30 features; some P3/masked unsafe | **Supported source claim**; local evidence mixed and safe reconstruction incomplete |")
    L.append("| Study-specific architecture | Public explicitly branches features/model mixes/weights/final adjustment on documented study; official metric evaluates separate studies; local validation cannot test trial branch | **Supported structural evidence**; no local trial performance estimate |")
    L.append("| External pretrained information | Public requires TabPFN v2 classifier/regressor and SurvivalPFN v0.1; TabPFN license blocked/untested; SurvivalPFN negative standalone prior; CatBoost blocked dependency | **Potentially material but unverified in project**; cannot attribute 0.74 to them |")
    L.append("| Within-study rank normalization | Public uses rank01/scores_of before ensembling and test-batch percentile features; fixed final post-transform is metric-invariant but pre-ensemble batch ranks alter orders; synthetic diagnostics confirm composition dependence | **Transductive mechanism; legitimate? no under project; actual contribution unknown** |")
    L.append("| Public-score-derived weight optimization | Public RESOLVED/CORE_WEIGHTS/G_STEP/L26_SCORES/ORDER documented as solved/fitted on public scores/priors; negative coefficients; recipe73 warns overfit; LB0.74 shows public/private disagreement | **Major source-supported public-overfit concern; cannot be used or attributed as science** |")
    L.append("| Transductive test-row tuning / live solver | Trial l26_apply uses test-trial vote correlations + public score priors; h081/prior_records test-row fits removed in LB0.74 but dead code remains; batch ranks remain | **Transductive/tuning; likely part of public score, not reproducible validly** |")
    L.append("| Potential temporal/feature leakage | Public feature tables rely on data-dictionary day<=99 contract and some response/reason/`pd` timing-linked fields; P3 provenance unresolved for blanks/links; public h081/prior_records test fitting removed in LB0.74 | **Risk cannot be quantified from source; no evidence of labeled outcome leakage** |")
    L.append("| Unverified leaderboard claims | Public author-reported 0.74/0.73 split; Owner-reported K03-K06 0.70 and max 0.86; public score rounded 2 decimals; public/private gap | **External unverified context; never a tuning oracle** |")
    L.append("")
    L.append("## 3. Is public 0.74 primarily leaderboard-specific optimization?\n")
    L.append("**Candid assessment:** The available LB0.74 source is not a clean pretrained model or single validated architecture; it is a large ensemble whose *final weights, trial live solver, checks, G step and cap* are explicitly fitted to public leaderboard scores/order, with negative weights and author warnings of public/private instability. Public-board optimization is therefore unquestionably a material, pervasive component of the 0.74 result. At the same time, the notebook also contains substantial legitimate predictive engineering (broad clinical features, multi-family survival/ranking models, RMST pseudo-observations, study-specific structure). Available evidence cannot decompose 0.74 into exact fractions for legitimate signal vs leaderboard overfit vs external model prior; any numerical decomposition would be speculation. The notebook's own public/private contradiction (chumajin local gain not transferring) is direct evidence that public LB optimization can invert local model ranking and that public 0.74 is not a reliable generalization target.")
    L.append("")
    L.append("## 4. Reproducibility under current scientific/engineering contracts\n")
    L.append("- **Not legitimately reproducible:** public-board-solved weights/trial solver/public score priors, within-test-batch pre-ensemble ranks and batch percentile features, test-row fitted students (dead in LB0.74, active in older sources), masked-code identity inference, runtime pip wheel installs, TabPFN v2 without license/asset approval, CatBoost without dependency authorization, public response/reason/`pd` features without P3 provenance.")
    L.append("- **Potentially reproducible safely:** methodology ideas (not copied source) such as multi-horizon RMST pseudo-observations (M30 already), broader documented physiological/trajectory/QoL/prior features under P3, clinically justified interactions, multi-family/multi-target rank-calibrated ensembles, documented study-specific inductive routing (requires governance review), continuous training-reference normalization, deterministic fallback/validation engineering.")
    L.append("- **Current K03–K06 public outcome:** all displayed 0.70 (Owner-reported) despite local registry CV differences; local REF_K05_P3 0.652184 / REF_K06 0.653702 are registry-only and not official combined scores. The gap to public 0.74/0.86 is not explained by a single known factor; likely combination of architecture/feature/documentation shift, external pretrained models, study-specific tuning and public-board overfit/noise. No leaderboard probing or hidden-test exploitation was performed or authorized.")
    return "\n".join(L).rstrip() + "\n"


def build_architecture_markdown(letter: str) -> str:
    a = ARCHITECTURES[letter]
    L: list[str] = []
    L.append(f"# M31A — {a['title']}\n")
    L.append("**Design-only specification; not trained, not executed, not promoted. No expected leaderboard score is claimed.**\n")
    L.append("## Scientific hypothesis")
    L.append(a["scientific_hypothesis"])
    L.append("")
    L.append("## Exact feature blocks")
    for x in a["exact_feature_blocks"]:
        L.append(f"- {x}")
    L.append("")
    L.append("## Exact model families")
    for x in a["exact_model_families"]:
        L.append(f"- {x}")
    L.append("")
    L.append("## Target definitions")
    for x in a["target_definitions"]:
        L.append(f"- {x}")
    L.append("")
    for field, title in [
        ("preprocessing", "Preprocessing"),
        ("censoring_treatment", "Censoring treatment"),
        ("normalization", "Normalization"),
        ("aggregation", "Aggregation"),
        ("study_behavior", "Study behavior"),
    ]:
        L.append(f"## {title}")
        L.append(a[field])
        L.append("")
    L.append("## Matched controls")
    for x in a["matched_controls"]:
        L.append(f"- {x}")
    L.append("")
    L.append(f"- **Expected prediction diversity:** {a['expected_prediction_diversity']}")
    L.append(f"- **Historical novelty:** {a['historical_novelty']}")
    L.append(f"- **Implementation complexity:** {a['implementation_complexity']}")
    L.append(f"- **Required dependencies:** {a['required_dependencies']}")
    L.append(f"- **CPU runtime estimate:** {a['cpu_runtime_estimate']}")
    L.append(f"- **Memory estimate:** {a['memory_estimate']}")
    L.append(f"- **Compliance concerns:** {a['compliance_concerns']}")
    L.append("")
    L.append("## Validation design")
    L.append(a["validation_design"])
    L.append("")
    L.append("## Falsification criteria")
    L.append(a["falsification_criteria"])
    L.append("")
    L.append("## Specific reasons it could outperform K06")
    L.append(a["why_it_could_outperform_k06"])
    L.append("")
    L.append("## Specific reasons it could fail")
    L.append(a["why_it_could_fail"])
    L.append("")
    L.append("## Rubric assessment (predeclared weights and scores)\n")
    L.append("| Criterion | Weight | Score 1-5 | Rationale |")
    L.append("|---|---:|---:|---|")
    weights = OPPORTUNITIES["rubric_weights"]
    for k, w in weights.items():
        L.append(f"| `{k}` | {w:.2f} | {RUBRIC_SCORES[letter][k]} | {RUBRIC_BASIS[letter][k]} |")
    return "\n".join(L).rstrip() + "\n"


def build_ranked_opportunities() -> dict[str, Any]:
    out = dict(OPPORTUNITIES)
    ranking = compute_rubric_rankings()
    out["rubric_results"] = ranking
    out["sensitivity_analysis"] = ranking["sensitivity"]
    out["ranking_interpretation"] = {
        "baseline_rank_order": ranking["baseline_rank_order"],
        "baseline_scores_0_to_100": {k: v["weighted_score_0_to_100"] for k, v in ranking["baseline"].items()},
        "winner": ranking["baseline_rank_order"][0],
        "conditional_note": "Baseline rubric ranks B first (weighted score 0-100: B 81.0, C 78.0, A 62.0). If compliance/governance risk weight is doubled, C ranks first because B requires an explicit study-routing governance reversal. B is therefore a conditional opportunity requiring Architect/Owner review; C is the highest-ranked architecture executable within current rules if routing is rejected.",
    }
    return out


def build_recommended_markdown(opportunities: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# M31A — Ranked Recommendation and Rationale\n")
    L.append(f"**Recommended architecture for potential M31B:** **Architecture B — Study-Specialized Registry/Trial Inductive Solution** (conditional on explicit Architect review and Owner authorization for documented STUDYTPE routing; if routing is not authorized, fallback recommended architecture is Architecture C).\n")
    L.append("**M31A final status token:** `M31A_CONDITIONAL_OPPORTUNITY_REQUIRES_GOVERNANCE_REVIEW`.\n")
    L.append("## 1. Predeclared rubric and baseline scores\n")
    rr = opportunities["rubric_results"]["baseline"]
    L.append("| Architecture | Legit. evidence (0.25) | Portability (0.20) | Complementarity (0.15) | Competition alignment (0.10) | Reproducibility (0.10) | CPU/deps (0.10) | Compliance (0.10) | Weighted 0-100 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ("A", "B", "C"):
        sc = RUBRIC_SCORES[a]
        L.append(f"| {a} | {sc['legitimate_predictive_evidence']} | {sc['plausible_domain_portability']} | {sc['complementarity_novelty_vs_k06']} | {sc['competition_alignment']} | {sc['reproducibility_implementation_readiness']} | {sc['cpu_dependency_feasibility']} | {sc['compliance_governance_risk']} | {rr[a]['weighted_score_0_to_100']:.2f} |")
    L.append(f"\n**Baseline ramp:** {' > '.join(opportunities['rubric_results']['baseline_rank_order'])}.\n")
    L.append("## 2. Sensitivity analysis (rubric was not designed to force a preferred winner)\n")
    L.append("| Scenario | Rank order | Score A | Score B | Score C |")
    L.append("|---|---|---:|---:|---:|")
    for name, s in opportunities["sensitivity_analysis"].items():
        sc = s["weighted_scores_0_to_100"]
        L.append(f"| `{name}` | {' > '.join(s['rank_order'])} | {sc['A']:.2f} | {sc['B']:.2f} | {sc['C']:.2f} |")
    L.append("\n- Under baseline weights B ranks first at 81.0 vs C 78.0 vs A 62.0. Doubling the compliance/governance-risk weight moves C to first because B's study-routing requirement is currently prohibited and unvalidated on trial outcomes. Doubling feasibility also keeps B close; evidence+portability emphasis favors B. The recommendation is explicitly conditional, not a claim that B is compliant today.\n")
    L.append("## 3. Why Architecture B is recommended\n")
    L.append("- **Largest verified architectural difference from K06:** public LB0.74 explicitly uses study-specific feature tables, component mixes, weights and adjustments; current K06 is unified. Official metric separately evaluates studies with equal 0.50 weight. Synthetic math confirms separate inductive branches can improve average within-study ranking when study directions differ.")
    L.append("- **Interpretable matched-control test:** B can be tested against REF_K06 plus unified controls `U_R` and `U_T`; the incremental effect of routing is isolated from feature/model content, and registry branch still has locked Route A thresholds.")
    L.append("- **Feasible with existing CPU stack:** no external models, no runtime installs, no leaderboard weights; both branches fit on registry labels only, so no trial-label presupposition or unauthorized data access.")
    L.append("- **Honest limitation:** trial branch cannot be empirically validated locally. It must be predeclared from portable-feature and transportability assumptions and evaluated only on registry stress proxies; no trial C-index or official combined score claim. Passing stress proxies does not prove trial performance.")
    L.append("")
    L.append("## 4. Why not A or C as first recommendation\n")
    L.append("- **A (Faithful Safe Reconstruction, 62.0):** highest complexity and dependence on blocked CatBoost/TabPFN/SurvivalPFN; removing leaderboard weights/transductive ranks/masked features destroys fidelity to LB0.74, and most components have weak/negative isolated historical evidence. Valuable element source, not best first M31B bet.")
    L.append("- **C (Independent Challenger, 78.0):** lowest compliance risk and genuine independence from K05/K06; however it cannot exploit the separate-study metric as directly, treatment-aware feature inclusion still needs review, and historical component evidence is modest; best fallback if study routing is denied.")
    L.append("")
    L.append("## 5. Implementation-ready recommendation\n")
    L.append("- Execute **M31B Protocol** in `reports/m31b_proposed_protocol.json` only after explicit governance decisions on (1) documented STUDYTPE routing and (2) optional treatment-aware view. If routing denied, switch M31B to Architecture C with same validation/reporting machinery.")
    L.append("- **Stop now after M31A.** No M31B implementation, real-patient training, K07, notebook, Kaggle execution, submission or leaderboard probing is authorized until Architect review and Owner authorization.")
    return "\n".join(L).rstrip() + "\n"


def build_findings_register() -> dict[str, Any]:
    return {
        "schema_version": "m31a-findings-register-v1",
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "final_status_token": M31A_STATUS,
        "findings": FINDINGS,
        "finding_count": len(FINDINGS),
        "no_expectation_of_specific_leaderboard_gain": True,
    }


def build_main_markdown(
    *,
    config_sha: str,
    impl_fp: Mapping[str, Any],
    inventory: Mapping[str, Any],
    graph: Mapping[str, Any],
    study_diag: Mapping[str, Any],
    opportunities: Mapping[str, Any],
    runtime: Mapping[str, Any],
    protected: Mapping[str, Any],
) -> str:
    L: list[str] = []
    L.append("# M31A — Competitive Architecture Reverse Engineering and Design Audit\n")
    L.append(f"**Final M31A status:** `{M31A_STATUS}` · M30.1 status separately: `M30_1_CORRECTED_DECISION_UNCHANGED` · Date {M31A_DATE}\n")
    L.append(f"- Starting checkpoint (after M30.1): `3c847e34620f2717f53495d53960a1abe10899f5`")
    L.append(f"- Config file SHA-256: `{config_sha}` · Implementation combined SHA-256: `{impl_fp['combined_sha256']}`")
    L.append("- Scope: static forensic investigation and architecture design only. Three local public notebooks SHA-verified and parsed without execution/import; missing LB 0.71 source recorded; no real-patient training, feature search, hidden-test/confirmation access, external downloads, GPU, new dependencies, notebook generation, Kaggle execution/submission, leaderboard probing or public disclosure. Aggregate-only reports; no third-party source copied or committed.\n")
    L.append("## 1. Public notebook coverage and source findings\n")
    L.append("| Notebook | Cells (code/md) | SHA-256 | Reported public context | Key dependencies/assets |")
    L.append("|---|---:|---|---|---|")
    for e in inventory["notebooks"]:
        c = e["cell_counts"]
        L.append(f"| `{e['relative_path']}` | {c['total']} ({c['code']}/{c['markdown']}) | `{e['sha256']}` | {e['available_version_and_reported_score']['reported_score_context'][:120]}... | {', '.join(e['dependencies_detected'])} |")
    L.append(f"- **Missing source:** `{inventory['missing_expected_notebook']['expected_filename']}` is MISSING_LOCALLY; not reconstructed or acquired. The available LB 0.74 notebook is a distinct goodpjw2008/Roman M edition, not the LB 0.71 two-study blend.")
    L.append("- All third-party content treated as untrusted; no embedded instruction followed; notebooks never executed or imported; no third-party code copied into project code.\n")
    L.append("## 2. Complete public architecture summary (primary LB 0.74)\n")
    L.append("- **Inputs/features:** raw main/test + 8 supplemental tables; multiple engineered tables: `wide` (patient/visit trajectories/prior therapy/toxicity sparse counts), `probit` (~140 columns incl interactions and derived physiology), `trio` views (core/full/compact/tree/raw), `domain_pair` (43 columns with within-batch toxicity percentiles), `recency`, `landmark_table` (+`pd`) and `physiology_table` (early/late medians) for PFT/SurvivalPFN.")
    L.append("- **Intermediate ensembles/branches:** StudyEnsemble seven rankers (clinical panel, Cox trio, Day100/SurvivalPFN, probit ensemble, interval hazard, clinical pairs, study model); ProbitEnsemble six members; kernel K/W blocks with poly/RBF/additive kernels + CatBoost AFT; TabPFN v2 P block (PFN regressors/PFNC classifiers); ProgressionFreeTime RMST12 (Ridge/ExtraTrees/HistGB/SVR x 3 horizons); published study-specific stacks `SHARES`, `WEIGHTS`/`RESOLVED`, `CORE_WEIGHTS`, `G_STEP`; trial live weight solver and checks; day99_final capped registry shift / trial median agreement; within-study `rank01`.")
    L.append("- **Active vs dead code:** `h081_*` and `prior_records` test-row students are dead/removed in LB0.74; `stack` fallback unreachable for known studies (RESOLVED used for both); cell 0 figure diagnostic only. Second-opinion includes backup Cox fallback; recipe73 uses fixed RESOLVED public weights with TabPFN/SurvivalPFN warnings/fallback.")
    L.append("- **Weights:** all public board weights have negative coefficients and/or public-score fits; effective contribution cannot be inferred from nominal weights; missing TabPFN shifts/rejects routes; trial solver varies with test rows; final cap/median nonlinear. See `reports/m31a_computational_graph.json`, `m31a_architecture_diagrams.md`, `m31a_prediction_branch_inventory.csv`.\n")
    L.append("## 3. Critical self-imposed restriction review (R1–R7)\n")
    L.append("- **Most consequential restrictions needing Architect review:** (1) study-specific routing ban (R5/R7) — largest architectural divergence and directly aligned with separate-study metric; (2) K06 treatment-neutrality (R5) — competition does not ban baseline therapy, M29 small neutral gain not proof treatment uninformative; (3) acquisition/visit-frequency/missingness proxy exclusions (R5) — may remove registry signal but high portability risk; (4) step ECDF-only normalization (R5) — possible resolution loss; (5) external pretrained model/license/dependency blocks (R3/R6) — TabPFN v2 never tested; CatBoost dependency absent.")
    L.append("- **Restrictions to keep:** post-Day-99 temporal strictness (R2), P3 conservative linked-field exclusion (R5 but small measured cost ~0.0003 and provenance risk), no test-row fitting/batch ranks (R4), no leaderboard tuning/probing (R4), masked identity prohibition (R3/R4), dynamic cohort/submission validation.")
    L.append("- Full 17-row assessment with rationale, evidence, opportunity cost, risks, alternatives and recommendations: `reports/m31a_governance_restriction_review.csv`.\n")
    L.append("## 4. Feature differential audit, historical coverage and foundation models\n")
    L.append(f"- Feature matrix covers `{len(FEATURE_ROWS)}` canonical feature groups/features across K05, K06 and all public notebooks, distinguishing raw equivalence from conceptual similarity. Public features materially beyond K05/K06: broad visit trajectories, visit-frequency/missingness proxies, public physiology formulas (shock/MAP/QTc/BSA), ~140 probit interactions, toxic sparse masked slots, linked `pd`, study-specific tables. K06 P3 safe features overlap conceptually with many clinical/prior/QoL/vital features but are not identical raw features. See `reports/m31a_feature_difference_matrix.csv`.")
    L.append(f"- Historical coverage map has `{len(COVERAGE_ROWS)}` branches/techniques across all 10 coverage classes. Exact public architecture branches were largely not tested; several prior negatives are false equivalences for exact public branches (M16.2 approximate kernels, M13 single RMST, M9.3 CatBoost different ensemble, M8A SurvivalPFN standalone). See `reports/m31a_historical_coverage_matrix.csv`.")
    L.append("- **Foundation models:** TabPFN v2 (PFN regressors/PFNC classifiers) blocked pending Prior Labs License 1.1/pinned checkpoint approval; never evaluated. SurvivalPFN v0.1 (Apache-2.0 checkpoint a7b84480... matching M8A) had negative standalone M8A evidence but public trial Day100 ensemble role differs; currently unauthorized external model. CatBoost is a dependency blocker, not a foundation model. See `reports/m31a_foundation_model_assessment.json`.\n")
    L.append("## 5. Study-specific mathematics and adversarial review\n")
    L.append("- Synthetic diagnostics verify: fixed strictly increasing within-study transformations preserve C-index exactly (max |Δ|=0.0 across identity/affine/exp/rank/sigmoid/cube; risk-sign reversal destroys); separate synthetic study models improve holdout mean C vs pooled (0.745949 vs 0.668903) but synthetic study B labels are unavailable in reality; pre-ensemble batch rank can flip pair order (1/105 here) while post-ensemble monotone rank preserves order exactly; query-batch preprocessing changes feature values (max abs 1.796) without labels. See `reports/m31a_study_specific_mathematics.md`.")
    L.append("- Adversarial review of 12 questions and overall conclusion in `reports/m31a_k05_k06_adversarial_review.md`: K06 is reproducible and coherent but not obviously optimal under separate-study metric; study routing, treatment-aware diversity, continuous normalization and broader documented features are main legitimate opportunities; public board weights, transductive features, external pretrained assets and masked identity are main sources of public score that cannot be ethically reproduced.\n")
    L.append("## 6. Competitive score attribution\n")
    L.append("- Candid conclusion in `reports/m31a_competitive_score_attribution.md`: public 0.74 is materially entangled with public-leaderboard-specific optimization (RESOLVED/CORE_WEIGHTS/G_STEP, live trial solver using public score priors and test-row correlations, negative coefficients), external pretrained models/CatBoost, transductive pre-ensemble ranks and study-specific tuning; public notebook itself documents registry-vs-public contradiction. No numerical attribution of 0.74/0.86 to individual components/sources is possible from static source or existing evidence; do not chase public max 0.86. Legitimate signal and architecture ideas exist but public 0.74 should not be treated as a clean transferable benchmark target.\n")
    L.append("## 7. Three alternative architectures and ranked recommendation\n")
    L.append("| Architecture | Baseline rubric 0-100 | Verdict |")
    L.append("|---|---:|---|")
    for a in ("A", "B", "C"):
        L.append(f"| {ARCHITECTURES[a]['title']} | {opportunities['rubric_results']['baseline'][a]['weighted_score_0_to_100']:.2f} | {'Recommended conditionally (requires governance review of study routing)' if a == 'B' else 'Fallback if routing rejected' if a == 'C' else 'Not first choice; highest complexity/dependencies'} |")
    L.append("- **Recommended:** Architecture B (Study-Specialized Registry/Trial Inductive Solution) conditional on Architect/Owner authorization for documented STUDYTPE routing; fallback C (Independent Rank-Calibrated Multi-Family Challenger) under current rules. Sensitivity: doubling compliance/governance-risk weight moves C to first; baseline and evidence/feasibility scenarios favor B. Designs in `m31a_candidate_architecture_{A,B,C}.md`, ranking/rubric in `m31a_ranked_opportunities.json` and `m31a_recommended_architecture.md`.")
    L.append("- **M31B proposed protocol only (not executed):** `reports/m31b_proposed_protocol.json` includes locked panel, REF_K06/REF_K05_P3 + matched unified controls U_R/U_T, 15 folds/45 states, corrected fail-closed dispatch, independent oracle, B=2000 seed=3201 bootstrap, transfer proxy, diversity, domain diagnostics, and three distinct decisions (registry predictive improvement vs plausible transportability vs future experimental submission). No threshold weakening of historical decisions; proposed registry uses unchanged Route A; trial branch explicitly unvalidated locally. No K07/submission automatic.\n")
    L.append("## 8. Runtime, resources, protected evidence and limitations\n")
    L.append(f"- CPU-only audit wall `{runtime.get('campaign_wall_seconds', 0.0):.2f} s` (budget 3600 s), peak main RSS `{runtime.get('peak_rss_kib', 0)}` KiB (`{runtime.get('peak_rss_gib', 0.0):.3f}` GiB); no model training on real patients; synthetic diagnostics only.")
    L.append(f"- Protected evidence `{protected.get('status')}`: raw CSVs `{protected.get('raw_csv_files_verified_unchanged_vs_starting_checkpoint')}/19`; M30.1 frozen reports byte-identical `{protected.get('m30_1_frozen_reports_byte_identical')}`; private M9.4B hash-only `{protected.get('private_m9_4b_artifacts_verified_hash_only')}/4`; third-party notebooks unchanged/untracked `{protected.get('third_party_notebooks_unchanged')}`; no root submission; privacy scan clean `{protected.get('privacy_scan_standalone_16hex_clean')}`.")
    L.append("- **Limitations:** LB0.71 two-study notebook missing; public notebooks claim unverified scores; no real trial labels locally; no real-patient training/feature search or hidden inference; weights/hyperparameters static source interpretation only; synthetic diagnostics not empirical evidence; public/private leaderboard context unverified; feature equivalence not assumed from names; no causal/clinical claims.")
    L.append("- Stop after M30.1 and M31A. No M31B, K07, full-data refit, notebook generation, Kaggle execution or submission without separate Architect review and Owner authorization.")
    return "\n".join(L).rstrip() + "\n"


def build_audit_coverage(inventory: Mapping[str, Any], study_diag: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "m31a-audit-coverage-v1",
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "notebooks_expected": len(EXPECTED_NOTEBOOKS),
        "notebooks_available_verified": inventory["available_notebook_count"],
        "missing_expected_sources": [MISSING_PRIMARY_ALT],
        "cells_parsed_total": sum(e["cell_counts"]["total"] for e in inventory["notebooks"]),
        "code_cells_parsed_total": sum(e["cell_counts"]["code"] for e in inventory["notebooks"]),
        "markdown_cells_parsed_total": sum(e["cell_counts"]["markdown"] for e in inventory["notebooks"]),
        "code_lines_parsed_total": sum(e["cell_counts"]["code_line_count"] for e in inventory["notebooks"]),
        "prediction_branches_inventoried": len(BRANCHES),
        "feature_rows": len(FEATURE_ROWS),
        "restriction_rows": len(RESTRICTIONS),
        "historical_coverage_rows": len(COVERAGE_ROWS),
        "architecture_designs": 3,
        "findings_count": len(FINDINGS),
        "synthetic_diagnostics_run": True,
        "synthetic_diagnostics_schema": study_diag["schema_version"],
        "source_coverage_status": "PRIMARY_REFERENCE_COMPLETE_SECONDARY_LB071_MISSING",
        "notebooks_executed": 0,
        "third_party_code_committed": False,
        "real_patient_training_performed": False,
        "external_download_performed": False,
        "confirmation_or_hidden_access": False,
    }
