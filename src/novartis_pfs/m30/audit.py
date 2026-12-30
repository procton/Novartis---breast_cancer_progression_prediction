"""Stage A/B public notebook inventory, methodology audit and difference matrix."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m30.config import (
    M30_DATE, M30_MILESTONE, atomic_write_text,
)

NOTEBOOKS = {
    "recipe73": {
        "path": "other/23-recipe73.ipynb",
        "expected_sha256": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
        "size_bytes_expected": 125532,
        "title": "Novartis breast cancer: 23_recipe73",
        "url": "https://www.kaggle.com/code/raymond08/23-recipe73",
    },
    "second_opinion_beyond_073": {
        "path": "other/day-99-a-second-opinion-beyond-0-73.ipynb",
        "expected_sha256": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
        "size_bytes_expected": 171873,
        "title": "Day 99: Trial Consensus / Second Opinion beyond 0.73",
        "url": "local supplied public reference; see M18D audit",
    },
    "no_test_row_fits_lb074": {
        "path": "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb",
        "expected_sha256": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
        "size_bytes_expected": 344015,
        "title": "Novartis BC | Day 99, No Test-Row Fits | LB 0.74 (goodpjw2008 edition of Roman M Day 99 v19 / kozykappa)",
        "url": "goodpjw2008 local supplied reference; credits Roman M Day 99 v19 and kozykappa The Deciding Vote",
    },
}
MISSING_EXPECTED = {
    "key": "two_study_survival_blend_lb071",
    "expected_filename": "novartis-bc-two-study-survival-blend-lb-0-71.ipynb",
    "url": "https://www.kaggle.com/code/goodpjw2008/novartis-bc-two-study-survival-blend-lb-0-71",
    "title": "goodpjw2008 — Two-study survival blend LB 0.71",
    "availability": "MISSING_LOCALLY",
    "statement": "No matching local notebook file exists under other/. Its methodology was not reconstructed or inspected. The available goodpjw2008 no-test-row-fits LB 0.74 notebook credits this source and contains [goodpjw2008] edits, but is a distinct pipeline and is not a reconstruction of the two-study blend notebook.",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _notebook_shape(path: Path) -> dict[str, Any]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    code_lines = sum("".join(c.get("source", [])).count("\n") + 1 for c in code_cells)
    meta = nb.get("metadata", {})
    kaggle = meta.get("kaggle", {})
    return {
        "nbformat": nb.get("nbformat"),
        "nbformat_minor": nb.get("nbformat_minor"),
        "cell_count": len(cells),
        "code_cell_count": len(code_cells),
        "markdown_cell_count": len(md_cells),
        "code_line_count": int(code_lines),
        "executed_code_cells_with_outputs": sum(1 for c in code_cells if c.get("outputs")),
        "saved_kaggle_metadata": {
            "accelerator": kaggle.get("accelerator"),
            "internet_enabled": kaggle.get("isInternetEnabled"),
            "gpu_enabled": kaggle.get("isGpuEnabled"),
            "attached_sources_count": len(kaggle.get("dataSources", []) or []),
            "language_version": meta.get("language_info", {}).get("version"),
        },
        "papermill_duration_seconds": meta.get("papermill", {}).get("duration"),
    }


def build_public_notebook_inventory(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    entries = []
    for key, spec in NOTEBOOKS.items():
        p = root / spec["path"]
        present = p.is_file() and not p.is_symlink()
        actual_sha = _sha256_file(p) if present else None
        actual_size = p.stat().st_size if present else None
        entries.append({
            "key": key,
            "title": spec["title"],
            "relative_path": spec["path"],
            "url": spec["url"],
            "present_locally": bool(present),
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "expected_sha256": spec["expected_sha256"],
            "sha256_matches_expected": bool(actual_sha == spec["expected_sha256"]),
            "tracked_in_git": False,
            "ignored_locally_via_git_info_exclude": True,
            "committed_or_modified_by_m30": False,
            "executed_by_m30": False,
            "imported_or_copied_by_m30": False,
            "shape": _notebook_shape(p) if present else None,
            "declared_licenses_and_restrictions": {
                "recipe73": [
                    "Notebook code and embedded adapted public recipes declared Apache License 2.0.",
                    "TabPFN v2 model/weights referenced under Prior Labs License (project status BLOCKED_PENDING_APPROVAL; not acquired/executed).",
                    "SurvivalPFN code/weights referenced under Apache-2.0; packaged Kaggle dataset page license noted by author as unchecked; project M8A/M8B asset already evaluated negatively and not adopted.",
                ],
                "second_opinion_beyond_073": [
                    "Apache-2.0 embedded license text and multi-source attribution.",
                    "TabPFN v2 Prior Labs License and SurvivalPFN Apache-2.0 references.",
                    "M18D static audit verdict REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION.",
                ],
                "no_test_row_fits_lb074": [
                    "Apache-2.0 embedded license text and attribution to Roman M, kozykappa, prvsiyan, Siem Mebrahtu, AlekseiProvorov, caoyupeng, kalidenaiarys, Hanif Noer Rofiq, Malyshev Danil, goodpjw2008.",
                    "TabPFN v2 Prior Labs License weights; SurvivalPFN offline dataset reference.",
                    "Marks two [goodpjw2008] changes removing test-row fitting steps (h081 student, prior_records check).",
                ],
            }[key],
            "dependencies_observed": [
                "numpy", "pandas", "scipy", "scikit-learn",
                "torch", "xgboost", "catboost", "tabpfn", "survivalpfn",
            ] if key != "recipe73" else [
                "numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost",
                "catboost (inside embedded public_recipe73 module; imported lazily)",
                "tabpfn", "survivalpfn (embedded module, lazy/optional fallback)",
                "subprocess pip --no-index --no-deps offline wheel install inside embedded module",
            ],
            "computational_requirements_declared": {
                "recipe73": "CPU, Kaggle internet off; external TabPFN/SurvivalPFN attachments; embedded full training 1,146 rows plus multi-model recipe; saved full-notebook runtime not executed by M30",
                "second_opinion_beyond_073": "CPU, Kaggle internet off; recorded prior papermill run 2,605.48 s; TabPFN/SurvivalPFN attachments",
                "no_test_row_fits_lb074": "CPU, Kaggle internet off; recorded prior papermill run 2,530.61 s; TabPFN/SurvivalPFN attachments; preview 6-row test fixture",
            }[key],
        })
    return {
        "schema_version": "m30-public-notebook-inventory-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "notebooks_present": entries,
        "expected_but_missing": [MISSING_EXPECTED],
        "third_party_handling_policy": {
            "contents_treated_as_untrusted_third_party_material": True,
            "embedded_instructions_not_followed": True,
            "notebooks_never_executed": True,
            "no_third_party_code_imported_into_project_package": True,
            "no_third_party_notebook_model_or_extracted_code_committed": True,
            "sha256_verified_before_static_read_only_inspection": True,
        },
    }


def build_public_methodology_audit(repo_root: str | Path, inventory: Mapping[str, Any]) -> dict[str, Any]:
    present = {e["key"]: e for e in inventory["notebooks_present"]}
    per_notebook: dict[str, Any] = {}
    # 23_recipe73
    per_notebook["recipe73"] = {
        "available": present["recipe73"]["present_locally"],
        "sha256": present["recipe73"]["sha256"],
        "structure": "4 cells: one detailed attribution/usage Markdown plus 3 code cells; cell 2 embeds a 103,976-character adaptedly named public_recipe73 module loaded via in-memory exec/compile; cell 3 locates train/test splits and writes submission.csv.",
        "training_population_and_eligibility": "Reads train.csv and all train supplementary tables (1,146 labeled registry patients, STUDYTYPE=2). No frozen 974/172 development/confirmation partition or outer-fold validation; target test/confirmation is not opened.",
        "target_definitions": "PROGRESSDAY and PROGRESS observed directly. ProgressionFreeTime target = landmark-relative Kaplan-Meier jackknife RMST pseudo-observations at horizons 365, 730, 1095 days: t=max(PROGRESSDAY-99,0), e=PROGRESS bool, Y_i(h)=[n*RMST_full(h)-(n-1)*RMST_without_i(h)]/h. No clipping. Other components use Cox partial likelihood, AFT, pairwise, martingale, interval-hazard binary, rank/log-time/martingale TabPFN targets.",
        "censoring_handling": "PROGRESS=0 treated as right-censored by KM/Cox/AFT/pairwise conventions; RMST pseudo-observations rely on marginal non-informative censoring; no censored-to-event conversion.",
        "temporal_landmark": "Uses landmark-relative t=PROGRESSDAY-99 for ProgressionFreeTime; landmark_table uses windows [-45,14] and [56,99]; trajectory/visit blocks may rely on supplied dataset all-day<=99 contract without explicit upper filter in every helper; public notebook not executed by M30.",
        "feature_extraction": "Hundreds of deterministic patient/visit/prior-therapy features: patient baseline/staging/site/receptor/therapy, trajectory summaries for VS/ECOG/ECG/QS1/QS2, prior medication/radiotherapy/surgery aggregates, physiology_table (early/late medians of pulse, arterial pressure, shock index, BMI, QTc, pooled heart rate), landmark_table scaled ECOG/QoL burden/weight change/prior aggregates, probit_table, clinical-trio tables, domain-pair and recency tables.",
        "missing_value_handling": "Heterogeneous: component-specific median fill, optional missingness flags in ForkClinical/ETMart Scaler, ProgressionFreeTime 15% nonmissing support + 1st/99th percentile clipping + median fill + standardization; missing values never zero-filled globally.",
        "clinical_feature_transformations": "Documented physiological ratios (pulse pressure, mean arterial pressure, shock index, BMI, QTc correction), scaled QoL composites, ECOG/wt changes and prior-therapy recency/duration summaries; some recipe components also contain masked-code clinical identity guesses and should be rejected.",
        "longitudinal_feature_construction": "Trajectory() per-patient first/last/min/max/mean/slope per 30 days, baseline nearest day0<=14, late>=day56; landmark_table uses only [-45,14] and [56,99] median windows to limit visit-count effects.",
        "prior_treatment_handling": "PriorMED/PriorRAD/PriorSUR grouped by patient; class/setting/response/reason counts, recency, duration, free interval; ProgressionFreeTime landmark_table filters PriorMED start<=0 and uses PTMEDBRESP/PTMEDREAS for a `pd` feature; public implementation is NOT P3 complete linked-field exclusion.",
        "adverse_event_handling": "Raw-main totals SAECOUNT/CTCCOUNT/MHCOUNT/CMCOUNT and masked sparse slot counts enter feature tables and some component models; no inferred individual grades/onset (per M12A.1 schema semantics); no AE identity inference.",
        "model_families": "Heterogeneous public recipes: CoxRidge, XGBCox, ExtraTreesRegressor(martingale), CatBoost survival AFT/Cox/classifiers, polynomial/RBF/additive kernel Cox/pairwise rankers, sparse/spline pairwise rankers, probit ensemble, interval hazard, seven-ranker blend, TabPFN v2 regressor/classifier, SurvivalPFN, and ProgressionFreeTime (Ridge, ExtraTreesRegressor, HistGradientBoostingRegressor, SVR).",
        "hyperparameters": "Varies per recipe and embedded public source; ProgressionFreeTime verified exactly: Ridge(alpha=25.0); ExtraTreesRegressor(n_estimators=160, min_samples_leaf=10, max_features=0.7, random_state=19+horizon_index); HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=7, min_samples_leaf=25, learning_rate=0.04, l2_regularization=7.0, random_state=19+horizon_index); SVR(C=0.35, epsilon=0.12).",
        "regularization": "L2 penalties in Ridge/Cox/pairwise/kernel models, tree complexity constraints, CatBoost regularizers, rank-Gaussian preprocessing for high-cardinality columns; weights used in final blends are not cross-validated inside an outer fold.",
        "ranking_transformations": "rank01() within prediction batch; scores_of() normal scores via ndtri((rankdata(r)-0.5)/n); probit() normal scores; within-study rank averaging.",
        "prediction_normalization": "Transductive within-test/study rank normalization (rank01) and normal-score arithmetic; final output rank-based in (0,1]. ProgressionFreeTime risk() averages 12 within-batch rank01(-prediction) values.",
        "study_specific_behavior": "Explicit STUDYTYPE=1 trial vs STUDYTYPE=2 registry split with different feature tables (trial uses compact landmark table; registry adds physiology_table) and different ensemble weight dictionaries.",
        "ensemble_construction": "Weighted sums of publicly supplied rankings/scores: seven-ranker blend, probit ensemble, public recipe blend, and resolved weights including ProgressionFreeTime. Public RESOLVED weights include negative coefficients.",
        "weight_provenance": "Weights declared as obtained from public leaderboard scores of earlier submissions and/or published public notebooks; explicitly fitted/selected on public leaderboard feedback and influenced by public-board ordering. Some weights are hard-coded from prior public recipes, not learned on frozen development outer-training folds.",
        "external_model_requirements": "Requires TabPFN v2 regressor/classifier checkpoints (Prior Labs License), SurvivalPFN offline dataset/weights, offline TabPFN wheels; embedded module attempts runtime pip install --no-index --no-deps from attached wheels; uses torch and CatBoost.",
        "computational_requirements": "CPU; full 1,146 training; external attachments; M30 did not execute; declared environment internet off, accelerator none. Full-notebook runtime unverified by M30.",
        "potential_leakage": "Full 1,146 training without frozen 974/172 separation; transductive test-batch ranking and alignment; some prior features rely on dataset day<=99 contract without local explicit guard; self/cohort-dependent feature normalization in some recipes; public-score dependence in weights; public notebook's own markdown warns weights overfit public board and perform worse on held-out patients.",
        "dependence_on_public_leaderboard_feedback": "HIGH: explicit public board weights, public score-driven resolved weights and negative coefficients; author warns against final use on held-out patients. Never used as optimization target in M30.",
        "progression_free_time_component": {
            "verified_in_source": True,
            "regressor_count": 12,
            "risks": "mean over 12 of rank01(-predicted pseudo-RMST) within prediction batch",
            "preprocessing_verified": "X columns with nunique()>1 and X.notna().mean()>=0.15; 1st/99th quantile clip; median impute; mean/std (pandas std ddof=1); std==0 replaced by 1; final fillna(0). Source lacks explicit inf guard; M30 adds finite-value protection.",
            "study_views": "trial uses landmark_table TIME_COLUMNS only; registry adds physiology_table; M30 uses unified registry-view P3-safe features for all patients without STUDYTYPE routing.",
        },
    }
    # Second opinion
    per_notebook["second_opinion_beyond_073"] = {
        "available": present["second_opinion_beyond_073"]["present_locally"],
        "sha256": present["second_opinion_beyond_073"]["sha256"],
        "structure": "42 cells (17 Markdown/25 code); recorded prior CPU/internet-off papermill execution ~2,605 s; includes saved outputs from a 6-row placeholder test run only.",
        "training_population_and_eligibility": "Reads 1,146 training rows; no frozen 974/172 development-confirmation split; internal folds only for bagging, not selection or outer validation.",
        "target_definitions": "PROGRESSDAY/PROGRESS directly; multiple survival objectives incl. Cox partial likelihood, AFT, pairwise ranking, martingale residual, interval hazard, pseudo-RMST, TabPFN/SurvivalPFN targets.",
        "censoring_handling": "Right-censoring handled by family-specific objectives; all 1,146 used for model fitting/selection.",
        "temporal_landmark": "Day-99 landmark features; some public helpers rely on supplied data day<=99 contract; separate secondary inputs path filters visit days <=99. M18D aggregate static check found all raw test/train day columns <=99 in data, but not every builder enforces it.",
        "feature_extraction": "506-column wide feature table (363 usable used in M18D audit) incl. patient/visit/prior therapy blocks, physiological ratios, public recipe tables and multi-view landmark/recent/domain/probit tables; includes masked-code clinical identity mappings (M18D audit REJECTED).",
        "missing_value_handling": "Heterogeneous per-component median fill, optional missing flags, rank-Gaussian transforms for >10-level columns, quantile clipping.",
        "clinical_feature_transformations": "Derived physiological ratios and clinical composites; M18D audit documented masked METALOC/RECSTATUS/PTMEDNAM identity mappings that violate project governance; also documented within-cohort percentile rank features (CTC/SAE/MH counts) computed transductively.",
        "longitudinal_feature_construction": "Trajectory and window features across VS/ECOG/ECG/QS1/QS2; visit-count features; recent/landmark views.",
        "prior_treatment_handling": "PriorMED/RAD/SUR counts, recency, response/reason, duration; includes test-time prior_records student and h081 view-blind student fitted on test rows.",
        "adverse_event_handling": "Uses raw-main totals/sparse slots and masked code columns in feature tables; no documented identity inference for toxicity slots except rejected masked mapping elsewhere.",
        "model_families": "Ridge Cox, XGBoost Cox, ExtraTrees martingale, CatBoost Cox/AFT/classifiers, kernel/pairwise/spline/sparse rankers, interval/bagged hazard, TabPFN v2, SurvivalPFN, multiple public blends.",
        "hyperparameters": "Many hard-coded public recipe settings; ProbitEnsemble uses repeated internal bagging (5 repeats x 5 folds) for bagging; CatBoost multi-seed/scales; not outer-fold locked.",
        "regularization": "L2 penalties, tree depth/leaf/round limits, column subsampling, CatBoost l2/depth/rsm; rank-Gaussian scaling; no outer-fold hyperparameter selection.",
        "ranking_transformations": "Within-study rank01, normal scores, probit; PairEngine computes Harrell C per batch.",
        "prediction_normalization": "Within-batch/study rank normalization; live trial solver uses observed correlation matrix of hidden trial rows (shrink .85/.15 toward stored reference) and SLSQP weight optimization; fallback to stored sent weight vector.",
        "study_specific_behavior": "Separate registry and trial weight dictionaries/rankings; live trial weight optimization only when trial rows>=100 and correlation>=.90; registry adjustment 0.08 pull.",
        "ensemble_construction": "Public seven-model/other recipe blend with normal scores, registry pull, trial consensus and fixed G-step; fallback try/except route can export reduced model.",
        "weight_provenance": "Offline weights solved from own public scores and prior public recipes; embedded public score intervals/order constraints, Gibbs sampler for latent levels and SLSQP trial weight solver; explicit public-board feedback dependence.",
        "external_model_requirements": "TabPFN v2 weights/wheels (Prior Labs License; blocked), SurvivalPFN weights (Apache-2.0; evaluated negatively), torch, CatBoost, sklearn; runtime offline wheel installation present.",
        "computational_requirements": "CPU, Kaggle internet off, 4 external attachments; papermill executed in 2,605 s; preview fixture only.",
        "potential_leakage": "Test-row fitting (h081 student, prior_records student), within-cohort feature percentile ranks, transductive live weight solver on hidden trial rows, full 1,146 train without frozen partition, public-score weights, masked-code identity inference, broad fallback; M18D audit verdict REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION.",
        "dependence_on_public_leaderboard_feedback": "HIGH/EXPLICIT: public scores embedded, board order constraints, solved weights and live test-cohort weight solver; author's own notes warn of overfitting faster.",
        "progression_free_time_component": {
            "verified_in_source": True,
            "note": "Same public ProgressionFreeTime recipe appears in later no-test-row-fits LB 0.74 notebook (cell 26).",
        },
    }
    # 0.74 goodpjw2008
    per_notebook["no_test_row_fits_lb074"] = {
        "available": present["no_test_row_fits_lb074"]["present_locally"],
        "sha256": present["no_test_row_fits_lb074"]["sha256"],
        "structure": "42 cells (12 Markdown/30 code); recorded prior CPU/internet-off papermill execution ~2,531 s; one figure cell + 2,067 s main fit + 442 s prediction; saved 6-row placeholder outputs only.",
        "training_population_and_eligibility": "Reads 1,146 training patients and 6-row test placeholder in saved run; no frozen development/confirmation partition; no outer cross-validation with held-out selection.",
        "target_definitions": "PROGRESSDAY/PROGRESS directly; components include seven-rankers, probit ensemble, SurvivalPFN, ProgressionFreeTime RMST pseudo-observations (365/730/1095), interval hazard, Cox trio, TabPFN, experimental adjustment models.",
        "censoring_handling": "Family-specific right-censoring conventions; ProgressionFreeTime uses KM jackknife pseudo-observations with t=max(PROGRESSDAY-99,0); no clipping.",
        "temporal_landmark": "Day-99 landmark throughout; public physiology_table windows [-45,14] and [56,99]; landmark/time features are landmark-relative; some helper tables rely on data day<=99 contract.",
        "feature_extraction": "Same broad public feature suite as second-opinion plus ProgressionFreeTime TIME_COLUMNS and physiology_table; landmark_table, probit_table, domain_features, recency_table, trio_tables; includes documented physiological/ECOG/QoL/prior aggregates and some masked-code identity inference.",
        "missing_value_handling": "Heterogeneous: ProgressionFreeTime 15% nonmissing/nunique clip/median/std; probit Preps rank-Gauss/median/std; other components own Scaler/Prep policies.",
        "clinical_feature_transformations": "Physiological ratios and derived clinical composites; explicitly marks two [goodpjw2008] changes removing h081 and prior_records test-row fitting; still includes masked-code identity mappings elsewhere (not copied).",
        "longitudinal_feature_construction": "Trajectory/early-late windows and landmark_table windows; pooled VS/ECG rate; weight/BMI/QoL burden changes.",
        "prior_treatment_handling": "PriorMED/RAD/SUR counts, recency, response/reason, duration; public ProgressionFreeTime uses `pd` derived from linked response/reason (not P3-safe). No test-time prior_records student in this edition (removed [goodpjw2008]).",
        "adverse_event_handling": "Raw-main totals/sparse slots and toxicity counts in feature tables; no inferred individual grades/onset; not central to ProgressionFreeTime.",
        "model_families": "Same large public family set: PublicBlend/StudyEnsemble seven rankers, Cox trio, clinical panel, probit ensemble, SurvivalPFN, ProgressionFreeTime Ridge/ExtraTrees/HistGB/SVR, CatBoost, TabPFN, kernel/pairwise/hazard models.",
        "hyperparameters": "Hard-coded public settings; ProgressionFreeTime exact parameters match recipe73 verification; other recipes include CatBoost/TabPFN settings; no fold-local tuning.",
        "regularization": "L2/Tree/CatBoost regularizers as in public recipes; no outer-fold selection.",
        "ranking_transformations": "rank01 within study, scores_of normal scores, probit, capped final corrections (0.12 registry / 0.22 trial) with agreement rules.",
        "prediction_normalization": "Within-study rank normalization (transductive); fixed published CORE_WEIGHTS/G_STEP; final day99_final capped rank adjustment; no inductive training-reference ECDF.",
        "study_specific_behavior": "Explicit trial/registry split with different public WEIGHTS/G_STEP/CORE_WEIGHTS, trial live solver and study-specific final adjustment; public features study-specific (trial vs registry time_tables).",
        "ensemble_construction": "Multi-component public blend incl. free-time component; two test-row student steps removed ([goodpjw2008] h081 left out; [goodpjw2008] prior_records left out); public leaderboard experiments in panel A/B show local registry gain did not transfer to public board.",
        "weight_provenance": "Published public recipe weights + public leaderboard-derived coefficients (CORE_WEIGHTS, G_STEP, L26 etc.) and study-specific trial adjustment; weight optimization histories tied to public scores.",
        "external_model_requirements": "TabPFN v2 classifier/regressor, TabPFN offline wheels, SurvivalPFN weights, torch, CatBoost, sklearn; Kaggle attachments required.",
        "computational_requirements": "CPU, Kaggle internet off, 3-4 attachments; ~2,531 s recorded prior run; preview fixture only.",
        "potential_leakage": "Full 1,146 training without frozen partition; transductive within-study ranks and live trial weight solver; prior-linked features not P3-safe; masked-code inference; public-board-derived weights; notebook notes local-vs-public disagreement and private-board instability.",
        "dependence_on_public_leaderboard_feedback": "HIGH/EXPLICIT: public scope weights, live trial solver and published public-board comparisons; never used in M30.",
        "progression_free_time_component": {
            "verified_in_source": True,
            "regressor_count": 12,
            "risks": "mean over 12 of rank01(-predicted pseudo-RMST) within prediction batch; source identical to recipe73 ProgressionFreeTime",
            "preprocessing_verified": True,
            "note": "Primary M30 methodology source verified in both recipe73 and LB 0.74 notebooks; M30 rewrites independently and replaces transductive within-batch ranks with inductive training-reference ECDF.",
        },
    }
    technique_categories = {
        "A_legitimate_predictive_modeling": [
            "Multi-horizon Kaplan-Meier jackknife RMST pseudo-observation target (365/730/1095 days) with landmark-relative time and no clipping.",
            "Ridge regression, ExtraTreesRegressor, HistGradientBoostingRegressor and SVR equal-weight risk ensemble on the shared training features.",
            "Training-only 15% support/nunique>1/1-99 percentile clipping/median imputation/standardization preprocessing.",
            "Documented physiological summaries (pulse pressure, mean arterial pressure, shock index, BMI, QTc, heart rate), landmark early/late medians and changes.",
            "Direction-scaled QoL burden base/last/change, ECOG landmark summary, relative weight change, prior-record aggregates within Day-99 temporal contract.",
            "Fixed-weight equal aggregation and Gaussian/probit normal-score aggregation when implemented inductively with training-reference normalization.",
        ],
        "B_scientifically_valid_but_incompatible_with_current_environment": [
            "CatBoost survival AFT/Cox and interval-hazard classifiers (not installed in main authorized runtime; CatBoost absent).",
            "Experimental kernel Cox/pairwise methods requiring heavier matrix optimization and public recipe specifics; independent reimplementation feasible but outside bounded panel.",
            "Full public 1,146-training layered ensembles (compute and pipeline scope differ; M30 frozen development only).",
        ],
        "C_requiring_additional_license_or_dependency_review": [
            "TabPFN v2 checkpoints/wheels (Prior Labs License; project blocked pending approval).",
            "SurvivalPFN offline dataset weights (Apache-2.0 but packed dataset license noted unchecked; previously evaluated negatively).",
            "Torch runtime and CatBoost/sklearn dependency availability for external public pipelines; M30 uses existing local sklearn only.",
        ],
        "D_leaderboard_optimized_or_unreliable": [
            "Public-leaderboard-solved ensemble weights, including negative coefficients and weights fitted to public scores.",
            "Live trial transductive weight solver using hidden test-row correlations, Gibbs/SLSQP optimization and published board order/score constraints.",
            "Hard-coded published public-board weight dictionaries and registry/trial pull constants tuned by public feedback.",
            "Within-test-batch rank normalization that depends on test cohort composition (non-invariant to batch composition even if C-index monotone within study).",
            "Public markdown admits weights fit public part and degrade on held-out patients; public board comparison of chumajin blend shows local gain did not transfer.",
        ],
        "E_prohibited_or_temporally_unsafe": [
            "Masked-code identity inference (METALOC liver/bone/visceral, RECSTATUS ER/PR, PTMEDNAM endocrine/chemo class mappings) - prohibited by governance.",
            "Test-row fitting / transductive model fitting on test features (h081 student, prior_records check) - prohibited and removed in LB 0.74 [goodpjw2008] edits.",
            "Using PriorMED linked response/reason fields (public `pd`, last response/reason) contrary to P3 complete linked-field exclusion.",
            "Runtime pip install of offline wheels, external checkpoints requires network/attachment and violates Kaggle Native Runtime First / no-install authorization.",
            "Any use of confirmation/test outcomes or public leaderboard probing as tuning feedback; any full-data 1,146 research refit; STUDYTPE routing or production study-specific calibration.",
        ],
    }
    return {
        "schema_version": "m30-public-methodology-audit-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "notebooks": per_notebook,
        "missing_expected_notebook": MISSING_EXPECTED,
        "technique_categories": technique_categories,
        "progression_free_time_source_verification": {
            "source_files": [
                {"path": "other/23-recipe73.ipynb", "sha256": present["recipe73"]["sha256"], "location": "cell 2 embedded public_recipe73 module: rmst_targets + ProgressionFreeTime + time_tables"},
                {"path": "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb", "sha256": present["no_test_row_fits_lb074"]["sha256"], "location": "cell 26 ProgressionFreeTime + time_tables"},
            ],
            "landmark_day": 99.0,
            "horizons_days": [365.0, 730.0, 1095.0],
            "target_formula": "t=max(PROGRESSDAY-99,0); e=PROGRESS bool; when=unique(t[e]); risk/fails vectorized KM; Y_i(h)=(n*RMST_full(h)-(n-1)*RMST_without_i(h))/h; no clipping",
            "preprocessing": {
                "support": "X.columns[(X.nunique() > 1) & (X.notna().mean() >= 0.15)]",
                "clip_quantiles": [0.01, 0.99],
                "imputation": "median",
                "standardization": "pandas mean and std (ddof=1), zero std -> 1",
                "final_fill": "fillna(0) after standardization",
                "finite_protection_in_public_source": "Not explicit; M30 adds finite-value guard (replace non-finite with NaN before stats; fail closed if still non-finite).",
            },
            "regressors_verified": {
                "Ridge": {"alpha": 25.0},
                "ExtraTreesRegressor": {"n_estimators": 160, "min_samples_leaf": 10, "max_features": 0.7, "random_state": "19 + horizon_index"},
                "HistGradientBoostingRegressor": {"max_iter": 130, "max_leaf_nodes": 7, "min_samples_leaf": 25, "learning_rate": 0.04, "l2_regularization": 7.0, "random_state": "19 + horizon_index"},
                "SVR": {"C": 0.35, "epsilon": 0.12},
            },
            "public_risk_definition": "mean over 12 of rank01(-model.predict(scaled_features)); higher risk = earlier progression; within-batch ranks are transductive.",
            "m30_inductive_replacement": "Same 12 regressors on training-only features; per-regressor training-reference step ECDF midrank of -prediction from inner cross-fitted outer-training OOF predictions; apply unchanged to validation; equal-weight arithmetic mean or probit aggregation; final training-reference component ECDF for ensemble-compatible scale.",
        },
        "m30_source_usage_statement": "M30 independently reimplemented only the verified statistical methodology; no third-party source code, checkpoints, weights or outputs were imported, executed or committed. The unavailable two-study LB 0.71 notebook was not reconstructed.",
    }


DIFFERENCE_MATRIX_ROWS = [
    {
        "technique_id": "R01_MULTI_HORIZON_KM_JACKKNIFE_RMST",
        "technique": "Multi-horizon Kaplan-Meier jackknife RMST pseudo-observation regression (365/730/1095 days)",
        "source_notebooks": "recipe73 ProgressionFreeTime; no-test-row-fits LB 0.74 cell 26",
        "public_implementation_evidence": "rmst_targets(T,E,horizons=(365,730,1095)): landmark-relative t=max(T-99,0), Y_i(h)=(n*RMST_full-(n-1)*RMST_without)/h, unclipped; 12 regressors across 3 horizons.",
        "historical_project_evidence": "M8A/M9 used training-only KM jackknife RMST pseudo-observations at 365/730/1095 with TabICLv2; M13 used pseudo-RMST730 XGBoost; M9.4 used TabICL RMST730. None combined 4 regressor families x 3 horizons as 12-model average.",
        "comparison_status": "MATERIALLY_DIFFERENT",
        "rationale": "Same verified pseudo-observation target family is prior tested, but the complete multi-horizon 12-regressor equal-weight heterogeneous reconstruction was not evaluated; historical single-model negative results do not directly apply to this reconstructed architecture.",
        "m30_treatment": "Primary independent reconstruction on F1/F2/F3 across 15 frozen folds with inner cross-fitted ECDF references and fixed probes.",
    },
    {
        "technique_id": "R02_HETEROGENEOUS_4_FAMILY_REGRESSION_ENSEMBLE",
        "technique": "Equal-weight heterogeneous regression ensemble Ridge + ExtraTrees + HistGradientBoosting + SVR averaged across 3 RMST horizons",
        "source_notebooks": "recipe73; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "ProgressionFreeTime builds 12 models = 4 estimators per horizon and averages rank01(-prediction) equally; no fitted ensemble weights.",
        "historical_project_evidence": "M7/K03/M9/M13/M15/M16.2 tested AFT/Cox/ranking/foundation/tree/kernel/stacking ensembles, not this four-regressor multi-horizon RMST ensemble.",
        "comparison_status": "GENUINELY_NEW",
        "rationale": "Estimator family pairings, survival-pseudo target and equal-weight aggregation combination are new to project research.",
        "m30_treatment": "Locked primary candidates RMST12_COMPACT/TRANSFER/PUBLIC_SAFE and fixed 0.75/0.25 reference ensembles; no weight or topology search.",
    },
    {
        "technique_id": "R03_SVR_KERNEL_REGRESSION_ON_RMST",
        "technique": "Nonlinear RBF kernel SVR regression (C=0.35, epsilon=0.12) on RMST pseudo-observations",
        "source_notebooks": "recipe73; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "SVR(C=0.35, epsilon=0.12).fit(Z, target) per horizon; RBF kernel default.",
        "historical_project_evidence": "M16.2 tested polynomial/RBF/additive kernel Cox and pairwise ranking with rank-Gaussian preprocessing (negative screening); never SVR regression on RMST pseudo-observations.",
        "comparison_status": "GENUINELY_NEW",
        "rationale": "Different estimator loss (epsilon-insensitive regression), target (RMST pseudo-observations) and risk conversion than M16.2 kernel survival rankers.",
        "m30_treatment": "Included exactly with source hyperparameters in all 3 feature representations; component diagnostics only, no post-hoc selection.",
    },
    {
        "technique_id": "R04_EXTRATREES_REGRESSION_ON_RMST",
        "technique": "ExtraTreesRegressor on RMST pseudo-observations",
        "source_notebooks": "recipe73; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "ExtraTreesRegressor(160, min_samples_leaf=10, max_features=0.7, random_state=19+j, n_jobs=THREADS) on RMST targets.",
        "historical_project_evidence": "M9.3 used scikit-survival ExtraSurvivalTrees and RandomSurvivalForest on survival outcomes; M16.2 used martingale-residual XGBoost; recipe73's earlier ETMart used martingale residual; no ExtraTrees regression on KM RMST pseudo-observations was tested.",
        "comparison_status": "MATERIALLY_DIFFERENT",
        "rationale": "Tree family previously tested, but target, loss and estimator implementation differ materially.",
        "m30_treatment": "Included exactly with source settings; no horizon/seed search.",
    },
    {
        "technique_id": "R05_HIST_GRADIENT_BOOSTING_REGRESSION",
        "technique": "Histogram gradient boosting regression on RMST pseudo-observations",
        "source_notebooks": "recipe73; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=7, min_samples_leaf=25, learning_rate=0.04, l2_regularization=7.0, random_state=19+j).",
        "historical_project_evidence": "Project used XGBoost survival/AFT/Cox and CatBoost; HistGradientBoostingRegressor never appeared in locked panels (only public notebooks / M18D audit mention).",
        "comparison_status": "GENUINELY_NEW",
        "rationale": "Different histogram tree implementation, regularization and RMST regression target; not previously evaluated.",
        "m30_treatment": "Included exactly with source settings in all 3 representations.",
    },
    {
        "technique_id": "R06_GAUSSIAN_PROBIT_RANK_AGGREGATION",
        "technique": "Gaussian/probit aggregation of normalized risk rankings with finite endpoint protection",
        "source_notebooks": "recipe73/0.74 probit() and scores_of() normal scores; public blends",
        "public_implementation_evidence": "probit()/scores_of apply ndtri to within-batch rank percentiles clipped at 1e-4 and combine normal scores with fixed weights.",
        "historical_project_evidence": "M23 tested Gaussian quantile normalization (N04, epsilon=0.5/(n+1)) and ECDF/continuous/step references; M16.2 used rank-Gaussian preprocessing; M27A diagnostic averaged probit-rank baseline. Not equal-weight probit aggregation of 12 RMST normalized risk ranks with folding references.",
        "comparison_status": "PARTIALLY_PREVIOUSLY_TESTED",
        "rationale": "Gaussian/probit normalization and rank transforms were tested as preprocessing/normalization mechanisms, but not as this fixed equal-weight component aggregation with explicit training-reference ECDF and deterministic epsilon=1e-4 endpoint protection.",
        "m30_treatment": "Locked diagnostic RMST12_PUBLIC_SAFE_PROBIT vs arithmetic-mean RMST12_PUBLIC_SAFE; no fitted weights.",
    },
    {
        "technique_id": "R07_PUBLIC_PHYSIOLOGY_FEATURE_ENGINEERING",
        "technique": "Public physiological summaries and derived measures (early/late/change pulse, arterial, shock, BMI, QTc, pooled rate)",
        "source_notebooks": "recipe73 physiology_table; no-test-row-fits LB 0.74 cell 26",
        "public_implementation_evidence": "Windows days [-45,14] and [56,99] medians for pulse=SYSBP-DIABP, arterial=(SYSBP+2*DIABP)/3, shock=HRTRATE/SYSBP, BMI with height 125-215, QTc with QT/RR bounds/fallback, pooled VS+ECG HR 35-180; change=late-early.",
        "historical_project_evidence": "M5/M8C4/M12C/M22 tested accepted transfer vital/ECG features with baseline<=0 and latest<=99 windows, slopes, BMI, pulse pressure, QTc values; these public windows/formulas/derived indices differ materially.",
        "comparison_status": "MATERIALLY_DIFFERENT",
        "rationale": "Same clinical domains, but different time windows, transformations and derived ratios; public source formulas were not previously locked as F3.",
        "m30_treatment": "Independently reconstructed in F3_PUBLIC_REFERENCE_SAFE under Day-99/P3 rules; documented in feature manifest.",
    },
    {
        "technique_id": "R08_PUBLIC_LANDMARK_QOL_ECOG_PRIOR_FEATURES",
        "technique": "Public landmark scaled ECOG/QoL burden, weight change and prior-treatment aggregates",
        "source_notebooks": "recipe73 landmark_table; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "Scaled ECOG/4 and direction-scaled QoL scores base/last/change, burden mean, weight change, prior flag/class count/free log-years; `pd` uses linked PTMEDREAS/PTMEDBRESP.",
        "historical_project_evidence": "M5/M25R2/M27B/M28/M29 tested accepted longitudinal/prior P3 representations with different definitions and complete linked-field exclusion; public `pd` conflicts with P3.",
        "comparison_status": "PARTIALLY_PREVIOUSLY_TESTED",
        "rationale": "Related features are historically represented in F2, but public landmark windows/scalings and linked-field `pd` require exclusions/reconstruction.",
        "m30_treatment": "F3 independently reconstructs 30 safe features; linked `pd` excluded under P3; public physiology union used for all patients.",
    },
    {
        "technique_id": "R09_COMPACT_30_REPRESENTATION",
        "technique": "Accepted compact 30 clinical_baseline + ECOG representation",
        "source_notebooks": "Not external; accepted project representation",
        "public_implementation_evidence": "Not a public-feature reconstruction; locked project comparator representation.",
        "historical_project_evidence": "M5/M6/M21/M22/M27B/M29/K01-K06 exact compact 30 predecessor and neutral 26 variant extensively evaluated.",
        "comparison_status": "EXACTLY_PREVIOUSLY_TESTED",
        "rationale": "Representation identity is unchanged; M30 only uses it as a new RMST12 input space.",
        "m30_treatment": "F1_COMPACT locked 30 columns from m28 context with exact column verification.",
    },
    {
        "technique_id": "R10_SHARED_TRANSFER_146_P3_REPRESENTATION",
        "technique": "Accepted F_SHARED_TRANSFER_V2 extended 146-feature representation under P3",
        "source_notebooks": "Not external; accepted project representation",
        "public_implementation_evidence": "Not public; accepted M25R2/M27B transfer contract.",
        "historical_project_evidence": "M5/M7/M8C/M12C/M19-M29/K05_P3 repeatedly evaluated extended transfer representation.",
        "comparison_status": "EXACTLY_PREVIOUSLY_TESTED",
        "rationale": "Feature representation is exactly accepted; combination with RMST12 is new but representation itself not.",
        "m30_treatment": "F2_SHARED_TRANSFER 146 columns from P3 context frames.",
    },
    {
        "technique_id": "R11_STUDY_SPECIFIC_PREDICTION_ROUTING",
        "technique": "Study-specific trial/registry feature tables, weights and prediction architectures",
        "source_notebooks": "recipe73; second-opinion; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "STUDYTYPE grouping with separate trial/registry weight dictionaries and time_tables views; trial live solver and registry pull; final capped study-specific shifts.",
        "historical_project_evidence": "M15 registry-specialization design-only not triggered; governance forbids STUDYTPE predictors/router and public-board-derived routing; M29 treatment-conditioned regimes differ from study-type routing.",
        "comparison_status": "PROHIBITED",
        "rationale": "Production study-specific routing and leaderboard-derived study weights violate current governance; M30 must not implement it.",
        "m30_treatment": "Rejected; unified non-study-specific F1/F2/F3 features and models for all patients; no STUDYTYPE predictor or routing.",
    },
    {
        "technique_id": "R12_PUBLIC_LEADERBOARD_SOLVED_WEIGHTS",
        "technique": "Public-leaderboard-solved weights, negative coefficients and published weight dictionaries",
        "source_notebooks": "recipe73 RESOLVED; second-opinion WEIGHTS/L26_SCORES; LB 0.74 CORE_WEIGHTS/G_STEP",
        "public_implementation_evidence": "Weights fitted to public score history/order constraints; negative coefficients explicitly retained; author warns of public overfit.",
        "historical_project_evidence": "M18D audit found FAIL_PROJECT_GOVERNANCE; project ADRs forbid leaderboard tuning; all M29 campaigns used fixed equal/predeclared weights only.",
        "comparison_status": "PROHIBITED",
        "rationale": "Directly uses public leaderboard as optimization target; would invalidate local validation and competition integrity.",
        "m30_treatment": "Rejected; fixed equal 12-regressor mean/probit and fixed 0.75/0.25 reference ensembles only.",
    },
    {
        "technique_id": "R13_TRANSDUCTIVE_TEST_BATCH_RANK_NORMALIZATION",
        "technique": "Within-test-study rank01 normalization and test-cohort percentile features",
        "source_notebooks": "recipe73/0.74 rank01, probit, domain_pair_table rank(pct=True)",
        "public_implementation_evidence": "rank01 applied per prediction batch; ProgressionFreeTime final risk averages within-batch rank01(-pred); domain_pair_table percentile ranks on current cohort.",
        "historical_project_evidence": "Existing inductive governance requires training-reference normalization fitted on outer training only and batch-composition invariance; M18D audit rejected test-cohort percentiles; M23/M9.1 tested training-reference ECDF.",
        "comparison_status": "PROHIBITED",
        "rationale": "Transductive batch ranks violate inductive inference and batch-composition invariance; M30 replaces with training-reference ECDF.",
        "m30_treatment": "Not reproduced; inductive training-reference step ECDF per regressor and component with row-order/batch invariance tests.",
    },
    {
        "technique_id": "R14_TEST_ROW_FITTING_STUDENTS",
        "technique": "Test-row fitted ridge students (h081 view-blind student, prior_records check)",
        "source_notebooks": "second-opinion cells 32-33; removed in no-test-row-fits LB 0.74 ([goodpjw2008])",
        "public_implementation_evidence": "h081_student fits ridge models and permutation tests on hidden trial rows; prior_records fits on test PriorMED counts; LB0.74 explicitly removes both.",
        "historical_project_evidence": "M18D audit flagged test-time fitting/transduction; project governance forbids test fitting and hidden-test access.",
        "comparison_status": "PROHIBITED",
        "rationale": "Uses unlabeled hidden test feature rows to fit models at prediction time; prohibited and not reproducible in frozen research.",
        "m30_treatment": "Excluded entirely; only training-fold fitted models with frozen inference.",
    },
    {
        "technique_id": "R15_MASKED_CODE_IDENTITY_INFERENCE",
        "technique": "Masked-code clinical identity inference (METALOC/RECSTATUS/PTMEDNAM) and derived composites",
        "source_notebooks": "second-opinion; recipe73/0.74 recipes",
        "public_implementation_evidence": "M18D audit found liver=METALOC4, bone=METALOC2, visceral sums, PR/ER from RECSTATUS gaps, endocrine/chemo PTMEDNAM class mappings in public recipes.",
        "historical_project_evidence": "AGENTS.md, M12A.1 erratum and governance prohibit masked identity inference; M12A/M12C explicitly excluded such mappings.",
        "comparison_status": "PROHIBITED",
        "rationale": "Violates privacy/masked-code governance and could create unsupported semantics.",
        "m30_treatment": "Excluded; masked slots retained only as opaque documented columns/aggregates without identity inference.",
    },
    {
        "technique_id": "R16_EXTERNAL_PRETRAINED_MODELS_AND_RUNTIME_INSTALL",
        "technique": "TabPFN v2 / SurvivalPFN / CatBoost / torch model dependencies and runtime pip wheel install",
        "source_notebooks": "recipe73; second-opinion; no-test-row-fits LB 0.74",
        "public_implementation_evidence": "External model checkpoints/wheels attached; embedded module runs pip install --no-index --no-deps offline wheels; torch/CatBoost imports.",
        "historical_project_evidence": "TabPFN v2 blocked pending license approval; SurvivalPFN/TabICLv2 evaluated negative in M8A/M8B; CatBoost absent from authorized main CPU environment; runtime install prohibited by Kaggle Native Runtime First policy.",
        "comparison_status": "INCOMPATIBLE",
        "rationale": "Licensing, dependency installation and environment expansion outside current authorization; no new dependencies allowed.",
        "m30_treatment": "No external models or installation; existing local sklearn 1.8.0 worker from ignored M8A env used without modification or torch import; if missing, rows marked unavailable.",
    },
    {
        "technique_id": "R17_M16_2_APPROXIMATED_PUBLIC_KERNEL_RECIPES",
        "technique": "M16.2 approximated public polynomial/RBF/additive kernel and opposition-rank recipe components",
        "source_notebooks": "second-opinion public kernel/ranking/blend components",
        "public_implementation_evidence": "Public uses multiple kernel families, bagging/probit ensemble, CatBoost survival models and various fixed blends not reproduced verbatim.",
        "historical_project_evidence": "M16.2 independently specified polynomial/RBF/additive kernel Cox/ranking, rank-Gaussian preprocessing, opponent Cox and martingale XGBoost; not exact reconstruction of public recipe code/hyperparameters/ensembles; negative screening applies to M16.2 implementations only.",
        "comparison_status": "INSUFFICIENT_EVIDENCE",
        "rationale": "Exact public implementation was not faithfully reconstructed; historical M16.2 negative result cannot settle the exact public recipe hypothesis, but public recipe also contains prohibited leakage/leaderboard components for many parts.",
        "m30_treatment": "No reopening of approximate kernel models; only verified ProgressionFreeTime methodology independently implemented with safe features and inductive normalization.",
    },
    {
        "technique_id": "R18_TOXICITY_SUMMARIES",
        "technique": "Public toxicity totals and sparse masked vial/slot summaries",
        "source_notebooks": "recipe73/0.74 build_features TOTALS/SPARSE; not in ProgressionFreeTime TIME_COLUMNS",
        "public_implementation_evidence": "SAECOUNT/CTCCOUNT/MHCOUNT/CMCOUNT and masked sparse slot counts; some components use slot counts/logs; no documented individual grades/onset.",
        "historical_project_evidence": "M12A.1 corrected semantics; M22 B02_BURDEN and M12C toxicity-coded blocks evaluated with mixed/negative evidence; masked detail identity inference prohibited.",
        "comparison_status": "PARTIALLY_PREVIOUSLY_TESTED",
        "rationale": "Toxicity burden is genuine documented modality previously tested in M12C/M22; public sparse masked detail usage overlaps prohibited identity-inference risk; ProgressionFreeTime does not use it.",
        "m30_treatment": "Assessed but not added to F3 (source ProgressionFreeTime contract has no toxicity inputs); F2 retains accepted P3/ B02/ toxicity only where already in transfer; toxicity stresses legitimate no-ops for F3.",
    },
    {
        "technique_id": "R19_EXPLICIT_CLINICAL_INTERACTIONS",
        "technique": "Explicit public probit-table documented clinical interactions",
        "source_notebooks": "recipe73/0.74 probit_table; not in ProgressionFreeTime TIME_COLUMNS",
        "public_implementation_evidence": "Products such as p_age_x_meno, p_pulse_pressure_over_age, p_ecog_x_shock, p_high_grade_x_pm_rec, q_ecog_x_symp/q_ecog_x_res; some use P3-linked prior response/reason.",
        "historical_project_evidence": "M12C tested 10 fixed clinically motivated interactions; M22 B02 interactions tested; not exact public interaction set and linked-field ones excluded under P3.",
        "comparison_status": "PARTIALLY_PREVIOUSLY_TESTED",
        "rationale": "Interactions have been tested in other feature sets, but exact public products include P3-linked fields and are outside ProgressionFreeTime.",
        "m30_treatment": "Assessed in audit/manifest; excluded from F3 to preserve verified ProgressionFreeTime source contract and P3; no new interaction search.",
    },
    {
        "technique_id": "R20_PUBLIC_RMST12_PREPROCESSING_CONTRACT",
        "technique": "15% nonmissing support, non-constant filter, 1st/99th clip, median imputation, standardization, finite protection",
        "source_notebooks": "recipe73 ProgressionFreeTime.learn/scaled; no-test-row-fits LB 0.74 cell 26",
        "public_implementation_evidence": "X.columns[(X.nunique()>1)&(X.notna().mean()>=0.15)]; quantile(0.01/0.99) clip; median fill; mean/std; std 0->1; fillna(0); no explicit inf guard.",
        "historical_project_evidence": "M5/M7/M19/M29 preprocessing used support floors 5, constant/duplicate/linear filters, median imputation, scaling; M12C etc. used winsorization options; this exact 15% RMST contract is a new combination.",
        "comparison_status": "PARTIALLY_PREVIOUSLY_TESTED",
        "rationale": "Individual preprocessing mechanisms previously tested; exact public RMST12 threshold/clip/standardization contract and cross-fitted reference layer not previously locked together.",
        "m30_treatment": "Implemented exactly source-contract in fold-local preprocessor plus finite-value guard and tests; no tuning.",
    },
]


def write_methodology_difference_matrix(repo_root: str | Path) -> Path:
    root = Path(repo_root).resolve()
    path = root / "reports/m30_methodology_difference_matrix.csv"
    fields = [
        "technique_id", "technique", "source_notebooks", "public_implementation_evidence",
        "historical_project_evidence", "comparison_status", "rationale", "m30_treatment",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in DIFFERENCE_MATRIX_ROWS:
        if row["comparison_status"] not in {
            "EXACTLY_PREVIOUSLY_TESTED", "PARTIALLY_PREVIOUSLY_TESTED",
            "MATERIALLY_DIFFERENT", "GENUINELY_NEW", "INCOMPATIBLE", "PROHIBITED",
            "INSUFFICIENT_EVIDENCE",
        }:
            raise ValueError(f"Invalid comparison status: {row['comparison_status']}")
        writer.writerow(row)
    atomic_write_text(path, buf.getvalue())
    return path


def write_stage_a_b_reports(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    inventory = build_public_notebook_inventory(root)
    audit = build_public_methodology_audit(root, inventory)
    from novartis_pfs.m30.config import atomic_write_json

    atomic_write_json(root / "reports/m30_public_notebook_inventory.json", inventory)
    atomic_write_json(root / "reports/m30_public_methodology_audit.json", audit)
    matrix_path = write_methodology_difference_matrix(root)
    return {"inventory": inventory, "audit": audit, "matrix_path": str(matrix_path)}
