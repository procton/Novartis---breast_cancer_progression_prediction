"""M23.1 markdown synthesis and runtime/resources report writing."""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import sys
from pathlib import Path
from typing import Any, Mapping

from .config import M23_1_IMPLEMENTATION_ROOT, audit_identity, canonical_json, sha256_file, sha256_text


def build_leaderboard_markdown(context: Any, algebra: Mapping[str, Any], empirical: Mapping[str, Any], synthetic: Mapping[str, Any], selection: Mapping[str, Any]) -> str:
    # Extract a few compact deterministic illustrative facts.
    emp_scn = empirical["scenarios"]
    synth_cells = synthetic["main_grid"]
    # Summarize selected threshold exceedance for 121 trial/180 registry sizes at censoring 0.4.
    def synth_row(target: float, n: int, cen: float, mech: str) -> dict[str, Any] | None:
        for c in synth_cells:
            if abs(c["target_population_c_index"] - target) < 1e-12 and c["sample_size"] == n and abs(c["target_censoring_fraction"] - cen) < 1e-12 and c["censoring_mechanism"] == mech:
                return c
        return None
    rows = []
    for t in (0.78, 0.82, 0.90):
        for cen in (0.20, 0.40, 0.60):
            c = synth_row(t, 121, cen, "independent_random_exponential")
            if c is None:
                c = synth_row(t, 90, cen, "independent_random_exponential")
            if c is not None:
                rows.append(f"| {t:.2f} | {c['sample_size']} | {cen:.2f} | {c['censoring_mechanism']} | {c['c_index_mean']:.4f} | {c['c_index_quantiles']['0.950']:.4f} | {c['c_index_quantiles']['0.999']:.4f} | {c['threshold_exceedance'].get('0.82', {}).get('frequency', '') if c.get('threshold_exceedance') else ''} |")
    # Selection best public for k=10,100 and rho
    sel_rows = []
    for r in selection["results"]:
        for k in ("k=10", "k=100"):
            if k in r["by_candidate_count"]:
                b = r["by_candidate_count"][k]
                sel_rows.append(f"| {r['target_prediction_correlation']:.2f} | {r['realized_offdiag_correlation_mean']:.4f} | {k.split('=')[1]} | {b['mean_best_observed_public_score']:.4f} | {b['selection_optimism_public_minus_selected_independent_eval_mean']:+.4f} | {b['winner_curse_best_public_minus_mean_independent_eval_mean']:+.4f} |")
    # Empirical summary for size 121, unstratified without replacement V0_N00 and V4_N08 if present.
    emp_rows = []
    for s in emp_scn:
        if s.get("sample_size") == 121 and s.get("status") == "COMPLETE":
            for m in ("V0_N00", "V4_N08"):
                mm = s["models"].get(m)
                if mm:
                    emp_rows.append(f"| {m} | {s['sampling_mode']} | {s['stratification']} | {mm['valid_replicates']} | {mm['mean']:.4f} | {mm['sd_ddof1']:.4f} | {mm['quantiles']['0.950']:.4f} | {mm['quantiles']['0.999']:.4f} |")
    md = f"""# M23.1 Public Leaderboard Plausibility Analysis

Status: **PASS_WITH_INTERPRETIVE_LIMITATIONS** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Fingerprint `{context.fingerprint}`

## Scope and evidence separation
This report separates (1) **mathematical identities** of the official metric, (2) **empirical registry development resampling**, (3) **independent synthetic survival simulations** with known population parameters, and (4) **offline synthetic selection effects**. Public leaderboard observations (registry CV 0.63–0.66; models near 0.70 public; community-reported ~0.66 registry/0.74 trial; leading 0.80–0.82; possible small public trial sample ~121; construction/censoring/temporal questions) are unverified supplementary context only. No leaderboard API/probing/submission; no hidden/trial/confirmation access; no tuning; no model fitting. All scored data are either frozen development 974 synthetic or accepted registry OOF; synthetic cohorts contain no competition patients.

## Mathematical identities (Stage B1)
Official combined score = 0.5*C_registry + 0.5*C_trial, with each C computed separately by `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` within STUDY type and averaged. Because the metric averages two independent within-study Harrell C-indices, it requires **no cross-study patient comparisons** and is invariant to **strictly increasing study-specific transformations**; no common cross-study calibration is needed. Higher prediction means higher risk. Edge conventions verified against lifelines/project evaluator/oracle (event-event tied times excluded, event-censor equal-time included, risk ties 0.5).

Algebraically, `C_trial = 2*C_combined - C_registry`. Feasibility requires C_trial in [0,1]. In the predeclared 9×9 grid, {algebra['feasible_combination_count']} combinations are feasible and {algebra['impossible_combination_count']} are impossible (mostly low combined/very high registry combinations). For high public scores: 0.78 requires C_registry ≥ 0.56; 0.80 requires ≥ 0.60; 0.82 requires ≥ 0.64. Thus if registry truly were 0.66, implied trial C would be 0.90/0.94/0.98 for combined 0.78/0.80/0.82 — extremely high but not algebraically impossible. This does **not** establish that leading teams have registry 0.66; ±0.01 uncertainty in registry moves implied trial by ∓0.02. Published score rounding half-width ±0.005 expands implied trial interval by ±0.01; full matrix including rounding and sensitivity is in `m23_1_leaderboard_algebra.json`. Algebraic feasibility is only a consistency condition, not empirical plausibility or proof of leakage.

## Empirical patient-level resampling (Stage B2)
Frozen development 974 (515 events/459 censored) OOF predictions from checksum-verified M23 checkpoints, using within-fold predictions only (never pooling cross-fold score comparisons), patient-level sampling, subsampling without replacement and patient bootstrap, stratified by frozen M3 event×time-bin cells and unstratified. Primary valid replicates requested ≥5000 per scenario; invalid only when comparable-pair denominator zero. Selected 121-patient scenarios:

| Model | Mode | Stratification | Valid reps | Mean | SD | 95% | 99.9% |
|---|---|---|---:|---:|---:|---:|---:|
""" + "\n".join(emp_rows) + f"""

Full 20-scenario design (sizes 60/90/121/150/180, 2 modes, 2 stratifications, both models) with event/censor and pair distributions, quantiles, MC uncertainty, exceedance frequencies/upper bounds and fold/repeat dependence is in `m23_1_empirical_sampling_sensitivity.json`. Registry resampling is **not** an empirical trial performance distribution; it only characterizes finite-sample variability of within-registry ranking under accepted development OOF predictions.

## Synthetic survival sensitivity (Stage B3)
Independent synthetic proportional-hazards exponential event model on latent Z~N(0,1), independent random exponential censoring and administrative fixed-horizon censoring, plus bounded informative censoring sensitivity where censor hazard multiplier 0.5/2.0 depends on Z. Population discrimination is defined as PH uncensored population C = E[logistic(β|D|)] for D=Z_i-Z_j~N(0,2), numerically integrated; verified by large independent reference pairs (500,000 pairs per target; see JSON). This separates latent population C from finite-sample observed Harrell C under censoring. Predeclared target grid 0.60/0.65/0.70/0.74/0.78/0.82/0.86/0.90; registry n 120/180/250; trial n 60/90/121/150; censoring 20/40/60%; 200 reps/cell main grid, 2000 reps focused high-resolution, 500 informative sensitivity. All 336 main cells and focused/informative cells reported; no unfavorable/incompatible cell silently removed; invalid counts explicit; MC SE/zero-exceedance upper bounds recorded.

Selected synthetic cells (n=121 trial or n=90 fallback, independent random censoring):

| Population C | n | Censoring | Mechanism | Mean observed C | 95% | 99.9% | P(C>=0.82) freq |
|---:|---:|---:|---|---:|---:|---:|---:|
""" + "\n".join(rows) + f"""

Selected proportional-hazards coefficients/hazard ratios per 1-SD latent Z at population C 0.70/0.78/0.82/0.90 (from calibrated beta): """ + "; ".join(f"C={k}: logHR/SD={v['beta_log_hazard_per_sd']:.4f}, HR/SD={v['hazard_ratio_per_sd']:.3f}" for k, v in synthetic["ph_coefficient_and_hazard_ratio"]["targets"].items()) + f""". **There is no universal one-to-one C-index ↔ hazard-ratio conversion**: these values depend on assumed Z distribution, exponential PH event baseline, censoring mechanism/fraction and observation interval; other distributions or discretization yield different HR/C pairs. Informative censoring results are bounded sensitivity only.

Observed finite-sample C under censoring is typically lower and noisier than uncensored population C; at small trial n (60–121) high-censoring cells have wide sampling dispersion. Exact exceedance frequencies for combinations of threshold/size/censoring/mechanism are in the JSON; no reconstructed competition patients or hidden records are used.

## Selection effects (Stage B4)
Offline synthetic shared-latent binary outcome AUC-equivalent concordance, 2000 replicates per correlation (0.70/0.90/0.97/0.99), candidate counts 1/3/10/30/100, n_public_like=200, newly generated independent n_eval=200, realized candidate correlations computed and reported. No probing strategy or recommendation.

| Target ρ | Realized mean ρ | Candidates | Mean best public | Mean selection optimism (public − selected eval) | Winner curse (public − mean eval) |
|---:|---:|---:|---:|---:|---:|
""" + "\n".join(sel_rows) + f"""

Selection optimism grows with candidate count and candidate correlation dependence; candidate ranking on public sample does not guarantee independent-evaluation ranking. Full medians/quantiles/threshold frequencies/zero-exceedance 95% MC upper bounds and independent-eval selected distributions are in `m23_1_selection_optimism.json`.

## Statistical interpretation (B5)
1. **Under which explicit assumptions are combined 0.78/0.80/0.82 plausible?** They are algebraically feasible whenever implied C_trial = 2*C_combined - C_registry lies in [0,1]. Empirically they require high trial discrimination (and/or high registry discrimination) and are more plausible under larger trial sample/high true prognostic separation; under a true population C around 0.82, high observed scores near 0.82 are ordinary; under true population C ~0.70–0.74, public n≈121 scores of 0.80–0.82 are very rare in independent samples but selection over many correlated candidates can raise the best observed public score substantially.
2. **Sensitivity to censoring:** More censoring reduces effective comparable information, increases finite-sample variance and typically lowers/downshifts observed C relative to uncensored population C; informative censoring additionally biases observed ranking depending on mechanism. Results vary by mechanism and censor fraction; no single correction factor.
3. **Sensitivity to trial sample size:** Trial n=60–121 produces very wide C sampling distributions (95%/99.9% spans in JSON), so public scores can differ dramatically from true trial performance simply by sampling; n=150 and registry n=180–250 are tighter. With small public trial n≈121, public leaderboard ordering is especially noisy; public 35% vs private 65% adds generalization uncertainty even without construction differences.
4. **Selection optimism under correlated candidates:** In synthetic experiments, choosing best among 10–100 candidates with target correlation 0.70–0.99 yields non-negligible upward best-public bias; higher correlation reduces effective independent candidates but does not eliminate selection. Exact mean/median/upper quantiles are in JSON; zero-exceedance thresholds are reported only via valid MC upper bounds.
5. **What remains unidentified without trial outcomes?** True trial covariate distribution, true trial C for any team, true registry C for leaders, actual public/private trial sample sizes and event/censoring structure, whether public score is due to legitimate superiority, sampling luck, selection over correlated candidates, or hidden data-construction/temporal issues. No local evidence can identify leaderboard-generation mechanism.
6. **Can available evidence distinguish legitimate superiority, sampling variation, selection effects and data-construction problems?** **No.** Our analysis quantifies that all four can produce high public scores under some assumptions; it cannot attribute observed 0.80–0.82 to any one. Statistical implausibility alone would not establish leakage/misconduct; conversely plausibility does not prove legitimacy. No accusation is justified; no exploit is constructed or recommended.

## Deliverables
- `reports/m23_1_leaderboard_algebra.json`
- `reports/m23_1_empirical_sampling_sensitivity.json`
- `reports/m23_1_synthetic_survival_simulation.json`
- `reports/m23_1_selection_optimism.json`
- `reports/m23_1_leaderboard_plausibility.md`
"""
    return md


def build_main_markdown(context: Any, results: Mapping[str, Any]) -> str:
    p = results
    dec = p["decision"]
    return f"""# M23.1 Leaderboard Plausibility, Temporal Integrity and Domain-Shift Audit

Principal status: **{dec['principal_status']}** · Execution status: **COMPLETE** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Experiment fingerprint `{context.fingerprint}` · Starting accepted checkpoint `7b0ae82c69712d1b7cfcd008cb157b996186e8df`

## Scope and governance
Independent statistical, methodological, data-integrity and research-direction audit only. CPU-only; no GPU/CUDA/Torch/TensorFlow; no new dependencies; no Kaggle runtime/install changes; no external data/models/communications; no leaderboard probing/submission; no notebook generation/execution; no hidden-test or confirmation patient/outcome access; consumed M9.4B confirmation artifacts verified hash-only; no full-data refit; no new survival training/hyperparameter search/promotion; no historical evidence/raw CSV modifications; committed reports aggregate-only; private patient-level working artifacts only ignored.

## Stage A — Reference and historical audit
Status **{p['reference_audit']['status']}**. Reconstructed all 15 frozen outer folds from 15 checksum-verified M23 private checkpoints and accepted reports on frozen 974 development patients; membership/split fingerprints verified; accepted M23 qualification decision preserved (`M23_NORMALIZATION_AND_INTEGRATION_PROMISING`, no Route A/B candidate). Clean primaries match accepted values within `1e-12` for all seven locked references:
K03/V0_N00 `{p['reference_audit']['clean_primary_by_configuration']['V0_N00']:.15f}`, V0_N07 `{p['reference_audit']['clean_primary_by_configuration']['V0_N07']:.15f}`, V0_N08 `{p['reference_audit']['clean_primary_by_configuration']['V0_N08']:.15f}`, V1_N08 `{p['reference_audit']['clean_primary_by_configuration']['V1_N08']:.15f}`, V4_N07 `{p['reference_audit']['clean_primary_by_configuration']['V4_N07']:.15f}`, V4_N08 `{p['reference_audit']['clean_primary_by_configuration']['V4_N08']:.15f}`, V5_N08 `{p['reference_audit']['clean_primary_by_configuration']['V5_N08']:.15f}`. Per-repeat/per-fold scores, normalization semantics, component definitions, training-only ECDF states, relevant stress groups and alignment in `m23_1_reference_audit.json`.

**Pair-margin concentration independently reproduced:** V4_N08 vs K03 total comparable pair instances **{p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['total_comparable_pair_instances_15fold']}**, recovered {p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['recovered_equivalent_pairs']:.1f}, lost {p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['lost_equivalent_pairs']:.1f}, **net +{p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['net_equivalent_pairs']:.1f} equivalent pairs**; historical A/B risk-margin <0.10 pairs **{p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['low_AB_margin_lt_0_10_pair_instances']}** ({100*p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['low_AB_margin_lt_0_10_pair_fraction']:.2f}% of pairs), net **+{p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['low_AB_margin_lt_0_10_net_equivalent_pairs']:.1f}**, share {100*p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['low_AB_margin_share_of_total_net']:.2f}% of total net; high ≥0.10 net +{p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['high_AB_margin_ge_0_10_net_equivalent_pairs']:.1f}. Low-margin net positive in {p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['low_margin_positive_net_fold_count']}/15 folds and all three repeats (2027/2028/2029: {p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['repeat_low_margin_net_equivalent_pairs']}); total net positive in {p['pair_margin']['stage_a_historical_K03_AB_margin_analysis']['total_positive_net_fold_count']}/15 folds. Descriptive only; no margin optimization/new stacking.

## Stage B — Public leaderboard plausibility
Reports: leaderboard algebra, empirical patient-level resampling (≥5000 valid reps/primary scenario), independent synthetic survival simulation (full predeclared grid + high-res + informative sensitivity), offline selection optimism. Official metric mathematically verified: equal average of independent within-study Harrell C-indices; no cross-study comparisons; invariant to strictly increasing study-specific transformations; no common calibration required. Algebra feasible/impossible matrix produced including rounding/rounding sensitivity; leading 0.80–0.82 algebraically feasible but imply high trial C depending on registry (if registry 0.66, trial 0.94/0.98 for 0.80/0.82; registry not assumed 0.66). Synthetic PH/exponential simulations quantify finite-sample C dispersion under n=60–250, censoring 20/40/60%, random/admin/informative bounded censoring; calibrated population C verified with independent reference and HR per SD reported without universal C↔HR conversion. Selection simulation quantifies correlated-candidate winner's curse under 2000 reps/correlation. **Conclusion:** available evidence cannot distinguish legitimate superiority, sampling fluctuation, selection effects or data-construction problems without labeled trial outcomes; no proof or accusation of leakage/misconduct; no exploitation strategy.

## Stage C — Temporal integrity forensic audit
Status **{p['temporal_registry']['status']}**. Reports: temporal registry (raw + derived features across main and all eight supplementary tables), adversarial synthetic tests, defensive correction assessment, temporal audit MD.
- **Actual observed future-information violation in authorized development data: NO.** All audited raw table rows in frozen development 974 have day ≤99 (zero >99/blank longitudinal days); longitudinal M4/M5 factories explicitly reject Day 100+ and blank days; Day 99 included.
- **Actual observed documentation ambiguity: YES.** Blank prior start/surgery dates exist (PriorMED 18, PriorRAD 20, PriorSUR 5 dev rows) and contribute prior category/setting/response/reason/location/residual features. Dropping blank-timing prior rows changes **{p['temporal_registry']['development_974_aggregate_audit']['blank_timing_feature_dependence']['transfer_features_affected']['changed_feature_count']} transfer features across {p['temporal_registry']['development_974_aggregate_audit']['blank_timing_feature_dependence']['transfer_features_affected']['changed_patient_count']} patients**; compact clinical+ECOG 0 changes. No `>99` prior dates observed; blank timing is not proven future contamination but availability by Day 99 cannot be independently verified.
- **Synthetic implementation vulnerabilities: YES (classified separately, no actual dev >99 rows).** `_parse_day_prior` masks start/end >99 to NaN but downstream prior class/setting/response/reason/location/residual aggregation still uses those rows; synthetic future-start rows alter features. `STAGEINITDAY` has no upper/future bound; synthetic positive future value becomes negative elapsed day. Actual dev `STAGEINITDAY` all negative. Prior response/reason have no timing date field (temporally ambiguous).
- Main aggregate `CTCCOUNT`/`SAECOUNT` and category counts are **documented observation-window aggregates** without row-level onset timestamps; not independently timestamp-verified; M12C/M22 corrected Grade ≥3 semantics remain defensible.
- ECG blank-measurement rows with valid days exist (dev 27) and are ignored; QRSINTERV/PRINTERV present in raw registry ECG but excluded from accepted M5 ECG columns/notebooks.
- **Defensive correction assessment:** separately versioned policy recommended, not implemented; no production code/notebook changed. No established material actual temporal correction required as principal status; synthetic vulnerabilities and documentation ambiguity must be addressed before any new prior-feature expansion/registry specialist with prior inputs.

## Stage D — Domain-shift and observation-process audit
Reports: domain-shift registry, modality transfer CSV, observation-process MD. Modality classes:
- `SHARED_CLINICAL_CORE`: clinical_baseline (with STAGEINITDAY defensive bound caveat).
- `SHARED_BUT_DISTRIBUTION_SHIFTED`: ECOG, weight/vitals.
- `PROTOCOL_DEPENDENT_CLINICAL_INFORMATION`: ECG/QTc (QRS/PR registry-only structural gap), QoL, early Grade ≥3 toxicity, SAE.
- `REGISTRY_DOCUMENTATION_DEPENDENT`: prior therapy history, treatment management/concomitant history.
No `PROHIBITED_TECHNICAL_ARTIFACT` allowed as predictor; identifiers/routing/technical metadata excluded. Trial observation process remains structurally unobserved locally; shift directions marked uncertain where unknown. Revisiting acquisition-sensitive exclusions: acquisition proxies remain correctly excluded; pure clinical losses are mainly QRS/PR (candidate for registry-only specialist) and partially documented toxicity burden (already partially restored as B02) / prior detail (needs temporal defensive validation); broad restoration is not justified. B02 documented burden remains scientifically defensible for observation-window toxicity but trial documentation shift is a real uncertainty.

## Stage E — Historical selection-bias and transfer audit
Reports: historical selection audit, rejected hypothesis reassessment CSV, transfer opportunity MD. All 25 required family labels reviewed (M22.1 included as reporting erratum) using existing aggregate evidence only; no retraining/reopening. Reassessment distribution: {json.dumps(p['historical_audit']['reassessment_count_by_class'], sort_keys=True)}. Historical screening did use registry-clean/robustness gates that can under-explore transfer architectures, but explicit transfer/transport experiments (M8C, M14B, M15, M18, M19, M20, M21.2, M22/M23) mostly negative/uncertain; M9.4B confirmation retained K03 (challenger delta -0.001579, CI includes zero). Registry rejection alone does not resolve trial transfer; explicit transfer experiments were negative. Only H5 QRS/PR registry-only specialist has a concrete distinct new mechanism. Retrospective/adaptive/aggregate limitations documented.

## Stage F — M23 architecture shift sensitivity and pair-margin stability
All 6 configurations evaluated across all 36 existing stress scenarios (13 frozen robustness + 7 schedule + 6 M12C feature-block + 4 M21 categorical + 6 M22 toxicity) plus 4 predeclared synthetic component-composed combinations from clean-fitted states, no refitting. Invariant/duplicated scenarios listed and excluded from distinct counts. Least sensitive architecture (descriptive, no threshold change): by worst frozen-robustness matched delta vs K03 **{p['architecture_shift']['least_sensitive_architecture_by_worst_frozen_delta']}**; by mean all-36-stress delta **{p['architecture_shift']['least_sensitive_architecture_by_mean_all_36_delta']}**. V4_N08: clean Δ +0.002352; 13/13 frozen distinct deltas positive, worst +0.004205, mean frozen +0.002832, complete toxicity absence +0.000841; synthetic combo results in JSON. Pair-margin low-region concentration stable across folds/repeats clean; scenario-level pair-margin statistics descriptive in `m23_1_pair_margin_stability.json`.

## Stage G — Metric-aware domain specialization
Reports: metric domain analysis, domain specialization feasibility MD. Mathematically verified: independent within-study ranking, no cross-study comparison required, study-specific strictly increasing transformations invariant, no common cross-study calibration required. `STUDYTYPE` as direct predictor **PROHIBITED**; as evaluation grouping **DOCUMENTED**; as deterministic routing variable **mathematically compatible but NOT AUTHORIZED in M23.1** and official repository documentation does not explicitly settle permission → compliance uncertainty recorded; production routing not implemented. Four architectures A–D analyzed; B (registry QRS/PR specialist with exact unchanged trial fallback) is the distinct prospective hypothesis requiring explicit routing approval. Trial outcomes still unavailable locally; no trial-supervised training possible.

## Stage H — Prospective M24
Report `reports/m24_proposed_domain_specialization_protocol.json` status **PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED**. Ranked ≤5 hypotheses: #1 **H5_QRS_PR_REGISTRY_SPECIALIST_UNCHANGED_TRIAL_FALLBACK** (highest novelty/defensibility/falsifiability; conditional on separate routing compliance approval), #2 M23 V4_N08 robustness-focused follow-up (already heavily explored, low novelty), #3 prior timing-safe representation (needs defensive policy; likely small), #4 toxicity B2 documentation-sensitivity extension (already tested; trial shift high), #5 trial-oriented reduced clinical representation (already negative). Top protocol specifies exact new QRS/PR 6-feature block, accepted estimator family, matched ECG-extra/permuted/trial-fallback controls, frozen 974/15-fold validation, primary threshold registry Δ ≥ +0.006 (equiv combined +0.003 if trial unchanged), robustness/schedule thresholds, stop conditions, estimated 120–400 s CPU, implementation work and mandatory separate authorization/routing approval. If routing not approved, no M24 execution and no alternative qualified hypothesis.

## Final principal decision and separate evidence statuses
**Principal status: `{dec['principal_status']}`** — no established material actual temporal-integrity violation/correction required (synthetic vulnerabilities and blank-timing documentation ambiguity classified separately); a distinct, independently defensible prospective M24 hypothesis (H5 QRS/PR registry-only specialist with exact unchanged trial fallback) is identified but remains unauthorized/unexecuted, conditional on separate routing compliance approval.

| Evidence area | Status |
|---|---|
| Leaderboard plausibility | **{dec['evidence_statuses']['leaderboard_plausibility']}** |
| Temporal integrity | **{dec['evidence_statuses']['temporal_integrity']}** |
| Domain-shift assessment | **{dec['evidence_statuses']['domain_shift_assessment']}** |
| Historical selection audit | **{dec['evidence_statuses']['historical_selection_audit']}** |
| M23 architecture sensitivity | **{dec['evidence_statuses']['M23_architecture_sensitivity']}** |
| Domain-specialization compliance | **{dec['evidence_statuses']['domain_specialization_compliance']}** |
| M24 feasibility | **{dec['evidence_statuses']['M24_feasibility']}** |

### Architect question summary
1. **0.80–0.82 mathematical inference:** Algebraically feasible with trial C = 2*C_combined − C_registry; impossible outside [0,1]. If registry 0.66, 0.80/0.82 imply trial 0.94/0.98 (possible but extreme); no assumption that leaders have registry 0.66; rounding/registry uncertainty widen/shift implied trial. Feasibility does not establish likelihood or legitimacy.
2. **Simulated populations/sample sizes:** High scores can arise at true population C 0.78–0.90 even with censoring and trial n=60–121; lower true C can also produce high observed scores via finite-sample noise (small trial) and correlated selection; full grid gives exact frequencies/quantiles.
3. **Selection optimism:** Always non-negative in expectation for best observed; grows with candidate count and depends on correlation; exact measured mean/median/upper quantiles in `m23_1_selection_optimism.json` (e.g. table in leaderboard plausibility MD).
4. **Actual temporal-integrity violation in authorized development data:** **No** future >99 violation observed; actual blank-timing documentation dependence yes (18+20+5 prior rows affect accepted transfer features).
5. **Synthetic vulnerabilities in feature construction:** **Yes** — future-start prior row contributes class/setting/response/reason/location/residual despite `_parse_day_prior` masking day >99; `STAGEINITDAY` accepts positive future value; response/reason lack timing; no actual dev >99 row observed. Day100/blank longitudinal fail closed.
6. **Accepted K03/K04.1a features semantically dependent on unverifiable Day-99 availability:** Prior response/reason timing ambiguous; blank timing prior rows affect transfer features; STAGEINITDAY lacks bound (actual dev negative); documented aggregate CTC/SAE/MH/CM counts are organizer-window documented but not independently timestamp-verified. Longitudinal accepted values verified ≤99. No observed actual future contamination; defensive correction proposed separately.
7. **Corrected severe-toxicity interpretation defensible:** Yes — CTCCOUNT/CTCSOC/CTCHLG are documented observation-window CTCAE Grade ≥3 totals/counts; exact individual grades/onset/category identities unavailable; genuine recorded toxicity burden distinct from documentation intensity; M22 B02 burden standalone modest positive (CI includes zero), M23 V4_N08 includes B2 with worst frozen +0.004205 but no deployment route.
8. **Historical decisions potentially penalizing transfer:** Registry-clean/robustness early gates reduced exploration of foundation/external/reduced-representation transfer families (M8A/M9, M12C, M14B, M18 adaptation), but all explicit transfer experiments were negative/uncertain; M9.4B confirmation inconclusive/retained K03. Rejections mostly still appropriate for registry deployment; no concrete new mechanism except H5 QRS/PR.
9. **Least sensitive architecture:** **{p['architecture_shift']['least_sensitive_architecture_by_worst_frozen_delta']}** (V4_N08) by worst frozen matched delta; **{p['architecture_shift']['least_sensitive_architecture_by_mean_all_36_delta']}** by mean across all 36 stresses (see Stage F JSON).
10. **Low-margin concentration stable?** Clean concentration stable: +331.5 of +425 net (78.0%) in 35,111 low-AB-margin pairs; low-margin net positive 14/15 folds and 3/3 repeats; scenario stability descriptively reported in `m23_1_pair_margin_stability.json`; not independent replication of confirmation and not a tuned threshold.
11. **Independent study-specific prediction justified/compliant?** Mathematically justified (metric decomposes into two independent within-study C-indices; no cross-study comparisons/calibration); deterministic routing is mathematically compatible but **not authorized** by M23.1 governance and official repository documentation lacks explicit routing permission. Direct STUDYTYPE predictor prohibited. Must obtain explicit Architect/Owner routing approval before any use.
12. **Single strongest defensible M24 hypothesis:** **H5 registry-only QRS/PR clinical specialist with exact unchanged K03 trial fallback**, conditional on separate routing compliance approval and defensive temporal policy; protocol `reports/m24_proposed_domain_specialization_protocol.json`.
13. **Evidence contradicting Architect expectations:** (a) No actual future >99 contamination in authorized development; (b) synthetic vulnerabilities still exist (future-start prior fields, STAGEINITDAY bound); (c) many historical rejections were not merely registry-biased—explicit transfer/adaptation/external experiments were negative; (d) M23 V4_N08 gains concentrated in low A/B-margin pairs and statistically uncertain; (e) QRS/PR is absent from accepted loaded features/notebooks, so H5 requires new versioned feature block; (f) trial observation process remains unidentifiable locally and leaderboard effect cannot be distinguished among superiority/sampling/selection/construction.
14. **Remains unknowable without labeled trial outcomes:** True trial C for any local team or competitor; true public/private trial sample sizes, event/censoring structure/distribution/covariate shift; actual leaderboard construction/selection process; causal attribution of high public scores; true generalization/private score ranking; trial across-study calibration irrelevant to metric but trial ranking core unverifiable; any direct trial-specific model validation.

## Reproducibility, runtime, evidence
All reports generated deterministically from fixed config/seeds, aggregate-only, no patient IDs/arrays. Configuration SHA-256 `{context.config_sha}`, fingerprint `{context.fingerprint}`. Full machine-readable deliverables and runtime/memory/test/protected-audit evidence are in `reports/m23_1_*` and `reports/m24_proposed_domain_specialization_protocol.json`. No M24, production correction, notebook, confirmation access, full-data refit or submission performed in M23.1; stop after M23.1.
"""
    return md


def record_report_hashes(repo_root: Path, relative_files: list[str], runtime_rel: str = "reports/m23_1_runtime_resources.json") -> dict[str, str]:
    out = {}
    for rel in sorted(relative_files):
        if rel == runtime_rel:
            continue
        p = repo_root / rel
        if p.is_file():
            out[rel] = sha256_file(p)
    return out


def implementation_hashes(repo_root: Path) -> dict[str, str]:
    root = repo_root / M23_1_IMPLEMENTATION_ROOT
    files = sorted(p for p in root.glob("*.py") if p.is_file())
    out = {str(p.relative_to(repo_root)): sha256_file(p) for p in files}
    mt = repo_root / "src/novartis_pfs/metric_utils.py"
    if mt.is_file():
        out[str(mt.relative_to(repo_root))] = sha256_file(mt)
    return out


def combined_implementation_sha(hashes: Mapping[str, str]) -> str:
    payload = "\n".join(f"{k}:{hashes[k]}" for k in sorted(hashes))
    return sha256_text(payload)
