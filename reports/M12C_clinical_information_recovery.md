# M12C — External Dataset Feasibility and High-Information Clinical Representation

Date: 2026-12-26 | Milestone: M12C | Status: **COMPLETE locally (exploratory research)**

- Starting checkpoint: `d2c49a5a26c5e4e3dc0fdb3ba3858f3c703cddca`
- Locked config: `configs/m12c_clinical_information_recovery.json` SHA-256 `81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40`
- Stop condition: **`M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE`**
- K03 and K04.1a remain immutable reference deployment solutions. No external-data training, GPU execution, confirmation rescoring, full-data refit, new Kaggle notebook, submission or routing deployment occurred.

## 1. M12C.0 — Bounded external E03 qualification

- Public source verified: Figshare article 13365521 (DOI 10.6084/m9.figshare.13365521.v1), public file `ctDNA and clinical dataset.xlsx`, 44,532 bytes, MD5 `9c2efba220e4fc4e5d1a1679f13aa256`, SHA-256 `43b4a60c2c2f8d17769eabdb81e1d9c3f54d3d283b6f574cd238e8f7228b03d3`, license CC0 1.0 Universal (article CC BY 4.0).
- Acquired only the explicitly public file for a private local feasibility audit stored outside tracked Git; restricted companion clinicopathological dataset not requested or acquired; no provider/organizer contact or additional agreement.
- Qualification status: **`EXTERNAL_FEASIBILITY_COMPLETE_NOT_COMPATIBLE_FOR_COMPETITION_TRAINING_OR_VALIDATION`**
- Inspected aggregate content: 45 clinical subjects; Clinical sheet has only `PFS`, `Event`, `Subtype`; 29 combined PFS events (progression OR death) and 16 censored; PFS units not documented in workbook; no separate progression vs death fields, no per-patient treatment-start/date fields; ctDNA sheet has 358 variant rows across 45 subjects (C1/C2 visits) with 44 clinical-subject key overlap; no shared baseline/ECOG/stage/prior/toxicity/medication variables beyond external subtype labels.
- Compatibility: combined PFS including death is **not** the competition documented-progression endpoint; death-to-progression recoding prohibited; Day-99 landmark eligibility unverifiable; 0 verified patients suitable for competition-endpoint training or external validation. Remains feasibility-only closed; all other external datasets blocked pending separate clearance.
- Evidence: `reports/m12c_external_asset_qualification.json`, `reports/m12c_external_schema_compatibility.json`.

## 2. M12C.1 — Feature blocks and manifest

- Corrected M12A.1 semantics used: CTCCOUNT, CTCSOC_[1-17] and CTCHLG_[1-25] are observation-window CTCAE Grade >= 3 adverse-event total and masked MedDRA SOC/HLG category counts; exact grades/onset/category identities unavailable.
- RADIOLOC documented categories: {'1': 'Lymph nodes', '2': 'Breast', '3': 'Brain', '4': 'Thorax', '5': 'Abdomen', '6': 'Other'}; no identity inference for other masked fields.
- Manifest: 362 feature definitions: base compact 30, new blocks 332.
- Block counts: {'BASE_COMPACT': 30, 'H_HISTORY_MEDICATION': 119, 'I_INTERACTIONS': 10, 'P_PRIOR_SEQUENCE': 87, 'T_TOXICITY_CODED': 95, 'T_TOXICITY_COMPACT': 21}; category counts: {'explicit_acquisition_or_documentation_sensitive': 6, 'registry_supported_documented_clinical_uncertain_trial_portability': 326, 'shared_clinical_value': 30}.
- Blocks: **T** toxicity burden (CTCAE Grade >=3 `CTCCOUNT`/`CTCSOC`/`CTCHLG`, `SAECOUNT`/`SAESOC`/`SAEHLG`, `AEACNRIB`, explicit positive-total-without-detail flags); **P** ordered prior systemic/radiotherapy/surgery representation (opaque treatment class 1-6, deterministic same-day ambiguity handling, no confirmed line numbers, documented RADIOLOC categories only); **H** supported masked MHSOC/MHHLG/CMATC slot counts beyond coarse totals, zero-support slots excluded, no code mapping; **I** 10 fixed clinically motivated cross-block interactions.
- Evidence: `reports/m12c_feature_manifest.json`, `reports/m12c_feature_support_audit.json`.

## 3. Stage A — Feature, leakage and reference verification

- Determinism/row-order/leakage/semantic checks all passed: `True` (feature builder deterministic `True`, row-order invariance `True`, forbidden feature names none, dev/confirmation overlap 0, CTC/RADIOLOC semantics verified).
- All temporal eligibility <= Day 99 inclusive; prior day >99 masked unavailable and never reconstructed; deterministic duplicate/conflict handling; missing prior record never interpreted as confirmed no prior therapy; no masked code identity mapping or outcome-dependent feature search.
- Fold-local outer-training support audit over five Stage B folds passed for all candidates; encoded features retained after support/constant/duplicate/linear-dependence filtering for every candidate (`all_candidates_have_encoded_features=true`).
- Accepted K03 reference reproduced exactly from 45 checksum-verified M7 component checkpoints + 15 K03 schedule caches: clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`, worst schedule `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`, mean schedule `0.648129485001`.
- Fixed accepted K03 component C rank-transfer fit reproduced accepted M7 component C clean predictions/training reference exactly within parity tolerance (`<=1e-9`, observed 0.0); component C used unchanged for all candidates; ensemble weights fixed one third; ECDF references fit on real outer-training predictions only.
- First outer-fold probe (fold `2027:0`, all seven candidates): wall `15.88 s`, peak RSS `501352 KiB`; target 2 GiB exceeded: `False`; hard 10 GiB ceiling exceeded: `False`.

## 4. Stage B — Exploratory screening (five repeat-2027 folds)

K03 same-fold reference primary `0.656512461210`. Stress panel: 13 frozen robustness + 6 new M12C feature-block stresses (19 robustness) + 7 frozen schedule stresses.

| Candidate | Clean primary | Δ vs K03 | Nonneg folds | Worst robustness Δ | Mean robustness Δ | Worst frozen13 Δ | Worst new-block Δ | Worst schedule Δ | Mean schedule Δ | Clean route | Robust route | Stage B pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `REF_K03_CLEAN` | 0.656512461210 | +0.000000000000 | 5/5 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | False | False | False |
| `M12C_TOXICITY_COMPACT` | 0.656641750969 | +0.000129289759 | 1/5 | -0.001841637850 | +0.000784205444 | -0.001099039805 | -0.001841637850 | +0.000370847873 | +0.000907976719 | False | False | False |
| `M12C_TOXICITY_CODED` | 0.658547211080 | +0.002034749870 | 4/5 | +0.000191576545 | +0.002577076328 | +0.001200015051 | +0.000191576545 | +0.002098373920 | +0.002743702717 | True | False | True |
| `M12C_PRIOR_SEQUENCE` | 0.655674033266 | -0.000838427944 | 3/5 | -0.017984106997 | -0.002160224400 | -0.017984106997 | -0.017984106997 | -0.000670112700 | +0.000337920226 | False | False | False |
| `M12C_HISTORY_MEDICATION` | 0.646434364247 | -0.010078096963 | 1/5 | -0.010791082490 | -0.009113861467 | -0.010791082490 | -0.010601075141 | -0.010011465832 | -0.008746806581 | False | False | False |
| `M12C_COMBINED_CLINICAL` | 0.649783484155 | -0.006728977055 | 2/5 | -0.025746378868 | -0.007412328187 | -0.025746378868 | -0.025746378868 | -0.005921758963 | -0.004783860631 | False | False | False |
| `M12C_COMBINED_INTERACTIONS` | 0.649507076517 | -0.007005384693 | 2/5 | -0.026253332468 | -0.007798333351 | -0.026253332468 | -0.026253332468 | -0.006739184014 | -0.005618240159 | False | False | False |

- Stage B conclusion: Stage B passed candidate(s): M12C_TOXICITY_CODED
- Stage C activated: **True**.
- New feature-block stress outcomes are reported separately and included in worst/mean robustness guardrails; no acquisition-pattern exploitation is promoted.
- Paired patient-level stratified bootstrap (B=2000, seed=3201, fixed OOF, common weights; frequencies not posterior probabilities) in `reports/m12c_stage_b_screening.json`.

## 5. Domain specialization and cross-domain robustness

- Feature categories: shared clinical-value vs registry-supported documented clinical with uncertain trial portability vs explicit acquisition/documentation-sensitive vs prohibited technical/leakage proxies (none used).
- Registry-specific specialization and feature-block stress sensitivity are reported separately from cross-domain robustness; local registry results cannot claim clinical-trial performance.
- Prospective deterministic routing (K03 unchanged for trial; separately validated registry-only architecture) remains only a prospective hypothesis; no routing notebook/deployment authorized.
- `M12C_TOXICITY_COMPACT`: clean Δ `+0.000129289759`, worst new-block stress Δ `-0.001841637850`, documentation-specialization risk flag `True` (descriptive warning only).
- `M12C_TOXICITY_CODED`: clean Δ `+0.002034749870`, worst new-block stress Δ `+0.000191576545`, documentation-specialization risk flag `False` (descriptive warning only).
- `M12C_PRIOR_SEQUENCE`: clean Δ `-0.000838427944`, worst new-block stress Δ `-0.017984106997`, documentation-specialization risk flag `False` (descriptive warning only).
- `M12C_HISTORY_MEDICATION`: clean Δ `-0.010078096963`, worst new-block stress Δ `-0.010601075141`, documentation-specialization risk flag `False` (descriptive warning only).
- `M12C_COMBINED_CLINICAL`: clean Δ `-0.006728977055`, worst new-block stress Δ `-0.025746378868`, documentation-specialization risk flag `False` (descriptive warning only).
- `M12C_COMBINED_INTERACTIONS`: clean Δ `-0.007005384693`, worst new-block stress Δ `-0.026253332468`, documentation-specialization risk flag `False` (descriptive warning only).

## 6. Stage C — Full repeated validation status

- Stage C activated for: M12C_TOXICITY_CODED. All 15 frozen folds, 19 robustness + 7 schedule stresses, accepted M8C pseudo-domain diagnostics, paired bootstrap and complementarity/component importance are reported.
- `M12C_TOXICITY_CODED`: clean `0.650397909035` (Δ vs K03 `+0.000470379792`), worst robustness Δ `-0.000840838030`, mean robustness Δ `+0.000735136065`, worst schedule Δ `+0.000313488385`, pseudo-domain mean Δ `0.001203602714`, route A `False`, route B `False`.
- Component-specific importance and contribution (top features per component) and paired comparisons are in `reports/m12c_cv_results.json`; accepted pseudo-domain definitions are descriptive registry proxies only; no automatic promotion.

## 7. Complementarity

- Stage B repeat-2027 exploratory complementarity vs K03 (within-fold Spearman, pair-ranking disagreement, recovered/lost concordant-equivalent pairs, disagreement-pair concordance) is in `reports/m12c_complementarity.json`; Stage C full 15-fold complementarity is added only if activated.
- Stage C complementarity activated: `True`.

## 8. Runtime, resources and limitations

- CPU-only total campaign wall `208.53 s` (preparation `83.00 s`, Stage B `81.18 s`, Stage C `25.80 s`); peak RSS `619692 KiB` (`0.591 GiB`); first-fold probe `15.88 s` / `501352 KiB`; target 2 GiB exceeded `False`; hard 10 GiB exceeded `False`; no GPU/CUDA.
- Versions: python=3.13.7, numpy=2.5.5, pandas=2.3.3, scipy=1.18.1, xgboost=3.5.0; no new dependencies; Kaggle Install dependencies empty.
- Limitations: exploratory registry development evidence only; dependent repeated folds extensively used previously; no clinical-trial outcome validation or official combined score locally; feature-block stresses are hypothetical validation perturbations; documentation/monitoring patterns may partly drive toxicity/history/medication features; generalization claims limited; no clinical deployment/causal/treatment claim.

## 9. Decision, deliverables and next action

**Stop condition:** `M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE`
- K03/K04.1a remain immutable reference deployment solutions; no automatic promotion, external data acquisition/training, GPU research, confirmation scoring, full-data refit or notebook generation.
- Recommendation: retain K03/K04.1a; await Architect review and separate Owner authorization before any next milestone or deployment/routing action.

Deliverables: `configs/m12c_clinical_information_recovery.json`, `reports/m12c_external_asset_qualification.json`, `reports/m12c_external_schema_compatibility.json`, `reports/m12c_feature_manifest.json`, `reports/m12c_feature_support_audit.json`, `reports/m12c_stage_b_screening.json`, `reports/m12c_cv_results.json`, `reports/m12c_robustness_results.json`, `reports/m12c_domain_specialization_assessment.json`, `reports/m12c_complementarity.json`, `reports/m12c_candidate_comparison.csv`, `reports/m12c_runtime_resources.json`, `reports/M12C_clinical_information_recovery.md`.
