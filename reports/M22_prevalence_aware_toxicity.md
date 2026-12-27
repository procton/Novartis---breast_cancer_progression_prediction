# M22 — Prevalence-Aware Toxicity and Adverse Event Representation

- **Principal scientific status:** `M22_TOXICITY_REPRESENTATION_PROMISING`
- **Starting checkpoint:** `0e8e0b6a6162a49aaf0daed06894dbfcac8bf681`
- **Locked configuration:** `configs/m22_prevalence_aware_toxicity.json`
- **Config SHA-256:** `79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4`
- **Experiment fingerprint:** `8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8`
- **Date:** 2026-12-27
- **Execution completeness:** `COMPLETE`
- **Deployment disposition:** K03/K04.1a unchanged; no automatic promotion, notebook or submission

## 1. Principal scientific status

`M22_TOXICITY_REPRESENTATION_PROMISING` — No eligible ensemble passed Route A/B, but at least one representation mechanism qualified. Execution status: `COMPLETE`; thresholds frozen before survival results: `True`; thresholds changed after results: `False`; automatic promotion authorized: `False`.

## 2. Starting and final Git checkpoints

Starting checkpoint: `0e8e0b6a6162a49aaf0daed06894dbfcac8bf681`. The final commit SHA and private-origin push confirmation are recorded in the Owner completion report after report verification and atomic commit; no final commit SHA is embedded inside the committed report to avoid a circular content hash.

## 3. Locked configuration SHA-256

`configs/m22_prevalence_aware_toxicity.json` SHA-256 `79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4`; experiment fingerprint `8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8`. Configuration and decision rules were frozen before survival fitting; no retrospective threshold change was made.

## 4. Historical novelty assessment

Novelty gate: `PASS`, decision `DISTINCT_MATHEMATICAL_FORM_AND_PANEL_NOT_EQUIVALENT_TO_PRIOR_CAMPAIGNS`, equivalent historical experiment found: `False`. Matrix covers M5, M12C compact/coded, M19A, M19B, M19R H3, M21, M21.1 and M21.2. Novel mechanisms: positive-patient support threshold 10 applied separately per view for rare pooling (vs nonmissing support or unfiltered slots); support-aware log-count representation with pooled rare mass and separate rare-breadth feature (B04); within-view support-aware composition shares with pooled rare category and deterministic entropy/effective breadth/Simpson summaries (B05) and matched unpooled breadth control (B03); term-frequency-only L2-normalized per-view representation (B06) and training-only IDF-weighted variant (B07) with rare support computed as union patient count; deterministic empirical within-view composition shrinkage alpha=2.0 toward training marginal composition (B08); plus conditional baseline burden, D01 diagnostic block and six toxicity-specific stress operators. B01 is an explicitly labeled historical reproduction comparator, not novel M22 research.

## 5. Reference reproduction

Reference reconstruction status `PASS`. K03 E00 clean primary 0.649927529242; repeat-2027 0.656512461210; worst frozen S05d_longitudinal_absent 0.642222758886; mean frozen 0.647185483631; worst schedule SCHED_EARLY_FOLLOWUP_RETAINED 0.645894920163; mean schedule 0.648129485001. Component A/B/C primary concordances: A_norm 0.642879686373, B00_norm 0.641142382092, C_raw 0.629850836971, C_norm 0.629902710470. Historical M12C_TOXICITY_CODED clean 0.650397909035, B_TOX primary 0.643417613560; M19_A02 clean 0.649962037902. Historical M12C_TOXICITY_COMPACT is reported only on its five available repeat-2027 folds (mean 0.656641750969); no 15-fold evidence fabricated.

## 6. Toxicity semantic verification

CTCSOC/CTCHLG/CTCCOUNT are documented observation-window CTCAE Grade >=3 totals/category counts; SAESOC/SAEHLG/SAECOUNT are documented serious adverse-event totals/category counts. Schema-present SAEHLG_10/29/37 are parsed as zero-positive-support slots and mapped to rare pool; schema-absent SAEHLG_13/22 are never fabricated. CTC and SAE totals are never added; SOC and HLG views are never added; SOC/HLG parent-child relationships are not inferred; slot indices are not biological order; event identities/grades/onsets are never reconstructed; AEACNRIB is excluded from all new representations and retained only for exact B01 historical reproduction. Detailed aggregate verification is in `m22_toxicity_information_audit.json`.

## 7. Development-only toxicity information audit

Development patients 974 (outcome-independent audit). CTCCOUNT positive 317, zero 657, missing 0, max 7; SAECOUNT positive 149, zero 825, missing 0, max 8. CTC positive-total incomplete detail 1 (fraction 0.003155); SAE positive-total incomplete detail 14 (fraction 0.093960). Patient strata: {"both_ctc_and_sae_positive": {"fraction": 0.12320328542094455, "n_patients": 120}, "ctc_positive_only": {"fraction": 0.20225872689938398, "n_patients": 197}, "neither_documented_ctc_nor_sae_positive": {"fraction": 0.6447638603696099, "n_patients": 628}, "sae_positive_only": {"fraction": 0.029774127310061602, "n_patients": 29}, "unknown_or_incomplete_totals": {"fraction": 0.0, "n_patients": 0}}. Baseline/ECOG and acquisition documentation associations are descriptive only and never predictors.

## 8. Positive-patient support distribution

Fixed positive-patient support threshold 10. Development rare 1–4 positive columns count: 35. Per-view full-development support bins: CTCSOC: {'0': 0, '1-4': 1, '5-9': 7, '10-19': 5, '20-49': 2, '50+': 2}; CTCHLG: {'0': 0, '1-4': 9, '5-9': 6, '10-19': 8, '20-49': 1, '50+': 1}; SAESOC: {'0': 0, '1-4': 3, '5-9': 8, '10-19': 3, '20-49': 3, '50+': 0}; SAEHLG: {'0': 4, '1-4': 22, '5-9': 7, '10-19': 6, '20-49': 0, '50+': 0}. Every outer fold refits support maps, IDF, shrinkage priors, SVD and conditional models on training rows only; detailed per-slot and per-fold support is in `m22_positive_support_audit.json`.

## 9. Exact representation definitions

B02 burden: documented total, log1p, >0, >=2 per family. B03 adds unpooled breadth/concentration. B04 adds support-aware pooled log-counts, rare log1p mass and rare breadth. B05 adds pooled composition shares, rare breadth and empirical composition summaries. B06 adds per-view L2-normalized TF vectors; B07 replaces TF with training-only IDF weighted TF-IDF; B08 replaces composition shares with alpha=2.0 empirical shrinkage shares and preserves all other B05 definitions; B09 adds fixed rank-2 SVD scores to B05; B10 adds cross-fitted baseline-adjusted condition-burden residuals to B02; D01/ED01 are diagnostic-only documentation coherence controls. Complete fixed definitions and fold-specific feature vocabulary are in `m22_representation_specification.json` and `m22_feature_manifest.json`.

## 10. Numerical verification and convergence

Representation verification status `PASS`; checks passed 34/34. Synthetic verification: 23/23; real-fold adversarial isolation: 6/6. Exact original B00/K03 and historical B01/E01 reproduction passed. Fixed XGBoost Cox 100-round fits completed with fixed CPU hist backend; all model fits valid. Diagnostic SVD reconstruction and conditional Ridge convergence details are in the corresponding diagnostic reports.

## 11. Complete candidate comparison

| Candidate | Panel | Role | Clean primary | Δ vs primary ref | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Worst M21 Δ | Worst toxicity Δ | Complete tox-absent Δ | Complete detail-absent Δ | Mechanism/Route | Doc warning |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| B00_ORIGINAL | standalone_component_b | reference | 0.641142382092 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | False | False |
| B01_HISTORICAL_CODED | standalone_component_b | historical | 0.643417613560 | +0.002275231468 | +0.003368720937 | +0.002709292537 | +0.003051684563 | -0.000200983775 | +0.001832219361 | +0.002343301579 | +0.002749536841 | False | False |
| B02_BURDEN | standalone_component_b | eligible | 0.644562479938 | +0.003420097847 | +0.004130292010 | +0.004087626138 | +0.004058998553 | +0.001476227911 | +0.003420097847 | +0.001841043145 | +0.003420097847 | True | False |
| B03_BURDEN_BREADTH | standalone_component_b | eligible | 0.641652318641 | +0.000509936549 | +0.001346444604 | +0.000998629512 | +0.001054837749 | -0.001792876095 | +0.000509936549 | +0.000537884786 | +0.001382461732 | False | True |
| B04_PREVALENCE_POOL | standalone_component_b | eligible | 0.642253254832 | +0.001110872741 | +0.001217230859 | +0.001196663478 | +0.001483735261 | -0.001511466311 | +0.001377585481 | +0.002079896243 | +0.003486563931 | False | True |
| B05_COMPOSITION | standalone_component_b | eligible | 0.641387045874 | +0.000244663782 | +0.000933829107 | +0.000548320710 | +0.000598746242 | -0.001848168175 | +0.000476268717 | +0.001997059879 | +0.002871732433 | False | True |
| B06_TF_NORMALIZED | standalone_component_b | eligible | 0.640914016856 | -0.000228365236 | +0.000003925583 | +0.000170222874 | +0.000257489168 | -0.002479020378 | +0.000113587636 | +0.001695450365 | +0.002141801505 | False | False |
| B07_TFIDF | standalone_component_b | eligible | 0.640650985891 | -0.000491396201 | +0.000301805726 | +0.000018123109 | +0.000090369370 | -0.002323561581 | -0.000133285204 | +0.001527824648 | +0.001966750151 | False | False |
| B08_SHRUNK_COMPOSITION | standalone_component_b | eligible | 0.640333122846 | -0.000809259246 | +0.000337079899 | -0.000203004865 | -0.000282220979 | -0.003205785264 | -0.001267764446 | +0.001791819182 | +0.001843307987 | False | False |
| B09_SET_SVD2 | standalone_component_b | eligible | 0.641471034365 | +0.000328652274 | +0.000977240604 | +0.000449521125 | +0.000787270535 | -0.002850853112 | -0.000378979938 | +0.002163430456 | +0.002565032121 | False | True |
| B10_CONDITIONAL_BURDEN | standalone_component_b | eligible | 0.641607264538 | +0.000464882446 | +0.001351603227 | +0.001123877605 | +0.001110335621 | -0.004627852380 | +0.000464882446 | -0.000160617568 | +0.000464882446 | False | True |
| D01_DOCUMENTATION_ONLY | standalone_component_b | diagnostic | 0.643156454058 | +0.002014071966 | +0.002322712935 | +0.002107943937 | +0.002439735259 | +0.000290768464 | +0.000129701655 | +0.000068182241 | +0.001387785711 | False | False |
| E00 | ensemble | reference | 0.649927529242 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | A=;B= | False |
| E01 | ensemble | historical | 0.649962037902 | +0.000034508660 | +0.001900029791 | +0.000746936718 | +0.001021769468 | +0.000176336813 | +0.000002449526 | +0.000244310052 | +0.000392862830 | A=;B= | False |
| E02 | ensemble | eligible | 0.650394164150 | +0.000466634908 | +0.002695087467 | +0.001228321533 | +0.002009862937 | +0.000280109760 | +0.000466634908 | -0.000060218789 | +0.000466634908 | A=False;B=False | True |
| E03 | ensemble | eligible | 0.650019367449 | +0.000091838207 | +0.001218306727 | +0.000342362394 | +0.000896738498 | +0.000032052287 | +0.000035536068 | +0.000032047903 | +0.000172369751 | A=False;B=False | True |
| E04 | ensemble | eligible | 0.650166482081 | +0.000238952839 | +0.001582967082 | +0.000594327407 | +0.001087368223 | +0.000305651482 | +0.000393521386 | +0.000741200278 | +0.001056044788 | A=False;B=False | True |
| E05 | ensemble | eligible | 0.650219887494 | +0.000292358252 | +0.001471350536 | +0.000510181666 | +0.001330445964 | -0.000198610194 | +0.000301549799 | +0.000679037259 | +0.000911214200 | A=False;B=False | True |
| E06 | ensemble | eligible | 0.649585716973 | -0.000341812269 | +0.001661979397 | +0.000168925924 | +0.000692554439 | -0.000357542454 | -0.000149480356 | +0.000287372782 | +0.000743128606 | A=False;B=False | False |
| E07 | ensemble | eligible | 0.649682796553 | -0.000244732690 | +0.001740204115 | +0.000131857827 | +0.000739094445 | -0.000102304341 | +0.000028964247 | +0.000534871753 | +0.000821562979 | A=False;B=False | False |
| E08 | ensemble | eligible | 0.649944383502 | +0.000016854260 | +0.001268385503 | +0.000351421308 | +0.000950281343 | -0.000406927287 | -0.000366821165 | +0.000482769038 | +0.000658133327 | A=False;B=False | True |
| E09 | ensemble | eligible | 0.649891539759 | -0.000035989483 | +0.001263227995 | +0.000500552974 | +0.001531181875 | -0.000298299067 | -0.000022768433 | +0.000428062147 | +0.000623260840 | A=False;B=False | False |
| E10 | ensemble | eligible | 0.650696459667 | +0.000768930425 | +0.002137183702 | +0.001235953142 | +0.001669897363 | +0.000265189819 | +0.000768930425 | -0.000370121286 | +0.000768930425 | A=False;B=False | True |
| ED01 | ensemble | diagnostic | 0.650341961311 | +0.000414432069 | +0.001390324178 | +0.000693329069 | +0.001214964536 | +0.000238849429 | -0.000063766853 | -0.000314319621 | +0.000157582618 | A=;B= | False |

## 12. Matched representation effects

- `B09_SET_SVD2` minus `B00_ORIGINAL`: clean Δ +0.000328652274, folds W/L/T 8/7/0, 95% bootstrap CI [-0.005918455423, +0.006181356160], P(Δ>0) 0.5300; worst frozen Δ +0.000977240604, complete toxicity-absence Δ +0.002163430456, complete detail-absence Δ +0.002565032121.
- `B09_SET_SVD2` minus `B01_HISTORICAL_CODED`: clean Δ -0.001946579194, folds W/L/T 6/9/0, 95% bootstrap CI [-0.005225504851, +0.001262786549], P(Δ>0) 0.1140; worst frozen Δ -0.002391480333, complete toxicity-absence Δ -0.000179871123, complete detail-absence Δ -0.000184504721.
- `B09_SET_SVD2` minus `B05_COMPOSITION`: clean Δ +0.000083988492, folds W/L/T 6/9/0, 95% bootstrap CI [-0.002257394761, +0.002438008023], P(Δ>0) 0.5165; worst frozen Δ +0.000043411497, complete toxicity-absence Δ +0.000166370577, complete detail-absence Δ -0.000306700313.
- `B07_TFIDF` minus `B06_TF_NORMALIZED`: clean Δ -0.000263030965, folds W/L/T 8/7/0, 95% bootstrap CI [-0.001609642262, +0.001043898426], P(Δ>0) 0.3575; worst frozen Δ +0.000297880143, complete toxicity-absence Δ -0.000167625717, complete detail-absence Δ -0.000175051354.
- `B08_SHRUNK_COMPOSITION` minus `B05_COMPOSITION`: clean Δ -0.001053923028, folds W/L/T 7/8/0, 95% bootstrap CI [-0.002884423172, +0.000694831707], P(Δ>0) 0.1225; worst frozen Δ -0.000596749208, complete toxicity-absence Δ -0.000205240697, complete detail-absence Δ -0.001028424446.
- `B10_CONDITIONAL_BURDEN` minus `B02_BURDEN`: clean Δ -0.002955215401, folds W/L/T 6/9/0, 95% bootstrap CI [-0.007690210932, +0.002042671682], P(Δ>0) 0.1205; worst frozen Δ -0.002778688783, complete toxicity-absence Δ -0.002001660714, complete detail-absence Δ -0.002955215401.
- `B03_BURDEN_BREADTH` minus `B02_BURDEN`: clean Δ -0.002910161297, folds W/L/T 3/12/0, 95% bootstrap CI [-0.005544561868, -0.000308157584], P(Δ>0) 0.0120; worst frozen Δ -0.002783847406, complete toxicity-absence Δ -0.001303158360, complete detail-absence Δ -0.002037636115.
- `B05_COMPOSITION` minus `B04_PREVALENCE_POOL`: clean Δ -0.000866208959, folds W/L/T 7/8/0, 95% bootstrap CI [-0.003323174524, +0.001635062289], P(Δ>0) 0.2475; worst frozen Δ -0.000283401752, complete toxicity-absence Δ -0.000082836364, complete detail-absence Δ -0.000614831497.
- `B04_PREVALENCE_POOL` minus `B01_HISTORICAL_CODED`: clean Δ -0.001164358727, folds W/L/T 7/8/0, 95% bootstrap CI [-0.003832312489, +0.001355334755], P(Δ>0) 0.1890; worst frozen Δ -0.002151490079, complete toxicity-absence Δ -0.000263405337, complete detail-absence Δ +0.000737027090.
- `E09` minus `E00`: clean Δ -0.000035989483, folds W/L/T 8/7/0, 95% bootstrap CI [-0.002493630477, +0.002393829873], P(Δ>0) 0.4905; worst frozen Δ +0.001263227995, complete toxicity-absence Δ +0.000428062147, complete detail-absence Δ +0.000623260840.

## 13. Original M19R H3 hypothesis assessment

H3 supported: `False`. B09−B00 +0.000328652274 (needs >= +0.001: False); B09−B01 -0.001946579194 (needs >= +0.001: False); B09−B05 +0.000083988492; E09−E00 -0.000035989483; E09 complete toxicity-absence Δ +0.000428062147 (limit >= -0.005). Unsupported conditions met: ['B09_does_not_improve_B00_by_0.001', 'B09_does_not_improve_B01_by_0.001']. Decision preserved regardless of other representations.

## 14. Standalone component-B improvement

Standalone normalized primaries: B00_ORIGINAL 0.641142382092, B01_HISTORICAL_CODED 0.643417613560, B02_BURDEN 0.644562479938, B03_BURDEN_BREADTH 0.641652318641, B04_PREVALENCE_POOL 0.642253254832, B05_COMPOSITION 0.641387045874, B06_TF_NORMALIZED 0.640914016856, B07_TFIDF 0.640650985891, B08_SHRUNK_COMPOSITION 0.640333122846, B09_SET_SVD2 0.641471034365, B10_CONDITIONAL_BURDEN 0.641607264538, D01_DOCUMENTATION_ONLY 0.643156454058. Qualified standalone representation mechanisms: B02_BURDEN. Raw standalone and normalized standalone concordances for every B candidate are in `m22_component_cv_results.json`.

## 15. Fixed ensemble improvement versus K03

- `E00` primary 0.649927529242 (Δ vs E00 0; Route A NA, Route B NA)
- `E01` primary 0.649962037902 (Δ vs E00 +0.000034508660; Route A NA, Route B NA)
- `E02` primary 0.650394164150 (Δ vs E00 +0.000466634908; Route A False, Route B False)
- `E03` primary 0.650019367449 (Δ vs E00 +0.000091838207; Route A False, Route B False)
- `E04` primary 0.650166482081 (Δ vs E00 +0.000238952839; Route A False, Route B False)
- `E05` primary 0.650219887494 (Δ vs E00 +0.000292358252; Route A False, Route B False)
- `E06` primary 0.649585716973 (Δ vs E00 -0.000341812269; Route A False, Route B False)
- `E07` primary 0.649682796553 (Δ vs E00 -0.000244732690; Route A False, Route B False)
- `E08` primary 0.649944383502 (Δ vs E00 +0.000016854260; Route A False, Route B False)
- `E09` primary 0.649891539759 (Δ vs E00 -0.000035989483; Route A False, Route B False)
- `E10` primary 0.650696459667 (Δ vs E00 +0.000768930425; Route A False, Route B False)
- `ED01` primary 0.650341961311 (Δ vs E00 +0.000414432069; Route A NA, Route B NA)

## 16. AC complementarity analysis

AC diagnostic primary 0.647900995501; K03 E00 primary 0.649927529242. For every B_k and E_k, marginal contribution vs AC, recovered/lost/net equivalent pairs vs AC and K03, disagreement fractions, disagreement concordances, prediction ties, and rank correlations with A, C and AC are in `m22_ac_complementarity.json`. Key E09 vs AC net +365.0; B09 standalone vs AC net -1191.5.

## 17. Margin-bin diagnostics

Fixed absolute AC average-score margin bins [0,0.025), [0.025,0.05), [0.05,0.10), [0.10,0.20), [0.20,1.00] were evaluated for every candidate and prediction mode in `m22_ac_margin_decomposition.json`, with support sum checks equal to all 183,536 pair instances. Margin bins and clinical/event/gap/stage strata are diagnostic only and were never used for fitting, weighting or routing.

## 18. Clinical subgroup performance

CTC_positive: n=317, events=165, censored=152, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta -0.0004063058670567203, cross delta -0.0019106444823093114; CTC_documented_zero: n=657, events=350, censored=307, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta 0.002603769601576336, cross delta -0.0019106444823093114; SAE_positive: n=149, events=75, censored=74, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta -0.008598076362576508, cross delta 0.0009424854029699784; SAE_documented_zero: n=825, events=440, censored=385, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta 0.00036968441395869784, cross delta 0.0009424854029699784; positive_total_complete_retained_detail: n=305, events=160, censored=145, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta 0.0013041210224308817, cross delta -0.002302413388438186; positive_total_incomplete_retained_detail: n=41, events=22, censored=19, adequacy=inadequate_descriptive_only, B09 within delta -0.021052631578947368, cross delta -0.004823264328967751; positive_rare_category_mass: n=121, events=62, censored=59, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta -0.004290968532897425, cross delta -0.0012974976830398518; no_positive_rare_category_mass: n=853, events=453, censored=400, adequacy=eligible_for_descriptive_subgroup_diagnostic, B09 within delta 0.000847729619603137, cross delta -0.0012974976830398518; unknown_or_insufficient_documentation: n=41, events=22, censored=19, adequacy=inadequate_descriptive_only, B09 within delta -0.021052631578947368, cross delta -0.004823264328967751. Full within/cross-subgroup concordance, candidate-minus-reference deltas, equivalent-pair contributions and baseline/ECOG descriptive associations for every model are in `m22_clinical_domain_diagnostics.json`. No subgroup was used for model selection, feature exclusion or routing; no treatment/causal or trial-transfer claim is made.

## 19. Documentation-sensitive information assessment

Documentation strata patient counts: {"documented_zero_no_positive_detail": 628, "positive_complete_detail": 305, "positive_incomplete_detail": 41, "unknown_or_missing_total": 0}. Documentation-specialization warning candidate count: 11; candidates: ['B03_BURDEN_BREADTH', 'B04_PREVALENCE_POOL', 'B05_COMPOSITION', 'B09_SET_SVD2', 'B10_CONDITIONAL_BURDEN', 'E02', 'E03', 'E04', 'E05', 'E08', 'E10']. Diagnostic D01 standalone primary 0.643156454058; ED01 primary 0.650341961311; ED01−E00 +0.000414432069. Per-candidate cross-state net shares, detail-removal reductions, and diagnostic comparisons are in `m22_documentation_sensitivity.json`. Warnings prevent automatic deployment recommendations.

## 20. Toxicity-specific robustness

- `B02_BURDEN` toxicity-specific 6 group: worst candidate scenario T01_CTC_DETAIL_ABSENT 0.644562479938; reference worst T01_CTC_DETAIL_ABSENT 0.641142382092; worst-score Δ +0.003420097847; mean group Δ +0.003420097847; minimum scenario-specific paired Δ +0.003420097847 (T01_CTC_DETAIL_ABSENT); complete detail-absence Δ +0.003420097847; complete toxicity-absence Δ +0.001841043145.
- `B09_SET_SVD2` toxicity-specific 6 group: worst candidate scenario T06_DETERMINISTIC_DETAIL_THINNING 0.640763402153; reference worst T01_CTC_DETAIL_ABSENT 0.641142382092; worst-score Δ -0.000378979938; mean group Δ +0.000776662574; minimum scenario-specific paired Δ -0.000378979938 (T06_DETERMINISTIC_DETAIL_THINNING); complete detail-absence Δ +0.002565032121; complete toxicity-absence Δ +0.002163430456.
- `B01_HISTORICAL_CODED` toxicity-specific 6 group: worst candidate scenario T06_DETERMINISTIC_DETAIL_THINNING 0.642974601453; reference worst T01_CTC_DETAIL_ABSENT 0.641142382092; worst-score Δ +0.001832219361; mean group Δ +0.002307397887; minimum scenario-specific paired Δ +0.001832219361 (T06_DETERMINISTIC_DETAIL_THINNING); complete detail-absence Δ +0.002749536841; complete toxicity-absence Δ +0.002343301579.
- `E09` toxicity-specific 6 group: worst candidate scenario T06_DETERMINISTIC_DETAIL_THINNING 0.649904760809; reference worst T01_CTC_DETAIL_ABSENT 0.649927529242; worst-score Δ -0.000022768433; mean group Δ +0.000236031469; minimum scenario-specific paired Δ -0.000022768433 (T06_DETERMINISTIC_DETAIL_THINNING); complete detail-absence Δ +0.000623260840; complete toxicity-absence Δ +0.000428062147.
- `E00` toxicity-specific 6 group: worst candidate scenario T01_CTC_DETAIL_ABSENT 0.649927529242; reference worst T01_CTC_DETAIL_ABSENT 0.649927529242; worst-score Δ +0.000000000000; mean group Δ +0.000000000000; minimum scenario-specific paired Δ +0.000000000000 (T01_CTC_DETAIL_ABSENT); complete detail-absence Δ +0.000000000000; complete toxicity-absence Δ +0.000000000000.

All 24 models' toxicity-specific and complete-absence detail including invariant-scenario verification from actual predictions are in `m22_toxicity_robustness.json`. T01–T06 are hypothetical validation-only representation perturbations, not clinical-trial simulations.

## 21. Frozen and schedule robustness

- `B09_SET_SVD2` frozen-13: worst Δ +0.000977240604, mean Δ +0.000449521125; schedule-7: worst Δ +0.000787270535, mean Δ +0.000426764465; complete toxicity absence Δ +0.002163430456, complete detail absence Δ +0.002565032121; actual invariant scenarios count 12.
- `E09` frozen-13: worst Δ +0.001263227995, mean Δ +0.000500552974; schedule-7: worst Δ +0.001531181875, mean Δ +0.000415074187; complete toxicity absence Δ +0.000428062147, complete detail absence Δ +0.000623260840; actual invariant scenarios count 4.
- `E00` frozen-13: worst Δ +0.000000000000, mean Δ +0.000000000000; schedule-7: worst Δ +0.000000000000, mean Δ +0.000000000000; complete toxicity absence Δ +0.000000000000, complete detail absence Δ +0.000000000000; actual invariant scenarios count 12.

Complete 24-model robustness, scenario primaries, prediction changes, actual invariant scenario verification and schedule results are in `m22_robustness_results.json` and `m22_schedule_results.json`.

## 22. Bootstrap uncertainty

Paired patient-level stratified fixed-OOF bootstrap B=2000, seed=3201, valid replicates 2000/2000, invalid/skipped 0. Common weights across all candidates and repeats; frequencies are not posterior probabilities. For every mandatory primary and matched comparison, observed delta, bootstrap mean/SD, 95% CI, P(Δ>0), fold W/L/T, repeat deltas and min/max fold deltas are in `m22_paired_comparisons.json`; primary intervals and matched deltas are summarized in `m22_matched_comparisons.json`. Repeated development-fold reuse, accumulated selection uncertainty, correlated folds, multiple comparisons, fixed-prediction bootstrap limits and absent independent confirmation remain explicit.

## 23. Qualification decisions

Principal status `M22_TOXICITY_REPRESENTATION_PROMISING`. Qualified standalone mechanisms: ['B02_BURDEN']. Qualified ensembles (Route A or B): none. H3 supported: False. Documentation warning candidates: ['B03_BURDEN_BREADTH', 'B04_PREVALENCE_POOL', 'B05_COMPOSITION', 'B09_SET_SVD2', 'B10_CONDITIONAL_BURDEN', 'E02', 'E03', 'E04', 'E05', 'E08', 'E10']. No automatic promotion or deployment authorization.

## 24. CPU runtime and peak memory

CPU-only execution; no GPU/CUDA, Torch, TensorFlow or new dependencies; Kaggle Install dependencies empty. Measured wall timing, first-complete-fold probe, peak RSS and resource-target compliance are recorded in `m22_runtime_resources.json`; the scientific report excludes run-dependent timing text so it regenerates deterministically.

## 25. Regression results

Focused M22 tests and the complete local regression suite are executed after implementation and recorded in the Owner completion report; all tests must pass with zero failures before commit/push. Test commands: `.venv/bin/python -m pytest -q tests/test_m22_*.py` and `.venv/bin/python -m pytest -q`.

## 26. Protected historical evidence verification

Protected evidence audit status `PASS`; M21.2 reports verified 20; M21.1a corrected reports verified 4; raw CSVs verified 19; private M9.4B artifacts verified hash-only 4; M21.1 reports verified 25; M19 protected tracked files verified 760; M20 scientific files verified 44; M19R deliverables verified 28; root submission.csv absent; third-party notebook unchanged; hash-locked README/ARCHITECTURE/VALIDATION preserved.

## 27. Evidence paths

Authoritative config: `configs/m22_prevalence_aware_toxicity.json`. Code: `src/novartis_pfs/m22/`; runner: `scripts/run_m22_campaign.py`; tests: `tests/test_m22_*.py`; private ignored checkpoints: `artifacts/m22/`. Required aggregate reports: `reports/m22_novelty_assessment.json`, `reports/m22_reference_reconstruction.json`, `reports/m22_toxicity_information_audit.json`, `reports/m22_feature_manifest.json`, `reports/m22_positive_support_audit.json`, `reports/m22_representation_specification.json`, `reports/m22_pooling_diagnostics.json`, `reports/m22_tfidf_diagnostics.json`, `reports/m22_composition_shrinkage.json`, `reports/m22_svd_diagnostics.json`, `reports/m22_conditional_burden_diagnostics.json`, `reports/m22_representation_verification.json`, `reports/m22_component_cv_results.json`, `reports/m22_ensemble_cv_results.json`, `reports/m22_matched_comparisons.json`, `reports/m22_toxicity_robustness.json`, `reports/m22_robustness_results.json`, `reports/m22_schedule_results.json`, `reports/m22_documentation_sensitivity.json`, `reports/m22_clinical_domain_diagnostics.json`, `reports/m22_ac_complementarity.json`, `reports/m22_ac_margin_decomposition.json`, `reports/m22_targeted_pair_results.json`, `reports/m22_paired_comparisons.json`, `reports/m22_decision_assessment.json`, `reports/m22_candidate_comparison.csv`, `reports/m22_runtime_resources.json`, `reports/m22_protected_evidence_audit.json`, `reports/M22_prevalence_aware_toxicity.md`.

## 28. Commit SHA and private push confirmation

Final commit SHA and private Origin push confirmation are recorded in the Owner completion report after protected-evidence and report-hash verification; estimate-bearing notebooks or submissions were not created.

## 29. Explicit scientific limitations

Registry development outcomes were repeatedly reused across many historical milestones, so M22 evidence is exploratory and has no independent confirmation; the consumed 172 confirmation patients remain unavailable and K04 includes them as training members. Fixed-OOF bootstrap omits refitting, model-selection and preprocessing uncertainty and is not posterior probability. Multiple comparisons are uncorrected. Registry documentation, coding breadth and monitoring intensity can confound toxicity associations; no causal, treatment-effect, physiological-susceptibility or trial-transfer claim is made. T01–T06 and other stresses are hypothetical validation-only representation perturbations, not clinical trial simulations. Low-rank coordinates are statistical only without clinical/biological identity. No hidden trial outcomes, external data, public leaderboard tuning, new dependencies, full-1,146 refit, notebook or submission were used.

## Architect questions Q1–Q12

**Q1. Does documented adverse-event burden contain incremental prognostic ranking information?**  
Standalone clean primary deltas versus original B00: B02 burden +0.003420, B03 burden+breadth +0.000510, B09 H3 set+SVD2 +0.000329, historical coded B01 +0.002275; qualified representations: B02_BURDEN. Documented toxicity burden therefore shows qualified incremental prognostic ranking information under the locked rules, though not automatically deployable.

**Q2. Does positive-support pooling outperform the historical independent-slot representation?**  
B04 support-aware prevalence pooling minus historical independent-slot B01 clean delta = -0.001164 (B04 vs B00 +0.001111); B04 qualified: False. Pooling did not outperform the historical independent-slot representation in clean primary concordance.

**Q3. Does category composition improve over total burden?**  
Matched composition-over-burden contrasts: B03 (unpooled breadth) minus B02 = -0.002910; B05 (pooled composition) minus B04 (pooled log-counts) = -0.000866; B05 vs B02 = -0.003175. Category composition did not improve over total burden in the matched clean contrasts.

**Q4. Does TF-IDF add information beyond normalized TF?**  
B07 TF-IDF minus matched B06 normalized TF clean delta = -0.000263; B06 vs B00 = -0.000228; B07 vs B00 = -0.000491. TF-IDF did not add clean information beyond normalized TF; B06 performs at least as well.

**Q5. Does empirical composition shrinkage improve stability and concordance?**  
B08 empirical-shrinkage composition minus matched B05 ordinary composition clean delta = -0.001054; B08 vs B00 = -0.000809, B05 vs B00 = +0.000245. Empirical shrinkage did not improve concordance over ordinary composition under the locked alpha=2 setting.

**Q6. Does rank-2 SVD provide incremental benefit beyond the matched non-latent representation?**  
B09 rank-2 SVD plus B05 composition minus matched B05 clean delta = +0.000084; B09 vs B00 +0.000329, B09 vs B01 -0.001947; H3 assessment passed: False; B09 mechanism qualified: False. Rank-2 SVD showed a numerically positive incremental clean difference beyond matched B05, but the effect was small/inconclusive and did not satisfy H3 or mechanism qualification.

**Q7. Does baseline-adjusted toxicity burden improve discrimination?**  
B10 baseline-adjusted conditional burden minus matched B02 raw burden clean delta = -0.002955; B10 vs B00 = +0.000465, B10 vs B01 = -0.001810. Baseline-adjusted conditional burden did not improve discrimination over raw documented burden.

**Q8. Are improvements concentrated in patients with unusually complete or incomplete documentation?**  
Documentation-specialization warnings triggered for: B03_BURDEN_BREADTH, B04_PREVALENCE_POOL, B05_COMPOSITION, B09_SET_SVD2, B10_CONDITIONAL_BURDEN, E02, E03, E04, E05, E08, E10. Diagnostic-only D01 standalone primary 0.643156, ED01 ensemble primary 0.650342, versus K03 E00 0.649928. Condition-1 cross-state net pair shares, condition-2 detail-removal drops, and condition-3 diagnostic comparisons are reported per candidate in m22_documentation_sensitivity.json; subgroup and cross-group breakdowns are in m22_clinical_domain_diagnostics.json. Improvements were associated with documentation/completeness states requiring separate review and preventing automatic deployment recommendation.

**Q9. Do gains survive complete toxicity-detail removal and complete toxicity absence?**  
Complete detail removal and complete toxicity absence matched-scenario deltas relative to each model's primary reference: B02_BURDEN detail-absence Δ +0.003420, toxicity-absence Δ +0.001841; B03_BURDEN_BREADTH detail-absence Δ +0.001382, toxicity-absence Δ +0.000538; B04_PREVALENCE_POOL detail-absence Δ +0.003487, toxicity-absence Δ +0.002080; B05_COMPOSITION detail-absence Δ +0.002872, toxicity-absence Δ +0.001997; B06_TF_NORMALIZED detail-absence Δ +0.002142, toxicity-absence Δ +0.001695; B07_TFIDF detail-absence Δ +0.001967, toxicity-absence Δ +0.001528; B08_SHRUNK_COMPOSITION detail-absence Δ +0.001843, toxicity-absence Δ +0.001792; B09_SET_SVD2 detail-absence Δ +0.002565, toxicity-absence Δ +0.002163; B10_CONDITIONAL_BURDEN detail-absence Δ +0.000465, toxicity-absence Δ -0.000161; E02 detail-absence Δ +0.000467, toxicity-absence Δ -0.000060; E03 detail-absence Δ +0.000172, toxicity-absence Δ +0.000032; E04 detail-absence Δ +0.001056, toxicity-absence Δ +0.000741; E05 detail-absence Δ +0.000911, toxicity-absence Δ +0.000679; E06 detail-absence Δ +0.000743, toxicity-absence Δ +0.000287; E07 detail-absence Δ +0.000822, toxicity-absence Δ +0.000535; E08 detail-absence Δ +0.000658, toxicity-absence Δ +0.000483; E09 detail-absence Δ +0.000623, toxicity-absence Δ +0.000428; E10 detail-absence Δ +0.000769, toxicity-absence Δ -0.000370. Gate pass/fail per candidate is reported in the decision assessment; gains that do not survive these removal checks do not support trial transfer.

**Q10. Does the revised component B correct actual errors made by components A and C?**  
E09 final ensemble versus AC: recovered 5211.5, lost 4846.5, net 365.0, disagreement fraction 0.055095; unchanged K03 E00 versus AC net 371.0; E09 versus K03 net -6.0; B09 standalone versus AC net -1191.5. E09 corrected AC ranking errors on net but less than unchanged K03 (marginal net versus K03 is non-positive), so it did not provide incremental correction beyond the existing ensemble.

**Q11. Does any candidate justify a separately authorized deployment investigation?**  
No. No ensemble passed Route A or B and no candidate met deployment thresholds; B02 (B02_BURDEN) satisfied standalone research mechanism rules only and may motivate a separately authorized focused research follow-up, not a deployment investigation or promotion.

**Q12. What observations contradict the Architect's original scientific hypothesis?**  
Observations contradicting the original hypothesis or an automatic gain expectation: TF-IDF did not beat matched normalized TF; empirical shrinkage did not beat ordinary composition; the original M19R H3 hypothesis was unsupported under its locked rules; ensemble E02 failed both Route A and Route B; negative clean standalone deltas vs B00 for B06_TF_NORMALIZED, B07_TFIDF, B08_SHRUNK_COMPOSITION; documentation-specialization warning for B03_BURDEN_BREADTH, B04_PREVALENCE_POOL, B05_COMPOSITION, B09_SET_SVD2, B10_CONDITIONAL_BURDEN, E02, E03, E04, E05, E08, E10. Full numerical values, paired bootstrap intervals and robustness detail are reported in the canonical JSON evidence.

## Limitations and stop condition

Stop after M22. No M23, ECDF modification, continuous interpolation, registry routing, MH/CM category expansion, SVD rank increase, pooling threshold change, shrinkage tuning, XGBoost parameter change, M21.1 regularization combination, M21.2 complementarity objective, ensemble weight tuning, historical model search reopening, full-population refit, confirmation access, notebook generation/execution, Kaggle execution, submission or candidate promotion is authorized. Await Architect review and separate Owner authorization.
