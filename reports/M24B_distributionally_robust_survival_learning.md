# M24B — Trial-Oriented Distributionally Robust Survival Learning

Status: **M24B_DIAGNOSTIC_IMPROVEMENT_ONLY** · Execution: COMPLETE · Milestone M24B · Date 2026-12-28
Config SHA-256 `8f021466cf0f9a21efb9e4024016e8ba92d708a170eae126aa69c6456f22ac14` · Experiment fingerprint `b40e6ca12d472f3bcceb8f3287bd526c58c538ed6c8db278d1b0dc908b6d5995` · Starting checkpoint `df9a058b1abdbf5d749ffb45726f1a7ebc9b2258`
K03/K04.1a immutable references; M23.1a corrections and M24A negative ECG branch preserved. CPU-only, frozen 974-patient development partition, 15 frozen outer folds; no GPU, new dependencies, external data, confirmation/test access, full-data refit, production routing, notebook or submission.

## Principal decision
**M24B_DIAGNOSTIC_IMPROVEMENT_ONLY** — No predeclared mechanism or ensemble route qualified; repeatable diagnostic invariance signal only for ['K02_CONSISTENCY', 'V03_CONSISTENCY', 'V04_GROUP_DRO_CONSISTENCY']: modest raw-score instability reduction on all 15 folds/repeats with preserved component variance, without material held-out predictive improvement. No predictive route, trial-performance claim or promotion is implied.
No automatic promotion; no trial outcome evidence; no actual combined-score claim. Primary candidate `V04_GROUP_DRO_CONSISTENCY` assessed separately in `m24b_decision_assessment.json`.

## Stage A—C (pre-survival)
- Novelty audit: H6 **NOVEL**, H7 **NOVEL**, H8 **PARTIALLY_DISTINCT** (not mathematically equivalent/materially redundant; activated as secondary `V07_DIFFICULT_PAIR` before survival evaluation). Details `m24b_novelty_audit.json`, `m24b_h8_novelty_decision.json`.
- Pre-survival synthetic objective verification: **24/24 checks passed** (pair conventions, gradients, H6-A α=0 parity, equal-loss symmetry, extreme margins, PSD/direct-quadratic consistency, λ=0 parity, row-order invariance, deterministic convergence, H8 weight semantics). Reports `m24b_objective_verification.json`, `m24b_group_dro_verification.json`, `m24b_observation_consistency_verification.json`.
- Reference reconstruction: **PASS**; four references exact within `1e-12`; C0/C7 stored coefficient parity and projection **15/15 folds exact**; A0/B0/B2 refit model fingerprints and all-36 raw predictions exact; historical pair-margin bins reproduced (183,536 pairs, +425 net, low <0.10 35,111 pairs/+331.5 net, 14/15 folds positive).
- Temporal integrity: **PASS_WITH_DOCUMENTED_AMBIGUITY**; actual development future rows 0; DT01–DT06 preserved; HO01/HO02 conservative timing policies evaluated as held-out stresses.
- Domain eligibility: training family D01–D04; eligible H6 groups per fold `[8, 9]` (observed min 8); `D01_ECOG_GE2` excluded by locked `n>=60` rule; all eligibility/exclusions in `m24b_domain_support_audit.json`.

## Clean candidate results (15 folds)
- `R00_K03`: `0.649927529242`
- `R01_V4_N08`: `0.652279371390`
- `R02_V0_N08`: `0.651209161145`
- `R03_V4_N07`: `0.652473955657`
- `K01_GROUP_DRO`: `0.649996094036`
- `K02_CONSISTENCY`: `0.649987536900`
- `V01_GROUP_DRO`: `0.651960968544`
- `V02_GROUP_DISPERSION`: `0.652237029190`
- `V03_CONSISTENCY`: `0.652391672240`
- `V04_GROUP_DRO_CONSISTENCY`: `0.652102617022`
- `V05_GROUP_DRO_PERMUTED`: `0.652178889283`
- `V06_CONSISTENCY_MISALIGNED`: `0.651959151285`
- `V07_DIFFICULT_PAIR`: `0.652326561863`

## Key mandatory contrasts
- V04 vs K03: Δ `+0.002175088` CI `[-0.001362887,+0.005765585]` W/L/T `10/5/0` nonneg `10` repeats+ `3/3` worst frozen `+0.003883` mean frozen `+0.002632` worst heldout `+0.002214` mean heldout `+0.002262`
- V04 vs V4_N08: Δ `-0.000176754` CI `[-0.000855206,+0.000435403]` W/L/T `5/10/0` nonneg `5` repeats+ `1/3` worst frozen `-0.000322` mean frozen `-0.000200` worst heldout `+0.000027` mean heldout `-0.000162`
- V04 vs V01: Δ `+0.000141648` CI `[-0.000362872,+0.000591853]` W/L/T `10/4/1` nonneg `11` repeats+ `2/3` worst frozen `-0.000073` mean frozen `+0.000006` worst heldout `+0.000041` mean heldout `+0.000043`
- V04 vs V03: Δ `-0.000289055` CI `[-0.000894468,+0.000282410]` W/L/T `6/8/1` nonneg `7` repeats+ `1/3` worst frozen `-0.000424` mean frozen `-0.000233` worst heldout `+0.000022` mean heldout `-0.000177`
- V01 vs V05: Δ `-0.000217921` CI `[-0.000858323,+0.000435918]` W/L/T `4/8/3` nonneg `7` repeats+ `1/3` worst frozen `-0.000275` mean frozen `-0.000211` worst heldout `-0.000146` mean heldout `-0.000141`
- V03 vs V06: Δ `+0.000432521` CI `[-0.000889486,+0.001779630]` W/L/T `8/5/2` nonneg `10` repeats+ `2/3` worst frozen `+0.000902` mean frozen `+0.000383` worst heldout `+0.000290` mean heldout `+0.000372`
- K01 vs K03: Δ `+0.000068565` CI `[-0.000526833,+0.000698908]` W/L/T `6/8/1` nonneg `7` repeats+ `1/3` worst frozen `-0.000089` mean frozen `+0.000046` worst heldout `-0.000172` mean heldout `-0.000078`
- K02 vs K03: Δ `+0.000060008` CI `[-0.000475619,+0.000604051]` W/L/T `7/8/0` nonneg `7` repeats+ `2/3` worst frozen `+0.000086` mean frozen `+0.000038` worst heldout `+0.000043` mean heldout `+0.000052`
- V01 vs V4_N08: Δ `-0.000318403` CI `[-0.000914580,+0.000203209]` W/L/T `4/11/0` nonneg `4` repeats+ `0/3` worst frozen `-0.000249` mean frozen `-0.000207` worst heldout `-0.000014` mean heldout `-0.000206`
- V02 vs V4_N08: Δ `-0.000042342` CI `[-0.000245993,+0.000163494]` W/L/T `5/9/1` nonneg `6` repeats+ `0/3` worst frozen `+0.000039` mean frozen `-0.000042` worst heldout `+0.000047` mean heldout `-0.000032`
- V03 vs V4_N08: Δ `+0.000112301` CI `[-0.000360021,+0.000592656]` W/L/T `8/7/0` nonneg `8` repeats+ `2/3` worst frozen `+0.000102` mean frozen `+0.000032` worst heldout `+0.000005` mean heldout `+0.000015`
- V07 vs V4_N08: Δ `+0.000047190` CI `[-0.000153954,+0.000235948]` W/L/T `6/8/1` nonneg `7` repeats+ `2/3` worst frozen `+0.000003` mean frozen `+0.000014` worst heldout `+0.000049` mean heldout `+0.000025`

## Primary candidate scenario bootstrap (V04)
Frozen 13 vs K03 mean delta `+0.002632` CI `[-0.000547,+0.005754]`; worst-score delta `+0.003883` CI `[+0.000343,+0.007354]`.
Held-out 8 vs K03 mean delta `+0.002262` CI `[-0.000842,+0.005308]`; worst-score delta `+0.002214` CI `[-0.000831,+0.005662]`.

## Mechanisms, routes, factorial interaction
- H6 mechanism qualifications: `K01_GROUP_DRO=False, V01_GROUP_DRO=False, V02_GROUP_DISPERSION=False, V04_GROUP_DRO_CONSISTENCY=False`
- H7 mechanism qualifications: `K02_CONSISTENCY=False, V03_CONSISTENCY=False, V04_GROUP_DRO_CONSISTENCY=False`
- Route A/B: `K01_GROUP_DRO:A=False/B=False, K02_CONSISTENCY:A=False/B=False, V01_GROUP_DRO:A=False/B=False, V02_GROUP_DISPERSION:A=False/B=False, V03_CONSISTENCY:A=False/B=False, V04_GROUP_DRO_CONSISTENCY:A=False/B=False, V07_DIFFICULT_PAIR:A=False/B=False`
- Factorial clean interaction: `+0.000029348` CI `[-0.000423146,+0.000479585]`; no synergy claim if CI spans zero.
- Training/evaluation overlap and invariant scenarios: `m24b_training_evaluation_overlap.json`, `m24b_robustness_results.json`. Invariant-all-candidates scenarios: `['S01', 'S04', 'M12C_S_TOX_DETAIL_UNAVAILABLE', 'M12C_S_MH_DETAIL_ABSENT', 'M12C_S_CM_DETAIL_ABSENT', 'T01_CTC_DETAIL_ABSENT', 'T02_SAE_DETAIL_ABSENT', 'T03_SOC_ONLY', 'T04_HLG_ONLY', 'T05_RARE_DETAIL_PRUNED', 'T06_DETERMINISTIC_DETAIL_THINNING']`; not counted as independent evidence.

## Resources and integrity
- M24B fresh fold loop `189.21s`; first-fold probe `12.470176795031875s`; context `89.85s`; total wall recorded in `m24b_runtime_resources.json`; peak RSS recorded there.
- Protected historical evidence: **PASS** (1231 tracked historical files excluding allowed current docs, 19 raw CSVs, M3 frozen files, 4 private M9.4B hash-only artifacts, no root submission); all committed reports aggregate-only without patient IDs.
- Stop after M24B; no M25, routing, notebook, submission, confirmation re-access, full-data refit or automatic promotion. Await Architect review and separate Owner authorization.
