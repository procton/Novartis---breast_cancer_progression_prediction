# M24A — Registry-Specific QRS/PR Clinical Information Recovery

Status: **M24A_NEGATIVE_SCREENING_RESULT** · Execution: COMPLETE · Milestone M24A · Date 2026-12-28
Config SHA-256 `24b464abe2d3074702914785e3f17e29226ae619f8565eafc3165adb9a2c198e` · Experiment fingerprint `b04657b40a23dc29b9128929b340bb284ac94c0be2f958220418fa82a61b5667` · Starting accepted checkpoint `39ebdbdb863335e562fb64989d6ddf15533dd391`
K03/K04.1a immutable; M23.1a corrections preserved. CPU-only, frozen 974-patient development partition, 15 frozen outer folds only; no M24B, production routing, notebook, submission, confirmation access, full-data refit, external data, GPU or new dependencies.

## Final decision
Principal status **M24A_NEGATIVE_SCREENING_RESULT** — No genuine QRS/PR candidate passed predeclared clinical recovery qualification or registry-specialist route; close bounded QRS/PR branch; no further feature expansion/tuning authorized.
No automatic promotion; no trial predictions or routing logic; no actual combined score claim. Conditional algebra: registry Δ +0.006 would correspond to +0.003 combined only if trial predictions unchanged (illustration only).

## Stage A — outcome-independent ECG qualification (frozen before survival evaluation)
Selected control source set: `FALLBACK_QTCFTIME_EGHEARTRAT` (fallback triggered because all preferred/fallback baseline/latest/change summaries already duplicate active accepted M5 ECG features). Active QRS/PR features (6): `qrs_baseline_ms, qrs_latest_ms, qrs_change_ms, pr_baseline_ms, pr_latest_ms, pr_change_ms`; matched control features (6): `control_qtcftime_baseline_ms, control_qtcftime_latest_ms, control_qtcftime_change_ms, control_egheartrat_baseline_bpm, control_egheartrat_latest_bpm, control_egheartrat_change_bpm`.
QRS coverage dev 974: baseline 560, latest 746, paired change 451; PR: baseline 512, latest 695, change 409. All 15 folds passed ≥100 baseline/latest, ≥50 change, ≥2 distinct finite values. Temporal validation Day99 accepted, Day100+/blank/non-numeric days rejected, same-day median, no winsorization, missing patients preserved. Matched control limitation explicitly documented as collinear duplication of active M5 ECG predictors.

## Reference reconstruction and projection integrity
R00 K03 clean `0.649927529242129`; R01 V4_N08 `0.652279371390481`; R02 V0_N08 `0.651209161144980`; R03 V4_N07 `0.652473955657155` (all exact accepted within 1e-12; V4_N08-vs-K03 deltas exact). Original C7 projection design/geometry preserved; max original stored-coefficient C7 prediction parity diff `0.000e+00` train / `0.000e+00` validation (<=1e-9); raw byte fingerprint exact match folds `15/15`; numeric projection-stat max diff `0.000e+00` (exact or tiny ~1e-14 BLAS/SVD roundoff if not byte-exact). Expanded block appended as independent ordinary-Ridge block l2=1; never projection target.

## Candidate clean registry results (15 folds)
- `R00_K03`: `0.649927529242` (repeat means 2027:0.656512, 2028:0.650909, 2029:0.642361)
- `R01_V4_N08`: `0.652279371390` (repeat means 2027:0.657665, 2028:0.654135, 2029:0.645038)
- `R02_V0_N08`: `0.651209161145` (repeat means 2027:0.656560, 2028:0.653030, 2029:0.644038)
- `R03_V4_N07`: `0.652473955657` (repeat means 2027:0.658460, 2028:0.654211, 2029:0.644750)
- `K01_C_ECG_CONTROL`: `0.650168995013` (repeat means 2027:0.656363, 2028:0.651324, 2029:0.642820)
- `K02_C_QRS_PR`: `0.649606085609` (repeat means 2027:0.656367, 2028:0.650355, 2029:0.642097)
- `K03_C_QRS_PR_PERMUTED`: `0.649613723928` (repeat means 2027:0.656278, 2028:0.650892, 2029:0.641671)
- `V01_C_ECG_CONTROL`: `0.652337588806` (repeat means 2027:0.657907, 2028:0.654234, 2029:0.644871)
- `V02_C_QRS_PR`: `0.652086485363` (repeat means 2027:0.657568, 2028:0.653447, 2029:0.645244)
- `V03_C_QRS_PR_PERMUTED`: `0.652181633344` (repeat means 2027:0.657823, 2028:0.653358, 2029:0.645364)
- `T01_AB_ECG_CONTROL`: `0.642465665296` (repeat means 2027:0.649101, 2028:0.643597, 2029:0.634699)
- `T02_AB_QRS_PR`: `0.644624454781` (repeat means 2027:0.651504, 2028:0.643059, 2029:0.639310)

## Primary and mandatory contrasts
- V02_C_QRS_PR vs R01_V4_N08 (primary experimental): Δ -0.000193, CI [-0.001000,+0.000587], folds W/L/T 7/7/1, repeats+ 1/3, worst frozen -0.000147, mean frozen -0.000114, worst sched -0.000130, E03 -0.000126
- V02_C_QRS_PR vs R00_K03 (primary reference): Δ +0.002159, CI [-0.001349,+0.005607], folds W/L/T 11/4/0, repeats+ 3/3, worst frozen +0.004058, mean frozen +0.002718, worst sched +0.003710, E03 +0.002226
- V02_C_QRS_PR vs V01_C_ECG_CONTROL (primary specificity): Δ -0.000251, CI [-0.001208,+0.000677], folds W/L/T 6/9/0, repeats+ 1/3, worst frozen -0.000145, mean frozen -0.000162, worst sched -0.000038, E03 -0.000184
- K02_C_QRS_PR vs R00_K03: Δ -0.000321, CI [-0.001249,+0.000647], folds W/L/T 5/10/0, repeats+ 0/3, worst frozen +0.000041, mean frozen -0.000181, worst sched -0.000112, E03 -0.000242
- K02_C_QRS_PR vs K01_C_ECG_CONTROL: Δ -0.000563, CI [-0.001662,+0.000559], folds W/L/T 4/11/0, repeats+ 1/3, worst frozen +0.000155, mean frozen -0.000312, worst sched -0.000201, E03 -0.000483
- T02_AB_QRS_PR vs R00_K03: Δ -0.005303, CI [-0.011476,+0.001066], folds W/L/T 3/12/0, repeats+ 0/3, worst frozen -0.004413, mean frozen -0.004924, worst sched -0.004652, E03 -0.003636
- T02_AB_QRS_PR vs T01_AB_ECG_CONTROL: Δ +0.002159, CI [-0.004895,+0.009178], folds W/L/T 9/6/0, repeats+ 2/3, worst frozen +0.001490, mean frozen +0.001021, worst sched +0.001972, E03 +0.003826
- K02_C_QRS_PR vs K03_C_QRS_PR_PERMUTED: Δ -0.000008, CI [-0.001173,+0.001262], folds W/L/T 7/8/0, repeats+ 2/3, worst frozen +0.000012, mean frozen -0.000078, worst sched +0.000506, E03 +0.000066
- V02_C_QRS_PR vs V03_C_QRS_PR_PERMUTED: Δ -0.000095, CI [-0.001028,+0.000838], folds W/L/T 7/8/0, repeats+ 1/3, worst frozen -0.000140, mean frozen -0.000104, worst sched -0.000015, E03 -0.000027

## Negative controls and validation permutation sensitivity
Training permutation seed 24101; same permutation for K/V within each outer-training partition; fingerprints in `m24a_negative_controls.json`. Fixed-model validation permutation (20 seeds per fold; descriptive) aggregate mean delta: K02 `-0.000047` (SD 0.001793), V02 `+0.000027` (SD 0.001502), T02 `-0.001768` (SD 0.009482). Single training permutation is diagnostic, not definitive randomization test.

## Robustness, schedule, component, pair-margin
Robustness covers existing 36 scenarios + E01–E06; T01–T06 invariant actual all folds; E06 equals S05a all folds (duplicates not independent). Schedule seven scenarios evaluated. Component standalone normalized/raw and covariance influence shares in `m24a_component_analysis.json`; linear block sign stability reported. Historical K03 A/B margin bins reproduced: V4_N08 vs K03 total 183,536 pairs, net +425, low <0.10 35,111 pairs/+331.5 — PASS; candidate compare margins in `m24a_pair_margin_analysis.json`. Complementarity vs K03 in `m24a_complementarity.json`.

## Criteria and limitations
Criteria evaluation detailed in `m24a_decision_assessment.json` and candidate CSV. Disclosures: repeated-fold dependence, accumulated historical development reuse, fixed-OOF bootstrap (B=2000 seed=3201 common weights; no refitting), multiple comparisons, no independent confirmation, no trial outcomes, no guaranteed combined improvement, matched control collinear limitation. K04.1a remains immutable deployment solution. Stop after M24A; await Architect review and separate Owner authorization.
