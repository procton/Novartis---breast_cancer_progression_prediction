# M27B — Targeted ECOG Change and Incremental Risk Correction

**Scientific status:** `M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED` · Date 2026-12-29

- Starting checkpoint: `f7bb112c8dd1964aa1634854a57d0f712cd8da2e`
- Config file SHA-256: `6b3416a5e01ce9988eaa29ad3fbc4fae33b3df02e2977a9949d28364dc16a1e0` · Experiment fingerprint: `7ce4b8ed0a932dbde23b9d7678fd139441bc7175919b3e3ca1b33abdbc50c057`
- Scope: CPU-only frozen M3 974-patient development partition (515 events / 459 censored), 15 frozen outer folds, existing 3 inner folds, four locked panel rows; no confirmation access/rescoring, hidden test access, external data/models, full 1,146-patient refit, notebook generation, Kaggle execution, submission, automatic promotion or M28 advancement.

## 1. Governance acceptance and objective

- Accepted `M27AR_COMPLETE_FORMAL_SCREENING_NOT_RECOMMENDED`; formal real-patient BIRS screening is discontinued; Method D is not qualified for real-patient information screening; historical screening failures do not necessarily establish absence of predictive information; no generalized reopening of historical research branches; K05 remains immutable; `REF_K05_P3` is the authoritative research comparator.
- This is one exploratory competitive predictive comparison: does a conservative prespecified two-window ECOG change contrast provide incremental held-out registry ranking utility beyond `REF_K05_P3` through one bounded second-stage risk correction? Not a formal conditional-information discovery procedure, BIRS campaign, feature search, hyperparameter/window/weight/seed/regularization search, model-family competition, clinical-effectiveness analysis, independent confirmation study or trial-performance evaluation.

## 2. Locked reference reconstruction

- Expected clean primary `0.6521840059161509`; reconstructed `0.6521840059161509`; abs diff `0.000e+00` (tolerance `1.0e-10`); status **PASS**.
- Repeat means: {'2027': 0.6579217523879318, '2028': 0.6541201425249422, '2029': 0.6445101228355787}; outer folds: 15; max fold diff vs accepted M25R.2 `0.000e+00`; M26 cache compared folds `15` max diff `0.0`.
- Components preserved exactly: A0 K03/K02 AFT XGBoost compact 30 + training-reference step ECDF; B2 M22 B02_BURDEN Cox on compact 30 + toxicity burden + training-reference step ECDF; C7 M21.1 R07 projected-geometry pairwise ranker on P3 F_SHARED_TRANSFER_V2 (146 raw) raw score; N07 arithmetic mean; P3 complete PriorMED linked-field exclusion; accepted Day-99 temporal contract.

## 3. ECOG novelty and redundancy audit (outcomes not used)

- Relationship assessment: identical to existing feature `False`; deterministic transformation of existing features `False`; partially redundant (descriptive criterion) `True`; distinct temporal summarization `True`.
- Max exact equality fraction vs any existing ECOG feature `0.915761`; max |Spearman| `0.749740`; max |Pearson| `0.796258`; linear R² on all seven existing compact ECOG features `0.7230998936426964`.
- Existing systems audited: K05_P3 compact/transfer/C7/categorical baseline use; M5 seven ECOG features; M8C.4 twelve fixed-anchor harmonized features; M16 ECOG longitudinal reconstruction channel; M16.1 empirical Bayes level/change features; M26 compact reuse plus `ecog_worst` time axis. Full per-feature inventory in `reports/m27b_ecog_novelty_audit.json`.

## 4. Two-window ECOG support and availability

- Development n=974: early valid 877, late valid 769, both 755, early only 122, late only 14, neither 83.
- Observed contrast distribution: improvement 57, stable 630, deterioration 68; total observed contrasts 755.

- Per-outer-fold training support for all three correction arms: all supported `True`; min observed contrasts `599`, min observed-contrast events `316`, min distinct values `4`.

## 5. Clean 15-fold four-row comparison

| Row | Candidate | Role | Clean primary | 2027 | 2028 | 2029 | Fold SD | Δ vs REF_K05_P3 | Fold W/L/T | Nonneg repeats |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `REF_K05_P3` | authoritative_reference | 0.652184005916 | 0.657921752388 | 0.654120142525 | 0.644510122836 | 0.021759561059 | +0.000000000000 | 0/0/15 | 3/3 |
| 2 | `M27B_ECOG_CHANGE` | single_eligible_challenger | 0.651738219527 | 0.657447084892 | 0.653694436835 | 0.644073136856 | 0.022007843980 | -0.000445786389 | 5/8/2 | 0/3 |
| 3 | `M27B_ECOG_LATEST_CONTROL` | diagnostic_control_not_promotable | 0.650963277390 | 0.656843369440 | 0.652189006348 | 0.643857456381 | 0.022183424654 | -0.001220728526 | 8/7/0 | 0/3 |
| 4 | `M27B_ECOG_NOISE_CONTROL` | diagnostic_control_not_promotable | 0.649461607415 | 0.653463137371 | 0.652275956495 | 0.642645728379 | 0.021712703344 | -0.002722398501 | 4/11/0 | 0/3 |

### All 15 clean fold C-indices

| Candidate | 2027:0 | 2027:1 | 2027:2 | 2027:3 | 2027:4 | 2028:0 | 2028:1 | 2028:2 | 2028:3 | 2028:4 | 2029:0 | 2029:1 | 2029:2 | 2029:3 | 2029:4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_K05_P3` | 0.635422343 | 0.665104630 | 0.681611382 | 0.681704051 | 0.625766356 | 0.642719047 | 0.682300032 | 0.631892819 | 0.659585316 | 0.654103498 | 0.682750019 | 0.644935691 | 0.627975460 | 0.634778192 | 0.632111252 |
| `M27B_ECOG_CHANGE` | 0.633242507 | 0.665831785 | 0.681611382 | 0.680783395 | 0.625766356 | 0.643105715 | 0.681416640 | 0.630340658 | 0.661114888 | 0.652494283 | 0.683217710 | 0.642604502 | 0.627321063 | 0.633846935 | 0.633375474 |
| `M27B_ECOG_LATEST_CONTROL` | 0.636123005 | 0.664054294 | 0.681197783 | 0.684466019 | 0.618375745 | 0.643337716 | 0.670173466 | 0.632301283 | 0.660774983 | 0.654357584 | 0.683919245 | 0.643086817 | 0.622085890 | 0.639011175 | 0.631184155 |
| `M27B_ECOG_NOISE_CONTROL` | 0.628182172 | 0.658317848 | 0.680618744 | 0.672079009 | 0.628117914 | 0.637383033 | 0.683825891 | 0.629033576 | 0.656356220 | 0.654781062 | 0.682983865 | 0.636897106 | 0.627893661 | 0.634185574 | 0.631268437 |

## 6. Paired comparisons, complementarity and bootstrap uncertainty

- Paired patient-level stratified bootstrap: B=2000, seed=3201, valid replicates `2000`, invalid/skipped `0`; fixed OOF predictions, common weights, self-pairs excluded, tied-time conventions preserved. Frequencies are not posterior probabilities.

| Comparison | Clean Δ | 90% CI | 95% CI | Fold W/L/T | Nonneg repeats | Recovered/Lost equiv | Net equiv pairs | Rank disagree frac |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `M27B_ECOG_CHANGE` − `REF_K05_P3` | -0.000445786389 | [-0.001701302021, +0.000819682964] | [-0.001993275566, +0.001075486753] | 5/8/2 | 0/3 | 730.0/813.0 | -83.0 | 0.008407 |
| `M27B_ECOG_LATEST_CONTROL` − `REF_K05_P3` | -0.001220728526 | [-0.003516881654, +0.001047109833] | [-0.003996599662, +0.001425333931] | 8/7/0 | 0/3 | 2135.0/2361.0 | -226.0 | 0.024497 |
| `M27B_ECOG_NOISE_CONTROL` − `REF_K05_P3` | -0.002722398501 | [-0.004750351080, -0.000755867622] | [-0.005162385575, -0.000489795342] | 4/11/0 | 0/3 | 1960.0/2466.0 | -506.0 | 0.024115 |
| `M27B_ECOG_CHANGE` − `M27B_ECOG_LATEST_CONTROL` | +0.000774942138 | [-0.001421415599, +0.002965836549] | [-0.001825789884, +0.003327626190] | 7/8/0 | 3/3 | 2411.0/2268.0 | +143.0 | 0.025494 |
| `M27B_ECOG_CHANGE` − `M27B_ECOG_NOISE_CONTROL` | +0.002276612113 | [+0.000050783708, +0.004669059246] | [-0.000329247198, +0.005086776699] | 10/5/0 | 3/3 | 2828.0/2405.0 | +423.0 | 0.028512 |
- Repeated-fold pair counts are descriptive repeated instances, not independent patient evidence. Bootstrap intervals are fixed-prediction conditional uncertainty without refitting or historical-selection uncertainty; overlapping training populations and unknown registry-to-trial transportability remain.

## 7. Fitted coefficients and stability

- `M27B_ECOG_CHANGE`: b mean 0.456278 (SD 0.037577, range 0.396517–0.528483); g mean 0.023590 (SD 0.021158, range -0.021701–0.054736); g positive folds 13/15, negative 2/15, zero/tie 0/15; bound contacts b lower/upper 0/0, g lower/upper 0/0; KKT all satisfied `True`.
- `M27B_ECOG_LATEST_CONTROL`: b mean 0.450895 (SD 0.037200, range 0.393593–0.518455); g mean 0.052939 (SD 0.016672, range 0.022799–0.080244); g positive folds 15/15, negative 0/15, zero/tie 0/15; bound contacts b lower/upper 0/0, g lower/upper 0/0; KKT all satisfied `True`.
- `M27B_ECOG_NOISE_CONTROL`: b mean 0.462064 (SD 0.038079, range 0.396796–0.527678); g mean -0.036743 (SD 0.032307, range -0.092044–0.043652); g positive folds 2/15, negative 13/15, zero/tie 0/15; bound contacts b lower/upper 0/0, g lower/upper 0/0; KKT all satisfied `True`.
- Matched g=0 Cox calibration b0 positive in all folds and preserves original REF ranking. Full per-fold coefficients, objectives, iterations, gradients and KKT diagnostics are in `reports/m27b_coefficient_diagnostics.json`.

## 8. Held-out partial likelihood and calibration diagnostic

- `M27B_ECOG_CHANGE` held-out Δ log partial likelihood / validation event vs matched g=0: mean -0.000740683381, fold range -0.004158314246 to +0.001124458526, positive folds 5/15.
- `M27B_ECOG_LATEST_CONTROL` held-out Δ log partial likelihood / validation event vs matched g=0: mean +0.000186402651, fold range -0.008854418002 to +0.007060979456, positive folds 8/15.
- `M27B_ECOG_NOISE_CONTROL` held-out Δ log partial likelihood / validation event vs matched g=0: mean -0.002412847585, fold range -0.013685681301 to +0.002397921012, positive folds 8/15.
- Calibration diagnostic (not selectable): fallback single-linear folds 0, all rank/tie preservation `True`, calibrated REF delta vs matched g=0 mean -0.002036410102, challenger minus calibration delta mean +0.001295726721, closed challenger likelihood gain folds 7/15. No pooled OOF likelihood-ratio test, chi-square significance, p-value or multiplicity procedure was used; likelihood never replaces Harrell C as primary.

## 9. ECOG thinning, complete dropout and availability robustness

| Scenario | Row | Stressed primary | Δ vs equally stressed REF | Δ vs own clean | Fault/handling |
|---|---|---:|---:|---:|---|
| `clean` | `REF_K05_P3` | 0.652184005916 | +0.000000000000 | +0.000000000000 | clean-fitted state reused |
| `clean` | `M27B_ECOG_CHANGE` | 0.651738219527 | -0.000445786389 | +0.000000000000 | clean-fitted state reused |
| `clean` | `M27B_ECOG_LATEST_CONTROL` | 0.650963277390 | -0.001220728526 | +0.000000000000 | clean-fitted state reused |
| `clean` | `M27B_ECOG_NOISE_CONTROL` | 0.649461607415 | -0.002722398501 | +0.000000000000 | clean-fitted state reused |
| `S_ECOG_75pct` | `REF_K05_P3` | 0.647535165912 | +0.000000000000 | -0.004648840005 | clean-fitted state reused |
| `S_ECOG_75pct` | `M27B_ECOG_CHANGE` | 0.646597407592 | -0.000937758320 | -0.005140811936 | clean-fitted state reused |
| `S_ECOG_75pct` | `M27B_ECOG_LATEST_CONTROL` | 0.646326288151 | -0.001208877761 | -0.004636989239 | clean-fitted state reused |
| `S_ECOG_75pct` | `M27B_ECOG_NOISE_CONTROL` | 0.645362340342 | -0.002172825569 | -0.004099267072 | clean-fitted state reused |
| `S_ECOG_50pct` | `REF_K05_P3` | 0.648670445767 | +0.000000000000 | -0.003513560150 | clean-fitted state reused |
| `S_ECOG_50pct` | `M27B_ECOG_CHANGE` | 0.648440339885 | -0.000230105881 | -0.003297879642 | clean-fitted state reused |
| `S_ECOG_50pct` | `M27B_ECOG_LATEST_CONTROL` | 0.647871269634 | -0.000799176133 | -0.003092007756 | clean-fitted state reused |
| `S_ECOG_50pct` | `M27B_ECOG_NOISE_CONTROL` | 0.647543726312 | -0.001126719455 | -0.001917881103 | clean-fitted state reused |
| `S_ECOG_DROPOUT` | `REF_K05_P3` | 0.648757444570 | +0.000000000000 | -0.003426561346 | REFERENCE_ROW |
| `S_ECOG_DROPOUT` | `M27B_ECOG_CHANGE` | 0.648757444570 | +0.000000000000 | -0.002980774957 | EXACT_RANK_AND_TIES_EQUAL_STRESSED_REF |
| `S_ECOG_DROPOUT` | `M27B_ECOG_LATEST_CONTROL` | 0.648757444570 | +0.000000000000 | -0.002205832820 | EXACT_RANK_AND_TIES_EQUAL_STRESSED_REF |
| `S_ECOG_DROPOUT` | `M27B_ECOG_NOISE_CONTROL` | 0.648757444570 | +0.000000000000 | -0.000704162845 | EXACT_RANK_AND_TIES_EQUAL_STRESSED_REF |
- Complete ECOG dropout ranking/tie invariance: all folds/arms exact `True`; violation count 0.
- Stress use is registry sensitivity only, never trial performance; no refitting under stress; affected reference features and new contrast recomputed from remaining eligible ECOG observations with frozen clean state.

## 10. Decision rules and status

- `1_clean_primary_delta_vs_ref_at_least_plus_0_001`: pass `False` (observed `-0.000445786388661884` vs threshold `0.001`).
- `2_nonnegative_clean_repeat_deltas_at_least_two_of_three`: pass `False` (observed `0` vs threshold `2`).
- `3_stress_75pct_delta_vs_equally_stressed_ref_at_least_minus_0_002`: pass `True` (observed `-0.0009377583199770001` vs threshold `-0.002`).
- `4_stress_50pct_delta_vs_equally_stressed_ref_at_least_minus_0_002`: pass `True` (observed `-0.00023010588125671472` vs threshold `-0.002`).
- `5_clean_challenger_delta_strictly_exceeds_latest_control_delta`: pass `True` (observed `None` vs threshold `None`).
- `6_clean_challenger_delta_strictly_exceeds_noise_control_delta`: pass `True` (observed `None` vs threshold `None`).
- `7_complete_ecog_dropout_preserves_stressed_ref_ranking_and_ties_exactly`: pass `True` (observed `None` vs threshold `None`).
- `8_all_mandatory_support_integrity_numerical_checks_pass`: pass `True` (observed `None` vs threshold `None`).
- Uncertainty override applies `False`: clean 95% bootstrap interval [-0.001993275566, +0.001075486753] vs condition low <= -0.002 and high >= +0.001.
- **Final scientific status: `M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED`**. All point rules passed `False`; required support/integrity/numerical checks passed `True`. No automatic promotion; stop after M27B.

## 11. Runtime, memory, verification, privacy and limitations

- CPU-only campaign wall 96.58 s (budget 3600 s), peak RSS 302888 KiB (~0.289 GiB; target 2.0 GiB, hard ceiling 10.0 GiB). Stage timings in `reports/m27b_runtime_resources.json`.
- Mandatory synthetic/numerical verification: 13 checks, failed `[]`, status **PASS**; reference verification **PASS**.
- All committed reports are aggregate-only with no patient identifiers; patient-level predictions/noise mappings/standardized contrast/checkpoints are only under ignored `artifacts/m27b/`.
- Limitations: exploratory single-candidate comparison; repeated development folds and historical adaptive reuse; fixed-prediction conditional bootstrap uncertainty excludes model-refitting/selection uncertainty; overlapping training populations; weak effects near 0.001 often unresolved with 974 repeatedly reused patients; registry-only evidence; unknown registry-to-trial transportability; no clinical/trial claim; failure is not proof of absence of ECOG information; calibration diagnostic cannot be selectable or trigger promotion.
- Stop immediately after M27B; no M28, notebook, Kaggle submission, confirmation access, full-data refit or K05 modification. Await Architect review and Owner authorization.
