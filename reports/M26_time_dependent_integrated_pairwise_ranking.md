# M26 — Time-Dependent Integrated Pairwise Survival Ranking

**Principal status:** `M26_NEGATIVE_OR_INCONCLUSIVE_RESULT` · Date 2026-12-28

- Starting checkpoint: `ec5b2596071b699ce3a86db07d6f7ed0c6e04f90`
- Config SHA-256: `245b94a2a69a4fa5017cf3d090fd8c6663e35ebda4dbfe437ade9286e946f991` · Experiment fingerprint: `9f176253bdc4dbb497e2c4d937abdd9e6c25935f903658bc8f90829ed6f368ba`
- Scope: CPU-only frozen 974-patient M3 development partition (515 events/459 censored), 15 frozen outer folds; no confirmation/hidden-test access, full-data refit, external data, GPU, notebook, submission or promotion.

## 1. Reference verification

- REF_K03 clean primary `0.649927529242` (expected `0.649927529242`, abs diff `0.000e+00`); worst frozen `0.642222758886`, mean frozen `0.647185483631`, worst schedule `0.645894920163`, mean schedule `0.648129485001`.
- REF_K05_P3 (P3 complete linked-field exclusion) clean primary `0.652184005916` (expected `0.652184005916`, abs diff `0.000e+00`), max prediction diff vs M25R.2 24-scenario artifacts `0.000e+00`.
- Reference verification status: **PASS**.

## 2. Numerical verification and interval support

- Synthetic mandatory checks: `28` checks, all passed `True`; gradient max scale-aware error `6.724e-10`; PH identity max abs error `3.331e-16`; pair quadrature max error `1.110e-16`; RMST quadrature max error `0.000e+00`.
- Interval event support: at least 20 observed progression events in every interval of every outer-training fold (see `reports/m26_interval_support.json`).

## 3. Locked eleven-row panel — clean development results

| Row | Candidate | Role | Clean primary | Repeat 2027 | Repeat 2028 | Repeat 2029 | Fold SD | Δ vs K05_P3 | Δ vs K03 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `REF_K03` | secondary_mandatory_reference | 0.649927529242 | 0.656512461210 | 0.650908663028 | 0.642361463488 | 0.021004403327 | -0.002256476674 | +0.000000000000 |
| 2 | `REF_K05_P3` | primary_competitive_reference | 0.652184005916 | 0.657921752388 | 0.654120142525 | 0.644510122836 | 0.021759561059 | +0.000000000000 | +0.002256476674 |
| 3 | `M26_PH_RISK` | experimental_ph_risk | 0.628168928951 | 0.631812095225 | 0.628086120761 | 0.624608570869 | 0.021697822995 | -0.024015076965 | -0.021758600291 |
| 4 | `M26_PH_PAIR` | experimental_ph_pair | 0.628168928951 | 0.631812095225 | 0.628086120761 | 0.624608570869 | 0.021697822995 | -0.024015076965 | -0.021758600291 |
| 5 | `M26_TV_RMST` | experimental_tv_rmst | 0.628078387766 | 0.631265660826 | 0.627574737202 | 0.625394765270 | 0.021952429098 | -0.024105618150 | -0.021849141476 |
| 6 | `M26_TV_PAIR` | experimental_tv_pair | 0.628120296888 | 0.631884563422 | 0.628048297005 | 0.624428030236 | 0.021923990714 | -0.024063709028 | -0.021807232354 |
| 7 | `M26_TV_PAIR_FINITE` | experimental_tv_pair_finite | 0.627821650925 | 0.631238551660 | 0.627583214714 | 0.624643186400 | 0.021902272646 | -0.024362354991 | -0.022105878317 |
| 8 | `M26_ENS_PH_PAIR` | experimental_complementary_ensemble | 0.649929565454 | 0.654956250080 | 0.651311635460 | 0.643520810820 | 0.022300867629 | -0.002254440463 | +0.000002036211 |
| 9 | `M26_ENS_TV_RMST` | experimental_complementary_ensemble | 0.649934628516 | 0.654935318256 | 0.651479937635 | 0.643388629657 | 0.022252310723 | -0.002249377400 | +0.000007099274 |
| 10 | `M26_ENS_TV_PAIR` | primary_competitive_candidate | 0.649974906060 | 0.654954616217 | 0.651488308020 | 0.643481793942 | 0.022306789181 | -0.002209099856 | +0.000047376818 |
| 11 | `M26_ENS_TV_PAIR_FINITE` | experimental_complementary_ensemble | 0.649916041541 | 0.654684326710 | 0.651740422972 | 0.643323374941 | 0.022256940312 | -0.002267964375 | -0.000011487701 |

### All 15 clean fold C-indices

| Candidate | 2027:0 | 2027:1 | 2027:2 | 2027:3 | 2027:4 | 2028:0 | 2028:1 | 2028:2 | 2028:3 | 2028:4 | 2029:0 | 2029:1 | 2029:2 | 2029:3 | 2029:4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.637096146 | 0.664902642 | 0.676234593 | 0.679402410 | 0.624926514 | 0.646083056 | 0.673787343 | 0.628461727 | 0.652192386 | 0.654018802 | 0.679826955 | 0.651567524 | 0.623231084 | 0.631349475 | 0.625832280 |
| `REF_K05_P3` | 0.635422343 | 0.665104630 | 0.681611382 | 0.681704051 | 0.625766356 | 0.642719047 | 0.682300032 | 0.631892819 | 0.659585316 | 0.654103498 | 0.682750019 | 0.644935691 | 0.627975460 | 0.634778192 | 0.632111252 |
| `M26_PH_RISK` | 0.606773063 | 0.626484609 | 0.641574986 | 0.675594242 | 0.608633577 | 0.615033640 | 0.640780597 | 0.617637448 | 0.646668933 | 0.620309986 | 0.663418817 | 0.622427653 | 0.608220859 | 0.599898408 | 0.629077118 |
| `M26_PH_PAIR` | 0.606773063 | 0.626484609 | 0.641574986 | 0.675594242 | 0.608633577 | 0.615033640 | 0.640780597 | 0.617637448 | 0.646668933 | 0.620309986 | 0.663418817 | 0.622427653 | 0.608220859 | 0.599898408 | 0.629077118 |
| `M26_TV_RMST` | 0.607318023 | 0.626242223 | 0.642484904 | 0.674840978 | 0.605442177 | 0.614260305 | 0.641342756 | 0.616738829 | 0.644459551 | 0.621072245 | 0.664821888 | 0.624839228 | 0.609693252 | 0.598205215 | 0.629414244 |
| `M26_TV_PAIR` | 0.607785130 | 0.625919043 | 0.641492266 | 0.676012722 | 0.608213656 | 0.615110974 | 0.641182139 | 0.617392370 | 0.646838885 | 0.619717117 | 0.664198301 | 0.621704180 | 0.606584867 | 0.600575686 | 0.629077118 |
| `M26_TV_PAIR_FINITE` | 0.606928766 | 0.625999838 | 0.643146662 | 0.674171409 | 0.605946082 | 0.612945635 | 0.641904915 | 0.616003594 | 0.646159075 | 0.620902854 | 0.662951126 | 0.624598071 | 0.611002045 | 0.597104639 | 0.627560051 |
| `M26_ENS_PH_PAIR` | 0.630439860 | 0.659933748 | 0.679791546 | 0.681369267 | 0.623246830 | 0.637847034 | 0.674991969 | 0.631892819 | 0.659840245 | 0.651986110 | 0.686257697 | 0.644453376 | 0.625930470 | 0.628682696 | 0.632279815 |
| `M26_ENS_TV_RMST` | 0.630906968 | 0.659529773 | 0.679874266 | 0.680950787 | 0.623414798 | 0.637847034 | 0.674991969 | 0.632056205 | 0.660010197 | 0.652494283 | 0.686257697 | 0.644292605 | 0.625685072 | 0.628259397 | 0.632448378 |
| `M26_ENS_TV_PAIR` | 0.630517711 | 0.660014543 | 0.679791546 | 0.681034483 | 0.623414798 | 0.638156368 | 0.675072278 | 0.632301283 | 0.660010197 | 0.651901414 | 0.686647439 | 0.644292605 | 0.625930470 | 0.628090078 | 0.632448378 |
| `M26_ENS_TV_PAIR_FINITE` | 0.630906968 | 0.659772158 | 0.679047068 | 0.680448611 | 0.623246830 | 0.637692367 | 0.676116287 | 0.632219590 | 0.660010197 | 0.652663674 | 0.686179749 | 0.644372990 | 0.625357873 | 0.627920759 | 0.632785504 |

## 4. Paired comparisons and bootstrap

Paired patient-level stratified bootstrap: B=2000, seed=3201, valid replicates `2000`, common weights across panel/folds/repeats, fixed OOF predictions. Frequencies are not posterior probabilities.

| Comparison | Clean Δ | 95% CI | W/L/T | Nonneg folds | Bootstrap mean Δ | Bootstrap SD | P(Δ>0) descriptive |
|---|---:|---|---:|---:|---:|---:|---:|
| `M26_PH_RISK` − `REF_K05_P3` | -0.024015076965 | [-0.036476999055, -0.011237688927] | 0/15/0 | 0/15 | -0.024093235046 | 0.006446528330 | 0.0000 |
| `M26_PH_RISK` − `REF_K03` | -0.021758600291 | [-0.035828667822, -0.007796795633] | 1/14/0 | 1/15 | -0.021860379837 | 0.007165849882 | 0.0010 |
| `M26_PH_PAIR` − `REF_K05_P3` | -0.024015076965 | [-0.036476999055, -0.011237688927] | 0/15/0 | 0/15 | -0.024093235046 | 0.006446528330 | 0.0000 |
| `M26_PH_PAIR` − `REF_K03` | -0.021758600291 | [-0.035828667822, -0.007796795633] | 1/14/0 | 1/15 | -0.021860379837 | 0.007165849882 | 0.0010 |
| `M26_TV_RMST` − `REF_K05_P3` | -0.024105618150 | [-0.036648872817, -0.011516044536] | 0/15/0 | 0/15 | -0.024190197996 | 0.006480134447 | 0.0000 |
| `M26_TV_RMST` − `REF_K03` | -0.021849141476 | [-0.035958271298, -0.007896095721] | 1/14/0 | 1/15 | -0.021957342787 | 0.007196799954 | 0.0010 |
| `M26_TV_PAIR` − `REF_K05_P3` | -0.024063709028 | [-0.036350468308, -0.011401255817] | 0/15/0 | 0/15 | -0.024139570253 | 0.006444634496 | 0.0000 |
| `M26_TV_PAIR` − `REF_K03` | -0.021807232354 | [-0.035749313018, -0.007975192779] | 1/14/0 | 1/15 | -0.021906715044 | 0.007158343044 | 0.0010 |
| `M26_TV_PAIR_FINITE` − `REF_K05_P3` | -0.024362354991 | [-0.037035265926, -0.011653713194] | 0/15/0 | 0/15 | -0.024444448337 | 0.006462541355 | 0.0000 |
| `M26_TV_PAIR_FINITE` − `REF_K03` | -0.022105878317 | [-0.036149237893, -0.008103919933] | 1/14/0 | 1/15 | -0.022211593128 | 0.007188882571 | 0.0010 |
| `M26_ENS_PH_PAIR` − `REF_K05_P3` | -0.002254440463 | [-0.004968650554, +0.000613078580] | 3/11/1 | 4/15 | -0.002257317638 | 0.001427954677 | 0.0640 |
| `M26_ENS_PH_PAIR` − `REF_K03` | +0.000002036211 | [-0.004864333655, +0.005156760286] | 8/7/0 | 8/15 | -0.000024462429 | 0.002568436386 | 0.4995 |
| `M26_ENS_TV_RMST` − `REF_K05_P3` | -0.002249377400 | [-0.004977504544, +0.000719225556] | 4/11/0 | 4/15 | -0.002250033906 | 0.001434506098 | 0.0655 |
| `M26_ENS_TV_RMST` − `REF_K03` | +0.000007099274 | [-0.004925128477, +0.005172579463] | 8/7/0 | 8/15 | -0.000017178697 | 0.002567045968 | 0.4975 |
| `M26_ENS_TV_PAIR` − `REF_K05_P3` | -0.002209099856 | [-0.004915828084, +0.000708646139] | 4/11/0 | 4/15 | -0.002210206096 | 0.001429505963 | 0.0680 |
| `M26_ENS_TV_PAIR` − `REF_K03` | +0.000047376818 | [-0.004853796279, +0.005133031477] | 8/7/0 | 8/15 | +0.000022649113 | 0.002566328692 | 0.5065 |
| `M26_ENS_TV_PAIR_FINITE` − `REF_K05_P3` | -0.002267964375 | [-0.004966714626, +0.000699935657] | 4/11/0 | 4/15 | -0.002264751444 | 0.001445832800 | 0.0625 |
| `M26_ENS_TV_PAIR_FINITE` − `REF_K03` | -0.000011487701 | [-0.004979357707, +0.005115108961] | 8/7/0 | 8/15 | -0.000031896235 | 0.002579946214 | 0.4950 |
| `M26_TV_PAIR_FINITE` − `M26_TV_RMST` | -0.000256736841 | [-0.001077704634, +0.000529630568] | 5/10/0 | 5/15 | -0.000254250342 | 0.000413494851 | 0.2700 |
| `M26_TV_PAIR` − `M26_PH_PAIR` | -0.000048632064 | [-0.000537515667, +0.000419547719] | 7/7/1 | 8/15 | -0.000046335207 | 0.000247200994 | 0.4230 |
| `M26_TV_PAIR` − `M26_TV_PAIR_FINITE` | +0.000298645963 | [-0.001169020791, +0.001772567053] | 9/6/0 | 9/15 | +0.000304878084 | 0.000755217636 | 0.6485 |
| `M26_ENS_TV_PAIR` − `M26_ENS_PH_PAIR` | +0.000045340606 | [-0.000150195443, +0.000242887545] | 9/4/2 | 11/15 | +0.000047111542 | 0.000098081501 | 0.6870 |
| `M26_ENS_TV_PAIR_FINITE` − `M26_ENS_TV_RMST` | -0.000018586975 | [-0.000314485484, +0.000284369227] | 6/7/2 | 8/15 | -0.000014717539 | 0.000155822811 | 0.4685 |
| `M26_PH_RISK` − `M26_PH_PAIR` | +0.000000000000 | [+0.000000000000, +0.000000000000] | 0/0/15 | 15/15 | +0.000000000000 | 0.000000000000 | 0.0000 |

## 5. Mechanism, tail, censoring, time-bin and non-transitivity diagnostics

- Primary mechanistic comparison `M26_TV_PAIR_FINITE − M26_TV_RMST`: clean Δ `-0.000256736841`, positive repeats `1/3`, passes locked threshold `False`.
- Time-dependent `M26_TV_PAIR − M26_PH_PAIR`: clean Δ `-0.000048632064`, positive repeats `1/3`, stable departure `True`, passes locked threshold `False`.
- PH identity ordering checks passed: `True`; max matrix identity error `9.159e-16`.
- Survival-crossing, time-bin decomposition, tail sensitivity, censoring-weighted reference sensitivity and non-transitivity diagnostics are recorded in their dedicated reports; they are descriptive only and never drive selection.

## 6. Robustness and pseudo-domain evidence

- Declared scenarios: 30 (13 frozen + 7 schedule + 6 M12C feature-block + 4 M25R.2 temporal); unique-effective scenarios: 23; structural no-ops: ['M12C_S_CM_DETAIL_ABSENT', 'M12C_S_MH_DETAIL_ABSENT', 'M12C_S_TOX_DETAIL_UNAVAILABLE', 'S01', 'S04']; duplicates: {'SCHED_COMPLETE_QOL_DROPOUT': 'S05b_qol_absent', 'M12C_S_PRIOR_MODALITIES_UNAVAILABLE': 'S05e_prior_history_absent'}.
- Clean-fitted state reused for all validation-only stresses; outcomes, training preprocessing, hazard models, reference models, ECDF references, ensemble weights and reference hazards kept frozen.
- Primary candidate robustness summary and route gates are in `reports/m26_paired_comparisons.json` and `reports/m26_robustness_results.json`.

## 7. Decision

- Route A (clean improvement) passed: `False`
- Route B (robustness improvement) passed: `False`
- Mechanistic evidence finite-horizon pair vs RMST: `False`
- Mechanistic evidence time-dependent vs PH: `False`
- Principal status: **`M26_NEGATIVE_OR_INCONCLUSIVE_RESULT`**; qualifying route authorizes only subsequent Architect review, never automatic promotion.

## 8. Runtime, memory, limitations and integrity

- Campaign wall seconds `264.32` (budget 3600 s), peak RSS `477904` KiB (~0.456 GiB), CPU-only, no new dependencies.
- Limitations: model pair probabilities are not clinical probabilities; reference-averaged pair ranking is not claimed universally Bayes-optimal; tail extrapolation beyond observed follow-up; marginal censoring sensitivity does not solve informative censoring; repeated development folds and accumulated selection; registry-only evidence cannot identify trial outcomes or combined score; no promotion, notebook, Kaggle execution or submission.
