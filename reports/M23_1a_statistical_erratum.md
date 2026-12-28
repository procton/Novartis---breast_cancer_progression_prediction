# M23.1a Statistical Erratum — Leaderboard Uncertainty Algebra and Joint/Controlled Simulations

Status: **PASS** · Milestone M23.1a · Date 2026-12-28
Config SHA-256 `2858f26acde3e638197c34c10ff3b1af8182fc2034b4d1296316585f7e1da762` · Experiment fingerprint `e44ea24cd041d4f539eabff0b1e20e9b422315124c421c144d59afc9e1ec64ed` · Starting accepted checkpoint `39ebdbdb863335e562fb64989d6ddf15533dd391`

## Historical correction (methodological erratum; historical files preserved byte-for-byte)
The accepted relationship is `S = 0.5*R + 0.5*T`, so `T = 2*S - R`, `dT/dR = -1` at fixed combined score and `dT/dS = +2` at fixed registry score.

Historical M23.1 errors identified:
- `reports/m23_1_leaderboard_algebra.json`: all 81 per-cell values of `trial_sensitivity_to_registry_plus_minus_0_01` used `T +/- 0.02` instead of correct registry-only `T -/+ 0.01` (max discrepancy 0.01 per bound); `rounding_interpretation` text stated `±0.01 moves implied trial by ∓0.02`.
- `reports/m23_1_leaderboard_plausibility.md`: sentence said `±0.01 uncertainty in registry moves implied trial by ∓0.02`.
- `src/novartis_pfs/m23_1/stage_b.py` (code path) and `src/novartis_pfs/m23_1/reporting.py` (narrative path) contained the same doubled sensitivity.
- Historical point algebra (`T=2S-R`), feasible/impossible counts (**79 feasible / 2 impossible**), combined-score rounding-only intervals (`S ± 0.005` → `T ± 0.01`), and substantive leaderboard plausibility conclusions were **not** wrong. No historical M23.1 deliverable, code, report or accepted principal status was modified.

## Corrected uncertainty cases
- **Registry uncertainty only ±0.01 at fixed S:** `T` shifts by **∓0.01** (half-width 0.01). `S=0.82, R=0.66 -> T=0.98`; `R in [0.65,0.67]` at `S=0.82 -> T in [0.97,0.99]`.
- **Illustrative combined display rounding only ±0.005 at fixed R:** `T` shifts by **±0.010** (half-width 0.01). `S in [0.815,0.825]` at `R=0.66 -> T in [0.97,0.99]`.
- **Both independent intervals simultaneous worst case:** half-width `2*0.005+0.01 = 0.02`; at `S=0.82, R=0.66` unclipped `T in [0.96,1.00]`.
- A displayed/rounded leaderboard score is an **illustrative rounded value**, not an exact combined C-index. Unclipped mathematical intervals and their intersections with feasible `[0,1]` are reported separately; intervals crossing 0 or 1 are flagged explicitly in `m23_1a_corrected_leaderboard_algebra.json`.
- Full 9×9 matrix recalculated; no interpretation/status changes materially (`m23_1a_correction_integrity.json`).

## Correction B — joint two-study synthetic simulation
Implemented actual combined metric `S=0.5*C_registry+0.5*C_trial` with independent registry and trial synthetic cohorts, study-specific PH event/censoring/risk, within-study Harrell C separately and **never pooled comparable pairs across studies**. Primary 4×6 target grid (registry 0.64–0.70, trial 0.70–0.90), registry n=180/trial n=121, 40% censoring both, 5,000 valid replicates per primary cell; reduced predeclared one-factor-at-a-time sensitivity (sizes, censoring, administrative, bounded informative, extremes). Latent uncensored population C, observed population C under censoring, and finite-sample observed Harrell C are distinguished and reported; 150,000-pair reference per observed-censoring combination and 200,000-pair latent reference per target. Results in `m23_1a_joint_leaderboard_simulation.json`.

## Correction C — controlled selection optimism
Fixed per-study/target signal `a` and noise scale `b=1` via calibrated latent signal and censoring pair model; candidate predictions `a*Z + b*(sqrt(rho_error)*shared_noise + sqrt(1-rho_error)*independent_noise_j)`; total correlation formula `w_signal+(1-w_signal)*rho_error`. Requested correlations 0.70/0.90/0.97/0.99 feasibility at fixed marginal quality assessed explicitly (infeasible targets marked `INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL`; predeclared fallback grid only if needed). Primary marginal candidate targets registry ~0.66/trial ~0.74; secondary ~0.68/~0.80; actual combined metric used for selection; candidate identity/error mechanism preserved between independent public-like and evaluation cohorts; 500 replicates/correlation, counts 1/3/10/30/100. Results in `m23_1a_controlled_selection_optimism.json`.

## Correction D — temporal defensive validation
Research-only versioned policy DT01–DT04 implemented with accepted DT05/DT06 preserved; actual development contains zero future start/surgery >99 rows (strict DT01 zero feature impact), STAGEINITDAY bound <=99 enforced without inventing rejection of positive 1–99 absent explicit official prohibition, timing classes and conservative sensitivities evaluated; no production implementation or model refitting. Details `M23_1a_statistical_temporal_corrections.md`, `m23_1a_temporal_policy*.json`, `m23_1a_temporal_adversarial_verification.json`.
