# M26X — Independent Grand Challenge Scientific Review

**Principal status: `M26X_COMPLETE_MATERIAL_CORRECTION_REQUIRED`**
(no breakthrough candidate; no compelling new modelling direction; the corrections concern *how the programme draws conclusions*, plus one recommended experiment that fixes it.)

Start checkpoint `1e619bcdaa8fe322e160eb54a17885f44cfcbf02` (branch `master`, private origin, clean tree).
Frozen Phase I report: `reports/m26x/01_independent_first_principles.md`, SHA-256
`a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca` (written before the project history was read, with one disclosed deviation: STATUS.md read after the freeze).
Population: 974 development registry patients (515 events / 459 censored), 15 frozen folds. Confirmation partition not accessed. All results are **registry evidence**; none is a trial or combined score.

## 1. Direct conclusions

| question | conclusion | evidence class |
|---|---|---|
| M26 mathematics | Correct. Likelihood, zero-sum parameterisation, pair functional, PH identity (tanh(ΔLP/2)), finite-horizon mass conservation, reference-average identity all re-derived and numerically confirmed; objective strictly convex. | VERIFIED_BY_DERIVATION + DIAGNOSTIC (`05`) |
| M26 implementation | Faithful: independent loop-based oracle agrees to 0–1.7e-9. Minor hygiene items only (dead constructs, count-axis representation, PH duplicates in the panel). | VERIFIED_BY_DIAGNOSTIC (`10`) |
| Regularisation | λ_γ = 0.5 at n ≈ 779 removes ≈ 75% of an interaction signal (recovery slope 0.24); held-out ΔC (TV−PH) is negative at every penalty and every effect size tested (HR ratio up to 1.8/SD). | VERIFIED_BY_DIAGNOSTIC (`06`) |
| Metric alignment | M26 optimises a *latent* pair preference; the official metric weighs *observed* pairs by G_iG_j. Under PH nothing changes; under crossing hazards with censoring latent-D Borda is suboptimal (33.8% / 2.5% optimal vs 94.7% / 86.2% for the censoring-weighted Borda), sign reversals exist. M26's censoring diagnostic does not test this. Harrell vs Uno/truncated C changes no M26 conclusion. | VERIFIED_BY_DIAGNOSTIC (`07`,`08`) |
| Validity of the negative result | **Weak.** It is expected under both the null and a moderately strong alternative, so it should be recorded INCONCLUSIVE (BELOW_RESOLUTION), not "refuted". | F-04 (HIGH) |
| Value of reopening M26 | Low. Even a perfect censoring-aware scalarisation gains ≈ 0.001–0.004 at plausible non-proportionality (below resolution). Suspend objective engineering; reopen only if the block-level likelihood screen finds non-linear structure. | F-05 |
| Value of M27 (joint longitudinal trajectory) | Low priority now. Registry reliance on longitudinal blocks ≈ 0.005, ECG ≤ 0.0014, QoL ≤ 0.0007; 80% of patients have unchanged ECOG; the rank member's increment does **not** grow with schedule completeness. Premise should be tested first. | F-11 |
| Largest strategic weakness | Using ΔC with gates (+0.001, 4-of-5 folds, +0.005 worst stress) as the decision statistic for information: 11% power at a true ΔC of +0.0026, 34% at +0.0068, versus 54% / 97.5% for a nested likelihood-ratio test. Much of the "negative" history is "unresolved". | F-07 (HIGH), literature F-19 |
| Confidence | High on M26 mathematics/implementation; high on the simulation-based claims *within their stated assumptions* (stylised hazards; sim censoring 29%); medium on the strategic reading of history (ledgers delegated and spot-checked); low on any statement about the trial (untestable locally). | — |

## 2. Principal findings (details in `17_findings_register.json`, 27 findings: 0 CRITICAL, 2 HIGH, 10 MEDIUM, 5 LOW, 10 OBSERVATION)

1. **F-07 (HIGH)** ΔC gates under-power the project's information screens (above).
2. **F-04 (HIGH)** M26's negative result has little evidential weight (penalty/power/function class).
3. **F-03 / F-08 (MEDIUM)** The scalarisation and the censoring diagnostic do not address the observed-pair objective.
4. **F-10 (MEDIUM)** Metastatic status/flags are a common-cause dependency: removing them costs 0.027–0.032 C in *every* component, an order of magnitude more than any other block.
5. **F-11 / F-22 (MEDIUM)** No schedule-completeness dose-response; the K02→K03 public jump is unexplained by registry evidence.
6. **F-12 (MEDIUM, PLAUSIBLE)** An apparent feature-addition cost in locked-hyperparameter trees (noise-only 6-column block −0.0059) would explain the history of tree-level information injections returning "no gain".
7. **F-23 (OBSERVATION)** Registered pilot: a 6-feature prior-therapy-interval panel adds nothing at tree level (−0.0034 vs reference; +0.0025 vs permuted control, CI [−0.0098, +0.0135]); pilot rule not met.
8. Pair-mass structure (F-14): 42.9% event/event (C ≈ 0.61), 45.0% event vs long-censored (C ≈ 0.69), 12.1% event vs short-censored; 56.6% of pairs have earlier events at 200–730 d.

## 3. Overlooked information, mathematics, structure

* Overlooked mathematics: the *statistical test* for added information (nested Cox likelihood ratio on a cross-fitted baseline score) versus ΔC; and the observed-pair weight G_iG_j under crossing hazards. Both quantified.
* Overlooked information: none with a registry-visible large effect. The registry has no univariate screen above 0.59; the strongest non-baseline signal (prior-therapy interval, C 0.592 inverted, n = 500) shows no net tree-level benefit. Observation-process proxies carry no marginal signal (0.496–0.504).
* Competitive/transfer: with R_registry ≲ 0.66 for any team, 0.82 requires C_trial ≥ 0.98 (algebra); the headroom lies in the trial half and is untestable here. No leaderboard probing is recommended.

## 4. Single recommended experiment

**BIRS — Block Information Resolution Study** (`RECOMMENDED_NEXT_EXPERIMENT.md`, 27 sections): a pre-registered likelihood-ratio screen of ≤ 8 documented information blocks against the cross-fitted K05 baseline score, with within-decile permutation, acquisition-proxy negative controls, spike-in power calibration, BH q ≤ 0.10 and ΔC as effect size only. ≈ 10 CPU-minutes, no new model, no new dependency. It beats the existing roadmap because it tests the *premises* of the candidate next milestones (including M27) with a statistic that has power at n = 974, and returns a calibrated "no" where the registry can say so. It requires an Architect decision on the reading of AGENTS.md §6 (development-wide inferential analysis vs fold-isolated fallback). Not authorised; not started.

## 5. Ranked alternatives (`16`)

D1 BIRS (recommended) > D2 interaction-structure identification > D4 corrected M26 (censoring-weighted Borda) ≈ D3 joint longitudinal trajectory (deferred) > D5 suspend objective engineering (a decision, not an experiment).

## 6. Deliverables

`reports/m26x/`: `01` (frozen) `02` `03.csv` `04` `05` `06` `07` `08` `09.json` `10` `11` `12` `13` (+`13_literature_registry.json`) `14_exploratory_diagnostics.json` (+ registrations `14a/14b/14c`) `15` `16` `17.json` `18.json` `RECOMMENDED_NEXT_EXPERIMENT.md`; sources in `diagnostics/` (12 scripts). All aggregate-only.

## 7. Resources and diagnostics budget

Scientific diagnostic compute ≈ 950 s wall (cap 3,600 s); new real-data model fits (3 registered specifications) 31.5 CPU-s; peak RSS 521 MB; ≤ 4 threads; CPU only; no new dependency; no GPU. Detail in `14_exploratory_diagnostics.json`.

## 8. Limitations

Registry-only; development population reused many times by the project (selection optimism unquantified); power simulations stylised (censoring 29% vs 47%, B = 60, independent marker, apparent ΔC); historical-ledger classifications delegated and spot-checked; `runner.py` and several tests not read line by line (`18`); one amendment to the diagnostic registration (before any model result) and one post-hoc free analysis (F8), both disclosed and hash-recorded; Raykar et al. 2007 unretrieved; no claim about the trial.

## 9. Verification and privacy

| check | result |
|---|---|
| Frozen Phase I SHA-256 (`sha256sum -c`, from repository root) | OK, `a6e00970…81ca` |
| Pre-existing tracked files changed | none (`git diff` empty against `1e619bc`) |
| `scripts/verify_project_governance.py --json` | PASS, no failures (0.17 s, 24 MiB RSS) |
| Raw CSVs / governance docs / release registry / confirmation artifacts | untouched |
| Patient-ID scan of all 37 new files (1,152 train+test IDs, matched without printing) | 0 hits |
| Secret-like patterns / binaries in new files | none; 532 KiB total |
| `submission.csv` at repository root | absent |
| Full existing suite, excluding the two tests named below | 924 passed, 0 failed, 2 deselected, 321 s wall, 437 MiB peak RSS |
| Two existing governance tests with the M26X files present | **FAIL** (see §10) |
| The same two tests with the M26X files moved aside | PASS (10 passed), files restored and the Phase I hash re-verified |

## 10. Publication blocker (not committed, not pushed)

The Owner-mandated output locations (`reports/m26x/**`, `reports/M26X_independent_grand_challenge_review.md`) lie outside two historical path allowlists:

* `tests/test_governance_migration.py::test_working_tree_changes_against_starting_checkpoint_are_authorized_only` allows only the prefixes `reports/m26_` and `reports/M26_` (and similar). `m26x` does not match.
* `tests/test_m25r_2_evidence.py::test_runtime_candidate_csv_protected_evidence_and_markdown` fails through `novartis_pfs.m25r_2.protection.verify_protected_evidence`, which reports exactly the 37 M26X files as `prohibited_untracked_files`. It uses the equivalent `M26_AUTHORIZED_NEW_*` constants.

A commit would turn both into **permanent** failures. AGENTS.md §19 requires zero failures, and §21 forbids weakening checks. The M26X prompt also forbids editing tests and governance documents, and says to preserve the work, document the blocker and stop. I therefore changed no test, allowlist or governance file, made no commit and did not push. The work is intact as untracked files in the working tree, and `HEAD` is still `1e619bc`.

Options for the Owner/Architect (not decided here):

1. Authorize a versioned governance migration that adds `reports/m26x/` and `reports/M26X_` to those allowlists, then commit these files unchanged.
2. Authorize relocating the deliverables under an already-allowed prefix such as `reports/m26_x…`. Internal cross-references (file names, the frozen Phase I path in its `.sha256`) would need regenerating, and Phase I would have to be re-hashed as a new file.
3. Keep the review local and unpublished.

The same governance family has a stale statement (AGENTS.md §3, "no M26 work is authorized"), recorded as F-16 and left untouched.
