# 15 — Challenge to the Architect (Phase VIII, 16 questions)

Written after Phase I was frozen and after the diagnostics in `05`–`14`. Where I praise a
decision I say so; I have not manufactured criticism. Evidence labels as in `17`.

**1. What would I have done differently?** (a) Declared, before the first model, the *resolution*
of the validation design (paired SE, minimum detectable effect, test statistic) and refused to
run screens whose MDE exceeded their hypothesised effect (`11` §1: component level ≈ 0.012–0.015,
ensemble level ≈ 0.004–0.005 versus effects of 0.001–0.005 under test). (b) Judged information
blocks with a nested likelihood test and used ΔC only as an effect size (`09`; Cook, Demler,
Pepe in `13`). (c) Kept one fixed, wide analysis set for all information blocks rather than
injecting each into locked-hyperparameter trees. (d) Spent less on governance volume. The
project's sheer discipline — frozen folds, hash-pinned evidence, a consumed-once confirmation
partition — is excellent and would stay.

**2. Most consequential mistake.** Using ΔC with gates of +0.001/+0.005 (and 4-of-5 folds) as the
decision statistic for information. It has ≈ 11% power at a true +0.0026 and ≈ 34% at +0.0068
(`11` §2) while the project's *accepted* gate level (+0.001) is exceeded by chance in ≈ 12% of
null cohorts. Dozens of milestones were judged by it; "negative" mostly means "not resolved"
(F-07, HIGH, VERIFIED_BY_DIAGNOSTIC).

**3. Which decision deserves reversal?** The reading of the information-injection results
(M12C prior sequence, M13, M16/16.1, M24A ECG, M21 categorical) as rejection. Where the
ledgers mark them CONDITIONAL-reopen (M12C-P, M16.1, M20 mild tilt), treat them as *unresolved*
and re-test with the likelihood-based screen (`16`, `RECOMMENDED_NEXT_EXPERIMENT.md`). Not a reversal of the
decision to stop at K05 as an experimental release — that was correct.

**4. Which decision was right and should stay closed?** (i) No further use of the confirmation
partition. (ii) M26's *implementation* verification (I found no defect). (iii) Excluding
visit-count/acquisition-proxy features: the proxies carry no marginal signal (C 0.496–0.504; `04`).
(iv) Not tuning on the public score. (v) The PEM time-varying objective as an *engineering* route is
sound; it simply has little to find.

**5. Overinvested in objective-function engineering?** Yes (F-05, MEDIUM). The measured headroom
of a perfectly specified, perfectly estimated censoring-aware scalarisation at plausible
non-proportionality is ≈ 0.001–0.004 (`07` §4); latent-D M26 captures a fraction; under
PH every scalarisation is identical. M19–M21 (objective/offset/representation tilts of component C)
and M26 together are the same family: all standalone-C gains (≤ +0.007) vanished in the ensemble.

**6. Overinvested in governance/testing vs scientific exploration?** Moderately. 926 tests, a 295 kB →
17.8 kB AGENTS.md compaction caused by truncation, and ~12 milestones in one day (12-26) are
signs that process throughput exceeded scientific information per milestone. Governance protected
the project from leakage — worth its cost — but the *same* effort aimed at statistical power
would have changed more decisions. (Judgement, partly SUPPORTED_BY_SOURCE_REVIEW.)

**7. Has the validation framework become a barrier?** Yes in one specific way: not the folds, but
the *decision statistic and gates* (Q2) and the fixed, locked hyperparameters of A/B that make any
added column cost a few thousandths (`11` §4: noise-only 6-column block −0.0059; PLAUSIBLE, one
control). Together they make the framework unable to detect a real +0.003.

**8. Has dataset reuse weakened selection conclusions?** Materially for fine differences,
not for the coarse structure. The coarse regime structure (linear 0.616–0.631 → depth-2 trees
0.640–0.643 → ensemble ≈ 0.650) is large relative to SE and reproduced across independent
milestones. K05 vs K03 (+0.0025) lies inside the project's own simulated null-selection band
(0.0011–0.0034) and N07 vs N08 was decided by +0.0002. 15 folds are 3 repeats of one
974-patient sample; the confirmation read (K03 0.6057 vs 0.6499) already shows ≈ 1.5 SD optimism.

**9. Could a marginally weaker registry model transfer better?** Yes, plausibly: (a) fewer
common-cause dependencies (metastatic block ≈ 0.03 C, every component), (b) a model that gives up
0.002 registry C for lower reliance on sparse blocks, (c) within-stratum versus between-stratum
composition effects of ≤ 0.01–0.03 (`12` §4). Not testable locally; no claim made.

**10. Is there a legitimate opportunity for substantial improvement beyond the public score?**
Arithmetic says the headroom is in the trial half (`12` §1: R ≤ 0.66 for everyone; 0.82
requires T ≥ 0.98). Local registry evidence identifies **no** registry-measurable lever larger
than ≈ 0.007. A substantial gain, if one exists, is information/transport driven and cannot be
verified here. I do not recommend probing the leaderboard.

**11. Information-limited ceiling?** Evidence points that way for the registry: no univariate screen > 0.59,
longitudinal reliance ≤ 0.005, and all structurally different learners land at ≈ 0.64–0.65. The
evidence does not prove the ceiling: the resolution to see +0.003 never existed (Q12).

**12. Lack of evidence vs evidence of absence?** Yes — the central conceptual error. The ΔC
test detects +0.003 about once in ten tries; its negative outcome is expected under the alternative.
Same for M26: under a correctly specified HR ratio of 1.5 per SD, held-out ΔC (TV − PH) was
negative at every penalty (`06`).

**13. Why did M26 fail?** Ranking by contribution (all VERIFIED_BY_DIAGNOSTIC unless noted):
(1) *statistical power/penalty*: ≈ 75% of any interaction signal removed; held-out ΔC negative
even for strong true effects; (2) *function class/predictor information*: 39 columns, linear —
excludes the +0.011–0.014 depth-2 tree structure; (3) *scalarisation*: latent-D Borda is
suboptimal under crossing hazards with censoring, headroom ≤ 0.004; (4) *mathematics*: correct
(no defect); (5) *data*: little non-proportional structure to find at this size. Not
primarily mathematics or implementation.

**14. Should M27 joint longitudinal trajectory get priority?** No, not first. Registry evidence
for its premise is weak: longitudinal reliance ≈ 0.005, ECG/QoL ≤ 0.0014, 80% unchanged ECOG,
two-timepoint QoL, increment of the rich member *not* increasing with schedule completeness
(`12` §3). Its engineering cost is highest on the list and its evaluation would again use ΔC
gates. Keep as a candidate only if the likelihood-based screen finds longitudinal-state
information (staleness-free state/slope blocks) with q < 0.10.

**15. Entirely different approach?** Replace the *decision procedure* (ΔC gates) with a
likelihood-based block-information screen, then integrate only what passes through a low-variance
route; and document the metastatic block as a common-cause dependency to be stress-tested in any
release (block-removal scenarios already exist). Neither conflicts with the current roadmap's
governance; both conflict with its ordering.

**16. One additional campaign.** `RECOMMENDED_NEXT_EXPERIMENT.md`: the **Block Information
Resolution Study (BIRS)** — a pre-registered, likelihood-ratio screen of ≤ 8 information blocks
against a cross-fitted K05 baseline with permutation and spike-in controls (CPU minutes). Its
output is a ranked, statistically calibrated list of what is, and is not, still missing; only
blocks that pass enter any later modelling campaign.
