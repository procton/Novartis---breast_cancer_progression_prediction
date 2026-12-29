# M26X Phase I — Independent first-principles reconstruction

Status: **FROZEN** at the end of Phase I. This file is not edited after the SHA-256 is recorded
(`01_independent_first_principles.sha256`). Later reports may *cite* it and may record where
Phase II/III evidence confirmed or contradicted it, but never by editing this text.

Author role: independent reviewer. Start checkpoint: `1e619bcdaa8fe322e160eb54a17885f44cfcbf02`,
branch `master`, clean tree, private `origin`.

## 0. Exposure and anchoring disclosure (unavoidable and avoidable)

What I had seen before writing this report:

1. **Owner prompt text (unavoidable).** It states the M26 construction: a piecewise-exponential
   hazard with time-dependent coefficients on two clinical axes, an integrated pairwise functional
   `D(i,j)=∫[f_i S_j − f_j S_i]dt`, the proportional-hazards identity `tanh(ΔLP/2)`, a
   reference-average scalarization, the penalties 0.10/0.50, a nominal 0.80/0.20 blend with K05 and an
   "M27 joint longitudinal" proposal. It also states that the Owner reports ≈0.70 public scores and that
   higher public scores exist. I did **not** see M26 numerical results, conclusions, source or tests.
2. **`AGENTS.md` (mandatory).** It names the milestone families M12A…M25R.2, the K05 ensemble, ADR numbers,
   "closed negative research branches" and the accepted P1/P2/P3 PriorMED policies. It gives no effect sizes.
3. **Git log titles (HEAD, 4 predecessors).** "M26 … matched proportional and RMST controls".
4. **Competition/data/validation docs.** `docs/COMPETITION.md`, `docs/DATA_SCHEMA.md` (including the
   M2/M12/M14 findings paragraphs, which are descriptive data facts and external-data feasibility notes),
   `docs/VALIDATION.md` §1–4 and `docs/GOVERNANCE.md` §3–9.
5. **Development-only data structure (new, deliberate).** Outcome-free schedule/coverage descriptives and
   outcome *marginals* (time distribution, comparable-pair mass) on the 974-patient development population
   via the established `build_validation_splits` interface. Confirmation membership was not retained and
   confirmation outcomes were not inspected.

**Deliberately not read before this freeze** (a documented deviation from the literal order of
`AGENTS.md` §5.2, justified by the Owner's independence protocol, which is the more specific active
instruction): the top block of `docs/STATUS.md`, `docs/ROADMAP.md`, `docs/EXPERIMENTS.md`,
`docs/DECISIONS.md`, `reports/` (all milestone reports), `reports/m25r/`, `src/novartis_pfs/m26/`,
`other/` notebook and the historical feature code. I read `STATUS.md` only after the freeze.

Residual anchoring risk: the pairwise-functional algebra in §3 below was done knowing that M26 used
`D(i,j)`. I treat §3 as *derivation*, not as discovery of an independent method.

## 1. Facts about the labeled development population (descriptive, development only)

| Fact | Value |
|---|---|
| Patients / events / censored | 974 / 515 / 459 (all `STUDYTYPE=2`, all `PROGRESSDAY>99`) |
| Event time quantiles (10/25/50/75/90 %) | 167 / 292 / 548 / 918 / 1251 d |
| Censoring time quantiles (10/25/50/75/90 %) | 201 / 592 / 1420 / 1782 / 2043 d |
| Censoring shape | **bimodal**: 183 censored at ≤1095 d and 276 censored after 1095 d |
| Event/censor exact time ties | 92 integer-day values are shared by ≥1 event and ≥1 censored patient |
| Baseline disease state | `STAGEBSL=8` (stage IV) 946/974; `META=1` 947; `STAGEINIT=8` (de novo IV) 351 |
| Companion-therapy flags (THERAPY1–4) | mostly exclusive (940 single-flag, 34 two-flag); flag 2 (AI) 743, flag 1 (SERD) 198 |
| Comparable pairs (Harrell, lifelines conventions) | 306,938 of 473,851 unordered pairs (64.8 %) |

**Comparable-pair mass is concentrated by construction.** For each event at time *t* the number of
comparable pairs is the size of the risk set at *t*. Share of all comparable pairs by the time of the
earlier (event) member: <200 d 21 %; 200–365 d 24 %; 365–730 d 32 %; 730–1095 d 14 %; ≥1095 d 8 %.
By the *later* member: censored after 1095 d **44.9 %**; censored ≤1095 d 12.0 %; an event 43.1 %.
So ≈45 % of the metric is an AUC-like contrast "event before day *t* versus a long-term progression-free
survivor"; ≈43 % is an event–event ordering; only ≈12 % involves a short-/mid-censored partner.

**Observation process (outcome-free).** `VS`/`ECOG` are on a *protocol-like* grid: modal days 0, 14, 28, 42,
56, 84 (+1 day jitter). 857/891 patients with ECOG have a Day-0 value; post-baseline ECOG for 796
patients, ≥3 post visits for 617. `QS1`/`QS2` (EORTC) have an essentially **two-timepoint** design
(baseline, then ≈day 89–98); only 279/763 patients have both ⇒ a within-patient QoL change is observed
for ≈29 % of patients. `ECG` post-baseline in 670/974, baseline-and-post in 490. Prior tables: PriorMED
519 patients (984 rows), PriorRAD 498, PriorSUR 607.

## 2. Answers to questions A–L

**A. The statistical problem.** Right-censored, left-truncated-at-99 (landmark) survival data
`(T_i=min(T*_i,C_i), δ_i, X_i)`. The deliverable is a single real-valued score `r(x)` per test patient.
The metric is the mean of two within-study Harrell C-indices, so the target is *the within-study pairwise
ordering of latent progression times among patients alive, event-free and under observation at Day 99*,
weighted by how often a pair is observed to be comparable. It is a ranking problem; calibration of
absolute risk is irrelevant, as is any between-study level shift.

Population version for one study: with mutually independent `T*_i, T*_j, C_i, C_j` given covariates, the
probability that *i is the earlier observed event and the pair is comparable* is
`W_ij = ∫ f_i(t) G_i(t−) S_j(t) G_j(t−) dt` (G = censoring survival, `G(t−)=P(C≥t)`: an event is observed if
`T*≤C`, and under the lifelines rule an event/censor tie is comparable with the censor treated as longer, so
the partner needs `T*_j>t` and `C_j≥t`; event/event ties are excluded. In continuous time `G(t−)=G(t)`; on
integer days the left limit matters because ties are non-negligible, §1).
The expected number of concordant comparable pairs of a deterministic score is
`Σ_{i<j}[ W_ij·1(r_i>r_j) + W_ji·1(r_j>r_i) + ½(W_ij+W_ji)·1(r_i=r_j) ]`, and the Bayes-optimal
orientation of each pair is `sign(W_ij − W_ji)`.

**Key identity (used throughout).** Since `f=hS`,
`f_i S_j − f_j S_i = S_i S_j (h_i − h_j)`. Hence
`W_ij − W_ji = ∫ [S_i S_j G_i G_j](t) · (h_i(t) − h_j(t)) dt` (modulo left-limit conventions):
*the pair preference is the hazard difference integrated against the probability that both patients are
still at risk and still uncensored*. Consequences:
(i) if `h_i ≥ h_j` for all t (hazards do not cross) every positive symmetric weight gives the same sign,
so **conditionally independent censoring (of any covariate dependence) cannot change the preferred
orientation** and the latent ordering is also the observed-metric ordering; (ii) only *crossing hazards*
make the preference depend on the weight `S_i S_j G_i G_j`, which decays in t, so censoring and
finite follow-up push the observed-metric optimum toward the *early* part of the time axis; (iii) under
proportional hazards (common baseline) the sign is `sign(LP_i − LP_j)` for every weight, i.e. ranking by
the linear predictor is optimal for the observed metric whatever the (independent) censoring is.

**B. Information at prediction time.** Baseline (days ≤0) and landmark-window (days ≤99) measurements:
main-table baseline fields, observation-window AE/medical-history/concomitant-medication aggregates,
prior treatment/radiation/surgery history (negative days; fields masked if they run beyond Day 99),
and the irregular longitudinal tables up to Day 99 inclusive. Not available: any post-Day-99 data and
any outcome. Because every patient is event-free at Day 99, the training distribution is selected
(left-truncated): features whose prognostic power operates through very early progression are
attenuated relative to an unconditioned population, in both studies.

**C. Registry vs trial differences (assumed, not measured).** (1) Eligibility/spread of baseline
covariates (trials restrict ECOG, organ function, prior therapy); (2) protocol-fixed assessment grid and
imaging schedule vs clinical practice (interval-censoring width and documentation of progression
differ); (3) censoring mechanism (administrative + discontinuation vs loss to follow-up/data
cut-off); (4) structurally missing measurements (documented: QRS/PR absent in trial); (5) AE capture
intensity; (6) possibly different prognostic effects (treatment-mix, line of therapy). Differences in the
*level* of risk are irrelevant to a within-study rank metric; differences in the *relative* effects and in
the *covariate spread* are what matter.

**D. Identifiable from the labeled data.** The registry conditional law of `(T,δ)|X`; the registry
observation process (schedule, drop-out, missingness) and its association with outcomes; sensitivity of
a ranking to thinning the observation process; the registry's censoring mechanism up to the usual
non-identifiability of dependent censoring; ranking heterogeneity across registry subgroups.

**E. Not identifiable without trial outcomes or assumptions.** `P(T|X, trial)` and hence
whether registry-learned orderings transport; the trial censoring law; whether an association driven by
documentation/monitoring intensity exists in the trial; true `C_trial`. Informative censoring is
unidentifiable in *both* studies without additional assumptions (the observed data are compatible
with any dependence structure on the unobserved side).

**F. What I would optimize from scratch.** (i) *Representation first*: an information-rich, schedule-aware
description of each patient at the landmark (state + trend + uncertainty), because the Bayes ranking
depends on `X` only through a conditional-law functional and the achievable C is information-limited;
(ii) a *conditional-survival model with a proportional-hazards core and a small, explicitly penalized
non-PH component*, because (§2A) only crossing hazards make any objective beyond the PH linear predictor
matter; (iii) a *C-aligned scoring rule* (expected within-study rank/Kemeny-type orientation of pair
preferences) used as a *tie-breaker among near-equivalent models*, not as the primary lever;
(iv) *environment-robust selection*: prefer representations whose registry performance is stable under
outcome-independent observation-process thinning and eligibility-like subsetting; (v) ensembling by rank
averaging with weights fixed by prior structure, not by tuning on the same folds.

**G. What a conventional pipeline discards.**
1. The *time structure of the landmark window*: baseline/latest/difference/slope summaries erase when
   the last measurement was taken, how many visits occurred, reliability of each point and the
   shape of the trajectory (recovery vs persistent deterioration vs late deterioration).
2. *Interactions of baseline severity with change* (ceiling/floor, regression to the mean): the same
   ΔECOG means different things at baseline 0 vs 2.
3. *Cross-modality coherence* (e.g. weight, ECOG and QoL moving together vs discordantly).
4. *Stratum structure*: companion-therapy strata may differ in baseline hazard and effect size;
   indicator coding forces a common effect shape and a single additive offset.
5. *Time-since-event* scales (time since initial staging, since last prior therapy, treatment-free
   interval) when they are entered as raw numbers with heavy tails.
6. *Informative absence vs structural absence* (e.g. a missing second QoL form because the schedule
   skipped it vs because the patient left early).
7. *Sparse masked count blocks* (SAE/CTC/MH/CM slots) collapsed or filtered by support rules: small
   consistent signals can live in many sparse slots. (Their semantics are masked; I propose no mapping.)

**H. Plausible genuine signals** (mechanism, not claims of effect):
early response/benefit — ECOG improvement, weight gain/stabilization (reversal of cachexia), QoL/symptom
improvement, resting-heart-rate decline (anaemia/tumour-burden proxies); deterioration — ECOG
worsening, weight loss, symptom burden rise, rising heart rate; disease burden — count and kind of
documented metastatic sites, stage, time since diagnosis, de novo vs recurrent; tolerance —
observation-window grade ≥3 AE aggregates, QTcF (ribociclib prolongs QTc dose-dependently, so on-treatment
ΔQTcF is a *pharmacodynamic exposure/adherence proxy*, a mechanism that should transport across studies
because it is drug physiology, not documentation); endocrine sensitivity — the sequence/timing/response of
prior systemic therapy and the disease-free/treatment-free interval (documented fields only).

**I. Information that survives weak marginal importance.** Effects that are *conditional* (ECOG matters
mainly when disease burden is high), *sign-changing across strata*, or *distributed* over many weak
sparse features. Tree/linear marginal importance and fold-averaged C are poor detectors of these.
A weak marginal signal can also carry independent information (ΔC from adding a feature to a
trajectory-aware baseline, rather than its univariate importance, is the right test).

**J. Assumptions requiring investigation.** (1) Is the *second QoL form* missing at random relative to
outcome? (2) Is early censoring (183 patients, ≤1095 d) loss to follow-up/withdrawal, i.e. potentially
informative, vs administrative cut-off (the late mass)? (3) Is "documented progression" assessed at
scheduled or ad hoc visits (event times show a weekly pattern: the day-of-week counts of
`PROGRESSDAY mod 7` are 96/70/62/57/72/63/95 for events and 75/82/27/40/80/81/74 for censored, so
documentation timing is not uniform) — pairs of events closer than the assessment interval carry no
information; (4) how many of the late-censored survivors are right-censored by *enrollment calendar*
(administrative) rather than by loss; (5) what a missing post-baseline ECOG means in a protocol-grid
design (dropout, treatment discontinuation, or documentation gap).

**K. Hidden mixture.** The score is one function applied to both studies, and the study label may not
be used as a predictor. The official objective is `½C_reg + ½C_trial`; with no trial labels the
defensible choice is a *robust criterion*: maximize registry C subject to stability across outcome-independent
perturbations of the observation process and across eligibility-like subpopulations of the registry
(restriction of range changes C; dependence on features that the trial cannot supply is a liability).
Because the metric is within-study, between-study offsets and study-specific monotone transformations
are irrelevant; only the *within-study ordering* induced by `r` matters. A separate "trial scorer" cannot
be trained (no labels) and a rule-based one would need clinical priors that I would not validate here.

**L. Metric structure usable without hidden outcomes.** (1) §1: ≈45 % of pair mass is "early/mid event vs
durable progression-free survivor" — an AUC at a long horizon — and ≈43 % is event-vs-event ordering; a
model can be good at one component and poor at the other; this decomposition is measurable on OOF
predictions and on any new candidate. (2) §2A identity: ordering is invariant to censoring unless hazards
cross; this bounds what any objective-function engineering can win. (3) Ties score ½, so continuous
scores are neutral in expectation. (4) Public-leaderboard sampling noise is large (≈0.02 SE on the 35 %
public split by my rough calculation: ~200 registry + ~120 trial patients ⇒ SE(C_s) ≈ 0.025–0.035 each)
— so single public differences of a few hundredths are within selection noise and are not, by
themselves, evidence of exploitable signal.

## 3. First-principles mathematics prepared for later cross-checking (derivations, not results)

Notation: `h` hazard, `S` survival, `F=1−S`, `G` censoring survival, all conditional on the landmark.

* **Pair functional.** `D(i,j)=∫(f_iS_j−f_jS_i)dt = P(T_i<T_j) − P(T_j<T_i) = ∫S_iS_j(h_i−h_j)dt`.
  Antisymmetric; `D(i,i)=0`; |D|≤1; `D=1−2P(T_j<T_i)` when `P(T_i=T_j)=0` and total mass is 1; with a
  finite horizon τ, `D_τ` plus unresolved mass `S_i(τ)S_j(τ)` ties the identity `P(i first)+P(j first)+S_iS_j(τ)=1`.
* **PH special case.** `S_i=exp(−θ_iΛ)`: `D=(θ_i−θ_j)/(θ_i+θ_j)=tanh((LP_i−LP_j)/2)` **iff** `Λ(∞)=∞`
  (all mass resolved). With finite `Λ(∞)=L` (cure/truncation) the identity becomes
  `(θ_i−θ_j)/(θ_i+θ_j)·[1−e^{−(θ_i+θ_j)L}]`, a strictly shrunken but sign-equal value, so ranking
  consistency holds but `tanh` magnitudes do not.
* **Reference-average scalarization.** For references `J` with pooled survival `S̄=mean_j S_j` and
  density `f̄`: `R(i)=mean_j D(i,j)=∫(f_iS̄−f̄S_i)dt = 1 − 2E[F̄(T_i)]` when `S̄,F̄` have total mass one — *the
  negative expected pooled-reference percentile of the patient's own progression time*. This is invariant
  to monotone time transformations (as the concordance index is) and bounded (tail-robust), unlike
  expected time or RMST.
* **Optimality (to be verified numerically).** Ranking by `R` is a Borda/weighted-wins scalarization
  of the antisymmetrized preference matrix `A_ij=D(i,j)`. It is exactly Bayes-optimal when the tournament
  is acyclic (e.g. any stochastically ordered family: PH, AFT with common error law), and approximate
  otherwise. Counterexamples require hazard crossings with cyclic preference; magnitudes (not only signs)
  enter Borda, so the same sign pattern with different magnitudes can reorder patients, while the
  Kemeny-optimal ordering depends only on the pair weights `W_ij−W_ji`.

## 4. Preliminary ranking of scientifically distinct hypotheses (generated without the project roadmap)

Scoring dimensions are qualitative (High/Med/Low): *Info* = new information beyond common summaries,
*Transfer* = plausibility of registry→trial transport, *Test* = cheaply falsifiable on development data.

**H1 — Schedule-aware landmark state: replace baseline/latest/diff/slope summaries of ECOG, weight, heart
rate, BP, QoL by the *estimated state, trend and uncertainty at Day 99 under a training-only longitudinal
model*, plus baseline-conditional change.**
Mechanism: early treatment response/deterioration; uncertainty-aware weighting of sparse/irregular
measurements. Evidence required: ΔC (paired, all 15 folds) from adding the landmark state to a
baseline-only model on the same folds, and larger gains in strata with more visits (dose–response in
information content). Confounding: visit frequency itself (sicker patients are seen more) and
survivor selection (who has a Day-84 visit). Falsification: no incremental ΔC over baseline-plus-naive
change; a *time-permuted trajectory* negative control (shuffle trajectories among patients with the same
schedule) gives the same ΔC; gains vanish after conditioning on count of visits. Info High, Transfer
Medium-High (physiology), Test High.

**H2 — Metric-component decomposition: separately optimize/evaluate "durable survivor detection" (AUC-like at
t≈1000–1100 d) and early event-vs-event ordering, then combine by ranks.**
Mechanism: ≈45 % of pair mass is the first component. Evidence: component-wise C of existing OOF predictions
and of candidates; if the components are weakly correlated across models, a specialized component can add
what a single objective averages away. Confounding: late-censored patients are administrative-censoring
dependent (enrolment calendar) — the "durable" class partly encodes enrollment timing, which is **not** a
covariate here (good) but could be informative through study-site patterns. Falsification: component-specific
models do not beat the all-purpose model on their own component on identical folds. Info Medium,
Transfer Medium (trial follow-up length differs ⇒ different component mix), Test High.

**H3 — Observation-process neutralization: use monitoring-intensity/visit-pattern variables as
*training-time nuisance adjusters* but evaluate the physiological score at a *fixed reference observation
pattern* (partial-dependence/back-door adjusted score).**
Mechanism: the trial schedule is protocol-fixed so documentation proxies cannot carry the same signal; adjust
without relying on them. Evidence: registry C of the neutralized score vs the unneutralized score; stability
under outcome-independent thinning. Confounding: neutralization at an arbitrary reference may itself shift
rankings; non-additive models need an average over the training distribution. Falsification: the neutralized
score loses a material part of registry C ⇒ the registry performance is substantially monitoring-driven
(an important finding in itself, because it predicts weaker trial transfer). Info Low-Medium, Transfer High,
Test High (registry-only, but the *loss* is measurable).

**H4 — Pharmacodynamic/tolerance exposure markers: ΔQTcF (and heart-rate/RR) from baseline to the first
on-treatment ECG, plus observation-window grade ≥3 AE aggregates, as a *drug-exposure and tolerance
phenotype*.**
Mechanism: ribociclib's QT effect is dose/exposure-dependent; exposure–response and dose-reduction
dynamics relate to benefit. Evidence: association of ΔQTcF with progression conditional on baseline disease
burden within ECG-available patients (n≈490 with baseline+post). Confounding: cardiac monitoring
intensity, dose reductions after QT events, baseline QTcF (regression to the mean). Falsification: no
association after adjustment, or association entirely mediated by visit counts. Info Medium, Transfer Medium-High,
Test High (but small n).

**H5 — Stratified baselines with partial pooling across companion-therapy strata (SERD vs AI vs other),
shared covariate effects and shrunken stratum-specific hazards.**
Mechanism: companion-therapy strata have different baseline hazards and effect shapes; indicator coding is
a rigid parameterization. Evidence: likelihood-ratio and OOF ΔC; stability across repeats. Confounding:
strata sizes (steroidal AI n=53, chemo n=14 are tiny); prior-line confounding with strata. Falsification: no
gain over an additive indicator. Info Low-Medium, Transfer Medium, Test High.

**H6 — Censoring-structure audit: separate early (100–1100 d) from late/administrative censoring;
test whether early censoring is predictable from X and whether conditioning on it changes pair
preferences.**
Mechanism: §2A identity shows ordering changes only through crossing hazards; the empirical question is
whether crossing is large enough and censoring covariate-dependent enough to matter. Evidence: censoring
model AUC, IPCW-weighted vs unweighted OOF C of fixed existing predictions. Falsification: IPCW vs
unweighted C differ by less than fold noise ⇒ the censoring branch is closed. Info Low, Transfer High (it
guards against training on registry-only censoring artifacts), Test High.

**H7 — Endocrine-sensitivity phenotype from the *documented* prior-therapy sequence (setting, response,
duration, time since last therapy) and de novo/recurrent timing.**
Mechanism: primary vs secondary endocrine resistance and disease-free interval are established prognostic
constructs. Evidence: ΔC over baseline. Confounding: PriorMED masked names; temporal-eligibility (future
fields masked beyond Day 99). Falsification: no incremental ΔC. Info Medium, Transfer Medium (documentation
of prior therapy differs), Test Medium (needs the project's temporal eligibility rules).

**Preliminary ranking (information × transfer × testability, before seeing history):**
1. **H1** (largest unexplored information content per my §1 evidence of a protocol grid and a thin QoL design);
2. **H2** (cheap, directly tied to metric structure, can be run on existing OOF predictions);
3. **H3** (transfer-risk measurement, produces a decision-relevant number);
4. **H4**; 5. **H5**; 6. **H7**; 7. **H6** (a closing/diagnostic experiment).

## 5. Pre-registered expectations about the project history (to be scored in Phase II)

I record these *before* reading the history so that surprises are visible:

* P1 (≈85 %): earlier campaigns already extracted baseline/latest/delta/slope features for ECOG, VS, ECG,
  QoL; some used a mixed-model or empirical-Bayes variant; the schedule-thinning robustness suite exists.
* P2 (≈80 %): reported registry C is in the 0.64–0.70 band with differences between model families ≲0.01 and
  between objective variants ≲0.005.
* P3 (≈75 %): M26 reports a null/negative result against its matched PH control, with fold-level
  differences smaller than the repeated-fold noise.
* P4 (≈70 %): the project has *not* run an explicit "pair-mass component" decomposition (H2) nor
  a nuisance-neutralized score (H3) as stated.
* P5 (≈60 %): at least one reported negative result was gated by a threshold that is large relative to its
  statistical resolution (so "not significant" was recorded as "rejected").
* P6 (≈65 %): governance/testing effort is large relative to scientific exploration (the repository has a
  governance verifier, release registry and archive).

## 6. Open questions to resolve in Phase II/III

1. What does the M26 implementation do with ecog/metastatic-count representation and how are standardization
   and penalties scaled? (Derive the effective degrees of freedom; recovery under synthetic truth.)
2. Is the M26 censoring diagnostic a test of crossing-hazard sensitivity (my §2A) or of something else?
3. How were the new component and K05 combined (rank vs raw scale) and what is the effective influence?
4. Which longitudinal representations were actually evaluated, and with which estimator?
5. What does the existing OOF evidence say about the pair-mass components (H2)?
