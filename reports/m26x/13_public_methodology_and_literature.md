# 13 — Public methodology and literature (all DOIs retrieved and matched on title + first author)

Retrieval: Crossref REST (and arXiv / OpenAlex for items without DOI), generic title queries only
(no project, patient or competition details were sent). 34 of the 36 first-pass records (34 requested items; item 34 split into three) VERIFIED, 1
PARTIAL (JMLR, no DOI), 1 UNRETRIEVED (Raykar et al., NIPS 2007); 6 further items on incremental-value testing were retrieved and matched
the same way (Crossref). Unverified items are labelled and not relied upon. Machine-readable
copy: `13_literature_registry.json`. No competitor's code was run; the third-party notebook in
`other/` was parsed as JSON text only (42 cells, 25 code cells, ~122 kB) — its section titles
("Study-specific features and survival models", "Original coefficients and trial adjustment",
"Registry refinement", "seven-model blend", "Limits") show per-study modelling and a
hand-weighted blend; it also contains attempts to assign identities to masked codes, which are
**prohibited here** (AGENTS.md §11) and were not reused. It is reference-only.

## A. Metric and censoring

| Source (DOI) | Established result | Assumption | Applicability / how used |
|---|---|---|---|
| Harrell et al. 1982 (10.1001/jama.1982.03320430047030); Harrell, Lee, Mark 1996 (10.1002/(SICI)1097-0258(19960229)15:4<361::AID-SIM168>3.0.CO;2-4) | Concordance index definition for censored data; comparable-pair convention | none beyond ordering | Official metric; reproduced exactly |
| Uno et al. 2011 (10.1002/sim.4154) | IPCW estimator of a τ-truncated C-statistic whose target does not depend on the study's censoring distribution | censoring independent of covariates given G model | Used as sensitivity (`08`): conclusions unchanged |
| Heagerty & Zheng 2005 (10.1111/j.0006-341x.2005.030814.x); Antolini et al. 2005 (10.1002/sim.2427) | Time-dependent discrimination; time-dependent C for crossing hazards | model-based or smoothed | Frames why PH-LP rankings can be suboptimal under crossing hazards |
| Gerds et al. 2013 (10.1002/sim.5681) | C-index with covariate-dependent censoring: Harrell C depends on the censoring law; IPCW estimator for a fixed horizon | known/estimated censoring | Supports §3 of `08` (the weighting G_iG_j is the object) |
| Blanche, Kattan, Gerds 2019 (10.1093/biostatistics/kxy006) | C is not a proper scoring rule for t-year risks (improper) | — | Caution against equating C gains with risk-calibration gains |
| Brentnall & Cuzick 2018 (10.1177/0962280216680245) | Discussion of C-index use and its limitations for predictors of censored data | — | Context |
| Graf et al. 1999 (10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5) | Integrated Brier score for survival | — | Alternative proper score; not the competition metric |
| Wolbers et al. 2014 (10.1093/biostatistics/kxt059) | C for competing risks | — | Not applicable (single event) |

## B. Ranking / scalarisation

| Source | Result | Applicability |
|---|---|---|
| Cohen, Schapire, Singer 1999 (10.1613/jair.587) | Learning to order: two-stage (pairwise preference then ordering), NP-hardness of ordering from preferences, greedy approximation | Direct formal precedent for M26's two-stage structure and for Borda-type heuristics being approximations |
| Coppersmith, Fleischer, Rudra 2010 (10.1145/1798596.1798608) | Ordering by (weighted) number of wins is a constant-factor approximation for weighted tournaments (minimum feedback arc set) | Supports interpreting M26 as a Borda heuristic; gap is non-zero (`07`) |
| Ailon, Charikar, Newman 2008 (10.1145/1411509.1411513) | Randomised pivoting approximations for rank aggregation | A possible alternative scalarisation (not needed under PH) |
| Raykar et al. 2007 (NIPS) | Ranking bounds for C in survival (pairwise-ranking learners) | **UNRETRIEVED** (no DOI; not relied on) |
| Mayr & Schmid 2014 (10.1371/journal.pone.0084483) | Boosting the concordance index (smoothed pairwise loss) for biomarker combination | Prior art for pair-loss training of survival scorers (the project's C-member is this family) |

## C. Survival modelling families used or considered

Cox 1972 (10.1111/j.2517-6161.1972.tb00899.x); Breslow 1974 (10.2307/2529620); Holford 1980
(10.2307/2529982); Laird & Olivier 1981 (10.1080/01621459.1981.10477634) — the
piecewise-exponential / Poisson equivalence on which M26 rests (so the estimator itself is
classical; the novelty is the pair functional). Therneau & Grambsch 2000 (book, 10.1007/978-1-4757-3294-8);
Hothorn et al. 2006 (10.1093/biostatistics/kxj011, survival ensembles); Ishwaran et al. 2008
(10.1214/08-AOAS169, random survival forests); Chen & Guestrin 2016 (10.1145/2939672.2939785,
XGBoost — the A/B learners); Katzman et al. 2018 (10.1186/s12874-018-0482-1, DeepSurv); Lee et al.
2018 (10.1609/aaai.v32i1.11842, DeepHit); Kvamme, Borgan, Scheel 2019 (arXiv 1907.00825; JMLR 20(129));
Gensheimer & Narasimhan 2019 (10.7717/peerj.6257, discrete-time NN); Mogensen, Ishwaran, Gerds
2012 (10.18637/jss.v050.i11, prediction-error curves). Royston & Parmar 2013
(10.1186/1471-2288-13-152) and Uno et al. 2014 (10.1200/jco.2014.55.2208) justify RMST as an
*effect measure* for group contrasts — not as an individual ranking score (§2 of `07` shows it is
not a robust proxy).

## D. Added-value testing and validation statistics (basis for the recommendation)

| Source (DOI) | Established result | Use |
|---|---|---|
| Pencina et al. 2008 (10.1002/sim.2929) | Introduces NRI/IDI motivated by the insensitivity of ΔAUC to added markers | The insensitivity of ΔC is acknowledged by its own literature (NRI/IDI themselves are contested: Kerr et al.; Austin & Steyerberg) |
| Cook 2007 (10.1161/circulationaha.106.672402) | Documents that the AUC/C-statistic is insensitive to the addition of markers that are strongly significant in regression | Core support for 'ΔC under-detects useful information' |
| Demler, Pencina, D'Agostino 2012 (10.1002/sim.5328) | DeLong-type ΔAUC tests are invalid for nested models; test the new marker's coefficient instead | **Primary support**: testing ΔC for nested models is statistically invalid/low-power |
| Pepe et al. 2013 (10.1002/sim.5727) | Testing for improved prediction should be done with the likelihood/Wald test of the marker; ΔAUC tests lose power | **Primary support** |
| Kerr et al. 2011 (10.1093/aje/kwr086); Austin & Steyerberg 2013 (10.1002/sim.5598) | Behaviour of IDI/NRI/ΔAUC under simulation | Context; cautions on NRI/IDI |
| Nadeau & Bengio 2003 (10.1023/a:1024068626366) | Variance of cross-validated estimates is under-stated by naive fold SDs; corrected resampled t | Repeated-fold dependence (`11`) |
| Bates, Hastie, Tibshirani 2024 (10.1080/01621459.2023.2197686) | Cross-validation estimates the error of an *algorithm* averaged over training sets, not of the fitted model; CV standard errors are too optimistic | Same |
| Efron & Tibshirani 1993 (book, 10.1007/978-1-4899-4541-9) | Bootstrap | Patient-cluster bootstrap used throughout |

## E. Transportability and covariate shift

Shimodaira 2000 (10.1016/s0378-3758(00)00115-4) and Sugiyama, Krauledat, Müller 2007 (JMLR 8:985–1005;
JMLR carries no DOI — PARTIAL) give importance-weighted likelihood/CV under *covariate* shift;
Pearl & Bareinboim 2014 (10.1214/14-sts486) give selection-diagram conditions for
transportability. All require an overlap/assumption set that cannot be verified here without
outcome or covariate data from the target population; no hidden-test statistic was used. They
inform what to **avoid claiming**, not an algorithm to run.

## F. Readout for this project

1. The project's statistic for deciding "does this information help" (ΔC with gates of 0.001 –
   0.005) belongs to a family that the incremental-value literature (Cook; Pencina; Demler;
   Pepe) specifically warns is under-powered and, for nested models, not valid as a test. The
   standard remedy — a likelihood-ratio / Wald test of the new block's coefficients given the
   existing score, with ΔC as an effect size only — is quantified in `09` and `11`
   (`lrt_vs_deltac_power.py`).
2. M26's functional is a Borda heuristic on a latent pair table; the literature supports it as a
   heuristic, not as an optimal ranker, and says nothing that would make it optimal under censoring.
3. The estimator (PEM) is classical (Breslow/Holford/Laird–Olivier); the structure of time-varying
   effects with penalisation is standard (not new in the literature); what is new in M26 is the
   scalar functional, whose merit the simulations in `07` assess.
