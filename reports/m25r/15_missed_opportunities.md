# Independent opportunity discovery

## 1. Partially pooled joint trajectory using measured values

**Classification** TESTED_INADEQUATELY for survival-directed joint value modeling.

**Mechanism and legitimate inputs.** Preserve joint evidence of sustained decline or recovery across ECOG, directional QoL, weight and credible vitals from the Day-99 event ledger. Three coarsened windows can reduce timing nuisance. A visit with no valid measurement does not contribute invented deterioration. Use reliability of each estimated state to shrink the value effect rather than handing the score an unrestricted visit-frequency vector.

**Closest tests and evidence.** M8C.4 tests windows and schedule harmonization; M16 uses shared unit loadings on continuous standardized measurements and never tests its survival effect; M16.1 uses separate random effects and underperforms K03 by 0.00164, while beating a matched legacy QoL arm. Those are real counterevidence against generic longitudinal expansion. There are 761 ECOG, 819 VS, fewer than 300 per QoL table with both measurement sides. An estimate informed by patient-specific supported windows with partially pooled conditional weights is a distinct, weakly supported signal, not a proven gap. M15's conditional score stacking changes model weights based on clinical gates; the proposed representation estimates clinical changes first and does not tune score weights.

**Evaluation and constraints.** Estimate sparse multi-output effects for the downstream objective with shared small bases and stronger shrinkage for sparse channels. Compare equally sized latest-only and unpaired-change controls and shuffled timing within patient. Keep independent outcome and schedule negative controls. Failure to beat a matched latest-value summary, or similar effect with destroyed timing, falsifies it. CPU with existing libraries is feasible. A registry stress cannot establish the trial value-acquisition distribution or whether the same trajectory transport holds.

## 2. Integrate time-specific pair preferences against frozen training profiles

**Classification** NEVER_TESTED in the reviewed configurations for this exact functional.

**Mechanism and inputs.** Harrell's score rewards earlier observed progression compared with somebody still at risk, with event-time emphasis set by follow-up and case mix. Use legal landmark features and development outcomes. Fit a small shared-effect piecewise hazard with a heavily shrunk interaction between phase and two predefined clinical axes. For each query, estimate its expected pair-order advantage against a fixed training reference across events and differentiate the reference scenario (observed registry weighting, early-heavy and late-heavy). No hidden-covariate fitting. The scalar projection of pair preferences is a Borda-like approximation, not the exact optimum when preferences are nontransitive.

**Closest tests and evidence.** M13 fits IPCW or PWE then uses a negative RMST score, M20 changes weights of observed comparable pairs, and M24B targets view invariance and difficult pairs. None of the reviewed configurations couples an event-time-specific differentiable hazard with a pointwise score integrating pair advantage over fixed training profiles, retaining an explicit shared model and matched risk functional. The independent reanalysis finds that the N07–N08 difference changes sign across time bins. A hypothetical 0.5–2× reweighting of the three bins shifts their pair-weighted contrast from about −0.00107 to +0.00217. N07 remains ahead of K03 in that particular modest profile reweighting (+0.00124 to +0.00338). These ranges are conditional diagnostics, not estimates of clinical trial censoring or performance. M13 negative standalone and M20 small gains argue against unrestricted escalation.

**Evaluation and constraints.** Compare same-hazard RMST and constant-time-effect score, shuffle time-specific effect labels within training as a mechanism control and test whether model preferences reverse across predeclared weighting ranges. If rank changes are unstable or do not beat same-hazard RMST in the planned registry outcomes, leave this direction exploratory. The computation can be vectorized over small fixed training reference and bins. It fits native CPU libraries and pointwise inference. Trial hazard shifts and censoring cannot be identified locally.

## 3. Chronology-valid treatment pressure

**Classification** TESTED_INADEQUATELY for the narrow chronology-valid representation.

**Mechanism and inputs.** Duration/recency, reliably pre-landmark recorded treatment setting and response, and direction of course change could identify prior treatment pressure independent of stage. Eligible history can be summarized without naming masked classes or inventing a line of therapy. K05 offers current counts/duration/any summaries. M12C tests a broader sequence block and reports a small negative observed result, while M19 residual alternatives add limited evidence. An explicit low-dimensional course contrast after temporal correction would differ from high-cardinality sequence expansion.

**Evaluation and constraints.** Restrict to valid start/end/timing. Build matched counts/recency controls, within-patient order permutation retaining support, and drop all previous treatment details in one stress. Require the signal to survive matching and independent of a recording-only proxy. Large missingness (455 without prior medication rows; undocumented endpoint-field provenance in some observed histories) may make a test intrinsically weak. Computation is small on CPU, and unknown domain support—not local resources—is the primary limit.

## 4. Complementarity through value-availability sensitivity

**Classification** UNRESOLVED given related negative tests and uncertain transfer.

**Mechanism and inputs.** Keep a compact core prediction available, and bound a soft residual from the clinically rich view as a function of how precisely its pre-Day-99 measurements support the intended estimate. Use only internal measurement uncertainty, held fixed without trial fitting. Distinguish an unavailable view from a low level. This could recover signal for supported patients while restricting dependence on clinical acquisition. Relevant contrary evidence is M15's weak conditional-stacking result and M21.2's harmful offset complementarity; M24B lower raw instability did not establish a predictive advantage. Candidate rule deliberately isolates value uncertainty rather than weighting by study or score feedback.

**Evaluation and constraints.** Compare identical mixture weights, precision-shuffled weights and only one rich-view ensemble choice. Stress withheld schedules and parallel unmasked scenarios. If late measurements mainly shift missingness and the shuffling control recovers the gain, reject the mechanism. CPU feasible, native runtime-compatible using simple transforms. Whether a limited residual helps in trial is unknown. This is lower priority than directly estimating useful trajectory signal.

## Infeasible or closed for this audit

Direct supervised trial fitting, trial-score inference, masked clinical identity, true post-landmark death/ascertainment recoding, transductive target-population tuning and external cohorts without compatible use rights/endpoint/support are outside the evidence boundary. Unmotivated broad code-space search, identical TabICL blends, generic seed spread and QRS/PR recovery with the same matched control are lower value given the observed evidence. No new leaderboard improvement is estimated.
