# 05 — Independent mathematical derivation and audit of M26

Status: independent derivation written from first principles in Phase I (frozen, SHA-256
`a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca`) and re-checked
numerically with loop-based scalar oracles that import no M26 code
(`diagnostics/oracle_checks.py`; synthetic data only; 20/20 checks pass; 19.5 s; 143 MB).
Evidence labels follow the findings register (`17_findings_register.json`).

## 1. Objects

Residual time τ = PROGRESSDAY − 99 (Day-99 landmark; every subject has τ > 0). For patient *i*
with covariates x_i the M26 hazard is piecewise exponential on I1=(0,266], I2=(266,631],
I3=(631,∞):

    h_i(t) = exp(α_k + x_i'β + z_i'γ_k),  t ∈ I_k,   Σ_k γ_k = 0 (per axis), z = (ecog_worst, metastatic_site_count).

The zero-sum constraint is realised by an orthonormal contrast basis
(columns (1,−1,0)/√2 and (1,1,−2)/√6, derived independently here; the oracle objective
built on it agrees with the project's to the tolerances below). Without it (β + c, γ_k − c) is observationally equivalent (invariance error 0.0,
check 4), so the constraint is *necessary*, not cosmetic.

Fit objective (per-patient scale): (1/n) Σ [ E_ik·e^{η_ik} − δ_ik·η_ik ] + (λ_β/2)‖β‖² + (λ_γ/2)‖θ‖²,
λ_β = 0.10, λ_γ = 0.50, E_ik the exposure of patient *i* in interval *k*, δ_ik the event
indicator in the interval of failure.

## 2. Likelihood, gradient, Hessian — verified

* Event/exposure accounting reproduced by an independent day-count (4,009 cases including the
  boundaries 266 and 631): max error 0.0.
* Poisson/exposure form equals the direct survival log-likelihood: 1.7e-13.
* Finite-difference gradient vs project analytic gradient (scale-aware): 1.7e-9.
* Directional curvature (FD) vs analytic Hessian: 8.6e-8; penalised Hessian positive definite at
  every probe ⇒ the problem is strictly convex, the optimum is unique, initialisation is irrelevant.
  **Verdict: VERIFIED_BY_DIAGNOSTIC.**

## 3. Pair preference, the key identity and the PH reduction

D(i,j) := P(T_i<T_j) − P(T_j<T_i) = ∫ (f_i S_j − f_j S_i) dt. Because f = hS,

    f_i S_j − f_j S_i = S_i S_j (h_i − h_j).                                              (I)

Consequences (all derived in Phase I and re-verified):

1. **Sign structure.** D(i,j) is the hazard difference weighted by the *joint survival*
   S_iS_j ≥ 0. If h_i ≥ h_j for all t, D ≥ 0 whatever the weight. Only *crossing* hazards make the
   sign depend on the weighting measure.
2. **PH.** h_i/h_j = r_i/r_j constant ⇒ D = (r_i−r_j)/(r_i+r_j) = tanh(ΔLP/2) when Λ(∞)=∞ (error
   2.2e-16). With finite cumulative hazard Λ(∞)=L,
   D = (r_i−r_j)/(r_i+r_j)·(1−e^{−(r_i+r_j)L}) and the unresolved mass is e^{−(r_i+r_j)L}
   (both 2.2e-16). The reference-average R(i)=mean_j D(i,j) is therefore a strictly monotone
   function of LP_i under PH: **M26_PH_PAIR ≡ M26_PH_RISK as rankings** — confirmed in the
   project's own candidate table (identical C 0.6281689 for both).
3. **Closed form on pieces.** On each interval the integrand is a sum of exponentials; the
   interval integrals have closed forms (project vs `scipy.integrate.quad`: 1.1e-16;
   closed form vs quad: 2.2e-16). Antisymmetry, D(i,i)=0 and |D|≤1 hold exactly.
4. **Reference average.** R(i) = (1/m)Σ_j D(i,j) = 1 − 2E[F̄(T_i)] where F̄ is the pooled
   reference CDF: a bounded, monotone-time-transform-invariant expected-percentile score
   (4.4e-16).
5. **Finite horizon / mass conservation.** P(T_i<T_j)+P(T_j<T_i)+unresolved = 1 (2.2e-16).
6. **Extreme hazards** (very small and very large per-day hazards in the oracle panel): no overflow/NaN (1.4e-17 vs the independent computation).

## 4. What M26's score is NOT

M26 scores patients by *latent-time* pair preference. The official metric counts *observed*
comparable pairs, i.e. pairs whose earlier member is an observed event before the later
member's follow-up ends. The expected observed pair mass for "i earlier event, j later" is

    W_ij = ∫ f_i(t) G_i(t−) S_j(t) G_j(t−) dt,                                            (II)

and (with the antisymmetric part) W_ij − W_ji = ∫ S_iS_jG_iG_j (h_i − h_j) dt. This is (I)
multiplied by the *symmetric* weight G_iG_j (verified, 2.2e-16). Hence (finding F-03, details in
`07`, `08`):

* under proportional hazards **any** symmetric positive weight leaves every pair sign unchanged,
  including covariate-dependent independent censoring (0 sign flips in the randomised draws recorded in `09`);
* under crossing hazards latent-D and observed-W can disagree in sign: explicit example,
  censoring rate 0.00228/day, D_latent = +0.183 and D_observed = −0.190
  (hazard vectors in `09_independent_numerical_verification.json`).

## 5. Left-limit convention (a genuine pitfall, verified)

On integer-day data with heavy ties the comparable-pair count requires G(t−), not G(t): Monte
Carlo mean 5,110.6 comparable pairs vs G(t−) prediction 5,119.3 (z=−0.21) vs naive G(t)
4,920.3 (z=+4.6); a ≈4% undercount. The project's censoring diagnostic records G_left and G_right separately; the independent
counter equals `lifelines` exactly.

## 6. Verdict

The M26 mathematics is correct, convex and numerically sound (**no mathematical error found**;
VERIFIED_BY_DERIVATION + VERIFIED_BY_DIAGNOSTIC). The weaknesses are not errors but
*specification choices*: (i) the pair functional is latent, not observed-pair; (ii) the
function class (39 columns, linear in log-hazard with a two-axis interaction) excludes the
interactions that gave the project's largest historical gain; (iii) the interaction penalty
removes ≈75% of the signal (`06`). Section references: `07` scalarisation, `08` censoring.
