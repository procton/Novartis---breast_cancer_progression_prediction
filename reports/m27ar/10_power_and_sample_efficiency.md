# Power and sample efficiency

## Historical and independently quantified effects

At HR 1.13 per unit residual SD, df 1/2/4/8, M27A reports Method D rejection probabilities .438/.406/.278/.232. Independent unit-information approximations for 257.5 events are .501/.401/.308/.229, versus .792/.699/.585/.459 for 515 events. At a .00625 cutoff the half-sample probabilities become .220/.154/.101/.062. The ideal 80% detectable HRs at .05 are 1.191/1.213/1.240/1.273 on half, and 1.131/1.147/1.164/1.186 on full evaluation. At .00625 on half, they are 1.250/1.274/1.303/1.341. These are local estimates under equal unit residual information and known effective df. Real training error and competing directions can worsen them. M27A's attempted MDE interpolation on a discrete simulated grid is descriptive, not an assurance bound. Positive or negative historical ΔC gates evaluated another estimand.

## Independent family runs

Registered before comparative results. Event means 516–517 and estimated-score Harrell C .656–.659 in the main estimated-score scenarios, with a nonlinear boosting/ridge surrogate trained on the disjoint half. Oracle PH C was .673. Non-PH stress changed mean events to 574 and C to .714, so treat that as a conspicuous sensitivity case. We used one shared synthetic population and one split per replication, swapping roles for the second fit. All 3,600 scheduled populations completed, with zero failed fits, directional families, or excluded evaluations. Thousands of simulated cohorts give Monte Carlo precision for the chosen DGPs, rather than a sufficiency claim for the registry.

| Scenario, n replications | BH FWER single / swap | BH FDR single / swap | BH TPR single / swap | Holm FWER single / swap | BY FWER single / swap |
|---|---:|---:|---:|---:|---:|
| Oracle PH strong dependence null, 700 | .083 / .096 | .083 / .096 | — | .037 / .047 | .030 / .034 |
| Estimated independent null, 700 | .113 / .114 | .113 / .114 | — | .069 / .059 | .049 / .044 |
| Estimated one active, 500 | .138 / .134 | .107 / .087 | .314 / .424 | .052 / .044 | .052 / .042 |
| Estimated multiple weak, 500 | .122 / .134 | .057 / .052 | .242 / .319 | .024 / .022 | .034 / .038 |
| Estimated redundant active, 500 | .116 / .156 | .066 / .079 | .217 / .279 | .042 / .054 | .042 / .050 |
| Oracle nonlinear latent conditional null, 350 | .994 / 1.000 | .994 / 1.000 | — | .994 / .997 | .994 / .997 |
| Oracle non-PH latent conditional null, 350 | .231 / .223 | .231 / .223 | — | .106 / .114 | .089 / .106 |

The last two rows count rejections of claims under latent conditional independence as a sensitivity. Some working model projection coefficients can differ from zero there. This is estimand failure for latent information and may also indicate failure of the chi-square reference for a working null. Under the estimated independent-block null, BH Wilson intervals were [.091, .138] and [.093, .140], above the old .075 point maximum even at their lower limits. Holm intervals [.052, .090] and [.043, .078] illustrate that empirical tolerance and valid marginal tails remain important even under dependence-safe adjustments. BY looks conservative on these estimated configurations and still relies on super-uniform inputs. It cannot certify the eventual pipeline.

Unadjusted one-active power improved from .498 to .630, paired gain .132 with MC 95% [.090, .174]. The paired Holm gain was .082 [.047, .117]. In independent multiple-active runs, unadjusted power single/swap at the active dimensions 1/2/4/8 was .462/.558, .398/.464, .304/.404 and .216/.310. Weak high-dimensional signals remain poorly resolved after correction. Redundant proxies in the redundant setting count as marginal positives. Results give no comparison of real K05 instability or incremental C-index. These simulations used a random split independent of outcomes and a surrogate, deliberately differing from event-stratified M27A D. The initial import attempt failed before any simulation and the updated, pre-results registration records the available surrogate substitution.

Replication and simulation resources are detailed in [the registration](07_simulation_registration.json), [family results](09_independent_calibration_results.json) and [numerical evidence](08_independent_numerical_checks.json). Each null and power rate has a Monte Carlo interval. Independent simulations supply matched method comparisons within each DGP. The controlled experiments did not reproduce a K05 training pipeline or identify operating characteristics under unobserved trial conditions.

M27A's realistic-censoring likelihood/concordance panel illustrates the estimand distinction. At log-HR 0, mean apparent ΔC was +.00035 while the mean cross-validated ΔC was −.00081. At log-HR .08 they were +.00150 and +.00058, with held-out partial log-likelihood improvement of +.180 nats per fold. Neither the likelihood's scale nor the difference between mean apparent and mean validated performance defines a decision threshold. Its bootstrap at 40 replicates for CV was coarse. [Historical comparison](../m27a_likelihood_vs_concordance.json)
