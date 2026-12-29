# Decision logic and family calibration

## Finding A confirmed

`src/novartis_pfs/m27a/runner.py:1456` enforces governance/resource failures and earlier numerical verification. Its positive status branch then consults only `n3_methods["D"]["calibration_decision"]`. The eight preferred-method requirements in `configs/m27a_birs_statistical_engine.json` include training isolation, theoretical justification and justified multiplicity. There is no final conjunctive evaluation of those requirements or family thresholds. Computing evidence and attaching it to a report does not apply the corresponding gates. Earlier hard checks and the explicit "pending review" suffix are meaningful limits. The valid narrowly described outcome is “Method D passed the N3 marginal synthetic calibration gate.” Under the frozen status vocabulary, the minimum stronger correction is `M27A_EXPLORATORY_DIAGNOSTIC_ONLY` for the overall procedure, with family qualification failed or unestablished. Preserve the historical status value and report a versioned correction in audit rather than rewriting the record.

## Finding B confirmed

`src/novartis_pfs/m27a/multiplicity.py:96` generates a complete Gaussian score and eight individual scalar block columns. `run_multiplicity_simulation` fits an oracle null on all 974 observations and uses the cached efficient-score statistic for each one-dimensional block. It never uses the estimated baseline, disjoint split, train-only block encoding, multidimensional nested LRT, or realistic block missingness of the proposed application. It runs adjustment correctly on its own inputs and illustrates its own family behavior. That fact cannot qualify the proposed Method D family. The CSV's Method D row suggests combined family evaluation without this distinction.

The mixed redundant generative scenario makes designated redundant blocks separate from the active innovations conditional on the oracle (S). Its false redundant metric tracks that construction. A genuinely redundant block acting as a proxy for an active block can have a nonzero marginal-to-baseline association. In the independent audit's redundant scenario both proxy blocks are counted as positives for that target. An exclusive value claim needs joint or leave-one-block-out hypotheses and a prespecified redundancy definition.

## Literal historical gates

Complete null, 500 families. At the global null FDR equals FWER because `V=R` on every replicate with a discovery.

| Procedure | FWER | Wilson 95% | Literal .075 point maximum | Scope |
|---|---:|---|---|---|
| BH at .10 | .092 (46/500) | [.0697, .1205] | Fail | Empirical FDR .092 passes the separate .10 criterion and FDR interval upper .1174 passes .15. |
| Holm at .05 | .056 (28/500) | [.0390, .0797] | Point below .075 | Nominal .05 is compatible with the interval. This is a different procedure on the same mismatched inputs. |
| BY at .10 | .042 (21/500) | [.0276, .0634] | Point below .075 | This is a different procedure on the same mismatched inputs. |

The distinction is threefold. The recorded point is a **formal frozen gate failure**. Sampling uncertainty leaves a true .075 error rate compatible with the data, so excess above .075 is **statistically inconclusive** at the displayed precision. With independent continuous uniform true-null p-values BH at .10 gives global-null FWER .10 exactly, so the .075 bar **demands conservatism beyond the nominal procedure**. Both goals can coexist as an engineering choice, with a preselected stricter procedure. If formal detection ever becomes the objective, choose one coherent nominal FWER/FDR and a separate prelocked Monte Carlo decision rule with sufficient precision. This is a prospective protocol change only. No selection between BH, Holm or BY on already observed outcomes retroactively clears M27A.

BH needs valid marginal tests and independence or the requisite positive regression dependence. Adjusting p-values cannot establish that property. Holm needs marginal super-uniformity and controls strong FWER by a union bound. BY trades power for arbitrary-dependence FDR control. For a family of eight, BY .10 starts at approximately .00460 and Holm .05 starts at .00625. Separate “any false discovery” and mean FDP under mixed alternatives. Ratios of total false calls to total calls estimate a different mFDR-style quantity. For simulations declaring gates over several configurations, require complete scheduled denominators, precision per scenario and distinguish estimator behavior from guarantees.

See [M27A family evidence](../m27a_multiple_testing.json), [M27A method table](../m27a_method_comparison.csv), and [independent complete split-LRT families](09_independent_calibration_results.json).
