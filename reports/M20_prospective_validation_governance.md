# M20 — Prospective validation governance revision

**Status:** accepted as prospective M20 governance (ADR-075); historical decisions unchanged

**Date:** 2026-12-27

**Scope:** future research panels only; no historical branch automatically reopened

## 1. Observed motivation

K03 repeat means across the frozen M3 development partition are:

- repeat 2027: `0.656512461210`
- repeat 2028: `0.650908663028`
- repeat 2029: `0.642361463488`

The historically common repeat-2027 five-fold screening repeat is the strongest observed K03 repeat. This observation alone does not prove earlier screening decisions were biased, but repeated reliance on one repeat can make screening sensitive to partition-specific effects, especially when candidate effects are small.

M19R documented that several historical early-stop decisions were based on repeat-2027-only screening, and M20's Stage C reference reconstruction independently reconfirmed the three repeat means and all accepted M3/K03 references.

## 2. Prospective policy

For bounded, computationally affordable research panels, evaluate **all predeclared candidates directly on the full 15 frozen development outer folds**:

- frozen development population: 974 patients;
- three repeats with seeds 2027, 2028 and 2029;
- five outer folds per repeat;
- exact accepted M3 partitions and fold-local preprocessing;
- no retrospective modification of historical thresholds, panels or conclusions.

Single-repeat screening remains available only for genuinely expensive future experiments when:
1. the computational/authorization cost of full 15-fold evaluation is material and explicitly justified before execution; and
2. the Architect/Owner explicitly authorizes that restricted protocol in the milestone specification.

No historical campaign is reopened solely because of this revision. Full 15-fold repeated development validation remains exploratory and **cannot recover independent confirmation status**. The consumed 172-patient confirmation partition remains inaccessible for research; K04 is not an independent confirmation evaluation.

## 3. Required future reporting

Any future research panel governed by this policy will:

- predeclare the complete candidate panel and decision rules before scoring;
- record config SHA-256 and experiment fingerprint before survival fitting;
- report all 15 outer-fold scores, repeat means, fold wins/losses/ties, and paired refitting limitations;
- preserve matched controls and paired patient-level bootstrap with fixed OOF disclosures;
- record that adaptive reuse/multiplicity persists and that trial-domain performance remains unavailable locally;
- stop according to predeclared rules rather than weakening thresholds after observing results.

## 4. Preservation

This revision updates future governance only. All M1–M19 and M19R historical configs, reports, notebooks, decisions and accepted evidence remain unchanged. The M20 campaign itself followed this policy: six standalone rankers and six ensembles were predeclared and evaluated on all 15 frozen outer folds with no repeat-2027 intermediate elimination.
