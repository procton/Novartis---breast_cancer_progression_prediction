# M23.1 Historical Selection-Bias and Transfer Opportunity Assessment

Status: **PASS_WITH_RETROSPECTIVE_LIMITATIONS** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91` · Fingerprint `484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6`

## Scope
Aggregate-only review of 25 required historical research families using accepted reports; no retraining, no reopening closed branches, no confirmation/hidden access. Cross-family numbers are quoted under their original designs (some five-fold repeat-2027 screening, some 15-fold development) and labeled in the CSV; they are not pooled or compared as if identically designed.

## Reassessment counts
- POTENTIALLY_DISTINCT_FUTURE_HYPOTHESIS: 2
- REDUNDANT_WITH_ACCEPTED_RESEARCH: 4
- REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE: 13
- TECHNICALLY_OR_SCIENTIFICALLY_INVALID: 1
- TRANSFER_HYPOTHESIS_UNRESOLVED: 5

## 1. Did registry optimization unfairly penalize legitimate transfer architectures?
Partially in exploration: strong early filters used registry repeated-CV clean performance and registry robustness, which can reject architectures whose trial behavior is unknown. Yet the project repeatedly tested explicit transfer mechanisms — external PHILA transfer (M14B), pseudo-domain transfer (M8C), foundation pseudo-RMST blends (M8A/M9.1), domain adaptation (M18), stacking (M15), and one locked independent confirmation (M9.4B) — and none provided positive transfer/deployment evidence. The bias therefore may have reduced breadth, but no concrete positive transfer signal was suppressed.

## 2. Which rejections remain appropriate for registry deployment?
All closed negative-screening branches remain appropriately rejected on registry evidence. Exceptions with explicit unresolved status are not automatic promotion: M8A foundation transfer hypothesis remains unresolved for true trial; M12C/Coded toxicity and M22 B02/M23 V4_N08 are promising mechanisms inside existing M23 research but no Route A/B passed; M19R H5 is a distinct *registry-only* hypothesis not yet tested, not a rejection reversal. Inaccessible trial outcomes mean true trial failure is not established for most families.

## 3. Did registry rejection resolve trial-transfer?
No automatically. Explicit transfer/transport experiments (M8C transfer, M12B augmentation impossible to create trial info, M14B external transfer, M15, M18 adaptation, M19B, M20, M21.2) support negative transfer mechanisms; categorical phenotype/regularization (M21/M21.1), explicit complementarity (M21.2) and toxicity representation (M22) failed or remained uncertain. But the unique consumed confirmation (M9.4B) only tested one challenger against K03 on registry confirmation; trial performance remains unmeasured locally. All family statuses in CSV separate registry rejection, transfer resolution, and unresolved hypotheses.

## 4. Concrete new mechanism
Only **H5: registry-only QRS/PR specialist with exact unchanged trial fallback** has an independent clinical/schema rationale: registry ECG raw contains QRSINTERV/PRINTERV (development aggregate support recorded in the M23.1 temporal integrity registry), trial structurally lacks these, official metric averages independent within-study C-indices, so improving registry alone can help while trial output stays identical. This is not an exploit or masked-code inference; it is clinically documented ECG conduction intervals, but requires separate routing/compliance approval and temporal verification. No other closed branch has a new concrete mechanism and should not be reopened.

## 5. Retrospective limitations
Selection history was adaptive; confirmation partition already consumed; aggregate-only review cannot recompute all hidden interactions; classifications are qualitative post-hoc; public leaderboard observations are unverified supplementary only. Findings are not causal ranking of investigators and do not justify reopening failed families without new evidence.

## Files
- `reports/m23_1_historical_selection_audit.json`
- `reports/m23_1_rejected_hypothesis_reassessment.csv`
- `reports/m23_1_transfer_opportunity_assessment.md`
