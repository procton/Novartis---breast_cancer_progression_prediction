# Experiment protocol and register

Each record must include experiment ID, date, researcher/executor, hypothesis, authorized milestone, parent commit/champion, data manifest hash, exact code commit/config and dependencies, fixed split IDs, seed(s), feature manifest/version, planned objective/guardrails, commands, actual failures/test summary, per-fold metrics (registry C-index; trial unavailable), robustness proxies with limitations, paired comparison, runtime/peak memory, artifact paths, decision and follow-up. Store patient-level artifacts locally or in approved private scope only; share aggregate reports by default. Use immutable IDs and append results; preserve failed experiments without promoting them. No fictional evidence. Track exploratory vs confirmation experiments distinctly. Do not claim a clinical trial score or combined score locally. Each candidate is one coherent atomic change; after 3 consecutive attempts on the same blocked objective, escalate.

Initial proposed campaigns (not executed/authorized in M1):
E001 constant risk metric sanity; E002 compact Ridge Cox; E003 elastic net; E004 supported baseline expansion; E005 ECOG; E006 QoL; E007 prior therapy; E008 vitals/ECG; E009 safety/medical counts; E010 CatBoost Cox; E011 XGBoost Cox/AFT; E012 survival forest; E013 missingness robustness; E014 shared domain features; E015 fold-safe rank ensembles. Sequence may change based on M2/M3 findings; no target scores invented.

| ID | Status | Parent | Registry CV | Trial | Decision |
|---|---|---|---|---|---|
| — | Not started | — | Not measured | Unavailable | Await M1 then M2/M3 |
