# 04 — Data and information coverage (representation-coverage matrix)

Evidence: `diagnostics/info_audit.py` (pre-declared panel of 41 descriptors, no model fitted,
univariate Harrell C with patient bootstrap, development 974; 143 MB), `diagnostics/scenario_reliance.py`
(validation-only stress arrays, no fitting), project feature manifests (ledger C/E). C is
"higher descriptor value → earlier progression"; values < 0.5 indicate the inverted direction.
Univariate C is a screening aid only (SE ≈ 0.02 at n ≈ 900; ≈ 0.025 at n ≈ 350); none was used to select anything.

## 1. Matrix

| source (documented fields) | patients with ≥1 record in Day (0,99] | currently consumed by | representation in use | never-tried representations | univariate screen (C; n) | ablation reliance (mean-fold C when removed) | assessment |
|---|---|---|---|---|---|---|---|
| clinical baseline (train.csv, 22 usable columns) | 974 | A, B, B2, C, M26 | one-hot/ordinal, stage/grade/age, therapy flags | low-order interaction structure among the six site flags, stage, grade and therapy flags (exploited only implicitly by trees) | AGEGROUP 0.439 (n=974); grade 0.541 (889); metastatic count 0.530 | metastatic unknown −0.027…−0.032; receptor unknown ≤ −0.003 | dominant, common-cause block |
| ECOG | 82% | A, B, B2, C, M26 | baseline/latest/change/best/worst/improved/worsened | irregular-time state with uncertainty; exposure-time normalised slope | latest 0.533 (891); worst−baseline 0.537 (761); change 0.525; 612/761 unchanged | longitudinal-off −0.002…−0.005 | weak, partly redundant (80% constant) |
| VS (weight, BP, HR) | 87% | C only | baseline/latest/change/slope/median/min/max (33) | pooled-percentile change; weight loss ≥ 5% flags (clinically defined) | weight % change 0.481 (inverted 0.519; 787); SBP baseline 0.462 | longitudinal-off inside C (−0.005 total) | weak |
| ECG (QTcF, QT, RR, HR) | 69% | C only | baseline/latest/change (14); QRS/PR absent by design | ΔQTcF as exposure covariate | QTcF first-post − baseline 0.474 (inverted 0.526; 346) | −0.0014 (C7) | weak, direction consistent with exposure–response (H4) |
| QoL (QS1 QLQ-C30, QS2 BR23) | 60% | C only | baseline/latest/change/worst/best (25) | trajectory with 2-timepoint design | 0.48–0.53 (273–762) | −0.0007 (C7) | thin: two-timepoint design, 279/763 both |
| PriorMED (documented timing/setting/response/reason; masked class opaque) | 984 rows; end known for 51% | C only (18 aggregates) | class counts, setting, response, duration, days-since-latest-end | a small interval panel in trees (tested here: no net gain); interval-censored recency | **days since last end 0.408 → 0.592 inverted (500)**; n rows 0.558 | prior-history-off −0.0124 (C7 only) | strongest non-baseline univariate; no tree gain |
| PriorRAD / PriorSUR | 613 / 755 rows (patient coverage not tabulated) | C only | recency/duration/location (documented) | — | n rows 0.532 | inside prior-history-off | thin |
| Toxicity burden (CTC/SAE counts) | 974 | B2 only | 8 burden features | HLG/SOC slot sets (masked, opaque) | CTCCOUNT 0.503; SAECOUNT 0.518 | B2 vs toxicity-absent −0.0016 | weak; documentation-intensity confound |
| MH / CM counts, masked slots | 974 | — (aggregates only) | counts | slot sets | CMCOUNT 0.523; MH 0.493 | — | untested beyond aggregates (M12C wide block inconclusive) |
| Observation process (visit counts/days/last-visit day) | — | excluded by policy | — | — | 0.496–0.504 | — | **no signal**: Phase I hypothesis H3 downgraded |
| Time since initial staging | 974 | clinical baseline | numeric | log / spline | 0.482 | — | weak |

Representation facts relevant to M26: METALOC1–6 are six binary (0/1) per-category flags (already a multi-hot encoding, prevalences 0.01–0.27); they are never blank in development (0.0%),
`metastatic_site_count` is the only derived count.

## 2. Reading

1. **Nothing in the registry has a univariate screen above 0.59.** The ceiling ≈ 0.65 is built
   from many small, partly redundant contributions plus one large one (metastatic status).
2. Longitudinal information is thin by design: ECOG changes in 20% of patients, QoL has two
   timepoints, ECG covers 69%. The M25R/H1 premise "rich longitudinal state" is limited by
   *coverage* in the registry, not by modelling.
3. The strongest non-baseline signal (prior-therapy interval) is **not** a free lunch:
   `14` shows no net benefit at tree level.
4. Observation-process proxies carry no marginal signal; hypothesis H3 (neutralisation) has no
   target in the registry.
5. Unexplored representation space is small: irregular-time state with uncertainty, ΔQTcF as
   exposure covariate, interaction structure among baseline flags; each has weak univariate support and a registry
   coverage of 35–70%.
