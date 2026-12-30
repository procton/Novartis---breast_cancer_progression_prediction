# M31A — Architecture Diagrams and Computational Graph (Mermaid)

All diagrams are derived from static notebook parsing without executing or importing third-party code. Node labels are summaries; exact branch metadata is in `reports/m31a_computational_graph.json` and `reports/m31a_prediction_branch_inventory.csv`.

## 1. Primary reference — LB 0.74 no-test-row-fits (goodpjw2008 edition)

```mermaid
flowchart TD
  RAW[Raw competition train/test + 8 supplemental tables] --> FEAT[Day<=99 feature tables: wide/probit/trio/domain_pair/recency/landmark/physiology/reduced]
  FEAT --> SEVEN[Seven-ranker study blend SHARES]
  FEAT --> K[Kernel K block]
  FEAT --> W[Wide W block]
  FEAT --> P[TabPFN v2 P block]
  FEAT --> PFT[ProgressionFreeTime RMST12]
  FEAT --> PROBIT[Probit ensemble 6 members]
  FEAT --> HAZ[Interval hazard bagged CatBoost]
  FEAT --> TRIO[Cox trio CatBoost/line/classifiers]
  FEAT --> CLIN[Clinical panel + clinical pairs + study model]
  PFT --> V15[RESOLVED public-weight stack v15]
  SEVEN --> V15
  K --> V15
  W --> V15
  P --> V15
  V15 --> TRIAL[Trial: live weight solver + checks / Registry: fixed core]
  TRIAL --> G[G_STEP public normal-score adjustment]
  PFT --> FINAL[day99_final capped registry shift / trial median agreement]
  G --> FINAL
  FINAL --> SUB[rank01 within each study -> submission.csv]
  P -->|missing fallback recipe73 only| K
  SEVEN --> PROBIT
  PROBIT --> SEVEN
  TRIO --> SEVEN
  HAZ --> SEVEN
  CLIN --> SEVEN
  K --> SEVEN
  W --> SEVEN
  P --> SEVEN
```

**Active vs dead code:** active path is cells 38–40 (`StackedBlend.fit`, `prepare`, `study_predictions`, `save_submission`). `h081_*` test-row student functions, `prior_records` student and `stack` fallback are dead/unreachable in LB0.74; cell 0 figure is diagnostic only. Public `no-test-row-fits` refers only to the two removed test-row students; other transductive ranks/public-board weights remain active.

## 2. Recipe73 (embedded public_recipe73 module)

```mermaid
flowchart LR
  R0[Recipe73 cell3 answer] --> R1[load train/test tables]
  R1 --> R2[StackedBlend.fit: seven rankers + PFT + K/W/P blocks]
  R2 --> R3[rankings per study]
  R3 --> R4[solved: RESOLVED public weights]
  R4 --> R5[submission.csv]
  R2 -. missing TabPFN .-> R6[drop P; add P weight to K]
  R2 -. missing SurvivalPFN .-> R7[warn/shift trial share]
```

## 3. Second opinion beyond 0.73 (experimental trial consensus)

```mermaid
flowchart TD
  S0[Backup Ridge Cox 0.25] --> S1[export backup prediction]
  S1 --> S2[PublicBlend seven-model fit]
  S2 --> S3[OldRankings: M/K/W/P/F/C/Y/V1LP etc]
  S3 --> S4[fixed WEIGHTS mix]
  S4 --> S5[Trial: 85/15 correlation live solver]
  S4 --> S6[Registry: registry_adjust pull 0.08]
  S5 --> S7[export final submission]
  S6 --> S7
  S0 -. exception/fallback .-> S7
```

## 4. Feature-to-branch lineage (primary reference)

```mermaid
flowchart LR
  B[Main baseline / prior tables] --> WIDE[Wide trajectory features]
  V[VS/ECG/ECOG/QS1/QS2] --> WIDE
  P[PriorMED/RAD/SUR] --> WIDE
  P --> P3[P3-safe accepted transfer in K05/K06]
  WIDE --> PROBIT[PROBIT_COLUMNS ~140]
  WIDE --> TRIO[trio core/full/compact/tree/raw]
  WIDE --> DOM[domain_pair_table + reduced]
  WIDE --> LAND[landmark_table + physiology_table]
  LAND --> PFT[PFT RMST12 trial/registry]
  LAND --> SPFN[SurvivalPFN trial Day100]
  B --> M30F3[M30 safe F3 48 cols]
  V --> M30F3
  P --> M30F3
  WIDE --> K06[K06 neutral/transfer/burden features]
```
