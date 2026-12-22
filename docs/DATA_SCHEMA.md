# Dataset schema and feature governance

Root: data/ in the verified remote tree. Source files are immutable. IDs are deterministic 16-character lowercase hex strings; join within split only. All feature *DAY <=99; negative days allowed. All training target times >99. Binary 0/1 unless otherwise documented. Masked numerical indices are categories unless documentation explicitly says otherwise. Do not infer identity or code mappings.

| File pair | Key / day | Content |
|---|---|---|
| train.csv / test.csv | USUBJID | Patient-level baseline and observation-window features; training only PROGRESS, PROGRESSDAY |
| VS.csv | USUBJID, VSTESTDAY | HRTRATE bpm, DIABP/SYSBP mmHg, WEIGHT kg, HEIGHT cm |
| ECOG.csv | USUBJID, ECOGDAY | ECOG grade 0 (fully active) to 4 |
| ECG.csv | USUBJID, ECGDAY | QTCFTIME, QTINTERV, QTINTERCAT (1 <480, 2 480–500, 3 >500 ms), QRSINTERV, PRINTERV, RRINTERV, EGHEARTRAT; QTcF extreme outliers retained; QRS/PR always missing in trial |
| QS1.csv | USUBJID, QSDAY | EORTC QLQ-C30 SCORE1 global health/QoL, SCORE2 function (higher better), SCORE3 symptom burden (higher worse), 0–100 |
| QS2.csv | USUBJID, QSDAY | QLQ-BR23 SCORE4 symptoms (higher worse), SCORE5 function (higher better), 0–100 |
| PriorMED.csv | USUBJID, PTMEDSTARTDAY, PTMEDENDDAY | PTMEDNAM masked 1–6, PTMEDSET 1 adjuvant/2 neoadjuvant/3 other; PTMEDBRESP 1 CR/2 PR/3 stable/4 progression; PTMEDREAS 1 progression-induced/2 other; END/BRESP/REAS masked if end >99 |
| PriorRAD.csv | USUBJID, RADIOSTARTDAY, RADIOENDDAY | RADIOSET 1 adjuvant/2 neoadjuvant/3 other; RADIOLOC 1 nodes/2 breast/3 brain/4 thorax/5 abdomen/6 other |
| PriorSUR.csv | USUBJID, SURGERYDAY | SURGERYRESIDIS 0 no/1 yes/98 not applicable/99 unknown |
| sample_submission.csv | USUBJID | prediction=0.0, example schema |

All supplementary files are under train/ or test/; 0, 1 or many rows per subject. Audit literal headers, key duplicates/conflicts and coverage; do not assume unique visit-day keys outside documented contracts. Patient-level expected 295/293 columns.

## Baseline semantics
- STUDYTYPE=1 trial, 2 registry. ETHNIC=1 Caucasian/2 Black/3 Asian/97 unknown/98 other (categorical); MENOSTAT=1 pre/peri/2 post; AGEGROUP=1 <50/2 50–<60/3 60–<70/4 70–<80/5 >=80. Do not derive exact age or infer missing identities.
- STAGEINIT/STAGEBSL AJCC stage 0–8 (0, IA, IB, IIA, IIB, IIIA, IIIB, IIIC, IV); STAGEINITDAY day of initial staging. META, LOC indicators; METALOC1–6 masked sites; RECSTATUS1–3 masked receptors; HISTGRAD=1–4, 99 unknown.
- AEACNRIB masked 1/2 or blank. SAECOUNT with SAESOC_1–17 and SAEHLG_1–41 (13 and 22 absent); blank when no retained coded SAEs, possibly including positive total due to pruning. CTCCOUNT with CTCSOC_1–17 and CTCHLG_1–25 blank when count zero. MHCOUNT with MHSOC_1–24/MHHLG_1–72 blank when count zero. CMCOUNT and CMATC_1–70 (65 absent). Preserve missing vs known absent; never reconstruct pruned codes.
- THERAPY1 SERD (Fulvestrant), 2 non-steroidal AI (Anastrozole/Letrozole), 3 steroidal AI (Exemestane), 4 chemotherapy, 5 GnRH analogue (Goserelin). THERAPY5 and 59 other study-specific aliases have no nonzero training support; identify actual unsupported columns via training audit, do not guess mapping.

## Feature manifest
For every engineered feature: name, source file/column(s), patient aggregation, time window, duplicate policy, units/category encoding, missingness semantics, learned-vs-fixed operation, training support, shared/registry/harmonized use, version. Baseline/day 0 rules must be explicit, latest <=99; avoid post-start observations mislabeled as baseline. Use directional deterioration only for clearly documented direction (e.g. higher ECOG or symptom burden, lower function/global health), with missing endpoint handling. Do not infer individual clinical responses or treatment recommendations.
