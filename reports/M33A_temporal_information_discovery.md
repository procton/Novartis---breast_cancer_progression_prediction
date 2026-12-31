# M33A — Cross-Modal Temporal Information Discovery

**Final status token:** `M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED`

Starting checkpoint: `c40331487b8e5da2ebea7dd1e2706b1341b941e6`  
Config SHA-256: `80356f3384620d579b0fe26a86d0fbc60ad8cf646d5113d6b62fd8866b202c03`  

## Executive conclusion

Outcome-blind audit of 974 frozen development patients. Primary 7-day coverage is highest for P01 (664 patients with baseline matched + follow-up) and repeated-state support is highest for P01 (623 patients with >=3 states and >=2 positive intervals). Recommended concepts under predeclared outcome-free gates: 5. Final status: M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED. This is representation-information evidence only, not prognostic utility.

## Historical novelty assessment

Historical implementations were inspected directly in M5, M8C.4, M16/M16.1, M25R, M27B, M31B and K06 source/config files. None implements temporally matched cross-modal change states, joint persistence/recovery/reversal, cross-modal change ordering or joint acceleration; K06's 79 temporal columns are independent per-modality summaries and M31B interactions are products of summaries.

| Proposed information | Historical status | Closest accepted source | Material distinction |
|---|---|---|---|
| Cross-modal synchronized changes | NOT_IDENTICALLY_IMPLEMENTED | M16 joint empirical Bayes shared latent random intercept/slope across six channels (src/novartis_pfs/m16/eb.py JointEBModel, lines ~402-660); M16.1 independent EB per-channel posterior summary at Day 0/Day 99 (src/novartis_pfs/m16_1/features.py, lines ~1-214); M8C.4 single-modality harmonized windows (src/novartis_pfs/features/m8c4_temporal.py, lines ~27-166, 250-420) | No historical feature requires two different modalities to be measured within a matching tolerance or computes an interval change jointly on aligned dates. |
| Temporally matched changes | NOT_IDENTICALLY_IMPLEMENTED | M5 same-day paired derivation for BMI/pulse pressure only (src/novartis_pfs/features/m5_factory.py, _paired_day_map lines ~690-708; builders ~1857-1920); M16 longitudinal support audit counts cross-modality overlap only (src/novartis_pfs/m16/longitudinal.py, lines ~418-501) without constructing matched change features | Paired same-day BMI/pulse pressure is within-table derived physiology, not a temporal change matched across ECOG/VS/QoL/ECG observations. |
| Joint deterioration persistence | NOT_IDENTICALLY_IMPLEMENTED | M8C.4 m8c4_ecog_persistent_worsening (ECOG only) and m8c4_weight_persistent_loss/gain (weight only) (src/novartis_pfs/features/m8c4_temporal.py, lines ~60-159, 280-420, 560-625) | Historical persistence is single-modality; no joint cross-modal matched interval requirement. |
| Joint recovery | NOT_IDENTICALLY_IMPLEMENTED | M8C.4 m8c4_ecog_recovery_after_worsening (single modality, fixed W56/W84 windows; src/novartis_pfs/features/m8c4_temporal.py lines ~112-125, 314-325) | Recovery is ECOG-only and window-based; no simultaneous two-modality recovery matched in time. |
| Cross-modal trajectory discordance | NOT_IDENTICALLY_IMPLEMENTED | M31B FIXED_INTERACTION_COLUMNS (products of independent summaries; src/novartis_pfs/m31b/features.py lines ~40-46, 104-142; reports/m31b_feature_manifest.json trajectory_columns 79 + fixed_interactions 12); M5/M31B baseline/latest/change summaries | Products of independently calculated summaries and static interactions do not detect temporally opposing or simultaneously worsening matched changes. |
| Acceleration of simultaneous deterioration | NOT_IDENTICALLY_IMPLEMENTED | M8C.4 m8c4_ecog_early_late_change_delta (single-modality ECOG W56->W84 delta; src/novartis_pfs/features/m8c4_temporal.py lines ~70-125, 270-315) | Single-modality fixed-window difference, not a matched cross-modal early-vs-late rate contrast. |
| Temporal ordering of changes across modalities | NOT_IDENTICALLY_IMPLEMENTED | M5/M8C.4 window summaries and slopes; M16/M16.1 random intercept/slope; M27B two-window ECOG contrast (src/novartis_pfs/m27b/ecog.py lines ~39-253); M25R missed-opportunities audit (reports/m25r/15_missed_opportunities.md section 1) proposed a partially pooled joint trajectory as an untested hypothesis | No accepted feature uses the relative timing or sequence order of changes between modalities; M25R only proposed such a direction and did not implement it. |

Existing mechanisms deliberately distinguished: independent per-modality changes, products of independent summaries/static interactions, independent slopes, and generic latent representations (M16/M16.1 EB). K06 contains no M8C.4, M16/M16.1 EB or M27B ECOG contrast features.

## Development measurement timeline support (n=974 frozen development patients)

| Modality | Any valid obs | Baseline | Follow-up | >=2 days | >=3 days | >=4 days | Baseline+late | Multiple treatment windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M01 ecog | 891 | 855 | 796 | 784 | 711 | 613 | 618 | 708 |
| M02 weight | 949 | 907 | 829 | 814 | 728 | 625 | 627 | 719 |
| M03 heart_rate | 843 | 748 | 753 | 716 | 619 | 513 | 496 | 618 |
| M04 systolic_bp | 834 | 735 | 750 | 714 | 618 | 507 | 497 | 622 |
| M05 diastolic_bp | 834 | 735 | 750 | 714 | 618 | 507 | 497 | 622 |
| M06 pulse_pressure | 834 | 735 | 750 | 714 | 618 | 507 | 497 | 622 |
| M07 qtcf | 590 | 429 | 507 | 425 | 266 | 97 | 61 | 226 |
| M08 qs1_global_health | 753 | 446 | 580 | 369 | 4 | 0 | 271 | 100 |
| M09 qs1_function | 763 | 457 | 585 | 381 | 4 | 0 | 277 | 106 |
| M10 qs1_symptom_burden | 762 | 457 | 584 | 381 | 4 | 0 | 277 | 106 |
| M11 qs2_symptoms | 761 | 461 | 586 | 380 | 4 | 0 | 284 | 98 |
| M12 qs2_function | 758 | 457 | 584 | 377 | 4 | 0 | 281 | 98 |

Observation-day and within-patient separation distributions are reported in the diagnostics JSON. No observations were fabricated, forward-filled, backward-filled or interpolated; day>99 and conflicting ordinal same-day values fail closed/are omitted under the accepted duplicate policy.

Actual observation-day and within-patient consecutive-separation distributions:

| Modality | Observation-day median [p25, p75] (min–max) | Earliest-day median [p25, p75] | Latest-day median [p25, p75] | Consecutive-separation median [p25, p75] (n gaps) |
|---|---|---|---|---|
| M01 ecog | 31.0 [13.0, 59.0] (0.0-99.0) | 0.00 [0.00, 0.00] | 84.00 [61.00, 88.50] | 17.0 [14.0, 28.0] (2780) |
| M02 weight | 31.0 [10.0, 59.0] (-75.0-99.0) | 0.00 [0.00, 0.00] | 84.00 [59.00, 88.00] | 18.0 [14.0, 28.0] (2833) |
| M03 heart_rate | 31.0 [13.0, 58.0] (-75.0-99.0) | 0.00 [0.00, 0.00] | 83.00 [56.00, 87.00] | 17.0 [14.0, 28.0] (2391) |
| M04 systolic_bp | 31.0 [13.0, 59.0] (-75.0-99.0) | 0.00 [0.00, 0.00] | 83.00 [56.00, 87.00] | 17.0 [14.0, 28.0] (2368) |
| M05 diastolic_bp | 31.0 [13.0, 59.0] (-75.0-99.0) | 0.00 [0.00, 0.00] | 83.00 [56.00, 87.00] | 17.0 [14.0, 28.0] (2368) |
| M06 pulse_pressure | 31.0 [13.0, 59.0] (-75.0-99.0) | 0.00 [0.00, 0.00] | 83.00 [56.00, 87.00] | 17.0 [14.0, 28.0] (2368) |
| M07 qtcf | 15.0 [0.0, 32.0] (-78.0-99.0) | 0.00 [0.00, 2.00] | 28.00 [15.00, 48.00] | 15.0 [14.0, 28.0] (841) |
| M08 qs1_global_health | 18.0 [0.0, 92.0] (-21.0-99.0) | 0.00 [0.00, 19.00] | 91.00 [3.00, 94.00] | 92.0 [88.0, 94.0] (373) |
| M09 qs1_function | 18.0 [0.0, 92.0] (-21.0-99.0) | 0.00 [0.00, 18.00] | 91.00 [2.00, 94.00] | 91.0 [88.0, 94.0] (385) |
| M10 qs1_symptom_burden | 18.0 [0.0, 92.0] (-21.0-99.0) | 0.00 [0.00, 18.00] | 91.00 [2.00, 94.00] | 91.0 [88.0, 94.0] (385) |
| M11 qs2_symptoms | 16.0 [0.0, 92.0] (-35.0-99.0) | 0.00 [0.00, 16.00] | 91.00 [4.00, 94.00] | 92.0 [89.0, 94.0] (384) |
| M12 qs2_function | 17.0 [0.0, 92.0] (-35.0-99.0) | 0.00 [0.00, 17.00] | 91.00 [4.00, 94.00] | 92.0 [89.0, 94.0] (381) |

## Pairwise coverage matrix (primary pairs; tolerance = 7 days)

| Pair | Modalities | >=1 matched | >=2 | >=3 | Baseline+aligned follow-up | Baseline matched + follow-up | >=2 post-baseline | Sufficient repeated states (>=3 states, >=2 intervals) | Median span (days) | Median abs separation (days) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P01 | ECOG x weight | 855 | 716 | 623 | 690 | 664 | 636 | 623 | 84.000 | 0.000 |
| P02 | ECOG x heart rate | 781 | 633 | 535 | 583 | 571 | 560 | 535 | 84.000 | 0.000 |
| P03 | ECOG x QS1 global health | 530 | 106 | 0 | 93 | 88 | 18 | 0 | 90.000 | 0.000 |
| P04 | ECOG x QS1 function | 543 | 109 | 0 | 95 | 90 | 19 | 0 | 89.500 | 0.000 |
| P05 | ECOG x QS1 symptom burden | 542 | 109 | 0 | 95 | 90 | 19 | 0 | 89.500 | 0.000 |
| P06 | Weight x QS1 global health | 539 | 116 | 0 | 106 | 98 | 18 | 0 | 90.000 | 0.000 |
| P07 | Weight x heart rate | 835 | 686 | 583 | 636 | 636 | 602 | 583 | 84.000 | 0.000 |
| P08 | ECOG x pulse pressure | 777 | 642 | 542 | 587 | 575 | 573 | 542 | 84.000 | 0.000 |
| P09 | ECOG x QTcF | 479 | 311 | 175 | 279 | 246 | 217 | 175 | 29.000 | 0.000 |
| P10 | Weight x QS2 symptoms | 553 | 116 | 0 | 110 | 101 | 15 | 0 | 90.000 | 0.000 |

Tolerance sensitivity (>=1 matched, baseline matched + follow-up, sufficient repeated states) for primary pairs:

| Pair | tol 0 >=1 | tol 3 >=1 | tol 7 >=1 | tol 14 >=1 | tol 0 base+fu | tol 7 base+fu | tol 14 base+fu | tol 0 repeated | tol 7 repeated | tol 14 repeated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P01 | 849 | 851 | 855 | 860 | 625 | 664 | 681 | 617 | 623 | 625 |
| P02 | 775 | 778 | 781 | 788 | 542 | 571 | 578 | 530 | 535 | 539 |
| P03 | 402 | 466 | 530 | 589 | 13 | 88 | 159 | 0 | 0 | 2 |
| P04 | 415 | 478 | 543 | 601 | 13 | 90 | 163 | 0 | 0 | 2 |
| P05 | 414 | 477 | 542 | 600 | 13 | 90 | 163 | 0 | 0 | 2 |
| P06 | 401 | 468 | 539 | 620 | 14 | 98 | 163 | 0 | 0 | 2 |
| P07 | 835 | 835 | 835 | 835 | 636 | 636 | 636 | 583 | 583 | 587 |
| P08 | 771 | 775 | 777 | 783 | 545 | 575 | 582 | 535 | 542 | 544 |
| P09 | 397 | 458 | 479 | 509 | 180 | 246 | 263 | 123 | 175 | 197 |
| P10 | 415 | 484 | 553 | 630 | 14 | 101 | 170 | 0 | 0 | 2 |

## Three-modality coverage

| Triple | Modalities | tol | >=1 matched | >=2 | >=3 | Baseline matched + follow-up | >=2 post-baseline | Repeated states | Median triple max separation (days) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T01 | ECOG x weight x heart rate | 0 | 769 | 609 | 511 | 532 | 534 | 511 | 0.000 |
| T01 | ECOG x weight x heart rate | 3 | 772 | 613 | 513 | 546 | 534 | 513 | 0.000 |
| T01 | ECOG x weight x heart rate | 7 | 775 | 615 | 515 | 561 | 534 | 515 | 0.000 |
| T01 | ECOG x weight x heart rate | 14 | 782 | 619 | 521 | 569 | 541 | 521 | 0.000 |
| T02 | ECOG x weight x QS1 global health | 0 | 360 | 13 | 0 | 12 | 1 | 0 | 0.000 |
| T02 | ECOG x weight x QS1 global health | 3 | 419 | 45 | 0 | 38 | 7 | 0 | 0.000 |
| T02 | ECOG x weight x QS1 global health | 7 | 482 | 93 | 0 | 78 | 15 | 0 | 0.000 |
| T02 | ECOG x weight x QS1 global health | 14 | 553 | 176 | 2 | 140 | 38 | 2 | 0.000 |
| T03 | ECOG x weight x QS1 symptom burden | 0 | 372 | 13 | 0 | 12 | 1 | 0 | 0.000 |
| T03 | ECOG x weight x QS1 symptom burden | 3 | 431 | 46 | 0 | 39 | 7 | 0 | 0.000 |
| T03 | ECOG x weight x QS1 symptom burden | 7 | 494 | 95 | 0 | 80 | 15 | 0 | 0.000 |
| T03 | ECOG x weight x QS1 symptom burden | 14 | 564 | 181 | 2 | 144 | 39 | 2 | 0.000 |
| T04 | ECOG x weight x pulse pressure | 0 | 768 | 622 | 519 | 539 | 546 | 519 | 0.000 |
| T04 | ECOG x weight x pulse pressure | 3 | 772 | 624 | 522 | 553 | 546 | 522 | 0.000 |
| T04 | ECOG x weight x pulse pressure | 7 | 774 | 627 | 524 | 569 | 547 | 524 | 0.000 |
| T04 | ECOG x weight x pulse pressure | 14 | 780 | 631 | 529 | 577 | 553 | 529 | 0.000 |

## Joint-change support (primary 7-day tolerance)

Concept support is computational coverage only; it is not evidence of prognostic utility. Concepts requiring documented/hypothesis clinical directions are not evaluated for signed-only modalities. Full per-concept nonzero counts, unique-value counts, standard deviations, quantiles and degenerate-frequency diagnostics are recorded in `reports/m33a_information_diagnostics.json`.

| Pair | Concept | Applicable | Eligible | Nonmissing | Nontrivial | Mean | Median | IQR | Support rule pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| P01 | J01 | True | 716 | 716 | 51 | 0.0712 | 0.0000 | 0.0000 | True |
| P01 | J02 | True | 716 | 716 | 29 | 0.0405 | 0.0000 | 0.0000 | False |
| P01 | J03 | True | 716 | 716 | 64 | 0.0894 | 0.0000 | 0.0000 | True |
| P01 | J04 | True | 623 | 623 | 0 | 0.0000 | 0.0000 | 0.0000 | False |
| P01 | J05 | True | 623 | 623 | 3 | 0.0048 | 0.0000 | 0.0000 | False |
| P01 | J06 | True | 623 | 623 | 6 | 0.0096 | 0.0000 | 0.0000 | False |
| P01 | J07 | True | 623 | 623 | 505 | 0.0001 | 0.0000 | 0.0025 | True |
| P01 | J08 | True | 623 | 126 | 72 | 18.9107 | 14.0000 | 32.2500 | True |
| P01 | J09 | True | 716 | 124 | 124 | 0.4624 | 0.4167 | 1.0000 | True |
| P01 | J10 | True | 716 | 716 | 585 | 0.2399 | 0.0620 | 0.2520 | True |
| P01 | J11 | True | 716 | 716 | 414 | 0.5782 | 1.0000 | 1.0000 | True |
| P01 | J12 | True | 623 | 623 | 7 | 0.0112 | 0.0000 | 0.0000 | False |
| P02 | J07 | True | 535 | 534 | 523 | -0.0017 | -0.0011 | 0.0157 | True |
| P02 | J08 | True | 535 | 130 | 86 | 21.4981 | 21.0000 | 33.6875 | True |
| P02 | J09 | True | 633 | 147 | 147 | 0.5057 | 0.5000 | 1.0000 | True |
| P02 | J10 | True | 633 | 633 | 622 | 0.8377 | 0.7227 | 0.6649 | True |
| P03 | J01 | True | 106 | 106 | 7 | 0.0660 | 0.0000 | 0.0000 | False |
| P03 | J02 | True | 106 | 106 | 4 | 0.0377 | 0.0000 | 0.0000 | False |
| P03 | J03 | True | 106 | 106 | 7 | 0.0660 | 0.0000 | 0.0000 | False |
| P03 | J04 | True | 0 | 0 | 0 |  |  |  | False |
| P03 | J05 | True | 0 | 0 | 0 |  |  |  | False |
| P03 | J06 | True | 0 | 0 | 0 |  |  |  | False |
| P03 | J07 | True | 0 | 0 | 0 |  |  |  | False |
| P03 | J08 | True | 0 | 0 | 0 |  |  |  | False |
| P03 | J09 | True | 106 | 18 | 18 | 0.3889 | 0.0000 | 1.0000 | False |
| P03 | J10 | True | 106 | 106 | 87 | 1.0516 | 0.7919 | 1.1849 | False |
| P03 | J11 | True | 106 | 106 | 23 | 0.2170 | 0.0000 | 0.0000 | False |
| P03 | J12 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J01 | True | 109 | 109 | 7 | 0.0642 | 0.0000 | 0.0000 | False |
| P04 | J02 | True | 109 | 109 | 4 | 0.0367 | 0.0000 | 0.0000 | False |
| P04 | J03 | True | 109 | 109 | 8 | 0.0734 | 0.0000 | 0.0000 | False |
| P04 | J04 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J05 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J06 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J07 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J08 | True | 0 | 0 | 0 |  |  |  | False |
| P04 | J09 | True | 109 | 19 | 19 | 0.4211 | 0.0000 | 1.0000 | False |
| P04 | J10 | True | 109 | 109 | 105 | 0.7513 | 0.5618 | 0.9075 | False |
| P04 | J11 | True | 109 | 109 | 38 | 0.3486 | 0.0000 | 1.0000 | False |
| P04 | J12 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J01 | True | 109 | 109 | 8 | 0.0734 | 0.0000 | 0.0000 | False |
| P05 | J02 | True | 109 | 109 | 3 | 0.0275 | 0.0000 | 0.0000 | False |
| P05 | J03 | True | 109 | 109 | 7 | 0.0642 | 0.0000 | 0.0000 | False |
| P05 | J04 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J05 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J06 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J07 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J08 | True | 0 | 0 | 0 |  |  |  | False |
| P05 | J09 | True | 109 | 18 | 18 | 0.6111 | 1.0000 | 1.0000 | False |
| P05 | J10 | True | 109 | 109 | 104 | 0.7888 | 0.5595 | 1.1189 | False |
| P05 | J11 | True | 109 | 109 | 41 | 0.3761 | 0.0000 | 1.0000 | False |
| P05 | J12 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J01 | True | 116 | 116 | 13 | 0.1121 | 0.0000 | 0.0000 | False |
| P06 | J02 | True | 116 | 116 | 24 | 0.2069 | 0.0000 | 0.0000 | False |
| P06 | J03 | True | 116 | 116 | 33 | 0.2845 | 0.0000 | 1.0000 | False |
| P06 | J04 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J05 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J06 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J07 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J08 | True | 0 | 0 | 0 |  |  |  | False |
| P06 | J09 | True | 116 | 70 | 70 | 0.5286 | 1.0000 | 1.0000 | False |
| P06 | J10 | True | 116 | 116 | 109 | 0.9859 | 0.7919 | 1.1575 | False |
| P06 | J11 | True | 116 | 116 | 17 | 0.1466 | 0.0000 | 0.0000 | False |
| P06 | J12 | True | 0 | 0 | 0 |  |  |  | False |
| P07 | J07 | True | 583 | 582 | 574 | -0.0023 | -0.0016 | 0.0137 | True |
| P07 | J08 | True | 583 | 478 | 327 | 22.4184 | 21.0000 | 35.0000 | True |
| P07 | J09 | True | 686 | 539 | 539 | 0.5229 | 0.5000 | 0.8000 | True |
| P07 | J10 | True | 686 | 686 | 677 | 0.7033 | 0.6119 | 0.4697 | True |
| P08 | J07 | True | 542 | 540 | 517 | -0.0017 | -0.0012 | 0.0157 | True |
| P08 | J08 | True | 542 | 129 | 82 | 19.9709 | 17.5000 | 32.0000 | True |
| P08 | J09 | True | 642 | 145 | 145 | 0.5356 | 1.0000 | 1.0000 | True |
| P08 | J10 | True | 642 | 642 | 624 | 0.8389 | 0.7322 | 0.6799 | True |
| P09 | J07 | True | 175 | 174 | 174 | -0.0027 | -0.0031 | 0.0183 | True |
| P09 | J08 | True | 175 | 37 | 24 | 15.3649 | 14.0000 | 21.0000 | False |
| P09 | J09 | True | 311 | 54 | 54 | 0.3611 | 0.0000 | 1.0000 | True |
| P09 | J10 | True | 311 | 311 | 311 | 0.7176 | 0.5109 | 0.6622 | True |
| P10 | J01 | True | 116 | 116 | 25 | 0.2155 | 0.0000 | 0.0000 | False |
| P10 | J02 | True | 116 | 116 | 15 | 0.1293 | 0.0000 | 0.0000 | False |
| P10 | J03 | True | 116 | 116 | 37 | 0.3190 | 0.0000 | 1.0000 | False |
| P10 | J04 | True | 0 | 0 | 0 |  |  |  | False |
| P10 | J05 | True | 0 | 0 | 0 |  |  |  | False |
| P10 | J06 | True | 0 | 0 | 0 |  |  |  | False |
| P10 | J07 | True | 0 | 0 | 0 |  |  |  | False |
| P10 | J08 | True | 0 | 0 | 0 |  |  |  | False |
| P10 | J09 | True | 116 | 77 | 77 | 0.4805 | 0.0000 | 1.0000 | False |
| P10 | J10 | True | 116 | 116 | 114 | 0.7766 | 0.5810 | 0.7282 | False |
| P10 | J11 | True | 116 | 116 | 29 | 0.2500 | 0.0000 | 0.2500 | False |
| P10 | J12 | True | 0 | 0 | 0 |  |  |  | False |

## Redundancy diagnostics

Outcome-independent diagnostics compare each concept against reconstructed K06/M31B summary information. Cross-fitted ridge projections use deterministic outcome-free folds; residual variance fraction = 1 - cross-fitted R2. No patient IDs are used as features.

| Pair | Concept | Pair-summary residual frac | Full K06 residual frac | M31B residual frac | Availability R2 | Max |Pearson| feature | Matched-neighbor material diff frac | Documentation class |
|---|---|---:|---:|---:|---:|---|---:|---|
| P01 | J01 | 0.706 | 0.814 | 0.820 | -0.027 | ecog_worsened (0.509) | 0.050 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J02 | 0.767 | 0.848 | 0.848 | -0.027 | ecog_improved (0.480) | 0.022 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P01 | J03 | 0.856 | 0.936 | 0.930 | -0.030 | ecog_improved (0.370) | 0.097 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J04 |  |  |  |  | ecog_baseline (0.000) | 0.000 | NOT_EVALUATED_INSUFFICIENT_NONMISSING |
| P01 | J05 | 0.997 | 1.196 | 1.104 | -0.019 | base_HISTGRAD (0.213) | 0.009 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P01 | J06 | 1.002 | 1.200 | 1.174 | -0.021 | ecog_worsened (0.210) | 0.013 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P01 | J07 | 0.884 | 1.041 | 1.030 | -0.044 | qs1_function_change (0.175) | 0.575 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J08 | 1.153 | 2.988 | 2.858 | -0.011 | ecg_egheartrat_change (0.248) | 0.714 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J09 | 1.024 | 2.742 | 2.544 | -0.262 | qs1_function_change (0.421) | 0.278 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J10 | 0.393 | 0.488 | 0.519 | 0.040 | ecog_worst (0.455) | 0.428 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J11 | 0.894 | 1.002 | 0.993 | 0.071 | vs_bmi_change (0.339) | 0.295 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P01 | J12 | 0.900 | 1.108 | 1.101 | -0.002 | base_HISTGRAD (0.132) | 0.013 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P02 | J07 | 0.930 | 1.064 | 1.117 | -0.060 | vs_hrtrate_slope_per_day (0.266) | 0.839 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P02 | J08 | 1.322 | 3.769 | 3.338 | 0.050 | ecg_egheartrat_baseline (0.181) | 0.792 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P02 | J09 | 1.193 | 3.526 | 3.025 | -0.066 | base_METALOC3 (0.177) | 0.407 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P02 | J10 | 0.800 | 0.948 | 0.963 | 0.011 | ecog_worst (0.288) | 0.904 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P03 | J01 | 0.542 | 1.045 | 1.309 | -0.032 | ecog_worsened (0.711) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P03 | J02 | 1.026 | 1.642 | 1.354 | -0.076 | ecog_improved (0.745) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P03 | J03 | 1.195 | 2.900 | 1.942 | -0.042 | ecg_qtc_category_baseline (0.394) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P03 | J10 | 0.138 | 0.174 | 0.160 | -0.047 | qs1_global_health_worst (0.509) | 0.167 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P03 | J11 | 0.980 | 1.589 | 2.410 | -0.068 | qs1_global_health_change (0.531) | 0.083 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P04 | J01 | 0.586 | 1.234 | 1.059 | -0.175 | ecog_worsened (0.712) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P04 | J02 | 0.510 | 1.266 | 1.131 | -0.054 | ecog_improved (0.745) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P04 | J03 | 0.961 | 1.454 | 1.606 | -0.091 | ecog_worsened (0.439) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P04 | J10 | 0.136 | 0.293 | 0.249 | -0.015 | ecog_worsened (0.565) | 0.500 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P04 | J11 | 0.668 | 2.115 | 1.686 | -0.057 | qs1_function_change (0.565) | 0.062 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P05 | J01 | 0.539 | 1.078 | 0.608 | -0.127 | ecog_worsened (0.765) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P05 | J02 | 0.838 | 2.057 | 2.034 | -0.039 | ecog_improved (0.642) | 0.000 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P05 | J03 | 0.789 | 1.839 | 1.367 | -0.008 | ecog_improved (0.542) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P05 | J10 | 0.130 | 0.361 | 0.387 | -0.023 | qs1_symptom_burden_worst (0.548) | 0.389 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P05 | J11 | 0.710 | 1.864 | 1.755 | -0.100 | qs1_symptom_burden_change (0.496) | 0.056 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P06 | J01 | 0.845 | 1.808 | 1.731 | -0.214 | qs1_global_health_change (0.461) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P06 | J02 | 0.719 | 1.485 | 1.240 | -0.165 | vs_bmi_change (0.450) | 0.143 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P06 | J03 | 1.093 | 2.787 | 2.166 | -0.041 | vs_weight_change (0.303) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P06 | J09 | 1.156 | 25.798 | 1.978 | -0.463 | ecog_improved (0.345) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P06 | J10 | 0.047 | 0.120 | 0.112 | -0.136 | qs1_global_health_worst (0.574) | 0.286 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P06 | J11 | 1.158 | 2.830 | 3.610 | -0.135 | ecg_qtcftime_baseline (0.316) | 0.143 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P07 | J07 | 0.847 | 1.050 | 1.078 | -0.033 | vs_hrtrate_slope_per_day (0.268) | 0.871 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P07 | J08 | 1.019 | 1.258 | 1.270 | 0.022 | ecg_egheartrat_latest (0.171) | 0.881 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P07 | J09 | 1.028 | 1.290 | 1.282 | -0.026 | ecg_egheartrat_baseline (0.124) | 0.802 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P07 | J10 | 0.897 | 1.062 | 1.058 | -0.009 | vs_hrtrate_latest (0.180) | 0.926 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P08 | J07 | 1.034 | 1.099 | 1.102 | -0.051 | qs2_function_change (0.178) | 0.868 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P08 | J08 | 1.160 | 2.410 | 1.843 | -0.030 | qs2_function_change (0.327) | 0.760 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P08 | J09 | 1.032 | 1.417 | 2.183 | -0.289 | base_METALOC2 (0.268) | 0.394 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P08 | J10 | 0.720 | 0.805 | 0.800 | -0.018 | ecog_improved (0.275) | 0.908 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P09 | J07 | 1.270 | 2.324 | 2.354 | -0.088 | qs1_function_change (0.237) | 0.917 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P09 | J08 | 1.597 | 5.258 | 5.462 | -0.360 | base_METALOC4 (0.433) | 1.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P09 | J09 | 1.194 | 41.347 | 1.809 | -0.186 | base_RECSTATUS3 (0.343) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P09 | J10 | 0.844 | 0.966 | 0.930 | -0.052 | ecg_qtcftime_latest (0.480) | 0.779 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P10 | J01 | 0.693 | 2.431 | 2.011 | -0.078 | vs_bmi_change (0.448) | 0.000 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P10 | J02 | 1.032 | 2.806 | 3.003 | -0.001 | qs2_symptoms_change (0.298) | 0.143 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P10 | J03 | 1.087 | 3.198 | 2.522 | -0.137 | base_METALOC2 (0.268) | 0.429 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P10 | J09 | 1.166 | 2.777 | 3.604 | -0.375 | base_METALOC2 (0.355) |  | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |
| P10 | J10 | 0.033 | 0.112 | 0.103 | -0.023 | qs2_symptoms_worst (0.639) | 0.857 | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY |
| P10 | J11 | 0.852 | 2.792 | 3.030 | -0.119 | qs2_symptoms_change (0.435) | 0.429 | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY |

Matched marginal-summary audit (baseline/latest/change for both modalities):

| Pair | Complete summary patients | Exact multi-patient summary groups | Patients in exact multi groups | Approx matched neighbor pairs (radius 0.5 standardized) | Median summary distance | Max matched-neighbor material-difference fraction (concept) |
|---|---:|---:|---:|---:|---:|---|
| P01 | 691 | 65 | 176 | 415 | 0.099 | 0.714 (J08) |
| P02 | 588 | 44 | 106 | 332 | 0.122 | 0.904 (J10) |
| P03 | 228 | 46 | 132 | 86 | 0.000 | 0.167 (J10) |
| P04 | 233 | 4 | 8 | 116 | 0.195 | 0.500 (J10) |
| P05 | 233 | 6 | 12 | 116 | 0.226 | 0.389 (J10) |
| P06 | 238 | 1 | 2 | 29 | 0.335 | 0.286 (J10) |
| P07 | 638 | 0 | 0 | 217 | 0.385 | 0.926 (J10) |
| P08 | 590 | 54 | 165 | 354 | 0.093 | 0.908 (J10) |
| P09 | 304 | 0 | 0 | 172 | 0.144 | 1.000 (J08) |
| P10 | 250 | 0 | 0 | 37 | 0.407 | 0.857 (J10) |

Analytical/empirical equivalence result: no evaluated concept was an exact/affine duplicate of any K06 summary column; all concepts require matched interval states or multi-state sequence order, whereas K06/M31B contain independent endpoint/window summaries.

## Temporal destruction results

Deterministic within-patient follow-up value permutations: up to 100 permutations/patient, seed 20270331, one modality at a time; baseline and day/value multisets preserved; interior-only mode preserves first and last follow-up observations.

| Pair | Permute A eligible>=2fu | Permute B eligible>=2fu | Interior A possible>=4fu | Interior B possible>=4fu |
|---|---:|---:|---:|---:|
| P01 | 723 | 733 | 427 | 424 |
| P02 | 723 | 642 | 427 | 344 |
| P03 | 723 | 100 | 427 | 0 |
| P04 | 723 | 106 | 427 | 0 |
| P05 | 723 | 106 | 427 | 0 |
| P06 | 733 | 100 | 424 | 0 |
| P07 | 733 | 642 | 424 | 344 |
| P08 | 723 | 644 | 427 | 341 |
| P09 | 723 | 309 | 427 | 49 |
| P10 | 733 | 98 | 424 | 0 |

Full-followup destruction summary (pooled direction 'either'; metric-specific sensitivity score):

| Pair | Concept | Evaluated | Changed patients | Mean changed fraction (binary) | Mean abs change (continuous) | Change / orig SD | Sensitivity score | Interior-only evaluated | Interior mean changed fraction / mean abs change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P01 | J01 | 692 | 96 | 0.0555 |  |  | 0.0555 | 461 | 0.0448 |
| P01 | J02 | 692 | 89 | 0.0439 |  |  | 0.0439 | 461 | 0.0301 |
| P01 | J03 | 692 | 112 | 0.0746 |  |  | 0.0746 | 461 | 0.0520 |
| P01 | J04 | 623 | 1 | 0.0000 |  |  | 0.0000 | 445 | 0.0004 |
| P01 | J05 | 623 | 34 | 0.0110 |  |  | 0.0110 | 445 | 0.0121 |
| P01 | J06 | 623 | 20 | 0.0113 |  |  | 0.0113 | 445 | 0.0106 |
| P01 | J07 | 623 | 502 |  | 0.0039 | 0.3058 | 0.3058 | 445 | 0.0020 |
| P01 | J08 | 126 | 117 |  | 15.7827 | 0.7688 | 0.7688 | 91 | 8.8211 |
| P01 | J09 | 121 | 84 |  | 0.3368 | 0.7101 | 0.7101 | 78 | 0.2588 |
| P01 | J10 | 692 | 533 |  | 0.0640 | 0.1516 | 0.1516 | 461 | 0.0304 |
| P01 | J11 | 692 | 287 | 0.1279 |  |  | 0.1279 | 461 | 0.0790 |
| P01 | J12 | 623 | 53 | 0.0202 |  |  | 0.0202 | 445 | 0.0197 |
| P02 | J07 | 534 | 522 |  | 0.0066 | 0.2965 | 0.2965 | 392 | 0.0044 |
| P02 | J08 | 130 | 124 |  | 15.0835 | 0.7799 | 0.7799 | 94 | 10.5330 |
| P02 | J09 | 144 | 115 |  | 0.3949 | 0.8244 | 0.8244 | 98 | 0.2168 |
| P02 | J10 | 616 | 560 |  | 0.1424 | 0.2431 | 0.2431 | 421 | 0.0929 |
| P03 | J01 | 105 | 8 | 0.0413 |  |  | 0.0413 | 77 | 0.0000 |
| P03 | J02 | 105 | 5 | 0.0226 |  |  | 0.0226 | 77 | 0.0000 |
| P03 | J03 | 105 | 11 | 0.0522 |  |  | 0.0522 | 77 | 0.0000 |
| P03 | J09 | 18 | 12 | 0.4592 |  |  | 0.4592 | 14 | 0.0000 |
| P03 | J10 | 105 | 27 |  | 0.1186 | 0.1452 | 0.1452 | 77 | 0.0102 |
| P03 | J11 | 105 | 24 | 0.0684 |  |  | 0.0684 | 77 | 0.0068 |
| P04 | J01 | 108 | 9 | 0.0398 |  |  | 0.0398 | 79 | 0.0066 |
| P04 | J02 | 108 | 4 | 0.0128 |  |  | 0.0128 | 79 | 0.0000 |
| P04 | J03 | 108 | 16 | 0.0691 |  |  | 0.0691 | 79 | 0.0000 |
| P04 | J09 | 19 | 13 | 0.4646 |  |  | 0.4646 | 15 | 0.0348 |
| P04 | J10 | 108 | 28 |  | 0.1317 | 0.2117 | 0.2117 | 79 | 0.0044 |
| P04 | J11 | 108 | 29 | 0.0726 |  |  | 0.0726 | 79 | 0.0066 |
| P05 | J01 | 108 | 9 | 0.0456 |  |  | 0.0456 | 79 | 0.0066 |
| P05 | J02 | 108 | 4 | 0.0141 |  |  | 0.0141 | 79 | 0.0000 |
| P05 | J03 | 108 | 13 | 0.0579 |  |  | 0.0579 | 79 | 0.0000 |
| P05 | J09 | 18 | 13 | 0.4870 |  |  | 0.4870 | 14 | 0.0373 |
| P05 | J10 | 108 | 28 |  | 0.1343 | 0.1981 | 0.1981 | 79 | 0.0061 |
| P05 | J11 | 108 | 31 | 0.0792 |  |  | 0.0792 | 79 | 0.0066 |
| P06 | J01 | 114 | 16 | 0.0563 |  |  | 0.0563 | 84 | 0.0000 |
| P06 | J02 | 114 | 23 | 0.1022 |  |  | 0.1022 | 84 | 0.0031 |
| P06 | J03 | 114 | 45 | 0.2066 |  |  | 0.2066 | 84 | 0.0095 |
| P06 | J09 | 69 | 44 | 0.3434 |  |  | 0.3434 | 49 | 0.0053 |
| P06 | J10 | 114 | 91 |  | 0.0178 | 0.0228 | 0.0228 | 84 | 0.0007 |
| P06 | J11 | 114 | 28 | 0.0900 |  |  | 0.0900 | 84 | 0.0095 |
| P07 | J07 | 582 | 575 |  | 0.0050 | 0.2918 | 0.2918 | 392 | 0.0036 |
| P07 | J08 | 478 | 447 |  | 15.7886 | 0.8001 | 0.8001 | 328 | 9.9757 |
| P07 | J09 | 516 | 476 |  | 0.3591 | 0.9659 | 0.9659 | 331 | 0.2836 |
| P07 | J10 | 650 | 623 |  | 0.1076 | 0.2190 | 0.2190 | 407 | 0.0690 |
| P08 | J07 | 540 | 530 |  | 0.0066 | 0.3507 | 0.3507 | 395 | 0.0039 |
| P08 | J08 | 129 | 120 |  | 15.9456 | 0.8215 | 0.8215 | 92 | 9.7642 |
| P08 | J09 | 142 | 114 |  | 0.3910 | 0.8087 | 0.8087 | 91 | 0.2906 |
| P08 | J10 | 625 | 569 |  | 0.1519 | 0.2654 | 0.2654 | 425 | 0.0805 |
| P09 | J07 | 174 | 174 |  | 0.0070 | 0.3185 | 0.3185 | 150 | 0.0041 |
| P09 | J08 | 37 | 31 |  | 9.6062 | 0.6209 | 0.6209 | 29 | 5.0525 |
| P09 | J09 | 54 | 39 |  | 0.3080 | 0.6418 | 0.6418 | 37 | 0.1393 |
| P09 | J10 | 307 | 233 |  | 0.1236 | 0.1581 | 0.1581 | 229 | 0.0387 |
| P10 | J01 | 115 | 30 | 0.1421 |  |  | 0.1421 | 84 | 0.0000 |
| P10 | J02 | 115 | 17 | 0.0781 |  |  | 0.0781 | 84 | 0.0000 |
| P10 | J03 | 115 | 44 | 0.1803 |  |  | 0.1803 | 84 | 0.0031 |
| P10 | J09 | 77 | 51 | 0.3609 |  |  | 0.3609 | 55 | 0.0047 |
| P10 | J10 | 115 | 92 |  | 0.0206 | 0.0352 | 0.0352 | 84 | 0.0018 |
| P10 | J11 | 115 | 42 | 0.1587 |  |  | 0.1587 | 84 | 0.0031 |

Ordinary marginal-summary sensitivity under temporal destruction (per modality; full-followup permutations):

| Modality | Eligible >=2fu | Baseline changed | Latest changed | Change changed | Slope changed | Min/max/median changed |
|---|---:|---:|---:|---:|---:|---:|
| M01 | 723 | 0.000 | 0.187 | 0.180 | 0.187 | 0.000 |
| M02 | 733 | 0.000 | 0.761 | 0.737 | 0.761 | 0.000 |
| M03 | 642 | 0.000 | 0.980 | 0.893 | 0.980 | 0.000 |
| M04 | 644 | 0.000 | 0.966 | 0.873 | 0.966 | 0.000 |
| M05 | 644 | 0.000 | 0.930 | 0.840 | 0.930 | 0.000 |
| M06 | 644 | 0.000 | 0.969 | 0.876 | 0.969 | 0.000 |
| M07 | 309 | 0.000 | 0.997 | 0.741 | 0.997 | 0.000 |
| M08 | 100 | 0.000 | 0.740 | 0.030 | 0.740 | 0.000 |
| M09 | 106 | 0.000 | 0.943 | 0.038 | 0.943 | 0.000 |
| M10 | 106 | 0.000 | 0.943 | 0.038 | 0.943 | 0.000 |
| M11 | 98 | 0.000 | 0.959 | 0.031 | 0.959 | 0.000 |
| M12 | 98 | 0.000 | 0.908 | 0.031 | 0.908 | 0.000 |

## Documentation dependence

Availability variables are diagnostic only and are never authorized predictors. Classification thresholds were predeclared: availability cross-fitted R2 >= 0.50 -> B; < 0.25 with temporal destruction sensitivity >= 0.05 -> A; otherwise C.

| Pair | Concept | Availability R2 | Max |Spearman| availability feature | Documentation class | Worst accepted-schedule retention | Tolerance 7 nontrivial / tol 14 nontrivial |
|---|---|---:|---|---|---:|---|
| P01 | J01 | -0.027 | latest_day_B (0.044) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.412 | 51 / 51 |
| P01 | J02 | -0.027 | history_length_A (0.045) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.414 | 29 / 30 |
| P01 | J03 | -0.030 | baseline_available_B (0.106) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.438 | 64 / 65 |
| P01 | J04 |  | n_obs_A (0.000) | NOT_EVALUATED_INSUFFICIENT_NONMISSING |  | 0 / 0 |
| P01 | J05 | -0.019 | n_obs_A (0.068) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 3 / 3 |
| P01 | J06 | -0.021 | latest_day_A (0.036) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 6 / 6 |
| P01 | J07 | -0.044 | history_length_B (0.052) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 505 / 506 |
| P01 | J08 | -0.011 | latest_day_A (0.221) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 72 / 74 |
| P01 | J09 | -0.262 | earliest_day_B (0.154) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.476 | 124 / 125 |
| P01 | J10 | 0.040 | n_obs_B (0.061) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.662 | 585 / 589 |
| P01 | J11 | 0.071 | n_matched_states (0.279) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.466 | 414 / 416 |
| P01 | J12 | -0.002 | n_matched_states (0.104) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 7 / 7 |
| P02 | J07 | -0.060 | history_length_B (0.117) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 523 / 527 |
| P02 | J08 | 0.050 | n_obs_B (0.282) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 86 / 87 |
| P02 | J09 | -0.066 | baseline_available_B (0.182) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.476 | 147 / 148 |
| P02 | J10 | 0.011 | n_matched_states (0.090) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.629 | 622 / 623 |
| P03 | J01 | -0.032 | latest_day_A (0.218) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 7 / 9 |
| P03 | J02 | -0.076 | history_length_B (0.166) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 4 / 9 |
| P03 | J03 | -0.042 | n_post_matched_states (0.120) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 7 / 13 |
| P03 | J10 | -0.047 | earliest_day_B (0.337) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 87 / 164 |
| P03 | J11 | -0.068 | latest_day_B (0.201) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 23 / 52 |
| P04 | J01 | -0.175 | latest_day_A (0.157) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 7 / 14 |
| P04 | J02 | -0.054 | history_length_B (0.146) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 4 / 10 |
| P04 | J03 | -0.091 | latest_day_A (0.099) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 8 / 11 |
| P04 | J10 | -0.015 | n_post_matched_states (0.184) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 105 / 199 |
| P04 | J11 | -0.057 | n_obs_B (0.112) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 38 / 80 |
| P05 | J01 | -0.127 | latest_day_A (0.182) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 8 / 13 |
| P05 | J02 | -0.039 | history_length_B (0.104) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 3 / 10 |
| P05 | J03 | -0.008 | n_post_matched_states (0.120) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 7 / 12 |
| P05 | J10 | -0.023 | n_post_matched_states (0.223) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 104 / 199 |
| P05 | J11 | -0.100 | n_obs_B (0.101) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 41 / 93 |
| P06 | J01 | -0.214 | history_length_A (0.129) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 13 / 28 |
| P06 | J02 | -0.165 | earliest_day_B (0.149) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 24 / 39 |
| P06 | J03 | -0.041 | n_obs_B (0.103) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 33 / 58 |
| P06 | J09 | -0.463 | n_obs_B (0.114) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 70 / 125 |
| P06 | J10 | -0.136 | earliest_day_B (0.272) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 109 / 196 |
| P06 | J11 | -0.135 | latest_day_B (0.147) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 17 / 33 |
| P07 | J07 | -0.033 | history_length_B (0.073) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 574 / 578 |
| P07 | J08 | 0.022 | latest_day_B (0.199) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 327 / 328 |
| P07 | J09 | -0.026 | latest_day_A (0.093) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.623 | 539 / 542 |
| P07 | J10 | -0.009 | baseline_available_B (0.048) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.697 | 677 / 678 |
| P08 | J07 | -0.051 | latest_day_B (0.081) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 517 / 519 |
| P08 | J08 | -0.030 | n_obs_B (0.270) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 82 / 81 |
| P08 | J09 | -0.289 | history_length_B (0.217) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.476 | 145 / 146 |
| P08 | J10 | -0.018 | baseline_available_A (0.068) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.619 | 624 / 625 |
| P09 | J07 | -0.088 | history_length_B (0.102) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 174 / 196 |
| P09 | J08 | -0.360 | n_matched_states (0.471) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 24 / 29 |
| P09 | J09 | -0.186 | n_matched_states (0.219) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.130 | 54 / 60 |
| P09 | J10 | -0.052 | history_length_B (0.163) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.122 | 311 / 329 |
| P10 | J01 | -0.078 | n_post_matched_states (0.110) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 25 / 52 |
| P10 | J02 | -0.001 | earliest_day_A (0.178) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 15 / 31 |
| P10 | J03 | -0.137 | n_post_matched_states (0.153) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 37 / 67 |
| P10 | J09 | -0.375 | n_post_matched_states (0.188) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 77 / 150 |
| P10 | J10 | -0.023 | latest_day_A (0.243) | C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY | 0.000 | 114 / 212 |
| P10 | J11 | -0.119 | latest_day_B (0.173) | A_GENUINE_VALUE_DEPENDENT_TRAJECTORY | 0.000 | 29 / 43 |

Measurement-support strata for recommended pair-concepts (mean / nontrivial fraction by matched-state stratum):

| Pair | Concept | Matched-states stratum 0-1 n / mean / nontriv | 2 n / mean / nontriv | 3+ n / mean / nontriv |
|---|---|---|---|---|
| P07 | J09 | 0 | 67 / 0.567 / 67 | 472 / 0.517 / 472 |
| P07 | J10 | 0 | 103 / 0.776 / 97 | 583 / 0.690 / 580 |
| P01 | J11 | 0 | 93 / 0.237 / 22 | 623 / 0.629 / 392 |
| P01 | J03 | 0 | 93 / 0.097 / 9 | 623 / 0.088 / 55 |
| P01 | J01 | 0 | 93 / 0.086 / 8 | 623 / 0.069 / 43 |

Accepted schedule-stress and latest-followup-removal retention for recommended pair-concepts:

| Pair | Concept | SCHED_28D_CADENCE | SCHED_56D_CADENCE | SCHED_EARLY_FOLLOWUP_RETAINED | SCHED_LATE_FOLLOWUP_RETAINED | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | SCHED_MISSING_LATE_FOLLOWUP | SCHED_COMPLETE_QOL_DROPOUT | REMOVE_LATEST_FOLLOWUP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P07 | J09 | 0.935 | 0.881 | 0.670 | 0.623 | 0.685 | 0.868 | 1.000 | 0.788 |
| P07 | J10 | 0.965 | 0.935 | 0.821 | 0.697 | 0.795 | 0.936 | 1.000 | 0.851 |
| P01 | J11 | 0.867 | 0.761 | 0.560 | 0.466 | 0.471 | 0.841 | 1.000 | 0.783 |
| P01 | J03 | 0.859 | 0.625 | 0.438 | 0.500 | 0.562 | 0.844 | 1.000 | 0.703 |
| P01 | J01 | 0.784 | 0.706 | 0.510 | 0.431 | 0.412 | 0.804 | 1.000 | 0.667 |

Tolerance sensitivity for recommended pair-concepts (nontrivial count / nonmissing):

| Pair | Concept | tol 0 | tol 3 | tol 7 | tol 14 |
|---|---|---:|---:|---:|---:|
| P07 | J09 | 539 / 539 | 539 / 539 | 539 / 539 | 542 / 542 |
| P07 | J10 | 677 / 686 | 677 / 686 | 677 / 686 | 678 / 687 |
| P01 | J11 | 409 / 710 | 410 / 712 | 414 / 716 | 416 / 722 |
| P01 | J03 | 63 / 710 | 64 / 712 | 64 / 716 | 65 / 722 |
| P01 | J01 | 48 / 710 | 50 / 712 | 51 / 716 | 51 / 722 |

## Ranked shortlist

Ranking is strictly outcome-free using the predeclared eight-criterion rubric. Passing computational feasibility thresholds does not imply prognostic value.

| Rank | Pair | Concept | Composite score | Coverage | Informative | Novelty | Independence | Temporal sync | Schedule robustness | Interpretability | Simplicity | Gates passed |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | P07 | J09 | 94.22 | 1.000 | 1.000 | 1.000 | 1.000 | 0.966 | 0.623 | 0.800 | 0.900 | True |
| 2 | P02 | J09 | 90.63 | 1.000 | 1.000 | 1.000 | 1.000 | 0.824 | 0.476 | 0.800 | 0.900 | True |
| 3 | P08 | J09 | 90.39 | 1.000 | 1.000 | 1.000 | 1.000 | 0.809 | 0.476 | 0.800 | 0.900 | True |
| 4 | P01 | J09 | 88.71 | 1.000 | 1.000 | 1.000 | 1.000 | 0.710 | 0.476 | 0.760 | 0.900 | True |
| 5 | P09 | J09 | 84.42 | 1.000 | 1.000 | 1.000 | 1.000 | 0.642 | 0.130 | 0.800 | 0.900 | False |
| 6 | P08 | J08 | 84.32 | 1.000 | 1.000 | 1.000 | 1.000 | 0.821 | 0.000 | 0.800 | 0.600 | False |
| 7 | P07 | J08 | 84.00 | 1.000 | 1.000 | 1.000 | 1.000 | 0.800 | 0.000 | 0.800 | 0.600 | False |
| 8 | P02 | J08 | 83.70 | 1.000 | 1.000 | 1.000 | 1.000 | 0.780 | 0.000 | 0.800 | 0.600 | False |
| 9 | P01 | J08 | 83.33 | 1.000 | 1.000 | 1.000 | 1.000 | 0.769 | 0.000 | 0.760 | 0.600 | False |
| 10 | P07 | J10 | 82.26 | 1.000 | 1.000 | 1.000 | 1.000 | 0.219 | 0.697 | 0.600 | 0.800 | True |
| 11 | P02 | J10 | 80.90 | 1.000 | 1.000 | 1.000 | 0.948 | 0.243 | 0.629 | 0.600 | 0.800 | True |
| 12 | P01 | J11 | 80.36 | 1.000 | 1.000 | 1.000 | 1.000 | 0.128 | 0.466 | 0.855 | 0.900 | True |
| 13 | P01 | J03 | 78.48 | 1.000 | 1.000 | 1.000 | 0.936 | 0.075 | 0.438 | 0.855 | 1.000 | True |
| 14 | P08 | J10 | 78.26 | 1.000 | 1.000 | 1.000 | 0.805 | 0.265 | 0.619 | 0.600 | 0.800 | True |
| 15 | P08 | J07 | 77.26 | 1.000 | 1.000 | 1.000 | 1.000 | 0.351 | 0.000 | 0.800 | 0.600 | False |
| 16 | P09 | J07 | 76.78 | 1.000 | 1.000 | 1.000 | 1.000 | 0.318 | 0.000 | 0.800 | 0.600 | False |
| 17 | P02 | J07 | 76.45 | 1.000 | 1.000 | 1.000 | 1.000 | 0.297 | 0.000 | 0.800 | 0.600 | False |
| 18 | P01 | J07 | 76.39 | 1.000 | 1.000 | 1.000 | 1.000 | 0.306 | 0.000 | 0.760 | 0.600 | False |
| 19 | P07 | J07 | 76.38 | 1.000 | 1.000 | 1.000 | 1.000 | 0.292 | 0.000 | 0.800 | 0.600 | False |
| 20 | P01 | J01 | 75.99 | 1.000 | 1.000 | 1.000 | 0.814 | 0.056 | 0.412 | 0.950 | 1.000 | True |
| 21 | P09 | J10 | 74.92 | 1.000 | 1.000 | 1.000 | 0.966 | 0.158 | 0.122 | 0.600 | 0.800 | False |
| 22 | P01 | J10 | 70.50 | 1.000 | 1.000 | 1.000 | 0.488 | 0.152 | 0.662 | 0.570 | 0.800 | True |

**Recommended concepts for potential M33B:** J09, J10, J11, J03, J01

### P07 J09 — Concordance of signed interval changes
- Exact definition: among consecutive intervals with both raw signed changes nonzero, fraction with same sign; missing if none; range [0,1]
- Inputs: VS.csv: VSTESTDAY, WEIGHT; VS.csv: VSTESTDAY, HRTRATE
- Temporal matching: One-to-one deterministic matching separately in baseline (day<=0) and post-baseline (0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched.
- Required observations: >= 200 development patients with matched baseline and follow-up under 7-day tolerance; >= 50 nontrivial patients
- Missing-data behavior: Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, backward-fill, interpolation or fabrication; pairwise complete observations only.
- Actual support: {"eligible_patient_count": 686, "iqr": 0.8, "mean": 0.5229437229437229, "median": 0.5, "nonmissing_count": 539, "nontrivial_count": 539, "support_rule_passed": true}
- Closest existing feature: Signs of K06 per-modality change columns (no interval concordance summary)
- Material difference: Requires temporally aligned cross-modal observation states and interval sequence/order; K06/M31B store only independent per-modality summary columns or products of summaries.
- Primary failure risk: Signed concordance can be dominated by one-interval patients and availability patterns.
- Proposed matched control: Weight x heart rate: In a future survival test compare the temporal concept against (a) the same concept computed after deterministic within-patient follow-up value permutation for one modality, (b) matched baseline/latest/change summary features from the same two modalities, and (c) availability-only count/day features.

### P07 J10 — Cross-modal change magnitude
- Exact definition: mean over consecutive matched intervals of sqrt((delta_A/scale_A)^2 + (delta_B/scale_B)^2), where scale is the development-cohort population SD of resolved patient-day values for each modality; unitless
- Inputs: VS.csv: VSTESTDAY, WEIGHT; VS.csv: VSTESTDAY, HRTRATE
- Temporal matching: One-to-one deterministic matching separately in baseline (day<=0) and post-baseline (0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched.
- Required observations: >= 200 development patients with matched baseline and follow-up under 7-day tolerance; >= 50 nontrivial patients
- Missing-data behavior: Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, backward-fill, interpolation or fabrication; pairwise complete observations only.
- Actual support: {"eligible_patient_count": 686, "iqr": 0.4697488461359344, "mean": 0.7032848033953937, "median": 0.6118534236025547, "nonmissing_count": 686, "nontrivial_count": 677, "support_rule_passed": true}
- Closest existing feature: K06 per-modality change/rel_change_pct columns (no matched cross-modal magnitude)
- Material difference: Requires temporally aligned cross-modal observation states and interval sequence/order; K06/M31B store only independent per-modality summary columns or products of summaries.
- Primary failure risk: Standardized magnitude depends on development-cohort scales and matched interval count.
- Proposed matched control: Weight x heart rate: In a future survival test compare the temporal concept against (a) the same concept computed after deterministic within-patient follow-up value permutation for one modality, (b) matched baseline/latest/change summary features from the same two modalities, and (c) availability-only count/day features.

### P01 J11 — Deterioration in one modality with stability in the other
- Exact definition: patient=1 iff at least one interval has oriented change >0 in one modality and absolute oriented change <= measurement deadband in the other modality (either orientation)
- Inputs: ECOG.csv: ECOGDAY, ECOG; VS.csv: VSTESTDAY, WEIGHT
- Temporal matching: One-to-one deterministic matching separately in baseline (day<=0) and post-baseline (0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched.
- Required observations: >= 200 development patients with matched baseline and follow-up under 7-day tolerance; >= 50 nontrivial patients
- Missing-data behavior: Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, backward-fill, interpolation or fabrication; pairwise complete observations only.
- Actual support: {"eligible_patient_count": 716, "iqr": 1.0, "mean": 0.5782122905027933, "median": 1.0, "nonmissing_count": 716, "nontrivial_count": 414, "support_rule_passed": true}
- Closest existing feature: K06 ecog_worsened and per-modality stability/worst summaries (no joint stability definition)
- Material difference: Requires temporally aligned cross-modal observation states and interval sequence/order; K06/M31B store only independent per-modality summary columns or products of summaries.
- Primary failure risk: Stability threshold is exploratory measurement-resolution only; sensitive to missing intermediate visits.
- Proposed matched control: ECOG x weight: In a future survival test compare the temporal concept against (a) the same concept computed after deterministic within-patient follow-up value permutation for one modality, (b) matched baseline/latest/change summary features from the same two modalities, and (c) availability-only count/day features.

### P01 J03 — Opposing directional changes
- Exact definition: patient=1 iff at least one consecutive matched interval has oriented changes of opposite nonzero sign (one >0, other <0)
- Inputs: ECOG.csv: ECOGDAY, ECOG; VS.csv: VSTESTDAY, WEIGHT
- Temporal matching: One-to-one deterministic matching separately in baseline (day<=0) and post-baseline (0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched.
- Required observations: >= 200 development patients with matched baseline and follow-up under 7-day tolerance; >= 50 nontrivial patients
- Missing-data behavior: Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, backward-fill, interpolation or fabrication; pairwise complete observations only.
- Actual support: {"eligible_patient_count": 716, "iqr": 0.0, "mean": 0.0893854748603352, "median": 0.0, "nonmissing_count": 716, "nontrivial_count": 64, "support_rule_passed": true}
- Closest existing feature: K06 sign of independent ecog_change/vs_weight_change/qs1_*_change columns (no discordance feature)
- Material difference: Requires temporally aligned cross-modal observation states and interval sequence/order; K06/M31B store only independent per-modality summary columns or products of summaries.
- Primary failure risk: Opposing signs can be measurement noise without a clinically meaningful threshold.
- Proposed matched control: ECOG x weight: In a future survival test compare the temporal concept against (a) the same concept computed after deterministic within-patient follow-up value permutation for one modality, (b) matched baseline/latest/change summary features from the same two modalities, and (c) availability-only count/day features.

### P01 J01 — Simultaneous directional deterioration
- Exact definition: patient=1 iff at least one consecutive matched interval has oriented change > 0 in both modalities (strict sign; measurement deadband sensitivity reported separately)
- Inputs: ECOG.csv: ECOGDAY, ECOG; VS.csv: VSTESTDAY, WEIGHT
- Temporal matching: One-to-one deterministic matching separately in baseline (day<=0) and post-baseline (0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched.
- Required observations: >= 200 development patients with matched baseline and follow-up under 7-day tolerance; >= 50 nontrivial patients
- Missing-data behavior: Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, backward-fill, interpolation or fabrication; pairwise complete observations only.
- Actual support: {"eligible_patient_count": 716, "iqr": 0.0, "mean": 0.0712290502793296, "median": 0.0, "nonmissing_count": 716, "nontrivial_count": 51, "support_rule_passed": true}
- Closest existing feature: K06 ecog_improved/ecog_worsened plus per-modality vs_weight_change or qs1_*_change (independent endpoint changes)
- Material difference: Requires temporally aligned cross-modal observation states and interval sequence/order; K06/M31B store only independent per-modality summary columns or products of summaries.
- Primary failure risk: May largely reflect baseline severity or observation frequency rather than synchronized progression biology.
- Proposed matched control: ECOG x weight: In a future survival test compare the temporal concept against (a) the same concept computed after deterministic within-patient follow-up value permutation for one modality, (b) matched baseline/latest/change summary features from the same two modalities, and (c) availability-only count/day features.

## Explicit recommendation

Under the predeclared outcome-free feasibility and ranking gates, 5 concept/pair candidates merit consideration for a future separately authorized survival experiment. No survival model was fit and no performance claim is made.

## Limitations and protections

- Registry development data only; no trial outcomes exist locally; no prognostic performance was estimated. Temporal synchronization representation information is not demonstrated survival benefit. - Repeated measurements are sparse/irregular; temporal destruction is feasible only for patients with repeated follow-up observations. - Availability/documentation proxies can explain part of every joint metric; acquisition proxies were diagnostic only. For several discrete-pair shortlisted concepts, nonmissing counts are much smaller than matched-person coverage (for example P01 J09 124/664 baseline matched + follow-up), so availability governs computability even where availability R2 among nonmissing patients is near zero; this cannot be fully separated from documentation intensity. - No confirmation/hidden-test access, no PROGRESS/PROGRESSDAY loading, no external data, no GPU/model training, no notebook or submission. - Committed artifacts are aggregate-only; patient-level intermediate values are never written.

## Runtime and verification metadata

- CPU-only wall time: 36.038 s (budget 1200 s); peak RSS: 224868 KiB; max CPU threads configured: 4.
- Membership verification: {"development_membership_ids_present": true, "development_membership_missing_count": 0, "membership_sha256": "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122", "outcome_columns_loaded": false, "training_main_id_column_loaded": true, "training_main_unique_ids": 1146}

