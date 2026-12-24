# M9.4A — Independent Confirmation Protocol and Candidate Lock

**Status:** COMPLETE locally — awaiting Architect review and separate Owner authorization for M9.4B confirmation execution.  
**Starting checkpoint:** `49f6bd1803a7195dd2b1582f7f1d4869ca697c56`  
**Protocol configuration:** `configs/m9_4_confirmation_protocol.json` SHA-256 `3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6`  
**Date:** 2026-12-24  
**Deployment effect:** none — K03 remains default champion; no confirmation scoring, promotion, additional model search, full-data refit, notebook, GPU execution or submission.

## 1. Scope and access status

- Development-set model search formally closed; negative screening decisions from M9.1, M9.2 and M9.3 preserved; no prior candidate automatically promoted.
- Locked confirmation panel contains exactly two models: `CTRL_K03` (unchanged accepted K03 architecture) and `CHALLENGER_M9_1_W10` (`0.90 × K03 + 0.10 × T730`, T730 = accepted TabICLv2 RMST730 compact E8). No M9.3 CatBoost/RSF/ExtraTrees ensembles, M9.2 bagged models, RMST1095, alternative weights or other candidates are authorized.
- `PREPARE` stage executed in M9.4A on development-only data and synthetic verification fixtures. Confirmation features were not used for fitting/preprocessing/normalization; confirmation outcomes were not used for scoring; no confirmation performance estimate was generated.
- `EXECUTE_CONFIRMATION` is **not authorized** in M9.4A and requires separate explicit Owner authorization referencing the locked protocol hash; prediction artifacts must be frozen/checksummed before confirmation targets are opened, followed by an immutable evaluation receipt.

## 2. Frozen partition and accepted reference verification

- M3 config SHA-256 `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; M3 fold manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; M3 confirmation summary SHA-256 `1fa600950721cacdd8ffb984a3f4efaa7ad971f8ced84ccc76def36486da6af7` verified unchanged.
- Development partition: **974 patients**, **515 events / 459 censored**, membership SHA-256 `f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122`.
- Confirmation partition: **172 patients**, **91 events / 81 censored**, seed `2030`, fingerprint `d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e`; partitions disjoint and complete; fallback applied `false`.
- Confirmation membership reconstruction used the accepted M3 allocation only for identity/fingerprint and aggregate count verification; no confirmation outcome/feature array was retained in model-fitting context. Frozen partition and M3 config were not modified.
- Protected hashes: 38 accepted artifact hashes and 19 raw CSV hashes verified unchanged; no `submission.csv`.
- Exact K03 development reference reconstruction from accepted reports: clean primary `0.649927529242`, worst frozen `0.642222758886` (`S05d_longitudinal_absent`), mean frozen `0.647185483631`; max fold diff fixed CV vs M9.3 `0.000e+00`. Complete-development K03 production fit model/reference fingerprints reproduced accepted K03 fixed-CV production-fit evidence exactly for all three components.

## 3. Locked candidate definitions and hashes

- **CTRL_K03:** equal-weight ECDF-normalized average of `REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN`; config `configs/k03_calibration.json` SHA-256 `70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4`; candidate lock SHA-256 `10977e1550ba6d847b4660cde92b08992709b6fb73036a4eedc952a618eac452`.
  - component model fingerprints: A `082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6`, B `1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7`, C `da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763`.
- **CHALLENGER_M9_1_W10:** `0.90 × K03 + 0.10 × T730`; candidate lock SHA-256 `75b8494530563271d52240e3912ef144cabd29c073233a8d2e9e9aa08f25420f`; T730 component lock SHA-256 `a4611e98fa92e2e0bb637b7bf782a069a6778d39239f93396f65c9b45003d5e4`.
  - T730 accepted candidate `TABICL_V2_PSEUDO_RMST730_COMPACT`, compact E8 config, checkpoint SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`, RMST730 pseudo targets (no clipping), risk `neg_predicted_pseudo_rmst`.
- Challenge selection rationale: M9.1 fixed W10 was selected for independent confirmation because of development-fold consistency and lower operational complexity, not because it passed original M9.1 screening thresholds.
- **Panel lock SHA-256:** `71548ff542889bb72dc692201d0784b067b0da0f41cf5d4b09615a1f03fb8557`.

## 4. Development-only fitting and reference normalization protocol

- During M9.4B, K03 components are fitted once on the complete frozen 974-patient development partition with all accepted model/preprocessing configs and per-component training-reference ECDFs; no outer-fold model averaging; no confirmation patient or outcome enters fitting/preprocessing/normalization.
- TabICLv2 RMST730 uses the complete 974-patient development context with accepted preprocessing and exact unclipped Kaplan-Meier jackknife RMST730 pseudo targets from development outcomes only. Its risk is ECDF-normalized using the frozen cross-fitted development reference before fixed 90/10 aggregation; combined challenger scores are not re-normalized.
- **New development-only reference split:** seed `2031`, `3` folds, accepted M3 `event_status_x_time_strata` definitions, within-stratum SHA-256 rank round-robin (`{reference_seed}:reference:{USUBJID}`), fallback `event_status_only` (applied `false`). M3 validation config unchanged.
- Reference split fingerprints: overall `4dea4a9b5d3fa7d876e342e97853801738806b63daf08be39703851271e77d90`; folds: `f0=8e7503564205ab65175c29695e46f5ce1a19bf95675417f237a05c958df91a94`, `f1=bbe24bb7e4ae328477a085c9142a5234e809184e58935a022bef296e607ee88f`, `f2=e1baaa829f4fb48ccde50496186cf3f1d14d7deec607a53f1e271177d3a9b0e3`.
- For each reference fold: preprocessing fitted on reference-training development patients only; pseudo targets/context from reference-training outcomes only; held-out reference patients predicted without own targets in context. Coverage exactly one prediction per 974 development patients; all RMST730 support checks passed and pseudo observations unclipped; self-target exposure prohibited.
- Frozen ECDF reference: size `974`, score array SHA-256 `37a0370294f0a3dac302a1862a1fb25c70556fec1a18654a0db68d00ee106531`, unique values `973`, exact tie fraction `0.001027`; reference distribution quantiles `{"q00": -705.3570556640625, "q01": -686.7774639892579, "q05": -661.3861389160156, "q100": -265.9308776855469, "q25": -622.5443420410156, "q50": -584.7650756835938, "q75": -522.490478515625, "q95": -410.80851287841807, "q99": -360.2191766357424}`. Private patient-level reference scores remain only under ignored `artifacts/m9_4/`.
- Confirmation prediction distributions are never used to calibrate or normalize scores; the reference is frozen in PREPARE before any confirmation inference.

## 5. Predeclared M9.4B confirmation evaluation protocol (NOT EXECUTED)

- **Primary endpoint:** official registry Harrell concordance index `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` on the complete 172-patient confirmation partition; higher prediction = higher risk of earlier progression; single independent holdout, no repeated CV aggregation.
- **Secondary endpoints:** paired C-index delta (challenger minus K03); paired patient-level stratified bootstrap 95% CI (B=2000, seed=3201, common patient resampling weights across panel models, accepted M3 event-status × time strata); comparable-pair counts; recovered/lost/net equivalent concordant pairs; prediction rank agreement; all 13 frozen robustness and 7 schedule-stress scenario performances.
- Bootstrap intervals are conditional on frozen fitted predictions, do not include refitting/selection uncertainty, are not posterior probabilities, and no statistical significance is claimed when the interval includes zero. Confirmation registry performance is not clinical-trial performance or the official combined score.
- Subgroups follow accepted M3 S06 adequacy floors (n≥100, events≥30, censored≥30, positive comparable pairs); inadequate/sparse groups are descriptive only and never promotion criteria.
- **Predeclared prospective recommendation criteria (unchanged M9.1/M9.2 thresholds preservation):** recommend challenger for Architect review only if confirmation clean delta vs K03 ≥ `+0.003`, worst and mean frozen robustness deltas ≥ `-0.002`, and no material contradictory schedule pattern (mean schedule delta ≥ `-0.002` and worst schedule delta ≥ `-0.003`). Otherwise recommend retaining K03. No automatic promotion; inconclusive or zero-spanning CI results reported explicitly. These criteria do not revise development-set decisions.

## 6. Irreversible-access safeguards and exact later command

- `EXECUTE_CONFIRMATION` requires env `M9_4_CONFIRMATION_AUTHORIZED=1`, non-empty `M9_4_AUTHORIZATION_REFERENCE`, and `M9_4_LOCKED_PROTOCOL_SHA256` equal to the locked protocol SHA-256 `3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6`. It must verify protocol hash, fit development-only, generate and persist clean + all 20 stress confirmation predictions, freeze/checksum all prediction artifacts before opening confirmation targets, score in one predeclared batch, write access marker immediately after opening targets, and write an immutable evaluation receipt. Subsequent exact reproduction verification only; no modified candidate or repeated tuning on confirmation outcomes.
- Exact later command (owner authorization required before running):

```bash
M9_4_CONFIRMATION_AUTHORIZED=1 \
M9_4_AUTHORIZATION_REFERENCE="<OWNER_AUTHORIZATION_REFERENCE>" \
M9_4_LOCKED_PROTOCOL_SHA256=3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6 \
.venv/bin/python scripts/run_m9_4_execute_confirmation.py \
  --protocol configs/m9_4_confirmation_protocol.json \
  --expected-protocol-sha256 3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6
```

## 7. Readiness, tests, privacy and stop condition

- Readiness status **PASS**: partition identity, protected hashes, K03 accepted reference reconstruction, K03 production-fit reproduction, reference split coverage/fingerprints, complete-development cross-fitted reference normalization, model/aggregation contract and access gates verified. Synthetic and development-only tests cover config mutation rejection, K03 exact reconstruction, fixed challenger arithmetic, feature-loader outcome-column exclusion, single-fitted-state stress reuse, normalization coverage/self-target exclusion, protocol integrity, authorization gate rejection, prediction-before-scoring ordering, patient ID alignment, official metric direction/ties, deterministic bootstrap, receipt protection and aggregate privacy.
- No confirmation performance metric was computed in M9.4A; `confirmation_partition_accessed` for modeling/scoring is `false`; no full 1,146-patient refit; no Kaggle notebook, GPU execution, submission or deployment promotion. Future full-data refitting requires a separately authorized milestone.
- Patient-level reference scores and any future confirmation prediction artifacts remain only in ignored `artifacts/m9_4/`; committed reports contain aggregate data only and no patient IDs.

## 8. Deliverables

- `configs/m9_4_confirmation_protocol.json`
- `reports/m9_4_candidate_lock.json`
- `reports/m9_4_reference_split_manifest.json`
- `reports/m9_4_confirmation_readiness.json`
- `reports/M9_4A_independent_confirmation_protocol.md`

**Stop condition:** M9.4A complete locally; await Owner authorization for M9.4B. No confirmation scoring performed.
