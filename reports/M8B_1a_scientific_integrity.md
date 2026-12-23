# M8B.1a — GPU Research Scientific Integrity and Execution Efficiency

Date: 2026-12-23
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual GPU execution**
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`
Locked config: `configs/m8b_gpu_research.json` SHA-256 `7c2c135b39026e081d18633f0d19171a565a09298510d3a43725f4ee3a198664`
K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference champion (local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public 0.70/rank 2068 supplementary only). No Kaggle execution, submission or M9 advancement was performed.

## 1. Root causes from Architect review of c17f86d and corrections

| Finding | Root cause in c17f86d | Implemented correction |
|---|---|---|
| Inner pseudo-targets leaked outer/inner validation outcomes | `_pseudo_targets_for_fold` built KM jackknife pseudo-observations on the whole outer-training cohort then sliced inner-train/inner-val rows | Partition-local construction: outer targets use complete outer-training outcomes only; inner-training targets use inner-training outcomes only; inner-validation targets use the independent add-one estimator from the frozen inner-training reference; same isolation in cross-fitted references and bagged fine-tuning |
| Adapters refit per query case | Mitra/TabICL adapters called upstream fit/predict per query case | TabICLv2 explicit initialize -> fit once -> predict all query cases -> release; Mitra upstream public API cannot persist fitted state across calls, so one official upstream call concatenates all query cases (same fitted state) then splits and releases; no simulated fitted-state reuse |
| Stage D stress/clean state ambiguity | Stage D refit model then used saved clean checkpoint predictions for invariant scenarios and refit predictions for others | Stage D performs one deterministic clean-pipeline refit per component per fold, verifies clean reproduction against accepted Stage C checkpoint within predeclared tolerance, and predicts clean + all 13 stress scenarios from that same fitted state; mismatch marks candidate failed/incomplete; checkpoint reuse vs deterministic refitting explicitly recorded |
| Mitra subprocess GPU memory misrepresentation risk | Parent-process torch CUDA peak stats were used as generic adapter telemetry | Mitra subprocess uses device-global free-memory polling via `torch.cuda.mem_get_info` with explicit limitations; parent-process peak stats are never presented as worker memory; in-process TabICL/native report torch allocated/reserved; loading/fit/inference/release timings reported where upstream exposes them |
| Preflight mixed query invariance with repeat stability | Query order/subset diffs were computed on a second refit call and labeled repeat | Query-order/batch-composition invariance is tested within one adapter call/fitted state across all five query cases; independent complete model-refit reproducibility is a separate second-call experiment with separate fields/checks |
| Campaign runtime assumed static estimates | Readiness/campaign plan used pre-execution heuristic ranges | Stage A preflight computes `estimate_campaign_resources_from_preflight` from actual measured wall/memory per representative model kind with measured lower anchor, conservative linear context/query extrapolation, per-stage component-fit counts and explicit limitations; static ranges marked provisional planning reference only |
| Kaggle data root spelling mismatch | M8B.1 used a legacy non-hyphenated competition data root instead of the exact default | Exact default enforced everywhere: `/kaggle/input/competitions/novartis-breastcancer`; legacy alias removed; local override `M8B_DATA_ROOT` preserved; dependency/input manifests, notebooks and docs agree |
| Missing stage gates | Stage B/C/D phase selector could run without gate enforcement | Stage B refuses without checksum-valid, config/split-matched, CUDA-certified PASS Stage A bundle covering applicable model kinds and verified checkpoint fingerprints; Stages C and D refuse unless explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE` are set after Stage B review; bundle schema records gate/authorization evidence |

## 2. Partition-local pseudo-target mathematics and assumptions

- **Outer-training targets (legitimate full-partition models only):** accepted Kaplan-Meier jackknife RMST pseudo-observation for each outer-training patient i, computed using complete outer-training outcomes only:
  `pseudo_outer_i = n_outer * RMST_outer(H) - (n_outer - 1) * RMST_outer_without_i(H)`.
- **Inner-training targets (fine-tune/bagged/cross-fitted training):** `build_candidate_pseudo_targets` called on the inner-training partition outcomes only; no inner-validation or outer-validation outcome enters `pseudo_inner_train`.
- **Inner-validation targets (independent add-one estimator using frozen inner-training reference):** for each inner-validation patient i,
  `pseudo_validation_i = (n_train + 1) * RMST(training ∪ {patient_i}; H) - n_train * RMST(training; H)`.
  The reference `RMST(training; H)` and training outcomes are frozen; patient i uses only their own validation time/event plus the frozen inner-training outcomes. Other validation patients never enter patient i's target. No clipping is applied. Horizon-support policy (min at-risk 50, min events 20) is checked on the frozen inner-training reference; failures raise loudly.
- **Assumptions/limitations:** marginal Kaplan-Meier assumes non-informative censoring and inner-training horizon support; add-one pseudo-observations can fall outside nominal `[0,H]` (early events/heavy censoring) and are never clipped; censored patients are never relabeled confirmed non-progressors; add-one targets are pseudo-observations for training loss/early stopping, not individual causal effects or confirmed survival times.
- **Cross-fitted training references:** each frozen inner fold fits only on its inner-training rows; inner-training pseudo targets use inner-training outcomes; any nested fine-tune validation targets use the add-one estimator from sub-training outcomes only; the queried inner-validation fold's outcomes never enter any training context/calibration/target construction. Bagged fine-tune inner-training labels use only inner-training pseudo targets; inner-validation pseudo targets are frozen-reference add-one targets; outer-validation outcomes are never accessed during fitting, pseudo construction, preprocessing, calibration or early stopping.
- **Adversarial leakage tests:** tests mutate inner-validation outcomes and assert inner-training and outer pseudo targets are bit-identical; mutate one inner-validation patient's outcome/time and assert every other validation patient's pseudo target is bit-identical; verify add-one brute-force formula equivalence, support-failure loud error, no clipping and cross-fitted context isolation.

## 3. Fit-once/predict-many adapter lifecycle and mock fit-count verification

- **TabICLv2:** official `TabICLRegressor` / `FinetunedTabICLRegressor` support explicit lifecycle: initialize/load checkpoint once -> fit/early-stop once -> predict every required query case from retained fitted object -> release + CUDA cache cleanup. Model loading, fit, inference (summed per query case) and release times are measured separately. Bag/seed combinations fit once each; fit count independent of query-case count.
- **Mitra-v2:** upstream public API (`mitra_finetune.run_view` / `MitraFinetune`) combines loading, fitting and prediction in one subprocess call and exposes no persistent fitted object for repeated predict calls. Rather than simulating reuse, M8B.1a uses one official upstream call per component with all required query cases concatenated into one query matrix (same fitted state for clean, robustness, permutation, subset and cross-fitted query cases), then splits row predictions back to cases and releases resources. This is documented in config/metadata/checkpoint fields; it is not presented as persistent fitted-state reuse. Upstream split loading/fit/inference timing is not exposed and is explicitly reported as null with limitations.
- **Mock backend tests:** fake Mitra/TabICL backends count initialize/fit/predict/release calls. Tests prove exact component fit counts are invariant to the number of query cases (1 vs 5 cases, ensemble components, seeds/bags) and that each fitted component is released after all query cases are predicted. Native multi-seed models and cross-fitted reference helpers follow the same fit-once-per-component/predict-all-queries pattern.
- **Unresolved upstream API limitation:** Mitra-v2 cannot expose fitted state across separate upstream calls without modifying upstream or relying on unsupported internals; M8B.1a preserves compliance by using the documented single-upstream-call multi-query alternative, not marking Mitra blocked because the alternative is scientifically valid and deterministic for row-splitting/clean+stress state.

## 4. Stage D scientific integrity and checkpoint/refit distinction

- Stage D requires complete Stage C clean checkpoints for predeclared shortlisted candidates; missing folds mark candidate `NOT_READY_FOR_ROBUSTNESS` without fitting.
- One deterministic refit per component per fold predicts clean + all 13 stress query cases from a single fitted state. Clean refit predictions are compared to accepted Stage C checkpoint predictions with predeclared tolerances: max absolute difference ≤ `1e-3` and rank Spearman ≥ `0.999`. Any mismatch marks the candidate `FAILED` with `failure_reason=clean_refit_reproduction_mismatch` and phase `PARTIAL`.
- Invariant scenarios (e.g. S01/S04/S03 no-op) use that same refit clean prediction vector, not saved Stage C checkpoint vectors; stressed scenarios use outputs from the same fitted model call. Reports explicitly record `stage_d_deterministic_refit_fitted_this_run_folds`, `stage_d_robustness_checkpoints_reused_on_resume_folds`, `accepted_clean_checkpoint_used_for_stress_predictions=false`, and per-fold clean refit verification metrics.
- Stage B/C clean runs reuse validated clean checkpoints on resume (cheap deterministic checkpoint reuse); Stage D on resume reuses validated robustness checkpoints containing the deterministic-refit verification metadata. The two mechanisms are clearly distinguished.

## 5. GPU resource measurement semantics

- `collect_gpu_environment()` reports actual GPU model, compute capability, total memory, free/available memory snapshot, CUDA/torch versions; BF16/FlashAttention are never assumed.
- In-process adapters (TabICLv2/native) report PyTorch `max_memory_allocated`/`max_memory_reserved` for the notebook process, plus model-loading/fit/inference/release timings (where upstream APIs expose them).
- Mitra-v2 runs in an upstream subprocess; parent-process torch peak statistics are **not** reported as worker GPU memory (`gpu_peak_allocated_bytes`/`gpu_peak_reserved_bytes` are null for this path). Instead a parent background thread polls device-global free memory via `torch.cuda.mem_get_info()` while the upstream subprocess runs and reports `gpu_peak_device_used_delta_bytes` with explicit limitations (device-global scope, sampling may miss short peaks, includes co-resident GPU activity).
- Report fields include total wall time, available loading/fit/inference/release durations (or explicit null + limitation for Mitra), memory telemetry status/method/scope/limitations, and per-query-case fit/predict lifecycle counts. Preflight exports measured-anchored campaign estimates; Owner must check Stage B first-fold measurements before scaling.

## 6. Kaggle environment and stage-gate contract

- Exact default competition data root: `/kaggle/input/competitions/novartis-breastcancer`; local override `M8B_DATA_ROOT` preserved; legacy alias removed everywhere.
- Internet disabled; dependencies configured only via Kaggle Install dependencies (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `torch==2.13.0`, `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`); no runtime install commands; no model downloads; only approved checksum-verified attached checkpoints; blocked models remain disabled.
- Stage A GPU preflight (`notebooks/research/m8b_gpu_preflight.ipynb`) is independent and exports `m8b_preflight_results.json` + `.sha256`.
- Stage B requires a successful applicable Stage A preflight bundle (`stage_b_screen`): verified checksum/payload/config/split fingerprints, synthetic-only PASS records for every applicable Stage B model kind, verified checkpoint fingerprints and measured CUDA telemetry.
- Stages C (`stage_c_validation`) and D (`stage_d_robustness`) require explicit `M8B_STAGE_C_AUTHORIZED=1` / `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review; result bundles record preflight gate/authorization evidence. Checkpoints remain resumable and private bundles remain checksum-verified.

## 7. Verification and updated artifact hashes

- Full regression test result: full regression suite: 205 passed, 0 failed, 0 skipped (pytest 116.47 s; GNU wall 116.85 s; max RSS 267,248 KiB; CPU-only; 8/8 isolated CPU synthetic adapter smoke PASS)
- Local tests include adversarial pseudo-target isolation, mock fit-count independence, result-bundle gate/authorization validation, tampered checkpoint/bundle rejection, frozen M3 train-only reconstruction, resumable budget stops, Stage D NOT_READY/integrity paths, notebook policy/provenance deterministic regeneration and isolated CPU synthetic adapter smoke.

| Artifact | SHA-256 |
|---|---|
| `notebooks/research/m8b_gpu_foundation_screening.ipynb` | `a2e677d00a6d83347d087f2fd2d6a0f11618fbf256c7ccd6a51af9777373c77c` |
| `notebooks/research/m8b_gpu_preflight.ipynb` | `8edc11b3d9dcb25caad1140b291cc6275ab91a1fc2a81d3de02fdad23f869033` |
| `reports/m8b_gpu_dependency_manifest.json` | `3f46196f44a076bdaed3a6e31599c8dab192d5b0295601b7586483ad4e510348` |
| `reports/m8b_gpu_foundation_screening_notebook_provenance.json` | `7d4f4b98e2922c7e19ac49d29b4483987cf91e2b55078b07416bd5cf3ee7c6d3` |
| `reports/m8b_gpu_preflight_notebook_provenance.json` | `2a4d45ca31e78990b82a4957a5c154b7010f871ba898625ca480823be1feb6af` |
| `reports/m8b_kaggle_input_manifest.json` | `e858c2168bf88a116a707c561a83b9a86006d20c5a697e6a7286d92dfcdb1a9f` |
| `reports/m8b_model_provenance_registry.json` | `cfd2699c1924b42dcc2daba1e17e37d4a462ea7b66427664f72aada2977e027e` |

## 8. Exact Owner manual execution instructions

1. **Attach checkpoints privately** under `/kaggle/input/m8b-approved-models`:
   - `mitra-v2/model.safetensors` — SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c`, 306,776,952 B; `mitra-v2/config.json` — SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6`, 84 B.
   - `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` — SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`, 114,324,594 B.
   - Do not attach blocked models (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT). Set `M8B_MODEL_ROOT` if mounted elsewhere.
2. **Configure dependencies** via Kaggle Notebook Settings -> Install dependencies using the exact pinned list above; choose a private GPU runtime (≥16 GiB recommended for Mitra; unverified estimate), internet disabled; exact data root `/kaggle/input/competitions/novartis-breastcancer` (or `M8B_DATA_ROOT` local override).
3. **Run Stage A** `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom. Inspect dependency/GPU/free-memory detection, checkpoint verification, query-invariance vs independent-refit checks, fit-count lifecycle, measured memory/timing with limitations, campaign resource estimate. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private.
4. **Run Stage B** `notebooks/research/m8b_gpu_foundation_screening.ipynb` with the Stage A bundle available (same working directory default or attach as private input and set `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`), phase `stage_b_screen`. Stage B fails loudly if the preflight gate is missing/invalid. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256`; retain checkpoints privately; return for Architect review.
5. **Run Stage C only after explicit authorization following Stage B review:** set `M8B_STAGE_C_AUTHORIZED=1` and `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, select `stage_c_validation`, run top-to-bottom; download/import bundle.
6. **Run Stage D only after explicit authorization:** set `M8B_STAGE_D_AUTHORIZED=1` and `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, select `stage_d_robustness` with complete Stage C clean checkpoints; download/import bundle.
7. **Local import verification:**
   `novartis-pfs m8b-import-results --bundle /path/to/bundle.json --checksum /path/to/bundle.json.sha256 --destination artifacts/m8b/imported --config configs/m8b_gpu_research.json`
   For private downloaded checkpoints, `python scripts/analyze_m8b_private_results.py --checkpoint-root /path/to/private/m8b_results --candidate-id <CANDIDATE_ID>` writes aggregate-only K03 complementarity/bootstrap JSON under ignored `artifacts/m8b/private_analysis/`. Never commit/publish private checkpoints or OOF; no leaderboard submission; return aggregate bundles for review.

## 9. Limitations and next action

- Local host has no GPU: CUDA execution, real runtime/memory, CPU/GPU parity and candidate scores remain unverified until Owner executes Stages A/B (and authorized C/D).
- **Unresolved upstream API limitations:** Mitra upstream API limitations prevent persistent multi-predict fitted state and separate loading/fit/inference timing; single-call multi-query strategy and device-global polling are explicit documented alternatives, not worker per-process measurements.
- Stage A measurements are on synthetic small data; campaign resource estimates are measured-anchored ranges that require Stage B first-fold verification before scaling.
- **Next action:** Architect review; Owner manual execution of Stage A then Stage B following instructions above; stop for review before Stage C/D; no automatic M9 or deployment advancement.
