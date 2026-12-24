# M8B.1d — Complete Pending GPU Research Acceleration

Date: 2026-12-24
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle GPU execution**
Starting checkpoint: `0e8456c112ecaea882d76104084c44d4e55bd50c` (accepted M8B.1c); M8B.1d.1 hotfix starting checkpoint `b33f795c6042483450851682f85b4c7120abf6c1`
Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`
Runtime profile preserved: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0

K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion (local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public `0.70`, rank `2068`; supplementary external evidence only). No Kaggle notebook was executed by the Executor, no submission was generated/uploaded, no confirmation/test partition was accessed, and no M9 or deployment advance occurred.

## 1. Mandatory corrections implemented

### 1.1 GPU-only preflight execution

- Independent CPU foundation-model training was removed from `run_preflight_for_candidate`/`run_preflight_suite`; the legacy `check_cpu_parity` argument is accepted only as an explicitly recorded ignored compatibility argument.
- Every candidate record and suite result explicitly records `cpu_gpu_training_parity.status = NOT_EVALUATED_GPU_ONLY` (also exposed as `cpu_gpu_parity` compatibility alias) with reason text and `independent_cpu_foundation_training_performed = false`.
- Preserved mandatory checks: CUDA/runtime verification (M8B.1b unchanged), finite predictions, positive risk-direction Spearman, same-fitted-state query order/batch invariance, separate same-device independent model-refit reproducibility, fit/predict lifecycle recording, measured CUDA memory telemetry, checkpoint verification and invocation invariance.

### 1.2 Native survival corrections

- **Lifecycle metadata contract:** `fit_predict_native_torch` now returns standardized `fit_predict_lifecycle` (with initialize/fit/predict/release counts, query-case count, strategy and mechanism) in metadata/resources; `NativeSurvivalAdapter` normalizes this contract and retains a compatibility `lifecycle` alias.
- **Same-fitted-state CPU/GPU inference parity:** after training each native seed on CUDA, the exact trained `state_dict` is cloned into a fresh CPU model (verified `max_abs_parameter_diff == 0.0`, `learned_parameters_identical == true`); the same query matrices are inferred on both devices. Parity reports hazard/risk max absolute differences, rank Spearman, tolerance `1e-3`, rank floor `0.999`, and status `PASS`/`FAILED`. This tests inference-device parity with identical learned parameters, not training-device parity.
- **Independent cross-device training sensitivity:** reported separately as independent cross-device training sensitivity in `native_independent_cross_device_training_sensitivity` with status `NOT_EVALUATED_GPU_ONLY`; it is intentionally not re-trained in GPU-only preflight and is never conflated with same-fitted-state inference parity.
- **Historical failure evidence:** the previously observed independent CPU/GPU native-training failure/sensitivity remains preserved as external historical evidence (recorded in the report/reference note without fabricating local numeric measurements). It is not claimed resolved by same-fitted-state inference parity.

### 1.3 Mitra zero-shot investigation and exclusion

- **Status:** `CONFIRMED_UPSTREAM_SEMANTICS_INVALIDATE_ZERO_SHOT_LABEL_UNDER_ADAPTER_HOOKS`.
- **Verified upstream root cause (mitra-finetune==0.3.0 + autogluon.tabular[mitra]==1.6.4 + tabarena==0.1.0):**
  1. `mitra_finetune.modes.ViewSpec` uses non-stock defaults `steps=50`, `lr=1e-5`, `warmup_steps=10`, `weight_decay=0.3` (AutoGluon stock defaults are `lr=1e-4`, `warmup_steps=1000`).
  2. For a non-stock ViewSpec, `mitra_finetune.hooks.install_view` patches `MitraBase._create_config` and sets `cfg.hyperparams['max_epochs'] = view.steps` (50) when `view.steps` is not None, overriding AutoGluon's `fine_tune=False` branch that would set `max_epochs=0`.
  3. `mitra_finetune.runner.run_view` / `MitraFinetune` require/pass `num_bag_folds` (MitraFinetune rejects `<2`; default 8) into AutoGluon bagging, producing eight bagged child fits, each running the patched 50-epoch schedule.
  4. The M8B adapter called `run_view` with `ViewSpec(name='m8b_zero_shot_in_context')`, `fine_tune=False`, and no `num_bag_folds` override. Therefore prior logs showing 50 training epochs and eight child fits were regularized bagged fine-tuning (8 × 50 epochs), not true zero-shot inference.
- **Decision:** true zero-shot inference cannot be established through the used upstream public API/combination. The three affected configurations are excluded from active candidates, preserved verbatim under `excluded_candidate_configurations` with `execution_enabled=false` and explicit investigation rationale:
  - `MITRA_V2_ZEROSHOT_RMST730_COMPACT` (mitra_zero_shot) — `EXCLUDED_TRUE_ZERO_SHOT_NOT_ESTABLISHED_UPSTREAM_API_SEMANTICS`
  - `MITRA_V2_ZEROSHOT_RMST730_TRANSFER` (mitra_zero_shot) — `EXCLUDED_TRUE_ZERO_SHOT_NOT_ESTABLISHED_UPSTREAM_API_SEMANTICS`
  - `MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT` (mitra_ensemble) — `EXCLUDED_TRUE_ZERO_SHOT_NOT_ESTABLISHED_UPSTREAM_API_SEMANTICS`
- Adapters, asset verification, config execution guard and preflight reject excluded Mitra zero-shot/ensemble configurations loudly; unrelated TabICLv2, eligible Mitra fine-tuning and native survival candidates remain active and are never blocked by this exclusion.

### 1.4 Redundant preflight computation eliminated; incremental candidate eligibility

- `run_preflight_suite` produces candidate-level results for all active eligible GPU candidates (14) in campaign priority order and persists each candidate's JSON evidence immediately under the state directory (`m8b_preflight_candidates/candidate__<id>.json`) plus progress snapshot.
- `run_preflight_suite` resumes valid PASS candidate records matching config fingerprint, implementation version, device and exact `preflight_execution_signature`; failed candidates are retried by default and never admitted.
- Compatible evidence reuse: candidates sharing an exact execution signature reuse verified evidence; deterministic ensemble aggregation uses verified component evidence and recomputes weighted synthetic predictions twice without retraining components solely for aggregation (recorded as `component_evidence_reused=true`, `component_retraining_performed=false`), while retaining finite/direction/query-invariance/reproducibility/lifecycle/memory checks.
- Suite status is `PASS` (all pass), `PARTIAL` (at least one eligible candidate passes) or `FAILED`; each candidate status is independently PASS/FAILED. `run_preflight_for_candidate` records failures loudly without fabricating checks.
- Stage B gate is candidate-level: only candidates with explicit candidate-level PASS synthetic records, all checks true, explicit `NOT_EVALUATED_GPU_ONLY` training parity, CUDA device, measured GPU memory and matching checkpoint fingerprint are eligible. Explicitly requested unverified/failed/blocked candidates fail loudly; with default selection, eligible candidates proceed and ineligible ones are recorded as `SKIPPED` and never executed.

### 1.5 Accelerated real-data screening

- Active Stage B order prioritizes TabICLv2, eligible Mitra fine-tuning and native survival; excluded zero-shot/ensemble IDs are absent from active priority/config/counts.
- For each eligible candidate `_run_stage_bc` executes frozen Stage B fold `(2027, 0)` first, saves clean checkpoint with predictions/resources atomically, writes incremental progress JSON, and computes `first_fold_runtime_feasibility` (measured first-fold wall, projected 5-fold/remaining-4-fold wall, remaining budget assessment, note that projection never skips folds). It then continues the remaining four frozen folds (2027:1–4) with per-fold persistence and resume support.
- Frozen M3 split definitions, outcome-isolation requirements, fold-local preprocessing, partition-local pseudo-targets, full Stage C 15-fold scope and Stage D 13-scenario scope are unchanged. Stage C/D authorization gates remain enforced; Stage C count is 8 active eligible candidates and Stage D shortlist 7.

## 2. Candidate eligibility rules (exact)

- Active candidate configs: **22** = **14 GPU research** + **8 local CPU complementary**.
- Excluded Mitra configurations: **3** (never active, never executed, no affected zero-shot component admitted).
- Stage B eligible candidate criteria (all required): active predeclared GPU Stage B candidate; candidate-level preflight record exists keyed by exact candidate ID; status `PASS`; every recorded check true; synthetic-only / no real patient data; model kind matches; device CUDA; `cpu_gpu_training_parity.status == NOT_EVALUATED_GPU_ONLY`; resources show measured GPU memory; external checkpoint fingerprint (Mitra/TabICL) matches locked expected SHA-256. Native same-fitted-state CPU/GPU inference parity must PASS in CUDA preflight.
- If `candidate_ids` is supplied to Stage B, every requested ID must satisfy all eligibility criteria or execution fails before fitting. If omitted, only eligible candidates run; ineligible candidates appear with status `SKIPPED` and a reason, and the phase reports `PARTIAL` with reason `all_eligible_candidates_complete_unverified_candidates_skipped` when all executed candidates pass.
- Blocked model families (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) remain disabled and are never attached, discovered, imported, downloaded or executed. Excluded Mitra zero-shot/ensemble configurations are likewise never admitted.

## 3. Preserved accepted infrastructure

- M8B.1c automatic asset resolution unchanged: default read-only source `/kaggle/input/datasets/procton/m8b-approved-models` (`M8B_MODEL_SOURCE_ROOT`), recursive locked filename/size/SHA-256 discovery (flattened/nested/canonical), canonical symlink-only workspace `/kaggle/working/m8b-approved-models` (`M8B_MODEL_WORKSPACE_ROOT`), automatic `os.environ['M8B_MODEL_ROOT']` and `MODEL_ROOT` assignment, no source modification, conflict/ambiguity/missing/invalid rejection, no downloads, blocked models ignored.
- M8B.1b native runtime profile unchanged: `m8b-kaggle-native-python313-torch211-cu130-v1`; native packages verified in place (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`); exact additional Kaggle dependencies (`mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`); strict metadata/module version checks, torch CUDA suffix, CUDA tensor execution and fresh-process diagnostics preserved.
- M8B.1a scientific integrity preserved: partition-local pseudo-target isolation, fit-once/predict-many adapter lifecycle, Stage D deterministic single-fitted-state clean/stress evaluation, honest Mitra subprocess telemetry, exact default competition data root `/kaggle/input/competitions/novartis-breastcancer` (`M8B_DATA_ROOT` override).
- K03 reference champion unchanged; M3 frozen 974-patient development partition / 15 folds / 172-patient untouched confirmation partition unchanged; hidden test inputs prohibited; no submission output. Stage C/D explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review unchanged.
- Accepted M8B.1a/1b/1c reports are preserved byte-unchanged: `reports/M8B_1a_scientific_integrity.md` (`882cd988...`), `reports/M8B_1b_kaggle_native_runtime_alignment.md` (`7ff63c94...`), `reports/M8B_1c_model_asset_resolution.md` (`099b9939...`).

## 4. Regression tests and verification

- Full local regression suite: Full local regression suite: 223 passed, 0 failed, 0 skipped in 149.08 s (GNU wall 149.49 s; max RSS 269,312 KiB; CPU-only).
- M8B.1d regression coverage added/updated: GPU-only preflight no CPU training with `NOT_EVALUATED_GPU_ONLY`; native lifecycle metadata contract and same-fitted-state parity/independent-sensitivity fields; Mitra zero-shot/ensemble exclusion and adapter/config/asset guards; root-cause upstream evidence in config/registry; config active/excluded counts and priorities; resumable candidate-level state persistence/immediate write/resume/failed retry/reuse; benchmark of candidate-level eligibility gate accepting partial PASS, rejecting failed/blocked/unrequested/requested-unverified and skipping unverified without adapter invocation; component evidence reuse for ensemble deterministic aggregation without retraining; first-fold-first checkpoint/progress persistence and runtime feasibility assessment with budget stop/resume; report/notebook deterministic regeneration; M8B.1c asset resolution and M8B.1b runtime verification preserved; no patient IDs/forbidden output.
- Report and notebook generation deterministic; both research notebooks regenerated with plain read-only source, policy/provenance scans PASS; config SHA and artifact hashes recorded below.

## 4a. M8B.1d.1 final GPU runtime hotfix (post-Architect acceptance of M8B.1d)

- **GPU memory telemetry:** `_SubprocessDeviceMemoryMonitor` and `collect_gpu_environment` now unpack `torch.cuda.mem_get_info()` correctly as `(free, total)` in initialization and polling paths. Physical consistency is enforced for every sample: total memory positive, free memory non-negative and <= total, used memory = total - free in [0,total], total memory stable across samples, peak used >= baseline and <= total, delta = peak - baseline. Invalid samples are counted, discarded and yield `NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES`; preflight validation, result bundle validation and Stage B gate reject invalid/missing physical memory telemetry. A zero device-global memory delta is explicitly marked `gpu_memory_delta_is_execution_proof = false` and is not proof of actual model CUDA execution.
- **TabICLv2 pinned 2.2.1 API:** inspected actual PyPI `tabicl==2.2.1` wheel signatures (not just the older local M8A source mirror): `TabICLRegressor.__init__` has no `memory_budget_mb` kwarg but supports `batch_size`, `kv_cache`, `use_amp`, `checkpoint_version`, `inference_config`; `FinetunedTabICLRegressor.__init__` is keyword-only and supports `amp` plus `extra_regressor_kwargs` forwarded to inner `TabICLRegressor` (no direct `batch_size`, `kv_cache`, `use_amp` or `memory_budget_mb`). Adapter now inspects and binds constructor/fit/predict signatures at runtime; passes supported NumPy arrays and `output_type='mean'`; translates `memory_budget_mb=1024` explicitly to supported `InferenceConfig` `COL_CONFIG/ROW_CONFIG/ICL_CONFIG.safety_factor` fields (derived from requested budget and device total memory, with transparent mapping metadata and no silent drop); routes fine-tune inner inference controls via `extra_regressor_kwargs`; raises actionable `ModelAdapterError` if a required control cannot be preserved. Translation metadata is included in adapter/metadata records.
- **Local actual-upstream validation (no Kaggle execution):** extracted the actual `tabicl==2.2.1` PyPI wheel in `/tmp/opencode/tabicl_wheel_extract` and ran in the existing isolated M8A CPU environment with a minimal `transformers` import stub for the unused fine-tune scheduler symbols. Actual `TabICLRegressor` constructor+fit+predict and actual `FinetunedTabICLRegressor` constructor+fit+predict completed successfully on tiny synthetic CPU data with finite predictions; constructor signatures matched the adapter translation/routing contract. Regression tests also cover exact 2.2.1 API signatures, unsupported-control failure, memory-budget translation, fine-tune `extra_regressor_kwargs` routing, realistic mocked CUDA memory values and invalid sample rejection.
- **Scope preserved:** active candidate configurations, excluded Mitra zero-shot/ensemble configs, priority order, GPU-only preflight, incremental candidate eligibility, automatic asset resolution, Kaggle-native runtime profile, frozen M3 validation, K03 champion and compliance restrictions are unchanged.

## 4b. M8B.1d.2 Kaggle kernel-source size hotfix (post-execution packaging correction)

- **Root cause:** Kaggle rejected the pre-hotfix screening notebook (1,501,552 serialized UTF-8 bytes, including a ~487 KB embedded static-metadata cell) with `The kernel source must be less than 1 megabytes in size.`
- **Externalized static metadata:** six static configuration/validation/manifest files are copied byte-identically under `kaggle_datasets/m8b-research-inputs` and loaded from the private Kaggle research-input dataset at default `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override), with exact sizes and pinned SHA-256 verified before use and loud failure on missing/corrupted/modified files. Exact manifest: `reports/m8b_research_input_dataset_manifest.json`.
- **Dedicated stage notebooks:** `m8b_gpu_foundation_screening.ipynb` is Stage B only (`run_stage_b_screening_phase`); Stage C and Stage D run in separate `m8b_gpu_stage_c_validation.ipynb` (`run_stage_c_validation_phase`) and `m8b_gpu_stage_d_robustness.ipynb` (`run_stage_d_robustness_phase`) with explicit authorization gates preserved. Generator enforces serialized UTF-8 size <=900,000 bytes, reports code-source vs serialized size separately, remains deterministic and emits no outputs/execution counts; `CONFIG_FILE_SHA256` is defined from verified configuration contents before all export references.
- **Preserved preflight evidence:** locked configuration SHA-256, runtime profile, frozen M3 fingerprints, checkpoint pins, scientific configurations and eligibility gates are unchanged; existing Stage A preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted by the unchanged gate without requiring Stage A rerun solely for packaging. See `reports/M8B_1d_2_kaggle_kernel_size_hotfix.md`.

## 5. Exact Owner Kaggle execution instructions

### 5.1 Dependencies and data/model attachments (unchanged from M8B.1b/1c)

1. Use a private Kaggle notebook with a GPU runtime (NVIDIA Tesla T4 compatible; >=16 GiB recommended for Mitra; estimate unverified), internet disabled, and attach competition training data at exact `/kaggle/input/competitions/novartis-breastcancer` (local override `M8B_DATA_ROOT`). Also attach the private research metadata dataset at `/kaggle/input/datasets/procton/m8b-research-inputs` (override `M8B_RESEARCH_INPUT_ROOT`); exact six-file preparation directory is `kaggle_datasets/m8b-research-inputs` and manifest `reports/m8b_research_input_dataset_manifest.json` (never add raw patient data, identifiers, model weights or source code).
2. **Do not replace/upgrade native Kaggle packages.** Verify native Python 3.13 has `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`. In Kaggle Notebook Settings -> Install dependencies configure only:

```text
mitra-finetune==0.3.0
autogluon.tabular[mitra]==1.6.4
tabarena==0.1.0
tabicl==2.2.1
lifelines==0.30.3
```

3. Attach the existing private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT`); do not create manual symlinks—both notebooks automatically resolve locked files recursively and create/reuse symlinks in `/kaggle/working/m8b-approved-models` before model initialization. Never attach blocked checkpoints. Excluded Mitra zero-shot configs need no special action (they are not active).

### 5.2 Run Stage A preflight (GPU-only candidate-level)

1. Open `notebooks/research/m8b_gpu_preflight.ipynb` and run all cells top-to-bottom on the GPU runtime.
2. Confirm runtime/model-asset checks PASS; inspect candidate-level statuses and `eligible_candidate_ids`. Confirm GPU-only policy: `cpu_gpu_training_parity.status == NOT_EVALUATED_GPU_ONLY`; no independent CPU training runs. For native candidates confirm `native_same_fitted_state_cpu_gpu_inference_parity.status == PASS` with identical learned parameters and separate `native_independent_cross_device_training_sensitivity.status == NOT_EVALUATED_GPU_ONLY`. Excluded Mitra zero-shot candidates are absent.
3. Candidate evidence is persisted immediately under `/kaggle/working/m8b_results/m8b_preflight_candidates`. If interrupted, rerun top-to-bottom to resume valid candidate records; failed candidates retry and are never admitted. A `GPU_PREFLIGHT_PARTIAL_PASS` result with eligible candidates proceeds; a single failing family does not block unrelated eligible candidates.
4. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private. Local import command:

```bash
novartis-pfs m8b-import-results \
  --bundle /path/to/m8b_preflight_results.json \
  --checksum /path/to/m8b_preflight_results.json.sha256 \
  --destination artifacts/m8b/imported \
  --config configs/m8b_gpu_research.json
```

### 5.3 Run Stage B accelerated screening

1. Open the dedicated Stage B notebook `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately with research-input and approved-model datasets attached; attach/retain the Stage A bundle and `.sha256` (set `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH` if not at `/kaggle/working/m8b_results/m8b_preflight_results.json(.sha256)`). Existing bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid; no Stage A rerun is required for packaging. Use a clean results directory for current-profile checkpoints (`/kaggle/working/m8b_results/checkpoints`).
2. This notebook executes Stage B only (`stage_b_screen`; no phase selector). Optionally set `M8B_CANDIDATE_IDS` to a comma-separated subset of eligible candidate IDs (for example the first eligible TabICLv2 candidate) for focused execution; any requested ineligible ID fails loudly. With default all selections, eligible candidates proceed in priority order while unverified/failed ones are skipped (`SKIPPED`) and never executed.
3. For each eligible candidate the first frozen fold `(2027,0)` is executed first, checkpointed with resource telemetry, progress JSON written under `/kaggle/working/m8b_results/checkpoints/progress/stage_b_screen/`, runtime feasibility assessed, then remaining folds `(2027,1-4)` continue. If the wall budget stops execution, status is `RESUMABLE_BUDGET_STOP`; rerun in the same working directory to resume completed folds. Inspect `first_fold_runtime_feasibility` and measured timing/memory.
4. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256`; run the local import command with `--bundle`/`--checksum` for Stage B. Keep checkpoints private and return aggregate bundle for Architect review.

### 5.4 Stage C/D (only after explicit authorization following Stage B review)

1. Stage C requires `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`; open the dedicated `notebooks/research/m8b_gpu_stage_c_validation.ipynb` in the same private results directory, reuse valid 2027 checkpoints, run remaining folds, return bundle for review.
2. Stage D requires `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`, complete Stage C clean checkpoints, and uses the dedicated `notebooks/research/m8b_gpu_stage_d_robustness.ipynb`; deterministic single-fitted-state refit verification and 13 frozen stress scenarios unchanged.

## 6. Realistic remaining limitations

- Local host has no CUDA GPU and no full approved model asset set; actual GPU runtime/memory, native same-fitted-state CPU/GPU inference parity and real Stage B C-index results remain unverified until Owner executes the regenerated notebooks on Kaggle. No performance claim is made locally.
- Mitra zero-shot/ensemble configurations are excluded rather than fixed; a future re-inclusion requires an upstream-verified true zero-shot path demonstrating zero epochs and no bagged child fits. Current active Mitra evidence covers fine-tuning only.
- Stage B first-fold runtime feasibility is a crude linear single-fold projection; it is not a completion guarantee and never skips remaining folds except actual configured budget exhaustion. Owner must monitor real first-fold timing/memory.
- Preflight synthetic fixture is small (96 support/96 query rows); resource estimates are measured-anchored planning ranges only and Stage B first-fold measurements govern scaling.
- Historical independent native cross-device training failure/sensitivity evidence is preserved as external history; it was not locally reproducible or numerically fabricated, and same-fitted-state inference parity is explicitly distinct.
- Stage B is five-fold repeat-2027 exploratory registry development screening only; registry CV is not the official combined leaderboard score, and hidden trial outcomes remain unavailable. Confirmation partition remains untouched; M9/deployment not advanced.

## 7. Artifact hashes

| Artifact | SHA-256 |
|---|---|
| `configs/m8b_gpu_research.json` | `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8` |
| `notebooks/research/m8b_gpu_foundation_screening.ipynb` | `4fe26b2033d9a6cebba786c798efda7849c7545a976b006242f577b3769a2264` |
| `notebooks/research/m8b_gpu_preflight.ipynb` | `cd7efeff1f43d1146afc4542aef5a4b6528e1af6475883e145a61daf267663e3` |
| `notebooks/research/m8b_gpu_stage_c_validation.ipynb` | `fd85b6d89a42bc8fbd06700309678719f2c577bc7d4d5ba4b7f884b410c3b258` |
| `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` | `2affee58a5bb0f1b660525ac74f05ef3c0d5ff5b9071488b53f61df313b75736` |
| `reports/M8B_1b_kaggle_native_runtime_alignment.md` | `7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5` |
| `reports/M8B_1c_model_asset_resolution.md` | `099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5` |
| `reports/m8b_gpu_dependency_manifest.json` | `b54aa4fa8ae53246c4236c4d9a07965173785815102cb683bb87a2dfe3058435` |
| `reports/m8b_gpu_foundation_screening_notebook_provenance.json` | `ef277f77e5901a2b026dffa17b058b0a9d1469337c07f34968a85219c097978a` |
| `reports/m8b_gpu_preflight_notebook_provenance.json` | `8f1fd3b2674095552a3468a26fdaa3a60ca5e05de683de8cf5d3346bd14cdacd` |
| `reports/m8b_gpu_stage_c_validation_notebook_provenance.json` | `c030be9ca28a9e3cdf08105a94088402814d6943fac58c8ac37519fb4952e8a8` |
| `reports/m8b_gpu_stage_d_robustness_notebook_provenance.json` | `81e10e0884fe089c383da6bc7621ffbd6f8248785ebf78e39f2bd5613f432812` |
| `reports/m8b_kaggle_input_manifest.json` | `9724846da8e6ed27b9869dd6512c6b9286fc79c9977989581a7bd657d42643f0` |
| `reports/m8b_model_provenance_registry.json` | `023382c556e101ac8d182a0b145395cbe2c180760cc1f60f067e23b20dffbeea` |
| `reports/m8b_research_input_dataset_manifest.json` | `9feceb7bd9ece8c8e06f1d97d35cdcd719e7259a8938ffae3afb29bcc4907d5f` |

## 8. Recommended next action

Architect review of this M8B.1d commit/report; Owner manually runs the regenerated Stage A GPU-only preflight notebook, downloads its candidate-level bundle, runs Stage B accelerated screening (starting with TabICLv2/eligible Mitra fine-tuning/native in priority order) and returns the aggregate Stage B bundle for review before any Stage C/D authorization. No M9, deployment or submission advance.
