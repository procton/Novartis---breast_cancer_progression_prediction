# M8B.1d.2 — Kaggle Kernel Source Size Hotfix

Date: 2026-12-24
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle execution**
Starting checkpoint: `2fd819b` (accepted M8B.1d.1)
Locked configuration preserved byte-unchanged: `configs/m8b_gpu_research.json` SHA-256 `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`
Runtime profile preserved: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0
Existing accepted Stage A preflight bundle file SHA-256 preserved for compatibility: `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a`.

K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion; all scientific configurations, candidate counts/exclusions, frozen M3 validation fingerprints, runtime profile, approved checkpoint fingerprints, automatic approved-model asset resolution and Stage B/C/D gates are unchanged. No Kaggle notebook was executed, no submission was generated, no confirmation or hidden test data was accessed, and no M9/deployment advance occurred.

## 1. Root cause and implemented correction

- **Observed failure:** Kaggle Run/Commit rejected the generated screening notebook with `The kernel source must be less than 1 megabytes in size.` The pre-hotfix `notebooks/research/m8b_gpu_foundation_screening.ipynb` serialized to **1,501,552 UTF-8 bytes** (1,252,473 bytes code source + 9,819 bytes markdown source). A single embedded static-metadata cell alone was ~487 KB.
- **Correction 1 — externalized static metadata:** the six static configuration/validation/manifest resources previously embedded as plain-text notebook cells are now loaded from a private Kaggle research-input dataset (default `/kaggle/input/datasets/procton/m8b-research-inputs`; override `M8B_RESEARCH_INPUT_ROOT`). The notebook loader independently pins exact sizes and SHA-256 fingerprints and fails loudly on missing, wrong-size, modified or non-UTF-8 files before use.
- **Correction 2 — dedicated stage notebooks:** `notebooks/research/m8b_gpu_foundation_screening.ipynb` is now dedicated to Stage B (`run_stage_b_screening_phase`, Stage B source closure only). Stage C and Stage D execute in separate dedicated notebooks `notebooks/research/m8b_gpu_stage_c_validation.ipynb` (`run_stage_c_validation_phase`) and `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` (`run_stage_d_robustness_phase`), preserving explicit authorization gates. The existing combined `run_research_phase` API remains available for compatibility.
- **Correction 3 — `CONFIG_FILE_SHA256` export defect:** all generated research notebooks define `CONFIG_FILE_SHA256` in the verified metadata loader cell from the exact verified configuration contents/bytes before any runtime or result-bundle export code references it. Regression tests execute the loader and inspect the generated export path order.
- **Correction 4 — automated size enforcement:** the generator measures actual serialized UTF-8 bytes before writing, rejects any research notebook above `900,000` bytes with a loud `RuntimeError`, records code-source and markdown-source sizes separately from total serialized/envelope sizes, preserves deterministic generation and emits no stored outputs or execution counts.

## 2. Exact notebook size measurements before and after

| Notebook | Role | Before (bytes) | After serialized (bytes) | After code source (bytes) | After markdown source (bytes) | JSON envelope (bytes) | <=900,000 |
|---|---|---:|---:|---:|---:|---:|---|
| `notebooks/research/m8b_gpu_preflight.ipynb` | Stage A preflight | 589,758 | 453,994 | 365,730 | 10,525 | 77,739 | YES |
| `notebooks/research/m8b_gpu_foundation_screening.ipynb` | Stage B screening (dedicated) | 1,501,552 | 847,579 | 686,126 | 10,496 | 150,957 | YES |
| `notebooks/research/m8b_gpu_stage_c_validation.ipynb` | Stage C validation (dedicated) | not present (new) | 823,403 | 667,903 | 8,390 | 147,110 | YES |
| `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` | Stage D robustness (dedicated) | not present (new) | 887,169 | 719,985 | 8,964 | 158,220 | YES |

All four generated notebooks remain strict JSON without stored outputs (`outputs: []`, `execution_count: null`) and are <= 900,000 UTF-8 bytes. Byte-exact deterministic regeneration and provenance/source-closure verification pass locally.

## 3. Externalized static research metadata dataset

- **Preparation directory:** `kaggle_datasets/m8b-research-inputs`
- **Exact dataset manifest:** `reports/m8b_research_input_dataset_manifest.json`
- **Default Kaggle attachment root:** `/kaggle/input/datasets/procton/m8b-research-inputs`
- **Local/alternative override environment variable:** `M8B_RESEARCH_INPUT_ROOT`
- **Dataset file count:** 6
- **Safety policy:** exact authoritative repository bytes and relative paths preserved; no raw patient data, patient identifiers, model weights, credentials or Python source; private Owner-controlled dataset only.

| Relative path | Bytes | SHA-256 | Content class |
|---|---:|---|---|
| `configs/m8b_gpu_research.json` | 99,109 | `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8` | `static_locked_research_configuration` |
| `reports/m8b_kaggle_input_manifest.json` | 14,082 | `9724846da8e6ed27b9869dd6512c6b9286fc79c9977989581a7bd657d42643f0` | `static_kaggle_attachment_manifest` |
| `configs/m3_validation.json` | 3,738 | `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502` | `static_locked_m3_validation_configuration` |
| `reports/m8b_locked_m3_validation_reference.json` | 82,903 | `e3848745ff2eb1cabce6622483ed5165a7cf1d77a3a35c039d1cba0be7216d99` | `static_frozen_m3_validation_reference` |
| `reports/m3_robustness_protocol.json` | 29,964 | `ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d` | `static_frozen_m3_robustness_protocol` |
| `reports/m2_feature_audit.csv` | 255,391 | `3aed24198826ba24d44c81be6f96b3ff718e44a4afebd04b10d90ef02b25cfe7` | `static_feature_audit_metadata` |

All four notebooks load and verify all six files before use. The `configs/m8b_gpu_research.json` file in the dataset is byte-identical to the locked repository configuration and retains SHA-256 `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`; every dataset file is verified byte-identical to its authoritative repository counterpart by automated tests.

## 4. Notebook readability and policy compliance

- All executable Python remains ordinary human-readable Python directly in notebook cells. No Base64/compressed source payloads, embedded ZIP archives, runtime source reconstruction, dynamic `exec`/`eval`/`compile`/`__import__`, external local-project imports, runtime package installation/downloads or obfuscation are present.
- The generated metadata loader is ordinary readable Python using standard-library `pathlib`, `hashlib`, `json` and `os` with inline pinned relative paths, sizes and SHA-256 values; it imports no project modules.
- Existing M8B.1c automatic approved-model asset resolution is unchanged: recursive locked filename/size/SHA-256 lookup from `/kaggle/input/datasets/procton/m8b-approved-models` (`M8B_MODEL_SOURCE_ROOT`), verified canonical symlink workspace `/kaggle/working/m8b-approved-models` (`M8B_MODEL_WORKSPACE_ROOT`), automatic `M8B_MODEL_ROOT`/`MODEL_ROOT`, no source modification, loud failure on missing/invalid/ambiguous/conflicting files, no downloads and blocked families ignored.
- Notebook policy/provenance scans verify every code cell compiles, all section headings exist, no prohibited imports/calls/text patterns occur, no stored outputs or execution counts exist, and every exported source definition matches repository file/line/hash provenance.

## 5. Stage specialization and preserved gates

- **Stage A (`m8b_gpu_preflight.ipynb`):** externalizes configuration/input manifest, preserves GPU-only candidate-level preflight, incremental evidence persistence, automatic asset resolution, same-fitted-state/lifecycle checks and checksum-verifiable bundle export.
- **Stage B (`m8b_gpu_foundation_screening.ipynb`):** dedicated `run_stage_b_screening_phase` only. It requires a checksum-valid, config/split/runtime-profile/fresh-diagnostics/CUDA-tensor/model-asset-resolution valid applicable Stage A bundle; only candidate-level PASS records are eligible, ineligible/failed/blocked candidates are skipped and never executed, priority order is TabICLv2, eligible Mitra fine-tuning, native survival, and each eligible candidate persists first-fold results/resources and runtime feasibility before remaining folds.
- **Stage C (`m8b_gpu_stage_c_validation.ipynb`):** dedicated `run_stage_c_validation_phase`, requiring `M8B_STAGE_C_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE`; evaluates 15 frozen folds, reusing valid 2027 checkpoints when present.
- **Stage D (`m8b_gpu_stage_d_robustness.ipynb`):** dedicated `run_stage_d_robustness_phase`, requiring `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE`; complete Stage C clean checkpoints are required; one deterministic clean-pipeline refit per component per fold is verified against accepted Stage C checkpoints and predicts clean + all 13 frozen stress scenarios from that same fitted state.
- Stage C/D authorization gates, Stage B candidate-level eligibility, fold isolation, partition-local pseudo-targets, auto-approved model asset rules, blocked-model restrictions and confirmation/test prohibitions are unchanged. Stage C/D were not executed or advanced.

## 6. Preserved accepted GPU preflight evidence

- Scientific configuration file is byte-unchanged at SHA-256 `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`; runtime profile is unchanged (`m8b-kaggle-native-python313-torch211-cu130-v1` v1.0`); frozen M3 validation fingerprints and approved checkpoint pins are unchanged.
- The existing Owner-completed Stage A preflight bundle file SHA-256 `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted by the unchanged `verify_preflight_execution_gate` checksum/config/split/runtime-profile/CUDA/asset-resolution/candidate-level eligibility mechanism. Its payload was generated against the same config SHA and unchanged gate requirements; packaging the notebook differently does not invalidate it.
- No supported eligibility check was removed or weakened. Stage A re-execution is **not** required solely because of this notebook packaging change; the Owner may attach the existing bundle/sidecar directly to Stage B. Re-running preflight is optional if desired.

## 7. Automated verification

- Local regression/test verification: Full local regression suite: 223 passed, 0 failed, 0 skipped in 149.08 s (GNU wall 149.49 s; max RSS 269,312 KiB; CPU-only).
- Added/updated tests verify: every generated research notebook is <=900,000 UTF-8 bytes and policy/provenance provenance sizes match; deterministic byte-exact regeneration of all four notebooks; code-source and serialized sizes are reported separately; generator rejects oversized notebooks loudly; external metadata dataset files are byte-identical to authoritative repository files; loader succeeds only with exact verified files and fails loudly on missing/wrong-size/corrupted/non-UTF-8 metadata; `CONFIG_FILE_SHA256` is defined by the verified loader cell before all export references and equals the preserved locked config SHA; legacy preflight bundle/config compatibility at the unchanged gate; plain-readable policy and no prohibited mechanisms; Stage B notebook contains Stage B closure only (no Stage D/stress execution closure or phase selector) while Stage C/D notebooks retain explicit authorization gates; source/config/frozen validation preservation; no confirmation/test access; K03 remains unchanged champion.
- Local generation/verification ran on CPU only; no full GPU campaign was executed locally.

## 8. Exact Owner dataset upload and execution instructions

1. **Upload the private research-input dataset:** create/update a private Owner-controlled Kaggle dataset with the exact files and relative paths under `kaggle_datasets/m8b-research-inputs` (six files listed in Section 3). Keep it private; do **not** add raw data, patient identifiers, model weights, credentials or Python source.
2. **Attach it to each research notebook** so it mounts at the default `/kaggle/input/datasets/procton/m8b-research-inputs` (or set `M8B_RESEARCH_INPUT_ROOT` to an alternative/local mount). If the dataset layout does not match the pinned relative paths/sizes/SHA-256, the notebook fails loudly before model execution.
3. **Keep the existing approved-model dataset attached** at `/kaggle/input/datasets/procton/m8b-approved-models` (or `M8B_MODEL_SOURCE_ROOT`) and keep the Kaggle-native dependency setup unchanged: never replace native packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`); configure only `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3` in Kaggle Install dependencies; run private GPU runtime, internet disabled.
4. **Stage A preflight:** the existing bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid; no Stage A rerun is required solely for notebook size. If a fresh preflight is run, use the updated `notebooks/research/m8b_gpu_preflight.ipynb` with both private datasets attached.
5. **Stage B:** open updated `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately with the research-input dataset and approved-model dataset attached, and provide the existing preflight bundle/sidecar (same working directory default or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`). Run top-to-bottom; this notebook is Stage B only (no phase selector). Optionally set `M8B_CANDIDATE_IDS`. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` + `.sha256` and return for Architect review; retain private checkpoints if continuing in the same session.
6. **Stage C/D only after explicit authorization following review:** use `notebooks/research/m8b_gpu_stage_c_validation.ipynb` with `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`, then `notebooks/research/m8b_gpu_stage_d_robustness.ipynb` with `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage C clean checkpoints are complete. Download/import respective bundles with the documented local checksum-verified `novartis-pfs m8b-import-results` command. Never publish private checkpoints or OOF; no leaderboard submission.
7. **Rebuild locally when needed:** `python scripts/build_m8b_reports.py` regenerates the metadata dataset preparation directory, exact dataset manifest, four notebooks/provenance files and reports deterministically; the generator refuses any notebook above 900,000 bytes.

## 9. Limitations and unresolved items

- Kaggle's actual runtime source-size enforcement is verified only after Owner uploads and executes a notebook on Kaggle; local measurements prove serialized UTF-8 size <=900,000 bytes (well below 1 MB), with the largest Stage D notebook at the measured size in Section 2.
- The actual Owner-side Stage A preflight bundle file with SHA-256 `34e4b3c0...` is not committed to the repository (correctly kept private); compatibility is preserved structurally and locally tested against the unchanged checksum/config/split/runtime-profile/CUDA/asset-resolution gate and locked config SHA-256. The Owner should retain the original bundle and sidecar unchanged.
- Local host is CPU-only without full approved model weights; real GPU execution, memory/timing and Stage B/C/D scientific results remain unverified until Owner manual Kaggle execution. No performance claim is made locally.
- Stage C/D dedicated notebooks preserve resumability/checkpoint reuse when sharing the same private results directory/session; starting a fresh session requires reattaching private checkpoints or recomputation as before.
- Registry development CV remains registry-only evidence; hidden trial outcomes remain unavailable; confirmation partition remains untouched; M9 and deployment advancement remain out of scope. No leaderboard/submission output exists.

## 10. Artifact hashes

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

## 11. Recommended next action

Architect review of this M8B.1d.2 hotfix commit/report. Owner uploads the exact private research-input dataset listed in Section 3, attaches it at `/kaggle/input/datasets/procton/m8b-research-inputs`, and runs the dedicated Stage B notebook with the preserved existing Stage A preflight bundle. Return the Stage B aggregate bundle for Architect review before separate explicitly authorized Stage C/D execution. No Kaggle submission or M9 advancement.
