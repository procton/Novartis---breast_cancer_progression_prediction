# M8B.1b — Kaggle Native Runtime Alignment

Date: 2026-12-24
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle GPU execution**
Starting checkpoint: `d9c6d30d2ebfa28c0bc74799e60a80e8e712aeda` (M8B.1a)
Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `c5c0ccaa344cfaca3fde9fda85c78dc8e675307e88dd628911d4cc5214a29cf7`
Runtime profile: `m8b-kaggle-native-python313-torch211-cu130-v1` version `1.0` (milestone `M8B.1b`)

K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion; no Kaggle notebook was executed by the Executor, no submission was created/uploaded, no confirmation/test partition was accessed, no checkpoint was downloaded, and no M9 or deployment advancement occurred.

## 1. Observed issue and root cause

- **Observed external issue:** the first Owner Kaggle GPU execution encountered NumPy import failures after replacing preinstalled scientific packages. A fresh Python subprocess imported all required packages and executed a CUDA tensor operation on an NVIDIA Tesla T4, but after restarting the notebook kernel runtime verification failed with:
  `M8BRuntimeError: Research dependency version mismatch: numpy expected 2.5.5, installed 2.1.3`
- **Root cause:** M8B.1/M8B.1a listed pinned foundational scientific/CUDA packages (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `torch==2.13.0`) in Kaggle Install dependencies, replacing preinstalled native packages and creating a mismatch between the dependency installation layer and the restarted kernel's native runtime.
- **Correction:** M8B.1b establishes a separate explicitly versioned Kaggle-native runtime profile that verifies native Python 3.13 packages in place without reinstalling/upgrading them; only additional non-native research packages are configured through Kaggle Install dependencies. Strict verification of every pinned package remains in force, with distribution metadata and imported module versions checked separately.

## 2. Locked Kaggle-native runtime profile

- **Profile ID/version:** `m8b-kaggle-native-python313-torch211-cu130-v1` / `1.0`
- **Target environment:** Kaggle native Python 3.13 GPU runtime (NVIDIA Tesla T4 compatible; BF16 and FlashAttention not required)
- **Python requirement:** `>=3.13,<3.14` (verified at runtime)
- **Target GPU contract:** NVIDIA Tesla T4; minimum compute capability `[7, 5]`; typical memory `17179869184` bytes; requires BF16 = `False`; requires FlashAttention = `False`.

| Native Kaggle package | Expected version | Policy |
|---|---|---|
| `numpy` | `2.1.3` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |
| `pandas` | `2.3.3` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |
| `scipy` | `1.16.3` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |
| `scikit-learn` | `1.6.1` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |
| `torch` | `2.11.0+cu130` | Verified in place; do not replace or upgrade through Kaggle Install dependencies |

### Exact additional dependency list to configure in Kaggle

In Kaggle Notebook Settings -> **Install dependencies**, configure **only**:

```text
mitra-finetune==0.3.0
autogluon.tabular[mitra]==1.6.4
tabarena==0.1.0
tabicl==2.2.1
lifelines==0.30.3
```

| Additional requirement |
|---|
| `mitra-finetune==0.3.0` |
| `autogluon.tabular[mitra]==1.6.4` |
| `tabarena==0.1.0` |
| `tabicl==2.2.1` |
| `lifelines==0.30.3` |

Do **not** add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, or any other native package pin to this list. The additional packages resolve against native package versions that satisfy all constraints, avoiding replacement of the foundation/CUDA stack. Native packages are verified in place at notebook startup.

## 3. Dependency compatibility evidence

- **PyPI release metadata constraints verified for pinned releases:**
  - `numpy==2.1.3`: requires Python `>=3.10`; cp313 manylinux x86_64 wheel available.
  - `pandas==2.3.3`: requires Python `>=3.9`; requires `numpy>=1.26` for Python `>=3.12`, satisfied by `2.1.3`; cp313 manylinux wheel available.
  - `scipy==1.16.3`: requires Python `>=3.11`; `numpy<2.6,>=1.25.2`, satisfied by `2.1.3`; cp313 manylinux wheel available.
  - `scikit-learn==1.6.1`: requires `numpy>=1.19.5`, `scipy>=1.6.0`, `joblib>=1.2.0`, `threadpoolctl>=3.1.0`; all satisfied; cp313 manylinux wheel available.
  - `torch==2.11.0+cu130`: official cu130 wheel metadata version `2.11.0+cu130`, cp313 manylinux_2_28 x86_64 wheel available, requires Python `>=3.10` and requests CUDA toolkit `13.0.2` dependencies; no BF16 or FlashAttention requirement.
  - `mitra-finetune==0.3.0`: requires Python `>=3.11`, `numpy>=1.24`, `scikit-learn>=1.4`, `torch>=2.1`; satisfied.
  - `autogluon.tabular[mitra]==1.6.4`: requires Python `>=3.10,<3.14`, `numpy<2.6,>=1.25`, `scipy<1.19,>=1.5.4`, `pandas<2.4,>=2.0`, `scikit-learn<1.10,>=1.4`, and for extra `mitra`: `torch<2.14,>=2.10`, `einops<0.9,>=0.7`, `transformers`, `huggingface_hub[torch]<2.0,>=1.3`, `loguru`, `einx`, `omegaconf`; all satisfied. (The separate `tabicl<2.2` constraint belongs only to autogluon's unrelated `tabicl` extra and is not selected.)
  - `tabarena==0.1.0`: requires Python `>=3.11,<3.14`, `autogluon.tabular<1.7,>=1.6`, `autogluon.core[ray]<1.7,>=1.6`, `bencheval==0.1.0`, `openml>=0.14.1`, `numpy`, `pandas`; satisfied.
  - `tabicl==2.2.1`: requires `torch>=2.2`, `scikit-learn>=1.3.0`, `einops>=0.7`, `tokenizers>=0.20`, `numpy`, `scipy`; satisfied.
  - `lifelines==0.30.3`: requires Python `>=3.11`, `numpy>=1.14.0`, `scipy>=1.7.0`, `pandas<3.0,>=2.1`; satisfied.
- **Resolver compatibility:** `UV_CACHE_DIR=/tmp/opencode/uvcache uv pip compile /tmp/opencode/m8b1b_requirements.in --python-version 3.13 --python-platform x86_64-manylinux_2_28 --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 --no-header` resolved **151 packages** cleanly for Python `3.13` on `x86_64-manylinux_2_28` with status `CLEAN_NO_CONFLICTS` (zero dependency conflicts), including `torch==2.11.0+cu130` from the CUDA 13.0 index.
- **Selected key transitive resolutions (metadata resolution evidence):**

| Transitive package | Resolved version |
|---|---|
| `autogluon-common` | `1.6.4` |
| `autogluon-core` | `1.6.4` |
| `autogluon-features` | `1.6.4` |
| `autograd` | `1.9.1` |
| `bencheval` | `0.1.0` |
| `cuda-toolkit` | `13.0.2` |
| `einops` | `0.8.2` |
| `einx` | `0.4.3` |
| `formulaic` | `1.2.2` |
| `huggingface-hub` | `1.33.0` |
| `joblib` | `1.6.0` |
| `loguru` | `0.8.0` |
| `omegaconf` | `2.4.0` |
| `openml` | `0.15.2` |
| `pyarrow` | `26.0.1` |
| `ray` | `2.58.2` |
| `safetensors` | `0.8.0` |
| `threadpoolctl` | `3.8.0` |
| `tokenizers` | `0.23.3` |
| `transformers` | `5.24.1` |
| `triton` | `3.6.0` |

- **Wheel availability:** Python 3.13 x86_64 Linux wheels available for all native pinned packages, including `torch-2.11.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl`; additional packages ship pure-Python wheels. No BF16 or FlashAttention wheel/feature is required.
- **Task-provided external Owner observation (not local execution and not a validation claim):** status `OWNER_REPORTED_EXTERNAL_OBSERVATION_NOT_LOCAL_EXECUTION`; GPU `NVIDIA Tesla T4`; fresh-process import + CUDA tensor operation reported `REPORTED_SUCCESSFUL`; first-run post-restart failure recorded as `M8BRuntimeError: Research dependency version mismatch: numpy expected 2.5.5, installed 2.1.3`.

## 4. Runtime verification architecture

- **Separate metadata vs imported module versions:** for every pinned package the notebook records installed distribution metadata (`importlib.metadata.version`) separately from the imported module `__version__` attribute (e.g. `sklearn.__version__`, `autogluon.tabular.__version__`). Both are checked against pins; failures have distinct error messages. `tabarena` and `tabicl` top-level modules do not expose `__version__` in the pinned releases, so their distribution metadata is strictly verified and their import is verified; no fallback copies metadata into the imported-module field.
- **CUDA build suffix:** `torch_cuda_build_policy` enforces exact base `2.11.0` plus explicit PEP 440 local suffix `+cu130` on both distribution metadata and imported `torch.__version__`, and verifies `torch.version.cuda == 13.0`. Missing or different suffixes fail loudly; base-only versions are not accepted and suffixes are never silently stripped.
- **Actual GPU tensor execution:** `verify_torch_cuda_tensor_execution()` checks `torch.cuda.is_available()`, device name/capability/memory, optional BF16 runtime support (recorded only; not required), then executes a real CUDA tensor operation (`sum(tensor([1,2,3], device='cuda') * ones(3, device='cuda')) == 6.0`) and synchronizes before proceeding.
- **Fresh-process import diagnostics:** `run_fresh_process_import_diagnostics()` spawns a fresh Python interpreter (`sys.executable`) with offline Hugging Face environment flags, imports every required direct module, reports distribution metadata and imported module versions separately, checks CUDA availability and repeats the real GPU tensor operation, returning structured JSON. It never installs packages, downloads checkpoints or accesses patient data. Stage A preflight includes the diagnostics; the Stage B gate requires a successful diagnostics/tensor execution result and matching runtime profile identity.
- **Tesla T4 compatibility:** profile targets NVIDIA Tesla T4 (`sm_75`) and enforces compute capability `>= [7, 5]` when CUDA is required; `requires_bf16` and `requires_flash_attention` are explicitly `false`. No BF16/FlashAttention assumption or fallback reliance exists.
- **Stage gates and safety unchanged:** Stage B still requires a checksum-valid, config/split-matched, CUDA-certified PASS Stage A preflight bundle plus fresh-process diagnostics/tensor execution and runtime-profile identity; Stages C and D still require explicit `M8B_STAGE_C_AUTHORIZED=1` / `M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` after Stage B review. No runtime package install, network access, model download, test access or submission output is permitted.

## 5. Preserved local environments and checkpoint invalidation

- **Existing local research environment preserved unchanged:** `.venv/bin/python` Python `3.13.7` with `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `lifelines==0.30.3` and `pytest==9.2.0`. It is not the Kaggle native runtime profile and was not modified. The isolated local CPU recovery environment (`experiments/local/m8b/venv_cpu`, scikit-survival `0.28.0`, catboost `1.2.10`) is also unchanged.
- **Scientific scope preserved:** no candidate scientific configuration, feature definition, pseudo-target rule, model hyperparameter, frozen fold/fingerprint, stage authorization gate, blocked-model rule or accepted K01–K03/M1–M8A evidence was changed.
- **Checkpoint/bundle invalidation:** the locked config SHA-256 changes with the new runtime profile; clean and robustness checkpoints now additionally store and require explicit `runtime_profile_id` and `runtime_profile_version`. Checkpoints/bundles from prior profiles (M8B.1/M8B.1a) are rejected loudly and must be recomputed under the new profile; Stage B rejects preflight bundles lacking current profile identity and successful fresh-process/CUDA tensor diagnostics.

## 6. Local verification and updated artifact hashes

- **Regression tests:** full regression suite: 205 passed, 0 failed, 0 skipped (pytest 125.24 s; GNU wall 125.64 s; max RSS 265,664 KiB; CPU-only; 8/8 isolated CPU synthetic adapter smoke PASS)
- Tests cover config-lock/mutation guards (including native package reinstall protection, profile ID/version, torch suffix policy, T4 contract, fresh diagnostics required), strict separate distribution vs imported module version checks, torch base/suffix failures, CPU/no-CUDA failure, fake T4 tensor execution pass/failure, real local fresh-process diagnostics against available local packages, preflight gate profile/fresh diagnostics/CUDA-tensor enforcement, checkpoint runtime-profile invalidation, notebook policy (subprocess allowed only without shell execution; no install/download/base64/zip/exec), deterministic regeneration and report/manifest preservation.

| Artifact | SHA-256 |
|---|---|
| `configs/m8b_gpu_research.json` | `c5c0ccaa344cfaca3fde9fda85c78dc8e675307e88dd628911d4cc5214a29cf7` |
| `notebooks/research/m8b_gpu_foundation_screening.ipynb` | `d34b561cfb5ca0c6a86d7b6ecf017aeab264e6e35f73798037f7bdd03406ea2d` |
| `notebooks/research/m8b_gpu_preflight.ipynb` | `32b72e5e6adfc42178f77bc9840d473edcc1986c25f380f73264e7ce1d10b1a5` |
| `reports/m8b_gpu_dependency_manifest.json` | `d23ec800f693a1e8bfb1ec7c4a5638d1261217fc88efb3224c6c7b0d1ab03b34` |
| `reports/m8b_gpu_foundation_screening_notebook_provenance.json` | `74b0776351ed1a19d6dee3740b9b4219f65c2c0a60b45137a3b732b1ec019e2e` |
| `reports/m8b_gpu_preflight_notebook_provenance.json` | `78766fac9f1317a95ced6e1329f589cad49e873d50856555a9783f035a518025` |
| `reports/m8b_kaggle_input_manifest.json` | `eb2bdb35b2a18c5ac07009e23926f10b1772cddfce7b2a509378089d866e962a` |
| `reports/m8b_model_provenance_registry.json` | `967e69ba4d29f1e2ad4f6858bc6102a9695028ada55436a8246d050542a83196` |

## 7. Exact Owner Kaggle setup instructions

1. Use a private Kaggle notebook with a **GPU runtime** (NVIDIA Tesla T4 compatible; Python 3.13 native profile), **internet disabled**, and attach approved checkpoints privately under `/kaggle/input/m8b-approved-models` (or set `M8B_MODEL_ROOT`). Attach competition training data at exact default `/kaggle/input/competitions/novartis-breastcancer` (or set `M8B_DATA_ROOT`).
2. **Do not replace native packages.** Do not add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch` or other native pins to Kaggle Install dependencies. Confirm the native environment provides Python 3.13, `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`.
3. In Kaggle Notebook Settings -> **Install dependencies**, enter only the additional requirements:

```text
mitra-finetune==0.3.0
autogluon.tabular[mitra]==1.6.4
tabarena==0.1.0
tabicl==2.2.1
lifelines==0.30.3
```

4. Run `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom in a fresh kernel. Verify distribution metadata and imported module versions print separately; `torch` base `2.11.0` and suffix `+cu130` match; CUDA tensor execution passes; fresh-process import diagnostics return PASS; Tesla T4 capability is accepted without BF16/FlashAttention; checkpoints hashes pass; synthetic preflight passes. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and `.sha256`; keep private.
5. Run `notebooks/research/m8b_gpu_foundation_screening.ipynb` with the newly generated Stage A preflight bundle/sidecar (same working directory or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`), default phase `stage_b_screen`. Delete or ignore old pre-M8B.1b checkpoints in `/kaggle/working/m8b_results/checkpoints`—the preflight gate and checkpoint profile identity reject incompatible checkpoints; use a clean results directory. Return aggregate Stage B bundle for Architect review.
6. Run Stage C only after explicit Architect/Owner authorization following Stage B review (`M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE`), and Stage D only after explicit authorization with complete Stage C clean checkpoints (`M8B_STAGE_D_AUTHORIZED=1` plus reference). Never submit research notebooks to leaderboard; no submission file is generated.

## 8. Unresolved GPU risks and limitations

- Local host has no CUDA GPU: actual Kaggle native image behavior, CUDA execution, runtime/memory figures and candidate scores remain unverified locally until Owner runs Stage A preflight and Stage B. The earlier Tesla T4 fresh-subprocess observation is external, not local validation.
- If Kaggle's native image differs from the proposed profile (Python version, native package version, CUDA build suffix, or if Kaggle Install dependencies attempts to replace a native package), strict startup verification will fail loudly; do not bypass or overlay native packages—escalate for a new locked runtime profile.
- Additional dependencies pull a large transitive tree (including `ray`, `pyarrow`, `transformers`, `tokenizers`, `autogluon.core[ray]`, etc.). Metadata resolution was clean, but Kaggle's installer behavior and runtime import footprint must be confirmed by the fresh-process diagnostics and preflight on the actual GPU image.
- `tabarena` and `tabicl` do not expose top-level `__version__`; their version verification relies on installed distribution metadata plus successful import. Torch CUDA suffix/version must match the native image exactly.
- Existing checkpoints from M8B.1/M8B.1a are intentionally incompatible and must be recomputed; no pre-M8B.1b checkpoint or preflight bundle may be reused.
- **Recommended next action:** Architect review of M8B.1b commit and report; Owner manual Stage A preflight on Kaggle with the exact additional dependency list, then Stage B with the new preflight bundle; return for review before Stage C/D; no autonomous M9 or deployment advance.
