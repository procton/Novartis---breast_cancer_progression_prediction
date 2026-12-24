# M8B.1c — Automatic Approved-Model Asset Resolution

Date: 2026-12-24
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner manual Kaggle execution**
Starting checkpoint: `921e6b68eb01696b8ed83421b034b48ea178e5cf` (M8B.1b)
Locked configuration: `configs/m8b_gpu_research.json` SHA-256 `6a08c1f305230bd0a9a51f12980697bf3938048bd5244f148f1751de80b66f16`
Runtime profile preserved: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0

K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion. No Kaggle notebook was executed by the Executor, no submission was created/uploaded, no hidden test/confirmation partition was accessed, no model was downloaded, and no M9/deployment advancement occurred.

## 1. Observed Kaggle environment and correction

- **Observed environment:** the Owner attached the approved pretrained models as a private Kaggle dataset mounted at `/kaggle/input/datasets/procton/m8b-approved-models`. Kaggle's file layout did not match the previously expected directory structure, and a manual symbolic-link workaround was needed to verify all three checkpoint files.
- **Required correction implemented:** both research notebooks now automatically resolve the locked approved model files recursively from `/kaggle/input/datasets/procton/m8b-approved-models` (flattened or nested layouts), verify locked size/SHA-256, and construct the canonical symlink-only workspace at `/kaggle/working/m8b-approved-models` before model initialization. The Owner can attach the existing private dataset and run either notebook top-to-bottom without manual path configuration or symlink creation.
- **Preserved prior work:** the M8B.1a scientific integrity/preflight corrections and M8B.1b Kaggle-native runtime profile/dependency verification remain unchanged and active; all scientific configurations, validation partitions, security restrictions, model hyperparameters and Stage C/D authorization gates are preserved.

## 2. Source directory, canonical workspace and environment overrides

- **Default source directory (read-only):** `/kaggle/input/datasets/procton/m8b-approved-models`
- **Source override environment variable:** `M8B_MODEL_SOURCE_ROOT` — explicit override for alternative attachment locations and local development.
- **Default canonical workspace:** `/kaggle/working/m8b-approved-models`
- **Workspace override environment variable:** `M8B_MODEL_WORKSPACE_ROOT` — local-development override for the writable symlink workspace.
- **Canonical environment assignment:** both notebooks set `os.environ["M8B_MODEL_ROOT"]` to the resolved canonical workspace root (default `/kaggle/working/m8b-approved-models`), then set `MODEL_ROOT = Path(os.environ["M8B_MODEL_ROOT"])`. No notebook edits or manual symlinks are required.
- **Canonical layout:** `/kaggle/working/m8b-approved-models/mitra-v2/model.safetensors`, `/kaggle/working/m8b-approved-models/mitra-v2/config.json`, `/kaggle/working/m8b-approved-models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt`. All three entries are symbolic links to the verified original files in the read-only source directory; model files are never duplicated or downloaded.

## 3. Locked approved model file manifest (authoritative source: `asset_pins`)

| Role | Filename | Expected bytes | SHA-256 | Canonical workspace relative path |
|---|---|---:|---|---|
| mitra_v2 checkpoint | `model.safetensors` | 306776952 | `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c` | `mitra-v2/model.safetensors` |
| mitra_v2 config | `config.json` | 84 | `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6` | `mitra-v2/config.json` |
| tabicl_v2 checkpoint | `tabicl-regressor-v2-20260212.ckpt` | 114324594 | `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` | `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` |

The implementation reads expected filenames/sizes/SHA-256 directly from the locked configuration `asset_pins` manifest; no independently maintained checksum constants are duplicated in resolution code or notebooks.

## 4. Automatic resolution algorithm and safety rules

- **Before model initialization:** each notebook's runtime verification cell calls `prepare_model_asset_workspace(...)` after resolving source/workspace roots and before any preflight/adapter/model initialization. The canonical `MODEL_ROOT` passed to adapter/checkpoint verification is the workspace root containing verified symlinks.
- **Recursive discovery:** scans the source directory recursively (deterministic sorted order, no symlink-directory following) and considers files whose basename matches the locked approved filenames only. Flattened layout (`model.safetensors`, `config.json`, `tabicl-regressor-v2-20260212.ckpt` at source root), nested/mixed layout, and already-canonical nested source layout are all supported.
- **Strict selection:** each candidate must match the locked expected byte size and SHA-256 (`verify_checkpoint_file`). Missing files, file-size mismatch, SHA-256 mismatch, any invalid candidate and more than one verified matching file (ambiguous duplicate) fail loudly with actionable messages; no file is silently selected.
- **Symlink-only workspace:** creates `mitra-v2/` and `tabicl-v2/` directories and absolute symbolic links to the verified original source files. Existing destination symlinks are reused only after verifying the link resolves to the expected verified original file and the content still matches locked size/SHA-256. Broken symlinks, symlinks pointing elsewhere, or regular files/directories occupying a canonical destination path are rejected as conflicts; nothing is overwritten.
- **Read-only source protection:** source directory is never modified (never written to), and a workspace path overlapping the source directory is rejected. Idempotent repeated execution in the same session reuses verified links (`reused_verified_symlink`) with no source modification or duplication.
- **Blocked/no-download policy:** only the approved Mitra-v2 and TabICLv2 assets are resolved. Blocked model families (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) are never attached, discovered for execution or loaded. Runtime package installation/downloading and internet access remain prohibited; checkpoint verification is never disabled.
- **Bundle/gate evidence:** Stage A preflight records the full resolution result (`status`, source/workspace roots, three verified symlink records/actions, source unmodified, blocked assets ignored, symlink-only) in the result bundle runtime environment. Stage B gate requires successful resolution metadata with all three verified symlinks/actions in the Stage A preflight bundle.

## 5. Regression verification

- **Full local regression suite:** full regression suite: 212 passed, 0 failed, 0 skipped (pytest 125.87 s; GNU wall 126.26 s; max RSS 263,540 KiB; CPU-only; 8/8 isolated CPU synthetic adapter smoke PASS)
- **Required M8B.1c regression coverage added:** flattened asset directory; nested asset directory; already-correct directory structure; missing asset; incorrect file size; incorrect SHA-256; ambiguous matching files; conflicting symbolic links (and conflicting regular destination); repeated execution in the same session with link reuse; environment-variable overrides for source and workspace; source-directory immutability; blocked-family files ignored; workspace-overlaps-source rejection.
- **Notebook regenerated and checked:** deterministic plain-Python generation; policy scan; provenance source/hash/cell mapping; both notebooks call `resolve_model_source_root`, `resolve_model_workspace_root`, `prepare_model_asset_workspace`, set `M8B_MODEL_ROOT` and `MODEL_ROOT = Path(os.environ["M8B_MODEL_ROOT"])`, and have no manual symlink/config-edit requirement.
- No scientific candidate/feature/hyperparameter/frozen-fold/stage-gate changes; local `.venv` and isolated CPU environment unchanged; M8B.1a/M8B.1b evidence preserved unchanged.

| Artifact | SHA-256 |
|---|---|
| `configs/m8b_gpu_research.json` | `6a08c1f305230bd0a9a51f12980697bf3938048bd5244f148f1751de80b66f16` |
| `notebooks/research/m8b_gpu_foundation_screening.ipynb` | `bc8a10144b1822a8ded724d6eefca873286e7528c7f38a7d7cce9672a0e8fbb9` |
| `notebooks/research/m8b_gpu_preflight.ipynb` | `20f6553e8a021f0f7cd2ecdbd0e4689b38c52217c4fe5b9ceedbe3b2b9277ae4` |
| `reports/M8B_1b_kaggle_native_runtime_alignment.md` | `7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5` |
| `reports/m8b_gpu_dependency_manifest.json` | `1e05b7cda460d31f464349cb7fc4f26df4c0d3342e0c87ac7c9f4a556bd30a67` |
| `reports/m8b_gpu_foundation_screening_notebook_provenance.json` | `859c543b979bc856adf31ac41088f755af55e0b10a18c1333765249d728f04fd` |
| `reports/m8b_gpu_preflight_notebook_provenance.json` | `52f00c0b2272565a48ed080792f849bda3a20032d79cd9ae642a2611daa02449` |
| `reports/m8b_kaggle_input_manifest.json` | `94c8c207fe972473a597022a5f214a910cd53e799cb5f6fb515ed54d5fda8581` |
| `reports/m8b_model_provenance_registry.json` | `64bb8bebf3a4b40bc41262c315dff39495360ef1ea67fa9903cabb9f2784d8af` |

## 6. Owner execution instructions

1. Attach the existing private approved-model dataset (never public) so it mounts at the default `/kaggle/input/datasets/procton/m8b-approved-models`; flattened or nested file layout is automatically supported. For an alternative mount/local development, set `M8B_MODEL_SOURCE_ROOT`; for a custom local writable workspace set `M8B_MODEL_WORKSPACE_ROOT`.
2. Do not create manual symbolic links or edit paths. Before model initialization each notebook automatically resolves and verifies the three locked files and creates/reuses `/kaggle/working/m8b-approved-models/mitra-v2/model.safetensors`, `/kaggle/working/m8b-approved-models/mitra-v2/config.json`, and `/kaggle/working/m8b-approved-models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt`; `os.environ['M8B_MODEL_ROOT']` and `MODEL_ROOT` are then set automatically.
3. Keep the M8B.1b native Kaggle dependency setup unchanged: do not replace native packages; configure only `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3` in Kaggle Install dependencies; run private GPU runtime with internet disabled.
4. Run `notebooks/research/m8b_gpu_preflight.ipynb` top-to-bottom. Confirm automatic model-asset resolution prints PASS with three verified symlinks and source unmodified; then confirm runtime/CUDA/fresh-process diagnostics, checkpoint hashes, synthetic checks and measured resource estimate. Download preflight bundle and sidecar; keep private.
5. Run `notebooks/research/m8b_gpu_foundation_screening.ipynb` top-to-bottom with the newly generated preflight bundle (default same working directory or `M8B_PREFLIGHT_BUNDLE_PATH`/`M8B_PREFLIGHT_CHECKSUM_PATH`); default Stage B screening runs only after the gate validates current runtime profile, fresh diagnostics, CUDA tensor execution and automatic asset-resolution evidence. Use a clean results directory for current-profile checkpoints. Return Stage B bundle for Architect review; Stage C/D require explicit authorization. No submission file is produced.

## 7. Limitations and unresolved risks

- Local host remains CPU-only and has no full approved model asset set; unit tests verify the resolution algorithm using small synthetic files with test-specific locked sizes/hashes, while the real Kaggle dataset layout is verified by the automatic resolution metadata and fresh diagnostics when the Owner executes Stage A preflight.
- If the private dataset contains duplicate verified copies of an approved filename (or unexpected conflicting files with the same locked filename), resolution fails loudly as required; the Owner should keep one copy of each approved file in the source dataset or point `M8B_MODEL_SOURCE_ROOT` to an unambiguous directory.
- Existing canonical destination entries must be verified symlinks or absent; a stale conflicting symlink/regular file must be removed or use a clean `M8B_MODEL_WORKSPACE_ROOT` (workspace files under `/kaggle/working` are ephemeral per session).
- Runtime/memory, GPU execution and candidate performance remain unverified locally until Owner executes the notebooks; no new scientific or submission claims are made.

## 8. Recommended next action

Architect review of this M8B.1c commit/report; Owner manually attaches the existing private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models`, runs Stage A preflight top-to-bottom without manual path/symlink changes, verifies automatic resolution/runtime/CUDA diagnostics, then runs Stage B with the new preflight bundle and returns for review before Stage C/D. No M9 or deployment advance.
