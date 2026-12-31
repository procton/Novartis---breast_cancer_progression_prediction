# M34A.1 — Manual Kaggle Runtime Preflight Instructions

**Final principal status:** `M34A_1_READY_FOR_KAGGLE_DISCOVERY`
**Notebook:** `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb`
**Notebook SHA-256:** `de97905ae0b49a4f782f5f3f251ef088c9a90869b99ed190816f35e5ac7f7665`

## 1. What to run and where

- Open the private repository in an Owner-controlled Kaggle notebook environment or import `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb` as a **research diagnostic** notebook.
- Do not generate or run K07; this notebook never trains on competition data, never loads competition patient tables, and never creates `submission.csv`.
- Output JSON: `/kaggle/working/m34a_1_runtime_diagnostic.json`. Copy back the aggregate terminal summary and that JSON for Architect review.

## 2. Exact Kaggle settings

- Accelerator: **None / CPU only**. CUDA must be unavailable/not used.
- Internet: **Disabled**.
- Kaggle `Install dependencies`: **leave completely empty**. Never add packages in the Kaggle UI; this notebook's authorized M34A-EX-01 controlled offline mechanism is the only conditional package path.
- Native base libraries must remain unchanged: Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.6.0, PyTorch 2.11.0+cpu (actual runtime is discovered dynamically; do not assume unchanged).
- Use a fresh Kaggle CPU session for each pass; do not commit outputs, model files or Kaggle datasets to Git.

## 3. Attach exactly these resources

| Resource | Direct URL | Required files / identity | Current expected identity |
|---|---|---|---|
| A — SurvivalPFN offline dataset | https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline | `survivalpfn_v0.1.pt`; `survivalpfn/**/*.py` including `survivalpfn/survival_estimator.py`; `LICENSE`/`README` if present | checkpoint survivalpfn_v0.1.pt, 75435990 bytes, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`; upstream source commit `cbf857878f4bed0116d6a724282fdcad52662ffd` |
| B — TabPFN offline wheels | https://www.kaggle.com/datasets/prvsiyan/tabpfn-offline-wheels | exact six `.whl` files listed; no extra `.whl` files | `tabpfn-10.5.0-py3-none-any.whl` SHA-256 `4144aff973fcf28311469a71719e6b42461a95021a3e5ff28cad396ba420dd5a`<br>`skrub-0.10.1-py3-none-any.whl` SHA-256 `553c6f9b19a2cb97bba776a28255e7e024e77d4f50d7c6c70b4805f4e668a3cc`<br>`pydantic_settings-2.16.4-py3-none-any.whl` SHA-256 `4847e7bee4579e8cc3c74beb22e462807270811e6aaadb4d07271a481e9daa75`<br>`einops-0.8.2-py3-none-any.whl` SHA-256 `54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193`<br>`pydot-4.0.1-py3-none-any.whl` SHA-256 `869c0efadd2708c0be1f916eb669f3d664ca684bc57ffb7ecc08e70d5e93fee6`<br>`python_dotenv-1.2.4-py3-none-any.whl` SHA-256 `42269a8a5b3fd54ffa6f3d84b18abed50064717576b4ecf03dc4a55d8aa04fdc` |
| C — TabPFN v2 models | https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models/Other/default/1 | `tabpfn-v2-classifier.ckpt` and `tabpfn-v2-regressor.ckpt` only | classifier 29016968 bytes SHA-256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`; regressor 44390977 bytes SHA-256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` (public metadata candidates; verify at discovery) |

- Do **not** attach any other model, wheel, dataset or credential. Do not attach the competition data: this diagnostic does not inspect or parse competition patient files.
- If Kaggle displays different filenames, sizes or hashes than the expected manifest, do not force verified execution: the notebook will remain in `MODE_DISCOVERY` and report the mismatch for a versioned manifest update.

## 4. Two-pass execution behavior

- **MODE_DISCOVERY** (automatic default when assets are missing, mismatched, duplicated, ambiguous, unsafe, or dependency resolution incomplete): read-only discovery, SHA-256 hashing, wheel metadata inspection, dependency classification and diagnostic JSON; no package install, no checkpoint loading, no estimator inference. On an empty or incomplete attachment session, expect this mode.
- **MODE_VERIFIED_RUNTIME** (automatic only when all approved asset identity, license, security, dependency and Owner authorization gates pass): controlled offline installation from the exact allowlisted wheels into `/kaggle/working/m34a_1_site_packages` using `python -m pip install --no-index --no-deps --no-cache-dir --disable-pip-version-check --target <dir> <verified_wheel>`, native integrity re-check, then synthetic inference only for TabPFN classifier, TabPFN regressor and SurvivalPFN. Never uses a user-editable mode switch.
- If discovery establishes unknown/mismatched file identities, return the diagnostic JSON, update the locked config manifest in a versioned commit, then rerun the regenerated notebook for verified runtime.

## 5. What the notebook prints and writes

- Concise terminal lines prefixed `M34A.1_` summarizing native runtime, discovery counts, wheel/dependency inspection, gates, mode, individual estimator status, combined smoke and report path (aggregate only; no patient identifiers).
- `/kaggle/working/m34a_1_runtime_diagnostic.json` containing runtime profile, asset inventory/hashes, dependency compatibility/license/security qualification, native environment integrity, individual/combined estimator results, runtime/memory and blockers.
- Never creates `submission.csv`; never stores competition predictions; never accesses the internet.

## 6. Expected runtime

- Discovery mode on empty/missing attachments: seconds to ~1 minute (runtime probes/imports + hashing attached files).
- Verified mode: synthetic inference is small (fixed synthetic fixtures); TabPFN checkpoint loading/CPU inference may take several minutes depending on Kaggle CPU allocation; SurvivalPFN actual local synthetic probe took ~1.8 s wall in the existing isolated CPU environment. Original competitive reference reported ~42 minutes for full training/inference, but this diagnostic never runs that full training.

## 7. Stop / escalation conditions

- Stop and return diagnostics if any asset is missing/mismatched/ambiguous, a wheel has unsafe content, a protected native package changes, dependency resolution is incomplete, license attribution requirements are not understood, or synthetic inference fails.
- Do not install anything globally, do not run pip install manually, do not modify native Kaggle libraries, do not share public posts/forums, do not contact resource providers or organizers, and do not generate K07 or submission files. Stop after M34A.1 and await Architect review.
