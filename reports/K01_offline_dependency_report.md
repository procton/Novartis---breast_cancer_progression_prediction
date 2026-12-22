# K01 — Offline dependency compatibility report

Date: 2026-12-22
Scope: code-only K01 notebook (`notebooks/k01_ecog_calibration.ipynb`) and local inference CLI for locked candidate B_ECOG (Ridge Cox, `clinical_baseline + ecog`).

## Minimum runtime imports used by the notebook

The notebook intentionally imports only:

- Python standard library (`base64`, `hashlib`, `json`, `os`, `pathlib`, `shutil`, `subprocess`, `sys`, `tempfile`, `zlib`, etc.)
- `numpy`
- `pandas`
- `scipy`
- `lifelines` (specifically `lifelines.CoxPHFitter` via the bundled authoritative `models.py`)

Research/modeling-only dependencies such as `xgboost`, `xgboost-cpu`, GPU libraries, `torch`, `tensorflow` and `scikit-learn` are **not** required or imported by the K01 notebook. The K01 fit/predict path is CPU-only and does not need a GPU.

## Verified local environment (authoritative parity environment)

- Python `3.13.7`
- `numpy==2.5.5`
- `pandas==2.3.3`
- `scipy==1.18.1`
- `lifelines==0.30.3`
- Local notebook cell execution and local-vs-notebook parity: **PASS**, with raw feature values exact (max abs diff 0.0), missingness masks exact, encoded feature values max abs diff 0.0, model parameter max abs diff 0.0, prediction max abs diff 0.0, identical prediction ranks, identical submission file IDs/order, and a 37-row dynamic synthetic inference fixture max abs diff 0.0.
- Local production fit + inference smoke test: ~2.4 s wall, peak RSS ~163 MiB (measured on the local host).

## Additional cross-version functional compatibility check

A clean Python `3.12.12` virtual environment was created and installed with only the minimum runtime dependency families; the notebook was executed unchanged with internet-independent embedded source code and real local training/test files:

- `numpy==2.5.5`
- `pandas==3.1.2`
- `scipy==1.18.1`
- `lifelines==0.30.0`
- Transitive pure-Python dependencies installed by `lifelines`: `autograd`, `autograd-gamma`, `formulaic`, `interface-meta`, `matplotlib`.

Observed result: the notebook executed end-to-end, fitted the locked B_ECOG model convergently, generated finite positive predictions for the dynamic test cohort, wrote a valid submission file and printed the aggregate summary. This is a **functional smoke test**, not a claim of exact local-parity or Kaggle verification. Note: `lifelines==0.30.0` metadata declares `pandas<3.0,>=2.1`, while the clean Python 3.12 environment resolved `pandas==3.1.2`; execution succeeded, but this version mismatch reinforces that actual Kaggle compatibility must be verified by the Owner's manual execution.

## Expected versus actually verified Kaggle compatibility

| Item | Expected on Kaggle | Actually verified here |
|---|---|---|
| Python | Kaggle default Python 3.12 image | Local Python 3.13.7 (exact parity) and clean Python 3.12.12 (functional smoke only) |
| `numpy`, `pandas`, `scipy` | Expected preinstalled in Kaggle base image | Preinstalled/verified in local environments only |
| `lifelines` | May or may not be preinstalled in the current Kaggle base image | Verified locally in both clean environments; **not verified on Kaggle** |
| `xgboost` / GPU | Not required | Notebook deliberately does not import them |
| Internet access | Disabled during competition execution | Notebook makes no network calls and does not attempt internet installation |
| Runtime budget | Competition allows up to 9 hours | Local production fit+inference is seconds; actual Kaggle runtime not yet measured |

**No claim of actual Kaggle environment verification is made until the Owner executes the notebook there.**

## Offline dependency fallback mechanism (Owner authorization required)

The notebook begins with a dependency check. If `numpy`, `pandas`, `scipy` and `lifelines` import successfully, no installation occurs. If one is missing (most likely `lifelines`), the notebook:

1. Checks for an Owner-approved local wheelhouse directory at `K01_OFFLINE_WHEEL_DIR` or default `/kaggle/input/k01-offline-wheels`.
2. If present, runs only an offline install command (`python -m pip install --no-index --find-links <wheelhouse> <missing packages>`), with no internet lookup.
3. If absent, fails loudly with an actionable message; it does not attempt network installation or substitute another algorithm/model.

No external wheelhouse dataset has been adopted, downloaded into the repository, or attached to a Kaggle notebook by this milestone. If the current Kaggle image lacks `lifelines`, the Owner/Architect must explicitly authorize a compliant offline wheelhouse (e.g., a private/approved Kaggle input dataset containing compatible `lifelines` and required transitive wheels for Kaggle's Python version, respecting competition rules and licensing, especially any sponsor internal business-use constraints). The required likely wheel set is `lifelines` plus any missing transitive packages (`autograd`, `autograd-gamma`, `formulaic`, `interface-meta`, `matplotlib`; `numpy`/`pandas`/`scipy` only if absent), matched to Kaggle's Python ABI/version. Do not use public external datasets without documented eligibility, licensing, provenance, overlap/leakage assessment and Owner approval.

## Operational stop condition

If the Owner's Kaggle execution reports a missing dependency, incompatible package error, failed convergence or submission validation failure: stop, preserve the error message and runtime environment details (aggregate/technical only, no patient rows), and report to the Architect/Owner. Do not modify the model configuration, feature blocks, preprocessing policy, or attempt internet installation.
