# K01 — Offline dependency compatibility report (K01 Plan B: pure NumPy/SciPy Cox)

Date: 2026-12-22
Scope: human-readable plain-Python K01.2 notebook (`notebooks/k01_ecog_calibration.ipynb`, with direct imports of `numpy`/`pandas`/`scipy` only and no dependency diagnostics/version checks) and local inference CLI for locked candidate B_ECOG (pure NumPy/SciPy Efron Ridge Cox, `clinical_baseline + ecog`, no lifelines/autograd-gamma dependency).

## Definitive Kaggle execution environment (permanent)

Per Owner/Architect K01.1 authority, the Kaggle runtime contract is:

1. **Internet access is prohibited.**
2. **Competition data root:** `/kaggle/input/competitions/novartis-breastcancer`.
3. Its directory structure is identical to the local repository's `data/` directory (`train.csv`, `test.csv`, `train/` and `test/` with the eight supplementary table pairs).
4. **Dependencies are configured through Kaggle's "Install dependencies" section.**
5. **Custom wheelhouses and offline wheel bundles are unnecessary.**

The generated notebook defaults to that exact competition data root. Local runs preserve configurable local data paths via `K01_DATA_ROOT` (and optional `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH`). The notebook contains **no runtime pip installation commands and no wheelhouse/dependency-bundle management**; it makes no network calls. If a required package is unavailable, it stops with an actionable error instructing configuration in Kaggle's "Install dependencies" section.

## Minimum runtime imports used by the notebook

The notebook imports only:

- Python standard library (`hashlib`, `json`, `math`, `os`, `pathlib`, `re`, `warnings`, `dataclasses`, `copy`, `typing`, etc.; no `base64`, `zlib`, `subprocess` or temp-module logic)
- `numpy` (direct import as `np`)
- `pandas` (direct import as `pd`)
- `scipy` (direct import; `from scipy.linalg import solve` for the pure Cox Newton step)

`lifelines`, `autograd-gamma`, `xgboost`, `xgboost-cpu`, GPU libraries, `torch`, `tensorflow` and `scikit-learn` are **not** required or imported by the K01 notebook. The K01 Cox solver is the authoritative pure NumPy/SciPy implementation `src/novartis_pfs/modeling/cox_numpy.py`; the fit/predict path is CPU-only. The notebook contains plain authoritative source definitions with inspectable provenance and no encoded/compressed payloads or runtime reconstruction.

## Dependencies required in Kaggle's "Install dependencies" section

Configure these packages in Kaggle Notebook Settings → **Install dependencies** (exact local-parity reference pins):

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
```

Notes:

- Only the numeric stack is needed; `lifelines` and its `autograd-gamma` source build dependency are intentionally removed from the notebook runtime and K01 Cox model path.
- K01 Cox fitting uses the pure NumPy/SciPy Efron Ridge Cox implementation (`cox_numpy.py`); the local repository still uses pinned `lifelines==0.30.3` only for the M3 official metric reference and historical M4/M5 validation evidence, not in the Kaggle notebook.
- No custom wheelhouse, no offline wheel bundle and no runtime installation are needed or present; dependencies are supplied solely through Kaggle's "Install dependencies" mechanism.
- There is no separate Runtime dependency diagnostics section. Section 1 imports required libraries directly (`import numpy as np`, `import pandas as pd`, `import scipy`, `from scipy.linalg import solve`) with no versions, checks, comparisons or warnings. No packages are installed at runtime (no `!pip install` commands added).

## Verified environments and evidence

### Authoritative local parity environment

- Python `3.13.7`
- `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1` (lifelines only in local validation environment, not notebook)
- Regenerated K01.2 human-readable notebook execution and three-way parity (local pure pipeline vs archived K01.1 lifelines notebook vs K01.2 pure readable notebook): **PASS** — raw feature values/missingness masks/encoded 39 features max abs diff 0.0; local-vs-new pure parameters/predictions max abs diff 0.0; archived-lifelines-vs-pure parameters max abs diff 4.79e-16, predictions 3.89e-15 (relative 5.38e-15); identical ranks/Spearman 1.0; identical submission ID order; 37-row synthetic fixture max abs diff 7.33e-15 vs archived and 0.0 local-vs-new.
- Local production fit + inference smoke: ~2.4 s wall, peak RSS ~163 MiB.

| Item | Definitive Kaggle contract | Actually verified here |
|---|---|---|
| Internet | Prohibited; no network calls | Notebook contains no network calls; no runtime installer |
| Data root | `/kaggle/input/competitions/novartis-breastcancer` | Default string/contract tested; local parity uses `K01_DATA_ROOT` override |
| Notebook source | Plain human-readable Python cells, 9 sections | Verified: no encoded/compressed payloads, runtime reconstruction or local-project imports; direct imports without versions |
| Directory structure | Identical to local `data/` | Local `data/` structure verified; notebook validates required files/dirs dynamically |
| Dependencies | Kaggle "Install dependencies" section: numpy/pandas/scipy | Local pinned env exact/tolerance parity; actual Kaggle runtime unverified |
| Wheelhouses / offline bundles | Unnecessary; not present | No wheelhouse/offline-bundle code present in notebook |
| `lifelines` / `autograd-gamma` | Not used | Intentionally absent from K01 notebook/model path; local validation metric retains pinned lifelines |
| `xgboost` / GPU | Not required | Intentionally not imported |
| Runtime | 9-hour competition limit | Local fit+inference seconds; actual Kaggle runtime unverified |

**No claim of actual Kaggle environment verification is made until the Owner executes the notebook there.**

## Operational stop condition

If the Owner's Kaggle execution reports a missing dependency, diagnostic failure, import failure, non-convergence or submission validation failure: stop, preserve the diagnostic output and aggregate execution details (no patient rows), and report to the Architect/Owner. Configure dependencies only through Kaggle's "Install dependencies" section; do not add wheelhouse logic, do not access the internet and do not modify the locked model/features/preprocessing or substitute another model.
