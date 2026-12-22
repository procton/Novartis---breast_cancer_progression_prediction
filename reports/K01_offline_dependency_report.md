# K01 — Offline dependency compatibility report (K01.1 Kaggle environment alignment)

Date: 2026-12-22
Scope: human-readable plain-Python K01.2 notebook (`notebooks/k01_ecog_calibration.ipynb`, with direct library imports and no dependency diagnostics/version checks) and local inference CLI for locked candidate B_ECOG (Ridge Cox, `clinical_baseline + ecog`).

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
- `scipy` (direct import)
- `lifelines` (direct import and `lifelines.CoxPHFitter` inside the exported authoritative `fit_cox_model`)

`xgboost`, `xgboost-cpu`, GPU libraries, `torch`, `tensorflow` and `scikit-learn` are **not** required or imported by the K01 notebook. The K01 fit/predict path is CPU-only. The notebook contains plain authoritative source definitions with inspectable provenance and no encoded/compressed payloads or runtime reconstruction.

## Dependencies required in Kaggle's "Install dependencies" section

Configure these packages in Kaggle Notebook Settings → **Install dependencies** (exact local-parity reference pins):

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
lifelines==0.30.3
```

Notes:

- `lifelines` is the additional dependency beyond the standard Kaggle numeric stack; the pinned set above matches the authoritative local parity environment.
- `lifelines==0.30.3` metadata requires `pandas<3.0,>=2.1`, so pinning `pandas==2.3.3` avoids a version mismatch; `scipy==1.18.1` and `numpy==2.5.5` are compatible with the local environment.
- No custom wheelhouse, no offline wheel bundle and no runtime installation are needed or present; dependencies are supplied solely through Kaggle's "Install dependencies" mechanism.
- There is no separate Runtime dependency diagnostics section. Section 1 imports required libraries directly (`import numpy as np`, `import pandas as pd`, `import scipy`, `import lifelines`) with no versions, checks, comparisons or warnings. No packages are installed at runtime (Owner-directed follow-up; no `!pip install` commands added).

## Verified environments and evidence

### Authoritative local parity environment

- Python `3.13.7`
- `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `lifelines==0.30.3`
- Regenerated K01.2 human-readable notebook execution and three-way parity (local authoritative pipeline vs archived K01.1 notebook vs K01.2 readable notebook, latest direct-import/no-diagnostics version): **PASS** — raw feature values max abs diff 0.0, missingness masks exact, encoded 39 features max abs diff 0.0, 39 model parameters max abs diff 0.0, predictions max abs diff 0.0, identical ranks/Spearman 1.0, identical submission ID order, 37-row synthetic fixture max abs diff 0.0 across all pairs.
- Local production fit + inference smoke: ~2.4 s wall, peak RSS ~163 MiB.

### Additional cross-version functional check (not exact parity, not Kaggle)

Clean Python `3.12.12` virtual environment with only the minimum runtime dependency families:

- `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `lifelines==0.30.0` (transitive `autograd`, `autograd-gamma`, `formulaic`, `interface-meta`, `matplotlib`).

Observed: notebook executed end-to-end, converged, generated finite positive predictions and passed submission validation. This is a functional smoke test only; the `lifelines 0.30.0` metadata declares `pandas<3.0` while pandas 3.1.2 was installed, reinforcing the recommendation to use the pinned Kaggle dependency set above.

| Item | Definitive Kaggle contract | Actually verified here |
|---|---|---|
| Internet | Prohibited; no network calls | Notebook contains no network calls; no runtime installer |
| Data root | `/kaggle/input/competitions/novartis-breastcancer` | Default string/contract tested; local parity uses `K01_DATA_ROOT` override |
| Notebook source | Plain human-readable Python cells, 9 sections | Verified: no encoded/compressed payloads, runtime reconstruction or local-project imports; direct imports without versions |
| Directory structure | Identical to local `data/` | Local `data/` structure verified; notebook validates required files/dirs dynamically |
| Dependencies | Kaggle "Install dependencies" section | Local pinned env exact parity; clean Python 3.12 functional smoke only |
| Wheelhouses / offline bundles | Unnecessary; not present | No wheelhouse/offline-bundle code present in notebook |
| `lifelines` availability | Supplied via Install dependencies | Verified locally in both Python 3.13 and 3.12 envs; **actual Kaggle runtime not verified** |
| `xgboost` / GPU | Not required | Intentionally not imported |
| Runtime | 9-hour competition limit | Local fit+inference seconds; actual Kaggle runtime unverified |

**No claim of actual Kaggle environment verification is made until the Owner executes the notebook there.**

## Operational stop condition

If the Owner's Kaggle execution reports a missing dependency, diagnostic failure, import failure, non-convergence or submission validation failure: stop, preserve the diagnostic output and aggregate execution details (no patient rows), and report to the Architect/Owner. Configure dependencies only through Kaggle's "Install dependencies" section; do not add wheelhouse logic, do not access the internet and do not modify the locked model/features/preprocessing or substitute another model.
