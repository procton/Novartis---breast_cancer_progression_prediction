# K03 — Offline Dependency and Kaggle Runtime Requirements

Date: 2026-12-23
Status: **COMPLETE locally; actual Kaggle environment remains unverified until Owner manual execution**

## 1. Runtime packages required for the K03 notebook

| Import module | Runtime package / pin | Role in K03 | Compatibility notes |
|---|---|---|---|
| `numpy` | `numpy==2.5.5` | Array arithmetic, tabular prefilters, ECDF normalization, pairwise-ranking optimization | Local parity Python 3.13.7; also required by `xgboost-cpu` |
| `pandas` | `pandas==2.3.3` | CSV loading, DataFrames, M5 feature construction, preprocessing tables | Local parity Python 3.13.7; available in frozen local environment and installed via Kaggle dependency configuration |
| `scipy` | `scipy==1.18.1` | `scipy.optimize.minimize` and `scipy.special.expit` used by the accepted M7 pairwise ranking implementation (component C); scientific stack dependency | Local parity Python 3.13.7; also required by `xgboost-cpu` and paired with numpy/pandas in frozen validation environment |
| `xgboost` (module) | `xgboost-cpu==3.5.0` | Native CPU XGBoost `survival:aft` (component A) and `survival:cox` (component B) training and prediction | Local parity Python 3.13.7; `xgboost-cpu==3.5.0` provides `import xgboost`; CPU build, x86_64 Linux/Windows; no GPU required |

Kaggle Notebook Settings → **Install dependencies** configuration:

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
xgboost-cpu==3.5.0
```

No additional deployment dependencies were introduced; the dependency set reuses the accepted K02 pins (the four packages above).

## 2. Notebook import and explicit diagnostics policy

- Required third-party libraries are imported directly in Section 1 of `notebooks/k03_three_family_ensemble.ipynb`: `import numpy as np`, `import pandas as pd`, `import scipy`, `import xgboost as xgb`, plus the package-specific internal imports required by the exported authoritative source (`from scipy.optimize import minimize`, `from scipy.special import expit`).
- **K03 explicit prompt requirement:** because the K03 authorization explicitly requires direct dependency imports plus explicit availability and version diagnostics, Section 1 also contains an informational diagnostics code cell (`k03-s01-dependency-diagnostics`). For each of `numpy`/`numpy`, `pandas`/`pandas`, `scipy`/`scipy`, and `xgboost-cpu`/`xgboost`, it prints one `DEPENDENCY_DIAGNOSTIC` line reporting:
  - module availability (`importlib.util.find_spec(...) is not None`),
  - distribution availability and version (`importlib.metadata.version(...)` or `PackageNotFoundError`),
  - loaded module version (`__version__` from the directly imported module),
  - pinned target version from the four-package list above.
- This diagnostics cell is informational only: it performs no runtime installation, no network access, no version-mismatch enforcement/warning, and does not modify model behavior. This is a deliberate K03-specific requirement and does **not** alter the preserved K01/K02 notebooks, which retain their earlier conventions.
- The notebook uses native XGBoost training/prediction through the authoritative K02/M7 wrappers; pairwise ranking uses the accepted NumPy/SciPy implementation. It does not require scikit-learn wrappers, scikit-survival, lifelines, autograd-gamma, PyTorch or TensorFlow.
- Internet access is prohibited for the Kaggle notebook. There are no runtime package-installation commands, no custom wheelhouse, no offline wheel bundle, no network calls, and no runtime local-project imports. The generated notebook is plain, human-readable Python in ordinary executable cells with inspectable provenance.
- Default competition data root is `/kaggle/input/competitions/novartis-breastcancer` (directory structure identical to local `data/`). Local verification overrides use `K03_DATA_ROOT`, optional `K03_INFERENCE_ROOT`, `K03_INFERENCE_SPLIT` and `K03_SUBMISSION_PATH`.
- Output path is `/kaggle/working/submission.csv` with exact header `USUBJID,prediction`, one row per dynamic `test.csv` patient, exact 16-character lowercase hex identifier strings preserved as strings, and finite numeric non-Boolean/non-complex normalized ensemble risk predictions in [0,1]. The ensemble risk is a normalized equal-weight average of three component ECDF midranks, so predictions are bounded to [0,1] and higher means greater progression risk. Boolean/complex/non-finite values remain rejected.

## 3. Compatibility verification performed locally

- Local runtime: Python 3.13.7, `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0` (`xgboost.__version__ == "3.5.0"`).
- Notebook execution in a clean Python namespace (with `novartis_pfs` unavailable to runtime imports) succeeded end-to-end; printed four `DEPENDENCY_DIAGNOSTIC` lines with `module_available=True`, `distribution_available=True`, and versions matching pins (2.5.5 / 2.3.3 / 1.18.1 / 3.5.0).
- Production fit uses all three components on the frozen 974-patient development partition only:
  - A `REF_K02_AFT_ECOG_CLEAN`: 30 raw / 39 encoded features, XGBoost CPU `survival:aft`, deterministic structure SHA-256 `082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6`;
  - B `M7_XGBCOX_ECOG_CLEAN`: 30 raw / 39 encoded features, XGBoost CPU `survival:cox`, structure SHA-256 `1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7`;
  - C `M7_RANK_TRANSFER_CLEAN`: 146 raw / 151 encoded features, `F_SHARED_TRANSFER_V2`, pairwise ranking `l2=1.0`, `max_iter=400`, coefficients fingerprint `da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763`.
- Local-vs-generated-notebook parity PASS: exact training membership, raw/encoded feature names/order/missingness/values (0.0), per-component model parameters/diagnostics/fingerprints (equal), training-reference fingerprints (equal), normalizer reference distributions (0.0), raw and ECDF-normalized component predictions (0.0, identical ranks), final ensemble predictions (0.0, identical ranks), submission ID order exact; 37-row synthetic fixture exact; row-order and batch-composition invariance exact; deterministic notebook regeneration byte-exact.
- Local production inference dry run on the six provided schema-placeholder rows produced finite normalized predictions in [0,1] and passed strict submission validation. Full frozen verification (`reports/k03_fixed_config_cv.json`, `reports/k03_robustness_results.json`) reproduced accepted M7 ensemble results exactly through the same component code path.
- No `lifelines`, `autograd-gamma`, `scikit-learn`, `scikit-survival`, `torch` or `tensorflow` are required by the K03 notebook. `lifelines` remains only a local historical metric/evidence package in the research environment; the notebook does not import or require it.

## 4. Unverified Kaggle environment items and escalation policy

- Actual Kaggle cloud environment (Python version, availability of `xgboost-cpu==3.5.0` from Kaggle's dependency installer, CPU architecture and runtime) has **not** been verified by the Executor. This is a hand-off prerequisite, not a claim of cloud compatibility.
- The Owner must configure the four dependencies through Kaggle's "Install dependencies" UI before execution. If `xgboost-cpu==3.5.0` or another pinned package is unavailable, or the kernel is not an appropriate CPU runtime, stop and escalate to the Architect; do not install packages inside the notebook, add runtime network calls, or substitute an unapproved model/dependency. The diagnostics cell is informational; failures in direct imports will stop execution loudly (no silent fallback).
- Local notebook execution is CPU-first and seconds-scale (full notebook end-to-end local run ~5–6 s including production fit and placeholder inference); actual Kaggle runtime and peak memory remain unmeasured. The notebook is code-only, self-contained, human-readable plain Python, and embeds no patient records, identifiers, precomputed predictions or local artifacts.
