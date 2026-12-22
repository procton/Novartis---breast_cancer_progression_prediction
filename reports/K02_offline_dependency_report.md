# K02 — Offline Dependency and Kaggle Runtime Requirements

Date: 2026-12-22 (finalized locally 2026-12-23)
Status: **COMPLETE locally; actual Kaggle environment remains unverified until Owner execution**

## 1. Runtime packages required for the K02 notebook

| Import module | Runtime package / pin | Role | Compatibility notes |
|---|---|---|---|
| `numpy` | `numpy==2.5.5` | Array arithmetic, matrix/feature operations | Local parity Python 3.13.7; xgboost-cpu metadata requires `numpy` |
| `pandas` | `pandas==2.3.3` | CSV loading, DataFrames, preprocessing | Local parity Python 3.13.7; xgboost-cpu optional `pandas` extra; available in frozen local environment |
| `scipy` | `scipy==1.18.1` | Scientific dependencies used by local preprocessing/validation stack | Local parity Python 3.13.7; xgboost-cpu metadata requires `scipy` |
| `xgboost` (module) | `xgboost-cpu==3.5.0` | Native XGBoost CPU `survival:aft` training and prediction | Local parity Python 3.13.7; xgboost-cpu 3.5.0 provides `import xgboost`; x86_64 Linux/Windows CPU build; no GPU required |

Kaggle Notebook Settings → **Install dependencies** configuration:

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
xgboost-cpu==3.5.0
```

## 2. Notebook import and dependency policy

- Required libraries are imported directly in Section 1 of `notebooks/k02_xgb_aft_ecog.ipynb`: `import numpy as np`, `import pandas as pd`, `import scipy`, `import xgboost as xgb`.
- The notebook uses the native XGBoost training interface (`xgboost.DMatrix` + `xgboost.train` with `objective=survival:aft`) through the authoritative K02 pipeline; it does not use scikit-learn wrappers, lifelines, scikit-survival, PyTorch or TensorFlow.
- Internet access is prohibited for the Kaggle notebook. There are no runtime `pip install` commands, no custom wheelhouse, no offline wheel bundle, no network calls, and no separate dependency-diagnostics/version-check section or warnings.
- Default competition data root is `/kaggle/input/competitions/novartis-breastcancer` (identical structure to local `data/`). Local verification overrides use `K02_DATA_ROOT`, optional `K02_INFERENCE_ROOT`, `K02_INFERENCE_SPLIT`, and `K02_SUBMISSION_PATH`.
- Output path is `/kaggle/working/submission.csv` with exact header `USUBJID,prediction`, one row per dynamic `test.csv` patient, exact 16-character identifier strings, and finite numeric non-Boolean/non-complex predictions. Because K02 risk is `prediction = -predicted_survival_time`, **negative predictions are valid** and must not be rejected or converted to positive values.

## 3. Compatibility verification performed locally

- Local runtime: Python 3.13.7, `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0` (`xgboost.__version__ == "3.5.0"`).
- Installed distribution metadata for `xgboost-cpu==3.5.0` reports `Requires-Python >=3.12`, `Requires-Dist: numpy`, `Requires-Dist: scipy`, and optional extras including pandas; the notebook imports all four required modules directly.
- XGBoost CPU backend verified: `objective="survival:aft"`, `aft_loss_distribution="normal"`, `aft_loss_distribution_scale=1.0`, `tree_method="hist"`, `device="cpu"`, `seed=0`, `nthread=2`, fixed 100 boosting rounds, no early stopping. Local fit produced 100 boosted rounds and exact deterministic booster structure hash `082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6`.
- Local-vs-generated-notebook parity PASS: raw features exact, encoded features exact, target bounds exact, model parameters/rounds/structure exact, predictions max abs diff `0.0`, identical ranks, submission ID order exact, negative predictions accepted, deterministic notebook regeneration byte-exact.
- Local production fit/production inference dry run: 974 frozen development patients, 30 raw features, 39 encoded features, 515 events/459 censored, target `tau = PROGRESSDAY - 99`; 6-row placeholder test produced finite negative predictions and passed strict submission validation.
- No `lifelines`, `autograd-gamma`, `scikit-learn`, `scikit-survival`, `torch` or `tensorflow` are required by the K02 notebook. `lifelines` remains only a local historical metric/evidence package in the research environment; the notebook does not import or require it.

## 4. Unverified Kaggle environment items and escalation policy

- Actual Kaggle cloud environment (Python version, availability of `xgboost-cpu==3.5.0` from Kaggle's dependency installer, CPU architecture and runtime) has **not** been verified by the Executor. This is a hand-off prerequisite, not a claim of cloud compatibility.
- The Owner must configure dependencies through Kaggle's "Install dependencies" UI before execution. If `xgboost-cpu==3.5.0` is unavailable or the kernel is not x86_64 Linux/Windows CPU, stop and escalate to the Architect; do not install packages inside the notebook, add runtime network calls, or substitute an unapproved model/dependency.
- Local notebook execution is CPU-first and seconds-scale; actual Kaggle runtime remains unmeasured. The notebook is code-only, self-contained, human-readable plain Python, and embeds no patient records, identifiers, precomputed predictions or local artifacts.
