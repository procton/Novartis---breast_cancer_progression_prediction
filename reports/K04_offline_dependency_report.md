# K04 Offline Dependency and Kaggle Setup Report

Status: local K04 deployment readiness for Owner manual Kaggle execution only; no Kaggle execution or submission was performed by the Executor.

## Required dependencies

Configure exactly these dependencies through Kaggle Notebook Settings -> **Install dependencies**:

```text
numpy==2.5.5\npandas==2.3.3\nscipy==1.18.1\nxgboost-cpu==3.5.0
```

- Python target series: `>=3.13,<3.14`
- Required runtime imports: `numpy, pandas, scipy, xgboost`
- Pinned runtime packages: `numpy==2.5.5, pandas==2.3.3, scipy==1.18.1, xgboost-cpu==3.5.0`
- Local verification environment: Python `3.13.7`; installed packages `{'numpy': '2.5.5', 'pandas': '2.3.3', 'scipy': '1.18.1', 'xgboost-cpu': '3.5.0'}`; imported module versions `{'numpy': '2.5.5', 'pandas': '2.3.3', 'scipy': '1.18.1', 'xgboost': '3.5.0'}`. All pinned versions matched locally during notebook execution.
- CPU-only backend: native XGBoost CPU `hist` for components A/B and NumPy/SciPy pairwise ranking for component C. GPU is not required; no GPU execution was performed.
- Intentionally absent: lifelines, autograd-gamma, scikit-learn, scikit-survival, torch, tensorflow. No external model checkpoints are required.

## Offline and notebook constraints

- Internet access must remain disabled for submission execution.
- The notebook contains no runtime package-installation commands, wheelhouses, custom dependency bundles, network calls, external model downloads or local-project imports.
- The notebook and provenance are plain-readability compliant; `source_payload_policy` confirms no Base64/compressed/dynamic source mechanisms.
- Runtime dependency diagnostics print explicit distribution/module/pinned version lines and fail loudly with actionable setup instructions on any pinned-version mismatch. They do not install packages or substitute another backend.
- Submission output path: `/kaggle/working/submission.csv`; default competition data root: `/kaggle/input/competitions/novartis-breastcancer`.

## Locked artifact references

- K04 configuration: `configs/k04_full_data_refit.json` SHA-256 `02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448`
- K04 notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb` SHA-256 `b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3`, size `453990` bytes (limit `900000` bytes)
- K04 provenance: `reports/k04_notebook_provenance.json` SHA-256 `20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01`
- Notebook/source scan status: `True`

## Limitations

Actual Kaggle cloud dependency installation, CPU runtime, memory and hidden-test execution have not been verified by the Executor. If a pinned package is unavailable or a dependency mismatch occurs, stop and escalate; do not install packages inside the notebook or alter the locked backend/model.
