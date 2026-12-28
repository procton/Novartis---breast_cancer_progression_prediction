# K05 Offline Dependency Report

Status: **PASS** · Candidate `K05_ENHANCED_THREE_FAMILY_V4_N07` · Date 2026-12-28

## Summary
- Notebook: `notebooks/releases/k05_enhanced_three_family_ensemble.ipynb` (608,894 bytes; limit 900,000; preferred 750,000).
- Required third-party runtime dependencies (direct imports): `numpy, pandas, scipy, xgboost`.
- Standard-library imports are explicitly exported from authoritative definitions; no runtime package installation, wheelhouse, offline package overlay or network access is present.
- Kaggle **Install dependencies** must remain **completely empty**.
- Optional research dependencies (`lifelines`, `sksurv`, `sklearn`, `torch`, `autogluon`, `tabicl`, `tensorflow`) imported by notebook: **none** (`[]`).
- Local project imports in notebook cells: **none** (`[]`).
- Required native runtime profiles verified for K05 compatibility: `["kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1", "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"]`.
- Runtime profile registry: `configs/kaggle_native_runtime_profile_registry.json`; embedded in locked config; both profiles use Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1/XGBoost 3.5.0 or SciPy 1.16.3/XGBoost 3.4.1; CPU `device=cpu`/`tree_method=hist`.

## Verified runtime environment results
```json
{
  "native_profile1_numpy213_scipy1181_xgboost350": {
    "cpu_execution_verified": true,
    "distribution_versions": {
      "numpy": "2.1.3",
      "pandas": "2.3.3",
      "scipy": "1.18.1",
      "xgboost": "3.5.0"
    },
    "imported_module_versions": {
      "numpy": "2.1.3",
      "pandas": "2.3.3",
      "scipy": "1.18.1",
      "xgboost": "3.5.0"
    },
    "k05_compatible": true,
    "python_version": "3.13.7",
    "required_api_checks_passed": true,
    "verified_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
  },
  "native_profile2_numpy213_scipy1163_xgboost341": {
    "cpu_execution_verified": true,
    "distribution_versions": {
      "numpy": "2.1.3",
      "pandas": "2.3.3",
      "scipy": "1.16.3",
      "xgboost": "3.4.1"
    },
    "imported_module_versions": {
      "numpy": "2.1.3",
      "pandas": "2.3.3",
      "scipy": "1.16.3",
      "xgboost": "3.4.1"
    },
    "k05_compatible": true,
    "python_version": "3.13.7",
    "required_api_checks_passed": true,
    "verified_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
  }
}
```

## Governance
- No new third-party dependencies, external pretrained models, external datasets, network downloads, runtime installation commands, package replacements or GPU/CUDA/Torch/TensorFlow requirements.
- Scientific runtime verification is performed automatically before any training; unknown or mismatched profiles fail actionably and request Architect review.
