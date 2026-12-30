# M32A TabPFN assessment

**Model-specific status:** `M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE` (v2); v3.5 `M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE`.
**Rubric snapshot:** TabPFN v2 baseline score **56/100** but hard-blocked; TabPFN v3.5 **51/100** and hard-blocked non-commercial.

## Identity and exact metadata observed (accessed 2026-12-30, metadata only)
- Model family: Prior-fitted tabular transformer (TabPFN v2).
- Version/package observed: tabpfn PyPI latest 10.5.0; public notebooks use older API create_default_for_version(ModelVersion.V2); v2 checkpoints on Hugging Face.
- v2 regressor current HF metadata: `tabpfn-v2-regressor.ckpt` and `tabpfn-v2-regressor-v2_default.ckpt`, 44,390,977 bytes, SHA-256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`.
- v2 classifier current HF metadata: `tabpfn-v2-classifier.ckpt` 29,016,968 bytes SHA-256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`; `tabpfn-v2-classifier-v2_default.ckpt` 29,009,539 bytes SHA-256 `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49`.
- Historical M8A record: v2-default classifier 12,926,661 bytes SHA `de01a095...`; current HF metadata differs (size/sha/revision). Kaggle Models attachment `prior-labsai/tabpfn-v2-models` filenames/versions cannot be verified without Owner attachment inspection. Public notebooks also discover `/kaggle/input/**/tabpfn-v2-{classifier,regressor}.ckpt` and install offline wheels via `pip install --no-index --no-deps` during runtime.
- v3.5 latest local downloadable: `tabpfn-v3.5-20260909.safetensors` 876,027,932 bytes; fast variant 334,181,708 bytes; TABPFN-3.5 Non-Commercial License v1.0 (Last Revised 2026-09-09).

## License and competition eligibility
- Source code: Apache-2.0 (tabpfn>=9.0.0).
- v2 weights: Prior Labs License 1.1, a derivative of Apache-2.0 adding Paragraph 10 attribution/naming obligations; HF card license tag `other`. Requires separate Architect/Owner clearance and exact checkpoint/revision/SHA pin under POLICY D.
- v3.5 weights: non-commercial/non-production, professional-user confirmation, prohibits competitive model training/distillation; **prohibited** under project policy.
- Conclusion: **not eligible now** (not legally cleared); no license acceptance, account action or download performed.

## Runtime and dependency eligibility
- Latest `tabpfn` PyPI 10.5.0 (uploaded 2026-12-16) requires Python>=3.10 plus torch>=2.5, safetensors, numpy, scikit-learn, scipy, pandas, einops, huggingface-hub, pydantic, pydantic-settings, joblib, tqdm, filelock, lightgbm>=4.4, skrub<0.11,>=0.7, matplotlib, optional flash-attn/wandb.
- Absent from main `.venv` and both validated native profiles. Public runtime pip install conflicts with POLICY A; offline wheels require preinstalled compatible closure and Owner runtime validation. Token/login/cache access required for weights.
- CPU feasibility plausible per docs (older versions up to ~1,000 samples; v3.5 up to ~5,000 samples moderate CPU; GPU recommended), but **not locally verified** for public API/checkpoints and fold size.

## Public usage and methodology
- P block regression members on censored-survival pseudo-targets (martingale, expected percentile/rank, negated KM log-time) and multi-horizon binary classifiers (250/400/600/900). Public uses `ModelVersion.V2`, `create_default_for_version`, `n_estimators=4`, seeds 0/1, within-batch `rank01`, offline wheels and checkpoints.
- LB0.74 P block is required in final active path (`study_predictions` raises RuntimeError if missing); recipe73 has partial P-weight reallocation fallback; third-party code was statically inspected only and never executed/imported/copied.

## Historical project evidence and gap
- M8A classified TabPFN v2 `BLOCKED_PENDING_APPROVAL`; never downloaded/deserialized/executed. M18D static audit flagged license, runtime pip install and board-derived weights. No project empirical evaluation exists.
- Therefore TabPFN is scientifically interesting but **cannot be called immediately executable**; missing evaluation is not evidence of performance.

## Required clearances and next action
1. Owner catalogues exact Kaggle Models attachment filenames/revisions/SHA-256 and off-line wheel versions; runs the standalone runtime diagnostic on Kaggle.
2. Architect reviews Prior Labs License 1.1 attribution/naming/redistribution compatibility and competition terms.
3. Owner explicitly authorizes POLICY D external-model clearance and POLICY B dependency path without modifying Kaggle base libraries.
4. Only then consider conditional M32B hypothesis H3; otherwise remains blocked.
