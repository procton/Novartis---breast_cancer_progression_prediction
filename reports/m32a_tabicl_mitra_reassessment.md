# M32A TabICL and Mitra reassessment

## TabICLv2
- **Model-specific status:** `M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT`; rubric **51/100**.
- Version observed: tabicl 2.2.1 (PyPI 2026-12-04), BSD-3-Clause code/checkpoint; HF `jingang/TabICL` revision `4dcd344e...`; checkpoint `tabicl-regressor-v2-20260212.ckpt` 114,324,594 bytes SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (local ignored m8a asset matches).
- Required packages: torch>=2.2, scikit-learn>=1.3, einops>=0.7, tokenizers>=0.20, huggingface-hub, numpy, psutil, scipy, tqdm; Python>=3.10. Present only in isolated m8a env; absent from native profiles.
- Historical evidence: M8A best pseudo-RMST730 compact **0.642491** (delta vs K03 **-0.007437**, CI [-0.018892,+0.003909], 4/15 wins, complementarity Spearman 0.868); M9.1 W10 0.651685/negative; M9.2 seed/subsample variants negative; M9.4B confirmation retained K03. Not used by any of the three public notebooks.
- No new model release, no new public usage, no new role/evidence; license is permissive but historical negative evidence and runtime absence dominate. **Do not reopen.**

## Mitra-v2
- **Model-specific status:** `M32A_MODEL_CONDITIONAL_GPU_NOT_JUSTIFIED`; rubric **44/100** (below conditional threshold).
- Version observed: `mitra-finetune` 0.3.0 (PyPI 2026-10-08), Apache-2.0; HF `autogluon/mitra-finetune`; checkpoint `autogluon/mitra-regressor-2` revision `246c7d31...`, `model.safetensors` 306,776,952 bytes SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c`, config.json 84 bytes SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6`; absent locally.
- Upstream README explicitly requires Python 3.11–3.13 and a CUDA GPU; recipe 50-step full fine-tune lr 1e-5 warmup 10 weight decay 0.3, 8-fold AutoGluon bagged fit, time_limit 3600 s, support caps 16,384/32,768.
- M8B.1d excluded pseudo-zero-shot because `fine_tune=False` still runs 50 epochs and 8 child fits; no newer package update resolves this. Not used by public notebooks.
- GPU access is not authorized and not scientifically justified: no affirmative evidence, unresolved overhead, no local GPU, and POLICY C maintains CPU preference. **Do not reopen; no GPU authorization recommended.**
