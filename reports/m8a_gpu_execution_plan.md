# M8A — M8B GPU Research Execution Plan (Preparation Only; No Notebook Generated in M8A)

Date: 2026-12-23  
Status: **PREPARATION ONLY — requires Architect review and explicit Owner M8B authorization.** No Kaggle notebook, GPU execution or submission occurred in M8A. K03 remains reference deployment champion.

## 1. Purpose and boundary

M8A established that eligible foundation-model families execute on local CPU with verified checkpoints, but all achieved lower local registry development C-index than K03 (`0.649927529242`) on the frozen 15-fold suite. `TABICL_V2_PSEUDO_RMST730_COMPACT` was closest (`0.642491`, delta `-0.007437`, bootstrap CI `[-0.018892,+0.003909]`, 4/15 fold wins, mean stressed `0.640991`), making it the primary exploratory candidate. M8B, if separately authorized, is a **research/validation execution** (not a Kaggle submission) that can use a Kaggle GPU with internet disabled and approved offline inputs.

**Boundaries:** Do not generate/execute any Kaggle notebook until Architect review and Owner authorization. Any later deployment notebook must be generated from the authoritative local pipeline using the permanent human-readable plain-Python architecture; M8A did not alter or generate notebooks. No external weights may be attached or used unless license/eligibility approval is recorded (TabPFN v2 remains `BLOCKED_PENDING_APPROVAL`). No synthetic test rows used for selection/distribution.

## 2. Approved/eligible research candidates and exact assets

All weights must be supplied through explicitly approved, read-only Kaggle inputs (for example a private dataset/attachment controlled by the Owner) with local SHA-256 verification before inference; they must not be downloaded at runtime. Internet remains disabled.

| Priority | Candidate/config | Source revision | Weight file / verified SHA-256 | License | Local evidence |
|---|---|---|---|---|---|
| 1 | `TABICL_V2_PSEUDO_RMST730_COMPACT`; also predeclared horizon variants 365/1095 compact and 730 transfer for exploration | `soda-inria/tabicl` `cc0f8e375deb7f0de8452857fb9f7edfd15ab6c0` | `tabicl-regressor-v2-20260212.ckpt`, 114,324,594 B, `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` | BSD-3-Clause (code + weights) | 15-fold compact 0.642491; transfer Stage B 0.643295 (5-fold) |
| 2 | `SURVIVALPFN_V01_COMPACT` and `SURVIVALPFN_V01_TRANSFER_SVD99` | `rgklab/SurvivalPFN` `cbf857878f4bed0116d6a724282fdcad52662ffd` | `survivalpfn_v0.1.pt`, 75,435,990 B, `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb` | Apache-2.0 (code + weights) | compact 0.607937; transfer 0.590102; all 7 risk conversions reported |
| 3 | `SURVPFN_NR_CLIN8`, `SURVPFN_NR_PCA8_COMPACT`, `SURVPFN_NR_PCA8_TRANSFER` | `genepi-freiburg/SurvPFN` `4f26fe31efd811f546a6a3a12acd28293828ca7e` | `survpfn_nr.pt`, 17,964,427 B, `103e6d59a845b056d9cb6620388e8fcd0e11216c6bae322d09e38c7d2ee4de2d` | MIT (code + weights) | PCA8 compact 0.600203; PCA8 transfer 0.582855; clin8 0.591015 |
| — | `TABPFN_V2` | `PriorLabs/TabPFN` `9f2298842e30637dd90d0eb4b4c3c18e6bc73c6d` | Not selected; v2 weights custom Prior Labs License 1.1; latest package default non-commercial | **BLOCKED_PENDING_APPROVAL** | No download/execution |
| Comparator | `COMP_DISCRETE_TIME_NN_COMPACT` (local PyTorch) | Original local code | No external weights | Project code | 0.618738; robustness PASS |

Attribution/license requirements are recorded in `reports/m8a_model_provenance_registry.json`; include license/notice text with any approved research assets and maintain reproducible source/config references.

## 3. Isolated GPU dependency specification (target; not locally verified)

Local host GPU is absent; the CPU research venv pins `Python 3.13.7`, `torch==2.16.0+cpu`, `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.8.0`, `huggingface-hub==2.8.0`, `h5py==3.16.0`, `requests==2.34.2`, `tabicl==2.2.1` (local commit `cc0f8e3...`), `survivalpfn==0.1.0` (local commit `cbf8578...`), `tfmplayground==0.0.1` (git pin `4afd33e1...`), `pfns==0.3.0`, `lifelines==0.30.3`. For GPU research, resolve and record an approved CUDA-enabled PyTorch wheel compatible with the Kaggle GPU image (do not install packages at notebook runtime; use the explicitly approved environment/dependency mechanism) and pin all versions in a new GPU run manifest before execution. CPU target remains unchanged for local regression.

Implementation code is authoritative locally: `src/novartis_pfs/m8a/foundation_worker.py` accepts `device` in fixed config; GPU M8B must record explicit `device="cuda"` in a new locked M8A/M8B config/hash, not silently override the CPU pins. Keep `HF_HUB_OFFLINE=1` and local-only `model_path` loading; never enable auto-download.

## 4. GPU execution strategy and resource estimates (estimates only; local GPU unavailable)

| Candidate | Weight footprint | Local CPU measured (15 folds clean unless noted) | Estimated GPU target | Notes |
|---|---:|---|---|---|
| TabICL compact | ~110 MB checkpoint | ~12.6 s inference + ~0.7 s fit/fold; peak process RSS ~1.55 GiB (CPU) | Single 16 GiB+ GPU preferred; batch/query chunks; memory budget configurable (`memory_budget_mb`) | Primary value is faster horizon/transfer/robustness sweeps; verify `kv_cache=false` fixed config reproduces local predictions; Stage D stress already CPU-tested (batched stress queries for CPU only) |
| TabICL transfer | ~110 MB checkpoint | ~38 s inference + ~1.4 s fit/fold (Stage B only); peak RSS ~1.77 GiB CPU | 16 GiB+ GPU; 2-100 column pretraining guidance means 150 columns are exploratory (document degradation) | Evaluate Stage C only after GPU smoke/parity; no silent bypass of recommended feature guidance |
| SurvivalPFN compact/transfer | ~72 MB checkpoint | ~0.37–0.48 s inference + ~0.16–0.19 s fit/fold; peak RSS ~0.54 GiB CPU | Any modern 8–16 GiB GPU; small-model memory footprint, GPU mainly accelerates sweeps | Transfer 150 features uses upstream training-context TruncatedSVD to 99 components; context length validated 774–782 |
| SurvPFN (8 columns) | ~18 MB checkpoint | ~1.4 s inference + ~0.05 s fit/fold; peak RSS ~0.80 GiB CPU | Any modern 8 GiB GPU; small model | Strict 2–10 feature range; no feature-count bypass |
| TabPFN v2 | — | — | — | Do not allocate GPU until license/checkpoint approval; if approved, 16 GiB+ GPU likely and explicit pinned v2 file |

Peak GPU memory and latency **must be measured in M8B** before any scaling claim; the table is an engineering estimate, not measured GPU evidence. Use bounded batch/context sizes, worker thread limits and checkpoint/resume as in local runner; no internet, no hosted prediction APIs, no patient data transmitted.

## 5. M8B experimental plan (if authorized)

1. **Smoke/parity gate on GPU:** run the same bounded synthetic fixtures with GPU device; verify finite outputs, risk direction, exact or predeclared tolerance parity vs local CPU predictions, row-order/subset invariance, deterministic rerun, and checkpoint SHA-256 verification. Record measured GPU memory/runtime.
2. **Frozen validation:** preserve exact M3 folds (974 development; 15 outer folds), confirmation 172 untouched, training-only preprocessing/normalization/pseudo-observations, fixed predeclared configurations (no hyperparameter search). Keep Stage B 5-fold screening separate from 15-fold Stage C; compare against K03 only on identical folds; rebuild `m8a_cv_results.json`/`m8a_complementarity.json` with GPU run manifest.
3. **Priority sweeps (bounded, predeclared):** TabICL primary compact horizon 730 plus predeclared 365/1095 and transfer 730 if feasible; SurvivalPFN compact/transfer with 7 conversions; SurvPFN three 8-column subspaces; discrete-time NN reference. No new feature spaces, models or weights without separate review.
4. **Robustness:** all 13 frozen scenarios ×15 folds for shortlisted completed candidates, clean-fitted pipelines unchanged, outcomes unchanged, no stressed preprocessing refit; report registry proxies only.
5. **Artifacts/resumability:** sealed checkpoints per candidate/fold with config SHA-256, split fingerprint, feature metadata and SHA-256 of predictions; resume by checksum validation; aggregate reports only in git; patient-level predictions/weights remain local/ignored. Do not generate a Kaggle notebook or submit unless a separate campaign (e.g., M8B/K-campaign) explicitly authorizes it and the permanent human-readable notebook architecture is followed.
6. **Stop criteria:** any parity failure, license uncertainty, leakage/fold violation, or no improvement over K03 (same folds/bootstrap uncertainty) stops promotion; negative results are preserved. M8B must return to Architect review before M9/any Kaggle submission.

## 6. Local M8A evidence references

- `configs/m8a_foundation_models.json` (SHA-256 `e50a33654eaffb5632b1069a7d0ba1372e781f38f0ed5f46fb850b21e3d5b57b`)
- `reports/m8a_model_provenance_registry.json`
- `reports/m8a_dependency_compatibility.json`
- `reports/m8a_feasibility_results.json`
- `reports/m8a_cv_results.json`
- `reports/m8a_robustness_results.json`
- `reports/m8a_complementarity.json`
- `reports/m8a_recommended_shortlist.json`
- `reports/M8A_foundation_model_research.md`
