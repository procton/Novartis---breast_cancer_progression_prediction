# M34A.1 — Kaggle Offline Runtime and Pretrained Asset Enablement

**Final principal status:** `M34A_1_READY_FOR_KAGGLE_DISCOVERY`
**Starting checkpoint:** `3057ff47178e8ecc506496aa7c566f85584ffe35`
**Config SHA-256:** `c4ccc7d074bedd8dbaec8ce8936bf2184e93a4f0c9ae6f23e5d2ada0311a1003`
**Notebook:** `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb` (SHA-256 `de97905ae0b49a4f782f5f3f251ef088c9a90869b99ed190816f35e5ac7f7665`, 149,026 bytes)
**Notebook provenance:** `reports/m34a_1_notebook_provenance.json`

## Executive summary

- M34A.1 generated and deterministically verified a standalone human-readable research diagnostic notebook supporting `MODE_DISCOVERY` and gated `MODE_VERIFIED_RUNTIME`; it never imports local project code, embeds weights, loads competition patient files or generates submission CSV.
- Reference identity remains the verified local goodpjw2008 notebook SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`; M34A static evidence is preserved unchanged.
- Local actual verification: real ignored SurvivalPFN v0.1 checkpoint/source executed synthetic observed/censored inference in existing isolated CPU environment (status PASS, deterministic, CPU-only, no network/install); TabPFN package/wheels/checkpoints are absent locally, so real TabPFN inference was NOT executed. Synthetic test-double fixture verified the gated verified-runtime wiring (explicitly mocked API test only, not real pretrained verification).
- Principal status is `M34A_1_READY_FOR_KAGGLE_DISCOVERY`: Owner must manually attach exact Kaggle resources and run the discovery notebook; a subsequent versioned manifest update is required if identities differ/unknown before verified runtime.

## Stage A — Asset and licensing qualification

| Resource | Kaggle identifier | Reference source mapping | Qualification |
|---|---|---|---|
| A_SURVIVALPFN_OFFLINE | leoprovorov/survivalpfn-v01-offline | 24499703 | LOCAL_IGNORED_CHECKPOINT_HASH_VERIFIED; SOURCE_MANIFEST_LOCAL_VERIFIED; KAGGLE_ATTACHMENT_REQUIRES_DISCOVERY |
| B_TABPFN_OFFLINE_WHEELS | prvsiyan/tabpfn-offline-wheels | 24441768 | PUBLIC_EXPECTED_MANIFEST_APPROVED_FOR_DISCOVERY; LOCAL_WHEELS_ABSENT; KAGGLE_WHEEL_INSPECTION_PENDING |
| C_TABPFN_V2_CHECKPOINTS | prior-labsai/tabpfn-v2-models/Other/default/1 | 617924 | PUBLIC_CANDIDATE_IDENTITIES_APPROVED_FOR_DISCOVERY; LOCAL_CHECKPOINTS_ABSENT; KAGGLE_HASH_VERIFICATION_PENDING |

- **License summary:** private synthetic inference is qualified under verified Apache-2.0 (tabpfn package, SurvivalPFN source/checkpoint, wheels) and Prior Labs License 1.1 (TabPFN v2 classifier/regressor weights) with attribution/naming obligations (display `Built with PriorLabs-TabPFN` on distribution; license copy; derivative model naming start `TabPFN`). No license or third-party agreement was accepted by Executor.
- **Missing documentary evidence:** Exact Kaggle dataset page License field/description for leoprovorov/survivalpfn-v01-offline; Redistribution authorization for packed SurvivalPFN dataset; Local wheel dist-info license inspection on Kaggle discovery
- **Redistribution:** not fully established for packed SurvivalPFN dataset or wheel dist-info contents; no redistribution or Git commit of third-party weights/wheels is authorized.
- **Reference resource URLs:** https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline ; https://www.kaggle.com/datasets/prvsiyan/tabpfn-offline-wheels ; https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models/Other/default/1

## Stage B — Diagnostic notebook

- Notebook path `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb`, 21 cells (10 code + 11 Markdown), 149,026 bytes, 10 numbered sections, deterministic byte-exact regeneration verified.
- Code-source definitions exported verbatim from `src/novartis_pfs/m34a_1/core.py`: 30 definitions; policy scan PASS: no local project imports, no network/dynamic execution/encoded payloads, controlled offline pip path only, no stored outputs/execution counts.
- Modes: `MODE_DISCOVERY` default for missing/unverified/mismatched/ambiguous assets; `MODE_VERIFIED_RUNTIME` only after all gates pass. No user-editable mode switch; gates fail closed; unknown identities require versioned manifest update and rerun.
- Sections: 1 native runtime baseline; 2 asset discovery; 3 offline wheel compatibility/dependency plan; 4 source/checkpoint integrity and loading contract; 5 controlled package initialization; 6 TabPFN classifier synthetic; 7 TabPFN regressor synthetic; 8 SurvivalPFN synthetic; 9 combined runtime smoke; 10 machine-readable `/kaggle/working/m34a_1_runtime_diagnostic.json` + terminal summary.

## Stage C — Dependency and asset enablement

- Observed target native CPU env (Owner): Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.6.0, PyTorch 2.11.0+cpu; CUDA unavailable; `tabpfn`, `survivalpfn`, `tabicl` absent; accelerator none; Internet disabled; Install dependencies empty.
- Notebook dynamically discovers actual runtime; no assumptions. Protected native packages are never modified/reinstalled/shadowed. Only allowlisted exact wheel files with SHA-256 under `M34A-EX-01` may be installed to dedicated temporary target.
- Expected TabPFN offline wheels (public Kaggle dataset README metadata; no local wheels):
  - `tabpfn-10.5.0-py3-none-any.whl` (tabpfn 10.5.0, Apache-2.0) SHA-256 `4144aff973fcf28311469a71719e6b42461a95021a3e5ff28cad396ba420dd5a`
  - `skrub-0.10.1-py3-none-any.whl` (skrub 0.10.1, BSD-3-Clause) SHA-256 `553c6f9b19a2cb97bba776a28255e7e024e77d4f50d7c6c70b4805f4e668a3cc`
  - `pydantic_settings-2.16.4-py3-none-any.whl` (pydantic-settings 2.16.4, MIT) SHA-256 `4847e7bee4579e8cc3c74beb22e462807270811e6aaadb4d07271a481e9daa75`
  - `einops-0.8.2-py3-none-any.whl` (einops 0.8.2, MIT) SHA-256 `54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193`
  - `pydot-4.0.1-py3-none-any.whl` (pydot 4.0.1, MIT (parts Python-2.0)) SHA-256 `869c0efadd2708c0be1f916eb669f3d664ca684bc57ffb7ecc08e70d5e93fee6`
  - `python_dotenv-1.2.4-py3-none-any.whl` (python-dotenv 1.2.4, BSD-3-Clause) SHA-256 `42269a8a5b3fd54ffa6f3d84b18abed50064717576b4ecf03dc4a55d8aa04fdc`
- Expected TabPFN v2 checkpoints: classifier `tabpfn-v2-classifier.ckpt` 29,016,968 bytes SHA-256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`; regressor `tabpfn-v2-regressor.ckpt` 44,390,977 bytes SHA-256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` (public metadata candidates; real Kaggle hashes must be verified at discovery).
- Native compatibility risk: SurvivalPFN upstream declares torch>=2.15,<3 while observed Kaggle CPU has torch 2.11.0+cpu; notebook tests actual import/API dynamically and will block verified runtime on failure; native torch must not be upgraded/shadowed.

## Stage D — Local verification results

- Local checks all passed: `True`; local harness runtime 3.033 s; CPU-only; no network/install/modification; no submission file.
- **Actual local pretrained execution:** SurvivalPFN v0.1 synthetic inference with real ignored checkpoint SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb` and real local upstream clone commit `cbf857878f4bed0116d6a724282fdcad52662ffd` in existing isolated m8a CPU env: status PASS, events/censored 32/8, median/RMST shapes [8], deterministic max abs diff 0.0, elapsed ~1.75 s, peak RSS ~612 MiB (process).
- **Actual local TabPFN execution:** NOT_EXECUTED_LOCAL_ASSETS_ABSENT (real TabPFN package/wheels/checkpoints absent; no download/install).
- **Mocked API test:** synthetic test-double fixture (fake wheel/source/torch/fake pip runner) exercised MODE_VERIFIED_RUNTIME, controlled target path, native integrity and all three synthetic call interfaces; explicitly marked mocked/test-double only, not real pretrained model verification.
- **Discovery mode test:** empty fixture executed production notebook in MODE_DISCOVERY, wrote JSON, skipped all initialization/inference, no submission CSV.

## Stage E — Decision, Owner actions and stop boundary

- Final principal status: **`M34A_1_READY_FOR_KAGGLE_DISCOVERY`**; exact final status vocabulary used once; K07 not generated; no competition training; no GPU; no M34B/M34C.
- Exact Owner actions: attach the three Kaggle resources with exact direct URLs, CPU accelerator none, Internet disabled, Install dependencies empty; execute `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb`; return `/kaggle/working/m34a_1_runtime_diagnostic.json` and aggregate terminal summary; if discovery finds mismatched/unknown hashes/wheels/source files, approve a versioned manifest update and rerun before `MODE_VERIFIED_RUNTIME`.
- **Runtime exception:** M34A-EX-01 authorized in restricted form; no global environment changes, no native library modification, no network/online resolution, no unrestricted pip/unknown dependencies, no unapproved assets, no submission.
- **Limitations:** discovery notebook has not yet run on Kaggle; real TabPFN synthetic runtime not locally executed; actual Kaggle hashes/wheel metadata/native versions may differ; SurvivalPFN packed dataset license/redistribution terms need independent verification; public reference 0.74 is not reproduced or claimed.

## Evidence paths

- `reports/M34A_1_runtime_enablement.md`
- `reports/m34a_1_asset_qualification.json`
- `reports/m34a_1_dependency_resolution.json`
- `reports/m34a_1_license_assessment.json`
- `reports/m34a_1_runtime_exception.json`
- `reports/m34a_1_local_verification.json`
- `reports/m34a_1_manual_kaggle_instructions.md`
- `reports/m34a_1_decision.json`
- `reports/m34a_1_notebook_provenance.json`
- `configs/m34a_1_runtime_preflight.json`
- `notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb`
