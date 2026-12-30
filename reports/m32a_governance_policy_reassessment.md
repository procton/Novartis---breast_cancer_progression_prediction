# M32A governance-policy reassessment

## Scope
M32A re-examines the four dependency/runtime policies against current public documentation, existing local environments and historical project evidence. It does not modify `AGENTS.md`, the permanent Kaggle Native Runtime First Policy, the runtime profile registry, any release, or any historical artifact. This document records the policy interpretation used for M32A dispositions and proposed M32B gates.

## POLICY A — Kaggle Native Runtime First (permanent; no relaxation)
- Permanent rule: never replace, upgrade, shadow or force-modify preinstalled Kaggle base libraries (NumPy, pandas, SciPy, scikit-learn, PyTorch, XGBoost or others) to force compatibility.
- Leave "Install dependencies" completely empty when native libraries suffice; never use runtime pip installers, custom wheelhouses or overlays.
- Discover actual native runtime and validate against `configs/kaggle_native_runtime_profile_registry.json`; unknown/mismatched/ambiguous profiles must fail before training with actionable diagnostics and Architect review.
- Public notebook patterns (offline wheel pip install, token-based model downloads, runtime package loading) violate POLICY A and are reference-only.
- M32A consequence: none of the newly considered foundation models is cleared for runtime; CatBoost is not native to the two validated profiles and requires Owner runtime diagnostic before any POLICY B consideration.

## POLICY B — Optional compatible dependencies (clarified conditional path)
An optional dependency may be considered only when **all** of the following hold:
1. **Scientific justification**: predeclared hypothesis, expected incremental value vs existing accepted models, and matched-control/falsification plan.
2. **Native-runtime compatibility**: works with preinstalled Kaggle base libraries without modifying/replacing/shadowing them; no runtime installs or overlays; profile behavior verified by Owner read-only diagnostic.
3. **Legal and competition eligibility**: permissive license compatible with competition rules, winner code/license disclosure and sponsor use; no noncommercial restriction; no unresolved data/provenance.
4. **Offline availability**: exact pinned wheel/package provenance, hashes/versions, no network at inference time.
5. **Independent testing**: synthetic API/label/risk-direction checks and, where applicable, matched bootstrap/route tests.
6. **Explicit Owner authorization**: separate milestone authorization after Architect review; no automatic installation or use.
- CatBoost satisfies scientific plausibility (weak positive historical ensemble, untested public variants), license (Apache-2.0), local isolated CPU feasibility (synthetic probe PASS) but **not yet runtime compatibility** (Owner diagnostic pending), so it remains a conditional dependency opportunity, not an authorized dependency.

## POLICY C — CPU preferred, GPU conditional (clarified)
- CPU is the default and required local execution mode; current Owner policy remains CPU-only for local work.
- GPU execution requires a conditionally documented, scientifically justified, explicitly authorized proposal with native Kaggle GPU compatibility, memory/runtime feasibility and falsification plan; absence of a local GPU is not itself scientific justification.
- M32A finding: no GPU candidate qualifies. Mitra v2 requires CUDA GPU per upstream but has unresolved fine-tuning overhead and no affirmative evidence; sap-rpt-1-oss recommends >=80 GB GPU and is provenance/license blocked. GPU authorization is not recommended.

## POLICY D — External pretrained models (checklist; none cleared in M32A)
External pretrained weights require all of: exact artifact identity (filename, repository, revision, size, SHA-256), license and competition eligibility, access conditions (no credentials/accounts/agreements accepted by Executor), offline availability, runtime dependencies compatible with POLICY A/B, pretraining-data provenance and potential competition-data overlap review, privacy, reproducibility and redistribution review. No model is cleared during M32A:
- **TabPFN v2**: code Apache-2.0, weights Prior Labs License 1.1 (additional attribution/naming), exact attached checkpoint/wheel mismatch unresolved, runtime/dependency absent, public runtime install violates POLICY A → **blocked**.
- **TabPFN v3.5**: non-commercial weights → **prohibited**.
- **SurvivalPFN v0.1**: Apache-2.0 and checkpoint verified, synthetic prior, but same asset already negative standalone; no new justified experiment.
- **TabICLv2**: BSD-3-Clause, historically negative; not used publicly; no new justified experiment.
- **Mitra v2**: Apache-2.0, CUDA required, historical overhead unresolved; not justified.
- **TabDPT**: Apache-2.0 code/weights but real-world pretraining data provenance/overlap unresolved → blocked.
- **TabFM, LimiX-2, sap-rpt-1-oss**: non-commercial/custom/research-only/gated/provenance/GPU blockers → blocked.
- **SurvFM**: MIT framework, no model checkpoint, RMST target already covered → not a new model.
- **CARTE**: BSD-3-Clause code (license file path retrieval limit noted), heavy graph/text/torch/tabpfn dependencies, no native survival → not justified.

## Decision summary
- Best immediately executable CPU path: model-free safe public kernel methodology correction (existing numpy/scipy; score 68/100; M16.2 negative prior; below immediate threshold).
- Best conditional dependency: CatBoost exact public-like safe variants (score 71/100; pending Owner runtime diagnostic and POLICY B authorization).
- Best conditional GPU: none justified.
- Scientifically interesting but blocked: TabPFN v2 (license/asset/runtime).
- Overall M32A final status: `M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED`.
- No production, release, notebook, submission, confirmation access or permanent governance change resulted from M32A.
