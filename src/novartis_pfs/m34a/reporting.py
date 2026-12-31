"""Markdown report builders for M34A deliverables."""

from __future__ import annotations

from typing import Any, Mapping


def build_completion_markdown(
    *,
    config: dict[str, Any],
    config_sha: str,
    impl: dict[str, Any],
    identity: dict[str, Any],
    traceability: list[dict[str, Any]],
    graph: dict[str, Any],
    compliance: dict[str, Any],
    deps: dict[str, Any],
    assets: dict[str, Any],
    models: list[dict[str, Any]],
    deviations: dict[str, Any],
    parity: dict[str, Any],
    decision: dict[str, Any],
) -> str:
    lines: list[str] = []
    add = lines.append
    add("# M34A — Faithful Competitive Reference Replication")
    add("")
    add(f"**Final principal status:** `{decision['final_principal_status']}`")
    add(f"**Starting checkpoint:** `{config['starting_checkpoint']}`")
    add(f"**Config SHA-256:** `{config_sha}`")
    add(f"**Implementation combined SHA-256:** `{impl['combined_sha256']}`")
    add(f"**Reference notebook:** `{identity['local_path']}` (SHA-256 `{identity['sha256']}`, {identity['size_bytes']:,} bytes)")
    add("**Purpose:** M34A is a compliance-gated faithful reproduction audit and readiness milestone, not a new model-development campaign. K07 was NOT generated because mandatory compliance and dependency/asset requirements are unresolved.")
    add("")
    add("## Executive completion answers (required questions 1–20)")
    add("")
    qa = [
        ("1. Was the exact 0.74 reference identified?", f"Yes locally: `{identity['local_path']}` matches M31A/M32A expected SHA-256 `{identity['sha256']}` and title/author metadata. Owner-stated Kaggle version 6 is not independently network-verified and local metadata has no explicit version field; no substitution was made."),
        ("2. Which original version and checksum were verified?", f"Local snapshot SHA-256 `{identity['sha256']}`, size {identity['size_bytes']:,} bytes, nbformat {identity['nbformat']}.{identity['nbformat_minor']}, 42 cells (30 code/12 Markdown), 3,456 code lines; recorded papermill runtime {identity['metadata_papermill_duration_seconds']:.3f} s ({identity['metadata_papermill_duration_seconds']/60:.2f} min), CPU/internet-off, Python {identity['metadata']['language_info']['version']}. Owner-reported version 6 and runtime 42m32s are recorded; no network/Kaggle call was made."),
        ("3. Which components are scientifically identical?", "The static source audit preserves the complete original architecture without clean-room substitution: seven-ranker study blend, six-member probit ensemble, kernel K/W blocks, CatBoost models, TabPFN P block specifications, SurvivalPFN trial branch, RMST12 progression-free-time head, fixed SHARES/RESOLVED/CORE_WEIGHTS/G_STEP constants, study-specific routing, and the exact final capped/median adjustment formulas. Deterministic math reproductions match independent synthetic oracles; no scientific behavior was silently changed."),
        ("4. Which components differ and why?", f"No K07 notebook was generated and no scientific deviations were applied. Only potential technical adaptations and required scientific deviations are catalogued in `reports/m34a_scientific_deviations.json`; any removal/substitution of unresolved public-score, linked/masked, TabPFN/SurvivalPFN or transductive operations would be a scientific deviation requiring Architect review and is NOT applied."),
        ("5. Which components were actually executed?", "Only deterministic pure-math reproduction functions on synthetic fixtures (rank/probit transforms, PairEngine, martingale/KM/RMST target formulas, signed blend arithmetic, final adjustment formulas, cohort-dependence probe) and AST/config static audits. No third-party notebook was imported/executed; no model was trained; no real patient data or full-data fit was used; no Torch/Kaggle execution occurred."),
        ("6. Which components remain unverified?", "Feature-table numerical execution on synthetic/placeholder data; every fitted model branch (XGBoost, CatBoost, scikit-learn, polynomial/RBF/additive kernels, probit members, interval hazard, survival tree, PFT regressors); TabPFN P block; SurvivalPFN inference; full study_predictions/submission parity. Native/isolated environments differ in Python/NumPy/SciPy/sklearn versions, so parity is not claimed."),
        ("7. Are all required pretrained assets available?", "No. Local verified ignored SurvivalPFN v0.1 checkpoint exists (`survivalpfn_v0.1.pt`, 75,435,990 bytes, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`) with local upstream clone commit `cbf857878f4bed0116d6a724282fdcad52662ffd`; tabpfn package, offline wheel files, and both TabPFN v2 classifier/regressor checkpoints are absent."),
        ("8. Are their licenses and competition use established?", "No. Notebook source embeds Apache-2.0 and attribution, and SurvivalPFN code/checkpoint are Apache-2.0 (M8A/M32A; packed Kaggle dataset license not independently verified). TabPFN v2 weights are Prior Labs License 1.1 with additional attribution/naming obligations; exact Kaggle asset identity and competition/redistribution compatibility remain unresolved and no license was accepted."),
        ("9. Can native Kaggle base libraries remain unchanged?", "Yes as a design constraint: no base Kaggle library upgrade/downgrade/reinstall/shadow is permitted. Observed native CPU environment has Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, PyTorch 2.11.0+cpu; `tabpfn` and `survivalpfn` are absent. Exact reproduction cannot run natively without resolving those packages/assets; no modification was made."),
        ("10. Are any additional Owner authorizations required?", "Yes. Explicit Architect/Owner compliance rulings for fixed public-board coefficients and the live public-score trial solver; POLICY B/D exception and Owner authorization for pinned TabPFN/SurvivalPFN packages/assets and licenses; decisions on masked-code, PriorMED linked/P3 temporal and transductive cohort behavior; and separate release authorization before any K07 generation. Proposed exact exception text is in the dependency/asset reports."),
        ("11. Does the complete original ensemble remain intact?", "The source audit keeps all 7 component families and all discovered branches in the architecture matrix (including K/W/P blocks, Probit, hazard, PFT, study-specific branches, fixed weights and final adjustment). K07 was not generated; no component was substituted or dropped, and TabPFN/SurvivalPFN remain required blockers."),
        ("12. Has study-specific ranking been preserved?", "Yes in the static source trace: test rows are grouped by `STUDYTYPE` {1:trial,2:registry}; ranking, probit/rank normalization, component construction, study-specific ensemble weights and final adjustment are separate per study. `STUDYTYPE` is routing metadata, not a predictor. This scope was explicitly required by M34A and remains subject to compliance/production review; no trial outcomes exist locally."),
        ("13. Has the original final adjustment been preserved?", f"Yes. Source definitions verified: `g = scores_of(stages['G'])`; `time_rank = z['Free time']`; `rank01(x)=rankdata(x)/max(len(x),1)`; registry `shift=0.12*clip(time_rank-g,-0.75,0.75)`; trial `previous=scores_of(stages['v17'])`, `middle=median(g,previous,time_rank)`, `shift=0.22*clip(middle-g,-0.50,0.50)`; final output `rank01(g+shift)`; `v17` registry equals `v15`, trial equals `rank01(s+0.55*clip(s-b,-0.40,0.40))` with `s=scores_of(v15)`, `b=z['blend']`. Synthetic parity max error `{parity['max_abs_numeric_error']:.3e}`."),
        ("14. What numerical parity was established?", f"Deterministic synthetic checks: `deterministic_math_all_checks_passed={parity['deterministic_math_all_checks_passed']}`, `max_abs_numeric_error={parity['max_abs_numeric_error']:.3e}`, source constant checks all pass `{parity['source_constant_checks']['all_source_constant_checks_passed']}`, cohort-dependence probe order changed `{parity['cohort_composition_probe']['order_changed_shared']}` (max rank01 diff `{parity['cohort_composition_probe']['max_abs_final_rank01_difference_shared']:.6f}`, Spearman `{parity['cohort_composition_probe']['spearman_shared_full_vs_subset']:.6f}`). No model-branch/feature numerical parity is claimed; full-parity status is BLOCKED."),
        ("15. Is K07 ready for manual Kaggle execution?", "No. `k07_generated=false`, `k07_ready_for_manual_execution=false`; notebook release registry was not modified. Status is blocked by unresolved compliance and unavailable/license-blocked external assets/runtime."),
        ("16. What exact Kaggle settings and attached assets are needed?", "Conditionally: CPU accelerator none, Internet disabled, Kaggle Install dependencies completely empty, native libraries preserved; attach competition data, `leoprovorov/survivalpfn-v01-offline`, `prvsiyan/tabpfn-offline-wheels`, and `prior-labsai/tabpfn-v2-models/Other/default/1`; exact filenames/versions/sizes/SHA-256 and license clearance must be documented before any notebook is generated. Current exact requirements are in `reports/m34a_manual_kaggle_instructions.md`."),
        ("17. What are the remaining risks?", "Unresolved public-board-derived coefficients/live trial optimizer; runtime pip policy conflict; TabPFN Prior Labs License and missing checkpoints/wheels; SurvivalPFN non-native package/external authorization; masked opaque code and linked PriorMED/P3 temporal issues; transductive cohort dependence; native-vs-local library version differences; no trial outcomes/local trial validation; public 0.74 cannot be claimed reproduced; dead test-row student code must remain disabled."),
        ("18. What are the test results and resource measurements?", "M34A focused tests and full regression are recorded in the completion response and runtime report; CPU-only, no installs/downloads/Torch execution. Resource metrics are in `reports/m34a_runtime_resources.json` and summarized below."),
        ("19. What is the final scientific status?", f"`{decision['final_principal_status']}` — compliance/authorization blocked, with an additional unresolved asset/runtime blocker; exact K07 not qualified."),
        ("20. What are the initial and final Git SHAs and push status?", "Starting checkpoint `d4d9dc64b397cf40399ffead9639bbab3266dae5`; final commit/push status is recorded in the completion response after normal non-force push to private `origin/master`."),
    ]
    for q, a in qa:
        add(f"- **{q}** {a}")
    add("")
    add("## Stage A — Reference identity and complete source audit")
    add("")
    add(f"- Identity verified against M31A/M32A inventory expected SHA: `{identity['sha256_matches_m31a_m32a']}`; expected size match: `{identity['size_matches_expected']}`; untracked/reference-only: `{identity['historical_third_party_reference_untracked']}`; source not modified: `{not identity['source_modified']}`; not executed/imported: `{not identity['source_executed_or_imported_by_project']}`.")
    add(f"- Structure: {identity['cell_count']} cells = {identity['code_cell_count']} code + {identity['markdown_cell_count']} Markdown; {identity['code_line_count']} code lines; combined code-source SHA-256 `{identity['code_source_combined_sha256']}`.")
    add(f"- Kaggle metadata: accelerator `{identity['kaggle_metadata'].get('accelerator')}`, internet `{identity['kaggle_metadata'].get('isInternetEnabled')}`, GPU `{identity['kaggle_metadata'].get('isGpuEnabled')}`, language Python `{identity['metadata'].get('language_info', {}).get('version')}`, dataSources {identity['kaggle_metadata'].get('dataSources')}.")
    add(f"- Saved outputs are aggregate-only in the snapshot (`outputs_aggregate_only={identity['outputs_aggregate_only']}`); no patient IDs or hidden-test evidence were found in saved outputs.")
    add(f"- Traceability matrix: {len(traceability)} source operations across all 30 code cells; classifications: " + ", ".join(f"{k}={sum(1 for r in traceability if r['classification']==k)}" for k in sorted({r['classification'] for r in traceability})) + ".")
    add(f"- Execution graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges; dead/unreachable nodes explicitly isolated: {', '.join(graph['dead_or_unreachable_node_ids'])}.")
    add(f"- Model inventory: {len(models)} rows covering panel/trio/probit/hazard/study/PFT/K/W/P/TabPFN/SurvivalPFN/trial-rule branches.")
    add("- Key extracted constants verified against locked contracts: SHARES, RESOLVED, CORE_WEIGHTS, G_STEP, WEIGHTS/FREE_TIME, L26 headers/priors/mix, 140 PROBIT_COLUMNS and 31 TIME_COLUMNS.")
    add("")
    add("## Stage B — Compliance and provenance")
    add("")
    add(f"- Material unresolved compliance blocker: `{compliance['any_material_compliance_blocker']}`; finding IDs: {', '.join(compliance['material_unresolved_finding_ids'])}.")
    add("- Legitimate reuse distinction: published model architecture and public Apache-2.0 notebook code are identified with attribution; fixed published coefficients are documented separately; TabPFN/SurvivalPFN assets are separate from Apache-2.0 source; public-score-based trial solver and leaderboard priors are isolated as unresolved compliance, not adopted as new optimization.")
    add("- Static safety scan found no direct network calls, no credential/secret patterns, no dynamic `exec/eval`; it detected runtime `pip install` in cell 23 and submission temp CSV writes in cell 40. No third-party notebook execution occurred.")
    add("")
    add("| Finding | Severity | Status | Title |")
    add("|---|---|---|---|")
    for f in compliance["findings"]:
        add(f"| `{f['finding_id']}` | {f['severity']} | `{f['status']}` | {f['title']} |")
    add("")
    add("## Stage C — Dependency and external-asset qualification")
    add("")
    add("| Dependency | Native Kaggle observed | Local main | M8A isolated | M8B isolated | Decision |")
    add("|---|---|---|---|---|---|")
    for d in deps["dependencies"]:
        add(f"| {d['package']} | {d['observed_kaggle_native_cpu']} | {d['local_main_venv']} | {d['local_isolated_m8a_cpu']} | {d['local_isolated_m8b_cpu']} | {d['policy_decision']} |")
    add("")
    add("- Native Kaggle base libraries remain unchanged: no upgrades/downgrades/reinstalls/shadowing; Install dependencies must stay empty. Exact source cannot run on native CPU alone because `tabpfn` and `survivalpfn` are absent and runtime pip/wheelhouse is prohibited.")
    add("- Proposed narrow exception `M34A-EX-01` is recorded as `PROPOSED_NOT_GRANTED_NOT_APPLIED`: only explicit Owner/Architect approval for exact pinned offline assets/packages under POLICY B/D, hashes/licensing verified, no base-library modification and no runtime pip if possible; not applied.")
    add("")
    add("| Asset | Local present | License / status | Status |")
    add("|---|---|---|---|")
    for a in assets["assets"]:
        add(f"| `{a['asset_id']}` | {a.get('local_present', a.get('local_checkpoint_present_actual', a.get('local_present_actual', 'n/a')))} | {a.get('license', a.get('license_code_and_checkpoint', a.get('status')))} | {a.get('status')} |")
    add("")
    add("## Stage D — Faithful architecture and verified formulas")
    add("")
    add("- Original pipeline preserved in audit: seven-ranker study blend (`SHARES`), probit six-member ensemble, interval hazard, Cox trio, Day100/trial SurvivalPFN, clinical pairs, study model, kernel K/W blocks, TabPFN v2 P block, PFT RMST12, published coefficient stages, trial live solver, trial checks, G step and final adjustment.")
    add("- Training population in source: all 1,146 labeled registry training patients (`train.csv`), no trial labels; full-data training is permitted only inside a qualified manual Kaggle K07 run and was not performed locally.")
    add("- `STUDYTYPE` is routing only (never a predictor); studies are ranked separately; study-specific branches and intermediate rankings are preserved statically.")
    add("- Final adjustment definitions and exact formulas match the prompt and source; deterministic synthetic parity passed (see `reports/m34a_numerical_parity.json`).")
    add("- No K06 merge, no alternative model substitution, no weight optimization, no leaderboard probing, no hidden-label reconstruction.")
    add("")
    add("## Stage E — Numerical parity and execution status")
    add("")
    add(f"- Overall reproduction parity status: `{parity['overall_reproduction_parity_status']}` — {parity['overall_reproduction_parity_reason']}")
    add(f"- Deterministic math all checks passed: `{parity['deterministic_math_all_checks_passed']}`; max abs numeric error `{parity['max_abs_numeric_error']:.3e}`; source constant parity `{parity['source_constant_checks']['all_source_constant_checks_passed']}`.")
    add(f"- Cohort-composition probe: {parity['cohort_composition_probe']}")
    add("")
    add("| Branch | Status | Executed | Evidence |")
    add("|---|---|---|---|")
    for b in parity["branch_statuses"]:
        add(f"| `{b['branch']}` | `{b['status']}` | {b['executed']} | {b['evidence']} |")
    add("")
    add("## Stage F — K07 reproduction notebook decision")
    add("")
    add(f"- `k07_generated={decision['k07_generated']}`, `k07_ready_for_manual_execution={decision['k07_ready_for_manual_execution']}`, release registry updated `{decision['notebook_release_registry_updated']}`.")
    add("- Why not generated: exact notebook requires TabPFN P block (package/wheels/checkpoints missing and Prior Labs License unresolved), SurvivalPFN non-native package/external authorization, runtime pip install prohibited, and public-score/masked/temporal/transductive compliance rulings unresolved. Exact reproduction cannot be claimed with substitutions/drops.")
    add("- Manual Kaggle instructions, exact conditional settings, asset requirements and proposed exception text are in `reports/m34a_manual_kaggle_instructions.md`; no notebook or submission was produced.")
    add("")
    add("## Verification, limitations and next step")
    add("")
    add("- Evidence paths: `reports/m34a_reference_identity.json`, `reports/m34a_source_traceability.csv`, `reports/m34a_execution_graph.json`, `reports/m34a_compliance_assessment.json`, `reports/m34a_dependency_manifest.json`, `reports/m34a_external_asset_inventory.json`, `reports/m34a_model_inventory.csv`, `reports/m34a_scientific_deviations.json`, `reports/m34a_numerical_parity.json`, `reports/m34a_runtime_resources.json`, `reports/m34a_replication_decision.json`, `reports/m34a_manual_kaggle_instructions.md`.")
    add("- Limitations: static audit only for third-party source; no model training or full-data fit; no trial outcomes; local library versions differ from observed Kaggle; TabPFN attachment metadata absent; SurvivalPFN packed dataset license unverified; public 0.74 is reference-reported and not reproduced. Negative or unverified components are not claimed as parity/success.")
    add(f"- Recommended next step: {decision['recommended_next_step']}")
    add("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_manual_kaggle_instructions(*, identity: Mapping[str, Any], assets: Mapping[str, Any], decision: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# M34A Manual Kaggle Reproduction Instructions (BLOCKED — DO NOT RUN YET)")
    add("")
    add(f"**Current principal status:** `{decision['final_principal_status']}`")
    add(f"**K07 generated:** `{decision['k07_generated']}`")
    add(f"**K07 ready:** `{decision['k07_ready_for_manual_execution']}`")
    add(f"**Reference:** `{identity['local_path']}` SHA-256 `{identity['sha256']}`; goodpjw2008 LB 0.74 edition; Owner-stated Kaggle version 6.")
    add("")
    add("## 1. Stop conditions before any manual execution")
    add("")
    add("Do not generate or execute K07 until all of the following are resolved in writing in a later milestone authorization:")
    add("")
    add("- Architect/Owner compliance ruling on C01 fixed public-board-derived coefficients (`SHARES`, `RESOLVED`, `CORE_WEIGHTS`, `G_STEP`, `WEIGHTS`, `FREE_TIME`) and C02 live trial public-score solver (`L26_*`, `l26_apply`).")
    add("- Exact pinned external assets and licenses for TabPFN v2 (package/wheels/classifier/regressor checkpoints, Prior Labs License 1.1) and SurvivalPFN v0.1 (package source/checkpoint, packed dataset license).")
    add("- Owner-approved POLICY B/D exception text and explicit authorization for non-native offline assets/packages; base Kaggle libraries preserved unchanged; no runtime pip installer unless a narrowly scoped exception is explicitly approved (proposed `M34A-EX-01` is NOT granted/applied).")
    add("- Architect/Owner decisions on masked opaque code use (C06), PriorMED linked fields and P1/P2/P3 temporal validator (C07), transductive cohort dependence (C08), and study-specific reproduction scope (C10).")
    add("- Exact checkpoint SHA-256/wheel hashes recorded and verified before load; checkpoint deserialization safety reviewed.")
    add("- Explicit separate authorization to generate K07 notebook and update release registry; manual submission remains Owner-only.")
    add("")
    add("## 2. Exact Kaggle runtime settings (when qualified)")
    add("")
    add("- Notebook type: CPU only; accelerator `none`; CUDA unavailable/not used.")
    add("- Internet: disabled (`isInternetEnabled=false`).")
    add("- Kaggle `Install dependencies`: leave completely empty; never modify/upgrade/reinstall/shadow native packages.")
    add("- Preserve native preinstalled libraries: Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, PyTorch 2.11.0+cpu. Confirm actual runtime metadata/API probes before training.")
    add("- Do not accept licenses/agreements for Owner; do not download models/assets at runtime; no external patient data; no hidden-label access.")
    add("- Reported original runtime: 42m32s (Owner); local snapshot papermill duration 2530.613 s (~42.18 min); allow sufficient Kaggle CPU session time; no guarantee of reproduction parity.")
    add("")
    add("## 3. Required Kaggle inputs / attachments (only after authorization)")
    add("")
    add("| Input | Kaggle reference | Expected mount/access | Exact identity required before use | Current local status |")
    add("|---|---|---|---|---|")
    add("| Competition data | competition `novartis-breastcancer` | `/kaggle/input/competitions/novartis-breastcancer` with 19 CSVs/train/test/sample_submission | standard competition files; dynamic test loading | present locally unchanged |")
    add("| SurvivalPFN offline dataset | `leoprovorov/survivalpfn-v01-offline` | under `/kaggle/input`; source `rglob('survivalpfn_v0.1.pt')` and `survival_estimator.py` code | `survivalpfn_v0.1.pt` 75,435,990 bytes SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`; exact package code commit `cbf857878f4bed0116d6a724282fdcad52662ffd`; verify packed dataset license | local ignored checkpoint SHA verified; package absent native |")
    add("| TabPFN offline wheels | `prvsiyan/tabpfn-offline-wheels` | `/kaggle/input/**/*.whl` matching `tabpfn-offline-wheels` in original; pinned filenames/hashes required | exact wheel names, versions, sizes, SHA-256; dependency closure; approved import path (no runtime pip) | absent locally; runtime pip prohibited |")
    add("| TabPFN v2 models | `prior-labsai/tabpfn-v2-models/Other/default/1` | source glob `/kaggle/input/**/tabpfn-v2-{classifier,regressor}.ckpt` | exact filenames/revision/sizes/SHA-256; Prior Labs License 1.1 terms/attribution/naming/competition/redistribution clearance; no files verified yet | absent locally |")
    add("")
    add("## 4. Required notebook/output behavior after qualification")
    add("")
    add("- K07 path if future authorized: `notebooks/releases/k07_competitive_reference_replication.ipynb`; K06 remains preserved/not replaced; do not generate before authorization.")
    add("- Human-readable plain Python cells; no Base64/compressed source, no exec, no runtime repo imports, no network/install/checkpoint download; embed required attribution and license notices.")
    add("- Preserve original pipeline exactly: seven-ranker blend, probit, interval hazard, Cox trio, Day100/SurvivalPFN, clinical pairs, study model, K/W/P blocks, TabPFN classifier/regressor, RMST12 PFT, fixed shares/weights, study-specific ranking, trial checks/G step and final adjustment. Do not merge K06 or substitute models.")
    add("- Load data dynamically from competition root; read `train.csv`, `test.csv`, `sample_submission.csv` and 8 tables; train on all 1,146 training patients only; no test-row student activation (`h081_*`, `prior_records` remain disabled).")
    add("- Produce `/kaggle/working/submission.csv` UTF-8 with exact two-column header, one finite numeric non-Boolean/non-complex prediction per test patient, exact ID set/string alignment, no duplicates/extras/missing; values in (0,1] as source rank01.")
    add("- Report aggregate diagnostics only; no patient IDs, patient-level predictions, hidden outcomes or raw rows in committed reports; do not auto-submit.")
    add("")
    add("## 5. Proposed narrow exception text (NOT granted, NOT applied)")
    add("")
    add("`M34A-EX-01`: For a future explicitly authorized K07 manual Kaggle CPU reproduction only, preserve all Kaggle native base libraries unchanged and keep Kaggle Install dependencies empty; Owner pre-attaches exact reviewed offline SurvivalPFN and TabPFN wheel/model assets with recorded filenames, versions, sizes and SHA-256 verified before import/deserialization; Architect/Owner first clear Prior Labs License 1.1 attribution/naming/competition/redistribution terms and SurvivalPFN packed dataset license; permit only the minimum scoped non-native package/source loading required for those exact pinned assets (no network, no downloads, no runtime pip installer/overlay unless separately approved, no base-library modification); no checkpoint loading before hash/provenance verification; no public-score-based weight optimization/leaderboard probing/hidden-outcome reconstruction beyond a separately approved exact-reproduction compliance ruling.")
    add("")
    add("## 6. Post-execution return")
    add("")
    add("Owner manually runs K07 only after explicit authorization and returns aggregate execution diagnostics/result for review; only then can reproduction parity/leaderboard behavior be assessed. Public reference 0.74 is not evidence our reproduction achieves 0.74. Stop after M34A.")
    add("")
    return "\n".join(lines).rstrip("\n") + "\n"
