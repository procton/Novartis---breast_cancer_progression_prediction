# M25B.1 — Release Inventory Isolation and Regression Integrity Repair

**Status: `M25B_1_BLOCKED_REGRESSION_INTEGRITY`** · Date `2026-12-28` · Starting checkpoint `67106d28325d2278708874966f08eb3d9eded47c`

## Problem and root cause
The M25B release added K05 in `notebooks/` root and extended 14 historical notebook-inventory test lists by one `k05_enhanced_three_family_ensemble.ipynb` line. Those 14 historical test files are protected by frozen M12A–M24B SHA-256 manifests, causing 23 historical protected-evidence regression failures. No scientific, runtime, notebook, or new M25 functional assertion failed.

## Engineering-only resolution
1. **Historical tests restored byte-for-byte:** all **14** historical test files listed in the prior `reports/k05_protected_evidence_audit.json` authorized-test-extension list were restored from accepted pre-M25 checkpoint `a78784740e5b55786fe879f0346c4324b0296b56`. Each showed exactly the authorized one-line inventory addition relative to parent `67106d2`; restoration removed only that line. Current SHA-256 equals the pre-M25 accepted bytes for **14/14** files.
2. **Release directory:** K05 moved byte-for-byte to `notebooks/releases/k05_enhanced_three_family_ensemble.ipynb` (old root path absent, no duplicate). Notebook identity unchanged:
   - SHA-256 `d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45`
   - size **608,894 bytes**; 62 cells (17 Markdown / 45 code); 15 sections; 304 authoritative definitions; deterministic regeneration byte-identical.
3. **External deployment metadata:** `configs/release_notebook_inventory.json` (SHA-256 `9776ca5d5675b647ab360c4ed9c5a405507270923d226c29e14673720ee8900b`) and `src/novartis_pfs/m25/release_inventory.py` govern release path, candidate, hash, size, scientific-definition hash, provenance reference, accepted status and config identity. Locked `configs/k05_experimental_calibration.json` and authoritative model/pipeline definitions remain byte-unchanged; the embedded legacy `deployment.notebook_path` value is retained solely for exact notebook/config/scientific identity.
4. **Permanent policy:** `notebooks/` root is frozen historical K01–K04.1a, `notebooks/research/` is research-only, and all future K05+/K06+ release notebooks use `notebooks/releases/` without editing frozen historical tests. Recorded in ADR-090 and AGENTS/current docs.
5. **Updated current path/provenance metadata:** `reports/k05_notebook_provenance.json` (new SHA-256 `382df82908e85e9ff4f85f23923be6f59a3d5d7b73f27d634c36a9aaad734c98`), `reports/k05_notebook_generation.json`, parity local path metadata, offline dependency report, current readiness/release reports, docs and current K05 tests. All scientific results and non-path parity/development evidence are unchanged.

## Verification summary
- **Historical test restoration:** 14/14 byte-identical to `a78784740e5b55786fe879f0346c4324b0296b56`; parent diff solely the one authorized line removed.
- **Historical protected manifests/evidence:** unchanged vs parent `67106d28325d2278708874966f08eb3d9eded47c`; `reports/k05_protected_evidence_audit.json` PASS with **1,271** protected tracked files verified, 19 raw CSVs, M3 frozen files, 4 private M9.4B artifacts hash-only, 15 M23 private checkpoints metadata-only, third-party notebook unchanged, no root submission, no authorized test-inventory exception remaining.
- **K05 identity:** notebook byte-identical to parent checkpoint; config SHA `6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75`; scientific definition SHA `81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541`; model-definition files unchanged; native runtime compatibility/parity evidence statuses remain PASS; both profiles supported; submission semantics unchanged; no new full-data training performed.
- **Release inventory audit:** `reports/k05_release_inventory_audit.json` PASS; release directory exactly one K05 notebook; historical root exactly six accepted K01–K04.1a notebooks; research exactly four accepted research notebooks; no duplicate K05 in root; provenance source definitions/cell mapping verified; deterministic regeneration matches exact notebook bytes.
- **Focused tests:** `tests/test_m25b_1_release_inventory.py` plus all M25/K05 focused tests — result recorded below.
- **Full local regression:** **878 passed, 2 failed, 0 skipped, 2 warnings** in 372.34 s (GNU wall 6:12.86; max RSS 432,068 KiB; CPU-only). Both remaining failures are the frozen M17A protected-evidence tests (`test_m17a_config_support.py::test_m17a_protected_evidence_and_helper_parsing`, `test_m17a_evidence.py::test_m17a_deliverables_hashes_canonical_and_preservation`). Root cause: frozen `src/novartis_pfs/m17a/runner.py::verify_protected_evidence` hardcodes `allowed_notebooks` to the six historical root notebooks plus four research notebooks and raises on any tracked `.ipynb` outside that set. K05 is now correctly tracked at `notebooks/releases/k05_enhanced_three_family_ensemble.ipynb`; `git ls-files` therefore returns it and frozen M17A rejects it as an unexpected tracked notebook. `src/novartis_pfs/m17a/runner.py` is itself SHA-256-protected by `configs/m19_asymmetric_residual_survival.json` (760-file manifest), which in turn is SHA-256-referenced by M20/M21/M22/M23/M24B protected chains. Resolving this second historical allowlist conflict requires Architect/Owner-authorized versioned handling of frozen M17A code/manifests; modifying it, weakening its check, or dynamically bypassing/suppressing it is explicitly outside M25B.1 scope.

## Deliverables
- `configs/release_notebook_inventory.json`
- `src/novartis_pfs/m25/release_inventory.py`
- `scripts/run_m25b_1_release_inventory_audit.py`
- `reports/k05_release_inventory_audit.json`
- `reports/M25B_1_release_inventory_integrity.md`
- `tests/test_m25b_1_release_inventory.py`
- ADR-090 in `docs/DECISIONS.md`; updated AGENTS/STATUS/EXPERIMENTS/ROADMAP/current K05 reports/tests.

## Final status
**`M25B_1_BLOCKED_REGRESSION_INTEGRITY`**. All requested release-inventory isolation, 14-file historical test restoration, K05 byte identity/compatibility preservation, documentation, ADR, and audit deliverables are complete; 2 frozen M17A allowlist tests remain blocked on historical protected source/manifests as detailed above. Stop after M25B.1; no M25C/M26, no promotion, no Kaggle execution/submission.
