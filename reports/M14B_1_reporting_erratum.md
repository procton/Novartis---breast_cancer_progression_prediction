# M14B.1 — Reporting Erratum: Protected-Evidence Counts in M14B Markdown vs Authoritative Runtime JSON

Date: 2026-12-27 | Milestone: M15 | Erratum version: `m14b-1-reporting-erratum-v1`

## Discrepancy

- Historical M14B Markdown `reports/M14B_external_supervised_survival_transfer.md` contains the line:
  - `- Protected evidence integrity PASS: 0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts verified unchanged; no repository-root `submission.csv`.`
  which states **0** tracked files, **0** raw CSVs, **0** M14A reports and **0** private reference artifacts.
- The authoritative M14B runtime JSON `reports/m14b_runtime_resources.json` records under `protected_evidence_integrity`:
  - `protected_files_verified = 586`, `raw_csvs_verified = 19`, `m14a_reports_verified = 9`, `private_reference_artifacts_verified = 4`, `status = PASS`.

## Independent verification of actual M14B evidence

- Re-ran M14B `verify_protected_evidence` against the locked M14B config (`configs/m14b_external_survival_transfer.json` SHA-256 `d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f`) using current repository files: **PASS** with `protected_files_verified = 586`, `raw_csvs_verified = 19`, `m14a_reports_verified = 9`, `private_reference_artifacts_verified = 4`.
- This matches the runtime JSON exactly. The Markdown zeros were a report-rendering defect only; no protected file, raw CSV, M14A report, private reference artifact or M14B scientific result was corrupted or missing.
- Historical M14B Markdown SHA-256 remains `ba194f47b48f451d3cf35b951e80234d5a4fa074dee3f27ff76ee4f3677574d1`; historical M14B runtime JSON SHA-256 remains `9b041664ec311c533cea73f06d439601cfeb29ea6337bba8d991020954132745`. Both historical artifacts were preserved byte-unchanged and were NOT overwritten.

## Root cause and correction

- Root cause: `build_markdown_report` in `src/novartis_pfs/m14b/runner.py` read top-level keys `runtime.get('protected_files_verified', 0)`, `runtime.get('raw_csvs_verified', 0)`, `runtime.get('m14a_reports_verified', 0)` and `runtime.get('private_reference_artifacts_verified', 0)`. The runtime JSON stores these counts only inside the nested `protected_evidence_integrity` object, so every lookup defaulted to 0.
- Pre-fix M14B runner source SHA-256: `8fd05acebfb53834656d80ea01430f6f32e84fafc565497fabb4d2edeb697c0b`. Post-fix runner source SHA-256: `059cc761c7655af643594e19a9d37abb515469d23b927cc8a87029598cadf83b` (permitted defect-fix file; M14B historical reports/configs/code evidence hashes unaffected).
- Correction: added `protected_evidence_counts_from_runtime(runtime)` which reads authoritative counts from the nested `protected_evidence_integrity` mapping (with backwards-compatible top-level fallback) and changed `build_markdown_report` to use it. On the historical runtime JSON this accessor returns exactly 586 tracked files, 19 raw CSVs, 9 M14A reports and 4 private reference artifacts.
- No historical M14B report was regenerated or overwritten; the M14B scientific conclusion (`M14B_NEGATIVE_SCREENING_RESULT`) is unchanged. M15 adds a regression test verifying the corrected accessor and counts.

## Corrected line for future regeneration

`- Protected evidence integrity PASS: 586 tracked files, 19 raw CSVs, 9 M14A reports and 4 private reference artifacts verified unchanged; no repository-root `submission.csv`.`
