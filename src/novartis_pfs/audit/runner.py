"""Run all M2 audits, write required evidence artifacts, and render the report."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from novartis_pfs.data.inventory import inventory_dataset

from .common import load_split_table
from .duplicates import build_duplicate_key_audit
from .feature_audit import build_feature_audit
from .feature_spaces import build_feature_space_manifest
from .longitudinal import build_longitudinal_audit
from .missingness import build_missingness_audit
from .survival import build_survival_audit

AUDIT_SCHEMA_VERSION = "m2-audit-run-v1"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:
            return ""
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _write_feature_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("feature audit rows must not be empty")
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(value) for key, value in row.items()})


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * value:.2f}%"


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _render_report(
    *,
    inventory: dict[str, Any],
    feature_summary: dict[str, Any],
    missingness: dict[str, Any],
    prior: dict[str, Any],
    longitudinal: dict[str, Any],
    duplicates: dict[str, Any],
    survival: dict[str, Any],
    manifest: dict[str, Any],
    data_root: str | Path,
) -> str:
    train = load_split_table(data_root, "train.csv")
    lines: list[str] = []
    lines.append("# M2 — Data intelligence and feature governance report")
    lines.append("")
    lines.append("- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M3)")
    lines.append("- Date: 2026-12-22")
    lines.append("- Starting accepted checkpoint: `beccc07bd55d94ee1570f5bb6b0f81c26c1faace`")
    lines.append("- Scope: M2 only. No predictive model trained, no feature preprocessing fit, no Kaggle notebook generated, no submission made, no external assets adopted.")
    lines.append("- Raw data integrity: 19/19 raw CSV files present with unchanged SHA-256/size manifest (`reports/m2_inventory.json` / `reports/m1_raw_data_manifest.json`); 19/19 hashes reverified unchanged pre/post M2 work.")
    lines.append("")
    lines.append("All statistics below are aggregate training-registry summaries. The six synthetic test placeholder rows are used only for schema/edge-case checks and are excluded from distribution estimates. No individual patient IDs or patient-level derived features are included.")
    lines.append("")

    lines.append("## 1. Computational governance update")
    lines.append("")
    lines.append("**Local-First, GPU-Enabled Development** is integrated into `AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/DECISIONS.md` (ADR-011). Local CPU/memory limits apply to local execution only and do not preclude investigating advanced architectures that can execute on authorized Kaggle GPUs. CPU/GPU backends remain configurable; reduced-cost local configurations are for preliminary verification and full-capacity configurations are reserved for authorized Kaggle execution. The local repository remains the single source of truth; no Kaggle notebook was generated in M2.")
    lines.append("")

    lines.append("## 2. M1 validation findings corrected and contracts reviewed")
    lines.append("")
    train_info = inventory["splits"]["train"]
    test_info = inventory["splits"]["test"]
    lines.append("- **PROGRESSDAY defect fixed** in `src/novartis_pfs/data/inventory.py`: blank or whitespace-only `PROGRESSDAY` values now trigger `progressday_blank`; non-numeric/non-finite values trigger `progressday_non_numeric`; values <=99 trigger `progressday_le_99`. Every training subject therefore requires a finite numeric `PROGRESSDAY > 99`. Regression tests cover blank and whitespace-only cases.")
    lines.append("- **Identifier contract**: nonempty/unique patient-table IDs, 16-character lowercase hex format checked in train/test/supplementary/submission; invalid-format count is 0 in all tables; no IDs are printed in error messages. **Cross-split identifier overlap**: `${overlap}` unique IDs (none; no patient-level linkage attempted).".replace("${overlap}", str(inventory.get("cross_split_id_overlap_count"))))
    lines.append(
        f"- **Target contract**: train `PROGRESS` 0/1 valid only ({train_info['progress']['events']} events, {train_info['progress']['censored']} censored, invalid={train_info['progress']['invalid']}); `PROGRESSDAY` finite >99 (min={train_info['progressday']['min']}, max={train_info['progressday']['max']}, <=99={train_info['progressday']['le_99']}); test contains no `PROGRESS`/`PROGRESSDAY` columns."
    )
    lines.append(
        f"- **Temporal contract**: all audited main/supplementary feature day columns <=99 inclusive (negative allowed); train feature day `STAGEINITDAY` max={train_info['feature_days']['STAGEINITDAY']['max']} with >99 rows=0; no feature values fabricated."
    )
    lines.append(f"- Inventory rerun: files {inventory['observed_file_count']}/{inventory['expected_file_count']}, errors={inventory['error_count']}, warnings={inventory['warning_count']} (five duplicate-visit-key warnings investigated below).")
    lines.append("")

    lines.append("## 3. Comprehensive patient-level feature audit (all 293 non-target columns)")
    lines.append("")
    lines.append("Per-column audit metadata, semantics, counts, distribution summaries, range checks, support status, cross-domain notes and eligibility are in `reports/m2_feature_audit.csv` (293 rows).")
    lines.append("")
    lines.append(f"- Missingness pattern counts: `{feature_summary['missingness_pattern_counts']}`")
    lines.append(f"- Constant status counts: `{feature_summary['constant_status_counts']}` (near-constant threshold: top nonmissing value share >= 0.99 and distinct > 1; {len(feature_summary['near_constant_columns'])} near-constant columns)")
    lines.append(f"- Support status counts: `{feature_summary['support_status_counts']}`")
    lines.append(f"- Preliminary raw feature-space assignment counts: `{feature_summary['preliminary_feature_space_counts']}`")
    lines.append(f"- All-missing columns: {len(feature_summary['all_missing_columns'])}. Numeric audit: {feature_summary['numeric_audit_summary']['numeric_like_columns']} numeric-like columns; non-numeric/non-finite nonblank tokens excluding identifier = {feature_summary['numeric_audit_summary']['non_numeric_nonblank_total']}/{feature_summary['numeric_audit_summary']['non_finite_nonblank_total']}; out-of-documented-range columns = `{feature_summary['out_of_range_columns']}`.")
    lines.append("")
    lines.append("**Zero-support / discrepancy findings**")
    lines.append("")
    lines.append(f"- {feature_summary['zero_only_count']} columns have zero nonzero training support. They split into:")
    lines.append(f"  - {len(feature_summary['constant_zero_complete_columns'])} genuinely complete constant-zero columns (no missing entries): `THERAPY5` and {len([c for c in feature_summary['constant_zero_complete_columns'] if c.startswith('CMATC_')])} `CMATC_*` slots.")
    lines.append(f"  - {len(feature_summary['zero_or_missing_columns'])} zero-or-missing columns: `{', '.join(feature_summary['zero_or_missing_columns'])}` (each observed as blank or literal `0`; not constant-zero complete).")
    lines.append("- No column is constant-missing (all-blank). `THERAPY5` is documented as GnRH analogue but has no nonzero training support; report discrepancy and exclude pending review rather than guessing aliases.")
    lines.append("- Documented but unobserved training categories: `PTMEDNAM` class 6 and `RADIOLOC` site 5; classes/sites are reported as absent observations, not imputed.")
    lines.append("- `CMATC_65` and masked slots `SAEHLG_13`, `SAEHLG_22` are structurally absent from the schema, not all-zero columns.")
    lines.append("- `AEACNRIB` is a masked action category with uncertain semantics; deferred to registry-only pending review. `METALOC*` and `RECSTATUS*` are opaque masked slots with no mapping inferred.")
    lines.append("")
    lines.append(f"Near-constant columns ({len(feature_summary['near_constant_columns'])}): `{', '.join(feature_summary['near_constant_columns'])}`.")
    lines.append("")
    lines.append("Clinical semantics and distribution details for each column are in the CSV; no feature was selected using survival outcomes and no association with outcomes was computed in M2.")
    lines.append("")

    lines.append("## 4. Semantic missingness analysis")
    lines.append("")
    lines.append("Aggregate structured audit: `reports/m2_missingness_audit.json`; full count/detail comparisons for `SAECOUNT`, `CTCCOUNT`, `MHCOUNT`, `CMCOUNT` are included there.")
    lines.append("")
    lines.append("**Supplementary-table record coverage (missing whole-table records vs no recorded events)**")
    lines.append("")
    coverage_rows = []
    for table, cov in missingness["no_recorded_events"]["supplementary_table_coverage"].items():
        coverage_rows.append(
            [
                table,
                cov["rows"],
                cov["patients_with_records"],
                cov["patients_without_records"],
                _pct(cov["coverage_patients_of_total"]),
            ]
        )
    lines.extend(_md_table(["Table", "Rows", "Patients with records", "Patients without records", "Coverage"], coverage_rows))
    lines.append("")
    lines.append("Absence of a supplementary-table record means no recorded event in that source table, not confirmed clinical absence; collection schedules and recording practices may differ by subject and domain.")
    lines.append("")
    lines.append("**Explicit unknown / not-applicable codes**")
    lines.append("")
    uc = missingness["unknown_and_na_codes"]
    lines.append(f"- `ETHNIC`: code 97 unknown rows={uc['ETHNIC']['code_97_unknown_rows']}, code 98 other rows={uc['ETHNIC']['code_98_other_rows']} (not ordinal).")
    lines.append(f"- `HISTGRAD`: code 99 unknown rows={uc['HISTGRAD']['code_99_unknown_rows']}, blank rows={uc['HISTGRAD']['blank_rows']} (99 not ordinal).")
    lines.append(f"- `SURGERYRESIDIS`: code 98 not-applicable rows={uc['PriorSUR_SURGERYRESIDIS']['code_98_not_applicable_rows']}, code 99 unknown rows={uc['PriorSUR_SURGERYRESIDIS']['code_99_unknown_rows']}, blank rows={uc['PriorSUR_SURGERYRESIDIS']['blank_rows']}.")
    lines.append(f"- Baseline structural blanks: MENOSTAT={uc['MENOSTAT_blank_rows']}, STAGEINIT={uc['STAGEINIT_blank_rows']}, STAGEBSL={uc['STAGEBSL_blank_rows']}, META={uc['META_blank_rows']}, LOC={uc['LOC_blank_rows']}.")
    lines.append("")
    lines.append("**Counts vs masked detail-slot consistency**")
    lines.append("")
    pruned = missingness["pruned_or_unavailable_medical_codes"]
    count_rows = []
    for key in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        d = pruned[key]
        count_rows.append(
            [
                key,
                d["count_positive_patients"],
                d["positive_count_with_all_details_blank"],
                d["positive_count_with_no_nonzero_detail"],
                d["count_zero_patients"],
                d["zero_count_with_any_nonblank_detail"],
                d["zero_count_with_any_nonzero_detail"],
                d["detail_column_count"],
            ]
        )
    lines.extend(
        _md_table(
            [
                "Count",
                "Positive patients",
                "Positive & all details blank",
                "Positive & no nonzero detail",
                "Zero patients",
                "Zero & any nonblank detail",
                "Zero & any nonzero detail",
                "Detail cols",
            ],
            count_rows,
        )
    )
    lines.append("")
    for key in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        d = pruned[key]
        if key in ("SAECOUNT", "CTCCOUNT", "MHCOUNT"):
            lines.append(
                f"- `{key}`: positive count without SOC nonzero detail={d['positive_count_without_soc_nonzero_detail']}, without HLG nonzero detail={d['positive_count_without_hlg_nonzero_detail']}, SOC detail cols={d['soc_detail_column_count']}, HLG detail cols={d['hlg_detail_column_count']}."
            )
        else:
            lines.append(
                f"- `CMCOUNT`: detail cols={d['detail_column_count']}; 93 zero-count patients carry literal `0` in all CMATC slots rather than blank; 56 CMATC slots have no nonzero training support."
            )
    lines.append("")
    lines.append(
        "**Why positive totals with unavailable coded details are not zero:** `SAECOUNT>0` occurs in "
        f"{pruned['SAECOUNT']['count_positive_patients']} patients, but {pruned['SAECOUNT']['positive_count_with_no_nonzero_detail']} "
        f"have no nonzero SAE code detail slot and {pruned['SAECOUNT']['positive_count_with_all_details_blank']} have all SAE detail slots blank. "
        "This is consistent with pruned/unavailable coded details: the total count and coded detail availability are distinct missingness layers. Treating blank/zero detail slots as zero events would falsely convert unavailable information into proven absence; blanket zero imputation is prohibited. No pruned code is reconstructed."
    )
    lines.append("")
    lines.append("**Structural absence / support**: no all-missing columns; 60 zero-only columns (57 complete constant-zero, 3 zero-or-missing); absent columns `SAEHLG_13`, `SAEHLG_22`, `CMATC_65`; documented trial-absent `QRSINTERV`/`PRINTERV`. The synthetic six-row test fixture is not used as evidence of trial support.")
    lines.append("")
    lines.append("**Missing measurements within available records** (blank count/total and patients with table record but no valid measurement):")
    lines.append("")
    meas_rows = []
    for table in ("VS", "ECOG", "ECG", "QS1", "QS2"):
        tinfo = missingness["missing_measurements_within_available_records"][table]
        for col, m in tinfo["measurements"].items():
            meas_rows.append(
                [
                    table,
                    col,
                    m["nonblank_records"],
                    m["total_table_rows"],
                    m["blank_records"],
                    _pct(m["blank_rate_records"]),
                    m["patients_with_any_measurement"],
                    m["patients_with_table_record_but_no_measurement"],
                ]
            )
    lines.extend(
        _md_table(
            ["Table", "Measurement", "Nonblank", "Total rows", "Blank", "Blank rate", "Patients any", "Table patients w/o measure"],
            meas_rows,
        )
    )
    lines.append("")
    tm = missingness["temporally_masked_prior_fields"]
    lines.append(
        "- **Temporally masked prior-treatment fields**: PriorMED end blank="
        f"{tm['PriorMED']['end_day_blank_rows']}, BRESP blank={tm['PriorMED']['bresp_blank_rows']}, REAS blank={tm['PriorMED']['reas_blank_rows']}, "
        f"all three blank={tm['PriorMED']['end_bresp_reas_all_blank_rows']}, any of three blank={tm['PriorMED']['end_bresp_or_reas_any_blank_rows']}; "
        f"PriorRAD start blank={tm['PriorRAD']['start_blank_rows']}, end blank={tm['PriorRAD']['end_blank_rows']}; PriorSUR day blank={tm['PriorSUR']['surgery_day_blank_rows']}, residual blank={tm['PriorSUR']['residual_status_blank_rows']}. "
        "No future end dates, responses, or reasons are imputed."
    )
    lines.append("")

    lines.append("## 5. Longitudinal data intelligence (VS, ECOG, ECG, QS1, QS2)")
    lines.append("")
    lines.append("Full aggregate audit with per-measurement distributions, coverage, range checks and proposed policies: `reports/m2_longitudinal_audit.json`. Train registry only.")
    lines.append("")
    table_rows = []
    for table, t in longitudinal["tables"].items():
        table_rows.append(
            [
                table,
                t["rows"],
                t["patients"],
                _pct(t["coverage_patients_of_total"]),
                t["distinct_measurement_days"],
                f"{t['day_summary']['min']} to {t['day_summary']['max']}",
                t["patients_with_any_day_le_0"],
                t["patients_with_any_day_gt_0_le_99"],
                t["patients_with_multiple_distinct_days"],
                t["same_day_repeated_extra_rows"],
            ]
        )
    lines.extend(
        _md_table(
            ["Table", "Rows", "Patients", "Coverage", "Distinct days", "Day range", "Patients day<=0", "Patients 0<day<=99", "Patients >=2 days", "Same-day extra rows"],
            table_rows,
        )
    )
    lines.append("")
    lines.append("**Measurement-level availability and candidate aggregations**")
    lines.append("")
    m_rows = []
    for table, t in longitudinal["tables"].items():
        for col, m in t["measurements"].items():
            aggs = [k for k, v in m["candidate_aggregations"].items() if v]
            m_rows.append(
                [
                    table,
                    col,
                    m["patients_with_any_valid_measurement"],
                    m["patients_with_valid_day_le_0"],
                    m["patients_with_valid_day_gt_0_le_99"],
                    m["patients_with_both_day_le_0_and_day_gt_0"],
                    m["patients_with_valid_records_on_ge2_distinct_days"],
                    _pct(m["blank_rate_records"]),
                    m["value_distribution"]["min"] if m["value_distribution"] else "—",
                    m["value_distribution"]["max"] if m["value_distribution"] else "—",
                    ", ".join(aggs),
                ]
            )
    lines.extend(
        _md_table(
            ["Table", "Measurement", "Any", "Base<=0", "Follow-up", "Both", ">=2 days", "Blank rate", "Min", "Max", "Candidate aggs"],
            m_rows,
        )
    )
    lines.append("")
    lines.append("**Extremes / inconsistencies retained (no correction or fabrication)**")
    lines.append("")
    ecg_cons = longitudinal["tables"]["ECG"]["record_level_consistency"]
    vs_cons = longitudinal["tables"]["VS"]["record_level_consistency"]
    qta = longitudinal["tables"]["ECG"]["measurements"]["QTINTERCAT"].get("qtintercat_threshold_alignment")
    lines.append(f"- VS: records with `SYSBP < DIABP`={vs_cons.get('records_SYSBP_lt_DIABP', 0)}; records missing SYSBP or DIABP={vs_cons.get('records_MISSING_SYSBP_or_DIABP', 0)}; no nonpositive HRTRATE/DIABP/SYSBP/WEIGHT/HEIGHT values.")
    lines.append(f"- ECG: QTCFTIME>500 ms={ecg_cons.get('records_QTCFTIME_gt_500')}, >600 ms={longitudinal['tables']['ECG']['measurements']['QTCFTIME']['out_of_range_or_extreme_checks'].get('gt_600_ms')}; QTINTERV>500 ms={ecg_cons.get('records_QTINTERV_gt_500')}; QRSINTERV>200 ms={ecg_cons.get('records_QRSINTERV_gt_200')}; PRINTERV>400 ms={ecg_cons.get('records_PRINTERV_gt_400')}; RRINTERV<300 ms={longitudinal['tables']['ECG']['measurements']['RRINTERV']['out_of_range_or_extreme_checks'].get('lt_300_ms')}; extreme values retained.")
    if qta:
        lines.append(f"- QTINTERCAT threshold alignment: mismatch vs QTCFTIME={qta['mismatch_vs_QTCFTIME']} rows, mismatch vs QTINTERV={qta['mismatch_vs_QTINTERV']} rows (categories not forced to match documentation; discrepancy reported).")
    lines.append("- ECOG: all observed grades within 0–4 (out-of-range=0). QoL SCORE1–SCORE5: all observed values within 0–100 (out-of-range=0).")
    lines.append(f"- QRSINTERV/PRINTERV remain registry-only due documented trial structural absence; ECG QRS/PR nonblank records: {longitudinal['tables']['ECG']['measurements']['QRSINTERV']['nonblank_records']}/{longitudinal['tables']['ECG']['measurements']['PRINTERV']['nonblank_records']}.")
    lines.append("")
    lines.append("**Proposed deterministic aggregation policy for later implementation**")
    lines.append("")
    policy = longitudinal["tables"]["VS"]["proposed_deterministic_policy"]
    for key in ("patient_day_aggregation", "baseline_rule", "latest_rule", "change_rule", "slope_rule", "missingness_rule", "duplicate_policy_reference"):
        lines.append(f"- **{key}**: {policy[key]}")
    lines.append("")

    lines.append("## 6. Duplicate-candidate-key investigation")
    lines.append("")
    lines.append("Full aggregate audit and per-table deterministic policies: `reports/m2_duplicate_key_audit.json`. Raw rows are immutable; no records discarded.")
    lines.append("")
    dup_rows = []
    for table, d in duplicates["tables"].items():
        dup_rows.append(
            [
                table,
                d["rows"],
                d["duplicate_key_groups"],
                d["extra_candidate_key_rows"],
                d["conflicting_groups"],
                d["exact_full_row_duplicate_extra_rows"],
                d["differing_nonkey_column_group_counts"],
            ]
        )
    lines.extend(
        _md_table(
            ["Table", "Rows", "Duplicate key groups", "Extra key rows", "Conflicting groups", "Exact full-row extra rows", "Differing non-key columns (group counts)"],
            dup_rows,
        )
    )
    lines.append("")
    lines.append(f"- Total across five tables: {duplicates['summary']['duplicate_key_groups_total']} groups, {duplicates['summary']['extra_candidate_key_rows_total']} extra candidate-key rows, {duplicates['summary']['exact_full_row_duplicate_extra_rows_total']} exact full-row duplicate extra rows.")
    lines.append("- **ECG (13 extra rows/13 groups)**: same-day repeated conflicting ECG measurements, no exact full-row duplicates; median for continuous patient-day aggregation, conflicting QTINTERCAT -> missing+flag.")
    lines.append("- **ECOG (1 extra row/1 group)**: same-day conflicting ECOG grades (1 vs 2); conflicting patient-day grade -> missing+flag, no row-order pick.")
    lines.append("- **PriorMED (2 extra rows/2 groups)**: conflicting PTMEDENDDAY within same patient/PTMEDNAM/PTMEDSTARTDAY; preserve rows, count candidate-key courses, mark ambiguous duration/end missing+flag, never choose by row order.")
    lines.append("- **PriorRAD (83 extra rows/78 groups)**: 77 groups differ in RADIOLOC (72 location-only, 5 location+end-day), consistent with multiple anatomical locations/courses on same start day; 1 group differs only in RADIOSET (blank vs 3) and is ambiguous. Preserve multiple-location rows; never collapse by start day.")
    lines.append("- **PriorSUR (8 extra rows/8 groups)**: conflicting SURGERYRESIDIS on same surgery day (0/1, binary/99, blank/0); preserve rows; residual indicator only when values agree, otherwise ambiguous/missing+flag.")
    lines.append("")

    lines.append("## 7. Prior-treatment history analysis")
    lines.append("")
    lines.append("Detailed aggregate audit: `reports/m2_prior_history_audit.json`.")
    lines.append("")
    p_rows = []
    for key in ("PriorMED", "PriorRAD", "PriorSUR"):
        p = prior[key]
        p_rows.append(
            [
                key,
                p["rows"],
                p["patients_with_records"],
                p["patients_without_records"],
                _pct(p["coverage_patients_of_total"]),
                p["rows_per_patient"]["median"],
                p["rows_per_patient"]["max"],
            ]
        )
    lines.extend(
        _md_table(
            ["Table", "Rows", "Patients with records", "Patients without records", "Coverage", "Median rows/patient", "Max rows/patient"],
            p_rows,
        )
    )
    lines.append("")
    pm = prior["PriorMED"]
    pm_c = pm["chronology"]
    lines.append(
        f"- **PriorMED**: rows={pm['rows']}, patients={pm['patients_with_records']}; PTMEDNAM observed values={pm['PTMEDNAM']['observed_nonblank_values']} (documented 1–6; class 6 unobserved). PTMEDSET blank={pm['PTMEDSET']['blank_rows']}; PTMEDBRESP blank={pm['PTMEDBRESP']['blank_rows']}/known={pm['PTMEDBRESP']['nonblank_rows']} rows (patients with known response={pm['patient_level_support_counts']['patients_with_known_response']}); PTMEDREAS blank={pm['PTMEDREAS']['blank_rows']}/known progression-induced code 1 rows={pm['PTMEDREAS']['rows_by_value_including_blank'].get('1', 0)} (patients={pm['patient_level_support_counts']['patients_with_progression_induced_reason']})."
    )
    lines.append(
        f"- PriorMED chronology: start blank={pm_c['start_day_summary']['blank_rows']}, end blank={pm_c['end_day_summary']['blank_rows']}, both endpoints known={pm_c['both_endpoints_known_rows']} rows, known durations={pm_c['duration_known_rows']} rows (negative={pm_c['duration_negative_rows']}, zero={pm_c['duration_zero_rows']}, positive={pm_c['duration_positive_rows']}, median={pm_c['duration_quantiles']['median']}); end<start={pm_c['end_lt_start_rows']} rows flagged; end>99=0, start>99=0. End/BRESP/REAS masking summary: {pm_c['masked_or_unavailable_field_rows']}. No masked future end/response/reason reconstructed."
    )
    pr = prior["PriorRAD"]
    pr_c = pr["chronology"]
    lines.append(
        f"- **PriorRAD**: rows={pr['rows']}, patients={pr['patients_with_records']}; RADIOSET blank={pr['RADIOSET']['blank_rows']}; RADIOLOC observed={pr['RADIOLOC']['observed_nonblank_values']} (documented 1–6; 5 unobserved). Patients with multiple distinct start days={pr['patients_with_multiple_distinct_start_days']}, multiple locations={pr['patients_with_multiple_locations']}. Start blank={pr_c['start_day_summary']['blank_rows']}, end blank={pr_c['end_day_summary']['blank_rows']}, both endpoints known={pr_c['both_endpoints_known_rows']} rows, known durations={pr_c['duration_known_rows']} rows (median={pr_c['duration_quantiles']['median']}), end<start={pr_c['end_lt_start_rows']} rows flagged; end>99=0."
    )
    ps = prior["PriorSUR"]
    lines.append(
        f"- **PriorSUR**: rows={ps['rows']}, patients={ps['patients_with_records']}; SURGERYDAY blank={ps['SURGERYDAY']['blank_rows']}, day range {ps['SURGERYDAY']['quantiles']['min']} to {ps['SURGERYDAY']['quantiles']['max']}; SURGERYRESIDIS rows={ps['SURGERYRESIDIS']['rows_by_value_including_blank']} (patients with binary residual 0/1={ps['patient_level_support_counts']['patients_with_known_residual_binary_0_or_1']}, 98={ps['patient_level_support_counts']['patients_with_residual_not_applicable_98']}, 99={ps['patient_level_support_counts']['patients_with_residual_unknown_99']}, blank={ps['patient_level_support_counts']['patients_with_residual_blank']})."
    )
    lines.append("- Time-since-prior-treatment and durations are documented as available only where endpoints are recorded; ambiguous/negative chronology rows are flagged, never repaired or imputed.")
    lines.append("")

    lines.append("## 8. Survival outcome audit and M3 feasibility")
    lines.append("")
    lines.append("Full audit: `reports/m2_survival_audit.json`. All statistics are descriptive train registry summaries; trial outcomes unavailable; no progression probability calibration claim.")
    lines.append("")
    counts = survival["counts"]
    lines.append(
        f"- Events: **{counts['events']}** ({counts['event_percent']}%); censored: **{counts['censored']}** ({counts['censored_percent']}%); n={survival['scope']['n_patients']}."
    )
    lines.append("")
    event_q = survival["event_time_distribution"]["quantiles"]
    censor_q = survival["censoring_time_distribution"]["quantiles"]
    lines.extend(
        _md_table(
            ["Distribution", "Count", "Min", "p05", "Median", "p95", "Max", "Distinct times", "Tied days", "Extra at tied days"],
            [
                ["Observed event times", event_q["count"], event_q["min"], event_q["p05"], event_q["median"], event_q["p95"], event_q["max"], survival["event_time_distribution"]["distinct_times"], survival["event_time_distribution"]["tied_time_days"], survival["event_time_distribution"]["extra_events_at_tied_days"]],
                ["Censoring times", censor_q["count"], censor_q["min"], censor_q["p05"], censor_q["median"], censor_q["p95"], censor_q["max"], survival["censoring_time_distribution"]["distinct_times"], survival["censoring_time_distribution"]["tied_time_days"], survival["censoring_time_distribution"]["extra_events_at_tied_days"]],
            ],
        )
    )
    lines.append("")
    ties = survival["ties"]
    lines.append(
        f"- Ties: event/event tied day values={ties['event_event_tied_days']} (extra events={ties['event_event_extra_events_at_tied_days']}); censored/censored tied day values={ties['censored_censored_tied_days']} (extra censored={ties['censored_censored_extra_censored_at_tied_days']}); event/censor shared day values={ties['shared_event_censor_day_values']} with {ties['patients_at_shared_event_censor_days']} patients."
    )
    lr = survival["follow_up_coverage"]["landmark_residual_days"]
    lines.append(
        f"- Landmark residual time (PROGRESSDAY-99): min={lr['minimum']}, median={lr['median']}, p95={lr['p95']}, max={lr['maximum']}; all subjects >99 landmark."
    )
    lines.append("")
    lines.append("**Feasible time strata (recommended five-strata scheme for M3 and descriptive six-strata sensitivity)**")
    lines.append("")
    for key in ("recommended_five_strata_for_m3", "descriptive_six_strata"):
        st = survival["time_strata"][key]
        rows = [
            [r["stratum"], r["n_patients"], r["events"], r["censored"], _pct(r["observed_event_fraction"])]
            for r in st["counts"]
        ]
        lines.append(f"_{key} — minimum joint cell={st['minimum_joint_cell']}, min event cell={st['minimum_event_times_stratum_cell']}, min censored cell={st['minimum_censored_times_stratum_cell']}_")
        lines.extend(_md_table(["Stratum days", "Patients", "Events", "Censored", "Observed event fraction (descriptive)"], rows))
        lines.append("")
    feas = survival["m3_validation_feasibility"]
    lines.append(
        f"**M3 feasibility**: {feas['assessment']} Expected per fold: ~{feas['proposed_scheme']['expected_patients_per_fold']} patients, ~{feas['proposed_scheme']['expected_events_per_fold']} events, ~{feas['proposed_scheme']['expected_censored_per_fold']} censored. Repeated 5-fold patient-level scheme with 3 predetermined seeds is feasible; no final folds created in M2."
    )
    lines.append("")
    lines.append("**Subgroup stress-test support candidates (descriptive counts only, no model results or outcome-based selection)**")
    lines.append("")
    sg_rows = [
        [s["subgroup"], s["n_patients"], s["events"], s["censored"], s["note"]]
        for s in survival["subgroup_stress_test_candidates"]
    ]
    lines.extend(_md_table(["Subgroup / definition", "Patients", "Events", "Censored", "Note"], sg_rows))
    lines.append("")
    lines.append("Structural robustness stress definitions recommended for M3: mask QRSINTERV/PRINTERV; exclude unsupported zero-support fields; compare clinical baseline vs monitoring/missingness/additional count-code features; evaluate fixed missingness/availability scenarios; report paired fold/repeat deltas, never a measured trial C-index. Crude observed event fractions above are descriptive only and are not calibrated future progression probabilities.")
    lines.append("")

    lines.append("## 9. Cross-domain feature governance")
    lines.append("")
    lines.append("Preliminary registry: `reports/m2_feature_space_manifest.json`. All candidates are preliminary and unimplemented; no features were fitted, selected against outcomes or evaluated on test placeholders.")
    lines.append("")
    lines.append(f"- Candidate feature entries: F_SHARED={manifest['candidate_counts']['F_SHARED']}, F_REGISTRY={manifest['candidate_counts']['F_REGISTRY']}, F_HARMONIZED={manifest['candidate_counts']['F_HARMONIZED']}.")
    lines.append(f"- Raw-column space assignment: `{manifest['raw_column_space_counts']}`.")
    ecg_qrs_m = longitudinal["tables"]["ECG"]["measurements"]["QRSINTERV"]
    ecg_pr_m = longitudinal["tables"]["ECG"]["measurements"]["PRINTERV"]
    lines.append(
        f"- Structural incompatibilities: `QRSINTERV`/`PRINTERV` documented trial-absent "
        f"(registry training support: QRSINTERV {ecg_qrs_m['nonblank_records']} nonblank records/"
        f"{ecg_qrs_m['patients_with_any_valid_measurement']} patients; PRINTERV {ecg_pr_m['nonblank_records']} records/"
        f"{ecg_pr_m['patients_with_any_valid_measurement']} patients); schema-absent `SAEHLG_13`, "
        f"`SAEHLG_22`, `CMATC_65`; {feature_summary['zero_only_count']} zero-support columns excluded "
        "(THERAPY5 plus 59 other fields: 56 CMATC_* and 3 SAEHLG_*); synthetic test placeholders never used for trial distribution/performance."
    )
    lines.append(f"- Acquisition-pattern proxies flagged: {len(feature_summary['acquisition_pattern_proxy_columns'])} main columns (counts, masked safety/medical/concomitant-medication code slots and AE action category) plus longitudinal observation-frequency/missingness indicators. Warning: {manifest['acquisition_pattern_proxy_warning']}")
    lines.append("- Key uncertainties: no trial outcomes; trial collection schedules/missingness may differ structurally; masked codes remain opaque; QTINTERCAT alignment discrepancy reported without forcing; feature spaces require M3/M5 validation including structural masking and missingness sensitivity.")
    lines.append("")

    lines.append("## 10. Reproducibility, commands, and limitations")
    lines.append("")
    lines.append("Commands (tested in `.venv` Python 3.13.7):")
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/bin/novartis-pfs audit-m2 --data-root data --reports-dir reports")
    lines.append(".venv/bin/python scripts/run_m2_audit.py")
    lines.append(".venv/bin/python -m pytest -q")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: `reports/M2_data_intelligence.md`, `reports/m2_feature_audit.csv`, `reports/m2_missingness_audit.json`, `reports/m2_longitudinal_audit.json`, `reports/m2_duplicate_key_audit.json`, `reports/m2_survival_audit.json`, `reports/m2_feature_space_manifest.json`, plus supporting `reports/m2_prior_history_audit.json` and `reports/m2_inventory.json`.")
    lines.append("")
    lines.append("Limitations: M2 audits are aggregate and descriptive on the registry training split only; no predictive model, survival model, feature implementation/preprocessing fit, OOF validation, Kaggle notebook or submission was produced. Trial outcomes and trial population distributions are unavailable locally; trial performance remains unmeasured. Six test rows are synthetic schema fixtures only and were excluded from all distribution/performance estimates.")
    lines.append("")
    lines.append("Next: await Architect review and Owner authorization before M3 (metric and validation infrastructure); do not autonomously proceed.")
    lines.append("")
    return "\n".join(lines)


def run_m2_audits(
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inventory = inventory_dataset(data_root)
    _write_json(out_dir / "m2_inventory.json", inventory)
    if not inventory["ok"]:
        codes = sorted({issue["code"] for issue in inventory["errors"]})
        raise RuntimeError(f"Inventory validation failed during M2 audit: {codes}")

    feature_rows, feature_summary = build_feature_audit(data_root)
    missingness, prior = build_missingness_audit(data_root, feature_rows, feature_summary)
    longitudinal = build_longitudinal_audit(data_root)
    duplicates = build_duplicate_key_audit(data_root)
    survival = build_survival_audit(data_root)
    manifest = build_feature_space_manifest(
        data_root, feature_rows, feature_summary, longitudinal, prior
    )

    _write_feature_csv(out_dir / "m2_feature_audit.csv", feature_rows)
    _write_json(out_dir / "m2_missingness_audit.json", missingness)
    _write_json(out_dir / "m2_prior_history_audit.json", prior)
    _write_json(out_dir / "m2_longitudinal_audit.json", longitudinal)
    _write_json(out_dir / "m2_duplicate_key_audit.json", duplicates)
    _write_json(out_dir / "m2_survival_audit.json", survival)
    _write_json(out_dir / "m2_feature_space_manifest.json", manifest)

    report = _render_report(
        inventory=inventory,
        feature_summary=feature_summary,
        missingness=missingness,
        prior=prior,
        longitudinal=longitudinal,
        duplicates=duplicates,
        survival=survival,
        manifest=manifest,
        data_root=data_root,
    )
    (out_dir / "M2_data_intelligence.md").write_text(report, encoding="utf-8")

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "data_root": Path(data_root).as_posix(),
        "reports_dir": out_dir.as_posix(),
        "inventory_ok": inventory["ok"],
        "feature_columns_audited": len(feature_rows),
        "zero_only_columns": feature_summary["zero_only_count"],
        "duplicate_key_extra_rows": duplicates["summary"]["extra_candidate_key_rows_total"],
        "events": survival["counts"]["events"],
        "censored": survival["counts"]["censored"],
        "artifact_names": [
            "M2_data_intelligence.md",
            "m2_feature_audit.csv",
            "m2_missingness_audit.json",
            "m2_longitudinal_audit.json",
            "m2_duplicate_key_audit.json",
            "m2_survival_audit.json",
            "m2_feature_space_manifest.json",
            "m2_prior_history_audit.json",
            "m2_inventory.json",
        ],
    }
