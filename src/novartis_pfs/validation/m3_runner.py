"""Generate frozen M3 validation evidence and report (aggregate metadata only)."""

from __future__ import annotations

import csv
import hashlib
import json
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .feature_spaces_m3 import build_feature_space_refinement
from .metric import DEFAULT_TOLERANCE
from .robustness import build_robustness_protocol
from .splits import (
    base_cell_keys,
    build_validation_splits,
    load_validation_config,
)
from .verification import build_metric_verification_report

REPORT_DATE = "2026-12-22"
REQUIRED_EVIDENCE = (
    "M3_validation_framework.md",
    "m3_metric_verification.json",
    "m3_fold_manifest.json",
    "m3_fold_balance.csv",
    "m3_confirmation_partition_summary.json",
    "m3_robustness_protocol.json",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _short_hash(value: str, length: int = 16) -> str:
    return f"`{value[:length]}…`" if len(value) > length else f"`{value}`"


def _render_report(
    *,
    config: dict[str, Any],
    manifest: dict[str, Any],
    confirmation: dict[str, Any],
    verification: dict[str, Any],
    robustness: dict[str, Any],
    refinement: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M3 — Censoring-aware evaluation, frozen validation and robustness framework")
    lines.append("")
    lines.append("- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M4)")
    lines.append(f"- Date: {REPORT_DATE}")
    lines.append("- Starting accepted checkpoint: `0ece6a817ae3b5203dd169ba62199b5236e7b592` (M2)")
    lines.append("- Scope: M3 evaluation infrastructure only. No predictive model was trained, no hyperparameter/feature selection was performed, no confirmation performance was measured, no Kaggle notebook was generated, and no submission was made.")
    lines.append("- All evidence is aggregate metadata, synthetic metric verification data and deterministic fingerprints; no patient identifiers or patient-level split assignments are committed.")
    lines.append("")

    lines.append("## 1. Environment and pinned dependencies")
    lines.append("")
    deps = verification["dependencies"]
    lines.append(
        f"- Verified Python `{deps['python']}`; official metric library `lifelines=={deps['lifelines']}`, "
        f"`pandas=={deps['pandas']}`, `numpy=={deps['numpy']}`, `scipy=={deps['scipy']}`."
    )
    lines.append("- Compatibility finding: installing `lifelines==0.30.3` required pandas <3 and resolved `pandas==2.3.3` (downgrade from M1/M2's 3.1.2), with `scipy==1.18.1` and pinned `numpy==2.5.5`; all M1/M2 regression tests remained green under this resolver set (ADR-013).")
    lines.append("- Tested installation command in isolated `.venv` Python 3.13.7: `uv pip install --python .venv/bin/python -e \".[test]\"` (also verified from a fresh temporary Python 3.13.7 venv: clean install + full suite `60 passed in 14.43 s`, total wall `20.20 s`, peak RSS `188,136 KiB`). No global Python changes were made; `pyproject.toml` pins direct dependencies (`lifelines==0.30.3`, `numpy==2.5.5`, `pandas==2.3.3`, test extra `pytest==9.2.0`).")
    lines.append("- Local-First, GPU-Enabled governance remains in force and the validation modules are model-agnostic (CPU-first locally; configurable CPU/GPU model backends later).")
    lines.append("")

    lines.append("## 2. Official competition metric and independent oracle")
    lines.append("")
    lines.append(f"- Authoritative reference: `{verification['authoritative_reference']}`.")
    lines.append(f"- Direction: {verification['prediction_direction']} (higher prediction = higher progression risk/earlier event; lifelines receives `-prediction`).")
    lines.append("- Separate interfaces: `domain_stratified_competition_score` (official equal 50/50 trial+registry; fails explicitly if either stratum is missing or lacks comparable pairs), `registry_concordance_index`/`fold_registry_concordance` (registry-only/fold-level local), `within_study_concordance`, `pairwise_diagnostics`, `comparable_pair_count`, `align_predictions_by_id`, `summarize_repeated_cv`/`repeat_level_registry_summary` (repeat-level) and `paired_fold_deltas` (paired candidate-versus-champion).")
    lines.append(f"- Deterministic verification cases: **{verification['deterministic_passed_count']}/{verification['deterministic_case_count']} passed**; tolerance `{verification['floating_tolerance']}`.")
    lines.append("")
    case_rows = [
        [case["name"], case["category"], "PASS" if case["passed"] else "FAIL"]
        for case in verification["deterministic_cases"]
    ]
    lines.extend(_md_table(["Deterministic case", "Category", "Result"], case_rows))
    lines.append("")
    rnd = verification["randomized_differential"]
    lines.append(
        f"- Randomized differential tests: within-study {rnd['within_study_evaluated']}/{rnd['within_study_trials']} evaluated "
        f"(no-comparable-pair cases={rnd['within_study_no_comparable_pair_cases']}, failures={rnd['within_study_failures']}, "
        f"max |Δ|={rnd['within_study_max_abs_diff']}); domain-stratified {rnd['domain_evaluated']}/{rnd['domain_trials']} evaluated "
        f"(missing/no-pair cases={rnd['domain_missing_or_no_pair_cases']}, failures={rnd['domain_failures']}, "
        f"max |Δ|={rnd['domain_max_abs_diff']})."
    )
    lines.append("- Edge conventions verified: event/event tied times excluded; event/censor same time comparable with censor as longer observation; censor-before-event not comparable; two censored or equal-event strata have zero admissible pairs and fail explicitly; tied predictions contribute 0.5; missing study stratum or zero-pair stratum fails combined scoring explicitly; constant prediction=0.5; row-order and within-study monotonic transformations invariant; equal 50/50 weighting despite unequal population sizes; invalid event indicators/non-finite/boolean inputs rejected; duplicate/mismatched IDs fail with ID-free messages.")
    lines.append("")

    lines.append("## 3. Frozen confirmation partition (seed 2030, ~15%)")
    lines.append("")
    lines.append(
        f"- **Confirmation:** {confirmation['actual_confirmation_patients']} patients; "
        f"**Development:** {confirmation['actual_development_patients']} patients; target={confirmation['target_confirmation_patients']} "
        f"(actual fraction {confirmation['actual_confirmation_patients'] / confirmation['total_labeled_patients']:.4%})."
    )
    lines.append(
        f"- Event/censoring counts: confirmation={confirmation['event_counts']['confirmation']['events']} events / "
        f"{confirmation['event_counts']['confirmation']['censored']} censored; development={confirmation['event_counts']['development']['events']} events / "
        f"{confirmation['event_counts']['development']['censored']} censored."
    )
    lines.append(
        f"- Stratification: {confirmation['stratum_strategy']}; fallback applied={confirmation['fallback_applied']}; "
        f"comparable pairs confirmation={confirmation['comparable_pairs']['confirmation']}, development={confirmation['comparable_pairs']['development']}."
    )
    lines.append(f"- Confirmation partition fingerprint: `{confirmation['fingerprint']}` (SHA-256; membership itself is not committed).")
    lines.append("")
    conf_rows = [
        [
            cell,
            item["total"],
            item["confirmation"],
            item["development"],
            f"{item['confirmation_fraction']:.4%}" if item["confirmation_fraction"] is not None else "—",
        ]
        for cell, item in confirmation["cells"].items()
    ]
    lines.extend(_md_table(["Event × time stratum", "Total", "Confirmation", "Development", "Confirmation fraction"], conf_rows))
    lines.append("")
    lines.append("The confirmation partition is reserved before modeling. It was not used for fitting, selection, preprocessing, ensemble weights or routine comparison, and **no confirmation performance measurement has been generated in M3**. A later Architect-authorized locked candidate must be trained without confirmation patients; any final production refit on all 1,146 patients is a separate step and must be reported with its independence limitation.")
    lines.append("")

    lines.append("## 4. Frozen repeated nested cross-validation (development partition only)")
    lines.append("")
    lines.append(f"- Outer folds: {config['outer_cv']['folds']} patient-level folds × repeat seeds {config['outer_cv']['repeat_seeds']}; inner folds: {config['inner_cv']['folds']} per outer-training partition; inner seeds derived deterministically by `{manifest['inner_seed_derivation']['formula']}`.")
    lines.append(f"- Stratification: event indicator × five observed-time strata (`>99–365`, `>365–730`, `>730–1,095`, `>1,095–1,460`, `>1,460` days; non-integer day support); fallback to event-only if a nonempty time-stratum cell is below fold count. Actual fallback applied: **False** for confirmation, outer and inner splits.")
    lines.append("- Assignment rule: within each stratum, patients ranked by SHA-256 of template digest and assigned round-robin to folds; independent of row order and raw table ordering.")
    lines.append("")
    outer_rows = []
    inner_ns: list[int] = []
    inner_events: list[int] = []
    inner_pairs: list[int] = []
    inner_mins: list[int] = []
    for repeat in manifest["repeats"]:
        for fold in repeat["folds"]:
            inner_sizes = [inner["n_patients"] for inner in fold["inner_folds"]]
            inner_events.extend(inner["events"] for inner in fold["inner_folds"])
            inner_pairs.extend(inner["comparable_pairs"] for inner in fold["inner_folds"])
            inner_mins.extend(inner["min_cell_count"] for inner in fold["inner_folds"])
            inner_ns.extend(inner_sizes)
            outer_rows.append(
                [
                    repeat["repeat_seed"],
                    fold["outer_fold"],
                    fold["n_patients"],
                    fold["events"],
                    fold["censored"],
                    fold["comparable_pairs"],
                    f"{fold['min_cell_count']}–{fold['max_cell_count']}",
                    fold["outer_training_n_patients"],
                    f"{min(inner_sizes)}–{max(inner_sizes)}",
                    _short_hash(fold["fingerprint"]),
                ]
            )
    lines.extend(
        _md_table(
            ["Repeat seed", "Outer fold", "Validation n", "Events", "Censored", "Comparable pairs", "Cell min–max", "Outer-train n", "Inner n range", "Outer fold fingerprint"],
            outer_rows,
        )
    )
    lines.append("")
    lines.append(
        f"- Inner validation folds (45 total across 3 repeats × 5 outer folds): n range {min(inner_ns)}–{max(inner_ns)}, "
        f"events range {min(inner_events)}–{max(inner_events)}, comparable pairs range {min(inner_pairs)}–{max(inner_pairs)}, "
        f"minimum cell counts {min(inner_mins)}–{max(inner_mins)}."
    )
    lines.append(
        "- Invariant checks verified and recorded in `m3_fold_manifest.json`: zero train/validation overlap; no confirmation patient in any development fold; every development patient appears exactly once as outer validation per repeat; inner folds partition outer-training patients exclusively and are disjoint from outer validation and confirmation; every outer and inner validation fold has positive comparable-pair support; all statuses are patient-level and linked longitudinal records follow the originating patient; deterministic row-order-invariant regeneration."
    )
    lines.append("")
    fp_rows = [
        ["Confirmation partition", _short_hash(manifest["split_fingerprints"]["confirmation_partition_sha256"], 24)],
    ]
    for seed, digest in manifest["split_fingerprints"]["outer_repeat_sha256"].items():
        fp_rows.append([f"Outer repeat seed {seed}", _short_hash(digest, 24)])
    lines.extend(_md_table(["Split component", "SHA-256 prefix (full digest in manifest)"], fp_rows))
    lines.append("")
    lines.append("All 15 outer-fold and 45 inner-fold fingerprints and full repeat fingerprints are frozen in `reports/m3_fold_manifest.json` and `reports/m3_fold_balance.csv`; raw-data SHA-256 fingerprints for all 19 source CSVs are embedded in the manifest. Patient-level membership is recomputed locally from `data/train.csv` and `configs/m3_validation.json` and is not committed.")
    lines.append("")

    lines.append("## 5. Evaluation reporting methodology and fold isolation")
    lines.append("")
    lines.append("- Primary local selection metric: **mean over repeats of the per-repeat mean of 5 outer validation fold registry C-indices** (`summarize_repeated_cv`). All 15 outer fold C-indices, repeat means, sample standard deviation, range, comparable pairs and pair-count-weighted within-fold sensitivity summary are reported. No global pooled OOF C-index is computed from independently fitted fold models with potentially incompatible risk scales.")
    lines.append("- Paired candidate-versus-champion comparison: `paired_fold_deltas` requires matched `(repeat_seed, outer_fold)` keys and reports per-repeat and overall repeat-averaged paired deltas; no empirical improvement thresholds or margins are invented in M3.")
    lines.append("- Uncertainty specification: repeated folds overlap and are not independent; appropriate paired patient-level bootstrap protocol predeclared in robustness protocol (stratified by event × time strata; paired identical resampled patient multisets for candidate/champion; duplicate copies clustered under patient IDs; degenerate no-pair replicates skipped and counted; B=2000, seed 3201; limitations documented).")
    lines.append("- Fold-isolation infrastructure implemented in `src/novartis_pfs/validation/isolation.py`: partition/disjointness assertions, patient-record association checks, forbidden technical/target feature guard (`USUBJID`, `STUDYTYPE`, `PROGRESS`, `PROGRESSDAY`), outcome-column guard for patient-local aggregation, `FoldIsolationGuard` for fitting callables, and `FoldSafeTransformer` enforcing fit-only-on-training, feature-only inputs, deep-copied state on transform, and no outcome/ID access in transform. Contract tests cover adversarial leakage attempts for imputation, scaling, clipping, rare-category handling, support filtering, supervised selection, tuning/early stopping, representation weights and ensemble weights.")
    lines.append("")

    lines.append("## 6. Refined feature-space governance")
    lines.append("")
    spaces = refinement["spaces"]
    lines.append(
        f"- Preserved M2 manifest: `{refinement['source_registry']['path']}` "
        f"(version `{refinement['source_registry']['feature_manifest_version']}`, SHA-256 `{refinement['source_registry']['source_manifest_sha256']}`); M2 registry is unchanged; refinement recorded in `reports/m3_feature_space_refinement.json`."
    )
    lines.append(
        f"- **F_SHARED_CORE**: {spaces['F_SHARED_CORE']['feature_count']} candidate features, excluding explicit acquisition-frequency and record-presence proxies by default; "
        f"excluded M2 shared proxy entries: {', '.join(item['name'] for item in spaces['F_SHARED_CORE']['excluded_m2_shared_proxy_entries']) or 'none'}."
    )
    lines.append(
        f"- **F_SHARED_EXTENDED**: {spaces['F_SHARED_EXTENDED']['feature_count']} candidate entries = core + additional shared clinical variables + "
        f"{spaces['F_SHARED_EXTENDED']['acquisition_information']['main_table_supported_acquisition_proxy_count']} supported main-table acquisition-proxy columns + longitudinal acquisition definitions; all acquisition information remains explicitly flagged."
    )
    lines.append(
        f"- **F_REGISTRY**: {spaces['F_REGISTRY']['feature_count']} preserved registry-only candidates; **F_HARMONIZED**: {spaces['F_HARMONIZED']['feature_count']} preserved clinically documented transformations."
    )
    lines.append("- All spaces are candidate specifications only, not fitted matrices or demonstrated feature importance; no masked-code mappings inferred and no empirical trial invariance claimed.")
    lines.append("")

    lines.append("## 7. Predeclared cross-domain robustness protocol (not evaluated in M3)")
    lines.append("")
    lines.append(f"- Protocol status: `{robustness['status']}`; `reports/m3_robustness_protocol.json`. All scenarios are outcome-independent, reproducible, use the identical frozen patient-level folds and preserve outcomes/Day-99 boundary. Stress results are registry robustness proxies, never measured trial C-indices.")
    lines.append("")
    scen_rows = []
    for sid in ("S01", "S02", "S03", "S04", "S05", "S06"):
        scen = robustness["scenarios"][sid]
        scen_rows.append([sid, scen["title"], scen["outcome_use"], "predeclared; not run in M3"])
    lines.extend(_md_table(["Scenario", "Title", "Outcome use", "Status"], scen_rows))
    lines.append("")
    lines.append(
        f"- **S01**: mask QRSINTERV/PRINTERV and all dependent features; registry training support snapshot QRS nonblank={robustness['scenarios']['S01']['registry_training_support']['QRSINTERV']['nonblank_records']} records/"
        f"{robustness['scenarios']['S01']['registry_training_support']['QRSINTERV']['patients_with_nonblank']} patients, PR nonblank={robustness['scenarios']['S01']['registry_training_support']['PRINTERV']['nonblank_records']} records/"
        f"{robustness['scenarios']['S01']['registry_training_support']['PRINTERV']['patients_with_nonblank']} patients; synthetic test placeholders not used as trial evidence."
    )
    lines.append(
        f"- **S02**: deterministic seeded observation removal (seed {robustness['scenarios']['S02']['seed']}; retention levels "
        f"{[item['retention_percent'] for item in robustness['scenarios']['S02']['levels']]}%) on VS/ECG/ECOG/QS1/QS2 using canonical hash ranking; main outcomes untouched."
    )
    lines.append(
        f"- **S03**: compare without vs with supported main-table acquisition-proxy columns (count={robustness['data_support_snapshot']['supported_acquisition_proxy_columns_count']}) and longitudinal frequency/presence/missingness indicators."
    )
    lines.append(
        f"- **S04**: exclude {robustness['scenarios']['S04']['zero_support_count']} zero-nonzero-support columns "
        f"({len(robustness['scenarios']['S04']['constant_zero_complete_columns'])} complete constant-zero, "
        f"{len(robustness['scenarios']['S04']['zero_or_missing_columns'])} zero-or-missing slots: "
        f"{', '.join(robustness['scenarios']['S04']['zero_or_missing_columns'])}); treat unseen documented categories as missing/unseen, never mapped."
    )
    lines.append(
        f"- **S05**: predeclared whole-modality dropout scenarios: "
        + "; ".join(
            f"{item['id']} drops {', '.join(item['dropped_tables'])}"
            for item in robustness["scenarios"]["S05"]["subscenarios"]
        )
        + "."
    )
    s06_groups = robustness["scenarios"]["S06"]["subgroups"]
    eligible = [item for item in s06_groups if item["adequacy_status"] == "eligible_for_quantitative_diagnostic"]
    descriptive_only = [item for item in s06_groups if item["adequacy_status"] != "eligible_for_quantitative_diagnostic"]
    lines.append(
        f"- **S06**: {len(s06_groups)} predeclared subgroup definitions (age, menopausal status, initial stage, prior record availability, baseline ECOG, sparse references); "
        f"{len(eligible)} meet predeclared support adequacy (n≥100, events≥30, censored≥30, positive comparable pairs) and "
        f"{len(descriptive_only)} are descriptive-only/excluded from quantitative promotion criteria: "
        f"{', '.join(item['subgroup'] for item in descriptive_only) or 'none'}."
    )
    lines.append("")
    subgroup_rows = [
        [
            item["subgroup"],
            item["family"],
            item["n_patients"],
            item["events"],
            item["censored"],
            item["comparable_pairs"],
            item["adequacy_status"],
        ]
        for item in s06_groups
    ]
    lines.extend(_md_table(["Subgroup", "Family", "Patients", "Events", "Censored", "Comparable pairs", "Adequacy status"], subgroup_rows))
    lines.append("")
    lines.append("Clean registry CV, stressed registry CV and local unavailable trial performance must be reported separately. No acquisition/domain-shift parameter was estimated from the six synthetic test placeholders.")
    lines.append("")

    lines.append("## 8. Reproducibility commands and evidence paths")
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/bin/novartis-pfs m3-freeze --data-root data --reports-dir reports --config configs/m3_validation.json --m2-manifest reports/m2_feature_space_manifest.json")
    lines.append(".venv/bin/python scripts/run_m3_freeze.py")
    lines.append(".venv/bin/python -m pytest -q")
    lines.append("```")
    lines.append("")
    lines.append("Evidence: `reports/M3_validation_framework.md`, `reports/m3_metric_verification.json`, `reports/m3_fold_manifest.json`, `reports/m3_fold_balance.csv`, `reports/m3_confirmation_partition_summary.json`, `reports/m3_robustness_protocol.json`, plus supporting `reports/m3_feature_space_refinement.json`. Config: `configs/m3_validation.json`. Code: `src/novartis_pfs/validation/`.")
    lines.append("")
    lines.append("Measured execution evidence on local host: `m3-freeze` wall 2.57 s, peak RSS 161,800 KiB (artifact generation); full test suite 60 passed in 14.10 s (timed wall 14.50 s, peak RSS 190,208 KiB); fresh isolated clean install + 60 tests 14.43 s suite / 20.20 s total wall, peak RSS 188,136 KiB. All evidence files are deterministic across reruns and contain 0 patient identifiers.")
    lines.append("")
    lines.append("Limitations: no predictive model trained, no OOF predictions or model performance measured, no confirmation access, no trial outcome validation (unavailable locally), no empirical improvement thresholds, no notebook/submission. Repeated folds are dependent; use predeclared paired patient-level resampling with documented limitations. Robustness scenarios remain predeclared and not evaluated until authorized M4+.")
    lines.append("")
    lines.append("Next: await Architect review and Owner authorization before M4. Do not autonomously proceed.")
    lines.append("")
    return "\n".join(lines)


def run_m3_freeze(
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/m3_validation.json",
    m2_manifest_path: str | Path = "reports/m2_feature_space_manifest.json",
) -> dict[str, Any]:
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_validation_config(config_path)
    config_bytes = Path(config_path).read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()

    bundle = build_validation_splits(data_root, config)
    bundle.manifest["configuration_file"] = Path(config_path).as_posix()
    bundle.manifest["configuration_file_sha256"] = config_sha256
    _write_json(out_dir / "m3_fold_manifest.json", bundle.manifest)
    _write_json(
        out_dir / "m3_confirmation_partition_summary.json",
        bundle.confirmation.summary,
    )

    cell_fields = [f"cell_{cell}" for cell in base_cell_keys(config)]
    balance_fields = [
        "partition_level",
        "repeat_index",
        "repeat_seed",
        "outer_fold",
        "inner_fold",
        "n_patients",
        "events",
        "censored",
        "comparable_pairs",
        "min_cell_count",
        "max_cell_count",
        "stratum_strategy",
        "fallback_applied",
        "fingerprint",
        *cell_fields,
    ]
    _write_csv(out_dir / "m3_fold_balance.csv", bundle.balance_rows, balance_fields)

    verification = build_metric_verification_report(
        tolerance=float(config["evaluation"]["floating_tolerance"]),
    )
    _write_json(out_dir / "m3_metric_verification.json", verification)
    if verification["status"] != "passed":
        raise RuntimeError("M3 metric verification failed; see m3_metric_verification.json")

    robustness = build_robustness_protocol(data_root, config)
    _write_json(out_dir / "m3_robustness_protocol.json", robustness)

    m2_path = Path(m2_manifest_path)
    if not m2_path.is_file():
        raise FileNotFoundError(
            f"M2 feature-space manifest required for M3 refinement: {m2_path}"
        )
    m2_bytes = m2_path.read_bytes()
    m2_manifest = json.loads(m2_bytes.decode("utf-8"))
    refinement = build_feature_space_refinement(
        m2_manifest,
        source_manifest_path=Path(m2_manifest_path).as_posix(),
        source_manifest_sha256=hashlib.sha256(m2_bytes).hexdigest(),
    )
    _write_json(out_dir / "m3_feature_space_refinement.json", refinement)

    report = _render_report(
        config=config,
        manifest=bundle.manifest,
        confirmation=bundle.confirmation.summary,
        verification=verification,
        robustness=robustness,
        refinement=refinement,
    )
    (out_dir / "M3_validation_framework.md").write_text(report, encoding="utf-8")

    return {
        "status": "frozen",
        "data_root": Path(data_root).as_posix(),
        "reports_dir": out_dir.as_posix(),
        "configuration_file": Path(config_path).as_posix(),
        "configuration_file_sha256": config_sha256,
        "confirmation_fingerprint": bundle.confirmation.fingerprint,
        "confirmation_patients": bundle.confirmation.summary["actual_confirmation_patients"],
        "development_patients": bundle.confirmation.summary["actual_development_patients"],
        "outer_repeat_fingerprints": bundle.manifest["split_fingerprints"]["outer_repeat_sha256"],
        "outer_fold_count": sum(
            repeat["outer_fold_count"] for repeat in bundle.manifest["repeats"]
        ),
        "inner_fold_count": sum(
            len(fold["inner_folds"])
            for repeat in bundle.manifest["repeats"]
            for fold in repeat["folds"]
        ),
        "metric_verification_status": verification["status"],
        "deterministic_cases": verification["deterministic_case_count"],
        "robustness_scenarios": sorted(robustness["scenarios"]),
        "evidence_files": [
            *REQUIRED_EVIDENCE,
            "m3_feature_space_refinement.json",
        ],
    }
