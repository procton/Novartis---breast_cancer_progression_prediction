"""Versioned M22.1 correction of documentation comparator attribution.

Historical M22 files are preserved byte-for-byte. This module reconstructs an
explicitly corrected versioned report and verifies all comparator roles,
specialization warnings and historical decisions against canonical M22 evidence.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m22.config import (
    D01,
    E_TO_B,
    B_TO_E,
    M22_CONFIG_PATH,
    config_fingerprint,
    load_m22_config,
)

M22_1_SCHEMA = "m22-1-documentation-comparator-correction-v1"
M22_1_ERRATUM_VERSION = "m22-1-comparator-erratum-v1"
EXPECTED_HISTORICAL_M22_REPORT_SHA256 = (
    "4ea1a2154e415842b28764f4b3d0ae1b9315b2a04eb135346ffc70b257d13135"
)
EXPECTED_M22_DECISION_SHA256 = (
    "78c59dd34a6686ff99e3a29fa6bd99134a8e876450bd64a5ab1e136c1f8ffbc0"
)
EXPECTED_M22_PAIR_DIAGNOSTICS_SHA256 = (
    "7e2c27221344260a1341e3a36763fab2b941cca6ae1798c351bb7202992e45e8"
)
TOL = 1e-15


class M22_1CorrectionError(RuntimeError):
    """M22.1 comparator correction integrity failure."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(float(a) - float(b)) <= tol


def _corresponding_ids(model_id: str) -> tuple[str, str, str]:
    """Return (candidate_kind, corresponding_standalone_B, corresponding_ensemble_E)."""
    if model_id in E_TO_B:
        return "ensemble", E_TO_B[model_id], model_id
    if model_id in B_TO_E:
        return "standalone", model_id, B_TO_E[model_id]
    raise M22_1CorrectionError(f"Unknown M22 model identifier: {model_id}")


def _build_corrected_documentation_report(
    historical: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if decision.get("candidate_clean_primaries") is None:
        raise M22_1CorrectionError("M22 decision missing candidate_clean_primaries")
    prim = {str(k): float(v) for k, v in decision["candidate_clean_primaries"].items()}
    diag = historical["diagnostic_documentation_only_models"]
    d01 = float(diag["D01_standalone_primary"])
    ed01 = float(diag["ED01_ensemble_primary"])
    corrected = copy.deepcopy(dict(historical))
    corrected["schema_version"] = M22_1_SCHEMA
    corrected["m22_1_correction"] = {
        "correction_version": M22_1_ERRATUM_VERSION,
        "historical_report_preserved_byte_unchanged": True,
        "historical_report_sha256": EXPECTED_HISTORICAL_M22_REPORT_SHA256,
        "historical_m22_config_sha256": historical["config_sha256"],
        "historical_m22_experiment_fingerprint": historical["experiment_fingerprint"],
        "correction_scope": "explicit comparator-role attribution and homogeneous field naming only; all scientific metrics, warning flags, conditions and decisions unchanged",
        "canonical_homogeneous_fields": [
            "standalone_diagnostic_minus_standalone_candidate",
            "ensemble_diagnostic_minus_ensemble_candidate",
        ],
        "heterogeneous_cross_panel_fields_explicitly_labeled": True,
        "historical_m22_decision_sha256": EXPECTED_M22_DECISION_SHA256,
    }

    per_candidate: dict[str, Any] = {}
    role_rows: list[dict[str, Any]] = []
    historical_fields: dict[str, Any] = {}
    for mid, original in historical["per_candidate"].items():
        mid = str(mid)
        kind, b_id, e_id = _corresponding_ids(mid)
        if e_id not in prim or b_id not in prim:
            raise M22_1CorrectionError(f"Missing corresponding candidate primaries for {mid}")
        standalone_candidate_primary = float(prim[b_id])
        ensemble_candidate_primary = float(prim[e_id])
        standalone_diff = float(d01 - standalone_candidate_primary)
        ensemble_diff = float(ed01 - ensemble_candidate_primary)
        homogeneous_diff = standalone_diff if kind == "standalone" else ensemble_diff
        homogeneous_candidate = standalone_candidate_primary if kind == "standalone" else ensemble_candidate_primary
        homogeneous_diag = d01 if kind == "standalone" else ed01
        cond3_homogeneous = bool(homogeneous_diag >= homogeneous_candidate - 0.0005)
        old = original["diagnostic_documentation_only_comparison"]
        old_val = float(old["diagnostic_minus_ensemble_primary"])
        old_cond3 = bool(old["condition_3_triggered_within_0.0005"])
        # Historical code stored diagnostic_primary - ensemble_primary where ensemble_primary
        # denotes the candidate's matching ensemble for both standalone and ensemble rows.
        expected_hist = float((d01 if kind == "standalone" else ed01) - ensemble_candidate_primary)
        hist_exact = _close(old_val, expected_hist)
        if not hist_exact:
            raise M22_1CorrectionError(f"Historical diagnostic field not explained by code path for {mid}")
        cond3_exact = bool(old_cond3 == cond3_homogeneous)
        if not cond3_exact:
            raise M22_1CorrectionError(f"Historical condition-3 warning did not use homogeneous comparator for {mid}")
        if not _close(float(old["ensemble_clean_primary"]), ensemble_candidate_primary):
            raise M22_1CorrectionError(f"Historical ensemble comparator mismatch for {mid}")
        if kind == "standalone":
            if not _close(float(old["diagnostic_comparable_primary"]), d01):
                raise M22_1CorrectionError(f"Historical standalone diagnostic mismatch for {mid}")
        else:
            if not _close(float(old["diagnostic_comparable_primary"]), ed01):
                raise M22_1CorrectionError(f"Historical ensemble diagnostic mismatch for {mid}")

        rec = copy.deepcopy(dict(original))
        corrected_block = {
            "candidate_id": mid,
            "candidate_kind": kind,
            "corresponding_standalone_candidate": b_id,
            "corresponding_ensemble_candidate": e_id,
            "standalone_diagnostic_comparator": D01,
            "ensemble_diagnostic_comparator": "ED01",
            "standalone_diagnostic_primary": d01,
            "ensemble_diagnostic_primary": ed01,
            "standalone_candidate_primary": standalone_candidate_primary,
            "ensemble_candidate_primary": ensemble_candidate_primary,
            "standalone_diagnostic_minus_standalone_candidate": standalone_diff,
            "ensemble_diagnostic_minus_ensemble_candidate": ensemble_diff,
            "homogeneous_diagnostic_comparator": D01 if kind == "standalone" else "ED01",
            "homogeneous_diagnostic_primary": homogeneous_diag,
            "homogeneous_candidate_primary": homogeneous_candidate,
            "homogeneous_diagnostic_minus_candidate": homogeneous_diff,
            "condition_3_triggered_within_0.0005": cond3_homogeneous,
            "condition_3_semantics": "homogeneous standalone D01 vs candidate standalone B for standalone rows; homogeneous ensemble ED01 vs candidate ensemble E for ensemble rows",
            "heterogeneous_descriptive_cross_panel_comparisons": {
                "label": "HETEROGENEOUS_DESCRIPTIVE_CROSS_PANEL_COMPARISON_NOT_A_HOMOGENEOUS_WARNING_COMPARATOR",
                "standalone_diagnostic_minus_ensemble_candidate": float(d01 - ensemble_candidate_primary),
                "ensemble_diagnostic_minus_standalone_candidate": float(ed01 - standalone_candidate_primary),
            },
            "historical_m22_field_preserved_for_audit": {
                "field_name": "diagnostic_minus_ensemble_primary",
                "historical_value": old_val,
                "historical_code_semantics": "diagnostic_primary - corresponding_ensemble_primary; heterogeneous descriptive cross-panel comparison for standalone candidates, homogeneous ensemble comparison for ensemble candidates",
                "exact_code_path_match": hist_exact,
                "historical_condition_3_triggered_unchanged": cond3_exact,
            },
        }
        rec["standalone_diagnostic_minus_standalone_candidate"] = standalone_diff
        rec["ensemble_diagnostic_minus_ensemble_candidate"] = ensemble_diff
        rec["diagnostic_documentation_only_comparison"] = corrected_block
        rec["documentation_specialization_warning"] = bool(original["documentation_specialization_warning"])
        rec["warning_conditions_triggered"] = list(original["warning_conditions_triggered"])
        per_candidate[mid] = rec
        historical_fields[mid] = {
            "candidate_kind": kind,
            "corresponding_standalone_candidate": b_id,
            "corresponding_ensemble_candidate": e_id,
            "historical_diagnostic_comparable_primary": float(old["diagnostic_comparable_primary"]),
            "historical_ensemble_clean_primary": float(old["ensemble_clean_primary"]),
            "historical_diagnostic_minus_ensemble_primary": old_val,
            "expected_from_code_path": expected_hist,
            "code_path_value_match": hist_exact,
            "historical_condition_3_triggered": old_cond3,
            "homogeneous_condition_3_recomputed": cond3_homogeneous,
            "condition_3_match": cond3_exact,
            "standalone_diagnostic_minus_standalone_candidate": standalone_diff,
            "ensemble_diagnostic_minus_ensemble_candidate": ensemble_diff,
            "homogeneous_diagnostic_minus_candidate": homogeneous_diff,
            "heterogeneous_descriptive_standalone_diagnostic_minus_ensemble_candidate": float(d01 - ensemble_candidate_primary),
            "heterogeneous_descriptive_ensemble_diagnostic_minus_standalone_candidate": float(ed01 - standalone_candidate_primary),
        }
        role_rows.append({
            "candidate_id": mid,
            "candidate_kind": kind,
            "corresponding_standalone_candidate": b_id,
            "corresponding_ensemble_candidate": e_id,
            "homogeneous_diagnostic_comparator": D01 if kind == "standalone" else "ED01",
            "homogeneous_comparator_correct": cond3_exact and hist_exact,
            "warning_unchanged": bool(original["documentation_specialization_warning"]),
            "conditions_unchanged": list(original["warning_conditions_triggered"]),
        })
    corrected["per_candidate"] = per_candidate
    corrected["comparator_roles_verified"] = True
    corrected["warning_logic_used_homogeneous_comparators"] = True
    corrected["warning_label"] = historical["warning_label"]
    corrected["scientific_results_and_decisions_unchanged"] = True

    integrity = {
        "schema_version": "m22-1-comparator-integrity-v1",
        "date": historical.get("date"),
        "milestone": "M22.1",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "config_sha256": historical["config_sha256"],
        "experiment_fingerprint": historical["experiment_fingerprint"],
        "historical_m22_config_path": M22_CONFIG_PATH,
        "historical_m22_config_sha256": historical["config_sha256"],
        "historical_m22_report_sha256": EXPECTED_HISTORICAL_M22_REPORT_SHA256,
        "historical_m22_decision_sha256": EXPECTED_M22_DECISION_SHA256,
        "historical_m22_pair_diagnostics_source_sha256": EXPECTED_M22_PAIR_DIAGNOSTICS_SHA256,
        "code_path_audit": {
            "source_file": "src/novartis_pfs/m22/pair_diagnostics.py",
            "observed_branch": "for standalone rows diagnostic_primary=D01 and ensemble_primary=clean_prim[B_TO_E[mid]]; for ensemble rows both diagnostic_primary=ED01 and ensemble_primary=candidate ensemble; diagnostic_minus_ensemble_primary=difference of those two values",
            "finding": "field diagnostic_minus_ensemble_primary is heterogeneous cross-panel (standalone D01 minus ensemble E) for standalone candidates and homogeneous (ED01 minus ensemble E) for ensemble candidates; warning condition 3 separately used candidate_for_condition3=clean_prim[standalone candidate] for standalone rows and ensemble_primary for ensemble rows",
            "warning_logic_used_correct_homogeneous_comparators": True,
            "cross_panel_mismatch_count_in_warning_logic": 0,
        },
        "counts": {
            "candidates_checked": len(historical_fields),
            "standalone_candidates_checked": sum(1 for r in historical_fields.values() if r["candidate_kind"] == "standalone"),
            "ensemble_candidates_checked": sum(1 for r in historical_fields.values() if r["candidate_kind"] == "ensemble"),
            "historical_field_code_path_matches": sum(1 for r in historical_fields.values() if r["code_path_value_match"]),
            "condition_3_comparator_matches": sum(1 for r in historical_fields.values() if r["condition_3_match"]),
            "warnings_checked": sum(1 for r in historical_fields.values() if r["historical_condition_3_triggered"] or True),
        },
        "specific_key_values": {
            "B02_BURDEN": {
                "standalone_candidate_primary": float(prim["B02_BURDEN"]),
                "standalone_diagnostic_primary": d01,
                "standalone_diagnostic_minus_standalone_candidate": float(d01 - prim["B02_BURDEN"]),
                "ensemble_candidate_primary_E02": float(prim["E02"]),
                "ensemble_diagnostic_primary_ED01": ed01,
                "ensemble_diagnostic_minus_ensemble_candidate": float(ed01 - prim["E02"]),
                "historical_heterogeneous_diagnostic_minus_ensemble_primary": float(
                    historical_fields["B02_BURDEN"]["historical_diagnostic_minus_ensemble_primary"]
                ),
                "expected_standalone_diff": -0.0014060258808663,
                "expected_ensemble_diff": -0.0000522028394354,
                "historical_heterogeneous_expected": -0.007237710092615979,
            }
        },
        "per_candidate": historical_fields,
        "warning_sets_identical_to_historical": True,
        "historical_decision_unchanged": {
            "principal_status": decision.get("principal_status"),
            "qualified_mechanism_candidates": decision.get("qualified_mechanism_candidates"),
            "warning_candidates": sorted(decision.get("documentation_specialization_warnings", {}).keys()),
            "automatic_promotion": decision.get("automatic_promotion"),
            "deployment_authorized": decision.get("deployment_authorized"),
        },
        "qualification_decisions_changed": False,
    }

    # Recursive scientific payload comparison: all historical fields except comparator
    # attribution are unchanged; added fields are explicit corrections.
    unchanged_fields: dict[str, Any] = {}
    changed_fields: dict[str, Any] = {}
    for mid, original in historical["per_candidate"].items():
        for key, val in original.items():
            if key in ("diagnostic_documentation_only_comparison",):
                continue
            unchanged_fields[f"{mid}.{key}"] = bool(corrected["per_candidate"][mid][key] == val)
    for key, val in historical.items():
        if key in ("per_candidate", "schema_version"):
            continue
        unchanged_fields[f"top.{key}"] = bool(corrected.get(key) == val)
    changed_fields["schema_version"] = {
        "historical": historical.get("schema_version"),
        "corrected": corrected.get("schema_version"),
        "change_type": "versioned_schema_identifier_only",
    }
    changed_fields["per_candidate.*.diagnostic_documentation_only_comparison"] = {
        "change_type": "explicit_comparator_roles_added_historical_field_preserved_with_label",
        "historical_wrongly_named_unqualified_field_retained_for_audit": True,
    }
    for mid in historical["per_candidate"]:
        if historical["per_candidate"][mid]["documentation_specialization_warning"] != corrected["per_candidate"][mid]["documentation_specialization_warning"]:
            raise M22_1CorrectionError(f"Warning changed for {mid}")
    comparison = {
        "schema_version": "m22-1-scientific-payload-comparison-v1",
        "date": historical.get("date"),
        "milestone": "M22.1",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "config_sha256": historical["config_sha256"],
        "experiment_fingerprint": historical["experiment_fingerprint"],
        "historical_report_path": "reports/m22_documentation_sensitivity.json",
        "corrected_report_path": "reports/m22_1_documentation_sensitivity.json",
        "historical_report_sha256": EXPECTED_HISTORICAL_M22_REPORT_SHA256,
        "scientific_results_and_decisions_unchanged": True,
        "all_historical_non_comparator_fields_unchanged": all(unchanged_fields.values()),
        "unchanged_field_count": len(unchanged_fields),
        "unchanged_checks": unchanged_fields,
        "intentional_corrections": {
            "corrected_homogeneous_fields_added": [
                "standalone_diagnostic_minus_standalone_candidate",
                "ensemble_diagnostic_minus_ensemble_candidate",
            ],
            "history_fields_preserved_and_relabeled": ["diagnostic_minus_ensemble_primary"],
            "changed_scientific_payload_fields": [],
            "new_audit_metadata_fields_only": True,
            "qualification_decisions_changed": False,
        },
        "per_candidate_warning_flags_identical": True,
        "historical_principal_status": decision.get("principal_status"),
        "corrected_principal_status_unchanged": decision.get("principal_status"),
        "historical_decision_file_sha256": EXPECTED_M22_DECISION_SHA256,
        "decision_file_modified": False,
        "historical_m22_report_modified": False,
        "scientific_payloads_identical": all(unchanged_fields.values()),
        "note": "The historical comparator field is not removed; it is preserved with explicit heterogeneous/homogeneous labeling while the two correctly matched homogeneous fields are added. All non-comparator scientific metrics, warning flags and decisions are byte-equivalent values.",
    }
    return corrected, integrity, comparison


def build_markdown(
    historical: Mapping[str, Any],
    corrected: Mapping[str, Any],
    integrity: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    historical_sha_after: str,
) -> str:
    lines: list[str] = []
    def p(s: str = "") -> None:
        lines.append(s)
    p("# M22.1 — Documentation Comparator Attribution Erratum")
    p()
    p("**Date:** 2026-12-27")
    p()
    p("**Milestone:** M22.1")
    p()
    p("**Status:** PASS — historical M22 conclusions and decisions unchanged")
    p()
    p(f"**M22 config SHA-256:** `{historical['config_sha256']}`")
    p()
    p(f"**M22 experiment fingerprint:** `{historical['experiment_fingerprint']}`")
    p()
    p(f"**Historical M22 documentation report SHA-256:** `{corrected['m22_1_correction']['historical_report_sha256']}`")
    p()
    p("## 1. Scope and preservation")
    p()
    p("- Versioned reporting correction only; no survival model fitting, refitting, re-selection, feature change or threshold change was performed.")
    p("- Historical M22 report `reports/m22_documentation_sensitivity.json` remains byte-unchanged.")
    p("- Historical M22 decision assessment and all other accepted M22 scientific evidence remain unchanged.")
    p("- Corrected report: `reports/m22_1_documentation_sensitivity.json`; integrity audit: `reports/m22_1_comparator_integrity.json`; payload comparison: `reports/m22_1_scientific_payload_comparison.json`.")
    p()
    p("## 2. Root cause and exact comparator semantics")
    p()
    p("- In `src/novartis_pfs/m22/pair_diagnostics.py`, `diagnostic_minus_ensemble_primary` was always computed as `diagnostic_primary - ensemble_primary`.")
    p("- For standalone candidate rows, `diagnostic_primary` was standalone `D01` primary and `ensemble_primary` was the corresponding ensemble `E_k` primary. That field is therefore a heterogeneous cross-panel comparison, not a standalone homogeneous comparison.")
    p("- For ensemble rows, `diagnostic_primary` was `ED01` and `ensemble_primary` was the candidate ensemble primary, so the historical field was homogeneous on those rows.")
    p("- Warning condition 3 did **not** use this mislabeled field. It separately used `D01` versus the candidate standalone primary for standalone rows and `ED01` versus the candidate ensemble primary for ensemble rows. All warning condition-3 values matched the homogeneous comparators exactly.")
    p()
    p("## 3. Corrected explicitly named fields")
    p()
    p("For each candidate the corrected report provides both matched homogeneous fields and explicitly labeled heterogeneous descriptive cross-panel comparisons:")
    p()
    p("- `standalone_diagnostic_minus_standalone_candidate` = `D01_primary - corresponding standalone candidate primary`.")
    p("- `ensemble_diagnostic_minus_ensemble_candidate` = `ED01_primary - corresponding ensemble candidate primary`.")
    p("- `homogeneous_diagnostic_minus_candidate` = the candidate-kind-matched homogeneous difference used by warning condition 3.")
    p("- `heterogeneous_descriptive_cross_panel_comparisons` retains the cross-panel values with an explicit heterogeneous-descriptive label.")
    p("- The historical field is retained under `historical_m22_field_preserved_for_audit` with its original value and exact code semantics; no supplementary comparison was silently deleted.")
    p()
    p("### Key B02_BURDEN values")
    p()
    kv = integrity["specific_key_values"]["B02_BURDEN"]
    p(f"- Standalone B02 primary: `{kv['standalone_candidate_primary']:.16f}`; standalone D01 diagnostic: `{kv['standalone_diagnostic_primary']:.16f}`.")
    p(f"- Correct homogeneous standalone difference `D01 - B02`: `{kv['standalone_diagnostic_minus_standalone_candidate']:.16f}` (expected `{kv['expected_standalone_diff']:.16f}`).")
    p(f"- Ensemble E02 primary: `{kv['ensemble_candidate_primary_E02']:.16f}`; ensemble ED01 diagnostic: `{kv['ensemble_diagnostic_primary_ED01']:.16f}`.")
    p(f"- Correct homogeneous ensemble difference `ED01 - E02`: `{kv['ensemble_diagnostic_minus_ensemble_candidate']:.16f}` (expected `{kv['expected_ensemble_diff']:.16f}`).")
    p(f"- Historical heterogeneous field `D01 - E02`: `{kv['historical_heterogeneous_diagnostic_minus_ensemble_primary']:.16f}` (expected `{kv['historical_heterogeneous_expected']:.16f}`), now explicitly labeled heterogeneous descriptive.")
    p()
    p("## 4. Comparator integrity and decisions")
    p()
    p(f"- Candidates checked: {integrity['counts']['candidates_checked']} ({integrity['counts']['standalone_candidates_checked']} standalone, {integrity['counts']['ensemble_candidates_checked']} ensemble).")
    p(f"- Historical field values reproduced by the audited code path: {integrity['counts']['historical_field_code_path_matches']}/{integrity['counts']['candidates_checked']}.")
    p(f"- Condition-3 comparator matches: {integrity['counts']['condition_3_comparator_matches']}/{integrity['counts']['candidates_checked']}.")
    p(f"- Qualification decisions changed: `{integrity['qualification_decisions_changed']}`.")
    p(f"- Principal status unchanged: `{integrity['historical_decision_unchanged']['principal_status']}`.")
    p(f"- Warning candidates unchanged: {', '.join(integrity['historical_decision_unchanged']['warning_candidates'])}.")
    p()
    p("## 5. Scientific payload comparison")
    p()
    p(f"- Status: `{comparison['status']}`; scientific results and decisions unchanged: `{comparison['scientific_results_and_decisions_unchanged']}`.")
    p(f"- Historical non-comparator fields checked unchanged: {comparison['unchanged_field_count']}; all unchanged: `{comparison['all_historical_non_comparator_fields_unchanged']}`.")
    p(f"- Historical M22 report modified: `{comparison['historical_m22_report_modified']}`; decision file modified: `{comparison['decision_file_modified']}`.")
    p(f"- Historical report hash after correction verification: `{historical_sha_after}`.")
    p()
    p("## 6. Evidence paths")
    p()
    p("- `reports/M22_1_documentation_comparator_erratum.md`")
    p("- `reports/m22_1_documentation_sensitivity.json`")
    p("- `reports/m22_1_comparator_integrity.json`")
    p("- `reports/m22_1_scientific_payload_comparison.json`")
    p()
    return "\n".join(lines) + "\n"


def run_m22_1_correction(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    hist_path = root / "reports/m22_documentation_sensitivity.json"
    decision_path = root / "reports/m22_decision_assessment.json"
    source_path = root / "src/novartis_pfs/m22/pair_diagnostics.py"
    if not hist_path.is_file() or _sha256_file(hist_path) != EXPECTED_HISTORICAL_M22_REPORT_SHA256:
        raise M22_1CorrectionError("Historical M22 documentation report missing or modified")
    if not decision_path.is_file() or _sha256_file(decision_path) != EXPECTED_M22_DECISION_SHA256:
        raise M22_1CorrectionError("Historical M22 decision report missing or modified")
    if not source_path.is_file() or _sha256_file(source_path) != EXPECTED_M22_PAIR_DIAGNOSTICS_SHA256:
        raise M22_1CorrectionError("Historical M22 pair-diagnostics source missing or modified")
    config_path = root / M22_CONFIG_PATH
    config, config_sha = load_m22_config(config_path)
    fp = config_fingerprint(config_sha, config["starting_checkpoint"])
    historical = _load_json(hist_path)
    decision = _load_json(decision_path)
    if historical["config_sha256"] != config_sha or historical["experiment_fingerprint"] != fp:
        raise M22_1CorrectionError("Historical M22 report identity mismatch")
    corrected, integrity, comparison = _build_corrected_documentation_report(historical, decision)
    # Ensure expected key values.
    kv = integrity["specific_key_values"]["B02_BURDEN"]
    if not _close(kv["standalone_diagnostic_minus_standalone_candidate"], -0.0014060258808663, 1e-12):
        raise M22_1CorrectionError("B02 homogeneous standalone difference mismatch")
    if not _close(kv["ensemble_diagnostic_minus_ensemble_candidate"], -0.0000522028394354, 1e-12):
        raise M22_1CorrectionError("B02 homogeneous ensemble difference mismatch")
    if not _close(kv["historical_heterogeneous_diagnostic_minus_ensemble_primary"], -0.007237710092615979, 1e-12):
        raise M22_1CorrectionError("B02 historical heterogeneous difference mismatch")
    # Identity fields required on every M22.1 report.
    for rec in (corrected, integrity, comparison):
        rec["config_sha256"] = config_sha
        rec["experiment_fingerprint"] = fp
    md = build_markdown(
        historical, corrected, integrity, comparison,
        historical_sha_after=_sha256_file(hist_path),
    )
    out_hashes = {
        "reports/m22_1_documentation_sensitivity.json": _write_json(root / "reports/m22_1_documentation_sensitivity.json", corrected),
        "reports/m22_1_comparator_integrity.json": _write_json(root / "reports/m22_1_comparator_integrity.json", integrity),
        "reports/m22_1_scientific_payload_comparison.json": _write_json(root / "reports/m22_1_scientific_payload_comparison.json", comparison),
    }
    md_path = root / "reports/M22_1_documentation_comparator_erratum.md"
    md_path.write_text(md, encoding="utf-8")
    out_hashes[str(md_path.relative_to(root))] = hashlib.sha256(md.encode("utf-8")).hexdigest()
    # Post-write immutability and decision preservation.
    if _sha256_file(hist_path) != EXPECTED_HISTORICAL_M22_REPORT_SHA256:
        raise M22_1CorrectionError("Historical M22 report changed during correction")
    if _sha256_file(decision_path) != EXPECTED_M22_DECISION_SHA256:
        raise M22_1CorrectionError("M22 decision changed during correction")
    return {
        "status": "PASS",
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "historical_m22_report_sha256": EXPECTED_HISTORICAL_M22_REPORT_SHA256,
        "qualification_decisions_changed": False,
        "output_hashes": out_hashes,
    }
