"""Verify M29.1 clean predictions, components and LORO against original M29."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import CLEAN_PARITY_TOL, EXPECTED_CLEAN_PRIMARIES, M29_1_CONFIG_FILE_SHA256


def build_clean_parity_report(
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    corrected_cv_report: Mapping[str, Any],
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    historical_cv = json.loads((root / "reports/m29_cv_results.json").read_text(encoding="utf-8"))
    historical_primaries = {r["candidate_id"]: float(r["clean_primary"]) for r in historical_cv["rows"]}
    corrected_primaries = {r["candidate_id"]: float(r["clean_primary"]) for r in corrected_cv_report["rows"]}
    rows = []
    failures = []
    max_report_diff = 0.0
    for rid, expected in EXPECTED_CLEAN_PRIMARIES.items():
        corr = corrected_primaries.get(rid)
        hist = historical_primaries.get(rid)
        if corr is None or hist is None:
            failures.append(f"missing_primary:{rid}")
            continue
        diff_expected = abs(corr - expected)
        diff_hist = abs(corr - hist)
        max_report_diff = max(max_report_diff, diff_expected, diff_hist)
        passed = diff_expected <= CLEAN_PARITY_TOL and diff_hist <= CLEAN_PARITY_TOL
        if not passed:
            failures.append(f"clean_primary_mismatch:{rid}:expected={expected}:corrected={corr}:historical={hist}")
        rows.append({
            "candidate_id": rid, "expected_clean_primary": expected,
            "historical_m29_clean_primary": hist, "corrected_clean_primary": corr,
            "abs_diff_vs_expected": diff_expected, "abs_diff_vs_historical": diff_hist,
            "passed": passed,
        })
    # Original private M29 clean arrays and LORO are used only for parity verification.
    orig_paths = sorted(glob.glob(str(root / "artifacts/m29/m29-*/fold_*.json")))
    original_private_available = len(orig_paths) == 15
    private_compare = {
        "original_private_clean_checkpoints_found": len(orig_paths),
        "original_private_availability_expected_15": 15,
        "clean_panel_prediction_max_abs_diff_by_row": {},
        "clean_component_max_abs_diff_by_key": {},
        "loro_candidate_prediction_max_abs_diff": {},
        "loro_c_index_max_abs_diff": 0.0,
        "loro_target_ids_identical": True,
        "folds_compared": 0,
    }
    if original_private_available:
        rows_panel = list(next(iter(fold_payloads.values()))["scenario_panel_predictions"]["clean"].keys())
        max_panel = {rid: 0.0 for rid in rows_panel}
        max_comp: dict[str, float] = {}
        max_loro_pred: dict[str, float] = {}
        max_loro_c = 0.0
        loro_ids_equal = True
        for p in orig_paths:
            orig = json.loads(Path(p).read_text(encoding="utf-8"))
            key = (int(orig["repeat_seed"]), int(orig["outer_fold"]))
            if key not in fold_payloads:
                failures.append(f"missing_corrected_fold_for_parity:{key}")
                continue
            corr = fold_payloads[key]
            private_compare["folds_compared"] += 1
            for rid in rows_panel:
                a = np.asarray(orig["scenario_panel_predictions"]["clean"][rid], dtype=float)
                b = np.asarray(corr["scenario_panel_predictions"]["clean"][rid], dtype=float)
                if a.shape != b.shape:
                    failures.append(f"clean_prediction_shape_mismatch:{key}:{rid}")
                    continue
                max_panel[rid] = max(max_panel[rid], float(np.max(np.abs(a - b))))
            for ck, arr_orig in orig["clean_components"].items():
                if ck not in corr["clean_components"]:
                    failures.append(f"clean_component_missing_corrected:{key}:{ck}")
                    continue
                a = np.asarray(arr_orig, dtype=float); b = np.asarray(corr["clean_components"][ck], dtype=float)
                if a.shape != b.shape:
                    failures.append(f"clean_component_shape_mismatch:{key}:{ck}")
                    continue
                max_comp[ck] = max(max_comp.get(ck, 0.0), float(np.max(np.abs(a - b))))
            orig_loro = {t["target_regime"]: t for t in orig["loro"]["evaluated_targets"]}
            corr_loro = {t["target_regime"]: t for t in corr["loro"]["evaluated_targets"]}
            if set(orig_loro) != set(corr_loro):
                failures.append(f"loro_target_set_mismatch:{key}")
            for r in sorted(set(orig_loro) & set(corr_loro)):
                if list(orig_loro[r].get("target_validation_ids", [])) != list(corr_loro[r].get("target_validation_ids", [])):
                    loro_ids_equal = False
                    failures.append(f"loro_target_ids_mismatch:{key}:{r}")
                for cand in ("REF_K05_P3", "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX", "T04_WITHIN_TREATMENT_RANKING", "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX"):
                    po = np.asarray(orig_loro[r]["predictions_private"][cand], dtype=float)
                    pc = np.asarray(corr_loro[r]["predictions_private"][cand], dtype=float)
                    if po.shape != pc.shape:
                        failures.append(f"loro_prediction_shape_mismatch:{key}:{r}:{cand}")
                        continue
                    max_loro_pred[cand] = max(max_loro_pred.get(cand, 0.0), float(np.max(np.abs(po - pc))))
                    max_loro_c = max(max_loro_c, abs(float(orig_loro[r]["candidates"][cand]["c_index"]) - float(corr_loro[r]["candidates"][cand]["c_index"])))
        private_compare["clean_panel_prediction_max_abs_diff_by_row"] = max_panel
        private_compare["clean_component_max_abs_diff_by_key"] = max_comp
        private_compare["loro_candidate_prediction_max_abs_diff"] = max_loro_pred
        private_compare["loro_c_index_max_abs_diff"] = float(max_loro_c)
        private_compare["loro_target_ids_identical"] = bool(loro_ids_equal)
        for rid, d in max_panel.items():
            if d > 1e-12:
                failures.append(f"clean_private_prediction_mismatch:{rid}:{d}")
        for ck, d in max_comp.items():
            if d > 1e-12:
                failures.append(f"clean_private_component_mismatch:{ck}:{d}")
        for cand, d in max_loro_pred.items():
            if d > 1e-12:
                failures.append(f"loro_private_prediction_mismatch:{cand}:{d}")
        if max_loro_c > 1e-12:
            failures.append(f"loro_c_index_mismatch:{max_loro_c}")
    passed = not failures
    return {
        "schema_version": "m29-1-clean-parity-v1", "milestone": "M29.1", "date": "2026-12-29",
        "config_file_sha256": M29_1_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "clean_primary_tolerance": CLEAN_PARITY_TOL,
        "clean_primary_parity_rows": rows,
        "max_clean_primary_abs_diff": float(max_report_diff),
        "historical_reports_clean_primary_source": "reports/m29_cv_results.json",
        "original_private_m29_clean_parity": private_compare,
        "leave_one_regime_out_parity": {
            "independent_of_stress_dispatch_correction": True,
            "checked": bool(original_private_available),
            "target_regime": "1000",
            "all_candidate_prediction_max_abs_diff": private_compare["loro_candidate_prediction_max_abs_diff"],
            "c_index_max_abs_diff": private_compare["loro_c_index_max_abs_diff"],
            "target_ids_identical": private_compare["loro_target_ids_identical"],
            "status": "PASS" if not any("loro" in f for f in failures) else "FAIL",
        },
        "failures": failures, "all_checks_passed": passed, "status": "PASS" if passed else "FAIL",
        "note": "Clean results should be identical because original defect affected only non-clean candidate frame dispatch. Original private checkpoints were read for parity verification only and never used to build corrected scenario results.",
    }
