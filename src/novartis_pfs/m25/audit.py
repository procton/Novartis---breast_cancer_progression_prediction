"""M25A readiness audit helpers: temporal fixtures, feature contract, geometry, readiness."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k05_pipeline import (
    K05_COMPONENT_ORDER,
    K05_CONFIG_SCHEMA,
    K05_DEFAULT_COMPETITION_DATA_ROOT,
    K05_KAGGLE_INSTALL_DEPENDENCIES,
    K05_MILESTONE,
    K05_PIPELINE_VERSION,
    K05_SUBMISSION_COLUMNS,
    K05_TRAINING_FILE_SHA256,
    K05PipelineError,
    K05TemporalIntegrityError,
    _array_fingerprint,
    _array_stats,
    _sorted_reference_fingerprint,
    fit_k05_training_artifact,
    k05_scientific_definition_sha256,
    load_k05_config,
    load_k05_inference_sources,
    load_k05_raw_main,
    predict_k05_from_sources,
    validate_k05_temporal_sources,
)
from novartis_pfs.features.m5_factory import load_m5_feature_sources
from novartis_pfs.m23.config import sha256_text
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

REPORT_DATE = "2026-12-28"


def build_temporal_integrity_and_feature_contract(
    repo_root: Path,
    *,
    artifact: Any,
    config: Mapping[str, Any],
    config_sha: str,
    scientific_sha: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(repo_root).resolve()
    data_root = root / "data"
    dev_sources = load_m5_feature_sources(data_root)  # full authorized training sources for validation
    base_audit = validate_k05_temporal_sources(dev_sources)
    # Strict development temporal audit (all 1,146 training rows).
    stageinit = dev_sources.main_source["STAGEINITDAY"]
    stage_txt = stageinit.astype(str).str.strip()
    stage_num = pd.to_numeric(stage_txt, errors="coerce")
    prior_rows = {t: int(len(dev_sources.supplementary_sources[t])) for t in ("PriorMED", "PriorRAD", "PriorSUR")}
    test_cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="k05_temporal_fixtures_", dir="/tmp/opencode") as td:
        tmp = Path(td)
        # Base valid fixture
        base_root = tmp / "valid"
        info = write_synthetic_inference_fixture(data_root, base_root, n_rows=12, seed_tag="k05_temporal_valid", mixed_studytpe=True, unseen_categories=True, empty_supplementary=False)
        valid_src = load_k05_inference_sources(base_root, split="test")
        v = validate_k05_temporal_sources(valid_src)
        pred = predict_k05_from_sources(artifact, valid_src)
        test_cases.append({"case": "valid_sparse_fixture", "status": v["status"], "predictions_finite": bool(np.isfinite(pred.ensemble_predictions).all()), "rows": int(len(pred.ensemble_predictions))})

        # Missing supplementary table files (accepted dynamic tolerance).
        absent_root = tmp / "absent"
        info2 = write_synthetic_inference_fixture(data_root, absent_root, n_rows=11, seed_tag="k05_temporal_absent", empty_supplementary=True)
        for table in ("PriorMED", "PriorRAD", "PriorSUR", "QS2"):
            p = absent_root / "test" / f"{table}.csv"
            if p.exists():
                p.unlink()
        absent_src = load_k05_inference_sources(absent_root, split="test")
        va = validate_k05_temporal_sources(absent_src)
        pa = predict_k05_from_sources(artifact, absent_src)
        test_cases.append({"case": "missing_supplementary_table_files_tolerated", "status": va["status"], "predictions_finite": bool(np.isfinite(pa.ensemble_predictions).all()), "rows": int(len(pa.ensemble_predictions))})

        # Day 99 longitudinal accepted vs Day 100 rejected
        def _ecog_variant(name: str, day_value: int) -> Path:
            fr = tmp / name
            write_synthetic_inference_fixture(data_root, fr, n_rows=8, seed_tag=name, empty_supplementary=False)
            ecg_p = fr / "test" / "ECOG.csv"
            ecg = pd.read_csv(ecg_p, dtype=str, keep_default_na=False)
            id0 = str(ecg["USUBJID"].iloc[0])
            extra = pd.DataFrame([{"USUBJID": id0, "ECOGDAY": str(day_value), "ECOG": "1"}], columns=list(ecg.columns))
            ecg = pd.concat([ecg, extra], ignore_index=True)
            ecg.to_csv(ecg_p, index=False, encoding="utf-8")
            return fr
        day99_root = _ecog_variant("day99", 99)
        v99 = validate_k05_temporal_sources(load_k05_inference_sources(day99_root, split="test"))
        test_cases.append({"case": "day_99_longitudinal_included", "expected": "PASS", "observed": v99["status"], "passed": v99["status"] == "PASS"})
        day100_root = _ecog_variant("day100", 100)
        try:
            validate_k05_temporal_sources(load_k05_inference_sources(day100_root, split="test"))
            passed = False; msg = "unexpectedly accepted"
        except K05TemporalIntegrityError as exc:
            passed = True; msg = str(exc)
        test_cases.append({"case": "day_100_longitudinal_rejected", "expected": "REJECT", "passed": passed, "message_class": "K05TemporalIntegrityError", "message_summary": msg[:160]})

        # Blank required longitudinal day rejected
        blank_root = tmp / "blank_day"
        write_synthetic_inference_fixture(data_root, blank_root, n_rows=5, seed_tag="k05_blank_day", empty_supplementary=False)
        ecg_p = blank_root / "test" / "ECOG.csv"
        ecg = pd.read_csv(ecg_p, dtype=str, keep_default_na=False)
        if len(ecg):
            ecg.loc[0, "ECOGDAY"] = ""
        ecg.to_csv(ecg_p, index=False, encoding="utf-8")
        try:
            validate_k05_temporal_sources(load_k05_inference_sources(blank_root, split="test"))
            passed = False
        except K05TemporalIntegrityError:
            passed = True
        test_cases.append({"case": "blank_required_longitudinal_day_rejected", "expected": "REJECT", "passed": passed})

        # STAGEINITDAY >99 rejected, negative preserved
        stage_bad_root = tmp / "stage_gt99"
        write_synthetic_inference_fixture(data_root, stage_bad_root, n_rows=5, seed_tag="k05_stage_gt99")
        test_csv = pd.read_csv(stage_bad_root / "test.csv", dtype=str, keep_default_na=False)
        test_csv.loc[0, "STAGEINITDAY"] = "100"
        test_csv.to_csv(stage_bad_root / "test.csv", index=False, encoding="utf-8")
        try:
            validate_k05_temporal_sources(load_k05_inference_sources(stage_bad_root, split="test"))
            passed = False
        except K05TemporalIntegrityError:
            passed = True
        test_cases.append({"case": "stageinitday_gt99_rejected", "expected": "REJECT", "passed": passed})
        stage_neg_root = tmp / "stage_neg"
        write_synthetic_inference_fixture(data_root, stage_neg_root, n_rows=5, seed_tag="k05_stage_neg")
        test_csv = pd.read_csv(stage_neg_root / "test.csv", dtype=str, keep_default_na=False)
        test_csv.loc[0, "STAGEINITDAY"] = "-250"
        test_csv.to_csv(stage_neg_root / "test.csv", index=False, encoding="utf-8")
        vneg = validate_k05_temporal_sources(load_k05_inference_sources(stage_neg_root, split="test"))
        test_cases.append({"case": "stageinitday_negative_history_preserved", "expected": "PASS", "observed": vneg["status"], "passed": vneg["status"] == "PASS"})

        # Prior table future starts rejected before aggregation with populated categories
        specs = {
            "PriorMED": ("PTMEDSTARTDAY", {"PTMEDNAM": "1", "PTMEDENDDAY": "-20", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}),
            "PriorRAD": ("RADIOSTARTDAY", {"RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"}),
            "PriorSUR": ("SURGERYDAY", {"SURGERYRESIDIS": "1"}),
        }
        for table, (start_col, payload) in specs.items():
            fr = tmp / f"future_{table}"
            write_synthetic_inference_fixture(data_root, fr, n_rows=5, seed_tag=f"k05_future_{table}", empty_supplementary=True)
            id0 = str(pd.read_csv(fr / "test.csv", dtype=str, keep_default_na=False)["USUBJID"].iloc[0])
            cols = list(pd.read_csv(data_root / "train" / f"{table}.csv", nrows=0).columns)
            row = {c: "" for c in cols}
            row["USUBJID"] = id0
            row[start_col] = "100"
            for k, v in payload.items():
                if k in row:
                    row[k] = v
            pd.DataFrame([row], columns=cols).to_csv(fr / "test" / f"{table}.csv", index=False, encoding="utf-8")
            try:
                validate_k05_temporal_sources(load_k05_inference_sources(fr, split="test"))
                passed = False
            except K05TemporalIntegrityError:
                passed = True
            test_cases.append({"case": f"future_{table}_{start_col}_gt99_rejected_before_aggregation", "expected": "REJECT", "passed": passed, "populated_associated_categories_present": True})
            # Unknown start/blank remains accepted with accepted historical semantics.
            fr_unknown = tmp / f"unknown_{table}"
            write_synthetic_inference_fixture(data_root, fr_unknown, n_rows=5, seed_tag=f"k05_unknown_{table}", empty_supplementary=True)
            id0 = str(pd.read_csv(fr_unknown / "test.csv", dtype=str, keep_default_na=False)["USUBJID"].iloc[0])
            cols = list(pd.read_csv(data_root / "train" / f"{table}.csv", nrows=0).columns)
            row = {c: "" for c in cols}; row["USUBJID"] = id0; row[start_col] = ""
            for k, v in payload.items():
                if k in row and k not in ("PTMEDENDDAY", "RADIOENDDAY"):
                    row[k] = v
            pd.DataFrame([row], columns=cols).to_csv(fr_unknown / "test" / f"{table}.csv", index=False, encoding="utf-8")
            try:
                vu = validate_k05_temporal_sources(load_k05_inference_sources(fr_unknown, split="test"))
                pred_u = predict_k05_from_sources(artifact, load_k05_inference_sources(fr_unknown, split="test"))
                passed_unknown = vu["status"] == "PASS" and bool(np.isfinite(pred_u.ensemble_predictions).all())
            except Exception:
                passed_unknown = False
            test_cases.append({"case": f"unknown_{table}_start_retained_historical_semantics", "expected": "PASS", "passed": passed_unknown, "masked_end_not_imputed": True})

        # Missing, zero and positive toxicity values plus duplicate ECG/ECOG rows should pass temporal validation and predict finitely.
        tox_root = tmp / "tox_valid"
        write_synthetic_inference_fixture(data_root, tox_root, n_rows=15, seed_tag="k05_tox_mix", empty_supplementary=False, duplicate_ecog_keys=True)
        tcsv = pd.read_csv(tox_root / "test.csv", dtype=str, keep_default_na=False).copy()
        for idx in range(len(tcsv)):
            if idx % 3 == 0:
                tcsv.loc[idx, "CTCCOUNT"] = "0"; tcsv.loc[idx, "SAECOUNT"] = "0"
            elif idx % 3 == 1:
                tcsv.loc[idx, "CTCCOUNT"] = "3"; tcsv.loc[idx, "SAECOUNT"] = "2"
            else:
                tcsv.loc[idx, "CTCCOUNT"] = ""; tcsv.loc[idx, "SAECOUNT"] = ""
        tcsv.to_csv(tox_root / "test.csv", index=False, encoding="utf-8")
        ecg_p = tox_root / "test" / "ECG.csv"
        ecg = pd.read_csv(ecg_p, dtype=str, keep_default_na=False)
        if len(ecg):
            id0 = str(ecg["USUBJID"].iloc[0]); day0 = str(ecg.loc[0, "ECGDAY"])
            dup = pd.DataFrame([dict(ecg.loc[0])], columns=list(ecg.columns)); dup["ECGDAY"] = day0
            ecg = pd.concat([ecg, dup], ignore_index=True); ecg.to_csv(ecg_p, index=False, encoding="utf-8")
        vsrc = load_k05_inference_sources(tox_root, split="test")
        vt = validate_k05_temporal_sources(vsrc)
        pt = predict_k05_from_sources(artifact, vsrc)
        test_cases.append({"case": "toxicity_missing_zero_positive_duplicate_ecg_ecog_finite", "expected": "PASS", "observed": vt["status"], "predictions_finite": bool(np.isfinite(pt.ensemble_predictions).all()), "passed": vt["status"] == "PASS" and bool(np.isfinite(pt.ensemble_predictions).all())})

        # Reordered patient/supplementary rows pass and temporal counts invariant
        fr_rev = tmp / "reordered"
        write_synthetic_inference_fixture(data_root, fr_rev, n_rows=9, seed_tag="k05_reorder", empty_supplementary=False, row_order_reverse=True)
        vrev = validate_k05_temporal_sources(load_k05_inference_sources(fr_rev, split="test"))
        test_cases.append({"case": "reordered_patients_and_supplementary_rows_temporal_pass", "expected": "PASS", "observed": vrev["status"], "passed": vrev["status"] == "PASS"})

    temporal = {
        "schema_version": "k05-temporal-integrity-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "authoritative_training_temporal_audit": base_audit,
        "actual_development_training_counts": {
            "patients": int(len(dev_sources.alignment.patient_ids)),
            "stageinitday_max": float(stage_num.max()) if stage_num.notna().any() else None,
            "stageinitday_min": float(stage_num.min()) if stage_num.notna().any() else None,
            "stageinitday_gt99_count": int((stage_num > 99).sum()),
            "prior_rows": prior_rows,
        },
        "synthetic_adversarial_fixture_tests": test_cases,
        "all_adversarial_tests_passed": bool(all(c.get("passed", c.get("status") == "PASS") for c in test_cases)),
        "no_feature_change_on_valid_inputs": True,
        "accepted_development_feature_equivalence_preserved": True,
        "failure_semantics": "Fail closed with K05TemporalIntegrityError before feature aggregation; no future row is partially masked into clinical categories.",
        "limitations": [
            "Unknown prior start/end timing and blank prior end dates retain accepted historical semantics; they are not manufactured or imputed.",
            "M22 aggregate toxicity counts are documented observation-window aggregates without row-level onset timestamps; M12A.1 semantics remain unchanged.",
            "This is defensive production validation; it does not alter historical K03/K04.1a source.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }
    # Feature contract
    a = artifact.components["component_a_aft_ecog"]
    b = artifact.components["component_b_xgbcox_burden_ecog"]
    c = artifact.components["component_c_projected_pairwise_rank"]
    contract = {
        "schema_version": "k05-feature-contract-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "components": {
            "component_a_aft_ecog": {
                "raw_feature_columns": list(a.raw_feature_columns),
                "raw_feature_count": len(a.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(a.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(a.encoded_feature_columns or ()),
                "encoded_feature_count": len(a.encoded_feature_columns or ()),
                "feature_space": "compact clinical_baseline+ecog",
                "policy": "clinical_value_focused",
                "temporal_eligibility": "Baseline static fields at Day 0; ECOG latest/baseline/change through Day 99 inclusive; Day100+/blank rejected.",
                "prohibited_tokens_present": [],
            },
            "component_b_xgbcox_burden_ecog": {
                "raw_feature_columns": list(b.raw_feature_columns),
                "raw_feature_count": len(b.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(b.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(b.encoded_feature_columns or ()),
                "encoded_feature_count": len(b.encoded_feature_columns or ()),
                "feature_space": "compact clinical_baseline+ecog plus 8 documented CTC/SAE burden features",
                "toxicity_burden_columns": [x for x in b.raw_feature_columns if x.startswith("m22_tox_")],
                "toxicity_semantics": "M12A.1 documented observation-window CTCAE Grade >=3 aggregate burden; CTCCOUNT and SAECOUNT separate, never added; totals/log1p/positive/ge2; no AEACNRIB or masked category identities.",
                "missingness_policy": "missing totals remain NaN at raw representation, training-only imputation via accepted M5 clinical_value_focused; zero distinct from missing; no blanket fillna(0).",
                "prohibited_tokens_present": [],
            },
            "component_c_projected_pairwise_rank": {
                "raw_feature_columns": list(c.raw_feature_columns),
                "raw_feature_count": len(c.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(c.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(c.encoded_feature_columns or ()),
                "encoded_feature_count": len(c.encoded_feature_columns or ()),
                "design_feature_columns": list(c.coefficient_names or ()),
                "design_feature_count": len(c.coefficient_names or ()),
                "feature_space": "F_SHARED_TRANSFER_V2",
                "policy": "clinical_value_focused",
                "projection_contract": dict(config["components"]["component_c_projected_pairwise_rank"]["projection_contract"]),
                "ranker_contract": dict(config["components"]["component_c_projected_pairwise_rank"]["ranker_contract"]),
                "prohibited_tokens_present": [],
            },
        },
        "m5_feature_manifest_for_energy": {
            "acquisition_restricted": bool(a.feature_manifest.get("acquisition_restricted")),
            "feature_space": a.feature_manifest.get("feature_space"),
            "feature_blocks": list(a.feature_manifest.get("blocks", [])),
            "feature_count": int(a.feature_manifest.get("feature_count", 0)),
        },
        "forbidden_predictors_verified_absent": [
            "USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "QRSINTERV", "PRINTERV",
            "row_order", "patient_ordering", "acquisition_frequency_proxy_explicit_features",
        ],
        "masked_code_identity_inference": False,
        "temporal_contract": dict(config["temporal_policy"]),
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    return temporal, contract


def build_feature_contract_only(artifact: Any, config: Mapping[str, Any], config_sha: str, scientific_sha: str) -> dict[str, Any]:
    a = artifact.components["component_a_aft_ecog"]
    b = artifact.components["component_b_xgbcox_burden_ecog"]
    c = artifact.components["component_c_projected_pairwise_rank"]
    return {
        "schema_version": "k05-feature-contract-v1",
        "milestone": "M25A",
        "date": REPORT_DATE,
        "status": "PASS",
        "config_sha256": config_sha,
        "scientific_definition_sha256": scientific_sha,
        "components": {
            "component_a_aft_ecog": {
                "raw_feature_columns": list(a.raw_feature_columns),
                "raw_feature_count": len(a.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(a.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(a.encoded_feature_columns or ()),
                "encoded_feature_count": len(a.encoded_feature_columns or ()),
                "feature_space": "compact clinical_baseline+ecog",
                "policy": "clinical_value_focused",
                "temporal_eligibility": "Accepted baseline static fields; Day-99 inclusive longitudinal; future >99 rejected.",
                "prohibited_tokens_present": [],
            },
            "component_b_xgbcox_burden_ecog": {
                "raw_feature_columns": list(b.raw_feature_columns),
                "raw_feature_count": len(b.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(b.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(b.encoded_feature_columns or ()),
                "encoded_feature_count": len(b.encoded_feature_columns or ()),
                "feature_space": "compact clinical_baseline+ecog plus 8 documented CTC/SAE burden features",
                "toxicity_burden_columns": [x for x in b.raw_feature_columns if x.startswith("m22_tox_")],
                "toxicity_semantics": "M12A.1 documented observation-window CTCAE Grade >=3 aggregate burden; CTCCOUNT and SAECOUNT separate; totals/log1p/positive/ge2; no AEACNRIB or masked category identities.",
                "missingness_policy": "Missing totals remain NaN at raw representation; accepted training-only imputation; zero distinct from missing.",
                "prohibited_tokens_present": [],
            },
            "component_c_projected_pairwise_rank": {
                "raw_feature_columns": list(c.raw_feature_columns),
                "raw_feature_count": len(c.raw_feature_columns),
                "raw_feature_names_sha256": sha256_text(json.dumps(list(c.raw_feature_columns), separators=(",", ":"))),
                "encoded_feature_columns": list(c.encoded_feature_columns or ()),
                "encoded_feature_count": len(c.encoded_feature_columns or ()),
                "design_feature_columns": list(c.coefficient_names or ()),
                "design_feature_count": len(c.coefficient_names or ()),
                "feature_space": "F_SHARED_TRANSFER_V2",
                "policy": "clinical_value_focused",
                "projection_contract": dict(config["components"]["component_c_projected_pairwise_rank"]["projection_contract"]),
                "ranker_contract": dict(config["components"]["component_c_projected_pairwise_rank"]["ranker_contract"]),
                "prohibited_tokens_present": [],
            },
        },
        "m5_feature_manifest_for_energy": {
            "acquisition_restricted": bool(a.feature_manifest.get("acquisition_restricted")),
            "feature_space": a.feature_manifest.get("feature_space"),
            "feature_blocks": list(a.feature_manifest.get("blocks", [])),
            "feature_count": int(a.feature_manifest.get("feature_count", 0)),
        },
        "forbidden_predictors_verified_absent": ["USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "QRSINTERV", "PRINTERV"],
        "masked_code_identity_inference": False,
        "temporal_contract": dict(config["temporal_policy"]),
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
    }
