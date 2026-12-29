"""K06 dynamic fixture generation, notebook parity and native-runtime verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import sha256_file, validate_submission_file
from novartis_pfs.deployment.k05_parity import (
    _array_max_abs,
    _order_flip_pair_count,
    _populate_rich_fixture,
    _read_str_csv,
    _spearman,
    _subset_rich_fixture,
    _write_sample,
    _write_str_csv,
)
from novartis_pfs.deployment.k06_pipeline import (
    K06_CANDIDATE_ID,
    K06_COMPONENT_ORDER,
    K06_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
    K06_CROSS_TOLERANCE_SPEARMAN_MIN,
    K06_NOTEBOOK_PATH,
    K06_RELEASE_ID,
    K06_SAME_RUNTIME_TOLERANCE,
    K06_SCIENTIFIC_DEFINITION_SHA256,
    K06_STARTING_CHECKPOINT,
    K06_TRAINING_TOTAL_PATIENTS,
)

K06_PARITY_SCHEMA = "k06-parity-v1"
K06_FIXTURE_INVENTORY_SCHEMA = "k06-fixture-inventory-v1"
REPORT_DATE = "2026-12-29"
K06_CONFIG_PATH = "configs/k06_treatment_neutral_ensemble.json"


def _copy_fixture(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _subset_fixture_extended(dest: Path, source_root: Path, ids: Sequence[str]) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    main = _read_str_csv(source_root / "test.csv")
    main = main[main["USUBJID"].astype(str).isin(set(ids))].copy()
    order = {pid: i for i, pid in enumerate(ids)}
    main["__order__"] = main["USUBJID"].astype(str).map(order)
    main = main.sort_values("__order__", kind="mergesort").drop(columns=["__order__"]).reset_index(drop=True)
    _write_str_csv(dest / "test.csv", main)
    for table in sorted((source_root / "test").glob("*.csv")):
        frame = _read_str_csv(table)
        if "USUBJID" in frame.columns and len(frame):
            frame = frame[frame["USUBJID"].astype(str).isin(set(ids))].reset_index(drop=True)
        _write_str_csv(dest / "test" / table.name, frame)
    _write_sample(dest, list(ids))


def build_k06_fixtures(repo_root: str | Path, fixture_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    fixture_dir = Path(fixture_root).resolve()
    if fixture_dir.exists():
        shutil.rmtree(fixture_dir)
    fixture_dir.mkdir(parents=True, exist_ok=True)
    data_root = root / "data"
    fixtures: list[dict[str, Any]] = []
    inventory: dict[str, Any] = {}

    def add(name: str, inference_root: Path, *, expect_reject: bool = False, split: str = "test", description: str, checks: Sequence[str] = ()) -> None:
        fixtures.append({
            "name": name, "inference_root": str(inference_root), "split": split,
            "expect_reject": bool(expect_reject), "description": description,
        })
        inventory[name] = {
            "description": description, "expect_reject": bool(expect_reject),
            "checks": list(checks),
            "n_rows": int(len(_read_str_csv(Path(inference_root) / f"{split}.csv"))) if Path(inference_root, f"{split}.csv").is_file() else None,
        }

    # A. Six supplied placeholder patients.
    add("A_placeholder_six", data_root, description="Six official synthetic placeholder patients from local data/test.csv", checks=["submission_contract", "n07_unclipped"])

    # B. Dynamic synthetic 37-patient mixed-study rich cohort.
    b_root = fixture_dir / "B_synthetic_37"
    write_synthetic_inference_fixture(
        data_root, b_root, n_rows=37, seed_tag="k06_parity_B", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=False,
        duplicate_ecog_keys=True, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    _populate_rich_fixture(b_root, seed_tag="B")
    b_ids = [str(v) for v in _read_str_csv(b_root / "test.csv")["USUBJID"].tolist()]
    add("B_synthetic_37", b_root, description="37-patient dynamic synthetic mixed-study-type rich cohort with unseen categories and sparse tables", checks=["submission_contract", "same_runtime_parity", "cross_runtime_thresholds", "n07_unclipped"])

    # C. Structural missingness 23-patient cohort with missing optional files.
    c_root = fixture_dir / "C_structural_missingness_23"
    write_synthetic_inference_fixture(
        data_root, c_root, n_rows=23, seed_tag="k06_parity_C", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=True,
        duplicate_ecog_keys=False, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    for table_name in ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"):
        path = c_root / "test" / table_name
        if path.is_file():
            path.unlink()
    add("C_structural_missingness_23", c_root, description="23-patient structural missingness cohort with absent optional supplementary files", checks=["missing_files_tolerated", "submission_contract", "n07_unclipped"])

    # D. All supplementary tables present but empty.
    d_root = fixture_dir / "D_all_supplementary_empty_23"
    write_synthetic_inference_fixture(
        data_root, d_root, n_rows=23, seed_tag="k06_parity_D", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(d_root, seed_tag="D")
    for table in sorted((d_root / "test").glob("*.csv")):
        frame = _read_str_csv(table)
        _write_str_csv(table, frame.iloc[0:0].copy())
    add("D_all_supplementary_empty_23", d_root, description="23-patient cohort with all eight supplementary tables present but empty", checks=["empty_tables_tolerated", "submission_contract", "n07_unclipped"])

    # E. Missing optional supplementary files.
    e_root = fixture_dir / "E_missing_optional_files_25"
    write_synthetic_inference_fixture(
        data_root, e_root, n_rows=25, seed_tag="k06_parity_E", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(e_root, seed_tag="E")
    for table_name in ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv", "ECG.csv"):
        path = e_root / "test" / table_name
        if path.is_file():
            path.unlink()
    add("E_missing_optional_files_25", e_root, description="25-patient cohort with multiple missing optional supplementary files", checks=["missing_files_tolerated", "submission_contract", "n07_unclipped"])

    # R. Rich mixed 120-patient cohort for invariance/batch checks.
    r_root = fixture_dir / "R_rich_mixed_120"
    write_synthetic_inference_fixture(
        data_root, r_root, n_rows=120, seed_tag="k06_parity_R", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=False,
        duplicate_ecog_keys=True, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    _populate_rich_fixture(r_root, seed_tag="R")
    r_ids = [str(v) for v in _read_str_csv(r_root / "test.csv")["USUBJID"].tolist()]
    add("R_rich_mixed_120", r_root, description="120-patient rich mixed-study cohort for invariance and batch checks", checks=["submission_contract", "same_runtime_parity", "cross_runtime_thresholds", "n07_unclipped"])

    # F. Single-patient inference.
    f_root = fixture_dir / "F_single_patient_1"
    _subset_fixture_extended(f_root, b_root, b_ids[:1])
    add("F_single_patient_1", f_root, description="Single-patient inference cohort", checks=["single_patient_submission", "n07_unclipped"])

    # G. Dynamic 1,000-patient cohort.
    g_root = fixture_dir / "G_dynamic_1000"
    write_synthetic_inference_fixture(
        data_root, g_root, n_rows=1000, seed_tag="k06_parity_G", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(g_root, seed_tag="G")
    add("G_dynamic_1000", g_root, description="1,000-patient dynamic mixed-study cohort for scaling, memory and runtime verification", checks=["dynamic_scaling_1000", "submission_contract", "n07_unclipped"])

    # H. THERAPY5 active perturbation of B.
    h_root = fixture_dir / "H_therapy5_active"
    _copy_fixture(b_root, h_root)
    main_h = _read_str_csv(h_root / "test.csv")
    main_h["THERAPY5"] = "1"
    _write_str_csv(h_root / "test.csv", main_h)
    add("H_therapy5_active", h_root, description="B_synthetic_37 with THERAPY5 active for every patient; predictions must be invariant", checks=["predictions_identical_to_B", "n07_unclipped"])

    # I. Complete baseline treatment perturbation of B.
    i_root = fixture_dir / "I_baseline_treatment_perturbation"
    _copy_fixture(b_root, i_root)
    main_i = _read_str_csv(i_root / "test.csv")
    for col in ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5"):
        if col in main_i.columns:
            vals = []
            for raw in main_i[col].tolist():
                txt = str(raw).strip()
                vals.append("1" if txt == "0" else "0" if txt == "1" else "1")
            main_i[col] = vals
    _write_str_csv(i_root / "test.csv", main_i)
    add("I_baseline_treatment_perturbation", i_root, description="B_synthetic_37 with all baseline treatment flags perturbed; predictions must be identical", checks=["predictions_identical_to_B", "n07_unclipped"])

    # J. Missing and conflicting ECOG observations.
    j_root = fixture_dir / "J_ecog_missing_conflict"
    _copy_fixture(b_root, j_root)
    ecog_j = _read_str_csv(j_root / "test" / "ECOG.csv")
    if len(b_ids) >= 2:
        ecog_j = ecog_j[ecog_j["USUBJID"].astype(str) != b_ids[0]].copy()  # complete missingness for patient 0
        existing = ecog_j[ecog_j["USUBJID"].astype(str) == b_ids[1]]
        day_val = str(existing["ECOGDAY"].iloc[0]) if len(existing) else "0"
        conflict = {c: "" for c in ecog_j.columns}
        conflict["USUBJID"] = b_ids[1]
        conflict["ECOGDAY"] = day_val
        conflict["ECOG"] = "3" if (len(existing) == 0 or str(existing["ECOG"].iloc[0]) != "3") else "0"
        ecog_j = pd.concat([ecog_j, pd.DataFrame([conflict], columns=ecog_j.columns)], ignore_index=True)
    _write_str_csv(j_root / "test" / "ECOG.csv", ecog_j)
    add("J_ecog_missing_conflict", j_root, description="B_synthetic_37 with complete missing ECOG for one patient and same-day conflicting ECOG for another", checks=["missing_conflict_ecog_tolerated", "n07_unclipped"])

    # K. Prior-medication temporal edge cases (unknown starts, blank ends, day 99, negative).
    k_root = fixture_dir / "K_prior_medication_temporal_edges"
    _copy_fixture(b_root, k_root)
    prior_k = _read_str_csv(k_root / "test" / "PriorMED.csv")
    extra_rows = []
    for idx, pid in enumerate(b_ids[:6]):
        row = {c: "" for c in prior_k.columns}
        row["USUBJID"] = pid
        row["PTMEDNAM"] = str((idx % 6) + 1)
        row["PTMEDSTARTDAY"] = ["", "-200", "0", "99", "-50", ""][idx]
        row["PTMEDENDDAY"] = ["", "-10", "50", "99", "", "-20"][idx]
        row["PTMEDSET"] = str((idx % 3) + 1)
        row["PTMEDBRESP"] = str((idx % 4) + 1)
        row["PTMEDREAS"] = str((idx % 2) + 1)
        extra_rows.append(row)
    _write_str_csv(k_root / "test" / "PriorMED.csv", pd.concat([prior_k, pd.DataFrame(extra_rows, columns=prior_k.columns)], ignore_index=True))
    for table, start_col, payload in (
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "99", "RADIOSET": "1", "RADIOLOC": "2"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "99"}),
    ):
        path = k_root / "test" / f"{table}.csv"
        frame = _read_str_csv(path)
        rows = []
        for pid in b_ids[:3]:
            row = {c: "" for c in frame.columns}
            row["USUBJID"] = pid
            row[start_col] = "99"
            for kk, vv in payload.items():
                if kk in row:
                    row[kk] = vv
            rows.append(row)
        _write_str_csv(path, pd.concat([frame, pd.DataFrame(rows, columns=frame.columns)], ignore_index=True))
    add("K_prior_medication_temporal_edges", k_root, description="B_synthetic_37 with unknown prior starts, blank masked ends, negative historical days and Day-99 prior starts accepted under P3", checks=["temporal_edge_cases_pass", "n07_unclipped"])

    # R variants: shuffled supplementary tables, reversed patient order, batches 1/5/11/64.
    r_shuf = fixture_dir / "R_shuffled_supplementary"
    _copy_fixture(r_root, r_shuf)
    for idx, path in enumerate(sorted((r_shuf / "test").glob("*.csv"))):
        frame = _read_str_csv(path)
        if len(frame) > 1:
            rng = np.random.default_rng(71 + idx)
            frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
            _write_str_csv(path, frame)
    add("R_shuffled_supplementary", r_shuf, description="R_rich_mixed_120 with independently row-shuffled supplementary tables", checks=["row_shuffle_invariance_vs_R", "submission_contract"])

    r_rev = fixture_dir / "R_reversed_patient_order"
    _subset_fixture_extended(r_rev, r_root, list(reversed(r_ids)))
    add("R_reversed_patient_order", r_rev, description="R_rich_mixed_120 with main patient rows reversed and original supplementary tables", checks=["patient_order_invariance_vs_R", "submission_contract"])

    for size in (1, 5, 11, 64):
        sub_root = fixture_dir / f"R_batch_{size}"
        _subset_fixture_extended(sub_root, r_root, r_ids[:size])
        add(f"R_batch_{size}", sub_root, description=f"First {size} patients of R_rich_mixed_120 as an independent batch", checks=["batch_composition_invariance_vs_R", "submission_contract"])

    # L. Unsupported future-information rejection fixtures.
    for tag, desc in (("L_future_day100_longitudinal", "Day-100 longitudinal ECOG rejected before feature construction"), ("L_blank_longitudinal_day", "Blank required longitudinal timestamp rejected")):
        l_root = fixture_dir / tag
        _copy_fixture(b_root, l_root)
        ecog_l = _read_str_csv(l_root / "test" / "ECOG.csv")
        if tag == "L_future_day100_longitudinal":
            row = {c: "" for c in ecog_l.columns}; row["USUBJID"] = b_ids[0]; row["ECOGDAY"] = "100"; row["ECOG"] = "1"
            ecog_l = pd.concat([ecog_l, pd.DataFrame([row], columns=ecog_l.columns)], ignore_index=True)
        else:
            if len(ecog_l) == 0:
                row = {c: "" for c in ecog_l.columns}; row["USUBJID"] = b_ids[0]; row["ECOGDAY"] = ""; row["ECOG"] = "1"
                ecog_l = pd.DataFrame([row], columns=ecog_l.columns)
            else:
                ecog_l.loc[0, "ECOGDAY"] = ""
        _write_str_csv(l_root / "test" / "ECOG.csv", ecog_l)
        add(tag, l_root, expect_reject=True, description=desc, checks=["reject_K06TemporalIntegrityError"])

    l_stage = fixture_dir / "L_stageinitday_gt99"
    _copy_fixture(b_root, l_stage)
    main_l = _read_str_csv(l_stage / "test.csv")
    main_l.loc[0, "STAGEINITDAY"] = "100"
    _write_str_csv(l_stage / "test.csv", main_l)
    add("L_stageinitday_gt99", l_stage, expect_reject=True, description="STAGEINITDAY >99 rejected before feature construction", checks=["reject_K06TemporalIntegrityError"])

    for table, start_col, payload in (
        ("PriorMED", "PTMEDSTARTDAY", {"PTMEDNAM": "1", "PTMEDENDDAY": "-20", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}),
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "1"}),
    ):
        l_root = fixture_dir / f"L_future_{table.lower()}_start"
        _copy_fixture(b_root, l_root)
        frame = _read_str_csv(l_root / "test" / f"{table}.csv")
        row = {c: "" for c in frame.columns}; row["USUBJID"] = b_ids[0]; row[start_col] = "100"
        for kk, vv in payload.items():
            if kk in row:
                row[kk] = vv
        _write_str_csv(l_root / "test" / f"{table}.csv", pd.concat([frame, pd.DataFrame([row], columns=frame.columns)], ignore_index=True))
        add(f"L_future_{table.lower()}_start", l_root, expect_reject=True, description=f"Explicit future {table} start at Day 100 rejected before feature construction", checks=["reject_K06TemporalIntegrityError"])

    manifest = {
        "schema_version": K06_FIXTURE_INVENTORY_SCHEMA, "date": REPORT_DATE,
        "repo_root": str(root), "data_root": str(data_root),
        "config_path": str(root / K06_CONFIG_PATH),
        "fixtures": fixtures, "inventory": inventory,
    }
    (fixture_dir / "fixture_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def _run_process(cmd: Sequence[str], *, cwd: Path, env: Mapping[str, str] | None, timeout: int = 1200) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        proc = subprocess.run(list(cmd), cwd=str(cwd), env=dict(env) if env is not None else None, text=True, capture_output=True, timeout=timeout)
        return {"returncode": int(proc.returncode), "wall_seconds": float(time.perf_counter() - start), "stdout": proc.stdout, "stderr": proc.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"returncode": -999, "wall_seconds": float(time.perf_counter() - start), "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "", "stderr": f"TIMEOUT {timeout}"}


def _npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: np.asarray(f[k]) for k in f.files}


def _env_specs(repo_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "name": "local_reference_research_env", "kind": "research_reference",
            "python": str(Path(sys.executable)), "expected_runtime_profile_id": None,
            "verify_native": False, "notebook_execution": False,
        },
        {
            "name": "native_profile1_numpy213_scipy1181_xgboost350", "kind": "native_profile",
            "python": str(repo_root / "experiments/local/k04_1/venv_kaggle_native/bin/python"),
            "expected_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
            "verify_native": True, "notebook_execution": True,
        },
        {
            "name": "native_profile2_numpy213_scipy1163_xgboost341", "kind": "native_profile",
            "python": str(repo_root / "experiments/local/k04_1a/venv_kaggle_native_341/bin/python"),
            "expected_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
            "verify_native": True, "notebook_execution": True,
        },
    ]


def _submission_file_checks(submission_path: Path, fixture_root: Path, split: str) -> dict[str, Any]:
    main = _read_str_csv(fixture_root / f"{split}.csv")
    expected_ids = [str(v) for v in main["USUBJID"].tolist()]
    if not submission_path.is_file():
        return {"valid": False, "error": "submission file missing", "row_count": 0}
    try:
        summary = dict(validate_submission_file(submission_path, expected_ids))
        summary.pop("submission_path", None)
        header = submission_path.read_text(encoding="utf-8").splitlines()[0]
        return {"valid": True, "header_exact": header == "USUBJID,prediction", "validation_summary": summary}
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"[:500], "row_count": 0}


def _component_meta_equal(local_meta: Mapping[str, Any], nb_meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid, lc in local_meta.get("components", {}).items():
        nc = nb_meta.get("components", {}).get(cid, {})
        fields = {}
        for field in (
            "raw_feature_columns", "encoded_feature_columns", "model_params", "model_fingerprint",
            "projection_fingerprint", "coefficient_fingerprint", "training_reference_fingerprint",
            "training_reference_size", "normalization_mode", "raw_feature_count", "encoded_feature_count",
            "categorical_columns", "training_raw_prediction_count",
        ):
            fields[field] = {"equal": bool(lc.get(field) == nc.get(field)), "local": lc.get(field), "notebook": nc.get(field)}
        diag_fields = {}
        for dfield in (
            "k06_preprocessor_fingerprint", "k06_raw_feature_names_sha256",
            "k06_raw_missingness_mask_sha256", "k06_raw_matrix_values_sha256",
            "k06_encoded_feature_names_sha256", "k06_encoded_matrix_values_sha256",
            "k06_rare_encoder_fingerprint", "k06_scaler_fingerprint",
            "k06_toxicity_factory_state_sha256", "k06_projection_B_sha256", "k06_projection_B_shape",
            "k06_coefficient_sha256", "k06_projection_rank_x", "k06_projection_rank_z",
            "k06_projection_rank_w", "k06_projected_design_shape", "k06_training_coefficient_l2_norm",
            "convergence_status", "num_boost_round", "iterations", "objective_value",
        ):
            lv = lc.get("diagnostics", {}).get(dfield)
            nv = nc.get("diagnostics", {}).get(dfield)
            diag_fields[dfield] = {"equal": bool(lv == nv), "local": lv, "notebook": nv}
        out[cid] = {
            "fields": fields, "diagnostic_fields": diag_fields,
            "all_equal": bool(all(v["equal"] for v in fields.values()) and all(v["equal"] for v in diag_fields.values())),
        }
    return out


def _run_notebook_worker(
    env_spec: Mapping[str, Any],
    *, repo_root: Path, notebook_path: Path, fixture: Mapping[str, Any], outdir: Path, submission_path: Path,
) -> dict[str, Any]:
    worker = repo_root / "src/novartis_pfs/deployment/k06_notebook_worker.py"
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        env_spec["python"], str(worker), "--notebook", str(notebook_path),
        "--data-root", str(repo_root / "data"), "--inference-root", fixture["inference_root"],
        "--inference-split", fixture["split"], "--submission-path", str(submission_path),
        "--outdir", str(outdir),
    ]
    if fixture.get("expect_reject"):
        cmd.append("--expect-reject")
    env = os.environ.copy(); env.pop("PYTHONPATH", None)
    proc = _run_process(cmd, cwd=repo_root, env=env, timeout=600)
    result_path = outdir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    return {"process": proc, "result": result, "outdir": outdir, "submission_path": submission_path}


def run_k06_parity(repo_root: str | Path, *, reuse_existing: bool = False) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    parity_root = root / "artifacts/k06/parity"
    fixture_root = parity_root / "fixtures"
    fixture_manifest_path = fixture_root / "fixture_manifest.json"
    if reuse_existing and fixture_manifest_path.is_file():
        manifest = json.loads(fixture_manifest_path.read_text(encoding="utf-8"))
    else:
        if parity_root.exists():
            shutil.rmtree(parity_root)
        parity_root.mkdir(parents=True, exist_ok=True)
        manifest = build_k06_fixtures(root, fixture_root)
    notebook_path = root / K06_NOTEBOOK_PATH
    config_path = root / K06_CONFIG_PATH
    config_sha = sha256_file(config_path)
    env_specs = _env_specs(root)
    src_path = str(root / "src")
    local_results: dict[str, Any] = {}
    for spec in env_specs:
        outdir = parity_root / f"local_{spec['name']}"
        outdir.mkdir(parents=True, exist_ok=True)
        local_result_path = outdir / "local_result.json"
        if reuse_existing and local_result_path.is_file():
            meta = json.loads(local_result_path.read_text(encoding="utf-8"))
            proc = {"returncode": 0, "wall_seconds": 0.0, "stdout": "", "stderr": ""}
        else:
            env = os.environ.copy(); env["PYTHONPATH"] = src_path
            cmd = [
                spec["python"], "-m", "novartis_pfs.deployment.k06_local_worker",
                "--config", str(config_path), "--fixture-manifest", str(fixture_manifest_path),
                "--outdir", str(outdir),
            ]
            if spec["verify_native"]:
                cmd.append("--verify-native")
            proc = _run_process(cmd, cwd=root, env=env, timeout=900)
            if proc["returncode"] != 0:
                raise RuntimeError(f"Local worker failed for {spec['name']}: rc={proc['returncode']} stderr={proc['stderr'][:1200]}")
            meta = json.loads(local_result_path.read_text(encoding="utf-8"))
        local_results[spec["name"]] = {"spec": spec, "outdir": outdir, "process": proc, "meta": meta}
        print(f"[K06 parity] local worker {spec['name']} status={meta.get('status', 'local')} wall={proc['wall_seconds']:.2f}s", flush=True)

    notebook_results: dict[str, dict[str, Any]] = {}
    for spec in env_specs:
        if not spec["notebook_execution"]:
            continue
        per_fixture: dict[str, Any] = {}
        env_root = parity_root / f"notebook_{spec['name']}"
        for fx in manifest["fixtures"]:
            name = fx["name"]
            outdir = env_root / name
            submission_path = outdir / "submission.csv"
            result_path = outdir / "result.json"
            if reuse_existing and result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                res = {"process": {"returncode": 0, "wall_seconds": result.get("wall_seconds", 0.0), "stdout": "", "stderr": ""}, "result": result, "outdir": outdir, "submission_path": submission_path}
            else:
                res = _run_notebook_worker(spec, repo_root=root, notebook_path=notebook_path, fixture=fx, outdir=outdir, submission_path=submission_path)
            per_fixture[name] = res
            print(f"[K06 parity] notebook {spec['name']} {name} status={res['result'].get('status')} wall={res['result'].get('wall_seconds', res['process']['wall_seconds']):.2f}s", flush=True)
        notebook_results[spec["name"]] = per_fixture

    # Same-runtime local-worker vs clean-process notebook parity.
    local_notebook_parity: dict[str, Any] = {}
    for spec in env_specs:
        if not spec["notebook_execution"]:
            continue
        name = spec["name"]
        local = local_results[name]
        local_meta = local["meta"]
        nb_map = notebook_results[name]
        env_parity: dict[str, Any] = {
            "runtime_profile_id": (local_meta.get("runtime_verification") or {}).get("runtime_profile_id"),
            "same_runtime_tolerance_abs": K06_SAME_RUNTIME_TOLERANCE,
            "fixtures": {}, "failure_list": [],
        }
        all_env_pass = True
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            local_fx = local_meta["fixtures"].get(fname, {})
            nb = nb_map.get(fname, {})
            nb_meta = nb.get("result", {})
            if fx.get("expect_reject"):
                passed = bool(
                    local_fx.get("status") == "REJECTED" and nb_meta.get("status") == "REJECTED"
                    and local_fx.get("error_type") == "K06TemporalIntegrityError"
                    and nb_meta.get("error_type") == "K06TemporalIntegrityError"
                    and nb_meta.get("local_project_import_present_in_sys_modules") is False
                    and nb_meta.get("submission_file_exists_after_execution") is False
                )
                env_parity["fixtures"][fname] = {
                    "expect_reject": True, "local_status": local_fx.get("status"),
                    "notebook_status": nb_meta.get("status"),
                    "local_error_type": local_fx.get("error_type"),
                    "notebook_error_type": nb_meta.get("error_type"),
                    "notebook_clean_process_no_local_project_import": nb_meta.get("local_project_import_present_in_sys_modules") is False,
                    "notebook_submission_absent_after_rejection": nb_meta.get("submission_file_exists_after_execution") is False,
                    "pass": passed,
                }
                if not passed:
                    all_env_pass = False
                    env_parity["failure_list"].append(f"{fname}: rejection parity failed")
                continue
            if local_fx.get("status") != "PASS" or nb_meta.get("status") != "PASS":
                env_parity["fixtures"][fname] = {
                    "pass": False, "local_status": local_fx.get("status"), "notebook_status": nb_meta.get("status"),
                    "notebook_error_type": nb_meta.get("error_type"), "notebook_error_message": nb_meta.get("error_message"),
                }
                all_env_pass = False
                env_parity["failure_list"].append(f"{fname}: non-PASS status")
                continue
            local_arr = _npz_dict(local["outdir"] / f"fixture_{fname}.npz")
            nb_arr = _npz_dict(nb["outdir"] / "arrays.npz")
            keys = sorted(k for k in local_arr if k in nb_arr and k != "original_order_ids")
            array_diffs = {}
            max_diff = 0.0
            ranks_identical = True
            for key in keys:
                diff, exact = _array_max_abs(local_arr[key], nb_arr[key])
                array_diffs[key] = {"max_abs_diff": diff, "exact_equal": exact, "shape_equal": local_arr[key].shape == nb_arr[key].shape}
                max_diff = max(max_diff, diff)
                if key == "ensemble_predictions":
                    ranks_identical = bool(np.array_equal(np.argsort(np.argsort(local_arr[key])), np.argsort(np.argsort(nb_arr[key]))))
            ids_equal = bool(list(local_arr["original_order_ids"].astype(str)) == list(nb_arr["original_order_ids"].astype(str)))
            comp_cmp = {
                "training_membership_sha256_equal": local_meta["training_population"]["training_membership_sha256"] == nb_meta.get("training_membership_sha256"),
                "training_counts_equal": local_meta["training_population"]["total_patients"] == nb_meta.get("training_population", {}).get("n_patients")
                    and local_meta["training_population"]["observed_events"] == nb_meta.get("training_population", {}).get("events")
                    and local_meta["training_population"]["right_censored_observations"] == nb_meta.get("training_population", {}).get("censored"),
                "components": _component_meta_equal(local_meta, nb_meta),
            }
            components_equal = all(item["all_equal"] for item in comp_cmp["components"].values())
            sub_check = _submission_file_checks(nb["submission_path"], Path(fx["inference_root"]), fx["split"])
            markers_ok = all(nb_meta.get("stdout_markers", {}).values())
            clean_ok = nb_meta.get("local_project_import_present_in_sys_modules") is False
            passed = bool(
                ids_equal and components_equal and max_diff <= K06_SAME_RUNTIME_TOLERANCE
                and ranks_identical and sub_check.get("valid") and markers_ok and clean_ok
                and comp_cmp["training_membership_sha256_equal"] and comp_cmp["training_counts_equal"]
            )
            env_parity["fixtures"][fname] = {
                "pass": passed, "ids_and_order_identical": ids_equal,
                "components_and_feature_hashes_equal": components_equal,
                "components_comparison": comp_cmp, "max_abs_prediction_diff": max_diff,
                "array_comparisons": array_diffs, "ranks_and_ties_identical": ranks_identical,
                "notebook_clean_process": clean_ok, "notebook_markers_all_present": markers_ok,
                "submission_file_validation": sub_check,
            }
            if not passed:
                all_env_pass = False
                env_parity["failure_list"].append(f"{fname}: same-runtime parity failed (max_diff={max_diff}, ids={ids_equal}, comps={components_equal}, ranks={ranks_identical}, sub={sub_check.get('valid')})")
        env_parity["status"] = "PASS" if all_env_pass else "FAIL"
        env_parity["all_checks_passed"] = bool(all_env_pass)
        env_parity["fixture_count"] = len(manifest["fixtures"])
        local_notebook_parity[name] = env_parity

    # Dynamic cohort/invariance checks from clean-process notebook outputs.
    dynamic_env_results: dict[str, Any] = {}
    for spec in env_specs:
        if not spec["notebook_execution"]:
            continue
        name = spec["name"]
        nb_map = notebook_results[name]
        arrays: dict[str, dict[str, np.ndarray]] = {}
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            if nb_map[fname]["result"].get("status") == "PASS":
                arrays[fname] = _npz_dict(nb_map[fname]["outdir"] / "arrays.npz")
        def pred_map(fname: str) -> dict[str, float]:
            arr = arrays[fname]
            ids = [str(x) for x in arr["original_order_ids"].tolist()]
            return {pid: float(v) for pid, v in zip(ids, arr["ensemble_predictions"].tolist())}
        checks: dict[str, Any] = {}
        base_map = pred_map("R_rich_mixed_120")
        for variant in ("R_shuffled_supplementary", "R_reversed_patient_order", "R_batch_1", "R_batch_5", "R_batch_11", "R_batch_64"):
            m = pred_map(variant)
            diffs = [abs(m[k] - base_map[k]) for k in m]
            maxd = float(max(diffs)) if diffs else 0.0
            checks[f"{variant}_vs_R_by_id_prediction_max_abs_diff"] = maxd
            checks[f"{variant}_vs_R_by_id_prediction_pass"] = bool(maxd <= K06_SAME_RUNTIME_TOLERANCE and set(m).issubset(set(base_map)))
        r_input_ids = [str(v) for v in _read_str_csv(Path(manifest["fixtures"][[f["name"] for f in manifest["fixtures"]].index("R_reversed_patient_order")]["inference_root"]) / "test.csv")["USUBJID"].tolist()]
        checks["R_reversed_ids_and_input_order_identical"] = bool([str(x) for x in arrays["R_reversed_patient_order"]["original_order_ids"].tolist()] == r_input_ids)
        # Treatment invariance H/I vs B by patient ID.
        b_map = pred_map("B_synthetic_37")
        for variant in ("H_therapy5_active", "I_baseline_treatment_perturbation"):
            m = pred_map(variant)
            diffs = [abs(m[k] - b_map[k]) for k in m]
            maxd = float(max(diffs)) if diffs else 0.0
            checks[f"{variant}_vs_B_by_id_prediction_max_abs_diff"] = maxd
            checks[f"{variant}_vs_B_by_id_prediction_pass"] = bool(maxd <= K06_SAME_RUNTIME_TOLERANCE and set(m) == set(b_map))
        for fname, key in (("D_all_supplementary_empty_23", "all_supplementary_empty"), ("E_missing_optional_files_25", "missing_optional_files"), ("J_ecog_missing_conflict", "ecog_missing_conflict"), ("K_prior_medication_temporal_edges", "prior_temporal_edges"), ("F_single_patient_1", "single_patient"), ("G_dynamic_1000", "dynamic_1000")):
            arr = arrays[fname]["ensemble_predictions"]
            checks[f"{key}_finite"] = bool(np.isfinite(arr).all())
            checks[f"{key}_n"] = int(len(arr))
            checks[f"{key}_min"] = float(np.min(arr))
            checks[f"{key}_max"] = float(np.max(arr))
            checks[f"{key}_submission_valid"] = bool(_submission_file_checks(nb_map[fname]["submission_path"], Path(manifest["fixtures"][[f["name"] for f in manifest["fixtures"]].index(fname)]["inference_root"]), "test").get("valid"))
        # N07 arithmetic and no-clipping checks across all non-reject fixtures.
        n07_ok = True
        max_resid = 0.0
        any_neg = False
        any_gt1 = False
        for fname, arr in arrays.items():
            a = arr["A0__n07_scores"]; b = arr["B2__n07_scores"]; c = arr["C7__raw_predictions"]; e = arr["ensemble_predictions"]
            if not np.array_equal(c, arr["C7__n07_scores"]):
                n07_ok = False
            resid = float(np.max(np.abs((a + b + c) / 3.0 - e))) if len(e) else 0.0
            max_resid = max(max_resid, resid)
            if resid > 1e-12:
                n07_ok = False
            any_neg = any_neg or bool((e < 0.0).any())
            any_gt1 = any_gt1 or bool((e > 1.0).any())
        checks["n07_arithmetic_max_abs_residual"] = max_resid
        checks["n07_arithmetic_exact_pass"] = bool(n07_ok)
        checks["n07_unclipped_negative_values_observed"] = bool(any_neg)
        checks["n07_unclipped_greater_than_one_values_observed"] = bool(any_gt1)
        checks["n07_no_clipping_or_second_normalization_pass"] = bool(n07_ok and any_neg and any_gt1)
        sub_all = True
        sub_summary = {}
        reject_all = True
        reject_summary = {}
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            if fx.get("expect_reject"):
                r = nb_map[fname]["result"]
                ok = bool(r.get("status") == "REJECTED" and r.get("error_type") == "K06TemporalIntegrityError" and r.get("submission_file_exists_after_execution") is False and r.get("local_project_import_present_in_sys_modules") is False)
                reject_summary[fname] = ok
                reject_all = reject_all and ok
                continue
            chk = _submission_file_checks(nb_map[fname]["submission_path"], Path(fx["inference_root"]), fx["split"])
            sub_summary[fname] = chk.get("valid", False)
            sub_all = sub_all and bool(chk.get("valid"))
        checks["all_fixture_submission_validations_pass"] = bool(sub_all)
        checks["fixture_submission_validation_by_fixture"] = sub_summary
        checks["all_adversarial_rejections_passed"] = bool(reject_all)
        checks["rejection_by_fixture"] = reject_summary
        all_checks_pass = bool(
            all(v for k, v in checks.items() if k.endswith("_pass"))
            and checks["all_fixture_submission_validations_pass"]
            and checks["all_adversarial_rejections_passed"]
        )
        dynamic_env_results[name] = {
            "status": "PASS" if all_checks_pass else "FAIL",
            "fixture_count": len(manifest["fixtures"]),
            "non_reject_fixture_count": sum(1 for fx in manifest["fixtures"] if not fx["expect_reject"]),
            "reject_fixture_count": sum(1 for fx in manifest["fixtures"] if fx["expect_reject"]),
            "checks": checks,
            "notebook_clean_processes": len(manifest["fixtures"]),
            "all_notebook_processes_no_local_project_import": bool(all(
                notebook_results[name][fx["name"]]["result"].get("local_project_import_present_in_sys_modules") is False for fx in manifest["fixtures"]
            )),
        }
    dynamic_status = "PASS" if dynamic_env_results and all(v["status"] == "PASS" for v in dynamic_env_results.values()) else "FAIL"
    local_notebook_report = {
        "schema_version": "k06-local-notebook-parity-v1", "milestone": "K06", "date": REPORT_DATE,
        "status": "PASS" if local_notebook_parity and all(v["status"] == "PASS" for v in local_notebook_parity.values()) and dynamic_status == "PASS" else "FAIL",
        "release_identifier": K06_RELEASE_ID, "config_sha256": config_sha,
        "scientific_definition_sha256": K06_SCIENTIFIC_DEFINITION_SHA256,
        "notebook_path": K06_NOTEBOOK_PATH, "same_runtime_tolerance_abs": K06_SAME_RUNTIME_TOLERANCE,
        "execution_mode": "clean independent Python process per fixture; notebook worker imports only stdlib and executes plain notebook cells without local project imports",
        "environment_results": local_notebook_parity,
        "dynamic_cohort_validation": {
            "status": dynamic_status,
            "fixtures_inventory": manifest["inventory"],
            "environment_results": dynamic_env_results,
            "requirements_covered": {
                "A_placeholder_six": "six official synthetic placeholder patients",
                "B_synthetic_37": ">=37-patient mixed study dynamic synthetic cohort with unseen categories",
                "C_structural_missingness_23": ">=23-patient structural missingness cohort",
                "D_all_supplementary_empty_23": "all supplementary tables present but empty",
                "E_missing_optional_files_25": "multiple missing optional supplementary files",
                "F_single_patient_1": "single-patient inference",
                "G_dynamic_1000": "1,000-patient dynamic scaling/memory/runtime cohort",
                "H_therapy5_active": "THERAPY5 active invariance vs B",
                "I_baseline_treatment_perturbation": "complete baseline treatment perturbation invariance vs B",
                "J_ecog_missing_conflict": "missing and same-day conflicting ECOG observations",
                "K_prior_medication_temporal_edges": "unknown prior timing, blank masked ends, negative days and Day-99 prior starts under P3",
                "L_future_rejections": "Day-100 longitudinal, blank longitudinal day, STAGEINITDAY>99 and explicit future PriorMED/PriorRAD/PriorSUR starts rejected",
                "R_rich_invariance": "row-shuffled supplementary tables, reversed patient order and batch sizes 1/5/11/64 vs full 120-rich cohort",
            },
        },
        "all_checks_passed": bool(local_notebook_parity and all(v["status"] == "PASS" for v in local_notebook_parity.values()) and dynamic_status == "PASS"),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k06_local_notebook_parity.json").write_text(json.dumps(local_notebook_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    # Cross-environment parity (local research env vs each native profile).
    ref_name = "local_reference_research_env"
    ref = local_results[ref_name]; ref_meta = ref["meta"]
    ref_train = _npz_dict(ref["outdir"] / "training_arrays.npz")
    cross_env: dict[str, Any] = {}
    supported_profiles: list[str] = []
    for spec in env_specs:
        if spec["kind"] != "native_profile":
            continue
        name = spec["name"]
        nat = local_results[name]; nat_meta = nat["meta"]; nat_train = _npz_dict(nat["outdir"] / "training_arrays.npz")
        pair: dict[str, Any] = {
            "native_profile_id": spec["expected_runtime_profile_id"],
            "considered_runtime_profile_id": (nat_meta.get("runtime_verification") or {}).get("runtime_profile_id"),
            "native_runtime_verification_status": (nat_meta.get("runtime_verification") or {}).get("status"),
            "thresholds": {"max_abs_final_prediction_diff": K06_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE, "within_cohort_spearman_min": K06_CROSS_TOLERANCE_SPEARMAN_MIN},
            "training_contract_parity": {}, "training_numeric_differences": {}, "fixtures": {}, "failure_list": [],
        }
        tc = pair["training_contract_parity"]
        tc["training_membership_sha256_exact"] = ref_meta["training_population"]["training_membership_sha256"] == nat_meta["training_population"]["training_membership_sha256"]
        tc["training_counts_exact"] = ref_meta["training_population"]["total_patients"] == nat_meta["training_population"]["total_patients"] and ref_meta["training_population"]["observed_events"] == nat_meta["training_population"]["observed_events"] and ref_meta["training_population"]["right_censored_observations"] == nat_meta["training_population"]["right_censored_observations"]
        tc["config_sha256_equal"] = ref_meta["config_sha256"] == nat_meta["config_sha256"]
        tc["component_contracts"] = {}
        all_exact_contract = True
        for cid in ref_meta["components"]:
            rc = ref_meta["components"][cid]; nc = nat_meta["components"][cid]
            rec = {
                "raw_feature_columns_exact": rc["raw_feature_columns"] == nc["raw_feature_columns"],
                "raw_feature_ordering_exact": rc["raw_feature_columns"] == nc["raw_feature_columns"],
                "encoded_feature_columns_exact": rc["encoded_feature_columns"] == nc["encoded_feature_columns"],
                "encoded_feature_ordering_exact": rc["encoded_feature_columns"] == nc["encoded_feature_columns"],
                "hyperparameters_model_params_exact": rc["model_params"] == nc["model_params"],
                "raw_missingness_mask_sha256_exact": rc["diagnostics"].get("k06_raw_missingness_mask_sha256") == nc["diagnostics"].get("k06_raw_missingness_mask_sha256"),
                "raw_matrix_values_sha256_exact": rc["diagnostics"].get("k06_raw_matrix_values_sha256") == nc["diagnostics"].get("k06_raw_matrix_values_sha256"),
                "encoded_feature_names_sha256_exact": rc["diagnostics"].get("k06_encoded_feature_names_sha256") == nc["diagnostics"].get("k06_encoded_feature_names_sha256"),
                "preprocessor_fingerprint_exact": rc["diagnostics"].get("k06_preprocessor_fingerprint") == nc["diagnostics"].get("k06_preprocessor_fingerprint"),
                "model_fingerprint_equal": rc["model_fingerprint"] == nc["model_fingerprint"],
                "training_reference_fingerprint_equal": rc["training_reference_fingerprint"] == nc["training_reference_fingerprint"],
            }
            if not (rec["raw_feature_columns_exact"] and rec["encoded_feature_columns_exact"] and rec["hyperparameters_model_params_exact"] and rec["raw_missingness_mask_sha256_exact"] and rec["preprocessor_fingerprint_exact"]):
                all_exact_contract = False
            tc["component_contracts"][cid] = rec
        tc["all_required_exact_contracts_pass"] = bool(tc["training_membership_sha256_exact"] and tc["training_counts_exact"] and tc["config_sha256_equal"] and all_exact_contract)
        tnd = pair["training_numeric_differences"]
        for key in sorted(set(ref_train) & set(nat_train)):
            diff, exact = _array_max_abs(ref_train[key], nat_train[key])
            tnd[key] = {"shape_ref": list(ref_train[key].shape), "shape_native": list(nat_train[key].shape), "max_abs_diff": diff, "exact_equal": exact}
        pair["c7_coefficient_max_abs_diff"] = tnd.get("C7__coefficient_array", {}).get("max_abs_diff")
        pair["c7_projection_matrix_max_abs_diff"] = tnd.get("C7__projection_B", {}).get("max_abs_diff")
        ref_c = ref_meta["components"]["component_c_projected_pairwise_rank_neutral"]
        nat_c = nat_meta["components"]["component_c_projected_pairwise_rank_neutral"]
        pair["c7_numerical_rank_comparison"] = {
            k + "_ref": ref_c["projection_stats"].get(k) for k in ("rank_x", "rank_z", "rank_w", "rank_z_residual")
        }
        pair["c7_numerical_rank_comparison"].update({k + "_native": nat_c["projection_stats"].get(k) for k in ("rank_x", "rank_z", "rank_w", "rank_z_residual")})
        pair["c7_numerical_rank_comparison"]["rank_equal"] = all(ref_c["projection_stats"].get(k) == nat_c["projection_stats"].get(k) for k in ("rank_x", "rank_z", "rank_w", "rank_z_residual"))
        all_fixture_thresholds = True
        max_final_overall = 0.0
        min_sp = None
        for fx in manifest["fixtures"]:
            if fx.get("expect_reject"):
                continue
            fname = fx["name"]
            ref_fx = ref["outdir"] / f"fixture_{fname}.npz"; nat_fx = nat["outdir"] / f"fixture_{fname}.npz"
            if not ref_fx.is_file() or not nat_fx.is_file():
                pair["failure_list"].append(f"{fname}: missing fixture arrays")
                all_fixture_thresholds = False; continue
            ra = _npz_dict(ref_fx); na = _npz_dict(nat_fx)
            ids_equal = bool(list(ra["original_order_ids"].astype(str)) == list(na["original_order_ids"].astype(str)))
            rec = {"ids_and_order_exact": ids_equal, "arrays": {}}
            max_final = 0.0
            for key in sorted(k for k in ra if k != "original_order_ids"):
                diff, exact = _array_max_abs(ra[key], na[key])
                rec["arrays"][key] = {"max_abs_diff": diff, "exact_equal": exact, "shape_equal": ra[key].shape == na[key].shape}
                if key == "ensemble_predictions":
                    max_final = diff
            rec["max_final_prediction_abs_diff"] = max_final
            ref_ens = ra["ensemble_predictions"]; nat_ens = na["ensemble_predictions"]
            sp = _spearman(ref_ens, nat_ens)
            rec["within_cohort_spearman"] = sp; rec["spearman_evaluable"] = sp is not None
            rec["rank_tie_count_ref"] = int(sum(c > 1 for c in np.unique(ref_ens, return_counts=True)[1]))
            rec["rank_tie_count_native"] = int(sum(c > 1 for c in np.unique(nat_ens, return_counts=True)[1]))
            rec["tie_count_difference"] = int(rec["rank_tie_count_native"] - rec["rank_tie_count_ref"])
            rec["relative_order_flipped_patient_pairs"] = int(_order_flip_pair_count(ref_ens, nat_ens))
            rec["total_patient_pairs"] = int(len(ref_ens) * (len(ref_ens) - 1) // 2)
            rec["component_a_raw_max_abs_diff"] = rec["arrays"].get("A0__raw_predictions", {}).get("max_abs_diff")
            rec["component_b_raw_max_abs_diff"] = rec["arrays"].get("B2__raw_predictions", {}).get("max_abs_diff")
            rec["component_c_raw_max_abs_diff"] = rec["arrays"].get("C7__raw_predictions", {}).get("max_abs_diff")
            rec["component_a_norm_max_abs_diff"] = rec["arrays"].get("A0__n07_scores", {}).get("max_abs_diff")
            rec["component_b_norm_max_abs_diff"] = rec["arrays"].get("B2__n07_scores", {}).get("max_abs_diff")
            rec["finite_ref"] = bool(np.isfinite(ref_ens).all()); rec["finite_native"] = bool(np.isfinite(nat_ens).all())
            threshold_ok = bool(ids_equal and rec["finite_ref"] and rec["finite_native"] and max_final <= K06_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE and (sp is None or sp >= K06_CROSS_TOLERANCE_SPEARMAN_MIN))
            rec["thresholds_pass"] = threshold_ok
            if not threshold_ok:
                all_fixture_thresholds = False; pair["failure_list"].append(f"{fname}: threshold fail max_final={max_final} spearman={sp}")
            max_final_overall = max(max_final_overall, max_final)
            if sp is not None:
                min_sp = sp if min_sp is None else min(min_sp, sp)
            pair["fixtures"][fname] = rec
        pair["max_final_prediction_abs_diff_observed"] = float(max_final_overall)
        pair["min_evaluable_spearman_observed"] = min_sp
        pair["all_fixture_thresholds_pass"] = bool(all_fixture_thresholds)
        pair["all_checks_passed"] = bool(tc["all_required_exact_contracts_pass"] and all_fixture_thresholds and pair["native_runtime_verification_status"] == "PASS")
        pair["status"] = "PASS" if pair["all_checks_passed"] else "FAIL"
        cross_env[name] = pair
        if pair["all_checks_passed"]:
            supported_profiles.append(str(spec["expected_runtime_profile_id"]))
    cross_report = {
        "schema_version": "k06-cross-environment-parity-v1", "milestone": "K06", "date": REPORT_DATE,
        "status": "PASS" if cross_env and all(v["status"] == "PASS" for v in cross_env.values()) else ("PARTIAL" if supported_profiles else "FAIL"),
        "release_identifier": K06_RELEASE_ID, "config_sha256": config_sha,
        "scientific_definition_sha256": K06_SCIENTIFIC_DEFINITION_SHA256,
        "reference_environment": {
            "name": ref_name, "python_version": ref_meta["environment"]["python_version"],
            "distribution_versions": ref_meta["environment"]["distribution_versions"],
            "imported_module_versions": ref_meta["environment"]["imported_module_versions"],
        },
        "thresholds": {"max_abs_final_prediction_diff": K06_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE, "within_cohort_spearman_min": K06_CROSS_TOLERANCE_SPEARMAN_MIN, "fixed_before_results": True},
        "environment_pairs": cross_env, "supported_runtime_profile_ids": sorted(supported_profiles),
        "all_checks_passed": bool(cross_env and all(v["status"] == "PASS" for v in cross_env.values())),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k06_cross_environment_parity.json").write_text(json.dumps(cross_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    # Native runtime compatibility report.
    profile_results: dict[str, Any] = {}
    for spec in env_specs:
        if spec["kind"] != "native_profile":
            continue
        name = spec["name"]
        local_meta = local_results[name]["meta"]
        rv = local_meta.get("runtime_verification") or {}
        fixture_nb = notebook_results.get(name, {})
        notebook_runtime_ids = sorted({str(r.get("result", {}).get("runtime_verification", {}).get("runtime_profile_id")) for r in fixture_nb.values() if r.get("result", {}).get("runtime_verification")})
        notebook_runtime_api = all(bool(r.get("result", {}).get("runtime_api_checks_passed")) for r in fixture_nb.values() if r.get("result", {}).get("status") == "PASS")
        pair = cross_env.get(name, {})
        raw_paths = rv.get("module_paths") or {}
        prefix = str(root) + os.sep
        sanitized_paths = {k: (str(v).replace(prefix, "./") if str(v).startswith(prefix) else str(v)) for k, v in raw_paths.items()}
        profile_results[name] = {
            "expected_runtime_profile_id": spec["expected_runtime_profile_id"],
            "verified_runtime_profile_id": rv.get("runtime_profile_id"),
            "runtime_profile_version": rv.get("runtime_profile_version"),
            "verification_status": rv.get("status"),
            "python_version": rv.get("python_version"),
            "distribution_versions": rv.get("distribution_versions"),
            "imported_module_versions": rv.get("imported_module_versions"),
            "module_paths": sanitized_paths,
            "xgboost_distribution_name": rv.get("xgboost_distribution_name"),
            "xgboost_distribution_version": rv.get("xgboost_distribution_version"),
            "required_api_checks_passed": (rv.get("backend_probe") or {}).get("all_required_api_checks_passed"),
            "cpu_execution_verified": (rv.get("backend_probe") or {}).get("cpu_execution_verified"),
            "api_checks": (rv.get("backend_probe") or {}).get("api_checks"),
            "notebook_runtime_profile_ids_observed": notebook_runtime_ids,
            "notebook_all_runtime_api_checks_passed": bool(notebook_runtime_api),
            "cross_runtime_parity_status": pair.get("status"),
            "local_notebook_same_runtime_parity_status": local_notebook_parity.get(name, {}).get("status"),
            "k06_compatible": bool(
                rv.get("status") == "PASS" and rv.get("runtime_profile_id") == spec["expected_runtime_profile_id"]
                and pair.get("status") == "PASS" and local_notebook_parity.get(name, {}).get("status") == "PASS"
                and notebook_runtime_ids == [spec["expected_runtime_profile_id"]] and notebook_runtime_api
            ),
        }
    native_report = {
        "schema_version": "k06-native-runtime-compatibility-v1", "milestone": "K06", "date": REPORT_DATE,
        "status": "PASS" if profile_results and all(v["k06_compatible"] for v in profile_results.values()) else ("PARTIAL" if any(v["k06_compatible"] for v in profile_results.values()) else "FAIL"),
        "release_identifier": K06_RELEASE_ID, "config_sha256": config_sha,
        "scientific_definition_sha256": K06_SCIENTIFIC_DEFINITION_SHA256,
        "runtime_profile_registry_path": "configs/kaggle_native_runtime_profile_registry.json",
        "accepted_runtime_profile_ids": [p["profile_id"] for p in json.loads((root / "configs/kaggle_native_runtime_profile_registry.json").read_text(encoding="utf-8"))["profiles"]],
        "supported_runtime_profile_ids": [spec["expected_runtime_profile_id"] for spec in env_specs if spec["kind"] == "native_profile" and profile_results.get(spec["name"], {}).get("k06_compatible")],
        "profile_results": profile_results,
        "required_native_api_checks_verified": [
            "Python 3.13.x", "numpy", "pandas", "scipy", "xgboost",
            "distribution metadata and imported module versions", "module paths recorded",
            "numpy.char", "numpy.linalg.svd/pinv", "scipy.linalg.cholesky",
            "scipy.optimize.minimize", "scipy.special.expit", "xgboost.DMatrix/train",
            "survival:cox CPU probe", "survival:aft CPU probe",
            "exactly one compatible XGBoost distribution", "device=cpu/tree_method=hist",
            "no optional research dependency imports", "Kaggle Install dependencies empty",
        ],
        "runtime_coverage_gap": None if profile_results and all(v["k06_compatible"] for v in profile_results.values()) else "one or more supported native profiles did not verify; see profile_results",
        "all_checks_passed": bool(profile_results and all(v["k06_compatible"] for v in profile_results.values())),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k06_native_runtime_compatibility.json").write_text(json.dumps(native_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    runtime_summary = {
        "schema_version": "k06-parity-runtime-summary-v1", "date": REPORT_DATE,
        "local_worker_walls": {name: local_results[name]["process"]["wall_seconds"] for name in local_results},
        "notebook_clean_process_walls": {env: {fx: notebook_results[env][fx]["result"].get("wall_seconds", notebook_results[env][fx]["process"]["wall_seconds"]) for fx in notebook_results[env]} for env in notebook_results},
        "notebook_clean_process_peak_rss_kib": {env: {fx: notebook_results[env][fx]["result"].get("peak_rss_kib") for fx in notebook_results[env]} for env in notebook_results},
        "local_worker_peak_rss_kib": {name: local_results[name]["meta"].get("peak_rss_kib") for name in local_results},
        "fixture_count": len(manifest["fixtures"]),
        "notebook_process_count": sum(len(v) for v in notebook_results.values()),
        "total_wall_seconds": float(time.perf_counter() - t0),
    }
    (parity_root / "runtime_summary.json").write_text(json.dumps(runtime_summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "local_notebook_parity_status": local_notebook_report["status"],
        "dynamic_cohort_status": dynamic_status,
        "cross_environment_status": cross_report["status"],
        "native_runtime_status": native_report["status"],
        "supported_profiles": native_report["supported_runtime_profile_ids"],
        "total_wall_seconds": runtime_summary["total_wall_seconds"],
    }, sort_keys=True), flush=True)
    return {
        "local_notebook_parity": local_notebook_report,
        "cross_environment": cross_report,
        "native_runtime": native_report,
        "runtime_summary": runtime_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    result = run_k06_parity(Path(args.repo_root), reuse_existing=bool(args.reuse_existing))
    status_ok = all(result[k]["status"] == "PASS" for k in ("local_notebook_parity", "cross_environment", "native_runtime"))
    return 0 if status_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
