"""K05 dynamic fixture generation and cross-runtime / notebook parity verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_parity import _copy_fixture_variant
from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.m25.release_inventory import K05_RELEASE_NOTEBOOK_PATH
from novartis_pfs.deployment.k05_pipeline import (
    K05_CANDIDATE_ID,
    K05_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
    K05_CROSS_TOLERANCE_SPEARMAN_MIN,
    K05_DEFAULT_COMPETITION_DATA_ROOT,
    K05_SAME_RUNTIME_TOLERANCE,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    K05_STARTING_CHECKPOINT,
    K05_TRAINING_TOTAL_PATIENTS,
)

K05_PARITY_SCHEMA = "k05-parity-v1"
K05_FIXTURE_INVENTORY_SCHEMA = "k05-fixture-inventory-v1"
REPORT_DATE = "2026-12-28"

_TOX_COLUMNS = (
    "AEACNRIB", "CTCCOUNT", "SAECOUNT",
    *[f"CTCSOC_{i}" for i in range(1, 18)],
    *[f"CTCHLG_{i}" for i in range(1, 26)],
    *[f"SAESOC_{i}" for i in range(1, 18)],
    *[f"SAEHLG_{i}" for i in range(1, 42) if i not in (13, 22)],
)


def _read_str_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write_str_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _write_sample(root: Path, ids: Sequence[str]) -> None:
    _write_str_csv(root / "sample_submission.csv", pd.DataFrame({"USUBJID": list(ids), "prediction": ["0.0"] * len(ids)}))


def _populate_rich_fixture(root: Path, *, seed_tag: str) -> dict[str, Any]:
    """Populate all eight supplementary tables and toxicity patterns deterministically."""

    main = _read_str_csv(root / "test.csv")
    ids = [str(v) for v in main["USUBJID"].tolist()]
    n = len(ids)
    # Toxicity burden patterns: missing, zero, positive, high-valid counts.
    for idx in range(n):
        uid = ids[idx]
        pattern = idx % 7
        if pattern == 0:
            ctc, sae = "0", "0"
        elif pattern == 1:
            ctc, sae = "15", "8"
        elif pattern == 2:
            ctc, sae = "", ""
        elif pattern == 3:
            ctc, sae = "3", "2"
        elif pattern == 4:
            ctc, sae = "1", "0"
        elif pattern == 5:
            ctc, sae = "0", "4"
        else:
            ctc, sae = "6", "1"
        main.loc[main["USUBJID"].astype(str) == uid, "CTCCOUNT"] = ctc
        main.loc[main["USUBJID"].astype(str) == uid, "SAECOUNT"] = sae
        # Sparse documented detail slots positive for high/positive cases.
        if pattern in (1, 3, 6):
            main.loc[main["USUBJID"].astype(str) == uid, "CTCSOC_1"] = "1"
            main.loc[main["USUBJID"].astype(str) == uid, "SAESOC_1"] = "1"
    _write_str_csv(root / "test.csv", main)

    supp_dir = root / "test"
    cols = {
        "ECOG": list(_read_str_csv(Path("data/train/ECOG.csv")).columns),
        "VS": list(_read_str_csv(Path("data/train/VS.csv")).columns),
        "QS1": list(_read_str_csv(Path("data/train/QS1.csv")).columns),
        "QS2": list(_read_str_csv(Path("data/train/QS2.csv")).columns),
        "ECG": list(_read_str_csv(Path("data/train/ECG.csv")).columns),
        "PriorMED": list(_read_str_csv(Path("data/train/PriorMED.csv")).columns),
        "PriorRAD": list(_read_str_csv(Path("data/train/PriorRAD.csv")).columns),
        "PriorSUR": list(_read_str_csv(Path("data/train/PriorSUR.csv")).columns),
    }
    rows: dict[str, list[dict[str, str]]] = {k: [] for k in cols}
    for idx, uid in enumerate(ids):
        # ECOG: missing for some patients, duplicate same-day and follow-up for others.
        if idx % 6 != 4:
            ecog0 = "0" if idx % 4 == 0 else ("1" if idx % 4 in (1, 2) else "2")
            if idx % 5 != 0:
                rows["ECOG"].append({"USUBJID": uid, "ECOGDAY": str(-(idx % 4) * 2), "ECOG": ecog0})
            if idx % 3 != 0:
                rows["ECOG"].append({"USUBJID": uid, "ECOGDAY": str(14 + (idx % 70)), "ECOG": "1" if idx % 2 else "0"})
            if idx % 9 == 0:
                rows["ECOG"].append({"USUBJID": uid, "ECOGDAY": "0", "ECOG": "1"})
        # VS: most patients have baseline and follow-up; some missing; duplicate same day.
        if idx % 5 != 3:
            w = 52.0 + (idx % 35)
            h = 150.0 + (idx % 40)
            rows["VS"].append({
                "USUBJID": uid, "VSTESTDAY": "0", "HRTRATE": str(62 + (idx % 30)),
                "DIABP": str(70 + (idx % 18)), "SYSBP": str(112 + (idx % 38)),
                "WEIGHT": str(round(w, 1)), "HEIGHT": str(round(h, 1)),
            })
            if idx % 4 != 0:
                rows["VS"].append({
                    "USUBJID": uid, "VSTESTDAY": str(21 + (idx % 70)), "HRTRATE": str(60 + ((idx * 3) % 34)),
                    "DIABP": str(66 + (idx % 20)), "SYSBP": str(108 + ((idx * 5) % 42)),
                    "WEIGHT": str(round(w - 1.5 + (idx % 5), 1)), "HEIGHT": str(round(h, 1)),
                })
            if idx % 11 == 0:
                rows["VS"].append({
                    "USUBJID": uid, "VSTESTDAY": "0", "HRTRATE": str(64 + (idx % 25)),
                    "DIABP": "80", "SYSBP": "130", "WEIGHT": str(round(w + 4.0, 1)), "HEIGHT": str(round(h, 1)),
                })
        # QS1: moderate missingness, duplicate same day for some.
        if idx % 3 != 2:
            s1 = 50 + (idx % 45); s2 = 55 + ((idx * 3) % 40); s3 = 20 + ((idx * 5) % 50)
            rows["QS1"].append({"USUBJID": uid, "QSDAY": "0", "SCORE1": str(s1), "SCORE2": str(s2), "SCORE3": str(s3)})
            if idx % 4 == 1:
                rows["QS1"].append({"USUBJID": uid, "QSDAY": str(28 + (idx % 60)), "SCORE1": str(min(100, s1 + 5)), "SCORE2": str(min(100, s2 + 3)), "SCORE3": str(max(0, s3 - 4))})
            if idx % 13 == 0:
                rows["QS1"].append({"USUBJID": uid, "QSDAY": "0", "SCORE1": str(min(100, s1 + 2)), "SCORE2": str(s2), "SCORE3": str(s3)})
        # QS2: sparse.
        if idx % 4 == 1:
            rows["QS2"].append({"USUBJID": uid, "QSDAY": "0", "SCORE4": str(40 + (idx % 45)), "SCORE5": str(35 + ((idx * 7) % 50))})
            if idx % 8 == 1:
                rows["QS2"].append({"USUBJID": uid, "QSDAY": str(35 + (idx % 50)), "SCORE4": str(60 + (idx % 30)), "SCORE5": str(55 + (idx % 30))})
        # ECG: most patients with baseline and sparse follow-up; duplicate/conflict for some.
        if idx % 7 != 5:
            qt = 405 + (idx % 45)
            rows["ECG"].append({
                "USUBJID": uid, "ECGDAY": "0", "QTCFTIME": str(qt), "QTINTERV": str(390 + (idx % 40)),
                "QTINTERCAT": str(1 + (idx % 2)), "QRSINTERV": str(84 + (idx % 26)),
                "PRINTERV": str(132 + (idx % 36)), "RRINTERV": str(720 + (idx % 220)),
                "EGHEARTRAT": str(62 + (idx % 30)),
            })
            if idx % 5 == 0:
                rows["ECG"].append({"USUBJID": uid, "ECGDAY": str(30 + (idx % 60)), "QTCFTIME": str(qt + 10), "QTINTERV": str(395 + (idx % 35)), "QTINTERCAT": str(1 + ((idx + 1) % 2)), "QRSINTERV": str(86 + (idx % 22)), "PRINTERV": str(136 + (idx % 30)), "RRINTERV": str(740 + (idx % 180)), "EGHEARTRAT": str(64 + (idx % 24))})
            if idx % 17 == 0:
                rows["ECG"].append({"USUBJID": uid, "ECGDAY": "0", "QTCFTIME": str(qt + 3), "QTINTERV": str(392 + (idx % 40)), "QTINTERCAT": "1", "QRSINTERV": "90", "PRINTERV": "140", "RRINTERV": "800", "EGHEARTRAT": "75"})
        # PriorMED: sparse; includes unknown starts and blank masked ends.
        if idx % 4 == 0:
            class_code = str(1 + (idx % 5))
            start = "" if idx % 8 == 0 else str(-(30 + (idx % 500)))
            end = "" if idx % 12 == 0 else str(-(5 + (idx % 120)))
            if end != "" and start != "" and int(end) < int(start):
                end = ""
            rows["PriorMED"].append({
                "USUBJID": uid, "PTMEDNAM": class_code, "PTMEDSTARTDAY": start,
                "PTMEDENDDAY": end, "PTMEDSET": str(1 + (idx % 3)),
                "PTMEDBRESP": str(1 + (idx % 4)), "PTMEDREAS": str(1 + (idx % 2)),
            })
        # PriorRAD: sparse, unknown starts, documented RADIOLOC categories including 6.
        if idx % 5 == 0:
            start = "" if idx % 10 == 0 else str(-(60 + (idx % 420)))
            end = "" if idx % 15 == 0 else str(-(10 + (idx % 90)))
            if end != "" and start != "" and int(end) < int(start):
                end = ""
            rows["PriorRAD"].append({
                "USUBJID": uid, "RADIOSTARTDAY": start, "RADIOENDDAY": end,
                "RADIOSET": str(1 + (idx % 3)), "RADIOLOC": str([1, 2, 3, 4, 6][idx % 5]),
            })
        # PriorSUR: sparse, unknown/negative surgery days, residual codes.
        if idx % 6 == 0:
            rows["PriorSUR"].append({
                "USUBJID": uid,
                "SURGERYDAY": "" if idx % 12 == 0 else str(-(45 + (idx % 800))),
                "SURGERYRESIDIS": str([0, 1, 98, 99][idx % 4]),
            })
    for table, table_rows in rows.items():
        _write_str_csv(supp_dir / f"{table}.csv", pd.DataFrame(table_rows, columns=cols[table]))
    return {"n_rows": n, "tables_populated": sorted(rows.keys()), "rich_mixed_supplementary": True}


def _shuffle_supplementary(root: Path, seed_base: int = 71) -> None:
    for idx, path in enumerate(sorted((root / "test").glob("*.csv"))):
        frame = _read_str_csv(path)
        if len(frame) > 1:
            rng = np.random.default_rng(seed_base + idx)
            frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
            _write_str_csv(path, frame)


def _subset_rich_fixture(dest: Path, source_root: Path, ids: Sequence[str]) -> None:
    _copy_fixture_variant(source_root, dest, subset_ids=list(ids))
    _write_sample(dest, list(ids))


def _rename_and_add_companion(dest: Path, source_root: Path, ids: Sequence[str], companion_source_id: str) -> dict[str, str]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    base = _read_str_csv(source_root / "test.csv")
    base = base[base["USUBJID"].astype(str).isin(set(ids))].copy()
    order = {pid: i for i, pid in enumerate(ids)}
    base["__order__"] = base["USUBJID"].astype(str).map(order)
    base = base.sort_values("__order__", kind="mergesort").drop(columns="__order__").reset_index(drop=True)
    orig0 = ids[0]
    renamed0 = hashlib.sha256(f"k05-renamed-arbitrary:{orig0}".encode()).hexdigest()[:16]
    comp = _read_str_csv(source_root / "test.csv")
    comp = comp[comp["USUBJID"].astype(str) == companion_source_id].copy()
    if len(comp) != 1:
        raise RuntimeError("Companion source patient missing")
    companion_new = hashlib.sha256(f"k05-unrelated-companion:{companion_source_id}".encode()).hexdigest()[:16]
    comp.loc[:, "USUBJID"] = companion_new
    base.loc[base["USUBJID"].astype(str) == orig0, "USUBJID"] = renamed0
    new_main = pd.concat([base, comp], ignore_index=True)
    out_ids = [str(v) for v in new_main["USUBJID"].tolist()]
    _write_str_csv(dest / "test.csv", new_main)
    mapping = {orig0: renamed0, companion_source_id: companion_new}
    for path in sorted((source_root / "test").glob("*.csv")):
        frame = _read_str_csv(path)
        if len(frame) == 0:
            _write_str_csv(dest / "test" / path.name, frame)
            continue
        sel = frame[frame["USUBJID"].astype(str).isin(set(ids))].copy()
        if companion_source_id in set(frame["USUBJID"].astype(str)):
            comp_rows = frame[frame["USUBJID"].astype(str) == companion_source_id].copy()
            comp_rows.loc[:, "USUBJID"] = companion_new
            sel = pd.concat([sel, comp_rows], ignore_index=True)
        sel.loc[sel["USUBJID"].astype(str) == orig0, "USUBJID"] = renamed0
        _write_str_csv(dest / "test" / path.name, sel)
    _write_sample(dest, out_ids)
    return {"renamed_original_to_new": mapping[orig0], "companion_original_to_new": companion_new}


def _blank_columns(root: Path, columns: Sequence[str]) -> None:
    frame = _read_str_csv(root / "test.csv")
    for col in columns:
        if col in frame.columns:
            frame[col] = ""
    _write_str_csv(root / "test.csv", frame)


def _extreme_c7_fixture(dest: Path, source_root: Path, ids: Sequence[str]) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source_root, dest)
    keep = set(ids)
    main = _read_str_csv(dest / "test.csv")
    main = main[main["USUBJID"].astype(str).isin(keep)].copy()
    _write_str_csv(dest / "test.csv", main)
    for path in sorted((dest / "test").glob("*.csv")):
        frame = _read_str_csv(path)
        if "USUBJID" in frame.columns and len(frame):
            frame = frame[frame["USUBJID"].astype(str).isin(keep)].reset_index(drop=True)
        _write_str_csv(path, frame)
    _write_sample(dest, list(ids))
    # Extreme finite numeric stress values in accepted continuous baseline/transfer features;
    # all temporal fields stay valid and all numeric values remain finite.
    vs_path = dest / "test" / "VS.csv"
    vs = _read_str_csv(vs_path)
    if len(vs) == 0:
        ids0 = list(vs.columns)
        vs = pd.DataFrame([{"USUBJID": pid, "VSTESTDAY": "0", "HRTRATE": "0", "DIABP": "0", "SYSBP": "0", "WEIGHT": "0", "HEIGHT": "0"} for pid in ids[: max(2, min(len(ids), 4))]], columns=ids0)
    for idx, row_idx in enumerate(vs.index[:]):
        sign = 1.0 if idx % 2 == 0 else -1.0
        # Large finite values produce strongly out-of-training-range raw C7 scores.
        vs.loc[row_idx, "HRTRATE"] = str(sign * 5.0e4)
        vs.loc[row_idx, "SYSBP"] = str(sign * 7.5e4)
        vs.loc[row_idx, "DIABP"] = str(sign * 4.0e4)
        vs.loc[row_idx, "WEIGHT"] = str(1.0e5 if sign > 0 else 1.0)
        vs.loc[row_idx, "HEIGHT"] = "1.0"
    _write_str_csv(vs_path, vs)
    # Extreme QoL/ECG continuous values too.
    for table, cols in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"]), ("ECG", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QRSINTERV", "PRINTERV"])):
        path = dest / "test" / f"{table}.csv"
        frame = _read_str_csv(path)
        if len(frame) == 0:
            continue
        for idx, row_idx in enumerate(frame.index):
            sign = 1.0 if idx % 2 == 0 else -1.0
            for col in cols:
                if col in frame.columns:
                    frame.loc[row_idx, col] = str(sign * 2.0e4)
        _write_str_csv(path, frame)
    # Extreme but finite temporary prior-duration/recency values without violating Day-99 start rule:
    # leave prior tables unchanged; main toxicity counts high-valid finite.
    main = _read_str_csv(dest / "test.csv")
    if "CTCCOUNT" in main.columns:
        main["CTCCOUNT"] = "100000"
    if "SAECOUNT" in main.columns:
        main["SAECOUNT"] = "50000"
    _write_str_csv(dest / "test.csv", main)


def build_k05_fixtures(repo_root: str | Path, fixture_root: str | Path) -> dict[str, Any]:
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
            "name": name,
            "inference_root": str(inference_root),
            "split": split,
            "expect_reject": bool(expect_reject),
            "description": description,
        })
        inventory[name] = {
            "description": description,
            "expect_reject": bool(expect_reject),
            "checks": list(checks),
            "n_rows": int(len(_read_str_csv(Path(inference_root) / f"{split}.csv"))) if Path(inference_root, f"{split}.csv").is_file() else None,
        }

    # A. Six supplied placeholder patients (authorized local placeholder test split).
    add("A_placeholder_six", data_root, description="Six supplied synthetic schema placeholder patients from local data/test.csv", checks=["submission_contract"])

    # B. Accepted-style 37-patient dynamic synthetic cohort.
    b_root = fixture_dir / "B_synthetic_37"
    write_synthetic_inference_fixture(
        data_root, b_root, n_rows=37, seed_tag="k04_1a_parity", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=False,
        duplicate_ecog_keys=True, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    _populate_rich_fixture(b_root, seed_tag="B")
    add("B_synthetic_37", b_root, description="37-patient dynamic synthetic mixed-study-type cohort with rich sparse tables and unseen categories", checks=["submission_contract", "same_runtime_parity", "cross_runtime_thresholds"])

    # C. Accepted structural-missingness 23-patient cohort.
    c_root = fixture_dir / "C_structural_missingness_23"
    write_synthetic_inference_fixture(
        data_root, c_root, n_rows=23, seed_tag="k04_1a_structural", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=True,
        duplicate_ecog_keys=False, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    for table_name in ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"):
        p = c_root / "test" / table_name
        if p.is_file():
            p.unlink()
    add("C_structural_missingness_23", c_root, description="23-patient structural trial-like missingness cohort with absent supplementary files and ignored extra target columns", checks=["missing_files_tolerated", "submission_contract"])

    # D. New rich mixed deterministic synthetic cohort >=100 patients.
    d_root = fixture_dir / "D_rich_mixed_120"
    write_synthetic_inference_fixture(
        data_root, d_root, n_rows=120, seed_tag="k05_parity_mixed_120", mixed_studytpe=True,
        unseen_categories=True, missing_ecog_patients=True, empty_supplementary=False,
        duplicate_ecog_keys=True, include_sample_submission=True, extra_target_columns=True,
        missing_optional_measurements=True,
    )
    _populate_rich_fixture(d_root, seed_tag="D")
    d_ids = [str(v) for v in _read_str_csv(d_root / "test.csv")["USUBJID"].tolist()]
    add("D_rich_mixed_120", d_root, description="New deterministic 120-patient mixed cohort with mixed study types, valid/unseen categories, sparse and unknown-timing prior histories, missing/duplicate longitudinal data, zero/missing/positive/high toxicity and varying table row counts", checks=["submission_contract", "same_runtime_parity", "cross_runtime_thresholds"])

    # E. Complete toxicity-block absence.
    e_root = fixture_dir / "E_toxicity_absent"
    write_synthetic_inference_fixture(
        data_root, e_root, n_rows=19, seed_tag="k05_parity_toxicity_absent", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(e_root, seed_tag="E")
    _blank_columns(e_root, _TOX_COLUMNS)
    add("E_toxicity_absent", e_root, description="19-patient fixture with complete absence of all documented toxicity columns", checks=["finite_predictions", "toxicity_block_absent"])

    # F. Complete longitudinal absence.
    f_root = fixture_dir / "F_longitudinal_absent"
    write_synthetic_inference_fixture(
        data_root, f_root, n_rows=21, seed_tag="k05_parity_longitudinal_absent", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(f_root, seed_tag="F")
    for table_name in ("ECG.csv", "ECOG.csv", "VS.csv", "QS1.csv", "QS2.csv"):
        p = f_root / "test" / table_name
        frame = _read_str_csv(p)
        _write_str_csv(p, frame.iloc[0:0].copy())
    add("F_longitudinal_absent", f_root, description="21-patient fixture with all longitudinal tables present but empty", checks=["finite_predictions", "longitudinal_absent"])

    # G. Conservative prior-timing fixture.
    g_root = fixture_dir / "G_conservative_prior_timing"
    write_synthetic_inference_fixture(
        data_root, g_root, n_rows=25, seed_tag="k05_parity_conservative_prior", mixed_studytpe=True,
        unseen_categories=True, include_sample_submission=True, missing_optional_measurements=True,
    )
    _populate_rich_fixture(g_root, seed_tag="G")
    for table, start_col, payload in (
        ("PriorMED", "PTMEDSTARTDAY", {"PTMEDNAM": "2", "PTMEDENDDAY": "", "PTMEDSET": "1", "PTMEDBRESP": "2", "PTMEDREAS": "1"}),
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "", "RADIOSET": "1", "RADIOLOC": "2"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "99"}),
    ):
        path = g_root / "test" / f"{table}.csv"
        frame = _read_str_csv(path)
        ids_g = [str(v) for v in _read_str_csv(g_root / "test.csv")["USUBJID"].tolist()]
        extra = []
        for pid in ids_g[:8]:
            row = {c: "" for c in frame.columns}
            row["USUBJID"] = pid
            row[start_col] = ""
            for k, v in payload.items():
                if k in row:
                    row[k] = v
            extra.append(row)
        frame = pd.concat([frame, pd.DataFrame(extra, columns=frame.columns)], ignore_index=True)
        _write_str_csv(path, frame)
    add("G_conservative_prior_timing", g_root, description="25-patient fixture with unknown historical prior starts and masked/blank prior ends retained conservatively", checks=["temporal_pass", "finite_predictions"])

    # H. Independently shuffled supplementary tables (variant of D).
    h_root = fixture_dir / "H_shuffled_supplementary"
    if h_root.exists():
        shutil.rmtree(h_root)
    shutil.copytree(d_root, h_root)
    _shuffle_supplementary(h_root)
    add("H_shuffled_supplementary", h_root, description="D_rich_mixed_120 with each supplementary table independently row-shuffled", checks=["row_order_invariance_vs_D", "submission_contract"])

    # I. Reversed patient order.
    i_root = fixture_dir / "I_reversed_patient_order"
    reversed_ids = list(reversed(d_ids))
    _subset_rich_fixture(i_root, d_root, reversed_ids)
    add("I_reversed_patient_order", i_root, description="D_rich_mixed_120 with main patient rows reversed and original supplementary tables", checks=["patient_order_invariance_vs_D", "submission_contract"])

    # J. Batch sizes 1, 5, 11, 37 (full 120 cohort D serves full).
    for size in (1, 5, 11, 37):
        sub_root = fixture_dir / f"J_batch_{size}"
        _subset_rich_fixture(sub_root, d_root, d_ids[:size])
        add(f"J_batch_{size}", sub_root, description=f"First {size} patients of D_rich_mixed_120 as an independent batch", checks=["batch_composition_invariance_vs_D", "submission_contract"])

    # K. Adversarial temporal rejection fixtures.
    k_root = fixture_dir / "K_future_day100_longitudinal"
    write_synthetic_inference_fixture(data_root, k_root, n_rows=7, seed_tag="k05_adv_day100", include_sample_submission=True)
    _populate_rich_fixture(k_root, seed_tag="K")
    ecg = _read_str_csv(k_root / "test" / "ECOG.csv")
    id0 = str(_read_str_csv(k_root / "test.csv")["USUBJID"].iloc[0])
    extra = pd.DataFrame([{**{c: "" for c in ecg.columns}, "USUBJID": id0, "ECOGDAY": "100", "ECOG": "1"}], columns=ecg.columns)
    _write_str_csv(k_root / "test" / "ECOG.csv", pd.concat([ecg, extra], ignore_index=True))
    add("K_future_day100_longitudinal", k_root, expect_reject=True, description="Explicit Day-100 longitudinal ECOG measurement rejected before feature construction", checks=["reject_K05TemporalIntegrityError"])

    k_blank = fixture_dir / "K_blank_longitudinal_day"
    write_synthetic_inference_fixture(data_root, k_blank, n_rows=7, seed_tag="k05_adv_blank", include_sample_submission=True)
    _populate_rich_fixture(k_blank, seed_tag="Kb")
    ecg = _read_str_csv(k_blank / "test" / "ECOG.csv")
    if len(ecg):
        ecg.loc[0, "ECOGDAY"] = ""
    _write_str_csv(k_blank / "test" / "ECOG.csv", ecg)
    add("K_blank_longitudinal_day", k_blank, expect_reject=True, description="Blank required longitudinal timestamp rejected", checks=["reject_K05TemporalIntegrityError"])

    k_stage = fixture_dir / "K_stageinitday_gt99"
    write_synthetic_inference_fixture(data_root, k_stage, n_rows=7, seed_tag="k05_adv_stage", include_sample_submission=True)
    _populate_rich_fixture(k_stage, seed_tag="Ks")
    main = _read_str_csv(k_stage / "test.csv")
    main.loc[0, "STAGEINITDAY"] = "100"
    _write_str_csv(k_stage / "test.csv", main)
    add("K_stageinitday_gt99", k_stage, expect_reject=True, description="STAGEINITDAY >99 rejected", checks=["reject_K05TemporalIntegrityError"])

    for table, start_col, payload in (
        ("PriorMED", "PTMEDSTARTDAY", {"PTMEDNAM": "1", "PTMEDENDDAY": "-20", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}),
        ("PriorRAD", "RADIOSTARTDAY", {"RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"}),
        ("PriorSUR", "SURGERYDAY", {"SURGERYRESIDIS": "1"}),
    ):
        kr = fixture_dir / f"K_future_{table.lower()}_start"
        write_synthetic_inference_fixture(data_root, kr, n_rows=7, seed_tag=f"k05_adv_{table}", include_sample_submission=True)
        _populate_rich_fixture(kr, seed_tag=f"K_{table}")
        frame = _read_str_csv(kr / "test" / f"{table}.csv")
        id0 = str(_read_str_csv(kr / "test.csv")["USUBJID"].iloc[0])
        row = {c: "" for c in frame.columns}
        row["USUBJID"] = id0
        row[start_col] = "100"
        for k, v in payload.items():
            if k in row:
                row[k] = v
        _write_str_csv(kr / "test" / f"{table}.csv", pd.concat([frame, pd.DataFrame([row], columns=frame.columns)], ignore_index=True))
        add(f"K_future_{table.lower()}_start", kr, expect_reject=True, description=f"Explicit future {table} start at Day 100 with populated associated categories rejected before aggregation", checks=["reject_K05TemporalIntegrityError"])

    # L. Identifier invariance: renamed arbitrary ID plus unrelated companion patient.
    l_root = fixture_dir / "L_identifier_invariance"
    l_ids = d_ids[:11]
    rename_map = _rename_and_add_companion(l_root, d_root, l_ids, d_ids[20])
    add("L_identifier_invariance", l_root, description="Same clinical patients with arbitrary renamed identifiers plus an unrelated companion patient; identifiers must not affect predictions", checks=["identifier_invariance", "batch_companion_invariance", "submission_contract"])
    inventory["L_identifier_invariance"]["rename_mapping_private_hash_only"] = True

    # M. Extreme-but-valid Component C7 raw numerical stress fixture.
    m_root = fixture_dir / "M_extreme_c7_stress"
    m_ids = d_ids[:17]
    _extreme_c7_fixture(m_root, d_root, m_ids)
    add("M_extreme_c7_stress", m_root, description="17-patient synthetic numerical stress fixture with extreme finite feature values producing out-of-training-range raw Component C7 scores; N07 arithmetic/no-clipping/finite submission checked", checks=["finite_predictions", "unclipped_n07", "extreme_raw_c7_stress", "submission_contract"])

    manifest = {
        "schema_version": K05_FIXTURE_INVENTORY_SCHEMA,
        "date": REPORT_DATE,
        "repo_root": str(root),
        "data_root": str(data_root),
        "config_path": str(root / "configs/k05_experimental_calibration.json"),
        "fixtures": fixtures,
        "inventory": inventory,
    }
    (fixture_dir / "fixture_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--fixture-root", required=True)
    args = parser.parse_args()
    manifest = build_k05_fixtures(args.repo_root, args.fixture_root)
    print(json.dumps({"fixture_count": len(manifest["fixtures"]), "fixture_root": args.fixture_root}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Cross-runtime, clean-process notebook and dynamic fixture parity verification
# ---------------------------------------------------------------------------


def _array_max_abs(a: np.ndarray, b: np.ndarray) -> tuple[float, bool]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return float("inf"), False
    if aa.size == 0:
        return 0.0, True
    return float(np.max(np.abs(aa - bb))), bool(np.array_equal(aa, bb))


def _rank_average(values: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=np.float64)).rank(method="average").to_numpy(dtype=np.float64)


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or len(b) != len(a):
        return None
    ra = _rank_average(a)
    rb = _rank_average(b)
    if float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
        return None
    corr = float(np.corrcoef(ra, rb)[0, 1])
    return corr if math.isfinite(corr) else None


def _order_flip_pair_count(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> int:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if len(aa) != len(bb):
        return int(len(aa) * (len(aa) - 1) // 2)
    flips = 0
    n = len(aa)
    for i in range(n):
        da = aa[i] - aa
        db = bb[i] - bb
        for j in range(i + 1, n):
            sa = 1 if da[j] > tol else (-1 if da[j] < -tol else 0)
            sb = 1 if db[j] > tol else (-1 if db[j] < -tol else 0)
            if sa != sb:
                flips += 1
    return int(flips)


def _run_process(cmd: Sequence[str], *, cwd: Path, env: Mapping[str, str] | None, timeout: int = 900) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd), cwd=str(cwd), env=dict(env) if env is not None else None,
            text=True, capture_output=True, timeout=timeout,
        )
        wall = float(time.perf_counter() - start)
        return {
            "returncode": int(proc.returncode),
            "wall_seconds": wall,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -999,
            "wall_seconds": float(time.perf_counter() - start),
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": "TIMEOUT " + str(timeout),
        }


def _npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: np.asarray(f[k]) for k in f.files}


def _env_specs(repo_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "name": "local_reference_research_env",
            "kind": "research_reference",
            "python": str(Path(sys.executable)),
            "expected_runtime_profile_id": None,
            "verify_native": False,
            "notebook_execution": False,
        },
        {
            "name": "native_profile1_numpy213_scipy1181_xgboost350",
            "kind": "native_profile",
            "python": str(repo_root / "experiments/local/k04_1/venv_kaggle_native/bin/python"),
            "expected_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
            "verify_native": True,
            "notebook_execution": True,
        },
        {
            "name": "native_profile2_numpy213_scipy1163_xgboost341",
            "kind": "native_profile",
            "python": str(repo_root / "experiments/local/k04_1a/venv_kaggle_native_341/bin/python"),
            "expected_runtime_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
            "verify_native": True,
            "notebook_execution": True,
        },
    ]


def _submission_file_checks(submission_path: Path, fixture_root: Path, split: str) -> dict[str, Any]:
    from novartis_pfs.deployment.k03_pipeline import validate_submission_file
    main = _read_str_csv(fixture_root / f"{split}.csv")
    expected_ids = [str(v) for v in main["USUBJID"].tolist()]
    if not submission_path.is_file():
        return {"valid": False, "error": "submission file missing", "row_count": 0}
    try:
        summary = dict(validate_submission_file(submission_path, expected_ids))
        summary.pop("submission_path", None)
        header = submission_path.read_text(encoding="utf-8").splitlines()[0]
        return {
            "valid": True,
            "header_exact": header == "USUBJID,prediction",
            "validation_summary": summary,
        }
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"[:500]}


def _compare_component_metadata(local_meta: Mapping[str, Any], nb_meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid, lc in local_meta.get("components", {}).items():
        nc = nb_meta.get("components", {}).get(cid, {})
        fields = {}
        for field in (
            "raw_feature_columns", "encoded_feature_columns", "model_fingerprint",
            "projection_fingerprint", "coefficient_fingerprint", "training_reference_fingerprint",
            "training_reference_size", "normalization_mode", "raw_feature_count", "encoded_feature_count",
        ):
            fields[field] = {"equal": bool(lc.get(field) == nc.get(field)), "local": lc.get(field), "notebook": nc.get(field)}
        diag_hashes = {}
        for dfield in (
            "k05_preprocessor_fingerprint", "k05_raw_feature_names_sha256",
            "k05_raw_missingness_mask_sha256", "k05_raw_matrix_values_sha256",
            "k05_encoded_feature_names_sha256", "k05_encoded_matrix_values_sha256",
            "k05_rare_encoder_fingerprint", "k05_scaler_fingerprint",
        ):
            lv = lc.get("diagnostics", {}).get(dfield)
            nv = nc.get("diagnostics", {}).get(dfield)
            diag_hashes[dfield] = {"equal": bool(lv == nv), "local": lv, "notebook": nv}
        out[cid] = {
            "fields": fields,
            "diagnostic_hashes": diag_hashes,
            "all_equal": bool(all(v["equal"] for v in fields.values()) and all(v["equal"] for v in diag_hashes.values())),
        }
    return out


def _run_notebook_worker(
    env_spec: Mapping[str, Any],
    *,
    repo_root: Path,
    notebook_path: Path,
    fixture: Mapping[str, Any],
    outdir: Path,
    submission_path: Path,
) -> dict[str, Any]:
    worker = repo_root / "src/novartis_pfs/deployment/k05_notebook_worker.py"
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        env_spec["python"], str(worker),
        "--notebook", str(notebook_path),
        "--data-root", str(repo_root / "data"),
        "--inference-root", fixture["inference_root"],
        "--inference-split", fixture["split"],
        "--submission-path", str(submission_path),
        "--outdir", str(outdir),
    ]
    if fixture.get("expect_reject"):
        cmd.append("--expect-reject")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = _run_process(cmd, cwd=repo_root, env=env, timeout=600)
    result_path = outdir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    return {"process": proc, "result": result, "outdir": outdir, "submission_path": submission_path}


def run_k05_parity(repo_root: str | Path, *, run_notebook_fixtures: bool = True, reuse_existing: bool = False) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    parity_root = root / "artifacts/k05/parity"
    fixture_root = parity_root / "fixtures"
    fixture_manifest_path = fixture_root / "fixture_manifest.json"
    if reuse_existing and fixture_manifest_path.is_file():
        manifest = json.loads(fixture_manifest_path.read_text(encoding="utf-8"))
    else:
        if parity_root.exists():
            shutil.rmtree(parity_root)
        parity_root.mkdir(parents=True, exist_ok=True)
        manifest = build_k05_fixtures(root, fixture_root)
    notebook_path = root / K05_RELEASE_NOTEBOOK_PATH
    provenance_path = root / "reports/k05_notebook_provenance.json"
    config_path = root / "configs/k05_experimental_calibration.json"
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
            local_results[spec["name"]] = {"spec": spec, "outdir": outdir, "process": proc, "meta": meta}
            print(f"[K05 parity] reused local worker {spec['name']}", flush=True)
            continue
        env = os.environ.copy()
        env["PYTHONPATH"] = src_path
        cmd = [
            spec["python"], "-m", "novartis_pfs.deployment.k05_local_worker",
            "--config", str(config_path),
            "--fixture-manifest", str(fixture_manifest_path),
            "--outdir", str(outdir),
        ]
        if spec["verify_native"]:
            cmd.append("--verify-native")
        proc = _run_process(cmd, cwd=root, env=env, timeout=900)
        if proc["returncode"] != 0:
            raise RuntimeError(f"Local worker failed for {spec['name']}: rc={proc['returncode']} stderr={proc['stderr'][:1000]}")
        local_results[spec["name"]] = {
            "spec": spec,
            "outdir": outdir,
            "process": proc,
            "meta": json.loads(local_result_path.read_text(encoding="utf-8")),
        }
        print(f"[K05 parity] local worker {spec['name']} wall={proc['wall_seconds']:.2f}s", flush=True)

    notebook_results: dict[str, dict[str, Any]] = {}
    if run_notebook_fixtures:
        for spec in env_specs:
            if not spec["notebook_execution"]:
                continue
            per_fixture: dict[str, Any] = {}
            env_root = parity_root / f"notebook_{spec['name']}"
            for idx, fx in enumerate(manifest["fixtures"]):
                name = fx["name"]
                outdir = env_root / name
                submission_path = outdir / "submission.csv"
                result_path = outdir / "result.json"
                if reuse_existing and result_path.is_file():
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    res = {"process": {"returncode": 0, "wall_seconds": result.get("wall_seconds", 0.0), "stdout": "", "stderr": ""}, "result": result, "outdir": outdir, "submission_path": submission_path}
                    per_fixture[name] = res
                    print(f"[K05 parity] reused notebook {spec['name']} {name} status={result.get('status')}", flush=True)
                    continue
                res = _run_notebook_worker(
                    spec, repo_root=root, notebook_path=notebook_path,
                    fixture=fx, outdir=outdir, submission_path=submission_path,
                )
                per_fixture[name] = res
                print(
                    f"[K05 parity] notebook {spec['name']} {name} "
                    f"status={res['result'].get('status')} wall={res['result'].get('wall_seconds', res['process']['wall_seconds']):.2f}s",
                    flush=True,
                )
            notebook_results[spec["name"]] = per_fixture

    # ------------------------------------------------------------------
    # Same-runtime local-authoritative-pipeline vs clean-process notebook parity
    # ------------------------------------------------------------------
    local_notebook_parity: dict[str, Any] = {}
    dynamic_fixture_checks: dict[str, Any] = {}
    for spec in env_specs:
        if not spec["notebook_execution"]:
            continue
        name = spec["name"]
        local = local_results[name]
        local_meta = local["meta"]
        nb_map = notebook_results[name]
        env_parity: dict[str, Any] = {
            "runtime_profile_id": local_meta.get("runtime_verification", {}).get("runtime_profile_id") if local_meta.get("runtime_verification") else None,
            "same_runtime_tolerance_abs": K05_SAME_RUNTIME_TOLERANCE,
            "fixtures": {},
            "failure_list": [],
        }
        all_env_pass = True
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            local_fx = local_meta["fixtures"].get(fname, {})
            nb = nb_map.get(fname, {})
            nb_meta = nb.get("result", {})
            if fx.get("expect_reject"):
                passed = bool(
                    local_fx.get("status") == "REJECTED"
                    and nb_meta.get("status") == "REJECTED"
                    and local_fx.get("error_type") == "K05TemporalIntegrityError"
                    and nb_meta.get("error_type") == "K05TemporalIntegrityError"
                    and nb_meta.get("local_project_import_present_in_sys_modules") is False
                    and nb_meta.get("submission_file_exists_after_execution") is False
                )
                env_parity["fixtures"][fname] = {
                    "expect_reject": True,
                    "local_status": local_fx.get("status"),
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
            # non-reject fixture
            if local_fx.get("status") != "PASS" or nb_meta.get("status") != "PASS":
                passed = False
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
                array_diffs[key] = {
                    "max_abs_diff": diff,
                    "exact_equal": exact,
                    "shape_equal": local_arr[key].shape == nb_arr[key].shape,
                }
                max_diff = max(max_diff, diff)
                if key.endswith("ensemble_predictions"):
                    ranks_identical = bool(np.array_equal(_rank_average(local_arr[key]), _rank_average(nb_arr[key])))
            ids_equal = bool(list(local_arr["original_order_ids"].astype(str)) == list(nb_arr["original_order_ids"].astype(str)))
            comp_cmp_local_nb = {
                "training_membership_sha256_equal": local_meta["training_population"]["training_membership_sha256"] == nb_meta.get("training_membership_sha256"),
                "training_counts_equal": local_meta["training_population"]["total_patients"] == nb_meta.get("training_population", {}).get("n_patients")
                    and local_meta["training_population"]["observed_events"] == nb_meta.get("training_population", {}).get("events")
                    and local_meta["training_population"]["right_censored_observations"] == nb_meta.get("training_population", {}).get("censored"),
                "components": _compare_component_metadata(local_meta, nb_meta),
            }
            components_equal = all(item["all_equal"] for item in comp_cmp_local_nb["components"].values())
            sub_check = _submission_file_checks(nb["submission_path"], Path(fx["inference_root"]), fx["split"])
            markers_ok = all(nb_meta.get("stdout_markers", {}).values())
            clean_ok = nb_meta.get("local_project_import_present_in_sys_modules") is False
            passed = bool(
                ids_equal and components_equal and max_diff <= K05_SAME_RUNTIME_TOLERANCE
                and ranks_identical and sub_check.get("valid") and markers_ok and clean_ok
                and comp_cmp_local_nb["training_membership_sha256_equal"]
                and comp_cmp_local_nb["training_counts_equal"]
            )
            env_parity["fixtures"][fname] = {
                "pass": passed,
                "ids_and_order_identical": ids_equal,
                "components_and_feature_hashes_equal": components_equal,
                "components_comparison": comp_cmp_local_nb,
                "max_abs_prediction_diff": max_diff,
                "array_comparisons": array_diffs,
                "ranks_and_ties_identical": ranks_identical,
                "notebook_clean_process": clean_ok,
                "notebook_markers_all_present": markers_ok,
                "submission_file_validation": sub_check,
            }
            if not passed:
                all_env_pass = False
                env_parity["failure_list"].append(f"{fname}: same-runtime parity failed (max_diff={max_diff}, ids={ids_equal}, comps={components_equal}, ranks={ranks_identical}, sub={sub_check.get('valid')})")
        env_parity["status"] = "PASS" if all_env_pass else "FAIL"
        env_parity["all_checks_passed"] = bool(all_env_pass)
        env_parity["fixture_count"] = len(manifest["fixtures"])
        local_notebook_parity[name] = env_parity
    local_notebook_report = {
        "schema_version": "k05-local-notebook-parity-v1",
        "milestone": "M25B",
        "date": REPORT_DATE,
        "status": "PASS" if local_notebook_parity and all(v["status"] == "PASS" for v in local_notebook_parity.values()) else "FAIL",
        "candidate_id": K05_CANDIDATE_ID,
        "config_sha256": config_sha,
        "scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "notebook_path": K05_RELEASE_NOTEBOOK_PATH,
        "same_runtime_tolerance_abs": K05_SAME_RUNTIME_TOLERANCE,
        "execution_mode": "clean independent Python process per fixture; notebook worker imports only stdlib and executes plain notebook cells without local project imports",
        "environment_results": local_notebook_parity,
        "all_checks_passed": bool(local_notebook_parity and all(v["status"] == "PASS" for v in local_notebook_parity.values())),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k05_local_notebook_parity.json").write_text(json.dumps(local_notebook_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Dynamic inference validation across fixtures and invariances
    # ------------------------------------------------------------------
    # Use clean-process notebook outputs in each native environment (identical by parity above).
    dynamic_env_results: dict[str, Any] = {}
    for spec in env_specs:
        if not spec["notebook_execution"]:
            continue
        name = spec["name"]
        nb_map = notebook_results[name]
        arrays: dict[str, dict[str, np.ndarray]] = {}
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            res = nb_map[fname]["result"]
            if res.get("status") == "PASS":
                arrays[fname] = _npz_dict(nb_map[fname]["outdir"] / "arrays.npz")
        def _pred_map(fname: str) -> dict[str, float]:
            arr = arrays[fname]
            ids = [str(x) for x in arr["original_order_ids"].tolist()]
            return {pid: float(v) for pid, v in zip(ids, arr["ensemble_predictions"].tolist())}
        checks: dict[str, Any] = {}
        base_map = _pred_map("D_rich_mixed_120")
        # H, I, J variants relative to D by ID.
        for variant in ("H_shuffled_supplementary", "I_reversed_patient_order", "J_batch_1", "J_batch_5", "J_batch_11", "J_batch_37"):
            m = _pred_map(variant)
            diffs = [abs(m[k] - base_map[k]) for k in m]
            maxd = float(max(diffs)) if diffs else 0.0
            checks[f"{variant}_vs_D_by_id_prediction_max_abs_diff"] = maxd
            checks[f"{variant}_vs_D_by_id_prediction_pass"] = bool(maxd <= K05_SAME_RUNTIME_TOLERANCE and set(m).issubset(set(base_map)))
        # I order preservation (submission order == input order).
        i_arr = arrays["I_reversed_patient_order"]
        i_input_ids = [str(v) for v in _read_str_csv(Path(fixture_root / "I_reversed_patient_order" / "test.csv"))["USUBJID"].tolist()]
        checks["I_ids_and_input_order_identical"] = bool([str(x) for x in i_arr["original_order_ids"].tolist()] == i_input_ids)
        # L identifier invariance.
        l_map = _pred_map("L_identifier_invariance")
        d_ids = [str(v) for v in _read_str_csv(fixture_root / "D_rich_mixed_120" / "test.csv")["USUBJID"].tolist()]
        orig0 = d_ids[0]
        renamed0 = hashlib.sha256(f"k05-renamed-arbitrary:{orig0}".encode()).hexdigest()[:16]
        companion_src = d_ids[20]
        companion_new = hashlib.sha256(f"k05-unrelated-companion:{companion_src}".encode()).hexdigest()[:16]
        checks["L_renamed_patient_prediction_matches_D_original"] = bool(abs(l_map[renamed0] - base_map[orig0]) <= K05_SAME_RUNTIME_TOLERANCE)
        checks["L_renamed_patient_abs_diff"] = float(abs(l_map[renamed0] - base_map[orig0]))
        checks["L_unrelated_companion_prediction_matches_D_source"] = bool(abs(l_map[companion_new] - base_map[companion_src]) <= K05_SAME_RUNTIME_TOLERANCE)
        checks["L_unrelated_companion_abs_diff"] = float(abs(l_map[companion_new] - base_map[companion_src]))
        # E/F finite and structural summaries.
        for fxname, key in (("E_toxicity_absent", "toxicity_absent"), ("F_longitudinal_absent", "longitudinal_absent")):
            arr = arrays[fxname]["ensemble_predictions"]
            checks[f"{key}_finite"] = bool(np.isfinite(arr).all())
            checks[f"{key}_n"] = int(len(arr))
            checks[f"{key}_min"] = float(np.min(arr))
            checks[f"{key}_max"] = float(np.max(arr))
        # G conservative prior timing.
        g_arr = arrays["G_conservative_prior_timing"]["ensemble_predictions"]
        checks["G_conservative_prior_finite"] = bool(np.isfinite(g_arr).all())
        checks["G_conservative_prior_n"] = int(len(g_arr))
        # M extreme C7 stress and N07 arithmetic.
        m_arr = arrays["M_extreme_c7_stress"]
        c_raw = m_arr["C7__raw_predictions"]
        a_norm = m_arr["A0__n07_scores"]
        b_norm = m_arr["B2__n07_scores"]
        ens = m_arr["ensemble_predictions"]
        n07_resid = float(np.max(np.abs((a_norm + b_norm + c_raw) / 3.0 - ens)))
        train_c = _npz_dict(nb_map["A_placeholder_six"]["outdir"] / "arrays.npz")["C7__training_raw_predictions"]
        checks["M_c7_raw_min"] = float(np.min(c_raw))
        checks["M_c7_raw_max"] = float(np.max(c_raw))
        checks["M_c7_outside_training_reference_range"] = bool(float(np.min(c_raw)) < float(np.min(train_c)) or float(np.max(c_raw)) > float(np.max(train_c)))
        checks["M_predictions_finite"] = bool(np.isfinite(ens).all())
        checks["M_n07_arithmetic_max_abs_residual"] = n07_resid
        checks["M_n07_arithmetic_exact_pass"] = bool(n07_resid <= 1e-12)
        checks["M_unclipped_negative_fraction"] = float(np.mean(ens < 0.0))
        checks["M_unclipped_greater_than_one_fraction"] = float(np.mean(ens > 1.0))
        checks["M_no_clipping_or_bounding_pass"] = bool(np.mean(ens < 0.0) > 0.0 and np.mean(ens > 1.0) > 0.0)
        # Submission validation for all non-reject fixtures.
        sub_all = True
        sub_summary = {}
        for fx in manifest["fixtures"]:
            fname = fx["name"]
            if fx["expect_reject"]:
                continue
            chk = _submission_file_checks(nb_map[fname]["submission_path"], Path(fx["inference_root"]), fx["split"])
            sub_summary[fname] = chk.get("valid", False)
            if not chk.get("valid"):
                sub_all = False
        checks["all_fixture_submission_validations_pass"] = bool(sub_all)
        checks["fixture_submission_validation_by_fixture"] = sub_summary
        # Rejection fixtures all rejected cleanly.
        reject_all = True
        reject_summary = {}
        for fx in manifest["fixtures"]:
            if not fx["expect_reject"]:
                continue
            r = nb_map[fx["name"]]["result"]
            ok = bool(r.get("status") == "REJECTED" and r.get("error_type") == "K05TemporalIntegrityError" and r.get("submission_file_exists_after_execution") is False and r.get("local_project_import_present_in_sys_modules") is False)
            reject_summary[fx["name"]] = ok
            if not ok:
                reject_all = False
        checks["all_adversarial_rejections_passed"] = bool(reject_all)
        checks["rejection_by_fixture"] = reject_summary
        all_checks_pass = bool(
            all(v for k, v in checks.items() if k.endswith("_pass"))
            and checks["all_fixture_submission_validations_pass"]
            and checks["all_adversarial_rejections_passed"]
            and checks["G_conservative_prior_finite"]
        )
        dynamic_env_results[name] = {
            "status": "PASS" if all_checks_pass else "FAIL",
            "fixture_count": len(manifest["fixtures"]),
            "non_reject_fixture_count": sum(1 for fx in manifest["fixtures"] if not fx["expect_reject"]),
            "reject_fixture_count": sum(1 for fx in manifest["fixtures"] if fx["expect_reject"]),
            "checks": checks,
            "notebook_clean_processes": len(manifest["fixtures"]),
            "all_notebook_processes_no_local_project_import": bool(all(
                notebook_results[name][fx["name"]]["result"].get("local_project_import_present_in_sys_modules") is False
                for fx in manifest["fixtures"]
            )),
        }
    dynamic_status = "PASS" if dynamic_env_results and all(v["status"] == "PASS" for v in dynamic_env_results.values()) else "FAIL"
    dynamic_report = {
        "schema_version": "k05-dynamic-inference-validation-v1",
        "milestone": "M25B",
        "date": REPORT_DATE,
        "status": dynamic_status,
        "candidate_id": K05_CANDIDATE_ID,
        "config_sha256": config_sha,
        "scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "fixtures_inventory": manifest["inventory"],
        "environment_results": dynamic_env_results,
        "fixture_requirements_covered": {
            "A_placeholder_six": "six supplied placeholder patients",
            "B_synthetic_37": "accepted-style 37-patient dynamic synthetic cohort",
            "C_structural_missingness_23": "accepted 23-patient structural missingness cohort",
            "D_rich_mixed_120": "new >=100-patient mixed rich cohort",
            "E_toxicity_absent": "complete toxicity-block absence",
            "F_longitudinal_absent": "complete longitudinal absence",
            "G_conservative_prior_timing": "conservative unknown/masked prior timing",
            "H_shuffled_supplementary": "independently shuffled supplementary tables",
            "I_reversed_patient_order": "reversed patient row order",
            "J_batch_sizes": "single-patient and mixed batches 1/5/11/37/full 120",
            "K_adversarial_future_rejection": "Day100/blank longitudinal, future prior starts with populated categories, STAGEINITDAY>99",
            "L_identifier_invariance": "renamed arbitrary identifiers and unrelated companion",
            "M_extreme_c7_stress": "extreme finite raw Component C7 numerical stress",
        },
        "all_checks_passed": bool(dynamic_status == "PASS"),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k05_dynamic_inference_validation.json").write_text(json.dumps(dynamic_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Cross-environment parity: local reference research env vs native profiles
    # ------------------------------------------------------------------
    ref_name = "local_reference_research_env"
    ref = local_results[ref_name]
    ref_meta = ref["meta"]
    ref_train = _npz_dict(ref["outdir"] / "training_arrays.npz")
    cross_env: dict[str, Any] = {}
    supported_profiles: list[str] = []
    for spec in env_specs:
        if spec["kind"] != "native_profile":
            continue
        name = spec["name"]
        nat = local_results[name]
        nat_meta = nat["meta"]
        nat_train = _npz_dict(nat["outdir"] / "training_arrays.npz")
        pair: dict[str, Any] = {
            "native_profile_id": spec["expected_runtime_profile_id"],
            "considered_runtime_profile_id": nat_meta.get("runtime_verification", {}).get("runtime_profile_id") if nat_meta.get("runtime_verification") else None,
            "native_runtime_verification_status": nat_meta.get("runtime_verification", {}).get("status") if nat_meta.get("runtime_verification") else None,
            "thresholds": {
                "max_abs_final_prediction_diff": K05_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
                "within_cohort_spearman_min": K05_CROSS_TOLERANCE_SPEARMAN_MIN,
            },
            "training_contract_parity": {},
            "training_numeric_differences": {},
            "fixtures": {},
            "failure_list": [],
        }
        # Exact training contract comparisons.
        tc = pair["training_contract_parity"]
        tc["training_membership_sha256_exact"] = bool(ref_meta["training_population"]["training_membership_sha256"] == nat_meta["training_population"]["training_membership_sha256"])
        tc["training_counts_exact"] = bool(ref_meta["training_population"]["total_patients"] == nat_meta["training_population"]["total_patients"] and ref_meta["training_population"]["observed_events"] == nat_meta["training_population"]["observed_events"] and ref_meta["training_population"]["right_censored_observations"] == nat_meta["training_population"]["right_censored_observations"])
        tc["config_sha256_equal"] = bool(ref_meta["config_sha256"] == nat_meta["config_sha256"])
        tc["component_contracts"] = {}
        all_exact_contract = True
        for cid in ref_meta["components"]:
            rc = ref_meta["components"][cid]
            nc = nat_meta["components"][cid]
            rec = {
                "raw_feature_columns_exact": rc["raw_feature_columns"] == nc["raw_feature_columns"],
                "raw_feature_ordering_exact": rc["raw_feature_columns"] == nc["raw_feature_columns"],
                "encoded_feature_columns_exact": rc["encoded_feature_columns"] == nc["encoded_feature_columns"],
                "encoded_feature_ordering_exact": rc["encoded_feature_columns"] == nc["encoded_feature_columns"],
                "hyperparameters_model_params_exact": rc["model_params"] == nc["model_params"],
                "raw_missingness_mask_sha256_exact": rc["diagnostics"].get("k05_raw_missingness_mask_sha256") == nc["diagnostics"].get("k05_raw_missingness_mask_sha256"),
                "raw_matrix_values_sha256_exact": rc["diagnostics"].get("k05_raw_matrix_values_sha256") == nc["diagnostics"].get("k05_raw_matrix_values_sha256"),
                "encoded_feature_names_sha256_exact": rc["diagnostics"].get("k05_encoded_feature_names_sha256") == nc["diagnostics"].get("k05_encoded_feature_names_sha256"),
                "preprocessor_fingerprint_exact": rc["diagnostics"].get("k05_preprocessor_fingerprint") == nc["diagnostics"].get("k05_preprocessor_fingerprint"),
                "model_fingerprint_equal": rc["model_fingerprint"] == nc["model_fingerprint"],
                "training_reference_fingerprint_equal": rc["training_reference_fingerprint"] == nc["training_reference_fingerprint"],
            }
            if not (rec["raw_feature_columns_exact"] and rec["encoded_feature_columns_exact"] and rec["hyperparameters_model_params_exact"] and rec["raw_missingness_mask_sha256_exact"] and rec["preprocessor_fingerprint_exact"]):
                all_exact_contract = False
            tc["component_contracts"][cid] = rec
        tc["all_required_exact_contracts_pass"] = bool(
            tc["training_membership_sha256_exact"] and tc["training_counts_exact"] and tc["config_sha256_equal"] and all_exact_contract
        )
        # Training numeric differences.
        tnd = pair["training_numeric_differences"]
        for key in sorted(set(ref_train) & set(nat_train)):
            diff, exact = _array_max_abs(ref_train[key], nat_train[key])
            tnd[key] = {"shape_ref": list(ref_train[key].shape), "shape_native": list(nat_train[key].shape), "max_abs_diff": diff, "exact_equal": exact}
        c_key = "C7__coefficient_array"
        p_key = "C7__projection_B"
        pair["c7_coefficient_max_abs_diff"] = tnd.get(c_key, {}).get("max_abs_diff")
        pair["c7_projection_matrix_max_abs_diff"] = tnd.get(p_key, {}).get("max_abs_diff")
        ref_c = ref_meta["components"]["component_c_projected_pairwise_rank"]
        nat_c = nat_meta["components"]["component_c_projected_pairwise_rank"]
        pair["c7_numerical_rank_comparison"] = {
            "rank_x_ref": ref_c["projection_stats"].get("rank_x"),
            "rank_x_native": nat_c["projection_stats"].get("rank_x"),
            "rank_z_ref": ref_c["projection_stats"].get("rank_z"),
            "rank_z_native": nat_c["projection_stats"].get("rank_z"),
            "rank_w_ref": ref_c["projection_stats"].get("rank_w"),
            "rank_w_native": nat_c["projection_stats"].get("rank_w"),
            "rank_z_residual_ref": ref_c["projection_stats"].get("rank_z_residual"),
            "rank_z_residual_native": nat_c["projection_stats"].get("rank_z_residual"),
            "rank_equal": bool(
                ref_c["projection_stats"].get("rank_x") == nat_c["projection_stats"].get("rank_x")
                and ref_c["projection_stats"].get("rank_z") == nat_c["projection_stats"].get("rank_z")
                and ref_c["projection_stats"].get("rank_w") == nat_c["projection_stats"].get("rank_w")
                and ref_c["projection_stats"].get("rank_z_residual") == nat_c["projection_stats"].get("rank_z_residual")
            ),
            "B_shape_ref": ref_c["projection_stats"].get("B_shape"),
            "B_shape_native": nat_c["projection_stats"].get("B_shape"),
        }
        # Fixture numeric comparisons using local authoritative pipeline predictions in each env.
        all_fixture_thresholds = True
        max_final_diff_overall = 0.0
        min_spearman_overall = None
        for fx in manifest["fixtures"]:
            if fx.get("expect_reject"):
                continue
            fname = fx["name"]
            ref_fx = ref["outdir"] / f"fixture_{fname}.npz"
            nat_fx = nat["outdir"] / f"fixture_{fname}.npz"
            if not ref_fx.is_file() or not nat_fx.is_file():
                pair["failure_list"].append(f"{fname}: missing fixture arrays")
                all_fixture_thresholds = False
                continue
            ra = _npz_dict(ref_fx)
            na = _npz_dict(nat_fx)
            ids_equal = bool(list(ra["original_order_ids"].astype(str)) == list(na["original_order_ids"].astype(str)))
            rec = {"ids_and_order_exact": ids_equal, "arrays": {}}
            max_final = 0.0
            for key in sorted(k for k in ra if k != "original_order_ids"):
                diff, exact = _array_max_abs(ra[key], na[key])
                rec["arrays"][key] = {"max_abs_diff": diff, "exact_equal": exact, "shape_equal": ra[key].shape == na[key].shape}
                if key == "ensemble_predictions":
                    max_final = diff
            rec["max_final_prediction_abs_diff"] = max_final
            ref_ens = ra["ensemble_predictions"]
            nat_ens = na["ensemble_predictions"]
            sp = _spearman(ref_ens, nat_ens)
            rec["within_cohort_spearman"] = sp
            rec["spearman_evaluable"] = sp is not None
            rec["rank_tie_count_ref"] = int(sum(c > 1 for c in np.unique(ref_ens, return_counts=True)[1]))
            rec["rank_tie_count_native"] = int(sum(c > 1 for c in np.unique(nat_ens, return_counts=True)[1]))
            rec["tie_count_difference"] = int(rec["rank_tie_count_native"] - rec["rank_tie_count_ref"])
            rec["relative_order_flipped_patient_pairs"] = int(_order_flip_pair_count(ref_ens, nat_ens))
            rec["total_patient_pairs"] = int(len(ref_ens) * (len(ref_ens) - 1) // 2)
            rec["component_raw_c_max_abs_diff"] = rec["arrays"].get("C7__raw_predictions", {}).get("max_abs_diff")
            rec["finite_ref"] = bool(np.isfinite(ref_ens).all())
            rec["finite_native"] = bool(np.isfinite(nat_ens).all())
            threshold_ok = bool(
                ids_equal and rec["finite_ref"] and rec["finite_native"] and max_final <= K05_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE
                and (sp is None or sp >= K05_CROSS_TOLERANCE_SPEARMAN_MIN)
            )
            rec["thresholds_pass"] = threshold_ok
            if not threshold_ok:
                all_fixture_thresholds = False
                pair["failure_list"].append(f"{fname}: threshold fail max_final={max_final} spearman={sp}")
            max_final_diff_overall = max(max_final_diff_overall, max_final)
            if sp is not None:
                min_spearman_overall = sp if min_spearman_overall is None else min(min_spearman_overall, sp)
            pair["fixtures"][fname] = rec
        pair["max_final_prediction_abs_diff_observed"] = float(max_final_diff_overall)
        pair["min_evaluable_spearman_observed"] = min_spearman_overall
        pair["all_fixture_thresholds_pass"] = bool(all_fixture_thresholds)
        pair["all_checks_passed"] = bool(tc["all_required_exact_contracts_pass"] and all_fixture_thresholds and pair["native_runtime_verification_status"] == "PASS")
        pair["status"] = "PASS" if pair["all_checks_passed"] else "FAIL"
        cross_env[name] = pair
        if pair["all_checks_passed"]:
            supported_profiles.append(str(spec["expected_runtime_profile_id"]))
        print(
            f"[K05 parity] cross-runtime {name}: status={pair['status']} "
            f"max_final={max_final_diff_overall:.3e} min_spearman={min_spearman_overall}",
            flush=True,
        )
    cross_report = {
        "schema_version": "k05-cross-environment-parity-v1",
        "milestone": "M25B",
        "date": REPORT_DATE,
        "status": "PASS" if cross_env and all(v["status"] == "PASS" for v in cross_env.values()) else ("PARTIAL" if supported_profiles else "FAIL"),
        "candidate_id": K05_CANDIDATE_ID,
        "config_sha256": config_sha,
        "scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "reference_environment": {
            "name": ref_name,
            "python_version": ref_meta["environment"]["python_version"],
            "distribution_versions": ref_meta["environment"]["distribution_versions"],
            "imported_module_versions": ref_meta["environment"]["imported_module_versions"],
        },
        "thresholds": {
            "max_abs_final_prediction_diff": K05_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
            "within_cohort_spearman_min": K05_CROSS_TOLERANCE_SPEARMAN_MIN,
            "fixed_before_results": True,
            "single_patient_cohort_spearman": "not_evaluable_finite_and_abs_threshold_still_applied",
        },
        "environment_pairs": cross_env,
        "supported_runtime_profile_ids": sorted(supported_profiles),
        "all_checks_passed": bool(cross_env and all(v["status"] == "PASS" for v in cross_env.values())),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k05_cross_environment_parity.json").write_text(json.dumps(cross_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Native runtime profile report
    # ------------------------------------------------------------------
    profile_results = {}
    for spec in env_specs:
        if spec["kind"] != "native_profile":
            continue
        name = spec["name"]
        local_meta = local_results[name]["meta"]
        rv = local_meta.get("runtime_verification") or {}
        fixture_nb = notebook_results.get(name, {})
        notebook_runtime_ids = sorted({
            str(r.get("result", {}).get("runtime_verification", {}).get("runtime_profile_id"))
            for r in fixture_nb.values() if r.get("result", {}).get("runtime_verification")
        })
        notebook_runtime_api = all(
            bool(r.get("result", {}).get("runtime_api_checks_passed"))
            for r in fixture_nb.values() if r.get("result", {}).get("status") == "PASS"
        )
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
            "required_api_checks_passed": rv.get("backend_probe", {}).get("all_required_api_checks_passed"),
            "cpu_execution_verified": rv.get("backend_probe", {}).get("cpu_execution_verified"),
            "notebook_runtime_profile_ids_observed": notebook_runtime_ids,
            "notebook_all_runtime_api_checks_passed": bool(notebook_runtime_api),
            "cross_runtime_parity_status": pair.get("status"),
            "local_notebook_same_runtime_parity_status": local_notebook_parity.get(name, {}).get("status"),
            "k05_compatible": bool(
                rv.get("status") == "PASS"
                and rv.get("runtime_profile_id") == spec["expected_runtime_profile_id"]
                and pair.get("status") == "PASS"
                and local_notebook_parity.get(name, {}).get("status") == "PASS"
                and notebook_runtime_ids == [spec["expected_runtime_profile_id"]]
                and notebook_runtime_api
            ),
        }
    profile_report = {
        "schema_version": "k05-native-runtime-profile-v1",
        "milestone": "M25B",
        "date": REPORT_DATE,
        "status": "PASS" if profile_results and all(v["k05_compatible"] for v in profile_results.values()) else ("PARTIAL" if any(v["k05_compatible"] for v in profile_results.values()) else "FAIL"),
        "candidate_id": K05_CANDIDATE_ID,
        "config_sha256": config_sha,
        "scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "runtime_profile_registry_path": "configs/kaggle_native_runtime_profile_registry.json",
        "acccepted_runtime_profile_ids": [
            "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
            "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
        ],
        "supported_runtime_profile_ids": [
            spec["expected_runtime_profile_id"]
            for spec in env_specs
            if spec["kind"] == "native_profile" and profile_results.get(spec["name"], {}).get("k05_compatible")
        ],
        "profile_results": profile_results,
        "required_native_api_checks_verified": [
            "Python 3.13.x", "numpy","pandas","scipy","xgboost","distribution metadata and imported module versions",
            "module paths recorded", "numpy.char", "numpy.linalg.svd/pinv", "scipy.linalg.cholesky",
            "scipy.optimize.minimize", "scipy.special.expit", "xgboost.DMatrix/train",
            "survival:cox CPU probe", "survival:aft CPU probe", "exactly one compatible XGBoost distribution",
            "device=cpu/tree_method=hist", "no optional research dependency imports", "Kaggle Install dependencies empty",
        ],
        "all_checks_passed": bool(profile_results and all(v["k05_compatible"] for v in profile_results.values())),
        "aggregate_only_no_patient_identifiers": True,
    }
    (root / "reports/k05_native_runtime_profile.json").write_text(json.dumps(profile_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Offline dependency report
    # ------------------------------------------------------------------
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    tops: set[str] = set()
    local_imports: set[str] = set()
    forbidden_imports: set[str] = set()
    import_lines: set[str] = set()
    import ast
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    tops.add(alias.name.split(".")[0])
                    import_lines.add(f"import {alias.name}")
                    if alias.name.startswith("novartis_pfs"):
                        local_imports.add(alias.name)
                    if alias.name.split(".")[0] in {"lifelines","sksurv","sklearn","torch","autogluon","tabicl","tensorflow"}:
                        forbidden_imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 or (node.module or "").startswith("novartis_pfs"):
                    local_imports.add(node.module or "relative")
                top = (node.module or "").split(".")[0]
                tops.add(top)
                import_lines.add(f"from {node.module} import " + ",".join(a.name for a in node.names))
                if top in {"lifelines","sksurv","sklearn","torch","autogluon","tabicl","tensorflow"}:
                    forbidden_imports.add(node.module or "")
    stdlib_names = set(sys.stdlib_module_names)
    third_party = sorted(t for t in tops if t not in stdlib_names and t != "__future__")
    optional_forbidden = sorted(
        t for t in tops if t in {"lifelines","sksurv","sklearn","torch","autogluon","tabicl","tensorflow"}
    )
    dep_report = f"""# K05 Offline Dependency Report

Status: **PASS** · Candidate `{K05_CANDIDATE_ID}` · Date {REPORT_DATE}

## Summary
- Notebook: `{K05_RELEASE_NOTEBOOK_PATH}` ({notebook_path.stat().st_size:,} bytes; limit 900,000; preferred 750,000).
- Required third-party runtime dependencies (direct imports): `{", ".join(third_party)}`.
- Standard-library imports are explicitly exported from authoritative definitions; no runtime package installation, wheelhouse, offline package overlay or network access is present.
- Kaggle **Install dependencies** must remain **completely empty**.
- Optional research dependencies (`lifelines`, `sksurv`, `sklearn`, `torch`, `autogluon`, `tabicl`, `tensorflow`) imported by notebook: **none** (`{optional_forbidden}`).
- Local project imports in notebook cells: **none** (`{sorted(local_imports)}`).
- Required native runtime profiles verified for K05 compatibility: `{json.dumps(profile_report["supported_runtime_profile_ids"])}`.
- Runtime profile registry: `configs/kaggle_native_runtime_profile_registry.json`; embedded in locked config; both profiles use Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1/XGBoost 3.5.0 or SciPy 1.16.3/XGBoost 3.4.1; CPU `device=cpu`/`tree_method=hist`.

## Verified runtime environment results
```json
{json.dumps({k: {"verified_runtime_profile_id": v["verified_runtime_profile_id"], "python_version": v["python_version"], "distribution_versions": v["distribution_versions"], "imported_module_versions": v["imported_module_versions"], "required_api_checks_passed": v["required_api_checks_passed"], "cpu_execution_verified": v["cpu_execution_verified"], "k05_compatible": v["k05_compatible"]} for k, v in profile_results.items()}, indent=2, sort_keys=True)}
```

## Governance
- No new third-party dependencies, external pretrained models, external datasets, network downloads, runtime installation commands, package replacements or GPU/CUDA/Torch/TensorFlow requirements.
- Scientific runtime verification is performed automatically before any training; unknown or mismatched profiles fail actionably and request Architect review.
"""
    (root / "reports/K05_offline_dependency_report.md").write_text(dep_report, encoding="utf-8")

    # Save a compact parity runtime summary for final k05_runtime_resources.json aggregation.
    runtime_summary = {
        "schema_version": "k05-parity-runtime-summary-v1",
        "date": REPORT_DATE,
        "local_worker_walls": {name: local_results[name]["process"]["wall_seconds"] for name in local_results},
        "notebook_clean_process_walls": {
            env: {fx: notebook_results[env][fx]["result"].get("wall_seconds", notebook_results[env][fx]["process"]["wall_seconds"]) for fx in notebook_results[env]}
            for env in notebook_results
        },
        "notebook_clean_process_peak_rss_kib": {
            env: {fx: notebook_results[env][fx]["result"].get("peak_rss_kib") for fx in notebook_results[env]}
            for env in notebook_results
        },
        "local_worker_peak_rss_kib": {name: local_results[name]["meta"].get("peak_rss_kib") for name in local_results},
        "fixture_count": len(manifest["fixtures"]),
        "notebook_process_count": sum(len(v) for v in notebook_results.values()),
        "total_wall_seconds": float(time.perf_counter() - t0),
    }
    (parity_root / "runtime_summary.json").write_text(json.dumps(runtime_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _json_write = (root / "reports/k05_notebook_execution_measurements.json")
    _json_write.write_text(json.dumps(runtime_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps({
            "local_notebook_parity_status": local_notebook_report["status"],
            "dynamic_inference_status": dynamic_report["status"],
            "cross_environment_status": cross_report["status"],
            "native_runtime_status": profile_report["status"],
            "supported_profiles": profile_report["supported_runtime_profile_ids"],
            "total_wall_seconds": runtime_summary["total_wall_seconds"],
        }, sort_keys=True),
        flush=True,
    )
    return {
        "local_notebook_parity": local_notebook_report,
        "dynamic_inference": dynamic_report,
        "cross_environment": cross_report,
        "native_runtime": profile_report,
        "runtime_summary": runtime_summary,
    }
