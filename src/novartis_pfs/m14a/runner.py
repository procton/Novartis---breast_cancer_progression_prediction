"""M14A external cohort qualification and transfer-learning feasibility runner.

Reads only privately stored, hash-verified public external files under ignored
experiments/local/m14a and emits aggregate-only reports. No predictive model is
trained and no patient-level external record or identifier is written to reports.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import statistics
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m12c.external import parse_xlsx_stdlib
from novartis_pfs.m14a.config import (
    ALLOWED_CLASSIFICATIONS,
    ALLOWED_ENDPOINT_CATEGORIES,
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    M14A_CONFIG_SCHEMA,
    M14A_MILESTONE,
    M14A_REPORT_SCHEMA,
    STOP_CONDITION_PRECEDENCE,
    canonical_json,
    load_m14a_config,
    md5_file,
    sha256_file,
)
from novartis_pfs.m14a.mapping import (
    build_shared_feature_matrix,
    feature_matrix_summary,
    write_matrix_csv,
)

REPORT_DATE = "2026-12-26"
RUNNER_VERSION = "m14a-feasibility-v1"
EXPECTED_E10_PRIMARY = "20250530"
EXPECTED_E10_SENSITIVITY = "20240330"


class M14AFeasibilityError(RuntimeError):
    """Invalid qualification, acquisition, integrity or reporting state."""


class M14ALicenseGateError(M14AFeasibilityError):
    """Source metadata/license/access gate failed closed."""


class M14ADataIntegrityError(M14AFeasibilityError):
    """Local external file failed size/checksum verification."""


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{__import__('os').getpid()}")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{__import__('os').getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)


def _base_report(config_sha: str) -> dict[str, Any]:
    return {
        "schema_version": M14A_REPORT_SCHEMA,
        "milestone": M14A_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "implementation_version": RUNNER_VERSION,
    }


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integ = config["integrity_requirements"]
    tracked = integ["preserved_tracked_files_sha256"]
    raw = integ["raw_csv_files_sha256"]
    mismatches: list[str] = []
    for rel, expected in tracked.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in raw.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for key, rel in (
        ("m13_config_sha256", "configs/m13_multihorizon_survival.json"),
        ("m13_markdown_sha256", "reports/M13_multihorizon_survival_learning.md"),
        ("m12c_config_sha256", "configs/m12c_clinical_information_recovery.json"),
        ("runtime_profile_registry_sha256", "configs/kaggle_native_runtime_profile_registry.json"),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != integ[key]:
            mismatches.append(rel)
    if mismatches:
        raise M14ADataIntegrityError(f"Protected evidence mismatch ({len(mismatches)} files), first: {mismatches[:5]}")
    if (root / "submission.csv").exists():
        raise M14ADataIntegrityError("Repository-root submission.csv must be absent")
    return {
        "protected_files_verified": len(tracked),
        "raw_csvs_verified": len(raw),
        "reference_hashes_verified": 4,
    }


def _decode_gbk(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return value.encode("latin1").decode("gbk")
        except Exception:
            try:
                return value.encode("latin1").decode("gbk", errors="replace")
            except Exception:
                return value
    return value


def _read_sas(path: Path, encoding: str = "gbk") -> pd.DataFrame:
    return pd.read_sas(path, format="sas7bdat", encoding=encoding)
def _sas_labels(path: Path, encoding: str = "gbk") -> dict[str, str]:
    from pandas.io.sas.sas7bdat import SAS7BDATReader

    reader = SAS7BDATReader(str(path), encoding=encoding)
    try:
        return {str(c.name): str(c.label) for c in reader.columns}
    finally:
        reader.close()


def _numeric(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, bool):
            return None
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        v = float(text)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _int_text(value: Any) -> int | None:
    v = _numeric(value)
    if v is None:
        return None
    return int(round(v))


def _percent(a: int, b: int) -> float | None:
    return round(100.0 * a / b, 6) if b else None


def _fetch_json(url: str, accept: str = "application/json", ua: str = "Mozilla/5.0") -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": accept})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_source_metadata_and_files(
    config: Mapping[str, Any],
    local_root: Path,
    *,
    offline: bool = True,
) -> dict[str, Any]:
    """Verify authoritative public metadata and downloaded file hashes.

    In offline mode uses metadata snapshots already saved under the ignored
    private feasibility directory. Online mode refreshes and verifies the same
    public API metadata without touching any agreement or account.
    """
    metadata_dir = local_root / "metadata"
    source_checks: dict[str, Any] = {}
    for source in config["sources"]:
        sid = source["short_id"]
        if sid == "E10":
            snap_path = metadata_dir / "e10_snapshot.json"
            files_path = metadata_dir / "e10_files.json"
            snap_url = source["api_snapshot_url"]
            files_url = source["api_files_url"]
            if not offline or not snap_path.is_file() or not files_path.is_file():
                snap = _fetch_json(snap_url)
                files = _fetch_json(files_url, accept="application/vnd.mendeley-public-dataset.1+json")
                snap_path.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                files_path.write_text(json.dumps(files, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                files = json.loads(files_path.read_text(encoding="utf-8"))
            license_obj = snap.get("licence") or {}
            doi_value = snap.get("doi")
            doi_id = doi_value.get("id") if isinstance(doi_value, Mapping) else str(doi_value)
            checks = {
                "dataset_id_matches": snap.get("id") == "62224ppy2z",
                "doi_matches": str(doi_id) == source["doi"],
                "version_matches": int(snap.get("version", -1)) == int(source["version"]),
                "public_available_flag": snap.get("is_confidential") is False and snap.get("is_metadata_only") is False,
                "license_name_matches": license_obj.get("short_name") == "CC BY 4.0",
                "license_full_name_matches": license_obj.get("full_name") == "Creative Commons Attribution 4.0 International",
                "license_url_matches": license_obj.get("url") in {"http://creativecommons.org/licenses/by/4.0", "https://creativecommons.org/licenses/by/4.0"},
                "license_category_creative": license_obj.get("category") == "Creative",
                "expected_file_count_matches": len(files) == int(source["expected_file_count"]),
                "expected_total_bytes_matches": int(sum(f["size"] for f in files)) == int(source["expected_total_bytes"]),
            }
            expected_by_name = {f["filename"]: f for f in source["expected_files"]}
            files_match = True
            file_details = []
            for f in files:
                expected = expected_by_name.get(f["filename"])
                if expected is None:
                    files_match = False
                    continue
                ok = (
                    f["id"] == expected["file_id"]
                    and int(f["size"]) == int(expected["size_bytes"])
                    and f["content_details"]["sha256_hash"] == expected["publisher_sha256"]
                )
                files_match = files_match and ok
                file_details.append({
                    "filename": f["filename"],
                    "file_id": f["id"],
                    "size_bytes": int(f["size"]),
                    "publisher_sha256": f["content_details"]["sha256_hash"],
                    "download_url": f["content_details"]["download_url"],
                    "metadata_match": bool(ok),
                })
            checks["all_file_metadata_match"] = bool(files_match and len(file_details) == len(expected_by_name))
            # Zips/archives not applicable for E10 folder files.
            for f in source["expected_files"]:
                p = local_root / "e10" / f["filename"]
                if not p.is_file():
                    checks[f"local_exists:{f['filename']}"] = False
                else:
                    checks[f"local_size:{f['filename']}"] = p.stat().st_size == int(f["size_bytes"])
                    checks[f"local_sha256:{f['filename']}"] = sha256_file(p) == f["publisher_sha256"]
            failed = [k for k, v in checks.items() if v is not True]
            if failed:
                raise M14ALicenseGateError(f"E10 metadata/file gate failed: {failed}")
            source_checks[sid] = {
                "all_checks_passed": True,
                "checks": checks,
                "metadata_snapshot_files": ["experiments/local/m14a/metadata/e10_snapshot.json", "experiments/local/m14a/metadata/e10_files.json"],
                "license": {
                    "short_name": license_obj.get("short_name"),
                    "full_name": license_obj.get("full_name"),
                    "url": license_obj.get("url"),
                    "description": license_obj.get("description"),
                },
                "access": {"available": True, "confidential": False, "agreement_required": False, "account_required_for_public_api_or_download": False},
                "verified_file_count": len(file_details),
                "verified_total_bytes": int(sum(f["size_bytes"] for f in file_details)),
                "files": file_details,
            }
        elif sid == "E11":
            snap_path = metadata_dir / "e11_snapshot.json"
            files_path = metadata_dir / "e11_files.json"
            snap_url = source["api_snapshot_url"]
            files_url = source["api_files_url"]
            if not offline or not snap_path.is_file() or not files_path.is_file():
                snap = _fetch_json(snap_url)
                files = _fetch_json(files_url, accept="application/vnd.mendeley-public-dataset.1+json")
                snap_path.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                files_path.write_text(json.dumps(files, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                files = json.loads(files_path.read_text(encoding="utf-8"))
            license_obj = snap.get("licence") or {}
            doi_value = snap.get("doi")
            doi_id = doi_value.get("id") if isinstance(doi_value, Mapping) else str(doi_value)
            checks = {
                "dataset_id_matches": snap.get("id") == "njtcwdd5px",
                "doi_matches": str(doi_id) == source["doi"],
                "version_matches": int(snap.get("version", -1)) == int(source["version"]),
                "public_available_flag": snap.get("is_confidential") is False and snap.get("is_metadata_only") is False,
                "license_name_matches": license_obj.get("short_name") == "CC BY 4.0",
                "license_full_name_matches": license_obj.get("full_name") == "Creative Commons Attribution 4.0 International",
                "license_url_matches": license_obj.get("url") in {"http://creativecommons.org/licenses/by/4.0", "https://creativecommons.org/licenses/by/4.0"},
                "license_category_creative": license_obj.get("category") == "Creative",
                "expected_file_count_matches": len(files) == int(source["expected_file_count"]),
                "expected_total_bytes_matches": int(sum(f["size"] for f in files)) == int(source["expected_total_bytes"]),
            }
            expected_by_name = {f["filename"]: f for f in source["expected_files"]}
            files_match = True
            file_details = []
            for f in files:
                expected = expected_by_name.get(f["filename"])
                if expected is None:
                    files_match = False
                    continue
                ok = (
                    f["id"] == expected["file_id"]
                    and int(f["size"]) == int(expected["size_bytes"])
                    and f["content_details"]["sha256_hash"] == expected["publisher_sha256"]
                )
                files_match = files_match and ok
                file_details.append({
                    "filename": f["filename"],
                    "file_id": f["id"],
                    "size_bytes": int(f["size"]),
                    "publisher_sha256": f["content_details"]["sha256_hash"],
                    "download_url": f["content_details"]["download_url"],
                    "metadata_match": bool(ok),
                })
            checks["all_file_metadata_match"] = bool(files_match and len(file_details) == len(expected_by_name))
            p = local_root / "e11" / source["expected_files"][0]["filename"]
            checks["local_exists:data.xlsx"] = p.is_file()
            if p.is_file():
                checks["local_size:data.xlsx"] = p.stat().st_size == int(source["expected_files"][0]["size_bytes"])
                checks["local_sha256:data.xlsx"] = sha256_file(p) == source["expected_files"][0]["publisher_sha256"]
            failed = [k for k, v in checks.items() if v is not True]
            if failed:
                raise M14ALicenseGateError(f"E11 metadata/file gate failed: {failed}")
            source_checks[sid] = {
                "all_checks_passed": True,
                "checks": checks,
                "metadata_snapshot_files": ["experiments/local/m14a/metadata/e11_snapshot.json", "experiments/local/m14a/metadata/e11_files.json"],
                "license": {
                    "short_name": license_obj.get("short_name"),
                    "full_name": license_obj.get("full_name"),
                    "url": license_obj.get("url"),
                    "description": license_obj.get("description"),
                },
                "access": {"available": True, "confidential": False, "agreement_required": False, "account_required_for_public_api_or_download": False},
                "verified_file_count": len(file_details),
                "verified_total_bytes": int(sum(f["size_bytes"] for f in file_details)),
                "files": file_details,
            }
        elif sid == "E12":
            rec_path = metadata_dir / "e12_record.json"
            if not offline or not rec_path.is_file():
                rec = _fetch_json(source["api_snapshot_url"], ua="curl/8.5.0")
                rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
            lic = rec.get("metadata", {}).get("license", {})
            files = list(rec.get("files", []))
            expected_file = source["expected_files"][0]
            checks = {
                "record_id_matches": int(rec.get("id", -1)) == 20392055,
                "doi_matches": rec.get("doi") == source["doi"],
                "resource_type_dataset": rec.get("metadata", {}).get("resource_type", {}).get("type") == "dataset",
                "access_right_open": rec.get("metadata", {}).get("access_right") == "open",
                "license_cc_by_4": lic.get("id") == "cc-by-4.0",
                "expected_file_count_matches": len(files) == int(source["expected_file_count"]),
                "expected_total_bytes_matches": int(sum(int(f["size"]) for f in files)) == int(source["expected_total_bytes"]),
                "file_key_matches": len(files) == 1 and files[0].get("key") == expected_file["filename"],
                "publisher_md5_matches": len(files) == 1 and files[0].get("checksum") == f"md5:{expected_file['publisher_md5']}",
            }
            p = local_root / "e12" / expected_file["filename"]
            checks["local_exists:data.zip"] = p.is_file()
            if p.is_file():
                checks["local_size:data.zip"] = p.stat().st_size == int(expected_file["size_bytes"])
                checks["local_sha256:data.zip"] = sha256_file(p) == expected_file["local_sha256"]
                checks["local_md5:data.zip"] = md5_file(p) == expected_file["publisher_md5"]
            failed = [k for k, v in checks.items() if v is not True]
            if failed:
                raise M14ALicenseGateError(f"E12 metadata/file gate failed: {failed}")
            source_checks[sid] = {
                "all_checks_passed": True,
                "checks": checks,
                "metadata_snapshot_files": ["experiments/local/m14a/metadata/e12_record.json"],
                "license": {
                    "short_name": "CC BY 4.0",
                    "full_name": "Creative Commons Attribution 4.0 International",
                    "url": "https://creativecommons.org/licenses/by/4.0/",
                    "description": "Public dataset and generated documentation in the Zenodo archive released under CC BY 4.0; analysis code/notebooks in GitLab repository under Apache-2.0.",
                },
                "access": {"available": True, "confidential": False, "agreement_required": False, "account_required_for_public_api_or_download": False},
                "verified_file_count": 1,
                "verified_total_bytes": int(files[0]["size"]),
                "files": [{
                    "filename": files[0]["key"],
                    "file_id": files[0]["id"],
                    "size_bytes": int(files[0]["size"]),
                    "publisher_md5": expected_file["publisher_md5"],
                    "local_sha256": expected_file["local_sha256"],
                    "download_url": "https://zenodo.org/records/20392055/files/data.zip?download=1",
                    "metadata_match": True,
                }],
            }
        else:
            raise M14AFeasibilityError(f"Unexpected source: {sid}")
    return source_checks


def _e10_landmark_counts(pfs: pd.DataFrame, adsl_randomized: pd.DataFrame) -> dict[str, Any]:
    merged = pfs.merge(adsl_randomized[["USUBJID", "TRTSDT", "RANDDT", "ARM"]], on="USUBJID", how="left", suffixes=("_tte", "_sl"))
    merged["origin_treatment_days"] = (merged["ADT"] - merged["TRTSDT"]).dt.total_seconds() / 86400.0 + 1.0
    merged["origin_randomization_days"] = (merged["ADT"] - merged["RANDDT"]).dt.total_seconds() / 86400.0 + 1.0
    out: dict[str, Any] = {}
    for origin_col, origin_name in (("origin_treatment_days", "treatment_start_TRTSDT"), ("origin_randomization_days", "randomization_RANDDT")):
        early = merged[merged[origin_col] <= 99]
        land = merged[merged[origin_col] > 99]
        doc_pd = (land["CNSR"] == 0) & (land["EVNTDESC"] == "疾病进展(PD)")
        death_np = (land["CNSR"] == 0) & (land["EVNTDESC"] == "无疾病进展的死亡")
        other_cens = land["CNSR"] == 1
        out[origin_name] = {
            "time_formula": "ADT minus origin date in days plus 1 (inclusive day count matching ADTTE AVAL*30.4375)",
            "landmark_day": 99,
            "randomized_n": int(len(merged)),
            "all_times_positive": bool((merged[origin_col] > 0).all()),
            "min_all_time_days": float(merged[origin_col].min()),
            "early_excluded_total": int(len(early)),
            "early_documented_progression_count": int(((early["CNSR"] == 0) & (early["EVNTDESC"] == "疾病进展(PD)")).sum()),
            "early_death_without_progression_count": int(((early["CNSR"] == 0) & (early["EVNTDESC"] == "无疾病进展的死亡")).sum()),
            "early_censored_count": int((early["CNSR"] == 1).sum()),
            "landmark_n": int(len(land)),
            "landmark_documented_progression_events": int(doc_pd.sum()),
            "landmark_death_without_progression_separate": int(death_np.sum()),
            "landmark_other_censored": int(other_cens.sum()),
            "landmark_documented_progression_censored_total": int(death_np.sum() + other_cens.sum()),
            "landmark_composite_pfs_including_death_events": int(doc_pd.sum() + death_np.sum()),
            "landmark_composite_pfs_censored": int(other_cens.sum()),
            "landmark_min_time_days": float(land[origin_col].min()),
            "landmark_median_time_days": float(land[origin_col].median()),
            "landmark_max_time_days": float(land[origin_col].max()),
            "landmark_arm_counts": {str(k): int(v) for k, v in land["ARM_sl" if "ARM_sl" in land.columns else "ARM"].value_counts(dropna=False).sort_index().items()},
        }
    return out


def _e10_prior_treatment_flags(adcm: pd.DataFrame, landmark_ids: set[str]) -> dict[str, Any]:
    cm = adcm[adcm["USUBJID"].isin(landmark_ids)].copy()
    for c in ("CMCAT", "CMSCAT"):
        if c in cm.columns:
            cm[c] = cm[c].map(_decode_gbk)
    prior = cm[cm["CMCAT"].isin(["辅助治疗史", "新辅助治疗史", "复发转移治疗史"])]
    flags: dict[str, set[str]] = defaultdict(set)
    for uid, sub in prior.groupby("USUBJID"):
        for cat in sub["CMSCAT"].dropna().unique():
            flags[str(cat)].add(str(uid))
    return {
        "any_structured_prior_antineoplastic_record_subjects": int(prior["USUBJID"].nunique()),
        "prior_chemotherapy_subjects": int(len(flags["化疗"])),
        "prior_targeted_therapy_subjects": int(len(flags["靶向治疗"])),
        "prior_endocrine_subjects": int(len(flags["内分泌治疗"])),
        "prior_other_subjects": int(len(flags["其他"])),
        "prior_immunotherapy_subjects": int(len(flags["免疫疗法"])),
        "adjuvant_setting_subjects": int(prior.loc[prior["CMCAT"] == "辅助治疗史", "USUBJID"].nunique()),
        "neoadjuvant_setting_subjects": int(prior.loc[prior["CMCAT"] == "新辅助治疗史", "USUBJID"].nunique()),
        "recurrence_metastatic_prior_treatment_subjects": int(prior.loc[prior["CMCAT"] == "复发转移治疗史", "USUBJID"].nunique()),
        "concomitant_or_followup_rows_total": int(len(cm) - len(prior)),
        "notes": "ADCM contains baseline prior-therapy records plus treatment-period concomitant and post-progression systemic therapy; only explicit baseline prior categories used.",
    }


def _e10_early_toxicity(adae: pd.DataFrame, landmark_ids: set[str]) -> dict[str, Any]:
    aa = adae[adae["USUBJID"].isin(landmark_ids)].copy()
    aa["ASTDY_num"] = pd.to_numeric(aa.get("ASTDY"), errors="coerce")
    aa["AETOXGR_num"] = pd.to_numeric(aa.get("AETOXGR"), errors="coerce")
    early = aa[(aa["ASTDY_num"] >= 0) & (aa["ASTDY_num"] <= 99)]
    grade3 = early[early["AETOXGR_num"] >= 3]
    grade4 = early[early["AETOXGR_num"] >= 4]
    sae = early[early["AESER"].astype(str).str.strip() == "Y"] if "AESER" in early.columns else pd.DataFrame()
    counts = grade3.groupby("USUBJID").size() if len(grade3) else pd.Series(dtype=float)
    return {
        "landmark_subjects_with_any_recorded_ae_rows": int(aa["USUBJID"].nunique()),
        "landmark_total_ae_rows": int(len(aa)),
        "early_rows_astdy_0_to_99": int(len(early)),
        "early_subjects_any_ae": int(early["USUBJID"].nunique()),
        "early_grade_distribution_rows": {str(int(k)): int(v) for k, v in early["AETOXGR_num"].dropna().value_counts().sort_index().items()},
        "early_grade_ge3_rows": int(len(grade3)),
        "early_grade_ge3_subjects": int(grade3["USUBJID"].nunique()),
        "early_grade_ge4_rows": int(len(grade4)),
        "early_grade_ge4_subjects": int(grade4["USUBJID"].nunique()),
        "early_sae_rows": int(len(sae)),
        "early_sae_subjects": int(sae["USUBJID"].nunique()) if len(sae) else 0,
        "grade_ge3_count_per_subject_stats": {
            "mean": float(counts.mean()) if len(counts) else None,
            "median": float(counts.median()) if len(counts) else None,
            "max": int(counts.max()) if len(counts) else None,
        },
        "after_day99_rows": int((aa["ASTDY_num"] > 99).sum()),
        "negative_astdy_rows": int((aa["ASTDY_num"] < 0).sum()),
        "notes": "Treatment-emergent adverse events with ASTDY 0..99; regimen-specific toxicity distribution; not a deployed K03/K04 shared feature.",
    }


def inspect_e10(local_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    import gc

    root = local_root / "e10"
    source = next(s for s in config["sources"] if s["short_id"] == "E10")
    file_entries = []
    for expected in source["expected_files"]:
        p = root / expected["filename"]
        if not p.is_file():
            raise M14ADataIntegrityError(f"Missing E10 file: {expected['filename']}")
        s = sha256_file(p)
        if s != expected["publisher_sha256"] or p.stat().st_size != int(expected["size_bytes"]):
            raise M14ADataIntegrityError(f"E10 file integrity mismatch: {expected['filename']}")
        file_entries.append({
            "filename": expected["filename"],
            "size_bytes": int(p.stat().st_size),
            "sha256": s,
            "md5": md5_file(p),
            "publisher_sha256": expected["publisher_sha256"],
            "format": "SAS7BDAT",
            "publisher_checksum_verified": True,
            "local_sha256_verified": True,
            "local_ignored_path": f"experiments/local/m14a/e10/{expected['filename']}",
        })
    tables: dict[str, Any] = {}
    schema_columns: dict[str, list[str]] = {}

    def _vc(series: Any, max_items: int = 12) -> dict[str, int]:
        return {str(k): int(v) for k, v in series.astype(str).value_counts(dropna=False).head(max_items).items()}

    # 1. ADSL (small): baseline and treatment-origin metadata, no retention of large frames.
    adsl = _read_sas(root / "adsl20240330.sas7bdat", encoding="gbk")
    tables["adsl20240330.sas7bdat"] = {
        "rows": int(len(adsl)), "columns": int(adsl.shape[1]),
        "unique_subjects": int(adsl["USUBJID"].nunique()),
        "role": "baseline_plus_treatment_and_post_outcome_fields", "cutoff": "20240330",
        "screen_failure_rows": int((adsl["FASFL"].astype(str).str.strip() != "Y").sum()),
        "randomized_full_analysis_set_rows": int((adsl["FASFL"].astype(str).str.strip() == "Y").sum()),
    }
    schema_columns["adsl"] = list(adsl.columns)
    rand = adsl[adsl["FASFL"].astype(str).str.strip() == "Y"].copy()
    keep_cols = [
        "USUBJID", "TRTSDT", "RANDDT", "ARM", "FASFL", "AGE", "BLECOG", "MHTOPGR",
        "IDAJCCDX", "AJCCDX", "VISMN", "BLWTKG", "BLHTM", "BLBMI", "ADJTRTFL",
        "RHCTNY", "RERPR", "MHTHER2", "TFIM", "TFIMCAT", "VISCMNY", "LIVERMNY",
        "LUNGMNY", "LILUMNY", "OTHERMNY", "RCULD", "RELRANTM",
    ]
    rand_small = rand[[c for c in keep_cols if c in rand.columns]].copy()
    treatment_arm_counts = _vc(rand["ARM"])
    randomized_n = int(len(rand))
    screen_failure_n = int(tables["adsl20240330.sas7bdat"]["screen_failure_rows"])
    del adsl, rand
    gc.collect()

    # 2. ADTTE both cutoffs (small).
    tt24 = _read_sas(root / "adtte20240330.sas7bdat", encoding="gbk")
    tt25 = _read_sas(root / "adtte20250530.sas7bdat", encoding="gbk")
    tables["adtte20240330.sas7bdat"] = {"rows": int(len(tt24)), "columns": int(tt24.shape[1]), "unique_subjects": int(tt24["USUBJID"].nunique()), "role": "time_to_event_outcomes", "cutoff": "20240330"}
    tables["adtte20250530.sas7bdat"] = {"rows": int(len(tt25)), "columns": int(tt25.shape[1]), "unique_subjects": int(tt25["USUBJID"].nunique()), "role": "time_to_event_outcomes", "cutoff": "20250530"}
    schema_columns["adtte"] = list(tt25.columns)
    pfs_inv24 = tt24[(tt24["PARAMCD"] == "PFS") & (tt24["RSEVAL"] == "INVESTIGATOR")].copy()
    pfs_inv25 = tt25[(tt25["PARAMCD"] == "PFS") & (tt25["RSEVAL"] == "INVESTIGATOR")].copy()
    counts24 = _e10_landmark_counts(pfs_inv24, rand_small)
    counts25 = _e10_landmark_counts(pfs_inv25, rand_small)
    merged25 = pfs_inv25.merge(rand_small[["USUBJID", "TRTSDT", "RANDDT"]], on="USUBJID", how="left")
    merged25["origin_trt"] = (merged25["ADT"] - merged25["TRTSDT"]).dt.total_seconds() / 86400.0 + 1.0
    land25 = merged25[merged25["origin_trt"] > 99].copy()
    landmark_ids = set(str(v) for v in land25["USUBJID"].unique())
    land_rand = rand_small[rand_small["USUBJID"].astype(str).isin(landmark_ids)].copy()
    # cutoff comparison
    p1 = pfs_inv24.set_index("USUBJID")
    p2 = pfs_inv25.set_index("USUBJID")
    j = p1.join(p2, lsuffix="_24", rsuffix="_25")
    cutoff_compare = {
        "same_subjects": bool(set(p1.index) == set(p2.index)),
        "pfs_investigator_aval_changed_count": int((j["AVAL_24"] != j["AVAL_25"]).sum()),
        "pfs_investigator_cnsr_changed_count": int((j["CNSR_24"] != j["CNSR_25"]).sum()),
        "pfs_investigator_event_description_changed_count": int((j["EVNTDESC_24"] != j["EVNTDESC_25"]).sum()),
        "max_abs_pfs_aval_change_days": float((j["AVAL_25"] - j["AVAL_24"]).abs().max() * 30.4375),
        "os_events_20240330": int(((tt24["PARAMCD"] == "OS") & (tt24["CNSR"] == 0)).sum()),
        "os_events_20250530": int(((tt25["PARAMCD"] == "OS") & (tt25["CNSR"] == 0)).sum()),
        "note": "20250530 is predeclared primary (long-term follow-up); 20240330 is sensitivity/primary article cutoff. No outcome-driven cutoff selection.",
    }
    tte_params: dict[str, Any] = {}
    for cutoff, frame in (("20240330", tt24), ("20250530", tt25)):
        tte_params[cutoff] = {}
        for param in ("PFS", "MPFS", "OS", "DOR"):
            g = frame[frame["PARAMCD"] == param]
            tte_params[cutoff][param] = {
                "rows": int(len(g)), "unique_subjects": int(g["USUBJID"].nunique()),
                "events_cnsr0": int((g["CNSR"] == 0).sum()), "censored_cnsr1": int((g["CNSR"] == 1).sum()),
            }
    prev_delay = (rand_small["TRTSDT"] - rand_small["RANDDT"]).dt.total_seconds() / 86400.0
    startdt_compare = (pfs_inv25.set_index("USUBJID")["STARTDT"] - rand_small.set_index("USUBJID").loc[pfs_inv25["USUBJID"].values, "RANDDT"]).dt.total_seconds().abs() < 1e-9
    origin_check = {
        "randomized_count": randomized_n,
        "randomization_startdt_equals_randdt_all": bool(startdt_compare.all()),
        "trtsdt_equals_randdt_count": int((rand_small["TRTSDT"] == rand_small["RANDDT"]).sum()),
        "trtsdt_after_randdt_days_distribution": {str(int(k)): int(v) for k, v in prev_delay.value_counts().sort_index().items()},
        "startdt_is_randomization_date": True,
        "adt_minus_startdt_plus1_vs_aval_days_max_abs_error": float(((pfs_inv25["AVAL"] * 30.4375) - ((pfs_inv25["ADT"] - pfs_inv25["STARTDT"]).dt.total_seconds() / 86400.0 + 1.0)).abs().max()),
        "treatment_start_origin_minus_randomization_max_delay_days": float(prev_delay.max()),
    }
    os_landmark = {}
    for cutoff, frame in (("20240330", tt24), ("20250530", tt25)):
        os_df = frame[frame["PARAMCD"] == "OS"].merge(rand_small[["USUBJID", "TRTSDT"]], on="USUBJID", how="left")
        os_df["origin_trt"] = (os_df["ADT"] - os_df["TRTSDT"]).dt.total_seconds() / 86400.0 + 1.0
        land_os = os_df[os_df["origin_trt"] > 99]
        os_landmark[cutoff] = {
            "randomized_events": int((os_df["CNSR"] == 0).sum()),
            "landmark_n": int(len(land_os)),
            "landmark_deaths": int((land_os["CNSR"] == 0).sum()),
            "landmark_censored": int((land_os["CNSR"] == 1).sum()),
            "early_excluded_total": int(len(os_df) - len(land_os)),
        }
    del tt24, tt25, pfs_inv24, pfs_inv25, merged25, land25, p1, p2, j
    gc.collect()

    # Baseline characteristics among landmark subjects.
    age = pd.to_numeric(land_rand["AGE"], errors="coerce")
    age_bins = pd.cut(age, bins=[-1, 49.999, 59.999, 69.999, 79.999, 200], labels=[1, 2, 3, 4, 5]).astype("Int64")
    land_rand["AGE_GROUP_DERIVED"] = age_bins
    baseline = {
        "randomized_count": randomized_n,
        "landmark_count": int(len(land_rand)),
        "age_years_summary": {"min": float(age.min()), "median": float(age.median()), "max": float(age.max()), "nonmissing": int(age.notna().sum())},
        "derived_age_group_counts": _vc(land_rand["AGE_GROUP_DERIVED"]),
        "ecog_baseline_counts": _vc(land_rand["BLECOG"]),
        "grade_counts": _vc(land_rand["MHTOPGR"]),
        "initial_ajcc_counts": _vc(land_rand["IDAJCCDX"]),
        "baseline_ajcc_counts": _vc(land_rand["AJCCDX"]),
        "metastatic_site_count_summary": {"nonmissing": int(land_rand["VISMN"].notna().sum()), "min": float(land_rand["VISMN"].min()), "median": float(land_rand["VISMN"].median()), "max": float(land_rand["VISMN"].max())},
        "weight_kg_summary": {"nonmissing": int(land_rand["BLWTKG"].notna().sum()), "min": float(land_rand["BLWTKG"].min()), "median": float(land_rand["BLWTKG"].median()), "max": float(land_rand["BLWTKG"].max())},
        "height_m_summary": {"nonmissing": int(land_rand["BLHTM"].notna().sum()), "min": float(land_rand["BLHTM"].min()), "median": float(land_rand["BLHTM"].median()), "max": float(land_rand["BLHTM"].max())},
        "bmi_summary": {"nonmissing": int(land_rand["BLBMI"].notna().sum()), "min": float(land_rand["BLBMI"].min()), "median": float(land_rand["BLBMI"].median()), "max": float(land_rand["BLBMI"].max())},
        "prior_adjuvant_or_neoadjuvant_flag_counts": _vc(land_rand["ADJTRTFL"]),
        "prior_trastuzumab_flag_counts": _vc(land_rand["RHCTNY"]),
        "hormone_receptor_status_counts": _vc(land_rand["RERPR"]),
        "her2_ihc_category_counts": _vc(land_rand["MHTHER2"]),
        "treatment_free_interval_months_summary": {
            "nonmissing": int(land_rand["TFIM"].notna().sum()), "min": float(land_rand["TFIM"].min()),
            "median": float(land_rand["TFIM"].median()), "max": float(land_rand["TFIM"].max()),
            "category_counts": _vc(land_rand["TFIMCAT"]),
        },
        "visit_number_summary": {"nonmissing": int(land_rand["VISMN"].notna().sum())},
        "organ_site_binary_counts": {
            "VISCMNY": _vc(land_rand["VISCMNY"]), "LIVERMNY": _vc(land_rand["LIVERMNY"]),
            "LUNGMNY": _vc(land_rand["LUNGMNY"]), "LILUMNY": _vc(land_rand["LILUMNY"]),
            "OTHERMNY": _vc(land_rand["OTHERMNY"]),
        },
        "recurrence_timing_variable_quality": {
            "RCULD_nonmissing": int(land_rand["RCULD"].notna().sum()),
            "RCULD_after_treatment_start_count": int((pd.to_datetime(land_rand["RCULD"], errors="coerce") > land_rand["TRTSDT"]).sum()),
            "RELRANTM_nonmissing": int(land_rand["RELRANTM"].notna().sum()),
            "RELRANTM_negative_count": int((land_rand["RELRANTM"] < 0).sum()),
            "RELRANTM_note": "Not used as time since initial diagnosis; recurrence-free interval field not equivalent to accepted STAGEINITDAY days.",
        },
    }
    del land_rand
    gc.collect()

    # 3. ADSLRS: read each cutoff sequentially (response table is post-baseline/outcome-derived).
    rs24 = _read_sas(root / "adslrs20240330.sas7bdat", encoding="gbk")
    tables["adslrs20240330.sas7bdat"] = {"rows": int(len(rs24)), "columns": int(rs24.shape[1]), "unique_subjects": int(rs24["USUBJID"].nunique()), "role": "post_baseline_treatment_response_and_event_dates", "cutoff": "20240330"}
    del rs24
    gc.collect()
    rs25 = _read_sas(root / "adslrs20250530.sas7bdat", encoding="gbk")
    tables["adslrs20250530.sas7bdat"] = {"rows": int(len(rs25)), "columns": int(rs25.shape[1]), "unique_subjects": int(rs25["USUBJID"].nunique()), "role": "post_baseline_treatment_response_and_event_dates", "cutoff": "20250530"}
    schema_columns["adslrs"] = list(rs25.columns)
    rs = rs25[rs25["RSEVAL"] == "INVESTIGATOR"].merge(rand_small[["USUBJID", "TRTSDT"]], on="USUBJID", how="left")
    rs_summary: dict[str, Any] = {}
    for col in ("F_PDDT", "F_CRDT", "F_PRDT", "F_SDDT", "F_CRPRDT", "F_ANTIDT", "F_DUSTDT", "L_PDELDT"):
        v = pd.to_datetime(rs[col], errors="coerce") if col in rs.columns else pd.Series([pd.NaT] * len(rs))
        non = v.notna()
        if non.any():
            rel = (v[non] - rs.loc[non, "TRTSDT"]).dt.total_seconds() / 86400.0
            rs_summary[col] = {
                "nonmissing_subject_count": int(rs.loc[non, "USUBJID"].nunique()),
                "relative_day_min": float(rel.min()), "relative_day_median": float(rel.median()),
                "relative_day_max": float(rel.max()),
                "count_by_day99": int((rel <= 99).sum()), "count_after_day99": int((rel > 99).sum()),
            }
        else:
            rs_summary[col] = {"nonmissing_subject_count": 0}
    rs_summary["role"] = "post-baseline treatment-response/outcome-derived table; best response and first-event dates include post-Day-99 and outcome information; excluded from baseline predictors"
    del rs25, rs
    gc.collect()

    # 4. ADEX: treatment administration exposure (post-baseline).
    adex = _read_sas(root / "adex20240330.sas7bdat", encoding="gbk")
    tables["adex20240330.sas7bdat"] = {"rows": int(len(adex)), "columns": int(adex.shape[1]), "unique_subjects": int(adex["USUBJID"].nunique()), "role": "treatment_administration_post_baseline", "cutoff": "20240330"}
    schema_columns["adex"] = list(adex.columns)
    del adex
    gc.collect()

    # 5. ADAE both cutoffs sequentially.
    adae25 = _read_sas(root / "adae20250530.sas7bdat", encoding="latin1")
    tables["adae20250530.sas7bdat"] = {"rows": int(len(adae25)), "columns": int(adae25.shape[1]), "unique_subjects": int(adae25["USUBJID"].nunique()), "role": "treatment_period_and_post_outcome_adverse_events", "cutoff": "20250530"}
    schema_columns["adae"] = list(adae25.columns)
    tox25 = _e10_early_toxicity(adae25, landmark_ids)
    del adae25
    gc.collect()
    adae24 = _read_sas(root / "adae20240330.sas7bdat", encoding="latin1")
    tables["adae20240330.sas7bdat"] = {"rows": int(len(adae24)), "columns": int(adae24.shape[1]), "unique_subjects": int(adae24["USUBJID"].nunique()), "role": "treatment_period_and_post_outcome_adverse_events", "cutoff": "20240330"}
    tox24 = _e10_early_toxicity(adae24, landmark_ids)
    del adae24
    gc.collect()

    # 6. ADCM both cutoffs sequentially.
    adcm25 = _read_sas(root / "adcm20250530.sas7bdat", encoding="latin1")
    tables["adcm20250530.sas7bdat"] = {"rows": int(len(adcm25)), "columns": int(adcm25.shape[1]), "unique_subjects": int(adcm25["USUBJID"].nunique()), "role": "prior_history_plus_concomitant_and_post_progression_medications", "cutoff": "20250530"}
    schema_columns["adcm"] = list(adcm25.columns)
    prior_summary = _e10_prior_treatment_flags(adcm25, landmark_ids)
    del adcm25
    gc.collect()
    adcm24 = _read_sas(root / "adcm20240330.sas7bdat", encoding="latin1")
    tables["adcm20240330.sas7bdat"] = {"rows": int(len(adcm24)), "columns": int(adcm24.shape[1]), "unique_subjects": int(adcm24["USUBJID"].nunique()), "role": "prior_history_plus_concomitant_and_post_progression_medications", "cutoff": "20240330"}
    del adcm24
    gc.collect()

    key_labels = {
        "adsl": {k: v for k, v in _sas_labels(root / "adsl20240330.sas7bdat").items() if k in ("AGE", "AGEU", "AGEGR1", "SEX", "RACE", "ETHNIC", "FASFL", "TRTSDT", "RANDDT", "BLECOG", "BLHTM", "BLWTKG", "BLBMI", "BLBSA", "BSUMDIAM", "RERPR", "RHCTNY", "ADJTRTFL", "VISCMNY", "LIVERMNY", "LUNGMNY", "VISMN", "TUMSTAGE", "RELRANTM", "RCULD", "IDAJCCDX", "AJCCDX", "MHSTAGET", "METDIS", "MHTOPGR", "MHTER", "MHTPR", "MHTHER2", "TFIM", "TFIMCAT")},
        "adtte": {k: v for k, v in _sas_labels(root / "adtte20250530.sas7bdat").items() if k in ("ADT", "PARAMCD", "AVAL", "STARTDT", "CNSR", "EVNTDESC", "CNSDTDSC", "RSEVAL")},
        "adslrs": {k: v for k, v in _sas_labels(root / "adslrs20250530.sas7bdat").items() if k in ("PARAMCD", "AVALC", "F_PDDT", "F_CRDT", "F_PRDT", "F_SDDT", "F_CRPRDT", "F_ANTIDT", "F_DUSTDT", "L_PDELDT", "RSEVAL")},
    }
    return {
        "files": file_entries,
        "tables": tables,
        "randomized_count": randomized_n,
        "screen_failure_count": screen_failure_n,
        "treatment_arm_counts_randomized": treatment_arm_counts,
        "landmark_counts": {"20250530": counts25, "20240330": counts24},
        "os_landmark_counts": os_landmark,
        "cutoff_comparison": cutoff_compare,
        "tte_parameter_counts": tte_params,
        "treatment_origin_verification": origin_check,
        "baseline_characteristics_landmark": baseline,
        "prior_treatment_summary_landmark": prior_summary,
        "early_toxicity_summary_landmark_20250530": tox25,
        "early_toxicity_summary_landmark_20240330": tox24,
        "response_table_summary": rs_summary,
        "key_variable_labels": key_labels,
        "schema_column_names": schema_columns,
        "private_data_never_committed": True,
    }


def inspect_e11(local_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    p = local_root / "e11" / "data.xlsx"
    source = next(s for s in config["sources"] if s["short_id"] == "E11")
    expected = source["expected_files"][0]
    if not p.is_file() or sha256_file(p) != expected["publisher_sha256"] or p.stat().st_size != int(expected["size_bytes"]):
        raise M14ADataIntegrityError("E11 data.xlsx missing or checksum mismatch")
    data = p.read_bytes()
    sheets = parse_xlsx_stdlib(data)
    if set(sheets) != {"All patients", "Brain metastases", "Liver metastases"}:
        raise M14AFeasibilityError(f"Unexpected E11 workbook sheets: {sorted(sheets)}")
    all_rows = sheets["All patients"]["rows"]
    headers = sheets["All patients"]["headers"]
    if len(all_rows) != 118:
        raise M14AFeasibilityError(f"Unexpected E11 patient row count: {len(all_rows)}")
    ids = [str(r.get("ID")) for r in all_rows]
    if len(set(ids)) != 118:
        raise M14AFeasibilityError("E11 All patients sheet has duplicate/missing IDs")
    subgroup_summary = {}
    for name in ("Brain metastases", "Liver metastases"):
        sub_ids = {str(r.get("ID")) for r in sheets[name]["rows"]}
        subgroup_summary[name] = {
            "rows": int(sheets[name]["row_count"]),
            "columns": len(sheets[name]["headers"]),
            "headers": list(sheets[name]["headers"]),
            "unique_ids": len(sub_ids),
            "all_ids_overlap_with_main": bool(sub_ids.issubset(set(ids))),
            "outside_main_count": int(len(sub_ids - set(ids))),
        }
    status = [r.get("disease progression(0=NO,1=YES)") for r in all_rows]
    status_norm = []
    for v in status:
        n = _numeric(v)
        if n is None:
            status_norm.append("missing")
        elif int(round(n)) == 1:
            status_norm.append("yes")
        elif int(round(n)) == 0:
            status_norm.append("no")
        else:
            status_norm.append("other")
    yes_rows = [r for r, s in zip(all_rows, status_norm) if s == "yes"]
    no_rows = [r for r, s in zip(all_rows, status_norm) if s == "no"]
    miss_rows = [r for r, s in zip(all_rows, status_norm) if s == "missing"]
    other_rows = [r for r, s in zip(all_rows, status_norm) if s == "other"]
    # Date consistency and PFS units.
    pfs_days = []
    date_diffs = []
    anomalies = 0
    for r in yes_rows:
        pfs = _numeric(r.get("PFS(months)"))
        start = _numeric(r.get("First time of recerving T-DXd"))
        prog = _numeric(r.get("Date of disease progression"))
        if pfs is not None:
            pfs_days.append(pfs * 30.4375)
        if pfs is not None and start is not None and prog is not None:
            diff = (prog - start) / 30.0 - pfs
            date_diffs.append(diff)
            if abs(diff) > 1e-6:
                anomalies += 1
    followup_months = [_numeric(r.get("Follow-up time (months)")) for r in all_rows]
    followup_days = [m * 30.4375 for m in followup_months if m is not None]
    # Follow-up vs last-start/30 consistency.
    fu_consistency_anomalies = 0
    for r in all_rows:
        st = _numeric(r.get("First time of recerving T-DXd"))
        last = _numeric(r.get("Last follow-up date"))
        fu = _numeric(r.get("Follow-up time (months)"))
        if None not in (st, last, fu) and abs((last - st) / 30.0 - fu) > 1e-6:
            fu_consistency_anomalies += 1
    complete_status_landmark = []
    for r in all_rows:
        s = _numeric(r.get("disease progression(0=NO,1=YES)"))
        if s is None:
            continue
        if int(round(s)) == 1:
            pfs = _numeric(r.get("PFS(months)"))
            if pfs is not None and pfs * 30.4375 > 99:
                complete_status_landmark.append(("event", pfs * 30.4375))
        else:
            fu = _numeric(r.get("Follow-up time (months)"))
            if fu is not None and fu * 30.4375 > 99:
                complete_status_landmark.append(("censored", fu * 30.4375))
    illustrative_landmark = []
    for r in all_rows:
        s = _numeric(r.get("disease progression(0=NO,1=YES)"))
        fu = _numeric(r.get("Follow-up time (months)"))
        if s is not None and int(round(s)) == 1:
            pfs = _numeric(r.get("PFS(months)"))
            if pfs is not None and pfs * 30.4375 > 99:
                illustrative_landmark.append(("event", pfs * 30.4375))
        elif fu is not None and fu * 30.4375 > 99:
            illustrative_landmark.append(("censored", fu * 30.4375))
    def _vc(vals: Any, maxn: int = 15) -> dict[str, int]:
        return {str(k): int(v) for k, v in Counter(map(str, vals)).most_common(maxn)}
    baseline_availability = {}
    for col in headers:
        if col in ("ID",):
            continue
        vals = [r.get(col) for r in all_rows]
        nonmissing = sum(1 for v in vals if v is not None and str(v).strip() != "")
        baseline_availability[col] = {"nonmissing": int(nonmissing), "missing": int(118 - nonmissing), "unique_nonmissing": int(len({str(v) for v in vals if v is not None and str(v).strip() != ""}))}
    return {
        "file": {
            "filename": "data.xlsx",
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "md5": md5_file(p),
            "publisher_sha256": expected["publisher_sha256"],
            "format": "XLSX",
            "publisher_checksum_verified": True,
            "local_sha256_verified": True,
            "local_ignored_path": "experiments/local/m14a/e11/data.xlsx",
        },
        "sheets": {name: {"row_count": int(sheets[name]["row_count"]), "columns": len(sheets[name]["headers"]), "headers": list(sheets[name]["headers"])} for name in sheets},
        "all_patients_rows": 118,
        "all_patients_columns": len(headers),
        "all_patients_headers": list(headers),
        "unique_ids": 118,
        "subgroup_sheets": subgroup_summary,
        "outcome_missingness": {
            "recorded_status_count": int(len(yes_rows) + len(no_rows)),
            "documented_progression_yes_count": int(len(yes_rows)),
            "explicit_no_progression_count": int(len(no_rows)),
            "missing_progression_status_count": int(len(miss_rows)),
            "other_status_count": int(len(other_rows)),
            "missing_progression_status_percent": _percent(len(miss_rows), 118),
            "pfs_months_recorded_count": int(sum(1 for r in all_rows if _numeric(r.get("PFS(months)")) is not None)),
            "progression_date_recorded_count": int(sum(1 for r in all_rows if _numeric(r.get("Date of disease progression")) is not None)),
            "followup_months_recorded_count": int(sum(1 for r in all_rows if _numeric(r.get("Follow-up time (months)")) is not None)),
            "pfs_date_consistency_anomalies_among_yes": int(anomalies),
            "max_abs_pfs_vs_date_start_diff_months": float(max(abs(x) for x in date_diffs)) if date_diffs else None,
            "followup_date_consistency_anomalies_all": int(fu_consistency_anomalies),
        },
        "treatment_origin_and_landmark": {
            "origin_variable": "First time of recerving T-DXd (per-patient T-DXd start date)",
            "start_date_available_count": int(sum(1 for r in all_rows if _numeric(r.get("First time of recerving T-DXd")) is not None)),
            "followup_days_summary": {
                "min": float(min(followup_days)),
                "median": float(statistics.median(followup_days)),
                "max": float(max(followup_days)),
                "count_gt_99_days": int(sum(d > 99 for d in followup_days)),
                "count_all": int(len(followup_days)),
            },
            "documented_progression_pfs_days_summary_yes": {
                "min": float(min(pfs_days)) if pfs_days else None,
                "median": float(statistics.median(pfs_days)) if pfs_days else None,
                "max": float(max(pfs_days)) if pfs_days else None,
                "count_le_99_days": int(sum(d <= 99 for d in pfs_days)),
                "count_gt_99_days": int(sum(d > 99 for d in pfs_days)),
            },
            "complete_recorded_status_landmark_gt99": {
                "n": int(len(complete_status_landmark)),
                "documented_progression_events": int(sum(t == "event" for t, _ in complete_status_landmark)),
                "censored_or_nonprogressed": int(sum(t == "censored" for t, _ in complete_status_landmark)),
            },
            "illustrative_if_blank_status_assumed_censored_at_followup": {
                "landmark_n": int(len(illustrative_landmark)),
                "documented_progression_events": int(sum(t == "event" for t, _ in illustrative_landmark)),
                "censored_or_nonprogressed": int(sum(t == "censored" for t, _ in illustrative_landmark)),
                "status": "UNVERIFIED_ASSUMPTION_NOT_USED_FOR_QUALIFICATION",
            },
        },
        "baseline_availability": baseline_availability,
        "baseline_value_counts": {
            "Age_summary": {
                "nonmissing": int(sum(1 for r in all_rows if _numeric(r.get("Age")) is not None)),
                "min": float(min(_numeric(r.get("Age")) for r in all_rows if _numeric(r.get("Age")) is not None)),
                "median": float(statistics.median(_numeric(r.get("Age")) for r in all_rows if _numeric(r.get("Age")) is not None)),
                "max": float(max(_numeric(r.get("Age")) for r in all_rows if _numeric(r.get("Age")) is not None)),
            },
            "ECOG_PS_counts": _vc([_int_text(r.get("ECOG-PS")) for r in all_rows if _int_text(r.get("ECOG-PS")) is not None]),
            "HR_expression_counts": _vc([_int_text(r.get("HR expression(0=negative,1=positive)")) for r in all_rows if _int_text(r.get("HR expression(0=negative,1=positive)")) is not None]),
            "HER2_expression_counts": _vc([_int_text(r.get("HER2 expression (1=positive,2=low)")) for r in all_rows if _int_text(r.get("HER2 expression (1=positive,2=low)")) is not None]),
            "line_of_TDXd_counts": _vc([_int_text(r.get("Line of T-DXd treatment")) for r in all_rows if _int_text(r.get("Line of T-DXd treatment")) is not None]),
            "prior_anti_HER2_ADC_counts": _vc([_int_text(r.get("History of anti HER2-ADC treatment(0=NO,1=YES)")) for r in all_rows if _int_text(r.get("History of anti HER2-ADC treatment(0=NO,1=YES)")) is not None]),
            "baseline_site_binary_summary": {
                col: _vc([_int_text(r.get(col)) for r in all_rows if _int_text(r.get(col)) is not None])
                for col in ("Lung metastases(0=NO,1=YES)", "Bone metastases(0=NO,1=YES)", "Brain metastases(0=NO,1=YES)", "Liver metastases(0=NO,1=YES)", "Chest metastases(0=NO,1=YES)")
            },
            "combined_therapy_counts": _vc([_int_text(r.get("T-DXd regimen(0=Monotherapy,1=Combined therapy)")) for r in all_rows if _int_text(r.get("T-DXd regimen(0=Monotherapy,1=Combined therapy)")) is not None]),
            "AE_summary": {
                "treatment_related_ae_yes_count": int(sum(1 for r in all_rows if _int_text(r.get("treatment related AEs(0=NO,1=YES)")) == 1)),
                "severity_counts": _vc([_int_text(r.get("Severity of AEs(1=mild,2=severe)")) for r in all_rows if _int_text(r.get("Severity of AEs(1=mild,2=severe)")) is not None]),
                "type_counts": _vc([_int_text(r.get("Type of AEs (0=single,1=multiple)")) for r in all_rows if _int_text(r.get("Type of AEs (0=single,1=multiple)")) is not None]),
                "ILD_yes_count": int(sum(1 for r in all_rows if _int_text(r.get("ILD(0=NO,1=YES)")) == 1)),
                "note": "Severity is mild/severe text category not CTCAE grade count; AEs are treatment-period/post-baseline.",
            },
        },
        "private_data_never_committed": True,
    }


def inspect_e12(local_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    p = local_root / "e12" / "data.zip"
    source = next(s for s in config["sources"] if s["short_id"] == "E12")
    expected = source["expected_files"][0]
    if not p.is_file() or sha256_file(p) != expected["local_sha256"] or md5_file(p) != expected["publisher_md5"] or p.stat().st_size != int(expected["size_bytes"]):
        raise M14ADataIntegrityError("E12 data.zip missing or checksum mismatch")
    with zipfile.ZipFile(p) as zf:
        names = zf.namelist()
        inventory = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            data = zf.read(info.filename)
            inventory.append({
                "path": info.filename,
                "size_bytes": int(info.file_size),
                "sha256": hashlib.sha256(data).hexdigest(),
                "md5": hashlib.md5(data).hexdigest(),
            })
        csv_bytes = zf.read("data/data.csv")
        readme_text = zf.read("data/README.md").decode("utf-8", errors="replace") if "data/README.md" in names else ""
        outputs = {}
        for name in names:
            if name.startswith("data/outputs/") and name.endswith(".csv"):
                try:
                    outputs[Path(name).name] = {"rows": int(len(pd.read_csv(io.BytesIO(zf.read(name))))) }
                except Exception:
                    outputs[Path(name).name] = {"rows": None}
    df = pd.read_csv(io.BytesIO(csv_bytes), dtype=str)
    if len(df) != 2064 or len(df.columns) != 39:
        raise M14AFeasibilityError(f"Unexpected E12 shape: {df.shape}")
    cohort_counts = {str(k): int(v) for k, v in df["cohort"].value_counts(dropna=False).items()}
    col_missingness = {
        col: {
            "nonmissing": int(df[col].notna().sum()),
            "missing": int(df[col].isna().sum()),
            "unique_nonmissing": int(df[col].nunique(dropna=True)),
            "top_values": {str(k): int(v) for k, v in df[col].value_counts(dropna=False).head(10).items()},
        }
        for col in df.columns
        if col != "record_id"
    }
    def _vc(vals: Any) -> dict[str, int]:
        return {str(k): int(v) for k, v in Counter(map(str, vals)).most_common(20)}
    return {
        "file": {
            "filename": "data.zip",
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "md5": md5_file(p),
            "publisher_md5": expected["publisher_md5"],
            "pinned_sha256": expected["local_sha256"],
            "format": "ZIP archive",
            "publisher_checksum_verified": True,
            "local_sha256_verified": True,
            "local_ignored_path": "experiments/local/m14a/e12/data.zip",
        },
        "archive_inventory_file_count": len(inventory),
        "archive_files": inventory,
        "output_file_reference_rows": outputs,
        "readme_summary": {
            "contains_source_period": "2015–2025" in readme_text or "2015-2025" in readme_text,
            "contains_non_recurrent_caveat": "does not imply confirmed lifetime absence of recurrence" in readme_text,
            "contains_no_reidentification_statement": "must not attempt to re-identify" in readme_text.lower(),
            "contains_date_generalization_statement": "exact clinical dates were removed or generalized" in readme_text,
        },
        "dataset_rows": 2064,
        "dataset_columns": 39,
        "columns": list(df.columns),
        "cohort_counts": cohort_counts,
        "surgery_year_summary": {
            "min": int(pd.to_numeric(df["surgery_year"], errors="coerce").min()),
            "max": int(pd.to_numeric(df["surgery_year"], errors="coerce").max()),
            "distinct_years": int(df["surgery_year"].nunique()),
        },
        "age_group_counts": _vc(df["age_group"]),
        "baseline_feature_missingness": col_missingness,
        "outcome_and_time_limitations": {
            "outcome_is_cohort_binary_ever_observed_recurrence": True,
            "has_recurrence_time": False,
            "has_censoring_or_last_followup_time": False,
            "only_temporal_variable": "surgery_year (calendar year only; exact dates generalized/removed)",
            "has_treatment_start_date": False,
            "has_metastatic_treatment_landmark": False,
            "recurrence_free_patients_are_not_confirmed_lifetime_recurrence_free": True,
            "verified_survival_time_available_count": 0,
        },
        "private_data_never_committed": True,
    }


def build_registry_report(
    config: Mapping[str, Any],
    config_sha: str,
    source_checks: Mapping[str, Any],
    e10: Mapping[str, Any],
    e11: Mapping[str, Any],
    e12: Mapping[str, Any],
) -> dict[str, Any]:
    sources = []
    for src in config["sources"]:
        sid = src["short_id"]
        verified = source_checks[sid]
        entry = {
            "short_id": sid,
            "dataset_id": src["dataset_id"],
            "title": src["title"],
            "doi": src["doi"],
            "version": src["version"],
            "source_url": src["source_url"],
            "publication_url": src["publication_url"],
            "publication_doi": src.get("publication_doi"),
            "published_date": src["published_date"],
            "acquisition_date": src["acquisition_date"],
            "publisher": "Mendeley Data (Elsevier)" if sid in {"E10", "E11"} else "Zenodo (CERN)",
            "license_name": src["license_name"],
            "license_url": src["license_url"],
            "access_status": src["access_status"],
            "cost": "free",
            "agreement_required": False,
            "account_required": False,
            "license_and_metadata_gate": "PASS" if verified["all_checks_passed"] else "FAIL",
            "metadata_checks_passed": bool(verified["all_checks_passed"]),
            "verified_file_count": int(verified["verified_file_count"]),
            "verified_total_bytes": int(verified["verified_total_bytes"]),
            "reported_cohort_size": int(src["reported_cohort_size"]),
            "population": src["population"],
            "treatment": src["treatment"],
            "institutions": src["institutions"],
            "funder": src["funder"],
            "contributors": src["contributors"],
            "format": src["format"],
            "source_independence": src["source_independence"],
            "source_independence_risk": "No known or reasonably suspected overlap with hidden competition registry or interventional trial; patient-level linkage not attempted and prohibited.",
            "qualified_primary_category": src["qualified_primary_category"],
            "qualified_secondary_categories": src["qualified_secondary_categories"],
            "intended_use_in_m14a": "bounded private feasibility inspection only; no model training",
            "intended_use_in_proposed_m14b": src["intended_use"],
            "private_storage": f"experiments/local/m14a/{sid.lower()}",
            "raw_files_committed": False,
        }
        if sid == "E10":
            entry["verified_table_observations"] = {
                "adsl_rows": int(e10["tables"]["adsl20240330.sas7bdat"]["rows"]),
                "randomized_full_analysis_set": int(e10["randomized_count"]),
                "screen_failure_rows_excluded": int(e10["screen_failure_count"]),
                "treatment_arms": e10["treatment_arm_counts_randomized"],
                "primary_cutoff": EXPECTED_E10_PRIMARY,
                "landmark_n_primary": int(e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]["landmark_n"]),
                "landmark_documented_progression_events_primary": int(e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]["landmark_documented_progression_events"]),
                "landmark_documented_progression_events_sensitivity": int(e10["landmark_counts"][EXPECTED_E10_SENSITIVITY]["treatment_start_TRTSDT"]["landmark_documented_progression_events"]),
            }
        elif sid == "E11":
            entry["verified_table_observations"] = {
                "all_patients_rows": int(e11["all_patients_rows"]),
                "columns": int(e11["all_patients_columns"]),
                "documented_progression_yes": int(e11["outcome_missingness"]["documented_progression_yes_count"]),
                "explicit_no_progression": int(e11["outcome_missingness"]["explicit_no_progression_count"]),
                "missing_progression_status": int(e11["outcome_missingness"]["missing_progression_status_count"]),
                "complete_status_landmark_n": int(e11["treatment_origin_and_landmark"]["complete_recorded_status_landmark_gt99"]["n"]),
                "complete_status_landmark_events": int(e11["treatment_origin_and_landmark"]["complete_recorded_status_landmark_gt99"]["documented_progression_events"]),
            }
        elif sid == "E12":
            entry["verified_table_observations"] = {
                "patients": int(e12["dataset_rows"]),
                "columns": int(e12["dataset_columns"]),
                "cohort_counts": e12["cohort_counts"],
                "surgery_year_min": int(e12["surgery_year_summary"]["min"]),
                "surgery_year_max": int(e12["surgery_year_summary"]["max"]),
                "recurrence_time_available": False,
                "censoring_time_available": False,
            }
        sources.append(entry)
    return {
        **_base_report(config_sha),
        "registry_status": "THREE_AUTHORIZED_SOURCES_VERIFIED_PUBLIC_CC_BY_4",
        "authorized_sources_inspected": ["E10", "E11", "E12"],
        "sources": sources,
        "acquisition_summary": {
            "all_sources_metadata_and_files_verified": True,
            "files_downloaded_total": 12,
            "bytes_downloaded_total": int(source_checks["E10"]["verified_total_bytes"] + source_checks["E11"]["verified_total_bytes"] + source_checks["E12"]["verified_total_bytes"]),
            "downloads_into_ignored_private_storage_only": True,
            "no_provider_or_organizer_contact": True,
            "no_public_forum_or_channel_disclosure": True,
            "no_additional_agreement_accepted": True,
            "previously_blocked_m12a_sources_not_revisited": True,
        },
        "overall_recommendation": {
            "primary_direct_transfer_source": "E10_PHILA_PYROTINIB_HER2_MBC",
            "auxiliary_representation_sources": ["E11_TDXd_REAL_WORLD_HER2_MBC", "E12_MARIBOR_EHR_RECURRENCE"],
            "m14b_primary_proposal": "Propose bounded E10 primary documented-progression transfer/auxiliary learning experiments with matched registry-only controls and source-specific treatment/outcome semantics; E11/E12 excluded from primary survival training unless separate clarification/authorization.",
            "stop_condition": "M14A_DIRECT_TRANSFER_FEASIBLE",
        },
        "limitations": [
            "External source metadata/license verification is based on public publisher APIs and CC BY 4.0 terms observed on 2026-12-26; not legal advice and does not replace Owner/Architect review.",
            "External treatment, population, endpoint, censoring and geographic differences create source-shift; no external performance is competition trial performance.",
            "All external patient-level files remain private/ignored and are not committed or redistributed.",
        ],
    }


def build_license_report(
    config: Mapping[str, Any],
    config_sha: str,
    source_checks: Mapping[str, Any],
) -> dict[str, Any]:
    sources = {}
    for src in config["sources"]:
        sid = src["short_id"]
        verified = source_checks[sid]
        creators = [c for c in src.get("contributors", []) if c]
        attribution = {
            "creators": creators,
            "title": src["title"],
            "source_url": src["source_url"],
            "doi": src["doi"],
            "version": src["version"],
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "required_attribution": "Credit creators and source, link license, indicate modifications if any, do not imply endorsement.",
            "modifications_statement": "Private feasibility inspection and aggregate derivation only in M14A; no external patient-level data redistributed or committed.",
            "third_party_notes": "Mendeley page notes further permission may be required for third-party content within dataset; no such third-party-marked content or restricted companion file was accessed. E12 code/notebooks in GitLab are Apache-2.0; public dataset/documentation in Zenodo are CC BY 4.0.",
        }
        sources[sid] = {
            "dataset_id": src["dataset_id"],
            "metadata_license_verified": bool(verified["all_checks_passed"]),
            "license": verified["license"],
            "access": verified["access"],
            "license_gate_result": "PASS_CC_BY_4_OPEN_PUBLIC",
            "commercial_and_prize_use_assessment": "CC BY 4.0 permits sharing and adaptation for any purpose including commercial use with attribution; no non-commercial/no-derivatives restriction present.",
            "sponsor_internal_business_use_compatibility": "No license restriction identified; attribution/disclosure and competition rule obligations preserved; final competition eligibility remains subject to Owner/Architect review.",
            "additional_agreement_required": False,
            "account_or_login_required_for_public_api_or_download": False,
            "provider_contact_performed": False,
            "acceptable_use_or_terms_barrier_identified": False,
            "source_independence_assessment": src["source_independence"],
            "no_hidden_cohort_overlap_basis": "Distinct geography/institutions/trial sponsor/population/treatment and public access timeline; no patient-level linkage performed; no known or reasonably suspected overlap.",
            "attribution": attribution,
            "intended_use": src["intended_use"],
        }
    return {
        **_base_report(config_sha),
        "assessment_status": "PASS_LICENSE_ACCESS_INDEPENDENCE_GATES",
        "observation_date": REPORT_DATE,
        "competition_rule_review": {
            "source_document": "docs/COMPETITION.md (Project Owner baseline, 2026-12-22; recheck official rules if changed)",
            "external_resource_rule_summary": "Freely and publicly available external resources are allowed subject to full rules, accessibility, licensing, reasonableness and sponsor internal business-use compatibility; winners must supply code/environment/methods and required licenses; competition-specific terms supersede mandatory general open-source obligations; data competition-use only; no de-anonymization/linkage/unfair exploitation.",
            "assessment": "CC BY 4.0 public datasets satisfy open availability and license permissiveness criteria; source treatment/endpoint differences preserved; attribution/disclosure obligations recorded; no redistribution of raw external data; no public disclosure of candidate shortlist; no patient linkage; no additional agreement accepted.",
            "rules_barrier_identified": False,
            "conclusion": "NO_APPARENT_LICENSE_OR_ACCESS_BARRIER_FOR_BOUNDED_PRIVATE_FEASIBILITY_AND_PROPOSED_M14B_SUBJECT_TO_ARCHITECT_OWNER_REVIEW",
        },
        "global_gates": {
            "authoritative_source_specific_license_verified": True,
            "public_availability_and_cost_verified": True,
            "access_conditions_reviewed": True,
            "no_additional_agreement_acceptance_required": True,
            "no_additional_agreement_accepted": True,
            "no_provider_or_organizer_contact": True,
            "no_public_research_plan_or_source_disclosure": True,
            "attribution_and_disclosure_obligations_recorded": True,
            "source_level_independence_established": True,
            "no_patient_level_linkage_or_reidentification": True,
            "private_ignored_storage_only": True,
            "raw_external_files_not_committed": True,
            "previously_blocked_m12a_sources_not_revisited": True,
        },
        "sources": sources,
        "limitations": [
            "Assessment is a technical/provenance audit, not legal advice; Owner/Architect retain final eligibility and disclosure decisions.",
            "License metadata reflects publisher records observed 2026-12-26; preserve attribution and recheck official terms before publication/deployment.",
            "CC BY 4.0 is compatible with commercial/adaptive use but does not guarantee competition eligibility; competition-specific terms and attribution still apply.",
        ],
    }


def build_asset_manifest(
    config: Mapping[str, Any],
    config_sha: str,
    source_checks: Mapping[str, Any],
    e10: Mapping[str, Any],
    e11: Mapping[str, Any],
    e12: Mapping[str, Any],
) -> dict[str, Any]:
    sources = {}
    for src in config["sources"]:
        sid = src["short_id"]
        verified = source_checks[sid]
        if sid == "E10":
            files = e10["files"]
        elif sid == "E11":
            files = [e11["file"]]
        else:
            files = [e12["file"]]
        sources[sid] = {
            "dataset_id": src["dataset_id"],
            "doi": src["doi"],
            "version": src["version"],
            "metadata_snapshots": verified["metadata_snapshot_files"],
            "file_count": int(verified["verified_file_count"]),
            "total_bytes": int(verified["verified_total_bytes"]),
            "all_publisher_and_local_checksums_verified": True,
            "files": files,
            "raw_files_private_ignored": True,
            "raw_files_committed": False,
        }
    total_files = int(sum(v["file_count"] for v in sources.values()))
    total_bytes = int(sum(v["total_bytes"] for v in sources.values()))
    return {
        **_base_report(config_sha),
        "manifest_status": "ALL_FILES_VERIFIED_PRIVATE_IGNORED",
        "sources": sources,
        "totals": {"files": total_files, "bytes": total_bytes},
        "git_tracking": {
            "private_storage_root": "experiments/local/m14a",
            "gitignored_by": ".gitignore: /experiments/local/",
            "raw_external_patient_level_files_committed": False,
            "archive_members_committed": False,
            "only_aggregate_metadata_and_hashes_committed": True,
        },
        "publication_checksum_notes": [
            "E10/E11 Mendeley Data public API supplies SHA-256 content hashes; all 11 files match exactly.",
            "E12 Zenodo API supplies MD5 8b99225a6bf7666cd12f9072981ae3a8; local archive matches MD5 and pinned SHA-256 b9e099c15dd5ba3ab1345e6ec66d4c0dbc95634a06f9c2ea446a0e799371c377.",
            "Zip archive extraction was performed in memory for inspection; no external archive member written outside ignored storage.",
        ],
    }


def build_schema_compatibility_report(
    config: Mapping[str, Any],
    config_sha: str,
    source_checks: Mapping[str, Any],
    e10: Mapping[str, Any],
    e11: Mapping[str, Any],
    e12: Mapping[str, Any],
    matrix_summary: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **_base_report(config_sha),
        "schema_status": "ALL_SOURCES_INSPECTED_AGGREGATE_ONLY",
        "E10_PHILA_PYROTINIB_HER2_MBC": {
            "provider_format": "10 SAS7BDAT files, two data cutoffs (20240330/20250530 for ADAE/ADCM/ADSLRS/ADTTE; 20240330 only for ADSL/ADEX)",
            "all_files_parsed_successfully_with_existing_environment": True,
            "sas_parser": "pandas 2.3.3 built-in sas7bdat parser; Chinese release text decoded via GBK (some ADCM/ADAE strings required Latin-1 byte acquisition then GBK category decoding); no new dependency installed",
            "tables": e10["tables"],
            "schema_column_names": e10["schema_column_names"],
            "key_variable_labels": e10["key_variable_labels"],
            "randomized_count": int(e10["randomized_count"]),
            "screen_failure_count": int(e10["screen_failure_count"]),
            "treatment_arm_counts_randomized": e10["treatment_arm_counts_randomized"],
            "treatment_origin_verification": e10["treatment_origin_verification"],
            "cutoff_comparison": e10["cutoff_comparison"],
            "tte_parameter_counts": e10["tte_parameter_counts"],
            "baseline_characteristics_landmark": e10["baseline_characteristics_landmark"],
            "prior_treatment_summary_landmark": e10["prior_treatment_summary_landmark"],
            "early_toxicity_summary_landmark_20250530": e10["early_toxicity_summary_landmark_20250530"],
            "early_toxicity_summary_landmark_20240330": e10["early_toxicity_summary_landmark_20240330"],
            "response_table_summary": e10["response_table_summary"],
            "temporal_role_and_leakage_assessment": {
                "baseline_safe_tables_or_columns": "ADSL baseline demographics/tumor/disease-history fields; ADCM explicit prior-history categories only; baseline columns in ADSL (AGE/BLECOG/BLWTKG/BLHTM/BLBMI/BSUMDIAM/RERPR/RHCTNY/ADJTRTFL/VISCMNY/LIVERMNY/LUNGMNY/OTHERMNY/LILUMNY/VISMN/TUMSTAGE/MHTOPGR/IDAJCCDX/AJCCDX/METDIS/MHSTAGET/MHTER/MHTPR/MHTHER2/TFIM) with temporal caveats.",
                "treatment_period_tables_or_fields": "ADEX exposure records (ASTDY 1..1800); ADAE treatment-emergent AEs (ASTDY including -32..1799; only ASTDY 0..99 subset eligible); ADCM concomitant medication rows (many days >99); ADSL treatment exposure/discontinuation columns (TRTSDT/TRTEDT/EOT*, DOSE*, AP*).",
                "post_outcome_or_leakage_fields_rejected_from_baseline_predictors": [
                    "ADTTE all PFS/MPFS/OS/DOR time-to-event outcomes",
                    "ADSL post-baseline/end-of-study/death/treatment response/treatment stop fields (EOSDT/EOSDY/EOSSTT/DCSREAS/EOT*/DCT*/TRTEDT/DOSEEDT/DXENDT/DTHDT/DTHFL/LSTALVDT/AP*EDT and treatment outcome flags)",
                    "ADSLRS best overall response/objective response/clinical benefit and all first-response/first-PD/first-new-therapy dates (F_PDDT/F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/F_ANTIDT/F_DUSTDT/L_PDELDT)",
                    "ADAE events after Day 99 and all post-baseline AE data if using baseline-only models",
                    "ADCM subsequent/post-progression therapy rows (CMCAT=后续系统性抗肿瘤治疗; rows ASTDY>99)",
                    "ADEX treatment exposure/administration",
                ],
                "accepted_shared_predictors_used_in_m14a_mapping": "Only baseline/prior-history features with documented <=Day99 temporal semantics; no post-Day99 or outcome fields.",
                "response_table_warning": "ADSLRS/ADSLRS-derived response measures are post-baseline treatment-response/outcome information and cannot be used as baseline competition predictors; early <=Day99 response subsets still source-specific only and not present in accepted competition features.",
                "ambiguous_timing_fields": "RELRANTM has unclear unit/negative value; RCULD recurrence date prior baseline; DXENDT is docetaxel stop date (post-baseline, not diagnosis); ADJUVDT/TFIM describe prior adjuvant therapy interval for subset; do not use DXENDT as baseline.",
            },
            "endpoint_and_missingness_findings": {
                "primary_cutoff_20250530_documented_progression_endpoint": "PFS investigator EVNTDESC=='疾病进展(PD)' events; death without progression EVNTDESC=='无疾病进展的死亡' retained separately and censored for documented-progression endpoint (never converted to progression); new anticancer therapy and other reasons censored.",
                "death_separable_from_documented_progression": True,
                "invalid_or_nonpositive_times_on_treatment_start_origin": "7 randomized subjects have ADT-TRTSDT+1 <=0 (all censored before/at first dose); all excluded before Day99 landmark; landmark minimum time is 101 days.",
                "all_times_positive_within_landmark": True,
            },
            "shared_feature_classification_summary": matrix_summary["by_dataset"].get("E10_PHILA_PYROTINIB_HER2_MBC"),
        },
        "E11_TDXd_REAL_WORLD_HER2_MBC": {
            "provider_format": "XLSX (3 sheets)",
            "parser": "existing stdlib zipfile+ElementTree parser (M12C utility reused); no new dependency",
            "sheets": e11["sheets"],
            "all_patients_rows": int(e11["all_patients_rows"]),
            "all_patients_columns": int(e11["all_patients_columns"]),
            "all_patients_headers": e11["all_patients_headers"],
            "unique_patient_ids": int(e11["unique_ids"]),
            "subgroup_sheets": e11["subgroup_sheets"],
            "outcome_missingness": e11["outcome_missingness"],
            "treatment_origin_and_landmark": e11["treatment_origin_and_landmark"],
            "baseline_availability": e11["baseline_availability"],
            "baseline_value_counts": e11["baseline_value_counts"],
            "temporal_role_and_leakage_assessment": {
                "baseline_safe": "All patients sheet baseline demographics/ECOG/HR/HER2/surgery/radiotherapy/site flags/prior ADC/line/regimen and T-DXd start date.",
                "treatment_period_post_baseline": "Treatment-related AE flags/severity/text, ILD, duration of T-DXd, last T-DXd date, brain/liver lesion baseline and best response (post-baseline response), last follow-up.",
                "post_outcome_leakage_rejected_from_baseline_predictors": "disease progression status/date, PFS months, best response/intracranial/intrahepatic response fields; follow-up time is outcome/censoring follow-up not baseline.",
                "integrity_warning": "One of 68 documented progression rows has Date of disease progression minus T-DXd start inconsistent with recorded PFS(months) by 2.633 months; 48/118 progression status values blank; censoring semantics undocumented.",
            },
            "shared_feature_classification_summary": matrix_summary["by_dataset"].get("E11_TDXd_REAL_WORLD_HER2_MBC"),
        },
        "E12_MARIBOR_EHR_RECURRENCE": {
            "provider_format": "ZIP archive: data/data.csv, data/README.md, 8 notebooks, data/outputs aggregate CSVs, figures",
            "parser": "Python stdlib zipfile + pandas.read_csv from in-memory bytes; no new dependency",
            "archive_inventory_file_count": int(e12["archive_inventory_file_count"]),
            "archive_files": e12["archive_files"],
            "output_file_reference_rows": e12["output_file_reference_rows"],
            "readme_summary": e12["readme_summary"],
            "dataset_rows": int(e12["dataset_rows"]),
            "dataset_columns": int(e12["dataset_columns"]),
            "columns": e12["columns"],
            "cohort_counts": e12["cohort_counts"],
            "surgery_year_summary": e12["surgery_year_summary"],
            "age_group_counts": e12["age_group_counts"],
            "baseline_feature_missingness": e12["baseline_feature_missingness"],
            "outcome_and_time_limitations": e12["outcome_and_time_limitations"],
            "temporal_role_and_leakage_assessment": {
                "baseline_safe": "Generalized baseline pathology/surgery/treatment-like fields available at/near first surgery; no exact dates and no treatment-start Day0 anchor.",
                "temporal_limitation": "Only surgery_year calendar year retained; exact dates generalized/removed; no recurrence time, last follow-up time or censoring time; cannot construct Day99 landmark or survival endpoint.",
                "post_outcome_label": "cohort is observed recurrence within institutional EHR follow-up window; non_recurrent does not mean confirmed lifetime recurrence-free.",
                "leakage_warning": "Binary recurrence cohort must not be converted to survival event with fabricated censoring time; no treatment-start origin or progression date exists.",
            },
            "shared_feature_classification_summary": matrix_summary["by_dataset"].get("E12_MARIBOR_EHR_RECURRENCE"),
        },
        "shared_feature_matrix_summary": matrix_summary,
        "shared_feature_source_semantics_policy": {
            "no_masked_code_mapping": True,
            "no_post_day99_predictors": True,
            "no_outcome_leakage_features": True,
            "different_subtypes_treatments_endpoints_not_pooled": True,
            "quantified_available_shared_features": {
                "E10_landmark_531": "4 EXACT_SEMANTIC_MATCH (ECOG baseline, weight/height/BMI) + 18 DOCUMENTED_COARSENED_MATCH rows incl age/grade/stage/site count/prior chemo/settings/TFI/toxicity; core high-availability predictors >500/531 except stage/grades/TFI.",
                "E11_landmark_complete_status_63_but_total_118": "1 EXACT_SEMANTIC_MATCH (baseline ECOG-PS) + 3 DOCUMENTED_COARSENED_MATCH (age_group, constant metastatic indicator, age x metastatic); source-specific named receptor/site/treatment variables not mask-mappable.",
                "E12_total_2064": "DOCUMENTED_COARSENED_MATCH age_group, grade ordinal, grade unknown-flag derivation; no ECOG/vitals/longitudinal/outcome time; mostly source-specific baseline pathology.",
            },
        },
    }


def build_endpoint_qualification_report(
    config: Mapping[str, Any],
    config_sha: str,
    e10: Mapping[str, Any],
    e11: Mapping[str, Any],
    e12: Mapping[str, Any],
) -> dict[str, Any]:
    p10 = e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]
    p10_sens = e10["landmark_counts"][EXPECTED_E10_SENSITIVITY]["treatment_start_TRTSDT"]
    e11_land = e11["treatment_origin_and_landmark"]
    return {
        **_base_report(config_sha),
        "qualification_status": "E10_CATEGORY_A_DIRECT_FEASIBLE_E11_E12_CATEGORY_C_AUXILIARY",
        "sources": {
            "E10_PHILA_PYROTINIB_HER2_MBC": {
                "primary_category": "A_direct_landmark_survival_candidate",
                "secondary_categories": ["B_auxiliary_survival_candidate"],
                "category_assignment": "Category A for documented investigator-assessed progression; Category B separately for composite PFS including death (original PFS semantics preserved) and OS.",
                "primary_endpoint_definition": "Documented progression event: ADTTE PARAMCD=='PFS', RSEVAL=='INVESTIGATOR', CNSR==0, EVNTDESC=='疾病进展(PD)'; time = ADT - TRTSDT + 1 days (treatment-start origin); landmark eligibility = time > 99 days; death without progression EVNTDESC=='无疾病进展的死亡' kept separate and censored at death date for documented-progression endpoint; never recoded as progression.",
                "predeclared_primary_cutoff": EXPECTED_E10_PRIMARY,
                "predeclared_sensitivity_cutoff": EXPECTED_E10_SENSITIVITY,
                "primary_cutoff_reason": "20250530 has longer follow-up (45.5 months publication) and more observed documented progression events; 20240330 (final PFS primary article cutoff) retained as locked sensitivity.",
                "landmark_waterfall_primary_20250530": [
                    {"step": "ADSL total rows", "n": int(e10["tables"]["adsl20240330.sas7bdat"]["rows"]), "excluded": 0, "reason": "all screened/registered rows in ADSL"},
                    {"step": "randomized full analysis set", "n": int(e10["randomized_count"]), "excluded": int(e10["screen_failure_count"]), "reason": "exclude non-randomized screen failures (FASFL!=Y)"},
                    {"step": "treatment-start Day-99 landmark (>99 days)", "n": int(p10["landmark_n"]), "excluded": int(p10["early_excluded_total"]), "reason": "exclude 28 documented PD, 3 death without progression, 28 censored <=Day99"},
                    {"step": "documented progression endpoint events", "n": int(p10["landmark_documented_progression_events"]), "censored_for_documented_progression": int(p10["landmark_documented_progression_censored_total"]), "death_without_progression_separate": int(p10["landmark_death_without_progression_separate"]), "other_censored": int(p10["landmark_other_censored"])},
                ],
                "landmark_counts_primary_20250530": p10,
                "landmark_counts_sensitivity_20240330": p10_sens,
                "composite_pfs_including_death_primary": {
                    "events": int(p10["landmark_composite_pfs_including_death_events"]),
                    "censored": int(p10["landmark_composite_pfs_censored"]),
                    "endpoint_semantics": "PFS includes progression or death from any cause; retained only as distinct auxiliary Category B endpoint and never relabeled as documented progression.",
                },
                "os_landmark_counts": e10["os_landmark_counts"],
                "requirements_assessment": {
                    "verified_treatment_start_origin": True,
                    "observation_and_progression_free_eligibility_past_day99": True,
                    "documented_progression_separable_from_death": True,
                    "valid_progression_censoring_times": True,
                    "sufficient_compatible_pre_landmark_predictors": True,
                    "treatment_origin_note": "Per-patient first dose TRTSDT verified for 590/590; randomization STARTDT=RANDDT all 590; TRTSDT occurs 0-6 days after RANDDT. Landmark min treatment-start time = 101 days. 7 randomized subjects with ADT-TRTSDT+1 <=0 (all censored) excluded before landmark.",
                    "pre_landmark_predictor_evidence": "Among 531 landmark patients: age 531/531, baseline ECOG 531/531, baseline weight/height/BMI 531/531 each, baseline stage 528/531, initial stage 517/531 (stage I aggregate caveat), histologic grade known 301/531 plus explicit unknown 230/531, metastatic site count 531/531, prior chemotherapy structured yes/no 531/531, prior-treatment-free interval 238/531; 4 exact + 18 coarsened shared feature rows in mapping matrix.",
                },
                "category_A_pass": True,
                "category_B_pass": True,
                "limitations": [
                    "Population is HER2-positive MBC receiving pyrotinib/trastuzumab/docetaxel in China, not HR+/HER2- ribociclib-based advanced breast cancer; source shift must be preserved.",
                    "Investigator-assessed PFS includes new anticancer therapy and missing-assessment censoring; documented progression count excludes death without progression (3 at landmark 2025; 2 at 2024).",
                    "No shared longitudinal labs/ECG/QoL/repeat ECOG; core shared predictors are mostly baseline clinical variables plus baseline vitals and prior treatment category.",
                    "TRTSDT differs from randomization by up to 6 days; official ADTTE AVAL anchored at randomization; treatment-start-relative times computed from ADT-TRTSDT+1 and verified exactly.",
                    "External performance cannot be interpreted as competition trial or combined-score performance.",
                ],
            },
            "E11_TDXd_REAL_WORLD_HER2_MBC": {
                "primary_category": "C_auxiliary_representation_or_prognostic_candidate",
                "secondary_categories": [],
                "category_assignment": "Category C; conditional Category B only if source clarifies that blank progression status means right-censored at last follow-up; currently not adequately documented for survival endpoint.",
                "endpoint_definition_observed": "disease progression(0=NO,1=YES) with PFS(months) and Date of disease progression for 68 documented progression rows; Follow-up time (months) all 118; no documented censoring definition for 48 blank status rows.",
                "eligibility_waterfall": [
                    {"step": "All patients rows", "n": 118, "excluded": 0},
                    {"step": "recorded progression status", "n": int(e11["outcome_missingness"]["recorded_status_count"]), "excluded": int(e11["outcome_missingness"]["missing_progression_status_count"]), "reason": "48 blank progression status values; not assumed censored"},
                    {"step": "complete-status landmark >99 days", "n": int(e11_land["complete_recorded_status_landmark_gt99"]["n"]), "excluded": 7, "reason": "7 documented progressions <=99 days on PFS time; 2 explicit non-progressors >99 days"},
                    {"step": "documented progression events in complete-status landmark", "n": int(e11_land["complete_recorded_status_landmark_gt99"]["documented_progression_events"]), "censored": int(e11_land["complete_recorded_status_landmark_gt99"]["censored_or_nonprogressed"])},
                ],
                "complete_recorded_status_landmark": e11_land["complete_recorded_status_landmark_gt99"],
                "illustrative_if_blank_status_assumed_censored": e11_land["illustrative_if_blank_status_assumed_censored_at_followup"],
                "requirements_assessment": {
                    "verified_treatment_start_origin": True,
                    "observation_progression_free_past_day99": "partial/conditional",
                    "documented_progression_separable_from_death": "not documented; progression status blank 48/118 and no death separation field",
                    "valid_progression_censoring_times": False,
                    "sufficient_compatible_pre_landmark_predictors": True,
                    "primary_reason_not_A": "40.7% missing progression status and ill-defined censoring; complete-status landmark only 63 patients (61 events/2 censored) with one date/PFS inconsistency; inadequate for direct survival qualification.",
                },
                "category_B_condition": "Could be reclassified B if publisher documentation confirms blank status=no progression/censored at last follow-up and resolves one PFS/date inconsistency; still small n=118 and HER2+/HER2-low T-DXd population, not direct transfer.",
                "category_C_pass": True,
                "limitations": [
                    "Retrospective single/2-centre Chinese HER2-positive/low T-DXd cohort; 118 patients.",
                    "Progression status missing for 48/118; only 2 explicit non-progressors; 1 date/PFS inconsistency; censoring semantics not documented.",
                    "No death endpoint or separate death/progression distinction; no histologic grade, stage, longitudinal ECOG, labs, QoL.",
                    "Acute treatment-specific AEs recorded as mild/severe text, not CTCAE Grade >=3 counts; named metastatic sites/receptors cannot map to masked competition codes.",
                ],
            },
            "E12_MARIBOR_EHR_RECURRENCE": {
                "primary_category": "C_auxiliary_representation_or_prognostic_candidate",
                "secondary_categories": [],
                "category_assignment": "Category C; not suitable for Category A/B survival endpoint because recurrence time and censoring/last-follow-up times are absent; non-recurrent is not confirmed lifetime non-recurrence.",
                "eligibility_waterfall": [
                    {"step": "public dataset rows", "n": 2064, "excluded": 0},
                    {"step": "recurrent cohort", "n": int(e12["cohort_counts"].get("recurrent", 0)), "excluded": 0},
                    {"step": "non-recurrent cohort (no observed recurrence)", "n": int(e12["cohort_counts"].get("non_recurrent", 0)), "excluded": 0},
                    {"step": "patients with verified survival/progression/censoring time", "n": 0, "excluded": 2064, "reason": "no recurrence time, last follow-up time or treatment start date exists; only surgery calendar year"},
                ],
                "requirements_assessment": {
                    "verified_treatment_start_origin": False,
                    "observation_progression_free_past_day99": False,
                    "documented_progression_separable_from_death": False,
                    "valid_progression_censoring_times": False,
                    "sufficient_compatible_pre_landmark_predictors": "partial: baseline pathology variables exist but no ECOG/vitals/treatment history; no survival time",
                },
                "category_C_pass": True,
                "limitations": [
                    "Early surgical breast cancer cohort (2014-2025 surgery years) not metastatic advanced-treatment cohort; only calendar year retained; no exact dates or event/censoring time.",
                    "Observed recurrence cohort label (115/2064) is not time-to-recurrence; non-recurrent patients lack confirmed lifetime recurrence-free status and cannot be assigned artificial censoring times.",
                    "Named receptor/treatment variables cannot map to masked competition RECSTATUS/PriorMED codes; no ECOG/vitals/labs.",
                    "Source useful only as auxiliary baseline representation/prognostic feature context, not survival transfer without external time-to-event data.",
                ],
            },
        },
        "overall_stop_condition": "M14A_DIRECT_TRANSFER_FEASIBLE",
        "overall_reason": "E10 satisfies Category A direct landmark survival requirements with 531 landmark patients and 399 documented progression events (primary 20250530) plus 4 exact and multiple coarsened shared predictors; E11/E12 remain Category C auxiliary sources with documented outcome/timing limitations.",
        "no_training_or_performance_claim": True,
        "limitations": [
            "Endpoint qualification is based solely on aggregate feasibility inspection; no predictive model was trained or evaluated.",
            "External endpoints retain their original treatment/population/measurement semantics and are not competition trial performance or official combined score.",
            "Do not pool E10/E11/E12 with different cancer subtypes, treatments, progression definitions or censoring mechanisms into one undifferentiated training set.",
        ],
    }


def build_m14b_protocol(
    config: Mapping[str, Any],
    config_sha: str,
    e10: Mapping[str, Any],
) -> dict[str, Any]:
    p10 = e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]
    return {
        **_base_report(config_sha),
        "proposal_status": "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED",
        "proposal_scope": "Bounded future M14B experimental proposal only; no training, fine-tuning, evaluation, notebook generation, submission, confirmation access or full-data refit authorized in M14A.",
        "required_authorization": "Architect review and separate Owner milestone authorization before any M14B execution.",
        "primary_external_source": {
            "dataset_id": "E10_PHILA_PYROTINIB_HER2_MBC",
            "predeclared_primary_cutoff": EXPECTED_E10_PRIMARY,
            "predeclared_sensitivity_cutoff": EXPECTED_E10_SENSITIVITY,
            "primary_endpoint": "Documented investigator-assessed progression event; death without progression tracked separately and censored for documented-progression endpoint; never recode death as progression.",
            "secondary_auxiliary_endpoints": ["composite PFS including death (original PFS semantics retained separately)", "overall survival (original semantics retained separately)"],
            "landmark_origin": "TRTSDT treatment start; landmark Day 99; primary landmark cohort n=531; documented progression events=399 primary 20250530 (375 sensitivity 20240330).",
            "source_only_internal_validation": "Predeclare 5-fold patient-level stratified internal CV of E10 (seed 4201; strata event status x observed progression time bins) plus deterministic site-grouped holdout (20% of SITEID sites by fixed hashed site key) for external-source model selection and source-level generalization; no registry outcomes used for source model fitting/selection.",
            "source_level_holdout_statement": "E10 is a source-level external dataset separate from the registry; no patient-level linkage or cross-source matching. Registry evaluation uses only frozen M3 development partitions; E10 validation folds never overlap or inform registry folds.",
            "source_specific_features_and_semantics": "Preserve E10 trial treatment arm (pyrotinib vs placebo plus trastuzumab/docetaxel), HER2-positive MBC population, investigator PFS censoring rules, and treatment-specific toxicity separately; do not pool with registry treatment or E11/E12.",
        },
        "optional_auxiliary_sources": {
            "E11_TDXd_REAL_WORLD_HER2_MBC": {"status": "OPTIONAL_CATEGORY_C_ONLY_NOT_PRIMARY_SURVIVAL_TRAINING_UNTIL_OUTCOME_SEMANTICS_CLARIFIED", "allowed_use_if_separately_authorized": "Source-specific auxiliary representation/prognostic baseline feature branch only; no survival target, no censoring assumption, no external upload."},
            "E12_MARIBOR_EHR_RECURRENCE": {"status": "OPTIONAL_CATEGORY_C_ONLY_AUXILIARY_REPRESENTATION", "allowed_use_if_separately_authorized": "Representation/prognostic baseline feature context only; no survival target; non-recurrent patients not treated as confirmed lifetime recurrence-free and no fabricated censoring time."},
        },
        "shared_reduced_representation_v1": {
            "name": "M14B_SHARED_REDUCED_CLINICAL_V1",
            "purpose": "Matched representation for all registry controls and external transfer candidates; derived strictly from accepted Novartis manifests and documented coarsened mappings; no masked code identity mapping.",
            "features": [
                {"name": "age_group", "competition_source": "AGEGROUP ordinal 1-5", "external_e10_mapping": "AGE coarsened to <50/50-<60/60-<70/70-<80/>=80", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "531/531"},
                {"name": "ecog_baseline", "competition_source": "ECOG at baseline <=Day0", "external_e10_mapping": "BLECOG", "classification": "EXACT_SEMANTIC_MATCH", "e10_landmark_available": "531/531"},
                {"name": "histologic_grade_ordinal", "competition_source": "HISTGRAD 1-4 / unknown", "external_e10_mapping": "MHTOPGR I/II/III -> 1/2/3, unknown missing", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "301/531 known + 230/531 explicit unknown"},
                {"name": "histologic_grade_unknown", "competition_source": "HISTGRAD==99 flag", "external_e10_mapping": "MHTOPGR unknown flag", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "531/531"},
                {"name": "stage_baseline_iv_binary", "competition_source": "STAGEBSL==8 (IV) vs <8 coarsening", "external_e10_mapping": "AJCCDX=='IV' vs non-IV; stage I aggregate caveat", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "528/531"},
                {"name": "metastatic_site_count", "competition_source": "sum METALOC1-6 masked slots", "external_e10_mapping": "VISMN count 0-8; count concept only, no site identity mapping", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "531/531"},
                {"name": "vs_weight_baseline", "competition_source": "VS WEIGHT baseline", "external_e10_mapping": "BLWTKG kg", "classification": "EXACT_SEMANTIC_MATCH", "e10_landmark_available": "531/531"},
                {"name": "vs_height_baseline", "competition_source": "VS HEIGHT baseline cm", "external_e10_mapping": "BLHTM metres * 100", "classification": "EXACT_SEMANTIC_MATCH", "e10_landmark_available": "531/531"},
                {"name": "vs_bmi_baseline", "competition_source": "VS BMI baseline", "external_e10_mapping": "BLBMI kg/m^2", "classification": "EXACT_SEMANTIC_MATCH", "e10_landmark_available": "531/531"},
                {"name": "therapy_class_chemotherapy", "competition_source": "THERAPY4 prior chemotherapy class", "external_e10_mapping": "prior adjuvant/neoadjuvant chemotherapy category from ADCM", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "531/531 (256 yes/275 no)"},
                {"name": "prior_treatment_free_interval_months", "competition_source": "PriorMED duration/recency coarsening (optional exploratory)", "external_e10_mapping": "TFIM prior-adjuvant-to-recurrence interval months; 238/531 recorded", "classification": "DOCUMENTED_COARSENED_MATCH", "e10_landmark_available": "238/531"},
            ],
            "not_in_shared_representation": [
                "named external metastatic sites/receptors cannot map to masked competition METALOC/RECSTATUS slots",
                "post-Day-99/post-outcome variables, response assessments, progression dates, end-of-study/death/treatment stop fields",
                "source-specific E10 trial arm, toxicity/AE counts, baseline BSA/target lesion sum (source-specific only if separately declared)",
                "E11/E12 source-specific baseline variables unless auxiliary branch separately authorized and mapped without masked identity inference",
            ],
            "preprocessing": "Fold-local training-only imputation/encoding/scaling fitted on each outer-training partition; never fit on validation/test/confirmation; same preprocessing contract for registry controls and transfer candidates.",
        },
        "matched_registry_controls": {
            "requirement": "Every external-transfer candidate must be compared with registry-only controls using exactly the same reduced shared representation, folds, preprocessing, estimator family/budget and evaluation metric.",
            "controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL"],
            "frozen_reference": "K03 unchanged reference on full accepted representation reported alongside but not substituted for matched reduced-feature controls.",
            "registry_data": "Only frozen 974-patient M3 development partition, 15 outer folds (5 x repeat seeds 2027/2028/2029), 3 inner folds; confirmation 172 already consumed/in K04 training and must not be reopened/rescored.",
            "no_confirmation_or_full_data_refit": True,
        },
        "proposed_experiments": [
            {
                "experiment_id": "M14B_OPTION_1_EXTERNAL_SOURCE_ONLY_PROGNOSTIC",
                "option": 1,
                "description": "Fit E10-only prognostic model on documented-progression endpoint using M14B_SHARED_REDUCED_CLINICAL_V1 with predeclared source internal CV and site holdout; report E10 c-index separately; transfer its out-of-fold/source-model score as one auxiliary feature into registry-trained survival model with matched registry-only control.",
                "external_training_validation": "E10 internal folds/site holdout only; no registry outcomes used; score frozen before registry transfer.",
                "registry_evaluation": "Frozen 974/15-fold M3 protocol only.",
                "required_controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL"],
            },
            {
                "experiment_id": "M14B_OPTION_2_TRANSFER_SCORE_AUX_FEATURE",
                "option": 2,
                "description": "Use E10-trained prognostic score (fitted on external training split only) as a single auxiliary feature in registry-trained survival models using the same reduced representation; test whether external prognosis improves registry discrimination and robustness.",
                "external_training_validation": "E10 source training folds only; score frozen; no registry labels in score fitting.",
                "registry_evaluation": "Frozen 974/15-fold M3 protocol only; compare with matched reduced registry-only controls.",
                "required_controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL"],
            },
            {
                "experiment_id": "M14B_OPTION_3_PRIOR_CENTERED_REGULARIZATION",
                "option": 3,
                "description": "Estimate external source coefficients/prior from E10 shared features (mapped to common scale) and use weak prior-centered regularization penalty centered at external prior, with registry-specific adaptation; compare against matched zero-centered/stronger regularization registry control.",
                "external_training_validation": "E10 internal validation only for prior estimation; no registry validation outcomes in prior fitting.",
                "registry_evaluation": "Frozen 974/15-fold M3 protocol only; sensitivity to prior weight predeclared.",
                "required_controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL"],
            },
            {
                "experiment_id": "M14B_OPTION_4_SHARED_REPRESENTATION_SEPARATE_OUTCOME_HEADS",
                "option": 4,
                "description": "Train shared clinical representation or shared base model with separate outcome heads: registry documented-progression head plus E10 documented-progression head (and optional E10 composite PFS/OS heads as distinct tasks); preserve separate treatment/outcome semantics and do not pool labels.",
                "external_training_validation": "Source-specific E10 internal validation for source head; registry folds only train/evaluate registry head; no cross-source patient matching.",
                "registry_evaluation": "Frozen 974/15-fold M3 protocol only; compare to matched registry-only reduced controls.",
                "required_controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL"],
            },
            {
                "experiment_id": "M14B_OPTION_5_EXTERNAL_AUXILIARY_PRETRAINING_ADAPTATION",
                "option": 5,
                "description": "Pretrain an auxiliary prognostic representation/model on E10 shared features (and optionally E11/E12 representation-only auxiliary tasks only if separately approved) without competition labels, then perform registry-only survival adaptation on frozen M3 outer-training partitions; compare to same architecture trained from scratch without external pretraining and to matched reduced controls.",
                "external_training_validation": "External source-level training/validation only; pretraining frozen before registry adaptation; no confirmation.",
                "registry_evaluation": "Frozen 974/15-fold M3 protocol only; no external performance claim.",
                "required_controls": ["REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL", "REGISTRY_ONLY_REDUCED_TREE_AFT_OR_COX_CONTROL", "SAME_ARCHITECTURE_NO_EXTERNAL_PRETRAINING_CONTROL"],
            },
        ],
        "predeclared_evaluation_and_routes": {
            "stage_a": "License/asset hash gate, schema/temporal/harmonization/leakage verification, E10 source internal CV/site holdout, synthetic fit/censoring smoke tests, deterministic checksum-verified checkpoints, resource probe <10% budget.",
            "stage_b": "Five frozen repeat-2027 M3 folds: clean registry Harrell C-index vs matched registry-only reduced control; candidate must meet clean route (>=+0.001 and >=4/5 nonnegative folds) with robustness/schedule guardrails, or robustness route (worst frozen >=+0.005 with clean >=-0.002 and schedule guardrails). No candidate passes => close negative.",
            "stage_c": "All 15 frozen M3 folds only for Stage B-qualified candidates; paired patient-level stratified bootstrap B=2000 seed=3201 fixed OOF common weights; Route A clean >=+0.003 with robustness guardrails or Route B worst frozen >=+0.005 with clean/schedule guardrails; no automatic promotion.",
            "primary_metric": "Official registry Harrell C-index via frozen M3 protocol; external E10 metrics are secondary external-source diagnostics only, never combined with registry metric, never interpreted as competition trial performance.",
            "stress_scenarios": "All 13 frozen robustness + 7 accepted schedule stresses plus source-specific sensitivity to E10 cutoff (20250530/20240330) and missingness; no outcome-driven selection.",
            "stopping": "Close branch on negative results; no extra weight/hyperparameter/feature search; no automatic promotion, deployment, notebook or submission.",
        },
        "resource_plan": {
            "cpu_only": True, "max_workers": 1, "max_total_compute_threads": 4,
            "memory_target_gib": 2.0, "hard_memory_ceiling_gib": 10.0,
            "initial_wall_budget_seconds": 7200, "checkpointing": "checksum-verified resumable per-fold checkpoints under ignored private storage",
            "no_gpu": True, "no_new_dependencies": True, "no_kaggle_install_dependencies": True,
        },
        "safety_and_compliance_gates": {
            "no_model_training_in_m14a": True,
            "no_confirmation_partition_reopening": True,
            "no_hidden_test_access": True,
            "no_full_data_refit": True,
            "no_patient_identification_or_cross_source_matching": True,
            "no_masked_code_identity_inference": True,
            "no_external_raw_data_committed_or_uploaded": True,
            "no_public_leaderboard_optimization": True,
            "source_treatment_and_outcome_semantics_preserved": True,
            "external_performance_never_claimed_as_competition_trial_performance": True,
        },
        "expected_provenance": "If authorized, M14B must lock its own config SHA-256, candidate panel, sources/cutoffs, split/seed protocol, feature mapping and provenance, checkpoint checksums and aggregate-only reports; await separate Owner authorization.",
    }


def build_markdown_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    source_checks: Mapping[str, Any],
    e10: Mapping[str, Any],
    e11: Mapping[str, Any],
    e12: Mapping[str, Any],
    registry: Mapping[str, Any],
    license_report: Mapping[str, Any],
    asset_manifest: Mapping[str, Any],
    schema: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    matrix_summary: Mapping[str, Any],
    protocol: Mapping[str, Any],
    runtime_seconds: float,
    runtime_peak_rss_kib: int,
) -> str:
    p25 = e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]
    p24 = e10["landmark_counts"][EXPECTED_E10_SENSITIVITY]["treatment_start_TRTSDT"]
    L: list[str] = []
    L.append("# M14A — Independent External Cohort Acquisition and Transfer Learning Feasibility")
    L.append("")
    L.append(f"Date: {REPORT_DATE} | Milestone: M14A | Status: **COMPLETE locally — bounded private feasibility inspection only (no model training)**")
    L.append("")
    L.append(f"- Starting checkpoint: `{config['starting_checkpoint']}`")
    L.append(f"- Locked config: `configs/m14a_external_transfer_feasibility.json` SHA-256 `{config_sha}`")
    L.append("- Stop condition: **`M14A_DIRECT_TRANSFER_FEASIBLE`**")
    L.append("- CPU-only; no GPU/CUDA, no new dependencies, no predictive model training/evaluation, no confirmation or hidden-test access, no full-data refit, no notebook generation/execution, no submission, no provider/organizer contact, no public disclosure, no additional agreement accepted, no patient linkage/re-identification. K03 and K04.1a remain immutable.")
    L.append("")
    L.append("## 1. Compliance, license, access and independence gates")
    L.append("")
    L.append("All three Owner-authorized sources E10–E12 passed source-specific metadata/license/access/independence gates before any private feasibility file inspection; previously blocked M12A external sources were not revisited.")
    L.append("")
    L.append("| Source | DOI/version | License | Access | File count / bytes | Gate |")
    L.append("|---|---|---|---|---:|---|")
    for src in config["sources"]:
        sid = src["short_id"]
        v = source_checks[sid]
        L.append(f"| `{src['dataset_id']}` | `{src['doi']}` v{src['version']} | {src['license_name']} | public open, no account/agreement | {v['verified_file_count']} / {v['verified_total_bytes']} | PASS |")
    L.append("")
    L.append("- CC BY 4.0 permits sharing, adaptation and commercial use with attribution; attribution notices and competition disclosure/license obligations are recorded in `reports/m14a_license_and_independence_assessment.json` and `reports/m14a_external_dataset_registry.json`.")
    L.append("- Public APIs and file downloads required no login, click-wrap acceptance, provider contact or additional agreement; no raw patient-level external files are committed, only aggregate metadata/hashes.")
    L.append("- Source-level independence: E10 (Chinese PHILA phase III sponsor Jiangsu Hengrui; HER2+ MBC pyrotinib/trastuzumab/docetaxel), E11 (Zhejiang hospitals HER2+/HER2-low MBC T-DXd retrospective), E12 (Slovenian single-institution early breast cancer surgical EHR) are distinct from the Novartis competition registry/interventional trial; no patient-level linkage or hidden-cohort matching attempted.")
    L.append("")
    L.append("## 2. Acquired assets and integrity verification")
    L.append("")
    L.append(f"- Total verified private files: **{asset_manifest['totals']['files']}**; total bytes **{asset_manifest['totals']['bytes']}**; stored only under ignored `experiments/local/m14a/`.")
    L.append("- Publisher checksums (Mendeley SHA-256 for 11 files; Zenodo MD5 for `data.zip`) and local SHA-256/MD5 matched 100%; metadata snapshots retained locally only.")
    L.append("- E10: 10 SAS7BDAT files (ADSL, ADTTE 2024/2025, ADSLRS 2024/2025, ADAE 2024/2025, ADCM 2024/2025, ADEX); parsed with pandas 2.3.3 native SAS reader; no dependency blocker.")
    L.append("- E11: `data.xlsx` 37,156 B, 3 sheets (`All patients` 118×30, `Brain metastases` 43×5, `Liver metastases` 50×5); parsed with existing stdlib XLSX parser; subgroup IDs all overlap main cohort.")
    L.append("- E12: `data.zip` 858,779 B; 25 archive files including `data/data.csv` 2,064×39, README, notebooks and aggregate outputs; no dependency blocker.")
    L.append("")
    L.append("## 3. Source-specific schema, temporal integrity and harmonization findings")
    L.append("")
    L.append("### E10 — PHILA phase III randomized trial (highest priority; Category A direct)")
    L.append(f"- ADSL: 798 rows / 300 columns; 590 randomized full-analysis subjects (297 pyrotinib, 293 placebo) and 208 excluded non-randomized screen failures. ADTTE: 3,410 rows / 590 subjects (PFS, MPFS, OS, DOR across assessors); ADSLRS response table post-baseline/outcome-derived; ADAE/ADCM/ADEX treatment-period/post-outcome tables with baseline prior-history exceptions.")
    L.append("- Treatment start: per-patient TRTSDT verified 590/590; randomization STARTDT=RANDDT all 590; TRTSDT delay after randomization 0–6 days (325/246/14/4/1 for 0/1/2/3/6 days); ADT time formula matches AVAL*30.4375 to ~2e-13 days; treatment-start-relative Day-99 landmark computed directly from TRTSDT.")
    L.append("- Outcome separation verified: investigator PFS `EVNTDESC='疾病进展(PD)'` vs `'无疾病进展的死亡'` separately recorded; death is never recoded as progression. Censoring includes new anticancer therapy, missing assessments, ongoing follow-up and study termination. 2025 cutoff has more mature follow-up (399 vs 375 documented progression events in landmark; OS deaths 186 vs 146).")
    L.append("- Rejected as baseline predictors: all ADTTE outcomes; ADSLRS response/outcome dates (F_PDDT/F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/F_ANTIDT/F_DUSTDT/L_PDELDT); ADSL end-of-study/death/treatment-stop fields; ADEX exposure; ADAE/ADCM post-Day99 and treatment-period fields. Ambiguous dates rejected: `RELRANTM` unit/negative value not equivalent to STAGEINITDAY; `RCULD` prior recurrence; `DXENDT` is docetaxel stop (post-baseline, not diagnosis).")
    L.append("- Shared pre-landmark harmonization (531 landmark): age group (531), ECOG baseline (531, exact), histologic grade known (301) + explicit unknown (230), baseline AJCC stage (528; stage I aggregate caveat), initial stage (517), metastatic site count (531; count only, no masked site identity mapping), weight/height/BMI (531 exact after height unit conversion), prior chemotherapy category (531; 256 yes), prior treatment-free interval TFIM (238). Prior endocrine captured only as free-text drugs without standardized SERD/NSAI/SAI class; prior radiotherapy/surgery history tables absent; repeat ECOG/vitals/labs/QoL/ECG absent. Early Grade≥3 AE count through Day99 available (429/531 subjects; 1,501 events) but treatment-specific and not a deployed K03/K04 shared feature.")
    L.append("- Source-specific treatment differences preserved: HER2-positive MBC, pyrotinib/trastuzumab/docetaxel vs competition ribociclib-based advanced breast cancer; no pooling/relabeling.")
    L.append("")
    L.append("### E11 — T-DXd real-world observational cohort (Category C auxiliary representation/prognostic)")
    L.append("- Workbook: 118 mBC patients (61 HER2-positive/57 HER2-low), baseline age/ECOG (only 1–2)/HR/HER2/named sites/surgery/radiotherapy/prior anti-HER2 ADC/line/regimen; treatment-start T-DXd dates all 118; follow-up time all 118 (98 >Day99).")
    L.append("- Outcome integrity limitation: progression status recorded only 70/118 (68 documented progression yes, 2 explicit no, 48 blank = 40.68%); PFS/date only for 68 progressors; 7 progressions ≤Day99 days; 1 of 68 date-vs-PFS inconsistency (2.633 months); 48 blanks not assumed censored. Complete-status Day99 landmark = 63 (61 events, 2 censored), insufficient/fragile; illustrative only if blanks assumed censored gives 94 (61 events/33 censored), unverified and not used for qualification.")
    L.append("- Rejected as baseline: progression/PFS/dates, follow-up/last date, response measurements (brain/liver baseline/best response), T-DXd treatment duration, treatment-related AEs/ILD (post-baseline; mild/severe text not CTCAE Grade≥3 count). Named metastatic sites/receptors/treatments not mapped to masked competition codes.")
    L.append("")
    L.append("### E12 — Maribor EHR recurrence dataset (Category C auxiliary representation/prognostic)")
    L.append("- 2,064 surgical breast cancer patients, 39 columns: 115 recurrent (5.6%) / 1,949 non-recurrent (94.4%); surgery years 2014–2025 only; exact dates/direct identifiers removed/generalized; README explicitly warns non-recurrent does not mean confirmed lifetime recurrence-free and prohibits re-identification.")
    L.append("- Endpoint/timing blocker: no recurrence time, no last-follow-up/censoring time, no treatment-start date, no death separation; binary recurrence cohort cannot be converted to survival event or artificial censoring time. Baseline pathology features exist (age group exact-bin coarsened match, grade G1–G3, named ER/PR/HER2, tumor size, nodes, therapy types, radiotherapy context, T/N/M mostly incomplete) but no ECOG/vitals/longitudinal data; useful only as Category C auxiliary representation/prognostic context.")
    L.append("")
    L.append("## 4. Shared-feature matrix")
    L.append("")
    L.append(f"- `reports/m14a_shared_feature_matrix.csv`: **{matrix_summary['total_rows']} rows** across all 146 accepted `F_SHARED_TRANSFER_V2` features (covers COMPACT 30 raw features too) plus 16 selected accepted M12C toxicity/prior/history representatives, for E10/E11/E12.")
    L.append("- Classification counts by source: " + "; ".join(f"`{k}`: " + ", ".join(f"{c}={n}" for c, n in sorted(v["by_classification"].items())) for k, v in matrix_summary["by_dataset"].items()))
    L.append("- Masked competition METALOC/RECSTATUS/PriorMED/MedDRA/ATC codes are never mapped to named external variables; post-Day99 and outcome/response fields excluded from pre-landmark predictors; treatment/outcome semantics kept separate across sources.")
    L.append("")
    L.append("## 5. Endpoint qualification and actual eligible counts")
    L.append("")
    L.append("| Source | Primary qualification | Key eligible counts |")
    L.append("|---|---|---|")
    L.append(f"| E10 | **Category A direct landmark survival** (+ Category B auxiliary PFS/OS) | 798 ADSL → 590 randomized → 531 Day-99 landmark → **399 documented PD events** primary 20250530 (375 sensitivity 20240330); 132 censored for documented-progression endpoint incl 3 death-without-progression separate; composite PFS incl death 402 events/129 censored; 2024 cutoff 375/156 with 2 death separate. |")
    L.append(f"| E11 | Category C auxiliary representation/prognostic | 118 → 70 recorded status (68 PD/2 no) → 63 complete-status landmark (61 PD events/2 censored); 48 blank status (40.68%); conditional B only if publisher clarifies blank=censored; not primary survival training. |")
    L.append(f"| E12 | Category C auxiliary representation/prognostic | 2,064 (115 recurrent/1,949 non-recurrent); **0 patients with verified survival/censoring time**; no A/B qualification. |")
    L.append("")
    L.append("- E10 landmark waterfall primary 20250530: excluded 59 before/on Day99 (28 documented PD, 3 death without PD, 28 censored); minimum treatment-start-relative landmark time 101 days. 7 randomized subjects with nonpositive treatment-start times were all early censored and excluded before landmark.")
    L.append("- Death-without-progression policy: preserved separately, censored for documented-progression endpoint; never recoded as progression; composite PFS retained only as distinct auxiliary Category B endpoint.")
    L.append("")
    L.append("## 6. Proposed M14B transfer-learning protocol (prepared only; NOT executed)")
    L.append("")
    L.append("- Proposal status: **`PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED`**; no model training/fine-tuning/evaluation occurred in M14A.")
    L.append("- Primary source E10 (20250530 documented progression; 20240330 sensitivity; composite PFS/OS separate auxiliary settings); optional E11/E12 Category C representation/prognostic branches only if separately authorized.")
    L.append("- Shared reduced representation: age_group, ecog_baseline, histologic_grade_ordinal/unknown, stage_baseline_iv_binary, metastatic_site_count, baseline weight/height/BMI, prior chemotherapy category, optional treatment-free interval; all mappings explicit and masked codes unmapped. Every transfer candidate has matched registry-only controls on the same reduced representation.")
    L.append("- Five proposed experimental families: external-source-only prognostic model; transfer score as auxiliary registry feature; prior-centered regularization; shared representation with source-specific separate outcome heads; auxiliary-task pretraining + registry-only adaptation. All evaluated on frozen 974-patient M3 development partition / 15 folds; confirmation 172 never reopened; paired bootstrap B=2000 seed=3201; no external metric treated as competition trial performance.")
    L.append("- Detailed protocol, candidate designs, gates, controls, source internal CV/site holdout and resource constraints in `reports/m14b_proposed_transfer_protocol.json`.")
    L.append("")
    L.append("## 7. Resources, verification and decision")
    L.append("")
    L.append(f"- Fresh CPU-only feasibility inspection wall `{runtime_seconds:.2f} s` (within 7200 s budget), process peak RSS `{runtime_peak_rss_kib} KiB` (~{runtime_peak_rss_kib/1048576:.3f} GiB; target 2 GiB/hard 10 GiB), no GPU/CUDA, no new dependencies; Python 3.13.7/numpy 2.5.5/pandas 2.3.3/scipy 1.18.1/xgboost 3.5.0.")
    L.append("- Protected historical evidence/raw CSVs verified unchanged; all external raw files remain ignored under `experiments/local/m14a/`; committed M14A reports are aggregate-only with no patient identifiers.")
    L.append("- **Stop condition: `M14A_DIRECT_TRANSFER_FEASIBLE`**")
    L.append("- Recommendation: Architect review of E10 direct feasibility and the proposed M14B protocol; separate Owner authorization required before any external-data training/pretraining. Do not automatically promote, generate notebook, refit full 1,146 patients, reopen confirmation or submit.")
    L.append("")
    return "\n".join(L)


def _peak_rss_kib() -> int:
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m14a_feasibility(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m14a_external_transfer_feasibility.json",
    local_root: Path | str = "experiments/local/m14a",
    reports_dir: Path | str | None = None,
    offline: bool = True,
) -> dict[str, Any]:
    start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m14a_config(cfg_path)
    protected = verify_protected_evidence(root, config)
    local = Path(local_root) if Path(local_root).is_absolute() else root / local_root
    if not local.is_dir():
        raise M14AFeasibilityError(f"Private external-data directory missing: {local}")
    source_checks = verify_source_metadata_and_files(config, local, offline=offline)
    e10 = inspect_e10(local, config)
    e11 = inspect_e11(local, config)
    e12 = inspect_e12(local, config)
    # Validate manifest hashes before mapping.
    fm = config["feature_mapping_contract"]["accepted_manifests"]
    m5_path = root / fm["m5_feature_space_manifest_path"]
    m12c_path = root / fm["m12c_feature_manifest_path"]
    if sha256_file(m5_path) != fm["m5_feature_space_manifest_sha256"]:
        raise M14ADataIntegrityError("M5 feature manifest hash mismatch")
    if sha256_file(m12c_path) != fm["m12c_feature_manifest_sha256"]:
        raise M14ADataIntegrityError("M12C feature manifest hash mismatch")
    m5_manifest = json.loads(m5_path.read_text(encoding="utf-8"))
    m12c_manifest = json.loads(m12c_path.read_text(encoding="utf-8"))
    matrix_rows = build_shared_feature_matrix(config, m5_manifest, m12c_manifest)
    matrix_summary = feature_matrix_summary(matrix_rows)
    reports_path = root / "reports" if reports_dir is None else Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    registry = build_registry_report(config, config_sha, source_checks, e10, e11, e12)
    license_report = build_license_report(config, config_sha, source_checks)
    asset_manifest = build_asset_manifest(config, config_sha, source_checks, e10, e11, e12)
    schema = build_schema_compatibility_report(config, config_sha, source_checks, e10, e11, e12, matrix_summary)
    endpoint = build_endpoint_qualification_report(config, config_sha, e10, e11, e12)
    protocol = build_m14b_protocol(config, config_sha, e10)
    # Verify computed stop condition is consistent with predeclared categories.
    e10_cat = endpoint["sources"]["E10_PHILA_PYROTINIB_HER2_MBC"]["primary_category"]
    e11_cat = endpoint["sources"]["E11_TDXd_REAL_WORLD_HER2_MBC"]["primary_category"]
    e12_cat = endpoint["sources"]["E12_MARIBOR_EHR_RECURRENCE"]["primary_category"]
    if e10_cat == "A_direct_landmark_survival_candidate":
        stop_condition = "M14A_DIRECT_TRANSFER_FEASIBLE"
    elif e10_cat == "B_auxiliary_survival_candidate" or e11_cat == "B_auxiliary_survival_candidate":
        stop_condition = "M14A_AUXILIARY_TRANSFER_FEASIBLE"
    elif e10_cat == "C_auxiliary_representation_or_prognostic_candidate" or e11_cat == "C_auxiliary_representation_or_prognostic_candidate" or e12_cat == "C_auxiliary_representation_or_prognostic_candidate":
        stop_condition = "M14A_AUXILIARY_TRANSFER_FEASIBLE"
    else:
        stop_condition = "M14A_NO_COMPATIBLE_EXTERNAL_COHORT"
    if stop_condition not in ALLOWED_STOP_CONDITIONS:
        raise M14AFeasibilityError(f"Invalid computed stop condition: {stop_condition}")
    endpoint["overall_stop_condition"] = stop_condition
    registry["overall_recommendation"]["stop_condition"] = stop_condition
    protocol["recommended_stop_condition_reference"] = stop_condition
    runtime_seconds = float(time.perf_counter() - start)
    runtime_peak_rss_kib = int(_peak_rss_kib())
    markdown = build_markdown_report(
        config=config, config_sha=config_sha, source_checks=source_checks,
        e10=e10, e11=e11, e12=e12, registry=registry, license_report=license_report,
        asset_manifest=asset_manifest, schema=schema, endpoint=endpoint,
        matrix_summary=matrix_summary, protocol=protocol,
        runtime_seconds=runtime_seconds, runtime_peak_rss_kib=runtime_peak_rss_kib,
    )
    outputs = {
        "m14a_external_dataset_registry.json": registry,
        "m14a_license_and_independence_assessment.json": license_report,
        "m14a_asset_manifest.json": asset_manifest,
        "m14a_schema_compatibility.json": schema,
        "m14a_endpoint_qualification.json": endpoint,
        "m14b_proposed_transfer_protocol.json": protocol,
    }
    for name, payload in outputs.items():
        _atomic_write_json(reports_path / name, payload)
    matrix_path = reports_path / "m14a_shared_feature_matrix.csv"
    write_matrix_csv(matrix_path, matrix_rows)
    _atomic_write_text(reports_path / "M14A_external_cohort_transfer_feasibility.md", markdown)
    # Verify deliverables exist and are canonical/aggregate-only.
    for rel in config["expected_deliverables"]:
        p = root / rel if reports_dir is None else (root / rel if rel.startswith("configs/") else reports_path / Path(rel).name)
        if not p.is_file():
            raise M14AFeasibilityError(f"Missing M14A deliverable: {rel}")
    file_hashes = {}
    for rel in config["expected_deliverables"]:
        p = root / rel if reports_dir is None else (root / rel if rel.startswith("configs/") else reports_path / Path(rel).name)
        file_hashes[rel] = sha256_file(p)
    return {
        "milestone": M14A_MILESTONE,
        "status": "COMPLETE_LOCALLY",
        "stop_condition": stop_condition,
        "config_sha256": config_sha,
        "deliverable_sha256": file_hashes,
        "protected_evidence": protected,
        "runtime_seconds": runtime_seconds,
        "peak_rss_kib": runtime_peak_rss_kib,
        "qualified_sources": {
            "E10": endpoint["sources"]["E10_PHILA_PYROTINIB_HER2_MBC"]["primary_category"],
            "E11": endpoint["sources"]["E11_TDXd_REAL_WORLD_HER2_MBC"]["primary_category"],
            "E12": endpoint["sources"]["E12_MARIBOR_EHR_RECURRENCE"]["primary_category"],
        },
        "e10_landmark_primary": {
            "cutoff": EXPECTED_E10_PRIMARY,
            "n": int(e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]["landmark_n"]),
            "documented_progression_events": int(e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]["landmark_documented_progression_events"]),
            "documented_progression_censored": int(e10["landmark_counts"][EXPECTED_E10_PRIMARY]["treatment_start_TRTSDT"]["landmark_documented_progression_censored_total"]),
        },
        "shared_feature_matrix_rows": len(matrix_rows),
        "shared_feature_matrix_summary": matrix_summary,
        "m14b_protocol_status": protocol["proposal_status"],
        "no_model_training_performed": True,
        "no_patient_ids_in_reports": True,
    }


def acquisition_plan_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return public acquisition metadata used by the feasibility script.

    Kept separate from committed aggregate reports; contains no patient data.
    """
    return {
        "offline_metadata_root": "experiments/local/m14a/metadata",
        "offline_raw_root": "experiments/local/m14a",
        "sources": [
            {
                "short_id": s["short_id"],
                "source_url": s["source_url"],
                "doi": s["doi"],
                "license_name": s["license_name"],
                "files": s["expected_files"],
            }
            for s in config["sources"]
        ],
    }
