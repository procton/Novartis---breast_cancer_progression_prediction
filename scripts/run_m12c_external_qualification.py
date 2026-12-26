#!/usr/bin/env python3
"""Reverify public E03 metadata/license, acquire only the CC0 public file if needed,
and write aggregate-only M12C.0 qualification/compatibility reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from novartis_pfs.m12c.external import (
    E03_API_ARTICLE_URL,
    E03_API_VERSION_URL,
    E03_EXPECTED_MD5,
    E03_EXPECTED_SHA256,
    E03_PUBLIC_FILE_NAME,
    E03_PUBLIC_FILE_URL,
    build_qualification_reports,
    md5_bytes,
    sha256_bytes,
    verify_figshare_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DIR = REPO_ROOT / "experiments" / "local" / "m12c" / "e03"
LOCAL_FILE = LOCAL_DIR / E03_PUBLIC_FILE_NAME
REPORTS_DIR = REPO_ROOT / "reports"


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "novartis-pfs-local-audit"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "novartis-pfs-local-audit"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use existing verified local API/file snapshots without network")
    args = parser.parse_args()
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    art_path = LOCAL_DIR / "figshare_article_13365521.json"
    ver_path = LOCAL_DIR / "figshare_version_13365521_v1.json"
    if args.offline:
        if not art_path.is_file() or not ver_path.is_file() or not LOCAL_FILE.is_file():
            raise SystemExit("Offline qualification requires prior verified local metadata and public file snapshots")
        article = json.loads(art_path.read_text(encoding="utf-8"))
        version = json.loads(ver_path.read_text(encoding="utf-8"))
        data = LOCAL_FILE.read_bytes()
    else:
        article = _fetch_json(E03_API_ARTICLE_URL)
        version = _fetch_json(E03_API_VERSION_URL)
        verify_figshare_metadata(article, version)
        art_path.write_text(json.dumps(article, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ver_path.write_text(json.dumps(version, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if LOCAL_FILE.is_file():
            data = LOCAL_FILE.read_bytes()
            if hashlib.sha256(data).hexdigest() != E03_EXPECTED_SHA256 or md5_bytes(data) != E03_EXPECTED_MD5:
                data = _fetch_bytes(E03_PUBLIC_FILE_URL)
        else:
            data = _fetch_bytes(E03_PUBLIC_FILE_URL)
        LOCAL_FILE.write_bytes(data)
        if len(data) != 44532 or hashlib.md5(data).hexdigest() != E03_EXPECTED_MD5:
            raise SystemExit("Downloaded public E03 file failed size/MD5 verification; aborting")
    acquisition_date = datetime.now(timezone.utc).date().isoformat()
    qualification, compatibility = build_qualification_reports(
        data=data,
        article=article,
        version=version,
        acquisition_date=acquisition_date,
    )
    _atomic_json(REPORTS_DIR / "m12c_external_asset_qualification.json", qualification)
    _atomic_json(REPORTS_DIR / "m12c_external_schema_compatibility.json", compatibility)
    print(json.dumps({
        "qualification_report": "reports/m12c_external_asset_qualification.json",
        "compatibility_report": "reports/m12c_external_schema_compatibility.json",
        "file_sha256": sha256_bytes(data),
        "file_md5": md5_bytes(data),
        "size_bytes": len(data),
        "status": qualification["decision"]["lifecycle_status"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
