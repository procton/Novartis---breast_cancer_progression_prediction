#!/usr/bin/env python3
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from novartis_pfs.m25.protected import run_protected_audit


def main() -> int:
    report = run_protected_audit(ROOT)
    out = ROOT / "reports/k05_protected_evidence_audit.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "protected_tracked_files_verified": report["protected_tracked_files_verified"], "raw_csv_files_verified": report["raw_csv_files_verified"], "changed_protected": report["protected_tracked_files_changed"]}, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
