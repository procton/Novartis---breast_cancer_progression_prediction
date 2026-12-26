#!/usr/bin/env python3
"""Generate the M12A.1 versioned semantic-corrections erratum report."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.m12a1.semantic import build_erratum_markdown


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out = root / "reports" / "M12A_1_semantic_corrections.md"
    out.write_text(build_erratum_markdown(), encoding="utf-8")
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
