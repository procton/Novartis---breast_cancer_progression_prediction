#!/usr/bin/env python3
"""Execute K01 notebook locally and write local-vs-notebook parity evidence."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.modeling.m5_runner import _atomic_write_json

from novartis_pfs.deployment.k01_parity import run_k01_local_notebook_parity


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parity = run_k01_local_notebook_parity(
        data_root=root / "data",
        config_path=root / "configs" / "k01_calibration.json",
        notebook_path=root / "notebooks" / "k01_ecog_calibration.ipynb",
        provenance_path=root / "reports" / "k01_notebook_provenance.json",
        m3_config_path=root / "configs" / "m3_validation.json",
    )
    _atomic_write_json(root / "reports" / "k01_local_notebook_parity.json", parity)
    print(
        "K01 parity complete: "
        f"status={parity['parity_status']}; "
        f"raw_max_diff={parity['feature_parity']['raw_feature_values_max_abs_diff']}; "
        f"encoded_max_diff={parity['feature_parity']['encoded_feature_values_max_abs_diff']}; "
        f"pred_max_diff={parity['prediction_parity']['prediction_max_abs_diff']}; "
        f"rank_identical={parity['prediction_parity']['prediction_rank_identical']}; "
        f"synthetic_max_diff={parity['synthetic_fixture_parity']['prediction_max_abs_diff_local_vs_notebook']}"
    )
    return 0 if parity["parity_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
