#!/usr/bin/env python3
"""Execute K01.2, K01.1 and local pipelines and write three-way parity evidence."""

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
    new_vs_local = parity["pairwise_comparisons"]["authoritative_local_vs_new_k01_2"]
    new_vs_prev = parity["pairwise_comparisons"]["previous_k01_1_vs_new_k01_2"]
    synth_new = parity["synthetic_fixture_parity"]["pairwise_comparisons"][
        "authoritative_local_vs_new_k01_2"
    ]
    print(
        "K01.2 three-way parity complete: "
        f"status={parity['parity_status']}; "
        f"new_vs_local_primary={new_vs_local['pair_passes']}; "
        f"new_vs_k01_1_primary={new_vs_prev['pair_passes']}; "
        f"raw_max_diff={new_vs_local['feature_parity']['raw_feature_values_max_abs_diff']}; "
        f"encoded_max_diff={new_vs_local['feature_parity']['encoded_feature_values_max_abs_diff']}; "
        f"pred_max_diff={new_vs_local['prediction_parity']['prediction_max_abs_diff']}; "
        f"rank_identical={new_vs_local['prediction_parity']['prediction_rank_identical']}; "
        f"synthetic_max_diff={synth_new['prediction_max_abs_diff']}"
    )
    return 0 if parity["parity_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
