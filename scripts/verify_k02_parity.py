#!/usr/bin/env python3
"""Execute local K02 pipeline and generated notebook and write parity evidence."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.modeling.m5_runner import _atomic_write_json

from novartis_pfs.deployment.k02_parity import run_k02_local_notebook_parity


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parity = run_k02_local_notebook_parity(
        data_root=root / "data",
        config_path=root / "configs" / "k02_calibration.json",
        notebook_path=root / "notebooks" / "k02_xgb_aft_ecog.ipynb",
        provenance_path=root / "reports" / "k02_notebook_provenance.json",
        m3_config_path=root / "configs" / "m3_validation.json",
    )
    _atomic_write_json(root / "reports" / "k02_local_notebook_parity.json", parity)
    comp = parity["pairwise_comparisons"][
        "authoritative_local_vs_generated_k02_notebook"
    ]
    synth = parity["synthetic_fixture_parity"]["pairwise_comparisons"][
        "authoritative_local_vs_generated_k02_notebook"
    ]
    print(
        "K02 local-vs-notebook parity complete: "
        f"status={parity['parity_status']}; "
        f"pair_passes={comp['pair_passes']}; "
        f"raw_max_diff={comp['feature_parity']['raw_feature_values_max_abs_diff']}; "
        f"encoded_max_diff={comp['feature_parity']['encoded_feature_values_max_abs_diff']}; "
        f"target_bounds_equal={comp['target_bound_parity']['target_bounds_equal']}; "
        f"rounds_equal={comp['model_parity']['booster_rounds_equal']}; "
        f"structure_hash_equal={comp['model_parity']['model_structure_sha256_equal']}; "
        f"pred_max_diff={comp['prediction_parity']['prediction_max_abs_diff']}; "
        f"rank_identical={comp['prediction_parity']['prediction_rank_identical']}; "
        f"negative_predictions={comp['prediction_parity']['negative_prediction_count_left']}; "
        f"synthetic_max_diff={synth['prediction_max_abs_diff']}; "
        f"deterministic_regen={parity['deterministic_regeneration']['matches_committed_notebook']}"
    )
    return 0 if parity["parity_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
