#!/usr/bin/env python3
"""Execute authoritative K04 local pipeline and generated notebook; write parity evidence."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.deployment.k04_parity import run_k04_local_notebook_parity
from novartis_pfs.modeling.m4_runner import _atomic_write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parity = run_k04_local_notebook_parity(
        data_root=root / "data",
        config_path=root / "configs" / "k04_full_data_refit.json",
        notebook_path=root / "notebooks" / "k04_full_data_three_family_ensemble.ipynb",
        provenance_path=root / "reports" / "k04_notebook_provenance.json",
    )
    _atomic_write_json(root / "reports" / "k04_local_notebook_parity.json", parity)
    comp = parity["placeholder_six_patient_comparison"]["comparison"]
    synth = parity["synthetic_fixture_parity"]["pairwise_comparisons"][
        "authoritative_local_vs_generated_k04_notebook"
    ]
    print(
        "K04 local-vs-notebook parity complete: "
        f"status={parity['parity_status']}; "
        f"placeholder_pair_passes={comp['pair_passes']}; "
        f"raw_max_diff={comp['component_training_parity']['component_a_aft_ecog']['raw_feature_values_max_abs_diff']}; "
        f"ensemble_max_diff={comp['ensemble_and_submission_parity']['ensemble_prediction_max_abs_diff']}; "
        f"rank_identical={comp['ensemble_and_submission_parity']['ensemble_prediction_rank_identical']}; "
        f"synthetic_max_diff={synth['ensemble_and_submission_parity']['ensemble_prediction_max_abs_diff']}; "
        f"structural_pass={parity['structural_trial_missingness_parity']['all_pairs_pass']}; "
        f"row_order_pass={parity['row_order_invariance_parity']['all_checks_pass']}; "
        f"batch_pass={parity['batch_composition_invariance_parity']['all_checks_pass']}; "
        f"deterministic_regen={parity['deterministic_regeneration']['matches_committed_notebook']}"
    )
    return 0 if parity["parity_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
