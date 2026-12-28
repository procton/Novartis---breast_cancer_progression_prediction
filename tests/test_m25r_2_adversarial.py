from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.deployment.k05_pipeline import (
    fit_k05_training_artifact,
    load_k05_config,
    load_k05_inference_sources,
    predict_k05_from_sources,
)
from novartis_pfs.m25r_2.context import load_development_base
from novartis_pfs.m25r_2.verification import (
    _isolated_source_export_check,
    _verify_boundary_grid,
    _verify_feature_metamorphic,
    _verify_inference_absence_vs_empty,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def base_context():
    return load_development_base(REPO_ROOT, DATA_ROOT)


def test_boundary_grid_and_metamorphic_properties_a_to_k(base_context) -> None:
    boundary = _verify_boundary_grid()
    assert boundary["all_boundary_checks_passed"] is True
    assert boundary["day_boundary_grid"]["failure_count"] == 0
    assert boundary["day_boundary_grid"]["day_values_covered"] == ["-1", "0", "1", "98", "99", "100"]
    meta = _verify_feature_metamorphic(base_context)
    assert meta["all_metamorphic_checks_passed"] is True
    for key, value in meta.items():
        if key == "all_metamorphic_checks_passed":
            continue
        if isinstance(value, dict):
            assert value.get("passed") is True, key
        else:
            assert value is True, key


def test_isolated_source_export_and_absent_vs_empty_diagnostics(base_context) -> None:
    exported = _isolated_source_export_check()
    assert exported["passed"] is True
    assert exported["direct_vs_exported_equal"] is True
    assert exported["repository_imports_in_exported_source"] == []
    assert exported["dynamic_source_execution_calls"] == []
    absence = _verify_inference_absence_vs_empty(base_context)
    assert absence["passed"] is True
    assert absence["empty_present_distinguished_from_absent"] is True
    assert absence["structural_features_identical_for_absent_vs_empty"] is True
    assert absence["compact_structural_features_identical_for_absent_vs_empty"] is True


def test_k05_no_clipping_with_extreme_valid_c7_coefficients(base_context) -> None:
    ids = base_context["dev_ids"][:120]
    cfg, _ = load_k05_config(REPO_ROOT / "configs/k05_experimental_calibration.json")
    artifact = fit_k05_training_artifact(data_root=DATA_ROOT, k05_config=cfg, include_ids=ids, full_data_mode=False)
    c_art = artifact.components["component_c_projected_pairwise_rank"]
    assert c_art.coefficient_array is not None and len(c_art.coefficient_array) == max(c_art.coefficient_array.shape)
    # New independent test: deliberately extreme finite valid C7 coefficients must not be clipped.
    coef = np.zeros_like(c_art.coefficient_array)
    coef[0] = 1.0e6
    coef[1] = -1.0e6
    c_art.coefficient_array = coef
    sources = load_k05_inference_sources(DATA_ROOT, split="test")
    result = predict_k05_from_sources(artifact, sources)
    ua = result.component_normalized_or_n07_scores["component_a_aft_ecog"]
    ub = result.component_normalized_or_n07_scores["component_b_xgbcox_burden_ecog"]
    uc = result.component_normalized_or_n07_scores["component_c_projected_pairwise_rank"]
    assert np.array_equal(uc, result.component_raw_predictions["component_c_projected_pairwise_rank"])
    explicit = (ua + ub + uc) / 3.0
    assert np.array_equal(result.ensemble_predictions, explicit)
    assert bool(np.isfinite(result.ensemble_predictions).all())
    assert np.max(np.abs(result.ensemble_predictions)) > 1.0
    assert not np.array_equal(result.ensemble_predictions, np.clip(result.ensemble_predictions, 0.0, 1.0))
