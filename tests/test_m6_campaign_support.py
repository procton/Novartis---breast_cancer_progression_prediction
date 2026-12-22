from __future__ import annotations

from pathlib import Path

import pytest

from novartis_pfs.modeling.m6_runner import (
    M6_CONFIG_SCHEMA,
    load_m6_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m6_advanced_survival_modeling.json"


def test_m6_config_predeclares_staged_candidates_and_owner_feedback() -> None:
    config, config_sha, specs = load_m6_config(CONFIG_PATH)
    assert config["schema_version"] == M6_CONFIG_SCHEMA
    assert len(config_sha) == 64
    assert config["starting_checkpoint"] == "da841f99e2139490eba547947e251fe305567180"
    ext = config["owner_reported_external_evaluation"]
    assert ext["public_score"] == 0.66
    assert ext["public_leaderboard_rank"] == 2926
    assert ext["best_observed_public_score"] == 0.72
    assert ext["gap_to_observed_leader"] == 0.06
    assert "never used for tuning" in ext["use_policy"]
    assert "do not infer individual trial or registry scores" in ext["use_policy"]
    assert config["k01_reference"]["fixed_primary_c_index"] == pytest.approx(
        0.628566167345, abs=1e-12
    )
    for required in (
        "K01_ECOG_FIXED",
        "REF_B01",
        "REF_B02",
        "C_SHARED_TRANSFER_V2",
    ):
        assert required in specs
    assert len(specs) == 19
    stages = {spec.stage for spec in specs.values()}
    assert {"A", "B", "C", "D"}.issubset(stages)
    assert config["blocked_experiments"]["C3_SURVIVAL_FOREST"]["evaluated"] is False
    assert config["blocked_experiments"]["C3_SURVIVAL_FOREST"]["status"] == "blocked_dependency_unavailable"
    assert config["robustness"]["subgroup_development_only"] is True
    assert config["bootstrap"]["n_resamples"] == 2000
    assert config["bootstrap"]["seed"] == 3201
    for cid, spec in specs.items():
        assert spec.grid_name in config["model_grids"]
        grid = config["model_grids"][spec.grid_name]
        assert grid["model_kind"] == spec.model_kind
        assert len(grid["configs"]) <= 3
        if spec.role == "candidate":
            assert "__" not in cid  # simple readable identifiers
            # No unrestricted combinatorial grid: all grids bounded <=3 configs.
            assert spec.grid_name != "cartesian_search"
    # No synthetic placeholder or Kaggle execution dependency appears in config.
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    for forbidden in ("/kaggle/working", "test.csv", "sample_submission"):
        assert forbidden not in raw
    # Config loading is deterministic.
    _, sha_again, _ = load_m6_config(CONFIG_PATH)
    assert sha_again == config_sha
