from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.m5_runner import (
    M5CheckpointError,
    M5ExperimentError,
    M5ExperimentStore,
    _build_comparisons,
    _canonical_space_label,
    _compact_inner_selection,
    _load_m4_reference_context,
    _materialize_m4_reference_checkpoint,
    _scenario_affected_tables,
    load_m5_config,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.validation.splits import build_validation_splits, load_validation_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "m5_feature_engineering.json"


def test_m5_config_loads_all_predeclared_stages_and_validates_contracts() -> None:
    config, sha, specs = load_m5_config(CONFIG_PATH)
    assert len(sha) == 64
    assert config["schema_version"] == "m5-feature-engineering-config-v1"
    assert "B01" in specs and "B02" in specs
    assert specs["B01"].reuse_m4_model == "B01"
    assert specs["B02"].reuse_m4_model == "B02"
    assert {spec.stage for spec in specs.values()} == {"A", "B", "C", "D"}
    stage_b = [s for s in specs.values() if s.stage == "B"]
    assert len(stage_b) == 12
    stage_c = [s for s in specs.values() if s.stage == "C"]
    assert len(stage_c) == 6
    stage_d = [s for s in specs.values() if s.stage == "D"]
    assert len(stage_d) == 2
    assert all(s.model_kind == "xgboost_cox" for s in stage_d)
    for spec in specs.values():
        if spec.stage in {"B", "C"} and spec.reuse_m4_model is None:
            assert spec.grid_name == "ridge_m5_discovery"
            assert len(config["model_grids"][spec.grid_name]["configs"]) == 2
        if spec.stage == "A" and spec.reuse_m4_model is None:
            assert spec.grid_name == "ridge_default"
            assert len(config["model_grids"][spec.grid_name]["configs"]) == 3
    assert set(config["robustness"]["models"]) == {
        cid for cid, spec in specs.items() if spec.stage in {"A", "C", "D"}
    }
    assert config["bootstrap"]["n_resamples"] == 2000
    assert config["bootstrap"]["seed"] == 3201


def test_canonical_space_label_and_comparison_generation() -> None:
    assert (
        _canonical_space_label(
            ["clinical_baseline", "clinical_enhancements"],
            "CUSTOM",
        )
        == "F_CLINICAL_V2"
    )
    assert (
        _canonical_space_label(
            ["clinical_baseline", "ecog"], "CUSTOM_BLOCKS:clinical_baseline+ecog"
        )
        == "CUSTOM_BLOCKS:clinical_baseline+ecog"
    )
    assert (
        _canonical_space_label(
            ["clinical_baseline", "ecog"], None
        )
        == "CUSTOM:clinical_baseline+ecog"
    )
    comparisons = _build_comparisons(["B01", "B02", "A", "C"])
    assert ("B02", "B01") in comparisons
    for cid in ("A", "C"):
        assert (cid, "B01") in comparisons
        assert (cid, "B02") in comparisons
    assert all(c != ch for c, ch in comparisons)
    assert len(comparisons) == len(set(comparisons))


def test_scenario_affected_tables_logic() -> None:
    used = {"ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"}
    assert _scenario_affected_tables({"kind": "s01_mask"}, [], used) == set()
    assert _scenario_affected_tables({"kind": "s04_unsupported"}, [], used) == set()
    assert _scenario_affected_tables(
        {"kind": "s02_thin"}, [], {"PriorMED"}
    ) == {"ECG", "ECOG", "VS", "QS1", "QS2"} & {"PriorMED"}
    assert _scenario_affected_tables(
        {"kind": "s02_thin"}, [], used
    ) == {"ECG", "ECOG", "VS", "QS1", "QS2"}
    assert _scenario_affected_tables(
        {"kind": "s05_drop", "dropped_tables": ["ECG", "QS1", "QS2"]}, [], used
    ) == {"ECG", "QS1", "QS2"}
    assert _scenario_affected_tables(
        {"kind": "s05_drop", "dropped_tables": ["PriorMED"]}, [], {"ECG"}
    ) == set()


def test_compact_inner_selection_and_checkpoint_store_roundtrip(tmp_path: Path) -> None:
    inner = {
        "strategy": "inner_cv_selection",
        "inner_folds_used": 3,
        "inner_fold_identities": [0, 1, 2],
        "scoring_metric": "mean_inner_validation_fold_registry_c_index",
        "tie_tolerance": 1e-12,
        "tie_break": "x",
        "config_results": [
            {
                "config_id": "ridge_pen_1.0",
                "simplicity_rank": 1,
                "valid": True,
                "mean_inner_validation_c_index": 0.6,
                "inner_folds": [{"inner_fold": 0, "c_index": 0.6}],
                "failures": [],
            }
        ],
        "best_inner_mean_c_index": 0.6,
        "tied_config_ids": ["ridge_pen_1.0"],
        "selected_config_id": "ridge_pen_1.0",
        "selected_simplicity_rank": 1,
        "selected_inner_mean_c_index": 0.6,
        "outer_validation_used_for_selection": False,
    }
    compact = _compact_inner_selection(inner)
    assert compact["inner_folds_used"] == 3
    assert compact["config_summaries"][0]["valid_fold_count"] == 1
    assert compact["outer_validation_used_for_selection"] is False

    store = M5ExperimentStore(tmp_path, "a" * 64, {"test": True})
    payload = {
        "clean_result": {"split_fingerprint": "b" * 64},
        "clean_predictions": [],
        "robustness_fold": {},
    }
    saved = store.save_checkpoint(
        candidate_id="C_TEST",
        repeat_index=0,
        repeat_seed=2027,
        outer_fold=0,
        payload=payload,
    )
    assert len(saved["checkpoint_sha256"]) == 64
    loaded = store.load_checkpoint(
        candidate_id="C_TEST",
        repeat_index=0,
        repeat_seed=2027,
        outer_fold=0,
        split_fingerprint="b" * 64,
    )
    assert loaded is not None and loaded["checkpoint_sha256"] == saved["checkpoint_sha256"]
    with pytest.raises(M5CheckpointError):
        store.load_checkpoint(
            candidate_id="C_TEST",
            repeat_index=0,
            repeat_seed=2027,
            outer_fold=0,
            split_fingerprint="c" * 64,
        )
    path = store.checkpoint_path("C_TEST", 2027, 0)
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["clean_result"]["split_fingerprint"] = "c" * 64
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(M5CheckpointError):
        store.load_checkpoint(
            candidate_id="C_TEST",
            repeat_index=0,
            repeat_seed=2027,
            outer_fold=0,
            split_fingerprint="c" * 64,
        )


def test_m4_reference_reuse_materialization_and_s03_ablation() -> None:
    m4_artifacts = REPO_ROOT / "artifacts" / "m4" / "m4-b86bd9ceb06b28b2"
    if not (DATA_ROOT / "train.csv").is_file() or not m4_artifacts.is_dir():
        pytest.skip("local authorized data / verified M4 artifacts not present")
    config, _, specs = load_m5_config(CONFIG_PATH)
    config["data_root"] = str(DATA_ROOT)
    contract, bundle = verify_frozen_m3_framework(
        DATA_ROOT,
        REPO_ROOT / "configs" / "m3_validation.json",
        REPO_ROOT / "reports" / "m3_fold_manifest.json",
    )
    dev_ids = sorted(bundle.confirmation.development_ids)
    m4_ctx = _load_m4_reference_context(
        config=config,
        data_root=DATA_ROOT,
        dev_ids=dev_ids,
        bundle=bundle,
        contract=contract,
        m4_config_path=REPO_ROOT / "configs" / "m4_baselines.json",
    )
    fold = bundle.repeats[0].folds[0]
    expected = contract.expected_folds[(fold.repeat_seed, fold.outer_fold)]
    for cid in ("B01", "B02"):
        clean, extra = _materialize_m4_reference_checkpoint(
            candidate=specs[cid],
            config=config,
            m4_ctx=m4_ctx,
            bundle=bundle,
            contract=contract,
            dev_ids=dev_ids,
            outer_fold_obj=fold,
            expected_fold=expected,
        )
        assert clean["model_id"] == cid
        assert clean["split_fingerprint"] == expected["fingerprint"]
        verification = clean["m4_reference_reuse_verification"]
        assert verification["m4_checkpoint_reused"] is True
        assert verification["m4_checkpoint_checksum_verified"] is True
        assert verification["max_abs_prediction_difference_from_deterministic_refit"] <= 1e-8
        assert "S03_input_ablation" in extra["robustness_fold"]
        assert "S01" in extra["robustness_fold"]
        if cid == "B02":
            assert (
                extra["robustness_fold"]["S03_input_ablation"][
                    "input_ablation_target_column_count"
                ]
                > 0
            )
        else:
            assert (
                extra["robustness_fold"]["S03_input_ablation"][
                    "input_ablation_target_column_count"
                ]
                == 0
            )
    with pytest.raises(M5ExperimentError):
        load_m5_config(REPO_ROOT / "configs" / "does_not_exist.json")
