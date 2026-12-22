from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.factory import FeatureSources
from novartis_pfs.modeling.bootstrap import (
    build_bootstrap_weights,
    paired_patient_bootstrap,
)
from novartis_pfs.modeling.m4_runner import (
    CheckpointError,
    ExperimentStore,
    _build_scenario_specs,
    load_m4_config,
)
from novartis_pfs.modeling.perturbations import (
    drop_feature_tables,
    drop_table_columns_if_present,
    load_zero_support_columns,
    thin_feature_sources,
)
from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets
from novartis_pfs.validation.metric import within_study_concordance

REPO_ROOT = Path(__file__).resolve().parents[1]


def _toy_sources() -> FeatureSources:
    ids = [f"{i:016x}" for i in range(1, 5)]
    main = pd.DataFrame({"USUBJID": ids, "AGEGROUP": ["3"] * 4})
    ecg_rows = []
    for i, uid in enumerate(ids):
        for j in range(4):
            ecg_rows.append(
                {
                    "USUBJID": uid,
                    "ECGDAY": str(j * 10),
                    "QTCFTIME": str(400 + i + j),
                    "QTINTERV": str(390 + i + j),
                    "QTINTERCAT": "1",
                    "RRINTERV": str(800 + j),
                    "EGHEARTRAT": str(70 + j),
                }
            )
    ecg = pd.DataFrame(ecg_rows)
    vs = pd.DataFrame(
        [
            {
                "USUBJID": ids[0],
                "VSTESTDAY": "0",
                "HRTRATE": "70",
                "DIABP": "80",
                "SYSBP": "120",
                "WEIGHT": "65",
                "HEIGHT": "165",
            }
        ]
    )
    targets = SurvivalTargets(
        event=np.array([1, 0, 1, 0]), time=np.array([101.0, 102.0, 103.0, 104.0])
    )
    return FeatureSources(
        main_source=main,
        supplementary_sources={
            "ECG": ecg,
            "VS": vs,
            "ECOG": pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"]),
            "QS1": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"]),
            "QS2": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"]),
        },
        targets=targets,
        alignment=PatientAlignment(tuple(ids)),
        metadata=StudyMetadata(("2", "2", "2", "2")),
    )


def test_s02_thinning_deterministic_row_order_invariant_and_bounded() -> None:
    sources = _toy_sources()
    thinned_a = thin_feature_sources(sources, retention_percent=50, seed=3101)
    thinned_b = thin_feature_sources(sources, retention_percent=50, seed=3101)
    pd.testing.assert_frame_equal(thinned_a.supplementary_sources["ECG"], thinned_b.supplementary_sources["ECG"])
    assert thinned_a.targets is sources.targets
    assert 0 <= len(thinned_a.supplementary_sources["ECG"]) <= len(sources.supplementary_sources["ECG"])
    assert list(thinned_a.supplementary_sources["ECG"].columns) == list(sources.supplementary_sources["ECG"].columns)
    shuffled_sources = copy.deepcopy(sources)
    shuffled_ecg = sources.supplementary_sources["ECG"].sample(frac=1.0, random_state=9).reset_index(drop=True)
    shuffled_sources = FeatureSources(
        main_source=sources.main_source,
        supplementary_sources={**sources.supplementary_sources, "ECG": shuffled_ecg},
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    thinned_shuffled = thin_feature_sources(shuffled_sources, retention_percent=50, seed=3101)
    # Same retained records in deterministic output order.
    assert sorted(map(tuple, thinned_a.supplementary_sources["ECG"].itertuples(index=False, name=None))) == sorted(
        map(tuple, thinned_shuffled.supplementary_sources["ECG"].itertuples(index=False, name=None))
    )
    full = thin_feature_sources(sources, retention_percent=100, seed=3101)
    assert len(full.supplementary_sources["ECG"]) == len(sources.supplementary_sources["ECG"])
    with pytest.raises(ValueError):
        thin_feature_sources(sources, retention_percent=0)
    with pytest.raises(ValueError):
        thin_feature_sources(sources, retention_percent=101)


def test_s05_drop_tables_and_s01_column_drop_helpers() -> None:
    sources = _toy_sources()
    dropped = drop_feature_tables(sources, ["ECG"])
    assert len(dropped.supplementary_sources["ECG"]) == 0
    assert list(dropped.supplementary_sources["ECG"].columns) == list(sources.supplementary_sources["ECG"].columns)
    assert len(dropped.supplementary_sources["VS"]) == len(sources.supplementary_sources["VS"])
    assert len(sources.supplementary_sources["ECG"]) == 16  # original untouched
    prior_drop = drop_feature_tables(sources, ["PriorMED", "PriorRAD", "PriorSUR"])
    assert set(prior_drop.supplementary_sources) == set(sources.supplementary_sources)
    assert len(prior_drop.supplementary_sources["ECG"]) == len(sources.supplementary_sources["ECG"])
    no_change, removed = drop_table_columns_if_present(sources, "ECG", ["QRSINTERV", "PRINTERV"])
    assert removed == []
    assert no_change.supplementary_sources["ECG"].equals(sources.supplementary_sources["ECG"])
    changed, removed = drop_table_columns_if_present(sources, "ECG", ["QTCFTIME", "PRINTERV"])
    assert removed == ["QTCFTIME"]
    assert "QTCFTIME" not in changed.supplementary_sources["ECG"].columns


def test_zero_support_and_scenario_protocol_loading() -> None:
    zero = load_zero_support_columns(REPO_ROOT / "reports" / "m2_feature_audit.csv")
    assert len(zero) == 60
    assert "THERAPY5" in zero
    assert "SAEHLG_10" in zero and "SAEHLG_29" in zero and "SAEHLG_37" in zero
    assert "QRSINTERV" not in zero
    protocol = json.loads(
        (REPO_ROOT / "reports" / "m3_robustness_protocol.json").read_text(encoding="utf-8")
    )
    specs = _build_scenario_specs(protocol)
    assert "S01" in specs and specs["S01"]["columns"] == ["QRSINTERV", "PRINTERV"]
    assert specs["S04"]["kind"] == "s04_unsupported"
    assert specs["S02_75pct"]["retention_percent"] == 75
    assert specs["S02_50pct"]["retention_percent"] == 50
    assert "S05a_ecg_absent" in specs
    assert "S05e_prior_history_absent" in specs
    assert specs["S05e_prior_history_absent"]["requires_predictions_identical"] is True
    config, _ = load_m4_config(REPO_ROOT / "configs" / "m4_baselines.json")
    assert config["models"]["B00"]["kind"] == "constant_risk"
    assert len(config["models"]["B04"]["configs"]) == 4


def test_bootstrap_weights_and_paired_delta_behavior() -> None:
    ids = [f"{i:016x}" for i in range(1, 41)]
    strata = ["event1_100-365"] * 20 + ["event0_100-365"] * 20
    sorted_ids, weights = build_bootstrap_weights(ids, strata, n_resamples=50, seed=3201)
    assert sorted_ids == sorted(ids)
    assert weights.shape == (50, 40)
    # Each resample preserves the size of each stratum (20 events, 20 censored).
    event_indices = [idx for idx, (pid, stratum) in enumerate(zip(sorted_ids, [strata[ids.index(pid)] for pid in sorted_ids])) if stratum.startswith("event1")]
    # simpler check via original mapping
    orig_map = {pid: strat for pid, strat in zip(ids, strata)}
    event_idx = [idx for idx, pid in enumerate(sorted_ids) if orig_map[pid].startswith("event1")]
    censor_idx = [idx for idx, pid in enumerate(sorted_ids) if orig_map[pid].startswith("event0")]
    assert np.all(weights[:, event_idx].sum(axis=1) == 20)
    assert np.all(weights[:, censor_idx].sum(axis=1) == 20)
    _, weights_repeat = build_bootstrap_weights(ids, strata, n_resamples=50, seed=3201)
    assert np.array_equal(weights, weights_repeat)
    _, weights_other = build_bootstrap_weights(ids, strata, n_resamples=50, seed=3202)
    assert not np.array_equal(weights, weights_other)
    # Row order of input IDs does not affect sorted IDs or weights.
    shuffled_ids = list(reversed(ids))
    shuffled_strata = [orig_map[pid] for pid in shuffled_ids]
    sorted2, weights2 = build_bootstrap_weights(shuffled_ids, shuffled_strata, n_resamples=50, seed=3201)
    assert sorted2 == sorted_ids
    assert np.array_equal(weights2, weights)
    with pytest.raises(ValueError):
        build_bootstrap_weights(["a", "a"], ["x", "x"], n_resamples=5, seed=1)

    n = 40
    events = np.array([1] * 20 + [0] * 20, dtype=int)
    times = np.array([100.0 + i for i in range(20)] + [200.0 + i for i in range(20)])
    dev_ids = sorted(ids)
    # Two folds interleaving patients; each fold has events and censored.
    fold_specs = []
    predictions_by_fold = {}
    for fold in range(2):
        fold_idx = [idx for idx in range(n) if idx % 2 == fold]
        val_ids = [ids[idx] for idx in fold_idx]
        e_val = events[fold_idx]
        t_val = times[fold_idx]
        good = -t_val  # earlier event/higher risk? lower time -> higher -time => good
        bad = t_val
        zeros = np.zeros(len(val_ids))
        fold_specs.append(
            {
                "repeat_index": 0,
                "repeat_seed": 2027,
                "outer_fold": fold,
                "validation_ids": val_ids,
                "event": e_val,
                "time": t_val,
                "predictions_by_model": {
                    "GOOD": good,
                    "FLAT": zeros,
                    "BAD": bad,
                },
            }
        )
    observed = {}
    for model in ("GOOD", "FLAT", "BAD"):
        fold_c = []
        for spec in fold_specs:
            score = within_study_concordance(
                spec["time"],
                spec["predictions_by_model"][model],
                spec["event"],
                minimum_event_time=99.0,
            )
            fold_c.append(score.c_index)
        observed[model] = float(np.mean(fold_c))
    comparisons = [
        ("GOOD", "FLAT"),
        ("BAD", "FLAT"),
        ("GOOD", "GOOD"),
    ]
    result = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=events,
        time=times,
        strata=[orig_map[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed,
        comparisons=comparisons,
        n_resamples=60,
        seed=3201,
        chunk_size=20,
    )
    assert result["bootstrap_replicates"] == 60
    assert result["valid_replicates"] + result["skipped_degenerate_replicates"] == 60
    assert result["paired_candidate_champion_resamples"] is True
    assert result["common_weights_across_models_and_repeats"] is True
    assert result["within_fold_pair_structure_preserved"] is True
    assert result["fixed_oof_resampling_not_refitting_or_selection"] is True
    good_delta = next(
        item for item in result["comparisons"] if item["candidate"] == "GOOD" and item["champion"] == "FLAT"
    )
    assert good_delta["observed_primary_delta"] > 0
    assert good_delta["bootstrap_delta_mean"] > 0
    bad_delta = next(
        item for item in result["comparisons"] if item["candidate"] == "BAD" and item["champion"] == "FLAT"
    )
    assert bad_delta["observed_primary_delta"] < 0
    assert bad_delta["bootstrap_delta_mean"] < 0
    same_delta = next(
        item for item in result["comparisons"] if item["candidate"] == "GOOD" and item["champion"] == "GOOD"
    )
    assert same_delta["observed_primary_delta"] == 0.0
    assert same_delta["bootstrap_delta_ci_95_low"] == 0.0
    assert same_delta["bootstrap_delta_ci_95_high"] == 0.0
    assert result["limitations"]


def test_experiment_store_checkpoint_verification(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path, "f" * 64, {"config": "x"})
    assert store.manifest_path.is_file()
    payload = {"clean_result": {"split_fingerprint": "a" * 64}}
    saved = store.save_checkpoint(
        model_id="B01", repeat_index=0, repeat_seed=2027, outer_fold=0, payload=payload
    )
    assert len(saved["checkpoint_sha256"]) == 64
    loaded = store.load_checkpoint(
        model_id="B01",
        repeat_index=0,
        repeat_seed=2027,
        outer_fold=0,
        split_fingerprint="a" * 64,
    )
    assert loaded is not None and loaded["checkpoint_sha256"] == saved["checkpoint_sha256"]
    assert (
        store.load_checkpoint(
            model_id="B01",
            repeat_index=0,
            repeat_seed=2027,
            outer_fold=1,
            split_fingerprint="a" * 64,
        )
        is None
    )
    with pytest.raises(CheckpointError):
        store.load_checkpoint(
            model_id="B01",
            repeat_index=0,
            repeat_seed=2027,
            outer_fold=0,
            split_fingerprint="b" * 64,
        )
    # Corrupting payload must fail checksum verification.
    path = store.checkpoint_path("B01", 2027, 0)
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["clean_result"]["split_fingerprint"] = "c" * 64
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(CheckpointError):
        store.load_checkpoint(
            model_id="B01",
            repeat_index=0,
            repeat_seed=2027,
            outer_fold=0,
            split_fingerprint="c" * 64,
        )
    # Existing experiment manifest with different metadata fingerprint is rejected.
    other = ExperimentStore(tmp_path, "f" * 64, {"config": "x"})
    assert other.experiment_fingerprint == store.experiment_fingerprint
    with pytest.raises(CheckpointError):
        ExperimentStore(tmp_path, "f" * 64, {"config": "different"})
