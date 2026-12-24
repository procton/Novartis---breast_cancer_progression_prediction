from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m9_2.config import (
    M92_COMPONENT_KEYS,
    M92_PANEL_IDS,
    M92ConfigError,
    load_m9_2_config,
)
from novartis_pfs.m8a.runner import _build_fold_base
from novartis_pfs.m9_2.runner import (
    _fit_subsample_transfer_preprocessor,
    _load_member_artifact,
    _member_array_keys,
    _write_member_artifact,
    prepare_m9_2_context,
)
from novartis_pfs.m9_2.support import (
    M92SupportError,
    average_member_predictions,
    generate_stratified_subsample,
    member_concordance_summary,
    member_rank_correlation_summary,
    member_variance_summary,
    panel_predictions_from_components,
    validate_subpanel_weights,
)
from novartis_pfs.modeling.m6_models import (
    build_comparable_pairs,
    fit_pairwise_ranking_linear,
)
from novartis_pfs.modeling.types import SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m9_2_variance_reduction.json"
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def m92_config_bundle():
    return load_m9_2_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def m92_context():
    return prepare_m9_2_context()


def test_config_locked_mutations_and_fixed_panel_weights(m92_config_bundle, tmp_path) -> None:
    cfg, sha, specs = m92_config_bundle
    raw = CONFIG_PATH.read_bytes()
    assert sha == hashlib.sha256(raw).hexdigest()
    assert sha == "844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd"
    assert cfg["schema_version"] == "m9-2-variance-reduction-config-v1"
    assert cfg["milestone"] == "M9.2"
    assert cfg["starting_checkpoint"] == "fbc9067ff7bfcdbfc6b7605f732bd1aa04b85b88"
    assert tuple(specs) == M92_PANEL_IDS
    assert len(specs) == 7
    assert cfg["stage_b_multi_seed"]["seeds"] == list(range(16))
    assert cfg["stage_c_ranking_subsampling"]["seeds"] == list(range(16))
    assert cfg["stage_c_ranking_subsampling"]["fraction"] == 0.8
    assert cfg["stage_b_multi_seed"]["fixed_num_boost_round"] == 100
    assert cfg["stage_b_multi_seed"]["seed0_parity_tolerance"] == 1e-12
    assert cfg["runtime_policy"]["max_parallel_workers"] == 3
    assert cfg["runtime_policy"]["max_total_compute_threads"] == 6
    assert cfg["runtime_policy"]["xgboost_nthread"] == 2
    assert cfg["runtime_policy"]["allow_gpu_execution"] is False
    assert cfg["runtime_policy"]["feasibility_fold"] == {"repeat_seed": 2027, "outer_fold": 0}
    assert cfg["assessment_criteria"]["route_a_clean_improvement"] == {
        "clean_delta_vs_k03_min": 0.003,
        "worst_frozen_stress_delta_vs_k03_min": -0.002,
        "mean_frozen_stress_delta_vs_k03_min": -0.002,
    }
    assert cfg["assessment_criteria"]["route_b_robustness_improvement"] == {
        "worst_frozen_stress_delta_vs_k03_min": 0.005,
        "mean_frozen_stress_delta_vs_k03_min": 0.0,
        "clean_delta_vs_k03_min": -0.002,
        "mean_schedule_stress_delta_vs_k03_min": -0.002,
        "mean_eligible_within_domain_delta_vs_k03_min": -0.003,
    }
    assert cfg["integrity_requirements"]["no_retraining_of_tabicl"] is True
    assert cfg["integrity_requirements"]["no_revision_of_m9_1_thresholds"] is True
    assert cfg["integrity_requirements"]["no_member_retraining_for_each_stress_scenario"] is True
    assert cfg["panel_freezing"]["fixed_tabicl_weight"] == 0.10
    assert set(specs["REF_K03"]["component_weights"]) == set(M92_COMPONENT_KEYS)
    assert specs["M9_2_SEED16"]["component_weights"] == {
        "A0": 0.0, "C0": 0.0, "R0": 1 / 3, "A16": 1 / 3, "C16": 1 / 3, "R16": 0.0, "T730": 0.0
    }
    assert specs["M9_2_RANK16"]["component_weights"] == {
        "A0": 1 / 3, "C0": 1 / 3, "R0": 0.0, "A16": 0.0, "C16": 0.0, "R16": 1 / 3, "T730": 0.0
    }
    assert specs["M9_2_FULL16"]["component_weights"] == {
        "A0": 0.0, "C0": 0.0, "R0": 0.0, "A16": 1 / 3, "C16": 1 / 3, "R16": 1 / 3, "T730": 0.0
    }
    assert specs["M9_2_SEED16_TABICL"]["component_weights"]["T730"] == 0.10
    assert specs["M9_2_FULL16_TABICL"]["component_weights"]["T730"] == 0.10
    validate_subpanel_weights(specs, expected_components=M92_COMPONENT_KEYS)

    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "M9.3"; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"][0]["component_weights"]["A0"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"] = list(reversed(c["panel_candidates"])); mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_freezing"]["no_additional_seeds"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_b_multi_seed"]["seeds"] = list(range(8)); mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_b_multi_seed"]["fixed_num_boost_round"] = 150; mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_b_multi_seed"]["seed0_parity_tolerance"] = 1e-6; mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_c_ranking_subsampling"]["fraction"] = 0.75; mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_c_ranking_subsampling"]["model_params"]["l2"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["assessment_criteria"]["route_a_clean_improvement"]["clean_delta_vs_k03_min"] = 0.001; mutations.append(c)
    c = copy.deepcopy(cfg); c["assessment_criteria"]["route_b_robustness_improvement"]["worst_frozen_stress_delta_vs_k03_min"] = 0.004; mutations.append(c)
    c = copy.deepcopy(cfg); c["robustness"]["no_member_retraining_per_stress_scenario"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["robustness"]["preprocessing_refit_on_stressed_validation"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_policy"]["allow_gpu_execution"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["no_retraining_of_tabicl"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["preserved_artifact_sha256"]["configs/k03_calibration.json"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["m9_1_reference"]["expected_reference_values"]["REF_M9_1_W10_clean_primary_c_index"] = 0.65; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(M92ConfigError):
            load_m9_2_config(p)


def test_panel_fixed_weight_arithmetic_and_no_renormalization(m92_config_bundle) -> None:
    _, _, specs = m92_config_bundle
    rng = np.random.default_rng(7)
    comps = {k: rng.normal(size=5) for k in M92_COMPONENT_KEYS}
    out = panel_predictions_from_components(specs, comps)
    assert set(out) == set(M92_PANEL_IDS)
    k03 = (comps["A0"] + comps["C0"] + comps["R0"]) / 3.0
    seed16 = (comps["A16"] + comps["C16"] + comps["R0"]) / 3.0
    rank16 = (comps["A0"] + comps["C0"] + comps["R16"]) / 3.0
    full16 = (comps["A16"] + comps["C16"] + comps["R16"]) / 3.0
    expected = {
        "REF_K03": k03,
        "REF_M9_1_W10": 0.90 * k03 + 0.10 * comps["T730"],
        "M9_2_SEED16": seed16,
        "M9_2_RANK16": rank16,
        "M9_2_FULL16": full16,
        "M9_2_SEED16_TABICL": 0.90 * seed16 + 0.10 * comps["T730"],
        "M9_2_FULL16_TABICL": 0.90 * full16 + 0.10 * comps["T730"],
    }
    for cid, arr in expected.items():
        assert np.allclose(out[cid], arr, atol=1e-15, rtol=0.0)
        assert bool(np.isfinite(out[cid]).all())
    # Row permutation preserves patient alignment (no sorting/reordering).
    perm = np.array([4, 1, 3, 0, 2])
    perm_comps = {k: v[perm] for k, v in comps.items()}
    out_perm = panel_predictions_from_components(specs, perm_comps)
    for cid in M92_PANEL_IDS:
        assert np.allclose(out_perm[cid], out[cid][perm], atol=1e-15, rtol=0.0)
    # Component mismatches and non-finite input fail loudly.
    bad = dict(comps); bad["T730"] = np.array([0.1, np.nan, 0.2, 0.3, 0.4])
    with pytest.raises(M92SupportError):
        panel_predictions_from_components(specs, bad)
    missing = dict(comps); missing.pop("A0")
    with pytest.raises(M92SupportError):
        panel_predictions_from_components(specs, missing)
    bad_specs = copy.deepcopy(specs)
    bad_specs["M9_2_SEED16"]["component_weights"] = {"A0": 0.5}
    with pytest.raises(M92SupportError):
        validate_subpanel_weights(bad_specs, expected_components=M92_COMPONENT_KEYS)
    with pytest.raises(M92SupportError):
        validate_subpanel_weights(bad_specs, expected_components=M92_COMPONENT_KEYS)


def test_deterministic_multi_seed_aggregation_and_stability_metrics() -> None:
    rng = np.random.default_rng(11)
    member = [rng.normal(size=20) for _ in range(16)]
    avg = average_member_predictions(member)
    assert np.allclose(avg, np.mean(np.vstack(member), axis=0), atol=1e-15, rtol=0.0)
    avg2 = average_member_predictions(member)
    assert np.array_equal(avg, avg2)
    assert average_member_predictions([member[0], member[0]])[0] == member[0][0]
    with pytest.raises(M92SupportError):
        average_member_predictions([member[0], np.full(20, np.nan)])
    with pytest.raises(M92SupportError):
        average_member_predictions([np.arange(3.0), np.arange(4.0)])
    # Between-member variance summary matches manual population variance.
    stack = np.vstack(member)
    var = member_variance_summary(member)
    assert var["member_count"] == 16 and var["patient_count"] == 20
    assert var["mean_member_variance_across_patients"] == pytest.approx(float(np.mean(np.var(stack, axis=0, ddof=0))), abs=1e-15)
    assert var["max_member_variance_across_patients"] == pytest.approx(float(np.max(np.var(stack, axis=0, ddof=0))), abs=1e-15)
    # Perfectly identical positive-affine member predictions have Spearman 1.
    base = np.linspace(-2.0, 2.0, 30)
    scaled = [float(i + 1) * base + float(i) for i in range(16)]
    rank = member_rank_correlation_summary(scaled)
    assert rank["pair_count"] == 120
    assert rank["mean_pairwise_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert rank["min_pairwise_spearman"] == pytest.approx(1.0, abs=1e-12)
    # Member concordance distribution on simple strictly ordered survival data.
    times = np.arange(100.0, 130.0)
    events = np.ones(30, dtype=int)
    perfect = -times  # higher risk for shorter survival -> concordance 1.0
    conc = member_concordance_summary([perfect, perfect * 0.5 + 1.0], times=times, events=events)
    assert conc["member_count"] == 2
    assert conc["min"] == pytest.approx(1.0)
    assert conc["max"] == pytest.approx(1.0)
    assert conc["sd_ddof1"] == pytest.approx(0.0)


def test_stratified_subsampling_reproducibility_balance_and_pair_isolation() -> None:
    rng = np.random.default_rng(123)
    ids = [f"{int(x):016x}" for x in rng.choice(10**12, size=120, replace=False)]
    strata_pool = ["event0_99-365", "event0_366-730", "event1_99-365", "event1_731+"]
    strata = {pid: strata_pool[i % len(strata_pool)] for i, pid in enumerate(sorted(ids))}
    selected_sets = []
    for seed in range(16):
        s1 = generate_stratified_subsample(ids, strata, seed=seed, fraction=0.8)
        s2 = generate_stratified_subsample(list(reversed(ids)), strata, seed=seed, fraction=0.8)
        assert s1["selected_ids"] == s2["selected_ids"]
        assert s1["selected_count"] == len(s1["selected_ids"]) == len(set(s1["selected_ids"]))
        assert set(s1["selected_ids"]).issubset(set(ids))
        assert 0.78 <= s1["realized_fraction"] <= 0.82
        assert s1["all_strata_represented"] is True
        assert sum(v["selected"] for v in s1["stratum_counts"].values()) == s1["selected_count"]
        for strat, counts in s1["stratum_counts"].items():
            n = counts["available"]
            assert counts["selected"] == max(1, min(n, int(np.floor(0.8 * n + 0.5))))
        selected_sets.append(tuple(s1["selected_ids"]))
    assert len(set(selected_sets)) > 1
    # No duplicate selected membership and no unknown/blank IDs.
    with pytest.raises(M92SupportError):
        generate_stratified_subsample(ids + [ids[0]], strata, seed=0)
    with pytest.raises(M92SupportError):
        generate_stratified_subsample(ids, {k: v for k, v in list(strata.items())[1:]}, seed=0)
    # Build a synthetic survival ranker on one subsample and verify pairs/rows strictly from subsample.
    n = 60
    times = rng.uniform(100.0, 1000.0, size=n)
    events = rng.integers(0, 2, size=n)
    events[:12] = 1
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f0", "f1", "f2", "f3"])
    ids60 = [f"{i:016x}" for i in range(n)]
    strata60 = {pid: strata_pool[i % 3] for i, pid in enumerate(ids60)}
    samp = generate_stratified_subsample(ids60, strata60, seed=3, fraction=0.8)
    sel_idx = [ids60.index(pid) for pid in samp["selected_ids"]]
    sub_ids = samp["selected_ids"]
    sub_targets = SurvivalTargets(event=events[sel_idx], time=times[sel_idx])
    a_idx, b_idx = build_comparable_pairs(sub_targets.event, sub_targets.time)
    expected_pairs = len(a_idx)
    assert expected_pairs > 0
    assert all(0 <= int(i) < len(sub_ids) for i in a_idx)
    assert all(0 <= int(i) < len(sub_ids) for i in b_idx)
    fitted = fit_pairwise_ranking_linear(
        X.iloc[sel_idx].reset_index(drop=True), sub_targets,
        model_id="m92_sub_test", config_id="m92_sub_test", l2=1.0, max_iter=400,
    )
    assert fitted.diagnostics["convergence_status"] == "converged"
    assert fitted.diagnostics["n_pairs"] == expected_pairs
    assert fitted.diagnostics["n_rows"] == len(sub_ids) == samp["selected_count"]
    assert fitted.diagnostics["n_features"] == 4
    pred = fitted.predict(X.iloc[sel_idx].reset_index(drop=True))
    assert len(pred) == len(sub_ids) and bool(np.isfinite(pred).all())


def test_fold_local_subsample_preprocessing_and_validation_outcome_isolation(m92_context) -> None:
    ctx = m92_context
    key = (2027, 0)
    info = ctx.fold_info[key]
    base_transfer = _build_fold_base(ctx.m9ctx.m8a_work, "transfer", key[0], key[1], {})
    samp = generate_stratified_subsample(
        info["training_ids"], ctx.strata_by_id, seed=0, fraction=0.8
    )
    p1 = _fit_subsample_transfer_preprocessor(
        ctx, key=key, selected_ids=samp["selected_ids"], base_transfer=base_transfer
    )
    assert p1["feature_metadata"]["preprocessing_fit_exclusively_on_member_subsample"] is True
    assert p1["feature_metadata"]["preprocessing_fit_on_validation_or_excluded_rows"] is False
    assert p1["fold_isolation"]["validation_ids_excluded_from_fit"] is True
    assert p1["fold_isolation"]["confirmation_ids_excluded_from_fit"] is True
    assert p1["fold_isolation"]["excluded_outer_training_patients"] == len(info["training_ids"]) - samp["selected_count"]
    assert list(p1["X_train_encoded"].index) == list(range(len(samp["selected_ids"])))
    assert len(p1["X_val_encoded"]) == len(info["validation_ids"])
    assert list(p1["X_train_encoded"].columns) == list(p1["X_val_encoded"].columns)
    assert bool(np.isfinite(p1["X_train_encoded"].to_numpy(dtype=float)).all())
    # Corrupt all outer-validation outcomes on a copied base; subsample preprocessing must be unchanged.
    fake_targets = SurvivalTargets(
        event=1 - np.asarray(base_transfer.outer_val.targets.event, dtype=int),
        time=np.asarray(base_transfer.outer_val.targets.time, dtype=float) + 555.0,
    )
    corrupted = replace(base_transfer, outer_val=replace(base_transfer.outer_val, targets=fake_targets))
    p2 = _fit_subsample_transfer_preprocessor(
        ctx, key=key, selected_ids=samp["selected_ids"], base_transfer=corrupted
    )
    assert p1["X_train_encoded"].equals(p2["X_train_encoded"])
    assert p1["X_val_encoded"].equals(p2["X_val_encoded"])
    assert p1["feature_metadata"] == p2["feature_metadata"]
    # Guard rejects an attempt to fit with a protected patient included (no silent leakage).
    with pytest.raises(Exception):
        bad_selected = sorted(set(samp["selected_ids"][:-1]) | {info["validation_ids"][0]})
        _fit_subsample_transfer_preprocessor(ctx, key=key, selected_ids=bad_selected, base_transfer=base_transfer)


def test_member_checkpoint_verification_and_tamper_rejection(tmp_path) -> None:
    cfg, sha, _ = load_m9_2_config(CONFIG_PATH)
    key = (2027, 0)
    val_ids = [f"{i + 100:016x}" for i in range(5)]
    train_ids = [f"{i:016x}" for i in range(12)]
    fake_ctx = SimpleNamespace(
        artifacts_root=tmp_path,
        config_sha=sha,
        config=cfg,
        fold_info={
            key: {
                "training_ids": train_ids,
                "validation_ids": val_ids,
                "expected": {"fingerprint": "a" * 64},
            }
        },
    )
    rng = np.random.default_rng(5)
    arrays = {
        "train_reference_ids": np.asarray(train_ids, dtype=str),
        "validation_ids": np.asarray(val_ids, dtype=str),
        "train_reference_scores": rng.normal(size=len(train_ids)),
        "clean_raw": rng.normal(size=len(val_ids)),
        "clean_normalized": np.linspace(0.0, 1.0, len(val_ids)),
    }
    for sid in cfg["robustness"]["frozen_scenarios"]:
        arrays[f"robust__{sid}__raw"] = rng.normal(size=len(val_ids))
        arrays[f"robust__{sid}__normalized"] = np.linspace(0.0, 1.0, len(val_ids))
    for sid in cfg["robustness"]["schedule_scenarios"]:
        arrays[f"schedule__{sid}__raw"] = rng.normal(size=len(val_ids))
        arrays[f"schedule__{sid}__normalized"] = np.linspace(0.0, 1.0, len(val_ids))
    assert set(arrays) == set(_member_array_keys())
    metadata = {
        "member_id": "seed_00",
        "component": "A",
        "model_kind": "xgboost_aft",
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "fold_expected": {"n_patients": len(val_ids)},
    }
    npz_path, json_path, written = _write_member_artifact(
        fake_ctx, key=key, component="A", member_id="seed_00", arrays=arrays, metadata=metadata
    )
    assert npz_path.is_file() and json_path.is_file()
    loaded = _load_member_artifact(fake_ctx, key=key, component="A", member_id="seed_00")
    assert loaded is not None
    assert list(loaded["arrays"]["validation_ids"]) == val_ids
    assert np.array_equal(loaded["arrays"]["clean_normalized"], arrays["clean_normalized"])
    assert _load_member_artifact(
        fake_ctx, key=key, component="A", member_id="seed_99", allow_missing=True
    ) is None
    # Tamper npz numeric array: fingerprint/checksum verification must raise.
    with np.load(npz_path, allow_pickle=False) as z:
        corrupted = {k: z[k].copy() for k in z.files}
    corrupted["clean_normalized"] = corrupted["clean_normalized"] + 0.01
    np.savez_compressed(npz_path, **corrupted)
    with pytest.raises(Exception):
        _load_member_artifact(fake_ctx, key=key, component="A", member_id="seed_00")
    # Restore original valid artifact then tamper metadata checksum.
    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in arrays.items()})
    meta_bad = json.loads(json_path.read_text(encoding="utf-8"))
    # Restoring bytes may not restore json's npz sha if compressed bytes differ; rewrite artifact instead.
    _write_member_artifact(fake_ctx, key=key, component="A", member_id="seed_00", arrays=arrays, metadata=metadata)
    meta_bad = json.loads(json_path.read_text(encoding="utf-8"))
    meta_bad["member_id"] = "seed_01"
    json_path.write_text(json.dumps(meta_bad), encoding="utf-8")
    with pytest.raises(Exception):
        _load_member_artifact(fake_ctx, key=key, component="A", member_id="seed_00")


def test_confirmation_partition_protection_and_context(m92_context) -> None:
    ctx = m92_context
    assert len(ctx.dev_ids) == 974 and len(ctx.confirm_ids) == 172
    assert not (set(ctx.dev_ids) & set(ctx.confirm_ids))
    assert not (set(ctx.confirm_ids) & set(str(v) for v in ctx.dev_sources.alignment.patient_ids))
    for key, info in ctx.fold_info.items():
        assert set(info["training_ids"]).isdisjoint(set(ctx.confirm_ids))
        assert set(info["validation_ids"]).isdisjoint(set(ctx.confirm_ids))
        assert set(info["training_ids"]).isdisjoint(set(info["validation_ids"]))
    assert ctx.config["integrity_requirements"]["confirmation_partition_untouched"] is True
    assert ctx.config["integrity_requirements"]["no_retraining_of_tabicl"] is True
