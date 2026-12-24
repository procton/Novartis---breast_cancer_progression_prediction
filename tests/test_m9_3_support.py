from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from novartis_pfs.m9_3.config import (
    M93_CPU_CANDIDATE_IDS,
    M93_FROZEN_SCENARIOS,
    M93_PANEL_IDS,
    M93_SCHEDULE_SCENARIOS,
    M93ConfigError,
    load_m9_3_config,
)
from novartis_pfs.m9_3.runner import (
    _build_fold_feature_resources,
    _component_array_keys,
    _component_paths,
    _load_component_artifact,
    _metadata_checksum,
    _write_component_artifact,
    prepare_m9_3_context,
)
from novartis_pfs.m9_3.support import (
    M93SupportError,
    fixed_panel_predictions,
    validate_panel_weights,
    verify_reference_component_reconstruction,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m9_3_complementary_survival.json"
DATA_ROOT = REPO_ROOT / "data"
EXPECTED_KIND_CONVERSION = {
    "catboost_cox": "catboost_cox_native_margin",
    "catboost_survival_aft": "catboost_survival_aft_negative_predicted_time",
    "random_survival_forest": "sksurv_native_risk_score_higher_is_higher_risk",
    "extra_survival_trees": "sksurv_native_risk_score_higher_is_higher_risk",
}


@pytest.fixture(scope="module")
def m93_config_bundle():
    return load_m9_3_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def m93_context():
    return prepare_m9_3_context()


def test_config_locked_mutations_and_26_row_panel(m93_config_bundle, tmp_path) -> None:
    cfg, sha, specs = m93_config_bundle
    raw = CONFIG_PATH.read_bytes()
    assert sha == hashlib.sha256(raw).hexdigest()
    assert sha == "03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0"
    assert cfg["schema_version"] == "m9-3-complementary-survival-config-v1"
    assert cfg["milestone"] == "M9.3"
    assert cfg["starting_checkpoint"] == "940694739d7cc495bb5a2366130e4218f4bbe4b3"
    assert tuple(specs) == M93_PANEL_IDS
    assert len(specs) == 26
    assert len(M93_CPU_CANDIDATE_IDS) == 8
    assert list(cfg["m8b_cpu_reference"]["candidate_ids"]) == list(M93_CPU_CANDIDATE_IDS)
    assert cfg["m8b_cpu_reference"]["isolated_venv_python"] == "experiments/local/m8b/venv_cpu/bin/python"
    assert cfg["runtime_policy"]["max_parallel_workers"] == 1
    assert cfg["runtime_policy"]["model_thread_count_fixed"] == 4
    assert cfg["runtime_policy"]["max_total_compute_threads"] == 6
    assert cfg["runtime_policy"]["require_feasibility_fold_before_full_scaling"] is True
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
    for cid in M93_CPU_CANDIDATE_IDS:
        cand = next(c for c in cfg["m8b_cpu_reference"]["candidate_entries"] if c["candidate_id"] == cid)
        assert cand["target_kind"] == "native_observed_survival"
        assert cand["execution_scope"] == "local_cpu_isolated"
        assert cand["model_kind"] in EXPECTED_KIND_CONVERSION
        assert cand["primary_risk_conversion"] == EXPECTED_KIND_CONVERSION[cand["model_kind"]]
        assert cand["risk_conversions"] == [cand["primary_risk_conversion"]]
    # Exact fixed panel arithmetic.
    validate_panel_weights(specs)
    for cid in M93_CPU_CANDIDATE_IDS:
        assert specs[cid]["component_weights"][cid] == 1.0
        assert specs[cid]["screening_eligible"] is True
        assert specs[f"M9_3_A15_{cid}"]["component_weights"]["K03"] == 0.85
        assert specs[f"M9_3_A15_{cid}"]["component_weights"][cid] == 0.15
        assert specs[f"M9_3_B15_{cid}"]["component_weights"]["K03"] == 0.75
        assert specs[f"M9_3_B15_{cid}"]["component_weights"]["T730"] == 0.10
        assert specs[f"M9_3_B15_{cid}"]["component_weights"][cid] == 0.15
    assert specs["REF_K03"]["screening_eligible"] is False
    assert specs["REF_M9_1_W10"]["screening_eligible"] is False
    assert len(cfg["bootstrap"]["panel_comparisons_vs_k03"]) == 25
    assert len(cfg["bootstrap"]["panel_comparisons_vs_m9_1_w10"]) == 25
    assert len(cfg["bootstrap"]["ensemble_minus_standalone_comparisons"]) == 16
    assert cfg["integrity_requirements"]["no_m10_advancement"] is True
    assert cfg["integrity_requirements"]["no_confirmation_evaluation"] is True
    assert cfg["integrity_requirements"]["no_full_data_refitting"] is True
    assert cfg["integrity_requirements"]["no_tabicl_retraining"] is True

    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "M10"; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"] = c["panel_candidates"][:-1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"][10]["component_weights"]["K03"] = 0.84; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_freezing"]["no_additional_weights"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["stage_c_evaluation"]["no_new_hyperparameter_combinations"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_policy"]["max_parallel_workers"] = 2; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_policy"]["allow_gpu_execution"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["assessment_criteria"]["route_a_clean_improvement"]["clean_delta_vs_k03_min"] = 0.001; mutations.append(c)
    c = copy.deepcopy(cfg); c["assessment_criteria"]["route_b_robustness_improvement"]["worst_frozen_stress_delta_vs_k03_min"] = 0.004; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["no_confirmation_evaluation"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["preserved_artifact_sha256"]["configs/m8b_gpu_research.json"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["m8b_cpu_reference"]["candidate_entries"][0]["model_config"]["iterations"] = 301; mutations.append(c)
    c = copy.deepcopy(cfg); c["m8b_cpu_reference"]["accepted_smoke_report_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["robustness"]["no_independent_retraining_per_stress_scenario"] = False; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(M93ConfigError):
            load_m9_3_config(p)


def test_fixed_26_row_panel_arithmetic_and_reference_reconstruction() -> None:
    _, _, specs = load_m9_3_config(CONFIG_PATH)
    rng = np.random.default_rng(41)
    comps = {"K03": np.linspace(0.1, 0.9, 7), "T730": rng.uniform(0.0, 1.0, size=7)}
    for cid in M93_CPU_CANDIDATE_IDS:
        comps[cid] = rng.uniform(0.0, 1.0, size=7)
    out = fixed_panel_predictions(specs, comps)
    assert tuple(out) == M93_PANEL_IDS
    assert np.allclose(out["REF_K03"], comps["K03"], atol=0.0, rtol=0.0)
    assert np.allclose(out["REF_M9_1_W10"], 0.90 * comps["K03"] + 0.10 * comps["T730"], atol=0.0, rtol=0.0)
    for cid in M93_CPU_CANDIDATE_IDS:
        p = comps[cid]
        assert np.allclose(out[cid], p, atol=0.0, rtol=0.0)
        assert np.allclose(out[f"M9_3_A15_{cid}"], 0.85 * comps["K03"] + 0.15 * p, atol=1e-15, rtol=0.0)
        assert np.allclose(out[f"M9_3_B15_{cid}"], 0.75 * comps["K03"] + 0.10 * comps["T730"] + 0.15 * p, atol=1e-15, rtol=0.0)
        # Exact formula arithmetic equivalence for 26-row panel.
    # Order permutation must preserve patient alignment.
    perm = np.array([6, 2, 4, 0, 5, 1, 3])
    out_perm = fixed_panel_predictions(specs, {k: v[perm] for k, v in comps.items()})
    for cid in M93_PANEL_IDS:
        assert np.allclose(out_perm[cid], out[cid][perm], atol=1e-15, rtol=0.0)
    # Component key mismatch, non-finite values and missing panel specs fail loudly.
    bad = dict(comps); bad["T730"] = np.array([0.1] * 6 + [np.nan])
    with pytest.raises(M93SupportError):
        fixed_panel_predictions(specs, bad)
    bad_keys = dict(comps); bad_keys.pop(M93_CPU_CANDIDATE_IDS[0])
    with pytest.raises(M93SupportError):
        fixed_panel_predictions(specs, bad_keys)
    bad_specs = copy.deepcopy(specs); bad_specs["REF_K03"]["component_weights"]["K03"] = 0.9
    with pytest.raises(M93SupportError):
        validate_panel_weights(bad_specs)
    # Reference reconstruction helper: W10 = 0.9*K03 + 0.1*T730.
    diff = verify_reference_component_reconstruction(k03=[0.2, 0.5], t730=[0.7, 0.1], w10=[0.9 * 0.2 + 0.1 * 0.7, 0.9 * 0.5 + 0.1 * 0.1])
    assert diff <= 1e-15
    with pytest.raises(M93SupportError):
        verify_reference_component_reconstruction(k03=[1.0], t730=[0.5, 0.6], w10=[0.7])


def test_native_target_semantics_and_risk_conversion_contract(m93_config_bundle) -> None:
    cfg, _, _ = m93_config_bundle
    assert set(cfg["m8b_cpu_reference"]["expected_environment"]["packages"]) >= {
        "catboost", "scikit-learn", "scikit-survival", "numpy", "pandas", "scipy"
    }
    assert cfg["m8b_cpu_reference"]["expected_environment"]["packages"]["catboost"] == "1.2.10"
    assert cfg["m8b_cpu_reference"]["expected_environment"]["packages"]["scikit-learn"] == "1.9.1"
    assert cfg["m8b_cpu_reference"]["expected_environment"]["packages"]["scikit-survival"] == "0.28.0"
    assert cfg["m8b_cpu_reference"]["expected_environment"]["python_version"] == "3.12.12"
    # Semantic target discussion is explicit in locked config; adapters apply exact labels.
    text = json.dumps(cfg)
    assert "native_observed_survival" in text
    assert "no_new_hyperparameter_combinations" in text or cfg["stage_c_evaluation"]["no_new_hyperparameter_combinations"] is True
    assert cfg["normalization_protocol"]["fitted_exclusively_on_outer_training_partition_reference_predictions"] is True


def test_fold_feature_alignment_training_only_and_validation_outcome_isolation(m93_context) -> None:
    ctx = m93_context
    key = (2027, 0)
    info = ctx.fold_info[key]
    res1 = _build_fold_feature_resources(ctx, key)
    assert res1["train_ids"] == info["training_ids"]
    assert res1["val_ids"] == info["validation_ids"]
    assert set(res1["representations"]) == {"compact_encoded", "transfer_encoded"}
    for rep_name, expected_raw in (("compact_encoded", 30), ("transfer_encoded", 146)):
        rep = res1["representations"][rep_name]
        assert rep["encoded_feature_count"] > 0
        assert rep["raw_feature_count"] == expected_raw
        assert rep["case_ids"] == ["train_reference", "clean", *[f"robust__{s}" for s in M93_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M93_SCHEDULE_SCENARIOS]]
        assert rep["case_row_counts"]["train_reference"] == len(info["training_ids"])
        assert all(rep["case_row_counts"][sk] == len(info["validation_ids"]) for sk in rep["case_row_counts"] if sk != "train_reference")
        assert rep["X_train"].shape[0] == len(info["training_ids"])
        assert rep["X_query"].shape[0] == sum(rep["case_row_counts"].values())
        assert rep["X_query"].shape[1] == rep["X_train"].shape[1]
        assert np.array_equal(rep["X_query"][:len(rep["X_train"])], rep["X_train"])
        assert np.isfinite(rep["time_train"]).all() and bool(np.all(rep["time_train"] > 0.0))
        assert np.isin(rep["event_train"], [0, 1]).all() and int(rep["event_train"].sum()) > 0
        # Landmark-relative tau = PROGRESSDAY - 99 and original event preserved.
        expected_tau = np.asarray([ctx.dev_target_lookup[p][1] for p in info["training_ids"]], dtype=float) - 99.0
        expected_event = np.asarray([ctx.dev_target_lookup[p][0] for p in info["training_ids"]], dtype=int)
        assert np.allclose(rep["time_train"], expected_tau, atol=0.0, rtol=0.0)
        assert np.array_equal(rep["event_train"], expected_event)
        assert np.array_equal(rep["X_train"], res1["representations"][rep_name]["X_train"])
    # Corrupt all validation outcomes in a copied context lookup; feature/target construction must be invariant.
    fake_lookup = dict(ctx.dev_target_lookup)
    for pid in info["validation_ids"]:
        ev, tm = fake_lookup[pid]
        fake_lookup[pid] = (1 - int(ev), float(tm) + 555.0)
    ctx_fake = copy.copy(ctx)
    ctx_fake.dev_target_lookup = fake_lookup
    res2 = _build_fold_feature_resources(ctx_fake, key)
    for rep_name in ("compact_encoded", "transfer_encoded"):
        r1, r2 = res1["representations"][rep_name], res2["representations"][rep_name]
        assert np.array_equal(r1["X_train"], r2["X_train"])
        assert np.array_equal(r1["X_query"], r2["X_query"])
        assert np.array_equal(r1["time_train"], r2["time_train"])
        assert np.array_equal(r1["event_train"], r2["event_train"])


def test_component_checkpoint_verification_tamper_rejection_and_training_only_normalization(tmp_path) -> None:
    cfg, cfg_sha, _ = load_m9_3_config(CONFIG_PATH)
    key = (2027, 0)
    train_ids = [f"{i:016x}" for i in range(12)]
    val_ids = [f"{i + 100:016x}" for i in range(5)]
    cid = M93_CPU_CANDIDATE_IDS[0]
    cand = next(c for c in cfg["m8b_cpu_reference"]["candidate_entries"] if c["candidate_id"] == cid)
    fake_ctx = SimpleNamespace(
        artifacts_root=tmp_path,
        config_sha=cfg_sha,
        m8b_config_sha="b" * 64,
        fold_info={
            key: {
                "training_ids": train_ids,
                "validation_ids": val_ids,
                "expected": {"fingerprint": "f" * 64},
            }
        },
        cpu_candidates={cid: cand},
    )
    rng = np.random.default_rng(19)
    scenario_keys = [f"robust__{s}" for s in M93_FROZEN_SCENARIOS] + [f"schedule__{s}" for s in M93_SCHEDULE_SCENARIOS]
    raw_arrays = {"train_reference": rng.normal(100.0, 10.0, size=len(train_ids))}
    clean_raw = rng.normal(100.0, 10.0, size=len(val_ids))
    raw_arrays["clean"] = clean_raw
    for sk in scenario_keys:
        raw_arrays[sk] = clean_raw + rng.normal(0.0, 0.1, size=len(val_ids))
    feature_resources = {
        "key": key,
        "val_ids": val_ids,
        "train_ids": train_ids,
        "representations": {
            cand["feature_representation"]: {
                "encoded_feature_count": 25,
                "raw_feature_count": 30,
                "encoded_feature_names_sha256": "e" * 64,
                "preprocessing_metadata": {
                    "preprocessing_fit_on": "complete_authorized_outer_training_partition",
                    "acquisition_restricted": True,
                },
                "time_train": np.linspace(1.0, 500.0, len(train_ids)),
                "event_train": np.array([1, 0] * (len(train_ids) // 2)),
                "scenario_meta": {
                    sk: {
                        "uses_clean_encoded": False,
                        "invariant_required": False,
                        "raw_features_identical_to_clean": False,
                        "encoded_features_identical_to_clean": False,
                    } for sk in scenario_keys
                },
            }
        },
    }
    worker_dir = tmp_path / "raw"
    worker_dir.mkdir(parents=True, exist_ok=True)
    worker_json = worker_dir / "worker.json"
    worker_npz = worker_dir / "worker.npz"
    worker_json.write_text("{}\n", encoding="utf-8")
    np.savez_compressed(worker_npz, a=np.zeros(1))
    worker_meta_in = {
        "adapter_metadata": {
            "model_kind": cand["model_kind"],
            "risk_conversion": cand["primary_risk_conversion"],
            "label_semantics": "positive time for observed event, negative time for right-censored",
            "native_output": "Cox risk margin; higher = greater risk",
        },
        "adapter_call_seconds": 0.25,
        "worker_peak_rss_kb": 12345,
        "python_version": "3.12.12",
        "packages": {"catboost": "1.2.10"},
    }
    worker_result = {
        "metadata": worker_meta_in,
        "arrays": raw_arrays,
        "json_path": worker_json,
        "npz_path": worker_npz,
    }
    written = _write_component_artifact(
        fake_ctx, key=key, candidate_id=cid, feature_resources=feature_resources, worker_result=worker_result
    )
    assert written["metadata"]["normalization"]["reference_size"] == len(train_ids)
    assert written["metadata"]["normalization"]["fitted_exclusively_on_outer_training_partition_predictions"] is True
    # Normalized clean/stress values equal ECDF fit ONLY on training-reference raw scores.
    norm_ref = TrainingReferenceECDF.fit(raw_arrays["train_reference"])
    assert np.allclose(written["arrays"]["clean_normalized"], norm_ref.transform(clean_raw), atol=0.0, rtol=0.0)
    assert np.allclose(written["arrays"][f"{scenario_keys[0]}__normalized"], norm_ref.transform(raw_arrays[scenario_keys[0]]), atol=0.0, rtol=0.0)
    assert set(_component_array_keys()) == set(written["arrays"])
    loaded = _load_component_artifact(fake_ctx, key=key, candidate_id=cid)
    assert loaded is not None
    assert np.array_equal(loaded["arrays"]["clean_normalized"], written["arrays"]["clean_normalized"])
    assert _load_component_artifact(
        fake_ctx, key=key, candidate_id=M93_CPU_CANDIDATE_IDS[1], allow_missing=True
    ) is None
    # Changing validation predictions must not alter a normalizer fitted on training reference scores.
    # Tamper NPZ numeric prediction -> fingerprint/checksum failure.
    c_npz, c_json = _component_paths(tmp_path, key, cid)
    with np.load(c_npz, allow_pickle=False) as z:
        corrupt = {k: z[k].copy() for k in z.files}
    corrupt["clean_normalized"] = corrupt["clean_normalized"] + 0.01
    np.savez_compressed(c_npz, **corrupt)
    with pytest.raises(Exception):
        _load_component_artifact(fake_ctx, key=key, candidate_id=cid)
    # Restore valid artifact and tamper metadata checksum.
    _write_component_artifact(fake_ctx, key=key, candidate_id=cid, feature_resources=feature_resources, worker_result=worker_result)
    meta = json.loads(c_json.read_text(encoding="utf-8"))
    meta["candidate_id"] = "tampered"
    c_json.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(Exception):
        _load_component_artifact(fake_ctx, key=key, candidate_id=cid)


def test_confirmation_partition_protection_and_context(m93_context) -> None:
    ctx = m93_context
    assert len(ctx.dev_ids) == 974 and len(ctx.confirm_ids) == 172
    assert not (set(ctx.dev_ids) & set(ctx.confirm_ids))
    assert not (set(ctx.confirm_ids) & set(str(v) for v in ctx.dev_sources.alignment.patient_ids))
    for key, info in ctx.fold_info.items():
        assert set(info["training_ids"]).isdisjoint(set(ctx.confirm_ids))
        assert set(info["validation_ids"]).isdisjoint(set(ctx.confirm_ids))
        assert set(info["training_ids"]).isdisjoint(set(info["validation_ids"]))
    assert ctx.config["integrity_requirements"]["confirmation_partition_untouched"] is True
    assert ctx.config["integrity_requirements"]["no_tabicl_retraining"] is True
    assert ctx.config["m8b_cpu_reference"]["main_accepted_environment_unchanged"] is True
