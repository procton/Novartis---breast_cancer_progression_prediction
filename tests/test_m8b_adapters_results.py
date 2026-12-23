from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m8b.adapters import (
    AdapterDependencyError,
    BlockedModelError,
    MitraV2Adapter,
    ModelAdapterError,
    NativeSurvivalAdapter,
    TabICLV2Adapter,
    build_candidate_adapter,
)
from novartis_pfs.m8b.config import candidate_by_id, load_m8b_config
from novartis_pfs.m8b.cpu_survival import CpuSurvivalError, predict_cpu_candidate
from novartis_pfs.m8b.preflight import (
    make_synthetic_preflight_fixture,
    representative_preflight_candidates,
    run_preflight_for_candidate,
    run_preflight_suite,
)
from novartis_pfs.m8b.results import (
    ResultBundleError,
    build_result_bundle_payload,
    import_result_bundle,
    sha256_file,
    validate_public_payload,
    verify_and_import_private_oof,
    verify_result_bundle_file,
    write_private_oof_artifact,
    write_result_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8b_gpu_research.json"


class FakeMitraBackend:
    execution_mode = "in_process"
    multi_query_strategy = "mock_single_call_fit_predict_many"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.fit_count = 0
        self.release_count = 0

    def fit_predict_zero_shot(self, checkpoint_dir, X_train, y_train, X_query_concat, config, device, seed):
        self.fit_count += 1
        self.calls.append({"kind": "zero_shot", "n_train": len(X_train), "n_query": len(X_query_concat), "seed": seed, "device": device})
        return 1000.0 - 200.0 * np.asarray(X_query_concat, dtype=float)[:, 0]

    def fit_predict_fine_tune(self, checkpoint_dir, X_train, y_train, X_inner_val, y_inner_val, X_query_concat, config, device, seed):
        self.fit_count += 1
        self.calls.append(
            {
                "kind": "fine_tune",
                "n_train": len(X_train),
                "n_val": len(X_inner_val),
                "n_query": len(X_query_concat),
                "seed": seed,
                "device": device,
            }
        )
        return 900.0 - 150.0 * np.asarray(X_query_concat, dtype=float)[:, 0] + 1e-12 * seed

    def release_fitted(self, fitted=None) -> None:
        self.release_count += 1


class FakeTabICLBackend:
    execution_mode = "in_process"
    multi_query_strategy = "mock_explicit_initialize_fit_predict_many_release"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.initialize_count = 0
        self.fit_count = 0
        self.predict_count = 0
        self.release_count = 0

    def initialize_zero_shot(self, checkpoint_path, config, device, seed):
        self.initialize_count += 1
        self.calls.append({"kind": "zero_shot_initialize", "n_estimators": config.get("n_estimators"), "seed": seed})
        return {"kind": "zero_shot", "seed": seed, "n_estimators": config.get("n_estimators")}

    def fit_zero_shot(self, model, X_train, y_train):
        self.fit_count += 1
        self.calls.append({"kind": "zero_shot_fit", "n_train": len(X_train)})
        model = dict(model)
        model["fit_rows"] = len(X_train)
        return model

    def predict_zero_shot(self, model, X_query):
        self.predict_count += 1
        self.calls.append({"kind": "zero_shot_predict", "n_query": len(X_query)})
        return 800.0 - 100.0 * np.asarray(X_query, dtype=float)[:, 0] + 1e-12 * int(model["seed"])

    def initialize_fine_tune(self, checkpoint_path, config, device, seed):
        self.initialize_count += 1
        self.calls.append({"kind": "fine_tune_initialize", "seed": seed, "weight_decay": config.get("weight_decay")})
        return {"kind": "fine_tune", "seed": seed, "weight_decay": config.get("weight_decay")}

    def fit_fine_tune(self, model, X_train, y_train, X_inner_val, y_inner_val):
        self.fit_count += 1
        self.calls.append(
            {
                "kind": "fine_tune_fit",
                "n_train": len(X_train),
                "n_val": len(X_inner_val),
                "seed": int(model["seed"]),
            }
        )
        model = dict(model)
        model["fit_rows"] = len(X_train)
        model["val_rows"] = len(X_inner_val)
        return model

    def predict_fine_tune(self, model, X_query):
        self.predict_count += 1
        self.calls.append({"kind": "fine_tune_predict", "seed": int(model["seed"]), "n_query": len(X_query)})
        return 700.0 - 80.0 * np.asarray(X_query, dtype=float)[:, 0] + 1e-9 * int(model["seed"])

    def release_fitted(self, fitted=None) -> None:
        self.release_count += 1


def _context(queries: dict | None = None) -> dict:
    fixture = make_synthetic_preflight_fixture()
    q = queries or {"clean": {"X": fixture["queries"]["clean"]["X"], "presence": fixture["queries"]["clean"]["presence"]}}
    return {
        "full_train": fixture["full_train"],
        "inner_train": fixture["inner_train"],
        "inner_val": fixture["inner_val"],
        "queries": q,
        "feature_block_layout": fixture["feature_block_layout"],
    }


def test_mitra_adapters_contracts_sign_training_only_and_ensemble() -> None:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    fixture = make_synthetic_preflight_fixture()
    X_query = fixture["queries"]["clean"]["X"]

    # Zero-shot: predicted RMST negated to risk; one upstream fit/predict call regardless of query-case count.
    zb = FakeMitraBackend()
    cand = candidate_by_id(cfg, "MITRA_V2_ZEROSHOT_RMST730_COMPACT")
    adapter = MitraV2Adapter(cand, config=cfg, model_root=None, device="cuda", backend=zb, skip_asset_verification=True)
    result = adapter.predict_cases(_context())
    expected_risk = -(1000.0 - 200.0 * X_query[:, 0])
    assert np.allclose(result["case_predictions"]["clean"], expected_risk)
    assert zb.fit_count == 1 and zb.calls[0]["kind"] == "zero_shot"
    assert zb.calls[0]["n_train"] == len(fixture["full_train"]["X"]) and zb.release_count == 1
    assert result["metadata"]["allow_auto_download"] is False and result["metadata"]["external_pretrained_weights_used"] is True
    assert result["metadata"]["offline_loading_required"] is True
    assert result["metadata"]["fit_predict_lifecycle"]["fit_count"] == 1
    assert result["resources"]["fit_count"] == 1
    assert result["resources"]["timing_measurement_status"] == "TOTAL_WALL_AND_RELEASE_ONLY"

    # Fit count is independent of number of query cases (1 vs 5 query cases => exactly 1 fit).
    one_query = {"clean": {"X": X_query, "presence": fixture["queries"]["clean"]["presence"]}}
    zb_one = FakeMitraBackend()
    adapter_one = MitraV2Adapter(cand, config=cfg, model_root=None, device="cuda", backend=zb_one, skip_asset_verification=True)
    result_one = adapter_one.predict_cases(_context(one_query))
    assert zb_one.fit_count == 1 and len(zb_one.calls) == 1
    assert result_one["resources"]["fit_count"] == 1
    assert np.allclose(result_one["case_predictions"]["clean"], expected_risk)

    # Fine-tune: inner-training partition only; inner validation never the outer query; one fit call for all cases.
    fb = FakeMitraBackend()
    cand_ft = candidate_by_id(cfg, "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT")
    adapter_ft = MitraV2Adapter(cand_ft, config=cfg, model_root=None, device="cuda", backend=fb, skip_asset_verification=True)
    ctx = _context({"clean": {"X": fixture["queries"]["clean"]["X"], "X_inner": fixture["queries"]["clean"]["X"]}})
    result_ft = adapter_ft.predict_cases(ctx)
    call = fb.calls[0]
    assert call["kind"] == "fine_tune" and call["n_train"] == len(fixture["inner_train"]["X"])
    assert call["n_val"] == len(fixture["inner_val"]["X"]) and call["n_query"] == len(X_query)
    assert fb.fit_count == 1 and fb.release_count == 1
    assert np.allclose(result_ft["case_predictions"]["clean"], -(900.0 - 150.0 * X_query[:, 0]))

    # Missing inner split fails loudly.
    bad_ctx = _context()
    bad_ctx.pop("inner_train")
    with pytest.raises(ModelAdapterError):
        adapter_ft.predict_cases(bad_ctx)

    # Supported inference ensemble: equal weights, one fit per component (2 total), no validation-fitted weights.
    eb = FakeMitraBackend()
    cand_ens = candidate_by_id(cfg, "MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT")
    adapter_ens = MitraV2Adapter(cand_ens, config=cfg, model_root=None, device="cuda", backend=eb, skip_asset_verification=True)
    ctx_ens = _context({"clean": {"X": fixture["queries"]["clean"]["X"], "X_inner": fixture["queries"]["clean"]["X"]}})
    result_ens = adapter_ens.predict_cases(ctx_ens)
    risk_zs = -(1000.0 - 200.0 * X_query[:, 0])
    risk_ft = -(900.0 - 150.0 * X_query[:, 0])
    assert np.allclose(result_ens["case_predictions"]["clean"], 0.5 * risk_zs + 0.5 * risk_ft)
    assert [c["kind"] for c in eb.calls] == ["zero_shot", "fine_tune"]
    assert eb.fit_count == 2 and eb.release_count == 2
    assert result_ens["metadata"]["fit_predict_lifecycle"]["fit_count"] == 2
    assert len(result_ens["metadata"]["ensemble_components"]) == 2
    assert all(c["weight"] == 0.5 for c in result_ens["metadata"]["ensemble_components"])

    # Missing asset files fail loudly without fake backend; blocked model instantiation fails.
    with pytest.raises(ModelAdapterError):
        MitraV2Adapter(cand, config=cfg, model_root=None, device="cuda", backend=None, skip_asset_verification=False).predict_cases(_context())
    with pytest.raises(BlockedModelError):
        build_candidate_adapter(
            {"candidate_id": "X", "family": "tabpfn_3_5", "model_kind": "tabpfn_zero_shot", "execution_enabled": False},
            config=cfg,
        )


def test_tabicl_adapters_estimators_seeds_bagging_and_inner_validation() -> None:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    fixture = make_synthetic_preflight_fixture()
    X_query = fixture["queries"]["clean"]["X"]
    for cid, expected_n in (
        ("TABICL_V2_PSEUDO_RMST730_COMPACT", 8),
        ("TABICL_V2_PSEUDO_RMST730_COMPACT_E16", 16),
        ("TABICL_V2_PSEUDO_RMST730_COMPACT_E32", 32),
    ):
        fb = FakeTabICLBackend()
        cand = candidate_by_id(cfg, cid)
        adapter = TabICLV2Adapter(cand, config=cfg, device="cuda", backend=fb, skip_asset_verification=True)
        res = adapter.predict_cases(_context())
        assert fb.initialize_count == 1 and fb.fit_count == 1 and fb.predict_count == 1 and fb.release_count == 1
        assert fb.calls[0]["kind"] == "zero_shot_initialize" and fb.calls[0]["n_estimators"] == expected_n
        assert np.allclose(res["case_predictions"]["clean"], -(800.0 - 100.0 * X_query[:, 0]))
        assert res["metadata"]["allow_auto_download"] is False
        assert res["metadata"]["fit_predict_lifecycle"]["fit_count"] == 1
        assert res["resources"]["fit_count"] == 1
        assert res["resources"]["model_loading_seconds"] is not None
        assert res["resources"]["fit_seconds"] is not None and res["resources"]["inference_seconds"] is not None
        assert res["resources"]["release_seconds"] is not None
        assert res["resources"]["timing_measurement_status"] == "SEPARATE_INIT_FIT_INFERENCE_RELEASE_MEASURED"

    # Fit count independent of number of query cases (5 cases => still 1 initialize/fit, 5 predicts, 1 release).
    fb_multi = FakeTabICLBackend()
    cand = candidate_by_id(cfg, "TABICL_V2_PSEUDO_RMST730_COMPACT")
    adapter_multi = TabICLV2Adapter(cand, config=cfg, device="cuda", backend=fb_multi, skip_asset_verification=True)
    all_queries = dict(fixture["queries"])
    res_multi = adapter_multi.predict_cases(_context(all_queries))
    assert fb_multi.initialize_count == 1 and fb_multi.fit_count == 1 and fb_multi.release_count == 1
    assert fb_multi.predict_count == len(all_queries)
    assert len(res_multi["case_predictions"]) == len(all_queries)

    # Fine-tune multi-seed averaging; one initialize/fit per seed (3 fits), all query cases predicted from each retained model.
    fb = FakeTabICLBackend()
    cand = candidate_by_id(cfg, "TABICL_V2_FINETUNE_RMST730_COMPACT")
    adapter = TabICLV2Adapter(cand, config=cfg, device="cuda", backend=fb, skip_asset_verification=True)
    ctx = _context({"clean": {"X": fixture["queries"]["clean"]["X"], "X_inner": fixture["queries"]["clean"]["X"]}})
    res = adapter.predict_cases(ctx)
    assert len(fb.calls) > 0
    assert fb.initialize_count == fb.fit_count == fb.release_count == 3  # seeds [0,1,2], n_bags == 1
    assert fb.predict_count == 3
    fit_calls = [c for c in fb.calls if c["kind"] == "fine_tune_fit"]
    assert [c["seed"] for c in fit_calls] == [0, 1, 2]
    assert all(c["n_train"] == len(fixture["inner_train"]["X"]) for c in fit_calls)
    assert all(c["n_val"] == len(fixture["inner_val"]["X"]) for c in fit_calls)
    expected_mean_y = np.mean([700.0 - 80.0 * X_query[:, 0] + 1e-9 * s for s in (0, 1, 2)], axis=0)
    assert np.allclose(res["case_predictions"]["clean"], -expected_mean_y)
    assert res["metadata"]["finetune_seeds"] == [0, 1, 2]
    assert res["metadata"]["early_stopping_uses_inner_validation_only"] is True
    assert res["metadata"]["fit_predict_lifecycle"]["fit_count"] == 3
    assert res["metadata"]["fit_predict_lifecycle"]["predict_call_count"] == 3

    # Bagged fine-tune: seeds [0,1] x 4 bags = 8 initialize/fit/release call pairs; each bag strictly subset of inner training rows.
    fb_bag = FakeTabICLBackend()
    cand_bag = candidate_by_id(cfg, "TABICL_V2_FINETUNE_BAGGED_RMST730_COMPACT")
    adapter_bag = TabICLV2Adapter(cand_bag, config=cfg, device="cuda", backend=fb_bag, skip_asset_verification=True)
    res_bag = adapter_bag.predict_cases(ctx)
    assert fb_bag.initialize_count == fb_bag.fit_count == fb_bag.release_count == 8
    assert fb_bag.predict_count == 8
    fit_calls_bag = [c for c in fb_bag.calls if c["kind"] == "fine_tune_fit"]
    assert all(c["n_train"] < len(fixture["inner_train"]["X"]) for c in fit_calls_bag)
    assert all(c["n_val"] == len(fixture["inner_val"]["X"]) for c in fit_calls_bag)
    assert res_bag["metadata"]["num_bag_folds"] == 4 and res_bag["metadata"]["predictive_fit_combinations"] == 8
    assert res_bag["metadata"]["fit_predict_lifecycle"]["fit_count"] == 8
    assert np.isfinite(res_bag["case_predictions"]["clean"]).all()

    # Multi-query-case count does not change fit count: 5 cases with bagged config still 8 fits, 40 predict calls, 8 releases.
    fb_bag_multi = FakeTabICLBackend()
    adapter_bag_multi = TabICLV2Adapter(cand_bag, config=cfg, device="cuda", backend=fb_bag_multi, skip_asset_verification=True)
    res_bag_multi = adapter_bag_multi.predict_cases(_context({k: {"X": v["X"], "X_inner": v["X"]} for k, v in fixture["queries"].items()}))
    assert fb_bag_multi.fit_count == 8 and fb_bag_multi.initialize_count == 8 and fb_bag_multi.release_count == 8
    assert fb_bag_multi.predict_count == 8 * len(fixture["queries"])
    assert len(res_bag_multi["case_predictions"]) == len(fixture["queries"])

    # Missing inner validation fails.
    no_inner = _context()
    no_inner.pop("inner_val")
    with pytest.raises(ModelAdapterError):
        adapter.predict_cases(no_inner)


def test_native_adapter_fake_backend_and_cpu_adapter_dependency_failure() -> None:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    fixture = make_synthetic_preflight_fixture()
    recorded = {}

    def fake_native(**kwargs):
        recorded.update(kwargs)
        preds = {cid: -500.0 + 50.0 * qx[:, 0] for cid, (qx, _qp) in kwargs["query_matrices"].items()}
        return {
            "case_predictions": preds,
            "metadata": {
                "seed_ensemble_rule": kwargs["config"]["seed_ensemble_rule"],
                "parameter_count": 1234,
                "model_loading_seconds": 0.01,
                "fit_seconds": 0.2,
                "inference_seconds": 0.03,
                "release_seconds": 0.02,
                "timing_measurement_status": "SEPARATE_MODEL_BUILD_FIT_INFERENCE_RELEASE_MEASURED",
                "fit_count": 1,
                "predict_call_count": len(kwargs["query_matrices"]),
                "lifecycle": {"fit_count": 1, "predict_call_count": len(kwargs["query_matrices"])},
            },
            "resources": {"wall_seconds": 0.5},
        }

    cand = candidate_by_id(cfg, "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER")
    adapter = NativeSurvivalAdapter(cand, config=cfg, device="cuda", backend=fake_native)
    res = adapter.predict_cases(_context())
    assert recorded["block_dims"] == fixture["feature_block_layout"]["block_dims"]
    assert recorded["X_train"].shape[0] == len(fixture["full_train"]["X"])
    assert np.isfinite(res["case_predictions"]["clean"]).all()
    assert res["metadata"]["external_pretrained_weights_used"] is False
    assert res["metadata"]["feature_block_dims"] == fixture["feature_block_layout"]["block_dims"]
    assert res["case_predictions"]["clean"].shape == (len(fixture["queries"]["clean"]["X"]),)

    # Missing layout or presence masks fail loudly.
    ctx = _context()
    ctx.pop("feature_block_layout")
    with pytest.raises(ModelAdapterError):
        adapter.predict_cases(ctx)

    # CPU adapter dependency failure in the main accepted environment (no catboost/sksurv installed there).
    cpu_cand = candidate_by_id(cfg, "CPU_CATBOOST_COX_COMPACT")
    try:
        import catboost  # noqa: F401
        has_catboost = True
    except Exception:
        has_catboost = False
    if not has_catboost:
        with pytest.raises(CpuSurvivalError):
            predict_cpu_candidate(cpu_cand, np.zeros((4, 2)), [1, 2, 3, 4], [1, 0, 1, 0], np.zeros((2, 2)))


def test_preflight_fake_adapters_and_blocked_exclusion() -> None:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    fixtures = make_synthetic_preflight_fixture()
    # representative list includes only executable GPU model kinds and no blocked families.
    reps = representative_preflight_candidates(cfg)
    kinds = {c["model_kind"] for c in reps}
    assert kinds == {"mitra_zero_shot", "mitra_finetune", "mitra_ensemble", "tabicl_zero_shot", "tabicl_finetune", "native_discrete_time"}
    assert all("BLOCKED" not in cfg["model_compliance"][c["family"]]["status"] for c in reps)

    fake_backend = FakeMitraBackend()
    rec = run_preflight_for_candidate(
        candidate_by_id(cfg, "MITRA_V2_ZEROSHOT_RMST730_COMPACT"),
        cfg,
        model_root=None,
        device="cpu",
        backend=fake_backend,
        skip_asset_verification=True,
        check_cpu_parity=True,
    )
    assert rec["status"] == "PASS"
    assert rec["synthetic_only"] is True and rec["uses_real_patient_data"] is False
    assert rec["direction_spearman"] == pytest.approx(1.0)
    assert rec["query_invariance"]["query_order_max_abs_diff"] == 0.0
    assert rec["query_invariance"]["batch_composition_max_abs_diff"] == 0.0
    assert rec["query_invariance"]["same_fitted_state_query_case_count"] == 5
    assert rec["independent_model_refit_reproducibility"]["independent_refit_max_abs_diff"] == 0.0
    assert rec["checks"]["query_order_invariance"] is True
    assert rec["checks"]["batch_composition_invariance"] is True
    assert rec["checks"]["independent_model_refit_reproducibility"] is True
    assert rec["checks"]["fit_predict_lifecycle_recorded"] is True
    assert rec["resources"]["fit_count"] == 1
    assert rec["gpu_memory_measurement_summary"]["status"] == "NOT_APPLICABLE_NON_CUDA_DEVICE"
    # First call: Mittra zero-shot fit once; second call independent refit; CPU parity third fit. 3 fits total.
    assert fake_backend.fit_count == 3
    assert rec["cpu_gpu_parity"]["status"] == "PASS"
    # Fake backend with multiple query cases already proved one fit/predict call per component without refitting per case.

    blocked_result = run_preflight_for_candidate(
        cfg["blocked_candidate_configurations"][0], cfg, model_root=None, device="cpu", backend=None,
        skip_asset_verification=True, check_cpu_parity=False,
    )
    assert blocked_result["status"] == "FAILED"
    assert blocked_result["error"]["error_type"] in {"BlockedModelError", "ModelAdapterError"}


def _valid_preflight_bundle(tmp_path: Path) -> tuple[Path, Path, dict]:
    cfg, sha = load_m8b_config(CONFIG_PATH)
    fixture = make_synthetic_preflight_fixture()
    cand = candidate_by_id(cfg, "MITRA_V2_ZEROSHOT_RMST730_COMPACT")
    rec = run_preflight_for_candidate(
        cand, cfg, model_root=None, device="cpu", backend=FakeMitraBackend(),
        skip_asset_verification=True, check_cpu_parity=True,
    )
    data = {
        "bundle_type": "gpu_preflight",
        "checkpoint_fingerprints": {"MITRA_V2_ZEROSHOT_RMST730_COMPACT": {"external_checkpoint_required": True}},
        "candidates": {"MITRA_V2_ZEROSHOT_RMST730_COMPACT": rec},
        "failures": {},
        "aggregate_metrics": {"synthetic_only": True, "candidate_count": 1, "all_status_pass": True},
        "resume_status": {"phase": "phase_1_preflight", "budget_stop": False},
        "blocked_models": {"tabpfn_3_5": cfg["model_compliance"]["tabpfn_3_5"]},
        "preflight_metrics": {"wall_seconds": 0.01},
    }
    payload = build_result_bundle_payload(
        data,
        config=cfg,
        config_sha256=sha,
        code_provenance={
            "notebook_name": "m8b_gpu_preflight.ipynb",
            "notebook_sha256": "a" * 64,
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": cfg["starting_checkpoint"],
            "library_versions": {"numpy": "2.5.5"},
        },
        runtime_environment={"python_version": "3.13.7", "gpu_environment": {"cuda_available": False}},
    )
    path = tmp_path / "preflight_bundle.json"
    out = write_result_bundle(payload, path)
    return path, Path(out["checksum_path"]), payload


def test_result_bundle_tamper_validation_import_and_privacy(tmp_path: Path) -> None:
    cfg, sha = load_m8b_config(CONFIG_PATH)
    bundle_path, checksum_path, payload = _valid_preflight_bundle(tmp_path)
    verified = verify_result_bundle_file(bundle_path, checksum_path=checksum_path)
    assert verified["config_sha256"] == sha and verified["bundle_type"] == "gpu_preflight"
    assert verified["contains_real_patient_data"] is False

    # Tampered bundle fails file checksum; tampered sidecar fails; missing sidecar fails.
    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(bundle_path.read_bytes() + b" ")
    with pytest.raises(ResultBundleError):
        verify_result_bundle_file(tampered, checksum_path=checksum_path)
    bad_sidecar = tmp_path / "bad.sha256"
    bad_sidecar.write_text("0" * 64 + "  preflight_bundle.json\n", encoding="utf-8")
    with pytest.raises(ResultBundleError):
        verify_result_bundle_file(bundle_path, checksum_path=bad_sidecar)
    with pytest.raises(ResultBundleError):
        verify_result_bundle_file(bundle_path, checksum_path=tmp_path / "missing.sha256")

    # Embedded payload sha tamper (even with recomputed file sidecar) fails.
    envelope = json.loads(bundle_path.read_text(encoding="utf-8"))
    envelope["payload"]["aggregate_metrics"]["candidate_count"] = 99
    tampered2 = tmp_path / "payload_tampered.json"
    tampered2.write_text(json.dumps(envelope), encoding="utf-8")
    digest = sha256_file(tampered2)
    bad_sidecar2 = tmp_path / "payload_tampered.json.sha256"
    bad_sidecar2.write_text(f"{digest}  payload_tampered.json\n", encoding="utf-8")
    with pytest.raises(ResultBundleError):
        verify_result_bundle_file(tampered2, checksum_path=bad_sidecar2)

    # Forbidden patient-level/secret keys are rejected in public bundle payloads.
    bad = json.loads(json.dumps(payload))
    bad["candidates"]["MITRA_V2_ZEROSHOT_RMST730_COMPACT"]["patient_ids"] = ["bad"]
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad)
    bad2 = json.loads(json.dumps(payload))
    bad2["candidates"]["MITRA_V2_ZEROSHOT_RMST730_COMPACT"]["status"] = "PASS"
    bad2["candidates"]["MITRA_V2_ZEROSHOT_RMST730_COMPACT"]["checks"]["finite_predictions"] = False
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad2)

    # Wrong expected config sha / split fingerprint fails.
    bad_cfg = json.loads(json.dumps(payload))
    bad_cfg["split_fingerprints"]["m3_config_sha256"] = "0" * 64
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad_cfg)

    # Import writes aggregate summary to explicit destination (outside repo allowed in test).
    dest = tmp_path / "imported"
    result = import_result_bundle(bundle_path, destination=dest, checksum_path=checksum_path, config_path=CONFIG_PATH)
    assert result["summary"]["public_bundle_validated"] is True
    assert result["summary"]["patient_level_oof_imported"] is False
    assert (dest / "imported_result_summary.json").is_file()
    # Import into committed report path is rejected by destination policy.
    with pytest.raises(ResultBundleError):
        import_result_bundle(bundle_path, destination=REPO_ROOT / "reports" / "forbidden_import", checksum_path=checksum_path, config_path=CONFIG_PATH)

    # CLI success/failure.
    from novartis_pfs.cli import main as cli_main

    cli_dest = tmp_path / "cli_imported"
    assert cli_main(["m8b-import-results", "--bundle", str(bundle_path), "--checksum", str(checksum_path), "--destination", str(cli_dest), "--config", str(CONFIG_PATH)]) == 0
    assert (cli_dest / "imported_result_summary.json").is_file()
    assert cli_main(["m8b-import-results", "--bundle", str(tampered), "--checksum", str(checksum_path), "--destination", str(tmp_path / "cli_bad"), "--config", str(CONFIG_PATH)]) == 1

    # Private OOF must be under explicit private directory, never in public payload.
    private_dir = tmp_path / "private"
    manifest = write_private_oof_artifact(
        predictions_by_candidate={"CAND": {"fold_0": [0.1, 0.2, 0.3]}},
        patient_ids=["p1", "p2", "p3"],
        destination_dir=private_dir,
        config_sha256=sha,
    )
    assert manifest["private_patient_level_oof"] is True and manifest["must_never_be_committed_or_published"] is True
    private_file = private_dir / manifest["filename"]
    imported_priv = verify_and_import_private_oof(
        private_file,
        destination=tmp_path / "private_imported" / "private",
        expected_sha256=manifest["sha256"],
    )
    assert imported_priv["private_only"] is True
    with pytest.raises(ResultBundleError):
        write_private_oof_artifact(
            predictions_by_candidate={"CAND": {"fold_0": [0.1]}},
            patient_ids=["p1"],
            destination_dir=tmp_path / "not_private_named",
            config_sha256=sha,
        )


def test_campaign_bundle_validation_recomputes_aggregate_and_rejects_incomplete_pass(tmp_path: Path) -> None:
    cfg, sha = load_m8b_config(CONFIG_PATH)
    folds = []
    for i in range(5):
        folds.append(
            {
                "repeat_seed": 2027,
                "outer_fold": i,
                "split_fingerprint": cfg["validation"]["outer_fold_sha256"][f"2027:{i}"],
                "status": "COMPLETE",
                "c_index": 0.62 + 0.01 * i,
                "n_patients": 200,
                "events": 100,
                "censored": 100,
                "comparable_pairs": 5000,
            }
        )
    mean = float(np.mean([f["c_index"] for f in folds]))
    cands = {
        "FAKE_STAGE_B": {
            "candidate_id": "FAKE_STAGE_B",
            "status": "PASS",
            "folds": folds,
            "aggregate_metrics": {"primary_mean_outer_fold_c_index": mean},
        }
    }
    data = {
        "bundle_type": "research_campaign",
        "campaign_phase": "stage_b_screen",
        "candidates": cands,
        "failures": {},
        "resume_status": {"phase": "stage_b_screen", "computed_new_folds": 5, "reused_checkpoints": 0, "pending_fold_count": 0, "budget_stop": False},
        "aggregate_metrics": {"stage": "B", "fold_count": 5},
        "checkpoint_fingerprints": {},
        "private_oof_manifest": {},
        "phase_status": "PASS",
        "budget": {"time_budget_seconds": 10, "wall_seconds_used": 1},
        "blocked_models": {},
        "preflight_gate": {
            "verified": True,
            "preflight_bundle_file_sha256": "a" * 64,
            "applicable_model_kinds": ["tabicl_zero_shot"],
        },
        "phase_authorization": {},
    }
    payload = build_result_bundle_payload(
        data,
        config=cfg,
        config_sha256=sha,
        code_provenance={
            "notebook_name": "m8b_gpu_foundation_screening.ipynb",
            "notebook_sha256": "b" * 64,
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": cfg["starting_checkpoint"],
            "library_versions": {"numpy": "2.5.5"},
        },
        runtime_environment={"python_version": "3.13.7"},
    )
    validate_public_payload(payload)
    bad = json.loads(json.dumps(payload))
    bad["candidates"]["FAKE_STAGE_B"]["aggregate_metrics"]["primary_mean_outer_fold_c_index"] = 0.99
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad)
    bad2 = json.loads(json.dumps(payload))
    bad2["candidates"]["FAKE_STAGE_B"]["folds"] = bad2["candidates"]["FAKE_STAGE_B"]["folds"][:-1]
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad2)
    bad3 = json.loads(json.dumps(payload))
    bad3["candidates"]["FAKE_STAGE_B"]["status"] = "PASS"
    bad3["candidates"]["FAKE_STAGE_B"]["folds"][0]["split_fingerprint"] = "0" * 64
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad3)
    bad4 = json.loads(json.dumps(payload))
    bad4["preflight_gate"] = {}
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad4)
    bad5 = json.loads(json.dumps(payload))
    bad5["campaign_phase"] = "stage_c_validation"
    bad5["phase_authorization"] = {}
    with pytest.raises(ResultBundleError):
        validate_public_payload(bad5)


def test_isolated_cpu_survival_adapters_smoke_if_env_present(tmp_path: Path) -> None:
    python = REPO_ROOT / "experiments" / "local" / "m8b" / "venv_cpu" / "bin" / "python"
    if not python.is_file():
        pytest.skip("isolated M8B CPU research environment not present locally")
    script = r"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from novartis_pfs.m8b.cpu_survival import (
    fit_predict_catboost_cox, fit_predict_catboost_aft, fit_predict_survival_forest,
)
rng = np.random.default_rng(12)
n = 120
X = rng.normal(size=(n, 5)).astype(np.float32)
signal = 0.8 * X[:, 0] + 0.3 * X[:, 1]
event_time = np.exp(4.0 - 0.7 * signal + rng.normal(scale=0.2, size=n))
censor_time = np.exp(5.0 + rng.normal(scale=0.3, size=n))
time = np.maximum(np.minimum(event_time, censor_time), 0.1)
event = (event_time <= censor_time).astype(int)
event[:20] = 1
out = {}
cfg_cb = {"iterations": 40, "depth": 2, "learning_rate": 0.08, "l2_leaf_reg": 3.0, "random_seed": 0, "thread_count": 2, "allow_writing_files": False, "verbose": False}
for name, fn in [("catboost_cox", lambda: fit_predict_catboost_cox(X, time, event, X, cfg_cb)),
                 ("catboost_aft", lambda: fit_predict_catboost_aft(X, time, event, X, {**cfg_cb, "loss_dist": "Normal", "loss_scale": 1.0}))]:
    r = fn()
    pred = np.asarray(r["predictions"], dtype=float)
    corr = float(np.corrcoef(pred, X[:, 0])[0, 1])
    out[name] = {"finite": bool(np.isfinite(pred).all()), "risk_corr_with_risk_signal": corr, "metadata": r["metadata"]}
cfg_tree = {"n_estimators": 15, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "sqrt", "n_jobs": 2, "random_state": 0}
for name, kind in [("random_survival_forest", "random_survival_forest"), ("extra_survival_trees", "extra_survival_trees")]:
    r = fit_predict_survival_forest(X, time, event, X, cfg_tree, tree_kind=kind)
    pred = np.asarray(r["predictions"], dtype=float)
    corr = float(np.corrcoef(pred, X[:, 0])[0, 1])
    out[name] = {"finite": bool(np.isfinite(pred).all()), "risk_corr_with_risk_signal": corr, "metadata": r["metadata"]}
print(json.dumps(out, sort_keys=True))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([str(python), "-c", script, str(REPO_ROOT / "src")], capture_output=True, text=True, env=env, timeout=180)
    assert proc.returncode == 0, proc.stderr[-1500:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    for name in ("catboost_cox", "catboost_aft", "random_survival_forest", "extra_survival_trees"):
        assert result[name]["finite"] is True, name
        # Higher feature 0 means shorter survival -> higher risk, so positive risk correlation.
        assert result[name]["risk_corr_with_risk_signal"] > 0.0, (name, result[name])
