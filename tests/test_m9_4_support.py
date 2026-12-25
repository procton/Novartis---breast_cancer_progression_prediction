from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import predict_k03_inference
from novartis_pfs.features.m5_factory import build_m5_inference_features, load_m5_inference_sources
from novartis_pfs.m9_4.config import (
    M94_AUTH_FLAG,
    M94_AUTH_REFERENCE,
    M94_CHALLENGER_ID,
    M94_CONFIG_SCHEMA,
    M94_CONFIRM_FINGERPRINT,
    M94_CTRL_ID,
    M94_DEV_MEMBERSHIP_SHA256,
    M94_EXPECTED_CONFIRM_CENSORED,
    M94_EXPECTED_CONFIRM_EVENTS,
    M94_EXPECTED_CONFIRM_SIZE,
    M94_FROZEN_SCENARIOS,
    M94_LOCKED_SHA_ENV,
    M94_PANEL_IDS,
    M94_REFERENCE_SEED,
    M94_SCHEDULE_SCENARIOS,
    M94ConfigError,
    load_m9_4_config,
    sha256_file,
)
from novartis_pfs.m9_4.evaluation import (
    M94AuthorizationError,
    M94ConfirmationAccessError,
    freeze_prediction_artifact,
    load_verified_prediction_artifact,
    require_confirmation_authorization,
    run_confirmation_evaluation_state_machine,
    verify_evaluation_receipt,
)
from novartis_pfs.m9_4.pipeline import (
    apply_confirmation_feature_stress,
    build_confirmation_raw_feature_cases,
    build_confirmation_stress_sources,
    build_m94_context,
    fit_k03_production_development,
    fit_predict_tabicl_production_confirmation,
    get_or_build_frozen_reference_normalization,
    get_or_build_reference_split,
    k03_production_summary,
    load_split_feature_inference_sources,
    predict_k03_confirmation_cases,
    predict_locked_confirmation_panel,
)
from novartis_pfs.m9_4.protocol import (
    reconstruct_k03_accepted_reference,
    verify_k03_production_fit,
)
from novartis_pfs.m9_4.support import (
    M94SupportError,
    assess_recommendation,
    confirmation_panel_predictions,
    evaluate_predictions_on_targets,
    make_reference_split,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m9_4_confirmation_protocol.json"
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def m94_config_bundle():
    return load_m9_4_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def m94_temp_ctx():
    tmp = tempfile.mkdtemp(prefix="m94_ctx_", dir="/tmp/opencode")
    ctx = build_m94_context(data_root=DATA_ROOT, config_path=CONFIG_PATH, artifacts_root=tmp + "/artifacts")
    return ctx


@pytest.fixture(scope="module")
def k03_artifact(m94_temp_ctx):
    return fit_k03_production_development(m94_temp_ctx)


def fake_tabicl_worker(calls: list | None = None):
    def _worker(jobs, tag):
        if calls is not None:
            calls.append((tag, [j["job_id"] for j in jobs], [j["case_ids"] for j in jobs], [j["arrays"]["X_train"].shape[0] for j in jobs]))
        outputs = {}
        for j in jobs:
            arrs = j["arrays"]
            if "target_train" not in arrs:
                raise AssertionError("TabICL job missing target_train")
            if len(arrs["target_train"]) != len(arrs["X_train"]):
                raise AssertionError("target_train length mismatch")
            if not np.all(np.isfinite(arrs["X_train"])) or not np.all(np.isfinite(arrs["target_train"])):
                raise AssertionError("non-finite TabICL arrays")
            for cid in j["case_ids"]:
                X = np.asarray(arrs[f"X_case_{cid}"], dtype=float)
                # Deterministic risk-like score from query features/order; must be finite.
                pred = -(500.0 + X[:, 0] + 0.1 * X[:, -1] + 0.01 * np.arange(X.shape[0]))
                outputs[f"{j['job_id']}__{cid}__neg_predicted_pseudo_rmst"] = pred
        meta = {
            "python_version": "3.13.7",
            "torch_version": "synthetic",
            "cuda_available": False,
            "jobs": {
                j["job_id"]: {
                    "fit_seconds": 0.01,
                    "predict_seconds": {c: 0.005 for c in j["case_ids"]},
                    "n_train": int(j["arrays"]["X_train"].shape[0]),
                    "n_features": int(j["arrays"]["X_train"].shape[1]),
                    "n_cases": len(j["case_ids"]),
                    "model_kind": "tabicl",
                }
                for j in jobs
            },
        }
        return outputs, meta, {"wall_seconds": 0.02, "peak_rss_kb": 1024}
    return _worker


def test_config_locked_mutations_and_panel_contract(m94_config_bundle, tmp_path) -> None:
    cfg, sha, specs = m94_config_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert cfg["schema_version"] == M94_CONFIG_SCHEMA
    assert cfg["milestone"] == "M9.4A"
    assert cfg["starting_checkpoint"] == "49f6bd1803a7195dd2b1582f7f1d4869ca697c56"
    assert tuple(specs) == M94_PANEL_IDS
    assert list(cfg["development_search_status"]["negative_screening_decisions_preserved"]) == ["M9.1", "M9.2", "M9.3"]
    assert cfg["development_search_status"]["closed"] is True
    assert cfg["development_search_status"]["automatic_promotion_of_any_prior_candidate"] is False
    pc = cfg["partition_contract"]
    assert pc["development_partition_size"] == 974 and pc["development_events"] == 515 and pc["development_censored"] == 459
    assert pc["confirmation_partition_size"] == 172 and pc["confirmation_events"] == 91 and pc["confirmation_censored"] == 81
    assert pc["confirmation_seed"] == 2030
    assert pc["development_membership_sha256"] == M94_DEV_MEMBERSHIP_SHA256
    assert pc["confirmation_membership_fingerprint"] == M94_CONFIRM_FINGERPRINT
    assert pc["confirmation_performance_evaluation_authorized_in_m9_4a"] is False
    assert cfg["confirmation_evaluation"]["authorized_in_m9_4a"] is False
    assert len(cfg["integrity_requirements"]["preserved_artifact_sha256"]) == 38
    assert len(cfg["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    rs = cfg["reference_normalization"]["reference_split"]
    assert rs["seed"] == M94_REFERENCE_SEED == 2031 and rs["folds"] == 3
    assert rs["ranking_template"] == "{reference_seed}:reference:{USUBJID}"
    assert rs["assignment_method"] == "within_stratum_sha256_rank_round_robin"
    assert cfg["recommendation_rule"]["recommend_challenger_if_all"] == {
        "confirmation_clean_c_index_delta_vs_k03_min": 0.003,
        "worst_frozen_robustness_delta_vs_k03_min": -0.002,
        "mean_frozen_robustness_delta_vs_k03_min": -0.002,
        "mean_schedule_stress_delta_vs_k03_min": -0.002,
        "worst_schedule_stress_delta_vs_k03_min": -0.003,
    }
    assert cfg["irreversible_access_safeguards"]["execute_confirmation_stage"]["authorized_in_m9_4a"] is False
    assert cfg["irreversible_access_safeguards"]["execute_confirmation_stage"]["required_env_vars"] == {
        "authorization_flag": M94_AUTH_FLAG,
        "required_flag_value": "1",
        "authorization_reference": M94_AUTH_REFERENCE,
        "locked_protocol_sha256": M94_LOCKED_SHA_ENV,
    }
    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "M9.4B"; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"] = c["panel_candidates"][:1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"][0]["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"][1]["formula"] = "0.80 * K03 + 0.20 * T730"; mutations.append(c)
    c = copy.deepcopy(cfg); c["panel_candidates"][1]["k03_weight"] = 0.91; mutations.append(c)
    c = copy.deepcopy(cfg); c["development_search_status"]["closed"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["development_search_status"]["negative_screening_decisions_preserved"]["M9.3"] = "PROMOTED"; mutations.append(c)
    c = copy.deepcopy(cfg); c["partition_contract"]["confirmation_membership_fingerprint"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["partition_contract"]["confirmation_events"] = 92; mutations.append(c)
    c = copy.deepcopy(cfg); c["partition_contract"]["confirmation_performance_evaluation_authorized_in_m9_4a"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["reference_normalization"]["reference_split"]["seed"] = 2030; mutations.append(c)
    c = copy.deepcopy(cfg); c["reference_normalization"]["reference_split"]["folds"] = 5; mutations.append(c)
    c = copy.deepcopy(cfg); c["reference_normalization"]["reference_split"]["ranking_template"] = "bad"; mutations.append(c)
    c = copy.deepcopy(cfg); c["confirmation_evaluation"]["authorized_in_m9_4a"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["confirmation_evaluation"]["bootstrap"]["n_resamples"] = 1000; mutations.append(c)
    c = copy.deepcopy(cfg); c["confirmation_evaluation"]["bootstrap"]["seed"] = 1; mutations.append(c)
    c = copy.deepcopy(cfg); c["recommendation_rule"]["recommend_challenger_if_all"]["confirmation_clean_c_index_delta_vs_k03_min"] = 0.002; mutations.append(c)
    c = copy.deepcopy(cfg); c["recommendation_rule"]["no_automatic_promotion"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["irreversible_access_safeguards"]["execute_confirmation_stage"]["authorized_in_m9_4a"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["irreversible_access_safeguards"]["execute_confirmation_stage"]["required_env_vars"]["authorization_flag"] = "WRONG"; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["preserved_artifact_sha256"]["configs/m3_validation.json"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["integrity_requirements"]["raw_csv_files_sha256"]["data/train.csv"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["arms_length_execution"]["no_confirmation_partition_evaluation"] = False; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(M94ConfigError):
            load_m9_4_config(p)


def test_fixed_challenger_aggregation_arithmetic_and_validation() -> None:
    rng = np.random.default_rng(17)
    k03 = rng.uniform(0.0, 1.0, size=11)
    t730 = rng.uniform(0.0, 1.0, size=11)
    out = confirmation_panel_predictions(k03=k03, t730_normalized=t730)
    assert tuple(out) == M94_PANEL_IDS
    assert np.array_equal(out[M94_CTRL_ID], k03)
    assert np.allclose(out[M94_CHALLENGER_ID], 0.90 * k03 + 0.10 * t730, rtol=0.0, atol=1e-15)
    assert np.all((out[M94_CHALLENGER_ID] >= 0.0) & (out[M94_CHALLENGER_ID] <= 1.0))
    perm = np.array([10, 2, 5, 0, 7, 1, 9, 3, 8, 4, 6])
    out_p = confirmation_panel_predictions(k03=k03[perm], t730_normalized=t730[perm])
    assert np.allclose(out_p[M94_CHALLENGER_ID], out[M94_CHALLENGER_ID][perm], rtol=0.0, atol=1e-15)
    # Bounds/non-finite/length failures are loud.
    for bad_k, bad_t in (
        (np.r_[k03[:-1], 1.1], t730),
        (k03, np.r_[t730[:-1], -0.01]),
        (np.r_[k03[:-1], np.nan], t730),
        (k03, t730[:-1]),
    ):
        with pytest.raises(M94SupportError):
            confirmation_panel_predictions(k03=bad_k, t730_normalized=bad_t)


def test_partition_verification_and_k03_exact_reference_reconstruction(m94_temp_ctx, k03_artifact) -> None:
    ctx = m94_temp_ctx
    pv = ctx.partition_verification
    assert pv["status"] == "PASS"
    assert pv["development_partition_size"] == 974 and pv["development_events"] == 515 and pv["development_censored"] == 459
    assert pv["confirmation_partition_size"] == 172 and pv["confirmation_events"] == 91 and pv["confirmation_censored"] == 81
    assert pv["confirmation_seed"] == 2030 and pv["confirmation_membership_fingerprint"] == M94_CONFIRM_FINGERPRINT
    assert pv["development_membership_sha256"] == M94_DEV_MEMBERSHIP_SHA256
    assert pv["confirmation_partition_modified"] is False
    assert pv["confirmation_features_or_outcomes_retained_for_fitting"] is False
    assert pv["confirmation_performance_evaluated"] is False
    assert len(ctx.dev_ids) == 974 and len(ctx.confirm_ids) == 172 and not (set(ctx.dev_ids) & set(ctx.confirm_ids))
    # Development-only sources exclude confirmation patients.
    assert set(str(v) for v in ctx.dev_sources.alignment.patient_ids) == set(ctx.dev_ids)
    assert not (set(str(v) for v in ctx.dev_sources.alignment.patient_ids) & set(ctx.confirm_ids))
    ref = reconstruct_k03_accepted_reference(ctx)
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert ref["worst_frozen_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert ref["mean_frozen_c_index"] == pytest.approx(0.647185483631, abs=1e-12)
    assert ref["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert ref["worst_schedule_c_index"] == pytest.approx(0.645894920163, abs=1e-12)
    assert ref["max_fold_c_index_diff_fixed_cv_vs_m9_3"] == 0.0
    assert len(ref["frozen_scenario_means"]) == 13 and len(ref["schedule_scenario_means"]) == 7
    summary = k03_production_summary(k03_artifact)
    verify = verify_k03_production_fit(ctx, summary)
    assert verify["status"] == "PASS" and verify["all_checks_passed"] is True
    assert summary["components"]["component_a_aft_ecog"]["model_fingerprint"] == "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6"
    assert summary["components"]["component_b_xgbcox_ecog"]["training_reference_fingerprint"] == "51434583d7f5c18cce428d9be30490d41c10d425203e42c254994946fc67c03e"
    assert summary["components"]["component_c_rank_transfer"]["encoded_feature_count"] == 151
    for cid in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"):
        assert summary["components"][cid]["normalizer_reference_size"] == 974
        assert summary["components"][cid]["normalizer_method"] == "training_reference_empirical_cdf_midrank"


def test_reference_split_development_only_fingerprints_coverage_and_fallback(m94_temp_ctx) -> None:
    ctx = m94_temp_ctx
    ev = np.asarray(ctx.dev_sources.targets.event, dtype=int)
    tm = np.asarray(ctx.dev_sources.targets.time, dtype=float)
    split = make_reference_split(ctx.dev_ids, events=ev, times=tm, m3_config=ctx.m3_config)
    assert split["seed"] == 2031 and split["folds"] == 3
    assert split["all_checks_passed"] is True
    assert split["stratum_strategy_used"] == "event_status_x_time_strata"
    assert split["fallback_applied"] is False
    assert len(split["overall_fingerprint"]) == 64 and len(split["fold_rows"]) == 3
    seen: set[str] = set()
    total = 0
    for row in split["fold_rows"]:
        v = row["_validation_ids"]; t = row["_training_ids"]
        assert len(v) == row["validation_patient_count"] and len(t) == row["training_patient_count"]
        assert len(v) + len(t) == 974
        assert not (set(v) & set(t)) and set(v) | set(t) == set(ctx.dev_ids)
        assert not (set(v) & set(ctx.confirm_ids))
        assert row["validation_fingerprint"] == hashlib.sha256(("\n".join(["m9-4-reference-fold-v1:2031:" + str(row["fold_index"]), *sorted(v)]) + "\n").encode()).hexdigest()
        assert not (seen & set(v))
        seen.update(v); total += len(v)
    assert total == 974 and seen == set(ctx.dev_ids)
    # Row-order invariant assignment/fingerprints.
    perm = np.random.default_rng(5).permutation(974)
    split_perm = make_reference_split(np.asarray(ctx.dev_ids)[perm].tolist(), events=ev[perm], times=tm[perm], m3_config=ctx.m3_config)
    assert split_perm["overall_fingerprint"] == split["overall_fingerprint"]
    assert split_perm["fold_rows"][0]["validation_fingerprint"] == split["fold_rows"][0]["validation_fingerprint"]
    # Sparse-cell fallback uses accepted event_status_only strategy when a nonempty cell has <3 patients.
    ids = [f"{i:016x}" for i in range(1, 21)]
    syn_ev = np.array([1] * 10 + [0] * 10)
    syn_tm = np.array([120.0 + i * 10 for i in range(10)] + [120.0 + i * 10 for i in range(10)])
    syn_tm[0] = 1500.0  # single patient in event1_1461+ cell -> <3 triggers fallback
    syn_split = make_reference_split(ids, events=syn_ev, times=syn_tm, m3_config=ctx.m3_config)
    assert syn_split["fallback_applied"] is True and syn_split["stratum_strategy_used"] == "event_status_only"
    assert sum(r["validation_patient_count"] for r in syn_split["fold_rows"]) == 20


def test_complete_development_reference_normalization_coverage_self_target_and_cache(m94_temp_ctx) -> None:
    ctx = m94_temp_ctx
    calls: list = []
    res = get_or_build_frozen_reference_normalization(ctx, force_recompute=True, worker_runner=fake_tabicl_worker(calls))
    assert len(calls) == 3  # exactly one isolated worker call per reference fold
    assert [c[1] for c in calls] == [["m9_4_refnorm_fold_0"], ["m9_4_refnorm_fold_1"], ["m9_4_refnorm_fold_2"]]
    # One held-out context job per fold: X_train context sizes + query sizes cover 974 disjointly.
    assert res["checks"]["all_passed"] is True
    assert res["checks"]["exactly_one_reference_per_development_patient"] is True
    assert res["checks"]["heldout_reference_context_exclusion"] is True
    assert res["checks"]["self_target_exposure_prohibited"] is True
    assert res["checks"]["confirmation_patients_excluded"] is True
    assert res["checks"]["all_folds_rmst730_supported_unclipped"] is True
    assert res["reference_size"] == 974
    assert res["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT"
    assert res["method"] == "training_reference_empirical_cdf_midrank"
    assert res["reference_diagnostics"]["unique_count"] >= 1
    assert res["reference_diagnostics"]["monotonic_nondecreasing_fit_verified"] is True
    assert res["normalized_reference_summary"]["within_unit_interval"] is True
    assert len(res["folds"]) == 3
    assert sum(f["validation_patient_count"] for f in res["folds"]) == 974
    assert all(f["context_validation_disjoint"] and f["confirmation_excluded_from_fit_and_context"] and f["self_target_exposure_excluded"] and f["preprocessing_fit_on_reference_training_only"] for f in res["folds"])
    assert get_or_build_reference_split(ctx)["overall_fingerprint"] == res["reference_split_fingerprint"]
    # Cache reuse: no new worker calls when valid cached reference exists.
    calls2: list = []
    ctx.frozen_reference = None
    cached = get_or_build_frozen_reference_normalization(ctx, worker_runner=fake_tabicl_worker(calls2))
    assert cached["from_cache"] is True and calls2 == []
    assert cached["reference_scores_sha256"] == res["reference_scores_sha256"]
    ref_sorted = cached["_normalizer_private"].reference_sorted
    assert cached["_normalizer_private"].transform(np.asarray([ref_sorted[0] - 1.0, ref_sorted[-1] + 1.0])).tolist() == [0.0, 1.0]


def test_feature_loader_outcome_exclusion_and_k03_prediction_parity(m94_temp_ctx, k03_artifact) -> None:
    ctx = m94_temp_ctx
    with tempfile.TemporaryDirectory(prefix="m94_fixture_", dir="/tmp/opencode") as tmp:
        root = Path(tmp) / "test_fixture"
        info = write_synthetic_inference_fixture(
            DATA_ROOT, root, n_rows=17, seed_tag="m94_parity", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True, duplicate_ecog_keys=True,
            extra_target_columns=True, missing_optional_measurements=True, split_name="test",
        )
        raw = pd.read_csv(root / "test.csv", dtype=str, keep_default_na=False)
        test_ids = [str(v) for v in raw["USUBJID"].tolist()]
        sources = load_split_feature_inference_sources(root, include_ids=test_ids, split="test", allow_other_patients_in_tables=False)
        assert "PROGRESS" not in sources.main_source.columns and "PROGRESSDAY" not in sources.main_source.columns
        for frame in sources.supplementary_sources.values():
            assert "PROGRESS" not in frame.columns and "PROGRESSDAY" not in frame.columns
        assert list(str(v) for v in sources.original_order_ids) == test_ids
        assert list(str(v) for v in sources.alignment.patient_ids) == sorted(test_ids)
        # Compare with accepted K03 production inference path on same synthetic fixture.
        res = predict_k03_inference(k03_artifact, root)
        accepted_norm = {str(pid): float(v) for pid, v in zip(res.submission["USUBJID"], res.ensemble_predictions)}
        # Build raw feature cases from our feature-only sources and predict using our helper.
        raw_compact = build_m5_inference_features(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True).X.reset_index(drop=True)
        raw_transfer = build_m5_inference_features(sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True).X.reset_index(drop=True)
        out_norm, meta = predict_k03_confirmation_cases(ctx, k03_artifact, {"compact": {"clean": raw_compact}, "transfer": {"clean": raw_transfer}})
        assert set(out_norm) == {"clean"} and meta["outer_fold_model_averaging"] is False
        preds = out_norm["clean"]
        ids = list(str(v) for v in sources.alignment.patient_ids)
        assert len(preds) == len(ids) and np.isfinite(preds).all()
        assert len(res.ensemble_predictions) == len(ids)
        for pid, pred in zip(ids, preds):
            # Both pipelines are deterministic on identical features and dev-fitted models.
            assert abs(pred - accepted_norm[pid]) <= 1e-12


def test_stress_feature_transforms_and_s04_s03_contracts(m94_temp_ctx) -> None:
    ctx = m94_temp_ctx
    with tempfile.TemporaryDirectory(prefix="m94_stress_", dir="/tmp/opencode") as tmp:
        root = Path(tmp) / "fixture"
        write_synthetic_inference_fixture(
            DATA_ROOT, root, n_rows=19, seed_tag="m94_stress", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=False, duplicate_ecog_keys=False,
            extra_target_columns=True, missing_optional_measurements=True, split_name="test",
        )
        ids = [str(v) for v in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"]]
        sources = load_split_feature_inference_sources(root, include_ids=ids, split="test", allow_other_patients_in_tables=False)
        clean_compact = build_m5_inference_features(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True).X.reset_index(drop=True)
        # Invariant S01/S04 (S04 checks accepted zero-support count) alter no raw features.
        for sid, kind in (("S01", "s01_mask"), ("S04", "s04_unsupported")):
            stressed, meta = apply_confirmation_feature_stress(
                sources, case_key=f"frozen__{sid}", scenario_spec={"kind": kind, "id": sid},
                context="test", zero_support_columns=ctx.zero_support_columns,
            )
            assert stressed is sources
            assert meta["outcomes_not_loaded"] is True and meta["perturbation_applied"] is False and meta["invariant_required"] is True
        # S03 applies ablation later on encoded features; raw sources unchanged.
        stressed_s03, meta_s03 = apply_confirmation_feature_stress(
            sources, case_key="frozen__S03_input_ablation", scenario_spec=ctx.scenario_specs["S03_input_ablation"], context="test"
        )
        assert stressed_s03 is sources and meta_s03["uses_clean_raw_features"] is True
        # ECOG dropout changes ECOG-derived compact features but never main source/alignment/outcomes.
        stressed_e, meta_e = apply_confirmation_feature_stress(
            sources, case_key="frozen__K01_S_ECOG_DROPOUT", scenario_spec=ctx.scenario_specs["K01_S_ECOG_DROPOUT"], context="test"
        )
        assert stressed_e.main_source.equals(sources.main_source)
        assert tuple(stressed_e.alignment.patient_ids) == tuple(sources.alignment.patient_ids)
        assert meta_e["perturbation_applied"] is True and meta_e["outcomes_not_loaded"] is True
        changed_compact = build_m5_inference_features(stressed_e, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True).X.reset_index(drop=True)
        assert not changed_compact.equals(clean_compact)
        # Drop all longitudinal tables empties ECOG/VS/QS supplementary frames only.
        stressed_s05d, meta_d = apply_confirmation_feature_stress(
            sources, case_key="frozen__S05d_longitudinal_absent", scenario_spec=ctx.scenario_specs["S05d_longitudinal_absent"], context="test"
        )
        for t in ("ECOG", "VS", "QS1", "QS2", "ECG"):
            assert len(stressed_s05d.supplementary_sources[t]) == 0
        for t in ("PriorMED", "PriorRAD", "PriorSUR"):
            assert stressed_s05d.supplementary_sources[t].equals(sources.supplementary_sources[t])
        assert stressed_s05d.main_source.equals(sources.main_source)
        # Schedule stress only selects/removes existing rows (no invention, no day shifts).
        stressed_sched, meta_sched = apply_confirmation_feature_stress(
            sources, case_key="schedule__SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
            scenario_spec=ctx.schedule_defs["SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY"], context="test",
        )
        assert meta_sched["schedule_version"] == "m8c4-schedule-stress-v1"
        assert meta_sched["outcomes_not_loaded"] is True
        for table, frame in stressed_sched.supplementary_sources.items():
            old = sources.supplementary_sources[table]
            assert len(frame) <= len(old)
        # Complete QoL dropout empties QS1/QS2.
        stressed_qol, _ = apply_confirmation_feature_stress(
            sources, case_key="schedule__SCHED_COMPLETE_QOL_DROPOUT",
            scenario_spec=ctx.schedule_defs["SCHED_COMPLETE_QOL_DROPOUT"], context="test",
        )
        assert len(stressed_qol.supplementary_sources["QS1"]) == 0 and len(stressed_qol.supplementary_sources["QS2"]) == 0
        assert stressed_qol.supplementary_sources["ECOG"].equals(sources.supplementary_sources["ECOG"])


def test_locked_panel_production_prediction_same_fitted_state_and_aggregation(m94_temp_ctx, k03_artifact) -> None:
    ctx = m94_temp_ctx
    calls_ref: list = []
    frozen = get_or_build_frozen_reference_normalization(ctx, force_recompute=True, worker_runner=fake_tabicl_worker(calls_ref))
    with tempfile.TemporaryDirectory(prefix="m94_panel_", dir="/tmp/opencode") as tmp:
        root = Path(tmp) / "fixture"
        write_synthetic_inference_fixture(
            DATA_ROOT, root, n_rows=13, seed_tag="m94_panel", mixed_studytpe=True,
            unseen_categories=True, missing_ecog_patients=True, duplicate_ecog_keys=True,
            extra_target_columns=True, missing_optional_measurements=True, split_name="test",
        )
        ids = sorted(str(v) for v in pd.read_csv(root / "test.csv", dtype=str)["USUBJID"])
        sources = load_split_feature_inference_sources(root, include_ids=ids, split="test", allow_other_patients_in_tables=False)
        calls_prod: list = []
        result = predict_locked_confirmation_panel(
            ctx, sources, k03_artifact=k03_artifact, frozen_reference=frozen,
            worker_runner=fake_tabicl_worker(calls_prod),
        )
        assert len(calls_prod) == 1  # one TabICL fit+predict call for all 21 cases from same fitted state
        tag, job_ids, case_ids_list, n_train_list = calls_prod[0]
        assert tag == "m9_4_tabicl_production" and job_ids == ["m9_4_tabicl_production"]
        assert n_train_list == [974]
        assert len(case_ids_list[0]) == 21 and case_ids_list[0][0] == "clean"
        assert kind_in(case_ids_list[0], "frozen__S03_input_ablation")
        assert result["patient_ids"] == ids
        assert set(result["predictions"]) == {M94_CTRL_ID, M94_CHALLENGER_ID}
        assert len(result["predictions"][M94_CTRL_ID]) == 21 and len(result["predictions"][M94_CHALLENGER_ID]) == 21
        for case_key in result["predictions"][M94_CTRL_ID]:
            k = result["predictions"][M94_CTRL_ID][case_key]
            w = result["predictions"][M94_CHALLENGER_ID][case_key]
            assert len(k) == len(ids) and len(w) == len(ids)
            assert np.isfinite(k).all() and np.isfinite(w).all()
            assert np.all((k >= 0.0) & (k <= 1.0)) and np.all((w >= 0.0) & (w <= 1.0))
            # T730 normalized values are recoverable from fixed 0.90/0.10 formula.
            recovered_t730 = (w - 0.90 * k) / 0.10
            assert np.all((recovered_t730 >= -1e-12) & (recovered_t730 <= 1.0 + 1e-12))
        meta = result["metadata"]
        assert meta["confirmation_outcomes_loaded"] is False
        assert meta["development_only_fit_complete"] is True
        assert meta["tabicl_prediction_metadata"]["fit_once_same_fitted_state_all_cases"] is True
        assert meta["tabicl_prediction_metadata"]["worker_cases_passed_in_one_fit_predict_call"] is True
        assert meta["tabicl_prediction_metadata"]["complete_development_context_count"] == 974
        assert meta["tabicl_prediction_metadata"]["pseudo_support"]["supported"] is True
        assert meta["tabicl_prediction_metadata"]["pseudo_summary"]["clipped"] is False
        assert meta["k03_prediction_metadata"]["fit_once_clean_fitted_state_reused_for_all_cases"] is True
        assert meta["k03_prediction_metadata"]["model_retraining_per_stress_case"] is False
        assert "s03_input_ablation" in meta["tabicl_prediction_metadata"]


def kind_in(items, value):
    return value in items


def test_recommendation_rule_and_metric_direction_ties() -> None:
    # All criteria met -> recommend challenger for review only, no automatic promotion.
    d = assess_recommendation(clean_delta=0.004, bootstrap_ci_low=0.001, bootstrap_ci_high=0.007,
                              worst_frozen_delta=0.001, mean_frozen_delta=0.002,
                              mean_schedule_delta=0.001, worst_schedule_delta=0.0005)
    assert d["criteria_met"] is True and d["recommend_challenger"] is True and d["retain_k03"] is False
    assert d["recommendation"] == "RECOMMEND_CHALLENGER_M9_1_W10_FOR_ARCHITECT_REVIEW"
    assert d["automatic_promotion_authorized"] is False and d["inconclusive"] is False
    # Point criteria met but CI includes zero -> explicit inconclusive; no significance claim.
    d2 = assess_recommendation(clean_delta=0.0035, bootstrap_ci_low=-0.001, bootstrap_ci_high=0.008,
                               worst_frozen_delta=0.0, mean_frozen_delta=0.0,
                               mean_schedule_delta=0.0, worst_schedule_delta=-0.001)
    assert d2["criteria_met"] is True and d2["inconclusive"] is True and d2["paired_ci_includes_zero"] is True
    # Clean criterion fails -> retain K03.
    d3 = assess_recommendation(clean_delta=0.0029, bootstrap_ci_low=-0.001, bootstrap_ci_high=0.009,
                               worst_frozen_delta=0.0, mean_frozen_delta=0.0,
                               mean_schedule_delta=0.0, worst_schedule_delta=0.0)
    assert d3["criteria_met"] is False and d3["retain_k03"] is True and d3["recommendation"] == "RECOMMEND_RETAIN_K03"
    assert d3["inconclusive"] is True  # CI crosses +0.003 threshold
    # Schedule contradiction fails recommendation.
    d4 = assess_recommendation(clean_delta=0.004, bootstrap_ci_low=0.001, bootstrap_ci_high=0.007,
                               worst_frozen_delta=0.0, mean_frozen_delta=0.0,
                               mean_schedule_delta=-0.003, worst_schedule_delta=0.0)
    assert d4["criteria_met"] is False and d4["material_contradictory_schedule_pattern"] is True
    # Frozen degradation >0.002 fails.
    d5 = assess_recommendation(clean_delta=0.004, bootstrap_ci_low=0.001, bootstrap_ci_high=0.007,
                               worst_frozen_delta=-0.0021, mean_frozen_delta=0.0,
                               mean_schedule_delta=0.0, worst_schedule_delta=0.0)
    assert d5["criteria_met"] is False
    # Official metric direction and tie semantics (higher prediction = higher risk).
    from novartis_pfs.validation.metric import fold_registry_concordance
    n = 172
    ids = [f"{i + 1:016x}" for i in range(n)]
    ev = np.array([1] * 91 + [0] * 81, dtype=int)
    tm = np.concatenate([100.0 + 10.0 * np.arange(91), 1005.0 + 10.0 * np.arange(81)])
    order_risk = np.asarray([1.0 / t for t in tm])
    preds = {}
    for cid in M94_PANEL_IDS:
        preds[cid] = {"clean": order_risk.copy()}
    # Add all stress cases from config via simple finite predictions.
    cfg, _, _ = load_m9_4_config(CONFIG_PATH)
    for cid in M94_PANEL_IDS:
        for sid in M94_FROZEN_SCENARIOS:
            preds[cid][f"frozen__{sid}"] = order_risk.copy()
        for sid in M94_SCHEDULE_SCENARIOS:
            preds[cid][f"schedule__{sid}"] = order_risk.copy()
    # Make K03 and W10 clean identical order (perfect risk ordering -> C=1 with ties? times distinct healthy; some censored pairs).
    # Scale to [0,1] and test identical panel rows -> delta 0, bootstrap CI [0,0], positive comparable pairs.
    scaled = (order_risk - order_risk.min()) / (order_risk.max() - order_risk.min())
    for cid in M94_PANEL_IDS:
        for k in preds[cid]:
            preds[cid][k] = scaled.copy()
    scored = evaluate_predictions_on_targets(
        model_predictions=preds, patient_ids=ids, events=ev, times=tm,
        m3_config=cfg and json.loads((REPO_ROOT / "configs" / "m3_validation.json").read_text()),
        protocol_shas={"protocol_config_sha256": "a" * 64}, config=cfg,
        n_resamples=200, seed=3201,
    )
    assert scored["primary_endpoint"]["models"][M94_CTRL_ID]["c_index"] == pytest.approx(1.0, abs=1e-12)
    # Constant predictions are fully tied -> official tie-aware C-index = 0.5.
    tied = fold_registry_concordance(tm, np.zeros(n), ev)
    assert tied.c_index == pytest.approx(0.5, abs=1e-12)
    # Reversing risk direction reverses concordance.
    rev = fold_registry_concordance(tm, -scaled, ev)
    assert rev.c_index == pytest.approx(0.0, abs=1e-12)
    assert scored["primary_endpoint"]["delta_challenger_minus_k03"] == pytest.approx(0.0, abs=1e-15)
    assert scored["paired_confidence_interval"]["bootstrap_delta_ci_95_low"] == 0.0
    assert scored["paired_confidence_interval"]["bootstrap_delta_ci_95_high"] == 0.0
    assert scored["prediction_rank_agreement"]["spearman"] == pytest.approx(1.0, abs=1e-12)
    assert scored["pair_complementarity_challenger_vs_k03"]["pair_ranking_disagreement_count"] == 0
    assert scored["subgroup_adequacy"]["sparse_subgroups_descriptive_only_no_metrics"] is True
    # Worst scenario / decisions reflect identical performance and fail +0.003 clean criterion.
    assert scored["recommendation"]["criteria_met"] is False and scored["recommendation"]["retain_k03"] is True


def test_execute_confirmation_wrapper_gate_fails_closed_and_volatile_metadata_does_not_affect_freeze() -> None:
    from novartis_pfs.m9_4.evaluation import execute_confirmation_evaluation
    from novartis_pfs.m9_4.pipeline import build_m94_context

    tmp = tempfile.mkdtemp(prefix="m94_gate_", dir="/tmp/opencode")
    ctx = build_m94_context(data_root=DATA_ROOT, config_path=CONFIG_PATH, artifacts_root=tmp + "/artifacts")
    for env in ({}, {M94_AUTH_FLAG: "1"}, {M94_AUTH_FLAG: "1", M94_AUTH_REFERENCE: "x", M94_LOCKED_SHA_ENV: "0" * 64}):
        with pytest.raises(M94AuthorizationError):
            execute_confirmation_evaluation(
                ctx, authorization_env=env, expected_protocol_sha256=ctx.config_sha,
                output_root=tmp + "/out", reports_dir=tmp + "/reports",
            )
    assert not (Path(tmp) / "out").exists()
    # Frozen prediction metadata excludes volatile runtime fields, keeping checksums deterministic.
    n = 172
    ids = [f"{i + 1:016x}" for i in range(n)]
    preds = {}
    for cid in M94_PANEL_IDS:
        preds[cid] = {}
        for key in ["clean", *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS], *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]]:
            preds[cid][key] = np.linspace(0.0, 1.0, n)
    f1 = freeze_prediction_artifact(
        patient_ids=ids, predictions=preds,
        metadata={"worker_job_metadata_private": {"fit_seconds": 1.23}, "worker_resources_private": {"wall_seconds": 2.0, "peak_rss_kb": 100}, "run_seconds": 9.0, "stable": "x"},
        output_root=Path(tmp) / "f1", protocol_config_sha256="a" * 64,
    )
    f2 = freeze_prediction_artifact(
        patient_ids=ids, predictions=preds,
        metadata={"worker_job_metadata_private": {"fit_seconds": 7.77}, "worker_resources_private": {"wall_seconds": 8.0, "peak_rss_kb": 200}, "run_seconds": 3.0, "stable": "x"},
        output_root=Path(tmp) / "f2", protocol_config_sha256="a" * 64,
    )
    assert f1["checksum_sha256"] == f2["checksum_sha256"]
    assert "worker_job_metadata_private" not in json.loads((Path(tmp) / "f1" / "confirmation_predictions_manifest.json").read_text())["metadata"]


def test_authorization_gate_prediction_before_scoring_receipt_and_privacy() -> None:
    cfg, cfg_sha, _ = load_m9_4_config(CONFIG_PATH)
    m3_config = json.loads((REPO_ROOT / "configs" / "m3_validation.json").read_text(encoding="utf-8"))
    n = 172
    ids = [f"{i + 1:016x}" for i in range(n)]
    ev = np.array([1] * 91 + [0] * 81, dtype=int)
    tm = np.concatenate([np.linspace(100.0, 1000.0, 91), np.linspace(110.0, 1200.0, 81)])
    rng = np.random.default_rng(21)
    base = (1000.0 / tm) + rng.normal(0, 0.05, size=n)
    stress_keys = [f"frozen__{s}" for s in M94_FROZEN_SCENARIOS] + [f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS]
    preds = {}
    for cid, adjust in ((M94_CTRL_ID, 0.0), (M94_CHALLENGER_ID, 0.01)):
        preds[cid] = {"clean": np.clip((base + adjust - 0.05) / 1.2, 0.0, 1.0)}
        for k in stress_keys:
            preds[cid][k] = np.clip((base + adjust - 0.05) / 1.2, 0.0, 1.0)
    call_order = []
    def prediction_factory():
        call_order.append("prediction_generated")
        return {"patient_ids": ids, "predictions": preds, "metadata": {"synthetic_fixture_only": True}}
    def target_loader(confirm_ids, ids_sha):
        call_order.append("target_opened")
        assert confirm_ids == ids and len(ids_sha) == 64
        return {
            "patient_ids": ids, "events": ev, "times": tm,
            "target_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "n_patients": n, "events_count": 91, "censored_count": 81,
            "opened_after_prediction_freeze": True,
        }
    valid_env = {
        M94_AUTH_FLAG: "1",
        M94_AUTH_REFERENCE: "owner-auth-test-ref",
        M94_LOCKED_SHA_ENV: cfg_sha,
    }
    # Gate failures happen before prediction or target access.
    for env in (
        {},
        {M94_AUTH_FLAG: "1"},
        {M94_AUTH_FLAG: "0", M94_AUTH_REFERENCE: "x", M94_LOCKED_SHA_ENV: cfg_sha},
        {M94_AUTH_FLAG: "1", M94_AUTH_REFERENCE: "", M94_LOCKED_SHA_ENV: cfg_sha},
        {M94_AUTH_FLAG: "1", M94_AUTH_REFERENCE: "x", M94_LOCKED_SHA_ENV: "0" * 64},
    ):
        with pytest.raises(M94AuthorizationError):
            require_confirmation_authorization(cfg_sha, env=env)
    with pytest.raises(M94AuthorizationError):
        require_confirmation_authorization(cfg_sha, expected_protocol_sha256="0" * 64, env=valid_env)
    with tempfile.TemporaryDirectory(prefix="m94_eval_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        calls_before: list = []
        def guarded_prediction_factory():
            calls_before.append("called")
            return {"patient_ids": ids, "predictions": preds, "metadata": {}}
        with pytest.raises(M94AuthorizationError):
            run_confirmation_evaluation_state_machine(
                config=cfg, config_sha=cfg_sha, protocol_shas={"protocol_config_sha256": cfg_sha},
                prediction_factory=guarded_prediction_factory, target_loader=target_loader,
                output_root=tmp_path / "denied", reports_dir=tmp_path / "denied_reports",
                m3_config=m3_config, authorization_env={}, expected_protocol_sha256=cfg_sha,
            )
        assert calls_before == []
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        result = run_confirmation_evaluation_state_machine(
            config=cfg, config_sha=cfg_sha, protocol_shas={"protocol_config_sha256": cfg_sha},
            prediction_factory=prediction_factory, target_loader=target_loader,
            output_root=out_root, reports_dir=reports_dir, m3_config=m3_config,
            authorization_env=valid_env, expected_protocol_sha256=cfg_sha,
            test_only_root=True,
        )
        assert call_order == ["prediction_generated", "target_opened"]
        assert result["status"] == "COMPLETED"
        receipt = result["receipt"]
        assert verify_evaluation_receipt(out_root / "evaluation_receipt.json")["receipt_checksum_sha256"] == receipt["receipt_checksum_sha256"]
        assert receipt["confirmation_partition_accessed"] is True
        assert receipt["targets_opened_after_prediction_freeze"] is True
        assert receipt["prediction_artifact_checksum_sha256"] == result["prediction_freeze"]["checksum_sha256"]
        marker = json.loads((out_root / "confirmation_access_marker.json").read_text())
        assert marker["schema_version"] == "m9-4-confirmation-access-intent-v1"
        assert marker["access_intent_persisted_before_target_loader"] is True
        assert marker["access_intent_persistent_on_failure"] is True
        assert marker["confirmation_partition_access_intent"] is True
        assert marker["artifact_checksum_sha256"] == receipt["access_marker_sha256"]
        assert receipt["access_intent_marker_persisted_before_target_loader"] is True
        manifest = json.loads((out_root / "predictions" / "confirmation_predictions_manifest.json").read_text())
        assert manifest["confirmation_outcomes_in_artifact"] is False and manifest["patient_id_count"] == 172
        assert "USUBJID" not in (out_root / "predictions" / "confirmation_predictions_manifest.json").read_text()
        # Prediction artifact checksum tamper rejection.
        npz_path = out_root / "predictions" / "confirmation_predictions.npz"
        npz_backup = npz_path.read_bytes()
        npz_path.write_bytes(npz_backup + b"tamper")
        with pytest.raises(M94ConfirmationAccessError):
            load_verified_prediction_artifact(result["prediction_freeze"], expected_protocol_sha256=cfg_sha)
        npz_path.write_bytes(npz_backup)
        # Aggregate report privacy: no patient IDs or USUBJID key.
        for path in (reports_dir / "m9_4_confirmation_evaluation.json", reports_dir / "M9_4B_confirmation_evaluation.md"):
            text = path.read_text(encoding="utf-8")
            assert "USUBJID" not in text
            assert not any(pid in text for pid in ids[:12])
        # Existing confirmation access blocks non-verification re-run.
        call_order.clear()
        with pytest.raises(M94ConfirmationAccessError):
            run_confirmation_evaluation_state_machine(
                config=cfg, config_sha=cfg_sha, protocol_shas={"protocol_config_sha256": cfg_sha},
                prediction_factory=prediction_factory, target_loader=target_loader,
                output_root=out_root, reports_dir=reports_dir, m3_config=m3_config,
                authorization_env=valid_env, expected_protocol_sha256=cfg_sha,
            )
        # Tampered receipt rejected.
        receipt_path = out_root / "evaluation_receipt.json"
        original_receipt = receipt_path.read_text()
        tampered = json.loads(original_receipt); tampered["protocol_config_sha256"] = "0" * 64
        receipt_path.write_text(json.dumps(tampered))
        with pytest.raises(M94ConfirmationAccessError):
            verify_evaluation_receipt(receipt_path)
        receipt_path.write_text(original_receipt)
        # Exact reproduction verification permitted (same predictions/targets and no re-tuning).
        call_order.clear()
        verify_res = run_confirmation_evaluation_state_machine(
            config=cfg, config_sha=cfg_sha, protocol_shas={"protocol_config_sha256": cfg_sha},
            prediction_factory=prediction_factory, target_loader=target_loader,
            output_root=out_root, reports_dir=reports_dir, m3_config=m3_config,
            authorization_env=valid_env, expected_protocol_sha256=cfg_sha, verify_only=True,
            test_only_root=True,
        )
        assert verify_res["status"] == "VERIFIED_EXACT_REPRODUCTION"
        # Modified predictions in verify-only fail loudly.
        modified = copy.deepcopy(preds)
        modified[M94_CHALLENGER_ID]["clean"] = np.clip(modified[M94_CHALLENGER_ID]["clean"] + 0.02, 0.0, 1.0)
        def modified_prediction_factory():
            return {"patient_ids": ids, "predictions": modified, "metadata": {"synthetic_fixture_only": True}}
        with pytest.raises(M94ConfirmationAccessError):
            run_confirmation_evaluation_state_machine(
                config=cfg, config_sha=cfg_sha, protocol_shas={"protocol_config_sha256": cfg_sha},
                prediction_factory=modified_prediction_factory, target_loader=target_loader,
                output_root=out_root, reports_dir=reports_dir, m3_config=m3_config,
                authorization_env=valid_env, expected_protocol_sha256=cfg_sha, verify_only=True,
                test_only_root=True,
            )
