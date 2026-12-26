from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m12a1.semantic import build_erratum_markdown
from novartis_pfs.m12b.config import (
    CANDIDATE_ORDER,
    EXPECTED_DELIVERABLES,
    M12B_CONFIG_SCHEMA,
    M12B_MILESTONE,
    M12B_STARTING_CHECKPOINT,
    M12BConfigError,
    canonical_json,
    load_m12b_config,
    sha256_file,
)
from novartis_pfs.m12b.diagnostics import (
    full_synthetic_quality_diagnostics,
    kaplan_meier_at_horizons,
    summarize_event_time,
)
from novartis_pfs.m12b.generators import (
    _to_raw_strings,
    build_feature_semantics,
    duplicate_training_frame,
    evaluate_constraints,
    generate_method_a_sources,
    generate_method_b_frame,
    generate_method_c_frame,
    repair_component_features,
)
from novartis_pfs.m12b.models import (
    build_eligible_comparable_pairs,
    fit_weighted_pairwise_ranking_linear,
    fit_weighted_xgboost_cox_model,
)
from novartis_pfs.m12b.representation import LowRankMaskedRepresentation
from novartis_pfs.m12b.runner import verify_protected_evidence
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m12b_survival_augmentation.json"


@pytest.fixture(scope="module")
def m12b_bundle():
    config, sha = load_m12b_config(CONFIG_PATH)
    return config, sha


@pytest.fixture(scope="module")
def compact_fold_fixture():
    from novartis_pfs.deployment.k03_pipeline import _build_component_dataset, load_k03_config
    from novartis_pfs.features.m5_factory import load_m5_feature_sources, subset_m5_feature_sources

    contract, bundle = verify_frozen_m3_framework(
        REPO_ROOT / "data",
        REPO_ROOT / "configs/m3_validation.json",
        REPO_ROOT / "reports/m3_fold_manifest.json",
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    fold = next(
        f for r in bundle.repeats if int(r.repeat_seed) == 2027
        for f in r.folds if int(f.outer_fold) == 0
    )
    train_ids = sorted(str(v) for v in fold.training_ids)
    val_ids = sorted(str(v) for v in fold.validation_ids)
    sources = load_m5_feature_sources(REPO_ROOT / "data", include_ids=dev_ids)
    train_sources = subset_m5_feature_sources(sources, train_ids)
    k03_config, _ = load_k03_config(REPO_ROOT / "configs/k03_calibration.json")
    cfg = k03_config["components"]["component_a_aft_ecog"]
    ds, kinds, prep_cfg, _ = _build_component_dataset(train_sources, cfg, k03_config)
    return {
        "train_sources": train_sources,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "dataset": ds,
        "semantics": build_feature_semantics(ds.X),
        "k03_config": k03_config,
        "component_cfg": cfg,
    }


def test_m12b_config_contract_and_hash(m12b_bundle) -> None:
    config, sha = m12b_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "363a3fbdd5679a6b7f6b17a6c193b53714d2acb0da8d7e1b7a7cb42a42f39432"
    assert config["schema_version"] == M12B_CONFIG_SCHEMA
    assert config["milestone"] == M12B_MILESTONE
    assert config["starting_checkpoint"] == M12B_STARTING_CHECKPOINT
    assert tuple(c["candidate_id"] for c in config["candidate_panel"]) == CANDIDATE_ORDER
    assert len(config["candidate_panel"]) == 9
    assert config["weighting_policy"]["ecdf_reference_uses_real_outer_training_rows_only"] is True
    assert config["weighting_policy"]["total_row_weight_equals_real_train_count"] is True
    assert config["stage_b_screening_rules"]["clean_route"]["clean_delta_min"] == 0.001
    assert config["stage_b_screening_rules"]["robustness_route"]["worst_frozen_delta_min"] == 0.005
    assert config["stage_c_rules"]["no_automatic_promotion"] is True
    assert config["confidentiality_and_external_data_policy"]["no_public_forum_disclosure"] is True
    assert config["semantic_corrections"]["ctc_positive_patients_m2"] == 371
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) == 491
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    assert config["expected_deliverables"][:2] == [
        "configs/m12b_survival_augmentation.json",
        "reports/M12A_1_semantic_corrections.md",
    ]


def test_m12b_config_mutations_fail_loudly(m12b_bundle, tmp_path: Path) -> None:
    config, _ = m12b_bundle
    mutations = []
    c = copy.deepcopy(config); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(config); c["milestone"] = "M12A"; mutations.append(c)
    c = copy.deepcopy(config); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["cpu_only"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["no_external_patient_data_acquisition"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["allowed_packages"] = ["numpy", "torch"]; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["kaggle_install_dependencies"] = ["torch"]; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["verified_native_kaggle_cpu_runtime"]["scipy"] = "1.18.1"; mutations.append(c)
    c = copy.deepcopy(config); c["semantic_corrections"]["version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(config); c["semantic_corrections"]["ctc_definition"] = "no grade definition"; mutations.append(c)
    c = copy.deepcopy(config); c["semantic_corrections"]["radioloc_categories"]["5"] = "Other"; mutations.append(c)
    c = copy.deepcopy(config); c["semantic_corrections"]["no_toxicity_or_treatment_sequence_experiment_in_m12b"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["candidate_panel"] = c["candidate_panel"][:8]; mutations.append(c)
    c = copy.deepcopy(config); c["candidate_panel"][1]["method"] = "C"; mutations.append(c)
    c = copy.deepcopy(config); c["candidate_panel"][1]["synthetic_to_real_ratio"] = 3; mutations.append(c)
    c = copy.deepcopy(config); c["candidate_panel"][1]["matched_control"] = "M12B_DUPLICATION_CONTROL_3X"; mutations.append(c)
    c = copy.deepcopy(config); c["candidate_panel"][8]["candidate_id"] = c["candidate_panel"][7]["candidate_id"]; mutations.append(c)
    c = copy.deepcopy(config); c["generator_config"]["method_a_noise_fraction_of_training_std"] = 0.5; mutations.append(c)
    c = copy.deepcopy(config); c["generator_config"]["method_b_alpha"] = 0.4; mutations.append(c)
    c = copy.deepcopy(config); c["generator_config"]["method_c_covariance_shrinkage_lambda"] = 0.2; mutations.append(c)
    c = copy.deepcopy(config); c["generator_config"]["method_d_rank"] = 8; mutations.append(c)
    c = copy.deepcopy(config); c["weighting_policy"]["clean_row_weight"] = 0.5; mutations.append(c)
    c = copy.deepcopy(config); c["weighting_policy"]["augmented_row_weight_formula"] = "1"; mutations.append(c)
    c = copy.deepcopy(config); c["weighting_policy"]["ecdf_reference_uses_real_outer_training_rows_only"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["weighting_policy"]["ranking_excludes_shared_provenance_pairs"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["stage_b_screening_rules"]["repeat_seed"] = 2028; mutations.append(c)
    c = copy.deepcopy(config); c["stage_b_screening_rules"]["clean_route"]["minimum_nonnegative_folds"] = 3; mutations.append(c)
    c = copy.deepcopy(config); c["stage_b_screening_rules"]["robustness_route"]["worst_frozen_delta_min"] = 0.004; mutations.append(c)
    c = copy.deepcopy(config); c["stage_c_rules"]["no_automatic_promotion"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["quality_hard_gates"]["zero_clinical_constraint_violations"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_m3"]["development_patients"] = 900; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_m3"]["confirmation_outcomes_must_not_be_reopened"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["expected_k03_reference"]["clean_primary"] = 0.65; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["raw_csv_files_sha256"]["data/train.csv"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["semantic_erratum_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["decision_contract"]["no_external_acquisition_or_contact_in_m12b"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["expected_deliverables"] = c["expected_deliverables"][:-1]; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mut_{i}.json"
        p.write_text(json.dumps(mutated, sort_keys=True), encoding="utf-8")
        with pytest.raises(M12BConfigError):
            load_m12b_config(p)
    p = tmp_path / "noncanonical.json"
    p.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    with pytest.raises(M12BConfigError):
        load_m12b_config(p)


def test_m12b_protected_evidence_and_erratum_unchanged(m12b_bundle) -> None:
    config, _ = m12b_bundle
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts == {"protected_files_verified": 491, "raw_csvs_verified": 19, "erratum_verified": 1}
    mutated = copy.deepcopy(config)
    rel = next(iter(mutated["integrity_requirements"]["preserved_tracked_files_sha256"]))
    mutated["integrity_requirements"]["preserved_tracked_files_sha256"][rel] = "0" * 64
    with pytest.raises(Exception):
        verify_protected_evidence(REPO_ROOT, mutated)
    assert (REPO_ROOT / "reports/M12A_1_semantic_corrections.md").read_text(encoding="utf-8") == build_erratum_markdown()


def test_m12b_real_compact_constraints_repair_and_generators(compact_fold_fixture) -> None:
    ds = compact_fold_fixture["dataset"]
    sem = compact_fold_fixture["semantics"]
    real = ds.X.reset_index(drop=True)
    base = evaluate_constraints(real, sem, event=ds.targets.event, time=ds.targets.time)
    assert base["total_violations"] == 0, base["details"]
    repaired = repair_component_features(real, sem)
    assert repaired.equals(real)
    # Method C determinism / constraints.
    n = len(real)
    prov = np.arange(n, dtype=np.int64)
    c1 = generate_method_c_frame(
        real, np.asarray(ds.targets.event), np.asarray(ds.targets.time),
        n_synthetic=n, seed=12345, provenance_ids=prov,
        provenance_pattern_ids=np.zeros(n, dtype=np.int64), sem=sem,
    )
    c2 = generate_method_c_frame(
        real, np.asarray(ds.targets.event), np.asarray(ds.targets.time),
        n_synthetic=n, seed=12345, provenance_ids=prov,
        provenance_pattern_ids=np.zeros(n, dtype=np.int64), sem=sem,
    )
    assert c1[0].equals(c2[0]) and np.array_equal(c1[1], c2[1]) and np.allclose(c1[2], c2[2], rtol=0, atol=0)
    assert evaluate_constraints(c1[0], sem, event=c1[1], time=c1[2])["total_violations"] == 0
    assert np.all(c1[2] > 99.0)
    assert set(np.unique(c1[1])).issubset({0, 1})
    # Method B determinism / same-event-status label policy / constraints.
    b1 = generate_method_b_frame(
        real, np.asarray(ds.targets.event), np.asarray(ds.targets.time),
        n_synthetic=n, seed=54321, alpha=0.5, sem=sem, provenance_ids=prov,
    )
    b2 = generate_method_b_frame(
        real, np.asarray(ds.targets.event), np.asarray(ds.targets.time),
        n_synthetic=n, seed=54321, alpha=0.5, sem=sem, provenance_ids=prov,
    )
    assert b1[0].equals(b2[0]) and np.array_equal(b1[1], b2[1]) and np.array_equal(b1[3], b2[3])
    assert evaluate_constraints(b1[0], sem, event=b1[1], time=b1[2])["total_violations"] == 0
    assert b1[5]["duplicate_count_after_repair"] == 0
    assert np.array_equal(b1[1], np.asarray(ds.targets.event))
    assert np.all(b1[2] <= np.asarray(ds.targets.time) + 1e-12)
    assert np.all(b1[2] > 99.0)
    # Method A raw perturbation determinism / constraints / synthetic IDs disjoint.
    train_sources = compact_fold_fixture["train_sources"]
    forbidden = set(compact_fold_fixture["train_ids"]) | set(compact_fold_fixture["val_ids"])
    a1, ma1 = generate_method_a_sources(
        train_sources, candidate_id="M12B_CONSTRAINED_1X", n_copies=1, seed=777, forbidden_ids=forbidden
    )
    a2, ma2 = generate_method_a_sources(
        train_sources, candidate_id="M12B_CONSTRAINED_1X", n_copies=1, seed=777, forbidden_ids=forbidden
    )
    assert a1.main_source.equals(a2.main_source)
    assert all(a1.supplementary_sources[t].equals(a2.supplementary_sources[t]) for t in a1.supplementary_sources)
    assert set(a1.alignment.patient_ids).isdisjoint(forbidden)
    assert len(a1.alignment.patient_ids) == n
    from novartis_pfs.deployment.k03_pipeline import _build_component_dataset
    syn_ds, _, _, _ = _build_component_dataset(a1, compact_fold_fixture["component_cfg"], compact_fold_fixture["k03_config"])
    assert evaluate_constraints(syn_ds.X, sem, event=syn_ds.targets.event, time=syn_ds.targets.time)["total_violations"] == 0
    # Duplication controls deterministic identical copies only.
    d1, de1, dt1, dp1, _, dmeta = duplicate_training_frame(
        real, np.asarray(ds.targets.event), np.asarray(ds.targets.time),
        n_copies=1, provenance_ids=prov,
    )
    assert d1.equals(real.reset_index(drop=True))
    def _row_tup(df):
        return [tuple("" if pd.isna(x) else str(x) for x in row) for row in df.astype(object).itertuples(index=False, name=None)]
    assert _row_tup(d1) == _row_tup(real)
    assert len(d1) == n and dmeta["n_synthetic"] == n
    assert np.array_equal(dp1, prov)


def test_m12b_weighted_rank_parity_provenance_and_bounded_memory() -> None:
    rng = np.random.default_rng(11)
    n = 90
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"f{i}" for i in range(4)])
    event = np.r_[np.ones(45, dtype=int), np.zeros(45, dtype=int)]
    time = np.where(event == 1, rng.uniform(120, 800, n), rng.uniform(150, 900, n))
    order = np.argsort(-event, kind="mergesort")
    X = X.iloc[order].reset_index(drop=True)
    event = event[order]
    time = time[order]
    targets = SurvivalTargets(event=event, time=time)
    base = fit_pairwise_ranking_linear(
        X, targets, model_id="base", config_id="base", l2=1.0, max_iter=150
    )
    weights = np.ones(n, dtype=float)
    prov1 = np.arange(n, dtype=np.int64)
    gen, diag = fit_weighted_pairwise_ranking_linear(
        X, targets, row_weights=weights, provenance_primary=prov1,
        provenance_secondary=None, model_id="gen", config_id="gen", l2=1.0, max_iter=150,
    )
    assert np.allclose(base.coef_.to_numpy(), gen.coef_.to_numpy(), rtol=1e-6, atol=1e-8)
    assert np.allclose(base.predict(X), gen.predict(X), rtol=1e-6, atol=1e-8)
    assert diag["pair_materialization"].startswith("pair indices") or "no pair x feature" in diag["pair_materialization"] or "no pair" in diag["pair_materialization"].lower()
    # Shared provenance exclusion.
    p1 = np.arange(n, dtype=np.int64)
    p1[5] = 4  # row 5 shares source provenance with row 4
    pairs = build_eligible_comparable_pairs(event, time, weights, p1)
    full_a, full_b = __import__("novartis_pfs.modeling.m6_models", fromlist=["build_comparable_pairs"]).build_comparable_pairs(event, time)
    assert pairs.candidate_pairs == len(full_a)
    assert pairs.eligible_pairs < pairs.candidate_pairs
    assert pairs.excluded_shared_provenance_pairs > 0
    full_pairs = set((int(a), int(b)) for a, b in zip(full_a, full_b))
    assert ((4, 5) in full_pairs) or ((5, 4) in full_pairs)
    assert not any((int(a) == 5 and int(b) == 4) or (int(a) == 4 and int(b) == 5) for a, b in zip(pairs.a_idx, pairs.b_idx))
    with pytest.raises(Exception):
        build_eligible_comparable_pairs(event, time, weights, p1, max_pair_memory_bytes=1)


def test_m12b_weighted_cox_consumes_weights_and_converges() -> None:
    rng = np.random.default_rng(21)
    n = 70
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    event = np.r_[np.ones(30, dtype=int), np.zeros(40, dtype=int)]
    time = np.where(event == 1, rng.uniform(120, 700, n), rng.uniform(150, 800, n))
    targets = SurvivalTargets(event=event, time=time)
    weights = np.full(n, 0.5, dtype=float)
    model = fit_weighted_xgboost_cox_model(
        X, targets, sample_weight=weights, model_id="t", config_id="t",
        params={"max_depth": 2, "eta": 0.1, "min_child_weight": 2.0, "subsample": 0.8,
                "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0,
                "num_boost_round": 5, "seed": 0, "nthread": 1, "tree_method": "hist", "device": "cpu"},
    )
    assert model.diagnostics["objective"] == "survival:cox"
    assert model.diagnostics["convergence_status"] == "completed_fixed_rounds"
    assert model.diagnostics["sample_weights_consumed_by_objective"] is True
    assert model.diagnostics["n_rows"] == n and model.diagnostics["n_features"] == 3
    assert np.all(np.isfinite(model.predict(X))) and np.all(model.predict(X) > 0)


def test_m12b_representation_determinism_rank_and_row_order() -> None:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({
        "num_a": rng.normal(size=80),
        "num_b": rng.normal(size=80),
        "num_c": rng.normal(size=80),
        "cat": rng.choice(["x", "y"], size=80),
    })
    frame.loc[3, "num_a"] = np.nan
    rep1 = LowRankMaskedRepresentation.fit(frame, rank=3, numeric_columns=["num_a", "num_b", "num_c"])
    rep2 = LowRankMaskedRepresentation.fit(frame, rank=3, numeric_columns=["num_a", "num_b", "num_c"])
    assert np.array_equal(rep1.components_, rep2.components_)
    assert rep1.fit_diagnostics_["outcomes_used_in_fit"] is False
    assert rep1.fit_diagnostics_["rank_effective"] == 3
    out1 = rep1.transform(frame)
    assert list(out1.columns) == ["num_a", "num_b", "num_c", "cat", "m12b_latent_1", "m12b_latent_2", "m12b_latent_3"]
    shuffled = frame.sample(frac=1.0, random_state=99).reset_index(drop=True)
    rep3 = LowRankMaskedRepresentation.fit(shuffled, rank=3, numeric_columns=["num_a", "num_b", "num_c"])
    out3 = rep3.transform(frame)
    assert np.allclose(out1[["m12b_latent_1", "m12b_latent_2", "m12b_latent_3"]], out3[["m12b_latent_1", "m12b_latent_2", "m12b_latent_3"]], atol=1e-10)
    # Reconstructed values are not inserted into original columns.
    assert out1["cat"].tolist() == frame["cat"].tolist()
    assert out1["num_a"].equals(frame["num_a"])


def test_m12b_quality_and_ecdf_helpers() -> None:
    assert kaplan_meier_at_horizons([1, 0], [100.0, 500.0], [365.0])["km_survival_day365"] == pytest.approx(0.5)
    summary = summarize_event_time([1, 0, 1], [120.0, 300.0, 700.0])
    assert summary["events"] == 2 and summary["censored"] == 1 and summary["all_times_gt_day99"] is True
    ecdf = TrainingReferenceECDF.fit([1.0, 2.0, 2.0])
    assert ecdf.reference_size == 3
    assert np.allclose(ecdf.transform([1.0, 2.0, 3.0]), [1 / 6, 2 / 3, 1.0])
