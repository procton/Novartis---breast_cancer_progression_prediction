from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m7_augmentation import (
    AugmentationError,
    apply_augmentation_policy,
    build_augmented_views,
    empty_supplementary_tables,
    patient_aggregate_weights,
    thin_m5_sources,
    validate_view_integrity,
)
from novartis_pfs.modeling.m7_domain_audit import build_pseudo_domains
from novartis_pfs.modeling.m7_runner import (
    FoldExecutionCache,
    _get_space_context,
    _prepare_campaign_context,
    load_m7_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "m7_domain_generalization.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
M3_MANIFEST_PATH = REPO_ROOT / "reports" / "m3_fold_manifest.json"


@pytest.fixture(scope="module")
def m7_context():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, sha, specs = load_m7_config(CONFIG_PATH)
    ctx = _prepare_campaign_context(data_root=DATA_ROOT, config=cfg, config_sha=sha)
    return cfg, sha, specs, ctx


def test_m7_config_predeclares_bounded_augmentation_candidates_and_pseudodomains() -> None:
    cfg, sha, specs = load_m7_config(CONFIG_PATH)
    assert len(sha) == 64
    assert cfg["starting_checkpoint"] == "d8ed4d57c1fc77e34542edf9cc8ea5bb0f1c79d7"
    ext = cfg["owner_reported_external_evaluation"]
    assert ext["K01"]["public_score"] == 0.66
    assert ext["K02"]["public_score"] == 0.66
    assert "not" in ext["interpretation"].lower()
    assert len(specs) == 17
    assert cfg["augmentation"]["plans"].keys() == {"clean", "moderate", "strong"}
    assert len(cfg["augmentation"]["plans"]["moderate"]) == 4
    assert len(cfg["augmentation"]["plans"]["strong"]) == 7
    for policy in (
        "thin75", "thin50", "ecog_dropout", "ecog_baseline_only",
        "ecog_followup_only", "prior_history_absent", "ecog_availability_mix",
        "combined_availability",
    ):
        assert policy in cfg["augmentation"]["policies"]
    assert len(cfg["robustness"]["scenarios_evaluated"]) == 13
    assert len(cfg["pseudo_domains"]["transfer_ordered_pairs"]) == 5
    assert cfg["pseudo_domains"]["minimum_target_validation_comparable_pairs_per_fold"] > 0
    assert len(cfg["ensemble_pilot"]["ensembles"]) == 3
    for ens in cfg["ensemble_pilot"]["ensembles"]:
        assert ens["weights"] == "equal"
        assert len(set(ens["components"])) == len(ens["components"])
    # References and fixed config semantics.
    assert specs["REF_K01_ECOG_CLEAN"].model_params["penalizer"] == 0.1
    assert specs["REF_K02_AFT_ECOG_CLEAN"].model_params["num_boost_round"] == 100
    assert specs["REF_K02_AFT_ECOG_CLEAN"].training_mode == "clean"
    assert specs["M7_AFT_ECOG_MOD"].training_mode == "weighted_stack"
    assert specs["M7_AFT_ECOG_MOD"].augmentation_plan == "moderate"
    assert specs["M7_RIDGE_ECOG_STRONG"].training_mode == "replica_average"
    assert specs["M7_RANK_TRANSFER_CLEAN"].feature_space == "F_SHARED_TRANSFER_V2"
    # No M7 candidate uses acquisition-sensitive feature blocks.
    for cand in specs.values():
        assert cand.policy == "clinical_value_focused"
        assert cand.blocks is None or "acquisition" not in cand.blocks


def test_augmentation_policies_deterministic_patient_grouped_and_outcomes_unchanged(m7_context) -> None:
    cfg, _sha, _specs, ctx = m7_context
    dev_sources = ctx["dev_sources"]
    dev_ids = ctx["dev_ids"]
    # Use a training-only subset and a held-out validation subset.
    train_ids = dev_ids[:180]
    val_ids = dev_ids[180:210]
    train_sources = subset_m5_feature_sources(dev_sources, train_ids)
    val_sources = subset_m5_feature_sources(dev_sources, val_ids)
    val_id_set = set(val_ids)
    # All policies deterministic; same patient set; outcomes unchanged; different real perturbations.
    base_rows = {
        table: len(frame) for table, frame in train_sources.supplementary_sources.items()
    }
    for plan in ("clean", "moderate", "strong"):
        views_a = build_augmented_views(
            train_sources, cfg["augmentation"], plan, context="test"
        )
        views_b = build_augmented_views(
            train_sources, cfg["augmentation"], plan, context="test"
        )
        assert [v.view_id for v in views_a] == [v.view_id for v in views_b]
        for left, right in zip(views_a, views_b):
            assert left.policy_name == right.policy_name
            for table in train_sources.supplementary_sources:
                pd.testing.assert_frame_equal(
                    left.sources.supplementary_sources[table],
                    right.sources.supplementary_sources[table],
                )
            integrity = validate_view_integrity(
                train_sources, left.sources, context=left.view_id
            )
            assert integrity["patient_alignment_identical"] is True
            assert integrity["outcomes_unchanged"] is True
            assert integrity["main_source_unchanged"] is True
            assert set(left.sources.alignment.patient_ids) == set(train_ids)
            assert tuple(left.sources.alignment.patient_ids) == tuple(train_ids)
            for frame in left.sources.supplementary_sources.values():
                if len(frame):
                    assert not (set(frame["USUBJID"].astype(str)) & val_id_set)
            assert np.array_equal(left.sources.targets.event, train_sources.targets.event)
            assert np.array_equal(left.sources.targets.time, train_sources.targets.time)
        if plan == "clean":
            assert len(views_a) == 1
        if plan == "moderate":
            assert len(views_a) == 4
            # ECOG availability mixture is patient-level and retains real rows only.
            mix = next(v for v in views_a if v.policy_name == "ecog_availability_mix")
            assert len(mix.sources.supplementary_sources["ECOG"]) <= base_rows["ECOG"]
            # Prior-history absence empty tables preserve columns and patient alignment.
            prior_abs = next(v for v in views_a if v.policy_name == "prior_history_absent")
            for table in ("PriorMED", "PriorRAD", "PriorSUR"):
                assert len(prior_abs.sources.supplementary_sources[table]) == 0
                assert list(prior_abs.sources.supplementary_sources[table].columns) == list(
                    train_sources.supplementary_sources[table].columns
                )
        if plan == "strong":
            assert len(views_a) == 7
            drop = next(v for v in views_a if v.policy_name == "ecog_dropout")
            assert len(drop.sources.supplementary_sources["ECOG"]) == 0
            baseline = next(v for v in views_a if v.policy_name == "ecog_baseline_only")
            followup = next(v for v in views_a if v.policy_name == "ecog_followup_only")
            bframe = baseline.sources.supplementary_sources["ECOG"]
            fframe = followup.sources.supplementary_sources["ECOG"]
            bdays = pd.to_numeric(bframe["ECOGDAY"], errors="coerce")
            fdays = pd.to_numeric(fframe["ECOGDAY"], errors="coerce")
            assert bool((bdays <= 0).all()) if len(bframe) else True
            assert bool(((fdays > 0) & (fdays <= 99)).all()) if len(fframe) else True
            assert len(bframe) + len(fframe) <= base_rows["ECOG"] + 1
    # No augmented outcomes or alignment differ; validation subset remains untouched.
    assert set(val_sources.alignment.patient_ids) == val_id_set
    assert not (val_id_set & set(train_sources.alignment.patient_ids))
    # Direct perturbation functions errors/nonfabrication checks.
    with pytest.raises(AugmentationError):
        thin_m5_sources(train_sources, retention_percent=0, seed=1)
    with pytest.raises(AugmentationError):
        apply_augmentation_policy(train_sources, {"kind": "unknown"})
    empty = empty_supplementary_tables(train_sources, ["ECOG", "PriorMED"])
    assert len(empty.supplementary_sources["ECOG"]) == 0
    assert len(empty.supplementary_sources["PriorMED"]) == 0
    assert list(empty.supplementary_sources["PriorMED"].columns) == list(
        train_sources.supplementary_sources["PriorMED"].columns
    )
    assert np.array_equal(empty.targets.event, train_sources.targets.event)


def test_ecog_patient_mix_is_patient_level_not_row_or_order_dependent(m7_context) -> None:
    cfg, _sha, _specs, ctx = m7_context
    train_sources = subset_m5_feature_sources(ctx["dev_sources"], ctx["dev_ids"][:250])
    policy = cfg["augmentation"]["policies"]["ecog_availability_mix"]
    a = apply_augmentation_policy(train_sources, policy, context="mix_a")
    # Reverse supplementary rows and main rows for a copy; patient-level hashing must preserve retained set by patient/day.
    shuffled = M5FeatureSources(
        main_source=train_sources.main_source.copy(deep=True),
        supplementary_sources={
            table: frame.iloc[::-1].reset_index(drop=True).copy(deep=True)
            for table, frame in train_sources.supplementary_sources.items()
        },
        targets=train_sources.targets,
        alignment=train_sources.alignment,
        metadata=train_sources.metadata,
        m4_legacy_supplementary_sources={
            table: frame.iloc[::-1].reset_index(drop=True).copy(deep=True)
            for table, frame in train_sources.m4_legacy_supplementary_sources.items()
        },
    )
    b = apply_augmentation_policy(shuffled, policy, context="mix_b")
    af = a.supplementary_sources["ECOG"]
    bf = b.supplementary_sources["ECOG"]
    key = ["USUBJID", "ECOGDAY", "ECOG"]
    assert sorted(map(tuple, af[key].astype(str).to_numpy())) == sorted(
        map(tuple, bf[key].astype(str).to_numpy())
    )
    # Patient-level modes are deterministic by patient hash, not by row order.
    assert set(af["USUBJID"]) == set(bf["USUBJID"])
    # Empty/missing day tables should error clearly on malformed day values.
    bad = train_sources.supplementary_sources["ECOG"].copy(deep=True)
    bad.loc[0, "ECOGDAY"] = "not-a-day"
    bad_sources = M5FeatureSources(
        main_source=train_sources.main_source.copy(deep=True),
        supplementary_sources={**train_sources.supplementary_sources, "ECOG": bad},
        targets=train_sources.targets,
        alignment=train_sources.alignment,
        metadata=train_sources.metadata,
        m4_legacy_supplementary_sources=train_sources.m4_legacy_supplementary_sources,
    )
    with pytest.raises(AugmentationError):
        apply_augmentation_policy(
            bad_sources,
            cfg["augmentation"]["policies"]["ecog_baseline_only"],
            context="bad",
        )


def test_patient_aggregate_weights_controlled_for_multi_view_training() -> None:
    ids_one = ["a", "b", "c", "d"]
    ids_two = ["d", "c", "b", "a"]  # same set, different order permitted
    ids_three = ["a", "b", "c", "d"]
    weights, summary = patient_aggregate_weights([ids_one, ids_two, ids_three])
    assert summary["n_views"] == 3
    assert summary["patient_count"] == 4
    assert summary["row_count"] == 12
    assert summary["row_weight"] == pytest.approx(1.0 / 3.0)
    assert summary["patient_total_weight_min"] == pytest.approx(1.0)
    assert summary["patient_total_weight_max"] == pytest.approx(1.0)
    assert summary["patient_total_weight_max_abs_deviation"] <= 1e-12
    assert summary["all_patient_weights_controlled"] is True
    assert weights.shape == (12,)
    assert np.all(weights > 0.0)
    # Duplicate patient in a view is rejected rather than giving disproportionate weight.
    with pytest.raises(AugmentationError):
        patient_aggregate_weights([["a", "a", "b"], ["a", "b", "b"]])
    # Missing patient in any view is rejected.
    with pytest.raises(AugmentationError):
        patient_aggregate_weights([["a", "b", "c"], ["a", "b"]])
    # Empty view list rejected.
    with pytest.raises(AugmentationError):
        patient_aggregate_weights([])


def test_m7_fold_cache_views_and_scenarios_never_use_validation_or_confirmation_patients(m7_context) -> None:
    cfg, _sha, specs, ctx = m7_context
    bundle = ctx["bundle"]
    repeat = bundle.repeats[0]
    fold = repeat.folds[0]
    expected = ctx["contract"].expected_folds[(repeat.repeat_seed, fold.outer_fold)]
    cache = FoldExecutionCache(
        config=cfg,
        protocol=ctx["protocol"],
        scenario_specs=ctx["scenario_specs"],
        zero_support_columns=ctx["zero_support_columns"],
        dev_sources=ctx["dev_sources"],
        bundle=bundle,
        repeat=repeat,
        fold=fold,
    )
    train_ids = set(cache.train_ids)
    val_ids = set(cache.val_ids)
    protected = val_ids | set(ctx["confirmation_ids"])
    assert not (train_ids & protected)
    # All augmented view source tables belong only to training patients.
    for plan in ("moderate", "strong"):
        cache_config = cfg
        for entry in cache_config["augmentation"]["plans"][plan]:
            view_sources = cache.get_view_sources(plan, str(entry["view_id"]))
            for frame in view_sources.supplementary_sources.values():
                if len(frame):
                    assert not (set(frame["USUBJID"].astype(str)) & protected)
            assert set(view_sources.alignment.patient_ids) == train_ids
    # Fold cache feature frames are training-only and aligned.
    specs_all = m5_feature_specs()
    space_cache: dict = {}
    cand = specs["M7_AFT_ECOG_MOD"]
    space = _get_space_context(
        cand,
        dev_sources=ctx["dev_sources"],
        space_cache=space_cache,
        specs_all=specs_all,
    )
    fs = cache.get_fold_space(space)
    assert tuple(fs.train_ids) == cache.train_ids
    assert tuple(fs.val_ids) == cache.val_ids
    assert fs.guarded.raw.fitted is True
    for sid in ("S01", "S04", "S02_50pct", "K01_S_ECOG_DROPOUT", "S03_input_ablation"):
        case = cache.get_stress_case(fs, sid)
        assert list(case["encoded"].columns) == list(fs.X_val_encoded.columns)
        assert len(case["encoded"]) == len(cache.val_ids)
        if case["invariant_required"]:
            assert case["feature_matrix_identical_to_clean"] is True
    # Clean K02 reference features remain exact on this fold; no targets in feature matrices.
    k02_space = _get_space_context(
        specs["REF_K02_AFT_ECOG_CLEAN"],
        dev_sources=ctx["dev_sources"],
        space_cache=space_cache,
        specs_all=specs_all,
    )
    assert "USUBJID" not in k02_space.dataset.X.columns
    assert "PROGRESSDAY" not in k02_space.dataset.X.columns
    assert "STUDYTYPE" not in k02_space.dataset.X.columns
