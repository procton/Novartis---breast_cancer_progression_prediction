from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m18.adaptation import (
    compute_importance_weights,
    discriminator_feature_columns,
    fit_weighted_pairwise_ranking,
)
from novartis_pfs.m18.config import M18ConfigError, load_m18_config
from novartis_pfs.m18.metrics import paired_domain_macro_bootstrap, repeated_primary
from novartis_pfs.m18.robust_ranking import (
    EnvironmentPairSpec,
    RobustRankingObjective,
    build_environment_pair_specs,
    fit_robust_ranking,
    run_robust_objective_verification,
)
from novartis_pfs.m18.store import M18CheckpointError, M18CheckpointStore
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/m18_strategic_reset.json"


def test_config_loads_and_validates_locked_contract() -> None:
    config, sha = load_m18_config(CONFIG_PATH)
    assert len(sha) == 64
    assert config["schema_version"] == "m18-strategic-reset-config-v1"
    assert config["starting_checkpoint"] == "761da55e521b89e37c743328aa2056afaa84116e"
    assert config["scope_and_constraints"]["kaggle_install_dependencies"] == []
    assert len(config["m18b"]["axes"]) == 5
    assert len(config["m18c"]["panel"]) == 6
    bad = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    bad["starting_checkpoint"] = "0" * 40
    bad_path = Path("/tmp/opencode/m18_bad_config.json")
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(M18ConfigError):
        load_m18_config(bad_path)
    bad2 = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    bad2["m18c"]["panel"].pop()
    bad_path.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(M18ConfigError):
        load_m18_config(bad_path)
    bad3 = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    bad3["scope_and_constraints"]["no_gpu_or_cuda"] = False
    bad_path.write_text(json.dumps(bad3), encoding="utf-8")
    with pytest.raises(M18ConfigError):
        load_m18_config(bad_path)


def test_robust_objective_verification_passes_all_synthetic_checks() -> None:
    result = run_robust_objective_verification()
    assert result["all_checks_passed"] is True
    assert set(result["gradient_checks"]) == {"uniform", "balanced", "worst_env"}
    for item in result["gradient_checks"].values():
        assert item["passed"] is True
        assert item["gradient_abs_error_max"] < 1e-5
    assert result["uniform_equivalence_to_accepted_m6"]["passed"] is True
    assert result["comparable_pair_censoring_semantics"]["passed"] is True
    assert result["deterministic_row_order"]["passed"] is True
    assert result["validation_mutation_cannot_influence_learned_coefficients"]["passed"] is True
    assert result["finite_predictions_and_convergence"]["passed"] is True
    assert result["validation_cannot_influence_environment_construction"]["passed"] is True


def _synthetic_targets_and_frame(seed: int = 7, n: int = 48, p: int = 4) -> tuple[pd.DataFrame, SurvivalTargets]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{j}" for j in range(p)])
    risk = X.to_numpy() @ rng.normal(0.0, 0.3, size=p)
    time = np.round(np.exp(2.8 - 0.4 * risk) + rng.uniform(0.0, 2.0, size=n), 1) + 99.0
    event = (rng.uniform(size=n) < 0.65).astype(int)
    event[:5] = 1
    event[-5:] = 0
    return X, SurvivalTargets(event=event, time=time)


def test_weighted_ranking_uniform_weights_equal_accepted_unweighted_objective() -> None:
    X, targets = _synthetic_targets_and_frame()
    accepted = fit_pairwise_ranking_linear(
        X, targets, model_id="accepted", config_id="accepted", l2=1.0, max_iter=400
    )
    weighted = fit_weighted_pairwise_ranking(
        X, targets, sample_weight=np.ones(len(X)), l2=1.0, max_iter=400, config_id="weighted"
    )
    assert weighted.diagnostics["n_pairs"] == accepted.diagnostics["n_pairs"]
    assert np.max(np.abs(weighted.coef_ - accepted.coef_.to_numpy())) < 1e-6
    assert np.max(np.abs(weighted.predict(X) - accepted.predict(X))) < 1e-6


def test_weighted_ranking_unequal_weights_finite_and_converges() -> None:
    X, targets = _synthetic_targets_and_frame(seed=11)
    w = np.linspace(0.5, 2.0, len(X))
    model = fit_weighted_pairwise_ranking(X, targets, sample_weight=w, l2=1.0, max_iter=400)
    pred = model.predict(X)
    assert np.isfinite(pred).all()
    assert model.diagnostics["optimizer_success"] is True
    assert model.diagnostics["pair_weight_products_mean_normalized_to"] == 1.0
    assert model.diagnostics["pair_weight_min"] <= model.diagnostics["pair_weight_max"]


def test_discriminator_feature_columns_exclude_domain_variables_and_ids() -> None:
    cfg, _ = load_m18_config(CONFIG_PATH)

    class Ctx:
        compact_columns = [
            "age_group", "menopausal_status", "stage_initial", "stage_baseline",
            "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_nsai",
            "ecog_baseline", "ecog_latest", "ecog_change", "receptor_status_slot_1",
        ]
        config = cfg

    ctx = Ctx()
    cols, excluded = discriminator_feature_columns(ctx, "baseline_ecog_severity")
    assert not any(c.startswith("ecog_") for c in cols)
    assert "ecog_baseline" in excluded
    assert all(c not in cols for c in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"))
    cols2, _ = discriminator_feature_columns(ctx, "age_at_diagnosis")
    assert "age_group" not in cols2
    cols3, _ = discriminator_feature_columns(ctx, "histologic_grade")
    assert "histologic_grade_ordinal" not in cols3 and "histologic_grade_unknown" not in cols3


def test_compute_importance_weights_synthetic_clipping_normalization_ess() -> None:
    config, _ = load_m18_config(CONFIG_PATH)
    rng = np.random.default_rng(123)
    n_src, n_tgt, n_val = 80, 60, 20
    src = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_src, 3)), columns=["a", "b", "c"])
    tgt = pd.DataFrame(rng.normal(0.4, 1.0, size=(n_tgt, 3)), columns=["a", "b", "c"])
    # Introduce some missingness to exercise median imputation.
    src.iloc[0, 0] = np.nan
    tgt.iloc[3, 1] = np.nan
    weights, diag = compute_importance_weights(
        source_compact=src,
        target_adapt_compact=tgt,
        source_ids=[f"S{i:03d}" for i in range(n_src)],
        columns=["b", "c"],
        excluded_columns=["a"],
        config=config,
    )
    assert len(weights) == n_src
    assert np.isfinite(weights).all() and np.all(weights > 0)
    assert abs(float(np.mean(weights)) - 1.0) < 1e-12
    q = diag["weights"]["normalized_weights_quantiles"]
    assert q["min"] >= 0.25 - 1e-12
    assert q["max"] <= 4.0 + 1e-12
    assert diag["discriminator"]["covariate_columns_used"] == ["b", "c"]
    assert diag["discriminator"]["excluded_domain_defining_or_derivative_columns"] == ["a"]
    assert 0 < diag["weights"]["ess_fraction_of_unweighted_source"] <= 1.0
    assert set(diag) >= {
        "discriminator", "weights", "covariate_overlap", "adaptation_eligible", "ineligibility_reason",
    }


def test_checkpoint_store_tamper_detection(tmp_path: Path) -> None:
    store = M18CheckpointStore(tmp_path, "fingerprint", "configsha")
    store.save("unit", {"x": 1})
    loaded = store.load("unit")
    assert loaded is not None and loaded["payload"] == {"x": 1}
    path = store.path("unit")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["payload"]["x"] = 2
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(M18CheckpointError):
        store.load("unit")


def test_repeated_primary_and_domain_bootstrap_small_synthetic() -> None:
    primary, reps = repeated_primary([(2027, 0.6), (2027, 0.7), (2028, 0.65)])
    assert abs(primary - ((0.65 + 0.65) / 2.0)) < 1e-12
    assert reps[2027] == pytest.approx(0.65)
    assert reps[2028] == pytest.approx(0.65)
    # Small synthetic bootstrap mechanism.
    rng = np.random.default_rng(5)
    dev_ids = [f"P{i:03d}" for i in range(60)]
    strata = {pid: ("e" if i % 2 == 0 else "c") for i, pid in enumerate(dev_ids)}
    records = []
    for dom, offset in (("d1", 0.0), ("d2", 0.5)):
        for fold in range(2):
            ids = [p for i, p in enumerate(dev_ids) if i % 4 in (fold, fold + 2)]
            ev = [1 if i % 3 else 0 for i in range(len(ids))]
            tm = [100.0 + 10.0 * i for i in range(len(ids))]
            pred_a = np.arange(len(ids), dtype=float) + offset
            pred_b = -np.arange(len(ids), dtype=float)
            records.append(
                {
                    "domain": dom,
                    "repeat_seed": 2027 + fold,
                    "outer_fold": fold,
                    "patient_ids": ids,
                    "events": ev,
                    "times": tm,
                    "predictions": {"A": pred_a.tolist(), "B": pred_b.tolist()},
                }
            )
    out = paired_domain_macro_bootstrap(
        development_ids=dev_ids,
        strata_by_id=strata,
        records=records,
        model_ids=["A", "B"],
        comparisons=[("A", "B")],
        n_resamples=40,
        seed=3201,
    )
    assert out["bootstrap_resamples"] == 40
    assert out["comparisons"][0]["candidate"] == "A"
    assert out["comparisons"][0]["valid_replicates"] > 0
    assert np.isfinite(out["comparisons"][0]["bootstrap_delta_mean"])


def test_build_environment_pairs_uses_training_records_only_and_limits() -> None:
    rng = np.random.default_rng(9)
    n = 50
    dev_ids = [f"P{i:03d}" for i in range(n)]
    train_ids = dev_ids[:35]
    event = np.array([1 if i % 2 == 0 else 0 for i in range(35)])
    time = np.array([100.0 + (i * 7) for i in range(35)])
    masks = {"g1": np.array([i < 20 for i in range(n)]), "g2": np.array([i >= 15 for i in range(n)])}
    specs, meta = build_environment_pair_specs(
        domain_names=["g1", "g2", "missing"],
        domain_masks={**masks, "missing": np.zeros(n, dtype=bool)},
        train_ids=train_ids,
        dev_ids=dev_ids,
        event=event,
        time=time,
        eligibility={"n_patients_min": 5, "events_min": 2, "censored_min": 2, "comparable_pairs_min": 5},
    )
    assert meta["G"] == len(specs) == 2
    assert any(x["environment"] == "missing" for x in meta["excluded_environments"])
    for spec in specs:
        assert isinstance(spec, EnvironmentPairSpec)
        assert spec.a_idx.size == spec.b_idx.size == spec.n_pairs > 0
        assert spec.a_idx.max() < len(train_ids)
        assert spec.b_idx.max() < len(train_ids)
