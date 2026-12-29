from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m12c.features import BASE_COMPACT_COLUMNS
from novartis_pfs.m29.config import DIRECT_THERAPY_FEATURES
from novartis_pfs.m29.models import fit_reference_ecdf
from novartis_pfs.m29_1.config import (
    M29_1_CONFIG_CANONICAL_SHA256,
    M29_1_CONFIG_FILE_SHA256,
    M29_1ConfigError,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m29_1_config,
)
from novartis_pfs.m29_1.dispatch import M29_1DispatchError, predict_bundle_explicit, resolve_scenario_inputs
from novartis_pfs.m29_1.root_cause import build_root_cause_report
from novartis_pfs.m29_1.retrospective import build_retrospective_scope_report
import novartis_pfs.m29.fold as old_fold
import novartis_pfs.m29_1.dispatch as corrected_dispatch

ROOT = Path(__file__).resolve().parents[1]


def test_m29_1_config_locked_and_scientific_preservation(tmp_path: Path) -> None:
    cfg, sha, orig = load_m29_1_config(ROOT / "configs/m29_1_stress_integrity_correction.json")
    assert sha == M29_1_CONFIG_FILE_SHA256
    assert M29_1_CONFIG_CANONICAL_SHA256 == "19a3778dc07ce1d297fbae4060c4ce6ffd9253e6dc507911db8ab360dda0b5bf"
    assert cfg["original_config_file_sha256"] == "8a13de225847b15404646e2ed57b8949b25dd0c59ad4a65b4a66f5f5592145ef"
    assert cfg["preserved_scientific_contract"]["original_route_a"] == orig["decision_rules"]["route_a_clean_improvement"]
    assert cfg["preserved_scientific_contract"]["original_route_b"] == orig["decision_rules"]["route_b_observation_robustness_opportunity"]
    assert cfg["preserved_scientific_contract"]["original_route_c"] == orig["decision_rules"]["route_c_treatment_transfer_opportunity"]
    assert cfg["corrected_dispatch_contract"]["fail_closed_on_missing_scenario_inputs"] is True
    assert cfg["corrected_dispatch_contract"]["must_never_fall_back_to_clean_for_non_clean_scenario"] is True
    assert len(implementation_fingerprint()["combined_sha256"]) == 64
    assert len(experiment_fingerprint(sha)) == 64
    mutated = copy.deepcopy(cfg)
    mutated["decision_statuses"]["no_candidate"] = "RELAXED"
    bad = tmp_path / "m29_1_mutated.json"
    bad.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(M29_1ConfigError):
        load_m29_1_config(bad)
    bad.write_bytes((ROOT / "configs/m29_1_stress_integrity_correction.json").read_bytes() + b"\n")
    with pytest.raises(M29_1ConfigError):
        load_m29_1_config(bad)


class _FakePre:
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"enc": X["age_group"].to_numpy(dtype=float)}, index=X.index)

    def ablate_acquisition_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.copy(deep=True)


class _FakeLinear:
    def __init__(self, scale: float):
        self.scale = scale

    def predict_linear(self, X: pd.DataFrame) -> np.ndarray:
        return X["enc"].to_numpy(dtype=float) * self.scale


class _FakeT04:
    def predict(self, D: np.ndarray) -> np.ndarray:
        return np.asarray(D[:, 0] * 0.6 + D[:, 1] * 0.4, dtype=float)


def _synthetic_context_and_bundle() -> tuple[SimpleNamespace, dict, list[str], np.ndarray, np.ndarray]:
    qids = ["p0", "p1", "p2", "p3"]
    compact_cols = list(BASE_COMPACT_COLUMNS)
    transfer_cols = list(DIRECT_THERAPY_FEATURES) + ["therapy_class_count", "age_group", "ecg_delta"]
    cat_cols = list(DIRECT_THERAPY_FEATURES) + ["age_group"]
    def frame(base_val: float, ecg_val: float) -> dict:
        compact = pd.DataFrame(0.0, index=range(4), columns=compact_cols)
        compact["age_group"] = [base_val + 0.1 * i for i in range(4)]
        compact["stage_initial"] = [1.0, 2.0, 3.0, 4.0]
        for j, c in enumerate(DIRECT_THERAPY_FEATURES):
            compact[c] = [float((i + j) % 2) for i in range(4)]
        transfer = pd.DataFrame({
            c: [float((i + j) % 2) for i in range(4)] for j, c in enumerate(DIRECT_THERAPY_FEATURES)
        })
        transfer["therapy_class_count"] = [1.0, 2.0, 1.0, 2.0]
        transfer["age_group"] = [base_val + 0.1 * i for i in range(4)]
        transfer["ecg_delta"] = [ecg_val + 0.01 * i for i in range(4)]
        categorical = pd.DataFrame({c: [str(i % 2) for i in range(4)] for c in DIRECT_THERAPY_FEATURES})
        categorical["age_group"] = [str(i + 1) for i in range(4)]
        raw_main = pd.DataFrame({"USUBJID": qids, "THERAPY1": ["0", "1", "0", "1"], "THERAPY2": ["1", "0", "1", "0"], "THERAPY3": ["0"] * 4, "THERAPY4": ["0"] * 4})
        return {"compact": compact, "transfer_p3": transfer, "raw_main": raw_main, "categorical": categorical}
    clean = frame(0.1, 0.0)
    stressed = frame(0.1, 0.8)  # S05c changes transfer/C7 only; compact remains identical
    context = SimpleNamespace(
        dev_ids=list(qids), compact_columns=compact_cols, transfer_columns=transfer_cols,
        categorical_columns=cat_cols, frames={"clean": clean, "S05c_ecg_and_qol_absent": stressed},
    )
    refs = {
        "ref_T": fit_reference_ecdf(np.asarray([0.05, 0.10, 0.15, 0.20]), "refT"),
        "ref_T02": fit_reference_ecdf(np.asarray([0.10, 0.20, 0.30, 0.40]), "refT02"),
        "ref_T04": fit_reference_ecdf(np.asarray([0.15, 0.25, 0.35, 0.45]), "refT04"),
    }
    bundle = {
        "ab": object(), "pre_compact": _FakePre(), "t03": _FakeLinear(0.1), "ctrl": _FakeLinear(0.05),
        "c7_t01": object(), "c7_t02": object(), "t04": _FakeT04(), **refs,
    }
    ref_clean = np.asarray([0.05, 0.06, 0.07, 0.08])
    ref_stressed = np.asarray([0.50, 0.51, 0.52, 0.53])
    return context, bundle, qids, ref_clean, ref_stressed


def _fake_ab(ab, context, *, compact, raw_main, ids, scenario_tag):
    vals = compact["age_group"].to_numpy(dtype=float)
    return {"A0_norm": vals * 0.2, "A0_raw": vals, "B2_norm": vals * 0.1, "B2_raw": vals}


def _fake_c7(c7, context, *, transfer, ids, scenario_tag):
    vals = transfer["ecg_delta"].to_numpy(dtype=float)
    raw = vals * 0.5 + transfer["age_group"].to_numpy(dtype=float) * 0.01
    D = np.column_stack([raw, raw * 0.25])
    return raw, D


def test_m29_1_regression_original_clean_fallback_defect_and_corrected_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    context, bundle, qids, ref_clean, ref_stressed = _synthetic_context_and_bundle()
    recorded_old = {"transfer": [], "compact": []}
    recorded_new = {"transfer": [], "compact": []}

    def old_ab(ab, ctx, *, compact, raw_main, ids, scenario_tag):
        recorded_old["compact"].append(compact.copy(deep=True))
        return _fake_ab(ab, ctx, compact=compact, raw_main=raw_main, ids=ids, scenario_tag=scenario_tag)

    def old_c7(c7, ctx, *, transfer, ids, scenario_tag):
        recorded_old["transfer"].append(transfer.copy(deep=True))
        return _fake_c7(c7, ctx, transfer=transfer, ids=ids, scenario_tag=scenario_tag)

    def new_ab(ab, ctx, *, compact, raw_main, ids, scenario_tag):
        recorded_new["compact"].append(compact.copy(deep=True))
        return _fake_ab(ab, ctx, compact=compact, raw_main=raw_main, ids=ids, scenario_tag=scenario_tag)

    def new_c7(c7, ctx, *, transfer, ids, scenario_tag):
        recorded_new["transfer"].append(transfer.copy(deep=True))
        return _fake_c7(c7, ctx, transfer=transfer, ids=ids, scenario_tag=scenario_tag)

    monkeypatch.setattr(old_fold, "predict_neutral_ab", old_ab)
    monkeypatch.setattr(old_fold, "predict_neutral_c7", old_c7)
    monkeypatch.setattr(corrected_dispatch, "predict_neutral_ab", new_ab)
    monkeypatch.setattr(corrected_dispatch, "predict_neutral_c7", new_c7)

    # Original defective main-path call: stress tag without explicit scenario frames.
    old_out = old_fold._predict_bundle(
        context, bundle, query_ids=qids, ref_raw_pred=ref_stressed,
        scenario_tag="S05c_ecg_and_qol_absent",
    )
    old_out_clean_ref = old_fold._predict_bundle(
        context, bundle, query_ids=qids, ref_raw_pred=ref_clean, scenario_tag="clean",
    )
    # Mutation-style defect detection: original candidate transfer path received CLEAN ecg_delta (zeros).
    assert np.allclose(recorded_old["transfer"][0]["ecg_delta"].to_numpy(), [0.0, 0.01, 0.02, 0.03])
    assert np.array_equal(old_out["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"], old_out_clean_ref["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"])
    assert np.array_equal(old_out["panel"]["T02_COMPLETE_BASELINE_THERAPY_ABLATION"], old_out_clean_ref["panel"]["T02_COMPLETE_BASELINE_THERAPY_ABLATION"])
    assert np.array_equal(old_out["panel"]["T03_TREATMENT_STRATIFIED_COX"], old_out_clean_ref["panel"]["T03_TREATMENT_STRATIFIED_COX"])

    # Corrected fail-closed explicit scenario resolution and prediction.
    resolved = resolve_scenario_inputs(context, "S05c_ecg_and_qol_absent", qids)
    assert resolved.provenance == "context.frames[S05c_ecg_and_qol_absent]"
    assert np.allclose(resolved.transfer_p3["ecg_delta"].to_numpy(), [0.8, 0.81, 0.82, 0.83])
    corrected_out = predict_bundle_explicit(
        context, bundle, scenario_id="S05c_ecg_and_qol_absent", query_ids=qids,
        ref_raw_pred=ref_stressed, resolved=resolved,
    )
    # Correction actually passes stressed transfer frame to candidate arms.
    assert np.allclose(recorded_new["transfer"][0]["ecg_delta"].to_numpy(), [0.8, 0.81, 0.82, 0.83])
    assert not np.array_equal(corrected_out["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"], old_out_clean_ref["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"])
    assert not np.array_equal(corrected_out["panel"]["T02_COMPLETE_BASELINE_THERAPY_ABLATION"], old_out_clean_ref["panel"]["T02_COMPLETE_BASELINE_THERAPY_ABLATION"])
    assert not np.array_equal(corrected_out["panel"]["T04_WITHIN_TREATMENT_RANKING"], old_out_clean_ref["panel"]["T04_WITHIN_TREATMENT_RANKING"])
    # Unaffected compact-only components remain invariant because compact input is unchanged in S05c.
    assert np.array_equal(corrected_out["panel"]["T03_TREATMENT_STRATIFIED_COX"], old_out_clean_ref["panel"]["T03_TREATMENT_STRATIFIED_COX"])
    assert np.array_equal(corrected_out["panel"]["CTRL_UNSTRATIFIED_NEUTRAL_COX"], old_out_clean_ref["panel"]["CTRL_UNSTRATIFIED_NEUTRAL_COX"])
    # T05/T06 recompute dependent T02/T04 and REF contributions.
    expected_t06 = 0.5 * corrected_out["components"]["t02_norm"] + 0.5 * corrected_out["components"]["t04_norm"]
    assert np.max(np.abs(corrected_out["panel"]["T06_NEUTRAL_CONDITIONAL_ENSEMBLE"] - expected_t06)) <= 1e-15
    assert not np.array_equal(corrected_out["panel"]["T06_NEUTRAL_CONDITIONAL_ENSEMBLE"], old_out["panel"]["T06_NEUTRAL_CONDITIONAL_ENSEMBLE"])
    # Corrected clean path remains identical to original clean path.
    resolved_clean = resolve_scenario_inputs(context, "clean", qids)
    corrected_clean = predict_bundle_explicit(
        context, bundle, scenario_id="clean", query_ids=qids,
        ref_raw_pred=ref_clean, resolved=resolved_clean,
    )
    assert np.array_equal(corrected_clean["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"], old_out_clean_ref["panel"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"])
    assert np.array_equal(corrected_clean["panel"]["T03_TREATMENT_STRATIFIED_COX"], old_out_clean_ref["panel"]["T03_TREATMENT_STRATIFIED_COX"])
    # Deliberately misrouted clean frame is rejected; omitted/missing views are rejected.
    with pytest.raises(M29_1DispatchError):
        predict_bundle_explicit(context, bundle, scenario_id="S05c_ecg_and_qol_absent", query_ids=qids, ref_raw_pred=ref_stressed, resolved=resolved_clean)
    with pytest.raises(M29_1DispatchError):
        resolve_scenario_inputs(context, "UNKNOWN_SCENARIO", qids)
    with pytest.raises(M29_1DispatchError):
        resolve_scenario_inputs(context, "S05c_ecg_and_qol_absent", qids, explicit_frames=context.frames["clean"], allow_explicit_overrides=True)
    with pytest.raises(M29_1DispatchError):
        resolve_scenario_inputs(context, "clean", qids, explicit_frames={"compact": context.frames["clean"]["compact"]}, allow_explicit_overrides=True)
    # Fitted state bundle is not mutated by explicit dispatch.
    assert isinstance(bundle["pre_compact"], _FakePre) and isinstance(bundle["t04"], _FakeT04)


def test_m29_1_root_cause_and_retrospective_static_audit() -> None:
    rc = build_root_cause_report(ROOT)
    assert rc["confirmed_source_defect"] is True
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"] == 44
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["T03_TREATMENT_STRATIFIED_COX"] == 45
    assert rc["corroborating_historical_evidence"]["historical_transfer_proxy_equals_clean_and_deltas"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"]["historical_transfer_equals_clean"] is True
    retro = build_retrospective_scope_report(ROOT)
    assert retro["findings"]["M28"]["same_defect_pattern_found"] is False
    assert retro["findings"]["M27B"]["same_defect_pattern_found"] is False
    assert retro["findings"]["M29_original"]["same_defect_pattern_found"] is True
    assert retro["other_affected_historical_milestone_identified"] is False
