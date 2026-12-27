"""Single-fold M22 fitting, parity, validation predictions and checksummed payload."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m12c.features import TOX_CODED_COLUMNS, TOX_COMPACT_COLUMNS, build_toxicity_block
from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.features import make_compact_preprocessor
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .conditional import fit_fold_conditional_burden
from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B_TO_E, D01,
    ELIGIBLE_STANDALONE,
    SCENARIO_ORDER_ALL,
    T05_SCENARIO,
    T06_SCENARIO,
    VIEW_COLUMNS,
)
from .context import inner_folds_for_key
from .features import (
    assemble_candidate_raw,
    candidate_new_block_names,
    history_b01_columns,
    make_b01_preprocessor,
    make_m22_preprocessor,
)
from .store import M22Store
from .representation_diagnostics import summarize_feature_blocks
from .toxicity import (
    ToxicityRawTable,
    ToxicityRepresentationFactory,
    parse_toxicity_raw_main,
)


class M22FoldError(RuntimeError):
    """M22 fold fitting, parity, numerical or integrity failure."""


def _fingerprint_xgb(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _score(context: Any, key: tuple[int, int], preds: Sequence[float] | np.ndarray, label: str) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(preds, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M22FoldError(f"Invalid predictions for {label}:{key}")
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    score = fold_registry_concordance(times, arr, events)
    for f in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if f == "n_patients" else f)
        if int(actual) != int(meta["expected"][f]):
            raise M22FoldError(f"Fold count mismatch {f} for {label}:{key}")
    return float(score.c_index)


def _predict_finite(model: Any, X: pd.DataFrame, label: str) -> np.ndarray:
    pred = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if len(pred) != len(X) or not bool(np.isfinite(pred).all()):
        raise M22FoldError(f"Non-finite model predictions: {label}")
    return pred


def _pre_metadata(pre: Any) -> dict[str, Any]:
    desc = pre.describe()
    keep = (
        "preprocessing_version", "missingness_policy", "acquisition_restricted",
        "raw_feature_count", "encoded_feature_count", "encoded_feature_names_sha256",
        "raw_features_dropped", "encoded_columns_dropped",
        "acquisition_sensitive_encoded_columns", "categorical_missing_unseen_level_columns",
        "numeric_median_imputed_raw_features", "categorical_raw_features_encoded",
        "scaling", "acquisition_sensitive_raw_features", "fit_uses_validation_or_test",
        "contains_patient_ids_or_targets",
    )
    out = {k: desc.get(k) for k in keep}
    out["encoded_feature_names"] = list(desc["encoded_feature_names"])
    out["raw_features_dropped_count"] = len(desc["raw_features_dropped"])
    out["encoded_columns_dropped_count"] = len(desc["encoded_columns_dropped"])
    out["s03_input_ablation_target_columns_count"] = len(desc.get("s03_input_ablation_target_columns", []))
    return out


def _model_metadata(model: Any, X_train: pd.DataFrame, runtime: float) -> dict[str, Any]:
    diag = dict(model.diagnostics)
    keep = (
        "library", "library_version", "objective", "label_convention", "prediction_scale",
        "num_boost_round", "fixed_train_budget_no_early_stopping", "early_stopping_used",
        "tree_method", "device", "build_use_cuda", "convergence_status", "warnings",
        "n_features", "n_rows", "model_params", "wrapper_version",
    )
    out = {k: diag.get(k) for k in keep if k in diag}
    out["model_fingerprint"] = _fingerprint_xgb(model)
    out["input_encoded_feature_count"] = int(X_train.shape[1])
    out["fit_runtime_seconds"] = float(runtime)
    return out


def ensure_m22_fold(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: M22Store,
    key: tuple[int, int],
    ref_folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        return cached
    train_ids = [str(x) for x in meta["train_ids"]]
    val_ids = [str(x) for x in meta["val_ids"]]
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M22FoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(
        train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m22_fold:{key[0]}:{key[1]}"
    )
    guard.assert_fit_ids(train_ids)
    ref = ref_folds[key]
    for sid in SCENARIO_ORDER_ALL:
        for arrname in ("B00_norm", "B00_raw", "C_norm", "C_raw", "E00"):
            arr = ref[arrname][sid]
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M22FoldError(f"Reference array invalid {arrname}:{sid}:{key}")
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    # Parse clean training/validation raw toxicity state.
    raw_train_clean = context.slice_raw(context.raw_main_clean, train_ids)
    table_train = parse_toxicity_raw_main(raw_train_clean, train_ids)
    raw_val_clean = context.subset_raw_main("clean", val_ids)
    table_val_clean = parse_toxicity_raw_main(raw_val_clean, val_ids)
    # Validation toxicity tables for all scenarios (T05 replaced after factory fit).
    table_val_by_sid: dict[str, ToxicityRawTable] = {"clean": table_val_clean}
    raw_val_by_sid: dict[str, pd.DataFrame] = {"clean": raw_val_clean}
    for sid in ALL_SCENARIOS:
        if sid == T05_SCENARIO:
            continue
        raw_s = context.subset_raw_main(sid, val_ids)
        raw_val_by_sid[sid] = raw_s
        table_val_by_sid[sid] = parse_toxicity_raw_main(raw_s, val_ids)
    # Fit canonical immutable toxicity representation factory on clean outer training only.
    factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    # T05 validation raw state: blank training-derivative rare slots only.
    table_t05 = table_val_clean.blank_rare_slots(factory.rare_indices)
    raw_t05 = raw_val_clean.copy(deep=True)
    for g in factory.rare_indices:
        for j in factory.rare_indices[g]:
            raw_t05[VIEW_COLUMNS[g][j]] = ""
    table_val_by_sid[T05_SCENARIO] = table_t05
    raw_val_by_sid[T05_SCENARIO] = raw_t05
    # Compute validation feature blocks once per scenario with clean-fitted factory.
    blocks_train = factory.compute_blocks(table_train)
    blocks_val = {sid: factory.compute_blocks(table_val_by_sid[sid]) for sid in SCENARIO_ORDER_ALL}
    # Conditional burden Ridge: 3 inner folds + clean outer model and validation residuals.
    baseline_train = context.subset_compact("clean", train_ids).loc[:, list(config["representation_spec"]["conditional_burden"]["baseline_covariates"])].reset_index(drop=True)
    # Use exact locked covariate list from config via helper: baseline columns are exactly 24 compact columns.
    baseline_val_by_sid = {}
    for sid in SCENARIO_ORDER_ALL:
        base30 = context.subset_compact(sid, val_ids)
        baseline_val_by_sid[sid] = base30.loc[:, list(baseline_train.columns)].reset_index(drop=True)
    inner_folds = inner_folds_for_key(context, key)
    conditional = fit_fold_conditional_burden(
        outer_train_ids=train_ids,
        inner_folds=inner_folds,
        baseline_train=baseline_train,
        baseline_val_by_sid=baseline_val_by_sid,
        table_train=table_train,
        table_val_by_sid=table_val_by_sid,
    )
    base_train_df = context.subset_compact("clean", train_ids).reset_index(drop=True)
    # Deterministic accepted component-A refit for exact normalized scenario predictions.
    pre_a = make_compact_preprocessor(context.compact_blocks)
    pre_a.fit(base_train_df)
    X_train_a = pre_a.transform(base_train_df).reset_index(drop=True)
    model_a = fit_component_a(X_train_a, targets_train, prefix=f"M22_REF_A_{key[0]}_{key[1]}")
    train_raw_a = _predict_finite(model_a, X_train_a, "component_a_train")
    ecdf_a = TrainingReferenceECDF.fit(train_raw_a)
    if ecdf_a.reference_size != len(train_ids):
        raise M22FoldError("Component A ECDF reference size mismatch")
    A_norm_by_sid: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        base_val_a = context.subset_compact(sid, val_ids).reset_index(drop=True)
        X_val_a = pre_a.transform(base_val_a).reset_index(drop=True)
        raw_a_val = _predict_finite(model_a, X_val_a, f"component_a:{sid}")
        A_norm_by_sid[sid] = np.asarray(ecdf_a.transform(raw_a_val), dtype=float)
    a_clean_parity = float(np.max(np.abs(A_norm_by_sid["clean"] - np.asarray(ref["A_norm"]["clean"], dtype=float))))
    if a_clean_parity > 1e-9:
        raise M22FoldError(f"Component A clean parity failed at {key}: {a_clean_parity}")
    # Verify exact component A round-trip against stored K03 ENS_00/B00/C on all existing 30 scenarios.
    a_scenario_parity_max = 0.0
    for sid in ALL_SCENARIOS:
        recon = 3.0 * ref["E00"][sid] - ref["B00_norm"][sid] - ref["C_norm"][sid]
        a_scenario_parity_max = max(a_scenario_parity_max, float(np.max(np.abs(A_norm_by_sid[sid] - recon))))
    if a_scenario_parity_max > 1e-9:
        raise M22FoldError(f"Component A scenario reconstruction parity failed at {key}: {a_scenario_parity_max}")
    # Reference scores per scenario before candidate predictions.
    scenario_scores: dict[str, dict[str, float]] = {mid: {} for mid in ALL_MODEL_IDS}
    clean_scores: dict[str, float] = {}
    raw_clean_scores: dict[str, float] = {}
    clean_arrays_raw: dict[str, list[float]] = {}
    clean_arrays_norm: dict[str, list[float]] = {}
    clean_arrays_ensemble: dict[str, list[float]] = {}
    invariance_max: dict[str, dict[str, float]] = {mid: {} for mid in ALL_MODEL_IDS}
    # B00 reference clean/scenario arrays and scores.
    clean_arrays_raw[B00] = [float(v) for v in ref["B00_raw"]["clean"]]
    clean_arrays_norm[B00] = [float(v) for v in ref["B00_norm"]["clean"]]
    raw_clean_scores[B00] = _score(context, key, ref["B00_raw"]["clean"], "B00_raw")
    clean_scores[B00] = _score(context, key, ref["B00_norm"]["clean"], "B00_norm")
    for sid in ALL_SCENARIOS:
        scenario_scores[B00][sid] = _score(context, key, ref["B00_norm"][sid], f"B00:{sid}")
        invariance_max[B00][sid] = float(np.max(np.abs(ref["B00_norm"][sid] - ref["B00_norm"]["clean"])))
    # Reference A/C scenario scores not required as models but E00 is.
    clean_arrays_ensemble["E00"] = [float(v) for v in ref["E00"]["clean"]]
    clean_scores["E00"] = _score(context, key, ref["E00"]["clean"], "E00")
    for sid in ALL_SCENARIOS:
        scenario_scores["E00"][sid] = _score(context, key, ref["E00"][sid], f"E00:{sid}")
        invariance_max["E00"][sid] = float(np.max(np.abs(ref["E00"][sid] - ref["E00"]["clean"])))
    # ---------------- Historical B01 exact reproduction ----------------
    hist_cols = history_b01_columns()
    raw_hist_train = pd.concat(
        [
            base_train_df.reset_index(drop=True),
            build_toxicity_block(context.slice_raw(context.raw_main_clean, train_ids), train_ids).reset_index(drop=True),
        ],
        axis=1,
    )
    if tuple(raw_hist_train.columns) != tuple(hist_cols):
        raise M22FoldError("Historical B01 raw feature column order mismatch")
    pre_b01 = make_b01_preprocessor()
    t_fit = time.perf_counter()
    pre_b01.fit(raw_hist_train)
    X_train_b01 = pre_b01.transform(raw_hist_train).reset_index(drop=True)
    model_b01 = fit_component_b(X_train_b01, targets_train, prefix=f"M22_B01_{key[0]}_{key[1]}")
    b01_fit_time = float(time.perf_counter() - t_fit)
    train_pred_b01 = _predict_finite(model_b01, X_train_b01, "B01_train")
    ecdf_b01 = TrainingReferenceECDF.fit(train_pred_b01)
    if ecdf_b01.reference_size != len(train_ids):
        raise M22FoldError("B01 ECDF reference size mismatch")
    # Clean validation B01.
    raw_hist_val_clean = pd.concat(
        [
            context.subset_compact("clean", val_ids).reset_index(drop=True),
            build_toxicity_block(raw_val_clean, val_ids).reset_index(drop=True),
        ],
        axis=1,
    )
    X_val_b01_clean = pre_b01.transform(raw_hist_val_clean).reset_index(drop=True)
    B01_raw_clean = _predict_finite(model_b01, X_val_b01_clean, "B01_clean")
    B01_norm_clean = np.asarray(ecdf_b01.transform(B01_raw_clean), dtype=float)
    m19a_b_tox = np.asarray(ref["B_TOX_clean_norm"], dtype=float)
    b01_clean_parity = float(np.max(np.abs(B01_norm_clean - m19a_b_tox)))
    if b01_clean_parity > 1e-9:
        raise M22FoldError(f"Historical B01 clean parity failed at {key}: {b01_clean_parity}")
    E01_clean = (A_norm_by_sid["clean"] + B01_norm_clean + ref["C_norm"]["clean"]) / 3.0
    e01_clean_parity = float(np.max(np.abs(E01_clean - ref["M19_A02_clean"])))
    if e01_clean_parity > 1e-9:
        raise M22FoldError(f"Historical E01 clean parity failed at {key}: {e01_clean_parity}")
    clean_arrays_raw[B01] = [float(v) for v in B01_raw_clean]
    clean_arrays_norm[B01] = [float(v) for v in B01_norm_clean]
    raw_clean_scores[B01] = _score(context, key, B01_raw_clean, "B01_raw")
    clean_scores[B01] = _score(context, key, B01_norm_clean, "B01_norm")
    clean_arrays_ensemble["E01"] = [float(v) for v in E01_clean]
    clean_scores["E01"] = _score(context, key, E01_clean, "E01")
    # B01 scenarios and E01 scenarios.
    e01_scenario_parity_max = 0.0
    m19a_scen_ref = ref["M19A_candidate_scenario_c_index_A02"]
    for sid in ALL_SCENARIOS:
        base_val = context.subset_compact(sid, val_ids).reset_index(drop=True)
        tox_val = build_toxicity_block(raw_val_by_sid[sid], val_ids).reset_index(drop=True)
        raw_hist_val = pd.concat([base_val, tox_val], axis=1)
        if tuple(raw_hist_val.columns) != tuple(hist_cols):
            raise M22FoldError(f"Historical B01 scenario raw columns mismatch: {sid}:{key}")
        X_val = pre_b01.transform(raw_hist_val).reset_index(drop=True)
        if sid == "S03_input_ablation":
            X_val = pre_b01.ablate_acquisition_inputs(X_val).reset_index(drop=True)
        raw_pred = _predict_finite(model_b01, X_val, f"B01:{sid}")
        norm_pred = np.asarray(ecdf_b01.transform(raw_pred), dtype=float)
        scenario_scores[B01][sid] = _score(context, key, norm_pred, f"B01:{sid}")
        invariance_max[B01][sid] = float(np.max(np.abs(norm_pred - B01_norm_clean)))
        ens_sid = (A_norm_by_sid[sid] + norm_pred + ref["C_norm"][sid]) / 3.0
        scenario_scores["E01"][sid] = _score(context, key, ens_sid, f"E01:{sid}")
        invariance_max["E01"][sid] = float(np.max(np.abs(ens_sid - E01_clean)))
        if sid in m19a_scen_ref:
            e01_scenario_parity_max = max(
                e01_scenario_parity_max,
                abs(float(scenario_scores["E01"][sid]) - float(m19a_scen_ref[sid])),
            )
    if e01_scenario_parity_max > 1e-9:
        raise M22FoldError(f"Historical E01 26-scenario parity failed at {key}: {e01_scenario_parity_max}")
    candidate_diagnostics: dict[str, Any] = {
        B01: {
            "definition": "historical M12C/M19A coded toxicity component B exact reproduction",
            "preprocessor": _pre_metadata(pre_b01),
            "model": _model_metadata(model_b01, X_train_b01, b01_fit_time),
            "raw_feature_count": int(raw_hist_train.shape[1]),
            "encoded_feature_count": int(X_train_b01.shape[1]),
            "ecdf_reference_size": int(ecdf_b01.reference_size),
            "clean_normalized_parity_vs_m19a_B_TOX_max_abs": b01_clean_parity,
            "clean_ensemble_parity_vs_m19a_A02_max_abs": e01_clean_parity,
            "scenario_26_parity_vs_m19a_A02_score_max_abs": e01_scenario_parity_max,
            "historical_comparator_not_eligible": True,
        }
    }
    # ---------------- New M22 candidates B02-B10 and D01 ----------------
    for cid in list(ELIGIBLE_STANDALONE) + [D01]:
        t_c = time.perf_counter()
        new_cols = candidate_new_block_names(cid, factory)
        cond_train = conditional["train"] if cid == B10 else None
        raw_train = assemble_candidate_raw(cid, base_train_df, blocks_train, cond_train)
        expected_cols = list(base_train_df.columns) + list(new_cols)
        if list(raw_train.columns) != expected_cols:
            raise M22FoldError(f"Candidate raw column order mismatch {cid}:{key}")
        pre = make_m22_preprocessor(cid, raw_train.columns, context.compact_blocks)
        t_fit = time.perf_counter()
        pre.fit(raw_train)
        X_train = pre.transform(raw_train).reset_index(drop=True)
        if not bool(np.isfinite(X_train.to_numpy(dtype=float)).all()):
            raise M22FoldError(f"Non-finite encoded training matrix {cid}:{key}")
        model = fit_component_b(X_train, targets_train, prefix=f"M22_{cid}_{key[0]}_{key[1]}")
        if model.diagnostics.get("objective") != "survival:cox":
            raise M22FoldError(f"Unexpected objective for {cid}")
        fit_time = float(time.perf_counter() - t_fit)
        train_pred = _predict_finite(model, X_train, f"{cid}_train")
        ecdf = TrainingReferenceECDF.fit(train_pred)
        if ecdf.reference_size != len(train_ids):
            raise M22FoldError(f"ECDF reference size mismatch {cid}:{key}")
        # Clean validation.
        raw_val_clean_c = assemble_candidate_raw(
            cid,
            context.subset_compact("clean", val_ids).reset_index(drop=True),
            blocks_val["clean"],
            conditional["val_by_scenario"]["clean"] if cid == B10 else None,
        )
        X_val_clean = pre.transform(raw_val_clean_c).reset_index(drop=True)
        if list(X_val_clean.columns) != list(X_train.columns):
            raise M22FoldError(f"Encoded column mismatch clean {cid}:{key}")
        raw_pred_clean = _predict_finite(model, X_val_clean, f"{cid}_clean")
        norm_pred_clean = np.asarray(ecdf.transform(raw_pred_clean), dtype=float)
        clean_arrays_raw[cid] = [float(v) for v in raw_pred_clean]
        clean_arrays_norm[cid] = [float(v) for v in norm_pred_clean]
        raw_clean_scores[cid] = _score(context, key, raw_pred_clean, f"{cid}_raw")
        clean_scores[cid] = _score(context, key, norm_pred_clean, f"{cid}_norm")
        eid = B_TO_E[cid]
        ens_clean = (A_norm_by_sid["clean"] + norm_pred_clean + ref["C_norm"]["clean"]) / 3.0
        clean_arrays_ensemble[eid] = [float(v) for v in ens_clean]
        clean_scores[eid] = _score(context, key, ens_clean, f"{eid}_clean")
        # Scenarios.
        for sid in ALL_SCENARIOS:
            base_val = context.subset_compact(sid, val_ids).reset_index(drop=True)
            cond_val = conditional["val_by_scenario"][sid] if cid == B10 else None
            raw_val = assemble_candidate_raw(cid, base_val, blocks_val[sid], cond_val)
            X_val = pre.transform(raw_val).reset_index(drop=True)
            if list(X_val.columns) != list(X_train.columns):
                raise M22FoldError(f"Encoded column mismatch {sid} {cid}:{key}")
            if sid == "S03_input_ablation":
                X_val = pre.ablate_acquisition_inputs(X_val).reset_index(drop=True)
            raw_pred = _predict_finite(model, X_val, f"{cid}:{sid}")
            norm_pred = np.asarray(ecdf.transform(raw_pred), dtype=float)
            scenario_scores[cid][sid] = _score(context, key, norm_pred, f"{cid}:{sid}")
            invariance_max[cid][sid] = float(np.max(np.abs(norm_pred - norm_pred_clean)))
            ens_sid = (A_norm_by_sid[sid] + norm_pred + ref["C_norm"][sid]) / 3.0
            scenario_scores[eid][sid] = _score(context, key, ens_sid, f"{eid}:{sid}")
            invariance_max[eid][sid] = float(np.max(np.abs(ens_sid - ens_clean)))
        candidate_diagnostics[cid] = {
            "definition": config["panel"]["component_b_roles"][cid],
            "new_block_feature_columns": list(new_cols),
            "raw_feature_count": int(raw_train.shape[1]),
            "encoded_feature_count": int(X_train.shape[1]),
            "preprocessor": _pre_metadata(pre),
            "model": _model_metadata(model, X_train, fit_time),
            "ecdf_reference_size": int(ecdf.reference_size),
            "roster_runtime_seconds": float(time.perf_counter() - t_c),
            "eligibility": (
                "diagnostic_only_excluded_from_research_and_deployment_routes"
                if cid == D01 else "eligible_research_candidate"
            ),
        }
    # Factory and conditional diagnostics.
    svd_stress_sids = (
        "M12C_S_TOXICITY_ABSENT", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT",
        "T03_SOC_ONLY", "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED",
        T06_SCENARIO,
    )
    svd_clean_scores = blocks_val["clean"]["svd2"].to_numpy(dtype=float)
    svd_stress_shifts = {}
    for sid in svd_stress_sids:
        sc = blocks_val[sid]["svd2"].to_numpy(dtype=float)
        diff = sc - svd_clean_scores
        svd_stress_shifts[sid] = {
            "mean_abs_component_shift": float(np.mean(np.abs(diff))),
            "max_abs_component_shift": float(np.max(np.abs(diff))),
            "mean_l2_row_shift": float(np.mean(np.linalg.norm(diff, axis=1))),
            "fraction_rows_with_any_shift_gt_1e-12": float(np.mean(np.linalg.norm(diff, axis=1) > 1e-12)),
        }
    svd_basis_list = factory.svd_basis.tolist()
    svd_diag = {
        "factory_metadata": factory.metadata(),
        "clean_validation_svd": factory.svd_query_diagnostics(table_val_clean),
        "svd_basis": svd_basis_list,
        "svd_retained_columns": list(factory.svd_retained_columns),
        "svd_stress_shifts": svd_stress_shifts,
        "stress_svd_validation": {
            sid: factory.svd_query_diagnostics(table_val_by_sid[sid])
            for sid in svd_stress_sids
        },
    }
    feature_block_diagnostics = summarize_feature_blocks(blocks_train, blocks_val["clean"])
    runtime_seconds = float(time.perf_counter() - t0)
    payload = {
        "outer_train_n": len(train_ids),
        "validation_n": len(val_ids),
        "clean_scores": {mid: float(v) for mid, v in clean_scores.items()},
        "raw_clean_standalone_scores": {cid: float(v) for cid, v in raw_clean_scores.items()},
        "scenario_scores": {
            mid: {sid: float(scenario_scores[mid][sid]) for sid in ALL_SCENARIOS}
            for mid in ALL_MODEL_IDS
        },
        "reference_clean_arrays": {
            "A_norm": [float(v) for v in A_norm_by_sid["clean"]],
            "C_norm": [float(v) for v in ref["C_norm"]["clean"]],
            "C_raw": [float(v) for v in ref["C_raw"]["clean"]],
        },
        "reference_component_a_parity": {
            "clean_max_abs_vs_m21_1": a_clean_parity,
            "scenario_reconstruction_max_abs": a_scenario_parity_max,
        },
        "clean_arrays_raw_standalone": clean_arrays_raw,
        "clean_arrays_normalized_standalone": clean_arrays_norm,
        "clean_arrays_ensemble": clean_arrays_ensemble,
        "scenario_invariance_max_abs_diff": {
            mid: {sid: float(invariance_max[mid][sid]) for sid in ALL_SCENARIOS}
            for mid in ALL_MODEL_IDS
        },
        "candidate_diagnostics": candidate_diagnostics,
        "toxicity_factory_metadata": factory.metadata(),
        "toxicity_factory_state_fingerprint": factory.state_fingerprint(),
        "feature_block_diagnostics": feature_block_diagnostics,
        "conditional_burden_diagnostics": conditional["diagnostics"],
        "conditional_outer_model_fingerprints": conditional["outer_model_fingerprints"],
        "svd_diagnostics": svd_diag,
        "conditioning_diagnostics": {
            "B01_historical_parity_passed": True,
            "B01_clean_parity_max_abs": b01_clean_parity,
            "E01_clean_parity_max_abs": e01_clean_parity,
            "E01_scenario_26_parity_max_abs": e01_scenario_parity_max,
            "reference_A_C_clean_parity_passed": True,
        },
        "inner_fold_keys": [int(f["inner_fold"]) for f in inner_folds],
        "runtime_seconds": runtime_seconds,
        "model_fingerprints": {
            cid: candidate_diagnostics[cid]["model"]["model_fingerprint"] for cid in candidate_diagnostics
        },
    }
    return store.save_fold(key, split_fp, payload)
