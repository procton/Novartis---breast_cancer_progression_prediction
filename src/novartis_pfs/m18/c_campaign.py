"""M18C distributionally robust ranking campaign fitting and reports."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m14b.k03 import build_clean_preprocessor, fit_component_a, fit_component_b, slice_by_ids
from novartis_pfs.m18.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    FEATURE_BLOCK_STRESSES,
    FROZEN_ROBUSTNESS,
    M18C_ENSEMBLE_MAP,
    M18C_IDS,
    M18C_OBJECTIVES,
    SCHEDULE_STRESSES,
)
from novartis_pfs.m18.metrics import (
    cindex_on_subset,
    paired_domain_macro_bootstrap,
    repeated_primary,
)
from novartis_pfs.m18.robust_ranking import (
    build_environment_pair_specs,
    fit_robust_ranking,
)
from novartis_pfs.m9.support import pair_complementarity_metrics
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets


class M18CError(RuntimeError):
    """M18C reference, fitting or report error."""


PRIOR_STRESSES = (
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
PARITY_TOLERANCE = 1e-7


def ensure_ab_refit(ctx: Any, key: tuple[int, int]) -> dict[str, Any]:
    """Refit accepted K03 components A/B clean state and predict all clean+stress labels."""
    seed, fold = key
    name = f"ab_refit_{seed}_{fold}"
    cached = ctx.store.load(name)
    if cached is not None:
        return cached["payload"]
    meta = ctx.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    raw_train = slice_by_ids(ctx.compact_raw_frames["clean"], train_ids, ctx.dev_ids)[ctx.compact_columns]
    pre = build_clean_preprocessor(ctx.compact_columns, feature_blocks=ctx.compact_blocks)
    pre.fit(raw_train)
    X_train = pre.transform(raw_train)
    targets = SurvivalTargets(
        event=np.asarray([ctx.targets_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([ctx.targets_lookup[p][1] for p in train_ids], dtype=float),
    )
    t0 = time.perf_counter()
    model_a = fit_component_a(X_train, targets, prefix=f"M18C_AB_{seed}_{fold}")
    model_b = fit_component_b(X_train, targets, prefix=f"M18C_AB_{seed}_{fold}")
    raw_a = np.asarray(model_a.predict(X_train), dtype=float)
    raw_b = np.asarray(model_b.predict(X_train), dtype=float)
    norm_a = TrainingReferenceECDF.fit(raw_a)
    norm_b = TrainingReferenceECDF.fit(raw_b)
    labels = ["clean"] + list(ALL_SCENARIOS)
    comp_pred: dict[str, dict[str, list[float]]] = {"component_a_aft_ecog": {}, "component_b_xgbcox_ecog": {}}
    for label in labels:
        raw_val = slice_by_ids(ctx.compact_raw_frames[label], val_ids, ctx.dev_ids)[ctx.compact_columns]
        X_val = pre.transform(raw_val)
        if label == "S03_input_ablation":
            X_val = pre.ablate_acquisition_inputs(X_val)
        comp_pred["component_a_aft_ecog"][label] = np.asarray(
            norm_a.transform(np.asarray(model_a.predict(X_val), dtype=float)), dtype=float
        ).tolist()
        comp_pred["component_b_xgbcox_ecog"][label] = np.asarray(
            norm_b.transform(np.asarray(model_b.predict(X_val), dtype=float)), dtype=float
        ).tolist()
    # Parity against accepted M7 frozen component checkpoints.
    ref_fold = ctx.reference_folds[key]
    parity: dict[str, Any] = {}
    for comp_name, m7_comp in (
        ("component_a_aft_ecog", "component_a_aft_ecog"),
        ("component_b_xgbcox_ecog", "component_b_xgbcox_ecog"),
    ):
        clean_diff = float(
            np.max(
                np.abs(
                    np.asarray(comp_pred[comp_name]["clean"], dtype=float)
                    - np.asarray(ref_fold["component_norm_clean"][m7_comp], dtype=float)
                )
            )
        )
        frozen_diffs = {
            sid: float(
                np.max(
                    np.abs(
                        np.asarray(comp_pred[comp_name][sid], dtype=float)
                        - np.asarray(ref_fold["component_frozen_norm"][sid][m7_comp], dtype=float)
                    )
                )
            )
            for sid in FROZEN_ROBUSTNESS
        }
        max_diff = max([clean_diff] + list(frozen_diffs.values()))
        parity[comp_name] = {
            "clean_max_abs_diff_vs_accepted_m7": clean_diff,
            "frozen_max_abs_diff_vs_accepted_m7": float(max(frozen_diffs.values())),
            "frozen_detailed_max_abs_diff": frozen_diffs,
            "tolerance": PARITY_TOLERANCE,
            "passed": bool(max_diff <= PARITY_TOLERANCE),
        }
    if not all(v["passed"] for v in parity.values()):
        raise M18CError(f"Accepted A/B refit parity failed for fold {key}: {parity}")
    payload = {
        "repeat_seed": int(seed),
        "outer_fold": int(fold),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "val_ids": val_ids,
        "component_predictions": comp_pred,
        "parity_vs_accepted_m7_components": parity,
        "fit_seconds": float(time.perf_counter() - t0),
    }
    ctx.store.save(name, payload)
    return payload


def ensure_c_fold(ctx: Any, key: tuple[int, int]) -> dict[str, Any]:
    """Fit uniform/balanced/worst-env robust ranking on outer-training transfer features."""
    seed, fold = key
    name = f"c_fold_{seed}_{fold}"
    cached = ctx.store.load(name)
    if cached is not None:
        return cached["payload"]
    meta = ctx.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    raw_train = slice_by_ids(ctx.transfer_raw_frames["clean"], train_ids, ctx.dev_ids)[ctx.transfer_columns]
    pre = build_clean_preprocessor(ctx.transfer_columns, feature_blocks=ctx.transfer_blocks)
    pre.fit(raw_train)
    X_train = pre.transform(raw_train)
    event_train = np.asarray([ctx.targets_lookup[p][0] for p in train_ids], dtype=int)
    time_train = np.asarray([ctx.targets_lookup[p][1] for p in train_ids], dtype=float)
    env_specs, env_meta = build_environment_pair_specs(
        domain_names=list(ctx.domain_masks.keys()),
        domain_masks=ctx.domain_masks,
        train_ids=train_ids,
        dev_ids=ctx.dev_ids,
        event=event_train,
        time=time_train,
        eligibility=ctx.config["m18c"]["environment_eligibility_rule_on_outer_training"],
    )
    if not env_specs:
        raise M18CError(f"No eligible M18C environments at fold {key}: {env_meta}")
    labels = ["clean"] + list(ALL_SCENARIOS)
    encoded_val: dict[str, pd.DataFrame] = {}
    for label in labels:
        raw_val = slice_by_ids(ctx.transfer_raw_frames[label], val_ids, ctx.dev_ids)[ctx.transfer_columns]
        X_val = pre.transform(raw_val)
        if label == "S03_input_ablation":
            X_val = pre.ablate_acquisition_inputs(X_val)
        encoded_val[label] = X_val
    objectives: dict[str, Any] = {}
    ref_fold = ctx.reference_folds[key]
    for kind in ("uniform", "balanced", "worst_env"):
        t0 = time.perf_counter()
        model = fit_robust_ranking(
            X_train,
            event_train,
            time_train,
            environments=env_specs,
            kind=kind,
            l2=float(ctx.config["m18c"]["model_contracts"]["ranking_l2"]),
            tau=float(ctx.config["m18c"]["objectives"]["tau"]),
            max_iter=int(ctx.config["m18c"]["model_contracts"]["optimizer"]["maxiter"]),
            config_id=f"M18C_{kind}_{seed}_{fold}",
        )
        raw_train = np.asarray(model.predict(X_train), dtype=float)
        normalizer = TrainingReferenceECDF.fit(raw_train)
        normalized: dict[str, list[float]] = {}
        for label in labels:
            arr = np.asarray(normalizer.transform(model.predict(encoded_val[label])), dtype=float)
            if len(arr) != len(val_ids) or not np.isfinite(arr).all():
                raise M18CError(f"Invalid normalized prediction {kind}:{label}:{key}")
            normalized[label] = arr.tolist()
        entry = {
            "objective_kind": kind,
            "normalized_predictions": normalized,
            "diagnostics": dict(model.diagnostics),
            "fit_and_predict_seconds": float(time.perf_counter() - t0),
            "normalization_metadata": normalizer.metadata(),
            "training_reference_raw_mean": float(np.mean(raw_train)),
            "training_reference_raw_sd": float(np.std(raw_train, ddof=1)) if len(raw_train) > 1 else 0.0,
            "file_note": "normalized predictions are private checkpoint payloads under ignored artifacts/m18; never committed",
        }
        objectives[kind] = entry
        if kind == "uniform":
            clean_diff = float(
                np.max(
                    np.abs(
                        np.asarray(normalized["clean"], dtype=float)
                        - np.asarray(ref_fold["component_norm_clean"]["component_c_rank_transfer"], dtype=float)
                    )
                )
            )
            frozen_diff = {
                sid: float(
                    np.max(
                        np.abs(
                            np.asarray(normalized[sid], dtype=float)
                            - np.asarray(ref_fold["component_frozen_norm"][sid]["component_c_rank_transfer"], dtype=float)
                        )
                    )
                )
                for sid in FROZEN_ROBUSTNESS
            }
            max_diff = max([clean_diff] + list(frozen_diff.values()))
            entry["parity_vs_accepted_m7_component_c"] = {
                "clean_max_abs_diff": clean_diff,
                "frozen_max_abs_diff": float(max(frozen_diff.values())),
                "frozen_detailed_max_abs_diff": frozen_diff,
                "tolerance": PARITY_TOLERANCE,
                "passed": bool(max_diff <= PARITY_TOLERANCE),
            }
            if not entry["parity_vs_accepted_m7_component_c"]["passed"]:
                raise M18CError(f"Uniform component C parity failed at fold {key}: {entry['parity_vs_accepted_m7_component_c']}")
    payload = {
        "repeat_seed": int(seed),
        "outer_fold": int(fold),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "val_ids": val_ids,
        "train_count": len(train_ids),
        "environment_metadata": env_meta,
        "objectives": objectives,
        "preprocessing_summary": {
            "policy": "clinical_value_focused",
            "raw_feature_count": len(ctx.transfer_columns),
            "encoded_feature_count": int(X_train.shape[1]),
            "fit_on_outer_training_only": True,
        },
    }
    ctx.store.save(name, payload)
    return payload


def _reference_scenarios_for_fold(
    ctx: Any, key: tuple[int, int], ab_payload: Mapping[str, Any], c_payload: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    ref_fold = ctx.reference_folds[key]
    reference = {
        label: np.asarray(ref_fold["scenario_predictions"][label], dtype=float).copy()
        for label in ["clean"] + list(FROZEN_ROBUSTNESS) + list(SCHEDULE_STRESSES)
    }
    a_clean = np.asarray(ab_payload["component_predictions"]["component_a_aft_ecog"]["clean"], dtype=float)
    b_clean = np.asarray(ab_payload["component_predictions"]["component_b_xgbcox_ecog"]["clean"], dtype=float)
    uniform_c = c_payload["objectives"]["uniform"]["normalized_predictions"]
    for sid in FEATURE_BLOCK_STRESSES:
        if sid in PRIOR_STRESSES:
            c_val = np.asarray(uniform_c[sid], dtype=float)
            reference[sid] = ((a_clean + b_clean + c_val) / 3.0).astype(float)
        else:
            reference[sid] = np.asarray(ref_fold["clean"], dtype=float).copy()
    return reference


def _candidate_scenarios_for_fold(
    key: tuple[int, int],
    ab_payload: Mapping[str, Any],
    c_payload: Mapping[str, Any],
) -> dict[str, dict[str, np.ndarray]]:
    labels = ["clean"] + list(ALL_SCENARIOS)
    a = ab_payload["component_predictions"]["component_a_aft_ecog"]
    b = ab_payload["component_predictions"]["component_b_xgbcox_ecog"]
    out: dict[str, dict[str, np.ndarray]] = {}
    standalone_map = {
        "CTRL_UNIFORM_RANK_TRANSFER": "uniform",
        "M18_BALANCED_RANK_TRANSFER": "balanced",
        "M18_WORST_ENV_RANK_TRANSFER": "worst_env",
    }
    for cid, kind in standalone_map.items():
        norm = c_payload["objectives"][kind]["normalized_predictions"]
        out[cid] = {label: np.asarray(norm[label], dtype=float) for label in labels}
    for ens_id, component_id in M18C_ENSEMBLE_MAP.items():
        kind = standalone_map[component_id]
        norm = c_payload["objectives"][kind]["normalized_predictions"]
        out[ens_id] = {
            label: (
                (
                    np.asarray(a[label], dtype=float)
                    + np.asarray(b[label], dtype=float)
                    + np.asarray(norm[label], dtype=float)
                )
                / 3.0
            ).astype(float)
            for label in labels
        }
    return out


def collect_c_predictions(ctx: Any, keys: Sequence[tuple[int, int]]) -> dict[str, Any]:
    by_key: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    diagnostics: dict[str, Any] = {}
    for key in keys:
        ab = ensure_ab_refit(ctx, key)
        ck = ensure_c_fold(ctx, key)
        reference = _reference_scenarios_for_fold(ctx, key, ab, ck)
        candidate_map = _candidate_scenarios_for_fold(key, ab, ck)
        candidate_map["REF_K03"] = reference
        for cid in M18C_IDS:
            if cid not in candidate_map:
                raise M18CError(f"Missing C candidate predictions: {cid}")
        by_key[key] = candidate_map
        diagnostics[f"{int(key[0])}:{int(key[1])}"] = {
            "val_ids": list(ctx.fold_index[key]["val_ids"]),
            "environment_metadata": ck["environment_metadata"],
            "ab_parity": ab["parity_vs_accepted_m7_components"],
            "objectives": {
                kind: {
                    "diagnostics": ck["objectives"][kind]["diagnostics"],
                    "parity_vs_accepted_m7_component_c": ck["objectives"][kind].get("parity_vs_accepted_m7_component_c"),
                }
                for kind in ("uniform", "balanced", "worst_env")
            },
        }
    return {"by_key": by_key, "diagnostics": diagnostics}


def _score_primary_by_fold(
    ctx: Any,
    keys: Sequence[tuple[int, int]],
    model_preds: Mapping[tuple[int, int], np.ndarray],
) -> dict[str, Any]:
    rows = []
    for key in keys:
        meta = ctx.fold_index[key]
        val_ids = list(meta["val_ids"])
        arr = np.asarray(model_preds[key], dtype=float)
        sc = cindex_on_subset(val_ids, ctx.targets_lookup, arr)
        rows.append((int(key[0]), int(key[1]), float(sc["c_index"]), sc))
    primary, rep_means = repeated_primary([((r[0], r[1]), r[2]) for r in rows])
    by_rep: dict[int, list[float]] = {}
    for seed, _fold, val, _sc in rows:
        by_rep.setdefault(seed, []).append(val)
    fold_vals = np.asarray([r[2] for r in rows], dtype=float)
    return {
        "primary_mean_outer_fold_c_index": float(primary),
        "repeat_means": {str(k): float(v) for k, v in sorted(rep_means.items())},
        "fold_scores": [
            {
                "repeat_seed": r[0],
                "outer_fold": r[1],
                "c_index": r[2],
                "n_patients": r[3]["n_patients"],
                "events": r[3]["events"],
                "censored": r[3]["censored"],
                "comparable_pairs": r[3]["comparable_pairs"],
            }
            for r in rows
        ],
        "fold_sd_ddof1": float(np.std(fold_vals, ddof=1)) if len(fold_vals) > 1 else 0.0,
        "fold_min": float(np.min(fold_vals)),
        "fold_max": float(np.max(fold_vals)),
        "fold_range": float(np.max(fold_vals) - np.min(fold_vals)),
    }


def _score_subset(
    ctx: Any,
    key: tuple[int, int],
    subset_ids: Sequence[str],
    preds: np.ndarray,
    val_ids: Sequence[str],
) -> dict[str, Any]:
    pos = {p: i for i, p in enumerate(val_ids)}
    idx = [pos[p] for p in subset_ids]
    return cindex_on_subset(subset_ids, ctx.targets_lookup, np.asarray(preds, dtype=float)[idx])


def build_c_reports(
    ctx: Any,
    keys: Sequence[tuple[int, int]],
    collected: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
) -> dict[str, Any]:
    by_key = collected["by_key"]
    diag = collected["diagnostics"]
    labels_all = ["clean"] + list(ALL_SCENARIOS)
    # Clean and scenario primary per candidate.
    score_cache: dict[tuple[tuple[int, int], str, str], dict[str, Any]] = {}

    def get_score(key: tuple[int, int], cid: str, label: str) -> dict[str, Any]:
        k = (key, cid, label)
        if k not in score_cache:
            meta = ctx.fold_index[key]
            score_cache[k] = cindex_on_subset(
                list(meta["val_ids"]), ctx.targets_lookup, by_key[key][cid][label]
            )
        return score_cache[k]

    primary: dict[str, Any] = {}
    for cid in M18C_IDS:
        clean_rows = [(key, get_score(key, cid, "clean")["c_index"]) for key in keys]
        clean_primary, clean_rep = repeated_primary([(k[0], v) for k, v in clean_rows])
        scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {label: [] for label in labels_all[1:]}
        for key in keys:
            for label in labels_all[1:]:
                scen_rows[label].append((key, get_score(key, cid, label)["c_index"]))
        scen_primary = {label: repeated_primary([(k[0], v) for k, v in rows])[0] for label, rows in scen_rows.items()}
        clean_vals = np.asarray([v for _, v in clean_rows], dtype=float)
        primary[cid] = {
            "clean_primary_c_index": float(clean_primary),
            "clean_repeat_means": {str(k): float(v) for k, v in sorted(clean_rep.items())},
            "clean_fold_scores": {
                f"{k[0]}:{k[1]}": float(v) for (k, v) in clean_rows
            },
            "clean_fold_sd_ddof1": float(np.std(clean_vals, ddof=1)) if len(clean_vals) > 1 else 0.0,
            "clean_fold_min": float(np.min(clean_vals)),
            "clean_fold_max": float(np.max(clean_vals)),
            "scenario_primaries": {k: float(v) for k, v in scen_primary.items()},
            "scenario_fold_scores": {
                label: {f"{k[0]}:{k[1]}": float(v) for k, v in rows}
                for label, rows in scen_rows.items()
            },
        }

    ref = primary["REF_K03"]
    # Domain-level macro/worst for clean predictions.
    env_names = list(ctx.domain_masks.keys())
    domain_results: dict[str, Any] = {}
    for cid in M18C_IDS:
        domain_primaries = {}
        domain_repeat = {}
        domain_fold = {}
        for env in env_names:
            env_rows: list[tuple[int, float]] = []
            by_rep: dict[int, list[float]] = {}
            folds_detail = {}
            for key in keys:
                meta = ctx.fold_index[key]
                val_ids = list(meta["val_ids"])
                id_to_dev = {p: i for i, p in enumerate(ctx.dev_ids)}
                subset = [p for p in val_ids if ctx.domain_masks[env][id_to_dev[p]]]
                if len(subset) == 0:
                    continue
                sc = _score_subset(ctx, key, subset, by_key[key][cid]["clean"], val_ids)
                if sc["comparable_pairs"] > 0:
                    env_rows.append((int(key[0]), float(sc["c_index"])))
                    by_rep.setdefault(int(key[0]), []).append(float(sc["c_index"]))
                    folds_detail[f"{key[0]}:{key[1]}"] = {
                        "c_index": sc["c_index"],
                        "n_patients": sc["n_patients"],
                        "events": sc["events"],
                        "censored": sc["censored"],
                        "comparable_pairs": sc["comparable_pairs"],
                    }
            prim, rep_means = repeated_primary(env_rows)
            domain_primaries[env] = float(prim)
            domain_repeat[env] = {str(k): float(v) for k, v in sorted(rep_means.items())}
            domain_fold[env] = folds_detail
        macro = float(np.mean(list(domain_primaries.values())))
        worst_env = min(domain_primaries, key=lambda d: (domain_primaries[d], d))
        domain_results[cid] = {
            "environment_primaries": domain_primaries,
            "environment_repeat_means": domain_repeat,
            "environment_fold_scores": domain_fold,
            "macro_average_environment_c_index": macro,
            "worst_environment": worst_env,
            "worst_environment_c_index": float(domain_primaries[worst_env]),
            "environment_count": len(domain_primaries),
        }

    ref_macro = domain_results["REF_K03"]["macro_average_environment_c_index"]
    ref_domains = domain_results["REF_K03"]["environment_primaries"]

    # Environment learning diagnostics from training objective results.
    env_learning_folds: list[dict[str, Any]] = []
    for key in keys:
        d = diag[f"{key[0]}:{key[1]}"]
        entry = {
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "G": int(d["environment_metadata"]["G"]),
            "excluded_environments": d["environment_metadata"]["excluded_environments"],
            "objective_environment_losses": {},
            "uniform_parity_vs_accepted_m7_component_c": d["objectives"]["uniform"]["parity_vs_accepted_m7_component_c"],
            "ab_parity": d["ab_parity"],
        }
        for kind in ("uniform", "balanced", "worst_env"):
            od = d["objectives"][kind]["diagnostics"]
            entry["objective_environment_losses"][kind] = {
                "objective_value": od["objective_value"],
                "global_loss": od["global_loss"],
                "environment_aggregate_loss": od["environment_aggregate_loss"],
                "raw_mean_environment_loss": od["raw_mean_environment_loss"],
                "regularization": od["regularization"],
                "environment_count_G": od["environment_count_G"],
                "n_global_comparable_pairs": od["n_global_comparable_pairs"],
                "iterations": od.get("iterations"),
                "optimizer_success": od.get("optimizer_success"),
                "gradient_inf_norm": od.get("gradient_inf_norm"),
                "environment_losses": od["environment_losses"],
            }
        env_learning_folds.append(entry)
    # Aggregate environment loss and pair counts across folds per objective.
    env_summary: dict[str, Any] = {}
    for kind in ("uniform", "balanced", "worst_env"):
        per_env: dict[str, dict[str, list[float]]] = {}
        for f in env_learning_folds:
            for e in f["objective_environment_losses"][kind]["environment_losses"]:
                per_env.setdefault(e["environment_id"], {"loss": [], "pairs": [], "weight": []})
                per_env[e["environment_id"]]["loss"].append(float(e["loss"]))
                per_env[e["environment_id"]]["pairs"].append(int(e["comparable_pairs"]))
                if e["robust_weight"] is not None:
                    per_env[e["environment_id"]]["weight"].append(float(e["robust_weight"]))
        env_summary[kind] = {
            "environment_count_min": min(f["objective_environment_losses"][kind]["environment_count_G"] for f in env_learning_folds),
            "environment_count_max": max(f["objective_environment_losses"][kind]["environment_count_G"] for f in env_learning_folds),
            "per_environment": {
                env: {
                    "mean_training_loss_across_folds": float(np.mean(v["loss"])),
                    "min_training_loss_across_folds": float(np.min(v["loss"])),
                    "mean_comparable_pairs": float(np.mean(v["pairs"])),
                    "min_comparable_pairs": int(np.min(v["pairs"])),
                    "mean_robust_weight": float(np.mean(v["weight"])) if v["weight"] else None,
                }
                for env, v in sorted(per_env.items())
            },
        }

    # Scenario deltas vs K03 and route assessments.
    reg_cfg = ctx.config["m18c"]["qualification_rules"]
    scenarios_report: dict[str, Any] = {}
    candidate_assessments: dict[str, Any] = {}
    for cid in M18C_IDS:
        scen_prim = primary[cid]["scenario_primaries"]
        deltas = {label: float(scen_prim[label] - ref["scenario_primaries"][label]) for label in labels_all[1:]}
        frozen_deltas = [deltas[s] for s in FROZEN_ROBUSTNESS]
        sched_deltas = [deltas[s] for s in SCHEDULE_STRESSES]
        all_rob_deltas = [deltas[s] for s in ALL_ROBUSTNESS_SCENARIOS]
        worst_frozen_s = min(FROZEN_ROBUSTNESS, key=lambda s: (deltas[s], s))
        worst_sched_s = min(SCHEDULE_STRESSES, key=lambda s: (deltas[s], s))
        worst_all_rob_s = min(ALL_ROBUSTNESS_SCENARIOS, key=lambda s: (deltas[s], s))
        clean_delta = float(primary[cid]["clean_primary_c_index"] - ref["clean_primary_c_index"])
        macro_delta = float(
            domain_results[cid]["macro_average_environment_c_index"] - ref_macro
        )
        domain_deltas = {
            env: float(domain_results[cid]["environment_primaries"][env] - ref_domains[env])
            for env in env_names
        }
        worst_domain_delta = float(min(domain_deltas.values()))
        worst_domain = min(domain_deltas, key=lambda d: (domain_deltas[d], d))
        # repeat macro deltas
        repeat_macro = {}
        for rep_seed in ctx.config["validation"]["repeat_seeds"]:
            vals = []
            for env in env_names:
                c_rep = domain_results[cid]["environment_repeat_means"][env].get(str(rep_seed))
                r_rep = domain_results["REF_K03"]["environment_repeat_means"][env].get(str(rep_seed))
                if c_rep is not None and r_rep is not None:
                    vals.append(float(c_rep - r_rep))
            repeat_macro[str(rep_seed)] = float(np.mean(vals)) if vals else None
        repeated_macro_pos = sum(1 for v in repeat_macro.values() if v is not None and v > 0.0)
        loo_vals = [
            float(np.mean([domain_deltas[e] for e in env_names if e != omit]))
            for omit in env_names
        ]
        loo_min = float(min(loo_vals)) if loo_vals else None

        route_a_cfg = reg_cfg["route_A_general_discrimination"]
        route_a_guard = route_a_cfg["accepted_robustness_guardrails"]
        route_a_checks = {
            "clean_delta_min": clean_delta >= float(route_a_cfg["clean_delta_min"]),
            "worst_all_robustness_delta_min": float(min(all_rob_deltas)) >= float(route_a_guard["worst_all_robustness_delta_min"]),
            "mean_all_robustness_delta_min": float(np.mean(all_rob_deltas)) >= float(route_a_guard["mean_all_robustness_delta_min"]),
            "worst_schedule_delta_min": float(min(sched_deltas)) >= float(route_a_guard["worst_schedule_delta_min"]),
            "mean_schedule_delta_min": float(np.mean(sched_deltas)) >= float(route_a_guard["mean_schedule_delta_min"]),
        }
        route_b_cfg = reg_cfg["route_B_population_shift_robustness"]
        route_b_checks = {
            "macro_domain_delta_min": macro_delta >= float(route_b_cfg["macro_domain_delta_min"]),
            "worst_domain_delta_min": worst_domain_delta >= float(route_b_cfg["worst_domain_delta_min"]),
            "clean_delta_min": clean_delta >= float(route_b_cfg["clean_delta_min"]),
            "mean_frozen_delta_min": float(np.mean(frozen_deltas)) >= float(route_b_cfg["mean_frozen_delta_min"]),
            "mean_schedule_delta_min": float(np.mean(sched_deltas)) >= float(route_b_cfg["mean_schedule_delta_min"]),
            "not_concentrated": bool(repeated_macro_pos >= 2 and loo_min is not None and loo_min >= 0.002),
        }
        route_a = bool(all(route_a_checks.values()))
        route_b = bool(all(route_b_checks.values()))
        scenarios_report[cid] = {
            "scenario_primaries": {k: float(v) for k, v in scen_prim.items()},
            "scenario_deltas_vs_k03": {k: float(v) for k, v in deltas.items()},
            "category_deltas_vs_k03": {
                "frozen_13_worst_scenario": worst_frozen_s,
                "frozen_13_worst_delta": float(deltas[worst_frozen_s]),
                "frozen_13_mean_delta": float(np.mean(frozen_deltas)),
                "schedule_7_worst_scenario": worst_sched_s,
                "schedule_7_worst_delta": float(deltas[worst_sched_s]),
                "schedule_7_mean_delta": float(np.mean(sched_deltas)),
                "feature_block_6_mean_delta": float(np.mean([deltas[s] for s in FEATURE_BLOCK_STRESSES])),
                "all_19_robustness_worst_scenario": worst_all_rob_s,
                "all_19_robustness_worst_delta": float(deltas[worst_all_rob_s]),
                "all_19_robustness_mean_delta": float(np.mean(all_rob_deltas)),
            },
        }
        candidate_assessments[cid] = {
            "role": "reference" if cid == "REF_K03" else ("matched_control" if cid == "CTRL_UNIFORM_RANK_TRANSFER" else "candidate"),
            "clean_primary_c_index": float(primary[cid]["clean_primary_c_index"]),
            "clean_delta_vs_k03": clean_delta,
            "macro_average_environment_c_index": float(domain_results[cid]["macro_average_environment_c_index"]),
            "macro_domain_delta_vs_k03": macro_delta,
            "worst_environment": domain_results[cid]["worst_environment"],
            "worst_environment_c_index": float(domain_results[cid]["worst_environment_c_index"]),
            "worst_domain_delta_vs_k03": worst_domain_delta,
            "worst_domain_for_delta": worst_domain,
            "domain_deltas_vs_k03": domain_deltas,
            "repeat_macro_deltas_vs_k03": repeat_macro,
            "leave_one_domain_out_macro_delta_min": loo_min,
            "clean_fold_stability": {
                "fold_sd_ddof1": primary[cid]["clean_fold_sd_ddof1"],
                "fold_min": primary[cid]["clean_fold_min"],
                "fold_max": primary[cid]["clean_fold_max"],
            },
            "route_A_general_discrimination": {"checks": route_a_checks, "passed": route_a},
            "route_B_population_shift_robustness": {"checks": route_b_checks, "passed": route_b},
            "qualified_any_route": bool(route_a or route_b),
        }
        if cid != "REF_K03" and cid != "CTRL_UNIFORM_RANK_TRANSFER":
            candidate_assessments[cid]["notes"] = (
                "Route assessments are research qualification criteria only, not deployment promotion; "
                "bootstrap uncertainty is reported separately."
            )

    # Paired bootstrap (clean primary) and macro-domain bootstrap.
    fold_specs = []
    for key in keys:
        meta = ctx.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {cid: by_key[key][cid]["clean"].tolist() for cid in M18C_IDS}
        fold_specs.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": int(meta["repeat_seed"]),
                "outer_fold": int(meta["outer_fold"]),
                "validation_ids": val_ids,
                "event": np.asarray([ctx.targets_lookup[p][0] for p in val_ids], dtype=int),
                "time": np.asarray([ctx.targets_lookup[p][1] for p in val_ids], dtype=float),
                "predictions_by_model": preds_by_model,
            }
        )
    observed = {cid: float(primary[cid]["clean_primary_c_index"]) for cid in M18C_IDS}
    comparison_pairs = [
        ("CTRL_UNIFORM_RANK_TRANSFER", "REF_K03"),
        ("M18_BALANCED_RANK_TRANSFER", "CTRL_UNIFORM_RANK_TRANSFER"),
        ("M18_WORST_ENV_RANK_TRANSFER", "CTRL_UNIFORM_RANK_TRANSFER"),
        ("M18_K03_BALANCED_COMPONENT_C", "REF_K03"),
        ("M18_K03_WORST_ENV_COMPONENT_C", "REF_K03"),
        ("M18_BALANCED_RANK_TRANSFER", "REF_K03"),
        ("M18_WORST_ENV_RANK_TRANSFER", "REF_K03"),
        ("M18_K03_BALANCED_COMPONENT_C", "M18_BALANCED_RANK_TRANSFER"),
        ("M18_K03_WORST_ENV_COMPONENT_C", "M18_WORST_ENV_RANK_TRANSFER"),
    ]
    boot_clean = paired_patient_bootstrap(
        development_ids=ctx.dev_ids,
        event=np.asarray([ctx.targets_lookup[p][0] for p in ctx.dev_ids], dtype=int),
        time=np.asarray([ctx.targets_lookup[p][1] for p in ctx.dev_ids], dtype=float),
        strata=[ctx.strata_by_id[p] for p in ctx.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed,
        comparisons=[{"candidate": c, "champion": p} for c, p in comparison_pairs],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    # Domain macro bootstrap records.
    domain_bootstrap_records = []
    for key in keys:
        meta = ctx.fold_index[key]
        val_ids = list(meta["val_ids"])
        ev_map = {p: ctx.targets_lookup[p][0] for p in val_ids}
        tm_map = {p: ctx.targets_lookup[p][1] for p in val_ids}
        id_to_dev = {p: i for i, p in enumerate(ctx.dev_ids)}
        for env in env_names:
            subset = [p for p in val_ids if ctx.domain_masks[env][id_to_dev[p]]]
            if not subset:
                continue
            pos = {p: i for i, p in enumerate(val_ids)}
            idx = [pos[p] for p in subset]
            domain_bootstrap_records.append(
                {
                    "domain": env,
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "patient_ids": subset,
                    "events": [int(ev_map[p]) for p in subset],
                    "times": [float(tm_map[p]) for p in subset],
                    "predictions": {
                        cid: np.asarray(by_key[key][cid]["clean"], dtype=float)[idx].tolist()
                        for cid in M18C_IDS
                    },
                }
            )
    domain_boot_comparisons = [
        ("M18_BALANCED_RANK_TRANSFER", "CTRL_UNIFORM_RANK_TRANSFER"),
        ("M18_WORST_ENV_RANK_TRANSFER", "CTRL_UNIFORM_RANK_TRANSFER"),
        ("M18_K03_BALANCED_COMPONENT_C", "REF_K03"),
        ("M18_K03_WORST_ENV_COMPONENT_C", "REF_K03"),
        ("M18_BALANCED_RANK_TRANSFER", "REF_K03"),
        ("M18_WORST_ENV_RANK_TRANSFER", "REF_K03"),
    ]
    boot_domain = paired_domain_macro_bootstrap(
        development_ids=ctx.dev_ids,
        strata_by_id=ctx.strata_by_id,
        records=domain_bootstrap_records,
        model_ids=list(M18C_IDS),
        comparisons=domain_boot_comparisons,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    paired_report = {
        "schema_version": "m18-paired-comparisons-v1",
        "milestone": "M18C",
        "config_sha256": ctx.config_sha,
        "clean_primary_bootstrap": {
            "bootstrap_protocol": {
                "method": boot_clean["method"],
                "resampling_unit": boot_clean["resampling_unit"],
                "stratification": boot_clean["stratification"],
                "bootstrap_replicates": int(boot_clean["bootstrap_replicates"]),
                "valid_replicates": int(boot_clean["valid_replicates"]),
                "skipped_degenerate_replicates": int(boot_clean["skipped_degenerate_replicates"]),
                "seed": int(boot_clean["seed"]),
                "frequencies_not_posterior_probabilities": True,
            },
            "models": boot_clean["models"],
            "comparisons": boot_clean["comparisons"],
            "limitations": boot_clean["limitations"],
        },
        "macro_domain_bootstrap": boot_domain,
    }

    # Complementarity versus K03.
    comp_by_candidate: dict[str, Any] = {}
    for cid in M18C_IDS:
        if cid == "REF_K03":
            continue
        fold_details = []
        recovered = lost = total_pairs = disagreement = 0.0
        cand_conc_num = ref_conc_num = 0.0
        dis_pairs_for_conc = 0
        for key in keys:
            meta = ctx.fold_index[key]
            val_ids = list(meta["val_ids"])
            ev = np.asarray([ctx.targets_lookup[p][0] for p in val_ids], dtype=int)
            tm = np.asarray([ctx.targets_lookup[p][1] for p in val_ids], dtype=float)
            cand = by_key[key][cid]["clean"]
            ref_pred = by_key[key]["REF_K03"]["clean"]
            pm = pair_complementarity_metrics(candidate=cand, reference=ref_pred, event=ev, time=tm)
            fold_details.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    **pm,
                }
            )
            total_pairs += pm["total_comparable_pairs"]
            recovered += pm["concordant_pairs_recovered_equivalent"]
            lost += pm["concordant_pairs_lost_equivalent"]
            disagreement += pm["pair_ranking_disagreement_count"]
            if pm["candidate_concordance_on_ranking_disagreement_pairs"] is not None:
                dis_count = pm["pair_ranking_disagreement_count"]
                cand_conc_num += pm["candidate_concordance_on_ranking_disagreement_pairs"] * dis_count
                ref_conc_num += pm["reference_concordance_on_ranking_disagreement_pairs"] * dis_count
                dis_pairs_for_conc += dis_count
        comp_by_candidate[cid] = {
            "representation": "equal weight ensemble" if cid.endswith("COMPONENT_C") else "standalone component C",
            "fold_count": len(fold_details),
            "total_comparable_pairs": int(total_pairs),
            "total_disagreement_pairs": int(disagreement),
            "pair_ranking_disagreement_fraction": float(disagreement / total_pairs) if total_pairs else None,
            "concordant_pairs_recovered_equivalent_total": float(recovered),
            "concordant_pairs_lost_equivalent_total": float(lost),
            "net_concordance_change_equivalent_pairs_total": float(recovered - lost),
            "candidate_concordance_on_ranking_disagreement_pairs": float(cand_conc_num / dis_pairs_for_conc) if dis_pairs_for_conc else None,
            "reference_concordance_on_ranking_disagreement_pairs": float(ref_conc_num / dis_pairs_for_conc) if dis_pairs_for_conc else None,
            "fold_details": fold_details,
        }
    complementarity_report = {
        "schema_version": "m18-complementarity-v1",
        "milestone": "M18C",
        "primary_reference": "REF_K03",
        "config_sha256": ctx.config_sha,
        "by_candidate": comp_by_candidate,
        "notes": [
            "Complementarity is descriptive fold-level pair-disagreement evidence, not a promotion criterion by itself.",
            "K03 component C and M18 candidates use the same F_SHARED_TRANSFER_V2 representation; differences arise only from objective/ensemble composition.",
        ],
    }

    # Environment learning results report.
    env_learning = {
        "schema_version": "m18-environment-learning-results-v1",
        "milestone": "M18C",
        "config_sha256": ctx.config_sha,
        "objective_verification_reference": "reports/m18_robust_objective_verification.json",
        "objective_verification_all_checks_passed": bool(objective_verification["all_checks_passed"]),
        "objective_definitions": ctx.config["m18c"]["objectives"],
        "panel": list(M18C_IDS),
        "clean_primary": {cid: primary[cid] for cid in M18C_IDS},
        "environment_results": domain_results,
        "environment_training_diagnostics": {
            "per_fold": env_learning_folds,
            "summary_by_objective": env_summary,
        },
        "candidate_assessments": candidate_assessments,
        "reference_reconstruction": ctx.reference_metrics,
        "routes": {
            "route_A": ctx.config["m18c"]["qualification_rules"]["route_A_general_discrimination"],
            "route_B": ctx.config["m18c"]["qualification_rules"]["route_B_population_shift_robustness"],
            "note": "Routes are separate research qualification routes; no automatic deployment promotion.",
        },
    }
    robustness = {
        "schema_version": "m18-robustness-results-v1",
        "milestone": "M18C",
        "config_sha256": ctx.config_sha,
        "frozen_robustness_scenarios": list(FROZEN_ROBUSTNESS),
        "schedule_stress_scenarios": list(SCHEDULE_STRESSES),
        "m12c_feature_block_scenarios": list(FEATURE_BLOCK_STRESSES),
        "all_robustness_scenarios": list(ALL_ROBUSTNESS_SCENARIOS),
        "scenario_results_by_candidate": scenarios_report,
        "candidate_assessments": candidate_assessments,
        "evaluation_note": "All validation-stress predictions reuse clean-fitted preprocessing and models; outcomes unchanged; no stress refit. Stress results are registry proxy diagnostics.",
    }
    return {
        "environment_learning_results": env_learning,
        "robustness_results": robustness,
        "paired_comparisons": paired_report,
        "complementarity": complementarity_report,
    }
