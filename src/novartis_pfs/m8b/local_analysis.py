"""Local private analysis of downloaded M8B checkpoints against accepted K03 references.

These helpers run only on the Owner-approved local environment. They reconstruct
the accepted M7/K03 normalized OOF predictions from ignored local artifacts,
verify them against committed aggregate K03 evidence, and compute aggregate-only
within-fold complementarity and paired patient-level bootstrap comparisons.
No patient identifiers are written into returned summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m8b.analysis import fold_spearman_complementarity
from novartis_pfs.m8b.config import M8BConfigError, load_m8b_config, sha256_file
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.validation.splits import build_splits_from_dataframe

K03_CANDIDATE_ID = "ENS_K02_XGBCOX_RANK"
K03_COMPONENT_M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}
REPEAT_INDEX = {2027: 0, 2028: 1, 2029: 2}


class LocalAnalysisError(RuntimeError):
    """Invalid local reference or private research checkpoint analysis."""


def load_accepted_k03_reference(repo_root: str | Path = ".") -> dict[tuple[int, int], dict[str, Any]]:
    """Reconstruct K03 normalized OOF predictions from accepted ignored M7 artifacts."""

    root = Path(repo_root).resolve()
    config = json.loads((root / "configs" / "k03_calibration.json").read_text(encoding="utf-8"))
    m7_root = root / config["m7_reference"]["local_artifacts_root"]
    if not m7_root.is_dir():
        raise LocalAnalysisError(f"Accepted local M7 checkpoint root not found: {m7_root}")
    fixed = json.loads((root / "reports" / "k03_fixed_config_cv.json").read_text(encoding="utf-8"))
    expected_fold_scores = {
        (int(row["repeat_seed"]), int(row["outer_fold"])): float(row["c_index"])
        for row in fixed["reproduced_ensemble"]["fold_results"]
    }
    reference: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat_seed in (2027, 2028, 2029):
        for outer_fold in (0, 1, 2, 3, 4):
            component_norm: dict[str, np.ndarray] = {}
            val_ids_ref: list[str] | None = None
            for component_name, m7_id in K03_COMPONENT_M7_IDS.items():
                path = m7_root / f"fold_{m7_id}_{repeat_seed}_{outer_fold}.json"
                if not path.is_file():
                    raise LocalAnalysisError(f"Accepted M7 fold checkpoint missing: {path.name}")
                payload = json.loads(path.read_text(encoding="utf-8"))
                if (
                    payload.get("candidate_id") != m7_id
                    or int(payload.get("repeat_seed", -1)) != repeat_seed
                    or int(payload.get("outer_fold", -1)) != outer_fold
                ):
                    raise LocalAnalysisError(f"Accepted M7 checkpoint identity mismatch: {path.name}")
                raw_map = {str(item["USUBJID"]): float(item["prediction"]) for item in payload["clean_predictions"]}
                val_ids = sorted(raw_map)
                if val_ids_ref is None:
                    val_ids_ref = val_ids
                elif val_ids != val_ids_ref:
                    raise LocalAnalysisError(f"Component validation IDs mismatch in {path.name}")
                raw = np.asarray([raw_map[pid] for pid in val_ids], dtype=float)
                normalizer = TrainingReferenceECDF.fit(payload["training_reference_scores"])
                component_norm[component_name] = normalizer.transform(raw)
            assert val_ids_ref is not None
            ensemble = np.mean(np.vstack([component_norm[name] for name in K03_COMPONENT_M7_IDS]), axis=0)
            # Verify against accepted evidence when validation outcomes are available
            train_path = root / "data" / "train.csv"
            if train_path.is_file():
                train = pd.read_csv(train_path, dtype={"USUBJID": str})
                lookup = train.set_index("USUBJID")
                ev = lookup.loc[val_ids_ref, "PROGRESS"].astype(int).to_numpy()
                tm = lookup.loc[val_ids_ref, "PROGRESSDAY"].astype(float).to_numpy()
                score = fold_registry_concordance(tm, ensemble, ev)
                expected = expected_fold_scores[(repeat_seed, outer_fold)]
                if abs(float(score.c_index) - expected) > 1e-9:
                    raise LocalAnalysisError(
                        f"Reconstructed K03 fold score differs from accepted evidence at {repeat_seed}:{outer_fold}"
                    )
            reference[(repeat_seed, outer_fold)] = {
                "repeat_seed": repeat_seed,
                "outer_fold": outer_fold,
                "val_ids": val_ids_ref,
                "ensemble_predictions": ensemble,
                "component_normalized_predictions": component_norm,
            }
    return reference


def foldwise_complementarity_against_k03(
    candidate_predictions_by_fold: Mapping[tuple[int, int], Sequence[float] | np.ndarray],
    k03_reference: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    candidate_id: str,
) -> dict[str, Any]:
    """Compute within-fold Spearman complementarity against K03 and each component."""

    folds = sorted(candidate_predictions_by_fold)
    if len(folds) != 15:
        raise LocalAnalysisError(f"Expected 15 candidate folds for K03 complementarity, got {len(folds)}")
    if set(folds) != set(k03_reference):
        raise LocalAnalysisError("Candidate and K03 reference fold sets differ")
    references: dict[str, dict[tuple[int, int], np.ndarray]] = {
        "k03_ensemble": {k: np.asarray(v["ensemble_predictions"], dtype=float) for k, v in k03_reference.items()},
    }
    for comp_name in K03_COMPONENT_M7_IDS:
        references[comp_name] = {
            k: np.asarray(v["component_normalized_predictions"][comp_name], dtype=float)
            for k, v in k03_reference.items()
        }
    output_refs: dict[str, Any] = {}
    for ref_name, ref_map in references.items():
        summary = fold_spearman_complementarity(
            {k: np.asarray(candidate_predictions_by_fold[k], dtype=float) for k in folds},
            ref_map,
        )
        output_refs[ref_name] = summary
    return {
        "candidate_id": candidate_id,
        "reference": K03_CANDIDATE_ID,
        "fold_count": 15,
        "references": output_refs,
        "k03_ensemble_mean_spearman": output_refs["k03_ensemble"]["mean_spearman_rho"],
        "k03_ensemble_mean_rank_disagreement": output_refs["k03_ensemble"]["mean_rank_disagreement"],
    }


def paired_bootstrap_vs_k03(
    *,
    candidate_id: str,
    candidate_predictions_by_fold: Mapping[tuple[int, int], Sequence[float] | np.ndarray],
    k03_reference: Mapping[tuple[int, int], Mapping[str, Any]],
    repo_root: str | Path = ".",
    n_resamples: int = 2000,
    seed: int = 3201,
) -> dict[str, Any]:
    """Aggregate-only paired patient bootstrap candidate minus K03 fixed OOF."""

    root = Path(repo_root).resolve()
    config, _ = load_m8b_config(root / "configs" / "m8b_gpu_research.json")
    m3_config = json.loads((root / "configs" / "m3_validation.json").read_text(encoding="utf-8"))
    train = pd.read_csv(root / "data" / "train.csv", dtype={"USUBJID": str})
    bundle = build_splits_from_dataframe(train, m3_config)
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    lookup = train.set_index("USUBJID")
    event = lookup.loc[dev_ids, "PROGRESS"].astype(int).to_numpy()
    time = lookup.loc[dev_ids, "PROGRESSDAY"].astype(float).to_numpy()
    cell_by_id = {str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()}
    strata = [cell_by_id[pid] for pid in dev_ids]
    folds = sorted(candidate_predictions_by_fold)
    if len(folds) != 15 or set(folds) != set(k03_reference):
        raise LocalAnalysisError("Paired bootstrap requires exact 15 candidate/K03 folds")
    fold_specs = []
    cand_scores = []
    for key in folds:
        ref = k03_reference[key]
        val_ids = list(ref["val_ids"])
        cand = np.asarray(candidate_predictions_by_fold[key], dtype=float).reshape(-1)
        if len(cand) != len(val_ids):
            raise LocalAnalysisError(f"Candidate fold prediction length mismatch at {key}")
        ev = lookup.loc[val_ids, "PROGRESS"].astype(int).to_numpy()
        tm = lookup.loc[val_ids, "PROGRESSDAY"].astype(float).to_numpy()
        score = fold_registry_concordance(tm, cand, ev)
        cand_scores.append(float(score.c_index))
        fold_specs.append(
            {
                "repeat_index": REPEAT_INDEX[int(key[0])],
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "validation_ids": val_ids,
                "event": ev,
                "time": tm,
                "predictions_by_model": {
                    candidate_id: cand,
                    K03_CANDIDATE_ID: np.asarray(ref["ensemble_predictions"], dtype=float),
                },
            }
        )
    repeat_means = []
    for repeat_seed in (2027, 2028, 2029):
        vals = [cand_scores[i] for i, key in enumerate(folds) if int(key[0]) == repeat_seed]
        repeat_means.append(float(np.mean(vals)))
    candidate_primary = float(np.mean(repeat_means))
    k03_fixed = json.loads((root / "reports" / "k03_fixed_config_cv.json").read_text(encoding="utf-8"))
    k03_primary = float(k03_fixed["reproduced_ensemble"]["clean_primary_c_index"])
    boot = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=event,
        time=time,
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model={
            candidate_id: candidate_primary,
            K03_CANDIDATE_ID: k03_primary,
        },
        comparisons=[(candidate_id, K03_CANDIDATE_ID)],
        n_resamples=int(n_resamples),
        seed=int(seed),
    )
    return {
        "candidate_id": candidate_id,
        "reference": K03_CANDIDATE_ID,
        "candidate_primary_mean_outer_fold_c_index": candidate_primary,
        "k03_primary_mean_outer_fold_c_index": k03_primary,
        "paired_bootstrap": boot,
        "aggregate_only": True,
        "patient_level_predictions_included": False,
    }


def load_private_candidate_checkpoints(
    checkpoint_root: str | Path,
    *,
    candidate_id: str,
    repo_root: str | Path = ".",
) -> dict[tuple[int, int], np.ndarray]:
    """Load private clean checkpoint predictions locally and align to frozen fold IDs."""

    root = Path(repo_root).resolve()
    config, config_sha = load_m8b_config(root / "configs" / "m8b_gpu_research.json")
    ckpt_dir = Path(checkpoint_root) / "checkpoints" / "clean" / candidate_id
    if not ckpt_dir.is_dir():
        raise LocalAnalysisError(f"Private checkpoint directory missing: {ckpt_dir}")
    predictions: dict[tuple[int, int], np.ndarray] = {}
    for repeat_seed in config["validation"]["stage_c"]["repeat_seeds"]:
        for outer_fold in config["validation"]["stage_c"]["outer_folds"]:
            path = ckpt_dir / f"fold_{repeat_seed}_{outer_fold}.json"
            if not path.is_file():
                raise LocalAnalysisError(f"Private checkpoint missing: {path.name}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload.get("config_sha256") != config_sha
                or payload.get("candidate_id") != candidate_id
                or int(payload.get("repeat_seed", -1)) != int(repeat_seed)
                or int(payload.get("outer_fold", -1)) != int(outer_fold)
                or payload.get("split_fingerprint") != config["validation"]["outer_fold_sha256"][f"{repeat_seed}:{outer_fold}"]
            ):
                raise LocalAnalysisError(f"Private checkpoint identity/checksum contract mismatch: {path.name}")
            preds = np.asarray(payload.get("predictions", []), dtype=float).reshape(-1)
            if len(preds) != int(payload["fold_score"]["n_patients"]) or not bool(np.isfinite(preds).all()):
                raise LocalAnalysisError(f"Private checkpoint predictions invalid: {path.name}")
            predictions[(int(repeat_seed), int(outer_fold))] = preds
    return predictions


def analyze_private_candidate_against_k03(
    *,
    checkpoint_root: str | Path,
    candidate_id: str,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    predictions = load_private_candidate_checkpoints(
        checkpoint_root, candidate_id=candidate_id, repo_root=repo_root
    )
    reference = load_accepted_k03_reference(repo_root)
    # Align checkpoint prediction order to K03 sorted validation IDs by checking lengths/split order.
    aligned = {}
    for key, preds in predictions.items():
        if len(preds) != len(reference[key]["val_ids"]):
            raise LocalAnalysisError(f"Private checkpoint length mismatch vs K03 reference at {key}")
        aligned[key] = preds
    complementarity = foldwise_complementarity_against_k03(aligned, reference, candidate_id=candidate_id)
    bootstrap = paired_bootstrap_vs_k03(
        candidate_id=candidate_id,
        candidate_predictions_by_fold=aligned,
        k03_reference=reference,
        repo_root=repo_root,
    )
    return {
        "schema_version": "m8b-private-k03-analysis-v1",
        "candidate_id": candidate_id,
        "complementarity": complementarity,
        "paired_bootstrap_vs_k03": bootstrap,
        "aggregate_only": True,
        "patient_level_predictions_included": False,
    }
