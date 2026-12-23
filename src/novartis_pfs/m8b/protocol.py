"""M8B.1 research protocol: frozen M3 reconstruction, resumable phases, robustness.

Research notebooks export these authoritative definitions verbatim. Only
training-split inputs are read; hidden test paths are never accessed. All
preprocessing, pseudo-target construction, fine-tuning/early stopping and
context selection use training partitions only; validation outcomes score
predictions only.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.features.m5_factory import (
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.m8b.adapters import (
    build_candidate_adapter,
    verify_candidate_asset_files,
)
from novartis_pfs.m8b.analysis import (
    aggregate_repeat_means,
    fold_spearman_complementarity,
    subgroup_fold_c_index,
)
from novartis_pfs.m8b.config import select_stage_candidates
from novartis_pfs.m8b.native_survival import (
    build_block_layout,
    compute_block_presence_masks,
)
from novartis_pfs.m8b.targets import build_candidate_pseudo_targets
from novartis_pfs.modeling.m7_augmentation import (
    apply_ecog_policy,
    empty_supplementary_tables,
    thin_m5_sources,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    split_feature_dataset,
    split_fold_partition,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import comparable_pair_count, fold_registry_concordance
from novartis_pfs.validation.splits import build_splits_from_dataframe

PROTOCOL_VERSION = "m8b-research-protocol-v1"
CHECKPOINT_SCHEMA = "m8b-fold-checkpoint-v1"
CLEAN_REFIT_TOLERANCE = 1e-3


class ResearchProtocolError(RuntimeError):
    """Frozen M3/research protocol, leakage, checkpoint or phase contract failure."""


@dataclass(frozen=True)
class FrozenResearchProtocol:
    config: dict[str, Any]
    config_sha: str
    m3_config: dict[str, Any]
    m3_manifest: dict[str, Any]
    bundle: Any
    dev_ids: tuple[str, ...]
    confirm_ids: tuple[str, ...]
    expected_folds: dict[tuple[int, int], dict[str, Any]]
    fold_objects: dict[tuple[int, int], Any]
    scenario_specs: dict[str, dict[str, Any]]
    zero_support_columns: tuple[str, ...]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _development_membership_sha256(ids: Sequence[str]) -> str:
    values = [str(pid) for pid in ids]
    if len(set(values)) != len(values):
        raise ResearchProtocolError("Development membership contains duplicate identifiers")
    return _sha256_text("\n".join(sorted(values)) + "\n")


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def _sanitize_error_message(text: str) -> str:
    return re.sub(r"\b[0-9a-fA-F]{16}\b", "<ID>", str(text))[:600]


def _make_preprocessing_config(config: Mapping[str, Any]) -> M5PreprocessingConfig:
    prep = config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", "m5-preprocessing-v1")),
    )



def build_s06_subgroup_records(
    *,
    development_ids: Sequence[str],
    dev_main_source: pd.DataFrame,
    shared_feature_frame: pd.DataFrame,
    dev_event: Sequence[int] | np.ndarray,
    dev_time: Sequence[float] | np.ndarray,
    data_root: str | Path,
    minimums: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Recompute predeclared S06 registry-prototype subgroup masks/adequacy."""

    dev_ids = [str(pid) for pid in development_ids]
    if list(dev_main_source["USUBJID"].astype(str)) != dev_ids:
        raise ResearchProtocolError("Development main source alignment mismatch for S06")
    if len(shared_feature_frame) != len(dev_ids):
        raise ResearchProtocolError("Shared feature frame alignment mismatch for S06")
    ev = np.asarray(dev_event, dtype=int)
    tm = np.asarray(dev_time, dtype=float)
    age = dev_main_source["AGEGROUP"].astype(str).str.strip().to_numpy()
    meno = dev_main_source["MENOSTAT"].astype(str).str.strip().to_numpy()
    meta = dev_main_source["META"].astype(str).str.strip().to_numpy()
    stage_init = dev_main_source["STAGEINIT"].astype(str).str.strip().to_numpy()
    stage_bsl = dev_main_source["STAGEBSL"].astype(str).str.strip().to_numpy()
    ecog_baseline = pd.to_numeric(shared_feature_frame["ecog_baseline"], errors="coerce").to_numpy(dtype=float)

    def record(name: str, family: str, definition: str, mask: np.ndarray, note: str = "") -> dict[str, Any]:
        n_patients = int(mask.sum())
        events = int((mask & (ev == 1)).sum())
        censored = int((mask & (ev == 0)).sum())
        pairs = int(comparable_pair_count(tm[mask], ev[mask], minimum_event_time=99.0)) if n_patients > 0 else 0
        adequate = (
            n_patients >= int(minimums["n_patients_min"])
            and events >= int(minimums["events_min"])
            and censored >= int(minimums["censored_min"])
            and (pairs > 0 if bool(minimums["require_positive_comparable_pairs"]) else True)
        )
        return {
            "subgroup": name,
            "family": family,
            "definition": definition,
            "n_patients": n_patients,
            "events": events,
            "censored": censored,
            "comparable_pairs": pairs,
            "adequacy_status": (
                "eligible_for_quantitative_diagnostic"
                if adequate
                else "descriptive_only_excluded_from_quantitative_promotion"
            ),
            "note": note,
        }

    records: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}

    def add(name: str, family: str, definition: str, mask: np.ndarray, note: str = "") -> None:
        masks[name] = np.asarray(mask, dtype=bool)
        records.append(record(name, family, definition, masks[name], note))

    age_labels = {"1": "<50", "2": "50-<60", "3": "60-<70", "4": "70-<80", "5": ">=80"}
    for level in ("1", "2", "3", "4", "5"):
        add(f"age_group_{level}", "age", f"AGEGROUP == {level} ({age_labels[level]} years)", age == level)
    add("menopausal_pre_peri", "menopausal_status", "MENOSTAT == '1'", meno == "1")
    add("menopausal_post", "menopausal_status", "MENOSTAT == '2'", meno == "2")
    add("menopausal_missing", "menopausal_status", "MENOSTAT blank", meno == "")
    add("initial_stage_IV", "initial_stage", "STAGEINIT == 8", stage_init == "8")
    add("initial_stage_below_IV", "initial_stage", "STAGEINIT in 0-7", np.isin(stage_init, [str(i) for i in range(0, 8)]))
    add("initial_stage_missing", "initial_stage", "STAGEINIT blank", stage_init == "")
    add("baseline_stage_below_IV_sparse", "baseline_stage_reference", "STAGEBSL in 0-7", np.isin(stage_bsl, [str(i) for i in range(0, 8)]), note="Very sparse; descriptive-only expected.")
    add("metastatic_no_sparse", "metastatic_reference", "META == 0", meta == "0", note="Very sparse; descriptive-only expected.")
    for table, label in (
        ("PriorMED", "prior_systemic_therapy_record"),
        ("PriorRAD", "prior_radiotherapy_record"),
        ("PriorSUR", "prior_surgery_record"),
    ):
        raw = load_table(Path(data_root) / "train" / f"{table}.csv")
        present_ids = set(raw["USUBJID"].astype(str))
        present_mask = np.array([pid in present_ids for pid in dev_ids], dtype=bool)
        add(f"{label}_present", "prior_treatment_availability", f"Patient has >=1 row in {table}.csv", present_mask, note="Presence vs absence is a record-availability proxy, not confirmed clinical absence.")
        add(f"{label}_absent", "prior_treatment_availability", f"Patient has no row in {table}.csv", ~present_mask, note="Absence is a collection proxy, not confirmed clinical absence.")
    add("baseline_ecog_0", "baseline_ecog", "Latest distinct valid ECOG day <=0 equals 0 (same-day conflicts excluded)", np.isfinite(ecog_baseline) & (ecog_baseline == 0.0))
    add("baseline_ecog_ge_1", "baseline_ecog", "Latest distinct valid ECOG day <=0 is >=1 (same-day conflicts excluded)", np.isfinite(ecog_baseline) & (ecog_baseline >= 1.0))
    add("baseline_ecog_missing_or_ambiguous", "baseline_ecog", "No unambiguous baseline ECOG observation at day <=0", ~np.isfinite(ecog_baseline))
    return records, masks


def build_frozen_scenario_specs(robustness_protocol: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    scenarios = robustness_protocol["scenarios"]
    specs: dict[str, dict[str, Any]] = {
        "S01": {
            "kind": "s01_mask",
            "columns": [str(item).split(".")[-1] for item in scenarios["S01"]["affected_source_variables"]],
            "requires_predictions_identical": True,
        },
        "S04": {"kind": "s04_unsupported", "requires_predictions_identical": True},
    }
    for level in scenarios["S02"]["levels"]:
        specs[str(level["id"])] = {
            "kind": "s02_thin",
            "retention_percent": int(level["retention_percent"]),
            "seed": int(scenarios["S02"]["seed"]),
            "requires_predictions_identical": False,
        }
    for sub in scenarios["S05"]["subscenarios"]:
        dropped = [str(t) for t in sub["dropped_tables"]]
        specs[str(sub["id"])] = {
            "kind": "s05_drop",
            "dropped_tables": dropped,
            "requires_predictions_identical": set(dropped).issubset({"PriorMED", "PriorRAD", "PriorSUR"}),
        }
    specs["S03_input_ablation"] = {"kind": "s03_input_ablation", "requires_predictions_identical": False}
    specs.update(
        {
            "K01_S_ECOG_DROPOUT": {"kind": "ecog", "mode": "drop_ecog", "requires_predictions_identical": False},
            "K01_S_ECOG_BASELINE_ONLY": {"kind": "ecog", "mode": "ecog_baseline_only", "requires_predictions_identical": False},
            "K01_S_ECOG_FOLLOWUP_ONLY": {"kind": "ecog", "mode": "ecog_followup_only", "requires_predictions_identical": False},
        }
    )
    return specs


def _expected_folds_from_manifest(manifest: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    fingerprints = manifest["split_fingerprints"]["outer_fold_sha256"]
    expected: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in manifest["repeats"]:
        seed = int(repeat["repeat_seed"])
        repeat_index = int(repeat["repeat_index"])
        for fold in repeat["folds"]:
            outer_fold = int(fold["outer_fold"])
            key = (seed, outer_fold)
            if key in expected:
                raise ResearchProtocolError("Duplicate frozen M3 fold identity")
            fingerprint = fingerprints.get(f"{seed}:{outer_fold}")
            if not isinstance(fingerprint, str) or len(fingerprint) != 64 or fingerprint != fold["fingerprint"]:
                raise ResearchProtocolError("Frozen M3 fold fingerprint mismatch inside manifest")
            expected[key] = {
                "repeat_index": repeat_index,
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "n_patients": int(fold["n_patients"]),
                "events": int(fold["events"]),
                "censored": int(fold["censored"]),
                "comparable_pairs": int(fold["comparable_pairs"]),
                "fingerprint": fingerprint,
            }
    if len(expected) != 15:
        raise ResearchProtocolError("Frozen M3 manifest must contain exactly 15 outer folds")
    return expected


def load_frozen_research_protocol(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    m3_config_raw_text: str,
    m3_manifest_raw_text: str,
    robustness_protocol_raw_text: str,
    m2_feature_audit_csv_text: str,
) -> FrozenResearchProtocol:
    val = config["validation"]
    if _sha256_text(m3_config_raw_text) != val["m3_config_sha256"]:
        raise ResearchProtocolError("Embedded M3 config SHA-256 mismatch")
    m3_manifest = json.loads(m3_manifest_raw_text)
    if isinstance(m3_manifest, dict) and "source_m3_manifest_sha256" in m3_manifest:
        if str(m3_manifest["source_m3_manifest_sha256"]) != val["m3_manifest_sha256"]:
            raise ResearchProtocolError("Embedded M3 fold manifest source SHA-256 mismatch")
    elif _sha256_text(m3_manifest_raw_text) != val["m3_manifest_sha256"]:
        raise ResearchProtocolError("Embedded M3 fold manifest SHA-256 mismatch")
    if _sha256_text(robustness_protocol_raw_text) != val["m3_robustness_protocol_sha256"]:
        raise ResearchProtocolError("Embedded M3 robustness protocol SHA-256 mismatch")
    if _sha256_text(m2_feature_audit_csv_text) != val["m2_feature_audit_sha256"]:
        raise ResearchProtocolError("Embedded M2 feature audit CSV SHA-256 mismatch")
    m3_config = json.loads(m3_config_raw_text)
    protocol_json = json.loads(robustness_protocol_raw_text)
    train = load_table(Path(data_root) / "train.csv")
    bundle = build_splits_from_dataframe(train, m3_config)
    for key in ("confirmation_partition", "repeats", "split_fingerprints", "inner_seed_derivation"):
        if bundle.manifest.get(key) != m3_manifest.get(key):
            raise ResearchProtocolError(f"Reconstructed frozen M3 splits differ from manifest field: {key}")
    dev_ids = tuple(sorted(str(v) for v in bundle.confirmation.development_ids))
    confirm_ids = tuple(sorted(str(v) for v in bundle.confirmation.confirmation_ids))
    if len(dev_ids) != int(val["development_partition_size"]) or len(confirm_ids) != int(val["confirmation_partition_size"]):
        raise ResearchProtocolError("Frozen development/confirmation partition size mismatch")
    if set(dev_ids) & set(confirm_ids):
        raise ResearchProtocolError("Frozen development and confirmation partitions overlap")
    if _development_membership_sha256(dev_ids) != val["development_membership_sha256"]:
        raise ResearchProtocolError("Development membership fingerprint mismatch")
    if bundle.confirmation.fingerprint != val["confirmation_partition_sha256"]:
        raise ResearchProtocolError("Confirmation partition fingerprint mismatch")
    split_fp = bundle.manifest["split_fingerprints"]
    if dict(split_fp.get("outer_fold_sha256", {})) != dict(val["outer_fold_sha256"]):
        raise ResearchProtocolError("Reconstructed outer fold fingerprints differ from locked M8B config")
    if dict(split_fp.get("outer_repeat_sha256", {})) != dict(val["outer_repeat_sha256"]):
        raise ResearchProtocolError("Reconstructed outer repeat fingerprints differ from locked M8B config")
    expected_folds = _expected_folds_from_manifest(m3_manifest)
    fold_objects: dict[tuple[int, int], Any] = {}
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_objects[key] = fold
            if str(fold.fingerprint) != expected_folds[key]["fingerprint"]:
                raise ResearchProtocolError(f"Reconstructed fold fingerprint mismatch at {key}")
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            if set(train_ids) & set(val_ids) or set(train_ids) | set(val_ids) != set(dev_ids):
                raise ResearchProtocolError("Outer fold does not partition frozen development partition")
            if set(val_ids) & set(confirm_ids):
                raise ResearchProtocolError("Confirmation patient leaked into outer validation fold")
    if set(fold_objects) != set(expected_folds):
        raise ResearchProtocolError("Frozen fold object set differs from manifest")
    scenario_specs = build_frozen_scenario_specs(protocol_json)
    if set(scenario_specs) != set(val["stage_d"]["scenarios"]) or len(scenario_specs) != 13:
        raise ResearchProtocolError("Frozen robustness scenario specs differ from locked 13 scenarios")
    audit = pd.read_csv(io.StringIO(m2_feature_audit_csv_text), dtype=str, keep_default_na=False)
    zero_cols = sorted(audit.loc[audit["nonzero_count"].astype(int) == 0, "column_name"].astype(str).tolist())
    if len(zero_cols) != int(val["zero_support_column_count"]):
        raise ResearchProtocolError("Zero-support column count mismatch")
    return FrozenResearchProtocol(
        config=dict(config),
        config_sha=str(config_sha),
        m3_config=m3_config,
        m3_manifest=m3_manifest,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        expected_folds=expected_folds,
        fold_objects=fold_objects,
        scenario_specs=scenario_specs,
        zero_support_columns=tuple(zero_cols),
    )


def load_training_only_feature_bases(
    protocol: FrozenResearchProtocol,
    data_root: str | Path,
) -> dict[str, Any]:
    dev_sources = load_m5_feature_sources(data_root, include_ids=list(protocol.dev_ids))
    if list(str(v) for v in dev_sources.alignment.patient_ids) != list(protocol.dev_ids):
        raise ResearchProtocolError("Development M5 source alignment differs from frozen order")
    if set(protocol.confirm_ids) & set(str(v) for v in dev_sources.alignment.patient_ids):
        raise ResearchProtocolError("Confirmation patient entered development feature sources")
    specs = m5_feature_specs()
    bases: dict[str, Any] = {"sources": dev_sources}
    for base_name, blocks, feature_space in (
        ("compact", ["clinical_baseline", "ecog"], None),
        ("transfer", None, "F_SHARED_TRANSFER_V2"),
    ):
        dataset = build_m5_feature_dataset(
            dev_sources,
            feature_space=feature_space,
            blocks=blocks,
            acquisition_restricted=True,
        )
        if list(str(v) for v in dataset.alignment.patient_ids) != list(protocol.dev_ids):
            raise ResearchProtocolError(f"{base_name}: base dataset alignment mismatch")
        expected_raw = 30 if base_name == "compact" else 146
        if len(dataset.X.columns) != expected_raw:
            raise ResearchProtocolError(f"{base_name}: raw feature count mismatch")
        kinds = {}
        for col in dataset.X.columns:
            if str(col) not in specs:
                raise ResearchProtocolError(f"{base_name}: missing feature spec for {col}")
            kinds[str(col)] = specs[str(col)].raw_kind
        bases[base_name] = {
            "base_name": base_name,
            "dataset": dataset,
            "kinds": kinds,
            "feature_blocks": dict(dataset.manifest["feature_blocks"]),
        }
    return bases


def _fold_partitions(protocol: FrozenResearchProtocol, base_info: Mapping[str, Any], seed: int, fold: int):
    key = (int(seed), int(fold))
    if key not in protocol.fold_objects:
        raise ResearchProtocolError(f"Frozen fold missing: {key}")
    fold_obj = protocol.fold_objects[key]
    train_ids = sorted(str(v) for v in fold_obj.training_ids)
    val_ids = sorted(str(v) for v in fold_obj.validation_ids)
    dataset = base_info["dataset"]
    outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
    if list(str(v) for v in outer_train.alignment.patient_ids) != train_ids:
        raise ResearchProtocolError("Outer training alignment mismatch")
    if list(str(v) for v in outer_val.alignment.patient_ids) != val_ids:
        raise ResearchProtocolError("Outer validation alignment mismatch")
    return fold_obj, outer_train, outer_val, train_ids, val_ids


def _fit_partition_preprocessor(
    base_info: Mapping[str, Any],
    partition: FoldPartition,
    *,
    protected_ids: Sequence[str],
    stage: str,
    config: Mapping[str, Any],
) -> tuple[GuardedM5Preprocessor, pd.DataFrame]:
    guard = FoldIsolationGuard(
        partition.alignment.patient_ids,
        protected_ids=sorted(set(str(v) for v in protected_ids)),
        stage=stage,
    )
    prep_cfg = _make_preprocessing_config(config)
    dataset = base_info["dataset"]
    pre = M5ClinicalPreprocessor(
        base_info["kinds"],
        list(dataset.X.columns),
        config=prep_cfg,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(partition)
    encoded = guarded.transform(partition.X).reset_index(drop=True)
    if not bool(np.isfinite(encoded.to_numpy(dtype=float)).all()):
        raise ResearchProtocolError("Encoded training partition contains non-finite values")
    return guarded, encoded


def _base_rep_name(candidate: Mapping[str, Any]) -> str:
    rep = str(candidate["feature_representation"])
    if rep == "compact_encoded":
        return "compact"
    if rep in {"transfer_encoded", "transfer_blocks"}:
        return "transfer"
    raise ResearchProtocolError(f"Unsupported M8B feature representation: {rep}")


def _needs_inner_partition(candidate: Mapping[str, Any]) -> bool:
    return str(candidate["model_kind"]) in {"mitra_finetune", "tabicl_finetune", "mitra_ensemble"}


def _uses_outer_preprocessor(candidate: Mapping[str, Any]) -> bool:
    return str(candidate["model_kind"]) in {
        "mitra_zero_shot", "tabicl_zero_shot", "mitra_ensemble", "native_discrete_time",
    }


def prepare_fold_representation(
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    candidate: Mapping[str, Any],
    seed: int,
    fold: int,
    raw_cache: dict,
) -> dict[str, Any]:
    base_key = _base_rep_name(candidate)
    cache_key = (base_key, int(seed), int(fold), _needs_inner_partition(candidate), _uses_outer_preprocessor(candidate))
    if cache_key in raw_cache:
        return raw_cache[cache_key]
    base_info = base_store[base_key]
    fold_obj, outer_train, outer_val, train_ids, val_ids = _fold_partitions(protocol, base_info, seed, fold)
    result: dict[str, Any] = {
        "base_key": base_key,
        "base_info": base_info,
        "fold_obj": fold_obj,
        "outer_train": outer_train,
        "outer_val": outer_val,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "expected_fold": protocol.expected_folds[(int(seed), int(fold))],
        "outer_preprocessor": None,
        "outer_train_encoded": None,
        "outer_val_encoded": None,
        "inner": None,
    }
    if _uses_outer_preprocessor(candidate):
        outer_prep, outer_train_enc = _fit_partition_preprocessor(
            base_info,
            outer_train,
            protected_ids=sorted(set(val_ids) | set(protocol.confirm_ids)),
            stage=f"m8b:outer:{base_key}:{seed}:{fold}",
            config=protocol.config,
        )
        outer_val_enc = outer_prep.transform(outer_val.X).reset_index(drop=True)
        if not bool(np.isfinite(outer_val_enc.to_numpy(dtype=float)).all()):
            raise ResearchProtocolError("Encoded validation partition contains non-finite values")
        result["outer_preprocessor"] = outer_prep
        result["outer_train_encoded"] = outer_train_enc
        result["outer_val_encoded"] = outer_val_enc
    if _needs_inner_partition(candidate):
        inner_folds = sorted(fold_obj.inner_folds, key=lambda item: int(item.inner_fold))
        if not inner_folds:
            raise ResearchProtocolError("Frozen outer fold missing inner folds")
        inner0 = inner_folds[0]
        inner_train_ids = sorted(str(v) for v in inner0.training_ids)
        inner_val_ids = sorted(str(v) for v in inner0.validation_ids)
        inner_train_part, inner_val_part = split_fold_partition(outer_train, inner_train_ids, inner_val_ids)
        inner_prep, inner_train_enc = _fit_partition_preprocessor(
            base_info,
            inner_train_part,
            protected_ids=sorted(set(inner_val_ids) | set(val_ids) | set(protocol.confirm_ids)),
            stage=f"m8b:inner:{base_key}:{seed}:{fold}",
            config=protocol.config,
        )
        inner_val_enc = inner_prep.transform(inner_val_part.X).reset_index(drop=True)
        outer_val_inner_enc = inner_prep.transform(outer_val.X).reset_index(drop=True)
        result["inner"] = {
            "fold": inner0,
            "inner_train_ids": inner_train_ids,
            "inner_val_ids": inner_val_ids,
            "inner_train": inner_train_part,
            "inner_val": inner_val_part,
            "preprocessor": inner_prep,
            "train_encoded": inner_train_enc,
            "val_encoded": inner_val_enc,
            "outer_val_encoded": outer_val_inner_enc,
        }
    raw_cache[cache_key] = result
    return result


def _select_pseudo_by_ids(values: np.ndarray, outer_ids: Sequence[str], wanted_ids: Sequence[str]) -> np.ndarray:
    mapping = {str(pid): idx for idx, pid in enumerate(outer_ids)}
    return np.asarray([float(values[mapping[str(pid)]]) for pid in wanted_ids], dtype=float)


def _pseudo_targets_for_fold(candidate: Mapping[str, Any], config: Mapping[str, Any], rep: Mapping[str, Any]) -> dict[str, Any]:
    horizon = candidate.get("pseudo_horizon_days")
    if horizon is None:
        return {"applied": False}
    outer_train = rep["outer_train"]
    tau = np.asarray(outer_train.targets.time, dtype=float) - 99.0
    event = np.asarray(outer_train.targets.event, dtype=int)
    build = build_candidate_pseudo_targets(
        tau,
        event,
        float(horizon),
        config["pseudo_observation_adaptation"]["support_policy"],
    )
    pseudo = np.asarray(build["pseudo"], dtype=float)
    ids = [str(pid) for pid in outer_train.alignment.patient_ids]
    out = {
        "applied": True,
        "horizon_days": float(horizon),
        "support": build["support"],
        "pseudo_summary": build["pseudo_summary"],
        "full": pseudo,
        "outer_ids": ids,
    }
    if rep.get("inner") is not None:
        inner = rep["inner"]
        out["inner_train"] = _select_pseudo_by_ids(pseudo, ids, inner["inner_train_ids"])
        out["inner_val"] = _select_pseudo_by_ids(pseudo, ids, inner["inner_val_ids"])
    return out


def _native_context_info(candidate: Mapping[str, Any], rep: Mapping[str, Any]) -> dict[str, Any] | None:
    if str(candidate["model_kind"]) != "native_discrete_time":
        return None
    if candidate["feature_representation"] != "transfer_blocks":
        raise ResearchProtocolError("Native survival candidate must use transfer_blocks representation")
    if rep.get("outer_preprocessor") is None or rep.get("outer_val_encoded") is None or rep.get("outer_train_encoded") is None:
        raise ResearchProtocolError("Native survival representation missing outer encoded features")
    base_info = rep["base_info"]
    dataset = base_info["dataset"]
    raw_names = rep["outer_preprocessor"].raw.encoded_feature_names
    layout = build_block_layout(raw_names, base_info["feature_blocks"], list(dataset.X.columns))
    train_presence = compute_block_presence_masks(rep["outer_train"].X, base_info["feature_blocks"], layout["block_names"])
    val_presence = compute_block_presence_masks(rep["outer_val"].X, base_info["feature_blocks"], layout["block_names"])
    return {"layout": layout, "train_presence": train_presence, "val_presence": val_presence}


def build_adapter_context_for_fold(
    protocol: FrozenResearchProtocol,
    candidate: Mapping[str, Any],
    rep: Mapping[str, Any],
    *,
    queries_extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pseudo = _pseudo_targets_for_fold(candidate, protocol.config, rep)
    outer_train = rep["outer_train"]
    native_info = _native_context_info(candidate, rep)
    query_cases: dict[str, Any] = {}
    if native_info is not None:
        query_cases["clean"] = {
            "X": rep["outer_val_encoded"].to_numpy(dtype=np.float32),
            "presence": native_info["val_presence"],
        }
    else:
        qinfo: dict[str, Any] = {}
        if _uses_outer_preprocessor(candidate):
            if rep.get("outer_val_encoded") is None:
                raise ResearchProtocolError("Outer query representation missing outer preprocessor output")
            qinfo["X"] = rep["outer_val_encoded"].to_numpy(dtype=np.float32)
        if _needs_inner_partition(candidate):
            if rep.get("inner") is None:
                raise ResearchProtocolError("Inner query representation missing")
            qinfo["X_inner"] = rep["inner"]["outer_val_encoded"].to_numpy(dtype=np.float32)
            if "X" not in qinfo:
                qinfo["X"] = rep["inner"]["outer_val_encoded"].to_numpy(dtype=np.float32)
            if candidate["model_kind"] == "mitra_finetune" or candidate["model_kind"] == "tabicl_finetune":
                qinfo["X"] = qinfo["X_inner"]
        query_cases["clean"] = qinfo
    if queries_extra:
        for case_id, qinfo in queries_extra.items():
            if str(case_id) == "clean":
                raise ResearchProtocolError("Extra query case cannot overwrite clean")
            query_cases[str(case_id)] = qinfo
    full_y = pseudo.get("full") if pseudo.get("applied") else None
    tau = np.asarray(outer_train.targets.time, dtype=float) - 99.0
    event = np.asarray(outer_train.targets.event, dtype=int)
    train_matrix = rep["outer_train_encoded"].to_numpy(dtype=np.float32) if rep.get("outer_train_encoded") is not None else None
    context: dict[str, Any] = {
        "candidate": dict(candidate),
        "config": dict(protocol.config),
        "full_train": {
            "X": train_matrix,
            "y_pseudo": full_y,
            "time": tau,
            "event": event,
            "presence": native_info["train_presence"] if native_info is not None else None,
        },
        "queries": query_cases,
    }
    if native_info is not None:
        context["feature_block_layout"] = native_info["layout"]
    if rep.get("inner") is not None:
        inner = rep["inner"]
        context["inner_train"] = {
            "X": inner["train_encoded"].to_numpy(dtype=np.float32),
            "y_pseudo": pseudo.get("inner_train"),
            "time": np.asarray(inner["inner_train"].targets.time, dtype=float) - 99.0,
            "event": np.asarray(inner["inner_train"].targets.event, dtype=int),
            "presence": None,
        }
        context["inner_val"] = {
            "X": inner["val_encoded"].to_numpy(dtype=np.float32),
            "y_pseudo": pseudo.get("inner_val"),
            "time": np.asarray(inner["inner_val"].targets.time, dtype=float) - 99.0,
            "event": np.asarray(inner["inner_val"].targets.event, dtype=int),
            "presence": None,
        }
    metadata = {
        "base_representation": rep["base_key"],
        "feature_representation": candidate["feature_representation"],
        "raw_feature_count": int(rep["base_info"]["dataset"].X.shape[1]),
        "encoded_feature_count": int(
            (rep["outer_train_encoded"] if rep.get("outer_train_encoded") is not None else rep["inner"]["train_encoded"]).shape[1]
        ),
        "preprocessing_fit_on_training_partition_only": True,
        "pseudo_target": {k: v for k, v in pseudo.items() if k in {"applied", "horizon_days", "support", "pseudo_summary"}},
        "native_block_layout": (
            {
                "block_names": native_info["layout"]["block_names"],
                "block_dims": native_info["layout"]["block_dims"],
            }
            if native_info is not None
            else None
        ),
    }
    return context, metadata


def score_predictions_for_fold(
    predictions: Sequence[float] | np.ndarray,
    outer_val: FoldPartition,
    expected_fold: Mapping[str, Any],
    context_label: str,
) -> dict[str, Any]:
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if len(pred) != len(outer_val.alignment.patient_ids):
        raise ResearchProtocolError(f"{context_label}: prediction length mismatch")
    if not bool(np.isfinite(pred).all()):
        raise ResearchProtocolError(f"{context_label}: non-finite prediction")
    score = fold_registry_concordance(
        np.asarray(outer_val.targets.time, dtype=float),
        pred,
        np.asarray(outer_val.targets.event, dtype=int),
    )
    for key in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if key == "n_patients" else key)
        if int(actual) != int(expected_fold[key]):
            raise ResearchProtocolError(
                f"{context_label}: fold {key} {actual} differs from frozen manifest {expected_fold[key]}"
            )
    return {
        "c_index": float(score.c_index),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
    }


def _checkpoint_path(checkpoint_root: Path, phase_dir: str, candidate_id: str, seed: int, fold: int) -> Path:
    return checkpoint_root / "checkpoints" / phase_dir / candidate_id / f"fold_{int(seed)}_{int(fold)}.json"


def _load_clean_checkpoint(
    path: Path,
    *,
    protocol: FrozenResearchProtocol,
    candidate: Mapping[str, Any],
    seed: int,
    fold: int,
    outer_val: FoldPartition,
    expected_fold: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != CHECKPOINT_SCHEMA or payload.get("phase") != "clean":
        raise ResearchProtocolError(f"Invalid clean checkpoint schema/phase: {path.name}")
    if (
        payload.get("config_sha256") != protocol.config_sha
        or payload.get("candidate_id") != candidate["candidate_id"]
        or int(payload.get("repeat_seed", -1)) != int(seed)
        or int(payload.get("outer_fold", -1)) != int(fold)
        or payload.get("split_fingerprint") != expected_fold["fingerprint"]
    ):
        raise ResearchProtocolError(f"Clean checkpoint identity mismatch: {path.name}")
    preds = np.asarray(payload.get("predictions", []), dtype=float).reshape(-1)
    score = score_predictions_for_fold(preds, outer_val, expected_fold, f"resume:{candidate['candidate_id']}:{seed}:{fold}")
    stored = payload.get("fold_score", {})
    if abs(float(stored.get("c_index", -1.0)) - score["c_index"]) > 1e-12:
        raise ResearchProtocolError(f"Clean checkpoint stored c_index inconsistent: {path.name}")
    for key in ("n_patients", "events", "censored", "comparable_pairs"):
        if int(stored.get(key, -1)) != int(score[key]):
            raise ResearchProtocolError(f"Clean checkpoint stored {key} inconsistent: {path.name}")
    payload["predictions"] = preds
    payload["fold_score"] = score
    return payload


def _save_clean_checkpoint(
    path: Path,
    *,
    protocol: FrozenResearchProtocol,
    candidate: Mapping[str, Any],
    seed: int,
    fold: int,
    expected_fold: Mapping[str, Any],
    predictions: np.ndarray,
    fold_score: Mapping[str, Any],
    metadata: Mapping[str, Any],
    resources: Mapping[str, Any],
    adapter_metadata: Mapping[str, Any],
    feature_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "phase": "clean",
        "private_patient_level_predictions": True,
        "must_never_be_committed_or_published": True,
        "config_sha256": protocol.config_sha,
        "candidate_id": candidate["candidate_id"],
        "model_kind": candidate["model_kind"],
        "repeat_seed": int(seed),
        "outer_fold": int(fold),
        "split_fingerprint": expected_fold["fingerprint"],
        "predictions": np.asarray(predictions, dtype=float).reshape(-1).tolist(),
        "fold_score": dict(fold_score),
        "metadata": dict(metadata),
        "resources": dict(resources),
        "adapter_metadata": dict(adapter_metadata),
        "feature_metadata": dict(feature_metadata),
    }
    _atomic_write_json(path, payload)
    return payload


def _build_adapter(
    candidate: Mapping[str, Any],
    *,
    protocol: FrozenResearchProtocol,
    model_root: str | Path | None,
    device: str,
    backend: Any,
    skip_asset_verification: bool,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None,
):
    if adapter_factory is not None:
        return adapter_factory(candidate)
    return build_candidate_adapter(
        candidate,
        config=protocol.config,
        model_root=model_root,
        device=device,
        backend=backend,
        skip_asset_verification=skip_asset_verification,
    )


def _verify_candidate_checkpoints(
    protocol: FrozenResearchProtocol,
    candidates: Sequence[Mapping[str, Any]],
    *,
    model_root: str | Path | None,
    skip_asset_verification: bool,
    backend_registry: Mapping[str, Any] | None,
) -> dict[str, Any]:
    fingerprints: dict[str, Any] = {}
    for cand in candidates:
        cid = str(cand["candidate_id"])
        kind = str(cand["model_kind"])
        if kind in {"native_discrete_time", "catboost_cox", "catboost_survival_aft", "random_survival_forest", "extra_survival_trees"}:
            fingerprints[cid] = {"external_checkpoint_required": False, "asset_id": None}
            continue
        mc = cand.get("model_config", {})
        entry: dict[str, Any] = {
            "external_checkpoint_required": True,
            "asset_id": mc.get("checkpoint_asset_id"),
            "checkpoint_filename": mc.get("checkpoint_filename"),
            "expected_checkpoint_sha256": mc.get("checkpoint_sha256"),
            "expected_checkpoint_size_bytes": mc.get("checkpoint_size_bytes"),
            "offline_loading_enforced": True,
            "allow_auto_download": False,
        }
        has_backend = backend_registry is not None and (cid in backend_registry or kind in backend_registry)
        if skip_asset_verification or has_backend:
            entry["verification_status"] = "SYNTHETIC_TEST_BACKEND_SKIP"
        else:
            try:
                if model_root is None:
                    raise ResearchProtocolError("model_root is required for attached checkpoint verification")
                asset_info = verify_candidate_asset_files(cand, model_root)
                entry["verification_status"] = "VERIFIED"
                entry["checkpoint_verified"] = True
                ck = asset_info.get("checkpoint")
                if isinstance(ck, Mapping):
                    entry["checkpoint_sha256"] = ck.get("sha256")
            except Exception as exc:
                entry["verification_status"] = "FAILED"
                entry["verification_error_type"] = type(exc).__name__
                entry["verification_error"] = _sanitize_error_message(str(exc))
        fingerprints[cid] = entry
    return fingerprints


def _used_source_tables(dataset: FeatureDataset) -> set[str]:
    feature_specs = dataset.manifest.get("feature_specs", {})
    tables: set[str] = set()
    for col in dataset.X.columns:
        spec = feature_specs.get(str(col), {}) if isinstance(feature_specs, Mapping) else {}
        table = str(spec.get("source_table", ""))
        if table:
            tables.add(table.replace(".csv", "").split("/")[-1])
    return tables


def _build_stressed_raw_frame(
    base_info: Mapping[str, Any],
    stress_sources: Any,
    val_ids: Sequence[str],
    clean_columns: Sequence[str],
    context: str,
) -> pd.DataFrame:
    dataset = base_info["dataset"]
    if dataset.manifest.get("acquisition_restricted") is not True:
        raise ResearchProtocolError(f"{context}: base space must be acquisition-restricted")
    if base_info["base_name"] == "compact":
        stressed = build_m5_feature_dataset(
            stress_sources,
            blocks=["clinical_baseline", "ecog"],
            acquisition_restricted=True,
        )
    else:
        stressed = build_m5_feature_dataset(
            stress_sources,
            feature_space=str(dataset.manifest.get("feature_space") or "F_SHARED_TRANSFER_V2"),
            acquisition_restricted=True,
        )
    ids = [str(v) for v in stressed.alignment.patient_ids]
    if set(ids) != set(str(v) for v in val_ids) or len(ids) != len(val_ids):
        raise ResearchProtocolError(f"{context}: stressed validation patient set mismatch")
    mapping = {pid: i for i, pid in enumerate(ids)}
    raw = stressed.X.iloc[[mapping[str(pid)] for pid in val_ids]].reset_index(drop=True)
    if list(raw.columns) != list(clean_columns):
        raise ResearchProtocolError(f"{context}: stressed raw columns differ from clean")
    return raw


def build_stress_queries_for_fold(
    dev_sources: Any,
    protocol: FrozenResearchProtocol,
    candidate: Mapping[str, Any],
    rep: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    base_info = rep["base_info"]
    base_key = rep["base_key"]
    dataset = base_info["dataset"]
    outer_val = rep["outer_val"]
    val_ids = rep["val_ids"]
    clean_raw = outer_val.X.reset_index(drop=True)
    clean_columns = list(clean_raw.columns)
    used_tables = _used_source_tables(dataset)
    needs_inner = _needs_inner_partition(candidate)
    uses_outer = _uses_outer_preprocessor(candidate)
    native = str(candidate["model_kind"]) == "native_discrete_time"
    outer_prep = rep.get("outer_preprocessor")
    inner_prep = rep["inner"]["preprocessor"] if rep.get("inner") is not None else None
    if uses_outer and outer_prep is None:
        raise ResearchProtocolError("Clean outer preprocessor is required for stress scenarios")
    if needs_inner and inner_prep is None:
        raise ResearchProtocolError("Clean inner preprocessor is required for stress scenarios")
    clean_outer_df = outer_prep.transform(clean_raw).reset_index(drop=True) if uses_outer else None
    clean_inner_df = inner_prep.transform(clean_raw).reset_index(drop=True) if needs_inner else None
    native_info = _native_context_info(candidate, rep) if native else None
    block_names = native_info["layout"]["block_names"] if native_info is not None else None
    feature_blocks = base_info["feature_blocks"]

    def _presence(raw_frame: pd.DataFrame) -> np.ndarray:
        return compute_block_presence_masks(raw_frame, feature_blocks, block_names)

    def _query_from_frames(outer_df, inner_df, raw_for_presence):
        if native:
            return {
                "X": outer_df.to_numpy(dtype=np.float32),
                "presence": _presence(raw_for_presence) if raw_for_presence is not None else native_info["val_presence"],
            }
        out: dict[str, Any] = {}
        if uses_outer:
            out["X"] = outer_df.to_numpy(dtype=np.float32)
        if needs_inner:
            out["X_inner"] = inner_df.to_numpy(dtype=np.float32)
            if not uses_outer:
                out["X"] = out["X_inner"].copy()
        return out

    clean_query = _query_from_frames(clean_outer_df, clean_inner_df, None)

    def _arrays_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        if set(a) != set(b):
            return False
        for key in a:
            if not np.array_equal(np.asarray(a[key]), np.asarray(b[key])):
                return False
        return True

    val_sources = subset_m5_feature_sources(dev_sources, [str(v) for v in val_ids])
    if [str(v) for v in val_sources.alignment.patient_ids] != [str(v) for v in val_ids]:
        raise ResearchProtocolError("Validation feature source subset order mismatch")
    queries: dict[str, Any] = {}
    scenarios: dict[str, dict[str, Any]] = {}
    affected_tables_map = {"s02_thin": {"ECG", "ECOG", "VS", "QS1", "QS2"}}

    for sid in protocol.config["validation"]["stage_d"]["scenarios"]:
        spec = protocol.scenario_specs[sid]
        kind = str(spec["kind"])
        meta: dict[str, Any] = {
            "scenario_id": sid,
            "kind": kind,
            "uses_clean_predictions": False,
            "feature_matrix_identical_to_clean": False,
            "perturbation_applied": False,
            "invariant_required": bool(spec.get("requires_predictions_identical", False)),
            "affected_source_tables_used_by_features": [],
            "extra": {},
        }
        if kind in {"s01_mask", "s04_unsupported"}:
            meta.update(
                {
                    "uses_clean_predictions": True,
                    "feature_matrix_identical_to_clean": True,
                    "invariant_required": True,
                }
            )
            if kind == "s04_unsupported":
                feature_specs = dataset.manifest.get("feature_specs", {})
                used_sources: set[str] = set()
                for col in dataset.X.columns:
                    spec_col = feature_specs.get(str(col), {}) if isinstance(feature_specs, Mapping) else {}
                    used_sources.update(str(x) for x in spec_col.get("source_columns", []))
                overlap = sorted(used_sources & set(protocol.zero_support_columns))
                if overlap:
                    raise ResearchProtocolError(f"S04 contract violation: zero-support columns inside features: {overlap[:5]}")
                meta["extra"] = {
                    "zero_support_columns_excluded_count": len(protocol.zero_support_columns),
                    "feature_source_columns_intersect_zero_support": 0,
                }
            elif kind == "s01_mask":
                meta["extra"] = {
                    "structural_exclusion_applied_in_feature_factory": True,
                    "columns": list(spec.get("columns", [])),
                }
            scenarios[sid] = meta
            continue
        if kind == "s03_input_ablation":
            ablated_outer = None
            ablated_inner = None
            target_cols = set()
            if uses_outer:
                pre_raw = outer_prep.raw
                target_cols.update(pre_raw.acquisition_sensitive_encoded_columns)
                target_cols.update(pre_raw.categorical_missing_level_encoded_columns)
                ablated_outer = pre_raw.ablate_acquisition_inputs(clean_outer_df).reset_index(drop=True)
            if needs_inner:
                pre_raw_inner = inner_prep.raw
                target_cols.update(pre_raw_inner.acquisition_sensitive_encoded_columns)
                target_cols.update(pre_raw_inner.categorical_missing_level_encoded_columns)
                ablated_inner = pre_raw_inner.ablate_acquisition_inputs(clean_inner_df).reset_index(drop=True)
            if not target_cols:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": True,
                        "extra": {"input_ablation_target_column_count": 0},
                    }
                )
            else:
                ablation_query = _query_from_frames(ablated_outer, ablated_inner, None)
                identical = _arrays_equal(ablation_query, clean_query)
                observed_acq_cols: set[str] = set()
                if outer_prep is not None:
                    observed_acq_cols.update(getattr(outer_prep.raw, "acquisition_sensitive_encoded_columns", ()))
                if inner_prep is not None:
                    observed_acq_cols.update(getattr(inner_prep.raw, "acquisition_sensitive_encoded_columns", ()))
                meta.update(
                    {
                        "uses_clean_predictions": identical,
                        "feature_matrix_identical_to_clean": identical,
                        "perturbation_applied": not identical,
                        "invariant_required": False,
                        "extra": {
                            "input_ablation_target_column_count": len(target_cols),
                            "input_ablation_target_columns": sorted(target_cols),
                            "acquisition_sensitive_encoded_columns": sorted(observed_acq_cols),
                        },
                    }
                )
                if not identical:
                    queries[sid] = ablation_query
            scenarios[sid] = meta
            continue
        if kind == "s02_thin":
            affected = sorted(affected_tables_map["s02_thin"] & used_tables)
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"retention_percent": int(spec["retention_percent"]), "thin_seed": int(spec["seed"])}
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "invariant_required": True,
                    }
                )
                scenarios[sid] = meta
                continue
            stress_sources = thin_m5_sources(
                val_sources,
                retention_percent=int(spec["retention_percent"]),
                seed=int(spec["seed"]),
                context=f"m8b_validation:{sid}:{rep['fold_obj'].repeat_seed}:{rep['fold_obj'].outer_fold}",
            )
            raw_stress = _build_stressed_raw_frame(
                base_info,
                stress_sources,
                val_ids,
                clean_columns,
                f"m8b:{sid}",
            )
            if raw_stress.equals(clean_raw):
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": False,
                    }
                )
            else:
                outer_stress = outer_prep.transform(raw_stress).reset_index(drop=True) if uses_outer else None
                inner_stress = inner_prep.transform(raw_stress).reset_index(drop=True) if needs_inner else None
                stress_query = _query_from_frames(outer_stress, inner_stress, raw_stress)
                identical = _arrays_equal(stress_query, clean_query)
                if identical:
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    queries[sid] = stress_query
                    meta.update(
                        {
                            "uses_clean_predictions": False,
                            "feature_matrix_identical_to_clean": False,
                            "perturbation_applied": True,
                            "invariant_required": False,
                        }
                    )
            scenarios[sid] = meta
            continue
        if kind == "s05_drop":
            dropped = [str(t) for t in spec.get("dropped_tables", [])]
            affected = sorted(set(dropped) & used_tables)
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"dropped_tables": dropped}
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "invariant_required": True,
                    }
                )
            else:
                stress_sources = empty_supplementary_tables(
                    val_sources,
                    dropped,
                    context=f"m8b_validation:{sid}:{rep['fold_obj'].repeat_seed}:{rep['fold_obj'].outer_fold}",
                )
                raw_stress = _build_stressed_raw_frame(base_info, stress_sources, val_ids, clean_columns, f"m8b:{sid}")
                if raw_stress.equals(clean_raw):
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    outer_stress = outer_prep.transform(raw_stress).reset_index(drop=True) if uses_outer else None
                    inner_stress = inner_prep.transform(raw_stress).reset_index(drop=True) if needs_inner else None
                    stress_query = _query_from_frames(outer_stress, inner_stress, raw_stress)
                    identical = _arrays_equal(stress_query, clean_query)
                    if identical:
                        meta.update(
                            {
                                "uses_clean_predictions": True,
                                "feature_matrix_identical_to_clean": True,
                                "perturbation_applied": False,
                                "invariant_required": False,
                            }
                        )
                    else:
                        queries[sid] = stress_query
                        meta.update(
                            {
                                "uses_clean_predictions": False,
                                "feature_matrix_identical_to_clean": False,
                                "perturbation_applied": True,
                                "invariant_required": False,
                            }
                        )
            scenarios[sid] = meta
            continue
        if kind == "ecog":
            affected = sorted({"ECOG"} & used_tables)
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"ecog_mode": str(spec["mode"])}
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "invariant_required": True,
                    }
                )
            else:
                stress_sources = apply_ecog_policy(
                    val_sources,
                    mode=str(spec["mode"]),
                    seed=0,
                    context=f"m8b_validation:{sid}:{rep['fold_obj'].repeat_seed}:{rep['fold_obj'].outer_fold}",
                )
                raw_stress = _build_stressed_raw_frame(base_info, stress_sources, val_ids, clean_columns, f"m8b:{sid}")
                if raw_stress.equals(clean_raw):
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    outer_stress = outer_prep.transform(raw_stress).reset_index(drop=True) if uses_outer else None
                    inner_stress = inner_prep.transform(raw_stress).reset_index(drop=True) if needs_inner else None
                    stress_query = _query_from_frames(outer_stress, inner_stress, raw_stress)
                    identical = _arrays_equal(stress_query, clean_query)
                    if identical:
                        meta.update(
                            {
                                "uses_clean_predictions": True,
                                "feature_matrix_identical_to_clean": True,
                                "perturbation_applied": False,
                                "invariant_required": False,
                            }
                        )
                    else:
                        queries[sid] = stress_query
                        meta.update(
                            {
                                "uses_clean_predictions": False,
                                "feature_matrix_identical_to_clean": False,
                                "perturbation_applied": True,
                                "invariant_required": False,
                            }
                        )
            scenarios[sid] = meta
            continue
        raise ResearchProtocolError(f"Unsupported robustness scenario kind: {kind}")
    if set(scenarios) != set(protocol.config["validation"]["stage_d"]["scenarios"]) or len(scenarios) != 13:
        raise ResearchProtocolError("Stress case builder did not cover all 13 frozen scenarios")
    summary = {
        "nonclean_case_count": len(queries),
        "scenario_count": len(scenarios),
        "case_shapes": {k: {m: list(np.asarray(v).shape) for m, v in q.items()} for k, q in queries.items()},
        "affected_scenarios": sorted(k for k, v in scenarios.items() if v["perturbation_applied"]),
        "invariant_scenarios": sorted(k for k, v in scenarios.items() if v["uses_clean_predictions"]),
    }
    return queries, scenarios, summary


def _clean_folds_for_phase(config: Mapping[str, Any], phase: str) -> list[tuple[int, int]]:
    val = config["validation"]
    if phase == "stage_b_screen":
        return [(int(val["stage_b"]["repeat_seed"]), int(f)) for f in val["stage_b"]["outer_folds"]]
    return [(int(seed), int(f)) for seed in val["stage_c"]["repeat_seeds"] for f in val["stage_c"]["outer_folds"]]


def _candidate_summary(
    candidate: Mapping[str, Any],
    fold_records: Sequence[Mapping[str, Any]],
    folds: Sequence[tuple[int, int]],
    *,
    stage: str,
    status: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fold_nodes = []
    for rec in sorted(fold_records, key=lambda r: (int(r["repeat_seed"]), int(r["outer_fold"]))):
        node = {
            "repeat_seed": int(rec["repeat_seed"]),
            "outer_fold": int(rec["outer_fold"]),
            "split_fingerprint": str(rec["split_fingerprint"]),
            "status": str(rec.get("fold_status", "COMPLETE")),
        }
        for key in ("c_index", "n_patients", "events", "censored", "comparable_pairs"):
            if key in rec:
                node[key] = rec[key]
        for key in ("runtime_seconds", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "device"):
            if key in rec:
                node[key] = rec[key]
        fold_nodes.append(node)
    out: dict[str, Any] = {
        "candidate_id": candidate["candidate_id"],
        "family": candidate["family"],
        "model_kind": candidate["model_kind"],
        "feature_representation": candidate["feature_representation"],
        "stage": stage,
        "status": status,
        "folds": fold_nodes,
        "fold_count_completed": len([n for n in fold_nodes if n["status"] == "COMPLETE"]),
    }
    if len(fold_nodes) == len(folds) and all(n["status"] == "COMPLETE" for n in fold_nodes):
        score_map = {(int(n["repeat_seed"]), int(n["outer_fold"])): float(n["c_index"]) for n in fold_nodes}
        out["aggregate_metrics"] = aggregate_repeat_means(score_map, folds)
    if extra:
        out.update(dict(extra))
    return out


def _run_stage_bc(
    *,
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    phase: str,
    candidates: Sequence[Mapping[str, Any]],
    checkpoint_root: Path,
    model_root: str | Path | None,
    device: str,
    backend_registry: Mapping[str, Any] | None,
    skip_asset_verification: bool,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None,
    time_budget_seconds: float | None,
    started_at: float,
    refresh: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    folds = _clean_folds_for_phase(config, phase)
    candidate_records: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    resume_counts = {"computed_new_folds": 0, "reused_checkpoints": 0, "pending_fold_count": 0, "budget_stop": False}
    raw_cache: dict = {}
    stage_label = "B" if phase == "stage_b_screen" else "C"
    budget_exhausted = False
    for cand in candidates:
        cid = str(cand["candidate_id"])
        if budget_exhausted:
            candidate_records[cid] = _candidate_summary(
                cand, [], folds, stage=stage_label, status="RESUMABLE_BUDGET_STOP",
                extra={"pending_fold_count": len(folds), "note": "Wall budget reached before candidate start"},
            )
            resume_counts["pending_fold_count"] += len(folds)
            continue
        fold_records: list[dict[str, Any]] = []
        candidate_failed = False
        pending_folds = 0
        for idx, (seed, fold) in enumerate(folds):
            try:
                rep = prepare_fold_representation(protocol, base_store, cand, seed, fold, raw_cache)
                path = _checkpoint_path(checkpoint_root, "clean", cid, seed, fold)
                existing = None
                if not refresh:
                    existing = _load_clean_checkpoint(
                        path,
                        protocol=protocol,
                        candidate=cand,
                        seed=seed,
                        fold=fold,
                        outer_val=rep["outer_val"],
                        expected_fold=rep["expected_fold"],
                    )
                if existing is not None:
                    resume_counts["reused_checkpoints"] += 1
                    rec = {
                        "repeat_seed": seed,
                        "outer_fold": fold,
                        "split_fingerprint": rep["expected_fold"]["fingerprint"],
                        "fold_status": "COMPLETE",
                        "c_index": float(existing["fold_score"]["c_index"]),
                        "n_patients": int(existing["fold_score"]["n_patients"]),
                        "events": int(existing["fold_score"]["events"]),
                        "censored": int(existing["fold_score"]["censored"]),
                        "comparable_pairs": int(existing["fold_score"]["comparable_pairs"]),
                        "runtime_seconds": float(existing.get("resources", {}).get("wall_seconds", 0.0)),
                        "gpu_peak_allocated_bytes": existing.get("resources", {}).get("gpu_peak_allocated_bytes"),
                        "gpu_peak_reserved_bytes": existing.get("resources", {}).get("gpu_peak_reserved_bytes"),
                        "device": str(existing.get("resources", {}).get("device", device)),
                    }
                    fold_records.append(rec)
                    continue
                if time_budget_seconds is not None and (time.perf_counter() - started_at) >= float(time_budget_seconds):
                    budget_exhausted = True
                    pending_folds = len(folds) - idx
                    resume_counts["pending_fold_count"] += pending_folds
                    break
                context, feature_meta = build_adapter_context_for_fold(protocol, cand, rep)
                backend = None
                if backend_registry is not None:
                    backend = backend_registry.get(cid)
                    if backend is None:
                        backend = backend_registry.get(str(cand["model_kind"]))
                adapter = _build_adapter(
                    cand,
                    protocol=protocol,
                    model_root=model_root,
                    device=device,
                    backend=backend,
                    skip_asset_verification=skip_asset_verification,
                    adapter_factory=adapter_factory,
                )
                result = adapter.predict_cases(context)
                pred = np.asarray(result["case_predictions"]["clean"], dtype=float).reshape(-1)
                score = score_predictions_for_fold(
                    pred, rep["outer_val"], rep["expected_fold"], f"{cid}:{seed}:{fold}"
                )
                resources = dict(result.get("resources", {}))
                resources["device"] = str(device)
                adapter_meta = dict(result.get("metadata", {}))
                saved = _save_clean_checkpoint(
                    path,
                    protocol=protocol,
                    candidate=cand,
                    seed=seed,
                    fold=fold,
                    expected_fold=rep["expected_fold"],
                    predictions=pred,
                    fold_score=score,
                    metadata={"feature_metadata": feature_meta, "pseudo_metadata": feature_meta.get("pseudo_target", {})},
                    resources=resources,
                    adapter_metadata=adapter_meta,
                    feature_metadata=feature_meta,
                )
                resume_counts["computed_new_folds"] += 1
                fold_records.append(
                    {
                        "repeat_seed": seed,
                        "outer_fold": fold,
                        "split_fingerprint": rep["expected_fold"]["fingerprint"],
                        "fold_status": "COMPLETE",
                        "c_index": float(score["c_index"]),
                        "n_patients": int(score["n_patients"]),
                        "events": int(score["events"]),
                        "censored": int(score["censored"]),
                        "comparable_pairs": int(score["comparable_pairs"]),
                        "runtime_seconds": float(resources.get("wall_seconds", 0.0)),
                        "gpu_peak_allocated_bytes": resources.get("gpu_peak_allocated_bytes"),
                        "gpu_peak_reserved_bytes": resources.get("gpu_peak_reserved_bytes"),
                        "device": str(device),
                    }
                )
            except ResearchProtocolError:
                raise
            except Exception as exc:
                candidate_failed = True
                failures[cid] = {
                    "candidate_id": cid,
                    "phase": phase,
                    "repeat_seed": int(seed),
                    "outer_fold": int(fold),
                    "error_type": type(exc).__name__,
                    "error": _sanitize_error_message(str(exc)),
                }
                pending_folds = len(folds) - len(fold_records)
                resume_counts["pending_fold_count"] += pending_folds
                break
        if candidate_failed:
            status = "FAILED"
        elif budget_exhausted and pending_folds > 0:
            status = "RESUMABLE_BUDGET_STOP"
        elif len(fold_records) == len(folds):
            status = "PASS"
        else:
            status = "PARTIAL"
        extra_depth = {}
        if pending_folds > 0:
            extra_depth["pending_fold_count"] = pending_folds
        extra_depth["resume_status"] = {
            "computed_new_folds_this_run": resume_counts["computed_new_folds"],
            "reused_checkpoints_this_run": resume_counts["reused_checkpoints"],
        }
        candidate_records[cid] = _candidate_summary(
            cand, fold_records, folds, stage=stage_label, status=status, extra=extra_depth
        )
    resume_status = {
        "phase": phase,
        "fold_order": [[int(s), int(f)] for s, f in folds],
        "computed_new_folds": int(resume_counts["computed_new_folds"]),
        "reused_checkpoints": int(resume_counts["reused_checkpoints"]),
        "pending_fold_count": int(resume_counts["pending_fold_count"]),
        "budget_stop": bool(resume_counts["budget_stop"] or budget_exhausted),
        "runtime_install_or_download_performed": False,
        "test_data_accessed": False,
    }
    aggregate = {
        "stage": stage_label,
        "fold_count": len(folds),
        "candidate_count": len(candidate_records),
        "primary_metric": "mean over repeats of per-repeat mean outer-fold registry C-index",
        "results_are_registry_development_evidence_only": True,
        "confirmation_partition_used": False,
    }
    return candidate_records, failures, {"resume_status": resume_status, "aggregate": aggregate}


def _load_clean_folds_for_stage_d(
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    candidate: Mapping[str, Any],
    folds: Sequence[tuple[int, int]],
    checkpoint_root: Path,
    raw_cache: dict,
) -> dict[tuple[int, int], dict[str, Any]]:
    loaded = {}
    for seed, fold in folds:
        path = _checkpoint_path(checkpoint_root, "clean", candidate["candidate_id"], seed, fold)
        if not path.is_file():
            return {}
        rep = prepare_fold_representation(protocol, base_store, candidate, seed, fold, raw_cache)
        ckpt = _load_clean_checkpoint(
            path,
            protocol=protocol,
            candidate=candidate,
            seed=seed,
            fold=fold,
            outer_val=rep["outer_val"],
            expected_fold=rep["expected_fold"],
        )
        if ckpt is None:
            return {}
        loaded[(int(seed), int(fold))] = {"checkpoint": ckpt, "rep": rep}
    return loaded


def _robustness_checkpoint_path(checkpoint_root: Path, candidate_id: str, seed: int, fold: int) -> Path:
    return checkpoint_root / "checkpoints" / "stage_d" / candidate_id / f"fold_{int(seed)}_{int(fold)}.json"


def _load_robustness_checkpoint(path: Path, protocol: FrozenResearchProtocol, candidate: Mapping[str, Any], seed: int, fold: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != CHECKPOINT_SCHEMA
        or payload.get("phase") != "stage_d"
        or payload.get("config_sha256") != protocol.config_sha
        or payload.get("candidate_id") != candidate["candidate_id"]
        or int(payload.get("repeat_seed", -1)) != int(seed)
        or int(payload.get("outer_fold", -1)) != int(fold)
        or set(payload.get("scenarios", {})) != set(protocol.config["validation"]["stage_d"]["scenarios"])
    ):
        raise ResearchProtocolError(f"Robustness checkpoint identity mismatch: {path.name}")
    return payload


def _compute_s06_subgroup_diagnostics(
    *,
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    data_root: str | Path,
    clean_predictions_by_fold: Mapping[tuple[int, int], np.ndarray],
    folds: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    min_cfg = protocol.m3_config["robustness"]["subgroup_adequacy_minimum"]
    minimums = {
        "n_patients_min": int(min_cfg["n_patients"]),
        "events_min": int(min_cfg["events"]),
        "censored_min": int(min_cfg["censored"]),
        "require_positive_comparable_pairs": bool(min_cfg.get("comparable_pairs_positive", True)),
    }
    compact_base = base_store["compact"]
    if "ecog_baseline" not in compact_base["dataset"].X.columns:
        raise ResearchProtocolError("Compact base missing ecog_baseline for S06 subgroup definitions")
    shared = compact_base["dataset"].X[["ecog_baseline"]].reset_index(drop=True)
    dev_sources = base_store["sources"]
    records, masks = build_s06_subgroup_records(
        development_ids=list(protocol.dev_ids),
        dev_main_source=dev_sources.main_source,
        shared_feature_frame=shared,
        dev_event=np.asarray(dev_sources.targets.event, dtype=int),
        dev_time=np.asarray(dev_sources.targets.time, dtype=float),
        data_root=data_root,
        minimums=minimums,
    )
    id_index = {str(pid): idx for idx, pid in enumerate(protocol.dev_ids)}
    outcomes = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(protocol.dev_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    fold_lookup = {k: np.asarray(protocol.fold_objects[k].validation_ids) for k in folds}
    subgroup_outputs: dict[str, Any] = {}
    for rec in records:
        name = str(rec["subgroup"])
        adequacy = str(rec["adequacy_status"])
        eligible = adequacy == "eligible_for_quantitative_diagnostic"
        mask = np.asarray(masks[name], dtype=bool)
        fold_metrics = []
        values = []
        if eligible:
            for key in folds:
                vals_ids = list(protocol.fold_objects[key].validation_ids)
                sorted_ids = sorted(str(v) for v in vals_ids)
                mask_val = np.asarray([mask[id_index[pid]] for pid in sorted_ids], dtype=bool)
                pred = np.asarray(clean_predictions_by_fold[key], dtype=float).reshape(-1)
                t_val = np.asarray([outcomes[pid][1] for pid in sorted_ids], dtype=float)
                e_val = np.asarray([outcomes[pid][0] for pid in sorted_ids], dtype=int)
                score = subgroup_fold_c_index(pred, t_val, e_val, mask_val)
                score.update({"repeat_seed": int(key[0]), "outer_fold": int(key[1])})
                fold_metrics.append(score)
                if score.get("status") == "computed" and score.get("c_index") is not None:
                    values.append(float(score["c_index"]))
        subgroup_outputs[name] = {
            "subgroup": name,
            "family": rec.get("family"),
            "definition": rec.get("definition"),
            "adequacy_status": adequacy,
            "eligible_for_quantitative_diagnostic": eligible,
            "development_support": {
                "n_patients": int(rec["n_patients"]),
                "events": int(rec["events"]),
                "censored": int(rec["censored"]),
                "comparable_pairs": int(rec["comparable_pairs"]),
            },
            "fold_count": len(fold_metrics),
            "valid_fold_count": len(values),
            "mean_within_fold_subgroup_c_index": float(np.mean(values)) if values else None,
            "fold_metrics": fold_metrics if eligible else [],
            "note": (
                "Registry subgroup proxy only; no pooled raw OOF C-index or clinical trial subgroup claim."
                if eligible
                else "Descriptive-only inadequate subgroup; excluded from quantitative promotion diagnostics."
            ),
        }
    return {
        "status": "PASS",
        "scope": "frozen 974-patient development partition only; confirmation untouched",
        "subgroups": subgroup_outputs,
        "eligible_subgroup_count": sum(1 for v in subgroup_outputs.values() if v["eligible_for_quantitative_diagnostic"]),
        "all_development_only": True,
        "clinical_trial_subgroup_claims": False,
    }


def _run_stage_d(
    *,
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    candidates: Sequence[Mapping[str, Any]],
    checkpoint_root: Path,
    model_root: str | Path | None,
    device: str,
    backend_registry: Mapping[str, Any] | None,
    skip_asset_verification: bool,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None,
    time_budget_seconds: float | None,
    started_at: float,
    refresh: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    folds = _clean_folds_for_phase(config, "stage_c_validation")
    scenarios_list = list(config["validation"]["stage_d"]["scenarios"])
    candidate_records: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    counts = {"computed_new_folds": 0, "reused_checkpoints": 0, "pending_fold_count": 0, "budget_stop": False}
    raw_cache: dict = {}
    budget_exhausted = False
    for cand in candidates:
        cid = str(cand["candidate_id"])
        if budget_exhausted:
            candidate_records[cid] = {
                "candidate_id": cid,
                "status": "RESUMABLE_BUDGET_STOP",
                "stage": "D",
                "scenarios": {},
                "note": "Wall budget reached before candidate start",
            }
            counts["pending_fold_count"] += len(folds)
            continue
        try:
            clean_loaded = _load_clean_folds_for_stage_d(protocol, base_store, cand, folds, checkpoint_root, raw_cache)
        except ResearchProtocolError:
            raise
        except Exception as exc:
            failures[cid] = {"candidate_id": cid, "phase": "stage_d_robustness", "error_type": type(exc).__name__, "error": _sanitize_error_message(str(exc))}
            candidate_records[cid] = {"candidate_id": cid, "status": "FAILED", "stage": "D", "scenarios": {}, "error": failures[cid]["error"]}
            continue
        if len(clean_loaded) != len(folds):
            candidate_records[cid] = {
                "candidate_id": cid,
                "status": "NOT_READY_FOR_ROBUSTNESS",
                "stage": "D",
                "scenarios": {},
                "clean_folds_complete": 0,
                "required_clean_folds": len(folds),
                "note": "Stage C clean 15-fold checkpoints incomplete; robustness stage not executed (no clean fitting performed in Stage D).",
            }
            counts["pending_fold_count"] += len(folds) - len(clean_loaded)
            continue
        clean_folds_records = []
        clean_predictions_by_fold = {}
        clean_scores_by_fold = {}
        for key in folds:
            ckpt = clean_loaded[key]["checkpoint"]
            clean_predictions_by_fold[key] = np.asarray(ckpt["predictions"], dtype=float)
            clean_scores_by_fold[key] = dict(ckpt["fold_score"])
            rec = {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": clean_loaded[key]["rep"]["expected_fold"]["fingerprint"],
                "fold_status": "COMPLETE",
                **{k: ckpt["fold_score"][k] for k in ("c_index", "n_patients", "events", "censored", "comparable_pairs")},
            }
            clean_folds_records.append(rec)
        scenario_folds: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scenarios_list}
        scenario_flags: dict[str, dict[str, bool]] = {
            sid: {"all_identical": True, "all_clean": True, "all_refit": True} for sid in scenarios_list
        }
        for seed, fold in folds:
            key = (int(seed), int(fold))
            clean_ckpt = clean_loaded[key]["checkpoint"]
            clean_rep = clean_loaded[key]["rep"]
            rob_path = _robustness_checkpoint_path(checkpoint_root, cid, seed, fold)
            rob = None
            if not refresh:
                rob = _load_robustness_checkpoint(rob_path, protocol, cand, seed, fold)
            if rob is None:
                if time_budget_seconds is not None and (time.perf_counter() - started_at) >= float(time_budget_seconds):
                    budget_exhausted = True
                    counts["budget_stop"] = True
                    remaining = len(folds) - folds.index((seed, fold))
                    counts["pending_fold_count"] += remaining
                    break
                try:
                    stress_queries, scenario_meta, stress_summary = build_stress_queries_for_fold(
                        base_store["sources"], protocol, cand, clean_rep
                    )
                    context, feature_meta = build_adapter_context_for_fold(
                        protocol, cand, clean_rep, queries_extra=stress_queries
                    )
                    backend = None
                    if backend_registry is not None:
                        backend = backend_registry.get(cid)
                        if backend is None:
                            backend = backend_registry.get(str(cand["model_kind"]))
                    adapter = _build_adapter(
                        cand,
                        protocol=protocol,
                        model_root=model_root,
                        device=device,
                        backend=backend,
                        skip_asset_verification=skip_asset_verification,
                        adapter_factory=adapter_factory,
                    )
                    result = adapter.predict_cases(context)
                    preds_by_case = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in result["case_predictions"].items()}
                    clean_refit = preds_by_case["clean"]
                    clean_refit_diff = float(np.max(np.abs(clean_refit - clean_predictions_by_fold[key])))
                    if clean_refit_diff > CLEAN_REFIT_TOLERANCE:
                        raise ResearchProtocolError(
                            f"Robustness clean refit differs from saved clean predictions by {clean_refit_diff} > {CLEAN_REFIT_TOLERANCE}"
                        )
                    scenario_payload: dict[str, Any] = {}
                    for sid in scenarios_list:
                        meta = scenario_meta[sid]
                        if meta["uses_clean_predictions"]:
                            pred = clean_predictions_by_fold[key]
                        else:
                            if sid not in preds_by_case:
                                raise ResearchProtocolError(f"{cid}:{sid}: stressed case prediction missing")
                            pred = preds_by_case[sid]
                        score = score_predictions_for_fold(
                            pred, clean_rep["outer_val"], clean_rep["expected_fold"], f"{cid}:robust:{sid}:{seed}:{fold}"
                        )
                        identical = bool(np.array_equal(pred, clean_predictions_by_fold[key]))
                        scenario_payload[sid] = {
                            "status": "COMPLETE",
                            "scenario_id": sid,
                            "repeat_seed": int(seed),
                            "outer_fold": int(fold),
                            "split_fingerprint": clean_rep["expected_fold"]["fingerprint"],
                            "clean_c_index": float(clean_scores_by_fold[key]["c_index"]),
                            "c_index": float(score["c_index"]),
                            "delta_stressed_minus_clean": float(score["c_index"] - clean_scores_by_fold[key]["c_index"]),
                            "n_patients": int(score["n_patients"]),
                            "events": int(score["events"]),
                            "censored": int(score["censored"]),
                            "comparable_pairs": int(score["comparable_pairs"]),
                            "predictions_identical_to_clean": identical,
                            "uses_clean_predictions": bool(meta["uses_clean_predictions"]),
                            "feature_matrix_identical_to_clean": bool(meta["feature_matrix_identical_to_clean"]),
                            "perturbation_applied": bool(meta["perturbation_applied"]),
                            "invariant_required": bool(meta["invariant_required"]),
                            "affected_source_tables_used_by_features": list(meta["affected_source_tables_used_by_features"]),
                            "extra": dict(meta["extra"]),
                            "outcomes_unchanged": True,
                            "clean_fitted_pipeline_reused": True,
                            "preprocessing_refit_on_stress": False,
                            "max_abs_prediction_diff_vs_clean": 0.0 if meta["uses_clean_predictions"] else float(np.max(np.abs(pred - clean_predictions_by_fold[key]))),
                        }
                    rob = {
                        "schema_version": CHECKPOINT_SCHEMA,
                        "phase": "stage_d",
                        "private_patient_level_predictions": True,
                        "must_never_be_committed_or_published": True,
                        "config_sha256": protocol.config_sha,
                        "candidate_id": cid,
                        "repeat_seed": int(seed),
                        "outer_fold": int(fold),
                        "split_fingerprint": clean_rep["expected_fold"]["fingerprint"],
                        "clean_refit_max_abs_diff": clean_refit_diff,
                        "scenario_predictions": {sid: np.asarray(preds_by_case[sid] if not scenario_meta[sid]["uses_clean_predictions"] else clean_predictions_by_fold[key], dtype=float).tolist() for sid in scenarios_list},
                        "scenarios": scenario_payload,
                        "stress_summary": stress_summary,
                        "resources": dict(result.get("resources", {})),
                        "feature_metadata": feature_meta,
                    }
                    _atomic_write_json(rob_path, rob)
                    counts["computed_new_folds"] += 1
                except ResearchProtocolError:
                    raise
                except Exception as exc:
                    failures[cid] = {
                        "candidate_id": cid,
                        "phase": "stage_d_robustness",
                        "repeat_seed": int(seed),
                        "outer_fold": int(fold),
                        "error_type": type(exc).__name__,
                        "error": _sanitize_error_message(str(exc)),
                    }
                    break
            else:
                counts["reused_checkpoints"] += 1
            for sid in scenarios_list:
                sc = rob["scenarios"][sid]
                scenario_folds[sid].append(sc)
                flags = scenario_flags[sid]
                flags["all_identical"] = flags["all_identical"] and (sc["invariant_required"] is False or sc["predictions_identical_to_clean"] is True)
                flags["all_clean"] = flags["all_clean"] and bool(sc["outcomes_unchanged"]) and bool(sc["clean_fitted_pipeline_reused"]) and bool(sc["preprocessing_refit_on_stress"] is False)
        if cid in failures:
            candidate_records[cid] = {"candidate_id": cid, "status": "FAILED", "stage": "D", "scenarios": {}, "fold_count_completed": sum(1 for sid in scenarios_list for _ in [0])}
            continue
        if budget_exhausted:
            candidate_records[cid] = {
                "candidate_id": cid,
                "status": "RESUMABLE_BUDGET_STOP",
                "stage": "D",
                "scenarios": {},
                "fold_count_completed": {sid: len(scenario_folds[sid]) for sid in scenarios_list},
            }
            continue
        scenarios_output: dict[str, Any] = {}
        scenario_means = {}
        for sid in scenarios_list:
            rows = scenario_folds[sid]
            if len(rows) != len(folds):
                raise ResearchProtocolError(f"{cid}:{sid}: expected {len(folds)} folds, got {len(rows)}")
            c_scores = {(int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"]) for r in rows}
            agg = aggregate_repeat_means(c_scores, folds)
            scenario_means[sid] = float(agg["primary_mean_outer_fold_c_index"])
            scenarios_output[sid] = {
                "scenario_id": sid,
                "status": "PASS",
                "fold_count": len(rows),
                "folds": [
                    {
                        "repeat_seed": int(r["repeat_seed"]),
                        "outer_fold": int(r["outer_fold"]),
                        "split_fingerprint": str(r["split_fingerprint"]),
                        "status": "COMPLETE",
                        "c_index": float(r["c_index"]),
                        "n_patients": int(r["n_patients"]),
                        "events": int(r["events"]),
                        "censored": int(r["censored"]),
                        "comparable_pairs": int(r["comparable_pairs"]),
                    }
                    for r in sorted(rows, key=lambda x: (int(x["repeat_seed"]), int(x["outer_fold"])))
                ],
                "aggregate_metrics": agg,
                "mean_outer_fold_c_index": float(agg["primary_mean_outer_fold_c_index"]),
                "all_folds_predictions_identical_to_clean": bool(scenario_flags[sid]["all_identical"]),
                "all_folds_clean_flags_valid": bool(scenario_flags[sid]["all_clean"]),
                "outcomes_unchanged": True,
                "clean_fitted_pipeline_reused": True,
                "preprocessing_refit_on_stress": False,
            }
        worst_sid = min(scenarios_list, key=lambda s: (scenario_means[s], s))
        clean_score_map = {(int(k[0]), int(k[1])): float(v["c_index"]) for k, v in clean_scores_by_fold.items()}
        clean_agg = aggregate_repeat_means(clean_score_map, folds)
        try:
            s06 = _compute_s06_subgroup_diagnostics(
                protocol=protocol,
                base_store=base_store,
                data_root=data_root,
                clean_predictions_by_fold=clean_predictions_by_fold,
                folds=folds,
            )
        except Exception as exc:
            s06 = {"status": "FAILED", "error_type": type(exc).__name__, "error": _sanitize_error_message(str(exc))}
        candidate_records[cid] = {
            "candidate_id": cid,
            "family": cand["family"],
            "model_kind": cand["model_kind"],
            "stage": "D",
            "status": "PASS",
            "folds": clean_folds_records,
            "aggregate_metrics": {
                "clean_primary_mean_outer_fold_c_index": float(clean_agg["primary_mean_outer_fold_c_index"]),
                "mean_stressed_primary_mean": float(np.mean([scenario_means[s] for s in scenarios_list])),
                "worst_stressed_primary_mean": float(scenario_means[worst_sid]),
                "worst_stress_scenario": worst_sid,
                "best_stressed_primary_mean": float(max(scenario_means.values())),
                "best_stress_scenario": max(scenarios_list, key=lambda s: (scenario_means[s], s)),
                "clean_reference_exact": clean_agg,
                "scenario_means": {s: float(scenario_means[s]) for s in scenarios_list},
            },
            "scenarios": scenarios_output,
            "s06_subgroup_diagnostics": s06,
            "training_reference_cross_fitting": {
                "status": "PREPARED_TOOLING_AVAILABLE_NOT_EXECUTED_BY_DEFAULT",
                "query_own_outcome_never_in_context": True,
                "function": "compute_cross_fitted_training_references_for_fold",
                "note": "Opt-in cross-fitted training reference predictions for later ensemble integration; M9 weight optimization remains out of scope.",
            },
        }
    resume_status = {
        "phase": "stage_d_robustness",
        "fold_order": [[int(s), int(f)] for s, f in folds],
        "computed_new_folds": int(counts["computed_new_folds"]),
        "reused_checkpoints": int(counts["reused_checkpoints"]),
        "pending_fold_count": int(counts["pending_fold_count"]),
        "budget_stop": bool(budget_exhausted),
        "runtime_install_or_download_performed": False,
        "test_data_accessed": False,
    }
    aggregate = {
        "stage": "D",
        "scenario_count": len(scenarios_list),
        "clean_fold_count_expected": len(folds),
        "candidate_count": len(candidate_records),
        "results_are_registry_robustness_proxies_only": True,
        "confirmation_partition_used": False,
        "m9_ensemble_weight_optimization_performed": False,
    }
    return candidate_records, failures, {"resume_status": resume_status, "aggregate": aggregate}


def run_research_phase(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    m3_config_raw_text: str,
    m3_manifest_raw_text: str,
    robustness_protocol_raw_text: str,
    m2_feature_audit_csv_text: str,
    phase: str,
    checkpoint_root: str | Path,
    model_root: str | Path | None = None,
    device: str = "cuda",
    candidate_ids: Sequence[str] | None = None,
    backend_registry: Mapping[str, Any] | None = None,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    skip_asset_verification: bool = False,
    refresh: bool = False,
    time_budget_seconds: float | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = load_frozen_research_protocol(
        data_root=data_root,
        config=config,
        config_sha=config_sha,
        m3_config_raw_text=m3_config_raw_text,
        m3_manifest_raw_text=m3_manifest_raw_text,
        robustness_protocol_raw_text=robustness_protocol_raw_text,
        m2_feature_audit_csv_text=m2_feature_audit_csv_text,
    )
    if phase not in config["gpu_runtime"]["notebook_phase_options"]:
        raise ResearchProtocolError(f"Unsupported M8B research phase: {phase}")
    candidates = select_stage_candidates(config, phase)
    if candidate_ids is not None:
        requested = [str(x) for x in candidate_ids]
        allowed = {c["candidate_id"] for c in candidates}
        bad = [cid for cid in requested if cid not in allowed]
        if bad:
            raise ResearchProtocolError(f"Candidate IDs not predeclared for {phase}: {bad}")
        candidates = [c for c in candidates if c["candidate_id"] in set(requested)]
    if not candidates:
        raise ResearchProtocolError(f"No predeclared candidates available for {phase}")
    base_store = load_training_only_feature_bases(protocol, data_root)
    ckpt_root = Path(checkpoint_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    checkpoint_fps = _verify_candidate_checkpoints(
        protocol,
        candidates,
        model_root=model_root,
        skip_asset_verification=skip_asset_verification,
        backend_registry=backend_registry,
    )
    if phase in {"stage_b_screen", "stage_c_validation"}:
        candidate_records, failures, metainfo = _run_stage_bc(
            protocol=protocol,
            base_store=base_store,
            data_root=data_root,
            config=config,
            config_sha=config_sha,
            phase=phase,
            candidates=candidates,
            checkpoint_root=ckpt_root,
            model_root=model_root,
            device=device,
            backend_registry=backend_registry,
            skip_asset_verification=skip_asset_verification,
            adapter_factory=adapter_factory,
            time_budget_seconds=time_budget_seconds,
            started_at=started,
            refresh=refresh,
        )
    else:
        candidate_records, failures, metainfo = _run_stage_d(
            protocol=protocol,
            base_store=base_store,
            data_root=data_root,
            config=config,
            config_sha=config_sha,
            candidates=candidates,
            checkpoint_root=ckpt_root,
            model_root=model_root,
            device=device,
            backend_registry=backend_registry,
            skip_asset_verification=skip_asset_verification,
            adapter_factory=adapter_factory,
            time_budget_seconds=time_budget_seconds,
            started_at=started,
            refresh=refresh,
        )
    resume_status = metainfo["resume_status"]
    phase_ok = all(rec.get("status") == "PASS" for rec in candidate_records.values())
    if resume_status.get("budget_stop"):
        phase_status = "RESUMABLE_BUDGET_STOP"
    elif failures or not phase_ok:
        phase_status = "PARTIAL"
    else:
        phase_status = "PASS"
    failures_payload = dict(failures)
    for cid, rec in candidate_records.items():
        if rec.get("status") not in {"PASS"}:
            failures_payload.setdefault(
                cid,
                {
                    "candidate_id": cid,
                    "phase": phase,
                    "error_type": "CandidateIncomplete",
                    "error": f"status={rec.get('status')}",
                },
            )
    return {
        "bundle_type": "research_campaign",
        "campaign_phase": phase,
        "candidates": candidate_records,
        "failures": failures_payload,
        "resume_status": resume_status,
        "aggregate_metrics": metainfo["aggregate"],
        "checkpoint_fingerprints": checkpoint_fps,
        "blocked_models": {
            family: dict(config["model_compliance"].get(family, {}))
            for family in ("tabpfn_3_5", "tabpfn_v2_fallback", "tabfm", "tabdpt")
        },
        "private_oof_manifest": {},
        "phase_status": phase_status,
        "budget": {
            "time_budget_seconds": time_budget_seconds,
            "wall_seconds_used": float(time.perf_counter() - started),
            "conservative_stage_cap_seconds": int(config["gpu_runtime"]["target_conservative_stage_wall_seconds"]),
        },
        "notes": [
            "Frozen 974-patient development partition, 15 outer folds; confirmation 172 untouched.",
            "Hidden test inputs were never accessed by the research protocol.",
            "Public result bundle contains aggregate metrics only; private patient-level checkpoints stay in checkpoint_root.",
            "Outer-validation outcomes only score locked predictions; no outcome-based tuning.",
        ],
    }


def compute_cross_fitted_training_references_for_fold(
    *,
    protocol: FrozenResearchProtocol,
    base_store: Mapping[str, Any],
    candidate: Mapping[str, Any],
    seed: int,
    fold: int,
    model_root: str | Path | None = None,
    device: str = "cuda",
    backend: Any = None,
    skip_asset_verification: bool = False,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Leakage-safe cross-fitted training reference predictions (Phase 4 tooling).

    For each frozen inner fold of the outer-training partition, fits a fresh
    inner-training-only pipeline and predicts that inner validation fold. The
    query fold's outcomes are never present in model context, fine-tuning,
    early stopping or calibration. Used only for later ensemble integration
    preparation; M9 weight optimization is not performed.
    """

    base_key = _base_rep_name(candidate)
    base_info = base_store[base_key]
    fold_obj, outer_train, outer_val, train_ids, val_ids = _fold_partitions(protocol, base_info, seed, fold)
    inner_folds = sorted(fold_obj.inner_folds, key=lambda item: int(item.inner_fold))
    if len(inner_folds) < 2:
        raise ResearchProtocolError("Cross-fitted training references require frozen inner folds")
    refs: dict[str, float] = {}
    metadata: dict[str, Any] = {
        "candidate_id": candidate["candidate_id"],
        "repeat_seed": int(seed),
        "outer_fold": int(fold),
        "inner_fold_count": len(inner_folds),
        "query_own_outcome_in_context": False,
        "preprocessing_fit_on_inner_training_only": True,
        "split_fingerprint": protocol.expected_folds[(int(seed), int(fold))]["fingerprint"],
    }
    for inner in inner_folds:
        inner_train_ids = sorted(str(v) for v in inner.training_ids)
        inner_val_ids = sorted(str(v) for v in inner.validation_ids)
        inner_train_part, inner_val_part = split_fold_partition(outer_train, inner_train_ids, inner_val_ids)
        protected = sorted(set(inner_val_ids) | set(val_ids) | set(protocol.confirm_ids))
        prep_cfg = _make_preprocessing_config(protocol.config)
        pre = M5ClinicalPreprocessor(
            base_info["kinds"],
            list(base_info["dataset"].X.columns),
            config=prep_cfg,
            feature_blocks=base_info["dataset"].manifest["feature_blocks"],
            acquisition_sensitive_raw_features=base_info["dataset"].manifest["acquisition_sensitive_features"],
            acquisition_restricted=True,
        )
        guard = FoldIsolationGuard(inner_train_part.alignment.patient_ids, protected_ids=protected, stage=f"m8b:cref:{base_key}:{seed}:{fold}:{inner.inner_fold}")
        guarded = GuardedM5Preprocessor(pre, guard)
        guarded.fit(inner_train_part)
        train_X = guarded.transform(inner_train_part.X).reset_index(drop=True)
        val_X = guarded.transform(inner_val_part.X).reset_index(drop=True)
        tau_train = np.asarray(inner_train_part.targets.time, dtype=float) - 99.0
        event_train = np.asarray(inner_train_part.targets.event, dtype=int)
        pseudo = None
        if candidate.get("pseudo_horizon_days") is not None:
            built = build_candidate_pseudo_targets(
                tau_train,
                event_train,
                float(candidate["pseudo_horizon_days"]),
                protocol.config["pseudo_observation_adaptation"]["support_policy"],
            )
            pseudo = np.asarray(built["pseudo"], dtype=float)
        query_cases: dict[str, Any] = {"clean": {"X": val_X.to_numpy(dtype=np.float32)}}
        full_info: dict[str, Any] = {
            "X": train_X.to_numpy(dtype=np.float32),
            "y_pseudo": pseudo,
            "time": tau_train,
            "event": event_train,
            "presence": None,
        }
        native_info = None
        if str(candidate["model_kind"]) == "native_discrete_time":
            raw_names = guarded.raw.encoded_feature_names
            layout = build_block_layout(raw_names, base_info["feature_blocks"], list(base_info["dataset"].X.columns))
            native_info = layout
            full_info["presence"] = compute_block_presence_masks(inner_train_part.X, base_info["feature_blocks"], layout["block_names"])
            query_cases["clean"]["presence"] = compute_block_presence_masks(inner_val_part.X, base_info["feature_blocks"], layout["block_names"])
        inner_context: dict[str, Any] | None = None
        if _needs_inner_partition(candidate):
            rng = np.random.default_rng(int(seed) * 1000003 + int(fold) * 1009 + int(inner.inner_fold))
            n_inner = len(inner_train_ids)
            perm = rng.permutation(n_inner)
            sub_train_ids = sorted(inner_train_ids[i] for i in perm[: max(2, int(0.8 * n_inner))])
            sub_val_ids = sorted(inner_train_ids[i] for i in perm[max(2, int(0.8 * n_inner)) :])
            sub_train_part, sub_val_part = split_fold_partition(inner_train_part, sub_train_ids, sub_val_ids)
            sub_prep = M5ClinicalPreprocessor(
                base_info["kinds"],
                list(base_info["dataset"].X.columns),
                config=prep_cfg,
                feature_blocks=base_info["dataset"].manifest["feature_blocks"],
                acquisition_sensitive_raw_features=base_info["dataset"].manifest["acquisition_sensitive_features"],
                acquisition_restricted=True,
            )
            sub_guard = FoldIsolationGuard(
                sub_train_part.alignment.patient_ids,
                protected_ids=sorted(set(sub_val_ids) | set(inner_val_ids) | set(val_ids) | set(protocol.confirm_ids)),
                stage=f"m8b:cref:sub:{base_key}:{seed}:{fold}:{inner.inner_fold}",
            )
            sub_guarded = GuardedM5Preprocessor(sub_prep, sub_guard)
            sub_guarded.fit(sub_train_part)
            sub_train_X = sub_guarded.transform(sub_train_part.X).reset_index(drop=True)
            sub_val_X = sub_guarded.transform(sub_val_part.X).reset_index(drop=True)
            query_X_inner = sub_guarded.transform(inner_val_part.X).reset_index(drop=True)
            sub_tau = np.asarray(sub_train_part.targets.time, dtype=float) - 99.0
            sub_event = np.asarray(sub_train_part.targets.event, dtype=int)
            sub_pseudo = None
            if candidate.get("pseudo_horizon_days") is not None:
                sub_built = build_candidate_pseudo_targets(
                    sub_tau,
                    sub_event,
                    float(candidate["pseudo_horizon_days"]),
                    protocol.config["pseudo_observation_adaptation"]["support_policy"],
                )
                sub_pseudo = np.asarray(sub_built["pseudo"], dtype=float)
            if candidate.get("pseudo_horizon_days") is not None:
                all_pseudo_built = build_candidate_pseudo_targets(
                    tau_train,
                    event_train,
                    float(candidate["pseudo_horizon_days"]),
                    protocol.config["pseudo_observation_adaptation"]["support_policy"],
                )
                all_pseudo = np.asarray(all_pseudo_built["pseudo"], dtype=float)
                id_map = {str(pid): i for i, pid in enumerate(inner_train_part.alignment.patient_ids)}
                sub_val_pseudo = np.asarray([all_pseudo[id_map[str(pid)]] for pid in sub_val_part.alignment.patient_ids], dtype=float)
            else:
                sub_val_pseudo = None
            inner_context = {
                "X": sub_train_X.to_numpy(dtype=np.float32),
                "y_pseudo": sub_pseudo,
                "time": sub_tau,
                "event": sub_event,
            }
            inner_val_context = {
                "X": sub_val_X.to_numpy(dtype=np.float32),
                "y_pseudo": sub_val_pseudo,
                "time": np.asarray(sub_val_part.targets.time, dtype=float) - 99.0,
                "event": np.asarray(sub_val_part.targets.event, dtype=int),
            }
            if _uses_outer_preprocessor(candidate):
                query_cases["clean"]["X"] = val_X.to_numpy(dtype=np.float32)
                query_cases["clean"]["X_inner"] = query_X_inner.to_numpy(dtype=np.float32)
            else:
                query_cases["clean"]["X"] = query_X_inner.to_numpy(dtype=np.float32)
                query_cases["clean"]["X_inner"] = query_X_inner.to_numpy(dtype=np.float32)
        context: dict[str, Any] = {
            "candidate": dict(candidate),
            "config": dict(protocol.config),
            "full_train": full_info,
            "queries": query_cases,
        }
        if inner_context is not None:
            context["inner_train"] = inner_context
            context["inner_val"] = inner_val_context
        if native_info is not None:
            context["feature_block_layout"] = native_info
        adapter = _build_adapter(
            candidate,
            protocol=protocol,
            model_root=model_root,
            device=device,
            backend=backend,
            skip_asset_verification=skip_asset_verification,
            adapter_factory=adapter_factory,
        )
        pred = np.asarray(adapter.predict_cases(context)["case_predictions"]["clean"], dtype=float).reshape(-1)
        if len(pred) != len(inner_val_ids) or not bool(np.isfinite(pred).all()):
            raise ResearchProtocolError("Cross-fitted training reference prediction invalid")
        for pid, val in zip(inner_val_ids, pred):
            refs[str(pid)] = float(val)
    if len(refs) != len(train_ids):
        raise ResearchProtocolError(
            f"Cross-fitted training references do not cover outer-training partition: {len(refs)} != {len(train_ids)}"
        )
    return {
        "predictions_by_id": refs,
        "metadata": metadata,
    }
