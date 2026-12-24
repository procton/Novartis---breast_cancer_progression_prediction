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
    validate_gpu_memory_measurement_resources,
    verify_candidate_asset_files,
)
from novartis_pfs.m8b.analysis import (
    aggregate_repeat_means,
    fold_spearman_complementarity,
    spearman_correlation,
    subgroup_fold_c_index,
)
from novartis_pfs.m8b.config import select_stage_candidates
from novartis_pfs.m8b.results import payload_digest, verify_payload_against_local_config, verify_result_bundle_file
from novartis_pfs.m8b.native_survival import (
    build_block_layout,
    compute_block_presence_masks,
)
from novartis_pfs.m8b.targets import (
    add_one_validation_pseudo_targets,
    build_candidate_pseudo_targets,
)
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


class CleanReproductionError(ResearchProtocolError):
    """Stage D deterministic clean refit did not reproduce accepted clean predictions."""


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
    runtime_profile_id: str
    runtime_profile_version: str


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
        runtime_profile_id=str(config["gpu_runtime_dependencies"]["runtime_profile_id"]),
        runtime_profile_version=str(config["gpu_runtime_dependencies"]["runtime_profile_version"]),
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
    """Strict partition-local pseudo-targets.

    - Outer-training targets use only complete outer-training outcomes and are
      reserved for models legitimately fitted on the complete outer-training
      partition (e.g. zero-shot in-context models).
    - Inner-training targets use only inner-training outcomes.
    - Each inner-validation target is constructed independently from the
      frozen inner-training reference via the add-one estimator.
    - Outer-validation outcomes are never accessed here.
    """

    horizon = candidate.get("pseudo_horizon_days")
    if horizon is None:
        return {"applied": False}
    policy = config["pseudo_observation_adaptation"]["support_policy"]
    outer_train = rep["outer_train"]
    tau_outer = np.asarray(outer_train.targets.time, dtype=float) - 99.0
    event_outer = np.asarray(outer_train.targets.event, dtype=int)
    outer_build = build_candidate_pseudo_targets(tau_outer, event_outer, float(horizon), policy)
    outer_pseudo = np.asarray(outer_build["pseudo"], dtype=float)
    output: dict[str, Any] = {
        "applied": True,
        "horizon_days": float(horizon),
        "support": outer_build["support"],
        "pseudo_summary": outer_build["pseudo_summary"],
        "full": outer_pseudo,
        "outer_ids": [str(pid) for pid in outer_train.alignment.patient_ids],
        "outer_training_source": "complete_outer_training_outcomes_only",
        "outer_validation_outcomes_used": False,
    }
    if rep.get("inner") is not None:
        inner = rep["inner"]
        tau_inner_train = np.asarray(inner["inner_train"].targets.time, dtype=float) - 99.0
        event_inner_train = np.asarray(inner["inner_train"].targets.event, dtype=int)
        tau_inner_val = np.asarray(inner["inner_val"].targets.time, dtype=float) - 99.0
        event_inner_val = np.asarray(inner["inner_val"].targets.event, dtype=int)
        inner_train_build = build_candidate_pseudo_targets(
            tau_inner_train, event_inner_train, float(horizon), policy
        )
        inner_val_build = add_one_validation_pseudo_targets(
            tau_inner_train,
            event_inner_train,
            tau_inner_val,
            event_inner_val,
            float(horizon),
            policy,
        )
        output.update(
            {
                "inner_train": np.asarray(inner_train_build["pseudo"], dtype=float),
                "inner_val": np.asarray(inner_val_build["pseudo"], dtype=float),
                "inner_train_support": inner_train_build["support"],
                "inner_train_pseudo_summary": inner_train_build["pseudo_summary"],
                "inner_val_support": inner_val_build["support"],
                "inner_val_pseudo_summary": inner_val_build["pseudo_summary"],
                "inner_val_formula": inner_val_build["formula"],
                "inner_training_source": "inner_training_outcomes_only",
                "inner_val_training_reference_source": "frozen_inner_training_only_add_one",
                "inner_validation_uses_other_validation_outcomes": False,
            }
        )
    return output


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
        "pseudo_target": {
            k: v
            for k, v in pseudo.items()
            if k in {
                "applied", "horizon_days", "support", "pseudo_summary",
                "outer_training_source", "outer_validation_outcomes_used",
                "inner_train_support", "inner_train_pseudo_summary",
                "inner_val_support", "inner_val_pseudo_summary", "inner_val_formula",
                "inner_training_source", "inner_val_training_reference_source",
                "inner_validation_uses_other_validation_outcomes",
            }
        },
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


def _assert_checkpoint_runtime_profile(
    payload: Mapping[str, Any],
    protocol: FrozenResearchProtocol,
    *,
    label: str,
) -> None:
    expected_id = protocol.runtime_profile_id
    expected_version = protocol.runtime_profile_version
    observed_id = payload.get("runtime_profile_id")
    observed_version = payload.get("runtime_profile_version")
    if observed_id != expected_id or str(observed_version) != expected_version:
        raise ResearchProtocolError(
            f"Incompatible research checkpoint runtime profile ({label}): expected "
            f"{expected_id!r} v{expected_version}, found {observed_id!r} v{observed_version!r}. "
            "Research checkpoints from incompatible runtime profiles are invalidated and must be recomputed."
        )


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
    _assert_checkpoint_runtime_profile(payload, protocol, label=path.name)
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
        "runtime_profile_id": protocol.runtime_profile_id,
        "runtime_profile_version": protocol.runtime_profile_version,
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


_FOLD_RESOURCE_KEYS = (
    "runtime_seconds",
    "total_wall_seconds",
    "wall_seconds",
    "model_loading_seconds",
    "fit_seconds",
    "inference_seconds",
    "release_seconds",
    "timing_measurement_status",
    "timing_limitations",
    "fit_count",
    "predict_call_count",
    "lifecycle",
    "gpu_memory_measurement_status",
    "gpu_memory_measurement_method",
    "gpu_memory_measurement_scope",
    "gpu_peak_allocated_bytes",
    "gpu_peak_reserved_bytes",
    "gpu_peak_device_used_bytes",
    "gpu_peak_device_used_delta_bytes",
    "gpu_device_total_memory_bytes",
    "gpu_device_baseline_used_bytes",
    "gpu_poll_samples",
    "gpu_poll_interval_seconds",
    "gpu_memory_measurement_limitations",
    "device",
    "checkpoint_reused",
)


def _resource_fold_fields(resources: Mapping[str, Any] | None, device: str) -> dict[str, Any]:
    res = dict(resources or {})
    out: dict[str, Any] = {}
    for key in _FOLD_RESOURCE_KEYS:
        if key in res:
            out[key] = res[key]
    if "runtime_seconds" not in out:
        out["runtime_seconds"] = float(res.get("wall_seconds", res.get("total_wall_seconds", 0.0)) or 0.0)
    if "total_wall_seconds" not in out:
        out["total_wall_seconds"] = float(res.get("total_wall_seconds", res.get("wall_seconds", out["runtime_seconds"])) or 0.0)
    if "lifecycle" in out and isinstance(out["lifecycle"], Mapping):
        out["lifecycle"] = dict(out["lifecycle"])
    out["device"] = str(res.get("device", device))
    return out


def _summarize_fold_resources(fold_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in fold_records if isinstance(r, Mapping) and ("runtime_seconds" in r or "gpu_memory_measurement_status" in r)]
    def _vals(key: str) -> list[float]:
        vals = []
        for r in rows:
            v = r.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v)):
                vals.append(float(v))
        return vals
    def _max_int(key: str) -> int | None:
        vals = [int(v) for v in _vals(key)]
        return max(vals) if vals else None
    def _set_str(key: str):
        return sorted({str(r[key]) for r in rows if r.get(key) not in (None, "")})
    walls = _vals("total_wall_seconds") or _vals("runtime_seconds")
    return {
        "fold_count_with_resource_telemetry": len(rows),
        "total_wall_seconds_sum": float(sum(walls)) if walls else None,
        "mean_wall_seconds": float(np.mean(walls)) if walls else None,
        "max_wall_seconds": float(max(walls)) if walls else None,
        "model_loading_seconds_sum": float(sum(_vals("model_loading_seconds"))) if _vals("model_loading_seconds") else None,
        "fit_seconds_sum": float(sum(_vals("fit_seconds"))) if _vals("fit_seconds") else None,
        "inference_seconds_sum": float(sum(_vals("inference_seconds"))) if _vals("inference_seconds") else None,
        "release_seconds_sum": float(sum(_vals("release_seconds"))) if _vals("release_seconds") else None,
        "fit_count_sum": int(sum(int(v) for v in _vals("fit_count"))) if _vals("fit_count") else None,
        "predict_call_count_sum": int(sum(int(v) for v in _vals("predict_call_count"))) if _vals("predict_call_count") else None,
        "timing_measurement_statuses": _set_str("timing_measurement_status"),
        "gpu_memory_measurement_statuses": _set_str("gpu_memory_measurement_status"),
        "gpu_memory_measurement_methods": _set_str("gpu_memory_measurement_method"),
        "gpu_memory_measurement_scopes": _set_str("gpu_memory_measurement_scope"),
        "gpu_peak_allocated_bytes_max": _max_int("gpu_peak_allocated_bytes"),
        "gpu_peak_reserved_bytes_max": _max_int("gpu_peak_reserved_bytes"),
        "gpu_peak_device_used_bytes_max": _max_int("gpu_peak_device_used_bytes"),
        "gpu_peak_device_used_delta_bytes_max": _max_int("gpu_peak_device_used_delta_bytes"),
        "limitations": _set_str("timing_limitations") + _set_str("gpu_memory_measurement_limitations"),
        "scope": "Fold-local adapter telemetry only; not a substitute for Stage A preflight GPU profiling or real candidate performance.",
    }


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
        for key in _FOLD_RESOURCE_KEYS:
            if key in rec:
                node[key] = dict(rec[key]) if isinstance(rec[key], Mapping) else rec[key]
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
        "resources_summary": _summarize_fold_resources(fold_nodes),
    }
    if len(fold_nodes) == len(folds) and all(n["status"] == "COMPLETE" for n in fold_nodes):
        score_map = {(int(n["repeat_seed"]), int(n["outer_fold"])): float(n["c_index"]) for n in fold_nodes}
        out["aggregate_metrics"] = aggregate_repeat_means(score_map, folds)
    if extra:
        out.update(dict(extra))
    return out


def assess_stage_b_first_fold_runtime_feasibility(
    first_fold_record: Mapping[str, Any],
    *,
    time_budget_seconds: float | None,
    elapsed_seconds: float,
    stage_cap_seconds: float,
    fold_count: int = 5,
) -> dict[str, Any]:
    """Assess Stage B runtime feasibility after the persisted first frozen fold.

    This is a deliberately crude linear single-fold anchor, not a promise.
    Projection alone never skips remaining folds; actual wall-budget enforcement
    continues to yield RESUMABLE_BUDGET_STOP when exhausted.
    """

    def _num(key: str) -> float | None:
        value = first_fold_record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(float(value)):
            return float(value)
        return None

    wall = _num("total_wall_seconds")
    if wall is None:
        wall = _num("runtime_seconds")
    if wall is None:
        wall = _num("wall_seconds")
    fold_count = int(fold_count)
    remaining_folds = max(0, fold_count - 1)
    telemetry_available = wall is not None and wall >= 0.0
    projected_total = float(wall * fold_count) if telemetry_available else None
    projected_remaining = float(wall * remaining_folds) if telemetry_available else None
    reference_budget = float(time_budget_seconds) if time_budget_seconds is not None else float(stage_cap_seconds)
    remaining_budget = max(0.0, reference_budget - float(max(0.0, elapsed_seconds)))
    within_remaining = (
        bool(projected_remaining <= remaining_budget) if projected_remaining is not None else None
    )
    within_reference = (
        bool((projected_total is not None) and projected_total <= reference_budget)
        if projected_total is not None
        else None
    )
    if not telemetry_available:
        status = "INSUFFICIENT_TELEMETRY"
    elif within_remaining is True:
        status = "FEASIBLE_WITHIN_REMAINING_BUDGET"
    elif within_remaining is False:
        status = "PROJECTED_TO_EXCEED_REMAINING_BUDGET_CONTINUING_UNTIL_ACTUAL_BUDGET_EXHAUSTED"
    else:
        status = "MEASURED_ONLY"
    return {
        "status": status,
        "first_fold_wall_seconds": wall,
        "first_fold_telemetry_available": bool(telemetry_available),
        "first_fold_checkpoint_reused": bool(first_fold_record.get("checkpoint_reused", False)),
        "fold_count": fold_count,
        "remaining_fold_count": remaining_folds,
        "projected_total_five_fold_wall_seconds": projected_total,
        "projected_remaining_four_folds_wall_seconds": projected_remaining,
        "configured_time_budget_seconds": float(time_budget_seconds) if time_budget_seconds is not None else None,
        "reference_budget_seconds_used": reference_budget,
        "elapsed_stage_seconds_after_first_fold": float(elapsed_seconds),
        "remaining_budget_seconds_after_first_fold": float(remaining_budget),
        "projected_remaining_folds_within_remaining_budget": within_remaining,
        "projected_five_folds_within_reference_budget": within_reference,
        "assessed_after_first_fold_result_and_resources_persisted": True,
        "continue_remaining_folds_until_actual_budget_exhausted": True,
        "note": "Crude linear projection from measured first frozen fold only; not a runtime guarantee and never a reason to skip remaining folds except actual configured wall-budget exhaustion.",
    }


def _stage_b_progress_path(checkpoint_root: Path, phase: str, candidate_id: str) -> Path:
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(candidate_id))
    return Path(checkpoint_root) / "progress" / str(phase) / f"{safe}.json"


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
        first_fold_assessment: dict[str, Any] | None = None
        stage_progress_path = _stage_b_progress_path(checkpoint_root, phase, cid) if phase == "stage_b_screen" else None

        def _persist_progress(status_label: str, *, assessment: dict[str, Any] | None = None, error: Mapping[str, Any] | None = None) -> None:
            if phase != "stage_b_screen" or stage_progress_path is None:
                return
            payload = {
                "schema_version": "m8b-stage-b-candidate-progress-v1",
                "phase": phase,
                "candidate_id": cid,
                "config_sha256": config_sha,
                "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
                "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
                "fold_order": [[int(ss), int(ff)] for ss, ff in folds],
                "status": status_label,
                "completed_fold_count": len(fold_records),
                "completed_folds": [dict(r) for r in fold_records],
                "first_fold_result_and_resources_persisted_immediately": bool(fold_records),
                "first_fold_runtime_feasibility": dict(assessment) if assessment is not None else None,
                "failure": dict(error) if error is not None else None,
            }
            _atomic_write_json(stage_progress_path, payload)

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
                        "checkpoint_reused": True,
                        **_resource_fold_fields(existing.get("resources", {}), device),
                    }
                    fold_records.append(rec)
                    if idx == 0 and phase == "stage_b_screen":
                        first_fold_assessment = assess_stage_b_first_fold_runtime_feasibility(
                            rec,
                            time_budget_seconds=time_budget_seconds,
                            elapsed_seconds=time.perf_counter() - started_at,
                            stage_cap_seconds=float(config["gpu_runtime"]["target_conservative_stage_wall_seconds"]),
                            fold_count=len(folds),
                        )
                        _persist_progress("IN_PROGRESS", assessment=first_fold_assessment)
                    else:
                        _persist_progress("IN_PROGRESS", assessment=first_fold_assessment)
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
                        "checkpoint_reused": False,
                        **_resource_fold_fields(resources, device),
                    }
                )
                if idx == 0 and phase == "stage_b_screen":
                    first_fold_assessment = assess_stage_b_first_fold_runtime_feasibility(
                        fold_records[-1],
                        time_budget_seconds=time_budget_seconds,
                        elapsed_seconds=time.perf_counter() - started_at,
                        stage_cap_seconds=float(config["gpu_runtime"]["target_conservative_stage_wall_seconds"]),
                        fold_count=len(folds),
                    )
                    _persist_progress("IN_PROGRESS", assessment=first_fold_assessment)
                else:
                    _persist_progress("IN_PROGRESS", assessment=first_fold_assessment)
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
                _persist_progress("FAILED", assessment=first_fold_assessment, error=failures[cid])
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
        if phase == "stage_b_screen":
            extra_depth.update(
                {
                    "first_fold_first_persistence_policy": True,
                    "first_fold_result_persisted_before_remaining_folds": bool(first_fold_assessment is not None),
                    "first_fold_runtime_feasibility": (
                        dict(first_fold_assessment) if first_fold_assessment is not None else None
                    ),
                    "incremental_fold_progress_persisted_immediately": True,
                }
            )
            _persist_progress(status, assessment=first_fold_assessment, error=failures.get(cid))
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
        "first_fold_first_persistence_enabled": bool(phase == "stage_b_screen"),
        "first_fold_result_and_resources_persisted_immediately": bool(phase == "stage_b_screen"),
        "incremental_candidate_progress_persisted": bool(phase == "stage_b_screen"),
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
    if payload.get("schema_version") != CHECKPOINT_SCHEMA or payload.get("phase") != "stage_d":
        raise ResearchProtocolError(f"Robustness checkpoint schema/phase mismatch: {path.name}")
    _assert_checkpoint_runtime_profile(payload, protocol, label=path.name)
    if (
        payload.get("config_sha256") != protocol.config_sha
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
                **_resource_fold_fields(ckpt.get("resources", {}), device),
            }
            clean_folds_records.append(rec)
        scenario_folds: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scenarios_list}
        stage_d_reused_folds: list[list[int]] = []
        stage_d_refit_folds: list[list[int]] = []
        clean_refit_verification_folds: list[dict[str, Any]] = []
        stage_d_fold_resources: list[dict[str, Any]] = []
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
            reused_rob_checkpoint = rob is not None
            if rob is None:
                if time_budget_seconds is not None and (time.perf_counter() - started_at) >= float(time_budget_seconds):
                    budget_exhausted = True
                    counts["budget_stop"] = True
                    remaining = len(folds) - folds.index((seed, fold))
                    counts["pending_fold_count"] += remaining
                    break
                try:
                    clean_refit_reused_checkpoint = False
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
                    ref_checkpoint_preds = clean_predictions_by_fold[key]
                    if float(np.std(clean_refit)) == 0.0 or float(np.std(ref_checkpoint_preds)) == 0.0:
                        clean_refit_spearman = 1.0 if bool(np.array_equal(clean_refit, ref_checkpoint_preds)) else 0.0
                    else:
                        clean_refit_spearman = float(spearman_correlation(clean_refit, ref_checkpoint_preds))
                    stage_d_cfg = protocol.config["validation"]["stage_d"]
                    tol_max = float(stage_d_cfg.get("clean_refit_prediction_max_abs_tolerance", 1e-3))
                    tol_rank = float(stage_d_cfg.get("clean_refit_ranking_spearman_min", 0.999))
                    if (not np.isfinite(clean_refit_diff)) or clean_refit_diff > tol_max or clean_refit_spearman < tol_rank:
                        raise CleanReproductionError(
                            f"Stage D deterministic clean refit failed reproduction at {cid}:{seed}:{fold}: "
                            f"max_abs_diff={clean_refit_diff:.6g} (tol {tol_max}), spearman={clean_refit_spearman:.6f} (min {tol_rank})"
                        )
                    clean_refit_score = score_predictions_for_fold(
                        clean_refit, clean_rep["outer_val"], clean_rep["expected_fold"], f"{cid}:robust_clean_refit:{seed}:{fold}"
                    )
                    scenario_payload: dict[str, Any] = {}
                    for sid in scenarios_list:
                        meta = scenario_meta[sid]
                        if meta["uses_clean_predictions"]:
                            pred = clean_refit
                            prediction_source = "stage_d_deterministic_refit_clean_state_same_fitted_state"
                        else:
                            if sid not in preds_by_case:
                                raise ResearchProtocolError(f"{cid}:{sid}: stressed case prediction missing")
                            pred = preds_by_case[sid]
                            prediction_source = "stage_d_deterministic_refit_stressed_query_same_fitted_state"
                        score = score_predictions_for_fold(
                            pred, clean_rep["outer_val"], clean_rep["expected_fold"], f"{cid}:robust:{sid}:{seed}:{fold}"
                        )
                        identical = bool(np.array_equal(pred, clean_refit))
                        scenario_payload[sid] = {
                            "status": "COMPLETE",
                            "scenario_id": sid,
                            "repeat_seed": int(seed),
                            "outer_fold": int(fold),
                            "split_fingerprint": clean_rep["expected_fold"]["fingerprint"],
                            "clean_c_index": float(clean_refit_score["c_index"]),
                            "clean_refit_c_index": float(clean_refit_score["c_index"]),
                            "accepted_clean_checkpoint_c_index": float(clean_scores_by_fold[key]["c_index"]),
                            "c_index": float(score["c_index"]),
                            "delta_stressed_minus_clean": float(score["c_index"] - clean_refit_score["c_index"]),
                            "n_patients": int(score["n_patients"]),
                            "events": int(score["events"]),
                            "censored": int(score["censored"]),
                            "comparable_pairs": int(score["comparable_pairs"]),
                            "predictions_identical_to_clean": identical,
                            "uses_clean_predictions": bool(meta["uses_clean_predictions"]),
                            "prediction_source": prediction_source,
                            "feature_matrix_identical_to_clean": bool(meta["feature_matrix_identical_to_clean"]),
                            "perturbation_applied": bool(meta["perturbation_applied"]),
                            "invariant_required": bool(meta["invariant_required"]),
                            "affected_source_tables_used_by_features": list(meta["affected_source_tables_used_by_features"]),
                            "extra": dict(meta["extra"]),
                            "outcomes_unchanged": True,
                            "clean_fitted_pipeline_reused": True,
                            "deterministic_refit_reused_across_clean_and_stress": True,
                            "accepted_clean_checkpoint_used_for_stress_predictions": False,
                            "clean_refit_verified_against_clean_checkpoint": True,
                            "preprocessing_refit_on_stress": False,
                            "max_abs_prediction_diff_vs_clean": 0.0 if meta["uses_clean_predictions"] else float(np.max(np.abs(pred - clean_refit))),
                        }
                    rob = {
                        "schema_version": CHECKPOINT_SCHEMA,
                        "phase": "stage_d",
                        "private_patient_level_predictions": True,
                        "must_never_be_committed_or_published": True,
                        "config_sha256": protocol.config_sha,
                        "runtime_profile_id": protocol.runtime_profile_id,
                        "runtime_profile_version": protocol.runtime_profile_version,
                        "candidate_id": cid,
                        "repeat_seed": int(seed),
                        "outer_fold": int(fold),
                        "split_fingerprint": clean_rep["expected_fold"]["fingerprint"],
                        "fit_state_strategy": "deterministic_refit_once_per_component_single_fit_state_for_clean_and_all_stress_queries",
                        "clean_prediction_source": "stage_d_deterministic_refit_single_fitted_state",
                        "clean_refit_max_abs_diff": clean_refit_diff,
                        "clean_refit_spearman": clean_refit_spearman,
                        "clean_refit_verification_tolerance_max_abs": tol_max,
                        "clean_refit_verification_min_spearman": tol_rank,
                        "clean_refit_score": clean_refit_score,
                        "accepted_clean_checkpoint_score": dict(clean_scores_by_fold[key]),
                        "scenario_predictions": {sid: np.asarray(preds_by_case[sid] if not scenario_meta[sid]["uses_clean_predictions"] else clean_refit, dtype=float).tolist() for sid in scenarios_list},
                        "scenarios": scenario_payload,
                        "stress_summary": stress_summary,
                        "resources": dict(result.get("resources", {})),
                        "feature_metadata": feature_meta,
                    }
                    _atomic_write_json(rob_path, rob)
                    counts["computed_new_folds"] += 1
                except CleanReproductionError as exc:
                    failures[cid] = {
                        "candidate_id": cid,
                        "phase": "stage_d_robustness",
                        "repeat_seed": int(seed),
                        "outer_fold": int(fold),
                        "error_type": "CleanReproductionError",
                        "error": _sanitize_error_message(str(exc)),
                        "failure_reason": "clean_refit_reproduction_mismatch",
                    }
                    break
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
            if reused_rob_checkpoint:
                stage_d_reused_folds.append([int(seed), int(fold)])
            else:
                stage_d_refit_folds.append([int(seed), int(fold)])
            stage_d_fold_resources.append(
                {
                    "repeat_seed": int(seed),
                    "outer_fold": int(fold),
                    "robustness_checkpoint_reused_on_resume": bool(reused_rob_checkpoint),
                    **_resource_fold_fields(rob.get("resources", {}), device),
                }
            )
            if "clean_refit_max_abs_diff" not in rob:
                raise ResearchProtocolError(f"Stage D checkpoint missing clean refit verification fields: {rob_path.name}")
            clean_refit_verification_folds.append(
                {
                    "repeat_seed": int(seed),
                    "outer_fold": int(fold),
                    "clean_refit_max_abs_diff": float(rob["clean_refit_max_abs_diff"]),
                    "clean_refit_spearman": float(rob.get("clean_refit_spearman", 0.0)),
                    "clean_refit_verification_tolerance_max_abs": float(rob.get("clean_refit_verification_tolerance_max_abs", protocol.config["validation"]["stage_d"].get("clean_refit_prediction_max_abs_tolerance", 1e-3))),
                    "clean_refit_verification_min_spearman": float(rob.get("clean_refit_verification_min_spearman", protocol.config["validation"]["stage_d"].get("clean_refit_ranking_spearman_min", 0.999))),
                    "accepted_clean_checkpoint_c_index": float(clean_scores_by_fold[key]["c_index"]),
                    "clean_refit_c_index": float(rob.get("clean_refit_score", {}).get("c_index", np.nan)),
                    "checkpoint_reused_on_resume_this_run": bool(reused_rob_checkpoint),
                }
            )
            for sid in scenarios_list:
                sc = rob["scenarios"][sid]
                scenario_folds[sid].append(sc)
                flags = scenario_flags[sid]
                flags["all_identical"] = flags["all_identical"] and (sc["invariant_required"] is False or sc["predictions_identical_to_clean"] is True)
                flags["all_clean"] = flags["all_clean"] and bool(sc["outcomes_unchanged"]) and bool(sc["clean_fitted_pipeline_reused"]) and bool(sc["preprocessing_refit_on_stress"] is False)
        if cid in failures:
            candidate_records[cid] = {
                "candidate_id": cid,
                "status": "FAILED",
                "stage": "D",
                "scenarios": {},
                "failure_reason": failures[cid].get("failure_reason", "stage_d_fold_failure"),
                "fold_count_completed_this_run": len(stage_d_refit_folds),
            }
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
                "deterministic_refit_reused_across_clean_and_stress": True,
                "accepted_clean_checkpoint_used_for_stress_predictions": False,
                "clean_refit_verified_against_clean_checkpoint": True,
                "prediction_state_strategy": "same_fitted_state_for_clean_and_all_stress_queries",
                "preprocessing_refit_on_stress": False,
            }
        worst_sid = min(scenarios_list, key=lambda s: (scenario_means[s], s))
        clean_score_map = {(int(k[0]), int(k[1])): float(v["c_index"]) for k, v in clean_scores_by_fold.items()}
        clean_agg = aggregate_repeat_means(clean_score_map, folds)
        clean_refit_score_map = {}
        for key in folds:
            matched = [v for v in clean_refit_verification_folds if int(v["repeat_seed"]) == int(key[0]) and int(v["outer_fold"]) == int(key[1])]
            if len(matched) != 1:
                raise ResearchProtocolError("Stage D clean refit verification missing fold")
            clean_refit_score_map[key] = float(matched[0]["clean_refit_c_index"])
        clean_refit_agg = aggregate_repeat_means(clean_refit_score_map, folds)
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
            "fit_state_strategy": "deterministic_refit_once_per_component_single_fit_state_for_clean_and_all_stress_queries",
            "checkpoint_reuse_vs_deterministic_refit": {
                "clean_stage_c_checkpoints_reused_for_verification_reference": True,
                "clean_stage_c_checkpoints_used_for_stress_predictions": False,
                "stage_d_deterministic_refit_fitted_this_run_folds": stage_d_refit_folds,
                "stage_d_robustness_checkpoints_reused_on_resume_folds": stage_d_reused_folds,
                "stress_and_clean_predictions_share_same_fitted_state_per_fold": True,
                "note": "Stage D refits the clean-fitted pipeline deterministically once per component per fold, verifies its clean predictions against accepted Stage C clean checkpoints within predeclared tolerances, and predicts clean + all 13 stress queries from that one fitted state. On resume, valid robustness checkpoints are reused (verified by identity/schema); clean Stage C checkpoints remain the reference for verification and clean B/C result reuse.",
            },
            "folds": clean_folds_records,
            "stage_d_refit_fold_resources": stage_d_fold_resources,
            "resources_summary": _summarize_fold_resources(stage_d_fold_resources),
            "aggregate_metrics": {
                "clean_primary_mean_outer_fold_c_index": float(clean_agg["primary_mean_outer_fold_c_index"]),
                "accepted_clean_checkpoint_primary_mean_outer_fold_c_index": float(clean_agg["primary_mean_outer_fold_c_index"]),
                "clean_refit_primary_mean_outer_fold_c_index": float(clean_refit_agg["primary_mean_outer_fold_c_index"]),
                "clean_refit_all_folds_verified_against_checkpoint": True,
                "mean_stressed_primary_mean": float(np.mean([scenario_means[s] for s in scenarios_list])),
                "worst_stressed_primary_mean": float(scenario_means[worst_sid]),
                "worst_stress_scenario": worst_sid,
                "best_stressed_primary_mean": float(max(scenario_means.values())),
                "best_stress_scenario": max(scenarios_list, key=lambda s: (scenario_means[s], s)),
                "clean_reference_exact": clean_agg,
                "clean_refit_reference": clean_refit_agg,
                "scenario_means": {s: float(scenario_means[s]) for s in scenarios_list},
            },
            "clean_refit_verification": {
                "folds": clean_refit_verification_folds,
                "max_abs_prediction_tolerance": float(config["validation"]["stage_d"].get("clean_refit_prediction_max_abs_tolerance", 1e-3)),
                "min_ranking_spearman": float(config["validation"]["stage_d"].get("clean_refit_ranking_spearman_min", 0.999)),
                "all_folds_passed": True,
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


def verify_preflight_execution_gate(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    preflight_bundle_path: str | Path | None,
    preflight_checksum_path: str | Path | None = None,
    phase: str = "stage_b_screen",
    candidate_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Require a checksum-valid, config-matched PASS Stage A GPU preflight bundle."""

    if preflight_bundle_path is None or str(preflight_bundle_path).strip() == "":
        raise ResearchProtocolError(
            "Stage B requires a successful applicable Stage A GPU preflight bundle. Run the preflight notebook "
            "and provide --/env M8B_PREFLIGHT_BUNDLE_PATH (and checksum path) pointing to the verified preflight bundle."
        )
    bundle_path = Path(preflight_bundle_path)
    if not bundle_path.is_file():
        raise ResearchProtocolError(f"Stage A preflight bundle not found: {bundle_path}")
    try:
        payload = verify_result_bundle_file(bundle_path, checksum_path=preflight_checksum_path)
    except Exception as exc:
        raise ResearchProtocolError(f"Stage A preflight bundle checksum/schema verification failed: {exc}") from exc
    try:
        verify_payload_against_local_config(payload, config, config_sha)
    except Exception as exc:
        raise ResearchProtocolError(f"Stage A preflight bundle config/split fingerprint mismatch: {exc}") from exc
    if payload.get("bundle_type") != "gpu_preflight":
        raise ResearchProtocolError("Stage B gate requires a gpu_preflight bundle")
    if payload.get("synthetic_only") is not True or payload.get("contains_real_patient_data") is not False:
        raise ResearchProtocolError("Stage A preflight bundle must be marked synthetic-only without real patient data")
    runtime = payload.get("runtime_environment", {})
    gpu_env = runtime.get("gpu_environment", {}) if isinstance(runtime, Mapping) else {}
    if runtime.get("device") != "cuda" or gpu_env.get("cuda_available") is not True or not gpu_env.get("device_name"):
        raise ResearchProtocolError(
            "Stage A preflight did not certify a successful CUDA GPU execution (device=cuda, cuda_available=true, device_name present)."
        )
    dep = config["gpu_runtime_dependencies"]
    if (
        runtime.get("runtime_profile_id") != dep["runtime_profile_id"]
        or str(runtime.get("runtime_profile_version")) != str(dep["runtime_profile_version"])
    ):
        raise ResearchProtocolError(
            "Stage A preflight bundle was produced under an incompatible runtime profile; "
            "rerun Stage A under the current Kaggle-native profile so incompatible checkpoints/bundles are invalidated."
        )
    fresh = runtime.get("fresh_process_import_diagnostics")
    if (
        not isinstance(fresh, Mapping)
        or fresh.get("status") != "PASS"
        or fresh.get("cuda_tensor_execution_passed") is not True
        or fresh.get("distribution_metadata_verified") is not True
        or fresh.get("imported_module_versions_verified") is not True
    ):
        raise ResearchProtocolError(
            "Stage A preflight bundle lacks successful fresh-process import/version/CUDA diagnostics required by the Kaggle-native runtime profile."
        )
    tensor_check = runtime.get("torch_cuda_tensor_execution")
    if (
        not isinstance(tensor_check, Mapping)
        or tensor_check.get("status") != "PASS"
        or tensor_check.get("tensor_execution_passed") is not True
        or tensor_check.get("cuda_available") is not True
    ):
        raise ResearchProtocolError(
            "Stage A preflight bundle lacks successful actual CUDA GPU tensor execution verification."
        )
    asset_resolution = runtime.get("model_asset_resolution")
    if (
        not isinstance(asset_resolution, Mapping)
        or asset_resolution.get("status") != "PASS"
        or asset_resolution.get("all_verified") is not True
        or asset_resolution.get("symlink_only") is not True
        or asset_resolution.get("source_directory_modified") is not False
        or asset_resolution.get("blocked_model_assets_discovered_or_loaded") is not False
        or int(asset_resolution.get("file_count", 0)) != 3
    ):
        raise ResearchProtocolError(
            "Stage A preflight bundle lacks successful automatically verified symbolic-link model asset resolution "
            "(expected 3 approved files, source unmodified, blocked assets ignored)."
        )
    asset_files = asset_resolution.get("files")
    if not isinstance(asset_files, list) or len(asset_files) != 3 or not all(
        isinstance(item, Mapping)
        and item.get("symlink") is True
        and item.get("verified") is True
        and item.get("action") in {"created_symlink", "reused_verified_symlink"}
        for item in asset_files
    ):
        raise ResearchProtocolError(
            "Stage A preflight model asset resolution records do not certify verified symlinks for all three approved files."
        )
    selected_all = select_stage_candidates(config, phase)
    requested: list[str] | None = None
    if candidate_ids is not None:
        requested = [str(x) for x in candidate_ids]
        allowed = {str(c["candidate_id"]) for c in selected_all}
        bad = [cid for cid in requested if cid not in allowed]
        if bad:
            raise ResearchProtocolError(f"Candidate IDs not predeclared for {phase}: {bad}")
        selected = [c for c in selected_all if str(c["candidate_id"]) in set(requested)]
    else:
        selected = list(selected_all)
    candidates_by_id = {str(c["candidate_id"]): c for c in config["candidates"]}
    preflight_candidates = payload.get("candidates", {})
    if not isinstance(preflight_candidates, Mapping):
        raise ResearchProtocolError("Stage A preflight bundle missing candidates mapping")
    fps = payload.get("checkpoint_fingerprints", {})
    checkpoint_checks: dict[str, Any] = {}
    candidate_eligibility: dict[str, Any] = {}
    eligible_candidates: list[dict[str, Any]] = []
    eligible_ids: list[str] = []
    ineligible_ids: list[str] = []
    for cand in selected:
        cid = str(cand["candidate_id"])
        kind = str(cand["model_kind"])
        family = str(cand.get("family", ""))
        eligibility: dict[str, Any] = {"candidate_id": cid, "model_kind": kind, "eligible": False, "reason": None}
        rec = preflight_candidates.get(cid)
        reason: str | None = None
        if not isinstance(rec, Mapping):
            reason = "missing_candidate_preflight_record"
        elif str(rec.get("candidate_id", cid)) != cid:
            reason = "candidate_id_mismatch_in_preflight_record"
        elif rec.get("status") != "PASS":
            reason = f"candidate_preflight_status_{rec.get('status')}"
        else:
            checks = rec.get("checks", {})
            if not isinstance(checks, Mapping) or not checks or not all(bool(v) for v in checks.values()):
                reason = "candidate_preflight_checks_failed"
            elif rec.get("synthetic_only") is not True or rec.get("uses_real_patient_data") is not False:
                reason = "candidate_preflight_not_synthetic_only"
            elif str(rec.get("model_kind", kind)) != kind:
                reason = "candidate_preflight_model_kind_mismatch"
            elif str(rec.get("device", "")).strip() != "cuda" and str(rec.get("device", "")).strip() != "cuda:0":
                reason = "candidate_preflight_device_not_cuda"
            else:
                resources = rec.get("resources", {})
                status_mem = str(resources.get("gpu_memory_measurement_status", "")) if isinstance(resources, Mapping) else ""
                parity = rec.get("cpu_gpu_training_parity")
                if not isinstance(parity, Mapping):
                    parity = rec.get("cpu_gpu_parity")
                if not isinstance(parity, Mapping) or parity.get("status") != "NOT_EVALUATED_GPU_ONLY":
                    reason = "missing_explicit_not_evaluated_gpu_only_training_parity"
                elif "MEASURED" not in status_mem:
                    reason = "missing_measured_gpu_memory_telemetry"
                elif not validate_gpu_memory_measurement_resources(resources, "cuda"):
                    reason = "invalid_or_physically_inconsistent_gpu_memory_telemetry"
        if reason is None:
            expected_sha = None
            if family in {"mitra_v2", "tabicl_v2"}:
                if kind == "mitra_ensemble":
                    comps = cand.get("model_config", {}).get("components", [])
                    if comps:
                        expected_sha = comps[0].get("model_config", {}).get("checkpoint_sha256")
                else:
                    expected_sha = cand.get("model_config", {}).get("checkpoint_sha256")
            fp = fps.get(cid, {}) if isinstance(fps, Mapping) else {}
            ck = fp.get("checkpoint", {}) if isinstance(fp, Mapping) else {}
            if expected_sha is not None:
                if not isinstance(ck, Mapping) or ck.get("sha256") is None:
                    reason = "missing_checkpoint_fingerprint_in_preflight_bundle"
                elif ck.get("sha256") != expected_sha:
                    reason = "checkpoint_fingerprint_mismatch"
            checkpoint_checks[cid] = {
                "preflight_candidate_id": cid,
                "model_kind": kind,
                "checkpoint_sha256": ck.get("sha256") if isinstance(ck, Mapping) else None,
                "expected_sha256": expected_sha,
                "external_checkpoint_required": bool(family in {"mitra_v2", "tabicl_v2"}),
            }
        if reason is None:
            eligibility.update(
                {
                    "eligible": True,
                    "preflight_record_candidate_id": cid,
                    "evidence_reused_from_candidate_id": rec.get("evidence_reused_from_candidate_id"),
                    "component_evidence_reused": bool(rec.get("component_evidence_reused", False)),
                    "checkpoint_fingerprint_verified": True,
                }
            )
            eligible_candidates.append(dict(cand))
            eligible_ids.append(cid)
        else:
            eligibility["reason"] = reason
            ineligible_ids.append(cid)
        candidate_eligibility[cid] = eligibility
    if requested is not None:
        bad_requested = [cid for cid in requested if not candidate_eligibility.get(cid, {}).get("eligible")]
        if bad_requested:
            details = {cid: candidate_eligibility.get(cid, {}).get("reason") for cid in bad_requested}
            raise ResearchProtocolError(
                "Stage A preflight bundle lacks candidate-level PASS eligibility for requested Stage B candidates: "
                f"{details}. Unverified, failed, blocked or excluded candidates are never admitted."
            )
    if not eligible_candidates:
        raise ResearchProtocolError(
            "Stage A preflight bundle has no eligible PASS candidate-level records for Stage B; "
            f"candidate eligibility: {candidate_eligibility}"
        )
    required_kinds = sorted({str(c["model_kind"]) for c in eligible_candidates})
    preflight_candidate_by_candidate_id = {
        str(cid): str(cid) for cid in eligible_ids
    }
    preflight_candidate_by_model_kind: dict[str, str] = {}
    for cand in eligible_candidates:
        preflight_candidate_by_model_kind.setdefault(str(cand["model_kind"]), str(cand["candidate_id"]))
    checkpoint_checks_by_model_kind: dict[str, Any] = {}
    for cand in eligible_candidates:
        checkpoint_checks_by_model_kind.setdefault(
            str(cand["model_kind"]), checkpoint_checks.get(str(cand["candidate_id"]))
        )
    return {
        "verified": True,
        "phase": phase,
        "preflight_bundle_path": str(bundle_path),
        "preflight_bundle_file_sha256": _sha256_file_path(bundle_path),
        "preflight_payload_sha256": payload_digest(payload),
        "config_sha256": payload.get("config_sha256"),
        "applicable_model_kinds": required_kinds,
        "eligible_candidate_ids": eligible_ids,
        "skipped_unverified_candidate_ids": ineligible_ids,
        "partial_candidate_eligibility": bool(ineligible_ids),
        "candidate_eligibility": candidate_eligibility,
        "preflight_candidate_by_candidate_id": preflight_candidate_by_candidate_id,
        "preflight_candidate_by_model_kind": preflight_candidate_by_model_kind,
        "gpu_environment": dict(gpu_env),
        "checkpoint_fingerprint_checks": checkpoint_checks,
        "checkpoint_fingerprint_checks_by_model_kind": checkpoint_checks_by_model_kind,
        "candidate_level_preflight_required": True,
        "verified_at_runtime_without_internet_or_submission": True,
    }

def _sha256_file_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def enforce_phase_authorization(
    phase: str,
    *,
    config: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Enforce explicit Architect/Owner authorization for Stages C and D."""

    gates = config["gpu_runtime"]["stage_gates"]
    if phase == "stage_b_screen":
        return {"required": False, "authorized_by": None, "authorization_reference": None}
    if phase not in {"stage_c_validation", "stage_d_robustness"}:
        raise ResearchProtocolError(f"Unknown M8B research phase: {phase}")
    env = os.environ if environ is None else environ
    gate = gates[phase]
    auth_env = str(gate["authorization_env"])
    ref_env = str(gate["authorization_reference_env"])
    if str(env.get(auth_env, "")).strip() != "1":
        raise ResearchProtocolError(
            f"{phase} requires explicit Architect/Owner authorization following Stage B review; set {auth_env}=1 "
            f"and provide a non-empty {ref_env} reference only after authorization."
        )
    reference = str(env.get(ref_env, "")).strip()
    if not reference:
        raise ResearchProtocolError(
            f"{phase} authorization requires a non-empty {ref_env} recording the Architect/Owner review approval reference."
        )
    return {
        "required": True,
        "authorized": True,
        "authorization_env": auth_env,
        "authorization_reference": reference,
        "requires_stage_b_review": bool(gate.get("requires_stage_b_review", True)),
    }


def _finalize_research_phase_payload(
    *,
    started: float,
    config: Mapping[str, Any],
    phase: str,
    candidate_records: Mapping[str, Any],
    failures: Mapping[str, Any],
    metainfo: Mapping[str, Any],
    preflight_skipped_records: Mapping[str, Any],
    checkpoint_fps: Mapping[str, Any],
    preflight_gate: Mapping[str, Any] | None,
    phase_authorization: Mapping[str, Any] | None,
    time_budget_seconds: float | None,
) -> dict[str, Any]:
    records = dict(candidate_records)
    meta = dict(metainfo)
    if preflight_skipped_records:
        records = {**dict(preflight_skipped_records), **records}
        meta["resume_status"] = dict(meta["resume_status"])
        meta["aggregate"] = dict(meta["aggregate"])
        meta["resume_status"]["preflight_skipped_candidate_ids"] = sorted(preflight_skipped_records)
        meta["aggregate"]["preflight_skipped_candidate_count"] = len(preflight_skipped_records)
    resume_status = meta["resume_status"]
    executed_records = [
        rec for rec in records.values() if rec.get("status") != "SKIPPED"
    ]
    phase_ok = all(rec.get("status") == "PASS" for rec in executed_records)
    if resume_status.get("budget_stop"):
        phase_status = "RESUMABLE_BUDGET_STOP"
        phase_status_reason = "configured_wall_budget_reached"
    elif failures or not phase_ok:
        phase_status = "PARTIAL"
        phase_status_reason = "executed_candidate_failure_or_incomplete"
    elif preflight_skipped_records:
        phase_status = "PARTIAL"
        phase_status_reason = "all_eligible_candidates_complete_unverified_candidates_skipped"
    else:
        phase_status = "PASS"
        phase_status_reason = "all_selected_candidates_complete_and_preflight_eligible"
    failures_payload = dict(failures)
    for cid, rec in records.items():
        if rec.get("status") not in {"PASS", "SKIPPED"}:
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
        "candidates": records,
        "failures": failures_payload,
        "resume_status": resume_status,
        "aggregate_metrics": meta["aggregate"],
        "checkpoint_fingerprints": dict(checkpoint_fps),
        "blocked_models": {
            family: dict(config["model_compliance"].get(family, {}))
            for family in ("tabpfn_3_5", "tabpfn_v2_fallback", "tabfm", "tabdpt")
        },
        "private_oof_manifest": {},
        "preflight_gate": dict(preflight_gate) if preflight_gate is not None else None,
        "phase_authorization": dict(phase_authorization) if phase_authorization is not None else None,
        "phase_status": phase_status,
        "phase_status_reason": phase_status_reason,
        "preflight_skipped_candidate_ids": sorted(preflight_skipped_records),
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
            "Stage B admits only candidate-level PASS Stage A preflight records; unverified/failed/blocked candidates are skipped and never executed.",
            "Stage B persists each frozen fold result and resource telemetry immediately; first fold is persisted and runtime feasibility assessed before remaining folds.",
        ],
    }


def _select_requested_candidates(
    config: Mapping[str, Any],
    phase: str,
    candidate_ids: Sequence[str] | None,
) -> list[dict[str, Any]]:
    candidates = list(select_stage_candidates(config, phase))
    if candidate_ids is not None:
        requested = [str(x) for x in candidate_ids]
        allowed = {str(c["candidate_id"]) for c in candidates}
        bad = [cid for cid in requested if cid not in allowed]
        if bad:
            raise ResearchProtocolError(f"Candidate IDs not predeclared for {phase}: {bad}")
        candidates = [c for c in candidates if str(c["candidate_id"]) in set(requested)]
    return candidates


def run_stage_b_screening_phase(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    m3_config_raw_text: str,
    m3_manifest_raw_text: str,
    robustness_protocol_raw_text: str,
    m2_feature_audit_csv_text: str,
    checkpoint_root: str | Path,
    model_root: str | Path | None = None,
    device: str = "cuda",
    candidate_ids: Sequence[str] | None = None,
    backend_registry: Mapping[str, Any] | None = None,
    adapter_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    skip_asset_verification: bool = False,
    refresh: bool = False,
    time_budget_seconds: float | None = None,
    preflight_bundle_path: str | Path | None = None,
    preflight_checksum_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run only the Stage B five-fold screening phase from the dedicated notebook."""

    started = time.perf_counter()
    phase = "stage_b_screen"
    if phase not in config["gpu_runtime"]["notebook_phase_options"]:
        raise ResearchProtocolError(f"Unsupported M8B research phase: {phase}")
    preflight_gate = verify_preflight_execution_gate(
        config=config,
        config_sha=config_sha,
        preflight_bundle_path=preflight_bundle_path,
        preflight_checksum_path=preflight_checksum_path,
        phase=phase,
        candidate_ids=candidate_ids,
    )
    protocol = load_frozen_research_protocol(
        data_root=data_root,
        config=config,
        config_sha=config_sha,
        m3_config_raw_text=m3_config_raw_text,
        m3_manifest_raw_text=m3_manifest_raw_text,
        robustness_protocol_raw_text=robustness_protocol_raw_text,
        m2_feature_audit_csv_text=m2_feature_audit_csv_text,
    )
    candidates = _select_requested_candidates(config, phase, candidate_ids)
    preflight_skipped_records: dict[str, Any] = {}
    eligible_from_gate = set(str(x) for x in preflight_gate.get("eligible_candidate_ids", []))
    eligible_candidates = []
    for cand in candidates:
        cid = str(cand["candidate_id"])
        if cid in eligible_from_gate:
            eligible_candidates.append(cand)
        else:
            gate_entry = preflight_gate.get("candidate_eligibility", {}).get(cid, {})
            preflight_skipped_records[cid] = {
                "candidate_id": cid,
                "family": cand.get("family"),
                "model_kind": cand.get("model_kind"),
                "feature_representation": cand.get("feature_representation"),
                "stage": "B",
                "status": "SKIPPED",
                "skip_reason": "candidate_not_eligible_in_stage_a_preflight",
                "preflight_ineligibility_reason": gate_entry.get("reason"),
                "folds": [],
                "fold_count_completed": 0,
                "note": "Unverified, failed, blocked or excluded candidate was never admitted to Stage B execution.",
            }
    candidates = eligible_candidates
    if not candidates:
        raise ResearchProtocolError(f"No eligible predeclared candidates available for {phase}")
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
    return _finalize_research_phase_payload(
        started=started,
        config=config,
        phase=phase,
        candidate_records=candidate_records,
        failures=failures,
        metainfo=metainfo,
        preflight_skipped_records=preflight_skipped_records,
        checkpoint_fps=checkpoint_fps,
        preflight_gate=preflight_gate,
        phase_authorization=None,
        time_budget_seconds=time_budget_seconds,
    )


def run_stage_c_validation_phase(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    m3_config_raw_text: str,
    m3_manifest_raw_text: str,
    robustness_protocol_raw_text: str,
    m2_feature_audit_csv_text: str,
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
    """Run only the Stage C 15-fold validation phase behind the explicit authorization gate."""

    started = time.perf_counter()
    phase = "stage_c_validation"
    if phase not in config["gpu_runtime"]["notebook_phase_options"]:
        raise ResearchProtocolError(f"Unsupported M8B research phase: {phase}")
    phase_authorization = enforce_phase_authorization(phase, config=config)
    protocol = load_frozen_research_protocol(
        data_root=data_root,
        config=config,
        config_sha=config_sha,
        m3_config_raw_text=m3_config_raw_text,
        m3_manifest_raw_text=m3_manifest_raw_text,
        robustness_protocol_raw_text=robustness_protocol_raw_text,
        m2_feature_audit_csv_text=m2_feature_audit_csv_text,
    )
    candidates = _select_requested_candidates(config, phase, candidate_ids)
    if not candidates:
        raise ResearchProtocolError(f"No eligible predeclared candidates available for {phase}")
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
    return _finalize_research_phase_payload(
        started=started,
        config=config,
        phase=phase,
        candidate_records=candidate_records,
        failures=failures,
        metainfo=metainfo,
        preflight_skipped_records={},
        checkpoint_fps=checkpoint_fps,
        preflight_gate=None,
        phase_authorization=phase_authorization,
        time_budget_seconds=time_budget_seconds,
    )


def run_stage_d_robustness_phase(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
    m3_config_raw_text: str,
    m3_manifest_raw_text: str,
    robustness_protocol_raw_text: str,
    m2_feature_audit_csv_text: str,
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
    """Run only the Stage D robustness phase behind the explicit authorization gate."""

    started = time.perf_counter()
    phase = "stage_d_robustness"
    if phase not in config["gpu_runtime"]["notebook_phase_options"]:
        raise ResearchProtocolError(f"Unsupported M8B research phase: {phase}")
    phase_authorization = enforce_phase_authorization(phase, config=config)
    protocol = load_frozen_research_protocol(
        data_root=data_root,
        config=config,
        config_sha=config_sha,
        m3_config_raw_text=m3_config_raw_text,
        m3_manifest_raw_text=m3_manifest_raw_text,
        robustness_protocol_raw_text=robustness_protocol_raw_text,
        m2_feature_audit_csv_text=m2_feature_audit_csv_text,
    )
    candidates = _select_requested_candidates(config, phase, candidate_ids)
    if not candidates:
        raise ResearchProtocolError(f"No eligible predeclared candidates available for {phase}")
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
    return _finalize_research_phase_payload(
        started=started,
        config=config,
        phase=phase,
        candidate_records=candidate_records,
        failures=failures,
        metainfo=metainfo,
        preflight_skipped_records={},
        checkpoint_fps=checkpoint_fps,
        preflight_gate=None,
        phase_authorization=phase_authorization,
        time_budget_seconds=time_budget_seconds,
    )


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
    preflight_bundle_path: str | Path | None = None,
    preflight_checksum_path: str | Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if phase not in config["gpu_runtime"]["notebook_phase_options"]:
        raise ResearchProtocolError(f"Unsupported M8B research phase: {phase}")
    preflight_gate = None
    phase_authorization = None
    if phase == "stage_b_screen":
        preflight_gate = verify_preflight_execution_gate(
            config=config,
            config_sha=config_sha,
            preflight_bundle_path=preflight_bundle_path,
            preflight_checksum_path=preflight_checksum_path,
            phase=phase,
            candidate_ids=candidate_ids,
        )
    else:
        phase_authorization = enforce_phase_authorization(phase, config=config)
    protocol = load_frozen_research_protocol(
        data_root=data_root,
        config=config,
        config_sha=config_sha,
        m3_config_raw_text=m3_config_raw_text,
        m3_manifest_raw_text=m3_manifest_raw_text,
        robustness_protocol_raw_text=robustness_protocol_raw_text,
        m2_feature_audit_csv_text=m2_feature_audit_csv_text,
    )
    candidates = select_stage_candidates(config, phase)
    if candidate_ids is not None:
        requested = [str(x) for x in candidate_ids]
        allowed = {c["candidate_id"] for c in candidates}
        bad = [cid for cid in requested if cid not in allowed]
        if bad:
            raise ResearchProtocolError(f"Candidate IDs not predeclared for {phase}: {bad}")
        candidates = [c for c in candidates if c["candidate_id"] in set(requested)]
    preflight_skipped_records: dict[str, Any] = {}
    if phase == "stage_b_screen":
        eligible_from_gate = set(str(x) for x in (preflight_gate or {}).get("eligible_candidate_ids", []))
        eligible_candidates = []
        for cand in candidates:
            cid = str(cand["candidate_id"])
            if cid in eligible_from_gate:
                eligible_candidates.append(cand)
            else:
                gate_entry = (preflight_gate or {}).get("candidate_eligibility", {}).get(cid, {})
                preflight_skipped_records[cid] = {
                    "candidate_id": cid,
                    "family": cand.get("family"),
                    "model_kind": cand.get("model_kind"),
                    "feature_representation": cand.get("feature_representation"),
                    "stage": "B",
                    "status": "SKIPPED",
                    "skip_reason": "candidate_not_eligible_in_stage_a_preflight",
                    "preflight_ineligibility_reason": gate_entry.get("reason"),
                    "folds": [],
                    "fold_count_completed": 0,
                    "note": "Unverified, failed, blocked or excluded candidate was never admitted to Stage B execution.",
                }
        candidates = eligible_candidates
    if not candidates:
        raise ResearchProtocolError(f"No eligible predeclared candidates available for {phase}")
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
    if preflight_skipped_records:
        candidate_records = {**preflight_skipped_records, **candidate_records}
        metainfo["resume_status"]["preflight_skipped_candidate_ids"] = sorted(preflight_skipped_records)
        metainfo["aggregate"]["preflight_skipped_candidate_count"] = len(preflight_skipped_records)
    resume_status = metainfo["resume_status"]
    executed_records = [
        rec for rec in candidate_records.values() if rec.get("status") != "SKIPPED"
    ]
    phase_ok = all(rec.get("status") == "PASS" for rec in executed_records)
    if resume_status.get("budget_stop"):
        phase_status = "RESUMABLE_BUDGET_STOP"
        phase_status_reason = "configured_wall_budget_reached"
    elif failures or not phase_ok:
        phase_status = "PARTIAL"
        phase_status_reason = "executed_candidate_failure_or_incomplete"
    elif preflight_skipped_records:
        phase_status = "PARTIAL"
        phase_status_reason = "all_eligible_candidates_complete_unverified_candidates_skipped"
    else:
        phase_status = "PASS"
        phase_status_reason = "all_selected_candidates_complete_and_preflight_eligible"
    failures_payload = dict(failures)
    for cid, rec in candidate_records.items():
        if rec.get("status") not in {"PASS", "SKIPPED"}:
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
        "preflight_gate": preflight_gate,
        "phase_authorization": phase_authorization,
        "phase_status": phase_status,
        "phase_status_reason": phase_status_reason,
        "preflight_skipped_candidate_ids": sorted(preflight_skipped_records),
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
            "Stage B admits only candidate-level PASS Stage A preflight records; unverified/failed/blocked candidates are skipped and never executed.",
            "Stage B persists each frozen fold result and resource telemetry immediately; first fold is persisted and runtime feasibility assessed before remaining folds.",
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
                sub_val_built = add_one_validation_pseudo_targets(
                    sub_tau,
                    sub_event,
                    np.asarray(sub_val_part.targets.time, dtype=float) - 99.0,
                    np.asarray(sub_val_part.targets.event, dtype=int),
                    float(candidate["pseudo_horizon_days"]),
                    protocol.config["pseudo_observation_adaptation"]["support_policy"],
                )
                sub_val_pseudo = np.asarray(sub_val_built["pseudo"], dtype=float)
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
