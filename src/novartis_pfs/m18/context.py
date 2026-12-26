"""Frozen data, domain masks, stress inputs, K03 reference and integrity context."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m14b.k03 import (
    load_k03_schedule_cache,
    load_m7_checkpoint,
    prediction_map,
)
from novartis_pfs.m18.config import (
    ALL_SCENARIOS,
    FEATURE_BLOCK_STRESSES,
    FROZEN_ROBUSTNESS,
    M18_CONFIG_SCHEMA,
    SCHEDULE_STRESSES,
    sha256_file,
)
from novartis_pfs.m18.store import M18CheckpointStore
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains


class M18IntegrityError(RuntimeError):
    """M18 integrity, isolation or reference failure."""


M8C_CONFIG_PATH = "configs/m8c_clinical_domain_generalization.json"
M8C_CONFIG_SHA256 = "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"
M10_INTEGRITY_CONFIG_PATH = "configs/m10_interpretability_audit.json"
M10_INTEGRITY_CONFIG_SHA256 = "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852"

M18B_AXIS_DOMAINS = {
    "age_at_diagnosis": ("age_under_70", "age_70_or_older"),
    "baseline_ecog_severity": ("baseline_ecog_0_1", "baseline_ecog_2_4"),
    "initial_metastatic_stage": ("initial_stage_IV", "initial_stage_below_IV"),
    "histologic_grade": ("histologic_grade_high", "histologic_grade_low"),
    "documented_nsai_therapy_class": ("nsai_class_yes", "nsai_class_no"),
}


@dataclass
class M18Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    contract: Any
    bundle: Any
    k03_config: dict[str, Any]
    k03_config_sha: str
    dev_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_sources: M5FeatureSources
    raw_main_clean: pd.DataFrame
    targets_lookup: dict[str, tuple[int, float]]
    strata_by_id: dict[str, str]
    domain_masks: dict[str, np.ndarray]
    domain_records: dict[str, dict[str, Any]]
    domain_axis: dict[str, str]
    axis_domains: dict[str, tuple[str, str]]
    stress_sources: dict[str, M5FeatureSources]
    compact_raw_frames: dict[str, pd.DataFrame]
    transfer_raw_frames: dict[str, pd.DataFrame]
    compact_columns: list[str]
    compact_blocks: dict[str, str]
    transfer_columns: list[str]
    transfer_blocks: dict[str, str]
    reference_folds: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    reference_metrics: dict[str, Any] = field(default_factory=dict)
    domain_eligible_on_full_development: dict[str, bool] = field(default_factory=dict)
    store: M18CheckpointStore | None = None


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def verify_protected_evidence(repo_root: Path) -> dict[str, Any]:
    """Verify preserved tracked files, raw CSVs, private hash-only artifacts and notebook hash."""
    m10_path = repo_root / M10_INTEGRITY_CONFIG_PATH
    if not m10_path.is_file() or sha256_file(m10_path) != M10_INTEGRITY_CONFIG_SHA256:
        raise M18IntegrityError("M10 integrity configuration missing or hash mismatch")
    m10_cfg = json.loads(m10_path.read_text(encoding="utf-8"))
    integrity = m10_cfg["integrity_requirements"]
    tracked = integrity["preserved_tracked_files_sha256"]
    raw = integrity["raw_csv_files_sha256"]
    private = integrity["m9_4b_private_artifacts_sha256"]
    mismatches: list[str] = []
    for rel, expected in tracked.items():
        p = repo_root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    raw_mismatches: list[str] = []
    for rel, expected in raw.items():
        p = repo_root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raw_mismatches.append(rel)
    private_present = 0
    private_mismatches: list[str] = []
    for rel, expected in private.items():
        p = repo_root / rel
        if not p.is_file():
            continue
        private_present += 1
        if sha256_file(p) != expected:
            private_mismatches.append(rel)
    if mismatches or raw_mismatches or private_mismatches:
        raise M18IntegrityError(
            "Protected evidence integrity failure: "
            f"tracked_mismatch={len(mismatches)} raw_mismatch={len(raw_mismatches)} "
            f"private_mismatch={len(private_mismatches)}; first={ (mismatches + raw_mismatches + private_mismatches)[:5] }"
        )
    if (repo_root / "submission.csv").exists():
        raise M18IntegrityError("Repository-root submission.csv must remain absent")
    runtime_registry = repo_root / "configs/kaggle_native_runtime_profile_registry.json"
    if not runtime_registry.is_file():
        raise M18IntegrityError("Runtime profile registry missing")
    m18d_cfg = json.loads((repo_root / "configs/m18d_public_notebook_static_audit.json").read_text(encoding="utf-8"))
    notebook = repo_root / m18d_cfg["third_party_notebook"]["expected_local_path"]
    if not notebook.is_file():
        raise M18IntegrityError("Owner-supplied local third-party notebook missing")
    if sha256_file(notebook) != m18d_cfg["third_party_notebook"]["previously_recorded_sha256"]:
        raise M18IntegrityError("Local third-party notebook hash mismatch")
    return {
        "status": "PASS",
        "preserved_tracked_files_checked": len(tracked),
        "raw_csv_files_checked": len(raw),
        "private_m9_4b_artifacts_present_and_hash_verified": private_present,
        "private_m9_4b_artifacts_expected": len(private),
        "private_artifacts_hash_only_no_patient_content_parsed": True,
        "runtime_profile_registry_preserved": True,
        "m10_integrity_config_sha256": M10_INTEGRITY_CONFIG_SHA256,
        "submission_csv_absent": True,
    }


def _load_m18_config_file(repo_root: Path, config_path: Path | str) -> tuple[dict[str, Any], str]:
    from novartis_pfs.m18.config import load_m18_config

    path = Path(config_path)
    if not path.is_absolute():
        path = repo_root / path
    return load_m18_config(path)


def _build_domain_context(
    repo_root: Path, dev_sources: M5FeatureSources, config: Mapping[str, Any]
) -> dict[str, Any]:
    m8c_path = repo_root / M8C_CONFIG_PATH
    if not m8c_path.is_file() or sha256_file(m8c_path) != M8C_CONFIG_SHA256:
        raise M18IntegrityError("M8C pseudo-domain reference config missing or hash mismatch")
    m8c_config = json.loads(m8c_path.read_text(encoding="utf-8"))
    records, masks, notes = build_clinical_pseudo_domains(
        dev_sources=dev_sources, config=m8c_config
    )
    selected_domains: list[str] = []
    axis_domains: dict[str, tuple[str, str]] = {}
    domain_axis: dict[str, str] = {}
    for axis_spec in config["m18b"]["axes"]:
        aid = str(axis_spec["axis_id"])
        domains = tuple(str(d) for d in axis_spec["domains"])
        if aid not in M18B_AXIS_DOMAINS or domains != M18B_AXIS_DOMAINS[aid]:
            raise M18IntegrityError(f"Unexpected M18B axis/domain definition: {aid}")
        axis_domains[aid] = (domains[0], domains[1])
        for d in domains:
            domain_axis[d] = aid
            selected_domains.append(d)
    if set(selected_domains) != set(masks):
        missing = sorted(set(selected_domains) - set(masks))
        if missing:
            raise M18IntegrityError(f"Domain masks missing: {missing}")
    selected_masks = {d: np.asarray(masks[d], dtype=bool) for d in selected_domains}
    selected_records = {str(r["domain"]): dict(r) for r in records if str(r["domain"]) in selected_masks}
    eligible_full = {
        d: str(selected_records[d]["adequacy_status"]) == "eligible_for_pseudo_domain_diagnostic"
        for d in selected_domains
    }
    if not all(eligible_full.values()):
        raise M18IntegrityError(f"M18B/M18C selected domains unexpectedly inadequate: {eligible_full}")
    return {
        "m8c_config_path": M8C_CONFIG_PATH,
        "m8c_config_sha256": M8C_CONFIG_SHA256,
        "domain_masks": selected_masks,
        "domain_records": selected_records,
        "domain_axis": domain_axis,
        "axis_domains": axis_domains,
        "selected_domains": selected_domains,
        "domain_eligible_on_full_development": eligible_full,
        "missing_exclusion_and_availability_notes": notes,
        "protocol_note": "M8C outcome-independent clinical pseudo-domains are registry proxies only, never reconstructed clinical-trial populations.",
    }


def _load_reference_k03(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
    targets_lookup: Mapping[str, tuple[int, float]],
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    ref = config["reference_k03"]
    comp_order = list(ref["component_order"])
    comp_map = dict(ref["component_m7_candidate_ids"])
    tol = float(config["m18a"]["reference_numerical_tolerance"])
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries: list[tuple[tuple[int, int], float]] = []
    frozen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {
        sid: [] for sid in FROZEN_ROBUSTNESS
    }
    schedule_entries: dict[str, list[tuple[tuple[int, int], float]]] = {
        sid: [] for sid in SCHEDULE_STRESSES
    }
    checkpoint_count = 0
    schedule_count = 0
    from novartis_pfs.validation.metric import fold_registry_concordance

    def score_fold(meta: Mapping[str, Any], preds: np.ndarray, label: str) -> dict[str, Any]:
        val_ids = list(meta["val_ids"])
        p = np.asarray(preds, dtype=float).reshape(-1)
        if len(p) != len(val_ids) or not np.isfinite(p).all():
            raise M18IntegrityError(f"Invalid reference prediction: {label}")
        ev = np.asarray([targets_lookup[pid][0] for pid in val_ids], dtype=int)
        tm = np.asarray([targets_lookup[pid][1] for pid in val_ids], dtype=float)
        s = fold_registry_concordance(tm, p, ev)
        if int(s.n) != int(meta["expected"]["n_patients"]):
            raise M18IntegrityError(f"Reference fold n mismatch: {label}")
        return {
            "c_index": float(s.c_index),
            "n_patients": int(s.n),
            "events": int(s.events),
            "censored": int(s.censored),
            "comparable_pairs": int(s.comparable_pairs),
        }

    for key in sorted(fold_index):
        meta = fold_index[key]
        val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_frozen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in FROZEN_ROBUSTNESS}
        comp_frozen_raw: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in FROZEN_ROBUSTNESS}
        for comp in comp_order:
            cid = comp_map[comp]
            raw_ckpt = load_m7_checkpoint(repo_root, ref, cid, key, split_fp)
            checkpoint_count += 1
            cmap = prediction_map(raw_ckpt["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M18IntegrityError(f"M7 clean ID mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw_ckpt["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not np.isfinite(train_ref).all():
                raise M18IntegrityError(f"M7 training reference invalid: {cid}:{key}")
            norm = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(norm.transform(raw_clean), dtype=float)
            if set(raw_ckpt["scenario_predictions"]) != set(FROZEN_ROBUSTNESS):
                raise M18IntegrityError(f"M7 frozen scenario keys mismatch: {cid}:{key}")
            for sid in FROZEN_ROBUSTNESS:
                smap = prediction_map(raw_ckpt["scenario_predictions"][sid])
                raw_s = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_frozen_raw[sid][comp] = raw_s
                comp_frozen_norm[sid][comp] = np.asarray(norm.transform(raw_s), dtype=float)
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = score_fold(meta, clean_ens, f"REF_K03:clean:{key}")
        clean_entries.append((key, clean_score["c_index"]))
        scenario_predictions: dict[str, np.ndarray] = {"clean": clean_ens.astype(float)}
        for sid in FROZEN_ROBUSTNESS:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            scenario_predictions[sid] = ens.astype(float)
            frozen_entries[sid].append((key, score_fold(meta, ens, f"REF_K03:{sid}:{key}")["c_index"]))
        sched = load_k03_schedule_cache(repo_root, ref, key, split_fp)
        schedule_count += 1
        if float(np.max(np.abs(np.asarray(sched["clean"], dtype=float) - clean_ens))) > tol:
            raise M18IntegrityError(f"K03 schedule cache clean mismatch: {key}")
        for sid in SCHEDULE_STRESSES:
            arr = np.asarray(sched[f"scenario_{sid}"], dtype=float)
            scenario_predictions[sid] = arr.astype(float)
            schedule_entries[sid].append((key, score_fold(meta, arr, f"REF_K03:{sid}:{key}")["c_index"]))
        folds[key] = {
            "val_ids": val_ids,
            "train_ids": list(meta["train_ids"]),
            "component_norm_clean": comp_norm_clean,
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_frozen_norm": comp_frozen_norm,
            "component_frozen_raw": comp_frozen_raw,
            "clean": clean_ens.astype(float),
            "clean_score": clean_score,
            "scenario_predictions": scenario_predictions,
        }

    if checkpoint_count != int(ref["expected_component_checkpoints"]):
        raise M18IntegrityError(f"Expected 45 M7 checkpoints, verified {checkpoint_count}")
    if schedule_count != int(ref["expected_schedule_caches"]):
        raise M18IntegrityError(f"Expected 15 schedule caches, verified {schedule_count}")

    def primary_from_rows(rows: list[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
        by_rep: dict[int, list[float]] = {}
        for (seed, _fold), value in rows:
            by_rep.setdefault(int(seed), []).append(float(value))
        rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
        return float(np.mean(list(rep_means.values()))), rep_means

    clean_primary, clean_repeats = primary_from_rows(clean_entries)
    frozen_primary = {sid: primary_from_rows(rows)[0] for sid, rows in frozen_entries.items()}
    schedule_primary = {sid: primary_from_rows(rows)[0] for sid, rows in schedule_entries.items()}
    worst_frozen = min(frozen_primary, key=lambda s: (frozen_primary[s], s))
    worst_schedule = min(schedule_primary, key=lambda s: (schedule_primary[s], s))
    mean_frozen = float(np.mean(list(frozen_primary.values())))
    mean_schedule = float(np.mean(list(schedule_primary.values())))
    exp = config["expected_k03_reference"]
    checks = {
        "clean_primary": abs(clean_primary - float(exp["clean_primary"])) <= tol,
        "repeat_2027_primary": abs(clean_repeats[2027] - float(exp["repeat_2027_primary"])) <= tol,
        "worst_frozen_scenario": worst_frozen == exp["worst_frozen_scenario"],
        "worst_frozen_primary": abs(frozen_primary[worst_frozen] - float(exp["worst_frozen_primary"])) <= tol,
        "mean_frozen_primary": abs(mean_frozen - float(exp["mean_frozen_primary"])) <= tol,
        "worst_schedule_scenario": worst_schedule == exp["worst_schedule_scenario"],
        "worst_schedule_primary": abs(schedule_primary[worst_schedule] - float(exp["worst_schedule_primary"])) <= 1e-8,
        "mean_schedule_primary": abs(mean_schedule - float(exp["mean_schedule_primary"])) <= 1e-8,
    }
    if not all(checks.values()):
        raise M18IntegrityError(f"K03 reference reconstruction failed: {checks}")
    metrics = {
        "status": "PASS",
        "all_reference_checks_passed": True,
        "checks": checks,
        "numerical_parity_tolerance": tol,
        "m7_component_checkpoints_verified": checkpoint_count,
        "k03_schedule_caches_verified": schedule_count,
        "reconstructed_clean_primary": clean_primary,
        "reconstructed_clean_repeat_means": {str(k): v for k, v in sorted(clean_repeats.items())},
        "reconstructed_worst_frozen_scenario": worst_frozen,
        "reconstructed_worst_frozen_primary": frozen_primary[worst_frozen],
        "reconstructed_mean_frozen_primary": mean_frozen,
        "reconstructed_worst_schedule_scenario": worst_schedule,
        "reconstructed_worst_schedule_primary": schedule_primary[worst_schedule],
        "reconstructed_mean_schedule_primary": mean_schedule,
        "frozen_scenario_primaries": frozen_primary,
        "schedule_scenario_primaries": schedule_primary,
        "component_definitions": {
            "component_order": comp_order,
            "component_m7_candidate_ids": comp_map,
            "components_a_b_compact_blocks": ["clinical_baseline", "ecog"],
            "component_c_feature_space": "F_SHARED_TRANSFER_V2",
            "normalization": "training-reference empirical CDF midrank fitted on outer-training component predictions",
            "aggregation": "equal one-third average of normalized component predictions",
            "prediction_direction": "higher means greater progression risk (earlier progression)",
        },
        "k03_config_sha256": ref["config_sha256"],
        "m7_checkpoint_root": ref["m7_checkpoint_root"],
    }
    return folds, metrics


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m18_strategic_reset.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m18",
) -> M18Context:
    root = Path(repo_root).resolve()
    config, config_sha = _load_m18_config_file(root, config_path)
    integrity = verify_protected_evidence(root)
    data = Path(data_root)
    if not data.is_absolute():
        data = root / data
    validation = config["validation"]
    contract, bundle = verify_frozen_m3_framework(
        data,
        root / validation["m3_config_path"],
        root / validation["m3_fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M18IntegrityError("Frozen development/confirmation partition mismatch")
    from novartis_pfs.deployment.k03_pipeline import (
        development_membership_sha256,
        load_k03_config,
    )
    if development_membership_sha256(dev_ids) != validation["development_membership_sha256"]:
        raise M18IntegrityError("Development membership hash mismatch")
    if sha256_file(root / "configs/k03_calibration.json") != config["reference_k03"]["config_sha256"]:
        raise M18IntegrityError("K03 config hash mismatch")
    k03_config, k03_sha = load_k03_config(root / "configs/k03_calibration.json")
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M18IntegrityError("Loaded K03 config hash mismatch")

    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M18IntegrityError("Frozen fold count mismatch")

    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M18IntegrityError("Development feature source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame([raw_map[p] for p in dev_ids], columns=list(raw_main.columns))
    targets_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    strata_by_id = {str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()}

    domain_ctx = _build_domain_context(root, dev_sources, config)
    protocol = json.loads(
        (root / validation["m3_robustness_protocol_path"]).read_text(encoding="utf-8")
    )
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS) != set(scenario_specs):
        raise M18IntegrityError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if set(SCHEDULE_STRESSES) != set(schedule_defs):
        raise M18IntegrityError("Schedule stress scenario set mismatch")
    stress_sources: dict[str, M5FeatureSources] = {"clean": dev_sources}
    for sid in ALL_SCENARIOS:
        stressed, _raw, _meta = apply_m12c_stress(
            dev_sources=dev_sources,
            raw_main_clean=raw_main_clean,
            scenario_id=sid,
            scenario_specs=scenario_specs,
            schedule_defs=schedule_defs,
        )
        stress_sources[sid] = stressed

    probe_transfer = build_m5_feature_dataset(
        dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    transfer_columns = list(probe_transfer.X.columns)
    transfer_blocks = {str(k): str(v) for k, v in probe_transfer.manifest["feature_blocks"].items()}
    transfer_raw_frames: dict[str, pd.DataFrame] = {"clean": probe_transfer.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds = build_m5_feature_dataset(
            stress_sources[sid], feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
        )
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(dev_ids):
            raise M18IntegrityError(f"Transfer feature alignment mismatch: {sid}")
        if list(ds.X.columns) != transfer_columns:
            raise M18IntegrityError(f"Transfer feature column mismatch: {sid}")
        transfer_raw_frames[sid] = ds.X.reset_index(drop=True)

    probe_compact = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    compact_columns = list(probe_compact.X.columns)
    compact_blocks = {str(k): str(v) for k, v in probe_compact.manifest["feature_blocks"].items()}
    if transfer_raw_frames["clean"][compact_columns].reset_index(drop=True).equals(
        probe_compact.X.reset_index(drop=True)
    ) is False:
        raise M18IntegrityError("Compact transfer feature derivation mismatch")
    compact_raw_frames: dict[str, pd.DataFrame] = {
        label: frame[compact_columns].reset_index(drop=True)
        for label, frame in transfer_raw_frames.items()
    }

    fingerprint = hashlib.sha256(
        (config_sha + "|" + config["starting_checkpoint"] + "|" + config["m18d_local_update_checkpoint"]).encode("utf-8")
    ).hexdigest()
    art = Path(artifacts_root)
    if not art.is_absolute():
        art = root / art
    store = M18CheckpointStore(art, fingerprint, config_sha)

    reference_folds, reference_metrics = _load_reference_k03(
        repo_root=root,
        config=config,
        fold_index=fold_index,
        targets_lookup=targets_lookup,
    )
    reference_metrics["integrity_verification"] = integrity
    return M18Context(
        repo_root=root,
        data_root=data,
        artifacts_root=art,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        contract=contract,
        bundle=bundle,
        k03_config=k03_config,
        k03_config_sha=k03_sha,
        dev_ids=dev_ids,
        fold_index=fold_index,
        dev_sources=dev_sources,
        raw_main_clean=raw_main_clean,
        targets_lookup=targets_lookup,
        strata_by_id=strata_by_id,
        domain_masks=domain_ctx["domain_masks"],
        domain_records=domain_ctx["domain_records"],
        domain_axis=domain_ctx["domain_axis"],
        axis_domains=domain_ctx["axis_domains"],
        stress_sources=stress_sources,
        compact_raw_frames=compact_raw_frames,
        transfer_raw_frames=transfer_raw_frames,
        compact_columns=compact_columns,
        compact_blocks=compact_blocks,
        transfer_columns=transfer_columns,
        transfer_blocks=transfer_blocks,
        reference_folds=reference_folds,
        reference_metrics=reference_metrics,
        domain_eligible_on_full_development=domain_ctx["domain_eligible_on_full_development"],
        store=store,
    )


def json_safe(value: Any) -> Any:
    return _json_safe(value)
