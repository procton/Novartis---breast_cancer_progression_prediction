"""M19 campaign context preparation and resumable CPU-only execution."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import load_k03_config
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.m9.support import pair_complementarity_metrics
from novartis_pfs.validation.metric import within_study_concordance
from scipy.stats import pearsonr, spearmanr

from .config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EXPECTED_DELIVERABLES,
    FACTORIAL_ORDER,
    FACTORIAL_PANEL,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    K03_COMPONENTS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M19_ACCEPTED_PREVIOUS_STATUS,
    M19_IMPLEMENTATION_VERSION,
    M19_STARTING_CHECKPOINT,
    RESIDUAL_ORDER,
    RESIDUAL_PANEL,
    canonical_json,
    compact_canonical_json,
    load_m19_config,
    sha256_file,
    sha256_text,
)
from .crossfit import ensure_inner_crossfit
from .features import (
    BASE_COMPACT_COLUMNS,
    M19FeatureError,
    Z_PRIOR_ACQUISITION_PROXY_COLUMNS,
    Z_TOX_COLUMNS,
    Z_TOX_EXCLUDED_COLUMNS,
    audit_prior_features,
    build_master_frames_by_scenario,
    build_scenario_definitions,
    build_stress_inputs,
    build_transfer_frames_by_scenario,
    make_z_tox_manifest,
    prior_modalities_available,
    slice_by_ids,
    toxicity_modality_available,
)
from .objectives import (
    M19ObjectiveError,
    build_inner_group_objective_data,
)
from .reference import (
    build_novelty_audit,
    build_protected_evidence_audit,
    build_reference_verification_report,
    load_k03_references,
)
from .residual import (
    M19ResidualError,
    apply_residual_correction,
    fit_residual_correction,
    residual_feature_frame_for_ids,
)
from .store import M19Store
from .verification import run_stage_b0_verification

M8C_CONFIG_PATH = "configs/m8c_clinical_domain_generalization.json"
M8C_CONFIG_SHA256 = "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"


class M19ExperimentError(RuntimeError):
    """M19 campaign execution, integrity or protocol failure."""


class M19BudgetError(M19ExperimentError):
    """Campaign wall budget exhausted; checkpoints remain resumable."""


@dataclass
class M19Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    k03_config: dict[str, Any]
    k03_config_sha: str
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_sources: M5FeatureSources
    raw_main_clean: pd.DataFrame
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    scenario_specs: dict[str, Any]
    schedule_defs: dict[str, dict[str, Any]]
    stress_inputs: dict[str, dict[str, Any]]
    master_frames: dict[str, pd.DataFrame]
    transfer_frames: dict[str, pd.DataFrame]
    transfer_same_as_clean: dict[str, bool]
    compact_frames: dict[str, pd.DataFrame]
    compact_blocks: dict[str, str]
    transfer_blocks: dict[str, str]
    reference_bundle: dict[str, Any]
    reference_folds: dict[tuple[int, int], dict[str, Any]]
    m12c_candidate_folds: dict[tuple[int, int], dict[str, Any]]
    m12c_feature_manifest: dict[str, Any]
    z_tox_manifest: dict[str, Any]
    z_prior_audit: dict[str, Any]
    domain_masks: dict[str, np.ndarray]
    domain_records: dict[str, dict[str, Any]]
    domain_axis: dict[str, str]
    axis_domains: dict[str, tuple[str, str]]
    domain_names: list[str]
    strata_by_id: dict[str, str]
    protected_audit: dict[str, Any] = field(default_factory=dict)
    store: M19Store | None = None


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sanitize_report(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize_report(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_report(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize_report(value.tolist())
    return value


def write_report(path: Path, payload: Mapping[str, Any]) -> str:
    text = canonical_json(_sanitize_report(payload))
    _atomic_write_text(path, text)
    return sha256_text(text)


def _load_domains(context: M19Context) -> None:
    repo = context.repo_root
    m8c_path = repo / M8C_CONFIG_PATH
    if not m8c_path.is_file() or sha256_file(m8c_path) != M8C_CONFIG_SHA256:
        raise M19ExperimentError("M8C pseudo-domain reference config missing or hash mismatch")
    m8c_cfg = json.loads(m8c_path.read_text(encoding="utf-8"))
    records, masks, notes = build_clinical_pseudo_domains(
        dev_sources=context.dev_sources, config=m8c_cfg
    )
    m18_cfg = context.config.get("domain_evaluation", {})
    axes = m18_cfg.get("axes")
    if not axes:
        raise M19ExperimentError("M19 config missing domain evaluation axes")
    selected: list[str] = []
    domain_axis: dict[str, str] = {}
    axis_domains: dict[str, tuple[str, str]] = {}
    for axis_spec in axes:
        aid = str(axis_spec["axis_id"])
        domains = tuple(str(d) for d in axis_spec["domains"])
        axis_domains[aid] = (domains[0], domains[1])
        for d in domains:
            domain_axis[d] = aid
            selected.append(d)
    missing_domains = sorted(set(selected) - set(masks))
    if missing_domains:
        raise M19ExperimentError(f"M19 domain masks missing: {missing_domains}")
    selected_masks = {d: np.asarray(masks[d], dtype=bool) for d in selected}
    selected_records = {str(r["domain"]): dict(r) for r in records if str(r["domain"]) in selected_masks}
    if set(selected_records) != set(selected_masks):
        raise M19ExperimentError("M19 domain records mismatch")
    eligible = {
        d: str(selected_records[d].get("adequacy_status")) == "eligible_for_pseudo_domain_diagnostic"
        for d in selected
    }
    if not all(eligible.values()):
        raise M19ExperimentError(f"M19 selected domains unexpectedly inadequate: {eligible}")
    context.domain_masks = selected_masks
    context.domain_records = selected_records
    context.domain_axis = domain_axis
    context.axis_domains = axis_domains
    context.domain_names = selected


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m19_asymmetric_residual_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m19",
) -> M19Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m19_config(cfg_path)
    fingerprint = sha256_text(config_sha + "|" + M19_STARTING_CHECKPOINT)
    store = M19Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint,
        config_sha,
    )
    validation = config["validation"]
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    for key, hkey in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / validation[key]
        if not p.is_file() or sha256_file(p) != validation[hkey]:
            raise M19ExperimentError(f"M3 frozen file missing or hash mismatch: {validation[key]}")
    contract, bundle = verify_frozen_m3_framework(
        data, root / validation["m3_config_path"], root / validation["m3_fold_manifest_path"]
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M19ExperimentError("Frozen 974/172 development/confirmation partition mismatch")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M19ExperimentError("K03 reference config hash mismatch")
    m12c_sha = sha256_file(root / config["m12c_reference"]["config_path"])
    if m12c_sha != config["m12c_reference"]["config_sha256"]:
        raise M19ExperimentError("M12C reference config hash mismatch")
    m12c_manifest_path = root / config["m12c_reference"]["feature_manifest_path"]
    if not m12c_manifest_path.is_file() or sha256_file(m12c_manifest_path) != config["m12c_reference"]["feature_manifest_sha256"]:
        raise M19ExperimentError("M12C feature manifest missing or hash mismatch")
    m12c_manifest = json.loads(m12c_manifest_path.read_text(encoding="utf-8"))
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M19ExperimentError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame(
        [raw_map[p] for p in dev_ids], columns=list(raw_main.columns)
    ).reset_index(drop=True)
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            inner_folds = []
            for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                inner_folds.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "train_ids": sorted(str(v) for v in inner.training_ids),
                        "val_ids": sorted(str(v) for v in inner.validation_ids),
                    }
                )
            if len(inner_folds) != 3:
                raise M19ExperimentError("Frozen outer fold must have exactly 3 inner folds")
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "inner_folds": inner_folds,
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M19ExperimentError("Frozen fold count mismatch")
    scenario_defs = build_scenario_definitions(
        root, root / validation["m3_robustness_protocol_path"]
    )
    scenario_specs = scenario_defs["scenario_specs"]
    schedule_defs = scenario_defs["schedule_defs"]
    stress_inputs = build_stress_inputs(
        dev_sources=dev_sources,
        raw_main_clean=raw_main_clean,
        scenario_specs=scenario_specs,
        schedule_defs=schedule_defs,
    )
    # Build compact frames for clean and all stresses using accepted M5 compact space.
    clean_ds_c = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    compact_columns = list(clean_ds_c.X.columns)
    compact_blocks = {str(k): str(v) for k, v in clean_ds_c.manifest["feature_blocks"].items()}
    compact_frames: dict[str, pd.DataFrame] = {"clean": clean_ds_c.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds = build_m5_feature_dataset(
            stress_inputs[sid]["sources"],
            blocks=["clinical_baseline", "ecog"],
            acquisition_restricted=True,
        )
        frame = ds.X.reset_index(drop=True)
        if list(frame.columns) != compact_columns:
            raise M19ExperimentError(f"Compact stress columns mismatch: {sid}")
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(dev_ids):
            raise M19ExperimentError(f"Compact stress alignment mismatch: {sid}")
        compact_frames[sid] = frame
    transfer_frames, transfer_same, transfer_blocks = build_transfer_frames_by_scenario(
        stress_inputs=stress_inputs, patient_ids=dev_ids
    )
    master_frames = build_master_frames_by_scenario(
        stress_inputs=stress_inputs, patient_ids=dev_ids
    )
    # Verify master clean base columns equal compact clean feature frame.
    base_master = master_frames["clean"].loc[:, list(BASE_COMPACT_COLUMNS)]
    if not np.allclose(
        base_master.to_numpy(dtype=float),
        compact_frames["clean"].loc[:, list(BASE_COMPACT_COLUMNS)].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise M19ExperimentError("Master frame base block disagrees with compact feature frame")
    context = M19Context(
        repo_root=root,
        data_root=data,
        artifacts_root=Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        k03_config=k03_config,
        k03_config_sha=k03_sha,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_sources=dev_sources,
        raw_main_clean=raw_main_clean,
        dev_target_lookup=dev_target_lookup,
        fold_index=fold_index,
        scenario_specs=scenario_specs,
        schedule_defs=schedule_defs,
        stress_inputs=stress_inputs,
        master_frames=master_frames,
        transfer_frames=transfer_frames,
        transfer_same_as_clean=transfer_same,
        compact_frames=compact_frames,
        compact_blocks=compact_blocks,
        transfer_blocks=transfer_blocks,
        reference_bundle={},
        reference_folds={},
        m12c_candidate_folds={},
        m12c_feature_manifest=m12c_manifest,
        z_tox_manifest=make_z_tox_manifest(m12c_manifest),
        z_prior_audit=audit_prior_features(master_frames["clean"], transfer_frames["clean"]),
        domain_masks={},
        domain_records={},
        domain_axis={},
        axis_domains={},
        domain_names=[],
        strata_by_id={
            str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()
        },
        store=store,
    )
    reference_bundle = load_k03_references(context)
    context.reference_bundle = reference_bundle
    context.reference_folds = reference_bundle["folds"]
    context.m12c_candidate_folds = reference_bundle["m12c_candidate_folds"]
    _load_domains(context)
    context.protected_audit = build_protected_evidence_audit(context)
    return context


# ---------------------------------------------------------------------------
# M19B fold execution
# ---------------------------------------------------------------------------


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    val = pearsonr(a, b).statistic
    return float(val) if val is not None and np.isfinite(val) else None


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    val = spearmanr(a, b).statistic
    return float(val) if val is not None and np.isfinite(val) else None


def _correction_stats(raw: np.ndarray, centered: np.ndarray, final: np.ndarray) -> dict[str, Any]:
    q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    return {
        "raw_mean": float(np.mean(raw)),
        "raw_sd_ddof1": float(np.std(raw, ddof=1)) if len(raw) > 1 else 0.0,
        "centered_mean": float(np.mean(centered)),
        "centered_sd_ddof1": float(np.std(centered, ddof=1)) if len(centered) > 1 else 0.0,
        "final_mean": float(np.mean(final)),
        "final_sd_ddof1": float(np.std(final, ddof=1)) if len(final) > 1 else 0.0,
        "final_mean_abs": float(np.mean(np.abs(final))),
        "final_min": float(np.min(final)),
        "final_max": float(np.max(final)),
        "raw_quantiles": {f"q{int(round(x*100)):02d}": float(np.quantile(raw, x)) for x in q},
        "final_quantiles": {f"q{int(round(x*100)):02d}": float(np.quantile(final, x)) for x in q},
        "saturated_low_count": int(np.sum(centered < -0.05)),
        "saturated_high_count": int(np.sum(centered > 0.05)),
        "saturated_at_boundary_count": int(np.sum(np.abs(centered) >= 0.05)),
        "saturated_at_boundary_fraction": float(np.mean(np.abs(centered) >= 0.05)),
        "clipped_fraction": float(np.mean(np.abs(final) >= 0.05 - 1e-15)),
        "any_cap_saturation": bool(np.any(np.abs(centered) > 0.05)),
    }


def ensure_m19b_fold(context: Any, store: Any, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_m19b(key, split_fp)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    inner = ensure_inner_crossfit(context, store, key)
    outer_train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    matrix = np.asarray(inner["component_scores"], dtype=float)
    if matrix.shape[0] != len(outer_train_ids) or matrix.shape[1] != 3:
        raise M19ExperimentError("Inner cross-fit matrix shape mismatch")
    r = np.mean(matrix, axis=1)
    inner_group = np.asarray(inner["inner_group_values"], dtype=int)
    if len(inner_group) != len(outer_train_ids):
        raise M19ExperimentError("Inner group assignment length mismatch")
    ev_train = np.asarray([context.dev_target_lookup[p][0] for p in outer_train_ids], dtype=int)
    tm_train = np.asarray([context.dev_target_lookup[p][1] for p in outer_train_ids], dtype=float)
    data = build_inner_group_objective_data(
        r=r, event=ev_train, time=tm_train, inner_group=inner_group
    )
    tox_avail = {
        sid: toxicity_modality_available(context.stress_inputs[sid]["raw_main"])
        for sid in ["clean", *ALL_SCENARIOS]
    }
    prior_avail = {
        sid: prior_modalities_available(context.stress_inputs[sid]["sources"])
        for sid in ["clean", *ALL_SCENARIOS]
    }
    feature_sets = {
        "Z_TOX": list(Z_TOX_COLUMNS),
        "Z_PRIOR": list(context.z_prior_audit["included_columns"]),
    }
    # Build training raw frames once per feature set.
    raw_train_by_fs = {
        fs: residual_feature_frame_for_ids(
            context.master_frames["clean"], cols, outer_train_ids, context.dev_ids
        )
        for fs, cols in feature_sets.items()
    }
    val_ids_outcomes = {
        "event": np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
        "time": np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
    }
    ref_fold = context.reference_folds[key]
    candidates_payload: dict[str, Any] = {}
    for row in RESIDUAL_PANEL:
        cid = row["candidate_id"]
        if cid == "REF_K03":
            continue
        fs = str(row["features"])
        correction = str(row["correction"])
        cols = feature_sets[fs]
        model = fit_residual_correction(
            raw_train_z=raw_train_by_fs[fs],
            feature_columns=cols,
            data=data,
            correction=correction,
            feature_set=fs,
            permutation_groups=inner_group if correction == "xgboost_permuted" else None,
        )
        scenario_scores: dict[str, float] = {}
        scenario_structural: dict[str, bool] = {}
        clean_out: dict[str, Any] | None = None
        clean_k03: np.ndarray | None = None
        for sid in ["clean", *ALL_SCENARIOS]:
            raw_val = residual_feature_frame_for_ids(
                context.master_frames[sid], cols, val_ids, context.dev_ids
            )
            avail = tox_avail[sid] if fs == "Z_TOX" else prior_avail[sid]
            k03 = (
                np.asarray(ref_fold["clean"], dtype=float)
                if sid == "clean"
                else np.asarray(ref_fold["scenario_predictions"][sid], dtype=float)
            )
            out = apply_residual_correction(
                model,
                raw_query_z=raw_val,
                k03_risk=k03,
                required_modality_available=avail,
            )
            score = None
            from .diagnostics import score_predictions

            score = score_predictions(context, key, out["final_risk"], f"{cid}:{sid}:{key}")
            if sid == "clean":
                clean_out = out
                clean_k03 = k03
            else:
                scenario_scores[sid] = float(score)
                scenario_structural[sid] = bool(out["structural_fallback_zero_correction"])
        assert clean_out is not None and clean_k03 is not None
        raw_corr = np.asarray(clean_out["correction_raw"], dtype=float)
        cen_corr = np.asarray(clean_out["correction_centered"], dtype=float)
        fin_corr = np.asarray(clean_out["correction_final"], dtype=float)
        final_risk = np.asarray(clean_out["final_risk"], dtype=float)
        clean_stats = _correction_stats(raw_corr, cen_corr, fin_corr)
        comp_norm = ref_fold["component_clean_norm"]
        corr_diag = {
            "pearson_with_k03_risk_final_correction": _safe_pearson(fin_corr, clean_k03),
            "spearman_with_k03_risk_final_correction": _safe_spearman(fin_corr, clean_k03),
            "pearson_with_k03_risk_raw_correction": _safe_pearson(raw_corr, clean_k03),
            "spearman_with_k03_risk_raw_correction": _safe_spearman(raw_corr, clean_k03),
        }
        for comp in K03_COMPONENTS:
            arr = np.asarray(comp_norm[comp], dtype=float)
            corr_diag[f"pearson_with_{comp}_final_correction"] = _safe_pearson(fin_corr, arr)
            corr_diag[f"spearman_with_{comp}_final_correction"] = _safe_spearman(fin_corr, arr)
        comp_pair = pair_complementarity_metrics(
            candidate=final_risk,
            reference=clean_k03,
            event=val_ids_outcomes["event"],
            time=val_ids_outcomes["time"],
        )
        from .diagnostics import margin_band_diagnostics

        bands = margin_band_diagnostics(
            k03=clean_k03,
            candidate=final_risk,
            event=val_ids_outcomes["event"],
            time=val_ids_outcomes["time"],
        )
        # Prediction tie diagnostics on clean validation.
        n = len(val_ids)
        unique_final = int(len(np.unique(final_risk)))
        unique_k03 = int(len(np.unique(clean_k03)))
        from novartis_pfs.modeling.m6_models import build_comparable_pairs

        a_idx, b_idx = build_comparable_pairs(
            val_ids_outcomes["event"], val_ids_outcomes["time"]
        )
        pair_tie_final = float(np.mean(final_risk[a_idx] == final_risk[b_idx]))
        pair_tie_k03 = float(np.mean(clean_k03[a_idx] == clean_k03[b_idx]))
        candidates_payload[cid] = {
            "candidate_id": cid,
            "feature_set": fs,
            "correction": correction,
            "clean_c_index": float(
                score_predictions(context, key, final_risk, f"{cid}:clean:{key}")
            ),
            "clean_predictions": [float(v) for v in final_risk],
            "clean_k03_predictions": [float(v) for v in clean_k03],
            "clean_correction_raw": [float(v) for v in raw_corr],
            "clean_correction_centered": [float(v) for v in cen_corr],
            "clean_correction_final": [float(v) for v in fin_corr],
            "clean_correction_stats": clean_stats,
            "clean_final_prediction_range": {
                "min": float(np.min(final_risk)),
                "max": float(np.max(final_risk)),
                "mean": float(np.mean(final_risk)),
                "sd_ddof1": float(np.std(final_risk, ddof=1)),
                "not_clipped_to_unit_interval": bool(
                    float(np.min(final_risk)) < 0.0 or float(np.max(final_risk)) > 1.0
                ),
            },
            "clean_correlations": corr_diag,
            "clean_pair_complementarity": comp_pair,
            "clean_margin_bands": bands,
            "clean_tie_diagnostics": {
                "unique_final_predictions": unique_final,
                "unique_final_fraction": float(unique_final / n),
                "unique_k03_predictions": unique_k03,
                "unique_k03_fraction": float(unique_k03 / n),
                "comparable_pair_tie_fraction_final": pair_tie_final,
                "comparable_pair_tie_fraction_k03": pair_tie_k03,
            },
            "clean_structural_fallback_zero_correction": bool(
                clean_out["structural_fallback_zero_correction"]
            ),
            "scenario_scores": scenario_scores,
            "scenario_structural_fallback_zero_correction": scenario_structural,
            "model_fit_diagnostics": model["fit_diagnostics"],
            "preprocessor_metadata": model["preprocessor_metadata"],
            "permutation_metadata": model["permutation"],
            "model_fingerprint": model["model_fingerprint"],
        }
    runtime = float(time.perf_counter() - t0)
    payload = {
        "outer_train_n": len(outer_train_ids),
        "validation_n": len(val_ids),
        "k03_crossfit_risk_summary": {
            "mean": float(np.mean(r)),
            "sd_ddof0": float(np.std(r, ddof=0)),
            "min": float(np.min(r)),
            "max": float(np.max(r)),
        },
        "inner_group_counts": {str(g): int(np.sum(inner_group == g)) for g in (0, 1, 2)},
        "pair_counts_by_inner_fold": list(data.group_pair_counts),
        "pair_total": int(len(data.pairs_i)),
        "availability_by_scenario": {
            sid: {"Z_TOX": bool(tox_avail[sid]), "Z_PRIOR": bool(prior_avail[sid])}
            for sid in ["clean", *ALL_SCENARIOS]
        },
        "candidates": candidates_payload,
        "runtime_seconds": runtime,
    }
    return store.save_m19b(key, split_fp, payload)


def run_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m19_asymmetric_residual_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m19",
    skip_campaign: bool = False,
) -> dict[str, Any]:
    """Execute the full M19 campaign, writing aggregate reports and private checkpoints."""
    campaign_start = time.perf_counter()
    t_prepare = time.perf_counter()
    context = prepare_context(
        repo_root=repo_root,
        config_path=config_path,
        data_root=data_root,
        artifacts_root=artifacts_root,
    )
    prepare_seconds = float(time.perf_counter() - t_prepare)
    store = context.store
    assert store is not None
    repo = context.repo_root
    # Stage B0 synthetic verification before any residual candidate outcome evaluation.
    t_verify = time.perf_counter()
    verification = run_stage_b0_verification(repo_root=repo)
    verification_seconds = float(time.perf_counter() - t_verify)
    write_report(repo / "reports/m19b_objective_verification.json", verification)
    if not verification["all_checks_passed"]:
        raise M19ExperimentError(
            f"Stage B0 objective verification failed: {verification['failed_checks']}"
        )
    # Stage 0 reference and audit reports.
    t_stage0 = time.perf_counter()
    reference_report = build_reference_verification_report(
        context, reference_bundle=context.reference_bundle
    )
    write_report(repo / "reports/m19_reference_verification.json", reference_report)
    novelty_report = build_novelty_audit(context)
    write_report(repo / "reports/m19_novelty_audit.json", novelty_report)
    protected_report = dict(context.protected_audit)
    write_report(repo / "reports/m19_protected_evidence_audit.json", protected_report)
    stage0_seconds = float(time.perf_counter() - t_stage0)
    if skip_campaign:
        return {
            "status": "M19_PARTIAL_RESUMABLE",
            "reason": "skip_campaign requested",
            "config_sha256": context.config_sha,
        }
    # Incremental fold execution.
    keys = sorted(context.fold_index)
    budget = int(context.config["resource_policy"]["initial_campaign_wall_budget_seconds"])
    probe_key = (2027, 0)
    ordered = [probe_key] + [k for k in keys if k != probe_key]
    first_probe: dict[str, Any] | None = None
    from .asymmetric import ensure_m19a_fold

    for idx, key in enumerate(ordered):
        if time.perf_counter() - campaign_start > budget:
            raise M19BudgetError(
                f"M19 wall budget exhausted after {time.perf_counter() - campaign_start:.1f}s"
            )
        t_fold = time.perf_counter()
        ensure_m19a_fold(context, store, key)
        ensure_inner_crossfit(context, store, key)
        ensure_m19b_fold(context, store, key)
        if key == probe_key and first_probe is None:
            first_probe = {
                "fold_key": [key[0], key[1]],
                "wall_seconds": float(time.perf_counter() - t_fold),
                "peak_rss_kib_after_probe": _peak_rss_kib(),
            }
    campaign_seconds = float(time.perf_counter() - campaign_start)
    from .reporting import build_and_write_all_reports

    result = build_and_write_all_reports(
        context,
        store,
        reference_report=reference_report,
        novelty_report=novelty_report,
        protected_report=protected_report,
        objective_verification=verification,
        campaign_seconds=campaign_seconds,
        first_probe=first_probe,
        source_context="fresh_or_resumed_fold_execution",
        prepare_seconds=prepare_seconds,
        verification_seconds=verification_seconds,
        stage0_seconds=stage0_seconds,
    )
    return result
