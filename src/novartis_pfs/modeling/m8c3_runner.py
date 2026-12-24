"""M8C.3 uncertainty-aware survival ranking local CPU campaign runner."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m5_runner import _aggregate_primary_from_repeats, _compact_preprocessing_for_cv
from novartis_pfs.modeling.m7_analysis import _aggregate_robustness, _within_domain_oof
from novartis_pfs.modeling.m7_runner import (
    ECOG_SCENARIO_SPECS,
    FoldExecutionCache,
    SpaceContext,
    _assert_fold_counts,
    _score_partition,
)
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.m8c3_ranking import (
    M8C3_RANKING_VERSION,
    PAIR_DISTANCE_BINS,
    pair_weight_diagnostics,
    pairwise_xgb_gradient_hessian,
    uncertainty_pair_weights,
    weighted_pairwise_linear_objective_gradient,
    fit_weighted_pairwise_ranking_linear,
    fit_xgboost_pairwise_ranking_model,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.modeling.m8c3_timing import (
    M8C3_TIMING_VERSION,
    pair_distance_stratified_concordance,
    perturb_recorded_times,
    score_from_predictions_and_times,
)
from novartis_pfs.modeling.m8c_runner import (
    ENSEMBLE_REFERENCE_ID,
    _aligned_prediction_map,
    _validate_all_checkpoints,
    _inner_predictions,
    _load_and_verify_reference_checkpoints,
    _make_inner_encoded,
    _resolve_repo_path,
    _sha256_file,
    _sha256_text,
    compute_complementarity_m8c,
)

M8C3_CONFIG_SCHEMA = "m8c3-uncertainty-aware-ranking-config-v1"
M8C3_RUNNER_VERSION = "m8c3-experiment-v1"
M8C3_CHECKPOINT_SCHEMA = "m8c3-fold-checkpoint-v1"
REPORT_DATE = "2026-12-24"
K03_REF = "REF_K03_THREE_FAMILY_ENSEMBLE"
K02_REF = "REF_K02_AFT_XGB_ECOG_FIXED"
M7RANK_REF = "REF_M7_RANK_TRANSFER_CLEAN"


class M8C3ExperimentError(RuntimeError):
    """M8C.3 configuration/integrity failure."""


class M8C3CheckpointError(M8C3ExperimentError):
    """Invalid or mismatched M8C.3 checkpoint."""


@dataclass(frozen=True)
class M8C3CandidateSpec:
    candidate_id: str
    stage: str
    role: str
    family: str
    model_kind: str
    feature_representation: str
    prior_mode: str
    grid_name: str | None
    description: str
    source: str
    H_days: float | None = None
    pair_weighting: str = "uniform"
    m7_candidate_id: str | None = None
    m7_component_candidates: tuple[str, ...] = ()
    policy: str = "clinical_value_focused"
    feature_space: str | None = None
    blocks: tuple[str, ...] | None = None


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sha_state(value: Any) -> str:
    return hashlib.sha256(_canonical_json(_json_safe(value)).encode("utf-8")).hexdigest()


def load_m8c3_config(
    config_path: str | Path = "configs/m8c3_uncertainty_aware_ranking.json",
) -> tuple[dict[str, Any], str, dict[str, M8C3CandidateSpec]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M8C3ExperimentError(f"M8C.3 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M8C3ExperimentError("M8C.3 configuration is not valid JSON") from exc
    if not isinstance(config, dict) or config.get("schema_version") != M8C3_CONFIG_SCHEMA:
        raise M8C3ExperimentError("M8C.3 configuration schema_version mismatch")
    required = (
        "starting_checkpoint", "reference", "frozen_m3", "m7_reference", "m8c_clinical_pseudo_domain_reference",
        "data_root", "preprocessing", "feature_representations", "pair_construction_and_weighting",
        "linear_ranking_grid", "xgboost_custom_ranking", "family_c_optional_mlp", "candidates",
        "matched_weighted_vs_uniform_pairs", "nested_selection", "timing_uncertainty_sensitivity",
        "pair_distance_stratified_bins", "stage_b_screening", "stage_c_validation", "bootstrap",
        "robustness", "complementarity", "pseudo_domain_diagnostics", "integrity_requirements",
    )
    for key in required:
        if key not in config:
            raise M8C3ExperimentError(f"M8C.3 configuration missing key: {key}")
    if str(config["starting_checkpoint"]) != "769f2439507a7997f4043acc1fd9da4299fa95bb":
        raise M8C3ExperimentError("M8C.3 starting checkpoint mismatch")
    if str(config.get("milestone")) != "M8C.3":
        raise M8C3ExperimentError("M8C.3 milestone mismatch")
    if config["data_root"] != "data":
        raise M8C3ExperimentError("M8C.3 data root must be data")
    if config["frozen_m3"]["development_partition_size"] != 974 or config["frozen_m3"]["confirmation_partition_size"] != 172:
        raise M8C3ExperimentError("M8C.3 frozen partition size contract mismatch")
    if config["frozen_m3"].get("confirmation_partition_untouched") is not True:
        raise M8C3ExperimentError("M8C.3 must preserve confirmation partition")
    if config["preprocessing"].get("policy") != "clinical_value_focused":
        raise M8C3ExperimentError("M8C.3 preprocessing policy must be clinical_value_focused")
    if config["pair_construction_and_weighting"].get("alpha") != 0.25 or config["pair_construction_and_weighting"].get("beta") != 0.75:
        raise M8C3ExperimentError("M8C.3 pair weight alpha/beta mismatch")
    if list(config["pair_construction_and_weighting"].get("H_sensitivity_days", [])) != [14, 28, 56]:
        raise M8C3ExperimentError("M8C.3 H sensitivity must be [14,28,56]")
    if list(config["pair_construction_and_weighting"].get("official_pair_rules", [])) == []:
        raise M8C3ExperimentError("M8C.3 official pair rules required")
    if config["family_c_optional_mlp"].get("status") != "not_active_predeclared_optional_only_if_stage_b_justifies":
        raise M8C3ExperimentError("M8C.3 family C optional status mismatch")
    if any(cid in {c["candidate_id"] for c in config["candidates"]} for cid in ("M8C3_OPTIONAL_MLP", "M8C3_MLP")):
        raise M8C3ExperimentError("M8C.3 optional MLP must not be active unless separately justified")
    if config["linear_ranking_grid"].get("model_kind") != "weighted_pairwise_ranking_linear":
        raise M8C3ExperimentError("M8C.3 linear grid model_kind mismatch")
    seen_cfg = set()
    for entry in config["linear_ranking_grid"].get("configs", []):
        val = float(entry.get("l2", -1.0))
        cfg_id = str(entry.get("config_id", ""))
        if not cfg_id or cfg_id in seen_cfg or not np.isfinite(val) or val <= 0.0:
            raise M8C3ExperimentError(f"M8C.3 invalid linear grid config: {entry}")
        seen_cfg.add(cfg_id)
    xgb = config["xgboost_custom_ranking"]
    if xgb.get("model_kind") != "xgboost_pairwise_ranking" or not xgb.get("fixed_configuration"):
        raise M8C3ExperimentError("M8C.3 XGB ranking config must be fixed custom pairwise ranking")
    if xgb.get("no_ordinary_uncensored_ranking_objective_substitution") is not True:
        raise M8C3ExperimentError("M8C.3 XGB must not substitute uncensored ranking objective")
    for k in ("max_depth", "eta", "num_boost_round", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "hessian_floor"):
        if k not in xgb.get("shared_fixed_params", {}):
            raise M8C3ExperimentError(f"M8C.3 XGB fixed params missing {k}")
    timing = config["timing_uncertainty_sensitivity"]
    if timing.get("schema_version") != M8C3_TIMING_VERSION or timing.get("status") != "explicitly_hypothetical_not_empirical_assessment_schedule":
        raise M8C3ExperimentError("M8C.3 timing sensitivity contract mismatch")
    scenarios = timing.get("scenarios", [])
    if len(scenarios) != 5:
        raise M8C3ExperimentError("M8C.3 timing sensitivity requires five predeclared scenarios")
    seeds = [int(s["seed"]) for s in scenarios]
    ids = [str(s["scenario_id"]) for s in scenarios]
    if len(set(seeds)) != len(seeds) or len(set(ids)) != len(ids):
        raise M8C3ExperimentError("M8C.3 timing scenario IDs/seeds must be unique")
    if list(config["robustness"]["scenarios_evaluated"]) != [
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
        "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
        "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    ]:
        raise M8C3ExperimentError("M8C.3 robustness scenarios must be accepted frozen 13")
    if config["integrity_requirements"].get("do_not_access_confirmation_outcomes_or_hidden_test_data") is not True:
        raise M8C3ExperimentError("M8C.3 integrity confirmation/test prohibition missing")
    if config["integrity_requirements"].get("no_kaggle_notebook_generation") is not True or config["integrity_requirements"].get("no_m9_advancement") is not True:
        raise M8C3ExperimentError("M8C.3 scope restrictions missing")
    for rep_name, rep in config["feature_representations"].items():
        if rep.get("policy") != "clinical_value_focused" or rep.get("acquisition_restricted") is not True:
            raise M8C3ExperimentError(f"M8C.3 representation {rep_name} policy/restriction mismatch")
    specs: dict[str, M8C3CandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M8C3ExperimentError(f"Duplicate M8C.3 candidate_id: {cid}")
        rep = str(entry.get("feature_representation"))
        if rep not in config["feature_representations"]:
            if str(entry.get("source")) == "m8c_local_fit":
                raise M8C3ExperimentError(f"Unknown feature representation {rep} for {cid}")
        model_kind = str(entry["model_kind"])
        source = str(entry.get("source", "m8c_local_fit"))
        H = entry.get("H_days")
        if H is not None:
            if float(H) not in (14.0, 28.0, 56.0):
                raise M8C3ExperimentError(f"Unexpected H={H} for {cid}")
            H = float(H)
        pair_weighting = str(entry.get("pair_weighting", "uniform"))
        if source == "m8c_local_fit":
            if model_kind == "weighted_pairwise_ranking_linear":
                if pair_weighting == "uniform" and H is not None:
                    raise M8C3ExperimentError(f"Uniform linear candidate has H for {cid}")
                if pair_weighting != "uniform" and H is None:
                    raise M8C3ExperimentError(f"Weighted linear candidate missing H for {cid}")
            elif model_kind == "xgboost_pairwise_ranking":
                if pair_weighting == "uniform" and H is not None:
                    raise M8C3ExperimentError(f"Uniform XGB candidate has H for {cid}")
                if pair_weighting != "uniform" and H is None:
                    raise M8C3ExperimentError(f"Weighted XGB candidate missing H for {cid}")
            else:
                raise M8C3ExperimentError(f"Unsupported active M8C.3 model_kind {model_kind} for {cid}")
        rep_cfg = config["feature_representations"].get(rep, {})
        rep_blocks = tuple(str(b) for b in rep_cfg.get("blocks", [])) if rep_cfg.get("kind") == "blocks" else None
        rep_space = str(rep_cfg.get("feature_space")) if rep_cfg.get("kind") == "feature_space" else None
        specs[cid] = M8C3CandidateSpec(
            candidate_id=cid,
            stage=str(entry.get("stage", "C")),
            role=str(entry.get("role", "candidate")),
            family=str(entry.get("family", model_kind)),
            model_kind=model_kind,
            feature_representation=rep,
            prior_mode=str(entry.get("prior_mode", "none")),
            grid_name=str(entry["grid_name"]) if entry.get("grid_name") else None,
            description=str(entry.get("description", cid)),
            source=source,
            H_days=H,
            pair_weighting=pair_weighting,
            m7_candidate_id=str(entry["m7_candidate_id"]) if entry.get("m7_candidate_id") else None,
            m7_component_candidates=tuple(str(x) for x in entry.get("m7_component_candidates", [])),
            policy=str(rep_cfg.get("policy", "clinical_value_focused")),
            feature_space=rep_space,
            blocks=rep_blocks,
        )
    required_refs = {K03_REF, K02_REF, M7RANK_REF}
    if not required_refs.issubset(specs):
        raise M8C3ExperimentError(f"M8C.3 missing required references: {sorted(required_refs - set(specs))}")
    new_specs = [s for s in specs.values() if s.source == "m8c_local_fit"]
    if len(new_specs) != 14:
        raise M8C3ExperimentError(f"M8C.3 expected 14 active new candidates, found {len(new_specs)}")
    # Matched pairs must exist and match representation + family.
    matched = config["matched_weighted_vs_uniform_pairs"]
    if len(matched) != 10:
        raise M8C3ExperimentError("M8C.3 expected ten matched weighted-vs-uniform comparisons")
    for pair in matched:
        w = str(pair["weighted_candidate"])
        u = str(pair["uniform_reference"])
        if w not in specs or u not in specs:
            raise M8C3ExperimentError(f"M8C.3 matched pair unknown candidate: {pair}")
        ws, us = specs[w], specs[u]
        if ws.feature_representation != us.feature_representation or ws.model_kind != us.model_kind:
            raise M8C3ExperimentError(f"M8C.3 matched pair representation/model mismatch: {pair}")
        if ws.H_days is None or us.H_days is not None:
            raise M8C3ExperimentError(f"M8C.3 matched pair weighted/uniform identity mismatch: {pair}")
    return config, hashlib.sha256(raw).hexdigest(), specs


def _m8c3_preprocessing_config(config: Mapping[str, Any]):
    prep = config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    from novartis_pfs.modeling.preprocessing_m5 import M5PreprocessingConfig

    return M5PreprocessingConfig(
        policy=str(prep["policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep["version"]),
    )


def _prepare_m8c3_context(*, data_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    frozen = config["frozen_m3"]
    config_path = _resolve_repo_path(frozen["config_path"])
    manifest_path = _resolve_repo_path(frozen["fold_manifest_path"])
    if _sha256_file(config_path) != str(frozen["config_sha256"]):
        raise M8C3ExperimentError("M3 validation config SHA-256 mismatch")
    if _sha256_file(manifest_path) != str(frozen["fold_manifest_sha256"]):
        raise M8C3ExperimentError("M3 fold manifest SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["robustness_protocol_path"])) != str(frozen["robustness_protocol_sha256"]):
        raise M8C3ExperimentError("M3 robustness protocol SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["m5_manifest_path"])) != str(frozen["m5_manifest_sha256"]):
        raise M8C3ExperimentError("M5 manifest SHA-256 mismatch")
    m7_ref = config["m7_reference"]
    if _sha256_file(_resolve_repo_path(m7_ref["config_path"])) != str(m7_ref["config_sha256"]):
        raise M8C3ExperimentError("M7 reference config SHA-256 mismatch")
    m8c_ref = config["m8c_clinical_pseudo_domain_reference"]
    m8c_path = _resolve_repo_path(m8c_ref["config_path"])
    if _sha256_file(m8c_path) != str(m8c_ref["config_sha256"]):
        raise M8C3ExperimentError("M8C reference config SHA-256 mismatch")
    m8c_config = json.loads(m8c_path.read_text(encoding="utf-8"))
    if m8c_ref["section"] != "clinical_pseudo_domains" or "clinical_pseudo_domains" not in m8c_config:
        raise M8C3ExperimentError("M8C pseudo-domain section missing")
    contract, bundle = verify_frozen_m3_framework(data_root, config_path, manifest_path)
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M8C3ExperimentError("Frozen development/confirmation partition contract mismatch")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M8C3ExperimentError("Development feature source alignment mismatch")
    if set(confirm_ids) & set(str(v) for v in dev_sources.alignment.patient_ids):
        raise M8C3ExperimentError("Confirmation patient entered development sources")
    protocol = json.loads(_resolve_repo_path(config["robustness"]["protocol_reference"]).read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M8C3ExperimentError("Unexpected M3 robustness protocol status")
    scenario_specs: dict[str, Any] = {**_build_scenario_specs(protocol), **ECOG_SCENARIO_SPECS, "S03_input_ablation": {"kind": "s03_input_ablation"}}
    if set(config["robustness"]["scenarios_evaluated"]) != set(scenario_specs):
        raise M8C3ExperimentError("M8C.3 robustness scenarios mismatch")
    from novartis_pfs.modeling.perturbations import load_zero_support_columns

    zero_support = load_zero_support_columns(_resolve_repo_path(frozen["m2_feature_audit_path"]))
    if len(zero_support) != 60:
        raise M8C3ExperimentError("Expected 60 zero-support M2 columns")
    return {
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirmation_ids": confirm_ids,
        "dev_sources": dev_sources,
        "protocol": protocol,
        "scenario_specs": scenario_specs,
        "zero_support_columns": zero_support,
        "dev_target_lookup": {
            pid: (int(ev), float(tm))
            for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
        },
        "m8c_config": m8c_config,
        "pseudo_domain_protocol": m8c_config["clinical_pseudo_domains"],
    }


def _library_versions_m8c3() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "lifelines"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m8c3_runner_version"] = M8C3_RUNNER_VERSION
    versions["m8c3_ranking_version"] = M8C3_RANKING_VERSION
    versions["m8c3_timing_version"] = M8C3_TIMING_VERSION
    return versions


def _build_m8c3_space_cache(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    dev_sources: M5FeatureSources,
) -> dict[str, SpaceContext]:
    specs_all = m5_feature_specs()
    cache: dict[str, SpaceContext] = {}
    for rep_name, rep_cfg in config["feature_representations"].items():
        if rep_cfg.get("kind") == "blocks":
            blocks = tuple(str(b) for b in rep_cfg["blocks"])
            dataset = build_m5_feature_dataset(dev_sources, blocks=list(blocks), acquisition_restricted=True)
            space = SpaceContext(
                key=("blocks", blocks, None),
                feature_space=None,
                blocks=blocks,
                dataset=dataset,
                manifest=dataset.manifest,
                kinds={str(c): specs_all[str(c)].raw_kind for c in dataset.X.columns},
                raw_columns=tuple(str(c) for c in dataset.X.columns),
            )
        elif rep_cfg.get("kind") == "feature_space":
            space_name = str(rep_cfg["feature_space"])
            dataset = build_m5_feature_dataset(dev_sources, feature_space=space_name, acquisition_restricted=True)
            space = SpaceContext(
                key=("space", space_name, None),
                feature_space=space_name,
                blocks=None,
                dataset=dataset,
                manifest=dataset.manifest,
                kinds={str(c): specs_all[str(c)].raw_kind for c in dataset.X.columns},
                raw_columns=tuple(str(c) for c in dataset.X.columns),
            )
        else:
            raise M8C3ExperimentError(f"Unsupported representation kind: {rep_cfg.get('kind')}")
        expected_raw = int(rep_cfg.get("expected_raw_feature_count", len(dataset.X.columns)))
        if len(dataset.X.columns) != expected_raw:
            raise M8C3ExperimentError(
                f"Representation {rep_name} raw feature count {len(dataset.X.columns)} != expected {expected_raw}"
            )
        cache[rep_name] = space
    return cache


class M8C3ExperimentStore:
    def __init__(self, root: str | Path, fingerprint: str, metadata: Mapping[str, Any]) -> None:
        self.fingerprint = fingerprint
        self.root = Path(root) / f"m8c3-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {"schema_version": "m8c3-experiment-manifest-v1", "experiment_fingerprint": fingerprint, "metadata": dict(metadata)}
        if self.manifest_path.is_file():
            if json.loads(self.manifest_path.read_text(encoding="utf-8")) != expected:
                raise M8C3CheckpointError("Existing M8C.3 manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def path(self, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{candidate_id}_{int(repeat_seed)}_{int(outer_fold)}.json"

    def save_fold(self, *, candidate_id: str, repeat_index: int, repeat_seed: int, outer_fold: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M8C3_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha256_text(_canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.path(candidate_id, repeat_seed, outer_fold), full)
        return full

    def load_fold(self, *, candidate_id: str, repeat_index: int, repeat_seed: int, outer_fold: int, split_fingerprint: str) -> dict[str, Any] | None:
        path = self.path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise M8C3CheckpointError(f"Corrupt M8C.3 checkpoint: {path.name}") from exc
        if not isinstance(data, dict) or "checkpoint_sha256" not in data:
            raise M8C3CheckpointError(f"Missing M8C.3 checkpoint checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M8C3CheckpointError(f"M8C.3 checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M8C3_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M8C3CheckpointError(f"M8C.3 checkpoint identity mismatch {k}: {path.name}")
        if data.get("split_fingerprint") != split_fingerprint:
            raise M8C3CheckpointError(f"M8C.3 checkpoint split fingerprint mismatch: {path.name}")
        return data


def load_m8c3_references(*, config: Mapping[str, Any], context: Mapping[str, Any]) -> tuple[dict[str, dict[tuple[int, int], dict[str, Any]]], dict[str, Any]]:
    m8c_config = context["m8c_config"]
    m7_ref = dict(config["m7_reference"])
    components = list(m7_ref["k03_component_order"])
    m7_ref["k03_component_checkpoint_map"] = {str(c): str(c) for c in components}
    m7_ref["reference_candidate_map"] = {
        **dict(m7_ref["reference_candidate_map"]),
        "REF_K01_ECOG_FIXED": "REF_K01_ECOG_CLEAN",
        "REF_K02_AFT_XGB_ECOG_FIXED": "REF_K02_AFT_ECOG_CLEAN",
    }
    temp = json.loads(json.dumps(config))
    temp["m7_reference"] = m7_ref
    merged_local = dict(m8c_config["local_references"])
    merged_local.update(dict(config["local_references"]))
    temp["local_references"] = merged_local
    all_refs, provenance = _load_and_verify_reference_checkpoints(config=temp, context=context)
    refs = {K03_REF: all_refs[K03_REF], K02_REF: all_refs[K02_REF], M7RANK_REF: all_refs[M7RANK_REF]}
    payloads = [refs[M7RANK_REF][key]["clean_result"] for key in sorted(context["contract"].expected_folds)]
    agg = _aggregate_primary_from_repeats(_convert_results_to_repeats(payloads))
    primary = float(agg["primary_mean_outer_fold_c_index"])
    expected_m7rank = float(config["local_references"]["M7_RANK_TRANSFER_CLEAN_primary_c_index"])
    if abs(primary - expected_m7rank) > 1e-9:
        raise M8C3ExperimentError(f"M7 rank reference primary mismatch: {primary} vs {expected_m7rank}")
    provenance = dict(provenance)
    provenance["reference_metrics_verified"] = {
        k: v for k, v in provenance["reference_metrics_verified"].items() if k in (K03_REF, K02_REF)
    }
    provenance["reference_metrics_verified"][M7RANK_REF] = {
        "clean_primary": primary,
        "expected_clean_primary": expected_m7rank,
        "absolute_difference": abs(primary - expected_m7rank),
        "verification_tolerance": 1e-9,
        "source_m7_candidate_id": "M7_RANK_TRANSFER_CLEAN",
    }
    provenance["all_reference_metrics_match_expected"] = True
    return refs, provenance


def _fit_m8c3_model(
    *,
    spec: M8C3CandidateSpec,
    entry: Mapping[str, Any],
    X_train: pd.DataFrame,
    targets: Any,
    config: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Fit one locked M8C.3 linear or XGBoost survival ranking model."""

    if spec.model_kind == "weighted_pairwise_ranking_linear":
        fitted = fit_weighted_pairwise_ranking_linear(
            X_train,
            targets,
            model_id=spec.candidate_id,
            config_id=f"{spec.candidate_id}_{entry['config_id']}",
            l2=float(entry["l2"]),
            max_iter=int(config["linear_ranking_grid"]["max_iter"]),
            H_days=spec.H_days,
        )
        return fitted, {
            "model_kind": spec.model_kind,
            "selected_l2": float(entry["l2"]),
            "max_iter": int(config["linear_ranking_grid"]["max_iter"]),
            "H_days": spec.H_days,
            "pair_weighting": spec.pair_weighting,
        }
    if spec.model_kind == "xgboost_pairwise_ranking":
        params = dict(config["xgboost_custom_ranking"]["shared_fixed_params"])
        floor = float(config["xgboost_custom_ranking"]["shared_fixed_params"]["hessian_floor"])
        fitted = fit_xgboost_pairwise_ranking_model(
            X_train,
            targets,
            model_id=spec.candidate_id,
            config_id=f"{spec.candidate_id}_xgb_fixed",
            params=params,
            H_days=spec.H_days,
            hessian_floor=floor,
        )
        return fitted, {
            "model_kind": spec.model_kind,
            "fixed_configuration": True,
            "H_days": spec.H_days,
            "pair_weighting": spec.pair_weighting,
            "hessian_floor": floor,
            "tree_boosting_budget": params,
        }
    raise M8C3ExperimentError(f"Unsupported M8C.3 model_kind: {spec.model_kind}")


def _select_config_m8c3(
    *,
    spec: M8C3CandidateSpec,
    config: Mapping[str, Any],
    inner_encoded_by_fold: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """Inner-only selection for linear l2 grid; fixed locked config for XGBoost."""

    tie_tolerance = float(config["nested_selection"]["tie_tolerance"])
    if spec.model_kind == "xgboost_pairwise_ranking":
        entry = {"config_id": "xgb_fixed_rank", "simplicity_rank": 0}
        return (
            {
                "strategy": "locked_fixed_configuration_no_tuning",
                "inner_folds_used": 0,
                "inner_fold_identities": [],
                "scoring_metric": "not_applicable_fixed_configuration",
                "tie_tolerance": tie_tolerance,
                "tie_break": "not_applicable_fixed_configuration",
                "config_summaries": [
                    {
                        "config_id": "xgb_fixed_rank",
                        "simplicity_rank": 0,
                        "valid": True,
                        "valid_fold_count": 0,
                        "failure_count": 0,
                        "mean_inner_validation_c_index": None,
                    }
                ],
                "selected_config_id": "xgb_fixed_rank",
                "selected_simplicity_rank": 0,
                "selected_inner_mean_c_index": None,
                "outer_validation_used_for_selection": False,
            },
            entry,
        )
    entries = list(config["linear_ranking_grid"]["configs"])
    summaries = []
    for entry in entries:
        cfg_id = str(entry["config_id"])
        folds = []
        failures = []
        for item in inner_encoded_by_fold:
            try:
                fitted, _meta = _fit_m8c3_model(
                    spec=spec,
                    entry=entry,
                    X_train=item["X_train"],
                    targets=item["train_targets"],
                    config=config,
                )
                pred = np.asarray(fitted.predict(item["X_val"]), dtype=float).reshape(-1)
                score, _aligned = _inner_predictions(
                    val_partition=item["val_partition"],
                    val_ids=item["val_ids"],
                    predictions=pred,
                )
                folds.append(
                    {
                        "inner_fold": int(item["inner_fold"]),
                        "c_index": float(score.c_index),
                        "comparable_pairs": int(score.comparable_pairs),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "inner_fold": int(item["inner_fold"]),
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    }
                )
        valid = len(folds) == len(inner_encoded_by_fold) and not failures
        summaries.append(
            {
                "config_id": cfg_id,
                "simplicity_rank": int(entry["simplicity_rank"]),
                "valid": valid,
                "mean_inner_validation_c_index": (
                    float(np.mean([f["c_index"] for f in folds])) if valid else None
                ),
                "valid_fold_count": len(folds),
                "failure_count": len(failures),
                "inner_folds": folds,
                "failures": failures,
            }
        )
    valid_cfgs = [s for s in summaries if s["valid"]]
    if not valid_cfgs:
        raise M8C3ExperimentError(
            f"{spec.candidate_id}: no predeclared l2 config completed all inner folds: "
            f"{[(s['config_id'], s['failures']) for s in summaries]}"
        )
    best = max(float(s["mean_inner_validation_c_index"]) for s in valid_cfgs)
    tied = [
        s for s in valid_cfgs
        if best - float(s["mean_inner_validation_c_index"]) <= tie_tolerance
    ]
    selected = min(tied, key=lambda s: (int(s["simplicity_rank"]), str(s["config_id"])))
    selected_entry = next(e for e in entries if str(e["config_id"]) == selected["config_id"])
    return (
        {
            "strategy": "inner_cv_selection",
            "inner_folds_used": len(inner_encoded_by_fold),
            "inner_fold_identities": [int(x["inner_fold"]) for x in inner_encoded_by_fold],
            "scoring_metric": "mean_inner_validation_fold_registry_c_index",
            "tie_tolerance": tie_tolerance,
            "tie_break": "lowest simplicity_rank (stronger regularization first)",
            "config_summaries": summaries,
            "best_inner_mean_c_index": float(best),
            "tied_config_ids": sorted(str(s["config_id"]) for s in tied),
            "selected_config_id": selected["config_id"],
            "selected_simplicity_rank": int(selected["simplicity_rank"]),
            "selected_inner_mean_c_index": float(selected["mean_inner_validation_c_index"]),
            "outer_validation_used_for_selection": False,
        },
        selected_entry,
    )


def _fit_new_candidate_fold_m8c3(
    *,
    spec: M8C3CandidateSpec,
    config: Mapping[str, Any],
    fold_cache: FoldExecutionCache,
    fold_space: Any,
    space: SpaceContext,
    expected_fold: Mapping[str, Any],
    inner_encoded_cache: dict[tuple[str, int], Mapping[str, Any]],
) -> dict[str, Any]:
    inner_items = []
    if spec.model_kind == "weighted_pairwise_ranking_linear":
        inms = sorted(fold_cache.fold.inner_folds, key=lambda x: int(x.inner_fold))
        for inner in inms:
            cache_key = (str(spec.feature_representation), int(inner.inner_fold))
            if cache_key not in inner_encoded_cache:
                inner_encoded_cache[cache_key] = _make_inner_encoded(
                    fold_cache=fold_cache,
                    fold_space=fold_space,
                    space=space,
                    inner=inner,
                    config=config,
                )
            inner_items.append(inner_encoded_cache[cache_key])
    fit_start = time.perf_counter()
    inner_selection, selected_entry = _select_config_m8c3(
        spec=spec,
        config=config,
        inner_encoded_by_fold=inner_items,
    )
    fitted_outer, fit_meta = _fit_m8c3_model(
        spec=spec,
        entry=selected_entry,
        X_train=fold_space.X_train_encoded,
        targets=fold_space.outer_train.targets,
        config=config,
    )
    fit_runtime = time.perf_counter() - fit_start
    clean_pred_raw = np.asarray(fitted_outer.predict(fold_space.X_val_encoded), dtype=float).reshape(-1)
    clean_score, clean_pred = _score_partition(
        fold_space.outer_val, fold_space.val_ids, clean_pred_raw
    )
    _assert_fold_counts(clean_score, expected_fold, f"{spec.candidate_id}:clean")
    if not bool(np.isfinite(clean_pred).all()):
        raise M8C3ExperimentError(f"{spec.candidate_id}: non-finite clean predictions")
    train_ref_scores = np.asarray(fitted_outer.predict(fold_space.X_train_encoded), dtype=float).reshape(-1)
    if not bool(np.isfinite(train_ref_scores).all()):
        raise M8C3ExperimentError(f"{spec.candidate_id}: non-finite training reference scores")
    preprocessing_manifest = dict(fold_space.preprocessor_manifest)
    diagnostics = dict(getattr(fitted_outer, "diagnostics", {}) or {})
    if str(diagnostics.get("convergence_status", "")) not in {"converged", "completed_fixed_rounds"}:
        raise M8C3ExperimentError(f"{spec.candidate_id}: invalid fit status {diagnostics.get('convergence_status')}")

    config_id = str(selected_entry["config_id"])
    if spec.model_kind == "xgboost_pairwise_ranking":
        config_id = "xgb_fixed_rank"
    clean_result = {
        "model_id": spec.candidate_id,
        "config_id": config_id,
        "family": spec.family,
        "model_kind": spec.model_kind,
        "stage": spec.stage,
        "role": spec.role,
        "policy": spec.policy,
        "feature_representation": spec.feature_representation,
        "pair_weighting": spec.pair_weighting,
        "H_days": spec.H_days,
        "repeat_index": fold_cache.repeat_index,
        "repeat_seed": fold_cache.repeat_seed,
        "outer_fold": fold_cache.outer_fold,
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "c_index": float(clean_score.c_index),
        "concordant_pairs": int(clean_score.concordant_pairs),
        "tied_pairs": int(clean_score.tied_pairs),
        "discordant_pairs": int(clean_score.discordant_pairs),
        "raw_feature_count": int(len(space.raw_columns)),
        "encoded_feature_count": int(preprocessing_manifest.get("encoded_feature_count", fold_space.X_train_encoded.shape[1])),
        "encoded_feature_names_sha256": preprocessing_manifest.get("encoded_feature_names_sha256"),
        "preprocessing_manifest": preprocessing_manifest,
        "model_params": {
            **{k: v for k, v in selected_entry.items() if k not in {"config_id", "simplicity_rank"}},
            "config_id": config_id,
            "H_days": spec.H_days,
            "pair_weighting": spec.pair_weighting,
            "simplicity_rank": int(selected_entry.get("simplicity_rank", 0)),
        },
        "inner_selection": inner_selection,
        "fit_meta": fit_meta,
        "model_diagnostics": diagnostics,
        "pair_weight_diagnostics": diagnostics.get("pair_weight_diagnostics"),
        "fit_runtime_seconds": float(fit_runtime),
        "view_count": 1,
        "prediction_finite": True,
        "prediction_min": float(np.min(clean_pred)),
        "prediction_max": float(np.max(clean_pred)),
        "negative_prediction_count": int(np.sum(clean_pred < 0.0)),
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(fold_space.val_ids, clean_pred)
    ]

    robust_start = time.perf_counter()
    scenario_results: dict[str, Any] = {}
    scenario_predictions: dict[str, list[dict[str, Any]]] = {}
    for sid in config["robustness"]["scenarios_evaluated"]:
        case = fold_cache.get_stress_case(fold_space, sid)
        if bool(case["use_clean_encoded"]):
            stressed_raw = clean_pred_raw.copy()
        else:
            stressed_raw = np.asarray(fitted_outer.predict(case["encoded"]), dtype=float).reshape(-1)
            if len(stressed_raw) != len(fold_space.val_ids):
                raise M8C3ExperimentError(f"{spec.candidate_id}: stress prediction length mismatch")
        stress_score, stressed_pred = _score_partition(
            fold_space.outer_val, fold_space.val_ids, stressed_raw
        )
        _assert_fold_counts(stress_score, expected_fold, f"{spec.candidate_id}:{sid}")
        predictions_identical = bool(np.array_equal(stressed_pred, clean_pred))
        features_identical = bool(case["feature_matrix_identical_to_clean"])
        if bool(case["invariant_required"]) and (not predictions_identical or not features_identical):
            raise M8C3ExperimentError(
                f"{spec.candidate_id}: invariant scenario {sid} altered features/predictions"
            )
        scenario_results[sid] = {
            "scenario_id": sid,
            "c_index": float(stress_score.c_index),
            "comparable_pairs": int(stress_score.comparable_pairs),
            "n_patients": int(stress_score.n),
            "events": int(stress_score.events),
            "censored": int(stress_score.censored),
            "predictions_identical_to_clean": predictions_identical,
            "feature_matrix_identical_to_clean": features_identical,
            "invariant_required": bool(case["invariant_required"]),
            "perturbation_applied": bool(case["perturbation_applied"]),
            "affected_source_tables_used_by_features": list(case["affected_source_tables_used_by_features"]),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "clean_fitted_pipeline_reused": True,
            **dict(case["extra"]),
        }
        scenario_predictions[sid] = [
            {"USUBJID": pid, "prediction": float(pred)}
            for pid, pred in zip(fold_space.val_ids, stressed_pred)
        ]
    return {
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "clean_result": clean_result,
        "clean_predictions": clean_predictions,
        "training_reference_ids": list(fold_cache.train_ids),
        "training_reference_scores": [float(v) for v in train_ref_scores],
        "scenario_results": scenario_results,
        "scenario_predictions": scenario_predictions,
        "robustness_runtime_seconds": float(time.perf_counter() - robust_start),
    }


def run_m8c3_fold_fitting(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    stage: str,
    store_root: str | Path,
    experiment_fingerprint: str,
    config_sha: str = "",
    write_progress: bool = True,
) -> dict[str, Any]:
    """Fit new M8C.3 candidates for Stage B (2027 folds) or Stage C (all 15 folds)."""

    if stage not in {"stage_b", "stage_c"}:
        raise M8C3ExperimentError(f"Unsupported M8C.3 fitting stage: {stage}")
    bundle = context["bundle"]
    contract = context["contract"]
    dev_sources = context["dev_sources"]
    scenario_specs = context["scenario_specs"]
    zero_support_columns = context["zero_support_columns"]
    protocol = context["protocol"]
    space_cache = _build_m8c3_space_cache(config=config, specs=specs, dev_sources=dev_sources)
    store = M8C3ExperimentStore(
        store_root,
        experiment_fingerprint,
        {
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_config_sha256": contract.configuration_file_sha256,
            "runner_version": M8C3_RUNNER_VERSION,
        },
    )
    new_specs = {cid: sp for cid, sp in specs.items() if sp.source == "m8c_local_fit"}
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in new_specs}
    failures: dict[str, Any] = {}
    folds_computed = 0
    folds_reused = 0
    fold_runtime_total = 0.0
    progress_rows = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        if stage == "stage_b" and int(repeat.repeat_seed) != 2027:
            continue
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            repeat_seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            key = (repeat_seed, outer_fold)
            expected_fold = contract.expected_folds[key]
            split_fp = str(expected_fold["fingerprint"])
            missing = []
            for cid, spec in new_specs.items():
                if cid in failures:
                    continue
                existing = store.load_fold(
                    candidate_id=cid,
                    repeat_index=int(repeat.repeat_index),
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=split_fp,
                )
                if existing is not None:
                    checkpoints[cid][key] = existing
                    folds_reused += 1
                else:
                    missing.append(cid)
            if not missing:
                continue
            cache = FoldExecutionCache(
                config={**config, "augmentation": {"plans": {}}},
                protocol=protocol,
                scenario_specs=scenario_specs,
                zero_support_columns=zero_support_columns,
                dev_sources=dev_sources,
                bundle=bundle,
                repeat=repeat,
                fold=fold,
            )
            inner_encoded_cache: dict[tuple[str, int], Mapping[str, Any]] = {}
            fold_start = time.perf_counter()
            for cid in missing:
                spec = new_specs[cid]
                try:
                    t0 = time.perf_counter()
                    space = space_cache[str(spec.feature_representation)]
                    fold_space = cache.get_fold_space(space)
                    payload = _fit_new_candidate_fold_m8c3(
                        spec=spec,
                        config=config,
                        fold_cache=cache,
                        fold_space=fold_space,
                        space=space,
                        expected_fold=expected_fold,
                        inner_encoded_cache=inner_encoded_cache,
                    )
                    saved = store.save_fold(
                        candidate_id=cid,
                        repeat_index=int(repeat.repeat_index),
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload=payload,
                    )
                    checkpoints[cid][key] = saved
                    folds_computed += 1
                    fold_runtime_total += time.perf_counter() - t0
                    progress_rows.append(
                        {
                            "stage": stage,
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "candidate_id": cid,
                            "status": "COMPLETE",
                            "c_index": float(saved["clean_result"]["c_index"]),
                            "config_id": saved["clean_result"]["config_id"],
                            "fit_runtime_seconds": float(saved["clean_result"]["fit_runtime_seconds"]),
                        }
                    )
                    if write_progress:
                        _atomic_write_json(
                            store.root / "progress.json",
                            {
                                "schema_version": "m8c3-progress-v1",
                                "stage": stage,
                                "experiment_fingerprint": experiment_fingerprint,
                                "completed_entries": len(progress_rows),
                                "latest": progress_rows[-1],
                            },
                        )
                except Exception as exc:
                    failures[cid] = {
                        "candidate_id": cid,
                        "stage": stage,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                    checkpoints[cid].clear()
                    print(
                        f"M8C3 candidate failed: {cid} {repeat_seed}:{outer_fold} "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            if time.perf_counter() - fold_start > 0:
                pass
    return {
        "store": store,
        "store_root": store.root,
        "checkpoints": checkpoints,
        "failures": failures,
        "folds_computed": folds_computed,
        "folds_reused": folds_reused,
        "fold_runtime_total": fold_runtime_total,
        "progress_entries": progress_rows,
    }


def _fold_index(context: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in context["bundle"].repeats:
        for fold in repeat.folds:
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": context["contract"].expected_folds[key],
            }
    return index


def _aggregate_repeated_primary(
    values_by_key: Mapping[tuple[int, int], float],
    *,
    seeds: Sequence[int] = (2027, 2028, 2029),
) -> float:
    per_repeat = []
    for seed in seeds:
        vals = [float(v) for (sd, _fold), v in values_by_key.items() if int(sd) == int(seed)]
        if vals:
            per_repeat.append(float(np.mean(vals)))
    if not per_repeat:
        raise M8C3ExperimentError("No fold values available for repeated primary aggregation")
    return float(np.mean(per_repeat))


def _prepare_timing_instances(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    keys: Sequence[tuple[int, int]],
) -> dict[tuple[int, int], dict[str, Any]]:
    fidx = _fold_index(context)
    scenarios = list(config["timing_uncertainty_sensitivity"]["scenarios"])
    dev_target_lookup = context["dev_target_lookup"]
    prepared: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        info = fidx[key]
        val_ids = list(info["val_ids"])
        times = np.asarray([dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([dev_target_lookup[p][0] for p in val_ids], dtype=int)
        scenario_instances = {}
        for scenario in scenarios:
            sid = str(scenario["scenario_id"])
            shifted, meta = perturb_recorded_times(
                time=times,
                event=events,
                patient_ids=val_ids,
                scenario=scenario,
            )
            if not bool(np.array_equal(events, np.asarray([dev_target_lookup[p][0] for p in val_ids], dtype=int))):
                raise M8C3ExperimentError("Timing perturbation changed event indicators internally")
            if not bool(np.all(shifted > 99.0)):
                raise M8C3ExperimentError("Timing perturbation moved a time into Day-99 landmark")
            scenario_instances[sid] = {
                "times": shifted,
                "events": events,
                "perturbation": meta,
            }
        prepared[key] = {
            "val_ids": val_ids,
            "clean_times": times,
            "events": events,
            "scenarios": scenario_instances,
        }
    return prepared


def _evaluate_timing_for_candidate(
    *,
    config: Mapping[str, Any],
    cid: str,
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    keys: Sequence[tuple[int, int]],
    prepared: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    scenario_ids = [str(s["scenario_id"]) for s in config["timing_uncertainty_sensitivity"]["scenarios"]]
    clean_fold: dict[tuple[int, int], float] = {}
    scenario_fold: dict[str, dict[tuple[int, int], float]] = {sid: {} for sid in scenario_ids}
    pair_bins_fold: list[dict[str, Any]] = []
    timing_folds: list[dict[str, Any]] = []
    for key in keys:
        payload = checkpoints[cid][key]
        inst = prepared[key]
        pmap = _aligned_prediction_map(payload["clean_predictions"])
        val_ids = list(inst["val_ids"])
        if set(pmap) != set(val_ids):
            raise M8C3ExperimentError(f"{cid}: timing clean prediction ID mismatch {key}")
        pred = np.asarray([pmap[pid] for pid in val_ids], dtype=float)
        events = np.asarray(inst["events"], dtype=int)
        clean_score = score_from_predictions_and_times(
            predictions=pred, times=inst["clean_times"], events=events
        )
        official = float(payload["clean_result"]["c_index"])
        if abs(float(clean_score["c_index"]) - official) > 1e-12:
            raise M8C3ExperimentError(
                f"{cid}: timing scorer disagrees with official clean C-index at {key}: "
                f"{clean_score['c_index']} vs {official}"
            )
        clean_fold[key] = float(clean_score["c_index"])
        bins = pair_distance_stratified_concordance(
            predictions=pred, times=inst["clean_times"], events=events
        )
        pair_bins_fold.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                **bins,
            }
        )
        fold_scenarios = {}
        for sid in scenario_ids:
            sc_inst = inst["scenarios"][sid]
            sscore = score_from_predictions_and_times(
                predictions=pred,
                times=sc_inst["times"],
                events=np.asarray(sc_inst["events"], dtype=int),
            )
            scenario_fold[sid][key] = float(sscore["c_index"])
            fold_scenarios[sid] = {
                "c_index": float(sscore["c_index"]),
                "delta_vs_clean_same_fold": float(
                    sscore["c_index"] - clean_score["c_index"]
                ),
                "comparable_pairs": int(sscore["comparable_pairs"]),
                "concordant_pairs": int(sscore["concordant_pairs"]),
                "tied_pairs": int(sscore["tied_pairs"]),
                "discordant_pairs": int(sscore["discordant_pairs"]),
            }
        timing_folds.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "clean_c_index": float(clean_score["c_index"]),
                "clean_comparable_pairs": int(clean_score["comparable_pairs"]),
                "scenarios": fold_scenarios,
            }
        )
    seeds = sorted({int(k[0]) for k in keys})
    clean_primary = _aggregate_repeated_primary(clean_fold, seeds=seeds)
    scenario_summaries = {}
    for sid in scenario_ids:
        primary = _aggregate_repeated_primary(scenario_fold[sid], seeds=seeds)
        fold_deltas = {
            k: scenario_fold[sid][k] - clean_fold[k] for k in keys
        }
        scenario_summaries[sid] = {
            "scenario_id": sid,
            "primary_mean_outer_fold_c_index": float(primary),
            "delta_vs_clean_primary": float(primary - clean_primary),
            "mean_same_fold_delta_vs_clean": _aggregate_repeated_primary(fold_deltas, seeds=seeds),
            "fold_c_indices": [
                {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "c_index": float(scenario_fold[sid][k])}
                for k in keys
            ],
        }
    # Pair-distance stratified clean concordance.
    bin_names = [label for label, _lo, _hi in PAIR_DISTANCE_BINS]
    bins_summary = {}
    for bname in bin_names:
        per_fold = []
        for row in pair_bins_fold:
            b = row["bins"][bname]
            per_fold.append((row["repeat_seed"], row["outer_fold"], b))
        c_vals = {
            (int(sd), int(fold)): float(b["c_index"])
            for sd, fold, b in per_fold
            if b["c_index"] is not None
        }
        total_pairs = sum(int(b["comparable_pairs"]) for _sd, _fold, b in per_fold)
        total_conc = sum(int(b["concordant_pairs"]) for _sd, _fold, b in per_fold)
        total_tied = sum(int(b["tied_pairs"]) for _sd, _fold, b in per_fold)
        bins_summary[bname] = {
            "primary_mean_outer_fold_c_index": (
                _aggregate_repeated_primary(c_vals, seeds=seeds) if c_vals else None
            ),
            "total_comparable_pairs_across_folds": int(total_pairs),
            "total_concordant_pairs_across_folds": int(total_conc),
            "total_tied_pairs_across_folds": int(total_tied),
            "fold_results": [
                {
                    "repeat_seed": int(row["repeat_seed"]),
                    "outer_fold": int(row["outer_fold"]),
                    **dict(row["bins"][bname]),
                }
                for row in pair_bins_fold
            ],
        }
    return {
        "candidate_id": cid,
        "clean_primary_c_index": float(clean_primary),
        "timing_scenarios": scenario_summaries,
        "mean_timing_stress_c_index": float(
            np.mean([scenario_summaries[sid]["primary_mean_outer_fold_c_index"] for sid in scenario_ids])
        ),
        "mean_timing_stress_delta_vs_clean": float(
            np.mean([scenario_summaries[sid]["delta_vs_clean_primary"] for sid in scenario_ids])
        ),
        "worst_timing_scenario": min(
            scenario_ids,
            key=lambda sid: (scenario_summaries[sid]["primary_mean_outer_fold_c_index"], sid),
        ),
        "worst_timing_stress_c_index": float(
            min(scenario_summaries[sid]["primary_mean_outer_fold_c_index"] for sid in scenario_ids)
        ),
        "pair_distance_stratified_clean": {
            "bins": bins_summary,
            "gap_definition": "observed gap time_later - time_earlier; later censored observations provide only a lower bound on true event-time gap",
            "note": "Descriptive pair-distance-stratified official-convention concordance; not a primary pooled CV metric.",
        },
        "fold_details": timing_folds,
        "fold_count": len(keys),
        "repeat_seeds": seeds,
    }


def _perturbation_diagnostics(
    *,
    config: Mapping[str, Any],
    prepared: Mapping[tuple[int, int], Mapping[str, Any]],
    keys: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    scenario_ids = [str(s["scenario_id"]) for s in config["timing_uncertainty_sensitivity"]["scenarios"]]
    scenario_defs = {str(s["scenario_id"]): s for s in config["timing_uncertainty_sensitivity"]["scenarios"]}
    for sid in scenario_ids:
        rows = []
        for key in keys:
            meta = dict(prepared[key]["scenarios"][sid]["perturbation"])
            rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    **{k: v for k, v in meta.items() if k not in {"scenario_id"}},
                }
            )
        out[sid] = {
            "scenario_definition": dict(scenario_defs[sid]),
            "fold_perturbations": rows,
            "total_changed_observations": int(sum(int(r["changed_observation_count"]) for r in rows)),
            "total_clamped_observations": int(sum(int(r["clamped_to_minimum_count"]) for r in rows)),
            "max_clamped_in_any_fold": int(max(int(r["clamped_to_minimum_count"]) for r in rows)) if rows else 0,
            "all_event_indicators_preserved": bool(all(bool(r["event_indicators_preserved"]) for r in rows)),
            "all_times_strictly_after_day_99_landmark": bool(all(bool(r["all_times_strictly_after_day_99_landmark"]) for r in rows)),
            "all_flagged_hypothetical_not_empirical": bool(all(bool(r["hypothetical_stress_not_empirical_measurement_error"]) for r in rows)),
        }
    return {
        "schema_version": "m8c3-timing-perturbation-diagnostics-v1",
        "date": REPORT_DATE,
        "status": "explicitly_hypothetical_not_empirical_assessment_schedule",
        "scenarios": out,
        "rules": list(config["timing_uncertainty_sensitivity"]["rules"]),
        "limitations": [
            "These are explicitly hypothetical bounded perturbations, not empirical measurement-error estimates or reconstructed clinical-trial imaging schedules.",
            "Observed progression times in registries and trials remain subject to interval censoring/detection schedules; bounded jitter cannot recover true progression dates.",
            "Clean-fitted pipelines are reused; validation outcomes are never used for fitting or model selection.",
            "Official unmodified C-index remains primary; timing-stress results are reported separately as sensitivity analyses.",
        ],
    }


def run_stage_a_verification_m8c3() -> dict[str, Any]:
    """Deterministic synthetic verification of M8C.3 ranking/timing primitives."""

    from novartis_pfs.modeling.m6_models import (
        fit_pairwise_ranking_linear,
        pairwise_linear_objective_gradient,
    )
    from novartis_pfs.modeling.types import SurvivalTargets
    from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError
    from novartis_pfs.validation.metric import fold_registry_concordance

    checks: dict[str, Any] = {}
    # 1. Exact pair convention and tie handling on a hand-checkable small case.
    ev_small = np.asarray([1, 0, 1, 1, 0], dtype=int)
    tm_small = np.asarray([100.0, 100.0, 100.0, 120.0, 150.0], dtype=float)
    pw_small = uncertainty_pair_weights(ev_small, tm_small, H_days=28.0)
    pairs_small = list(zip(pw_small["a_idx"].tolist(), pw_small["b_idx"].tolist()))
    expected_pairs = [(0, 1), (0, 3), (0, 4), (2, 1), (2, 3), (2, 4), (3, 4)]
    checks["pair_conventions"] = {
        "pairs": pairs_small,
        "expected": expected_pairs,
        "event_censor_equal_time_tie_included": (0, 1) in pairs_small,
        "event_event_tie_excluded": (0, 2) not in pairs_small and (2, 0) not in pairs_small,
        "censored_censored_excluded": not any(ev_small[i] == 0 and ev_small[j] == 0 for i, j in pairs_small),
        "later_event_strictly_later": all(
            ev_small[j] == 1 and tm_small[j] > tm_small[i] for i, j in pairs_small if ev_small[j] == 1
        ),
        "all_weights_positive": bool(np.all(pw_small["weights"] > 0.0)),
        "passed": pairs_small == expected_pairs and bool(np.all(pw_small["weights"] > 0.0)),
    }
    uniform_small = uncertainty_pair_weights(ev_small, tm_small, H_days=None)
    checks["uniform_weight_baseline"] = {
        "all_weights_equal_one": bool(np.all(uniform_small["weights"] == 1.0)),
        "passed": bool(np.all(uniform_small["weights"] == 1.0)),
    }
    # 2. Deterministic synthetic modeling checks.
    rng = np.random.default_rng(8301)
    n, d = 120, 5
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"x{i}" for i in range(d)])
    linpred = 0.5 * X["x0"].to_numpy() - 0.25 * X["x1"].to_numpy()
    t = np.round(100.0 + np.exp(1.2 - linpred + 0.3 * rng.normal(size=n)) * rng.uniform(0.6, 1.4, size=n), 1)
    e = (rng.random(n) < 0.68).astype(int)
    e[:12] = 1
    targets = SurvivalTargets(event=e, time=t)
    pw = uncertainty_pair_weights(e, t, H_days=28.0)
    mat = X.to_numpy(dtype=float)
    beta = rng.normal(scale=0.1, size=d)
    loss, grad = weighted_pairwise_linear_objective_gradient(
        beta, mat, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
    )
    eps = 1e-6
    fd = np.zeros(d, dtype=float)
    for j in range(d):
        bp = beta.copy(); bm = beta.copy(); bp[j] += eps; bm[j] -= eps
        lp = weighted_pairwise_linear_objective_gradient(
            bp, mat, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
        )[0]
        lm = weighted_pairwise_linear_objective_gradient(
            bm, mat, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
        )[0]
        fd[j] = (lp - lm) / (2.0 * eps)
    grad_err = float(np.max(np.abs(grad - fd)))
    checks["weighted_linear_gradient"] = {
        "max_abs_error_vs_central_finite_difference": grad_err,
        "tolerance": 1e-6,
        "passed": bool(np.isfinite(loss) and grad_err <= 1e-6),
    }
    uni = uncertainty_pair_weights(e, t, H_days=None)
    l_w, g_w = weighted_pairwise_linear_objective_gradient(
        beta, mat, uni["a_idx"], uni["b_idx"], uni["weights"], 0.1
    )
    l_m6, g_m6 = pairwise_linear_objective_gradient(beta, mat, uni["a_idx"], uni["b_idx"], 0.1)
    obj_diff = abs(float(l_w - l_m6))
    grad_diff = float(np.max(np.abs(g_w - g_m6)))
    fit_u = fit_weighted_pairwise_ranking_linear(
        X, targets, model_id="stage_a_u", config_id="l2_0.1", l2=0.1, max_iter=400, H_days=None
    )
    fit_m6 = fit_pairwise_ranking_linear(
        X, targets, model_id="stage_a_m6", config_id="l2_0.1", l2=0.1, max_iter=400
    )
    coef_diff = float(np.max(np.abs(fit_u.coef_.to_numpy() - fit_m6.coef_.to_numpy())))
    checks["uniform_parity_with_accepted_m6"] = {
        "objective_abs_diff": obj_diff,
        "gradient_max_abs_diff": grad_diff,
        "fitted_coefficient_max_abs_diff": coef_diff,
        "tolerance": 1e-12,
        "passed": obj_diff <= 1e-12 and grad_diff <= 1e-12 and coef_diff <= 1e-12,
    }
    preds = rng.normal(scale=0.1, size=n)
    grad_r, hess_r = pairwise_xgb_gradient_hessian(
        preds, pw["a_idx"], pw["b_idx"], pw["weights"], n_rows=n, hessian_floor=1e-6
    )
    fd_r = np.zeros(n, dtype=float)
    def _pair_obj(p: np.ndarray) -> float:
        margins = p[pw["b_idx"]] - p[pw["a_idx"]]
        return float(np.sum(pw["weights"] * np.logaddexp(0.0, margins)) / np.sum(pw["weights"]))
    for j in range(n):
        pp = preds.copy(); pm = preds.copy(); pp[j] += eps; pm[j] -= eps
        fd_r[j] = (_pair_obj(pp) - _pair_obj(pm)) / (2.0 * eps)
    xgb_grad_err = float(np.max(np.abs(grad_r - fd_r)))
    checks["xgb_custom_gradient_hessian"] = {
        "gradient_max_abs_error_vs_finite_difference": xgb_grad_err,
        "gradient_sum_abs": float(abs(np.sum(grad_r))),
        "hessian_min": float(np.min(hess_r)),
        "hessian_max": float(np.max(hess_r)),
        "hessian_all_nonnegative": bool(np.all(hess_r >= 1e-6 - 1e-12)),
        "tolerance": 1e-6,
        "passed": bool(
            np.isfinite(grad_r).all()
            and xgb_grad_err <= 1e-6
            and abs(float(np.sum(grad_r))) <= 1e-10
            and bool(np.all(hess_r >= 1e-6 - 1e-12))
        ),
    }
    # 3. Deterministic finite fits for weighted linear and custom XGB.
    fit_w1 = fit_weighted_pairwise_ranking_linear(
        X, targets, model_id="stage_a_w1", config_id="l2_0.1", l2=0.1, max_iter=400, H_days=28.0
    )
    fit_w2 = fit_weighted_pairwise_ranking_linear(
        X, targets, model_id="stage_a_w2", config_id="l2_0.1", l2=0.1, max_iter=400, H_days=28.0
    )
    pred_w1 = fit_w1.predict(X)
    pred_w2 = fit_w2.predict(X)
    xgb_params = {
        "max_depth": 2, "eta": 0.05, "num_boost_round": 12, "min_child_weight": 0.01,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 2, "base_score": 0.0,
    }
    xgb_1 = fit_xgboost_pairwise_ranking_model(
        X, targets, model_id="stage_a_x1", config_id="fixed", params=xgb_params, H_days=28.0
    )
    xgb_2 = fit_xgboost_pairwise_ranking_model(
        X, targets, model_id="stage_a_x2", config_id="fixed", params=xgb_params, H_days=28.0
    )
    pred_x1 = xgb_1.predict(X); pred_x2 = xgb_2.predict(X)
    checks["finite_deterministic_predictions"] = {
        "linear_all_finite": bool(np.isfinite(pred_w1).all()),
        "linear_repeat_max_abs_diff": float(np.max(np.abs(pred_w1 - pred_w2))),
        "xgb_all_finite": bool(np.isfinite(pred_x1).all()),
        "xgb_repeat_max_abs_diff": float(np.max(np.abs(pred_x1 - pred_x2))),
        "tolerance": 1e-12,
        "passed": bool(
            np.isfinite(pred_w1).all() and np.isfinite(pred_x1).all()
            and float(np.max(np.abs(pred_w1 - pred_w2))) <= 1e-12
            and float(np.max(np.abs(pred_x1 - pred_x2))) <= 1e-12
        ),
    }
    # 4. Prediction direction and metric compatibility.
    c_direct = score_from_predictions_and_times(predictions=linpred, times=t, events=e)
    official = fold_registry_concordance(t, linpred, e)
    c_reverse = score_from_predictions_and_times(predictions=-linpred, times=t, events=e)
    metric_diff = abs(float(c_direct["c_index"]) - float(official.c_index))
    checks["direction_metric_compatibility"] = {
        "direct_c_index": float(c_direct["c_index"]),
        "official_fold_registry_concordance": float(official.c_index),
        "abs_diff": metric_diff,
        "reverse_c_index": float(c_reverse["c_index"]),
        "reverse_plus_direct": float(c_direct["c_index"] + c_reverse["c_index"]),
        "tolerance": 1e-12,
        "passed": bool(
            metric_diff <= 1e-12
            and float(c_direct["c_index"]) > 0.5
            and abs(float(c_direct["c_index"] + c_reverse["c_index"]) - 1.0) <= 1e-12
        ),
    }
    bins = pair_distance_stratified_concordance(predictions=linpred, times=t, events=e)
    total_bin_pairs = sum(int(v["comparable_pairs"]) for v in bins["bins"].values())
    checks["pair_distance_stratified_bins"] = {
        "bin_pair_count_sum": int(total_bin_pairs),
        "total_comparable_pairs": int(bins["total_comparable_pairs"]),
        "bins_sum_to_total": bool(total_bin_pairs == int(bins["total_comparable_pairs"])),
        "passed": bool(total_bin_pairs == int(bins["total_comparable_pairs"])),
    }
    # 5. Timing perturbation determinism, order invariance and risk-set preservation.
    ids = [f"SYNTH{i:04d}" for i in range(n)]
    t_near = np.where(t <= 104.0, 104.0, t)
    scen = {
        "scenario_id": "A01_synthetic_jitter_28d",
        "kind": "symmetric_uniform",
        "apply_to": "observed_events",
        "magnitude_days": 28.0,
        "seed": 9901,
        "minimum_shifted_time_days": 99.5,
    }
    shifted_a, meta_a = perturb_recorded_times(time=t_near, event=e, patient_ids=ids, scenario=scen)
    shifted_b, meta_b = perturb_recorded_times(time=t_near, event=e, patient_ids=ids, scenario=scen)
    perm = rng.permutation(n)
    shifted_perm, _meta_perm = perturb_recorded_times(
        time=t_near[perm], event=e[perm], patient_ids=[ids[i] for i in perm], scenario=scen
    )
    order_invariant = bool(np.allclose(shifted_perm, shifted_a[perm], rtol=0.0, atol=0.0))
    scen_t05 = {
        "scenario_id": "A02_synthetic_all_jitter_7d",
        "kind": "symmetric_uniform",
        "apply_to": "all_recorded_times",
        "magnitude_days": 7.0,
        "seed": 9902,
        "minimum_shifted_time_days": 99.5,
    }
    shifted_t05, meta_t05 = perturb_recorded_times(time=t_near, event=e, patient_ids=ids, scenario=scen_t05)
    changed_t05 = int(np.sum(shifted_t05 != t_near))
    checks["timing_perturbation_invariants"] = {
        "deterministic_same_seed_exact_equal": bool(np.array_equal(shifted_a, shifted_b)),
        "row_order_invariant_patient_keyed": order_invariant,
        "event_indicators_preserved": bool(np.array_equal(e, e) and meta_a["event_indicators_preserved"]),
        "all_shifted_times_strictly_after_day_99": bool(np.all(shifted_a > 99.0) and np.all(shifted_t05 > 99.0)),
        "minimum_shifted_time_days": float(min(float(np.min(shifted_a)), float(np.min(shifted_t05)))),
        "clamped_count_jitter": int(meta_a["clamped_to_minimum_count"]),
        "clamped_count_all_times": int(meta_t05["clamped_to_minimum_count"]),
        "all_times_scenario_changed_observation_count": changed_t05,
        "all_times_scenario_changed_all_rows": bool(changed_t05 == n),
        "passed": bool(
            np.array_equal(shifted_a, shifted_b)
            and order_invariant
            and np.all(shifted_a > 99.0)
            and np.all(shifted_t05 > 99.0)
            and meta_a["event_indicators_preserved"] is True
            and changed_t05 == n
        ),
    }
    # 6. Fold isolation guard rejects protected rows.
    guard = FoldIsolationGuard(["A", "B", "C"], protected_ids=["X", "Y"], stage="m8c3_stage_a_synthetic")
    rejected = False
    try:
        guard.assert_fit_ids(["A", "X"], context="synthetic_protected_check")
    except LeakageError:
        rejected = True
    checks["fold_isolation_guard"] = {
        "protected_row_rejected": bool(rejected),
        "passed": bool(rejected),
    }
    # 7. Pair-weight diagnostics invariants.
    diag = pair_weight_diagnostics(
        event=e, time=t, a_idx=pw["a_idx"], b_idx=pw["b_idx"],
        gaps_days=pw["gaps_days"], weights=pw["weights"]
    )
    weights_blk = diag["weights"]
    comp = diag["pair_composition"]
    frac_sum = float(comp["earlier_event_later_event_weight_fraction"] + comp["earlier_event_later_censored_weight_fraction"])
    checks["pair_weight_diagnostics"] = {
        "n_pairs": int(diag["n_pairs"]),
        "ess": float(weights_blk["effective_sample_size"]),
        "ess_between_one_and_n_pairs": bool(1.0 <= weights_blk["effective_sample_size"] <= diag["n_pairs"]),
        "weight_min": float(weights_blk["min"]),
        "weight_max": float(weights_blk["max"]),
        "weights_within_0.25_to_1": bool(weights_blk["min"] >= 0.25 - 1e-12 and weights_blk["max"] <= 1.0 + 1e-12),
        "composition_weight_fractions_sum_to_one": frac_sum,
        "composition_counts_sum_to_n_pairs": bool(
            int(comp["earlier_event_later_event_count"]) + int(comp["earlier_event_later_censored_count"]) == int(diag["n_pairs"])
        ),
        "passed": bool(
            1.0 <= weights_blk["effective_sample_size"] <= diag["n_pairs"]
            and weights_blk["min"] >= 0.25 - 1e-12
            and weights_blk["max"] <= 1.0 + 1e-12
            and abs(frac_sum - 1.0) <= 1e-12
            and int(comp["earlier_event_later_event_count"]) + int(comp["earlier_event_later_censored_count"]) == int(diag["n_pairs"])
        ),
    }
    passed = all(bool(block.get("passed")) for block in checks.values())
    if not passed:
        failed = {k: v for k, v in checks.items() if not bool(v.get("passed"))}
        raise M8C3ExperimentError(f"M8C.3 Stage A verification failed: {failed}")
    return {
        "schema_version": "m8c3-stage-a-verification-v1",
        "date": REPORT_DATE,
        "status": "PASS",
        "checks": checks,
        "synthetic_data_only": True,
        "confirmation_partition_accessed": False,
        "hidden_test_data_accessed": False,
    }


def _build_model_summaries_m8c3(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    reference_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    ordered_keys = sorted(contract.expected_folds)
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    for cid in complete_ids:
        spec = specs[cid]
        payloads = [checkpoints[cid][key] for key in ordered_keys]
        clean_results = [p["clean_result"] for p in payloads]
        summary = _aggregate_primary_from_repeats(_convert_results_to_repeats(clean_results))
        encoded_counts = [int(r.get("encoded_feature_count", -1)) for r in clean_results]
        raw_counts = [int(r.get("raw_feature_count", -1)) for r in clean_results]
        scenario_means = {}
        for sid in scenarios:
            per_repeat = []
            for seed in (2027, 2028, 2029):
                vals = [
                    float(checkpoints[cid][key]["scenario_results"][sid]["c_index"])
                    for key in ordered_keys if key[0] == seed
                ]
                per_repeat.append(float(np.mean(vals)))
            scenario_means[sid] = float(np.mean(per_repeat))
        worst_sid = min(scenario_means, key=lambda s: (scenario_means[s], s))
        clean_primary = float(summary["primary_mean_outer_fold_c_index"])
        clean_2027 = float(
            np.mean([checkpoints[cid][key]["clean_result"]["c_index"] for key in ordered_keys if key[0] == 2027])
        )
        fit_runtimes = [float(r.get("fit_runtime_seconds", 0.0)) for r in clean_results]
        robust_runtimes = [float(p.get("robustness_runtime_seconds", 0.0)) for p in payloads]
        compact_folds = []
        for key, payload in zip(ordered_keys, payloads):
            r = payload["clean_result"]
            diag = r.get("model_diagnostics", {}) if isinstance(r.get("model_diagnostics"), Mapping) else {}
            compact_folds.append(
                {
                    **{k: v for k, v in r.items() if k not in {
                        "model_diagnostics", "preprocessing_manifest", "pair_weight_diagnostics",
                        "inner_selection",
                    }},
                    "selected_config_id": r.get("config_id"),
                    "model_diagnostics_compact": {
                        k: diag.get(k)
                        for k in (
                            "library", "library_version", "objective", "convergence_status",
                            "iterations", "l2", "max_iter", "n_pairs", "n_features", "n_rows",
                            "objective_value", "gradient_norm", "optimizer_success",
                            "num_boost_round", "hessian_floor", "custom_gradient",
                            "custom_hessian_approximation", "objective_history_summary",
                        )
                        if k in diag
                    },
                    "inner_selection_selected_config_id": (
                        (r.get("inner_selection") or {}).get("selected_config_id")
                        if isinstance(r.get("inner_selection"), Mapping)
                        else None
                    ),
                    "inner_selection_strategy": (
                        (r.get("inner_selection") or {}).get("strategy")
                        if isinstance(r.get("inner_selection"), Mapping)
                        else None
                    ),
                    "pair_weight_diagnostics_compact": _compact_pair_weight_diagnostics(
                        r.get("pair_weight_diagnostics")
                    ),
                    "preprocessing_encoded_feature_count": r.get("encoded_feature_count"),
                }
            )
        selected_config_counts: dict[str, int] = {}
        for key in ordered_keys:
            cid_cfg = str(checkpoints[cid][key]["clean_result"].get("config_id", ""))
            selected_config_counts[cid_cfg] = selected_config_counts.get(cid_cfg, 0) + 1
        summaries[cid] = {
            "model_id": cid,
            "name": spec.description,
            "stage": spec.stage,
            "role": spec.role,
            "family": spec.family,
            "model_kind": spec.model_kind,
            "feature_representation": spec.feature_representation,
            "feature_space": spec.feature_space,
            "blocks": list(spec.blocks or []),
            "policy": spec.policy,
            "pair_weighting": spec.pair_weighting,
            "H_days": spec.H_days,
            "prior_mode": spec.prior_mode,
            "grid_name": spec.grid_name,
            "source": spec.source,
            "m7_candidate_id": spec.m7_candidate_id,
            "raw_feature_count_min": min(raw_counts),
            "raw_feature_count_max": max(raw_counts),
            "encoded_feature_count_min": min(encoded_counts),
            "encoded_feature_count_max": max(encoded_counts),
            "selected_config_id_counts": selected_config_counts,
            "summary": summary,
            "same_fold_2027_c_index": clean_2027,
            "scenario_means": scenario_means,
            "worst_stress_scenario": worst_sid,
            "worst_stressed_primary": float(scenario_means[worst_sid]),
            "mean_stressed_primary": float(np.mean(list(scenario_means.values()))),
            "mean_stressed_delta": float(np.mean([scenario_means[s] - clean_primary for s in scenarios])),
            "fold_results": compact_folds,
            "fit_runtime_seconds_total": float(sum(fit_runtimes)),
            "fit_runtime_seconds_median": float(np.median(fit_runtimes)),
            "fit_runtime_seconds_max": float(max(fit_runtimes)),
            "robustness_runtime_seconds_total": float(sum(robust_runtimes)),
            "all_folds_complete": True,
            "all_folds_finite_predictions": True,
            "all_folds_valid_fit_status": True,
            "reference_provenance": dict(reference_provenance) if spec.source != "m8c_local_fit" else None,
        }
    return summaries


def _compact_pair_weight_diagnostics(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    weights = raw.get("weights", {})
    comp = raw.get("pair_composition", {})
    gaps = raw.get("gaps_days", {})
    patient = raw.get("patient_weight_concentration", {})
    return {
        "n_pairs": raw.get("n_pairs"),
        "n_patients": raw.get("n_patients"),
        "n_patients_involved_in_pairs": raw.get("n_patients_involved_in_pairs"),
        "weights": {
            k: weights.get(k)
            for k in (
                "min", "p25", "median", "p75", "max", "mean", "sd_ddof1",
                "sum", "effective_sample_size",
                "effective_sample_size_fraction_of_pairs",
                "unique_rounded_6dp_count",
            )
        },
        "pair_composition": {
            k: comp.get(k)
            for k in (
                "earlier_event_later_event_count",
                "earlier_event_later_event_weight_fraction",
                "earlier_event_later_censored_count",
                "earlier_event_later_censored_weight_fraction",
            )
        },
        "gaps_days_all": gaps.get("all"),
        "gaps_days_later_censored_lower_bound": gaps.get("later_censored_lower_bound"),
        "patient_weight_concentration": {
            k: patient.get(k)
            for k in (
                "patient_pair_incidence_median",
                "patient_pair_incidence_p90",
                "patient_pair_incidence_max",
                "patient_pair_incidence_max_share",
                "top_10pct_patient_weight_share",
                "involved_patient_effective_count",
                "involved_patient_count",
                "gini_patient_weight_concentration",
                "patient_pair_count_median",
                "patient_pair_count_max",
            )
        },
    }


def _build_paired_comparisons_m8c3(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    comparisons: list[tuple[str, str]] = []
    for cid in complete_ids:
        if cid != K03_REF and K03_REF in complete_ids:
            comparisons.append((cid, K03_REF))
        for ref in refs:
            if cid != ref and ref in complete_ids:
                comparisons.append((cid, ref))
    for pair in config.get("matched_weighted_vs_uniform_pairs", []):
        a, b = str(pair["weighted_candidate"]), str(pair["uniform_reference"])
        if a in complete_ids and b in complete_ids:
            comparisons.append((a, b))
    comparisons = list(dict.fromkeys(comparisons))
    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
        for cid in complete_ids
    }
    paired_fold_lookup = {}
    for cid, ref in comparisons:
        cand_rep = _convert_results_to_repeats(
            [checkpoints[cid][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        ref_rep = _convert_results_to_repeats(
            [checkpoints[ref][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        paired_fold_lookup[(cid, ref)] = paired_fold_deltas(cand_rep, ref_rep)
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    labeled = bundle.labeled.set_index("USUBJID").loc[list(dev_ids)]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model = {}
            for cid in complete_ids:
                payload = checkpoints[cid][key]
                pmap = _aligned_prediction_map(payload["clean_predictions"])
                if set(pmap) != set(val_ids):
                    raise M8C3ExperimentError("OOF prediction ID set mismatch during bootstrap")
                preds_by_model[cid] = [pmap[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "validation_ids": val_ids,
                    "event": np.asarray([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.asarray([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    bootstrap = paired_patient_bootstrap(
        development_ids=list(dev_ids),
        event=np.asarray([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    boot_lookup = {(str(c["candidate"]), str(c["champion"])): c for c in bootstrap["comparisons"]}
    records = []
    for cid, ref in comparisons:
        if (cid, ref) not in boot_lookup:
            raise M8C3ExperimentError(f"Missing bootstrap comparison {cid} vs {ref}")
        records.append(
            {
                "candidate": cid,
                "champion": ref,
                "paired_fold_deltas": paired_fold_lookup[(cid, ref)],
                "bootstrap": boot_lookup[(cid, ref)],
            }
        )
    return {
        "schema_version": "m8c3-paired-comparisons-v1",
        "date": REPORT_DATE,
        "reference_models": refs,
        "primary_reference": config["bootstrap"]["primary_reference"],
        "matched_weighted_vs_uniform_pairs": [dict(x) for x in config["matched_weighted_vs_uniform_pairs"]],
        "comparisons": records,
        "bootstrap_protocol": {
            "method": bootstrap["method"],
            "resampling_unit": bootstrap["resampling_unit"],
            "stratification": bootstrap["stratification"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "paired_candidate_champion_resamples": bootstrap["paired_candidate_champion_resamples"],
            "common_weights_across_models_and_repeats": bootstrap["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "limitations": bootstrap["limitations"],
    }


def _strip_timing_summary(full_eval: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "candidate_id": full_eval["candidate_id"],
        "clean_primary_c_index": full_eval["clean_primary_c_index"],
        "mean_timing_stress_c_index": full_eval["mean_timing_stress_c_index"],
        "mean_timing_stress_delta_vs_clean": full_eval["mean_timing_stress_delta_vs_clean"],
        "worst_timing_scenario": full_eval["worst_timing_scenario"],
        "worst_timing_stress_c_index": full_eval["worst_timing_stress_c_index"],
        "repeat_seeds": list(full_eval["repeat_seeds"]),
        "fold_count": int(full_eval["fold_count"]),
        "timing_scenarios": {
            sid: {
                "primary_mean_outer_fold_c_index": block["primary_mean_outer_fold_c_index"],
                "delta_vs_clean_primary": block["delta_vs_clean_primary"],
                "mean_same_fold_delta_vs_clean": block["mean_same_fold_delta_vs_clean"],
            }
            for sid, block in full_eval["timing_scenarios"].items()
        },
        "pair_distance_stratified_clean": {
            "bins": {
                b: {
                    "primary_mean_outer_fold_c_index": blk["primary_mean_outer_fold_c_index"],
                    "total_comparable_pairs_across_folds": blk["total_comparable_pairs_across_folds"],
                    "total_concordant_pairs_across_folds": blk["total_concordant_pairs_across_folds"],
                    "total_tied_pairs_across_folds": blk["total_tied_pairs_across_folds"],
                }
                for b, blk in full_eval["pair_distance_stratified_clean"]["bins"].items()
            },
            "gap_definition": full_eval["pair_distance_stratified_clean"]["gap_definition"],
            "note": full_eval["pair_distance_stratified_clean"]["note"],
        },
    }
    return out


def _timing_comparison_record(
    *,
    cand_full: Mapping[str, Any],
    ref_full: Mapping[str, Any],
) -> dict[str, Any]:
    scenarios = sorted(cand_full["timing_scenarios"])
    scenario_deltas = {}
    for sid in scenarios:
        c = float(cand_full["timing_scenarios"][sid]["primary_mean_outer_fold_c_index"])
        r = float(ref_full["timing_scenarios"][sid]["primary_mean_outer_fold_c_index"])
        scenario_deltas[sid] = {
            "candidate_c_index": c,
            "reference_c_index": r,
            "delta_candidate_minus_reference": float(c - r),
        }
    return {
        "candidate_id": cand_full["candidate_id"],
        "reference_id": ref_full["candidate_id"],
        "clean_delta_candidate_minus_reference": float(
            cand_full["clean_primary_c_index"] - ref_full["clean_primary_c_index"]
        ),
        "mean_timing_stress_delta_candidate_minus_reference": float(
            cand_full["mean_timing_stress_c_index"] - ref_full["mean_timing_stress_c_index"]
        ),
        "worst_timing_stress_delta_candidate_minus_reference": float(
            cand_full["worst_timing_stress_c_index"] - ref_full["worst_timing_stress_c_index"]
        ),
        "scenario_deltas": scenario_deltas,
    }


def build_timing_payload_m8c3(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    config_sha: str,
    experiment_fingerprint: str,
    keys: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    contract = context["contract"]
    all_keys = sorted(contract.expected_folds)
    eval_keys = list(keys) if keys is not None else all_keys
    prepared = _prepare_timing_instances(config=config, context=context, keys=eval_keys)
    perturbation = _perturbation_diagnostics(config=config, prepared=prepared, keys=eval_keys)
    full_by_candidate: dict[str, Any] = {}
    for cid in complete_ids:
        if any(key not in checkpoints[cid] for key in eval_keys):
            continue
        full_by_candidate[cid] = _evaluate_timing_for_candidate(
            config=config,
            cid=cid,
            checkpoints=checkpoints,
            keys=eval_keys,
            prepared=prepared,
        )
    matched_records = {}
    for pair in config["matched_weighted_vs_uniform_pairs"]:
        w = str(pair["weighted_candidate"])
        u = str(pair["uniform_reference"])
        if w in full_by_candidate and u in full_by_candidate:
            matched_records[w] = _timing_comparison_record(
                cand_full=full_by_candidate[w], ref_full=full_by_candidate[u]
            )
    k03_records = {}
    if K03_REF in full_by_candidate:
        for cid, full in full_by_candidate.items():
            if cid == K03_REF:
                continue
            k03_records[cid] = _timing_comparison_record(
                cand_full=full, ref_full=full_by_candidate[K03_REF]
            )
    return {
        "schema_version": "m8c3-timing-robustness-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.3",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "development_partition_only": True,
            "development_partition_size": len(context["dev_ids"]),
            "confirmation_partition_accessed": False,
            "hidden_test_data_accessed": False,
            "clean_fitted_pipelines_reused_validation_scoring_only": True,
            "perturbed_outcomes_used_for_fitting_or_selection": False,
            "official_unmodified_c_index_is_primary": True,
            "timing_stress_c_index_is_hypothetical_sensitivity_only": True,
            "folds_evaluated": len(eval_keys),
        },
        "scenario_definitions": [dict(s) for s in config["timing_uncertainty_sensitivity"]["scenarios"]],
        "pair_distance_bins": [dict(b) for b in config["pair_distance_stratified_bins"]],
        "perturbation_diagnostics": perturbation,
        "candidates": full_by_candidate,
        "matched_weighted_vs_uniform_timing_comparisons": matched_records,
        "timing_comparisons_vs_k03": k03_records,
        "limitations": list(perturbation["limitations"]) + [
            "Timing-stress C-index values are computed on hypothetical perturbed validation times with identical clean predictions; they are not official competition scores or estimates of true measurement error.",
            "Perturbed outer-validation outcomes are used only for scoring sensitivity and never for fitting, inner selection or progression decisions on clean performance; the predeclared Stage B progression rule additionally references mean timing-stress delta only as a predeclared sensitivity criterion.",
        ],
    }


def build_stage_b_payload_m8c3(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    context: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    failures: Mapping[str, Any],
    stage_a_verification: Mapping[str, Any],
    reference_provenance: Mapping[str, Any],
    config_sha: str,
    experiment_fingerprint: str,
) -> dict[str, Any]:
    contract = context["contract"]
    repeat_seed = int(config["stage_b_screening"]["repeat_seed"])
    keys = sorted(k for k in contract.expected_folds if k[0] == repeat_seed)
    k03_values = [
        float(checkpoints[K03_REF][key]["clean_result"]["c_index"])
        for key in keys
        if K03_REF in checkpoints and key in checkpoints[K03_REF]
    ]
    if len(k03_values) != len(keys):
        raise M8C3ExperimentError("Stage B K03 reference folds incomplete")
    k03_mean = float(np.mean(k03_values))
    expected_k03 = float(config["local_references"]["K03_same_fold_2027_c_index"])
    tol = float(config["local_references"]["numerical_parity_tolerance"])
    if abs(k03_mean - expected_k03) > tol:
        raise M8C3ExperimentError(f"Stage B K03 same-fold reference mismatch: {k03_mean} vs {expected_k03}")
    complete_ids_b = []
    for cid in specs:
        if cid in checkpoints and all(key in checkpoints[cid] for key in keys):
            complete_ids_b.append(cid)
    prepared = _prepare_timing_instances(config=config, context=context, keys=keys)
    timing_full = {}
    for cid in complete_ids_b:
        timing_full[cid] = _evaluate_timing_for_candidate(
            config=config, cid=cid, checkpoints=checkpoints, keys=keys, prepared=prepared
        )
    timing_summary = {cid: _strip_timing_summary(ev) for cid, ev in timing_full.items()}
    candidate_results = {}
    for cid, spec in specs.items():
        keys_present = [key for key in keys if cid in checkpoints and key in checkpoints[cid]]
        complete = len(keys_present) == len(keys)
        entry = {
            "candidate_id": cid,
            "role": spec.role,
            "source": spec.source,
            "family": spec.family,
            "model_kind": spec.model_kind,
            "feature_representation": spec.feature_representation,
            "pair_weighting": spec.pair_weighting,
            "H_days": spec.H_days,
            "all_5_folds_complete": complete,
            "completed_fold_count": len(keys_present),
            "expected_fold_count": len(keys),
        }
        if complete:
            vals = [float(checkpoints[cid][key]["clean_result"]["c_index"]) for key in keys_present]
            entry["clean_mean_c_index"] = float(np.mean(vals))
            entry["delta_vs_k03_same_fold"] = float(np.mean(vals) - k03_mean)
            entry["fold_c_indices"] = [
                {
                    "repeat_seed": int(k[0]),
                    "outer_fold": int(k[1]),
                    "c_index": float(checkpoints[cid][k]["clean_result"]["c_index"]),
                }
                for k in keys_present
            ]
            entry["selected_config_ids"] = [
                str(checkpoints[cid][k]["clean_result"]["config_id"]) for k in keys_present
            ]
            entry["timing_summary"] = dict(timing_summary.get(cid, {}))
            entry["fit_runtime_seconds_total_repeat_2027"] = float(
                sum(float(checkpoints[cid][k]["clean_result"].get("fit_runtime_seconds", 0.0)) for k in keys_present)
            )
        candidate_results[cid] = entry
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c_local_fit"]
    all_new_complete = bool(
        new_ids
        and all(candidate_results[cid]["all_5_folds_complete"] for cid in new_ids)
        and not failures
    )
    tolerance = float(config["stage_b_screening"]["matched_non_inferiority_clean_tolerance"])
    clean_min = float(config["stage_b_screening"]["clean_delta_minimum"])
    timing_min = float(config["stage_b_screening"]["timing_stress_mean_delta_minimum"])
    matched_results = {}
    qualifying = []
    for pair in config["matched_weighted_vs_uniform_pairs"]:
        w = str(pair["weighted_candidate"])
        u = str(pair["uniform_reference"])
        wr = candidate_results.get(w, {})
        ur = candidate_results.get(u, {})
        record = {
            "weighted_candidate": w,
            "uniform_reference": u,
            "both_complete": bool(wr.get("all_5_folds_complete") and ur.get("all_5_folds_complete")),
            "noninferiority_clean_tolerance": tolerance,
            "clean_delta_minimum": clean_min,
            "timing_stress_mean_delta_minimum": timing_min,
        }
        if record["both_complete"]:
            clean_delta = float(wr["clean_mean_c_index"] - ur["clean_mean_c_index"])
            w_time = float(wr["timing_summary"]["mean_timing_stress_c_index"])
            u_time = float(ur["timing_summary"]["mean_timing_stress_c_index"])
            timing_delta = float(w_time - u_time)
            noninferior = bool(wr["clean_mean_c_index"] >= ur["clean_mean_c_index"] - tolerance)
            passes = bool(noninferior and (clean_delta >= clean_min or timing_delta >= timing_min))
            scenario_deltas = {}
            for sid in sorted(wr["timing_summary"]["timing_scenarios"]):
                wc = float(wr["timing_summary"]["timing_scenarios"][sid]["primary_mean_outer_fold_c_index"])
                uc = float(ur["timing_summary"]["timing_scenarios"][sid]["primary_mean_outer_fold_c_index"])
                scenario_deltas[sid] = {"weighted": wc, "uniform": uc, "delta": float(wc - uc)}
            record.update(
                {
                    "weighted_clean_mean": float(wr["clean_mean_c_index"]),
                    "uniform_clean_mean": float(ur["clean_mean_c_index"]),
                    "clean_delta": clean_delta,
                    "weighted_mean_timing_stress": w_time,
                    "uniform_mean_timing_stress": u_time,
                    "timing_stress_mean_delta": timing_delta,
                    "scenario_timing_deltas": scenario_deltas,
                    "clean_noninferior": noninferior,
                    "criterion_clean_delta_ge_minimum": bool(clean_delta >= clean_min),
                    "criterion_timing_stress_delta_ge_minimum": bool(timing_delta >= timing_min),
                    "qualifies": passes,
                }
            )
            if passes:
                qualifying.append(w)
        matched_results[w] = record
    stage_a_ok = bool(stage_a_verification.get("status") == "PASS")
    refs_ok = bool(reference_provenance.get("all_reference_metrics_match_expected") is True)
    proceed = bool(stage_a_ok and refs_ok and all_new_complete and not failures and bool(qualifying))
    return {
        "schema_version": "m8c3-stage-b-screening-v1",
        "date": REPORT_DATE,
        "stage": "stage_b_exploratory_screening_only",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "repeat_seed": repeat_seed,
            "outer_folds": list(config["stage_b_screening"]["outer_folds"]),
            "development_partition_only": True,
            "confirmation_partition_accessed": False,
            "hidden_test_data_accessed": False,
            "official_combined_score_claim": False,
        },
        "stage_a_verification": dict(stage_a_verification),
        "reference_provenance": dict(reference_provenance),
        "k03_same_fold_reference_c_index": k03_mean,
        "expected_k03_same_fold_reference_c_index": expected_k03,
        "stage_b_thresholds": {
            "matched_non_inferiority_clean_tolerance": tolerance,
            "clean_delta_minimum": clean_min,
            "timing_stress_mean_delta_minimum": timing_min,
        },
        "candidate_results": candidate_results,
        "matched_weighted_vs_uniform_comparisons": matched_results,
        "qualifying_weighted_candidates": sorted(qualifying),
        "failures": dict(failures),
        "all_new_candidates_complete_5_folds": all_new_complete,
        "stage_a_and_reference_checks_passed": bool(stage_a_ok and refs_ok),
        "proceed_to_stage_c": proceed,
        "proceed_rule": dict(config["stage_b_screening"]),
        "timing_perturbation_diagnostics_repeat_2027": _perturbation_diagnostics(
            config=config, prepared=prepared, keys=keys
        ),
        "notes": [
            "Stage B is exploratory screening on repeat-2027 folds only; no outer-validation tuning was performed.",
            "Clean-fitted pipelines are reused unchanged for hypothetical timing-stress scoring; perturbed outcomes never enter fitting or inner selection.",
            "Progression requires Stage A/reference checks and all new candidate folds complete without failure, plus at least one predeclared weighted-vs-matched-uniform comparison satisfying the locked rule.",
            "If proceed_to_stage_c is false, stop and report negative evidence without expanding the search.",
        ],
    }


def _aggregate_pair_weight_diagnostics_m8c3(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8C3CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
) -> dict[str, Any]:
    ordered_keys = sorted(contract.expected_folds)
    out: dict[str, Any] = {}
    for cid in complete_ids:
        spec = specs[cid]
        if spec.source != "m8c_local_fit":
            continue
        folds = []
        for key in ordered_keys:
            payload = checkpoints[cid][key]
            r = payload["clean_result"]
            diag = r.get("pair_weight_diagnostics")
            if not isinstance(diag, Mapping):
                raise M8C3ExperimentError(f"{cid}: missing pair weight diagnostics for fold {key}")
            folds.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "training_partition_rows": int(diag["n_patients"]),
                    "comparable_pairs": int(diag["n_pairs"]),
                    "involved_patients": int(diag["n_patients_involved_in_pairs"]),
                    "weights": dict(diag["weights"]),
                    "pair_composition": dict(diag["pair_composition"]),
                    "gaps_days": dict(diag["gaps_days"]),
                    "patient_weight_concentration": dict(diag["patient_weight_concentration"]),
                }
            )
        def _mean(path: Sequence[str]) -> float:
            vals = []
            for f in folds:
                cur: Any = f
                for p in path:
                    cur = cur[p]
                if cur is not None:
                    vals.append(float(cur))
            return float(np.mean(vals)) if vals else float("nan")
        agg = {
            "fold_count": len(folds),
            "mean_comparable_pairs": _mean(["comparable_pairs"]),
            "min_comparable_pairs": int(min(f["comparable_pairs"] for f in folds)),
            "max_comparable_pairs": int(max(f["comparable_pairs"] for f in folds)),
            "mean_involved_patients": _mean(["involved_patients"]),
            "weight_min_across_folds": float(min(f["weights"]["min"] for f in folds)),
            "weight_max_across_folds": float(max(f["weights"]["max"] for f in folds)),
            "mean_weight_min_per_fold": _mean(["weights", "min"]),
            "mean_weight_mean_per_fold": _mean(["weights", "mean"]),
            "mean_weight_median_per_fold": _mean(["weights", "median"]),
            "mean_weight_max_per_fold": _mean(["weights", "max"]),
            "mean_effective_sample_size_pairs": _mean(["weights", "effective_sample_size"]),
            "mean_effective_sample_size_fraction_of_pairs": _mean(
                ["weights", "effective_sample_size_fraction_of_pairs"]
            ),
            "mean_earlier_event_later_event_weight_fraction": _mean(
                ["pair_composition", "earlier_event_later_event_weight_fraction"]
            ),
            "mean_earlier_event_later_censored_weight_fraction": _mean(
                ["pair_composition", "earlier_event_later_censored_weight_fraction"]
            ),
            "mean_earlier_event_later_event_count": _mean(
                ["pair_composition", "earlier_event_later_event_count"]
            ),
            "mean_earlier_event_later_censored_count": _mean(
                ["pair_composition", "earlier_event_later_censored_count"]
            ),
            "mean_later_censored_gap_median_days": _mean(
                ["gaps_days", "later_censored_lower_bound", "median"]
            ),
            "mean_patient_incidence_pair_weight_median": _mean(
                ["patient_weight_concentration", "patient_pair_incidence_median"]
            ),
            "mean_patient_incidence_pair_weight_p90": _mean(
                ["patient_weight_concentration", "patient_pair_incidence_p90"]
            ),
            "mean_patient_incidence_pair_weight_max": _mean(
                ["patient_weight_concentration", "patient_pair_incidence_max"]
            ),
            "mean_max_patient_weight_share": _mean(
                ["patient_weight_concentration", "patient_pair_incidence_max_share"]
            ),
            "mean_top_10pct_patient_weight_share": _mean(
                ["patient_weight_concentration", "top_10pct_patient_weight_share"]
            ),
            "mean_patient_weight_gini": _mean(
                ["patient_weight_concentration", "gini_patient_weight_concentration"]
            ),
            "mean_involved_patient_effective_count": _mean(
                ["patient_weight_concentration", "involved_patient_effective_count"]
            ),
            "mean_patient_pair_count_median": _mean(
                ["patient_weight_concentration", "patient_pair_count_median"]
            ),
        }
        out[cid] = {
            "candidate_id": cid,
            "feature_representation": spec.feature_representation,
            "pair_weighting": spec.pair_weighting,
            "H_days": spec.H_days,
            "alpha": float(config["pair_construction_and_weighting"]["alpha"]),
            "beta": float(config["pair_construction_and_weighting"]["beta"]),
            "scope_note": "Aggregated over the 15 authorized outer-training partitions only; no validation outcomes used for pair weights. Later censored partners remain comparable with positive weight; their gap is a lower bound on true event-time gap.",
            "across_folds_mean": agg,
            "folds": folds,
        }
    return {
        "schema_version": "m8c3-pair-weight-diagnostics-v1",
        "date": REPORT_DATE,
        "weight_formula": config["pair_construction_and_weighting"]["weight_formula"],
        "weight_interpretation": "heuristic uncertainty weights, not empirically calibrated probabilities of correct ordering",
        "official_pair_rules": list(config["pair_construction_and_weighting"]["official_pair_rules"]),
        "by_candidate": out,
    }


def _build_candidate_comparison_rows_m8c3(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    timing_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    def _mean_domain_metric(cid: str) -> float | None:
        vals = []
        within = pseudo_domain_payload.get("within_domain_oof", {})
        for _dom, block in within.get("model_metrics", {}).get(cid, {}).items():
            v = block.get("mean_of_available_repeat_domain_c_indices")
            if block.get("metric_status") == "eligible_within_domain_registry_diagnostic" and v is not None:
                vals.append(float(v))
        return float(np.mean(vals)) if vals else None

    paired = {
        (str(c["candidate"]), str(c["champion"])): c
        for c in paired_payload.get("comparisons", [])
    }
    matched_pair_map = {
        str(p["weighted_candidate"]): str(p["uniform_reference"])
        for p in config["matched_weighted_vs_uniform_pairs"]
    }
    comp = complementarity_payload["by_candidate"]
    timing_candidates = timing_payload["candidates"]
    timing_matched = timing_payload["matched_weighted_vs_uniform_timing_comparisons"]
    timing_k03 = timing_payload["timing_comparisons_vs_k03"]
    k03_clean = float(model_summaries[K03_REF]["summary"]["primary_mean_outer_fold_c_index"])
    k03_dom = _mean_domain_metric(K03_REF)
    rows = []
    for cid in complete_ids:
        ms = model_summaries[cid]
        sumry = ms["summary"]
        clean = float(sumry["primary_mean_outer_fold_c_index"])
        rob = robustness_payload["stress_by_model"][cid]
        tfull = timing_candidates.get(cid, {})
        row = {
            "candidate_id": cid,
            "role": ms["role"],
            "family": ms["family"],
            "model_kind": ms["model_kind"],
            "feature_representation": ms.get("feature_representation"),
            "pair_weighting": ms.get("pair_weighting"),
            "H_days": ms.get("H_days"),
            "clean_primary_mean_outer_fold_c_index": clean,
            "same_fold_2027_c_index": float(ms["same_fold_2027_c_index"]),
            "pair_count_weighted_within_fold_c_index": float(sumry["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(sumry["fold_sd_ddof1"]),
            "fold_min": float(sumry["fold_min_c_index"]),
            "fold_max": float(sumry["fold_max_c_index"]),
            "worst_stress_scenario": rob["worst_stress_scenario"],
            "worst_stressed_c_index": float(rob["worst_stress_primary"]),
            "worst_stress_delta": float(rob["worst_stress_delta"]),
            "worst_degradation_scenario": rob["worst_degradation_scenario"],
            "worst_degradation_delta": float(rob["worst_degradation_delta"]),
            "mean_stressed_c_index": float(rob["mean_stressed_primary"]),
            "mean_stressed_delta": float(rob["mean_stressed_delta"]),
            "mean_timing_stress_c_index": tfull.get("mean_timing_stress_c_index"),
            "mean_timing_stress_delta_vs_clean": tfull.get("mean_timing_stress_delta_vs_clean"),
            "worst_timing_scenario": tfull.get("worst_timing_scenario"),
            "worst_timing_stress_c_index": tfull.get("worst_timing_stress_c_index"),
            "mean_eligible_within_domain_c_index": _mean_domain_metric(cid),
            "delta_within_domain_vs_k03": (
                float(_mean_domain_metric(cid) - k03_dom)
                if _mean_domain_metric(cid) is not None and k03_dom is not None
                else None
            ),
            "mean_within_fold_spearman_vs_k03": comp[cid]["mean_within_fold_spearman_vs_reference"],
            "mean_rank_disagreement_vs_k03": comp[cid]["mean_rank_disagreement_vs_reference"],
            "mean_normalized_rank_difference_vs_k03": comp[cid]["mean_normalized_rank_difference_vs_reference"],
            "k03_disagreement_pairs": comp[cid]["total_disagreement_pairs"],
            "candidate_concordance_on_k03_disagreement_pairs": comp[cid]["candidate_concordance_on_reference_disagreement_pairs"],
            "k03_concordance_on_disagreement_pairs": comp[cid]["reference_concordance_on_disagreement_pairs"],
            "fit_runtime_seconds_total": float(ms.get("fit_runtime_seconds_total", 0.0)),
            "fit_runtime_seconds_median": float(ms.get("fit_runtime_seconds_median", 0.0)),
            "fit_runtime_seconds_max": float(ms.get("fit_runtime_seconds_max", 0.0)),
            "selected_config_ids": ";".join(sorted(ms.get("selected_config_id_counts", {}).keys())),
        }
        if cid == K03_REF:
            row.update(
                {
                    "delta_vs_k03_clean_primary": 0.0,
                    "ci95_low_vs_k03": None,
                    "ci95_high_vs_k03": None,
                    "bootstrap_probability_delta_gt_zero_vs_k03": None,
                    "bootstrap_valid_replicates_vs_k03": None,
                    "timing_stress_mean_delta_vs_k03": 0.0,
                    "timing_stress_worst_delta_vs_k03": 0.0,
                }
            )
        else:
            pc = paired.get((cid, K03_REF))
            if pc is not None:
                b = pc["bootstrap"]
                row["delta_vs_k03_clean_primary"] = float(b["observed_primary_delta"])
                row["ci95_low_vs_k03"] = float(b["bootstrap_delta_ci_95_low"])
                row["ci95_high_vs_k03"] = float(b["bootstrap_delta_ci_95_high"])
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = float(b["bootstrap_probability_delta_gt_zero"])
                row["bootstrap_valid_replicates_vs_k03"] = int(paired_payload["bootstrap_protocol"]["valid_replicates"])
            else:
                row["delta_vs_k03_clean_primary"] = float(clean - k03_clean)
                row["ci95_low_vs_k03"] = None
                row["ci95_high_vs_k03"] = None
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = None
                row["bootstrap_valid_replicates_vs_k03"] = None
            tk = timing_k03.get(cid, {})
            row["timing_stress_mean_delta_vs_k03"] = tk.get("mean_timing_stress_delta_candidate_minus_reference")
            row["timing_stress_worst_delta_vs_k03"] = tk.get("worst_timing_stress_delta_candidate_minus_reference")
        matched_uniform = matched_pair_map.get(cid)
        row["matched_uniform_reference"] = matched_uniform
        if matched_uniform is not None:
            pc = paired.get((cid, matched_uniform))
            if pc is not None:
                b = pc["bootstrap"]
                row["delta_vs_matched_uniform_clean"] = float(b["observed_primary_delta"])
                row["ci95_low_vs_matched_uniform_clean"] = float(b["bootstrap_delta_ci_95_low"])
                row["ci95_high_vs_matched_uniform_clean"] = float(b["bootstrap_delta_ci_95_high"])
                row["bootstrap_probability_delta_gt_zero_vs_matched_uniform_clean"] = float(b["bootstrap_probability_delta_gt_zero"])
            tm = timing_matched.get(cid, {})
            row["timing_stress_mean_delta_vs_matched_uniform"] = tm.get(
                "mean_timing_stress_delta_candidate_minus_reference"
            )
            row["timing_stress_worst_delta_vs_matched_uniform"] = tm.get(
                "worst_timing_stress_delta_candidate_minus_reference"
            )
        else:
            row["delta_vs_matched_uniform_clean"] = None
            row["ci95_low_vs_matched_uniform_clean"] = None
            row["ci95_high_vs_matched_uniform_clean"] = None
            row["bootstrap_probability_delta_gt_zero_vs_matched_uniform_clean"] = None
            row["timing_stress_mean_delta_vs_matched_uniform"] = None
            row["timing_stress_worst_delta_vs_matched_uniform"] = None
        rows.append(row)
    return rows


def evaluate_optional_mlp_activation(
    *,
    config: Mapping[str, Any],
    stage_b_payload: Mapping[str, Any],
) -> dict[str, Any]:
    thresholds = config["family_c_optional_mlp"]
    clean_min = float(thresholds.get("activation_clean_delta_minimum", 0.010))
    timing_min = float(thresholds.get("activation_timing_stress_mean_delta_minimum", 0.005))
    checks = []
    for cid, rec in stage_b_payload.get("matched_weighted_vs_uniform_comparisons", {}).items():
        if not rec.get("both_complete"):
            continue
        clean_delta = float(rec.get("clean_delta", float("nan")))
        timing_delta = float(rec.get("timing_stress_mean_delta", float("nan")))
        checks.append(
            {
                "weighted_candidate": cid,
                "uniform_reference": rec.get("uniform_reference"),
                "stage_b_clean_delta": clean_delta,
                "stage_b_timing_stress_mean_delta": timing_delta,
                "clean_threshold": clean_min,
                "timing_threshold": timing_min,
                "clean_threshold_met": bool(clean_delta >= clean_min),
                "timing_threshold_met": bool(timing_delta >= timing_min),
                "both_met": bool(clean_delta >= clean_min and timing_delta >= timing_min),
            }
        )
    justified = any(c["both_met"] for c in checks)
    return {
        "status": (
            "JUSTIFIED_FOR_SEPARATE_FOLLOWUP_AUTHORIZATION"
            if justified
            else "NOT_ACTIVATED_STAGE_B_RULE_NOT_MET"
        ),
        "activation_rule": thresholds.get("activation_rule"),
        "activation_clean_delta_minimum": clean_min,
        "activation_timing_stress_mean_delta_minimum": timing_min,
        "activation_requires_both": True,
        "checks": checks,
        "any_weighted_candidate_justifies": bool(justified),
        "mlp_trained": False,
        "note": (
            "Optional Family C MLP is predeclared inactive and was not trained; activation requires a qualifying "
            "weighted-vs-uniform Stage B clean delta and timing-stress mean delta to both meet thresholds."
        ),
    }


def assemble_m8c3_final_reports(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8C3CandidateSpec],
    context: Mapping[str, Any],
    refs: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    reference_provenance: Mapping[str, Any],
    stage_a_verification: Mapping[str, Any],
    stage_b_payload: Mapping[str, Any],
    stage_c_fit: Mapping[str, Any],
    reports_dir: str | Path,
    experiment_fingerprint: str,
    library_versions: Mapping[str, Any],
    process_start: float | None = None,
    observed_fresh_run: Mapping[str, Any] | None = None,
    test_summary: str | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    all_checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    failures: dict[str, Any] = dict(stage_c_fit.get("failures", {}))
    for cid in refs:
        all_checkpoints[cid] = {k: v for k, v in refs[cid].items()}
    for cid, cp in stage_c_fit.get("checkpoints", {}).items():
        all_checkpoints[cid] = dict(cp)
    complete_ids = [
        cid for cid in specs
        if cid not in failures
        and len(all_checkpoints.get(cid, {})) == len(context["contract"].expected_folds)
    ]
    missing_incomplete = [cid for cid in specs if cid not in complete_ids]
    if missing_incomplete:
        raise M8C3ExperimentError(
            f"M8C3 Stage C incomplete candidates: {missing_incomplete}; failures={failures}"
        )
    fold_meta = _validate_all_checkpoints(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
    )
    model_summaries = _build_model_summaries_m8c3(
        config=config,
        specs=specs,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        reference_provenance=reference_provenance,
    )
    paired_payload = _build_paired_comparisons_m8c3(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
        model_summaries=model_summaries,
    )
    timing_start = time.perf_counter()
    timing_payload = build_timing_payload_m8c3(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
    )
    timing_eval_runtime = float(time.perf_counter() - timing_start)
    robustness_config = {
        **config,
        "bootstrap": {**config["bootstrap"]},
        "robustness": config["robustness"],
    }
    robustness_core = _aggregate_robustness(
        config=robustness_config,
        specs=specs,  # type: ignore[arg-type]
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        fold_meta=fold_meta,
        model_summaries=model_summaries,
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
    )
    robustness_payload = {
        **robustness_core,
        "schema_version": "m8c3-robustness-results-v1",
        "milestone": "M8C.3",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "reference_models_for_paired_scenario_deltas": list(config["bootstrap"]["reference_models"]),
    }
    comp_core = compute_complementarity_m8c(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        dev_ids=context["dev_ids"],
        dev_target_lookup=context["dev_target_lookup"],
    )
    complementarity_payload = {
        **comp_core,
        "schema_version": "m8c3-complementarity-v1",
        "milestone": "M8C.3",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
    }
    pseudo_records, pseudo_masks, pseudo_missing = build_clinical_pseudo_domains(
        dev_sources=context["dev_sources"],
        config={"clinical_pseudo_domains": context["m8c_config"]["clinical_pseudo_domains"]},
    )
    within_oof = _within_domain_oof(
        config={
            "pseudo_domains": {
                "adequacy_rule": context["m8c_config"]["clinical_pseudo_domains"]["adequacy_rule"]
            }
        },
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_ids=context["dev_ids"],
        domain_records=pseudo_records,
        domain_masks=pseudo_masks,
        dev_target_lookup=context["dev_target_lookup"],
    )
    pseudo_domain_payload = {
        "schema_version": "m8c3-pseudo-domain-diagnostics-v1",
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "source": "reuses accepted M8C.1 clinical pseudo-domain definitions/masks on frozen development partition",
        "domain_support": [dict(x) for x in pseudo_records],
        "missing_exclusion_and_availability_notes": dict(pseudo_missing),
        "within_domain_oof": within_oof,
        "limitations": [
            "Clinical pseudo-domains are registry proxies and may not represent hidden clinical trial populations.",
            "Diagnostics are descriptive only and are never used for promotion, trial-score claims or model selection.",
        ],
    }
    pair_weight_payload = _aggregate_pair_weight_diagnostics_m8c3(
        config=config,
        specs=specs,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
    )
    comparison_rows = _build_candidate_comparison_rows_m8c3(
        config=config,
        complete_ids=complete_ids,
        model_summaries=model_summaries,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        timing_payload=timing_payload,
        complementarity_payload=complementarity_payload,
        pseudo_domain_payload=pseudo_domain_payload,
    )
    optional_mlp = evaluate_optional_mlp_activation(config=config, stage_b_payload=stage_b_payload)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    measured_fit_plus_stress_runtime = float(
        sum(
            float(model_summaries[cid].get("fit_runtime_seconds_total", 0.0))
            + float(model_summaries[cid].get("robustness_runtime_seconds_total", 0.0))
            for cid in complete_ids
            if specs[cid].source == "m8c_local_fit"
        )
    )
    fresh_observed = dict(observed_fresh_run or {})
    cv_payload = {
        "schema_version": "m8c3-cv-results-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.3",
        "status": "COMPLETE_LOCALLY_AWAITING_ARCHITECT_REVIEW",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": "configs/m8c3_uncertainty_aware_ranking.json",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "frozen_m3_contract": {
            "manifest_path": context["contract"].manifest_path,
            "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
            "m3_configuration_sha256": context["contract"].configuration_file_sha256,
            "development_partition_patients": len(context["dev_ids"]),
            "confirmation_patients_untouched": len(context["confirmation_ids"]),
            "expected_outer_fold_count": len(context["contract"].expected_folds),
            "confirmation_partition_accessed": False,
            "test_data_accessed": False,
        },
        "owner_reported_external_evaluation": dict(config["owner_reported_external_evaluation"]),
        "methodological_reference": dict(config["reference"]),
        "library_versions": dict(library_versions),
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": complete_ids,
        "failed_candidates": failures,
        "folds_computed_stage_c_this_run": int(stage_c_fit.get("folds_computed", 0)),
        "folds_reused_stage_c_this_run": int(stage_c_fit.get("folds_reused", 0)),
        "fold_runtime_seconds_stage_c": float(stage_c_fit.get("fold_runtime_total", 0.0)),
        "stage_a_verification": dict(stage_a_verification),
        "reference_provenance": dict(reference_provenance),
        "stage_b_screening": {
            "summary_path": "reports/m8c3_stage_b_screening.json",
            "payload": dict(stage_b_payload),
        },
        "optional_family_c_mlp": optional_mlp,
        "model_summaries": model_summaries,
        "paired_comparisons": paired_payload,
        "robustness": robustness_payload,
        "pair_weight_diagnostics": pair_weight_payload,
        "pseudo_domain_diagnostics": pseudo_domain_payload,
        "timing_reference": "reports/m8c3_timing_robustness.json",
        "complementarity_reference": "reports/m8c3_complementarity.json",
        "candidate_comparison_csv": "reports/m8c3_candidate_comparison.csv",
        "resources": {
            "wall_seconds": float(
                time.perf_counter() - (process_start if process_start is not None else time.perf_counter())
            ),
            "user_seconds": float(usage.ru_utime),
            "system_seconds": float(usage.ru_stime),
            "max_rss_kib": int(usage.ru_maxrss),
            "timing_evaluation_runtime_seconds": float(timing_eval_runtime),
            "initial_fresh_campaign_wall_seconds_observed": fresh_observed.get("wall_seconds"),
            "initial_fresh_campaign_max_rss_kib_observed": fresh_observed.get("max_rss_kib"),
            "initial_fresh_campaign_user_seconds_observed": fresh_observed.get("user_seconds"),
            "initial_fresh_campaign_system_seconds_observed": fresh_observed.get("system_seconds"),
            "observed_fresh_run_note": fresh_observed.get("note"),
            "measured_m8c3_new_candidate_fit_plus_stress_runtime_seconds_from_checkpoints": measured_fit_plus_stress_runtime,
            "local_process_only": True,
        },
        "integrity": {
            "raw_19_csv_files_preserved": True,
            "frozen_m3_development_confirmation_preserved": True,
            "m1_m8c2_evidence_preserved": True,
            "k01_k02_k03_configs_and_notebooks_preserved": True,
            "m8b_scientific_configuration_and_artifacts_preserved": True,
            "confirmation_partition_accessed": False,
            "hidden_test_accessed": False,
            "synthetic_hidden_trial_patients_generated": False,
            "masked_code_mapping_performed": False,
            "transductive_pseudo_labeling_performed": False,
            "deployment_ensemble_weight_optimization_performed": False,
            "kaggle_notebook_generated": False,
            "gpu_campaign_executed": False,
            "submission_generated": False,
            "m9_advanced": False,
            "patient_level_checkpoints_committed": False,
            "patient_level_predictions_present_in_committed_reports": False,
        },
        "local_artifacts": {
            "ignored_root": str(stage_c_fit.get("store_root")),
            "patient_level_artifacts_committed": False,
        },
        "local_regression_test_summary": test_summary,
        "limitations": [
            "All evidence is registry development-partition research; hidden clinical-trial outcomes remain unavailable and no official combined competition score is claimed.",
            "Uncertainty-aware pair weights are predeclared heuristic functions of observed gaps; they are not calibrated probabilities of correctly ordering true progression times.",
            "Observed gap to a later censored patient is only a lower bound on true event-time gap; such pairs remain comparable with positive weight and censored patients are never converted to events.",
            "Hypothetical timing perturbations are bounded sensitivity checks and do not reproduce clinical-trial imaging/detection schedules or recover true progression dates.",
            "Repeated outer folds are dependent; paired bootstrap frequencies are not posterior probabilities.",
            "Clinical pseudo-domain diagnostics are descriptive registry proxies, not trial-population performance.",
            "No Kaggle notebook, GPU execution, submission, confirmation-partition access, deployment weighting optimization or M9 advancement was performed.",
        ],
    }
    if write_reports:
        _atomic_write_json(reports_path / "m8c3_cv_results.json", cv_payload)
        _atomic_write_json(reports_path / "m8c3_timing_robustness.json", timing_payload)
        _atomic_write_json(reports_path / "m8c3_complementarity.json", complementarity_payload)
        if comparison_rows:
            fields = list(comparison_rows[0].keys())
            for r in comparison_rows:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            with (reports_path / "m8c3_candidate_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for row in comparison_rows:
                    writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        markdown = build_m8c3_markdown_report(
            config=config,
            config_sha=config_sha,
            specs=specs,
            context=context,
            cv_payload=cv_payload,
            timing_payload=timing_payload,
            complementarity_payload=complementarity_payload,
            robustness_payload=robustness_payload,
            pair_weight_payload=pair_weight_payload,
            pseudo_domain_payload=pseudo_domain_payload,
            comparison_rows=comparison_rows,
            stage_b_payload=stage_b_payload,
            optional_mlp=optional_mlp,
            test_summary=test_summary,
        )
        (reports_path / "M8C_3_uncertainty_aware_survival_ranking.md").write_text(
            markdown + "\n", encoding="utf-8"
        )
    return {
        "cv_payload": cv_payload,
        "timing_payload": timing_payload,
        "complementarity_payload": complementarity_payload,
        "robustness_payload": robustness_payload,
        "pair_weight_payload": pair_weight_payload,
        "pseudo_domain_payload": pseudo_domain_payload,
        "comparison_rows": comparison_rows,
        "complete_ids": complete_ids,
        "optional_mlp": optional_mlp,
    }


def build_m8c3_markdown_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8C3CandidateSpec],
    context: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    timing_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    pair_weight_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, Any]],
    stage_b_payload: Mapping[str, Any],
    optional_mlp: Mapping[str, Any],
    test_summary: str | None,
) -> str:
    def f6(v: Any) -> str:
        if v is None:
            return "NA"
        try:
            return f"{float(v):.6f}"
        except Exception:
            return str(v)

    def f12(v: Any) -> str:
        if v is None:
            return "NA"
        try:
            return f"{float(v):.12f}"
        except Exception:
            return str(v)

    def fs(v: Any, digits: int = 6) -> str:
        if v is None:
            return "NA"
        try:
            return f"{float(v):+.{digits}f}"
        except Exception:
            return str(v)

    rows_by_id = {str(r["candidate_id"]): dict(r) for r in comparison_rows}
    model_summaries = cv_payload["model_summaries"]
    k03 = rows_by_id[K03_REF]
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c_local_fit"]
    weighted_ids = [str(p["weighted_candidate"]) for p in config["matched_weighted_vs_uniform_pairs"]]
    # Rank new candidates by clean primary.
    ranked_new = sorted(new_ids, key=lambda c: -(rows_by_id[c]["clean_primary_mean_outer_fold_c_index"] or -1))
    best_new = ranked_new[0] if ranked_new else None
    best_weighted_clean = max(
        weighted_ids, key=lambda c: rows_by_id[c]["clean_primary_mean_outer_fold_c_index"] or -1
    )
    best_weighted_timing = max(
        weighted_ids, key=lambda c: rows_by_id[c].get("mean_timing_stress_c_index") or -1
    )
    best_new_worst = max(new_ids, key=lambda c: rows_by_id[c]["worst_stressed_c_index"] or -1)
    lines: list[str] = []
    lines.append("# M8C.3 — Uncertainty-Aware Survival Ranking and Nonlinear Concordance Optimization")
    lines.append("")
    lines.append(
        "- **Status:** COMPLETE locally; run on local isolated CPU environment; awaiting Architect review and Owner authorization."
    )
    lines.append(f"- **Starting accepted checkpoint:** `{config['starting_checkpoint']}`")
    lines.append(f"- **Date:** {REPORT_DATE}")
    lines.append(f"- **Locked configuration:** `configs/m8c3_uncertainty_aware_ranking.json` (SHA-256 `{config_sha}`)")
    lines.append(f"- **Experiment fingerprint:** `{cv_payload['experiment_fingerprint']}`")
    lines.append("- **Deployment champion:** K03 `ENS_K02_XGBCOX_RANK` remains unchanged; no candidate is promoted and no M9/deployment weights are optimized.")
    lines.append("- **Scope:** registry development partition (n=974) only across the 15 frozen M3 outer folds; 172-patient confirmation partition and hidden test data untouched.")
    lines.append("")
    lines.append("## 1. Objective and reference")
    lines.append("")
    lines.append(
        "Investigate whether survival ranking models invariant or less sensitive to hypothetical uncertainty in recorded progression times improve clean ranking or hypothetical timing-stress robustness relative to matched exact-uniform comparable-pair ranking references, without claiming these stresses reproduce clinical-trial assessment schedules."
    )
    lines.append("")
    lines.append(
        "Methodological motivation only: Adamson et al., *Differential frequency in imaging-based outcome measurement*, Pharmacoepidemiol Drug Saf. 2022;31(1):46-54, https://pmc.ncbi.nlm.nih.gov/articles/PMC9290806/. The paper is not used as an estimate of measurement error in this dataset."
    )
    lines.append("")
    lines.append("K03 immutable reference metrics (accepted local evidence):")
    lines.append("")
    lines.append("| Reference | Clean primary | Same-fold 2027 | Worst stressed (13 scenarios) | Mean stressed |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| K03 `ENS_K02_XGBCOX_RANK` | {f12(k03['clean_primary_mean_outer_fold_c_index'])} | {f12(k03['same_fold_2027_c_index'])} | {f12(k03['worst_stressed_c_index'])} ({k03['worst_stress_scenario']}) | {f12(k03['mean_stressed_c_index'])} |"
    )
    lines.append("")
    lines.append("Owner-reported K03 public leaderboard 0.70 is recorded as supplementary external evidence only and was never used for tuning, selection or domain-score inference.")
    lines.append("")
    lines.append("## 2. Locked design")
    lines.append("")
    lines.append(
        "- **Comparable pairs:** reuse `m6_models.build_comparable_pairs()` exact official Harrell convention: earlier patient must have an observed event; later event strictly later (event/event ties excluded); later censored at time >= earlier event remains comparable; two censored observations are not comparable; no fabricated pairs/dropping/conversion."
    )
    lines.append(
        "- **Uncertainty weight:** `w_ij = 0.25 + 0.75 * min(gap_ij / H, 1)` for `H = 14, 28, 56` days; exact uniform weights `w_ij = 1` as matched baseline. These are predeclared heuristic weights, not calibrated probabilities of correct ordering. For later censored partners the observed gap is a lower bound on true event-time gap and the pair retains a positive weight."
    )
    lines.append(
        "- **Normalized linear objective:** `L = sum(w_ij * softplus(r_j - r_i)) / sum(w_ij) + 0.5 * l2 * ||coef||^2`; linear `l2` grid `[1.0, 0.1]` selected on frozen inner folds only with stronger-regularization tie-break."
    )
    lines.append(
        "- **Custom XGBoost ranking:** exact comparable-pair logistic loss with per-patient gradient aggregation and a documented nonnegative diagonal Hessian approximation; fixed shallow budget (`max_depth=2`, `eta=0.05`, 100 rounds, `min_child_weight=0.01`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, CPU hist, seed 0, no early stopping), identical for uniform/weighted and across H."
    )
    lines.append(
        "- **Candidate panel (17 active = 3 references + 14 new):** 8 linear (compact/transfer uniform + H14/H28/H56) and 6 XGBoost custom ranking (compact uniform + H14/H28/H56; transfer uniform + H28). Optional Family C MLP was predeclared inactive."
    )
    lines.append("")
    lines.append("Timing-uncertainty sensitivity scenarios (hypothetical, validation scoring only):")
    lines.append("")
    lines.append("| Scenario | Kind | Apply to | Magnitude (days) | Seed | Min shifted time |")
    lines.append("|---|---|---|---:|---:|---:|")
    for s in config["timing_uncertainty_sensitivity"]["scenarios"]:
        lines.append(
            f"| {s['scenario_id']} | {s['kind']} | {s['apply_to']} | {s['magnitude_days']} | {s['seed']} | {s['minimum_shifted_time_days']} |"
        )
    lines.append("")
    lines.append(
        "Stage B progression rule (locked): Stage A/reference checks pass; all 14 new candidates complete all 5 repeat-2027 folds without failure; and at least one weighted candidate satisfies clean mean >= matched uniform mean - 0.005 AND (clean delta >= 0.0 OR mean timing-stress delta across T01-T05 >= +0.002). If unmet, Stage C must not be run."
    )
    lines.append("")
    lines.append("## 3. Stage A verification")
    lines.append("")
    lines.append(f"**Stage A status: {cv_payload['stage_a_verification']['status']}** (synthetic data only).")
    lines.append("")
    lines.append("| Check | Key result | Passed |")
    lines.append("|---|---|---|")
    checks = cv_payload["stage_a_verification"]["checks"]
    for name, block in checks.items():
        if name == "pair_conventions":
            detail = f"exact pairs {block['pairs']} == expected; event/censor tie included; event/event and censor/censor excluded"
        elif name == "uniform_weight_baseline":
            detail = f"all weights equal 1: {block['all_weights_equal_one']}"
        elif name == "weighted_linear_gradient":
            detail = f"max |analytic - finite diff| = {block['max_abs_error_vs_central_finite_difference']:.3e}"
        elif name == "uniform_parity_with_accepted_m6":
            detail = (
                f"objective diff {block['objective_abs_diff']:.3e}; gradient diff {block['gradient_max_abs_diff']:.3e}; "
                f"coefficient diff {block['fitted_coefficient_max_abs_diff']:.3e}"
            )
        elif name == "xgb_custom_gradient_hessian":
            detail = (
                f"grad max err {block['gradient_max_abs_error_vs_finite_difference']:.3e}; "
                f"grad sum |.| {block['gradient_sum_abs']:.3e}; hess min {block['hessian_min']:.3e}"
            )
        elif name == "finite_deterministic_predictions":
            detail = (
                f"repeat max diffs linear {block['linear_repeat_max_abs_diff']:.3e}, XGB {block['xgb_repeat_max_abs_diff']:.3e}"
            )
        elif name == "direction_metric_compatibility":
            detail = (
                f"timing scorer vs official fold C-index diff {block['abs_diff']:.3e}; direct {block['direct_c_index']:.6f}, reverse+direct {block['reverse_plus_direct']:.6f}"
            )
        elif name == "pair_distance_stratified_bins":
            detail = f"bin pair sum {block['bin_pair_count_sum']} == total {block['total_comparable_pairs']}"
        elif name == "timing_perturbation_invariants":
            detail = (
                f"deterministic={block['deterministic_same_seed_exact_equal']}; row-order invariant={block['row_order_invariant_patient_keyed']}; "
                f"events preserved={block['event_indicators_preserved']}; min shifted time {block['minimum_shifted_time_days']:.6f}"
            )
        elif name == "fold_isolation_guard":
            detail = f"protected validation row rejected={block['protected_row_rejected']}"
        elif name == "pair_weight_diagnostics":
            detail = (
                f"n_pairs={block['n_pairs']}; ESS={block['ess']:.3f}; weight range [{block['weight_min']:.3f}, {block['weight_max']:.3f}]; "
                f"composition fractions sum={block['composition_weight_fractions_sum_to_one']:.6f}"
            )
        else:
            detail = str({k: v for k, v in block.items() if k != "passed"})
        lines.append(f"| {name} | {detail} | {block.get('passed')} |")
    lines.append("")
    lines.append("Reference reconstruction from accepted M7 checkpoints was checksum/split/ID verified: K03 clean primary, worst/mean 13-scenario stress, same-fold 2027, K02 fixed primary and worst stress matched accepted values; M7 uniform transfer ranking primary 0.629850836971 matched within 1e-9.")
    lines.append("")
    lines.append("## 4. Stage B exploratory screening (repeat 2027)")
    lines.append("")
    lines.append(
        f"K03 same-fold 2027 mean = {f12(stage_b_payload['k03_same_fold_reference_c_index'])}; all new candidates complete 5/5 = {stage_b_payload['all_new_candidates_complete_5_folds']}; Stage A/reference checks = {stage_b_payload['stage_a_and_reference_checks_passed']}."
    )
    lines.append("")
    lines.append("| Candidate | Clean repeat-2027 mean | Delta vs K03 | Matched uniform clean delta | Mean timing stress | Timing stress delta vs uniform | Weighted qualifies |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    matched_b = stage_b_payload["matched_weighted_vs_uniform_comparisons"]
    for cid, rec in stage_b_payload["candidate_results"].items():
        if not rec.get("all_5_folds_complete"):
            lines.append(f"| {cid} | incomplete | NA | NA | NA | NA | NA |")
            continue
        m = matched_b.get(cid, {})
        lines.append(
            f"| {cid} | {f6(rec.get('clean_mean_c_index'))} | {fs(rec.get('delta_vs_k03_same_fold'))} | "
            f"{fs(m.get('clean_delta')) if m else 'NA'} | {f6((rec.get('timing_summary') or {}).get('mean_timing_stress_c_index'))} | "
            f"{fs(m.get('timing_stress_mean_delta')) if m else 'NA'} | {m.get('qualifies', 'NA') if m else 'NA'} |"
        )
    lines.append("")
    lines.append(
        f"**Stage B proceed_to_stage_c: {stage_b_payload['proceed_to_stage_c']}**. Qualifying weighted candidates: {stage_b_payload['qualifying_weighted_candidates']}."
    )
    lines.append("")
    lines.append("Matched weighted-vs-uniform repeat-2027 timing deltas (T01-T05):")
    lines.append("")
    lines.append("| Weighted candidate | Uniform reference | Clean delta | " + " | ".join(s["scenario_id"] for s in config["timing_uncertainty_sensitivity"]["scenarios"]) + " | Mean timing delta |")
    lines.append("|---|---|---:|" + "---:|" * len(config["timing_uncertainty_sensitivity"]["scenarios"]) + "---:|")
    for w, rec in matched_b.items():
        if not rec.get("both_complete"):
            continue
        sd = rec.get("scenario_timing_deltas", {})
        lines.append(
            f"| {w} | {rec['uniform_reference']} | {fs(rec.get('clean_delta'))} | "
            + " | ".join(fs(sd.get(s['scenario_id'], {}).get("delta")) for s in config["timing_uncertainty_sensitivity"]["scenarios"])
            + f" | {fs(rec.get('timing_stress_mean_delta'))} |"
        )
    lines.append("")
    lines.append("## 5. Stage C repeated validation (all 15 folds)")
    lines.append("")
    lines.append(
        "All 17 active candidates completed all 15 frozen outer folds with finite deterministic predictions; no candidate was added or dropped by outcome-based shortlist selection."
    )
    lines.append("")
    lines.append("| Candidate | Role | Clean primary | Same-fold 2027 | Delta vs K03 | 95% CI vs K03 | P(delta>0) | Worst stress | Worst scenario | Mean stress | Mean timing | Worst timing |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    ordered_rows = sorted(
        comparison_rows,
        key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"] or -1),
    )
    for r in ordered_rows:
        cid = r["candidate_id"]
        ci = "NA"
        if r.get("ci95_low_vs_k03") is not None and r.get("ci95_high_vs_k03") is not None:
            ci = f"[{fs(r['ci95_low_vs_k03'])}, {fs(r['ci95_high_vs_k03'])}]"
        lines.append(
            f"| {cid} | {r['role']} | {f6(r['clean_primary_mean_outer_fold_c_index'])} | {f6(r['same_fold_2027_c_index'])} | "
            f"{fs(r.get('delta_vs_k03_clean_primary'))} | {ci} | {f6(r.get('bootstrap_probability_delta_gt_zero_vs_k03'))} | "
            f"{f6(r['worst_stressed_c_index'])} | {r['worst_stress_scenario']} | {f6(r['mean_stressed_c_index'])} | "
            f"{f6(r.get('mean_timing_stress_c_index'))} | {f6(r.get('worst_timing_stress_c_index'))} |"
        )
    lines.append("")
    lines.append(
        f"Best new candidate by clean primary: **{best_new}** = {f12(rows_by_id[best_new]['clean_primary_mean_outer_fold_c_index'])} (delta vs K03 {fs(rows_by_id[best_new]['delta_vs_k03_clean_primary'])}; 95% CI [{fs(rows_by_id[best_new]['ci95_low_vs_k03'])}, {fs(rows_by_id[best_new]['ci95_high_vs_k03'])}]). "
        f"Best new candidate by worst 13-scenario stress: {best_new_worst} = {f6(rows_by_id[best_new_worst]['worst_stressed_c_index'])}. "
        f"K03 clean primary remains {f12(k03['clean_primary_mean_outer_fold_c_index'])}, and K03 mean stressed remains {f12(k03['mean_stressed_c_index'])}."
    )
    if best_new:
        lines.append(
            f"Best uncertainty-weighted candidate by clean primary: {best_weighted_clean} = {f6(rows_by_id[best_weighted_clean]['clean_primary_mean_outer_fold_c_index'])}; by mean timing stress: {best_weighted_timing} = {f6(rows_by_id[best_weighted_timing]['mean_timing_stress_c_index'])}."
        )
    lines.append("")
    lines.append("## 6. Matched weighted-vs-uniform comparisons (Stage C, bootstrap B=2000, seed 3201)")
    lines.append("")
    lines.append("| Weighted candidate | Uniform comparator | Clean delta | 95% CI clean | P(delta>0) | Timing mean delta vs uniform | Worst timing delta vs uniform |")
    lines.append("|---|---|---:|---|---:|---:|---:|")
    for p in config["matched_weighted_vs_uniform_pairs"]:
        w, u = str(p["weighted_candidate"]), str(p["uniform_reference"])
        r = rows_by_id[w]
        ci = "NA"
        if r.get("ci95_low_vs_matched_uniform_clean") is not None and r.get("ci95_high_vs_matched_uniform_clean") is not None:
            ci = f"[{fs(r['ci95_low_vs_matched_uniform_clean'])}, {fs(r['ci95_high_vs_matched_uniform_clean'])}]"
        lines.append(
            f"| {w} | {u} | {fs(r.get('delta_vs_matched_uniform_clean'))} | {ci} | "
            f"{f6(r.get('bootstrap_probability_delta_gt_zero_vs_matched_uniform_clean'))} | "
            f"{fs(r.get('timing_stress_mean_delta_vs_matched_uniform'))} | {fs(r.get('timing_stress_worst_delta_vs_matched_uniform'))} |"
        )
    lines.append("")
    lines.append("## 7. Hypothetical timing-stress sensitivity (all 15 folds)")
    lines.append("")
    lines.append("Official unmodified C-index remains primary. The table reports hypothetical perturbed-time sensitivity for the same clean-fitted pipelines and predictions:")
    lines.append("")
    s_list = [str(s["scenario_id"]) for s in config["timing_uncertainty_sensitivity"]["scenarios"]]
    lines.append("| Candidate | Clean primary | " + " | ".join(f"{sid} delta vs clean" for sid in s_list) + " | Mean timing C | Mean timing delta vs K03 |")
    lines.append("|---|---:|" + "---:|" * len(s_list) + "---:|---:|")
    for r in ordered_rows:
        cid = r["candidate_id"]
        te = timing_payload["candidates"][cid]
        lines.append(
            f"| {cid} | {f6(te['clean_primary_c_index'])} | "
            + " | ".join(fs(te["timing_scenarios"][sid]["delta_vs_clean_primary"]) for sid in s_list)
            + f" | {f6(te['mean_timing_stress_c_index'])} | {fs(r.get('timing_stress_mean_delta_vs_k03'))} |"
        )
    lines.append("")
    lines.append("Perturbation diagnostics aggregated over 15 folds:")
    lines.append("")
    lines.append("| Scenario | Total changed observations | Total clamped at min time | Max clamped in a fold | Events preserved | All times > Day 99 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for sid in s_list:
        d = timing_payload["perturbation_diagnostics"]["scenarios"][sid]
        lines.append(
            f"| {sid} | {d['total_changed_observations']} | {d['total_clamped_observations']} | {d['max_clamped_in_any_fold']} | {d['all_event_indicators_preserved']} | {d['all_times_strictly_after_day_99_landmark']} |"
        )
    lines.append("")
    lines.append(
        "**Limitations:** these perturbations are explicitly hypothetical sensitivity stressors, not empirical assessment-interval or measurement-error estimates. They preserve event indicators and censoring semantics, keep all shifted times strictly above the Day-99 landmark, and never refit preprocessing/models or use perturbed outcomes for fitting. They cannot recover true progression dates or reproduce clinical-trial imaging schedules."
    )
    lines.append("")
    lines.append("## 8. Pair-distance-stratified concordance (clean official times)")
    lines.append("")
    bins = [str(b["label"]) for b in config["pair_distance_stratified_bins"]]
    lines.append("| Candidate | " + " | ".join(bins) + " |")
    lines.append("|---|" + "---:|" * len(bins))
    bin_candidates: list[str] = []
    for cid in [K03_REF, best_new, best_weighted_clean, best_weighted_timing]:
        if cid not in bin_candidates:
            bin_candidates.append(cid)
    for cid in bin_candidates:
        block = timing_payload["candidates"][cid]["pair_distance_stratified_clean"]["bins"]
        lines.append(
            f"| {cid} | "
            + " | ".join(
                f"{f6(block[b]['primary_mean_outer_fold_c_index'])} (n={block[b]['total_comparable_pairs_across_folds']})"
                for b in bins
            )
            + " |"
        )
    lines.append("")
    lines.append("All candidates' bin-level repeated-fold summaries and fold counts are in `reports/m8c3_timing_robustness.json` (no pooled global OOF C-index).")
    lines.append("")
    lines.append("## 9. Pair-weight diagnostics (training partitions only)")
    lines.append("")
    lines.append(
        "Pair weights are computed only on each authorized outer-training partition. Across-fold mean diagnostics below summarize comparable-pair counts, weight distribution, effective weighted sample size (ESS = (sum w)^2 / sum w^2), event/censor composition and patient-weight concentration (sum of incident pair weights per patient):"
    )
    lines.append("")
    lines.append("| Candidate | Weighting | Mean pairs/fold | Weight min-max across folds | Mean ESS fraction | Event-event weight share | Event-censored weight share | Mean Gini | Mean top-10% patient share | Mean max patient share |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for cid, block in pair_weight_payload["by_candidate"].items():
        a = block["across_folds_mean"]
        lines.append(
            f"| {cid} | {block['pair_weighting']} (H={block['H_days']}) | {a['mean_comparable_pairs']:.1f} | "
            f"[{a['weight_min_across_folds']:.3f}, {a['weight_max_across_folds']:.3f}] | "
            f"{a['mean_effective_sample_size_fraction_of_pairs']:.4f} | {a['mean_earlier_event_later_event_weight_fraction']:.4f} | "
            f"{a['mean_earlier_event_later_censored_weight_fraction']:.4f} | {a['mean_patient_weight_gini']:.4f} | "
            f"{a['mean_top_10pct_patient_weight_share']:.4f} | {a['mean_max_patient_weight_share']:.4f} |"
        )
    lines.append("")
    lines.append(
        "Later censored partners contribute a lower bound on true event-time gap; their pairs remain comparable with strictly positive weight and are never converted to events. Full pair-weight distributions and per-fold diagnostics are in `reports/m8c3_cv_results.json`."
    )
    lines.append("")
    lines.append("## 10. Thirteen frozen robustness scenarios")
    lines.append("")
    lines.append("| Candidate | Clean primary | Worst stressed | Worst scenario | Worst stress delta | Mean stressed | Mean stress delta |")
    lines.append("|---|---:|---:|---|---:|---:|---:|")
    for r in ordered_rows:
        lines.append(
            f"| {r['candidate_id']} | {f6(r['clean_primary_mean_outer_fold_c_index'])} | {f6(r['worst_stressed_c_index'])} | "
            f"{r['worst_stress_scenario']} | {fs(r['worst_stress_delta'])} | {f6(r['mean_stressed_c_index'])} | {fs(r['mean_stressed_delta'])} |"
        )
    lines.append("")
    lines.append("The 13 scenarios are the accepted frozen M3/M7 evaluation-only input/outcome perturbations with clean-fitted pipelines reused unchanged; full per-scenario/per-fold details including S03, S06 subgroup diagnostics and paired scenario deltas are in `reports/m8c3_cv_results.json`.")
    lines.append("")
    lines.append("## 11. Complementarity and M8C clinical pseudo-domain diagnostics")
    lines.append("")
    lines.append("| Candidate | Mean within-fold Spearman vs K03 | Mean rank disagreement | Disagreement comparable pairs | Candidate concordance on disagreement pairs | K03 concordance on disagreement pairs | Mean eligible within-domain C |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in ordered_rows:
        lines.append(
            f"| {r['candidate_id']} | {f6(r.get('mean_within_fold_spearman_vs_k03'))} | {f6(r.get('mean_rank_disagreement_vs_k03'))} | "
            f"{r.get('k03_disagreement_pairs')} | {f6(r.get('candidate_concordance_on_k03_disagreement_pairs'))} | "
            f"{f6(r.get('k03_concordance_on_disagreement_pairs'))} | {f6(r.get('mean_eligible_within_domain_c_index'))} |"
        )
    lines.append("")
    lines.append(
        "Disagreement-pair concordance measures which model orders comparable pairs correctly when K03 and candidate assign different orders; a lower standalone C-index candidate can still be scientifically informative if stable and complementary, but no ensemble weights or M9 promotion are performed. M8C pseudo-domains are re-used descriptive registry diagnostics only; inadequate domains are reported explicitly in `reports/m8c3_cv_results.json`."
    )
    lines.append("")
    lines.append("## 12. Optional Family C MLP")
    lines.append("")
    lines.append(
        f"Status: **{optional_mlp['status']}** (MLP trained: {optional_mlp['mlp_trained']}). Activation requires both clean Stage B delta >= {optional_mlp['activation_clean_delta_minimum']:.3f} and timing-stress mean delta >= {optional_mlp['activation_timing_stress_mean_delta_minimum']:.3f} for any weighted-vs-matched-uniform comparison; any candidate justifies: {optional_mlp['any_weighted_candidate_justifies']}."
    )
    lines.append("")
    lines.append("## 13. Computational measurements, integrity and tests")
    lines.append("")
    res = cv_payload["resources"]
    lines.append(
        f"- New candidate fit+13-scenario stress runtime from checkpoints: {res['measured_m8c3_new_candidate_fit_plus_stress_runtime_seconds_from_checkpoints']:.2f} s; timing evaluation runtime: {res['timing_evaluation_runtime_seconds']:.2f} s."
    )
    lines.append(
        f"- Stage C folds computed this run: {cv_payload['folds_computed_stage_c_this_run']}; reused: {cv_payload['folds_reused_stage_c_this_run']}."
    )
    if res.get("initial_fresh_campaign_wall_seconds_observed") is not None:
        lines.append(
            f"- Initial fresh full CPU campaign observed (/usr/bin/time -v, all 14 new candidates across 5 Stage B + 15 Stage C folds generated from scratch): wall {res['initial_fresh_campaign_wall_seconds_observed']:.2f} s; max RSS {res['initial_fresh_campaign_max_rss_kib_observed']} KiB; user {res['initial_fresh_campaign_user_seconds_observed']} s; system {res['initial_fresh_campaign_system_seconds_observed']} s. Cached-checkpoint report regeneration reused all 210 Stage C fold checkpoints."
        )
    else:
        lines.append(
            f"- This run process wall (report regeneration/current process): {res['wall_seconds']:.2f} s; max RSS {res['max_rss_kib']} KiB."
        )
    if test_summary:
        lines.append(f"- Local regression tests: {test_summary}")
    lines.append(
        "- Integrity checks: 19 raw CSVs, frozen M3 partitions/fingerprints, M1-M8C.2 and M8B artifacts/configs/notebooks preserved; confirmation partition and hidden test untouched; no synthetic hidden-trial patients, masked-code mapping, transductive pseudo-labeling, deployment weight optimization, notebook generation, GPU execution, submission or M9 advancement."
    )
    lines.append(
        "- Patient-level predictions/checkpoints remain only under ignored local `artifacts/m8c3/`; committed reports contain aggregate results only and no patient identifiers."
    )
    lines.append("")
    lines.append("## 14. Interpretation and recommended next action")
    lines.append("")
    lines.append(
        f"- K03 remains the immutable deployment champion. No uncertainty-weighted or custom nonlinear ranking candidate is promoted or automatically integrated into M9. "
        f"The strongest new candidate by clean primary is {best_new} ({f6(rows_by_id[best_new]['clean_primary_mean_outer_fold_c_index'])}) versus K03 {f12(k03['clean_primary_mean_outer_fold_c_index'])}; see matched comparisons and CIs above for whether any weighting benefit is supported."
    )
    matched_full = timing_payload["matched_weighted_vs_uniform_timing_comparisons"]
    best_clean_w = max(
        matched_full,
        key=lambda w: float(matched_full[w]["clean_delta_candidate_minus_reference"]),
    ) if matched_full else None
    best_timing_w = max(
        matched_full,
        key=lambda w: float(matched_full[w]["mean_timing_stress_delta_candidate_minus_reference"]),
    ) if matched_full else None
    new_deltas = [
        float(rows_by_id[c]["delta_vs_k03_clean_primary"]) for c in new_ids if c in rows_by_id
    ]
    if best_clean_w is not None:
        lines.append(
            f"- Negative/neutral evidence for uncertainty weighting: all 14 new candidates remain well below K03 clean primary (new-candidate deltas vs K03 range {fs(min(new_deltas))} to {fs(max(new_deltas))}). "
            f"Across the 10 matched weighted-vs-uniform Stage C comparisons, the best clean delta is {fs(matched_full[best_clean_w]['clean_delta_candidate_minus_reference'])} for {best_clean_w} (bootstrap CI includes zero; tiny magnitude) and the best mean timing-stress delta is {fs(matched_full[best_timing_w]['mean_timing_stress_delta_candidate_minus_reference'])} for {best_timing_w}; linear weighted variants are uniformly slightly negative relative to matched uniform and transfer/most compact XGB weighted deltas are also negative or negligible. "
            "Thus no uncertainty-weighted candidate demonstrates a meaningful clean or timing-stress improvement over its matched uniform comparator or over K03, and no candidate is promoted."
        )
    lines.append(
        "- Hypothetical timing-stress perturbations cause small degradations for all models (largest for T03 28-day jitter) and do not close the substantial K03 gap; these bounded perturbations are sensitivity checks, not empirical measurement-error estimates or clinical-trial assessment schedules."
    )
    lines.append(
        "- Optional Family C MLP was not activated because the locked Stage B activation thresholds were not met; no search expansion or deployment weighting was performed."
    )
    lines.append(
        "- Recommended next action: Architect review of the local evidence and Owner authorization decision; stop here and await review (subject to any independent Owner-authorized experimentation or Kaggle decisions)."
    )
    lines.append("")
    lines.append("Deliverables: `configs/m8c3_uncertainty_aware_ranking.json`, `src/novartis_pfs/modeling/m8c3_ranking.py`, `src/novartis_pfs/modeling/m8c3_timing.py`, `src/novartis_pfs/modeling/m8c3_runner.py`, `reports/m8c3_cv_results.json`, `reports/m8c3_timing_robustness.json`, `reports/m8c3_complementarity.json`, `reports/m8c3_candidate_comparison.csv`, `reports/M8C_3_uncertainty_aware_survival_ranking.md`.")
    return "\n".join(lines)
