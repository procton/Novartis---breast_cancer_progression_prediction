"""M8A staged foundation-model survival research runner.

Stages:
- A: provenance/config contract, dependency compatibility and bounded synthetic
  worker smoke tests (playback/row-order/reproducibility/resource measurements).
- B: fixed predeclared five-fold development screening (repeat 2027, folds 0-4)
  compared only against K03 on the exact same five folds.
- C: complete 15-fold frozen development validation for predeclared candidates,
  paired bootstrap vs K03, and within-fold complementarity.
- D: all 13 frozen robustness scenarios for shortlisted completed candidates.

The runner never accesses the confirmation partition, never commits patient-level
predictions or checkpoints, and never generates or executes a Kaggle notebook.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.deployment.k03_pipeline import (
    development_membership_sha256,
    load_k03_config,
    sha256_file,
)
from novartis_pfs.features.m5_factory import (
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.m8a.config import load_m8a_config
from novartis_pfs.m8a.featurization import (
    TrainingNumericStandardizer,
    TrainingPCA,
)
from novartis_pfs.m8a.pseudo import (
    HorizonSupportPolicy,
    build_training_pseudo_targets,
    pseudo_summary,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m5_runner import (
    _feature_source_tables,
    _scenario_affected_tables,
)
from novartis_pfs.modeling.m7_augmentation import (
    apply_ecog_policy,
    empty_supplementary_tables,
    thin_m5_sources,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.perturbations import load_zero_support_columns
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import FoldPartition, split_feature_dataset
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

M8A_RUNNER_VERSION = "m8a-foundation-runner-v1"
M8A_WORKER_PROTOCOL = "m8a-worker-v1"
M8A_REPORT_DATE = "2026-12-23"
K03_REFERENCE_LABEL = "K03_ENS_K02_XGBCOX_RANK"
K03_COMPONENT_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}


class M8AResearchError(RuntimeError):
    """M8A contract, leakage, worker or evidence failure."""


@dataclass
class M8AContext:
    repo_root: Path
    data_root: Path
    config: dict[str, Any]
    config_sha: str
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_sources: Any
    scenario_specs: dict[str, dict[str, Any]]
    zero_support_columns: list[str]
    local_root: Path
    artifacts_root: Path
    fingerprint: str
    base_datasets: dict[str, Any] = field(default_factory=dict)
    scenario_definitions: dict[str, Any] = field(default_factory=dict)


@dataclass
class FoldBase:
    base_name: str
    dataset: Any
    kinds: dict[str, str]
    outer_train: FoldPartition
    outer_val: FoldPartition
    guarded: GuardedM5Preprocessor
    X_train_encoded: pd.DataFrame
    X_val_encoded: pd.DataFrame
    prep_config: M5PreprocessingConfig


@dataclass
class FoldRepresentation:
    representation: str
    base_name: str
    base: FoldBase
    X_train: np.ndarray
    X_val: np.ndarray
    metadata: dict[str, Any]
    standardizer: TrainingNumericStandardizer | None = None
    pca: TrainingPCA | None = None


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).astype("<f8").tobytes()).hexdigest()


def _matrix_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).astype("<f8").tobytes()).hexdigest()


def _resolve_path(root: Path, path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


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


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "lifelines", "pytest"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    return versions


def prepare_context(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m8a_foundation_models.json",
    artifacts_root: str | Path | None = None,
) -> M8AContext:
    repo_root = Path(__file__).resolve().parents[3]
    config, config_sha = load_m8a_config(_resolve_path(repo_root, config_path))
    k03_cfg_path = repo_root / "configs" / "k03_calibration.json"
    if sha256_file(k03_cfg_path) != config["k03_reference"]["config_sha256"]:
        raise M8AResearchError("Accepted K03 configuration file SHA-256 differs from M8A locked reference")
    m3_cfg = config["validation"]
    contract, bundle = verify_frozen_m3_framework(
        data_root, _resolve_path(repo_root, m3_cfg["m3_config_path"]), _resolve_path(repo_root, m3_cfg["m3_manifest_path"])
    )
    if contract.m3_manifest_sha256 != m3_cfg["m3_manifest_sha256"]:
        raise M8AResearchError("Frozen M3 manifest SHA-256 mismatch")
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M8AResearchError("Frozen development/confirmation sizes or disjointness mismatch")
    if development_membership_sha256(dev_ids) != m3_cfg["development_membership_sha256"]:
        raise M8AResearchError("Development membership fingerprint mismatch")
    if bundle.confirmation.fingerprint != m3_cfg["confirmation_partition_sha256"]:
        raise M8AResearchError("Confirmation partition fingerprint mismatch")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if list(str(v) for v in dev_sources.alignment.patient_ids) != dev_ids:
        raise M8AResearchError("Development source alignment mismatch")
    protocol = json.loads((repo_root / "reports" / "m3_robustness_protocol.json").read_text(encoding="utf-8"))
    scenario_specs: dict[str, Any] = {**_build_scenario_specs(protocol), **ECOG_SCENARIO_SPECS}
    scenario_specs["S03_input_ablation"] = {"kind": "s03_input_ablation"}
    if set(scenario_specs) != set(config["stages"]["stage_d"]["scenarios"]) or len(scenario_specs) != 13:
        raise M8AResearchError("M8A robustness scenario specs differ from locked 13 scenarios")
    definitions_sha = hashlib.sha256(_canonical_json({"scenario_specs": scenario_specs}).encode()).hexdigest()
    zero_support_columns = load_zero_support_columns(repo_root / "reports" / "m2_feature_audit.csv")
    if len(zero_support_columns) != 60:
        raise M8AResearchError("M8A S04 requires the frozen 60 zero-support columns")
    local_root = _resolve_path(repo_root, config["local_environment"]["default_local_root"])
    if artifacts_root is None:
        artifacts_root = _resolve_path(repo_root, config["local_environment"]["scratch_dir"])
    else:
        artifacts_root = _resolve_path(repo_root, artifacts_root)
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_configuration_sha256": contract.configuration_file_sha256,
        "scenario_specs_sha256": definitions_sha,
        "runner_version": M8A_RUNNER_VERSION,
        "main_library_versions": _library_versions(),
    }
    fingerprint = hashlib.sha256(_canonical_json(fingerprint_payload).encode()).hexdigest()
    artifacts_root = Path(artifacts_root) / fingerprint[:16]
    artifacts_root.mkdir(parents=True, exist_ok=True)
    ctx = M8AContext(
        repo_root=repo_root,
        data_root=_resolve_path(repo_root, data_root),
        config=config,
        config_sha=config_sha,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_sources=dev_sources,
        scenario_specs=scenario_specs,
        zero_support_columns=zero_support_columns,
        local_root=local_root,
        artifacts_root=artifacts_root,
        fingerprint=fingerprint,
        scenario_definitions=protocol,
    )
    # Build the two accepted M5 base raw datasets once over the development partition.
    specs_all = m5_feature_specs()
    for base_name, rep_name in (("compact", "compact_encoded"), ("transfer", "transfer_encoded")):
        rep = config["feature_representations"][rep_name]
        if base_name == "compact":
            dataset = build_m5_feature_dataset(
                dev_sources,
                blocks=list(rep["blocks"]),
                acquisition_restricted=True,
            )
        else:
            dataset = build_m5_feature_dataset(
                dev_sources,
                feature_space=rep["feature_space"],
                acquisition_restricted=True,
            )
        if list(dataset.X.columns) != [c for c in dataset.X.columns]:
            raise M8AResearchError("Base feature dataset columns malformed")
        if len(dataset.X.columns) != int(rep["raw_feature_count"]):
            raise M8AResearchError(
                f"{base_name}: raw feature count {len(dataset.X.columns)} != locked {rep['raw_feature_count']}"
            )
        if list(str(v) for v in dataset.alignment.patient_ids) != dev_ids:
            raise M8AResearchError(f"{base_name}: base dataset alignment differs from development order")
        kinds = {}
        for col in dataset.X.columns:
            if col not in specs_all:
                raise M8AResearchError(f"{base_name}: unknown raw feature metadata {col}")
            kinds[str(col)] = specs_all[str(col)].raw_kind
        ctx.base_datasets[base_name] = {
            "dataset": dataset,
            "kinds": kinds,
            "rep_name": rep_name,
        }
    return ctx


def _candidate_by_id(ctx: M8AContext, candidate_id: str) -> dict[str, Any]:
    for cand in ctx.config["candidates"]:
        if cand["candidate_id"] == candidate_id:
            return cand
    raise M8AResearchError(f"Unknown M8A candidate: {candidate_id}")


def _fold_and_meta(ctx: M8AContext, repeat_seed: int, outer_fold: int):
    repeat = next((r for r in ctx.bundle.repeats if int(r.repeat_seed) == int(repeat_seed)), None)
    if repeat is None:
        raise M8AResearchError(f"M8A frozen repeat seed not found: {repeat_seed}")
    fold = next((f for f in repeat.folds if int(f.outer_fold) == int(outer_fold)), None)
    if fold is None:
        raise M8AResearchError(f"M8A frozen fold not found: {repeat_seed}:{outer_fold}")
    expected = ctx.contract.expected_folds[(int(repeat_seed), int(outer_fold))]
    train_ids = sorted(str(v) for v in fold.training_ids)
    val_ids = sorted(str(v) for v in fold.validation_ids)
    return repeat, fold, train_ids, val_ids, expected


def _build_fold_base(ctx: M8AContext, base_name: str, repeat_seed: int, outer_fold: int, cache: dict) -> FoldBase:
    cache_key = (base_name, int(repeat_seed), int(outer_fold))
    if cache_key in cache:
        return cache[cache_key]
    repeat, fold, train_ids, val_ids, expected = _fold_and_meta(ctx, repeat_seed, outer_fold)
    base_info = ctx.base_datasets[base_name]
    dataset = base_info["dataset"]
    outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
    if list(str(v) for v in outer_train.alignment.patient_ids) != train_ids:
        raise M8AResearchError(f"{base_name}: outer training order mismatch {repeat_seed}:{outer_fold}")
    if list(str(v) for v in outer_val.alignment.patient_ids) != val_ids:
        raise M8AResearchError(f"{base_name}: outer validation order mismatch {repeat_seed}:{outer_fold}")
    prompt = f"m8a:{base_name}:{repeat_seed}:{outer_fold}"
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(val_ids) | set(ctx.confirm_ids)),
        stage=prompt,
    )
    prep_cfg = _make_preprocessing_config(ctx.config)
    pre = M5ClinicalPreprocessor(
        base_info["kinds"],
        list(dataset.X.columns),
        config=prep_cfg,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(outer_train)
    X_train = guarded.transform(outer_train.X).reset_index(drop=True)
    X_val = guarded.transform(outer_val.X).reset_index(drop=True)
    if not (np.issubdtype(X_train.to_numpy().dtype, np.number) and np.issubdtype(X_val.to_numpy().dtype, np.number)):
        raise M8AResearchError(f"{base_name}: encoded features are not numeric")
    if not bool(np.isfinite(X_train.to_numpy(dtype=float)).all() and np.isfinite(X_val.to_numpy(dtype=float)).all()):
        raise M8AResearchError(f"{base_name}: encoded features contain non-finite values")
    base = FoldBase(
        base_name=base_name,
        dataset=dataset,
        kinds=base_info["kinds"],
        outer_train=outer_train,
        outer_val=outer_val,
        guarded=guarded,
        X_train_encoded=X_train,
        X_val_encoded=X_val,
        prep_config=prep_cfg,
    )
    cache[cache_key] = base
    return base


def _get_fold_representation(
    ctx: M8AContext,
    candidate: Mapping[str, Any],
    repeat_seed: int,
    outer_fold: int,
    base_cache: dict,
    rep_cache: dict,
) -> FoldRepresentation:
    rep_name = str(candidate["feature_representation"])
    cache_key = (rep_name, int(repeat_seed), int(outer_fold))
    if cache_key in rep_cache:
        return rep_cache[cache_key]
    rep_cfg = ctx.config["feature_representations"][rep_name]
    kind = str(rep_cfg["kind"])
    if kind == "m5_encoded":
        base_name = "compact" if rep_name == "compact_encoded" else "transfer"
        base = _build_fold_base(ctx, base_name, repeat_seed, outer_fold, base_cache)
        Xtr = base.X_train_encoded.to_numpy(dtype=np.float32)
        Xva = base.X_val_encoded.to_numpy(dtype=np.float32)
        metadata = {
            "representation": rep_name,
            "kind": kind,
            "base_name": base_name,
            "raw_feature_count": int(base.outer_train.X.shape[1]),
            "encoded_feature_count": int(Xtr.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(map(str, base.X_train_encoded.columns)) + "\n").encode()
            ).hexdigest(),
            "preprocessing_fit_on_training_only": True,
            "acquisition_restricted": True,
        }
        result = FoldRepresentation(rep_name, base_name, base, Xtr, Xva, metadata)
    elif kind == "selected_raw_numeric_standardized":
        base_name = "compact"
        base = _build_fold_base(ctx, base_name, repeat_seed, outer_fold, base_cache)
        cols = list(rep_cfg["columns"])
        if len(cols) != 8:
            raise M8AResearchError("clin8_raw must select exactly 8 columns")
        missing = [c for c in cols if c not in base.outer_train.X.columns]
        if missing:
            raise M8AResearchError(f"clin8_raw raw columns missing: {missing}")
        standardizer = TrainingNumericStandardizer.fit(base.outer_train.X, cols)
        Xtr = standardizer.transform(base.outer_train.X)
        Xva = standardizer.transform(base.outer_val.X)
        metadata = {
            "representation": rep_name,
            "kind": kind,
            "base_name": base_name,
            "raw_feature_count": 8,
            "encoded_feature_count": int(Xtr.shape[1]),
            "columns": cols,
            "standardizer": standardizer.metadata(),
        }
        result = FoldRepresentation(rep_name, base_name, base, Xtr, Xva, metadata, standardizer=standardizer)
    elif kind == "training_pca":
        source_rep = str(rep_cfg["source"])
        source_cand = {
            "feature_representation": source_rep,
            "candidate_id": f"source_for_{rep_name}",
        }
        source = _get_fold_representation(ctx, source_cand, repeat_seed, outer_fold, base_cache, rep_cache)
        if source.X_train.ndim != 2 or source.X_train.shape[1] <= 8:
            raise M8AResearchError("PCA source representation must have more than 8 columns")
        pca = TrainingPCA.fit(source.X_train, int(rep_cfg["n_components"]))
        Xtr = pca.transform(source.X_train)
        Xva = pca.transform(source.X_val)
        metadata = {
            "representation": rep_name,
            "kind": kind,
            "source_representation": source_rep,
            "base_name": source.base_name,
            "raw_feature_count": int(source.base.outer_train.X.shape[1]),
            "source_encoded_feature_count": int(source.X_train.shape[1]),
            "encoded_feature_count": int(Xtr.shape[1]),
            "pca": pca.metadata(),
        }
        result = FoldRepresentation(rep_name, source.base_name, source.base, Xtr, Xva, metadata, pca=pca)
    else:
        raise M8AResearchError(f"Unsupported representation kind: {kind}")
    for matrix in (result.X_train, result.X_val):
        if not bool(np.isfinite(matrix).all()):
            raise M8AResearchError(f"{rep_name}: non-finite feature matrix")
    rep_cache[cache_key] = result
    return result


def _worker_env(ctx: M8AContext) -> dict[str, str]:
    env = os.environ.copy()
    threads = str(int(ctx.config["local_environment"].get("torch_num_threads_local", 4)))
    env.update(
        {
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "PYTHONHASHSEED": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


def _run_worker_batch(
    ctx: M8AContext,
    jobs: Sequence[Mapping[str, Any]],
    *,
    tag: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    python = _resolve_path(ctx.repo_root, ctx.config["local_environment"]["isolated_venv_python"])
    worker = _resolve_path(ctx.repo_root, ctx.config["local_environment"]["worker_script"])
    if not python.is_file():
        raise M8AResearchError(f"Isolated M8A Python not found: {python}")
    if not worker.is_file():
        raise M8AResearchError(f"M8A worker script not found: {worker}")
    workdir = ctx.artifacts_root / "worker" / f"{tag}_{uuid.uuid4().hex[:10]}"
    workdir.mkdir(parents=True, exist_ok=True)
    input_npz = workdir / "input.npz"
    output_npz = workdir / "output.npz"
    request_json = workdir / "request.json"
    metadata_json = workdir / "metadata.json"
    arrays: dict[str, np.ndarray] = {}
    request_jobs: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        prefix = f"job_{idx}"
        job_arrays = job["arrays"]
        for key, arr in job_arrays.items():
            arrays[f"{prefix}__{key}"] = np.asarray(arr)
        request_job = {k: v for k, v in job.items() if k != "arrays"}
        request_job["array_prefix"] = prefix
        request_jobs.append(request_job)
    np.savez_compressed(input_npz, **arrays)
    request = {
        "worker_protocol": M8A_WORKER_PROTOCOL,
        "input_npz": str(input_npz),
        "output_npz": str(output_npz),
        "metadata_json": str(metadata_json),
        "jobs": request_jobs,
    }
    request_json.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = _worker_env(ctx)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(python), str(worker), str(request_json)],
        cwd=str(ctx.repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_kb = 0
    stop = threading.Event()

    def _sample_rss() -> None:
        nonlocal peak_kb
        status_path = Path(f"/proc/{proc.pid}/status")
        while not stop.is_set() and proc.poll() is None:
            try:
                text = status_path.read_text(encoding="utf-8")
                for line in text.splitlines():
                    if line.startswith("VmRSS:"):
                        kb = int(line.split()[1])
                        peak_kb = max(peak_kb, kb)
                        break
            except FileNotFoundError:
                break
            except Exception:
                pass
            time.sleep(0.02)

    sampler = threading.Thread(target=_sample_rss, daemon=True)
    sampler.start()
    try:
        stdout, stderr = proc.communicate(timeout=int(ctx.config["local_environment"].get("worker_timeout_seconds", 1200)))
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        stop.set()
        raise M8AResearchError(f"M8A worker timed out for {tag}: {stderr[-1000:]}")
    finally:
        stop.set()
        sampler.join(timeout=1.0)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        shutil.rmtree(workdir, ignore_errors=True)
        raise M8AResearchError(
            f"M8A worker failed ({tag}) rc={proc.returncode}: {(stderr or stdout)[-2000:]}"
        )
    if not output_npz.is_file() or not metadata_json.is_file():
        raise M8AResearchError(f"M8A worker did not produce output/metadata for {tag}")
    outputs_npz = np.load(output_npz, allow_pickle=False)
    outputs = {key: outputs_npz[key].copy() for key in outputs_npz.files}
    outputs_npz.close()
    metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
    resources = {
        "wall_seconds": float(wall),
        "peak_rss_kb": int(peak_kb),
        "python": str(python),
        "stdout_tail": stdout[-500:],
        "stderr_tail": stderr[-500:],
    }
    shutil.rmtree(workdir, ignore_errors=True)
    return outputs, metadata, resources


def _check_checkpoint(ctx: M8AContext, candidate: Mapping[str, Any]) -> Path:
    kind = str(candidate["model_kind"])
    if kind not in {"survivalpfn", "survpfn", "tabicl"}:
        return Path("")
    mc = candidate["model_config"]
    filename = str(mc["checkpoint_filename"])
    expected = str(mc["checkpoint_sha256"])
    path = ctx.repo_root / str(ctx.config["local_environment"]["checkpoints_dir"]) / filename
    if not path.is_file():
        raise M8AResearchError(f"M8A checkpoint missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise M8AResearchError(f"M8A checkpoint SHA-256 mismatch for {filename}: {actual} != {expected}")
    return path


def _build_worker_job(
    ctx: M8AContext,
    candidate: Mapping[str, Any],
    rep: FoldRepresentation,
    cases: Mapping[str, np.ndarray],
    *,
    job_id: str,
    pseudo_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kind = str(candidate["model_kind"])
    mc = dict(candidate["model_config"])
    tau = np.asarray(rep.base.outer_train.targets.time, dtype=np.float64) - 99.0
    event = np.asarray(rep.base.outer_train.targets.event, dtype=np.int8)
    if len(tau) != rep.X_train.shape[0] or len(event) != rep.X_train.shape[0]:
        raise M8AResearchError("Training target/feature length mismatch")
    if not bool(np.isfinite(tau).all()) or bool(np.any(tau <= 0)):
        raise M8AResearchError("Landmark-relative training times tau=PROGRESSDAY-99 must be finite > 0")
    arrays: dict[str, np.ndarray] = {
        "X_train": np.asarray(rep.X_train, dtype=np.float32),
        "time_train": tau.astype(np.float32),
        "event_train": event.astype(np.float32),
    }
    for case_id, mat in cases.items():
        if str(case_id).startswith("__"):
            raise M8AResearchError("Invalid worker case id")
        arrays[f"X_case_{case_id}"] = np.asarray(mat, dtype=np.float32)
    if kind == "tabicl":
        horizon = float(candidate["pseudo_horizon_days"])
        policy = HorizonSupportPolicy.from_mapping(ctx.config["pseudo_observation_adaptation"]["support_policy"])
        target_info = build_training_pseudo_targets(tau, event, horizon, policy)
        arrays["target_train"] = target_info["pseudo"].astype(np.float32)
        pseudo_meta_extra = {
            "pseudo_horizon_days": horizon,
            "support": target_info["support"],
            "pseudo_summary": target_info["pseudo_summary"],
        }
    else:
        pseudo_meta_extra = {}
    job: dict[str, Any] = {
        "job_id": job_id,
        "model_kind": kind,
        "model_config": mc,
        "cases": list(cases.keys()),
        "case_ids": list(cases.keys()),
        "risk_conversions": list(candidate["risk_conversions"]),
        "arrays": arrays,
    }
    if kind in {"survivalpfn", "survpfn", "tabicl"}:
        job["checkpoint_path"] = str(_check_checkpoint(ctx, candidate))
    if kind == "survpfn":
        valid = True
        if valid:
            job["survpfn_src"] = str(
                ctx.local_root / "upstream" / "survpfn" / "src" / "SurvPFN"
            )
    if pseudo_meta is not None:
        pseudo_meta.update(pseudo_meta_extra)
    return job


def _extract_case_predictions(
    outputs: Mapping[str, np.ndarray],
    job_id: str,
    case_id: str,
    candidate: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    kind = str(candidate["model_kind"])
    convs: dict[str, np.ndarray] = {}
    if kind in {"survivalpfn", "survpfn"}:
        convs = {conv: outputs[f"{job_id}__{case_id}__{conv}"] for conv in candidate["risk_conversions"]}
    elif kind == "tabicl":
        convs = {"neg_predicted_pseudo_rmst": outputs[f"{job_id}__{case_id}__neg_predicted_pseudo_rmst"]}
    elif kind == "neural_cox":
        convs = {"neural_cox_linear_log_risk": outputs[f"{job_id}__{case_id}__neural_cox_linear_log_risk"]}
    elif kind == "discrete_time_nn":
        convs = {"neg_predicted_rmst_1095": outputs[f"{job_id}__{case_id}__neg_predicted_rmst_1095"]}
    else:
        raise M8AResearchError(f"Unsupported candidate kind: {kind}")
    for key, val in convs.items():
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if not bool(np.isfinite(arr).all()):
            raise M8AResearchError(f"Non-finite prediction for {candidate['candidate_id']}:{key}")
        convs[key] = arr
    return convs


def _score_predictions(
    predictions: Sequence[float] | np.ndarray,
    val_partition: FoldPartition,
    expected_fold: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if len(pred) != int(len(val_partition.alignment.patient_ids)):
        raise M8AResearchError(f"{context}: prediction length mismatch")
    if not bool(np.isfinite(pred).all()):
        raise M8AResearchError(f"{context}: non-finite prediction")
    score = fold_registry_concordance(
        np.asarray(val_partition.targets.time, dtype=float),
        pred,
        np.asarray(val_partition.targets.event, dtype=int),
    )
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected_fold[field_name]):
            raise M8AResearchError(
                f"{context}: fold {field_name} {actual} differs from frozen {expected_fold[field_name]}"
            )
    return {
        "c_index": float(score.c_index),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
    }


def _fold_artifact_paths(ctx: M8AContext, candidate_id: str, repeat_seed: int, outer_fold: int) -> tuple[Path, Path]:
    root = ctx.artifacts_root / "folds" / candidate_id
    stem = f"fold_{repeat_seed}_{outer_fold}"
    return root / f"{stem}.npz", root / f"{stem}.json"


def _load_fold_artifact(ctx: M8AContext, candidate_id: str, repeat_seed: int, outer_fold: int) -> dict[str, Any] | None:
    npz_path, meta_path = _fold_artifact_paths(ctx, candidate_id, repeat_seed, outer_fold)
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != "m8a-fold-artifact-v1":
        return None
    if (
        meta.get("config_sha256") != ctx.config_sha
        or meta.get("candidate_id") != candidate_id
        or int(meta.get("repeat_seed", -1)) != int(repeat_seed)
        or int(meta.get("outer_fold", -1)) != int(outer_fold)
    ):
        return None
    data = np.load(npz_path, allow_pickle=False)
    predictions = {key.removeprefix("pred_"): data[key].copy() for key in data.files if key.startswith("pred_")}
    data.close()
    return {"metadata": meta, "predictions": predictions, "npz_path": npz_path, "meta_path": meta_path}


def _save_fold_artifact(
    ctx: M8AContext,
    candidate_id: str,
    repeat_seed: int,
    outer_fold: int,
    *,
    predictions: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> None:
    npz_path, meta_path = _fold_artifact_paths(ctx, candidate_id, repeat_seed, outer_fold)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"pred_{key}": np.asarray(val, dtype=np.float64) for key, val in predictions.items()}
    tmp_npz = npz_path.with_name(npz_path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)
    _atomic_write_json(meta_path, metadata)


def ensure_fold_clean(
    ctx: M8AContext,
    candidate: Mapping[str, Any],
    repeat_seed: int,
    outer_fold: int,
    *,
    base_cache: dict,
    rep_cache: dict,
    refresh: bool = False,
    run_worker_fn=None,
) -> dict[str, Any]:
    cid = str(candidate["candidate_id"])
    if not refresh:
        existing = _load_fold_artifact(ctx, cid, repeat_seed, outer_fold)
        if existing is not None:
            return existing
    repeat, fold, train_ids, val_ids, expected_fold = _fold_and_meta(ctx, repeat_seed, outer_fold)
    rep = _get_fold_representation(ctx, candidate, repeat_seed, outer_fold, base_cache, rep_cache)
    if list(rep.base.outer_val.alignment.patient_ids) != val_ids:
        raise M8AResearchError("Validation order mismatch before prediction")
    pseudo_meta: dict[str, Any] = {}
    job = _build_worker_job(
        ctx,
        candidate,
        rep,
        {"clean": rep.X_val},
        job_id=cid,
        pseudo_meta=pseudo_meta,
    )
    runner = run_worker_fn or _run_worker_batch
    outputs, worker_meta, resources = runner(ctx, [job], tag=f"clean_{cid}_{repeat_seed}_{outer_fold}")
    convs = _extract_case_predictions(outputs, cid, "clean", candidate)
    fold_scores = {
        conv: _score_predictions(vec, rep.base.outer_val, expected_fold, f"{cid}:{conv}:{repeat_seed}:{outer_fold}")
        for conv, vec in convs.items()
    }
    metadata = {
        "schema_version": "m8a-fold-artifact-v1",
        "config_sha256": ctx.config_sha,
        "candidate_id": cid,
        "model_kind": candidate["model_kind"],
        "feature_representation": candidate["feature_representation"],
        "repeat_seed": int(repeat_seed),
        "repeat_index": int(repeat.repeat_index),
        "outer_fold": int(outer_fold),
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "validation_patient_count": int(len(val_ids)),
        "training_patient_count": int(len(train_ids)),
        "feature_metadata": dict(rep.metadata),
        "risk_conversions": list(candidate["risk_conversions"]),
        "primary_risk_conversion": str(candidate["primary_risk_conversion"]),
        "fold_scores": fold_scores,
        "worker_metadata": worker_meta,
        "worker_resources": resources,
        "pseudo_metadata": pseudo_meta,
        "prediction_fingerprints": {k: _array_sha256(v) for k, v in convs.items()},
        "prediction_vectors_finite": {k: bool(np.isfinite(v).all()) for k, v in convs.items()},
    }
    _save_fold_artifact(ctx, cid, repeat_seed, outer_fold, predictions=convs, metadata=metadata)
    return {"metadata": metadata, "predictions": convs}


# ---------------------------------------------------------------------------
# K03 accepted reference OOF reconstruction (local checkpoints, verified)


def load_k03_local_oof_reference(ctx: M8AContext) -> dict[tuple[int, int], dict[str, Any]]:
    m7_root = ctx.repo_root / ctx.config["k03_reference"]["local_m7_checkpoint_root"]
    if not m7_root.is_dir():
        raise M8AResearchError(f"Accepted M7 local checkpoint root missing: {m7_root}")
    fixed = json.loads((ctx.repo_root / ctx.config["k03_reference"]["fixed_cv_path"]).read_text(encoding="utf-8"))
    fold_scores = {
        (int(row["repeat_seed"]), int(row["outer_fold"])): float(row["c_index"])
        for row in fixed["reproduced_ensemble"]["fold_results"]
    }
    lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            ctx.dev_sources.alignment.patient_ids,
            ctx.dev_sources.targets.event,
            ctx.dev_sources.targets.time,
        )
    }
    ref: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat_seed in (2027, 2028, 2029):
        for outer_fold in (0, 1, 2, 3, 4):
            repeat, fold, train_ids, val_ids, expected = _fold_and_meta(ctx, repeat_seed, outer_fold)
            component_raw: dict[str, np.ndarray] = {}
            component_norm: dict[str, np.ndarray] = {}
            for comp_name, m7_id in K03_COMPONENT_IDS.items():
                path = m7_root / f"fold_{m7_id}_{repeat_seed}_{outer_fold}.json"
                if not path.is_file():
                    raise M8AResearchError(f"Accepted M7 component checkpoint missing: {path}")
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("candidate_id") != m7_id or int(payload.get("repeat_seed", -1)) != repeat_seed or int(payload.get("outer_fold", -1)) != outer_fold:
                    raise M8AResearchError(f"Accepted M7 checkpoint identity mismatch: {path.name}")
                if payload.get("split_fingerprint") != str(expected["fingerprint"]):
                    raise M8AResearchError(f"Accepted M7 checkpoint split fingerprint mismatch: {path.name}")
                pred_map = {str(item["USUBJID"]): float(item["prediction"]) for item in payload["clean_predictions"]}
                if sorted(pred_map) != val_ids:
                    raise M8AResearchError(f"Accepted M7 checkpoint validation IDs mismatch: {path.name}")
                raw = np.asarray([pred_map[pid] for pid in val_ids], dtype=float)
                normalizer = TrainingReferenceECDF.fit(payload["training_reference_scores"])
                norm = normalizer.transform(raw)
                component_raw[comp_name] = raw
                component_norm[comp_name] = norm
            ensemble = np.mean(
                np.vstack([component_norm[c] for c in K03_COMPONENT_IDS]), axis=0
            )
            score = fold_registry_concordance(
                np.asarray([lookup[pid][1] for pid in val_ids], dtype=float),
                ensemble,
                np.asarray([lookup[pid][0] for pid in val_ids], dtype=int),
            )
            expected_score = fold_scores[(repeat_seed, outer_fold)]
            if abs(float(score.c_index) - expected_score) > 1e-12:
                raise M8AResearchError(
                    f"Reconstructed K03 OOF differs from accepted evidence at {repeat_seed}:{outer_fold}"
                )
            ref[(repeat_seed, outer_fold)] = {
                "repeat_seed": repeat_seed,
                "outer_fold": outer_fold,
                "val_ids": val_ids,
                "ensemble_predictions": ensemble,
                "component_normalized_predictions": component_norm,
                "clean_c_index": float(score.c_index),
                "expected_fold": expected,
                "validation_partition": fold,
            }
    return ref


def _stage_output_root(ctx: M8AContext) -> Path:
    return ctx.artifacts_root


# ---------------------------------------------------------------------------
# Fold-local robustness perturbations (all 13 frozen M7/K03 scenarios)


def _align_design_frame(frame: pd.DataFrame, ids: Sequence[str], expected_columns: Sequence[str], context: str) -> pd.DataFrame:
    if list(frame.columns) != list(expected_columns):
        raise M8AResearchError(f"{context}: stressed raw feature columns differ from clean")
    present = list(map(str, frame.index))
    if set(present) != set(ids) or len(present) != len(ids):
        # Tensor/frame may have RangeIndex; alignment already enforced by dataset helper.
        raise M8AResearchError(f"{context}: stressed raw feature frame IDs mismatch or duplicate")
    mapping = {pid: i for i, pid in enumerate(present)}
    return frame.iloc[[mapping[pid] for pid in ids]].reset_index(drop=True)


def _stressed_val_raw_frame(
    ctx: M8AContext,
    base: FoldBase,
    val_sources: Any,
    val_ids: Sequence[str],
    clean_raw: pd.DataFrame,
    stress_sources: Any,
    context: str,
) -> pd.DataFrame:
    rep = ctx.config["feature_representations"][
        "compact_encoded" if base.base_name == "compact" else "transfer_encoded"
    ]
    dataset = build_m5_feature_dataset(
        stress_sources,
        blocks=list(rep["blocks"]) if base.base_name == "compact" else None,
        feature_space=None if base.base_name == "compact" else rep["feature_space"],
        acquisition_restricted=True,
    )
    ids = [str(v) for v in dataset.alignment.patient_ids]
    if set(ids) != set(val_ids) or len(ids) != len(val_ids):
        raise M8AResearchError(f"{context}: stressed validation patient set mismatch")
    mapping = {pid: i for i, pid in enumerate(ids)}
    raw = dataset.X.iloc[[mapping[pid] for pid in val_ids]].reset_index(drop=True)
    if list(raw.columns) != list(clean_raw.columns):
        raise M8AResearchError(f"{context}: stressed raw columns differ from clean")
    return raw


def _transform_raw_for_rep(rep: FoldRepresentation, raw: pd.DataFrame) -> np.ndarray:
    if rep.representation in {"compact_encoded", "transfer_encoded"}:
        encoded = rep.base.guarded.transform(raw).reset_index(drop=True)
        return encoded.to_numpy(dtype=np.float32)
    if rep.representation in {"pca8_compact", "pca8_transfer"}:
        encoded = rep.base.guarded.transform(raw).reset_index(drop=True)
        if rep.pca is None:
            raise M8AResearchError("PCA representation missing fitted PCA transform")
        return rep.pca.transform(encoded.to_numpy(dtype=float))
    if rep.representation == "clin8_raw":
        if rep.standardizer is None:
            raise M8AResearchError("clin8_raw representation missing fitted standardizer")
        return rep.standardizer.transform(raw)
    raise M8AResearchError(f"Unsupported representation for stress transform: {rep.representation}")


def build_stress_cases_for_fold(
    ctx: M8AContext,
    candidate: Mapping[str, Any],
    rep: FoldRepresentation,
    repeat_seed: int,
    outer_fold: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, Any]]:
    base = rep.base
    val_ids = [str(v) for v in base.outer_val.alignment.patient_ids]
    clean_raw = base.outer_val.X.reset_index(drop=True)
    clean_encoded = base.X_val_encoded.reset_index(drop=True)
    val_sources_all = subset_m5_feature_sources(ctx.dev_sources, val_ids)
    if set(str(v) for v in val_sources_all.alignment.patient_ids) != set(val_ids):
        raise M8AResearchError("Stressed validation source subset patient set mismatch")
    # Re-align val sources to val_ids order (subset_m5_feature_sources preserves dev sorted order).
    mapping = {str(pid): i for i, pid in enumerate(val_sources_all.alignment.patient_ids)}
    order = np.asarray([mapping[pid] for pid in val_ids], dtype=int)
    # M5FeatureSources is immutable-ish dataclass; subset preserves sorted dev order, which equals
    # sorted val_ids already for frozen folds, but verify explicitly to avoid misalignment.
    if list(str(v) for v in val_sources_all.alignment.patient_ids) != val_ids:
        raise M8AResearchError("Stressed validation source order differs from sorted validation IDs")
    used_tables = _feature_source_tables(base.dataset)
    blocks = list(base.dataset.manifest.get("blocks") or base.dataset.manifest.get("feature_blocks") or [])
    cases: dict[str, np.ndarray] = {"clean": np.asarray(rep.X_val, dtype=np.float32)}
    scenarios: dict[str, dict[str, Any]] = {}
    for sid in ctx.config["stages"]["stage_d"]["scenarios"]:
        spec = ctx.scenario_specs[sid]
        kind = str(spec["kind"])
        meta: dict[str, Any] = {
            "scenario_id": sid,
            "kind": kind,
            "uses_clean_predictions": False,
            "feature_matrix_identical_to_clean": False,
            "perturbation_applied": False,
            "invariant_required": False,
            "affected_source_tables_used_by_features": [],
            "extra": {},
        }
        if sid == "S03_input_ablation":
            if rep.representation == "clin8_raw":
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": True,
                        "extra": {
                            "input_ablation_target_column_count": 0,
                            "note": "clin8_raw selected numeric baseline/ECOG columns contain no M5 acquisition-sensitive/categorical-missing encoded columns",
                        },
                    }
                )
            else:
                pre_raw = base.guarded.raw
                target_cols = sorted(
                    set(pre_raw.acquisition_sensitive_encoded_columns)
                    | set(pre_raw.categorical_missing_level_encoded_columns)
                )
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
                    ablated = pre_raw.ablate_acquisition_inputs(clean_encoded).reset_index(drop=True)
                    if rep.representation in {"compact_encoded", "transfer_encoded"}:
                        arr = ablated.to_numpy(dtype=np.float32)
                    elif rep.representation in {"pca8_compact", "pca8_transfer"}:
                        if rep.pca is None:
                            raise M8AResearchError("PCA representation missing fitted PCA")
                        arr = rep.pca.transform(ablated.to_numpy(dtype=float))
                    else:
                        raise M8AResearchError("Unexpected representation in S03 handling")
                    identical = bool(np.array_equal(arr, rep.X_val))
                    meta.update(
                        {
                            "uses_clean_predictions": identical,
                            "feature_matrix_identical_to_clean": identical,
                            "perturbation_applied": not identical,
                            "invariant_required": False,
                            "extra": {
                                "input_ablation_target_column_count": len(target_cols),
                                "input_ablation_target_columns": target_cols,
                                "acquisition_sensitive_encoded_columns": list(pre_raw.acquisition_sensitive_encoded_columns),
                                "categorical_missing_unseen_level_columns": list(pre_raw.categorical_missing_level_encoded_columns),
                            },
                        }
                    )
                    if not identical:
                        cases[sid] = arr
            scenarios[sid] = meta
            continue
        if kind in {"s01_mask", "s04_unsupported"}:
            extra: dict[str, Any] = {}
            if kind == "s01_mask":
                extra["source_columns_present_and_removed"] = []
                extra["structural_exclusion_applied_in_feature_factory"] = True
            else:
                feature_specs = base.dataset.manifest.get("feature_specs", {})
                source_cols: set[str] = set()
                for col in base.outer_val.X.columns:
                    source_cols.update(str(x) for x in feature_specs.get(str(col), {}).get("source_columns", []))
                if sorted(source_cols & set(ctx.zero_support_columns)):
                    raise M8AResearchError(f"S04 contract violation: zero-support source columns inside features ({sid})")
                extra["zero_support_columns_excluded_count"] = len(ctx.zero_support_columns)
                extra["feature_source_columns_intersect_zero_support"] = 0
            meta.update(
                {
                    "uses_clean_predictions": True,
                    "feature_matrix_identical_to_clean": True,
                    "perturbation_applied": False,
                    "invariant_required": True,
                    "extra": extra,
                }
            )
            scenarios[sid] = meta
            continue
        if kind == "s02_thin":
            affected = sorted(_scenario_affected_tables(spec, blocks, used_tables))
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {
                "retention_percent": int(spec["retention_percent"]),
                "thin_seed": int(spec["seed"]),
            }
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": True,
                    }
                )
            else:
                stress_sources = thin_m5_sources(
                    val_sources_all,
                    retention_percent=int(spec["retention_percent"]),
                    seed=int(spec["seed"]),
                    context=f"m8a_validation:{sid}:{repeat_seed}:{outer_fold}",
                )
                raw_stress = _stressed_val_raw_frame(
                    ctx, base, val_sources_all, val_ids, clean_raw, stress_sources,
                    f"{candidate['candidate_id']}:{sid}:{repeat_seed}:{outer_fold}",
                )
                identical_features = bool(raw_stress.equals(clean_raw))
                if identical_features:
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    arr = _transform_raw_for_rep(rep, raw_stress)
                    identical_arr = bool(np.array_equal(arr, rep.X_val))
                    cases[sid] = arr
                    meta.update(
                        {
                            "uses_clean_predictions": False,
                            "feature_matrix_identical_to_clean": identical_arr,
                            "perturbation_applied": True,
                            "invariant_required": False,
                        }
                    )
            scenarios[sid] = meta
            continue
        if kind == "s05_drop":
            dropped = [str(t) for t in spec.get("dropped_tables", [])]
            affected = sorted(set(dropped) & set(used_tables))
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"dropped_tables": dropped}
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": True,
                    }
                )
            else:
                stress_sources = empty_supplementary_tables(
                    val_sources_all,
                    dropped,
                    context=f"m8a_validation:{sid}:{repeat_seed}:{outer_fold}",
                )
                raw_stress = _stressed_val_raw_frame(
                    ctx, base, val_sources_all, val_ids, clean_raw, stress_sources,
                    f"{candidate['candidate_id']}:{sid}:{repeat_seed}:{outer_fold}",
                )
                identical_features = bool(raw_stress.equals(clean_raw))
                if identical_features:
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    arr = _transform_raw_for_rep(rep, raw_stress)
                    identical_arr = bool(np.array_equal(arr, rep.X_val))
                    cases[sid] = arr
                    meta.update(
                        {
                            "uses_clean_predictions": False,
                            "feature_matrix_identical_to_clean": identical_arr,
                            "perturbation_applied": True,
                            "invariant_required": False,
                        }
                    )
            scenarios[sid] = meta
            continue
        if kind == "ecog":
            mode = str(spec["mode"])
            affected = ["ECOG"] if "ECOG" in used_tables else []
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"mode": mode}
            if not affected:
                meta.update(
                    {
                        "uses_clean_predictions": True,
                        "feature_matrix_identical_to_clean": True,
                        "perturbation_applied": False,
                        "invariant_required": True,
                    }
                )
            else:
                stress_sources = apply_ecog_policy(
                    val_sources_all,
                    mode=mode,
                    context=f"m8a_validation:{sid}:{repeat_seed}:{outer_fold}",
                )
                raw_stress = _stressed_val_raw_frame(
                    ctx, base, val_sources_all, val_ids, clean_raw, stress_sources,
                    f"{candidate['candidate_id']}:{sid}:{repeat_seed}:{outer_fold}",
                )
                identical_features = bool(raw_stress.equals(clean_raw))
                if identical_features:
                    meta.update(
                        {
                            "uses_clean_predictions": True,
                            "feature_matrix_identical_to_clean": True,
                            "perturbation_applied": False,
                            "invariant_required": False,
                        }
                    )
                else:
                    arr = _transform_raw_for_rep(rep, raw_stress)
                    identical_arr = bool(np.array_equal(arr, rep.X_val))
                    cases[sid] = arr
                    meta.update(
                        {
                            "uses_clean_predictions": False,
                            "feature_matrix_identical_to_clean": identical_arr,
                            "perturbation_applied": True,
                            "invariant_required": False,
                        }
                    )
            scenarios[sid] = meta
            continue
        raise M8AResearchError(f"Unsupported M8A robustness scenario kind: {kind}")
    if set(scenarios) != set(ctx.config["stages"]["stage_d"]["scenarios"]) or len(scenarios) != 13:
        raise M8AResearchError("M8A stress case builder did not cover all 13 scenarios")
    summary = {
        "nonclean_case_count": len([k for k in cases if k != "clean"]),
        "scenario_count": len(scenarios),
        "feature_matrix_shapes": {k: list(v.shape) for k, v in cases.items()},
        "affected_scenarios": sorted(k for k, v in scenarios.items() if v["perturbation_applied"]),
        "invariant_scenarios": sorted(k for k, v in scenarios.items() if v["invariant_required"]),
    }
    return cases, scenarios, summary


# ---------------------------------------------------------------------------
# Stage B and C evaluation


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise M8AResearchError("Cannot summarize empty metric vector")
    return {
        "mean": float(np.mean(arr)),
        "sd_ddof1": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _fold_scores_for_conversion(
    artifacts: Mapping[tuple[int, int], Mapping[str, Any]],
    conversion: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key, artifact in artifacts.items():
        fs = artifact["metadata"].get("fold_scores", {})
        if conversion not in fs:
            raise M8AResearchError(f"Fold artifact missing conversion {conversion} at {key}")
        out[key] = fs[conversion]
    return out


def _predictions_for_conversion(
    artifacts: Mapping[tuple[int, int], Mapping[str, Any]],
    conversion: str,
) -> dict[tuple[int, int], np.ndarray]:
    out = {}
    for key, artifact in artifacts.items():
        preds = artifact["predictions"]
        if conversion not in preds:
            raise M8AResearchError(f"Fold artifact missing prediction conversion {conversion} at {key}")
        out[key] = np.asarray(preds[conversion], dtype=np.float64)
    return out


def _paired_repeat_means(
    values_by_key: Mapping[tuple[int, int], float],
    folds: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    rows = []
    for repeat_seed in sorted({int(k[0]) for k in folds}):
        vals = [float(values_by_key[(repeat_seed, outer_fold)]) for (seed, outer_fold) in folds if int(seed) == repeat_seed]
        rows.append(
            {
                "repeat_seed": int(repeat_seed),
                "fold_count": len(vals),
                "mean_outer_fold_c_index": float(np.mean(vals)),
                "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        )
    return rows


def _primary_mean_from_fold_scores(
    values_by_key: Mapping[tuple[int, int], float],
    folds: Sequence[tuple[int, int]],
) -> float:
    repeat_means = _paired_repeat_means(values_by_key, folds)
    return float(np.mean([r["mean_outer_fold_c_index"] for r in repeat_means]))


def _confirm_probe_candidate_summary(
    candidate: Mapping[str, Any],
    artifacts: Mapping[tuple[int, int], Mapping[str, Any]],
    folds: Sequence[tuple[int, int]],
    k03_fold_scores: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    conversions = list(candidate["risk_conversions"])
    primary = str(candidate["primary_risk_conversion"])
    variant_results: dict[str, Any] = {}
    for conv in conversions:
        scores = _fold_scores_for_conversion(artifacts, conv)
        values = {key: float(scores[key]["c_index"]) for key in folds}
        k03_values = {key: float(k03_fold_scores[key]) for key in folds}
        deltas = {key: float(values[key] - k03_values[key]) for key in folds}
        variant_results[conv] = {
            "role": "primary_predeclared" if conv == primary else "predeclared_exploratory_risk_conversion_variant",
            "fold_scores": [
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "c_index": float(values[key]),
                    "k03_same_fold_c_index": float(k03_values[key]),
                    "paired_delta_candidate_minus_k03": float(deltas[key]),
                    "n_patients": int(scores[key]["n_patients"]),
                    "events": int(scores[key]["events"]),
                    "censored": int(scores[key]["censored"]),
                    "comparable_pairs": int(scores[key]["comparable_pairs"]),
                }
                for key in sorted(folds)
            ],
            "fold_summary": _mean_sd([values[key] for key in folds]),
            "primary_mean_outer_fold_c_index": _primary_mean_from_fold_scores(values, folds),
            "paired_fold_delta_summary": _mean_sd([deltas[key] for key in folds]),
            "mean_paired_delta_vs_k03_same_folds": float(np.mean([deltas[key] for key in folds])),
            "fold_wins_over_k03": int(sum(1 for v in deltas.values() if v > 0.0)),
            "fold_count": len(folds),
            "all_folds_complete": len(folds) == len(artifacts),
        }
    primary_result = variant_results[primary]
    return {
        "candidate_id": candidate["candidate_id"],
        "model_kind": candidate["model_kind"],
        "family": candidate["family"],
        "feature_representation": candidate["feature_representation"],
        "role": candidate.get("role", "predeclared_candidate"),
        "primary_risk_conversion": primary,
        "risk_conversions": conversions,
        "all_risk_conversion_variants": variant_results,
        "primary_result": primary_result,
        "status": "PASS" if primary_result["all_folds_complete"] else "INCOMPLETE",
    }


def evaluate_candidate_folds(
    ctx: M8AContext,
    candidate: Mapping[str, Any],
    folds: Sequence[tuple[int, int]],
    *,
    refresh: bool = False,
    base_cache: dict | None = None,
    rep_cache: dict | None = None,
    run_worker_fn=None,
) -> dict[tuple[int, int], dict[str, Any]]:
    base_cache = {} if base_cache is None else base_cache
    rep_cache = {} if rep_cache is None else rep_cache
    artifacts: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat_seed, outer_fold in folds:
        artifacts[(int(repeat_seed), int(outer_fold))] = ensure_fold_clean(
            ctx,
            candidate,
            int(repeat_seed),
            int(outer_fold),
            base_cache=base_cache,
            rep_cache=rep_cache,
            refresh=refresh,
            run_worker_fn=run_worker_fn,
        )
    return artifacts


def _atomic_update_stage_report(ctx: M8AContext, report_key: str, payload: Mapping[str, Any], filename: str) -> None:
    report_path = ctx.repo_root / "reports" / filename
    existing: dict[str, Any] = {}
    if report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("config_sha256") == ctx.config_sha:
                existing = loaded
        except Exception:
            existing = {}
    existing.update(
        {
            "schema_version": "m8a-cv-results-v1",
            "date": M8A_REPORT_DATE,
            "runner_version": M8A_RUNNER_VERSION,
            "config_sha256": ctx.config_sha,
            "starting_checkpoint": ctx.config["starting_checkpoint"],
            report_key: payload,
        }
    )
    _atomic_write_json(report_path, existing)


def run_stage_b(
    ctx: M8AContext,
    *,
    candidate_ids: Sequence[str] | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    stages = ctx.config["stages"]
    repeat_seed = int(stages["stage_b"]["repeat_seed"])
    outer_folds = [int(f) for f in stages["stage_b"]["outer_folds"]]
    folds = [(repeat_seed, f) for f in outer_folds]
    candidates = list(ctx.config["candidates"]) if candidate_ids is None else [_candidate_by_id(ctx, cid) for cid in candidate_ids]
    candidates = [c for c in candidates if c.get("stage_b_planned", True) or candidate_ids is not None]
    k03_ref = load_k03_local_oof_reference(ctx)
    k03_scores = {key: float(k03_ref[key]["clean_c_index"]) for key in folds}
    k03_summary = {
        "same_five_folds_k03_primary_mean": _primary_mean_from_fold_scores(k03_scores, folds),
        "fold_scores": [
            {"repeat_seed": key[0], "outer_fold": key[1], "c_index": k03_scores[key]}
            for key in folds
        ],
        "comparison_note": "Stage B compares candidates only against K03 on the exact same five frozen 2027 outer folds; this is not a 15-fold aggregate comparison.",
    }
    base_cache: dict = {}
    rep_cache: dict = {}
    candidate_summaries: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    for cand in candidates:
        cid = cand["candidate_id"]
        cached_before = all(_load_fold_artifact(ctx, cid, s, f) is not None for s, f in folds) if not refresh else False
        max_rss_before = 0
        try:
            artifacts = evaluate_candidate_folds(
                ctx,
                cand,
                folds,
                refresh=refresh,
                base_cache=base_cache,
                rep_cache=rep_cache,
            )
        except Exception as exc:
            failures[cid] = {"candidate_id": cid, "error_type": type(exc).__name__, "error": str(exc)}
            candidate_summaries[cid] = {
                "candidate_id": cid,
                "stage": "B",
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fold_count_requested": len(folds),
            }
            continue
        summary = _confirm_probe_candidate_summary(cand, artifacts, folds, k03_scores)
        summary["stage"] = "B"
        summary["evaluation_role"] = "initial_exploratory_development_fold_screening"
        summary["repeat_seed"] = repeat_seed
        summary["outer_folds"] = outer_folds
        summary["reused_cached_fold_checkpoints"] = bool(cached_before)
        summary["worker_resources_this_run"] = {
            "max_worker_peak_rss_kb": int(max(
                int(a["metadata"].get("worker_resources", {}).get("peak_rss_kb", 0)) for a in artifacts.values()
            )),
            "sum_worker_wall_seconds": float(sum(
                float(a["metadata"].get("worker_resources", {}).get("wall_seconds", 0.0)) for a in artifacts.values()
            )),
        }
        if cand["model_kind"] == "tabicl":
            summaries = [
                artifacts[key]["metadata"].get("pseudo_metadata", {}).get("pseudo_summary", {})
                for key in folds
            ]
            summary["pseudo_observation_support_by_fold"] = [
                artifacts[key]["metadata"].get("pseudo_metadata", {}).get("support", {}) for key in folds
            ]
            summary["pseudo_observation_summary_by_fold"] = summaries
        candidate_summaries[cid] = summary
    all_ok = all(candidate_summaries[cid]["status"] == "PASS" for cid in candidate_summaries)
    payload = {
        "schema_version": "m8a-stage-b-v1",
        "stage": "B",
        "status": "PASS" if all_ok and not failures else "PARTIAL",
        "evaluation_role": "initial_exploratory_development_fold_screening",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "k03_reference_same_folds": k03_summary,
        "candidates": candidate_summaries,
        "failures": failures,
        "confirmation_partition_used": False,
        "full_fifteen_fold_aggregate_comparison_performed": False,
        "note": "Exploratory five-fold screening; candidate comparison is paired against K03 recomputed on the same five frozen 2027 outer folds only.",
    }
    _atomic_update_stage_report(ctx, "stage_b", payload, "m8a_cv_results.json")
    return payload


def _paired_bootstrap_vs_k03(
    ctx: M8AContext,
    *,
    candidate_id: str,
    predictions_by_fold: Mapping[tuple[int, int], np.ndarray],
    observed_primary_candidate: float,
    k03_ref: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            ctx.dev_sources.alignment.patient_ids,
            ctx.dev_sources.targets.event,
            ctx.dev_sources.targets.time,
        )
    }
    labeled = ctx.bundle.labeled.set_index("USUBJID").loc[ctx.dev_ids]
    strata_by_id = {str(pid): str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    repeat_index_map = {2027: 0, 2028: 1, 2029: 2}
    for key in sorted(predictions_by_fold):
        seed, fold = int(key[0]), int(key[1])
        ref = k03_ref[(seed, fold)]
        val_ids = list(ref["val_ids"])
        cand_pred = np.asarray(predictions_by_fold[key], dtype=float).reshape(-1)
        if len(cand_pred) != len(val_ids):
            raise M8AResearchError("Bootstrap candidate prediction length mismatch")
        fold_specs.append(
            {
                "repeat_index": int(repeat_index_map[seed]),
                "repeat_seed": seed,
                "outer_fold": fold,
                "validation_ids": val_ids,
                "event": np.asarray([lookup[pid][0] for pid in val_ids], dtype=int),
                "time": np.asarray([lookup[pid][1] for pid in val_ids], dtype=float),
                "predictions_by_model": {
                    candidate_id: cand_pred,
                    K03_REFERENCE_LABEL: np.asarray(ref["ensemble_predictions"], dtype=float),
                },
            }
        )
    if len(fold_specs) != 15:
        raise M8AResearchError(f"Paired bootstrap requires all 15 folds; got {len(fold_specs)}")
    boot = paired_patient_bootstrap(
        development_ids=ctx.dev_ids,
        event=np.asarray([lookup[pid][0] for pid in ctx.dev_ids], dtype=int),
        time=np.asarray([lookup[pid][1] for pid in ctx.dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in ctx.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model={
            candidate_id: float(observed_primary_candidate),
            K03_REFERENCE_LABEL: float(ctx.config["k03_reference"]["clean_primary_c_index_exact"]),
        },
        comparisons=[(candidate_id, K03_REFERENCE_LABEL)],
        n_resamples=int(ctx.config["stages"]["stage_d"]["paired_bootstrap_B"]),
        seed=int(ctx.config["stages"]["stage_d"]["paired_bootstrap_seed"]),
    )
    comp = boot["comparisons"][0]
    return {
        "bootstrap_replicates": int(boot["bootstrap_replicates"]),
        "valid_replicates": int(boot["valid_replicates"]),
        "skipped_degenerate_replicates": int(boot["skipped_degenerate_replicates"]),
        "seed": int(boot["seed"]),
        "common_weights_across_models_and_repeats": bool(boot["common_weights_across_models_and_repeats"]),
        "fixed_oof_resampling_not_refitting_or_selection": bool(boot["fixed_oof_resampling_not_refitting_or_selection"]),
        "comparison": comp,
        "limitations": boot["limitations"],
    }


def _complementarity_with_k03(
    ctx: M8AContext,
    *,
    candidate_id: str,
    primary_predictions_by_fold: Mapping[tuple[int, int], np.ndarray],
    k03_ref: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    comparisons_against = {
        "k03_ensemble": lambda ref: np.asarray(ref["ensemble_predictions"], dtype=float),
        "component_a_aft_ecog": lambda ref: np.asarray(ref["component_normalized_predictions"]["component_a_aft_ecog"], dtype=float),
        "component_b_xgbcox_ecog": lambda ref: np.asarray(ref["component_normalized_predictions"]["component_b_xgbcox_ecog"], dtype=float),
        "component_c_rank_transfer": lambda ref: np.asarray(ref["component_normalized_predictions"]["component_c_rank_transfer"], dtype=float),
    }
    per_reference: dict[str, Any] = {}
    for ref_name, getter in comparisons_against.items():
        fold_rows = []
        for key in sorted(primary_predictions_by_fold):
            cand = np.asarray(primary_predictions_by_fold[key], dtype=float).reshape(-1)
            ref_vec = getter(k03_ref[key])
            if len(cand) != len(ref_vec):
                raise M8AResearchError("Complementarity prediction length mismatch")
            if float(np.std(cand)) == 0.0 or float(np.std(ref_vec)) == 0.0:
                corr = None
            else:
                corr = float(spearmanr(cand, ref_vec).statistic)
                if not math.isfinite(corr):
                    corr = None
            fold_rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "spearman_rank_correlation": corr,
                    "rank_disagreement": None if corr is None else float(1.0 - corr),
                }
            )
        valid = [r["spearman_rank_correlation"] for r in fold_rows if r["spearman_rank_correlation"] is not None]
        per_reference[ref_name] = {
            "fold_count": len(fold_rows),
            "valid_fold_count": len(valid),
            "mean_within_fold_spearman": float(np.mean(valid)) if valid else None,
            "min_within_fold_spearman": float(np.min(valid)) if valid else None,
            "max_within_fold_spearman": float(np.max(valid)) if valid else None,
            "mean_rank_disagreement": float(1.0 - np.mean(valid)) if valid else None,
            "worst_rank_disagreement": float(1.0 - np.min(valid)) if valid else None,
            "fold_details": fold_rows,
            "note": "Within-fold rank correlation only; no pooled raw OOF C-index or pooling across folds/scales.",
        }
    k03_ens = per_reference["k03_ensemble"]
    return {
        "candidate_id": candidate_id,
        "reference": K03_REFERENCE_LABEL,
        "references": per_reference,
        "k03_ensemble_mean_spearman": k03_ens["mean_within_fold_spearman"],
        "k03_ensemble_mean_rank_disagreement": k03_ens["mean_rank_disagreement"],
        "complementarity_summary_status": "PASS" if k03_ens["valid_fold_count"] == 15 else "PARTIAL",
    }


def run_stage_c(
    ctx: M8AContext,
    *,
    candidate_ids: Sequence[str] | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    stages = ctx.config["stages"]
    seeds = [int(s) for s in stages["stage_c"]["repeat_seeds"]]
    outer_folds = [int(f) for f in stages["stage_c"]["outer_folds"]]
    folds = [(seed, f) for seed in seeds for f in outer_folds]
    if candidate_ids is None:
        candidates = [c for c in ctx.config["candidates"] if c.get("stage_c_planned")]
    else:
        candidates = [_candidate_by_id(ctx, cid) for cid in candidate_ids]
    k03_ref = load_k03_local_oof_reference(ctx)
    k03_scores = {key: float(k03_ref[key]["clean_c_index"]) for key in folds}
    k03_primary_mean = _primary_mean_from_fold_scores(k03_scores, folds)
    base_cache: dict = {}
    rep_cache: dict = {}
    candidate_summaries: dict[str, Any] = {}
    complementarity_blocks: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    for cand in candidates:
        cid = cand["candidate_id"]
        try:
            artifacts = evaluate_candidate_folds(
                ctx,
                cand,
                folds,
                refresh=refresh,
                base_cache=base_cache,
                rep_cache=rep_cache,
            )
        except Exception as exc:
            failures[cid] = {"candidate_id": cid, "error_type": type(exc).__name__, "error": str(exc)}
            candidate_summaries[cid] = {
                "candidate_id": cid,
                "stage": "C",
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fold_count_requested": len(folds),
            }
            continue
        summary = _confirm_probe_candidate_summary(cand, artifacts, folds, k03_scores)
        primary = str(cand["primary_risk_conversion"])
        preds_primary = _predictions_for_conversion(artifacts, primary)
        primary_mean = float(summary["primary_result"]["primary_mean_outer_fold_c_index"])
        bootstrap = _paired_bootstrap_vs_k03(
            ctx,
            candidate_id=cid,
            predictions_by_fold=preds_primary,
            observed_primary_candidate=primary_mean,
            k03_ref=k03_ref,
        )
        comp = _complementarity_with_k03(
            ctx,
            candidate_id=cid,
            primary_predictions_by_fold=preds_primary,
            k03_ref=k03_ref,
        )
        complementarity_blocks[cid] = comp
        summary["stage"] = "C"
        summary["evaluation_role"] = "frozen_fifteen_fold_development_validation"
        summary["fold_count"] = len(folds)
        summary["all_fifteen_folds_complete"] = bool(
            len(folds) == 15
            and all(artifact["metadata"].get("fold_scores") for artifact in artifacts.values())
            and (2027, 0) in artifacts and (2029, 4) in artifacts
        )
        primary_values = {key: float(artifacts[key]["metadata"]["fold_scores"][primary]["c_index"]) for key in folds}
        summary["primary_repeat_means"] = _paired_repeat_means(primary_values, folds)
        summary["primary_mean_outer_fold_c_index"] = primary_mean
        summary["k03_same_folds_primary_mean"] = k03_primary_mean
        summary["delta_vs_k03_primary_mean"] = float(primary_mean - k03_primary_mean)
        pairs = np.asarray([int(artifacts[key]["metadata"]["fold_scores"][primary]["comparable_pairs"]) for key in folds], dtype=float)
        cvals = np.asarray([primary_values[key] for key in folds], dtype=float)
        summary["pair_count_weighted_within_fold_sensitivity"] = float(np.sum(cvals * pairs) / np.sum(pairs))
        summary["fold_sd_ddof1"] = float(np.std(cvals, ddof=1))
        summary["fold_min_c_index"] = float(np.min(cvals))
        summary["fold_max_c_index"] = float(np.max(cvals))
        summary["paired_bootstrap_vs_k03"] = bootstrap
        summary["worker_resources_this_run"] = {
            "max_worker_peak_rss_kb": int(max(
                int(a["metadata"].get("worker_resources", {}).get("peak_rss_kb", 0)) for a in artifacts.values()
            )),
            "sum_worker_wall_seconds": float(sum(
                float(a["metadata"].get("worker_resources", {}).get("wall_seconds", 0.0)) for a in artifacts.values()
            )),
        }
        if cand["model_kind"] == "tabicl":
            summary["pseudo_observation_support_by_fold"] = [
                artifacts[key]["metadata"].get("pseudo_metadata", {}).get("support", {}) for key in folds
            ]
            summary["pseudo_observation_summary_by_fold"] = [
                artifacts[key]["metadata"].get("pseudo_metadata", {}).get("pseudo_summary", {}) for key in folds
            ]
        if cand["model_kind"] == "survivalpfn":
            summary["risk_conversion_notes"] = (
                "Primary predeclared conversion is neg_median; all seven predeclared conversions are reported; "
                "secondary conversions are exploratory variants, not selected on validation."
            )
        candidate_summaries[cid] = summary
    all_ok = all(candidate_summaries[cid]["status"] == "PASS" for cid in candidate_summaries)
    payload = {
        "schema_version": "m8a-stage-c-v1",
        "stage": "C",
        "status": "PASS" if all_ok and not failures and len(folds) == 15 else "PARTIAL",
        "evaluation_role": "complete_frozen_fifteen_fold_development_validation",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "folds": [{"repeat_seed": s, "outer_fold": f} for s, f in folds],
        "k03_reference_same_folds": {
            "primary_mean": k03_primary_mean,
            "fold_scores": [
                {"repeat_seed": key[0], "outer_fold": key[1], "c_index": k03_scores[key]}
                for key in sorted(k03_scores)
            ],
            "reference_note": "K03 reference reconstructed from accepted local M7 checkpoints and verified against accepted reports/k03_fixed_config_cv.json (max diff tolerance 1e-12).",
        },
        "candidates": candidate_summaries,
        "failures": failures,
        "confirmation_partition_used": False,
        "no_hyperparameter_or_feature_selection_on_validation": True,
        "note": "Complete frozen 15-fold development validation; no trial-domain or combined competition score is estimated. Paired bootstrap vs K03 is fixed-OOF resampling, not model refitting; frequencies are not posterior probabilities.",
    }
    _atomic_update_stage_report(ctx, "stage_c", payload, "m8a_cv_results.json")
    # Merge complementarity blocks into reports/m8a_complementarity.json
    comp_path = ctx.repo_root / "reports" / "m8a_complementarity.json"
    existing_comp: dict[str, Any] = {}
    if comp_path.is_file():
        try:
            loaded = json.loads(comp_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("config_sha256") == ctx.config_sha:
                existing_comp = loaded
        except Exception:
            existing_comp = {}
    existing_comp.update(
        {
            "schema_version": "m8a-complementarity-v1",
            "date": M8A_REPORT_DATE,
            "config_sha256": ctx.config_sha,
            "starting_checkpoint": ctx.config["starting_checkpoint"],
            "reference": K03_REFERENCE_LABEL,
            "stage_c_candidates": complementarity_blocks,
            "methodology": "Within-fold Spearman rank correlation on fixed OOF predictions; no pooled raw OOF metric; mean/worst over 15 folds.",
            "status": "PASS" if all(v.get("complementarity_summary_status") == "PASS" for v in complementarity_blocks.values()) else "INCOMPLETE",
        }
    )
    _atomic_write_json(comp_path, existing_comp)
    return payload


# ---------------------------------------------------------------------------
# Stage D: robustness on all 13 frozen scenarios for shortlisted completed candidates


def _robust_fold_paths(ctx: M8AContext, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
    return ctx.artifacts_root / "robust" / candidate_id / f"fold_{repeat_seed}_{outer_fold}.json"


def _scenario_aggregate_from_robust_rows(
    rows: Sequence[Mapping[str, Any]],
    folds: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    by_key = {(int(r["repeat_seed"]), int(r["outer_fold"])): r for r in rows}
    if set(by_key) != set(folds) or len(rows) != len(folds):
        raise M8AResearchError("Robustness scenario fold rows incomplete or duplicated")
    clean = {(k[0], k[1]): float(by_key[k]["clean_c_index"]) for k in folds}
    stressed = {(k[0], k[1]): float(by_key[k]["stressed_c_index"]) for k in folds}
    deltas = {(k[0], k[1]): float(by_key[k]["delta_stressed_minus_clean"]) for k in folds}
    clean_primary = _primary_mean_from_fold_scores(clean, folds)
    stressed_primary = _primary_mean_from_fold_scores(stressed, folds)
    delta_mean = float(np.mean([deltas[k] for k in folds]))
    repeat_deltas = []
    for seed in sorted({int(k[0]) for k in folds}):
        vals = [deltas[(seed, f)] for (s, f) in folds if int(s) == seed]
        repeat_deltas.append(float(np.mean(vals)))
    fold_delta_values = [deltas[k] for k in folds]
    return {
        "fold_count": len(folds),
        "clean_primary_c_index": float(clean_primary),
        "stressed_primary_c_index": float(stressed_primary),
        "paired_delta_stressed_minus_clean": float(delta_mean),
        "repeat_mean_deltas": repeat_deltas,
        "fold_delta_min": float(np.min(fold_delta_values)),
        "fold_delta_max": float(np.max(fold_delta_values)),
        "fold_delta_sd_ddof1": float(np.std(fold_delta_values, ddof=1)) if len(fold_delta_values) > 1 else 0.0,
        "predictions_identical_to_clean_count": int(sum(1 for k in folds if bool(by_key[k]["predictions_identical_to_clean"]))),
        "all_folds_predictions_identical_to_clean": bool(all(bool(by_key[k]["predictions_identical_to_clean"]) for k in folds)),
        "outcomes_unchanged": True,
        "clean_fitted_pipeline_reused": True,
        "preprocessing_refit_on_stress": False,
        "invariant_required": bool(any(bool(by_key[k].get("invariant_required", False)) for k in folds)),
        "stressed_feature_matrix_identical_all_folds": bool(all(bool(by_key[k].get("feature_matrix_identical_to_clean", False)) for k in folds)),
    }


def run_stage_d(
    ctx: M8AContext,
    candidate_ids: Sequence[str],
    *,
    refresh: bool = False,
) -> dict[str, Any]:
    stages = ctx.config["stages"]
    seeds = [int(s) for s in stages["stage_c"]["repeat_seeds"]]
    outer_folds = [int(f) for f in stages["stage_c"]["outer_folds"]]
    folds = [(seed, f) for seed in seeds for f in outer_folds]
    scenarios = list(stages["stage_d"]["scenarios"])
    base_cache: dict = {}
    rep_cache: dict = {}
    candidate_blocks: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    for cid in candidate_ids:
        cand = _candidate_by_id(ctx, cid)
        primary = str(cand["primary_risk_conversion"])
        candidate_block_rows: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scenarios}
        fold_records: list[dict[str, Any]] = []
        try:
            for repeat_seed, outer_fold in folds:
                repeat, fold, train_ids, val_ids, expected_fold = _fold_and_meta(ctx, repeat_seed, outer_fold)
                clean_artifact = _load_fold_artifact(ctx, cid, repeat_seed, outer_fold)
                if clean_artifact is None:
                    raise M8AResearchError(
                        f"Stage D requires completed Stage C fold artifact for {cid}:{repeat_seed}:{outer_fold}"
                    )
                robust_path = _robust_fold_paths(ctx, cid, repeat_seed, outer_fold)
                cached = None
                if not refresh and robust_path.is_file():
                    try:
                        loaded = json.loads(robust_path.read_text(encoding="utf-8"))
                        if (
                            loaded.get("config_sha256") == ctx.config_sha
                            and loaded.get("candidate_id") == cid
                            and int(loaded.get("repeat_seed", -1)) == int(repeat_seed)
                            and int(loaded.get("outer_fold", -1)) == int(outer_fold)
                            and loaded.get("primary_risk_conversion") == primary
                            and set(loaded.get("scenarios", {})) == set(scenarios)
                        ):
                            cached = loaded
                    except Exception:
                        cached = None
                if cached is None:
                    rep = _get_fold_representation(ctx, cand, repeat_seed, outer_fold, base_cache, rep_cache)
                    cases, scenario_meta, stress_summary = build_stress_cases_for_fold(
                        ctx, cand, rep, repeat_seed, outer_fold
                    )
                    job = _build_worker_job(
                        ctx, cand, rep, cases, job_id=cid, pseudo_meta={}
                    )
                    outputs, worker_meta, resources = _run_worker_batch(
                        ctx, [job], tag=f"robust_{cid}_{repeat_seed}_{outer_fold}"
                    )
                    clean_pred_primary = np.asarray(clean_artifact["predictions"][primary], dtype=float)
                    clean_new_by_conv = _extract_case_predictions(outputs, cid, "clean", cand)
                    clean_refit_diffs = {
                        conv: float(np.max(np.abs(clean_new_by_conv[conv] - np.asarray(clean_artifact["predictions"][conv], dtype=float))))
                        for conv in cand["risk_conversions"]
                    }
                    if any(v > 1e-9 for v in clean_refit_diffs.values()):
                        raise M8AResearchError(
                            f"Robustness clean refit differs from saved clean predictions for {cid}:{repeat_seed}:{outer_fold}: {clean_refit_diffs}"
                        )
                    clean_pred = clean_new_by_conv[primary]
                    clean_score = _score_predictions(
                        clean_pred, rep.base.outer_val, expected_fold, f"{cid}:robust_clean:{repeat_seed}:{outer_fold}"
                    )
                    scenario_payload: dict[str, Any] = {}
                    for sid in scenarios:
                        meta = scenario_meta[sid]
                        if meta.get("uses_clean_predictions"):
                            pred = clean_pred.copy()
                            used_clean = True
                        else:
                            if sid not in cases:
                                raise M8AResearchError(f"{cid}:{sid}: expected stressed case missing")
                            pred = _extract_case_predictions(outputs, cid, sid, cand)[primary]
                            used_clean = False
                        score = _score_predictions(
                            pred, rep.base.outer_val, expected_fold, f"{cid}:robust:{sid}:{repeat_seed}:{outer_fold}"
                        )
                        identical = bool(np.array_equal(pred, clean_pred)) if not used_clean else True
                        scenario_payload[sid] = {
                            "scenario_id": sid,
                            "repeat_seed": int(repeat_seed),
                            "outer_fold": int(outer_fold),
                            "clean_c_index": float(clean_score["c_index"]),
                            "stressed_c_index": float(score["c_index"]),
                            "delta_stressed_minus_clean": float(score["c_index"] - clean_score["c_index"]),
                            "comparable_pairs": int(score["comparable_pairs"]),
                            "n_patients": int(score["n_patients"]),
                            "events": int(score["events"]),
                            "censored": int(score["censored"]),
                            "predictions_identical_to_clean": bool(identical),
                            "max_abs_prediction_diff_vs_clean": 0.0 if used_clean else float(np.max(np.abs(pred - clean_pred))),
                            "feature_matrix_identical_to_clean": bool(meta.get("feature_matrix_identical_to_clean", False)),
                            "perturbation_applied": bool(meta.get("perturbation_applied", False)),
                            "uses_clean_predictions": bool(used_clean),
                            "invariant_required": bool(meta.get("invariant_required", False)),
                            "affected_source_tables_used_by_features": list(meta.get("affected_source_tables_used_by_features", [])),
                            "extra": dict(meta.get("extra", {})),
                            "outcomes_unchanged": True,
                            "preprocessing_refit_on_stress": False,
                            "clean_fitted_pipeline_reused": True,
                        }
                    cached = {
                        "schema_version": "m8a-robust-fold-v1",
                        "config_sha256": ctx.config_sha,
                        "candidate_id": cid,
                        "repeat_seed": int(repeat_seed),
                        "outer_fold": int(outer_fold),
                        "primary_risk_conversion": primary,
                        "split_fingerprint": str(expected_fold["fingerprint"]),
                        "clean_refit_max_abs_diff_by_conversion": clean_refit_diffs,
                        "worker_resources": resources,
                        "worker_metadata": worker_meta,
                        "stress_case_summary": stress_summary,
                        "scenarios": scenario_payload,
                        "feature_metadata": dict(rep.metadata),
                    }
                    robust_path.parent.mkdir(parents=True, exist_ok=True)
                    _atomic_write_json(robust_path, cached)
                for sid in scenarios:
                    candidate_block_rows[sid].append(cached["scenarios"][sid])
                fold_records.append(
                    {
                        "repeat_seed": int(repeat_seed),
                        "outer_fold": int(outer_fold),
                        "clean_c_index": float(cached["scenarios"][scenarios[0]]["clean_c_index"]),
                        "clean_refit_max_abs_diff_by_conversion": dict(cached.get("clean_refit_max_abs_diff_by_conversion", {})),
                        "worker_peak_rss_kb": int(cached.get("worker_resources", {}).get("peak_rss_kb", 0)),
                        "worker_wall_seconds": float(cached.get("worker_resources", {}).get("wall_seconds", 0.0)),
                    }
                )
        except Exception as exc:
            failures[cid] = {"candidate_id": cid, "error_type": type(exc).__name__, "error": str(exc)}
            candidate_blocks[cid] = {
                "candidate_id": cid,
                "stage": "D",
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            continue
        scenario_aggregates = {
            sid: _scenario_aggregate_from_robust_rows(candidate_block_rows[sid], folds)
            for sid in scenarios
        }
        worst_sid = min(scenarios, key=lambda sid: (scenario_aggregates[sid]["stressed_primary_c_index"], sid))
        worst = scenario_aggregates[worst_sid]
        clean_rows_by_key = {
            (int(r["repeat_seed"]), int(r["outer_fold"])): r
            for r in candidate_block_rows[worst_sid]
        }
        clean_primary_values = {
            key: float(clean_rows_by_key[key]["clean_c_index"]) for key in folds
        }
        clean_primary = _primary_mean_from_fold_scores(clean_primary_values, folds)
        clean_stage_c = _load_fold_artifact(ctx, cid, 2027, 0)
        if clean_stage_c is None:
            raise M8AResearchError(f"Stage C clean artifacts disappeared for {cid}")
        # Verify clean aggregate equals Stage C primary exactly (should be identical deterministic OOF scores).
        stage_c_primary = _primary_mean_from_fold_scores(
            {(s, f): float(_load_fold_artifact(ctx, cid, s, f)["metadata"]["fold_scores"][primary]["c_index"]) for s, f in folds},
            folds,
        )
        if abs(clean_primary - stage_c_primary) > 1e-12:
            raise M8AResearchError("Stage D clean primary differs from Stage C primary")
        block = {
            "candidate_id": cid,
            "stage": "D",
            "status": "PASS",
            "primary_risk_conversion": primary,
            "fold_count": len(folds),
            "scenarios_evaluated": scenarios,
            "clean_primary_c_index": float(clean_primary),
            "mean_stressed_primary_c_index": float(np.mean([scenario_aggregates[sid]["stressed_primary_c_index"] for sid in scenarios])),
            "mean_stressed_delta": float(np.mean([scenario_aggregates[sid]["paired_delta_stressed_minus_clean"] for sid in scenarios])),
            "worst_stress_scenario": worst_sid,
            "worst_stressed_primary_c_index": float(worst["stressed_primary_c_index"]),
            "worst_stressed_delta": float(worst["paired_delta_stressed_minus_clean"]),
            "scenarios": scenario_aggregates,
            "fold_records": fold_records,
            "clean_stage_c_primary_matches": True,
            "all_fold_clean_refits_exact_within_1e-9": bool(all(
                all(v <= 1e-9 for v in rec["clean_refit_max_abs_diff_by_conversion"].values())
                for rec in fold_records
            )),
            "worker_resource_summary": {
                "max_worker_peak_rss_kb": int(max([0] + [rec["worker_peak_rss_kb"] for rec in fold_records])),
                "sum_worker_wall_seconds": float(sum(rec["worker_wall_seconds"] for rec in fold_records)),
            },
        }
        candidate_blocks[cid] = block
    all_ok = all(v.get("status") == "PASS" for v in candidate_blocks.values())
    payload = {
        "schema_version": "m8a-robustness-results-v1",
        "date": M8A_REPORT_DATE,
        "runner_version": M8A_RUNNER_VERSION,
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "status": "PASS" if all_ok and not failures else "PARTIAL",
        "scope": {
            "development_partition_only": True,
            "confirmation_partition_accessed": False,
            "outcomes_unchanged_in_all_scenarios": True,
            "clean_fitted_pipelines_reused_unchanged": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "all_13_frozen_scenarios_evaluated": True,
            "paired_bootstrap_not_recomputed_in_robustness_stage": True,
        },
        "candidate_ids": list(candidate_ids),
        "scenarios_evaluated": scenarios,
        "candidates": candidate_blocks,
        "failures": failures,
    }
    _atomic_write_json(ctx.repo_root / "reports" / "m8a_robustness_results.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Stage A: bounded synthetic feasibility smoke tests + provenance/dependency metadata


def _synthetic_survival(seed: int, n: int, n_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    risk = 0.7 * X[:, 0] - 0.35 * X[:, 1] + 0.2 * X[:, min(2, n_features - 1)]
    event_time = np.exp(6.0 - 0.8 * risk + rng.normal(scale=0.5, size=n))
    censor_time = rng.exponential(scale=1400.0, size=n) + 20.0
    time = np.minimum(event_time, censor_time).astype(np.float32)
    event = (event_time <= censor_time).astype(np.float32)
    return X, time, event


def run_stage_a_smoke(ctx: M8AContext, *, refresh: bool = False) -> dict[str, Any]:
    smoke_path = ctx.artifacts_root / "stage_a_smoke.json"
    if not refresh and smoke_path.is_file():
        try:
            loaded = json.loads(smoke_path.read_text(encoding="utf-8"))
            if loaded.get("config_sha256") == ctx.config_sha:
                return loaded
        except Exception:
            pass
    jobs: list[dict[str, Any]] = []
    job_specs: list[dict[str, Any]] = []

    def _add_job(name: str, candidate: Mapping[str, Any], X_train, tau, event, X_eval, *, target_train=None):
        n_train = int(X_train.shape[0])
        X_full = np.asarray(X_eval, dtype=np.float32)
        X_subset = X_full[: min(8, len(X_full))].copy()
        X_rev = X_full[::-1].copy()
        arrays = {
            "X_train": X_train.astype(np.float32),
            "time_train": tau.astype(np.float32),
            "event_train": event.astype(np.float32),
            "X_case_full": X_full,
            "X_case_subset": X_subset,
            "X_case_reversed": X_rev,
            "X_case_full_repeat": X_full.copy(),
        }
        if target_train is not None:
            arrays["target_train"] = np.asarray(target_train, dtype=np.float32)
        job = {
            "job_id": name,
            "model_kind": candidate["model_kind"],
            "model_config": dict(candidate["model_config"]),
            "cases": ["full", "subset", "reversed", "full_repeat"],
            "case_ids": ["full", "subset", "reversed", "full_repeat"],
            "risk_conversions": list(candidate["risk_conversions"]),
            "arrays": arrays,
        }
        if candidate["model_kind"] in {"survivalpfn", "survpfn", "tabicl"}:
            job["checkpoint_path"] = str(_check_checkpoint(ctx, candidate))
        if candidate["model_kind"] == "survpfn":
            job["survpfn_src"] = str(ctx.local_root / "upstream" / "survpfn" / "src" / "SurvPFN")
        jobs.append(job)
        job_specs.append({"name": name, "candidate_id": candidate["candidate_id"], "model_kind": candidate["model_kind"]})

    # Synthetic smoke candidates mirror the predeclared eligible families/dimensions; outcomes not used scientifically.
    pfn_compact = _candidate_by_id(ctx, "SURVIVALPFN_V01_COMPACT")
    Xtr, tau_tr, ev_tr = _synthetic_survival(101, 64, 39)
    Xev, _, _ = _synthetic_survival(102, 24, 39)
    _add_job("smoke_survivalpfn_compact39", pfn_compact, Xtr, tau_tr, ev_tr, Xev)
    pfn_transfer = _candidate_by_id(ctx, "SURVIVALPFN_V01_TRANSFER_SVD99")
    Xtr, tau_tr, ev_tr = _synthetic_survival(103, 80, 150)
    Xev, _, _ = _synthetic_survival(104, 20, 150)
    _add_job("smoke_survivalpfn_transfer150_svd", pfn_transfer, Xtr, tau_tr, ev_tr, Xev)
    surv_clin = _candidate_by_id(ctx, "SURVPFN_NR_CLIN8")
    Xtr, tau_tr, ev_tr = _synthetic_survival(105, 80, 8)
    Xev, _, _ = _synthetic_survival(106, 24, 8)
    _add_job("smoke_survpfn_clin8", surv_clin, Xtr, tau_tr, ev_tr, Xev)
    surv_pca = _candidate_by_id(ctx, "SURVPFN_NR_PCA8_COMPACT")
    Xtr, tau_tr, ev_tr = _synthetic_survival(107, 80, 8)
    Xev, _, _ = _synthetic_survival(108, 24, 8)
    _add_job("smoke_survpfn_pca8", surv_pca, Xtr, tau_tr, ev_tr, Xev)
    tabicl = _candidate_by_id(ctx, "TABICL_V2_PSEUDO_RMST730_COMPACT")
    Xtr, tau_tr, ev_tr = _synthetic_survival(109, 56, 39)
    Xev, _, _ = _synthetic_survival(110, 16, 39)
    rng = np.random.default_rng(111)
    _add_job("smoke_tabicl_regressor_compact39", tabicl, Xtr, tau_tr, ev_tr, Xev, target_train=rng.normal(550.0, 80.0, size=56))
    ncox = _candidate_by_id(ctx, "COMP_NEURAL_COX_COMPACT")
    Xtr, tau_tr, ev_tr = _synthetic_survival(112, 64, 39)
    Xev, _, _ = _synthetic_survival(113, 20, 39)
    _add_job("smoke_neural_cox_compact39", ncox, Xtr, tau_tr, ev_tr, Xev)
    dtnn = _candidate_by_id(ctx, "COMP_DISCRETE_TIME_NN_COMPACT")
    Xtr, tau_tr, ev_tr = _synthetic_survival(114, 64, 39)
    Xev, _, _ = _synthetic_survival(115, 20, 39)
    _add_job("smoke_discrete_time_nn_compact39", dtnn, Xtr, tau_tr, ev_tr, Xev)
    outputs, worker_meta, resources = _run_worker_batch(ctx, jobs, tag="stage_a_smoke")
    smoke_results = []
    # CPU transformer batched matmul/attention reduction order can differ slightly
    # between query batch lengths; predeclared continuous-risk tolerance is 1e-3
    # in native risk units (days/probability/log-risk) with relative differences
    # reported; row-order and repeated-call invariance are expected exact.
    tolerance = 1e-3
    for spec in job_specs:
        name = spec["name"]
        cand = next(c for c in ctx.config["candidates"] if c["candidate_id"] == spec["candidate_id"])
        preds = {}
        for case_id in ("full", "subset", "reversed", "full_repeat"):
            preds[case_id] = _extract_case_predictions(outputs, name, case_id, cand)
        convs = list(cand["risk_conversions"])
        invariance = {}
        for conv in convs:
            full = np.asarray(preds["full"][conv], dtype=float)
            subset = np.asarray(preds["subset"][conv], dtype=float)
            rev = np.asarray(preds["reversed"][conv], dtype=float)
            repeat = np.asarray(preds["full_repeat"][conv], dtype=float)
            batch_diff = float(np.max(np.abs(full[: len(subset)] - subset)))
            order_diff = float(np.max(np.abs(full[::-1] - rev)))
            repeat_diff = float(np.max(np.abs(full - repeat)))
            denom = max(1.0, float(np.max(np.abs(full))))
            invariance[conv] = {
                "batch_subset_max_abs_diff": batch_diff,
                "batch_subset_max_relative_diff": float(batch_diff / denom),
                "row_order_reversed_max_abs_diff": order_diff,
                "repeat_inference_max_abs_diff": repeat_diff,
                "all_finite": bool(np.isfinite(full).all() and np.isfinite(subset).all() and np.isfinite(rev).all() and np.isfinite(repeat).all()),
                "native_risk_scale_max_abs": float(np.max(np.abs(full))),
            }
            invariance[conv]["passed"] = bool(
                invariance[conv]["all_finite"]
                and invariance[conv]["batch_subset_max_abs_diff"] <= tolerance
                and invariance[conv]["row_order_reversed_max_abs_diff"] <= tolerance
                and invariance[conv]["repeat_inference_max_abs_diff"] <= tolerance
            )
        smoke_results.append(
            {
                **spec,
                "status": "PASS" if all(v["passed"] for v in invariance.values()) else "FAIL",
                "invariance_and_reproducibility": invariance,
                "invariance_tolerance": tolerance,
                "worker_job_metadata": worker_meta.get("jobs", {}).get(name, {}),
            }
        )
    all_pass = all(item["status"] == "PASS" for item in smoke_results)
    payload = {
        "schema_version": "m8a-stage-a-smoke-v1",
        "date": M8A_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "status": "PASS" if all_pass else "FAIL",
        "synthetic_only": True,
        "no_outcomes_or_real_patient_records_in_smoke": True,
        "worker_resources": resources,
        "worker_metadata": worker_meta,
        "smoke_jobs": smoke_results,
        "invariance_tolerance": tolerance,
        "invariance_tolerance_definition": "continuous native risk/event-time output absolute difference <= 1e-3 (row-order reversal and repeated identical-batch calls expected exact; CPU transformer batch-length reduction-order drift allowed only within predeclared 1e-3 native risk units)",
        "note": "Bounded synthetic smoke tests only; no synthetic result enters model selection, distribution estimates, or scientific CV metrics.",
    }
    _atomic_write_json(smoke_path, payload)
    return payload
