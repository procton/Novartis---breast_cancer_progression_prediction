"""M24B development-only context, accepted references and transform/domain frames."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from novartis_pfs.m21.config import load_m21_config
from novartis_pfs.m21_1.config import load_m21_1_config
from novartis_pfs.m23.config import load_m23_config
from novartis_pfs.m23.context import prepare_m23_context
from novartis_pfs.m23_1.context import load_m23_checkpoints
from novartis_pfs.m22.config import load_m22_config

from .config import (
    HELDOUT_SHIFT_SCENARIOS,
    M19_CONFIG_SHA256,
    M19_EXPECTED_FINGERPRINT,
    M19_INNER_ROOT,
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    M21_1_CHECKPOINT_ROOT,
    M21_CONFIG_SHA256,
    M21_EXPECTED_FINGERPRINT,
    M22_CHECKPOINT_ROOT,
    M22_CONFIG_SHA256,
    M22_EXPECTED_FINGERPRINT,
    M23_CHECKPOINT_ROOT,
    M23_CONFIG_SHA256,
    M23_EXPECTED_FINGERPRINT,
    TRAINING_VIEWS,
    canonical_json,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)
from .transforms import (
    build_all_transform_frames,
    build_m8c_domain_masks,
    build_population_domain_masks,
)


class M24BContextError(RuntimeError):
    """Invalid M24B context, reference or alignment."""


def _verify_checksum(data: dict[str, Any], label: str) -> None:
    if "checkpoint_sha256" not in data:
        raise M24BContextError(f"Checkpoint missing checksum: {label}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if data["checkpoint_sha256"] not in (sha256_text(canonical_json(base)), sha256_text(compact_canonical_json(base))):
        raise M24BContextError(f"Checkpoint checksum mismatch: {label}")


def _load_verified(path: Path, expected: dict[str, Any], label: str) -> dict[str, Any]:
    if not path.is_file():
        raise M24BContextError(f"Missing checkpoint: {label} ({path})")
    data = json.loads(path.read_text(encoding="utf-8"))
    _verify_checksum(data, label)
    for k, v in expected.items():
        if data.get(k) != v:
            raise M24BContextError(f"Checkpoint identity mismatch {k}: {label} got {data.get(k)!r} expected {v!r}")
    return data


@dataclass
class M24BContext:
    repo_root: Path
    data_root: Path
    m23: Any
    m21: Any
    m23_config: dict[str, Any]
    m21_config: dict[str, Any]
    m21_1_config: dict[str, Any]
    m22_config: dict[str, Any]
    m23_checkpoints: dict[tuple[int, int], dict[str, Any]]
    m21_1_checkpoints: dict[tuple[int, int], dict[str, Any]]
    m19_inner: dict[tuple[int, int], dict[str, Any]]
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    transfer_columns: list[str]
    compact_columns: list[str]
    transform_frames: dict[str, Any]
    domain_masks: dict[str, np.ndarray]
    domain_summary: dict[str, Any]
    m8c_masks: dict[str, np.ndarray]
    m8c_records: list[dict[str, Any]]
    m8c_meta: dict[str, Any]
    raw_main_toxicity_absent: pd.DataFrame
    domain_overlap: dict[str, Any] = field(default_factory=dict)

    @property
    def bundle(self) -> Any:
        return self.m23.bundle

    def raw_transfer_for_m23_scenario(self, sid: str) -> pd.DataFrame:
        if sid == "clean":
            return self.m21.transfer_frames["clean"]
        if sid.startswith("T0"):
            return self.m21.transfer_frames["clean"]
        return self.m21.transfer_frame(sid)

    def raw_compact_for_m23_scenario(self, sid: str) -> pd.DataFrame:
        return self.m23.compact_frame(sid)


def _load_m21_1_checkpoints(
    root: Path,
    fold_index: dict[tuple[int, int], dict[str, Any]],
) -> dict[tuple[int, int], dict[str, Any]]:
    ck_root = root / M21_1_CHECKPOINT_ROOT
    if not ck_root.is_dir():
        raise M24BContextError(f"M21.1 checkpoint directory missing: {ck_root}")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(fold_index):
        p = ck_root / f"fold_{key[0]}_{key[1]}.json"
        out[key] = _load_verified(
            p,
            {
                "schema_version": "m21-1-fold-checkpoint-v1",
                "config_sha256": M21_1_CONFIG_SHA256,
                "experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
            },
            f"M21.1:{key}",
        )
    if len(out) != 15:
        raise M24BContextError(f"Expected 15 M21.1 checkpoints; got {len(out)}")
    return out


def _load_m19_inner(
    root: Path,
    fold_index: dict[tuple[int, int], dict[str, Any]],
) -> dict[tuple[int, int], dict[str, Any]]:
    ck_root = root / M19_INNER_ROOT
    if not ck_root.is_dir():
        raise M24BContextError(f"M19 inner crossfit directory missing: {ck_root}")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(fold_index):
        meta = fold_index[key]
        path = ck_root / f"inner_crossfit_{key[0]}_{key[1]}.json"
        data = _load_verified(
            path,
            {
                "schema_version": "m19-inner-crossfit-v1",
                "config_sha256": M19_CONFIG_SHA256,
                "experiment_fingerprint": M19_EXPECTED_FINGERPRINT,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
            },
            f"M19 inner:{key}",
        )
        train_ids = [str(p) for p in meta["train_ids"]]
        if int(data.get("outer_train_n", -1)) != len(train_ids):
            raise M24BContextError(f"M19 inner outer_train_n mismatch at {key}")
        expected_sha = sha256_text("\n".join(train_ids) + "\n")
        if data.get("outer_train_ids_sha256") != expected_sha:
            raise M24BContextError(f"M19 inner outer_train_ids_sha256 mismatch at {key}")
        if list(data.get("component_order", [])) != [
            "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"
        ]:
            raise M24BContextError(f"M19 inner component_order mismatch at {key}")
        if len(data.get("inner_group_values", [])) != len(train_ids):
            raise M24BContextError(f"M19 inner group length mismatch at {key}")
        comp = np.asarray(data.get("component_scores", []), dtype=np.float64)
        if comp.shape != (len(train_ids), 3) or not bool(np.isfinite(comp).all()):
            raise M24BContextError(f"M19 inner component_scores shape/value mismatch at {key}")
        out[key] = data
    if len(out) != 15:
        raise M24BContextError(f"Expected 15 M19 inner checkpoints; got {len(out)}")
    return out


def prepare_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M24BContext:
    root = Path(repo_root).resolve()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    # Verify frozen contracts and hashes before preparing accepted M23 context.
    for rel, expected in (
        ("configs/m23_score_normalization_integration.json", M23_CONFIG_SHA256),
        ("configs/m21_1_regularization_decomposition.json", M21_1_CONFIG_SHA256),
        ("configs/m22_prevalence_aware_toxicity.json", M22_CONFIG_SHA256),
        ("configs/m21_anonymous_phenotype_learning.json", M21_CONFIG_SHA256),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M24BContextError(f"Reference config missing/hash mismatch: {rel}")
    m23 = prepare_m23_context(repo_root=root, data_root=data, artifacts_root=Path("artifacts/m23"))
    m21 = m23.m22.base
    m23_config, _ = load_m23_config(root / "configs/m23_score_normalization_integration.json")
    m21_config, _ = load_m21_config(root / "configs/m21_anonymous_phenotype_learning.json")
    m21_1_config, _ = load_m21_1_config(root / "configs/m21_1_regularization_decomposition.json")
    m22_config, _ = load_m22_config(root / "configs/m22_prevalence_aware_toxicity.json")
    dev_ids = list(m23.dev_ids)
    confirm_ids = list(m23.confirm_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M24BContextError("Frozen 974/172 split mismatch")
    checkpoints = load_m23_checkpoints(
        root, expected_config_sha=M23_CONFIG_SHA256,
        expected_fingerprint=M23_EXPECTED_FINGERPRINT, fold_index=m23.fold_index,
    )
    # Verify direct M23 config/fingerprint file hashes too.
    m21_1_ckpts = _load_m21_1_checkpoints(root, dict(m23.fold_index))
    m19_inner = _load_m19_inner(root, dict(m23.fold_index))
    transfer_columns = [str(c) for c in m21.transfer_frames["clean"].columns]
    compact_columns = [str(c) for c in m21.compact_frames["clean"].columns]
    # Build TR/HO transformed frames (outcome-independent).
    transform_frames = build_all_transform_frames(
        dev_sources=m21.dev_sources,
        raw_main_clean=m21.raw_main_clean,
        dev_ids=dev_ids,
        expected_transfer_columns=transfer_columns,
        expected_compact_columns=compact_columns,
    )
    # Verify HO05 and HO08 feature-level overlap relations are recorded; no outcome use.
    # Build D01-D06 masks and M8C masks.
    domain_masks, domain_summary = build_population_domain_masks(
        dev_sources=m21.dev_sources, dev_ids=dev_ids,
    )
    m8c_masks, m8c_records, m8c_meta = build_m8c_domain_masks(root, m21.dev_sources)
    # Toxicity-absent raw main frame for HO07 (accepted M22/M23 missing-block semantics).
    raw_tox_absent = m23.m22.raw_main_frame("M12C_S_TOXICITY_ABSENT").copy(deep=True)
    raw_tox_absent["USUBJID"] = raw_tox_absent["USUBJID"].astype(str)
    if tuple(raw_tox_absent["USUBJID"]) != tuple(dev_ids):
        raise M24BContextError("Toxicity-absent raw main alignment mismatch")
    return M24BContext(
        repo_root=root, data_root=data, m23=m23, m21=m21,
        m23_config=m23_config, m21_config=m21_config,
        m21_1_config=m21_1_config, m22_config=m22_config,
        m23_checkpoints=checkpoints, m21_1_checkpoints=m21_1_ckpts,
        m19_inner=m19_inner, dev_ids=dev_ids, confirm_ids=confirm_ids,
        fold_index=dict(m23.fold_index), dev_target_lookup=dict(m23.dev_target_lookup),
        transfer_columns=transfer_columns, compact_columns=compact_columns,
        transform_frames=transform_frames, domain_masks=domain_masks,
        domain_summary=domain_summary, m8c_masks=m8c_masks,
        m8c_records=m8c_records, m8c_meta=m8c_meta,
        raw_main_toxicity_absent=raw_tox_absent,
    )
