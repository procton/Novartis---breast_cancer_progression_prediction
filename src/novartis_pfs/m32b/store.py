"""Atomic checksum-protected M32B checkpoint storage under ignored artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .config import M32B_PRIVATE_ARTIFACTS_ROOT, canonical_json, compact_canonical_json, sha256_text

FOLD_CHECKPOINT_SCHEMA = "m32b-fold-checkpoint-v1"


class M32BStoreError(RuntimeError):
    """Invalid, missing-identity or tampered M32B checkpoint."""


def jsonable(value: Any) -> Any:
    import numpy as np

    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise M32BStoreError("Non-finite value in checkpoint payload")
        return value
    return value


class M32BStore:
    def __init__(self, repo_root: str | Path, *, config_sha: str, fingerprint: str, impl_sha: str,
                 root_rel: str = M32B_PRIVATE_ARTIFACTS_ROOT) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.root = self.repo_root / root_rel / f"m32b-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "folds").mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self.config_sha = str(config_sha)
        self.fingerprint = str(fingerprint)
        self.impl_sha = str(impl_sha)

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / "folds" / f"fold_{int(key[0])}_{int(key[1])}.json"

    def save_fold(self, key: tuple[int, int], payload: Mapping[str, Any]) -> Path:
        body = jsonable(dict(payload))
        body.pop("checkpoint_sha256", None)
        body.update({
            "schema_version": FOLD_CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "status": "COMPLETE",
            "private_local_checkpoint_only": True,
            "aggregate_only_no_patient_identifiers": False,
        })
        body = json.loads(canonical_json(body))
        without = {k: v for k, v in body.items() if k != "checkpoint_sha256"}
        body["checkpoint_sha256"] = sha256_text(compact_canonical_json(without))
        p = self.fold_path(key)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(canonical_json(body), encoding="utf-8")
        tmp.replace(p)
        return p

    def load_fold(self, key: tuple[int, int], *, split_fingerprint: str,
                  train_membership_sha256: str, val_membership_sha256: str) -> dict[str, Any] | None:
        p = self.fold_path(key)
        if not p.is_file():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M32BStoreError(f"Fold checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != payload["checkpoint_sha256"]:
            raise M32BStoreError(f"Fold checkpoint checksum mismatch: {p.name}")
        expected = {
            "schema_version": FOLD_CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fingerprint),
            "train_membership_sha256": str(train_membership_sha256),
            "val_membership_sha256": str(val_membership_sha256),
            "status": "COMPLETE",
        }
        for field, val in expected.items():
            if payload.get(field) != val:
                raise M32BStoreError(f"Fold checkpoint identity mismatch ({field}): {p.name}")
        return payload
