"""Atomic checksummed checkpoint storage under ignored artifacts/m30."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from novartis_pfs.m30.config import (
    M30_PRIVATE_ARTIFACTS_ROOT, canonical_json, compact_canonical_json,
    sha256_text,
)

CHECKPOINT_SCHEMA = "m30-fold-checkpoint-v1"
REFERENCE_CHECKPOINT_SCHEMA = "m30-reference-fold-checkpoint-v1"
WORKER_CACHE_SCHEMA = "m30-worker-cache-v1"


class M30StoreError(RuntimeError):
    """Invalid or tampered M30 private checkpoint."""


def array_fingerprint(values: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if not bool(np.isfinite(arr).all()):
        raise M30StoreError("Cannot fingerprint non-finite array")
    return __import__("hashlib").sha256(arr.tobytes()).hexdigest()


class M30Store:
    def __init__(
        self,
        repo_root: str | Path = ".",
        *,
        config_sha: str,
        fingerprint: str,
        impl_sha: str,
        root_rel: str = M30_PRIVATE_ARTIFACTS_ROOT,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.root = self.repo_root / root_rel / f"m30-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "folds").mkdir(parents=True, exist_ok=True)
        (self.root / "references").mkdir(parents=True, exist_ok=True)
        (self.root / "worker").mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self.config_sha = str(config_sha)
        self.fingerprint = str(fingerprint)
        self.impl_sha = str(impl_sha)

    def reference_path(self, key: tuple[int, int]) -> Path:
        return self.root / "references" / f"fold_{int(key[0])}_{int(key[1])}.json"

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / "folds" / f"fold_{int(key[0])}_{int(key[1])}.json"

    def worker_path(self, key: tuple[int, int]) -> tuple[Path, Path]:
        base = self.root / "worker" / f"worker_{int(key[0])}_{int(key[1])}"
        return base.with_suffix(".json"), base.with_suffix(".npz")

    def _write_json_atomic(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(canonical_json(payload), encoding="utf-8")
        tmp.replace(path)

    def save_reference(self, key: tuple[int, int], payload: Mapping[str, Any]) -> Path:
        body = dict(payload)
        body.pop("checkpoint_sha256", None)
        body.update({
            "schema_version": REFERENCE_CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "status": "COMPLETE",
            "aggregate_only_no_patient_identifiers": False,
            "private_local_checkpoint_only": True,
        })
        body["checkpoint_sha256"] = sha256_text(compact_canonical_json(body))
        p = self.reference_path(key)
        self._write_json_atomic(p, body)
        return p

    def load_reference(
        self, key: tuple[int, int], *, split_fingerprint: str,
        train_membership_sha256: str, val_membership_sha256: str,
    ) -> dict[str, Any] | None:
        p = self.reference_path(key)
        if not p.is_file():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M30StoreError(f"Reference checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != payload["checkpoint_sha256"]:
            raise M30StoreError(f"Reference checkpoint checksum mismatch (tampered): {p.name}")
        expected = {
            "schema_version": REFERENCE_CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fingerprint),
            "train_membership_sha256": str(train_membership_sha256),
            "val_membership_sha256": str(val_membership_sha256),
            "status": "COMPLETE",
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise M30StoreError(f"Reference checkpoint identity mismatch ({field}): {p.name}")
        return payload

    def save_fold(self, key: tuple[int, int], payload: Mapping[str, Any]) -> Path:
        body = dict(payload)
        body.pop("checkpoint_sha256", None)
        body.update({
            "schema_version": CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "status": "COMPLETE",
            "aggregate_only_no_patient_identifiers": False,
            "private_local_checkpoint_only": True,
        })
        body["checkpoint_sha256"] = sha256_text(compact_canonical_json(body))
        p = self.fold_path(key)
        self._write_json_atomic(p, body)
        return p

    def load_fold(
        self, key: tuple[int, int], *, split_fingerprint: str,
        train_membership_sha256: str, val_membership_sha256: str,
    ) -> dict[str, Any] | None:
        p = self.fold_path(key)
        if not p.is_file():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M30StoreError(f"Fold checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != payload["checkpoint_sha256"]:
            raise M30StoreError(f"Fold checkpoint checksum mismatch (tampered): {p.name}")
        expected = {
            "schema_version": CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fingerprint),
            "train_membership_sha256": str(train_membership_sha256),
            "val_membership_sha256": str(val_membership_sha256),
            "status": "COMPLETE",
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise M30StoreError(f"Fold checkpoint identity mismatch ({field}): {p.name}")
        return payload
