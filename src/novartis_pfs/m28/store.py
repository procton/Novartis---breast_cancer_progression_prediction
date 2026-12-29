"""Checksummed private checkpoint storage for M28 (ignored artifacts/m28)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import M28_PRIVATE_ARTIFACTS_ROOT, canonical_json, compact_canonical_json, sha256_text

CHECKPOINT_SCHEMA = "m28-fold-checkpoint-v1"


class M28StoreError(RuntimeError):
    """Invalid or tampered private M28 checkpoint."""


def array_fingerprint(values: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if not bool(np.isfinite(arr).all()):
        raise M28StoreError("Cannot fingerprint non-finite array")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sorted_reference_fingerprint(values: Any) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M28StoreError("Cannot fingerprint empty/non-finite reference")
    return hashlib.sha256(np.ascontiguousarray(np.sort(arr), dtype="<f8").tobytes()).hexdigest()


class M28Store:
    def __init__(self, repo_root: str | Path = ".", *, config_sha: str, fingerprint: str, impl_sha: str, root_rel: str = M28_PRIVATE_ARTIFACTS_ROOT) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.root = self.repo_root / root_rel / f"m28-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_sha = str(config_sha)
        self.fingerprint = str(fingerprint)
        self.impl_sha = str(impl_sha)

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{int(key[0])}_{int(key[1])}.json"

    def reference_cache_path(self) -> Path:
        return self.root / "reference_teacher_predictions.json"

    def load_fold(self, key: tuple[int, int], *, split_fingerprint: str, train_membership_sha256: str, val_membership_sha256: str) -> dict[str, Any] | None:
        p = self.fold_path(key)
        if not p.is_file():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise M28StoreError(f"Corrupt M28 checkpoint JSON: {p.name}") from exc
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M28StoreError(f"M28 checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        actual = sha256_text(compact_canonical_json(base))
        if actual != payload["checkpoint_sha256"]:
            raise M28StoreError(f"M28 checkpoint checksum mismatch (tampered): {p.name}")
        expected = {
            "schema_version": CHECKPOINT_SCHEMA,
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
        for field, value in expected.items():
            if payload.get(field) != value:
                raise M28StoreError(f"M28 checkpoint identity mismatch ({field}): {p.name}")
        return payload

    def save_fold(self, key: tuple[int, int], payload: Mapping[str, Any]) -> Path:
        p = self.fold_path(key)
        body = dict(payload)
        body.pop("checkpoint_sha256", None)
        body.update({
            "schema_version": CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "status": "COMPLETE",
            "aggregate_only_no_patient_identifiers": False,
            "private_local_checkpoint_only": True,
        })
        body["checkpoint_sha256"] = sha256_text(compact_canonical_json(body))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(canonical_json(body), encoding="utf-8")
        tmp.replace(p)
        return p

    def save_reference_cache(self, payload: Mapping[str, Any]) -> Path:
        p = self.reference_cache_path()
        body = dict(payload)
        body["cache_sha256"] = sha256_text(compact_canonical_json(body))
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(canonical_json(body), encoding="utf-8")
        tmp.replace(p)
        return p

    def load_reference_cache(self, *, config_sha: str, fingerprint: str) -> dict[str, Any] | None:
        p = self.reference_cache_path()
        if not p.is_file():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        base = {k: v for k, v in payload.items() if k != "cache_sha256"}
        if sha256_text(compact_canonical_json(base)) != payload.get("cache_sha256"):
            raise M28StoreError("M28 reference cache checksum mismatch (tampered)")
        if payload.get("config_sha256") != config_sha or payload.get("experiment_fingerprint") != fingerprint:
            raise M28StoreError("M28 reference cache identity mismatch")
        return payload
