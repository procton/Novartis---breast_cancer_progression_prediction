"""Checksum-verified private checkpoint store for M21."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .config import M21_CHECKPOINT_SCHEMA, compact_canonical_json, sha256_text


class M21CheckpointError(RuntimeError):
    """Corrupt, stale or tampered M21 checkpoint."""


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, compact_canonical_json(payload))


class M21Store:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m21-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m21-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "implementation_version": "m21-anonymous-phenotype-learning-v1",
        }
        if self.manifest_path.is_file():
            existing = load_json(self.manifest_path)
            if existing != expected:
                raise M21CheckpointError("Existing M21 experiment manifest mismatch")
        else:
            atomic_write_text(self.manifest_path, json.dumps(expected, indent=2, sort_keys=True) + "\n")

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{int(key[0])}_{int(key[1])}.json"

    def save_fold(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M21_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fp),
            **dict(payload),
        }
        digest = sha256_text(compact_canonical_json(base))
        full = {**base, "checkpoint_sha256": digest}
        atomic_write_json(self.fold_path(key), full)
        return full

    def load_fold(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        path = self.fold_path(key)
        if not path.is_file():
            return None
        data = load_json(path)
        if "checkpoint_sha256" not in data:
            raise M21CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M21CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M21_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fp),
        }
        for key_name, value in expected.items():
            if data.get(key_name) != value:
                raise M21CheckpointError(f"Checkpoint identity mismatch {key_name}: {path.name}")
        return data
