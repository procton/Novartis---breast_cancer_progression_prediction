"""Checksum-verified resumable private checkpoint store for M19."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .config import M19_CHECKPOINT_SCHEMA, compact_canonical_json, sha256_text


class M19CheckpointError(RuntimeError):
    """Corrupt, tampered or identity-mismatched M19 checkpoint."""


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(compact_canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class M19Store:
    """Private ignored artifacts store with checksummed fold checkpoints."""

    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m19-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m19-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
        }
        if self.manifest_path.is_file():
            if load_json(self.manifest_path) != expected:
                raise M19CheckpointError("Existing M19 experiment manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def _save(self, path: Path, base: dict[str, Any]) -> dict[str, Any]:
        digest = sha256_text(compact_canonical_json(base))
        full = {**base, "checkpoint_sha256": digest}
        _atomic_write_json(path, full)
        return full

    def _load(self, path: Path, expected: Mapping[str, Any]) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        data = load_json(path)
        if "checkpoint_sha256" not in data:
            raise M19CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M19CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for k, v in expected.items():
            if data.get(k) != v:
                raise M19CheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data

    def _path(self, kind: str, key: tuple[int, int], suffix: str = "json") -> Path:
        return self.root / f"{kind}_{key[0]}_{key[1]}.{suffix}"

    def load_kind(
        self,
        kind: str,
        schema_version: str,
        key: tuple[int, int],
        split_fp: str,
    ) -> dict[str, Any] | None:
        return self._load(
            self._path(kind, key),
            {
                "schema_version": schema_version,
                "experiment_fingerprint": self.fingerprint,
                "config_sha256": self.config_sha,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_kind(
        self,
        kind: str,
        schema_version: str,
        key: tuple[int, int],
        split_fp: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": schema_version,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self._path(kind, key), base)

    # Convenience typed accessors used by the campaign runner.
    def load_inner(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self.load_kind("inner_crossfit", "m19-inner-crossfit-v1", key, split_fp)

    def save_inner(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.save_kind("inner_crossfit", "m19-inner-crossfit-v1", key, split_fp, payload)

    def load_m19a(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self.load_kind("m19a_fold", "m19a-fold-checkpoint-v1", key, split_fp)

    def save_m19a(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.save_kind("m19a_fold", "m19a-fold-checkpoint-v1", key, split_fp, payload)

    def load_m19b(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self.load_kind("m19b_fold", "m19b-fold-checkpoint-v1", key, split_fp)

    def save_m19b(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.save_kind("m19b_fold", "m19b-fold-checkpoint-v1", key, split_fp, payload)
