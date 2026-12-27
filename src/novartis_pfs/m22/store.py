"""Checksum-verified private checkpoint store for M22."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .config import (
    M22_CHECKPOINT_SCHEMA,
    M22_IMPLEMENTATION_ROOT,
    M22_IMPLEMENTATION_VERSION,
    M22_SCRIPT_PATH,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)


class M22CheckpointError(RuntimeError):
    """Corrupt, stale, incompatible or tampered M22 checkpoint."""


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, compact_canonical_json(payload))


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_implementation_fingerprint(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files = sorted(list((root / M22_IMPLEMENTATION_ROOT).glob("*.py")) + [root / M22_SCRIPT_PATH])
    entries = {str(p.relative_to(root)): sha256_file(p) for p in files if p.is_file()}
    if not entries:
        raise M22CheckpointError("No M22 implementation files found")
    combined = sha256_text(compact_canonical_json(entries))
    return {"version": M22_IMPLEMENTATION_VERSION, "combined_sha256": combined, "files": entries}


class M22Store:
    def __init__(
        self,
        root: Path,
        fingerprint: str,
        config_sha: str,
        implementation_fingerprint: Mapping[str, Any],
    ) -> None:
        self.root = Path(root) / f"m22-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.implementation_fingerprint = dict(implementation_fingerprint)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m22-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "implementation_version": M22_IMPLEMENTATION_VERSION,
            "implementation_combined_sha256": implementation_fingerprint["combined_sha256"],
        }
        if self.manifest_path.is_file():
            if load_json(self.manifest_path) != expected:
                raise M22CheckpointError("Existing M22 experiment manifest mismatch/stale implementation")
        else:
            atomic_write_text(self.manifest_path, json.dumps(expected, indent=2, sort_keys=True) + "\n")

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{int(key[0])}_{int(key[1])}.json"

    def save_fold(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M22_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "implementation_combined_sha256": self.implementation_fingerprint["combined_sha256"],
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
            raise M22CheckpointError(f"M22 fold checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M22CheckpointError(f"M22 fold checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M22_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "implementation_combined_sha256": self.implementation_fingerprint["combined_sha256"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fp),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M22CheckpointError(f"M22 fold checkpoint identity mismatch {k}: {path.name}")
        return data
