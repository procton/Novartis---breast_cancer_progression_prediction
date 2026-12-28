"""Checksum-verified private M24B fold checkpoint store."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .config import M24B_IMPLEMENTATION_VERSION, compact_canonical_json, sha256_file, sha256_text


class M24BStoreError(RuntimeError):
    """Invalid/stale/tampered M24B checkpoint or implementation."""


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def compute_implementation_fingerprint(repo_root: str | Path) -> dict[str, Any]:
    """Hash fold-critical implementation modules.

    Analysis/reporting-only modules are intentionally excluded so report
    regeneration from checksum-verified fold checkpoints does not require
    refitting when only reporting code changes. Fold checkpoints still bind the
    exact configuration hash, split fingerprint and fold-critical code hashes.
    """
    root = Path(repo_root).resolve()
    fold_critical = [
        "src/novartis_pfs/m24b/__init__.py",
        "src/novartis_pfs/m24b/config.py",
        "src/novartis_pfs/m24b/context.py",
        "src/novartis_pfs/m24b/transforms.py",
        "src/novartis_pfs/m24b/objectives.py",
        "src/novartis_pfs/m24b/folds.py",
        "src/novartis_pfs/m24b/store.py",
        "src/novartis_pfs/m24b/verification.py",
    ]
    entries = {rel: sha256_file(root / rel) for rel in fold_critical if (root / rel).is_file()}
    return {
        "version": M24B_IMPLEMENTATION_VERSION,
        "combined_sha256": sha256_text(compact_canonical_json(entries)),
        "files": entries,
        "scope": "fold_critical_fit_transform_objective_store_modules",
    }


class M24BStore:
    def __init__(
        self,
        root: Path,
        fingerprint: str,
        config_sha: str,
        implementation_fingerprint: Mapping[str, Any],
    ) -> None:
        self.root = Path(root) / f"m24b-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.implementation_fingerprint = dict(implementation_fingerprint)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m24b-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "implementation_version": M24B_IMPLEMENTATION_VERSION,
            "implementation_combined_sha256": implementation_fingerprint["combined_sha256"],
        }
        if self.manifest_path.is_file():
            if json.loads(self.manifest_path.read_text(encoding="utf-8")) != expected:
                raise M24BStoreError("Existing M24B experiment manifest mismatch/stale implementation")
        else:
            atomic_write_text(self.manifest_path, json.dumps(expected, indent=2, sort_keys=True) + "\n")

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{int(key[0])}_{int(key[1])}.json"

    def save_fold(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m24b-fold-checkpoint-v1",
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
        atomic_write_text(self.fold_path(key), compact_canonical_json(full))
        return full

    def load_fold(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        p = self.fold_path(key)
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        if "checkpoint_sha256" not in data:
            raise M24BStoreError(f"M24B checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M24BStoreError(f"M24B checkpoint checksum mismatch: {p.name}")
        expected = {
            "schema_version": "m24b-fold-checkpoint-v1",
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha,
            "implementation_combined_sha256": self.implementation_fingerprint["combined_sha256"],
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(split_fp),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M24BStoreError(f"M24B checkpoint identity mismatch {k}: {p.name}")
        return data
