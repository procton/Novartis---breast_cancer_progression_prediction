"""Checksum-verified private resumable checkpoint storage for M16."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m16.config import (
    M16_STARTING_CHECKPOINT,
    canonical_json,
    sha256_text,
)


class M16CheckpointError(RuntimeError):
    """Corrupt or mismatched private M16 checkpoint."""


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class M16Store:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m16-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m16-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "starting_checkpoint": M16_STARTING_CHECKPOINT,
        }
        if self.manifest_path.is_file():
            if load_json(self.manifest_path) != expected:
                raise M16CheckpointError("Existing M16 experiment manifest mismatch")
        else:
            atomic_write_json(self.manifest_path, expected)

    def _save(self, path: Path, base: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(base)
        checksum = sha256_text(canonical_json(payload))
        full = {**payload, "checkpoint_sha256": checksum}
        atomic_write_json(path, full)
        return full

    def _load(self, path: Path, expected: Mapping[str, Any]) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        data = load_json(path)
        if "checkpoint_sha256" not in data:
            raise M16CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M16CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for key, value in expected.items():
            if data.get(key) != value:
                raise M16CheckpointError(f"Checkpoint identity mismatch {key}: {path.name}")
        return data

    def reconstruction_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"stage_c_reconstruction_{key[0]}_{key[1]}.json"

    def load_reconstruction(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.reconstruction_path(key),
            {
                "schema_version": "m16-stage-c-reconstruction-fold-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_reconstruction(
        self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        base = {
            "schema_version": "m16-stage-c-reconstruction-fold-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.reconstruction_path(key), base)

    def fold_survival_path(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{cid}_{key[0]}_{key[1]}.json"

    def load_fold_survival(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.fold_survival_path(cid, key),
            {
                "schema_version": "m16-fold-survival-checkpoint-v1",
                "experiment_fingerprint": self.fingerprint,
                "candidate_id": cid,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_fold_survival(
        self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        base = {
            "schema_version": "m16-fold-survival-checkpoint-v1",
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.fold_survival_path(cid, key), base)
