"""Checksum-verified private resumable checkpoint storage for M16.1."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m16.config import canonical_json, sha256_text
from novartis_pfs.m16_1.config import M16_1_STARTING_CHECKPOINT


class M16_1CheckpointError(RuntimeError):
    """Corrupt or mismatched private M16.1 checkpoint."""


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


class M16_1Store:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m16_1-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m16-1-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "starting_checkpoint": M16_1_STARTING_CHECKPOINT,
        }
        if manifest_path.is_file():
            if load_json(manifest_path) != expected:
                raise M16_1CheckpointError("Existing M16.1 experiment manifest mismatch")
        else:
            atomic_write_json(manifest_path, expected)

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
            raise M16_1CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M16_1CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for key, value in expected.items():
            if data.get(key) != value:
                raise M16_1CheckpointError(f"Checkpoint identity mismatch {key}: {path.name}")
        return data

    def component_c_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"component_c_{key[0]}_{key[1]}.json"

    def load_component_c(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(self.component_c_path(key), {
            "schema_version": "m16-1-component-c-scenario-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
        })

    def save_component_c(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._save(self.component_c_path(key), {
            "schema_version": "m16-1-component-c-scenario-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
            **dict(payload),
        })

    def longitudinal_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"longitudinal_eb_{key[0]}_{key[1]}.json"

    def load_longitudinal(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(self.longitudinal_path(key), {
            "schema_version": "m16-1-longitudinal-independent-eb-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
        })

    def save_longitudinal(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._save(self.longitudinal_path(key), {
            "schema_version": "m16-1-longitudinal-independent-eb-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
            **dict(payload),
        })

    def candidate_path(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"candidate_{cid}_{key[0]}_{key[1]}.json"

    def load_candidate(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(self.candidate_path(cid, key), {
            "schema_version": "m16-1-candidate-fold-v1",
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
        })

    def save_candidate(self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._save(self.candidate_path(cid, key), {
            "schema_version": "m16-1-candidate-fold-v1",
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]), "split_fingerprint": split_fp,
            **dict(payload),
        })
