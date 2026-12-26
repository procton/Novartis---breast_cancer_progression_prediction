"""Checksum-verified, incremental private checkpoint store for M18."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping


class M18CheckpointError(RuntimeError):
    """Invalid, missing or mismatched M18 checkpoint."""


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


class M18CheckpointStore:
    """Atomically persist/load checksum-verified private JSON checkpoints."""

    SCHEMA = "m18-private-checkpoint-v1"

    def __init__(self, root: Path | str, fingerprint: str, config_sha256: str) -> None:
        self.root = Path(root) / str(fingerprint)
        self.fingerprint = str(fingerprint)
        self.config_sha256 = str(config_sha256)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits: list[str] = []
        self.misses: list[str] = []

    def path(self, name: str) -> Path:
        if "/" in name or "\\" in name or name.startswith("."):
            raise M18CheckpointError(f"Invalid checkpoint name: {name}")
        return self.root / f"{name}.json"

    def save(self, name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": self.SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "config_sha256": self.config_sha256,
            "name": name,
            "payload": payload,
        }
        checksum = hashlib.sha256(_canonical(base).encode("utf-8")).hexdigest()
        record = {**base, "checkpoint_sha256": checksum}
        path = self.path(name)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        return record

    def load(self, name: str, *, validate_payload: bool = True) -> dict[str, Any] | None:
        path = self.path(name)
        if not path.is_file():
            self.misses.append(name)
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise M18CheckpointError(f"Corrupt checkpoint JSON {name}: {exc}") from exc
        if record.get("schema_version") != self.SCHEMA:
            raise M18CheckpointError(f"Checkpoint schema mismatch: {name}")
        if record.get("experiment_fingerprint") != self.fingerprint:
            raise M18CheckpointError(f"Checkpoint fingerprint mismatch: {name}")
        if record.get("config_sha256") != self.config_sha256:
            raise M18CheckpointError(f"Checkpoint config hash mismatch: {name}")
        base = {k: v for k, v in record.items() if k != "checkpoint_sha256"}
        checksum = hashlib.sha256(_canonical(base).encode("utf-8")).hexdigest()
        if checksum != record.get("checkpoint_sha256"):
            raise M18CheckpointError(f"Checkpoint checksum mismatch: {name}")
        self.hits.append(name)
        return record

    def existing_count(self) -> int:
        return len(list(self.root.glob("*.json")))
