"""Checksummed deterministic private checkpoint storage for M27A (ignored artifacts/m27a)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .config import (
    M27A_PRIVATE_ARTIFACTS_ROOT,
    canonical_json,
    compact_canonical_json,
    sha256_text,
)

CHECKPOINT_SCHEMA = "m27a-checkpoint-v1"


class M27AStoreError(RuntimeError):
    """Missing, corrupted, mismatched or tampered M27A checkpoint."""


class M27AStore:
    def __init__(
        self,
        repo_root: str | Path,
        *,
        config_sha256: str,
        canonical_config_sha256: str,
        experiment_fingerprint_value: str,
        implementation_combined_sha256: str,
        root_rel: str = M27A_PRIVATE_ARTIFACTS_ROOT,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.root = self.repo_root / root_rel / f"m27a-{implementation_combined_sha256[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = {
            "config_file_sha256": str(config_sha256),
            "config_canonical_sha256": str(canonical_config_sha256),
            "experiment_fingerprint": str(experiment_fingerprint_value),
            "implementation_combined_sha256": str(implementation_combined_sha256),
        }

    def path_for(self, name: str) -> Path:
        safe = name.replace("\\", "/")
        if safe.startswith("/") or ".." in safe.split("/") or not safe:
            raise M27AStoreError(f"unsafe checkpoint name: {name!r}")
        return self.root / f"{safe}.json"

    def save(self, name: str, payload: Any) -> Path:
        body = {
            "schema_version": CHECKPOINT_SCHEMA,
            **self.identity,
            "payload": payload,
        }
        digest = sha256_text(compact_canonical_json(body))
        envelope = {
            "schema_version": CHECKPOINT_SCHEMA,
            **self.identity,
            "payload": payload,
            "checkpoint_sha256": digest,
        }
        p = self.path_for(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(canonical_json(envelope), encoding="utf-8")
        tmp.replace(p)
        return p

    def load(self, name: str) -> dict[str, Any] | None:
        p = self.path_for(name)
        if not p.is_file():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise M27AStoreError(f"invalid checkpoint JSON: {p.name}") from exc
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M27AStoreError(f"checkpoint missing checksum: {p.name}")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        actual = sha256_text(compact_canonical_json(base))
        if actual != payload["checkpoint_sha256"]:
            raise M27AStoreError(f"checkpoint checksum mismatch (tampered): {p.name}")
        for key, expected in self.identity.items():
            if payload.get(key) != expected:
                raise M27AStoreError(f"checkpoint identity mismatch ({key}): {p.name}")
        if payload.get("schema_version") != CHECKPOINT_SCHEMA:
            raise M27AStoreError(f"checkpoint schema mismatch: {p.name}")
        return payload

    def exists(self, name: str) -> bool:
        return self.path_for(name).is_file()

    def write_private_json(self, name: str, payload: Any) -> Path:
        # Same integrity envelope but arbitrary relative filename; no .json suffix appended twice.
        safe = name.replace("\\", "/")
        if safe.startswith("/") or ".." in safe.split("/") or not safe:
            raise M27AStoreError(f"unsafe private name: {name!r}")
        p = self.root / (safe if safe.endswith(".json") else safe + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        body = {"schema_version": CHECKPOINT_SCHEMA, **self.identity, "payload": payload}
        digest = sha256_text(compact_canonical_json(body))
        envelope = {**body, "checkpoint_sha256": digest}
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(canonical_json(envelope), encoding="utf-8")
        tmp.replace(p)
        return p

    def manifest(self) -> dict[str, Any]:
        files = []
        for p in sorted(self.root.rglob("*.json")):
            files.append(
                {
                    "relative_path": p.relative_to(self.repo_root).as_posix(),
                    "size_bytes": p.stat().st_size,
                    "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest(),
                }
            )
        return {
            "schema_version": "m27a-private-checkpoint-manifest-v1",
            "private_root": self.root.relative_to(self.repo_root).as_posix(),
            **self.identity,
            "checkpoint_count": len(files),
            "files": files,
        }
