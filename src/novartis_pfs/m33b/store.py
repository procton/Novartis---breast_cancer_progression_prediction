"""Private resumable M33B checkpoints under ignored artifacts/m33b."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .config import atomic_write_json, compact_canonical_json, sha256_text


class M33BStoreError(RuntimeError):
    """Invalid or corrupted private M33B checkpoint."""


class M33BStore:
    def __init__(self, repo_root: str | Path, *, config_sha256: str, fingerprint: str, implementation_sha256: str):
        self.root = Path(repo_root).resolve() / "artifacts/m33b" / f"m33b-{fingerprint}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_sha256 = str(config_sha256)
        self.fingerprint = str(fingerprint)
        self.implementation_sha256 = str(implementation_sha256)

    def _checksum(self, payload: Mapping[str, Any]) -> str:
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        return sha256_text(compact_canonical_json(base))

    def write_json(self, rel: str, payload: Mapping[str, Any]) -> Path:
        p = self.root / rel
        body = dict(payload)
        body["checkpoint_sha256"] = self._checksum(body)
        atomic_write_json(p, body)
        return p

    def read_json(self, rel: str) -> dict[str, Any] | None:
        p = self.root / rel
        if not p.is_file():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise M33BStoreError(f"Corrupt JSON checkpoint {rel}: {exc}") from exc
        if not isinstance(payload, dict) or "checkpoint_sha256" not in payload:
            raise M33BStoreError(f"Checkpoint missing checksum: {rel}")
        expected = self._checksum(payload)
        if payload["checkpoint_sha256"] != expected:
            raise M33BStoreError(f"Checkpoint checksum mismatch: {rel}")
        if payload.get("config_sha256") != self.config_sha256:
            raise M33BStoreError(f"Checkpoint config SHA mismatch: {rel}")
        if payload.get("experiment_fingerprint") != self.fingerprint:
            raise M33BStoreError(f"Checkpoint experiment fingerprint mismatch: {rel}")
        return payload

    def path(self, rel: str) -> Path:
        return self.root / rel
