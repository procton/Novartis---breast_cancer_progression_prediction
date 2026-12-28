"""M23 frozen development context extending the accepted M22 context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from novartis_pfs.m22.config import M22_CONFIG_PATH
from novartis_pfs.m22.context import M22Context, inner_folds_for_key as m22_inner_folds_for_key, prepare_m22_context

from .config import M23_CONFIG_PATH, M23_STARTING_CHECKPOINT, config_fingerprint, load_m23_config


class M23ContextError(RuntimeError):
    """Invalid M23 context or frozen split alignment."""


@dataclass
class M23Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    m22: M22Context
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    dev_target_lookup: dict[str, tuple[int, float]]
    bundle: Any
    contract: Any
    raw_main_clean: Any
    raw_main_frames: dict[str, Any]
    compact_frames: dict[str, Any]
    compact_blocks: dict[str, str]
    scenario_metadata: dict[str, dict[str, Any]]

    def compact_frame(self, sid: str):
        return self.m22.compact_frame(sid)

    def raw_main_frame(self, sid: str):
        return self.m22.raw_main_frame(sid)

    def baseline_covariates(self, sid: str):
        return self.m22.baseline_covariates(sid)

    def subset_raw_main(self, sid: str, ids: list[str]):
        return self.m22.subset_raw_main(sid, ids)

    def subset_compact(self, sid: str, ids: list[str]):
        return self.m22.subset_compact(sid, ids)

    def slice_raw(self, frame: Any, ids: list[str]):
        return self.m22.slice_raw(frame, ids)

    def transfer_frame(self, sid: str):
        return self.m22.base.transfer_frame(sid)


def prepare_m23_context(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M23_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m23",
) -> M23Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m23_config(cfg_path)
    if config.get("starting_checkpoint") != M23_STARTING_CHECKPOINT:
        raise M23ContextError("M23 starting checkpoint mismatch")
    fingerprint = config_fingerprint(config_sha, M23_STARTING_CHECKPOINT)
    validation = config["validation"]
    from .config import sha256_file
    for pkey, hkey in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / validation[pkey]
        if not p.is_file() or sha256_file(p) != validation[hkey]:
            raise M23ContextError(f"Frozen M3 file missing/hash mismatch: {validation[pkey]}")
    # The accepted M22 context supplies the frozen M3 folds, accepted raw frames
    # and all 36 scenario definitions. M23 never edits that historical config.
    m22 = prepare_m22_context(
        repo_root=root,
        config_path=root / M22_CONFIG_PATH,
        data_root=Path(data_root),
        artifacts_root=Path(artifacts_root),
    )
    dev_ids = list(m22.dev_ids)
    confirm_ids = list(m22.confirm_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M23ContextError("Frozen 974/172 development/confirmation split mismatch")
    return M23Context(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / data_root,
        artifacts_root=Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / Path(artifacts_root),
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        m22=m22,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        fold_index=m22.fold_index,
        dev_target_lookup=m22.dev_target_lookup,
        bundle=m22.bundle,
        contract=m22.contract,
        raw_main_clean=m22.raw_main_clean,
        raw_main_frames=m22.raw_main_frames,
        compact_frames=m22.compact_frames,
        compact_blocks=m22.compact_blocks,
        scenario_metadata=m22.scenario_metadata,
    )


def inner_folds_for_key(context: M23Context, key: tuple[int, int]) -> list[dict[str, Any]]:
    return m22_inner_folds_for_key(context.m22, key)
