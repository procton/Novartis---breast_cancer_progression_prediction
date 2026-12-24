from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path

import pytest

from novartis_pfs.m8b.config import load_m8b_config
from novartis_pfs.m8b.runtime import (
    M8BRuntimeError,
    prepare_model_asset_workspace,
    resolve_model_source_root,
    resolve_model_workspace_root,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8b_gpu_research.json"


def _small_locked_config() -> tuple[dict, dict[str, bytes]]:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    cfg = copy.deepcopy(cfg)
    payloads = {
        "model.safetensors": b"m8b1c synthetic mitra checkpoint payload",
        "config.json": b'{"m8b1c_synthetic": true}',
        "tabicl-regressor-v2-20260212.ckpt": b"m8b1c synthetic tabicl checkpoint payload",
    }
    pins = cfg["asset_pins"]
    pins["mitra_v2"]["checkpoint_filename"] = "model.safetensors"
    pins["mitra_v2"]["checkpoint_size_bytes"] = len(payloads["model.safetensors"])
    pins["mitra_v2"]["checkpoint_sha256"] = hashlib.sha256(payloads["model.safetensors"]).hexdigest()
    pins["mitra_v2"]["config_filename"] = "config.json"
    pins["mitra_v2"]["config_size_bytes"] = len(payloads["config.json"])
    pins["mitra_v2"]["config_sha256"] = hashlib.sha256(payloads["config.json"]).hexdigest()
    pins["tabicl_v2"]["checkpoint_filename"] = "tabicl-regressor-v2-20260212.ckpt"
    pins["tabicl_v2"]["checkpoint_size_bytes"] = len(payloads["tabicl-regressor-v2-20260212.ckpt"])
    pins["tabicl_v2"]["checkpoint_sha256"] = hashlib.sha256(payloads["tabicl-regressor-v2-20260212.ckpt"]).hexdigest()
    return cfg, payloads


def _write_layout(source: Path, layout: str, payloads: dict[str, bytes]) -> dict[str, Path]:
    source.mkdir(parents=True, exist_ok=True)
    if layout == "flattened":
        targets = {name: source / name for name in payloads}
    elif layout == "nested_arbitrary":
        targets = {
            "model.safetensors": source / "a" / "b" / "model.safetensors",
            "config.json": source / "c" / "config.json",
            "tabicl-regressor-v2-20260212.ckpt": source / "d" / "e" / "tabicl-regressor-v2-20260212.ckpt",
        }
    elif layout == "nested_canonical":
        targets = {
            "model.safetensors": source / "mitra-v2" / "model.safetensors",
            "config.json": source / "mitra-v2" / "config.json",
            "tabicl-regressor-v2-20260212.ckpt": source / "tabicl-v2" / "tabicl-regressor-v2-20260212.ckpt",
        }
    else:
        raise ValueError(layout)
    for name, path in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[name])
    return targets


def _dest_paths(workspace: Path) -> list[Path]:
    return [
        workspace / "mitra-v2" / "model.safetensors",
        workspace / "mitra-v2" / "config.json",
        workspace / "tabicl-v2" / "tabicl-regressor-v2-20260212.ckpt",
    ]


@pytest.mark.parametrize("layout", ["flattened", "nested_arbitrary", "nested_canonical"])
def test_prepare_model_asset_workspace_supported_source_layouts(tmp_path: Path, layout: str) -> None:
    cfg, payloads = _small_locked_config()
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    written = _write_layout(source, layout, payloads)
    # Blocked-family file present in source must never be discovered for execution or linked.
    (source / "tabpfn-v3.5-20260909.safetensors").write_bytes(b"blocked synthetic file")
    source_before = {p.relative_to(source).as_posix(): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(source.rglob("*")) if p.is_file()}

    result = prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    assert result["status"] == "PASS"
    assert result["resolution_method"] == "recursive_verified_sha256_size_canonical_symlink_workspace"
    assert result["source_root"] == str(source.resolve())
    assert result["workspace_root"] == str(workspace.resolve())
    assert result["model_root"] == str(workspace.resolve())
    assert result["file_count"] == 3 and result["all_verified"] is True
    assert result["symlink_only"] is True and result["source_directory_modified"] is False
    assert result["blocked_model_assets_discovered_or_loaded"] is False
    assert result["created_symlink_count"] == 3 and result["reused_verified_symlink_count"] == 0
    assert len(result["files"]) == 3
    assert [item["destination_relative_path"] for item in result["files"]] == [
        "mitra-v2/config.json",
        "mitra-v2/model.safetensors",
        "tabicl-v2/tabicl-regressor-v2-20260212.ckpt",
    ]
    expected_sources = {
        "mitra-v2/model.safetensors": written["model.safetensors"],
        "mitra-v2/config.json": written["config.json"],
        "tabicl-v2/tabicl-regressor-v2-20260212.ckpt": written["tabicl-regressor-v2-20260212.ckpt"],
    }
    for item in result["files"]:
        dest = Path(item["destination_path"])
        assert dest.is_symlink()
        assert dest.parent == workspace / dest.parent.name
        assert dest.resolve() == expected_sources[item["destination_relative_path"]].resolve()
        assert item["symlink"] is True and item["verified"] is True and item["action"] == "created_symlink"
        assert item["size_bytes"] == len(payloads[dest.name])
        assert item["sha256"] == hashlib.sha256(payloads[dest.name]).hexdigest()
        assert os.readlink(dest) == str(expected_sources[item["destination_relative_path"]].resolve())
    assert all(p.is_symlink() for p in _dest_paths(workspace))
    # Source directory strictly unmodified and no duplicate regular model copies in workspace.
    source_after = {p.relative_to(source).as_posix(): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(source.rglob("*")) if p.is_file()}
    assert source_after == source_before
    assert all(p.is_symlink() for p in workspace.rglob("*") if p.is_file())


def test_prepare_model_asset_workspace_rejects_missing_invalid_and_ambiguous(tmp_path: Path) -> None:
    cfg, payloads = _small_locked_config()
    source = tmp_path / "source"
    _write_layout(source, "nested_canonical", payloads)
    workspace = tmp_path / "workspace"

    # Missing asset.
    cfg_name = source / "mitra-v2" / "config.json"
    saved = cfg_name.read_bytes()
    cfg_name.unlink()
    with pytest.raises(M8BRuntimeError, match="Missing approved model file 'config.json'"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    cfg_name.write_bytes(saved)

    # Incorrect size.
    model_path = source / "mitra-v2" / "model.safetensors"
    saved_model = model_path.read_bytes()
    model_path.write_bytes(saved_model + b"x")
    with pytest.raises(M8BRuntimeError, match="Invalid approved model file candidate.*size mismatch"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    model_path.write_bytes(saved_model)

    # Incorrect SHA-256 at same size.
    wrong_same_size = bytes([saved_model[0] ^ 0xFF]) + saved_model[1:]
    assert len(wrong_same_size) == len(saved_model)
    model_path.write_bytes(wrong_same_size)
    with pytest.raises(M8BRuntimeError, match="Invalid approved model file candidate.*SHA-256 mismatch"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    model_path.write_bytes(saved_model)

    # Ambiguous duplicate matching files.
    duplicate = source / "duplicate" / "model.safetensors"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_bytes(saved_model)
    with pytest.raises(M8BRuntimeError, match="Ambiguous approved model asset 'model.safetensors'"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    duplicate.unlink()


def test_prepare_model_asset_workspace_repeated_execution_conflicts_and_overlaps(tmp_path: Path) -> None:
    cfg, payloads = _small_locked_config()
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    written = _write_layout(source, "flattened", payloads)

    first = prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    assert first["created_symlink_count"] == 3 and first["reused_verified_symlink_count"] == 0
    second = prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=workspace)
    assert second["status"] == "PASS" and second["file_count"] == 3
    assert second["created_symlink_count"] == 0 and second["reused_verified_symlink_count"] == 3
    assert all(item["action"] == "reused_verified_symlink" and item["verified"] is True for item in second["files"])
    assert all(p.is_symlink() and p.resolve().is_file() for p in _dest_paths(workspace))

    # Conflicting symbolic link pointing to a different (even valid-looking) destination.
    conflict_source = tmp_path / "conflict_workspace_source"
    conflict_ws = tmp_path / "conflict_workspace"
    decoy = tmp_path / "decoy.bin"
    decoy.write_bytes(written["model.safetensors"].read_bytes())
    (conflict_ws / "mitra-v2").mkdir(parents=True)
    (conflict_ws / "mitra-v2" / "model.safetensors").symlink_to(decoy)
    with pytest.raises(M8BRuntimeError, match="Conflicting symbolic link"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=conflict_ws)

    # Broken symbolic link conflict.
    broken_ws = tmp_path / "broken_workspace"
    (broken_ws / "mitra-v2").mkdir(parents=True)
    (broken_ws / "mitra-v2" / "model.safetensors").symlink_to(tmp_path / "missing-target")
    with pytest.raises(M8BRuntimeError, match="Conflicting symbolic link"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=broken_ws)

    # Conflicting regular destination file must never be overwritten.
    regular_ws = tmp_path / "regular_workspace"
    (regular_ws / "mitra-v2").mkdir(parents=True)
    (regular_ws / "mitra-v2" / "model.safetensors").write_bytes(written["model.safetensors"].read_bytes())
    with pytest.raises(M8BRuntimeError, match="Conflicting destination path"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=regular_ws)
    assert not (regular_ws / "mitra-v2" / "model.safetensors").is_symlink()
    assert (regular_ws / "mitra-v2" / "model.safetensors").read_bytes() == written["model.safetensors"].read_bytes()

    # Workspace overlapping read-only source is rejected.
    with pytest.raises(M8BRuntimeError, match="must not overlap the read-only model source"):
        prepare_model_asset_workspace(config=cfg, source_root=source, workspace_root=source / "nested_workspace")
    assert not (source / "nested_workspace").exists()


def test_model_asset_source_and_workspace_environment_overrides(tmp_path: Path) -> None:
    source = tmp_path / "override_source"
    source.mkdir()
    workspace = tmp_path / "override_workspace"
    info = resolve_model_source_root(
        environ={"M8B_MODEL_SOURCE_ROOT": str(source)},
        default_root=str(tmp_path / "nonexistent_default"),
        override_env="M8B_MODEL_SOURCE_ROOT",
    )
    assert info["root"] == str(source.resolve())
    assert info["source"] == "environment_override:M8B_MODEL_SOURCE_ROOT" and info["override_used"] is True
    with pytest.raises(M8BRuntimeError, match="Approved model source directory not found"):
        resolve_model_source_root(
            environ={}, default_root=str(tmp_path / "missing_default"), override_env="M8B_MODEL_SOURCE_ROOT"
        )
    ws_info = resolve_model_workspace_root(
        environ={"M8B_MODEL_WORKSPACE_ROOT": str(workspace)},
        default_root="/kaggle/working/m8b-approved-models",
        override_env="M8B_MODEL_WORKSPACE_ROOT",
    )
    assert ws_info["root"] == str(workspace.resolve())
    assert ws_info["source"] == "environment_override:M8B_MODEL_WORKSPACE_ROOT" and ws_info["override_used"] is True
    default_ws = resolve_model_workspace_root(environ={}, default_root="/kaggle/working/m8b-approved-models", override_env="M8B_MODEL_WORKSPACE_ROOT")
    assert default_ws["root"] == "/kaggle/working/m8b-approved-models"
    assert default_ws["source"] == "explicit_default_root" and default_ws["override_used"] is False


def test_locked_config_model_asset_defaults_and_manifest_authority() -> None:
    cfg, _ = load_m8b_config(CONFIG_PATH)
    gr = cfg["gpu_runtime"]
    assert gr["default_kaggle_model_source_root"] == "/kaggle/input/datasets/procton/m8b-approved-models"
    assert gr["model_source_root_override_env"] == "M8B_MODEL_SOURCE_ROOT"
    assert gr["default_kaggle_model_root"] == "/kaggle/working/m8b-approved-models"
    assert gr["model_workspace_root_override_env"] == "M8B_MODEL_WORKSPACE_ROOT"
    assert gr["model_root_override_env"] == "M8B_MODEL_ROOT"
    assert gr["model_asset_resolution_policy"]["symlink_only"] is True
    assert gr["model_asset_resolution_policy"]["blocked_models_ignored"] is True
    pins = cfg["asset_pins"]
    assert pins["mitra_v2"]["checkpoint_filename"] == "model.safetensors"
    assert pins["mitra_v2"]["config_filename"] == "config.json"
    assert pins["tabicl_v2"]["checkpoint_filename"] == "tabicl-regressor-v2-20260212.ckpt"
