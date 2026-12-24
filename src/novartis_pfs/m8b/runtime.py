"""Runtime adapters for M8B research notebooks: paths, checkpoints, dependencies.

These helpers enforce offline loading, SHA-256 verification before model use,
training-only data roots that never touch hidden test paths, and explicit runtime
dependency verification. They contain no patient records and never install
packages or download models.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

M8B_REQUIRED_SUPPLEMENTARY_TABLES = ("ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")


class M8BRuntimeError(RuntimeError):
    """Actionable M8B runtime, path, checkpoint or dependency contract failure."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for token in re.split(r"[.\-+_a-zA-Z]+", str(version)):
        if token == "":
            continue
        try:
            parts.append(int(token))
        except ValueError:
            break
    if not parts:
        raise M8BRuntimeError(f"Unable to parse version: {version!r}")
    return tuple(parts)


def version_satisfies(version: str, spec: str) -> bool:
    """Check a simple comma-separated ==/>=/<=/>/< version constraint."""
    v = parse_version_tuple(version)
    for raw_clause in str(spec).split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = re.match(r"^(==|>=|<=|>|<)(.+)$", clause)
        if match is None:
            raise M8BRuntimeError(f"Unsupported version constraint clause: {clause!r}")
        op, raw_expected = match.group(1), match.group(2).strip()
        expected = parse_version_tuple(raw_expected)
        width = max(len(v), len(expected))
        left = v + (0,) * (width - len(v))
        right = expected + (0,) * (width - len(expected))
        if op == "==" and not left == right:
            return False
        if op == ">=" and not left >= right:
            return False
        if op == "<=" and not left <= right:
            return False
        if op == ">" and not left > right:
            return False
        if op == "<" and not left < right:
            return False
    return True


def validate_training_only_data_root(root: str | Path) -> Path:
    """Validate only training split inputs; never inspect or open test paths.

    The research notebooks must reconstruct frozen validation splits and train
    models from `train.csv` and `train/<table>.csv` only. Checking the existence
    of test.csv/test/ is deliberately avoided so no hidden-test path is accessed.
    """

    resolved = Path(root).expanduser().resolve()
    if not resolved.is_dir():
        raise M8BRuntimeError(f"Research training data root directory not found: {resolved}")
    main_path = resolved / "train.csv"
    if not main_path.is_file():
        raise M8BRuntimeError(f"Research training data root missing required train.csv: {resolved}")
    train_dir = resolved / "train"
    if not train_dir.is_dir():
        raise M8BRuntimeError(f"Research training data root missing required train/ directory: {resolved}")
    missing = [f"train/{table}.csv" for table in M8B_REQUIRED_SUPPLEMENTARY_TABLES if not (train_dir / f"{table}.csv").is_file()]
    if missing:
        raise M8BRuntimeError(f"Research training data root missing train supplementary tables: {', '.join(missing)}")
    return resolved


def resolve_competition_data_root(
    *,
    environ: Mapping[str, str] | None = None,
    default_root: str = "/kaggle/input/competitions/novartis-breastcancer",
    alternate_roots: Sequence[str] = (),
    override_env: str = "M8B_DATA_ROOT",
) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    override = env.get(override_env)
    if override:
        resolved = validate_training_only_data_root(override)
        return {
            "root": str(resolved),
            "source": f"environment_override:{override_env}",
            "default_root": default_root,
            "test_paths_accessed": False,
        }
    candidates = [default_root, *alternate_roots]
    for index, candidate in enumerate(candidates):
        path = Path(candidate)
        if path.is_dir():
            resolved = validate_training_only_data_root(path)
            return {
                "root": str(resolved),
                "source": "explicit_default_root" if index == 0 else "documented_alternate_spelling",
                "default_root": default_root,
                "alternate_spelling_used": index != 0,
                "test_paths_accessed": False,
            }
    alternate_note = f" (or documented alternates {list(alternate_roots)})" if alternate_roots else ""
    raise M8BRuntimeError(
        "Competition training root not found. Attach competition data at the exact documented root "
        f"{default_root!r}{alternate_note}, or set {override_env} to a configurable local override."
    )


def verify_checkpoint_file(path: str | Path, *, expected_sha256: str, expected_size_bytes: int, label: str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise M8BRuntimeError(f"{label}: required attached file is missing: {file_path}")
    actual_size = int(file_path.stat().st_size)
    if actual_size != int(expected_size_bytes):
        raise M8BRuntimeError(
            f"{label}: file size mismatch for {file_path.name}: expected {expected_size_bytes}, got {actual_size}"
        )
    actual_sha = sha256_file(file_path)
    if actual_sha != str(expected_sha256):
        raise M8BRuntimeError(
            f"{label}: SHA-256 mismatch for {file_path.name}: expected {expected_sha256}, got {actual_sha}"
        )
    return {
        "filename": file_path.name,
        "path": str(file_path),
        "size_bytes": actual_size,
        "sha256": actual_sha,
        "verified": True,
    }


def resolve_model_source_root(
    *,
    environ: Mapping[str, str] | None = None,
    default_root: str = "/kaggle/input/datasets/procton/m8b-approved-models",
    override_env: str = "M8B_MODEL_SOURCE_ROOT",
) -> dict[str, Any]:
    """Resolve the read-only approved-model source directory with explicit override."""

    env = os.environ if environ is None else environ
    override = str(env.get(override_env, "")).strip()
    raw = override if override else default_root
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise M8BRuntimeError(
            f"Approved model source directory not found: {raw}. Attach the private approved-model dataset at "
            f"{default_root} or set {override_env} to an explicit local/alternative source directory; runtime downloads are prohibited."
        )
    resolved = root.resolve()
    return {
        "root": str(resolved),
        "source": f"environment_override:{override_env}" if override else "explicit_default_root",
        "default_root": str(default_root),
        "override_env": str(override_env),
        "override_used": bool(override),
        "read_only_source": True,
        "test_data_accessed": False,
    }


def resolve_model_workspace_root(
    *,
    environ: Mapping[str, str] | None = None,
    default_root: str = "/kaggle/working/m8b-approved-models",
    override_env: str = "M8B_MODEL_WORKSPACE_ROOT",
) -> dict[str, Any]:
    """Resolve the canonical writable model-layout directory (default Kaggle working path)."""

    env = os.environ if environ is None else environ
    override = str(env.get(override_env, "")).strip()
    raw = override if override else default_root
    root = Path(raw).expanduser()
    if root.exists() and not root.is_dir():
        raise M8BRuntimeError(
            f"Canonical model workspace path exists but is not a directory: {root}. "
            f"Remove the conflicting path or set {override_env}."
        )
    resolved = root.resolve()
    return {
        "root": str(resolved),
        "source": f"environment_override:{override_env}" if override else "explicit_default_root",
        "default_root": str(default_root),
        "override_env": str(override_env),
        "override_used": bool(override),
    }


def resolve_asset_root(
    *,
    environ: Mapping[str, str] | None = None,
    default_root: str = "/kaggle/input/datasets/procton/m8b-approved-models",
    override_env: str = "M8B_MODEL_SOURCE_ROOT",
) -> Path:
    """Backward-compatible source directory resolver (returns resolved source Path)."""

    return Path(resolve_model_source_root(environ=environ, default_root=default_root, override_env=override_env)["root"])


_APPROVED_MODEL_ASSET_SPECS = (
    ("mitra_v2", "checkpoint_filename", "checkpoint_sha256", "checkpoint_size_bytes", "mitra-v2"),
    ("mitra_v2", "config_filename", "config_sha256", "config_size_bytes", "mitra-v2"),
    ("tabicl_v2", "checkpoint_filename", "checkpoint_sha256", "checkpoint_size_bytes", "tabicl-v2"),
)


def prepare_model_asset_workspace(
    *,
    config: Mapping[str, Any],
    source_root: str | Path,
    workspace_root: str | Path,
) -> dict[str, Any]:
    """Resolve approved model files recursively, verify SHA-256/size and create canonical symlinks.

    Uses only the locked ``config['asset_pins']`` manifest as the source of expected filenames,
    sizes and hashes; no independent checksum constants are maintained here. Only approved
    Mitra-v2 and TabICLv2 assets are considered. Source files are never modified and blocked
    model families are never discovered for execution or loaded. The canonical workspace is
    deterministic and idempotent: existing symlinks are reused only after target and content
    verification; conflicting destination files/symlinks and ambiguous source matches fail loudly.
    """

    asset_pins = config.get("asset_pins")
    if not isinstance(asset_pins, Mapping):
        raise M8BRuntimeError("Locked configuration missing asset_pins manifest")
    targets: list[dict[str, Any]] = []
    for asset_id, filename_key, sha_key, size_key, dest_dir in _APPROVED_MODEL_ASSET_SPECS:
        pin = asset_pins.get(asset_id)
        if not isinstance(pin, Mapping):
            raise M8BRuntimeError(f"Locked asset_pins manifest missing approved asset: {asset_id}")
        filename = pin.get(filename_key)
        expected_sha = pin.get(sha_key)
        expected_size = pin.get(size_key)
        if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename in {".", ".."}:
            raise M8BRuntimeError(f"Invalid locked filename for {asset_id}.{filename_key}: {filename!r}")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise M8BRuntimeError(f"Invalid locked SHA-256 for {asset_id}.{sha_key}")
        if expected_size is None or isinstance(expected_size, bool) or int(expected_size) < 0:
            raise M8BRuntimeError(f"Invalid locked size for {asset_id}.{size_key}")
        expected_size_int = int(expected_size)
        targets.append(
            {
                "asset_id": asset_id,
                "filename_key": filename_key,
                "filename": filename,
                "expected_sha256": expected_sha,
                "expected_size_bytes": expected_size_int,
                "destination_directory": dest_dir,
                "destination_relative_path": f"{dest_dir}/{filename}",
            }
        )

    source = Path(source_root).expanduser().resolve()
    if not source.is_dir():
        raise M8BRuntimeError(f"Approved model source directory not found: {source_root}")
    workspace = Path(workspace_root).expanduser().resolve()
    if workspace == source or workspace.is_relative_to(source) or source.is_relative_to(workspace):
        raise M8BRuntimeError(
            f"Canonical model workspace {workspace} must not overlap the read-only model source directory {source}"
        )
    if workspace.exists() and not workspace.is_dir():
        raise M8BRuntimeError(f"Canonical model workspace path exists but is not a directory: {workspace}")

    all_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(source, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            candidate = Path(dirpath) / name
            if candidate.is_file():
                all_files.append(candidate)

    verified_sources: dict[str, dict[str, Any]] = {}
    for target in sorted(targets, key=lambda item: item["destination_relative_path"]):
        filename = target["filename"]
        candidates = sorted(
            (p for p in all_files if p.name == filename),
            key=lambda p: p.relative_to(source).as_posix(),
        )
        if not candidates:
            raise M8BRuntimeError(
                f"Missing approved model file '{filename}' recursively under source root {source} "
                f"(expected size {target['expected_size_bytes']}, SHA-256 {target['expected_sha256']})"
            )
        verified_matches: list[tuple[Path, dict[str, Any]]] = []
        for candidate in candidates:
            try:
                info = verify_checkpoint_file(
                    candidate,
                    expected_sha256=target["expected_sha256"],
                    expected_size_bytes=target["expected_size_bytes"],
                    label=f"approved model asset {filename}",
                )
            except M8BRuntimeError as exc:
                raise M8BRuntimeError(
                    f"Invalid approved model file candidate '{candidate}' under source root {source}: {exc}"
                ) from exc
            verified_matches.append((candidate, info))
        if len(verified_matches) > 1:
            rels = ", ".join(p.relative_to(source).as_posix() for p, _ in verified_matches)
            raise M8BRuntimeError(
                f"Ambiguous approved model asset '{filename}': {len(verified_matches)} verified matching files "
                f"found under source root {source} ({rels}). Remove duplicates or set M8B_MODEL_SOURCE_ROOT to an unambiguous directory."
            )
        matched_path, matched_info = verified_matches[0]
        key = target["destination_relative_path"]
        verified_sources[key] = {
            **target,
            "source_path": str(matched_path),
            "source_relative_path": matched_path.relative_to(source).as_posix(),
            "symlink_target": str(matched_path.resolve()),
            "size_bytes": int(matched_info["size_bytes"]),
            "sha256": str(matched_info["sha256"]),
        }

    try:
        workspace.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise M8BRuntimeError(f"Unable to create canonical model workspace {workspace}: {exc}") from exc

    records: list[dict[str, Any]] = []
    for key in sorted(verified_sources):
        entry = verified_sources[key]
        dest = workspace / key
        try:
            if dest.parent.exists() and not dest.parent.is_dir():
                raise M8BRuntimeError(
                    f"Conflicting destination path at {dest.parent}: exists and is not a directory"
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
        except M8BRuntimeError:
            raise
        except OSError as exc:
            raise M8BRuntimeError(f"Unable to create canonical model destination directory {dest.parent}: {exc}") from exc
        expected_target = entry["symlink_target"]
        if dest.is_symlink():
            try:
                resolved_target = str(dest.resolve(strict=True))
            except Exception as exc:
                raise M8BRuntimeError(
                    f"Conflicting symbolic link at {dest}: link is broken or unreadable ({exc})"
                ) from exc
            if resolved_target != expected_target:
                raise M8BRuntimeError(
                    f"Conflicting symbolic link at {dest}: points to {resolved_target}, expected {expected_target}"
                )
            verify_checkpoint_file(
                dest,
                expected_sha256=entry["expected_sha256"],
                expected_size_bytes=entry["expected_size_bytes"],
                label=f"existing canonical symlink {dest}",
            )
            action = "reused_verified_symlink"
        elif dest.exists():
            raise M8BRuntimeError(
                f"Conflicting destination path at {dest}: exists and is not an approved symbolic link; refusing to overwrite"
            )
        else:
            try:
                os.symlink(expected_target, dest)
            except OSError as exc:
                raise M8BRuntimeError(f"Unable to create verified symbolic link {dest} -> {expected_target}: {exc}") from exc
            if not dest.is_symlink():
                raise M8BRuntimeError(f"Destination is not a symbolic link after creation: {dest}")
            try:
                resolved_after = str(dest.resolve(strict=True))
            except Exception as exc:
                raise M8BRuntimeError(f"Created symbolic link is broken/unreadable: {dest} ({exc})") from exc
            if resolved_after != expected_target:
                raise M8BRuntimeError(
                    f"Created symbolic link target verification failed at {dest}: got {resolved_after}, expected {expected_target}"
                )
            verify_checkpoint_file(
                dest,
                expected_sha256=entry["expected_sha256"],
                expected_size_bytes=entry["expected_size_bytes"],
                label=f"created canonical symlink {dest}",
            )
            action = "created_symlink"
        records.append(
            {
                "asset_id": entry["asset_id"],
                "filename_key": entry["filename_key"],
                "filename": entry["filename"],
                "source_path": entry["source_path"],
                "source_relative_path": entry["source_relative_path"],
                "destination_path": str(dest),
                "destination_relative_path": entry["destination_relative_path"],
                "expected_size_bytes": entry["expected_size_bytes"],
                "size_bytes": entry["size_bytes"],
                "sha256": entry["sha256"],
                "symlink": True,
                "symlink_target": expected_target,
                "verified": True,
                "action": action,
            }
        )

    reused_count = sum(1 for r in records if r["action"] == "reused_verified_symlink")
    created_count = sum(1 for r in records if r["action"] == "created_symlink")
    return {
        "status": "PASS",
        "resolution_method": "recursive_verified_sha256_size_canonical_symlink_workspace",
        "source_root": str(source),
        "workspace_root": str(workspace),
        "model_root": str(workspace),
        "symlink_only": True,
        "source_directory_modified": False,
        "blocked_model_assets_discovered_or_loaded": False,
        "file_count": len(records),
        "created_symlink_count": created_count,
        "reused_verified_symlink_count": reused_count,
        "all_verified": True,
        "files": records,
    }


def split_version_local_suffix(version: str) -> tuple[str, str]:
    """Split a PEP 440 release version from an explicit local build suffix (e.g. +cu130)."""

    text = str(version).strip()
    if not text:
        raise M8BRuntimeError("Empty version string")
    if "+" in text:
        base, local = text.split("+", 1)
        if not base or not local:
            raise M8BRuntimeError(f"Malformed local version suffix in {version!r}")
        return base, "+" + local
    return text, ""


def _validate_package_pin(
    package: str,
    expected: str,
    actual: str | None,
    *,
    source: str,
    torch_cuda_build_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if actual is None or str(actual).strip() == "":
        raise M8BRuntimeError(
            f"Missing required research dependency {source}: {package} expected {expected}"
        )
    actual_text = str(actual).strip()
    if torch_cuda_build_policy is not None and package == str(torch_cuda_build_policy.get("package", "torch")):
        base, local = split_version_local_suffix(actual_text)
        expected_base = str(torch_cuda_build_policy["base_version"])
        expected_local = str(torch_cuda_build_policy["local_version_suffix"])
        if not expected_local.startswith("+"):
            expected_local = "+" + expected_local
        if parse_version_tuple(base) != parse_version_tuple(expected_base):
            raise M8BRuntimeError(
                f"Torch base version mismatch in {source}: expected base {expected_base} "
                f"(full pin {expected}), installed {actual_text}"
            )
        if not local:
            raise M8BRuntimeError(
                f"Torch CUDA build suffix missing in {source}: expected {expected_local} "
                f"(full pin {expected}), installed {actual_text}; PEP 440 local CUDA suffix must not be silently stripped"
            )
        if local != expected_local:
            raise M8BRuntimeError(
                f"Torch CUDA build suffix mismatch in {source}: expected {expected_local} "
                f"(full pin {expected}), installed {local} in {actual_text}"
            )
        return {
            "status": "MATCH",
            "expected": str(expected),
            "observed": actual_text,
            "base_version": base,
            "local_version_suffix": local,
            "torch_cuda_build_suffix_verified": True,
        }
    if actual_text != str(expected):
        raise M8BRuntimeError(
            f"Research dependency {source} version mismatch: {package} expected {expected}, installed {actual_text}"
        )
    return {"status": "MATCH", "expected": str(expected), "observed": actual_text}


def verify_torch_cuda_tensor_execution(device: str = "cuda", *, torch_module: Any = None) -> dict[str, Any]:
    """Verify CUDA availability and execute a real tensor operation on the GPU."""

    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except Exception as exc:
            raise M8BRuntimeError(
                f"PyTorch import failed during CUDA tensor execution check: {type(exc).__name__}: {exc}"
            ) from exc
    try:
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        raise M8BRuntimeError(
            f"CUDA availability check failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not cuda_available:
        raise M8BRuntimeError(
            "CUDA GPU required for this research notebook but torch.cuda.is_available() is False. "
            "Select a Kaggle GPU runtime; do not run on CPU or silently fall back."
        )
    try:
        device_name = str(torch_module.cuda.get_device_name(0))
        capability = [int(x) for x in torch_module.cuda.get_device_capability(0)]
        props = torch_module.cuda.get_device_properties(0)
        total_memory_bytes = int(props.total_memory)
        try:
            bf16_supported = bool(torch_module.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = None
        dtype = getattr(torch_module, "float32", None)
        kwargs: dict[str, Any] = {"device": str(device)}
        if dtype is not None:
            kwargs["dtype"] = dtype
        x = torch_module.tensor([1.0, 2.0, 3.0], **kwargs)
        y = torch_module.ones(3, **kwargs)
        z = (x * y).sum()
        if hasattr(torch_module.cuda, "synchronize"):
            torch_module.cuda.synchronize()
        value = float(z.detach().cpu().item())
        if not math.isfinite(value) or abs(value - 6.0) > 1e-6:
            raise RuntimeError(f"unexpected CUDA tensor scalar result: {value!r}")
    except M8BRuntimeError:
        raise
    except Exception as exc:
        raise M8BRuntimeError(
            f"CUDA GPU tensor execution check failed: {type(exc).__name__}: {exc}"
        ) from exc
    return {
        "status": "PASS",
        "device": str(device),
        "cuda_available": True,
        "device_name": device_name,
        "compute_capability": capability,
        "total_memory_bytes": total_memory_bytes,
        "torch_version": getattr(torch_module, "__version__", None),
        "torch_cuda_version": getattr(getattr(torch_module, "version", None), "cuda", None),
        "bf16_supported_by_runtime": bf16_supported,
        "bf16_required": False,
        "flash_attention_required": False,
        "tensor_operation": "sum(tensor([1,2,3], device=cuda) * ones(3, device=cuda))",
        "expected_scalar": 6.0,
        "observed_scalar": value,
        "tensor_execution_passed": True,
    }


def run_fresh_process_import_diagnostics(
    *,
    pinned_packages: Mapping[str, str],
    required_import_modules: Sequence[str],
    module_version_probes: Mapping[str, str],
    modules_without_exposed_version: Sequence[str] = (),
    python_requires: str = ">=3.13,<3.14",
    require_gpu: bool = True,
    torch_cuda_build_policy: Mapping[str, Any] | None = None,
    timeout_seconds: float = 300.0,
    offline_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Spawn a fresh interpreter to verify imports, versions and CUDA tensor execution.

    This reproduces the post-kernel-restart dependency environment and reports
    installed distribution metadata separately from imported module __version__.
    It never installs packages, downloads checkpoints or accesses patient data.
    """

    payload = {
        "pinned_packages": dict(pinned_packages),
        "required_import_modules": list(required_import_modules),
        "module_version_probes": dict(module_version_probes),
        "modules_without_exposed_version": list(modules_without_exposed_version),
        "python_requires": str(python_requires),
        "require_gpu": bool(require_gpu),
        "torch_cuda_build_policy": dict(torch_cuda_build_policy or {}),
    }
    child_lines = [
        "import importlib",
        "import importlib.metadata as md",
        "import json",
        "import math",
        "import platform",
        "import sys",
        "import traceback",
        "",
        "spec = json.loads(sys.stdin.read())",
        "result = {",
        "    'status': 'FAILED',",
        "    'python_version': platform.python_version(),",
        "    'distribution_metadata_versions': {},",
        "    'imported_module_versions': {},",
        "    'module_imports': {},",
        "    'module_import_errors': {},",
        "    'distribution_metadata_errors': {},",
        "    'cuda_available': False,",
        "    'torch_cuda_version': None,",
        "    'torch_cuda_tensor_execution': {'status': 'NOT_RUN', 'tensor_execution_passed': False},",
        "}",
        "for name in sorted(spec['pinned_packages']):",
        "    try:",
        "        result['distribution_metadata_versions'][name] = md.version(name)",
        "    except Exception as exc:",
        "        result['distribution_metadata_versions'][name] = None",
        "        result['distribution_metadata_errors'][name] = f'{type(exc).__name__}: {exc}'",
        "module_names = sorted(set(spec['required_import_modules']) | set(spec['module_version_probes'].values()))",
        "loaded = {}",
        "for mod_name in module_names:",
        "    try:",
        "        loaded[mod_name] = importlib.import_module(mod_name)",
        "        result['module_imports'][mod_name] = True",
        "    except Exception as exc:",
        "        result['module_imports'][mod_name] = False",
        "        result['module_import_errors'][mod_name] = f'{type(exc).__name__}: {exc}'",
        "for package, mod_name in sorted(spec['module_version_probes'].items()):",
        "    module = loaded.get(mod_name)",
        "    result['imported_module_versions'][package] = getattr(module, '__version__', None) if module is not None else None",
        "if 'torch' in loaded:",
        "    torch = loaded['torch']",
        "    result['torch_cuda_version'] = getattr(getattr(torch, 'version', None), 'cuda', None)",
        "    try:",
        "        result['cuda_available'] = bool(torch.cuda.is_available())",
        "        if result['cuda_available']:",
        "            result['cuda_device_name'] = str(torch.cuda.get_device_name(0))",
        "            result['gpu_compute_capability'] = [int(x) for x in torch.cuda.get_device_capability(0)]",
        "            result['gpu_total_memory_bytes'] = int(torch.cuda.get_device_properties(0).total_memory)",
        "            try:",
        "                result['bf16_supported_by_runtime'] = bool(torch.cuda.is_bf16_supported())",
        "            except Exception:",
        "                result['bf16_supported_by_runtime'] = None",
        "            dtype = getattr(torch, 'float32', None)",
        "            kwargs = {'device': 'cuda'}",
        "            if dtype is not None:",
        "                kwargs['dtype'] = dtype",
        "            x = torch.tensor([1.0, 2.0, 3.0], **kwargs)",
        "            y = torch.ones(3, **kwargs)",
        "            z = (x * y).sum()",
        "            if hasattr(torch.cuda, 'synchronize'):",
        "                torch.cuda.synchronize()",
        "            value = float(z.detach().cpu().item())",
        "            passed = math.isfinite(value) and abs(value - 6.0) <= 1e-6",
        "            result['torch_cuda_tensor_execution'] = {'status': 'PASS' if passed else 'FAILED', 'tensor_execution_passed': passed, 'observed_scalar': value, 'expected_scalar': 6.0, 'torch_version': getattr(torch, '__version__', None), 'torch_cuda_version': result['torch_cuda_version'], 'cuda_available': True}",
        "    except Exception as exc:",
        "        result['torch_cuda_tensor_execution'] = {'status': 'FAILED', 'tensor_execution_passed': False, 'error': f'{type(exc).__name__}: {exc}' }",
        "elif spec.get('require_gpu'):",
        "    result['torch_cuda_tensor_execution'] = {'status': 'FAILED', 'tensor_execution_passed': False, 'error': 'torch was not imported in required module list'}",
        "result['module_import_versions_exposed'] = {package: (result['imported_module_versions'].get(package) is not None) for package in spec['module_version_probes']}",
        "result['unexpected_version_exposure'] = sorted(package for package in spec.get('modules_without_exposed_version', []) if result['imported_module_versions'].get(package) is not None)",
        "gpu_ok = (not spec.get('require_gpu')) or (result.get('cuda_available') and result.get('torch_cuda_tensor_execution', {}).get('tensor_execution_passed') is True)",
        "imports_ok = all(result['module_imports'].values()) and not result['module_import_errors']",
        "result['status'] = 'PASS' if imports_ok and gpu_ok and not result['distribution_metadata_errors'] else 'FAILED'",
        "print('M8B_FRESH_IMPORT_DIAGNOSTICS_JSON ' + json.dumps(result, sort_keys=True))",
    ]
    child_script = "\n".join(child_lines) + "\n"
    env = dict(os.environ)
    for key, value in dict(offline_env or {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}).items():
        env[str(key)] = str(value)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", child_script],
            input=json.dumps(payload, sort_keys=True),
            capture_output=True,
            text=True,
            env=env,
            timeout=float(timeout_seconds),
            check=False,
        )
    except Exception as exc:
        return {
            "status": "FAILED",
            "python_version": None,
            "returncode": None,
            "helper_wall_seconds": float(time.perf_counter() - started),
            "error": f"Fresh-process diagnostics could not run: {type(exc).__name__}: {exc}",
            "offline_env_enforced": True,
        }
    wall = float(time.perf_counter() - started)
    marker = "M8B_FRESH_IMPORT_DIAGNOSTICS_JSON "
    parsed = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            try:
                parsed = json.loads(line[len(marker) :])
            except json.JSONDecodeError:
                parsed = None
            break
    if parsed is None:
        return {
            "status": "FAILED",
            "python_version": None,
            "returncode": int(proc.returncode),
            "helper_wall_seconds": wall,
            "error": "Fresh-process diagnostics produced no parseable result",
            "stdout_tail": proc.stdout[-800:],
            "stderr_tail": proc.stderr[-800:],
            "offline_env_enforced": True,
        }
    parsed["returncode"] = int(proc.returncode)
    parsed["helper_wall_seconds"] = wall
    parsed["offline_env_enforced"] = True
    parsed["distribution_metadata_source"] = "fresh_process_importlib_metadata"
    parsed["imported_module_version_source"] = "fresh_process_module___version___only"
    if proc.returncode != 0:
        parsed["status"] = "FAILED"
        parsed["error"] = f"Fresh-process diagnostics exited with return code {proc.returncode}"
    if proc.stderr.strip():
        parsed["stderr_tail"] = proc.stderr[-800:]
    return parsed


def _verify_module_version_map(
    *,
    pinned_packages: Mapping[str, str],
    module_versions: Mapping[str, str | None],
    modules_without_exposed_version: Sequence[str],
    module_version_probes: Mapping[str, str] | None,
    torch_cuda_build_policy: Mapping[str, Any] | None,
    source_prefix: str,
) -> dict[str, Any]:
    unexposed = {str(x) for x in modules_without_exposed_version}
    missing = sorted(set(pinned_packages) - set(module_versions))
    if missing:
        raise M8BRuntimeError(
            f"Missing imported module __version__ probe entries for pinned packages: {missing}"
        )
    checks: dict[str, Any] = {}
    for package in sorted(pinned_packages):
        actual = module_versions.get(package)
        mod_name = None if module_version_probes is None else module_version_probes.get(package)
        if actual is None:
            if package in unexposed:
                checks[package] = {
                    "status": "NOT_EXPOSED_DISTRIBUTION_METADATA_ONLY",
                    "distribution_expected": pinned_packages[package],
                    "module_name": mod_name,
                    "module_version_exposed": False,
                }
                continue
            raise M8BRuntimeError(
                f"Missing required imported module __version__ in {source_prefix} for pinned package: {package}. "
                "The imported module must expose its version or the package must be explicitly listed as version-unexposed."
            )
        if package in unexposed:
            # If a future pin unexpectedly exposes __version__, still verify it strictly; otherwise config drift is visible.
            pass
        detail = _validate_package_pin(
            package,
            pinned_packages[package],
            str(actual),
            source=f"{source_prefix} imported module __version__",
            torch_cuda_build_policy=torch_cuda_build_policy,
        )
        detail["module_name"] = mod_name
        detail["module_version_exposed"] = True
        checks[package] = detail
    return checks


def verify_runtime_dependencies(
    *,
    pinned_packages: Mapping[str, str],
    python_requires: str,
    python_version: str,
    module_versions: Mapping[str, str | None] | None = None,
    distribution_versions: Mapping[str, str | None] | None = None,
    module_version_probes: Mapping[str, str] | None = None,
    modules_without_exposed_version: Sequence[str] = (),
    torch_cuda_build_policy: Mapping[str, Any] | None = None,
    torch_cuda_version: str | None = None,
    cuda_tensor_execution: Mapping[str, Any] | None = None,
    fresh_process_diagnostics: Mapping[str, Any] | None = None,
    target_gpu_hardware: Mapping[str, Any] | None = None,
    gpu_compute_capability: Sequence[int] | None = None,
    gpu_total_memory_bytes: int | None = None,
    gpu_bf16_supported_by_runtime: bool | None = None,
    runtime_profile_id: str | None = None,
    require_gpu: bool,
    torch_cuda_available: bool,
    gpu_name: str | None = None,
) -> dict[str, Any]:
    if not version_satisfies(python_version, python_requires):
        raise M8BRuntimeError(
            f"Python {python_version} does not satisfy pinned research range {python_requires}"
        )
    if torch_cuda_build_policy is not None:
        torch_pkg = str(torch_cuda_build_policy.get("package", "torch"))
        if torch_pkg not in pinned_packages:
            raise M8BRuntimeError("torch_cuda_build_policy package is missing from pinned_packages")
        expected_torch = str(pinned_packages[torch_pkg])
        policy_base = str(torch_cuda_build_policy["base_version"])
        policy_suffix = str(torch_cuda_build_policy["local_version_suffix"])
        if not policy_suffix.startswith("+"):
            policy_suffix = "+" + policy_suffix
        policy_full = policy_base + policy_suffix
        if expected_torch != policy_full or str(torch_cuda_build_policy.get("expected_version")) != policy_full:
            raise M8BRuntimeError(
                f"Torch CUDA build policy inconsistent: pinned {expected_torch}, policy {policy_full}"
            )
        if torch_cuda_build_policy.get("allow_base_version_without_suffix") is not False:
            raise M8BRuntimeError("Torch CUDA build policy must forbid base-only version acceptance")
        if torch_cuda_build_policy.get("allow_silent_suffix_stripping") is not False:
            raise M8BRuntimeError("Torch CUDA build policy must forbid silent suffix stripping")
        if torch_cuda_build_policy.get("requires_bf16") is not False:
            raise M8BRuntimeError("Torch CUDA build policy must not require BF16")
        if torch_cuda_build_policy.get("requires_flash_attention") is not False:
            raise M8BRuntimeError("Torch CUDA build policy must not require FlashAttention")
    if distribution_versions is None:
        distribution_versions = {}
        for package in sorted(pinned_packages):
            try:
                distribution_versions[package] = importlib_metadata.version(package)
            except importlib_metadata.PackageNotFoundError:
                distribution_versions[package] = None
    dist_resolved: dict[str, str] = {}
    dist_checks: dict[str, Any] = {}
    for package, expected in sorted(pinned_packages.items()):
        observed = distribution_versions.get(package) if isinstance(distribution_versions, Mapping) else None
        detail = _validate_package_pin(
            package,
            expected,
            None if observed is None else str(observed),
            source="installed distribution metadata",
            torch_cuda_build_policy=torch_cuda_build_policy,
        )
        dist_resolved[package] = str(observed)
        dist_checks[package] = detail
    module_checks = _verify_module_version_map(
        pinned_packages=pinned_packages,
        module_versions=dict(module_versions or {}),
        modules_without_exposed_version=modules_without_exposed_version,
        module_version_probes=module_version_probes,
        torch_cuda_build_policy=torch_cuda_build_policy,
        source_prefix="in-process",
    )
    if torch_cuda_build_policy is not None:
        expected_cuda_runtime = str(torch_cuda_build_policy.get("cuda_runtime_version", ""))
        if expected_cuda_runtime and str(torch_cuda_version or "") != expected_cuda_runtime:
            raise M8BRuntimeError(
                f"Torch CUDA runtime version mismatch: expected {expected_cuda_runtime}, installed {torch_cuda_version!r}"
            )
    if require_gpu and not torch_cuda_available:
        raise M8BRuntimeError(
            "CUDA GPU required for this research notebook but torch.cuda.is_available() is False. "
            "Select a Kaggle GPU runtime; do not run on CPU or silently fall back."
        )
    gpu_tensor = dict(cuda_tensor_execution) if isinstance(cuda_tensor_execution, Mapping) else None
    if require_gpu:
        if gpu_tensor is None:
            raise M8BRuntimeError(
                "CUDA GPU tensor execution verification result is required when require_gpu=True; run verify_torch_cuda_tensor_execution()"
            )
        if (
            gpu_tensor.get("status") != "PASS"
            or gpu_tensor.get("tensor_execution_passed") is not True
            or gpu_tensor.get("cuda_available") is not True
        ):
            raise M8BRuntimeError(
                f"CUDA GPU tensor execution verification failed or incomplete: {gpu_tensor.get('status')!r}"
            )
    gpu_compatibility: dict[str, Any] = {
        "checked": False,
        "requires_bf16": False,
        "requires_flash_attention": False,
    }
    if target_gpu_hardware is not None:
        if target_gpu_hardware.get("requires_bf16") is not False:
            raise M8BRuntimeError("Target GPU contract must not require BF16")
        if target_gpu_hardware.get("requires_flash_attention") is not False:
            raise M8BRuntimeError("Target GPU contract must not require FlashAttention")
        if require_gpu:
            min_cc = target_gpu_hardware.get("minimum_compute_capability")
            if not isinstance(min_cc, (list, tuple)) or len(min_cc) < 2:
                raise M8BRuntimeError("Target GPU minimum compute capability contract invalid")
            if gpu_compute_capability is None or len(list(gpu_compute_capability)) < 2:
                raise M8BRuntimeError(
                    "GPU compute capability is unavailable; cannot verify target GPU compatibility"
                )
            cap_tuple = tuple(int(x) for x in list(gpu_compute_capability)[:2])
            min_tuple = tuple(int(x) for x in list(min_cc)[:2])
            if cap_tuple < min_tuple:
                raise M8BRuntimeError(
                    f"GPU compute capability {list(cap_tuple)} is below target minimum {list(min_tuple)} "
                    f"for {target_gpu_hardware.get('name')}"
                )
            gpu_compatibility = {
                "checked": True,
                "target_gpu_name": target_gpu_hardware.get("name"),
                "minimum_compute_capability": list(min_tuple),
                "observed_compute_capability": list(cap_tuple),
                "observed_total_memory_bytes": None if gpu_total_memory_bytes is None else int(gpu_total_memory_bytes),
                "typical_memory_bytes": target_gpu_hardware.get("typical_memory_bytes"),
                "bf16_supported_by_runtime": gpu_bf16_supported_by_runtime,
                "bf16_required": False,
                "flash_attention_required": False,
                "tesla_t4_or_newer_compatible": cap_tuple >= (7, 5),
                "bf16_not_required": True,
                "flash_attention_not_required": True,
            }
    fresh_summary: dict[str, Any] | None = None
    if fresh_process_diagnostics is not None:
        fd = dict(fresh_process_diagnostics)
        if fd.get("status") != "PASS":
            raise M8BRuntimeError(
                f"Fresh-process import diagnostics failed: status={fd.get('status')!r}, "
                f"error={fd.get('error') or fd.get('module_import_errors') or fd.get('stderr_tail') or 'unknown'}"
            )
        if int(fd.get("returncode", 0)) != 0:
            raise M8BRuntimeError(f"Fresh-process import diagnostics return code {fd.get('returncode')}")
        if not version_satisfies(str(fd.get("python_version")), python_requires):
            raise M8BRuntimeError(
                f"Fresh-process Python {fd.get('python_version')} does not satisfy pinned research range {python_requires}"
            )
        fresh_dist = fd.get("distribution_metadata_versions")
        if not isinstance(fresh_dist, Mapping):
            raise M8BRuntimeError("Fresh-process diagnostics missing distribution metadata versions")
        for package, expected in sorted(pinned_packages.items()):
            _validate_package_pin(
                package,
                expected,
                None if fresh_dist.get(package) is None else str(fresh_dist.get(package)),
                source="fresh-process distribution metadata",
                torch_cuda_build_policy=torch_cuda_build_policy,
            )
        fresh_mod = fd.get("imported_module_versions")
        if not isinstance(fresh_mod, Mapping):
            raise M8BRuntimeError("Fresh-process diagnostics missing imported module versions")
        _verify_module_version_map(
            pinned_packages=pinned_packages,
            module_versions={k: fresh_mod.get(k) for k in pinned_packages},
            modules_without_exposed_version=modules_without_exposed_version,
            module_version_probes=module_version_probes,
            torch_cuda_build_policy=torch_cuda_build_policy,
            source_prefix="fresh-process",
        )
        module_imports = fd.get("module_imports")
        if not isinstance(module_imports, Mapping) or not module_imports or not all(bool(v) for v in module_imports.values()):
            raise M8BRuntimeError(f"Fresh-process module import failures: {fd.get('module_import_errors')}")
        if fd.get("module_import_errors"):
            raise M8BRuntimeError(f"Fresh-process module import errors: {fd.get('module_import_errors')}")
        if require_gpu:
            fresh_gpu = fd.get("torch_cuda_tensor_execution")
            if (
                not isinstance(fresh_gpu, Mapping)
                or fresh_gpu.get("status") != "PASS"
                or fresh_gpu.get("tensor_execution_passed") is not True
                or fd.get("cuda_available") is not True
            ):
                raise M8BRuntimeError(
                    f"Fresh-process CUDA tensor execution failed: {fresh_gpu}"
                )
            if torch_cuda_build_policy is not None:
                expected_cuda_runtime = str(torch_cuda_build_policy.get("cuda_runtime_version", ""))
                fresh_cuda_runtime = fd.get("torch_cuda_version") or fresh_gpu.get("torch_cuda_version")
                if expected_cuda_runtime and str(fresh_cuda_runtime or "") != expected_cuda_runtime:
                    raise M8BRuntimeError(
                        f"Fresh-process Torch CUDA runtime version mismatch: expected {expected_cuda_runtime}, installed {fresh_cuda_runtime!r}"
                    )
            if target_gpu_hardware is not None:
                fresh_cap = fd.get("gpu_compute_capability") or fresh_gpu.get("compute_capability")
                min_cc = list(target_gpu_hardware.get("minimum_compute_capability", []))
                if fresh_cap is None or len(list(fresh_cap)) < 2:
                    raise M8BRuntimeError("Fresh-process GPU compute capability unavailable")
                if tuple(int(x) for x in list(fresh_cap)[:2]) < tuple(int(x) for x in min_cc[:2]):
                    raise M8BRuntimeError(
                        f"Fresh-process GPU compute capability {fresh_cap} below target minimum {min_cc}"
                    )
        fresh_summary = {
            "status": "PASS",
            "python_version": fd.get("python_version"),
            "distribution_metadata_verified": True,
            "imported_module_versions_verified": True,
            "module_imports_verified": True,
            "cuda_tensor_execution_passed": bool(require_gpu and fd.get("torch_cuda_tensor_execution", {}).get("tensor_execution_passed") is True),
            "offline_env_enforced": bool(fd.get("offline_env_enforced") is True),
            "helper_returncode": int(fd.get("returncode", 0)),
            "helper_wall_seconds": fd.get("helper_wall_seconds"),
            "torch_cuda_version": fd.get("torch_cuda_version"),
        }
    return {
        "status": "PASS",
        "runtime_profile_id": runtime_profile_id,
        "python_version": python_version,
        "python_requires": python_requires,
        "distribution_metadata_versions": dist_resolved,
        "imported_module_versions": {k: module_versions.get(k) for k in sorted(pinned_packages)},
        "distribution_metadata_checks": dist_checks,
        "module_version_checks": module_checks,
        "pinned_packages_verified": dist_resolved,
        "distribution_metadata_verified": True,
        "imported_module_versions_verified": True,
        "torch_cuda_build_verification": {
            "status": "CONFIGURED_EXACT_BASE_AND_LOCAL_SUFFIX" if torch_cuda_build_policy is not None else "NOT_CONFIGURED",
            "policy": dict(torch_cuda_build_policy) if torch_cuda_build_policy is not None else None,
            "torch_cuda_runtime_version": torch_cuda_version,
        },
        "gpu_tensor_execution": gpu_tensor,
        "gpu_compatibility": gpu_compatibility,
        "fresh_process_diagnostics": fresh_summary,
        "require_gpu": bool(require_gpu),
        "torch_cuda_available": bool(torch_cuda_available),
        "gpu_name": gpu_name,
        "runtime_install_commands_present": False,
        "internet_required": False,
    }


def assert_research_path_allowed(path: str | Path, data_root: str | Path) -> Path:
    """Reject any research path inside data_root/test.csv or data_root/test/."""

    root = Path(data_root).expanduser().resolve()
    candidate = Path(path).expanduser().resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return candidate
    parts = relative.parts
    if parts and (parts[0] == "test" or parts[0] == "test.csv"):
        raise M8BRuntimeError(f"Prohibited hidden-test path access in research pipeline: {relative.as_posix()}")
    return candidate


def source_text_references_hidden_test(source_text: str) -> list[str]:
    """Return hidden-test literal patterns found in executable pipeline source."""
    patterns = []
    if re.search(r"['\"]test\.csv['\"]", source_text):
        patterns.append("test.csv")
    if re.search(r"['\"]test/", source_text):
        patterns.append("test/")
    return patterns
