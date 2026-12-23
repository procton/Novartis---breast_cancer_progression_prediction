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
import os
import re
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


def resolve_asset_root(
    *,
    environ: Mapping[str, str] | None = None,
    default_root: str = "/kaggle/input/m8b-approved-models",
    override_env: str = "M8B_MODEL_ROOT",
) -> Path:
    env = os.environ if environ is None else environ
    override = env.get(override_env)
    root = Path(override if override else default_root).expanduser()
    if not root.is_dir():
        raise M8BRuntimeError(
            f"Approved model attachment root not found: {root}. Attach verified checkpoints under "
            f"{default_root} or set {override_env}; runtime downloads are prohibited."
        )
    return root.resolve()


def verify_runtime_dependencies(
    *,
    pinned_packages: Mapping[str, str],
    python_requires: str,
    python_version: str,
    module_versions: Mapping[str, str | None],
    require_gpu: bool,
    torch_cuda_available: bool,
    gpu_name: str | None = None,
) -> dict[str, Any]:
    if not version_satisfies(python_version, python_requires):
        raise M8BRuntimeError(
            f"Python {python_version} does not satisfy pinned research range {python_requires}"
        )
    resolved: dict[str, str] = {}
    for package, expected in sorted(pinned_packages.items()):
        try:
            installed = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError as exc:
            raise M8BRuntimeError(
                f"Required research dependency missing: {package}=={expected}. "
                "Configure pinned dependencies in Kaggle's Install dependencies section."
            ) from exc
        if installed != expected:
            raise M8BRuntimeError(
                f"Research dependency version mismatch: {package} expected {expected}, installed {installed}"
            )
        resolved[package] = installed
    for module_name, loaded_version in sorted(module_versions.items()):
        if loaded_version is None:
            raise M8BRuntimeError(
                f"Required import module not loaded: {module_name}. Check Kaggle Install dependencies."
            )
    if require_gpu and not torch_cuda_available:
        raise M8BRuntimeError(
            "CUDA GPU required for this research notebook but torch.cuda.is_available() is False. "
            "Select a Kaggle GPU runtime; do not run on CPU or silently fall back."
        )
    return {
        "status": "PASS",
        "python_version": python_version,
        "python_requires": python_requires,
        "pinned_packages_verified": resolved,
        "module_versions_loaded": dict(module_versions),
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
