"""Deterministic code-only K01 Kaggle notebook generation and local execution."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import textwrap
import zlib
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.deployment.k01_pipeline import (
    K01_CONFIG_SCHEMA,
    K01_PIPELINE_VERSION,
    load_k01_config,
    sha256_bytes,
    sha256_file,
)

K01_NOTEBOOK_SCHEMA = "k01-notebook-provenance-v1"
K01_NOTEBOOK_GENERATOR_VERSION = "k01-notebook-generator-v1"
REPORT_DATE = "2026-12-22"

# Exact authoritative local source modules needed inside the self-contained offline
# Ridge Cox notebook. XGBoost/research-only modules are intentionally excluded.
EMBEDDED_MODULE_PATHS: tuple[str, ...] = (
    "novartis_pfs/__init__.py",
    "novartis_pfs/data/__init__.py",
    "novartis_pfs/data/loader.py",
    "novartis_pfs/data/schema.py",
    "novartis_pfs/data/inventory.py",
    "novartis_pfs/validation/__init__.py",
    "novartis_pfs/validation/isolation.py",
    "novartis_pfs/validation/metric.py",
    "novartis_pfs/validation/splits.py",
    "novartis_pfs/features/__init__.py",
    "novartis_pfs/features/factory.py",
    "novartis_pfs/features/m5_factory.py",
    "novartis_pfs/modeling/__init__.py",
    "novartis_pfs/modeling/types.py",
    "novartis_pfs/modeling/preprocessing.py",
    "novartis_pfs/modeling/preprocessing_m5.py",
    "novartis_pfs/modeling/models.py",
    "novartis_pfs/deployment/__init__.py",
    "novartis_pfs/deployment/k01_pipeline.py",
)


def _cell_markdown(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _cell_code(cell_id: str, source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.rstrip("\n").splitlines(keepends=True)
        if source.strip()
        else [],
    }


def _wrapped_string_literal(text: str, width: int = 110) -> str:
    chunks = [text[i : i + width] for i in range(0, len(text), width)]
    if not chunks:
        chunks = [""]
    if len(chunks) == 1:
        return repr(chunks[0])
    body = "\n".join(f"    {chunk!r}" for chunk in chunks)
    return "(\n" + body + "\n)"


def _module_write_cell(cell_id: str, rel_path: str, source_bytes: bytes) -> dict[str, Any]:
    digest = sha256_bytes(source_bytes)
    compressed = zlib.compress(source_bytes, level=9)
    encoded = base64.b64encode(compressed).decode("ascii")
    source = "\n".join(
        [
            f"# Embedded source module: {rel_path}",
            f"_MODULE_PATH = {rel_path!r}",
            f"_MODULE_SHA256 = {digest!r}",
            f"_MODULE_B64 = {_wrapped_string_literal(encoded)}",
            "_module_bytes = zlib.decompress(base64.b64decode(_MODULE_B64))",
            "if hashlib.sha256(_module_bytes).hexdigest() != _MODULE_SHA256:",
            "    raise RuntimeError('Embedded module checksum verification failed')",
            "_target = _BUNDLE_DIR / _MODULE_PATH",
            "_target.parent.mkdir(parents=True, exist_ok=True)",
            "_target.write_bytes(_module_bytes)",
        ]
    )
    return _cell_code(cell_id, source)


def build_k01_notebook(
    *,
    repo_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root)
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config, config_sha_canonical = load_k01_config(config_file)
    config_raw_text = config_file.read_text(encoding="utf-8")
    config_file_sha = sha256_file(config_file)
    m3_cfg_path = root / str(config["validation"]["m3_config_path"])
    m3_cfg_raw_text = m3_cfg_path.read_text(encoding="utf-8")
    m3_cfg_sha = sha256_file(m3_cfg_path)
    if m3_cfg_sha != str(config["validation"]["m3_config_sha256"]):
        raise RuntimeError("M3 validation config hash differs from locked K01 config")

    module_sources: list[tuple[str, bytes, str]] = []
    embedded_meta = []
    for rel in EMBEDDED_MODULE_PATHS:
        src_path = root / "src" / rel
        if not src_path.is_file():
            raise RuntimeError(f"Required notebook source module missing: {rel}")
        src_bytes = src_path.read_bytes()
        digest = sha256_bytes(src_bytes)
        compressed = zlib.compress(src_bytes, level=9)
        embedded_meta.append(
            {
                "path": rel,
                "sha256": digest,
                "size_bytes": len(src_bytes),
                "compressed_base64_chars": len(base64.b64encode(compressed)),
            }
        )
        module_sources.append((rel, src_bytes, digest))

    cells: list[dict[str, Any]] = []
    cells.append(
        _cell_markdown(
            "cell-000",
            "\n".join(
                [
                    "# K01 — First Kaggle Calibration Submission (B_ECOG Ridge Cox)",
                    "",
                    "**Status:** code-only calibration notebook generated from the accepted local repository.",
                    "**Candidate:** B_ECOG — regularized Ridge Cox on `clinical_baseline + ecog` (30 raw features, `clinical_value_focused` policy).",
                    "**Production fit:** frozen 974-patient development partition only; penalizer=0.1, l1_ratio=0.0; no confirmation-partition fitting/evaluation.",
                    "**Prediction semantics:** Cox partial hazard `exp(linear predictor)`; higher = greater progression risk / shorter expected progression-free survival.",
                    "**Output:** `/kaggle/working/submission.csv` with exactly `USUBJID,prediction`, one finite numeric row per dynamic `test.csv` patient.",
                    "",
                    "This notebook contains no raw competition records, patient identifiers, OOF predictions or precomputed test predictions. It can run with internet disabled using bundled authoritative source code. Required runtime packages: `numpy`, `pandas`, `scipy`, `lifelines`. If `lifelines` is not preinstalled, attach an approved offline wheelhouse and set `K01_OFFLINE_WHEEL_DIR` (no internet access is attempted).",
                    "",
                    "Owner: run all cells, verify the final printed aggregate summary and `submission.csv` contract, then submit manually.",
                ]
            ),
        )
    )
    bootstrap_source = "\n".join(
        [
            "import base64, hashlib, json, os, shutil, subprocess, sys, tempfile, zlib",
            "from pathlib import Path",
            "import importlib",
            "",
            "def _ensure_runtime_dependencies():",
            "    required = [('numpy', 'numpy'), ('pandas', 'pandas'), ('scipy', 'scipy'), ('lifelines', 'lifelines')]",
            "    missing = []",
            "    for module_name, _dist in required:",
            "        try:",
            "            importlib.import_module(module_name)",
            "        except Exception:",
            "            missing.append(module_name)",
            "    if not missing:",
            "        return",
            "    wheel_dir = Path(os.environ.get('K01_OFFLINE_WHEEL_DIR', '/kaggle/input/k01-offline-wheels'))",
            "    if wheel_dir.is_dir():",
            "        cmd = [sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_dir), *missing]",
            "        subprocess.check_call(cmd)",
            "        for module_name in list(missing):",
            "            importlib.import_module(module_name)",
            "        return",
            "    raise RuntimeError(",
            "        'K01 requires offline packages ' + ','.join(missing) + '. No internet installation is attempted; '",
            "        'if missing, attach an Owner-approved offline wheelhouse and set K01_OFFLINE_WHEEL_DIR or stop and report the missing dependency.'",
            "    )",
            "",
            "_ensure_runtime_dependencies()",
            "import numpy as np",
            "import pandas as pd",
            "import scipy",
            "import lifelines",
            "",
            "_BUNDLE_DIR = Path(tempfile.mkdtemp(prefix='k01_bundle_'))",
            "print('Runtime dependencies available; code bundle directory prepared.')",
        ]
    )
    cells.append(_cell_code("cell-001", bootstrap_source))
    for idx, (rel, src_bytes, _digest) in enumerate(module_sources):
        cells.append(
            _module_write_cell(f"cell-module-{idx:02d}", rel, src_bytes)
        )
    after_modules = "\n".join(
        [
            "if str(_BUNDLE_DIR) not in sys.path:",
            "    sys.path.insert(0, str(_BUNDLE_DIR))",
            "import novartis_pfs.features.m5_factory as _m5_factory",
            "import novartis_pfs.modeling.preprocessing_m5 as _preprocessing_m5",
            "from novartis_pfs.deployment import k01_pipeline as _k01_pipeline",
            "if not Path(_k01_pipeline.__file__).resolve().is_relative_to(_BUNDLE_DIR.resolve()):",
            "    raise RuntimeError('Notebook did not import bundled authoritative K01 source')",
            "print('Bundled source modules loaded and verified.')",
        ]
    )
    cells.append(_cell_code("cell-modules-load", after_modules))
    config_cell = "\n".join(
        [
            f"K01_CONFIG_RAW_TEXT = {json.dumps(config_raw_text)}",
            f"M3_VALIDATION_CONFIG_RAW_TEXT = {json.dumps(m3_cfg_raw_text)}",
            f"_EXPECTED_K01_CONFIG_FILE_SHA = {config_file_sha!r}",
            f"_EXPECTED_M3_CONFIG_FILE_SHA = {m3_cfg_sha!r}",
            "if hashlib.sha256(K01_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K01_CONFIG_FILE_SHA:",
            "    raise RuntimeError('Embedded K01 configuration checksum mismatch')",
            "if hashlib.sha256(M3_VALIDATION_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_M3_CONFIG_FILE_SHA:",
            "    raise RuntimeError('Embedded M3 validation configuration checksum mismatch')",
            "K01_CONFIG = json.loads(K01_CONFIG_RAW_TEXT)",
            "_k01_pipeline.load_k01_config(K01_CONFIG)",
            "print('Embedded locked configuration verified.')",
        ]
    )
    cells.append(_cell_code("cell-config", config_cell))
    run_cell = "\n".join(
        [
            "def discover_k01_data_root(search_root='/kaggle/input'):",
            "    override = os.environ.get('K01_DATA_ROOT')",
            "    if override:",
            "        root = Path(override)",
            "        if not (root / 'train.csv').is_file() or not (root / 'test.csv').is_file():",
            "            raise RuntimeError('Configured K01_DATA_ROOT lacks train.csv/test.csv')",
            "        return root.resolve()",
            "    search = Path(search_root)",
            "    if not search.is_dir():",
            "        raise RuntimeError('K01_DATA_ROOT is not configured and /kaggle/input is unavailable')",
            "    candidates = []",
            "    for train_csv in sorted(search.rglob('train.csv')):",
            "        parent = train_csv.parent",
            "        if (parent / 'test.csv').is_file() and (parent / 'train').is_dir() and (parent / 'test').is_dir():",
            "            candidates.append(parent.resolve())",
            "    unique = sorted(set(candidates))",
            "    if len(unique) != 1:",
            "        raise RuntimeError('Expected exactly one competition data root under /kaggle/input; found ' + str(len(unique)))",
            "    return unique[0]",
            "",
            "DATA_ROOT = discover_k01_data_root()",
            "INFERENCE_ROOT = Path(os.environ.get('K01_INFERENCE_ROOT', str(DATA_ROOT))).resolve()",
            "INFERENCE_SPLIT = os.environ.get('K01_INFERENCE_SPLIT', 'test')",
            "SUBMISSION_PATH = Path(os.environ.get('K01_SUBMISSION_PATH', '/kaggle/working/submission.csv'))",
            "",
            "K01_RESULT = _k01_pipeline.run_k01_calibration(",
            "    data_root=DATA_ROOT,",
            "    k01_config=K01_CONFIG,",
            "    validation_config_raw_text=M3_VALIDATION_CONFIG_RAW_TEXT,",
            "    inference_root=INFERENCE_ROOT,",
            "    inference_split=INFERENCE_SPLIT,",
            "    output_path=SUBMISSION_PATH,",
            "    return_artifacts=True,",
            ")",
            "_K01_SUMMARY = _k01_pipeline.aggregate_run_summary(K01_RESULT)",
            "print(json.dumps(_K01_SUMMARY, indent=2, sort_keys=True))",
            "if K01_RESULT.submission_path is None or not Path(K01_RESULT.submission_path).is_file():",
            "    raise RuntimeError('Submission file was not written')",
            "print('READY_FOR_MANUAL_SUBMISSION: ' + str(Path(K01_RESULT.submission_path)))",
        ]
    )
    cells.append(_cell_code("cell-run", run_cell))
    cells.append(
        _cell_markdown(
            "cell-final",
            "\n".join(
                [
                    "## Owner execution notes",
                    "",
                    "1. Run all cells in a Kaggle CPU notebook with the competition data attached and internet disabled.",
                    "2. The notebook dynamically resolves the competition input root under `/kaggle/input` or uses `K01_DATA_ROOT` if explicitly set.",
                    "3. Expected output: `/kaggle/working/submission.csv` (UTF-8, exactly `USUBJID,prediction`), validated against the dynamic `test.csv` cohort and, when present, `sample_submission.csv`.",
                    "4. Do not modify the locked model configuration, feature blocks or preprocessing policy based on public leaderboard feedback.",
                    "5. If any dependency/import or validation check fails, stop and report the error rather than installing from the internet or substituting another model.",
                ]
            ),
        )
    )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
            "k01": {
                "schema_version": K01_CONFIG_SCHEMA,
                "pipeline_version": K01_PIPELINE_VERSION,
                "generator_version": K01_NOTEBOOK_GENERATOR_VERSION,
                "candidate_id": config["candidate_id"],
                "locked_config_sha256": config_file_sha,
                "code_only": True,
                "contains_patient_data": False,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_file = Path(notebook_path)
    if not notebook_file.is_absolute():
        notebook_file = root / notebook_file
    notebook_file.parent.mkdir(parents=True, exist_ok=True)
    notebook_text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    notebook_file.write_text(notebook_text, encoding="utf-8")
    notebook_bytes = notebook_file.read_bytes()
    provenance = {
        "schema_version": K01_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "generator_version": K01_NOTEBOOK_GENERATOR_VERSION,
        "notebook_path": notebook_file.relative_to(root).as_posix()
        if notebook_file.is_relative_to(root)
        else notebook_file.as_posix(),
        "notebook_sha256": sha256_bytes(notebook_bytes),
        "notebook_size_bytes": len(notebook_bytes),
        "code_only": True,
        "notebook_has_outputs": False,
        "execution_counts_present": False,
        "cell_counts": {
            "total": len(cells),
            "markdown": sum(1 for c in cells if c["cell_type"] == "markdown"),
            "code": sum(1 for c in cells if c["cell_type"] == "code"),
        },
        "locked_config_path": config_file.relative_to(root).as_posix()
        if config_file.is_relative_to(root)
        else config_file.as_posix(),
        "locked_config_file_sha256": config_file_sha,
        "locked_config_canonical_sha256": config_sha_canonical,
        "m3_validation_config_path": m3_cfg_path.relative_to(root).as_posix()
        if m3_cfg_path.is_relative_to(root)
        else m3_cfg_path.as_posix(),
        "m3_validation_config_sha256": m3_cfg_sha,
        "embedded_modules": embedded_meta,
        "embedded_module_count": len(embedded_meta),
        "embedded_data_policy": {
            "raw_competition_records_embedded": False,
            "patient_identifiers_embedded": False,
            "patient_level_oof_predictions_embedded": False,
            "precomputed_test_predictions_embedded": False,
            "credentials_or_tokens_embedded": False,
            "external_internet_runtime_access_required": False,
        },
        "dynamic_inference_contract": {
            "test_patient_count_hardcoded": False,
            "patient_identities_hardcoded": False,
            "hidden_test_cohort_size_assumed": False,
            "supplementary_tables_read_dynamically": True,
            "empty_or_sparse_tables_supported": True,
            "exact_id_string_preservation": True,
            "output_path": "/kaggle/working/submission.csv",
        },
        "runtime_dependency_manifest": {
            "required": ["numpy", "pandas", "scipy", "lifelines"],
            "intentionally_absent": ["xgboost", "xgboost-cpu", "torch", "tensorflow", "sklearn"],
            "kaggle_environment_verified": False,
            "local_environment_verified": "python3.13.7 with pinned local requirements; offline mechanism tested",
            "offline_wheelhouse_fallback_dir_env": "K01_OFFLINE_WHEEL_DIR",
            "offline_wheelhouse_default_path": "/kaggle/input/k01-offline-wheels",
            "internet_install_attempted": False,
        },
        "source_provenance": {
            "repository_commit": config["starting_checkpoint"],
            "source_root": "src",
            "source_file_hashes_sha256": sha256_bytes(
                json.dumps(
                    {m["path"]: m["sha256"] for m in embedded_meta},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ),
        },
    }
    if provenance_path is not None:
        prov_file = Path(provenance_path)
        if not prov_file.is_absolute():
            prov_file = root / prov_file
        prov_file.parent.mkdir(parents=True, exist_ok=True)
        prov_file.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def execute_k01_notebook(
    notebook_path: str | Path,
    *,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute notebook code cells deterministically in a clean Python namespace.

    Captures stdout. Restores sys.modules/sys.path/os.environ after execution so tests
    and parity tools can compare against the local authoritative package.
    """

    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    if any(cell.get("outputs") for cell in notebook["cells"] if cell.get("cell_type") == "code"):
        raise RuntimeError("K01 notebook is expected to be code-only with no stored outputs")
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "novartis_pfs" or name.startswith("novartis_pfs.")
    }
    for name in list(sys.modules):
        if name == "novartis_pfs" or name.startswith("novartis_pfs."):
            del sys.modules[name]
    saved_path = list(sys.path)
    saved_env = {}
    overrides = dict(env_overrides or {})
    for key, value in overrides.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = str(value)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    stdout_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            for idx, source in enumerate(code_cells):
                code = compile(source, f"<k01-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
        result = namespace.get("K01_RESULT")
        if result is None:
            raise RuntimeError("Notebook execution did not produce K01_RESULT")
        return namespace, stdout_buffer.getvalue()
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name == "novartis_pfs" or name.startswith("novartis_pfs."):
                del sys.modules[name]
        sys.modules.update(saved_modules)
        for key, old in saved_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
