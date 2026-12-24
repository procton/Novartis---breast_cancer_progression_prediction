"""Deterministic generator and provenance verifier for M8B research notebooks.

Generated notebooks contain ordinary plain-Python source cells exported from
authoritative local modules. They are research-only: no leaderboard output
file, no hosted inference, no runtime package installation, no automatic model
download and no internet access are permitted.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from novartis_pfs.m8b.config import load_m8b_config, sha256_bytes, sha256_file
from novartis_pfs.m8b.research_inputs import (
    RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
    RESEARCH_INPUT_PREPARATION_DIR,
    RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
)
from novartis_pfs.m8b.results import RESULT_WRITER_VERSION
from novartis_pfs.m8b.source_export import export_m8b_readable_source

NOTEBOOK_SCHEMA = "m8b-research-notebook-provenance-v1"
GENERATOR_VERSION = "m8b-research-notebook-generator-v2"
SOURCE_EXPORTER_VERSION = "m8b-readable-source-exporter-v1"
DATE = "2026-12-24"
MAX_RESEARCH_NOTEBOOK_SIZE_BYTES = 900_000
PREFLIGHT_NOTEBOOK_NAME = "m8b_gpu_preflight.ipynb"
SCREENING_NOTEBOOK_NAME = "m8b_gpu_foundation_screening.ipynb"
STAGE_C_NOTEBOOK_NAME = "m8b_gpu_stage_c_validation.ipynb"
STAGE_D_NOTEBOOK_NAME = "m8b_gpu_stage_d_robustness.ipynb"
STAGE_C_PROVENANCE_RELATIVE_PATH = "reports/m8b_gpu_stage_c_validation_notebook_provenance.json"
STAGE_D_PROVENANCE_RELATIVE_PATH = "reports/m8b_gpu_stage_d_robustness_notebook_provenance.json"

PREFLIGHT_SECTIONS: tuple[tuple[int, str, str], ...] = (
    (1, "configuration", "Configuration, imports and locked inputs"),
    (2, "authoritative-source", "Authoritative runtime, adapter, native model and preflight source"),
    (3, "runtime-verification", "Runtime dependency, GPU and data-root verification"),
    (4, "synthetic-preflight", "Synthetic preflight execution and profiling"),
    (5, "result-export", "Checksum-verifiable result export"),
    (6, "owner-notes", "Owner execution notes"),
)

SCREENING_SECTIONS: tuple[tuple[int, str, str], ...] = (
    (1, "configuration", "Configuration, imports and locked inputs"),
    (2, "authoritative-source", "Authoritative feature, target, adapter and protocol source"),
    (3, "runtime-verification", "Runtime dependency, GPU, data-root and checkpoint verification"),
    (4, "frozen-validation", "Frozen M3 validation reconstruction check"),
    (5, "campaign-execution", "Resumable research campaign execution"),
    (6, "result-export", "Checksum-verifiable result export"),
    (7, "owner-notes", "Owner execution notes"),
)

_PREFLIGHT_SECTION_ROOTS: dict[int, tuple[tuple[str, tuple[str, ...]], ...]] = {
    1: (
        (
            "novartis_pfs.m8b.config",
            (
                "M8B_CONFIG_SCHEMA", "M8B_STARTING_CHECKPOINT", "M8B_K03_CONFIG_SHA256",
                "M8B_M3_CONFIG_SHA256", "M8B_M3_MANIFEST_SHA256", "M8B_ROBUSTNESS_PROTOCOL_SHA256",
                "SUPPORTED_MODEL_KINDS", "GPU_MODEL_KINDS", "CPU_MODEL_KINDS", "GPU_FAMILIES",
                "CPU_FAMILIES", "BLOCKED_FAMILIES", "REQUIRED_ASSET_PINS", "BLOCKED_ASSET_PINS",
                "M8BConfigError", "sha256_bytes", "sha256_file", "canonical_json", "load_m8b_config",
                "candidate_by_id", "assert_candidate_executable", "select_stage_candidates",
            ),
        ),
    ),
    2: (
        (
            "novartis_pfs.m8b.runtime",
            (
                "M8B_REQUIRED_SUPPLEMENTARY_TABLES", "M8BRuntimeError", "sha256_file",
                "canonical_json_sha256", "parse_version_tuple", "version_satisfies",
                "validate_training_only_data_root", "resolve_competition_data_root",
                "verify_checkpoint_file", "resolve_model_source_root", "resolve_model_workspace_root",
                "prepare_model_asset_workspace", "resolve_asset_root", "verify_runtime_dependencies",
                "verify_torch_cuda_tensor_execution", "run_fresh_process_import_diagnostics",
                "assert_research_path_allowed", "source_text_references_hidden_test",
            ),
        ),
    ),
    3: (
        (
            "novartis_pfs.m8b.adapters",
            (
                "ModelAdapterError", "BlockedModelError", "AdapterDependencyError",
                "verify_candidate_asset_files", "OfficialMitraBackend", "OfficialTabICLBackend",
                "MitraV2Adapter", "TabICLV2Adapter", "NativeSurvivalAdapter", "CpuCandidateAdapter",
                "build_candidate_adapter",
            ),
        ),
        (
            "novartis_pfs.m8b.native_survival",
            (
                "NativeSurvivalError", "assign_time_bins", "discrete_time_negative_log_likelihood_numpy",
                "comparable_pair_mask", "pairwise_ranking_loss_numpy", "discrete_time_objective_numpy",
                "predict_rmst_from_hazards_numpy", "risk_from_interval_hazards_numpy",
                "encoded_column_block_map", "build_block_layout", "compute_block_presence_masks",
                "NATIVE_INFERENCE_PARITY_TOLERANCE", "NATIVE_INFERENCE_PARITY_RANK_MIN",
                "NATIVE_HISTORICAL_CROSS_DEVICE_TRAINING_EVIDENCE_NOTE",
                "native_independent_cross_device_training_sensitivity_record",
                "build_native_survival_model", "fit_predict_native_torch",
            ),
        ),
    ),
    4: (
        (
            "novartis_pfs.m8b.preflight",
            (
                "PREFLIGHT_SPEC_VERSION", "PREFLIGHT_CANDIDATE_SCHEMA", "PREFLIGHT_SUITE_SCHEMA",
                "PREFLIGHT_STATE_SCHEMA", "PREFLIGHT_IMPLEMENTATION_VERSION",
                "CPU_GPU_TRAINING_PARITY_STATUS", "PREFLIGHT_TOLERANCE", "PREFLIGHT_SEED", "PreflightError",
                "make_synthetic_preflight_fixture", "spearman_correlation",
                "preflight_execution_signature", "preflight_candidates_for_config",
                "candidate_is_excluded_from_execution",
                "run_preflight_for_candidate", "collect_gpu_environment",
                "representative_preflight_candidates", "run_preflight_suite",
                "estimate_campaign_resources_from_preflight",
            ),
        ),
    ),
    5: (
        (
            "novartis_pfs.m8b.results",
            (
                "RESULT_BUNDLE_SCHEMA", "RESULT_BUNDLE_TYPES", "RESULT_WRITER_VERSION", "ResultBundleError",
                "canonical_json_bytes", "payload_digest", "validate_public_payload",
                "build_result_bundle_payload", "wrap_bundle_file", "write_result_bundle",
                "verify_result_bundle_file",
            ),
        ),
    ),
}

_CAMPAIGN_RESULTS_ROOTS: dict[int, tuple[tuple[str, tuple[str, ...]], ...]] = {
    5: _PREFLIGHT_SECTION_ROOTS[5],
}


def _campaign_section_roots(phase_runner: str, include_phase_authorization: bool) -> dict[int, tuple[tuple[str, tuple[str, ...]], ...]]:
    protocol_symbols: list[str] = [
        "PROTOCOL_VERSION", "CHECKPOINT_SCHEMA", "ResearchProtocolError", "FrozenResearchProtocol",
        "load_frozen_research_protocol", "load_training_only_feature_bases",
        phase_runner,
    ]
    if include_phase_authorization:
        protocol_symbols.append("enforce_phase_authorization")
    return {
        1: _PREFLIGHT_SECTION_ROOTS[1],
        2: _PREFLIGHT_SECTION_ROOTS[2],
        4: (
            (
                "novartis_pfs.m8b.protocol",
                tuple(protocol_symbols),
            ),
        ),
        5: _CAMPAIGN_RESULTS_ROOTS[5],
    }


_SCREENING_SECTION_ROOTS = _campaign_section_roots("run_stage_b_screening_phase", include_phase_authorization=False)
_SCREENING_SECTION_ROOTS[4] = (
    (
        "novartis_pfs.m8b.protocol",
        (
            "PROTOCOL_VERSION", "CHECKPOINT_SCHEMA", "ResearchProtocolError", "FrozenResearchProtocol",
            "load_frozen_research_protocol", "load_training_only_feature_bases",
            "verify_preflight_execution_gate", "run_stage_b_screening_phase",
        ),
    ),
)
_STAGE_C_SECTION_ROOTS = _campaign_section_roots("run_stage_c_validation_phase", include_phase_authorization=True)
_STAGE_D_SECTION_ROOTS = _campaign_section_roots("run_stage_d_robustness_phase", include_phase_authorization=True)
STAGE_C_SECTIONS: tuple[tuple[int, str, str], ...] = SCREENING_SECTIONS
STAGE_D_SECTIONS: tuple[tuple[int, str, str], ...] = SCREENING_SECTIONS

_FORBIDDEN_IMPORTS = frozenset(
    {
        "base64", "zlib", "zipimport", "novartis_pfs", "tabpfn", "tabfm", "tabdpt",
        "requests", "urllib", "http", "socket",
    }
)
_FORBIDDEN_RUNTIME_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("encoded_source_literal", r"\bbase64\b"),
    ("compressed_source_payload", r"\bzlib\b"),
    ("embedded_zip_or_module_reconstruction", r"\b(?:zipfile|zipimport|spec_from_file_location|exec_module)\b"),
    ("dynamic_source_execution", r"(?<![A-Za-z0-9_\.])(?:exec|eval)\s*\("),
    ("runtime_package_install", r"wheelhouse|find-links|pip\s+install|python\s+-m\s+pip"),
    ("unsafe_shell_execution", r"shell\s*=\s*True|\bos\.system\s*\(|\bos\.popen\s*\("),
    ("long_encoded_payload_literal", r"[A-Za-z0-9+/]{500,}={0,2}"),
    ("leaderboard_output", r"submission\.csv|kaggle\s+competitions\s+submit|\.submit\s*\("),
    ("automatic_model_download", r"hf_hub_download|snapshot_download|allow_auto_download\s*=\s*True|from_pretrained\s*\("),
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
        "source": source.rstrip("\n").splitlines(keepends=True) if source.strip() else [],
    }


def _add_exported_cells(composer: "_Composer", entries: Sequence[dict[str, Any]], notebook_section: int, prefix: str) -> None:
    if not entries:
        return
    chunks: list[list[tuple[dict[str, Any], str]]] = []
    current: list[tuple[dict[str, Any], str]] = []
    current_lines = 0
    for entry in entries:
        comment = (
            f"# Authoritative source: {entry['source_file']}:{entry['source_line_start']}-{entry['source_line_end']} | "
            f"{entry['kind']} {', '.join(entry['symbols'])} | definition sha256 {entry['source_definition_sha256'][:16]}"
        )
        block = comment + "\n" + entry["source"]
        if entry.get("aliases"):
            block += "\n# Resolved local import aliases:\n" + "\n".join(entry["aliases"])
        block_lines = block.count("\n") + 1
        if current and current_lines + block_lines > 200:
            chunks.append(current)
            current = []
            current_lines = 0
        current.append((entry, block))
        current_lines += block_lines
    if current:
        chunks.append(current)
    for chunk_no, chunk in enumerate(chunks, start=1):
        cell_id = f"{prefix}-s{notebook_section:02d}-src-{chunk_no:02d}"
        parts = ["from __future__ import annotations", "", f"# Authoritative exported definitions for research notebook section {notebook_section}."]
        for _entry, block in chunk:
            parts.append(block)
        source = "\n\n".join(parts) + "\n"
        index = composer.add_code(
            cell_id,
            source,
            section=notebook_section,
            role="exported_source_definitions",
            description="Verbatim authoritative local repository source definitions in dependency order.",
        )
        composer.section_code.setdefault(notebook_section, []).append((index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (index, cell_id)


class _Composer:
    def __init__(self) -> None:
        self.cells: list[dict[str, Any]] = []
        self.generated_cells: list[dict[str, Any]] = []
        self.section_markdown: dict[int, tuple[int, str]] = {}
        self.section_code: dict[int, list[tuple[int, str]]] = {}
        self.node_cell: dict[tuple[str, int, int], tuple[int, str]] = {}

    @property
    def next_index(self) -> int:
        return len(self.cells)

    def add_markdown(self, cell_id: str, text: str, *, section: int | None = None) -> int:
        index = self.next_index
        self.cells.append(_cell_markdown(cell_id, text))
        if section is not None:
            self.section_markdown[section] = (index, cell_id)
        return index

    def add_code(self, cell_id: str, source: str, *, section: int, role: str, description: str) -> int:
        index = self.next_index
        self.cells.append(_cell_code(cell_id, source))
        self.generated_cells.append(
            {
                "cell_index": index,
                "cell_id": cell_id,
                "section": section,
                "role": role,
                "description": description,
                "source_kind": "authoritative_repository_definitions" if role == "exported_source_definitions" else "notebook_generated_utility",
            }
        )
        self.section_code.setdefault(section, []).append((index, cell_id))
        return index


def validate_research_notebook_cells(cells: Sequence[Mapping[str, Any]], sections: Sequence[tuple[int, str, str]]) -> dict[str, Any]:
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    markdown_text = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    local_project_imports: list[str] = []
    forbidden_imports: list[str] = []
    forbidden_calls: list[str] = []
    future_annotations_every_cell = True
    stored_outputs_present = any(bool(cell.get("outputs")) for cell in code_cells)
    execution_counts_present = any(cell.get("execution_count") is not None for cell in code_cells)
    for cell in code_cells:
        source = "".join(cell["source"])
        try:
            compile(source, f"<{cell['id']}>", "exec")
        except SyntaxError as exc:
            raise RuntimeError(f"Generated research code cell does not compile: {cell['id']}") from exc
        tree = ast.parse(source)
        has_future = bool(tree.body) and isinstance(tree.body[0], ast.ImportFrom) and tree.body[0].module == "__future__" and any(alias.name == "annotations" for alias in tree.body[0].names)
        if not has_future:
            future_annotations_every_cell = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "novartis_pfs":
                        local_project_imports.append(alias.name)
                    if top in _FORBIDDEN_IMPORTS:
                        forbidden_imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                if node.level > 0 or module_name == "novartis_pfs" or module_name.startswith("novartis_pfs."):
                    local_project_imports.append(module_name or f"relative:{node.level}")
                top = module_name.split(".")[0]
                if top in _FORBIDDEN_IMPORTS:
                    forbidden_imports.append(module_name)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_RUNTIME_CALLS:
                    forbidden_calls.append(node.func.id)
    full_text = "\n".join("".join(cell["source"]) for cell in code_cells)
    pattern_hits: dict[str, int] = {}
    for name, pattern in _FORBIDDEN_TEXT_PATTERNS:
        hits = re.findall(pattern, full_text, flags=re.IGNORECASE)
        if hits:
            pattern_hits[name] = len(hits)
    section_headings = {str(section): f"## {section}. {title}" in markdown_text for section, _key, title in sections}
    all_sections = all(section_headings.values())
    passed = (
        not local_project_imports
        and not forbidden_imports
        and not forbidden_calls
        and not pattern_hits
        and all_sections
        and future_annotations_every_cell
        and not stored_outputs_present
        and not execution_counts_present
    )
    scan = {
        "code_cell_count": len(code_cells),
        "markdown_cell_count": len(cells) - len(code_cells),
        "all_code_cells_compile": True,
        "future_annotations_in_every_code_cell": future_annotations_every_cell,
        "plain_readable_python_source": True,
        "stored_outputs_present": stored_outputs_present,
        "execution_counts_present": execution_counts_present,
        "local_project_import_nodes": sorted(set(local_project_imports)),
        "forbidden_import_nodes": sorted(set(forbidden_imports)),
        "forbidden_dynamic_call_nodes": sorted(set(forbidden_calls)),
        "forbidden_text_pattern_hits": pattern_hits,
        "all_section_headings_present": all_sections,
        "section_headings_present": section_headings,
        "no_prohibited_source_mechanisms": passed,
    }
    if not passed:
        raise RuntimeError("Generated research notebook failed readable-source policy validation: " + json.dumps(scan, sort_keys=True))
    return scan


def _imports_cell(exported: Any, required_modules: Sequence[str]) -> str:
    third = set(exported.external_imports)
    third.update(
        {
            "import numpy as np",
            "import pandas as pd",
            "import scipy",
            "import sklearn",
            "import torch",
            "import mitra_finetune",
            "import tabicl",
            "import autogluon",
            "import autogluon.tabular",
            "import tabarena",
            "import lifelines",
            "from lifelines.utils import concordance_index",
        }
    )
    third_modules = sorted(line for line in third if line.startswith("import "))
    third_froms = sorted(line for line in third if line.startswith("from "))
    lines = [
        "from __future__ import annotations",
        "",
        "# Standard-library imports required by authoritative research definitions.",
        *sorted(exported.stdlib_imports),
        "import platform",
        "import sys",
        "import time",
        "",
        "# Required pinned third-party direct imports configured via Kaggle Install dependencies.",
        *third_modules,
        *third_froms,
        "",
        "print('RESEARCH_NOTEBOOK_IMPORTS_READY', platform.python_version(), sys.platform)",
    ]
    return "\n".join(lines) + "\n"


def _module_versions_cell() -> str:
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            "def _research_module_version(module, distribution):",
            "    value = getattr(module, '__version__', None)",
            "    if value is None:",
            "        value = importlib_metadata.version(distribution)",
            "    return str(value)",
            "",
            "_MODULE_VERSIONS = {",
            "    'numpy': _research_module_version(np, 'numpy'),",
            "    'pandas': _research_module_version(pd, 'pandas'),",
            "    'scipy': _research_module_version(scipy, 'scipy'),",
            "    'sklearn': _research_module_version(sklearn, 'scikit-learn'),",
            "    'torch': _research_module_version(torch, 'torch'),",
            "    'mitra_finetune': _research_module_version(mitra_finetune, 'mitra-finetune'),",
            "    'autogluon': _research_module_version(autogluon, 'autogluon.tabular'),",
            "    'tabicl': _research_module_version(tabicl, 'tabicl'),",
            "    'lifelines': _research_module_version(lifelines, 'lifelines'),",
            "}",
            "print('LOADED_RESEARCH_MODULE_VERSIONS', json.dumps(_MODULE_VERSIONS, sort_keys=True))",
        ]
    ) + "\n"


def _research_inputs_cell(external_inputs: Sequence[Mapping[str, Any]]) -> str:
    pins = {
        str(item["path"]): {
            "constant_name": str(item["constant_name"]),
            "sha256": str(item["sha256"]),
            "size_bytes": int(item["size_bytes"]),
        }
        for item in external_inputs
    }
    lines = [
        "from __future__ import annotations",
        "",
        "# Static configuration, validation and manifest metadata are loaded from the attached private",
        "# Kaggle dataset (never downloaded, never embedded as encoded source). Exact sizes and SHA-256",
        "# fingerprints are independently pinned below and verified before any use.",
        f"_M8B_RESEARCH_INPUT_DEFAULT_ROOT = {RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT!r}",
        f"_M8B_RESEARCH_INPUT_ROOT_ENV = {RESEARCH_INPUT_ROOT_OVERRIDE_ENV!r}",
        "RESEARCH_INPUT_ROOT = Path(os.environ.get(_M8B_RESEARCH_INPUT_ROOT_ENV, _M8B_RESEARCH_INPUT_DEFAULT_ROOT))",
        "if not RESEARCH_INPUT_ROOT.is_dir():",
        "    raise RuntimeError('M8B research input dataset directory not found: ' + str(RESEARCH_INPUT_ROOT) + '. Attach the private dataset at ' + _M8B_RESEARCH_INPUT_DEFAULT_ROOT + ' or set ' + _M8B_RESEARCH_INPUT_ROOT_ENV + '.')",
        "_M8B_RESEARCH_INPUT_PINS = " + json.dumps(pins, indent=4, sort_keys=True),
        "_M8B_RESEARCH_INPUT_TEXTS = {}",
        "_M8B_RESEARCH_INPUT_VERIFIED = {}",
        "for _relative_path, _pin in _M8B_RESEARCH_INPUT_PINS.items():",
        "    _input_path = RESEARCH_INPUT_ROOT / _relative_path",
        "    if not _input_path.is_file():",
        "        raise RuntimeError('Missing required M8B research input file: ' + str(_input_path) + ' (expected relative path ' + _relative_path + ')')",
        "    _raw_bytes = _input_path.read_bytes()",
        "    if len(_raw_bytes) != int(_pin['size_bytes']):",
        "        raise RuntimeError('M8B research input size mismatch for ' + _relative_path + ': expected ' + str(_pin['size_bytes']) + ', got ' + str(len(_raw_bytes)))",
        "    _digest = hashlib.sha256(_raw_bytes).hexdigest()",
        "    if _digest != _pin['sha256']:",
        "        raise RuntimeError('M8B research input SHA-256 mismatch for ' + _relative_path + ': expected ' + str(_pin['sha256']) + ', got ' + str(_digest))",
        "    try:",
        "        _text = _raw_bytes.decode('utf-8')",
        "    except UnicodeDecodeError as exc:",
        "        raise RuntimeError('M8B research input is not valid UTF-8: ' + _relative_path) from exc",
        "    _M8B_RESEARCH_INPUT_TEXTS[_relative_path] = _text",
        "    _M8B_RESEARCH_INPUT_VERIFIED[_relative_path] = {'path': str(_input_path), 'size_bytes': len(_raw_bytes), 'sha256': _digest, 'constant_name': _pin['constant_name']}",
    ]
    for item in external_inputs:
        rel = str(item["path"])
        lines.append(f"{item['constant_name']} = _M8B_RESEARCH_INPUT_TEXTS[{rel!r}]")
    config_rel = next((str(i["path"]) for i in external_inputs if str(i["constant_name"]) == "CONFIG_RAW_TEXT"), None)
    if config_rel is not None:
        lines.extend(
            [
                "CONFIG_FILE_SHA256 = hashlib.sha256(CONFIG_RAW_TEXT.encode('utf-8')).hexdigest()",
                f"if CONFIG_FILE_SHA256 != _M8B_RESEARCH_INPUT_PINS[{config_rel!r}]['sha256']:",
                "    raise RuntimeError('Verified configuration contents do not match pinned SHA-256')",
            ]
        )
    lines.append("print('EXTERNAL_RESEARCH_INPUTS_VERIFIED', json.dumps({'root': str(RESEARCH_INPUT_ROOT), 'files': _M8B_RESEARCH_INPUT_VERIFIED}, sort_keys=True))")
    return "\n".join(lines) + "\n"


def _title_markdown(notebook_kind: str, config: Mapping[str, Any], config_sha: str) -> str:
    if notebook_kind == "preflight":
        title = "# M8B.1d.2 — GPU Research Preflight Notebook"
        purpose = (
            "This is a **research-only** notebook for private Kaggle GPU-only candidate-level preflight and profiling. "
            "It verifies pinned dependencies, CUDA availability and attached checkpoint hashes; runs deterministic synthetic examples; "
            "records CPU/GPU training parity explicitly as NOT_EVALUATED_GPU_ONLY (no redundant independent CPU foundation training); "
            "measures GPU memory/runtime with explicit per-backend telemetry limitations; checks risk direction, query order/batch composition "
            "on one fitted state, same-device independent-refit reproducibility separately, native same-fitted-state CPU/GPU inference parity "
            "with identical learned parameters, and preserves meaningful checks while persisting each candidate's evidence immediately for "
            "resumable candidate-level eligibility and component-evidence reuse. It excludes Mitra zero-shot candidates whose true upstream "
            "semantics could not be established, estimates campaign resources from measured preflight timings, and exports a checksum-verifiable "
            "Stage A bundle. It never produces a leaderboard output file."
        )
        run_note = "Run Section 1 through Section 5 top-to-bottom on a private GPU runtime with internet disabled; candidate evidence is persisted incrementally under the results root."
    elif notebook_kind == "screening":
        title = "# M8B.1d.2 — GPU Foundation Model Stage B Screening Notebook"
        purpose = (
            "This is a **research-only** notebook dedicated to accelerated resumable Kaggle GPU Stage B screening on the five frozen "
            "repeat-2027 outer folds of the M3 development partition. Stage B requires a successful applicable candidate-level Stage A GPU "
            "preflight bundle and admits only individually verified PASS candidates (unverified/failed/blocked candidates are skipped, never "
            "executed); eligible candidates run in priority order TabICLv2, eligible Mitra fine-tuning and native survival. For each eligible "
            "candidate the first frozen fold is executed, its result and resource telemetry persisted, runtime feasibility assessed, then "
            "remaining folds continue. Stage C validation and Stage D robustness execute only in their separate gated notebooks. It reads "
            "training data only, never accesses hidden test inputs, reconstructs frozen splits from `train.csv`, fits only on training "
            "partitions with fit-once/predict-many component lifecycles, and exports aggregate/checksum-verifiable bundles. It never produces a leaderboard output file."
        )
        run_note = (
            "Run top-to-bottom on a private GPU runtime with internet disabled. This notebook executes only Stage B (`stage_b_screen`). "
            "Stage C and Stage D require separate notebooks and explicit authorization following Stage B review."
        )
    elif notebook_kind == "stage_c_validation":
        title = "# M8B.1d.2 — GPU Foundation Model Stage C Validation Notebook"
        purpose = (
            "This is a **research-only** notebook dedicated to the Stage C extended 15-fold validation on the frozen M3 development "
            "partition. It requires explicit Architect/Owner authorization following Stage B review (`M8B_STAGE_C_AUTHORIZED=1` plus "
            "non-empty `M8B_AUTHORIZATION_REFERENCE`) and refuses to execute otherwise. It reuses valid Stage B 2027 clean checkpoints from "
            "the same private results directory when present and computes remaining frozen folds with fit-once/predict-many lifecycles and "
            "train-only fitting. It reads training data only, never accesses hidden test inputs, and never produces a leaderboard output file."
        )
        run_note = (
            "Run top-to-bottom on a private GPU runtime with internet disabled only after explicit authorization. "
            "This notebook executes only Stage C (`stage_c_validation`)."
        )
    elif notebook_kind == "stage_d_robustness":
        title = "# M8B.1d.2 — GPU Foundation Model Stage D Robustness Notebook"
        purpose = (
            "This is a **research-only** notebook dedicated to Stage D robustness and ensemble-readiness evaluation on the frozen M3 "
            "validation protocol. It requires explicit Architect/Owner authorization following Stage B review "
            "(`M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE`) and refuses to execute otherwise. Predeclared "
            "shortlisted candidates require complete Stage C clean checkpoints; Stage D performs one deterministic clean-pipeline refit per "
            "component per fold, verifies clean reproduction against accepted Stage C checkpoints within predeclared tolerances, and predicts "
            "clean plus all 13 frozen stress scenarios from that same fitted state. It reads training data only, never accesses hidden test "
            "inputs, reports registry robustness proxies only, and never produces a leaderboard output file."
        )
        run_note = (
            "Run top-to-bottom on a private GPU runtime with internet disabled only after explicit authorization. "
            "This notebook executes only Stage D (`stage_d_robustness`)."
        )
    else:
        raise RuntimeError(f"Unsupported M8B research notebook kind: {notebook_kind}")
    dep = config["gpu_runtime_dependencies"]
    deps = ", ".join(f"`{spec}`" for spec in dep["additional_kaggle_install_dependencies"])
    native = ", ".join(f"`{pkg}=={ver}`" for pkg, ver in dep["native_runtime_packages"].items())
    return "\n".join(
        [
            title,
            "",
            f"**Status:** M8B.1d.2 kernel-source-size hotfix on M8B.1d accelerated GPU research, M8B.1b Kaggle-native runtime profile and M8B.1c automatic approved-model asset resolution from accepted starting checkpoint `{config['starting_checkpoint']}`; "
            "K03 (`ENS_K02_XGBCOX_RANK`) remains the unchanged reference deployment champion.",
            f"**Locked configuration:** `configs/m8b_gpu_research.json` SHA-256 `{config_sha}` (unchanged; loaded from the private research-input dataset and verified by exact size and pinned SHA-256).",
            f"**Kaggle-native runtime profile:** `{dep['runtime_profile_id']}` v{dep['runtime_profile_version']} (Python {dep['python_requires']}; NVIDIA Tesla T4 compatible; BF16 and FlashAttention not required).",
            "",
            purpose,
            "",
            "**Research-only policy:** plain readable Python cells; no encoded/compressed source; no embedded ZIP; no runtime code reconstruction; "
            "no dynamic source execution; no local-project imports; no runtime package installation or downloads; no hosted inference; no internet access; "
            "no leaderboard prediction output. Blocked models (TabPFN 3.5/3.5-Fast, TabPFN v2 fallback, TabFM, TabDPT) remain disabled.",
            "",
            "**Data root (exact default):** `/kaggle/input/competitions/novartis-breastcancer`; override `M8B_DATA_ROOT`. "
            "**Research input metadata dataset (default):** `/kaggle/input/datasets/procton/m8b-research-inputs`; override `M8B_RESEARCH_INPUT_ROOT`. "
            "**Approved model source root (default):** `/kaggle/input/datasets/procton/m8b-approved-models`; override `M8B_MODEL_SOURCE_ROOT`. "
            "**Canonical model workspace (automatic):** `/kaggle/working/m8b-approved-models`; local override `M8B_MODEL_WORKSPACE_ROOT`, then `os.environ['M8B_MODEL_ROOT']` is set to the canonical root and `MODEL_ROOT = Path(os.environ['M8B_MODEL_ROOT'])`. "
            "**Results root:** `/kaggle/working/m8b_results`; override `M8B_RESULTS_ROOT`.",
            "",
            "**Native Kaggle packages verified in place and NOT to be replaced/upgraded:** " + native + ".",
            "**Additional dependencies to configure exactly in Kaggle Notebook Settings -> Install dependencies (never installed by this notebook):** " + deps + ".",
            "**Runtime verification:** strict separate distribution-metadata and imported-module version checks, explicit torch `+cu130` CUDA suffix verification, CUDA availability plus real GPU tensor execution, and fresh-process import diagnostics. Incompatible old checkpoints from prior runtime profiles are rejected loudly.",
            "**Automatic approved-model asset resolution:** before model initialization, required Mitra-v2 and TabICLv2 files are located recursively by locked filename/size/SHA-256 in the source directory and symlinked into the canonical workspace layout (`mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt`). Existing verified symlinks are reused, conflicts/ambiguity/missing/invalid files fail loudly, the read-only source directory is never modified, and blocked model families are never attached, discovered for execution or loaded. No manual path editing or symlink creation is required.",
            "",
            run_note,
        ]
    )


def _section_heading(section: int, title: str, description: str) -> str:
    return f"## {section}. {title}\n\n{description}"


def _exported_sections(exported: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for source_group in sorted(exported.sections):
        for entry in exported.sections[source_group]:
            item = dict(entry)
            item["source_group"] = source_group
            entries.append(item)
    return entries


def _provenance_and_notebook(
    *,
    root: Path,
    notebook_kind: str,
    notebook_path: Path,
    provenance_path: Path,
    config_path: Path,
    config: Mapping[str, Any],
    config_sha: str,
    external_inputs: Sequence[Mapping[str, Any]],
    exported: Any,
    composer: _Composer,
    validation_scan: Mapping[str, Any],
    sections: Sequence[tuple[int, str, str]],
    notes_markdown: str,
    extra_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    section_titles = {section: title for section, _key, title in sections}
    section_keys = {section: key for section, key, _title in sections}
    source_definitions: list[dict[str, Any]] = []
    for entry in _exported_sections(exported):
        cell_index, cell_id = composer.node_cell[entry["key"]]
        source_definitions.append(
            {
                "notebook_cell_index": cell_index,
                "notebook_cell_id": cell_id,
                "notebook_section": 2,
                "source_group": entry["source_group"],
                "source_file": entry["source_file"],
                "source_module": entry["source_module"],
                "symbols": entry["symbols"],
                "primary_name": entry["primary_name"],
                "kind": entry["kind"],
                "source_line_start": entry["source_line_start"],
                "source_line_end": entry["source_line_end"],
                "source_file_sha256": entry["source_file_sha256"],
                "source_definition_sha256": entry["source_definition_sha256"],
                "equivalent_source_definitions": entry["equivalent_source_definitions"],
                "aliases": entry["aliases"],
            }
        )
    file_map = {path: meta["sha256"] for path, meta in sorted(exported.source_files.items())}
    file_hashes_sha = sha256_bytes(json.dumps(file_map, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    definition_rows = sorted(
        (item["source_file"], item["source_line_start"], item["primary_name"], item["source_definition_sha256"])
        for item in source_definitions
    )
    definition_hashes_sha = sha256_bytes(json.dumps(definition_rows, separators=(",", ":")).encode("utf-8"))
    section_payload = []
    for section, key, title in sections:
        md_index, md_id = composer.section_markdown[section]
        code_cells = composer.section_code.get(section, [])
        section_payload.append(
            {
                "section": section,
                "key": key,
                "title": title,
                "markdown_cell_index": md_index,
                "markdown_cell_id": md_id,
                "code_cell_indices": [index for index, _cid in code_cells],
                "code_cell_ids": [cid for _index, cid in code_cells],
                "source_definition_count": sum(1 for item in source_definitions if item["notebook_section"] == section),
            }
        )
    kind_counts: dict[str, int] = {}
    for item in source_definitions:
        kind_counts[item["kind"]] = kind_counts.get(item["kind"], 0) + 1
    notebook = {
        "cells": composer.cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "m8b_research": {
                "milestone": "M8B.1",
                "notebook_kind": notebook_kind,
                "schema_version": NOTEBOOK_SCHEMA,
                "generator_version": GENERATOR_VERSION,
                "source_exporter_version": SOURCE_EXPORTER_VERSION,
                "plain_readable_source": True,
                "contains_patient_data": False,
                "code_only": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    notebook_bytes = notebook_text.encode("utf-8")
    serialized_size_bytes = len(notebook_bytes)
    if serialized_size_bytes > MAX_RESEARCH_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"Generated research notebook {notebook_kind!r} serialized size {serialized_size_bytes} bytes exceeds "
            f"maximum allowed {MAX_RESEARCH_NOTEBOOK_SIZE_BYTES} bytes: {notebook_path}"
        )
    notebook_path.write_bytes(notebook_bytes)
    code_source_size_bytes = sum(
        len("".join(cell["source"]).encode("utf-8"))
        for cell in composer.cells
        if cell["cell_type"] == "code"
    )
    markdown_source_size_bytes = sum(
        len("".join(cell["source"]).encode("utf-8"))
        for cell in composer.cells
        if cell["cell_type"] == "markdown"
    )
    total_source_size_bytes = code_source_size_bytes + markdown_source_size_bytes
    provenance = {
        "schema_version": NOTEBOOK_SCHEMA,
        "date": DATE,
        "milestone": "M8B.1",
        "notebook_kind": notebook_kind,
        "starting_repository_commit": config["starting_checkpoint"],
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": _rel(root, config_path),
        "config_sha256": config_sha,
        "notebook_path": _rel(root, notebook_path),
        "notebook_sha256": sha256_bytes(notebook_bytes),
        "notebook_size_bytes": serialized_size_bytes,
        "serialized_size_bytes": serialized_size_bytes,
        "code_source_size_bytes": code_source_size_bytes,
        "markdown_source_size_bytes": markdown_source_size_bytes,
        "total_source_size_bytes": total_source_size_bytes,
        "notebook_json_envelope_bytes": serialized_size_bytes - total_source_size_bytes,
        "max_serialized_size_bytes": MAX_RESEARCH_NOTEBOOK_SIZE_BYTES,
        "size_limit_enforced": True,
        "within_size_limit": serialized_size_bytes <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES,
        "generator_version": GENERATOR_VERSION,
        "source_exporter_version": SOURCE_EXPORTER_VERSION,
        "code_only": True,
        "notebook_has_outputs": False,
        "execution_counts_present": False,
        "cell_counts": {
            "total": len(composer.cells),
            "markdown": sum(1 for c in composer.cells if c["cell_type"] == "markdown"),
            "code": sum(1 for c in composer.cells if c["cell_type"] == "code"),
        },
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "source_root": "src",
            "exporter_version": SOURCE_EXPORTER_VERSION,
            "source_file_count": len(exported.source_files),
            "source_files": [{"path": path, **meta} for path, meta in sorted(exported.source_files.items())],
            "source_file_hashes_sha256": file_hashes_sha,
            "source_definition_count": len(source_definitions),
            "original_source_definition_count": exported.summary["original_definition_count"],
            "deduplicated_definition_count": exported.summary["deduplicated_definition_count"],
            "deduplicated_definitions": exported.deduplicated_definitions,
            "source_definition_hashes_sha256": definition_hashes_sha,
            "source_closure_sha256": definition_hashes_sha,
            "definition_kind_counts": kind_counts,
            "section_definition_counts": exported.summary["section_definition_counts"],
            "exported_source_line_count": exported.summary["source_definition_lines"],
            "alias_bindings": exported.local_aliases,
            "stdlib_imports": exported.stdlib_imports,
            "third_party_imports": exported.external_imports,
            "source_definition_provenance_inspectable": True,
        },
        "external_inputs": [dict(item) for item in external_inputs],
        "external_input_policy": {
            "externalized_static_metadata": True,
            "embedded_static_metadata_text": False,
            "default_kaggle_attachment_root": RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
            "override_environment_variable": RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
            "preparation_directory": RESEARCH_INPUT_PREPARATION_DIR,
            "exact_sizes_and_independently_pinned_sha256_verified_before_use": True,
            "missing_corrupted_or_modified_files_fail_loudly": True,
            "contains_raw_patient_data": False,
            "contains_patient_identifiers": False,
            "contains_model_weights": False,
            "contains_python_source": False,
            "runtime_download_or_internet_access_required": False,
        },
        "source_payload_policy": {
            "plain_readable_python_cells": True,
            "encoded_source_present": False,
            "compressed_source_payloads_present": False,
            "embedded_archive_modules_present": False,
            "runtime_module_extraction_or_reconstruction": False,
            "dynamic_exec_of_source_strings": False,
            "runtime_imports_from_local_project_repository": False,
            "runtime_package_install_commands_present": False,
            "automatic_model_downloads_present": False,
            "hosted_inference_present": False,
            "leaderboard_output_present": False,
            "notebook_cell_validation_scan": dict(validation_scan),
        },
        "embedded_data_policy": {
            "raw_competition_records_embedded": False,
            "patient_identifiers_embedded": False,
            "patient_level_oof_predictions_embedded": False,
            "precomputed_test_predictions_embedded": False,
            "credentials_or_tokens_embedded": False,
            "external_internet_runtime_access_required": False,
            "test_data_accessed_by_research_pipeline": False,
        },
        "runtime_dependency_manifest": {
            "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
            "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
            "runtime_profile_milestone": config["gpu_runtime_dependencies"]["runtime_profile_milestone"],
            "python_requires": config["gpu_runtime_dependencies"]["python_requires"],
            "native_runtime_packages": dict(config["gpu_runtime_dependencies"]["native_runtime_packages"]),
            "additional_packages": dict(config["gpu_runtime_dependencies"]["additional_packages"]),
            "additional_kaggle_install_dependencies": list(config["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"]),
            "pinned_packages": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
            "required_import_modules": list(config["gpu_runtime_dependencies"]["required_import_modules"]),
            "module_version_probes": dict(config["gpu_runtime_dependencies"]["module_version_probes"]),
            "modules_without_exposed_version": list(config["gpu_runtime_dependencies"]["modules_without_exposed_version"]),
            "torch_cuda_build_policy": dict(config["gpu_runtime_dependencies"]["torch_cuda_build_policy"]),
            "target_gpu_hardware": dict(config["gpu_runtime_dependencies"]["target_gpu_hardware"]),
            "fresh_process_import_diagnostics": dict(config["gpu_runtime_dependencies"]["fresh_process_import_diagnostics"]),
            "model_asset_resolution_policy": dict(config["gpu_runtime"]["model_asset_resolution_policy"]),
            "runtime_verification_at_startup": True,
            "separate_distribution_metadata_and_imported_module_version_verification": True,
            "fresh_process_import_diagnostics_required_in_preflight": True,
            "runtime_install_commands_present": False,
            "gpu_required": True,
            "cpu_fallback_prohibited": True,
        },
        "execution_defaults": {
            "default_kaggle_competition_data_root": config["gpu_runtime"]["default_kaggle_competition_data_root"],
            "data_root_aliases": list(config["gpu_runtime"]["kaggle_competition_data_root_aliases"]),
            "data_root_override_env": config["gpu_runtime"]["data_root_override_env"],
            "default_model_source_root": config["gpu_runtime"]["default_kaggle_model_source_root"],
            "model_source_root_override_env": config["gpu_runtime"]["model_source_root_override_env"],
            "default_model_root": config["gpu_runtime"]["default_kaggle_model_root"],
            "model_workspace_root_override_env": config["gpu_runtime"]["model_workspace_root_override_env"],
            "model_root_override_env": config["gpu_runtime"]["model_root_override_env"],
            "model_asset_resolution_policy": dict(config["gpu_runtime"]["model_asset_resolution_policy"]),
            "default_research_input_root": RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
            "research_input_root_override_env": RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
            "default_results_root": config["gpu_runtime"]["default_kaggle_results_root"],
            "results_root_override_env": config["gpu_runtime"]["results_root_override_env"],
            "notebook_phase_env": config["gpu_runtime"]["notebook_phase_env"],
            "notebook_default_phase": config["gpu_runtime"]["notebook_default_phase"],
            "notebook_phase_options": list(config["gpu_runtime"]["notebook_phase_options"]),
            "internet_access_prohibited": True,
            "confirmation_partition_used": False,
            "test_data_access_prohibited": True,
        },
        "extra": dict(extra_metadata),
    }
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return provenance


def _rel(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _notes_markdown(kind: str, config: Mapping[str, Any]) -> str:
    input_dataset_note = (
        "Attach the private research metadata dataset at the default mount "
        f"`{RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT}` (or set `{RESEARCH_INPUT_ROOT_OVERRIDE_ENV}` for an alternative/local root). "
        f"Its exact contents are prepared under `{RESEARCH_INPUT_PREPARATION_DIR}` and listed with pinned sizes/SHA-256 in "
        "`reports/m8b_research_input_dataset_manifest.json`. The notebook verifies every loaded file's exact size and pinned SHA-256 "
        "before use and fails loudly on missing, modified or corrupted files. Never add raw patient data, patient identifiers, model weights or Python source to this dataset."
    )
    if kind == "preflight":
        points = [
            "Do not replace native Kaggle packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`). In Kaggle Notebook Settings -> Install dependencies configure only: `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`. Packages are verified at startup (distribution metadata and imported module versions separately) and never installed by this notebook.",
            input_dataset_note,
            "Attach the private approved-model Kaggle dataset at the default mount `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT` for an alternative/local source). Before model initialization the notebook automatically finds `model.safetensors`, `config.json` and `tabicl-regressor-v2-20260212.ckpt` recursively, verifies locked sizes/SHA-256, and creates/reuses verified symlinks in `/kaggle/working/m8b-approved-models` (local workspace override `M8B_MODEL_WORKSPACE_ROOT`; `M8B_MODEL_ROOT` is then set automatically). No manual symlinks or path edits are needed. Never attach blocked checkpoints.",
            "Run on a private GPU runtime with internet disabled. The notebook verifies torch +cu130, executes a real CUDA tensor operation, and runs fresh-process import diagnostics; it fails loudly on any dependency/profile/CUDA/checkpoint mismatch. Incompatible old checkpoints from prior runtime profiles are rejected loudly and must be recomputed.",
            "Inspect the Stage A preflight summary: candidate-level statuses/eligible IDs, finite predictions, positive risk direction, query-order/batch-composition invariance on one fitted state, separate same-device independent-refit reproducibility, explicit CPU/GPU training parity `NOT_EVALUATED_GPU_ONLY` (no independent CPU training), native same-fitted-state CPU/GPU inference parity with identical learned parameters, checkpoint hashes, GPU model/available memory, measured peak memory/timing with explicit limitations, and campaign resource estimates derived from measured preflight.",
            "Candidate evidence is persisted immediately and incrementally under `/kaggle/working/m8b_results/m8b_preflight_candidates`; rerunning resumes verified candidate evidence and reuses compatible component evidence without retraining ensemble components solely for aggregation. Excluded Mitra zero-shot candidates are never present or executed; unrelated TabICLv2, Mitra fine-tuning and native survival candidates can pass independently.",
            "Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and its `.sha256` sidecar. The already accepted preflight bundle (file SHA-256 `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a`) remains valid because configuration SHA, runtime profile and validation fingerprints are unchanged; Stage A does not need rerunning solely for notebook packaging. Keep the bundle private, attach it as a private Kaggle input for Stage B (or reuse the same working directory), and set `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` to the bundle and sidecar. A partial candidate-level PASS bundle is valid; failed/blocked/unverified candidates are never admitted.",
            "Run the local checksum-verified import command from `reports/M8B_1_gpu_research_readiness.md` for the preflight bundle.",
            "Do not publish private outputs or modify locked configurations. Return results for Architect review; no leaderboard action.",
        ]
    elif kind == "screening":
        points = [
            "Do not replace native Kaggle packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`). In Kaggle Notebook Settings -> Install dependencies configure only: `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`. Packages are verified at startup (distribution metadata and imported module versions separately) and never installed by this notebook.",
            input_dataset_note,
            "Attach the private approved-model Kaggle dataset at the default mount `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT` for an alternative/local source). The notebook automatically resolves and verifies all three approved files recursively (flattened or nested layout), creates/reuses symlinks in `/kaggle/working/m8b-approved-models` (local workspace override `M8B_MODEL_WORKSPACE_ROOT`; sets `M8B_MODEL_ROOT` automatically), and rejects missing/invalid/ambiguous/conflicting assets. Never attach blocked checkpoints. Run on a private GPU runtime with internet disabled.",
            "Only training inputs are read and the frozen M3 splits are verified dynamically before fitting; hidden test inputs are never accessed.",
            "This notebook is the dedicated Stage B screening notebook (`stage_b_screen` only). It requires a successful applicable candidate-level Stage A preflight bundle: set `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` to the verified Stage A bundle/sidecar (or keep it at `/kaggle/working/m8b_results/m8b_preflight_results.json` in the same working directory). The existing preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains acceptable without rerunning Stage A. Only candidate-level PASS records are admitted; unverified/failed/blocked candidates are skipped and never executed, while individually verified TabICLv2/Mitra-finetune/native candidates proceed in priority order. Optionally set `M8B_CANDIDATE_IDS` to request specific eligible candidates. Each eligible candidate persists its first frozen fold result/resources immediately, assesses runtime feasibility, and continues remaining folds with incremental progress files.",
            "Stage C (`stage_c_validation`) and Stage D (`stage_d_robustness`) are not executed by this notebook. They have separate dedicated research notebooks and require explicit Architect/Owner authorization following Stage B review (`M8B_STAGE_C_AUTHORIZED=1` or `M8B_STAGE_D_AUTHORIZED=1` plus a non-empty `M8B_AUTHORIZATION_REFERENCE`).",
            "No outcome-based tuning: outer-validation outcomes only score locked predictions; inner-training pseudo-targets use only inner-training outcomes; inner-validation pseudo-targets use the independent add-one estimator from the frozen inner-training reference; fine-tune early stopping uses inner-validation only; stress phases reuse clean-fitted pipelines with no stress preprocessing refit.",
            "Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` and its `.sha256` sidecar, run the local checksum-verified import command from `reports/M8B_1_gpu_research_readiness.md`; keep checkpoints and any private patient-level artifacts private under ignored local artifact roots and never publish or commit them.",
            "Return the aggregate Stage B bundle for Architect review. K03 remains the reference deployment champion; no leaderboard action.",
        ]
    elif kind == "stage_c_validation":
        points = [
            "Do not replace native Kaggle packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`). In Kaggle Notebook Settings -> Install dependencies configure only: `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`. Packages are verified at startup and never installed by this notebook.",
            input_dataset_note,
            "Attach the private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models` (or `M8B_MODEL_SOURCE_ROOT`) exactly as for Stage A/B; automatic symbolic-link resolution is unchanged. Never attach blocked checkpoints. Run on a private GPU runtime with internet disabled.",
            "Stage C requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE`; otherwise the notebook refuses to execute. Only the eight predeclared Stage C candidates run on all 15 frozen folds; valid Stage B 2027 clean checkpoints in the same private results directory are reused when present. Optionally set `M8B_CANDIDATE_IDS` to a predeclared subset.",
            "Only training inputs are read and frozen M3 splits are verified dynamically before fitting; hidden test inputs are never accessed. Confirm all completed Stage C clean checkpoints are retained privately for a separately authorized Stage D notebook.",
            "Download `/kaggle/working/m8b_results/m8b_research_results_stage_c_validation.json` and `.sha256`, run the local checksum-verified import command from `reports/M8B_1_gpu_research_readiness.md`, and keep checkpoints/private artifacts private and ignored. Return the aggregate Stage C bundle for Architect review.",
            "Do not modify locked configuration/validation semantics or tuning based on outcomes. K03 remains the reference deployment champion; no leaderboard action.",
        ]
    elif kind == "stage_d_robustness":
        points = [
            "Do not replace native Kaggle packages (`numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`). In Kaggle Notebook Settings -> Install dependencies configure only: `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`. Packages are verified at startup and never installed by this notebook.",
            input_dataset_note,
            "Attach the private approved-model dataset at `/kaggle/input/datasets/procton/m8b-approved-models` (or `M8B_MODEL_SOURCE_ROOT`) exactly as for Stage A/B/C; automatic symbolic-link resolution is unchanged. Never attach blocked checkpoints. Run on a private GPU runtime with internet disabled.",
            "Stage D requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE`; otherwise the notebook refuses to execute. Predeclared shortlisted candidates require complete Stage C clean checkpoints under the same private results root; incomplete candidates are marked `NOT_READY_FOR_ROBUSTNESS` without fitting.",
            "Stage D deterministically refits the clean-fitted pipeline once per component per fold, verifies reproduction against accepted Stage C clean checkpoints within predeclared tolerances, and predicts clean plus all 13 frozen stress queries from that same fitted state. A mismatch marks the candidate failed/incomplete. Outcomes are unchanged and stress queries never refit preprocessing.",
            "Only training inputs are read and frozen M3 splits are verified dynamically; hidden test inputs are never accessed. S06 subgroup diagnostics are registry development proxies only; inadequate subgroups are descriptive only.",
            "Download `/kaggle/working/m8b_results/m8b_research_results_stage_d_robustness.json` and `.sha256`, run the local checksum-verified import command from `reports/M8B_1_gpu_research_readiness.md`, and keep checkpoints/private artifacts private and ignored. Return the aggregate Stage D bundle for Architect review.",
            "Do not publish private outputs or modify locked configurations. K03 remains the reference deployment champion; no leaderboard action.",
        ]
    else:
        raise RuntimeError(f"Unsupported M8B research notebook kind: {kind}")
    lines = ["## Owner execution notes", ""]
    for i, point in enumerate(points, start=1):
        lines.append(f"{i}. {point}")
    return "\n".join(lines)


def build_gpu_preflight_notebook(
    *,
    repo_root: str | Path,
    config_path: str | Path = "configs/m8b_gpu_research.json",
    input_manifest_path: str | Path = "reports/m8b_kaggle_input_manifest.json",
    dependency_manifest_path: str | Path = "reports/m8b_gpu_dependency_manifest.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    robustness_protocol_path: str | Path = "reports/m3_robustness_protocol.json",
    m2_feature_audit_path: str | Path = "reports/m2_feature_audit.csv",
    notebook_path: str | Path = "notebooks/research/m8b_gpu_preflight.ipynb",
    provenance_path: str | Path = "reports/m8b_gpu_preflight_notebook_provenance.json",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()

    def _abs(p: str | Path) -> Path:
        return Path(p) if Path(p).is_absolute() else root / p

    config_file = _abs(config_path)
    config, config_sha = load_m8b_config(config_file)
    input_path = _abs(input_manifest_path)
    dep_path = _abs(dependency_manifest_path)
    m3_cfg_path = _abs(m3_config_path)
    m3_man_path = _abs(m3_manifest_path)
    rob_path = _abs(robustness_protocol_path)
    audit_path = _abs(m2_feature_audit_path)
    m3_ref_path = _abs("reports/m8b_locked_m3_validation_reference.json")
    for path in (input_path, dep_path, m3_cfg_path, m3_man_path, rob_path, audit_path, m3_ref_path):
        if not path.is_file():
            raise RuntimeError(f"Missing M8B preflight input file: {path}")
    exported = export_m8b_readable_source(root, _PREFLIGHT_SECTION_ROOTS)
    external_specs = [
        ("CONFIG_RAW_TEXT", config_file),
        ("INPUT_MANIFEST_RAW_TEXT", input_path),
        ("M3_CONFIG_RAW_TEXT", m3_cfg_path),
        ("M3_LOCKED_REFERENCE_RAW_TEXT", m3_ref_path),
        ("ROBUSTNESS_PROTOCOL_RAW_TEXT", rob_path),
        ("M2_FEATURE_AUDIT_CSV_TEXT", audit_path),
    ]
    external_inputs = [
        {
            "path": _rel(root, path),
            "constant_name": name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in external_specs
    ]
    composer = _Composer()
    composer.add_markdown("m8b-preflight-title", _title_markdown("preflight", config, config_sha))
    section_descriptions = {
        1: "Import pinned third-party libraries directly, load locked configuration and input metadata from the attached private research-input dataset with exact size/SHA-256 verification, and verify runtime dependency versions.",
        2: "Verbatim authoritative local source definitions exported in dependency order; no local-project imports remain in notebook code.",
        3: "Verify native/external dependency versions separately for distribution metadata and imported module versions, verify torch +cu130 CUDA build and actual GPU tensor execution, run fresh-process import diagnostics, detect GPU/CUDA capabilities and available memory, resolve training-only data, recursively resolve+verify approved Mitra-v2/TabICLv2 files from the source dataset and create/reuse canonical symbolic links automatically, and print verification metadata.",
        4: "Run GPU-only candidate-level Stage A deterministic synthetic preflight for active eligible GPU candidates: checkpoint hash verification, finite outputs, risk direction, same-fitted-state query order/batch invariance, separate same-device independent-refit reproducibility, explicit NOT_EVALUATED_GPU_ONLY CPU/GPU training parity (no CPU training), native same-fitted-state CPU/GPU inference parity with identical learned parameters, measured GPU memory/loading/fit/inference timing with explicit limitations, immediate per-candidate evidence persistence, resumable verification, compatible component-evidence reuse without ensemble retraining, and campaign resource estimation from measured preflight.",
        5: "Assemble and write the checksum-verifiable Stage A preflight result bundle under the results root; only aggregate/synthetic-derived evidence is exported.",
        6: "Owner execution, attachment and local import instructions.",
    }
    for section, _key, title in PREFLIGHT_SECTIONS:
        composer.add_markdown(f"m8b-preflight-s{section:02d}-heading", _section_heading(section, title, section_descriptions[section]), section=section)
        if section == 1:
            composer.add_code("m8b-preflight-s01-imports", _imports_cell(exported, config["gpu_runtime_dependencies"]["required_import_modules"]), section=1, role="direct_imports", description="Standard-library and pinned third-party direct imports.")
            composer.add_code("m8b-preflight-s01-external-inputs", _research_inputs_cell(external_inputs), section=1, role="external_locked_inputs", description="Load pinned static research metadata from the attached private dataset and verify exact sizes/SHA-256 before use.")
        if section == 2:
            _add_exported_cells(composer, _exported_sections(exported), 2, "m8b-preflight")
        if section == 3:
            composer.add_code(
                "m8b-preflight-s03-runtime-verification",
                _preflight_runtime_cell(),
                section=3,
                role="runtime_gpu_dependency_verification",
                description="Run pinned dependency, Python and CUDA GPU verification; detect GPU environment; resolve training-only data and model roots.",
            )
        if section == 4:
            composer.add_code(
                "m8b-preflight-s04-execute",
                _preflight_execute_cell(),
                section=4,
                role="synthetic_preflight_execution",
                description="Execute deterministic synthetic preflight suite for representative executable GPU model kinds.",
            )
        if section == 5:
            composer.add_code(
                "m8b-preflight-s05-export",
                _preflight_export_cell(exported, config),
                section=5,
                role="preflight_result_bundle_export",
                description="Build and write checksum-verifiable preflight bundle without patient-level data.",
            )
    composer.add_markdown("m8b-preflight-owner-notes", _notes_markdown("preflight", config))
    validation_scan = validate_research_notebook_cells(composer.cells, PREFLIGHT_SECTIONS)
    nb_path = Path(notebook_path) if Path(notebook_path).is_absolute() else root / notebook_path
    prov_path = Path(provenance_path) if Path(provenance_path).is_absolute() else root / provenance_path
    return _provenance_and_notebook(
        root=root,
        notebook_kind="preflight",
        notebook_path=nb_path,
        provenance_path=prov_path,
        config_path=config_file,
        config=config,
        config_sha=config_sha,
        external_inputs=external_inputs,
        exported=exported,
        composer=composer,
        validation_scan=validation_scan,
        sections=PREFLIGHT_SECTIONS,
        notes_markdown=_notes_markdown("preflight", config),
        extra_metadata={
            "preflight_candidate_level": True,
            "preflight_gpu_only": True,
            "preflight_cpu_gpu_training_parity_status": "NOT_EVALUATED_GPU_ONLY",
            "preflight_representative_model_kinds": ["mitra_finetune", "tabicl_zero_shot", "tabicl_finetune", "native_discrete_time"],
            "preflight_accepts_existing_bundle_file_sha256": "34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a",
            "preflight_existing_bundle_remains_valid_without_stage_a_rerun": True,
            "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
            "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
        },
    )


def _runtime_verification_setup_lines() -> list[str]:
    return [
        "CONFIG = json.loads(CONFIG_RAW_TEXT)",
        "_VALIDATED_CONFIG, _CONFIG_CANONICAL_SHA256 = load_m8b_config(CONFIG)",
        "INPUT_MANIFEST = json.loads(INPUT_MANIFEST_RAW_TEXT)",
        "",
        "def _research_distribution_versions(packages):",
        "    values = {}",
        "    for package in packages:",
        "        try:",
        "            values[package] = importlib_metadata.version(package)",
        "        except importlib_metadata.PackageNotFoundError:",
        "            values[package] = None",
        "    return values",
        "",
        "_DISTRIBUTION_VERSIONS = _research_distribution_versions(sorted(CONFIG['gpu_runtime_dependencies']['pinned_packages']))",
        "_MODULE_OBJECTS = {",
        "    'numpy': np,",
        "    'pandas': pd,",
        "    'scipy': scipy,",
        "    'scikit-learn': sklearn,",
        "    'torch': torch,",
        "    'mitra-finetune': mitra_finetune,",
        "    'autogluon.tabular': autogluon.tabular,",
        "    'tabarena': tabarena,",
        "    'tabicl': tabicl,",
        "    'lifelines': lifelines,",
        "}",
        "_MODULE_VERSIONS = {package: getattr(module, '__version__', None) for package, module in _MODULE_OBJECTS.items()}",
        "print('LOADED_RESEARCH_DISTRIBUTION_METADATA_VERSIONS', json.dumps(_DISTRIBUTION_VERSIONS, sort_keys=True))",
        "print('LOADED_RESEARCH_MODULE_VERSIONS', json.dumps(_MODULE_VERSIONS, sort_keys=True))",
        "_TORCH_CUDA_TENSOR_EXECUTION = verify_torch_cuda_tensor_execution()",
        "_CUDA_AVAILABLE = bool(torch.cuda.is_available())",
        "_GPU_NAME = _TORCH_CUDA_TENSOR_EXECUTION.get('device_name')",
        "_GPU_CAPABILITY = _TORCH_CUDA_TENSOR_EXECUTION.get('compute_capability')",
        "_GPU_TOTAL_MEMORY_BYTES = _TORCH_CUDA_TENSOR_EXECUTION.get('total_memory_bytes')",
        "_FRESH_PROCESS_DIAGNOSTICS = run_fresh_process_import_diagnostics(",
        "    pinned_packages=CONFIG['gpu_runtime_dependencies']['pinned_packages'],",
        "    required_import_modules=CONFIG['gpu_runtime_dependencies']['required_import_modules'],",
        "    module_version_probes=CONFIG['gpu_runtime_dependencies']['module_version_probes'],",
        "    modules_without_exposed_version=CONFIG['gpu_runtime_dependencies']['modules_without_exposed_version'],",
        "    python_requires=CONFIG['gpu_runtime_dependencies']['python_requires'],",
        "    require_gpu=bool(CONFIG['gpu_runtime']['require_cuda_for_research_notebooks']),",
        "    torch_cuda_build_policy=CONFIG['gpu_runtime_dependencies']['torch_cuda_build_policy'],",
        "    timeout_seconds=float(CONFIG['gpu_runtime_dependencies']['fresh_process_import_diagnostics']['timeout_seconds']),",
        "    offline_env=CONFIG['gpu_runtime_dependencies']['fresh_process_import_diagnostics']['offline_env'],",
        ")",
        "_RUNTIME_VERIFICATION = verify_runtime_dependencies(",
        "    runtime_profile_id=CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
        "    pinned_packages=CONFIG['gpu_runtime_dependencies']['pinned_packages'],",
        "    python_requires=CONFIG['gpu_runtime_dependencies']['python_requires'],",
        "    python_version=platform.python_version(),",
        "    distribution_versions=_DISTRIBUTION_VERSIONS,",
        "    module_versions=_MODULE_VERSIONS,",
        "    module_version_probes=CONFIG['gpu_runtime_dependencies']['module_version_probes'],",
        "    modules_without_exposed_version=CONFIG['gpu_runtime_dependencies']['modules_without_exposed_version'],",
        "    torch_cuda_build_policy=CONFIG['gpu_runtime_dependencies']['torch_cuda_build_policy'],",
        "    torch_cuda_version=getattr(torch.version, 'cuda', None),",
        "    cuda_tensor_execution=_TORCH_CUDA_TENSOR_EXECUTION,",
        "    fresh_process_diagnostics=_FRESH_PROCESS_DIAGNOSTICS,",
        "    target_gpu_hardware=CONFIG['gpu_runtime_dependencies']['target_gpu_hardware'],",
        "    gpu_compute_capability=_GPU_CAPABILITY,",
        "    gpu_total_memory_bytes=_GPU_TOTAL_MEMORY_BYTES,",
        "    gpu_bf16_supported_by_runtime=_TORCH_CUDA_TENSOR_EXECUTION.get('bf16_supported_by_runtime'),",
        "    require_gpu=bool(CONFIG['gpu_runtime']['require_cuda_for_research_notebooks']),",
        "    torch_cuda_available=_CUDA_AVAILABLE,",
        "    gpu_name=_GPU_NAME,",
        ")",
    ]


def _preflight_runtime_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        *_runtime_verification_setup_lines(),
        "GPU_ENVIRONMENT = collect_gpu_environment()",
        "GPU_ENVIRONMENT['runtime_profile_id'] = CONFIG['gpu_runtime_dependencies']['runtime_profile_id']",
        "GPU_ENVIRONMENT['runtime_profile_version'] = CONFIG['gpu_runtime_dependencies']['runtime_profile_version']",
        "GPU_ENVIRONMENT['torch_cuda_tensor_execution'] = _TORCH_CUDA_TENSOR_EXECUTION",
        "_DATA_ROOT_INFO = resolve_competition_data_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_competition_data_root'],",
        "    alternate_roots=tuple(CONFIG['gpu_runtime']['kaggle_competition_data_root_aliases']),",
        "    override_env=CONFIG['gpu_runtime']['data_root_override_env'],",
        ")",
        "DATA_ROOT = Path(_DATA_ROOT_INFO['root'])",
        "_MODEL_SOURCE_ROOT_INFO = resolve_model_source_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_model_source_root'],",
        "    override_env=CONFIG['gpu_runtime']['model_source_root_override_env'],",
        ")",
        "_MODEL_WORKSPACE_ROOT_INFO = resolve_model_workspace_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_model_root'],",
        "    override_env=CONFIG['gpu_runtime']['model_workspace_root_override_env'],",
        ")",
        "os.environ[\"M8B_MODEL_ROOT\"] = _MODEL_WORKSPACE_ROOT_INFO['root']",
        "MODEL_ROOT = Path(os.environ[\"M8B_MODEL_ROOT\"])",
        "_MODEL_ASSET_RESOLUTION = prepare_model_asset_workspace(",
        "    config=CONFIG,",
        "    source_root=_MODEL_SOURCE_ROOT_INFO['root'],",
        "    workspace_root=MODEL_ROOT,",
        ")",
        "_RESULTS_ROOT = Path(os.environ.get(CONFIG['gpu_runtime']['results_root_override_env'], CONFIG['gpu_runtime']['default_kaggle_results_root']))",
        "RESULTS_ROOT = _RESULTS_ROOT",
        "RESULTS_ROOT.mkdir(parents=True, exist_ok=True)",
        "print(json.dumps({'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'], 'distribution_metadata_versions': _DISTRIBUTION_VERSIONS, 'imported_module_versions': _MODULE_VERSIONS, 'runtime_verification': _RUNTIME_VERIFICATION, 'fresh_process_diagnostics': _FRESH_PROCESS_DIAGNOSTICS, 'torch_cuda_tensor_execution': _TORCH_CUDA_TENSOR_EXECUTION, 'gpu_environment': GPU_ENVIRONMENT, 'data_root': _DATA_ROOT_INFO, 'model_source_root': _MODEL_SOURCE_ROOT_INFO, 'model_asset_resolution': _MODEL_ASSET_RESOLUTION, 'model_root': str(MODEL_ROOT), 'results_root': str(RESULTS_ROOT)}, indent=2, sort_keys=True))",
    ]
    return "\n".join(lines) + "\n"


def _preflight_execute_cell() -> str:
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            "_PREFLIGHT_STATE_DIR = RESULTS_ROOT / 'm8b_preflight_candidates'",
            "_PREFLIGHT_RUN = run_preflight_suite(",
            "    CONFIG,",
            "    model_root=MODEL_ROOT,",
            "    device='cuda',",
            "    skip_asset_verification=False,",
            "    state_dir=_PREFLIGHT_STATE_DIR,",
            "    resume=True,",
            "    refresh=False,",
            ")",
            "_PREFLIGHT_SUMMARY = {",
            "    'status': _PREFLIGHT_RUN['status'],",
            "    'synthetic_only': _PREFLIGHT_RUN['synthetic_only'],",
            "    'candidate_ids': _PREFLIGHT_RUN['candidate_ids'],",
            "    'eligible_candidate_ids': _PREFLIGHT_RUN['eligible_candidate_ids'],",
            "    'failed_candidate_ids': _PREFLIGHT_RUN['failed_candidate_ids'],",
            "    'resumed_candidate_ids': _PREFLIGHT_RUN['resumed_candidate_ids'],",
            "    'computed_candidate_ids': _PREFLIGHT_RUN['computed_candidate_ids'],",
            "    'reused_evidence_candidate_ids': _PREFLIGHT_RUN['reused_evidence_candidate_ids'],",
            "    'candidate_evidence_persisted_immediately': _PREFLIGHT_RUN['candidate_evidence_persisted_immediately'],",
            "    'state_dir': _PREFLIGHT_RUN['state_dir'],",
            "    'cpu_gpu_training_parity': _PREFLIGHT_RUN['cpu_gpu_training_parity'],",
            "    'wall_seconds': _PREFLIGHT_RUN['wall_seconds'],",
            "    'failures': sorted(_PREFLIGHT_RUN['failures']),",
            "    'candidates': {",
            "        cid: {",
            "            'status': rec.get('status'),",
            "            'checks': rec.get('checks', {}),",
            "            'direction_spearman': rec.get('direction_spearman'),",
            "            'query_invariance': rec.get('query_invariance'),",
            "            'same_device_reproducibility': rec.get('same_device_reproducibility'),",
            "            'independent_model_refit_reproducibility': rec.get('independent_model_refit_reproducibility'),",
            "            'cpu_gpu_training_parity': rec.get('cpu_gpu_training_parity', {}),",
            "            'native_same_fitted_state_cpu_gpu_inference_parity': rec.get('native_same_fitted_state_cpu_gpu_inference_parity'),",
            "            'native_independent_cross_device_training_sensitivity': rec.get('native_independent_cross_device_training_sensitivity'),",
            "            'evidence_reused_from_candidate_id': rec.get('evidence_reused_from_candidate_id'),",
            "            'component_evidence_reused': rec.get('component_evidence_reused', False),",
            "            'resources': rec.get('resources', {}),",
            "            'gpu_memory_measurement_summary': rec.get('gpu_memory_measurement_summary'),",
            "            'error': rec.get('error'),",
            "        }",
            "        for cid, rec in _PREFLIGHT_RUN['preflight_candidates'].items()",
            "    },",
            "}",
            "_CAMPAIGN_RESOURCE_ESTIMATE = estimate_campaign_resources_from_preflight(_PREFLIGHT_RUN, CONFIG)",
            "_PREFLIGHT_SUMMARY['campaign_resource_estimate'] = {",
            "    'status': _CAMPAIGN_RESOURCE_ESTIMATE['status'],",
            "    'phase_estimates': {k: {kk: vv for kk, vv in v.items() if kk != 'per_candidate'} for k, v in _CAMPAIGN_RESOURCE_ESTIMATE['phase_estimates'].items()},",
            "}",
            "print(json.dumps(_PREFLIGHT_SUMMARY, indent=2, sort_keys=True))",
            "if not _PREFLIGHT_RUN['eligible_candidate_ids']:",
            "    raise RuntimeError('GPU preflight produced no eligible PASS candidates; inspect printed candidate checks and resolve before campaign screening.')",
            "if _PREFLIGHT_RUN['status'] == 'PASS':",
            "    print('GPU_PREFLIGHT_PASS')",
            "else:",
            "    print('GPU_PREFLIGHT_PARTIAL_PASS', sorted(_PREFLIGHT_RUN['eligible_candidate_ids']))",
        ]
    ) + "\n"


def _preflight_export_cell(exported: Any, config: Mapping[str, Any]) -> str:
    closure_sha = getattr(exported, "summary", {}).get("source_definition_hashes_sha256")
    # Recompute closure hash exactly as provenance builder does.
    definition_rows = []
    for entry in _exported_sections(exported):
        definition_rows.append((entry["source_file"], entry["source_line_start"], entry["primary_name"], entry["source_definition_sha256"]))
    definition_rows_sorted = sorted(definition_rows)
    closure_sha = sha256_bytes(json.dumps(definition_rows_sorted, separators=(",", ":")).encode("utf-8"))
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            f"_SOURCE_CLOSURE_SHA256 = {closure_sha!r}",
            f"_GENERATOR_VERSION = {GENERATOR_VERSION!r}",
            f"_SOURCE_EXPORTER_VERSION = {SOURCE_EXPORTER_VERSION!r}",
            f"_WRITER_VERSION = {RESULT_WRITER_VERSION!r}",
            "_CODE_PROVENANCE = {",
            "    'notebook_name': 'm8b_gpu_preflight.ipynb',",
            "    'notebook_sha256': 'verified_by_committed_provenance_report',",
            "    'notebook_sha256_resolution': 'reports/m8b_gpu_preflight_notebook_provenance.json',",
            "    'starting_checkpoint': CONFIG['starting_checkpoint'],",
            "    'writer_version': _WRITER_VERSION,",
            "    'generator_version': _GENERATOR_VERSION,",
            "    'source_exporter_version': _SOURCE_EXPORTER_VERSION,",
            "    'source_closure_sha256': _SOURCE_CLOSURE_SHA256,",
            "    'config_sha256': CONFIG_FILE_SHA256,",
            "    'research_input_root': str(RESEARCH_INPUT_ROOT),",
            "    'research_input_files_verified': _M8B_RESEARCH_INPUT_VERIFIED,",
            "    'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
            "    'runtime_profile_version': CONFIG['gpu_runtime_dependencies']['runtime_profile_version'],",
            "    'library_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'distribution_metadata_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'imported_module_versions': dict(_MODULE_VERSIONS),",
            "    'model_asset_resolution_method': _MODEL_ASSET_RESOLUTION['resolution_method'],",
            "    'model_source_root': _MODEL_ASSET_RESOLUTION['source_root'],",
            "    'model_workspace_root': _MODEL_ASSET_RESOLUTION['workspace_root'],",
            "}",
            "_CHECKPOINT_FINGERPRINTS = {}",
            "for _cid, _rec in _PREFLIGHT_RUN['preflight_candidates'].items():",
            "    _ck = _rec.get('checkpoint_verification')",
            "    if isinstance(_ck, dict) and 'checkpoint' in _ck:",
            "        _CHECKPOINT_FINGERPRINTS[_cid] = {'asset_id': _ck.get('asset_id'), 'checkpoint': _ck.get('checkpoint'), 'config_json': _ck.get('config_json'), 'offline_loading_enforced': _ck.get('offline_loading_enforced')}",
            "    else:",
            "        _CHECKPOINT_FINGERPRINTS[_cid] = {'external_checkpoint_required': False}",
            "_RUNTIME_ENVIRONMENT = {",
            "    'python_version': platform.python_version(),",
            "    'platform': platform.platform(),",
            "    'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
            "    'runtime_profile_version': CONFIG['gpu_runtime_dependencies']['runtime_profile_version'],",
            "    'distribution_metadata_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'imported_module_versions': dict(_MODULE_VERSIONS),",
            "    'runtime_verification': _RUNTIME_VERIFICATION,",
            "    'fresh_process_import_diagnostics': _FRESH_PROCESS_DIAGNOSTICS,",
            "    'torch_cuda_tensor_execution': _TORCH_CUDA_TENSOR_EXECUTION,",
            "    'model_source_root_info': _MODEL_SOURCE_ROOT_INFO,",
            "    'model_asset_resolution': _MODEL_ASSET_RESOLUTION,",
            "    'gpu_environment': GPU_ENVIRONMENT,",
            "    'device': 'cuda',",
            "    'internet_access_prohibited': True,",
            "    'test_data_accessed': False,",
            "    'runtime_package_install_performed': False,",
            "    'model_download_performed': False,",
            "}",
            "_PREFLIGHT_BUNDLE_DATA = {",
            "    'bundle_type': 'gpu_preflight',",
            "    'checkpoint_fingerprints': _CHECKPOINT_FINGERPRINTS,",
            "    'candidates': _PREFLIGHT_RUN['preflight_candidates'],",
            "    'failures': _PREFLIGHT_RUN['failures'],",
            "    'aggregate_metrics': {'synthetic_only': True, 'candidate_count': len(_PREFLIGHT_RUN['preflight_candidates']), 'eligible_candidate_count': len(_PREFLIGHT_RUN['eligible_candidate_ids']), 'failed_candidate_count': len(_PREFLIGHT_RUN['failed_candidate_ids']), 'all_status_pass': _PREFLIGHT_RUN['status'] == 'PASS', 'suite_status': _PREFLIGHT_RUN['status']},",
            "    'resume_status': {'phase': 'stage_a_preflight', 'synthetic_only': True, 'budget_stop': False, 'candidate_level_results': True, 'candidate_evidence_persisted_immediately': _PREFLIGHT_RUN['candidate_evidence_persisted_immediately'], 'resumed_candidate_ids': _PREFLIGHT_RUN['resumed_candidate_ids'], 'computed_candidate_ids': _PREFLIGHT_RUN['computed_candidate_ids'], 'reused_evidence_candidate_ids': _PREFLIGHT_RUN['reused_evidence_candidate_ids']},",
            "    'blocked_models': _PREFLIGHT_RUN['blocked_models_not_executed'],",
            "    'preflight_metrics': {'wall_seconds': _PREFLIGHT_RUN['wall_seconds'], 'eligible_candidate_ids': _PREFLIGHT_RUN['eligible_candidate_ids'], 'failed_candidate_ids': _PREFLIGHT_RUN['failed_candidate_ids'], 'cpu_gpu_training_parity_status': _PREFLIGHT_RUN['cpu_gpu_training_parity_status'], 'campaign_resource_estimate': _CAMPAIGN_RESOURCE_ESTIMATE},",
            "    'notes': ['Synthetic-only GPU-only candidate-level Stage A preflight; CPU/GPU training parity NOT_EVALUATED_GPU_ONLY; candidate evidence persisted immediately; no real patient data embedded or transmitted.'],",
            "}",
            "_PREFLIGHT_PAYLOAD = build_result_bundle_payload(",
            "    _PREFLIGHT_BUNDLE_DATA,",
            "    config=CONFIG,",
            "    config_sha256=CONFIG_FILE_SHA256,",
            "    code_provenance=_CODE_PROVENANCE,",
            "    runtime_environment=_RUNTIME_ENVIRONMENT,",
            ")",
            "_PREFLIGHT_BUNDLE_PATH = RESULTS_ROOT / 'm8b_preflight_results.json'",
            "_PREFLIGHT_EXPORT = write_result_bundle(_PREFLIGHT_PAYLOAD, _PREFLIGHT_BUNDLE_PATH)",
            "print(json.dumps({'bundle_export': _PREFLIGHT_EXPORT, 'status': 'PASS'}, indent=2, sort_keys=True))",
            "print('RESEARCH_PREFLIGHT_BUNDLE_READY', str(_PREFLIGHT_BUNDLE_PATH))",
        ]
    ) + "\n"


def _build_campaign_notebook(
    *,
    notebook_kind: str,
    section_roots: Mapping[int, Sequence[tuple[str, Sequence[str]]]],
    default_notebook_path: str,
    default_provenance_path: str,
    repo_root: str | Path,
    config_path: str | Path,
    input_manifest_path: str | Path,
    dependency_manifest_path: str | Path,
    m3_config_path: str | Path,
    m3_manifest_path: str | Path,
    robustness_protocol_path: str | Path,
    m2_feature_audit_path: str | Path,
    notebook_path: str | Path | None,
    provenance_path: str | Path | None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()

    def _abs(p: str | Path) -> Path:
        return Path(p) if Path(p).is_absolute() else root / p

    config_file = _abs(config_path)
    config, config_sha = load_m8b_config(config_file)
    input_path = _abs(input_manifest_path)
    dep_path = _abs(dependency_manifest_path)
    m3_cfg_path = _abs(m3_config_path)
    m3_man_path = _abs(m3_manifest_path)
    rob_path = _abs(robustness_protocol_path)
    audit_path = _abs(m2_feature_audit_path)
    m3_ref_path = _abs("reports/m8b_locked_m3_validation_reference.json")
    for path in (input_path, dep_path, m3_cfg_path, m3_man_path, rob_path, audit_path, m3_ref_path):
        if not path.is_file():
            raise RuntimeError(f"Missing M8B {notebook_kind} input file: {path}")
    exported = export_m8b_readable_source(root, section_roots)
    external_specs = [
        ("CONFIG_RAW_TEXT", config_file),
        ("INPUT_MANIFEST_RAW_TEXT", input_path),
        ("M3_CONFIG_RAW_TEXT", m3_cfg_path),
        ("M3_LOCKED_REFERENCE_RAW_TEXT", m3_ref_path),
        ("ROBUSTNESS_PROTOCOL_RAW_TEXT", rob_path),
        ("M2_FEATURE_AUDIT_CSV_TEXT", audit_path),
    ]
    external_inputs = [
        {
            "path": _rel(root, path),
            "constant_name": name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in external_specs
    ]
    prefix = {
        "screening": "m8b-screening",
        "stage_c_validation": "m8b-stage-c",
        "stage_d_robustness": "m8b-stage-d",
    }[notebook_kind]
    phase = {
        "screening": "stage_b_screen",
        "stage_c_validation": "stage_c_validation",
        "stage_d_robustness": "stage_d_robustness",
    }[notebook_kind]
    composer = _Composer()
    composer.add_markdown(f"{prefix}-title", _title_markdown(notebook_kind, config, config_sha))
    if notebook_kind == "screening":
        execution_description = (
            "Run the dedicated resumable Stage B screen (`stage_b_screen`): requires candidate-level PASS Stage A preflight "
            "eligibility; unverified/failed/blocked candidates are skipped and never executed; first frozen fold result/resources "
            "are persisted and feasibility-assessed before remaining folds, with strict partition-local pseudo-targets, train-only "
            "fitting and private checkpoints."
        )
    elif notebook_kind == "stage_c_validation":
        execution_description = (
            "Run the dedicated resumable Stage C validation (`stage_c_validation`, explicit Architect/Owner authorization required): "
            "all 15 frozen folds for predeclared candidates, reusing valid 2027 checkpoints, with partition-local pseudo-targets, "
            "train-only fitting and private checkpoints."
        )
    else:
        execution_description = (
            "Run the dedicated resumable Stage D robustness evaluation (`stage_d_robustness`, explicit Architect/Owner authorization "
            "required): complete Stage C clean checkpoints required, one deterministic clean-pipeline refit per component per fold "
            "verified against accepted clean checkpoints, then clean plus all 13 frozen stress scenarios from that same fitted state."
        )
    section_descriptions = {
        1: "Import pinned third-party libraries directly and load static locked configuration, provenance manifests and frozen M3 validation metadata from the attached private research-input dataset with exact size and SHA-256 verification.",
        2: "Verbatim authoritative local source definitions exported in dependency order for this stage; no local-project imports remain in notebook code.",
        3: "Verify native/external dependency versions (distribution metadata and imported modules separately), torch +cu130 CUDA build, actual GPU tensor execution and fresh-process import diagnostics; detect environment/free memory and resolve training-only data/results roots, recursively resolve+verify approved model assets into canonical symbolic-link workspace automatically, and resolve the Stage A preflight bundle path when applicable.",
        4: "Reconstruct frozen M3 splits from `train.csv` only and verify 974 development patients, 15 outer folds and untouched 172 confirmation partition before any model fitting.",
        5: execution_description,
        6: "Build and write checksum-verifiable aggregate result bundle under results root; patient-level checkpoints remain private and are not included in public bundle JSON.",
        7: "Owner execution, attachment, stage gate authorization and local import instructions.",
    }
    for section, _key, title in SCREENING_SECTIONS:
        composer.add_markdown(f"{prefix}-s{section:02d}-heading", _section_heading(section, title, section_descriptions[section]), section=section)
        if section == 1:
            composer.add_code(f"{prefix}-s01-imports", _imports_cell(exported, config["gpu_runtime_dependencies"]["required_import_modules"]), section=1, role="direct_imports", description="Standard-library and pinned third-party direct imports.")
            composer.add_code(f"{prefix}-s01-external-inputs", _research_inputs_cell(external_inputs), section=1, role="external_locked_inputs", description="Load pinned static research metadata from the attached private research-input dataset after exact size and SHA-256 verification.")
        if section == 2:
            _add_exported_cells(composer, _exported_sections(exported), 2, prefix)
        if section == 3:
            composer.add_code(f"{prefix}-s03-runtime-verification", _campaign_runtime_cell(notebook_kind), section=3, role="runtime_gpu_dependency_verification", description="Verify dependencies and CUDA GPU; resolve training-only data/model/results roots and gate inputs.")
        if section == 4:
            composer.add_code(f"{prefix}-s04-frozen-validation", _screening_validation_cell(), section=4, role="frozen_m3_reconstruction_verification", description="Reconstruct and fingerprint-verify frozen M3 development/confirmation splits from train.csv only.")
        if section == 5:
            composer.add_code(f"{prefix}-s05-stage-setup", _campaign_setup_cell(notebook_kind), section=5, role="stage_selection", description=f"Configure dedicated {phase} run inputs and report authorization/preflight gate status.")
            composer.add_code(f"{prefix}-s05-execute", _campaign_execute_cell(notebook_kind), section=5, role="resumable_campaign_execution", description="Execute this dedicated predeclared GPU research stage with training-only fitting and private checkpoints.")
        if section == 6:
            composer.add_code(f"{prefix}-s06-export", _campaign_export_cell(notebook_kind, exported), section=6, role="campaign_result_bundle_export", description="Build and write checksum-verifiable aggregate campaign result bundle.")
    notes = _notes_markdown(notebook_kind, config)
    composer.add_markdown(f"{prefix}-owner-notes", notes)
    validation_scan = validate_research_notebook_cells(composer.cells, SCREENING_SECTIONS)
    nb_path = _abs(notebook_path if notebook_path is not None else default_notebook_path)
    prov_path = _abs(provenance_path if provenance_path is not None else default_provenance_path)
    extra_metadata = {
        "dedicated_stage_notebook": True,
        "executed_phase": phase,
        "phase_selector_default": phase,
        "candidate_level_preflight_eligibility": notebook_kind == "screening",
        "accelerated_first_fold_first_screening": notebook_kind == "screening",
        "phase_options": list(config["gpu_runtime"]["notebook_phase_options"]),
        "frozen_development_partition_size": config["validation"]["development_partition_size"],
        "frozen_confirmation_partition_size": config["validation"]["confirmation_partition_size"],
        "frozen_outer_fold_count": 15,
        "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
        "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
    }
    if notebook_kind == "screening":
        extra_metadata.update(
            {
                "preflight_bundle_file_sha256_preserved_without_stage_a_rerun": "34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a",
                "stage_b_accepts_existing_preflight_bundle_unchanged_gate": True,
                "stage_c_and_stage_d_separate_notebooks": True,
            }
        )
    return _provenance_and_notebook(
        root=root,
        notebook_kind=notebook_kind,
        notebook_path=nb_path,
        provenance_path=prov_path,
        config_path=config_file,
        config=config,
        config_sha=config_sha,
        external_inputs=external_inputs,
        exported=exported,
        composer=composer,
        validation_scan=validation_scan,
        sections=SCREENING_SECTIONS,
        notes_markdown=notes,
        extra_metadata=extra_metadata,
    )


def build_gpu_screening_notebook(
    *,
    repo_root: str | Path,
    config_path: str | Path = "configs/m8b_gpu_research.json",
    input_manifest_path: str | Path = "reports/m8b_kaggle_input_manifest.json",
    dependency_manifest_path: str | Path = "reports/m8b_gpu_dependency_manifest.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    robustness_protocol_path: str | Path = "reports/m3_robustness_protocol.json",
    m2_feature_audit_path: str | Path = "reports/m2_feature_audit.csv",
    notebook_path: str | Path = "notebooks/research/m8b_gpu_foundation_screening.ipynb",
    provenance_path: str | Path = "reports/m8b_gpu_foundation_screening_notebook_provenance.json",
) -> dict[str, Any]:
    return _build_campaign_notebook(
        notebook_kind="screening",
        section_roots=_SCREENING_SECTION_ROOTS,
        default_notebook_path="notebooks/research/m8b_gpu_foundation_screening.ipynb",
        default_provenance_path="reports/m8b_gpu_foundation_screening_notebook_provenance.json",
        repo_root=repo_root,
        config_path=config_path,
        input_manifest_path=input_manifest_path,
        dependency_manifest_path=dependency_manifest_path,
        m3_config_path=m3_config_path,
        m3_manifest_path=m3_manifest_path,
        robustness_protocol_path=robustness_protocol_path,
        m2_feature_audit_path=m2_feature_audit_path,
        notebook_path=notebook_path,
        provenance_path=provenance_path,
    )


def build_gpu_stage_c_validation_notebook(
    *,
    repo_root: str | Path,
    config_path: str | Path = "configs/m8b_gpu_research.json",
    input_manifest_path: str | Path = "reports/m8b_kaggle_input_manifest.json",
    dependency_manifest_path: str | Path = "reports/m8b_gpu_dependency_manifest.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    robustness_protocol_path: str | Path = "reports/m3_robustness_protocol.json",
    m2_feature_audit_path: str | Path = "reports/m2_feature_audit.csv",
    notebook_path: str | Path = "notebooks/research/m8b_gpu_stage_c_validation.ipynb",
    provenance_path: str | Path = STAGE_C_PROVENANCE_RELATIVE_PATH,
) -> dict[str, Any]:
    return _build_campaign_notebook(
        notebook_kind="stage_c_validation",
        section_roots=_STAGE_C_SECTION_ROOTS,
        default_notebook_path="notebooks/research/m8b_gpu_stage_c_validation.ipynb",
        default_provenance_path=STAGE_C_PROVENANCE_RELATIVE_PATH,
        repo_root=repo_root,
        config_path=config_path,
        input_manifest_path=input_manifest_path,
        dependency_manifest_path=dependency_manifest_path,
        m3_config_path=m3_config_path,
        m3_manifest_path=m3_manifest_path,
        robustness_protocol_path=robustness_protocol_path,
        m2_feature_audit_path=m2_feature_audit_path,
        notebook_path=notebook_path,
        provenance_path=provenance_path,
    )


def build_gpu_stage_d_robustness_notebook(
    *,
    repo_root: str | Path,
    config_path: str | Path = "configs/m8b_gpu_research.json",
    input_manifest_path: str | Path = "reports/m8b_kaggle_input_manifest.json",
    dependency_manifest_path: str | Path = "reports/m8b_gpu_dependency_manifest.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    robustness_protocol_path: str | Path = "reports/m3_robustness_protocol.json",
    m2_feature_audit_path: str | Path = "reports/m2_feature_audit.csv",
    notebook_path: str | Path = "notebooks/research/m8b_gpu_stage_d_robustness.ipynb",
    provenance_path: str | Path = STAGE_D_PROVENANCE_RELATIVE_PATH,
) -> dict[str, Any]:
    return _build_campaign_notebook(
        notebook_kind="stage_d_robustness",
        section_roots=_STAGE_D_SECTION_ROOTS,
        default_notebook_path="notebooks/research/m8b_gpu_stage_d_robustness.ipynb",
        default_provenance_path=STAGE_D_PROVENANCE_RELATIVE_PATH,
        repo_root=repo_root,
        config_path=config_path,
        input_manifest_path=input_manifest_path,
        dependency_manifest_path=dependency_manifest_path,
        m3_config_path=m3_config_path,
        m3_manifest_path=m3_manifest_path,
        robustness_protocol_path=robustness_protocol_path,
        m2_feature_audit_path=m2_feature_audit_path,
        notebook_path=notebook_path,
        provenance_path=provenance_path,
    )


def _campaign_runtime_cell(notebook_kind: str) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        *_runtime_verification_setup_lines(),
        "_DATA_ROOT_INFO = resolve_competition_data_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_competition_data_root'],",
        "    alternate_roots=tuple(CONFIG['gpu_runtime']['kaggle_competition_data_root_aliases']),",
        "    override_env=CONFIG['gpu_runtime']['data_root_override_env'],",
        ")",
        "DATA_ROOT = Path(_DATA_ROOT_INFO['root'])",
        "_MODEL_SOURCE_ROOT_INFO = resolve_model_source_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_model_source_root'],",
        "    override_env=CONFIG['gpu_runtime']['model_source_root_override_env'],",
        ")",
        "_MODEL_WORKSPACE_ROOT_INFO = resolve_model_workspace_root(",
        "    default_root=CONFIG['gpu_runtime']['default_kaggle_model_root'],",
        "    override_env=CONFIG['gpu_runtime']['model_workspace_root_override_env'],",
        ")",
        "os.environ[\"M8B_MODEL_ROOT\"] = _MODEL_WORKSPACE_ROOT_INFO['root']",
        "MODEL_ROOT = Path(os.environ[\"M8B_MODEL_ROOT\"])",
        "_MODEL_ASSET_RESOLUTION = prepare_model_asset_workspace(",
        "    config=CONFIG,",
        "    source_root=_MODEL_SOURCE_ROOT_INFO['root'],",
        "    workspace_root=MODEL_ROOT,",
        ")",
        "RESULTS_ROOT = Path(os.environ.get(CONFIG['gpu_runtime']['results_root_override_env'], CONFIG['gpu_runtime']['default_kaggle_results_root']))",
        "RESULTS_ROOT.mkdir(parents=True, exist_ok=True)",
        "CHECKPOINT_ROOT = RESULTS_ROOT / 'checkpoints'",
        "CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)",
        "_STAGE_B_GATE = CONFIG['gpu_runtime']['stage_gates']['stage_b_screen']",
        "_PREFLIGHT_PATH_OVERRIDE = os.environ.get(_STAGE_B_GATE['preflight_bundle_path_env'], '').strip()",
        "PREFLIGHT_BUNDLE_PATH = Path(_PREFLIGHT_PATH_OVERRIDE) if _PREFLIGHT_PATH_OVERRIDE else RESULTS_ROOT / _STAGE_B_GATE['default_preflight_bundle_filename']",
        "_PREFLIGHT_CHECKSUM_OVERRIDE = os.environ.get(_STAGE_B_GATE['preflight_checksum_path_env'], '').strip()",
        "PREFLIGHT_CHECKSUM_PATH = Path(_PREFLIGHT_CHECKSUM_OVERRIDE) if _PREFLIGHT_CHECKSUM_OVERRIDE else PREFLIGHT_BUNDLE_PATH.with_name(PREFLIGHT_BUNDLE_PATH.name + '.sha256')",
        "_GPU_ENVIRONMENT = {",
        "    'torch_version': str(torch.__version__),",
        "    'cuda_version': getattr(torch.version, 'cuda', None),",
        "    'cuda_available': _CUDA_AVAILABLE,",
        "    'device_count': int(torch.cuda.device_count()) if _CUDA_AVAILABLE else 0,",
        "    'device_name': _GPU_NAME,",
        "    'compute_capability': _GPU_CAPABILITY,",
        "    'total_memory_bytes': _GPU_TOTAL_MEMORY_BYTES,",
        "    'bf16_supported_by_runtime': _TORCH_CUDA_TENSOR_EXECUTION.get('bf16_supported_by_runtime'),",
        "    'bf16_assumed': False,",
        "    'flash_attention_assumed': False,",
        "    'torch_cuda_tensor_execution': _TORCH_CUDA_TENSOR_EXECUTION,",
        "    'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
        "    'runtime_profile_version': CONFIG['gpu_runtime_dependencies']['runtime_profile_version'],",
        "}",
        "print(json.dumps({'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'], 'distribution_metadata_versions': _DISTRIBUTION_VERSIONS, 'imported_module_versions': _MODULE_VERSIONS, 'runtime_verification': _RUNTIME_VERIFICATION, 'fresh_process_diagnostics': _FRESH_PROCESS_DIAGNOSTICS, 'torch_cuda_tensor_execution': _TORCH_CUDA_TENSOR_EXECUTION, 'gpu_environment': _GPU_ENVIRONMENT, 'data_root': _DATA_ROOT_INFO, 'model_source_root': _MODEL_SOURCE_ROOT_INFO, 'model_asset_resolution': _MODEL_ASSET_RESOLUTION, 'model_root': str(MODEL_ROOT), 'results_root': str(RESULTS_ROOT), 'preflight_bundle_path': str(PREFLIGHT_BUNDLE_PATH), 'preflight_checksum_path': str(PREFLIGHT_CHECKSUM_PATH)}, indent=2, sort_keys=True))",
    ]
    return "\n".join(lines) + "\n"


def _screening_validation_cell() -> str:
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            "_FROZEN_PROTOCOL = load_frozen_research_protocol(",
            "    data_root=DATA_ROOT,",
            "    config=CONFIG,",
            "    config_sha=CONFIG_FILE_SHA256,",
            "    m3_config_raw_text=M3_CONFIG_RAW_TEXT,",
            "    m3_manifest_raw_text=M3_LOCKED_REFERENCE_RAW_TEXT,",
            "    robustness_protocol_raw_text=ROBUSTNESS_PROTOCOL_RAW_TEXT,",
            "    m2_feature_audit_csv_text=M2_FEATURE_AUDIT_CSV_TEXT,",
            ")",
            "_FROZEN_VALIDATION_SUMMARY = {",
            "    'development_partition_size': len(_FROZEN_PROTOCOL.dev_ids),",
            "    'confirmation_partition_size': len(_FROZEN_PROTOCOL.confirm_ids),",
            "    'development_membership_sha256': CONFIG['validation']['development_membership_sha256'],",
            "    'confirmation_partition_sha256': CONFIG['validation']['confirmation_partition_sha256'],",
            "    'outer_fold_count': len(_FROZEN_PROTOCOL.expected_folds),",
            "    'stage_b_repeat_seed': CONFIG['validation']['stage_b']['repeat_seed'],",
            "    'stage_b_outer_folds': CONFIG['validation']['stage_b']['outer_folds'],",
            "    'stage_c_repeat_seeds': CONFIG['validation']['stage_c']['repeat_seeds'],",
            "    'stage_d_scenario_count': len(_FROZEN_PROTOCOL.scenario_specs),",
            "    'zero_support_column_count': len(_FROZEN_PROTOCOL.zero_support_columns),",
            "    'confirmation_partition_used_for_modeling': False,",
            "    'test_data_accessed': False,",
            "}",
            "print(json.dumps(_FROZEN_VALIDATION_SUMMARY, indent=2, sort_keys=True))",
            "print('FROZEN_M3_VALIDATION_RECONSTRUCTED_AND_VERIFIED')",
        ]
    ) + "\n"


def _campaign_setup_cell(notebook_kind: str) -> str:
    phase = {
        "screening": "stage_b_screen",
        "stage_c_validation": "stage_c_validation",
        "stage_d_robustness": "stage_d_robustness",
    }[notebook_kind]
    lines = [
        "from __future__ import annotations",
        "",
        f"_STAGE_PHASE = {phase!r}",
        "_CANDIDATE_IDS_ENV = os.environ.get(CONFIG['gpu_runtime']['notebook_candidate_subset_env'], '').strip()",
        "CANDIDATE_IDS = [item.strip() for item in _CANDIDATE_IDS_ENV.split(',') if item.strip()] or None",
        "_BUDGET_ENV = os.environ.get(CONFIG['gpu_runtime']['notebook_budget_env'], '').strip()",
        "TIME_BUDGET_SECONDS = float(_BUDGET_ENV) if _BUDGET_ENV else float(CONFIG['gpu_runtime']['target_conservative_stage_wall_seconds'])",
        "_AUTH_INFO = {}",
        "for _p in ('stage_c_validation', 'stage_d_robustness'):",
        "    _gate = CONFIG['gpu_runtime']['stage_gates'][_p]",
        "    _AUTH_INFO[_p] = {'authorization_env': _gate['authorization_env'], 'authorization_env_set_to_1': os.environ.get(_gate['authorization_env']) == '1', 'authorization_reference_present': bool(os.environ.get(_gate['authorization_reference_env'], '').strip())}",
    ]
    if notebook_kind == "screening":
        lines.append(
            "print(json.dumps({'notebook_phase': _STAGE_PHASE, 'candidate_ids_override': CANDIDATE_IDS, 'time_budget_seconds': TIME_BUDGET_SECONDS, 'preflight_bundle_path': str(PREFLIGHT_BUNDLE_PATH), 'stage_b_requires_candidate_level_verified_preflight': True, 'stage_b_admits_only_pass_candidates': True, 'stage_b_first_fold_first_persistence': True, 'stage_authorization_status': _AUTH_INFO}, indent=2, sort_keys=True))"
        )
    else:
        lines.append(
            "print(json.dumps({'notebook_phase': _STAGE_PHASE, 'candidate_ids_override': CANDIDATE_IDS, 'time_budget_seconds': TIME_BUDGET_SECONDS, 'stage_authorization_status': _AUTH_INFO, 'requires_explicit_authorization': True}, indent=2, sort_keys=True))"
        )
    return "\n".join(lines) + "\n"


def _campaign_execute_cell(notebook_kind: str) -> str:
    if notebook_kind == "screening":
        runner = "run_stage_b_screening_phase"
        extra_args = [
            "    preflight_bundle_path=PREFLIGHT_BUNDLE_PATH,",
            "    preflight_checksum_path=PREFLIGHT_CHECKSUM_PATH,",
        ]
    elif notebook_kind == "stage_c_validation":
        runner = "run_stage_c_validation_phase"
        extra_args = []
    elif notebook_kind == "stage_d_robustness":
        runner = "run_stage_d_robustness_phase"
        extra_args = []
    else:
        raise RuntimeError(f"Unsupported M8B campaign notebook kind: {notebook_kind}")
    lines = [
        "from __future__ import annotations",
        "",
        "_CAMPAIGN_DATA = " + runner + "(",
        "    data_root=DATA_ROOT,",
        "    config=CONFIG,",
        "    config_sha=CONFIG_FILE_SHA256,",
        "    m3_config_raw_text=M3_CONFIG_RAW_TEXT,",
        "    m3_manifest_raw_text=M3_LOCKED_REFERENCE_RAW_TEXT,",
        "    robustness_protocol_raw_text=ROBUSTNESS_PROTOCOL_RAW_TEXT,",
        "    m2_feature_audit_csv_text=M2_FEATURE_AUDIT_CSV_TEXT,",
        "    checkpoint_root=CHECKPOINT_ROOT,",
        "    model_root=MODEL_ROOT,",
        "    device='cuda',",
        "    candidate_ids=CANDIDATE_IDS,",
        "    time_budget_seconds=TIME_BUDGET_SECONDS,",
        *extra_args,
        ")",
        "_CAMPAIGN_SUMMARY = {",
        "    'phase': _STAGE_PHASE,",
        "    'phase_status': _CAMPAIGN_DATA['phase_status'],",
        "    'phase_status_reason': _CAMPAIGN_DATA.get('phase_status_reason'),",
        "    'preflight_gate': _CAMPAIGN_DATA.get('preflight_gate'),",
        "    'preflight_skipped_candidate_ids': _CAMPAIGN_DATA.get('preflight_skipped_candidate_ids', []),",
        "    'phase_authorization': _CAMPAIGN_DATA.get('phase_authorization'),",
        "    'resume_status': _CAMPAIGN_DATA['resume_status'],",
        "    'aggregate_metrics': _CAMPAIGN_DATA['aggregate_metrics'],",
        "    'budget': _CAMPAIGN_DATA['budget'],",
        "    'failure_count': len(_CAMPAIGN_DATA['failures']),",
        "    'candidates': {",
        "        cid: {",
        "            'status': rec.get('status'),",
        "            'fold_count_completed': rec.get('fold_count_completed'),",
        "            'aggregate_metrics': rec.get('aggregate_metrics'),",
        "            'first_fold_runtime_feasibility': rec.get('first_fold_runtime_feasibility'),",
        "            'first_fold_result_persisted_before_remaining_folds': rec.get('first_fold_result_persisted_before_remaining_folds'),",
        "            'skip_reason': rec.get('skip_reason'),",
        "            'scenario_count': len(rec.get('scenarios', {})) if isinstance(rec.get('scenarios'), dict) else 0,",
        "        }",
        "        for cid, rec in _CAMPAIGN_DATA['candidates'].items()",
        "    },",
        "}",
        "print(json.dumps(_CAMPAIGN_SUMMARY, indent=2, sort_keys=True))",
        "print('RESEARCH_PHASE_COMPLETED', _STAGE_PHASE, _CAMPAIGN_DATA['phase_status'])",
    ]
    return "\n".join(lines) + "\n"


def _campaign_export_cell(notebook_kind: str, exported: Any) -> str:
    notebook_name = {
        "screening": SCREENING_NOTEBOOK_NAME,
        "stage_c_validation": STAGE_C_NOTEBOOK_NAME,
        "stage_d_robustness": STAGE_D_NOTEBOOK_NAME,
    }[notebook_kind]
    provenance_rel = {
        "screening": "reports/m8b_gpu_foundation_screening_notebook_provenance.json",
        "stage_c_validation": STAGE_C_PROVENANCE_RELATIVE_PATH,
        "stage_d_robustness": STAGE_D_PROVENANCE_RELATIVE_PATH,
    }[notebook_kind]
    definition_rows = sorted(
        (entry["source_file"], entry["source_line_start"], entry["primary_name"], entry["source_definition_sha256"])
        for entry in _exported_sections(exported)
    )
    closure_sha = sha256_bytes(json.dumps(definition_rows, separators=(",", ":")).encode("utf-8"))
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            f"_SOURCE_CLOSURE_SHA256 = {closure_sha!r}",
            f"_GENERATOR_VERSION = {GENERATOR_VERSION!r}",
            f"_SOURCE_EXPORTER_VERSION = {SOURCE_EXPORTER_VERSION!r}",
            f"_WRITER_VERSION = {RESULT_WRITER_VERSION!r}",
            "_CODE_PROVENANCE = {",
            f"    'notebook_name': {notebook_name!r},",
            "    'notebook_sha256': 'verified_by_committed_provenance_report',",
            f"    'notebook_sha256_resolution': {provenance_rel!r},",
            "    'starting_checkpoint': CONFIG['starting_checkpoint'],",
            "    'writer_version': _WRITER_VERSION,",
            "    'generator_version': _GENERATOR_VERSION,",
            "    'source_exporter_version': _SOURCE_EXPORTER_VERSION,",
            "    'source_closure_sha256': _SOURCE_CLOSURE_SHA256,",
            "    'config_sha256': CONFIG_FILE_SHA256,",
            "    'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
            "    'runtime_profile_version': CONFIG['gpu_runtime_dependencies']['runtime_profile_version'],",
            "    'library_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'distribution_metadata_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'imported_module_versions': dict(_MODULE_VERSIONS),",
            "    'model_asset_resolution_method': _MODEL_ASSET_RESOLUTION['resolution_method'],",
            "    'model_source_root': _MODEL_ASSET_RESOLUTION['source_root'],",
            "    'model_workspace_root': _MODEL_ASSET_RESOLUTION['workspace_root'],",
            "    'research_input_root': str(RESEARCH_INPUT_ROOT),",
            "    'research_input_files_verified': _M8B_RESEARCH_INPUT_VERIFIED,",
            "}",
            "_RUNTIME_ENVIRONMENT = {",
            "    'python_version': platform.python_version(),",
            "    'platform': platform.platform(),",
            "    'runtime_profile_id': CONFIG['gpu_runtime_dependencies']['runtime_profile_id'],",
            "    'runtime_profile_version': CONFIG['gpu_runtime_dependencies']['runtime_profile_version'],",
            "    'distribution_metadata_versions': dict(_DISTRIBUTION_VERSIONS),",
            "    'imported_module_versions': dict(_MODULE_VERSIONS),",
            "    'runtime_verification': _RUNTIME_VERIFICATION,",
            "    'fresh_process_import_diagnostics': _FRESH_PROCESS_DIAGNOSTICS,",
            "    'torch_cuda_tensor_execution': _TORCH_CUDA_TENSOR_EXECUTION,",
            "    'model_source_root_info': _MODEL_SOURCE_ROOT_INFO,",
            "    'model_asset_resolution': _MODEL_ASSET_RESOLUTION,",
            "    'gpu_environment': _GPU_ENVIRONMENT,",
            "    'device': 'cuda',",
            "    'internet_access_prohibited': True,",
            "    'test_data_accessed': False,",
            "    'runtime_package_install_performed': False,",
            "    'model_download_performed': False,",
            "}",
            "_CAMPAIGN_PAYLOAD = build_result_bundle_payload(",
            "    _CAMPAIGN_DATA,",
            "    config=CONFIG,",
            "    config_sha256=CONFIG_FILE_SHA256,",
            "    code_provenance=_CODE_PROVENANCE,",
            "    runtime_environment=_RUNTIME_ENVIRONMENT,",
            ")",
            "_CAMPAIGN_BUNDLE_PATH = RESULTS_ROOT / ('m8b_research_results_' + _STAGE_PHASE + '.json')",
            "_CAMPAIGN_EXPORT = write_result_bundle(_CAMPAIGN_PAYLOAD, _CAMPAIGN_BUNDLE_PATH)",
            "print(json.dumps({'bundle_export': _CAMPAIGN_EXPORT, 'phase': _STAGE_PHASE, 'phase_status': _CAMPAIGN_PAYLOAD['phase_status']}, indent=2, sort_keys=True))",
            "print('RESEARCH_CAMPAIGN_BUNDLE_READY', str(_CAMPAIGN_BUNDLE_PATH))",
        ]
    ) + "\n"


def verify_research_notebook_policy(notebook_path: str | Path) -> dict[str, Any]:
    nb_path = Path(notebook_path)
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = notebook.get("metadata", {}).get("m8b_research", {})
    kind = meta.get("notebook_kind")
    if kind == "preflight":
        sections = PREFLIGHT_SECTIONS
    elif kind in {"screening", "stage_c_validation", "stage_d_robustness"}:
        sections = SCREENING_SECTIONS
    else:
        raise RuntimeError(f"Unknown M8B research notebook kind: {kind!r}")
    scan = validate_research_notebook_cells(notebook["cells"], sections)
    notebook_bytes = nb_path.read_bytes()
    if len(notebook_bytes) > MAX_RESEARCH_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"Research notebook serialized size {len(notebook_bytes)} bytes exceeds maximum allowed "
            f"{MAX_RESEARCH_NOTEBOOK_SIZE_BYTES} bytes: {nb_path}"
        )
    full_text = nb_path.read_text(encoding="utf-8")
    if "submission.csv" in full_text.lower():
        raise RuntimeError("Research notebook contains a prohibited leaderboard output filename literal")
    code_source_size = sum(
        len("".join(cell["source"]).encode("utf-8"))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    markdown_source_size = sum(
        len("".join(cell["source"]).encode("utf-8"))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    return {
        "notebook_path": str(nb_path),
        "notebook_kind": kind,
        "policy_scan": scan,
        "leaderboard_output_filename_absent": True,
        "serialized_size_bytes": len(notebook_bytes),
        "code_source_size_bytes": code_source_size,
        "markdown_source_size_bytes": markdown_source_size,
        "total_source_size_bytes": code_source_size + markdown_source_size,
        "max_serialized_size_bytes": MAX_RESEARCH_NOTEBOOK_SIZE_BYTES,
        "within_size_limit": len(notebook_bytes) <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES,
    }


def verify_research_notebook_provenance(
    notebook_path: str | Path,
    provenance_path: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    nb_path = Path(notebook_path)
    prov_path = Path(provenance_path)
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    if provenance.get("schema_version") != NOTEBOOK_SCHEMA:
        raise RuntimeError("Notebook provenance schema mismatch")
    if not nb_path.is_file():
        raise RuntimeError(f"Notebook not found: {nb_path}")
    actual_sha = sha256_file(nb_path)
    if actual_sha != provenance.get("notebook_sha256"):
        raise RuntimeError("Notebook SHA-256 differs from provenance record")
    actual_bytes = nb_path.read_bytes()
    actual_serialized_size = len(actual_bytes)
    if actual_serialized_size > MAX_RESEARCH_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"Notebook serialized size {actual_serialized_size} exceeds maximum allowed {MAX_RESEARCH_NOTEBOOK_SIZE_BYTES}"
        )
    if int(provenance.get("notebook_size_bytes", -1)) != actual_serialized_size:
        raise RuntimeError("Notebook serialized size differs from provenance record")
    if int(provenance.get("serialized_size_bytes", -1)) != actual_serialized_size:
        raise RuntimeError("Notebook serialized_size_bytes differs from provenance record")
    if provenance.get("max_serialized_size_bytes") != MAX_RESEARCH_NOTEBOOK_SIZE_BYTES or provenance.get("size_limit_enforced") is not True:
        raise RuntimeError("Notebook size-limit enforcement provenance missing or mismatched")
    if provenance.get("generator_version") != GENERATOR_VERSION or provenance.get("source_exporter_version") != SOURCE_EXPORTER_VERSION:
        raise RuntimeError("Notebook generator/source-exporter version mismatch")
    policy = verify_research_notebook_policy(nb_path)
    if policy["policy_scan"] != provenance["source_payload_policy"]["notebook_cell_validation_scan"]:
        raise RuntimeError("Notebook policy scan differs from provenance record")
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    actual_code_size = policy["code_source_size_bytes"]
    actual_markdown_size = policy["markdown_source_size_bytes"]
    if int(provenance.get("code_source_size_bytes", -1)) != actual_code_size:
        raise RuntimeError("Notebook code-source size differs from provenance record")
    if int(provenance.get("markdown_source_size_bytes", -1)) != actual_markdown_size:
        raise RuntimeError("Notebook markdown-source size differs from provenance record")
    if int(provenance.get("total_source_size_bytes", -1)) != actual_code_size + actual_markdown_size:
        raise RuntimeError("Notebook total source size differs from provenance record")
    cells = notebook["cells"]
    loader_cells = [
        (idx, "".join(cell["source"]))
        for idx, cell in enumerate(cells)
        if cell.get("cell_type") == "code" and "EXTERNAL_RESEARCH_INPUTS_VERIFIED" in "".join(cell["source"])
    ]
    if len(loader_cells) != 1:
        raise RuntimeError("Research notebook must contain exactly one external-research-input loader cell")
    loader_idx, loader_source = loader_cells[0]
    if "CONFIG_FILE_SHA256 = hashlib.sha256(CONFIG_RAW_TEXT.encode('utf-8')).hexdigest()" not in loader_source:
        raise RuntimeError("External-research-input loader must define CONFIG_FILE_SHA256 from verified configuration contents")
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        if idx != loader_idx and "CONFIG_FILE_SHA256" in source and idx < loader_idx:
            raise RuntimeError("CONFIG_FILE_SHA256 is referenced before the verified configuration loader cell")
    external_inputs = provenance.get("external_inputs", [])
    if not external_inputs:
        raise RuntimeError("Provenance has no externalized research inputs")
    if not provenance.get("external_input_policy", {}).get("externalized_static_metadata"):
        raise RuntimeError("Externalized research metadata policy missing")
    seen_external_paths: set[str] = set()
    for item in external_inputs:
        rel = str(item["path"])
        if rel.startswith("/") or ".." in Path(rel).parts or rel in seen_external_paths:
            raise RuntimeError(f"Invalid or duplicate external research input path in provenance: {rel}")
        seen_external_paths.add(rel)
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"External research input file missing: {rel}")
        if int(item.get("size_bytes", -1)) != path.stat().st_size:
            raise RuntimeError(f"External research input size changed: {rel}")
        if sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"External research input file SHA-256 changed: {rel}")
    source_defs = provenance.get("source_definitions", [])
    if not source_defs:
        raise RuntimeError("Provenance has no source definitions")
    for item in source_defs:
        cell_idx = int(item["notebook_cell_index"])
        if cell_idx < 0 or cell_idx >= len(cells):
            raise RuntimeError("Source definition maps to invalid notebook cell index")
        cell_source = "".join(cells[cell_idx]["source"])
        if item["primary_name"] not in cell_source:
            raise RuntimeError(f"Source definition primary name missing from mapped cell: {item['primary_name']}")
        source_file = root / item["source_file"]
        if not source_file.is_file():
            raise RuntimeError(f"Provenance source file missing: {item['source_file']}")
        if sha256_file(source_file) != item["source_file_sha256"]:
            raise RuntimeError(f"Source file SHA-256 changed since notebook generation: {item['source_file']}")
        lines = source_file.read_text(encoding="utf-8").splitlines()
        start = int(item["source_line_start"])
        end = int(item["source_line_end"])
        if start < 1 or end < start or end > len(lines):
            raise RuntimeError(f"Invalid source line range for {item['primary_name']}")
        # Reconstruct source snippet and verify definition hash.
        snippet = "\n".join(lines[start - 1 : end])
        if sha256_bytes(snippet.encode("utf-8")) != item["source_definition_sha256"]:
            raise RuntimeError(f"Source definition content changed since generation: {item['source_file']}:{item['primary_name']}")
        # The exported block should contain the exact source snippet in the mapped cell.
        if snippet not in cell_source and _normalize_whitespace(snippet) not in _normalize_whitespace(cell_source):
            raise RuntimeError(f"Source definition snippet not found in mapped notebook cell: {item['primary_name']}")
    definition_rows = sorted(
        (item["source_file"], item["source_line_start"], item["primary_name"], item["source_definition_sha256"])
        for item in source_defs
    )
    expected_closure = sha256_bytes(json.dumps(definition_rows, separators=(",", ":")).encode("utf-8"))
    if provenance["source_provenance"]["source_closure_sha256"] != expected_closure:
        raise RuntimeError("Provenance source closure SHA-256 inconsistent")
    extra = provenance.get("extra", {})
    if extra.get("ready_for_kaggle_gpu_execution") is True:
        raise RuntimeError("Local preparation must not claim Kaggle GPU execution")
    return {
        "status": "PASS",
        "notebook_path": str(nb_path),
        "provenance_path": str(prov_path),
        "notebook_sha256": actual_sha,
        "source_definition_count": len(source_defs),
        "source_file_count": provenance["source_provenance"]["source_file_count"],
        "policy_scan": policy["policy_scan"],
        "local_only_no_kaggle_execution_claim": True,
    }


def _normalize_whitespace(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines())
