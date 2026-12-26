"""Deterministic human-readable K04_1A Kaggle notebook generation and local execution.

The generated notebook consists of ordinary, plain-Python notebook cells organized
into nine documented sections. Predictive source definitions are exported verbatim
from the authoritative local repository with explicit provenance and dependency
resolution. No compressed payloads, encoded modules or runtime module
reconstruction are used.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.deployment.k04_1a_pipeline import (
    K04_1A_CONFIG_SCHEMA,
    K04_1A_DEFAULT_COMPETITION_DATA_ROOT,
    K04_1A_DEFAULT_SUBMISSION_PATH,
    K04_1A_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
    K04_1A_RUNTIME_FAILURE_ACTION,
    K04_1A_PIPELINE_VERSION,
    K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS,
    K04_1A_REQUIRED_RUNTIME_MODULES as _K04_1A_PIPELINE_REQUIRED_RUNTIME_MODULES,
    K04_1A_PYTHON_REQUIREMENT,
    K04_1A_XGBOOST_DISTRIBUTION_NAMES,
    load_k04_1a_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.deployment.k04_1a_pipeline import k04_scientific_definition_sha256
from novartis_pfs.deployment.k04_1a_source_export import (
    K04_1A_NOTEBOOK_SECTIONS,
    K04_1AReadableSourceExport,
    export_k04_1a_readable_source,
)

K04_1A_NOTEBOOK_SCHEMA = "k04-1a-notebook-provenance-v1"
K04_1A_NOTEBOOK_GENERATOR_VERSION = "k04-1a-notebook-generator-v1"
K04_1A_SOURCE_EXPORTER_VERSION = "k04-1a-readable-source-exporter-v1"
K04_1A_STARTING_COMMIT = "12daa9893324a8acb9f55a1e794690384c8173ab"
REPORT_DATE = "2026-12-26"
KAGGLE_COMPETITION_DATA_ROOT = K04_1A_DEFAULT_COMPETITION_DATA_ROOT
KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = tuple(K04_1A_KAGGLE_INSTALL_DEPENDENCIES)
K04_1A_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = tuple(_K04_1A_PIPELINE_REQUIRED_RUNTIME_MODULES)

_SECTION_DESCRIPTIONS: dict[int, str] = {
    1: (
        "Import standard-library and required third-party libraries, print native "
        "runtime diagnostics (actual Python, distribution metadata names/versions "
        "and imported module versions; informational lines before verification), "
        "define locked K04.1a registry-based configuration and native-runtime "
        "verification helpers, verify the embedded K04.1a configuration SHA-256, "
        "discover the active native runtime and match it against independently "
        "validated registry profiles using distribution metadata, imported module "
        "versions and required native API checks before any training. Kaggle Install "
        "dependencies must remain completely empty; no runtime package installation "
        "or native-library replacement is permitted. Unknown profiles fail with "
        "actionable diagnostics and request Architect review."
    ),
    2: (
        "Resolve the competition data root (or explicit local path overrides), load "
        "CSV tables as exact UTF-8 strings, and validate dynamic inference cohorts "
        "without assuming a fixed patient count or identifier list. Missing "
        "supplementary table files are handled as empty tables; patients without "
        "records remain present."
    ),
    3: (
        "Construct the locked component feature spaces from authoritative M5 feature "
        "definitions: `clinical_baseline + ecog` (30 raw features) for components A and B, "
        "and `F_SHARED_TRANSFER_V2` (146 raw features) for component C. No feature "
        "search, extra blocks or acquisition-sensitive raw features are added."
    ),
    4: (
        "Verify the locked complete 1,146-patient labeled registry training population: "
        "all STUDYTYPE=2, Day-99 landmark PROGRESSDAY > 99, 606 observed progression "
        "events, 540 right-censored observations, locked patient membership fingerprint "
        "and locked training-file SHA-256 integrity hashes."
    ),
    5: (
        "Define training-only preprocessing for the `clinical_value_focused` policy and "
        "isolation guards. Imputation, encoding, support filtering and scaling "
        "parameters are fit only on the complete 1,146-patient training population."
    ),
    6: (
        "Fit the exact accepted K04/K03 three-component ensemble architecture on all "
        "1,146 labeled registry patients using the verified native Kaggle runtime: "
        "component A `REF_K02_AFT_ECOG_CLEAN` (XGBoost native `survival:aft`), component B "
        "`M7_XGBCOX_ECOG_CLEAN` (XGBoost native `survival:cox`), and component C "
        "`M7_RANK_TRANSFER_CLEAN` (regularized pairwise survival ranking linear model on "
        "`F_SHARED_TRANSFER_V2`). Fixed locked components, no tuning, weight changes, "
        "outer-fold averaging, feature search or backend substitution. Each component "
        "emits complete-training-population reference scores for ECDF normalization."
    ),
    7: (
        "Predict progression risk for each component on the dynamic inference cohort, "
        "preserving input row order and exact identifier strings, and normalize each "
        "component independently with its complete-training-reference empirical CDF "
        "midrank F(r) = (number below r + 0.5 * number equal to r) / n_reference. Higher "
        "normalized value means greater progression risk."
    ),
    8: (
        "Validate the strict submission contract (exact `USUBJID,prediction` header, "
        "16-character identifiers, finite numeric non-Boolean/non-complex normalized "
        "ensemble predictions in [0,1]), write UTF-8 CSV, and validate dynamic "
        "`sample_submission.csv` alignment when present."
    ),
    9: (
        "Execute the end-to-end K04.1a native-runtime pipeline, print only the aggregate "
        "execution summary (no patient identifiers), and confirm that "
        "`/kaggle/working/submission.csv` is ready for Owner manual submission. "
        "Historical confirmation is not independent for this full-data refit and no "
        "in-sample concordance is computed as generalization evidence."
    ),
}

_FORBIDDEN_IMPORTS = frozenset(
    {"base64", "zlib", "subprocess", "zipimport", "novartis_pfs"}
)
_FORBIDDEN_RUNTIME_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("base64_encoded_source", r"\bbase64\b"),
    ("compressed_source_payload", r"\bzlib\b"),
    ("runtime_subprocess", r"\bsubprocess\b"),
    ("runtime_zip_reconstruction", r"\b(?:zipfile|zipimport|spec_from_file_location|exec_module)\b"),
    ("runtime_dynamic_exec", r"(?<![A-Za-z0-9_])(?:exec|eval)\s*\("),
    ("legacy_embedded_module_payload", r"_MODULE_B64|_BUNDLE_DIR|_MODULE_PATH"),
    ("wheelhouse_or_runtime_pip", r"wheelhouse|find-links|pip\s+install|python\s+-m\s+pip"),
    (
        "encoded_payload_literal",
        r"[A-Za-z0-9+/]{500,}={0,2}",
    ),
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


def _triple_quoted_json_assignment(name: str, raw_text: str) -> str:
    if '"""' in raw_text or "\\" in raw_text:
        raise RuntimeError(
            f"Cannot safely embed {name} as a readable triple-quoted string"
        )
    return f'{name} = """{raw_text}"""'


def validate_readable_notebook_cells(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate plain-source notebook policy and return inspectable scan results."""

    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    markdown_text = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"
    )
    local_project_imports: list[str] = []
    forbidden_imports: list[str] = []
    forbidden_calls: list[str] = []
    future_annotations_every_cell = True
    for cell in code_cells:
        source = "".join(cell["source"])
        try:
            compile(source, f"<{cell['id']}>", "exec")
        except SyntaxError as exc:
            raise RuntimeError(f"Generated code cell does not compile: {cell['id']}") from exc
        tree = ast.parse(source)
        has_future = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body[:1]
        )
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
                if node.level > 0 or module_name == "novartis_pfs" or module_name.startswith(
                    "novartis_pfs."
                ):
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
    section_headings_present = {
        str(section): f"## {section}. {title}" in markdown_text
        for section, _key, title in K04_1A_NOTEBOOK_SECTIONS
    }
    scan = {
        "code_cell_count": len(code_cells),
        "all_code_cells_compile": True,
        "future_annotations_in_every_code_cell": future_annotations_every_cell,
        "plain_python_source_cells": True,
        "local_project_import_nodes": sorted(set(local_project_imports)),
        "forbidden_import_nodes": sorted(set(forbidden_imports)),
        "forbidden_dynamic_call_nodes": sorted(set(forbidden_calls)),
        "forbidden_text_pattern_hits": pattern_hits,
        "all_section_headings_present": all(section_headings_present.values()),
        "section_headings_present": section_headings_present,
        "no_prohibited_source_mechanisms": (
            not local_project_imports
            and not forbidden_imports
            and not forbidden_calls
            and not pattern_hits
            and all(section_headings_present.values())
            and future_annotations_every_cell
        ),
    }
    if not scan["no_prohibited_source_mechanisms"]:
        raise RuntimeError(
            "Generated K04_1A notebook failed readable-source validation: "
            + json.dumps(scan, sort_keys=True)
        )
    return scan


class _NotebookComposer:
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

    def add_code(
        self,
        cell_id: str,
        source: str,
        *,
        section: int,
        role: str,
        description: str,
    ) -> int:
        index = self.next_index
        self.cells.append(_cell_code(cell_id, source))
        self.generated_cells.append(
            {
                "cell_index": index,
                "cell_id": cell_id,
                "section": section,
                "role": role,
                "description": description,
                "source_kind": "notebook_generated_utility"
                if role != "exported_source_definitions"
                else "authoritative_repository_definitions",
            }
        )
        if role != "exported_source_definitions":
            self.section_code.setdefault(section, []).append((index, cell_id))
        return index


def _source_comment(entry: Mapping[str, Any]) -> str:
    comment = (
        f"# Authoritative source: {entry['source_file']}"
        f":{entry['source_line_start']}-{entry['source_line_end']} | "
        f"{entry['kind']} {', '.join(entry['symbols'])} | "
        f"definition sha256 {entry['source_definition_sha256'][:16]}"
    )
    if entry["equivalent_source_definitions"]:
        extras = ", ".join(
            f"{item['source_file']}:{item['source_line_start']}-{item['source_line_end']}"
            for item in entry["equivalent_source_definitions"]
        )
        comment += f" | identical definition deduplicated from {extras}"
    return comment


def _exported_block(entry: Mapping[str, Any]) -> str:
    lines = [_source_comment(entry), entry["source"]]
    if entry["aliases"]:
        lines.append("# Import alias bindings resolved during notebook generation:")
        lines.extend(entry["aliases"])
    return "\n".join(lines)


def _add_exported_section_cells(
    composer: _NotebookComposer,
    section: int,
    entries: list[dict[str, Any]],
    *,
    max_lines_per_cell: int = 240,
) -> None:
    if not entries:
        return
    chunks: list[list[tuple[dict[str, Any], str]]] = []
    current: list[tuple[dict[str, Any], str]] = []
    current_lines = 0
    for entry in entries:
        block = _exported_block(entry)
        block_lines = block.count("\n") + 1
        if current and current_lines + block_lines > max_lines_per_cell:
            chunks.append(current)
            current = []
            current_lines = 0
        current.append((entry, block))
        current_lines += block_lines
    if current:
        chunks.append(current)
    for chunk_number, chunk in enumerate(chunks, start=1):
        cell_id = f"k04_1a-s{section:02d}-src-{chunk_number:02d}"
        parts = ["from __future__ import annotations"]
        if chunk_number == 1:
            parts.append(
                f"# K04_1A section {section}: authoritative definitions reused verbatim "
                "from the local repository."
            )
        for _entry, block in chunk:
            parts.append(block)
        source = "\n\n".join(parts) + "\n"
        cell_index = composer.add_code(
            cell_id,
            source,
            section=section,
            role="exported_source_definitions",
            description=(
                f"Verbatim source definitions exported from the authoritative local "
                f"repository for K04_1A section {section}."
            ),
        )
        composer.section_code.setdefault(section, []).append((cell_index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (cell_index, cell_id)


def _expected_k04_1a_scientific_hash(config: Mapping[str, Any]) -> str:
    return k04_scientific_definition_sha256(config)


def _build_title_markdown() -> str:
    return "\n".join(
        [
            "# K04.1a — Registry-Based Kaggle-Native Runtime Full-Data Three-Family Survival Ensemble",
            "",
            "**Status:** deterministic plain-Python K04.1a registry-based native-runtime compatibility notebook generated from the accepted local repository (starting checkpoint `12daa9893324a8acb9f55a1e794690384c8173ab`). **Target status: `READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME` (local readiness only; this notebook does not execute or submit itself).**",
            "**Kaggle Native Runtime First Policy (registry-based extension):** discover the actual native Kaggle CPU runtime exactly as provided, match it against the locked versioned registry of independently validated profiles using installed distribution metadata, imported module versions and required native API checks, and fail with actionable diagnostics requesting Architect review when unsupported. **Leave Kaggle Install dependencies completely empty.** Do not install, replace, downgrade or upgrade native NumPy, pandas, SciPy, XGBoost or any base library; do not use runtime package-install commands, custom package overlays, network calls or external checkpoints.",
            "**Versioned native runtime profile registry:** `configs/kaggle_native_runtime_profile_registry.json` (schema `kaggle-native-runtime-profile-registry-v1`, version `1`) contains exactly two independently validated profiles, and the active profile is identified automatically at runtime. Profile 1 (accepted K04.1): `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` — Python `>=3.13,<3.14`, NumPy **2.1.3**, pandas **2.3.3**, SciPy **1.18.1**, XGBoost **3.5.0**. Profile 2 (K04.1a newly observed native runtime): `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` — Python `>=3.13,<3.14`, NumPy **2.1.3**, pandas **2.3.3**, SciPy **1.16.3**, XGBoost **3.4.1**. In either profile, imported XGBoost module version must match and exactly one compatible distribution `xgboost` or `xgboost-cpu` at the profile version must be present; CPU `device=cpu`/`tree_method=hist`, required native API checks (`numpy.char`, SciPy Cholesky/minimize/expit, XGBoost DMatrix/train and survival:cox/survival:aft probes) must pass. No unrestricted ranges, silent fallbacks or backend substitutions are permitted.",
            "**Scientific contract preserved exactly from accepted K04/K03:** selected architecture `ENS_K02_XGBCOX_RANK`; complete training population **1,146 labeled registry patients** (`STUDYTYPE=2`, `PROGRESSDAY > 99`, **606 observed progression events**, **540 right-censored observations**); exact three components, feature definitions, preprocessing rules, objectives, hyperparameters, seeds, regularization, equal 1/3 component weights, training-reference ECDF midrank normalization and higher-prediction = higher-risk orientation. Scientific definition hash `8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc`.",
            "- **Component A:** `REF_K02_AFT_ECOG_CLEAN` — native XGBoost `survival:aft` on `clinical_baseline + ecog` (30 raw features); risk = `-predicted_survival_time`.",
            "- **Component B:** `M7_XGBCOX_ECOG_CLEAN` — native XGBoost `survival:cox` on `clinical_baseline + ecog` (30 raw features); higher hazard means greater progression risk.",
            "- **Component C:** `M7_RANK_TRANSFER_CLEAN` — NumPy/SciPy pairwise survival ranking linear model on `F_SHARED_TRANSFER_V2` (146 raw features); higher score means greater progression risk.",
            "**Authorized K04.1a change only:** registry-based native runtime profile identification and compatibility with the newly observed native Kaggle environment while preserving the accepted K04.1 profile and all historical evidence byte-for-byte. No model research, optimization, feature/preprocessing/hyperparameter/weight change, backend substitution or confirmation rescoring. The 172 previously held-out confirmation patients are training members; historical confirmation C-index is not independent for K04.1a and no in-sample concordance is computed as generalization evidence.",
            "**Normalization:** each component is fitted independently on the complete 1,146-patient training population and produces complete-training reference scores; inference scores are mapped through the empirical CDF midrank `F(r) = (number of reference scores below r + 0.5 * number equal to r) / number_reference`; normalized risks are averaged with equal weights (1/3 each); no second normalization and no test-derived fitting/normalization.",
            "**Output:** `/kaggle/working/submission.csv` with exactly `USUBJID,prediction`, one finite numeric normalized ensemble risk in [0,1] per dynamic `test.csv` patient; higher prediction means higher risk of earlier progression. Default competition root `/kaggle/input/competitions/novartis-breastcancer` (identical structure to local `data/`). Local verification may set `K04_1A_DATA_ROOT`, optional `K04_1A_INFERENCE_ROOT`, `K04_1A_INFERENCE_SPLIT`, `K04_1A_SUBMISSION_PATH`.",
            "This notebook contains ordinary, inspectable plain-Python source cells organized into nine sections. It contains no raw competition records, patient identifiers, fitted patient-level artifacts, OOF predictions, precomputed test predictions, encoded/compressed source or runtime module reconstruction.",
            "Owner: run all cells top-to-bottom, confirm native runtime profile registry matching PASS and aggregate summary/submission validation, then submit manually under competition limits. If the native runtime does not match an independently validated registry profile, execution stops with actionable diagnostics and requests Architect review; do not install or replace packages.",
        ]
    )

def _build_section_markdown(section: int, title: str) -> str:
    return "\n".join(
        [
            f"## {section}. {title}",
            "",
            _SECTION_DESCRIPTIONS[section],
        ]
    )


def _build_stdlib_imports_cell(exported: K04_1AReadableSourceExport) -> str:
    stdlib_lines = set(exported.stdlib_imports)
    stdlib_modules = sorted(line for line in stdlib_lines if line.startswith("import "))
    stdlib_froms = sorted(line for line in stdlib_lines if line.startswith("from "))
    third_party = set(exported.external_imports)
    third_party.update(
        {
            "import numpy as np",
            "import pandas as pd",
            "import scipy",
            "import xgboost as xgb",
        }
    )
    third_party_modules = sorted(
        line for line in third_party if line.startswith("import ")
    )
    third_party_froms = sorted(
        line for line in third_party if line.startswith("from ")
    )
    lines = [
        "from __future__ import annotations",
        "",
        "# Standard-library imports required by authoritative definitions.",
        *stdlib_modules,
        *stdlib_froms,
        "",
        "# Required third-party imports (direct imports; explicit diagnostics follow).",
        *third_party_modules,
        *third_party_froms,
    ]
    return "\n".join(lines) + "\n"


def _build_dependency_diagnostics_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Native Kaggle runtime diagnostics (observed target environment; no installation",
        "# or replacement of native libraries is permitted; Kaggle Install dependencies must",
        "# remain completely empty). The config cell below discovers the actual runtime,",
        "# matches it against the locked independently validated profile registry and strictly",
        "# verifies required imports/APIs/backend before any model training.",
        "import platform as _platform",
        "import sys as _sys",
        "import importlib.metadata as _importlib_metadata",
        "",
        "_ACTUAL_PYTHON = _platform.python_version()",
        "_ACTUAL_MINOR = str(_sys.version_info.major) + '.' + str(_sys.version_info.minor)",
        "print(",
        "    'NATIVE_RUNTIME_DIAGNOSTIC python=' + _ACTUAL_PYTHON",
        "    + ' python_minor_series=' + _ACTUAL_MINOR",
        "    + ' python_requirement=>=3.13,<3.14'",
        "    + ' runtime_profile_selection=automatic_registry_match'",
        ")",
        "for _dist_name in ('numpy', 'pandas', 'scipy', 'xgboost', 'xgboost-cpu'):",
        "    try:",
        "        _installed_dist_version = str(_importlib_metadata.version(_dist_name))",
        "        _dist_present = True",
        "    except _importlib_metadata.PackageNotFoundError:",
        "        _installed_dist_version = None",
        "        _dist_present = False",
        "    print(",
        "        'DEPENDENCY_DIAGNOSTIC distribution=' + _dist_name",
        "        + ' installed=' + str(_dist_present)",
        "        + ' distribution_version=' + str(_installed_dist_version)",
        "    )",
        "_ACTUAL_IMPORTED_MODULE_VERSIONS = {",
        "    'numpy': str(np.__version__),",
        "    'pandas': str(pd.__version__),",
        "    'scipy': str(scipy.__version__),",
        "    'xgboost': str(xgb.__version__),",
        "}",
        "for _module_name, _actual_version in _ACTUAL_IMPORTED_MODULE_VERSIONS.items():",
        "    print(",
        "        'DEPENDENCY_DIAGNOSTIC imported_module=' + _module_name",
        "        + ' imported_module_version=' + _actual_version",
        "    )",
        "print('DEPENDENCY_DIAGNOSTIC kaggle_install_dependencies_required=NONE; leave Kaggle Install dependencies completely empty; strict registry profile match and native API verification follow before training.')",
    ]
    return "\n".join(lines) + "\n"

def _build_config_cell(
    config_raw_text: str,
    config_file_sha: str,
) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Locked K04.1a registry-based configuration, verbatim from configs/k04_1a_kaggle_native_runtime.json.",
        _triple_quoted_json_assignment("K04_1A_CONFIG_RAW_TEXT", config_raw_text),
        f"_EXPECTED_K04_1A_CONFIG_FILE_SHA256 = {config_file_sha!r}",
        "if hashlib.sha256(K04_1A_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K04_1A_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded locked K04.1a configuration checksum mismatch')",
        "K04_1A_CONFIG = json.loads(K04_1A_CONFIG_RAW_TEXT)",
        "K04_1A_LOADED_CONFIG, K04_1A_LOADED_CONFIG_SHA256 = load_k04_1a_config(K04_1A_CONFIG)",
        "if K04_1A_LOADED_CONFIG != K04_1A_CONFIG:",
        "    raise RuntimeError('K04.1a configuration validation mutated or rejected locked configuration')",
        "K04_1A_RUNTIME_VERIFICATION = verify_k04_1a_native_runtime(K04_1A_LOADED_CONFIG['runtime_profile_registry'])",
        "if K04_1A_RUNTIME_VERIFICATION.get('status') != 'PASS':",
        "    raise RuntimeError('K04.1a native runtime verification failed; ' + K04_1A_RUNTIME_VERIFICATION.get('failure_action', ''))",
        "print('Locked K04.1a configuration verified; canonical_sha256=' + K04_1A_LOADED_CONFIG_SHA256 + '; file_sha256=' + _EXPECTED_K04_1A_CONFIG_FILE_SHA256)",
        "print('K04.1a native runtime registry match PASS before training: selected_profile=' + K04_1A_RUNTIME_VERIFICATION['runtime_profile_id'] + '; accepted_profiles=' + ','.join(K04_1A_RUNTIME_VERIFICATION['accepted_profile_ids']) + '; python=' + K04_1A_RUNTIME_VERIFICATION['python_version'] + '; distributions=' + str(K04_1A_RUNTIME_VERIFICATION['distribution_versions']) + '; imported_modules=' + str(K04_1A_RUNTIME_VERIFICATION['imported_module_versions']) + '; xgboost_distribution=' + K04_1A_RUNTIME_VERIFICATION['xgboost_distribution_name'] + '==' + K04_1A_RUNTIME_VERIFICATION['xgboost_distribution_version'] + '; required_api_checks_passed=' + str(K04_1A_RUNTIME_VERIFICATION['backend_probe']['all_required_api_checks_passed']) + '; cpu_backend_verified=' + str(K04_1A_RUNTIME_VERIFICATION['backend_probe']['cpu_execution_verified']) + '; kaggle_install_dependencies_required=NONE; leave Kaggle Install dependencies completely empty.')",
    ]
    return "\n".join(lines) + "\n"

def _build_environment_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import os",
        "from pathlib import Path",
        "",
        f"_KAGGLE_COMPETITION_DATA_ROOT = Path({KAGGLE_COMPETITION_DATA_ROOT!r})",
        "",
        "def _validate_training_input_root(root, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / 'train.csv').is_file():",
        "        raise RuntimeError(label + ' missing required training file: train.csv')",
        "    if not (root / 'train').is_dir():",
        "        raise RuntimeError(label + ' missing required training supplementary directory: train/')",
        "    return root.resolve()",
        "",
        "def _validate_inference_input_root(root, split, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / (split + '.csv')).is_file():",
        "        raise RuntimeError(label + ' missing required inference main file: ' + split + '.csv')",
        "    return root.resolve()",
        "",
        "def resolve_k04_1a_data_root():",
        "    override = os.environ.get('K04_1A_DATA_ROOT')",
        "    if override:",
        "        return _validate_training_input_root(Path(override), 'K04_1A_DATA_ROOT local override')",
        "    return _validate_training_input_root(_KAGGLE_COMPETITION_DATA_ROOT, 'Kaggle competition data root')",
        "",
        "DATA_ROOT = resolve_k04_1a_data_root()",
        "INFERENCE_SPLIT = os.environ.get('K04_1A_INFERENCE_SPLIT', 'test')",
        "_inference_override = os.environ.get('K04_1A_INFERENCE_ROOT')",
        "INFERENCE_ROOT = _validate_inference_input_root(Path(_inference_override), INFERENCE_SPLIT, 'K04_1A_INFERENCE_ROOT local override') if _inference_override else DATA_ROOT",
        f"SUBMISSION_PATH = Path(os.environ.get('K04_1A_SUBMISSION_PATH', {K04_1A_DEFAULT_SUBMISSION_PATH!r}))",
    ]
    return "\n".join(lines) + "\n"

def _build_execution_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "from pathlib import Path",
        "",
        "K04_1A_RESULT = run_k04_1a_calibration(",
        "    data_root=DATA_ROOT,",
        "    k04_1a_config=K04_1A_CONFIG,",
        "    inference_root=INFERENCE_ROOT,",
        "    inference_split=INFERENCE_SPLIT,",
        "    output_path=SUBMISSION_PATH,",
        "    return_artifacts=True,",
        ")",
        "_K04_1A_SUMMARY = aggregate_k04_1a_run_summary(K04_1A_RESULT)",
        "print(json.dumps(_K04_1A_SUMMARY, indent=2, sort_keys=True))",
        "if K04_1A_RESULT.submission_path is None or not Path(K04_1A_RESULT.submission_path).is_file():",
        "    raise RuntimeError('Submission file was not written')",
        "print('READY_FOR_MANUAL_SUBMISSION: ' + str(Path(K04_1A_RESULT.submission_path)))",
    ]
    return "\n".join(lines) + "\n"

def _build_owner_notes_markdown() -> str:
    return "\n".join(
        [
            "## Owner manual Kaggle execution notes",
            "",
            "1. **Leave Kaggle Install dependencies completely empty.** Use the observed native Kaggle CPU runtime without adding, replacing, downgrading or upgrading NumPy, pandas, SciPy, XGBoost or any base library.",
            "2. Kaggle settings: Accelerator **CPU**, Internet **disabled**, external checkpoints **none**. Attach competition data at `/kaggle/input/competitions/novartis-breastcancer` with structure identical to local `data/` (train.csv, test.csv, train/ and test/ each with eight supplementary table pairs). Local verification may set `K04_1A_DATA_ROOT` and optional `K04_1A_INFERENCE_ROOT`/`K04_1A_INFERENCE_SPLIT`/`K04_1A_SUBMISSION_PATH`.",
            "3. Run all cells top-to-bottom. Section 1 prints native runtime diagnostics, discovers the actual environment and automatically matches it against the locked versioned registry of independently validated profiles **before training**. Accepted profiles: (1) `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` (Python >=3.13,<3.14; NumPy 2.1.3; pandas 2.3.3; SciPy 1.18.1; XGBoost 3.5.0) and (2) `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` (Python >=3.13,<3.14; NumPy 2.1.3; pandas 2.3.3; SciPy 1.16.3; XGBoost 3.4.1). Exactly one compatible distribution `xgboost` or `xgboost-cpu` at the profile version, module-version checks, required native API checks (`numpy.char`, SciPy Cholesky/minimize/expit, XGBoost survival:cox/survival:aft CPU probes) and CPU `device=cpu`/`tree_method=hist` must pass.",
            "4. Confirm the final aggregate summary reports candidate/ensemble `ENS_K02_XGBCOX_RANK`, **1,146 patients / 606 events / 540 censored**, components A/B 30 raw features and component C 146 raw features, equal 1/3 weights, complete-training-reference ECDF midrank normalization, completed/converged fits, finite normalized predictions in [0,1], selected native runtime profile PASS, and that `/kaggle/working/submission.csv` passes strict validation and dynamic `sample_submission.csv` alignment when present.",
            "5. If the native runtime does not match any independently validated registry profile or any required import/API/backend check fails, the notebook stops with actionable diagnostics. **Do not install or replace packages or modify Kaggle's base libraries; request Architect review.** Do not relax compatibility checks or modify native libraries.",
            "6. The 172 previously held-out confirmation patients are training members in K04.1a; historical confirmation is not independent evidence and no in-sample concordance is used as generalization evidence. Submission is manual only; do not edit predictions or change locked architecture, features, preprocessing, hyperparameters, normalization or weights.",
        ]
    )

def build_k04_1a_notebook(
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
    config, config_sha_canonical = load_k04_1a_config(config_file)
    config_raw_text = config_file.read_bytes().decode("utf-8")
    config_file_sha = sha256_file(config_file)
    if k04_scientific_definition_sha256(config["k04_scientific_config"]) != config["scientific_definition_sha256"]:
        raise RuntimeError("K04.1a embedded K04 scientific definition hash mismatch")
    if [p["profile_id"] for p in config["runtime_profile_registry"]["profiles"]] != [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]:
        raise RuntimeError("K04.1a runtime profile registry profile ids mismatch")

    exported = export_k04_1a_readable_source(root)
    section_titles = {section: title for section, _key, title in K04_1A_NOTEBOOK_SECTIONS}
    section_keys = {section: key for section, key, _title in K04_1A_NOTEBOOK_SECTIONS}

    composer = _NotebookComposer()
    composer.add_markdown("k04_1a-title", _build_title_markdown())

    for section, _key, title in K04_1A_NOTEBOOK_SECTIONS:
        composer.add_markdown(
            f"k04_1a-s{section:02d}-heading",
            _build_section_markdown(section, title),
            section=section,
        )
        if section == 1:
            composer.add_code(
                "k04_1a-s01-imports",
                _build_stdlib_imports_cell(exported),
                section=section,
                role="stdlib_and_third_party_imports",
                description="Standard-library and required third-party direct imports.",
            )
            composer.add_code(
                "k04_1a-s01-dependency-diagnostics",
                _build_dependency_diagnostics_cell(),
                section=section,
                role="dependency_availability_and_version_diagnostics",
                description=(
                    "Informational dependency availability and version diagnostics "
                    "using direct imports; no runtime installation."
                ),
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k04_1a-s01-locked-config",
                _build_config_cell(config_raw_text, config_file_sha),
                section=section,
                role="locked_configuration_and_native_runtime_verification",
                description="Embedded readable locked K04.1a native-runtime configuration with SHA-256 verification and strict native-runtime verification before training.",
            )
        elif section == 2:
            composer.add_code(
                "k04_1a-s02-environment",
                _build_environment_cell(),
                section=section,
                role="environment_and_input_root_adapter",
                description="Dynamic Kaggle competition data root resolution with configurable local path overrides.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        else:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            if section == 9:
                composer.add_code(
                    "k04_1a-s09-execute",
                    _build_execution_cell(),
                    section=section,
                    role="pipeline_execution_and_aggregate_summary",
                    description="Run the end-to-end K04_1A pipeline and print only the aggregate execution summary.",
                )
    composer.add_markdown("k04_1a-owner-notes", _build_owner_notes_markdown())

    validation_scan = validate_readable_notebook_cells(composer.cells)
    notebook = {
        "cells": composer.cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
            "k04_1a": {
                "schema_version": K04_1A_CONFIG_SCHEMA,
                "pipeline_version": K04_1A_PIPELINE_VERSION,
                "generator_version": K04_1A_NOTEBOOK_GENERATOR_VERSION,
                "source_exporter_version": K04_1A_SOURCE_EXPORTER_VERSION,
                "candidate_id": config["candidate_id"],
                "locked_config_sha256": config_file_sha,
                "code_only": True,
                "contains_patient_data": False,
                "readable_plain_source": True,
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
    if len(notebook_bytes) > K04_1A_MAX_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"K04_1A notebook serialized UTF-8 size {len(notebook_bytes)} exceeds limit {K04_1A_MAX_NOTEBOOK_SIZE_BYTES}"
        )

    # Source provenance mapping to actual generated notebook cells.
    source_definitions: list[dict[str, Any]] = []
    for section in sorted(exported.sections):
        for entry in exported.sections[section]:
            cell_index, cell_id = composer.node_cell[entry["key"]]
            source_definitions.append(
                {
                    "notebook_cell_index": cell_index,
                    "notebook_cell_id": cell_id,
                    "section": section,
                    "section_title": section_titles[section],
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
    source_file_map = {
        path: meta["sha256"] for path, meta in sorted(exported.source_files.items())
    }
    source_file_hashes_sha = sha256_bytes(
        json.dumps(source_file_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    definition_hash_rows = sorted(
        (
            item["source_file"],
            item["source_line_start"],
            item["primary_name"],
            item["source_definition_sha256"],
        )
        for item in source_definitions
    )
    source_definition_hashes_sha = sha256_bytes(
        json.dumps(definition_hash_rows, separators=(",", ":")).encode("utf-8")
    )
    section_payload: list[dict[str, Any]] = []
    for section, key, title in K04_1A_NOTEBOOK_SECTIONS:
        md_index, md_id = composer.section_markdown[section]
        code_cells = composer.section_code.get(section, [])
        section_payload.append(
            {
                "section": section,
                "key": key,
                "title": title,
                "markdown_cell_index": md_index,
                "markdown_cell_id": md_id,
                "code_cell_indices": [index for index, _cell_id in code_cells],
                "code_cell_ids": [cell_id for _index, cell_id in code_cells],
                "source_definition_count": sum(
                    1 for entry in source_definitions if entry["section"] == section
                ),
            }
        )
    kind_counts: dict[str, int] = {}
    for entry in source_definitions:
        kind_counts[entry["kind"]] = kind_counts.get(entry["kind"], 0) + 1
    provenance = {
        "schema_version": K04_1A_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_repository_commit": K04_1A_STARTING_COMMIT,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "generator_version": K04_1A_NOTEBOOK_GENERATOR_VERSION,
        "source_exporter_version": K04_1A_SOURCE_EXPORTER_VERSION,
        "notebook_path": notebook_file.relative_to(root).as_posix()
        if notebook_file.is_relative_to(root)
        else notebook_file.as_posix(),
        "notebook_sha256": sha256_bytes(notebook_bytes),
        "notebook_size_bytes": len(notebook_bytes),
        "code_only": True,
        "notebook_has_outputs": False,
        "execution_counts_present": False,
        "cell_counts": {
            "total": len(composer.cells),
            "markdown": sum(1 for c in composer.cells if c["cell_type"] == "markdown"),
            "code": sum(1 for c in composer.cells if c["cell_type"] == "code"),
        },
        "locked_config_path": config_file.relative_to(root).as_posix()
        if config_file.is_relative_to(root)
        else config_file.as_posix(),
        "locked_config_file_sha256": config_file_sha,
        "locked_config_canonical_sha256": config_sha_canonical,
        "accepted_k04_reference": dict(config["accepted_references"]["accepted_k04_reference"]),
        "accepted_k04_1_reference": dict(config["accepted_references"]["accepted_k04_1_reference"]),
        "runtime_profile_registry_path": config["runtime_profile_registry_path"],
        "runtime_profile_registry_file_sha256": config["runtime_profile_registry_file_sha256"],
        "runtime_profile_registry_canonical_sha256": config["runtime_profile_registry_canonical_sha256"],
        "runtime_profile_registry_schema_version": config["runtime_profile_registry"]["schema_version"],
        "runtime_profile_registry_version": config["runtime_profile_registry"]["registry_version"],
        "accepted_runtime_profiles": list(config["runtime_profile_registry"]["profiles"]),
        "runtime_profile_selection": "automatic_from_locked_registry",
        "native_runtime_first_policy": dict(config["native_runtime_first_policy"]),
        "training_population_contract": dict(config["k04_scientific_config"]["training_population"]),
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "original_k04_preserved_byte_for_byte": True,
        "notebook_size_limit_bytes": K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": len(notebook_bytes) <= K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "starting_repository_commit": K04_1A_STARTING_COMMIT,
            "scientific_starting_checkpoint": config["starting_checkpoint"],
            "source_root": "src",
            "exporter_version": K04_1A_SOURCE_EXPORTER_VERSION,
            "source_file_count": len(exported.source_files),
            "source_files": [
                {"path": path, **meta}
                for path, meta in sorted(exported.source_files.items())
            ],
            "source_file_hashes_sha256": source_file_hashes_sha,
            "source_definition_count": len(source_definitions),
            "original_source_definition_count": exported.summary[
                "original_definition_count"
            ],
            "deduplicated_definition_count": exported.summary[
                "deduplicated_definition_count"
            ],
            "deduplicated_definitions": exported.deduplicated_definitions,
            "source_definition_hashes_sha256": source_definition_hashes_sha,
            "definition_kind_counts": kind_counts,
            "section_definition_counts": exported.summary[
                "section_definition_counts"
            ],
            "exported_source_line_count": exported.summary[
                "source_definition_lines"
            ],
            "alias_bindings": exported.local_aliases,
            "stdlib_imports": exported.stdlib_imports,
            "third_party_imports": exported.external_imports,
            "source_definition_provenance_inspectable": True,
        },
        "source_payload_policy": {
            "plain_readable_python_cells": True,
            "base64_encoded_source_present": False,
            "compressed_source_payloads_present": False,
            "embedded_zip_modules_present": False,
            "runtime_module_extraction_or_reconstruction": False,
            "dynamic_exec_of_source_strings": False,
            "obfuscated_python_present": False,
            "runtime_imports_from_local_project_repository": False,
            "notebook_cell_validation_scan": validation_scan,
        },
        "provenance_integrity": {
            "source_files_and_hashes_recorded": True,
            "symbols_dependency_order_and_cell_mapping_recorded": True,
            "starting_repository_commit": K04_1A_STARTING_COMMIT,
            "locked_model_configuration_reference": "configs/k04_1a_kaggle_native_runtime.json",
            "accepted_k04_config_sha256": config["accepted_references"]["accepted_k04_reference"]["original_k04_config_file_sha256"],
            "accepted_k04_1_config_sha256": config["accepted_references"]["accepted_k04_1_reference"]["config_sha256"],
            "scientific_definition_sha256": config["scientific_definition_sha256"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "accepted_runtime_profile_ids": [p["profile_id"] for p in config["runtime_profile_registry"]["profiles"]],
            "runtime_profile_registry_canonical_sha256": config["runtime_profile_registry_canonical_sha256"],
            "native_runtime_first_policy": config["native_runtime_first_policy"]["policy_name"],
            "training_population_is_complete_1146_labeled_registry": True,
            "historical_confirmation_not_independent_for_k04_1a": True,
            "locked_config_file_sha256": config_file_sha,
            "readable_source_generation_deterministic": True,
        },
        "embedded_data_policy": {
            "raw_competition_records_embedded": False,
            "patient_identifiers_embedded": False,
            "patient_level_oof_predictions_embedded": False,
            "precomputed_test_predictions_embedded": False,
            "credentials_or_tokens_embedded": False,
            "external_internet_runtime_access_required": False,
        },
        "dynamic_inference_contract": {
            "default_kaggle_competition_data_root": KAGGLE_COMPETITION_DATA_ROOT,
            "competition_data_root_structure": "identical to local data/ directory (train.csv, test.csv, train/ and test/ each with eight supplementary table pairs)",
            "local_data_root_override_env": "K04_1A_DATA_ROOT",
            "local_inference_root_override_env": "K04_1A_INFERENCE_ROOT",
            "local_inference_split_override_env": "K04_1A_INFERENCE_SPLIT",
            "local_submission_path_override_env": "K04_1A_SUBMISSION_PATH",
            "test_patient_count_hardcoded": False,
            "patient_identities_hardcoded": False,
            "hidden_test_cohort_size_assumed": False,
            "supplementary_tables_read_dynamically": True,
            "missing_supplementary_table_files_treated_as_empty": True,
            "empty_or_sparse_tables_supported": True,
            "sample_submission_required_for_inference": False,
            "sample_submission_alignment_validated_when_present": True,
            "exact_id_string_preservation": True,
            "output_path": "/kaggle/working/submission.csv",
            "internet_access_prohibited": True,
        },
        "runtime_dependency_manifest": {
            "native_runtime_first_policy": "kaggle_native_runtime_first",
            "runtime_profile_registry_path": config["runtime_profile_registry_path"],
            "runtime_profile_registry_file_sha256": config["runtime_profile_registry_file_sha256"],
            "runtime_profile_registry_canonical_sha256": config["runtime_profile_registry_canonical_sha256"],
            "runtime_profile_registry_schema_version": config["runtime_profile_registry"]["schema_version"],
            "runtime_profile_registry_version": config["runtime_profile_registry"]["registry_version"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "accepted_runtime_profiles": [
                {
                    "profile_id": p["profile_id"],
                    "profile_version": p["profile_version"],
                    "status": p["status"],
                    "validation_milestone": p["validation_milestone"],
                    "expected_distribution_versions": dict(p["expected_distribution_versions"]),
                    "expected_module_versions": dict(p["expected_module_versions"]),
                    "xgboost_accepted_distribution_names": list(p["xgboost_accepted_distribution_names"]),
                    "xgboost_expected_version": p["xgboost_expected_version"],
                }
                for p in config["runtime_profile_registry"]["profiles"]
            ],
            "required_import_modules": list(K04_1A_REQUIRED_RUNTIME_MODULES),
            "required_native_import_checks": list(K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS),
            "native_python_requirement": K04_1A_PYTHON_REQUIREMENT,
            "native_distribution_versions": "profile-specific exact values from locked registry",
            "native_imported_module_versions": "profile-specific exact values from locked registry",
            "xgboost_accepted_distribution_names": list(K04_1A_XGBOOST_DISTRIBUTION_NAMES),
            "xgboost_expected_version": "profile-specific exact value from locked registry",
            "unknown_profile_fails_actionably": True,
            "registry_profile_import_api_checks_required": True,
            "kaggle_install_dependencies_required": [],
            "kaggle_install_dependencies_must_remain_empty": True,
            "configured_via_kaggle_install_dependencies": False,
            "intentionally_absent_kaggle_install_dependencies": True,
            "original_k04_local_reference_preserved_for_comparison_only": True,
            "xgboost_cpu_backend": True,
            "gpu_required": False,
            "kaggle_environment_verified": False,
            "local_compatibility_environments_verified": [
                "Accepted K04.1 isolated environment preserved unchanged: Python 3.13.7, numpy 2.1.3, pandas 2.3.3, scipy 1.18.1, xgboost distribution 3.5.0/module 3.5.0; same-runtime parity PASS.",
                "K04.1a isolated environment: Python 3.13.7, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, xgboost distribution 3.4.1/module 3.4.1; cross-environment parity and same-runtime parity tested.",
            ],
            "runtime_dependency_diagnostics_section_present": True,
            "native_runtime_must_be_verified_before_training": True,
            "dependency_availability_and_distribution_name_diagnostics_present": True,
            "dependency_version_diagnostics_informational_only": False,
            "dependency_version_mismatch_enforcement_present": True,
            "fail_on_native_runtime_version_mismatch_before_training": True,
            "dependency_mismatch_failure_is_actionable_and_requests_architect_review": True,
            "runtime_dependency_installation_commands_present": False,
            "runtime_install_attempted": False,
            "internet_access_required": False,
            "failure_action": K04_1A_RUNTIME_FAILURE_ACTION,
        },
    }
    if provenance_path is not None:
        prov_file = Path(provenance_path)
        if not prov_file.is_absolute():
            prov_file = root / prov_file
        prov_file.parent.mkdir(parents=True, exist_ok=True)
        prov_file.write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return provenance


def execute_k04_1a_notebook(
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
        raise RuntimeError("K04_1A notebook is expected to be code-only with no stored outputs")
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
                code = compile(source, f"<k04_1a-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
        result = namespace.get("K04_1A_RESULT")
        if result is None:
            raise RuntimeError("Notebook execution did not produce K04_1A_RESULT")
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
