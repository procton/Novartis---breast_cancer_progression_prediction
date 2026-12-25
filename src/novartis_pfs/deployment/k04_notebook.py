"""Deterministic human-readable K04 Kaggle notebook generation and local execution.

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

from novartis_pfs.deployment.k04_pipeline import (
    K04_CONFIG_SCHEMA,
    K04_DEFAULT_COMPETITION_DATA_ROOT,
    K04_DEFAULT_SUBMISSION_PATH,
    K04_KAGGLE_INSTALL_DEPENDENCIES,
    K04_MAX_NOTEBOOK_SIZE_BYTES,
    K04_PIPELINE_VERSION,
    K04_REQUIRED_RUNTIME_MODULES as _K04_PIPELINE_REQUIRED_RUNTIME_MODULES,
    load_k04_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.deployment.k04_source_export import (
    K04_NOTEBOOK_SECTIONS,
    K04ReadableSourceExport,
    export_k04_readable_source,
)

K04_NOTEBOOK_SCHEMA = "k04-notebook-provenance-v1"
K04_NOTEBOOK_GENERATOR_VERSION = "k04-notebook-generator-v1"
K04_SOURCE_EXPORTER_VERSION = "k04-readable-source-exporter-v1"
K04_STARTING_COMMIT = "502b77b063b6dd33adde8c99763b0eff059ae291"
REPORT_DATE = "2026-12-25"
KAGGLE_COMPETITION_DATA_ROOT = K04_DEFAULT_COMPETITION_DATA_ROOT
KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = tuple(K04_KAGGLE_INSTALL_DEPENDENCIES)
K04_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = tuple(_K04_PIPELINE_REQUIRED_RUNTIME_MODULES)

_SECTION_DESCRIPTIONS: dict[int, str] = {
    1: (
        "Import standard-library and required third-party libraries, print explicit "
        "pinned dependency availability/version diagnostics (informational lines; "
        "actionable hard failure on mismatch; no runtime installation), define locked "
        "K04 configuration helpers and verify the embedded K04 release configuration "
        "JSON against its SHA-256 hash. All code in this notebook is plain readable Python."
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
        "Fit the exact accepted K03 three-component ensemble architecture on all 1,146 "
        "labeled registry patients: component A `REF_K02_AFT_ECOG_CLEAN` (XGBoost native "
        "`survival:aft`), component B `M7_XGBCOX_ECOG_CLEAN` (XGBoost native `survival:cox`), "
        "and component C `M7_RANK_TRANSFER_CLEAN` (regularized pairwise survival ranking "
        "linear model on `F_SHARED_TRANSFER_V2`). Fixed locked components, no tuning, "
        "weight changes, outer-fold averaging or feature search. Each component emits "
        "complete-training-population reference scores for ECDF normalization."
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
        "Execute the end-to-end K04 full-data pipeline, print only the aggregate "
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
        for section, _key, title in K04_NOTEBOOK_SECTIONS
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
            "Generated K04 notebook failed readable-source validation: "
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
        cell_id = f"k04-s{section:02d}-src-{chunk_number:02d}"
        parts = ["from __future__ import annotations"]
        if chunk_number == 1:
            parts.append(
                f"# K04 section {section}: authoritative definitions reused verbatim "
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
                f"repository for K04 section {section}."
            ),
        )
        composer.section_code.setdefault(section, []).append((cell_index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (cell_index, cell_id)


def _expected_k04_scientific_hash(config: Mapping[str, Any]) -> str:
    from novartis_pfs.deployment.k04_pipeline import k04_scientific_definition_sha256
    return k04_scientific_definition_sha256(config)


def _build_title_markdown() -> str:
    dependencies = ", ".join(f"`{spec}`" for spec in KAGGLE_INSTALL_DEPENDENCIES)
    return "\n".join(
        [
            "# K04 — Human-Readable Kaggle Production Release (Full-Data Three-Family Survival Ensemble)",
            "",
            "**Status:** deterministic plain-Python K04 production-release notebook generated from the accepted local repository (M10 starting checkpoint `502b77b063b6dd33adde8c99763b0eff059ae291`). K04 is the full-data refit of the accepted selected architecture `ENS_K02_XGBCOX_RANK` for Owner manual Kaggle execution; no automatic submission or promotion is performed.",
            "**Selected architecture:** exact accepted three-component ensemble with equal 1/3 weights and training-reference ECDF midrank normalization:",
            "- **Component A:** `REF_K02_AFT_ECOG_CLEAN` — native XGBoost `survival:aft` on `clinical_baseline + ecog` (30 raw features), fixed K02 configuration (`max_depth=2`, `eta=0.05`, `num_boost_round=100`, `min_child_weight=5`, `reg_lambda=1`, `subsample=0.8`, `colsample_bytree=0.8`, `aft_loss_distribution=normal`, scale 1, CPU, seed 0, nthread 2); risk = `-predicted_survival_time`.",
            "- **Component B:** `M7_XGBCOX_ECOG_CLEAN` — native XGBoost `survival:cox` on `clinical_baseline + ecog`, fixed strong M7 configuration (`max_depth=2`, `eta=0.05`, `num_boost_round=100`, `min_child_weight=10`, `reg_lambda=10`, `subsample=0.8`, `colsample_bytree=0.8`, reg_alpha 0, CPU, seed 0, nthread 2); higher hazard means greater progression risk.",
            "- **Component C:** `M7_RANK_TRANSFER_CLEAN` — accepted M7 NumPy/SciPy pairwise survival ranking linear model on `F_SHARED_TRANSFER_V2` (146 raw features), `l2=1.0`, `max_iter=400`; higher score means greater progression risk.",
            "**Authorized K04 change:** training-population membership only — the complete locked **1,146 labeled registry training population** (`STUDYTYPE=2`, `PROGRESSDAY > 99`, **606 observed progression events**, **540 right-censored observations**) instead of the frozen 974-patient development partition. Learned preprocessing support/parameters, encoded-column support, model parameters and per-component training-reference ECDF distributions are recomputed exclusively from this complete training population. The 172 previously held-out confirmation patients are training members; the historical confirmation C-index is therefore not independent evidence for K04 and no in-sample concordance is computed or presented as generalization evidence.",
            "**Normalization:** each component is fitted independently on the complete 1,146-patient training population and produces complete-training reference scores; inference scores are mapped through the empirical CDF midrank `F(r) = (number of reference scores below r + 0.5 * number equal to r) / number_reference`. Normalized component risks are averaged with equal weights (1/3 each); no second normalization is applied to the combined ensemble score and no test-derived fitting/normalization is used.",
            "**Output:** `/kaggle/working/submission.csv` with exactly `USUBJID,prediction`, one finite numeric normalized ensemble risk in [0,1] per dynamic `test.csv` patient; higher prediction means higher risk of earlier progression.",
            "",
            "This notebook contains ordinary, inspectable plain-Python source cells organized into nine sections. It contains no raw competition records, patient identifiers, fitted patient-level artifacts, OOF predictions or precomputed test predictions, and uses no compressed/encoded source payloads or runtime module reconstruction.",
            "",
            f"**Kaggle environment:** internet access is prohibited; competition data root is `{KAGGLE_COMPETITION_DATA_ROOT}` (structure identical to local `data/`). Local runs may set `K04_DATA_ROOT` (and optional `K04_INFERENCE_ROOT`, `K04_INFERENCE_SPLIT`, `K04_SUBMISSION_PATH`).",
            "",
            f"**Required dependencies — configure in Kaggle Notebook Settings -> Install dependencies:** {dependencies} (standard library otherwise; no lifelines, scikit-learn, scikit-survival, torch or tensorflow). The notebook contains no runtime package-installation commands or custom dependency bundles; pinned dependency versions are checked and mismatches fail with actionable diagnostics.",
            "",
            "Owner: run all cells in order, inspect dependency diagnostics, final aggregate summary and submission validation, then submit manually under the competition limits. This notebook does not submit itself.",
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


def _build_stdlib_imports_cell(exported: K04ReadableSourceExport) -> str:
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
        "# Explicit pinned dependency availability/version diagnostics and actionable enforcement",
        "# (dependencies must be configured in Kaggle Notebook Settings -> Install dependencies;",
        "# no package-install or backend-substitution logic is permitted here).",
        "import importlib.metadata as _importlib_metadata",
        "import importlib.util as _importlib_util",
        "",
        "_PINNED_DEPENDENCY_SPECS = (",
        "    ('numpy', 'numpy', 'numpy', '2.5.5'),",
        "    ('pandas', 'pandas', 'pandas', '2.3.3'),",
        "    ('scipy', 'scipy', 'scipy', '1.18.1'),",
        "    ('xgboost-cpu', 'xgboost', 'xgboost', '3.5.0'),",
        ")",
        "_LOADED_MODULE_VERSIONS = {",
        "    'numpy': np.__version__,",
        "    'pandas': pd.__version__,",
        "    'scipy': scipy.__version__,",
        "    'xgboost': xgb.__version__,",
        "}",
        "_DEPENDENCY_MISMATCHES = []",
        "for _distribution_name, _module_name, _loaded_key, _pinned_version in _PINNED_DEPENDENCY_SPECS:",
        "    _module_available = _importlib_util.find_spec(_module_name) is not None",
        "    try:",
        "        _distribution_version = _importlib_metadata.version(_distribution_name)",
        "        _distribution_available = True",
        "    except _importlib_metadata.PackageNotFoundError:",
        "        _distribution_version = None",
        "        _distribution_available = False",
        "    _loaded_module_version = str(_LOADED_MODULE_VERSIONS[_loaded_key])",
        "    print(",
        "        'DEPENDENCY_DIAGNOSTIC '",
        "        + 'distribution=' + _distribution_name",
        "        + ' module=' + _module_name",
        "        + ' module_available=' + str(_module_available)",
        "        + ' distribution_available=' + str(_distribution_available)",
        "        + ' distribution_version=' + str(_distribution_version)",
        "        + ' loaded_module_version=' + _loaded_module_version",
        "        + ' pinned_version=' + _pinned_version",
        "    )",
        "    if (",
        "        not _module_available",
        "        or not _distribution_available",
        "        or str(_distribution_version) != _pinned_version",
        "        or _loaded_module_version != _pinned_version",
        "    ):",
        "        _DEPENDENCY_MISMATCHES.append(_distribution_name + ' expected ' + _pinned_version + ' distribution=' + str(_distribution_version) + ' module=' + _loaded_module_version)",
        "if _DEPENDENCY_MISMATCHES:",
        "    raise RuntimeError(",
        "        'Pinned K04 runtime dependency mismatch: ' + '; '.join(_DEPENDENCY_MISMATCHES)",
        "        + '. Configure exact packages through Kaggle Install dependencies: '",
        "        + ', '.join(_PINNED_DEPENDENCY_SPECS[i][0] + '==' + _PINNED_DEPENDENCY_SPECS[i][3] for i in range(len(_PINNED_DEPENDENCY_SPECS)))",
        "        + '. Do not install packages at runtime or substitute an incompatible backend.'",
        "    )",
        "print('Pinned K04 runtime dependencies verified: numpy==2.5.5, pandas==2.3.3, scipy==1.18.1, xgboost-cpu==3.5.0.')",
    ]
    return "\n".join(lines) + "\n"

def _build_config_cell(
    config_raw_text: str,
    config_file_sha: str,
) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Locked K04 full-data release configuration, verbatim from configs/k04_full_data_refit.json.",
        _triple_quoted_json_assignment("K04_CONFIG_RAW_TEXT", config_raw_text),
        f"_EXPECTED_K04_CONFIG_FILE_SHA256 = {config_file_sha!r}",
        "if hashlib.sha256(K04_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K04_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded locked K04 configuration checksum mismatch')",
        "K04_CONFIG = json.loads(K04_CONFIG_RAW_TEXT)",
        "K04_LOADED_CONFIG, K04_LOADED_CONFIG_SHA256 = load_k04_config(K04_CONFIG)",
        "if K04_LOADED_CONFIG != K04_CONFIG:",
        "    raise RuntimeError('K04 configuration validation mutated or rejected locked configuration')",
        "print('Locked K04 full-data release configuration verified; canonical_sha256=' + K04_LOADED_CONFIG_SHA256 + '; file_sha256=' + _EXPECTED_K04_CONFIG_FILE_SHA256)",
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
        "def resolve_k04_data_root():",
        "    override = os.environ.get('K04_DATA_ROOT')",
        "    if override:",
        "        return _validate_training_input_root(Path(override), 'K04_DATA_ROOT local override')",
        "    return _validate_training_input_root(_KAGGLE_COMPETITION_DATA_ROOT, 'Kaggle competition data root')",
        "",
        "DATA_ROOT = resolve_k04_data_root()",
        "INFERENCE_SPLIT = os.environ.get('K04_INFERENCE_SPLIT', 'test')",
        "_inference_override = os.environ.get('K04_INFERENCE_ROOT')",
        "INFERENCE_ROOT = _validate_inference_input_root(Path(_inference_override), INFERENCE_SPLIT, 'K04_INFERENCE_ROOT local override') if _inference_override else DATA_ROOT",
        f"SUBMISSION_PATH = Path(os.environ.get('K04_SUBMISSION_PATH', {K04_DEFAULT_SUBMISSION_PATH!r}))",
    ]
    return "\n".join(lines) + "\n"

def _build_execution_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "from pathlib import Path",
        "",
        "K04_RESULT = run_k04_calibration(",
        "    data_root=DATA_ROOT,",
        "    k04_config=K04_CONFIG,",
        "    inference_root=INFERENCE_ROOT,",
        "    inference_split=INFERENCE_SPLIT,",
        "    output_path=SUBMISSION_PATH,",
        "    return_artifacts=True,",
        ")",
        "_K04_SUMMARY = aggregate_k04_run_summary(K04_RESULT)",
        "print(json.dumps(_K04_SUMMARY, indent=2, sort_keys=True))",
        "if K04_RESULT.submission_path is None or not Path(K04_RESULT.submission_path).is_file():",
        "    raise RuntimeError('Submission file was not written')",
        "print('READY_FOR_MANUAL_SUBMISSION: ' + str(Path(K04_RESULT.submission_path)))",
    ]
    return "\n".join(lines) + "\n"

def _build_owner_notes_markdown() -> str:
    dependencies = ", ".join(f"`{spec}`" for spec in KAGGLE_INSTALL_DEPENDENCIES)
    return "\n".join(
        [
            "## Owner execution notes",
            "",
            f"1. Configure exactly {dependencies} in Kaggle Notebook Settings -> **Install dependencies**. No custom dependencies, wheelhouses or runtime installation commands are used.",
            f"2. Attach the competition data at `{KAGGLE_COMPETITION_DATA_ROOT}` (structure identical to local `data/`) and select a CPU runtime with internet disabled. Local verification may set `K04_DATA_ROOT` and optional `K04_INFERENCE_ROOT`/`K04_INFERENCE_SPLIT`/`K04_SUBMISSION_PATH`.",
            "3. Run all cells from top to bottom. Section 1 prints pinned dependency diagnostics and fails loudly with actionable instructions if a pinned version mismatches; do not install packages at runtime or substitute another backend.",
            "4. Confirm the aggregate-only final summary reports candidate/ensemble `ENS_K02_XGBCOX_RANK`, training population **1,146 patients / 606 events / 540 censored** uniformly `STUDYTYPE=2` with locked membership fingerprint, verified training-file integrity hashes, components A/B 30 raw features and component C 146 raw features, equal 1/3 weights, complete-training-reference ECDF midrank normalization, completed/converged component fits, finite normalized ensemble predictions in [0,1], and that `/kaggle/working/submission.csv` passes strict validation and dynamic `sample_submission.csv` alignment when present.",
            "5. The 172 previously held-out confirmation patients are training members in K04; the historical confirmation C-index is not independent evidence for this refitted model and no in-sample concordance is used as generalization evidence. Submission is manual only; do not modify locked architecture, features, preprocessing, hyperparameters, normalization or weights based on leaderboard feedback.",
            "6. If any dependency, training-integrity, model or submission validation check fails, stop and report the error to the Architect; do not bypass the check or manually edit predictions.",
        ]
    )

def build_k04_notebook(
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
    config, config_sha_canonical = load_k04_config(config_file)
    config_raw_text = config_file.read_bytes().decode("utf-8")
    config_file_sha = sha256_file(config_file)
    if _expected_k04_scientific_hash(config) != config["accepted_k03_reference"]["scientific_definition_sha256"]:
        raise RuntimeError("K04 configuration scientific definition hash mismatch")

    exported = export_k04_readable_source(root)
    section_titles = {section: title for section, _key, title in K04_NOTEBOOK_SECTIONS}
    section_keys = {section: key for section, key, _title in K04_NOTEBOOK_SECTIONS}

    composer = _NotebookComposer()
    composer.add_markdown("k04-title", _build_title_markdown())

    for section, _key, title in K04_NOTEBOOK_SECTIONS:
        composer.add_markdown(
            f"k04-s{section:02d}-heading",
            _build_section_markdown(section, title),
            section=section,
        )
        if section == 1:
            composer.add_code(
                "k04-s01-imports",
                _build_stdlib_imports_cell(exported),
                section=section,
                role="stdlib_and_third_party_imports",
                description="Standard-library and required third-party direct imports.",
            )
            composer.add_code(
                "k04-s01-dependency-diagnostics",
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
                "k04-s01-locked-config",
                _build_config_cell(config_raw_text, config_file_sha),
                section=section,
                role="locked_configuration",
                description="Embedded readable locked K04 full-data configuration with SHA-256 verification.",
            )
        elif section == 2:
            composer.add_code(
                "k04-s02-environment",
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
                    "k04-s09-execute",
                    _build_execution_cell(),
                    section=section,
                    role="pipeline_execution_and_aggregate_summary",
                    description="Run the end-to-end K04 pipeline and print only the aggregate execution summary.",
                )
    composer.add_markdown("k04-owner-notes", _build_owner_notes_markdown())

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
            "k04": {
                "schema_version": K04_CONFIG_SCHEMA,
                "pipeline_version": K04_PIPELINE_VERSION,
                "generator_version": K04_NOTEBOOK_GENERATOR_VERSION,
                "source_exporter_version": K04_SOURCE_EXPORTER_VERSION,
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
    if len(notebook_bytes) > K04_MAX_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"K04 notebook serialized UTF-8 size {len(notebook_bytes)} exceeds limit {K04_MAX_NOTEBOOK_SIZE_BYTES}"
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
    for section, key, title in K04_NOTEBOOK_SECTIONS:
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
        "schema_version": K04_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_repository_commit": K04_STARTING_COMMIT,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "generator_version": K04_NOTEBOOK_GENERATOR_VERSION,
        "source_exporter_version": K04_SOURCE_EXPORTER_VERSION,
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
        "accepted_k03_reference": dict(config["accepted_k03_reference"]),
        "training_population_contract": dict(config["training_population"]),
        "notebook_size_limit_bytes": K04_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": len(notebook_bytes) <= K04_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "starting_repository_commit": K04_STARTING_COMMIT,
            "scientific_starting_checkpoint": config["starting_checkpoint"],
            "source_root": "src",
            "exporter_version": K04_SOURCE_EXPORTER_VERSION,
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
            "starting_repository_commit": K04_STARTING_COMMIT,
            "locked_model_configuration_reference": "configs/k04_full_data_refit.json",
            "accepted_k03_config_sha256": config["accepted_k03_reference"]["k03_config_sha256"],
            "scientific_definition_sha256": config["accepted_k03_reference"]["scientific_definition_sha256"],
            "training_population_is_complete_1146_labeled_registry": True,
            "historical_confirmation_not_independent_for_k04": True,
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
            "local_data_root_override_env": "K04_DATA_ROOT",
            "local_inference_root_override_env": "K04_INFERENCE_ROOT",
            "local_inference_split_override_env": "K04_INFERENCE_SPLIT",
            "local_submission_path_override_env": "K04_SUBMISSION_PATH",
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
            "required_import_modules": list(K04_REQUIRED_RUNTIME_MODULES),
            "pinned_runtime_packages": list(KAGGLE_INSTALL_DEPENDENCIES),
            "pinned_versions_reference": {
                "numpy": "2.5.5",
                "pandas": "2.3.3",
                "scipy": "1.18.1",
                "xgboost-cpu": "3.5.0",
            },
            "kaggle_install_dependencies_documentation": "Configure in Kaggle Notebook Settings -> Install dependencies: "
            + ", ".join(KAGGLE_INSTALL_DEPENDENCIES),
            "configured_via_kaggle_install_dependencies": True,
            "intentionally_absent": [
                "lifelines",
                "autograd-gamma",
                "scikit-learn",
                "scikit-survival",
                "torch",
                "tensorflow",
            ],
            "xgboost_cpu_backend": True,
            "gpu_required": False,
            "kaggle_environment_verified": False,
            "local_environment_verified": "python3.13.7 with numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost-cpu 3.5.0; parity tested",
            "runtime_dependency_diagnostics_section_present": True,
            "dependency_installation_instructions_use_kaggle_install_dependencies": True,
            "dependency_availability_and_version_diagnostics_present": True,
            "dependency_version_diagnostics_informational_only": False,
            "dependency_version_mismatch_enforcement_present": True,
            "fail_on_pinned_dependency_version_mismatch": True,
            "dependency_mismatch_failure_is_actionable": True,
            "runtime_dependency_installation_commands_present": False,
            "custom_dependency_bundles_supported": False,
            "runtime_install_attempted": False,
            "internet_access_required": False,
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


def execute_k04_notebook(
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
        raise RuntimeError("K04 notebook is expected to be code-only with no stored outputs")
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
                code = compile(source, f"<k04-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
        result = namespace.get("K04_RESULT")
        if result is None:
            raise RuntimeError("Notebook execution did not produce K04_RESULT")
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
