"""Deterministic human-readable K01 Kaggle notebook generation and local execution.

The generated notebook consists of ordinary, plain-Python notebook cells organized
into ten documented sections. Predictive source definitions are exported verbatim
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

from novartis_pfs.deployment.k01_pipeline import (
    K01_CONFIG_SCHEMA,
    K01_PIPELINE_VERSION,
    load_k01_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.deployment.k01_source_export import (
    K01_NOTEBOOK_SECTIONS,
    K01ReadableSourceExport,
    export_k01_readable_source,
)

K01_NOTEBOOK_SCHEMA = "k01-notebook-provenance-v2"
K01_NOTEBOOK_GENERATOR_VERSION = "k01-notebook-generator-v3"
K01_SOURCE_EXPORTER_VERSION = "k01-readable-source-exporter-v1"
K01_2_STARTING_COMMIT = "d1ccfa8f7909054848943346e1c97e21b9986816"
REPORT_DATE = "2026-12-22"
KAGGLE_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = (
    "numpy==2.5.5",
    "pandas==2.3.3",
    "scipy==1.18.1",
    "lifelines==0.30.3",
)
K01_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "lifelines")

_SECTION_DESCRIPTIONS: dict[int, str] = {
    1: (
        "Import the standard-library utilities, define the locked configuration "
        "helpers, and verify the embedded locked K01 and M3 configuration JSON "
        "against their SHA-256 hashes. All code in this notebook is plain readable "
        "Python."
    ),
    2: (
        "Check availability and print versions for `numpy`, `pandas`, `scipy` and "
        "`lifelines`, then import the third-party modules used by the authoritative "
        "definitions. Install dependencies are configured in Kaggle Notebook "
        "Settings; nothing is installed at runtime."
    ),
    3: (
        "Resolve the competition data root (or explicit local path overrides), load "
        "CSV tables as exact UTF-8 strings, and validate and align the dynamic "
        "cohort without assuming a fixed patient count or identifier list."
    ),
    4: (
        "Construct the locked `clinical_baseline + ecog` raw feature frame "
        "(30 features) and its inspectable metadata using authoritative feature "
        "definitions. No acquisition-proxy or extra research blocks are added."
    ),
    5: (
        "Reconstruct the frozen 974-patient development partition and the untouched "
        "172-patient confirmation partition from `train.csv` and the locked M3 "
        "validation configuration, verifying membership and split fingerprints."
    ),
    6: (
        "Define fold-local preprocessing for the `clinical_value_focused` policy and "
        "isolation guards. Imputation, encoding, filtering and scaling parameters are "
        "fit only on training rows."
    ),
    7: (
        "Fit the locked B_ECOG Ridge Cox model (`penalizer=0.1`, `l1_ratio=0.0`) on "
        "the frozen development partition using `lifelines`, checking convergence "
        "and fitted coefficient validity."
    ),
    8: (
        "Predict Cox partial-hazard risk for the dynamic inference cohort, preserving "
        "input row order, exact identifier strings, and the higher-means-higher-risk "
        "prediction direction."
    ),
    9: (
        "Validate the strict submission contract (exact header, 16-character "
        "identifiers, finite numeric non-Boolean predictions), write UTF-8 CSV, and "
        "validate dynamic `sample_submission.csv` alignment when present."
    ),
    10: (
        "Execute the end-to-end K01 pipeline, print only the aggregate execution "
        "summary, and confirm that `/kaggle/working/submission.csv` is ready for "
        "manual submission."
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
        for section, _key, title in K01_NOTEBOOK_SECTIONS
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
        "all_ten_section_headings_present": all(section_headings_present.values()),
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
            "Generated K01 notebook failed readable-source validation: "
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
        cell_id = f"k01-s{section:02d}-src-{chunk_number:02d}"
        parts = ["from __future__ import annotations"]
        if chunk_number == 1:
            parts.append(
                f"# K01 section {section}: authoritative definitions reused verbatim "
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
                f"repository for K01 section {section}."
            ),
        )
        composer.section_code.setdefault(section, []).append((cell_index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (cell_index, cell_id)


def _build_title_markdown() -> str:
    dependencies = ", ".join(f"`{spec}`" for spec in KAGGLE_INSTALL_DEPENDENCIES)
    return "\n".join(
        [
            "# K01.2 — Human-Readable Kaggle Calibration Submission (B_ECOG Ridge Cox)",
            "",
            "**Status:** deterministic plain-Python calibration notebook generated from the accepted local repository.",
            "**Candidate:** `B_ECOG` — regularized Ridge Cox on `clinical_baseline + ecog` (30 raw / 39 encoded features, `clinical_value_focused` policy).",
            "**Production fit:** frozen 974-patient development partition only; `penalizer=0.1`, `l1_ratio=0.0`; the confirmation partition is untouched.",
            "**Prediction semantics:** Cox partial hazard `exp(linear predictor)`; higher prediction means greater progression risk / shorter expected progression-free survival.",
            "**Output:** `/kaggle/working/submission.csv` with exactly `USUBJID,prediction`, one finite numeric row per dynamic `test.csv` patient.",
            "",
            "This notebook contains ordinary, inspectable Python source cells organized into ten sections. It contains no raw competition records, patient identifiers, OOF predictions or precomputed test predictions, and uses no compressed/encoded source payloads or runtime module reconstruction.",
            "",
            f"**Kaggle environment (K01.1 contract):** internet access is prohibited; competition data root is `{KAGGLE_COMPETITION_DATA_ROOT}` (directory structure identical to local `data/`). Local runs may set `K01_DATA_ROOT` (and optional `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH`).",
            "",
            f"**Required dependencies — configure in Kaggle Notebook Settings -> Install dependencies:** {dependencies} (standard library otherwise; XGBoost/GPU are not required). The notebook contains no runtime dependency-installation commands or custom dependency bundles.",
            "",
            "Owner: run all cells in order, verify the dependency diagnostics and final printed aggregate summary/submission contract, then submit manually.",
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


def _build_stdlib_imports_cell(exported: K01ReadableSourceExport) -> str:
    import_lines = set(exported.stdlib_imports)
    import_lines.update({"import importlib", "import os", "import sys"})
    module_lines = sorted(line for line in import_lines if line.startswith("import "))
    from_lines = sorted(line for line in import_lines if line.startswith("from "))
    body = "\n".join([*module_lines, *from_lines])
    return (
        "from __future__ import annotations\n\n"
        "# Standard-library imports required by exported definitions and notebook diagnostics.\n"
        f"{body}\n"
    )


def _build_config_cell(
    config_raw_text: str,
    config_file_sha: str,
    m3_config_raw_text: str,
    m3_cfg_sha: str,
) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Locked K01 calibration configuration, verbatim from configs/k01_calibration.json.",
        _triple_quoted_json_assignment("K01_CONFIG_RAW_TEXT", config_raw_text),
        f"_EXPECTED_K01_CONFIG_FILE_SHA256 = {config_file_sha!r}",
        "if hashlib.sha256(K01_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K01_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded locked K01 configuration checksum mismatch')",
        "",
        "# Frozen M3 validation configuration, verbatim from configs/m3_validation.json.",
        _triple_quoted_json_assignment("M3_VALIDATION_CONFIG_RAW_TEXT", m3_config_raw_text),
        f"_EXPECTED_M3_CONFIG_FILE_SHA256 = {m3_cfg_sha!r}",
        "if hashlib.sha256(M3_VALIDATION_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_M3_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded M3 validation configuration checksum mismatch')",
        "",
        "K01_CONFIG = json.loads(K01_CONFIG_RAW_TEXT)",
        "load_k01_config(K01_CONFIG)",
        "parse_validation_config_text(",
        "    M3_VALIDATION_CONFIG_RAW_TEXT,",
        "    expected_sha256=_EXPECTED_M3_CONFIG_FILE_SHA256,",
        ")",
        "print('Locked K01 and M3 validation configurations verified.')",
    ]
    return "\n".join(lines) + "\n"


def _build_diagnostics_cell(exported: K01ReadableSourceExport) -> str:
    ref_versions = {
        spec.split("==")[0]: spec.split("==")[1]
        for spec in KAGGLE_INSTALL_DEPENDENCIES
    }
    lines = [
        "from __future__ import annotations",
        "",
        "import importlib",
        "import json",
        "import sys",
        "",
        f"_REQUIRED_RUNTIME_MODULES = {list(K01_REQUIRED_RUNTIME_MODULES)!r}",
        f"_KAGGLE_INSTALL_DEPENDENCIES = {list(KAGGLE_INSTALL_DEPENDENCIES)!r}",
        f"_REFERENCE_VERSIONS = {ref_versions!r}",
        "_MISSING_RUNTIME_DEPENDENCIES = []",
        "_DEPENDENCY_VERSIONS = {}",
        "for _module_name in _REQUIRED_RUNTIME_MODULES:",
        "    try:",
        "        _module = importlib.import_module(_module_name)",
        "        _version = getattr(_module, '__version__', None)",
        "        _DEPENDENCY_VERSIONS[_module_name] = str(_version) if _version is not None else 'unknown'",
        "    except Exception as _exc:",
        "        _MISSING_RUNTIME_DEPENDENCIES.append((_module_name, type(_exc).__name__, str(_exc)))",
        "if _MISSING_RUNTIME_DEPENDENCIES:",
        "    raise RuntimeError(",
        "        'Missing required runtime dependencies: '",
        "        + ', '.join(name + ' (' + error_type + ': ' + message[:120] + ')' for name, error_type, message in _MISSING_RUNTIME_DEPENDENCIES)",
        "        + '. Configure them in Kaggle Notebook Settings -> Install dependencies: '",
        "        + ', '.join(_KAGGLE_INSTALL_DEPENDENCIES)",
        "        + '. No runtime dependency-installation commands or custom dependency bundles are used.'",
        "    )",
        "print(",
        "    'Dependency diagnostics (python/numpy/pandas/scipy/lifelines): '",
        "    + json.dumps({'python': sys.version.split()[0], **_DEPENDENCY_VERSIONS}, sort_keys=True)",
        ")",
        "if _REFERENCE_VERSIONS != _DEPENDENCY_VERSIONS:",
        "    print(",
        "        'WARNING: installed dependency versions differ from the local-parity reference '",
        "        + json.dumps(_REFERENCE_VERSIONS, sort_keys=True)",
        "    )",
        "",
        "# Third-party packages required by the exported authoritative definitions.",
        *exported.external_imports,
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
        "_REQUIRED_SUPPLEMENTARY_TABLES = ('ECG', 'ECOG', 'VS', 'QS1', 'QS2', 'PriorMED', 'PriorRAD', 'PriorSUR')",
        "",
        "def _validate_competition_input_root(root, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    for required_file in ('train.csv', 'test.csv'):",
        "        if not (root / required_file).is_file():",
        "            raise RuntimeError(label + ' missing required file: ' + required_file)",
        "    for split in ('train', 'test'):",
        "        split_dir = root / split",
        "        if not split_dir.is_dir():",
        "            raise RuntimeError(label + ' missing required directory: ' + split)",
        "        missing_tables = [table for table in _REQUIRED_SUPPLEMENTARY_TABLES if not (split_dir / (table + '.csv')).is_file()]",
        "        if missing_tables:",
        "            raise RuntimeError(label + ' missing supplementary tables: ' + ','.join(missing_tables))",
        "    return root.resolve()",
        "",
        "def _validate_inference_input_root(root, split, label):",
        "    root = Path(root)",
        "    split_dir = root / split",
        "    if not (root / (split + '.csv')).is_file() or not split_dir.is_dir():",
        "        raise RuntimeError(label + ' missing ' + split + '.csv or ' + split + '/ directory')",
        "    missing_tables = [table for table in _REQUIRED_SUPPLEMENTARY_TABLES if not (split_dir / (table + '.csv')).is_file()]",
        "    if missing_tables:",
        "        raise RuntimeError(label + ' missing supplementary tables: ' + ','.join(missing_tables))",
        "    return root.resolve()",
        "",
        "def resolve_k01_data_root():",
        "    override = os.environ.get('K01_DATA_ROOT')",
        "    if override:",
        "        return _validate_competition_input_root(Path(override), 'K01_DATA_ROOT local override')",
        "    return _validate_competition_input_root(_KAGGLE_COMPETITION_DATA_ROOT, 'Kaggle competition data root')",
        "",
        "DATA_ROOT = resolve_k01_data_root()",
        "INFERENCE_SPLIT = os.environ.get('K01_INFERENCE_SPLIT', 'test')",
        "_inference_override = os.environ.get('K01_INFERENCE_ROOT')",
        "INFERENCE_ROOT = _validate_inference_input_root(Path(_inference_override), INFERENCE_SPLIT, 'K01_INFERENCE_ROOT local override') if _inference_override else DATA_ROOT",
        "SUBMISSION_PATH = Path(os.environ.get('K01_SUBMISSION_PATH', '/kaggle/working/submission.csv'))",
    ]
    return "\n".join(lines) + "\n"


def _build_execution_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "from pathlib import Path",
        "",
        "K01_RESULT = run_k01_calibration(",
        "    data_root=DATA_ROOT,",
        "    k01_config=K01_CONFIG,",
        "    validation_config_raw_text=M3_VALIDATION_CONFIG_RAW_TEXT,",
        "    inference_root=INFERENCE_ROOT,",
        "    inference_split=INFERENCE_SPLIT,",
        "    output_path=SUBMISSION_PATH,",
        "    return_artifacts=True,",
        ")",
        "_K01_SUMMARY = aggregate_run_summary(K01_RESULT)",
        "print(json.dumps(_K01_SUMMARY, indent=2, sort_keys=True))",
        "if K01_RESULT.submission_path is None or not Path(K01_RESULT.submission_path).is_file():",
        "    raise RuntimeError('Submission file was not written')",
        "print('READY_FOR_MANUAL_SUBMISSION: ' + str(Path(K01_RESULT.submission_path)))",
    ]
    return "\n".join(lines) + "\n"


def _build_owner_notes_markdown() -> str:
    dependencies = ", ".join(f"`{spec}`" for spec in KAGGLE_INSTALL_DEPENDENCIES)
    return "\n".join(
        [
            "## Owner execution notes",
            "",
            f"1. Configure `{KAGGLE_INSTALL_DEPENDENCIES[0]}`, `{KAGGLE_INSTALL_DEPENDENCIES[1]}`, `{KAGGLE_INSTALL_DEPENDENCIES[2]}` and `{KAGGLE_INSTALL_DEPENDENCIES[3]}` in Kaggle Notebook Settings -> **Install dependencies**. No custom dependencies are needed.",
            f"2. Attach the competition data at `{KAGGLE_COMPETITION_DATA_ROOT}` (structure identical to local `data/`) and select a CPU runtime with internet disabled. Local verification may set `K01_DATA_ROOT` and optional `K01_INFERENCE_ROOT`.",
            "3. Run all cells from top to bottom. Confirm that cell 2 prints dependency diagnostics, the final cell prints an aggregate-only summary with candidate `B_ECOG`, 974 development patients, 30 raw / 39 encoded features, convergence `converged`, and that `/kaggle/working/submission.csv` passes validation.",
            "4. Do not modify the locked model configuration, feature blocks or preprocessing policy based on public leaderboard feedback.",
            "5. The notebook contains no runtime dependency-installation commands or custom dependency bundles. If a dependency, convergence or submission validation check fails, stop and report the error; do not install packages at runtime or substitute another model.",
        ]
    )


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
    config_raw_text = config_file.read_bytes().decode("utf-8")
    config_file_sha = sha256_file(config_file)
    m3_cfg_path = root / str(config["validation"]["m3_config_path"])
    m3_cfg_raw_text = m3_cfg_path.read_bytes().decode("utf-8")
    m3_cfg_sha = sha256_file(m3_cfg_path)
    if m3_cfg_sha != str(config["validation"]["m3_config_sha256"]):
        raise RuntimeError("M3 validation config hash differs from locked K01 config")

    exported = export_k01_readable_source(root)
    section_titles = {section: title for section, _key, title in K01_NOTEBOOK_SECTIONS}
    section_keys = {section: key for section, key, _title in K01_NOTEBOOK_SECTIONS}

    composer = _NotebookComposer()
    composer.add_markdown("k01-title", _build_title_markdown())

    for section, _key, title in K01_NOTEBOOK_SECTIONS:
        composer.add_markdown(
            f"k01-s{section:02d}-heading",
            _build_section_markdown(section, title),
            section=section,
        )
        if section == 1:
            composer.add_code(
                "k01-s01-imports",
                _build_stdlib_imports_cell(exported),
                section=section,
                role="stdlib_imports",
                description="Standard-library imports required by exported source definitions and diagnostics.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k01-s01-locked-config",
                _build_config_cell(config_raw_text, config_file_sha, m3_cfg_raw_text, m3_cfg_sha),
                section=section,
                role="locked_configuration",
                description="Embedded readable locked K01 and M3 validation JSON with SHA-256 verification.",
            )
        elif section == 2:
            composer.add_code(
                "k01-s02-diagnostics",
                _build_diagnostics_cell(exported),
                section=section,
                role="runtime_dependency_diagnostics",
                description="Runtime dependency availability/version diagnostics and third-party imports.",
            )
        elif section == 3:
            composer.add_code(
                "k01-s03-environment",
                _build_environment_cell(),
                section=section,
                role="environment_and_input_root_adapter",
                description="Dynamic Kaggle competition data root resolution with configurable local path overrides.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        else:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            if section == 10:
                composer.add_code(
                    "k01-s10-execute",
                    _build_execution_cell(),
                    section=section,
                    role="pipeline_execution_and_aggregate_summary",
                    description="Run the end-to-end K01 pipeline and print only the aggregate execution summary.",
                )
    composer.add_markdown("k01-owner-notes", _build_owner_notes_markdown())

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
            "k01": {
                "schema_version": K01_CONFIG_SCHEMA,
                "pipeline_version": K01_PIPELINE_VERSION,
                "generator_version": K01_NOTEBOOK_GENERATOR_VERSION,
                "source_exporter_version": K01_SOURCE_EXPORTER_VERSION,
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
    for section, key, title in K01_NOTEBOOK_SECTIONS:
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
        "schema_version": K01_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_repository_commit": K01_2_STARTING_COMMIT,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "generator_version": K01_NOTEBOOK_GENERATOR_VERSION,
        "source_exporter_version": K01_SOURCE_EXPORTER_VERSION,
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
        "m3_validation_config_path": m3_cfg_path.relative_to(root).as_posix()
        if m3_cfg_path.is_relative_to(root)
        else m3_cfg_path.as_posix(),
        "m3_validation_config_sha256": m3_cfg_sha,
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "starting_repository_commit": K01_2_STARTING_COMMIT,
            "scientific_starting_checkpoint": config["starting_checkpoint"],
            "source_root": "src",
            "exporter_version": K01_SOURCE_EXPORTER_VERSION,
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
            "starting_repository_commit": K01_2_STARTING_COMMIT,
            "locked_model_configuration_reference": "configs/k01_calibration.json",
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
            "local_data_root_override_env": "K01_DATA_ROOT",
            "local_inference_root_override_env": "K01_INFERENCE_ROOT",
            "local_inference_split_override_env": "K01_INFERENCE_SPLIT",
            "local_submission_path_override_env": "K01_SUBMISSION_PATH",
            "test_patient_count_hardcoded": False,
            "patient_identities_hardcoded": False,
            "hidden_test_cohort_size_assumed": False,
            "supplementary_tables_read_dynamically": True,
            "empty_or_sparse_tables_supported": True,
            "exact_id_string_preservation": True,
            "output_path": "/kaggle/working/submission.csv",
            "internet_access_prohibited": True,
        },
        "runtime_dependency_manifest": {
            "required_packages": list(K01_REQUIRED_RUNTIME_MODULES),
            "pinned_versions_reference": {
                spec.split("==")[0]: spec.split("==")[1]
                for spec in KAGGLE_INSTALL_DEPENDENCIES
            },
            "kaggle_install_dependencies_documentation": "Configure in Kaggle Notebook Settings -> Install dependencies: "
            + ", ".join(KAGGLE_INSTALL_DEPENDENCIES),
            "configured_via_kaggle_install_dependencies": True,
            "intentionally_absent": [
                "xgboost",
                "xgboost-cpu",
                "torch",
                "tensorflow",
                "sklearn",
            ],
            "kaggle_environment_verified": False,
            "local_environment_verified": "python3.13.7 with pinned local requirements; parity tested",
            "availability_and_version_diagnostics": True,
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
