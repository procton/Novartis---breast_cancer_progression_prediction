"""Deterministic human-readable K05 experimental calibration Kaggle notebook generation.

The generated notebook consists of ordinary, plain-Python notebook cells organized
into fifteen documented sections. Predictive source definitions are exported verbatim
from the authoritative local repository with explicit provenance and dependency
resolution. No compressed payloads, encoded modules or runtime module reconstruction
are used. The notebook performs actual dynamic loading, preprocessing fitting,
component training on all 1,146 labeled registry patients, reference construction,
N07 inference and submission validation during execution.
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
import time
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.deployment.k05_pipeline import (
    K05_CANDIDATE_ID,
    K05_CONFIG_SCHEMA,
    K05_CONFIG_VERSION,
    K05_DEFAULT_COMPETITION_DATA_ROOT,
    K05_DEFAULT_SUBMISSION_PATH,
    K05_ENSEMBLE_ID,
    K05_KAGGLE_INSTALL_DEPENDENCIES,
    K05_MAX_NOTEBOOK_SIZE_BYTES,
    K05_MILESTONE,
    K05_NOTEBOOK_PATH,
    K05_PIPELINE_VERSION,
    K05_PREFERRED_NOTEBOOK_SIZE_BYTES,
    K05_REQUIRED_NATIVE_IMPORT_CHECKS,
    K05_REQUIRED_RUNTIME_MODULES,
    K05_RUNTIME_FAILURE_ACTION,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    K05_STARTING_CHECKPOINT,
    K05_SUBMISSION_COLUMNS,
    load_k05_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.deployment.k05_source_export import (
    K05_NOTEBOOK_SECTIONS,
    K05_SECTION_ROOTS,
    export_k05_readable_source,
)

K05_NOTEBOOK_SCHEMA = "k05-notebook-provenance-v1"
K05_NOTEBOOK_GENERATOR_VERSION = "k05-notebook-generator-v1"
K05_SOURCE_EXPORTER_VERSION = "k05-readable-source-exporter-v1"
K05_STARTING_COMMIT = K05_STARTING_CHECKPOINT
REPORT_DATE = "2026-12-28"
KAGGLE_COMPETITION_DATA_ROOT = K05_DEFAULT_COMPETITION_DATA_ROOT

_SECTION_DESCRIPTIONS: dict[int, str] = {
    1: (
        "Define the experimental calibration objective and exact candidate "
        "`K05_ENHANCED_THREE_FAMILY_V4_N07` from accepted M23 V4_N07: A0 XGBoost "
        "`survival:aft`, B2 documented toxicity-burden XGBoost `survival:cox`, and C7 "
        "projected-geometry full-pair linear ranking; N07 final risk = "
        "`(ECDF_A(a_raw) + ECDF_B(b_raw) + c7_raw) / 3` with raw C7 and no clipping. "
        "The notebook requires only NumPy, pandas, SciPy and XGBoost; no optional "
        "research dependencies are imported and no runtime package installation is used."
    ),
    2: (
        "Inspect the actual native runtime (Python version, installed distribution "
        "metadata, imported module versions and module paths), define strict required "
        "native API checks and CPU `survival:aft`/`survival:cox` probes, and prepare "
        "automatic registry-profile identification. Unknown or mismatched profiles fail "
        "actionably before training; Kaggle Install dependencies must remain empty."
    ),
    3: (
        "Embed the locked K05 configuration JSON verbatim, verify its file SHA-256, "
        "validate the canonical configuration and scientific-definition SHA-256, and "
        "verify the active native runtime against the embedded versioned registry before "
        "any training. Print `K05_NATIVE_RUNTIME_PASS` only after verification succeeds."
    ),
    4: (
        "Resolve the dynamic competition data root and local overrides "
        "(`K05_DATA_ROOT`, `K05_INFERENCE_ROOT`, `K05_INFERENCE_SPLIT`, "
        "`K05_SUBMISSION_PATH`), define dynamic inference/raw loaders with exact string "
        "identifiers and missing-table tolerance, and keep all training/inference paths "
        "dynamic with no hardcoded cohort size."
    ),
    5: (
        "Define and apply Day-99 temporal validation before feature construction: Day 99 "
        "accepted, Day 100+ or blank required longitudinal timestamps rejected, explicit "
        "future PriorMED/PriorRAD/PriorSUR starts rejected before aggregation, "
        "STAGEINITDAY >99 rejected, historical negative values and unknown prior timing "
        "retained. Define the complete 1,146-patient training population contract "
        "(STUDYTYPE=2, PROGRESSDAY >99, 606 events / 540 censored, membership SHA-256)."
    ),
    6: (
        "Define the locked compact clinical and ECOG feature space "
        "(`clinical_baseline + ecog`, 30 raw features) and accepted M5 feature factory "
        "plus rare categorical field and standardization definitions for component C7. "
        "No feature search, extra blocks, masked-code identity mapping or acquisition "
        "proxies are introduced."
    ),
    7: (
        "Define the documented toxicity-burden component B2 feature space using the exact "
        "accepted M22 B02_BURDEN factory: 8 features from CTCCOUNT/SAECOUNT documented "
        "observation-window CTCAE Grade >=3 aggregate burden (`total`, `log1p`, "
        "`positive`, `ge2`), no new thresholds, no AEACNRIB, no masked toxicity category "
        "identities and no M12C coded-toxicity expansion."
    ),
    8: (
        "Define the transfer feature preprocessor (`F_SHARED_TRANSFER_V2`, 146 raw "
        "features) and training-only preprocessing support helpers. All imputation, "
        "encoding, support filtering and scaling parameters are fitted exclusively on "
        "the authorized training population."
    ),
    9: (
        "Define the locked A0 XGBoost `survival:aft` component (clinical_baseline + ECOG, "
        "accepted K03/K04.1a parameters, offset 99, risk = -predicted survival time) and "
        "its training-reference step-ECDF midrank normalizer, together with shared "
        "component artifact dataclasses."
    ),
    10: (
        "Define the locked B2 XGBoost `survival:cox` component on compact features plus "
        "8 documented toxicity-burden features using accepted K03/M22 Cox parameters "
        "and native hazard-ratio risk direction."
    ),
    11: (
        "Define the locked C7 projected-geometry full-pair Ridge linear ranker: "
        "training-only rare categorical encoding and scaling, pseudoinverse projection "
        "`B = pinv(X) Z`, projected design `[X, X B]`, uniform comparable-pair softplus "
        "objective with `l2=1.0`, SciPy L-BFGS-B solver and raw risk output."
    ),
    12: (
        "Fit the complete locked K05 architecture on all 1,146 labeled registry "
        "patients using the verified native CPU runtime: training-only preprocessing, "
        "A0, B2, C7 projection/ranker and A/B training-reference ECDF arrays. No outer-"
        "fold averaging, tuning, weight search, confirmation rescoring or in-sample "
        "concordance claim. Print `K05_TRAINING_COMPLETE` with aggregate training evidence."
    ),
    13: (
        "Dynamically load the inference cohort, validate the Day-99/temporal contract, "
        "extract features, predict all three components from the single fitted training "
        "state, apply A/B step-ECDF normalization with raw C7 and compute exact N07 "
        "`(u_A + u_B + c7_raw) / 3` predictions in original input order. Print "
        "`K05_INFERENCE_COMPLETE` and aggregate prediction diagnostics only."
    ),
    14: (
        "Write `/kaggle/working/submission.csv` (or the configured local output path) "
        "with exact `USUBJID,prediction`, validate UTF-8, dynamic IDs, finite numeric "
        "non-Boolean/non-complex risk scores, and validate `sample_submission.csv` "
        "alignment when present. Negative and greater-than-one finite scores are retained "
        "exactly; no clipping or rescaling. Print `K05_SUBMISSION_VALIDATION_PASS`."
    ),
    15: (
        "Assemble and print the aggregate-only execution summary: candidate/config/"
        "scientific hashes, runtime profile, training counts, feature counts, solver "
        "convergence and iterations, projection ranks, reference sizes, prediction "
        "diagnostics, submission validation status and total wall time. No patient "
        "identifiers or individual predictions are printed."
    ),
}

_FORBIDDEN_IMPORTS = frozenset({"base64", "zlib", "subprocess", "zipimport", "novartis_pfs"})
_FORBIDDEN_RUNTIME_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("base64_encoded_source", r"\bbase64\b"),
    ("compressed_source_payload", r"\bzlib\b"),
    ("runtime_subprocess", r"\bsubprocess\b"),
    ("runtime_zip_reconstruction", r"\b(?:zipfile|zipimport|spec_from_file_location|exec_module)\b"),
    ("runtime_dynamic_exec", r"(?<![A-Za-z0-9_])(?:exec|eval)\s*\("),
    ("legacy_embedded_module_payload", r"_MODULE_B64|_BUNDLE_DIR|_MODULE_PATH"),
    ("wheelhouse_or_runtime_pip", r"wheelhouse|find-links|pip\s+install|python\s+-m\s+pip"),
    ("encoded_payload_literal", r"[A-Za-z0-9+/]{500,}={0,2}"),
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
        raise RuntimeError(f"Cannot safely embed {name} as a readable triple-quoted string")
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
    section_headings_present = {
        str(section): f"## {section}. {title}" in markdown_text
        for section, _key, title in K05_NOTEBOOK_SECTIONS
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
            "Generated K05 notebook failed readable-source validation: "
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
        comment += f" | identical or value-equivalent definition deduplicated from {extras}"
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
        cell_id = f"k05-s{section:02d}-src-{chunk_number:02d}"
        parts = ["from __future__ import annotations"]
        if chunk_number == 1:
            parts.append(
                f"# K05 section {section}: authoritative definitions reused verbatim from the local repository."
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
                f"repository for K05 section {section}."
            ),
        )
        composer.section_code.setdefault(section, []).append((cell_index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (cell_index, cell_id)


def _build_title_markdown() -> str:
    return "\n".join(
        [
            "# K05 Experimental Calibration — Enhanced Three-Family Survival Ensemble (M23 V4_N07)",
            "",
            "**Status:** deterministic plain-Python K05 experimental calibration Kaggle notebook generated from the accepted local repository (starting checkpoint `"
            + K05_STARTING_CHECKPOINT
            + "`). **This is an experimental calibration candidate only; no automatic promotion, Kaggle execution or Kaggle submission is performed by the Code Executor.**",
            "**Candidate:** `K05_ENHANCED_THREE_FAMILY_V4_N07` — exact accepted architectural definition of M23 `V4_N07` with equal one-third N07 aggregation.",
            "- **A0:** accepted XGBoost `survival:aft` on compact `clinical_baseline + ecog` (30 raw features); training-reference step-ECDF midrank normalization.",
            "- **B2:** accepted M22 `B02_BURDEN` XGBoost `survival:cox` on the compact base plus 8 documented toxicity-burden features; training-reference step-ECDF midrank normalization.",
            "- **C7:** accepted M21.1 `R07` projected-geometry full-pair Ridge linear survival ranker on `F_SHARED_TRANSFER_V2` (146 raw features); original raw linear risk score used directly, **not** normalized.",
            "- **N07:** `prediction(x) = (F_A_training(a_raw(x)) + F_B_training(b_raw(x)) + c7_raw(x)) / 3`. No clipping, no second normalization, no validation/test/transductive fitting. Final predictions are ranking scores, not probabilities; finite negative and greater-than-one values are retained exactly.",
            "**Training population:** complete **1,146 labeled registry patients** (`STUDYTYPE=2`, `PROGRESSDAY > 99`, **606 observed progression events**, **540 right-censored observations**, locked membership SHA-256 `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`). The previously held-out 172 confirmation patients are training members; historical confirmation performance is not independent for K05 and is never rescored or reported here.",
            "**Scientific contract:** frozen before full-data fit; scientific-definition SHA-256 `"
            + K05_SCIENTIFIC_DEFINITION_SHA256
            + "`. Only training-dependent membership, learned preprocessing/support states, learned models/projection/coefficients/ECDF references and resulting score distributions may differ from the 974-patient research definition. No model search, tuning, hyperparameter/weight optimization or production STUDYTYPE routing is authorized.",
            "**Kaggle Native Runtime First Policy:** leave **Kaggle Install dependencies completely empty**; use the native CPU runtime (CPU accelerator, internet disabled). The notebook automatically matches the active runtime against the embedded versioned registry of independently validated profiles (Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1/XGBoost 3.5.0 or SciPy 1.16.3/XGBoost 3.4.1) using distribution metadata, imported module versions and native API/CPU backend probes. No runtime package installation, wheelhouse, overlay, package replacement, network access or external pretrained model is used.",
            "**Output:** `/kaggle/working/submission.csv` with exact header `USUBJID,prediction`, one finite numeric risk score per dynamic `test.csv` patient in original input order; higher prediction means greater progression risk. Default competition data root `/kaggle/input/competitions/novartis-breastcancer` (structure identical to local `data/`). Local verification may set `K05_DATA_ROOT`, optional `K05_INFERENCE_ROOT`, `K05_INFERENCE_SPLIT` and `K05_SUBMISSION_PATH`.",
            "This notebook contains ordinary, inspectable plain-Python cells with explicit authoritative provenance. It contains no patient records, patient identifiers, fitted model payloads, precomputed predictions, stored outputs, encoded/compressed source or runtime module reconstruction.",
            "Owner: run all cells top-to-bottom and confirm `K05_NATIVE_RUNTIME_PASS`, `K05_TRAINING_COMPLETE`, `K05_INFERENCE_COMPLETE`, `K05_SUBMISSION_VALIDATION_PASS` and the validated submission file, then submit manually under competition limits. If the runtime does not match a validated registry profile, execution stops with actionable diagnostics; request Architect review and do not install or replace packages.",
        ]
    )


def _build_section_markdown(section: int, title: str) -> str:
    return "\n".join([f"## {section}. {title}", "", _SECTION_DESCRIPTIONS[section]])


def _build_stdlib_imports_cell(exported: Any) -> str:
    stdlib = set(exported.stdlib_imports)
    stdlib_modules = sorted(line for line in stdlib if line.startswith("import "))
    stdlib_froms = sorted(line for line in stdlib if line.startswith("from "))
    third = set(exported.external_imports)
    third.update({
        "import numpy as np",
        "import pandas as pd",
        "import scipy",
        "import xgboost as xgb",
    })
    third_modules = sorted(line for line in third if line.startswith("import "))
    third_froms = sorted(line for line in third if line.startswith("from "))
    lines = [
        "from __future__ import annotations",
        "",
        "# Standard-library imports required by authoritative K05 definitions.",
        *stdlib_modules,
        *stdlib_froms,
        "",
        "# Required native third-party imports (direct imports; no installation or version replacement).",
        *third_modules,
        *third_froms,
    ]
    return "\n".join(lines) + "\n"


def _build_dependency_diagnostics_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import importlib.metadata as _importlib_metadata",
        "import platform as _platform",
        "import sys as _sys",
        "",
        "# Native Kaggle runtime diagnostics (observed target environment). No runtime",
        "# installation, replacement, downgrade, offline package bundle or overlay is permitted.",
        "_ACTUAL_PYTHON = _platform.python_version()",
        "_ACTUAL_MINOR = str(_sys.version_info.major) + '.' + str(_sys.version_info.minor)",
        "print(",
        "    'K05_NATIVE_RUNTIME_DIAGNOSTIC python=' + _ACTUAL_PYTHON",
        "    + ' python_minor_series=' + _ACTUAL_MINOR",
        "    + ' python_requirement=>=3.13,<3.14'",
        ")",
        "for _dist_name in ('numpy', 'pandas', 'scipy', 'xgboost', 'xgboost-cpu'):",
        "    try:",
        "        _dist_version = str(_importlib_metadata.version(_dist_name))",
        "        _dist_present = True",
        "    except _importlib_metadata.PackageNotFoundError:",
        "        _dist_version = None",
        "        _dist_present = False",
        "    print('K05_DEPENDENCY_DIAGNOSTIC distribution=' + _dist_name + ' present=' + str(_dist_present) + ' distribution_version=' + str(_dist_version))",
        "_ACTUAL_IMPORTED_MODULE_VERSIONS = {",
        "    'numpy': str(np.__version__),",
        "    'pandas': str(pd.__version__),",
        "    'scipy': str(scipy.__version__),",
        "    'xgboost': str(xgb.__version__),",
        "}",
        "for _module_name, _actual_version in _ACTUAL_IMPORTED_MODULE_VERSIONS.items():",
        "    print('K05_DEPENDENCY_DIAGNOSTIC imported_module=' + _module_name + ' imported_module_version=' + _actual_version)",
        "print('K05_DEPENDENCY_DIAGNOSTIC kaggle_install_dependencies_required=NONE; leave Kaggle Install dependencies completely empty; strict registry profile matching and native API verification follow before training.')",
    ]
    return "\n".join(lines) + "\n"


def _build_config_cell(config_raw_text: str, config_file_sha: str) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Locked K05 configuration, verbatim from configs/k05_experimental_calibration.json.",
        _triple_quoted_json_assignment("K05_CONFIG_RAW_TEXT", config_raw_text),
        f"_EXPECTED_K05_CONFIG_FILE_SHA256 = {config_file_sha!r}",
        "if hashlib.sha256(K05_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K05_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded locked K05 configuration checksum mismatch')",
        "K05_CONFIG = json.loads(K05_CONFIG_RAW_TEXT)",
        "K05_LOADED_CONFIG, K05_LOADED_CONFIG_CANONICAL_SHA256 = load_k05_config(K05_CONFIG)",
        "if K05_LOADED_CONFIG != K05_CONFIG:",
        "    raise RuntimeError('K05 configuration validation mutated or rejected locked configuration')",
        "if K05_LOADED_CONFIG['scientific_definition_sha256'] != K05_SCIENTIFIC_DEFINITION_SHA256:",
        "    raise RuntimeError('K05 scientific definition hash mismatch')",
        "K05_RUNTIME_VERIFICATION = verify_k05_native_runtime(K05_LOADED_CONFIG)",
        "if K05_RUNTIME_VERIFICATION.get('status') != 'PASS':",
        "    raise RuntimeError('K05 native runtime verification failed; ' + K05_RUNTIME_VERIFICATION.get('failure_action', ''))",
        "print('K05_NATIVE_RUNTIME_PASS runtime_profile_id=' + K05_RUNTIME_VERIFICATION['runtime_profile_id'] + '; python=' + K05_RUNTIME_VERIFICATION['python_version'] + '; distribution_versions=' + json.dumps(K05_RUNTIME_VERIFICATION['distribution_versions'], sort_keys=True) + '; imported_module_versions=' + json.dumps(K05_RUNTIME_VERIFICATION['imported_module_versions'], sort_keys=True) + '; xgboost_distribution=' + str(K05_RUNTIME_VERIFICATION['xgboost_distribution_name']) + '==' + str(K05_RUNTIME_VERIFICATION['xgboost_distribution_version']) + '; required_api_checks_passed=' + str(K05_RUNTIME_VERIFICATION['backend_probe']['all_required_api_checks_passed']) + '; cpu_backend_verified=' + str(K05_RUNTIME_VERIFICATION['backend_probe']['cpu_execution_verified']) + '; kaggle_install_dependencies_required=NONE')",
        "print('K05_CONFIG_VERIFIED file_sha256=' + _EXPECTED_K05_CONFIG_FILE_SHA256 + '; canonical_config_sha256=' + K05_LOADED_CONFIG_CANONICAL_SHA256 + '; scientific_definition_sha256=' + K05_SCIENTIFIC_DEFINITION_SHA256)",
    ]
    return "\n".join(lines) + "\n"


def _build_environment_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import os",
        "import time",
        "from pathlib import Path",
        "",
        f"_K05_KAGGLE_COMPETITION_DATA_ROOT = Path({KAGGLE_COMPETITION_DATA_ROOT!r})",
        "_K05_PIPELINE_START_TIME = time.perf_counter()",
        "K05_EXECUTION_TIMINGS = {}",
        "",
        "def _validate_k05_training_root(root, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / 'train.csv').is_file():",
        "        raise RuntimeError(label + ' missing required training file: train.csv')",
        "    if not (root / 'train').is_dir():",
        "        raise RuntimeError(label + ' missing required training supplementary directory: train/')",
        "    return root.resolve()",
        "",
        "def _validate_k05_inference_root(root, split, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / (split + '.csv')).is_file():",
        "        raise RuntimeError(label + ' missing required inference main file: ' + split + '.csv')",
        "    return root.resolve()",
        "",
        "def resolve_k05_data_root():",
        "    override = os.environ.get('K05_DATA_ROOT')",
        "    if override:",
        "        return _validate_k05_training_root(Path(override), 'K05_DATA_ROOT local override')",
        "    return _validate_k05_training_root(_K05_KAGGLE_COMPETITION_DATA_ROOT, 'Kaggle competition data root')",
        "",
        "DATA_ROOT = resolve_k05_data_root()",
        "INFERENCE_SPLIT = os.environ.get('K05_INFERENCE_SPLIT', 'test')",
        "_inference_override = os.environ.get('K05_INFERENCE_ROOT')",
        "INFERENCE_ROOT = _validate_k05_inference_root(Path(_inference_override), INFERENCE_SPLIT, 'K05_INFERENCE_ROOT local override') if _inference_override else DATA_ROOT",
        f"SUBMISSION_PATH = Path(os.environ.get('K05_SUBMISSION_PATH', {K05_DEFAULT_SUBMISSION_PATH!r}))",
        "print('K05_PATHS data_root=' + str(DATA_ROOT) + '; inference_root=' + str(INFERENCE_ROOT) + '; inference_split=' + INFERENCE_SPLIT + '; submission_path=' + str(SUBMISSION_PATH))",
    ]
    return "\n".join(lines) + "\n"


def _build_training_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "_training_start = time.perf_counter()",
        "K05_TRAINING_ARTIFACT = fit_k05_training_artifact(",
        "    data_root=DATA_ROOT,",
        "    k05_config=K05_CONFIG,",
        "    full_data_mode=True,",
        ")",
        "K05_EXECUTION_TIMINGS['training'] = float(time.perf_counter() - _training_start)",
        "_tr = K05_TRAINING_ARTIFACT",
        "_tr_components = {}",
        "for _cid in K05_COMPONENT_ORDER:",
        "    _comp = _tr.components[_cid]",
        "    _tr_components[_cid] = {",
        "        'm23_component_id': _comp.m23_component_id,",
        "        'raw_feature_count': len(_comp.raw_feature_columns),",
        "        'encoded_feature_count': len(_comp.encoded_feature_columns or ()),",
        "        'convergence_status': _comp.diagnostics.get('convergence_status'),",
        "        'num_boost_round': _comp.diagnostics.get('num_boost_round'),",
        "        'iterations': _comp.diagnostics.get('iterations'),",
        "        'objective_value': _comp.diagnostics.get('objective_value'),",
        "        'model_fingerprint': _comp.model_fingerprint,",
        "        'training_reference_fingerprint': _comp.training_reference_fingerprint,",
        "        'training_reference_size': (len(_comp.training_reference_sorted) if _comp.training_reference_sorted is not None else None),",
        "        'projection_rank_x': (_comp.projection_stats.get('rank_x') if _comp.projection_stats else None),",
        "        'projection_rank_z': (_comp.projection_stats.get('rank_z') if _comp.projection_stats else None),",
        "        'projection_rank_w': (_comp.projection_stats.get('rank_w') if _comp.projection_stats else None),",
        "        'projection_B_shape': (_comp.projection_stats.get('B_shape') if _comp.projection_stats else None),",
        "        'projection_fingerprint': _comp.projection_fingerprint,",
        "        'coefficient_fingerprint': _comp.coefficient_fingerprint,",
        "        'preprocessor_fingerprint': _comp.diagnostics.get('k05_preprocessor_fingerprint'),",
        "    }",
        "_training_summary = {",
        "    'candidate_id': _tr.config['candidate_id'],",
        "    'ensemble_id': _tr.config['ensemble_id'],",
        "    'training_population': {",
        "        'total_patients': int(_tr.training_target_counts['n_patients']),",
        "        'events': int(_tr.training_target_counts['events']),",
        "        'censored': int(_tr.training_target_counts['censored']),",
        "        'study_type_counts': dict(_tr.training_study_type_counts),",
        "        'training_membership_sha256': _tr.training_membership_sha256,",
        "        'training_file_hashes_verified': bool(_tr.training_file_hashes_verified),",
        "        'temporal_validation_status': _tr.temporal_audit['status'],",
        "    },",
        "    'runtime_profile_id': K05_RUNTIME_VERIFICATION['runtime_profile_id'],",
        "    'cpu_backend': 'device=cpu/tree_method=hist',",
        "    'components': _tr_components,",
        "    'training_wall_seconds': K05_EXECUTION_TIMINGS['training'],",
        "}",
        "print('K05_TRAINING_SUMMARY ' + json.dumps(_training_summary, sort_keys=True))",
        "print('K05_TRAINING_COMPLETE patients=' + str(_tr.training_target_counts['n_patients']) + ' events=' + str(_tr.training_target_counts['events']) + ' censored=' + str(_tr.training_target_counts['censored']) + ' wall_seconds=' + str(round(K05_EXECUTION_TIMINGS['training'], 3)))",
    ]
    return "\n".join(lines) + "\n"


def _build_inference_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "_inference_start = time.perf_counter()",
        "K05_INFERENCE_RESULT = predict_k05_inference(",
        "    K05_TRAINING_ARTIFACT,",
        "    INFERENCE_ROOT,",
        "    inference_split=INFERENCE_SPLIT,",
        ")",
        "K05_EXECUTION_TIMINGS['inference'] = float(time.perf_counter() - _inference_start)",
        "_inf = K05_INFERENCE_RESULT",
        "_ens = _inf.ensemble_predictions",
        "_inference_summary = {",
        "    'inference_patients': int(len(_ens)),",
        "    'ensemble_prediction_stats': _array_stats(_ens),",
        "    'component_raw_stats': {",
        "        _cid: {",
        "            'min': float(min(_inf.component_raw_predictions[_cid])),",
        "            'max': float(max(_inf.component_raw_predictions[_cid])),",
        "        }",
        "        for _cid in K05_COMPONENT_ORDER",
        "    },",
        "    'component_n07_stats': {",
        "        _cid: {",
        "            'min': float(min(_inf.component_normalized_or_n07_scores[_cid])),",
        "            'max': float(max(_inf.component_normalized_or_n07_scores[_cid])),",
        "        }",
        "        for _cid in K05_COMPONENT_ORDER",
        "    },",
        "    'validation_summary': dict(_inf.validation_summary),",
        "    'inference_wall_seconds': K05_EXECUTION_TIMINGS['inference'],",
        "}",
        "print('K05_INFERENCE_SUMMARY ' + json.dumps(_inference_summary, sort_keys=True))",
        "print('K05_INFERENCE_COMPLETE inference_patients=' + str(len(_ens)) + ' wall_seconds=' + str(round(K05_EXECUTION_TIMINGS['inference'], 3)))",
    ]
    return "\n".join(lines) + "\n"


def _build_submission_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "from pathlib import Path",
        "_submission_start = time.perf_counter()",
        "K05_SAMPLE_SUBMISSION_SUMMARY = validate_sample_submission_alignment(",
        "    INFERENCE_ROOT,",
        "    list(K05_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K05_SUBMISSION_WRITTEN_PATH = write_submission_csv(",
        "    K05_INFERENCE_RESULT.submission,",
        "    SUBMISSION_PATH,",
        "    expected_ids=list(K05_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K05_SUBMISSION_SUMMARY = validate_submission_file(",
        "    K05_SUBMISSION_WRITTEN_PATH,",
        "    expected_ids=list(K05_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K05_EXECUTION_TIMINGS['submission_validation'] = float(time.perf_counter() - _submission_start)",
        "print('K05_SUBMISSION_SUMMARY ' + json.dumps({",
        "    'submission_path': str(K05_SUBMISSION_WRITTEN_PATH),",
        "    'submission_validation': dict(K05_SUBMISSION_SUMMARY),",
        "    'sample_submission_alignment': dict(K05_SAMPLE_SUBMISSION_SUMMARY),",
        "    'submission_wall_seconds': K05_EXECUTION_TIMINGS['submission_validation'],",
        "}, sort_keys=True))",
        "print('K05_SUBMISSION_VALIDATION_PASS path=' + str(K05_SUBMISSION_WRITTEN_PATH))",
    ]
    return "\n".join(lines) + "\n"


def _build_summary_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "K05_RUN_RESULT = K05RunResult(",
        "    training=K05_TRAINING_ARTIFACT,",
        "    inference=K05_INFERENCE_RESULT,",
        "    submission_path=str(K05_SUBMISSION_WRITTEN_PATH),",
        "    submission_summary=dict(K05_SUBMISSION_SUMMARY),",
        "    sample_submission_summary=dict(K05_SAMPLE_SUBMISSION_SUMMARY),",
        ")",
        "K05_EXECUTION_TIMINGS['total_pipeline_wall_seconds'] = float(time.perf_counter() - _K05_PIPELINE_START_TIME)",
        "_aggregate_summary = aggregate_k05_run_summary(K05_RUN_RESULT, runtime_verification=K05_RUNTIME_VERIFICATION)",
        "_aggregate_summary['execution_timings'] = dict(K05_EXECUTION_TIMINGS)",
        "_aggregate_summary['runtime_profile_id'] = K05_RUNTIME_VERIFICATION['runtime_profile_id']",
        "_aggregate_summary['native_runtime_verification_status'] = K05_RUNTIME_VERIFICATION['status']",
        "_aggregate_summary['cpu_backend_verified'] = bool(K05_RUNTIME_VERIFICATION['backend_probe']['cpu_execution_verified'])",
        "_aggregate_summary['scientific_definition_sha256'] = K05_SCIENTIFIC_DEFINITION_SHA256",
        "_aggregate_summary['locked_config_file_sha256'] = _EXPECTED_K05_CONFIG_FILE_SHA256",
        "print('K05_EXECUTION_SUMMARY ' + json.dumps(_aggregate_summary, indent=2, sort_keys=True))",
        "print('K05_NOTEBOOK_EXECUTION_COMPLETE')",
    ]
    return "\n".join(lines) + "\n"


def _build_owner_notes_markdown() -> str:
    return "\n".join(
        [
            "## Owner manual Kaggle execution notes",
            "",
            "1. **Leave Kaggle Install dependencies completely empty.** Use the native Kaggle CPU runtime without adding, replacing, downgrading or upgrading NumPy, pandas, SciPy, XGBoost or any base library.",
            "2. Kaggle settings: Accelerator **CPU**, Internet **disabled**, external checkpoints/models **none**. Attach called competition data at `/kaggle/input/competitions/novartis-breastcancer` with structure identical to local `data/` (`train.csv`, `test.csv`, `train/` and `test/` each with eight supplementary tables). Local verification may set `K05_DATA_ROOT` and optional `K05_INFERENCE_ROOT`, `K05_INFERENCE_SPLIT`, `K05_SUBMISSION_PATH`.",
            "3. Run all cells top-to-bottom. Section 2-3 print native runtime/dependency diagnostics and verify the embedded locked configuration and runtime profile registry **before training**. Supported automatically selected profiles: `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` (Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1, XGBoost 3.5.0) and `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` (Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, XGBoost 3.4.1). Exactly one compatible XGBoost distribution, module-version checks, required native API checks and CPU `device=cpu`/`tree_method=hist` probes must pass.",
            "4. Confirm stdout contains `K05_NATIVE_RUNTIME_PASS`, `K05_TRAINING_COMPLETE`, `K05_INFERENCE_COMPLETE`, `K05_SUBMISSION_VALIDATION_PASS` and `K05_NOTEBOOK_EXECUTION_COMPLETE`. Training evidence must report 1,146 patients / 606 events / 540 censored, component raw/encoded feature counts (A0 30 raw, B2 38 raw, C7 146 raw), completed/converged training, C7 projection ranks and reference sizes; inference must report finite N07 predictions including exact negative and >1 values without clipping; submission validation must confirm exact `USUBJID,prediction` and dynamic ID alignment.",
            "5. If runtime verification fails, execution stops with actionable diagnostics requesting Architect review. **Do not install or replace packages, modify Kaggle base libraries, alter architecture/features/preprocessing/hyperparameters/normalization or edit predictions.**",
            "6. The 172 previously held-out confirmation patients are training members in K05; historical confirmation is not independent evidence and no in-sample concordance is computed. K05 is an experimental calibration candidate only and is not automatically promoted; K03 remains the immutable scientific reference and K04.1a the immutable accepted deployment reference. Owner submits manually only after reviewing aggregate execution evidence.",
        ]
    )


def build_k05_notebook(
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
    config, config_sha_canonical = load_k05_config(config_file)
    config_raw_text = config_file.read_bytes().decode("utf-8")
    config_file_sha = sha256_file(config_file)
    if config["scientific_definition_sha256"] != K05_SCIENTIFIC_DEFINITION_SHA256:
        raise RuntimeError("K05 embedded scientific definition hash mismatch")

    exported = export_k05_readable_source(root)
    section_titles = {section: title for section, _key, title in K05_NOTEBOOK_SECTIONS}
    section_keys = {section: key for section, key, _title in K05_NOTEBOOK_SECTIONS}

    composer = _NotebookComposer()
    composer.add_markdown("k05-title", _build_title_markdown())

    for section, _key, title in K05_NOTEBOOK_SECTIONS:
        composer.add_markdown(
            f"k05-s{section:02d}-heading",
            _build_section_markdown(section, title),
            section=section,
        )
        if section == 1:
            composer.add_code(
                "k05-s01-imports",
                _build_stdlib_imports_cell(exported),
                section=section,
                role="stdlib_and_third_party_imports",
                description="Standard-library and required native third-party direct imports.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        elif section == 2:
            composer.add_code(
                "k05-s02-diagnostics",
                _build_dependency_diagnostics_cell(),
                section=section,
                role="dependency_availability_and_version_diagnostics",
                description="Informational native dependency diagnostics; no runtime installation.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        elif section == 3:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k05-s03-locked-config",
                _build_config_cell(config_raw_text, config_file_sha),
                section=section,
                role="locked_configuration_and_native_runtime_verification",
                description="Embedded readable locked K05 configuration with SHA-256 verification and strict native-runtime verification before training.",
            )
        elif section == 4:
            composer.add_code(
                "k05-s04-environment",
                _build_environment_cell(),
                section=section,
                role="environment_and_input_root_adapter",
                description="Dynamic Kaggle competition data root resolution with configurable local path overrides.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        elif section == 12:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k05-s12-training",
                _build_training_cell(),
                section=section,
                role="complete_training_on_1146_labeled_patients",
                description="Fit all K05 components and references on complete 1,146-patient training population using verified native runtime.",
            )
        elif section == 13:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k05-s13-inference",
                _build_inference_cell(),
                section=section,
                role="dynamic_inference_and_n07_ensemble",
                description="Dynamically load inference cohort and compute exact N07 predictions.",
            )
        elif section == 14:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k05-s14-submission",
                _build_submission_cell(),
                section=section,
                role="submission_validation_and_export",
                description="Write and strictly validate submission CSV and dynamic sample alignment.",
            )
        elif section == 15:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k05-s15-summary",
                _build_summary_cell(),
                section=section,
                role="aggregate_execution_diagnostics",
                description="Print aggregate-only execution summary and timings.",
            )
        else:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
    composer.add_markdown("k05-owner-notes", _build_owner_notes_markdown())

    validation_scan = validate_readable_notebook_cells(composer.cells)
    notebook = {
        "cells": composer.cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "k05": {
                "schema_version": K05_CONFIG_SCHEMA,
                "pipeline_version": K05_PIPELINE_VERSION,
                "generator_version": K05_NOTEBOOK_GENERATOR_VERSION,
                "source_exporter_version": K05_SOURCE_EXPORTER_VERSION,
                "candidate_id": config["candidate_id"],
                "locked_config_sha256": config_file_sha,
                "code_only": True,
                "contains_patient_data": False,
                "readable_plain_source": True,
                "experimental_calibration_only": True,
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
    if len(notebook_bytes) > K05_MAX_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"K05 notebook serialized UTF-8 size {len(notebook_bytes)} exceeds limit {K05_MAX_NOTEBOOK_SIZE_BYTES}"
        )

    source_definitions: list[dict[str, Any]] = []
    for section in sorted(exported.sections):
        for entry in exported.sections[section]:
            cell_index, cell_id = composer.node_cell[entry["key"]]
            source_definitions.append({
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
            })
    source_file_map = {path: meta["sha256"] for path, meta in sorted(exported.source_files.items())}
    source_file_hashes_sha = sha256_bytes(
        json.dumps(source_file_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    definition_hash_rows = sorted(
        (item["source_file"], item["source_line_start"], item["primary_name"], item["source_definition_sha256"])
        for item in source_definitions
    )
    source_definition_hashes_sha = sha256_bytes(
        json.dumps(definition_hash_rows, separators=(",", ":")).encode("utf-8")
    )
    section_payload: list[dict[str, Any]] = []
    for section, key, title in K05_NOTEBOOK_SECTIONS:
        md_index, md_id = composer.section_markdown[section]
        code_cells = composer.section_code.get(section, [])
        section_payload.append({
            "section": section,
            "key": key,
            "title": title,
            "markdown_cell_index": md_index,
            "markdown_cell_id": md_id,
            "code_cell_indices": [index for index, _cell_id in code_cells],
            "code_cell_ids": [cell_id for _index, cell_id in code_cells],
            "source_definition_count": sum(1 for entry in source_definitions if entry["section"] == section),
        })
    kind_counts: dict[str, int] = {}
    for entry in source_definitions:
        kind_counts[entry["kind"]] = kind_counts.get(entry["kind"], 0) + 1
    provenance = {
        "schema_version": K05_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_repository_commit": K05_STARTING_COMMIT,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "ensemble_id": config["ensemble_id"],
        "generator_version": K05_NOTEBOOK_GENERATOR_VERSION,
        "source_exporter_version": K05_SOURCE_EXPORTER_VERSION,
        "notebook_path": notebook_file.relative_to(root).as_posix() if notebook_file.is_relative_to(root) else notebook_file.as_posix(),
        "notebook_sha256": sha256_bytes(notebook_bytes),
        "notebook_size_bytes": len(notebook_bytes),
        "notebook_size_limit_bytes": K05_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_preferred_size_bytes": K05_PREFERRED_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": len(notebook_bytes) <= K05_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_below_preferred": len(notebook_bytes) <= K05_PREFERRED_NOTEBOOK_SIZE_BYTES,
        "code_only": True,
        "notebook_has_outputs": False,
        "execution_counts_present": False,
        "cell_counts": {
            "total": len(composer.cells),
            "markdown": sum(1 for c in composer.cells if c["cell_type"] == "markdown"),
            "code": sum(1 for c in composer.cells if c["cell_type"] == "code"),
        },
        "locked_config_path": config_file.relative_to(root).as_posix() if config_file.is_relative_to(root) else config_file.as_posix(),
        "locked_config_file_sha256": config_file_sha,
        "locked_config_canonical_sha256": config_sha_canonical,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "runtime_profile_registry_path": config["deployment"]["runtime_profile_registry_path"],
        "runtime_profile_registry_file_sha256": config["deployment"]["runtime_profile_registry_file_sha256"],
        "runtime_profile_registry_canonical_sha256": config["deployment"]["runtime_profile_registry_canonical_sha256"],
        "accepted_runtime_profile_ids": list(config["deployment"]["accepted_runtime_profile_ids"]),
        "runtime_profile_selection": "automatic_from_locked_registry",
        "training_population_contract": dict(config["training_population"]),
        "normalization_contract": dict(config["normalization"]),
        "experimental_calibration_status": config["experimental_calibration_status"],
        "historical_references_preserved": {
            "scientific_reference": "K03 ENS_K02_XGBCOX_RANK immutable",
            "deployment_reference": "K04.1a immutable",
            "historical_confirmation_not_independent_for_k05": True,
            "historical_confirmation_reopened": False,
        },
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "starting_repository_commit": K05_STARTING_COMMIT,
            "scientific_starting_checkpoint": config["starting_checkpoint"],
            "source_root": "src",
            "exporter_version": K05_SOURCE_EXPORTER_VERSION,
            "source_file_count": len(exported.source_files),
            "source_files": [{"path": path, **meta} for path, meta in sorted(exported.source_files.items())],
            "source_file_hashes_sha256": source_file_hashes_sha,
            "source_definition_count": len(source_definitions),
            "original_source_definition_count": exported.summary["original_definition_count"],
            "deduplicated_definition_count": exported.summary["deduplicated_definition_count"],
            "deduplicated_definitions": exported.deduplicated_definitions,
            "source_definition_hashes_sha256": source_definition_hashes_sha,
            "definition_kind_counts": kind_counts,
            "section_definition_counts": exported.summary["section_definition_counts"],
            "exported_source_line_count": exported.summary["source_definition_lines"],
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
        "embedded_data_policy": {
            "raw_competition_records_embedded": False,
            "patient_identifiers_embedded": False,
            "patient_level_predictions_embedded": False,
            "precomputed_test_predictions_embedded": False,
            "fitted_models_embedded": False,
            "credentials_or_tokens_embedded": False,
            "external_internet_runtime_access_required": False,
        },
        "dynamic_inference_contract": {
            "default_kaggle_competition_data_root": KAGGLE_COMPETITION_DATA_ROOT,
            "competition_data_root_structure": "identical to local data/ directory",
            "local_data_root_override_env": "K05_DATA_ROOT",
            "local_inference_root_override_env": "K05_INFERENCE_ROOT",
            "local_inference_split_override_env": "K05_INFERENCE_SPLIT",
            "local_submission_path_override_env": "K05_SUBMISSION_PATH",
            "test_patient_count_hardcoded": False,
            "patient_identities_hardcoded": False,
            "hidden_test_cohort_size_assumed": False,
            "supplementary_tables_read_dynamically": True,
            "missing_supplementary_table_files_treated_as_empty": True,
            "empty_or_sparse_tables_supported": True,
            "sample_submission_alignment_validated_when_present": True,
            "exact_id_string_preservation": True,
            "output_path": K05_DEFAULT_SUBMISSION_PATH,
            "internet_access_prohibited": True,
        },
        "runtime_dependency_manifest": {
            "native_runtime_first_policy": "kaggle_native_runtime_first",
            "runtime_profile_registry_path": config["deployment"]["runtime_profile_registry_path"],
            "runtime_profile_registry_file_sha256": config["deployment"]["runtime_profile_registry_file_sha256"],
            "runtime_profile_registry_canonical_sha256": config["deployment"]["runtime_profile_registry_canonical_sha256"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "accepted_runtime_profiles": list(config["deployment"]["runtime_profile_registry"]["profiles"]),
            "required_import_modules": list(K05_REQUIRED_RUNTIME_MODULES),
            "required_native_import_checks": list(K05_REQUIRED_NATIVE_IMPORT_CHECKS),
            "kaggle_install_dependencies_required": [],
            "kaggle_install_dependencies_must_remain_empty": True,
            "runtime_dependency_diagnostics_present": True,
            "native_runtime_verified_before_training": True,
            "runtime_dependency_installation_commands_present": False,
            "internet_access_required": False,
            "gpu_required": False,
            "xgboost_cpu_backend": True,
            "failure_action": K05_RUNTIME_FAILURE_ACTION,
        },
    }
    if provenance_path is not None:
        prov_file = Path(provenance_path)
        if not prov_file.is_absolute():
            prov_file = root / prov_file
        prov_file.parent.mkdir(parents=True, exist_ok=True)
        prov_file.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return provenance


def execute_k05_notebook(
    notebook_path: str | Path,
    *,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute K05 notebook code cells in a clean Python namespace and capture stdout."""

    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    if any(cell.get("outputs") for cell in notebook["cells"] if cell.get("cell_type") == "code"):
        raise RuntimeError("K05 notebook is expected to be code-only with no stored outputs")
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "novartis_pfs" or name.startswith("novartis_pfs.")
    }
    for name in list(sys.modules):
        if name == "novartis_pfs" or name.startswith("novartis_pfs."):
            del sys.modules[name]
    saved_path = list(sys.path)
    saved_env: dict[str, str | None] = {}
    for key, value in dict(env_overrides or {}).items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = str(value)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    stdout_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            for idx, source in enumerate(code_cells):
                code = compile(source, f"<k05-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
        if namespace.get("K05_RUN_RESULT") is None:
            raise RuntimeError("Notebook execution did not produce K05_RUN_RESULT")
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
