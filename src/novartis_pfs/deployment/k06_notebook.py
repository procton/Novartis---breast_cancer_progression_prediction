"""Deterministic human-readable K06 experimental calibration Kaggle notebook generation.

The generated notebook consists of ordinary, plain-Python notebook cells organized
into seventeen documented sections. Predictive source definitions are exported verbatim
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

from novartis_pfs.deployment.k06_pipeline import (
    K06_CANDIDATE_ID,
    K06_CONFIG_SCHEMA,
    K06_CONFIG_VERSION,
    K06_DEFAULT_COMPETITION_DATA_ROOT,
    K06_DEFAULT_SUBMISSION_PATH,
    K06_RELEASE_ID,
    K06_SELECTED_RESEARCH_CANDIDATE,
    K06_ACCEPTED_RESEARCH_STATUS,
    K06_DEVELOPMENT_PARITY_PRIMARY,
    K06_COMPONENT_ORDER,
    K06_KAGGLE_INSTALL_DEPENDENCIES,
    K06_MAX_NOTEBOOK_SIZE_BYTES,
    K06_MILESTONE,
    K06_NOTEBOOK_PATH,
    K06_PIPELINE_VERSION,
    K06_PREFERRED_NOTEBOOK_SIZE_BYTES,
    K06_REQUIRED_NATIVE_IMPORT_CHECKS,
    K06_REQUIRED_RUNTIME_MODULES,
    K06_RUNTIME_FAILURE_ACTION,
    K06_SCIENTIFIC_DEFINITION_SHA256,
    K06_STARTING_CHECKPOINT,
    K06_SUBMISSION_COLUMNS,
    load_k06_config,
    sha256_bytes,
    sha256_file,
)
from novartis_pfs.deployment.k06_source_export import (
    K06_NOTEBOOK_SECTIONS,
    K06_SECTION_ROOTS,
    export_k06_readable_source,
)

K06_NOTEBOOK_SCHEMA = "k06-notebook-provenance-v1"
K06_NOTEBOOK_GENERATOR_VERSION = "k06-notebook-generator-v1"
K06_SOURCE_EXPORTER_VERSION = "k06-readable-source-exporter-v1"
K06_STARTING_COMMIT = K06_STARTING_CHECKPOINT
REPORT_DATE = "2026-12-29"
KAGGLE_COMPETITION_DATA_ROOT = K06_DEFAULT_COMPETITION_DATA_ROOT

_SECTION_DESCRIPTIONS: dict[int, str] = {
    1: (
        "Competition objective and accepted release architecture overview: "
        "`K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE` implements the exact accepted "
        "M29.1 T02_COMPLETE_BASELINE_THERAPY_ABLATION three-family survival ensemble "
        "(A0 treatment-neutral XGBoost `survival:aft`, B2 treatment-neutral XGBoost "
        "`survival:cox` with documented toxicity burden, C7 treatment-neutral projected "
        "pairwise Ridge ranking) with equal one-third N07 aggregation "
        "`(ECDF_A(a_raw) + ECDF_B(b_raw) + c7_raw) / 3`. The accepted research evidence "
        "is registry-only and exploratory: clean primary `0.6537023243669238`, clean "
        "delta vs REF `+0.001518318451`, corrected transfer mean `0.649726871383`, "
        "transfer delta `+0.001303301337`, Route A PASS, Route B FAIL, Route C FAIL "
        "(insufficient transfer support); clean and transfer bootstrap intervals include "
        "zero and no statistical superiority, trial performance or clinical claim is made. "
        "The notebook requires only native NumPy, pandas, SciPy and XGBoost."
    ),
    2: (
        "Verify Kaggle native runtime compatibility before any training: inspect Python "
        "version, installed distribution metadata, imported module versions and module "
        "paths; require exactly one compatible XGBoost distribution; verify native "
        "API probes (`numpy.char`, `numpy.linalg.svd`, `numpy.linalg.pinv`, "
        "`scipy.linalg.cholesky`, `scipy.optimize.minimize`, `scipy.special.expit`, "
        "`xgboost.DMatrix`, `xgboost.train`, CPU `survival:cox` and `survival:aft`); "
        "match automatically against the embedded versioned native runtime profile "
        "registry. Kaggle Install dependencies must remain completely empty; unknown, "
        "missing, mismatched or ambiguous profiles fail before training with actionable "
        "diagnostics requesting Architect review."
    ),
    3: (
        "Embed the locked K06 configuration verbatim from "
        "`configs/k06_treatment_neutral_ensemble.json`, verify file and canonical "
        "SHA-256 plus scientific-definition SHA-256, verify the active native runtime "
        "against the embedded registry, initialize dynamic input path resolution "
        "(`K06_DATA_ROOT`, `K06_INFERENCE_ROOT`, `K06_INFERENCE_SPLIT`, "
        "`K06_SUBMISSION_PATH`), and print `K06_RUNTIME_VERIFIED` only after all "
        "runtime checks pass."
    ),
    4: (
        "Define input loading and fail-closed temporal eligibility: exact string IDs, "
        "dynamic competition layout, missing optional supplementary files treated as "
        "empty, P3 PriorMED linked-field exclusion validated before feature construction, "
        "Day 99 accepted, Day 100+ or blank required longitudinal timestamps rejected, "
        "STAGEINITDAY >99 rejected, explicit future PriorMED/PriorRAD/PriorSUR starts "
        "rejected, negative historical days preserved, and no fabricated clinical events."
    ),
    5: (
        "Define clinical feature construction using the accepted M5 feature factory: "
        "documented baseline clinical, ECOG, vital-signs, QoL, ECG and P3 prior-history "
        "features; one row per patient; patient-local deterministic transformations; no "
        "identifier, outcome, study type, row order, file path or masked-code identity "
        "mapping is used as a predictor."
    ),
    6: (
        "Define the treatment-neutral contract: remove THERAPY1-5 direct baseline "
        "indicators, `therapy_class_serd/nsai/sai/chemotherapy`, `therapy_class_count`, "
        "treatment-specific missingness/interactions, categorical family T and all "
        "treatment-dependent encoded/projection lineage. Build the exact 26-feature "
        "compact neutral representation, the 141-feature P3 neutral transfer "
        "representation and 15-field categorical neutral frame. Preserve P3 historical "
        "PriorMED/PriorRAD/PriorSUR and legitimate clinical covariates; no STUDYTYPE "
        "processor, predictor, routing, weights or calibration."
    ),
    7: (
        "Define training-only preprocessing and categorical geometry for the neutral "
        "feature spaces: accepted clinical_value_focused M5 policy, support filtering, "
        "imputation, scaling, rare-category encoding (support minimum 20) and "
        "standardized appended categorical block. All preprocessing parameters are "
        "fitted exclusively on the complete authorized training population."
    ),
    8: (
        "Define the accepted training-reference step-ECDF midrank normalizer: "
        "`F(z) = (count(reference < z) + 0.5*count(reference == z)) / n_reference`, "
        "fitted on training raw A0 and B2 predictions only and frozen at inference. "
        "Component C is intentionally never ECDF-normalized; no validation/test "
        "normalization or second normalization is performed."
    ),
    9: (
        "Define Component A — treatment-neutral XGBoost `survival:aft` on the 26-feature "
        "T02 compact neutral space with accepted fixed K03 parameters, offset 99, "
        "risk = negative predicted survival time, 100 boosting rounds, CPU "
        "`device=cpu`/`tree_method=hist`, and its training-reference ECDF reference."
    ),
    10: (
        "Define Component B — treatment-neutral XGBoost `survival:cox` on 26 neutral "
        "compact features plus the 8 documented M22 B02_BURDEN toxicity features "
        "(`CTCCOUNT`/`SAECOUNT` observation-window CTCAE Grade >=3 aggregates; no "
        "AEACNRIB predictor and no new toxicity transforms) with accepted fixed K03/M22 "
        "Cox parameters, native hazard-ratio risk direction and training-reference ECDF."
    ),
    11: (
        "Define Component C — treatment-neutral projected pairwise Ridge ranking on "
        "the 141 neutral transfer features and 15 categorical fields: training-only "
        "rare-category encoding and scaling, pseudoinverse projection `B = pinv(X) Z`, "
        "projected design `[X, X B]`, uniform full comparable-pair softplus objective "
        "with `l2=1.0`, SciPy L-BFGS-B `max_iter=400`, raw linear risk contribution, no "
        "normalization of C7."
    ),
    12: (
        "Define complete training-population verification and aggregate lineage helpers "
        "for the authorized 1,146 labeled registry patients (`STUDYTYPE=2`, "
        "`PROGRESSDAY >99`, 606 events / 540 right-censored, membership SHA-256 "
        "`628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`); verify "
        "all training file hashes and treatment-exclusion lineage before fitting."
    ),
    13: (
        "Fit the complete K06 T02 architecture once on all 1,146 labeled registry "
        "patients from scratch in the verified native CPU runtime: neutral feature "
        "frames, A0/B2/C7 preprocessors and models, C7 rare encoder/scaler/projection, "
        "A0/B2 training-reference ECDF arrays. No outer-fold averaging, tuning, weight "
        "search, confirmation rescoring, study routing or in-sample generalization "
        "claim. Print `K06_TRAINING_COMPLETE` only after all components fit validly."
    ),
    14: (
        "Dynamically load the actual competition inference cohort and validate temporal "
        "eligibility and schema, build neutral test features, predict all three "
        "components from the single fitted training state, and validate finite output, "
        "exact patient-set/order alignment and absence of cohort-dependent adaptation. "
        "No hardcoded test sizes, IDs, study proportions or row order; no hidden-test "
        "adaptation."
    ),
    15: (
        "Verify treatment neutrality at runtime and aggregate the exact N07 ensemble: "
        "`prediction = (A_training_reference_ecdf + B_training_reference_ecdf + "
        "C_raw_risk) / 3`, with no clipping and no second normalization. Verify exact "
        "prediction equality under complete baseline-treatment perturbation and feature-"
        "lineage absence of all therapy predictors. Print `K06_TREATMENT_NEUTRALITY_VERIFIED` "
        "and `K06_INFERENCE_COMPLETE` only after checks pass."
    ),
    16: (
        "Write `/kaggle/working/submission.csv` (or configured local output path) with "
        "exact UTF-8 header `USUBJID,prediction`, one finite numeric non-Boolean/non-"
        "complex risk score per dynamic patient, exact ID alignment and sample-submission "
        "ordering when present; validate the serialized file after writing. Negative "
        "and greater-than-one finite scores are preserved exactly. Print "
        "`K06_SUBMISSION_VALIDATED` only after validation succeeds."
    ),
    17: (
        "Print a concise aggregate-only execution summary: runtime profile and library "
        "versions, training patient/event/censoring counts, component completion and "
        "encoded feature counts, actual inference row count, finite prediction "
        "verification, submission validation status and total wall time. Print only "
        "aggregate values; no patient identifiers or individual predictions."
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
        for section, _key, title in K06_NOTEBOOK_SECTIONS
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
            "Generated K06 notebook failed readable-source validation: "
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
        cell_id = f"k06-s{section:02d}-src-{chunk_number:02d}"
        parts = ["from __future__ import annotations"]
        if chunk_number == 1:
            parts.append(
                f"# K06 section {section}: authoritative definitions reused verbatim from the local repository."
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
                f"repository for K06 section {section}."
            ),
        )
        composer.section_code.setdefault(section, []).append((cell_index, cell_id))
        for entry, _block in chunk:
            composer.node_cell[entry["key"]] = (cell_index, cell_id)


def _build_title_markdown() -> str:
    return "\n".join(
        [
            "# K06 Treatment-Neutral Three-Family Ensemble — Full-Data Production Refit",
            "",
            "**Status:** deterministic plain-Python K06 experimental competitive release notebook generated from the accepted repository at starting checkpoint `"
            + K06_STARTING_CHECKPOINT
            + "`. **This is an experimental competitive release, not an automatic promotion, a clinically validated model or a claim of trial performance. The Executor does not execute Kaggle notebooks or submit predictions; the Owner runs and submits manually after review.**",
            "**Release identifier:** `K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE`, implementing the exact accepted M29.1 research winner `T02_COMPLETE_BASELINE_THERAPY_ABLATION` (status `M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED`).",
            "- **Component A (A0):** treatment-neutral XGBoost `survival:aft` on the 26-feature T02 compact neutral representation (clinical baseline + ECOG after complete removal of direct baseline therapy indicators); training-reference step-ECDF midrank normalization; fixed accepted K03 parameters, offset 99, 100 rounds, CPU histogram.",
            "- **Component B (B2):** treatment-neutral XGBoost `survival:cox` on 26 neutral compact features plus 8 documented M22 `B02_BURDEN` toxicity features from `CTCCOUNT`/`SAECOUNT`; fixed accepted K03/M22 Cox parameters, 100 rounds, CPU histogram; training-reference step-ECDF midrank normalization.",
            "- **Component C (C7):** treatment-neutral projected-geometry full-pair Ridge linear ranker on 141 P3 transfer features and 15 categorical fields (THERAPY1-4 direct indicators, `therapy_class_count`, categorical family T and all treatment-dependent projection lineage completely removed; projection geometry rebuilt from neutral features only); raw C7 risk score used directly without normalization.",
            "- **N07 aggregation:** `prediction(x) = (F_A_training(a_raw(x)) + F_B_training(b_raw(x)) + c7_raw(x)) / 3`. Equal one-third weights; no clipping, no second normalization, no validation/test/transductive normalization. Final predictions are finite ranking scores, not probabilities; negative and greater-than-one values are preserved exactly. Higher prediction means higher or earlier progression risk.",
            "**Training population:** complete **1,146 labeled registry patients** (`STUDYTYPE=2`, `PROGRESSDAY > 99`, **606 observed progression events**, **540 right-censored observations**, locked membership SHA-256 `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`). The previously held-out 172 confirmation patients are now training members; no confirmation rescoring, separate confirmation metrics, in-sample concordance generalisation claim or hidden-test access is performed. One model is used for both study populations with no study-dependent routing, weights or calibration.",
            "**Accepted research evidence (registry-only, exploratory):** REF_K05_P3 clean primary `0.6521840059161509`; T02 clean primary `0.6537023243669238` (clean delta `+0.001518318451`); corrected transfer-proxy mean `0.649726871383` (delta `+0.001303301337`); corrected worst frozen delta `+0.001795464077`; corrected mean schedule delta `+0.001333350958`; Route A PASS, Route B FAIL, Route C FAIL / insufficient transfer support. Clean and transfer bootstrap intervals include zero; no statistical superiority or trial performance is claimed. This notebook fits the immutable production architecture on the complete labeled registry population; only training-dependent learned state may differ from research evidence.",
            "**Kaggle Native Runtime First Policy:** leave **Kaggle Install dependencies completely empty**; use the native CPU runtime with Internet disabled. The notebook automatically matches Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1/XGBoost 3.5.0 or SciPy 1.16.3/XGBoost 3.4.1 against the embedded independently validated versioned registry using distribution metadata, imported module versions, exactly one compatible XGBoost distribution, required native API checks and CPU `device=cpu`/`tree_method=hist` probes. No runtime package installation, wheelhouse, package overlay, package replacement, network access, external model or hidden adaptation is used.",
            "**Output:** `/kaggle/working/submission.csv`, exact UTF-8 header `USUBJID,prediction`, one finite numeric non-Boolean/non-complex risk score per dynamic `test.csv` patient, exact patient-set equality, original input row order and `sample_submission.csv` alignment when present. Default competition data root `/kaggle/input/competitions/novartis-breastcancer`; local verification may set `K06_DATA_ROOT`, optional `K06_INFERENCE_ROOT`, `K06_INFERENCE_SPLIT` and `K06_SUBMISSION_PATH`.",
            "This notebook uses ordinary, inspectable plain-Python source cells exported verbatim with provenance from the authoritative local repository. It contains no patient records, patient identifiers, fitted model payloads, precomputed predictions, stored outputs, encoded/compressed source or runtime module reconstruction.",
            "Owner: run all cells top-to-bottom and verify `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED` and the validated submission file before manual submission under competition limits. If runtime verification fails, stop with the actionable diagnostics and request Architect review; never install or replace native packages.",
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
        "# Standard-library imports required by authoritative K06 definitions.",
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
        "    'K06_NATIVE_RUNTIME_DIAGNOSTIC python=' + _ACTUAL_PYTHON",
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
        "    print('K06_DEPENDENCY_DIAGNOSTIC distribution=' + _dist_name + ' present=' + str(_dist_present) + ' distribution_version=' + str(_dist_version))",
        "_ACTUAL_IMPORTED_MODULE_VERSIONS = {",
        "    'numpy': str(np.__version__),",
        "    'pandas': str(pd.__version__),",
        "    'scipy': str(scipy.__version__),",
        "    'xgboost': str(xgb.__version__),",
        "}",
        "for _module_name, _actual_version in _ACTUAL_IMPORTED_MODULE_VERSIONS.items():",
        "    print('K06_DEPENDENCY_DIAGNOSTIC imported_module=' + _module_name + ' imported_module_version=' + _actual_version)",
        "print('K06_DEPENDENCY_DIAGNOSTIC kaggle_install_dependencies_required=NONE; leave Kaggle Install dependencies completely empty; strict registry profile matching and native API verification follow before training.')",
    ]
    return "\n".join(lines) + "\n"


def _build_config_cell(config_raw_text: str, config_file_sha: str) -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "# Locked K06 configuration, verbatim from configs/k06_treatment_neutral_ensemble.json.",
        _triple_quoted_json_assignment("K06_CONFIG_RAW_TEXT", config_raw_text),
        f"_EXPECTED_K06_CONFIG_FILE_SHA256 = {config_file_sha!r}",
        "if hashlib.sha256(K06_CONFIG_RAW_TEXT.encode('utf-8')).hexdigest() != _EXPECTED_K06_CONFIG_FILE_SHA256:",
        "    raise RuntimeError('Embedded locked K06 configuration checksum mismatch')",
        "K06_CONFIG = json.loads(K06_CONFIG_RAW_TEXT)",
        "K06_LOADED_CONFIG, K06_LOADED_CONFIG_CANONICAL_SHA256 = load_k06_config(K06_CONFIG)",
        "if K06_LOADED_CONFIG != K06_CONFIG:",
        "    raise RuntimeError('K06 configuration validation mutated or rejected locked configuration')",
        "if K06_LOADED_CONFIG['scientific_definition_sha256'] != K06_SCIENTIFIC_DEFINITION_SHA256:",
        "    raise RuntimeError('K06 scientific definition hash mismatch')",
        "K06_RUNTIME_VERIFICATION = verify_k06_native_runtime(K06_LOADED_CONFIG)",
        "if K06_RUNTIME_VERIFICATION.get('status') != 'PASS':",
        "    raise RuntimeError('K06 native runtime verification failed; ' + K06_RUNTIME_VERIFICATION.get('failure_action', ''))",
        "print('K06_RUNTIME_VERIFIED runtime_profile_id=' + K06_RUNTIME_VERIFICATION['runtime_profile_id'] + '; python=' + K06_RUNTIME_VERIFICATION['python_version'] + '; distribution_versions=' + json.dumps(K06_RUNTIME_VERIFICATION['distribution_versions'], sort_keys=True) + '; imported_module_versions=' + json.dumps(K06_RUNTIME_VERIFICATION['imported_module_versions'], sort_keys=True) + '; xgboost_distribution=' + str(K06_RUNTIME_VERIFICATION['xgboost_distribution_name']) + '==' + str(K06_RUNTIME_VERIFICATION['xgboost_distribution_version']) + '; required_api_checks_passed=' + str(K06_RUNTIME_VERIFICATION['backend_probe']['all_required_api_checks_passed']) + '; cpu_backend_verified=' + str(K06_RUNTIME_VERIFICATION['backend_probe']['cpu_execution_verified']) + '; kaggle_install_dependencies_required=NONE')",
        "print('K06_CONFIG_VERIFIED file_sha256=' + _EXPECTED_K06_CONFIG_FILE_SHA256 + '; canonical_config_sha256=' + K06_LOADED_CONFIG_CANONICAL_SHA256 + '; scientific_definition_sha256=' + K06_SCIENTIFIC_DEFINITION_SHA256)",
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
        f"_K06_KAGGLE_COMPETITION_DATA_ROOT = Path({KAGGLE_COMPETITION_DATA_ROOT!r})",
        "_K06_PIPELINE_START_TIME = time.perf_counter()",
        "K06_EXECUTION_TIMINGS = {}",
        "",
        "def _validate_k06_training_root(root, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / 'train.csv').is_file():",
        "        raise RuntimeError(label + ' missing required training file: train.csv')",
        "    if not (root / 'train').is_dir():",
        "        raise RuntimeError(label + ' missing required training supplementary directory: train/')",
        "    return root.resolve()",
        "",
        "def _validate_k06_inference_root(root, split, label):",
        "    root = Path(root)",
        "    if not root.is_dir():",
        "        raise RuntimeError(label + ' directory not found: ' + str(root))",
        "    if not (root / (split + '.csv')).is_file():",
        "        raise RuntimeError(label + ' missing required inference main file: ' + split + '.csv')",
        "    return root.resolve()",
        "",
        "def resolve_k06_data_root():",
        "    override = os.environ.get('K06_DATA_ROOT')",
        "    if override:",
        "        return _validate_k06_training_root(Path(override), 'K06_DATA_ROOT local override')",
        "    return _validate_k06_training_root(_K06_KAGGLE_COMPETITION_DATA_ROOT, 'Kaggle competition data root')",
        "",
        "DATA_ROOT = resolve_k06_data_root()",
        "INFERENCE_SPLIT = os.environ.get('K06_INFERENCE_SPLIT', 'test')",
        "_inference_override = os.environ.get('K06_INFERENCE_ROOT')",
        "INFERENCE_ROOT = _validate_k06_inference_root(Path(_inference_override), INFERENCE_SPLIT, 'K06_INFERENCE_ROOT local override') if _inference_override else DATA_ROOT",
        f"SUBMISSION_PATH = Path(os.environ.get('K06_SUBMISSION_PATH', {K06_DEFAULT_SUBMISSION_PATH!r}))",
        "print('K06_PATHS data_root=' + str(DATA_ROOT) + '; inference_root=' + str(INFERENCE_ROOT) + '; inference_split=' + INFERENCE_SPLIT + '; submission_path=' + str(SUBMISSION_PATH))",
    ]
    return "\n".join(lines) + "\n"
def _build_training_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "_training_start = time.perf_counter()",
        "K06_TRAINING_ARTIFACT = fit_k06_training_artifact(",
        "    data_root=DATA_ROOT,",
        "    k06_config=K06_CONFIG,",
        "    full_data_mode=True,",
        ")",
        "K06_TRAINING_TREATMENT_AUDIT = verify_k06_treatment_neutrality_artifact(K06_TRAINING_ARTIFACT)",
        "if K06_TRAINING_TREATMENT_AUDIT.get('status') != 'PASS':",
        "    raise RuntimeError('K06 training treatment-neutrality verification failed')",
        "K06_EXECUTION_TIMINGS['training'] = float(time.perf_counter() - _training_start)",
        "_tr = K06_TRAINING_ARTIFACT",
        "_tr_components = {}",
        "for _cid in K06_COMPONENT_ORDER:",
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
        "        'preprocessor_fingerprint': _comp.diagnostics.get('k06_preprocessor_fingerprint'),",
        "    }",
        "_training_summary = {",
        "    'release_identifier': _tr.config['release_identifier'],",
        "    'selected_research_candidate': _tr.config['selected_research_candidate'],",
        "    'training_population': {",
        "        'total_patients': int(_tr.training_target_counts['n_patients']),",
        "        'events': int(_tr.training_target_counts['events']),",
        "        'censored': int(_tr.training_target_counts['censored']),",
        "        'study_type_counts': dict(_tr.training_study_type_counts),",
        "        'training_membership_sha256': _tr.training_membership_sha256,",
        "        'training_file_hashes_verified': bool(_tr.training_file_hashes_verified),",
        "        'temporal_validation_status': _tr.temporal_audit['status'],",
        "        'p3_prior_med_policy_status': _tr.treatment_lineage.get('p3_prior_med_policy_status'),",
        "    },",
        "    'runtime_profile_id': K06_RUNTIME_VERIFICATION['runtime_profile_id'],",
        "    'cpu_backend': 'device=cpu/tree_method=hist',",
        "    'components': _tr_components,",
        "    'training_treatment_neutrality_status': K06_TRAINING_TREATMENT_AUDIT.get('status'),",
        "    'training_wall_seconds': K06_EXECUTION_TIMINGS['training'],",
        "}",
        "print('K06_TRAINING_SUMMARY ' + json.dumps(_training_summary, sort_keys=True))",
        "print('K06_TRAINING_COMPLETE patients=' + str(_tr.training_target_counts['n_patients']) + ' events=' + str(_tr.training_target_counts['events']) + ' censored=' + str(_tr.training_target_counts['censored']) + ' wall_seconds=' + str(round(K06_EXECUTION_TIMINGS['training'], 3)))",
    ]
    return "\n".join(lines) + "\n"
def _build_inference_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "_inference_start = time.perf_counter()",
        "K06_INFERENCE_SOURCES = load_k06_inference_sources(INFERENCE_ROOT, split=INFERENCE_SPLIT)",
        "K06_INFERENCE_RESULT = predict_k06_inference(",
        "    K06_TRAINING_ARTIFACT,",
        "    INFERENCE_ROOT,",
        "    inference_split=INFERENCE_SPLIT,",
        ")",
        "K06_EXECUTION_TIMINGS['inference'] = float(time.perf_counter() - _inference_start)",
        "_inf = K06_INFERENCE_RESULT",
        "_ens = _inf.ensemble_predictions",
        "_inference_summary = {",
        "    'inference_patients': int(len(_ens)),",
        "    'ensemble_prediction_stats': _array_stats(_ens),",
        "    'component_raw_stats': {_cid: {'min': float(min(_inf.component_raw_predictions[_cid])), 'max': float(max(_inf.component_raw_predictions[_cid]))} for _cid in K06_COMPONENT_ORDER},",
        "    'component_n07_stats': {_cid: {'min': float(min(_inf.component_normalized_or_n07_scores[_cid])), 'max': float(max(_inf.component_normalized_or_n07_scores[_cid]))} for _cid in K06_COMPONENT_ORDER},",
        "    'finite_predictions': bool(np.isfinite(_ens).all()),",
        "    'validation_summary': dict(_inf.validation_summary),",
        "    'inference_wall_seconds': K06_EXECUTION_TIMINGS['inference'],",
        "}",
        "print('K06_INFERENCE_SUMMARY ' + json.dumps(_inference_summary, sort_keys=True))",
    ]
    return "\n".join(lines) + "\n"


def _build_ensemble_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import numpy as np",
        "K06_TREATMENT_NEUTRALITY_AUDIT = verify_k06_treatment_neutrality_runtime(",
        "    K06_TRAINING_ARTIFACT,",
        "    K06_INFERENCE_SOURCES,",
        ")",
        "if K06_TREATMENT_NEUTRALITY_AUDIT.get('status') != 'PASS':",
        "    raise RuntimeError('K06 treatment-neutrality runtime verification failed')",
        "_inf = K06_INFERENCE_RESULT",
        "_a_norm = _inf.component_normalized_or_n07_scores['component_a_aft_neutral']",
        "_b_norm = _inf.component_normalized_or_n07_scores['component_b_xgbcox_burden_neutral']",
        "_c_raw = _inf.component_raw_predictions['component_c_projected_pairwise_rank_neutral']",
        "_ens = _inf.ensemble_predictions",
        "_n07_residual = float(np.max(np.abs((_a_norm + _b_norm + _c_raw) / 3.0 - _ens))) if len(_ens) else 0.0",
        "if _n07_residual > 1e-12 or not bool(np.isfinite(_ens).all()):",
        "    raise RuntimeError('K06 N07 aggregation arithmetic or finite check failed')",
        "K06_ENSEMBLE_AUDIT = {",
        "    'n07_formula': '(A_training_reference_ecdf + B_training_reference_ecdf + C_raw_risk) / 3',",
        "    'n07_max_abs_residual': _n07_residual,",
        "    'unclipped_negative_fraction': float(np.mean(_ens < 0.0)),",
        "    'unclipped_greater_than_one_fraction': float(np.mean(_ens > 1.0)),",
        "    'component_c_normalized': False,",
        "    'component_c_equals_raw_score': bool(np.array_equal(_c_raw, _inf.component_normalized_or_n07_scores['component_c_projected_pairwise_rank_neutral'])),",
        "    'treatment_neutrality_audit_status': K06_TREATMENT_NEUTRALITY_AUDIT.get('status'),",
        "    'treatment_perturbation_max_abs_diff': K06_TREATMENT_NEUTRALITY_AUDIT.get('inference_perturbation_max_abs_diff'),",
        "}",
        "print('K06_ENSEMBLE_AUDIT ' + json.dumps(K06_ENSEMBLE_AUDIT, sort_keys=True))",
        "print('K06_TREATMENT_NEUTRALITY_VERIFIED all_training_and_inference_neutrality_checks_passed=true')",
        "print('K06_INFERENCE_COMPLETE inference_patients=' + str(len(_ens)) + ' finite=' + str(bool(np.isfinite(_ens).all())) + ' wall_seconds=' + str(round(K06_EXECUTION_TIMINGS['inference'], 3)))",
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
        "K06_SAMPLE_SUBMISSION_SUMMARY = validate_sample_submission_alignment(",
        "    INFERENCE_ROOT,",
        "    list(K06_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K06_SUBMISSION_WRITTEN_PATH = write_submission_csv(",
        "    K06_INFERENCE_RESULT.submission,",
        "    SUBMISSION_PATH,",
        "    expected_ids=list(K06_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K06_SUBMISSION_SUMMARY = validate_submission_file(",
        "    K06_SUBMISSION_WRITTEN_PATH,",
        "    expected_ids=list(K06_INFERENCE_RESULT.original_order_ids),",
        ")",
        "K06_EXECUTION_TIMINGS['submission_validation'] = float(time.perf_counter() - _submission_start)",
        "print('K06_SUBMISSION_SUMMARY ' + json.dumps({",
        "    'submission_path': str(K06_SUBMISSION_WRITTEN_PATH),",
        "    'submission_validation': dict(K06_SUBMISSION_SUMMARY),",
        "    'sample_submission_alignment': dict(K06_SAMPLE_SUBMISSION_SUMMARY),",
        "    'submission_wall_seconds': K06_EXECUTION_TIMINGS['submission_validation'],",
        "}, sort_keys=True))",
        "print('K06_SUBMISSION_VALIDATED path=' + str(K06_SUBMISSION_WRITTEN_PATH))",
    ]
    return "\n".join(lines) + "\n"
def _build_summary_cell() -> str:
    lines = [
        "from __future__ import annotations",
        "",
        "import json",
        "import time",
        "K06_RUN_RESULT = K06RunResult(",
        "    training=K06_TRAINING_ARTIFACT,",
        "    inference=K06_INFERENCE_RESULT,",
        "    submission_path=str(K06_SUBMISSION_WRITTEN_PATH),",
        "    submission_summary=dict(K06_SUBMISSION_SUMMARY),",
        "    sample_submission_summary=dict(K06_SAMPLE_SUBMISSION_SUMMARY),",
        ")",
        "K06_EXECUTION_TIMINGS['total_pipeline_wall_seconds'] = float(time.perf_counter() - _K06_PIPELINE_START_TIME)",
        "_aggregate_summary = aggregate_k06_run_summary(K06_RUN_RESULT, runtime_verification=K06_RUNTIME_VERIFICATION)",
        "_aggregate_summary['execution_timings'] = dict(K06_EXECUTION_TIMINGS)",
        "_aggregate_summary['runtime_profile_id'] = K06_RUNTIME_VERIFICATION['runtime_profile_id']",
        "_aggregate_summary['native_runtime_verification_status'] = K06_RUNTIME_VERIFICATION['status']",
        "_aggregate_summary['python_version'] = K06_RUNTIME_VERIFICATION['python_version']",
        "_aggregate_summary['imported_module_versions'] = dict(K06_RUNTIME_VERIFICATION['imported_module_versions'])",
        "_aggregate_summary['cpu_backend_verified'] = bool(K06_RUNTIME_VERIFICATION['backend_probe']['cpu_execution_verified'])",
        "_aggregate_summary['scientific_definition_sha256'] = K06_SCIENTIFIC_DEFINITION_SHA256",
        "_aggregate_summary['locked_config_file_sha256'] = _EXPECTED_K06_CONFIG_FILE_SHA256",
        "_aggregate_summary['treatment_neutrality_runtime_audit'] = dict(K06_TREATMENT_NEUTRALITY_AUDIT)",
        "_aggregate_summary['ensemble_audit'] = dict(K06_ENSEMBLE_AUDIT)",
        "_aggregate_summary['verification_markers'] = {",
        "    'K06_RUNTIME_VERIFIED': bool(K06_RUNTIME_VERIFICATION.get('status') == 'PASS'),",
        "    'K06_TRAINING_COMPLETE': bool(K06_TRAINING_ARTIFACT.training_target_counts.get('n_patients') == 1146),",
        "    'K06_TREATMENT_NEUTRALITY_VERIFIED': bool(K06_TREATMENT_NEUTRALITY_AUDIT.get('status') == 'PASS'),",
        "    'K06_INFERENCE_COMPLETE': bool(np.isfinite(K06_INFERENCE_RESULT.ensemble_predictions).all()),",
        "    'K06_SUBMISSION_VALIDATED': bool(K06_SUBMISSION_SUMMARY.get('row_count', 0) == len(K06_INFERENCE_RESULT.original_order_ids)),",
        "}",
        "if not all(_aggregate_summary['verification_markers'].values()):",
        "    raise RuntimeError('K06 required verification markers did not all pass')",
        "print('K06_EXECUTION_SUMMARY ' + json.dumps(_aggregate_summary, indent=2, sort_keys=True))",
        "print('K06_NOTEBOOK_EXECUTION_COMPLETE')",
    ]
    return "\n".join(lines) + "\n"
def _build_owner_notes_markdown() -> str:
    return "\n".join(
        [
            "## Owner manual Kaggle execution notes",
            "",
            "1. **Leave Kaggle Install dependencies completely empty.** Use the native Kaggle CPU runtime without adding, replacing, downgrading or upgrading NumPy, pandas, SciPy, XGBoost or any base library.",
            "2. Kaggle settings: Accelerator **CPU**, Internet **disabled**, external checkpoints/models **none**. Attach competition data at `/kaggle/input/competitions/novartis-breastcancer` with structure identical to local `data/` (`train.csv`, `test.csv`, `train/` and `test/` each with eight supplementary tables). Local verification may set `K06_DATA_ROOT` and optional `K06_INFERENCE_ROOT`, `K06_INFERENCE_SPLIT`, `K06_SUBMISSION_PATH`.",
            "3. Run all cells top-to-bottom fresh. Sections 2-3 print native runtime/dependency diagnostics and verify the embedded locked K06 configuration and runtime profile registry **before training**. Supported automatically selected profiles: `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` (Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1, XGBoost 3.5.0) and `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` (Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, XGBoost 3.4.1). Exactly one compatible XGBoost distribution, module-version checks, required native API checks and CPU `device=cpu`/`tree_method=hist` probes must pass.",
            "4. Confirm stdout contains `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED` and `K06_NOTEBOOK_EXECUTION_COMPLETE`. Training evidence must report 1,146 patients / 606 events / 540 censored, component raw feature counts (A0 26, B2 34, C7 141 neutral), 15 categorical fields, completed/converged components, C7 projection ranks and reference sizes; inference must report finite N07 predictions including exact negative and >1 values without clipping; submission validation must confirm exact `USUBJID,prediction` and dynamic ID alignment.",
            "5. If runtime verification fails, execution stops with actionable diagnostics requesting Architect review. **Do not install or replace packages, modify Kaggle base libraries, alter architecture/features/preprocessing/hyperparameters/normalization or edit predictions.**",
            "6. K06 uses the accepted T02 complete baseline treatment-neutral research winner on all 1,146 labeled registry patients (including the previously consumed 172 confirmation patients). Historical confirmation is not independent evidence and no in-sample concordance is computed; no confirmation rescoring or hidden-test adaptation occurs. K06 is an experimental competitive release only: not an automatic promotion or clinically validated model, no study-dependent routing, and no statistical-superiority or trial-performance claim. K03 remains the immutable historical scientific reference and K04.1a the immutable accepted deployment reference; K05 remains an immutable historical experimental calibration release. Owner submits manually only after reviewing aggregate execution evidence.",
        ]
    )
def build_k06_notebook(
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
    config, config_sha_canonical = load_k06_config(config_file)
    config_raw_text = config_file.read_bytes().decode("utf-8")
    config_file_sha = sha256_file(config_file)
    if config["scientific_definition_sha256"] != K06_SCIENTIFIC_DEFINITION_SHA256:
        raise RuntimeError("K06 embedded scientific definition hash mismatch")

    exported = export_k06_readable_source(root)
    section_titles = {section: title for section, _key, title in K06_NOTEBOOK_SECTIONS}
    section_keys = {section: key for section, key, _title in K06_NOTEBOOK_SECTIONS}

    composer = _NotebookComposer()
    composer.add_markdown("k06-title", _build_title_markdown())

    for section, _key, title in K06_NOTEBOOK_SECTIONS:
        composer.add_markdown(
            f"k06-s{section:02d}-heading",
            _build_section_markdown(section, title),
            section=section,
        )
        if section == 1:
            composer.add_code(
                "k06-s01-imports",
                _build_stdlib_imports_cell(exported),
                section=section,
                role="stdlib_and_third_party_imports",
                description="Standard-library and required native third-party direct imports.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        elif section == 2:
            composer.add_code(
                "k06-s02-diagnostics",
                _build_dependency_diagnostics_cell(),
                section=section,
                role="dependency_availability_and_version_diagnostics",
                description="Informational native dependency diagnostics; no runtime installation.",
            )
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
        elif section == 3:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s03-locked-config",
                _build_config_cell(config_raw_text, config_file_sha),
                section=section,
                role="locked_configuration_and_native_runtime_verification",
                description="Embedded readable locked K06 configuration with SHA-256 verification and strict native-runtime verification before training.",
            )
            composer.add_code(
                "k06-s03-environment",
                _build_environment_cell(),
                section=section,
                role="environment_and_input_root_adapter",
                description="Dynamic Kaggle competition data root resolution with configurable local path overrides.",
            )
        elif section == 13:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s13-training",
                _build_training_cell(),
                section=section,
                role="complete_training_on_1146_labeled_patients",
                description="Fit all K06 components and references on complete 1,146-patient training population using verified native runtime.",
            )
        elif section == 14:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s14-inference",
                _build_inference_cell(),
                section=section,
                role="dynamic_test_inference",
                description="Dynamically load inference cohort and compute component predictions.",
            )
        elif section == 15:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s15-ensemble",
                _build_ensemble_cell(),
                section=section,
                role="treatment_neutrality_and_n07_ensemble_aggregation",
                description="Verify treatment neutrality and final N07 aggregation arithmetic.",
            )
        elif section == 16:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s16-submission",
                _build_submission_cell(),
                section=section,
                role="submission_validation_and_export",
                description="Write and strictly validate submission CSV and dynamic sample alignment.",
            )
        elif section == 17:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
            composer.add_code(
                "k06-s17-summary",
                _build_summary_cell(),
                section=section,
                role="aggregate_execution_diagnostics",
                description="Print aggregate-only execution summary and timings.",
            )
        else:
            _add_exported_section_cells(composer, section, exported.sections.get(section, []))
    composer.add_markdown("k06-owner-notes", _build_owner_notes_markdown())

    validation_scan = validate_readable_notebook_cells(composer.cells)
    notebook = {
        "cells": composer.cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "k06": {
                "schema_version": K06_CONFIG_SCHEMA,
                "pipeline_version": K06_PIPELINE_VERSION,
                "generator_version": K06_NOTEBOOK_GENERATOR_VERSION,
                "source_exporter_version": K06_SOURCE_EXPORTER_VERSION,
                "candidate_id": config["candidate_id"],
                "locked_config_sha256": config_file_sha,
                "code_only": True,
                "contains_patient_data": False,
                "readable_plain_source": True,
                "experimental_release_only": True,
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
    if len(notebook_bytes) > K06_MAX_NOTEBOOK_SIZE_BYTES:
        raise RuntimeError(
            f"K06 notebook serialized UTF-8 size {len(notebook_bytes)} exceeds limit {K06_MAX_NOTEBOOK_SIZE_BYTES}"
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
    for section, key, title in K06_NOTEBOOK_SECTIONS:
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
        "schema_version": K06_NOTEBOOK_SCHEMA,
        "date": REPORT_DATE,
        "starting_repository_commit": K06_STARTING_COMMIT,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": config["candidate_id"],
        "release_identifier": config["release_identifier"],
        "selected_research_candidate": config["selected_research_candidate"],
        "generator_version": K06_NOTEBOOK_GENERATOR_VERSION,
        "source_exporter_version": K06_SOURCE_EXPORTER_VERSION,
        "notebook_path": notebook_file.relative_to(root).as_posix() if notebook_file.is_relative_to(root) else notebook_file.as_posix(),
        "notebook_sha256": sha256_bytes(notebook_bytes),
        "notebook_size_bytes": len(notebook_bytes),
        "notebook_size_limit_bytes": K06_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_preferred_size_bytes": K06_PREFERRED_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": len(notebook_bytes) <= K06_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_below_preferred": len(notebook_bytes) <= K06_PREFERRED_NOTEBOOK_SIZE_BYTES,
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
        "experimental_release_status": "K06_EXPERIMENTAL_COMPETITIVE_RELEASE_ONLY_NO_AUTOMATIC_PROMOTION",
        "historical_references_preserved": {
            "scientific_reference": "K03 ENS_K02_XGBCOX_RANK immutable",
            "deployment_reference": "K04.1a immutable",
            "historical_confirmation_not_independent_for_k06": True,
            "historical_confirmation_reopened": False,
            "k05_experimental_calibration_immutable": True,
        },
        "notebook_sections": section_payload,
        "generated_cells": composer.generated_cells,
        "source_definitions": source_definitions,
        "source_provenance": {
            "starting_repository_commit": K06_STARTING_COMMIT,
            "scientific_starting_checkpoint": config["starting_checkpoint"],
            "source_root": "src",
            "exporter_version": K06_SOURCE_EXPORTER_VERSION,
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
            "local_data_root_override_env": "K06_DATA_ROOT",
            "local_inference_root_override_env": "K06_INFERENCE_ROOT",
            "local_inference_split_override_env": "K06_INFERENCE_SPLIT",
            "local_submission_path_override_env": "K06_SUBMISSION_PATH",
            "test_patient_count_hardcoded": False,
            "patient_identities_hardcoded": False,
            "hidden_test_cohort_size_assumed": False,
            "supplementary_tables_read_dynamically": True,
            "missing_supplementary_table_files_treated_as_empty": True,
            "empty_or_sparse_tables_supported": True,
            "sample_submission_alignment_validated_when_present": True,
            "exact_id_string_preservation": True,
            "output_path": K06_DEFAULT_SUBMISSION_PATH,
            "internet_access_prohibited": True,
        },
        "runtime_dependency_manifest": {
            "native_runtime_first_policy": "kaggle_native_runtime_first",
            "runtime_profile_registry_path": config["deployment"]["runtime_profile_registry_path"],
            "runtime_profile_registry_file_sha256": config["deployment"]["runtime_profile_registry_file_sha256"],
            "runtime_profile_registry_canonical_sha256": config["deployment"]["runtime_profile_registry_canonical_sha256"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "accepted_runtime_profiles": list(config["deployment"]["runtime_profile_registry"]["profiles"]),
            "required_import_modules": list(K06_REQUIRED_RUNTIME_MODULES),
            "required_native_import_checks": list(K06_REQUIRED_NATIVE_IMPORT_CHECKS),
            "kaggle_install_dependencies_required": [],
            "kaggle_install_dependencies_must_remain_empty": True,
            "runtime_dependency_diagnostics_present": True,
            "native_runtime_verified_before_training": True,
            "runtime_dependency_installation_commands_present": False,
            "internet_access_required": False,
            "gpu_required": False,
            "xgboost_cpu_backend": True,
            "failure_action": K06_RUNTIME_FAILURE_ACTION,
        },
    }
    if provenance_path is not None:
        prov_file = Path(provenance_path)
        if not prov_file.is_absolute():
            prov_file = root / prov_file
        prov_file.parent.mkdir(parents=True, exist_ok=True)
        prov_file.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return provenance


def execute_k06_notebook(
    notebook_path: str | Path,
    *,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute K06 notebook code cells in a clean Python namespace and capture stdout."""

    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    if any(cell.get("outputs") for cell in notebook["cells"] if cell.get("cell_type") == "code"):
        raise RuntimeError("K06 notebook is expected to be code-only with no stored outputs")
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
                code = compile(source, f"<k06-notebook-cell-{idx}>", "exec")
                exec(code, namespace)
        if namespace.get("K06_RUN_RESULT") is None:
            raise RuntimeError("Notebook execution did not produce K06_RUN_RESULT")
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
