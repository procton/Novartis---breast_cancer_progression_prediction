"""Readable AST-based source exporter for the K04 Kaggle notebook.

This module keeps the local repository authoritative: the generated notebook is
assembled by exporting the exact source text of only the definitions required by
K04 inference, resolving internal imports and alias bindings during generation.
No compressed payloads, encoded modules or runtime module reconstruction are used.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import symtable
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class K04SourceExportError(RuntimeError):
    """Raised when the readable K04 source export cannot be produced safely."""


# Nine human-readable notebook sections required for every Kaggle deployment.
K04_NOTEBOOK_SECTIONS: tuple[tuple[int, str, str], ...] = (
    (1, "configuration", "Configuration and imports"),
    (2, "data-loading", "Data loading and validation"),
    (3, "feature-engineering", "Feature engineering for three component spaces"),
    (4, "training-population", "Full 1,146-patient training population contract"),
    (5, "preprocessing", "Training-only preprocessing"),
    (6, "model-training", "Three-component full-data model training"),
    (7, "inference", "Dynamic test inference and ECDF normalization"),
    (8, "submission", "Submission generation and validation"),
    (9, "summary", "Aggregate execution summary"),
)

# Explicit section roots. Dependencies of these definitions are discovered from
# the authoritative source ASTs and exported automatically in dependency order.
K04_SECTION_ROOTS: dict[int, tuple[tuple[str, tuple[str, ...]], ...]] = {
    1: (
        (
            "novartis_pfs.deployment.k04_pipeline",
            (
                "K04_CONFIG_SCHEMA",
                "K04_PIPELINE_VERSION",
                "K04_MILESTONE",
                "K04_STARTING_CHECKPOINT",
                "K04_CANDIDATE_ID",
                "K04_ENSEMBLE_ID",
                "K04_ACCEPTED_K03_CONFIG_PATH",
                "K04_ACCEPTED_K03_CONFIG_SHA256",
                "K04_ACCEPTED_M7_CONFIG_SHA256",
                "K04_SCIENTIFIC_DEFINITION_SHA256",
                "K04_TRAINING_TOTAL_PATIENTS",
                "K04_TRAINING_EVENTS",
                "K04_TRAINING_CENSORED",
                "K04_STUDY_TYPE",
                "K04_MIN_PROGRESSDAY_GT_DAYS",
                "K04_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS",
                "K04_TRAINING_MEMBERSHIP_SHA256",
                "K04_TRAINING_FILE_SHA256",
                "K04_EXPECTED_ROLE_REFERENCE",
                "K04_DEFAULT_COMPETITION_DATA_ROOT",
                "K04_DEFAULT_SUBMISSION_PATH",
                "K04_KAGGLE_INSTALL_DEPENDENCIES",
                "K04_REQUIRED_RUNTIME_MODULES",
                "K04_NOTEBOOK_PATH",
                "K04_MAX_NOTEBOOK_SIZE_BYTES",
                "K04PipelineError",
                "SubmissionValidationError",
                "K04ComponentTrainingArtifact",
                "K04TrainingArtifact",
                "K04ComponentInferenceResult",
                "K04InferenceResult",
                "K04RunResult",
                "_canonical_json",
                "_validate_training_population_contract",
                "_scientific_payload",
                "k04_scientific_definition_sha256",
                "load_k04_config",
            ),
        ),
    ),
    2: (
        ("novartis_pfs.data.loader", ("load_table",)),
        (
            "novartis_pfs.modeling.types",
            (
                "ModelingDataError",
                "SurvivalTargets",
                "PatientAlignment",
                "StudyMetadata",
                "FeatureDataset",
                "FoldPartition",
            ),
        ),
        (
            "novartis_pfs.validation.isolation",
            ("LeakageError", "assert_no_forbidden_feature_columns"),
        ),
        (
            "novartis_pfs.features.m5_factory",
            (
                "M5FeatureFactoryError",
                "M5SharedFeatureSources",
                "M5FeatureSources",
                "M5InferenceSources",
                "InferenceFeatureMatrix",
                "load_m5_feature_sources",
            ),
        ),
        (
            "novartis_pfs.deployment.k04_pipeline",
            ("load_k04_inference_sources",),
        ),
    ),
    3: (
        (
            "novartis_pfs.features.m5_factory",
            (
                "build_m5_feature_dataset",
                "build_m5_inference_features",
                "m5_feature_specs",
            ),
        ),
        (
            "novartis_pfs.deployment.k03_pipeline",
            ("_build_component_dataset",),
        ),
    ),
    4: (
        (
            "novartis_pfs.deployment.k03_pipeline",
            ("sha256_file", "development_membership_sha256"),
        ),
        (
            "novartis_pfs.deployment.k04_pipeline",
            (
                "training_membership_sha256",
                "verify_k04_training_file_integrity",
            ),
        ),
    ),
    5: (
        (
            "novartis_pfs.validation.isolation",
            ("FoldIsolationGuard", "FoldSafeTransformer"),
        ),
        (
            "novartis_pfs.modeling.preprocessing_m5",
            (
                "M5PreprocessingError",
                "M5PreprocessingConfig",
                "M5ClinicalPreprocessor",
                "GuardedM5Preprocessor",
            ),
        ),
        (
            "novartis_pfs.deployment.k03_pipeline",
            ("_build_preprocessing_config",),
        ),
    ),
    6: (
        (
            "novartis_pfs.modeling.m6_models",
            (
                "M6_MODEL_VERSION",
                "POST_LANDMARK_OFFSET_DAYS",
                "FittedXGBoostAFTModel",
                "FittedPairwiseRankingModel",
                "fit_xgboost_aft_model",
                "fit_pairwise_ranking_linear",
            ),
        ),
        (
            "novartis_pfs.modeling.models",
            ("FittedXGBoostCoxModel", "fit_xgboost_cox_model"),
        ),
        (
            "novartis_pfs.modeling.m7_models",
            ("TrainingReferenceECDF",),
        ),
        (
            "novartis_pfs.deployment.k03_pipeline",
            (
                "_diagnostics_compact",
                "_fit_component_model",
                "_training_reference_summary",
            ),
        ),
        (
            "novartis_pfs.deployment.k04_pipeline",
            ("fit_k04_full_data_model",),
        ),
    ),
    7: (
        (
            "novartis_pfs.deployment.k03_pipeline",
            ("_validate_component_inference_frame",),
        ),
        (
            "novartis_pfs.deployment.k04_pipeline",
            ("predict_k04_inference",),
        ),
    ),
    8: (
        (
            "novartis_pfs.deployment.k03_pipeline",
            (
                "_validate_numeric_predictions",
                "validate_submission_frame",
                "write_submission_csv",
                "validate_submission_file",
                "validate_sample_submission_alignment",
            ),
        ),
    ),
    9: (
        (
            "novartis_pfs.deployment.k04_pipeline",
            ("run_k04_calibration", "aggregate_k04_run_summary"),
        ),
    ),
}

_SPECIAL_GLOBAL_NAMES = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__loader__",
        "__builtins__",
    }
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class _ImportBinding:
    kind: str  # local_from | external_module | external_from | local_module
    module: str
    imported_name: str | None
    binding_name: str
    rendered: str


@dataclass
class _ModuleInfo:
    name: str
    file_path: Path
    relative_path: str
    source_text: str
    file_sha256: str
    tree: ast.Module
    definitions: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    imports: dict[str, _ImportBinding] = field(default_factory=dict)
    nodes: dict[tuple[str, int, int], "_SourceNode"] = field(default_factory=dict)

    def snippet(self, node: ast.AST) -> str:
        start, end = _node_line_range(node)
        lines = self.source_text.splitlines()
        return "\n".join(lines[start - 1 : end])


@dataclass
class _SourceNode:
    key: tuple[str, int, int]
    module: str
    names: tuple[str, ...]
    kind: str
    source_file: str
    module_name: str
    line_start: int
    line_end: int
    source: str
    source_sha256: str
    source_file_sha256: str
    free_names: tuple[str, ...]
    definition_time_names: tuple[str, ...]
    dependencies: set[tuple[str, int, int]] = field(default_factory=set)

    @property
    def primary_name(self) -> str:
        return self.names[0]


def _module_file_map(src_root: Path) -> dict[str, Path]:
    module_files: dict[str, Path] = {}
    for path in sorted(src_root.rglob("*.py")):
        rel_parts = list(path.relative_to(src_root).parts)
        if rel_parts[-1] == "__init__.py":
            parts = rel_parts[:-1]
        else:
            parts = [*rel_parts[:-1], rel_parts[-1][:-3]]
        name = ".".join(parts)
        if not name:
            continue
        if name in module_files:
            raise K04SourceExportError(f"Duplicate module name while indexing source: {name}")
        module_files[name] = path
    return module_files


def _resolve_relative_module(module_name: str, is_package_init: bool, module: str | None, level: int) -> str:
    if not level:
        if not module:
            raise K04SourceExportError("Top-level ImportFrom without module name")
        return module
    parts = module_name.split(".")
    if not is_package_init:
        parts = parts[:-1]
    if level > 1:
        if level - 1 >= len(parts):
            raise K04SourceExportError(
                f"Relative import level {level} exceeds module depth for {module_name}"
            )
        parts = parts[: -(level - 1)]
    if module:
        parts = [*parts, *module.split(".")]
    resolved = ".".join(parts)
    if not resolved:
        raise K04SourceExportError(f"Could not resolve relative import in {module_name}")
    return resolved


def _is_future_import(node: ast.ImportFrom) -> bool:
    return node.level == 0 and node.module == "__future__"


def _node_line_range(node: ast.AST) -> tuple[int, int]:
    start = getattr(node, "lineno", 0)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for decorator in node.decorator_list:
            start = min(start, decorator.lineno)
    end = getattr(node, "end_lineno", start)
    return start, end


def _build_module_info(
    module_name: str,
    file_path: Path,
    repo_root: Path,
) -> _ModuleInfo:
    source_text = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=file_path.as_posix())
    is_init = file_path.name == "__init__.py"
    info = _ModuleInfo(
        name=module_name,
        file_path=file_path,
        relative_path=file_path.relative_to(repo_root).as_posix(),
        source_text=source_text,
        file_sha256=_sha256_bytes(file_path.read_bytes()),
        tree=tree,
    )
    seen_names: dict[str, tuple[str, int, int]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = (module_name, node.lineno, node.col_offset)
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            source = info.snippet(node)
            line_start, line_end = _node_line_range(node)
            src_node = _SourceNode(
                key=key,
                module=module_name,
                names=(node.name,),
                kind=kind,
                source_file=info.relative_path,
                module_name=module_name,
                line_start=line_start,
                line_end=line_end,
                source=source,
                source_sha256=_sha256_bytes(source.encode("utf-8")),
                source_file_sha256=info.file_sha256,
                free_names=(),
                definition_time_names=(),
            )
            info.nodes[key] = src_node
            if node.name in info.definitions:
                raise K04SourceExportError(
                    f"Duplicate top-level definition {module_name}:{node.name}"
                )
            info.definitions[node.name] = key
            seen_names[node.name] = key
        elif isinstance(node, ast.Assign):
            target_names: list[str] = []
            for target in node.targets:
                if isinstance(target, ast.Name):
                    target_names.append(target.id)
                else:
                    raise K04SourceExportError(
                        f"Unsupported top-level assignment target in {module_name}:{node.lineno}"
                    )
            if not target_names:
                continue
            key = (module_name, node.lineno, node.col_offset)
            source = info.snippet(node)
            src_node = _SourceNode(
                key=key,
                module=module_name,
                names=tuple(target_names),
                kind="constant",
                source_file=info.relative_path,
                module_name=module_name,
                line_start=node.lineno,
                line_end=node.end_lineno or node.lineno,
                source=source,
                source_sha256=_sha256_bytes(source.encode("utf-8")),
                source_file_sha256=info.file_sha256,
                free_names=(),
                definition_time_names=(),
            )
            info.nodes[key] = src_node
            for target_name in target_names:
                if target_name in info.definitions:
                    raise K04SourceExportError(
                        f"Duplicate top-level definition {module_name}:{target_name}"
                    )
                info.definitions[target_name] = key
                seen_names[target_name] = key
        elif isinstance(node, ast.AnnAssign):
            if not isinstance(node.target, ast.Name):
                continue
            target_name = node.target.id
            key = (module_name, node.lineno, node.col_offset)
            source = info.snippet(node)
            src_node = _SourceNode(
                key=key,
                module=module_name,
                names=(target_name,),
                kind="constant",
                source_file=info.relative_path,
                module_name=module_name,
                line_start=node.lineno,
                line_end=node.end_lineno or node.lineno,
                source=source,
                source_sha256=_sha256_bytes(source.encode("utf-8")),
                source_file_sha256=info.file_sha256,
                free_names=(),
                definition_time_names=(),
            )
            info.nodes[key] = src_node
            if target_name in info.definitions:
                raise K04SourceExportError(
                    f"Duplicate top-level definition {module_name}:{target_name}"
                )
            info.definitions[target_name] = key
            seen_names[target_name] = key
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    binding_name = alias.asname
                    rendered = f"import {alias.name} as {alias.asname}"
                else:
                    binding_name = alias.name.split(".")[0]
                    rendered = f"import {alias.name}"
                if alias.name.startswith("novartis_pfs"):
                    kind = "local_module"
                else:
                    kind = "external_module"
                binding = _ImportBinding(
                    kind=kind,
                    module=alias.name,
                    imported_name=None,
                    binding_name=binding_name,
                    rendered=rendered,
                )
                _register_import(info, binding)
        elif isinstance(node, ast.ImportFrom):
            if _is_future_import(node):
                continue
            target_module = _resolve_relative_module(
                module_name, is_init, node.module, node.level
            )
            for alias in node.names:
                if alias.name == "*":
                    raise K04SourceExportError(
                        f"Wildcard import is not supported in {module_name}:{node.lineno}"
                    )
                binding_name = alias.asname or alias.name
                rendered = (
                    f"from {target_module} import {alias.name} as {alias.asname}"
                    if alias.asname
                    else f"from {target_module} import {alias.name}"
                )
                if target_module.startswith("novartis_pfs"):
                    kind = "local_from"
                else:
                    kind = "external_from"
                binding = _ImportBinding(
                    kind=kind,
                    module=target_module,
                    imported_name=alias.name,
                    binding_name=binding_name,
                    rendered=rendered,
                )
                _register_import(info, binding)
        # Other top-level statements (docstrings, expressions, control flow)
        # are not imported by K04 and therefore are intentionally not exported.
    return info


def _register_import(info: _ModuleInfo, binding: _ImportBinding) -> None:
    existing = info.imports.get(binding.binding_name)
    if existing is not None and existing != binding:
        raise K04SourceExportError(
            f"Conflicting import binding {binding.binding_name!r} in {info.name}"
        )
    info.imports[binding.binding_name] = binding


def _free_global_names(source: str) -> set[str]:
    try:
        table = symtable.symtable(
            "from __future__ import annotations\n" + source,
            "<k04-exported-source>",
            "exec",
        )
    except SyntaxError as exc:
        raise K04SourceExportError(f"Exported source snippet does not parse: {exc}") from exc
    names: set[str] = set()

    def walk(current: symtable.SymbolTable) -> None:
        for symbol in current.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                names.add(symbol.get_name())
        for child in current.get_children():
            walk(child)

    walk(table)
    return names


class _DefinitionTimeNameCollector(ast.NodeVisitor):
    """Collect names evaluated while defining a top-level source node.

    Function/method bodies are deferred and intentionally skipped, while
    decorators, defaults, class bases and class-body expressions are included.
    """

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        # Do not visit the function body: it executes only when called.

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # PEP 563 (future annotations) defers annotation expressions; only a value
        # assignment is evaluated while defining the class or module.
        if node.value is not None:
            self.visit(node.value)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword.value)
        for statement in node.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(statement)
            else:
                self.visit(statement)


def _definition_time_names(source: str) -> set[str]:
    tree = ast.parse("from __future__ import annotations\n" + source)
    collector = _DefinitionTimeNameCollector()
    for node in tree.body:
        collector.visit(node)
    return collector.names


class _SourceExporter:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.src_root = self.repo_root / "src"
        if not self.src_root.is_dir():
            raise K04SourceExportError(f"Source root not found: {self.src_root}")
        self.module_files = _module_file_map(self.src_root)
        self._modules: dict[str, _ModuleInfo] = {}
        self._resolved_local_cache: dict[tuple[str, str], tuple[str, int, int]] = {}
        self.external_imports: dict[str, _ImportBinding] = {}
        self.local_aliases: dict[str, tuple[str, int, int]] = {}
        self.alias_sources: dict[str, tuple[str, str]] = {}

    def module(self, name: str) -> _ModuleInfo:
        if name not in self._modules:
            path = self.module_files.get(name)
            if path is None:
                raise K04SourceExportError(f"Local source module not found: {name}")
            self._modules[name] = _build_module_info(name, path, self.repo_root)
        return self._modules[name]

    def resolve_local_symbol(
        self, module_name: str, symbol_name: str, _seen: set[tuple[str, str]] | None = None
    ) -> tuple[str, int, int]:
        cache_key = (module_name, symbol_name)
        if cache_key in self._resolved_local_cache:
            return self._resolved_local_cache[cache_key]
        if _seen is None:
            _seen = set()
        if cache_key in _seen:
            raise K04SourceExportError(
                f"Cyclic local import resolution for {module_name}:{symbol_name}"
            )
        _seen.add(cache_key)
        info = self.module(module_name)
        if symbol_name in info.definitions:
            key = info.definitions[symbol_name]
            self._resolved_local_cache[cache_key] = key
            return key
        binding = info.imports.get(symbol_name)
        if binding is None:
            raise K04SourceExportError(
                f"Local symbol {symbol_name!r} not defined or imported in {module_name}"
            )
        if binding.kind != "local_from":
            raise K04SourceExportError(
                f"Cannot resolve {module_name}:{symbol_name} from non-local binding "
                f"{binding.kind} ({binding.module})"
            )
        key = self.resolve_local_symbol(binding.module, str(binding.imported_name), _seen)
        self._resolved_local_cache[cache_key] = key
        return key

    def resolve_external_binding(self, info: _ModuleInfo, binding: _ImportBinding) -> None:
        existing = self.external_imports.get(binding.binding_name)
        if existing is not None and existing != binding:
            if (
                existing.kind == binding.kind
                and existing.module == binding.module
                and existing.imported_name == binding.imported_name
            ):
                return
            raise K04SourceExportError(
                "Conflicting external import binding "
                f"{binding.binding_name!r}: {existing.rendered} vs {binding.rendered}"
            )
        self.external_imports[binding.binding_name] = binding

    def resolve_node_dependencies(self, node: _SourceNode) -> None:
        info = self.module(node.module)
        free_names = _free_global_names(node.source)
        node.free_names = tuple(sorted(free_names))
        node.definition_time_names = tuple(sorted(_definition_time_names(node.source)))
        # Guard against local repository imports nested inside exported definitions.
        tree = ast.parse(node.source)
        for inner in ast.walk(tree):
            if isinstance(inner, ast.Import):
                for alias in inner.names:
                    if alias.name == "novartis_pfs" or alias.name.startswith("novartis_pfs."):
                        raise K04SourceExportError(
                            f"Exported definition {info.name}:{node.primary_name} contains "
                            f"a runtime local-project import: {alias.name}"
                        )
            elif isinstance(inner, ast.ImportFrom):
                module_name = inner.module or ""
                if inner.level > 0 or module_name == "novartis_pfs" or module_name.startswith(
                    "novartis_pfs."
                ):
                    raise K04SourceExportError(
                        f"Exported definition {info.name}:{node.primary_name} contains "
                        f"a runtime local-project/relative import (line {inner.lineno})"
                    )
        for name in node.free_names:
            if name in info.definitions:
                dep = info.definitions[name]
                if dep != node.key:
                    node.dependencies.add(dep)
                continue
            binding = info.imports.get(name)
            if binding is None:
                if name in _SPECIAL_GLOBAL_NAMES or hasattr(builtins, name):
                    continue
                raise K04SourceExportError(
                    f"Unresolved global name {name!r} in {info.name}:{node.primary_name}"
                )
            if binding.kind == "local_from":
                dep = self.resolve_local_symbol(binding.module, str(binding.imported_name))
                if dep == node.key:
                    raise K04SourceExportError(
                        f"Definition {info.name}:{node.primary_name} imports itself as {name!r}"
                    )
                node.dependencies.add(dep)
                target_info = self.module(dep[0])
                target_node = target_info.nodes[dep]
                if name not in target_node.names:
                    self._register_alias(name, dep, info.name, binding.module)
            elif binding.kind in {"external_module", "external_from"}:
                self.resolve_external_binding(info, binding)
            elif binding.kind == "local_module":
                raise K04SourceExportError(
                    f"Local module import binding {name!r} in {info.name}:{node.primary_name} "
                    "is not supported by readable source export"
                )
            else:
                raise K04SourceExportError(
                    f"Unsupported import binding kind {binding.kind!r} for {name!r}"
                )

    def _register_alias(
        self, alias_name: str, target_key: tuple[str, int, int], source_module: str, target_module: str
    ) -> None:
        existing = self.local_aliases.get(alias_name)
        if existing is not None and existing != target_key:
            raise K04SourceExportError(
                f"Conflicting local import alias {alias_name!r} across exported definitions"
            )
        self.local_aliases[alias_name] = target_key
        self.alias_sources.setdefault(alias_name, (source_module, target_module))


@dataclass
class K04ReadableSourceExport:
    """Result of exporting readable authoritative definitions for K04."""

    sections: dict[int, list[dict[str, Any]]]
    external_imports: list[str]
    stdlib_imports: list[str]
    local_aliases: dict[str, str]
    source_files: dict[str, dict[str, Any]]
    source_definitions: list[dict[str, Any]]
    deduplicated_definitions: list[dict[str, Any]]
    summary: dict[str, Any]


def _canonicalize_deduplicate(
    nodes: dict[tuple[str, int, int], _SourceNode],
    roots: Mapping[int, list[tuple[str, int, int]]],
) -> tuple[
    dict[tuple[str, int, int], tuple[str, int, int]],
    dict[tuple[str, int, int], list[tuple[str, int, int]]],
]:
    symbol_owners: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for key, node in nodes.items():
        for name in node.names:
            symbol_owners[name].append(key)
    canonical_map: dict[tuple[str, int, int], tuple[str, int, int]] = {
        key: key for key in nodes
    }
    equivalents: dict[tuple[str, int, int], list[tuple[str, int, int]]] = defaultdict(list)
    for symbol_name, keys in sorted(symbol_owners.items()):
        unique_keys = sorted(set(keys))
        if len(unique_keys) <= 1:
            continue
        first = unique_keys[0]
        first_node = nodes[first]
        for other in unique_keys[1:]:
            other_node = nodes[other]
            if (
                other_node.source != first_node.source
                or other_node.names != first_node.names
                or other_node.kind != first_node.kind
            ):
                raise K04SourceExportError(
                    f"Naming collision for symbol {symbol_name!r} between "
                    f"{first_node.source_file}:{first_node.line_start} and "
                    f"{other_node.source_file}:{other_node.line_start} (sources differ)"
                )
            canonical_map[other] = first
            equivalents[first].append(other)
    # Ensure alias names do not collide with canonical definitions of a different node.
    canonical_names: dict[str, tuple[str, int, int]] = {}
    for key, canonical in canonical_map.items():
        if key != canonical:
            continue
        for name in nodes[key].names:
            existing = canonical_names.get(name)
            if existing is not None and existing != key:
                raise K04SourceExportError(f"Unresolved naming collision: {name!r}")
            canonical_names[name] = key
    return canonical_map, {k: sorted(v) for k, v in equivalents.items()}


def export_k04_readable_source(repo_root: str | Path) -> K04ReadableSourceExport:
    """Export the exact readable source closure required by K04 inference."""

    root = Path(repo_root).resolve()
    exporter = _SourceExporter(root)
    root_sections: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for section, entries in K04_SECTION_ROOTS.items():
        for module_name, symbol_names in entries:
            for symbol_name in symbol_names:
                key = exporter.resolve_local_symbol(module_name, symbol_name)
                root_sections[section].append(key)

    # Discover the transitive Python global-name closure.
    pending: deque[tuple[str, int, int]] = deque()
    queued: set[tuple[str, int, int]] = set()
    for keys in root_sections.values():
        for key in keys:
            if key not in queued:
                queued.add(key)
                pending.append(key)
    all_nodes: dict[tuple[str, int, int], _SourceNode] = {}
    while pending:
        key = pending.popleft()
        info = exporter.module(key[0])
        node = info.nodes.get(key)
        if node is None:
            raise K04SourceExportError(f"Missing exported source node {key}")
        all_nodes[key] = node
        exporter.resolve_node_dependencies(node)
        for dep in sorted(node.dependencies):
            if dep not in queued:
                queued.add(dep)
                pending.append(dep)

    canonical_map, equivalents = _canonicalize_deduplicate(all_nodes, root_sections)
    canonical_nodes: dict[tuple[str, int, int], _SourceNode] = {}
    for key, canonical in canonical_map.items():
        canonical_nodes[canonical] = all_nodes[canonical]

    # Canonical root assignments; deduplicate repeated root keys.
    explicit_sections: dict[tuple[str, int, int], int] = {}
    explicit_roots: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for section in sorted(root_sections):
        for raw_key in root_sections[section]:
            key = canonical_map[raw_key]
            if key not in explicit_sections:
                explicit_sections[key] = section
                explicit_roots[section].append(key)
            elif explicit_sections[key] != section:
                # A root needed by multiple sections is defined in the earliest one.
                existing_section = explicit_sections[key]
                if section < existing_section:
                    explicit_roots[existing_section].remove(key)
                    explicit_sections[key] = section
                    explicit_roots[section].append(key)

    node_sections: dict[tuple[str, int, int], int] = dict(explicit_sections)
    for section in sorted(explicit_roots):
        queue: deque[tuple[str, int, int]] = deque(explicit_roots[section])
        while queue:
            key = queue.popleft()
            node = canonical_nodes[key]
            for raw_dep in sorted(node.dependencies):
                dep = canonical_map[raw_dep]
                if dep not in node_sections:
                    node_sections[dep] = node_sections[key]
                    queue.append(dep)
    missing_sections = sorted(set(canonical_nodes) - set(node_sections))
    if missing_sections:
        raise K04SourceExportError(
            f"Exported source definitions missing section assignment: {missing_sections[:5]}"
        )

    # Group per section and determine deterministic dependency order within each.
    section_nodes: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for key, section in node_sections.items():
        section_nodes[section].append(key)

    def canonical_dependencies(key: tuple[str, int, int]) -> set[tuple[str, int, int]]:
        return {canonical_map[dep] for dep in canonical_nodes[key].dependencies}

    ordered_sections: dict[int, list[_SourceNode]] = {}
    for section in sorted(section_nodes):
        keys = sorted(
            section_nodes[section],
            key=lambda k: (
                canonical_nodes[k].source_file,
                canonical_nodes[k].line_start,
                canonical_nodes[k].primary_name,
            ),
        )
        same_section = set(keys)
        ordered: list[tuple[str, int, int]] = []
        state: dict[tuple[str, int, int], int] = {}

        def visit(key: tuple[str, int, int]) -> None:
            mark = state.get(key)
            if mark == 2:
                return
            if mark == 1:
                return  # cycle broken deterministically; verified afterwards
            state[key] = 1
            deps = [
                dep for dep in canonical_dependencies(key) if dep in same_section
            ]
            deps.sort(
                key=lambda k: (
                    canonical_nodes[k].source_file,
                    canonical_nodes[k].line_start,
                    canonical_nodes[k].primary_name,
                )
            )
            for dep in deps:
                if dep != key:
                    visit(dep)
            state[key] = 2
            ordered.append(key)

        for key in keys:
            visit(key)

        # Verify every definition-time dependency is defined earlier in this section
        # or in an earlier section (or is external/builtin).
        position = {key: idx for idx, key in enumerate(ordered)}
        for key in ordered:
            node = canonical_nodes[key]
            for name in node.definition_time_names:
                dep_raw: tuple[str, int, int] | None = None
                info = exporter.module(node.module)
                if name in info.definitions:
                    dep_raw = info.definitions[name]
                elif name in info.imports and info.imports[name].kind == "local_from":
                    binding = info.imports[name]
                    dep_raw = exporter.resolve_local_symbol(
                        binding.module, str(binding.imported_name)
                    )
                if dep_raw is None:
                    continue
                dep = canonical_map[dep_raw]
                if dep == key:
                    continue
                if dep not in node_sections or dep not in ordered_sections and node_sections[dep] > section:
                    raise K04SourceExportError(
                        f"Definition-time dependency {dep} of {key} is in a later section"
                    )
                if node_sections[dep] == section and position.get(dep, 10**9) >= position[key]:
                    raise K04SourceExportError(
                        f"Definition-time dependency {dep} of {key} appears later in section {section}"
                    )
        ordered_sections[section] = [canonical_nodes[k] for k in ordered]

    # Validate and classify external imports used by exported definitions.
    stdlib_imports: list[str] = []
    third_party_imports: list[str] = []
    stdlib_names = set(getattr(__import__("sys"), "stdlib_module_names", ()))
    external_bindings = dict(exporter.external_imports)
    # Crash/import-free classification: runtime dependencies are only the four
    # pinned packages plus stdlib; unknown external imports require explicit review.
    pinned_third_party = {"numpy", "pandas", "scipy", "xgboost"}
    for binding_name, binding in sorted(external_bindings.items()):
        root_module = binding.module.split(".")[0]
        if root_module in pinned_third_party:
            third_party_imports.append(binding.rendered)
        elif root_module in stdlib_names or root_module in {
            "dataclasses",
            "typing",
            "pathlib",
            "collections",
            "functools",
            "itertools",
            "copy",
            "math",
            "re",
            "json",
            "hashlib",
            "warnings",
            "os",
            "sys",
        }:
            stdlib_imports.append(binding.rendered)
        else:
            raise K04SourceExportError(
                f"Unreviewed external import required by K04 source: {binding.rendered}"
            )
    # Group external from-imports of the same module for readable imports.
    def group_imports(lines: Iterable[str]) -> list[str]:
        module_imports: set[str] = set()
        from_imports: dict[str, list[str]] = defaultdict(list)
        for line in lines:
            if line.startswith("import "):
                module_imports.add(line)
            elif line.startswith("from "):
                head, tail = line.split(" import ", 1)
                module = head[len("from ") :]
                from_imports[module].append(tail)
            else:
                raise K04SourceExportError(f"Unexpected import line: {line}")
        assert_lines: list[str] = []
        for line in sorted(module_imports):
            assert_lines.append(line)
        for module in sorted(from_imports):
            items = sorted(set(from_imports[module]))
            assert_lines.append(f"from {module} import " + ", ".join(items))
        return assert_lines

    stdlib_imports = group_imports(stdlib_imports)
    third_party_imports = group_imports(third_party_imports)

    # Verify local alias targets and gather human-readable alias assignments.
    alias_lines: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    alias_manifest: dict[str, str] = {}
    for alias_name, raw_target in sorted(exporter.local_aliases.items()):
        target = canonical_map[raw_target]
        target_node = canonical_nodes[target]
        if alias_name in target_node.names:
            continue
        # Ensure alias does not overwrite a different canonical definition.
        for key in canonical_nodes:
            node = canonical_nodes[key]
            if key != target and alias_name in node.names:
                raise K04SourceExportError(
                    f"Local alias {alias_name!r} collides with definition {node.source_file}:{node.primary_name}"
                )
        alias_lines[target].append(f"{alias_name} = {target_node.primary_name}")
        alias_manifest[alias_name] = target_node.primary_name

    selected_files: dict[str, dict[str, Any]] = {}
    for info in exporter._modules.values():
        if any(node.source_file == info.relative_path for node in canonical_nodes.values()):
            selected_files[info.relative_path] = {
                "sha256": info.file_sha256,
                "size_bytes": info.file_path.stat().st_size,
                "module": info.name,
            }

    sections_payload: dict[int, list[dict[str, Any]]] = {}
    source_definitions: list[dict[str, Any]] = []
    deduplicated_payload: list[dict[str, Any]] = []
    for section in sorted(ordered_sections):
        entries: list[dict[str, Any]] = []
        for node in ordered_sections[section]:
            key = node.key
            aliases = sorted(alias_lines.get(key, []))
            equivalent_nodes = equivalents.get(key, [])
            equivalent_payload = []
            for other_key in equivalent_nodes:
                other = all_nodes[other_key]
                equivalent_payload.append(
                    {
                        "source_file": other.source_file,
                        "source_module": other.module_name,
                        "symbols": list(other.names),
                        "kind": other.kind,
                        "source_line_start": other.line_start,
                        "source_line_end": other.line_end,
                        "source_file_sha256": other.source_file_sha256,
                        "source_definition_sha256": other.source_sha256,
                    }
                )
                deduplicated_payload.append(
                    {
                        "symbols": list(other.names),
                        "source_file": other.source_file,
                        "source_line_start": other.line_start,
                        "source_line_end": other.line_end,
                        "source_definition_sha256": other.source_sha256,
                        "canonical_source_file": node.source_file,
                        "canonical_source_line_start": node.line_start,
                        "canonical_source_line_end": node.line_end,
                        "reason": "identical source definition; emitted once",
                    }
                )
            entry = {
                "key": key,
                "symbols": list(node.names),
                "primary_name": node.primary_name,
                "kind": node.kind,
                "source_file": node.source_file,
                "source_module": node.module_name,
                "source_line_start": node.line_start,
                "source_line_end": node.line_end,
                "source_file_sha256": node.source_file_sha256,
                "source_definition_sha256": node.source_sha256,
                "source": node.source,
                "aliases": aliases,
                "equivalent_source_definitions": equivalent_payload,
                "dependencies": sorted(
                    {
                        canonical_nodes[canonical_map[dep]].primary_name
                        for dep in node.dependencies
                        if canonical_map[dep] != key
                    }
                ),
            }
            entries.append(entry)
            source_definitions.append(
                {
                    "source_file": entry["source_file"],
                    "source_module": entry["source_module"],
                    "symbols": entry["symbols"],
                    "primary_name": entry["primary_name"],
                    "kind": entry["kind"],
                    "source_line_start": entry["source_line_start"],
                    "source_line_end": entry["source_line_end"],
                    "source_file_sha256": entry["source_file_sha256"],
                    "source_definition_sha256": entry["source_definition_sha256"],
                    "equivalent_source_definitions": equivalent_payload,
                }
            )
        sections_payload[section] = entries

    summary = {
        "emitted_definition_count": len(source_definitions),
        "original_definition_count": len(all_nodes),
        "deduplicated_definition_count": len(deduplicated_payload),
        "source_file_count": len(selected_files),
        "section_definition_counts": {
            str(section): len(entries) for section, entries in sorted(sections_payload.items())
        },
        "source_definition_lines": sum(
            entry["source"].count("\n") + 1
            for entries in sections_payload.values()
            for entry in entries
        ),
        "alias_bindings": alias_manifest,
        "stdlib_imports": stdlib_imports,
        "third_party_imports": third_party_imports,
    }
    return K04ReadableSourceExport(
        sections=sections_payload,
        external_imports=third_party_imports,
        stdlib_imports=stdlib_imports,
        local_aliases=alias_manifest,
        source_files=selected_files,
        source_definitions=source_definitions,
        deduplicated_definitions=deduplicated_payload,
        summary=summary,
    )
