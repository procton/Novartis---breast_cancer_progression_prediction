"""Readable AST-based source exporter for the K06 experimental calibration notebook.

Reuses the accepted K04 readable source export engine and emits only the
authoritative local repository definitions required by the locked K06
experimental three-family calibration pipeline. No compressed payloads,
encoded modules or runtime module reconstruction are used.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import symtable
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.deployment.k04_source_export import (
    K04ReadableSourceExport,
    K04SourceExportError,
    _SPECIAL_GLOBAL_NAMES,
    _SourceExporter,
    _canonicalize_deduplicate,
    _definition_time_names,
)

K06_NOTEBOOK_SECTIONS: tuple[tuple[int, str, str], ...] = (
    (1, "overview", "Competition and architecture overview"),
    (2, "runtime", "Runtime compatibility verification"),
    (3, "configuration", "Locked configuration and input paths"),
    (4, "inputs", "Input schema and temporal eligibility"),
    (5, "clinical-features", "Clinical feature construction"),
    (6, "treatment-neutral", "Treatment-neutral feature contract"),
    (7, "preprocessing", "Preprocessing and categorical geometry"),
    (8, "normalization", "Training-reference normalization"),
    (9, "component-a", "Component A — XGBoost AFT"),
    (10, "component-b", "Component B — XGBoost Cox and toxicity"),
    (11, "component-c", "Component C — Projected pairwise Ridge ranking"),
    (12, "population", "Complete training-population verification"),
    (13, "training", "Full-data training"),
    (14, "inference", "Dynamic test inference"),
    (15, "ensemble", "Ensemble aggregation"),
    (16, "submission", "Submission validation and export"),
    (17, "summary", "Aggregate execution summary"),
)

K06ReadableSourceExport = K04ReadableSourceExport

_P = "novartis_pfs.deployment.k06_pipeline"
K06_SECTION_ROOTS: dict[int, list[tuple[str, tuple[str, ...]]]] = {
    1: [
        (_P, (
            "K06_MILESTONE", "K06_PIPELINE_VERSION", "K06_CANDIDATE_ID", "K06_RELEASE_ID",
            "K06_STARTING_CHECKPOINT", "K06_SELECTED_RESEARCH_CANDIDATE", "K06_ACCEPTED_RESEARCH_STATUS",
            "K06_COMPONENT_ORDER", "K06_COMPONENT_M23_IDS", "K06_NOTEBOOK_PATH",
            "K06_DEFAULT_COMPETITION_DATA_ROOT", "K06_DEFAULT_SUBMISSION_PATH",
            "K06_MAX_NOTEBOOK_SIZE_BYTES", "K06_PREFERRED_NOTEBOOK_SIZE_BYTES",
            "K06_KAGGLE_INSTALL_DEPENDENCIES", "K06_SUBMISSION_COLUMNS",
            "K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS", "K06_DEV_PATIENTS",
            "K06_RUNTIME_FAILURE_ACTION", "K06_COMPACT_NEUTRAL_COLUMNS",
            "K06_TRANSFER_T02_COLUMNS", "K06_CATEGORICAL_T02_FIELDS",
            "K06_EXCLUDED_TREATMENT_LINEAGE", "K06_BURDEN_COLUMNS", "K06_BURDEN_RAW_COLUMNS",
            "K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS", "K06_TRAINING_TOTAL_PATIENTS",
            "K06_TRAINING_EVENTS", "K06_TRAINING_CENSORED", "K06_TRAINING_STUDY_TYPE",
            "K06_MIN_PROGRESSDAY_GT_DAYS", "K06_TRAINING_MEMBERSHIP_SHA256",
            "K06_DEV_MEMBERSHIP_SHA256", "K06_TRAINING_FILE_SHA256",
            "K06_DEVELOPMENT_PARITY_PRIMARY", "K06_SENTINEL_SCENARIOS",
        )),
        ("novartis_pfs.m22.toxicity", ("feature_name_burden",)),
        ("novartis_pfs.m22.config", (
            "VIEW_NAMES", "VIEW_COLUMNS", "VIEW_SLOT_INDICES", "ALL_VIEW_COLUMNS",
            "REQUIRED_RAW_COLUMNS", "T05_SCENARIO",
        )),
        ("novartis_pfs.m21.categorical", ("FIELD_NAMES",)),
        ("novartis_pfs.features.m5_factory", ("M5_MAIN_COLUMNS",)),
        ("novartis_pfs.m29.config", (
            "CATEGORICAL_FAMILY_T", "DIRECT_THERAPY_FEATURES", "T02_REMOVED_TRANSFER", "TREATMENT_ALL",
        )),
        ("novartis_pfs.deployment.k03_pipeline", (
            "K03_COMPONENT_A_PARAMS", "K03_COMPONENT_B_PARAMS", "K03_COMPONENT_C_PARAMS",
            "K03_LOCKED_OFFSET_DAYS",
        )),
    ],
    2: [
        ("novartis_pfs.deployment.k03_pipeline", ("K03PipelineError", "sha256_bytes", "sha256_text")),
        (_P, (
            "K06_REQUIRED_RUNTIME_MODULES", "K06_REQUIRED_NATIVE_IMPORT_CHECKS",
            "K06_RUNTIME_PROFILE_REGISTRY_PATH", "K06_RUNTIME_PROFILE_REGISTRY_FILE_SHA256",
            "K06_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256",
            "K06RuntimeProfileError", "K06PipelineError", "_canonical_json",
            "k06_validate_runtime_profile_registry", "k06_inspect_native_environment",
            "k06_identify_runtime_profile", "k06_native_api_probe", "verify_k06_native_runtime",
        )),
    ],
    3: [
        (_P, (
            "K06_CONFIG_SCHEMA", "K06_CONFIG_VERSION", "K06_CONFIG_FILE_SHA256",
            "K06_CONFIG_CANONICAL_SHA256", "K06_SCIENTIFIC_DEFINITION_SHA256",
            "k06_scientific_payload", "k06_scientific_definition_sha256", "load_k06_config",
        )),
    ],
    4: [
        ("novartis_pfs.data.loader", ("load_table",)),
        ("novartis_pfs.deployment.k03_pipeline", ("sha256_file", "sha256_text")),
        ("novartis_pfs.features.factory", ("LONGITUDINAL_COLUMNS",)),
        ("novartis_pfs.features.m5_factory", (
            "M5FeatureFactoryError", "M5FeatureSources", "M5InferenceSources", "M5_MAIN_COLUMNS",
            "M5_SUPPLEMENTARY_COLUMNS", "_select_columns", "_validate_uid_series",
            "load_m5_feature_sources",
        )),
        ("novartis_pfs.m25r_2.eligibility", (
            "PriorMedEligibilityError", "apply_prior_med_policy", "build_prior_med_block_with_policy",
            "prior_med_temporal_status", "PRIOR_MED_FEATURE_ORDER",
        )),
        ("novartis_pfs.m25r_2.config", ("P3_ID",)),
        (_P, (
            "K06_TOXICITY_ZERO_SUPPORT_COLUMNS", "K06_TOXICITY_REQUIRED_COLUMNS",
            "K06_MAIN_SELECT_COLUMNS", "K06TemporalIntegrityError",
            "_text_series", "_validate_day_column", "_validate_k06_temporal_tables",
            "load_k06_inference_sources", "load_k06_raw_main",
        )),
    ],
    5: [
        ("novartis_pfs.m21.categorical", ("FIELD_NAMES", "RareCategoricalEncoder", "build_categorical_field_frame")),
        ("novartis_pfs.m21.common", ("StandardizedAppendedBlock",)),
        ("novartis_pfs.features.m5_factory", (
            "m5_feature_specs", "build_m5_feature_dataset", "build_m5_inference_features",
        )),
        ("novartis_pfs.modeling.preprocessing_m5", ("M5ClinicalPreprocessor", "M5PreprocessingConfig")),
    ],
    6: [
        (_P, (
            "K06Frames", "_with_transformed_prior", "_drop_treatment_columns",
            "_restrict_toxicity_raw", "build_k06_frames_from_sources", "slice_k06_frames",
        )),
    ],
    7: [
        (_P, (
            "_k06_prep_config", "make_k06_compact_preprocessor", "make_k06_transfer_preprocessor",
            "_matrix_fingerprint", "_preprocessor_fingerprint", "_rare_encoder_fingerprint",
            "_scaler_fingerprint",
        )),
    ],
    8: [
        ("novartis_pfs.modeling.m7_models", ("TrainingReferenceECDF",)),
        (_P, ("_array_fingerprint", "_sorted_reference_fingerprint")),
    ],
    9: [
        (_P, (
            "K06ComponentArtifact", "K06TrainingArtifact", "K06InferenceResult", "K06RunResult",
            "_xgb_model_fingerprint",
        )),
        ("novartis_pfs.modeling.m6_models", ("fit_xgboost_aft_model",)),
        ("novartis_pfs.modeling.types", ("PatientAlignment", "StudyMetadata", "SurvivalTargets")),
        ("novartis_pfs.deployment.k03_pipeline", (
            "K03_COMPONENT_A_PARAMS", "K03_COMPONENT_B_PARAMS", "K03_COMPONENT_C_PARAMS",
            "K03_LOCKED_OFFSET_DAYS",
        )),
    ],
    10: [
        ("novartis_pfs.m22.config", ("B02",)),
        ("novartis_pfs.m22.features", ("make_m22_preprocessor",)),
        ("novartis_pfs.m22.toxicity", (
            "ToxicityRepresentationFactory", "feature_name_burden", "parse_toxicity_raw_main",
        )),
        ("novartis_pfs.modeling.models", ("fit_xgboost_cox_model",)),
        (_P, ("K06_BURDEN_COLUMNS", "K06_BURDEN_RAW_COLUMNS")),
    ],
    11: [
        ("novartis_pfs.m21_1.math_core", ("build_projection_transform",)),
        ("novartis_pfs.modeling.m6_models", ("fit_pairwise_ranking_linear",)),
        (_P, (
            "K06_RANK_ABS_TOL", "K06_RANK_REL_TOL", "K06_PROJECTION_NEAR_THRESHOLDS",
            "K06_RARE_SUPPORT_MIN", "_validate_feature_columns", "_array_fingerprint",
        )),
    ],
    12: [
        (_P, (
            "_verify_k06_training_file_integrity", "_treatment_lineage_from_frames",
        )),
    ],
    13: [
        (_P, ("_fit_k06_from_frames", "fit_k06_frames", "fit_k06_training_artifact", "verify_k06_treatment_neutrality_artifact")),
    ],
    14: [
        (_P, (
            "predict_k06_from_frames", "predict_k06_from_sources", "predict_k06_inference",
            "_perturb_treatment_main_source",
            "verify_k06_treatment_neutrality_runtime",
        )),
        ("novartis_pfs.deployment.k03_pipeline", ("validate_submission_frame",)),
    ],
    15: [
        (_P, ("run_k06_calibration",)),
    ],
    16: [
        ("novartis_pfs.deployment.k03_pipeline", (
            "write_submission_csv", "validate_submission_file", "validate_sample_submission_alignment",
        )),
    ],
    17: [
        (_P, ("aggregate_k06_run_summary",)),
    ],
}

def _k06_free_global_names(source: str) -> set[str]:
    """Free module-global names, excluding Python 3.13 inlined comprehension locals."""
    try:
        table = symtable.symtable(
            "from __future__ import annotations\n" + source,
            "<k06-exported-source>",
            "exec",
        )
    except SyntaxError as exc:
        raise K04SourceExportError(f"Exported source snippet does not parse: {exc}") from exc
    names: set[str] = set()

    def walk(current: symtable.SymbolTable) -> None:
        for symbol in current.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and not symbol.is_local():
                names.add(symbol.get_name())
        for child in current.get_children():
            walk(child)

    walk(table)
    return names


class _K06SourceExporter(_SourceExporter):
    def resolve_node_dependencies(self, node: Any) -> None:
        info = self.module(node.module)
        free_names = _k06_free_global_names(node.source)
        node.free_names = tuple(sorted(free_names))
        node.definition_time_names = tuple(sorted(_definition_time_names(node.source)))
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
                if inner.level > 0 or module_name == "novartis_pfs" or module_name.startswith("novartis_pfs."):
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




def _values_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, (str, int, float, bool, type(None), tuple, list)):
        try:
            return bool(left == right)
        except Exception:
            return False
    if isinstance(left, dict):
        if list(left.keys()) != list(right.keys()):
            return False
        return all(_values_equal(left[k], right[k]) for k in left)
    return False


def _k06_canonicalize_deduplicate(nodes: Mapping[tuple[str, int, int], Any], roots: Mapping[int, list[tuple[str, int, int]]]):
    symbol_owners: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for key, node in nodes.items():
        for name in node.names:
            symbol_owners[name].append(key)
    canonical_map: dict[tuple[str, int, int], tuple[str, int, int]] = {key: key for key in nodes}
    equivalents: dict[tuple[str, int, int], list[tuple[str, int, int]]] = defaultdict(list)
    value_equal_pairs: set[tuple[tuple[str, int, int], tuple[str, int, int]]] = set()
    for symbol_name, keys in sorted(symbol_owners.items()):
        unique_keys = sorted(set(keys))
        if len(unique_keys) <= 1:
            continue
        first = unique_keys[0]
        first_node = nodes[first]
        for other in unique_keys[1:]:
            other_node = nodes[other]
            same_source = (
                other_node.source == first_node.source
                and other_node.names == first_node.names
                and other_node.kind == first_node.kind
            )
            if not same_source:
                if first_node.kind == "constant" and other_node.kind == "constant":
                    try:
                        mod_a = importlib.import_module(first_node.module_name)
                        mod_b = importlib.import_module(other_node.module_name)
                        val_a = getattr(mod_a, first_node.primary_name)
                        val_b = getattr(mod_b, other_node.primary_name)
                        equal_value = _values_equal(val_a, val_b)
                    except Exception:
                        equal_value = False
                    if equal_value:
                        canonical_map[other] = first
                        equivalents[first].append(other)
                        value_equal_pairs.add((first, other))
                        continue
                raise K04SourceExportError(
                    f"Naming collision for symbol {symbol_name!r} between "
                    f"{first_node.source_file}:{first_node.line_start} and "
                    f"{other_node.source_file}:{other_node.line_start} (sources differ and values not proven equal)"
                )
            canonical_map[other] = first
            equivalents[first].append(other)
    canonical_names: dict[str, tuple[str, int, int]] = {}
    for key, canonical in canonical_map.items():
        if key != canonical:
            continue
        for name in nodes[key].names:
            existing = canonical_names.get(name)
            if existing is not None and existing != key:
                raise K04SourceExportError(f"Unresolved naming collision: {name!r}")
            canonical_names[name] = key
    return canonical_map, {k: sorted(v) for k, v in equivalents.items()}, value_equal_pairs

def export_k06_readable_source(repo_root: str | Path) -> K06ReadableSourceExport:
    """Export the exact readable source closure required by K06 calibration inference."""

    root = Path(repo_root).resolve()
    exporter = _K06SourceExporter(root)
    root_sections: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for section, entries in K06_SECTION_ROOTS.items():
        for module_name, symbol_names in entries:
            for symbol_name in symbol_names:
                key = exporter.resolve_local_symbol(module_name, symbol_name)
                root_sections[section].append(key)

    pending: deque[tuple[str, int, int]] = deque()
    queued: set[tuple[str, int, int]] = set()
    for keys in root_sections.values():
        for key in keys:
            if key not in queued:
                queued.add(key)
                pending.append(key)
    all_nodes: dict[tuple[str, int, int], Any] = {}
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

    canonical_map, equivalents, value_equal_pairs = _k06_canonicalize_deduplicate(all_nodes, root_sections)
    canonical_nodes: dict[tuple[str, int, int], Any] = {
        canonical: all_nodes[canonical] for canonical in canonical_map.values()
    }

    explicit_sections: dict[tuple[str, int, int], int] = {}
    explicit_roots: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for section in sorted(root_sections):
        for raw_key in root_sections[section]:
            key = canonical_map[raw_key]
            if key not in explicit_sections:
                explicit_sections[key] = section
                explicit_roots[section].append(key)
            elif explicit_sections[key] != section and section < explicit_sections[key]:
                explicit_roots[explicit_sections[key]].remove(key)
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

    section_nodes: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for key, section in node_sections.items():
        section_nodes[section].append(key)

    def canonical_dependencies(key: tuple[str, int, int]) -> set[tuple[str, int, int]]:
        return {canonical_map[dep] for dep in canonical_nodes[key].dependencies}

    ordered_sections: dict[int, list[Any]] = {}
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
                return
            state[key] = 1
            deps = [dep for dep in canonical_dependencies(key) if dep in same_section]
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
                    dep_raw = exporter.resolve_local_symbol(binding.module, str(binding.imported_name))
                if dep_raw is None:
                    continue
                dep = canonical_map[dep_raw]
                if dep == key:
                    continue
                if dep not in node_sections or (node_sections[dep] > section):
                    raise K04SourceExportError(
                        f"Definition-time dependency {dep} of {key} is in a later section"
                    )
                if node_sections[dep] == section and position.get(dep, 10**9) >= position[key]:
                    raise K04SourceExportError(
                        f"Definition-time dependency {dep} of {key} appears later in section {section}"
                    )
        ordered_sections[section] = [canonical_nodes[k] for k in ordered]

    stdlib_imports: list[str] = []
    third_party_imports: list[str] = []
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    pinned_third_party = {"numpy", "pandas", "scipy", "xgboost"}
    for binding_name, binding in sorted(exporter.external_imports.items()):
        root_module = binding.module.split(".")[0]
        if root_module in pinned_third_party:
            third_party_imports.append(binding.rendered)
        elif root_module in stdlib_names or root_module in {
            "dataclasses", "typing", "pathlib", "collections", "functools", "itertools",
            "copy", "math", "re", "json", "hashlib", "warnings", "os", "sys", "io",
            "contextlib", "importlib", "platform", "tempfile", "traceback", "time",
        }:
            stdlib_imports.append(binding.rendered)
        else:
            raise K04SourceExportError(
                f"Unreviewed external import required by K06 source: {binding.rendered}"
            )

    def group_imports(lines: list[str]) -> list[str]:
        module_imports: set[str] = set()
        from_imports: dict[str, list[str]] = defaultdict(list)
        for line in lines:
            if line.startswith("import "):
                module_imports.add(line)
            elif line.startswith("from "):
                head, tail = line.split(" import ", 1)
                from_imports[head[len("from "):]].append(tail)
            else:
                raise K04SourceExportError(f"Unexpected import line: {line}")
        out: list[str] = []
        out.extend(sorted(module_imports))
        for module in sorted(from_imports):
            out.append(f"from {module} import " + ", ".join(sorted(set(from_imports[module]))))
        return out

    stdlib_imports_g = group_imports(stdlib_imports)
    third_party_imports_g = group_imports(third_party_imports)

    alias_lines: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    alias_manifest: dict[str, str] = {}
    for alias_name, raw_target in sorted(exporter.local_aliases.items()):
        target = canonical_map[raw_target]
        target_node = canonical_nodes[target]
        if alias_name in target_node.names:
            continue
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
                        "reason": (
                            "equal evaluated constant value from different source formatting; canonical emitted once"
                            if (canonical_map[other_key] if other_key in canonical_map else None) in [key] and (key, other_key) in value_equal_pairs or (other_key, key) in value_equal_pairs
                            else "identical source definition; emitted once"
                        ),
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
            source_definitions.append({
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
            })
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
        "stdlib_imports": stdlib_imports_g,
        "third_party_imports": third_party_imports_g,
    }
    return K04ReadableSourceExport(
        sections=sections_payload,
        external_imports=third_party_imports_g,
        stdlib_imports=stdlib_imports_g,
        local_aliases=alias_manifest,
        source_files=selected_files,
        source_definitions=source_definitions,
        deduplicated_definitions=deduplicated_payload,
        summary=summary,
    )
