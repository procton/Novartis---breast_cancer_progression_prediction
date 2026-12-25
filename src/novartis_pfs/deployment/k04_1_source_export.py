"""Readable AST-based source exporter for the K04.1 Kaggle-native notebook.

Reuses the accepted K04/K03 readable source export engine and adds only the
K04.1 runtime-compatibility wrapper definitions. No compressed/encoded payloads
or runtime module reconstruction are used.
"""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping

from novartis_pfs.deployment.k04_source_export import (
    K04_NOTEBOOK_SECTIONS,
    K04_SECTION_ROOTS,
    K04ReadableSourceExport,
    K04SourceExportError,
    _SourceExporter,
    _canonicalize_deduplicate,
)

K04_1_NOTEBOOK_SECTIONS = K04_NOTEBOOK_SECTIONS
K04_1ReadableSourceExport = K04ReadableSourceExport

# Extend accepted K04 export roots with the K04.1 native-runtime compatibility layer.
K04_1_SECTION_ROOTS: dict[int, list[tuple[str, tuple[str, ...]]]] = {
    section: list(entries) for section, entries in K04_SECTION_ROOTS.items()
}
K04_1_SECTION_ROOTS[1].append(
    (
        "novartis_pfs.deployment.k04_1_pipeline",
        (
            "K04_1_CONFIG_SCHEMA",
            "K04_1_PIPELINE_VERSION",
            "K04_1_MILESTONE",
            "K04_1_STARTING_CHECKPOINT",
            "K04_1_RUNTIME_PROFILE_ID",
            "K04_1_RUNTIME_PROFILE_VERSION",
            "K04_1_NATIVE_POLICY_ID",
            "K04_1_NOTEBOOK_PATH",
            "K04_1_DEFAULT_COMPETITION_DATA_ROOT",
            "K04_1_DEFAULT_SUBMISSION_PATH",
            "K04_1_MAX_NOTEBOOK_SIZE_BYTES",
            "K04_1_KAGGLE_INSTALL_DEPENDENCIES",
            "K04_1_REQUIRED_RUNTIME_MODULES",
            "K04_1_OBSERVED_NATIVE_PYTHON_PATCH",
            "K04_1_PYTHON_REQUIREMENT",
            "K04_1_EXPECTED_MODULE_VERSIONS",
            "K04_1_EXPECTED_DISTRIBUTION_VERSIONS",
            "K04_1_XGBOOST_DISTRIBUTION_NAMES",
            "K04_1_XGBOOST_VERSION",
            "K04_1_SCIENTIFIC_DEFINITION_SHA256",
            "K04_1_ORIGINAL_K04_CONFIG_PATH",
            "K04_1_ORIGINAL_K04_CONFIG_SHA256",
            "K04_1_ORIGINAL_K04_CONFIG_CANONICAL_SHA256",
            "K04_1_ORIGINAL_K04_NOTEBOOK_PATH",
            "K04_1_ORIGINAL_K04_NOTEBOOK_SHA256",
            "K04_1_ORIGINAL_K04_PROVENANCE_SHA256",
            "K04_1_ORIGINAL_K04_PARITY_SHA256",
            "K04_1_ORIGINAL_K04_TRAINING_MANIFEST_SHA256",
            "K04_1_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS",
            "K04_1_CROSS_TOLERANCE_SPEARMAN_MIN",
            "K04_1_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE",
            "K04_1_RUNTIME_FAILURE_ACTION",
            "K04_1PipelineError",
            "K04_1RuntimeCompatibilityError",
            "_compact_canonical_json",
            "_runtime_profile_expected_contract",
            "_validate_runtime_profile",
            "load_k04_1_config",
            "inspect_native_environment",
            "_xgboost_cpu_probe",
            "verify_k04_1_native_runtime",
        ),
    )
)
K04_1_SECTION_ROOTS[6].append(
    ("novartis_pfs.deployment.k04_1_pipeline", ("fit_k04_1_full_data_model",))
)
K04_1_SECTION_ROOTS[7].append(
    ("novartis_pfs.deployment.k04_1_pipeline", ("predict_k04_1_inference",))
)
K04_1_SECTION_ROOTS[9].append(
    ("novartis_pfs.pipeline_placeholder", ())
)
K04_1_SECTION_ROOTS[9].pop()
K04_1_SECTION_ROOTS[9].append(
    (
        "novartis_pfs.deployment.k04_1_pipeline",
        ("run_k04_1_calibration", "aggregate_k04_1_run_summary"),
    )
)


def export_k04_1_readable_source(repo_root: str | Path) -> K04ReadableSourceExport:
    """Export the exact readable source closure required by K04 inference."""

    root = Path(repo_root).resolve()
    exporter = _SourceExporter(root)
    root_sections: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for section, entries in K04_1_SECTION_ROOTS.items():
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
