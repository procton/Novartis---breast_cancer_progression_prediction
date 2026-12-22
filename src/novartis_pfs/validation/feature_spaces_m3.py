"""M3 refinement of the M2 preliminary feature spaces (candidate specifications only)."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping


def build_feature_space_refinement(
    m2_manifest: Mapping[str, Any],
    *,
    source_manifest_path: str = "reports/m2_feature_space_manifest.json",
    source_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    spaces = m2_manifest["candidate_feature_spaces"]
    shared = list(spaces["F_SHARED"])
    registry = list(spaces["F_REGISTRY"])
    harmonized = list(spaces["F_HARMONIZED"])

    core: list[dict[str, Any]] = []
    excluded_from_core: list[dict[str, Any]] = []
    for feature in shared:
        name = str(feature["name"])
        is_record_presence = "record_present" in name or "record-presence" in name
        is_explicit_acquisition = (
            "acquisition" in name.lower() or "observation_count" in name.lower()
        )
        if is_record_presence or is_explicit_acquisition:
            excluded_from_core.append(
                {
                    "name": name,
                    "source_m2_space": "F_SHARED",
                    "acquisition_proxy_risk": feature.get("acquisition_proxy_risk"),
                    "exclusion_reason": (
                        "Explicit record-presence/acquisition-frequency proxy excluded from "
                        "F_SHARED_CORE by default; retained only in F_SHARED_EXTENDED as tagged acquisition information."
                    ),
                }
            )
        else:
            core.append(feature)

    core_names = [str(feature["name"]) for feature in core]
    additional_shared_clinical = [str(item["name"]) for item in excluded_from_core]
    raw_registry = m2_manifest.get("raw_column_registry", {})
    supported_main_acquisition_proxies = sorted(
        name
        for name, record in raw_registry.items()
        if bool(record.get("acquisition_pattern_proxy"))
        and record.get("support_status") == "supported_nonzero"
    )
    longitudinal_acquisition_definitions = [
        "observation record count per modality",
        "distinct observed measurement-day count per modality",
        "first/last observation day and observation span per modality",
        "table-presence flags per modality",
        "blank/missing measurement rate or any-missingness flags",
    ]
    extended_names = (
        core_names
        + additional_shared_clinical
        + supported_main_acquisition_proxies
        + [
            f"longitudinal_proxy:{definition}"
            for definition in longitudinal_acquisition_definitions
        ]
    )

    registry_names = [str(feature["name"]) for feature in registry]
    harmonized_names = [str(feature["name"]) for feature in harmonized]

    source_hash = source_manifest_sha256 or hashlib.sha256(
        str(source_manifest_path).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "m3-feature-space-refinement-v1",
        "status": "preliminary_candidate_specifications_not_implemented",
        "date": "2026-12-22",
        "source_registry": {
            "path": source_manifest_path,
            "schema_version": m2_manifest.get("schema_version"),
            "feature_manifest_version": m2_manifest.get("version"),
            "preserved_unchanged_in_repository": True,
            "source_manifest_sha256": source_hash,
        },
        "scope": {
            "source_domain": "registry training only; no trial outcomes or distributions available",
            "feature_matrix_implemented": False,
            "feature_fitting_or_selection_performed": False,
            "acquisition_proxy_columns_excluded_from_shared_core_by_default": True,
            "empirical_trial_invariance_claimed": False,
        },
        "spaces": {
            "F_SHARED_CORE": {
                "definition": (
                    "Compact training-supported clinically documented candidates expected to be meaningful "
                    "in both domains, excluding explicit acquisition-frequency and record-presence proxies by default."
                ),
                "feature_names": core_names,
                "feature_count": len(core_names),
                "selection_rule": (
                    "M2 F_SHARED entries minus names tagged as explicit record-presence/acquisition-frequency proxies."
                ),
                "excluded_m2_shared_proxy_entries": excluded_from_core,
                "uncertainties": [
                    "Cross-domain transportability has not been empirically demonstrated in trial patients.",
                    "Masked clinical codes remain opaque; no code mapping is inferred.",
                    "Candidate specifications only; no fitted feature matrix exists.",
                ],
            },
            "F_SHARED_EXTENDED": {
                "definition": (
                    "F_SHARED_CORE plus additional shared clinical variables and explicitly tagged acquisition information."
                ),
                "feature_names": extended_names,
                "feature_count": len(extended_names),
                "base_core_feature_names": core_names,
                "additional_shared_clinical_features": additional_shared_clinical,
                "additional_shared_clinical_note": (
                    "Coarse prior-record presence variables are retained only in extended/robustness "
                    "configurations as collection-availability proxies, not in the clean shared core."
                ),
                "acquisition_information": {
                    "main_table_supported_acquisition_proxy_columns": supported_main_acquisition_proxies,
                    "main_table_supported_acquisition_proxy_count": len(
                        supported_main_acquisition_proxies
                    ),
                    "longitudinal_proxy_definitions": longitudinal_acquisition_definitions,
                    "warning": (
                        "Acquisition-frequency, table-presence and missingness indicators may reflect monitoring/"
                        "collection intensity; keep flagged and separately stress-tested, never automatically "
                        "treated as stable clinical predictors."
                    ),
                },
                "uncertainties": [
                    "Acquisition-proxy sensitivity must be evaluated in M4+/M7 with clean-vs-extended comparisons.",
                    "No trial collection-density distribution is estimated from synthetic test placeholders.",
                ],
            },
            "F_REGISTRY": {
                "definition": (
                    "Additional registry-supported variables from the M2 registry, including documented trial-absent "
                    "measurements, sparse masked code slots, collection-dependent counts and acquisition proxies."
                ),
                "feature_names": registry_names,
                "feature_count": len(registry_names),
                "provenance": "M2 F_REGISTRY preserved unchanged; see source manifest for definitions.",
            },
            "F_HARMONIZED": {
                "definition": (
                    "Clinically documented deterministic transformations intended to mitigate collection/encoding "
                    "differences, preserved from M2."
                ),
                "feature_names": harmonized_names,
                "feature_count": len(harmonized_names),
                "provenance": "M2 F_HARMONIZED preserved unchanged; see source manifest for definitions.",
            },
        },
        "preserved_m2_manifest": {
            "candidate_counts": m2_manifest.get("candidate_counts"),
            "raw_column_space_counts": m2_manifest.get("raw_column_space_counts"),
            "structural_incompatibilities_count": len(
                m2_manifest.get("structural_incompatibilities_and_warnings", [])
            ),
        },
        "cross_domain_warning": (
            "Shared features are candidate specifications only; never claim empirical invariance across "
            "registry and trial patients without authorized trial-domain evidence."
        ),
    }
