"""M7 Stage A domain-shift feature audit and Stage D pseudo-domain definitions."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    BLOCK_ECG,
    BLOCK_ECOG,
    BLOCK_PRIOR_MED,
    BLOCK_PRIOR_RAD,
    BLOCK_PRIOR_SUR,
    BLOCK_VITALS,
    BLOCK_QS1,
    BLOCK_QS2,
    BLOCK_ACQUISITION,
    BLOCK_SAFETY,
    BLOCK_MEDICAL_HISTORY,
    BLOCK_CONCOMITANT_MED,
    BLOCK_CLINICAL_BASELINE,
    BLOCK_CLINICAL_ENHANCEMENTS,
    M5_SPACES,
    M5FeatureSources,
    m5_feature_specs,
)
from novartis_pfs.modeling.contracts import FrozenEvaluationContract
from novartis_pfs.validation.metric import comparable_pair_count

M7_AUDIT_VERSION = "m7-domain-shift-audit-v1"
REPORT_DATE = "2026-12-23"

_LONGITUDINAL_BLOCKS = frozenset(
    {BLOCK_ECOG, BLOCK_VITALS, BLOCK_QS1, BLOCK_QS2, BLOCK_ECG}
)
_PRIOR_BLOCKS = frozenset({BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR})
_EXPLICIT_ACQ_BLOCKS = frozenset(
    {BLOCK_ACQUISITION, BLOCK_SAFETY, BLOCK_MEDICAL_HISTORY, BLOCK_CONCOMITANT_MED}
)
_AUDIT_SPACES = (
    "F_CLINICAL_BASELINE",
    "F_SHARED_CORE_V1",
    "F_CLINICAL_V2",
    "F_LONGITUDINAL_VALUE_V2",
    "F_PRIOR_HISTORY_V1",
    "F_SHARED_TRANSFER_V2",
    "F_ACQUISITION_EXTENDED_V1",
)
_SHORTLIST_CANDIDATES = (
    "K01_ECOG_FIXED",
    "C1_AFT_XGB_ECOG",
    "D_XGB_COX_ECOG_STRONG",
    "B_RANK_LINEAR_TRANSFER",
    "A_ECOG_PRIORMED",
)


def _feature_names_for_space(space_name: str, specs: Mapping[str, Any]) -> list[str]:
    meta = M5_SPACES[space_name]
    names = []
    for block in meta["blocks"]:
        names.extend(
            [name for name, spec in specs.items() if block in spec.blocks]
        )
    # Canonical unique order using manifest space if available.
    return list(dict.fromkeys(names))


def _space_audit(space_name: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    names = list(manifest["spaces"].get(space_name, []))
    feature_lookup = {item["name"]: item for item in manifest["features"]}
    features = [feature_lookup[name] for name in names if name in feature_lookup]
    blocks = list(dict.fromkeys(
        b for f in features for b in f.get("blocks", [])
    ))
    source_tables = sorted({str(f.get("source_table")) for f in features})
    block_counts = {}
    for f in features:
        for b in f.get("blocks", []):
            block_counts[b] = block_counts.get(b, 0) + 1
    prior_count = sum(1 for f in features if set(f.get("blocks", [])) & _PRIOR_BLOCKS)
    long_count = sum(1 for f in features if set(f.get("blocks", [])) & _LONGITUDINAL_BLOCKS)
    baseline_count = sum(
        1
        for f in features
        if set(f.get("blocks", []))
        & {BLOCK_CLINICAL_BASELINE, BLOCK_CLINICAL_ENHANCEMENTS}
    )
    ecog_count = sum(1 for f in features if BLOCK_ECOG in f.get("blocks", []))
    acquisition_count = int(
        sum(1 for f in features if bool(f.get("acquisition_sensitive", False)))
    )
    explicit_acq_count = sum(
        1 for f in features if set(f.get("blocks", [])) & _EXPLICIT_ACQ_BLOCKS
    )
    proxy_classes = {}
    for f in features:
        cls = str(f.get("acquisition_proxy_class", "unknown"))
        proxy_classes[cls] = proxy_classes.get(cls, 0) + 1
    cross_domain = {}
    for f in features:
        cls = str(f.get("cross_domain_applicability", "unknown"))
        cross_domain[cls] = cross_domain.get(cls, 0) + 1
    observation_dependence = (
        "high (longitudinal values depend on observation timing/frequency/availability)"
        if long_count
        else "low_to_moderate (baseline main-table values only)"
    )
    missingness_sensitivity = (
        "high (multiple longitudinal/prior-history sources with record availability)"
        if (long_count + prior_count) > 0
        else "moderate (baseline clinical missingness/unknown codes only)"
    )
    prior_dependence = (
        "high (record presence/absence and summaries depend on prior-history collection)"
        if prior_count
        else "none"
    )
    return {
        "feature_space": space_name,
        "blocks": list(M5_SPACES[space_name]["blocks"]),
        "block_feature_counts": dict(sorted(block_counts.items())),
        "acquisition_restricted": bool(M5_SPACES[space_name]["acquisition_restricted"]),
        "feature_count": len(features),
        "source_tables": source_tables,
        "baseline_or_clinical_enhancement_feature_count": baseline_count,
        "longitudinal_feature_count": long_count,
        "ecog_feature_count": ecog_count,
        "prior_history_feature_count": prior_count,
        "acquisition_sensitive_feature_count": acquisition_count,
        "explicit_acquisition_block_feature_count": explicit_acq_count,
        "acquisition_proxy_class_counts": dict(sorted(proxy_classes.items())),
        "cross_domain_applicability_counts": dict(sorted(cross_domain.items())),
        "documented_cross_domain_applicability": (
            "baseline clinical values are schema-supported across domains; longitudinal values "
            "and prior-history summaries require observation/collection availability; explicit "
            "acquisition proxies are not transferable."
        ),
        "structural_absence_note": (
            "No trial patient records or target-domain distributions are inferred locally. "
            "QRSINTERV/PRINTERV are structurally absent in trial schema and excluded from all M5 spaces; "
            "other trial measurement availability is unknown and cannot be estimated."
        ),
        "observation_frequency_dependence": observation_dependence,
        "missingness_sensitivity": missingness_sensitivity,
        "prior_history_collection_dependence": prior_dependence,
        "supported_clinical_semantics": (
            "Baseline clinical values and documented ECOG/QoL/vital/ECG clinical semantics are supported "
            "by schema definitions; masked treatment codes are never mapped; prior-history absence is "
            "a collection proxy, not confirmed absence."
        ),
        "indirect_acquisition_proxy_risk": (
            "explicit acquisition-sensitive features present"
            if acquisition_count > 0
            else (
                "indirect availability/timing dependence through longitudinal/prior-history summaries; "
                "no explicit acquisition block"
            )
        ),
    }


def _candidate_space_features(
    candidate: Mapping[str, Any], manifest: Mapping[str, Any]
) -> list[str]:
    if candidate.get("feature_space"):
        return list(manifest["spaces"].get(str(candidate["feature_space"]), []))
    blocks = list(candidate.get("blocks") or [])
    if blocks == ["clinical_baseline", "ecog"]:
        return list(manifest["spaces"].get("F_CLINICAL_V2", []))[:0] or [
            name
            for name, f in (
                (item["name"], item)
                for item in manifest["features"]
            )
        ]
    return []


def _candidate_feature_counts(
    candidate: Mapping[str, Any], specs: Mapping[str, Any]
) -> tuple[int, list[str], dict[str, int]]:
    if candidate.get("feature_space"):
        space = str(candidate["feature_space"])
        names = list(
            __import__(
                "novartis_pfs.features.m5_factory", fromlist=["m5_feature_manifest"]
            ).m5_feature_manifest()["spaces"].get(space, [])
        )
    else:
        from novartis_pfs.features.m5_factory import block_feature_order

        names = []
        for block in candidate.get("blocks") or []:
            names.extend(block_feature_order(str(block)))
    features = [specs[name] for name in names if name in specs]
    blocks_counts: dict[str, int] = {}
    for spec in features:
        for b in spec.blocks:
            blocks_counts[b] = blocks_counts.get(b, 0) + 1
    return len(features), names, blocks_counts


def build_domain_shift_audit(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    dev_sources: M5FeatureSources,
    contract: FrozenEvaluationContract,
    manifest_path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    specs = m5_feature_specs()
    space_audits = {
        space: _space_audit(space, manifest) for space in _AUDIT_SPACES
    }
    # Feature-level audit rows for all audited spaces.
    audit_rows: list[dict[str, Any]] = []
    feature_lookup = {item["name"]: item for item in manifest["features"]}
    for space in _AUDIT_SPACES:
        for name in manifest["spaces"].get(space, []):
            item = feature_lookup.get(name)
            spec = specs.get(name)
            if item is None or spec is None:
                continue
            blocks = list(item.get("blocks", []))
            obs_dep = bool(set(blocks) & _LONGITUDINAL_BLOCKS)
            prior_dep = bool(set(blocks) & _PRIOR_BLOCKS)
            audit_rows.append(
                {
                    "feature_space": space,
                    "feature_name": name,
                    "blocks": ";".join(blocks),
                    "source_table": str(item.get("source_table", "")),
                    "source_columns": ";".join(map(str, item.get("source_columns", []))),
                    "raw_kind": str(item.get("raw_kind", "")),
                    "acquisition_sensitive": bool(item.get("acquisition_sensitive", False)),
                    "acquisition_proxy_class": str(item.get("acquisition_proxy_class", "")),
                    "cross_domain_applicability": str(item.get("cross_domain_applicability", "")),
                    "temporal_eligibility": str(item.get("temporal_eligibility", "")),
                    "observation_frequency_dependence": "high" if obs_dep else "low",
                    "missingness_sensitivity": "elevated" if (obs_dep or prior_dep) else "baseline_only",
                    "prior_history_collection_dependence": "high" if prior_dep else "none",
                    "supported_clinical_semantics": str(spec.units_semantics)[:300],
                    "construction": str(item.get("construction", ""))[:400],
                }
            )
    # Candidate-level audit for M7 candidates and M6 shortlist.
    m6_cv = json.loads(Path("reports/m6_cv_results.json").read_text(encoding="utf-8"))
    m6_rob = json.loads(Path("reports/m6_robustness_results.json").read_text(encoding="utf-8"))
    candidate_audit: dict[str, Any] = {}
    for cand in config["candidates"]:
        cid = str(cand["candidate_id"])
        count, names, block_counts = _candidate_feature_counts(cand, specs)
        source_tables = sorted(
            {str(specs[n].source_table) for n in names if n in specs}
        )
        blocks = list(cand.get("blocks") or [])
        if cand.get("feature_space"):
            blocks = list(M5_SPACES[str(cand["feature_space"])]["blocks"])
        prior_count = sum(1 for n in names if n in specs and set(specs[n].blocks) & _PRIOR_BLOCKS)
        long_count = sum(1 for n in names if n in specs and set(specs[n].blocks) & _LONGITUDINAL_BLOCKS)
        ecog_count = sum(1 for n in names if n in specs and BLOCK_ECOG in specs[n].blocks)
        candidate_audit[cid] = {
            "candidate_id": cid,
            "feature_space_or_blocks": (
                cand.get("feature_space") if cand.get("feature_space") else cand.get("blocks")
            ),
            "blocks": blocks,
            "policy": cand.get("policy"),
            "raw_feature_count": int(len(names)),
            "block_feature_counts": dict(sorted(block_counts.items())),
            "source_tables": source_tables,
            "ecog_feature_count": int(ecog_count),
            "longitudinal_feature_count": int(long_count),
            "prior_history_feature_count": int(prior_count),
            "observation_frequency_dependence": "high" if long_count else "low_to_moderate",
            "missingness_sensitivity": "elevated" if (long_count + prior_count) else "moderate",
            "prior_history_collection_dependence": "high" if prior_count else "none",
            "acquisition_restricted": True,
            "explicit_acquisition_features_present": False,
            "documented_cross_domain_applicability": (
                "Compact baseline/ECOG representation is clinically interpretable but ECOG values "
                "depend on assessment timing/availability; transfer representation adds longitudinal "
                "and prior-history blocks with collection dependence; explicit acquisition proxies excluded."
            ),
            "indirect_acquisition_proxy_risk": (
                "moderate: value-focused longitudinal/ECOG summaries depend on observation availability "
                "and prior-history summaries on record presence; no masked-code mapping."
            ),
        }
    shortlist_audit: dict[str, Any] = {}
    for cid in _SHORTLIST_CANDIDATES:
        cv = m6_cv["model_summaries"].get(cid, {})
        rob = m6_rob["stress"].get(cid, {})
        shortlist_audit[cid] = {
            "m6_clean_primary_c_index": (cv.get("summary") or {}).get(
                "primary_mean_outer_fold_c_index"
            ),
            "m6_worst_stressed_c_index": rob.get("worst_stress_primary"),
            "m6_worst_stress_scenario": rob.get("worst_stress_scenario"),
            "m6_feature_space": cv.get("feature_space"),
            "m6_model_kind": cv.get("model_kind"),
            "audit_classification": candidate_audit.get(cid.replace("K01_ECOG_FIXED", "REF_K01_ECOG_CLEAN").replace("C1_AFT_XGB_ECOG", "REF_K02_AFT_ECOG_CLEAN"), {}),
            "review_note": (
                "Reviewed from accepted M6 aggregate evidence; M6 shortlist candidates use "
                "clinical_value_focused compact/transfer representations; ECOG and prior-history "
                "availability remain observation-dependent and are not claimed trial-invariant."
            ),
        }
    # ECOG observation availability audit on frozen development patients only (outcome-independent).
    ecog = dev_sources.supplementary_sources["ECOG"].copy(deep=True)
    ids = [str(v) for v in dev_sources.alignment.patient_ids]
    if "ECOGDAY" not in ecog.columns:
        raise ValueError("ECOG table missing ECOGDAY")
    day = pd.to_numeric(ecog["ECOGDAY"].astype(str).str.strip(), errors="coerce")
    all_ids = set(ids)
    base_ids = set(ecog.loc[day.notna() & (day <= 0), "USUBJID"].astype(str))
    follow_ids = set(
        ecog.loc[day.notna() & (day > 0) & (day <= 99), "USUBJID"].astype(str)
    )
    ecog_audit = {
        "basis": f"frozen development partition only (n={len(ids)}); no outcomes used",
        "total_rows": int(len(ecog)),
        "rows_day_le_0": int((day <= 0).sum()),
        "rows_0_to_99": int(((day > 0) & (day <= 99)).sum()),
        "patients_with_baseline_day_le_0": int(len(base_ids & all_ids)),
        "patients_with_followup_0_to_99": int(len(follow_ids & all_ids)),
        "patients_with_both_baseline_and_followup": int(len((base_ids & follow_ids) & all_ids)),
        "patients_baseline_only": int(len((base_ids - follow_ids) & all_ids)),
        "patients_followup_only": int(len((follow_ids - base_ids) & all_ids)),
        "patients_without_ecog_rows": int(len(all_ids - (base_ids | follow_ids))),
        "availability_conclusion": (
            "ECOG availability is heterogeneous within the registry development partition: baseline records, "
            "follow-up records, baseline-only/follow-up-only and completely absent records all occur. "
            "ECOG-derived features therefore depend on assessment timing/coverage; data do not imply "
            "the trial cohort has more or fewer missing measurements than registry."
        ),
    }
    conclusions = [
        "Clinical baseline and clinical enhancement values are the most clinically stable representations across collection patterns.",
        "ECOG features are clinically meaningful but assessment-timing/frequency and missingness dependent; baseline-only and follow-up-available subsets exist among development patients.",
        "Vitals, QoL and ECG longitudinal summaries depend on observation coverage; explicit acquisition proxies are excluded from restricted transfer spaces.",
        "Prior-history blocks depend on record collection/availability; absence is never confirmed clinical absence.",
        "M7 therefore tests clean vs moderate/strong observation augmentation and a restricted transfer representation rather than assuming trial distributions.",
        "No target-domain distribution is estimated from the six synthetic test placeholders; no masked codes are mapped.",
    ]
    audit = {
        "schema_version": M7_AUDIT_VERSION,
        "date": REPORT_DATE,
        "basis": {
            "development_patients": len(ids),
            "confirmation_partition_accessed_for_audit": False,
            "feature_manifest_path": Path(manifest_path).as_posix(),
            "feature_manifest_version": manifest.get("schema_version"),
            "outcome_use": "none for feature classification and ECOG availability; accepted M6 aggregate references only for shortlist review",
        },
        "feature_space_audit": space_audits,
        "candidate_audit": candidate_audit,
        "m6_shortlist_audit": shortlist_audit,
        "ecog_availability_audit": ecog_audit,
        "feature_dependency_conclusions": conclusions,
        "limitations": [
            "Registry development data cannot directly establish clinical trial feature distributions or performance.",
            "Structural absence is documented only where schema/prior accepted evidence establishes it (QRSINTERV/PRINTERV excluded); other trial availability is unknown.",
            "Audit classifications summarize documented feature semantics and M5 manifest metadata; they are not causal validation.",
        ],
    }
    return audit, audit_rows


def _domain_record(
    *,
    domain: str,
    axis: str,
    rule: str,
    mask: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    minimums: Mapping[str, Any],
) -> dict[str, Any]:
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    events = int((mask & (event == 1)).sum())
    censored = int((mask & (event == 0)).sum())
    pairs = (
        comparable_pair_count(time[mask], event[mask], minimum_event_time=99.0)
        if n > 0
        else 0
    )
    adequate = bool(
        n >= int(minimums["n_patients_min"])
        and events >= int(minimums["events_min"])
        and censored >= int(minimums["censored_min"])
        and pairs >= int(minimums["comparable_pairs_min"])
    )
    return {
        "domain": domain,
        "axis": axis,
        "rule": rule,
        "n_patients": n,
        "events": events,
        "censored": censored,
        "comparable_pairs": int(pairs),
        "adequacy_status": (
            "eligible_for_pseudo_domain_diagnostic"
            if adequate
            else "descriptive_only_insufficient_support"
        ),
    }


def build_pseudo_domains(
    *,
    dev_sources: M5FeatureSources,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Build predeclared outcome-independent registry pseudo-domain masks."""

    ids = [str(v) for v in dev_sources.alignment.patient_ids]
    n = len(ids)
    event = np.asarray(dev_sources.targets.event, dtype=int)
    time = np.asarray(dev_sources.targets.time, dtype=float)
    masks: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    minimums = config["pseudo_domains"]["adequacy_rule"]

    # Longitudinal table availability: count tables with any numeric day <=99.
    table_day = {
        "ECG": "ECGDAY",
        "ECOG": "ECOGDAY",
        "VS": "VSTESTDAY",
        "QS1": "QSDAY",
        "QS2": "QSDAY",
    }
    counts = np.zeros(n, dtype=int)
    for table, day_col in table_day.items():
        frame = dev_sources.supplementary_sources.get(table)
        if frame is None or frame.empty or day_col not in frame.columns:
            continue
        days = pd.to_numeric(frame[day_col].astype(str).str.strip(), errors="coerce")
        present = set(
            frame.loc[days.notna() & (days <= 99.0), "USUBJID"].astype(str)
        )
        counts += np.asarray([pid in present for pid in ids], dtype=int)
    mask_high = counts >= 4
    mask_low = counts <= 3
    masks["longitudinal_high"] = mask_high
    masks["longitudinal_low"] = mask_low
    records.append(
        _domain_record(
            domain="longitudinal_high",
            axis="longitudinal_availability",
            rule="count of longitudinal tables with numeric day<=99 >= 4",
            mask=mask_high,
            event=event,
            time=time,
            minimums=minimums,
        )
    )
    records.append(
        _domain_record(
            domain="longitudinal_low",
            axis="longitudinal_availability",
            rule="count of longitudinal tables with numeric day<=99 <= 3",
            mask=mask_low,
            event=event,
            time=time,
            minimums=minimums,
        )
    )

    # ECOG availability.
    ecog = dev_sources.supplementary_sources["ECOG"]
    day = pd.to_numeric(ecog["ECOGDAY"].astype(str).str.strip(), errors="coerce")
    base_ids = set(ecog.loc[day.notna() & (day <= 0), "USUBJID"].astype(str))
    follow_ids = set(
        ecog.loc[day.notna() & (day > 0) & (day <= 99), "USUBJID"].astype(str)
    )
    base = np.asarray([pid in base_ids for pid in ids], dtype=bool)
    follow = np.asarray([pid in follow_ids for pid in ids], dtype=bool)
    ecog_masks = {
        "ecog_baseline_only": base & ~follow,
        "ecog_followup_available": follow,
        "ecog_no_record": ~base & ~follow,
    }
    ecog_rules = {
        "ecog_baseline_only": "baseline ECOG row (day<=0) present and no follow-up row (0<day<=99)",
        "ecog_followup_available": "at least one ECOG row with 0<ECOGDAY<=99",
        "ecog_no_record": "no baseline and no follow-up ECOG rows",
    }
    for name, mask in ecog_masks.items():
        masks[name] = mask
        records.append(
            _domain_record(
                domain=name,
                axis="ecog_availability",
                rule=ecog_rules[name],
                mask=mask,
                event=event,
                time=time,
                minimums=minimums,
            )
        )

    # Prior treatment record availability.
    prior_present_ids: set[str] = set()
    for table in ("PriorMED", "PriorRAD", "PriorSUR"):
        frame = dev_sources.supplementary_sources.get(table)
        if frame is not None and len(frame):
            prior_present_ids.update(frame["USUBJID"].astype(str))
    prior_present = np.asarray([pid in prior_present_ids for pid in ids], dtype=bool)
    prior_absent = ~prior_present
    masks["prior_history_record_present"] = prior_present
    masks["prior_history_record_absent"] = prior_absent
    records.append(
        _domain_record(
            domain="prior_history_record_present",
            axis="prior_treatment_record_availability",
            rule="at least one raw row in PriorMED, PriorRAD or PriorSUR",
            mask=prior_present,
            event=event,
            time=time,
            minimums=minimums,
        )
    )
    records.append(
        _domain_record(
            domain="prior_history_record_absent",
            axis="prior_treatment_record_availability",
            rule="no raw rows in PriorMED, PriorRAD or PriorSUR (collection proxy, not confirmed absence)",
            mask=prior_absent,
            event=event,
            time=time,
            minimums=minimums,
        )
    )

    # Clinical characteristic: initial stage IV vs below IV.
    stage = dev_sources.main_source["STAGEINIT"].astype(str).str.strip().to_numpy()
    stage_iv = stage == "8"
    below_iv = np.isin(stage, [str(i) for i in range(0, 8)])
    masks["initial_stage_IV"] = stage_iv
    masks["initial_stage_below_IV"] = below_iv
    records.append(
        _domain_record(
            domain="initial_stage_IV",
            axis="clinical_characteristic",
            rule="STAGEINIT == '8'",
            mask=stage_iv,
            event=event,
            time=time,
            minimums=minimums,
        )
    )
    records.append(
        _domain_record(
            domain="initial_stage_below_IV",
            axis="clinical_characteristic",
            rule="STAGEINIT in 0..7",
            mask=below_iv,
            event=event,
            time=time,
            minimums=minimums,
        )
    )
    return records, masks


def write_feature_audit_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
