"""Reproducible, aggregate-only provenance, governance and column inventories."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

OUTPUT = Path("reports/m25r")


def get_json(path):
    return json.loads(Path(path).read_bytes())


def governance():
    raw = Path("AGENTS.md").read_bytes()
    lines = raw.splitlines(keepends=True)
    records = []
    offset = 0
    clauses = {
        "authority": r"(?i)authoriz|owner approv|architect review|stop after",
        "privacy": r"(?i)privacy|confidential|private|not.*disclos|de.anonym|re.identif",
        "competition": r"(?i)competition rules|submission|leaderboard|kaggle.*internet",
        "data": r"(?i)confirmation|hidden.test|external.data|patient.level|Day.99|masked",
        "engineering": r"(?i)permanent|mandatory|checkpoint|must|prohibit|fail.closed",
        "history": r"(?i)complete locally|starting checkpoint|evidence|\bC.index\b|\bpassed\b",
    }
    for i, line_bytes in enumerate(lines, 1):
        line = line_bytes.decode()
        records.append({
            "line": i, "start_byte": offset, "end_byte": offset + len(line_bytes),
            "rule_and_history_index": [category for category, pattern in clauses.items() if re.search(pattern, line)],
        })
        offset += len(line_bytes)
    chunks = []
    for i in range(0, len(lines), 15):
        block = lines[i:i+15]
        part = b"".join(block)
        chunks.append({
            "first_line": i + 1, "last_line": i + len(block),
            "bytes": len(part), "sha256": sha256(part).hexdigest(),
            "clause_hits": dict(Counter(key for row in records[i:i+15] for key in row["rule_and_history_index"])),
        })
    last_included = raw[:65536]
    totals = Counter(key for row in records for key in row["rule_and_history_index"])
    omitted = Counter(key for row in records if row["start_byte"] >= 65536 for key in row["rule_and_history_index"])
    sections = [i for i, line in enumerate(lines) if line.startswith(b"## ")] + [len(lines)]
    return {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "bytes": len(raw), "lines": len(lines), "sha256": sha256(raw).hexdigest(),
        "startup_cutoff_line": last_included.count(b"\n") + 1, "startup_cutoff_bytes": 65536,
        "bytes_beyond_cutoff_at_current_read": len(raw) - 65536,
        "longest_line_bytes": max(map(len, lines)),
        "section_bytes": {
            lines[a].decode().strip(): sum(map(len, lines[a:b])) for a, b in zip(sections, sections[1:])
        },
        "line_matches_all": totals, "line_matches_wholly_beyond_cutoff": omitted,
        "complete_read": offset == len(raw) == sum(row["bytes"] for row in chunks),
        "chunks": chunks,
        "line_index": records,
    }


FIELD_MEANING = {
    "PROGRESS": "Observed disease progression indicator, 0 indicates right-censoring.",
    "PROGRESSDAY": "Treatment-relative day of observed progression or censoring.",
    "USUBJID": "Opaque subject key for alignment only.",
    "STUDYTYPE": "Trial-versus-registry routing and scoring metadata.",
    "ECOG": "Ordinal performance status 0–4.",
    "HRTRATE": "Vital signs heart rate, beats per minute.",
    "EGHEARTRAT": "ECG-derived heart rate, beats per minute.",
    "SYSBP": "Systolic blood pressure, mmHg.",
    "DIABP": "Diastolic blood pressure, mmHg.",
    "WEIGHT": "Body weight, kg.",
    "HEIGHT": "Height, cm.",
    "QTCFTIME": "Fridericia-corrected QT interval, milliseconds.",
    "QTINTERV": "QT interval, milliseconds.",
    "QTINTERCAT": "Ordinal QT interval category documented in local schema.",
    "QRSINTERV": "QRS interval, structurally absent in trial per dictionary rendering.",
    "PRINTERV": "PR interval, structurally absent in trial per dictionary rendering.",
    "RRINTERV": "ECG RR interval.",
    "SCORE1": "QLQ-C30 global health/QoL, higher better.",
    "SCORE2": "QLQ-C30 function, higher better.",
    "SCORE3": "QLQ-C30 symptoms, higher worse.",
    "SCORE4": "QLQ-BR23 symptoms, higher worse.",
    "SCORE5": "QLQ-BR23 function, higher better.",
    "PTMEDNAM": "Opaque therapy class, documented category only.",
    "PTMEDSET": "Prior medication treatment setting.",
    "PTMEDBRESP": "Prior medication best recorded response category.",
    "PTMEDREAS": "Documented prior medication termination reason category.",
    "RADIOSET": "Prior radiotherapy setting.",
    "RADIOLOC": "Documented radiotherapy anatomical category per M12A.1 erratum.",
    "SURGERYRESIDIS": "Residual disease status including documented unknown and not applicable.",
}


def coverage_matrix():
    raw = get_json(OUTPUT / "phase1_aggregate_diagnostics.json")["raw"]
    with Path("reports/m2_feature_audit.csv").open(newline="") as stream:
        m2 = {r["column_name"]: r for r in csv.DictReader(stream)}
    evidence = defaultdict(list)
    k05 = get_json("configs/k05_experimental_calibration.json")
    k05_names = {
        feature for component in k05["components"].values()
        for feature in component["raw_feature_columns"]
    }
    records = [
        ("M4", "reports/m4_feature_manifest.json", "features"),
        ("M5", "reports/m5_feature_space_manifest.json", "features"),
        ("M12C", "reports/m12c_feature_manifest.json", "features"),
        ("M21", "reports/m21_feature_manifest.json", "features"),
        ("M22", "reports/m22_feature_manifest.json", "feature_definitions"),
    ]
    raw_fields = {field for table in raw.values() for field in table["columns"]}

    def expand_source(source):
        if source in raw_fields:
            return [source]
        if "." in source and source.rsplit(".", 1)[-1] in raw_fields:
            return [source.rsplit(".", 1)[-1]]
        span = re.fullmatch(r"([A-Z]+_)(\d+)\.\.(\d+)", source)
        if span:
            prefix, first, last = span.groups()
            return [f"{prefix}{i}" for i in range(int(first), int(last) + 1) if f"{prefix}{i}" in raw_fields]
        support = re.fullmatch(r"([A-Z]+) supported \(([^)]+)\)", source)
        if support:
            prefix, entries = support.groups()
            return [f"{prefix}_{i.strip()}" for i in entries.split(",") if f"{prefix}_{i.strip()}" in raw_fields]
        return []

    for milestone, path, key in records:
        for record in get_json(path)[key]:
            name = record.get("name", record.get("representation_input_field", ""))
            formula = record.get("construction", record.get("formula", record.get("missing_handling", "")))
            for source_column in record["source_columns"]:
                for expanded in expand_source(source_column):
                    evidence[expanded].append((milestone, name, formula, source_column))
    rows = []
    for table, entry in raw.items():
        for field in ("USUBJID", *entry["columns"]):
            profile = entry["columns"].get(field, {})
            first = m2.get(field, {}) if table == "train" else {}
            meaning = FIELD_MEANING.get(field) or first.get("documented_semantics") or entry["days"].get(field, {}).get("meaning")
            if field in entry["days"] and not meaning:
                meaning = "Treatment-relative assessment or prior procedure/course day."
            if field.startswith(("CTCCOUNT", "CTCSOC_", "CTCHLG_")):
                meaning = "Documented observation-window CTCAE grade >=3 total or opaque SOC/HLG count, corrected in M12A.1."
            origin = "docs/DATA_SCHEMA.md; M2 dictionary rendering; M12A.1 for errata"
            names = evidence[field]
            current = sorted({name for _, name, _, _ in names if name in k05_names})
            structural_ecg = field in {"QRSINTERV", "PRINTERV"}
            target_or_meta = field in {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
            direct_names = {
                "AGEGROUP": "age_group", "HISTGRAD": "histologic_grade_ordinal",
                "STAGEINIT": "stage_initial", "STAGEBSL": "stage_baseline",
                "MENOSTAT": "menopausal_status", "ETHNIC": "ethnicity",
            }
            exact_raw = sorted({
                name for _, name, _, _ in names
                if name.casefold() == field.casefold() or name == direct_names.get(field)
            })
            if target_or_meta:
                mechanism = "Alignment, routing or survival label only."
                decision = "PROHIBITED_BY_OFFICIAL_RULES" if field.startswith("PROGRESS") else "UNRESOLVED"
                eligibility = "Mandatory model-input separation in this repository; outcomes unavailable at inference."
            elif structural_ecg:
                mechanism = "M24A registry-only trajectory probe with matched ECG control; structurally unsupported in trial."
                decision = "TESTED_AND_REASONABLY_REJECTED"
                eligibility = "Discretionary shared-model exclusion supported by documented structural absence."
            elif field in {"PTMEDBRESP", "PTMEDREAS"}:
                mechanism = "Use documented historical status only when its as-of timing can be established."
                decision = "UNRESOLVED"
                eligibility = "Linked endpoint timing ambiguous; post-landmark information prohibited."
            elif field in entry["days"]:
                mechanism = "Define eligible windows and temporal relationships; timing as a predictor requires transfer justification."
                decision = "UNRESOLVED"
                eligibility = "Day-99 cutoff mandatory. Absolute timing/availability proxy use is discretionary."
            elif names:
                mechanism = "Compare a shared value-only representation with a narrowly motivated conditional or trajectory effect."
                decision = "UNRESOLVED"
                eligibility = "Feature choice discretionary within accepted timing and support."
            elif profile.get("distinct_observed", 0) <= 1:
                mechanism = "No value contrast on development data; missing-versus-observed may reflect documentation."
                decision = "TESTED_AND_REASONABLY_REJECTED"
                eligibility = "Fold-local support safeguards; absence of local contrast does not prove no trial variation."
            else:
                mechanism = "A pooled opaque family burden or heterogeneity sensitivity may be estimable if cross-domain semantics and timing are established."
                decision = "UNRESOLVED"
                eligibility = "No positive contribution shown for this exact field; exclusion is generally discretionary."
            if table == "train" and field.startswith(("CTCHLG_", "SAEHLG_", "CTCSOC_", "SAESOC_")):
                if not current:
                    mechanism = "M22 tested pooled/regularized family detail. Individual slot-specific improvement remains unidentified."
            if table.startswith("Prior") and field not in entry["days"] and not target_or_meta:
                lost = "Ever/status/count summaries discard sequence order and cross-course conjunctions."
            elif table in {"VS", "ECG", "QS1", "QS2", "ECOG"} and not target_or_meta:
                lost = "Aggregate values can lose nonlinear trajectory shape and alignment; counts can encode schedule."
            elif not target_or_meta:
                lost = "Rare-pooling, numeric imputation, absence of interactions or factor reduction can reduce distinctions."
            else:
                lost = "Intentional separation."
            actual = sorted({f"{m}:{name}" for m, name, _, _ in names})
            examples = list(dict.fromkeys(formula for _, _, formula, _ in names if formula))[:2]
            rows.append({
                "source_table": table, "source_field": field,
                "documented_meaning": meaning or "Meaning unverified in accessible documentation.",
                "meaning_provenance": origin,
                "historical_interpretation": first.get("rationale_notes", "") or meaning or "Review linked feature definitions.",
                "observed_development_blank_count": profile.get("blank", ""),
                "observed_development_distinct_count": profile.get("distinct_observed", ""),
                "actual_implementation_behavior": mechanism if target_or_meta or structural_ecg else " | ".join(examples) or "No exact-column transform found in audited manifests.",
                "historical_field_level_features": " | ".join(actual),
                "used_directly": "same_name_mapping" if exact_raw else "no_exact_name_mapping_verified",
                "used_indirectly": "yes_derived" if actual else "not_verified",
                "excluded_from_k05": "no" if current else "no_exact_field_mapping_found",
                "k05_feature_matches": " | ".join(current),
                "historical_exclusion_rationale": first.get("preliminary_eligibility", "") or eligibility,
                "mandatory_or_discretionary": eligibility,
                "alternative_legitimate_representation": mechanism,
                "adequacy_and_opportunity_class": decision,
                "other_model_family_use": "family-level rationale only" if not target_or_meta else "alignment/scoring only",
                "temporal_eligibility": "explicit day gate observed" if field in entry["days"] else "conditional on dictionary and linked cutoff" if not target_or_meta else "contract metadata/response",
                "information_lost_in_preprocessing": lost,
                "inference_limit": "Exact-token manifest joins can miss dynamically expanded source families or dependencies; no field-level causal attribution.",
            })
    if len({(r["source_table"], r["source_field"]) for r in rows}) != len(rows):
        raise ValueError("Coverage matrix contains duplicate table-column mapping")
    with (OUTPUT / "03_raw_feature_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "field_rows": len(rows),
        "tables": dict(Counter(r["source_table"] for r in rows)),
        "exact_field_evidence": sum(bool(r["historical_field_level_features"]) for r in rows),
        "k05_field_links": sum(bool(r["k05_feature_matches"]) for r in rows),
    }


if __name__ == "__main__":
    result = {"agents": governance(), "coverage_matrix": coverage_matrix()}
    (OUTPUT / "phase2_inventory.json").write_text(json.dumps(result, indent=2) + "\n")
