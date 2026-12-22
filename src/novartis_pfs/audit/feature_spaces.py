"""Preliminary cross-domain feature space registry and manifest (no feature fitting)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import load_split_table

VERSION = "m2-feature-manifest-v0.1"
STATUS = "preliminary_candidate_not_implemented"


def _feature(
    *,
    name: str,
    space: str,
    source_tables: list[str],
    source_columns: list[str],
    aggregation: str,
    temporal_rule: str,
    units_semantics: str,
    missingness_policy: str,
    transformation: str,
    training_support: str,
    domain_support: str,
    acquisition_proxy_risk: str,
    rationale: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "feature_space": space,
        "source_tables": source_tables,
        "source_columns": source_columns,
        "aggregation": aggregation,
        "temporal_rule": temporal_rule,
        "units_semantics": units_semantics,
        "missingness_policy": missingness_policy,
        "transformation": transformation,
        "learned_or_fixed": "fixed_deterministic",
        "training_support": training_support,
        "domain_support": domain_support,
        "acquisition_proxy_risk": acquisition_proxy_risk,
        "rationale": rationale,
        "status": STATUS,
        "version": VERSION,
    }


def _row_map(feature_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["column_name"]: row for row in feature_rows}


def _value_rows(row: dict[str, Any], value: str) -> int:
    raw = row.get("low_cardinality_counts_json") or ""
    if not raw:
        return 0
    counts = json.loads(raw)
    return int(counts.get(str(value), 0))


def _support_main(row: dict[str, Any]) -> str:
    return (
        f"train registry n={1146}; nonmissing={row['nonmissing_count']}; "
        f"nonzero={row['nonzero_count']}; distinct={row['distinct_nonmissing']}"
    )


def _support_long(long_audit: dict[str, Any], table: str, column: str) -> str:
    m = long_audit["tables"][table]["measurements"][column]
    return (
        f"train registry nonblank_records={m['nonblank_records']}; "
        f"patients_any={m['patients_with_any_valid_measurement']}; "
        f"base_patients={m['patients_with_valid_day_le_0']}; "
        f"followup_patients={m['patients_with_valid_day_gt_0_le_99']}"
    )


def build_feature_space_manifest(
    data_root: str | Path,
    feature_rows: list[dict[str, Any]],
    feature_summary: dict[str, Any],
    longitudinal_audit: dict[str, Any],
    prior_audit: dict[str, Any],
) -> dict[str, Any]:
    rows = _row_map(feature_rows)
    train = load_split_table(data_root, "train.csv")

    shared: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []
    harmonized: list[dict[str, Any]] = []

    # Raw baseline main-table candidates for F_SHARED.
    baseline_specs = [
        ("baseline_ethnic", ["ETHNIC"], "Categorical self-reported ethnicity; 97/98 explicit unknown/other."),
        ("baseline_menopausal_status", ["MENOSTAT"], "Menopausal status categorical."),
        ("baseline_age_group", ["AGEGROUP"], "Ordinal age group category; do not derive exact age."),
        ("baseline_stage_initial", ["STAGEINIT"], "Initial AJCC stage; preserve ordinal code and missingness."),
        ("baseline_stage_baseline", ["STAGEBSL"], "Baseline AJCC stage; preserve ordinal code and missingness."),
        ("baseline_stage_initial_day", ["STAGEINITDAY"], "Day of initial staging; finite <=99; negative prior history."),
        ("baseline_metastatic_indicator", ["META"], "Binary metastatic indicator; blank missing."),
        ("baseline_locoregional_indicator", ["LOC"], "Binary locoregional indicator; blank missing."),
        (
            "baseline_metastatic_site_slots",
            [f"METALOC{i}" for i in range(1, 7)],
            "Six masked binary metastatic-site slots; no anatomical code mapping inferred.",
        ),
        (
            "baseline_receptor_status_slots",
            [f"RECSTATUS{i}" for i in range(1, 4)],
            "Three masked categorical receptor-status slots; no mapping inferred.",
        ),
        ("baseline_histologic_grade", ["HISTGRAD"], "Ordinal grade 1-4; 99=unknown separated from ordinal order."),
        (
            "baseline_therapy_class_indicators",
            [f"THERAPY{i}" for i in range(1, 5)],
            "Documented binary therapy-class indicators THERAPY1-4; THERAPY5 excluded (zero training support).",
        ),
    ]
    for name, cols, semantics in baseline_specs:
        support = "; ".join(f"{c}: {_support_main(rows[c])}" for c in cols)
        shared.append(
            _feature(
                name=name,
                space="F_SHARED",
                source_tables=["train.csv"],
                source_columns=cols,
                aggregation="One value per patient from main table.",
                temporal_rule="Baseline cross-sectional field; not a post-Day-99 time series. STAGEINITDAY must be <=99 (negative allowed).",
                units_semantics=semantics,
                missingness_policy="Preserve blank/missing and explicit unknown/not-applicable codes separately; no blanket zero fill; fit any imputation fold-locally later.",
                transformation="None at source audit stage; categorical encoding/unknown handling to be defined in feature manifest later.",
                training_support=support,
                domain_support="Schema present in both splits; trial collection support not measurable locally.",
                acquisition_proxy_risk="low",
                rationale="Compact clinically documented baseline characteristic expected to be meaningful in both domains; no outcome-based selection.",
            )
        )

    # Shared longitudinal baseline/latest/change candidate features.
    long_defs: list[tuple[str, str, str, list[str], str, str]] = [
        ("ECOG", "ECOG", "ordinal grade 0-4 (higher worse)", ["baseline", "latest", "change"], "low", "higher worse; preserve day<=0 baseline rule"),
        ("QS1", "SCORE1", "0-100 global health/QoL (higher better)", ["baseline", "latest", "change"], "low", "higher better"),
        ("QS1", "SCORE2", "0-100 function (higher better)", ["baseline", "latest", "change"], "low", "higher better"),
        ("QS1", "SCORE3", "0-100 symptom burden (higher worse)", ["baseline", "latest", "change"], "low", "higher worse"),
        ("QS2", "SCORE4", "0-100 symptoms (higher worse)", ["baseline", "latest", "change"], "low", "higher worse"),
        ("QS2", "SCORE5", "0-100 function (higher better)", ["baseline", "latest", "change"], "low", "higher better"),
        ("VS", "HRTRATE", "heart rate bpm", ["baseline", "latest", "change"], "moderate", "raw vital sign; no asserted monotone risk direction"),
        ("VS", "DIABP", "diastolic blood pressure mmHg", ["baseline", "latest", "change"], "moderate", "raw vital sign; no asserted monotone risk direction"),
        ("VS", "SYSBP", "systolic blood pressure mmHg", ["baseline", "latest", "change"], "moderate", "raw vital sign; no asserted monotone risk direction"),
        ("VS", "WEIGHT", "weight kg", ["baseline", "latest", "change"], "moderate", "raw vital sign; no asserted monotone risk direction"),
        ("VS", "HEIGHT", "height cm", ["baseline"], "moderate", "baseline height only; change/slope not clinically meaningful"),
        ("ECG", "QTCFTIME", "QTcF ms", ["baseline", "latest", "change"], "moderate", "extreme outliers retained; registry outliers not silently clipped"),
        ("ECG", "QTINTERV", "QT interval ms", ["baseline", "latest", "change"], "moderate", "interval measurement"),
        ("ECG", "QTINTERCAT", "category 1<480, 2 480-500, 3>500 ms", ["baseline", "latest"], "moderate", "categorical; no arithmetic slope/change"),
        ("ECG", "RRINTERV", "RR interval ms", ["baseline", "latest", "change"], "moderate", "interval measurement"),
        ("ECG", "EGHEARTRAT", "heart rate bpm", ["baseline", "latest", "change"], "moderate", "heart rate measurement"),
    ]
    for table, col, units, aggs, proxy_risk, direction in long_defs:
        support = _support_long(longitudinal_audit, table, col)
        for agg in aggs:
            if agg == "baseline":
                temporal = "Latest valid patient-day aggregate on distinct day <=0 (Day 0 included); negative days prior history."
                aggregation = "Patient-day aggregate from same-day records, then latest distinct day <=0."
                miss = "Missing if no valid measurement at day<=0; no baseline imputation and post-Day-0 never labeled baseline."
            elif agg == "latest":
                temporal = "Latest valid patient-day aggregate on distinct day <=99; timing relative to Day 0 retained."
                aggregation = "Patient-day aggregate from same-day records, then latest distinct day <=99."
                miss = "Missing if no valid measurement through Day 99; no extrapolation or imputation."
            else:
                temporal = "Latest <=99 minus baseline <=0 only when both exist on distinct days."
                aggregation = "Difference of deterministic patient-day aggregates; both endpoints required."
                miss = "Missing unless both baseline and follow-up valid measurements exist on distinct days."
            shared.append(
                _feature(
                    name=f"{table.lower()}_{col.lower()}_{agg}",
                    space="F_SHARED",
                    source_tables=[f"{table}.csv"],
                    source_columns=[col, longitudinal_audit["tables"][table]["day_column"]],
                    aggregation=aggregation,
                    temporal_rule=temporal,
                    units_semantics=f"{units}; {direction}.",
                    missingness_policy=miss,
                    transformation="Fixed deterministic aggregation; continuous same-day conflicts use median; categorical conflict becomes missing+flag; no learned parameters.",
                    training_support=support,
                    domain_support="Schema present in both splits; trial measurement frequency/support unverified locally.",
                    acquisition_proxy_risk=proxy_risk,
                    rationale="Documented longitudinal measure with baseline/follow-up feasibility; kept in shared candidate space subject to M3 robustness checks.",
                )
            )

    # Simple shared prior-history indicators.
    for table, label, semantics in (
        ("PriorMED", "prior_systemic_therapy_record_present", "Any PriorMED row in source table."),
        ("PriorRAD", "prior_radiotherapy_record_present", "Any PriorRAD row in source table."),
        ("PriorSUR", "prior_surgery_record_present", "Any PriorSUR row in source table."),
    ):
        shared.append(
            _feature(
                name=label,
                space="F_SHARED",
                source_tables=[f"{table}.csv"],
                source_columns=["USUBJID"],
                aggregation="Binary any-record indicator per patient from source table.",
                temporal_rule="Prior-history source records only; all recorded days <=99; no end-date extrapolation.",
                units_semantics=semantics,
                missingness_policy="No source row means no recorded history (not confirmed clinical absence); preserve this distinction in limitations.",
                transformation="Presence/absence only; fixed deterministic, no mapping inference.",
                training_support=f"train registry patients with records={int(load_split_table(data_root, f'train/{table}.csv')['USUBJID'].nunique())}",
                domain_support="Schema present in both splits; source-table absence may reflect collection differences.",
                acquisition_proxy_risk="moderate",
                rationale="Coarse documented history indicator; collection/availability sensitivity required.",
            )
        )

    # F_REGISTRY candidates.
    for col, label, semantics in (
        ("QRSINTERV", "registry_ecg_qrsinterval_baseline_latest_change", "QRS interval ms"),
        ("PRINTERV", "registry_ecg_printerval_baseline_latest_change", "PR interval ms"),
    ):
        support = _support_long(longitudinal_audit, "ECG", col)
        for agg in ("baseline", "latest", "change"):
            registry.append(
                _feature(
                    name=f"{label}_{agg}",
                    space="F_REGISTRY",
                    source_tables=["ECG.csv"],
                    source_columns=[col, "ECGDAY"],
                    aggregation=f"ECG patient-day aggregate, then {agg}.",
                    temporal_rule=(
                        "Latest valid <=0 for baseline; latest <=99 for latest; distinct-endpoint difference for change."
                    ),
                    units_semantics=f"{semantics}.",
                    missingness_policy="Missing endpoints preserved; no imputation; excluded from shared features due documented trial structural absence.",
                    transformation="Median same-day numeric aggregation; fixed deterministic.",
                    training_support=support,
                    domain_support="Registry training support only; documented structurally absent in trial domain.",
                    acquisition_proxy_risk="high",
                    rationale="Registry-only measurement; test schema placeholder values do not establish trial support.",
                )
            )
    registry.append(
        _feature(
            name="longitudinal_slope_candidates",
            space="F_REGISTRY",
            source_tables=["VS.csv", "ECOG.csv", "ECG.csv", "QS1.csv", "QS2.csv"],
            source_columns=["all numeric measurement columns with >=2 distinct valid days"],
            aggregation="Per-patient OLS slope over patient-day aggregates vs day.",
            temporal_rule="All observations <=99; baseline not relabeled; slope requires >=2 distinct days.",
            units_semantics="Measurement units per day; higher time index later; sparse slopes flagged.",
            missingness_policy="Missing if <2 distinct days; no endpoint fabrication; no imputation.",
            transformation="Fixed deterministic OLS; no learned scaling.",
            training_support="Feasibility counts reported per measurement in m2_longitudinal_audit.json.",
            domain_support="Registry-supported extended trajectory; trial frequency/support unknown.",
            acquisition_proxy_risk="high",
            rationale="Richer trajectory feature reserved for extended registry branch pending robustness checks.",
        )
    )
    for col, label, semantics in (
        ("SAECOUNT", "registry_sae_count", "Count of retained coded serious adverse events; positive totals may have pruned/unavailable details."),
        ("CTCCOUNT", "registry_ctc_count", "Count of retained coded CTC toxicities; details blank when zero."),
        ("MHCOUNT", "registry_mh_count", "Count of retained coded medical-history conditions."),
        ("CMCOUNT", "registry_cm_count", "Count of concomitant medications."),
    ):
        registry.append(
            _feature(
                name=label,
                space="F_REGISTRY",
                source_tables=["train.csv"],
                source_columns=[col],
                aggregation="Raw patient-level count as recorded.",
                temporal_rule="Baseline/observation-window summary without post-Day-99 construction.",
                units_semantics=semantics,
                missingness_policy="Keep count missingness distinct from detail-slot missingness; never interpret positive count as complete detail or missing detail as zero.",
                transformation="None at source audit; any count normalization/indicator is deferred and fold-local.",
                training_support=_support_main(rows[col]),
                domain_support="Schema present both; collection/coding intensity may differ by domain.",
                acquisition_proxy_risk="high",
                rationale="Potentially collection-dependent count; registry-only candidate with explicit acquisition-proxy sensitivity.",
            )
        )
    for prefix, label, semantics in (
        ("SAESOC_", "registry_sae_soc_slots", "Masked SAE system-organ-class code slots; no mapping inferred."),
        ("SAEHLG_", "registry_sae_hlg_slots", "Masked SAE high-level-group code slots; no mapping inferred."),
        ("CTCSOC_", "registry_ctc_soc_slots", "Masked CTC system-organ-class code slots."),
        ("CTCHLG_", "registry_ctc_hlg_slots", "Masked CTC high-level-group code slots."),
        ("MHSOC_", "registry_mh_soc_slots", "Masked medical-history system-organ-class code slots."),
        ("MHHLG_", "registry_mh_hlg_slots", "Masked medical-history high-level-group code slots."),
        ("CMATC_", "registry_cmatc_slots", "Masked concomitant-medication ATC code slots; 56 zero-support slots excluded."),
    ):
        cols = [c for c in train.columns if c.startswith(prefix)]
        nonzero_cols = [c for c in cols if rows[c]["nonzero_count"] > 0]
        registry.append(
            _feature(
                name=label,
                space="F_REGISTRY",
                source_tables=["train.csv"],
                source_columns=cols,
                aggregation="Multi-slot masked code presence/aggregate indicators per patient; no identity mapping.",
                temporal_rule="Recorded within baseline/observation window; no post-Day-99 reconstruction.",
                units_semantics=semantics,
                missingness_policy="Blanks distinguish unavailable/no-detail from literal zero slots; slots with zero training support excluded; never reconstruct pruned codes.",
                transformation="Fixed slot indicator/aggregation only; sparse/high-dimensional handling deferred; no code mapping inference.",
                training_support=f"train registry columns_present={len(cols)}; columns_with_nonzero_support={len(nonzero_cols)}",
                domain_support="Trial structural/coding support unverified; masked code semantics opaque.",
                acquisition_proxy_risk="high",
                rationale="Extended registry-only masked-code information; requires sparse regularization and missingness robustness later.",
            )
        )
    registry.append(
        _feature(
            name="registry_ae_action_category",
            space="F_REGISTRY",
            source_tables=["train.csv"],
            source_columns=["AEACNRIB"],
            aggregation="Single masked categorical field per patient.",
            temporal_rule="Baseline observation field; no time extrapolation.",
            units_semantics="Masked code 1/2 or blank; semantic mapping not inferred.",
            missingness_policy="Blank preserved as missing/unavailable; explicit unknown not assumed.",
            transformation="Categorical encoding to be defined only after semantics review.",
            training_support=_support_main(rows["AEACNRIB"]),
            domain_support="Uncertain trial semantics/support.",
            acquisition_proxy_risk="high",
            rationale="Deferred registry-only candidate pending semantics.",
        )
    )
    for table, label, cols_desc, semantics in (
        ("PriorMED", "registry_prior_med_class_counts", "PTMEDNAM,USUBJID", "Counts/presence by masked medication class 1-5; no class-name mapping inferred."),
        ("PriorMED", "registry_prior_med_setting_and_response", "PTMEDSET,PTMEDBRESP,PTMEDREAS", "Counts/presence by setting, response category, and progression-induced reason; masked temporal fields not imputed."),
        ("PriorMED", "registry_prior_med_duration_and_time_since", "PTMEDSTARTDAY,PTMEDENDDAY", "Known treatment durations/time since prior treatment only when endpoints are present; ambiguous duplicate-key groups flagged missing."),
        ("PriorRAD", "registry_prior_rad_setting_site_counts", "RADIOSET,RADIOLOC", "Counts/presence by setting and anatomical site; multi-location rows preserved."),
        ("PriorRAD", "registry_prior_rad_duration_and_time_since", "RADIOSTARTDAY,RADIOENDDAY", "Known durations/time since radiotherapy only when endpoints valid; no imputed end dates."),
        ("PriorSUR", "registry_prior_surgery_residual_detail", "SURGERYDAY,SURGERYRESIDIS", "Surgery day availability and residual status categories including 98/99 separate; conflicting same-day groups flagged."),
    ):
        registry.append(
            _feature(
                name=label,
                space="F_REGISTRY",
                source_tables=[f"{table}.csv"],
                source_columns=cols_desc.split(","),
                aggregation="Patient-level summary from prior-history rows with duplicate/conflict policy applied.",
                temporal_rule="Prior-history rows with recorded days <=99; never infer masked post-landmark end/response/reason.",
                units_semantics=semantics,
                missingness_policy="Preserve unknown durations and masked fields; do not fabricate endpoints; carry conflict flags.",
                transformation="Fixed deterministic summaries; no mapping inference or learned encoding yet.",
                training_support=f"train registry patients_with_records={load_split_table(data_root, f'train/{table}.csv')['USUBJID'].nunique()}",
                domain_support="Schema present both; trial recording/completeness unverified.",
                acquisition_proxy_risk="high",
                rationale="Extended prior-treatment features reserved for registry branch; temporal masking makes them fragile across domains.",
            )
        )
    registry.append(
        _feature(
            name="acquisition_frequency_and_missingness_proxies",
            space="F_REGISTRY",
            source_tables=["VS.csv", "ECOG.csv", "ECG.csv", "QS1.csv", "QS2.csv", "train.csv"],
            source_columns=["record counts", "distinct observation days", "availability indicators", "missingness flags"],
            aggregation="Per-patient counts/spans/availability/missingness indicators.",
            temporal_rule="Summaries over observations <=99 only; clearly distinguished from clinical measurement values.",
            units_semantics="Observation-count / availability metadata; not a direct clinical quantity.",
            missingness_policy="Derived indicators are explicit, not substitutes for missing clinical values.",
            transformation="Fixed deterministic counts/flags; any use must be evaluated as acquisition-pattern proxy.",
            training_support="Coverage/support quantified in longitudinal and missingness audits.",
            domain_support="Collection schedules may differ across domains; cannot assume transportability.",
            acquisition_proxy_risk="high",
            rationale="Flagged as potential acquisition-pattern proxies; not automatically treated as stable clinical predictors.",
        )
    )

    # F_HARMONIZED candidates (clinically documented transformations intended to reduce collection differences).
    harmonized.extend(
        [
            _feature(
                name="harmonized_stage_ordinal_with_unknown_indicator",
                space="F_HARMONIZED",
                source_tables=["train.csv"],
                source_columns=["STAGEINIT", "STAGEBSL"],
                aggregation="Patient-level coded stage plus explicit missing/unknown indicator.",
                temporal_rule="Baseline/initial stage fields as recorded; no imputation.",
                units_semantics="Ordinal AJCC stage 0-8; missing preserved separately; not exact age/stage inference.",
                missingness_policy="Missing category retained as indicator; no mode/median imputation at data layer.",
                transformation="Fixed documented category mapping using provided AJCC code labels only; no identity inference.",
                training_support=(
                    f"train registry STAGEINIT missing={rows['STAGEINIT']['missing_count']}; "
                    f"STAGEBSL missing={rows['STAGEBSL']['missing_count']}"
                ),
                domain_support="Schema present both; assumes consistent AJCC coding, unverified in trial.",
                acquisition_proxy_risk="low",
                rationale="Harmonized ordinal representation with explicit missingness.",
            ),
            _feature(
                name="harmonized_documented_unknown_na_flags",
                space="F_HARMONIZED",
                source_tables=["train.csv", "PriorSUR.csv"],
                source_columns=["ETHNIC", "HISTGRAD", "SURGERYRESIDIS"],
                aggregation="Explicit indicator flags for documented unknown/other/not-applicable codes.",
                temporal_rule="Baseline/prior-history fields as documented; no temporal extrapolation.",
                units_semantics="97/98/99 codes are categorical flags, never ordinal measurements.",
                missingness_policy="Blank missing, explicit unknown, and not-applicable kept distinct.",
                transformation="Fixed documented code grouping; no anonymized mapping inference.",
                training_support=(
                    f"ETHNIC 97={_value_rows(rows['ETHNIC'], '97')},98={_value_rows(rows['ETHNIC'], '98')}; "
                    f"HISTGRAD 99={_value_rows(rows['HISTGRAD'], '99')}; "
                    f"PriorSUR 98={prior_audit['PriorSUR']['SURGERYRESIDIS']['rows_by_value_including_blank'].get('98', 0)},"
                    f"99={prior_audit['PriorSUR']['SURGERYRESIDIS']['rows_by_value_including_blank'].get('99', 0)} rows"
                ),
                domain_support="Coding conventions assumed consistent; verify in M5/M7.",
                acquisition_proxy_risk="low",
                rationale="Prevents treating unknown/NA codes as ordinal or zero.",
            ),
            _feature(
                name="harmonized_ecog_trajectory",
                space="F_HARMONIZED",
                source_tables=["ECOG.csv"],
                source_columns=["ECOG", "ECOGDAY"],
                aggregation="Baseline <=0, latest <=99, change with both endpoints; conflicting same-day grade -> missing+flag.",
                temporal_rule="Baseline latest distinct day <=0; post-Day-0 never relabeled baseline; change only on distinct days.",
                units_semantics="Ordinal grade 0-4; higher worse; change direction meaningful only as documented deterioration/improvement.",
                missingness_policy="Missing endpoints preserved; no imputation.",
                transformation="Fixed deterministic categorical patient-day policy; no learned parameters.",
                training_support=_support_long(longitudinal_audit, "ECOG", "ECOG"),
                domain_support="Schema present both; observation schedule may differ.",
                acquisition_proxy_risk="moderate",
                rationale="Canonical cross-domain clinical trajectory representation with explicit missing handling.",
            ),
            _feature(
                name="harmonized_qol_trajectory",
                space="F_HARMONIZED",
                source_tables=["QS1.csv", "QS2.csv"],
                source_columns=["SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5", "QSDAY"],
                aggregation="Baseline <=0, latest <=99, change with both endpoints; patient-day median for same-day repeats.",
                temporal_rule="Baseline <=0, follow-up (0,99], change only when both exist on distinct days.",
                units_semantics="0-100 scores; SCORE1/2/5 higher better; SCORE3/4 higher worse; preserve direction separately.",
                missingness_policy="Missing/blank scores preserved; no imputation; instrument version harmonization not assumed.",
                transformation="Fixed deterministic aggregation; documented directional semantics.",
                training_support="; ".join(
                    f"{c}: {longitudinal_audit['tables'][t]['measurements'][c]['patients_with_any_valid_measurement']} patients"
                    for t, c in (("QS1", "SCORE1"), ("QS1", "SCORE2"), ("QS1", "SCORE3"), ("QS2", "SCORE4"), ("QS2", "SCORE5"))
                ),
                domain_support="Schema present both; trial completion frequency unverified.",
                acquisition_proxy_risk="moderate",
                rationale="QoL directional transforms intended to align interpretation across domains without imputing missing forms.",
            ),
            _feature(
                name="harmonized_vitals_trajectory",
                space="F_HARMONIZED",
                source_tables=["VS.csv"],
                source_columns=["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT", "VSTESTDAY"],
                aggregation="Baseline <=0, latest <=99, change both endpoints; patient-day median for continuous measures.",
                temporal_rule="Baseline day <=0; latest <=99; no post-Day-99 use; height baseline only.",
                units_semantics="bpm, mmHg, kg, cm; no invented clinical thresholds.",
                missingness_policy="Missing measures not fabricated; extremes retained unless explicitly justified later.",
                transformation="Fixed deterministic aggregation; SYSBP<DIABP flagged as inconsistent not corrected.",
                training_support="HRTRATE/DIABP/SYSBP/WEIGHT/HEIGHT patients_any="
                + "/".join(
                    str(longitudinal_audit["tables"]["VS"]["measurements"][c]["patients_with_any_valid_measurement"])
                    for c in ("HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT")
                ),
                domain_support="Schema present both; schedule/collection differences possible.",
                acquisition_proxy_risk="moderate",
                rationale="Standardized vital-sign changes with explicit temporal windows.",
            ),
            _feature(
                name="harmonized_ecg_shared_trajectory",
                space="F_HARMONIZED",
                source_tables=["ECG.csv"],
                source_columns=["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT", "ECGDAY"],
                aggregation="Baseline <=0, latest <=99, change both endpoints for numeric measures; categorical latest for QTINTERCAT.",
                temporal_rule="Baseline distinct day <=0; latest <=99; no post-Day-99 values; QRS/PR excluded from shared harmonized space.",
                units_semantics="QTcF/QT/RR ms, heart rate bpm, QTINTERCAT thresholds documented; extremes retained.",
                missingness_policy="Blank ECG measures preserved; no imputation; QRS/PR structural trial absence respected.",
                transformation="Fixed deterministic numeric patient-day median and categorical conflict policy; QTINTERCAT thresholds not inferred/forced.",
                training_support=(
                    "patients_any: "
                    + ", ".join(
                        f"{c}={longitudinal_audit['tables']['ECG']['measurements'][c]['patients_with_any_valid_measurement']}"
                        for c in ("QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT")
                    )
                ),
                domain_support="Shared measures schema present both; QRS/PR excluded; trial support unverified locally.",
                acquisition_proxy_risk="moderate",
                rationale="Harmonized ECG conduction measures available across domains by documentation.",
            ),
            _feature(
                name="harmonized_prior_treatment_summary",
                space="F_HARMONIZED",
                source_tables=["PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv"],
                source_columns=["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS", "RADIOLOC", "RADIOSET", "SURGERYRESIDIS"],
                aggregation="Coarse patient-level ever/known-category indicators with duplicate/conflict policy; no masked mapping inference.",
                temporal_rule="Prior-history endpoints <=99 only; missing/masked post-landmark fields never reconstructed.",
                units_semantics="Documented categorical settings/sites/response/residual; unknown/NA distinct from absent.",
                missingness_policy="Known vs unknown vs masked-absent preserved; conflicting same-day records flagged ambiguous.",
                transformation="Fixed deterministic summary; no guessed aliases or dates.",
                training_support=(
                    f"PriorMED patients={prior_audit['PriorMED']['patients_with_records']}; "
                    f"PriorRAD={prior_audit['PriorRAD']['patients_with_records']}; "
                    f"PriorSUR={prior_audit['PriorSUR']['patients_with_records']}"
                ),
                domain_support="Schema present both; collection completeness differences likely.",
                acquisition_proxy_risk="moderate",
                rationale="Clinically documented coarse prior-treatment constructs intended to be less sensitive to record granularity.",
            ),
            _feature(
                name="harmonized_count_presence_indicators_sensitivity",
                space="F_HARMONIZED",
                source_tables=["train.csv"],
                source_columns=["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"],
                aggregation="Explicit presence/positive-total indicators kept alongside missingness/detail-availability flags.",
                temporal_rule="Baseline recording window only; no post-Day-99 count construction.",
                units_semantics="Count-derived indicators; positive total never equated to complete coded detail.",
                missingness_policy="Missing/zero/pruned/unavailable distinct; no blanket zero fill.",
                transformation="Fixed deterministic indicator transformation; acquisition-proxy sensitivity required.",
                training_support=(
                    f"SAECOUNT>0={rows['SAECOUNT']['nonzero_count']}; "
                    f"CTCCOUNT>0={rows['CTCCOUNT']['nonzero_count']}; "
                    f"MHCOUNT>0={rows['MHCOUNT']['nonzero_count']}; "
                    f"CMCOUNT>0={rows['CMCOUNT']['nonzero_count']}"
                ),
                domain_support="Collection/coding intensity may differ; treat as sensitivity-only not stable shared clinical predictor.",
                acquisition_proxy_risk="high",
                rationale="Documents how counts could be harmonized without conflating unavailable codes with zero.",
            ),
        ]
    )

    zero_only = feature_summary["zero_only_columns"]
    raw_registry = {
        row["column_name"]: {
            "source_table": row["source_table"],
            "data_type": row["data_type"],
            "preliminary_feature_spaces": row["preliminary_feature_spaces"],
            "preliminary_eligibility": row["preliminary_eligibility"],
            "cross_domain_compatibility": row["cross_domain_compatibility"],
            "acquisition_pattern_proxy": row["acquisition_pattern_proxy"],
            "support_status": row["support_status"],
            "missingness_pattern": row["missingness_pattern"],
            "rationale_notes": row["rationale_notes"],
            "version": VERSION,
        }
        for row in feature_rows
    }

    ecg_qrs = longitudinal_audit["tables"]["ECG"]["measurements"]["QRSINTERV"]
    ecg_pr = longitudinal_audit["tables"]["ECG"]["measurements"]["PRINTERV"]
    structural = [
        {
            "issue": "documented_trial_structural_absence",
            "columns": ["ECG.QRSINTERV", "ECG.PRINTERV"],
            "detail": (
                "Documented as structurally absent in trial domain; exclude from F_SHARED by default. "
                f"Registry training support: QRSINTERV nonblank={ecg_qrs['nonblank_records']} records/"
                f"{ecg_qrs['patients_with_any_valid_measurement']} patients; PRINTERV nonblank={ecg_pr['nonblank_records']} records/"
                f"{ecg_pr['patients_with_any_valid_measurement']} patients. "
                "Synthetic test placeholders are not evidence of trial availability."
            ),
        },
        {
            "issue": "documented_schema_absent_slots",
            "columns": ["SAEHLG_13", "SAEHLG_22", "CMATC_65"],
            "detail": "Columns are absent from the supplied schema entirely; no values fabricated.",
        },
        {
            "issue": "zero_only_training_support",
            "count": len(zero_only),
            "columns": zero_only,
            "detail": (
                "THERAPY5 + 56 CMATC_* slots are complete constant-zero; 3 SAEHLG_* slots "
                "(10,29,37) are zero-or-missing. None are all-missing columns; exclude as unsupported "
                "and never infer alias mappings."
            ),
        },
        {
            "issue": "synthetic_test_placeholder_warning",
            "detail": (
                "The six test rows are synthetic schema fixtures (3 trial/3 registry) and are excluded "
                "from all distribution, missingness, prevalence, importance and performance estimates."
            ),
        },
    ]

    manifest = {
        "schema_version": "m2-feature-space-manifest-v1",
        "version": VERSION,
        "status": STATUS,
        "scope": {
            "training_domain": "registry STUDYTYPE=2 only (n=1,146)",
            "trial_labels_available": False,
            "trial_distribution_estimated": False,
            "test_placeholders_used_for_estimates": False,
            "outcome_based_selection_performed": False,
            "feature_implementation_or_fitting_performed": False,
        },
        "definitions": {
            "F_SHARED": (
                "Compact training-supported predictors expected to be clinically meaningful in both domains; "
                "draft candidate only, trial support not empirically verifiable locally."
            ),
            "F_REGISTRY": (
                "Additional registry-supported predictors, including documented trial-absent measurements, "
                "sparse masked code slots, collection-dependent counts and acquisition-pattern proxies."
            ),
            "F_HARMONIZED": (
                "Clinically documented transformations intended to reduce collection/encoding differences; "
                "all deterministic, no learned mapping, no anonymized alias inference."
            ),
        },
        "structural_incompatibilities_and_warnings": structural,
        "acquisition_pattern_proxy_warning": (
            "Measurement-frequency, observation-span, missingness and medical-record count/code indicators "
            "may reflect acquisition/monitoring intensity rather than stable clinical risk; keep flagged, "
            "separate and stress-tested, never treat automatically as stable clinical predictors."
        ),
        "raw_column_registry": raw_registry,
        "candidate_feature_spaces": {
            "F_SHARED": shared,
            "F_REGISTRY": registry,
            "F_HARMONIZED": harmonized,
        },
        "candidate_counts": {
            "F_SHARED": len(shared),
            "F_REGISTRY": len(registry),
            "F_HARMONIZED": len(harmonized),
        },
        "raw_column_space_counts": feature_summary["preliminary_feature_space_counts"],
        "preliminary_exclusions": {
            "identifier_excluded": ["USUBJID"],
            "routing_metadata_excluded": ["STUDYTYPE"],
            "zero_only_no_training_support_count": len(zero_only),
            "zero_only_no_training_support_columns": zero_only,
        },
        "uncertainties": [
            "No clinical trial outcomes are available locally; trial feature support/performance cannot be estimated.",
            "Trial collection schedules and missingness may differ structurally from registry; proxy trial distributions from six placeholders are invalid.",
            "Masked clinical codes are opaque; no de-anonymization or alias mapping is inferred.",
            "QTINTERCAT alignment with documented thresholds is reported empirically; no forced correction.",
            "Preliminary spaces require M3/M5 validation including structural masking, missingness sensitivity and paired fold-safe evaluation.",
        ],
    }
    return manifest
