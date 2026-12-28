from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m12a.config import (
    M12A_ALLOWED_CLASSIFICATIONS,
    M12A_ALLOWED_STOP_CONDITIONS,
    M12A_EXPECTED_DELIVERABLES,
    load_m12a_config,
    sha256_file,
)
from novartis_pfs.m12a.support import ELIGIBILITY_COLUMNS, HARMONIZATION_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m12a_data_centric_research.json"
EXPECTED_HASHES = {
    "configs/m12a_data_centric_research.json": "ed9d5a5992616251aa9d31f0cc1f860598d6ce3014a038bce1d1a030877c02f4",
    "reports/m12a_existing_data_opportunity_audit.json": "072fcdd3cf73a04021ced27700231cde779dd9dc8f6b58f0b579317959b46412",
    "reports/m12a_external_dataset_registry.json": "2207583369b226ea9a8c5b80a48e830853ca9c22f1fe1a145e774d1f5a4777bd",
    "reports/m12a_external_data_eligibility.csv": "8af6625a8bb2c547fd51c0e16f596cbe4f2965eeebfac73280c8bb6fe076b9f5",
    "reports/m12a_clinical_harmonization_matrix.csv": "bf72391cfd82c1a9f0ec433468dc32dc53aa7ff72c0f7048840147d55495f7e7",
    "reports/m12a_augmentation_feasibility.json": "40fa87c854487f825ab2c6a044658b229718d9c73c6d54b276439879d7f7b857",
    "reports/m12a_validation_protocol.json": "b86be56ac50f2c94f99cec18c7f1a6bd92a171456934c240f9f03023307ac531",
    "reports/M12A_data_centric_research_audit.md": "789343d2b2e67e8f2e215b3e3de9a22ccfb204bb6792c724c8c3f4d89e21b0f7",
}
JSON_REPORTS = (
    "reports/m12a_existing_data_opportunity_audit.json",
    "reports/m12a_external_dataset_registry.json",
    "reports/m12a_augmentation_feasibility.json",
    "reports/m12a_validation_protocol.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m12a_deliverables_hashes_and_canonical_json() -> None:
    assert set(EXPECTED_HASHES) == set(M12A_EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    config, sha = load_m12a_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m12a_data_centric_research.json"]
    for rel in JSON_REPORTS:
        p = REPO_ROOT / rel
        raw = p.read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
        assert payload["schema_version"] == "m12a-audit-v1"
        assert payload["milestone"] == "M12A"
        assert payload["date"] == "2026-12-26"
        assert payload["config_sha256"] == sha
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_m12a_aggregate_only_no_patient_identifiers() -> None:
    train_ids: set[str] = set()
    with (REPO_ROOT / "data/train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in M12A_EXPECTED_DELIVERABLES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & train_ids) == [], rel


def test_m12a_stage_a_audit_content_and_evidence() -> None:
    cfg, _ = load_m12a_config(CONFIG_PATH)
    stage_a = _load("reports/m12a_existing_data_opportunity_audit.json")
    assert stage_a["scope"]["confirmation_outcomes_accessed"] is False
    assert stage_a["scope"]["new_models_trained"] is False
    assert stage_a["baseline_dataset_summary"]["training_patients"] == 1146
    assert stage_a["baseline_dataset_summary"]["training_events"] == 606
    assert stage_a["baseline_dataset_summary"]["training_censored"] == 540
    assert stage_a["baseline_dataset_summary"]["development_patients"] == 974
    assert stage_a["baseline_dataset_summary"]["confirmation_patients"] == 172
    mods = stage_a["available_modalities"]
    assert len(mods["supplementary_tables"]) == 8
    assert {t["table"] for t in mods["supplementary_tables"]} == {
        "VS.csv", "ECOG.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv"
    }
    inv = stage_a["feature_inventory_and_exclusions"]
    assert inv["acquisition_sensitive_feature_count"] == 65
    assert inv["partial_record_dependent_features_count"] == 40
    assert inv["clinical_value_without_explicit_acquisition_proxy_count"] == 106
    assert inv["zero_support_raw_columns_excluded_count"] == 60
    assert len(inv["zero_support_raw_columns_excluded"]) == 60
    assert "THERAPY5" in inv["zero_support_raw_columns_excluded"]
    # Excluded acquisition blocks and grade >=3 limitation audited.
    groups = " ".join(g["group"] for g in inv["excluded_or_restricted_feature_groups"])
    assert "QRSINTERV / PRINTERV" in groups
    assert "safety/medical-history/concomitant-medication" in groups
    assert "grade >=3" in groups
    assert "masked clinical code identity mappings" in groups
    # Deployed components and blocks.
    dep = stage_a["deployed_architecture_inventory"]
    assert set(dep["components"]) == {
        "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"
    }
    assert dep["components"]["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert dep["components"]["component_b_xgbcox_ecog"]["production_encoded_feature_count"] == 39
    assert dep["components"]["component_c_rank_transfer"]["raw_feature_count"] == 146
    assert "safety" not in dep["blocks_not_in_deployed_architecture"] or dep["blocks_not_in_deployed_architecture"]["safety"]["feature_count"] == 12
    assert set(dep["blocks_not_in_deployed_architecture"]) == {"safety", "medical_history", "concomitant_med", "acquisition"}
    # Underutilized domain assessment covers required domains.
    domains = " ".join(item["domain"] for item in stage_a["underutilized_clinical_information_assessment"])
    for phrase in (
        "Serious adverse events",
        "Grade >=3 adverse events",
        "Medical history",
        "Concomitant medication",
        "Prior treatment sequences",
        "Longitudinal clinical measurements",
        "Clinical combinations",
    ):
        assert phrase in domains
    # Hypothesis register includes rejected/weak/supported and incomplete findings.
    hyps = {h["hypothesis_id"]: h for h in stage_a["hypothesis_evidence_register"]}
    assert len(hyps) == 12
    assert hyps["H01_baseline_clinical_signal"]["status"] == "strongly_supported_in_registry_development"
    assert hyps["H05_safety_medical_history_concomitant_med_signal"]["status"].startswith("not_supported")
    assert hyps["H07_foundation_model_transfer"]["status"] == "negative_in_available_CPU_evidence"
    assert hyps["H11_observation_dropout_thinning_augmentation"]["status"] == "weak_or_negative"
    assert hyps["H12_variance_reduction_bagging_subsampling"]["status"] == "negative"
    assert stage_a["prioritized_opportunity_assessment"]["highest_priority_data_centric_opportunities"]
    assert stage_a["incomplete_earlier_research_relevance"]
    # Source provenance hashes match existing accepted reports.
    for rel, digest in stage_a["evidence_provenance"]["files"].items():
        assert sha256_file(REPO_ROOT / rel) == digest, rel
    assert len(stage_a["evidence_provenance"]["files"]) == len(cfg["stage_a_specification"]["source_reports"])


def test_m12a_external_registry_and_eligibility_csv() -> None:
    cfg, _ = load_m12a_config(CONFIG_PATH)
    reg = _load("reports/m12a_external_dataset_registry.json")
    assert reg["search_date"] == "2026-12-26"
    assert len(reg["sources"]) == 9
    assert len(reg["search_queries_log"]) >= 10
    assert reg["unsuccessful_searches"]
    allowed = set(M12A_ALLOWED_CLASSIFICATIONS)
    by_id = {s["dataset_id"]: s for s in reg["sources"]}
    for src in reg["sources"]:
        assert src["classification"] in allowed
        assert src["source_links"] and all(u.startswith("http") for u in src["source_links"])
        assert src["license_evidence"]
        assert src["independence_assessment"]
        assert src["endpoint_definition"]
        assert src["recommended_use"]
        assert src["verification_status"]
    e01 = by_id["E01_MSK_CHORD_2024"]
    assert e01["classification"] == "REQUIRES_LICENSE_CLARIFICATION"
    assert "BY-NC-ND 4.0" in e01["license_name"]
    assert e01["usable_population_size_verified"]["value"] == 5368
    assert "c3b2da6168" in e01["provenance_and_version"]
    assert any(e["value"] == 2881 for e in e01["usable_population_size_estimated"])
    assert "death" in e01["endpoint_definition"].lower()
    e02 = by_id["E02_GENIE_BPC_BRCA_V1"]
    assert e02["classification"] == "RESTRICTED_ACCESS"
    assert e02["usable_population_size_verified"]["value"] == 1130
    assert e02["registration_required"] is True
    assert "no redistribute" in e02["license_evidence"].lower() or "not redistribute" in e02["license_evidence"].lower()
    e03 = by_id["E03_FIGSHARE_CDK46_CTDNA"]
    assert e03["classification"] == "ELIGIBLE_PENDING_ARCHITECT_APPROVAL"
    assert e03["usable_population_size_verified"]["value"] == 45
    assert e03["license_name"].startswith("CC0")
    assert "progression OR death" in e03["endpoint_definition"]
    e04 = by_id["E04_PROJECT_DATA_SPHERE"]
    assert e04["classification"] == "RESTRICTED_ACCESS"
    assert e04["registration_required"] is True
    assert by_id["E06_METABRIC"]["classification"] == "CLINICALLY_INCOMPATIBLE"
    assert by_id["E07_TCGA_BRCA"]["classification"] == "CLINICALLY_INCOMPATIBLE"
    assert by_id["E09_ZENODO_18517072"]["classification"] == "REJECTED"
    assert reg["ranking"] == cfg["decision"]["ranked_external_dataset_shortlist"]
    assert reg["compliance_summary"]["no_source_approved_for_acquisition"] is True
    assert reg["compliance_summary"]["no_patient_identification_or_linkage_performed"] is True
    assert reg["compliance_summary"]["no_external_terms_or_agreements_accepted"] is True
    assert set(reg["classification_counts"]) == {
        "CLINICALLY_INCOMPATIBLE", "ELIGIBLE_PENDING_ARCHITECT_APPROVAL", "REJECTED",
        "REQUIRES_LICENSE_CLARIFICATION", "RESTRICTED_ACCESS",
    }
    # Eligibility CSV matches registry and has exact columns/no CRLF.
    assert EXPECTED_HASHES["reports/m12a_external_data_eligibility.csv"] == sha256_file(
        REPO_ROOT / "reports/m12a_external_data_eligibility.csv"
    )
    raw = (REPO_ROOT / "reports/m12a_external_data_eligibility.csv").read_bytes()
    assert b"\r\n" not in raw
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    assert list(rows[0].keys()) == ELIGIBILITY_COLUMNS
    assert len(rows) == 9
    assert [r["dataset_id"] for r in rows] == [s["dataset_id"] for s in sorted(reg["sources"], key=lambda s: int(s["rank"]))]
    for row in rows:
        src = by_id[row["dataset_id"]]
        assert row["classification"] == src["classification"]
        assert row["license_name"] == src["license_name"]
        assert json.loads(row["recommended_use_json"]) == src["recommended_use"]


def test_m12a_harmonization_and_validation_protocol() -> None:
    cfg, sha = load_m12a_config(CONFIG_PATH)
    reg = _load("reports/m12a_external_dataset_registry.json")
    raw_h = (REPO_ROOT / "reports/m12a_clinical_harmonization_matrix.csv").read_bytes()
    assert b"\r\n" not in raw_h
    h_rows = list(csv.DictReader(raw_h.decode("utf-8").splitlines()))
    assert list(h_rows[0].keys()) == HARMONIZATION_COLUMNS
    assert len(h_rows) == 9
    assert {r["dataset_id"] for r in h_rows} == {s["dataset_id"] for s in reg["sources"]}
    for row in h_rows:
        assert row["classification"] in M12A_ALLOWED_CLASSIFICATIONS
        assert row["recommended_use"]
        assert row["blocker"]
    # Key harmonization rows preserve endpoint/death separation caution.
    by_id = {r["dataset_id"]: r for r in h_rows}
    assert "death" in by_id["E01_MSK_CHORD_2024"]["blocker"].lower() or "death" in by_id["E01_MSK_CHORD_2024"]["documented_progression_indicator"].lower()
    assert "death" in by_id["E02_GENIE_BPC_BRCA_V1"]["endpoint_compatibility"].lower() or "documented" in by_id["E02_GENIE_BPC_BRCA_V1"]["endpoint_compatibility"].lower()
    assert "death" in by_id["E03_FIGSHARE_CDK46_CTDNA"]["endpoint_compatibility"].lower() or "death" in by_id["E03_FIGSHARE_CDK46_CTDNA"]["documented_progression_indicator"].lower()
    assert by_id["E06_METABRIC"]["day99_landmark_feasible"] == "no"
    assert by_id["E07_TCGA_BRCA"]["day99_landmark_feasible"] == "no"
    val = _load("reports/m12a_validation_protocol.json")
    assert val["config_sha256"] == sha
    assert val["executed_in_m12a"] is False
    assert val["confirmation_outcomes_reopened"] is False
    assert val["exploratory_status"] is True
    assert val["candidate_panel_predeclared_before_execution"] is True
    assert val["frozen_research_population"]["development_patients"] == 974
    assert val["frozen_research_population"]["development_events"] == 515
    assert val["frozen_research_population"]["development_censored"] == 459
    assert val["frozen_research_population"]["confirmation_patients"] == 172
    assert val["frozen_research_population"]["confirmation_status"].lower().find("not") >= 0
    assert val["frozen_research_population"]["m3_config_sha256"] == sha256_file(REPO_ROOT / "configs/m3_validation.json")
    assert val["frozen_research_population"]["m3_fold_manifest_sha256"] == sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json")
    refs = val["references"]["development_reference"]
    assert refs["clean_primary"] == pytest.approx(0.649927529242)
    assert refs["worst_frozen_primary"] == pytest.approx(0.642222758886)
    assert refs["mean_frozen_primary"] == pytest.approx(0.647185483631)
    assert refs["worst_schedule_primary"] == pytest.approx(0.645894920163)
    assert refs["mean_schedule_primary"] == pytest.approx(0.6481294850005713)
    assert refs["same_fold_2027_primary"] == pytest.approx(0.6565124612100831)
    assert val["references"]["production_reference"]["candidate"].startswith("K04.1a")
    assert val["references"]["historical_confirmation_context"]["k03_confirmation_c_index"] == pytest.approx(0.6056842105263158)
    assert val["references"]["historical_confirmation_context"]["inconclusive"] is True
    assert "RECOMMEND_RETAIN_K03" in json.dumps(val["historical_confirmation_record"]["recommendation"])
    canonical = val["prospective_canonical_representation"] if "prospective_canonical_representation" in val else val["m12c_external_transfer_design"]["prospective_canonical_representation"]
    for field in (
        "treatment_start_time_origin", "day99_eligibility_flag_and_reason",
        "documented_progression_flag_and_day_relative_to_treatment_start",
        "censoring_flag_and_last_observation_day", "source_domain_indicator",
    ):
        assert any(field in str(x) for x in canonical["required_fields"]), field
    assert val["m12c_external_transfer_design"]["precondition"].startswith("written license")
    assert len(val["m12c_external_transfer_design"]["bounded_m12c_candidate_panel_if_approved"]) == 4
    assert val["proposed_m12b_m12c_scope_after_review"]["no_automatic_promotion"] is True


def test_m12a_augmentation_feasibility_panel() -> None:
    cfg, sha = load_m12a_config(CONFIG_PATH)
    aug = _load("reports/m12a_augmentation_feasibility.json")
    assert aug["config_sha256"] == sha
    assert aug["status"] == "feasibility_design_only_not_executed"
    assert aug["experiments_executed_in_m12a"] is False
    assert aug["cpu_only"] is True
    assert aug["bounded_ratio_panel"] == [0, 1, 3]
    methods = {m["method_id"]: m for m in aug["methods"]}
    assert list(methods) == ["A", "B", "C", "D", "E"]
    for mid in ("A", "B", "C", "D"):
        assert methods[mid]["cpu_compatible"] is True
        assert set(methods[mid]["required_packages"]) <= {"python_stdlib", "numpy", "pandas", "scipy", "xgboost"}
        assert methods[mid]["difference_from_m7"]
    assert methods["E"]["method_id"] == "E"
    assert "not present in the verified Kaggle native CPU runtime" in methods["E"]["description"] or "not present" in methods["E"]["description"]
    assert methods["E"]["decision"] == "deferred_not_authorized"
    # Explicitly distinguish from prior M7 thinning/dropout.
    prior = aug["prior_augmentation_evidence"]
    assert "removal" in prior["what_was_done"].lower() or "dropout" in prior["what_was_done"].lower()
    assert "no new" in prior["what_was_done"].lower()
    assert "not" in prior["distinction"].lower() and "thinning" in prior["distinction"].lower()
    assert "M7" in prior["source"]
    assert aug["prior_augmentation_measured_outcomes_extracted"]["M7_AFT_ECOG_MOD"]["primary"] == pytest.approx(0.643278084956)
    panel = aug["bounded_m12b_candidate_panel"]
    assert len(panel) == 7
    assert [p["candidate_id"] for p in panel][0] == "REF_K03_CLEAN"
    methods_used = {p["method"] for p in panel}
    assert methods_used == {"none", "A", "B", "C", "D"}
    assert {p["synthetic_ratio"] for p in panel} == {0, 1, 3}
    assert all(p["synthetic_ratio"] in aug["bounded_ratio_panel"] for p in panel)
    diag = " ".join(aug["synthetic_quality_and_privacy_diagnostics"]).lower()
    for phrase in ("fold-local", "clinical constraint", "duplicate", "event fraction", "discriminator", "never enter validation"):
        assert phrase in diag, phrase
    assert "10-30 minutes" in aug["estimated_implementation_cost_and_resources"]["M12B_compute_estimate"]
    assert aug["explicitly_not_evaluated"]


def test_m12a_markdown_report_docs_and_decision() -> None:
    cfg, sha = load_m12a_config(CONFIG_PATH)
    md = (REPORTS / "M12A_data_centric_research_audit.md").read_text(encoding="utf-8")
    for required in (
        "## 2. Stage A",
        "## 3. Stage B/C",
        "## 4. Stage D",
        "## 5. Stage E",
        "## 6. Stage F",
        "## 7. Decision report",
        "PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED",
        sha,
    ):
        assert required in md, required
    assert cfg["decision"]["stop_condition"] in M12A_ALLOWED_STOP_CONDITIONS
    assert cfg["decision"]["stop_condition"] == "PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED"
    assert cfg["decision"]["external_acquisition_authorized_in_m12a"] is False
    # Required docs updated with M12A/ADR-059.
    for rel in (
        "AGENTS.md",
        "README.md",
        "docs/ARCHITECTURE.md",
        "docs/DECISIONS.md",
        "docs/EXPERIMENTS.md",
        "docs/ROADMAP.md",
        "docs/STATUS.md",
        "docs/VALIDATION.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "M12A" in text, rel
    dec = (REPO_ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "ADR-059" in dec
    assert "CPU-only" in dec
    assert "external-data approval gate" in dec.lower() or "external-data approval" in dec.lower()
    # No new Kaggle notebook or submission created.
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb",
        "k02_xgb_aft_ecog.ipynb",
        "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m12a_protected_accepted_artifacts_unchanged() -> None:
    cfg, _ = load_m12a_config(CONFIG_PATH)
    integrity = cfg["integrity_requirements"]
    for rel, expected in integrity["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integrity["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integrity["private_confirmation_artifacts_sha256"].items():
        p = REPO_ROOT / rel
        if p.is_file():
            assert sha256_file(p) == expected, rel
    assert sha256_file(REPO_ROOT / "configs/m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert sha256_file(REPO_ROOT / "reports/m9_4_confirmation_evaluation.json") == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
    assert sha256_file(REPO_ROOT / "reports/M9_4B_confirmation_evaluation.md") == "b93556e1b4ef2a1dcae8675d7c527fe77feecabde1f95a2d2c871d67f7413c8e"
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "configs/k04_1a_kaggle_native_runtime.json") == "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb"
    assert sha256_file(REPO_ROOT / "configs/kaggle_native_runtime_profile_registry.json") == "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
    assert sha256_file(REPO_ROOT / "notebooks/k04_1a_native_runtime_ensemble.ipynb") == "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7"
    assert len(integrity["preserved_tracked_files_sha256"]) == 476
    assert len(integrity["raw_csv_files_sha256"]) == 19
    assert len(integrity["private_confirmation_artifacts_sha256"]) == 4
    assert not (REPO_ROOT / "artifacts/m9_4/confirmation_execution/evaluation_execution.lock").exists()
