from __future__ import annotations

import hashlib
import json
from pathlib import Path

from novartis_pfs.m12a1.semantic import (
    CTC_GRADE3_DEFINITION,
    CTC_TOTAL_PATIENTS_POSITIVE,
    RADIOLOC_CATEGORIES,
    SEMANTIC_ERRATUM_VERSION,
    build_erratum_markdown,
    corrected_semantic_registry,
)
from novartis_pfs.m12b.config import load_m12b_config, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
ERRATUM = REPO_ROOT / "reports" / "M12A_1_semantic_corrections.md"
CONFIG = REPO_ROOT / "configs" / "m12b_survival_augmentation.json"


def test_m12a1_semantic_registry_facts() -> None:
    assert SEMANTIC_ERRATUM_VERSION == "m12a1-semantic-erratum-v1"
    assert CTC_TOTAL_PATIENTS_POSITIVE == 371
    assert "CTCAE Grade >= 3" in CTC_GRADE3_DEFINITION
    assert "CTCCOUNT" in CTC_GRADE3_DEFINITION
    assert "CTCSOC" in CTC_GRADE3_DEFINITION
    assert "CTCHLG" in CTC_GRADE3_DEFINITION
    assert "unavailable" in CTC_GRADE3_DEFINITION.lower()
    assert RADIOLOC_CATEGORIES == {
        "1": "Lymph nodes",
        "2": "Breast",
        "3": "Brain",
        "4": "Thorax",
        "5": "Abdomen",
        "6": "Other",
    }
    reg = corrected_semantic_registry()
    assert reg["schema_version"] == SEMANTIC_ERRATUM_VERSION
    assert reg["ctc_grade3_adverse_events"]["training_count_positive_total"] == 371
    assert reg["ctc_grade3_adverse_events"]["training_patients_total"] == 1146
    assert reg["radioloc_prior_radiotherapy_location"]["training_unobserved_documented_category"] == {
        "code": "5",
        "label": "Abdomen",
    }
    assert any("METALOC" in x for x in reg["unaffected_masking_governance"]["still_masked_no_identity_inference"])
    assert len(reg["affected_historical_claims"]) == 4
    for item in reg["affected_historical_claims"]:
        assert item["historical_claim"] and item["corrected_claim"]


def test_m12a1_erratum_report_is_current_and_versioned() -> None:
    text = ERRATUM.read_text(encoding="utf-8")
    assert text == build_erratum_markdown()
    assert "m12a1-semantic-erratum-v1" in text
    assert "CTCAE Grade >=3" in text
    assert "371 of 1,146" in text
    assert "Lymph nodes" in text and "Abdomen" in text
    assert "not derivable" in text  # historical-what-was-wrong section
    assert "Do not claim" in text or "was wrong" in text
    config, _ = load_m12b_config(CONFIG)
    assert sha256_file(ERRATUM) == config["integrity_requirements"]["semantic_erratum_sha256"]
    assert config["semantic_corrections"]["ctc_positive_patients_m2"] == 371
    assert config["semantic_corrections"]["radioloc_categories"]["5"] == "Abdomen"
    assert config["semantic_corrections"]["no_toxicity_or_treatment_sequence_experiment_in_m12b"] is True


def test_m12a1_current_governance_docs_corrected() -> None:
    schema = (REPO_ROOT / "docs" / "DATA_SCHEMA.md").read_text(encoding="utf-8")
    assert "CTCAE Grade >=3" in schema and "CTCCOUNT" in schema and "CTCSOC" in schema and "CTCHLG" in schema
    assert "RADIOLOC documented masked anatomical location categories" in schema
    assert "1 Lymph nodes" in schema and "5 Abdomen" in schema
    assert "do not say Grade >=3 information is absent/unrecoverable" in schema
    assert "not derivable" not in schema.lower()
    for rel in ("AGENTS.md", "README.md", "docs/ARCHITECTURE.md", "docs/DECISIONS.md", "docs/EXPERIMENTS.md", "docs/ROADMAP.md", "docs/STATUS.md", "docs/VALIDATION.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "M12A.1" in text, rel
    dec = (REPO_ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "ADR-060" in dec and "ADR-061" in dec
    assert "no additional dataset-specific" in dec
    assert "public Kaggle forums" in dec


def test_m12a1_preserves_historical_evidence_and_no_toxicity_experiment() -> None:
    config, _ = load_m12b_config(CONFIG)
    preserved = config["integrity_requirements"]["preserved_tracked_files_sha256"]
    for rel in (
        "src/novartis_pfs/features/m5_factory.py",
        "reports/m5_feature_space_manifest.json",
        "configs/m12a_data_centric_research.json",
        "reports/m12a_existing_data_opportunity_audit.json",
        "reports/M12A_data_centric_research_audit.md",
        "configs/k03_calibration.json",
        "notebooks/k03_three_family_ensemble.ipynb",
        "notebooks/k04_1a_native_runtime_ensemble.ipynb",
    ):
        assert rel in preserved
        assert sha256_file(REPO_ROOT / rel) == preserved[rel], rel
    for rel, digest in config["integrity_requirements"]["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == digest, rel
    # No toxicity/prior-sequence feature campaign in M12B generation config.
    perturb_cols = config["generator_config"]["method_a_perturb_raw_columns"]
    flat = {c for v in perturb_cols.values() for c in v}
    assert not any(c.startswith(("CTC", "SAE")) for c in flat)
    assert not any("prior" in c.lower() for c in flat)
    # No patient identifiers in erratum.
    train_ids = set()
    import csv
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(row["USUBJID"])
    assert not any(pid in ERRATUM.read_text(encoding="utf-8") for pid in train_ids)
