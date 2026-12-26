from __future__ import annotations

import copy
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.m5_factory import (
    CMATC_COLUMNS,
    CTCSOC_COLUMNS,
    CTCHLG_COLUMNS,
    MHSOC_COLUMNS,
    MHHLG_COLUMNS,
    SAEHLG_COLUMNS,
    SAESOC_COLUMNS,
    M5FeatureSources,
)
from novartis_pfs.m12c.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    CANDIDATE_ORDER,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_CONFIG_SCHEMA,
    M12C_MILESTONE,
    M12C_STARTING_CHECKPOINT,
    NEW_FEATURE_BLOCK_SCENARIOS,
    M12CConfigError,
    load_m12c_config,
    sha256_file,
)
from novartis_pfs.m12c.external import (
    E03_EXPECTED_MD5,
    E03_EXPECTED_SHA256,
    E03_EXPECTED_SIZE,
    build_qualification_reports,
    md5_bytes,
    parse_xlsx_stdlib,
    sha256_bytes,
    verify_figshare_metadata,
    verify_public_file_bytes,
)
from novartis_pfs.m12c.features import (
    ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS,
    ALL_NEW_COLUMNS,
    BASE_COMPACT_COLUMNS,
    CANDIDATE_BLOCKS,
    HISTORY_COLUMNS,
    HISTORY_SLOT_COLUMNS,
    INTERACTION_COLUMNS,
    PRIOR_COLUMNS,
    PRIOR_MED_COLUMNS,
    PRIOR_RAD_COLUMNS,
    TOX_CODED_COLUMNS,
    TOX_COMPACT_COLUMNS,
    build_history_medication_block,
    build_interaction_block,
    build_prior_block,
    build_toxicity_block,
    candidate_feature_columns,
    m12c_feature_manifest,
)
from novartis_pfs.m12c.runner import verify_protected_evidence
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m12c_clinical_information_recovery.json"


@pytest.fixture(scope="module")
def m12c_bundle():
    config, sha = load_m12c_config(CONFIG_PATH)
    return config, sha


def _minimal_raw_main(ids: list[str]) -> pd.DataFrame:
    cols = {
        "USUBJID": ids,
        "AEACNRIB": [""] * len(ids),
        "CTCCOUNT": ["0"] * len(ids),
        "SAECOUNT": ["0"] * len(ids),
        "MHCOUNT": ["0"] * len(ids),
        "CMCOUNT": ["0"] * len(ids),
    }
    for c in list(CTCSOC_COLUMNS) + list(CTCHLG_COLUMNS) + list(SAESOC_COLUMNS) + list(SAEHLG_COLUMNS) + list(MHSOC_COLUMNS) + list(MHHLG_COLUMNS) + list(CMATC_COLUMNS):
        cols[c] = ["0"] * len(ids)
    # include all present CMATC raw slots needed by stress operator if any
    for i in range(1, 71):
        if i != 65 and f"CMATC_{i}" not in cols:
            cols[f"CMATC_{i}"] = ["0"] * len(ids)
    return pd.DataFrame(cols)


def _minimal_base(ids: list[str]) -> pd.DataFrame:
    data = {c: [0.0] * len(ids) for c in BASE_COMPACT_COLUMNS}
    data["ecog_baseline"] = [1.0, 2.0, 0.0][: len(ids)] if len(ids) == 3 else [1.0] * len(ids)
    data["ecog_worst"] = [1.0, 3.0, 1.0][: len(ids)] if len(ids) == 3 else [1.0] * len(ids)
    for c in ("therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"):
        data[c] = [1.0] * len(ids)
    return pd.DataFrame(data)


def _make_xlsx(sheets: list[tuple[str, list[list[object]]]]) -> bytes:
    # Minimal xlsx writer using inline strings; satisfies the stdlib parser contract.
    def col_letter(idx: int) -> str:
        s = ""
        idx += 1
        while idx:
            idx, rem = divmod(idx - 1, 26)
            s = chr(65 + rem) + s
        return s

    def esc(v: object) -> str:
        return (
            str(v)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(
                f'<sheet name="{esc(name)}" sheetId="{i+1}" r:id="rId{i+1}"/>'
                for i, (name, _rows) in enumerate(sheets)
            )
            + "</sheets></workbook>",
        )
        rels = "".join(
            f'<Relationship Id="rId{i+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i+1}.xml"/>'
            for i in range(len(sheets))
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + rels
            + '<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/></Relationships>',
        )
        z.writestr("xl/sharedStrings.xml", '<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"/>')
        for i, (_name, rows) in enumerate(sheets):
            row_xml = []
            for r_idx, row in enumerate(rows, start=1):
                cells = []
                for c_idx, val in enumerate(row):
                    ref = f"{col_letter(c_idx)}{r_idx}"
                    if val is None or val == "":
                        continue
                    if isinstance(val, (int, float)):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc(val)}</t></is></c>')
                row_xml.append(f'<row r="{r_idx}">' + "".join(cells) + "</row>")
            z.writestr(
                f"xl/worksheets/sheet{i+1}.xml",
                '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                + "".join(row_xml)
                + "</sheetData></worksheet>",
            )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Config contract and feature manifest tests
# ---------------------------------------------------------------------------


def test_m12c_config_contract_and_hash(m12c_bundle) -> None:
    config, sha = m12c_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40"
    assert config["schema_version"] == M12C_CONFIG_SCHEMA
    assert config["milestone"] == M12C_MILESTONE
    assert config["starting_checkpoint"] == M12C_STARTING_CHECKPOINT
    assert [c["candidate_id"] for c in config["candidate_panel"]] == list(CANDIDATE_ORDER)
    assert len(config["candidate_panel"]) == 7
    assert config["component_model_config"]["ensemble_weights"] == {c: 0.3333333333333333 for c in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer")}
    assert config["component_model_config"]["component_c_policy"] == "accepted_k03_rank_transfer_fixed_for_all_candidates"
    assert config["preprocessing"]["fold_local_training_only"] is True
    assert config["preprocessing"]["acquisition_restricted"] is False
    assert list(config["stress_protocol"]["existing_frozen_scenarios"]) == list(FROZEN_ROBUSTNESS_SCENARIOS)
    assert list(config["stress_protocol"]["existing_schedule_scenarios"]) == list(FROZEN_SCHEDULE_SCENARIOS)
    assert list(config["stress_protocol"]["new_feature_block_scenarios"]) == list(NEW_FEATURE_BLOCK_SCENARIOS)
    assert list(config["stress_protocol"]["all_scenarios"]) == list(ALL_SCENARIOS)
    assert len(ALL_ROBUSTNESS_SCENARIOS) == 19 and len(ALL_SCENARIOS) == 26
    assert config["semantic_corrections"]["version"] == "m12a1-semantic-erratum-v1"
    assert "CTCAE Grade >= 3" in config["semantic_corrections"]["ctc_definition"]
    assert config["semantic_corrections"]["radioloc_categories"]["5"] == "Abdomen"
    assert config["external_e03_qualification"]["eligible_for_m12c_training"] is False
    assert config["external_e03_qualification"]["eligible_for_m12c_external_validation"] is False
    assert config["external_e03_qualification"]["public_file_sha256"] == E03_EXPECTED_SHA256
    assert config["external_e03_qualification"]["qualification_report_sha256"] == sha256_file(REPO_ROOT / "reports/m12c_external_asset_qualification.json")
    assert config["external_e03_qualification"]["compatibility_report_sha256"] == sha256_file(REPO_ROOT / "reports/m12c_external_schema_compatibility.json")
    for c in config["candidate_panel"]:
        cid = c["candidate_id"]
        assert c["raw_feature_count"] == len(candidate_feature_columns(cid))
        assert c["blocks"] == list(CANDIDATE_BLOCKS[cid])
    expected_counts = {"M12C_TOXICITY_COMPACT": 51, "M12C_TOXICITY_CODED": 146, "M12C_PRIOR_SEQUENCE": 117, "M12C_HISTORY_MEDICATION": 149, "M12C_COMBINED_CLINICAL": 352, "M12C_COMBINED_INTERACTIONS": 362}
    for c in config["candidate_panel"]:
        if c["candidate_id"] != "REF_K03_CLEAN":
            assert c["raw_feature_count"] == expected_counts[c["candidate_id"]]
    assert config["expected_k03_reference"] == EXPECTED_K03_REFERENCE
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 518
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert config["expected_deliverables"] == list(EXPECTED_DELIVERABLES)


def test_m12c_config_mutations_fail_loudly(m12c_bundle, tmp_path: Path) -> None:
    config, _ = m12c_bundle
    mutations = []
    for mutate in (
        lambda c: c.__setitem__("schema_version", "bad"),
        lambda c: c.__setitem__("milestone", "M12B"),
        lambda c: c.__setitem__("starting_checkpoint", "0" * 40),
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_new_dependencies", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_external_patient_data_training", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_confirmation_access_or_rescoring", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_public_forum_disclosure", False),
        lambda c: c["scope_and_constraints"].__setitem__("allowed_packages", ["numpy", "torch"]),
        lambda c: c["runtime_policy"].__setitem__("kaggle_install_dependencies", ["torch"]),
        lambda c: c["runtime_policy"]["verified_native_kaggle_cpu_runtime"].__setitem__("scipy", "1.18.1"),
        lambda c: c["semantic_corrections"].__setitem__("version", "bad"),
        lambda c: c["semantic_corrections"].__setitem__("ctc_definition", "no grade definition"),
        lambda c: c["semantic_corrections"]["radioloc_categories"].__setitem__("5", "Other"),
        lambda c: c["semantic_corrections"].__setitem__("uses_corrected_ctc_semantics", False),
        lambda c: c["external_e03_qualification"].__setitem__("eligible_for_m12c_training", True),
        lambda c: c["external_e03_qualification"].__setitem__("eligible_for_m12c_external_validation", True),
        lambda c: c["external_e03_qualification"].__setitem__("restricted_companion_acquired", True),
        lambda c: c["external_e03_qualification"].__setitem__("provider_contact_performed", True),
        lambda c: c["external_e03_qualification"].__setitem__("public_file_sha256", "0" * 64),
        lambda c: c["candidate_panel"].pop(),
        lambda c: c["candidate_panel"][1].__setitem__("raw_feature_count", 999),
        lambda c: c["candidate_panel"][1].__setitem__("blocks", []),
        lambda c: c["candidate_panel"][1].__setitem__("candidate_id", "WRONG"),
        lambda c: c["component_model_config"]["ensemble_weights"].__setitem__("component_a_aft_ecog", 0.5),
        lambda c: c["component_model_config"].__setitem__("component_c_policy", "tuned"),
        lambda c: c["component_model_config"].__setitem__("num_boost_round", 200),
        lambda c: c["component_model_config"]["component_a_params"].__setitem__("max_depth", 3),
        lambda c: c["component_model_config"]["component_b_params"].__setitem__("min_child_weight", 1.0),
        lambda c: c["component_model_config"].__setitem__("component_c_params", {"l2": 0.1, "max_iter": 400}),
        lambda c: c["preprocessing"].__setitem__("policy", "m4_compatible"),
        lambda c: c["preprocessing"].__setitem__("fold_local_training_only", False),
        lambda c: c["preprocessing"].__setitem__("acquisition_restricted", True),
        lambda c: c["stress_protocol"]["existing_frozen_scenarios"].pop(),
        lambda c: c["stress_protocol"]["existing_schedule_scenarios"].pop(),
        lambda c: c["stress_protocol"]["new_feature_block_scenarios"].pop(),
        lambda c: c["stress_protocol"].__setitem__("outcomes_unchanged_in_all_stresses", False),
        lambda c: c["stress_protocol"].__setitem__("same_fitted_model_and_preprocessing_state_across_stresses", False),
        lambda c: c["quality_and_leakage_gates"].__setitem__("day99_temporal_eligibility_enforced", False),
        lambda c: c["quality_and_leakage_gates"].__setitem__("row_order_invariance_verified", False),
        lambda c: c["stage_b_screening_rules"].__setitem__("repeat_seed", 2028),
        lambda c: c["stage_b_screening_rules"]["clean_route"].__setitem__("clean_delta_min", 0.002),
        lambda c: c["stage_b_screening_rules"]["clean_route"].__setitem__("minimum_nonnegative_folds", 3),
        lambda c: c["stage_b_screening_rules"]["clean_route"].__setitem__("worst_robustness_delta_min", -0.01),
        lambda c: c["stage_b_screening_rules"]["robustness_route"].__setitem__("worst_robustness_delta_min", 0.004),
        lambda c: c["stage_b_screening_rules"].__setitem__("if_no_candidate_passes", "continue"),
        lambda c: c["stage_c_rules"].__setitem__("route_a_clean_delta_min", 0.005),
        lambda c: c["stage_c_rules"].__setitem__("no_automatic_promotion", False),
        lambda c: c["stage_c_rules"]["bootstrap"].__setitem__("n_resamples", 100),
        lambda c: c["domain_specialization_assessment"].__setitem__("no_routing_notebook_authorized_in_m12c", False),
        lambda c: c["reporting_contract"].__setitem__("aggregate_only", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["integrity_requirements"]["raw_csv_files_sha256"].__setitem__("data/train.csv", "0" * 64),
        lambda c: c["integrity_requirements"].__setitem__("semantic_erratum_sha256", "0" * 64),
        lambda c: c.__setitem__("expected_deliverables", c["expected_deliverables"][:-1]),
    ):
        mutated = copy.deepcopy(config)
        mutate(mutated)
        mutations.append(mutated)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mut_{i}.json"
        p.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(M12CConfigError):
            load_m12c_config(p)
    p = tmp_path / "noncanonical.json"
    p.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    with pytest.raises(M12CConfigError):
        load_m12c_config(p)


def test_m12c_protected_evidence_and_no_patient_identifiers(m12c_bundle) -> None:
    config, _ = m12c_bundle
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_files_verified"] == len(config["integrity_requirements"]["preserved_tracked_files_sha256"])
    assert counts["raw_csvs_verified"] == 19
    assert counts["external_report_hashes_verified"] == 2
    # mutate a protected hash -> verify fails
    mutated = copy.deepcopy(config)
    rel = next(iter(mutated["integrity_requirements"]["preserved_tracked_files_sha256"]))
    mutated["integrity_requirements"]["preserved_tracked_files_sha256"][rel] = "0" * 64
    with pytest.raises(Exception):
        verify_protected_evidence(REPO_ROOT, mutated)
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            train_ids.add(row["USUBJID"])
    import re
    report_files = list(EXPECTED_DELIVERABLES)
    for rel in report_files:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m12c_feature_manifest_and_semantics(m12c_bundle) -> None:
    config, _ = m12c_bundle
    manifest = m12c_feature_manifest()
    by_name = {e["name"]: e for e in manifest}
    assert len(manifest) == 362
    assert set(by_name) == set(BASE_COMPACT_COLUMNS) | set(ALL_NEW_COLUMNS)
    assert len(TOX_COMPACT_COLUMNS) == 21 and len(TOX_CODED_COLUMNS) == 95
    assert len(PRIOR_COLUMNS) == 87 and len(HISTORY_COLUMNS) == 119 and len(INTERACTION_COLUMNS) == 10
    cats = {}
    for e in manifest:
        cats[e["category"]] = cats.get(e["category"], 0) + 1
    assert cats == {
        "shared_clinical_value": 30,
        "registry_supported_documented_clinical_uncertain_trial_portability": 326,
        "explicit_acquisition_or_documentation_sensitive": 6,
    }
    assert set(ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS) == {
        "m12c_tox_ctc_positive_without_detail",
        "m12c_tox_ctc_positive_without_hlg",
        "m12c_tox_sae_positive_without_detail",
        "m12c_tox_sae_positive_without_hlg",
        "m12c_mh_positive_without_any_detail",
        "m12c_mh_positive_without_hlg",
    }
    # Corrected semantics literal and no forbidden or identity-inference feature names.
    assert "CTCAE Grade >= 3" in by_name["m12c_tox_ctc_total"]["formula"]
    assert "M12A.1" in by_name["m12c_tox_ctc_total"]["formula"]
    assert any("CTCAE Grade >= 3" in by_name[n]["rationale"] for n in TOX_COMPACT_COLUMNS)
    for name, e in by_name.items():
        assert name not in {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
        assert isinstance(e["rationale"], str) and e["rationale"].strip()
        assert isinstance(e["formula"], str) and e["formula"].strip()
        assert e["version"] == "m12c-features-v1"
        assert e["support_filtering"].startswith("fold-local")
    for name in TOX_CODED_COLUMNS:
        assert "opaque" in by_name[name]["rationale"] or "identity" in by_name[name]["rationale"]
    for name in HISTORY_SLOT_COLUMNS:
        assert "opaque" in by_name[name]["rationale"] or "identity" in by_name[name]["rationale"] or "masked" in by_name[name]["rationale"]
    for name in PRIOR_MED_COLUMNS:
        assert "opaque" in by_name[name]["rationale"] or "PriorMED" in by_name[name]["rationale"]
    for name in PRIOR_RAD_COLUMNS:
        assert "identity" in by_name[name]["rationale"] or "documented" in by_name[name]["rationale"]
    assert any(e["source_table"] == "PriorRAD.csv" and "Lymph nodes" in e["rationale"] for e in manifest)
    assert any(e["source_table"] == "PriorRAD.csv" and ("5=Abdomen" in e["rationale"] or "5=Abdomen" in e["formula"]) for e in manifest)
    # manifest contains no patient identifiers
    assert not any("CDK0" in json.dumps(e) for e in manifest)


# ---------------------------------------------------------------------------
# Feature builders and stress operators
# ---------------------------------------------------------------------------


def test_m12c_toxicity_and_history_semantics_and_missing_distinction() -> None:
    ids = ["p1", "p2", "p3", "p4", "p5"]
    raw = _minimal_raw_main(ids)
    raw.loc[0, "CTCCOUNT"] = "0"
    raw.loc[1, "CTCCOUNT"] = "2"  # positive total, all literal-zero detail -> pruned/missing detail flag
    raw.loc[2, "CTCCOUNT"] = "2"  # positive total, blank detail -> unavailable detail NaN summaries + flag
    for c in list(CTCSOC_COLUMNS) + list(CTCHLG_COLUMNS):
        raw.loc[2, c] = ""
    raw.loc[3, "CTCCOUNT"] = "2"
    raw.loc[3, "CTCSOC_1"] = "2"
    raw.loc[3, "CTCHLG_1"] = "1"
    raw.loc[4, "CTCCOUNT"] = ""
    raw.loc[1, "SAECOUNT"] = "3"
    raw.loc[1, "AEACNRIB"] = "1"
    raw.loc[2, "AEACNRIB"] = "2"
    raw.loc[3, "AEACNRIB"] = ""
    raw.loc[1, "MHCOUNT"] = "2"
    raw.loc[2, "MHCOUNT"] = "3"
    for c in list(MHSOC_COLUMNS) + list(MHHLG_COLUMNS):
        raw.loc[2, c] = ""
    raw.loc[1, "CMCOUNT"] = "2"
    raw.loc[1, "CMATC_1"] = "2"
    tox = build_toxicity_block(raw, ids)
    hist = build_history_medication_block(raw, ids)
    # zero total semantics
    assert tox.loc[0, "m12c_tox_ctc_total"] == 0
    assert tox.loc[0, "m12c_tox_ctc_positive_without_detail"] == 0
    assert tox.loc[0, "m12c_tox_ctc_soc_nonzero_slot_count"] == 0
    assert tox.loc[0, "m12c_tox_ctc_soc_detail_sum"] == 0
    # positive total with literal zero details -> flagged, summaries zero
    assert tox.loc[1, "m12c_tox_ctc_positive_without_detail"] == 1
    assert tox.loc[1, "m12c_tox_ctc_soc_nonzero_slot_count"] == 0
    # positive total with unavailable blank detail -> summaries NaN, flagged
    assert tox.loc[2, "m12c_tox_ctc_positive_without_detail"] == 1
    assert np.isnan(tox.loc[2, "m12c_tox_ctc_soc_nonzero_slot_count"])
    assert np.isnan(tox.loc[2, "m12c_tox_ctc_soc_detail_sum"])
    assert tox.loc[2, "m12c_tox_ctc_log1p"] == pytest.approx(np.log1p(2.0))
    # positive total with documented nonzero category counts
    assert tox.loc[3, "m12c_tox_ctc_positive_without_detail"] == 0
    assert tox.loc[3, "m12c_tox_ctc_soc_nonzero_slot_count"] == 1
    assert tox.loc[3, "m12c_tox_ctc_soc_detail_sum"] == 2
    assert tox.loc[3, "m12c_tox_ctc_hlg_detail_sum"] == 1
    assert tox.loc[3, "m12c_tox_ctcsoc_slot_01"] == 2
    # missing total -> NaN, not zero
    assert np.isnan(tox.loc[4, "m12c_tox_ctc_total"])
    assert np.isnan(tox.loc[4, "m12c_tox_ctc_positive_without_detail"])
    # AEACNRIB opaque one-hots
    assert tox.loc[1, "m12c_tox_aeacnrib_1"] == 1 and tox.loc[1, "m12c_tox_aeacnrib_2"] == 0
    assert tox.loc[2, "m12c_tox_aeacnrib_1"] == 0 and tox.loc[2, "m12c_tox_aeacnrib_2"] == 1
    assert np.isnan(tox.loc[3, "m12c_tox_aeacnrib_1"]) and np.isnan(tox.loc[3, "m12c_tox_aeacnrib_2"])
    # History semantics: MHCOUNT positive with literal zeros vs blank details
    assert hist.loc[1, "m12c_mh_positive_without_any_detail"] == 1
    assert hist.loc[2, "m12c_mh_positive_without_any_detail"] == 1
    assert np.isnan(hist.loc[2, "m12c_mh_soc_nonzero_slot_count"])
    assert hist.loc[1, "m12c_cm_atc_nonzero_slot_count"] == 1
    assert hist.loc[1, "m12c_cm_atc_detail_sum"] == 2
    # row order invariance for raw main features
    shuffled = raw.sample(frac=1.0, random_state=7).reset_index(drop=True)
    tox2 = build_toxicity_block(shuffled, ids)
    hist2 = build_history_medication_block(shuffled, ids)
    assert tox2.equals(tox) and hist2.equals(hist)


def test_m12c_prior_sequence_semantics_temporal_masking_and_conflicts() -> None:
    ids = ["p1", "p2", "p3", "p4"]
    # p1 has no prior records -> all NaN (not confirmed absence)
    # p2 two ordered regimens: class1 -100..-80 (duration20), class2 -50..-30 (duration20), gap 30; response progression+reason progression
    # p3 same-day two classes at latest start -> multi-class flag and both one-hots; response conflict -> NaN
    # p4 future-dated records >99 masked unavailable for start/end; record_count present
    med = pd.DataFrame([
        ["p2", "1", "-100", "-80", "1", "4", "1"],
        ["p2", "2", "-50", "-30", "1", "2", "2"],
        ["p3", "1", "-20", "-10", "1", "4", "1"],
        ["p3", "2", "-20", "-10", "1", "1", "2"],
        ["p4", "3", "120", "130", "1", "4", "1"],
    ], columns=["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"])
    rad = pd.DataFrame([
        ["p2", "-200", "-190", "1", "5"],  # documented Abdomen category 5 accepted
        ["p2", "-100", "-90", "2", "2"],   # latest breast
        ["p4", "150", "160", "1", "1"],    # future -> masked
    ], columns=["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"])
    sur = pd.DataFrame([
        ["p2", "-300", "0"],
        ["p2", "-200", "1"],
        ["p4", "120", "0"],
    ], columns=["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"])
    prior = build_prior_block({"PriorMED": med, "PriorRAD": rad, "PriorSUR": sur}, ids)
    # p1 missing records -> NaN, never zero
    for c in PRIOR_COLUMNS:
        assert np.isnan(prior.loc[0, c]), c
    # p2 sequence
    assert prior.loc[1, "m12c_prior_med_record_count"] == 2
    assert prior.loc[1, "m12c_prior_med_class_count"] == 2
    assert prior.loc[1, "m12c_prior_med_ordered_transition_count"] == 1
    assert prior.loc[1, "m12c_prior_med_class_switch_count"] == 1
    assert prior.loc[1, "m12c_prior_med_any_class_switch"] == 1
    assert prior.loc[1, "m12c_prior_med_completed_episode_count"] == 2
    assert prior.loc[1, "m12c_prior_med_completed_duration_total"] == 40
    assert prior.loc[1, "m12c_prior_med_treatment_free_interval_max"] == 30
    assert prior.loc[1, "m12c_prior_med_treatment_free_interval_latest"] == 30
    assert prior.loc[1, "m12c_prior_med_latest_class_2"] == 1 and prior.loc[1, "m12c_prior_med_latest_class_1"] == 0
    assert prior.loc[1, "m12c_prior_med_latest_response_favorable"] == 1
    assert prior.loc[1, "m12c_prior_med_latest_reason_progression_induced"] == 0
    assert prior.loc[1, "m12c_prior_med_progression_response_documented_count"] == 1
    assert prior.loc[1, "m12c_prior_med_progression_reason_documented_count"] == 1
    assert prior.loc[1, "m12c_prior_med_progression_response_and_reason_group_count"] == 1
    # p3 same-day ambiguity and response conflict
    assert prior.loc[2, "m12c_prior_med_same_day_multi_class_day_count"] == 1
    assert prior.loc[2, "m12c_prior_med_latest_multi_class_flag"] == 1
    assert prior.loc[2, "m12c_prior_med_latest_class_1"] == 1 and prior.loc[2, "m12c_prior_med_latest_class_2"] == 1
    assert np.isnan(prior.loc[2, "m12c_prior_med_latest_response_progression"])
    assert np.isnan(prior.loc[2, "m12c_prior_med_latest_reason_progression_induced"])
    # p4 future day >99 masked unavailable; record count still present; no future value used
    assert prior.loc[3, "m12c_prior_med_record_count"] == 1
    assert np.isnan(prior.loc[3, "m12c_prior_med_start_day_count"])
    assert np.isnan(prior.loc[3, "m12c_prior_med_latest_start_days_before_baseline"])
    assert np.isnan(prior.loc[3, "m12c_prior_rad_latest_start_days_before_baseline"])
    assert np.isnan(prior.loc[3, "m12c_prior_sur_latest_day_before_baseline"])
    # RADIOLOC documented categories including Abdomen 5 and latest breast 2
    assert prior.loc[1, "m12c_prior_rad_distinct_start_day_count"] == 2
    assert prior.loc[1, "m12c_prior_rad_latest_location_2"] == 1
    assert prior.loc[1, "m12c_prior_rad_earliest_location_5"] == 1
    assert prior.loc[1, "m12c_prior_rad_latest_location_5"] == 0
    assert prior.loc[1, "m12c_prior_rad_completed_course_count"] == 2
    # Surgery latest residual and recency
    assert prior.loc[1, "m12c_prior_sur_latest_day_before_baseline"] == 200
    assert prior.loc[1, "m12c_prior_sur_latest_residual_1"] == 1
    assert prior.loc[1, "m12c_prior_sur_latest_residual_0"] == 0
    assert prior.loc[1, "m12c_prior_sur_multiple_distinct_days"] == 1
    # invalid code raises
    bad = med.copy()
    bad.loc[0, "PTMEDNAM"] = "9"
    with pytest.raises(Exception):
        build_prior_block({"PriorMED": bad, "PriorRAD": rad, "PriorSUR": sur}, ids)
    bad_rad = rad.copy()
    bad_rad.loc[0, "RADIOLOC"] = "7"
    with pytest.raises(Exception):
        build_prior_block({"PriorMED": med, "PriorRAD": bad_rad, "PriorSUR": sur}, ids)
    # row-order invariance
    prior_shuf = build_prior_block(
        {
            "PriorMED": med.sample(frac=1.0, random_state=3).reset_index(drop=True),
            "PriorRAD": rad.sample(frac=1.0, random_state=4).reset_index(drop=True),
            "PriorSUR": sur.sample(frac=1.0, random_state=5).reset_index(drop=True),
        },
        ids,
    )
    for c in PRIOR_COLUMNS:
        a = prior[c].to_numpy(dtype=float)
        b = prior_shuf[c].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, rtol=0, atol=0), c


def test_m12c_interactions_missing_propagation_and_rationale() -> None:
    ids = ["p1", "p2", "p3"]
    base = _minimal_base(ids)
    base.loc[1, "ecog_baseline"] = np.nan
    raw = _minimal_raw_main(ids)
    raw.loc[0, "CTCCOUNT"] = "8"
    raw.loc[0, "SAECOUNT"] = "2"
    raw.loc[0, "CMCOUNT"] = "3"
    raw["CTCCOUNT"] = raw["CTCCOUNT"].replace({"0": "8"})
    raw.loc[0, "AEACNRIB"] = "1"
    tox = build_toxicity_block(raw, ids)
    hist = build_history_medication_block(raw, ids)
    med = pd.DataFrame([["p1", "1", "-50", "-40", "1", "4", "1"]], columns=["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"])
    prior = build_prior_block({"PriorMED": med, "PriorRAD": med.iloc[0:0].assign(RADIOSTARTDAY="", RADIOENDDAY="", RADIOSET="", RADIOLOC=""), "PriorSUR": med.iloc[0:0].assign(SURGERYDAY="", SURGERYRESIDIS="")}, ids)
    inter = build_interaction_block(base, tox, prior, hist)
    assert list(inter.columns) == list(INTERACTION_COLUMNS)
    # p1 all inputs available: exact product
    assert inter.loc[0, "m12c_inter_tox_ctc_x_ecog_baseline"] == pytest.approx(np.log1p(8.0) * 1.0)
    assert inter.loc[0, "m12c_inter_tox_ctc_x_cm_burden"] == pytest.approx(np.log1p(8.0) * np.log1p(3.0))
    assert inter.loc[0, "m12c_inter_tox_ctc_x_prior_episode_count"] == pytest.approx(np.log1p(8.0) * 1.0)
    # p2 prior episode count NaN -> product NaN (no zero fill)
    assert np.isnan(inter.loc[1, "m12c_inter_tox_ctc_x_prior_episode_count"])
    # p3 no prior med -> NaN interaction
    assert np.isnan(inter.loc[2, "m12c_inter_prior_episode_count_x_baseline_therapy_class_count"])
    manifest = {e["name"]: e for e in m12c_feature_manifest()}
    for name in INTERACTION_COLUMNS:
        assert manifest[name]["block"] == "I_INTERACTIONS"
        assert "Fixed product interaction" in manifest[name]["formula"]
        assert manifest[name]["rationale"]


def test_m12c_stress_operators_and_m5_sources_unchanged_outcomes() -> None:
    # Build small M5FeatureSources fixture from synthetic tables.
    ids = ["0000000000000001", "0000000000000002", "0000000000000003"]
    raw = _minimal_raw_main(ids)
    raw.loc[0, "CTCCOUNT"] = "2"
    raw.loc[0, "CTCSOC_1"] = "2"
    raw.loc[0, "MHCOUNT"] = "2"
    raw.loc[0, "CMCOUNT"] = "2"
    raw.loc[0, "CMATC_1"] = "2"
    prior_med = pd.DataFrame([
        [ids[0], "1", "-100", "-80", "1", "4", "1"],
        [ids[0], "2", "-50", "-30", "1", "2", "2"],
        [ids[1], "3", "-20", "-10", "1", "1", "1"],
    ], columns=["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"])
    prior_rad = pd.DataFrame([[ids[0], "-10", "-5", "1", "2"]], columns=["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"])
    prior_sur = pd.DataFrame([[ids[1], "-30", "0"]], columns=["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"])
    supp = {
        "ECOG": pd.DataFrame({"USUBJID": ids, "ECOGDAY": ["0", "0", "0"], "ECOG": ["1", "2", "0"]}),
        "PriorMED": prior_med, "PriorRAD": prior_rad, "PriorSUR": prior_sur,
    }
    legacy = {t: supp[t].copy() for t in supp}
    src = M5FeatureSources(
        main_source=raw.loc[:, ["USUBJID", "AEACNRIB"]].copy(),
        supplementary_sources=supp,
        targets=SurvivalTargets(event=np.array([1, 0, 1], dtype=int), time=np.array([200.0, 300.0, 400.0])),
        alignment=PatientAlignment(patient_ids=tuple(ids)),
        metadata=StudyMetadata(study_type=("2", "2", "2")),
        m4_legacy_supplementary_sources=legacy,
    )
    dev = src
    clean_raw = raw
    # detail unavailable: slots blank, totals unchanged
    s, r, meta = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_TOX_DETAIL_UNAVAILABLE", scenario_specs={}, schedule_defs={})
    assert r.loc[0, "CTCCOUNT"] == "2" and r.loc[0, "CTCSOC_1"] == "" and r.loc[0, "SAECOUNT"] == "0"
    assert meta["outcomes_unchanged"] is True
    # toxicity absent
    s, r, meta = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_TOXICITY_ABSENT", scenario_specs={}, schedule_defs={})
    assert r.loc[0, "CTCCOUNT"] == "" and r.loc[0, "SAECOUNT"] == "" and r.loc[0, "AEACNRIB"] == ""
    # MH / CM detail absence preserves totals
    s, r, _ = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_MH_DETAIL_ABSENT", scenario_specs={}, schedule_defs={})
    assert r.loc[0, "MHCOUNT"] == "2" and r.loc[0, "MHSOC_5".replace("MHSOC_5", "MHSOC_1")] == ""
    s, r, _ = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_CM_DETAIL_ABSENT", scenario_specs={}, schedule_defs={})
    assert r.loc[0, "CMCOUNT"] == "2" and r.loc[0, "CMATC_1"] == ""
    # prior sequence degraded: deterministic even-ordinal retention per patient; row-order invariant
    s1, r1, m1 = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_PRIOR_SEQUENCE_DEGRADED", scenario_specs={}, schedule_defs={})
    assert len(s1.supplementary_sources["PriorMED"]) == 2  # p1 keeps ordinal 0; p2 keeps ordinal 0
    assert m1["outcomes_unchanged"] is True and m1["main_source_unchanged"] is True
    # shuffled prior rows give same retained set
    supp2 = {k: v.copy() for k, v in supp.items()}
    supp2["PriorMED"] = prior_med.sample(frac=1.0, random_state=11).reset_index(drop=True)
    dev2 = M5FeatureSources(raw.loc[:, ["USUBJID", "AEACNRIB"]].copy(), supp2, dev.targets, dev.alignment, dev.metadata, {k: v.copy() for k, v in supp2.items()})
    s2, _, _ = apply_m12c_stress(dev_sources=dev2, raw_main_clean=clean_raw, scenario_id="M12C_S_PRIOR_SEQUENCE_DEGRADED", scenario_specs={}, schedule_defs={})
    def norm_rows(df):
        return sorted(tuple(str(v) for v in row) for row in df.astype(object).itertuples(index=False, name=None))
    assert norm_rows(s1.supplementary_sources["PriorMED"]) == norm_rows(s2.supplementary_sources["PriorMED"])
    assert len(s1.supplementary_sources["PriorMED"]) == 2
    # prior modalities unavailable empties all three prior tables
    s, r, meta = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="M12C_S_PRIOR_MODALITIES_UNAVAILABLE", scenario_specs={}, schedule_defs={})
    for t in ("PriorMED", "PriorRAD", "PriorSUR"):
        assert len(s.supplementary_sources[t]) == 0
    assert meta["outcomes_unchanged"] is True
    # accepted S01/S03/S04 no feature mutation path
    s, r, _ = apply_m12c_stress(dev_sources=dev, raw_main_clean=clean_raw, scenario_id="S01", scenario_specs={}, schedule_defs={})
    assert r.equals(clean_raw) and len(s.supplementary_sources["PriorMED"]) == 3


# ---------------------------------------------------------------------------
# External E03 qualification tests
# ---------------------------------------------------------------------------


def test_m12c_external_xlsx_parser_and_qualification_without_patient_ids() -> None:
    clinical_rows = [
        ["CDK-subjetc", "PFS", "Event", "Subtype"],
        ["SYN1", 4.0, 1, "LumA"],
        ["SYN2", 28.0, 0, "NA"],
        ["SYN3", 10.0, 1, "Her2"],
    ]
    ctdna_rows = [
        ["Patient_ID", "Visit_name", "Variant_type", "Indel_type"],
        ["SYN1", "C1", "SNV", None],
        ["SYN1", "C2", "SNV", None],
        ["SYN2", "C1", "SNV", None],
        ["SYN3", "C1", "SNV", None],
        ["SYN4", "C1", "SNV", None],
    ]
    data = _make_xlsx([("ctDNA", ctdna_rows), ("Clinical", clinical_rows)])
    sheets = parse_xlsx_stdlib(data)
    assert set(sheets) == {"ctDNA", "Clinical"}
    assert sheets["Clinical"]["headers"] == ["CDK-subjetc", "PFS", "Event", "Subtype"]
    assert sheets["Clinical"]["row_count"] == 3
    # qualification report with mock metadata and synthetic file (not actual E03 SHA; tests logic without network)
    valid_article = {
        "id": 13365521, "version": 1, "doi": "10.6084/m9.figshare.13365521",
        "is_public": True, "is_embargoed": False,
        "license": {"name": "CC0", "url": "https://creativecommons.org/publicdomain/zero/1.0/"},
        "files": [{"id": 25756271, "name": "ctDNA and clinical dataset.xlsx", "size": 44532, "is_link_only": False,
                   "supplied_md5": E03_EXPECTED_MD5, "computed_md5": E03_EXPECTED_MD5,
                   "download_url": "https://ndownloader.figshare.com/files/25756271",
                   "mimetype": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}],
    }
    valid_version = {"id": 13365521, "version": 1, "doi": "10.6084/m9.figshare.13365521.v1", "published_date": "2021-01-12T12:20:06Z"}
    verified = verify_figshare_metadata(valid_article, valid_version)
    assert verified["all_metadata_checks_passed"] is True
    bad = copy.deepcopy(valid_article)
    bad["license"]["name"] = "CC-BY-NC"
    with pytest.raises(Exception):
        verify_figshare_metadata(bad, valid_version)
    with pytest.raises(Exception):
        verify_public_file_bytes(data)  # synthetic bytes must not match actual acquired E03 hash
    # Real report integrity (aggregate only)
    qual = json.loads((REPO_ROOT / "reports/m12c_external_asset_qualification.json").read_text())
    compat = json.loads((REPO_ROOT / "reports/m12c_external_schema_compatibility.json").read_text())
    assert qual["source_verification"]["license"]["name"] == "CC0"
    assert qual["acquisition"]["size_bytes"] == E03_EXPECTED_SIZE == 44532
    assert qual["acquisition"]["md5"] == E03_EXPECTED_MD5
    assert qual["acquisition"]["sha256"] == E03_EXPECTED_SHA256
    assert qual["decision"]["lifecycle_status"] == "EXTERNAL_FEASIBILITY_COMPLETE_NOT_COMPATIBLE_FOR_COMPETITION_TRAINING_OR_VALIDATION"
    assert qual["decision"]["eligible_for_m12c_training"] is False
    assert qual["decision"]["eligible_for_m12c_external_validation"] is False
    assert qual["decision"]["eligible_for_bounded_feasibility_audit_completed"] is True
    assert qual["inspected_content_aggregate_only"]["clinical_population"]["clinical_subject_rows"] == 45
    assert qual["inspected_content_aggregate_only"]["clinical_population"]["events_combined_pfs"] == 29
    assert qual["inspected_content_aggregate_only"]["clinical_population"]["censored"] == 16
    assert qual["inspected_content_aggregate_only"]["progression_and_death_distinction"]["can_distinguish_documented_progression_from_death"] is False
    assert qual["inspected_content_aggregate_only"]["treatment_start"]["per_patient_treatment_start_date_present"] is False
    assert qual["inspected_content_aggregate_only"]["day99_landmark_eligibility"]["verified_day99_landmark_patients"] == 0
    assert compat["conclusion"]["qualification_status"] == "PUBLIC_AND_CC0_VERIFIED_BUT_ENDPOINT_AND_SCHEMA_INCOMPATIBLE_FOR_COMPETITION_USE"
    assert compat["endpoint_semantics"]["equivalent"] is False and compat["endpoint_semantics"]["death_recoding_prohibited"] is True
    assert compat["sample_size_and_power"]["verified_documented_progression_day99_landmark_patients"] == 0
    for p in (REPO_ROOT / "reports/m12c_external_asset_qualification.json", REPO_ROOT / "reports/m12c_external_schema_compatibility.json"):
        text = p.read_text(encoding="utf-8")
        assert "CDK01" not in text and "CDK03" not in text
