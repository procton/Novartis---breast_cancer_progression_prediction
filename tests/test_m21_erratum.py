from __future__ import annotations

import hashlib
import json
from pathlib import Path

from novartis_pfs.m21.reference import build_m20_reporting_erratum

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_m20_1_erratum_recorded_and_consistent_with_authoritative_json() -> None:
    md = (REPORTS / "M20_1_reporting_erratum.md").read_text(encoding="utf-8")
    assert "M20.1" in md
    assert "all six" in md and "M12C feature-block" in md
    assert "M12C_S_PRIOR_SEQUENCE_DEGRADED" in md
    assert "M12C_S_PRIOR_MODALITIES_UNAVAILABLE" in md
    assert "0.649407823605" in md and "0.646890940681" in md
    assert "Scientific decisions affected: **no**" in md
    assert "prediction equality to clean" in md
    rob = json.loads((REPORTS / "m20_robustness_results.json").read_text(encoding="utf-8"))
    expected = {
        "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    assert len(rob["by_model"]) == 12
    for mid, rec in rob["by_model"].items():
        assert set(rec["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) == expected, mid
    e0 = rob["by_model"]["E0_REF_K03"]["scenario_primaries"]
    assert e0["M12C_S_PRIOR_SEQUENCE_DEGRADED"] == 0.6494078236052822
    assert e0["M12C_S_PRIOR_MODALITIES_UNAVAILABLE"] == 0.6468909406813732
    assert e0["M12C_S_PRIOR_SEQUENCE_DEGRADED"] != e0["M12C_S_PRIOR_MODALITIES_UNAVAILABLE"]
    decision = json.loads((REPORTS / "m20_decision_assessment.json").read_text(encoding="utf-8"))
    assert decision["principal_status"] == "M20_NEGATIVE_SCREENING_RESULT"


def test_m20_1_erratum_builder_preserves_m20_and_is_deterministic() -> None:
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in list(REPORTS.glob("M20*")) + list(REPORTS.glob("m20_*.json"))
        if p.name != "M20_1_reporting_erratum.md"
    }
    out1 = build_m20_reporting_erratum(ROOT)
    out2 = build_m20_reporting_erratum(ROOT)
    assert out1["markdown_sha256"] == out2["markdown_sha256"]
    assert out1["all_12_m20_models_verified"] is True
    assert out1["decision_independence"]["unchanged"] is True
    assert out1["inconsistency_scope"]["scientific_decisions_affected"] is False
    assert out1["inconsistency_scope"]["exists_in_committed_m20_robustness_json"] is False
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in list(REPORTS.glob("M20*")) + list(REPORTS.glob("m20_*.json"))
        if p.name != "M20_1_reporting_erratum.md"
    }
    assert before == after
