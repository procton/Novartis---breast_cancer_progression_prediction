from __future__ import annotations

import hashlib
import json
from pathlib import Path

from novartis_pfs.m18d.audit import sha256_file

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/m18d_public_notebook_static_audit.json"
AUDIT_PATH = ROOT / "reports/m18d_static_methodology_audit.json"
MARKDOWN_PATH = ROOT / "reports/M18D_public_notebook_static_methodology_audit.md"
RUNTIME_PATH = ROOT / "reports/m18d_runtime_resources.json"
NOTEBOOK_PATH = ROOT / "other/day-99-a-second-opinion-beyond-0-73.ipynb"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_runtime_evidence_links_hashes_and_policy_flags() -> None:
    runtime = _load(RUNTIME_PATH)
    assert runtime["schema_version"] == "m18d-runtime-resources-v1"
    assert runtime["milestone"] == "M18D"
    assert runtime["cpu_only"] is True
    assert runtime["gpu_used"] is False
    assert runtime["cuda_used"] is False
    assert runtime["third_party_notebook_executed"] is False
    assert runtime["new_dependencies_installed"] is False
    assert runtime["third_party_notebook_unmodified"] is True
    assert runtime["third_party_notebook_git_tracked"] is False
    assert isinstance(runtime["third_party_notebook_git_ignored"], bool)
    assert runtime["third_party_notebook_sha256_before"] == runtime[
        "third_party_notebook_sha256_after"
    ]
    assert runtime["audit_wall_seconds"] > 0
    assert runtime["peak_rss_kib"] > 0
    outputs = runtime["outputs"]
    assert outputs["audit_json_sha256"] == hashlib.sha256(AUDIT_PATH.read_bytes()).hexdigest()
    assert outputs["markdown_report_sha256"] == hashlib.sha256(
        MARKDOWN_PATH.read_bytes()
    ).hexdigest()
    assert outputs["audit_json"] == "reports/m18d_static_methodology_audit.json"
    assert outputs["markdown_report"] == "reports/M18D_public_notebook_static_methodology_audit.md"


def test_audit_citations_match_notebook_cells_if_local_file_present() -> None:
    audit = _load(AUDIT_PATH)
    if not NOTEBOOK_PATH.is_file():
        return
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    for label, cites in audit["evidence_citations"].items():
        assert cites, label
        for cite in cites:
            cell = cells[cite["cell_index"]]
            assert cell["id"] == cite["cell_id"]
            source = "".join(cell["source"])
            lines = source.splitlines()
            assert 1 <= cite["line"] <= len(lines)
            assert cite["excerpt"] in lines[cite["line"] - 1].strip()


def test_deliverables_and_config_hashes_consistent() -> None:
    config = _load(CONFIG_PATH)
    audit = _load(AUDIT_PATH)
    assert audit["config_sha256"] == sha256_file(CONFIG_PATH)
    assert config["milestone"] == "M18D"
    assert config["governance"]["no_third_party_notebook_execution"] is True
    assert config["governance"]["no_leaderboard_probing_or_score_driven_optimization"] is True
    assert config["governance"]["do_not_commit_third_party_notebook"] is True
    assert config["deliverables"]["authoritative_audit_json"] == "reports/m18d_static_methodology_audit.json"
    assert config["deliverables"]["human_readable_report"] == (
        "reports/M18D_public_notebook_static_methodology_audit.md"
    )
    for test_file in config["deliverables"]["tests"]:
        assert (ROOT / test_file).is_file()
    assert (ROOT / "src/novartis_pfs/m18d/audit.py").is_file()
    assert (ROOT / "scripts/run_m18d_audit.py").is_file()
    assert audit["decision"]["adoption_verdict"] == "REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION"
    assert audit["decision"]["notebook_committed"] is False
    assert audit["source_integrity"]["hash_discrepancy_reported"] is False
    assert audit["aggregate_only_no_patient_identifiers"] is True


def test_runtime_outputs_are_relative_and_no_patient_level_fields() -> None:
    runtime = _load(RUNTIME_PATH)
    outputs = runtime["outputs"]
    for key in ("audit_json", "markdown_report"):
        assert not Path(outputs[key]).is_absolute()
    audit = _load(AUDIT_PATH)
    keys = set(audit["validation_and_transduction_audit"])
    assert "test_labels_used" in keys
    text = json.dumps(audit)
    assert "no_patient_level_targets_or_predictions" not in text
    assert '"USUBJID":' not in text
    assert not __import__("re").findall(r"\b[0-9a-f]{16}\b", text)
