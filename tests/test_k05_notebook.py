from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k05_notebook import (
    build_k05_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.m25.release_inventory import (
    K05_RELEASE_NOTEBOOK_PATH,
    K05_EXPECTED_NOTEBOOK_SHA256,
    K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
)
from novartis_pfs.deployment.k05_pipeline import K05_MAX_NOTEBOOK_SIZE_BYTES, K05_PREFERRED_NOTEBOOK_SIZE_BYTES, load_k05_config

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / K05_RELEASE_NOTEBOOK_PATH
PROVENANCE_PATH = REPO_ROOT / "reports/k05_notebook_provenance.json"
CONFIG_PATH = REPO_ROOT / "configs/k05_experimental_calibration.json"


def test_k05_notebook_plain_source_size_sections_and_no_prohibited_mechanisms() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    size = NOTEBOOK_PATH.stat().st_size
    assert size <= 900000 == K05_MAX_NOTEBOOK_SIZE_BYTES
    assert size <= 750000 == K05_PREFERRED_NOTEBOOK_SIZE_BYTES
    assert len(cells) == 62 and len(code_cells) == 45 and len(md_cells) == 17
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in code_cells)
    scan = validate_readable_notebook_cells(cells)
    assert scan["no_prohibited_source_mechanisms"] is True
    assert scan["all_code_cells_compile"] is True
    assert scan["future_annotations_in_every_code_cell"] is True
    md_text = "\n".join("".join(c["source"]) for c in md_cells)
    for section in range(1, 16):
        assert f"## {section}. " in md_text
    code_text = "\n".join("".join(c["source"]) for c in code_cells)
    # Required runtime/path/config variables defined before use and pipeline functions called.
    for token in (
        "K05_DATA_ROOT", "K05_INFERENCE_ROOT", "K05_INFERENCE_SPLIT", "K05_SUBMISSION_PATH",
        "/kaggle/input/competitions/novartis-breastcancer", "/kaggle/working/submission.csv",
        "K05_NATIVE_RUNTIME_PASS", "K05_TRAINING_COMPLETE", "K05_INFERENCE_COMPLETE",
        "K05_SUBMISSION_VALIDATION_PASS", "verify_k05_native_runtime", "fit_k05_training_artifact",
        "predict_k05_inference", "write_submission_csv", "validate_submission_file",
    ):
        assert token in code_text, token
    assert code_text.index("verify_k05_native_runtime(K05_LOADED_CONFIG)") < code_text.index("fit_k05_training_artifact(")
    assert code_text.index("fit_k05_training_artifact(") < code_text.index("predict_k05_inference(")
    assert code_text.index("K05_CONFIG_RAW_TEXT =") < code_text.index("K05_CONFIG = json.loads")
    # Optional research dependencies and runtime install mechanisms absent.
    imported = set()
    for cell in code_cells:
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
    assert not imported & {"lifelines", "sksurv", "sklearn", "torch", "autogluon", "tabicl", "tensorflow"}
    assert "novartis_pfs" not in imported
    assert not re.search(r"pip\s+install|python\s+-m\s+pip|wheelhouse|find-links", code_text, flags=re.IGNORECASE)


def test_k05_notebook_provenance_verifies_repository_sources_and_deterministic_regeneration(tmp_path) -> None:
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert prov["status"] if "status" in prov else True
    assert prov["schema_version"] == "k05-notebook-provenance-v1"
    assert prov["starting_repository_commit"] == "a78784740e5b55786fe879f0346c4324b0296b56"
    assert prov["notebook_path"] == K05_RELEASE_NOTEBOOK_PATH
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size == K05_EXPECTED_NOTEBOOK_SIZE_BYTES == 608894
    assert prov["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
    assert prov["notebook_size_within_limit"] is True and prov["notebook_size_below_preferred"] is True
    assert prov["cell_counts"] == {"total": 62, "markdown": 17, "code": 45}
    assert len(prov["notebook_sections"]) == 15
    assert prov["source_provenance"]["source_definition_count"] == 304
    assert prov["source_provenance"]["source_file_count"] == 21
    assert prov["source_payload_policy"]["notebook_cell_validation_scan"]["no_prohibited_source_mechanisms"] is True
    assert prov["embedded_data_policy"]["patient_identifiers_embedded"] is False
    assert prov["embedded_data_policy"]["fitted_models_embedded"] is False
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    cell_by_id = {c["id"]: (i, c) for i, c in enumerate(cells)}
    for entry in prov["source_definitions"]:
        src_path = REPO_ROOT / entry["source_file"]
        lines = src_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(lines[entry["source_line_start"] - 1 : entry["source_line_end"]])
        assert hashlib.sha256(snippet.encode()).hexdigest() == entry["source_definition_sha256"]
        assert hashlib.sha256(src_path.read_bytes()).hexdigest() == entry["source_file_sha256"]
        idx, cell = cell_by_id[entry["notebook_cell_id"]]
        assert idx == entry["notebook_cell_index"] and cell["cell_type"] == "code"
        assert snippet in "".join(cell["source"])
    # Deterministic byte-identical regeneration.
    tmp_nb = tmp_path / "k05_regen.ipynb"
    tmp_prov = tmp_path / "k05_regen_prov.json"
    regen = build_k05_notebook(
        repo_root=REPO_ROOT, config_path=CONFIG_PATH, notebook_path=tmp_nb, provenance_path=tmp_prov
    )
    assert tmp_nb.read_bytes() == NOTEBOOK_PATH.read_bytes()
    assert regen["notebook_sha256"] == prov["notebook_sha256"]
    assert json.loads(tmp_prov.read_text(encoding="utf-8"))["source_definitions"] == prov["source_definitions"]


def test_k05_notebook_contains_no_patient_identifiers_or_local_paths() -> None:
    ids = set()
    import csv
    for name in ("data/train.csv", "data/test.csv"):
        with (REPO_ROOT / name).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                ids.add(str(row["USUBJID"]))
    assert len(ids) == 1152
    for rel in (K05_RELEASE_NOTEBOOK_PATH, "reports/k05_notebook_provenance.json", "reports/k05_notebook_generation.json"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & ids) == [], rel
        assert "/home/paogia" not in text, rel
        assert '"USUBJID":' not in text, rel
