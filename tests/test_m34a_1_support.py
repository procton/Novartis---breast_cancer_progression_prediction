from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from novartis_pfs.m34a_1.config import (
    M34A_1_CONFIG_PATH,
    M34A_1_CONFIG_SHA256,
    M34A_1_NOTEBOOK_PATH,
    M34A_1_PROVENANCE_PATH,
    M34A_1_REPORT_PATHS,
    load_config,
    sha256_file,
)
from novartis_pfs.m34a_1.core import (
    controlled_install_wheels,
    discover_assets,
    evaluate_gates,
    inspect_all_wheels,
    inspect_wheel_file,
    resolve_dependencies,
    verify_asset_integrity,
    verify_native_integrity,
    write_diagnostic_json,
)
from novartis_pfs.m34a_1.local_verify import (
    build_verified_test_fixture,
    execute_notebook_cells,
    run_actual_survivalpfn_probe,
    run_discovery_fixture,
    run_verified_test_double_fixture,
)
from novartis_pfs.m34a_1.notebook import build_m34a_1_notebook, verify_m34a_1_notebook

ROOT = Path(__file__).resolve().parents[1]
PATIENT_HEX_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _load(name: str):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def _make_wheel(path: Path, files: dict[str, str]) -> None:
    import zipfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in sorted(files.items()):
            zf.writestr(name, content)


def _minimal_wheel_files(name="demo", version="0.0.1", requires=None, requires_python=">=3.10", extra=None):
    files = {
        f"{name}/__init__.py": "VALUE = 1\n",
        f"{name}-{version}.dist-info/METADATA": (
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Python: {requires_python}\n"
            + ("".join(f"Requires-Dist: {r}\n" for r in (requires or [])))
        ),
        f"{name}-{version}.dist-info/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{name}-{version}.dist-info/RECORD": "",
    }
    files.update(extra or {})
    return files


def _candidate_map(discovery):
    return discovery["selected"]


def test_m34a_1_config_and_notebook_provenance_locked():
    cfg, _, sha = load_config(ROOT)
    assert sha == M34A_1_CONFIG_SHA256
    assert sha256_file(ROOT / M34A_1_CONFIG_PATH) == M34A_1_CONFIG_SHA256
    assert cfg["milestone"] == "M34A.1"
    assert cfg["starting_checkpoint"] == "3057ff47178e8ecc506496aa7c566f85584ffe35"
    assert cfg["reference"]["expected_sha256"] == "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c"
    assert cfg["runtime_exception"]["exception_id"] == "M34A-EX-01"
    assert cfg["runtime_exception"]["status"] == "AUTHORIZED_RESTRICTED_OFFLINE_EXCEPTION"
    assert cfg["scope"]["install_dependencies_empty"] is True and cfg["scope"]["no_submission_generation"] is True
    assert len(cfg["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"]) == 6
    for w in cfg["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"]:
        assert len(w["sha256"]) == 64 and w["license"]
    assert cfg["resources"]["C_tabpfn_v2_checkpoints"]["expected_checkpoints"]["classifier"]["filename"] == "tabpfn-v2-classifier.ckpt"
    assert cfg["resources"]["C_tabpfn_v2_checkpoints"]["expected_checkpoints"]["regressor"]["filename"] == "tabpfn-v2-regressor.ckpt"
    # reference notebook preserved byte-for-byte
    assert sha256_file(ROOT / cfg["reference"]["local_path"]) == cfg["reference"]["expected_sha256"]
    check = verify_m34a_1_notebook(ROOT)
    assert check["status"] == "PASS" and check["all_checks_passed"] is True
    prov = _load("m34a_1_notebook_provenance.json")
    assert prov["config_sha256"] == M34A_1_CONFIG_SHA256
    assert prov["notebook_sha256"] == sha256_file(ROOT / M34A_1_NOTEBOOK_PATH)
    assert prov["size_bytes"] == (ROOT / M34A_1_NOTEBOOK_PATH).stat().st_size
    assert prov["cell_counts"] == {"total": 21, "code": 10, "markdown": 11}
    assert prov["source_definition_count"] == 30
    assert prov["no_stored_outputs"] is True and prov["execution_counts_present"] is False
    nb = json.loads((ROOT / M34A_1_NOTEBOOK_PATH).read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    assert all(c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for i in range(1, 11):
        assert f"## {i}." in md
    # deterministic byte-exact regeneration
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p1 = build_m34a_1_notebook(ROOT, notebook_path=td / "a.ipynb", provenance_path=td / "a.json", write_files=True)
        p2 = build_m34a_1_notebook(ROOT, notebook_path=td / "b.ipynb", provenance_path=td / "b.json", write_files=True)
        assert (td / "a.ipynb").read_bytes() == (td / "b.ipynb").read_bytes() == (ROOT / M34A_1_NOTEBOOK_PATH).read_bytes()
        assert p1["notebook_sha256"] == p2["notebook_sha256"] == prov["notebook_sha256"]
    assert not (ROOT / "notebooks/releases/k07_competitive_reference_replication.ipynb").exists()
    assert not (ROOT / "submission.csv").exists()


def test_notebook_source_policy_and_no_local_imports_or_submission_generation():
    nb = json.loads((ROOT / M34A_1_NOTEBOOK_PATH).read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "m34a1_all_cells", "exec")
    code_no_config = re.sub(r"EMBEDDED_CONFIG_JSON = r\"\"\".*?\"\"\"", "", code, flags=re.S)
    for forbidden in ("novartis_pfs", "socket", "requests", "urllib", "ftplib", "base64", "zlib", "zipimport", "pickle", "exec(", "eval(", "compile("):
        assert forbidden not in code_no_config, forbidden
    assert "subprocess.run" in code
    assert "controlled_install_wheels" in code
    assert '"--no-index"' in code and '"--no-deps"' in code and '"--no-cache-dir"' in code and '"--disable-pip-version-check"' in code
    assert '"--target"' in code
    # no to_csv / read_csv / patient data access / submission writer
    assert "read_csv" not in code and "to_csv" not in code
    assert "USUBJID" not in code
    assert "MODE_DISCOVERY" in code and "MODE_VERIFIED_RUNTIME" in code
    assert "user_editable_mode_switch" in code
    assert "submission.csv" not in code
    prov = _load("m34a_1_notebook_provenance.json")
    assert prov["policy_scan"]["all_checks_passed"] is True
    assert prov["no_runtime_project_imports"] is True
    assert prov["no_embedded_model_weights"] is True


def test_notebook_discovery_and_verified_test_double_modes_and_actual_survivalpfn():
    discovery = run_discovery_fixture(ROOT)
    assert discovery["mode_executed"] == "MODE_DISCOVERY"
    assert discovery["mode_is_discovery"] is True
    assert discovery["report_written"] is True and discovery["submission_csv_absent"] is True
    assert discovery["no_inference_executed"] is True and discovery["no_package_init"] is True
    verified = run_verified_test_double_fixture(ROOT)
    assert verified["mode_executed"] == "MODE_VERIFIED_RUNTIME"
    assert verified["mode_is_verified"] is True
    assert verified["package_install_used_controlled_target"] is True
    assert verified["all_three_test_doubles_passed"] is True
    assert verified["combined_smoke_test_doubles_passed"] is True
    assert verified["native_integrity_preserved"] is True
    assert verified["submission_csv_absent"] is True
    assert verified["mocked_api_test_only"] is True and verified["not_real_pretrained_model_verification"] is True
    assert "test-double" in str(verified["test_double_version_markers"])
    actual_sp = run_actual_survivalpfn_probe(ROOT)
    assert actual_sp["status"] == "PASS" and actual_sp["executed"] is True and actual_sp["mocked"] is False
    assert actual_sp["checkpoint_sha256"] == "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
    assert actual_sp["finite"] is True and actual_sp["deterministic"] is True
    assert actual_sp["observed_events"] > 0 and actual_sp["censored_events"] > 0
    assert actual_sp["checkpoint_path"] == "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt"


def test_asset_discovery_mount_layouts_missing_duplicate_hash_symlink_and_unexpected():
    cfg, raw, _ = load_config(ROOT)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        missing = discover_assets(td / "does_not_exist", cfg)
        assert missing["input_root_exists"] is False and missing["blockers"] == ["input_root_missing_or_not_directory"]

        fixture = build_verified_test_fixture(ROOT, td / "fx")
        # load the fixture's test-only config
        fcfg = json.loads(Path(fixture["config_path"]).read_text(encoding="utf-8"))
        d_ok = discover_assets(fixture["input_root"], fcfg)
        assert d_ok["selection_complete"] is True
        assert d_ok["blockers"] == [] and d_ok["duplicates"] == [] and d_ok["ambiguous"] == []
        assert len(d_ok["wheels"]) == 1 and len(d_ok["tabpfn_checkpoints"]) == 2 and len(d_ok["survivalpfn_checkpoints"]) == 1
        assert d_ok["wheels"][0]["resource_identifier"] == "prvsiyan/tabpfn-offline-wheels"
        assert d_ok["tabpfn_checkpoints"][0]["resource_identifier"] == "prior-labsai/tabpfn-v2-models/Other/default/1"
        assert d_ok["survivalpfn_checkpoints"][0]["resource_identifier"] == "leoprovorov/survivalpfn-v01-offline"

        # legacy/nested alternate mount layout still discovers recursively
        alt = td / "alt_input"
        shutil.copytree(fixture["input_root"], alt / "legacy" / "nested" / "mounts")
        d_alt = discover_assets(alt, fcfg)
        assert d_alt["selection_complete"] is True

        # duplicate checkpoint -> ambiguous, never selected
        dup = td / "dup"
        shutil.copytree(fixture["input_root"], dup)
        src = dup / "fixture_tabpfn_models" / "Other" / "default" / "1" / "tabpfn-v2-classifier.ckpt"
        shutil.copy2(src, dup / "fixture_tabpfn_models" / "Other" / "default" / "1" / "copy-tabpfn-v2-classifier.ckpt")
        # copy same filename in another directory too
        other = dup / "duplicate_dir"
        other.mkdir()
        shutil.copy2(src, other / "tabpfn-v2-classifier.ckpt")
        d_dup = discover_assets(dup, fcfg)
        assert d_dup["duplicates"] and not d_dup["selection_complete"]
        assert d_dup["selected"]["tabpfn_classifier"] is None

        # wrong hash -> blocker and no selection
        bad = td / "bad"
        shutil.copytree(fixture["input_root"], bad)
        (bad / "fixture_survivalpfn" / "survivalpfn_v0.1.pt").write_bytes(b"tampered")
        d_bad = discover_assets(bad, fcfg)
        assert any("identity_mismatch" in x for x in d_bad["blockers"])
        assert d_bad["selected"]["survivalpfn_checkpoint"] is None

        # unexpected wheel and checkpoint flagged ambiguous
        extra = td / "extra"
        shutil.copytree(fixture["input_root"], extra)
        (extra / "fixture_tabpfn_wheels" / "evil-0.0.1-py3-none-any.whl").write_bytes(b"not-a-wheel")
        (extra / "fixture_tabpfn_models" / "Other" / "default" / "1" / "tabpfn-v2-classifier-v2_default.ckpt").write_bytes(b"extra")
        d_extra = discover_assets(extra, fcfg)
        assert d_extra["unexpected"] and any("unexpected" in x for x in d_extra["ambiguous"])
        assert not d_extra["selection_complete"]

        # symlink file/dir -> security violation and no selection
        sym = td / "sym"
        shutil.copytree(fixture["input_root"], sym)
        target = sym / "fixture_survivalpfn" / "survivalpfn_v0.1.pt"
        linked = sym / "linked_survivalpfn.pt"
        linked.symlink_to(target)
        d_sym = discover_assets(sym, fcfg)
        assert d_sym["symlink_violations"] and "symlink_violations_present" in d_sym["blockers"]
        assert not d_sym["selection_complete"]


def test_wheel_inspection_security_compatibility_and_dependency_resolution_classes():
    cfg, raw, _ = load_config(ROOT)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # valid allowlisted synthetic wheel via fixture config
        fixture = build_verified_test_fixture(ROOT, td / "fx")
        fcfg = json.loads(Path(fixture["config_path"]).read_text(encoding="utf-8"))
        disp = discover_assets(fixture["input_root"], fcfg)
        winsp = inspect_all_wheels(disp, fcfg)
        assert winsp["wheel_count"] == 1 and winsp["all_wheels_safe_and_compatible"] is True
        imported = inspect_wheel_file(disp["wheels"][0], fcfg)
        assert imported["distribution_name"] == "tabpfn" and imported["compatible"] is True
        assert imported["requires_dist"] == ["numpy>=1.0"]
        # resolve dependencies against a minimal observed runtime
        baseline = {"distribution_versions": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "scikit-learn": "1.6.1", "xgboost": "3.4.1", "catboost": "1.2.10", "lightgbm": "4.6.0", "torch": "2.11.0+cpu"}}
        deps = resolve_dependencies(winsp, baseline, fcfg)
        assert deps["all_required_satisfied"] is True
        assert deps["dependency_classes"]["tabpfn"] == "OFFLINE_VERIFIED_AVAILABLE"
        assert deps["requirements"][0]["status"] == "NATIVE_SATISFIED"
        assert deps["install_plan"] == [disp["wheels"][0]["filename"]]

        # path traversal + unsafe member + missing metadata -> fail closed
        unsafe_path = td / "unsafe.whl"
        _make_wheel(unsafe_path, {"../escape.py": "x=1\n", "demo/__init__.py": "x=1\n"})
        rec = inspect_wheel_file({"filename": unsafe_path.name, "relative_path": unsafe_path.name, "absolute_path": str(unsafe_path), "sha256": hashlib.sha256(unsafe_path.read_bytes()).hexdigest(), "size_bytes": unsafe_path.stat().st_size}, fcfg)
        assert rec["path_safety_ok"] is False and rec["security_issues"] and rec["compatible"] is False
        pth = td / "pth.whl"
        _make_wheel(pth, _minimal_wheel_files("demo", "0.0.1", extra={"demo.pth": "import os\n"}))
        rec2 = inspect_wheel_file({"filename": pth.name, "relative_path": pth.name, "absolute_path": str(pth), "sha256": hashlib.sha256(pth.read_bytes()).hexdigest(), "size_bytes": pth.stat().st_size}, fcfg)
        assert any("suspicious_wheel_member_content" in x for x in rec2["security_issues"]) and rec2["compatible"] is False
        badmeta = td / "badmeta.whl"
        _make_wheel(badmeta, {"demo/__init__.py": "x=1\n"})
        rec3 = inspect_wheel_file({"filename": badmeta.name, "relative_path": badmeta.name, "absolute_path": str(badmeta), "sha256": hashlib.sha256(badmeta.read_bytes()).hexdigest(), "size_bytes": badmeta.stat().st_size}, fcfg)
        assert rec3["compatible"] is False and any("metadata" in x for x in rec3["security_issues"])
        # incompatible python requirement and incompatible platform tag
        inc_py = td / "incpy.whl"
        _make_wheel(inc_py, _minimal_wheel_files("demo", "0.0.1", requires_python=">=9.99"))
        rec4 = inspect_wheel_file({"filename": inc_py.name, "relative_path": inc_py.name, "absolute_path": str(inc_py), "sha256": hashlib.sha256(inc_py.read_bytes()).hexdigest(), "size_bytes": inc_py.stat().st_size}, fcfg)
        assert rec4["compatible_python"] is False and rec4["compatible"] is False
        inc_tag = td / "demo-0.0.1-cp312-cp312-win_amd64.whl"
        _make_wheel(inc_tag, _minimal_wheel_files("demo", "0.0.1"))
        rec5 = inspect_wheel_file({"filename": inc_tag.name, "relative_path": inc_tag.name, "absolute_path": str(inc_tag), "sha256": hashlib.sha256(inc_tag.read_bytes()).hexdigest(), "size_bytes": inc_tag.stat().st_size}, fcfg)
        assert rec5["compatible_tags"] is False and rec5["compatible"] is False

        # dependency resolution classes: missing transitive, protected version mismatch, module collision, missing license
        w_missing = td / "missingdep" / "demo-0.0.1-py3-none-any.whl"
        _make_wheel(w_missing, _minimal_wheel_files("demo", "0.0.1", requires=["totally_missing_pkg>=1"]))
        rec_m = inspect_wheel_file({"filename": w_missing.name, "relative_path": "missingdep/demo-0.0.1-py3-none-any.whl", "absolute_path": str(w_missing), "sha256": hashlib.sha256(w_missing.read_bytes()).hexdigest(), "size_bytes": w_missing.stat().st_size}, fcfg)
        # make a minimal config where this wheel is allowlisted
        c2 = json.loads(json.dumps(fcfg))
        c2["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"] = [{"filename": w_missing.name, "package": "demo", "version": "0.0.1", "license": "MIT", "sha256": hashlib.sha256(w_missing.read_bytes()).hexdigest(), "required": True}]
        # not allowlist match because inspect used fcfg expected filename differs -> expected_allowlist_entry None; build with c2
        rec_m = inspect_wheel_file({"filename": w_missing.name, "relative_path": "missingdep/demo-0.0.1-py3-none-any.whl", "absolute_path": str(w_missing), "sha256": hashlib.sha256(w_missing.read_bytes()).hexdigest(), "size_bytes": w_missing.stat().st_size}, c2)
        wi = {"wheels": [rec_m], "security_failures": [], "incompatible_wheels": [], "allowlist_mismatches": [], "all_wheels_safe_and_compatible": True}
        dep_m = resolve_dependencies(wi, baseline, c2)
        assert dep_m["all_required_satisfied"] is False and any("missing_required_dependency" in x for x in dep_m["blockers"])

        w_np = td / "npbad" / "demo-0.0.1-py3-none-any.whl"
        _make_wheel(w_np, _minimal_wheel_files("demo", "0.0.1", requires=["numpy>=99.0"]))
        c3 = json.loads(json.dumps(c2))
        c3["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"] = [{"filename": w_np.name, "package": "demo", "version": "0.0.1", "license": "MIT", "sha256": hashlib.sha256(w_np.read_bytes()).hexdigest(), "required": True}]
        rec_np = inspect_wheel_file({"filename": "demo-0.0.1-py3-none-any.whl", "relative_path": "npbad/demo-0.0.1-py3-none-any.whl", "absolute_path": str(w_np), "sha256": hashlib.sha256(w_np.read_bytes()).hexdigest(), "size_bytes": w_np.stat().st_size}, c3)
        dep_np = resolve_dependencies({"wheels": [rec_np], "all_wheels_safe_and_compatible": True}, baseline, c3)
        assert dep_np["all_required_satisfied"] is False and any("protected_native_version_mismatch" in x for x in dep_np["blockers"])

        w_coll = td / "coll" / "demo-0.0.1-py3-none-any.whl"
        _make_wheel(w_coll, _minimal_wheel_files("demo", "0.0.1", extra={"numpy.py": "x=1\n"}))
        c4 = json.loads(json.dumps(c3))
        c4["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"] = [{"filename": w_coll.name, "package": "demo", "version": "0.0.1", "license": "MIT", "sha256": hashlib.sha256(w_coll.read_bytes()).hexdigest(), "required": True}]
        rec_coll = inspect_wheel_file({"filename": w_coll.name, "relative_path": "coll/demo-0.0.1-py3-none-any.whl", "absolute_path": str(w_coll), "sha256": hashlib.sha256(w_coll.read_bytes()).hexdigest(), "size_bytes": w_coll.stat().st_size}, c4)
        dep_coll = resolve_dependencies({"wheels": [rec_coll], "all_wheels_safe_and_compatible": True}, baseline, c4)
        assert dep_coll["all_required_satisfied"] is False and dep_coll["module_collisions"]

        w_nolic = td / "nolic" / "demo-0.0.1-py3-none-any.whl"
        _make_wheel(w_nolic, _minimal_wheel_files("demo", "0.0.1"))
        c5 = json.loads(json.dumps(c4))
        c5["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"] = [{"filename": w_nolic.name, "package": "demo", "version": "0.0.1", "license": "", "sha256": hashlib.sha256(w_nolic.read_bytes()).hexdigest(), "required": True}]
        rec_l = inspect_wheel_file({"filename": w_nolic.name, "relative_path": "nolic/demo-0.0.1-py3-none-any.whl", "absolute_path": str(w_nolic), "sha256": hashlib.sha256(w_nolic.read_bytes()).hexdigest(), "size_bytes": w_nolic.stat().st_size}, c5)
        dep_l = resolve_dependencies({"wheels": [rec_l], "all_wheels_safe_and_compatible": True}, baseline, c5)
        assert dep_l["dependency_classes"]["demo"] == "BLOCKED_LICENSE" and dep_l["all_required_satisfied"] is False


def test_integrity_native_mutation_gate_and_controlled_install_runner():
    before = {"protected_native_packages": {"numpy": {"distribution_version": "2.1.3", "module": {"version": "2.1.3", "file": "/opt/numpy.py"}}, "torch": {"distribution_version": "2.11.0", "module": {"version": "2.11.0", "file": "/opt/torch.py"}}}}
    after_same = json.loads(json.dumps(before))
    assert verify_native_integrity(before, after_same, ["numpy", "torch"])["all_protected_native_packages_unchanged"] is True
    after_bad = json.loads(json.dumps(before))
    after_bad["protected_native_packages"]["numpy"]["module"]["file"] = "/tmp/shadow/numpy.py"
    res = verify_native_integrity(before, after_bad, ["numpy", "torch"])
    assert res["all_protected_native_packages_unchanged"] is False and res["differences"][0]["package"] == "numpy"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # deterministic canonical JSON output
        p1 = write_diagnostic_json(td / "a.json", {"b": 1, "a": [2, 3], "nested": {"z": "y"}})
        p2 = write_diagnostic_json(td / "b.json", {"nested": {"z": "y"}, "a": [2, 3], "b": 1})
        assert Path(p1).read_bytes() == Path(p2).read_bytes()
        assert '"a": [' in Path(p1).read_text()
        # controlled install uses exact flags and rejects non-allowlisted or failed runner
        fixture = build_verified_test_fixture(ROOT, td / "fx")
        fcfg = json.loads(Path(fixture["config_path"]).read_text(encoding="utf-8"))
        disp = discover_assets(fixture["input_root"], fcfg)
        winsp = inspect_all_wheels(disp, fcfg)
        baseline = {"distribution_versions": {"numpy": "2.5.5"}}
        deps = resolve_dependencies(winsp, baseline, fcfg)
        assert deps["all_required_satisfied"] is True
        captured = []
        def fake_runner(cmd, env=None, timeout=None):
            captured.append((cmd, env, timeout))
            return {"returncode": 0, "stdout": "ok", "stderr": ""}
        installed = controlled_install_wheels(disp, winsp, deps, fcfg, td / "work", runner=fake_runner)
        assert installed["status"] == "INSTALLED"
        assert captured and "--no-index" in captured[0][0] and "--no-deps" in captured[0][0] and "--no-cache-dir" in captured[0][0] and "--disable-pip-version-check" in captured[0][0]
        assert "--target" in captured[0][0] and captured[0][0][-1].endswith(".whl")
        assert captured[0][1]["PIP_NO_INDEX"] == "1"
        # failed runner fails closed, installed list empty/partial only
        disp2 = discover_assets(fixture["input_root"], fcfg)
        work2 = td / "work2"
        failed = controlled_install_wheels(disp2, winsp, deps, fcfg, work2, runner=lambda cmd, env=None, timeout=None: {"returncode": 7, "stdout": "", "stderr": "fail"})
        assert failed["status"] == "FAILED" and failed["returncode"] == 7
        # gate evaluation blocks verified runtime if integrity fails
        gates = evaluate_gates(fcfg, disp2, winsp, deps, {"checks": {"all_hashes_match_approved_manifest": False}, "all_asset_integrity_checks_passed": False}, {"distribution_count": 5, "python": "3.13.7"})
        assert gates["mode_executed"] == "MODE_DISCOVERY" and gates["user_editable_mode_switch"] is False


def test_reports_decision_license_privacy_and_no_k07_or_submission():
    decision = _load("m34a_1_decision.json")
    local = _load("m34a_1_local_verification.json")
    lic = _load("m34a_1_license_assessment.json")
    ex = _load("m34a_1_runtime_exception.json")
    assets = _load("m34a_1_asset_qualification.json")
    deps = _load("m34a_1_dependency_resolution.json")
    assert decision["final_principal_status"] in {
        "M34A_1_READY_FOR_KAGGLE_DISCOVERY", "M34A_1_READY_FOR_KAGGLE_VERIFIED_RUNTIME",
        "M34A_1_PRETRAINED_STACK_VERIFIED_LOCALLY", "M34A_1_BLOCKED_SECURITY_OR_LICENSE", "M34A_1_TECHNICAL_FAILURE",
    }
    assert decision["final_principal_status"] == "M34A_1_READY_FOR_KAGGLE_DISCOVERY"
    assert decision["notebook_generated"] is True and decision["no_k07_generation"] is True and decision["no_submission_csv_generation"] is True
    assert decision["no_competition_patient_training"] is True and decision["no_gpu_execution"] is True
    assert decision["actual_local_pretrained_verified"]["survivalpfn_v0_1_synthetic"] is True
    assert decision["actual_local_pretrained_verified"]["tabpfn_v2_classifier_synthetic"] is False
    assert decision["actual_local_pretrained_verified"]["pretrained_stack_verified_locally"] is False
    assert local["all_local_checks_passed"] is True
    assert local["actual_local_survivalpfn_result"]["mocked"] is False
    assert local["actual_local_tabpfn_result"]["status"] == "NOT_EXECUTED_LOCAL_ASSETS_ABSENT"
    assert local["verified_runtime_test_double_result"]["mocked_api_test_only"] is True
    assert lic["license_gate_for_private_synthetic_inference_passed"] is True
    assert lic["redistribution_fully_qualified"] is False
    assert lic["missing_documentary_evidence"]
    assert ex["exception_id"] == "M34A-EX-01" and ex["status"] == "AUTHORIZED_RESTRICTED_OFFLINE_EXCEPTION"
    assert ex["no_user_editable_mode_switch"] is True and ex["install_dependencies_ui"] == "must_remain_empty"
    assert any(a["asset_id"] == "A_SURVIVALPFN_OFFLINE" and a["local_checkpoint_hash_matches_expected"] is True for a in assets["assets"])
    assert any(a["asset_id"] == "B_TABPFN_OFFLINE_WHEELS" and a["local_present"] is False for a in assets["assets"])
    assert any("Kaggle" in x or "KAGGLE" in x for x in deps["outstanding_blockers"])
    for rel in M34A_1_REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
        text = p.read_text(encoding="utf-8")
        assert PATIENT_HEX_RE.search(text) is None, rel
        assert "/tmp/" not in text and "/home/" not in text, rel
        assert "github_pat_" not in text and "BEGIN PRIVATE KEY" not in text, rel
    md = (ROOT / "reports/M34A_1_runtime_enablement.md").read_text(encoding="utf-8")
    for phrase in ("M34A_1_READY_FOR_KAGGLE_DISCOVERY", "MODE_DISCOVERY", "MODE_VERIFIED_RUNTIME", "leoprovorov/survivalpfn-v01-offline", "prvsiyan/tabpfn-offline-wheels", "prior-labsai/tabpfn-v2-models", "Prior Labs License 1.1", "M34A-EX-01"):
        assert phrase in md, phrase
    manual = (ROOT / "reports/m34a_1_manual_kaggle_instructions.md").read_text(encoding="utf-8")
    for phrase in ("Install dependencies", "Accelerator", "None / CPU", "Internet", "Disabled", "M34A-EX-01", "m34a_1_runtime_diagnostic.json", "Never creates `submission.csv`"):
        assert phrase in manual, phrase
    assert not (ROOT / "notebooks/releases/k07_competitive_reference_replication.ipynb").exists()
    assert not (ROOT / "submission.csv").exists()
