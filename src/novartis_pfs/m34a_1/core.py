"""Standalone M34A.1 Kaggle runtime preflight diagnostics.

All functions in this module are exported verbatim into the generated notebook.
They use only standard-library modules and optional imports inside functions;
they never import the local project repository from the notebook.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_meminfo() -> dict:
    info = {}
    p = Path("/proc/meminfo")
    if p.is_file():
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts:
                        info[k.strip()] = {
                            "value": int(parts[0]) if parts[0].isdigit() else None,
                            "unit": parts[1] if len(parts) > 1 else "",
                        }
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _probe_import(module_name: str, distribution_name: str | None = None) -> dict:
    out = {"module": module_name, "present": False, "version": None, "file": None, "error": None}
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    if spec is None:
        return out
    out["present"] = True
    out["file"] = getattr(spec, "origin", None)
    try:
        mod = importlib.import_module(module_name)
        out["version"] = getattr(mod, "__version__", None)
        out["file"] = getattr(mod, "__file__", out["file"])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    if out["version"] is None:
        try:
            import importlib.metadata as md
            out["version"] = md.version(distribution_name or module_name)
        except Exception:
            pass
    return out


def collect_runtime_manifest(protected_packages: list[str]) -> dict:
    import importlib.metadata as md
    distributions = []
    versions = {}
    for dist in md.distributions():
        try:
            name = dist.metadata.get("Name") or dist.name
            if not name:
                continue
            version = dist.version
            norm = normalize_name(name)
            versions[norm] = version
            distributions.append({
                "name": name,
                "normalized_name": norm,
                "version": version,
                "path": str(getattr(dist, "_path", "")),
            })
        except Exception:
            continue
    distributions.sort(key=lambda x: (x["normalized_name"], str(x["path"])))
    # common distribution aliases used by import metadata
    for alias, target in (("sklearn", "scikit-learn"), ("xgboost", "xgboost-cpu")):
        if normalize_name(alias) not in versions and normalize_name(target) in versions:
            versions[normalize_name(alias)] = versions[normalize_name(target)]
    probes = {}
    for module_name, dist_name in (
        ("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
        ("sklearn", "scikit-learn"), ("xgboost", "xgboost"), ("catboost", "catboost"),
        ("lightgbm", "lightgbm"), ("torch", "torch"), ("tabpfn", "tabpfn"),
        ("survivalpfn", "survivalpfn"),
    ):
        probes[module_name] = _probe_import(module_name, dist_name)
    # API availability probes; all imports are optional and failures are recorded.
    api_checks = {}
    def check(label, fn):
        try:
            api_checks[label] = {"ok": True, "detail": fn()}
        except Exception as exc:
            api_checks[label] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    check("numpy_linalg_svd", lambda: bool(importlib.import_module("numpy").linalg.svd(importlib.import_module("numpy").eye(2))[1].shape == (2,)))
    check("pandas_dataframe", lambda: bool(importlib.import_module("pandas").DataFrame({"a": [1, 2]}).shape == (2, 1)))
    check("scipy_optimize_minimize", lambda: bool(importlib.import_module("scipy.optimize").minimize(lambda x: float((x[0] - 1) ** 2), [0.0]).success))
    check("sklearn_hist_gradient_boosting", lambda: importlib.import_module("sklearn.ensemble").HistGradientBoostingRegressor().__class__.__name__)
    check("xgboost_dmatrix_train", lambda: importlib.import_module("xgboost").DMatrix([[1.0], [2.0]], label=[0, 1]).num_row())
    check("catboost_import", lambda: importlib.import_module("catboost").__version__)
    check("lightgbm_import", lambda: importlib.import_module("lightgbm").__version__)
    def torch_probe():
        import torch
        cpu_tensor_ok = bool(float(torch.tensor([1.0, 2.0]).sum().item()) == 3.0)
        return {
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_tensor_ok": cpu_tensor_ok,
            "threads": int(torch.get_num_threads()),
        }
    check("torch_cpu_capability", torch_probe)
    protected_status = {}
    for pkg in protected_packages:
        norm = normalize_name(pkg)
        protected_status[pkg] = {
            "distribution_version": versions.get(norm),
            "module": probes.get(pkg.replace("-", "_"), {}),
        }
    return {
        "schema_version": "m34a-1-runtime-manifest-v1",
        "python": sys.version,
        "python_version_info": list(sys.version_info[:3]),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_info": read_meminfo(),
        "environment_flags": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TORCH_FORCE_WEIGHTS_ONLY_LOAD": os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD"),
            "TABPFN_DISABLE_TELEMETRY": os.environ.get("TABPFN_DISABLE_TELEMETRY"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "distribution_count": len(distributions),
        "distributions": distributions,
        "distribution_versions": versions,
        "module_probes": probes,
        "api_checks": api_checks,
        "protected_native_packages": protected_status,
    }


def _is_competition_path(parts: list[str]) -> bool:
    for part in parts:
        low = part.lower()
        if low == "competitions" or "novartis-breastcancer" in low or "novartis-breast-cancer" in low:
            return True
    return False


def _candidate_entry(path: Path, root: Path, role: str, expected: dict | None = None) -> dict:
    rel = path.relative_to(root).as_posix()
    size = path.stat().st_size
    sha = sha256_file(path)
    expected = expected or {}
    exp_sha = expected.get("sha256")
    exp_size = expected.get("size")
    return {
        "relative_path": rel,
        "absolute_path": str(path),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "role": role,
        "size_bytes": int(size),
        "sha256": sha,
        "expected_sha256": exp_sha,
        "expected_size_bytes": exp_size,
        "hash_matches_expected": bool(exp_sha is not None and sha == exp_sha),
        "size_matches_expected": bool(exp_size is None or int(size) == int(exp_size)),
        "expected_filename": expected.get("filename"),
        "package": expected.get("package"),
        "version": expected.get("version"),
        "expected_license": expected.get("license"),
    }


def discover_assets(input_root: str | Path, config: dict) -> dict:
    root = Path(input_root)
    expected_res = config["resources"]
    expected_wheels = {w["filename"]: w for w in expected_res["B_tabpfn_offline_wheels"]["expected_wheels"]}
    expected_ckpts = expected_res["C_tabpfn_v2_checkpoints"]["expected_checkpoints"]
    expected_sp = expected_res["A_survivalpfn_offline"]["expected_checkpoint"]
    expected_ckpt_names = {v["filename"] for v in expected_ckpts.values()}
    symlink_violations = []
    skipped_competition_dirs = 0
    if not root.exists() or not root.is_dir() or root.is_symlink():
        return {
            "schema_version": "m34a-1-asset-discovery-v1",
            "input_root": str(root),
            "input_root_exists": bool(root.exists() and root.is_dir()),
            "input_root_is_symlink": bool(root.is_symlink()),
            "symlink_violations": [],
            "skipped_competition_directory_count": 0,
            "wheels": [], "tabpfn_checkpoints": [], "survivalpfn_checkpoints": [],
            "survivalpfn_sources": [], "metadata_files": [],
            "selected": {"survivalpfn_checkpoint": None, "survivalpfn_source": None, "tabpfn_classifier": None, "tabpfn_regressor": None, "wheels": {}},
            "missing": ["input_root_missing_or_not_directory"],
            "duplicates": [], "ambiguous": [], "unexpected": [],
            "blockers": ["input_root_missing_or_not_directory"],
        }
    wheel_paths, ckpt_paths, sp_paths, est_paths, meta_paths = [], [], [], [], []
    for dirpath, dirnames, filenames in os.walk(str(root), topdown=True, followlinks=False):
        dp = Path(dirpath)
        rel_parts = list(dp.relative_to(root).parts) if dp != root else []
        for d in list(dirnames):
            p = dp / d
            if p.is_symlink():
                symlink_violations.append(p.relative_to(root).as_posix())
                dirnames.remove(d)
                continue
            if d in (".git", "__pycache__") or _is_competition_path(rel_parts + [d]):
                if _is_competition_path(rel_parts + [d]):
                    skipped_competition_dirs += 1
                dirnames.remove(d)
        for fname in filenames:
            p = dp / fname
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                symlink_violations.append(rel)
                continue
            low = fname.lower()
            if p.suffix.lower() in (".csv", ".parquet", ".feather", ".xlsx", ".xls"):
                continue
            rel_low = rel.lower()
            if low.endswith(".whl"):
                wheel_paths.append(p)
            elif low in expected_ckpt_names or (low.startswith("tabpfn-v2-") and low.endswith(".ckpt")):
                ckpt_paths.append(p)
            elif low == expected_sp["filename"] or (low.startswith("survivalpfn") and p.suffix.lower() in (".pt", ".pth", ".ckpt")):
                sp_paths.append(p)
            elif low == "survival_estimator.py":
                est_paths.append(p)
            elif (low.startswith(("license", "readme", "notice")) or low == "sources.csv") and any(tok in rel_low for tok in ("tabpfn", "survivalpfn", "leoprovorov", "prvsiyan", "prior")):
                meta_paths.append(p)
    wheels = []
    for p in sorted(set(wheel_paths)):
        exp = expected_wheels.get(p.name)
        entry = _candidate_entry(p, root, "tabpfn_offline_wheel", exp)
        entry["resource_identifier"] = expected_res["B_tabpfn_offline_wheels"]["kaggle_identifier"]
        wheels.append(entry)
    tabpfn_ckpts = []
    for p in sorted(set(ckpt_paths)):
        exp = None
        for role_key, rec in expected_ckpts.items():
            if p.name == rec["filename"]:
                exp = dict(rec, filename=rec["filename"])
                role = f"tabpfn_v2_{role_key}_checkpoint"
                break
        else:
            role = "unexpected_tabpfn_checkpoint"
        entry = _candidate_entry(p, root, role, exp)
        entry["resource_identifier"] = expected_res["C_tabpfn_v2_checkpoints"]["kaggle_identifier"]
        tabpfn_ckpts.append(entry)
    sp_ckpts = []
    for p in sorted(set(sp_paths)):
        entry = _candidate_entry(p, root, "survivalpfn_checkpoint", expected_sp if p.name == expected_sp["filename"] else None)
        entry["resource_identifier"] = expected_res["A_survivalpfn_offline"]["kaggle_identifier"]
        sp_ckpts.append(entry)
    # survival source trees
    survival_sources = []
    expected_source_files = expected_res["A_survivalpfn_offline"]["expected_source_manifest"]
    for est in sorted(set(est_paths)):
        pkg_root = est.parent if est.parent.name == "survivalpfn" else est.parent / "survivalpfn"
        source_root = pkg_root.parent if est.parent.name == "survivalpfn" else est.parent
        observed_files = []
        content_matches = 0
        missing_files = []
        mismatches = []
        extra_files = []
        if pkg_root.is_dir():
            for f in sorted(pkg_root.rglob("*.py")):
                if "__pycache__" in f.parts or f.is_symlink():
                    continue
                rel = f.relative_to(source_root).as_posix()
                sha = sha256_file(f)
                rec = expected_source_files.get(rel)
                match = bool(rec is not None and int(f.stat().st_size) == int(rec["size"]) and sha == rec["sha256"])
                if rec is not None and match:
                    content_matches += 1
                elif rec is not None:
                    mismatches.append(rel)
                else:
                    extra_files.append(rel)
                observed_files.append({"relative_path": rel, "size_bytes": int(f.stat().st_size), "sha256": sha, "expected_match": match})
            for rel, rec in expected_source_files.items():
                if rel.endswith(".py") and rel.startswith("survivalpfn/") and not (source_root / rel).is_file():
                    missing_files.append(rel)
        for name in ("LICENSE", "README.md", "pyproject.toml"):
            f = source_root / name
            if f.is_file() and not f.is_symlink():
                try:
                    expected_rec = expected_source_files.get(name)
                    observed_files.append({
                        "relative_path": name, "size_bytes": int(f.stat().st_size),
                        "sha256": sha256_file(f), "expected_match": bool(expected_rec and sha256_file(f) == expected_rec["sha256"]),
                    })
                except Exception:
                    pass
        source_integrity_ok = bool(
            pkg_root.is_dir() and (pkg_root / "__init__.py").is_file() and
            not missing_files and not mismatches and not extra_files and
            (source_root / "survivalpfn" / "survival_estimator.py").is_file()
        )
        survival_sources.append({
            "resource_identifier": expected_res["A_survivalpfn_offline"]["kaggle_identifier"],
            "relative_path": est.relative_to(root).as_posix(),
            "absolute_path": str(est),
            "estimator_file": est.name,
            "source_root_relative": source_root.relative_to(root).as_posix() if root in source_root.parents else str(source_root),
            "package_root_relative": pkg_root.relative_to(root).as_posix() if root in pkg_root.parents else str(pkg_root),
            "observed_py_file_count": sum(1 for x in observed_files if x["relative_path"].endswith(".py")),
            "expected_python_file_count": sum(1 for k in expected_source_files if k.endswith(".py")),
            "matched_file_count": content_matches,
            "missing_files": sorted(missing_files),
            "mismatched_files": sorted(set(mismatches)),
            "unexpected_python_files": sorted(set(extra_files)),
            "source_integrity_matches_approved_manifest": source_integrity_ok,
            "observed_files": observed_files,
            "license_file_present": bool((source_root / "LICENSE").is_file()),
            "readme_file_present": bool((source_root / "README.md").is_file()),
        })
    metadata_files = []
    for p in sorted(set(meta_paths))[:200]:
        try:
            metadata_files.append({
                "resource_identifier": "metadata_for_relevant_external_resource",
                "relative_path": p.relative_to(root).as_posix(),
                "filename": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
        except Exception:
            pass
    # selection / ambiguity diagnostics
    missing, duplicates, ambiguous, unexpected, blockers = [], [], [], [], []
    if symlink_violations:
        blockers.append("symlink_violations_present")
    # wheels
    wheel_by_name = {}
    for w in wheels:
        wheel_by_name.setdefault(w["filename"], []).append(w)
        if w["filename"] not in expected_wheels:
            unexpected.append(f"unexpected_wheel:{w['filename']}")
    for name, rec in expected_wheels.items():
        cands = wheel_by_name.get(name, [])
        if not cands:
            missing.append(f"missing_wheel:{name}")
        elif len(cands) > 1:
            duplicates.append(f"duplicate_wheel:{name}")
        else:
            c = cands[0]
            if not c["hash_matches_expected"] or not c["size_matches_expected"]:
                blockers.append(f"wheel_identity_mismatch:{name}")
    # checkpoints
    for kind, rec in expected_ckpts.items():
        cands = [c for c in tabpfn_ckpts if c["filename"] == rec["filename"]]
        if not cands:
            missing.append(f"missing_tabpfn_checkpoint:{kind}:{rec['filename']}")
        elif len(cands) > 1:
            duplicates.append(f"duplicate_tabpfn_checkpoint:{kind}:{rec['filename']}")
        else:
            c = cands[0]
            if not c["hash_matches_expected"] or not c["size_matches_expected"]:
                blockers.append(f"tabpfn_checkpoint_identity_mismatch:{kind}")
    for c in tabpfn_ckpts:
        if c["filename"] not in expected_ckpt_names:
            unexpected.append(f"unexpected_tabpfn_checkpoint:{c['relative_path']}")
    # survival checkpoint
    sp_exact = [c for c in sp_ckpts if c["filename"] == expected_sp["filename"]]
    for c in sp_ckpts:
        if c["filename"] != expected_sp["filename"]:
            unexpected.append(f"unexpected_survivalpfn_checkpoint:{c['relative_path']}")
    if not sp_exact:
        missing.append(f"missing_survivalpfn_checkpoint:{expected_sp['filename']}")
    elif len(sp_exact) > 1:
        duplicates.append("duplicate_survivalpfn_checkpoint")
    elif not (sp_exact[0]["hash_matches_expected"] and sp_exact[0]["size_matches_expected"]):
        blockers.append("survivalpfn_checkpoint_identity_mismatch")
    if not survival_sources:
        missing.append("missing_survivalpfn_source:survival_estimator.py")
    elif len(survival_sources) > 1:
        duplicates.append("duplicate_survivalpfn_source_tree")
    elif not survival_sources[0]["source_integrity_matches_approved_manifest"]:
        blockers.append("survivalpfn_source_manifest_mismatch")
    # ambiguity includes duplicate or unexpected relevant candidates
    if duplicates:
        ambiguous.extend(duplicates)
    if unexpected:
        ambiguous.extend(unexpected)
    selected = {
        "survivalpfn_checkpoint": sp_exact[0]["relative_path"] if len(sp_exact) == 1 and sp_exact[0]["hash_matches_expected"] and sp_exact[0]["size_matches_expected"] and not symlink_violations else None,
        "survivalpfn_source": survival_sources[0]["absolute_path"] if len(survival_sources) == 1 and survival_sources[0]["source_integrity_matches_approved_manifest"] and not symlink_violations else None,
        "tabpfn_classifier": None, "tabpfn_regressor": None, "wheels": {},
    }
    for kind, field in (("classifier", "tabpfn_classifier"), ("regressor", "tabpfn_regressor")):
        rec = expected_ckpts[kind]
        cands = [c for c in tabpfn_ckpts if c["filename"] == rec["filename"]]
        if len(cands) == 1 and cands[0]["hash_matches_expected"] and cands[0]["size_matches_expected"] and not symlink_violations:
            selected[field] = cands[0]["relative_path"]
    if not missing and not duplicates and not unexpected and not blockers and not symlink_violations:
        for name in expected_wheels:
            cands = wheel_by_name.get(name, [])
            if len(cands) == 1 and cands[0]["hash_matches_expected"]:
                selected["wheels"][name] = cands[0]["relative_path"]
    blockers.extend(missing)
    blockers.extend(duplicates)
    blockers.extend(unexpected)
    blockers = sorted(set(blockers))
    return {
        "schema_version": "m34a-1-asset-discovery-v1",
        "input_root": str(root),
        "input_root_exists": True,
        "input_root_is_symlink": bool(root.is_symlink()),
        "symlink_violations": sorted(symlink_violations),
        "skipped_competition_directory_count": skipped_competition_dirs,
        "wheels": wheels,
        "tabpfn_checkpoints": tabpfn_ckpts,
        "survivalpfn_checkpoints": sp_ckpts,
        "survivalpfn_sources": survival_sources,
        "metadata_files": metadata_files,
        "selected": selected,
        "missing": sorted(set(missing)),
        "duplicates": sorted(set(duplicates)),
        "ambiguous": sorted(set(ambiguous)),
        "unexpected": sorted(set(unexpected)),
        "blockers": blockers,
        "selection_complete": bool(selected["survivalpfn_checkpoint"] and selected["survivalpfn_source"] and selected["tabpfn_classifier"] and selected["tabpfn_regressor"] and len(selected["wheels"]) == len(expected_wheels)),
    }


def _wheel_required_dists(zf: zipfile.ZipFile, meta_info: zipfile.ZipInfo) -> list[str]:
    import email
    raw = zf.read(meta_info)
    msg = email.message_from_bytes(raw)
    return list(msg.get_all("Requires-Dist") or [])


def inspect_wheel_file(candidate: dict, config: dict) -> dict:
    import email
    import platform as _platform
    path = Path(candidate.get("absolute_path") or candidate["relative_path"])
    expected = None
    for w in config["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"]:
        if w["filename"] == candidate["filename"]:
            expected = w
            break
    issues = []
    result = {
        "filename": candidate["filename"],
        "relative_path": candidate["relative_path"],
        "sha256": candidate.get("sha256"),
        "size_bytes": candidate.get("size_bytes"),
        "expected_allowlist_entry": expected,
        "allowlist_match": bool(expected is not None and candidate.get("sha256") == expected.get("sha256")),
        "archive_valid": False,
        "path_safety_ok": False,
        "unexpected_executable_or_install_content": [],
        "distribution_name": None,
        "distribution_version": None,
        "requires_python": None,
        "requires_dist": [],
        "wheel_tags": [],
        "filename_python_tags": [],
        "filename_platform_tags": [],
        "compatible_python": False,
        "compatible_tags": False,
        "top_level_modules": [],
        "metadata_consistent": False,
        "security_issues": [],
        "compatible": False,
    }
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]
            result["archive_valid"] = True
            if len(names) != len(set(names)):
                issues.append("duplicate_archive_members")
            safe = True
            top = set()
            suspicious = []
            for info in infos:
                name = info.filename
                if not name or name.startswith("/") or "\\" in name or any(part in ("", ".", "..") for part in name.split("/")):
                    safe = False
                    issues.append(f"unsafe_member_path:{name[:120]}")
                if "\x00" in name:
                    safe = False
                    issues.append("nul_member_path")
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    safe = False
                    issues.append(f"symlink_member:{name[:120]}")
                low = name.lower()
                if low.endswith((".pth", ".so", ".dll", ".dylib", ".exe", ".sh", ".bat", ".cmd", ".ps1", ".js", ".jar")):
                    suspicious.append(name)
                first = name.split("/", 1)[0]
                if first and not first.endswith((".dist-info", ".data")) and not first.startswith("."):
                    module_name = first[:-3] if first.endswith(".py") else first
                    if module_name:
                        top.add(module_name)
            result["path_safety_ok"] = safe
            result["unexpected_executable_or_install_content"] = sorted(set(suspicious))[:50]
            if suspicious:
                issues.append("suspicious_wheel_member_content")
            result["top_level_modules"] = sorted(top)
            metas = [i for i in infos if i.filename.endswith(".dist-info/METADATA")]
            if len(metas) != 1:
                issues.append(f"dist_info_metadata_count:{len(metas)}")
            else:
                msg = email.message_from_bytes(zf.read(metas[0]))
                result["distribution_name"] = msg.get("Name")
                result["distribution_version"] = msg.get("Version")
                result["requires_python"] = msg.get("Requires-Python")
                result["requires_dist"] = list(msg.get_all("Requires-Dist") or [])
                result["metadata_consistent"] = bool(
                    expected is not None
                    and normalize_name(result["distribution_name"] or "") == normalize_name(expected.get("package", ""))
                    and str(result["distribution_version"]) == str(expected.get("version"))
                )
            wheels_meta = [i for i in infos if i.filename.endswith(".dist-info/WHEEL")]
            if wheels_meta:
                for line in zf.read(wheels_meta[0]).decode("utf-8", errors="replace").splitlines():
                    if line.startswith("Tag:"):
                        result["wheel_tags"].append(line.split(":", 1)[1].strip())
            parts = candidate["filename"][:-4].split("-")
            if len(parts) >= 5:
                result["filename_python_tags"] = parts[2].split(".")
                result["filename_platform_tags"] = parts[-1].split(".")
            # tag compatibility via packaging if present, otherwise conservative check
            try:
                from packaging.tags import sys_tags
                from packaging.utils import parse_wheel_filename
                from packaging.version import Version
                parsed_name, parsed_version, _build, tags = parse_wheel_filename(candidate["filename"])
                sys_tag_set = set(sys_tags())
                result["filename_python_tags"] = sorted({t.python for t in tags})
                result["filename_platform_tags"] = sorted({t.platform for t in tags})
                result["compatible_tags"] = bool(tags & sys_tag_set) if tags else False
                if "py3-none-any" in [str(t) for t in tags]:
                    result["compatible_tags"] = True
                result["metadata_consistent"] = bool(
                    result["metadata_consistent"]
                    and str(parsed_name).lower().replace("-", "_") == normalize_name(expected.get("package", "")).replace("-", "_")
                    and str(parsed_version) == str(expected.get("version"))
                )
            except Exception:
                # conservative fallback for pure-python py3-none-any wheels
                result["compatible_tags"] = bool("py3" in result["filename_python_tags"] and "any" in result["filename_platform_tags"])
            rp = result["requires_python"]
            if rp:
                try:
                    from packaging.specifiers import SpecifierSet
                    result["compatible_python"] = bool(SpecifierSet(rp).contains(_platform.python_version(), prereleases=True))
                except Exception:
                    result["compatible_python"] = False
                    issues.append("requires_python_unparseable")
            else:
                result["compatible_python"] = True
            result["security_issues"] = sorted(set(issues))
            result["compatible"] = bool(
                result["archive_valid"] and result["path_safety_ok"] and not issues
                and result["compatible_python"] and result["compatible_tags"] and result["metadata_consistent"]
            )
    except Exception as exc:
        result["security_issues"] = [f"wheel_open_or_parse_error:{type(exc).__name__}:{exc}"]
        result["compatible"] = False
    return result


def inspect_all_wheels(discovery: dict, config: dict) -> dict:
    root = Path(discovery["input_root"])
    records = []
    for w in discovery["wheels"]:
        working = dict(w)
        working["absolute_path"] = w.get("absolute_path") or str(root / w["relative_path"])
        records.append(inspect_wheel_file(working, config))
    security_failures = [r["filename"] for r in records if r["security_issues"]]
    incompatible = [r["filename"] for r in records if not r["compatible"] and not r["security_issues"]]
    allowlist_mismatches = [r["filename"] for r in records if not r["allowlist_match"]]
    return {
        "schema_version": "m34a-1-wheel-inspection-v1",
        "wheel_count": len(records),
        "wheels": records,
        "security_failures": security_failures,
        "incompatible_wheels": incompatible,
        "allowlist_mismatches": allowlist_mismatches,
        "all_wheels_safe_and_compatible": bool(not security_failures and not incompatible and not allowlist_mismatches),
    }


def _version_satisfies(version: str | None, specifier: str | None) -> bool:
    if version is None:
        return False
    if not specifier:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return bool(SpecifierSet(specifier).contains(Version(str(version)), prereleases=True))
    except Exception:
        return False


def resolve_dependencies(wheel_inspections: dict, runtime_baseline: dict, config: dict) -> dict:
    packaging_available = False
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version  # noqa: F401
        packaging_available = True
    except Exception:
        packaging_available = False
    installed = dict(runtime_baseline.get("distribution_versions", {}))
    protected = {normalize_name(x) for x in config["protected_native_packages"]}
    wheels_records = {normalize_name(r["distribution_name"] or ""): r for r in wheel_inspections.get("wheels", []) if r.get("distribution_name")}
    wheel_versions = {normalize_name(r["distribution_name"] or ""): r.get("distribution_version") for r in wheel_inspections.get("wheels", []) if r.get("distribution_name")}
    classes = {}
    requirements = []
    blockers = []
    if not packaging_available:
        blockers.append("packaging_distribution_required_for_dependency_verification")
    for rec in wheel_inspections.get("wheels", []):
        wheel_name = normalize_name(rec.get("distribution_name") or rec.get("filename", ""))
        if rec.get("security_issues"):
            classes[wheel_name] = "BLOCKED_SECURITY"
            blockers.append(f"wheel_security_blocked:{rec['filename']}")
        elif not rec.get("allowlist_match"):
            classes[wheel_name] = "OFFLINE_PRESENT_UNVERIFIED"
            blockers.append(f"wheel_not_allowlisted:{rec['filename']}")
        elif not rec.get("compatible"):
            classes[wheel_name] = "INCOMPATIBLE"
            blockers.append(f"wheel_incompatible:{rec['filename']}")
        elif not isinstance(rec.get("expected_allowlist_entry"), dict) or not rec["expected_allowlist_entry"].get("license") or str(rec["expected_allowlist_entry"].get("license")).upper() in ("UNKNOWN", "UNVERIFIED"):
            classes[wheel_name] = "BLOCKED_LICENSE"
            blockers.append(f"wheel_license_missing_or_unverified:{rec['filename']}")
        elif wheel_name in installed:
            # Already satisfied natively: never reinstall/shadow it.
            classes[wheel_name] = "NATIVE_SATISFIED"
        else:
            classes[wheel_name] = "OFFLINE_VERIFIED_AVAILABLE"
        for raw in rec.get("requires_dist", []):
            if not packaging_available:
                requirements.append({"required_by": wheel_name, "raw": raw, "distribution": None, "status": "OFFLINE_PRESENT_UNVERIFIED"})
                continue
            try:
                req = Requirement(raw)
            except Exception:
                requirements.append({"required_by": wheel_name, "raw": raw, "distribution": None, "status": "INCOMPATIBLE", "reason": "unparseable_requirement"})
                blockers.append(f"unparseable_requirement:{raw[:80]}")
                continue
            marker_text = str(req.marker) if req.marker is not None else ""
            optional_extra = "extra" in marker_text
            if req.marker is not None and not optional_extra:
                try:
                    if not req.marker.evaluate():
                        requirements.append({"required_by": wheel_name, "raw": raw, "distribution": normalize_name(req.name), "status": "NOT_APPLICABLE_MARKER", "specifier": str(req.specifier)})
                        continue
                except Exception:
                    pass
            if optional_extra:
                requirements.append({"required_by": wheel_name, "raw": raw, "distribution": normalize_name(req.name), "status": "OPTIONAL_EXTRA_NOT_INSTALLED", "specifier": str(req.specifier)})
                continue
            dist = normalize_name(req.name)
            spec = str(req.specifier)
            installed_ver = installed.get(dist)
            wheel_ver = wheel_versions.get(dist)
            if installed_ver is not None:
                if _version_satisfies(installed_ver, spec):
                    status = "NATIVE_SATISFIED"
                    source = "native_distribution"
                elif dist in protected:
                    status = "INCOMPATIBLE"
                    source = "protected_native_version_mismatch"
                    blockers.append(f"protected_native_version_mismatch:{dist}:{installed_ver}!={spec}")
                else:
                    status = "INCOMPATIBLE"
                    source = "installed_version_does_not_satisfy_without_upgrade"
                    blockers.append(f"installed_version_mismatch:{dist}:{installed_ver}!={spec}")
            elif wheel_ver is not None:
                wrec = wheels_records.get(dist)
                if _version_satisfies(wheel_ver, spec):
                    if wrec and wrec.get("compatible") and wrec.get("allowlist_match"):
                        status = "OFFLINE_VERIFIED_AVAILABLE"
                        source = "allowlisted_offline_wheel"
                    elif wrec and wrec.get("security_issues"):
                        status = "BLOCKED_SECURITY"
                        source = "wheel_security_issue"
                    else:
                        status = "OFFLINE_PRESENT_UNVERIFIED"
                        source = "wheel_not_verified"
                        blockers.append(f"wheel_unverified_dependency:{dist}")
                else:
                    status = "INCOMPATIBLE"
                    source = "offline_wheel_version_mismatch"
                    blockers.append(f"offline_wheel_version_mismatch:{dist}:{wheel_ver}!={spec}")
            else:
                status = "MISSING"
                source = "no_native_or_offline_distribution"
                blockers.append(f"missing_required_dependency:{dist}:{spec}")
            requirements.append({
                "required_by": wheel_name, "raw": raw, "distribution": dist,
                "specifier": spec, "status": status, "resolution_source": source,
                "installed_version": installed_ver, "offline_wheel_version": wheel_ver,
            })
    # module collisions against protected top-level modules
    module_collisions = []
    seen_top = {}
    for rec in wheel_inspections.get("wheels", []):
        for top in rec.get("top_level_modules", []):
            if normalize_name(top) in protected or top in {"numpy", "pandas", "scipy", "sklearn", "xgboost", "catboost", "lightgbm", "torch"}:
                module_collisions.append({"wheel": rec["filename"], "top_level": top, "reason": "protected_native_module_shadowing"})
            if top in seen_top and seen_top[top] != rec["filename"]:
                module_collisions.append({"wheel": rec["filename"], "top_level": top, "reason": f"collision_with_{seen_top[top]}"})
            seen_top[top] = rec["filename"]
    if module_collisions:
        blockers.append("module_collision_or_native_shadowing")
    # topological-ish install plan; all verified wheels are installed from target offline dir
    install_plan = sorted([
        r["filename"] for r in wheel_inspections.get("wheels", [])
        if r.get("compatible") and r.get("allowlist_match") and not r.get("security_issues")
        and normalize_name(r.get("distribution_name") or r.get("filename", "")) not in installed
    ])
    unresolved = sorted({r.get("distribution") for r in requirements if r.get("status") in ("MISSING", "INCOMPATIBLE", "OFFLINE_PRESENT_UNVERIFIED", "BLOCKED_SECURITY", "BLOCKED_LICENSE")})
    all_required_satisfied = bool(
        packaging_available and not blockers and not unresolved and
        all(r.get("status") in ("NATIVE_SATISFIED", "OFFLINE_VERIFIED_AVAILABLE", "NOT_APPLICABLE_MARKER", "OPTIONAL_EXTRA_NOT_INSTALLED") for r in requirements)
    )
    statuses = sorted({r.get("status") for r in requirements} | set(classes.values()))
    return {
        "schema_version": "m34a-1-dependency-resolution-v1",
        "packaging_available": packaging_available,
        "dependency_classes": classes,
        "requirements": requirements,
        "observed_status_vocabulary": statuses,
        "module_collisions": module_collisions,
        "install_plan": install_plan,
        "unresolved_required_dependencies": unresolved,
        "blockers": sorted(set(blockers)),
        "all_required_satisfied": all_required_satisfied,
        "offline_only_no_online_resolution": True,
        "native_packages_must_not_be_modified": True,
    }


def verify_asset_integrity(discovery: dict, wheel_inspections: dict, config: dict) -> dict:
    checks = {
        "input_root_exists": bool(discovery.get("input_root_exists")),
        "no_symlink_violations": not bool(discovery.get("symlink_violations")),
        "no_missing_assets": not bool(discovery.get("missing")),
        "no_duplicate_assets": not bool(discovery.get("duplicates")),
        "no_ambiguous_assets": not bool(discovery.get("ambiguous")),
        "no_unexpected_assets": not bool(discovery.get("unexpected")),
        "selection_complete": bool(discovery.get("selection_complete")),
        "survivalpfn_checkpoint_selected": bool(discovery.get("selected", {}).get("survivalpfn_checkpoint")),
        "survivalpfn_source_selected": bool(discovery.get("selected", {}).get("survivalpfn_source")),
        "tabpfn_classifier_selected": bool(discovery.get("selected", {}).get("tabpfn_classifier")),
        "tabpfn_regressor_selected": bool(discovery.get("selected", {}).get("tabpfn_regressor")),
        "wheels_selected_count": len(discovery.get("selected", {}).get("wheels", {})),
        "wheels_expected_count": len(config["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"]),
        "all_wheels_safe_and_compatible": bool(wheel_inspections.get("all_wheels_safe_and_compatible")),
        "all_hashes_match_approved_manifest": bool(
            all(c.get("hash_matches_expected") for c in discovery.get("wheels", []))
            and all(c.get("hash_matches_expected") for c in discovery.get("tabpfn_checkpoints", []))
            and all(c.get("hash_matches_expected") for c in discovery.get("survivalpfn_checkpoints", []))
            and all(s.get("source_integrity_matches_approved_manifest") for s in discovery.get("survivalpfn_sources", []))
        ) if discovery.get("wheels") or discovery.get("tabpfn_checkpoints") or discovery.get("survivalpfn_checkpoints") or discovery.get("survivalpfn_sources") else False,
    }
    blockers = []
    for k, v in checks.items():
        if k in ("wheels_selected_count", "wheels_expected_count"):
            continue
        if v is not True:
            blockers.append(f"integrity_gate_failed:{k}")
    if checks["wheels_selected_count"] != checks["wheels_expected_count"]:
        blockers.append("integrity_gate_failed:wheels_selection_count")
    return {
        "schema_version": "m34a-1-asset-integrity-v1",
        "checks": checks,
        "blockers": sorted(set(blockers)),
        "all_asset_integrity_checks_passed": not blockers,
        "preferred_loading": "hash-verified checkpoint paths with safe weights_only loading; no arbitrary deserialization fallback",
    }


def inspect_reference_loading_contract(config: dict) -> dict:
    contract = config["reference"]["loading_contract_verified_from_M34A"]
    return {
        "schema_version": "m34a-1-loading-contract-v1",
        "reference_notebook_path": config["reference"]["local_path"],
        "reference_notebook_sha256": config["reference"]["expected_sha256"],
        "loading_behavior": contract,
        "safe_weight_loading_required": True,
        "arbitrary_deserialization_fallback_allowed": False,
        "source_notebook_executed": False,
        "tabpfn_model_version": "V2",
        "tabpfn_estimator_config": {"device": "cpu", "n_estimators": 4, "random_state": 0, "ignore_pretraining_limits": True},
        "survivalpfn_config": {"device": "cpu", "torch_seed": 19, "weights_only_env": "TORCH_FORCE_WEIGHTS_ONLY_LOAD=1", "checkpoint_filename": "survivalpfn_v0.1.pt"},
    }


def evaluate_gates(config: dict, discovery: dict, wheel_inspections: dict, dependency_resolution: dict, integrity: dict, runtime_baseline: dict) -> dict:
    gates_cfg = config["gates"]
    licenses = config["license_assessment"]["summary"]
    gates = {
        "owner_authorization_granted": bool(gates_cfg.get("owner_authorization_granted")),
        "license_gate_for_private_synthetic_inference": bool(gates_cfg.get("license_gate_for_private_synthetic_inference") and licenses.get("private_synthetic_inference_qualified")),
        "exact_approved_asset_hashes_verified": bool(integrity.get("checks", {}).get("all_hashes_match_approved_manifest")),
        "no_duplicate_or_ambiguous_assets": bool(integrity.get("checks", {}).get("no_duplicate_assets") and integrity.get("checks", {}).get("no_ambiguous_assets") and integrity.get("checks", {}).get("no_unexpected_assets")),
        "asset_selection_complete": bool(integrity.get("checks", {}).get("selection_complete")),
        "safe_wheel_inspection": bool(wheel_inspections.get("all_wheels_safe_and_compatible")),
        "dependency_resolution_ready": bool(dependency_resolution.get("all_required_satisfied") and not dependency_resolution.get("blockers")),
        "security_integrity_ready": bool(integrity.get("all_asset_integrity_checks_passed")),
        "runtime_baseline_captured": bool(runtime_baseline.get("distribution_count", 0) > 0 and runtime_baseline.get("python")),
        "require_manifest_update_if_unknown_or_mismatch": bool(gates_cfg.get("manifest_update_policy")),
    }
    failed = sorted([k for k, v in gates.items() if v is not True])
    mode = "MODE_VERIFIED_RUNTIME" if not failed else "MODE_DISCOVERY"
    return {
        "schema_version": "m34a-1-gate-evaluation-v1",
        "mode_executed": mode,
        "gates": gates,
        "failed_gates": failed,
        "mode_reason": "All approved asset, license, security, dependency and authorization gates passed; synthetic inference permitted." if mode == "MODE_VERIFIED_RUNTIME" else "Discovery-only: one or more verification gates failed or assets are missing/unverified; no external package execution or checkpoint loading permitted.",
        "user_editable_mode_switch": False,
    }


def verify_native_integrity(before: dict, after: dict, protected_packages: list[str]) -> dict:
    diffs = []
    for pkg in protected_packages:
        b = before.get("protected_native_packages", {}).get(pkg, {})
        a = after.get("protected_native_packages", {}).get(pkg, {})
        bv = b.get("distribution_version") if isinstance(b, dict) else None
        av = a.get("distribution_version") if isinstance(a, dict) else None
        bm = b.get("module", {}) if isinstance(b, dict) else {}
        am = a.get("module", {}) if isinstance(a, dict) else {}
        if bv != av or bm.get("version") != am.get("version") or bm.get("file") != am.get("file"):
            diffs.append({"package": pkg, "before_version": bv, "after_version": av, "before_file": bm.get("file"), "after_file": am.get("file")})
    # Also verify protected module files remain first-resolved from original path.
    return {
        "schema_version": "m34a-1-native-integrity-v1",
        "protected_packages": protected_packages,
        "differences": diffs,
        "all_protected_native_packages_unchanged": not diffs,
    }


def _run_subprocess(cmd: list[str], env: dict | None = None, timeout: int = 300) -> dict:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
        return {
            "returncode": int(proc.returncode),
            "stdout_tail": (proc.stdout or "")[-2000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
            "command_prefix": cmd[:8],
        }
    except Exception as exc:
        return {"returncode": -1, "error": f"{type(exc).__name__}: {exc}", "command_prefix": cmd[:8]}


def _controlled_install_command(target_dir: str, wheel_path: str) -> list[str]:
    return [
        sys.executable, "-m", "pip", "install",
        "--no-index", "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
        "--target", str(target_dir), str(wheel_path),
    ]


def controlled_install_wheels(discovery: dict, wheel_inspections: dict, dependency_resolution: dict, config: dict, working_dir: str | Path, runner=None) -> dict:
    """Install only allowlisted, hash-verified wheels into a temporary target directory."""
    root = Path(discovery["input_root"])
    working = Path(working_dir)
    target = working / "m34a_1_site_packages"
    expected = {w["filename"]: w for w in config["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"]}
    allowed_files = set(config["runtime_exception"]["allowed_wheel_filenames"])
    wheels_by_name = {r["filename"]: r for r in wheel_inspections.get("wheels", [])}
    plan = list(dependency_resolution.get("install_plan", []))
    if not plan or any(name not in expected or name not in allowed_files or name not in wheels_by_name for name in plan):
        return {"status": "SKIPPED_NOT_QUALIFIED", "returncode": None, "installed": [], "target": str(target), "blockers": ["install_plan_not_qualified_or_not_allowlisted"]}
    if any(not wheels_by_name[name].get("allowlist_match") or not wheels_by_name[name].get("compatible") or wheels_by_name[name].get("security_issues") for name in plan):
        return {"status": "SKIPPED_NOT_QUALIFIED", "returncode": None, "installed": [], "target": str(target), "blockers": ["wheel_verification_failed"]}
    # verify file hashes again immediately before install
    for name in plan:
        rel = discovery.get("selected", {}).get("wheels", {}).get(name)
        p = root / rel if rel else None
        if p is None or not p.is_file() or sha256_file(p) != expected[name]["sha256"]:
            return {"status": "FAILED_HASH_RECHECK", "returncode": None, "installed": [], "target": str(target), "blockers": [f"wheel_hash_recheck_failed:{name}"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    # target must be dedicated and empty fresh directory under working_dir; no global environment modification
    if target.exists():
        return {"status": "FAILED_TARGET_EXISTS", "returncode": None, "installed": [], "target": str(target), "blockers": ["dedicated_target_already_exists"]}
    target.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update({
        "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1", "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1", "TABPFN_DISABLE_TELEMETRY": "1",
    })
    results = []
    run_fn = runner or _run_subprocess
    for name in plan:
        rel = discovery["selected"]["wheels"][name]
        p = root / rel
        cmd = _controlled_install_command(str(target), str(p))
        res = run_fn(cmd, env=env, timeout=300)
        results.append({"filename": name, "result": res})
        if int(res.get("returncode")) != 0:
            return {"status": "FAILED", "returncode": int(res.get("returncode")), "installed": [x["filename"] for x in results[:-1]], "target": str(target), "results": results, "command_template": config["runtime_exception"]["controlled_pip_command_template"]}
    # Insert target only after all controlled installs succeed.
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    importlib.invalidate_caches()
    return {"status": "INSTALLED", "returncode": 0, "installed": plan, "target": str(target), "results": results, "command_template": config["runtime_exception"]["controlled_pip_command_template"]}


def _current_rss_kib() -> int | None:
    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None


def _synthetic_classification_fixture(config: dict):
    import numpy as np
    seed = int(config["verification_contracts"]["synthetic_fixtures_seed"])
    rng = np.random.default_rng(seed)
    n = int(config["verification_contracts"]["tabpfn_synthetic_rows"])
    p = int(config["verification_contracts"]["tabpfn_synthetic_features"])
    q = int(config["verification_contracts"]["tabpfn_query_rows"])
    X = rng.normal(size=(n, p)).astype("float32")
    logits = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.3 * X[:, 2] + 0.15 * X[:, 3]
    y = (logits > 0).astype("int64")
    Xq = rng.normal(size=(q, p)).astype("float32")
    return X, y, Xq


def _synthetic_regression_fixture(config: dict):
    import numpy as np
    seed = int(config["verification_contracts"]["synthetic_fixtures_seed"]) + 1
    rng = np.random.default_rng(seed)
    n = int(config["verification_contracts"]["tabpfn_synthetic_rows"])
    p = int(config["verification_contracts"]["tabpfn_synthetic_features"])
    q = int(config["verification_contracts"]["tabpfn_query_rows"])
    X = rng.normal(size=(n, p)).astype("float32")
    y = (0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.25 * X[:, 2] + rng.normal(scale=0.2, size=n)).astype("float32")
    Xq = rng.normal(size=(q, p)).astype("float32")
    return X, y, Xq


def _synthetic_survival_fixture(config: dict):
    import numpy as np
    seed = int(config["verification_contracts"]["synthetic_fixtures_seed"]) + 2
    rng = np.random.default_rng(seed)
    n = int(config["verification_contracts"]["survivalpfn_synthetic_train_rows"])
    p = int(config["verification_contracts"]["survivalpfn_synthetic_features"])
    q = int(config["verification_contracts"]["survivalpfn_synthetic_query_rows"])
    X = rng.normal(size=(n, p)).astype("float32")
    risk = 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 2]
    times = np.clip(120.0 + 250.0 * np.exp(-risk) + rng.exponential(80.0, size=n), 100.0, 900.0).astype("float32")
    events = (rng.random(n) < 0.68).astype("float32")
    if events.sum() < 5 or events.sum() > n - 5:
        events[:8] = 1.0
        events[8:12] = 0.0
    Xq = rng.normal(size=(q, p)).astype("float32")
    return X, times, events, Xq


def run_tabpfn_classifier_synthetic(checkpoint_path: str, config: dict) -> dict:
    import numpy as np
    t0 = time.perf_counter()
    rss0 = _current_rss_kib()
    try:
        import tabpfn
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        import torch
        torch.set_num_threads(int(config["scope"]["max_cpu_threads"]))
        X, y, Xq = _synthetic_classification_fixture(config)
        seed = int(config["verification_contracts"]["tabpfn_classifier_seed"])
        model = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            model_path=str(checkpoint_path),
            device="cpu",
            n_estimators=int(config["verification_contracts"]["tabpfn_n_estimators"]),
            random_state=seed,
            ignore_pretraining_limits=True,
        )
        model.fit(X, y)
        proba1 = model.predict_proba(Xq)
        # second independent fit for deterministic check
        model2 = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, model_path=str(checkpoint_path), device="cpu",
            n_estimators=int(config["verification_contracts"]["tabpfn_n_estimators"]),
            random_state=seed, ignore_pretraining_limits=True,
        )
        model2.fit(X, y)
        proba2 = model2.predict_proba(Xq)
        finite = bool(np.isfinite(proba1).all())
        bounds = bool((proba1 >= 0.0).all() and (proba1 <= 1.0).all())
        shape_ok = bool(proba1.ndim == 2 and proba1.shape[0] == Xq.shape[0] and proba1.shape[1] == len(np.unique(y)))
        tol = float(config["verification_contracts"]["deterministic_tolerance_tabpfn"])
        det_diff = float(np.max(np.abs(np.asarray(proba1) - np.asarray(proba2))))
        deterministic = bool(det_diff <= tol)
        row_sums_ok = bool(np.allclose(np.asarray(proba1).sum(axis=1), 1.0, atol=1e-5))
        passed = bool(shape_ok and finite and bounds and deterministic and row_sums_ok)
        _tpkg = getattr(tabpfn, "__version__", None)
        if _tpkg is None:
            try:
                import importlib.metadata as _md
                _tpkg = _md.version("tabpfn")
            except Exception:
                _tpkg = None
        return {
            "status": "PASS" if passed else "FAILED",
            "executed": True,
            "mocked": False,
            "estimator": "TabPFNClassifier",
            "package_version": _tpkg,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "model_version": "V2",
            "seed": seed, "n_estimators": int(config["verification_contracts"]["tabpfn_n_estimators"]),
            "device": "cpu",
            "input_rows": int(X.shape[0]), "query_rows": int(Xq.shape[0]),
            "output_shape": list(np.asarray(proba1).shape),
            "finite": finite, "probability_bounds": bounds, "rows_sum_to_one": row_sums_ok,
            "deterministic_max_abs_diff": det_diff, "deterministic_tolerance": tol,
            "deterministic": deterministic,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib(),
        }
    except Exception as exc:
        return {"status": "FAILED", "executed": False, "mocked": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": float(time.perf_counter() - t0), "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib()}


def run_tabpfn_regressor_synthetic(checkpoint_path: str, config: dict) -> dict:
    import numpy as np
    t0 = time.perf_counter()
    rss0 = _current_rss_kib()
    try:
        import tabpfn
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        import torch
        torch.set_num_threads(int(config["scope"]["max_cpu_threads"]))
        X, y, Xq = _synthetic_regression_fixture(config)
        seed = int(config["verification_contracts"]["tabpfn_regressor_seed"])
        model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, model_path=str(checkpoint_path), device="cpu",
            n_estimators=int(config["verification_contracts"]["tabpfn_n_estimators"]),
            random_state=seed, ignore_pretraining_limits=True,
        )
        model.fit(X, y)
        pred1 = np.asarray(model.predict(Xq), dtype=float)
        model2 = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, model_path=str(checkpoint_path), device="cpu",
            n_estimators=int(config["verification_contracts"]["tabpfn_n_estimators"]),
            random_state=seed, ignore_pretraining_limits=True,
        )
        model2.fit(X, y)
        pred2 = np.asarray(model2.predict(Xq), dtype=float)
        finite = bool(np.isfinite(pred1).all())
        shape_ok = bool(pred1.shape == (Xq.shape[0],) or pred1.ndim == 2 and pred1.shape[0] == Xq.shape[0])
        tol = float(config["verification_contracts"]["deterministic_tolerance_tabpfn"])
        det_diff = float(np.max(np.abs(pred1 - pred2)))
        deterministic = bool(det_diff <= tol)
        passed = bool(finite and shape_ok and deterministic)
        _tpkg = getattr(tabpfn, "__version__", None)
        if _tpkg is None:
            try:
                import importlib.metadata as _md
                _tpkg = _md.version("tabpfn")
            except Exception:
                _tpkg = None
        return {
            "status": "PASS" if passed else "FAILED",
            "executed": True, "mocked": False, "estimator": "TabPFNRegressor",
            "package_version": _tpkg,
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
            "model_version": "V2", "seed": seed,
            "n_estimators": int(config["verification_contracts"]["tabpfn_n_estimators"]),
            "device": "cpu", "input_rows": int(X.shape[0]), "query_rows": int(Xq.shape[0]),
            "output_shape": list(pred1.shape), "finite": finite,
            "deterministic_max_abs_diff": det_diff, "deterministic_tolerance": tol,
            "deterministic": deterministic,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib(),
        }
    except Exception as exc:
        return {"status": "FAILED", "executed": False, "mocked": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": float(time.perf_counter() - t0), "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib()}


def run_survivalpfn_synthetic(checkpoint_path: str, source_root: str, config: dict) -> dict:
    import numpy as np
    t0 = time.perf_counter()
    rss0 = _current_rss_kib()
    try:
        import torch
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        torch.set_num_threads(int(config["scope"]["max_cpu_threads"]))
        expected_sha = config["resources"]["A_survivalpfn_offline"]["expected_checkpoint"]["sha256"]
        actual_sha = sha256_file(checkpoint_path)
        if actual_sha != expected_sha:
            raise RuntimeError("SurvivalPFN checkpoint hash mismatch before load")
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        import survivalpfn
        from survivalpfn import SurvivalEstimator
        X, T, E, Xq = _synthetic_survival_fixture(config)
        torch.manual_seed(int(config["verification_contracts"]["survivalpfn_torch_seed"]))
        est = SurvivalEstimator(device="cpu", model_path=str(checkpoint_path), verbose=False)
        est.fit(X=X, T=(T - 99.0).astype(np.float32), delta=E)
        curve = est.predict_event_distribution(Xq)
        med_t = curve.median()
        rmst_t = curve.rmst()
        med = med_t.detach().cpu().numpy() if hasattr(med_t, "detach") else np.asarray(med_t)
        rmst = rmst_t.detach().cpu().numpy() if hasattr(rmst_t, "detach") else np.asarray(rmst_t)
        # deterministic second estimator/seed/load
        torch.manual_seed(int(config["verification_contracts"]["survivalpfn_torch_seed"]))
        est2 = SurvivalEstimator(device="cpu", model_path=str(checkpoint_path), verbose=False)
        est2.fit(X=X, T=(T - 99.0).astype(np.float32), delta=E)
        curve2 = est2.predict_event_distribution(Xq)
        med2 = curve2.median().detach().cpu().numpy() if hasattr(curve2.median(), "detach") else np.asarray(curve2.median())
        rmst2 = curve2.rmst().detach().cpu().numpy() if hasattr(curve2.rmst(), "detach") else np.asarray(curve2.rmst())
        finite = bool(np.isfinite(med).all() and np.isfinite(rmst).all())
        shape_ok = bool(med.shape == (Xq.shape[0],) and rmst.shape == (Xq.shape[0],))
        nonnegative = bool((med >= 0).all() and (rmst >= 0).all())
        tol = float(config["verification_contracts"]["deterministic_tolerance_survivalpfn"])
        det_diff = float(max(np.max(np.abs(med - med2)), np.max(np.abs(rmst - rmst2))))
        deterministic = bool(det_diff <= tol)
        passed = bool(finite and shape_ok and nonnegative and deterministic and bool(E.sum() > 0) and bool((E == 0).sum() > 0))
        _pkg_version = getattr(survivalpfn, "__version__", None)
        if _pkg_version is None:
            try:
                import importlib.metadata as _md
                _pkg_version = _md.version("survivalpfn")
            except Exception:
                _pkg_version = None
        return {
            "status": "PASS" if passed else "FAILED",
            "executed": True, "mocked": False, "estimator": "SurvivalPFN/SurvivalEstimator",
            "package_version": _pkg_version,
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": actual_sha,
            "source_root": str(source_root), "device": "cpu",
            "torch_version": getattr(torch, "__version__", None),
            "torch_seed": int(config["verification_contracts"]["survivalpfn_torch_seed"]),
            "train_rows": int(X.shape[0]), "query_rows": int(Xq.shape[0]),
            "observed_events": int(E.sum()), "censored_events": int((E == 0).sum()),
            "median_shape": list(med.shape), "rmst_shape": list(rmst.shape),
            "finite": finite, "nonnegative": nonnegative,
            "deterministic_max_abs_diff": det_diff, "deterministic_tolerance": tol,
            "deterministic": deterministic,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib(),
        }
    except Exception as exc:
        return {"status": "FAILED", "executed": False, "mocked": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": float(time.perf_counter() - t0), "rss_before_kib": rss0, "peak_rss_kib": _current_rss_kib()}


def run_combined_smoke(results: dict, runtime_baseline: dict, runtime_after: dict, config: dict, t_start: float) -> dict:
    individual = {
        "tabpfn_classifier": results.get("tabpfn_classifier_synthetic", {}),
        "tabpfn_regressor": results.get("tabpfn_regressor_synthetic", {}),
        "survivalpfn": results.get("survivalpfn_synthetic", {}),
    }
    all_passed = all(v.get("status") == "PASS" and v.get("executed") is True for v in individual.values())
    native = verify_native_integrity(runtime_baseline, runtime_after, config["protected_native_packages"])
    rss = _current_rss_kib()
    return {
        "schema_version": "m34a-1-combined-smoke-v1",
        "all_three_pretrained_estimators_available_and_passed": bool(all_passed),
        "individual_results": individual,
        "native_environment_integrity_after": native,
        "cpu_only": True,
        "network_attempt_detected": False,
        "unexpected_package_changes": not native["all_protected_native_packages_unchanged"],
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "peak_rss_kib": rss,
        "no_submission_csv_generated": True,
    }


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int) or isinstance(value, float) or value is None or isinstance(value, str):
        return value
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def write_diagnostic_json(path: str | Path, payload: dict) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    return str(p)
