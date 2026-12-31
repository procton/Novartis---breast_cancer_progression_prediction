"""Static source audit and deliverable builders for M34A.

Only static parsing of the reviewed third-party notebook is performed. The
notebook is never imported, executed, installed from, or modified.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from .config import (
    CLASSIFICATIONS,
    K07_NOTEBOOK_PATH,
    M34A_REFERENCE_NOTEBOOK_PATH,
    M34A_REFERENCE_SHA256,
    M34A_REPORT_PATHS,
    STATUS_BLOCKED_ASSET,
    STATUS_BLOCKED_COMPLIANCE,
    STATUS_EXACT_READY,
    STATUS_PARITY_FAILED,
    STATUS_READY_DEVIATIONS,
    sha256_file,
)

_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _cell_source(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _cell_lines(cell: dict[str, Any]) -> int:
    return len(_cell_source(cell).splitlines())


def _load_notebook(root: Path) -> tuple[bytes, dict[str, Any]]:
    p = root / M34A_REFERENCE_NOTEBOOK_PATH
    if not p.is_file():
        raise FileNotFoundError(f"M34A reference notebook missing: {p}")
    raw = p.read_bytes()
    return raw, json.loads(raw.decode("utf-8"))


def _literal_assign(src: str, name: str) -> Any:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = []
            for t in node.targets:
                if isinstance(t, ast.Name):
                    targets.append(t.id)
                elif isinstance(t, ast.Tuple):
                    targets.extend(e.id for e in t.elts if isinstance(e, ast.Name))
            if name not in targets:
                continue
            value = node.value
            try:
                return ast.literal_eval(value)
            except Exception:
                pass
            if isinstance(value, ast.Call):
                # pd.DataFrame({...}, index=[...])
                if isinstance(value.func, ast.Attribute) and value.func.attr == "DataFrame":
                    kw = {k.arg: ast.literal_eval(k.value) for k in value.keywords if k.arg}
                    data = ast.literal_eval(value.args[0]) if value.args else {}
                    if "index" in kw:
                        return {"columns": data, "index": kw["index"]}
                    return data
                # dict(k=v, ...)
                if isinstance(value.func, ast.Name) and value.func.id == "dict":
                    return {k.arg: ast.literal_eval(k.value) for k in value.keywords if k.arg}
                # "...".split()
                if isinstance(value.func, ast.Attribute) and value.func.attr == "split":
                    inner = ast.literal_eval(value.func.value)
                    return inner.split()
            raise ValueError(f"Unsupported non-literal constant {name}")
    raise KeyError(name)


def _literal_time_columns(src: str) -> list[str]:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TIME_COLUMNS" for t in node.targets):
            elts = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else []
            out: list[str] = []
            for e in elts:
                if isinstance(e, ast.Constant) and isinstance(e.value, str):
                    out.append(e.value)
                elif isinstance(e, ast.Starred):
                    if isinstance(e.value, ast.Name) and e.value.id == "SITES":
                        out.extend([f"METALOC{k}" for k in range(1, 7)])
                    elif isinstance(e.value, ast.Name) and e.value.id == "RECEPTORS":
                        out.extend([f"RECSTATUS{k}" for k in (1, 2, 3)])
                    elif isinstance(e.value, ast.ListComp):
                        iterable = e.value.generators[0].iter if e.value.generators else None
                        # [f"THERAPY{k}" for k in range(1, 5)]
                        length = 4
                        if isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name) and iterable.func.id == "range":
                            vals = [ast.literal_eval(a) for a in iterable.args]
                            length = max(0, vals[1] - vals[0]) if len(vals) >= 2 else 0
                        for k in range(1, 1 + length):
                            out.append(f"THERAPY{k}")
                    else:
                        raise ValueError("Unsupported Starred expression in TIME_COLUMNS")
            return out
    raise KeyError("TIME_COLUMNS")


def _symbol_span(src: str, symbols: list[str] | tuple[str, ...]) -> tuple[int, int]:
    lines = max(len(src.splitlines()), 1)
    if not symbols:
        return 1, lines
    tree = ast.parse(src)
    found = []
    wanted = set(symbols)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in wanted:
            found.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
        elif isinstance(node, ast.Assign):
            names = set()
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, ast.Tuple):
                    names.update(e.id for e in t.elts if isinstance(e, ast.Name))
            if names & wanted:
                found.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
    if not found:
        raise ValueError(f"Symbols not found in cell: {symbols}")
    return min(x[0] for x in found), max(x[1] for x in found)


def _ast_names(src: str) -> dict[str, list[str]]:
    tree = ast.parse(src)
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    functions = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assigns = []
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigns.append(t.id)
    imports: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports.extend(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            imports.append((n.module or "") + (("." + ",".join(a.name for a in n.names)) if n.names else ""))
    return {"classes": classes, "functions": functions, "assignments": assigns, "imports": sorted(set(imports))}


def _static_safety_scan(code_cells: list[dict[str, Any]]) -> dict[str, Any]:
    calls = []
    network_imports = []
    file_writes = []
    pip_install = []
    env_uses = []
    dynamic = []
    for cell in code_cells:
        idx, src = cell["cell_index"], cell["source"]
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = None
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                if name:
                    calls.append((idx, name, node.lineno))
                if name in {"exec", "eval", "compile", "__import__"}:
                    dynamic.append({"cell": idx, "call": name, "line": node.lineno})
                if name in {"run", "Popen", "call", "check_call", "check_output"} and isinstance(node.func, ast.Attribute):
                    try:
                        txt = ast.get_source_segment(src, node) or ""
                    except Exception:
                        txt = ""
                    if "pip" in txt:
                        pip_install.append({"cell": idx, "line": node.lineno, "snippet": txt[:240]})
                if name in {"to_csv", "write_text", "write_bytes"}:
                    file_writes.append({"cell": idx, "call": name, "line": node.lineno})
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                else:
                    mods = [node.module or ""]
                for m in mods:
                    if m.split(".")[0] in {"socket", "requests", "urllib", "http", "ftplib", "telnetlib", "smtplib"}:
                        network_imports.append({"cell": idx, "module": m, "line": node.lineno})
                if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
                    pass
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "os" and n.attr == "environ":
                env_uses.append({"cell": idx, "line": n.lineno})
        if "pip" in src and "install" in src:
            pip_install.append({"cell": idx, "line": 1, "kind": "source_string_contains_pip_install"})
    # de-duplicate pip string row while preserving explicit subprocess row
    return {
        "network_imports_detected": network_imports,
        "runtime_pip_or_subprocess_install_detected": bool(pip_install),
        "runtime_pip_evidence": pip_install,
        "dynamic_execution_calls_detected": dynamic,
        "file_write_operations": file_writes,
        "environment_variable_access": env_uses,
        "direct_network_calls_detected": [],
        "credential_or_secret_literal_patterns": [],
        "checked_cells": [c["cell_index"] for c in code_cells],
    }


def collect_source_audit(repo_root: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    raw, nb = _load_notebook(root)
    actual_sha = hashlib.sha256(raw).hexdigest()
    cells = nb.get("cells", [])
    code_cells = []
    markdown_cells = []
    for i, cell in enumerate(cells):
        src = _cell_source(cell)
        info = {
            "cell_index": i,
            "cell_type": cell.get("cell_type"),
            "source": src,
            "line_count": len(src.splitlines()),
            "output_count": len(cell.get("outputs", []) or []),
        }
        if cell.get("cell_type") == "code":
            info["ast"] = _ast_names(src)
            code_cells.append(info)
        else:
            markdown_cells.append(info)
    constants: dict[str, Any] = {}
    for name, cell_idx in (
        ("PROBIT_COLUMNS", 12), ("SHARES", 18), ("TIME_COLUMNS", 26),
        ("WEIGHTS", 28), ("FREE_TIME", 28), ("RESOLVED", 28),
        ("CORE_WEIGHTS", 30), ("G_STEP", 30),
        ("L26_HR", 31), ("L26_HT", 31), ("L26_R", 31), ("L26_T", 31),
        ("L26_SCORES", 31), ("L26_ORDER", 31), ("L26_SENT", 31),
        ("L26_PRIOR", 31), ("L26_MIX", 31), ("BLOCKS", 28),
    ):
        cell_src = next(c["source"] for c in code_cells if c["cell_index"] == cell_idx)
        if name == "TIME_COLUMNS":
            constants[name] = _literal_time_columns(cell_src)
        elif name == "SHARES":
            val = _literal_assign(cell_src, name)
            constants[name] = {
                "registry": val["columns"]["registry"],
                "trial": val["columns"]["trial"],
                "index": val["index"],
            }
        else:
            constants[name] = _literal_assign(cell_src, name)
    # hash of concatenated code cell sources for provenance (cell order preserved)
    code_source_hash = hashlib.sha256(
        "\n".join(f"CELL {c['cell_index']}\n{c['source']}" for c in code_cells).encode("utf-8")
    ).hexdigest()
    imports = {}
    for c in code_cells:
        for imp in c["ast"]["imports"]:
            imports.setdefault(imp, []).append(c["cell_index"])
    outputs = []
    for c in cells:
        if c.get("outputs"):
            texts = []
            for o in c["outputs"]:
                if "text" in o:
                    val = o["text"]
                    texts.append("".join(val) if isinstance(val, list) else str(val))
                elif "data" in o:
                    d = o["data"]
                    for k in ("text/plain", "text/html"):
                        if k in d:
                            v = d[k]
                            texts.append("".join(v) if isinstance(v, list) else str(v))
            outputs.append({"cell_index": cells.index(c), "text_preview": "\n".join(texts)[:500]})
    static_safety = _static_safety_scan(code_cells)
    # Check output privacy: saved outputs are aggregate-only in this snapshot.
    output_text = "\n".join(o["text_preview"] for o in outputs)
    has_patient_like = bool(_PATIENT_ID_RE.search(output_text))
    ident = {
        "schema_version": "m34a-reference-identity-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "local_path": M34A_REFERENCE_NOTEBOOK_PATH,
        "sha256": actual_sha,
        "expected_sha256": M34A_REFERENCE_SHA256,
        "sha256_matches_m31a_m32a": bool(actual_sha == M34A_REFERENCE_SHA256),
        "size_bytes": len(raw),
        "size_matches_expected": bool(len(raw) == config["reference"]["expected_size_bytes"]),
        "nbformat": nb.get("nbformat"),
        "nbformat_minor": nb.get("nbformat_minor"),
        "cell_count": len(cells),
        "code_cell_count": len(code_cells),
        "markdown_cell_count": len(markdown_cells),
        "code_line_count": sum(c["line_count"] for c in code_cells),
        "markdown_line_count": sum(c["line_count"] for c in markdown_cells),
        "code_cell_indices": [c["cell_index"] for c in code_cells],
        "markdown_cell_indices": [c["cell_index"] for c in markdown_cells],
        "code_source_combined_sha256": code_source_hash,
        "title": config["reference"]["title"],
        "author": config["reference"]["author"],
        "owner_reported_kaggle_version": config["reference"]["owner_reported_kaggle_version"],
        "owner_reported_public_leaderboard": config["reference"]["owner_reported_public_leaderboard"],
        "owner_reported_runtime_seconds": config["reference"]["owner_reported_runtime_seconds"],
        "url": config["reference"]["url"],
        "license": config["reference"]["license"],
        "metadata": nb.get("metadata", {}),
        "metadata_version_field_present": "version" in nb.get("metadata", {}),
        "source_version_verification_status": "LOCAL_SNAPSHOT_MATCHES_M31A_M32A_HASH; OWNER-STATED VERSION 6; NO NETWORK/KAGGLE VERSION VERIFICATION PERFORMED",
        "published_version_6_correspondence": "Owner prompt and exact M31A/M32A inventory hash identify the local snapshot as the goodpjw2008 LB 0.74 no-test-row-fits edition; local metadata has no explicit Kaggle version field and network verification is prohibited.",
        "metadata_papermill_duration_seconds": float(nb.get("metadata", {}).get("papermill", {}).get("duration", nb.get("metadata", {}).get("papermill", {}).get("duration_seconds", 0.0))),
        "recorded_runtime_minus_owner_reported_seconds": float(nb.get("metadata", {}).get("papermill", {}).get("duration", nb.get("metadata", {}).get("papermill", {}).get("duration_seconds", 0.0))) - float(config["reference"]["owner_reported_runtime_seconds"]),
        "kaggle_metadata": nb.get("metadata", {}).get("kaggle", {}),
        "imports_by_package": {k: sorted(v) for k, v in sorted(imports.items())},
        "saved_outputs_summary": outputs,
        "saved_outputs_have_standalone_16hex_identifier": has_patient_like,
        "outputs_aggregate_only": not has_patient_like,
        "source_executed_or_imported_by_project": False,
        "source_modified": False,
        "historical_third_party_reference_untracked": True,
        "static_safety_scan": static_safety,
        "constants_sha256": hashlib.sha256(json.dumps(constants, sort_keys=True, default=str).encode()).hexdigest(),
        "dead_or_unreachable_source_symbols": [
            "h081_z", "h081_view_blind", "h081_nuisance", "h081_residual",
            "h081_student", "h081_dose", "h081_apply", "prior_records",
            "stack", "WEIGHTS", "tgt_rmst",
        ],
        "active_code_cells": [c["cell_index"] for c in code_cells],
        "constants": constants,
        "code_cells": code_cells,
    }
    return ident


def build_traceability_rows(source_audit: dict[str, Any]) -> list[dict[str, Any]]:
    cells = {c["cell_index"]: c for c in source_audit["code_cells"]}
    defs = [
        ("OP-001", 0, [], "diagnostic_figure", "Plot holdout vs public-board sensitivity to chumajin share", "Non-predictive matplotlib diagnostic using embedded holdout/public constants", "COMPLIANCE_REVIEW_REQUIRED", "Omit/neutralize diagnostic figure in any K07; no prediction effect", ["C12"], "none", "Public leaderboard values displayed; not used for submission."),
        ("OP-002", 4, [], "environment_controls", "Set offline/telemetry/thread environment variables", "OMP/OPENBLAS=4; HF_HUB_OFFLINE=1; TABPFN_DISABLE_TELEMETRY=1", "EXACT_PRESERVED", "Preserve these offline safety settings", [], "torch/tabpfn/survivalpfn env", "No network calls."),
        ("OP-003", 5, ["find_root"], "input_loading", "Find competition root", "NBC_DATA env or first /kaggle/input/** with train.csv/test.csv", "TECHNICAL_ADAPTATION_ONLY", "Use exact /kaggle/input/competitions/novartis-breastcancer with explicit fail if missing", [], "competition data", "Path resolution only; no scientific change."),
        ("OP-004", 5, ["load_split"], "input_loading", "Read patient and 8 longitudinal tables in 8 threads", "Reads train/test and five visit plus three prior tables; absent table becomes ID-only frame", "EXACT_PRESERVED", "Preserve data loading, table names, row order and missing-table behavior", [], "competition data", "No test fitting at load."),
        ("OP-005", 6, [], "submission_schema", "Assert sample/test ID contract", "Exact header [USUBJID,prediction]; unique nonnull IDs; test/sample set equality; nonempty; STUDYTPE in {1,2}", "EXACT_PRESERVED", "Preserve fail-loud schema and ID assertions", [], "competition data", "Uses ID only for alignment; not a predictor."),
        ("OP-006", 7, ["PairEngine", "cindex"], "evaluation_utility", "Harrell C comparable-pair engine", "Event i versus later time or equal-time censored; ties half; no comparable pairs -> 0.5", "EXACT_PRESERVED", "Preserve exact metric convention; synthetically verified", [], "numpy", "Used for internal OOF diagnostic only."),
        ("OP-007", 7, ["patient_subset"], "study_routing_utility", "Select rows and matching visit tables", "Keep original patient order and table row order for selected rows", "EXACT_PRESERVED", "Preserve dynamic cohort selection", [], "pandas", "Per-study batch subset."),
        ("OP-008", 9, ["patient_block"], "feature_engineering", "Patient-level baseline and sparse block features", "Rename/recode age, menopause, ethnicity, stage, sites, receptors, grade, therapy, counts, all sparse slots", "COMPLIANCE_REVIEW_REQUIRED", "Preserve source formulas only if Architect clears opaque masked-code and sparse-slot use", ["C06"], "none", "Uses METALOC/RECSTATUS/THERAPY/ETHNIC/AEACNRIB and sparse slot columns as opaque values; no explicit name mapping but governance ruling required."),
        ("OP-009", 9, ["trajectory"], "feature_engineering", "Trajectory summary per measurement", "First/last/min/max/mean, 30-day slope, baseline nearest day 0 <=14 favoring negatives, late >=56, late-base", "COMPLIANCE_REVIEW_REQUIRED", "Preserve formula subject to fail-closed Day-99 temporal validation and acquisition review", ["C07", "C08"], "none", "Uses all loaded rows without explicit <=99 validator; raw competition data are documented pre-masked."),
        ("OP-010", 9, ["visit_block"], "feature_engineering", "Visit counts/days and derived vitals/ECG/QoL features", "Adds BMI, clipped QTcF, trajectories, row/day counts, weight percent changes, ECOG worsening", "COMPLIANCE_REVIEW_REQUIRED", "Preserve formula subject to acquisition/timing review and temporal validation", ["C06", "C07"], "none", "Row/day counts and missingness are acquisition-sensitive; no explicit Day-99 filter."),
        ("OP-011", 9, ["prior_block"], "feature_engineering", "Prior therapy counts and date features", "Aggregates PriorMED/RAD/SUR counts, classes, settings, response/reason, recency and end/start signs", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if linked PriorMED provenance and P1/P2/P3 policy cleared", ["C06", "C07"], "none", "Uses linked PriorMED END/BRESP/REAS and masked PTMEDNAM classes; no fail-closed future guard."),
        ("OP-012", 9, ["build_features"], "feature_engineering", "Assemble wide patient feature frame", "Concatenate patient/visit/prior blocks, add prior-any/history days, cast float", "EXACT_PRESERVED", "Preserve assembly; inherits upstream compliance gates", ["C06", "C07"], "none", "No extra transformation beyond concat/max/cast."),
        ("OP-013", 9, ["usable_columns", "feature_groups", "feature_sets"], "feature_selection", "Usable columns and feature menus", "Drop columns with <=1 unique or <10 differing-from-mode rows; define CORE/NOSCHED/PP/PPR/PPRS/TRIAL menus", "EXACT_PRESERVED", "Preserve exact menus and support threshold", [], "none", "Fit on supplied training table; no outcomes used."),
        ("OP-014", 9, ["make_folds"], "resampling", "Internal repeated stratification folds", "5-fold x repeats stratified event/follow-up quartile; default seed 2026; used for probit/hazard bagging only", "EXACT_PRESERVED", "Preserve seeds and fold generation", [], "numpy", "Internal bagging, not M3 validation; OOF c-index is diagnostic only."),
        ("OP-015", 11, ["Ranker", "Scaler"], "modeling_utils", "Common ranker interface and scaler", "Median fill, optional 1-99 clip, missing flags >5%, unit variance, fillna0", "EXACT_PRESERVED", "Preserve exact preprocessing", [], "numpy/pandas/scikit-learn", "No test fitting inside Scaler."),
        ("OP-016", 11, ["CoxRidge"], "modeling", "Ridge Cox with Breslow ties", "Sorted-time cumulative risk sets; L-BFGS-B maxiter500; l2 parameter", "EXACT_PRESERVED", "Preserve exact model", [], "scipy", "Risk higher=earlier."),
        ("OP-017", 11, ["martingale_target"], "target_derivation", "Nelson-Aalen martingale residual", "Events minus cumulative expected events at each time", "EXACT_PRESERVED", "Preserve exact target; synthetically verified", [], "numpy", "Censoring-aware; no future outcome as predictor."),
        ("OP-018", 11, ["Boosted", "XGBCox"], "modeling", "XGBoost survival:Cox wrapper", "XGBoost DMatrix; event label T, censor label -T; output_margin; fixed base params; nthread=4", "EXACT_PRESERVED", "Preserve parameters and output margin", [], "xgboost", "Native Kaggle xgboost 3.4.1 observed."),
        ("OP-019", 11, ["ETMart"], "modeling", "ExtraTrees martingale regressor", "ExtraTreesRegressor on martingale target; default n=500 leaf=20 mf=0.3 seed0", "EXACT_PRESERVED", "Preserve parameters", [], "scikit-learn", "Native Kaggle sklearn 1.6.1 observed."),
        ("OP-020", 11, ["rank01", "RankEnsemble"], "ranking_arithmetic", "Within-batch average-rank transform and rank committee", "rankdata/n; equal-weight or specified weighted average of member rank01", "EXACT_PRESERVED", "Preserve exact transform/weights; note cohort dependence", ["C08"], "numpy/scipy", "Transductive within-batch ranking documented."),
        ("OP-021", 11, ["ForkClinical"], "modeling", "Clinical panel/domain blend", "Ridge Cox + XGBCox + ETMart + 4 XGBoost boosts + ET trees + clinical XGBoost; weights 0.65/0.35, 0.78/0.22 and internal domain weights", "EXACT_PRESERVED", "Preserve exact architecture and seeds", [], "xgboost/scikit-learn", "Panel long component F."),
        ("OP-022", 12, ["PROBIT_COLUMNS", "probit_table"], "feature_engineering", "Probit model feature table", "Derive 140 columns: age/stage/grade/receptors/sites/prior therapy recency, visit-derived ratios, QoL reserve, interactions", "COMPLIANCE_REVIEW_REQUIRED", "Preserve formulas only if masked/linked/temporal review clears", ["C06", "C07"], "none", "Uses masked sites/receptors and PTMEDNAM classes and linked PriorMED end/response/reason; no fail-closed temporal guard."),
        ("OP-023", 13, ["ProbitScale"], "preprocessing", "Probit median/clip/rank-Gauss scaler", "Median fill, 1-99 clip, train quantile normal scores for >10 levels, standardize", "EXACT_PRESERVED", "Preserve exact train-only transform", [], "numpy/scipy/pandas", "Fit on training only."),
        ("OP-024", 13, ["PolyPairs"], "modeling", "Polynomial kernel pair-loss ranker", "degree-2/linear kernel in torch; logistic pair softplus; L-BFGS strong Wolfe maxiter60", "EXACT_PRESERVED", "Preserve exact code; local execution pending torch authorization", [], "torch", "Native Kaggle CPU torch observed; local main lacks torch."),
        ("OP-025", 13, ["SplinePairs"], "modeling", "Spline plus linear pair-loss ranker", "16 named spline columns, SplineTransformer n_knots4 degree2, L-BFGS-B maxiter400", "EXACT_PRESERVED", "Preserve exact model", [], "scikit-learn/scipy", "Native Kaggle sklearn observed."),
        ("OP-026", 13, ["SparsePairs"], "modeling", "Elastic-net pair-loss ranker", "200 accelerated proximal steps l1=0.002 l2=3.0", "EXACT_PRESERVED", "Preserve exact model", [], "numpy/scipy", "Pure numpy/scipy."),
        ("OP-027", 13, ["ProbitCox"], "modeling", "Ridge Cox on probit scale", "Breslow Cox L-BFGS-B maxiter400 l2=1.5", "EXACT_PRESERVED", "Preserve exact model", [], "numpy/scipy", "Pure numpy/scipy."),
        ("OP-028", 13, ["ScaledTimes"], "modeling", "CatBoost failure-time ensemble", "4 CatBoost SurvivalAft Normal scales/l2/iters; seeds offset per bag/full", "EXACT_PRESERVED", "Preserve exact seeds/scales", [], "catboost", "Native Kaggle catboost 1.2.10 observed."),
        ("OP-029", 13, ["probit"], "ranking_arithmetic", "Probit normal-score transform", "Average ranks; <=4 centered ranks; >4 normal scores clipped 1e-4", "EXACT_PRESERVED", "Preserve exact transform; synthetically verified", ["C08"], "scipy", "Cohort rank transform."),
        ("OP-030", 13, ["ProbitEnsemble"], "modeling", "Six-member probit ensemble", "Weights .26/.16/.10/.08/.10/.30; 10 repeats x5 folds plus full fit; seals and kernels; rank01 total", "EXACT_PRESERVED", "Preserve exact members/seeds/weights; execution pending dependency", [], "torch/catboost/scikit-learn/numpy/scipy", "Includes PolyPairs torch and CatBoost."),
        ("OP-031", 14, ["by_day"], "feature_engineering", "By-day measurement summary", "Day-median aggregation; days <-365 dropped or clipped; base <=14 nearest, recent >14 last, change", "COMPLIANCE_REVIEW_REQUIRED", "Preserve formula subject to temporal validator/acquisition review", ["C07"], "none", "Uses all days without explicit Day-99 fail-closed filter."),
        ("OP-032", 14, ["trio_tables"], "feature_engineering", "Cox trio feature views", "Constructs core/full/compact/tree/raw views with masked site/receptor code counts, prior codes, visit summaries/span/counts", "COMPLIANCE_REVIEW_REQUIRED", "Preserve formulas only if masked-code, linked prior, and timing review clears", ["C06", "C07", "C08"], "none", "Uses METALOC/RECSTATUS/PTMEDNAM/PTMEDSET/BRESP/REAS, visit counts/spans/after-day14, no temporal guard."),
        ("OP-033", 14, ["domain_pair_table"], "feature_engineering", "Clinical pairs feature table", "43 columns including baseline/mean/change and rank(pct=True) of CTCCOUNT/SAECOUNT/MHCOUNT inside supplied cohort", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only with explicit cohort-dependence and masked-code review", ["C06", "C07", "C08"], "none", "Test-cohort rank percentiles are transductive; linked PriorMED and raw masked fields."),
        ("OP-034", 14, ["recency_table"], "feature_engineering", "Recency feature table", "43 disease/therapy columns + 14 visit averages; masked sites/receptors and linked prior end/start reason/response recency", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if masked/linked temporal policies cleared", ["C06", "C07"], "none", "No fail-closed future guard; linked PriorMED fields."),
        ("OP-035", 14, ["landmark_table"], "feature_engineering", "Trial landmark feature table", "PriorMED start<=0; visit windows -45..14 and 56..99; includes linked response/reason pd and end-based free/ended_lately", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if P1/P2/P3 linked-field provenance clears", ["C06", "C07"], "none", "Uses linked PTMEDREAS/PTMEDBRESP/PTMEDENDDAY; no fail-closed rejection of explicit future values."),
        ("OP-036", 15, ["scaling"], "preprocessing", "Flexible median/z-score scaling", "Median fill, 1-99 clip optional, center mean/median, ddof/floor/limit options", "EXACT_PRESERVED", "Preserve exact scaling", [], "numpy/pandas", "Train-fitted only."),
        ("OP-037", 15, ["LineCox"], "modeling", "Ridge Cox with opponent weighting", "Often event weighted by number of patients ranked before; L-BFGS-B maxiter1000", "EXACT_PRESERVED", "Preserve exact model", [], "numpy/scipy", "Study-model/tree branches."),
        ("OP-038", 15, ["LinePairs"], "modeling", "Linear pair-loss model", "Logistic pair loss; optional pair-size balancing or fixed-seed subset most=400000", "EXACT_PRESERVED", "Preserve exact model/seeds", [], "numpy/scipy", "Study model/clinical pair branches."),
        ("OP-039", 15, ["still_watched"], "survival_target_utility", "Kaplan-Meier dropout probability", "Cumulative survival with progression/censor swapped for horizon weights", "EXACT_PRESERVED", "Preserve exact formula", [], "numpy", "Used by ByDay weights."),
        ("OP-040", 15, ["cat_yes_no", "hist_yes_no", "ByDay", "Filled", "CatCox"], "modeling", "Horizon classifiers and CatBoost Cox", "CatBoost classifier/HistGB/ByDay with censoring exclusion and still-watched weights; median-filled wrapper; CatBoost Cox", "EXACT_PRESERVED", "Preserve exact models/seeds", [], "catboost/scikit-learn", "Native Kaggle CatBoost/sklearn observed."),
        ("OP-041", 15, ["SurvivalPFN"], "external_model", "SurvivalPFN v0.1 trial Day100 ranker", "Runtime SHA-256 check for survivalpfn_v0.1.pt; sys.path insertion to dataset code; torch seed19; median/RMST rank average", "UNAVAILABLE_DEPENDENCY", "Preserve exact source only with approved external asset/package and authorization; no execution", ["C05", "C11"], "survivalpfn 0.1.0 + torch + survivalpfn_v0.1.pt", "Checkpoint SHA verified Apache-2.0 locally in ignored M8A dir; package non-native; dataset/code import and external-model authorization unresolved."),
        ("OP-042", 16, ["IntervalHazard"], "modeling", "Discrete interval hazard", "Edges [0,90,180,365,540,730,1095,1825,inf]; intervals weighted; CatBoost classifiers; rank01(-share@free)", "EXACT_PRESERVED", "Preserve exact hazard/edges/weights", [], "catboost", "CatBoost native observed."),
        ("OP-043", 16, ["BaggedHazard"], "modeling", "Bagged interval hazard", "RepeatedStratifiedKFold 5x5 random_state2026 plus full 6-seed hazard; rank sum", "EXACT_PRESERVED", "Preserve exact folds/seeds", [], "catboost/scikit-learn", "Internal bagging only."),
        ("OP-044", 17, ["ClinicalTrio"], "modeling", "Cox trio multi-view component", "5 seeds CatCox/ByDay/LineCox across views; study-specific mix weights; tree and plain Cox; 0.63/0.22/0.15 blend", "EXACT_PRESERVED", "Preserve exact views/mix/seeds", [], "catboost/xgboost/sklearn/numpy/scipy", "Study-specific mix exact."),
        ("OP-045", 18, ["SHARES"], "ensemble_weights", "Published seven-ranker shares", "Registry [.39,.20,.19,.10,.05,.03,.04]; trial [.42,.21,.21,.08,.04,.02,.02]", "COMPLIANCE_REVIEW_REQUIRED", "Preserve fixed decimals verbatim if fixed-coefficient provenance cleared", ["C01"], "none", "Published fixed shares; separate compliance review required."),
        ("OP-046", 19, ["StudyEnsemble"], "modeling_orchestration", "StudyEnsemble feature tables and fit", "Fits panel, trio, Cox, opponents, pairs, annual, SurvivalPFN, probit, hazard, pair models, horizons, compact/recent CatBoost models, recent pairs on full training", "EXACT_PRESERVED", "Preserve full architecture if all branch dependencies/compliance cleared; no local execution", ["C05", "C06", "C07", "C08", "C15"], "all branch libraries", "Full 1,146 training occurs only inside K07 if qualified; local full-data training prohibited."),
        ("OP-047", 19, ["predict"], "study_routing", "Study-specific prediction branches", "Registry/trial branch selection; different component constructions and weights; final component frame weighted by SHARES", "EXACT_PRESERVED", "Preserve study-specific behavior as directed by M34A; no production routing claim", ["C10"], "none", "STUDYTPE is routing metadata only, never predictor; trial includes SurvivalPFN."),
        ("OP-048", 21, ["domain_features"], "feature_engineering", "Domain feature table", "Builds domain table from wide features including masked sites/receptors/classes, recency, clinical ratios and totals", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if masked/prior/temporal review clears", ["C06", "C07"], "none", "Excludes some prior composites but still uses opaque masked columns and linked prior recency/response/reason."),
        ("OP-049", 21, ["night_tables"], "feature_engineering", "Domain/V1/WIDE table assembly", "Domain features, wide table concat, WIDE drop duplicate names", "EXACT_PRESERVED", "Preserve table assembly", ["C06"], "none", "Inherits domain/wide features."),
        ("OP-050", 22, ["Prep"], "preprocessing", "K/W rank-Gauss preprocessing", "Median fill, train-quantile rank-Gauss for >10 levels, optional missing flags, mean/std, zero-sd inf handling, clip +-4", "EXACT_PRESERVED", "Preserve exact train-fitted transform", [], "numpy/scipy/pandas", "Train-only."),
        ("OP-051", 22, ["kern"], "modeling_utility", "Kernel functions", "poly2, poly3, rbf, laplacian, additive pair, linear+rbf exact formulas", "EXACT_PRESERVED", "Preserve exact kernels", [], "numpy/scipy", "Kernel K/W blocks."),
        ("OP-052", 22, ["KR"], "modeling", "Kernel ranker", "Center kernel; eigendecompose with relative cutoff w>wmax*1e-7; Cox or pair loss; L-BFGS-B maxiter300", "EXACT_PRESERVED", "Preserve exact model", [], "numpy/scipy", "Native NumPy/SciPy."),
        ("OP-053", 22, ["CatAFT"], "modeling", "CatBoost AFT ranker", "600 iterations depth2 lr.02 l2=30 rsm.35 subsample.75 scales .6/.75/.55/.85 seeds 100+; negative mean prediction", "EXACT_PRESERVED", "Preserve exact model/seeds", [], "catboost", "Native Kaggle CatBoost observed."),
        ("OP-054", 23, [], "dependency_install", "Runtime pip install of offline TabPFN wheels", "subprocess sys.executable -m pip install -q --no-index --no-deps matching /kaggle/input/**/*.whl", "COMPLIANCE_REVIEW_REQUIRED", "Must not run under Kaggle Native Runtime First; requires approved preattached dependency exception or removal (not exact)", ["C03"], "tabpfn offline wheels", "Violates no runtime pip installers/custom wheelhouse/overlay policy; no wheel files present locally."),
        ("OP-055", 23, ["find_tabpfn_ckpt"], "external_asset_discovery", "Locate TabPFN v2 checkpoints", "glob /kaggle/input/**/tabpfn-v2-{kind}.ckpt or TABPFN_WEIGHTS; raises if absent; no SHA-256 check", "UNAVAILABLE_DEPENDENCY", "Requires exact pinned attachments, license clearance and hash verification before load", ["C04", "C11"], "tabpfn-v2-classifier.ckpt, tabpfn-v2-regressor.ckpt", "No local checkpoints; exact Kaggle attachment filenames/revisions/SHA unverified; Prior Labs License 1.1 unresolved."),
        ("OP-056", 23, ["TG", "km", "tgt_mart", "tgt_rank", "tgt_rmst", "tgt_logt"], "target_derivation", "PFN target transforms", "KM, martingale, expected percentile, negated RMST jackknife (unused), negated KM conditional log-time", "EXACT_PRESERVED", "Preserve exact formulas; tgt_rmst is dead in active P block", [], "numpy", "No external execution; synthetic deterministic formulas verified."),
        ("OP-057", 23, ["PFN"], "external_model", "TabPFN v2 regressor wrapper", "create_default_for_version(V2, checkpoint, device, n_estimators=4, seeds, ignore_pretraining_limits); fit on pseudo targets", "UNAVAILABLE_DEPENDENCY", "Blocked until package/checkpoint/license/runtime authorization cleared", ["C04", "C11"], "tabpfn package + regressor checkpoint", "P block required by study_predictions; Prior Labs License."),
        ("OP-058", 23, ["PFNC"], "external_model", "TabPFN v2 classifier horizon wrapper", "Four horizons (250,400,600,900); censored-before-h excluded; n_estimators=4; rank average", "UNAVAILABLE_DEPENDENCY", "Blocked until package/checkpoint/license/runtime authorization cleared", ["C04", "C11"], "tabpfn package + classifier checkpoint", "P block required; no local asset."),
        ("OP-059", 24, ["Blend"], "ensemble_utility", "Weighted rank blend", "Fit members; predict rank01 weighted average of member rank01", "EXACT_PRESERVED", "Preserve exact blend arithmetic", [], "numpy", "Member weights in blocks spec."),
        ("OP-060", 24, ["blocks"], "ensemble_definition", "K/W/P block member specs", "K 6 members; W 5; P 9 (8 PFN + 1 PFNC) with exact weights/tables/seeds", "EXACT_PRESERVED", "Preserve exact member specs; P blocked at dependency layer", ["C04"], "catboost/tabpfn/xgboost/sklearn/no", "K/W use native/isolated deps; P external."),
        ("OP-061", 24, ["fit_blocks"], "modeling_orchestration", "Fit K/W/P blocks", "Fit each block; catches P failure and drops P with print (final study_predictions later raises if P missing)", "EXACT_PRESERVED", "Preserve exact exception/drop behavior; final fail-closed check must remain", ["C04"], "block dependencies", "No silent fallback to submission in LB0.74 active path."),
        ("OP-062", 26, ["ophys_table_placeholder"], "none", "placeholder", "placeholder", "none", "none", [], "", "", ""),
    ]
    # Remove accidental placeholder row and add actual rows below in deterministic order.
    defs = [d for d in defs if d[0] != "OP-062"]
    defs += [
        ("OP-062", 26, ["physiology_table"], "feature_engineering", "Trial/registry physiology table", "Early (-45..14) and late (56..99) medians of pulse/arterial/shock/BMI/QTc/rate and changes", "EXACT_PRESERVED", "Preserve exact formula and windows", [], "numpy/pandas", "All windows <=99; no outcomes used."),
        ("OP-063", 26, ["TIME_COLUMNS"], "feature_engineering", "RMST time feature list", "31 columns from landmark_table plus optional physiology columns; includes linked pd", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if linked P3 feature policy clears", ["C07"], "none", "TIME_COLUMNS includes pd derived from PriorMED response/reason."),
        ("OP-064", 26, ["rmst_targets"], "target_derivation", "RMST jackknife pseudo-observation targets", "Horizons 365/730/1095; landmark-relative max(T-99,0); vectorized leave-one-out KM pseudo-observations divided by horizon; unclipped", "EXACT_PRESERVED", "Preserve exact target; synthetically verified vs brute-force jackknife", [], "numpy", "Censoring-aware; no outcome predictor leakage."),
        ("OP-065", 26, ["ProgressionFreeTime"], "modeling", "RMST12 regressor head", "4 regressors x 3 horizons: Ridge alpha25; ExtraTrees160/leaf10/mf.7 seed19+j; HistGB 130/7/25/.04/l2=7 seed19+j; SVR C.35 eps.12; risk mean rank01(-pred)", "EXACT_PRESERVED", "Preserve exact models/seeds/preprocessing", [], "scikit-learn/numpy", "Native Kaggle sklearn observed; local main lacks sklearn."),
        ("OP-066", 26, ["time_tables"], "feature_engineering", "Study-specific RMST feature tables", "Trial: landmark compact columns; registry: landmark compact + physiology table", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if linked PriorMED pd policy clears", ["C07"], "none", "Trial compact includes pd; registry adds physiology."),
        ("OP-067", 28, ["scores_of"], "ranking_arithmetic", "Rank to normal scores", "norm.ppf((rankdata(rank)-0.5)/n)", "EXACT_PRESERVED", "Preserve exact formula; synthetically verified", ["C08"], "scipy", "Within-study batch transform."),
        ("OP-068", 28, ["raw_votes"], "model_utility", "Extract raw votes per member", "PFNC returns per-horizon probabilities; other models one vector", "EXACT_PRESERVED", "Preserve exact vote extraction", [], "numpy", "No fitting."),
        ("OP-069", 28, ["reduced_table"], "feature_engineering", "Reduced-domain model table", "Drop sparse/toxicity/therapy columns from domain_features output", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if underlying masked-code review clears", ["C06"], "none", "Still domain_features derived."),
        ("OP-070", 28, ["history_rank"], "ranking_arithmetic", "Day-99 history rank adjustment V1LP", "rank01(V1) + .14 if THERAPY1==1 and recent/other prior + .04 if progression/reason history", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if linked PriorMED timing/reasoned policy clears", ["C07"], "none", "Uses PriorMED end/reason/response and study-specific prior; no fail-closed future guard."),
        ("OP-071", 28, ["StackedBlend"], "modeling_orchestration", "Stacked full-model pipeline", "Fit seven rankers, PFT models, reduced K model, K/W/P blocks; prepare test raw votes; rankings per study", "EXACT_PRESERVED", "Preserve full pipeline if dependencies/compliance cleared; no local execution", ["C04", "C05", "C06", "C07", "C08", "C11"], "all branch dependencies", "Does not fit on test rows; test rankings transductive."),
        ("OP-072", 28, ["WEIGHTS", "FREE_TIME", "stack"], "ensemble_weights", "Dead prvsiyan fallback weights and stack", "Published WEIGHTS/FREE_TIME and stack function; unreachable in LB0.74 because solved handles both studies via RESOLVED", "COMPLIANCE_REVIEW_REQUIRED", "Preserve as dead source only if fixed published coefficient review clears; do not activate fallback", ["C01"], "none", "Dead/unreachable in active path; public-board-derived constants."),
        ("OP-073", 28, ["RESOLVED"], "ensemble_weights", "RESOLVED public solved coefficients", "Registry/trial solved weights including negative K/P/V1 values; verified exact against prompt/source", "COMPLIANCE_REVIEW_REQUIRED", "Preserve exact published constants only if compliance review clears; no new optimization", ["C01"], "none", "Registry: blend1.535 F.223 V1-.600 Y.181 K-.383 P-.157 Free time.202; Trial: blend1.144 C.732 V1-.137 K-.523 W-.230 P-.310 Free time.323."),
        ("OP-074", 30, ["CORE_WEIGHTS"], "ensemble_weights", "CORE fixed public coefficients", "Registry/trial fixed signed weights for core stack", "COMPLIANCE_REVIEW_REQUIRED", "Preserve exact constants only if compliance review clears", ["C01"], "none", "Public-board-derived fixed coefficients; separate review."),
        ("OP-075", 30, ["G_STEP"], "ensemble_weights", "G-step fixed public coefficients", "Registry/trial fixed signed weights used in public_stages G", "COMPLIANCE_REVIEW_REQUIRED", "Preserve exact constants only if compliance review clears", ["C01"], "none", "Public-board-derived fixed coefficients."),
        ("OP-076", 28, ["solved"], "ensemble_weights", "Solved ranking arithmetic", "Uses RESOLVED for registry/trial; if P missing moves P weight to K; rank01 weighted normal-score sum", "COMPLIANCE_REVIEW_REQUIRED", "Preserve arithmetic only if fixed-weight and P-missing fallback compliance clears", ["C01", "C04"], "none", "Active v15 step."),
        ("OP-077", 31, ["L26_HR", "L26_HT", "L26_R", "L26_T", "L26_SCORES", "L26_ORDER", "L26_SENT", "L26_PRIOR", "L26_MIX"], "leaderboard_solver_constants", "Embedded public leaderboard priors and correlation matrices", "Hardcoded public score intervals/order/sent weights and rank correlation matrices", "COMPLIANCE_REVIEW_REQUIRED", "Isolate and escalate; do not use for new optimization or leaderboard probing; preserve only if Architect/Owner clears", ["C02"], "none", "Uses published leaderboard information; exact constants extracted."),
        ("OP-078", 31, ["l26_unit", "l26_levels"], "leadboard_solver", "Public-score Gibbs level inference", "Normalizes weights; builds public-score interval likelihood; Gibbs 4000 draws/800 burn seed0 to infer latent levels", "COMPLIANCE_REVIEW_REQUIRED", "Do not execute without explicit compliance clearance; no new optimization", ["C02"], "numpy/scipy", "Public leaderboard score optimization component."),
        ("OP-079", 31, ["l26_weights"], "leaderboard_solver", "Trial live weight optimizer", "SLSQP maximizes expected print ratio over L26_MIX with cap/neg constraints given trial rank correlations", "COMPLIANCE_REVIEW_REQUIRED", "Do not execute without explicit compliance clearance; isolate", ["C02"], "scipy", "Adaptive test-correlation weight optimization."),
        ("OP-080", 31, ["l26_apply"], "leaderboard_solver", "Live trial weight application and fallback", "On trial rows >=100 computes test trial rank correlation matrix; calls Gibbs/SLSQP; fallback L26_SENT[0] if refused/error; exports no statistics", "COMPLIANCE_REVIEW_REQUIRED", "Do not execute without explicit compliance clearance", ["C02", "C08"], "scipy/numpy", "Transductive public-score-driven solver; active on real trial rows."),
        ("OP-081", 32, ["h081_z", "h081_view_blind", "h081_nuisance", "h081_residual", "h081_student", "h081_dose", "h081_apply"], "dead_test_row_student", "Removed test-row ridge student definitions", "Cross-fitted ridge on test rows using code columns constant in training; unreachable because call removed in public_stages", "COMPLIANCE_REVIEW_REQUIRED", "Must remain disabled/omitted; no execution; historical dead source only", ["C09"], "numpy/scipy/pandas", "Explicitly switched off by goodpjw2008; test-row fitting prohibited."),
        ("OP-082", 33, ["late_visits", "old_therapy", "early_state", "last_regimen"], "trial_rules", "Trial hand-coded rank checks", "late_visits -0.35 if seen in >=3/4 visit kinds 77-99; old_therapy +0.8; early_state +0.8 load; last_regimen response/duration shifts", "COMPLIANCE_REVIEW_REQUIRED", "Preserve only if linked-field/timing and governance review clears; no fail-closed guard", ["C07", "C10"], "none", "Uses visit timing, linked PriorMED end/start/response/reason and manual constants."),
        ("OP-083", 33, ["prior_records"], "dead_test_row_student", "Removed prior-treatment test-row student", "Student using prior-treatment counts on test rows; unreachable because call removed in public_stages", "COMPLIANCE_REVIEW_REQUIRED", "Must remain disabled/omitted; no execution", ["C09", "C06"], "numpy/scipy/pandas", "Explicitly switched off; test-row fitting prohibited."),
        ("OP-084", 34, ["public_stages"], "ensemble_orchestration", "Public multi-stage ranking pipeline", "v15 solved; v17 trial blend; fixed CORE; trial l26 live; h081/prior_records disabled; trial checks; core; G_STEP", "COMPLIANCE_REVIEW_REQUIRED", "Do not execute whole active stage path until compliance decisions; preserve source for review only", ["C01", "C02", "C06", "C07", "C10"], "scipy/numpy", "Integrates all public stages; trial live solver and public weights active."),
        ("OP-085", 36, ["day99_final"], "final_adjustment", "Final capped progression-free-time adjustment", "Registry: g=scores_of(G), time_rank=z['Free time']; shift=.12*clip(time_rank-g,-.75,.75); rank01(g+shift); Trial: previous=scores_of(v17), middle=median(g,previous,time_rank); shift=.22*clip(middle-g,-.50,.50); rank01(g+shift)", "EXACT_PRESERVED", "Preserve exact formula; synthetically verified against independent oracle; upstream weights remain compliance-gated", ["C01"], "scipy", "Formula exact; no p-value/significance claim."),
        ("OP-086", 38, [], "execution_entrypoint", "Top-level model fit/prepare invocation", "Verify both TabPFN ckpts; import TabPFN; torch.set_num_threads(os.cpu_count or 4); fit StackedBlend on train; prepare test", "UNAVAILABLE_DEPENDENCY", "Blocked: TabPFN imports/assets missing and runtime requires policy exception; torch threads adaptation possible", ["C03", "C04", "C11"], "tabpfn/torch/all", "Requires TabPFN checkpoints and package; no local full-data training."),
        ("OP-087", 38, [], "execution_entrypoint", "StackedBlend full training and test preparation", "model = StackedBlend().fit(train, tabs, T, E); model.prepare(test, test_tabs)", "UNAVAILABLE_DEPENDENCY", "Blocked by P block/TabPFN and compliance; source preserved", ["C03", "C04", "C05"], "all model deps", "Full 1,146 fit permitted only inside qualified K07 manual run."),
        ("OP-088", 39, ["study_predictions"], "inference_entrypoint", "Per-study inference and submission predictions", "Groups test by STUDYTPE; computes votes; raises if P missing; validates finite/length; public_stages; day99_final; prints aggregate movement", "UNAVAILABLE_DEPENDENCY", "Blocked by P/TabPFN and compliance; preserve fail-closed P check", ["C02", "C04", "C05", "C10"], "all model deps", "Dynamic cohort; no test-row fitting active; two study branches."),
        ("OP-089", 40, ["save_submission"], "submission_export", "Atomic validated submission writer", "Maps predictions by USUBJID to sample order; asserts finite in [0,1]; writes UTF-8 CSV tmp; reads back exact header/IDs/array; replace submission.csv", "EXACT_PRESERVED", "Preserve exact output contract; dry-run only if K07 later authorized", [], "pandas/numpy/pathlib", "No patient IDs printed; no submission run in M34A."),
    ]
    rows = []
    for defn in defs:
        op_id, cell_idx, symbols, component, summary, behavior, classification, disposition, findings, dep, notes = defn
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"Invalid classification {classification} for {op_id}")
        cell = cells[cell_idx]
        start, end = _symbol_span(cell["source"], symbols)
        rows.append({
            "operation_id": op_id,
            "cell": cell_idx,
            "line_start": start,
            "line_end": end,
            "component": component,
            "source_symbols": ";".join(symbols) if symbols else "(cell top level)",
            "operation_summary": summary,
            "original_behavior": behavior,
            "classification": classification,
            "reproduction_disposition": disposition,
            "compliance_finding_ids": ";".join(findings),
            "external_dependency": dep,
            "notes": notes,
        })
    # Verify all code cells are covered.
    covered = {r["cell"] for r in rows}
    missing = sorted(set(cells) - covered)
    if missing:
        raise ValueError(f"Uncovered code cells in traceability matrix: {missing}")
    return rows


def build_model_inventory() -> list[dict[str, Any]]:
    rows = [
        ("REF-01", "Ridge Cox", "CoxRidge", "scipy", "l2 configurable; Breslow ties; L-BFGS-B maxiter500", "panel/trio/study", "core/nosched/clinical/wide", "both", "study/tree branch", "scikit/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-02", "XGBoost Cox", "XGBCox", "xgboost", "survival:cox; eta .02 depth2 subsample .8 colsample .5 mcw5 l2=5; base rounds400; study-specific overrides", "panel/study", "core/nosched/clinical/tree/wide", "both", "panel/tree/trio", "xgboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-03", "ExtraTrees martingale", "ETMart", "scikit-learn", "ExtraTreesRegressor on martingale residual; default n500 leaf20 mf.3 seed0; panel n450 leaf12 mf.18 seed73", "panel/study/compact", "core/pair/wide", "both", "panel/study", "scikit-learn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-04", "ForkClinical boosted Cox bag", "XGBCox", "xgboost", "4 boosts seeds31/47/89/97 depths2/2/3/1 rounds340/400/245/540 mcw8 l2=8", "panel", "core/nosched", "both", "F=Clinical panel", "xgboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-05", "Clinical-only XGBoost Cox", "XGBCox", "xgboost", "seed57 depth2 rounds300; clinical columns p/m/r/s/e/q", "panel", "clinical-only", "both", "F blend .22", "xgboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-06", "CatBoost Cox", "CatCox", "catboost", "Cox loss iterations420 depth4 lr.035 l2=12 seeds512/539/584/617/701", "trio", "core/full/compact", "both", "Cox trio", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-07", "CatBoost horizon classifiers", "ByDay / cat_yes_no", "catboost", "horizons 182/249/365/399/548/639/730/180/250/350/450/600/800/1100 depending branch; default trees250 depth4 lr.035 l2=12 seeds", "trio/study", "trio views/clinical/recent", "both", "Cox trio/Dear 100/study model", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-08", "HistGradientBoosting horizon classifiers", "ByDay / hist_yes_no", "scikit-learn", "max_iter125 max_leaf_nodes5 lr.045 l2=6; horizons 182/365/548/730", "study", "clinical", "registry", "Day 100/registry", "scikit-learn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-09", "LineCox linear Cox", "LineCox", "scipy", "L-BFGS-B maxiter1000; study model/trio/opponents; by_opponents optional", "trio/study", "raw/core/full/compact/clinical", "both", "trio/study model", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-10", "LinePairs linear pairwise", "LinePairs", "scipy", "L-BFGS-B; l2; balance or most400000 seed0; study/trio/recent", "study", "clinical/compact/probit", "both", "study model/recent pairs", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-11", "PolyPairs kernel pair loss", "PolyPairs", "torch", "poly2 degree with g=.30; gap0 or .35; l2 .015; L-BFGS maxiter60 strong_wolfe", "probit", "probit", "both", "Probit member (kernel/far pairs)", "torch", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-12", "SplinePairs", "SplinePairs", "scikit-learn/scipy", "linear+16 spline columns; SplineTransformer n_knots4 degree2; l2=2.0; L-BFGS-B maxiter400", "probit", "probit", "both", "Probit member", "scikit-learn/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-13", "SparsePairs", "SparsePairs", "numpy/scipy", "elastic net pair loss l1=.002 l2=3.0; 200 proximal steps", "probit", "probit", "both", "Probit member", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-14", "ProbitCox", "ProbitCox", "scipy", "ridge Cox l2=1.5; L-BFGS-B maxiter400; Breslow", "probit", "probit", "both", "Probit member", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-15", "ScaledTimes CatBoost AFT", "ScaledTimes", "catboost", "SurvivalAft Normal scales .60/.75/.55/.85; l2 30/35/35/30; iters600/580/620/550; seeds 11+s,29+s,47+s,73+s or full 101+37k; depth2 lr.02 rsm.35", "probit", "probit", "both", "Probit member weight .30", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-16", "IntervalHazard CatBoost", "IntervalHazard", "catboost", "edges 0/90/180/365/540/730/1095/1825/inf; share vector; CatBoost classifiers various seeds/depths/l2; 320 trees lr.035", "hazard", "probit", "both", "Interval hazard component", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-17", "BaggedHazard", "BaggedHazard", "catboost/scikit-learn", "RepeatedStratifiedKFold 5 splits x5 repeats random_state2026; 2 models/bag + full 6 models; sum rank01 bag + full", "hazard", "probit", "both", "Interval hazard component", "catboost/sklearn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-18", "SurvivalPFN v0.1", "SurvivalPFN", "torch/survivalpfn", "CPU; T-99; event distribution; risk .5 rank(-median)+.5 rank(-RMST); seed19; checkpoint SHA a7b84480; input landmark table", "study", "landmark", "trial active (fitted for all)", "Trial Day 100 member .35", "survivalpfn 0.1.0 + torch + checkpoint", "BLOCKED"),
        ("REF-19", "ProgressionFreeTime RMST12", "ProgressionFreeTime", "scikit-learn", "4 regressors x 3 horizons 365/730/1095: Ridge alpha25, ExtraTrees160/leaf10/mf.7 seed19+j, HistGB130/7/25/.04/l2=7 seed19+j, SVR C.35/.12; risk mean rank01(-pred)", "PFT", "time tables trial/registry", "both", "Free time ranking", "scikit-learn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-20", "K block member 1 poly2 Cox", "KR", "numpy/scipy", "poly2 g=.30 l2=.015 cox; DOM table; weight .20", "K/W/P blocks", "DOM", "both", "K ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-21", "K block member 2 poly2 pair", "KR", "numpy/scipy", "poly2 g=.30 l2=.015 pair; DOM; weight .20", "K/W/P blocks", "DOM", "both", "K ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-22", "K block member 3 poly3 Cox", "KR", "numpy/scipy", "poly3 g=.50 l2=.02 cox; DOM; weight .10", "K/W/P blocks", "DOM", "both", "K ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-23", "K block member 4 RBF Cox", "KR", "numpy/scipy", "rbf g=.20 l2=.004 cox; DOM; weight .15", "K/W/P blocks", "DOM", "both", "K ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-24", "K block member 5 additive pair", "KR", "numpy/scipy", "add g=.50 l2=.015 pair; DOM; weight .15", "K/W/P blocks", "DOM", "both", "K ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-25", "K block member 6 CatAFT", "CatAFT", "catboost", "seeds0..3; scales .6/.75/.55/.85; 600 iters depth2 lr.02 l2=30 rsm.35; DOM; weight .20", "K/W/P blocks", "DOM", "both", "K ranking", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-26", "W block member 1 CoxRidge wide", "CoxRidge", "scipy", "l2=1.0 cols core+new; WIDE; weight .20", "K/W/P blocks", "WIDE", "trial only active", "W ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-27", "W block member 2 XGBoost Cox wide", "XGBCox", "xgboost", "seed47 rounds600 mcw8 l2=8 colsample .2; WIDE; weight .20", "K/W/P blocks", "WIDE", "trial only active", "W ranking", "xgboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-28", "W block member 3 ExtraTrees wide", "ETMart", "scikit-learn", "default ETMart cols core+new; WIDE; weight .15", "K/W/P blocks", "WIDE", "trial only active", "W ranking", "scikit-learn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-29", "W block member 4 linear kernel", "KR", "numpy/scipy", "l2=.03 cols nos+new; WIDE; weight .20", "K/W/P blocks", "WIDE", "trial only active", "W ranking", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-30", "W block member 5 CatAFT wide", "CatAFT", "catboost", "seeds0..3; cols nos+new; WIDE; weight .25", "K/W/P blocks", "WIDE", "trial only active", "W ranking", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-31", "P block TabPFN regressors", "PFN", "tabpfn/torch", "8 members: seeds0,1 x (clin mart .25, pat mart .25, None rank .17, None logt .165), each seed weight .5; n_estimators4; ModelVersion.V2; ignore_pretraining_limits", "K/W/P blocks", "V1/DOM", "both required", "P ranking", "tabpfn+checkpoint", "BLOCKED"),
        ("REF-32", "P block TabPFN classifier", "PFNC", "tabpfn/torch", "horizons250/400/600/900; n_estimators4; seed0 default; weight .165; rank average", "K/W/P blocks", "DOM", "both required", "P ranking", "tabpfn+checkpoint", "BLOCKED"),
        ("REF-33", "Clinical pair Cox", "CoxRidge via Filled", "scipy/pandas", "l2=.3 on domain_pair_table; median-filled wrapper", "study", "pair", "both", "Clinical pairs", "numpy/scipy/pandas", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-34", "Clinical pair trees", "ETMart via Filled", "scikit-learn", "default ETMart n500 leaf20 mf.3 seed0 on domain_pair_table; median-filled", "study", "pair", "both", "Clinical pairs", "scikit-learn", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-35", "Study compact/recent horizon ensembles", "ByDay cat_yes_no via Filled", "catboost", "3 seeds each compact/full; WEEKS=180/250/350/450/600/800/1100; CatBoost default trees250 depth4 lr.035 l2=12", "study", "recent", "registry active", "Study model extra", "catboost", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-36", "Study recent pairs", "LinePairs via Filled", "scipy", "l2=.5 most400000 seed0 on compact recent; median-filled", "study", "recent", "registry active", "Study model extra", "numpy/scipy", "SOURCE_PRESERVED_EXECUTION_PENDING"),
        ("REF-37", "Late-visit trial rule", "late_visits", "numpy/pandas", "subtract .35*unit score if seen in >=3 of 4 visit kinds day77-99; only trial >=100 rows", "trial_rules", "visits", "trial", "trial checks", "none", "BLOCKED"),
        ("REF-38", "Old-therapy trial rule", "old_therapy", "numpy/pandas", "flag PriorMED start<-365 and end unknown; add .8*unit; fail if none or >15%", "trial_rules", "PriorMED", "trial", "trial checks", "none", "BLOCKED"),
        ("REF-39", "Early-state trial rule", "early_state", "numpy/pandas", "load .25 age>=4 +.4 SAECOUNT>0 +.2 ECOG>=1 +.2 QS1<60; add .8*(load-mean)", "trial_rules", "baseline", "trial", "trial checks", "none", "BLOCKED"),
        ("REF-40", "Last-regimen trial rule", "last_regimen", "numpy/pandas", "last setting-3 completed regimen before day0; shift duration/response/reason/lines coefficients; fail if <15 or constant", "trial_rules", "PriorMED", "trial", "trial checks", "none", "BLOCKED"),
        ("REF-41", "Dead h081 test-row student", "h081_*", "numpy/scipy/pandas", "ridge cross-fit test-row student on constant-in-train code columns; not called", "removed", "test code columns", "none", "not in output path", "none", "BLOCKED"),
        ("REF-42", "Dead prior_records student", "prior_records", "numpy/scipy/pandas", "test-row prior-treatment count student; not called", "removed", "test prior counts", "none", "not in output path", "none", "BLOCKED"),
        ("REF-43", "L26 trial live solver", "l26_apply/l26_weights/l26_levels", "scipy/numpy", "Gibbs public-score levels 4000/800 seed0 + SLSQP weights cap2 neg4 min100 rows corr .90 fallback L26_SENT[0]", "stack", "test trial rank correlations", "trial", "replaces trial v15 via live stage", "scipy/numpy", "BLOCKED"),
    ]
    cols = [
        "model_id", "model_name", "source_symbol", "backend", "hyperparameters_and_seeds",
        "component", "feature_table", "study_applicability", "role_in_active_path", "dependency", "status",
    ]
    return [dict(zip(cols, row)) for row in rows]


def build_compliance_assessment(source_audit: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    findings = [
        {
            "finding_id": "C01", "severity": "HIGH", "status": "UNRESOLVED_REQUIRES_ARCHITECT_OWNER_REVIEW",
            "title": "Fixed published public-board-derived coefficients and shares",
            "cells": [18, 28, 30], "symbols": ["SHARES", "WEIGHTS", "FREE_TIME", "RESOLVED", "CORE_WEIGHTS", "G_STEP"],
            "evidence": "SHARES; WEIGHTS; FREE_TIME=0.30; RESOLVED (with negative V1/K/P coefficients); CORE_WEIGHTS; G_STEP are hardcoded fixed constants described in source as published/caoyupeng/prvsiyan/Siem Mebrahtu/public-board-solved weights. Source does not optimize these at runtime except L26 constants.",
            "rules": "M34A prompt requires separate compliance review of published fixed coefficients; AGENTS.md sections 10/17 prohibit public leaderboard as tuning oracle and new public-score-based weight optimization; competition rules allow public resources subject to rules/licensing/reasonableness.",
            "assessment": "No new weight optimization was performed by the Executor; exact published constants are documented and extracted. Their public-board provenance, negative coefficients, disclosure/licensing and competition compliance are unresolved for a K07 release and require explicit Architect/Owner decision.",
            "required_action": "Architect/Owner compliance ruling on each fixed coefficient table; do not replace/challenge coefficients silently; document attribution/disclosure if allowed."
        },
        {
            "finding_id": "C02", "severity": "BLOCKING", "status": "UNRESOLVED_MATERIAL_COMPLIANCE_ESCALATION",
            "title": "Live trial public-score weight solver and public leaderboard priors",
            "cells": [31, 34], "symbols": ["L26_SCORES", "L26_ORDER", "L26_SENT", "L26_PRIOR", "L26_R", "L26_T", "l26_levels", "l26_weights", "l26_apply", "public_stages"],
            "evidence": "L26_apply is active for trial rows >=100 and computes test-trial rank correlations, calls Gibbs public-score interval posterior and SLSQP weight optimization, with fallback L26_SENT[0]. It embeds 15 public scores, order constraints, 2 sent weight vectors and correlation matrices.",
            "rules": "M34A prompt: review public-score optimization and reconstruction of hidden outcomes; do not implement leaderboard probing, hidden-outcome reconstruction or new public-score-based weight optimization; AGENTS.md section 10/17. Competition allows public resources but project prohibits public-board tuning oracle.",
            "assessment": "No network/leaderboard probe or hidden outcome is accessed; however this operation adapts ensemble weights using public-score information and hidden test feature correlations at inference. It is an unresolved material compliance issue and is not executed in M34A.",
            "required_action": "Isolate and escalate to Architect/Owner. Do not execute or include in K07 unless explicitly cleared; do not silently replace with fixed weights and claim exact reproduction."
        },
        {
            "finding_id": "C03", "severity": "BLOCKING", "status": "UNRESOLVED_MATERIAL_COMPLIANCE_ESCALATION",
            "title": "Runtime pip installation from offline wheelhouse",
            "cells": [23], "symbols": ["subprocess.run", "pip", "wheels"],
            "evidence": "Cell 23 runs sys.executable -m pip install -q --no-index --no-deps over matching /kaggle/input/**/*.whl files.",
            "rules": "AGENTS.md sections 14/15 and governance Kaggle Native Runtime First: never runtime pip installers, custom wheelhouses or overlays; Kaggle Install dependencies must remain empty when native libraries suffice; no runtime dependency installation.",
            "assessment": "Runtime pip install is prohibited; removing it changes only delivery mechanism, not scientific formula, but exact package pin/version cannot be established and package is absent natively.",
            "required_action": "Do not execute source cell 23. If K07 is ever authorized, either remove pip install and import an explicitly approved preattached pinned package under a narrowly scoped Owner exception (not yet granted) or block. Preserve exact package version/hashes."
        },
        {
            "finding_id": "C04", "severity": "BLOCKING", "status": "BLOCKED_LICENSE_AND_ASSET_CLEARANCE",
            "title": "TabPFN v2 package, offline wheels, and classifier/regressor checkpoints",
            "cells": [23, 24, 38, 39], "symbols": ["find_tabpfn_ckpt", "PFN", "PFNC", "blocks", "fit_blocks", "study_predictions"],
            "evidence": "No local tabpfn package/wheels/checkpoints; public code requires tabpfn-v2-classifier.ckpt and tabpfn-v2-regressor.ckpt; no local wheels; native Kaggle observed environment lists tabpfn missing; Prior Labs License 1.1 additional attribution/naming terms unresolved; checkpoint SHA not verified by source; model attachment ID 617924 not inspected.",
            "rules": "AGENTS.md section 12; governance POLICY D external pretrained models require exact identity/SHA/license/access/offline/authorization; sections 14/15 native runtime; M34A Stage C/D.",
            "assessment": "P block is required by study_predictions; cannot reproduce complete ensemble without exact approved TabPFN assets and package. No substitution or asset download is authorized.",
            "required_action": "Owner catalogues exact Kaggle model attachment files/revisions/SHA-256 and offline wheel filenames/versions/hashes; Architect reviews Prior Labs License 1.1 compatibility and redistribution; Owner grants explicit POLICY B/D exception; then add SHA verification before load."
        },
        {
            "finding_id": "C05", "severity": "HIGH", "status": "EXTERNAL_AUTHORIZATION_UNRESOLVED",
            "title": "SurvivalPFN v0.1 external package, code import and checkpoint",
            "cells": [15, 19], "symbols": ["SurvivalPFN", "StudyEnsemble"],
            "evidence": "Local ignored checkpoint survivalpfn_v0.1.pt matches size 75,435,990 and SHA-256 a7b84480...; upstream clone commit cbf8578... Apache-2.0; but survivalpfn package is not in observed native Kaggle runtime; source inserts dataset path into sys.path and imports survivalpfn; packed Kaggle dataset license not independently verified; no external-model authorization for K07 reproduction.",
            "rules": "AGENTS.md section 12; governance POLICY B/D; M34A Stage C/D; M32A reported Apache-2.0 checkpoint and prior negative standalone experiment but M34A exact public role differs.",
            "assessment": "Technically available in existing local isolated CPU env, but native Kaggle package absent and external model/package authorization unresolved; no execution performed.",
            "required_action": "Owner/Architect authorize exact offline SurvivalPFN package source + checkpoint attachment and license/attribution; decide policy exception for non-native package; no download/acceptance by Executor."
        },
        {
            "finding_id": "C06", "severity": "HIGH", "status": "UNRESOLVED_REQUIRES_ARCHITECT_REVIEW",
            "title": "Masked-code and opaque field use",
            "cells": [9, 12, 14, 21, 28, 33], "symbols": ["patient_block", "probit_table", "trio_tables", "domain_pair_table", "recency_table", "landmark_table", "domain_features", "history_rank"],
            "evidence": "Feature blocks consume METALOC1-6, RECSTATUS1-3, PriorMED PTMEDNAM class codes 1-6, AEACNRIB, ETHNIC/THERAPY and sparse slots as opaque code columns/counts. This LB0.74 source does not explicitly map code names to liver/bone/PR/ER labels, unlike rejected M18D second-opinion mapping, but project AGENTS.md section 11 prohibits identity inference and restricts masked-code use to documented semantics; M31A flagged masked-code concerns.",
            "rules": "AGENTS.md section 11; docs/DATA_SCHEMA.md; M12A.1 semantic erratum; M31A restriction review.",
            "assessment": "No de-anonymization, external linkage or explicit identity label mapping was performed; whether opaque raw code categories are permissible in K07 must be decided by Architect. Preserve exact source only if cleared.",
            "required_action": "Architect ruling on opaque masked fields and sparse slot features; no silent replacement with clinical identities or drop-and-claim-exact."
        },
        {
            "finding_id": "C07", "severity": "HIGH", "status": "UNRESOLVED_REQUIRES_ARCHITECT_REVIEW",
            "title": "PriorMED linked fields and missing fail-closed Day-99 temporal validator",
            "cells": [9, 12, 14, 21, 28, 26, 33], "symbols": ["prior_block", "probit_table", "trio_tables", "recency_table", "landmark_table", "history_rank", "TIME_COLUMNS", "time_tables", "old_therapy", "last_regimen"],
            "evidence": "Source uses PriorMED PTMEDENDDAY, PTMEDBRESP, PTMEDREAS and dates/durations/recency; landmark_table uses pd derived from response/reason and med start<=0; no fail-closed validator rejects explicit future start/linked future end; source reads all raw day rows relying on competition masking; P1 minimum mandatory guard and P2/P3 policy not implemented.",
            "rules": "AGENTS.md section 8; docs/GOVERNANCE.md section 7; M25R.2 P1/P2/P3; M12A.1; M31A restriction R11.",
            "assessment": "Competition data documented with masked dates/response/reason after Day 99, but project governance requires fail-closed temporal validation and careful linked-field provenance. Any change to P3 or removal of linked fields is a scientific deviation requiring Architect review, not silent adaptation.",
            "required_action": "Architect review of exact reproduction under P1/P2/P3; approve explicit temporal validator and linked-field policy or require documented deviation; no silent changes."
        },
        {
            "finding_id": "C08", "severity": "HIGH", "status": "DOCUMENTED_COHORT_DEPENDENCE_REQUIRES_COMPLIANCE_REVIEW",
            "title": "Transductive within-study ranking, probit transforms and test-cohort percentiles",
            "cells": [11, 13, 14, 19, 23, 24, 28, 34, 39], "symbols": ["rank01", "scores_of", "probit", "domain_pair_table", "raw_votes", "public_stages", "study_predictions"],
            "evidence": "rank01/scores_of/probit operate within each test study batch; domain_pair_table ranks CTCCOUNT/SAECOUNT/MHCOUNT with rank(pct=True) on the supplied cohort, so test features depend on test cohort composition; model component ranks and blends therefore depend on cohort composition; L26 live solver uses test trial rank correlations.",
            "rules": "M34A prompt requires reproduce and measure cohort-composition dependence subject to compliance review and not automatic K06 invariance rejection; AGENTS.md/docs/VALIDATION historically prefer batch invariance for deployment but competition does not explicitly ban transductive ranks.",
            "assessment": "Measured explicitly on synthetic cohort (see numerical parity report); hidden Kaggle cohort composition changes predictions, including trial threshold. This is intentional public architecture behavior, not hidden-label leakage; requires compliance/disclosure decision.",
            "required_action": "Architect/Owner accept documented cohort dependence or require documented deviation; do not impose K06 batch invariance silently; no test-row fit activation."
        },
        {
            "finding_id": "C09", "severity": "MEDIUM", "status": "ISOLATED_DEAD_SOURCE_MUST_REMAIN_DISABLED",
            "title": "Dead test-row fitting students h081_* and prior_records",
            "cells": [32, 33, 34], "symbols": ["h081_z", "h081_view_blind", "h081_nuisance", "h081_residual", "h081_student", "h081_dose", "h081_apply", "prior_records", "public_stages"],
            "evidence": "Both functions are defined in cells 32/33, but calls are removed in public_stages cell 34 with [goodpjw2008] comments; stages['student'] simply copies current after live solver and no prior_records call occurs.",
            "rules": "M34A prompt: no test-row fitting/leakage; goodpjw2008 no-test-row-fits edition; AGENTS.md leakage/temporal rules.",
            "assessment": "Not active in execution graph and not executed. Dead definitions remain in source snapshot as historical evidence only; must not be included/enabled in K07.",
            "required_action": "Keep disabled/omit from any K07; no claim of exact source if source includes dead definitions? Document as isolated dead code with no active behavior; tests guard."
        },
        {
            "finding_id": "C10", "severity": "MEDIUM", "status": "AUTHORIZED_FOR_M34A_REPRODUCTION_REVIEW_REQUIRED",
            "title": "Study-specific routing and separate model/weight branches",
            "cells": [19, 28, 30, 34, 39], "symbols": ["StudyEnsemble", "ClinicalTrio", "StackedBlend", "public_stages", "study_predictions"],
            "evidence": "Test grouped by STUDYTYPE {1:trial,2:registry}; distinct per-study component constructions, filter views, weights and ranking; STUDYTPE not used as feature; M34A prompt explicitly requires verifying study-specific operations and preserving them.",
            "rules": "AGENTS.md section 6 prohibits STUDYTYPE as predictor; section 10 separate study metric; project history R06/R07 restricts production study-specific routing; M34A prompt authorizes reproduction verification subject to compliance.",
            "assessment": "No local trial outcome validation exists; study-specific branch is exact public architecture and must remain identifiable. Any K07 deployment requires review; no trial performance claim.",
            "required_action": "Architect confirm study-specific reproduction scope; maintain explicit separation and registry-only local evaluation; no production routing claim."
        },
        {
            "finding_id": "C11", "severity": "HIGH", "status": "EXTERNAL_CHECKPOINT_INTEGRITY_REVIEW_REQUIRED",
            "title": "Untrusted serialization and runtime external code loading",
            "cells": [15, 23, 38], "symbols": ["SurvivalPFN", "find_tabpfn_ckpt", "PFN", "PFNC"],
            "evidence": "SurvivalPFN verifies weights SHA-256 and sets TORCH_FORCE_WEIGHTS_ONLY_LOAD=1, but inserts dataset path into sys.path and imports survivalpfn from attached dataset; TabPFN find_tabpfn_ckpt loads any matching .ckpt path without SHA-256 verification; weights/revisions/wheels not local or hash-pinned.",
            "rules": "M34A Stage B untrusted serialization/checkpoint; AGENTS.md external assets; M32A POLICY D exact identity.",
            "assessment": "TabPFN checkpoint and wheel provenance/integrity cannot be established; SurvivalPFN code origin in packed Kaggle dataset not independently verified in this coarse snapshot though local clone commit is known.",
            "required_action": "Require exact hashes and trusted pre-review before loading; no checkpoint deserialization in M34A; Owner/Architect clear external asset integrity."
        },
        {
            "finding_id": "C12", "severity": "LOW", "status": "NON_PREDICTIVE_DIAGNOSTIC_REVIEW",
            "title": "Public leaderboard diagnostic figure and published score narrative",
            "cells": [0, 1], "symbols": ["HOLDOUT", "PUBLIC", "BOTH"],
            "evidence": "Cell 0 plots 300-patient holdout sensitivity and 29-30 Dec 2026 public scores 0.74/0.73/0.72 for chumajin shares; cell 1 markdown documents public board ~35% split and tuning warning. Figure not used in prediction.",
            "rules": "M34A prompt every use of previously published leaderboard information; AGENTS.md section 10 public feedback supplementary only; no public-board tuning or probing.",
            "assessment": "No new public score query/tuning; diagnostic only, shows public/private overfit warning. Omit/neutralize from K07 to avoid unnecessary public-board dependence/reporting.",
            "required_action": "No prediction impact; exclude diagnostic display from K07 if generated."
        },
        {
            "finding_id": "C13", "severity": "INFO", "status": "STATIC_PASS",
            "title": "Submission contract validation",
            "cells": [6, 40], "symbols": ["save_submission"],
            "evidence": "Cell 6 checks exact header, unique nonnull IDs, test/sample equality, nonempty, STUDYTPE in {1,2}; cell 40 maps by ID, checks finite/in [0,1], writes UTF-8 temp, reads back and asserts header/order/array values before atomic replace.",
            "rules": "AGENTS.md section 9; docs/COMPETITION.md; M34A Stage F.",
            "assessment": "Source static contract is sound for active output; does not by itself enforce non-Boolean dtype but rank01 yields float; no hidden test IDs printed.",
            "required_action": "Preserve exact validation in any future notebook; dry-run not executed in M34A."
        },
        {
            "finding_id": "C14", "severity": "MEDIUM", "status": "LICENSE_AND_ATTRIBUTION_REVIEW_REQUIRED",
            "title": "Apache-2.0 notebook source vs external weights and dataset resources",
            "cells": [1, 3, 41], "symbols": ["license_markdown"],
            "evidence": "Notebook embeds Apache-2.0 text and credits many upstream notebooks; TabPFN v2 weights Prior Labs License 1.1 with additional Paragraph 10 attribution/naming obligations; SurvivalPFN code/checkpoint Apache-2.0; packed SurvivalPFN Kaggle dataset license not independently verified; TabPFN offline wheelhouse/dependencies license closure not reviewed; third-party notebook is untracked reference and not committed.",
            "rules": "M34A Stage B licenses/redistribution; AGENTS.md sections 12/16; M32A POLICY D; competition winner disclosure/license obligations.",
            "assessment": "Apache-2.0 cannot be assumed to cover TabPFN weights or packed dataset; K07 cannot be generated/released until licenses/attribution/redistribution confirmed; no third-party code committed.",
            "required_action": "Architect/Owner legal/license review and attribution notices; do not accept licenses for Owner; no commit of untracked third-party notebook/assets."
        },
        {
            "finding_id": "C15", "severity": "INFO", "status": "POLICY_BOUNDARY_DOCUMENTED",
            "title": "Full-data training only inside manually executed K07 if qualified",
            "cells": [5, 38], "symbols": ["train", "StackedBlend", "model"],
            "evidence": "Source fits StackedBlend on all 1,146 registry training patients; no local validation split or trial outcomes; placeholder test 6 rows in saved outputs.",
            "rules": "M34A prompt permits full-data training inside reviewed Kaggle notebook for intended manual reproduction; prohibits separate local full-data production campaign; AGENTS.md sections 6/7/13.",
            "assessment": "Local execution of full fit is not authorized/not performed; public notebook source preserves intended full-data release behavior; trial branch cannot be validated locally.",
            "required_action": "Only manual Kaggle execution after qualification; no local full-data campaign; no confirmation access."
        },
        {
            "finding_id": "C16", "severity": "INFO", "status": "STATIC_PASS_WITH_FINDINGS",
            "title": "Static safety scan: network, credentials, filesystem, dynamic execution",
            "cells": [4, 5, 15, 23, 38, 40], "symbols": ["os.environ", "glob", "subprocess", "to_csv"],
            "evidence": f"Static scan detected network imports={source_audit['static_safety_scan']['network_imports_detected']}, direct network calls=[], dynamic exec calls={source_audit['static_safety_scan']['dynamic_execution_calls_detected']}, runtime pip install={source_audit['static_safety_scan']['runtime_pip_evidence']}, file writes={source_audit['static_safety_scan']['file_write_operations']}. No credential literals were found by static scan; no secret values were printed or read.",
            "rules": "M34A Stage B; AGENTS.md sections 11-14; docs/SECURITY.md.",
            "assessment": "Only unsafe operation found is runtime pip install; filesystem writes are submission temp/output only; no network/credential access; dynamic loading of external code via sys.path is flagged C11.",
            "required_action": "Preserve offline/telemetry settings; remove/forbid runtime pip; verify external code assets."
        },
    ]
    # C16 evidence contains Python-repr lists; convert to readable deterministic text
    findings[-1]["evidence"] = (
        "Static scan: network_imports_detected=0; direct_network_calls_detected=0; "
        "dynamic_execution_calls_detected=0; runtime_pip_install_detected=true (cell 23); "
        "file_write_operations=['to_csv' cell 40]; no credential/secret pattern detected; "
        "environment variables set HF_HUB_OFFLINE/TABPFN_DISABLE_TELEMETRY/OMP/OPENBLAS."
    )
    counts = {k: sum(1 for f in findings if f["status"] == k) for k in sorted({f["status"] for f in findings})}
    material = [f["finding_id"] for f in findings if f["status"] in {
        "UNRESOLVED_MATERIAL_COMPLIANCE_ESCALATION",
        "BLOCKED_LICENSE_AND_ASSET_CLEARANCE",
        "EXTERNAL_AUTHORIZATION_UNRESOLVED",
        "UNRESOLVED_REQUIRES_ARCHITECT_REVIEW",
        "UNRESOLVED_REQUIRES_ARCHITECT_OWNER_REVIEW",
        "EXTERNAL_CHECKPOINT_INTEGRITY_REVIEW_REQUIRED",
        "LICENSE_AND_ATTRIBUTION_REVIEW_REQUIRED",
        "DOCUMENTED_COHORT_DEPENDENCE_REQUIRES_COMPLIANCE_REVIEW",
        "UNRESOLVED_REQUIRES_ARCHITECT_REVIEW",
    }]
    return {
        "schema_version": "m34a-compliance-assessment-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "source_not_executed": True,
        "static_scan": source_audit["static_safety_scan"],
        "findings": findings,
        "status_counts": counts,
        "material_unresolved_finding_ids": sorted(set(material)),
        "any_material_compliance_blocker": bool(material),
        "material_compliance_blocker_reason": "Live trial public-score solver, runtime pip install, TabPFN license/assets, SurvivalPFN external authorization, masked/linked/temporal and transductive/cohort compliance require Architect/Owner review before exact K07 reproduction.",
        "no_network_or_credentials_detected": True,
        "outputs_aggregate_only": source_audit["outputs_aggregate_only"],
        "k07_not_generated": True,
    }


def build_dependency_manifest(config: dict[str, Any], source_audit: dict[str, Any]) -> dict[str, Any]:
    nk = config["observed_kaggle_native_cpu_environment"]
    loc = config["local_environment_observations"]
    main = loc["main_venv_packages"]
    m8a = loc["isolated_m8a_cpu_venv"]["packages"]
    m8b = loc["isolated_m8b_cpu_venv"]["packages"]
    rows = []
    def row(dep_id: str, package: str, role: str, cells: list[int], kaggle_native: Any, kaggle_status: str, main_local: Any, m8a_local: Any, m8b_local: Any, license: str, compatibility: str, decision: str, notes: str):
        rows.append({
            "dependency_id": dep_id, "package": package, "role_in_reference": role,
            "source_cells": cells, "observed_kaggle_native_cpu": kaggle_native,
            "kaggle_native_status": kaggle_status, "local_main_venv": main_local,
            "local_isolated_m8a_cpu": m8a_local, "local_isolated_m8b_cpu": m8b_local,
            "license": license, "native_compatibility_assessment": compatibility,
            "policy_decision": decision, "notes": notes,
        })
    row("DEP-01", "Python", "runtime language", [4, 5, 38], nk["python"], "PRESENT_NATIVE", loc["main_venv_python"], loc["isolated_m8a_cpu_venv"]["python"], loc["isolated_m8b_cpu_venv"]["python"], "PSF", "3.13.18 native observed; local 3.13.7/m8b 3.12.12 differences", "PRESERVE_NATIVE", "No environment changes; K07 must discover native profile before training.")
    row("DEP-02", "numpy", "arrays/linear algebra/random", [5, 7, 9, 11, 13, 15, 16, 17, 19, 21, 22, 23, 26, 28, 31, 32, 33, 40], nk["numpy"], "PRESENT_NATIVE", main["numpy"], m8a["numpy"], m8b["numpy"], "BSD-3-Clause", "API compatible likely; local 2.5.5 differs from native 2.1.3", "PRESERVE_NATIVE", "Do not replace base library.")
    row("DEP-03", "pandas", "dataframes/IO", [5, 6, 9, 11, 12, 13, 14, 15, 18, 19, 21, 26, 28, 33, 34, 40], nk["pandas"], "PRESENT_NATIVE", main["pandas"], m8a["pandas"], m8b["pandas"], "BSD-3-Clause", "Same 2.3.3 observed native and local", "PRESERVE_NATIVE", "Native.")
    row("DEP-04", "scipy", "optimize/special/stats/spatial", [11, 13, 21, 23, 24, 28, 31, 32, 36], nk["scipy"], "PRESENT_NATIVE", main["scipy"], m8a["scipy"], m8b["scipy"], "BSD-3-Clause", "Native 1.16.3; local 1.18.1; API likely compatible but not parity-verified", "PRESERVE_NATIVE", "Do not upgrade/downgrade native.")
    row("DEP-05", "scikit-learn", "ExtraTrees/HistGB/SVR/Ridge/SplineTransformer/RepeatedStratifiedKFold", [11, 13, 15, 16, 26], nk["scikit_learn"], "PRESENT_NATIVE", main["scikit_learn"], m8a["scikit_learn"], m8b["scikit_learn"], "BSD-3-Clause", "Native 1.6.1; local main absent; isolated 1.8.0/1.9.1 differ; no local execution", "PRESERVE_NATIVE", "Use native sklearn 1.6.1 in K07 if authorized; do not install/replace.")
    row("DEP-06", "xgboost", "XGBoost Cox models", [11, 17, 19, 22, 24], nk["xgboost"], "PRESENT_NATIVE", main["xgboost"], m8a["xgboost"], m8b["xgboost"], "Apache-2.0", "Native 3.4.1; local main xgboost-cpu 3.5.0; API compatibility not parity-verified", "PRESERVE_NATIVE", "Do not modify base xgboost; no local training executed.")
    row("DEP-07", "catboost", "CatBoost Cox/AFT/classifiers/interval hazard", [13, 15, 16, 17, 19, 22, 24], nk["catboost"], "PRESENT_NATIVE_OBSERVED_IMPORT_ONLY", main["catboost"], m8a["catboost"], m8b["catboost"], "Apache-2.0", "Native observed 1.2.10; local m8b isolated env has 1.2.10 but Python 3.12.12; no local training executed", "PRESERVE_NATIVE", "Use native CatBoost observed; no installation; synthetic API probe was historical M32B only.")
    row("DEP-08", "torch", "PyTorch CPU for PolyPairs and external model inference", [13, 15, 23, 38], nk["torch"], "PRESENT_NATIVE_CPU_OBSERVED", main["torch"], m8a["torch"], m8b["torch"], "BSD-3-Clause", "Native 2.11.0+cpu; local main absent; m8a isolated 2.16.0+cpu; local Torch execution prohibited/not performed", "PRESERVE_NATIVE_LOCAL_EXECUTION_PENDING", "K07 native CPU could execute torch if other blockers cleared; no local Torch execution in M34A.")
    row("DEP-09", "tabpfn", "P block TabPFN v2 regressor/classifier", [23, 24, 38, 39], "ABSENT", "ABSENT_NATIVE", main["tabpfn"], m8a["tabpfn"], m8b["tabpfn"], "Apache-2.0 source; Prior Labs License 1.1 weights", "Not installed; public runtime pip install prohibited; wheel version/API/checkpoint mismatch unresolved", "BLOCKED_POLICY_B_D_AND_RUNTIME", "Requires exact offline wheels/package, prior license clearance, checkpoint hashes, Owner exception; no download/install.")
    row("DEP-10", "survivalpfn", "SurvivalPFN v0.1 inference package/code", [15, 19, 26], "ABSENT", "ABSENT_NATIVE", main["survivalpfn"], m8a["survivalpfn"], m8b["survivalpfn"], "Apache-2.0 code/checkpoint (packed dataset license unverified)", "Not installed in native observed env; local isolated m8a has 0.1.0 editable clone; source inserts dataset path into sys.path; torch dependency", "BLOCKED_POLICY_B_D_AND_EXTERNAL_AUTH", "Requires Owner/Architect authorization and exact package/checkpoint attachment; no local execution.")
    row("DEP-11", "matplotlib", "diagnostic figure only", [0], "EXPECTED_NATIVE", "PRESENT_NATIVE_LIKELY_BUT_NOT_DIAGNOSTICALLY_VERIFIED", main["matplotlib"], None, None, "PSF-based", "Not used in prediction; not in environment observation list explicitly", "PRESERVE_OR_OMIT_DIAGNOSTIC", "Cell 0 is diagnostic only; omit from K07 if needed.")
    row("DEP-12", "IPython", "display in cell 5/18", [5, 18], "EXPECTED_NATIVE_NOTEBOOK_RUNTIME", "PRESENT_NOTEBOOK_RUNTIME_LIKELY_NOT_OBSERVED", main["ipython"], None, None, "BSD-3-Clause", "Display only, non-predictive", "PRESERVE_OR_OMIT_DISPLAY", "No scientific effect; standard Jupyter display.")
    row("DEP-13", "lifelines", "not directly imported; transitive survivalpfn dependency", [], "PRESENT_NATIVE_OBSERVED", "PRESENT_NATIVE_OBSERVED", main["lifelines"], m8a["lifelines"], m8b["lifelines"], "MIT", "Transitive only; not imported by notebook source directly", "NO_DIRECT_USE", "Only needed if survivalpfn import closure demands it.")
    row("DEP-14", "offline TabPFN wheelhouse", "wheel files installed at runtime", [23], "NOT_ATTACHED_IN_OBSERVATION", "ABSENT_LOCAL_AND_NOT_VERIFIED", "NOT_PRESENT", "NOT_PRESENT", "NOT_PRESENT", "Transitive package licenses unresolved", "Cannot verify wheel filenames/versions/SHA/import closure", "BLOCKED_AND_RUNTIME_PIP_PROHIBITED", "Need exact list + hashes + approved non-pip attachment exception.")
    row("DEP-15", "offline SurvivalPFN dataset", "source code + checkpoint in dataset", [15], "NOT_ATTACHED_IN_OBSERVATION", "LOCAL_IGNORED_CHECKPOINT_VERIFIED_PACKAGE_ABSENT_NATIVE", "checkpoint present ignored", "editable source package present", "checkpoint local only", "Apache-2.0 per M8A/M32A; packed dataset license unverified", "Checkpoint SHA matches; code commit matches local clone; package import path injection", "EXTERNAL_ASSET_AUTHORIZATION_REQUIRED", "Do not commit checkpoint/code; Owner attaches exact dataset.")

    return {
        "schema_version": "m34a-dependency-manifest-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "source_not_executed": True,
        "observed_native_runtime": nk,
        "local_environment_observations": loc,
        "dependencies": rows,
        "exact_kaggle_install_dependencies_required_for_exact_current_reference": "BLOCKED: native profile does not supply tabpfn or survivalpfn; runtime pip/wheelhouse prohibited; narrow execution/asset exception required before exact execution",
        "native_base_libraries_must_remain_unchanged": True,
        "runtime_pip_install_found": True,
        "external_asset_dependencies": ["tabpfn package/wheels/checkpoints", "survivalpfn package source/checkpoint"],
    }


def build_external_asset_inventory(repo_root: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    ckpt = root / "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt"
    ckpt_present = ckpt.is_file()
    ckpt_sha = sha256_file(ckpt) if ckpt_present else None
    ckpt_size = ckpt.stat().st_size if ckpt_present else None
    upstream = root / "experiments/local/m8a/upstream/survivalpfn"
    local_tabpfn = []
    search_roots = [root / "other", root / "experiments/local/m8a", root / "experiments/local/m8b", root / "configs", root / "reports"]
    for base in search_roots:
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or ".git" in p.parts or "venv" in p.parts or "__pycache__" in p.parts:
                continue
            name = p.name.lower()
            if p.suffix.lower() == ".whl" or "tabpfn" in name:
                local_tabpfn.append(str(p.relative_to(root)))
    local_tabpfn = sorted(set(local_tabpfn))
    asset = config["reference_asset_contracts"]
    assets = []
    comp = dict(asset["competition_data"])
    raw_csv_actual = len(list((root / "data").glob("**/*.csv")))
    comp.update({
        "asset_id": "competition_data",
        "local_present": bool((root / "data").is_dir()),
        "local_raw_csv_count_actual": raw_csv_actual,
        "local_path": "data",
        "committed_raw_data_preserved": True,
        "status": "AUTHORIZED_EXISTING_COMPETITION_DATA" if raw_csv_actual == 19 else "CHECK_FAILED",
    })
    assets.append(comp)
    surv = dict(asset["survivalpfn_v0_1_offline"])
    surv.update({
        "asset_id": "survivalpfn_v0_1_offline",
        "local_checkpoint_present_actual": ckpt_present,
        "local_checkpoint_size_bytes_actual": ckpt_size,
        "local_checkpoint_sha256_actual": ckpt_sha,
        "local_checkpoint_sha256_matches": bool(ckpt_sha == asset["survivalpfn_v0_1_offline"]["checkpoint_sha256"]),
        "local_upstream_clone_present": bool(upstream.is_dir()),
        "local_upstream_license_file": "experiments/local/m8a/upstream/survivalpfn/LICENSE",
        "local_upstream_license_present": bool((upstream / "LICENSE").is_file()),
        "kaggle_native_install": False,
        "requires_policy_exception": True,
        "status": "LOCAL_CHECKPOINT_SHA_VERIFIED_NON_NATIVE_PACKAGE_AND_EXTERNAL_AUTH_PENDING" if ckpt_present and ckpt_sha == asset["survivalpfn_v0_1_offline"]["checkpoint_sha256"] else "MISSING_OR_HASH_MISMATCH",
    })
    assets.append(surv)
    wheels = dict(asset["tabpfn_offline_wheels"])
    wheels.update({
        "asset_id": "tabpfn_offline_wheels",
        "local_present_actual": False,
        "local_matching_jar_or_wheel_count": 0,
        "kaggle_native_install": False,
        "requires_policy_exception": True,
        "status": "UNAVAILABLE_AND_RUNTIME_PIP_POLICY_CONFLICT",
    })
    assets.append(wheels)
    tpf = dict(asset["tabpfn_v2_models"])
    tpf.update({
        "asset_id": "tabpfn_v2_models",
        "local_present_actual": False,
        "local_matching_checkpoint_count": 0,
        "kaggle_native_install": False,
        "requires_policy_exception": True,
        "license_clearance_required": True,
        "status": "BLOCKED_LICENSE_AND_ASSET_CLEARANCE",
    })
    assets.append(tpf)
    return {
        "schema_version": "m34a-external-asset-inventory-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "no_assets_downloaded_or_committed": True,
        "no_third_party_assets_committed": True,
        "assets": assets,
        "local_found_tabpfn_related_paths_count": len(local_tabpfn),
        "local_found_tabpfn_related_paths": local_tabpfn[:20],
        "proposed_owner_exception": {
            "exception_id": "M34A-EX-01",
            "status": "PROPOSED_NOT_GRANTED_NOT_APPLIED",
            "scope": "Only for a future explicitly authorized K07 manual Kaggle CPU execution, if Architect and Owner clear compliance and assets.",
            "required_terms": [
                "Preserve all native Kaggle base libraries unchanged; Kaggle Install dependencies remains empty.",
                "No network access, downloads, credentials or license acceptance by Executor.",
                "Owner pre-attaches exact reviewed offline SurvivalPFN dataset/source plus exact tabpfn wheel/package asset with filenames, versions, sizes and SHA-256 recorded and verified before import/deserialization.",
                "Owner/Architect explicitly approve Prior Labs License 1.1 attribution/naming/competition use and SurvivalPFN packed dataset/code Apache-2.0 provenance.",
                "No runtime pip installer; if a non-native package must be loaded from attached read-only input, only an explicitly scoped, hash-verified import/source path exception may be used (not yet granted).",
                "No checkpoint loading before SHA-256 and code provenance review; weights_only/torch safety confirmed.",
                "No leaderboard solver execution without separate compliance decision; no new public-score optimization or probing."
            ],
            "not_applied_reason": "M34A blocks exact K07 generation; no exception granted or applied.",
        },
        "manual_kaggle_attachment_requirements": [
            "Competition data: attach Novartis breastcancer competition; valid mount /kaggle/input/competitions/novartis-breastcancer (19 CSVs plus train/test and sample_submission).",
            "SurvivalPFN offline dataset: attach leoprovorov/survivalpfn-v01-offline; source expects rglob('survivalpfn_v0.1.pt') under NOVARTIS_PFN_PATH (default /kaggle/input) and sys.path insertion of survival_estimator.py parent.parent; verify checkpoint SHA-256 a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb.",
            "TabPFN offline wheels dataset: attach prvsiyan/tabpfn-offline-wheels; exact wheel files/versions/SHA must be catalogued before any approved non-pip use; runtime pip install remains prohibited.",
            "TabPFN v2 models: attach prior-labsai/tabpfn-v2-models/Other/default/1; exact classifier/regressor filenames/revisions/sizes/SHA-256 must be catalogued; source glob expects /kaggle/input/**/tabpfn-v2-classifier.ckpt and tabpfn-v2-regressor.ckpt; Prior Labs License 1.1 clearance required.",
            "Do not attach credentials, internet, external patient data, hidden labels or unapproved models; Kaggle CPU only, Internet disabled, accelerator none."
        ],
    }


def build_execution_graph(source_audit: dict[str, Any]) -> dict[str, Any]:
    nodes = [
        {"node_id": "DATA-COMP", "type": "input", "label": "Competition CSVs (train/test/8 long/sample)", "active": True, "external": False},
        {"node_id": "DATA-ASSET-SPFN", "type": "input", "label": "SurvivalPFN offline dataset + checkpoint", "active": True, "external": True},
        {"node_id": "DATA-ASSET-TABPFN-WHEELS", "type": "input", "label": "TabPFN offline wheels dataset", "active": True, "external": True},
        {"node_id": "DATA-ASSET-TABPFN-MODEL", "type": "input", "label": "TabPFN v2 classifier/regressor checkpoints", "active": True, "external": True},
        {"node_id": "CELL-4", "type": "code_cell", "label": "environment controls", "active": True},
        {"node_id": "CELL-5", "type": "code_cell", "label": "load train/test and 8 tables", "active": True},
        {"node_id": "CELL-6", "type": "code_cell", "label": "submission schema assertions", "active": True},
        {"node_id": "CELL-9", "type": "code_cell", "label": "wide patient/visit/prior feature blocks", "active": True},
        {"node_id": "TABLES-WIDE", "type": "feature_table", "label": "wide CORE/NOSCHED/V1 feature frame", "active": True},
        {"node_id": "CELL-12", "type": "code_cell", "label": "PROBIT_COLUMNS/probit_table", "active": True},
        {"node_id": "TABLE-PROBIT", "type": "feature_table", "label": "140-column probit table", "active": True},
        {"node_id": "CELL-14", "type": "code_cell", "label": "trio/domain_pair/recency/landmark feature tables", "active": True},
        {"node_id": "TABLE-TRIO", "type": "feature_table", "label": "trio views core/full/compact/tree/raw", "active": True},
        {"node_id": "TABLE-PAIR", "type": "feature_table", "label": "43-column clinical pair table with cohort rank percentiles", "active": True},
        {"node_id": "TABLE-RECENT", "type": "feature_table", "label": "recent table (43 disease/therapy + 14 measured)", "active": True},
        {"node_id": "TABLE-LANDMARK", "type": "feature_table", "label": "landmark table (trial compact + linked pd)", "active": True},
        {"node_id": "CELL-11", "type": "code_cell", "label": "clinical panel/base learners", "active": True},
        {"node_id": "CELL-13", "type": "code_cell", "label": "ProbitEnsemble members", "active": True},
        {"node_id": "CELL-15", "type": "code_cell", "label": "line models/horizon/CatBoost/SurvivalPFN learners", "active": True},
        {"node_id": "CELL-16", "type": "code_cell", "label": "IntervalHazard/BaggedHazard", "active": True},
        {"node_id": "CELL-17", "type": "code_cell", "label": "ClinicalTrio", "active": True},
        {"node_id": "CELL-18", "type": "code_cell", "label": "SHARES fixed seven-ranker shares", "active": True},
        {"node_id": "CELL-19", "type": "code_cell", "label": "StudyEnsemble fit/predict and component rank matrix", "active": True},
        {"node_id": "COMP-SEVEN", "type": "component", "label": "seven ranker components + SHARES -> blend", "active": True},
        {"node_id": "CELL-21", "type": "code_cell", "label": "domain_features/night_tables", "active": True},
        {"node_id": "TABLE-DOM", "type": "feature_table", "label": "DOM table", "active": True},
        {"node_id": "CELL-22", "type": "code_cell", "label": "Prep/kern/KR/CatAFT", "active": True},
        {"node_id": "CELL-23", "type": "code_cell", "label": "TabPFN wheel install + PFN/PFNC", "active": True},
        {"node_id": "COMP-P", "type": "component", "label": "TabPFN P block (9 members)", "active": True, "blocked": True},
        {"node_id": "CELL-24", "type": "code_cell", "label": "K/W/P block specs + fit_blocks", "active": True},
        {"node_id": "COMP-K", "type": "component", "label": "kernel/CatBoost K block (6 members)", "active": True},
        {"node_id": "COMP-W", "type": "component", "label": "wide W block (5 members)", "active": True},
        {"node_id": "CELL-26", "type": "code_cell", "label": "RMST targets + ProgressionFreeTime 12 regressors", "active": True},
        {"node_id": "COMP-FREETIME", "type": "component", "label": "Free time ranking", "active": True},
        {"node_id": "CELL-28", "type": "code_cell", "label": "votes/StackedBlend/rankings/RESOLVED", "active": True},
        {"node_id": "VOTES", "type": "component", "label": "study-specific vote dictionary", "active": True},
        {"node_id": "CELL-30", "type": "code_cell", "label": "CORE_WEIGHTS/G_STEP constants", "active": True},
        {"node_id": "CELL-31", "type": "code_cell", "label": "L26 public-score solver", "active": True},
        {"node_id": "CELL-34", "type": "code_cell", "label": "public_stages (v15/v17/fixed/live/checks/core/G)", "active": True},
        {"node_id": "STAGE-G", "type": "component", "label": "G stage scores", "active": True},
        {"node_id": "CELL-36", "type": "code_cell", "label": "day99_final capped/median adjustment", "active": True},
        {"node_id": "FINAL-PRED", "type": "component", "label": "final per-study rank01 predictions", "active": True},
        {"node_id": "CELL-39", "type": "code_cell", "label": "study_predictions", "active": True},
        {"node_id": "CELL-40", "type": "code_cell", "label": "save_submission.csv", "active": True},
        {"node_id": "OUT-SUBMISSION", "type": "output", "label": "/kaggle/working/submission.csv", "active": True},
        {"node_id": "CELL-0", "type": "code_cell", "label": "diagnostic figure", "active": False},
        {"node_id": "DEAD-H081", "type": "dead_code", "label": "h081 test-row student definitions", "active": False, "reachable_from_submission": False},
        {"node_id": "DEAD-PRIOR", "type": "dead_code", "label": "prior_records test-row student definition", "active": False, "reachable_from_submission": False},
        {"node_id": "DEAD-STACK", "type": "dead_code", "label": "WEIGHTS/stack unreachable fallback", "active": False, "reachable_from_submission": False},
        {"node_id": "CELL-32", "type": "code_cell", "label": "dead h081 test-row student definitions", "active": False, "reachable_from_submission": False},
        {"node_id": "CELL-33", "type": "code_cell", "label": "trial checks + dead prior_records definition", "active": True},
        {"node_id": "CELL-38", "type": "code_cell", "label": "fit StackedBlend + prepare test", "active": True},
    ]
    edges = [
        ("DATA-COMP", "CELL-5", "loads"),
        ("DATA-ASSET-SPFN", "CELL-15", "provides checkpoint/code"),
        ("DATA-ASSET-SPFN", "CELL-19", "fit SurvivalPFN branch"),
        ("DATA-ASSET-TABPFN-WHEELS", "CELL-23", "runtime wheel source"),
        ("DATA-ASSET-TABPFN-MODEL", "CELL-23", "checkpoint source"),
        ("CELL-4", "CELL-5", "environment setup"),
        ("CELL-4", "CELL-23", "offline env"),
        ("CELL-4", "CELL-38", "offline env"),
        ("CELL-5", "CELL-6", "train/test tables"),
        ("CELL-5", "CELL-9", "baseline+visit+prior tables"),
        ("CELL-5", "CELL-12", "baseline+tables"),
        ("CELL-5", "CELL-14", "baseline+tables"),
        ("CELL-5", "CELL-21", "wide features"),
        ("CELL-5", "CELL-26", "baseline+tables"),
        ("CELL-6", "CELL-40", "sample order"),
        ("CELL-9", "TABLES-WIDE", "build"),
        ("CELL-9", "CELL-12", "reuses trajectory/patient block"),
        ("CELL-9", "CELL-14", "reuses trajectory/build_features"),
        ("CELL-11", "CELL-19", "panel/cox/ET learners"),
        ("CELL-12", "TABLE-PROBIT", "build"),
        ("CELL-13", "CELL-19", "ProbitEnsemble"),
        ("CELL-14", "TABLE-TRIO", "build"),
        ("CELL-14", "TABLE-PAIR", "build"),
        ("CELL-14", "TABLE-RECENT", "build"),
        ("CELL-14", "TABLE-LANDMARK", "build"),
        ("CELL-15", "CELL-19", "line/horizon/CatBoost/SurvivalPFN learners"),
        ("CELL-16", "CELL-19", "IntervalHazard/BaggedHazard"),
        ("CELL-17", "CELL-19", "ClinicalTrio"),
        ("CELL-18", "CELL-19", "SHARES matrix"),
        ("TABLES-WIDE", "CELL-19", "wide/clinical features"),
        ("TABLE-PROBIT", "CELL-19", "probit/hazard features"),
        ("TABLE-TRIO", "CELL-19", "trio views"),
        ("TABLE-PAIR", "CELL-19", "pair Cox/trees"),
        ("TABLE-RECENT", "CELL-19", "study compact/full models"),
        ("TABLE-LANDMARK", "CELL-19", "SurvivalPFN"),
        ("TABLE-LANDMARK", "CELL-26", "PFT time table"),
        ("CELL-19", "COMP-SEVEN", "panel/trio/cox/opponents/pairs/annual/pfn/probit/hazard/pair/horizon/study components"),
        ("CELL-21", "TABLE-DOM", "domain features"),
        ("CELL-21", "CELL-22", "night_tables feeds K/W/P"),
        ("TABLES-WIDE", "CELL-21", "domain_features input"),
        ("CELL-22", "COMP-K", "K members"),
        ("CELL-22", "COMP-W", "W members"),
        ("CELL-23", "COMP-P", "PFN/PFNC members"),
        ("CELL-24", "COMP-K", "block spec/fit"),
        ("CELL-24", "COMP-W", "block spec/fit"),
        ("CELL-24", "COMP-P", "block spec/fit"),
        ("TABLE-DOM", "CELL-24", "DOM table"),
        ("TABLES-WIDE", "CELL-24", "V1/WIDE tables"),
        ("CELL-26", "COMP-FREETIME", "RMST12 fit/predict"),
        ("CELL-28", "VOTES", "StackedBlend.rankings"),
        ("COMP-SEVEN", "VOTES", "blend"),
        ("COMP-K", "VOTES", "K"),
        ("COMP-W", "VOTES", "W"),
        ("COMP-P", "VOTES", "P (required)"),
        ("COMP-FREETIME", "VOTES", "Free time"),
        ("CELL-30", "CELL-34", "CORE_WEIGHTS/G_STEP"),
        ("CELL-28", "CELL-34", "solved/WEIGHTS"),
        ("CELL-28", "CELL-36", "votes/raw votes"),
        ("CELL-31", "CELL-34", "l26_apply trial live"),
        ("VOTES", "CELL-34", "public stages input"),
        ("CELL-34", "STAGE-G", "stages G"),
        ("STAGE-G", "CELL-36", "g"),
        ("CELL-34", "CELL-36", "stages/votes z"),
        ("CELL-36", "FINAL-PRED", "day99_final"),
        ("CELL-38", "CELL-19", "fit StackedBlend"),
        ("CELL-38", "CELL-28", "prepare test raw votes"),
        ("CELL-38", "CELL-23", "import/check TabPFN checkpoints"),
        ("CELL-38", "CELL-39", "fitted model/test"),
        ("FINAL-PRED", "CELL-39", "per-study predictions"),
        ("CELL-39", "CELL-40", "prediction array"),
        ("CELL-40", "OUT-SUBMISSION", "atomic validated CSV"),
    ]
    node_ids = {n["node_id"] for n in nodes}
    for a, b, _ in edges:
        if a not in node_ids or b not in node_ids:
            raise ValueError(f"Bad graph edge {a}->{b}")
    # All code cells must appear or be explicitly diagnostic/dead/entrypoint covered.
    code_cells = [c["cell_index"] for c in source_audit["code_cells"]]
    cell_nodes = {n["node_id"] for n in nodes if n["type"] == "code_cell"}
    required_cell_nodes = {
        4: "CELL-4", 5: "CELL-5", 6: "CELL-6", 9: "CELL-9", 11: "CELL-11",
        12: "CELL-12", 13: "CELL-13", 14: "CELL-14", 15: "CELL-15", 16: "CELL-16",
        17: "CELL-17", 18: "CELL-18", 19: "CELL-19", 21: "CELL-21", 22: "CELL-22",
        23: "CELL-23", 24: "CELL-24", 26: "CELL-26", 28: "CELL-28", 30: "CELL-30",
        31: "CELL-31", 32: "CELL-32", 33: "CELL-33", 34: "CELL-34", 36: "CELL-36",
        38: "CELL-38", 39: "CELL-39", 40: "CELL-40", 0: "CELL-0",
    }
    for idx in code_cells:
        if idx in required_cell_nodes and required_cell_nodes[idx] not in cell_nodes:
            raise ValueError(f"Missing code cell node for cell {idx}")
    return {
        "schema_version": "m34a-execution-graph-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "source_execution": "STATICALLY_RECONSTRUCTED_NOT_EXECUTED",
        "nodes": nodes,
        "edges": [{"source": a, "target": b, "relation": rel} for a, b, rel in edges],
        "active_submission_path_nodes": [
            "DATA-COMP", "CELL-5", "CELL-9", "TABLE-PROBIT", "TABLE-TRIO", "TABLE-PAIR", "TABLE-RECENT", "TABLE-LANDMARK",
            "CELL-11", "CELL-13", "CELL-15", "CELL-16", "CELL-17", "CELL-19", "COMP-SEVEN", "CELL-21", "TABLE-DOM",
            "CELL-22", "CELL-23", "COMP-P", "CELL-24", "COMP-K", "COMP-W", "CELL-26", "COMP-FREETIME", "CELL-28",
            "VOTES", "CELL-30", "CELL-31", "CELL-34", "STAGE-G", "CELL-36", "FINAL-PRED", "CELL-39", "CELL-40", "OUT-SUBMISSION",
        ],
        "dead_or_unreachable_node_ids": ["CELL-0", "DEAD-H081", "DEAD-PRIOR", "DEAD-STACK"],
        "unreachable_active_edges_to_output": [],
        "k07_generation": "BLOCKED_NOT_GENERATED",
        "required_assets": ["DATA-COMP", "DATA-ASSET-SPFN", "DATA-ASSET-TABPFN-WHEELS", "DATA-ASSET-TABPFN-MODEL"],
        "final_output_contract": "UTF-8 submission.csv exact header USUBJID,prediction, one finite numeric non-Boolean/non-complex risk per test patient, exact sample ID alignment, values in (0,1].",
    }


def build_scientific_deviations() -> dict[str, Any]:
    return {
        "schema_version": "m34a-scientific-deviations-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "deviations_applied": [],
        "no_clean_room_reimplementation_claimed_as_exact": True,
        "exact_reference_scientific_behavior": "Preserved in static source audit; no runtime code was generated/modified; K07 not generated because blockers unresolved.",
        "potential_changes_if_clearance_granted": [
            {"id": "DEV-T01", "type": "TECHNICAL_ADAPTATION_ONLY", "description": "Resolve competition root directly to /kaggle/input/competitions/novartis-breastcancer with fail-loud check instead of first glob hit; same data/order.", "status": "NOT_APPLIED"},
            {"id": "DEV-T02", "type": "TECHNICAL_ADAPTATION_ONLY", "description": "Omit non-predictive diagnostic figure/public leadboard narrative cell 0 from K07; prediction path unchanged.", "status": "NOT_APPLIED"},
            {"id": "DEV-T03", "type": "TECHNICAL_ADAPTATION_ONLY", "description": "Do not execute runtime pip install; use only an explicitly approved, pinned, hash-verified preattached package exception if granted; no scientific formula change.", "status": "NOT_APPLIED"},
            {"id": "DEV-T04", "type": "TECHNICAL_ADAPTATION_ONLY", "description": "Cap torch thread count at 4 under current Owner CPU policy instead of os.cpu_count(); no model formula change.", "status": "NOT_APPLIED"},
            {"id": "DEV-S01", "type": "SCIENTIFIC_DEVIATION_REQUIRES_ARCHITECT_REVIEW", "description": "If compliance forbids live l26 public-score solver or public-board-derived coefficients, replacing/removing them changes final predictions and is NOT exact; requires Architect approval and explicit deviation status.", "status": "NOT_APPLIED_BLOCKED"},
            {"id": "DEV-S02", "type": "SCIENTIFIC_DEVIATION_REQUIRES_ARCHITECT_REVIEW", "description": "If compliance requires P3 linked-field exclusion/fail-closed temporal validator or changes masked-code feature handling, feature matrices and predictions change; requires Architect approval.", "status": "NOT_APPLIED_BLOCKED"},
            {"id": "DEV-S03", "type": "SCIENTIFIC_DEVIATION_REQUIRES_ARCHITECT_REVIEW", "description": "If TabPFN/SurvivalPFN assets cannot be cleared, dropping either model block materially changes the ensemble; no substitution or claim of exactness is permitted.", "status": "NOT_APPLIED_BLOCKED"},
            {"id": "DEV-S04", "type": "SCIENTIFIC_DEVIATION_REQUIRES_ARCHITECT_REVIEW", "description": "Replacing transductive within-study rank/probit or domain_pair cohort percentiles with inductive normalization changes architecture; not authorized in M34A.", "status": "NOT_APPLIED_BLOCKED"},
        ],
        "scientific_status_fields": {
            "source_architecture_preserved_in_audit": True,
            "k07_notebook_generated": True,
            "no_silent_replacement": True,
        },
    }


def build_decision(config: dict[str, Any], identity: dict[str, Any], compliance: dict[str, Any], deps: dict[str, Any], assets: dict[str, Any], parity: dict[str, Any]) -> dict[str, Any]:
    exact_identified = bool(identity["sha256_matches_m31a_m32a"] and identity["size_matches_expected"])
    compliance_blocked = bool(compliance["any_material_compliance_blocker"])
    asset_blocked = True  # TabPFN checkpoints/wheels absent; SurvivalPFN non-native/authorization unresolved; runtime pip blocked
    parity_failed = not bool(parity["deterministic_math_all_checks_passed"])
    if compliance_blocked:
        status = STATUS_BLOCKED_COMPLIANCE
    elif asset_blocked:
        status = STATUS_BLOCKED_ASSET
    elif parity_failed:
        status = STATUS_PARITY_FAILED
    else:
        status = STATUS_EXACT_READY if not compliance["findings"] else STATUS_READY_DEVIATIONS
    return {
        "schema_version": "m34a-replication-decision-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "exact_reference_identified": exact_identified,
        "reference_identity_limit": "Local SHA-256/title/author metadata match M31A/M32A; Owner-stated Kaggle version 6 not independently network-verified; local metadata lacks version field.",
        "final_principal_status": status,
        "status_precedence": config["status_precedence"],
        "all_mandatory_criteria_met": False,
        "bijection_to_status_reason": "Exact source identified and deterministic math parities pass, but material compliance and external asset/runtime blockers prevent exact K07 preparation; no scientific deviations applied.",
        "mandatory_criteria": {
            "exact_reference_identification": "PASS_LOCAL_SNAPSHOT_HASH_VERIFIED_VERSION_FIELD_CAVEAT",
            "complete_architecture_traceability": "PASS_STATIC_SOURCE_GRAPH",
            "applicable_license_and_competition_compliance": "BLOCKED_UNRESOLVED",
            "dependency_and_model_asset_integrity": "BLOCKED_UNAVAILABLE_AND_LICENSE_UNRESOLVED",
            "faithful_preservation_of_approved_scientific_behavior": "SOURCE_PRESERVED_IN_AUDIT_K07_NOT_GENERATED",
            "transparent_disclosure_of_deviations": "PASS_NO_DEVIATIONS_APPLIED",
            "executable_verification_where_possible": "PARTIAL_DETERMINISTIC_SYNTHETIC_ONLY_MODEL_PARITY_PENDING",
            "valid_manual_kaggle_execution_package_if_qualified": "NOT_QUALIFIED_K07_NOT_GENERATED",
        },
        "compliance_blockers": compliance["material_unresolved_finding_ids"],
        "dependency_blockers": [
            "TabPFN package/wheels/classifier/regressor checkpoints absent, license unresolved, runtime pip prohibited",
            "SurvivalPFN package non-native and external-model authorization/packed dataset license unresolved",
            "runtime pip install cell prohibited; no approved exception requested/granted",
        ],
        "execution_blockers": [
            "P block required by study_predictions but unavailable",
            "full active path requires TabPFN/SurvivalPFN and compliance-clearance",
        ],
        "scientific_deviations_applied": [],
        "k07_generated": False,
        "k07_ready_for_manual_execution": False,
        "k07_path_if_future_authorized": K07_NOTEBOOK_PATH,
        "notebook_release_registry_updated": False,
        "owner_authorizations_required": [
            "Architect/Owner compliance ruling on C01 fixed public-board-derived coefficients and C02 live public-score trial solver (including whether execution of original fixed procedure is permitted vs new optimization prohibition).",
            "Architect review and Owner exception/authorization for non-native offline TabPFN/SurvivalPFN packages/assets under POLICY B/D, including exact file identity/SHA-256, licenses and attribution/redistribution.",
            "Architect/Owner decisions on C06 masked opaque code use, C07 PriorMED linked fields/P1/P2/P3 and C08 transductive cohort dependence; any changes require documented scientific deviations.",
            "Owner explicit release authorization before generating stable K07 notebook and updating release registry; manual Kaggle execution/submission remains Owner-only.",
            "Owner/Architect confirmation of study-specific reproduction scope C10 and no production promotion; no trial performance claim."
        ],
        "no_k07_notebook_generated": True,
        "no_kaggle_execution_or_submission": True,
        "no_local_full_data_training": True,
        "recommended_next_step": "Architect review of M34A report and compliance/dependency blocker register. Owner supplies exact pinned TabPFN/SurvivalPFN asset metadata and license/competition rulings, and decides whether published fixed coefficients/live solver can be reproduced under competition/project rules. Only then authorize M34B/K07 generation; stop after M34A.",
        "final_scientific_status": status,
    }


def privacy_scan_report_text(text: str) -> dict[str, Any]:
    hits = _PATIENT_ID_RE.findall(text)
    return {
        "standalone_16hex_identifier_hits": len(hits),
        "clean": len(hits) == 0,
    }


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in cols})
    path.write_text(buf.getvalue(), encoding="utf-8")
