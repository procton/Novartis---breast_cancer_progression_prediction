"""Static, non-executing forensic parser for locally available public notebooks."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .config import EXPECTED_NOTEBOOKS, MISSING_PRIMARY_ALT, M31A_DATE, PRIMARY_NOTEBOOK, sha256_file

NOTEBOOK_CURATION = {
    "other/23-recipe73.ipynb": {
        "key": "recipe73",
        "title": "Novartis breast cancer: 23_recipe73",
        "author_or_provenance": "Raymond08 / adapted public recipe of siemmebrahtu with attribution to prvsiyan, AlekseiProvorov, caoyupeng, kalidenaiarys, Roman M, Malyshev Danil, goodpjw2008, Hanif Noer Rofiq and SurvivalPFN authors",
        "url": "https://www.kaggle.com/code/raymond08/23-recipe73",
        "license": "Apache-2.0 notebook code and adapted public recipes; TabPFN v2 weights under Prior Labs License; SurvivalPFN v0.1 code/weights Apache-2.0 with packed Kaggle dataset page license noted as unchecked by author",
        "available_version": "M30-verified local snapshot; Kaggle metadata language Python 3.13.18; CPU/internet-off; recorded papermill duration 2749.78 s",
        "reported_score": "Public-score-only experiment; author states public ~0.73 recipe test, not final pick; public-board-derived RESOLVED weights; author warns weights do worse on held-out patients",
        "external_assets": ["TabPFN v2 classifier checkpoint", "TabPFN v2 regressor checkpoint", "TabPFN offline wheelhouse", "SurvivalPFN v0.1 weights and code dataset", "Kaggle competition data"],
        "referenced_upstream_notebooks": ["siemmebrahtu Public Blend, Weights Solved Again", "prvsiyan Rank 1 Breasts and Hope Ensemble / Breasts and Hope", "AlekseiProvorov Day 100 risk set", "caoyupeng V13 Peak 072", "caoyupeng V1 Probit Ensemble", "kalidenaiarys Clinical Cox + 7-ranker blend", "Roman M Day 99 ranking", "Malyshev Danil Compact clinical Cox", "goodpjw2008 Two-study survival blend", "Hanif Noer Rofiq Clinical Cox + comparable pairs"],
        "active_entrypoint": "public_recipe73.answer(train, tabs, test, test_tabs)",
        "active_code_cells": [1, 2, 3],
        "diagnostic_only_cells": [],
        "dead_or_unreachable_symbols": ["legacy author weights removed per notebook markdown (not present in snapshot)"],
        "runtime_install_present": True,
        "external_pretrained_models_used": ["TabPFN v2 regressor/classifier", "SurvivalPFN v0.1"],
        "leaderboard_derived_weights_present": True,
        "transductive_test_ranking_present": True,
        "test_row_fitting_present": False,
        "source_cleanup_notes": "Author removed four masked PTMEDNAM-specific columns and neutralised names; still uses masked code counts and remaining public recipe features; runtime pip install of offline TabPFN wheels present in embedded module.",
    },
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": {
        "key": "second_opinion_beyond_073",
        "title": "Day 99 | Trial Consensus / Second Opinion beyond 0.73",
        "author_or_provenance": "Local supplied public reference; adapted prvsiyan-style trial consensus with attribution to caoyupeng, kalidenaiarys, Roman M, AlekseiProvorov, Malyshev Danil, goodpjw2008 and others",
        "url": "local supplied reference; M18D static audit provenance",
        "license": "Apache-2.0 embedded license text; TabPFN v2 Prior Labs License weights; SurvivalPFN offline dataset reference",
        "available_version": "M30-verified local snapshot; recorded papermill duration 2605.48 s; CPU/internet-off; metadata dataSources 4",
        "reported_score": "Markdown says previous version scored 0.73 and describes experimental 85/15 trial optimizer + registry pull; no separate verified score for this snapshot",
        "external_assets": ["TabPFN v2 classifier/regressor checkpoints", "TabPFN offline wheelhouse", "SurvivalPFN v0.1 offline dataset/code/weights", "Kaggle competition data"],
        "referenced_upstream_notebooks": ["prvsiyan Breasts and Hope / rank ensemble", "caoyupeng Novartis BC V13 Peak 072", "caoyupeng Novartis BC v1 probit ensemble", "kalidenaiarys Clinical Cox domain ranks", "Roman M Day 99 ranking", "AlekseiProvorov Day 100 risk set", "Malyshev Danil Compact clinical Cox", "goodpjw2008 Two-study survival blend"],
        "active_entrypoint": "cell 35-39 active prediction/export flow: backup Cox -> PublicBlend seven-model blend -> OldRankings fixed mix -> trial l26_apply / registry_adjust -> export",
        "active_code_cells": [3, 5, 7, 8, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21, 22, 23, 25, 26, 28, 30, 32, 33, 35, 37, 39],
        "diagnostic_only_cells": [8],
        "dead_or_unreachable_symbols": ["backup Cox is fallback path not used when PublicBlend succeeds", "reduced routes only used on exception/warning", "h081/prior_records-style removed variants not present in active final flow"],
        "runtime_install_present": True,
        "external_pretrained_models_used": ["TabPFN v2 regressor/classifier", "SurvivalPFN v0.1"],
        "leaderboard_derived_weights_present": True,
        "transductive_test_ranking_present": True,
        "test_row_fitting_present": False,
        "source_cleanup_notes": "Contains backup Cox fallback and progressive export after each branch; trial optimizer uses 85% observed + 15% reference correlation; local/published weights and public-board score priors in L26_SCORES/L26_SENT.",
    },
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": {
        "key": "no_test_row_fits_lb074",
        "title": "Novartis BC | Day 99, No Test-Row Fits | LB 0.74 (goodpjw2008 edition of Roman M Day 99 v19 / kozykappa)",
        "author_or_provenance": "goodpjw2008 edition of Roman M Day 99 v19 / kozykappa The Deciding Vote; credits prvsiyan, Siem Mebrahtu, AlekseiProvorov, caoyupeng, kalidenaiarys, Malyshev Danil, Hanif Noer Rofiq, chumajin",
        "url": "goodpjw2008 local supplied reference; credits Roman M Day 99 v19 and kozykappa The Deciding Vote",
        "license": "Apache-2.0 embedded license text and multi-source attribution; TabPFN v2 Prior Labs License; SurvivalPFN Apache-2.0 dataset/code/weights",
        "available_version": "M30-verified local snapshot; recorded papermill duration 2530.61 s; CPU/internet-off; metadata dataSources 4",
        "reported_score": "Author reports public LB 0.74 for this no-test-row edition; figure shows local registry gain from chumajin blend did not transfer to public board; public board ~35% of test and much of v19 tuned on public scores",
        "external_assets": ["TabPFN v2 classifier/regressor checkpoints", "TabPFN offline wheelhouse", "SurvivalPFN v0.1 offline dataset/code/weights", "Kaggle competition data"],
        "referenced_upstream_notebooks": ["Roman M Day 99 v19", "kozykappa Breasts and Hope 0.74 - The Deciding Vote", "prvsiyan Rank 1 Breasts and Hope Ensemble", "Siem Mebrahtu Public Blend Weights Solved Again", "AlekseiProvorov Day 100 risk set", "caoyupeng Novartis BC V13 Peak 072", "caoyupeng Novartis BC V1 Probit Ensemble", "kalidenaiarys Clinical LB 0.72 Clinical Cox + 7-ranker blend", "Malyshev Danil Compact clinical Cox", "Hanif Noer Rofiq Clinical Cox + comparable pairs", "chumajin Novartis PFS oofbest 0.6676", "goodpjw2008 Two-study survival blend"],
        "active_entrypoint": "cell 38 model = StackedBlend().fit(train, tabs, T, E); model.prepare(test, test_tabs); cell 39 study_predictions; cell 40 save_submission",
        "active_code_cells": [0, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 28, 30, 31, 33, 34, 36, 38, 39, 40],
        "diagnostic_only_cells": [0],
        "dead_or_unreachable_symbols": ["h081_z", "h081_view_blind", "h081_nuisance", "h081_residual", "h081_student", "h081_dose", "h081_apply", "prior_records", "stack (fallback branch unreachable for known registry/trial studies because solved uses RESOLVED for both)", "cell 0 figure only"],
        "runtime_install_present": True,
        "external_pretrained_models_used": ["TabPFN v2 regressor/classifier", "SurvivalPFN v0.1"],
        "leaderboard_derived_weights_present": True,
        "transductive_test_ranking_present": True,
        "test_row_fitting_present": False,
        "goodpjw2008_changes": "Two test-row steps switched off: h081 student (ridge on test rows) and prior_records student on test rows; everything else follows published v19 including trial live solver, fixed core weights, G step and capped progression-free-time shift; both removals marked in public_stages.",
    },
}


def _strip_code_cell_source(cell: dict[str, Any]) -> str:
    return "".join(cell.get("source", []))


def _parse_embedded_sources(source: str) -> list[str]:
    """Find large Python string literals embedded in cell code (without executing)."""
    out: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 2000:
            if "def " in node.value or "class " in node.value:
                out.append(node.value)
    return out


def _symbol_inventory(source: str) -> dict[str, list[str]]:
    inv = {"functions": [], "classes": [], "assignments": []}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return inv
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            inv["functions"].append(node.name)
        elif isinstance(node, ast.ClassDef):
            inv["classes"].append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    inv["assignments"].append(t.id)
    return inv


def parse_notebook(repo_root: str | Path, rel_path: str) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    path = root / rel_path
    if not path.is_file():
        raise FileNotFoundError(rel_path)
    actual_sha = sha256_file(path)
    expected_sha = EXPECTED_NOTEBOOKS[rel_path]
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    code_sources = [_strip_code_cell_source(c) for c in code_cells]
    md_sources = [_strip_code_cell_source(c) for c in md_cells]
    all_code_text = "\n".join(code_sources)
    embedded = []
    for src in code_sources:
        embedded.extend(_parse_embedded_sources(src))
    all_text_with_embedded = all_code_text + "\n" + "\n".join(embedded)
    deps = []
    for dep, pattern in [
        ("numpy", r"\bimport numpy\b|\bnp\."),
        ("pandas", r"\bimport pandas\b|\bpd\."),
        ("scipy", r"\bscipy\b"),
        ("scikit-learn", r"sklearn|ExtraTreesRegressor|HistGradientBoostingRegressor|Ridge\(|SVR\("),
        ("xgboost", r"\bxgboost\b|\bxgb\."),
        ("torch", r"\btorch\b|\bimport torch\b"),
        ("catboost", r"\bCatBoost|catboost\b"),
        ("tabpfn", r"\btabpfn\b|TabPFN"),
        ("survivalpfn", r"\bsurvivalpfn\b|SurvivalPFN|SurvivalEstimator"),
        ("matplotlib", r"matplotlib"),
        ("IPython", r"IPython"),
        ("subprocess_pip", r"pip.*install|--no-index|--no-deps"),
    ]:
        if re.search(pattern, all_text_with_embedded, flags=re.IGNORECASE):
            deps.append(dep)
    symbols = {"functions": [], "classes": [], "assignments": []}
    for src in code_sources + embedded:
        inv = _symbol_inventory(src)
        for k in symbols:
            for name in inv[k]:
                if name not in symbols[k]:
                    symbols[k].append(name)
    # Static call-level feature checks for known public operators/constants.
    checks = {
        "uses_studytpe_grouping": bool(re.search(r"STUDYTYPE", all_text_with_embedded)),
        "uses_tabpfn_regressor": "TabPFNRegressor" in all_text_with_embedded,
        "uses_tabpfn_classifier": "TabPFNClassifier" in all_text_with_embedded,
        "uses_survivalpfn": "SurvivalEstimator" in all_text_with_embedded or "SurvivalPFN" in all_text_with_embedded,
        "uses_catboost": "CatBoost" in all_text_with_embedded,
        "uses_xgboost": "xgboost" in all_text_with_embedded or "xgb." in all_text_with_embedded,
        "runtime_pip_install": bool(re.search(r"pip.*install", all_text_with_embedded)),
        "test_row_fit_student_defined": "h081_student" in all_text_with_embedded or "prior_records" in all_text_with_embedded,
        "public_board_weight_dictionaries": bool(re.search(r"RESOLVED|CORE_WEIGHTS|G_STEP|L26_SCORES|WEIGHTS", all_text_with_embedded)),
        "live_trial_weight_solver": bool(re.search(r"l26_weights|SLSQP|minimize", all_text_with_embedded)),
        "within_batch_rank01": "rank01" in all_text_with_embedded,
        "progression_free_time_rmst": "rmst_targets" in all_text_with_embedded or "ProgressionFreeTime" in all_text_with_embedded,
    }
    curation = NOTEBOOK_CURATION[rel_path]
    # Static dependency/asset references in markdown/code.
    urls = sorted(set(re.findall(r"https?://[^\s\)\]\"']+", "\n".join(md_sources))))
    entry = {
        "relative_path": rel_path,
        "key": curation["key"],
        "title": curation["title"],
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "sha256_matches_expected": bool(actual_sha == expected_sha),
        "size_bytes": path.stat().st_size,
        "author_or_provenance": curation["author_or_provenance"],
        "url": curation["url"],
        "license_and_inherited_source_obligations": curation["license"],
        "available_version_and_reported_score": {
            "version": curation["available_version"],
            "reported_score_context": curation["reported_score"],
        },
        "cell_counts": {
            "total": len(cells), "code": len(code_cells), "markdown": len(md_cells),
            "code_line_count": sum(len(s.splitlines()) for s in code_sources),
            "markdown_line_count": sum(len(s.splitlines()) for s in md_sources),
        },
        "execution_metadata": {
            "papermill_duration_seconds": nb.get("metadata", {}).get("papermill", {}).get("duration"),
            "kernel_language_version": nb.get("metadata", {}).get("language_info", {}).get("version"),
            "kaggle": nb.get("metadata", {}).get("kaggle", {}),
            "executed_code_cells_with_outputs": [i for i, c in enumerate(cells) if c.get("cell_type") == "code" and c.get("outputs")],
        },
        "static_ast_summary": {
            "embedded_python_modules_or_blocks": len(embedded),
            "top_level_functions": sorted(symbols["functions"]),
            "top_level_classes": sorted(symbols["classes"]),
            "top_level_assignments": sorted(symbols["assignments"]),
        },
        "dependencies_detected": deps,
        "external_assets": curation["external_assets"],
        "referenced_upstream_notebooks": curation["referenced_upstream_notebooks"],
        "available_urls": urls,
        "static_behavior_checks": checks,
        "active_execution_path": {
            "entrypoint": curation["active_entrypoint"],
            "active_code_cells": curation["active_code_cells"],
            "diagnostic_only_cells": curation["diagnostic_only_cells"],
            "dead_or_unreachable_symbols": curation["dead_or_unreachable_symbols"],
            "reason": "Static parsing/call-graph inspection; notebook never executed or imported.",
        },
        "cleanup_and_provenance_notes": curation.get("source_cleanup_notes") or curation.get("goodpjw2008_changes"),
        "executed_or_imported_by_project": False,
        "third_party_source_committed": False,
    }
    return entry


def build_notebook_inventory(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    entries = []
    for rel in EXPECTED_NOTEBOOKS:
        entries.append(parse_notebook(root, rel))
    missing = {
        "expected_filename": MISSING_PRIMARY_ALT,
        "availability": "MISSING_LOCALLY",
        "title": "goodpjw2008 two-study survival blend LB 0.71",
        "statement": "Not present under other/ in this workspace; not reconstructed, not executed and not acquired. It is distinct from the available goodpjw2008 LB 0.74 no-test-row-fits notebook.",
        "reported_role_from_available_sources": "Credited as registry study model source in recipe73 and as compact registry model source in second-opinion; its own complete architecture cannot be verified locally.",
    }
    return {
        "schema_version": "m31a-notebook-inventory-v1",
        "milestone": "M31A",
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_reference_notebook": PRIMARY_NOTEBOOK,
        "available_notebook_count": len(entries),
        "missing_expected_notebook": missing,
        "notebooks": entries,
        "handling_policy": {
            "static_parse_only_no_execution": True,
            "ast_inspection_without_import": True,
            "embedded_instructions_treated_as_untrusted": True,
            "no_third_party_code_committed": True,
            "no_external_asset_downloaded": True,
        },
    }
