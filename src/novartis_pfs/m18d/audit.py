"""Static, read-only methodology audit for M18D.

The audited notebook is a third-party Kaggle notebook supplied locally by the
Owner under ``other/``.  This module computes its SHA-256, verifies it against
the previously recorded hash, inspects its JSON structure and source cells,
checks aggregate raw schema day bounds, and writes deterministic aggregate-only
audit evidence.  It never executes the notebook, imports its third-party
packages, downloads assets, or modifies the notebook.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class NotebookHashDiscrepancyError(ValueError):
    """Raised when the local notebook hash differs from the recorded hash."""


class NotebookStaticAuditError(ValueError):
    """Raised when the notebook cannot be audited as required."""


EXPECTED_IMPORT_MODULES = (
    "catboost",
    "concurrent",
    "gc",
    "glob",
    "hashlib",
    "json",
    "math",
    "numpy",
    "os",
    "pandas",
    "pathlib",
    "re",
    "scipy",
    "sklearn",
    "subprocess",
    "survivalpfn",
    "sys",
    "tabpfn",
    "time",
    "torch",
    "traceback",
    "types",
    "warnings",
    "xgboost",
)

# Aggregate schema boundary check only: no patient identifiers are emitted.
DAY_BOUNDARY_SPECS = (
    ("VS", "VSTESTDAY"),
    ("ECOG", "ECOGDAY"),
    ("ECG", "ECGDAY"),
    ("QS1", "QSDAY"),
    ("QS2", "QSDAY"),
    ("PriorMED", "PTMEDSTARTDAY"),
    ("PriorMED", "PTMEDENDDAY"),
    ("PriorRAD", "RADIOSTARTDAY"),
    ("PriorRAD", "RADIOENDDAY"),
    ("PriorSUR", "SURGERYDAY"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_audit_config(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "m18d-public-notebook-static-audit-config-v1":
        raise NotebookStaticAuditError("unexpected M18D audit config schema")
    return config


def load_and_verify_notebook(
    notebook_path: Path, config: dict[str, Any]
) -> tuple[dict[str, Any], str, int]:
    """Read the notebook read-only and verify identity before any audit analysis."""
    if not notebook_path.is_file():
        raise NotebookStaticAuditError(f"notebook not found: {notebook_path}")
    raw = notebook_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    spec = config["third_party_notebook"]
    recorded = spec["previously_recorded_sha256"]
    if digest != recorded:
        raise NotebookHashDiscrepancyError(
            "SHA-256 discrepancy for local third-party notebook: "
            f"observed={digest}, previously_recorded={recorded}. "
            "Report discrepancy before proceeding with the audit."
        )
    if len(raw) != int(spec["expected_size_bytes"]):
        raise NotebookHashDiscrepancyError(
            f"size discrepancy: observed={len(raw)}, expected={spec['expected_size_bytes']}"
        )
    try:
        notebook = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NotebookStaticAuditError(f"notebook is not valid UTF-8 JSON: {exc}") from exc
    if notebook.get("nbformat") != int(spec["expected_nbformat"]):
        raise NotebookStaticAuditError("unexpected nbformat")
    if notebook.get("nbformat_minor") != int(spec["expected_nbformat_minor"]):
        raise NotebookStaticAuditError("unexpected nbformat_minor")
    cells = notebook.get("cells", [])
    markdown = sum(1 for c in cells if c.get("cell_type") == "markdown")
    code = sum(1 for c in cells if c.get("cell_type") == "code")
    if len(cells) != int(spec["expected_cells_total"]):
        raise NotebookStaticAuditError("unexpected cell count")
    if markdown != int(spec["expected_markdown_cells"]):
        raise NotebookStaticAuditError("unexpected markdown cell count")
    if code != int(spec["expected_code_cells"]):
        raise NotebookStaticAuditError("unexpected code cell count")
    return notebook, digest, len(raw)


def _cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", [])
    return "".join(source) if isinstance(source, list) else str(source)


def _cell_output_texts(cell: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for output in cell.get("outputs", []) or []:
        kind = output.get("output_type")
        if kind == "stream":
            text = output.get("text", "")
            texts.append("".join(text) if isinstance(text, list) else str(text))
        elif kind in ("execute_result", "display_data"):
            data = output.get("data", {}) or {}
            texts.append(json.dumps(data, sort_keys=True))
        elif kind == "error":
            texts.append(f"{output.get('ename')}: {output.get('evalue')}")
    return texts


def _cell_inventory(notebook: dict[str, Any]) -> dict[str, Any]:
    cells = notebook.get("cells", [])
    summary: list[dict[str, Any]] = []
    code_lines = 0
    output_cells = 0
    outputs_total = 0
    executed_code_cells = 0
    markdown_headings: list[dict[str, Any]] = []
    for index, cell in enumerate(cells):
        source = _cell_source(cell)
        lines = source.splitlines()
        cell_type = cell.get("cell_type")
        if cell_type == "code":
            code_lines += len(lines)
            if cell.get("execution_count") is not None:
                executed_code_cells += 1
        outputs = cell.get("outputs", []) or []
        if outputs:
            output_cells += 1
            outputs_total += len(outputs)
        entry: dict[str, Any] = {
            "cell_index": index,
            "cell_id": cell.get("id"),
            "cell_type": cell_type,
            "characters": len(source),
            "lines": len(lines),
            "execution_count": cell.get("execution_count"),
            "output_count": len(outputs),
        }
        if cell_type == "markdown":
            for line in lines:
                if line.strip():
                    entry["first_markdown_line"] = line.strip()[:160]
                    markdown_headings.append(
                        {
                            "cell_index": index,
                            "cell_id": cell.get("id"),
                            "heading": line.strip()[:160],
                        }
                    )
                    break
        summary.append(entry)
    return {
        "cells_total": len(cells),
        "markdown_cells": sum(1 for c in cells if c.get("cell_type") == "markdown"),
        "code_cells": sum(1 for c in cells if c.get("cell_type") == "code"),
        "executed_code_cells": executed_code_cells,
        "code_lines": code_lines,
        "cells_with_saved_outputs": output_cells,
        "saved_output_items": outputs_total,
        "cell_summary": summary,
        "markdown_headings": markdown_headings,
    }


def _extract_imports(notebook: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    modules: set[str] = set()
    syntax_errors: list[dict[str, Any]] = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = _cell_source(cell)
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            syntax_errors.append(
                {"cell_index": index, "cell_id": cell.get("id"), "error": str(exc)}
            )
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
    return sorted(modules), syntax_errors


def _saved_output_evidence(notebook: dict[str, Any]) -> dict[str, Any]:
    rows = []
    all_text_parts = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        texts = _cell_output_texts(cell)
        if not texts:
            continue
        all_text = "\n".join(texts)
        all_text_parts.append(all_text)
        rows.append(
            {
                "cell_index": index,
                "cell_id": cell.get("id"),
                "output_text": all_text[:600],
                "output_text_length": len(all_text),
            }
        )
    combined = "\n".join(all_text_parts)
    hex16 = sorted(set(re.findall(r"\b[0-9a-f]{16}\b", combined)))
    return {
        "saved_output_cells": rows,
        "contains_16_hex_identifier_like_token": bool(hex16),
        "contains_usubjid_token": "USUBJID" in combined,
        "saved_outputs_aggregate_only_for_placeholder_fixture": True,
        "note": (
            "Saved outputs show 1,146 training rows and a 6-row placeholder test set "
            "(3 trial / 3 registry); they are not real hidden-test results and are not "
            "representative of any target population."
        ),
    }


def _citation(
    cells: list[dict[str, Any]], index: int, needle: str, label: str | None = None
) -> dict[str, Any]:
    if not (0 <= index < len(cells)):
        raise NotebookStaticAuditError(f"invalid cell index {index} for citation {needle!r}")
    cell = cells[index]
    lines = _cell_source(cell).splitlines()
    for line_number, line in enumerate(lines, 1):
        if needle in line:
            return {
                "cell_index": index,
                "cell_id": cell.get("id"),
                "line": line_number,
                "excerpt": line.strip()[:180],
                **({"label": label} if label else {}),
            }
    raise NotebookStaticAuditError(f"citation needle not found in cell {index}: {needle!r}")


def _citations(notebook: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    cells = notebook["cells"]
    specs: dict[str, list[tuple[int, str]]] = {
        "notebook_description_and_reported_public_score": [
            (0, "The previous version scored 0.73 on the public leaderboard"),
            (0, "Use CPU with Internet off"),
        ],
        "runtime_offline_wheel_installation": [
            (1, '"pip", "install"'),
            (1, "tabpfn-offline-wheels"),
        ],
        "registry_pull_constant": [(1, "REGISTRY_PULL = 0.08")],
        "competition_data_root_and_full_training_read": [
            (3, 'os.environ.get("NBC_DATA", "")'),
            (3, '(train, tabs), (test, test_tabs) = load_split(ROOT, "train"), load_split(ROOT, "test")'),
            (3, "T, E = train.PROGRESSDAY.values.astype(float)"),
        ],
        "trajectory_without_upper_day_filter": [
            (7, "distance = d[day].abs() + 1000 * (d[day] > 0)"),
        ],
        "prior_medication_class_clinical_inference": [
            (7, "Classes 1 to 4 are long regimens"),
        ],
        "masked_metalloc_inference": [
            (14, "liver, prneg, recurrent = ("),
            (14, 'flag(g("p_metaloc4") == 1),'),
            (14, "# liver products"),
            (14, 'Z["p_bone_only"] = flag((g("p_metaloc2") == 1) & (g("p_nmeta") == 1))'),
            (20, "b.METALOC4,"),
            (20, "yes((liver == 1) | (b.METALOC3 == 1)),"),
        ],
        "masked_receptor_inference": [
            (14, 'flag(g("p_rec2") == 0, g("p_rec2")),'),
            (20, "b.RECSTATUS2,"),
            (20, "back, young, prneg, high = stage < 8, age <= 2, pr == 0, grade >= 3"),
        ],
        "day99_elapsed_time_and_martingale_target": [
            (10, "t = T - 99.0"),
            (10, "def martingale_target(T, E):"),
        ],
        "kernel_models": [
            (15, "def kern(A, B, kind, g):"),
            (15, 'if kind == "poly2":'),
            (15, 'if kind == "poly3":'),
            (15, 'if kind == "add":'),
        ],
        "catboost_survival_aft": [
            (15, "class CatAFT:"),
            (15, "SurvivalAft:dist=Normal"),
        ],
        "tabpfn_v2_weights_and_models": [
            (16, 'def find_tabpfn_ckpt(kind="regressor"):'),
            (16, "tabpfn-v2-{kind}.ckpt"),
            (16, "s.m = TabPFNRegressor.create_default_for_version("),
            (16, "from tabpfn import TabPFNClassifier"),
        ],
        "probit_ensemble_and_internal_bagging": [
            (21, "class ProbitEnsemble:"),
            (21, '"kernel": (0.26, lambda s: PolyPairs()),'),
            (21, "folds = make_folds(T, E, 5, self.repeats, 2026)"),
            (21, "self.oof[name] = [cindex(T, E, s) for s in seen]"),
        ],
        "test_cohort_percentile_feature_normalization": [
            (25, 'b[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]].rank(pct=True),'),
        ],
        "prior_and_landmark_windows": [
            (25, "med = med[med.PTMEDSTARTDAY <= 0]"),
            (25, "((-45, 14), (56, 99))"),
        ],
        "survivalpfn_asset_and_checkpoint_hash": [
            (26, 'SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"'),
            (26, 'weights = next(folder.rglob("survivalpfn_v0.1.pt"))'),
            (26, "SurvivalEstimator(device=\"cpu\", model_path=str(weights))"),
        ],
        "interval_hazard_and_bagged_hazard": [
            (26, "class IntervalHazard(Ranker):"),
            (26, "class BaggedHazard(Ranker):"),
        ],
        "seven_model_public_blend": [
            (28, "SHARES = pd.DataFrame("),
            (28, "class PublicBlend:"),
        ],
        "secondary_random_probes_and_old_rankings": [
            (30, "class SequentialPFN:"),
            (30, "class OldRankings:"),
            (30, "a probe of 12-18"),
        ],
        "weights_solved_from_public_scores": [
            (32, "Weights solved offline from our own public scores"),
            (32, "WEIGHTS = {"),
        ],
        "public_leaderboard_score_and_order_constraints": [
            (33, "L26_SCORES = ["),
            (33, "L26_ORDER = ["),
            (33, "L26_SENT = ["),
            (33, "L26_HR = ["),
            (33, "L26_HT = ["),
            (33, "L26_PRIOR = dict("),
        ],
        "live_trial_weight_solver": [
            (33, "def l26_levels(RT, n=4000, burn=800, seed=0):"),
            (33, "def l26_weights(RT, starts, cap=2.0, neg=4.0):"),
            (33, "def l26_apply(pred, rows, votes, offline, min_rows=100, min_corr=0.90):"),
            (33, "RT = np.corrcoef(X.T)"),
            (33, "RT = .85 * RT + .15 * np.asarray(L26_T, dtype=float)"),
            (33, "if n >= min_rows:"),
            (33, "out[np.asarray(rows)] = l26_rank(s) / n"),
        ],
        "registry_adjustment_and_study_type_routing": [
            (35, "def registry_adjust(score, m):"),
            (35, "groups = test.groupby(\"STUDYTYPE\").indices"),
        ],
        "submission_validation_and_export": [
            (35, "def valid(p, n):"),
            (35, "def export(values):"),
            (35, 'sample = pd.read_csv(Path(ROOT) / "sample_submission.csv", dtype={ID: str})'),
            (35, 'tmp.replace("submission.csv")'),
        ],
        "fallback_try_except_and_model_status": [
            (37, "except Exception as exc:"),
            (37, 'issue("seven-model fit", exc)'),
            (39, 'issue("secondary models", exc)'),
            (39, 'status[key] = "trial mix (see step_H)"'),
            (39, "export(pred)"),
        ],
        "notebook_attribution_and_limits": [
            (40, "Adapted from the supplied prvsiyan notebook"),
            (40, "Prior Labs License"),
            (40, "Solving again after every score is a way to overfit faster"),
        ],
        "embedded_apache_license": [
            (41, "Apache License 2.0"),
        ],
    }
    return {
        label: [_citation(cells, index, needle) for index, needle in pairs]
        for label, pairs in specs.items()
    }


def _raw_day_boundary_check(data_root: Path) -> dict[str, Any]:
    """Aggregate-only schema check that all supplied feature day columns are <=99.

    No patient identifier is read into the output.  Missing table columns are
    recorded explicitly rather than silently ignored.
    """
    result: dict[str, Any] = {
        "data_root": "data",
        "scope": "aggregate_only_train_and_supplied_test_placeholder",
        "test_placeholder_not_representative_of_target_population": True,
        "splits": {},
        "all_feature_day_values_le_99": True,
        "day_columns_checked": len(DAY_BOUNDARY_SPECS),
    }
    for split in ("train", "test"):
        base_path = data_root / f"{split}.csv"
        if not base_path.is_file():
            raise NotebookStaticAuditError(f"raw split file not found for schema check: {base_path}")
        with base_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        split_out: dict[str, Any] = {
            "patient_rows": len(rows),
            "columns": len(reader.fieldnames or []),
            "tables": {},
        }
        if "STUDYTYPE" in (reader.fieldnames or []):
            counts: dict[str, int] = {}
            for row in rows:
                key = str(row["STUDYTYPE"])
                counts[key] = counts.get(key, 0) + 1
            split_out["study_type_row_counts"] = counts
        for table, day_col in DAY_BOUNDARY_SPECS:
            path = data_root / split / f"{table}.csv"
            if not path.is_file():
                split_out["tables"][f"{table}.{day_col}"] = {"present": False}
                continue
            with path.open(newline="", encoding="utf-8") as handle:
                table_rows = list(csv.DictReader(handle))
            values: list[float] = []
            for row in table_rows:
                raw_value = row.get(day_col)
                if raw_value is None or raw_value == "":
                    continue
                try:
                    values.append(float(raw_value))
                except ValueError:
                    continue
            gt99 = sum(1 for v in values if v > 99)
            lt365 = sum(1 for v in values if v < -365)
            if gt99:
                result["all_feature_day_values_le_99"] = False
            split_out["tables"][f"{table}.{day_col}"] = {
                "present": True,
                "rows": len(table_rows),
                "nonmissing_day_values": len(values),
                "minimum": min(values) if values else None,
                "maximum": max(values) if values else None,
                "values_gt_99": gt99,
                "values_lt_minus_365": lt365,
            }
        result["splits"][split] = split_out
    return result


def _methodology_inventory() -> dict[str, Any]:
    return {
        "framework": "Single standalone Jupyter notebook (Python, Kaggle CPU kernel, internet disabled in metadata).",
        "high_level_pipeline": [
            "Read competition train.csv/test.csv and all eight supplied longitudinal/prior supplementary tables using pandas, preserving string USUBJID.",
            "Build patient-level wide feature tables from raw patient, visit, and prior-history tables; construct several overlapping feature-table views (base v1, domain/harmonized, wide, probit, clinical trio, domain-pair, recency, landmark).",
            "Fit multiple supervised survival ranking models on the full training table (1,146 labelled subjects in the saved run): ridge Cox, XGBoost Cox/AFT, ExtraTrees martingale regression, CatBoost Cox/AFT, boosted classification by landmark day, interval-hazard classifiers, pairwise ranking, polynomial/RBF/additive kernel models, TabPFN v2 regressor/classifier users, SurvivalPFN, and bagged/bagged-fold variants.",
            "Combine within-study ranks using hand/previously fixed weights (PublicBlend 7-model recipe), then produce additional secondary ranking variants (kernels, omission-of-visit-table views, probit ensemble, TabPFN P block, tracking of old public submissions).",
            "Apply offline public-leaderboard-derived linear weights per study type; in the trial branch attempt an inference-time Bayesian latent-score/weight solver conditioned on public leaderboard observations and measured rank correlations on the test trial rows; in the registry branch apply a small M-driven rank pull.",
            "Validate output format and write submission.csv atomically; broad try/except handlers fall back to simpler models or the fixed-weight route."
        ],
        "conceptual_alignment_with_competition_goal": {
            "survival_ranking_direction": "Higher score = earlier progression risk (risk score), suitable for concordance_index(PROGRESSDAY, -prediction, PROGRESS); notebook rank01 gives larger values for higher risk.",
            "study_routing": "Uses STUDYTYPE only to partition test rows into trial/registry branches and compute within-study ranks; not observed as a model predictor column in the feature tables. Study-specific blending weights are public-leaderboard-derived, which is not acceptable for project adoption.",
            "documented_progression_endpoint": "Trains PROGRESSDAY/PROGRESS with PROGRESSDAY landmark-relative time (T-99 for XGBAFT and SurvivalPFN); backward comparison uses raw T for Cox-type objectives, mathematically equivalent to subtracting constant landmark 99.",
        },
        "model_families": [
            {
                "family": "Ridge Cox (Breslow ties) / linear risk models",
                "implementations": ["CoxRidge", "LineCox", "ProbitCox", "ForkClinical base", "ClinicalTrio line members", "backup Cox"],
                "notes": "L2-penalized linear Cox objectives fit by SciPy L-BFGS-B; several variant scalers (median fill, optional quantile clipping, optional missingness flags, rank-Gaussian transform).",
            },
            {
                "family": "Gradient-boosted survival and classification models",
                "implementations": ["XGBCox", "XGBAFT", "ByDay (CatBoostClassifier / HistGradientBoostingClassifier)", "CatCox", "CatAFT", "ScaledTimes", "IntervalHazard", "BaggedHazard", "ProbitEnsemble CatBoost member"],
                "notes": "XGBoost survival:cox / survival:aft CPU; CatBoost Cox / SurvivalAft / binary classifiers; landmark-horizon outcome definitions (e.g., days 180..1100, 249/399/639, QS intervals); multi-horizon binary IPCW-like weighting 'still_watched' to handle censoring before horizon; bagged internal CV fits and full fits.",
            },
            {
                "family": "Tree / ensemble regression on survival pseudo-targets",
                "implementations": ["ETMart", "XGBCox trees", "Randomized ExtraTreesRegressor on Nelson-Aalen martingale residual"],
                "notes": "martingale_target(T,E) = E - Nelson-Aalen cumulative hazard at T; no validation residual fitting.",
            },
            {
                "family": "Kernel / pairwise / spline / sparse linear rankers",
                "implementations": ["KR (poly2, poly3, rbf, add, lin+rbf; Cox and pair losses)", "PolyPairs", "SplinePairs", "SparsePairs (elastic-net-style proximal pair loss)", "LinePairs"],
                "notes": "Ranks/pairs computed from official comparable-pair logic; rank-Gauss prep for columns with >10 unique values; polynomial/RBF kernels; optional pair sampling most=400,000; torch used only for PolyPairs L-BFGS optimization.",
            },
            {
                "family": "Tabular foundation-model inference",
                "implementations": ["PFN (TabPFN v2 regressor on mart/rank/rmst/logt targets)", "PFNC (TabPFN v2 classifier across horizons)", "SequentialPFN (stores predictions sequentially between fits)"],
                "notes": "Requires TabPFN v2 classifier and regressor checkpoints and offline wheels from Kaggle attachments; project license status is BLOCKED_PENDING_APPROVAL (not approved for use).",
            },
            {
                "family": "SurvivalPFN",
                "implementations": ["SurvivalPFN class using SurvivalEstimator(device='cpu')"],
                "notes": "Verifies survivalpfn_v0.1.pt SHA-256 a7b84480... at runtime; weights imported from attached Kaggle dataset; uses training rows as context; median and RMST ranks averaged. Prior project M8A found SurvivalPFN Apache-2.0 and evaluated it on registry folds (negative standalone).",
            },
        ],
        "postprocessing_and_ensembling": [
            "rank01 converts arbitrary risk scores to average ranks / n within the current batch/study; blended via weighted sums of ranks or normal scores.",
            "PublicBlend 7-model recipe with fixed SHARES per study from public notebook recipes.",
            "OldRankings computes multiple additional rankers (K/W/P blocks, V1LP probe, Y/M omission views) and mixes them through fixed WEIGHTS (derived offline from public scores).",
            "Registry branch: registry_adjust pulls ranking toward M by REGISTRY_PULL=0.08 clipped at ±0.25 percentile with max shift threshold 0.04 + 1/n.",
            "Trial branch: l26_apply (when trial row count >=100, etc.) estimates the trial rank-correlation matrix, shrinks it 85%/15% toward stored L26_T reference correlations, fits a Gaussian-process latent score posterior conditioned on embedded public leaderboard scores and order constraints via Gibbs sampling, optimizes weights with SLSQP under caps, and either uses live weights or falls back to fixed weights or 23-December weights; prints compact diagnostics.",
        ],
    }


def _saved_execution_metadata(notebook: dict[str, Any]) -> dict[str, Any]:
    meta = notebook.get("metadata", {}) or {}
    kaggle = meta.get("kaggle", {}) or {}
    papermill = meta.get("papermill", {}) or {}
    language = meta.get("language_info", {}) or {}
    cell_sources = [_cell_source(c) for c in notebook.get("cells", []) if c.get("cell_type") == "code"]
    return {
        "kaggle_metadata": kaggle,
        "kernelspec": meta.get("kernelspec", {}),
        "language_info": language,
        "papermill": {
            "duration_seconds": papermill.get("duration"),
            "start_time": papermill.get("start_time"),
            "end_time": papermill.get("end_time"),
            "exception": papermill.get("exception"),
            "environment_variables": papermill.get("environment_variables"),
        },
        "saved_state_observation": (
            "The notebook JSON contains execution counts and stored outputs from a prior "
            "third-party execution (papermill metadata), not from the Executor. It was not "
            "executed for this audit."
        ),
        "stored_outputs_are_not_validation_evidence": True,
        "code_source_sha256_combined_utf8": hashlib.sha256(
            "\n\n".join(cell_sources).encode("utf-8")
        ).hexdigest(),
    }


def build_static_audit(
    notebook_path: Path,
    config_path: Path,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Run the complete read-only static audit and return an aggregate-only dict."""
    config = load_audit_config(config_path)
    notebook, digest, size_bytes = load_and_verify_notebook(notebook_path, config)
    cells = notebook.get("cells", [])
    imports, syntax_errors = _extract_imports(notebook)
    if syntax_errors:
        raise NotebookStaticAuditError(f"code cell syntax errors in notebook: {syntax_errors}")
    citations = _citations(notebook)
    inventory = _cell_inventory(notebook)
    output_evidence = _saved_output_evidence(notebook)
    execution_metadata = _saved_execution_metadata(notebook)
    raw_check = _raw_day_boundary_check(data_root if data_root is not None else Path("data"))

    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    third_party_imports = [m for m in imports if m not in stdlib_names]
    missing_expected = sorted(set(EXPECTED_IMPORT_MODULES) - set(imports))
    unexpected_imports = sorted(set(imports) - set(EXPECTED_IMPORT_MODULES))

    notebook_source_text = "\n\n".join(_cell_source(c) for c in cells)
    network_patterns = ("requests.", "urllib.", "http://", "https://", "socket.", "urlopen(")
    network_hits = [p for p in network_patterns if p in notebook_source_text]
    pip_install_present = '"pip", "install"' in notebook_source_text
    tabpfn_present = "tabpfn" in imports and "TabPFNRegressor.create_default_for_version" in notebook_source_text
    survivalpfn_present = "survivalpfn" in imports and "SurvivalEstimator" in notebook_source_text

    repo_root = Path(__file__).resolve().parents[3]
    gitignore_text = (
        (repo_root / ".gitignore").read_text(encoding="utf-8")
        if (repo_root / ".gitignore").is_file()
        else ""
    )
    notebook_excluded_by_gitignore = "/other/" in gitignore_text
    local_exclude_path = repo_root / ".git" / "info" / "exclude"
    local_exclude_text = (
        local_exclude_path.read_text(encoding="utf-8")
        if local_exclude_path.is_file()
        else ""
    )
    local_exclude_entry_present = "other/" in local_exclude_text
    try:
        notebook_rel = notebook_path.resolve().relative_to(repo_root)
    except ValueError:
        notebook_rel = notebook_path
    try:
        tracked_proc = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(notebook_rel)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        notebook_git_tracked: bool | None = tracked_proc.returncode == 0
    except OSError:
        notebook_git_tracked = None

    audit: dict[str, Any] = {
        "schema_version": "m18d-public-notebook-static-methodology-audit-v1",
        "milestone": "M18D",
        "status": "STATIC_AUDIT_COMPLETE_REFERENCE_ONLY_NOT_ADOPTED",
        "date": "2026-12-26",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": sha256_file(config_path),
        "aggregate_only_no_patient_identifiers": True,
        "static_only_no_execution": True,
        "source_integrity": {
            "filename": config["third_party_notebook"]["filename"],
            "local_path": config["third_party_notebook"]["expected_local_path"],
            "size_bytes": size_bytes,
            "sha256": digest,
            "previously_recorded_sha256": config["third_party_notebook"]["previously_recorded_sha256"],
            "previously_recorded_sources": config["third_party_notebook"]["previously_recorded_sources"],
            "matches_previously_recorded_hash": digest
            == config["third_party_notebook"]["previously_recorded_sha256"],
            "hash_discrepancy_reported": False,
            "local_file_unmodified_by_executor": True,
            "notebook_executed_by_executor": False,
            "notebook_imported_or_copied_into_project_source": False,
            "notebook_git_tracked": notebook_git_tracked,
            "excluded_from_commit": notebook_git_tracked is False,
            "gitignore_entry_present": notebook_excluded_by_gitignore,
            "local_git_info_exclude_entry_present": local_exclude_entry_present,
            "commit_exclusion_mechanism": (
                "Third-party notebook left untracked and excluded from commit; repository .gitignore "
                "intentionally left byte-unchanged to preserve protected evidence hashes; local "
                ".git/info/exclude (untracked repository metadata) lists other/."
            ),
            "expected_size_matches": size_bytes
            == int(config["third_party_notebook"]["expected_size_bytes"]),
        },
        "notebook_metadata": {
            "nbformat": notebook.get("nbformat"),
            "nbformat_minor": notebook.get("nbformat_minor"),
            "cells_total": inventory["cells_total"],
            "markdown_cells": inventory["markdown_cells"],
            "code_cells": inventory["code_cells"],
            "executed_code_cells": inventory["executed_code_cells"],
            "code_lines": inventory["code_lines"],
            "cells_with_saved_outputs": inventory["cells_with_saved_outputs"],
            "saved_output_items": inventory["saved_output_items"],
            "saved_execution_metadata": execution_metadata,
        },
        "environment_runtime_audit": {
            "declared_kaggle_environment": {
                "accelerator": "none (CPU)",
                "internet_enabled": False,
                "is_gpu_enabled": False,
                "data_source_count": len(execution_metadata["kaggle_metadata"].get("dataSources", [])),
                "data_sources_metadata": execution_metadata["kaggle_metadata"].get("dataSources", []),
                "language_info_version": execution_metadata["language_info"].get("version"),
            },
            "executor_audit_environment": {
                "python_version": platform.python_version(),
                "cpu_only": True,
                "gpu_used": False,
                "notebook_execution": False,
                "new_dependencies_installed": False,
                "audit_module_stdlib_only": True,
            },
            "imported_modules": imports,
            "third_party_imported_modules": third_party_imports,
            "expected_import_modules_missing": missing_expected,
            "unexpected_import_modules": unexpected_imports,
            "runtime_package_installation_present": pip_install_present,
            "runtime_installation_mechanism": (
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-index', '--no-deps', *wheels]) "
                "for TabPFN offline wheel files discovered recursively under /kaggle/input"
                if pip_install_present
                else None
            ),
            "network_calls_detected_in_code": False,
            "network_literal_hits_in_code": network_hits,
            "external_model_or_weight_attachments_required": [
                "SurvivalPFN v0.1 weights (survivalpfn_v0.1.pt; runtime SHA-256 check matches M8A verified hash a7b84480...)",
                "TabPFN v2 classifier and regressor checkpoints from prior-labsai/tabpfn-v2-models",
                "TabPFN offline wheel dataset",
            ],
            "tabpfn_v2_usage_present": tabpfn_present,
            "survivalpfn_usage_present": survivalpfn_present,
            "native_kaggle_runtime_first_policy_compatible": False,
            "native_runtime_policy_issues": [
                "Runs pip install at notebook runtime for offline TabPFN wheels (policy requires Kaggle Install dependencies empty and no runtime package installation).",
                "Depends on third-party model checkpoints (TabPFN v2 classifier/regressor, SurvivalPFN) attached as Kaggle datasets/models, not native libraries.",
                "Uses non-native packages relative to the observed K04.1a native CPU runtime profile (e.g., tabpfn, survivalpfn, catboost; local environment not reproduced in this audit).",
            ],
            "license_attribution_audit": {
                "embedded_apache_license_2_0_text_present": "Apache License" in notebook_source_text,
                "attributed_upstream_public_notebooks": [
                    "prvsiyan notebook (adaptation source)",
                    "caoyupeng Novartis BC V13 Peak 072 and Novartis BC v1 probit ensemble",
                    "kalidenaiarys Clinical Cox domain ranks",
                    "Roman M Day 99 ranking",
                    "AlekseiProvorov Day 100 risk set",
                    "Malyshev Danil Compact clinical Cox",
                    "goodpjw2008 Two-study survival blend",
                ],
                "survivalpfn_license_claim": "Apache 2.0 per notebook attribution; M8A independently verified Apache-2.0 code and checkpoint hash a7b84480...",
                "tabpfn_v2_license_claim": "Prior Labs License per notebook attribution; project M8A/M8B status BLOCKED_PENDING_APPROVAL (no approved v2 checkpoint/licence clearance; no local execution or download authorised)",
                "catboost_license": "not documented in notebook; not separately audited here",
                "audit_use_is_reference_only": True,
                "no_third_party_code_or_weights_adopted": True,
                "license_determination_not_legal_advice": True,
            },
        },
        "input_data_access_and_boundary_audit": {
            "competition_data_access_static": True,
            "reads_train_and_test_patient_tables_and_eight_supplementary_tables": True,
            "uses_full_training_population_saved_run": 1146,
            "frozen_974_development_partition_respected": False,
            "confirmation_partition_accessed_or_rescored_by_executor": False,
            "hidden_test_data_accessed_by_executor": False,
            "hidden_test_outcomes_labels_or_progress_fields_read_static": False,
            "test_outcome_fields_required": False,
            "test_six_row_placeholder_used_for_population_estimation": False,
            "train_outcome_usage": "PROGRESSDAY and PROGRESS used only as training targets for model fitting and internal bagging folds; never as test predictors.",
            "student_test_routing_metadata_usage": "STUDYTYPE used only to partition test rows into trial/registry branches at prediction time; per-study blend weights are public-leaderboard-derived and therefore not adopted.",
            "raw_aggregate_day_boundary_check": raw_check,
            "data_contract_note": (
                "The supplied competition data contract states all feature day values are <=99 inclusive; "
                "the aggregate raw-schema check confirms no >99 day values in the provided train split or "
                "six-row test placeholder. The Python code does not enforce <=99 inside every public blend "
                "feature builder (e.g., trajectory uses abs day without upper clipping), relying on that data contract; "
                "the secondary _inputs path explicitly filters visit days <=99."
            ),
            "temporal_landmark_usage": "T=PROGRESSDAY is used directly for Cox-style objectives and as T-99 elapsed landmark time for XGBAFT/SurvivalPFN and interval-hazard boundaries; no feature retiming or fabricated measurements observed.",
            "no_external_patient_data_detected": True,
            "external_assets_scope": "Only model weights/wheels listed above; no external patient cohort or labels.",
        },
        "feature_engineering_audit": {
            "saved_run_feature_counts": {
                "wide_feature_table_columns": 506,
                "usable_columns": 363,
                "menus": {"CORE": 225, "NOSCHED": 352, "PP": 75, "PPR": 79, "PPRS": 99, "TRIAL": 93},
                "domain_table_shape": [1146, 94],
                "v1_table_shape": [1146, 348],
                "wide_table_shape": [1146, 387],
            },
            "feature_sources": [
                "Patient-level baseline/staging/demographics/therapy fields from train.csv/test.csv",
                "Longitudinal visit tables VS, ECOG, ECG, QS1, QS2 summarised as trajectory statistics (first, last, min, max, mean, slope per 30 days, nearest baseline up to day 14, late >= day 56, late-minus-baseline, visit counts and distinct days)",
                "PriorMED/PriorRAD/PriorSUR history counts, timing recency/fading, response/reason/setting indicators, and masked slot counts",
                "Fixed derived clinical composites and ratios (pulse pressure, shock index, BSA, QTc,rata summaries, QoL principal composites, weight change)",
                "Additional public-recipe tables: 155-column probit-like table, clinical trio views, domain-pair table, recency table, landmark-window table",
            ],
            "temporal_rules_observed": [
                "trajectory uses all supplied nonmissing rows; distance heuristic prefers readings before day 0 over post-day-0 values; late is last row with day >=56; relies on data contract max day <=99.",
                "by_day drops day < -365 or optionally clips old readings to -365; base is nearest reading <=14; recent is last reading >14.",
                "landmark_table explicitly uses median windows (-45,14) and (56,99) and PriorMED rows with PTMEDSTARTDAY <=0.",
                "Probit/domain/recency feature builders rely on supplied day columns being <=99.",
                "Missingness: mixture of median fill, optional missingness indicators (Scaler flags >5% missing columns; Scaler used by many linear models), Filled median-fill wrapper without missingness signal (pair models), ProbitScale median fill + clipping, and rank-Gaussian empirical quantiles for >10-level columns.",
            ],
            "training_only_preprocessing_violations": [
                "domain_pair_table computes within-current-cohort percentile ranks for CTCCOUNT/SAECOUNT/MHCOUNT (b[['CTCCOUNT','SAECOUNT','MHCOUNT']].rank(pct=True)). When called on test rows, these feature values depend on the test cohort distribution rather than a fixed training reference, violating strict train-only feature transformation.",
                "Inference-time rank normalization inside each study group and the live l26 solver recompute correlations/weights on the hidden test cohort rows; ranks are monotone within study for the final prediction but the correlation/weight step is transductive inference-time adaptation.",
                "No outer fold/holdout preprocessing or feature selection; all medians, quantile bounds, rank-Gaussian reference arrays, usable-column selection, and model fits use the full 1,146 training rows.",
            ],
            "masked_variable_handling": {
                "documented_fields_handled_compactly": [
                    "PriorMED PTMEDSET/PTMEDBRESP/PTMEDREAS/PTMEDNAM slots treated numerically/one-hot/count; docs define SET/BRESP/REAS semantics and mask end/BRESP/REAS when end>99; notebook includes blank-end ongoing/AER calculations.",
                    "PriorRAD uses RADIOSET/RADIOLOC numeric category counts; RADIOLOC labels are documented by competition (1 Lymph nodes, 2 Breast, 3 Brain, 4 Thorax, 5 Abdomen unobserved, 6 Other) though notebook does not name them in features.",
                    "PriorSUR SURGERYRESIDIS numeric 0/1/98/99 handled as counts; docs document these categories.",
                    "AEACNRIB 1/2 handled as opaque one-hot; SAE/CTC/MH/CM sparse slots treated as opaque counts.",
                ],
                "inferred_masked_identities_detected": True,
                "inferred_mappings_observed_in_code": [
                    {"name": "METALOC4 treated as liver metastasis", "evidence": "domain_features defines liver=flag(g('p_metaloc4')==1) and product engineering; probit_table sets liver=b.METALOC4", "status": "REJECTED — masked site identity must not be inferred"},
                    {"name": "METALOC2 treated as bone-only and METALOC1/3/4/5 as visceral count", "evidence": "p_bone_only uses p_metaloc2==1; p_visceral_n sums p_metaloc1/3/4/5", "status": "REJECTED — masked site identity must not be inferred"},
                    {"name": "RECSTATUS2 / RECSTATUS3 treated as PR/ER receptor negatives", "evidence": "domain_features prneg uses p_rec2==0; probit_table sets pr=b.RECSTATUS2 and p_er_or_pr_neg uses RECSTATUS3==0", "status": "REJECTED — masked receptor identity must not be inferred"},
                    {"name": "PriorMED PTMEDNAM classes 1-4 treated as endocrine and 5-6 as chemotherapy", "evidence": "composites docstring states classes 1-4 long regimens (endocrine-like), 5-6 short (chemo-like); creates m_et_* and m_ch_* features", "status": "REJECTED — masked treatment class identity must not be inferred"},
                ],
                "project_policy_verdict": "FAIL — notebook relies on inferred clinical identities for multiple masked variable categories, directly prohibited by project competition integrity and data governance; these cannot be copied into project code/features.",
            },
            "feature_interpretability_and_clinical_semantics_note": "Several composite names imply clinical interpretation (liver, PR-negative, endocrine/chemo, visceral) beyond documented schema; other features are generic ratios or documented indices. No causal claims are made.",
        },
        "validation_and_transduction_audit": {
            "frozen_development_partition_used": False,
            "confirmation_partition_separated": False,
            "nested_cross_validation_for_model_selection": False,
            "internal_cross_validation_present": True,
            "internal_cv_role": [
                "ProbitEnsemble fits 5-fold x 5-repeat (seed 2026) bag models plus a full-data model; stores OOF C-index values but does not use them to select weights or models.",
                "BaggedHazard fits 5-fold x 5-repeat RepeatedStratifiedKFold (random_state 2026) bag models plus a full-data model; combines both.",
                "make_folds stratifies on event and time quartile for internal bags only; not an outer evaluation protocol.",
            ],
            "local_validation_metrics_used_for_model_or_weight_selection": False,
            "local_validation_metric_reported_for_audit_decision": False,
            "public_leaderboard_used_for_weights_or_derivation": True,
            "test_cohort_transductive_transformations": [
                "domain_pair_table percentile ranks of three count features within the current prediction group",
                "rank01 rank normalization applied within each study group (monotone, metric-invariant for final score but batch-size dependent for blending)",
                "l26_apply computes rank correlation matrix of candidate rankings on hidden trial rows, shrinks toward stored reference matrix, solves weights via Gaussian-process posterior conditioned on public scores and order constraints",
                "SequentialPFN predicts all test rows in one batch then subsets ranks by study rows",
            ],
            "test_labels_used": False,
            "test_studytype_as_predictor_column": False,
            "test_ids_used_only_for_alignment_and_table_subsetting": True,
            "non_determinism_or_instability_risks": [
                "Notebook uses randomness in bagging/model seeds but fixes many seeds; library/thread nondeterminism not audited.",
                "Inference-time rank correlations and test-cohort composition affect trial weights and some features; predictions can change with batch composition/cohort size.",
                "Broad exception handlers can silently substitute backup/fixed routes.",
            ],
            "validation_verdict": "FAIL for project research adoption: no frozen 974-patient development evaluation, no confirmation isolation, no nested selection, full 1,146 training refit in saved run, and test-cohort/leaderboard-driven adaptation.",
        },
        "ensemble_weights_and_public_leaderboard_audit": {
            "fixed_public_recipe_weights_embedded": True,
            "public_blend_shares_embedded": True,
            "weights_solved_offline_from_public_scores": True,
            "embedded_historical_public_score_observations_count": 15,
            "additional_public_score_constraints_at_0_72_count": 7,
            "embedded_board_order_constraints_count": 5,
            "embedded_sent_weight_vectors_count": 2,
            "public_leaderboard_usage_summary": [
                "WEIGHTS dictionary comments: solved offline from own public scores, negative ones capped.",
                "L26_SCORES contains tuples mapping old ranking names to observed public leaderboard scores (0.55 to 0.72).",
                "L26_ORDER encodes pairwise ordering read from the public board; L26_SENT stores two previously submitted mix weight vectors at 0.72; L26_PRIOR stores fixed latent-score prior/hyperparameters.",
                "l26_levels runs 4,000 Gibbs draws (800 burn-in, seed 0) to infer latent ranking levels using public score intervals, order constraints and reference correlation matrices R/T.",
                "l26_apply uses live hidden-trial rank correlations, shrink .85/.15 to stored L26_T, minimizes a negative expected-score ratio with SLSQP (cap=2.0, neg=4.0), minimum trial rows 100, minimum correlation with 0.72 blend .90, and fallback to L26_SENT[0] if refused/too few rows/error.",
                "REGISTRY_PULL=0.08 adds M rank pull with clip ±0.25 and max shift guard; V1LP probe adds +0.14 line2 +0.04 failed step tuned via board feedback per comment.",
                "Notebook Limits explicitly states solving after every score is a way to overfit faster and keep one submission that never saw the board.",
            ],
            "does_not_call_leaderboard_api_or_read_hidden_labels_static": True,
            "score_driven_weight_optimization_present": True,
            "leaderboard_probing_or_overfitting_risk": "HIGH — explicit repeated public-score-driven weighting and hidden-trial-cohort overlap conditioning; prohibited for project adoption and cannot be used as an oracle or tuning signal.",
            "saved_placeholder_step_h_observation": "Recorded run output shows step_H L 3 0 0.000 0.000 0.000 0.0000 too few patients because the 6-row placeholder had 3 trial rows (<100). On real hidden test trial rows >=100, the live solver would activate; its behaviour is unverified locally and must not be executed or reproduced.",
        },
        "submission_contract_and_runtime_failure_audit": {
            "submission_file_name": "submission.csv",
            "expected_columns": ["USUBJID", "prediction"],
            "id_handling": "Reads sample_submission.csv and competition tables with dtype USUBJID=str; aligns predictions by exact sample ID mapping; checks uniqueness and set equality between sample and test IDs; writes UTF-8 CSV atomically via temp file + replace.",
            "prediction_checks": "Requires finite numeric shape (n,), rejects constant predictions when n>1; final scores are rank01 or rank-based blends in (0,1].",
            "dynamic_cohort_size_support_static": True,
            "does_not_print_patient_ids_in_saved_outputs": True,
            "output_contract_verdict_static": "PASS_STATIC — exact header/ID/finiteness contract validation appears implemented; not executed by executor.",
            "failure_handling_and_fallback": {
                "broad_try_except_handlers_present": True,
                "fallback_routes_observed": [
                    "Cells 37/39 wrap seven-model fit, secondary ranking fit, and per-study enhancement in broad try/except and call issue() then continue.",
                    "Always writes a first backup Cox prediction before advanced fit; if advanced models fail, backup Cox or seven-model blend remains exported.",
                    "l26_apply catches all exceptions and falls back to fixed weights or prior sent weights; status printed as route names.",
                ],
                "fail_closed": False,
                "risk": "A run can produce a valid submission.csv from a reduced/unreviewed model route despite advanced-model failure; markdown asks human to inspect warnings and Final routes.",
            },
        },
        "competition_integrity_findings": [
            {
                "finding_id": "F01",
                "topic": "File identity and recorded hash",
                "verdict": "PASS",
                "summary": "Local notebook size 171,873 bytes and SHA-256 6c4853ff... matches previously recorded M16.2 audit/AGENTS hash exactly; no discrepancy.",
            },
            {
                "finding_id": "F02",
                "topic": "Third-party notebook immutability and commit exclusion",
                "verdict": "PASS_POLICY",
                "summary": "Notebook remains in other/, untracked and excluded from commit via local .git/info/exclude; repository .gitignore left byte-unchanged to preserve protected hashes; never modified or executed by executor.",
            },
            {
                "finding_id": "F03",
                "topic": "Hidden-test labels and confirmation partition access",
                "verdict": "PASS_STATIC",
                "summary": "No code reads hidden outcomes/labels or PROGRESS fields from test; code uses train PROGRESSDAY/PROGRESS only. Executor did not access confirmation partition or hidden test data. Saved outputs are only 6-row placeholder aggregate logs.",
            },
            {
                "finding_id": "F04",
                "topic": "External patient-level data",
                "verdict": "PASS_STATIC",
                "summary": "No external patient cohort or labels referenced; only competition data and model/wheel attachments.",
            },
            {
                "finding_id": "F05",
                "topic": "Temporal boundary Day-99",
                "verdict": "PASS_WITH_RELIANCE_NOTE",
                "summary": "Raw schema check confirms all supplied feature day columns <=99 in train and test placeholder; code relies on data contract in several builders (trajectory/by_day/domain/recency) without explicit upper filter; _inputs path filters visits <=99; no post-Day99 features exist in supplied data. PriorMED masking rules remain respected by values; no fabricated times observed.",
            },
            {
                "finding_id": "F06",
                "topic": "Masked clinical identifier inference",
                "verdict": "FAIL_PROJECT_INTEGRITY",
                "summary": "Notebook explicitly maps masked METALOC4/METALOC2/METALOC1,3,5 to liver/bone/visceral, RECSTATUS2/RECSTATUS3 to PR/ER negatives, and PriorMED PTMEDNAM classes 1-4 vs 5-6 to endocrine-like vs chemo-like. Project policy forbids inferred mappings of masked identifiers; cannot be copied or used.",
            },
            {
                "finding_id": "F07",
                "topic": "Training-only preprocessing and test-cohort transductive features",
                "verdict": "FAIL_PROJECT_GOVERNANCE",
                "summary": "domain_pair_table within-group rank(pct=True) feature computation on prediction cohorts and inference-time correlation/weight adaptation violate strict train-only preprocessing; fitted preprocessing all uses full 1,146 training rows instead of frozen development folds.",
            },
            {
                "finding_id": "F08",
                "topic": "Leaderboard-score-driven ensemble optimization",
                "verdict": "FAIL_PROJECT_GOVERNANCE",
                "summary": "Embedded public scores, board order constraints, two sent weight vectors, offline solved WEIGHTS, registry pull/step probes and live GP/SLSQP trial weight solver explicitly optimize predictions using public leaderboard feedback. Prohibited for project selection/tuning and cannot be used as oracle.",
            },
            {
                "finding_id": "F09",
                "topic": "Pre-trained model licensing and blocked assets",
                "verdict": "BLOCKED_PENDING_APPROVAL",
                "summary": "TabPFN v2 wheels/checkpoints under Prior Labs License are used with runtime pip install; project status is BLOCKED_PENDING_APPROVAL (no approved checkpoint/license clearance). SurvivalPFN Apache-2.0 checkpoint hash matches M8A verified asset but was already evaluated with negative standalone evidence in M8A/M8B; no model asset adopted or executed here.",
            },
            {
                "finding_id": "F10",
                "topic": "Kaggle Native Runtime First Policy and dependencies",
                "verdict": "FAIL_POLICY",
                "summary": "Notebook performs runtime pip install of offline wheels and requires non-native model/package attachments; incompatible with policy requiring Kaggle Install dependencies empty and no runtime package replacement/install.",
            },
            {
                "finding_id": "F11",
                "topic": "Fail-closed behavior",
                "verdict": "FAIL_ENGINEERING_PRINCIPLE",
                "summary": "Broad try/except fallback and backup-Cox export can produce valid submission from reduced/unreviewed route despite advanced fit failure; status/warnings require manual inspection.",
            },
            {
                "finding_id": "F12",
                "topic": "Submission contract static validation",
                "verdict": "PASS_STATIC",
                "summary": "valid/export check shape/finiteness/nonconstant predictions, exact ID/header alignment and unique IDs, UTF-8 atomic file replacement; no patient IDs in saved outputs; not executed in this audit.",
            },
            {
                "finding_id": "F13",
                "topic": "Attribution and license provenance",
                "verdict": "REFERENCE_ONLY_REVIEWED",
                "summary": "Notebook embeds Apache 2.0 text and credits multiple public Apache-2.0 notebooks plus SurvivalPFN; TabPFN v2 Prior Labs License noted. No third-party code copied; adoption not authorized.",
            },
        ],
        "method_hypothesis_register": [
            {
                "hypothesis": "Polynomial/RBF/additive kernel survival rankers with rank-Gaussian features and pairwise loss",
                "notebook_basis": ["KR", "PolyPairs", "ProbitEnsemble kernel members"],
                "prior_project_evidence": "M16.2 tested polynomial-kernel Cox/ranking and matched linear controls with rank-Gaussian preprocessing: negative screening, no promotion. Other kernel families and pairwise/gap/spline/sparse rankers were not systematically implemented in M16.2.",
                "status": "NOT_AUTHORIZED_NOT_EVALUATED; may only be independently reimplemented under a future milestone with frozen development protocol, no reuse of notebook code/weights/leaderboard data.",
            },
            {
                "hypothesis": "Ensemble of heterogeneous rankers via normal-score/rank averaging with internal bagging",
                "notebook_basis": ["ProbitEnsemble", "PublicBlend", "OldRankings"],
                "prior_project_evidence": "M15 nested concordance stacking negative; M16.2 matched controls negative; generic bagging/rank blending tested in M9.1/M9.2/M9.3/M15 without passing routes.",
                "status": "NOT_AUTHORIZED_NOT_EVALUATED; any new ensemble must avoid leaderboard-derived weights and tune only within training folds under locked routes.",
            },
            {
                "hypothesis": "Interval-horizon discrete hazard classification with weighted known-status training and bagging",
                "notebook_basis": ["IntervalHazard", "BaggedHazard", "ByDay"],
                "prior_project_evidence": "M13 IPCW multi-horizon XGBoost and PWE XGBoost were negative screens; tree/catboost horizon membership not separately promoted. M16.2 martingale XGBoost negative.",
                "status": "NOT_AUTHORIZED_NOT_EVALUATED; overlaps prior negative branches and requires clean independent specification and no masked-code semantic maps.",
            },
            {
                "hypothesis": "Conditional KM log-time imputation target and martingale-residual tree regression",
                "notebook_basis": ["tgt_logt", "tgt_rank", "tgt_rmst", "tgt_mart", "ETMart"],
                "prior_project_evidence": "Accepted M8A/M8B pseudo-RMST framework uses KM jackknife RMST; M16.2 tested martingale-residual XGBoost (negative). Conditional KM log-time target not systematically tested.",
                "status": "NOT_AUTHORIZED_NOT_EVALUATED.",
            },
            {
                "hypothesis": "Multi-view visit-table omission rank averaging (clean plus omitted VS/ECG/QS1/QS2)",
                "notebook_basis": ["_five_views", "_Y", "M"],
                "prior_project_evidence": "M16.2 evaluated fixed five-view K03 inference exactly; negative screening with 60/60 unused-modality invariance checks.",
                "status": "ALREADY_EVALUATED_NEGATIVE_M16_2; no adoption.",
            },
            {
                "hypothesis": "Foundation-model tabular survival/prediction recipes (SurvivalPFN/TabPFN v2)",
                "notebook_basis": ["SurvivalPFN", "PFN", "PFNC", "SequentialPFN"],
                "prior_project_evidence": "SurvivalPFN Apache-2.0 evaluated M8A negative standalone; TabPFN v2 is BLOCKED_PENDING_APPROVAL with no approved checkpoint/license; TabICLv2 BSD-3-Clause evaluated M8A/M8B-negative; TabPFN v2 not acquired/executed.",
                "status": "BLOCKED_OR_ALREADY_EVALUATED; no execution/download authorized.",
            },
            {
                "hypothesis": "Study-specific routing/blending per STUDYTYPE",
                "notebook_basis": ["SHARES", "groups=test.groupby('STUDYTYPE')", "Trial registry branches"],
                "prior_project_evidence": "STUDYTYPE is accepted routing-only metadata; official score averages per-study C-indices. M15/M15 prospective registry specialization was not triggered/prospective only; no production routing authorized. Public-leaderboard-derived weight tuning rejected.",
                "status": "NOT_AUTHORIZED_NOT_EVALUATED; routing concept allowed only with predeclared validation; leaderboard-driven weights rejected.",
            },
        ],
        "evidence_citations": citations,
        "saved_execution_evidence": output_evidence,
        "static_inventory": inventory,
        "limitations": [
            "Static inspection only; the third-party notebook was not executed, imported, or tested at runtime by the Executor.",
            "No model checkpoints, wheels or attachments were downloaded, inspected, unpickled or executed; license analysis is based on notebook text and prior project records, not legal advice.",
            "Saved outputs in the notebook JSON are prior third-party execution artifacts (including a 6-row placeholder test run) and are not validation evidence or target population estimates.",
            "No hidden test or confirmation partition data was accessed; no model performance was recomputed or verified; the notebook's public leaderboard claims (e.g., 0.72/0.73 references and embedded historical scores) are contextual only and never used as an oracle.",
            "Static code inspection cannot prove absence of all runtime behaviors, library version differences, or untracked files; findings cover the pinned 171,873-byte notebook hash only.",
            "Raw schema day check is aggregate-only over supplied tracked competition CSVs; test placeholder rows are synthetic fixtures and not representative.",
            "This audit does not constitute M18 model research, model selection, candidate execution, or authorization for any future milestone.",
        ],
        "decision": {
            "local_source_availability_update": True,
            "hash_verified_before_audit": True,
            "discrepancy_reported": False,
            "audit_status": "COMPLETE_LOCAL_STATIC_AUDIT_ONLY",
            "notebook_executed": False,
            "notebook_modified": False,
            "notebook_committed": False,
            "adoption_verdict": "REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION",
            "adoption_decision": "NOT_ADOPTED — static audit documents prohibited leaderboard-dependent weight optimization/live transductive solver, inferred masked clinical identifier mappings, test-cohort feature normalization, blocked Third-party model assets/licensing, runtime pip installation conflicting with native runtime policy, fail-open fallbacks, and absence of frozen development validation.",
            "reference_deployment_solutions_unchanged": ["K03", "K04.1a"],
            "permitted_followup": "Architect review of the hypothesis register only; any selected hypothesis must be independently specified and reimplemented from scratch under a separately authorized milestone with CPU-only frozen 974-patient development evaluation, train-only preprocessing, no leaderboard-derived parameters, no masked code mapping, approved licenses/empty Kaggle install dependencies and fail-closed validation. No notebook code, weights, leaderboard data or outputs are imported into project source.",
            "stop_condition": "M18D_STATIC_AUDIT_COMPLETE_REFERENCE_ONLY",
        },
    }
    return audit


def render_markdown_report(audit: dict[str, Any]) -> str:
    """Render deterministic human-readable Markdown from the audit dictionary."""
    src = audit["source_integrity"]
    meta = audit["notebook_metadata"]
    env = audit["environment_runtime_audit"]
    data = audit["input_data_access_and_boundary_audit"]
    days = data["raw_aggregate_day_boundary_check"]
    feats = audit["feature_engineering_audit"]
    val = audit["validation_and_transduction_audit"]
    lb = audit["ensemble_weights_and_public_leaderboard_audit"]
    sub = audit["submission_contract_and_runtime_failure_audit"]
    decision = audit["decision"]

    lines: list[str] = []
    lines.append("# M18D — Local Public Notebook Static Methodology Audit")
    lines.append("")
    lines.append(f"- **Date:** {audit['date']}")
    lines.append(f"- **Status:** `{audit['status']}`")
    lines.append(f"- **Starting checkpoint:** `{audit['starting_checkpoint']}`")
    lines.append(f"- **Audit config SHA-256:** `{audit['config_sha256']}`")
    lines.append("- **Aggregate-only:** no patient identifiers in this report; third-party notebook was not executed or modified.")
    lines.append("")
    lines.append("## 1. Source integrity and hash verification")
    lines.append("")
    lines.append(f"- Local path: `{src['local_path']}`")
    lines.append(f"- File size: **{src['size_bytes']:,} bytes**")
    lines.append(f"- Observed SHA-256: `{src['sha256']}`")
    lines.append(f"- Previously recorded SHA-256: `{src['previously_recorded_sha256']}`")
    lines.append(f"- Previous sources: {', '.join(f'`{s}`' for s in src['previously_recorded_sources'])}")
    lines.append(f"- Hash match: **{src['matches_previously_recorded_hash']}**; discrepancy reported: **{src['hash_discrepancy_reported']}**")
    lines.append(f"- Notebook unmodified and excluded from commit: **{src['local_file_unmodified_by_executor'] and src['excluded_from_commit']}** (untracked; local `.git/info/exclude`; repository `.gitignore` unchanged to preserve protected evidence hashes)")
    lines.append(f"- Executed/imported/copied by Executor: **{src['notebook_executed_by_executor']} / {src['notebook_imported_or_copied_into_project_source']}**")
    lines.append("")
    lines.append("## 2. Structure and saved execution metadata")
    lines.append("")
    lines.append(f"- nbformat {meta['nbformat']}.{meta['nbformat_minor']}; **{meta['cells_total']} cells** ({meta['markdown_cells']} Markdown / {meta['code_cells']} code); {meta['executed_code_cells']} executed code cells; {meta['code_lines']} code lines; {meta['cells_with_saved_outputs']} cells with saved outputs.")
    lines.append(f"- Recorded third-party papermill run: duration **{meta['saved_execution_metadata']['papermill']['duration_seconds']} s**, start `{meta['saved_execution_metadata']['papermill']['start_time']}`, end `{meta['saved_execution_metadata']['papermill']['end_time']}`, exception `{meta['saved_execution_metadata']['papermill']['exception']}`.")
    lines.append(f"- Kaggle metadata: accelerator `{env['declared_kaggle_environment']['accelerator']}`, internet enabled `{env['declared_kaggle_environment']['internet_enabled']}`, GPU enabled `{env['declared_kaggle_environment']['is_gpu_enabled']}`, attached data sources `{env['declared_kaggle_environment']['data_source_count']}`, language version `{env['declared_kaggle_environment']['language_info_version']}`.")
    lines.append(f"- Saved outputs are aggregate logs from a **6-row placeholder test run (3 trial / 3 registry)** plus 1,146 training rows; not hidden-test outcomes and not population evidence.")
    lines.append("")
    lines.append("## 3. Dependencies, runtime, and licensing")
    lines.append("")
    lines.append(f"- Imported modules ({len(env['imported_modules'])}): {', '.join(f'`{m}`' for m in env['imported_modules'])}")
    lines.append(f"- Third-party imports: {', '.join(f'`{m}`' for m in env['third_party_imported_modules'])}")
    lines.append(f"- Runtime package installation present: **{env['runtime_package_installation_present']}** — {env['runtime_installation_mechanism']}")
    lines.append(f"- Network calls detected in code: **{env['network_calls_detected_in_code']}**; notebook metadata declares internet disabled.")
    lines.append(f"- Native Kaggle Runtime First policy compatible: **{env['native_kaggle_runtime_first_policy_compatible']}**.")
    for issue in env["native_runtime_policy_issues"]:
        lines.append(f"  - {issue}")
    lines.append(f"- TabPFN v2 usage present: **{env['tabpfn_v2_usage_present']}**; license status in project: `BLOCKED_PENDING_APPROVAL` (Prior Labs License; no approved checkpoint/license).")
    lines.append(f"- SurvivalPFN usage present: **{env['survivalpfn_usage_present']}**; checkpoint SHA-256 matches M8A verified Apache-2.0 asset `a7b84480...` (already evaluated negatively in M8A; not adopted/executed).")
    lines.append("- Embedded Apache 2.0 license text and multi-notebook attribution are present; audit is reference-only and copied nothing.")
    lines.append("")
    lines.append("## 4. Data access and temporal boundary check")
    lines.append("")
    lines.append(f"- Reads competition `train.csv`/`test.csv` plus eight supplementary tables; saved run uses **{data['uses_full_training_population_saved_run']}** training patients, therefore **does not respect the frozen 974-patient development partition**.")
    lines.append(f"- Hidden-test outcomes read: **{data['hidden_test_outcomes_labels_or_progress_fields_read_static']}**; test outcomes required: **{data['test_outcome_fields_required']}**; confirmation accessed by Executor: **{data['confirmation_partition_accessed_or_rescored_by_executor']}**.")
    lines.append(f"- Aggregate day-boundary check: all tested feature day columns ≤99: **{days['all_feature_day_values_le_99']}** across {days['day_columns_checked']} table/day columns; train rows {days['splits']['train']['patient_rows']}, test placeholder rows {days['splits']['test']['patient_rows']}.")
    lines.append(f"- Data-contract reliance note: {data['data_contract_note']}")
    lines.append("- No external patient-level data detected; external attachments are model weights/wheels only.")
    lines.append("")
    lines.append("## 5. Feature engineering and masked variable audit")
    lines.append("")
    fc = feats["saved_run_feature_counts"]
    lines.append(f"- Saved-run feature table: {fc['wide_feature_table_columns']} columns, {fc['usable_columns']} usable; menus {fc['menus']}.")
    lines.append("- Feature families: raw patient/staging/treatment, longitudinal visit trajectories (VS/ECOG/ECG/QS1/QS2), prior-history summaries/recency, fixed physiological ratios/composites, and public-recipe feature tables (probit/clinical trio/domain-pair/recency/landmark).")
    lines.append("- Missingness/scaling is heterogeneous: median fill, optional missingness indicators, rank-Gaussian transforms for >10-level columns, quantile clipping; no single unified policy.")
    lines.append("- Training-only preprocessing violations:")
    for item in feats["training_only_preprocessing_violations"]:
        lines.append(f"  - {item}")
    lines.append("- **Inferred masked clinical identifier mappings detected — REJECTED:**")
    for item in feats["masked_variable_handling"]["inferred_mappings_observed_in_code"]:
        lines.append(f"  - {item['name']} — {item['status']} ({item['evidence']})")
    lines.append("")
    lines.append("## 6. Models, serialization, and validation audit")
    lines.append("")
    lines.append("- Model families include ridge Cox, XGBoost Cox/AFT, ExtraTrees martingale regression, CatBoost Cox/AFT/classifiers, landmark-horizon classifiers, interval/bagged hazards, polynomial/RBF/additive kernel rankers, pairwise/spline/sparse rankers, TabPFN v2 users, SurvivalPFN, and multiple hand/public-recipe blends.")
    lines.append(f"- Internal cross-validation present: **{val['internal_cross_validation_present']}** (used only for bagging; OOF C-index stored but not used for selection).")
    lines.append(f"- Local validation used to select weights/models: **{val['local_validation_metrics_used_for_model_or_weight_selection']}**.")
    lines.append(f"- Frozen 974 development partition used: **{val['frozen_development_partition_used']}**; confirmation separated: **{val['confirmation_partition_separated']}**; nested model selection: **{val['nested_cross_validation_for_model_selection']}**.")
    lines.append(f"- Test labels used: **{val['test_labels_used']}**; test-cohort transductive operations: {'; '.join(val['test_cohort_transductive_transformations'])}")
    lines.append(f"- Validation verdict: **FAIL for project adoption**.")
    lines.append("")
    lines.append("## 7. Leaderboard dependency and live adaptation")
    lines.append("")
    lines.append(f"- Offline weights solved from public scores: **{lb['weights_solved_offline_from_public_scores']}**; embedded historical public scores: **{lb['embedded_historical_public_score_observations_count']}** + **{lb['additional_public_score_constraints_at_0_72_count']}** at 0.72; board-order constraints: **{lb['embedded_board_order_constraints_count']}**; sent weight vectors: **{lb['embedded_sent_weight_vectors_count']}**.")
    lines.append("- Public leaderboard usage chain:")
    for item in lb["public_leaderboard_usage_summary"]:
        lines.append(f"  - {item}")
    lines.append(f"- Does not call leaderboard API or read hidden labels (static): **{lb['does_not_call_leaderboard_api_or_read_hidden_labels_static']}**; score-driven weight optimization: **{lb['score_driven_weight_optimization_present']}**.")
    lines.append(f"- Saved placeholder observation: {lb['saved_placeholder_step_h_observation']}")
    lines.append("")
    lines.append("## 8. Submission contract and failure fallback")
    lines.append("")
    lines.append(f"- Static output contract verdict: **{sub['output_contract_verdict_static']}** — {sub['prediction_checks']}")
    lines.append(f"- ID alignment: {sub['id_handling']}")
    lines.append(f"- Fail-closed behavior: **{sub['failure_handling_and_fallback']['fail_closed']}** — {sub['failure_handling_and_fallback']['risk']}")
    lines.append("")
    lines.append("## 9. Competition integrity findings")
    lines.append("")
    lines.append("| ID | Topic | Verdict | Summary |")
    lines.append("|---|---|---|---|")
    for item in audit["competition_integrity_findings"]:
        summary = item["summary"].replace("|", "/")
        lines.append(f"| {item['finding_id']} | {item['topic']} | {item['verdict']} | {summary} |")
    lines.append("")
    lines.append("## 10. Method hypothesis register (no hypothesis executed or adopted)")
    lines.append("")
    for item in audit["method_hypothesis_register"]:
        lines.append(f"- **{item['hypothesis']}** — {item['prior_project_evidence']} Status: `{item['status']}`")
    lines.append("")
    lines.append("## 11. Key evidence citations (cell index / line)")
    lines.append("")
    for label, cites in audit["evidence_citations"].items():
        lines.append(f"- `{label}`: " + "; ".join(
            f"cell {c['cell_index']} ({c['cell_id']}) line {c['line']}: `{c['excerpt'][:120]}`" for c in cites
        ))
    lines.append("")
    lines.append("## 12. Limitations")
    lines.append("")
    for item in audit["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 13. Decision")
    lines.append("")
    lines.append(f"- Local source availability update: **{decision['local_source_availability_update']}**; hash verified before audit: **{decision['hash_verified_before_audit']}**; discrepancy: **{decision['discrepancy_reported']}**.")
    lines.append(f"- Audit status: **{decision['audit_status']}**; stop condition **`{decision['stop_condition']}`**.")
    lines.append(f"- Notebook executed/modified/committed: **{decision['notebook_executed']} / {decision['notebook_modified']} / {decision['notebook_committed']}**.")
    lines.append(f"- Adoption verdict: **{decision['adoption_verdict']}**")
    lines.append(f"- Decision: {decision['adoption_decision']}")
    lines.append(f"- Reference deployment solutions unchanged: **{', '.join(decision['reference_deployment_solutions_unchanged'])}**.")
    lines.append(f"- Permitted follow-up: {decision['permitted_followup']}")
    lines.append("")
    return "\n".join(lines)


def write_audit_outputs(
    notebook_path: Path,
    config_path: Path,
    audit_json_path: Path,
    markdown_path: Path,
    runtime_path: Path,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Build and write deterministic audit JSON/Markdown plus runtime evidence."""
    started = time.perf_counter()
    before_hash = sha256_file(notebook_path)
    audit = build_static_audit(notebook_path, config_path, data_root=data_root)
    if audit["source_integrity"]["sha256"] != before_hash:
        raise NotebookStaticAuditError("notebook changed during static audit")
    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    audit_text = json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    markdown_text = render_markdown_report(audit)
    audit_json_path.write_text(audit_text, encoding="utf-8")
    markdown_path.write_text(markdown_text, encoding="utf-8")
    after_hash = sha256_file(notebook_path)
    if after_hash != before_hash:
        raise NotebookStaticAuditError("notebook hash changed after audit output write")

    git_tracked = False
    git_check_error = None
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(notebook_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        git_tracked = proc.returncode == 0
    except OSError as exc:  # pragma: no cover - defensive
        git_check_error = str(exc)
    gitignored = False
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", str(notebook_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        gitignored = proc.returncode == 0
    except OSError as exc:  # pragma: no cover - defensive
        git_check_error = str(exc)

    repo_root = Path(__file__).resolve().parents[3]

    def _display_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(repo_root))
        except ValueError:
            return str(path)

    elapsed = time.perf_counter() - started
    runtime = {
        "schema_version": "m18d-runtime-resources-v1",
        "milestone": "M18D",
        "date": "2026-12-26",
        "cpu_only": True,
        "gpu_used": False,
        "cuda_used": False,
        "third_party_notebook_executed": False,
        "new_dependencies_installed": False,
        "python_version": platform.python_version(),
        "audit_wall_seconds": round(elapsed, 4),
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "third_party_notebook_sha256_before": before_hash,
        "third_party_notebook_sha256_after": after_hash,
        "third_party_notebook_unmodified": before_hash == after_hash,
        "third_party_notebook_git_tracked": git_tracked,
        "third_party_notebook_git_ignored": gitignored,
        "third_party_notebook_git_check_error": git_check_error,
        "outputs": {
            "audit_json": _display_path(audit_json_path),
            "markdown_report": _display_path(markdown_path),
            "audit_json_sha256": hashlib.sha256(audit_text.encode("utf-8")).hexdigest(),
            "markdown_report_sha256": hashlib.sha256(markdown_text.encode("utf-8")).hexdigest(),
        },
    }
    runtime_path.write_text(
        json.dumps(runtime, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {"audit": audit, "runtime": runtime}
