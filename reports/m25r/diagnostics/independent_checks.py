"""M25R numeric and forensic checks. No fitting on competition records."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import approx_fprime, minimize
from scipy.stats import norm

from development_audit import development_rows, membership
from novartis_pfs.deployment.k05_pipeline import (
    K05TemporalIntegrityError,
    validate_k05_temporal_sources,
)
from novartis_pfs.features.m5_factory import (
    M5_SUPPLEMENTARY_COLUMNS,
    _build_prior_med_block,
)
from novartis_pfs.m21_1.math_core import pairwise_loss_gradient
from novartis_pfs.m23.normalization import StepECDF
from novartis_pfs.modeling.m6_models import lognormal_aft_objective_gradient
from novartis_pfs.validation.metric import domain_stratified_competition_score


def temporal_check():
    tables = {
        name: pd.DataFrame(columns=columns)
        for name, columns in M5_SUPPLEMENTARY_COLUMNS.items()
    }
    source = SimpleNamespace(
        main_source=pd.DataFrame({"STAGEINITDAY": ["-20"]}),
        supplementary_sources=tables,
    )
    row = {
        "USUBJID": "fixture",
        "PTMEDNAM": "1",
        "PTMEDSTARTDAY": "-10",
        "PTMEDENDDAY": "101",
        "PTMEDSET": "1",
        "PTMEDBRESP": "4",
        "PTMEDREAS": "1",
    }
    tables["PriorMED"] = pd.DataFrame([row])
    accepted = validate_k05_temporal_sources(source)["status"] == "PASS"
    exposed = _build_prior_med_block(["fixture"], tables["PriorMED"])
    blank = dict(row, PTMEDENDDAY="", PTMEDBRESP="", PTMEDREAS="")
    tables["PriorMED"] = pd.DataFrame([blank])
    neutral = _build_prior_med_block(["fixture"], tables["PriorMED"])
    compare = ("priormed_response_progression", "priormed_reason_progression_induced")
    tables["PriorMED"] = pd.DataFrame([dict(row, PTMEDSTARTDAY="100")])
    try:
        validate_k05_temporal_sources(source)
    except K05TemporalIntegrityError:
        rejects_future_start = True
    else:
        rejects_future_start = False
    allowed, _ = membership()
    _, rows = development_rows("train/PriorMED.csv", allowed)
    ambig = {
        "future_end_rows": sum(bool(r["PTMEDENDDAY"]) and float(r["PTMEDENDDAY"]) > 99 for r in rows),
        "unknown_end_with_response": sum(not r["PTMEDENDDAY"] and bool(r["PTMEDBRESP"]) for r in rows),
        "unknown_end_with_discontinuation_reason": sum(not r["PTMEDENDDAY"] and bool(r["PTMEDREAS"]) for r in rows),
        "unknown_start_with_response_or_reason": sum(
            not r["PTMEDSTARTDAY"] and bool(r["PTMEDBRESP"] or r["PTMEDREAS"]) for r in rows
        ),
    }
    return {
        "explicit_post_day99_end_with_linked_fields_passes_validator": accepted,
        "future_end_row_populates_progression_and_reason_summaries": [
            bool(exposed[col].iloc[0] == 1) for col in compare
        ],
        "masked_payload_has_no_values_for_those_summaries": [
            bool(neutral[col].isna().iloc[0]) for col in compare
        ],
        "explicit_future_start_rejected": rejects_future_start,
        "development_temporal_ambiguity_counts": ambig,
    }


def numerical_checks():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 3))
    b = rng.normal(size=(3, 2))
    design = np.column_stack((x, x @ b))
    a = np.array([0, 0, 2, 4, 4, 6])
    z = np.array([1, 7, 3, 5, 6, 7])
    lambda_ = 0.4
    q = lambda_ * solve(np.eye(3) + b @ b.T, np.eye(3), assume_a="pos")

    def fit(matrix, penalty):
        return minimize(
            lambda w: pairwise_loss_gradient(matrix, w, a, z, penalty),
            np.zeros(matrix.shape[1]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10},
        )

    wide = fit(design, np.eye(5) * lambda_)
    narrow = fit(x, q)
    margin = design @ wide.x - x @ narrow.x
    x_diff = x[z] - x[a]

    def enumerated_objective(w):
        return sum(np.logaddexp(0.0, x_diff @ w)) / len(a) + 0.5 * (w @ q @ w)

    w = rng.normal(size=3)
    loss, grad = pairwise_loss_gradient(x, w, a, z, q)
    aft_t = np.log(np.array([1., 15., 90., 240., 365., 540., 700., 1100.]))
    event = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=bool)
    aft_pars = np.array([4.3, 0.2, -0.5, 0.1, 0.3])

    def aft_reference(pars):
        location = pars[0] + x @ pars[1:-1]
        scale = np.exp(pars[-1])
        return (
            -norm.logpdf(aft_t[event], location[event], scale).sum()
            -norm.logsf(aft_t[~event], location[~event], scale).sum()
            + lambda_ / 2 * np.sum(pars[1:-1] ** 2)
        )

    aft_loss, aft_grad = lognormal_aft_objective_gradient(aft_pars, x, aft_t, event, lambda_)
    ecdf = StepECDF.fit(np.array([0., 0.5, 0.5, 1.]))
    probes = np.array([-1., 0., 0.45, 0.5, 0.6, 0.9, 1.1])
    score = domain_stratified_competition_score(
        ["1", "1", "2", "2", "2"], [101, 101, 100, 102, 110],
        [101, 100, -3, -2, -1], [1, 0, 1, 1, 0],
    )
    return {
        "pairwise_loss_reference_abs_difference": abs(loss - enumerated_objective(w)),
        "pairwise_gradient_max_abs_difference": float(np.max(np.abs(grad - approx_fprime(w, enumerated_objective, 1e-7)))),
        "projection_equivalent_objective_abs_difference": abs(wide.fun - narrow.fun),
        "projection_equivalent_score_max_abs_difference": float(np.max(np.abs(margin))),
        "aft_objective_reference_abs_difference": abs(aft_loss - aft_reference(aft_pars)),
        "aft_gradient_max_abs_difference": float(np.max(np.abs(aft_grad - approx_fprime(aft_pars, aft_reference, 1e-7)))),
        "step_ecdf_plateau_check": ecdf.transform(probes).tolist(),
        "native_metric_equal_weights_example": {
            "trial": score.trial_c_index,
            "registry": score.registry_c_index,
            "combined": score.combined_score,
        },
    }


def parsed(source, label):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source, filename=label)


def notebook_evidence():
    provenance = json.loads(Path("reports/k05_notebook_provenance.json").read_bytes())
    all_notebooks = {}
    local_roots = {"notebooks", "src"}
    for path in sorted(Path("notebooks").rglob("*.ipynb")):
        raw = path.read_bytes()
        notebook = json.loads(raw)
        trees = [
            parsed("".join(c["source"]), path.name)
            for c in notebook["cells"] if c["cell_type"] == "code"
        ]
        all_notebooks[str(path)] = {
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "code_cells": len(trees),
            "stored_output_cells": sum(bool(c.get("outputs")) for c in notebook["cells"]),
            "execution_count_cells": sum(c.get("execution_count") is not None for c in notebook["cells"]),
            "dynamic_source_calls": sum(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"eval", "exec", "compile"}
                for tree in trees for n in ast.walk(tree)
            ),
            "repo_imports": sum(
                (isinstance(n, ast.ImportFrom) and (n.level > 0 or (n.module or "").split(".")[0] in local_roots | {"novartis_pfs"}))
                or (isinstance(n, ast.Import) and any(x.name.split(".")[0] in local_roots | {"novartis_pfs"} for x in n.names))
                for tree in trees for n in ast.walk(tree)
            ),
        }
    path = Path(provenance["notebook_path"])
    notebook = json.loads(path.read_bytes())
    source_files = {}
    code_nodes = {}
    key_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    bad = []
    compared = 0
    for d in provenance["source_definitions"]:
        name = d["primary_name"]
        current = Path(d["source_file"])
        if current not in source_files:
            source_files[current] = current.read_text().splitlines()
        source = "\n".join(source_files[current][d["source_line_start"] - 1:d["source_line_end"]])
        definition = parsed(source, str(current)).body[0]
        if not isinstance(definition, key_types):
            continue
        cell = d["notebook_cell_index"]
        if cell not in code_nodes:
            tree = parsed("".join(notebook["cells"][cell]["source"]), path.name)
            code_nodes[cell] = {node.name: node for node in tree.body if isinstance(node, key_types)}
        dest = code_nodes[cell].get(name)
        compared += 1
        if dest is None or ast.dump(definition) != ast.dump(dest):
            bad.append(name)
    return {
        "notebooks": all_notebooks,
        "k05_function_or_class_definitions_compared": compared,
        "k05_definition_ast_differences": bad,
        "k05_notebook_matches_provenance_sha": all_notebooks[str(path)]["sha256"] == provenance["notebook_sha256"],
    }


def historical_guard_check():
    runner = Path("src/novartis_pfs/m17a/runner.py")
    tree = parsed(runner.read_text(), str(runner))
    allowlist = next(
        ast.literal_eval(x.value)
        for x in ast.walk(tree)
        if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)
        and x.targets[0].id == "allowed_notebooks"
    )
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    return {"m17a_guard_current_extra_tracked_notebooks": sorted({
        p for p in tracked if p.endswith(".ipynb") and p not in allowlist
    })}


if __name__ == "__main__":
    result = {
        "numeric": numerical_checks(),
        "temporal": temporal_check(),
        "notebook": notebook_evidence(),
        "integrity": historical_guard_check(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
