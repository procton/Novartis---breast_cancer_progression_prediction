"""Run predeclared synthetic split-LRT diagnostics. Outputs aggregate JSON only."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

from lifelines.utils import concordance_index
import numpy as np
from scipy.special import expit
from scipy.stats import norm
from xgboost import DMatrix, train as xgb_train

from cox_oracle import Cohort, nested_test

DIMS = (1, 2, 2, 3, 3, 4, 6, 8)
METHODS = ("single_split", "swapped_bonferroni")
ADJUSTMENTS = ("BH", "Holm", "BY")


def standard(x):
    return (x - x.mean()) / x.std()


def population(rng, name, n):
    x = rng.normal(size=(n, 8))
    a, b, c = x[:, :3].T
    u = (0.78 * a + 0.42 * np.sin(1.7 * b) + 0.35 * a * b + 0.28 * (c**2 - 1)) / 0.985
    first = rng.normal(size=(n, 8))
    common = rng.normal(size=n)
    if name == "oracle_ph_null":
        first = 0.85 * common[:, None] + np.sqrt(1 - 0.85**2) * first
    active = np.zeros(8, dtype=bool)
    signal = np.zeros(n)
    if name == "estimated_one_active":
        active[0] = True
    if name == "estimated_multiple_weak":
        active[[0, 2, 5, 7]] = True
    if name == "estimated_redundant_active":
        active[[0, 1, 5]] = True
        first[:, :2] = 0.9 * common[:, None] + np.sqrt(1 - 0.9**2) * first[:, :2]
        signal = common + first[:, 5]
    elif active.any():
        signal = first[:, active].sum(axis=1)
    if name == "oracle_nonlinear_conditional_null":
        first[:, :2] += 1.5 * (u[:, None]**2 - 1)
    if name == "oracle_nonph_conditional_null":
        first[:, :2] += 1.5 * np.tanh(u[:, None])
    blocks = []
    for j, dim in enumerate(DIMS):
        has_missing = dim >= 3
        latent = first[:, j]
        noise = rng.normal(size=(n, dim - 1 - int(has_missing)))
        others = np.sqrt(0.45) * latent[:, None] + np.sqrt(0.55) * noise
        block = np.column_stack((latent, others))
        if has_missing:
            missing = rng.uniform(size=n) < expit(-1.3 + 0.65 * latent)
            block[missing, -1] = np.nan
            block = np.column_stack((block, missing))
        blocks.append(block)
    log_signal = np.log(1.13) * signal
    clock = rng.exponential(size=n)
    if name == "oracle_nonph_conditional_null":
        rate1 = np.exp(1.15 * u)
        rate2 = np.exp(-0.15 * u)
        progression = np.where(clock <= 0.45 * rate1, clock / rate1,
                               0.45 + (clock - 0.45 * rate1) / rate2)
    else:
        eta = 0.69 * u + log_signal
        if name == "oracle_nonlinear_conditional_null":
            eta += 0.35 * (u**2 - 1)
        progression = clock / np.exp(eta)
    censor = rng.exponential(size=n) / (0.88 * np.exp(0.35 * u))
    event = progression <= censor
    observed = np.ceil(200 * np.minimum(progression, censor)) / 200
    return x, u, blocks, observed, event, active


def trained_score(x, y, train, test):
    target = -np.log(y[train])
    a, b, c = x[:, :3].T
    features = np.column_stack((x, np.sin(1.7 * b), a * b, c**2))
    model = xgb_train(
        {"objective": "reg:squarederror", "tree_method": "hist", "max_depth": 2,
         "min_child_weight": 24, "eta": 0.1, "lambda": 1.0, "nthread": 1, "seed": 1942},
        DMatrix(x[train], label=target, nthread=1), num_boost_round=24,
    )
    boost_train = model.predict(DMatrix(x[train], nthread=1))
    boost_test = model.predict(DMatrix(x[test], nthread=1))
    means = features[train].mean(axis=0)
    centered = features[train] - means
    beta = np.linalg.solve(centered.T @ centered + 24 * np.eye(centered.shape[1]),
                           centered.T @ (target - target.mean()))
    ridge_train = centered @ beta
    ridge_test = (features[test] - means) @ beta
    return 0.5 * ((boost_test - boost_train.mean()) / boost_train.std()
                  + (ridge_test - ridge_train.mean()) / ridge_train.std())


def transformed(block, train, test):
    training = block[train]
    median = np.nanmedian(training, axis=0)
    filled = np.where(np.isnan(training), median, training)
    mean, sd = filled.mean(axis=0), filled.std(axis=0)
    if not np.all(np.isfinite(sd) & (sd > 1e-10)):
        raise ValueError("unsupported training block")
    held = (np.where(np.isnan(block[test]), median, block[test]) - mean) / sd
    if np.linalg.matrix_rank(held - held.mean(axis=0)) != held.shape[1]:
        raise ValueError("rank-deficient held block")
    return held


def direction(pop, train, test, estimated):
    x, u, blocks, y, e, _ = pop
    p = np.ones(8)
    failures = np.ones(8, dtype=bool)
    try:
        s = trained_score(x, y, train, test) if estimated else u[test]
        reduced = Cohort(y[test], e[test], s[:, None]).fit()
        concordance = concordance_index(y[test], -s, e[test])
    except (ValueError, np.linalg.LinAlgError):
        return p, failures, None
    for j, block in enumerate(blocks):
        try:
            p[j] = nested_test(y[test], e[test], s, transformed(block, train, test), reduced)
            failures[j] = False
        except (ValueError, np.linalg.LinAlgError):
            continue
    return p, failures, float(concordance)


def adjust(p, method):
    order = np.argsort(p)
    ordered = p[order]
    ranks = np.arange(1, len(p) + 1)
    if method == "Holm":
        selected = np.logical_and.accumulate(ordered <= 0.05 / (len(p) + 1 - ranks))
    else:
        divisor = np.sum(1 / ranks) if method == "BY" else 1
        passed = ranks[ordered <= 0.1 * ranks / (len(p) * divisor)]
        selected = ranks <= (passed.max() if len(passed) else 0)
    result = np.empty_like(selected)
    result[order] = selected
    return result


def estimate(values, binary=False):
    a = np.asarray(values, dtype=float)
    n = len(a)
    mean = float(a.mean())
    mcse = float(a.std(ddof=1) / np.sqrt(n))
    radius = norm.ppf(0.975)
    lower, upper = mean - radius * mcse, mean + radius * mcse
    if binary:
        scale = 1 + radius**2 / n
        center = (mean + radius**2 / (2 * n)) / scale
        width = radius * np.sqrt(mean * (1 - mean) / n + radius**2 / (4 * n**2)) / scale
        lower, upper = max(0, center - width), min(1, center + width)
    return {"n": n, "mean": mean, "mcse": mcse, "mc_95": [float(lower), float(upper)]}


def family_stats(discovery, active, failed):
    false = discovery[:, ~active].sum(axis=1)
    total = discovery.sum(axis=1)
    fwer = estimate(false > 0, binary=True)
    hi = ((false > 0) | failed).mean()
    return {
        "fwer": fwer,
        "failure_identification_range_fwer": [fwer["mean"], float(hi)],
        "fdr": estimate(false / np.maximum(total, 1)),
        "tpr": estimate(discovery[:, active].mean(axis=1)) if active.any() else None,
    }


def run_scenario(spec, n):
    rng = np.random.default_rng(spec["seed"])
    name = spec["name"]
    ps, failures, concordances, events = [], [], [], []
    for _ in range(spec["replicates"]):
        pop = population(rng, name, n)
        ids = rng.permutation(n)
        train, test = np.split(ids, 2)
        p0, f0, c0 = direction(pop, train, test, name.startswith("estimated"))
        p1, f1, c1 = direction(pop, test, train, name.startswith("estimated"))
        ps.append((p0, np.minimum(1, 2 * np.minimum(p0, p1))))
        failures.append((f0, f0 | f1, f1))
        concordances.extend(c for c in (c0, c1) if c is not None)
        events.append(pop[4].sum())
    active = pop[-1]
    ps, failures = np.asarray(ps), np.asarray(failures)
    result = {
        "scheduled_populations": len(ps),
        "completed_populations": len(ps),
        "event_count": estimate(events),
        "average_directional_baseline_concordance": float(np.mean(concordances)),
        "directional_concordance_exclusions": 2 * len(ps) - len(concordances),
        "active_blocks_one_based": (np.flatnonzero(active) + 1).tolist(),
        "false_discovery_labels": ("latent conditional-null diagnostic only"
                                   if name.endswith("conditional_null")
                                   else "prespecified independent inactive blocks"),
        "directional_failed_families": [int(failures[:, k].any(axis=1).sum()) for k in (0, 2)],
        "methods": {},
    }
    for k, method in enumerate(METHODS):
        result["methods"][method] = {
            "failed_blocks": failures[:, k].sum(axis=0).tolist(),
            "marginal_rejection": [estimate(ps[:, k, j] <= 0.05, binary=True) for j in range(8)],
            "adjustments": {},
        }
        for adjustment in ADJUSTMENTS:
            discovery = np.asarray([adjust(p, adjustment) for p in ps[:, k]])
            result["methods"][method]["adjustments"][adjustment] = family_stats(
                discovery, active, failures[:, k].any(axis=1)
            )
    result["paired_swap_minus_single"] = {}
    for adjustment in ("Unadjusted", *ADJUSTMENTS):
        discovery = ps <= 0.05 if adjustment == "Unadjusted" else np.asarray(
            [[adjust(p, adjustment) for p in pair] for pair in ps]
        )
        false = discovery[:, :, ~active].any(axis=2).astype(float)
        row = {"fwer": estimate(false[:, 1] - false[:, 0])}
        if active.any():
            true = discovery[:, :, active].mean(axis=2)
            row["tpr"] = estimate(true[:, 1] - true[:, 0])
        result["paired_swap_minus_single"][adjustment] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_registration = args.registration.read_bytes()
    registration = json.loads(raw_registration)
    start = time.monotonic()
    report = {"registration_sha256": hashlib.sha256(raw_registration).hexdigest(),
              "scenarios": {}, "stop_reason": None}
    for spec in registration["scenarios"]:
        scenario_start = time.monotonic()
        result = run_scenario(spec, registration["population_size"])
        result["wall_seconds"] = round(time.monotonic() - scenario_start, 3)
        report["scenarios"][spec["name"]] = result
        report["wall_seconds"] = round(time.monotonic() - start, 3)
        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if max(result["directional_failed_families"]) / spec["replicates"] > 0.05:
            report["stop_reason"] = "directional family failure limit"
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if report["stop_reason"]:
            break


if __name__ == "__main__":
    main()
