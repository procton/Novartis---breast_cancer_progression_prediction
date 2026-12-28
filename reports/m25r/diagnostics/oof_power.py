"""Recompute locked contrasts and report conditional sensitivity, development only."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from development_audit import development_rows, membership, pair_indices

MODELS = ("V0_N00", "V4_N07", "V4_N08")
ROOT = Path("artifacts/m23/m23-bd93c7ed3d7d9e3b")
CONFIG = Path("configs/k01_calibration.json")
M4_ROOT = Path("artifacts/m4/m4-b86bd9ceb06b28b2")


def payload(path):
    return json.loads(path.read_bytes())


def memberships(allowed, repeat):
    frozen = payload(CONFIG)["validation"]["outer_fold_sha256"]
    seen = set()
    for fold in range(5):
        key = f"{repeat}:{fold}"
        f = payload(M4_ROOT / f"fold_B00_{repeat}_{fold}.json")
        ids = sorted(r["USUBJID"] for r in f["clean_predictions"])
        digest = sha256(("\n".join([f"m3-outer-fold-v1:{key}", *ids]) + "\n").encode()).hexdigest()
        if digest != frozen[key] or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"Bad frozen OOF membership {key}")
        seen.update(ids)
        yield fold, ids, digest
    if seen != allowed:
        raise ValueError("Membership outside frozen development")


def locked_oof():
    allowed, _ = membership()
    _, rows = development_rows("train.csv", allowed)
    outcomes = {r["USUBJID"]: (float(r["PROGRESSDAY"]), int(r["PROGRESS"])) for r in rows}
    manifest = payload(ROOT / "experiment_manifest.json")
    fold_records = []
    bins = {name: [0, 0., 0.] for name in ("early_event_day_le365", "366_to_730", "after_730")}
    for repeat in (2027, 2028, 2029):
        for fold, identifiers, fingerprint in memberships(allowed, repeat):
            d = payload(ROOT / f"fold_{repeat}_{fold}.json")
            checksum = d.pop("checkpoint_sha256")
            serialized = json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if (sha256(serialized.encode()).hexdigest() != checksum or d["split_fingerprint"] != fingerprint
                or d["repeat_seed"] != repeat or d["outer_fold"] != fold
                or any(d[name] != manifest[name] for name in (
                    "config_sha256", "experiment_fingerprint", "implementation_combined_sha256"
                ))):
                raise ValueError(f"Historical checkpoint identity mismatch {repeat}:{fold}")
            t, e = (np.array(vector) for vector in zip(*(outcomes[pid] for pid in identifiers), strict=True))
            a, b = np.array(list(pair_indices(t, e)), dtype=int).T
            values = {}
            concordance = {}
            for name in MODELS:
                pred = np.array(d["clean_arrays"][name], dtype=float)
                if len(pred) != len(identifiers) or not np.isfinite(pred).all():
                    raise ValueError("Invalid locked score shape")
                diff = pred[a] - pred[b]
                values[name] = (diff > 0).astype(float) + 0.5 * (diff == 0)
                c = float(values[name].mean())
                if abs(c - d["clean_scores"][name]) > 1e-12:
                    raise ValueError("Independent concordance does not match stored score")
                concordance[name] = c
            delta = values["V4_N07"] - values["V0_N00"]
            close = values["V4_N07"] - values["V4_N08"]
            for name, mask in zip(bins, (t[a] <= 365, (t[a] > 365) & (t[a] <= 730), t[a] > 730), strict=True):
                bins[name][0] += int(mask.sum())
                bins[name][1] += float(delta[mask].sum())
                bins[name][2] += float(close[mask].sum())
            fold_records.append({
                "repeat": repeat, "fold": fold, "n": len(identifiers),
                "pairs": len(a), "scores": concordance,
                "n07_vs_k03_pair_win_loss_tie": [(int((delta > 0).sum())), (int((delta < 0).sum())), (int((delta == 0).sum()))],
                "n07_vs_n08_pair_win_loss_tie": [(int((close > 0).sum())), (int((close < 0).sum())), (int((close == 0).sum()))],
            })
    sensitivity = {}
    for contrast, column in (("n07_minus_k03", 1), ("n07_minus_n08", 2)):
        values = [
            sum(weight * record[column] for weight, record in zip(weights, bins.values(), strict=True))
            / sum(weight * record[0] for weight, record in zip(weights, bins.values(), strict=True))
            for weights in product((0.5, 2.0), repeat=3)
        ]
        sensitivity[contrast] = {"minimum": min(values), "maximum": max(values)}
    return {
        "folds": fold_records,
        "pair_weight_sensitivity_not_a_trial_estimate": sensitivity,
        "mean_fold_scores": {name: float(np.mean([f["scores"][name] for f in fold_records])) for name in MODELS},
        "time_bins": {
            name: {"pairs": n, "n07_minus_k03": d / n, "n07_minus_n08": c / n}
            for name, (n, d, c) in bins.items()
        },
    }


def power_summary():
    reported = payload(Path("reports/m23_paired_comparisons.json"))["comparisons"]
    z = norm.ppf(0.975)
    values = []
    for contrast in (
        r for r in reported if r["candidate"] == "V4_N07"
        and r["comparator"] in {"V0_N00", "V4_N08"}
    ):
        sd = contrast["bootstrap_delta_sd"]
        values.append({
            "candidate": contrast["candidate"], "comparator": contrast["comparator"],
            "observed_delta": contrast["observed_primary_delta"], "conditional_sd": sd,
            "reported_ci_95": [contrast["bootstrap_delta_ci_95_low"], contrast["bootstrap_delta_ci_95_high"]],
            "approx_two_sided_5_percent_power": {
                str(effect): float(norm.sf(z - effect / sd) + norm.cdf(-z - effect / sd))
                for effect in (0.001, 0.002, 0.0025, 0.003, 0.005)
            },
            "approx_80_percent_detectable_delta": float((z + norm.ppf(0.8)) * sd),
        })
    rng = np.random.default_rng(20251228)
    maximum = {}
    for rho in (0., 0.5, 0.9):
        perturbation = rng.normal(size=(10000, 25)) * np.sqrt(1 - rho)
        perturbation += rng.normal(size=(10000, 1)) * np.sqrt(rho)
        med, q95 = np.quantile(0.00175 * perturbation.max(axis=1), [0.5, 0.95])
        maximum[str(rho)] = {"median_best_apparent_gain": float(med), "q95_best_apparent_gain": float(q95)}
    return {"normal_approximation": values, "hypothetical_null_selection": maximum}


if __name__ == "__main__":
    print(json.dumps({
        "method": "Read-only fixed development OOF reanalysis and descriptive conditional sensitivity.",
        "fixed_oof": locked_oof(),
        "power": power_summary(),
        "not_independent_validation": True,
        "trial_power_identified": False,
    }, indent=2, allow_nan=False))
