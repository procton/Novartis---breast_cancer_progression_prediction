"""M26X: realizable 3-cycle of pair preferences from legitimate survival distributions (synthetic only).

Searches random 3-interval piecewise-exponential hazards for a triple (A,B,C) with
D(A,B)>0, D(B,C)>0, D(C,A)>0  (A earlier than B, B earlier than C, C earlier than A -- "rock-paper-scissors").
Shows what the reference-average (Borda) score and the exhaustive optimum do on that triple.
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scalarization_sims import D_matrix, W_matrix, exp_C, exhaustive_best  # noqa: E402


def main(out):
    rng = np.random.default_rng(81)
    best = None
    for _ in range(200000):
        lam = np.exp(rng.uniform(np.log(5e-5), np.log(8e-3), size=(3, 3)))
        D = D_matrix(lam)
        cyc = (D[0, 1] > 0 and D[1, 2] > 0 and D[2, 0] > 0) or (D[1, 0] > 0 and D[2, 1] > 0 and D[0, 2] > 0)
        if not cyc:
            continue
        margin = min(abs(D[0, 1]), abs(D[1, 2]), abs(D[2, 0]))
        if best is None or margin > best[0]:
            best = (margin, lam.copy())
    margin, lam = best
    W = W_matrix(lam)
    D = W - W.T
    opt, ranks = exhaustive_best(W)
    borda = D.mean(axis=1)
    res = {
        "hazards_per_day_rows_A_B_C_cols_I1_I2_I3": lam.round(7).tolist(),
        "D_matrix": D.round(4).tolist(),
        "min_abs_cycle_edge": float(margin),
        "borda_scores": borda.round(5).tolist(),
        "borda_expected_C_latent": exp_C(W, borda),
        "optimal_expected_C_latent": opt,
        "every_ordering_expected_C": {
            "".join("ABC"[i] for i in order): round(exp_C(W, np.array([3 - order.index(i) for i in range(3)], float)), 5)
            for order in itertools.permutations(range(3))
        },
    }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/m26x_cycle.json")
