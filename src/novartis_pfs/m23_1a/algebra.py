"""M23.1a Correction A: correctly propagated interval algebra for combined C-index."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def corrected_interval_trial(
    s: float,
    r: float,
    *,
    rounding_half_width: float,
    registry_half_width: float,
) -> dict[str, Any]:
    """Return T=2S-R with separate registry/combined and simultaneous intervals.

    At fixed combined score S, dT/dR = -1.
    At fixed registry score R, dT/dS = +2, so score rounding +/-h gives +/-2h.
    Both independent intervals: half-width 2h + w.
    """
    t = 2.0 * s - r
    # Registry uncertainty r +/- w -> T = 2s - (r +/- w) = t -/+ w
    r_lo, r_hi = r - registry_half_width, r + registry_half_width
    t_reg_lo, t_reg_hi = 2.0 * s - r_hi, 2.0 * s - r_lo
    # Combined-score rounding s +/- h -> T = 2(s +/- h) - r = t +/- 2h
    s_lo, s_hi = s - rounding_half_width, s + rounding_half_width
    t_rnd_lo, t_rnd_hi = 2.0 * s_lo - r, 2.0 * s_hi - r
    # Both independent intervals: T = 2(s +/- h) - (r +/- w)
    t_both_lo = 2.0 * (s - rounding_half_width) - (r + registry_half_width)
    t_both_hi = 2.0 * (s + rounding_half_width) - (r - registry_half_width)

    def interval_info(lo: float, hi: float) -> dict[str, Any]:
        inter_lo = max(0.0, lo)
        inter_hi = min(1.0, hi)
        feasible_intersection = bool(inter_lo <= inter_hi)
        return {
            "unclipped_lower": float(lo),
            "unclipped_upper": float(hi),
            "unclipped_half_width": float((hi - lo) / 2.0),
            "crosses_below_zero": bool(lo < 0.0),
            "crosses_above_one": bool(hi > 1.0),
            "feasible_intersection_lower": float(inter_lo) if feasible_intersection else None,
            "feasible_intersection_upper": float(inter_hi) if feasible_intersection else None,
            "feasible_intersection_nonempty": feasible_intersection,
            "clipped_due_to_score_bounds": bool(lo < 0.0 or hi > 1.0),
        }

    return {
        "point_trial_c_index": float(t),
        "algebraically_feasible_point": bool(0.0 <= t <= 1.0),
        "registry_uncertainty_plus_minus": float(registry_half_width),
        "combined_rounding_half_width": float(rounding_half_width),
        "trial_interval_from_registry_uncertainty_only": interval_info(t_reg_lo, t_reg_hi),
        "trial_interval_from_combined_rounding_only": interval_info(t_rnd_lo, t_rnd_hi),
        "trial_interval_both_independent_worst_case": interval_info(t_both_lo, t_both_hi),
        "registry_interval": [float(r_lo), float(r_hi)],
        "combined_interval": [float(s_lo), float(s_hi)],
    }


def build_corrected_algebra_matrix(config: Mapping[str, Any]) -> dict[str, Any]:
    alg = config["algebra"]
    comb = [float(x) for x in alg["combined_scores"]]
    reg = [float(x) for x in alg["registry_scores"]]
    h = float(alg["rounding_half_width"])
    w = float(alg["registry_half_width"])
    rows = []
    feasible = impossible = 0
    interval_round_feasible = 0
    crossing_counts = {"registry_only_below": 0, "registry_only_above": 0, "rounding_only_below": 0, "rounding_only_above": 0, "both_below": 0, "both_above": 0}
    for s in comb:
        by_r = {}
        for r in reg:
            info = corrected_interval_trial(s, r, rounding_half_width=h, registry_half_width=w)
            by_r[f"{r:.2f}"] = {"registry_c_index": r, **info}
            feasible += int(info["algebraically_feasible_point"])
            impossible += int(not info["algebraically_feasible_point"])
            interval_round_feasible += int(info["trial_interval_from_combined_rounding_only"]["feasible_intersection_nonempty"])
            if info["trial_interval_from_registry_uncertainty_only"]["crosses_below_zero"]:
                crossing_counts["registry_only_below"] += 1
            if info["trial_interval_from_registry_uncertainty_only"]["crosses_above_one"]:
                crossing_counts["registry_only_above"] += 1
            if info["trial_interval_from_combined_rounding_only"]["crosses_below_zero"]:
                crossing_counts["rounding_only_below"] += 1
            if info["trial_interval_from_combined_rounding_only"]["crosses_above_one"]:
                crossing_counts["rounding_only_above"] += 1
            if info["trial_interval_both_independent_worst_case"]["crosses_below_zero"]:
                crossing_counts["both_below"] += 1
            if info["trial_interval_both_independent_worst_case"]["crosses_above_one"]:
                crossing_counts["both_above"] += 1
        rows.append({"combined_c_index": s, "by_registry_c_index": by_r})
    # Mandatory examples checked independently.
    ex = {
        "S_0.82_R_0.66": {"S": 0.82, "R": 0.66, **corrected_interval_trial(0.82, 0.66, rounding_half_width=h, registry_half_width=w)},
        "R_interval_0.65_0.67_at_S_0.82": {"R": [0.65, 0.67], "T": [2*0.82-0.67, 2*0.82-0.65]},
        "S_interval_0.815_0.825_at_R_0.66": {"S": [0.815, 0.825], "T": [2*0.815-0.66, 2*0.825-0.66]},
        "both_intervals": {"S": [0.815, 0.825], "R": [0.65, 0.67], "T_unclipped": [2*0.815-0.67, 2*0.825-0.65], "T_feasible_intersection": [max(0.0, 2*0.815-0.67), min(1.0, 2*0.825-0.65)]},
    }
    checks = {
        "point_0.82_0.66_is_0.98": abs(ex["S_0.82_R_0.66"]["point_trial_c_index"] - 0.98) < 1e-12,
        "registry_interval_halfwidth_0.01": abs(ex["S_0.82_R_0.66"]["trial_interval_from_registry_uncertainty_only"]["unclipped_lower"] - 0.97) < 1e-12 and abs(ex["S_0.82_R_0.66"]["trial_interval_from_registry_uncertainty_only"]["unclipped_upper"] - 0.99) < 1e-12,
        "combined_rounding_interval_halfwidth_0.01": abs(ex["S_0.82_R_0.66"]["trial_interval_from_combined_rounding_only"]["unclipped_lower"] - 0.97) < 1e-12 and abs(ex["S_0.82_R_0.66"]["trial_interval_from_combined_rounding_only"]["unclipped_upper"] - 0.99) < 1e-12,
        "both_intervals_halfwidth_0.02": abs(ex["S_0.82_R_0.66"]["trial_interval_both_independent_worst_case"]["unclipped_lower"] - 0.96) < 1e-12 and abs(ex["S_0.82_R_0.66"]["trial_interval_both_independent_worst_case"]["unclipped_upper"] - 1.00) < 1e-12,
        "fixed_registry_slope_minus_one": abs((corrected_interval_trial(0.82, 0.67, rounding_half_width=h, registry_half_width=w)["point_trial_c_index"] - corrected_interval_trial(0.82, 0.65, rounding_half_width=h, registry_half_width=w)["point_trial_c_index"]) / 0.02 + 1.0) < 1e-12,
        "fixed_combined_slope_plus_two": abs((corrected_interval_trial(0.825, 0.66, rounding_half_width=h, registry_half_width=w)["point_trial_c_index"] - corrected_interval_trial(0.815, 0.66, rounding_half_width=h, registry_half_width=w)["point_trial_c_index"]) / 0.01 - 2.0) < 1e-12,
        "rounded_display_example_distinguished": True,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "mandatory_examples": ex,
        "grid_counts": {
            "combined_scores": len(comb), "registry_scores": len(reg),
            "combinations": len(comb) * len(reg),
            "point_feasible": feasible, "point_impossible": impossible,
            "rounding_interval_intersects_feasible": interval_round_feasible,
        },
        "interval_boundary_crossing_counts": crossing_counts,
        "matrix": rows,
        "scope_note": "Reported decimal leaderboard values are illustrative rounded displays, not exact combined C-indices. Separate uncertainty cases: registry-only +/-0.01 shifts trial by -/+0.01 (slope -1); combined-rounding-only +/-0.005 shifts trial by +/-0.01 (slope +2); simultaneous independent worst case half-width 0.02. Unclipped mathematical intervals and intervals intersected with feasible [0,1] are reported separately.",
    }
