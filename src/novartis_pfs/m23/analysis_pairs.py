"""M23 pair-geometry, tie, margin-bin, complementarity and component-influence diagnostics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_CONFIG_IDS,
    MARGIN_BINS,
    parse_configuration_id,
)
from .metrics import _units, fold_pair_data
from .normalization import StepECDF


class M23PairAnalysisError(RuntimeError):
    """Invalid M23 pair-diagnostics aggregation."""


def _identity(context: Any, schema: str, config_sha: str, fingerprint: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "date": context.config["date"],
        "milestone": "M23",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def _sign(x: np.ndarray) -> np.ndarray:
    return np.sign(np.asarray(x, dtype=np.float64)).astype(np.int8)


def _new_bin_records() -> list[dict[str, Any]]:
    return [
        {
            "bin_index": j, "bin_label": label, "lower_inclusive": float(lo), "upper_exclusive": float(hi),
            "pair_count": 0, "candidate_units": 0.0, "reference_units": 0.0,
            "recovered_equivalent_pairs": 0.0, "lost_equivalent_pairs": 0.0,
            "net_equivalent_pairs": 0.0, "candidate_tied_pairs": 0, "reference_tied_pairs": 0,
            "disagreement_count": 0, "candidate_units_on_disagreement": 0.0,
            "reference_units_on_disagreement": 0.0,
        }
        for j, (lo, hi, label) in enumerate(MARGIN_BINS)
    ]


def _assign_bins(margin_abs: np.ndarray) -> np.ndarray:
    out = np.full(len(margin_abs), -1, dtype=np.int8)
    for j, (lo, hi, _label) in enumerate(MARGIN_BINS):
        if j == len(MARGIN_BINS) - 1:
            mask = (margin_abs >= lo) & (margin_abs <= hi)
        else:
            mask = (margin_abs >= lo) & (margin_abs < hi)
        out[mask] = j
    if bool(np.any(out < 0)):
        # Any floating value above 1.0 cannot occur for bounded normalized A/B scores;
        # fail loudly rather than silently binning unexpectedly.
        bad = float(np.max(margin_abs[out < 0]))
        if bad <= 1.0 + 1e-12:
            out[(out < 0) & (margin_abs >= 0.20)] = len(MARGIN_BINS) - 1
        else:
            raise M23PairAnalysisError(f"Margin bin assignment failed: max={bad}")
    return out


def compute_pair_diagnostics(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    strata_names = [
        "all", "event_event", "event_censor",
        "short_observed_gap_le_365", "long_observed_gap_gt_365",
        "within_initial_stage_iv", "within_initial_stage_below_iv",
        "cross_initial_stage_supported", "initial_stage_unclassified",
    ]
    # Accumulator initialization.
    acc: dict[str, Any] = {}
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        acc[cid] = {
            "architecture": vid, "normalization": nid, "components": list(comps),
            "pair_count": 0,
            "raw_comp_ties": {c: 0 for c in comps},
            "transformed_comp_ties": {c: 0 for c in comps},
            "newly_introduced_ties_by_comp": {c: 0 for c in comps},
            "removed_ties_by_comp": {c: 0 for c in comps},
            "ensemble_tie_count": 0,
            "overall": {
                "candidate_units": 0.0, "reference_units": 0.0,
                "recovered": 0.0, "lost": 0.0, "net": 0.0,
                "disagreement_count": 0, "candidate_units_on_disagreement": 0.0,
                "reference_units_on_disagreement": 0.0,
            },
            "strata": {
                s: {
                    "pair_count": 0, "candidate_units": 0.0, "reference_units": 0.0,
                    "recovered": 0.0, "lost": 0.0, "net": 0.0,
                    "candidate_ties": 0, "reference_ties": 0,
                    "disagreement_count": 0, "candidate_units_on_disagreement": 0.0,
                    "reference_units_on_disagreement": 0.0,
                    "A_and_B_agree_C_disagrees": 0, "A_and_B_disagree": 0,
                    "all_three_agree": 0, "C_changes_AB_ordering": 0,
                    "transformation_changes_ensemble_order_without_standalone_order_change": 0,
                    "extreme_reference_tail_pairs": 0,
                    "extreme_tail_recovered": 0.0, "extreme_tail_lost": 0.0,
                    "extreme_tail_net": 0.0,
                    "new_component_ties_total": 0,
                } for s in strata_names
            },
            "bins_by_stratum": {s: _new_bin_records() for s in strata_names},
            "spearman_with_k03": [],
            "influence_fold_records": [],
            "loo_fold_scores": {"A": {}, "B": {}, "C": {}},
        }
    # Precompute per-fold structures.
    for key in collected["keys"]:
        fd = fold_pair_data(context, key)
        a_idx, b_idx = fd["a_idx"], fd["b_idx"]
        n_pairs = len(a_idx)
        strata = fd["strata"]
        for sname in strata_names:
            if sname not in strata:
                raise M23PairAnalysisError(f"Missing stratum {sname} at {key}")
        k03 = collected["clean_arrays"]["V0_N00"][key]
        k03_diff = k03[a_idx] - k03[b_idx]
        k03_units, k03_tie = _units(k03_diff)
        k03_sign = _sign(k03_diff)
        # Fixed historical K03 AB margin bins from accepted V0_N00 normalized A0/B0.
        st_k03 = collected["states"][key]["V0_N00"]
        raws_k03 = {
            "A": collected["raw_val"]["A0"]["clean"][key],
            "B": collected["raw_val"]["B0"]["clean"][key],
            "C": collected["raw_val"]["C0"]["clean"][key],
        }
        z_k03 = {
            "A": st_k03.transform_component("A", raws_k03["A"]),
            "B": st_k03.transform_component("B", raws_k03["B"]),
            "C": st_k03.transform_component("C", raws_k03["C"]),
        }
        margin_ab_avg = np.abs(
            ((z_k03["A"][a_idx] - z_k03["A"][b_idx]) + (z_k03["B"][a_idx] - z_k03["B"][b_idx])) / 2.0
        )
        bin_idx = _assign_bins(margin_ab_avg)
        for sname in strata_names:
            counts = np.bincount(bin_idx[strata[sname]], minlength=len(MARGIN_BINS))
            if int(counts.sum()) != int(strata[sname].sum()):
                raise M23PairAnalysisError(f"Margin bin count mismatch {key}:{sname}")
        # Precompute base architecture N00 transformed components for transformation-change diagnostic.
        base_z_cache: dict[str, dict[str, np.ndarray]] = {}
        for cid in ALL_CONFIG_IDS:
            vid, nid, comps = parse_configuration_id(cid)
            ca, cb, cc = comps
            st = collected["states"][key][cid]
            raws = {k: collected["raw_val"][comp]["clean"][key] for k, comp in zip(("A", "B", "C"), comps)}
            z, pred = st.transform_with_ensemble(raws)
            d = {
                "A": z["A"][a_idx] - z["A"][b_idx],
                "B": z["B"][a_idx] - z["B"][b_idx],
                "C": z["C"][a_idx] - z["C"][b_idx],
            }
            marg = d["A"] + d["B"] + d["C"]
            cand_diff = pred[a_idx] - pred[b_idx]
            if not np.allclose(marg, 3.0 * cand_diff, atol=1e-12, rtol=1e-12):
                # Same sign guaranteed; formula equality tolerance.
                raise M23PairAnalysisError(f"Ensemble margin component sum mismatch {cid}:{key}")
            cand_units, cand_tie = _units(cand_diff)
            recovered = np.maximum(cand_units - k03_units, 0.0)
            lost = np.maximum(k03_units - cand_units, 0.0)
            net = cand_units - k03_units
            disjoint = k03_units != cand_units
            disagreement = k03_sign != _sign(cand_diff)
            sA, sB, sC = _sign(d["A"]), _sign(d["B"]), _sign(d["C"])
            sEns = _sign(cand_diff)
            cond = {
                "A_and_B_agree_C_disagrees": (sA != 0) & (sB != 0) & (sA == sB) & (sC != 0) & (sC != sA),
                "A_and_B_disagree": (sA * sB) < 0,
                "all_three_agree": (sA != 0) & (sA == sB) & (sA == sC),
                "C_changes_AB_ordering": (_sign(d["A"] + d["B"]) * sEns) < 0,
            }
            # transformation changes ensemble ordering without changing standalone component ordering
            base_cfg = f"{vid}_N00"
            if base_cfg not in base_z_cache:
                base_comps = parse_configuration_id(base_cfg)[2]
                base_state = collected["states"][key][base_cfg]
                base_raws = {k: collected["raw_val"][comp]["clean"][key] for k, comp in zip(("A", "B", "C"), base_comps)}
                base_z, base_pred = base_state.transform_with_ensemble(base_raws)
                base_z_cache[base_cfg] = {
                    "A": base_z["A"], "B": base_z["B"], "C": base_z["C"], "pred": base_pred,
                }
            base_z = base_z_cache[base_cfg]
            base_dA = base_z["A"][a_idx] - base_z["A"][b_idx]
            base_dB = base_z["B"][a_idx] - base_z["B"][b_idx]
            base_dC = base_z["C"][a_idx] - base_z["C"][b_idx]
            base_ens_sign = _sign((base_dA + base_dB + base_dC) / 3.0)
            standalone_same = (_sign(d["A"]) == _sign(base_dA)) & (_sign(d["B"]) == _sign(base_dB)) & (_sign(d["C"]) == _sign(base_dC))
            trans_change = standalone_same & (_sign(cand_diff) != base_ens_sign)
            # Extreme reference tails: query raw below 1st or above 99th percentile of own training reference.
            extreme_pat = np.zeros(len(fd["val_ids"]), dtype=bool)
            for k, comp_id in zip(("A", "B", "C"), comps):
                ref = collected["training_raw"][comp_id][key]
                qlo = float(np.quantile(ref, 0.01, method="linear"))
                qhi = float(np.quantile(ref, 0.99, method="linear"))
                rv = raws[k]
                extreme_pat |= (rv < qlo) | (rv > qhi)
            extreme_pairs = extreme_pat[a_idx] | extreme_pat[b_idx]
            # Component ties raw and transformed.
            raw_d = {k: collected["raw_val"][comp]["clean"][key][a_idx] - collected["raw_val"][comp]["clean"][key][b_idx] for k, comp in zip(("A", "B", "C"), comps)}
            new_tie_total = np.zeros(n_pairs, dtype=bool)
            rec_c = acc[cid]
            rec_c["pair_count"] += n_pairs
            for k, comp_id in zip(("A", "B", "C"), comps):
                raw_tie = raw_d[k] == 0.0
                tr_tie = d[k] == 0.0
                rec_c["raw_comp_ties"][comp_id] += int(raw_tie.sum())
                rec_c["transformed_comp_ties"][comp_id] += int(tr_tie.sum())
                nt = (~raw_tie) & tr_tie
                rt = raw_tie & (~tr_tie)
                rec_c["newly_introduced_ties_by_comp"][comp_id] += int(nt.sum())
                rec_c["removed_ties_by_comp"][comp_id] += int(rt.sum())
                new_tie_total |= nt
            rec_c["ensemble_tie_count"] += int(cand_tie.sum())
            ov = rec_c["overall"]
            ov["candidate_units"] += float(cand_units.sum())
            ov["reference_units"] += float(k03_units.sum())
            ov["recovered"] += float(recovered.sum())
            ov["lost"] += float(lost.sum())
            ov["net"] += float(net.sum())
            ov["disagreement_count"] += int(disagreement.sum())
            ov["candidate_units_on_disagreement"] += float(cand_units[disagreement].sum())
            ov["reference_units_on_disagreement"] += float(k03_units[disagreement].sum())
            # Strata sums.
            for sname in strata_names:
                mask = strata[sname]
                sr = rec_c["strata"][sname]
                n_m = int(mask.sum())
                sr["pair_count"] += n_m
                if n_m == 0:
                    continue
                sr["candidate_units"] += float(cand_units[mask].sum())
                sr["reference_units"] += float(k03_units[mask].sum())
                sr["recovered"] += float(recovered[mask].sum())
                sr["lost"] += float(lost[mask].sum())
                sr["net"] += float(net[mask].sum())
                sr["candidate_ties"] += int(cand_tie[mask].sum())
                sr["reference_ties"] += int(k03_tie[mask].sum())
                sr["disagreement_count"] += int(disagreement[mask].sum())
                sr["candidate_units_on_disagreement"] += float(cand_units[mask & disagreement].sum())
                sr["reference_units_on_disagreement"] += float(k03_units[mask & disagreement].sum())
                for cname, cflag in cond.items():
                    sr[cname] += int((cflag & mask).sum())
                sr["transformation_changes_ensemble_order_without_standalone_order_change"] += int((trans_change & mask).sum())
                sr["extreme_reference_tail_pairs"] += int((extreme_pairs & mask).sum())
                sr["extreme_tail_recovered"] += float(recovered[extreme_pairs & mask].sum())
                sr["extreme_tail_lost"] += float(lost[extreme_pairs & mask].sum())
                sr["extreme_tail_net"] += float(net[extreme_pairs & mask].sum())
                sr["new_component_ties_total"] += int((new_tie_total & mask).sum())
                # AB margin bins within stratum.
                bins = rec_c["bins_by_stratum"][sname]
                idxs = bin_idx[mask]
                if len(idxs):
                    cnt = np.bincount(idxs, minlength=5)
                    for j in range(5):
                        bm = mask & (bin_idx == j)
                        br = bins[j]
                        br["pair_count"] += int(cnt[j])
                        if cnt[j] == 0:
                            continue
                        br["candidate_units"] += float(cand_units[bm].sum())
                        br["reference_units"] += float(k03_units[bm].sum())
                        br["recovered_equivalent_pairs"] += float(recovered[bm].sum())
                        br["lost_equivalent_pairs"] += float(lost[bm].sum())
                        br["net_equivalent_pairs"] += float(net[bm].sum())
                        br["candidate_tied_pairs"] += int(cand_tie[bm].sum())
                        br["reference_tied_pairs"] += int(k03_tie[bm].sum())
                        br["disagreement_count"] += int(disagreement[bm].sum())
                        br["candidate_units_on_disagreement"] += float(cand_units[bm & disagreement].sum())
                        br["reference_units_on_disagreement"] += float(k03_units[bm & disagreement].sum())
            # Spearman correlation vs K03 within fold.
            if len(np.unique(pred)) > 1 and len(np.unique(k03)) > 1:
                sp = float(spearmanr(pred, k03).statistic)
                if not np.isfinite(sp):
                    sp = 1.0
            else:
                sp = 1.0
            rec_c["spearman_with_k03"].append(sp)
            # Component influence covariance decomposition and leave-one-out arithmetic.
            zA, zB, zC = z["A"], z["B"], z["C"]
            S_total = zA + zB + zC
            varS = float(np.var(S_total, ddof=0))
            if varS <= 1e-18:
                raise M23PairAnalysisError(f"Degenerate ensemble score variance {cid}:{key}")
            shares = {}
            for comp_name, zj in (("A", zA), ("B", zB), ("C", zC)):
                cov = float(np.mean((zj - np.mean(zj)) * (S_total - np.mean(S_total))))
                shares[comp_name] = cov / varS
            shares_sum = float(sum(shares.values()))
            if abs(shares_sum - 1.0) > 1e-9:
                raise M23PairAnalysisError(f"Covariance shares do not sum to one {cid}:{key}: {shares_sum}")
            dA, dB, dC = d["A"], d["B"], d["C"]
            sEns = _sign(cand_diff)
            removal_change_fraction = {}
            dominant_component_fraction = {}
            agreement = {}
            mean_abs_margin = {}
            median_abs_margin = {}
            margin_variance = {}
            for comp_name, dj in (("A", dA), ("B", dB), ("C", dC)):
                removed_sign = _sign(marg - dj)
                removal_change_fraction[comp_name] = float(np.mean(removed_sign != sEns))
                mean_abs_margin[comp_name] = float(np.mean(np.abs(dj)))
                median_abs_margin[comp_name] = float(np.median(np.abs(dj)))
                margin_variance[comp_name] = float(np.var(dj, ddof=0))
                nz = (_sign(dj) != 0) & (sEns != 0)
                agreement[comp_name] = float(np.mean(_sign(dj)[nz] == sEns[nz])) if nz.any() else 0.0
            abs_mat = np.abs(np.vstack([dA, dB, dC]))
            order = np.argsort(abs_mat, axis=0)
            max_idx = order[-1]
            second_val = abs_mat[order[-2], np.arange(n_pairs)]
            max_val = abs_mat[max_idx, np.arange(n_pairs)]
            unique_max = max_val > second_val + 1e-15
            dom_signs_mat = np.vstack([_sign(dA), _sign(dB), _sign(dC)])
            dominant = np.zeros((3, n_pairs), dtype=bool)
            for j in range(3):
                dominant[j] = (max_idx == j) & unique_max & (dom_signs_mat[j] == sEns) & (sEns != 0)
                dominant_component_fraction[("A", "B", "C")[j]] = float(np.mean(dominant[j]))
            dominant_any_fraction = float(np.mean(dominant.any(axis=0)))
            corr_m = np.corrcoef(np.vstack([dA, dB, dC]), rowvar=True)
            if corr_m.shape != (3, 3) or not bool(np.isfinite(corr_m).all()):
                corr_m = np.eye(3, dtype=np.float64)
            for j, jc in enumerate(("A", "B", "C")):
                out_loo = (S_total - z[jc]) / 3.0
                events = fd["events"]; times = fd["times"]
                score = fold_registry_concordance(times, out_loo, events).c_index
                rec_c["loo_fold_scores"][jc][key] = float(score)
            rec_c["influence_fold_records"].append({
                "fold_key": f"{key[0]}:{key[1]}",
                "covariance_share": shares,
                "covariance_share_sum": shares_sum,
                "component_score_variance_ddof0": {k: float(np.var(v, ddof=0)) for k, v in (("A", zA), ("B", zB), ("C", zC))},
                "component_pair_margin_variance_ddof0": margin_variance,
                "mean_absolute_component_margin": mean_abs_margin,
                "median_absolute_component_margin": median_abs_margin,
                "component_margin_correlation_matrix": {"order": ["A", "B", "C"], "matrix": [[float(v) for v in row] for row in corr_m]},
                "mean_marginal_ordering_agreement_nonzero_pairs": agreement,
                "leave_one_component_out_changes_ensemble_pair_ordering_fraction": removal_change_fraction,
                "dominant_component_pair_fraction": dominant_component_fraction,
                "dominant_by_any_single_component_fraction": dominant_any_fraction,
                "leave_one_component_out_scores": {jc: float(rec_c["loo_fold_scores"][jc][key]) for jc in ("A", "B", "C")},
            })
    # Finalize reports.
    per_config_pair_ties = {}
    per_config_ab_margin = {}
    per_config_complementarity = {}
    per_config_targeted = {}
    per_config_influence = {}
    from .metrics import aggregate_scores
    for cid in ALL_CONFIG_IDS:
        rec = acc[cid]
        n = int(rec["pair_count"])
        ov = rec["overall"]
        per_config_pair_ties[cid] = {
            "candidate_id": cid,
            "architecture": rec["architecture"],
            "normalization": rec["normalization"],
            "components": rec["components"],
            "total_comparable_pair_instances": n,
            "raw_component_tie_counts": {k: int(v) for k, v in rec["raw_comp_ties"].items()},
            "transformed_component_tie_counts": {k: int(v) for k, v in rec["transformed_comp_ties"].items()},
            "newly_introduced_tied_pairs_by_component": {k: int(v) for k, v in rec["newly_introduced_ties_by_comp"].items()},
            "ties_removed_by_transform_by_component": {k: int(v) for k, v in rec["removed_ties_by_comp"].items()},
            "newly_introduced_tied_pairs_total_sum_over_components": int(sum(rec["newly_introduced_ties_by_comp"].values())),
            "ensemble_prediction_tie_count": int(rec["ensemble_tie_count"]),
            "ensemble_prediction_tie_fraction": float(rec["ensemble_tie_count"] / n) if n else None,
            "by_stratum": {
                s: {
                    "pair_count": int(sr["pair_count"]),
                    "new_component_ties_total": int(sr["new_component_ties_total"]),
                    "candidate_tied_pairs": int(sr["candidate_ties"]),
                    "reference_tied_pairs": int(sr["reference_ties"]),
                    "recovered_equivalent_pairs": float(sr["recovered"]),
                    "lost_equivalent_pairs": float(sr["lost"]),
                    "net_equivalent_pairs": float(sr["net"]),
                } for s, sr in rec["strata"].items()
            },
        }
        # Interpolation comparison summary for N00/N01/N02/N03.
        if cid in ("V0_N00", "V0_N01", "V0_N02", "V0_N03"):
            pass
        bins_by_stratum = rec["bins_by_stratum"]
        for s, bins in bins_by_stratum.items():
            expected = int(rec["strata"][s]["pair_count"])
            if sum(b["pair_count"] for b in bins) != expected:
                raise M23PairAnalysisError(f"AB margin bin support mismatch {cid}:{s}")
        per_config_ab_margin[cid] = {
            "candidate_id": cid,
            "architecture": rec["architecture"],
            "normalization": rec["normalization"],
            "total_pair_instances_15fold": n,
            "bins": bins_by_stratum["all"],
            "bin_pair_support_sum": int(sum(b["pair_count"] for b in bins_by_stratum["all"])),
            "by_stratum": bins_by_stratum,
            "stratum_bin_support_sums": {s: int(sum(b["pair_count"] for b in bins)) for s, bins in bins_by_stratum.items()},
        }
        sp = np.asarray(rec["spearman_with_k03"], dtype=float)
        complementarity = {
            "candidate_id": cid,
            "versus_K03_V0_N00": {
                "pair_count": n,
                "candidate_concordance": float(ov["candidate_units"] / n) if n else None,
                "reference_concordance": float(ov["reference_units"] / n) if n else None,
                "recovered_equivalent_pairs": float(ov["recovered"]),
                "lost_equivalent_pairs": float(ov["lost"]),
                "net_equivalent_pair_change": float(ov["net"]),
                "candidate_prediction_tied_pairs": int(rec["ensemble_tie_count"]),
                "candidate_prediction_tied_fraction": float(rec["ensemble_tie_count"] / n) if n else None,
                "disagreement_count": int(ov["disagreement_count"]),
                "disagreement_fraction": float(ov["disagreement_count"] / n) if n else None,
                "candidate_concordance_on_disagreement_pairs": (
                    float(ov["candidate_units_on_disagreement"] / ov["disagreement_count"])
                    if ov["disagreement_count"] > 0 else None
                ),
                "reference_concordance_on_disagreement_pairs": (
                    float(ov["reference_units_on_disagreement"] / ov["disagreement_count"])
                    if ov["disagreement_count"] > 0 else None
                ),
                "within_fold_spearman_with_K03": {
                    "mean": float(np.mean(sp)), "min": float(np.min(sp)), "max": float(np.max(sp)),
                    "per_fold": {f"{k[0]}:{k[1]}": float(v) for k, v in zip(collected["keys"], sp)},
                },
            },
            "by_stratum": {
                s: {
                    "pair_count": int(sr["pair_count"]),
                    "candidate_concordance": float(sr["candidate_units"] / sr["pair_count"]) if sr["pair_count"] else None,
                    "reference_concordance": float(sr["reference_units"] / sr["pair_count"]) if sr["pair_count"] else None,
                    "recovered_equivalent_pairs": float(sr["recovered"]),
                    "lost_equivalent_pairs": float(sr["lost"]),
                    "net_equivalent_pairs": float(sr["net"]),
                    "disagreement_count": int(sr["disagreement_count"]),
                    "candidate_concordance_on_disagreement_pairs": (
                        float(sr["candidate_units_on_disagreement"] / sr["disagreement_count"]) if sr["disagreement_count"] else None
                    ),
                } for s, sr in rec["strata"].items()
            },
        }
        per_config_complementarity[cid] = complementarity
        per_config_targeted[cid] = {
            "candidate_id": cid,
            "overall_ordering_decomposition": {
                s: {
                    "pair_count": int(rec["strata"][s]["pair_count"]),
                    "A_and_B_agree_C_disagrees": int(rec["strata"][s]["A_and_B_agree_C_disagrees"]),
                    "A_and_B_disagree": int(rec["strata"][s]["A_and_B_disagree"]),
                    "all_three_agree": int(rec["strata"][s]["all_three_agree"]),
                    "C_changes_AB_ordering": int(rec["strata"][s]["C_changes_AB_ordering"]),
                    "transformation_changes_ensemble_order_without_standalone_order_change": int(rec["strata"][s]["transformation_changes_ensemble_order_without_standalone_order_change"]),
                    "extreme_reference_tail_pairs": int(rec["strata"][s]["extreme_reference_tail_pairs"]),
                    "extreme_tail_recovered": float(rec["strata"][s]["extreme_tail_recovered"]),
                    "extreme_tail_lost": float(rec["strata"][s]["extreme_tail_lost"]),
                    "extreme_tail_net": float(rec["strata"][s]["extreme_tail_net"]),
                    "new_component_ties_total": int(rec["strata"][s]["new_component_ties_total"]),
                } for s in strata_names
            },
            "extreme_tail_definition": "patient raw score below 1st percentile or above 99th percentile of its own training reference on any of the three architecture components; pair flagged if either endpoint is extreme",
            "ordering_case_definitions": {
                "A_and_B_agree_C_disagrees": "signed A and B component contributions agree nonzero and signed C contribution disagrees",
                "A_and_B_disagree": "signed A and B contributions oppose",
                "all_three_agree": "all three signed component contributions agree nonzero",
                "C_changes_AB_ordering": "sign(A+B) and sign(A+B+C) are strict opposites",
                "transformation_changes_ensemble_order_without_standalone_order_change": "relative to the same architecture N00, every standalone component contribution ordering is unchanged but ensemble ordering strictly changes",
            },
        }
        # Influence summary.
        infl = rec["influence_fold_records"]
        def mean_rec(key_fn: Any) -> float:
            return float(np.mean([key_fn(r) for r in infl]))
        def min_rec(key_fn: Any) -> float:
            return float(np.min([key_fn(r) for r in infl]))
        def max_rec(key_fn: Any) -> float:
            return float(np.max([key_fn(r) for r in infl]))
        per_config_influence[cid] = {
            "candidate_id": cid,
            "architecture": rec["architecture"],
            "normalization": rec["normalization"],
            "components": rec["components"],
            "covariance_decomposition_definition": "S_unscaled=z_A+z_B+z_C; share_j=Cov(z_j,S_unscaled)/Var(S_unscaled) with population covariance computed within each outer fold; shares sum to one and may be negative; descriptive not causal",
            "shares_sum_min": min_rec(lambda r: r["covariance_share_sum"]),
            "shares_sum_max": max_rec(lambda r: r["covariance_share_sum"]),
            "covariance_share_mean_across_folds": {c: mean_rec(lambda r, c=c: r["covariance_share"][c]) for c in ("A", "B", "C")},
            "covariance_share_min_across_folds": {c: min_rec(lambda r, c=c: r["covariance_share"][c]) for c in ("A", "B", "C")},
            "covariance_share_max_across_folds": {c: max_rec(lambda r, c=c: r["covariance_share"][c]) for c in ("A", "B", "C")},
            "component_score_variance_mean": {c: mean_rec(lambda r, c=c: r["component_score_variance_ddof0"][c]) for c in ("A", "B", "C")},
            "component_pair_margin_variance_mean": {c: mean_rec(lambda r, c=c: r["component_pair_margin_variance_ddof0"][c]) for c in ("A", "B", "C")},
            "mean_absolute_component_margin_mean": {c: mean_rec(lambda r, c=c: r["mean_absolute_component_margin"][c]) for c in ("A", "B", "C")},
            "median_absolute_component_margin_mean": {c: mean_rec(lambda r, c=c: r["median_absolute_component_margin"][c]) for c in ("A", "B", "C")},
            "component_margin_correlation_mean_across_folds": {
                "order": ["A", "B", "C"],
                "matrix": [[float(np.mean([r["component_margin_correlation_matrix"]["matrix"][i][j] for r in infl])) for j in range(3)] for i in range(3)],
            },
            "mean_marginal_ordering_agreement_nonzero_pairs_mean": {c: mean_rec(lambda r, c=c: r["mean_marginal_ordering_agreement_nonzero_pairs"][c]) for c in ("A", "B", "C")},
            "leave_one_component_out_changes_ensemble_pair_ordering_fraction_mean": {c: mean_rec(lambda r, c=c: r["leave_one_component_out_changes_ensemble_pair_ordering_fraction"][c]) for c in ("A", "B", "C")},
            "dominant_component_pair_fraction_mean": {c: mean_rec(lambda r, c=c: r["dominant_component_pair_fraction"][c]) for c in ("A", "B", "C")},
            "dominant_by_any_single_component_fraction_mean": mean_rec(lambda r: r["dominant_by_any_single_component_fraction"]),
            "leave_one_component_out_descriptive_primary": {
                c: aggregate_scores(rec["loo_fold_scores"][c], context.fold_index) for c in ("A", "B", "C")
            },
            "leave_one_component_out_description": "descriptive arithmetic removal of one transformed component from the unweighted sum; no retraining and never used for selection/weights",
            "per_fold": infl,
        }
    # Interpolation tie comparison block.
    interpolation_comparison = {}
    for a, b in (("V0_N00", "V0_N01"), ("V0_N02", "V0_N03")):
        na = per_config_pair_ties[a]["newly_introduced_tied_pairs_total_sum_over_components"]
        nb = per_config_pair_ties[b]["newly_introduced_tied_pairs_total_sum_over_components"]
        interpolation_comparison[f"{b}_vs_{a}"] = {
            "comparison": f"{b}_vs_{a}",
            "step_new_ties_sum_components": int(na),
            "continuous_new_ties_sum_components": int(nb),
            "new_ties_removed_by_continuous_interpolation": int(na - nb),
            "continuous_has_fewer_new_ties": bool(nb < na),
        }
    pair_tie_report = {
        **_identity(context, "m23-pair-tie-diagnostics-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "pair_framework": "corrected M20 comparable-pair conventions with midrank equivalent-pair units",
            "total_pair_instances_15fold": int(acc["V0_N00"]["pair_count"]),
            "component_tie_definition": "pair tied when two validation patients have equal raw/transformed component or ensemble prediction",
            "interpolation_comparison": interpolation_comparison,
        },
        "interpolation_comparison": interpolation_comparison,
        "per_configuration": per_config_pair_ties,
    }
    ab_report = {
        **_identity(context, "m23-ab-margin-decomposition-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "fixed_margin_bins": [[float(lo), float(hi), label] for lo, hi, label in MARGIN_BINS],
            "bin_assignment": "fixed historical K03 V0_N00 normalized A0/B0 average score |((A_i-A_j)+(B_i-B_j))/2| assigned once per comparable pair and reused for every configuration; never redefined per transformation",
            "total_pair_instances_15fold": int(acc["V0_N00"]["pair_count"]),
            "bins_sum_to_total_pair_instances_verified": True,
            "strata": strata_names,
        },
        "per_configuration": per_config_ab_margin,
    }
    complementarity_report = {
        **_identity(context, "m23-complementarity-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "reference": "V0_N00 unchanged K03 reference",
            "pair_instances_15fold": int(acc["V0_N00"]["pair_count"]),
            "diagnostic_only_no_model_weight_or_routing_change": True,
        },
        "per_configuration": per_config_complementarity,
    }
    targeted_report = {
        **_identity(context, "m23-targeted-pair-results-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "descriptive_only": True,
            "no_diagnostic_subgroup_or_pair_case_used_for_fitting_weighting_or_routing": True,
            "strata": strata_names,
        },
        "per_configuration": per_config_targeted,
    }
    influence_report = {
        **_identity(context, "m23-component-influence-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "equal_nominal_weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "covariance_attribution_not_causal": True,
            "shares_sum_to_one_verified": True,
            "negative_shares_possible": True,
            "leave_one_component_out_descriptive_only": True,
            "no_influence_ratio_optimization": True,
        },
        "per_configuration": per_config_influence,
    }
    return {
        "pair_tie_diagnostics": pair_tie_report,
        "ab_margin_decomposition": ab_report,
        "complementarity": complementarity_report,
        "targeted_pair_results": targeted_report,
        "component_influence": influence_report,
    }
