from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m30_1.config import (
    PANEL_IDS,
    REFERENCE_IDS,
    STRESS_STATES,
    TRANSFER_PROXY_8,
    M301ConfigError,
    load_m30_1_config,
)
from novartis_pfs.m30_1.consistency import verify_bootstrap_observed
from novartis_pfs.m30_1.correction import run_corrected_bootstrap
from novartis_pfs.m30_1.oracle import (
    independent_admissible_pairs,
    independent_bootstrap_weights,
    independent_fold_concordance,
    independent_bootstrap,
)
from novartis_pfs.m30_1.scenario import (
    M301ScenarioError,
    assert_no_accidental_clean_substitution,
    resolve_scenario_predictions,
    validate_scenario_panel_integrity,
)


def _synthetic_fold_payloads():
    keys = [(2027, 0), (2027, 1), (2028, 0), (2029, 0)]
    n = 24
    payloads = {}
    base_arrays = {}
    rng = np.random.default_rng(7)
    for ki, key in enumerate(keys):
        # Use a deterministic outcome configuration with events and censorings.
        events = np.asarray([1 if i % 3 != 0 else 0 for i in range(n)], dtype=int)
        times = np.asarray([100 + 37 * ((i * 5) % 17) for i in range(n)], dtype=float)
        val_ids = [f"P{i:03d}" for i in range(n)]
        len_ids = len(val_ids)
        clean = {}
        for rid in PANEL_IDS:
            clean[rid] = rng.normal(size=len_ids)
        # Make one candidate clearly worse than REF_K06 in clean and better in all transfer stresses.
        # Higher risk means earlier progression; use -time as a strong ranking signal.
        truth = -times + 0.001 * np.arange(len_ids)
        clean["REF_K06"] = clean["REF_K05_P3"] = truth.copy()
        clean["ENS_K06_RMST_COMPACT"] = -truth  # opposite order: negative clean delta
        scenario_panels = {"clean": clean}
        prov = {"clean": {
            "F1_COMPACT": {"scenario_id": "clean", "query_ids_sha256": "valhash", "frame_sha256": "clean-frame"},
            "F2_SHARED_TRANSFER": {"scenario_id": "clean", "query_ids_sha256": "valhash", "frame_sha256": "clean-frame"},
            "F3_PUBLIC_REFERENCE_SAFE": {"scenario_id": "clean", "query_ids_sha256": "valhash", "frame_sha256": "clean-frame"},
        }}
        for sid in STRESS_STATES:
            if sid == "clean":
                continue
            # 31 changed-input scenarios and 13 legitimate identical-input no-ops.
            changed = sid not in {"S01", "S04", "M12C_S_TOXICITY_ABSENT"}
            panel = {}
            for rid in PANEL_IDS:
                if rid == "REF_K06":
                    arr = -truth + 0.02 * rng.normal(size=len_ids) if changed else clean[rid].copy()
                elif rid == "REF_K05_P3":
                    arr = -truth + 0.02 * rng.normal(size=len_ids) if changed else clean[rid].copy()
                elif rid == "ENS_K06_RMST_COMPACT":
                    arr = truth + 0.02 * rng.normal(size=len_ids) if changed else clean[rid].copy()
                else:
                    arr = rng.normal(size=len_ids) if changed else clean[rid].copy()
                panel[rid] = arr
            scenario_panels[sid] = panel
            prov[sid] = {
                rep: {
                    "scenario_id": sid,
                    "query_ids_sha256": "valhash",
                    "frame_sha256": "stressed-frame" if changed else "clean-frame",
                }
                for rep in ("F1_COMPACT", "F2_SHARED_TRANSFER", "F3_PUBLIC_REFERENCE_SAFE")
            }
        payloads[key] = {
            "fold_key": f"{key[0]}:{key[1]}",
            "val_membership_sha256": "valhash",
            "scenario_panel_predictions": scenario_panels,
            "scenario_input_provenance": prov,
        }
        base_arrays[key] = (val_ids, events, times)
    return payloads, base_arrays


def _synthetic_context(payloads, base_arrays):
    dev_ids = sorted({pid for val_ids, _, _ in base_arrays.values() for pid in val_ids})
    target = {}
    for val_ids, events, times in base_arrays.values():
        for pid, e, t in zip(val_ids, events, times):
            target[pid] = (int(e), float(t))
    strata = [f"e{target[p][0]}" for p in dev_ids]
    fold_index = {}
    for key, (val_ids, events, times) in base_arrays.items():
        a, b = independent_admissible_pairs(events, times)
        fold_index[key] = {
            "val_ids": list(val_ids),
            "repeat_index": [2027, 2028, 2029].index(key[0]),
            "expected": {"comparable_pairs": int(len(a))},
        }
    return SimpleNamespace(
        fold_index=fold_index, dev_ids=dev_ids, dev_target_lookup=target,
        dev_target_strata=strata,
    )


def _all_scenario_arrays(payloads):
    return {
        sid: {
            rid: {key: np.asarray(payloads[key]["scenario_panel_predictions"][sid][rid], dtype=float) for key in payloads}
            for rid in PANEL_IDS
        }
        for sid in STRESS_STATES
    }


def test_config_loader_rejects_mutation(tmp_path: Path):
    cfg = json.loads((ROOT / "configs/m30_1_bootstrap_reporting_correction.json").read_text())
    cfg2 = copy.deepcopy(cfg)
    cfg2["bootstrap_contract"]["replicates"] = 1999
    p = tmp_path / "mutated.json"
    p.write_text(json.dumps(cfg2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(M301ConfigError):
        load_m30_1_config(p)


def test_independent_concordance_tie_and_event_conventions():
    # Event at t=1 should be ranked above censor at t=2 and events at t=3.
    events = np.array([1, 0, 1, 0])
    times = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([4.0, 1.0, 2.0, 1.0])
    a, b = independent_admissible_pairs(events, times)
    # pairs: (0,1),(0,2),(0,3) equal-time event/censor (0,1) allowed censor at 2>1? yes; event-event 0<2;
    # pair (2,3) censor at 4>=3; event at 1 vs censor at 2.0 and 4.0; event 2 vs censor 3.
    assert len(a) == 4
    c, npairs = independent_fold_concordance(events, times, pred)
    assert npairs == 4
    # (0,1): 4>1 concordant; (0,2):4>2 concordant; (0,3):4>1 concordant; (2,3):2>1 concordant
    assert c == pytest.approx(1.0)
    ties = independent_fold_concordance(events, times, np.ones(4))
    assert ties == (0.5, 4)


def test_scenario_resolution_rejects_missing_unknown_swapped_and_substituted():
    payloads, base = _synthetic_fold_payloads()
    # Unknown scenario.
    with pytest.raises(M301ScenarioError):
        resolve_scenario_predictions(payloads, scenario_id="UNKNOWN")
    # Missing scenario in one fold.
    p2 = copy.deepcopy(payloads)
    del p2[(2027, 0)]["scenario_panel_predictions"]["S05d_longitudinal_absent"]
    with pytest.raises(M301ScenarioError):
        resolve_scenario_predictions(p2, scenario_id="S05d_longitudinal_absent")
    # Swapped/misidentified scenario provenance.
    p3 = copy.deepcopy(payloads)
    sid_a, sid_b = "S05d_longitudinal_absent", "S05c_ecg_and_qol_absent"
    p3[(2027, 0)]["scenario_input_provenance"][sid_a]["F1_COMPACT"]["scenario_id"] = sid_b
    with pytest.raises(M301ScenarioError):
        resolve_scenario_predictions(p3, scenario_id=sid_a)
    # Candidate arrays replaced by clean arrays for a changed-input scenario.
    p4 = copy.deepcopy(payloads)
    clean_arrays = resolve_scenario_predictions(p4, scenario_id="clean")
    bad_arrays = {
        rid: {key: clean_arrays[rid][key].copy() for key in p4}
        for rid in PANEL_IDS
    }
    with pytest.raises(M301ScenarioError):
        assert_no_accidental_clean_substitution(p4, sid_a, bad_arrays, clean_arrays=clean_arrays)
    p5 = copy.deepcopy(payloads)
    for key in p5:
        p5[key]["scenario_panel_predictions"][sid_a] = copy.deepcopy(p5[key]["scenario_panel_predictions"]["clean"])
    with pytest.raises(M301ScenarioError):
        validate_scenario_panel_integrity(p5)
    # Legitimate exact no-op is accepted and reported.
    p6 = copy.deepcopy(payloads)
    for key in p6:
        p6[key]["scenario_panel_predictions"]["S01"] = copy.deepcopy(p6[key]["scenario_panel_predictions"]["clean"])
    integrity = validate_scenario_panel_integrity(p6)
    assert integrity["status"] == "PASS"
    assert "S01" in integrity["identical_input_legitimate_noop_scenarios"]


def test_corrected_bootstrap_scenario_aware_and_mutation_detects_old_defect():
    payloads, base = _synthetic_fold_payloads()
    context = _synthetic_context(payloads, base)
    arrays = _all_scenario_arrays(payloads)
    # Use rounds 2027 and 2028 only; run_corrected_bootstrap supports arbitrary fold keys/repeats.
    context.fold_index = {k: v for k, v in context.fold_index.items() if k[0] in (2027, 2028)}
    for sid in arrays:
        for rid in PANEL_IDS:
            arrays[sid][rid] = {k: v for k, v in arrays[sid][rid].items() if k in context.fold_index}
    payloads2 = {k: v for k, v in payloads.items() if k in context.fold_index}
    # Build independent scenario primaries via oracle helper.
    from novartis_pfs.m30_1.oracle import independent_scenario_primaries

    prim = independent_scenario_primaries(context, arrays, ("clean",) + TRANSFER_PROXY_8)
    corrected = run_corrected_bootstrap(
        context, arrays, prim, replicates=80, seed=123, chunk_size=20
    )
    # Transfer observed must be scenario mean, not clean primary.
    abs_int = next(
        x for x in corrected["intervals"]
        if x["comparison_type"] == "transfer_proxy_mean_absolute"
        and x["candidate"] == "ENS_K06_RMST_COMPACT"
    )
    sc_mean = float(np.mean([prim[s]["ENS_K06_RMST_COMPACT"] for s in TRANSFER_PROXY_8]))
    assert abs(abs_int["observed"] - sc_mean) <= 1e-12
    assert abs(abs_int["observed"] - prim["clean"]["ENS_K06_RMST_COMPACT"]) > 1e-6
    # Transfer delta positive while clean delta negative (synthetic design).
    clean_delta = prim["clean"]["ENS_K06_RMST_COMPACT"] - prim["clean"]["REF_K06"]
    transfer_delta = sc_mean - float(np.mean([prim[s]["REF_K06"] for s in TRANSFER_PROXY_8]))
    assert clean_delta < 0.0 < transfer_delta
    tr_int = next(
        x for x in corrected["intervals"]
        if x["comparison_type"] == "transfer_proxy_mean_delta_vs_REF_K06"
        and x["candidate"] == "ENS_K06_RMST_COMPACT"
    )
    assert abs(tr_int["observed"] - transfer_delta) <= 1e-12
    # Independent bootstrap matches corrected.
    indep = independent_bootstrap(context, arrays, prim, replicates=80, seed=123)
    assert np.max(np.abs(np.asarray(corrected["_rep_col"]) - indep["rep_col"])) <= 1e-12
    # Mutation: reintroduce original M30 defect (observed replaced by clean value).
    robustness = {
        "scenario_primaries_by_row": {
            rid: {sid: float(prim[sid][rid]) for sid in ("clean",) + TRANSFER_PROXY_8}
            for rid in PANEL_IDS
        }
    }
    bad = copy.deepcopy(corrected)
    for it in bad["intervals"]:
        if it["comparison_type"] == "transfer_proxy_mean_absolute":
            it["observed"] = float(prim["clean"][it["candidate"]])
        elif it["comparison_type"].startswith("transfer_proxy_mean_delta_vs_"):
            ref = it["comparator"]
            it["observed"] = float(prim["clean"][it["candidate"]] - prim["clean"][ref])
    failures = verify_bootstrap_observed({"bootstrap": bad}, robustness)
    assert any("transfer_absolute_observed_point" in f for f in failures)
    assert any("transfer_delta_observed_point" in f for f in failures)


def test_independent_bootstrap_weights_match_accepted_protocol():
    from novartis_pfs.modeling.bootstrap import build_bootstrap_weights

    ids = [f"P{i:02d}" for i in range(15)]
    strata = ["e1_a" if i % 2 else "e0_b" for i in range(15)]
    a_ids, a_w = build_bootstrap_weights(ids, strata, n_resamples=37, seed=99)
    i_ids, i_w = independent_bootstrap_weights(ids, strata, n_resamples=37, seed=99)
    assert a_ids == i_ids
    assert np.array_equal(a_w, i_w)
