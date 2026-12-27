"""Bounded descriptive diagnostics for the independent M19R review.

All patient-level arrays remain in memory. Public outputs contain aggregate counts,
fractions and scores only. No function in this module fits a survival model,
optimizes ensemble weights, or selects a candidate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import load_m7_checkpoint, prediction_list, prediction_map
from novartis_pfs.m19.reference import build_protected_evidence_audit
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import (
    fold_registry_concordance,
    pairwise_diagnostics,
    registry_concordance_index,
)


class M19RDiagnosticError(RuntimeError):
    """Review diagnostic integrity or scope failure."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_review_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != "m19r-independent-review-v1":
        raise M19RDiagnosticError("Unexpected M19R review configuration schema")
    policy = config.get("execution_policy", {})
    prohibited_true = [
        "new_model_training",
        "new_survival_optimization",
        "ensemble_weight_optimization",
        "new_candidate_selection",
        "confirmation_access",
        "hidden_test_access",
        "full_1146_patient_diagnostics",
        "notebook_generation",
        "submission",
    ]
    if not policy.get("cpu_only") or any(policy.get(key) for key in prohibited_true):
        raise M19RDiagnosticError("M19R execution policy is not diagnostic-only")
    if config.get("authorized_population") != "frozen_974_development_only":
        raise M19RDiagnosticError("M19R must use only the frozen development population")
    return config


def _primary(scores: Mapping[tuple[int, int], float]) -> tuple[float, dict[str, float]]:
    by_repeat: dict[int, list[float]] = {}
    for (seed, _fold), score in scores.items():
        by_repeat.setdefault(seed, []).append(float(score))
    repeat_means = {str(seed): float(np.mean(values)) for seed, values in sorted(by_repeat.items())}
    return float(np.mean(list(repeat_means.values()))), repeat_means


def _prediction_payload_map(payload: Any) -> dict[str, float]:
    return prediction_map(payload)


@dataclass
class DevelopmentReviewContext:
    repo_root: Path
    config: dict[str, Any]
    contract: Any
    bundle: Any
    dev_ids: list[str]
    dev_labeled: pd.DataFrame
    raw_main_development: pd.DataFrame
    fold_index: dict[tuple[int, int], dict[str, Any]]
    m19_reference_config: dict[str, Any]


def prepare_development_context(
    repo_root: str | Path = ".",
    config_path: str | Path = "configs/m19r_independent_review.json",
) -> DevelopmentReviewContext:
    """Verify frozen M3 and return development-only aligned inputs.

    The authoritative loader necessarily reconstructs the frozen split from raw
    train.csv. No confirmation outcome, prediction, feature, or subgroup diagnostic
    is computed here; every subsequent array is restricted to development IDs.
    """

    root = Path(repo_root).resolve()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config = load_review_config(cfg_path)
    contract, bundle = verify_frozen_m3_framework(
        root / "data",
        root / config["m3_config"],
        root / config["m3_manifest"],
    )
    dev_ids = sorted(str(value) for value in bundle.confirmation.development_ids)
    if len(dev_ids) != 974:
        raise M19RDiagnosticError(f"Expected 974 development patients, found {len(dev_ids)}")
    dev_set = set(dev_ids)
    dev_labeled = bundle.labeled.loc[bundle.labeled["USUBJID"].isin(dev_set)].copy()
    dev_labeled = dev_labeled.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    if len(dev_labeled) != 974 or set(dev_labeled["USUBJID"]) != dev_set:
        raise M19RDiagnosticError("Development target alignment failure")
    raw = pd.read_csv(root / "data/train.csv", dtype=str)
    raw_development = raw.loc[raw["USUBJID"].astype(str).isin(dev_set)].copy()
    raw_development = raw_development.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    if len(raw_development) != 974:
        raise M19RDiagnosticError("Development raw-main alignment failure")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(value) for value in fold.validation_ids)
            train_ids = sorted(str(value) for value in fold.training_ids)
            if not set(val_ids).issubset(dev_set) or not set(train_ids).issubset(dev_set):
                raise M19RDiagnosticError(f"Non-development patient in frozen fold {key}")
            fold_index[key] = {
                "train_ids": train_ids,
                "val_ids": val_ids,
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M19RDiagnosticError("Expected exactly 15 frozen outer folds")
    m19_reference = json.loads((root / config["m19_reference_config"]).read_text(encoding="utf-8"))
    return DevelopmentReviewContext(
        repo_root=root,
        config=config,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        dev_labeled=dev_labeled,
        raw_main_development=raw_development,
        fold_index=fold_index,
        m19_reference_config=m19_reference,
    )


def load_verified_k03_oof(context: DevelopmentReviewContext) -> dict[tuple[int, int], dict[str, Any]]:
    """Reconstruct accepted K03/component OOF arrays from checksum-verified M7 files."""

    reference = context.m19_reference_config["reference_k03"]
    component_order = list(reference["component_order"])
    component_ids = dict(reference["component_m7_candidate_ids"])
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        train_ids = list(meta["train_ids"])
        raw_components: dict[str, np.ndarray] = {}
        normalized_components: dict[str, np.ndarray] = {}
        training_references: dict[str, np.ndarray] = {}
        ecdf_diagnostics: dict[str, Any] = {}
        for component in component_order:
            checkpoint = load_m7_checkpoint(
                context.repo_root,
                reference,
                component_ids[component],
                key,
                str(meta["expected"]["fingerprint"]),
            )
            pred_map = _prediction_payload_map(checkpoint["clean_predictions"])
            raw = prediction_list(val_ids, pred_map)
            train_ref = np.asarray(checkpoint["training_reference_scores"], dtype=float)
            if len(train_ref) != len(train_ids) or not np.isfinite(train_ref).all():
                raise M19RDiagnosticError(f"Invalid training reference for {component}:{key}")
            normalizer = TrainingReferenceECDF.fit(train_ref)
            normalized = np.asarray(normalizer.transform(raw), dtype=float)
            if not np.isfinite(normalized).all():
                raise M19RDiagnosticError(f"Invalid normalized OOF for {component}:{key}")
            raw_components[component] = raw
            normalized_components[component] = normalized
            training_references[component] = train_ref
            sorted_val = np.sort(raw)
            sorted_ref = np.sort(train_ref)
            validation_ties = len(raw) - len(np.unique(raw))
            normalized_ties = len(normalized) - len(np.unique(normalized))
            outside = (raw < sorted_ref[0]) | (raw > sorted_ref[-1])
            ecdf_diagnostics[component] = {
                "training_n": int(len(train_ref)),
                "training_unique_values": int(len(np.unique(train_ref))),
                "training_tie_excess": int(len(train_ref) - len(np.unique(train_ref))),
                "training_tie_excess_fraction": float((len(train_ref) - len(np.unique(train_ref))) / len(train_ref)),
                "validation_raw_tie_excess": int(validation_ties),
                "validation_normalized_tie_excess": int(normalized_ties),
                "validation_normalized_tie_excess_fraction": float(normalized_ties / len(raw)),
                "validation_outside_training_range_count": int(outside.sum()),
                "validation_outside_training_range_fraction": float(outside.mean()),
                "validation_normalized_min": float(normalized.min()),
                "validation_normalized_max": float(normalized.max()),
                "validation_normalized_mean": float(normalized.mean()),
                "validation_normalized_median": float(np.median(normalized)),
                "validation_raw_min": float(sorted_val[0]),
                "validation_raw_max": float(sorted_val[-1]),
                "training_raw_min": float(sorted_ref[0]),
                "training_raw_max": float(sorted_ref[-1]),
            }
        ensemble = np.mean(np.vstack([normalized_components[name] for name in component_order]), axis=0)
        times = context.dev_labeled.set_index("USUBJID").loc[val_ids, "days"].to_numpy(dtype=float)
        events = context.dev_labeled.set_index("USUBJID").loc[val_ids, "event"].to_numpy(dtype=int)
        for component in component_order:
            raw = raw_components[component]
            normalized = normalized_components[component]
            admissible, _units, _later, _equal = admissible_pair_units(times, events, raw)
            raw_tied = admissible & (raw[:, None] == raw[None, :])
            normalized_tied = admissible & (normalized[:, None] == normalized[None, :])
            created = normalized_tied & ~raw_tied
            train_times = context.dev_labeled.set_index("USUBJID").loc[train_ids, "days"].to_numpy(dtype=float)
            train_events = context.dev_labeled.set_index("USUBJID").loc[train_ids, "event"].to_numpy(dtype=int)
            training_c = fold_registry_concordance(
                train_times, training_references[component], train_events
            ).c_index
            validation_c = fold_registry_concordance(times, raw, events).c_index
            ecdf_diagnostics[component].update({
                "training_reference_in_sample_c_index": float(training_c),
                "validation_component_c_index": float(validation_c),
                "training_minus_validation_c_index": float(training_c - validation_c),
                "validation_comparable_raw_prediction_tie_pairs": int(raw_tied.sum()),
                "validation_comparable_normalized_prediction_tie_pairs": int(normalized_tied.sum()),
                "validation_comparable_tie_pairs_created_by_ecdf": int(created.sum()),
            })
        score = fold_registry_concordance(times, ensemble, events)
        if int(score.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
            raise M19RDiagnosticError(f"Comparable-pair mismatch at {key}")
        folds[key] = {
            "val_ids": val_ids,
            "train_ids": train_ids,
            "times": times,
            "events": events,
            "raw_components": raw_components,
            "normalized_components": normalized_components,
            "training_references": training_references,
            "ecdf_diagnostics": ecdf_diagnostics,
            "ensemble": ensemble,
            "clean_c_index": float(score.c_index),
        }
    clean_scores = {key: float(value["clean_c_index"]) for key, value in folds.items()}
    primary, _ = _primary(clean_scores)
    expected = float(context.config["expected_k03_clean_primary"])
    if abs(primary - expected) > float(context.config["numerical_tolerance"]):
        raise M19RDiagnosticError(f"K03 reconstruction mismatch: {primary} != {expected}")
    return folds


def admissible_pair_units(
    times: Sequence[float],
    events: Sequence[int],
    predictions: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (admissible, concordance-unit, later-event, equal-time) matrices.

    The event anchor is the row patient. Concordance units are 1, 0.5, or 0.
    This implementation mirrors the authoritative Harrell convention and is
    intended only for descriptive decomposition of existing predictions.
    """

    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(predictions, dtype=float)
    if t.ndim != 1 or e.shape != t.shape or r.shape != t.shape or len(t) == 0:
        raise M19RDiagnosticError("Invalid pair-decomposition input shapes")
    if not np.isfinite(t).all() or not np.isfinite(r).all() or not np.isin(e, [0, 1]).all():
        raise M19RDiagnosticError("Invalid pair-decomposition values")
    later_event = (e[None, :] == 1) & (t[None, :] > t[:, None])
    later_or_equal_censor = (e[None, :] == 0) & (t[None, :] >= t[:, None])
    admissible = (e[:, None] == 1) & (later_event | later_or_equal_censor)
    units = np.zeros((len(t), len(t)), dtype=float)
    units[admissible & (r[:, None] > r[None, :])] = 1.0
    units[admissible & (r[:, None] == r[None, :])] = 0.5
    equal_time = admissible & (t[None, :] == t[:, None])
    return admissible, units, later_event, equal_time


def _category_summaries(
    times: np.ndarray,
    events: np.ndarray,
    predictions: np.ndarray,
    groups: Mapping[str, np.ndarray],
    gap_bins: Sequence[int],
) -> dict[str, tuple[int, float]]:
    admissible, units, later_event, equal_time = admissible_pair_units(times, events, predictions)
    categories: dict[str, np.ndarray] = {
        "all": admissible,
        "event_event": admissible & later_event,
        "event_censor": admissible & ~later_event,
        "event_censor_equal_time": admissible & equal_time,
        "event_event_or_censor_strict_later": admissible & ~equal_time,
    }
    gap = times[None, :] - times[:, None]
    edges = [0.0, *[float(value) for value in gap_bins], np.inf]
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        if index == 0:
            mask = (gap >= lower) & (gap <= upper)
            label = f"gap_0_to_{int(upper)}"
        elif np.isinf(upper):
            mask = gap > lower
            label = f"gap_gt_{int(lower)}"
        else:
            mask = (gap > lower) & (gap <= upper)
            label = f"gap_{int(lower)+1}_to_{int(upper)}"
        categories[label] = admissible & mask
        if not np.any(categories[label]):
            categories[label] = np.zeros_like(admissible)
    for axis, labels in groups.items():
        same = labels[:, None] == labels[None, :]
        categories[f"{axis}__same_group"] = admissible & same
        categories[f"{axis}__cross_group"] = admissible & ~same
        for value in sorted(set(labels.tolist())):
            both = (labels[:, None] == value) & (labels[None, :] == value)
            categories[f"{axis}__within_{value}"] = admissible & both
    result: dict[str, tuple[int, float]] = {}
    for name, mask in categories.items():
        count = int(mask.sum())
        result[name] = (count, float(units[mask].sum()))
    return result


def _development_groups(context: DevelopmentReviewContext, val_ids: Sequence[str]) -> dict[str, np.ndarray]:
    main = context.raw_main_development.set_index("USUBJID").loc[list(val_ids)]
    stage = pd.to_numeric(main["STAGEINIT"], errors="coerce").to_numpy(dtype=float)
    age = pd.to_numeric(main["AGEGROUP"], errors="coerce").to_numpy(dtype=float)
    # Use an existing accepted, fixed baseline ECOG rule: latest valid patient-day <=0;
    # same-day conflicting ordinal values are ambiguous/missing.
    ecog = pd.read_csv(context.repo_root / "data/train/ECOG.csv", dtype=str)
    ecog = ecog.loc[ecog["USUBJID"].astype(str).isin(set(val_ids))].copy()
    ecog["ECOGDAY"] = pd.to_numeric(ecog["ECOGDAY"], errors="coerce")
    ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce")
    baseline_by_id: dict[str, float] = {}
    for pid, patient in ecog.groupby("USUBJID", sort=True):
        baseline = patient.loc[(patient["ECOGDAY"] <= 0) & patient["ECOG"].notna()]
        if baseline.empty:
            continue
        day = float(baseline["ECOGDAY"].max())
        values = sorted(set(baseline.loc[baseline["ECOGDAY"] == day, "ECOG"].tolist()))
        if len(values) == 1:
            baseline_by_id[str(pid)] = float(values[0])
    ecog_values = np.asarray([baseline_by_id.get(str(pid), np.nan) for pid in val_ids], dtype=float)
    return {
        "initial_stage_iv": np.asarray(["missing" if not np.isfinite(v) else ("IV" if v == 8 else "below_IV") for v in stage]),
        "age_70_or_older": np.asarray(["missing" if not np.isfinite(v) else ("70_or_older" if v >= 4 else "under_70") for v in age]),
        "baseline_ecog_ge_1": np.asarray(["missing_or_ambiguous" if not np.isfinite(v) else ("ge_1" if v >= 1 else "0") for v in ecog_values]),
    }


def build_pair_decomposition(
    context: DevelopmentReviewContext,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    component_names = ["ensemble", *context.m19_reference_config["reference_k03"]["component_order"]]
    output: dict[str, Any] = {
        "scope": "existing verified OOF only; no model or weight fitting",
        "interpretation": "Per-repeat category ratios pool pair counts within each repeat and are then averaged across repeats. This is a pair-count-weighted decomposition, not the primary mean-of-fold C-index. Fifteen-fold totals reuse each development patient once per repeat and are not independent observations.",
        "event_censor_gap_note": "For a censored later patient, the time gap is a lower bound on the unobserved progression-time separation.",
        "components": {},
    }
    for component in component_names:
        repeat_accumulator: dict[int, dict[str, list[float]]] = {}
        fold_scores: dict[tuple[int, int], float] = {}
        total_counts: dict[str, int] = {}
        total_units: dict[str, float] = {}
        for key, fold in folds.items():
            predictions = fold["ensemble"] if component == "ensemble" else fold["normalized_components"][component]
            groups = _development_groups(context, fold["val_ids"])
            summary = _category_summaries(
                fold["times"], fold["events"], predictions, groups,
                context.config["pair_time_gap_bins_days"],
            )
            seed = int(key[0])
            accumulator = repeat_accumulator.setdefault(seed, {})
            for category, (count, units) in summary.items():
                pair = accumulator.setdefault(category, [0.0, 0.0])
                pair[0] += count
                pair[1] += units
                total_counts[category] = total_counts.get(category, 0) + count
                total_units[category] = total_units.get(category, 0.0) + units
            fold_scores[key] = float(fold_registry_concordance(
                fold["times"], predictions, fold["events"]
            ).c_index)
        category_rows: dict[str, Any] = {}
        for category in sorted(total_counts):
            repeat_ratios = []
            repeat_support = {}
            for seed, accumulator in sorted(repeat_accumulator.items()):
                count, units = accumulator[category]
                repeat_support[str(seed)] = {"pairs": int(count), "concordance_units": units}
                if count > 0:
                    repeat_ratios.append(units / count)
            category_rows[category] = {
                "pairs_15_fold_total": int(total_counts[category]),
                "concordance_units_15_fold_total": total_units[category],
                "fraction_of_all_pairs_15_fold_total": float(total_counts[category] / total_counts["all"]),
                "repeat_mean_pair_weighted_concordance": float(np.mean(repeat_ratios)) if repeat_ratios else None,
                "repeat_support": repeat_support,
            }
        primary, repeat_means = _primary(fold_scores)
        output["components"][component] = {
            "primary_mean_of_fold_c_index": primary,
            "repeat_mean_c_index": repeat_means,
            "categories": category_rows,
        }
    return output


def build_ecdf_summary(folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    components = list(next(iter(folds.values()))["ecdf_diagnostics"])
    result: dict[str, Any] = {
        "scope": "descriptive diagnostics of accepted in-sample training-reference ECDFs; no new normalization fitted for candidate selection",
        "interpretation": "ECDF preserves each component's ranks on its training reference but changes validation spacing and can create additional ties. Out-of-range values map to empirical tails; this is not probability calibration.",
        "components": {},
    }
    for component in components:
        rows = [fold["ecdf_diagnostics"][component] for fold in folds.values()]
        numeric_means = {}
        for field in (
            "training_tie_excess_fraction",
            "validation_normalized_tie_excess_fraction",
            "validation_outside_training_range_fraction",
            "validation_normalized_mean",
            "validation_normalized_median",
            "training_reference_in_sample_c_index",
            "validation_component_c_index",
            "training_minus_validation_c_index",
        ):
            numeric_means[field] = {
                "mean": float(np.mean([row[field] for row in rows])),
                "min": float(np.min([row[field] for row in rows])),
                "max": float(np.max([row[field] for row in rows])),
            }
        result["components"][component] = {
            "folds": len(rows),
            "training_reference_sizes": {
                "min": int(min(row["training_n"] for row in rows)),
                "max": int(max(row["training_n"] for row in rows)),
            },
            **numeric_means,
            "validation_normalized_tie_excess_total": int(sum(row["validation_normalized_tie_excess"] for row in rows)),
            "validation_raw_tie_excess_total": int(sum(row["validation_raw_tie_excess"] for row in rows)),
            "validation_outside_training_range_total": int(sum(row["validation_outside_training_range_count"] for row in rows)),
            "validation_comparable_raw_prediction_tie_pairs_total": int(sum(row["validation_comparable_raw_prediction_tie_pairs"] for row in rows)),
            "validation_comparable_normalized_prediction_tie_pairs_total": int(sum(row["validation_comparable_normalized_prediction_tie_pairs"] for row in rows)),
            "validation_comparable_tie_pairs_created_by_ecdf_total": int(sum(row["validation_comparable_tie_pairs_created_by_ecdf"] for row in rows)),
            "validation_comparable_tie_pairs_created_by_ecdf_fraction_of_183536": float(sum(row["validation_comparable_tie_pairs_created_by_ecdf"] for row in rows) / 183536),
        }
    return result


def _main_family(column: str) -> str:
    prefixes = (
        ("SAE", "serious_adverse_events"),
        ("CTC", "grade_ge_3_adverse_events"),
        ("MH", "medical_history"),
        ("CM", "concomitant_medication"),
        ("THERAPY", "current_therapy"),
        ("METALOC", "metastatic_sites"),
        ("RECSTATUS", "receptor_slots"),
    )
    for prefix, family in prefixes:
        if column.startswith(prefix):
            return family
    if column in {"AGEGROUP", "MENOSTAT", "ETHNIC"}:
        return "demographics"
    if column.startswith("STAGE") or column in {"META", "LOC", "HISTGRAD", "AEACNRIB"}:
        return "disease_histology"
    return "other_documented"


def build_development_coverage(context: DevelopmentReviewContext) -> tuple[dict[str, Any], pd.DataFrame]:
    """Bounded covariate-only development coverage audit; outcomes are not used."""

    frame = context.raw_main_development
    rows: list[dict[str, Any]] = []
    for column in frame.columns:
        if column in {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}:
            continue
        series = frame[column]
        nonmissing = series.notna() & (series.astype(str).str.strip() != "")
        numeric = pd.to_numeric(series.where(nonmissing), errors="coerce")
        nonzero = numeric.notna() & (numeric != 0)
        rows.append({
            "feature": column,
            "family": _main_family(column),
            "nonmissing_n": int(nonmissing.sum()),
            "nonmissing_fraction": float(nonmissing.mean()),
            "unique_nonmissing_values": int(series.loc[nonmissing].nunique()),
            "numeric_nonzero_n": int(nonzero.sum()),
            "numeric_nonzero_fraction_of_974": float(nonzero.sum() / len(frame)),
            "numeric_min": float(numeric.min()) if numeric.notna().any() else None,
            "numeric_max": float(numeric.max()) if numeric.notna().any() else None,
        })
    coverage = pd.DataFrame(rows).sort_values(["family", "feature"], kind="mergesort").reset_index(drop=True)
    family_summary = {}
    for family, group in coverage.groupby("family", sort=True):
        family_summary[str(family)] = {
            "columns": int(len(group)),
            "nonmissing_fraction_min": float(group["nonmissing_fraction"].min()),
            "nonmissing_fraction_median": float(group["nonmissing_fraction"].median()),
            "nonmissing_fraction_max": float(group["nonmissing_fraction"].max()),
            "zero_nonmissing_columns": int((group["nonmissing_n"] == 0).sum()),
            "zero_nonzero_columns": int((group["numeric_nonzero_n"] == 0).sum()),
            "single_nonmissing_value_columns": int((group["unique_nonmissing_values"] <= 1).sum()),
        }
    supplementary = {}
    day_columns = {
        "ECOG": "ECOGDAY", "VS": "VSTESTDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY",
        "PriorMED": "PTMEDSTARTDAY", "PriorRAD": "RADIOSTARTDAY", "PriorSUR": "SURGERYDAY",
    }
    dev_set = set(context.dev_ids)
    for table, day_column in day_columns.items():
        data = pd.read_csv(context.repo_root / f"data/train/{table}.csv", dtype=str)
        data = data.loc[data["USUBJID"].astype(str).isin(dev_set)].copy()
        days = pd.to_numeric(data[day_column], errors="coerce")
        supplementary[table] = {
            "rows": int(len(data)),
            "patients_with_records": int(data["USUBJID"].nunique()),
            "patient_coverage_fraction_of_974": float(data["USUBJID"].nunique() / 974),
            "day_min": float(days.min()) if days.notna().any() else None,
            "day_max": float(days.max()) if days.notna().any() else None,
            "rows_day_le_0": int((days <= 0).sum()),
            "rows_day_1_to_99": int(((days > 0) & (days <= 99)).sum()),
            "rows_day_gt_99": int((days > 99).sum()),
            "day_missing_rows": int(days.isna().sum()),
        }
    summary = {
        "scope": "covariate-only frozen 974 development diagnostics; no outcome-aware selection",
        "main_columns_audited": int(len(coverage)),
        "families": family_summary,
        "supplementary_tables": supplementary,
        "no_post_day_99_supplementary_rows": all(item["rows_day_gt_99"] == 0 for item in supplementary.values()),
    }
    return summary, coverage


def verify_metric_and_landmark_semantics(context: DevelopmentReviewContext, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    first = folds[sorted(folds)[0]]
    absolute = fold_registry_concordance(first["times"], first["ensemble"], first["events"])
    relative = registry_concordance_index(first["times"] - 99.0, first["ensemble"], first["events"], require_landmark=False)
    synthetic_cases = {
        "event_event_time_tie_excluded": ([100.0, 100.0, 200.0], [1, 1, 0], [0.9, 0.8, 0.1]),
        "event_censor_equal_time_comparable": ([100.0, 100.0], [1, 0], [0.9, 0.1]),
        "prediction_tie_half_credit": ([100.0, 200.0], [1, 0], [0.5, 0.5]),
        "censor_before_event_not_comparable": ([100.0, 200.0], [0, 1], [0.1, 0.9]),
        "two_censored_not_comparable": ([100.0, 200.0], [0, 0], [0.1, 0.2]),
    }
    expected_pairs = {
        "event_event_time_tie_excluded": 2,
        "event_censor_equal_time_comparable": 1,
        "prediction_tie_half_credit": 1,
        "censor_before_event_not_comparable": 0,
        "two_censored_not_comparable": 0,
    }
    case_results = {}
    for name, (times, events, predictions) in synthetic_cases.items():
        diagnostics = pairwise_diagnostics(times, predictions, events)
        expected = expected_pairs[name]
        if diagnostics.comparable_pairs != expected:
            raise M19RDiagnosticError(f"Synthetic metric pair-count failure: {name}")
        case_results[name] = {
            "comparable_pairs": diagnostics.comparable_pairs,
            "c_index": diagnostics.c_index,
            "tied_prediction_pairs": diagnostics.tied_pairs,
        }
    if case_results["prediction_tie_half_credit"]["c_index"] != 0.5:
        raise M19RDiagnosticError("Prediction tie did not receive half credit")
    return {
        "absolute_vs_landmark_relative_first_fold_max_abs_c_index_diff": float(abs(absolute.c_index - relative.c_index)),
        "absolute_first_fold_c_index": float(absolute.c_index),
        "landmark_offset_days": 99.0,
        "order_and_ties_preserved_by_constant_offset": True,
        "official_scoring_uses_absolute_progressday": True,
        "synthetic_cases": case_results,
        "official_metric_source": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS), independently checked by pairwise oracle",
    }


def verify_protected_artifacts(context: DevelopmentReviewContext) -> dict[str, Any]:
    notebook = context.repo_root / context.config["third_party_notebook"]
    actual = sha256_file(notebook)
    if actual != context.config["third_party_notebook_sha256"]:
        raise M19RDiagnosticError("Third-party notebook hash mismatch")
    proxy = SimpleNamespace(
        repo_root=context.repo_root,
        config=context.m19_reference_config,
    )
    evidence = build_protected_evidence_audit(proxy)
    return {
        "all_checks_passed": bool(evidence["all_checks_passed"]),
        "m19_protected_tracked_files": evidence["broader_independent_verification"]["m19_config_protected_tracked_files_count"],
        "raw_csv_files_verified": evidence["broader_independent_verification"]["raw_csv_files_verified"],
        "private_m9_4b_artifacts_hash_only_verified": evidence["broader_independent_verification"]["private_m9_4b_artifacts_hash_verified"],
        "private_contents_parsed": False,
        "third_party_notebook_sha256": actual,
        "third_party_notebook_modified": False,
        "submission_csv_absent": not (context.repo_root / "submission.csv").exists(),
    }


def build_diagnostic_bundle(context: DevelopmentReviewContext) -> tuple[dict[str, Any], pd.DataFrame]:
    folds = load_verified_k03_oof(context)
    coverage_summary, coverage_frame = build_development_coverage(context)
    bundle = {
        "schema_version": "m19r-development-diagnostic-bundle-v1",
        "review_checkpoint": "420dc358df2f39eedf933748a308c570778efd76",
        "scope": {
            "development_patients": len(context.dev_ids),
            "frozen_folds": len(folds),
            "confirmation_access": False,
            "hidden_test_access": False,
            "new_model_training": False,
            "new_survival_optimization": False,
            "new_candidate_selection": False,
            "aggregate_only_no_patient_identifiers": True,
        },
        "metric_verification": verify_metric_and_landmark_semantics(context, folds),
        "k03_pair_decomposition": build_pair_decomposition(context, folds),
        "ecdf_summary": build_ecdf_summary(folds),
        "development_coverage": coverage_summary,
    }
    return bundle, coverage_frame
