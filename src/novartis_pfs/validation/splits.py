"""Frozen confirmation partition and repeated nested patient-level CV splits."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.data.inventory import inventory_dataset
from novartis_pfs.data.loader import load_table

from .metric import comparable_pair_count

ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")
EVENT_VALUES = (0, 1)


class ConfigError(ValueError):
    """Invalid M3 validation configuration."""


class SplitError(ValueError):
    """Split construction or invariant failure."""


def load_validation_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Validation configuration not found: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON validation configuration: {config_path}") from exc
    required = {
        "seeds",
        "confirmation",
        "outer_cv",
        "inner_cv",
        "time_strata",
        "evaluation",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ConfigError(f"Validation configuration missing keys: {', '.join(missing)}")
    strata = config["time_strata"]
    if not isinstance(strata, list) or len(strata) != 5:
        raise ConfigError("time_strata must define five ordered strata")
    previous_upper: float | None = 99.0
    labels = set()
    for idx, item in enumerate(strata):
        label = item.get("label")
        lower = item.get("lower_exclusive")
        upper = item.get("upper_inclusive")
        if not label or label in labels:
            raise ConfigError("time_strata labels must be non-empty and unique")
        labels.add(label)
        if float(lower) != previous_upper:
            raise ConfigError("time_strata boundaries must be contiguous without gaps")
        if idx < len(strata) - 1:
            if upper is None or float(upper) <= float(lower):
                raise ConfigError("time_strata upper bound must exceed lower bound")
            previous_upper = float(upper)
        elif upper is not None:
            raise ConfigError("final time stratum must have null upper_inclusive")
    seeds = config["seeds"]
    if list(config["outer_cv"]["repeat_seeds"]) != [2027, 2028, 2029]:
        raise ConfigError("outer_cv repeat seeds must be [2027, 2028, 2029]")
    if int(seeds["confirmation_seed"]) != 2030:
        raise ConfigError("confirmation seed must be 2030")
    if int(config["outer_cv"]["folds"]) != 5 or int(config["inner_cv"]["folds"]) != 3:
        raise ConfigError("outer_cv folds must be 5 and inner_cv folds must be 3")
    if int(config["confirmation"]["target_patients"]) != 172:
        raise ConfigError("confirmation target_patients must be 172")
    return config


def canonical_fingerprint(header: str, records: list[str] | tuple[str, ...]) -> str:
    """Deterministic SHA-256 over header plus sorted record lines (newline terminated)."""

    payload = "\n".join([header, *sorted(records)]) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rank_digest(template: str, **values: Any) -> str:
    return hashlib.sha256(template.format(**values).encode("utf-8")).hexdigest()


def assign_time_strata(days: np.ndarray | pd.Series, config: Mapping[str, Any]) -> np.ndarray:
    values = np.asarray(days, dtype=float)
    if not np.all(np.isfinite(values)):
        raise SplitError("Event times must be finite")
    labels = np.array([None] * len(values), dtype=object)
    for stratum in config["time_strata"]:
        lower = float(stratum["lower_exclusive"])
        upper = stratum["upper_inclusive"]
        if upper is None:
            mask = values > lower
        else:
            mask = (values > lower) & (values <= float(upper))
        overlap = mask & pd.notna(labels)
        if bool(np.any(overlap)):
            raise SplitError("Time stratum boundaries overlap")
        labels[mask] = str(stratum["label"])
    if any(label is None for label in labels):
        missing = int(sum(1 for label in labels if label is None))
        raise SplitError(
            f"{missing} event times do not fall in any configured time stratum (must be >99)"
        )
    return labels


def base_cell_keys(config: Mapping[str, Any]) -> list[str]:
    return [
        f"event{event}_{stratum['label']}"
        for event in EVENT_VALUES
        for stratum in config["time_strata"]
    ]


def event_keys() -> list[str]:
    return [f"event{event}" for event in EVENT_VALUES]


def build_labeled_frame(
    main_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    required = ["USUBJID", "PROGRESS", "PROGRESSDAY", "STUDYTYPE"]
    missing = [col for col in required if col not in main_df.columns]
    if missing:
        raise SplitError(f"Training table missing required columns: {', '.join(missing)}")
    ids = main_df["USUBJID"].astype(str)
    if bool((ids.str.strip() == "").any()):
        raise SplitError("Training table contains empty USUBJID values")
    if not bool(ids.str.fullmatch(ID_PATTERN.pattern).all()):
        raise SplitError("Training table contains invalid USUBJID format values")
    if ids.duplicated().any():
        raise SplitError("Training table contains duplicate USUBJID values")
    study_types = main_df["STUDYTYPE"].astype(str).str.strip()
    if not bool((study_types == "2").all()):
        raise SplitError("M3 frozen validation requires all labeled training subjects to be registry STUDYTYPE=2")
    progress_series = pd.to_numeric(main_df["PROGRESS"], errors="coerce")
    days_series = pd.to_numeric(main_df["PROGRESSDAY"], errors="coerce")
    if progress_series.isna().any() or not bool(progress_series.isin(EVENT_VALUES).all()):
        raise SplitError("PROGRESS contains blank, non-numeric, or invalid indicator values")
    if days_series.isna().any() or not bool(np.isfinite(days_series).all()):
        raise SplitError("PROGRESSDAY contains blank or non-finite values")
    if not bool((days_series > 99).all()):
        raise SplitError("PROGRESSDAY must be >99 for every training subject")
    events = progress_series.astype(int)
    days = days_series.astype(float)
    time_strata = assign_time_strata(days.to_numpy(), config)
    labeled = pd.DataFrame(
        {
            "USUBJID": ids,
            "event": events,
            "days": days,
            "event_status": [f"event{value}" for value in events],
            "time_stratum": time_strata,
            "cell": [f"event{value}_{stratum}" for value, stratum in zip(events, time_strata)],
        }
    )
    # Sort by opaque ID so all downstream operations are row-order invariant.
    return labeled.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)


def largest_remainder_allocate(
    cell_sizes: Mapping[str, int],
    target: int,
    cell_order: list[str],
) -> dict[str, int]:
    total = int(sum(cell_sizes.values()))
    if target <= 0 or target > total:
        raise SplitError(f"Allocation target {target} must be in [1, {total}]")
    ordered_cells = [cell for cell in cell_order if cell in cell_sizes]
    extra_cells = [cell for cell in cell_sizes if cell not in ordered_cells]
    if extra_cells:
        raise SplitError("Allocation received unknown cells")
    base: dict[str, int] = {}
    remainders: list[tuple[int, int, str]] = []
    for index, cell in enumerate(ordered_cells):
        numerator = target * int(cell_sizes[cell])
        base[cell] = numerator // total
        remainders.append((-(numerator % total), index, cell))
    remaining = target - sum(base.values())
    for _neg_rem, _index, cell in sorted(remainders):
        if remaining <= 0:
            break
        base[cell] += 1
        remaining -= 1
    if remaining != 0 or sum(base.values()) != target:
        raise SplitError("Allocation failed to assign exact target count")
    if any(value > int(cell_sizes[cell]) for cell, value in base.items()):
        raise SplitError("Allocation exceeded a cell size")
    return base


def _select_within_cells(
    frame: pd.DataFrame,
    allocation: Mapping[str, int],
    cell_column: str,
    ranking_template: str,
    seed_values: Mapping[str, Any],
) -> set[str]:
    selected: set[str] = set()
    for cell in sorted(allocation):
        k = int(allocation[cell])
        if k <= 0:
            continue
        subset = frame.loc[frame[cell_column] == cell, ["USUBJID"]]
        ranked = sorted(
            subset["USUBJID"].tolist(),
            key=lambda uid: (
                _rank_digest(ranking_template, USUBJID=uid, **seed_values),
                uid,
            ),
        )
        if k > len(ranked):
            raise SplitError("Selection count exceeds cell size")
        selected.update(ranked[:k])
    return selected


def _partition_summary(
    subset: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    strategy: str,
) -> dict[str, Any]:
    cells = base_cell_keys(config)
    counts = {cell: int((subset["cell"] == cell).sum()) for cell in cells}
    event_count = int((subset["event"] == 1).sum())
    censored = int(len(subset) - event_count)
    pairs = comparable_pair_count(
        subset["days"].to_numpy(),
        subset["event"].to_numpy(),
        minimum_event_time=99.0,
    )
    return {
        "n_patients": int(len(subset)),
        "events": event_count,
        "censored": censored,
        "comparable_pairs": pairs,
        "cell_counts": counts,
        "min_cell_count": int(min(counts.values())) if counts else 0,
        "max_cell_count": int(max(counts.values())) if counts else 0,
        "stratum_strategy": strategy,
    }


def _balance_row(
    *,
    partition_level: str,
    repeat_index: int | None,
    repeat_seed: int | None,
    outer_fold: int | None,
    inner_fold: int | None,
    summary: Mapping[str, Any],
    fingerprint: str,
    fallback_applied: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "partition_level": partition_level,
        "repeat_index": "" if repeat_index is None else repeat_index,
        "repeat_seed": "" if repeat_seed is None else repeat_seed,
        "outer_fold": "" if outer_fold is None else outer_fold,
        "inner_fold": "" if inner_fold is None else inner_fold,
        "n_patients": summary["n_patients"],
        "events": summary["events"],
        "censored": summary["censored"],
        "comparable_pairs": summary["comparable_pairs"],
        "min_cell_count": summary["min_cell_count"],
        "max_cell_count": summary["max_cell_count"],
        "stratum_strategy": summary["stratum_strategy"],
        "fallback_applied": "true" if fallback_applied else "false",
        "fingerprint": fingerprint,
    }
    for cell, count in summary["cell_counts"].items():
        row[f"cell_{cell}"] = count
    return row


@dataclass(frozen=True)
class ConfirmationSplit:
    confirmation_ids: frozenset[str]
    development_ids: frozenset[str]
    fingerprint: str
    summary: dict[str, Any]


@dataclass(frozen=True)
class InnerFoldSplit:
    inner_fold: int
    validation_ids: frozenset[str]
    training_ids: frozenset[str]
    fingerprint: str
    summary: dict[str, Any]


@dataclass(frozen=True)
class OuterFoldSplit:
    repeat_index: int
    repeat_seed: int
    outer_fold: int
    validation_ids: frozenset[str]
    training_ids: frozenset[str]
    inner_seed: int
    inner_folds: tuple[InnerFoldSplit, ...]
    fingerprint: str
    summary: dict[str, Any]


@dataclass(frozen=True)
class RepeatSplit:
    repeat_index: int
    repeat_seed: int
    folds: tuple[OuterFoldSplit, ...]
    fingerprint: str
    summary: dict[str, Any]


@dataclass
class ValidationSplitBundle:
    labeled: pd.DataFrame
    confirmation: ConfirmationSplit
    repeats: tuple[RepeatSplit, ...]
    manifest: dict[str, Any]
    balance_rows: list[dict[str, Any]]


def _build_confirmation_split(
    labeled: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[ConfirmationSplit, list[dict[str, Any]]]:
    total = len(labeled)
    target = int(config["confirmation"]["target_patients"])
    seed = int(config["seeds"]["confirmation_seed"])
    if not 1 <= target < total:
        raise SplitError("Confirmation target must leave a nonempty development set")
    cell_sizes = {cell: int((labeled["cell"] == cell).sum()) for cell in base_cell_keys(config)}
    strategy = "event_status_x_time_strata"
    fallback_applied = False
    fallback_reason: str | None = None
    allocation = largest_remainder_allocate(
        cell_sizes, target, base_cell_keys(config)
    )
    if any(cell_sizes[cell] > 0 and allocation[cell] < 1 for cell in cell_sizes):
        strategy = "event_status_only"
        fallback_applied = True
        fallback_reason = (
            "largest-remainder proportional allocation gave zero confirmation subjects "
            "to at least one nonempty event-status x time-stratum cell"
        )
        event_sizes = {
            key: int((labeled["event_status"] == key).sum()) for key in event_keys()
        }
        allocation = largest_remainder_allocate(event_sizes, target, event_keys())
        selected = _select_within_cells(
            labeled,
            allocation,
            cell_column="event_status",
            ranking_template=str(
                config["confirmation"]["selection_ranking_template"]
            ),
            seed_values={"confirmation_seed": seed},
        )
        selected_cells = event_keys()
    else:
        selected = _select_within_cells(
            labeled,
            allocation,
            cell_column="cell",
            ranking_template=str(
                config["confirmation"]["selection_ranking_template"]
            ),
            seed_values={"confirmation_seed": seed},
        )
        selected_cells = base_cell_keys(config)

    confirmation_mask = labeled["USUBJID"].isin(selected)
    confirmation = labeled.loc[confirmation_mask].reset_index(drop=True)
    development = labeled.loc[~confirmation_mask].reset_index(drop=True)
    confirm_ids = frozenset(confirmation["USUBJID"].tolist())
    dev_ids = frozenset(development["USUBJID"].tolist())
    if len(selected) != target or len(confirm_ids) != target:
        raise SplitError("Confirmation partition size does not match target")
    if confirm_ids & dev_ids:
        raise SplitError("Confirmation and development partitions overlap")
    if confirm_ids | dev_ids != frozenset(labeled["USUBJID"].tolist()):
        raise SplitError("Confirmation and development partitions do not cover labeled data")
    fingerprint = canonical_fingerprint(
        "m3-confirmation-split-v1",
        [f"confirm:{uid}" for uid in confirm_ids]
        + [f"development:{uid}" for uid in dev_ids],
    )
    cells_summary: dict[str, Any] = {}
    for cell in selected_cells:
        if cell.startswith("event") and cell in base_cell_keys(config):
            total_cell = int((labeled["cell"] == cell).sum())
            confirm_cell = int((confirmation["cell"] == cell).sum())
        else:
            total_cell = int((labeled["event_status"] == cell).sum())
            confirm_cell = int((confirmation["event_status"] == cell).sum())
        cells_summary[cell] = {
            "total": total_cell,
            "confirmation": confirm_cell,
            "development": total_cell - confirm_cell,
            "confirmation_fraction": (
                round(confirm_cell / total_cell, 6) if total_cell else None
            ),
        }
    confirm_pairs = comparable_pair_count(
        confirmation["days"].to_numpy(),
        confirmation["event"].to_numpy(),
        minimum_event_time=99.0,
    )
    dev_pairs = comparable_pair_count(
        development["days"].to_numpy(),
        development["event"].to_numpy(),
        minimum_event_time=99.0,
    )
    if confirm_pairs <= 0 or dev_pairs <= 0:
        raise SplitError("Confirmation or development partition has no comparable pairs")
    summary = {
        "schema_version": "m3-confirmation-partition-summary-v1",
        "seed": seed,
        "total_labeled_patients": total,
        "target_confirmation_patients": target,
        "target_fraction_of_labeled": round(target / total, 6),
        "actual_confirmation_patients": len(confirm_ids),
        "actual_development_patients": len(dev_ids),
        "stratum_strategy": strategy,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
        "allocation_method": "largest_remainder_proportional",
        "selection_ranking": "sha256 hex digest ascending, tie-break USUBJID ascending, first k per stratum",
        "cells": cells_summary,
        "event_counts": {
            "confirmation": {
                "events": int((confirmation["event"] == 1).sum()),
                "censored": int((confirmation["event"] == 0).sum()),
            },
            "development": {
                "events": int((development["event"] == 1).sum()),
                "censored": int((development["event"] == 0).sum()),
            },
        },
        "comparable_pairs": {
            "confirmation": confirm_pairs,
            "development": dev_pairs,
        },
        "fingerprint": fingerprint,
        "fingerprint_format": (
            "sha256 over 'm3-confirmation-split-v1' line plus sorted 'confirm:<id>' and "
            "'development:<id>' lines, newline terminated"
        ),
        "patient_level_membership_committed": False,
        "membership_note": (
            "Patient-level membership is not stored in tracked artifacts; recompute "
            "deterministically from raw train.csv and configs/m3_validation.json."
        ),
        "confirmation_access_status": (
            "Reserved before modeling; no confirmation performance measurements generated in M3. "
            "Later confirmation evaluation must use a locked model trained without confirmation patients."
        ),
    }
    balance_rows = [
        _balance_row(
            partition_level="confirmation",
            repeat_index=None,
            repeat_seed=None,
            outer_fold=None,
            inner_fold=None,
            summary=_partition_summary(confirmation, config, strategy=strategy),
            fingerprint=fingerprint,
            fallback_applied=fallback_applied,
        ),
        _balance_row(
            partition_level="development",
            repeat_index=None,
            repeat_seed=None,
            outer_fold=None,
            inner_fold=None,
            summary=_partition_summary(development, config, strategy=strategy),
            fingerprint=fingerprint,
            fallback_applied=fallback_applied,
        ),
    ]
    return ConfirmationSplit(confirm_ids, dev_ids, fingerprint, summary), balance_rows


def _assign_folds(
    frame: pd.DataFrame,
    *,
    folds: int,
    ranking_template: str,
    seed_values: Mapping[str, Any],
    min_cell_count: int,
    config: Mapping[str, Any],
) -> tuple[dict[str, int], str, bool, str | None]:
    cell_sizes = {
        cell: int((frame["cell"] == cell).sum()) for cell in base_cell_keys(config)
    }
    strategy = "event_status_x_time_strata"
    fallback_applied = False
    fallback_reason: str | None = None
    if any(
        size > 0 and size < min_cell_count for size in cell_sizes.values()
    ):
        strategy = "event_status_only"
        fallback_applied = True
        fallback_reason = (
            f"at least one nonempty event-status x time-stratum cell had count below "
            f"minimum_cell_count={min_cell_count}"
        )
        active_column = "event_status"
        active_cells = event_keys()
        active_sizes = {
            key: int((frame["event_status"] == key).sum()) for key in active_cells
        }
        if any(size < folds for size in active_sizes.values()):
            raise SplitError(
                "Insufficient support even after event-status-only fallback"
            )
    else:
        active_column = "cell"
        active_cells = base_cell_keys(config)
        active_sizes = cell_sizes
    assignment: dict[str, int] = {}
    for cell in active_cells:
        if cell not in set(frame[active_column].tolist()):
            continue
        subset_ids = frame.loc[
            frame[active_column] == cell, "USUBJID"
        ].tolist()
        ranked = sorted(
            subset_ids,
            key=lambda uid: (
                _rank_digest(ranking_template, USUBJID=uid, **seed_values),
                uid,
            ),
        )
        for index, uid in enumerate(ranked):
            assignment[uid] = index % folds
    if set(assignment) != set(frame["USUBJID"].tolist()):
        raise SplitError("Fold assignment does not cover every patient exactly once")
    for fold in range(folds):
        if fold not in set(assignment.values()):
            raise SplitError("Fold assignment produced an empty fold")
    return assignment, strategy, fallback_applied, fallback_reason


def derive_inner_seed(repeat_seed: int, outer_fold_index: int) -> int:
    digest = hashlib.sha256(
        f"{repeat_seed}:inner:{outer_fold_index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def _build_repeats(
    development: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[tuple[RepeatSplit, ...], list[dict[str, Any]]]:
    outer_cfg = config["outer_cv"]
    inner_cfg = config["inner_cv"]
    outer_folds = int(outer_cfg["folds"])
    repeat_seeds = [int(seed) for seed in outer_cfg["repeat_seeds"]]
    repeats: list[RepeatSplit] = []
    balance_rows: list[dict[str, Any]] = []
    dev_ids = set(development["USUBJID"].tolist())

    for repeat_index, repeat_seed in enumerate(repeat_seeds):
        outer_assignment, outer_strategy, outer_fallback, outer_reason = _assign_folds(
            development,
            folds=outer_folds,
            ranking_template=str(outer_cfg["ranking_template"]),
            seed_values={"repeat_seed": repeat_seed},
            min_cell_count=int(outer_cfg["minimum_cell_count"]),
            config=config,
        )
        repeat_fingerprint = canonical_fingerprint(
            f"m3-outer-repeat-v1:{repeat_seed}",
            [f"{uid}:{fold}" for uid, fold in outer_assignment.items()],
        )
        outer_fold_splits: list[OuterFoldSplit] = []
        # Verify every development patient appears exactly once as outer validation.
        for uid in dev_ids:
            if uid not in outer_assignment:
                raise SplitError("Development patient missing from outer fold assignment")

        for outer_fold in range(outer_folds):
            val_ids = frozenset(
                uid
                for uid, fold in outer_assignment.items()
                if fold == outer_fold
            )
            train_ids = frozenset(dev_ids - set(val_ids))
            if val_ids & train_ids:
                raise SplitError("Outer training and validation partitions overlap")
            if val_ids | train_ids != frozenset(dev_ids):
                raise SplitError("Outer fold does not partition development patients")
            val_frame = development.loc[
                development["USUBJID"].isin(val_ids)
            ].reset_index(drop=True)
            train_frame = development.loc[
                development["USUBJID"].isin(train_ids)
            ].reset_index(drop=True)
            val_summary = _partition_summary(
                val_frame, config, strategy=outer_strategy
            )
            if val_summary["comparable_pairs"] <= 0:
                raise SplitError("Outer validation fold has zero comparable pairs")
            outer_fold_fingerprint = canonical_fingerprint(
                f"m3-outer-fold-v1:{repeat_seed}:{outer_fold}",
                sorted(val_ids),
            )
            inner_seed = derive_inner_seed(repeat_seed, outer_fold)
            inner_assignment, inner_strategy, inner_fallback, inner_reason = _assign_folds(
                train_frame,
                folds=int(inner_cfg["folds"]),
                ranking_template=str(inner_cfg["ranking_template"]),
                seed_values={"inner_seed": inner_seed},
                min_cell_count=int(inner_cfg["minimum_cell_count"]),
                config=config,
            )
            inner_splits: list[InnerFoldSplit] = []
            train_ids_set = set(train_ids)
            for inner_fold in range(int(inner_cfg["folds"])):
                inner_val_ids = frozenset(
                    uid
                    for uid, fold in inner_assignment.items()
                    if fold == inner_fold
                )
                inner_train_ids = frozenset(train_ids_set - set(inner_val_ids))
                if inner_val_ids & inner_train_ids:
                    raise SplitError("Inner training and validation partitions overlap")
                if inner_val_ids | inner_train_ids != train_ids:
                    raise SplitError("Inner fold does not partition outer-training patients")
                if inner_val_ids & val_ids or inner_val_ids & set(
                    config.get("_confirmation_ids_internal", [])
                ):
                    raise SplitError("Inner fold contains non-training/confirmation patient")
                inner_val_frame = train_frame.loc[
                    train_frame["USUBJID"].isin(inner_val_ids)
                ].reset_index(drop=True)
                inner_summary = _partition_summary(
                    inner_val_frame, config, strategy=inner_strategy
                )
                if inner_summary["comparable_pairs"] <= 0:
                    raise SplitError("Inner validation fold has zero comparable pairs")
                inner_fingerprint = canonical_fingerprint(
                    f"m3-inner-fold-v1:{repeat_seed}:{outer_fold}:{inner_fold}:{inner_seed}",
                    sorted(inner_val_ids),
                )
                inner_summary_full = {
                    **inner_summary,
                    "repeat_index": repeat_index,
                    "repeat_seed": repeat_seed,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "inner_seed": inner_seed,
                    "fallback_applied": inner_fallback,
                    "fallback_reason": inner_reason,
                    "fingerprint": inner_fingerprint,
                }
                inner_splits.append(
                    InnerFoldSplit(
                        inner_fold=inner_fold,
                        validation_ids=inner_val_ids,
                        training_ids=inner_train_ids,
                        fingerprint=inner_fingerprint,
                        summary=inner_summary_full,
                    )
                )
                balance_rows.append(
                    _balance_row(
                        partition_level="inner_validation",
                        repeat_index=repeat_index,
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        inner_fold=inner_fold,
                        summary=inner_summary,
                        fingerprint=inner_fingerprint,
                        fallback_applied=inner_fallback,
                    )
                )
            if frozenset().union(*(f.validation_ids for f in inner_splits)) != frozenset(train_ids):
                raise SplitError("Inner validation folds do not cover outer-training patients")
            if sum(len(f.validation_ids) for f in inner_splits) != len(train_ids):
                raise SplitError("Inner validation folds overlap across patients")

            summary = {
                **val_summary,
                "repeat_index": repeat_index,
                "repeat_seed": repeat_seed,
                "outer_fold": outer_fold,
                "fallback_applied": outer_fallback,
                "fallback_reason": outer_reason,
                "outer_training_n_patients": len(train_ids),
                "outer_training_events": int((train_frame["event"] == 1).sum()),
                "outer_training_censored": int((train_frame["event"] == 0).sum()),
                "inner_seed": inner_seed,
                "inner_strategy": inner_strategy,
                "inner_fallback_applied": inner_fallback,
                "inner_fallback_reason": inner_reason,
                "inner_folds": [dict(f.summary) for f in inner_splits],
                "fingerprint": outer_fold_fingerprint,
            }
            outer_fold_splits.append(
                OuterFoldSplit(
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    validation_ids=val_ids,
                    training_ids=train_ids,
                    inner_seed=inner_seed,
                    inner_folds=tuple(inner_splits),
                    fingerprint=outer_fold_fingerprint,
                    summary=summary,
                )
            )
            balance_rows.append(
                _balance_row(
                    partition_level="outer_validation",
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    inner_fold=None,
                    summary=val_summary,
                    fingerprint=outer_fold_fingerprint,
                    fallback_applied=outer_fallback,
                )
            )

        if frozenset().union(*(f.validation_ids for f in outer_fold_splits)) != frozenset(dev_ids):
            raise SplitError("Outer validation folds do not cover all development patients")
        if sum(len(f.validation_ids) for f in outer_fold_splits) != len(dev_ids):
            raise SplitError("Outer validation folds overlap across patients")
        repeat_summary = {
            "repeat_index": repeat_index,
            "repeat_seed": repeat_seed,
            "outer_fold_count": outer_folds,
            "stratum_strategy": outer_strategy,
            "fallback_applied": outer_fallback,
            "fallback_reason": outer_reason,
            "fingerprint": repeat_fingerprint,
            "folds": [dict(f.summary) for f in outer_fold_splits],
        }
        repeats.append(
            RepeatSplit(
                repeat_index=repeat_index,
                repeat_seed=repeat_seed,
                folds=tuple(outer_fold_splits),
                fingerprint=repeat_fingerprint,
                summary=repeat_summary,
            )
        )
    return tuple(repeats), balance_rows


def _base_manifest(
    labeled: pd.DataFrame,
    config: Mapping[str, Any],
    confirmation: ConfirmationSplit,
    repeats: tuple[RepeatSplit, ...],
) -> dict[str, Any]:
    return {
        "schema_version": "m3-fold-manifest-v1",
        "status": "frozen",
        "cohort": {
            "source_split": "train.csv labeled registry cohort",
            "total_labeled_patients": int(len(labeled)),
            "events": int((labeled["event"] == 1).sum()),
            "censored": int((labeled["event"] == 0).sum()),
            "registry_only_training_outcomes": True,
            "trial_outcome_validation_available": False,
        },
        "configuration": config,
        "confirmation_partition": confirmation.summary,
        "repeats": [dict(repeat.summary) for repeat in repeats],
        "split_fingerprints": {
            "confirmation_partition_sha256": confirmation.fingerprint,
            "outer_repeat_sha256": {
                str(repeat.repeat_seed): repeat.fingerprint for repeat in repeats
            },
            "outer_fold_sha256": {
                f"{repeat.repeat_seed}:{fold.outer_fold}": fold.fingerprint
                for repeat in repeats
                for fold in repeat.folds
            },
            "inner_fold_sha256": {
                f"{repeat.repeat_seed}:{fold.outer_fold}:{inner.inner_fold}": inner.fingerprint
                for repeat in repeats
                for fold in repeat.folds
                for inner in fold.inner_folds
            },
            "algorithm": "SHA-256 over canonical newline-terminated headers and sorted records; see split_fingerprints_format",
        },
        "split_fingerprints_format": {
            "confirmation_partition": "sha256('m3-confirmation-split-v1\\n' + sorted('confirm:<id>'/'development:<id>') lines + '\\n')",
            "outer_repeat": "sha256('m3-outer-repeat-v1:<seed>\\n' + sorted('<id>:<outer_fold>') lines + '\\n')",
            "outer_fold_validation": "sha256('m3-outer-fold-v1:<seed>:<outer_fold>\\n' + sorted(validation ids) + '\\n')",
            "inner_fold_validation": "sha256('m3-inner-fold-v1:<repeat_seed>:<outer_fold>:<inner_fold>:<inner_seed>\\n' + sorted(validation ids) + '\\n')",
        },
        "inner_seed_derivation": {
            "formula": "int.from_bytes(sha256(f'{repeat_seed}:inner:{outer_fold_index}').digest()[:4], 'big')",
            "inner_seeds_by_repeat_and_outer_fold": {
                f"{repeat.repeat_seed}:{fold.outer_fold}": fold.inner_seed
                for repeat in repeats
                for fold in repeat.folds
            },
        },
        "invariant_checks": {
            "confirmation_development_disjoint_and_complete": True,
            "no_confirmation_patient_in_development_folds": True,
            "every_development_patient_appears_once_as_outer_validation_per_repeat": True,
            "outer_training_validation_disjoint": True,
            "inner_folds_partition_outer_training_partition": True,
            "inner_folds_disjoint_from_outer_validation_and_confirmation": True,
            "every_outer_and_inner_validation_fold_has_comparable_pairs": True,
            "all_statuses_are_patient_level_and_records_follow_patient": True,
            "deterministic_row_order_invariant_construction": True,
        },
        "patient_level_membership_committed": False,
        "record_columns_never_split": True,
        "membership_reproduction": (
            "Recompute locally from data/train.csv + configs/m3_validation.json using "
            "novartis_pfs.validation.splits.build_validation_splits; only aggregate "
            "metadata, fingerprints and raw-data hashes are committed."
        ),
        "raw_data_fingerprints": {},
    }


def build_splits_from_dataframe(
    main_df: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    raw_data_fingerprints: Mapping[str, Any] | None = None,
) -> ValidationSplitBundle:
    labeled = build_labeled_frame(main_df, config)
    confirmation, balance_rows = _build_confirmation_split(labeled, config)
    development = labeled.loc[
        labeled["USUBJID"].isin(confirmation.development_ids)
    ].reset_index(drop=True)
    if confirmation.confirmation_ids & frozenset(development["USUBJID"].tolist()):
        raise SplitError("Confirmation patients leaked into development frame")
    # Pass confirmation IDs through internal config copy only for invariant assertion.
    config_with_ids = dict(config)
    config_with_ids["_confirmation_ids_internal"] = list(confirmation.confirmation_ids)
    repeats, repeat_balance_rows = _build_repeats(development, config_with_ids)
    balance_rows.extend(repeat_balance_rows)

    # Full invariant verification against confirmation IDs.
    all_labeled_ids = set(labeled["USUBJID"].tolist())
    confirm_ids = set(confirmation.confirmation_ids)
    dev_ids = set(confirmation.development_ids)
    if confirm_ids & dev_ids or confirm_ids | dev_ids != all_labeled_ids:
        raise SplitError("Confirmation/development partition invariant failed")
    for repeat in repeats:
        seen_val: list[str] = []
        for fold in repeat.folds:
            if set(fold.validation_ids) & confirm_ids:
                raise SplitError("Confirmation patient leaked into outer validation fold")
            if set(fold.validation_ids) & set(fold.training_ids):
                raise SplitError("Outer validation/training overlap")
            if set(fold.validation_ids) | set(fold.training_ids) != dev_ids:
                raise SplitError("Outer fold does not partition development")
            seen_val.extend(fold.validation_ids)
            for inner in fold.inner_folds:
                if set(inner.validation_ids) & confirm_ids:
                    raise SplitError("Confirmation patient leaked into inner validation fold")
                if set(inner.validation_ids) & set(fold.validation_ids):
                    raise SplitError("Inner validation overlaps outer validation")
                if not set(inner.validation_ids).issubset(fold.training_ids):
                    raise SplitError("Inner validation is not contained in outer training")
                if not set(inner.training_ids).issubset(fold.training_ids):
                    raise SplitError("Inner training is not contained in outer training")
                if set(inner.training_ids) & set(inner.validation_ids):
                    raise SplitError("Inner training/validation overlap")
            inner_cov: list[str] = []
            for inner in fold.inner_folds:
                inner_cov.extend(inner.validation_ids)
            if len(inner_cov) != len(set(inner_cov)) or set(inner_cov) != set(fold.training_ids):
                raise SplitError("Inner folds do not partition outer-training patients")
        if len(seen_val) != len(set(seen_val)) or set(seen_val) != dev_ids:
            raise SplitError("Outer folds do not partition development patients once")

    manifest = _base_manifest(labeled, config, confirmation, repeats)
    if raw_data_fingerprints is not None:
        manifest["raw_data_fingerprints"] = {
            str(key): value for key, value in sorted(raw_data_fingerprints.items())
        }
    return ValidationSplitBundle(
        labeled=labeled,
        confirmation=confirmation,
        repeats=repeats,
        manifest=manifest,
        balance_rows=balance_rows,
    )


def relative_data_fingerprints(data_root: str | Path) -> dict[str, dict[str, Any]]:
    root = Path(data_root)
    inventory = inventory_dataset(root)
    if not inventory["ok"]:
        codes = sorted({issue["code"] for issue in inventory["errors"]})
        raise SplitError(f"Data inventory failed before freezing splits: {codes}")
    fingerprints: dict[str, dict[str, Any]] = {}
    for entry in inventory["files"]:
        path = Path(entry["path"])
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.name
        fingerprints[rel] = {
            "size_bytes": int(entry["size_bytes"]),
            "sha256": str(entry["sha256"]),
        }
    return fingerprints


def build_validation_splits(
    data_root: str | Path,
    config: Mapping[str, Any],
) -> ValidationSplitBundle:
    train = load_table(Path(data_root) / "train.csv")
    fingerprints = relative_data_fingerprints(data_root)
    return build_splits_from_dataframe(
        train,
        config,
        raw_data_fingerprints=fingerprints,
    )
