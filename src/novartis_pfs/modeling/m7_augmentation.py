"""M7 deterministic training-partition observation augmentation.

Augmentation is applied to raw M5 feature sources before feature engineering.
Each augmented view keeps every training patient exactly once, preserves
patient identifiers, metadata and survival targets unchanged, and only removes
or filters raw observations. Validation and confirmation patients are never
part of augmentation inputs by construction (callers provide training-only
sources) and are checked by view integrity guards.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.modeling.perturbations import DAY_COLUMNS

M7_AUGMENTATION_VERSION = "m7-augmentation-v1"


class AugmentationError(ValueError):
    """Invalid augmentation policy, source table or view integrity violation."""


@dataclass(frozen=True)
class AugmentedView:
    view_id: str
    policy_name: str
    policy: dict[str, Any]
    sources: M5FeatureSources


def _copy_sources(
    sources: M5FeatureSources,
    *,
    supplementary_sources: Mapping[str, pd.DataFrame] | None = None,
    legacy_supplementary_sources: Mapping[str, pd.DataFrame] | None = None,
    main_source: pd.DataFrame | None = None,
) -> M5FeatureSources:
    return M5FeatureSources(
        main_source=(main_source if main_source is not None else sources.main_source).copy(deep=True),
        supplementary_sources={
            k: v.copy(deep=True)
            for k, v in (
                supplementary_sources
                if supplementary_sources is not None
                else sources.supplementary_sources
            ).items()
        },
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources={
            k: v.copy(deep=True)
            for k, v in (
                legacy_supplementary_sources
                if legacy_supplementary_sources is not None
                else sources.m4_legacy_supplementary_sources
            ).items()
        },
    )


def _thin_table(
    frame: pd.DataFrame,
    table: str,
    *,
    retention_percent: int,
    seed: int,
    context: str,
) -> pd.DataFrame:
    if not 0 < int(retention_percent) <= 100:
        raise AugmentationError(f"{context}: retention_percent must be in (0, 100]")
    if frame.empty or table not in DAY_COLUMNS:
        return frame.copy(deep=True)
    day_col = DAY_COLUMNS[table]
    if day_col not in frame.columns:
        raise AugmentationError(f"{context}: table {table} missing day column {day_col}")
    work = frame.copy(deep=True)
    day_num = pd.to_numeric(work[day_col].astype(str).str.strip(), errors="coerce")
    if bool(day_num.isna().any()):
        raise AugmentationError(f"{context}: table {table} has non-numeric day values")
    work["__day_num"] = day_num.to_numpy(dtype=float)
    columns_order = list(frame.columns)
    canonical = list(
        zip(*[work[col].astype(str).tolist() for col in columns_order])
    )
    work["__canonical"] = canonical
    work = work.sort_values(
        ["USUBJID", "__day_num", "__canonical"], kind="mergesort"
    ).reset_index(drop=True)
    work["__ordinal"] = work.groupby("USUBJID", sort=False).cumcount()
    uids = work["USUBJID"].astype(str).to_numpy()
    ordinals = work["__ordinal"].to_numpy(dtype=int)
    keep_mask = np.asarray(
        [
            int(
                hashlib.sha256(
                    f"{seed}:{table}:{uid}:{int(ordinal)}".encode("utf-8")
                ).hexdigest()[:8],
                16,
            )
            % 100
            < int(retention_percent)
            for uid, ordinal in zip(uids, ordinals)
        ],
        dtype=bool,
    )
    return work.loc[keep_mask, columns_order].reset_index(drop=True).copy(deep=True)


def thin_m5_sources(
    sources: M5FeatureSources,
    *,
    retention_percent: int,
    seed: int,
    context: str = "thinning",
) -> M5FeatureSources:
    """Deterministic patient-row thinning on supplementary and legacy tables."""

    if not isinstance(sources, M5FeatureSources):
        raise AugmentationError(f"{context}: sources must be M5FeatureSources")
    supp = {
        table: _thin_table(
            frame,
            table,
            retention_percent=int(retention_percent),
            seed=int(seed),
            context=f"{context}:supp:{table}",
        )
        for table, frame in sources.supplementary_sources.items()
    }
    legacy = {
        table: _thin_table(
            frame,
            table,
            retention_percent=int(retention_percent),
            seed=int(seed),
            context=f"{context}:legacy:{table}",
        )
        for table, frame in sources.m4_legacy_supplementary_sources.items()
    }
    return _copy_sources(
        sources,
        supplementary_sources=supp,
        legacy_supplementary_sources=legacy,
    )


def _ecog_filter_frame(
    frame: pd.DataFrame,
    *,
    mode: str,
    seed: int,
    weights: Mapping[str, Any] | None,
    context: str,
) -> pd.DataFrame:
    if mode == "drop_ecog":
        return frame.iloc[0:0].copy(deep=True)
    if "ECOGDAY" not in frame.columns:
        raise AugmentationError(f"{context}: ECOG table missing ECOGDAY")
    if frame.empty:
        return frame.copy(deep=True)
    text = frame["ECOGDAY"].astype(str).str.strip()
    days = pd.to_numeric(text, errors="coerce")
    if bool(((text != "") & days.isna()).any()):
        raise AugmentationError(f"{context}: ECOGDAY contains non-numeric values")
    if mode == "ecog_baseline_only":
        mask = days.notna() & (days <= 0.0)
    elif mode == "ecog_followup_only":
        mask = days.notna() & (days > 0.0) & (days <= 99.0)
    elif mode == "ecog_patient_mix":
        if weights is None:
            weights = {
                "unchanged": 40,
                "drop_ecog": 20,
                "ecog_baseline_only": 20,
                "ecog_followup_only": 20,
            }
        allowed_modes = (
            "unchanged",
            "drop_ecog",
            "ecog_baseline_only",
            "ecog_followup_only",
        )
        values = [int(weights.get(name, 0)) for name in allowed_modes]
        if any(v < 0 for v in values) or sum(values) <= 0:
            raise AugmentationError(f"{context}: invalid ECOG patient-mix weights")
        total = sum(values)
        cumulative = np.cumsum(values)
        uid_values = frame["USUBJID"].astype(str).to_numpy()
        mask_list: list[bool] = []
        for idx, (uid, day) in enumerate(zip(uid_values, days.to_numpy(dtype=float))):
            bucket = int(
                hashlib.sha256(f"{int(seed)}:{uid}".encode("utf-8")).hexdigest()[:8],
                16,
            ) % total
            chosen_index = int(np.searchsorted(cumulative, bucket, side="right"))
            chosen_mode = allowed_modes[min(chosen_index, len(allowed_modes) - 1)]
            if chosen_mode == "unchanged":
                keep = True
            elif chosen_mode == "drop_ecog":
                keep = False
            elif chosen_mode == "ecog_baseline_only":
                keep = bool(np.isfinite(day) and day <= 0.0)
            else:
                keep = bool(np.isfinite(day) and 0.0 < day <= 99.0)
            mask_list.append(keep)
        mask = np.asarray(mask_list, dtype=bool)
    else:
        raise AugmentationError(f"{context}: unknown ECOG augmentation mode: {mode}")
    return frame.loc[np.asarray(mask, dtype=bool)].reset_index(drop=True).copy(deep=True)


def apply_ecog_policy(
    sources: M5FeatureSources,
    *,
    mode: str,
    seed: int = 0,
    weights: Mapping[str, Any] | None = None,
    context: str = "ecog",
) -> M5FeatureSources:
    if not isinstance(sources, M5FeatureSources):
        raise AugmentationError(f"{context}: sources must be M5FeatureSources")
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    legacy = {
        k: v.copy(deep=True)
        for k, v in sources.m4_legacy_supplementary_sources.items()
    }
    if "ECOG" not in supp:
        raise AugmentationError(f"{context}: missing ECOG supplementary table")
    supp["ECOG"] = _ecog_filter_frame(
        supp["ECOG"], mode=mode, seed=seed, weights=weights, context=context
    )
    if "ECOG" in legacy:
        legacy["ECOG"] = _ecog_filter_frame(
            legacy["ECOG"],
            mode=mode,
            seed=seed,
            weights=weights,
            context=f"{context}:legacy",
        )
    return _copy_sources(
        sources,
        supplementary_sources=supp,
        legacy_supplementary_sources=legacy,
    )


def empty_supplementary_tables(
    sources: M5FeatureSources, tables: Sequence[str], *, context: str = "drop_tables"
) -> M5FeatureSources:
    if not isinstance(sources, M5FeatureSources):
        raise AugmentationError(f"{context}: sources must be M5FeatureSources")
    drop_set = {str(t) for t in tables}
    supp = {}
    legacy = {}
    for table, frame in sources.supplementary_sources.items():
        supp[table] = (
            frame.iloc[0:0].copy(deep=True) if table in drop_set else frame.copy(deep=True)
        )
    for table, frame in sources.m4_legacy_supplementary_sources.items():
        legacy[table] = (
            frame.iloc[0:0].copy(deep=True) if table in drop_set else frame.copy(deep=True)
        )
    return _copy_sources(
        sources, supplementary_sources=supp, legacy_supplementary_sources=legacy
    )


def apply_augmentation_policy(
    sources: M5FeatureSources,
    policy: Mapping[str, Any],
    *,
    context: str = "augmentation",
) -> M5FeatureSources:
    if not isinstance(sources, M5FeatureSources):
        raise AugmentationError(f"{context}: sources must be M5FeatureSources")
    kind = str(policy.get("kind", ""))
    if kind == "original":
        return _copy_sources(sources)
    if kind == "thin":
        return thin_m5_sources(
            sources,
            retention_percent=int(policy["retention_percent"]),
            seed=int(policy["seed"]),
            context=context,
        )
    if kind == "ecog":
        return apply_ecog_policy(
            sources,
            mode=str(policy["mode"]),
            seed=int(policy.get("seed", 0)),
            weights=policy.get("weights"),
            context=context,
        )
    if kind == "ecog_patient_mix":
        return apply_ecog_policy(
            sources,
            mode="ecog_patient_mix",
            seed=int(policy["seed"]),
            weights=policy.get("weights"),
            context=context,
        )
    if kind == "drop_prior_history":
        return empty_supplementary_tables(
            sources,
            list(policy.get("tables", ["PriorMED", "PriorRAD", "PriorSUR"])),
            context=context,
        )
    if kind == "drop_tables":
        return empty_supplementary_tables(
            sources, list(policy["tables"]), context=context
        )
    if kind == "composite":
        result = sources
        for index, sub_policy in enumerate(policy.get("policies", [])):
            result = apply_augmentation_policy(
                result, sub_policy, context=f"{context}:composite:{index}"
            )
        return result
    raise AugmentationError(f"{context}: unknown augmentation policy kind: {kind}")


def validate_view_integrity(
    original: M5FeatureSources,
    view: M5FeatureSources,
    *,
    context: str,
) -> dict[str, Any]:
    original_ids = tuple(str(v) for v in original.alignment.patient_ids)
    view_ids = tuple(str(v) for v in view.alignment.patient_ids)
    if view_ids != original_ids:
        raise AugmentationError(f"{context}: view patient alignment/order changed")
    if not np.array_equal(view.targets.event, original.targets.event):
        raise AugmentationError(f"{context}: view event outcomes changed")
    if not np.array_equal(view.targets.time, original.targets.time):
        raise AugmentationError(f"{context}: view survival times changed")
    if tuple(str(v) for v in view.metadata.study_type) != tuple(
        str(v) for v in original.metadata.study_type
    ):
        raise AugmentationError(f"{context}: view study metadata changed")
    if not view.main_source.equals(original.main_source):
        raise AugmentationError(f"{context}: augmentation must not modify main source")
    allowed = set(original_ids)
    for table, frame in view.supplementary_sources.items():
        if "USUBJID" in frame.columns and len(frame):
            present = set(frame["USUBJID"].astype(str))
            outside = present - allowed
            if outside:
                raise AugmentationError(
                    f"{context}: table {table} contains {len(outside)} patients outside training view"
                )
        if len(frame) > 0 and frame.isna().all(axis=1).any():
            # Blank fields are allowed; all-NaN rows would indicate accidental construction.
            if "USUBJID" not in frame.columns:
                raise AugmentationError(f"{context}: table {table} lacks USUBJID")
    return {
        "patient_count": len(original_ids),
        "patient_alignment_identical": True,
        "outcomes_unchanged": True,
        "metadata_unchanged": True,
        "main_source_unchanged": True,
        "supplementary_table_row_counts": {
            table: int(len(frame))
            for table, frame in sorted(view.supplementary_sources.items())
        },
    }


def build_augmented_views(
    sources: M5FeatureSources,
    augmentation_config: Mapping[str, Any],
    plan_name: str,
    *,
    context: str,
) -> list[AugmentedView]:
    plans = augmentation_config["plans"]
    policies = augmentation_config["policies"]
    if plan_name not in plans:
        raise AugmentationError(f"{context}: unknown augmentation plan {plan_name}")
    views: list[AugmentedView] = []
    seen_view_ids: set[str] = set()
    for entry in plans[plan_name]:
        view_id = str(entry["view_id"])
        if view_id in seen_view_ids:
            raise AugmentationError(f"{context}: duplicate view_id {view_id}")
        seen_view_ids.add(view_id)
        policy_name = str(entry["policy"])
        if policy_name not in policies:
            raise AugmentationError(f"{context}: unknown augmentation policy {policy_name}")
        policy = dict(policies[policy_name])
        view_sources = apply_augmentation_policy(
            sources, policy, context=f"{context}:{plan_name}:{view_id}"
        )
        integrity = validate_view_integrity(
            sources, view_sources, context=f"{context}:{plan_name}:{view_id}"
        )
        views.append(
            AugmentedView(
                view_id=view_id,
                policy_name=policy_name,
                policy=policy,
                sources=view_sources,
            )
        )
        if not integrity["outcomes_unchanged"]:
            raise AugmentationError(f"{context}: integrity failure for {view_id}")
    if not views:
        raise AugmentationError(f"{context}: augmentation plan produced no views")
    return views


def patient_aggregate_weights(
    view_patient_ids: Sequence[Sequence[str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return stacked per-row weights with per-patient total weight = 1.0.

    Each patient must appear exactly once in every independent single-view
    replica. Row weights are 1/n_views; total weight for every patient is 1.0.
    """

    if len(view_patient_ids) == 0:
        raise AugmentationError("Weight construction requires at least one view")
    sequences = [[str(pid) for pid in ids] for ids in view_patient_ids]
    first_set = set(sequences[0])
    if len(first_set) != len(sequences[0]):
        raise AugmentationError("A view contains duplicate patient identifiers")
    n_views = len(sequences)
    for view_index, ids in enumerate(sequences[1:], start=1):
        if len(set(ids)) != len(ids):
            raise AugmentationError(f"View {view_index} contains duplicate patient identifiers")
        if set(ids) != first_set:
            raise AugmentationError("Views do not share the identical patient set")
    per_row_weight = 1.0 / float(n_views)
    weights = np.full(sum(len(ids) for ids in sequences), per_row_weight, dtype=float)
    totals: dict[str, float] = {pid: 0.0 for pid in sorted(first_set)}
    offset = 0
    for ids in sequences:
        for pid in ids:
            totals[pid] += float(weights[offset])
            offset += 1
    max_deviation = max(abs(total - 1.0) for total in totals.values())
    if max_deviation > 1e-12:
        raise AugmentationError("Patient aggregate weights are not controlled to 1.0")
    if not bool(np.isfinite(weights).all()) or bool((weights <= 0).any()):
        raise AugmentationError("Stacked view weights must be finite positive")
    summary = {
        "n_views": int(n_views),
        "row_count": int(len(weights)),
        "patient_count": int(len(totals)),
        "row_weight": float(per_row_weight),
        "patient_total_weight_expected": 1.0,
        "patient_total_weight_min": float(min(totals.values())),
        "patient_total_weight_max": float(max(totals.values())),
        "patient_total_weight_max_abs_deviation": float(max_deviation),
        "all_patient_weights_controlled": bool(max_deviation <= 1e-12),
    }
    return weights, summary
