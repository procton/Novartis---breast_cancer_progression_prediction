"""M3 censoring-aware evaluation, frozen validation splits, isolation and robustness."""

from .metric import (
    DomainStratifiedScore,
    MetricError,
    MetricInputError,
    MetricInternalError,
    NoComparablePairsError,
    DomainStratificationError,
    PairwiseDiagnostics,
    WithinStudyScore,
    align_predictions_by_id,
    comparable_pair_count,
    domain_stratified_competition_score,
    fold_registry_concordance,
    lifelines_concordance_index,
    pairwise_diagnostics,
    registry_concordance_index,
    within_study_concordance,
)

__all__ = [
    "DomainStratifiedScore",
    "MetricError",
    "MetricInputError",
    "MetricInternalError",
    "NoComparablePairsError",
    "DomainStratificationError",
    "PairwiseDiagnostics",
    "WithinStudyScore",
    "align_predictions_by_id",
    "comparable_pair_count",
    "domain_stratified_competition_score",
    "fold_registry_concordance",
    "lifelines_concordance_index",
    "pairwise_diagnostics",
    "registry_concordance_index",
    "within_study_concordance",
]
