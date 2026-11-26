"""Specificity scoring and multi-omic regulatory similarity construction."""

from .cis_trans import (
    SimilarityGraph,
    build_rex_similarity,
    compose_noisy_or_activity,
)
from .specificity import (
    RegulatorSpecificity,
    compute_regulator_specificity,
    jensen_shannon_divergence,
)

__all__ = [
    "RegulatorSpecificity",
    "SimilarityGraph",
    "compute_regulator_specificity",
    "jensen_shannon_divergence",
    "compose_noisy_or_activity",
    "build_rex_similarity",
]
