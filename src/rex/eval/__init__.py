"""Evaluation utilities: ontology alignment and synthetic multi-cell-type GRN benchmarks."""

from .alignment import AlignmentResult, align_ontologies, exact_recovery_metrics
from .synthetic import SyntheticGRNBenchmark, generate_synthetic_grn_dataset

__all__ = [
    "AlignmentResult",
    "align_ontologies",
    "exact_recovery_metrics",
    "SyntheticGRNBenchmark",
    "generate_synthetic_grn_dataset",
]
