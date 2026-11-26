"""REX-CliXO core DAG inference engine."""

from .core import ClixoConfig, ClixoResult, run_clixo
from .dag import OntologyDAG, TermNode, build_ontology_dag
from .merging import check_beta_overlap, find_mergeable_component

__all__ = [
    "ClixoConfig",
    "ClixoResult",
    "OntologyDAG",
    "TermNode",
    "run_clixo",
    "build_ontology_dag",
    "check_beta_overlap",
    "find_mergeable_component",
]
