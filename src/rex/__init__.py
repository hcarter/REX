"""REX (Regulatory EXtractor): GRN-adapted CliXO for single-cell multi-omics."""

from .clixo import ClixoConfig, ClixoResult, OntologyDAG, TermNode, run_clixo
from .pipeline import RexConfig, RexRunResult, run_rex, run_rex_from_manifest

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ClixoConfig",
    "ClixoResult",
    "OntologyDAG",
    "TermNode",
    "RexConfig",
    "RexRunResult",
    "run_clixo",
    "run_rex",
    "run_rex_from_manifest",
]
