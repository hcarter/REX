"""End-to-end REX pipeline combining FiNeMo, scE2G, scRNA-seq, and REX-CliXO."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from .annotate.semantics import annotate_dag
from .clixo.core import ClixoConfig, ClixoResult, run_clixo
from .clixo.dag import OntologyDAG
from .io.finemo import FinemoHit, extract_motif_pairs, load_finemo_hits, normalize_finemo_hits
from .io.sce2g import RegulatoryEvidence, ScE2GLink, intersect_hits_with_links, load_sce2g_links
from .io.scrna import (
    ExpressionData,
    MotifTFMap,
    disambiguate_paralog_hits,
    load_expression_anndata,
    load_expression_tsv,
    load_motif_to_tf,
)
from .similarity.cis_trans import SimilarityGraph, build_rex_similarity
from .similarity.specificity import RegulatorSpecificity, compute_regulator_specificity


@dataclass
class RexConfig:
    """Configuration for the full REX regulatory ontology inference pipeline."""

    mode: str = "gene"  # "gene" or "cre_gene"
    normalize_hits: bool = True
    normalize_method: str = "quantile_scale"
    extract_pairs: bool = False
    max_pair_spacing_bp: int = 150
    disambiguate_paralogs: bool = True
    keep_motif_archetypes: bool = False  # False avoids merging lineages via shared paralog archetype
    min_tf_rel_expr: float = 0.15
    epsilon_0: float = 0.25
    eta_trans: float = 0.0  # Weight on expression-only fallback (0.0 = pure cis-regulatory)
    metacell_corr_weight: float = 0.20
    min_similarity: float = 0.05
    top_k_per_node: Optional[int] = None
    mutual_knn: bool = False
    n_bootstrap: int = 0
    clixo: ClixoConfig = field(
        default_factory=lambda: ClixoConfig(
            alpha=0.15,
            beta=0.5,
            min_clique_size=3,
            kappa_local_alpha=2.0,
            regulator_guard_jsd=0.65,
            add_root=True,
        )
    )


@dataclass
class RexRunResult:
    """Complete artifacts from a REX run."""

    dag: OntologyDAG
    clixo_result: ClixoResult
    similarity_graph: SimilarityGraph
    specificity: RegulatorSpecificity
    evidence: List[RegulatoryEvidence]


def run_rex(
    hits: Sequence[FinemoHit],
    links: Sequence[ScE2GLink],
    expr: ExpressionData,
    motif_tf_map: Optional[MotifTFMap] = None,
    state_weights: Optional[Mapping[str, float]] = None,
    config: Optional[RexConfig] = None,
) -> RexRunResult:
    """Run REX from in-memory FiNeMo hits, scE2G links, and scRNA-seq expression."""
    cfg = config or RexConfig()

    # 1. Optional per-state normalization of FiNeMo hit scores
    proc_hits = (
        normalize_finemo_hits(hits, method=cfg.normalize_method)
        if cfg.normalize_hits
        else list(hits)
    )

    # 2. Optional cooperative motif-pair extraction F^(2)
    if cfg.extract_pairs:
        pair_hits = extract_motif_pairs(
            proc_hits,
            max_spacing_bp=cfg.max_pair_spacing_bp,
        )
        proc_hits = list(proc_hits) + pair_hits

    # 3. Optional scRNA-seq paralog TF disambiguation
    if cfg.disambiguate_paralogs and motif_tf_map is not None:
        proc_hits = disambiguate_paralog_hits(
            proc_hits,
            expr=expr,
            motif_tf_map=motif_tf_map,
            min_tf_rel_expr=cfg.min_tf_rel_expr,
            keep_archetype=cfg.keep_motif_archetypes,
        )

    # 4. Intersect FiNeMo hits with scE2G CRE links -> composed evidence
    evidence = intersect_hits_with_links(proc_hits, links)

    # 5. Compute regulator cell-state specificity IC(r)
    specificity = compute_regulator_specificity(
        evidence=evidence,
        cell_states=expr.cell_states,
        state_weights=state_weights,
        epsilon_0=cfg.epsilon_0,
    )

    # 6. Build specificity-weighted REX similarity graph
    sim_graph = build_rex_similarity(
        evidence=evidence,
        specificity=specificity,
        expr=expr,
        mode=cfg.mode,
        eta_trans=cfg.eta_trans,
        metacell_corr_weight=cfg.metacell_corr_weight,
        min_similarity=cfg.min_similarity,
        top_k_per_node=cfg.top_k_per_node,
        mutual_knn=cfg.mutual_knn,
        n_bootstrap=cfg.n_bootstrap,
    )

    # 7. Run REX-CliXO DAG extractor
    distances = sim_graph.to_distance_matrix()
    clixo_res = run_clixo(
        nodes=sim_graph.nodes,
        distances=distances,
        config=cfg.clixo,
        max_similarity=sim_graph.max_similarity,
        edge_se=sim_graph.edge_se,
        unit_state_activity=sim_graph.unit_state_activity,
        cell_states=expr.cell_states,
    )

    # 8. Post-inference mechanistic & parent-conditioned semantic annotation
    annotate_dag(
        dag=clixo_res.dag,
        sim_graph=sim_graph,
        specificity=specificity,
        evidence=evidence,
    )

    return RexRunResult(
        dag=clixo_res.dag,
        clixo_result=clixo_res,
        similarity_graph=sim_graph,
        specificity=specificity,
        evidence=evidence,
    )


def run_rex_from_manifest(
    manifest_path: str | Path,
    expression_path: str | Path,
    motif_to_tf_path: Optional[str | Path] = None,
    metacell_path: Optional[str | Path] = None,
    cell_state_key: str = "cell_state",
    config: Optional[RexConfig] = None,
) -> RexRunResult:
    """Load FiNeMo, scE2G, and scRNA-seq files from a cell-state manifest and run REX."""
    manifest_path = Path(manifest_path)
    all_hits: List[FinemoHit] = []
    all_links: List[ScE2GLink] = []
    state_weights: Dict[str, float] = {}

    with open(manifest_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            st = row["cell_state"]
            if row.get("lineage_weight"):
                state_weights[st] = float(row["lineage_weight"])
            all_hits.extend(load_finemo_hits(row["finemo_path"], cell_state=st))
            all_links.extend(load_sce2g_links(row["sce2g_path"], cell_state=st))

    expr_path = Path(expression_path)
    if str(expr_path).endswith(".h5ad"):
        expr = load_expression_anndata(expr_path, cell_state_key=cell_state_key)
    else:
        expr = load_expression_tsv(expr_path, metacell_path=metacell_path)

    mtf = load_motif_to_tf(motif_to_tf_path) if motif_to_tf_path else None

    return run_rex(
        hits=all_hits,
        links=all_links,
        expr=expr,
        motif_tf_map=mtf,
        state_weights=state_weights or None,
        config=config,
    )
