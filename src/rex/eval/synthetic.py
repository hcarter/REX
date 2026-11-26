"""Synthetic multi-cell-type GRN benchmark generator (FiNeMo + scE2G + scRNA-seq)."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from ..clixo.dag import OntologyDAG, build_ontology_dag
from ..io.finemo import FinemoHit
from ..io.sce2g import ScE2GLink
from ..io.scrna import ExpressionData, MotifTFMap


@dataclass
class SyntheticGRNBenchmark:
    """In-memory and optional on-disk synthetic multi-cell-type GRN dataset with ground truth."""

    cell_states: List[str]
    hits: List[FinemoHit]
    links: List[ScE2GLink]
    expression: ExpressionData
    motif_tf_map: MotifTFMap
    ground_truth_dag: OntologyDAG
    ground_truth_terms: Dict[str, FrozenSet[str]]
    pleiotropic_genes: Set[str]
    term_expected_regulators: Dict[str, Set[str]]


def generate_synthetic_grn_dataset(
    n_per_module: int = 5,
    missing_link_rate: float = 0.0,
    noise_sd: float = 0.03,
    n_metacells: int = 8,
    seed: int = 7,
    write_dir: Optional[str | Path] = None,
) -> SyntheticGRNBenchmark:
    """Generate a realistic multi-cell-type regulatory hierarchy benchmark.

    Biology encoded in the ground-truth DAG:
      - 6 cell states across 2 lineages:
          Neural: Purkinje, Granule, Astrocyte
          Immune: TCell, BCell, Macrophage
      - Specialized cell-type modules (high IC = log 6):
          * `Purkinje_program`: driven by `LHX1` (+ pan-neural `bHLH::NEUROD1`)
          * `Granule_program`: driven by `PAX6` (+ pan-neural `bHLH::NEUROD1`)
          * `TCell_program`: driven by `TCF7` (+ pan-immune `bHLH::TCF3`)
          * `BCell_program`: driven by `PAX5` (+ pan-immune `bHLH::TCF3`)
      - Pan-lineage parent modules (medium IC = log 2):
          * `Neural_lineage`: Purkinje + Granule + pan-neural core, driven by `bHLH::NEUROD1`
          * `Immune_lineage`: TCell + BCell + pan-immune core, driven by `bHLH::TCF3`
        Notice that `NEUROD1` and `TCF3` share the SAME FiNeMo motif archetype `bHLH`,
        testing scRNA-seq paralog TF disambiguation!
      - Ubiquitous / housekeeping module (low IC = epsilon_0):
          * `Housekeeping_program`: promoter-driven by ubiquitous `SP1` across all 6 states
            with strong co-expression — tests that REX places it at a general upper tier,
            NOT falsely as a specialized leaf!
      - Pleiotropic genes:
          * 2 genes carry BOTH a Purkinje enhancer (`LHX1` + `bHLH`) AND a TCell enhancer
            (`TCF7` + `bHLH`), testing multi-parent DAG recovery!
    """
    rng = random.Random(seed)
    cell_states = ["Purkinje", "Granule", "Astrocyte", "TCell", "BCell", "Macrophage"]
    neural_states = ["Purkinje", "Granule", "Astrocyte"]
    immune_states = ["TCell", "BCell", "Macrophage"]

    # Build gene sets
    purk_only = [f"PURK_{i}" for i in range(n_per_module)]
    gran_only = [f"GRAN_{i}" for i in range(n_per_module)]
    neural_core = [f"NEUR_{i}" for i in range(n_per_module)]
    tcell_only = [f"TCELL_{i}" for i in range(n_per_module)]
    bcell_only = [f"BCELL_{i}" for i in range(n_per_module)]
    immune_core = [f"IMM_{i}" for i in range(n_per_module)]
    hk_genes = [f"HK_{i}" for i in range(n_per_module)]
    pleio_genes = ["PLEIO_0", "PLEIO_1"]

    all_target_genes = (
        purk_only
        + gran_only
        + neural_core
        + tcell_only
        + bcell_only
        + immune_core
        + hk_genes
        + pleio_genes
    )

    # TF genes (for scRNA-seq paralog disambiguation)
    tf_profiles: Dict[str, List[str]] = {
        "LHX1": ["Purkinje"],
        "PAX6": ["Granule"],
        "NEUROD1": neural_states,
        "TCF7": ["TCell"],
        "PAX5": ["BCell"],
        "TCF3": immune_states,
        "SP1": cell_states,
    }
    motif_tf_map = MotifTFMap(
        motif_to_tfs={
            "LHX1_motif": [("LHX1", "+")],
            "PAX6_motif": [("PAX6", "+")],
            "bHLH_motif": [("NEUROD1", "+"), ("TCF3", "+")],  # Shared paralog archetype!
            "TCF7_motif": [("TCF7", "+")],
            "PAX5_motif": [("PAX5", "+")],
            "SP1_motif": [("SP1", "+")],
        }
    )

    # Define ground-truth terms
    gt_terms: Dict[str, FrozenSet[str]] = {
        "Purkinje_program": frozenset(purk_only + pleio_genes),
        "Granule_program": frozenset(gran_only),
        "Neural_lineage": frozenset(purk_only + gran_only + neural_core + pleio_genes),
        "TCell_program": frozenset(tcell_only + pleio_genes),
        "BCell_program": frozenset(bcell_only),
        "Immune_lineage": frozenset(tcell_only + bcell_only + immune_core + pleio_genes),
        "Housekeeping_program": frozenset(hk_genes),
    }

    term_expected_regulators = {
        "Purkinje_program": {"LHX1_motif::LHX1(+)"},
        "Granule_program": {"PAX6_motif::PAX6(+)"},
        "Neural_lineage": {"bHLH_motif::NEUROD1(+)"},
        "TCell_program": {"TCF7_motif::TCF7(+)"},
        "BCell_program": {"PAX5_motif::PAX5(+)"},
        "Immune_lineage": {"bHLH_motif::TCF3(+)"},
        "Housekeeping_program": {"SP1_motif::SP1(+)"},
    }

    # Build synthetic expression (mean per cell state + metacell replicates)
    gene_active_states: Dict[str, List[str]] = {}
    for g in purk_only:
        gene_active_states[g] = ["Purkinje"]
    for g in gran_only:
        gene_active_states[g] = ["Granule"]
    for g in neural_core:
        gene_active_states[g] = neural_states
    for g in tcell_only:
        gene_active_states[g] = ["TCell"]
    for g in bcell_only:
        gene_active_states[g] = ["BCell"]
    for g in immune_core:
        gene_active_states[g] = immune_states
    for g in hk_genes:
        gene_active_states[g] = cell_states
    for g in pleio_genes:
        gene_active_states[g] = ["Purkinje", "TCell"]
    for tf, sts in tf_profiles.items():
        gene_active_states[tf] = sts

    all_genes_expr = sorted(gene_active_states.keys())
    state_expr: Dict[str, Dict[str, float]] = {}
    metacell_expr: Dict[str, Dict[str, List[float]]] = {c: {} for c in cell_states}

    # Shared module latent factors per cell state so co-regulated genes correlate across metacells
    latent_factors: Dict[Tuple[str, str], List[float]] = {}
    for c in cell_states:
        for mod in list(gt_terms.keys()) + ["bg"]:
            latent_factors[(c, mod)] = [rng.gauss(0.0, 0.35) for _ in range(n_metacells)]

    def _primary_module(g: str, c: str) -> str:
        if g in purk_only or (g in pleio_genes and c == "Purkinje"):
            return "Purkinje_program"
        if g in gran_only:
            return "Granule_program"
        if g in neural_core:
            return "Neural_lineage"
        if g in tcell_only or (g in pleio_genes and c == "TCell"):
            return "TCell_program"
        if g in bcell_only:
            return "BCell_program"
        if g in immune_core:
            return "Immune_lineage"
        if g in hk_genes:
            return "Housekeeping_program"
        return "bg"

    for g in all_genes_expr:
        active = set(gene_active_states[g])
        state_expr[g] = {}
        for c in cell_states:
            base = 4.0 if c in active else 0.05
            mean_val = max(0.0, base + rng.gauss(0.0, noise_sd))
            state_expr[g][c] = round(mean_val, 4)
            mod = _primary_module(g, c)
            fac = latent_factors[(c, mod)]
            metacell_expr[c][g] = [
                round(max(0.0, mean_val + (fac[k] if c in active else 0.0) + rng.gauss(0.0, 0.12)), 4)
                for k in range(n_metacells)
            ]

    expr = ExpressionData(
        cell_states=cell_states,
        genes=all_genes_expr,
        state_expr=state_expr,
        metacell_expr=metacell_expr,
    )

    # Build synthetic FiNeMo hits + scE2G links
    hits: List[FinemoHit] = []
    links: List[ScE2GLink] = []

    coord_cursor = 10_000

    def _add_cre(
        gene: str,
        states: List[str],
        motifs: List[str],
        elem_class: str = "distal",
        e2g_base: float = 0.85,
        hit_base: float = 0.85,
    ) -> None:
        nonlocal coord_cursor
        start = coord_cursor
        end = coord_cursor + 500
        coord_cursor += 2000
        peak_id = f"chr1:{start}-{end}"

        for c in states:
            if missing_link_rate > 0.0 and rng.random() < missing_link_rate:
                continue
            e2g_s = max(0.1, min(0.99, e2g_base + rng.gauss(0.0, noise_sd)))
            links.append(
                ScE2GLink(
                    chrom="chr1",
                    start=start,
                    end=end,
                    target_gene=gene,
                    score=round(e2g_s, 4),
                    cell_state=c,
                    element_class=elem_class,
                )
            )
            for m_idx, motif in enumerate(motifs):
                m_start = start + 100 + m_idx * 40
                m_end = m_start + 12
                h_s = max(0.1, min(0.99, hit_base + rng.gauss(0.0, noise_sd)))
                hits.append(
                    FinemoHit(
                        chrom="chr1",
                        start=m_start,
                        end=m_end,
                        motif_name=motif,
                        strand="+",
                        hit_coefficient=round(h_s, 4),
                        hit_importance=round(h_s, 4),
                        peak_id=peak_id,
                        cell_state=c,
                        sign="+",
                        norm_score=round(h_s, 4),
                    )
                )

    for g in purk_only:
        _add_cre(g, ["Purkinje"], ["LHX1_motif", "bHLH_motif"])
    for g in gran_only:
        _add_cre(g, ["Granule"], ["PAX6_motif", "bHLH_motif"])
    for g in neural_core:
        _add_cre(g, neural_states, ["bHLH_motif"])
    for g in tcell_only:
        _add_cre(g, ["TCell"], ["TCF7_motif", "bHLH_motif"])
    for g in bcell_only:
        _add_cre(g, ["BCell"], ["PAX5_motif", "bHLH_motif"])
    for g in immune_core:
        _add_cre(g, immune_states, ["bHLH_motif"])
    for g in hk_genes:
        _add_cre(g, cell_states, ["SP1_motif"], elem_class="promoter", e2g_base=0.92, hit_base=0.92)
    # Pleiotropic genes get TWO modular cell-type-specific enhancers!
    for g in pleio_genes:
        _add_cre(g, ["Purkinje"], ["LHX1_motif", "bHLH_motif"])
        _add_cre(g, ["TCell"], ["TCF7_motif", "bHLH_motif"])

    # Ground-truth OntologyDAG
    gt_dag = build_ontology_dag(
        emitted_cliques=[
            (gt_terms["Purkinje_program"], 0.1),
            (gt_terms["Granule_program"], 0.1),
            (gt_terms["TCell_program"], 0.1),
            (gt_terms["BCell_program"], 0.1),
            (gt_terms["Neural_lineage"], 0.5),
            (gt_terms["Immune_lineage"], 0.5),
            (gt_terms["Housekeeping_program"], 0.9),
        ],
        terminals=all_target_genes,
        max_similarity=1.0,
        add_root=True,
    )

    if write_dir is not None:
        out = Path(write_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Write per-state FiNeMo TSVs & scE2G TSVs
        for c in cell_states:
            f_path = out / f"finemo_{c}.tsv"
            with open(f_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(["chr", "start", "end", "motif_name", "strand", "hit_coefficient", "hit_importance", "peak_id", "sign"])
                for h in hits:
                    if h.cell_state == c:
                        w.writerow([h.chrom, h.start, h.end, h.motif_name, h.strand, h.hit_coefficient, h.hit_importance, h.peak_id, h.sign])

            e_path = out / f"sce2g_{c}.tsv"
            with open(e_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(["chr", "start", "end", "TargetGene", "E2G.Score", "class"])
                for lnk in links:
                    if lnk.cell_state == c:
                        w.writerow([lnk.chrom, lnk.start, lnk.end, lnk.target_gene, lnk.score, lnk.element_class])

        # Write expression TSV
        with open(out / "expression.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["gene"] + cell_states)
            for g in all_genes_expr:
                w.writerow([g] + [state_expr[g][c] for c in cell_states])

        # Write motif_to_tf TSV
        with open(out / "motif_to_tf.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["motif_name", "tf_symbol", "sign"])
            for motif, tfs in motif_tf_map.motif_to_tfs.items():
                for tf, sign in tfs:
                    w.writerow([motif, tf, sign])

        # Write manifest TSV
        with open(out / "cell_states.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["cell_state", "finemo_path", "sce2g_path", "lineage_weight"])
            for c in cell_states:
                w.writerow([c, str(out / f"finemo_{c}.tsv"), str(out / f"sce2g_{c}.tsv"), "1.0"])

    return SyntheticGRNBenchmark(
        cell_states=cell_states,
        hits=hits,
        links=links,
        expression=expr,
        motif_tf_map=motif_tf_map,
        ground_truth_dag=gt_dag,
        ground_truth_terms=gt_terms,
        pleiotropic_genes=set(pleio_genes),
        term_expected_regulators=term_expected_regulators,
    )
