"""scRNA-seq expression loaders (TSV + optional AnnData) and TF paralog disambiguation."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .finemo import FinemoHit


@dataclass
class ExpressionData:
    """Cell-state (and optional metacell) gene expression summary."""

    cell_states: List[str]
    genes: List[str]
    # gene -> {cell_state: mean log-normalized expression}
    state_expr: Dict[str, Dict[str, float]]
    # Optional: cell_state -> {gene: [metacell_1, metacell_2, ...]}
    metacell_expr: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)

    def normalized_gene_activity(self, gene: str) -> Dict[str, float]:
        """Map a gene's expression across cell states into [0, 1]."""
        vals = self.state_expr.get(gene)
        if not vals:
            return {c: 0.0 for c in self.cell_states}
        mx = max(vals.values()) if vals else 0.0
        if mx <= 0.0:
            return {c: 0.0 for c in self.cell_states}
        return {c: max(0.0, vals.get(c, 0.0)) / mx for c in self.cell_states}


@dataclass
class MotifTFMap:
    """Mapping from MotifCompendium archetype names to candidate paralog TF gene symbols."""

    motif_to_tfs: Dict[str, List[Tuple[str, str]]]  # motif_name -> [(tf_symbol, sign)]


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_expression_tsv(
    path: str | Path,
    metacell_path: Optional[str | Path] = None,
) -> ExpressionData:
    """Load gene x cell_state expression matrix from TSV (zero dependencies).

    Expected format: first column is gene symbol (`gene`), remaining columns are cell states.
    Optional `metacell_path` TSV has columns: `cell_state`, `metacell_id`, followed by gene columns
    (or long format: `cell_state`, `metacell_id`, `gene`, `expr`).
    """
    path = Path(path)
    state_expr: Dict[str, Dict[str, float]] = {}
    genes: List[str] = []
    with _open_text(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        cell_states = header[1:]
        for row in reader:
            if not row:
                continue
            g = row[0]
            genes.append(g)
            state_expr[g] = {c: float(v) for c, v in zip(cell_states, row[1:])}

    metacell_expr: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    if metacell_path is not None:
        mpath = Path(metacell_path)
        with _open_text(mpath) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            fields = set(reader.fieldnames or [])
            if {"cell_state", "gene", "expr"}.issubset(fields):
                for row in reader:
                    metacell_expr[row["cell_state"]][row["gene"]].append(float(row["expr"]))
            else:
                gene_cols = [c for c in (reader.fieldnames or []) if c not in ("cell_state", "metacell_id")]
                for row in reader:
                    st = row["cell_state"]
                    for g in gene_cols:
                        metacell_expr[st][g].append(float(row[g]))

    return ExpressionData(
        cell_states=cell_states,
        genes=genes,
        state_expr=state_expr,
        metacell_expr={k: dict(v) for k, v in metacell_expr.items()},
    )


def load_expression_anndata(
    path: str | Path,
    cell_state_key: str = "cell_state",
    metacell_key: Optional[str] = None,
) -> ExpressionData:
    """Load cell-state (and optional metacell) expression from an AnnData `.h5ad` file.

    Requires optional `anndata` and `numpy` packages.
    """
    try:
        import anndata as ad  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Loading `.h5ad` requires optional dependencies `anndata` and `numpy`. "
            "Export a cell-state TSV or install `rex-grn[full]`."
        ) from exc

    adata = ad.read_h5ad(str(path))
    genes = list(adata.var_names)
    states_col = adata.obs[cell_state_key].astype(str).values
    cell_states = sorted(set(states_col.tolist()))

    X = adata.X
    state_expr: Dict[str, Dict[str, float]] = {g: {} for g in genes}
    for st in cell_states:
        mask = states_col == st
        sub = X[mask]
        means = np.asarray(sub.mean(axis=0)).ravel()
        for g, val in zip(genes, means):
            state_expr[g][st] = float(val)

    metacell_expr: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    if metacell_key and metacell_key in adata.obs.columns:
        mc_col = adata.obs[metacell_key].astype(str).values
        for st in cell_states:
            st_mask = states_col == st
            mcs = sorted(set(mc_col[st_mask].tolist()))
            for mc in mcs:
                mask = st_mask & (mc_col == mc)
                means = np.asarray(X[mask].mean(axis=0)).ravel()
                for g, val in zip(genes, means):
                    metacell_expr[st][g].append(float(val))

    return ExpressionData(
        cell_states=cell_states,
        genes=genes,
        state_expr=state_expr,
        metacell_expr={k: dict(v) for k, v in metacell_expr.items()},
    )


def load_motif_to_tf(path: str | Path) -> MotifTFMap:
    """Load motif archetype -> TF paralog symbol mapping from TSV."""
    mapping: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    with _open_text(Path(path)) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            motif = row["motif_name"]
            tf = row["tf_symbol"]
            sign = row.get("sign", "+") or "+"
            mapping[motif].append((tf, sign))
    return MotifTFMap(motif_to_tfs=dict(mapping))


def disambiguate_paralog_hits(
    hits: Sequence[FinemoHit],
    expr: ExpressionData,
    motif_tf_map: MotifTFMap,
    min_tf_rel_expr: float = 0.15,
    keep_archetype: bool = True,
) -> List[FinemoHit]:
    """Resolve shared motif archetypes into expressed TF paralogs per cell state.

    When a motif archetype (e.g. `bHLH`) maps to multiple TFs (`NEUROD1`, `TCF3`),
    scRNA-seq TF expression weights each paralog in cell state `c`:
        score(motif::TF, c) = hit_score * rel_expr(TF, c)
    Optionally retains the original motif archetype (`keep_archetype=True`) so
    paralog-specific lineages separate as specialized children while still
    retaining the broader motif-family signal.
    """
    tf_activity_cache: Dict[str, Dict[str, float]] = {}

    def get_tf_act(tf: str) -> Dict[str, float]:
        if tf not in tf_activity_cache:
            tf_activity_cache[tf] = expr.normalized_gene_activity(tf)
        return tf_activity_cache[tf]

    expanded: List[FinemoHit] = []
    for h in hits:
        # Leave cooperative motif pairs untouched (already specific)
        if "&" in h.motif_name:
            expanded.append(h)
            continue

        candidates = motif_tf_map.motif_to_tfs.get(h.motif_name)
        if not candidates:
            expanded.append(h)
            continue

        matched_any = False
        for tf, map_sign in candidates:
            rel_expr = get_tf_act(tf).get(h.cell_state, 0.0)
            if rel_expr < min_tf_rel_expr:
                continue
            matched_any = True
            eff_sign = "-" if (h.sign == "-" or map_sign == "-") else "+"
            base_score = h.norm_score if h.norm_score > 0.0 else min(1.0, h.hit_importance)
            expanded.append(
                FinemoHit(
                    chrom=h.chrom,
                    start=h.start,
                    end=h.end,
                    motif_name=f"{h.motif_name}::{tf}",
                    strand=h.strand,
                    hit_coefficient=h.hit_coefficient,
                    hit_importance=h.hit_importance,
                    peak_id=h.peak_id,
                    cell_state=h.cell_state,
                    sign=eff_sign,
                    norm_score=base_score * rel_expr,
                )
            )

        if keep_archetype or not matched_any:
            expanded.append(h)

    return expanded
