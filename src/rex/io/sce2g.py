"""Loader for scE2G enhancer-to-gene predictions and FiNeMo-to-CRE intersection."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .finemo import FinemoHit


@dataclass(frozen=True)
class ScE2GLink:
    """Single cell-state-specific enhancer-to-gene (or promoter-to-gene) link."""

    chrom: str
    start: int
    end: int
    target_gene: str
    score: float
    cell_state: str
    element_class: str = "distal"  # "distal", "intergenic", "genic", or "promoter"

    @property
    def cre_id(self) -> str:
        return f"{self.chrom}:{self.start}-{self.end}"


@dataclass(frozen=True)
class RegulatoryEvidence:
    """Composed cis-regulatory evidence linking a FiNeMo motif hit via a scE2G CRE to a target gene."""

    cell_state: str
    cre_id: str
    target_gene: str
    regulator: str
    sign: str
    e2g_score: float
    hit_score: float
    element_class: str

    @property
    def path_prob(self) -> float:
        return max(0.0, min(1.0, self.e2g_score * self.hit_score))


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_sce2g_links(
    path: str | Path,
    cell_state: str,
    min_score: float = 0.05,
    include_promoters: bool = True,
) -> List[ScE2GLink]:
    """Load scE2G enhancer-to-gene predictions from TSV or TSV.GZ.

    Accepts standard scE2G columns:
        chr, start, end, TargetGene, E2G.Score (or E2G.Score.qnorm / score), class
    """
    path = Path(path)
    links: List[ScE2GLink] = []
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            return links
        fields = set(reader.fieldnames)
        chr_col = next((c for c in ("chr", "chrom", "#chr") if c in fields), "chr")
        gene_col = next((c for c in ("TargetGene", "target_gene", "gene") if c in fields), "TargetGene")
        score_col = next(
            (c for c in ("E2G.Score", "E2G.Score.qnorm", "ABC.Score", "score") if c in fields),
            "E2G.Score",
        )
        class_col = next((c for c in ("class", "element_class", "type") if c in fields), None)

        for row in reader:
            score = float(row[score_col])
            if score < min_score:
                continue
            elem_class = row[class_col] if class_col and row.get(class_col) else "distal"
            if not include_promoters and elem_class.lower() == "promoter":
                continue
            links.append(
                ScE2GLink(
                    chrom=row[chr_col],
                    start=int(row["start"]),
                    end=int(row["end"]),
                    target_gene=row[gene_col],
                    score=max(0.0, min(1.0, score)),
                    cell_state=cell_state,
                    element_class=elem_class,
                )
            )
    return links


def intersect_hits_with_links(
    hits: Sequence[FinemoHit],
    links: Sequence[ScE2GLink],
    flank_bp: int = 0,
) -> List[RegulatoryEvidence]:
    """Intersect FiNeMo motif hits with scE2G CRE intervals per (cell_state, chrom).

    Uses a clean sort-and-sweep interval overlap in O((H + L) log L + K) time with
    zero external dependencies.
    """
    hits_by_key: Dict[Tuple[str, str], List[FinemoHit]] = defaultdict(list)
    links_by_key: Dict[Tuple[str, str], List[ScE2GLink]] = defaultdict(list)

    for h in hits:
        hits_by_key[(h.cell_state, h.chrom)].append(h)
    for lnk in links:
        links_by_key[(lnk.cell_state, lnk.chrom)].append(lnk)

    evidence: List[RegulatoryEvidence] = []
    for key, key_hits in hits_by_key.items():
        key_links = links_by_key.get(key)
        if not key_links:
            continue

        sorted_hits = sorted(key_hits, key=lambda h: (h.start, h.end))
        sorted_links = sorted(key_links, key=lambda lnk: (lnk.start - flank_bp, lnk.end + flank_bp))

        active_start = 0
        n_links = len(sorted_links)

        for h in sorted_hits:
            # Advance lower bound past links that end completely before this hit starts
            while active_start < n_links and (sorted_links[active_start].end + flank_bp) <= h.start:
                active_start += 1
            # Scan overlapping links whose start is before this hit ends
            j = active_start
            while j < n_links and (sorted_links[j].start - flank_bp) < h.end:
                lnk = sorted_links[j]
                if (lnk.end + flank_bp) > h.start:
                    hit_s = h.norm_score if h.norm_score > 0.0 else min(1.0, h.hit_importance)
                    evidence.append(
                        RegulatoryEvidence(
                            cell_state=h.cell_state,
                            cre_id=lnk.cre_id,
                            target_gene=lnk.target_gene,
                            regulator=h.signed_motif if "&" not in h.motif_name else h.motif_name,
                            sign=h.sign,
                            e2g_score=lnk.score,
                            hit_score=hit_s,
                            element_class=lnk.element_class,
                        )
                    )
                j += 1
    return evidence
