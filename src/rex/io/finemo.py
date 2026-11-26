"""Loader and normalizer for FiNeMo motif hit tables."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class FinemoHit:
    """Single FiNeMo motif instance called on ChromBPNet contribution scores."""

    chrom: str
    start: int
    end: int
    motif_name: str
    strand: str
    hit_coefficient: float
    hit_importance: float
    peak_id: str
    cell_state: str
    sign: str = "+"  # "+" (activating) or "-" (repressive)
    norm_score: float = 0.0

    @property
    def signed_motif(self) -> str:
        return f"{self.motif_name}({self.sign})"

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.start + self.end)


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_finemo_hits(
    path: str | Path,
    cell_state: str,
    default_sign: str = "+",
    min_coefficient: float = 0.0,
) -> List[FinemoHit]:
    """Load FiNeMo hit calls from a TSV or TSV.GZ file.

    Accepts standard FiNeMo columns:
        chr, start, end, motif_name, strand, hit_coefficient, hit_importance, peak_id
    Also accepts common aliases (`chrom`/`#chr`, `peak_name`, `hit_correlation`, optional `sign`).
    """
    path = Path(path)
    hits: List[FinemoHit] = []
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            return hits
        fields = set(reader.fieldnames)
        chr_col = next((c for c in ("chr", "chrom", "#chr", "seqnames") if c in fields), "chr")
        peak_col = next((c for c in ("peak_id", "peak_name", "region_id") if c in fields), None)
        coef_col = next((c for c in ("hit_coefficient", "hit_coefficient_global", "score") if c in fields), "hit_coefficient")
        imp_col = next((c for c in ("hit_importance", "importance", "contrib") if c in fields), coef_col)

        for row in reader:
            coef = float(row[coef_col])
            imp = float(row[imp_col])
            if abs(coef) < min_coefficient:
                continue
            if "sign" in fields and row["sign"] in ("+", "-"):
                sign = row["sign"]
            else:
                sign = "-" if imp < 0 or coef < 0 else default_sign

            chrom = row[chr_col]
            start = int(row["start"])
            end = int(row["end"])
            peak_id = row[peak_col] if peak_col and row.get(peak_col) else f"{chrom}:{start}-{end}"
            hits.append(
                FinemoHit(
                    chrom=chrom,
                    start=start,
                    end=end,
                    motif_name=row["motif_name"],
                    strand=row.get("strand", "."),
                    hit_coefficient=abs(coef),
                    hit_importance=abs(imp),
                    peak_id=peak_id,
                    cell_state=cell_state,
                    sign=sign,
                    norm_score=0.0,
                )
            )
    return hits


def normalize_finemo_hits(
    hits: Sequence[FinemoHit],
    method: str = "quantile_scale",
) -> List[FinemoHit]:
    """Normalize FiNeMo hit scores into (0, 1] per cell state.

    Because every row in FiNeMo's `hits_unique.tsv` is already a called motif hit
    (absent motifs implicitly have score 0.0), normalization must not map weak called
    hits down to 0.0:
      - `quantile_scale` (default): divides by the 95th percentile per cell state,
        clipped to [0, 1] (preserves magnitude ratios while harmonizing model scales).
      - `percentile`: rank-normalizes called hits into [0.5, 1.0] per cell state.
      - `max_scale`: divides by the cell-state maximum.
    """
    by_state: Dict[str, List[int]] = defaultdict(list)
    raw_scores: List[float] = []
    for idx, h in enumerate(hits):
        by_state[h.cell_state].append(idx)
        raw_scores.append(max(0.0, h.hit_coefficient * max(h.hit_importance, 1e-12)))

    norm_vals = [0.0] * len(hits)
    for state, idxs in by_state.items():
        if not idxs:
            continue
        if method == "quantile_scale":
            vals = sorted(raw_scores[i] for i in idxs)
            q_idx = min(len(vals) - 1, int(0.95 * (len(vals) - 1)))
            scale = vals[q_idx] if vals[q_idx] > 0.0 else (vals[-1] if vals[-1] > 0.0 else 1.0)
            for i in idxs:
                norm_vals[i] = min(1.0, raw_scores[i] / scale)
        elif method == "max_scale":
            hi = max(raw_scores[i] for i in idxs)
            scale = hi if hi > 0.0 else 1.0
            for i in idxs:
                norm_vals[i] = raw_scores[i] / scale
        elif method == "percentile":
            ordered = sorted(idxs, key=lambda i: raw_scores[i])
            n = len(ordered)
            i = 0
            while i < n:
                j = i
                while j + 1 < n and raw_scores[ordered[j + 1]] == raw_scores[ordered[i]]:
                    j += 1
                avg_rank = 0.5 * (i + j) + 1.0
                # Map called hits into [0.5, 1.0] so they stay separated from absent (0.0)
                val = 0.5 + 0.5 * (avg_rank / float(n))
                for k in range(i, j + 1):
                    norm_vals[ordered[k]] = val
                i = j + 1
        else:
            raise ValueError(f"Unknown normalization method: {method!r}")

    return [
        FinemoHit(
            chrom=h.chrom,
            start=h.start,
            end=h.end,
            motif_name=h.motif_name,
            strand=h.strand,
            hit_coefficient=h.hit_coefficient,
            hit_importance=h.hit_importance,
            peak_id=h.peak_id,
            cell_state=h.cell_state,
            sign=h.sign,
            norm_score=norm_vals[idx],
        )
        for idx, h in enumerate(hits)
    ]


def extract_motif_pairs(
    hits: Sequence[FinemoHit],
    max_spacing_bp: int = 150,
    min_norm_score: float = 0.5,
    min_pair_occurrences: int = 3,
) -> List[FinemoHit]:
    """Extract cooperative motif-pair hits F^(2) from co-occurring FiNeMo instances.

    Two distinct signed motifs co-occurring within the same peak and within
    `max_spacing_bp` (center-to-center) generate a synthetic cooperative pair hit
    with motif_name `M1+M2` and score `sqrt(s1 * s2)`.
    """
    by_peak_state: Dict[Tuple[str, str], List[FinemoHit]] = defaultdict(list)
    for h in hits:
        score = h.norm_score if h.norm_score > 0 else h.hit_importance
        if score >= min_norm_score:
            by_peak_state[(h.cell_state, h.peak_id)].append(h)

    candidate_pairs: List[FinemoHit] = []
    pair_counts: Dict[str, int] = defaultdict(int)

    for (state, peak_id), peak_hits in by_peak_state.items():
        if len(peak_hits) < 2:
            continue
        # Deduplicate strongest hit per signed motif inside a peak
        best_by_motif: Dict[str, FinemoHit] = {}
        for h in peak_hits:
            prev = best_by_motif.get(h.signed_motif)
            if prev is None or h.norm_score > prev.norm_score:
                best_by_motif[h.signed_motif] = h

        ordered = sorted(best_by_motif.values(), key=lambda x: x.signed_motif)
        for i in range(len(ordered)):
            h1 = ordered[i]
            for j in range(i + 1, len(ordered)):
                h2 = ordered[j]
                if h1.motif_name == h2.motif_name:
                    continue
                if abs(h1.midpoint - h2.midpoint) <= max_spacing_bp:
                    pair_name = f"{h1.signed_motif}&{h2.signed_motif}"
                    pair_counts[pair_name] += 1
                    s1 = h1.norm_score if h1.norm_score > 0 else h1.hit_importance
                    s2 = h2.norm_score if h2.norm_score > 0 else h2.hit_importance
                    candidate_pairs.append(
                        FinemoHit(
                            chrom=h1.chrom,
                            start=min(h1.start, h2.start),
                            end=max(h1.end, h2.end),
                            motif_name=pair_name,
                            strand=".",
                            hit_coefficient=(h1.hit_coefficient * h2.hit_coefficient) ** 0.5,
                            hit_importance=(h1.hit_importance * h2.hit_importance) ** 0.5,
                            peak_id=peak_id,
                            cell_state=state,
                            sign="+",
                            norm_score=(s1 * s2) ** 0.5,
                        )
                    )

    valid = {name for name, cnt in pair_counts.items() if cnt >= min_pair_occurrences}
    return [h for h in candidate_pairs if h.motif_name in valid]
