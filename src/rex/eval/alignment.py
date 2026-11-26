"""Ontology alignment (exact, permissive, and strict) following Dutkowski et al. / Kramer et al."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ..clixo.dag import OntologyDAG


@dataclass
class AlignmentResult:
    """Precision, recall, F1, and 1-to-1 term mapping between an inferred and reference DAG."""

    mode: str  # "exact", "permissive", or "strict"
    precision: float
    recall: float
    f1: float
    matched_pairs: List[Tuple[str, str, float]]  # (inferred_id, ref_id, score)
    n_inferred: int
    n_reference: int


def _jaccard(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def exact_recovery_metrics(
    inferred: OntologyDAG,
    reference: OntologyDAG,
    exclude_root: bool = False,
) -> AlignmentResult:
    """Compute exact term identity precision & recall (Kramer et al. Fig. 2A)."""
    inf_terms = {
        tid: t.members
        for tid, t in inferred.terms.items()
        if not (exclude_root and tid == inferred.root_id)
    }
    ref_terms = {
        tid: t.members
        for tid, t in reference.terms.items()
        if not (exclude_root and tid == reference.root_id)
    }

    ref_by_set = {m: tid for tid, m in ref_terms.items()}
    matched: List[Tuple[str, str, float]] = []
    for tid, members in sorted(inf_terms.items()):
        rid = ref_by_set.get(members)
        if rid is not None:
            matched.append((tid, rid, 1.0))

    n_inf = len(inf_terms)
    n_ref = len(ref_terms)
    prec = len(matched) / n_inf if n_inf else 0.0
    rec = len(matched) / n_ref if n_ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return AlignmentResult(
        mode="exact",
        precision=prec,
        recall=rec,
        f1=f1,
        matched_pairs=matched,
        n_inferred=n_inf,
        n_reference=n_ref,
    )


def align_ontologies(
    inferred: OntologyDAG,
    reference: OntologyDAG,
    strict: bool = True,
    min_score: float = 0.5,
    exclude_root: bool = False,
) -> AlignmentResult:
    """Greedy 1-to-1 structurally consistent ontology alignment (permissive or strict).

    Enforces Kramer et al. Section 2.3.1 structural conflict rules:
      - Permissive: forbids parent-child criss-cross between aligned pairs.
      - Strict: requires descendant relations in `inferred` to map to descendant
        relations in `reference` (and vice versa for ancestor preservation).
    """
    inf_ids = [
        tid for tid in inferred.terms if not (exclude_root and tid == inferred.root_id)
    ]
    ref_ids = [
        tid for tid in reference.terms if not (exclude_root and tid == reference.root_id)
    ]

    inf_desc = {tid: inferred.descendants(tid) for tid in inf_ids}
    ref_desc = {tid: reference.descendants(tid) for tid in ref_ids}

    # Score all candidate pairs by intrinsic Jaccard similarity
    candidates: List[Tuple[float, str, str]] = []
    for i_id in inf_ids:
        mi = inferred.terms[i_id].members
        for r_id in ref_ids:
            score = _jaccard(mi, reference.terms[r_id].members)
            if score >= min_score:
                candidates.append((score, i_id, r_id))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_inf: Set[str] = set()
    used_ref: Set[str] = set()
    matched: List[Tuple[str, str, float]] = []

    def _has_conflict(i1: str, r1: str, i2: str, r2: str) -> bool:
        i1_desc_i2 = i1 in inf_desc[i2]
        i2_desc_i1 = i2 in inf_desc[i1]
        r1_desc_r2 = r1 in ref_desc[r2]
        r2_desc_r1 = r2 in ref_desc[r1]

        if not strict:
            # Permissive: forbid parent-child criss-cross
            if i1_desc_i2 and r2_desc_r1:
                return True
            if i2_desc_i1 and r1_desc_r2:
                return True
            return False

        # Strict: descendant relations must be preserved
        if i1_desc_i2 and not r1_desc_r2:
            return True
        if i2_desc_i1 and not r2_desc_r1:
            return True
        return False

    for score, i_id, r_id in candidates:
        if i_id in used_inf or r_id in used_ref:
            continue
        if any(_has_conflict(i_id, r_id, pi, pr) for pi, pr, _ in matched):
            continue
        used_inf.add(i_id)
        used_ref.add(r_id)
        matched.append((i_id, r_id, score))

    n_inf = len(inf_ids)
    n_ref = len(ref_ids)
    prec = len(matched) / n_inf if n_inf else 0.0
    rec = len(matched) / n_ref if n_ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return AlignmentResult(
        mode="strict" if strict else "permissive",
        precision=prec,
        recall=rec,
        f1=f1,
        matched_pairs=matched,
        n_inferred=n_inf,
        n_reference=n_ref,
    )
