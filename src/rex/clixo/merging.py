"""Indexed, regulator-guarded beta-merging for missing-edge recovery in REX-CliXO."""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Set, Tuple

from ..similarity.specificity import RegulatorSpecificity, jensen_shannon_divergence


def check_beta_overlap(
    c1: FrozenSet[str],
    c2: FrozenSet[str],
    adj: Mapping[str, Set[str]],
    beta: float,
) -> bool:
    """Kramer et al. (2014) Eq. (Section 2.2.3) high-overlap check between two cliques.

    Two cliques C_i, C_j are highly overlapping iff for every node a in C_i U C_j:
        |N(a) ∩ (C_i U C_j)| / (|C_i U C_j| - 1) >= beta
    """
    if c1 == c2:
        return False
    union = c1 | c2
    denom = len(union) - 1
    if denom <= 0:
        return False
    min_deg = beta * denom - 1e-12
    for a in union:
        deg = len(adj[a] & union)
        if deg < min_deg:
            return False
    return True


def _clique_state_profile(
    clique: FrozenSet[str],
    unit_state_activity: Mapping[str, Mapping[str, float]],
    cell_states: Sequence[str],
) -> Dict[str, float]:
    """Mean cell-state activity profile across genes/units in a clique."""
    if not clique:
        return {c: 0.0 for c in cell_states}
    prof = {c: 0.0 for c in cell_states}
    n = 0
    for u in clique:
        act = unit_state_activity.get(u)
        if act is None:
            continue
        n += 1
        for c in cell_states:
            prof[c] += act.get(c, 0.0)
    if n > 0:
        for c in cell_states:
            prof[c] /= n
    return prof


def _passes_regulator_guard(
    c1: FrozenSet[str],
    c2: FrozenSet[str],
    unit_state_activity: Optional[Mapping[str, Mapping[str, float]]],
    cell_states: Optional[Sequence[str]],
    max_jsd: Optional[float],
) -> bool:
    """Prevent merging sister cell-type regulons with divergent cell-state specificity.

    Evaluates JSD between the *exclusive* node sets (c1 \\ c2) and (c2 \\ c1)—the exact
    sets between which beta-merging proposes to impute missing edges—so shared
    pleiotropic nodes cannot mask divergent cell-state identities.
    """
    if max_jsd is None or unit_state_activity is None or not cell_states:
        return True
    excl1 = c1 - c2
    excl2 = c2 - c1
    if not excl1 or not excl2:
        return True
    p1 = _clique_state_profile(excl1, unit_state_activity, cell_states)
    p2 = _clique_state_profile(excl2, unit_state_activity, cell_states)
    jsd = jensen_shannon_divergence(p1, p2, cell_states)
    return jsd <= max_jsd


def find_mergeable_component(
    seed: FrozenSet[str],
    node_to_cliques: Mapping[str, Set[FrozenSet[str]]],
    adj: Mapping[str, Set[str]],
    beta: float,
    unit_state_activity: Optional[Mapping[str, Mapping[str, float]]] = None,
    cell_states: Optional[Sequence[str]] = None,
    regulator_guard_jsd: Optional[float] = None,
) -> Set[FrozenSet[str]]:
    """Transitively collect cliques in C_cur that highly overlap with `seed`.

    Uses `node_to_cliques` as an inverted index so only cliques sharing at least one
    vertex with the current frontier are checked (avoiding O(|C_cur|^2) scans).
    """
    if beta >= 1.0:
        return {seed}

    component: Set[FrozenSet[str]] = {seed}
    queue: deque[FrozenSet[str]] = deque([seed])

    while queue:
        cur = queue.popleft()
        # Gather candidate cliques via inverted index (must share >=1 vertex)
        candidates: Set[FrozenSet[str]] = set()
        for v in cur:
            candidates.update(node_to_cliques.get(v, ()))
        for cand in candidates:
            if cand in component:
                continue
            if len(cand) < 2:
                continue
            # Quick lower-bound prune: overlap must be non-trivial
            if not check_beta_overlap(cur, cand, adj, beta):
                continue
            if not _passes_regulator_guard(
                cur, cand, unit_state_activity, cell_states, regulator_guard_jsd
            ):
                continue
            component.add(cand)
            queue.append(cand)

    return component
