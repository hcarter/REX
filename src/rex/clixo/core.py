"""Core REX-CliXO algorithm (Kramer et al., 2014 + adaptive alpha & guarded beta-merging)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from .dag import OntologyDAG, build_ontology_dag
from .merging import find_mergeable_component


@dataclass
class ClixoConfig:
    """Parameters controlling REX-CliXO DAG inference."""

    alpha: float = 0.0  # Global noise gap (0.0 for exact noiseless mode)
    beta: float = 1.0  # Missing-edge overlap threshold (0.5 recommended for noisy/omics data; 1.0 disables)
    min_clique_size: int = 2  # Minimum term size (Kramer et al. use 2 for exact, 4 for noisy -omics)
    kappa_local_alpha: float = 0.0  # Multiplier on local clique edge SE: alpha(C) = max(alpha, kappa * se(C))
    regulator_guard_jsd: Optional[float] = None  # Block beta-merge when clique cell-state JSD > threshold
    add_root: bool = True
    eps_tie: float = 1e-12


@dataclass
class ClixoResult:
    """Output of a REX-CliXO run."""

    dag: OntologyDAG
    emitted_cliques: List[Tuple[FrozenSet[str], float]]
    n_imputed_edges: int = 0
    n_merged_components: int = 0


def _canon_pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a < b else (b, a)


def run_clixo(
    nodes: Sequence[str],
    distances: Mapping[Tuple[str, str], float],
    config: Optional[ClixoConfig] = None,
    max_similarity: float = 0.0,
    edge_se: Optional[Mapping[Tuple[str, str], float]] = None,
    unit_state_activity: Optional[Mapping[str, Mapping[str, float]]] = None,
    cell_states: Optional[Sequence[str]] = None,
) -> ClixoResult:
    """Run REX-CliXO on a pairwise distance matrix.

    Implements Kramer et al. (2014) dynamic maximal clique maintenance and
    informative clique filtering, extended with:
      - Local heteroscedastic noise gap `alpha(C) = max(alpha, kappa * pooled_se(C))`
      - Inverted-index accelerated, regulator-guarded `beta`-merging
    """
    cfg = config or ClixoConfig()
    node_list = sorted(set(nodes))

    # Canonicalize distances
    dist_map: Dict[Tuple[str, str], float] = {}
    for (a, b), d in distances.items():
        if a == b:
            continue
        p = _canon_pair(a, b)
        if p not in dist_map or d < dist_map[p]:
            dist_map[p] = float(d)

    se_map: Dict[Tuple[str, str], float] = {}
    if edge_se:
        for (a, b), s in edge_se.items():
            if a != b:
                se_map[_canon_pair(a, b)] = float(s)

    # Sort all edges by increasing distance
    sorted_edges = sorted(dist_map.items(), key=lambda kv: (kv[1], kv[0]))

    # Graph state U and dynamic maximal clique structures
    adj: Dict[str, Set[str]] = {v: set() for v in node_list}
    c_cur: Set[FrozenSet[str]] = {frozenset([v]) for v in node_list}
    clique_weight: Dict[FrozenSet[str], float] = {frozenset([v]): 0.0 for v in node_list}
    node_to_cliques: Dict[str, Set[FrozenSet[str]]] = {
        v: {frozenset([v])} for v in node_list
    }

    emitted: List[Tuple[FrozenSet[str], float]] = []
    emitted_set: Set[FrozenSet[str]] = set()
    explained_pairs: Set[Tuple[str, str]] = set()

    n_imputed = 0
    n_merged = 0

    def _add_clique(c: FrozenSet[str], w: float) -> None:
        c_cur.add(c)
        clique_weight[c] = w
        for v in c:
            node_to_cliques[v].add(c)

    def _remove_clique(c: FrozenSet[str]) -> None:
        if c not in c_cur:
            return
        c_cur.remove(c)
        clique_weight.pop(c, None)
        for v in c:
            node_to_cliques[v].discard(c)

    def _is_maximal(cand: FrozenSet[str]) -> bool:
        """Exact maximality check in U: no external node is adjacent to all nodes in cand."""
        it = iter(cand)
        first = next(it)
        common = set(adj[first])
        for v in it:
            common &= adj[v]
            if not common:
                return True
        common -= cand
        return len(common) == 0

    def _clique_max_dist(c: FrozenSet[str]) -> float:
        elems = sorted(c)
        mx = 0.0
        for i in range(len(elems)):
            u = elems[i]
            for j in range(i + 1, len(elems)):
                d = dist_map.get((u, elems[j]), 0.0)
                if d > mx:
                    mx = d
        return mx

    def _add_edge_dynamic(a: str, b: str, edge_dist: float) -> None:
        """Add edge (a, b) to U and dynamically update C_cur (Kramer et al. Section 2.2)."""
        if b in adj[a]:
            return
        adj[a].add(b)
        adj[b].add(a)
        pair = _canon_pair(a, b)
        if pair not in dist_map or edge_dist < dist_map[pair]:
            dist_map[pair] = edge_dist

        ca_snap = list(node_to_cliques[a])
        cb_snap = list(node_to_cliques[b])

        new_maximals: Set[FrozenSet[str]] = set()
        for c_prime in ca_snap:
            cand = (c_prime & adj[b]) | {b}
            if cand not in c_cur and cand not in new_maximals and _is_maximal(cand):
                new_maximals.add(cand)
        for c_prime in cb_snap:
            cand = (c_prime & adj[a]) | {a}
            if cand not in c_cur and cand not in new_maximals and _is_maximal(cand):
                new_maximals.add(cand)

        if not new_maximals:
            return

        # Remove any existing clique in C_a U C_b strictly subsumed by a new maximal clique
        to_remove: Set[FrozenSet[str]] = set()
        for old_c in ca_snap:
            for nc in new_maximals:
                if len(old_c) < len(nc) and old_c.issubset(nc):
                    to_remove.add(old_c)
                    break
        for old_c in cb_snap:
            if old_c in to_remove:
                continue
            for nc in new_maximals:
                if len(old_c) < len(nc) and old_c.issubset(nc):
                    to_remove.add(old_c)
                    break

        for rc in to_remove:
            _remove_clique(rc)
        for nc in new_maximals:
            # Weight of a newly formed clique is max edge weight inside it
            w_nc = _clique_max_dist(nc)
            _add_clique(nc, w_nc)

    def _local_alpha(c: FrozenSet[str]) -> float:
        base = cfg.alpha
        if cfg.kappa_local_alpha <= 0.0 or not se_map:
            return base
        elems = sorted(c)
        ses: List[float] = []
        for i in range(len(elems)):
            u = elems[i]
            for j in range(i + 1, len(elems)):
                s = se_map.get((u, elems[j]))
                if s is not None:
                    ses.append(s)
        if not ses:
            return base
        pooled_se = math.sqrt(sum(s * s for s in ses) / len(ses))
        return max(base, cfg.kappa_local_alpha * pooled_se)

    def _informative_cliques(candidates: Sequence[FrozenSet[str]]) -> List[FrozenSet[str]]:
        """Filter to necessary + novel cliques (Kramer et al. Section 2.2)."""
        # Count how many cliques in C_cur cover each pair
        pair_cover_count: Dict[Tuple[str, str], int] = defaultdict(int)
        for c in c_cur:
            if len(c) < 2:
                continue
            elems = sorted(c)
            for i in range(len(elems)):
                u = elems[i]
                for j in range(i + 1, len(elems)):
                    pair_cover_count[(u, elems[j])] += 1

        informative: List[FrozenSet[str]] = []
        for c in candidates:
            if len(c) < cfg.min_clique_size or c in emitted_set:
                continue
            elems = sorted(c)
            is_necessary = False
            is_novel = False
            for i in range(len(elems)):
                u = elems[i]
                for j in range(i + 1, len(elems)):
                    p = (u, elems[j])
                    if pair_cover_count[p] == 1:
                        is_necessary = True
                    if p not in explained_pairs:
                        is_novel = True
                    if is_necessary and is_novel:
                        break
                if is_necessary and is_novel:
                    break
            if is_necessary and is_novel:
                informative.append(c)
        return informative

    def _emit_ready_cliques(current_t: Optional[float], flush: bool = False) -> None:
        nonlocal n_imputed, n_merged
        # Repeat if beta-merging creates new cliques ready to emit
        while True:
            eligible: List[FrozenSet[str]] = []
            for c in c_cur:
                if len(c) < cfg.min_clique_size or c in emitted_set:
                    continue
                w_c = clique_weight.get(c, 0.0)
                if flush:
                    eligible.append(c)
                elif current_t is not None:
                    a_c = _local_alpha(c)
                    if a_c <= 0.0:
                        if w_c <= current_t + cfg.eps_tie:
                            eligible.append(c)
                    else:
                        if w_c < current_t - a_c - cfg.eps_tie:
                            eligible.append(c)

            if not eligible:
                break

            # Step 8 (Missing edges): check beta-overlap BEFORE emitting
            if cfg.beta < 1.0:
                merged_any = False
                for seed in sorted(eligible, key=lambda s: (-len(s), sorted(s))):
                    if seed not in c_cur:
                        continue
                    comp = find_mergeable_component(
                        seed=seed,
                        node_to_cliques=node_to_cliques,
                        adj=adj,
                        beta=cfg.beta,
                        unit_state_activity=unit_state_activity,
                        cell_states=cell_states,
                        regulator_guard_jsd=cfg.regulator_guard_jsd,
                    )
                    if len(comp) > 1:
                        union_nodes = sorted(set().union(*comp))
                        merge_w = max(clique_weight.get(c, 0.0) for c in comp)
                        added_edges = 0
                        for i in range(len(union_nodes)):
                            u = union_nodes[i]
                            for j in range(i + 1, len(union_nodes)):
                                v = union_nodes[j]
                                if v not in adj[u]:
                                    _add_edge_dynamic(u, v, merge_w)
                                    added_edges += 1
                        if added_edges > 0:
                            n_imputed += added_edges
                            n_merged += 1
                            merged_any = True
                            break
                if merged_any:
                    # Re-evaluate eligible cliques after graph update
                    continue

            inf = _informative_cliques(eligible)
            if not inf:
                break

            # Emit in deterministic order (smallest weight, then size, then lexicographic)
            inf.sort(key=lambda c: (clique_weight.get(c, 0.0), len(c), sorted(c)))
            for c in inf:
                w_c = clique_weight.get(c, 0.0)
                emitted.append((c, w_c))
                emitted_set.add(c)
                elems = sorted(c)
                for i in range(len(elems)):
                    u = elems[i]
                    for j in range(i + 1, len(elems)):
                        explained_pairs.add((u, elems[j]))
            break

    # Main progressive thresholding loop
    idx = 0
    n_edges = len(sorted_edges)
    use_alpha = cfg.alpha > 0.0 or (cfg.kappa_local_alpha > 0.0 and bool(se_map))

    while idx < n_edges:
        t = sorted_edges[idx][1]

        # When alpha > 0, emit cliques that have survived past [w(C), w(C) + alpha(C)]
        # right before edges at the new threshold t can alter them.
        if use_alpha:
            _emit_ready_cliques(current_t=t, flush=False)

        # Pop all edges matching current threshold t
        while idx < n_edges and abs(sorted_edges[idx][1] - t) <= cfg.eps_tie:
            (a, b), d = sorted_edges[idx]
            _add_edge_dynamic(a, b, d)
            idx += 1

        # In exact mode (alpha == 0), emit informative cliques at each distinct threshold t
        if not use_alpha:
            _emit_ready_cliques(current_t=t, flush=False)

    # Final flush to emit remaining informative cliques (e.g., top-level terms)
    _emit_ready_cliques(current_t=None, flush=True)

    dag = build_ontology_dag(
        emitted_cliques=emitted,
        terminals=node_list,
        max_similarity=max_similarity,
        add_root=cfg.add_root,
    )
    return ClixoResult(
        dag=dag,
        emitted_cliques=emitted,
        n_imputed_edges=n_imputed,
        n_merged_components=n_merged,
    )
