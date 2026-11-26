"""Composing FiNeMo x scE2G paths and computing specificity-weighted REX similarity."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..io.sce2g import RegulatoryEvidence
from ..io.scrna import ExpressionData
from .specificity import RegulatorSpecificity


@dataclass
class SimilarityGraph:
    """Sparse weighted regulatory similarity graph ready for REX-CliXO."""

    nodes: List[str]
    # Undirected pair (u, v) with u < v -> similarity S_REX(u, v)
    similarities: Dict[Tuple[str, str], float]
    # Optional per-edge standard error sigma_hat(u, v) for local noise gap alpha(C)
    edge_se: Dict[Tuple[str, str], float] = field(default_factory=dict)
    # Per-edge dominant driving regulator (if cis-driven)
    edge_driver: Dict[Tuple[str, str], str] = field(default_factory=dict)
    # Unit -> {regulator: affinity u[i, r]}
    unit_regulator_affinity: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # Unit -> {cell_state: normalized activity}
    unit_state_activity: Dict[str, Dict[str, float]] = field(default_factory=dict)
    max_similarity: float = 0.0

    def to_distance_matrix(self) -> Dict[Tuple[str, str], float]:
        """Convert similarities S(u, v) into distances M(u, v) = S_max - S(u, v)."""
        s_max = self.max_similarity
        if s_max <= 0.0 and self.similarities:
            s_max = max(self.similarities.values())
        return {pair: max(0.0, s_max - s) for pair, s in self.similarities.items()}


def compose_noisy_or_activity(
    evidence: Sequence[RegulatoryEvidence],
    mode: str = "gene",
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compose `FiNeMo x scE2G` regulatory paths via noisy-OR.

    Returns nested dict: `unit -> regulator -> cell_state -> a[unit, reg, state] in [0, 1]`.

    In `mode="gene"`, multiple enhancers linked to gene `g` in state `c` combine via:
        a[g, r, c] = 1 - prod_e (1 - L_scE2G(e, g, c) * h_FiNeMo(e, r, c))
    In `mode="cre_gene"`, each `(cre_id, target_gene)` pair is kept as a distinct terminal unit.
    """
    # Track prod(1 - p) in log-complement or direct product form
    comp_prod: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: 1.0))
    )
    for ev in evidence:
        p = ev.path_prob
        if p <= 0.0:
            continue
        unit = ev.target_gene if mode == "gene" else f"{ev.cre_id}|{ev.target_gene}"
        comp_prod[unit][ev.regulator][ev.cell_state] *= 1.0 - p

    activity: Dict[str, Dict[str, Dict[str, float]]] = {}
    for unit, reg_map in comp_prod.items():
        activity[unit] = {}
        for reg, st_map in reg_map.items():
            activity[unit][reg] = {st: 1.0 - cp for st, cp in st_map.items()}
    return activity


def _pearson_positive(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Clamped positive Pearson correlation in [0, 1]."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    dx = 0.0
    dy = 0.0
    for x, y in zip(xs, ys):
        ax = x - mx
        ay = y - my
        num += ax * ay
        dx += ax * ax
        dy += ay * ay
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    r = num / math.sqrt(dx * dy)
    return max(0.0, min(1.0, r))


def _gene_for_unit(unit: str) -> str:
    return unit.split("|", 1)[1] if "|" in unit else unit


def build_rex_similarity(
    evidence: Sequence[RegulatoryEvidence],
    specificity: RegulatorSpecificity,
    expr: ExpressionData,
    mode: str = "gene",
    eta_trans: float = 0.5,
    metacell_corr_weight: float = 0.25,
    min_similarity: float = 0.05,
    top_k_per_node: Optional[int] = None,
    mutual_knn: bool = False,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> SimilarityGraph:
    """Build the specificity-weighted REX similarity graph S_REX(i, j).

    Combines:
      1. `S_cis(i, j)`: max over shared regulators `r` of
             sqrt(u[i, r] * u[j, r]) * rho_expr(i, j | r) * IC(r)
      2. `S_trans(i, j)`: expression-only fallback using fuzzy union domain specificity
             rho_expr(i, j | p_i & p_j) * (-log pi(p_i | p_j) + epsilon_0)
    Combined as `S_REX(i, j) = max(S_cis(i, j), eta_trans * S_trans(i, j))`.
    """
    states = specificity.cell_states
    w = specificity.state_weights
    eps0 = specificity.epsilon_0

    # 1. Compose noisy-OR path activity a[unit, r, c]
    a_tensor = compose_noisy_or_activity(evidence, mode=mode)

    # Collect universe of terminal units
    unit_set: Set[str] = set(a_tensor.keys())
    if mode == "gene" and eta_trans > 0.0:
        unit_set.update(expr.genes)
    nodes = sorted(unit_set)

    # 2. Precompute normalized gene expression profiles p_i[c] in [0, 1]
    unit_state_act: Dict[str, Dict[str, float]] = {}
    for u in nodes:
        g = _gene_for_unit(u)
        unit_state_act[u] = expr.normalized_gene_activity(g)

    # 3. Compute unit-regulator affinity u[i, r] = max_c(p[r, c] * a[i, r, c])
    #    Using peak active-state support preserves lineage-level parents (e.g. a
    #    pan-neuronal TF binding a Purkinje-only enhancer still links into the
    #    pan-neuronal parent clique).
    unit_reg_aff: Dict[str, Dict[str, float]] = {}
    reg_to_units: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for u, reg_map in a_tensor.items():
        aff_map: Dict[str, float] = {}
        for r, st_map in reg_map.items():
            prof_r = specificity.activity_profile.get(r)
            if not prof_r:
                continue
            val = max((prof_r.get(c, 0.0) * a_val for c, a_val in st_map.items()), default=0.0)
            if val > 1e-6:
                aff_map[r] = val
                reg_to_units[r].append((u, val))
        unit_reg_aff[u] = aff_map

    # Helper: context-conditioned expression concordance rho_expr(i, j | r)
    has_metacells = bool(expr.metacell_expr)

    def _expr_in_domain(unit: str, prof: Mapping[str, float]) -> float:
        act = unit_state_act[unit]
        return max((prof.get(c, 0.0) * act.get(c, 0.0) for c in states), default=0.0)

    def _metacell_concordance(u: str, v: str, active_states: Sequence[str]) -> Optional[float]:
        if not has_metacells:
            return None
        gu, gv = _gene_for_unit(u), _gene_for_unit(v)
        corrs: List[float] = []
        for c in active_states:
            mc_map = expr.metacell_expr.get(c)
            if not mc_map:
                continue
            xs = mc_map.get(gu)
            ys = mc_map.get(gv)
            if xs and ys and len(xs) >= 3:
                corrs.append(_pearson_positive(xs, ys))
        if not corrs:
            return None
        return sum(corrs) / len(corrs)

    # 4. Evaluate S_cis over candidate pairs sharing at least one regulator
    s_cis: Dict[Tuple[str, str], float] = {}
    edge_driver: Dict[Tuple[str, str], str] = {}

    for r, unit_list in reg_to_units.items():
        if len(unit_list) < 2:
            continue
        ic_r = specificity.ic[r]
        prof_r = specificity.activity_profile[r]
        active_r_states = [c for c in states if prof_r.get(c, 0.0) > 0.0]

        # Precompute expression support within domain of r
        expr_dom = {u: _expr_in_domain(u, prof_r) for u, _ in unit_list}

        unit_list_sorted = sorted(unit_list, key=lambda kv: kv[0])
        m = len(unit_list_sorted)
        for i in range(m):
            u, au = unit_list_sorted[i]
            eu = expr_dom[u]
            if eu <= 1e-6:
                continue
            for j in range(i + 1, m):
                v, av = unit_list_sorted[j]
                ev = expr_dom[v]
                if ev <= 1e-6:
                    continue

                dom_conc = math.sqrt(eu * ev)
                if has_metacells and metacell_corr_weight > 0.0:
                    # Only compute within-state metacell correlation on states where both are active
                    shared_st = [
                        c
                        for c in active_r_states
                        if unit_state_act[u].get(c, 0.0) > 0.2 and unit_state_act[v].get(c, 0.0) > 0.2
                    ]
                    mc_c = _metacell_concordance(u, v, shared_st) if shared_st else None
                    if mc_c is not None:
                        rho = (1.0 - metacell_corr_weight) * dom_conc + metacell_corr_weight * mc_c
                    else:
                        rho = dom_conc
                else:
                    rho = dom_conc

                score = math.sqrt(au * av) * rho * ic_r
                pair = (u, v)
                if score > s_cis.get(pair, 0.0):
                    s_cis[pair] = score
                    edge_driver[pair] = r

    # 5. Evaluate S_trans (fuzzy-union specificity fallback) if enabled
    similarities: Dict[Tuple[str, str], float] = dict(s_cis)
    if eta_trans > 0.0:
        n_nodes = len(nodes)
        for i in range(n_nodes):
            u = nodes[i]
            pu = unit_state_act[u]
            for j in range(i + 1, n_nodes):
                v = nodes[j]
                pv = unit_state_act[v]
                inter_mass = sum(w[c] * min(pu[c], pv[c]) for c in states)
                if inter_mass <= 1e-6:
                    continue
                union_mass = sum(w[c] * max(pu[c], pv[c]) for c in states)
                union_mass = max(min(union_mass, 1.0), 1e-9)
                jaccard = inter_mass / union_mass
                if jaccard < 0.25:
                    continue
                ic_union = -math.log(union_mass) + eps0
                score_t = eta_trans * jaccard * ic_union
                pair = (u, v)
                if score_t > similarities.get(pair, 0.0):
                    similarities[pair] = score_t
                    edge_driver[pair] = "trans:coexpr"

    # 6. Threshold and optional top-k / mutual-kNN sparsification
    similarities = {p: s for p, s in similarities.items() if s >= min_similarity}
    edge_driver = {p: edge_driver[p] for p in similarities if p in edge_driver}

    if top_k_per_node is not None and top_k_per_node > 0:
        adj: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
        for (u, v), s in similarities.items():
            adj[u].append((s, v))
            adj[v].append((s, u))
        kept_neighbors: Dict[str, Set[str]] = {}
        for u, nbrs in adj.items():
            nbrs.sort(reverse=True)
            kept_neighbors[u] = {v for _, v in nbrs[:top_k_per_node]}

        filtered: Dict[Tuple[str, str], float] = {}
        for (u, v), s in similarities.items():
            in_u = v in kept_neighbors.get(u, ())
            in_v = u in kept_neighbors.get(v, ())
            if (in_u and in_v) if mutual_knn else (in_u or in_v):
                filtered[(u, v)] = s
        similarities = filtered
        edge_driver = {p: edge_driver[p] for p in similarities if p in edge_driver}

    # 7. Optional metacell bootstrap standard error per edge
    edge_se: Dict[Tuple[str, str], float] = {}
    if n_bootstrap > 1 and has_metacells and similarities:
        rng = random.Random(seed)
        boot_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for _ in range(n_bootstrap):
            for pair, base_s in similarities.items():
                u, v = pair
                gu, gv = _gene_for_unit(u), _gene_for_unit(v)
                drv = edge_driver.get(pair, "")
                prof = specificity.activity_profile.get(drv)
                rel_states = [
                    c for c in states if (prof.get(c, 0.0) > 0.0 if prof else unit_state_act[u][c] > 0.2)
                ]
                corrs: List[float] = []
                for c in rel_states:
                    mc_map = expr.metacell_expr.get(c, {})
                    xs = mc_map.get(gu)
                    ys = mc_map.get(gv)
                    if xs and ys and len(xs) >= 3:
                        n_mc = len(xs)
                        idxs = [rng.randrange(n_mc) for _ in range(n_mc)]
                        corrs.append(_pearson_positive([xs[k] for k in idxs], [ys[k] for k in idxs]))
                if corrs:
                    mean_c = sum(corrs) / len(corrs)
                    boot_vals[pair].append(base_s * ((1.0 - metacell_corr_weight) + metacell_corr_weight * mean_c))

        for pair, vals in boot_vals.items():
            if len(vals) >= 2:
                m_val = sum(vals) / len(vals)
                var = sum((x - m_val) ** 2 for x in vals) / (len(vals) - 1)
                edge_se[pair] = math.sqrt(var)

    max_sim = max(similarities.values()) if similarities else 0.0
    return SimilarityGraph(
        nodes=nodes,
        similarities=similarities,
        edge_se=edge_se,
        edge_driver=edge_driver,
        unit_regulator_affinity=unit_reg_aff,
        unit_state_activity=unit_state_act,
        max_similarity=max_sim,
    )
