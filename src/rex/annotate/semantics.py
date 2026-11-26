"""Parent-conditioned TF/motif attribution and directed GRN overlay for REX DAGs."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from ..clixo.dag import OntologyDAG
from ..io.sce2g import RegulatoryEvidence
from ..similarity.cis_trans import SimilarityGraph
from ..similarity.specificity import RegulatorSpecificity


def _term_regulator_means(
    members: Set[str] | frozenset[str],
    unit_reg_aff: Mapping[str, Mapping[str, float]],
) -> Dict[str, float]:
    """Mean regulatory affinity across member units of a term."""
    totals: Dict[str, float] = defaultdict(float)
    n = max(1, len(members))
    for u in members:
        for reg, val in unit_reg_aff.get(u, {}).items():
            totals[reg] += val
    return {reg: tot / n for reg, tot in totals.items()}


def _term_state_profile(
    members: Set[str] | frozenset[str],
    unit_state_act: Mapping[str, Mapping[str, float]],
    cell_states: Sequence[str],
) -> Dict[str, float]:
    n = max(1, len(members))
    prof = {c: 0.0 for c in cell_states}
    for u in members:
        act = unit_state_act.get(u, {})
        for c in cell_states:
            prof[c] += act.get(c, 0.0)
    return {c: v / n for c, v in prof.items()}


def annotate_dag(
    dag: OntologyDAG,
    sim_graph: SimilarityGraph,
    specificity: RegulatorSpecificity,
    evidence: Sequence[RegulatoryEvidence],
    top_k_regulators: int = 5,
    min_affinity: float = 0.05,
) -> OntologyDAG:
    """Attach mechanistic regulatory semantics to every term in `dag` in-place.

    For each term `v`:
      - `top_regulators`: regulators with highest mean affinity across `v`
      - `parent_enriched_regulators`: regulators selectively enriched in `v`
        compared to its parent terms `Pa(v)` (separates child-specific TF grammar
        from inherited lineage TF grammar)
      - `cell_state_profile`: mean normalized activity across cell states
      - `specificity_ic`: `-log(pi(v)) + epsilon_0` measuring cell-state narrowness
      - `top_cell_states`: cell states with highest mean activity in `v`
      - `directed_edges`: summarized `regulator -> CRE -> target_gene` edges inside `v`
    """
    states = specificity.cell_states
    w = specificity.state_weights
    eps0 = specificity.epsilon_0

    # Index directed cis evidence per target unit
    ev_by_unit: Dict[str, List[RegulatoryEvidence]] = defaultdict(list)
    for ev in evidence:
        ev_by_unit[ev.target_gene].append(ev)
        ev_by_unit[f"{ev.cre_id}|{ev.target_gene}"].append(ev)

    # Precompute regulator means per term
    reg_means: Dict[str, Dict[str, float]] = {
        tid: _term_regulator_means(term.members, sim_graph.unit_regulator_affinity)
        for tid, term in dag.terms.items()
    }

    for tid, term in dag.terms.items():
        means = reg_means[tid]

        # 1. Top overall regulators (ranked by mean affinity * IC)
        ranked_all = sorted(
            (
                {
                    "regulator": reg,
                    "mean_affinity": round(val, 4),
                    "ic": round(specificity.ic.get(reg, eps0), 4),
                    "score": round(val * specificity.ic.get(reg, eps0), 4),
                }
                for reg, val in means.items()
                if val >= min_affinity
            ),
            key=lambda d: (-d["score"], -d["mean_affinity"], d["regulator"]),
        )

        # 2. Parent-conditioned regulator enrichment (delta over union of parents)
        if term.parents:
            parent_bg: Dict[str, float] = defaultdict(float)
            for pid in term.parents:
                for reg, val in reg_means[pid].items():
                    if val > parent_bg[reg]:
                        parent_bg[reg] = val
            enriched = []
            for reg, val in means.items():
                if val < min_affinity:
                    continue
                bg = parent_bg.get(reg, 0.0)
                delta = val - bg
                ratio = (val + 0.02) / (bg + 0.02)
                if delta > 0.02:
                    enriched.append(
                        {
                            "regulator": reg,
                            "mean_affinity": round(val, 4),
                            "parent_affinity": round(bg, 4),
                            "delta": round(delta, 4),
                            "fold_enrichment": round(ratio, 3),
                            "ic": round(specificity.ic.get(reg, eps0), 4),
                        }
                    )
            enriched.sort(
                key=lambda d: (-(d["delta"] * d["ic"]), -d["fold_enrichment"], d["regulator"])
            )
        else:
            enriched = ranked_all[:top_k_regulators]

        # 3. Cell-state profile and term-level specificity IC
        prof = _term_state_profile(term.members, sim_graph.unit_state_activity, states)
        peak = max(prof.values()) if prof else 0.0
        rel_prof = {c: (prof[c] / peak if peak > 0.0 else 0.0) for c in states}
        pi_v = max(min(sum(w[c] * rel_prof[c] for c in states), 1.0), 1e-9)
        spec_ic = -math.log(pi_v) + eps0
        top_states = [
            c for c, val in sorted(rel_prof.items(), key=lambda kv: (-kv[1], kv[0])) if val >= 0.4
        ]

        # 4. Directed TF/motif -> CRE -> target gene subgraph summary
        top_reg_names = {r["regulator"] for r in (enriched[:top_k_regulators] or ranked_all[:top_k_regulators])}
        directed_edges: List[Dict[str, Any]] = []
        seen_edges: Set[Tuple[str, str, str]] = set()
        for u in sorted(term.members):
            for ev in ev_by_unit.get(u, ()):
                if top_reg_names and ev.regulator not in top_reg_names:
                    continue
                key = (ev.regulator, ev.cre_id, ev.target_gene)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                directed_edges.append(
                    {
                        "regulator": ev.regulator,
                        "sign": ev.sign,
                        "cre_id": ev.cre_id,
                        "target_gene": ev.target_gene,
                        "cell_state": ev.cell_state,
                        "path_prob": round(ev.path_prob, 4),
                    }
                )
        directed_edges.sort(key=lambda e: (-e["path_prob"], e["regulator"], e["target_gene"]))

        term.annotations.update(
            {
                "top_regulators": ranked_all[:top_k_regulators],
                "enriched_regulators": enriched[:top_k_regulators],
                "cell_state_profile": {c: round(v, 4) for c, v in rel_prof.items()},
                "top_cell_states": top_states,
                "specificity_ic": round(spec_ic, 4),
                "n_directed_edges": len(directed_edges),
                "directed_edges": directed_edges[:50],
            }
        )

    return dag
