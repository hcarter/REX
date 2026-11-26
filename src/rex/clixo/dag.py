"""OntologyDAG representation, transitive reduction, and export helpers."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


@dataclass
class TermNode:
    """A single inferred ontology term (non-terminal node in the DAG)."""

    term_id: str
    members: FrozenSet[str]
    distance: float
    similarity: float
    parents: Set[str] = field(default_factory=set)
    children: Set[str] = field(default_factory=set)
    direct_terminals: Set[str] = field(default_factory=set)
    annotations: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.members)


@dataclass
class OntologyDAG:
    """Rooted weighted Directed Acyclic Graph inferred by REX-CliXO."""

    terminals: List[str]
    terms: Dict[str, TermNode]
    root_id: Optional[str] = None

    def term_sets(self) -> List[FrozenSet[str]]:
        return [t.members for t in self.terms.values()]

    def terminal_parents(self) -> Dict[str, Set[str]]:
        """Direct parent terms for each terminal node (gene/unit)."""
        parents: Dict[str, Set[str]] = {g: set() for g in self.terminals}
        for tid, term in self.terms.items():
            for g in term.direct_terminals:
                parents.setdefault(g, set()).add(tid)
        return parents

    def ancestors(self, term_id: str) -> Set[str]:
        seen: Set[str] = set()
        stack = list(self.terms[term_id].parents)
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self.terms[p].parents)
        return seen

    def descendants(self, term_id: str) -> Set[str]:
        seen: Set[str] = set()
        stack = list(self.terms[term_id].children)
        while stack:
            ch = stack.pop()
            if ch not in seen:
                seen.add(ch)
                stack.extend(self.terms[ch].children)
        return seen

    def summary_stats(self) -> Dict[str, Any]:
        """Compute basic DAG topology stats (mirrors Kramer et al. Fig. 6)."""
        tp = self.terminal_parents()
        multi_parent_terms = sum(1 for t in self.terms.values() if len(t.parents) > 1)
        multi_parent_genes = sum(1 for ps in tp.values() if len(ps) > 1)
        max_children = max((len(t.children) for t in self.terms.values()), default=0)
        return {
            "n_terminals": len(self.terminals),
            "n_terms": len(self.terms),
            "root_id": self.root_id,
            "multi_parent_terms": multi_parent_terms,
            "multi_parent_terminals": multi_parent_genes,
            "max_children": max_children,
            "is_dag_not_tree": multi_parent_terms > 0 or multi_parent_genes > 0,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "terminals": list(self.terminals),
            "stats": self.summary_stats(),
            "terms": {
                tid: {
                    "term_id": t.term_id,
                    "size": t.size,
                    "distance": t.distance,
                    "similarity": t.similarity,
                    "members": sorted(t.members),
                    "parents": sorted(t.parents),
                    "children": sorted(t.children),
                    "direct_terminals": sorted(t.direct_terminals),
                    "annotations": t.annotations,
                }
                for tid, t in sorted(self.terms.items())
            },
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def to_graphml(self, path: str | Path) -> None:
        """Export the DAG to GraphML (Cytoscape-compatible, pure stdlib XML)."""
        ns = "http://graphml.graphdrawing.org/xmlns"
        ET.register_namespace("", ns)
        root = ET.Element(f"{{{ns}}}graphml")

        for key_id, attr_name, attr_type, target in [
            ("d_kind", "kind", "string", "node"),
            ("d_size", "size", "int", "node"),
            ("d_sim", "similarity", "double", "node"),
            ("d_reg", "top_regulators", "string", "node"),
            ("d_spec", "specificity", "double", "node"),
        ]:
            ET.SubElement(
                root,
                f"{{{ns}}}key",
                {"id": key_id, "for": target, "attr.name": attr_name, "attr.type": attr_type},
            )

        graph = ET.SubElement(root, f"{{{ns}}}graph", {"id": "REX", "edgedefault": "directed"})

        for tid, t in sorted(self.terms.items()):
            node_el = ET.SubElement(graph, f"{{{ns}}}node", {"id": tid})
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_kind"}).text = "term"
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_size"}).text = str(t.size)
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_sim"}).text = f"{t.similarity:.6f}"
            top_regs = t.annotations.get("enriched_regulators") or t.annotations.get("top_regulators") or []
            if top_regs and isinstance(top_regs[0], dict):
                reg_str = ",".join(str(r.get("regulator", "")) for r in top_regs[:5])
            else:
                reg_str = ",".join(str(r) for r in top_regs[:5])
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_reg"}).text = reg_str
            spec = t.annotations.get("specificity_ic", t.similarity)
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_spec"}).text = f"{float(spec):.6f}"

        for g in self.terminals:
            node_el = ET.SubElement(graph, f"{{{ns}}}node", {"id": f"gene:{g}"})
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_kind"}).text = "terminal"
            ET.SubElement(node_el, f"{{{ns}}}data", {"key": "d_size"}).text = "1"

        edge_idx = 0
        for tid, t in sorted(self.terms.items()):
            for ch in sorted(t.children):
                ET.SubElement(
                    graph, f"{{{ns}}}edge", {"id": f"e{edge_idx}", "source": tid, "target": ch}
                )
                edge_idx += 1
            for g in sorted(t.direct_terminals):
                ET.SubElement(
                    graph,
                    f"{{{ns}}}edge",
                    {"id": f"e{edge_idx}", "source": tid, "target": f"gene:{g}"},
                )
                edge_idx += 1

        tree = ET.ElementTree(root)
        tree.write(str(path), encoding="utf-8", xml_declaration=True)


def build_ontology_dag(
    emitted_cliques: Sequence[Tuple[FrozenSet[str], float]],
    terminals: Sequence[str],
    max_similarity: float = 0.0,
    add_root: bool = True,
) -> OntologyDAG:
    """Build a transitively reduced OntologyDAG from emitted (clique, distance) pairs."""
    # Deduplicate identical cliques, keeping earliest (smallest) distance
    dedup: Dict[FrozenSet[str], float] = {}
    for members, dist in emitted_cliques:
        if len(members) < 2:
            continue
        prev = dedup.get(members)
        if prev is None or dist < prev:
            dedup[members] = dist

    all_terms = set(terminals)
    if add_root and len(all_terms) >= 2:
        root_set = frozenset(all_terms)
        if root_set not in dedup:
            max_d = max(dedup.values(), default=0.0)
            dedup[root_set] = max(max_d, max_similarity)

    # Sort smallest to largest (tie-break by distance then lexicographic)
    ordered = sorted(dedup.items(), key=lambda kv: (len(kv[0]), kv[1], sorted(kv[0])))

    terms: Dict[str, TermNode] = {}
    set_to_id: Dict[FrozenSet[str], str] = {}
    for idx, (members, dist) in enumerate(ordered):
        tid = f"REX:{idx:05d}"
        sim = max(0.0, max_similarity - dist) if max_similarity > 0.0 else 0.0
        terms[tid] = TermNode(term_id=tid, members=members, distance=dist, similarity=sim)
        set_to_id[members] = tid

    # Build containment relations and apply transitive reduction:
    # A is a direct parent of B iff B ⊂ A and there is no C with B ⊂ C ⊂ A.
    ordered_ids = [set_to_id[m] for m, _ in ordered]
    n = len(ordered_ids)

    # All strict supersets
    strict_parents: Dict[str, List[str]] = {tid: [] for tid in ordered_ids}
    for i in range(n):
        ti = ordered_ids[i]
        mi = terms[ti].members
        for j in range(i + 1, n):
            tj = ordered_ids[j]
            mj = terms[tj].members
            if len(mi) < len(mj) and mi.issubset(mj):
                strict_parents[ti].append(tj)

    for ti in ordered_ids:
        cand_parents = strict_parents[ti]
        # Candidate p is minimal (direct) iff no other candidate q is a strict subset of p
        for p in cand_parents:
            mp = terms[p].members
            is_direct = True
            for q in cand_parents:
                if q != p and len(terms[q].members) < len(mp) and terms[q].members.issubset(mp):
                    is_direct = False
                    break
            if is_direct:
                terms[ti].parents.add(p)
                terms[p].children.add(ti)

    # Direct terminal attachments: gene g attaches directly to term t iff g in t
    # and g is not already contained in any child term of t.
    for tid, t in terms.items():
        covered_by_children: Set[str] = set()
        for ch in t.children:
            covered_by_children.update(terms[ch].members)
        t.direct_terminals = set(t.members) - covered_by_children

    root_id = None
    if ordered_ids:
        roots = [tid for tid in ordered_ids if not terms[tid].parents]
        if len(roots) == 1:
            root_id = roots[0]
        elif roots:
            root_id = max(roots, key=lambda tid: terms[tid].size)

    return OntologyDAG(terminals=sorted(all_terms), terms=terms, root_id=root_id)
