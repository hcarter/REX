"""Unit tests verifying core CliXO exactness, noise tolerance (alpha), and missing-edge merging (beta)."""

from __future__ import annotations

import random
import unittest
from typing import Dict, FrozenSet, List, Tuple

from rex.clixo.core import ClixoConfig, run_clixo
from rex.clixo.dag import build_ontology_dag
from rex.eval.alignment import align_ontologies, exact_recovery_metrics


def _ultrametric_distances_from_terms(
    terms: List[Tuple[FrozenSet[str], float]],
    terminals: List[str],
) -> Dict[Tuple[str, str], float]:
    """Compute exact ultrametric pairwise distances w(a, b) = min_{u: a,b in u} d(u)."""
    dists: Dict[Tuple[str, str], float] = {}
    ordered = sorted(terminals)
    for i in range(len(ordered)):
        a = ordered[i]
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            containing = [d for members, d in terms if a in members and b in members]
            if containing:
                dists[(a, b)] = min(containing)
    return dists


class TestClixoCore(unittest.TestCase):
    def test_exact_pleiotropic_dag_reconstruction(self) -> None:
        """Exact recovery (precision=1.0, recall=1.0) on a pleiotropic DAG with >2 children."""
        terminals = list("ABCDEFGHIJ")
        true_terms = [
            (frozenset({"A", "B", "C"}), 1.0),
            (frozenset({"C", "D", "E"}), 1.0),  # Pleiotropic gene C in two leaves!
            (frozenset({"F", "G"}), 1.5),
            (frozenset({"A", "B", "C", "D", "E"}), 3.0),
            (frozenset({"F", "G", "H", "I"}), 3.0),
            (frozenset(terminals), 6.0),  # Root with 3 children ({A..E}, {F..I}, J)
        ]
        dists = _ultrametric_distances_from_terms(true_terms, terminals)
        ref_dag = build_ontology_dag(true_terms, terminals, max_similarity=6.0, add_root=True)

        res = run_clixo(
            nodes=terminals,
            distances=dists,
            config=ClixoConfig(alpha=0.0, beta=1.0, min_clique_size=2, add_root=True),
            max_similarity=6.0,
        )
        exact = exact_recovery_metrics(res.dag, ref_dag, exclude_root=False)
        self.assertEqual(exact.precision, 1.0)
        self.assertEqual(exact.recall, 1.0)
        self.assertGreaterEqual(res.dag.summary_stats()["multi_parent_terminals"], 1)

    def test_gaussian_noise_tolerance_with_alpha(self) -> None:
        """Alpha suppresses spurious intermediate cliques caused by Gaussian edge noise."""
        rng = random.Random(123)
        terminals = [f"G{i}" for i in range(9)]
        true_terms = [
            (frozenset({"G0", "G1", "G2"}), 1.0),
            (frozenset({"G3", "G4", "G5"}), 1.0),
            (frozenset({"G6", "G7", "G8"}), 1.0),
            (frozenset({"G0", "G1", "G2", "G3", "G4", "G5"}), 4.0),
            (frozenset(terminals), 7.0),
        ]
        clean_dists = _ultrametric_distances_from_terms(true_terms, terminals)
        noisy_dists = {
            pair: max(0.01, d + rng.gauss(0.0, 0.08)) for pair, d in clean_dists.items()
        }
        ref_dag = build_ontology_dag(true_terms, terminals, max_similarity=8.0, add_root=True)

        # Without alpha, Gaussian noise creates many spurious extra terms
        res_no_alpha = run_clixo(
            nodes=terminals,
            distances=noisy_dists,
            config=ClixoConfig(alpha=0.0, beta=1.0, min_clique_size=2),
            max_similarity=8.0,
        )
        exact_no_alpha = exact_recovery_metrics(res_no_alpha.dag, ref_dag)
        self.assertLess(exact_no_alpha.precision, 0.5)

        # With alpha between noise (~0.4) and min parent-child gap (3.0), exact recovery is restored
        res_alpha = run_clixo(
            nodes=terminals,
            distances=noisy_dists,
            config=ClixoConfig(alpha=0.8, beta=1.0, min_clique_size=2),
            max_similarity=8.0,
        )
        exact_alpha = exact_recovery_metrics(res_alpha.dag, ref_dag)
        self.assertEqual(exact_alpha.precision, 1.0)
        self.assertEqual(exact_alpha.recall, 1.0)

    def test_missing_edge_recovery_with_beta(self) -> None:
        """Beta=0.5 merges fractured cliques and imputes missing edges (Kramer et al. Fig. 3C-D)."""
        terminals = [f"G{i}" for i in range(6)]
        true_terms = [(frozenset(terminals), 1.0)]
        dists = _ultrametric_distances_from_terms(true_terms, terminals)

        # Remove two vertex-disjoint edges from the 6-clique
        del dists[("G0", "G1")]
        del dists[("G2", "G3")]

        # Without beta-merging (beta=1.0), the 6-clique shatters into 4 overlapping 4-cliques
        res_no_beta = run_clixo(
            nodes=terminals,
            distances=dists,
            config=ClixoConfig(alpha=0.0, beta=1.0, min_clique_size=2, add_root=False),
        )
        self.assertEqual(len(res_no_beta.dag.terms), 4)

        # With beta=0.5, missing edges are imputed and the full 6-clique is recovered cleanly
        res_beta = run_clixo(
            nodes=terminals,
            distances=dists,
            config=ClixoConfig(alpha=0.0, beta=0.5, min_clique_size=2, add_root=False),
        )
        self.assertGreaterEqual(res_beta.n_imputed_edges, 2)
        self.assertIn(frozenset(terminals), res_beta.dag.term_sets())

    def test_regulator_guard_blocks_divergent_beta_merge(self) -> None:
        """Regulator-guarded beta-merging prevents merging two sister cell-type modules."""
        # Two 4-cliques sharing 3 genes (would normally merge at beta=0.5)
        terminals = ["A", "B", "C", "D", "E"]
        dists = {}
        for clique in [
            ["A", "B", "C", "D"],
            ["A", "B", "C", "E"],
        ]:
            for i in range(len(clique)):
                for j in range(i + 1, len(clique)):
                    p = tuple(sorted((clique[i], clique[j])))
                    dists[p] = 1.0

        # Divergent cell-state profiles for D (State1) vs E (State2)
        states = ["State1", "State2"]
        unit_act = {
            "A": {"State1": 0.5, "State2": 0.5},
            "B": {"State1": 0.5, "State2": 0.5},
            "C": {"State1": 0.5, "State2": 0.5},
            "D": {"State1": 1.0, "State2": 0.0},
            "E": {"State1": 0.0, "State2": 1.0},
        }

        # Unguarded beta=0.5 merges them into one 5-clique
        res_unguarded = run_clixo(
            nodes=terminals,
            distances=dists,
            config=ClixoConfig(alpha=0.0, beta=0.5, min_clique_size=2, add_root=False),
        )
        self.assertEqual(res_unguarded.dag.term_sets(), [frozenset(terminals)])

        # Guarded with strict JSD threshold blocks the merge
        res_guarded = run_clixo(
            nodes=terminals,
            distances=dists,
            config=ClixoConfig(
                alpha=0.0,
                beta=0.5,
                min_clique_size=2,
                regulator_guard_jsd=0.5,
                add_root=False,
            ),
            unit_state_activity=unit_act,
            cell_states=states,
        )
        self.assertEqual(len(res_guarded.dag.terms), 2)
        self.assertIn(frozenset({"A", "B", "C", "D"}), res_guarded.dag.term_sets())
        self.assertIn(frozenset({"A", "B", "C", "E"}), res_guarded.dag.term_sets())


if __name__ == "__main__":
    unittest.main()
