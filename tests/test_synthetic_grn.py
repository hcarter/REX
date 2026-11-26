"""End-to-end tests for REX on synthetic multi-cell-type FiNeMo + scE2G + scRNA-seq data."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from rex.clixo.core import ClixoConfig
from rex.eval.alignment import align_ontologies, exact_recovery_metrics
from rex.eval.synthetic import generate_synthetic_grn_dataset
from rex.pipeline import RexConfig, run_rex, run_rex_from_manifest


class TestSyntheticGRN(unittest.TestCase):
    def test_end_to_end_hierarchy_specificity_and_pleiotropy(self) -> None:
        """REX recovers specialized leaves, pan-lineage parents, housekeeping upper tier, and pleiotropy."""
        bench = generate_synthetic_grn_dataset(
            n_per_module=5,
            missing_link_rate=0.0,
            noise_sd=0.02,
            seed=7,
        )
        cfg = RexConfig(
            normalize_hits=False,
            disambiguate_paralogs=True,
            keep_motif_archetypes=False,
            eta_trans=0.0,
            clixo=ClixoConfig(
                alpha=0.20,
                beta=0.5,
                min_clique_size=3,
                regulator_guard_jsd=0.65,
                add_root=True,
            ),
        )
        res = run_rex(
            hits=bench.hits,
            links=bench.links,
            expr=bench.expression,
            motif_tf_map=bench.motif_tf_map,
            config=cfg,
        )

        # 1. Exact and strict alignment against ground truth (excluding root)
        exact = exact_recovery_metrics(res.dag, bench.ground_truth_dag, exclude_root=True)
        strict = align_ontologies(res.dag, bench.ground_truth_dag, strict=True, exclude_root=True)
        self.assertEqual(exact.precision, 1.0, f"Unexpected exact precision: {exact}")
        self.assertEqual(exact.recall, 1.0, f"Unexpected exact recall: {exact}")
        self.assertEqual(strict.f1, 1.0)

        # Map ground-truth names to inferred TermNodes
        by_members = {t.members: t for t in res.dag.terms.values()}
        purk = by_members[bench.ground_truth_terms["Purkinje_program"]]
        gran = by_members[bench.ground_truth_terms["Granule_program"]]
        neur = by_members[bench.ground_truth_terms["Neural_lineage"]]
        tcell = by_members[bench.ground_truth_terms["TCell_program"]]
        bcell = by_members[bench.ground_truth_terms["BCell_program"]]
        imm = by_members[bench.ground_truth_terms["Immune_lineage"]]
        hk = by_members[bench.ground_truth_terms["Housekeeping_program"]]

        # 2. Verify containment hierarchy (specialized children -> pan-lineage parents)
        self.assertIn(neur.term_id, purk.parents)
        self.assertIn(neur.term_id, gran.parents)
        self.assertIn(imm.term_id, tcell.parents)
        self.assertIn(imm.term_id, bcell.parents)

        # 3. Verify specificity ordering: specialized > pan-lineage > ubiquitous housekeeping
        self.assertGreater(purk.similarity, neur.similarity)
        self.assertGreater(gran.similarity, neur.similarity)
        self.assertGreater(tcell.similarity, imm.similarity)
        self.assertGreater(bcell.similarity, imm.similarity)
        self.assertGreater(neur.similarity, hk.similarity)
        self.assertGreater(imm.similarity, hk.similarity)

        # Also check term-level specificity IC annotation
        self.assertGreater(purk.annotations["specificity_ic"], neur.annotations["specificity_ic"])
        self.assertGreater(neur.annotations["specificity_ic"], hk.annotations["specificity_ic"])

        # 4. Verify pleiotropic genes acquire multiple direct parents (Purkinje + TCell)
        tp = res.dag.terminal_parents()
        for pg in bench.pleiotropic_genes:
            self.assertEqual(tp[pg], {purk.term_id, tcell.term_id})

        # 5. Verify paralog TF disambiguation & parent-conditioned regulator attribution
        self.assertEqual(purk.annotations["enriched_regulators"][0]["regulator"], "LHX1_motif::LHX1(+)")
        self.assertEqual(gran.annotations["enriched_regulators"][0]["regulator"], "PAX6_motif::PAX6(+)")
        self.assertEqual(tcell.annotations["enriched_regulators"][0]["regulator"], "TCF7_motif::TCF7(+)")
        self.assertEqual(bcell.annotations["enriched_regulators"][0]["regulator"], "PAX5_motif::PAX5(+)")
        self.assertEqual(neur.annotations["top_regulators"][0]["regulator"], "bHLH_motif::NEUROD1(+)")
        self.assertEqual(imm.annotations["top_regulators"][0]["regulator"], "bHLH_motif::TCF3(+)")
        self.assertEqual(hk.annotations["top_regulators"][0]["regulator"], "SP1_motif::SP1(+)")

    def test_manifest_tsv_roundtrip_and_exports(self) -> None:
        """Full file-based pipeline (FiNeMo TSV + scE2G TSV + expression TSV + JSON/GraphML export)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bench = generate_synthetic_grn_dataset(
                n_per_module=4,
                missing_link_rate=0.0,
                noise_sd=0.02,
                seed=11,
                write_dir=tmp,
            )
            cfg = RexConfig(
                normalize_hits=True,
                normalize_method="quantile_scale",
                disambiguate_paralogs=True,
                keep_motif_archetypes=False,
                clixo=ClixoConfig(
                    alpha=0.20,
                    beta=0.5,
                    min_clique_size=3,
                    regulator_guard_jsd=0.65,
                ),
            )
            res = run_rex_from_manifest(
                manifest_path=tmp / "cell_states.tsv",
                expression_path=tmp / "expression.tsv",
                motif_to_tf_path=tmp / "motif_to_tf.tsv",
                config=cfg,
            )
            strict = align_ontologies(
                res.dag, bench.ground_truth_dag, strict=True, min_score=0.8, exclude_root=True
            )
            self.assertGreaterEqual(strict.recall, 0.85)

            json_out = tmp / "dag.json"
            gml_out = tmp / "dag.graphml"
            res.dag.to_json(json_out)
            res.dag.to_graphml(gml_out)

            parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["stats"]["n_terms"], len(res.dag.terms))
            tree = ET.parse(str(gml_out))
            self.assertIsNotNone(tree.getroot())

    def test_robustness_under_missing_sce2g_links(self) -> None:
        """REX maintains strong recovery when random scE2G links drop out."""
        bench = generate_synthetic_grn_dataset(
            n_per_module=6,
            missing_link_rate=0.10,
            noise_sd=0.02,
            seed=19,
        )
        cfg = RexConfig(
            normalize_hits=False,
            disambiguate_paralogs=True,
            keep_motif_archetypes=False,
            clixo=ClixoConfig(
                alpha=0.20,
                beta=0.5,
                min_clique_size=3,
                regulator_guard_jsd=0.65,
            ),
        )
        res = run_rex(
            hits=bench.hits,
            links=bench.links,
            expr=bench.expression,
            motif_tf_map=bench.motif_tf_map,
            config=cfg,
        )
        strict = align_ontologies(
            res.dag, bench.ground_truth_dag, strict=True, min_score=0.6, exclude_root=True
        )
        self.assertGreaterEqual(strict.recall, 0.85)
        self.assertGreaterEqual(strict.precision, 0.70)


if __name__ == "__main__":
    unittest.main()
