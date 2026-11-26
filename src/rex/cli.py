"""Command-line interface for REX (Regulatory EXtractor)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .clixo.core import ClixoConfig
from .eval.alignment import align_ontologies, exact_recovery_metrics
from .eval.synthetic import generate_synthetic_grn_dataset
from .pipeline import RexConfig, run_rex, run_rex_from_manifest


def _print_dag_summary(dag) -> None:
    stats = dag.summary_stats()
    print(
        f"Inferred DAG: {stats['n_terms']} terms, {stats['n_terminals']} terminals, "
        f"multi-parent terms={stats['multi_parent_terms']}, "
        f"multi-parent genes={stats['multi_parent_terminals']}"
    )
    print("-" * 88)
    # Display ordered from highest similarity (most specialized) to lowest (most general)
    ordered = sorted(dag.terms.values(), key=lambda t: (-t.similarity, t.size, t.term_id))
    for t in ordered:
        ann = t.annotations
        enr = ann.get("enriched_regulators") or ann.get("top_regulators") or []
        reg_str = ", ".join(r["regulator"] for r in enr[:3]) if enr else "-"
        states_str = ",".join(ann.get("top_cell_states", []))
        spec_ic = ann.get("specificity_ic", 0.0)
        parents_str = ",".join(sorted(t.parents)) if t.parents else "ROOT"
        print(
            f"{t.term_id:<10} size={t.size:<3} sim={t.similarity:<5.2f} "
            f"IC={spec_ic:<4.2f} parents=[{parents_str:<20}] "
            f"states=[{states_str:<26}] regs=[{reg_str}]"
        )


def _cmd_demo(args: argparse.Namespace) -> int:
    bench = generate_synthetic_grn_dataset(
        n_per_module=args.module_size,
        missing_link_rate=args.missing_rate,
        seed=args.seed,
    )
    cfg = RexConfig(
        normalize_hits=False,
        disambiguate_paralogs=True,
        keep_motif_archetypes=False,
        clixo=ClixoConfig(
            alpha=args.alpha,
            beta=args.beta,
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
    _print_dag_summary(res.dag)

    exact = exact_recovery_metrics(res.dag, bench.ground_truth_dag, exclude_root=True)
    strict = align_ontologies(res.dag, bench.ground_truth_dag, strict=True, exclude_root=True)
    print("-" * 88)
    print(
        f"Ground-truth evaluation (excluding root):\n"
        f"  Exact  -> precision={exact.precision:.3f}, recall={exact.recall:.3f}, F1={exact.f1:.3f}\n"
        f"  Strict -> precision={strict.precision:.3f}, recall={strict.recall:.3f}, F1={strict.f1:.3f}"
    )

    if args.out_json:
        res.dag.to_json(args.out_json)
        print(f"Wrote JSON DAG to {args.out_json}")
    if args.out_graphml:
        res.dag.to_graphml(args.out_graphml)
        print(f"Wrote GraphML DAG to {args.out_graphml}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = RexConfig(
        mode=args.mode,
        extract_pairs=args.extract_pairs,
        keep_motif_archetypes=args.keep_archetypes,
        eta_trans=args.eta_trans,
        top_k_per_node=args.top_k,
        clixo=ClixoConfig(
            alpha=args.alpha,
            beta=args.beta,
            min_clique_size=args.min_size,
            kappa_local_alpha=args.kappa,
            regulator_guard_jsd=args.guard_jsd,
        ),
    )
    res = run_rex_from_manifest(
        manifest_path=args.manifest,
        expression_path=args.expression,
        motif_to_tf_path=args.motif_to_tf,
        metacell_path=args.metacells,
        config=cfg,
    )
    _print_dag_summary(res.dag)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.dag.to_json(out_dir / "rex_dag.json")
    res.dag.to_graphml(out_dir / "rex_dag.graphml")
    print(f"Saved outputs to {out_dir}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="rex", description="REX (Regulatory EXtractor)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the synthetic multi-cell-type GRN benchmark")
    p_demo.add_argument("--module-size", type=int, default=5)
    p_demo.add_argument("--missing-rate", type=float, default=0.0)
    p_demo.add_argument("--alpha", type=float, default=0.20)
    p_demo.add_argument("--beta", type=float, default=0.5)
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.add_argument("--out-json", type=str, default=None)
    p_demo.add_argument("--out-graphml", type=str, default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run REX on FiNeMo + scE2G + scRNA-seq files")
    p_run.add_argument("--manifest", required=True, help="TSV manifest of cell states, FiNeMo, and scE2G paths")
    p_run.add_argument("--expression", required=True, help="Cell-state expression TSV or .h5ad")
    p_run.add_argument("--motif-to-tf", default=None, help="Optional motif_to_tf.tsv for paralog disambiguation")
    p_run.add_argument("--metacells", default=None, help="Optional metacell expression TSV")
    p_run.add_argument("--out-dir", required=True, help="Output directory for DAG JSON and GraphML")
    p_run.add_argument("--mode", choices=["gene", "cre_gene"], default="gene")
    p_run.add_argument("--alpha", type=float, default=0.15)
    p_run.add_argument("--beta", type=float, default=0.5)
    p_run.add_argument("--min-size", type=int, default=3)
    p_run.add_argument("--kappa", type=float, default=2.0)
    p_run.add_argument("--guard-jsd", type=float, default=0.65)
    p_run.add_argument("--eta-trans", type=float, default=0.0)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--extract-pairs", action="store_true")
    p_run.add_argument("--keep-archetypes", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)
