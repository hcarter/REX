# REX — Regulatory EXtractor

**REX** adapts the **CliXO (Clique Extracted Ontology)** algorithm (Kramer et al., *Bioinformatics* 2014) to infer **hierarchical, pleiotropic gene regulatory ontologies (DAGs)** across cell states from single-cell multi-omics:

- **ChromBPNet + FiNeMo** (paired with a unified MotifCompendium) for base-resolution, signed cis-regulatory motif hit calling across cell states.
- **scE2G** (+ active TSS promoters) for CRISPR-calibrated, cell-state-specific enhancer-to-gene linking.
- **scRNA-seq** (balanced cell states / metacells) for TF paralog disambiguation and context-conditioned co-expression.

By weighting shared regulatory mechanisms by their **cell-state Information Content (IC)**—and evaluating transcriptional concordance *conditioned on active cell-state contexts*—REX orders regulatory modules from **specialized, differentiated cell-type programs (leaves / child terms)** up to **pan-lineage and general/housekeeping programs (parent / upper terms)** while natively representing pleiotropy (multiple parents per gene or module).

---

## Architecture Overview

1. **Multi-Omic Ingestion (`rex.io`)**
   - `finemo.py`: Parses FiNeMo hit tables (`hits_unique.tsv[.gz]`), normalizes hit scores per cell state, preserves sign (`+`/`-`), and extracts spacing-constrained cooperative motif pairs $\mathcal{F}^{(2)}$.
   - `sce2g.py`: Parses scE2G predictions (`enhancer_predictions.tsv[.gz]`), intersects FiNeMo hits with linked CREs via sweep-line interval matching, and incorporates TSS promoter hits.
   - `scrna.py`: Reads cell-state/metacell expression from TSV/CSV (zero-dependency) or `.h5ad` (optional `anndata`), plus `motif_to_tf.tsv` for **TF paralog disambiguation**.
2. **Specificity-Weighted Regulatory Similarity (`rex.similarity`)**
   - Computes lineage-balanced cell-state weights $w_c$, regulator activity $p_{r,c}$, and specificity $\text{IC}(r) = -\log \pi(r) + \epsilon_0$.
   - Composes `FiNeMo × scE2G` regulatory paths via noisy-OR:
     $$a_{g, r, c} = 1 - \prod_{e \in \mathcal{E}(g, c)} \bigl(1 - L_{\text{scE2G}}(e, g, c)\,\tilde{h}^{\text{FiNeMo}}_{e, r, c}\bigr)$$
   - Computes $S_{\text{REX}}(i, j) = \max\bigl(S_{\text{cis}}(i, j),\; \eta\, S_{\text{trans}}(i, j)\bigr)$, using fuzzy-union domain specificity for $S_{\text{trans}}$ so ubiquitous housekeeping modules map to general upper tiers rather than specialized leaves.
3. **REX-CliXO DAG Extractor (`rex.clixo`)**
   - Progressive thresholding with dynamic maximal clique maintenance and informative clique filtering.
   - Local heteroscedastic noise gap $\alpha(C) = \kappa\,\hat{\sigma}_C$ (generalizing Kramer et al.'s global $\alpha$).
   - Inverted-index accelerated, **regulator-guarded** $\beta$-merging to recover missing edges while avoiding sister-cell-type over-merging.
   - Transitive reduction to a weighted DAG with JSON, TSV, and GraphML export.
4. **Mechanistic Annotation & Evaluation (`rex.annotate`, `rex.eval`)**
   - Parent-conditioned TF/motif enrichment (separating child-specific TFs from inherited parent lineage TFs) and directed `TF → motif/CRE → target gene` overlays.
   - Synthetic multi-cell-type GRN benchmark generator and Kramer/Dutkowski permissive & strict ontology alignment.

---

## Quickstart (Zero-Install Stdlib Prototype)

The `v0.1` prototype runs on standard Python 3.9+ with **no required third-party dependencies** (`numpy`, `scipy`, `pandas`, `anndata`, and `networkx` are optional):

```bash
# Run unit tests (exact CliXO verification + end-to-end synthetic GRN benchmark)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run the interactive synthetic multi-cell-type GRN demo
PYTHONPATH=src python3 -m rex demo
```

See [docs/formulation.md](docs/formulation.md) for the complete mathematical specification and input file schemas.
