# REX Mathematical Formulation & Input Specification

## 1. Problem Statement
Given paired or matched **scRNA-seq** and **scATAC-seq** across $K$ resolved cell states $\mathcal{C} = \{1, \dots, K\}$, REX infers a rooted, weighted directed acyclic graph (DAG) $G = [T, N, E, w, r]$ where:
- Terminal nodes $T$ are genes $\mathcal{G}$ (gene-level mode) or linked enhancer–gene regulatory units $(e, g)$ (CRE-unit mode).
- Non-terminal terms $N$ represent coherent regulatory programs ordered so that **higher similarity thresholds correspond to specialized, differentiated cell-state programs (leaves/children)** and **lower similarity thresholds correspond to broader pan-lineage and general/housekeeping programs (ancestors/parents)**.
- Pleiotropic genes and sub-programs may belong to **multiple parents**.

---

## 2. Regulator Vocabulary & Paralog Disambiguation
From **ChromBPNet** contribution tracks scored with **FiNeMo** against a unified MotifCompendium $\mathcal{F}$:
- Each motif $f \in \mathcal{F}$ is signed ($\sigma \in \{+, -\}$) to separate activating vs. repressive contributions.
- Co-occurring motif hits within a spacing window $\Delta_{\max}$ inside the same CRE define cooperative motif pairs $\mathcal{F}^{(2)}$.
- When a motif archetype $f$ is shared by multiple paralogous TFs $\mathcal{P}(f)$, scRNA-seq TF expression $x_{t, c}$ disambiguates TF-resolved regulators $(f, t, \sigma)$:
  $$h_{e, (f, t, \sigma), c} = h^{\text{FiNeMo}}_{e, (f, \sigma), c} \cdot \tilde{x}_{t, c}$$
  where $\tilde{x}_{t, c} \in [0, 1]$ is the normalized expression of TF $t$ in cell state $c$. Retaining both the motif archetype and TF-resolved regulators allows paralog-specific lineages to separate at specialized child levels while optionally reuniting at the motif-family level.

---

## 3. Composing FiNeMo and scE2G (`motif → CRE → gene`)
Let $L_{\text{scE2G}}(e, g, c) \in [0, 1]$ be the scE2G enhancer-to-gene probability for CRE $e$ and gene $g$ in cell state $c$, augmented with active TSS promoters ($L(e_{\text{prom}}, g, c) = p_{\text{acc}}(e_{\text{prom}}, c)$).

The cell-state-resolved regulatory affinity between gene $g$ and regulator $r \in \tilde{\mathcal{F}}$ is composed via **noisy-OR**:
$$a_{g, r, c} = 1 - \prod_{e \in \mathcal{E}(g, c)} \Bigl(1 - L_{\text{scE2G}}(e, g, c) \cdot \tilde{h}^{\text{FiNeMo}}_{e, r, c}\Bigr)$$
where $\tilde{h}^{\text{FiNeMo}}_{e, r, c} \in [0, 1]$ is the per-state normalized FiNeMo hit score.

---

## 4. Specificity (Information Content) & Context-Conditioned Similarity
With lineage-balanced cell-state weights $w_c > 0$ ($\sum_{c=1}^K w_c = 1$) and regulator activity $p_{r, c} \in [0, 1]$:
$$\pi(r) = \sum_{c=1}^K w_c \, p_{r, c}, \qquad \text{IC}(r) = -\log \pi(r) + \epsilon_0$$

For each unit $i$ and regulator $r$, aggregate support across active states of $r$:
$$u_{i, r} = \frac{\sum_{c=1}^K w_c \, p_{r, c} \, a_{i, r, c}}{\sum_{c=1}^K w_c \, p_{r, c}}$$

Let $\rho_{\text{expr}}(i, j \mid r) \in [0, 1]$ be transcriptional concordance between $i$ and $j$ conditioned on cell states weighted by $p_{r, c}$ (combining within-state metacell co-expression and active-domain concordance). Then:
$$S_{\text{cis}}(i, j) = \max_{r \in \tilde{\mathcal{F}}} \Bigl[ \sqrt{u_{i, r} \, u_{j, r}} \cdot \rho_{\text{expr}}(i, j \mid r) \cdot \text{IC}(r) \Bigr]$$

For expression-only co-regulation without mapped CREs, using fuzzy union $(p_i \vee p_j)_c = \max(p_{i, c}, p_{j, c})$ and intersection $(p_i \wedge p_j)_c = \min(p_{i, c}, p_{j, c})$:
$$S_{\text{trans}}(i, j) = \rho_{\text{expr}}(i, j \mid p_i \wedge p_j) \cdot \Bigl(-\log \pi(p_i \vee p_j) + \epsilon_0\Bigr)$$

Combined similarity and distance:
$$S_{\text{REX}}(i, j) = \max\Bigl(S_{\text{cis}}(i, j),\; \eta \, S_{\text{trans}}(i, j)\Bigr), \qquad M(i, j) = S_{\max} - S_{\text{REX}}(i, j)$$

---

## 5. REX-CliXO Extensions
1. **Dynamic maximal cliques & informative filtering:** Exact Kramer et al. (2014) progressive thresholding, emitting only cliques that are *necessary* and explain at least one previously unexplained gene pair.
2. **Local heteroscedastic noise gap $\alpha(C)$:** A clique $C$ is held until $\max_{a, b \in C} M(a, b) < t - \alpha(C)$, where $\alpha(C) = \max(\alpha_{\text{global}}, \kappa \, \hat{\sigma}_C)$ uses edge standard errors $\hat{\sigma}_C$ estimated by metacell bootstrapping.
3. **Indexed, regulator-guarded $\beta$-merging:** Candidate overlapping cliques are retrieved via a vertex-to-clique inverted index and merged when every $a \in C_i \cup C_j$ satisfies $|N(a) \cap (C_i \cup C_j)| / (|C_i \cup C_j| - 1) \ge \beta$ **unless** their dominant driving regulators exhibit mutually exclusive cell-state specificity above `regulator_guard_jsd`.
4. **Parent-conditioned semantic annotation:** Each term $v \in N$ is annotated with regulators enriched relative to its parents $\text{Pa}(v)$, its cell-state specificity profile, and directed `TF → motif/CRE → gene` edges.

---

## 6. Input File Schemas

- **FiNeMo hits (`hits_unique.tsv[.gz]`):** `chr`, `start`, `end`, `motif_name`, `strand`, `hit_coefficient`, `hit_importance`, `peak_id` (optional: `sign`).
- **scE2G predictions (`enhancer_predictions.tsv[.gz]`):** `chr`, `start`, `end`, `TargetGene`, `E2G.Score`, `class` (e.g. `intergenic`, `genic`, `promoter`).
- **Motif-to-TF mapping (`motif_to_tf.tsv`):** `motif_name`, `tf_symbol`, `sign` (`+` or `-`).
- **Expression (`expression.tsv` or `.h5ad`):** gene × cell-state (and optional gene × metacell) log-normalized expression matrix.
