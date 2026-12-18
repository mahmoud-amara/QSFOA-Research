# Q-SFOA Manuscript Workspace (`paper/manuscript/`)

Complete, Overleaf-ready Elsevier (`elsarticle [3p]`) manuscript targeting *Swarm and Evolutionary Computation* (SWEVO), paired with the verified publication figures (`../figures/`) and LaTeX tables (`../tables/`).

## Manuscript Structure

- `main.tex` — Complete top-level `elsarticle [3p]` journal manuscript (Title, Frontmatter, Abstract, Keywords, Sections 1–6, CRediT, Competing Interest, Data Availability, and `elsarticle-num` BibTeX bibliography).
- `supplementary.tex` — Self-contained `elsarticle [3p]` Supplementary Material containing **Tables S1–S6** (standalone Q-SFOA Table 6/6b + Classical $D=30$, CEC 2017 $D=10$, and CEC 2022 $D=10, 20$ lookup tables).
- `highlights.tex` — Five SWEVO research highlights ($\le 85$ characters each).
- `sec1_introduction.tex` — Motivation, SFOA structural analysis, Q-SFOA overview, and contributions.
- `sec2_related_work.tex` — Established/2026 metaheuristics, quantum-inspired optimization & PQCs, and research gap.
- `sec3_benchmarks_setup.tex` — Problem formulation, 106-benchmark suite definitions (62-func & 65-func views), 10-algorithm hyperparameter table, and Friedman–Holm / Wilcoxon statistical protocol.
- `sec4_algorithm_design.tex` — Classical SFOA formulation, 5-qubit ring-entangled PQC (Fig. 1 schematic + analytical self-annealing proof), dimension-aware $G_P(t)$, quantum-modulated exploration, entangled arm guide + personal-anchored subspace tunneling, Algorithm 1, and $\mathcal{O}(N T_{\max}(D + C_f))$ complexity analysis.
- `sec5_experimental_results.tex` — Inline core empirical analysis (Tables 2–5: Ablation, 10-Algo Summary with Friedman–Holm post-hoc, CEC 2017 $D=30$, and Table 8 Scalability; Figures 2–8) + references to Supplementary Tables S1–S6.
- `sec6_conclusion.tex` — Summary of findings and future research directions.
- `references.bib` & `elsarticle-num.bst` — Complete BibTeX database (22 entries) and Elsevier numerical bibliography style.

## Overleaf Upload & Compilation Checklist

1. Upload the contents of `paper/` to Overleaf (or upload `paper/manuscript/*` to the Overleaf root alongside `figures/` and `tables/`):
   - **`figures/`** (8 vector PDFs + 300-DPI PNG previews):
     - `fig0_qsfoa_architecture.pdf`
     - `fig1_ablation_study.pdf`
     - `fig2_convergence_classical_d30.pdf`
     - `fig3_convergence_cec2017_d30.pdf`
     - `fig4_convergence_cec2022_d20.pdf`
     - `fig5_boxplots_stability.pdf`
     - `fig6_friedman_pareto.pdf`
     - `fig7_scalability_table8.pdf`
   - **`tables/`** (10 `booktabs` `.tex` files):
     - Main manuscript inline: `table_ablation.tex`, `table_10algos_summary.tex`, `table_10algos_cec2017_d30.tex`, `table_8_scalability.tex`
     - Supplementary Material (Tables S1–S6): `table_6_qsfoa_stats.tex`, `table_10algos_classical_d30.tex`, `table_10algos_cec2017_d10.tex`, `table_10algos_cec2022_d10.tex`, `table_10algos_cec2022_d20.tex`
     - Reference snippet: `overleaf_preamble_and_inputs.tex`
2. **Compiling Locally vs. Overleaf Root:**
   - Compiling `paper/manuscript/main.tex` or `paper/manuscript/supplementary.tex` directly from `paper/manuscript/` resolves `../figures/` and `../tables` automatically.
   - If placed at the Overleaf project root alongside `figures/` and `tables/`, change `\newcommand{\tablesdir}{tables}` in `main.tex` and `supplementary.tex`.
3. Finalize author names, emails, and CRediT roles in `main.tex` and `supplementary.tex`, and paste `highlights.tex` into Editorial Manager.
4. Regenerate all figures and tables anytime from tracked data:
   ```bash
   python analysis/generate_paper_figures.py
   python analysis/generate_architecture_figure.py
   python analysis/generate_paper_tables.py
   python analysis/generate_table6_qsfoa.py
   ```
