# Q-SFOA Manuscript Workspace (`paper/manuscript/`)

Complete, Overleaf-ready IEEE `IEEEtran` manuscript paired with the verified publication figures (`../figures/`) and LaTeX tables (`../tables/`).

## Manuscript Structure

- `main.tex` — Complete top-level `IEEEtran` journal manuscript (Title, Abstract, IEEEkeywords, Sections 1–6, BibTeX bibliography).
- `sec1_introduction.tex` — Motivation, SFOA structural limitations, Q-SFOA overview, and contributions.
- `sec2_related_work.tex` — Swarm/evolutionary metaheuristics, quantum-inspired optimization & PQCs, and CEC benchmarking methodology.
- `sec3_benchmarks_setup.tex` — Problem formulation, 106-benchmark suite definitions (62-func & 65-func views), 10-algorithm hyperparameter table, and statistical protocol.
- `sec4_algorithm_design.tex` — Classical SFOA formulation, 5-qubit ring-entangled PQC (with analytical self-annealing proof), dimension-aware $G_P(t)$, quantum-modulated exploration, entangled arm guide + personal-anchored subspace tunneling, Algorithm 1, and $\mathcal{O}(N T_{\max}(D + C_f))$ complexity analysis.
- `sec5_experimental_results.tex` — Full empirical analysis referencing all 7 figures and 10 tables (standalone Table 6/6b, 5-variant ablation, 10-algorithm Friedman/Wilcoxon/Pareto, suite convergence & boxplots, $D=30$--$5000$ Table 8 scalability, and discussion/limitations).
- `sec6_conclusion.tex` — Summary of findings and future research directions.
- `references.bib` — Complete BibTeX database (21 references).
- `main_template.tex` — Original starter skeleton retained for reference.

## Overleaf Upload & Compilation Checklist

1. Upload the entire `paper/` directory to Overleaf (or upload `paper/manuscript/*` to the Overleaf root alongside `figures/` and `tables/`):
   - **`figures/`** (7 vector PDFs + 300-DPI PNG previews):
     - `fig1_ablation_study.pdf`
     - `fig2_convergence_classical_d30.pdf`
     - `fig3_convergence_cec2017_d30.pdf`
     - `fig4_convergence_cec2022_d20.pdf`
     - `fig5_boxplots_stability.pdf`
     - `fig6_friedman_pareto.pdf`
     - `fig7_scalability_table8.pdf`
   - **`tables/`** (10 IEEE `booktabs` `.tex` files):
     - `table_6_qsfoa_stats.tex`
     - `table_ablation.tex`
     - `table_10algos_summary.tex`
     - `table_10algos_classical_d30.tex`
     - `table_10algos_cec2017_d10.tex`
     - `table_10algos_cec2017_d30.tex`
     - `table_10algos_cec2022_d10.tex`
     - `table_10algos_cec2022_d20.tex`
     - `table_8_scalability.tex`
     - `overleaf_preamble_and_inputs.tex`
2. **Compiling Locally vs. Overleaf Root:**
   - When compiling `paper/manuscript/main.tex` directly from `paper/manuscript/`, `\graphicspath{{../figures/}{figures/}}` and `\newcommand{\tablesdir}{../tables}` already resolve sibling folders cleanly.
   - On Overleaf, if `main.tex`, `sec*.tex`, and `references.bib` are placed at the project root alongside `figures/` and `tables/`, change `\newcommand{\tablesdir}{tables}` in `main.tex`.
3. Fill in the `\author{...}` block in `main.tex` prior to journal submission.
4. Regenerate figures and tables anytime from tracked data:
   ```bash
   python analysis/generate_paper_figures.py
   python analysis/generate_paper_tables.py
   python analysis/generate_table6_qsfoa.py
   ```
