# Q-SFOA Manuscript Workspace (`paper/manuscript/`)

Ready-to-compile IEEE `IEEEtran` Overleaf starting point paired with the verified publication figures (`../figures/`) and LaTeX tables (`../tables/`).

## Overleaf Upload Checklist

1. Upload the entire contents of `paper/` to your Overleaf project (or upload `main_template.tex` as `main.tex` along with `figures/` and `tables/`):
   - **`figures/`** (7 vector PDFs + 300-DPI PNG previews):
     - `fig1_ablation_study.pdf`
     - `fig2_convergence_classical_d30.pdf`
     - `fig3_convergence_cec2017_d30.pdf`
     - `fig4_convergence_cec2022_d20.pdf`
     - `fig5_boxplots_stability.pdf`
     - `fig6_friedman_pareto.pdf`
     - `fig7_scalability_table8.pdf`
   - **`tables/`** (9 IEEE `booktabs` `.tex` files):
     - `table_ablation.tex`
     - `table_10algos_summary.tex`
     - `table_10algos_classical_d30.tex`
     - `table_10algos_cec2017_d10.tex`
     - `table_10algos_cec2017_d30.tex`
     - `table_10algos_cec2022_d10.tex`
     - `table_10algos_cec2022_d20.tex`
     - `table_8_scalability.tex`
     - `overleaf_preamble_and_inputs.tex`
2. If compiling from `paper/manuscript/main_template.tex` locally or with `latexmk`, `\graphicspath{{../figures/}{figures/}}` and `\newcommand{\tablesdir}{../tables}` already resolve sibling folders cleanly. On Overleaf where `main.tex` lives at the project root alongside `figures/` and `tables/`, change `\newcommand{\tablesdir}{tables}`.
3. Regenerate all figures and tables anytime from tracked data:
   ```bash
   python analysis/generate_paper_figures.py
   python analysis/generate_paper_tables.py
   ```
