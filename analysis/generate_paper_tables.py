"""Generate 9 Overleaf-Ready IEEE booktabs LaTeX Tables inside paper/tables/."""

import csv
import math
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import rankdata

from qsfoa.paths import (
    PAPER_TABLES_DIR,
    RESULTS_10ALGOS_DIR,
    RESULTS_ABLATION_DIR,
    RESULTS_TABLE8_DIR,
)

TAB_DIR = PAPER_TABLES_DIR

ALGOS_10 = ["QSFOA_V5c", "SFOA", "WOA", "HHO", "MPA", "L-SHADE", "QPSO", "ARDO", "PAC", "POA"]
OTHER_9 = ALGOS_10[1:]
TIE_TOL = 1e-8


def esc(text):
    """Escape underscores for LaTeX text mode."""
    return str(text).replace("_", r"\_")


def fmt_sci(val):
    """Format float compactly in IEEE scientific notation."""
    if math.isinf(val):
        return r"$\infty$"
    if abs(val) < 1e-30:
        return "0.00e+00"
    return f"{val:.2e}"


def fmt_cell(mean_val, std_val, is_best):
    """Format Mean +/- Std cell with bold Mean when best."""
    m_str = fmt_sci(mean_val)
    s_str = fmt_sci(std_val)
    if is_best:
        return rf"\textbf{{{m_str}}} $\pm$ {s_str}"
    return rf"{m_str} $\pm$ {s_str}"


def fmt_sig(sig):
    """Format Wilcoxon significance symbol in math mode."""
    if sig == "+":
        return "$+$"
    if sig == "-":
        return "$-$"
    return "$=$"


def fmt_wtl_math(wtl_str):
    """Format W/T/L string like 17/42/3 cleanly."""
    return wtl_str


def _load_master_summary():
    """Load pub_10algos_master_summary.csv into view and runtime dicts."""
    with open(RESULTS_10ALGOS_DIR / "pub_10algos_master_summary.csv", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    views = {}
    runtimes = {}
    rt_hdr = None
    for r in rows[1:]:
        if not r:
            continue
        if r[0] == "Suite_Runtime_s":
            rt_hdr = r
            continue
        if rt_hdr is None:
            views[r[0]] = dict(zip(hdr, r))
        else:
            runtimes[r[0]] = dict(zip(rt_hdr, r))
    return views, runtimes


def write_ablation_table():
    """1. table_ablation.tex: 5-variant Ablation Study (16 functions, D=30)."""
    variants = ["Base", "PQC_Only", "NoPQC", "NoCNOT", "Full"]
    disp = ["Base (SFOA)", r"PQC\_Only", "NoPQC", "NoCNOT", r"Full (QSFOA\_V5c)"]
    with open(RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    ab_raw = np.load(RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c_raw.npz")
    raw_v = list(ab_raw["variant_names"])
    avg_t = [float(np.mean(ab_raw["times"][:, raw_v.index(v), :])) for v in variants]
    base_t = avg_t[0]
    ovh = [((t - base_t) / base_t) * 100.0 for t in avg_t]

    cl_rows = [r for r in rows if r["Suite"] == "Classic"]
    c17_rows = [r for r in rows if r["Suite"] == "CEC2017"]

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Component Ablation Study Across 16 Benchmark Functions ($D=30$, 30 Independent Runs, Mean $\pm$ Std). Best mean values per row are shown in \textbf{bold}.}",
        r"\label{tab:ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        "Function & " + " & ".join(disp) + r" \\",
        r"\midrule",
    ]

    for idx_r, r in enumerate(rows):
        if idx_r == 6:
            lines.append(r"\midrule")
        means = [float(r[f"{v}_Mean"]) for v in variants]
        stds = [float(r[f"{v}_Std"]) for v in variants]
        best_m = min(means)
        cells = [
            fmt_cell(m, s, abs(m - best_m) <= TIE_TOL)
            for m, s in zip(means, stds)
        ]
        # Append Full significance marker vs Base/NoPQC/NoCNOT in compact note? Keep pure Mean +/- Std in cells
        lines.append(f"{esc(r['Func'])} & " + " & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    cl_rk = [float(np.mean([float(r[f"Rank_{v}"]) for r in cl_rows])) for v in variants]
    c17_rk = [float(np.mean([float(r[f"Rank_{v}"]) for r in c17_rows])) for v in variants]
    ov_rk = [float(np.mean([float(r[f"Rank_{v}"]) for r in rows])) for v in variants]

    def _bold_min_rk(vals):
        bm = min(vals)
        return [rf"\textbf{{{v:.4f}}}" if abs(v - bm) <= 1e-6 else f"{v:.4f}" for v in vals]

    lines.append("Classical Avg. Rank (6) & " + " & ".join(_bold_min_rk(cl_rk)) + r" \\")
    lines.append("CEC 2017 Avg. Rank (10) & " + " & ".join(_bold_min_rk(c17_rk)) + r" \\")
    lines.append("Overall Avg. Rank (16) & " + " & ".join(_bold_min_rk(ov_rk)) + r" \\")

    wtl_vs_full = []
    for v in variants:
        if v == "Full":
            wtl_vs_full.append("---")
        else:
            p_cnt = sum(1 for r in rows if r[f"Sig_Full_vs_{v}"] == "+")
            e_cnt = sum(1 for r in rows if r[f"Sig_Full_vs_{v}"] == "=")
            m_cnt = sum(1 for r in rows if r[f"Sig_Full_vs_{v}"] == "-")
            wtl_vs_full.append(f"{p_cnt}/{e_cnt}/{m_cnt}")
    lines.append(r"Wilcoxon ($+/=/ -$ vs.\ Full) & " + " & ".join(wtl_vs_full) + r" \\")
    lines.append("Avg. Runtime (s) & " + " & ".join(f"{t:.4f}" for t in avg_t) + r" \\")
    lines.append(r"Runtime Overhead (\%) & " + " & ".join(rf"{o:+.2f}\%" for o in ovh) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{l}{Friedman Test (Combined 16 Functions): $\chi^2 = 41.3500$, $p = 2.2747 \times 10^{-8}$.} \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    out = TAB_DIR / "table_ablation.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(rows)


def write_10algos_summary_table():
    """2. table_10algos_summary.tex: Executive 10-Algo Friedman, Wilcoxon, and Runtime summary."""
    views, runtimes = _load_master_summary()
    view_order = [
        ("Classical (24)", "Classical (24)"),
        ("CEC 2017 D=10 (29)", "CEC 2017 ($D=10$, 29)"),
        ("CEC 2022 D=10 Paper9 (9)", "CEC 2022 ($D=10$, Paper 9)"),
        ("CEC 2022 D=10 Full12 (12)", "CEC 2022 ($D=10$, Full 12)"),
        ("Exact SFOA Suite (62)", r"\textbf{Exact SFOA Suite (62)}"),
        ("CEC 2017 D=30 (29)", "CEC 2017 ($D=30$, 29)"),
        ("CEC 2022 D=20 (12)", "CEC 2022 ($D=20$, 12)"),
        ("High-Complexity (65)", r"\textbf{High-Complexity Suite (65)}"),
    ]
    suite_order = [
        ("Classical (24)", "Classical (24)"),
        ("CEC 2017 D=10 (29)", "CEC 2017 ($D=10$)"),
        ("CEC 2022 D=10 (12)", "CEC 2022 ($D=10$)"),
        ("CEC 2017 D=30 (29)", "CEC 2017 ($D=30$)"),
        ("CEC 2022 D=20 (12)", "CEC 2022 ($D=20$)"),
    ]

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Executive Statistical Summary Across All 10 Algorithms: (a) Tie-Aware Friedman Average Ranks (tol $=10^{-8}$), (b) Pairwise Two-Sided Wilcoxon Outcomes ($+/=/ -$ at $\alpha=0.05$) of QSFOA\_V5c vs.\ Competitors, and (c) Mean Wall-Clock Runtime per Run (s).}",
        r"\label{tab:10algos_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r"\multicolumn{13}{l}{\textbf{(a) Tie-Aware Friedman Average Ranks Across 10 Algorithms (1.00 = Best)}} \\",
        r"\midrule",
        "Benchmark View & " + " & ".join(esc(a) for a in ALGOS_10) + r" & $\chi^2$ & $p$-value \\",
        r"\midrule",
    ]
    for idx_v, (vkey, vdisp) in enumerate(view_order):
        if idx_v == 5:
            lines.append(r"\midrule")
        row = views[vkey]
        rks = [float(row[f"Rank_{a}"]) for a in ALGOS_10]
        bm = min(rks)
        rk_cells = [rf"\textbf{{{rk:.4f}}}" if abs(rk - bm) <= 1e-6 else f"{rk:.4f}" for rk in rks]
        chi2 = float(row["Friedman_Chi2"])
        pval = float(row["Friedman_p"])
        lines.append(f"{vdisp} & " + " & ".join(rk_cells) + f" & {chi2:.2f} & {fmt_sci(pval)} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textbf{(b) Pairwise Two-Sided Wilcoxon Signed-Rank Test ($+/=/ -$, $\alpha=0.05$): QSFOA\_V5c vs.\ 9 Competitors}} \\",
        r"\midrule",
        "Benchmark View & " + " & ".join(esc(a) for a in OTHER_9) + r" \\",
        r"\midrule",
    ])
    for idx_v, (vkey, vdisp) in enumerate(view_order):
        if idx_v == 5:
            lines.append(r"\midrule")
        row = views[vkey]
        cells = [row[f"WTL_vs_{a}"] for a in OTHER_9]
        lines.append(f"{vdisp} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\multicolumn{11}{l}{\textbf{(c) Mean Wall-Clock Runtime per Run (s) Across 30 Independent Runs}} \\",
        r"\midrule",
        "Benchmark Suite & " + " & ".join(esc(a) for a in ALGOS_10) + r" \\",
        r"\midrule",
    ])
    for skey, sdisp in suite_order:
        rt = runtimes[skey]
        ts = [float(rt[a]) for a in ALGOS_10]
        bm = min(ts)
        t_cells = [rf"\textbf{{{t:.3f}}}" if abs(t - bm) <= 1e-6 else f"{t:.3f}" for t in ts]
        lines.append(f"{sdisp} & " + " & ".join(t_cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    out = TAB_DIR / "table_10algos_summary.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(view_order)


def write_10algo_suite_table(
    csv_name,
    out_tex_name,
    caption,
    label,
    summary_view_keys,
    mark_extended_cec22=False,
):
    """Build per-function Mean +/- Std LaTeX table for all 10 algorithms."""
    views, _ = _load_master_summary()
    with open(RESULTS_10ALGOS_DIR / csv_name, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        "Func & " + " & ".join(esc(a) for a in ALGOS_10) + r" \\",
        r"\midrule",
    ]

    for r in rows:
        fname = r["Func"]
        if mark_extended_cec22 and fname in ("F6", "F7", "F8"):
            fdisp = rf"{fname}$^{{\dagger}}$"
        else:
            fdisp = esc(fname)
        means = [float(r[f"{a}_Mean"]) for a in ALGOS_10]
        stds = [float(r[f"{a}_Std"]) for a in ALGOS_10]
        best_m = min(means)
        cells = [
            fmt_cell(m, s, abs(m - best_m) <= TIE_TOL)
            for m, s in zip(means, stds)
        ]
        lines.append(f"{fdisp} & " + " & ".join(cells) + r" \\")

    for vkey, vlabel_prefix in summary_view_keys:
        lines.append(r"\midrule")
        vrow = views[vkey]
        rks = np.array([float(vrow[f"Rank_{a}"]) for a in ALGOS_10], dtype=float)
        bm = float(np.min(rks))
        rk_cells = [rf"\textbf{{{rk:.4f}}}" if abs(rk - bm) <= 1e-6 else f"{rk:.4f}" for rk in rks]
        lines.append(f"{vlabel_prefix}Friedman Rank & " + " & ".join(rk_cells) + r" \\")

        # 1..10 Final Rank of Friedman average ranks
        final_rks = rankdata(rks, method="min").astype(int)
        fr_cells = [rf"\textbf{{{fr}}}" if fr == 1 else f"{fr}" for fr in final_rks]
        lines.append(f"{vlabel_prefix}Final Rank & " + " & ".join(fr_cells) + r" \\")

        wtl_cells = ["---"] + [vrow[f"WTL_vs_{a}"] for a in OTHER_9]
        lines.append(rf"{vlabel_prefix}Wilcoxon ($+/=/ -$ vs.\ QSFOA\_V5c) & " + " & ".join(wtl_cells) + r" \\")

    if mark_extended_cec22:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{11}{l}{$^{\dagger}$Extended CEC 2022 hybrid functions ($F_6$--$F_8$) omitted from Table 4 of Zhong et al.\ (2025) are included here for full 12-function coverage.} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    out = TAB_DIR / out_tex_name
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(rows)


def write_table8_scalability():
    """8. table_8_scalability.tex: F1-F18 across D=30, 100, 500, 1000, 5000."""
    dims = [30, 100, 500, 1000, 5000]
    funcs = [f"F{i}" for i in range(1, 19)]
    with open(RESULTS_TABLE8_DIR / "pub_table8_scalability_master.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    lookup = {(int(r["Dim"]), r["Func"]): r for r in rows}

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{High-Dimensional Scalability Comparison Matching Table 8 of Zhong et al.\ (2025) Across $D \in \{30, 100, 500, 1000, 5000\}$ ($F_1$--$F_{18}$, 30 Independent Runs, Mean $\pm$ Std).}",
        r"\label{tab:table8_scalability}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "ccc" * len(dims) + "}",
        r"\toprule",
        "Func & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$D = {d}$}}" for d in dims) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 3*i}-{4 + 3*i}}}" for i in range(len(dims))),
        " & " + " & ".join([r"SFOA & QSFOA\_V5c & Sig"] * len(dims)) + r" \\",
        r"\midrule",
    ]

    for fname in funcs:
        cells = [fname]
        for dim in dims:
            r = lookup[(dim, fname)]
            sm, ss = float(r["SFOA_Mean"]), float(r["SFOA_Std"])
            vm, vs = float(r["V5c_Mean"]), float(r["V5c_Std"])
            wtl = r["WTL"]
            sig = r["Sig"]
            s_best = wtl == "Loss" or wtl == "Tie"
            v_best = wtl == "Win" or wtl == "Tie"
            cells.append(fmt_cell(sm, ss, s_best))
            cells.append(fmt_cell(vm, vs, v_best))
            cells.append(fmt_sig(sig))
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    wtl_row = [r"W / T / L (Mean)"]
    sig_row = [r"Wilcoxon ($+/=/ -$)"]
    time_row = [r"Avg.\ Runtime (s)"]
    ovh_row = [r"Overhead (\%)"]
    for dim in dims:
        drows = [lookup[(dim, f)] for f in funcs]
        w = sum(1 for r in drows if r["WTL"] == "Win")
        t = sum(1 for r in drows if r["WTL"] == "Tie")
        l = sum(1 for r in drows if r["WTL"] == "Loss")
        p = sum(1 for r in drows if r["Sig"] == "+")
        e = sum(1 for r in drows if r["Sig"] == "=")
        m = sum(1 for r in drows if r["Sig"] == "-")
        st = float(np.mean([float(r["SFOA_Time_s"]) for r in drows]))
        vt = float(np.mean([float(r["V5c_Time_s"]) for r in drows]))
        ov = ((vt - st) / st) * 100.0
        wtl_row.extend(["---", f"{w}/{t}/{l}", "---"])
        sig_row.extend(["---", f"{p}/{e}/{m}", "---"])
        time_row.extend([f"{st:.3f}", f"{vt:.3f}", "---"])
        ovh_row.extend(["---", rf"{ov:+.2f}\%", "---"])

    for row_cells in (wtl_row, sig_row, time_row, ovh_row):
        lines.append(" & ".join(row_cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    out = TAB_DIR / "table_8_scalability.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(funcs)


def write_overleaf_snippet():
    """9. overleaf_preamble_and_inputs.tex: Ready Overleaf preamble & include snippet."""
    content = r"""% ============================================================================
% Overleaf IEEE Q1 Manuscript Snippet (Preamble Packages, Tables & Figures)
% ============================================================================
% Add these packages to your main.tex preamble (IEEEtran compatible):
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{amssymb}

% ============================================================================
% Recommended Figure Includes (upload paper/contents -> figures/ & tables/ to Overleaf)
% ============================================================================
\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig1_ablation_study.pdf}
\caption{Component ablation study across 16 functions ($D=30$, 30 runs): (a) tie-aware Friedman average ranks across subsets, and (b) mean runtime overhead versus CEC 2017 rank.}
\label{fig:ablation}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig2_convergence_classical_d30.pdf}
\caption{Mean convergence curves across all 10 algorithms on six representative Classical benchmark functions ($D=30$, 100,000 FEs).}
\label{fig:conv_classical}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig3_convergence_cec2017_d30.pdf}
\caption{Mean error convergence curves ($f(x) - f^*$) across all 10 algorithms on eight representative CEC 2017 functions ($D=30$, 100,000 FEs).}
\label{fig:conv_cec17}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig4_convergence_cec2022_d20.pdf}
\caption{Mean error convergence curves ($f(x) - f^*$) across all 10 algorithms on six representative CEC 2022 functions ($D=20$, 100,000 FEs).}
\label{fig:conv_cec22}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig5_boxplots_stability.pdf}
\caption{Distribution of 30-run final error ($f(x) - f^*$) across all 10 algorithms on eight challenging CEC 2017 ($D=30$) and CEC 2022 ($D=20$) functions.}
\label{fig:boxplots}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig6_friedman_pareto.pdf}
\caption{Global statistical ranking and computational efficiency: (a) 10-algorithm tie-aware Friedman ranks on the 62-function SFOA suite and 65-function high-complexity suite, and (b) accuracy--runtime Pareto frontier ($D=30$).}
\label{fig:friedman_pareto}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/fig7_scalability_table8.pdf}
\caption{High-dimensional scalability ($D \in \{30, 100, 500, 1000, 5000\}$): (a) relative accuracy improvement of QSFOA\_V5c over classical SFOA, and (b) mean per-run execution time and relative quantum overhead.}
\label{fig:scalability}
\end{figure*}

% ============================================================================
% Recommended Table Includes
% ============================================================================
\input{tables/table_ablation.tex}
\input{tables/table_10algos_summary.tex}
\input{tables/table_10algos_classical_d30.tex}
\input{tables/table_10algos_cec2017_d10.tex}
\input{tables/table_10algos_cec2017_d30.tex}
\input{tables/table_10algos_cec2022_d10.tex}
\input{tables/table_10algos_cec2022_d20.tex}
\input{tables/table_8_scalability.tex}
"""
    out = TAB_DIR / "overleaf_preamble_and_inputs.tex"
    out.write_text(content, encoding="utf-8")
    return out, 15


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        write_ablation_table(),
        write_10algos_summary_table(),
        write_10algo_suite_table(
            "pub_10algos_classical_d30_stats.csv",
            "table_10algos_classical_d30.tex",
            r"Comparison of 10 Algorithms on 24 Classical Benchmark Functions ($D=30$ for $F_1$--$F_{18}$, 30 Independent Runs, Mean $\pm$ Std). Best mean values are in \textbf{bold}.",
            "tab:classical_d30",
            [("Classical (24)", "")],
        ),
        write_10algo_suite_table(
            "pub_10algos_cec2017_d10_stats.csv",
            "table_10algos_cec2017_d10.tex",
            r"Comparison of 10 Algorithms on the Official CEC 2017 Benchmark Suite ($D=10$, 29 Functions, 30 Independent Runs, Mean $\pm$ Std). Best mean values are in \textbf{bold}.",
            "tab:cec2017_d10",
            [("CEC 2017 D=10 (29)", "")],
        ),
        write_10algo_suite_table(
            "pub_10algos_cec2017_d30_stats.csv",
            "table_10algos_cec2017_d30.tex",
            r"Comparison of 10 Algorithms on the Official CEC 2017 Benchmark Suite ($D=30$, 29 Functions, 30 Independent Runs, Mean $\pm$ Std). Best mean values are in \textbf{bold}.",
            "tab:cec2017_d30",
            [("CEC 2017 D=30 (29)", "")],
        ),
        write_10algo_suite_table(
            "pub_10algos_cec2022_d10_stats.csv",
            "table_10algos_cec2022_d10.tex",
            r"Comparison of 10 Algorithms on the Official CEC 2022 Benchmark Suite ($D=10$, 12 Functions, 30 Independent Runs, Mean $\pm$ Std). Best mean values are in \textbf{bold}.",
            "tab:cec2022_d10",
            [
                ("CEC 2022 D=10 Paper9 (9)", "Paper 9 "),
                ("CEC 2022 D=10 Full12 (12)", "Full 12 "),
            ],
            mark_extended_cec22=True,
        ),
        write_10algo_suite_table(
            "pub_10algos_cec2022_d20_stats.csv",
            "table_10algos_cec2022_d20.tex",
            r"Comparison of 10 Algorithms on the Official CEC 2022 Benchmark Suite ($D=20$, 12 Functions, 30 Independent Runs, Mean $\pm$ Std). Best mean values are in \textbf{bold}.",
            "tab:cec2022_d20",
            [("CEC 2022 D=20 (12)", "")],
        ),
        write_table8_scalability(),
        write_overleaf_snippet(),
    ]
    print(f"Generated {len(generated)} Overleaf LaTeX files into {TAB_DIR}:")
    for p, nrows in generated:
        print(f"  [OK] {p.name:<36} | data_rows={nrows:2d} | size={p.stat().st_size/1024:6.1f} KB")


if __name__ == "__main__":
    main()
