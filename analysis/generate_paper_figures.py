"""Generate 7 Publication-Grade IEEE Figures (PDF + 300-DPI PNG) inside paper/figures/."""

import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qsfoa.paths import (
    PAPER_FIGURES_DIR,
    RESULTS_10ALGOS_DIR,
    RESULTS_ABLATION_DIR,
    RESULTS_TABLE8_DIR,
)

FIG_DIR = PAPER_FIGURES_DIR

# IEEE Journal Global Aesthetics
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})

# Exact 10-Algorithm Visual Identity (legend/plot order highlights top algorithms clearly)
ALGO_STYLE = {
    "QSFOA_V5c": {"color": "#D62728", "ls": "-",  "lw": 2.4, "zorder": 10, "short": "Q-SFOA"},
    "SFOA":      {"color": "#1F77B4", "ls": "--", "lw": 1.9, "zorder": 8,  "short": "SFOA"},
    "L-SHADE":   {"color": "#2CA02C", "ls": "-.", "lw": 1.7, "zorder": 7,  "short": "L-SHADE"},
    "MPA":       {"color": "#FF7F0E", "ls": ":",  "lw": 1.6, "zorder": 6,  "short": "MPA"},
    "ARDO":      {"color": "#9467BD", "ls": "-",  "lw": 1.5, "zorder": 5,  "short": "ARDO"},
    "QPSO":      {"color": "#17BECF", "ls": "--", "lw": 1.5, "zorder": 5,  "short": "QPSO"},
    "PAC":       {"color": "#8C564B", "ls": "-.", "lw": 1.3, "zorder": 4,  "short": "PAC"},
    "HHO":       {"color": "#E377C2", "ls": ":",  "lw": 1.2, "zorder": 4,  "short": "HHO"},
    "POA":       {"color": "#BCBD22", "ls": "-",  "lw": 1.2, "zorder": 3,  "short": "POA"},
    "WOA":       {"color": "#7F7F7F", "ls": "--", "lw": 1.2, "zorder": 3,  "short": "WOA"},
}
PLOT_ORDER = ["QSFOA_V5c", "SFOA", "L-SHADE", "MPA", "ARDO", "QPSO", "PAC", "HHO", "POA", "WOA"]
DISPLAY_NAME = {a: ("Q-SFOA" if a == "QSFOA_V5c" else a) for a in PLOT_ORDER}


def save_dual(fig, name):
    """Save figure as vector PDF and 300-DPI PNG inside paper_figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = FIG_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def make_fig1_ablation():
    """Fig 1: Component Ablation Ranks & Accuracy-Efficiency Analysis."""
    with open(RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    variants = ["Full", "NoPQC", "NoCNOT", "PQC_Only", "Base"]
    labels = ["Full (Q-SFOA)", "NoPQC", "NoCNOT", "PQC_Only", "Base (SFOA)"]

    cl_rows = [r for r in rows if r["Suite"] == "Classic"]
    c17_rows = [r for r in rows if r["Suite"] == "CEC2017"]

    cl_ranks = [np.mean([float(r[f"Rank_{v}"]) for r in cl_rows]) for v in variants]
    c17_ranks = [np.mean([float(r[f"Rank_{v}"]) for r in c17_rows]) for v in variants]
    all_ranks = [np.mean([float(r[f"Rank_{v}"]) for r in rows]) for v in variants]

    ab_raw = np.load(RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c_raw.npz")
    raw_vnames = list(ab_raw["variant_names"])
    times_v = [float(np.mean(ab_raw["times"][:, raw_vnames.index(v), :])) for v in variants]
    base_t = times_v[variants.index("Base")]
    overheads = [((t - base_t) / base_t) * 100.0 for t in times_v]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)

    # Panel (a): Grouped bar chart of Friedman Ranks
    x = np.arange(len(variants))
    w = 0.25
    b1 = ax1.bar(x - w, cl_ranks, width=w, color="#4C72B0", label="Classical (6)")
    b2 = ax1.bar(x, c17_ranks, width=w, color="#D62728", label="CEC 2017 (10)")
    b3 = ax1.bar(x + w, all_ranks, width=w, color="#55A868", label="Combined (16)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() * 0.5,
                h + 0.06,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 5.45)
    ax1.set_ylabel("Tie-Aware Friedman Average Rank (Lower = Better)")
    ax1.set_title("(a) Component Contribution Across Subsets", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Runtime bars + Overhead % paired with CEC 2017 Rank
    bar_colors = ["#D62728", "#8C564B", "#9467BD", "#FF7F0E", "#1F77B4"]
    tb = ax2.bar(x, times_v, width=0.52, color=bar_colors, alpha=0.85, label="Mean Time / Run (s)")
    for bar, ovh in zip(tb, overheads):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() * 0.5,
            h - 0.28,
            f"{h:.2f}s\n({ovh:+.1f}%)",
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="white",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 9.8)
    ax2.set_ylabel("Mean Runtime per Run (s)")
    ax2.set_title("(b) Runtime Overhead vs. CEC 2017 Rank", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x, c17_ranks, color="#111111", marker="D", markersize=6.5, lw=1.8, zorder=10, label="CEC 2017 Rank")
    rank_offsets = [-0.26, -0.26, -0.26, 0.25, 0.24]
    for xi, rk, dy_r in zip(x, c17_ranks, rank_offsets):
        ax2_r.text(
            xi,
            rk + dy_r,
            f"Rank {rk:.2f}",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold" if xi == 0 else "normal",
            color="#D62728" if xi == 0 else "#111111",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            zorder=11,
        )
    ax2_r.set_ylim(0.8, 5.2)
    ax2_r.set_ylabel("CEC 2017 Friedman Rank")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92)

    return save_dual(fig, "fig1_ablation_study")


def _plot_convergence_grid(npz_path, funcs_meta, nrows, ncols, figsize, out_name, use_error=True):
    """Plot shared-legend multi-panel convergence grid across all 10 algorithms."""
    d = np.load(npz_path)
    flabels = list(d["func_labels"])
    algos = list(d["algo_names"])
    curves = d["mean_curves"]
    f_opts = d["f_opts"] if "f_opts" in d else None
    fes = np.linspace(50, 100_000, curves.shape[2])

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True)
    axes_flat = axes.ravel()

    legend_handles = {}
    for ax, meta in zip(axes_flat, funcs_meta):
        fname, title_lbl, mode, theo_opt = meta
        f_idx = flabels.index(fname)
        f_opt = float(f_opts[f_idx]) if (use_error and f_opts is not None) else 0.0

        for algo in PLOT_ORDER:
            a_idx = algos.index(algo)
            st = ALGO_STYLE[algo]
            y = curves[f_idx, a_idx, :]
            if mode == "log_err":
                y_plot = np.maximum(y - f_opt, 1e-12)
                ax.set_yscale("log")
            elif mode == "log_pos":
                y_plot = np.maximum(y, 1e-16)
                ax.set_yscale("log")
            else:
                y_plot = y
            line, = ax.plot(
                fes,
                y_plot,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                zorder=st["zorder"],
                label=algo,
            )
            legend_handles[algo] = line

        if mode == "linear" and theo_opt is not None:
            ax.axhline(theo_opt, color="#222222", linestyle=":", linewidth=1.0, alpha=0.75)

        ax.set_title(title_lbl, fontweight="bold", pad=4)
        ax.set_xlim(0, 100_000)
        ax.set_xticks([0, 25000, 50000, 75000, 100000])
        ax.set_xticklabels(["0", "25k", "50k", "75k", "100k"])
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Function Evaluations (FEs)")
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Mean Error" if use_error else "Mean Fitness")

    handles = [legend_handles[a] for a in PLOT_ORDER]
    fig.legend(
        handles,
        [DISPLAY_NAME[a] for a in PLOT_ORDER],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=5,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.3,
        handlelength=2.4,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    return save_dual(fig, out_name)


def make_fig2_convergence_classical():
    meta = [
        ("F1", "F1 (Sphere, Unimodal)", "log_pos", None),
        ("F6", "F6 (Rosenbrock, Unimodal)", "log_pos", None),
        ("F7", "F7 (Step, Unimodal)", "log_pos", None),
        ("F10", "F10 (Schwefel, Multimodal)", "linear", -12569.487),
        ("F12", "F12 (Styblinski-Tang, Multimodal)", "linear", -39.166165 * 30.0),
        ("F17", "F17 (Penalized 1, Multimodal)", "log_pos", None),
    ]
    return _plot_convergence_grid(
        RESULTS_10ALGOS_DIR / "pub_10algos_classical_d30_raw.npz",
        meta,
        2,
        3,
        (11.4, 6.4),
        "fig2_convergence_classical_d30",
        use_error=False,
    )


def make_fig3_convergence_cec2017():
    meta = [
        ("F1", "CEC17 F1 (Unimodal)", "log_err", None),
        ("F6", "CEC17 F6 (Multimodal)", "log_err", None),
        ("F9", "CEC17 F9 (Multimodal)", "log_err", None),
        ("F12", "CEC17 F12 (Hybrid)", "log_err", None),
        ("F13", "CEC17 F13 (Hybrid)", "log_err", None),
        ("F15", "CEC17 F15 (Hybrid)", "log_err", None),
        ("F26", "CEC17 F26 (Composition)", "log_err", None),
        ("F30", "CEC17 F30 (Composition)", "log_err", None),
    ]
    return _plot_convergence_grid(
        RESULTS_10ALGOS_DIR / "pub_10algos_cec2017_d30_raw.npz",
        meta,
        2,
        4,
        (12.8, 6.2),
        "fig3_convergence_cec2017_d30",
        use_error=True,
    )


def make_fig4_convergence_cec2022():
    meta = [
        ("F3", "CEC22 F3 (Basic, D=20)", "log_err", None),
        ("F5", "CEC22 F5 (Basic, D=20)", "log_err", None),
        ("F6", "CEC22 F6 (Hybrid, D=20)", "log_err", None),
        ("F7", "CEC22 F7 (Hybrid, D=20)", "log_err", None),
        ("F10", "CEC22 F10 (Composition, D=20)", "log_err", None),
        ("F12", "CEC22 F12 (Composition, D=20)", "log_err", None),
    ]
    return _plot_convergence_grid(
        RESULTS_10ALGOS_DIR / "pub_10algos_cec2022_d20_raw.npz",
        meta,
        2,
        3,
        (11.4, 6.4),
        "fig4_convergence_cec2022_d20",
        use_error=True,
    )


def make_fig5_boxplots():
    """Fig 5: 30-run final error boxplots on 8 hard CEC17 (D=30) & CEC22 (D=20) functions."""
    d17 = np.load(RESULTS_10ALGOS_DIR / "pub_10algos_cec2017_d30_raw.npz")
    d22 = np.load(RESULTS_10ALGOS_DIR / "pub_10algos_cec2022_d20_raw.npz")

    specs = [
        (d17, "F6", "CEC17 F6 (D=30)"),
        (d17, "F9", "CEC17 F9 (D=30)"),
        (d17, "F12", "CEC17 F12 (D=30)"),
        (d17, "F13", "CEC17 F13 (D=30)"),
        (d17, "F30", "CEC17 F30 (D=30)"),
        (d22, "F3", "CEC22 F3 (D=20)"),
        (d22, "F5", "CEC22 F5 (D=20)"),
        (d22, "F12", "CEC22 F12 (D=20)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.5))
    axes_flat = axes.ravel()
    short_labels = [ALGO_STYLE[a]["short"] for a in PLOT_ORDER]

    for ax, (data, fname, title_lbl) in zip(axes_flat, specs):
        flabels = list(data["func_labels"])
        algos = list(data["algo_names"])
        f_idx = flabels.index(fname)
        f_opt = float(data["f_opts"][f_idx])

        box_data = []
        colors = []
        for algo in PLOT_ORDER:
            a_idx = algos.index(algo)
            err = np.maximum(data["fitness"][f_idx, a_idx, :] - f_opt, 1e-12)
            box_data.append(err)
            colors.append(ALGO_STYLE[algo]["color"])

        bp = ax.boxplot(
            box_data,
            patch_artist=True,
            showfliers=True,
            widths=0.62,
            flierprops=dict(marker="o", markersize=2.5, alpha=0.45, markeredgecolor="#555555"),
            medianprops=dict(color="#111111", linewidth=1.3),
            whiskerprops=dict(linewidth=0.9),
            capprops=dict(linewidth=0.9),
        )
        for idx_b, (patch, col) in enumerate(zip(bp["boxes"], colors)):
            patch.set_facecolor(col)
            patch.set_alpha(0.85 if idx_b == 0 else 0.55)
            patch.set_edgecolor("#8B0000" if idx_b == 0 else "#333333")
            patch.set_linewidth(1.4 if idx_b == 0 else 0.8)

        ax.set_yscale("log")
        ax.set_title(title_lbl, fontweight="bold", pad=4)
        ax.set_xticks(np.arange(1, len(PLOT_ORDER) + 1))
        ax.set_xticklabels(short_labels, rotation=42, ha="right", fontsize=7.6)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Final Error (Log Scale)")

    fig.tight_layout()
    return save_dual(fig, "fig5_boxplots_stability")


def make_fig6_friedman_pareto():
    """Fig 6: 10-Algo Tie-Aware Friedman Ranks & Accuracy-Efficiency Pareto Trade-off."""
    with open(RESULTS_10ALGOS_DIR / "pub_10algos_master_summary.csv", encoding="utf-8") as fh:
        all_rows = list(csv.reader(fh))

    header = all_rows[0]
    row_62 = dict(zip(header, [r for r in all_rows if r and r[0] == "Exact SFOA Suite (62)"][0]))
    row_65 = dict(zip(header, [r for r in all_rows if r and r[0] == "High-Complexity (65)"][0]))

    rt_idx = next(i for i, r in enumerate(all_rows) if r and r[0] == "Suite_Runtime_s")
    rt_hdr = all_rows[rt_idx]
    rt_c17_30 = dict(zip(rt_hdr, [r for r in all_rows[rt_idx + 1:] if r and r[0] == "CEC 2017 D=30 (29)"][0]))

    algos = list(ALGO_STYLE.keys())
    r62 = {a: float(row_62[f"Rank_{a}"]) for a in algos}
    r65 = {a: float(row_65[f"Rank_{a}"]) for a in algos}
    t30 = {a: float(rt_c17_30[a]) for a in algos}

    sorted_algos = sorted(algos, key=lambda a: r62[a], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)

    # Panel (a): Horizontal grouped bars sorted by Exact SFOA Suite (62)
    y = np.arange(len(sorted_algos))
    h = 0.36
    vals_62 = [r62[a] for a in sorted_algos]
    vals_65 = [r65[a] for a in sorted_algos]

    bars_62 = ax1.barh(y + h * 0.5, vals_62, height=h, color="#1F77B4", alpha=0.85, label="Exact SFOA Suite (62)")
    bars_65 = ax1.barh(y - h * 0.5, vals_65, height=h, color="#D62728", alpha=0.85, label="High-Complexity Suite (65)")

    for idx_y, a in enumerate(sorted_algos):
        ax1.text(vals_62[idx_y] + 0.08, y[idx_y] + h * 0.5, f"{vals_62[idx_y]:.2f}", va="center", fontsize=7.4)
        ax1.text(vals_65[idx_y] + 0.08, y[idx_y] - h * 0.5, f"{vals_65[idx_y]:.2f}", va="center", fontsize=7.4)
        if a == "QSFOA_V5c":
            bars_62[idx_y].set_edgecolor("#111111")
            bars_62[idx_y].set_linewidth(1.1)
            bars_65[idx_y].set_edgecolor("#111111")
            bars_65[idx_y].set_linewidth(1.1)

    ax1.set_yticks(y)
    ax1.set_yticklabels([DISPLAY_NAME[a] for a in sorted_algos], fontsize=8.5)
    for lbl in ax1.get_yticklabels():
        if lbl.get_text() == "Q-SFOA":
            lbl.set_fontweight("bold")
            lbl.set_color("#D62728")
    ax1.set_xlim(0, 11.4)
    ax1.set_xlabel("Tie-Aware Friedman Average Rank (Lower = Better)")
    ax1.set_title("(a) Overall Friedman Ranking Across 62 & 65 Functions", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax1.text(
        0.98,
        0.81,
        "Friedman Test:\n62 funcs: $\\chi^2=237.04,\\ p=5.41\\times 10^{-46}$\n65 funcs: $\\chi^2=283.29,\\ p=9.10\\times 10^{-56}$",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.94),
    )

    # Panel (b): Accuracy-Efficiency Pareto Trade-off
    pts = [(t30[a], r65[a], a) for a in algos]
    # Exact non-dominated Pareto front (minimize both time and rank)
    pts_sorted = sorted(pts, key=lambda item: (item[0], item[1]))
    pareto = []
    best_r = float("inf")
    for tx, rx, ax_name in pts_sorted:
        if rx < best_r - 1e-12:
            pareto.append((tx, rx, ax_name))
            best_r = rx

    px = [p[0] for p in pareto]
    py = [p[1] for p in pareto]
    ax2.plot(px, py, color="#222222", linestyle="--", linewidth=1.2, alpha=0.75, zorder=2, label="Pareto Frontier")

    for a in algos:
        st = ALGO_STYLE[a]
        is_qs = a == "QSFOA_V5c"
        ax2.scatter(
            t30[a],
            r65[a],
            s=130 if is_qs else 65,
            marker="*" if is_qs else "o",
            color=st["color"],
            edgecolors="#111111" if is_qs else "white",
            linewidth=0.9,
            zorder=10 if is_qs else 6,
        )

    # Carefully tuned non-overlapping label offsets (in points) for real CEC17 D=30 runtimes
    offsets = {
        "QPSO":      (-6, -10, "right"),
        "MPA":       (-6, -10, "right"),
        "POA":       (6, -6, "left"),
        "SFOA":      (-6, -9, "right"),
        "WOA":       (0, 9, "center"),
        "PAC":       (7, 8, "left"),
        "QSFOA_V5c": (8, -9, "left"),
        "HHO":       (0, 9, "center"),
        "ARDO":      (0, 9, "center"),
        "L-SHADE":   (-6, 9, "right"),
    }
    for a in algos:
        dx, dy, ha = offsets[a]
        ax2.annotate(
            DISPLAY_NAME[a],
            xy=(t30[a], r65[a]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold" if a == "QSFOA_V5c" else "normal",
            color="#D62728" if a == "QSFOA_V5c" else "#222222",
        )

    # Improvement arrow from SFOA to QSFOA_V5c
    ax2.annotate(
        "",
        xy=(t30["QSFOA_V5c"], r65["QSFOA_V5c"]),
        xytext=(t30["SFOA"], r65["SFOA"]),
        arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.4, ls="--", shrinkA=5, shrinkB=6),
    )

    ax2.set_xlim(1.0, 13.0)
    ax2.set_ylim(1.8, 9.2)
    ax2.set_xlabel("CEC 2017 (D=30) Mean Runtime per Run (s)")
    ax2.set_ylabel("High-Complexity (65) Friedman Rank (Lower = Better)")
    ax2.set_title("(b) Accuracy–Efficiency Pareto Trade-off", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    return save_dual(fig, "fig6_friedman_pareto")


def make_fig7_scalability():
    """Fig 7: High-Dimensional Scalability (D=30..5000) Relative Gain & Runtime."""
    with open(RESULTS_TABLE8_DIR / "pub_table8_scalability_master.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    dims = [30, 100, 500, 1000, 5000]
    lookup = {(int(r["Dim"]), r["Func"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), constrained_layout=True)

    # Panel (a): Relative Improvement (%) on non-saturated F10, F7, F17, F12
    track_funcs = [
        ("F10", "F10 (Schwefel)", "#D62728", "o", "-"),
        ("F7",  "F7 (Step)", "#1F77B4", "s", "--"),
        ("F17", "F17 (Penalized 1)", "#2CA02C", "^", "-."),
        ("F12", "F12 (Styblinski-Tang)", "#9467BD", "d", ":"),
    ]
    for fname, lbl, col, mk, ls in track_funcs:
        impr = []
        for dim in dims:
            r = lookup[(dim, fname)]
            sm = float(r["SFOA_Mean"])
            vm = float(r["V5c_Mean"])
            # For minimization: positive % means QSFOA_V5c improved over SFOA
            pct = 100.0 * (sm - vm) / abs(sm)
            impr.append(pct)
        ax1.plot(dims, impr, color=col, marker=mk, linestyle=ls, lw=1.8, markersize=5.5, label=lbl)
        if fname == "F10":
            for dim_val, pct_val in zip(dims, impr):
                if dim_val in (1000, 5000):
                    ax1.annotate(
                        f"+{pct_val:.1f}%",
                        xy=(dim_val, pct_val),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7.6,
                        fontweight="bold",
                        color="#D62728",
                    )

    ax1.axhline(0.0, color="#333333", lw=0.9, ls=":")
    ax1.set_xscale("log")
    ax1.set_xticks(dims)
    ax1.set_xticklabels([str(d) for d in dims])
    ax1.set_ylim(-5, 110)
    ax1.set_xlabel("Problem Dimension $D$ (Log Scale)")
    ax1.set_ylabel("Relative Mean Improvement over SFOA (%)")
    ax1.set_title("(a) Relative Accuracy Gain Across Dimensions", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Wall-Clock Runtime (s) Bars + Overhead % secondary axis
    s_times = []
    v_times = []
    overheads = []
    for dim in dims:
        dim_rows = [r for r in rows if int(r["Dim"]) == dim]
        st = float(np.mean([float(r["SFOA_Time_s"]) for r in dim_rows]))
        vt = float(np.mean([float(r["V5c_Time_s"]) for r in dim_rows]))
        s_times.append(st)
        v_times.append(vt)
        overheads.append(((vt - st) / st) * 100.0)

    x = np.arange(len(dims))
    w = 0.35
    ax2.bar(x - w * 0.5, s_times, width=w, color="#1F77B4", alpha=0.85, label="SFOA Avg Time (s)")
    ax2.bar(x + w * 0.5, v_times, width=w, color="#D62728", alpha=0.85, label="Q-SFOA Avg Time (s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D={d}" for d in dims])
    ax2.set_xlabel("Problem Dimension")
    ax2.set_ylabel("Mean Runtime per Run (s)")
    ax2.set_ylim(0, max(v_times) * 1.25)
    ax2.set_title("(b) Computational Scaling & Quantum Overhead", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x, overheads, color="#111111", marker="o", lw=1.7, ls="--", label="Overhead (%)")
    for xi, ovh in zip(x, overheads):
        ax2_r.text(
            xi,
            ovh + 2.2,
            f"{ovh:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#111111",
        )
    ax2_r.set_ylim(0, max(overheads) * 1.38)
    ax2_r.set_ylabel("Relative Overhead (%)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92)

    return save_dual(fig, "fig7_scalability_table8")


def main():
    builders = [
        make_fig1_ablation,
        make_fig2_convergence_classical,
        make_fig3_convergence_cec2017,
        make_fig4_convergence_cec2022,
        make_fig5_boxplots,
        make_fig6_friedman_pareto,
        make_fig7_scalability,
    ]
    print(f"Generating 7 IEEE publication figures into {FIG_DIR}...")
    for fn in builders:
        pdf_p, png_p = fn()
        print(
            f"  [OK] {pdf_p.stem:<32} | PDF={pdf_p.stat().st_size/1024:6.1f} KB | "
            f"PNG={png_p.stat().st_size/1024:6.1f} KB"
        )


if __name__ == "__main__":
    main()
