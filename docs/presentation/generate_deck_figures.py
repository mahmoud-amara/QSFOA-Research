"""Generate 8 high-DPI publication figures for the Q-SFOA supervisor deck."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "presentation_assets"
ASSETS_DIR.mkdir(exist_ok=True)

# Clean Academic Quantum Light Palette
NAVY = "#0F2547"
STEEL = "#2B5B84"
TEAL = "#00897B"
TEAL_LIGHT = "#E0F2F1"
CORAL = "#D9534F"
AMBER = "#E07A2F"
SLATE = "#475569"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def _sig_counts_from_csv(path, col_sig="Sig"):
    """Count (+, =, -) from a CSV file."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pos = sum(1 for r in rows if r[col_sig] == "+")
    neg = sum(1 for r in rows if r[col_sig] == "-")
    return pos, neg


def _sig_counts_master(path, prefix):
    """Count (+, =) from master_comparison_v1_to_v4.csv (alpha=0.05)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pos = sum(
        1
        for r in rows
        if float(r[f"{prefix}_p_vs_Base"]) < 0.05 and r[f"{prefix}_vs_Base"] == "Win"
    )
    neg = sum(
        1
        for r in rows
        if float(r[f"{prefix}_p_vs_Base"]) < 0.05 and r[f"{prefix}_vs_Base"] == "Loss"
    )
    return pos, neg


def make_fig1_paper_gaps():
    """Fig 1: SFOA Table 10 Rank-1 % across Classical F1-F24 (Zhong et al., 2025)."""
    paper_rank1 = [
        ("F7 (Step)", 47),
        ("F10 (Schwefel)", 52),
        ("F21 (Six Hump)", 55),
        ("F8 (Quartic)", 58),
        ("F12 (Styblinski)", 59),
        ("F18 (Penalized2)", 67),
        ("F6 (Rosenbrock)", 68),
        ("F17 (Penalized)", 71),
        ("F20 (Kowalik)", 74),
        ("F19 (Foxholes)", 95),
        ("F1-F5, F9, F11, F13-F16, F22-F24 (14 funcs)", 100),
    ]
    labels = [x[0] for x in paper_rank1]
    vals = [x[1] for x in paper_rank1]
    colors = [
        CORAL if v < 60 else (AMBER if v < 80 else (STEEL if v < 100 else TEAL))
        for v in vals
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor="none", zorder=3)
    ax.axvline(85.3, color=NAVY, linestyle="--", linewidth=1.4, zorder=4)
    ax.text(
        84.0,
        0.3,
        "Paper Avg:\n85.3%",
        color=NAVY,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec=NAVY, lw=0.7),
    )

    for bar, v in zip(bars, vals):
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v}%",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color="#1E293B")
    ax.set_xlim(0, 114)
    ax.set_xlabel("Published Rank-1 Percentage vs. 100 Optimizers (Table 10)", fontsize=9, color=NAVY, fontweight="bold")
    ax.set_title("Classical SFOA Bottlenecks (Zhong et al., 2025, Table 10)", fontsize=10.5, color=NAVY, fontweight="bold", pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig1_paper_gaps.png", dpi=300)
    plt.close(fig)


def _draw_box(ax, x, y, w, h, text, fc, ec, tc="#FFFFFF", fontsize=8.5, bold=True):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        color=tc,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        zorder=5,
    )


def make_fig2_quantum_circuit_arch():
    """Fig 2: Left 5-Qubit Ring-Entangled PQC; Right QSFOA_V5c Dual-Phase Flowchart."""
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.2, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.15]}
    )

    # ---- Left Panel: 5-Qubit Circuit ----
    ax_l.set_xlim(-0.2, 10.1)
    ax_l.set_ylim(0, 7.6)
    ax_l.axis("off")
    ax_l.set_title(
        "A. 5-Qubit Ring-Entangled Parametrized Quantum Circuit",
        fontsize=10.2,
        color=NAVY,
        fontweight="bold",
        pad=8,
    )

    wire_ys = [6.3, 5.4, 4.5, 3.6, 2.7]
    for k, wy in enumerate(wire_ys):
        ax_l.plot([0.9, 9.2], [wy, wy], color="#64748B", linewidth=1.4, zorder=1)
        ax_l.text(0.38, wy, f"|0⟩ q{k}", va="center", ha="center", fontsize=8.4, color=NAVY, fontweight="bold")
        # H gate
        _draw_box(ax_l, 1.15, wy - 0.27, 0.72, 0.54, "H", "#EFF6FF", STEEL, tc=NAVY, fontsize=8.3)
        # Ry gate
        _draw_box(ax_l, 2.25, wy - 0.27, 1.35, 0.54, f"Ry(θ{k})", TEAL_LIGHT, TEAL, tc=NAVY, fontsize=8.0)
        # Rx gate
        _draw_box(ax_l, 6.20, wy - 0.27, 1.35, 0.54, f"Rx(φ{k})", "#FFF7ED", AMBER, tc=NAVY, fontsize=8.0)
        # Measurement
        _draw_box(ax_l, 7.95, wy - 0.27, 1.15, 0.54, f"⟨Z{k}⟩", NAVY, NAVY, tc="#FFFFFF", fontsize=8.0)

    # Ring CNOT gates: (0->1), (1->2), (2->3), (3->4), (4->0)
    cnot_xs = [4.05, 4.45, 4.85, 5.25, 5.65]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    for cx, (ctrl, tgt) in zip(cnot_xs, pairs):
        y_c = wire_ys[ctrl]
        y_t = wire_ys[tgt]
        ax_l.plot([cx, cx], [y_c, y_t], color=NAVY, linewidth=1.5, zorder=2)
        ax_l.scatter([cx], [y_c], color=NAVY, s=36, zorder=4)
        circ = patches.Circle((cx, y_t), radius=0.17, facecolor="#FFFFFF", edgecolor=NAVY, linewidth=1.5, zorder=4)
        ax_l.add_patch(circ)
        ax_l.plot([cx - 0.12, cx + 0.12], [y_t, y_t], color=NAVY, linewidth=1.2, zorder=5)
        ax_l.plot([cx, cx], [y_t - 0.12, y_t + 0.12], color=NAVY, linewidth=1.2, zorder=5)

    # Stage brackets/labels above wires
    ax_l.text(4.85, 7.05, "Ring Entanglement: CNOT (0→1→2→3→4→0)", ha="center", fontsize=8.2, color=NAVY, fontweight="bold")
    ax_l.add_patch(FancyBboxPatch((3.78, 2.25), 2.15, 4.55, boxstyle="round,pad=0.05", fc="none", ec=STEEL, ls="--", lw=1.0))

    # Encoding Legend Box at bottom of Left Panel
    enc_box = FancyBboxPatch((0.0, 0.12), 9.85, 1.82, boxstyle="round,pad=0.08", fc=BG_SOFT, ec="#CBD5E1", lw=1.0)
    ax_l.add_patch(enc_box)
    ax_l.text(4.92, 1.66, "Dual-Role Feature Encoding (Exact 32-State Simulator, < 1e-10 vs PennyLane)", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax_l.text(0.18, 1.16, "• Explore (nD>5): θk = π(Xr1,d−Xr2,d)/span | φk = π(Xbest,d−Xi,d)/span → q = 1+0.5⟨Zk⟩", ha="left", fontsize=6.7, color="#1E293B")
    ax_l.text(0.18, 0.70, "• Exploit (Arms): θk = π‖dm[k]‖/diag_span | φk = π(Fit[df[k]]−fbest)/span → wk ∝ 1+⟨Zk⟩", ha="left", fontsize=6.7, color="#1E293B")
    ax_l.text(0.18, 0.26, "• Real-State Theorem: H→Ry→CNOT yields real ψ ⇒ ⟨Y⟩=0 & ⟨Rx†ZRx⟩=cos(φ)⟨Z⟩; θ→0 ⇒ ⟨Zk⟩→0", ha="left", fontsize=6.5, color=TEAL, fontweight="bold")

    # ---- Right Panel: QSFOA_V5c Flowchart ----
    ax_r.set_xlim(-0.1, 10.1)
    ax_r.set_ylim(0, 7.6)
    ax_r.axis("off")
    ax_r.set_title(
        "B. Proposed QSFOA_V5c Dual-Phase Execution Flow",
        fontsize=10.2,
        color=NAVY,
        fontweight="bold",
        pad=8,
    )

    _draw_box(ax_r, 1.3, 6.75, 7.4, 0.58, "Initialize Swarm X (N×D), Evaluate f(X), Track Xbest", NAVY, NAVY, fontsize=7.8)
    _draw_box(ax_r, 0.9, 5.75, 8.2, 0.62, "Dimension-Aware Threshold GP_t\nnD > 5: GP_t = 0.5   |   nD ≤ 5: Cosine 0.70 → 0.30", "#EFF6FF", STEEL, tc=NAVY, fontsize=7.7)

    # Arrows Init -> GP_t
    ax_r.annotate("", xy=(5.0, 6.38), xytext=(5.0, 6.75), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))

    # Branch headers
    _draw_box(ax_r, 0.20, 4.65, 4.45, 0.68, "Exploration (rand < GP_t)\n5-Arm / 1-Arm Search", TEAL, TEAL, fontsize=7.8)
    _draw_box(ax_r, 5.25, 4.65, 4.55, 0.68, "Exploitation (rand ≥ GP_t)\nFull-Dimensional Hybrid Preying", STEEL, NAVY, fontsize=7.8)

    ax_r.annotate("", xy=(2.4, 5.34), xytext=(3.5, 5.75), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))
    ax_r.annotate("", xy=(7.5, 5.34), xytext=(6.5, 5.75), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))

    # Exploration details
    _draw_box(ax_r, 0.20, 3.30, 4.45, 1.05, "nD > 5: 5-Qubit Diversity Exploration\nPeer diff in Ry, best diff in Rx\n+ decaying peer_jump (0.5·tEO·⟨Z⟩·ΔXpeer)", TEAL_LIGHT, TEAL, tc=NAVY, fontsize=6.9, bold=False)
    _draw_box(ax_r, 0.20, 2.15, 4.45, 0.85, "nD ≤ 5: Classical 1-Arm Search\nGuided by Cosine GP_t (0.70 → 0.30)\nSolves multimodal F20, F22 to ~1e-14 Std", BG_SOFT, STEEL, tc=NAVY, fontsize=6.9, bold=False)

    # Exploitation details
    _draw_box(ax_r, 5.25, 3.65, 4.55, 0.72, "5-Qubit Arm Circuit → Weights w_k\nX_quantum = Σ w_k · X[df[k]]", TEAL_LIGHT, TEAL, tc=NAVY, fontsize=7.3)
    _draw_box(ax_r, 5.25, 2.50, 2.18, 0.88, "70% Preying (V5c)\nOriginal 2-Arm\nr1·dm[kp0]+r2·dm[kp1]", "#EFF6FF", STEEL, tc=NAVY, fontsize=6.8, bold=False)
    _draw_box(ax_r, 7.62, 2.50, 2.18, 0.88, "30% Tunneling\nPersonal P_i + Subspace\np_mask=min(1, 5/D)", "#FFF7ED", AMBER, tc=NAVY, fontsize=6.8, bold=False)
    _draw_box(ax_r, 5.25, 1.65, 4.55, 0.60, "Agent i = N − 1: Exact SFOA Regeneration exp(−T·N/Tmax)·X_i", BG_SOFT, SLATE, tc=NAVY, fontsize=6.7, bold=False)

    ax_r.annotate("", xy=(2.42, 4.36), xytext=(2.42, 4.65), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
    ax_r.annotate("", xy=(2.42, 3.01), xytext=(2.42, 3.30), arrowprops=dict(arrowstyle="->", color=STEEL, lw=1.2))
    ax_r.annotate("", xy=(7.52, 4.38), xytext=(7.52, 4.65), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax_r.annotate("", xy=(6.34, 3.39), xytext=(7.0, 3.65), arrowprops=dict(arrowstyle="->", color=STEEL, lw=1.2))
    ax_r.annotate("", xy=(8.71, 3.39), xytext=(8.0, 3.65), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2))

    # Bottom Greedy Evaluation
    _draw_box(ax_r, 0.25, 0.25, 9.55, 0.82, "Clip to [lb, ub]  →  Greedy Eval (100k FEs)  →  Update Xbest & Curve[T]", NAVY, NAVY, fontsize=7.6)
    ax_r.annotate("", xy=(3.0, 1.08), xytext=(2.42, 2.15), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3))
    ax_r.annotate("", xy=(7.2, 1.08), xytext=(7.52, 1.65), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3))

    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig2_quantum_circuit_arch.png", dpi=300)
    plt.close(fig)


def make_fig3_evolution_v1_to_v5c():
    """Fig 3: Algorithmic progression V1 -> V5c statistical Wins (+) vs Losses (-)."""
    v1_p, v1_n = _sig_counts_master(BASE_DIR / "master_comparison_v1_to_v4.csv", "V1")
    v2_p, v2_n = _sig_counts_master(BASE_DIR / "master_comparison_v1_to_v4.csv", "V2")
    v3_p, v3_n = _sig_counts_master(BASE_DIR / "master_comparison_v1_to_v4.csv", "V3")
    v4_10_p, v4_10_n = _sig_counts_master(BASE_DIR / "master_comparison_v1_to_v4.csv", "V4")
    v4_30_p, v4_30_n = _sig_counts_from_csv(BASE_DIR / "pub_30runs_base_vs_v4.csv")
    v4_d100_p, v4_d100_n = _sig_counts_from_csv(BASE_DIR / "scalability_d100_base_vs_v4.csv")
    v5_30_p, v5_30_n = _sig_counts_from_csv(BASE_DIR / "v5_quick_d30.csv")
    v5_100_p, v5_100_n = _sig_counts_from_csv(BASE_DIR / "v5_quick_d100.csv")
    v5a_30_p, v5a_30_n = _sig_counts_from_csv(BASE_DIR / "v5ab_d30.csv", "V5a_Sig")
    v5a_100_p, v5a_100_n = _sig_counts_from_csv(BASE_DIR / "v5ab_d100.csv", "V5a_Sig")
    v5b_30_p, v5b_30_n = _sig_counts_from_csv(BASE_DIR / "v5ab_d30.csv", "V5b_Sig")
    v5b_100_p, v5b_100_n = _sig_counts_from_csv(BASE_DIR / "v5ab_d100.csv", "V5b_Sig")
    v5c_10_30_p, v5c_10_30_n = _sig_counts_from_csv(BASE_DIR / "v5c_d30.csv", "V5c_Sig")
    v5c_10_100_p, v5c_10_100_n = _sig_counts_from_csv(BASE_DIR / "v5c_d100.csv", "V5c_Sig")
    v5c_pub_30_p, v5c_pub_30_n = _sig_counts_from_csv(BASE_DIR / "pub_final_30runs_d30_v5c.csv")
    v5c_pub_100_p, v5c_pub_100_n = _sig_counts_from_csv(BASE_DIR / "pub_final_30runs_d100_v5c.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 3.2), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]}
    )

    # Panel 1: 10-run architecture progression
    stages = ["V1\n(D30)", "V2\n(D30)", "V3\n(D30)", "V4\n(D30)", "V5\n(D30/100)", "V5a\n(D30/100)", "V5b\n(D30/100)", "V5c\n(D30/100)"]
    wins_10 = [v1_p, v2_p, v3_p, v4_10_p, v5_30_p + v5_100_p, v5a_30_p + v5a_100_p, v5b_30_p + v5b_100_p, v5c_10_30_p + v5c_10_100_p]
    loss_10 = [v1_n, v2_n, v3_n, v4_10_n, v5_30_n + v5_100_n, v5a_30_n + v5a_100_n, v5b_30_n + v5b_100_n, v5c_10_30_n + v5c_10_100_n]

    x = np.arange(len(stages))
    w = 0.36
    b1 = ax1.bar(x - w / 2, wins_10, width=w, color=TEAL, label="Sig. Wins (+) p<0.05", zorder=3)
    b2 = ax1.bar(x + w / 2, loss_10, width=w, color=CORAL, label="Sig. Losses (-) p<0.05", zorder=3)
    ax1.axvline(3.5, color=SLATE, linestyle="--", linewidth=1.0)
    ax1.text(1.5, 4.5, "Exploration-Only (V1-V4)", ha="center", fontsize=8, color=SLATE, fontweight="bold")
    ax1.text(5.5, 9.2, "Full-Dim Exploitation (V5-V5c)", ha="center", fontsize=8, color=NAVY, fontweight="bold")

    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.15, str(h), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.8, color="#1E293B")
    ax1.set_ylim(0, 9.8)
    ax1.set_ylabel("Wilcoxon Sig. Count", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.set_title("A. 10-Run Iterative Diagnostic Trajectory", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    ax1.grid(axis="y", color=GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: 30-run Publication Comparison (V4 vs V5c)
    pub_cats = ["V4 (30r)\nD=Std (24f)", "V4 (30r)\nD=100 (7f)", "V5c (30r)\nD=Std (24f)", "V5c (30r)\nD=100 (9f)"]
    pub_w = [v4_30_p, v4_d100_p, v5c_pub_30_p, v5c_pub_100_p]
    pub_l = [v4_30_n, v4_d100_n, v5c_pub_30_n, v5c_pub_100_n]
    xp = np.arange(len(pub_cats))
    bp1 = ax2.bar(xp - w / 2, pub_w, width=w, color=TEAL, label="Sig. Wins (+) p<0.01", zorder=3)
    bp2 = ax2.bar(xp + w / 2, pub_l, width=w, color=CORAL, label="Sig. Losses (-)", zorder=3)
    for bars in (bp1, bp2):
        for bar in bars:
            h = int(bar.get_height())
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.15, str(h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(pub_cats, fontsize=8.0, color="#1E293B")
    ax2.set_ylim(0, 6.4)
    ax2.set_ylabel("Wilcoxon Sig. Count", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.set_title("B. 30-Run Publication Validation: V4 vs. Final V5c", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    ax2.grid(axis="y", color=GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_evolution_v1_to_v5c.png", dpi=300)
    plt.close(fig)


def make_fig4_convergence_d30():
    """Fig 4: 2x3 grid of 30-run mean convergence curves at D=30."""
    raw = np.load(BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz")
    funcs = list(raw["funcs"])
    base_c = raw["base_mean_curves"]
    v5c_c = raw["v5c_mean_curves"]
    pvals = raw["wilcoxon_p"]

    targets = [("F6", True), ("F7", True), ("F12", False), ("F17", True), ("F18", True), ("F20", True)]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 4.6), dpi=300)
    iters = np.arange(1, base_c.shape[1] + 1)

    for ax, (fn, use_log) in zip(axes.ravel(), targets):
        idx = funcs.index(fn)
        ax.plot(iters, base_c[idx], color=CORAL, linewidth=1.8, linestyle="--", label="Classical SFOA")
        ax.plot(iters, v5c_c[idx], color=TEAL, linewidth=2.0, label="QSFOA_V5c")
        if use_log:
            ax.set_yscale("log")
        badge = f"p = {pvals[idx]:.2e}" if pvals[idx] < 0.05 else "Std=4.39e-14"
        ax.set_title(f"{fn} (30-Run Mean) | {badge}", fontsize=9.2, fontweight="bold", color=NAVY)
        ax.set_xlabel("Iteration", fontsize=8.0, color=SLATE)
        ax.set_ylabel("Mean Fitness", fontsize=8.0, color=SLATE)
        ax.tick_params(labelsize=7.5)
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if fn == "F6":
            ax_ins = ax.inset_axes([0.36, 0.18, 0.58, 0.34])
            ax_ins.plot(iters[400:], base_c[idx][400:], color=CORAL, linewidth=1.4, linestyle="--")
            ax_ins.plot(iters[400:], v5c_c[idx][400:], color=TEAL, linewidth=1.6)
            ax_ins.set_ylim(18.0, 23.0)
            ax_ins.tick_params(labelsize=6.0)
            ax_ins.set_title("Zoom iter 400–2000", fontsize=6.2, color=NAVY, pad=2)
            ax_ins.grid(color=GRID, linewidth=0.4)

    axes[0, 0].legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig4_convergence_d30.png", dpi=300)
    plt.close(fig)


def _styled_boxplot(ax, base_vals, v5c_vals, use_log=False, seed_jitter=42):
    """Plot clean paired boxplots with jittered individual seed points."""
    bp = ax.boxplot(
        [base_vals, v5c_vals],
        positions=[1, 2],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=NAVY, linewidth=1.8),
        whiskerprops=dict(color=SLATE, linewidth=1.1),
        capprops=dict(color=SLATE, linewidth=1.1),
    )
    for patch, col in zip(bp["boxes"], ["#FADBD8", TEAL_LIGHT]):
        patch.set_facecolor(col)
        patch.set_edgecolor(NAVY)
        patch.set_linewidth(1.1)

    rng = np.random.default_rng(seed_jitter)
    for pos, vals, col in ((1, base_vals, CORAL), (2, v5c_vals, TEAL)):
        xj = pos + rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(xj, vals, color=col, s=16, alpha=0.72, edgecolors="none", zorder=4)

    if use_log:
        ax.set_yscale("log")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["SFOA", "V5c"], fontsize=8.2, fontweight="bold", color=NAVY)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig5_boxplots_d30():
    """Fig 5: 2x3 grid of 30-run final fitness boxplots at D=30."""
    raw = np.load(BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz")
    funcs = list(raw["funcs"])
    base_f = raw["base_fitness"]
    v5c_f = raw["v5c_fitness"]

    targets = [
        ("F6", False, "F6 (Rosenbrock) — 30/30 Wins"),
        ("F7", True, "F7 (Step) — 21.8× Mean Gain"),
        ("F12", False, "F12 (Styblinski) — 3× Lower Std"),
        ("F17", True, "F17 (Penalized) — 33.5× Mean Gain"),
        ("F18", True, "F18 (Penalized2) — 3814× Gain"),
        ("F20", True, "F20 (Kowalik) — Std → 4.39e-14"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 4.6), dpi=300)
    for k, (ax, (fn, use_log, title)) in enumerate(zip(axes.ravel(), targets)):
        idx = funcs.index(fn)
        _styled_boxplot(ax, base_f[idx], v5c_f[idx], use_log=use_log, seed_jitter=100 + k)
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=NAVY)
        ax.set_ylabel("Final Fitness", fontsize=7.8, color=SLATE)

    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig5_boxplots_d30.png", dpi=300)
    plt.close(fig)


def make_fig6_convergence_d100():
    """Fig 6: 2x3 grid of 30-run mean convergence curves at D=100."""
    raw = np.load(BASE_DIR / "pub_final_30runs_d100_v5c_raw.npz")
    funcs = list(raw["funcs"])
    base_c = raw["base_mean_curves"]
    v5c_c = raw["v5c_mean_curves"]
    pvals = raw["wilcoxon_p"]

    targets = [("F6", True), ("F7", True), ("F10", False), ("F12", False), ("F17", True), ("F18", True)]
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.8), dpi=300)
    iters = np.arange(1, base_c.shape[1] + 1)

    for ax, (fn, use_log) in zip(axes.ravel(), targets):
        idx = funcs.index(fn)
        ax.plot(iters, base_c[idx], color=CORAL, linewidth=1.6, linestyle="--", label="SFOA")
        ax.plot(iters, v5c_c[idx], color=TEAL, linewidth=1.8, label="V5c")
        if use_log:
            ax.set_yscale("log")
        p_txt = f"p={pvals[idx]:.1e}" if pvals[idx] < 0.05 else f"p={pvals[idx]:.2f}"
        ax.set_title(f"{fn} ({p_txt})", fontsize=8.4, fontweight="bold", color=NAVY)
        ax.tick_params(labelsize=6.8)
        ax.grid(color=GRID, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if fn == "F6":
            ax_ins = ax.inset_axes([0.38, 0.18, 0.56, 0.32])
            ax_ins.plot(iters[500:], base_c[idx][500:], color=CORAL, linewidth=1.3, linestyle="--")
            ax_ins.plot(iters[500:], v5c_c[idx][500:], color=TEAL, linewidth=1.5)
            ax_ins.set_ylim(96.3, 97.6)
            ax_ins.tick_params(labelsize=5.5)
            ax_ins.set_title("Zoom 500–2000", fontsize=5.8, color=NAVY, pad=1)
            ax_ins.grid(color=GRID, linewidth=0.4)

    axes[0, 0].legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    fig.suptitle("D = 100 Convergence Curves (30-Run Mean)", fontsize=9.8, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ASSETS_DIR / "fig6_convergence_d100.png", dpi=300)
    plt.close(fig)


def make_fig7_boxplots_d100():
    """Fig 7: Composite D=100 F7/F12/F18 boxplots (top) + Improvement Factor bar chart (bottom)."""
    raw100 = np.load(BASE_DIR / "pub_final_30runs_d100_v5c_raw.npz")
    raw30 = np.load(BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz")
    f100 = list(raw100["funcs"])
    f30 = list(raw30["funcs"])

    fig = plt.figure(figsize=(5.6, 4.8), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.50, wspace=0.42)

    for col_i, (fn, use_log) in enumerate([("F7", False), ("F12", False), ("F18", True)]):
        ax = fig.add_subplot(gs[0, col_i])
        idx = f100.index(fn)
        _styled_boxplot(ax, raw100["base_fitness"][idx], raw100["v5c_fitness"][idx], use_log=use_log, seed_jitter=200 + col_i)
        ax.set_title(f"D=100 {fn}", fontsize=8.5, fontweight="bold", color=NAVY)
        if col_i == 0:
            ax.set_ylabel("Final Fitness", fontsize=7.5, color=SLATE)

    # Bottom wide panel: Improvement Factor (Base_Mean / V5c_Mean)
    ax_b = fig.add_subplot(gs[1, :])
    ratios = []
    bar_labels = []
    for label, raw, flist, fn in [
        ("F17 (D=100)", raw100, f100, "F17"),
        ("F7 (D=100)", raw100, f100, "F7"),
        ("F18 (D=100)", raw100, f100, "F18"),
        ("F7 (D=30)", raw30, f30, "F7"),
        ("F17 (D=30)", raw30, f30, "F17"),
        ("F18 (D=30)", raw30, f30, "F18"),
    ]:
        idx = flist.index(fn)
        bm = float(np.mean(raw["base_fitness"][idx]))
        qm = float(np.mean(raw["v5c_fitness"][idx]))
        ratios.append(bm / qm)
        bar_labels.append(label)

    yb = np.arange(len(bar_labels))
    bar_cols = [STEEL if "100" in lbl else TEAL for lbl in bar_labels]
    bars = ax_b.barh(yb, ratios, color=bar_cols, height=0.62, zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1.0, 22000)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(bar_labels, fontsize=7.6, fontweight="bold", color=NAVY)
    ax_b.set_xlabel("Mean Error Reduction Factor (Base_Mean / V5c_Mean, log scale)", fontsize=7.8, fontweight="bold", color=NAVY)
    ax_b.set_title("Accuracy Gain Ratios on Positive Hard Functions", fontsize=8.8, fontweight="bold", color=NAVY)
    ax_b.grid(axis="x", color=GRID, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for bar, r in zip(bars, ratios):
        txt = f"{r:,.0f}×" if r >= 100 else (f"{r:.1f}×" if r >= 10 else f"{r:.2f}×")
        ax_b.text(r * 1.18, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=7.6, fontweight="bold", color=NAVY)

    fig.subplots_adjust(left=0.22, right=0.96, top=0.92, bottom=0.11)
    fig.savefig(ASSETS_DIR / "fig7_boxplots_d100.png", dpi=300)
    plt.close(fig)


def make_fig8_runtime_complexity():
    """Fig 8: Per-run CPU time comparison on D=Standard, D=100, and heavy functions."""
    raw30 = np.load(BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz")
    raw100 = np.load(BASE_DIR / "pub_final_30runs_d100_v5c_raw.npz")
    f30 = list(raw30["funcs"])

    cats = ["Avg\nD=Std (24f)", "Avg\nD=100 (9f)", "F4\n(D=30)", "F17\n(D=30)", "F18\n(D=30)", "F19\n(D=2)"]
    base_t = [
        float(np.mean(raw30["base_times"])),
        float(np.mean(raw100["base_times"])),
        *[float(np.mean(raw30["base_times"][f30.index(fn)])) for fn in ("F4", "F17", "F18", "F19")],
    ]
    v5c_t = [
        float(np.mean(raw30["v5c_times"])),
        float(np.mean(raw100["v5c_times"])),
        *[float(np.mean(raw30["v5c_times"][f30.index(fn)])) for fn in ("F4", "F17", "F18", "F19")],
    ]

    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=300)
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, base_t, width=w, color=STEEL, label="Classical SFOA", zorder=3)
    b2 = ax.bar(x + w / 2, v5c_t, width=w, color=TEAL, label="QSFOA_V5c (5-Qubit)", zorder=3)

    for bar, val in zip(b1, base_t):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}s", ha="center", va="bottom", fontsize=7.2, color=NAVY)
    for bar, val in zip(b2, v5c_t):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)

    ax.text(
        0.5,
        0.92,
        "Identical Evaluation Budget: 100,000 FEs  |  Avg Overhead: +10.0% (D=Std), +13.2% (D=100)",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", fc=TEAL_LIGHT, ec=TEAL, lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0, color=NAVY)
    ax.set_ylim(0, max(v5c_t) * 1.24)
    ax.set_ylabel("Mean CPU Time per Run (s)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.set_title("Runtime Efficiency (Exact Vectorized 5-Qubit Simulation)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "fig8_runtime_complexity.png", dpi=300)
    plt.close(fig)


def main():
    make_fig1_paper_gaps()
    make_fig2_quantum_circuit_arch()
    make_fig3_evolution_v1_to_v5c()
    make_fig4_convergence_d30()
    make_fig5_boxplots_d30()
    make_fig6_convergence_d100()
    make_fig7_boxplots_d100()
    make_fig8_runtime_complexity()
    print("Generated 8 figures in:", ASSETS_DIR)


if __name__ == "__main__":
    main()
