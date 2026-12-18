"""Generate Publication Vector Schematic Figure (fig0_qsfoa_architecture.pdf/.png) inside paper/figures/."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

from qsfoa.paths import PAPER_FIGURES_DIR

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _draw_box(ax, cx, cy, w, h, text, fc="#F8FAFC", ec="#334155", lw=1.1,
              fontsize=7.8, fontweight="normal", text_color="#0F172A", zorder=4):
    """Draw a rounded rectangle node centered at (cx, cy)."""
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=text_color,
        zorder=zorder + 1,
    )


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.1, rad=0.0, ls="-"):
    """Draw a clean directional arrow between two points."""
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(arr)


def _draw_cnot(ax, x, y_ctrl, y_targ, color="#1F77B4", lw=1.25):
    """Draw a vertical CNOT gate between control y_ctrl and target y_targ."""
    ax.plot([x, x], [y_ctrl, y_targ], color=color, lw=lw, zorder=4)
    ctrl = Circle((x, y_ctrl), 0.011, facecolor=color, edgecolor=color, zorder=5)
    ax.add_patch(ctrl)
    r = 0.022
    targ = Circle((x, y_targ), r, facecolor="white", edgecolor=color, lw=lw, zorder=5)
    ax.add_patch(targ)
    ax.plot([x - r * 0.75, x + r * 0.75], [y_targ, y_targ], color=color, lw=lw, zorder=6)
    ax.plot([x, x], [y_targ - r * 0.75, y_targ + r * 0.75], color=color, lw=lw, zorder=6)


def _draw_meter(ax, cx, cy, w=0.068, h=0.066):
    """Draw a standard quantum measurement icon box."""
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor="#FFF7ED",
        edgecolor="#C2410C",
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(box)
    arc = Arc((cx, cy - 0.012), w * 0.65, h * 0.65, theta1=15, theta2=165, color="#9A3412", lw=1.0, zorder=5)
    ax.add_patch(arc)
    ax.plot([cx, cx + w * 0.22], [cy - 0.012, cy + h * 0.25], color="#9A3412", lw=1.0, zorder=5)


def make_fig0_architecture():
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Five-Qubit Ring-Entangled PQC Q(theta, phi)
    # ------------------------------------------------------------------
    ax = ax_l
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title(
        r"(a) Five-Qubit Ring-Entangled PQC $\mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\phi})$",
        fontsize=10.2,
        fontweight="bold",
        pad=6,
    )

    ys = np.linspace(0.80, 0.28, 5)  # q0 .. q4
    x_wire_0, x_wire_1 = 0.09, 0.85

    # Stage brackets / subtle vertical shading
    stage_bg = FancyBboxPatch(
        (0.325, 0.21), 0.26, 0.65,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8, ls="--", zorder=1
    )
    ax.add_patch(stage_bg)
    ax.text(0.455, 0.875, r"Ring Entangler $U_{\mathrm{ring}}$", ha="center", va="bottom",
            fontsize=7.6, color="#1E40AF", fontweight="bold")

    for k, y in enumerate(ys):
        ax.plot([x_wire_0, x_wire_1], [y, y], color="#475569", lw=1.05, zorder=2)
        ax.text(0.045, y, rf"$q_{k}\,|0\rangle$", ha="center", va="center", fontsize=8.3, color="#0F172A")

        # Hadamard H
        _draw_box(ax, 0.145, y, 0.052, 0.062, r"$H$", fc="#F1F5F9", ec="#334155", lw=1.0, fontsize=8.0, fontweight="bold")
        # Ry(theta_k)
        _draw_box(ax, 0.245, y, 0.088, 0.062, rf"$R_y(\theta_{k})$", fc="#FEF2F2", ec="#D62728", lw=1.0, fontsize=7.6, text_color="#991B1B")
        # Rx(phi_k)
        _draw_box(ax, 0.665, y, 0.088, 0.062, rf"$R_x(\phi_{k})$", fc="#F0FDF4", ec="#15803D", lw=1.0, fontsize=7.6, text_color="#166534")
        # Measurement Z_k
        _draw_meter(ax, 0.785, y)
        ax.text(0.875, y, rf"$z_{k}=\langle Z_{k}\rangle$", ha="left", va="center", fontsize=8.0, color="#9A3412", fontweight="bold")

    # Ring CNOTs: 0->1, 1->2, 2->3, 3->4, 4->0
    cnot_xs = [0.365, 0.410, 0.455, 0.500, 0.550]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    for xc, (c_idx, t_idx) in zip(cnot_xs, pairs):
        col = "#B91C1C" if c_idx == 4 else "#1F77B4"
        _draw_cnot(ax, xc, ys[c_idx], ys[t_idx], color=col, lw=1.2)

    # Layer labels along top
    ax.text(0.145, 0.875, "Superpos.", ha="center", va="bottom", fontsize=7.4, color="#334155")
    ax.text(0.245, 0.875, "Data Enc.", ha="center", va="bottom", fontsize=7.4, color="#991B1B")
    ax.text(0.665, 0.875, "Phase Mod.", ha="center", va="bottom", fontsize=7.4, color="#166534")
    ax.text(0.785, 0.875, "Pauli-Z", ha="center", va="bottom", fontsize=7.4, color="#9A3412")

    # Analytical summary callout box at bottom of Panel (a)
    info_text = (
        r"Exact $2^5 = 32$-amplitude real statevector ($O(1)$ in $D$); verified $< 10^{-10}$ vs. PennyLane." "\n"
        r"Closed-form readout: $z_k = \cos(\phi_k)\langle\psi_{\mathrm{ent}}|Z_k|\psi_{\mathrm{ent}}\rangle \in [-1,1]$;"
        r" self-annealing: $\boldsymbol{\theta}\to\mathbf{0}\Rightarrow z_k\to 0$."
    )
    _draw_box(ax, 0.50, 0.10, 0.94, 0.145, info_text, fc="#F8FAFC", ec="#94A3B8", lw=0.95, fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel (b): Q-SFOA Search Workflow
    # ------------------------------------------------------------------
    ax = ax_r
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(b) Q-SFOA Optimization Workflow (Fixed Budget Parity)", fontsize=10.2, fontweight="bold", pad=6)

    # Top: Initialization & GP(t)
    _draw_box(
        ax, 0.52, 0.925, 0.84, 0.082,
        r"Initialize swarm $\mathbf{X}_i \in [\mathbf{l},\mathbf{u}]$ ($i=1\dots N$), evaluate $f(\mathbf{X}_i)$, set $(\mathbf{X}_{\mathrm{best}}, f_{\mathrm{best}}),\ t\leftarrow 1$",
        fc="#F1F5F9", ec="#334155", lw=1.05, fontsize=7.45, fontweight="bold"
    )
    _draw_box(
        ax, 0.52, 0.790, 0.76, 0.088,
        "Dimension-Aware Phase Switch $G_P(t)$:  $r_{\\mathrm{phase}} < G_P(t)$?\n"
        "$D > 5:\\ G_P(t)=0.5$   |   $D \\leq 5:\\ G_P(t)$ cosine-annealed $0.70 \\to 0.30$",
        fc="#FEF9C3", ec="#A16207", lw=1.05, fontsize=7.35
    )
    _arrow(ax, 0.52, 0.872, 0.52, 0.846)

    # Left Branch: Exploration
    _draw_box(
        ax, 0.275, 0.535, 0.415, 0.215,
        "Quantum-Modulated Exploration\n"
        "• $D > 5$: sample 5 dims & peers $r_1 \\neq r_2 \\neq i$\n"
        "  encode $(\\Delta^{\\mathrm{peer}},\\Delta^{\\mathrm{best}})$ into $\\mathcal{Q}(\\boldsymbol{\\theta}_i,\\boldsymbol{\\phi}_i)$\n"
        "  $q_{i,k}=1+0.5z_{i,k}$, jump $0.5E_t z_{i,k}\\Delta^{\\mathrm{peer}}_{i,k}$\n"
        "• $D \\leq 5$: classical Eq. (3) update\n"
        "• OOB coordinate revert + box clip",
        fc="#EFF6FF", ec="#1D4ED8", lw=1.05, fontsize=7.05
    )

    # Right Branch: Exploitation
    _draw_box(
        ax, 0.765, 0.535, 0.445, 0.215,
        "Entangled Guide & Subspace Tunneling\n"
        "• Once/iter: encode 5 arms $(\\|\\mathbf{d}_k\\|_2,\\Delta f_k)$ into $\\mathcal{Q}$\n"
        "  $\\mathbf{X}_{\\mathrm{quantum}}=\\sum w_k \\mathbf{X}_{a_k}$, $\\mathbf{g}=0.5\\mathbf{X}_{\\mathrm{best}}+0.5\\mathbf{X}_{\\mathrm{quantum}}$\n"
        "• $i < N$: 70% classical 2-arm preying\n"
        "  30% Personal-Anchored Tunneling around $\\mathbf{P}_i$\n"
        "  with $\\beta(t):0.70\\to 0.30$ & mask $p_{\\mathrm{mask}}=\\min(1,5/D)$\n"
        "• $i = N$: classical regeneration $\\exp(-tN/T_{\\max})\\mathbf{X}_N$",
        fc="#FEF2F2", ec="#D62728", lw=1.05, fontsize=6.9
    )

    # Arrows from GP(t) to branches
    _arrow(ax, 0.34, 0.734, 0.275, 0.656, color="#1D4ED8")
    ax.text(0.27, 0.698, "Yes (Explore)", ha="right", va="center", fontsize=7.15, color="#1D4ED8", fontweight="bold")
    _arrow(ax, 0.70, 0.734, 0.765, 0.656, color="#D62728")
    ax.text(0.77, 0.698, "No (Exploit)", ha="left", va="center", fontsize=7.15, color="#D62728", fontweight="bold")

    # Merge to Greedy Selection
    _draw_box(
        ax, 0.52, 0.315, 0.80, 0.095,
        "Greedy Per-Agent Selection & Implicit Mean-Best Tracking\n"
        "Evaluate $f(\\tilde{\\mathbf{X}}_i)$ once ($N$ FEs/iter); replace $\\mathbf{X}_i \\leftarrow \\tilde{\\mathbf{X}}_i$ if $f(\\tilde{\\mathbf{X}}_i)<f(\\mathbf{X}_i)$; update $\\mathbf{X}_{\\mathrm{best}}$",
        fc="#F0FDF4", ec="#15803D", lw=1.05, fontsize=7.2
    )
    _arrow(ax, 0.275, 0.415, 0.37, 0.374, color="#1D4ED8")
    _arrow(ax, 0.765, 0.415, 0.67, 0.374, color="#D62728")

    # Termination / Loop
    _draw_box(
        ax, 0.34, 0.145, 0.33, 0.080,
        "Stop criterion: $t \\leq T_{\\max}$?",
        fc="#F8FAFC", ec="#475569", lw=1.0, fontsize=7.45, fontweight="bold"
    )
    _draw_box(
        ax, 0.77, 0.145, 0.36, 0.080,
        "Return $\\mathbf{X}_{\\mathrm{best}}$ (Total FEs $= N(T_{\\max}+1)$)",
        fc="#ECFDF5", ec="#047857", lw=1.1, fontsize=7.35, fontweight="bold", text_color="#065F46"
    )
    _arrow(ax, 0.46, 0.256, 0.34, 0.197)
    _arrow(ax, 0.517, 0.145, 0.578, 0.145)
    ax.text(0.548, 0.162, "No", ha="center", va="bottom", fontsize=7.2, color="#047857", fontweight="bold")

    # Loop-back arrow on far left
    ax.plot([0.163, 0.015, 0.015, 0.128], [0.145, 0.145, 0.790, 0.790], color="#475569", lw=1.05, ls="--", zorder=2)
    _arrow(ax, 0.08, 0.790, 0.128, 0.790, color="#475569", ls="--")
    ax.text(0.024, 0.46, "Yes ($t \\leftarrow t+1$)", rotation=90, ha="left", va="center", fontsize=7.15, color="#334155", fontweight="bold")

    fig.tight_layout(pad=0.6)
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = PAPER_FIGURES_DIR / "fig0_qsfoa_architecture.pdf"
    png_p = PAPER_FIGURES_DIR / "fig0_qsfoa_architecture.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB) | {png_p.name} ({png_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    make_fig0_architecture()
