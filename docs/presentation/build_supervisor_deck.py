"""Build the 17-slide QSFOA Research Progress Supervisor Presentation (.pptx)."""

import csv
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "presentation_assets"
OUT_PPTX = BASE_DIR / "QSFOA_Research_Progress_Supervisor_Deck.pptx"

# Clean Academic Quantum Light Palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_NAVY = RGBColor(0x0F, 0x25, 0x47)
C_STEEL = RGBColor(0x2B, 0x5B, 0x84)
C_TEAL = RGBColor(0x00, 0x89, 0x7B)
C_TEAL_BG = RGBColor(0xE0, 0xF2, 0xF1)
C_CORAL = RGBColor(0xD9, 0x53, 0x4F)
C_CORAL_BG = RGBColor(0xFD, 0xED, 0xEC)
C_AMBER = RGBColor(0xE0, 0x7A, 0x2F)
C_AMBER_BG = RGBColor(0xFF, 0xF7, 0xED)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_BG_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"
TOTAL_SLIDES = 17

# Verified published values from Zhong et al. (2025), Tables 6 and 8
PAPER_T6 = {
    "F6": ("2.16E+01", "6.47E-01"),
    "F7": ("2.13E-05", "1.95E-05"),
    "F8": ("6.12E-04", "6.00E-04"),
    "F10": ("-8090.91", "1125.21"),
    "F12": ("-1088.66", "38.81"),
    "F17": ("6.39E-07", "7.56E-07"),
    "F18": ("3.96E-04", "2.01E-03"),
    "F20": ("3.69E-04", "2.32E-04"),
    "F21": ("-1.0316", "1.74E-14"),
    "F22": ("-10.1532", "6.14E-15"),
}

PAPER_T8_D100 = {
    "F1": ("0", "0"),
    "F6": ("9.86E+01", "1.74E-01"),
    "F7": ("9.09E+00", "1.28E+00"),
    "F8": ("8.97E-04", "8.53E-04"),
    "F10": ("-12913.49", "2343.74"),
    "F12": ("-2885.43", "141.82"),
    "F13": ("0", "0"),
    "F17": ("1.63E-01", "3.37E-02"),
    "F18": ("9.47E+00", "1.04E+00"),
}


def _load_csv_dict(filename):
    with open(BASE_DIR / filename, encoding="utf-8") as f:
        return {r["Func"]: r for r in csv.DictReader(f)}


def _add_rect(slide, left, top, width, height, fill=C_BG_SOFT, border=C_BORDER, border_pt=1.0, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(slide, left, top, width, height, text="", size=12, color=C_TEXT, bold=False, align=PP_ALIGN.LEFT, font_name=FONT_MAIN, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(slide, left, top, width, height, items, size=11.5, space_after=6):
    """items: list of (bold_prefix, body_text, optional_color)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    for i, item in enumerate(items):
        prefix, body = item[0], item[1]
        pcol = item[2] if len(item) > 2 else C_NAVY
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if prefix:
            r1 = p.add_run()
            r1.text = prefix + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = pcol
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(size)
        r2.font.color.rgb = C_TEXT
    return tb


def _add_chrome(slide, slide_num, section_tag, title, subtitle=""):
    """Consistent Academic Quantum Light header and footer chrome."""
    # Top thin navy accent bar
    _add_rect(slide, 0.0, 0.0, 13.333, 0.08, fill=C_NAVY, border=None, rounded=False)
    # Section pill
    pill = _add_rect(slide, 0.45, 0.22, 2.55, 0.28, fill=C_TEAL_BG, border=C_TEAL, border_pt=0.8, rounded=True)
    tf_p = pill.text_frame
    tf_p.margin_left = Inches(0.05)
    tf_p.margin_right = Inches(0.05)
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = tf_p.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = section_tag.upper()
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(8.5)
    r0.font.bold = True
    r0.font.color.rgb = C_TEAL

    # Title & Subtitle
    _add_textbox(slide, 3.12, 0.16, 9.76, 0.42, title, size=20.5, color=C_NAVY, bold=True)
    if subtitle:
        _add_textbox(slide, 0.45, 0.56, 12.43, 0.30, subtitle, size=10.8, color=C_SLATE, bold=False)

    # Divider line
    _add_rect(slide, 0.45, 0.90, 12.43, 0.025, fill=C_TEAL, border=None, rounded=False)

    # Footer
    _add_rect(slide, 0.45, 7.12, 12.43, 0.015, fill=C_BORDER, border=None, rounded=False)
    _add_textbox(
        slide,
        0.45,
        7.16,
        9.2,
        0.26,
        "Quantum-Assisted Starfish Optimization Algorithm (Q-SFOA)  |  Mahmoud Amara  |  github.com/mahmoud-amara/QSFOA-Research",
        size=8.5,
        color=C_SLATE,
    )
    _add_textbox(
        slide,
        10.5,
        7.16,
        2.38,
        0.26,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        size=8.8,
        color=C_NAVY,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def _set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def _style_table(table, col_widths, headers, rows, font_size=9.2, col_aligns=None, highlight_row_fn=None):
    """Populate and style a python-pptx table cleanly."""
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)

    # Header row
    for j, htxt in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.05)
        cell.margin_right = Inches(0.05)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = col_aligns[j] if col_aligns else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Data rows
    for i, row in enumerate(rows, start=1):
        row_bg = C_WHITE if i % 2 == 1 else C_BG_SOFT
        row_bold = False
        custom_bg = highlight_row_fn(i - 1, row) if highlight_row_fn else None
        if custom_bg is not None:
            row_bg, row_bold = custom_bg

        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = col_aligns[j] if col_aligns else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = row_bold or (j == 0)
            r.font.color.rgb = C_NAVY if (j == 0 or row_bold) else C_TEXT


def _card(slide, left, top, width, height, title, items, accent=C_TEAL, bg=C_BG_SOFT, item_size=10.5):
    _add_rect(slide, left, top, width, height, fill=bg, border=C_BORDER, border_pt=1.0)
    _add_rect(slide, left, top, 0.08, height, fill=accent, border=None, rounded=False)
    _add_textbox(slide, left + 0.16, top + 0.08, width - 0.24, 0.34, title, size=12.0, color=C_NAVY, bold=True)
    _add_bullets(slide, left + 0.14, top + 0.42, width - 0.22, height - 0.48, items, size=item_size, space_after=4)


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    master_v14 = _load_csv_dict("master_comparison_v1_to_v4.csv")
    v4_p30 = _load_csv_dict("pub_30runs_base_vs_v4.csv")
    v4_d100 = _load_csv_dict("scalability_d100_base_vs_v4.csv")
    v5_30 = _load_csv_dict("v5_quick_d30.csv")
    v5_100 = _load_csv_dict("v5_quick_d100.csv")
    v5ab_30 = _load_csv_dict("v5ab_d30.csv")
    v5ab_100 = _load_csv_dict("v5ab_d100.csv")
    v5c_10_30 = _load_csv_dict("v5c_d30.csv")
    v5c_10_100 = _load_csv_dict("v5c_d100.csv")
    pub30 = _load_csv_dict("pub_final_30runs_d30_v5c.csv")
    pub100 = _load_csv_dict("pub_final_30runs_d100_v5c.csv")

    raw30 = np.load(BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz")
    raw100 = np.load(BASE_DIR / "pub_final_30runs_d100_v5c_raw.npz")

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _add_rect(s1, 0.0, 0.0, 13.333, 0.16, fill=C_NAVY, border=None, rounded=False)
    _add_rect(s1, 0.0, 0.16, 13.333, 0.05, fill=C_TEAL, border=None, rounded=False)
    _add_rect(s1, 0.55, 0.52, 4.1, 0.34, fill=C_TEAL_BG, border=C_TEAL, border_pt=1.0)
    _add_textbox(s1, 0.60, 0.54, 4.0, 0.30, "SUPERVISOR RESEARCH PROGRESS BRIEFING", size=10.0, color=C_TEAL, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_textbox(
        s1,
        0.55,
        1.05,
        12.2,
        1.35,
        "Quantum-Assisted Starfish Optimization\nAlgorithm (Q-SFOA)",
        size=34,
        color=C_NAVY,
        bold=True,
    )
    _add_textbox(
        s1,
        0.55,
        2.55,
        11.8,
        0.75,
        "Hybrid 5-Qubit Ring-Entangled Circuit & Personal-Anchored Subspace Tunneling:\nOvercoming Classical SFOA Bottlenecks on Multimodal and High-Dimensional Landscapes",
        size=15,
        color=C_STEEL,
        bold=False,
    )

    # Metadata Card
    _add_rect(s1, 0.55, 3.60, 12.23, 1.55, fill=C_BG_SOFT, border=C_BORDER, border_pt=1.0)
    _add_rect(s1, 0.55, 3.60, 0.10, 1.55, fill=C_NAVY, border=None, rounded=False)
    _add_bullets(
        s1,
        0.82,
        3.72,
        5.8,
        1.35,
        [
            ("Researcher:", "Mahmoud Amara", C_NAVY),
            ("Supervisor:", "[Supervisor Name / Title]", C_NAVY),
            ("Affiliation:", "[University / Department / Lab]", C_NAVY),
        ],
        size=12.5,
        space_after=8,
    )
    _add_bullets(
        s1,
        6.75,
        3.72,
        5.85,
        1.35,
        [
            ("Date:", "December 2026  (Phase 1 Completed)", C_NAVY),
            ("Baseline Paper:", "Zhong et al., Neural Comput. Appl. 37 (2025)", C_NAVY),
            ("Repository:", "github.com/mahmoud-amara/QSFOA-Research", C_TEAL),
        ],
        size=12.0,
        space_after=8,
    )

    # 4 KPI Cards
    kpis = [
        ("5 (+) / 0 (−)", "D = Standard (24 Funcs, 30 Runs)\np = 1.86e-9 on F6, F7, F12, F17, F18", C_TEAL, C_TEAL_BG),
        ("5 (+) / 0 (−)", "D = 100 Scalability (9 Funcs, 30 Runs)\np ≤ 4.03e-3 on F6, F7, F12, F17, F18", C_STEEL, C_BLUE_BG),
        ("3,814× Gain", "F18 Penalized2 Mean Error Drop\n2.25e-03 → 5.90e-07 (30/30 Seeds)", C_NAVY, C_BG_SOFT),
        ("100,000 FEs", "Exact Same Evaluation Budget\nZero Extra FEs (+10–13% CPU Time)", C_AMBER, C_AMBER_BG),
    ]
    for idx, (big, desc, col, bg) in enumerate(kpis):
        x0 = 0.55 + idx * 3.12
        _add_rect(s1, x0, 5.45, 2.90, 1.48, fill=bg, border=col, border_pt=1.2)
        _add_textbox(s1, x0 + 0.12, 5.56, 2.66, 0.50, big, size=20.0, color=col, bold=True, align=PP_ALIGN.CENTER)
        _add_textbox(s1, x0 + 0.10, 6.08, 2.70, 0.78, desc, size=9.8, color=C_TEXT, align=PP_ALIGN.CENTER)

    _add_textbox(
        s1,
        0.55,
        7.08,
        12.23,
        0.28,
        "Note: Edit [Supervisor Name] and [University / Department] placeholders before your meeting.",
        size=8.8,
        color=C_SLATE,
        align=PP_ALIGN.CENTER,
    )
    _set_notes(
        s1,
        "Good morning/afternoon. Today I am presenting our research progress on enhancing the Starfish Optimization Algorithm (SFOA, Zhong et al., 2025) through Quantum-Assisted Hybridization (QSFOA_V5c). "
        "We systematically diagnosed the mathematical bottlenecks of classical SFOA, designed and ablated eight incremental quantum-enhanced variants (V1 through V5c), and completed Phase 1 of our 30-run publication benchmark at both standard dimensions (F1-F24) and D=100 scalability. "
        "Across both benchmark suites, our final QSFOA_V5c achieves 5 statistically significant wins at alpha=0.01 with zero significant losses under the exact same 100,000-FE budget.",
    )

    # =========================================================================
    # SLIDE 2: Executive Summary & Core Contributions
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_chrome(
        s2,
        2,
        "Executive Summary",
        "Research Motivation, Proposed Contribution & Headline Validation",
        "Bridging SFOA's theoretical gaps without increasing function evaluations or breaking zero-optimum convergence",
    )

    _card(
        s2,
        0.45,
        1.10,
        6.08,
        2.82,
        "1. Motivation & Identified SFOA Gaps",
        [
            ("Paper Evidence:", "Zhong et al. (2025) Table 10 shows SFOA trails on coupled/non-zero functions: F7 (47%), F10 (52%), F21 (55%), F8 (58%), F12 (59%), F18 (67%), F6 (68%)."),
            ("Structural Cause:", "Independent coordinate updates in Exploration, discarding 3 of 5 constructed arms in Exploitation, fixed GP=0.5 for D≤5, and 5/D coordinate dilution at D=100."),
        ],
        accent=C_CORAL,
        bg=C_CORAL_BG,
        item_size=10.8,
    )
    _card(
        s2,
        6.80,
        1.10,
        6.08,
        2.82,
        "2. Proposed Architecture (QSFOA_V5c)",
        [
            ("5-Qubit Exploration (D > 5):", "Ring-entangled H→Ry(peer diff)→CNOT→Rx(best diff) circuit modulates all 5 arms simultaneously with zero-theta self-annealing."),
            ("Dimension-Aware Control:", "Fixes GP=0.5 for D > 5 and cosine-anneals GP (0.70→0.30) for D ≤ 5."),
            ("Full-Dim Exploitation:", "70% classical 2-arm preying + 30% personal-anchored subspace quantum tunneling guided by 5-qubit arm consensus X_quantum."),
        ],
        accent=C_TEAL,
        bg=C_TEAL_BG,
        item_size=10.5,
    )
    _card(
        s2,
        0.45,
        4.10,
        6.08,
        2.82,
        "3. Phase 1 Statistical Proof (30 Independent Runs)",
        [
            ("D = Standard (F1–F24):", "8W / 14T / 2L overall; Wilcoxon 5 (+) / 19 (=) / 0 (−) at α = 0.01 (F6, F7, F12, F17, F18 all p = 1.863e-09, winning 30/30 seeds!)."),
            ("D = 100 Scalability (9 Funcs):", "6W / 2T / 1L overall; Wilcoxon 5 (+) / 4 (=) / 0 (−) at α = 0.01 (F6, F7, F12, F17, F18 all p ≤ 4.03e-3; F1, F13 stay 0.0)."),
            ("Variance Collapse:", "F18 mean drops 3,814×; F20/F22 Std drop from ~10⁻⁴/0.92 to 10⁻¹⁴/10⁻¹⁵."),
        ],
        accent=C_STEEL,
        bg=C_BLUE_BG,
        item_size=10.5,
    )
    _card(
        s2,
        6.80,
        4.10,
        6.08,
        2.82,
        "4. Engineering & Scientific Reproducibility",
        [
            ("Exact Quantum Verification:", "Custom vectorized 32-element statevector simulator verified < 1e-10 against PennyLane default.qubit (real-state theorem avoids full complex matrix ops)."),
            ("Zero Extra FEs:", "Identical 100,000 FEs as SFOA with modest +10–13% CPU time overhead."),
            ("Strict Reproducibility:", "Bit-for-bit deterministic MatlabRNG(0..29); full progression tracked across 13 annotated Git checkpoints on GitHub."),
        ],
        accent=C_NAVY,
        bg=C_BG_SOFT,
        item_size=10.5,
    )
    _set_notes(
        s2,
        "This slide summarizes the entire arc of our work so far. Starting from the original 2025 Neural Computing and Applications paper by Zhong et al., we identified exact mathematical reasons why SFOA struggles on Rosenbrock (F6), Step (F7), Schwefel (F10), Styblinski-Tang (F12), and the Penalized functions (F17, F18). "
        "Through eight carefully controlled iterations, we arrived at QSFOA_V5c, which integrates a 5-qubit ring-entangled circuit into both exploration and full-dimensional exploitation via personal-anchored subspace quantum tunneling. "
        "Crucially, we proved these gains with paired 30-run Wilcoxon tests at alpha=0.01 on both D=30 and D=100, using exact deterministic seeds and zero extra function evaluations.",
    )

    # =========================================================================
    # SLIDE 3: Original SFOA Overview
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_chrome(
        s3,
        3,
        "Baseline Reference",
        "Original Starfish Optimization Algorithm (Zhong et al., 2025)",
        "Bio-inspired structure, search equations, complexity, and published benchmark standing",
    )

    _card(
        s3,
        0.45,
        1.10,
        6.05,
        3.10,
        "Biological Inspiration & Algorithmic Mechanics",
        [
            ("Initialization (Eq. 1–3):", "N = 50 starfish across D dimensions; tracks global best Xbest."),
            ("Balanced Switch (GP = 0.5):", "Equal 50% probability between Exploration and Exploitation."),
            ("Hybrid Exploration (Eq. 4, 8):", "If D > 5: updates 5 random dimensions using 5 eyes/arms around Xbest via a1=(2r−1)π and cos(θ)/sin(θ). If D ≤ 5: updates 1 random dimension using Et energy & 2 random peers."),
            ("Exploitation (Eq. 10–12):", "Constructs 5 arm distances dm = Xbest − Xdf; updates all D dimensions using 2 random arms (Eq. 11), plus exponential decay Regeneration on agent i = N (Eq. 12)."),
        ],
        accent=C_STEEL,
        bg=C_BLUE_BG,
        item_size=10.3,
    )

    _card(
        s3,
        6.75,
        1.10,
        6.13,
        3.10,
        "Original Paper Benchmark Standing (62 Functions)",
        [
            ("Test Suite Coverage:", "24 classical (F1–F24), 29 CEC 2017 (D=10), 9 CEC 2022 (D=10), plus 10 real-world constrained mechanical engineering problems."),
            ("100-Optimizer Shootout (Table 11):", "SFOA beat 95/100 optimizers in accuracy (trailed only LSHADE, MPA, WFO) and 97/100 in CPU speed (trailed AFT, HS, WFO)."),
            ("Rank-1 % (Table 10):", "85.3% (Classical), 86.5% (CEC 2017), 87.3% (CEC 2022)."),
            ("Theoretical Complexity (Eq. 14):", "O(N · Tmax · D · [1/2 + 5/(2D)]) for D > 5 — faster per-step arithmetic than PSO while keeping identical N × Tmax = 100,000 FEs."),
        ],
        accent=C_NAVY,
        bg=C_BG_SOFT,
        item_size=10.3,
    )

    # Bottom SFOA vs Classical Equations Ribbon
    _add_rect(s3, 0.45, 4.40, 12.43, 2.52, fill=C_WHITE, border=C_NAVY, border_pt=1.2)
    _add_rect(s3, 0.45, 4.40, 12.43, 0.40, fill=C_NAVY, border=None, rounded=False)
    _add_textbox(s3, 0.60, 4.44, 12.1, 0.32, "Core Classical SFOA Equations (Exact MATLAB/Python Port Baseline)", size=11.5, color=C_WHITE, bold=True)

    eq_cols = [
        ("Exploration (D > 5, Eq. 4)", "Y_i,p = X_i,p + a1*(Xbest,p − X_i,p)*cos(θ)   (r ≤ 0.5)\nY_i,p = X_i,p − a1*(Xbest,p − X_i,p)*sin(θ)   (r > 0.5)\nθ = (π/2)*(T/Tmax),   a1 = (2r−1)π", C_TEAL),
        ("Exploration (D ≤ 5, Eq. 8)", "Y_i,q = Et*X_i,p + A1*(X_k1,p − X_i,p)\n                 + A2*(X_k2,p − X_i,p)\nEt = ((Tmax − T)/Tmax)*cos(θ)", C_STEEL),
        ("Exploitation & Regen (Eq. 10–12)", "dm[m] = Xbest − X[df[m]],   m = 1..5\nY_i = X_i + r1*dm[m1] + r2*dm[m2]  (i < N)\nY_N = exp(−T * N / Tmax) * X_N      (i = N)", C_AMBER),
    ]
    for idx, (etitle, ebody, ecol) in enumerate(eq_cols):
        x0 = 0.65 + idx * 4.05
        _add_rect(s3, x0, 4.94, 3.88, 1.82, fill=C_BG_SOFT, border=ecol, border_pt=1.0)
        _add_textbox(s3, x0 + 0.10, 5.00, 3.68, 0.30, etitle, size=10.5, color=ecol, bold=True)
        _add_textbox(s3, x0 + 0.10, 5.34, 3.68, 1.34, ebody, size=9.2, color=C_TEXT, font_name=FONT_MONO)

    _set_notes(
        s3,
        "Before discussing improvements, let's ground our work in the original SFOA manuscript by Zhong et al. (2025). "
        "SFOA's main strength comes from two ideas: first, a dimension-switched exploration phase that avoids slow 1D updates in high dimensions (updating 5 arms for D>5) while preventing wasteful all-dimension jumps when D<=5; second, a very cheap 2-arm preying step plus exponential regeneration on the last agent (i=N). "
        "This allowed SFOA to beat 95 of 100 optimizers in accuracy and 97 in speed. However, looking closely at both the equations and Tables 6–10 reveals clear structural gaps.",
    )

    # =========================================================================
    # SLIDE 4: Diagnosed Gaps in Classical SFOA
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_chrome(
        s4,
        4,
        "Gap Analysis",
        "Four Diagnosed Structural Gaps in Classical SFOA",
        "Evidence from Zhong et al. (2025) Eq. 4–12, Tables 7, 8, 10, and Section 6 Conclusions",
    )

    gaps = [
        ("Gap 1: Uncorrelated Exploration Arms (Eq. 4)",
         "Each of the 5 selected arms j=0..4 draws independent a1 and moves strictly toward Xbest with zero peer-to-peer diversity or cross-arm coupling → stalls on non-separable/penalized valleys (F6: 68%, F12: 59%, F17: 71%, F18: 67%).",
         C_CORAL, C_CORAL_BG),
        ("Gap 2: 60% Arm Discard & No Tunneling (Eq. 10–11)",
         "Exploitation computes 5 arm vectors dm[0..4] across all D variables, then throws away 3 arms and uses only 2 unweighted random vectors. No quantum/heavy-tail escape step exists to cross barriers on F10 (52%) & F7 (47%).",
         C_AMBER, C_AMBER_BG),
        ("Gap 3: Static Global GP = 0.50 (Table 7 & Section 6)",
         "Paper's Table 7 shows different optimal GP across landscapes (higher GP helps F10/F12/F20; lower GP helps F6/F7/F17/F18). For D ≤ 5 (where 5-arm quantum search is inactive), static GP=0.5 misses F20 (74%) & F21 (55%).",
         C_STEEL, C_BLUE_BG),
        ("Gap 4: Dimensional Dilution at D ≥ 100 (Table 8)",
         "Updating 5 coordinates covers 16.7% of variables at D=30, but only 5% at D=100 (and 0.1% at D=5000). Table 8 reports F6 degrading to 98.6, F7 to 9.09, F17 to 0.163, F18 to 9.47 at D=100.",
         C_NAVY, C_BG_SOFT),
    ]
    for idx, (gtitle, gbody, gcol, gbg) in enumerate(gaps):
        y0 = 1.08 + idx * 1.48
        _card(s4, 0.45, y0, 6.25, 1.36, gtitle, [("", gbody, gcol)], accent=gcol, bg=gbg, item_size=9.7)

    # Right Figure: Paper Rank-1 %
    s4.shapes.add_picture(str(ASSETS_DIR / "fig1_paper_gaps.png"), Inches(6.85), Inches(1.08), width=Inches(6.03))
    _add_textbox(
        s4,
        6.85,
        5.56,
        6.03,
        1.35,
        "Key Manuscript Confirmation (Section 6, p. 51):\nZhong et al. explicitly state SFOA 'still needs to improve' in balancing exploration/exploitation via hybrid operators — noting poor Rank-1 % on F7 (47%), F10 (52%), F21 (55%), F8 (58%), and F12 (59%). Note also origin-zero bias on F1–F5, F9, F11, F13–F15 via Eq. 12.",
        size=9.8,
        color=C_NAVY,
        bold=False,
    )
    _set_notes(
        s4,
        "Slide 4 maps out the exact four gaps we uncovered by analyzing the manuscript alongside our Python port. Look at Figure 1 on the right from Table 10 of the paper: while SFOA scores 100% on 14 origin-centered functions, its Rank-1 rate drops sharply on 9 non-saturated landscapes: Step F7 is 47%, Schwefel F10 is 52%, Six-Hump Camel F21 is 55%, Quartic F8 is 58%, Styblinski-Tang F12 is 59%, Penalized2 F18 is 67%, Rosenbrock F6 is 68%, and Penalized F17 is 71%. "
        "Why? Four reasons: (1) independent 5-arm exploration without cross-arm correlation or peer diversity; (2) discarding 3 of 5 arms in exploitation with no barrier-tunneling mechanism; (3) static GP=0.50 even in low-dimensional D<=5 problems; and (4) at D=100, updating 5 coordinates only touches 5% of variables.",
    )

    # =========================================================================
    # SLIDE 5: Research Methodology & Fair Reproducibility Protocol
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_chrome(
        s5,
        5,
        "Methodology",
        "Dual-Anchor Experimental Protocol & Reproducibility Guarantees",
        "Eliminating library discrepancies, RNG drift, and hidden evaluation-budget inflation",
    )

    _card(
        s5,
        0.45,
        1.10,
        5.95,
        2.85,
        "Dual-Anchor Benchmarking Strategy",
        [
            ("Anchor 1 — Paper Tables 6, 8 & 10:", "Direct benchmark context against published Zhong et al. (2025) figures (MATLAB, N=50, Tmax=2000, 30 runs)."),
            ("Anchor 2 — Paired Python Baseline (SFOA.py):", "Official line-by-line Python port kept 100% unmodified; every variant runs paired against SFOA.py under identical MatlabRNG(seed) streams (0..9 diagnostic, 0..29 Phase 1) for exact Wilcoxon signed-rank tests."),
        ],
        accent=C_NAVY,
        bg=C_BG_SOFT,
        item_size=10.3,
    )

    _card(
        s5,
        6.62,
        1.10,
        6.26,
        2.85,
        "Exact Quantum Simulation & Statistical Rigor",
        [
            ("PennyLane Verification (< 1e-10):", "Our vectorized 32-element statevector simulator runs startup cross-checks against PennyLane default.qubit (both entangled & unentangled) plus zero-theta convergence (< 1e-12)."),
            ("Wilcoxon Signed-Rank Test:", "Two-sided paired Wilcoxon test across 30 seeds at α = 0.05 and α = 0.01 (tie tolerance 1e-15)."),
            ("Hardware Execution:", "19-worker ProcessPoolExecutor with single-threaded BLAS (10.81 min for all 990 Phase 1 paired runs)."),
        ],
        accent=C_TEAL,
        bg=C_TEAL_BG,
        item_size=10.3,
    )

    # Bottom Reproducibility Verification Table
    tbl_shp = s5.shapes.add_table(5, 4, Inches(0.45), Inches(4.15), Inches(12.43), Inches(2.75))
    _style_table(
        tbl_shp.table,
        [3.1, 3.2, 3.2, 2.93],
        ["Verification Check", "Reference Standard", "Measured Result", "Status"],
        [
            ["5-Qubit Simulator Accuracy", "PennyLane default.qubit (random angles)", "Max abs error < 1e-10 (Ent = True/False)", "PASSED (Automatic on import)"],
            ["Quantum Convergence Limit", "Zero peer difference (θ = 0)", "Max |⟨Zk⟩| < 1e-12 (exact zero bias)", "PASSED (Zero late noise)"],
            ["Cross-Run Determinism", "Phase 1 vs V4 30-run Baseline (720 + 210)", "0.0 max abs diff across all seeds", "VERIFIED (Bit-for-bit)"],
            ["Git Milestone Checkpoints", "main (official SFOA) + 2 exp branches", "13 annotated tags synced to GitHub", "LOCKED & REVERTIBLE"],
        ],
        font_size=10.0,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
    )
    _set_notes(
        s5,
        "To make our results publishable and indisputable, we adopted a strict Dual-Anchor methodology. "
        "First, we anchor against the published values in Zhong et al. Tables 6, 8, and 10 to show where classical SFOA stands in the literature. Second, because MATLAB and NumPy RNG streams differ slightly, we run all variants paired against the exact unmodified official Python port SFOA.py using identical integer seeds (0..29) via MatlabRNG. "
        "Every algorithm runs the exact same 100,000 function evaluations. Our 5-qubit simulator is verified mathematically against PennyLane default.qubit to under 1e-10 on every import, and cross-checks confirm 0.0 difference on repeated baseline runs.",
    )

    # =========================================================================
    # SLIDE 6: Iterative Architecture Evolution (V1 -> V5c)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_chrome(
        s6,
        6,
        "Evolution Roadmap",
        "Systematic Architecture Evolution: V1 through V5c",
        "Each variant isolates one controlled hypothesis before locking QSFOA_V5c",
    )

    evo_rows = [
        ["V1", "5Q Ring-Entangled Exploration (D>5, GP=0.5)", "10r D30", "3W / 18T / 3L (1+ / 0−)", "Helped F17 (p=0.037); lacked diversity on F10/F12"],
        ["V2", "V1 + Peer-Diff Ry & Decaying Peer Jump", "10r D30", "7W / 17T / 0L (1+ / 0−)", "Clean sweep on 7 hard D=30 funcs; F18 p=0.049"],
        ["V3", "V2 + Global Cosine GP (0.70 → 0.30)", "10r D30", "6W / 14T / 4L (0+ / 2−)", "Exposed D≤5 vs D>5 split (solved F20–F22, hurt F6/F10)"],
        ["V4", "Dim-Aware: V2 (D>5) + Cosine GP (D≤5)", "30r D30/100", "D30: 0+/0− | D100: 0+/0−", "10W/0L at 10r, but 5-dim coverage diluted at 30r"],
        ["V5", "V4 + 5Q Arm Exploitation & 50% Full Tunnel", "10r D30/100", "D30: 1+/1− | D100: 3+/1−", "Broke p<0.05 at D=100; full tunneling inflated F10/F18 Std"],
        ["V5a", "V4 + Pure 5Q Arm Preying (No Tunneling)", "10r D30/100", "D30: 0+/3− | D100: 0+/3−", "Proved D_quantum avg in preying reduces diversity"],
        ["V5b", "V4 + 70% D_q Preying + 30% Subspace Tunnel", "10r D30/100", "D30: 5+/0− | D100: 1+/0−", "Personal P_i + 5-dim mask cured F10/F18 variance"],
        ["V5c", "V5b with Original 2-Arm SFOA Preying (70%)", "30r D30/100", "D30: 5+/0− | D100: 5+/0−", "FINAL: Beats Baseline at p<0.01 & beats V5b (4+/0− D100)"],
    ]
    tbl6 = s6.shapes.add_table(9, 5, Inches(0.45), Inches(1.05), Inches(12.43), Inches(2.85))
    _style_table(
        tbl6.table,
        [0.72, 3.65, 1.25, 2.25, 4.56],
        ["Ver.", "Core Architectural Change", "Budget", "Wilcoxon Sig (+ / −)", "Key Scientific Finding"],
        evo_rows,
        font_size=8.6,
        col_aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
        highlight_row_fn=lambda r_idx, _: (C_TEAL_BG, True) if r_idx == 7 else ((C_BLUE_BG, False) if r_idx == 6 else None),
    )

    s6.shapes.add_picture(str(ASSETS_DIR / "fig3_evolution_v1_to_v5c.png"), Inches(0.65), Inches(4.02), width=Inches(12.0))
    _set_notes(
        s6,
        "Slide 6 presents our complete scientific progression across 8 controlled variants. Notice how hypothesis-driven this was: "
        "V1 added entanglement alone and showed F17 improved while F10 and F12 needed swarm diversity. V2 added peer-difference encoding and swept all 7 non-saturated functions at 10 runs. V3 tested global GP annealing and uncovered a sharp dimensional split between D>5 and D<=5, which V4 reconciled. "
        "However, when we scaled V4 to 30 publication runs on D=30 and D=100, exploration-only quantum updates hit zero statistically significant wins at p<0.05 because Exploitation remained untouched. "
        "V5 unlocked full-dimensional Exploitation and immediately broke p<0.05 at D=100, and our V5a/V5b/V5c ablation isolated personal-anchored subspace tunneling plus 2-arm preying as the winning synergy.",
    )

    # =========================================================================
    # SLIDE 7: Exploration-Only Phase (V1-V4) & Why It Plateaued
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_chrome(
        s7,
        7,
        "Phase 0 Analysis",
        "Exploration-Only Variants (V1–V4): Insights & Dimensional Bottleneck",
        "Why quantum exploration alone succeeded at 10 runs yet plateaued at 30 runs (D=30 & D=100)",
    )

    # Left Table: V1-V4 on 7 non-saturated + F20/F22 (10 runs)
    sub_funcs = ["F6", "F7", "F8", "F10", "F12", "F17", "F18", "F20", "F22"]
    rows7 = []
    for fn in sub_funcs:
        r = master_v14[fn]
        rows7.append([
            fn,
            f"{float(r['Base_Mean']):.3e}",
            f"{float(r['V1_Mean']):.3e}",
            f"{float(r['V2_Mean']):.3e}",
            f"{float(r['V3_Mean']):.3e}",
            f"{float(r['V4_Mean']):.3e}",
            r["V4_vs_Base"],
        ])
    rows7.append(["Summary (24f)", "Baseline", "3W/18T/3L", "7W/17T/0L", "6W/14T/4L", "10W/14T/0L", "0 Sig Loss"])
    tbl7 = s7.shapes.add_table(len(rows7) + 1, 7, Inches(0.45), Inches(1.10), Inches(7.55), Inches(5.75))
    _style_table(
        tbl7.table,
        [1.15, 1.08, 1.08, 1.08, 1.08, 1.08, 1.00],
        ["Func", "Base Mean", "V1 Mean", "V2 Mean", "V3 Mean", "V4 Mean", "V4 WTL"],
        rows7,
        font_size=8.8,
        highlight_row_fn=lambda ri, _: (C_TEAL_BG, True) if ri == len(rows7) - 1 else None,
    )

    # Right Diagnostic Cards for V4 30-run failure mode
    _card(
        s7,
        8.22,
        1.10,
        4.66,
        1.82,
        "V3's Discovery: Dimension Split",
        [
            ("D > 5 (Quantum Regime):", "Cosine GP annealing damped V2's intrinsic quantum self-annealing, causing significant losses on F6 (p=0.0098) & F10 (p=0.0371)."),
            ("D ≤ 5 (Classical Regime):", "No quantum circuit runs; cosine GP (0.70→0.30) collapsed F20 Std to 1.05e-19 & F22 Std to 1.18e-15."),
        ],
        accent=C_AMBER,
        bg=C_AMBER_BG,
        item_size=9.8,
    )
    _card(
        s7,
        8.22,
        3.08,
        4.66,
        1.95,
        "V4 30-Run Validation (D=30 & D=100)",
        [
            ("D = 30 (24 Funcs, 30r):", "7W / 14T / 3L numerically (F10 p=0.092, F20 p=0.097), Lower Std on 9/10 non-saturated funcs, but 0 (+) at p < 0.05."),
            ("D = 100 (7 Hard Funcs, 30r):", "Dropped to 1W / 0T / 6L (only F10 won; 0 (+) at p < 0.05)."),
        ],
        accent=C_CORAL,
        bg=C_CORAL_BG,
        item_size=9.8,
    )
    _card(
        s7,
        8.22,
        5.18,
        4.66,
        1.70,
        "Root Cause Diagnosis → Pivot to V5",
        [
            ("Why V4 Stalled:", "At D=100, Exploration updates only 5/100 variables (5%). Meanwhile, 100% of full-dimensional Exploitation (50% of steps) remained strictly classical."),
            ("Action:", "Inject 5-qubit entanglement & tunneling directly into the full-dimensional Exploitation branch."),
        ],
        accent=C_TEAL,
        bg=C_TEAL_BG,
        item_size=9.8,
    )
    _set_notes(
        s7,
        "Slide 7 explains why we did not stop at V4 even though V4 scored 10 Wins / 14 Ties / 0 Losses on the 10-run benchmark. "
        "On the left table, you can see V2/V4 consistently improving the hard high-dimensional functions and V3/V4 locking F20 and F22 to machine precision. "
        "Yet when we ran V4 for 30 publication runs, it scored zero statistically significant wins at D=30 and fell to 1W/6L at D=100! "
        "The mathematical reason is clear: V4's quantum circuit only touched 5 coordinates per iteration inside Exploration—just 5% of variables at D=100—while SFOA's full-dimensional Exploitation remained untouched.",
    )

    # =========================================================================
    # SLIDE 8: Full-Dimensional Ablations (V5 -> V5a -> V5b -> V5c)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_chrome(
        s8,
        8,
        "Ablation Study",
        "Full-Dimensional Breakthrough Ablations: V5 → V5a → V5b → V5c",
        "Isolating quantum arm weighting, personal-anchored subspace tunneling, and 2-arm diversity (10 runs)",
    )

    ab_rows = []
    for dim_lbl, d_v5, d_ab, d_c in [("D=30", v5_30, v5ab_30, v5c_10_30), ("D=100", v5_100, v5ab_100, v5c_10_100)]:
        for fn in ("F6", "F7", "F10", "F12", "F17", "F18"):
            r5, rab, rc = d_v5[fn], d_ab[fn], d_c[fn]
            ab_rows.append([
                f"{fn} ({dim_lbl})",
                f"{float(rc['Base_Mean']):.3e}",
                f"{float(r5['V5_Mean']):.3e} ({r5['Sig']})",
                f"{float(rab['V5a_Mean']):.3e} ({rab['V5a_Sig']})",
                f"{float(rab['V5b_Mean']):.3e} ({rab['V5b_Sig']})",
                f"{float(rc['V5c_Mean']):.3e} ({rc['V5c_Sig']})",
                f"{float(rc['V5c_vs_V5b_p']):.3f} ({rc['V5c_vs_V5b_Sig']})",
            ])

    tbl8 = s8.shapes.add_table(len(ab_rows) + 1, 7, Inches(0.45), Inches(1.06), Inches(12.43), Inches(4.15))
    _style_table(
        tbl8.table,
        [1.45, 1.35, 1.90, 1.90, 1.90, 1.95, 1.98],
        ["Func (Dim)", "Base Mean", "V5 (Full Tunnel)", "V5a (No Tunnel)", "V5b (Sub+Dq Prey)", "V5c (Sub+2Arm)", "V5c vs V5b p"],
        ab_rows,
        font_size=8.4,
        highlight_row_fn=lambda ri, row: (C_TEAL_BG, True) if "(+)" in row[5] and "(+)" in row[6] else None,
    )

    # Bottom 3 Diagnostic Cards
    _card(
        s8,
        0.45,
        5.36,
        3.98,
        1.56,
        "1. What V5 Exposed",
        [("", "D=100 hit 3+ (F6, F7, F12), but full-vector tunneling around Xbest collapsed F10 diversity & kicked F18 into [-5,5] penalty walls (Std explosion).", C_CORAL)],
        accent=C_CORAL,
        bg=C_CORAL_BG,
        item_size=9.3,
    )
    _card(
        s8,
        4.68,
        5.36,
        3.98,
        1.56,
        "2. What V5a & V5b Proved",
        [("", "V5a (0+/6−) proved tunneling is essential. V5b anchored P_i to Xpos[i] with 5-dim mask: cured F10/F18 Std (F18 2000× better, 5+/0− D=30).", C_STEEL)],
        accent=C_STEEL,
        bg=C_BLUE_BG,
        item_size=9.3,
    )
    _card(
        s8,
        8.90,
        5.36,
        3.98,
        1.56,
        "3. Why V5c Won",
        [("", "Reverting 70% Preying to 2-arm update restored full vector diversity: V5c beat V5b significantly on 3 funcs (D=30) & 4 funcs (D=100) with 0 losses.", C_TEAL)],
        accent=C_TEAL,
        bg=C_TEAL_BG,
        item_size=9.3,
    )
    _set_notes(
        s8,
        "This slide is the sharpest ablation story for a peer-reviewed paper. When V5 added full-dimensional exploitation, it immediately scored 3 significant wins at D=100, yet lost on F10 and F18 because full-vector tunneling around Xbest disrupted already-solved coordinates. "
        "We isolated two hypotheses: V5a removed tunneling completely, dropping to 0 wins / 6 losses—proving tunneling drives the breakthrough. "
        "V5b introduced personal-anchored subspace tunneling (updating ~5 coordinates anchored around each starfish's own Xpos[i]), which wiped out all significant losses and won 5+/0- at D=30. "
        "Finally, V5c noticed V5a's weighted D_quantum average slightly damped 70% Preying, so V5c kept V5b's 30% quantum-guided subspace tunneling while restoring SFOA's original 2-arm preying. Result: V5c beat V5b significantly on F7, F17, F18 at D=30 and F6, F7, F17, F18 at D=100!",
    )

    # =========================================================================
    # SLIDE 9: Proposed QSFOA_V5c Architecture & 5-Qubit Circuit
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_chrome(
        s9,
        9,
        "Proposed Architecture",
        "Final QSFOA_V5c: 5-Qubit Ring-Entangled Circuit & Dual-Phase Flow",
        "Symmetric integration of quantum entanglement across Exploration (nD > 5) and Exploitation (all nD)",
    )

    s9.shapes.add_picture(str(ASSETS_DIR / "fig2_quantum_circuit_arch.png"), Inches(0.55), Inches(1.02), width=Inches(12.23))

    _add_rect(s9, 0.55, 6.12, 12.23, 0.85, fill=C_TEAL_BG, border=C_TEAL, border_pt=1.0)
    _add_bullets(
        s9,
        0.70,
        6.18,
        11.95,
        0.74,
        [
            ("Architectural Harmony:", "The 5 starfish arms map 1-to-1 onto 5 entangled qubits |q0..q4⟩. Ring CNOT coupling correlates spatial steps in Exploration (p-subspace) and weights the 5 arm vectors via fitness+distance interference in Exploitation to guide Personal-Anchored Subspace Tunneling.", C_NAVY),
        ],
        size=10.2,
        space_after=2,
    )
    _set_notes(
        s9,
        "Slide 9 shows the exact architecture of QSFOA_V5c. On the left is our 5-qubit parameterized quantum circuit: Hadamard superposition, Ry rotation encoding difference/distance features, cyclic Ring CNOT entanglement connecting arm 0->1->2->3->4->0, Rx rotation encoding best/fitness guidance, and Pauli-Z measurement. "
        "Because H -> Ry -> CNOT produces a purely real 32-element statevector, <Y> vanishes identically and the Rx measurement reduces analytically to cos(phi) * <Z>, giving machine-precision (<1e-10) agreement with PennyLane without complex-number overhead. "
        "On the right is the dual-phase execution flow: Dimension-aware GP_t routes D>5 to 5-qubit diversity exploration and D<=5 to cosine-annealed 1-arm exploration, while Exploitation runs the 5-qubit arm circuit once per iteration to anchor the 30% subspace tunneling branch alongside 70% two-arm preying and agent N-1 regeneration.",
    )

    # =========================================================================
    # SLIDE 10: Mathematical Formulation (SFOA vs QSFOA_V5c)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_chrome(
        s10,
        10,
        "Mathematical Model",
        "Exact Mathematical Formulation: Classical SFOA vs. Proposed QSFOA_V5c",
        "Direct component-by-component operator upgrade while preserving boundary semantics & zero-optimum regeneration",
    )

    math_rows = [
        [
            "Switch Threshold GP_t",
            "Static GP = 0.5  ∀ D",
            "GP_t = 0.5  (D > 5)\nGP_t = 0.30 + 0.20·[1 + cos(π(T−1)/(Tmax−1))]  (D ≤ 5)",
            "Avoids over-damping quantum self-annealing for D>5; sharpens F20–F22 for D≤5",
        ],
        [
            "Exploration (D > 5)",
            "Y_i,d = X_i,d ± a1·(Xbest,d − X_i,d)·trig(θ)\n(independent arms)",
            "θk = π·ΔXpeer,k/span,  φk = π·ΔXbest,k/span → ⟨Zk⟩\nqk = 1 + 0.5⟨Zk⟩,   Jpeer = 0.5·tEO·⟨Zk⟩·ΔXpeer,k\nY_i,d = X_i,d ± qk·a1·ΔXbest,k·trig(θ) + Jpeer",
            "Ring CNOT couples 5 arms; ΔXpeer→0 guarantees ⟨Zk⟩→0 (intrinsic annealing)",
        ],
        [
            "Exploitation: 5-Qubit Arm Consensus",
            "Constructs dm[k] = Xbest − Xdf[k] (k=0..4);\ndiscards 3 arms (only picks kp[0..1])",
            "θk = π‖dm[k]‖/diag_span,  φk = π(Fit[df[k]]−fbest)/span\nwk = (1 + ⟨Zk⟩ + 10⁻⁶) / Σ(1 + ⟨Zj⟩ + 10⁻⁶)\nX_quantum = Σ wk · Xdf[k]",
            "All 5 arms contribute via entangled distance + fitness interference weights",
        ],
        [
            "Exploitation: Preying vs. Tunneling (i < N−1)",
            "100%: Y_i = X_i + r1·dm[kp0] + r2·dm[kp1]",
            "70%: Original 2-arm  X_i + r1·dm[kp0] + r2·dm[kp1]\n30%: P_i = φ·X_i + (1−φ)·(0.5·Xbest + 0.5·X_quantum)\n     Y_i[mask] = P_i + (±1)·β·|Mbest − X_i|·ln(1/u)\n     β = 0.70 − 0.40(T/Tmax),  p_mask = min(1, 5/D)",
            "Personal anchor + ~5-dim subspace prevents dimensional disruption on F10/F18",
        ],
        [
            "Regeneration (i = N−1)",
            "Y_N = exp(−T·N / Tmax) · X_N",
            "Identical:  Y_N = exp(−T·N / Tmax) · X_N",
            "Preserves exact 0.0000e+00 on F1–F5, F9, F11, F13, F15 (both D=30 & D=100)",
        ],
    ]
    tbl10 = s10.shapes.add_table(6, 4, Inches(0.45), Inches(1.06), Inches(12.43), Inches(5.85))
    _style_table(
        tbl10.table,
        [2.05, 3.05, 4.78, 2.55],
        ["Component", "Classical SFOA (Zhong et al., 2025)", "Proposed QSFOA_V5c Formulation", "Mathematical Role"],
        math_rows,
        font_size=8.8,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        highlight_row_fn=lambda ri, _: (C_TEAL_BG, False) if ri in (1, 3) else None,
    )
    _set_notes(
        s10,
        "This side-by-side table summarizes the exact mathematical changes between classical SFOA and QSFOA_V5c. "
        "First, GP_t becomes dimension-aware: 0.5 for D>5, cosine 0.70->0.30 for D<=5. Second, D>5 exploration couples all 5 arms with ring entanglement and adds decaying peer difference. Third, in Exploitation, instead of discarding 3 of 5 arms, all 5 arms pass through the 5-qubit circuit to compute X_quantum. "
        "Fourth, 70% of Exploitation steps preserve original 2-arm diversity, while 30% perform personal-anchored subspace quantum tunneling around Mbest with beta decaying linearly from 0.70 to 0.30. Finally, Regeneration on the last agent remains untouched.",
    )

    # =========================================================================
    # SLIDE 11: Phase 1 Results — D = Standard (30 Runs, Table 6 Comparison)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_chrome(
        s11,
        11,
        "Phase 1: D = Standard",
        "Publication Validation (F1–F24, 30 Runs): Paper Table 6, Python Base & QSFOA_V5c",
        "Dual-Anchor comparison under official budget (Npop = 50, Max_it = 2000, Seeds 0..29, α = 0.05 & 0.01)",
    )

    t11_rows = []
    for fn in ["F6", "F7", "F8", "F10", "F12", "F17", "F18", "F20", "F21", "F22"]:
        r = pub30[fn]
        pm, ps = PAPER_T6[fn]
        bm, bs = float(r["Base_Mean"]), float(r["Base_Std"])
        qm, qs = float(r["V5c_Mean"]), float(r["V5c_Std"])
        gain_txt = f"{bm / qm:,.1f}×" if (bm > 0 and qm > 0 and bm > qm) else ("Lower Mean" if qm < bm else "Tie")
        if fn == "F12":
            gain_txt = f"−{abs(qm - bm):.1f} opt"
        elif fn == "F22":
            gain_txt = "Global Opt"
        t11_rows.append([
            f"{fn} ({r['Dim']})",
            f"{pm} ({ps})",
            f"{bm:.3e} ({bs:.2e})",
            f"{qm:.3e} ({qs:.2e})",
            gain_txt,
            f"{float(r['Wilcoxon_p']):.3e}",
            r["Sig"],
        ])
    t11_rows.append([
        "14 Exact-Opt Funcs",
        "Exact Opt (STD=0)",
        "F1–F5,F9,F11,F13–16,19,23,24",
        "Identical Exact Opt (0.000e+00 / Tie)",
        "Exact Preserved",
        "0.11 – 1.00",
        "=",
    ])

    tbl11 = s11.shapes.add_table(len(t11_rows) + 1, 7, Inches(0.45), Inches(1.04), Inches(12.43), Inches(5.15))
    _style_table(
        tbl11.table,
        [1.45, 2.25, 2.40, 2.45, 1.38, 1.35, 1.15],
        ["Func (D)", "Paper Table 6 Mean (STD)", "Python SFOA Mean (Std)", "QSFOA_V5c Mean (Std)", "Improvement", "Wilcoxon p", "Sig (α=.01)"],
        t11_rows,
        font_size=8.6,
        highlight_row_fn=lambda ri, row: (C_TEAL_BG, True) if row[6] == "+" else None,
    )

    _add_rect(s11, 0.45, 6.32, 12.43, 0.65, fill=C_NAVY, border=None)
    _add_textbox(
        s11,
        0.60,
        6.38,
        12.13,
        0.52,
        "D = Standard Summary (24 Functions, 30 Runs):   Mean W/T/L = 8 Win / 14 Tie / 2 Loss   |   "
        "Wilcoxon (+ / = / −) at BOTH α = 0.05 and α = 0.01:  5 (+) / 19 (=) / 0 (−)\n"
        "All 5 significant functions (F6, F7, F12, F17, F18) beat Classical SFOA on 30 out of 30 seeds (p = 1.863e-09) with zero significant losses.",
        size=10.2,
        color=C_WHITE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _set_notes(
        s11,
        "Slide 11 is our centerpiece Table 6 validation at standard dimensions (24 functions, 30 independent runs). "
        "Look first at how closely our Python SFOA baseline tracks the published MATLAB values in Table 6 of Zhong et al. Then compare QSFOA_V5c against the paired Python baseline: "
        "on all 5 non-noisy hard high-dimensional functions—F6, F7, F12, F17, F18—QSFOA_V5c wins on all 30 out of 30 runs, yielding p = 1.863e-09! "
        "On F18, mean error drops 3,814x (from 2.25e-03 to 5.90e-07); on F17 by 33.5x; on F7 by 21.8x. Meanwhile, low-dimensional F20 and F22 hit their exact global optima cleanly, and all 14 saturated functions remain untouched. Zero significant losses at either alpha=0.05 or alpha=0.01!",
    )

    # =========================================================================
    # SLIDE 12: Convergence Dynamics (D = 30)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_chrome(
        s12,
        12,
        "Convergence (D=30)",
        "30-Run Mean Convergence Curves at Standard Dimension (D = 30)",
        "Tracking optimization trajectory across 2,000 iterations (100,000 FEs) on F6, F7, F12, F17, F18, and F20",
    )

    s12.shapes.add_picture(str(ASSETS_DIR / "fig4_convergence_d30.png"), Inches(0.55), Inches(1.02), width=Inches(12.23))

    _add_rect(s12, 0.55, 5.78, 12.23, 1.18, fill=C_BG_SOFT, border=C_BORDER, border_pt=1.0)
    _add_bullets(
        s12,
        0.72,
        5.86,
        11.90,
        1.05,
        [
            ("Continuous Late-Stage Descent (F7, F12, F17, F18):", "Classical SFOA plateaus early around iterations 750–1,250, whereas QSFOA_V5c sustains monotonic steepest-descent refinement through iteration 2,000 via decaying β (0.70 → 0.30) subspace tunneling."),
            ("Coupled Valley Escape (F6):", "Zoom inset (iterations 400–2,000) shows QSFOA_V5c penetrating deeper into Rosenbrock's curved narrow valley (21.86 → 18.93, 30/30 seeds)."),
            ("Multimodal Lock-In (F20):", "Cosine-annealed GP_t eliminates late outlier traps after iteration 400 (Std = 4.39e-14 vs. 2.32e-04)."),
        ],
        size=9.8,
        space_after=4,
    )
    _set_notes(
        s12,
        "Slide 12 illustrates the 30-run mean convergence curves from our saved raw NPZ data. "
        "Notice the consistent physical signature across F7, F12, F17, and F18: during the first 250 iterations both algorithms drop at a similar rate, but as classical SFOA's unweighted 2-arm steps lose directional leverage around local basins, QSFOA_V5c's entangled arm consensus and decaying subspace tunneling keep descending steadily all the way to iteration 2,000—achieving 1 to 3.5 orders of magnitude lower final fitness.",
    )

    # =========================================================================
    # SLIDE 13: Statistical Robustness & Boxplots (D = 30)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_chrome(
        s13,
        13,
        "Robustness (D=30)",
        "Run-to-Run Distribution & Variance Collapse Across 30 Seeds (D = 30)",
        "Boxplots with individual seed overlays proving uniform reliability rather than lucky outlier runs",
    )

    s13.shapes.add_picture(str(ASSETS_DIR / "fig5_boxplots_d30.png"), Inches(0.55), Inches(1.02), width=Inches(12.23))

    badges13 = [
        ("F18 Std: 4.45e-3 → 4.60e-7", "9,680× Variance Reduction", C_TEAL, C_TEAL_BG),
        ("F17 Std: 1.10e-6 → 1.82e-8", "60.5× Variance Reduction", C_STEEL, C_BLUE_BG),
        ("F20 Std: 2.32e-4 → 4.39e-14", "All 30/30 Seeds Hit 3.07e-4", C_NAVY, C_BG_SOFT),
        ("F22 Std: 0.922 → 2.14e-15", "Zero Failed Local Traps", C_AMBER, C_AMBER_BG),
    ]
    for idx, (btitle, bsub, col, bg) in enumerate(badges13):
        x0 = 0.55 + idx * 3.12
        _add_rect(s13, x0, 5.82, 2.90, 1.10, fill=bg, border=col, border_pt=1.0)
        _add_textbox(s13, x0 + 0.08, 5.92, 2.74, 0.42, btitle, size=11.0, color=col, bold=True, align=PP_ALIGN.CENTER)
        _add_textbox(s13, x0 + 0.08, 6.38, 2.74, 0.42, bsub, size=9.8, color=C_TEXT, align=PP_ALIGN.CENTER)

    _set_notes(
        s13,
        "In evolutionary computation, reviewers care just as much about run-to-run reliability as mean fitness. Slide 13 plots all 30 individual seeds alongside the interquartile boxes. "
        "Look at F18 and F20: classical SFOA frequently gets trapped in high-penalty outliers (reaching 10^-2 on F18 and 10^-3 on F20), whereas QSFOA_V5c compresses every single one of its 30 seeds into a tight low-error band. "
        "On F6, F7, F12, F17, and F18, even QSFOA_V5c's worst or upper-quartile runs consistently outperform classical SFOA's median.",
    )

    # =========================================================================
    # SLIDE 14: High-Dimensional Scalability (D = 100, Table 8 Comparison)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _add_chrome(
        s14,
        14,
        "Phase 1: D = 100",
        "High-Dimensional Scalability (D = 100, 30 Runs): Paper Table 8 Comparison",
        "All 7 hard scalable functions + F1 & F13 zero-optimum checks (Npop = 50, Max_it = 2000, Seeds 0..29)",
    )

    t14_rows = []
    for fn in ["F1", "F6", "F7", "F8", "F10", "F12", "F13", "F17", "F18"]:
        r = pub100[fn]
        pm, ps = PAPER_T8_D100[fn]
        bm, bs = float(r["Base_Mean"]), float(r["Base_Std"])
        qm, qs = float(r["V5c_Mean"]), float(r["V5c_Std"])
        t14_rows.append([
            fn,
            f"{pm} ({ps})",
            f"{bm:.3e} ({bs:.2e})",
            f"{qm:.3e} ({qs:.2e})",
            f"{float(r['V5c_Best']):.3e}",
            f"{float(r['Wilcoxon_p']):.3e}",
            r["WTL"],
            r["Sig"],
        ])

    tbl14 = s14.shapes.add_table(len(t14_rows) + 1, 8, Inches(0.45), Inches(1.06), Inches(12.43), Inches(4.85))
    _style_table(
        tbl14.table,
        [0.72, 2.05, 2.35, 2.35, 1.38, 1.48, 1.00, 1.10],
        ["Func", "Paper Table 8 Mean (STD)", "Python Base Mean (Std)", "QSFOA_V5c Mean (Std)", "V5c Best", "Wilcoxon p", "WTL", "Sig (α=.01)"],
        t14_rows,
        font_size=8.8,
        highlight_row_fn=lambda ri, row: (C_TEAL_BG, True) if row[7] == "+" else None,
    )

    _add_rect(s14, 0.45, 6.08, 12.43, 0.90, fill=C_NAVY, border=None)
    _add_textbox(
        s14,
        0.60,
        6.15,
        12.13,
        0.76,
        "D = 100 Summary (9 Functions, 30 Runs):   Mean W/T/L = 6 Win / 2 Tie / 1 Loss   |   "
        "Wilcoxon (+ / = / −) at BOTH α = 0.05 and α = 0.01:  5 (+) / 4 (=) / 0 (−)\n"
        "• Significant Wins (α=0.01): F6 (p=2.02e-3), F7 (p=2.35e-6), F12 (p=3.24e-6), F17 (p=4.03e-3), F18 (p=1.86e-9 — 30/30 seeds!)\n"
        "• Zero-Optimum Scalability Preserved: F1 & F13 stay 0.0000e+00 (Std = 0)  |  F10 Schwefel improves Mean & cuts Std 3.2× (4130 → 1303)",
        size=9.7,
        color=C_WHITE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    _set_notes(
        s14,
        "Slide 14 presents the high-dimensional D=100 scalability benchmark matching Table 8 of Zhong et al. Remember that exploration-only V4 dropped to 1W/6L with 0 significant wins at D=100. "
        "By extending our 5-qubit circuit and personal-anchored subspace tunneling into full-dimensional Exploitation, QSFOA_V5c flips D=100 into a 6W / 2T / 1L victory—and achieves the exact same 5 (+) / 4 (=) / 0 (−) significance profile at alpha=0.01! "
        "Even on Schwefel F10 at D=100, V5c improves the mean from -19,119 to -20,198 and cuts variance by 3.2x, while F1 and F13 maintain exact 0.0.",
    )

    # =========================================================================
    # SLIDE 15: High-Dimensional Convergence, Distributions & Gain Ratios
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _add_chrome(
        s15,
        15,
        "Scalability Analysis",
        "High-Dimensional Visual Evidence: Convergence, Distributions & Gain Ratios",
        "Confirming sustained scalability advantage across D = 100 and multi-order accuracy gains",
    )

    s15.shapes.add_picture(str(ASSETS_DIR / "fig6_convergence_d100.png"), Inches(0.45), Inches(1.04), width=Inches(6.55))
    s15.shapes.add_picture(str(ASSETS_DIR / "fig7_boxplots_d100.png"), Inches(7.15), Inches(1.04), width=Inches(5.73))

    _add_rect(s15, 0.45, 6.04, 12.43, 0.92, fill=C_TEAL_BG, border=C_TEAL, border_pt=1.0)
    _add_bullets(
        s15,
        0.60,
        6.10,
        12.15,
        0.82,
        [
            ("D=100 Takeaways:", "On F10 (D=100), V5c accelerates earlier (iterations 150–1,500) and avoids erratic traps; on F18 (D=100), V5c drops mean from 4.28 to 0.80 (5.38× reduction, 30/30 wins); on F7 (D=100), median error drops over 5× (1.33 → 0.25).", C_NAVY),
        ],
        size=10.0,
        space_after=2,
    )
    _set_notes(
        s15,
        "Slide 15 pairs the 30-run mean convergence curves at D=100 on the left with boxplots and accuracy gain ratios on the right. "
        "At D=100, classical SFOA stalls above 4.0 on Penalized2 (F18) and around 1.33 median on Step (F7). QSFOA_V5c cleanly shifts the entire distribution downward—winning all 30/30 seeds on F18 (5.38x mean reduction) and cutting F7 median error more than 5x. "
        "The bottom-right chart summarizes our positive error-reduction factors across both D=30 and D=100, spanning 1.3x–5.4x at D=100 and 21.8x–3,814x at D=30.",
    )

    # =========================================================================
    # SLIDE 16: Computational Complexity, Runtime & Honest Limitations
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _add_chrome(
        s16,
        16,
        "Efficiency & Scope",
        "Computational Complexity, Runtime Cost & Honest Limitations",
        "Transparent accounting of 5-qubit simulation overhead and remaining empirical boundaries",
    )

    s16.shapes.add_picture(str(ASSETS_DIR / "fig8_runtime_complexity.png"), Inches(0.45), Inches(1.06), width=Inches(6.05))

    _card(
        s16,
        6.68,
        1.06,
        6.20,
        2.78,
        "Asymptotic Complexity & Vectorized Cost",
        [
            ("Asymptotic Order:", "Preserves classical SFOA's O(N · Tmax · D) scaling. The 5-qubit simulator adds O(32 · N) = O(N) fixed cost per iteration (independent of D!)."),
            ("Practical Overhead:", "At D = Standard (24f): 6.04s → 6.64s (+10.0%). At D = 100 (9f): 5.11s → 5.79s (+13.2%) — vastly faster than PSO/DE/LSHADE/MPA per Zhong et al. Table 9."),
            ("Evaluation Budget:", "Strictly identical 100,000 FEs (Npop = 50, Max_it = 2000)."),
        ],
        accent=C_STEEL,
        bg=C_BLUE_BG,
        item_size=9.9,
    )

    _card(
        s16,
        6.68,
        4.00,
        6.20,
        2.96,
        "Honest Limitations & Observed Edge Cases",
        [
            ("Noisy Quartic (F8):", "Stochastic random[0,1) term caps precision at ~10⁻⁴; V5c slightly wins at D=30 (p=0.61) and ties at D=100 (p=1.00)."),
            ("Schwefel (F10):", "Mean ties Baseline at D=30 (-8638 vs -8638, p=0.92) & wins numerically at D=100 (-20198 vs -19119, p=0.39) with lower Std, not yet significant at α=0.05."),
            ("Classical Benchmark Saturation:", "14/24 functions hit exact 0.0 or known optimum for both SFOA & V5c; shifted/rotated CEC 2017 & CEC 2022 suites are needed next to eliminate origin-bias."),
        ],
        accent=C_AMBER,
        bg=C_AMBER_BG,
        item_size=9.8,
    )
    _set_notes(
        s16,
        "To keep the evaluation rigorous and publication-ready, Slide 16 examines computational cost alongside honest limitations. "
        "Because our 32-element statevector simulator operates on only 5 qubits regardless of D, its cost scales as O(32*N) per iteration—independent of problem dimension D! Measured wall-clock overhead is just +10.0% at D=30 and +13.2% at D=100, keeping QSFOA_V5c lightweight compared to heavier metaheuristics like LSHADE or MPA. "
        "We also note three honest boundaries: noisy F8 is limited by its additive random term; F10 improves variance and D=100 mean without crossing p<0.05; and 14/24 classical functions saturate at origin optima—motivating our Phase 2 roadmap.",
    )

    # =========================================================================
    # SLIDE 17: Phase 2 Publication Roadmap & Supervisor Discussion
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    _add_chrome(
        s17,
        17,
        "Next Steps",
        "Phase 2 Publication Roadmap & Supervisor Alignment",
        "Targeted experiments to complete a full Q1 journal manuscript (extending Zhong et al., 2025)",
    )

    pillars = [
        ("Pillar 1: 30-Run Quantum Component Ablation",
         [
             ("Ring CNOT Proof:", "Run 30-seed paired ablation comparing QSFOA_V5c(use_entanglement=True) vs. use_entanglement=False across F1–F24 and D=100."),
             ("Mechanism Attribution:", "Quantify exact statistical contribution of (a) 5-qubit ring entanglement vs. independent product state and (b) 5-qubit Exploration vs. Subspace Tunneling."),
         ],
         C_TEAL, C_TEAL_BG),
        ("Pillar 2: CEC 2017 & CEC 2022 Suites",
         [
             ("Eliminate Origin Bias:", "Evaluate on all 29 CEC 2017 functions (Table 3) and 9 CEC 2022 functions (Table 4) featuring shifted & rotated optima."),
             ("SOTA Comparison:", "Compare directly against top performers from Zhong et al. (WFO, MPA, LSHADE, LSHADE-cnEpSin, QPSO, YDSE) using 100,000 FEs."),
         ],
         C_STEEL, C_BLUE_BG),
        ("Pillar 3: 10 Real-World Engineering Problems",
         [
             ("Section 5 Benchmarks:", "Evaluate QSFOA_V5c on Zhong et al.'s 10 constrained mechanical designs (Cantilever Beam, Welded Beam, Spring, Pressure Vessel, Speed Reducer, Car Side Impact, etc.)."),
             ("Publication Package:", "Target high-impact journal submission (e.g., Swarm and Evolutionary Computation / Neural Computing and Applications)."),
         ],
         C_NAVY, C_BG_SOFT),
    ]
    for idx, (ptitle, pitems, col, bg) in enumerate(pillars):
        x0 = 0.45 + idx * 4.20
        _card(s17, x0, 1.08, 4.02, 3.65, ptitle, pitems, accent=col, bg=bg, item_size=10.0)

    _add_rect(s17, 0.45, 4.92, 12.43, 2.02, fill=C_WHITE, border=C_NAVY, border_pt=1.3)
    _add_rect(s17, 0.45, 4.92, 12.43, 0.42, fill=C_NAVY, border=None, rounded=False)
    _add_textbox(s17, 0.62, 4.97, 12.10, 0.32, "Discussion Questions for Supervisor Feedback Today", size=12.0, color=C_WHITE, bold=True)
    _add_bullets(
        s17,
        0.65,
        5.42,
        12.00,
        1.44,
        [
            ("1. Phase 2 Priority Order:", "Should we execute the 30-run entanglement ablation (True vs False) first to lock the quantum-physics justification before running CEC 2017/2022?"),
            ("2. Benchmark Scope:", "In addition to CEC 2017/2022 at D=10/30, do you recommend extending D=500/1000 scalability (Table 8) or prioritizing the 10 constrained engineering designs?"),
            ("3. Manuscript Framing:", "Does positioning QSFOA_V5c as a dual-phase quantum-assisted extension of SFOA fit our target venue, and which 4–6 baseline optimizers should we include alongside SFOA & QPSO?"),
        ],
        size=10.3,
        space_after=6,
    )
    _set_notes(
        s17,
        "Thank you. To close, Slide 17 outlines the three Phase 2 pillars needed to turn these strong Phase 1 results into a complete Q1 journal submission: "
        "(1) a 30-run quantum entanglement ablation proving Ring CNOT beats unentangled product states; (2) full evaluation on shifted and rotated CEC 2017 and CEC 2022 suites against top SOTA competitors from the paper; and (3) validation on the 10 real-world constrained mechanical design problems from Section 5 of Zhong et al. "
        "I would appreciate your guidance on the three alignment questions at the bottom—especially execution priority and target comparator selection.",
    )

    prs.save(OUT_PPTX)
    print(f"Saved presentation ({len(prs.slides)} slides) to: {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
