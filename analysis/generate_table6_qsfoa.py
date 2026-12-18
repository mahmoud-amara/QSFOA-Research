"""
Generate Publication-Ready IEEE Table 6 & Table 6b (QSFOA_V5c 30-Run Statistics)
Modeled directly after Table 6 of Zhong et al. (2025).

Outputs:
  - paper/tables/table_6_qsfoa_stats.tex
  - Full console Markdown tables + suite-level exact-optimum & CPU time summary
"""

import math
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from qsfoa.paths import PAPER_TABLES_DIR, RESULTS_10ALGOS_DIR

CLASSICAL_F_OPT = {
    "F1": 0.0,
    "F2": 0.0,
    "F3": 0.0,
    "F4": 0.0,
    "F5": 0.0,
    "F6": 0.0,
    "F7": 0.0,
    "F8": 0.0,
    "F9": 0.0,
    "F10": -418.9828872724338 * 30.0,
    "F11": 0.0,
    "F12": -39.16616570377142 * 30.0,
    "F13": 0.0,
    "F14": 0.0,
    "F15": 0.0,
    "F16": -1.0,
    "F17": 0.0,
    "F18": 0.0,
    "F19": 0.9980038377944496,
    "F20": 0.0003074859878056045,
    "F21": -1.031628453489877,
    "F22": -10.15319967905823,
    "F23": -10.402940566818655,
    "F24": -10.536409816692043,
}

BLOCK_SIZE = 8
OPT_TOL = 1e-8


def fmt_time(val):
    """Format CPU time to 2 decimal places."""
    return f"{float(val):.2f}"


def fmt_stat(val, is_std=False):
    """Format Best/Mean/Worst/STD cleanly following Table 6 conventions."""
    val = float(val)
    if abs(val) == 0.0:
        return "0"
    if (not is_std) and abs(val + 1.0) < 1e-12:
        return "-1"
    if (not is_std) and 0.5 <= abs(val) < 15.0:
        return f"{val:.4f}"
    return f"{val:.2E}"


def load_qsfoa_suite(npz_name, suite_title, is_classical=False):
    """Load QSFOA_V5c 30-run fitness & runtime stats for every function in a suite."""
    path = RESULTS_10ALGOS_DIR / npz_name
    if not path.is_file():
        raise FileNotFoundError(f"Missing archived archive: {path}")

    with np.load(path) as z:
        algos = [str(x) for x in z["algo_names"]]
        if "QSFOA_V5c" not in algos:
            raise KeyError(f"QSFOA_V5c missing from algo_names in {path}")
        q_idx = algos.index("QSFOA_V5c")

        func_labels = [str(x) for x in z["func_labels"]]
        fit = z["fitness"][:, q_idx, :].astype(np.float64)
        times = z["times"][:, q_idx, :].astype(np.float64)

        if not (np.all(np.isfinite(fit)) and np.all(np.isfinite(times))):
            raise ValueError(f"Non-finite values found in {path}")

        if is_classical:
            f_opts = [CLASSICAL_F_OPT[fn] for fn in func_labels]
        else:
            f_opts = [float(v) for v in z["f_opts"]]

        in_table4 = (
            [bool(v) for v in z["in_sfoa_table4"]]
            if "in_sfoa_table4" in z
            else [True] * len(func_labels)
        )

    records = []
    for i, fn in enumerate(func_labels):
        v = fit[i]
        t = times[i]
        mean_val = float(np.mean(v))
        f_opt = float(f_opts[i])
        records.append({
            "func": fn,
            "best": float(np.min(v)),
            "mean": mean_val,
            "worst": float(np.max(v)),
            "std": float(np.std(v, ddof=1)),
            "cpu_total": float(np.sum(t)),
            "cpu_mean": float(np.mean(t)),
            "f_opt": f_opt,
            "err": abs(mean_val - f_opt),
            "in_table4": in_table4[i],
        })

    return {
        "title": suite_title,
        "npz_name": npz_name,
        "records": records,
    }


def _chunk_records(records, size=BLOCK_SIZE):
    return [records[i:i + size] for i in range(0, len(records), size)]


def _latex_suite_blocks(suite, mark_cec22_ext=False):
    """Build LaTeX 8-function horizontal block lines for a single suite."""
    lines = [
        rf"\multicolumn{{9}}{{l}}{{\textbf{{{suite['title']}}}}} \\",
        r"\midrule",
    ]
    blocks = _chunk_records(suite["records"], BLOCK_SIZE)
    for b_idx, block in enumerate(blocks):
        pad = BLOCK_SIZE - len(block)
        hdr_cells = ["Functions"]
        for rec in block:
            fn = rec["func"]
            if mark_cec22_ext and (not rec["in_table4"]):
                hdr_cells.append(rf"{fn}$^{{\dagger}}$")
            else:
                hdr_cells.append(fn)
        hdr_cells.extend([""] * pad)
        lines.append(" & ".join(hdr_cells) + r" \\")
        lines.append(rf"\cmidrule(lr){{2-{1 + len(block)}}}")

        metric_specs = [
            ("Best", lambda r: fmt_stat(r["best"], is_std=False)),
            ("Mean", lambda r: fmt_stat(r["mean"], is_std=False)),
            ("Worst", lambda r: fmt_stat(r["worst"], is_std=False)),
            ("STD", lambda r: fmt_stat(r["std"], is_std=True)),
            ("CPU time/s", lambda r: fmt_time(r["cpu_total"])),
        ]
        for label, getter in metric_specs:
            row_cells = [label] + [getter(rec) for rec in block] + ([""] * pad)
            lines.append(" & ".join(row_cells) + r" \\")

        if b_idx < len(blocks) - 1:
            lines.append(r"\midrule")
    return lines


def build_tex_table(caption, label, suites, footnote=None, mark_cec22_ext=False):
    """Assemble one complete IEEE booktabs table* environment."""
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
    ]
    for s_idx, suite in enumerate(suites):
        if s_idx > 0:
            lines.append(r"\midrule")
        lines.extend(_latex_suite_blocks(suite, mark_cec22_ext=(mark_cec22_ext and s_idx == len(suites) - 1)))

    if footnote:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{{footnote}}} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def lint_latex_table(tex_path):
    """Strictly verify balanced environments, zero pipes, 8-& rows, and zero unescaped _."""
    text = tex_path.read_text(encoding="utf-8")
    issues = []

    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                issues.append(f"Unbalanced environment at {m.group(0)} (stack={stack})")
            else:
                stack.pop()
    if stack:
        issues.append(f"Unclosed environments: {stack}")

    for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}", text):
        if "|" in m.group(1):
            issues.append(f"Vertical pipe found in tabular spec: {m.group(1)}")

    in_tabular = False
    for ln_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("%") or not line:
            continue
        if r"\begin{tabular}" in line:
            in_tabular = True
            continue
        if r"\end{tabular}" in line:
            in_tabular = False
            continue

        if r"\label{" not in line:
            no_math = re.sub(r"\$[^$]*\$", "", line)
            if re.search(r"(?<!\\)_", no_math):
                issues.append(f"Line {ln_no}: unescaped underscore -> {line}")

        if in_tabular and line.endswith(r"\\") and (r"\multicolumn" not in line):
            amp_count = line.count("&")
            if amp_count != 8:
                issues.append(f"Line {ln_no}: expected 8 '&', found {amp_count} -> {line}")

    if issues:
        raise AssertionError("LaTeX lint failed:\n  " + "\n  ".join(issues))
    return len(text.splitlines())


def render_markdown_suite(suite, mark_cec22_ext=False):
    """Render a suite as clean 8-function horizontal Markdown tables."""
    out = [f"\n#### {suite['title']}"]
    blocks = _chunk_records(suite["records"], BLOCK_SIZE)
    for block in blocks:
        cols = ["Metric"]
        for rec in block:
            fn = rec["func"]
            cols.append(f"{fn}*" if (mark_cec22_ext and not rec["in_table4"]) else fn)
        out.append("")
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "|".join(["---"] + ["---:" for _ in block]) + "|")
        for label, getter in [
            ("Best", lambda r: fmt_stat(r["best"], is_std=False)),
            ("Mean", lambda r: fmt_stat(r["mean"], is_std=False)),
            ("Worst", lambda r: fmt_stat(r["worst"], is_std=False)),
            ("STD", lambda r: fmt_stat(r["std"], is_std=True)),
            ("CPU time/s", lambda r: fmt_time(r["cpu_total"])),
        ]:
            out.append("| " + " | ".join([label] + [getter(r) for r in block]) + " |")
    return "\n".join(out)


def print_suite_summary(suite, include_paper9=False):
    """Print exact-optimum hits (|Mean - f_opt| <= 1e-8) and total/mean CPU time."""
    recs = suite["records"]
    exact = [r["func"] for r in recs if r["err"] <= OPT_TOL]
    tot_cpu = sum(r["cpu_total"] for r in recs)
    avg_tot_cpu = tot_cpu / len(recs)
    avg_run_cpu = float(np.mean([r["cpu_mean"] for r in recs]))
    print(
        f"  - {suite['title']:<58} | "
        f"Exact (|Mean-f*|<=1e-8): {len(exact):2d}/{len(recs):2d} {exact} | "
        f"Sum_CPU={tot_cpu:7.2f}s | Avg_Func_30Run_CPU={avg_tot_cpu:6.2f}s | Mean_t/run={avg_run_cpu:5.3f}s"
    )
    if include_paper9:
        p9 = [r for r in recs if r["in_table4"]]
        exact_p9 = [r["func"] for r in p9 if r["err"] <= OPT_TOL]
        tot_p9 = sum(r["cpu_total"] for r in p9)
        avg_p9 = tot_p9 / len(p9)
        mean_run_p9 = float(np.mean([r["cpu_mean"] for r in p9]))
        print(
            f"    -> Paper 9-Func Subset (F1-F5, F9-F12)                 | "
            f"Exact (|Mean-f*|<=1e-8): {len(exact_p9):2d}/{len(p9):2d} {exact_p9} | "
            f"Sum_CPU={tot_p9:7.2f}s | Avg_Func_30Run_CPU={avg_p9:6.2f}s | Mean_t/run={mean_run_p9:5.3f}s"
        )


def main():
    cl_d30 = load_qsfoa_suite(
        "pub_10algos_classical_d30_raw.npz",
        "Classical Benchmark Functions ($F_1$--$F_{18}$ at $D=30$, $F_{19}$--$F_{24}$ at fixed $D$)",
        is_classical=True,
    )
    c17_d10 = load_qsfoa_suite(
        "pub_10algos_cec2017_d10_raw.npz",
        "CEC 2017 Benchmark Functions ($D=10$, $F_1, F_3$--$F_{30}$)",
        is_classical=False,
    )
    c22_d10 = load_qsfoa_suite(
        "pub_10algos_cec2022_d10_raw.npz",
        "CEC 2022 Benchmark Functions ($D=10$, $F_1$--$F_{12}$)",
        is_classical=False,
    )
    c17_d30 = load_qsfoa_suite(
        "pub_10algos_cec2017_d30_raw.npz",
        "CEC 2017 Benchmark Functions ($D=30$, $F_1, F_3$--$F_{30}$)",
        is_classical=False,
    )
    c22_d20 = load_qsfoa_suite(
        "pub_10algos_cec2022_d20_raw.npz",
        "CEC 2022 Benchmark Functions ($D=20$, $F_1$--$F_{12}$)",
        is_classical=False,
    )

    tex_main = build_tex_table(
        caption=r"Statistical results of Q-SFOA (\texttt{QSFOA\_V5c}) in solving the 65 baseline benchmark functions (30 independent runs, $N_{\mathrm{pop}}=50$, $T_{\max}=2000$; CPU time/s denotes cumulative wall-clock seconds over 30 runs).",
        label="tab:table6_qsfoa",
        suites=[cl_d30, c17_d10, c22_d10],
        footnote=r"$^{\dagger}$Extended CEC 2022 hybrid functions ($F_6$--$F_8$) beyond the 9-function CEC 2022 subset evaluated in Zhong et al.\ (2025).",
        mark_cec22_ext=True,
    )

    tex_ext = build_tex_table(
        caption=r"Statistical results of Q-SFOA (\texttt{QSFOA\_V5c}) on the 41 extended high-complexity benchmark functions (CEC 2017 $D=30$ and CEC 2022 $D=20$, 30 independent runs, $N_{\mathrm{pop}}=50$, $T_{\max}=2000$; CPU time/s denotes cumulative wall-clock seconds over 30 runs).",
        label="tab:table6b_qsfoa_extended",
        suites=[c17_d30, c22_d20],
        footnote=None,
        mark_cec22_ext=False,
    )

    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_tex = PAPER_TABLES_DIR / "table_6_qsfoa_stats.tex"
    out_tex.write_text(tex_main + "\n\n" + tex_ext + "\n", encoding="utf-8")

    n_lines = lint_latex_table(out_tex)
    print(f"[LINT PASS] {out_tex} | lines={n_lines} | size={out_tex.stat().st_size / 1024:.2f} KB | issues=0")

    print("\n" + "=" * 96)
    print("TABLE 6 (MAIN — 65 BASELINE FUNCTIONS)")
    print("=" * 96)
    print(render_markdown_suite(cl_d30))
    print(render_markdown_suite(c17_d10))
    print(render_markdown_suite(c22_d10, mark_cec22_ext=True))
    print("\n* Extended CEC 2022 hybrid functions (F6-F8) beyond the 9-function subset in Zhong et al. (2025).")

    print("\n" + "=" * 96)
    print("TABLE 6b (EXTENDED HIGH-COMPLEXITY DIMENSIONS — 41 FUNCTIONS)")
    print("=" * 96)
    print(render_markdown_suite(c17_d30))
    print(render_markdown_suite(c22_d20))

    print("\n" + "=" * 96)
    print("PROSE SUMMARY — EXACT/NEAR-EXACT OPTIMA (|Mean - f_opt| <= 1e-8) & CPU TIME SUMMARY")
    print("=" * 96)
    print_suite_summary(cl_d30)
    print_suite_summary(c17_d10)
    print_suite_summary(c22_d10, include_paper9=True)
    print_suite_summary(c17_d30)
    print_suite_summary(c22_d20)


if __name__ == "__main__":
    main()
