"""Phase 3A Component Ablation Study (30 runs, D=30, 16 Functions, 5 Variants)."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import concurrent.futures
import csv
import sys
import time
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from qsfoa.ablation import ABLATION_VARIANTS, VARIANT_NAMES
from qsfoa.benchmarks.cec2017 import get_cec2017_function
from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.paths import RESULTS_ABLATION_DIR
from qsfoa.rng import MatlabRNG

Npop = 50
Max_it = 2000
num_runs = 30
DIM = 30
WILCOXON_ZERO_TOL = 1e-12
CLASSIC_TIE_TOL = 1e-15
CEC_TIE_TOL = 1e-8
ALPHA = 0.05

SUITE_SPEC = [
    ("Classic_F6", "Classic", "F6", "Unimodal"),
    ("Classic_F7", "Classic", "F7", "Unimodal"),
    ("Classic_F10", "Classic", "F10", "Multimodal"),
    ("Classic_F12", "Classic", "F12", "Multimodal"),
    ("Classic_F17", "Classic", "F17", "Multimodal"),
    ("Classic_F18", "Classic", "F18", "Multimodal"),
    ("CEC17_F1", "CEC2017", 1, "Unimodal"),
    ("CEC17_F5", "CEC2017", 5, "Multimodal"),
    ("CEC17_F6", "CEC2017", 6, "Multimodal"),
    ("CEC17_F9", "CEC2017", 9, "Multimodal"),
    ("CEC17_F12", "CEC2017", 12, "Hybrid"),
    ("CEC17_F13", "CEC2017", 13, "Hybrid"),
    ("CEC17_F15", "CEC2017", 15, "Hybrid"),
    ("CEC17_F21", "CEC2017", 21, "Composition"),
    ("CEC17_F26", "CEC2017", 26, "Composition"),
    ("CEC17_F30", "CEC2017", 30, "Composition"),
]

HEAVY_FIRST_ORDER = [
    "CEC17_F30",
    "CEC17_F26",
    "CEC17_F21",
    "Classic_F17",
    "Classic_F18",
    "CEC17_F15",
    "CEC17_F13",
    "CEC17_F12",
    "CEC17_F9",
    "CEC17_F6",
    "CEC17_F5",
    "CEC17_F1",
    "Classic_F12",
    "Classic_F10",
    "Classic_F7",
    "Classic_F6",
]
ALL_LABELS = [spec[0] for spec in SUITE_SPEC]
assert len(HEAVY_FIRST_ORDER) == len(SUITE_SPEC) == 16
assert set(HEAVY_FIRST_ORDER) == set(ALL_LABELS)

COMP_TARGETS = ["Base", "PQC_Only", "NoPQC", "NoCNOT"]

RESULTS_ABLATION_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c.csv"
OUT_NPZ = RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c_raw.npz"


def run_ablation_task(task):
    """Run all 5 ablation variants on one (suite, func_idx, func_id, seed)."""
    suite, func_idx, func_id, seed = task
    num_variants = len(ABLATION_VARIANTS)
    fit_arr = np.empty(num_variants, dtype=np.float64)
    curve_arr = np.empty((num_variants, Max_it), dtype=np.float64)
    time_arr = np.empty(num_variants, dtype=np.float64)

    if suite == "CEC2017":
        lb, ub, dim_out, fobj, _ = get_cec2017_function(func_id, DIM)
        for v_idx, (_, fn) in enumerate(ABLATION_VARIANTS):
            rng_v = MatlabRNG(seed)
            t0 = time.perf_counter()
            _, fval, curve = fn(Npop, Max_it, lb, ub, dim_out, fobj, rng_v)
            elapsed = time.perf_counter() - t0
            fit_arr[v_idx] = float(fval)
            curve_arr[v_idx, :] = curve
            time_arr[v_idx] = float(elapsed)
    elif suite == "Classic":
        for v_idx, (_, fn) in enumerate(ABLATION_VARIANTS):
            rng_v = MatlabRNG(seed)
            lb, ub, nD, fobj = Get_Functions_details(func_id, rng_v)
            t0 = time.perf_counter()
            _, fval, curve = fn(Npop, Max_it, lb, ub, DIM if nD != DIM else nD, fobj, rng_v)
            elapsed = time.perf_counter() - t0
            fit_arr[v_idx] = float(fval)
            curve_arr[v_idx, :] = curve
            time_arr[v_idx] = float(elapsed)
    else:
        raise ValueError(f"Unknown suite: {suite}")

    return func_idx, seed, fit_arr, curve_arr, time_arr


def _compute_wilcoxon(other_vals, full_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if np.all(np.abs(other_vals - full_vals) <= WILCOXON_ZERO_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(other_vals, full_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify_sig(other_mean, full_mean, p_val, tie_tol):
    """Return '+' if Full is significantly better, '-' if worse, else '='."""
    if p_val < ALPHA and full_mean < other_mean - tie_tol:
        return "+"
    if p_val < ALPHA and full_mean > other_mean + tie_tol:
        return "-"
    return "="


def _fmt_num(val):
    """Format floating-point metric concisely."""
    if abs(val) < 1e-30:
        return "0.0000e+00"
    if abs(val) >= 1e4 or (abs(val) > 0 and abs(val) < 1e-3):
        return f"{val:.4e}"
    return f"{val:.4f}"


def main():
    num_funcs = len(SUITE_SPEC)
    num_variants = len(VARIANT_NAMES)
    label_to_idx = {spec[0]: idx for idx, spec in enumerate(SUITE_SPEC)}

    tasks = []
    for label in HEAVY_FIRST_ORDER:
        f_idx = label_to_idx[label]
        _, suite, func_id, _ = SUITE_SPEC[f_idx]
        for seed in range(num_runs):
            tasks.append((suite, f_idx, func_id, seed))

    total_tasks = len(tasks)
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    print(
        f"Starting Phase 3A Component Ablation Study: {num_funcs} functions x "
        f"{num_variants} variants x {num_runs} runs (D={DIM}, Npop={Npop}, Max_it={Max_it})"
    )
    print(f"Total paired tasks: {total_tasks} | Workers: {max_workers}")

    fitness = np.empty((num_funcs, num_variants, num_runs), dtype=np.float64)
    curve_sums = np.zeros((num_funcs, num_variants, Max_it), dtype=np.float64)
    times = np.empty((num_funcs, num_variants, num_runs), dtype=np.float64)

    t_start = time.perf_counter()
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for f_idx, seed, fit_arr, curve_arr, time_arr in executor.map(run_ablation_task, tasks):
            fitness[f_idx, :, seed] = fit_arr
            curve_sums[f_idx, :, :] += curve_arr
            times[f_idx, :, seed] = time_arr
            completed += 1
            if completed % 30 == 0 or completed == total_tasks:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  Progress: {completed:3d}/{total_tasks} tasks "
                    f"({100.0 * completed / total_tasks:5.1f}%) | Elapsed: {elapsed:6.1f}s",
                    flush=True,
                )

    mean_curves = curve_sums / float(num_runs)

    # Save raw arrays
    np.savez(
        OUT_NPZ,
        func_labels=np.array(ALL_LABELS),
        variant_names=np.array(VARIANT_NAMES),
        fitness=fitness,
        mean_curves=mean_curves,
        times=times,
    )

    # Aggregate statistics & tests
    means = np.mean(fitness, axis=2)
    stds = np.std(fitness, axis=2, ddof=1)
    bests = np.min(fitness, axis=2)
    medians = np.median(fitness, axis=2)
    mean_times = np.mean(times, axis=2)

    full_idx = VARIANT_NAMES.index("Full")
    p_vals = np.ones((num_funcs, len(COMP_TARGETS)), dtype=np.float64)
    sigs = [["" for _ in COMP_TARGETS] for _ in range(num_funcs)]
    ranks = np.empty((num_funcs, num_variants), dtype=np.float64)

    for f_idx, (label, suite, _, _) in enumerate(SUITE_SPEC):
        tie_tol = CLASSIC_TIE_TOL if suite == "Classic" else CEC_TIE_TOL
        ranks[f_idx, :] = rankdata(means[f_idx, :], method="average")
        for c_idx, target in enumerate(COMP_TARGETS):
            t_idx = VARIANT_NAMES.index(target)
            p = _compute_wilcoxon(fitness[f_idx, t_idx, :], fitness[f_idx, full_idx, :])
            p_vals[f_idx, c_idx] = p
            sigs[f_idx][c_idx] = _classify_sig(means[f_idx, t_idx], means[f_idx, full_idx], p, tie_tol)

    # Save summary CSV
    header = ["Func", "Suite", "Category", "Dim"]
    for v_name in VARIANT_NAMES:
        header.extend([f"{v_name}_Mean", f"{v_name}_Std", f"{v_name}_Best", f"{v_name}_Median", f"{v_name}_Mean_Time_s"])
    for target in COMP_TARGETS:
        header.extend([f"p_Full_vs_{target}", f"Sig_Full_vs_{target}"])
    for v_name in VARIANT_NAMES:
        header.append(f"Rank_{v_name}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for f_idx, (label, suite, _, cat) in enumerate(SUITE_SPEC):
            row = [label, suite, cat, DIM]
            for v_idx in range(num_variants):
                row.extend([
                    f"{means[f_idx, v_idx]:.10e}",
                    f"{stds[f_idx, v_idx]:.10e}",
                    f"{bests[f_idx, v_idx]:.10e}",
                    f"{medians[f_idx, v_idx]:.10e}",
                    f"{mean_times[f_idx, v_idx]:.6f}",
                ])
            for c_idx in range(len(COMP_TARGETS)):
                row.extend([f"{p_vals[f_idx, c_idx]:.6e}", sigs[f_idx][c_idx]])
            for v_idx in range(num_variants):
                row.append(f"{ranks[f_idx, v_idx]:.4f}")
            writer.writerow(row)

    # Print Table 1: Accuracy Means
    print("\n" + "=" * 100)
    print("TABLE 1: ABLATION ACCURACY MEANS (30 RUNS, D = 30)")
    print("=" * 100)
    t1_hdr = (
        f"{'Func':<12} | {'Base_Mean':>13} | {'PQC_Only_Mean':>13} | "
        f"{'NoPQC_Mean':>13} | {'NoCNOT_Mean':>13} | {'Full_V5c_Mean':>13}"
    )
    print(t1_hdr)
    print("-" * len(t1_hdr))
    for f_idx, (label, _, _, _) in enumerate(SUITE_SPEC):
        if f_idx == 6:
            print("-" * len(t1_hdr))
        print(
            f"{label:<12} | {_fmt_num(means[f_idx, 0]):>13} | {_fmt_num(means[f_idx, 1]):>13} | "
            f"{_fmt_num(means[f_idx, 2]):>13} | {_fmt_num(means[f_idx, 3]):>13} | {_fmt_num(means[f_idx, 4]):>13}"
        )

    # Print Table 2: Wilcoxon p & Sig (Full vs Variants)
    print("\n" + "=" * 100)
    print("TABLE 2: WILCOXON SIGNED-RANK TEST (FULL V5c vs ABLATED VARIANTS, alpha = 0.05)")
    print("=" * 100)
    t2_hdr = (
        f"{'Func':<12} | {'vs Base (p, Sig)':>18} | {'vs PQC_Only (p, Sig)':>20} | "
        f"{'vs NoPQC (p, Sig)':>18} | {'vs NoCNOT (p, Sig)':>19}"
    )
    print(t2_hdr)
    print("-" * len(t2_hdr))
    for f_idx, (label, _, _, _) in enumerate(SUITE_SPEC):
        if f_idx == 6:
            print("-" * len(t2_hdr))
        cells = [
            f"{p_vals[f_idx, c_idx]:.3e} ({sigs[f_idx][c_idx]})"
            for c_idx in range(len(COMP_TARGETS))
        ]
        print(
            f"{label:<12} | {cells[0]:>18} | {cells[1]:>20} | "
            f"{cells[2]:>18} | {cells[3]:>19}"
        )

    # Print Final Summary Block
    print("\n" + "=" * 100)
    print("FINAL ABLATION STATISTICAL SUMMARY (D = 30, 30 RUNS)")
    print("=" * 100)

    print("\n1. Pairwise Wilcoxon (+ / = / -) at alpha = 0.05 (Full vs Variant):")
    subsets = [
        ("Classical (6)", range(0, 6)),
        ("CEC 2017 (10)", range(6, 16)),
        ("Overall  (16)", range(0, 16)),
    ]
    for c_idx, target in enumerate(COMP_TARGETS):
        parts = []
        for s_name, s_range in subsets:
            plus = sum(1 for f in s_range if sigs[f][c_idx] == "+")
            eq = sum(1 for f in s_range if sigs[f][c_idx] == "=")
            minus = sum(1 for f in s_range if sigs[f][c_idx] == "-")
            parts.append(f"{s_name}: {plus:2d} / {eq:2d} / {minus:2d}")
        print(f"  Full vs {target:<8} ->  " + "  |  ".join(parts))

    print("\n2. Friedman Average Ranks across Variants (1.00 = Best):")
    rank_hdr = f"{'Subset':<15} | " + " | ".join(f"{v:>10}" for v in VARIANT_NAMES)
    print("  " + rank_hdr)
    print("  " + "-" * len(rank_hdr))
    for s_name, s_range in subsets:
        avg_r = np.mean(ranks[list(s_range), :], axis=0)
        print(f"  {s_name:<15} | " + " | ".join(f"{r:10.4f}" for r in avg_r))

    chi2, friedman_p = friedmanchisquare(
        means[:, 0], means[:, 1], means[:, 2], means[:, 3], means[:, 4]
    )
    print(f"  Friedman Test (Combined 16 funcs): chi2 = {chi2:.4f}, p = {friedman_p:.6e}")

    print("\n3. Runtime & Overhead Comparison (Average across 480 runs):")
    avg_times = np.mean(mean_times, axis=0)
    base_avg_t = avg_times[0]
    for v_idx, v_name in enumerate(VARIANT_NAMES):
        overhead_pct = ((avg_times[v_idx] - base_avg_t) / base_avg_t) * 100.0
        print(f"  {v_name:<10}: Mean_Time = {avg_times[v_idx]:.4f} s  ({overhead_pct:+6.2f}% vs Base)")

    total_elapsed = time.perf_counter() - t_start
    print(f"\nTotal Wall-Clock Time: {total_elapsed:.2f}s ({total_elapsed / 60.0:.2f} min)")
    print(f"Saved CSV: {OUT_CSV}")
    print(f"Saved NPZ: {OUT_NPZ}")


if __name__ == "__main__":
    main()
