"""Phase 2 Publication Suite: Official CEC 2017 (29 funcs, 30 runs) at D=10 and D=30."""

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

from qsfoa.benchmarks.cec2017 import CEC2017_FUNCS, get_cec2017_function
from qsfoa.paths import RESULTS_CEC2017_DIR
from qsfoa.qsfoa_v5c import QSFOA_V5c
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

Npop = 50
Max_it = 2000
num_runs = 30
WILCOXON_ZERO_TOL = 1e-12
WTL_TIE_TOL = 1e-8
ALPHA_05 = 0.05
ALPHA_01 = 0.01

HEAVY_PREFIX = [30, 19, 27, 26, 24, 28, 23, 29, 22, 25, 21, 6, 20, 17]
HEAVY_FIRST_ORDER = HEAVY_PREFIX + [f for f in CEC2017_FUNCS if f not in HEAVY_PREFIX]
assert len(HEAVY_FIRST_ORDER) == len(CEC2017_FUNCS) == 29
assert set(HEAVY_FIRST_ORDER) == set(CEC2017_FUNCS)

CATEGORIES = [
    ("Unimodal", [1, 3]),
    ("Multimodal", list(range(4, 11))),
    ("Hybrid", list(range(11, 21))),
    ("Composition", list(range(21, 31))),
]

RESULTS_CEC2017_DIR.mkdir(parents=True, exist_ok=True)
D10_CSV = RESULTS_CEC2017_DIR / "pub_cec2017_d10_v5c.csv"
D10_NPZ = RESULTS_CEC2017_DIR / "pub_cec2017_d10_v5c_raw.npz"
D30_CSV = RESULTS_CEC2017_DIR / "pub_cec2017_d30_v5c.csv"
D30_NPZ = RESULTS_CEC2017_DIR / "pub_cec2017_d30_v5c_raw.npz"


def _get_category(func_num):
    """Return CEC 2017 family name for func_num."""
    for name, nums in CATEGORIES:
        if func_num in nums:
            return name
    raise ValueError(f"Unknown CEC 2017 function number: {func_num}")


def run_paired_task(args):
    """Execute one paired (SFOA, QSFOA_V5c) run for (func_idx, func_num, dim, seed)."""
    func_idx, func_num, dim, seed = args
    lb, ub, dim_out, fobj, _ = get_cec2017_function(func_num, dim)

    rng_b = MatlabRNG(seed)
    t0 = time.perf_counter()
    _, base_best, base_curve = SFOA(Npop, Max_it, lb, ub, dim_out, fobj, rng_b)
    base_time = time.perf_counter() - t0

    rng_q = MatlabRNG(seed)
    t1 = time.perf_counter()
    _, v5c_best, v5c_curve = QSFOA_V5c(Npop, Max_it, lb, ub, dim_out, fobj, rng_q)
    v5c_time = time.perf_counter() - t1

    return (
        func_idx,
        seed,
        float(base_best),
        base_curve,
        float(base_time),
        float(v5c_best),
        v5c_curve,
        float(v5c_time),
    )


def _compute_wilcoxon(base_vals, v5c_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(base_vals - v5c_vals) <= WILCOXON_ZERO_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(base_vals, v5c_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify(base_mean, v5c_mean, p_val):
    """Classify WTL (tol=1e-8) and +/-/= significance at alpha=0.05 and alpha=0.01."""
    if v5c_mean < base_mean - WTL_TIE_TOL:
        wtl = "Win"
    elif v5c_mean > base_mean + WTL_TIE_TOL:
        wtl = "Loss"
    else:
        wtl = "Tie"

    def _sig_at(alpha):
        if p_val < alpha and v5c_mean < base_mean - WTL_TIE_TOL:
            return "+"
        if p_val < alpha and v5c_mean > base_mean + WTL_TIE_TOL:
            return "-"
        return "="

    return wtl, _sig_at(ALPHA_05), _sig_at(ALPHA_01)


def _run_cec_part(executor, part_label, dim, csv_path, npz_path):
    """Run all 29 CEC 2017 functions at `dim` for 30 runs, checkpoint CSV/NPZ, and print summary."""
    num_funcs = len(CEC2017_FUNCS)
    func_index_map = {fn: idx for idx, fn in enumerate(CEC2017_FUNCS)}
    tasks = [
        (func_index_map[fn], fn, dim, seed)
        for fn in HEAVY_FIRST_ORDER
        for seed in range(num_runs)
    ]
    total_tasks = len(tasks)

    f_opts = np.array([100.0 * fn for fn in CEC2017_FUNCS], dtype=np.float64)
    base_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v5c_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    base_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    v5c_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    base_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v5c_times = np.zeros((num_funcs, num_runs), dtype=np.float64)

    print(
        f"\nStarting {part_label} (dim={dim}, funcs={num_funcs}, runs={num_runs}, "
        f"total_tasks={total_tasks})...",
        flush=True,
    )

    part_start = time.perf_counter()
    completed = 0
    futures = [executor.submit(run_paired_task, task) for task in tasks]
    for fut in concurrent.futures.as_completed(futures):
        (
            f_idx,
            seed,
            b_best,
            b_curve,
            b_time,
            q_best,
            q_curve,
            q_time,
        ) = fut.result()

        base_fitness[f_idx, seed] = b_best
        v5c_fitness[f_idx, seed] = q_best
        base_curve_sum[f_idx, :] += b_curve
        v5c_curve_sum[f_idx, :] += q_curve
        base_times[f_idx, seed] = b_time
        v5c_times[f_idx, seed] = q_time
        completed += 1

        if completed % 30 == 0 or completed == total_tasks:
            elapsed = time.perf_counter() - part_start
            eta = (elapsed / completed) * (total_tasks - completed)
            pct = 100.0 * completed / total_tasks
            print(
                f"[{part_label}] {completed:3d}/{total_tasks} ({pct:5.1f}%) | "
                f"Elapsed={elapsed:7.1f}s | ETA={eta:6.1f}s",
                flush=True,
            )

    wall_time_s = time.perf_counter() - part_start
    base_mean_curves = base_curve_sum / float(num_runs)
    v5c_mean_curves = v5c_curve_sum / float(num_runs)

    wilcoxon_p = np.zeros(num_funcs, dtype=np.float64)
    wtl_list = []
    sig05_list = []
    sig01_list = []
    rows = []

    for f_idx, fn in enumerate(CEC2017_FUNCS):
        f_opt = float(f_opts[f_idx])
        b_vals = base_fitness[f_idx]
        q_vals = v5c_fitness[f_idx]

        b_best = float(np.min(b_vals))
        b_mean = float(np.mean(b_vals))
        b_err = b_mean - f_opt
        b_std = float(np.std(b_vals, ddof=1))
        b_worst = float(np.max(b_vals))
        b_median = float(np.median(b_vals))
        b_tot_t = float(np.sum(base_times[f_idx]))
        b_mean_t = float(np.mean(base_times[f_idx]))

        q_best = float(np.min(q_vals))
        q_mean = float(np.mean(q_vals))
        q_err = q_mean - f_opt
        q_std = float(np.std(q_vals, ddof=1))
        q_worst = float(np.max(q_vals))
        q_median = float(np.median(q_vals))
        q_tot_t = float(np.sum(v5c_times[f_idx]))
        q_mean_t = float(np.mean(v5c_times[f_idx]))

        p_val = _compute_wilcoxon(b_vals, q_vals)
        wtl, sig05, sig01 = _classify(b_mean, q_mean, p_val)

        wilcoxon_p[f_idx] = p_val
        wtl_list.append(wtl)
        sig05_list.append(sig05)
        sig01_list.append(sig01)

        rows.append(
            {
                "Func": f"F{fn}",
                "FuncNum": fn,
                "Category": _get_category(fn),
                "Dim": dim,
                "f_opt": f_opt,
                "Base_Best": b_best,
                "Base_Mean": b_mean,
                "Base_Mean_Err": b_err,
                "Base_Std": b_std,
                "Base_Worst": b_worst,
                "Base_Median": b_median,
                "Base_Total_Time_s": b_tot_t,
                "Base_Mean_Time_s": b_mean_t,
                "V5c_Best": q_best,
                "V5c_Mean": q_mean,
                "V5c_Mean_Err": q_err,
                "V5c_Std": q_std,
                "V5c_Worst": q_worst,
                "V5c_Median": q_median,
                "V5c_Total_Time_s": q_tot_t,
                "V5c_Mean_Time_s": q_mean_t,
                "Wilcoxon_p": p_val,
                "WTL": wtl,
                "Sig_05": sig05,
                "Sig_01": sig01,
            }
        )

    with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Category",
                "Dim",
                "f_opt",
                "Base_Best",
                "Base_Mean",
                "Base_Mean_Err",
                "Base_Std",
                "Base_Worst",
                "Base_Median",
                "Base_Total_Time_s",
                "Base_Mean_Time_s",
                "V5c_Best",
                "V5c_Mean",
                "V5c_Mean_Err",
                "V5c_Std",
                "V5c_Worst",
                "V5c_Median",
                "V5c_Total_Time_s",
                "V5c_Mean_Time_s",
                "Wilcoxon_p",
                "WTL",
                "Sig_05",
                "Sig_01",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["Func"],
                    r["Category"],
                    r["Dim"],
                    repr(r["f_opt"]),
                    repr(r["Base_Best"]),
                    repr(r["Base_Mean"]),
                    repr(r["Base_Mean_Err"]),
                    repr(r["Base_Std"]),
                    repr(r["Base_Worst"]),
                    repr(r["Base_Median"]),
                    f"{r['Base_Total_Time_s']:.6f}",
                    f"{r['Base_Mean_Time_s']:.6f}",
                    repr(r["V5c_Best"]),
                    repr(r["V5c_Mean"]),
                    repr(r["V5c_Mean_Err"]),
                    repr(r["V5c_Std"]),
                    repr(r["V5c_Worst"]),
                    repr(r["V5c_Median"]),
                    f"{r['V5c_Total_Time_s']:.6f}",
                    f"{r['V5c_Mean_Time_s']:.6f}",
                    repr(r["Wilcoxon_p"]),
                    r["WTL"],
                    r["Sig_05"],
                    r["Sig_01"],
                ]
            )

    np.savez(
        npz_path,
        funcs=np.array([f"F{fn}" for fn in CEC2017_FUNCS]),
        func_nums=np.array(CEC2017_FUNCS, dtype=np.int64),
        f_opts=f_opts,
        dim=np.int64(dim),
        base_fitness=base_fitness,
        v5c_fitness=v5c_fitness,
        base_mean_curves=base_mean_curves,
        v5c_mean_curves=v5c_mean_curves,
        base_times=base_times,
        v5c_times=v5c_times,
        wilcoxon_p=wilcoxon_p,
        wtl=np.array(wtl_list),
        sig_05=np.array(sig05_list),
        sig_01=np.array(sig01_list),
        seeds=np.arange(num_runs, dtype=np.int64),
        Npop=np.int64(Npop),
        Max_it=np.int64(Max_it),
        num_runs=np.int64(num_runs),
        wall_time_s=np.float64(wall_time_s),
    )

    header = (
        f"{'Func':<4} {'f_opt':>7} {'Base_Best':>12} {'V5c_Best':>12} "
        f"{'Base_Mean':>12} {'V5c_Mean':>12} {'Base_Std':>12} {'V5c_Std':>12} "
        f"{'Wilcoxon p':>11} {'WTL':>5} {'Sig(0.05)':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(f"{part_label} (dim={dim}, Npop={Npop}, Max_it={Max_it}, runs={num_runs}): Classical SFOA vs QSFOA_V5c")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        p_str = f"{r['Wilcoxon_p']:>11.3e}" if np.isfinite(r["Wilcoxon_p"]) else f"{'N/A':>11}"
        print(
            f"{r['Func']:<4} {r['f_opt']:>7.1f} "
            f"{r['Base_Best']:>12.4e} {r['V5c_Best']:>12.4e} "
            f"{r['Base_Mean']:>12.4e} {r['V5c_Mean']:>12.4e} "
            f"{r['Base_Std']:>12.4e} {r['V5c_Std']:>12.4e} "
            f"{p_str} {r['WTL']:>5} {r['Sig_05']:>9}"
        )
    print(sep)

    wins = [r["Func"] for r in rows if r["WTL"] == "Win"]
    ties = [r["Func"] for r in rows if r["WTL"] == "Tie"]
    losses = [r["Func"] for r in rows if r["WTL"] == "Loss"]

    pos05 = [r["Func"] for r in rows if r["Sig_05"] == "+"]
    eq05 = [r["Func"] for r in rows if r["Sig_05"] == "="]
    neg05 = [r["Func"] for r in rows if r["Sig_05"] == "-"]

    pos01 = [r["Func"] for r in rows if r["Sig_01"] == "+"]
    eq01 = [r["Func"] for r in rows if r["Sig_01"] == "="]
    neg01 = [r["Func"] for r in rows if r["Sig_01"] == "-"]

    avg_base_t = float(np.mean(base_times))
    avg_v5c_t = float(np.mean(v5c_times))
    overhead_pct = 100.0 * (avg_v5c_t - avg_base_t) / avg_base_t if avg_base_t > 0 else 0.0

    print(
        f"Overall Mean W/T/L (tol={WTL_TIE_TOL:.0e}): "
        f"{len(wins)} Win / {len(ties)} Tie / {len(losses)} Loss"
    )
    print(
        f"Wilcoxon (+ / = / -) at alpha={ALPHA_05}: "
        f"{len(pos05)} (+) / {len(eq05)} (=) / {len(neg05)} (-)"
    )
    print(f"  (+) alpha=0.05: {', '.join(pos05) if pos05 else 'None'}")
    print(f"  (-) alpha=0.05: {', '.join(neg05) if neg05 else 'None'}")
    print(
        f"Wilcoxon (+ / = / -) at alpha={ALPHA_01}: "
        f"{len(pos01)} (+) / {len(eq01)} (=) / {len(neg01)} (-)"
    )
    print(f"  (+) alpha=0.01: {', '.join(pos01) if pos01 else 'None'}")
    print(f"  (-) alpha=0.01: {', '.join(neg01) if neg01 else 'None'}")
    print("Category Breakdown (alpha=0.05):")
    for cat_name, nums in CATEGORIES:
        cat_rows = [r for r in rows if r["FuncNum"] in nums]
        c_pos = sum(1 for r in cat_rows if r["Sig_05"] == "+")
        c_eq = sum(1 for r in cat_rows if r["Sig_05"] == "=")
        c_neg = sum(1 for r in cat_rows if r["Sig_05"] == "-")
        print(f"  {cat_name:<12} ({len(cat_rows):2d} funcs): {c_pos} (+) / {c_eq} (=) / {c_neg} (-)")
    print(
        f"Avg Per-Run Runtime : Base={avg_base_t:.4f}s | V5c={avg_v5c_t:.4f}s "
        f"(Overhead: {overhead_pct:+.2f}%)"
    )
    print(f"{part_label} Wall-Clock: {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved Summary CSV   : {csv_path}")
    print(f"Saved Raw Data NPZ  : {npz_path}", flush=True)

    return wall_time_s


def main():
    """Run Part A (D=10) then Part B (D=30) sequentially over 29 CEC 2017 functions."""
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    print(
        f"Phase 2 Publication Suite: Official CEC 2017 (SFOA vs QSFOA_V5c) | "
        f"Npop={Npop}, Max_it={Max_it}, runs={num_runs}, workers={max_workers}",
        flush=True,
    )

    total_start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        part_a_time = _run_cec_part(
            executor=executor,
            part_label="Part A - CEC 2017 D=10",
            dim=10,
            csv_path=D10_CSV,
            npz_path=D10_NPZ,
        )
        part_b_time = _run_cec_part(
            executor=executor,
            part_label="Part B - CEC 2017 D=30",
            dim=30,
            csv_path=D30_CSV,
            npz_path=D30_NPZ,
        )

    combined_time = time.perf_counter() - total_start
    print("\n" + "=" * 72)
    print("Combined Wall-Clock Summary (Official CEC 2017)")
    print(f"  Workers Used : {max_workers}")
    print(f"  Part A (D=10): {part_a_time:.3f} s ({part_a_time / 60.0:.2f} min)")
    print(f"  Part B (D=30): {part_b_time:.3f} s ({part_b_time / 60.0:.2f} min)")
    print(f"  Combined Time: {combined_time:.3f} s ({combined_time / 60.0:.2f} min)")
    print("=" * 72)


if __name__ == "__main__":
    main()
