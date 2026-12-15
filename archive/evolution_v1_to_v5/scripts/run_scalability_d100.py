"""High-dimensional scalability benchmark at D=100: Classical SFOA vs QSFOA_V4."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import concurrent.futures
import csv
from pathlib import Path
import time
import warnings

import numpy as np

from Get_Functions_details import Get_Functions_details
from QSFOA_V4 import QSFOA_V4
from SFOA import SFOA
from sfoa_rng import MatlabRNG

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

FUNCS = ["F6", "F7", "F8", "F10", "F12", "F17", "F18"]
HEAVY_FIRST_ORDER = ["F17", "F18", "F6", "F7", "F8", "F10", "F12"]
assert len(HEAVY_FIRST_ORDER) == len(FUNCS) and set(HEAVY_FIRST_ORDER) == set(FUNCS)

TARGET_DIM = 100
Npop = 50
Max_it = 2000
num_runs = 30
TIE_TOL = 1e-15
ALPHA = 0.05
GP_MAX = 0.70
GP_MIN = 0.30

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "scalability_d100_base_vs_v4.csv"
NPZ_PATH = BASE_DIR / "scalability_d100_raw_data.npz"


def run_paired_task(task):
    """Execute one paired (Baseline SFOA, QSFOA_V4) run at D=100 for (func_idx, func_name, seed)."""
    func_idx, func_name, seed = task

    rng_base = MatlabRNG(seed)
    lb, ub, _, fobj_base = Get_Functions_details(func_name, rng_base)
    t0 = time.perf_counter()
    _, base_fval, base_curve = SFOA(
        Npop, Max_it, lb, ub, TARGET_DIM, fobj_base, rng_base
    )
    base_time = time.perf_counter() - t0

    rng_v4 = MatlabRNG(seed)
    lb_v4, ub_v4, _, fobj_v4 = Get_Functions_details(func_name, rng_v4)
    t1 = time.perf_counter()
    _, v4_fval, v4_curve = QSFOA_V4(
        Npop,
        Max_it,
        lb_v4,
        ub_v4,
        TARGET_DIM,
        fobj_v4,
        rng_v4,
        use_entanglement=True,
        gp_max=GP_MAX,
        gp_min=GP_MIN,
    )
    v4_time = time.perf_counter() - t1

    return (
        func_idx,
        seed,
        float(base_fval),
        float(v4_fval),
        base_curve,
        v4_curve,
        float(base_time),
        float(v4_time),
    )


def _compute_wilcoxon(base_vals, v4_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(base_vals - v4_vals) <= TIE_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(base_vals, v4_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def main():
    """Run all 210 paired D=100 tasks in parallel, compute statistics, and save outputs."""
    num_funcs = len(FUNCS)
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    func_index_map = {fn: idx for idx, fn in enumerate(FUNCS)}

    tasks = [
        (func_index_map[fn], fn, seed)
        for fn in HEAVY_FIRST_ORDER
        for seed in range(num_runs)
    ]
    total_tasks = len(tasks)

    base_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v4_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    base_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    v4_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    base_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v4_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    func_done = np.zeros(num_funcs, dtype=np.int64)

    print(
        f"Starting D={TARGET_DIM} Scalability Benchmark: Classical SFOA vs QSFOA_V4 "
        f"(Npop={Npop}, Max_it={Max_it}, num_runs={num_runs}, tasks={total_tasks}, "
        f"workers={max_workers})...",
        flush=True,
    )

    wall_start = time.perf_counter()
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_paired_task, task) for task in tasks]
        for fut in concurrent.futures.as_completed(futures):
            (
                f_idx,
                seed,
                b_fval,
                v_fval,
                b_curve,
                v_curve,
                b_time,
                v_time,
            ) = fut.result()

            base_fitness[f_idx, seed] = b_fval
            v4_fitness[f_idx, seed] = v_fval
            base_curve_sum[f_idx, :] += b_curve
            v4_curve_sum[f_idx, :] += v_curve
            base_times[f_idx, seed] = b_time
            v4_times[f_idx, seed] = v_time
            func_done[f_idx] += 1
            completed += 1

            elapsed = time.perf_counter() - wall_start
            eta = (elapsed / completed) * (total_tasks - completed)
            pct = 100.0 * completed / total_tasks

            if func_done[f_idx] == num_runs:
                b_mean_live = float(np.mean(base_fitness[f_idx]))
                v_mean_live = float(np.mean(v4_fitness[f_idx]))
                print(
                    f"[{completed:3d}/{total_tasks} ({pct:5.1f}%)] Completed {FUNCS[f_idx]:<3} "
                    f"(D={TARGET_DIM}) | Base_Mean={b_mean_live:11.4e} | V4_Mean={v_mean_live:11.4e} | "
                    f"Elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s",
                    flush=True,
                )
            elif completed % 30 == 0:
                print(
                    f"[{completed:3d}/{total_tasks} ({pct:5.1f}%)] Progress tick | "
                    f"Elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s",
                    flush=True,
                )

    wall_time_s = time.perf_counter() - wall_start
    base_mean_curves = base_curve_sum / float(num_runs)
    v4_mean_curves = v4_curve_sum / float(num_runs)

    wilcoxon_p = np.zeros(num_funcs, dtype=np.float64)
    wtl_list = []
    sig_list = []
    rows = []

    for f_idx, func_name in enumerate(FUNCS):
        b_vals = base_fitness[f_idx]
        v_vals = v4_fitness[f_idx]

        b_best = float(np.min(b_vals))
        b_mean = float(np.mean(b_vals))
        b_std = float(np.std(b_vals, ddof=1))
        b_worst = float(np.max(b_vals))
        b_median = float(np.median(b_vals))
        b_mtime = float(np.mean(base_times[f_idx]))

        v_best = float(np.min(v_vals))
        v_mean = float(np.mean(v_vals))
        v_std = float(np.std(v_vals, ddof=1))
        v_worst = float(np.max(v_vals))
        v_median = float(np.median(v_vals))
        v_mtime = float(np.mean(v4_times[f_idx]))

        p_val = _compute_wilcoxon(b_vals, v_vals)
        if v_mean < b_mean - TIE_TOL:
            wtl = "Win"
        elif v_mean > b_mean + TIE_TOL:
            wtl = "Loss"
        else:
            wtl = "Tie"

        if p_val < ALPHA and v_mean < b_mean - TIE_TOL:
            sig = "+"
        elif p_val < ALPHA and v_mean > b_mean + TIE_TOL:
            sig = "-"
        else:
            sig = "="

        wilcoxon_p[f_idx] = p_val
        wtl_list.append(wtl)
        sig_list.append(sig)

        rows.append(
            {
                "Func": func_name,
                "Dim": TARGET_DIM,
                "Base_Best": b_best,
                "Base_Mean": b_mean,
                "Base_Std": b_std,
                "Base_Worst": b_worst,
                "Base_Median": b_median,
                "Base_Mean_Time_s": b_mtime,
                "V4_Best": v_best,
                "V4_Mean": v_mean,
                "V4_Std": v_std,
                "V4_Worst": v_worst,
                "V4_Median": v_median,
                "V4_Mean_Time_s": v_mtime,
                "Wilcoxon_p": p_val,
                "WTL": wtl,
                "Sig": sig,
            }
        )

    with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "Base_Worst",
                "Base_Median",
                "Base_Mean_Time_s",
                "V4_Best",
                "V4_Mean",
                "V4_Std",
                "V4_Worst",
                "V4_Median",
                "V4_Mean_Time_s",
                "Wilcoxon_p",
                "WTL",
                "Sig",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["Func"],
                    row["Dim"],
                    repr(row["Base_Best"]),
                    repr(row["Base_Mean"]),
                    repr(row["Base_Std"]),
                    repr(row["Base_Worst"]),
                    repr(row["Base_Median"]),
                    f"{row['Base_Mean_Time_s']:.6f}",
                    repr(row["V4_Best"]),
                    repr(row["V4_Mean"]),
                    repr(row["V4_Std"]),
                    repr(row["V4_Worst"]),
                    repr(row["V4_Median"]),
                    f"{row['V4_Mean_Time_s']:.6f}",
                    repr(row["Wilcoxon_p"]),
                    row["WTL"],
                    row["Sig"],
                ]
            )

    np.savez(
        NPZ_PATH,
        funcs=np.array(FUNCS),
        dim=np.int64(TARGET_DIM),
        base_fitness=base_fitness,
        v4_fitness=v4_fitness,
        base_mean_curves=base_mean_curves,
        v4_mean_curves=v4_mean_curves,
        base_times=base_times,
        v4_times=v4_times,
        seeds=np.arange(num_runs, dtype=np.int64),
        Npop=np.int64(Npop),
        Max_it=np.int64(Max_it),
        num_runs=np.int64(num_runs),
        wilcoxon_p=wilcoxon_p,
        wtl=np.array(wtl_list),
        sig=np.array(sig_list),
        max_workers=np.int64(max_workers),
        wall_time_s=np.float64(wall_time_s),
    )

    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Best':>12} {'V4_Best':>12} "
        f"{'Base_Mean':>12} {'V4_Mean':>12} {'Base_Std':>12} {'V4_Std':>12} "
        f"{'Base_t(s)':>9} {'V4_t(s)':>9} {'Wilcoxon p':>11} {'WTL':>5} {'Sig':>3}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(f"Scalability Test (D={TARGET_DIM}, Npop={Npop}, Max_it={Max_it}, runs={num_runs}): Classical SFOA vs QSFOA_V4")
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        p_str = f"{row['Wilcoxon_p']:>11.3e}" if np.isfinite(row["Wilcoxon_p"]) else f"{'N/A':>11}"
        print(
            f"{row['Func']:<4} {row['Dim']:>3d} "
            f"{row['Base_Best']:>12.4e} {row['V4_Best']:>12.4e} "
            f"{row['Base_Mean']:>12.4e} {row['V4_Mean']:>12.4e} "
            f"{row['Base_Std']:>12.4e} {row['V4_Std']:>12.4e} "
            f"{row['Base_Mean_Time_s']:>9.3f} {row['V4_Mean_Time_s']:>9.3f} "
            f"{p_str} {row['WTL']:>5} {row['Sig']:>3}"
        )
    print(sep)

    wins = [r["Func"] for r in rows if r["WTL"] == "Win"]
    ties = [r["Func"] for r in rows if r["WTL"] == "Tie"]
    losses = [r["Func"] for r in rows if r["WTL"] == "Loss"]
    sig_pos = [r["Func"] for r in rows if r["Sig"] == "+"]
    sig_eq = [r["Func"] for r in rows if r["Sig"] == "="]
    sig_neg = [r["Func"] for r in rows if r["Sig"] == "-"]

    print(
        f"Overall Mean W/T/L (tol={TIE_TOL:.0e}): "
        f"{len(wins)} Win / {len(ties)} Tie / {len(losses)} Loss"
    )
    print(f"  Wins  : {', '.join(wins) if wins else 'None'}")
    print(f"  Losses: {', '.join(losses) if losses else 'None'}")
    print(
        f"Statistical Significance (+ / = / - at alpha={ALPHA}): "
        f"{len(sig_pos)} (+) / {len(sig_eq)} (=) / {len(sig_neg)} (-)"
    )
    print(f"  Significant (+) : {', '.join(sig_pos) if sig_pos else 'None'}")
    print(f"  Significant (-) : {', '.join(sig_neg) if sig_neg else 'None'}")
    print(f"Workers Used        : {max_workers}")
    print(f"Total Wall-Clock    : {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved summary CSV   : {CSV_PATH}")
    print(f"Saved raw data NPZ  : {NPZ_PATH}")


if __name__ == "__main__":
    main()
