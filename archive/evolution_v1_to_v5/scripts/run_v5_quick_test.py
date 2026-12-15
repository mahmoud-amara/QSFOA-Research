"""Fast parallel validation (10 runs) of Classical SFOA vs QSFOA_V5 at D=30 and D=100."""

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
from QSFOA_V5 import QSFOA_V5
from SFOA import SFOA
from sfoa_rng import MatlabRNG

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

FUNCS_D30 = ["F1", "F6", "F7", "F8", "F10", "F12", "F13", "F17", "F18"]
FUNCS_D100 = ["F6", "F7", "F8", "F10", "F12", "F17", "F18"]

Npop = 50
Max_it = 2000
num_runs = 10
TIE_TOL = 1e-15
ALPHA = 0.05
GP_MAX = 0.70
GP_MIN = 0.30

BASE_DIR = Path(__file__).resolve().parent
CSV_D30_PATH = BASE_DIR / "v5_quick_d30.csv"
CSV_D100_PATH = BASE_DIR / "v5_quick_d100.csv"


def run_paired_task(task):
    """Execute one paired (Baseline SFOA, QSFOA_V5) run for (suite_key, func_idx, func_name, dim, seed)."""
    suite_key, func_idx, func_name, dim, seed = task

    rng_base = MatlabRNG(seed)
    lb, ub, _, fobj_base = Get_Functions_details(func_name, rng_base)
    t0 = time.perf_counter()
    _, base_fval, _ = SFOA(Npop, Max_it, lb, ub, dim, fobj_base, rng_base)
    base_time = time.perf_counter() - t0

    rng_v5 = MatlabRNG(seed)
    lb_v5, ub_v5, _, fobj_v5 = Get_Functions_details(func_name, rng_v5)
    t1 = time.perf_counter()
    _, v5_fval, _ = QSFOA_V5(
        Npop,
        Max_it,
        lb_v5,
        ub_v5,
        dim,
        fobj_v5,
        rng_v5,
        use_entanglement=True,
        gp_max=GP_MAX,
        gp_min=GP_MIN,
    )
    v5_time = time.perf_counter() - t1

    return (
        suite_key,
        func_idx,
        seed,
        float(base_fval),
        float(v5_fval),
        float(base_time),
        float(v5_time),
    )


def _compute_wilcoxon(base_vals, v5_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(base_vals - v5_vals) <= TIE_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(base_vals, v5_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _summarize_and_save(funcs, dim, base_fitness, v5_fitness, base_times, v5_times, csv_path):
    """Compute suite metrics, write CSV, and return formatted rows."""
    rows = []
    for f_idx, func_name in enumerate(funcs):
        b_vals = base_fitness[f_idx]
        v_vals = v5_fitness[f_idx]

        b_best = float(np.min(b_vals))
        b_mean = float(np.mean(b_vals))
        b_std = float(np.std(b_vals, ddof=1))
        b_mtime = float(np.mean(base_times[f_idx]))

        v_best = float(np.min(v_vals))
        v_mean = float(np.mean(v_vals))
        v_std = float(np.std(v_vals, ddof=1))
        v_mtime = float(np.mean(v5_times[f_idx]))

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

        rows.append(
            {
                "Func": func_name,
                "Dim": dim,
                "Base_Best": b_best,
                "Base_Mean": b_mean,
                "Base_Std": b_std,
                "Base_Mean_Time_s": b_mtime,
                "V5_Best": v_best,
                "V5_Mean": v_mean,
                "V5_Std": v_std,
                "V5_Mean_Time_s": v_mtime,
                "Wilcoxon_p": p_val,
                "WTL": wtl,
                "Sig": sig,
            }
        )

    with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "Base_Mean_Time_s",
                "V5_Best",
                "V5_Mean",
                "V5_Std",
                "V5_Mean_Time_s",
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
                    f"{row['Base_Mean_Time_s']:.6f}",
                    repr(row["V5_Best"]),
                    repr(row["V5_Mean"]),
                    repr(row["V5_Std"]),
                    f"{row['V5_Mean_Time_s']:.6f}",
                    repr(row["Wilcoxon_p"]),
                    row["WTL"],
                    row["Sig"],
                ]
            )

    return rows


def _print_table(title, rows):
    """Print aligned comparison table and Win/Tie/Loss + significance summary."""
    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Best':>12} {'V5_Best':>12} "
        f"{'Base_Mean':>12} {'V5_Mean':>12} {'Base_Std':>12} {'V5_Std':>12} "
        f"{'Base_t(s)':>9} {'V5_t(s)':>9} {'Wilcoxon p':>11} {'WTL':>5} {'Sig':>3}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(title)
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        p_str = f"{row['Wilcoxon_p']:>11.3e}" if np.isfinite(row["Wilcoxon_p"]) else f"{'N/A':>11}"
        print(
            f"{row['Func']:<4} {row['Dim']:>3d} "
            f"{row['Base_Best']:>12.4e} {row['V5_Best']:>12.4e} "
            f"{row['Base_Mean']:>12.4e} {row['V5_Mean']:>12.4e} "
            f"{row['Base_Std']:>12.4e} {row['V5_Std']:>12.4e} "
            f"{row['Base_Mean_Time_s']:>9.3f} {row['V5_Mean_Time_s']:>9.3f} "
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


def main():
    """Run paired SFOA vs QSFOA_V5 quick validation across D=30 and D=100."""
    max_workers = max(1, (os.cpu_count() or 2) - 1)

    d30_map = {fn: idx for idx, fn in enumerate(FUNCS_D30)}
    d100_map = {fn: idx for idx, fn in enumerate(FUNCS_D100)}

    d100_heavy_first = ["F17", "F18", "F6", "F7", "F8", "F10", "F12"]
    d30_heavy_first = ["F17", "F18", "F1", "F6", "F7", "F8", "F10", "F12", "F13"]

    tasks = (
        [("D100", d100_map[fn], fn, 100, seed) for fn in d100_heavy_first for seed in range(num_runs)]
        + [("D30", d30_map[fn], fn, 30, seed) for fn in d30_heavy_first for seed in range(num_runs)]
    )
    total_tasks = len(tasks)

    results = {
        "D30": {
            "funcs": FUNCS_D30,
            "dim": 30,
            "base_fitness": np.zeros((len(FUNCS_D30), num_runs), dtype=np.float64),
            "v5_fitness": np.zeros((len(FUNCS_D30), num_runs), dtype=np.float64),
            "base_times": np.zeros((len(FUNCS_D30), num_runs), dtype=np.float64),
            "v5_times": np.zeros((len(FUNCS_D30), num_runs), dtype=np.float64),
            "done": np.zeros(len(FUNCS_D30), dtype=np.int64),
        },
        "D100": {
            "funcs": FUNCS_D100,
            "dim": 100,
            "base_fitness": np.zeros((len(FUNCS_D100), num_runs), dtype=np.float64),
            "v5_fitness": np.zeros((len(FUNCS_D100), num_runs), dtype=np.float64),
            "base_times": np.zeros((len(FUNCS_D100), num_runs), dtype=np.float64),
            "v5_times": np.zeros((len(FUNCS_D100), num_runs), dtype=np.float64),
            "done": np.zeros(len(FUNCS_D100), dtype=np.int64),
        },
    }

    print(
        f"Starting V5 Quick Validation (Npop={Npop}, Max_it={Max_it}, runs={num_runs}, "
        f"D=30[{len(FUNCS_D30)}] + D=100[{len(FUNCS_D100)}], total_tasks={total_tasks}, "
        f"workers={max_workers})...",
        flush=True,
    )

    wall_start = time.perf_counter()
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_paired_task, task) for task in tasks]
        for fut in concurrent.futures.as_completed(futures):
            suite_key, f_idx, seed, b_fval, v_fval, b_time, v_time = fut.result()
            bucket = results[suite_key]
            bucket["base_fitness"][f_idx, seed] = b_fval
            bucket["v5_fitness"][f_idx, seed] = v_fval
            bucket["base_times"][f_idx, seed] = b_time
            bucket["v5_times"][f_idx, seed] = v_time
            bucket["done"][f_idx] += 1
            completed += 1

            elapsed = time.perf_counter() - wall_start
            eta = (elapsed / completed) * (total_tasks - completed)
            pct = 100.0 * completed / total_tasks

            if bucket["done"][f_idx] == num_runs:
                fn = bucket["funcs"][f_idx]
                b_mean_live = float(np.mean(bucket["base_fitness"][f_idx]))
                v_mean_live = float(np.mean(bucket["v5_fitness"][f_idx]))
                print(
                    f"[{completed:3d}/{total_tasks} ({pct:5.1f}%)] Completed {fn:<3} "
                    f"(D={bucket['dim']:>3}) | Base_Mean={b_mean_live:11.4e} | V5_Mean={v_mean_live:11.4e} | "
                    f"Elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s",
                    flush=True,
                )

    wall_time_s = time.perf_counter() - wall_start

    rows_d30 = _summarize_and_save(
        FUNCS_D30,
        30,
        results["D30"]["base_fitness"],
        results["D30"]["v5_fitness"],
        results["D30"]["base_times"],
        results["D30"]["v5_times"],
        CSV_D30_PATH,
    )
    rows_d100 = _summarize_and_save(
        FUNCS_D100,
        100,
        results["D100"]["base_fitness"],
        results["D100"]["v5_fitness"],
        results["D100"]["base_times"],
        results["D100"]["v5_times"],
        CSV_D100_PATH,
    )

    _print_table(
        f"V5 Quick Test - D=30 (Npop={Npop}, Max_it={Max_it}, runs={num_runs}): Classical SFOA vs QSFOA_V5",
        rows_d30,
    )
    _print_table(
        f"V5 Quick Test - D=100 (Npop={Npop}, Max_it={Max_it}, runs={num_runs}): Classical SFOA vs QSFOA_V5",
        rows_d100,
    )

    print(f"\nWorkers Used      : {max_workers}")
    print(f"Total Wall-Clock  : {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved D=30 CSV    : {CSV_D30_PATH}")
    print(f"Saved D=100 CSV   : {CSV_D100_PATH}")


if __name__ == "__main__":
    main()
