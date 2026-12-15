"""Paired parallel comparison: Classical SFOA vs QSFOA_V5a vs QSFOA_V5b at D=30 and D=100."""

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
from QSFOA_V5_variants import QSFOA_V5a, QSFOA_V5b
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
CSV_D30_PATH = BASE_DIR / "v5ab_d30.csv"
CSV_D100_PATH = BASE_DIR / "v5ab_d100.csv"


def run_triplet_task(task):
    """Execute one paired (SFOA, QSFOA_V5a, QSFOA_V5b) run for (suite_key, func_idx, func_name, dim, seed)."""
    suite_key, func_idx, func_name, dim, seed = task

    rng_base = MatlabRNG(seed)
    lb, ub, _, fobj_base = Get_Functions_details(func_name, rng_base)
    t0 = time.perf_counter()
    _, base_fval, _ = SFOA(Npop, Max_it, lb, ub, dim, fobj_base, rng_base)
    base_time = time.perf_counter() - t0

    rng_v5a = MatlabRNG(seed)
    lb_a, ub_a, _, fobj_a = Get_Functions_details(func_name, rng_v5a)
    t1 = time.perf_counter()
    _, v5a_fval, _ = QSFOA_V5a(
        Npop,
        Max_it,
        lb_a,
        ub_a,
        dim,
        fobj_a,
        rng_v5a,
        use_entanglement=True,
        gp_max=GP_MAX,
        gp_min=GP_MIN,
    )
    v5a_time = time.perf_counter() - t1

    rng_v5b = MatlabRNG(seed)
    lb_b, ub_b, _, fobj_b = Get_Functions_details(func_name, rng_v5b)
    t2 = time.perf_counter()
    _, v5b_fval, _ = QSFOA_V5b(
        Npop,
        Max_it,
        lb_b,
        ub_b,
        dim,
        fobj_b,
        rng_v5b,
        use_entanglement=True,
        gp_max=GP_MAX,
        gp_min=GP_MIN,
    )
    v5b_time = time.perf_counter() - t2

    return (
        suite_key,
        func_idx,
        seed,
        float(base_fval),
        float(v5a_fval),
        float(v5b_fval),
        float(base_time),
        float(v5a_time),
        float(v5b_time),
    )


def _compute_wilcoxon(base_vals, cand_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(base_vals - cand_vals) <= TIE_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(base_vals, cand_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _wtl_sig(base_mean, cand_mean, p_val):
    """Classify Win/Tie/Loss and statistical significance (+/=/-)."""
    if cand_mean < base_mean - TIE_TOL:
        wtl = "Win"
    elif cand_mean > base_mean + TIE_TOL:
        wtl = "Loss"
    else:
        wtl = "Tie"

    if p_val < ALPHA and cand_mean < base_mean - TIE_TOL:
        sig = "+"
    elif p_val < ALPHA and cand_mean > base_mean + TIE_TOL:
        sig = "-"
    else:
        sig = "="
    return wtl, sig


def _summarize_and_save(funcs, dim, bucket, csv_path):
    """Compute summary statistics, write CSV, and return row dicts."""
    rows = []
    for f_idx, func_name in enumerate(funcs):
        b_vals = bucket["base_fitness"][f_idx]
        a_vals = bucket["v5a_fitness"][f_idx]
        c_vals = bucket["v5b_fitness"][f_idx]

        b_mean = float(np.mean(b_vals))
        a_mean = float(np.mean(a_vals))
        c_mean = float(np.mean(c_vals))

        a_p = _compute_wilcoxon(b_vals, a_vals)
        c_p = _compute_wilcoxon(b_vals, c_vals)
        a_wtl, a_sig = _wtl_sig(b_mean, a_mean, a_p)
        c_wtl, c_sig = _wtl_sig(b_mean, c_mean, c_p)

        rows.append(
            {
                "Func": func_name,
                "Dim": dim,
                "Base_Best": float(np.min(b_vals)),
                "Base_Mean": b_mean,
                "Base_Std": float(np.std(b_vals, ddof=1)),
                "Base_Mean_Time_s": float(np.mean(bucket["base_times"][f_idx])),
                "V5a_Best": float(np.min(a_vals)),
                "V5a_Mean": a_mean,
                "V5a_Std": float(np.std(a_vals, ddof=1)),
                "V5a_Mean_Time_s": float(np.mean(bucket["v5a_times"][f_idx])),
                "V5a_p": a_p,
                "V5a_WTL": a_wtl,
                "V5a_Sig": a_sig,
                "V5b_Best": float(np.min(c_vals)),
                "V5b_Mean": c_mean,
                "V5b_Std": float(np.std(c_vals, ddof=1)),
                "V5b_Mean_Time_s": float(np.mean(bucket["v5b_times"][f_idx])),
                "V5b_p": c_p,
                "V5b_WTL": c_wtl,
                "V5b_Sig": c_sig,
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
                "V5a_Best",
                "V5a_Mean",
                "V5a_Std",
                "V5a_Mean_Time_s",
                "V5a_p",
                "V5a_WTL",
                "V5a_Sig",
                "V5b_Best",
                "V5b_Mean",
                "V5b_Std",
                "V5b_Mean_Time_s",
                "V5b_p",
                "V5b_WTL",
                "V5b_Sig",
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
                    repr(row["V5a_Best"]),
                    repr(row["V5a_Mean"]),
                    repr(row["V5a_Std"]),
                    f"{row['V5a_Mean_Time_s']:.6f}",
                    repr(row["V5a_p"]),
                    row["V5a_WTL"],
                    row["V5a_Sig"],
                    repr(row["V5b_Best"]),
                    repr(row["V5b_Mean"]),
                    repr(row["V5b_Std"]),
                    f"{row['V5b_Mean_Time_s']:.6f}",
                    repr(row["V5b_p"]),
                    row["V5b_WTL"],
                    row["V5b_Sig"],
                ]
            )

    return rows


def _print_comparison(title, rows):
    """Print side-by-side table and W/T/L + significance summaries for V5a and V5b."""
    header = (
        f"{'Func':<4} | {'Base_Mean':>12} | {'V5a_Mean':>12} | {'V5a_p':>10} | {'V5a_Sig':>7} | "
        f"{'V5b_Mean':>12} | {'V5b_p':>10} | {'V5b_Sig':>7}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(title)
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        ap = f"{r['V5a_p']:>10.3e}" if np.isfinite(r["V5a_p"]) else f"{'N/A':>10}"
        bp = f"{r['V5b_p']:>10.3e}" if np.isfinite(r["V5b_p"]) else f"{'N/A':>10}"
        print(
            f"{r['Func']:<4} | {r['Base_Mean']:>12.4e} | {r['V5a_Mean']:>12.4e} | {ap} | "
            f"{r['V5a_Sig']:>7} | {r['V5b_Mean']:>12.4e} | {bp} | {r['V5b_Sig']:>7}"
        )
    print(sep)

    for label, prefix in (("V5a vs Base", "V5a"), ("V5b vs Base", "V5b")):
        wins = [r["Func"] for r in rows if r[f"{prefix}_WTL"] == "Win"]
        ties = [r["Func"] for r in rows if r[f"{prefix}_WTL"] == "Tie"]
        losses = [r["Func"] for r in rows if r[f"{prefix}_WTL"] == "Loss"]
        sig_pos = [r["Func"] for r in rows if r[f"{prefix}_Sig"] == "+"]
        sig_eq = [r["Func"] for r in rows if r[f"{prefix}_Sig"] == "="]
        sig_neg = [r["Func"] for r in rows if r[f"{prefix}_Sig"] == "-"]
        print(
            f"{label} W/T/L (tol={TIE_TOL:.0e}): "
            f"{len(wins)} Win / {len(ties)} Tie / {len(losses)} Loss "
            f"(Wins: {', '.join(wins) if wins else 'None'}; "
            f"Losses: {', '.join(losses) if losses else 'None'})"
        )
        print(
            f"{label} Sig (alpha={ALPHA})    : "
            f"{len(sig_pos)} (+) / {len(sig_eq)} (=) / {len(sig_neg)} (-) "
            f"(+: {', '.join(sig_pos) if sig_pos else 'None'}; "
            f"-: {', '.join(sig_neg) if sig_neg else 'None'})"
        )


def main():
    """Run paired SFOA vs QSFOA_V5a vs QSFOA_V5b comparison across D=30 and D=100."""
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

    results = {}
    for key, funcs, dim in (("D30", FUNCS_D30, 30), ("D100", FUNCS_D100, 100)):
        n_f = len(funcs)
        results[key] = {
            "funcs": funcs,
            "dim": dim,
            "base_fitness": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5a_fitness": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5b_fitness": np.zeros((n_f, num_runs), dtype=np.float64),
            "base_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5a_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5b_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "done": np.zeros(n_f, dtype=np.int64),
        }

    print(
        f"Starting V5a vs V5b Diagnostic (Npop={Npop}, Max_it={Max_it}, runs={num_runs}, "
        f"D=30[{len(FUNCS_D30)}] + D=100[{len(FUNCS_D100)}], total_tasks={total_tasks}, "
        f"workers={max_workers})...",
        flush=True,
    )

    wall_start = time.perf_counter()
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_triplet_task, task) for task in tasks]
        for fut in concurrent.futures.as_completed(futures):
            (
                suite_key,
                f_idx,
                seed,
                b_fval,
                a_fval,
                c_fval,
                b_time,
                a_time,
                c_time,
            ) = fut.result()
            bucket = results[suite_key]
            bucket["base_fitness"][f_idx, seed] = b_fval
            bucket["v5a_fitness"][f_idx, seed] = a_fval
            bucket["v5b_fitness"][f_idx, seed] = c_fval
            bucket["base_times"][f_idx, seed] = b_time
            bucket["v5a_times"][f_idx, seed] = a_time
            bucket["v5b_times"][f_idx, seed] = c_time
            bucket["done"][f_idx] += 1
            completed += 1

            elapsed = time.perf_counter() - wall_start
            eta = (elapsed / completed) * (total_tasks - completed)
            pct = 100.0 * completed / total_tasks

            if bucket["done"][f_idx] == num_runs:
                fn = bucket["funcs"][f_idx]
                print(
                    f"[{completed:3d}/{total_tasks} ({pct:5.1f}%)] Completed {fn:<3} "
                    f"(D={bucket['dim']:>3}) | Base={np.mean(bucket['base_fitness'][f_idx]):11.4e} | "
                    f"V5a={np.mean(bucket['v5a_fitness'][f_idx]):11.4e} | "
                    f"V5b={np.mean(bucket['v5b_fitness'][f_idx]):11.4e} | "
                    f"Elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s",
                    flush=True,
                )

    wall_time_s = time.perf_counter() - wall_start

    rows_d30 = _summarize_and_save(FUNCS_D30, 30, results["D30"], CSV_D30_PATH)
    rows_d100 = _summarize_and_save(FUNCS_D100, 100, results["D100"], CSV_D100_PATH)

    _print_comparison(
        f"V5a vs V5b Diagnostic - D=30 (Npop={Npop}, Max_it={Max_it}, runs={num_runs})",
        rows_d30,
    )
    _print_comparison(
        f"V5a vs V5b Diagnostic - D=100 (Npop={Npop}, Max_it={Max_it}, runs={num_runs})",
        rows_d100,
    )

    print(f"\nWorkers Used      : {max_workers}")
    print(f"Total Wall-Clock  : {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved D=30 CSV    : {CSV_D30_PATH}")
    print(f"Saved D=100 CSV   : {CSV_D100_PATH}")


if __name__ == "__main__":
    main()
