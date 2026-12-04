"""Surgical ablation parallel comparison: Classical SFOA vs QSFOA_V5b vs QSFOA_V5c."""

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
from QSFOA_V5_variants import QSFOA_V5b
from QSFOA_V5c import QSFOA_V5c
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
CSV_D30_PATH = BASE_DIR / "v5c_d30.csv"
CSV_D100_PATH = BASE_DIR / "v5c_d100.csv"


def run_triplet_task(task):
    """Execute one paired (SFOA, QSFOA_V5b, QSFOA_V5c) run for (suite_key, func_idx, func_name, dim, seed)."""
    suite_key, func_idx, func_name, dim, seed = task

    rng_base = MatlabRNG(seed)
    lb, ub, _, fobj_base = Get_Functions_details(func_name, rng_base)
    t0 = time.perf_counter()
    _, base_fval, _ = SFOA(Npop, Max_it, lb, ub, dim, fobj_base, rng_base)
    base_time = time.perf_counter() - t0

    rng_v5b = MatlabRNG(seed)
    lb_b, ub_b, _, fobj_b = Get_Functions_details(func_name, rng_v5b)
    t1 = time.perf_counter()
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
    v5b_time = time.perf_counter() - t1

    rng_v5c = MatlabRNG(seed)
    lb_c, ub_c, _, fobj_c = Get_Functions_details(func_name, rng_v5c)
    t2 = time.perf_counter()
    _, v5c_fval, _ = QSFOA_V5c(
        Npop,
        Max_it,
        lb_c,
        ub_c,
        dim,
        fobj_c,
        rng_v5c,
        use_entanglement=True,
        gp_max=GP_MAX,
        gp_min=GP_MIN,
    )
    v5c_time = time.perf_counter() - t2

    return (
        suite_key,
        func_idx,
        seed,
        float(base_fval),
        float(v5b_fval),
        float(v5c_fval),
        float(base_time),
        float(v5b_time),
        float(v5c_time),
    )


def _compute_wilcoxon(ref_vals, cand_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(ref_vals - cand_vals) <= TIE_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(ref_vals, cand_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _wtl_sig(ref_mean, cand_mean, p_val):
    """Classify Win/Tie/Loss and statistical significance (+/=/-) for cand vs ref."""
    if cand_mean < ref_mean - TIE_TOL:
        wtl = "Win"
    elif cand_mean > ref_mean + TIE_TOL:
        wtl = "Loss"
    else:
        wtl = "Tie"

    if p_val < ALPHA and cand_mean < ref_mean - TIE_TOL:
        sig = "+"
    elif p_val < ALPHA and cand_mean > ref_mean + TIE_TOL:
        sig = "-"
    else:
        sig = "="
    return wtl, sig


def _summarize_and_save(funcs, dim, bucket, csv_path):
    """Compute summary statistics, write CSV, and return row dicts."""
    rows = []
    for f_idx, func_name in enumerate(funcs):
        base_vals = bucket["base_fitness"][f_idx]
        v5b_vals = bucket["v5b_fitness"][f_idx]
        v5c_vals = bucket["v5c_fitness"][f_idx]

        base_mean = float(np.mean(base_vals))
        v5b_mean = float(np.mean(v5b_vals))
        v5c_mean = float(np.mean(v5c_vals))

        p_b_vs_base = _compute_wilcoxon(base_vals, v5b_vals)
        p_c_vs_base = _compute_wilcoxon(base_vals, v5c_vals)
        p_c_vs_b = _compute_wilcoxon(v5b_vals, v5c_vals)

        wtl_b_vs_base, sig_b_vs_base = _wtl_sig(base_mean, v5b_mean, p_b_vs_base)
        wtl_c_vs_base, sig_c_vs_base = _wtl_sig(base_mean, v5c_mean, p_c_vs_base)
        wtl_c_vs_b, sig_c_vs_b = _wtl_sig(v5b_mean, v5c_mean, p_c_vs_b)

        rows.append(
            {
                "Func": func_name,
                "Dim": dim,
                "Base_Best": float(np.min(base_vals)),
                "Base_Mean": base_mean,
                "Base_Std": float(np.std(base_vals, ddof=1)),
                "Base_Mean_Time_s": float(np.mean(bucket["base_times"][f_idx])),
                "V5b_Best": float(np.min(v5b_vals)),
                "V5b_Mean": v5b_mean,
                "V5b_Std": float(np.std(v5b_vals, ddof=1)),
                "V5b_Mean_Time_s": float(np.mean(bucket["v5b_times"][f_idx])),
                "V5b_p_vs_Base": p_b_vs_base,
                "V5b_WTL_vs_Base": wtl_b_vs_base,
                "V5b_Sig": sig_b_vs_base,
                "V5c_Best": float(np.min(v5c_vals)),
                "V5c_Mean": v5c_mean,
                "V5c_Std": float(np.std(v5c_vals, ddof=1)),
                "V5c_Mean_Time_s": float(np.mean(bucket["v5c_times"][f_idx])),
                "V5c_p_vs_Base": p_c_vs_base,
                "V5c_WTL_vs_Base": wtl_c_vs_base,
                "V5c_Sig": sig_c_vs_base,
                "V5c_vs_V5b_p": p_c_vs_b,
                "V5c_vs_V5b_WTL": wtl_c_vs_b,
                "V5c_vs_V5b_Sig": sig_c_vs_b,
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
                "V5b_Best",
                "V5b_Mean",
                "V5b_Std",
                "V5b_Mean_Time_s",
                "V5b_p_vs_Base",
                "V5b_WTL_vs_Base",
                "V5b_Sig",
                "V5c_Best",
                "V5c_Mean",
                "V5c_Std",
                "V5c_Mean_Time_s",
                "V5c_p_vs_Base",
                "V5c_WTL_vs_Base",
                "V5c_Sig",
                "V5c_vs_V5b_p",
                "V5c_vs_V5b_WTL",
                "V5c_vs_V5b_Sig",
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
                    repr(row["V5b_Best"]),
                    repr(row["V5b_Mean"]),
                    repr(row["V5b_Std"]),
                    f"{row['V5b_Mean_Time_s']:.6f}",
                    repr(row["V5b_p_vs_Base"]),
                    row["V5b_WTL_vs_Base"],
                    row["V5b_Sig"],
                    repr(row["V5c_Best"]),
                    repr(row["V5c_Mean"]),
                    repr(row["V5c_Std"]),
                    f"{row['V5c_Mean_Time_s']:.6f}",
                    repr(row["V5c_p_vs_Base"]),
                    row["V5c_WTL_vs_Base"],
                    row["V5c_Sig"],
                    repr(row["V5c_vs_V5b_p"]),
                    row["V5c_vs_V5b_WTL"],
                    row["V5c_vs_V5b_Sig"],
                ]
            )

    return rows


def _print_pair_summary(label, rows, wtl_key, sig_key):
    """Print W/T/L and +/=/- summary line for a comparison pair."""
    wins = [r["Func"] for r in rows if r[wtl_key] == "Win"]
    ties = [r["Func"] for r in rows if r[wtl_key] == "Tie"]
    losses = [r["Func"] for r in rows if r[wtl_key] == "Loss"]
    sig_pos = [r["Func"] for r in rows if r[sig_key] == "+"]
    sig_eq = [r["Func"] for r in rows if r[sig_key] == "="]
    sig_neg = [r["Func"] for r in rows if r[sig_key] == "-"]
    print(
        f"{label:<14} W/T/L (tol={TIE_TOL:.0e}): "
        f"{len(wins)} Win / {len(ties)} Tie / {len(losses)} Loss "
        f"(Wins: {', '.join(wins) if wins else 'None'}; "
        f"Losses: {', '.join(losses) if losses else 'None'})"
    )
    print(
        f"{label:<14} Sig (alpha={ALPHA})    : "
        f"{len(sig_pos)} (+) / {len(sig_eq)} (=) / {len(sig_neg)} (-) "
        f"(+: {', '.join(sig_pos) if sig_pos else 'None'}; "
        f"-: {', '.join(sig_neg) if sig_neg else 'None'})"
    )


def _print_comparison(title, rows):
    """Print side-by-side table and summaries for V5b vs Base, V5c vs Base, and V5c vs V5b."""
    header = (
        f"{'Func':<4} | {'Base_Mean':>12} | {'V5b_Mean':>12} | {'V5b_Sig':>7} | "
        f"{'V5c_Mean':>12} | {'V5c_Std':>12} | {'V5c_p (vs Base)':>15} | "
        f"{'V5c_Sig':>7} | {'p (V5c vs V5b)':>14}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(title)
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        pc_base = (
            f"{r['V5c_p_vs_Base']:>15.3e}"
            if np.isfinite(r["V5c_p_vs_Base"])
            else f"{'N/A':>15}"
        )
        pc_b = (
            f"{r['V5c_vs_V5b_p']:>14.3e}"
            if np.isfinite(r["V5c_vs_V5b_p"])
            else f"{'N/A':>14}"
        )
        print(
            f"{r['Func']:<4} | {r['Base_Mean']:>12.4e} | {r['V5b_Mean']:>12.4e} | "
            f"{r['V5b_Sig']:>7} | {r['V5c_Mean']:>12.4e} | {r['V5c_Std']:>12.4e} | "
            f"{pc_base} | {r['V5c_Sig']:>7} | {pc_b}"
        )
    print(sep)

    _print_pair_summary("V5b vs Base", rows, "V5b_WTL_vs_Base", "V5b_Sig")
    _print_pair_summary("V5c vs Base", rows, "V5c_WTL_vs_Base", "V5c_Sig")
    _print_pair_summary("V5c vs V5b", rows, "V5c_vs_V5b_WTL", "V5c_vs_V5b_Sig")


def main():
    """Run paired SFOA vs QSFOA_V5b vs QSFOA_V5c ablation across D=30 and D=100."""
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
            "v5b_fitness": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5c_fitness": np.zeros((n_f, num_runs), dtype=np.float64),
            "base_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5b_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "v5c_times": np.zeros((n_f, num_runs), dtype=np.float64),
            "done": np.zeros(n_f, dtype=np.int64),
        }

    print(
        f"Starting V5c Surgical Ablation (Npop={Npop}, Max_it={Max_it}, runs={num_runs}, "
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
                base_fval,
                v5b_fval,
                v5c_fval,
                base_time,
                v5b_time,
                v5c_time,
            ) = fut.result()
            bucket = results[suite_key]
            bucket["base_fitness"][f_idx, seed] = base_fval
            bucket["v5b_fitness"][f_idx, seed] = v5b_fval
            bucket["v5c_fitness"][f_idx, seed] = v5c_fval
            bucket["base_times"][f_idx, seed] = base_time
            bucket["v5b_times"][f_idx, seed] = v5b_time
            bucket["v5c_times"][f_idx, seed] = v5c_time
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
                    f"V5b={np.mean(bucket['v5b_fitness'][f_idx]):11.4e} | "
                    f"V5c={np.mean(bucket['v5c_fitness'][f_idx]):11.4e} | "
                    f"Elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s",
                    flush=True,
                )

    wall_time_s = time.perf_counter() - wall_start

    rows_d30 = _summarize_and_save(FUNCS_D30, 30, results["D30"], CSV_D30_PATH)
    rows_d100 = _summarize_and_save(FUNCS_D100, 100, results["D100"], CSV_D100_PATH)

    _print_comparison(
        f"V5c Surgical Ablation - D=30 (Npop={Npop}, Max_it={Max_it}, runs={num_runs})",
        rows_d30,
    )
    _print_comparison(
        f"V5c Surgical Ablation - D=100 (Npop={Npop}, Max_it={Max_it}, runs={num_runs})",
        rows_d100,
    )

    print(f"\nWorkers Used      : {max_workers}")
    print(f"Total Wall-Clock  : {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved D=30 CSV    : {CSV_D30_PATH}")
    print(f"Saved D=100 CSV   : {CSV_D100_PATH}")


if __name__ == "__main__":
    main()
