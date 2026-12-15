"""Phase 1 Publication Suite (30 runs): Classical SFOA vs QSFOA_V5c (D=Standard & D=100)."""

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

from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.paths import RESULTS_CLASSICAL_DIR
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
TIE_TOL = 1e-15
ALPHA_05 = 0.05
ALPHA_01 = 0.01

PART_A_FUNCS = [f"F{i}" for i in range(1, 25)]
PART_A_HEAVY_FIRST = [
    "F4",
    "F19",
    "F17",
    "F18",
    "F24",
    "F23",
    "F22",
    "F16",
    "F12",
    "F11",
    "F9",
    "F20",
    "F15",
    "F14",
    "F13",
    "F10",
    "F8",
    "F7",
    "F6",
    "F5",
    "F3",
    "F2",
    "F1",
    "F21",
]
assert len(PART_A_HEAVY_FIRST) == len(PART_A_FUNCS) and set(PART_A_HEAVY_FIRST) == set(PART_A_FUNCS)

PART_B_FUNCS = ["F1", "F6", "F7", "F8", "F10", "F12", "F13", "F17", "F18"]
PART_B_HEAVY_FIRST = ["F17", "F18", "F6", "F7", "F8", "F10", "F12", "F1", "F13"]
assert len(PART_B_HEAVY_FIRST) == len(PART_B_FUNCS) and set(PART_B_HEAVY_FIRST) == set(PART_B_FUNCS)

RESULTS_CLASSICAL_DIR.mkdir(parents=True, exist_ok=True)
PART_A_CSV = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c.csv"
PART_A_NPZ = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c_raw.npz"
PART_B_CSV = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d100_v5c.csv"
PART_B_NPZ = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d100_v5c_raw.npz"


def run_paired_task(task):
    """Execute one paired (SFOA, QSFOA_V5c) run for (func_idx, func_name, seed, override_dim)."""
    func_idx, func_name, seed, override_dim = task

    rng_b = MatlabRNG(seed)
    lb_b, ub_b, nD_b, fobj_b = Get_Functions_details(func_name, rng_b)
    dim_b = override_dim if override_dim is not None else nD_b
    t0 = time.perf_counter()
    _, base_fval, base_curve = SFOA(Npop, Max_it, lb_b, ub_b, dim_b, fobj_b, rng_b)
    base_time = time.perf_counter() - t0

    rng_q = MatlabRNG(seed)
    lb_q, ub_q, nD_q, fobj_q = Get_Functions_details(func_name, rng_q)
    dim_q = override_dim if override_dim is not None else nD_q
    t1 = time.perf_counter()
    _, v5c_fval, v5c_curve = QSFOA_V5c(Npop, Max_it, lb_q, ub_q, dim_q, fobj_q, rng_q)
    v5c_time = time.perf_counter() - t1

    return (
        func_idx,
        seed,
        dim_b,
        float(base_fval),
        float(v5c_fval),
        base_curve,
        v5c_curve,
        float(base_time),
        float(v5c_time),
    )


def _compute_wilcoxon(base_vals, v5c_vals):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(base_vals - v5c_vals) <= TIE_TOL):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(base_vals, v5c_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify(base_mean, v5c_mean, p_val):
    """Classify WTL and +/-/= significance at alpha=0.05 and alpha=0.01."""
    if v5c_mean < base_mean - TIE_TOL:
        wtl = "Win"
    elif v5c_mean > base_mean + TIE_TOL:
        wtl = "Loss"
    else:
        wtl = "Tie"

    def _sig_at(alpha):
        if p_val < alpha and v5c_mean < base_mean - TIE_TOL:
            return "+"
        if p_val < alpha and v5c_mean > base_mean + TIE_TOL:
            return "-"
        return "="

    return wtl, _sig_at(ALPHA_05), _sig_at(ALPHA_01)


def _run_part(
    executor,
    part_label,
    funcs,
    heavy_first,
    override_dim,
    csv_path,
    npz_path,
    include_time_cols,
):
    """Run a full 30-run benchmark part, checkpoint immediately to CSV/NPZ, and print summary."""
    num_funcs = len(funcs)
    func_index_map = {fn: idx for idx, fn in enumerate(funcs)}
    tasks = [
        (func_index_map[fn], fn, seed, override_dim)
        for fn in heavy_first
        for seed in range(num_runs)
    ]
    total_tasks = len(tasks)

    dims = np.zeros(num_funcs, dtype=np.int64)
    base_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v5c_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    base_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    v5c_curve_sum = np.zeros((num_funcs, Max_it), dtype=np.float64)
    base_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    v5c_times = np.zeros((num_funcs, num_runs), dtype=np.float64)

    print(
        f"\nStarting {part_label} (funcs={num_funcs}, runs={num_runs}, "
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
            dim_val,
            b_fval,
            q_fval,
            b_curve,
            q_curve,
            b_time,
            q_time,
        ) = fut.result()

        dims[f_idx] = dim_val
        base_fitness[f_idx, seed] = b_fval
        v5c_fitness[f_idx, seed] = q_fval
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
    sig_list = []
    sig01_list = []
    rows = []

    for f_idx, func_name in enumerate(funcs):
        b_vals = base_fitness[f_idx]
        q_vals = v5c_fitness[f_idx]

        b_best = float(np.min(b_vals))
        b_mean = float(np.mean(b_vals))
        b_std = float(np.std(b_vals, ddof=1))
        b_worst = float(np.max(b_vals))
        b_median = float(np.median(b_vals))
        b_mtime = float(np.mean(base_times[f_idx]))

        q_best = float(np.min(q_vals))
        q_mean = float(np.mean(q_vals))
        q_std = float(np.std(q_vals, ddof=1))
        q_worst = float(np.max(q_vals))
        q_median = float(np.median(q_vals))
        q_mtime = float(np.mean(v5c_times[f_idx]))

        p_val = _compute_wilcoxon(b_vals, q_vals)
        wtl, sig05, sig01 = _classify(b_mean, q_mean, p_val)

        wilcoxon_p[f_idx] = p_val
        wtl_list.append(wtl)
        sig_list.append(sig05)
        sig01_list.append(sig01)

        rows.append(
            {
                "Func": func_name,
                "Dim": int(dims[f_idx]),
                "Base_Best": b_best,
                "Base_Mean": b_mean,
                "Base_Std": b_std,
                "Base_Worst": b_worst,
                "Base_Median": b_median,
                "Base_Mean_Time_s": b_mtime,
                "V5c_Best": q_best,
                "V5c_Mean": q_mean,
                "V5c_Std": q_std,
                "V5c_Worst": q_worst,
                "V5c_Median": q_median,
                "V5c_Mean_Time_s": q_mtime,
                "Wilcoxon_p": p_val,
                "WTL": wtl,
                "Sig": sig05,
                "Sig_01": sig01,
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
                "Base_Worst",
                "Base_Median",
                "Base_Mean_Time_s",
                "V5c_Best",
                "V5c_Mean",
                "V5c_Std",
                "V5c_Worst",
                "V5c_Median",
                "V5c_Mean_Time_s",
                "Wilcoxon_p",
                "WTL",
                "Sig",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["Func"],
                    r["Dim"],
                    repr(r["Base_Best"]),
                    repr(r["Base_Mean"]),
                    repr(r["Base_Std"]),
                    repr(r["Base_Worst"]),
                    repr(r["Base_Median"]),
                    f"{r['Base_Mean_Time_s']:.6f}",
                    repr(r["V5c_Best"]),
                    repr(r["V5c_Mean"]),
                    repr(r["V5c_Std"]),
                    repr(r["V5c_Worst"]),
                    repr(r["V5c_Median"]),
                    f"{r['V5c_Mean_Time_s']:.6f}",
                    repr(r["Wilcoxon_p"]),
                    r["WTL"],
                    r["Sig"],
                ]
            )

    np.savez(
        npz_path,
        funcs=np.array(funcs),
        dims=dims,
        base_fitness=base_fitness,
        v5c_fitness=v5c_fitness,
        base_mean_curves=base_mean_curves,
        v5c_mean_curves=v5c_mean_curves,
        base_times=base_times,
        v5c_times=v5c_times,
        seeds=np.arange(num_runs, dtype=np.int64),
        Npop=np.int64(Npop),
        Max_it=np.int64(Max_it),
        num_runs=np.int64(num_runs),
        wilcoxon_p=wilcoxon_p,
        wtl=np.array(wtl_list),
        sig=np.array(sig_list),
        sig_01=np.array(sig01_list),
        wall_time_s=np.float64(wall_time_s),
    )

    if include_time_cols:
        header = (
            f"{'Func':<4} {'Dim':>3} {'Base_Best':>12} {'V5c_Best':>12} "
            f"{'Base_Mean':>12} {'V5c_Mean':>12} {'Base_Std':>12} {'V5c_Std':>12} "
            f"{'Base_t(s)':>9} {'V5c_t(s)':>9} {'Wilcoxon p':>11} {'WTL':>5} {'Sig':>3}"
        )
    else:
        header = (
            f"{'Func':<4} {'Dim':>3} {'Base_Best':>12} {'V5c_Best':>12} "
            f"{'Base_Mean':>12} {'V5c_Mean':>12} {'Base_Std':>12} {'V5c_Std':>12} "
            f"{'Wilcoxon p':>11} {'WTL':>5} {'Sig':>3}"
        )
    sep = "-" * len(header)
    print("\n" + sep)
    print(f"{part_label} (Npop={Npop}, Max_it={Max_it}, runs={num_runs}): Classical SFOA vs QSFOA_V5c")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        p_str = f"{r['Wilcoxon_p']:>11.3e}" if np.isfinite(r["Wilcoxon_p"]) else f"{'N/A':>11}"
        if include_time_cols:
            print(
                f"{r['Func']:<4} {r['Dim']:>3d} "
                f"{r['Base_Best']:>12.4e} {r['V5c_Best']:>12.4e} "
                f"{r['Base_Mean']:>12.4e} {r['V5c_Mean']:>12.4e} "
                f"{r['Base_Std']:>12.4e} {r['V5c_Std']:>12.4e} "
                f"{r['Base_Mean_Time_s']:>9.3f} {r['V5c_Mean_Time_s']:>9.3f} "
                f"{p_str} {r['WTL']:>5} {r['Sig']:>3}"
            )
        else:
            print(
                f"{r['Func']:<4} {r['Dim']:>3d} "
                f"{r['Base_Best']:>12.4e} {r['V5c_Best']:>12.4e} "
                f"{r['Base_Mean']:>12.4e} {r['V5c_Mean']:>12.4e} "
                f"{r['Base_Std']:>12.4e} {r['V5c_Std']:>12.4e} "
                f"{p_str} {r['WTL']:>5} {r['Sig']:>3}"
            )
    print(sep)

    wins = [r["Func"] for r in rows if r["WTL"] == "Win"]
    ties = [r["Func"] for r in rows if r["WTL"] == "Tie"]
    losses = [r["Func"] for r in rows if r["WTL"] == "Loss"]

    pos05 = [r["Func"] for r in rows if r["Sig"] == "+"]
    eq05 = [r["Func"] for r in rows if r["Sig"] == "="]
    neg05 = [r["Func"] for r in rows if r["Sig"] == "-"]

    pos01 = [r["Func"] for r in rows if r["Sig_01"] == "+"]
    eq01 = [r["Func"] for r in rows if r["Sig_01"] == "="]
    neg01 = [r["Func"] for r in rows if r["Sig_01"] == "-"]

    avg_base_t = float(np.mean(base_times))
    avg_v5c_t = float(np.mean(v5c_times))

    print(
        f"Overall Mean W/T/L (tol={TIE_TOL:.0e}): "
        f"{len(wins)} Win / {len(ties)} Tie / {len(losses)} Loss"
    )
    print(f"  Wins  : {', '.join(wins) if wins else 'None'}")
    print(f"  Losses: {', '.join(losses) if losses else 'None'}")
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
    print(f"Avg Per-Run Runtime : Base={avg_base_t:.4f}s | V5c={avg_v5c_t:.4f}s")
    print(f"{part_label} Wall-Clock: {wall_time_s:.3f} s ({wall_time_s / 60.0:.2f} min)")
    print(f"Saved Summary CSV   : {csv_path}")
    print(f"Saved Raw Data NPZ  : {npz_path}", flush=True)

    return wall_time_s


def main():
    """Execute Part A (F1-F24, D=Standard) and Part B (D=100, 9 funcs) with 30 runs each."""
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    print(
        f"Phase 1 Publication Suite: Classical SFOA vs QSFOA_V5c "
        f"(Npop={Npop}, Max_it={Max_it}, runs={num_runs}, workers={max_workers})",
        flush=True,
    )

    total_start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        part_a_time = _run_part(
            executor=executor,
            part_label="Part A - D=Standard (F1-F24)",
            funcs=PART_A_FUNCS,
            heavy_first=PART_A_HEAVY_FIRST,
            override_dim=None,
            csv_path=PART_A_CSV,
            npz_path=PART_A_NPZ,
            include_time_cols=False,
        )
        part_b_time = _run_part(
            executor=executor,
            part_label="Part B - D=100 Scalability (9 Functions)",
            funcs=PART_B_FUNCS,
            heavy_first=PART_B_HEAVY_FIRST,
            override_dim=100,
            csv_path=PART_B_CSV,
            npz_path=PART_B_NPZ,
            include_time_cols=True,
        )

    combined_time = time.perf_counter() - total_start
    print("\n" + "=" * 72)
    print("Combined Wall-Clock Summary")
    print(f"  Workers Used : {max_workers}")
    print(f"  Part A Time  : {part_a_time:.3f} s ({part_a_time / 60.0:.2f} min)")
    print(f"  Part B Time  : {part_b_time:.3f} s ({part_b_time / 60.0:.2f} min)")
    print(f"  Combined Time: {combined_time:.3f} s ({combined_time / 60.0:.2f} min)")
    print("=" * 72)


if __name__ == "__main__":
    main()
