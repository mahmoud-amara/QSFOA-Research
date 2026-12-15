"""Benchmark runner and comparison script for QSFOA_V1 vs Classical SFOA."""

import csv
from pathlib import Path
import time
import warnings

import numpy as np

from Get_Functions_details import Get_Functions_details
from QSFOA_V1 import QSFOA_V1
from sfoa_rng import MatlabRNG

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

Npop = 50
Max_it = 2000
num_runs = 10
FUNCTIONS = [f"F{i}" for i in range(1, 25)]
TIE_TOL = 1e-15

BASE_DIR = Path(__file__).resolve().parent
BASE_CSV_PATH = BASE_DIR / "baseline_sfoa_results.csv"
BASE_NPZ_PATH = BASE_DIR / "baseline_raw_data.npz"
V1_CSV_PATH = BASE_DIR / "v1_results.csv"
V1_NPZ_PATH = BASE_DIR / "v1_raw_data.npz"


def _compute_wilcoxon(v1_runs, base_runs):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(v1_runs - base_runs) <= 0.0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(v1_runs, base_runs, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _load_baseline():
    """Load baseline CSV summary rows and raw NPZ arrays."""
    base_csv = {}
    with open(BASE_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_csv[row["Func"]] = {
                "Dim": int(row["Dim"]),
                "Best": float(row["Best"]),
                "Mean": float(row["Mean"]),
                "Std": float(row["Std"]),
                "Worst": float(row["Worst"]),
                "Mean_Time_s": float(row["Mean_Time_s"]),
                "Total_Time_s": float(row["Total_Time_s"]),
            }
    base_npz = np.load(BASE_NPZ_PATH)
    base_raw = base_npz["raw_fitness"]
    assert base_raw.shape == (len(FUNCTIONS), num_runs), (
        f"Baseline raw_fitness shape {base_raw.shape} != {(len(FUNCTIONS), num_runs)}"
    )
    return base_csv, base_raw


def main():
    """Run QSFOA_V1 across F1-F24, compare against baseline, and save outputs."""
    base_csv, base_raw = _load_baseline()
    num_funcs = len(FUNCTIONS)

    raw_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    mean_curves = np.zeros((num_funcs, Max_it), dtype=np.float64)
    raw_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    dims = np.zeros(num_funcs, dtype=np.int64)
    wilcoxon_p = np.zeros(num_funcs, dtype=np.float64)
    outcomes = []
    rows = []

    print(
        f"Running QSFOA_V1 (Npop={Npop}, Max_it={Max_it}, num_runs={num_runs}, use_entanglement=True)...",
        flush=True,
    )
    overall_start = time.perf_counter()

    for f_idx, func_name in enumerate(FUNCTIONS):
        func_curves = np.zeros((num_runs, Max_it), dtype=np.float64)
        func_times = np.zeros(num_runs, dtype=np.float64)
        nD = 0

        for r in range(num_runs):
            rng = MatlabRNG(r)
            lb, ub, nD, fobj = Get_Functions_details(func_name, rng)
            t0 = time.perf_counter()
            _, fvalbest, Curve = QSFOA_V1(
                Npop, Max_it, lb, ub, nD, fobj, rng, use_entanglement=True
            )
            elapsed = time.perf_counter() - t0

            raw_fitness[f_idx, r] = fvalbest
            func_curves[r, :] = Curve
            func_times[r] = elapsed

        v1_runs = raw_fitness[f_idx]
        base_runs = base_raw[f_idx]
        b = base_csv[func_name]

        v1_best = float(np.min(v1_runs))
        v1_mean = float(np.mean(v1_runs))
        v1_std = float(np.std(v1_runs, ddof=1)) if num_runs > 1 else 0.0
        v1_worst = float(np.max(v1_runs))
        v1_mean_time = float(np.mean(func_times))
        v1_total_time = float(np.sum(func_times))

        p_val = _compute_wilcoxon(v1_runs, base_runs)
        if abs(v1_mean - b["Mean"]) <= TIE_TOL:
            result = "Tie"
        elif v1_mean < b["Mean"]:
            result = "Win"
        else:
            result = "Loss"

        dims[f_idx] = nD
        mean_curves[f_idx, :] = np.mean(func_curves, axis=0)
        raw_times[f_idx, :] = func_times
        wilcoxon_p[f_idx] = p_val
        outcomes.append(result)

        rows.append(
            {
                "Func": func_name,
                "Dim": nD,
                "Base_Best": b["Best"],
                "Base_Mean": b["Mean"],
                "Base_Std": b["Std"],
                "V1_Best": v1_best,
                "V1_Mean": v1_mean,
                "V1_Std": v1_std,
                "V1_Worst": v1_worst,
                "Base_Mean_Time_s": b["Mean_Time_s"],
                "V1_Mean_Time_s": v1_mean_time,
                "V1_Total_Time_s": v1_total_time,
                "Wilcoxon_p": p_val,
                "Result": result,
            }
        )

        p_str = f"{p_val:.3e}" if np.isfinite(p_val) else "N/A"
        print(
            f"[{f_idx + 1:2d}/{num_funcs}] {func_name:<3} (D={nD:2d}) | "
            f"Base_Mean={b['Mean']:11.4e} | V1_Mean={v1_mean:11.4e} | "
            f"p={p_str:>9} | {result:<4} | t={v1_total_time:6.2f}s",
            flush=True,
        )

    overall_elapsed = time.perf_counter() - overall_start

    with open(V1_CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "V1_Best",
                "V1_Mean",
                "V1_Std",
                "V1_Worst",
                "Base_Mean_Time_s",
                "V1_Mean_Time_s",
                "V1_Total_Time_s",
                "Wilcoxon_p",
                "Result",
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
                    repr(row["V1_Best"]),
                    repr(row["V1_Mean"]),
                    repr(row["V1_Std"]),
                    repr(row["V1_Worst"]),
                    f"{row['Base_Mean_Time_s']:.6f}",
                    f"{row['V1_Mean_Time_s']:.6f}",
                    f"{row['V1_Total_Time_s']:.6f}",
                    repr(row["Wilcoxon_p"]),
                    row["Result"],
                ]
            )

    np.savez(
        V1_NPZ_PATH,
        raw_fitness=raw_fitness,
        mean_curves=mean_curves,
        raw_times=raw_times,
        functions=np.array(FUNCTIONS),
        dims=dims,
        seeds=np.arange(num_runs, dtype=np.int64),
        Npop=np.int64(Npop),
        Max_it=np.int64(Max_it),
        num_runs=np.int64(num_runs),
        use_entanglement=np.bool_(True),
        wilcoxon_p=wilcoxon_p,
        outcomes=np.array(outcomes),
    )

    wins = outcomes.count("Win")
    ties = outcomes.count("Tie")
    losses = outcomes.count("Loss")

    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Best':>12} {'V1_Best':>12} "
        f"{'Base_Mean':>12} {'V1_Mean':>12} {'Base_Std':>12} {'V1_Std':>12} "
        f"{'Base_t(s)':>9} {'V1_t(s)':>9} {'p-val':>10} {'Result':>6}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("QSFOA_V1 (5-Qubit Entangled Exploration) vs Classical Baseline SFOA")
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        p_str = f"{row['Wilcoxon_p']:>10.2e}" if np.isfinite(row["Wilcoxon_p"]) else f"{'N/A':>10}"
        print(
            f"{row['Func']:<4} {row['Dim']:>3d} "
            f"{row['Base_Best']:>12.4e} {row['V1_Best']:>12.4e} "
            f"{row['Base_Mean']:>12.4e} {row['V1_Mean']:>12.4e} "
            f"{row['Base_Std']:>12.4e} {row['V1_Std']:>12.4e} "
            f"{row['Base_Mean_Time_s']:>9.3f} {row['V1_Mean_Time_s']:>9.3f} "
            f"{p_str} {row['Result']:>6}"
        )
    print(sep)
    print(f"Overall Win / Tie / Loss (based on Mean, tol={TIE_TOL:.0e}): {wins} / {ties} / {losses}")
    print(f"Total Execution Time: {overall_elapsed:.3f} s ({overall_elapsed / 60.0:.2f} min)")
    print(f"Saved summary CSV : {V1_CSV_PATH}")
    print(f"Saved raw data NPZ: {V1_NPZ_PATH}")


if __name__ == "__main__":
    main()
