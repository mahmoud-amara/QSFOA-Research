"""Classical baseline runner for the unmodified Starfish Optimization Algorithm (SFOA)."""

import csv
from pathlib import Path
import time

import numpy as np

from Get_Functions_details import Get_Functions_details
from SFOA import SFOA
from sfoa_rng import MatlabRNG

Npop = 50
Max_it = 2000
num_runs = 10
FUNCTIONS = [f"F{i}" for i in range(1, 25)]

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "baseline_sfoa_results.csv"
NPZ_PATH = BASE_DIR / "baseline_raw_data.npz"


def main():
    """Run classical SFOA across F1-F24 and persist summary and raw data."""
    num_funcs = len(FUNCTIONS)
    raw_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    mean_curves = np.zeros((num_funcs, Max_it), dtype=np.float64)
    raw_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    dims = np.zeros(num_funcs, dtype=np.int64)
    rows = []

    print(
        f"Running Classical Baseline SFOA (Npop={Npop}, Max_it={Max_it}, num_runs={num_runs})...",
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
            _, fvalbest, Curve = SFOA(Npop, Max_it, lb, ub, nD, fobj, rng)
            elapsed = time.perf_counter() - t0

            raw_fitness[f_idx, r] = fvalbest
            func_curves[r, :] = Curve
            func_times[r] = elapsed

        best_val = float(np.min(raw_fitness[f_idx]))
        mean_val = float(np.mean(raw_fitness[f_idx]))
        std_val = float(np.std(raw_fitness[f_idx], ddof=1)) if num_runs > 1 else 0.0
        worst_val = float(np.max(raw_fitness[f_idx]))
        mean_time = float(np.mean(func_times))
        total_time = float(np.sum(func_times))

        dims[f_idx] = nD
        mean_curves[f_idx, :] = np.mean(func_curves, axis=0)
        raw_times[f_idx, :] = func_times

        rows.append(
            {
                "Func": func_name,
                "Dim": nD,
                "Best": best_val,
                "Mean": mean_val,
                "Std": std_val,
                "Worst": worst_val,
                "Mean_Time_s": mean_time,
                "Total_Time_s": total_time,
            }
        )

        print(
            f"[{f_idx + 1:2d}/{num_funcs}] {func_name:<3} (D={nD:2d}) | "
            f"Best={best_val:12.4e} | Mean={mean_val:12.4e} | "
            f"Std={std_val:12.4e} | Total={total_time:7.3f}s",
            flush=True,
        )

    overall_elapsed = time.perf_counter() - overall_start

    with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["Func", "Dim", "Best", "Mean", "Std", "Worst", "Mean_Time_s", "Total_Time_s"]
        )
        for row in rows:
            writer.writerow(
                [
                    row["Func"],
                    row["Dim"],
                    repr(row["Best"]),
                    repr(row["Mean"]),
                    repr(row["Std"]),
                    repr(row["Worst"]),
                    f"{row['Mean_Time_s']:.6f}",
                    f"{row['Total_Time_s']:.6f}",
                ]
            )

    np.savez(
        NPZ_PATH,
        raw_fitness=raw_fitness,
        mean_curves=mean_curves,
        raw_times=raw_times,
        functions=np.array(FUNCTIONS),
        dims=dims,
        seeds=np.arange(num_runs, dtype=np.int64),
        Npop=np.int64(Npop),
        Max_it=np.int64(Max_it),
        num_runs=np.int64(num_runs),
    )

    header = (
        f"{'Func':<5} {'Dim':>4} {'Best':>13} {'Mean':>13} "
        f"{'Std':>13} {'Worst':>13} {'Mean_Time_s':>11} {'Total_Time_s':>12}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print("Classical Baseline SFOA Summary")
    print(separator)
    print(header)
    print(separator)
    for row in rows:
        print(
            f"{row['Func']:<5} {row['Dim']:>4d} "
            f"{row['Best']:>13.4e} {row['Mean']:>13.4e} "
            f"{row['Std']:>13.4e} {row['Worst']:>13.4e} "
            f"{row['Mean_Time_s']:>11.3f} {row['Total_Time_s']:>12.3f}"
        )
    print(separator)
    print(f"Total Execution Time: {overall_elapsed:.3f} s ({overall_elapsed / 60.0:.2f} min)")
    print(f"Saved summary CSV : {CSV_PATH}")
    print(f"Saved raw data NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
