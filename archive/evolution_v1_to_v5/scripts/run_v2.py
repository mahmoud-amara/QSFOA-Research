"""Benchmark runner and comparison script for QSFOA_V2 vs Classical SFOA and QSFOA_V1."""

import csv
from pathlib import Path
import time
import warnings

import numpy as np

from Get_Functions_details import Get_Functions_details
from QSFOA_V2 import QSFOA_V2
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
V2_CSV_PATH = BASE_DIR / "v2_results.csv"
V2_NPZ_PATH = BASE_DIR / "v2_raw_data.npz"


def _compute_wilcoxon(cand_runs, ref_runs):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if wilcoxon is None:
        return float("nan")
    if np.all(np.abs(cand_runs - ref_runs) <= 0.0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(cand_runs, ref_runs, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify_outcome(cand_mean, ref_mean):
    """Classify mean comparison as Win, Tie, or Loss (minimization)."""
    if abs(cand_mean - ref_mean) <= TIE_TOL:
        return "Tie"
    return "Win" if cand_mean < ref_mean else "Loss"


def _load_references():
    """Load Baseline and V1 CSV summaries and raw NPZ fitness arrays."""
    base_csv = {}
    with open(BASE_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_csv[row["Func"]] = {
                "Dim": int(row["Dim"]),
                "Best": float(row["Best"]),
                "Mean": float(row["Mean"]),
                "Std": float(row["Std"]),
                "Worst": float(row["Worst"]),
                "Mean_Time_s": float(row["Mean_Time_s"]),
                "Total_Time_s": float(row["Total_Time_s"]),
            }
    base_raw = np.load(BASE_NPZ_PATH)["raw_fitness"]
    assert base_raw.shape == (len(FUNCTIONS), num_runs), (
        f"Baseline raw_fitness shape {base_raw.shape} != {(len(FUNCTIONS), num_runs)}"
    )

    v1_csv = {}
    with open(V1_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v1_csv[row["Func"]] = {
                "Dim": int(row["Dim"]),
                "Best": float(row["V1_Best"]),
                "Mean": float(row["V1_Mean"]),
                "Std": float(row["V1_Std"]),
                "Worst": float(row["V1_Worst"]),
                "Mean_Time_s": float(row["V1_Mean_Time_s"]),
                "Total_Time_s": float(row["V1_Total_Time_s"]),
            }
    v1_raw = np.load(V1_NPZ_PATH)["raw_fitness"]
    assert v1_raw.shape == (len(FUNCTIONS), num_runs), (
        f"V1 raw_fitness shape {v1_raw.shape} != {(len(FUNCTIONS), num_runs)}"
    )

    return base_csv, base_raw, v1_csv, v1_raw


def main():
    """Run QSFOA_V2 across F1-F24, compare against Baseline and V1, and save outputs."""
    base_csv, base_raw, v1_csv, v1_raw = _load_references()
    num_funcs = len(FUNCTIONS)

    raw_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    mean_curves = np.zeros((num_funcs, Max_it), dtype=np.float64)
    raw_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    dims = np.zeros(num_funcs, dtype=np.int64)
    wilcoxon_p_vs_base = np.zeros(num_funcs, dtype=np.float64)
    wilcoxon_p_vs_v1 = np.zeros(num_funcs, dtype=np.float64)
    outcomes_vs_base = []
    outcomes_vs_v1 = []
    rows = []

    print(
        f"Running QSFOA_V2 (Npop={Npop}, Max_it={Max_it}, num_runs={num_runs}, use_entanglement=True)...",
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
            _, fvalbest, Curve = QSFOA_V2(
                Npop, Max_it, lb, ub, nD, fobj, rng, use_entanglement=True
            )
            elapsed = time.perf_counter() - t0

            raw_fitness[f_idx, r] = fvalbest
            func_curves[r, :] = Curve
            func_times[r] = elapsed

        v2_runs = raw_fitness[f_idx]
        base_runs = base_raw[f_idx]
        v1_runs = v1_raw[f_idx]
        b = base_csv[func_name]
        v1 = v1_csv[func_name]

        v2_best = float(np.min(v2_runs))
        v2_mean = float(np.mean(v2_runs))
        v2_std = float(np.std(v2_runs, ddof=1)) if num_runs > 1 else 0.0
        v2_worst = float(np.max(v2_runs))
        v2_mean_time = float(np.mean(func_times))
        v2_total_time = float(np.sum(func_times))

        p_base = _compute_wilcoxon(v2_runs, base_runs)
        res_base = _classify_outcome(v2_mean, b["Mean"])
        p_v1 = _compute_wilcoxon(v2_runs, v1_runs)
        res_v1 = _classify_outcome(v2_mean, v1["Mean"])

        dims[f_idx] = nD
        mean_curves[f_idx, :] = np.mean(func_curves, axis=0)
        raw_times[f_idx, :] = func_times
        wilcoxon_p_vs_base[f_idx] = p_base
        wilcoxon_p_vs_v1[f_idx] = p_v1
        outcomes_vs_base.append(res_base)
        outcomes_vs_v1.append(res_v1)

        rows.append(
            {
                "Func": func_name,
                "Dim": nD,
                "Base_Best": b["Best"],
                "Base_Mean": b["Mean"],
                "Base_Std": b["Std"],
                "V1_Best": v1["Best"],
                "V1_Mean": v1["Mean"],
                "V1_Std": v1["Std"],
                "V2_Best": v2_best,
                "V2_Mean": v2_mean,
                "V2_Std": v2_std,
                "V2_Worst": v2_worst,
                "Base_Mean_Time_s": b["Mean_Time_s"],
                "V1_Mean_Time_s": v1["Mean_Time_s"],
                "V2_Mean_Time_s": v2_mean_time,
                "V2_Total_Time_s": v2_total_time,
                "Wilcoxon_p_vs_Base": p_base,
                "Result_vs_Base": res_base,
                "Wilcoxon_p_vs_V1": p_v1,
                "Result_vs_V1": res_v1,
            }
        )

        p_str = f"{p_base:.3e}" if np.isfinite(p_base) else "N/A"
        print(
            f"[{f_idx + 1:2d}/{num_funcs}] {func_name:<3} (D={nD:2d}) | "
            f"Base={b['Mean']:11.4e} | V1={v1['Mean']:11.4e} | V2={v2_mean:11.4e} | "
            f"p(B)={p_str:>9} | {res_base:<4} | t={v2_total_time:6.2f}s",
            flush=True,
        )

    overall_elapsed = time.perf_counter() - overall_start

    with open(V2_CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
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
                "V2_Best",
                "V2_Mean",
                "V2_Std",
                "V2_Worst",
                "Base_Mean_Time_s",
                "V1_Mean_Time_s",
                "V2_Mean_Time_s",
                "V2_Total_Time_s",
                "Wilcoxon_p_vs_Base",
                "Result_vs_Base",
                "Wilcoxon_p_vs_V1",
                "Result_vs_V1",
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
                    repr(row["V2_Best"]),
                    repr(row["V2_Mean"]),
                    repr(row["V2_Std"]),
                    repr(row["V2_Worst"]),
                    f"{row['Base_Mean_Time_s']:.6f}",
                    f"{row['V1_Mean_Time_s']:.6f}",
                    f"{row['V2_Mean_Time_s']:.6f}",
                    f"{row['V2_Total_Time_s']:.6f}",
                    repr(row["Wilcoxon_p_vs_Base"]),
                    row["Result_vs_Base"],
                    repr(row["Wilcoxon_p_vs_V1"]),
                    row["Result_vs_V1"],
                ]
            )

    np.savez(
        V2_NPZ_PATH,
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
        wilcoxon_p_vs_base=wilcoxon_p_vs_base,
        outcomes_vs_base=np.array(outcomes_vs_base),
        wilcoxon_p_vs_v1=wilcoxon_p_vs_v1,
        outcomes_vs_v1=np.array(outcomes_vs_v1),
    )

    wins_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Win"]
    ties_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Tie"]
    losses_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Loss"]

    wins_v1 = [r["Func"] for r in rows if r["Result_vs_V1"] == "Win"]
    ties_v1 = [r["Func"] for r in rows if r["Result_vs_V1"] == "Tie"]
    losses_v1 = [r["Func"] for r in rows if r["Result_vs_V1"] == "Loss"]

    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Mean':>12} {'V1_Mean':>12} "
        f"{'V2_Mean':>12} {'V2_Best':>12} {'V2_Std':>12} "
        f"{'V2_t(s)':>8} {'p(V2vB)':>10} {'V2vBase':>7}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("QSFOA_V2 (Diversity-Enhanced Quantum Exploration) vs Baseline & V1")
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        p_str = (
            f"{row['Wilcoxon_p_vs_Base']:>10.2e}"
            if np.isfinite(row["Wilcoxon_p_vs_Base"])
            else f"{'N/A':>10}"
        )
        print(
            f"{row['Func']:<4} {row['Dim']:>3d} "
            f"{row['Base_Mean']:>12.4e} {row['V1_Mean']:>12.4e} "
            f"{row['V2_Mean']:>12.4e} {row['V2_Best']:>12.4e} {row['V2_Std']:>12.4e} "
            f"{row['V2_Mean_Time_s']:>8.3f} {p_str} {row['Result_vs_Base']:>7}"
        )
    print(sep)
    print(
        f"V2 vs Baseline (Mean, tol={TIE_TOL:.0e}): {len(wins_base)} Win / {len(ties_base)} Tie / {len(losses_base)} Loss"
    )
    print(f"  Wins  : {', '.join(wins_base) if wins_base else 'None'}")
    print(f"  Losses: {', '.join(losses_base) if losses_base else 'None'}")
    print(
        f"V2 vs V1       (Mean, tol={TIE_TOL:.0e}): {len(wins_v1)} Win / {len(ties_v1)} Tie / {len(losses_v1)} Loss"
    )
    print(f"  Wins  : {', '.join(wins_v1) if wins_v1 else 'None'}")
    print(f"  Losses: {', '.join(losses_v1) if losses_v1 else 'None'}")
    print(f"Total Execution Time: {overall_elapsed:.3f} s ({overall_elapsed / 60.0:.2f} min)")
    print(f"Saved summary CSV : {V2_CSV_PATH}")
    print(f"Saved raw data NPZ: {V2_NPZ_PATH}")


if __name__ == "__main__":
    main()
