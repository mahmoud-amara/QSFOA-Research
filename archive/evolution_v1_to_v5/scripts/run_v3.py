"""Benchmark runner and comparison script for QSFOA_V3 vs Baseline, V1, and V2."""

import csv
from pathlib import Path
import time
import warnings

import numpy as np

from Get_Functions_details import Get_Functions_details
from QSFOA_V3 import QSFOA_V3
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
GP_MAX = 0.70
GP_MIN = 0.30

BASE_DIR = Path(__file__).resolve().parent
BASE_CSV_PATH = BASE_DIR / "baseline_sfoa_results.csv"
BASE_NPZ_PATH = BASE_DIR / "baseline_raw_data.npz"
V1_CSV_PATH = BASE_DIR / "v1_results.csv"
V2_CSV_PATH = BASE_DIR / "v2_results.csv"
V2_NPZ_PATH = BASE_DIR / "v2_raw_data.npz"
V3_CSV_PATH = BASE_DIR / "v3_results.csv"
V3_NPZ_PATH = BASE_DIR / "v3_raw_data.npz"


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
    """Load Baseline, V1, and V2 CSV summaries and Baseline/V2 raw NPZ arrays."""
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
            }
    base_raw = np.load(BASE_NPZ_PATH)["raw_fitness"]
    assert base_raw.shape == (len(FUNCTIONS), num_runs), (
        f"Baseline raw_fitness shape {base_raw.shape} != {(len(FUNCTIONS), num_runs)}"
    )

    v1_csv = {}
    with open(V1_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v1_csv[row["Func"]] = {
                "Mean": float(row["V1_Mean"]),
            }

    v2_csv = {}
    with open(V2_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v2_csv[row["Func"]] = {
                "Best": float(row["V2_Best"]),
                "Mean": float(row["V2_Mean"]),
                "Std": float(row["V2_Std"]),
                "Mean_Time_s": float(row["V2_Mean_Time_s"]),
            }
    v2_raw = np.load(V2_NPZ_PATH)["raw_fitness"]
    assert v2_raw.shape == (len(FUNCTIONS), num_runs), (
        f"V2 raw_fitness shape {v2_raw.shape} != {(len(FUNCTIONS), num_runs)}"
    )

    return base_csv, base_raw, v1_csv, v2_csv, v2_raw


def main():
    """Run QSFOA_V3 across F1-F24, compare against Baseline/V1/V2, and save outputs."""
    base_csv, base_raw, v1_csv, v2_csv, v2_raw = _load_references()
    num_funcs = len(FUNCTIONS)

    raw_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    mean_curves = np.zeros((num_funcs, Max_it), dtype=np.float64)
    raw_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    dims = np.zeros(num_funcs, dtype=np.int64)
    wilcoxon_p_vs_base = np.zeros(num_funcs, dtype=np.float64)
    wilcoxon_p_vs_v2 = np.zeros(num_funcs, dtype=np.float64)
    outcomes_vs_base = []
    outcomes_vs_v2 = []
    rows = []

    print(
        f"Running QSFOA_V3 (Npop={Npop}, Max_it={Max_it}, num_runs={num_runs}, "
        f"use_entanglement=True, GP={GP_MAX:.2f}->{GP_MIN:.2f})...",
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
            _, fvalbest, Curve = QSFOA_V3(
                Npop,
                Max_it,
                lb,
                ub,
                nD,
                fobj,
                rng,
                use_entanglement=True,
                gp_max=GP_MAX,
                gp_min=GP_MIN,
            )
            elapsed = time.perf_counter() - t0

            raw_fitness[f_idx, r] = fvalbest
            func_curves[r, :] = Curve
            func_times[r] = elapsed

        v3_runs = raw_fitness[f_idx]
        base_runs = base_raw[f_idx]
        v2_runs = v2_raw[f_idx]
        b = base_csv[func_name]
        v1 = v1_csv[func_name]
        v2 = v2_csv[func_name]

        v3_best = float(np.min(v3_runs))
        v3_mean = float(np.mean(v3_runs))
        v3_std = float(np.std(v3_runs, ddof=1)) if num_runs > 1 else 0.0
        v3_worst = float(np.max(v3_runs))
        v3_mean_time = float(np.mean(func_times))
        v3_total_time = float(np.sum(func_times))

        p_base = _compute_wilcoxon(v3_runs, base_runs)
        res_base = _classify_outcome(v3_mean, b["Mean"])
        p_v2 = _compute_wilcoxon(v3_runs, v2_runs)
        res_v2 = _classify_outcome(v3_mean, v2["Mean"])

        dims[f_idx] = nD
        mean_curves[f_idx, :] = np.mean(func_curves, axis=0)
        raw_times[f_idx, :] = func_times
        wilcoxon_p_vs_base[f_idx] = p_base
        wilcoxon_p_vs_v2[f_idx] = p_v2
        outcomes_vs_base.append(res_base)
        outcomes_vs_v2.append(res_v2)

        rows.append(
            {
                "Func": func_name,
                "Dim": nD,
                "Base_Best": b["Best"],
                "Base_Mean": b["Mean"],
                "Base_Std": b["Std"],
                "V1_Mean": v1["Mean"],
                "V2_Best": v2["Best"],
                "V2_Mean": v2["Mean"],
                "V2_Std": v2["Std"],
                "V3_Best": v3_best,
                "V3_Mean": v3_mean,
                "V3_Std": v3_std,
                "V3_Worst": v3_worst,
                "Base_Mean_Time_s": b["Mean_Time_s"],
                "V2_Mean_Time_s": v2["Mean_Time_s"],
                "V3_Mean_Time_s": v3_mean_time,
                "V3_Total_Time_s": v3_total_time,
                "Wilcoxon_p_vs_Base": p_base,
                "Result_vs_Base": res_base,
                "Wilcoxon_p_vs_V2": p_v2,
                "Result_vs_V2": res_v2,
            }
        )

        p_str = f"{p_base:.3e}" if np.isfinite(p_base) else "N/A"
        print(
            f"[{f_idx + 1:2d}/{num_funcs}] {func_name:<3} (D={nD:2d}) | "
            f"Base={b['Mean']:11.4e} | V2={v2['Mean']:11.4e} | V3={v3_mean:11.4e} | "
            f"p(B)={p_str:>9} | B:{res_base:<4} V2:{res_v2:<4} | t={v3_total_time:6.2f}s",
            flush=True,
        )

    overall_elapsed = time.perf_counter() - overall_start

    with open(V3_CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "V1_Mean",
                "V2_Best",
                "V2_Mean",
                "V2_Std",
                "V3_Best",
                "V3_Mean",
                "V3_Std",
                "V3_Worst",
                "Base_Mean_Time_s",
                "V2_Mean_Time_s",
                "V3_Mean_Time_s",
                "V3_Total_Time_s",
                "Wilcoxon_p_vs_Base",
                "Result_vs_Base",
                "Wilcoxon_p_vs_V2",
                "Result_vs_V2",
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
                    repr(row["V1_Mean"]),
                    repr(row["V2_Best"]),
                    repr(row["V2_Mean"]),
                    repr(row["V2_Std"]),
                    repr(row["V3_Best"]),
                    repr(row["V3_Mean"]),
                    repr(row["V3_Std"]),
                    repr(row["V3_Worst"]),
                    f"{row['Base_Mean_Time_s']:.6f}",
                    f"{row['V2_Mean_Time_s']:.6f}",
                    f"{row['V3_Mean_Time_s']:.6f}",
                    f"{row['V3_Total_Time_s']:.6f}",
                    repr(row["Wilcoxon_p_vs_Base"]),
                    row["Result_vs_Base"],
                    repr(row["Wilcoxon_p_vs_V2"]),
                    row["Result_vs_V2"],
                ]
            )

    np.savez(
        V3_NPZ_PATH,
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
        gp_max=np.float64(GP_MAX),
        gp_min=np.float64(GP_MIN),
        wilcoxon_p_vs_base=wilcoxon_p_vs_base,
        outcomes_vs_base=np.array(outcomes_vs_base),
        wilcoxon_p_vs_v2=wilcoxon_p_vs_v2,
        outcomes_vs_v2=np.array(outcomes_vs_v2),
    )

    wins_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Win"]
    ties_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Tie"]
    losses_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Loss"]

    wins_v2 = [r["Func"] for r in rows if r["Result_vs_V2"] == "Win"]
    ties_v2 = [r["Func"] for r in rows if r["Result_vs_V2"] == "Tie"]
    losses_v2 = [r["Func"] for r in rows if r["Result_vs_V2"] == "Loss"]

    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Mean':>12} {'V1_Mean':>12} "
        f"{'V2_Mean':>12} {'V3_Mean':>12} {'V3_Best':>12} {'V3_Std':>12} "
        f"{'p(V3vB)':>10} {'V3vBase':>7} {'V3vV2':>6}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("QSFOA_V3 (V2 + Adaptive Cosine GP 0.70->0.30) Master Comparison")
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
            f"{row['V2_Mean']:>12.4e} {row['V3_Mean']:>12.4e} "
            f"{row['V3_Best']:>12.4e} {row['V3_Std']:>12.4e} "
            f"{p_str} {row['Result_vs_Base']:>7} {row['Result_vs_V2']:>6}"
        )
    print(sep)
    print(
        f"V3 vs Baseline (Mean, tol={TIE_TOL:.0e}): {len(wins_base)} Win / {len(ties_base)} Tie / {len(losses_base)} Loss"
    )
    print(f"  Wins  : {', '.join(wins_base) if wins_base else 'None'}")
    print(f"  Losses: {', '.join(losses_base) if losses_base else 'None'}")
    print(
        f"V3 vs V2       (Mean, tol={TIE_TOL:.0e}): {len(wins_v2)} Win / {len(ties_v2)} Tie / {len(losses_v2)} Loss"
    )
    print(f"  Wins  : {', '.join(wins_v2) if wins_v2 else 'None'}")
    print(f"  Losses: {', '.join(losses_v2) if losses_v2 else 'None'}")
    print(f"Total Execution Time: {overall_elapsed:.3f} s ({overall_elapsed / 60.0:.2f} min)")
    print(f"Saved summary CSV : {V3_CSV_PATH}")
    print(f"Saved raw data NPZ: {V3_NPZ_PATH}")


if __name__ == "__main__":
    main()
