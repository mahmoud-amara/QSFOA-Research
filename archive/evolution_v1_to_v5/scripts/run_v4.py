"""Benchmark runner and Master Comparison (Baseline vs V1..V4) for QSFOA_V4."""

import csv
from pathlib import Path
import time
import warnings

import numpy as np

from Get_Functions_details import Get_Functions_details
from QSFOA_V4 import QSFOA_V4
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
V1_NPZ_PATH = BASE_DIR / "v1_raw_data.npz"
V2_CSV_PATH = BASE_DIR / "v2_results.csv"
V2_NPZ_PATH = BASE_DIR / "v2_raw_data.npz"
V3_CSV_PATH = BASE_DIR / "v3_results.csv"
V3_NPZ_PATH = BASE_DIR / "v3_raw_data.npz"
V4_CSV_PATH = BASE_DIR / "v4_results.csv"
V4_NPZ_PATH = BASE_DIR / "v4_raw_data.npz"
MASTER_CSV_PATH = BASE_DIR / "master_comparison_v1_to_v4.csv"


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


def _load_csv_dict(path):
    """Load CSV rows indexed by Func."""
    out = {}
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["Func"]] = row
    return out


def _load_all_references():
    """Load Baseline, V1, V2, and V3 CSV summaries and raw NPZ fitness arrays."""
    base_csv = {}
    for fn, row in _load_csv_dict(BASE_CSV_PATH).items():
        base_csv[fn] = {
            "Dim": int(row["Dim"]),
            "Best": float(row["Best"]),
            "Mean": float(row["Mean"]),
            "Std": float(row["Std"]),
            "Mean_Time_s": float(row["Mean_Time_s"]),
            "Total_Time_s": float(row["Total_Time_s"]),
        }

    v1_csv = {}
    for fn, row in _load_csv_dict(V1_CSV_PATH).items():
        v1_csv[fn] = {
            "Best": float(row["V1_Best"]),
            "Mean": float(row["V1_Mean"]),
            "Std": float(row["V1_Std"]),
            "Mean_Time_s": float(row["V1_Mean_Time_s"]),
            "Total_Time_s": float(row["V1_Total_Time_s"]),
            "Wilcoxon_p": float(row["Wilcoxon_p"]),
            "Result": row["Result"],
        }

    v2_csv = {}
    for fn, row in _load_csv_dict(V2_CSV_PATH).items():
        v2_csv[fn] = {
            "Best": float(row["V2_Best"]),
            "Mean": float(row["V2_Mean"]),
            "Std": float(row["V2_Std"]),
            "Mean_Time_s": float(row["V2_Mean_Time_s"]),
            "Total_Time_s": float(row["V2_Total_Time_s"]),
            "Wilcoxon_p": float(row["Wilcoxon_p_vs_Base"]),
            "Result": row["Result_vs_Base"],
        }

    v3_csv = {}
    for fn, row in _load_csv_dict(V3_CSV_PATH).items():
        v3_csv[fn] = {
            "Best": float(row["V3_Best"]),
            "Mean": float(row["V3_Mean"]),
            "Std": float(row["V3_Std"]),
            "Mean_Time_s": float(row["V3_Mean_Time_s"]),
            "Total_Time_s": float(row["V3_Total_Time_s"]),
            "Wilcoxon_p": float(row["Wilcoxon_p_vs_Base"]),
            "Result": row["Result_vs_Base"],
        }

    base_raw = np.load(BASE_NPZ_PATH)["raw_fitness"]
    v1_raw = np.load(V1_NPZ_PATH)["raw_fitness"]
    v2_raw = np.load(V2_NPZ_PATH)["raw_fitness"]
    v3_raw = np.load(V3_NPZ_PATH)["raw_fitness"]
    for name, arr in (("Baseline", base_raw), ("V1", v1_raw), ("V2", v2_raw), ("V3", v3_raw)):
        assert arr.shape == (len(FUNCTIONS), num_runs), (
            f"{name} raw_fitness shape {arr.shape} != {(len(FUNCTIONS), num_runs)}"
        )

    return base_csv, base_raw, v1_csv, v2_csv, v2_raw, v3_csv, v3_raw


def main():
    """Run QSFOA_V4 across F1-F24, compare against Baseline/V1/V2/V3, and save outputs."""
    base_csv, base_raw, v1_csv, v2_csv, v2_raw, v3_csv, v3_raw = _load_all_references()
    num_funcs = len(FUNCTIONS)

    raw_fitness = np.zeros((num_funcs, num_runs), dtype=np.float64)
    mean_curves = np.zeros((num_funcs, Max_it), dtype=np.float64)
    raw_times = np.zeros((num_funcs, num_runs), dtype=np.float64)
    dims = np.zeros(num_funcs, dtype=np.int64)
    wilcoxon_p_vs_base = np.zeros(num_funcs, dtype=np.float64)
    wilcoxon_p_vs_v2 = np.zeros(num_funcs, dtype=np.float64)
    wilcoxon_p_vs_v3 = np.zeros(num_funcs, dtype=np.float64)
    outcomes_vs_base = []
    outcomes_vs_v2 = []
    outcomes_vs_v3 = []
    rows = []

    print(
        f"Running QSFOA_V4 (Npop={Npop}, Max_it={Max_it}, num_runs={num_runs}, "
        f"nD>5: V2 Quantum GP=0.5 | nD<=5: GP={GP_MAX:.2f}->{GP_MIN:.2f})...",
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
            _, fvalbest, Curve = QSFOA_V4(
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

        v4_runs = raw_fitness[f_idx]
        base_runs = base_raw[f_idx]
        v2_runs = v2_raw[f_idx]
        v3_runs = v3_raw[f_idx]

        b = base_csv[func_name]
        v1 = v1_csv[func_name]
        v2 = v2_csv[func_name]
        v3 = v3_csv[func_name]

        v4_best = float(np.min(v4_runs))
        v4_mean = float(np.mean(v4_runs))
        v4_std = float(np.std(v4_runs, ddof=1)) if num_runs > 1 else 0.0
        v4_worst = float(np.max(v4_runs))
        v4_mean_time = float(np.mean(func_times))
        v4_total_time = float(np.sum(func_times))

        p_base = _compute_wilcoxon(v4_runs, base_runs)
        res_base = _classify_outcome(v4_mean, b["Mean"])
        p_v2 = _compute_wilcoxon(v4_runs, v2_runs)
        res_v2 = _classify_outcome(v4_mean, v2["Mean"])
        p_v3 = _compute_wilcoxon(v4_runs, v3_runs)
        res_v3 = _classify_outcome(v4_mean, v3["Mean"])

        dims[f_idx] = nD
        mean_curves[f_idx, :] = np.mean(func_curves, axis=0)
        raw_times[f_idx, :] = func_times
        wilcoxon_p_vs_base[f_idx] = p_base
        wilcoxon_p_vs_v2[f_idx] = p_v2
        wilcoxon_p_vs_v3[f_idx] = p_v3
        outcomes_vs_base.append(res_base)
        outcomes_vs_v2.append(res_v2)
        outcomes_vs_v3.append(res_v3)

        rows.append(
            {
                "Func": func_name,
                "Dim": nD,
                "Base_Best": b["Best"],
                "Base_Mean": b["Mean"],
                "Base_Std": b["Std"],
                "Base_Mean_Time_s": b["Mean_Time_s"],
                "Base_Total_Time_s": b["Total_Time_s"],
                "V1_Best": v1["Best"],
                "V1_Mean": v1["Mean"],
                "V1_Std": v1["Std"],
                "V1_Mean_Time_s": v1["Mean_Time_s"],
                "V1_Total_Time_s": v1["Total_Time_s"],
                "V1_p_vs_Base": v1["Wilcoxon_p"],
                "V1_vs_Base": v1["Result"],
                "V2_Best": v2["Best"],
                "V2_Mean": v2["Mean"],
                "V2_Std": v2["Std"],
                "V2_Mean_Time_s": v2["Mean_Time_s"],
                "V2_Total_Time_s": v2["Total_Time_s"],
                "V2_p_vs_Base": v2["Wilcoxon_p"],
                "V2_vs_Base": v2["Result"],
                "V3_Best": v3["Best"],
                "V3_Mean": v3["Mean"],
                "V3_Std": v3["Std"],
                "V3_Mean_Time_s": v3["Mean_Time_s"],
                "V3_Total_Time_s": v3["Total_Time_s"],
                "V3_p_vs_Base": v3["Wilcoxon_p"],
                "V3_vs_Base": v3["Result"],
                "V4_Best": v4_best,
                "V4_Mean": v4_mean,
                "V4_Std": v4_std,
                "V4_Worst": v4_worst,
                "V4_Mean_Time_s": v4_mean_time,
                "V4_Total_Time_s": v4_total_time,
                "Wilcoxon_p_vs_Base": p_base,
                "Result_vs_Base": res_base,
                "Wilcoxon_p_vs_V2": p_v2,
                "Result_vs_V2": res_v2,
                "Wilcoxon_p_vs_V3": p_v3,
                "Result_vs_V3": res_v3,
            }
        )

        p_str = f"{p_base:.3e}" if np.isfinite(p_base) else "N/A"
        print(
            f"[{f_idx + 1:2d}/{num_funcs}] {func_name:<3} (D={nD:2d}) | "
            f"Base={b['Mean']:11.4e} | V2={v2['Mean']:11.4e} | V3={v3['Mean']:11.4e} | "
            f"V4={v4_mean:11.4e} | p(B)={p_str:>9} | {res_base:<4} | t={v4_total_time:6.2f}s",
            flush=True,
        )

    overall_elapsed = time.perf_counter() - overall_start

    with open(V4_CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "V4_Best",
                "V4_Mean",
                "V4_Std",
                "V4_Worst",
                "Base_Mean_Time_s",
                "V4_Mean_Time_s",
                "V4_Total_Time_s",
                "Wilcoxon_p_vs_Base",
                "Result_vs_Base",
                "Wilcoxon_p_vs_V2",
                "Result_vs_V2",
                "Wilcoxon_p_vs_V3",
                "Result_vs_V3",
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
                    repr(row["V4_Best"]),
                    repr(row["V4_Mean"]),
                    repr(row["V4_Std"]),
                    repr(row["V4_Worst"]),
                    f"{row['Base_Mean_Time_s']:.6f}",
                    f"{row['V4_Mean_Time_s']:.6f}",
                    f"{row['V4_Total_Time_s']:.6f}",
                    repr(row["Wilcoxon_p_vs_Base"]),
                    row["Result_vs_Base"],
                    repr(row["Wilcoxon_p_vs_V2"]),
                    row["Result_vs_V2"],
                    repr(row["Wilcoxon_p_vs_V3"]),
                    row["Result_vs_V3"],
                ]
            )

    with open(MASTER_CSV_PATH, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "Func",
                "Dim",
                "Base_Best",
                "Base_Mean",
                "Base_Std",
                "Base_Mean_Time_s",
                "V1_Best",
                "V1_Mean",
                "V1_Std",
                "V1_Mean_Time_s",
                "V1_p_vs_Base",
                "V1_vs_Base",
                "V2_Best",
                "V2_Mean",
                "V2_Std",
                "V2_Mean_Time_s",
                "V2_p_vs_Base",
                "V2_vs_Base",
                "V3_Best",
                "V3_Mean",
                "V3_Std",
                "V3_Mean_Time_s",
                "V3_p_vs_Base",
                "V3_vs_Base",
                "V4_Best",
                "V4_Mean",
                "V4_Std",
                "V4_Mean_Time_s",
                "V4_p_vs_Base",
                "V4_vs_Base",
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
                    repr(row["V1_Best"]),
                    repr(row["V1_Mean"]),
                    repr(row["V1_Std"]),
                    f"{row['V1_Mean_Time_s']:.6f}",
                    repr(row["V1_p_vs_Base"]),
                    row["V1_vs_Base"],
                    repr(row["V2_Best"]),
                    repr(row["V2_Mean"]),
                    repr(row["V2_Std"]),
                    f"{row['V2_Mean_Time_s']:.6f}",
                    repr(row["V2_p_vs_Base"]),
                    row["V2_vs_Base"],
                    repr(row["V3_Best"]),
                    repr(row["V3_Mean"]),
                    repr(row["V3_Std"]),
                    f"{row['V3_Mean_Time_s']:.6f}",
                    repr(row["V3_p_vs_Base"]),
                    row["V3_vs_Base"],
                    repr(row["V4_Best"]),
                    repr(row["V4_Mean"]),
                    repr(row["V4_Std"]),
                    f"{row['V4_Mean_Time_s']:.6f}",
                    repr(row["Wilcoxon_p_vs_Base"]),
                    row["Result_vs_Base"],
                ]
            )

    np.savez(
        V4_NPZ_PATH,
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
        wilcoxon_p_vs_v3=wilcoxon_p_vs_v3,
        outcomes_vs_v3=np.array(outcomes_vs_v3),
    )

    header = (
        f"{'Func':<4} {'Dim':>3} {'Base_Mean':>12} {'V1_Mean':>12} "
        f"{'V2_Mean':>12} {'V3_Mean':>12} {'V4_Mean':>12} {'V4_Std':>12} "
        f"{'p(V4vB)':>10} {'V4vBase':>7}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("Master Comparison Table: Baseline vs V1 vs V2 vs V3 vs V4 (Dimension-Aware Q-SFOA)")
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
            f"{row['V4_Mean']:>12.4e} {row['V4_Std']:>12.4e} "
            f"{p_str} {row['Result_vs_Base']:>7}"
        )
    print(sep)

    lb_header = (
        f"{'Variant':<26} {'Wins':>5} {'Ties':>5} {'Losses':>6} "
        f"{'Sig_W':>6} {'Sig_L':>6} {'Avg_Run_s':>10} {'Total_s':>10}"
    )
    lb_sep = "-" * len(lb_header)
    print("\n" + lb_sep)
    print("Variant Leaderboard (vs Classical Baseline SFOA, tol=1e-15)")
    print(lb_sep)
    print(lb_header)
    print(lb_sep)
    specs = [
        ("V1 (5Q Entangled)", "V1_vs_Base", "V1_p_vs_Base", "V1_Mean_Time_s", "V1_Total_Time_s"),
        ("V2 (Diversity 5Q)", "V2_vs_Base", "V2_p_vs_Base", "V2_Mean_Time_s", "V2_Total_Time_s"),
        ("V3 (V2 + Global GP)", "V3_vs_Base", "V3_p_vs_Base", "V3_Mean_Time_s", "V3_Total_Time_s"),
        ("V4 (Dim-Aware Q-SFOA)", "Result_vs_Base", "Wilcoxon_p_vs_Base", "V4_Mean_Time_s", "V4_Total_Time_s"),
    ]
    for label, res_k, p_k, mt_k, tt_k in specs:
        w = sum(1 for r in rows if r[res_k] == "Win")
        t = sum(1 for r in rows if r[res_k] == "Tie")
        l = sum(1 for r in rows if r[res_k] == "Loss")
        sw = sum(1 for r in rows if r[res_k] == "Win" and r[p_k] < 0.05)
        sl = sum(1 for r in rows if r[res_k] == "Loss" and r[p_k] < 0.05)
        avg_t = float(np.mean([r[mt_k] for r in rows]))
        tot_t = float(np.sum([r[tt_k] for r in rows]))
        print(
            f"{label:<26} {w:>5d} {t:>5d} {l:>6d} {sw:>6d} {sl:>6d} {avg_t:>10.3f} {tot_t:>10.2f}"
        )
    print(lb_sep)

    wins_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Win"]
    losses_base = [r["Func"] for r in rows if r["Result_vs_Base"] == "Loss"]
    print(f"V4 vs Baseline Wins  : {', '.join(wins_base) if wins_base else 'None'}")
    print(f"V4 vs Baseline Losses: {', '.join(losses_base) if losses_base else 'None'}")
    print(f"Total Execution Time : {overall_elapsed:.3f} s ({overall_elapsed / 60.0:.2f} min)")
    print(f"Saved V4 CSV         : {V4_CSV_PATH}")
    print(f"Saved V4 NPZ         : {V4_NPZ_PATH}")
    print(f"Saved Master CSV     : {MASTER_CSV_PATH}")


if __name__ == "__main__":
    main()
