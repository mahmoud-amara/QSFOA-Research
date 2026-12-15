"""Phase 4C Statistical Analysis: Merge & Compare All 10 Algorithms Across 5 Benchmark Suites."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
import sys
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import friedmanchisquare

from analysis.stats_utils import (
    FRIEDMAN_TIE_TOL,
    SUITES,
    _classify_sig,
    _compute_wilcoxon,
    tie_aware_ranks,
)
from qsfoa.paths import CHECKPOINTS_COMPETITORS_DIR, RESULTS_10ALGOS_DIR

ALGO_NAMES = ["QSFOA_V5c", "SFOA", "WOA", "HHO", "MPA", "L-SHADE", "QPSO", "ARDO", "PAC", "POA"]
COMPETITOR_ALGOS = ALGO_NAMES[2:]
OTHER_ALGOS = ALGO_NAMES[1:]

CKPT_DIR = CHECKPOINTS_COMPETITORS_DIR
OUT_DIR = RESULTS_10ALGOS_DIR


def load_and_merge_suite_10(suite_cfg):
    """Load archived SFOA/QSFOA_V5c + 8 checkpoints when present, else tracked consolidated NPZ."""
    sname = suite_cfg["name"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_raw = OUT_DIR / f"pub_10algos_{sname}_raw.npz"

    ckpt_paths = [CKPT_DIR / f"{sname}_{algo}_raw.npz" for algo in COMPETITOR_ALGOS]
    can_merge_from_checkpoints = suite_cfg["v5c_npz"].is_file() and all(p.is_file() for p in ckpt_paths)

    if can_merge_from_checkpoints:
        arch = np.load(suite_cfg["v5c_npz"])
        func_labels = np.array([str(x) for x in arch["funcs"]])
        n_funcs = len(func_labels)
        n_algos = len(ALGO_NAMES)
        n_runs = 30
        n_curve = 2000

        fitness = np.empty((n_funcs, n_algos, n_runs), dtype=np.float64)
        mean_curves = np.empty((n_funcs, n_algos, n_curve), dtype=np.float64)
        times = np.empty((n_funcs, n_algos, n_runs), dtype=np.float64)

        fitness[:, 0, :] = arch["v5c_fitness"]
        fitness[:, 1, :] = arch["base_fitness"]
        mean_curves[:, 0, :] = arch["v5c_mean_curves"]
        mean_curves[:, 1, :] = arch["base_mean_curves"]
        times[:, 0, :] = arch["v5c_times"]
        times[:, 1, :] = arch["base_times"]

        for a_idx, (algo, ckpt_path) in enumerate(zip(COMPETITOR_ALGOS, ckpt_paths), start=2):
            comp = np.load(ckpt_path)
            comp_labels = [str(x) for x in comp["func_labels"]]
            if comp_labels != list(func_labels):
                raise ValueError(f"Label mismatch in {ckpt_path}: {comp_labels} != {list(func_labels)}")
            fit_c = comp["fitness"]
            cur_c = comp["mean_curves"]
            tim_c = comp["times"]
            if fit_c.shape != (n_funcs, n_runs) or cur_c.shape != (n_funcs, n_curve) or tim_c.shape != (n_funcs, n_runs):
                raise ValueError(f"Shape mismatch in {ckpt_path}")
            if not (np.all(np.isfinite(fit_c)) and np.all(np.isfinite(cur_c)) and np.all(np.isfinite(tim_c))):
                raise ValueError(f"Non-finite values in {ckpt_path}")
            fitness[:, a_idx, :] = fit_c
            mean_curves[:, a_idx, :] = cur_c
            times[:, a_idx, :] = tim_c

        extra = {}
        if "in_sfoa_table4" in arch:
            extra["in_sfoa_table4"] = np.asarray(arch["in_sfoa_table4"], dtype=bool)
        if "f_opts" in arch:
            extra["f_opts"] = np.asarray(arch["f_opts"], dtype=np.float64)

        save_dict = {
            "func_labels": func_labels,
            "algo_names": np.array(ALGO_NAMES),
            "suite_name": np.array(sname),
            "fitness": fitness,
            "mean_curves": mean_curves,
            "times": times,
        }
        save_dict.update(extra)
        np.savez(out_raw, **save_dict)
    elif out_raw.is_file():
        with np.load(out_raw) as d:
            func_labels = np.array([str(x) for x in d["func_labels"]])
            n_funcs = len(func_labels)
            n_algos = len(ALGO_NAMES)
            fitness = d["fitness"].copy()
            times = d["times"].copy()
            extra = {}
            if "in_sfoa_table4" in d:
                extra["in_sfoa_table4"] = np.asarray(d["in_sfoa_table4"], dtype=bool)
            if "f_opts" in d:
                extra["f_opts"] = np.asarray(d["f_opts"], dtype=np.float64)
    else:
        raise FileNotFoundError(
            f"Neither checkpoints ({CKPT_DIR}) nor consolidated archive ({out_raw}) found for {sname}."
        )

    means = np.mean(fitness, axis=2)
    stds = np.std(fitness, axis=2, ddof=1)
    bests = np.min(fitness, axis=2)
    medians = np.median(fitness, axis=2)
    mean_times = np.mean(times, axis=2)

    ranks = np.empty((n_funcs, n_algos), dtype=np.float64)
    sigs = [["" for _ in OTHER_ALGOS] for _ in range(n_funcs)]
    p_vals = np.ones((n_funcs, len(OTHER_ALGOS)), dtype=np.float64)

    tie_tol = suite_cfg["tie_tol"]
    zero_tol = suite_cfg["wilcoxon_zero_tol"]

    for f_idx in range(n_funcs):
        ranks[f_idx, :] = tie_aware_ranks(means[f_idx, :], tol=FRIEDMAN_TIE_TOL)
        for o_idx in range(len(OTHER_ALGOS)):
            a_col = o_idx + 1
            p = _compute_wilcoxon(fitness[f_idx, 0, :], fitness[f_idx, a_col, :], zero_tol)
            p_vals[f_idx, o_idx] = p
            sigs[f_idx][o_idx] = _classify_sig(means[f_idx, 0], means[f_idx, a_col], p, tie_tol)

    out_csv = OUT_DIR / f"pub_10algos_{sname}_stats.csv"
    header = ["Func"]
    for algo in ALGO_NAMES:
        header.extend([f"{algo}_Mean", f"{algo}_Std", f"{algo}_Best", f"{algo}_Median", f"{algo}_Mean_Time_s"])
    for algo in OTHER_ALGOS:
        header.extend([f"p_QSFOA_vs_{algo}", f"Sig_QSFOA_vs_{algo}"])
    for algo in ALGO_NAMES:
        header.append(f"Rank_{algo}")

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for f_idx, flabel in enumerate(func_labels):
            row = [flabel]
            for a_idx in range(n_algos):
                row.extend([
                    f"{means[f_idx, a_idx]:.10e}",
                    f"{stds[f_idx, a_idx]:.10e}",
                    f"{bests[f_idx, a_idx]:.10e}",
                    f"{medians[f_idx, a_idx]:.10e}",
                    f"{mean_times[f_idx, a_idx]:.6f}",
                ])
            for o_idx in range(len(OTHER_ALGOS)):
                row.extend([f"{p_vals[f_idx, o_idx]:.6e}", sigs[f_idx][o_idx]])
            for a_idx in range(n_algos):
                row.append(f"{ranks[f_idx, a_idx]:.4f}")
            writer.writerow(row)

    return {
        "name": sname,
        "label": suite_cfg["label"],
        "func_labels": func_labels,
        "means": means,
        "ranks": ranks,
        "sigs": np.array(sigs),
        "mean_times": mean_times,
        "extra": extra,
    }


def summarize_view_10(view_name, suite_slices):
    """Aggregate tie-aware Friedman ranks, chi2/p, and pairwise +/=/- counts for 10 algos."""
    ranks_list = []
    sigs_list = []
    for sdata, mask in suite_slices:
        ranks_list.append(sdata["ranks"][mask])
        sigs_list.append(sdata["sigs"][mask])

    all_ranks = np.vstack(ranks_list)
    all_sigs = np.vstack(sigs_list)
    avg_ranks = np.mean(all_ranks, axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2, p_val = friedmanchisquare(*[all_ranks[:, j] for j in range(len(ALGO_NAMES))])
    chi2 = 0.0 if np.isnan(chi2) else float(chi2)
    p_val = 1.0 if np.isnan(p_val) else float(p_val)

    wtl_counts = []
    for o_idx in range(len(OTHER_ALGOS)):
        col = all_sigs[:, o_idx]
        plus = int(np.sum(col == "+"))
        eq = int(np.sum(col == "="))
        minus = int(np.sum(col == "-"))
        wtl_counts.append((plus, eq, minus))

    return {
        "view": view_name,
        "n_funcs": int(all_ranks.shape[0]),
        "avg_ranks": avg_ranks,
        "chi2": chi2,
        "p_val": p_val,
        "wtl_counts": wtl_counts,
    }


def main():
    suite_data = {cfg["name"]: load_and_merge_suite_10(cfg) for cfg in SUITES}

    cl = suite_data["classical_d30"]
    c17_10 = suite_data["cec2017_d10"]
    c22_10 = suite_data["cec2022_d10"]
    c17_30 = suite_data["cec2017_d30"]
    c22_20 = suite_data["cec2022_d20"]

    all_cl = np.ones(len(cl["func_labels"]), dtype=bool)
    all_c17_10 = np.ones(len(c17_10["func_labels"]), dtype=bool)
    p9_c22_10 = c22_10["extra"]["in_sfoa_table4"]
    all_c22_10 = np.ones(len(c22_10["func_labels"]), dtype=bool)
    all_c17_30 = np.ones(len(c17_30["func_labels"]), dtype=bool)
    all_c22_20 = np.ones(len(c22_20["func_labels"]), dtype=bool)

    views = [
        ("Classical (24)", [(cl, all_cl)]),
        ("CEC 2017 D=10 (29)", [(c17_10, all_c17_10)]),
        ("CEC 2022 D=10 Paper9 (9)", [(c22_10, p9_c22_10)]),
        ("CEC 2022 D=10 Full12 (12)", [(c22_10, all_c22_10)]),
        ("Exact SFOA Suite (62)", [(cl, all_cl), (c17_10, all_c17_10), (c22_10, p9_c22_10)]),
        ("CEC 2017 D=30 (29)", [(c17_30, all_c17_30)]),
        ("CEC 2022 D=20 (12)", [(c22_20, all_c22_20)]),
        ("High-Complexity (65)", [(cl, all_cl), (c17_30, all_c17_30), (c22_20, all_c22_20)]),
    ]

    summaries = [summarize_view_10(vname, vslices) for vname, vslices in views]

    master_csv = OUT_DIR / "pub_10algos_master_summary.csv"
    with open(master_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["View", "N_Funcs", "Friedman_Chi2", "Friedman_p"]
            + [f"Rank_{a}" for a in ALGO_NAMES]
            + [f"WTL_vs_{a}" for a in OTHER_ALGOS]
        )
        for sm in summaries:
            writer.writerow(
                [sm["view"], sm["n_funcs"], f"{sm['chi2']:.4f}", f"{sm['p_val']:.6e}"]
                + [f"{r:.4f}" for r in sm["avg_ranks"]]
                + [f"{p}/{e}/{m}" for p, e, m in sm["wtl_counts"]]
            )

        writer.writerow([])
        writer.writerow(["Suite_Runtime_s"] + ALGO_NAMES)
        for cfg in SUITES:
            sd = suite_data[cfg["name"]]
            avg_t = np.mean(sd["mean_times"], axis=0)
            writer.writerow([cfg["label"]] + [f"{t:.4f}" for t in avg_t])

    # Table A: Friedman Average Ranks across all 10 algorithms
    print("\n" + "=" * 148)
    print("TABLE A: TIE-AWARE FRIEDMAN AVERAGE RANKS ACROSS ALL 10 ALGORITHMS (1.00 = BEST, tol=1e-8)")
    print("=" * 148)
    hdr_a = (
        f"{'Reporting View':<27} | "
        + " | ".join(f"{a:>9}" for a in ALGO_NAMES)
        + f" | {'Chi2':>8} | {'p-value':>10}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))
    for sm in summaries:
        ranks_str = " | ".join(f"{r:9.4f}" for r in sm["avg_ranks"])
        print(f"{sm['view']:<27} | {ranks_str} | {sm['chi2']:8.2f} | {sm['p_val']:10.3e}")

    # Table B: Pairwise Wilcoxon (+ / = / -) of QSFOA_V5c vs all 9 competitors
    print("\n" + "=" * 148)
    print("TABLE B: PAIRWISE TWO-SIDED WILCOXON (+ / = / -, alpha = 0.05) — QSFOA_V5c vs 9 COMPETITORS")
    print("=" * 148)
    hdr_b = f"{'Reporting View':<27} | " + " | ".join(f"{a:>10}" for a in OTHER_ALGOS)
    print(hdr_b)
    print("-" * len(hdr_b))
    for sm in summaries:
        wtl_str = " | ".join(f"{f'{p}/{e}/{m}':>10}" for p, e, m in sm["wtl_counts"])
        print(f"{sm['view']:<27} | {wtl_str}")

    # Direct highlight of QSFOA_V5c vs QPSO
    qpso_idx = OTHER_ALGOS.index("QPSO")
    print("\nDirect Quantum Metaheuristic Comparison (QSFOA_V5c vs QPSO, alpha = 0.05):")
    for sm in summaries:
        p, e, m = sm["wtl_counts"][qpso_idx]
        qs_r = sm["avg_ranks"][0]
        qp_r = sm["avg_ranks"][ALGO_NAMES.index("QPSO")]
        print(f"  - {sm['view']:<27}: W/T/L = {p}/{e}/{m} | Friedman Rank {qs_r:.4f} (QSFOA_V5c) vs {qp_r:.4f} (QPSO)")

    # Table C: Mean Runtime per Run (s)
    print("\n" + "=" * 148)
    print("TABLE C: MEAN WALL-CLOCK RUNTIME PER RUN (s) ACROSS ALL 10 ALGORITHMS (30 RUNS)")
    print("=" * 148)
    hdr_c = f"{'Benchmark Suite':<27} | " + " | ".join(f"{a:>9}" for a in ALGO_NAMES)
    print(hdr_c)
    print("-" * len(hdr_c))
    for cfg in SUITES:
        sd = suite_data[cfg["name"]]
        avg_t = np.mean(sd["mean_times"], axis=0)
        t_str = " | ".join(f"{t:9.3f}" for t in avg_t)
        print(f"{cfg['label']:<27} | {t_str}")

    print("=" * 148)
    print(f"Saved Master Summary CSV: {master_csv}")
    print("Saved 10-Algorithm NPZs/CSVs: pub_10algos_<suite>_raw.npz and pub_10algos_<suite>_stats.csv")


if __name__ == "__main__":
    main()
