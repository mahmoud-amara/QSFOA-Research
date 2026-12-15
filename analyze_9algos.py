"""Phase 4B Statistical Analysis: Merge & Compare All 9 Algorithms Across 5 Benchmark Suites."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

ALGO_NAMES = ["QSFOA_V5c", "SFOA", "WOA", "HHO", "MPA", "L-SHADE", "ARDO", "PAC", "POA"]
COMPETITOR_ALGOS = ALGO_NAMES[2:]
OTHER_ALGOS = ALGO_NAMES[1:]

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "competitors" / "results"

SUITES = [
    {
        "name": "classical_d30",
        "label": "Classical (24)",
        "v5c_npz": BASE_DIR / "pub_final_30runs_d30_v5c_raw.npz",
        "tie_tol": 1e-15,
        "wilcoxon_zero_tol": 1e-15,
    },
    {
        "name": "cec2017_d10",
        "label": "CEC 2017 D=10 (29)",
        "v5c_npz": BASE_DIR / "pub_cec2017_d10_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2022_d10",
        "label": "CEC 2022 D=10 (12)",
        "v5c_npz": BASE_DIR / "pub_cec2022_d10_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2017_d30",
        "label": "CEC 2017 D=30 (29)",
        "v5c_npz": BASE_DIR / "pub_cec2017_d30_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2022_d20",
        "label": "CEC 2022 D=20 (12)",
        "v5c_npz": BASE_DIR / "pub_cec2022_d20_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
]

FRIEDMAN_TIE_TOL = 1e-8
ALPHA = 0.05


def tie_aware_ranks(means_row, tol=FRIEDMAN_TIE_TOL):
    """Assign 1-based average ranks where |m_i - m_j| <= tol clusters are tied."""
    n = len(means_row)
    order = np.argsort(means_row, kind="mergesort")
    sorted_vals = means_row[order]
    ranks = np.empty(n, dtype=np.float64)

    start = 0
    while start < n:
        end = start
        while end + 1 < n and (sorted_vals[end + 1] - sorted_vals[start]) <= tol:
            end += 1
        avg_rank = 0.5 * ((start + 1) + (end + 1))
        for k in range(start, end + 1):
            ranks[order[k]] = avg_rank
        start = end + 1
    return ranks


def _compute_wilcoxon(qs_vals, other_vals, zero_tol):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if np.all(np.abs(other_vals - qs_vals) <= zero_tol):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(other_vals, qs_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify_sig(qs_mean, other_mean, p_val, tie_tol):
    """Return '+' if QSFOA_V5c beats competitor, '-' if worse, else '='."""
    if p_val < ALPHA and qs_mean < other_mean - tie_tol:
        return "+"
    if p_val < ALPHA and qs_mean > other_mean + tie_tol:
        return "-"
    return "="


def load_and_merge_suite(suite_cfg):
    """Load archived SFOA/QSFOA_V5c and 7 competitors for one suite."""
    sname = suite_cfg["name"]
    arch = np.load(suite_cfg["v5c_npz"])
    func_labels = np.array([str(x) for x in arch["funcs"]])
    n_funcs = len(func_labels)
    n_algos = len(ALGO_NAMES)
    n_runs = 30
    n_curve = 2000

    fitness = np.empty((n_funcs, n_algos, n_runs), dtype=np.float64)
    mean_curves = np.empty((n_funcs, n_algos, n_curve), dtype=np.float64)
    times = np.empty((n_funcs, n_algos, n_runs), dtype=np.float64)

    # Index 0: QSFOA_V5c, Index 1: SFOA
    fitness[:, 0, :] = arch["v5c_fitness"]
    fitness[:, 1, :] = arch["base_fitness"]
    mean_curves[:, 0, :] = arch["v5c_mean_curves"]
    mean_curves[:, 1, :] = arch["base_mean_curves"]
    times[:, 0, :] = arch["v5c_times"]
    times[:, 1, :] = arch["base_times"]

    for a_idx, algo in enumerate(COMPETITOR_ALGOS, start=2):
        ckpt_path = CKPT_DIR / f"{sname}_{algo}_raw.npz"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing competitor checkpoint: {ckpt_path}")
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

    # Save unified 9-algorithm raw archive
    out_raw = BASE_DIR / f"pub_9algos_{sname}_raw.npz"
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

    # Compute per-function stats, tie-aware ranks, and Wilcoxon vs QSFOA_V5c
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

    # Save detailed per-function CSV
    out_csv = BASE_DIR / f"pub_9algos_{sname}_stats.csv"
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


def summarize_view(view_name, suite_slices):
    """Aggregate tie-aware Friedman ranks, chi2/p, and pairwise +/=/- counts."""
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
    suite_data = {}
    for cfg in SUITES:
        suite_data[cfg["name"]] = load_and_merge_suite(cfg)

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

    summaries = [summarize_view(vname, vslices) for vname, vslices in views]

    # Save master summary CSV
    master_csv = BASE_DIR / "pub_9algos_master_summary.csv"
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

    # Table A: Friedman Average Ranks
    print("\n" + "=" * 136)
    print("TABLE A: TIE-AWARE FRIEDMAN AVERAGE RANKS ACROSS ALL 9 ALGORITHMS (1.00 = BEST, tol=1e-8)")
    print("=" * 136)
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

    # Table B: Pairwise Wilcoxon (+ / = / -) of QSFOA_V5c vs Each Competitor
    print("\n" + "=" * 136)
    print("TABLE B: PAIRWISE TWO-SIDED WILCOXON (+ / = / -, alpha = 0.05) — QSFOA_V5c vs 8 COMPETITORS")
    print("=" * 136)
    hdr_b = f"{'Reporting View':<27} | " + " | ".join(f"{a:>11}" for a in OTHER_ALGOS)
    print(hdr_b)
    print("-" * len(hdr_b))
    for sm in summaries:
        wtl_str = " | ".join(f"{f'{p}/{e}/{m}':>11}" for p, e, m in sm["wtl_counts"])
        print(f"{sm['view']:<27} | {wtl_str}")

    # Table C: Mean Runtime per Run (s)
    print("\n" + "=" * 136)
    print("TABLE C: MEAN WALL-CLOCK RUNTIME PER RUN (s) ACROSS ALL 9 ALGORITHMS (30 RUNS)")
    print("=" * 136)
    hdr_c = f"{'Benchmark Suite':<27} | " + " | ".join(f"{a:>9}" for a in ALGO_NAMES)
    print(hdr_c)
    print("-" * len(hdr_c))
    for cfg in SUITES:
        sd = suite_data[cfg["name"]]
        avg_t = np.mean(sd["mean_times"], axis=0)
        t_str = " | ".join(f"{t:9.3f}" for t in avg_t)
        print(f"{cfg['label']:<27} | {t_str}")

    print("=" * 136)
    print(f"Saved Master Summary CSV: {master_csv}")
    print("Saved 9-Algorithm NPZs/CSVs: pub_9algos_<suite>_raw.npz and pub_9algos_<suite>_stats.csv")


if __name__ == "__main__":
    main()
