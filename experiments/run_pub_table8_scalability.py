"""Phase 5 Publication Milestone: Full Table 8 High-Dimensional Scalability (D = 30, 100, 500, 1000, 5000)."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import concurrent.futures
import csv
import math
import sys
import time
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import wilcoxon

from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.paths import (
    CHECKPOINTS_SCALABILITY_DIR,
    RESULTS_CLASSICAL_DIR,
    RESULTS_TABLE8_DIR,
)
from qsfoa.qsfoa_v5c import QSFOA_V5c
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA

Npop = 50
Max_it = 2000
num_runs = 30
TIE_TOL = 1e-8
WILCOXON_ZERO_TOL = 1e-12
ALPHA = 0.05

FUNCS_18 = [f"F{i}" for i in range(1, 19)]
HEAVY_FIRST_ORDER = [
    "F17",
    "F18",
    "F12",
    "F10",
    "F8",
    "F7",
    "F6",
    "F4",
    "F15",
    "F14",
    "F16",
    "F13",
    "F11",
    "F9",
    "F5",
    "F3",
    "F2",
    "F1",
]
assert len(HEAVY_FIRST_ORDER) == len(FUNCS_18) == 18 and set(HEAVY_FIRST_ORDER) == set(FUNCS_18)

BOUNDS_TABLE = {
    "F1": (-100.0, 100.0),
    "F2": (-10.0, 10.0),
    "F3": (-1.0, 1.0),
    "F4": (-100.0, 100.0),
    "F5": (-100.0, 100.0),
    "F6": (-30.0, 30.0),
    "F7": (-100.0, 100.0),
    "F8": (-1.28, 1.28),
    "F9": (-5.0, 10.0),
    "F10": (-500.0, 500.0),
    "F11": (-10.0, 10.0),
    "F12": (-5.0, 5.0),
    "F13": (-5.12, 5.12),
    "F14": (-32.0, 32.0),
    "F15": (-600.0, 600.0),
    "F16": (-10.0, 10.0),
    "F17": (-50.0, 50.0),
    "F18": (-50.0, 50.0),
}

RESULTS_TABLE8_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = CHECKPOINTS_SCALABILITY_DIR
ARCH_D30_NPZ = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c_raw.npz"
ARCH_D100_NPZ = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d100_v5c_raw.npz"


def get_fast_scalable_function(func_name, dim, rng=None):
    """Return (lb, ub, dim, fobj) mathematically identical to Get_Functions_details for F1-F18."""
    if func_name not in BOUNDS_TABLE:
        raise ValueError(f"Unknown scalable function: {func_name}")
    lb, ub = BOUNDS_TABLE[func_name]
    pi = math.pi

    if func_name == "F1":
        def fobj(x):
            return float(np.dot(x, x))
    elif func_name == "F2":
        def fobj(x):
            with np.errstate(over="ignore"):
                ax = np.abs(x)
                return float(np.sum(ax) + np.prod(ax))
    elif func_name == "F3":
        exps = np.arange(2, dim + 2, dtype=np.float64)

        def fobj(x):
            return float(np.sum(np.abs(x) ** exps))
    elif func_name == "F4":
        def fobj(x):
            c = np.cumsum(x)
            return float(np.dot(c, c))
    elif func_name == "F5":
        def fobj(x):
            return float(np.max(np.abs(x)))
    elif func_name == "F6":
        def fobj(x):
            x0 = x[:-1]
            return float(np.sum(100.0 * (x[1:] - x0 * x0) ** 2 + (x0 - 1.0) ** 2))
    elif func_name == "F7":
        def fobj(x):
            y = x + 0.5
            return float(np.dot(y, y))
    elif func_name == "F8":
        if rng is None:
            rng = MatlabRNG()
        k_vec = np.arange(1, dim + 1, dtype=np.float64)

        def fobj(x):
            x2 = x * x
            return float(np.dot(k_vec, x2 * x2) + rng.rand())
    elif func_name == "F9":
        half_k = 0.5 * np.arange(1, dim + 1, dtype=np.float64)

        def fobj(x):
            s = float(np.dot(half_k, x))
            s2 = s * s
            return float(np.dot(x, x) + s2 + s2 * s2)
    elif func_name == "F10":
        def fobj(x):
            return float(np.sum(-x * np.sin(np.sqrt(np.abs(x)))))
    elif func_name == "F11":
        def fobj(x):
            sx = np.sin(x)
            return float(1.0 + np.dot(sx, sx) - math.exp(-float(np.dot(x, x))))
    elif func_name == "F12":
        def fobj(x):
            x2 = x * x
            return float(0.5 * np.sum(x2 * x2 - 16.0 * x2 + 5.0 * x))
    elif func_name == "F13":
        two_pi = 2.0 * pi
        c10 = 10.0 * dim

        def fobj(x):
            return float(np.dot(x, x) - 10.0 * np.sum(np.cos(two_pi * x)) + c10)
    elif func_name == "F14":
        two_pi = 2.0 * pi
        inv_d = 1.0 / float(dim)
        c_tail = 20.0 + math.e

        def fobj(x):
            return float(
                -20.0 * math.exp(-0.2 * math.sqrt(float(np.dot(x, x)) * inv_d))
                - math.exp(float(np.sum(np.cos(two_pi * x))) * inv_d)
                + c_tail
            )
    elif func_name == "F15":
        inv_sqrt_k = 1.0 / np.sqrt(np.arange(1, dim + 1, dtype=np.float64))

        def fobj(x):
            return float(np.dot(x, x) / 4000.0 - np.prod(np.cos(x * inv_sqrt_k)) + 1.0)
    elif func_name == "F16":
        def fobj(x):
            sx = np.sin(x)
            srx = np.sin(np.sqrt(np.abs(x)))
            return float(
                (np.dot(sx, sx) - math.exp(-float(np.dot(x, x))))
                * math.exp(-float(np.dot(srx, srx)))
            )
    elif func_name == "F17":
        pi_over_d = pi / float(dim)

        def fobj(x):
            y = 1.0 + 0.25 * (x + 1.0)
            y_prev = y[:-1] - 1.0
            s_term = float(
                np.sum(y_prev * y_prev * (1.0 + 10.0 * (np.sin(pi * y[1:]) ** 2)))
            )
            ym = y[-1] - 1.0
            pen = 100.0 * float(
                np.sum(np.maximum(x - 10.0, 0.0) ** 4 + np.maximum(-x - 10.0, 0.0) ** 4)
            )
            return float(
                pi_over_d * (10.0 * (math.sin(pi * y[0]) ** 2) + s_term + ym * ym) + pen
            )
    elif func_name == "F18":
        pi3 = 3.0 * pi
        pi2 = 2.0 * pi

        def fobj(x):
            xm1 = x[:-1] - 1.0
            s_term = float(np.sum((xm1 * xm1) * (1.0 + (np.sin(pi3 * x[1:]) ** 2))))
            last = x[-1] - 1.0
            pen = 100.0 * float(
                np.sum(np.maximum(x - 5.0, 0.0) ** 4 + np.maximum(-x - 5.0, 0.0) ** 4)
            )
            return float(
                0.1
                * (
                    (math.sin(pi3 * x[0]) ** 2)
                    + s_term
                    + (last * last) * (1.0 + (math.sin(pi2 * x[-1]) ** 2))
                )
                + pen
            )

    return lb, ub, dim, fobj


def _preflight_smoke_worker(func_name):
    """Run seed=0, D=5000, Max_it=20 smoke check for SFOA and QSFOA_V5c."""
    dim = 5000
    iters = 20
    rng_b = MatlabRNG(0)
    lb_b, ub_b, d_b, fobj_b = get_fast_scalable_function(func_name, dim, rng_b)
    t0 = time.perf_counter()
    _, f_b, c_b = SFOA(Npop, iters, lb_b, ub_b, d_b, fobj_b, rng_b)
    tb_20 = time.perf_counter() - t0

    rng_q = MatlabRNG(0)
    lb_q, ub_q, d_q, fobj_q = get_fast_scalable_function(func_name, dim, rng_q)
    t1 = time.perf_counter()
    _, f_q, c_q = QSFOA_V5c(Npop, iters, lb_q, ub_q, d_q, fobj_q, rng_q)
    tq_20 = time.perf_counter() - t1

    if math.isnan(f_b) or math.isnan(f_q) or np.any(np.isnan(c_b)) or np.any(np.isnan(c_q)):
        raise ValueError(f"NaN detected in D=5000 pre-flight on {func_name}")
    return func_name, float(f_b), float(tb_20), float(f_q), float(tq_20)


def run_preflight(max_workers):
    """Step 0: Verify F1-F18 mathematical equivalence and audit D=5000 speed/overflow."""
    print("=" * 98)
    print("STEP 0: HIGH-DIMENSIONAL PRE-FLIGHT & OVERFLOW AUDIT")
    print("=" * 98)

    test_rng = np.random.default_rng(2026)
    max_rel_err = 0.0
    for dim in (30, 100):
        for fname in FUNCS_18:
            rng_ref = MatlabRNG(123)
            rng_fast = MatlabRNG(123)
            lb_r, ub_r, _, f_ref = Get_Functions_details(fname, rng_ref)
            lb_f, ub_f, _, f_fast = get_fast_scalable_function(fname, dim, rng_fast)
            assert lb_r == lb_f and ub_r == ub_f
            for trial in range(5):
                if fname == "F2" and dim == 100 and trial < 3:
                    x = test_rng.uniform(-1.5, 1.5, size=dim)
                else:
                    x = test_rng.uniform(lb_r, ub_r, size=dim)
                v_ref = f_ref(x.copy())
                v_fast = f_fast(x.copy())
                if math.isinf(v_ref) and math.isinf(v_fast):
                    continue
                err = abs(v_ref - v_fast) / max(1.0, abs(v_ref), abs(v_fast))
                max_rel_err = max(max_rel_err, err)
                assert err <= 1e-12, f"Equivalence mismatch {fname} D={dim}: {v_ref} vs {v_fast}"
    print(f"1. Vectorized F1-F18 Equivalence vs Get_Functions_details (D=30, D=100): PASS (max_rel_err={max_rel_err:.3e})")

    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for fname, fb, tb, fq, tq in executor.map(_preflight_smoke_worker, FUNCS_18):
            results[fname] = (fb, tb, fq, tq)

    print("2. D=5000 Smoke & Overflow Audit (seed=0, Npop=50, Max_it=20 -> extrapolated Max_it=2000):")
    print(f"   {'Func':<6} | {'SFOA(20it)':>12} | {'V5c(20it)':>12} | {'Est SFOA(s)':>11} | {'Est V5c(s)':>11}")
    print("   " + "-" * 64)
    tot_single = 0.0
    for fname in FUNCS_18:
        fb, tb, fq, tq = results[fname]
        est_b = tb * 100.0
        est_q = tq * 100.0
        tot_single += est_b + est_q
        print(f"   {fname:<6} | {fb:12.4e} | {fq:12.4e} | {est_b:11.1f} | {est_q:11.1f}")
    est_d5000_min = (tot_single * num_runs) / (max_workers * 60.0)
    print(f"   Estimated D=5000 Wall-Clock Time (18 funcs x 30 runs on {max_workers} workers): ~{est_d5000_min:.1f} min", flush=True)


def run_paired_highd_task(task):
    """Run both SFOA and QSFOA_V5c sequentially in one worker for (dim, func_name, seed)."""
    dim, func_name, seed = task

    rng_b = MatlabRNG(seed)
    lb_b, ub_b, d_b, fobj_b = get_fast_scalable_function(func_name, dim, rng_b)
    t0 = time.perf_counter()
    _, f_b, c_b = SFOA(Npop, Max_it, lb_b, ub_b, d_b, fobj_b, rng_b)
    t_b = time.perf_counter() - t0

    rng_q = MatlabRNG(seed)
    lb_q, ub_q, d_q, fobj_q = get_fast_scalable_function(func_name, dim, rng_q)
    t1 = time.perf_counter()
    _, f_q, c_q = QSFOA_V5c(Npop, Max_it, lb_q, ub_q, d_q, fobj_q, rng_q)
    t_q = time.perf_counter() - t1

    if math.isnan(f_b) or math.isnan(f_q) or np.any(np.isnan(c_b)) or np.any(np.isnan(c_q)):
        raise ValueError(f"NaN encountered in {func_name} D={dim} seed={seed}")

    return func_name, seed, float(f_b), c_b, float(t_b), float(f_q), c_q, float(t_q)


def _is_valid_func_ckpt(path, expected_func, expected_dim):
    if not path.is_file():
        return False
    try:
        with np.load(path) as d:
            req = {
                "func_id",
                "dim",
                "sfoa_fitness",
                "v5c_fitness",
                "sfoa_mean_curve",
                "v5c_mean_curve",
                "sfoa_times",
                "v5c_times",
            }
            if not req.issubset(set(d.files)):
                return False
            if str(d["func_id"]) != expected_func or int(d["dim"]) != expected_dim:
                return False
            if d["sfoa_fitness"].shape != (num_runs,) or d["v5c_fitness"].shape != (num_runs,):
                return False
            if d["sfoa_mean_curve"].shape != (Max_it,) or d["v5c_mean_curve"].shape != (Max_it,):
                return False
            if d["sfoa_times"].shape != (num_runs,) or d["v5c_times"].shape != (num_runs,):
                return False
            for k in ("sfoa_fitness", "v5c_fitness", "sfoa_mean_curve", "v5c_mean_curve", "sfoa_times", "v5c_times"):
                if np.any(np.isnan(d[k])):
                    return False
        return True
    except Exception:
        return False


def _safe_mean(vals):
    if np.any(np.isinf(vals)):
        return float("inf")
    return float(np.mean(vals))


def _safe_std(vals):
    if np.any(np.isinf(vals)):
        return 0.0 if np.all(np.isinf(vals)) else float("inf")
    return float(np.std(vals, ddof=1))


def _compute_stats(sfoa_vals, v5c_vals):
    """Compute Mean, Std, Best, Wilcoxon p, WTL, and Sig handling inf safely."""
    s_mean = _safe_mean(sfoa_vals)
    v_mean = _safe_mean(v5c_vals)
    s_std = _safe_std(sfoa_vals)
    v_std = _safe_std(v5c_vals)
    s_best = float(np.min(sfoa_vals))
    v_best = float(np.min(v5c_vals))

    if math.isinf(s_mean) and math.isinf(v_mean):
        wtl = "Tie"
    elif math.isinf(s_mean) and not math.isinf(v_mean):
        wtl = "Win"
    elif math.isinf(v_mean) and not math.isinf(s_mean):
        wtl = "Loss"
    elif v_mean < s_mean - TIE_TOL:
        wtl = "Win"
    elif v_mean > s_mean + TIE_TOL:
        wtl = "Loss"
    else:
        wtl = "Tie"

    if np.array_equal(sfoa_vals, v5c_vals):
        p_val = 1.0
    elif np.any(np.isinf(sfoa_vals)) or np.any(np.isinf(v5c_vals)):
        # Rank-safe sign comparison when inf appears on either side
        diffs = np.sign(sfoa_vals - v5c_vals)
        if np.all(diffs == 0.0) or np.any(np.isnan(diffs)):
            p_val = 1.0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            p_val = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)
    elif np.all(np.abs(sfoa_vals - v5c_vals) <= WILCOXON_ZERO_TOL):
        p_val = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = wilcoxon(sfoa_vals, v5c_vals, zero_method="wilcox", alternative="two-sided")
        p_val = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)

    if p_val < ALPHA and wtl == "Win":
        sig = "+"
    elif p_val < ALPHA and wtl == "Loss":
        sig = "-"
    else:
        sig = "="

    return {
        "s_mean": s_mean,
        "s_std": s_std,
        "s_best": s_best,
        "v_mean": v_mean,
        "v_std": v_std,
        "v_best": v_best,
        "p_val": p_val,
        "wtl": wtl,
        "sig": sig,
    }


def _save_dim_outputs(dim, sfoa_fit, v5c_fit, sfoa_curves, v5c_curves, sfoa_times, v5c_times):
    """Save consolidated NPZ and stats CSV for a finished dimension and print summary."""
    out_npz = RESULTS_TABLE8_DIR / f"pub_table8_d{dim}_v5c_raw.npz"
    np.savez(
        out_npz,
        func_labels=np.array(FUNCS_18),
        dim=np.array(dim, dtype=np.int64),
        sfoa_fitness=sfoa_fit,
        v5c_fitness=v5c_fit,
        sfoa_mean_curves=sfoa_curves,
        v5c_mean_curves=v5c_curves,
        sfoa_times=sfoa_times,
        v5c_times=v5c_times,
    )

    out_csv = RESULTS_TABLE8_DIR / f"pub_table8_d{dim}_v5c.csv"
    rows = []
    wins = ties = losses = plus = eq = minus = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Func",
            "Dim",
            "SFOA_Best",
            "SFOA_Mean",
            "SFOA_Std",
            "SFOA_Mean_Time_s",
            "V5c_Best",
            "V5c_Mean",
            "V5c_Std",
            "V5c_Mean_Time_s",
            "Wilcoxon_p",
            "WTL",
            "Sig",
        ])
        for idx, fname in enumerate(FUNCS_18):
            st = _compute_stats(sfoa_fit[idx], v5c_fit[idx])
            st_t = float(np.mean(sfoa_times[idx]))
            vt_t = float(np.mean(v5c_times[idx]))
            if st["wtl"] == "Win":
                wins += 1
            elif st["wtl"] == "Loss":
                losses += 1
            else:
                ties += 1
            if st["sig"] == "+":
                plus += 1
            elif st["sig"] == "-":
                minus += 1
            else:
                eq += 1
            writer.writerow([
                fname,
                dim,
                f"{st['s_best']:.10e}",
                f"{st['s_mean']:.10e}",
                f"{st['s_std']:.10e}",
                f"{st_t:.6f}",
                f"{st['v_best']:.10e}",
                f"{st['v_mean']:.10e}",
                f"{st['v_std']:.10e}",
                f"{vt_t:.6f}",
                f"{st['p_val']:.6e}",
                st["wtl"],
                st["sig"],
            ])
            rows.append((fname, st, st_t, vt_t))

    s_avg_t = float(np.mean(sfoa_times))
    v_avg_t = float(np.mean(v5c_times))
    ovh = ((v_avg_t - s_avg_t) / s_avg_t) * 100.0
    print(
        f"==> D={dim:<4} COMPLETE | W/T/L = {wins}/{ties}/{losses} | "
        f"Wilcoxon (+/=/-) = {plus}/{eq}/{minus} | "
        f"SFOA Avg_t={s_avg_t:.2f}s | V5c Avg_t={v_avg_t:.2f}s | Overhead={ovh:+.2f}%",
        flush=True,
    )
    return rows


def execute_dimension(dim, executor, preset_cache=None):
    """Execute or resume all 18 functions for one dimension."""
    sfoa_fit = np.empty((18, num_runs), dtype=np.float64)
    v5c_fit = np.empty((18, num_runs), dtype=np.float64)
    sfoa_curves = np.empty((18, Max_it), dtype=np.float64)
    v5c_curves = np.empty((18, Max_it), dtype=np.float64)
    sfoa_times = np.empty((18, num_runs), dtype=np.float64)
    v5c_times = np.empty((18, num_runs), dtype=np.float64)

    preset_cache = preset_cache or {}
    fname_to_idx = {f: i for i, f in enumerate(FUNCS_18)}

    print(f"\n--- Processing D = {dim} (18 functions x {num_runs} runs) ---", flush=True)
    for fname in HEAVY_FIRST_ORDER:
        f_idx = fname_to_idx[fname]
        if fname in preset_cache:
            pf = preset_cache[fname]
            sfoa_fit[f_idx] = pf["sfoa_fitness"]
            v5c_fit[f_idx] = pf["v5c_fitness"]
            sfoa_curves[f_idx] = pf["sfoa_mean_curve"]
            v5c_curves[f_idx] = pf["v5c_mean_curve"]
            sfoa_times[f_idx] = pf["sfoa_times"]
            v5c_times[f_idx] = pf["v5c_times"]
            print(f"  [SKIP - ARCHIVED] D={dim:<4} | {fname}", flush=True)
            continue

        ckpt_path = CKPT_DIR / f"table8_d{dim}_{fname}_raw.npz"
        if _is_valid_func_ckpt(ckpt_path, fname, dim):
            with np.load(ckpt_path) as d:
                sfoa_fit[f_idx] = d["sfoa_fitness"]
                v5c_fit[f_idx] = d["v5c_fitness"]
                sfoa_curves[f_idx] = d["sfoa_mean_curve"]
                v5c_curves[f_idx] = d["v5c_mean_curve"]
                sfoa_times[f_idx] = d["sfoa_times"]
                v5c_times[f_idx] = d["v5c_times"]
            print(f"  [SKIP - CACHED]   D={dim:<4} | {fname}", flush=True)
            continue

        t0 = time.perf_counter()
        tasks = [(dim, fname, seed) for seed in range(num_runs)]
        sf = np.empty(num_runs, dtype=np.float64)
        vf = np.empty(num_runs, dtype=np.float64)
        sc_sum = np.zeros(Max_it, dtype=np.float64)
        vc_sum = np.zeros(Max_it, dtype=np.float64)
        st = np.empty(num_runs, dtype=np.float64)
        vt = np.empty(num_runs, dtype=np.float64)

        for _, seed, f_b, c_b, t_b, f_q, c_q, t_q in executor.map(run_paired_highd_task, tasks):
            sf[seed] = f_b
            vf[seed] = f_q
            sc_sum += c_b
            vc_sum += c_q
            st[seed] = t_b
            vt[seed] = t_q

        sc_mean = sc_sum / float(num_runs)
        vc_mean = vc_sum / float(num_runs)
        tmp_path = CKPT_DIR / f"table8_d{dim}_{fname}_raw.tmp.npz"
        np.savez(
            tmp_path,
            func_id=np.array(fname),
            dim=np.array(dim, dtype=np.int64),
            sfoa_fitness=sf,
            v5c_fitness=vf,
            sfoa_mean_curve=sc_mean,
            v5c_mean_curve=vc_mean,
            sfoa_times=st,
            v5c_times=vt,
        )
        os.replace(tmp_path, ckpt_path)

        sfoa_fit[f_idx] = sf
        v5c_fit[f_idx] = vf
        sfoa_curves[f_idx] = sc_mean
        v5c_curves[f_idx] = vc_mean
        sfoa_times[f_idx] = st
        v5c_times[f_idx] = vt

        wall_s = time.perf_counter() - t0
        print(
            f"  [DONE]            D={dim:<4} | {fname:<4} | Wall={wall_s:6.1f}s | "
            f"SFOA={np.mean(st):5.2f}s | V5c={np.mean(vt):5.2f}s",
            flush=True,
        )

    _save_dim_outputs(dim, sfoa_fit, v5c_fit, sfoa_curves, v5c_curves, sfoa_times, v5c_times)


def _fmt(val):
    if math.isinf(val):
        return "inf"
    if abs(val) < 1e-30:
        return "0.00e+00"
    if abs(val) >= 1e4 or (abs(val) > 0 and abs(val) < 1e-2):
        return f"{val:.2e}"
    return f"{val:.3f}"


def merge_and_analyze_all_5_dims():
    """Merge D=30, 100, 500, 1000, 5000 and print Tables 8A and 8B."""
    all_dims = [30, 100, 500, 1000, 5000]
    dim_data = {}

    # Load D=30 (first 18 functions F1-F18)
    d30_arch = np.load(ARCH_D30_NPZ)
    d30_funcs = [str(f) for f in d30_arch["funcs"]]
    idx_18 = [d30_funcs.index(f) for f in FUNCS_18]
    dim_data[30] = {
        "sfoa_fitness": d30_arch["base_fitness"][idx_18],
        "v5c_fitness": d30_arch["v5c_fitness"][idx_18],
        "sfoa_times": d30_arch["base_times"][idx_18],
        "v5c_times": d30_arch["v5c_times"][idx_18],
    }

    for dim in (100, 500, 1000, 5000):
        npz_p = RESULTS_TABLE8_DIR / f"pub_table8_d{dim}_v5c_raw.npz"
        with np.load(npz_p) as d:
            dim_data[dim] = {
                "sfoa_fitness": d["sfoa_fitness"].copy(),
                "v5c_fitness": d["v5c_fitness"].copy(),
                "sfoa_times": d["sfoa_times"].copy(),
                "v5c_times": d["v5c_times"].copy(),
            }

    master_csv = RESULTS_TABLE8_DIR / "pub_table8_scalability_master.csv"
    table8a_rows = []
    per_dim_stats = {d: {} for d in all_dims}

    with open(master_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Dim",
            "Func",
            "SFOA_Mean",
            "SFOA_Std",
            "SFOA_Best",
            "SFOA_Time_s",
            "V5c_Mean",
            "V5c_Std",
            "V5c_Best",
            "V5c_Time_s",
            "Wilcoxon_p",
            "WTL",
            "Sig",
        ])
        for dim in all_dims:
            dd = dim_data[dim]
            w = t = l = plus = eq = minus = 0
            for idx, fname in enumerate(FUNCS_18):
                st = _compute_stats(dd["sfoa_fitness"][idx], dd["v5c_fitness"][idx])
                st_t = float(np.mean(dd["sfoa_times"][idx]))
                vt_t = float(np.mean(dd["v5c_times"][idx]))
                per_dim_stats[dim][fname] = st
                if st["wtl"] == "Win":
                    w += 1
                elif st["wtl"] == "Loss":
                    l += 1
                else:
                    t += 1
                if st["sig"] == "+":
                    plus += 1
                elif st["sig"] == "-":
                    minus += 1
                else:
                    eq += 1
                writer.writerow([
                    dim,
                    fname,
                    f"{st['s_mean']:.10e}",
                    f"{st['s_std']:.10e}",
                    f"{st['s_best']:.10e}",
                    f"{st_t:.6f}",
                    f"{st['v_mean']:.10e}",
                    f"{st['v_std']:.10e}",
                    f"{st['v_best']:.10e}",
                    f"{vt_t:.6f}",
                    f"{st['p_val']:.6e}",
                    st["wtl"],
                    st["sig"],
                ])
            s_avg_t = float(np.mean(dd["sfoa_times"]))
            v_avg_t = float(np.mean(dd["v5c_times"]))
            ovh = ((v_avg_t - s_avg_t) / s_avg_t) * 100.0
            table8a_rows.append((dim, f"{w}/{t}/{l}", f"{plus}/{eq}/{minus}", s_avg_t, v_avg_t, ovh))

    # Print Table 8A
    print("\n" + "=" * 98)
    print("TABLE 8A: SCALABILITY & COMPUTATIONAL OVERHEAD SUMMARY (F1-F18, 30 RUNS)")
    print("=" * 98)
    hdr_a = (
        f"{'Dim':>6} | {'W / T / L (Mean)':>17} | {'Wilcoxon (+/=/-)':>18} | "
        f"{'SFOA Avg_t(s)':>13} | {'QSFOA_V5c Avg_t(s)':>18} | {'Overhead %':>11}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))
    for dim, wtl_s, sig_s, s_t, v_t, ovh in table8a_rows:
        print(
            f"{dim:6d} | {wtl_s:>17} | {sig_s:>18} | "
            f"{s_t:13.3f} | {v_t:18.3f} | {ovh:+10.2f}%"
        )

    # Print Table 8B
    print("\n" + "=" * 98)
    print("TABLE 8B: PER-FUNCTION HIGH-D COMPARISON (F1-F18 AT D = 500, 1000, 5000)")
    print("=" * 98)
    hdr_b = (
        f"{'Func':<5} | {'D=500 (SFOA vs V5c, Sig)':^28} | "
        f"{'D=1000 (SFOA vs V5c, Sig)':^28} | {'D=5000 (SFOA vs V5c, Sig)':^28}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    for fname in FUNCS_18:
        cells = []
        for dim in (500, 1000, 5000):
            st = per_dim_stats[dim][fname]
            cells.append(f"{_fmt(st['s_mean']):>9} vs {_fmt(st['v_mean']):>9} ({st['sig']})")
        print(f"{fname:<5} | {cells[0]:<28} | {cells[1]:<28} | {cells[2]:<28}")

    print("=" * 98)
    print(f"Saved Master CSV: {master_csv}")


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    t_overall = time.perf_counter()

    run_preflight(max_workers)

    # Prepare D=100 preset cache from archived pub_final_30runs_d100_v5c_raw.npz (9 functions)
    d100_arch = np.load(ARCH_D100_NPZ)
    d100_arch_funcs = [str(f) for f in d100_arch["funcs"]]
    d100_preset = {}
    for idx, fname in enumerate(d100_arch_funcs):
        if fname in FUNCS_18:
            d100_preset[fname] = {
                "sfoa_fitness": d100_arch["base_fitness"][idx].copy(),
                "v5c_fitness": d100_arch["v5c_fitness"][idx].copy(),
                "sfoa_mean_curve": d100_arch["base_mean_curves"][idx].copy(),
                "v5c_mean_curve": d100_arch["v5c_mean_curves"][idx].copy(),
                "sfoa_times": d100_arch["base_times"][idx].copy(),
                "v5c_times": d100_arch["v5c_times"][idx].copy(),
            }

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Fill the 9 missing D=100 functions so Table 8 D=100 covers full F1-F18
        execute_dimension(100, executor, preset_cache=d100_preset)
        # Ascending high-D dimensions: 500, 1000, 5000
        for dim in (500, 1000, 5000):
            execute_dimension(dim, executor)

    merge_and_analyze_all_5_dims()
    tot_min = (time.perf_counter() - t_overall) / 60.0
    print(f"Total Phase 5 Wall-Clock Time: {tot_min:.2f} min")


if __name__ == "__main__":
    main()
