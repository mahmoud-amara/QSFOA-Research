"""Phase 4C Runner: Verify QPSO, Execute QPSO Across 5 Suites (30 Runs), and Run 10-Algo Analysis."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import concurrent.futures
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from competitors.budget import normalize_bounds
from competitors.qpso import QPSO
from experiments.run_pub_competitors import CURVE_POINTS, MAX_FES, NUM_RUNS, SUITE_SPECS
from qsfoa.benchmarks.cec2017 import get_cec2017_function
from qsfoa.benchmarks.cec2022 import get_cec2022_function
from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.paths import CHECKPOINTS_COMPETITORS_DIR
from qsfoa.rng import MatlabRNG

RESULTS_DIR = CHECKPOINTS_COMPETITORS_DIR


def _fmt(val):
    if abs(val) < 1e-30:
        return "0.0000e+00"
    if abs(val) >= 1e4 or (abs(val) > 0 and abs(val) < 1e-3):
        return f"{val:.4e}"
    return f"{val:.4f}"


def verify_qpso():
    """Verify QPSO (seed=0, D=30, MaxFEs=100,000) on 4 diagnostic benchmarks."""
    dim = 30
    seed = 0
    diags = [
        ("Classic_F1", *Get_Functions_details("F1")),
        ("Classic_F10", *Get_Functions_details("F10")),
        ("CEC17_F1", *get_cec2017_function(1, dim)[:4]),
        ("CEC17_F15", *get_cec2017_function(15, dim)[:4]),
    ]
    vals = []
    times = []
    for dname, lb, ub, nD, fobj in diags:
        lb_arr, ub_arr = normalize_bounds(lb, ub, nD)
        t0 = time.perf_counter()
        best_val, best_x, curve, actual_fes = QPSO(MAX_FES, lb, ub, nD, fobj, seed)
        elapsed = time.perf_counter() - t0

        assert actual_fes == MAX_FES, f"QPSO on {dname}: fes={actual_fes} != {MAX_FES}"
        assert curve.shape == (CURVE_POINTS,), f"QPSO on {dname}: shape={curve.shape}"
        assert np.all(np.isfinite(curve)) and np.isfinite(best_val), f"QPSO on {dname}: non-finite"
        assert np.all(np.diff(curve) <= 1e-12), f"QPSO on {dname}: non-monotonic curve"
        assert abs(float(curve[-1]) - float(best_val)) <= 1e-12, f"QPSO on {dname}: curve[-1] != best_val"
        assert np.all(best_x >= lb_arr - 1e-12) and np.all(best_x <= ub_arr + 1e-12), f"QPSO on {dname}: OOB"
        re_eval = float(fobj(best_x.copy()))
        assert abs(re_eval - float(best_val)) <= 1e-9, f"QPSO on {dname}: re_eval mismatch"

        vals.append(float(best_val))
        times.append(elapsed)

    avg_t = float(np.mean(times))
    print("QPSO Verification Passed: 4/4 runs (actual_fes == 100000, len(curve) == 2000, monotonic, in-bounds, exact re-eval)")
    hdr = f"{'Algorithm':<12} | {'Classic_F1':>11} | {'Classic_F10':>11} | {'CEC17_F1':>11} | {'CEC17_F15':>11} | {'Avg_t(s)':>8}"
    print(hdr)
    print("-" * len(hdr))
    print(
        f"{'QPSO (2004)':<12} | {_fmt(vals[0]):>11} | {_fmt(vals[1]):>11} | "
        f"{_fmt(vals[2]):>11} | {_fmt(vals[3]):>11} | {avg_t:8.3f}"
    )
    print("-" * len(hdr), flush=True)


def run_qpso_eval(task):
    """Execute one QPSO run for (suite_kind, func_idx, func_id, dim_override, seed)."""
    suite_kind, func_idx, func_id, dim_override, seed = task
    if suite_kind == "Classic":
        lb, ub, dim, fobj = Get_Functions_details(func_id, MatlabRNG(seed))
    elif suite_kind == "CEC2017":
        lb, ub, dim, fobj, _ = get_cec2017_function(func_id, dim_override)
    elif suite_kind == "CEC2022":
        lb, ub, dim, fobj, _ = get_cec2022_function(func_id, dim_override)
    else:
        raise ValueError(f"Unknown suite_kind: {suite_kind}")

    t0 = time.perf_counter()
    best_val, _, curve, actual_fes = QPSO(MAX_FES, lb, ub, dim, fobj, seed)
    elapsed = time.perf_counter() - t0

    assert actual_fes == MAX_FES, f"QPSO {suite_kind} {func_id} s={seed}: fes={actual_fes}"
    assert curve.shape == (CURVE_POINTS,), f"Bad curve shape {curve.shape}"
    return func_idx, seed, float(best_val), curve, float(elapsed)


def _is_valid_qpso_ckpt(ckpt_path, expected_labels):
    if not ckpt_path.is_file():
        return False
    n_funcs = len(expected_labels)
    try:
        with np.load(ckpt_path) as d:
            required = {"func_labels", "algo_name", "suite_name", "fitness", "mean_curves", "times"}
            if not required.issubset(set(d.files)):
                return False
            if [str(x) for x in d["func_labels"]] != list(expected_labels):
                return False
            fit, cur, tim = d["fitness"], d["mean_curves"], d["times"]
            if fit.shape != (n_funcs, NUM_RUNS) or cur.shape != (n_funcs, CURVE_POINTS) or tim.shape != (n_funcs, NUM_RUNS):
                return False
            if not (np.all(np.isfinite(fit)) and np.all(np.isfinite(cur)) and np.all(np.isfinite(tim))):
                return False
        return True
    except Exception:
        return False


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    verify_qpso()

    max_workers = max(1, (os.cpu_count() or 2) - 1)
    overall_start = time.perf_counter()
    print(f"Running QPSO across 5 benchmark suites (106 pairs x {NUM_RUNS} runs = 3,180 runs | Workers={max_workers})", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for s_idx, suite in enumerate(SUITE_SPECS, start=1):
            sname = suite["name"]
            skind = suite["kind"]
            func_ids = suite["func_ids"]
            func_labels = suite["func_labels"]
            dim_override = suite["dim_override"]
            n_funcs = len(func_ids)
            id_to_idx = {fid: idx for idx, fid in enumerate(func_ids)}

            ckpt_path = RESULTS_DIR / f"{sname}_QPSO_raw.npz"
            if _is_valid_qpso_ckpt(ckpt_path, func_labels):
                print(f"[{s_idx}/{len(SUITE_SPECS)}] [SKIP - CACHED] {sname:<14} | QPSO", flush=True)
                continue

            tasks = []
            for fid in suite["submit_order"]:
                f_idx = id_to_idx[fid]
                for seed in range(NUM_RUNS):
                    tasks.append((skind, f_idx, fid, dim_override, seed))

            fitness = np.empty((n_funcs, NUM_RUNS), dtype=np.float64)
            curve_sums = np.zeros((n_funcs, CURVE_POINTS), dtype=np.float64)
            times = np.empty((n_funcs, NUM_RUNS), dtype=np.float64)

            t_block = time.perf_counter()
            for f_idx, seed, best_val, curve, elapsed in executor.map(run_qpso_eval, tasks):
                fitness[f_idx, seed] = best_val
                curve_sums[f_idx, :] += curve
                times[f_idx, seed] = elapsed

            mean_curves = curve_sums / float(NUM_RUNS)
            tmp_path = RESULTS_DIR / f"{sname}_QPSO_raw.tmp.npz"
            np.savez(
                tmp_path,
                func_labels=np.array(func_labels),
                algo_name=np.array("QPSO"),
                suite_name=np.array(sname),
                fitness=fitness,
                mean_curves=mean_curves,
                times=times,
            )
            os.replace(tmp_path, ckpt_path)

            block_wall = time.perf_counter() - t_block
            mean_t = float(np.mean(times))
            tot_m = (time.perf_counter() - overall_start) / 60.0
            print(
                f"[{s_idx}/{len(SUITE_SPECS)}] DONE {sname:<14} | QPSO | "
                f"Block={block_wall:6.1f}s | Mean_t/run={mean_t:5.2f}s | Total={tot_m:5.2f}m",
                flush=True,
            )

    print("QPSO 5-suite execution complete! Running 10-algorithm statistical analysis...", flush=True)
    from analysis import analyze_10algos

    analyze_10algos.main()


if __name__ == "__main__":
    main()
