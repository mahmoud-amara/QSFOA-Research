"""Phase 4B Publication Runner: Execute 7 SOTA Competitors Across All 5 Benchmark Suites (30 Runs, 100k FEs)."""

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

from competitors import ARDO_2026, HHO, LSHADE, MPA, PAC_2026, POA, WOA
from qsfoa.benchmarks.cec2017 import CEC2017_FUNCS, get_cec2017_function
from qsfoa.benchmarks.cec2022 import CEC2022_ALL_FUNCS, get_cec2022_function
from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.paths import CHECKPOINTS_COMPETITORS_DIR
from qsfoa.rng import MatlabRNG

MAX_FES = 100_000
CURVE_POINTS = 2000
NUM_RUNS = 30

# Fastest competitors first so checkpoints accumulate rapidly
COMPETITORS = [
    ("MPA", MPA),
    ("POA", POA),
    ("PAC", PAC_2026),
    ("ARDO", ARDO_2026),
    ("L-SHADE", LSHADE),
    ("WOA", WOA),
    ("HHO", HHO),
]
ALGO_MAP = dict(COMPETITORS)

CLASSIC_FUNCS = [f"F{i}" for i in range(1, 25)]
CLASSIC_HEAVY_PREFIX = ["F19", "F17", "F18", "F4", "F12", "F24", "F23", "F22", "F16", "F11"]
CLASSIC_ORDER = CLASSIC_HEAVY_PREFIX + [f for f in CLASSIC_FUNCS if f not in CLASSIC_HEAVY_PREFIX]

CEC17_HEAVY_PREFIX = [30, 19, 27, 26, 24, 28, 23, 29, 22, 25, 21, 6, 20, 17]
CEC17_ORDER = CEC17_HEAVY_PREFIX + [f for f in CEC2017_FUNCS if f not in CEC17_HEAVY_PREFIX]

CEC22_ORDER = list(reversed(CEC2022_ALL_FUNCS))  # F12..F6 composition/hybrid first

SUITE_SPECS = [
    {
        "name": "classical_d30",
        "kind": "Classic",
        "func_ids": CLASSIC_FUNCS,
        "func_labels": CLASSIC_FUNCS,
        "submit_order": CLASSIC_ORDER,
        "dim_override": None,
    },
    {
        "name": "cec2017_d10",
        "kind": "CEC2017",
        "func_ids": CEC2017_FUNCS,
        "func_labels": [f"F{n}" for n in CEC2017_FUNCS],
        "submit_order": CEC17_ORDER,
        "dim_override": 10,
    },
    {
        "name": "cec2022_d10",
        "kind": "CEC2022",
        "func_ids": CEC2022_ALL_FUNCS,
        "func_labels": [f"F{n}" for n in CEC2022_ALL_FUNCS],
        "submit_order": CEC22_ORDER,
        "dim_override": 10,
    },
    {
        "name": "cec2017_d30",
        "kind": "CEC2017",
        "func_ids": CEC2017_FUNCS,
        "func_labels": [f"F{n}" for n in CEC2017_FUNCS],
        "submit_order": CEC17_ORDER,
        "dim_override": 30,
    },
    {
        "name": "cec2022_d20",
        "kind": "CEC2022",
        "func_ids": CEC2022_ALL_FUNCS,
        "func_labels": [f"F{n}" for n in CEC2022_ALL_FUNCS],
        "submit_order": CEC22_ORDER,
        "dim_override": 20,
    },
]

RESULTS_DIR = CHECKPOINTS_COMPETITORS_DIR


def run_single_eval(task):
    """Execute one (suite_kind, algo_name, func_idx, func_id, dim_override, seed) run."""
    suite_kind, algo_name, func_idx, func_id, dim_override, seed = task
    algo_fn = ALGO_MAP[algo_name]

    if suite_kind == "Classic":
        lb, ub, dim, fobj = Get_Functions_details(func_id, MatlabRNG(seed))
    elif suite_kind == "CEC2017":
        lb, ub, dim, fobj, _ = get_cec2017_function(func_id, dim_override)
    elif suite_kind == "CEC2022":
        lb, ub, dim, fobj, _ = get_cec2022_function(func_id, dim_override)
    else:
        raise ValueError(f"Unknown suite_kind: {suite_kind}")

    t0 = time.perf_counter()
    best_val, _, curve, actual_fes = algo_fn(MAX_FES, lb, ub, dim, fobj, seed)
    elapsed = time.perf_counter() - t0

    assert actual_fes == MAX_FES, f"{algo_name} {suite_kind} {func_id} s={seed}: fes={actual_fes}"
    assert curve.shape == (CURVE_POINTS,), f"Bad curve shape {curve.shape}"
    return func_idx, seed, float(best_val), curve, float(elapsed)


def _is_valid_checkpoint(ckpt_path, expected_labels):
    """Return True if ckpt_path exists and passes shape and finiteness checks."""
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
            fit = d["fitness"]
            cur = d["mean_curves"]
            tim = d["times"]
            if fit.shape != (n_funcs, NUM_RUNS) or cur.shape != (n_funcs, CURVE_POINTS) or tim.shape != (n_funcs, NUM_RUNS):
                return False
            if not (np.all(np.isfinite(fit)) and np.all(np.isfinite(cur)) and np.all(np.isfinite(tim))):
                return False
        return True
    except Exception:
        return False


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    total_blocks = len(SUITE_SPECS) * len(COMPETITORS)
    overall_start = time.perf_counter()

    print(
        f"Phase 4B SOTA Competitor Benchmark: {len(SUITE_SPECS)} suites x {len(COMPETITORS)} algos "
        f"({total_blocks} blocks, 106 func-dim pairs x {NUM_RUNS} runs = 22,260 evaluations)"
    )
    print(f"Budget: MaxFEs={MAX_FES}, CurvePoints={CURVE_POINTS} | Workers={max_workers}")
    print("-" * 96, flush=True)

    block_num = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for suite in SUITE_SPECS:
            sname = suite["name"]
            skind = suite["kind"]
            func_ids = suite["func_ids"]
            func_labels = suite["func_labels"]
            dim_override = suite["dim_override"]
            n_funcs = len(func_ids)
            id_to_idx = {fid: idx for idx, fid in enumerate(func_ids)}

            for algo_name, _ in COMPETITORS:
                block_num += 1
                ckpt_path = RESULTS_DIR / f"{sname}_{algo_name}_raw.npz"
                if _is_valid_checkpoint(ckpt_path, func_labels):
                    print(
                        f"[{block_num:2d}/{total_blocks}] [SKIP - CACHED] {sname:<14} | {algo_name:<8}",
                        flush=True,
                    )
                    continue

                tasks = []
                for fid in suite["submit_order"]:
                    f_idx = id_to_idx[fid]
                    for seed in range(NUM_RUNS):
                        tasks.append((skind, algo_name, f_idx, fid, dim_override, seed))

                fitness = np.empty((n_funcs, NUM_RUNS), dtype=np.float64)
                curve_sums = np.zeros((n_funcs, CURVE_POINTS), dtype=np.float64)
                times = np.empty((n_funcs, NUM_RUNS), dtype=np.float64)

                t_block = time.perf_counter()
                for f_idx, seed, best_val, curve, elapsed in executor.map(run_single_eval, tasks):
                    fitness[f_idx, seed] = best_val
                    curve_sums[f_idx, :] += curve
                    times[f_idx, seed] = elapsed

                mean_curves = curve_sums / float(NUM_RUNS)
                tmp_path = RESULTS_DIR / f"{sname}_{algo_name}_raw.tmp.npz"
                np.savez(
                    tmp_path,
                    func_labels=np.array(func_labels),
                    algo_name=np.array(algo_name),
                    suite_name=np.array(sname),
                    fitness=fitness,
                    mean_curves=mean_curves,
                    times=times,
                )
                os.replace(tmp_path, ckpt_path)

                block_wall = time.perf_counter() - t_block
                mean_t = float(np.mean(times))
                total_elapsed = time.perf_counter() - overall_start
                print(
                    f"[{block_num:2d}/{total_blocks}] DONE {sname:<14} | {algo_name:<8} | "
                    f"Block={block_wall:6.1f}s | Mean_t/run={mean_t:5.2f}s | Total={total_elapsed/60.0:6.2f}m",
                    flush=True,
                )

    print("-" * 96)
    print("All 7 competitor checkpoints verified!", flush=True)
    qpso_ready = all((RESULTS_DIR / f"{s['name']}_QPSO_raw.npz").is_file() for s in SUITE_SPECS)
    if qpso_ready:
        print("Running 10-algorithm statistical analysis...", flush=True)
        from analysis import analyze_10algos

        analyze_10algos.main()
    else:
        print("Run experiments/run_pub_qpso.py next to generate QPSO checkpoints and 10-algorithm tables.", flush=True)


if __name__ == "__main__":
    main()
