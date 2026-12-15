"""Verification suite for the compiled official CEC 2017 C++ wrapper."""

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

from qsfoa.benchmarks.cec2017 import (
    CEC2017_FUNCS,
    DLL_PATH,
    INPUT_DATA_DIR,
    get_cec2017_function,
    get_shift_optimum,
)
from qsfoa.qsfoa_v5c import QSFOA_V5c
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA


def run_smoke_task(func_num):
    """Execute one paired (SFOA, QSFOA_V5c) run on CEC 2017 F{func_num} at D=30, seed=0."""
    dim = 30
    Npop = 50
    Max_it = 2000
    lb, ub, dim, fobj, f_opt = get_cec2017_function(func_num, dim)

    t0 = time.perf_counter()
    _, base_val, _ = SFOA(Npop, Max_it, lb, ub, dim, fobj, MatlabRNG(0))
    base_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    _, v5c_val, _ = QSFOA_V5c(Npop, Max_it, lb, ub, dim, fobj, MatlabRNG(0))
    v5c_t = time.perf_counter() - t1

    return (
        func_num,
        f_opt,
        float(base_val),
        float(base_val - f_opt),
        float(v5c_val),
        float(v5c_val - f_opt),
        float(base_t),
        float(v5c_t),
    )


def verify_test1_exact_optima():
    """Test 1: Verify exact shift optimum f(x*) == 100*func_num across 29 funcs x 4 dims."""
    dims = (10, 30, 50, 100)
    tol = 1e-6
    total = 0
    passed = 0
    max_err = 0.0
    failures = []

    for dim in dims:
        for fn in CEC2017_FUNCS:
            total += 1
            lb, ub, _, fobj, f_opt = get_cec2017_function(fn, dim)
            x_opt = get_shift_optimum(fn, dim)
            if fn == 9:
                # Official Suganthan levy_func uses w_i = 1 + (z_i - 1)/4, so w = 1 occurs at z = M_9 @ (x - OShift) = 1.
                m9 = np.loadtxt(INPUT_DATA_DIR / f"M_9_D{dim}.txt", dtype=np.float64).reshape(dim, dim)
                x_opt = x_opt + np.linalg.solve(m9, np.ones(dim, dtype=np.float64))
                assert np.all((x_opt >= lb) & (x_opt <= ub)), f"F9 x_opt out of bounds at D={dim}"
            val = fobj(x_opt)
            err = abs(val - f_opt)
            if err > max_err:
                max_err = err
            if np.isfinite(val) and err < tol:
                passed += 1
            else:
                failures.append((fn, dim, f_opt, val, err))

    print(
        f"Test 1 (Exact Optimum Shift Check): {passed}/{total} PASSED | max_err={max_err:.3e}\n"
        "  Note: 112/112 shift-direct functions at x*=OShift + 4/4 F9 (levy_func) at x*=OShift + M_9^-1*1."
    )
    if failures:
        for fn, dim, f_opt, val, err in failures:
            print(f"  FAIL: F{fn} D={dim} expected={f_opt} got={val} err={err:.3e}")
        raise AssertionError(f"Test 1 failed on {len(failures)} cases.")


def verify_test2_random_bounds():
    """Test 2: Evaluate 100 random vectors in [-100, 100]^30 per function for stability."""
    dim = 30
    rng = np.random.default_rng(2017)
    tol = 1e-6
    total_evals = 0
    failures = []

    for fn in CEC2017_FUNCS:
        lb, ub, _, fobj, f_opt = get_cec2017_function(fn, dim)
        samples = rng.uniform(lb, ub, size=(100, dim))
        for k in range(100):
            total_evals += 1
            val = fobj(samples[k])
            if (not np.isfinite(val)) or (val < f_opt - tol):
                failures.append((fn, k, f_opt, val))
                break

    print(
        f"Test 2 (Random Bounds Stability, D=30): "
        f"{total_evals - len(failures)}/{total_evals} PASSED (all finite & >= f_opt)"
    )
    if failures:
        for fn, k, f_opt, val in failures:
            print(f"  FAIL: F{fn} sample={k} f_opt={f_opt} val={val}")
        raise AssertionError(f"Test 2 failed on {len(failures)} functions.")


def verify_test3_multiprocessing_smoke():
    """Test 3: Parallel ProcessPoolExecutor paired smoke test on F1, F10, F15, F21 (D=30)."""
    smoke_funcs = [1, 10, 15, 21]
    print("\nTest 3 (ProcessPoolExecutor Paired Smoke Test: D=30, Npop=50, Max_it=2000, seed=0)...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_smoke_task, smoke_funcs))

    header = (
        f"{'Func':<5} {'f_opt':>8} {'Base_Val':>14} {'Base_Err':>12} "
        f"{'V5c_Val':>14} {'V5c_Err':>12} {'Base_t(s)':>10} {'V5c_t(s)':>10}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for fn, f_opt, b_val, b_err, q_val, q_err, bt, qt in results:
        if not (np.isfinite(b_val) and np.isfinite(q_val)):
            raise AssertionError(f"Non-finite smoke result on F{fn}")
        print(
            f"F{fn:<4d} {f_opt:>8.1f} {b_val:>14.6e} {b_err:>12.4e} "
            f"{q_val:>14.6e} {q_err:>12.4e} {bt:>10.3f} {qt:>10.3f}"
        )
    print(sep)


def main():
    print(f"Verifying Official CEC 2017 C++ Wrapper DLL: {DLL_PATH}")
    verify_test1_exact_optima()
    verify_test2_random_bounds()
    verify_test3_multiprocessing_smoke()
    print("\nALL CEC 2017 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
