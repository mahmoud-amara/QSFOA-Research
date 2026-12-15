"""Verification suite for the compiled official CEC 2022 C++ wrapper."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from qsfoa.benchmarks.cec2022 import (
    CEC2022_ALL_FUNCS,
    DLL_PATH,
    get_cec2022_function,
    get_shift_optimum,
)


def verify_test1_exact_optima():
    """Test 1: Verify exact shift optimum f(x*) == f_opt across 12 funcs x 2 dims (D=10, 20)."""
    dims = (10, 20)
    tol = 1e-6
    total = 0
    passed = 0
    max_err = 0.0
    failures = []

    for dim in dims:
        for fn in CEC2022_ALL_FUNCS:
            total += 1
            _, _, _, fobj, f_opt = get_cec2022_function(fn, dim)
            x_opt = get_shift_optimum(fn, dim)
            val = fobj(x_opt)
            err = abs(val - f_opt)
            if err > max_err:
                max_err = err
            if np.isfinite(val) and err < tol:
                passed += 1
            else:
                failures.append((fn, dim, f_opt, val, err))

    print(
        f"Test 1 (Exact Optimum Shift Check, D=10 & 20): "
        f"{passed}/{total} PASSED | max_err={max_err:.3e}"
    )
    if failures:
        for fn, dim, f_opt, val, err in failures:
            print(f"  FAIL: F{fn} D={dim} expected={f_opt} got={val} err={err:.3e}")
        raise AssertionError(f"Test 1 failed on {len(failures)} cases.")


def verify_test2_random_bounds():
    """Test 2: Evaluate 100 random vectors in [-100, 100]^D per function at D=10 and D=20."""
    rng = np.random.default_rng(2022)
    tol = 1e-6
    total_evals = 0
    failures = []

    for dim in (10, 20):
        for fn in CEC2022_ALL_FUNCS:
            lb, ub, _, fobj, f_opt = get_cec2022_function(fn, dim)
            samples = rng.uniform(lb, ub, size=(100, dim))
            for k in range(100):
                total_evals += 1
                val = fobj(samples[k])
                if (not np.isfinite(val)) or (val < f_opt - tol):
                    failures.append((fn, dim, k, f_opt, val))
                    break

    print(
        f"Test 2 (Random Bounds Stability, D=10 & 20): "
        f"{total_evals - len(failures)}/{total_evals} PASSED (all finite & >= f_opt)"
    )
    if failures:
        for fn, dim, k, f_opt, val in failures:
            print(f"  FAIL: F{fn} D={dim} sample={k} f_opt={f_opt} val={val}")
        raise AssertionError(f"Test 2 failed on {len(failures)} cases.")


def main():
    print(f"Verifying Official CEC 2022 C++ Wrapper DLL: {DLL_PATH}")
    verify_test1_exact_optima()
    verify_test2_random_bounds()
    print("ALL CEC 2022 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
