"""Verification & Runtime Benchmark Suite for Phase 4A Competitors."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from competitors import COMPETITOR_SPECS, POA_AVAILABLE, POA_SOURCE_STATUS
from competitors.budget import normalize_bounds
from qsfoa.benchmarks.cec2017 import get_cec2017_function
from qsfoa.benchmarks.classical import Get_Functions_details

MAX_FES = 100_000
SEED = 0
DIM = 30


def _build_diagnostics():
    """Construct the 4 D=30 diagnostic benchmarks."""
    diags = []
    for fname in ("F1", "F10"):
        lb, ub, nD, fobj = Get_Functions_details(fname)
        assert nD == DIM
        diags.append((f"Classic_{fname}", lb, ub, nD, fobj))
    for fnum in (1, 15):
        lb, ub, nD, fobj, _ = get_cec2017_function(fnum, DIM)
        assert nD == DIM
        diags.append((f"CEC17_F{fnum}", lb, ub, nD, fobj))
    return diags


def _fmt(val):
    if val is None:
        return "STUB"
    if abs(val) < 1e-30:
        return "0.0000e+00"
    if abs(val) >= 1e4 or (abs(val) > 0 and abs(val) < 1e-3):
        return f"{val:.4e}"
    return f"{val:.4f}"


def main():
    diags = _build_diagnostics()
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(
        f"Phase 4A Competitor Verification (MaxFEs={MAX_FES}, D={DIM}, Seed={SEED}, "
        f"Est Workers={workers})"
    )
    print("-" * 118)

    rows = []
    passed_checks = 0
    total_checks = 0

    for spec in COMPETITOR_SPECS:
        name = spec["name"]
        status = spec["source_status"]
        if not spec["available"]:
            rows.append((name, status, None, None, None, None, None, None))
            continue

        fn = spec["func"]
        vals = []
        times = []
        for diag_name, lb, ub, dim, fobj in diags:
            total_checks += 1
            lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
            t0 = time.perf_counter()
            best_val, best_x, curve, actual_fes = fn(MAX_FES, lb, ub, dim, fobj, SEED)
            elapsed = time.perf_counter() - t0

            assert actual_fes == MAX_FES, (
                f"{name} on {diag_name}: actual_fes={actual_fes} != {MAX_FES}"
            )
            assert isinstance(curve, np.ndarray) and curve.shape == (2000,), (
                f"{name} on {diag_name}: bad curve shape {getattr(curve, 'shape', None)}"
            )
            assert np.all(np.isfinite(curve)) and np.isfinite(best_val), (
                f"{name} on {diag_name}: non-finite curve/best_val"
            )
            assert np.all(np.diff(curve) <= 1e-12), (
                f"{name} on {diag_name}: curve not monotonically non-increasing"
            )
            assert abs(float(curve[-1]) - float(best_val)) <= 1e-12, (
                f"{name} on {diag_name}: curve[-1]={curve[-1]} != best_val={best_val}"
            )
            assert isinstance(best_x, np.ndarray) and best_x.shape == (dim,), (
                f"{name} on {diag_name}: bad best_x shape"
            )
            assert np.all(best_x >= lb_arr - 1e-12) and np.all(best_x <= ub_arr + 1e-12), (
                f"{name} on {diag_name}: best_x out of bounds"
            )
            re_eval = float(fobj(best_x.copy()))
            assert abs(re_eval - float(best_val)) <= 1e-9, (
                f"{name} on {diag_name}: re-eval {re_eval} != best_val {best_val}"
            )

            passed_checks += 1
            vals.append(float(best_val))
            times.append(elapsed)

        avg_t = float(np.mean(times))
        est_full_min = (avg_t * 106.0 * 30.0) / (workers * 60.0)
        rows.append((name, status, vals[0], vals[1], vals[2], vals[3], avg_t, est_full_min))

    print(
        f"Verification Invariants Passed: {passed_checks}/{total_checks} runs "
        f"(actual_fes == {MAX_FES}, curve len == 2000, monotonic, in-bounds, exact re-eval)"
    )
    print("=" * 118)
    hdr = (
        f"{'Algorithm':<14} | {'Source Status':<20} | {'Classic_F1':>11} | "
        f"{'Classic_F10':>11} | {'CEC17_F1':>11} | {'CEC17_F15':>11} | "
        f"{'Avg_t(s)':>8} | {'Est_Full_Time(min)':>18}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, status, f1, f10, c1, c15, avg_t, est_min in rows:
        t_str = f"{avg_t:8.3f}" if avg_t is not None else "     N/A"
        e_str = f"{est_min:18.2f}" if est_min is not None else "               N/A"
        print(
            f"{name:<14} | {status:<20} | {_fmt(f1):>11} | {_fmt(f10):>11} | "
            f"{_fmt(c1):>11} | {_fmt(c15):>11} | {t_str} | {e_str}"
        )
    print("=" * 118)

    print("\nOfficial 2026 Source Parameters & Status:")
    print(
        "  - ARDO (2026) [competitors/sources/ARDO/ARDO.m + main.m]: "
        "N=50, alpha=0.02*(ub-lb), beta=1.5 Levy, sigma=0.01, tr=0.9, "
        "c_up=0.1, c_down=0.5, initial roles c1=0.3 (Pioneers), c2=0.4 (Coordinators), "
        "0.3 (Executors), midpoint boundary repair, dynamic spectral-radius crowd feedback."
    )
    print(
        "  - PAC (2026) [competitors/sources/PAC/PAC.m + main.m]: "
        "MaxPop=30, N_min=4 (LPSR), MPS=40, Logistic chaos init (mu=4), "
        "Crossover gamma=0.05, Mutation mu=0.02 (sigma=0.1*(ub-lb)), "
        "TTEq vertex/radius cloning + Gaussian (pm=0.3, alpha=48*exp(-20.5*prog)), "
        "quotas PL=0.3, PT=0.4, Pcr=0.1, PE=0.1, Pm=0.1."
    )
    print(
        f"  - POA (2026) [POA_AVAILABLE={POA_AVAILABLE}] "
        "[competitors/sources/POA-1.0.0/Phong Optimization Algorithm (POA)/POA.m + main.m]: "
        "N=100 (Searchagents=100), c_0=2e-9, c_1=2, c_2=2, c_3=2e-9, c_4=2e-3, "
        "beta0=1.0, P_x=1750, alpha=10, E_x=1000, uv=0.2*(ub-lb), lv=-uv."
    )


if __name__ == "__main__":
    main()
