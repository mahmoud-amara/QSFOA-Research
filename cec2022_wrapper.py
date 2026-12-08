"""
Process-safe ctypes wrapper around the official P. N. Suganthan CEC 2022 C++ library.

Note: cec22_test_func uses process-global C buffers (OShift, M, SS), making this wrapper
100% safe for multiprocessing (ProcessPoolExecutor) and unsafe across Python threads.
"""

import ctypes
import os
from pathlib import Path

import numpy as np

CEC2022_ALL_FUNCS = list(range(1, 13))
CEC2022_PAPER_9_FUNCS = [1, 2, 3, 4, 5, 9, 10, 11, 12]
CEC2022_FOPT = {
    1: 300.0,
    2: 400.0,
    3: 600.0,
    4: 800.0,
    5: 900.0,
    6: 1800.0,
    7: 2000.0,
    8: 2200.0,
    9: 2300.0,
    10: 2400.0,
    11: 2600.0,
    12: 2700.0,
}
VALID_DIMS = (2, 10, 20)
_D2_UNSUPPORTED = {6, 7, 8}

BASE_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = BASE_DIR / "cec2022_official"
OFFICIAL_DATA_PARENT_DIR = OFFICIAL_DIR / "CEC2022" / "C-Code"
INPUT_DATA_DIR = OFFICIAL_DATA_PARENT_DIR / "input_data"
DLL_PATH = OFFICIAL_DIR / ("cec22_official.dll" if os.name == "nt" else "cec22_official.so")

_loaded_dll = None
_last_state = (None, None)


def _get_dll():
    """Lazily load the native CEC 2022 shared library once per worker process."""
    global _loaded_dll
    if _loaded_dll is None:
        if not DLL_PATH.is_file():
            raise FileNotFoundError(f"Compiled CEC 2022 library not found at {DLL_PATH}")
        if not INPUT_DATA_DIR.is_dir():
            raise FileNotFoundError(f"CEC 2022 input_data directory not found at {INPUT_DATA_DIR}")
        dll = ctypes.CDLL(str(DLL_PATH))
        dll.cec22_eval.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dll.cec22_eval.restype = None
        _loaded_dll = dll
    return _loaded_dll


class CEC2022Objective:
    """Picklable objective callable wrapping official C++ cec22_eval for ProcessPoolExecutor."""

    def __init__(self, func_num, dim):
        func_num = int(func_num)
        dim = int(dim)
        if func_num not in CEC2022_ALL_FUNCS:
            raise ValueError(
                f"Invalid CEC 2022 function '{func_num}'. Must be in 1..12."
            )
        if dim not in VALID_DIMS:
            raise ValueError(f"Invalid CEC 2022 dimension {dim}. Must be one of {VALID_DIMS}.")
        if dim == 2 and func_num in _D2_UNSUPPORTED:
            raise ValueError(f"CEC 2022 F{func_num} is not defined for dim=2.")
        self.func_num = func_num
        self.dim = dim

    def __call__(self, x):
        global _last_state
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.size != self.dim:
            raise ValueError(
                f"Expected 1D input vector of length {self.dim}, got shape {x_arr.shape}."
            )

        dll = _get_dll()
        f_out = ctypes.c_double(0.0)
        x_ptr = x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        state = (self.dim, self.func_num)

        if state != _last_state:
            prev_cwd = os.getcwd()
            try:
                os.chdir(OFFICIAL_DATA_PARENT_DIR)
                dll.cec22_eval(x_ptr, ctypes.byref(f_out), self.dim, 1, self.func_num)
                _last_state = state
            finally:
                os.chdir(prev_cwd)
        else:
            dll.cec22_eval(x_ptr, ctypes.byref(f_out), self.dim, 1, self.func_num)

        return float(f_out.value)


def get_shift_optimum(func_num, dim):
    """Read the first `dim` shift coordinates (global optimum x*) from input_data/."""
    shift_path = INPUT_DATA_DIR / f"shift_data_{int(func_num)}.txt"
    vals = []
    with open(shift_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            vals.extend(float(p) for p in parts)
            if len(vals) >= dim:
                break
    if len(vals) < dim:
        raise ValueError(f"Insufficient shift values in {shift_path} for dim={dim}")
    return np.asarray(vals[:dim], dtype=np.float64)


def get_cec2022_function(func_num, dim):
    """Return (lb, ub, dim, fobj, f_opt) for an official CEC 2022 bound-constrained function."""
    func_num = int(func_num)
    dim = int(dim)
    fobj = CEC2022Objective(func_num, dim)
    return -100.0, 100.0, dim, fobj, CEC2022_FOPT[func_num]
