"""
Process-safe ctypes wrapper around the official P. N. Suganthan CEC 2017 C++ library.

Note: cec17_test_func uses process-global C buffers (OShift, M, SS), making this wrapper
100% safe for multiprocessing (ProcessPoolExecutor) and unsafe across Python threads.
"""

import ctypes
import os
from pathlib import Path

import numpy as np

CEC2017_FUNCS = [1] + list(range(3, 31))  # 29 official functions (F2 excluded)
VALID_DIMS = (2, 10, 20, 30, 50, 100)
_D2_UNSUPPORTED = set(range(17, 23)) | {29, 30}

BASE_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = BASE_DIR / "cec2017_official"
OFFICIAL_DATA_PARENT_DIR = OFFICIAL_DIR / "CEC17_fast_pow"
INPUT_DATA_DIR = OFFICIAL_DATA_PARENT_DIR / "input_data"
DLL_PATH = OFFICIAL_DIR / ("cec17_official.dll" if os.name == "nt" else "cec17_official.so")

_loaded_dll = None
_last_state = (None, None)


def _get_dll():
    """Lazily load the native CEC 2017 shared library once per worker process."""
    global _loaded_dll
    if _loaded_dll is None:
        if not DLL_PATH.is_file():
            raise FileNotFoundError(f"Compiled CEC 2017 library not found at {DLL_PATH}")
        if not INPUT_DATA_DIR.is_dir():
            raise FileNotFoundError(f"CEC 2017 input_data directory not found at {INPUT_DATA_DIR}")
        dll = ctypes.CDLL(str(DLL_PATH))
        dll.cec17_eval.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dll.cec17_eval.restype = None
        _loaded_dll = dll
    return _loaded_dll


class CEC2017Objective:
    """Picklable objective callable wrapping official C++ cec17_eval for ProcessPoolExecutor."""

    def __init__(self, func_num, dim):
        func_num = int(func_num)
        dim = int(dim)
        if func_num not in CEC2017_FUNCS:
            raise ValueError(
                f"Invalid CEC 2017 function '{func_num}'. Must be in [1, 3..30] (F2 excluded)."
            )
        if dim not in VALID_DIMS:
            raise ValueError(f"Invalid CEC 2017 dimension {dim}. Must be one of {VALID_DIMS}.")
        if dim == 2 and func_num in _D2_UNSUPPORTED:
            raise ValueError(f"CEC 2017 F{func_num} is not defined for dim=2.")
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
                dll.cec17_eval(x_ptr, ctypes.byref(f_out), self.dim, 1, self.func_num)
                _last_state = state
            finally:
                os.chdir(prev_cwd)
        else:
            dll.cec17_eval(x_ptr, ctypes.byref(f_out), self.dim, 1, self.func_num)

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


def get_cec2017_function(func_num, dim):
    """Return (lb, ub, dim, fobj, f_opt) for an official CEC 2017 bound-constrained function."""
    func_num = int(func_num)
    dim = int(dim)
    fobj = CEC2017Objective(func_num, dim)
    return -100.0, 100.0, dim, fobj, 100.0 * func_num
