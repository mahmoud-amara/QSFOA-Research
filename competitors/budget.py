"""Unified fair-budget objective wrapper and shared helpers for competitor optimizers."""

import math

import numpy as np


class BudgetExhausted(Exception):
    """Raised when an optimizer attempts to exceed max_fes evaluations."""


def normalize_bounds(lb, ub, dim):
    """Return 1D contiguous float64 arrays (lb_arr, ub_arr) of length dim."""
    lb_arr = np.atleast_1d(np.asarray(lb, dtype=np.float64)).ravel()
    ub_arr = np.atleast_1d(np.asarray(ub, dtype=np.float64)).ravel()
    if lb_arr.size == 1:
        lb_arr = np.full(dim, float(lb_arr[0]), dtype=np.float64)
    if ub_arr.size == 1:
        ub_arr = np.full(dim, float(ub_arr[0]), dtype=np.float64)
    if lb_arr.size != dim or ub_arr.size != dim:
        raise ValueError(
            f"Bounds length mismatch: expected {dim}, got lb={lb_arr.size}, ub={ub_arr.size}"
        )
    return np.ascontiguousarray(lb_arr), np.ascontiguousarray(ub_arr)


def mantegna_levy(rng, shape, beta=1.5):
    """Generate Mantegna algorithm Levy-flight steps with exponent beta."""
    num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=shape)
    v = rng.normal(0.0, 1.0, size=shape)
    return u / (np.abs(v) ** (1.0 / beta))


class BudgetedObjective:
    """Strict MaxFEs wrapper recording exact 2000-point convergence curves."""

    def __init__(self, fobj, max_fes=100_000, curve_points=2000):
        self.fobj = fobj
        self.max_fes = int(max_fes)
        self.curve_points = int(curve_points)
        self.fes = 0
        self.best_val = math.inf
        self.best_x = None
        self._checkpoints = np.round(
            np.linspace(self.max_fes / self.curve_points, self.max_fes, self.curve_points)
        ).astype(np.int64)
        self._curve = np.full(self.curve_points, np.nan, dtype=np.float64)
        self._next_cp = 0

    @property
    def progress(self):
        """Return normalized evaluation progress in [0.0, 1.0]."""
        return min(1.0, self.fes / float(self.max_fes))

    def __call__(self, x):
        """Evaluate candidate x under strict max_fes budget cap."""
        if self.fes >= self.max_fes:
            raise BudgetExhausted()
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        val = float(self.fobj(x_arr.copy()))
        self.fes += 1
        if math.isfinite(val) and val < self.best_val:
            self.best_val = val
            self.best_x = x_arr.copy()
        while self._next_cp < self.curve_points and self.fes >= self._checkpoints[self._next_cp]:
            self._curve[self._next_cp] = self.best_val
            self._next_cp += 1
        return val

    def get_curve(self):
        """Return completed 2000-point convergence curve (forward-filled if needed)."""
        curve = self._curve.copy()
        if np.any(np.isnan(curve)):
            fill_val = self.best_val
            for idx in range(self.curve_points):
                if np.isnan(curve[idx]):
                    curve[idx] = fill_val if idx == 0 else curve[idx - 1]
        return curve
