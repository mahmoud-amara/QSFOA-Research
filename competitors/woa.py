"""Whale Optimization Algorithm (WOA) - Mirjalili & Lewis (2016)."""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds


def WOA(max_fes, lb, ub, dim, fobj, seed=0):
    """Run WOA under a strict max_fes budget.

    Mirjalili, S., & Lewis, A. (2016). The Whale Optimization Algorithm.
    Advances in Engineering Software, 95, 51-67.
    """
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    N = 50
    b = 1.0

    X = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    Leader_pos = X[0].copy()
    Leader_score = math.inf
    dim_idx = np.arange(dim)

    try:
        for i in range(N):
            fval = budget(X[i])
            if fval < Leader_score:
                Leader_score = fval
                Leader_pos = X[i].copy()

        while budget.fes < max_fes:
            prog = budget.progress
            a = 2.0 * (1.0 - prog)
            a2 = -1.0 - prog

            for i in range(N):
                r1 = rng.random()
                r2 = rng.random()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                l = (a2 - 1.0) * rng.random() + 1.0
                p = rng.random()

                if p < 0.5:
                    if abs(A) >= 1.0:
                        # Match official WOA.m per-dimension random whale selection
                        rand_idx = rng.integers(0, N, size=dim)
                        X_rand = X[rand_idx, dim_idx]
                        D_X_rand = np.abs(C * X_rand - X[i])
                        X[i] = X_rand - A * D_X_rand
                    else:
                        D_Leader = np.abs(C * Leader_pos - X[i])
                        X[i] = Leader_pos - A * D_Leader
                else:
                    distance2Leader = np.abs(Leader_pos - X[i])
                    X[i] = (
                        distance2Leader * math.exp(b * l) * math.cos(l * 2.0 * math.pi)
                        + Leader_pos
                    )

            np.clip(X, lb_arr, ub_arr, out=X)
            for i in range(N):
                fval = budget(X[i])
                if fval < Leader_score:
                    Leader_score = fval
                    Leader_pos = X[i].copy()
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
