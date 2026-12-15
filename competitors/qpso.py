"""Quantum-behaved Particle Swarm Optimization (QPSO) - Sun et al. (2004 / 2012)."""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds


def QPSO(max_fes, lb, ub, dim, fobj, seed=0):
    """Run QPSO under a strict max_fes budget.

    Sun, J., Feng, B., & Xu, W. (2004). Particle swarm optimization with particles
    having quantum behavior. IEEE CEC 2004, 325-331.
    Sun, J., Wu, X., Palade, V., Fang, W., Lai, C.-H., & Xu, W. (2012).
    Convergence analysis and improvements of quantum-behaved particle swarm
    optimization. Information Sciences, 193, 81-103.
    """
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    N = 50
    X = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    pbest = X.copy()
    pbest_fit = np.full(N, math.inf, dtype=np.float64)
    gbest = X[0].copy()
    gbest_fit = math.inf

    try:
        for i in range(N):
            fval = budget(X[i])
            pbest_fit[i] = fval
            if fval < gbest_fit:
                gbest_fit = fval
                gbest = pbest[i].copy()

        while budget.fes < max_fes:
            alpha = 1.0 - 0.5 * budget.progress
            mbest = np.mean(pbest, axis=0)
            phi = rng.random((N, dim))
            p = phi * pbest + (1.0 - phi) * gbest
            u = np.clip(rng.random((N, dim)), 1e-12, 1.0)
            sign = np.where(rng.random((N, dim)) < 0.5, 1.0, -1.0)
            X = p + sign * alpha * np.abs(mbest - X) * np.log(1.0 / u)
            np.clip(X, lb_arr, ub_arr, out=X)

            for i in range(N):
                fval = budget(X[i])
                if fval < pbest_fit[i]:
                    pbest_fit[i] = fval
                    pbest[i] = X[i].copy()
                    if fval < gbest_fit:
                        gbest_fit = fval
                        gbest = pbest[i].copy()
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), int(budget.fes)
