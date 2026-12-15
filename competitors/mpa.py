"""Marine Predators Algorithm (MPA) - Faramarzi et al. (2020)."""

import math

import numpy as np

from competitors.budget import (
    BudgetExhausted,
    BudgetedObjective,
    mantegna_levy,
    normalize_bounds,
)


def MPA(max_fes, lb, ub, dim, fobj, seed=0):
    """Run MPA under a strict max_fes budget.

    Faramarzi, A., Heidarinejad, M., Mirjalili, S., & Gandomi, A. H. (2020).
    Marine Predators Algorithm: A nature-inspired metaheuristic.
    Expert Systems with Applications, 152, 113377.
    """
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    N = 50
    P = 0.5
    FADs = 0.2

    Prey = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    fit = np.full(N, math.inf, dtype=np.float64)
    Top_predator_pos = Prey[0].copy()
    Top_predator_fit = math.inf

    Prey_old = Prey.copy()
    fit_old = fit.copy()

    def _evaluate_and_memory(first_iter=False):
        nonlocal Prey_old, fit_old, Top_predator_pos, Top_predator_fit
        np.clip(Prey, lb_arr, ub_arr, out=Prey)
        for i in range(N):
            fit[i] = budget(Prey[i])
            if fit[i] < Top_predator_fit:
                Top_predator_fit = float(fit[i])
                Top_predator_pos = Prey[i].copy()
        if not first_iter:
            better_old = fit_old < fit
            if np.any(better_old):
                fit[better_old] = fit_old[better_old]
                Prey[better_old] = Prey_old[better_old]
        fit_old = fit.copy()
        Prey_old = Prey.copy()

    try:
        _evaluate_and_memory(first_iter=True)

        half = N // 2
        while budget.fes < max_fes:
            prog = budget.progress
            CF = (1.0 - prog) ** (2.0 * prog)
            RL = 0.05 * mantegna_levy(rng, (N, dim), beta=1.5)
            RB = rng.normal(0.0, 1.0, size=(N, dim))
            Elite = np.broadcast_to(Top_predator_pos, (N, dim))

            if prog < 1.0 / 3.0:
                R = rng.random((N, dim))
                stepsize = RB * (Elite - RB * Prey)
                Prey = Prey + P * R * stepsize
            elif prog < 2.0 / 3.0:
                R_first = rng.random((half, dim))
                stepsize1 = RL[:half] * (Elite[:half] - RL[:half] * Prey[:half])
                Prey[:half] = Prey[:half] + P * R_first * stepsize1

                stepsize2 = RB[half:] * (RB[half:] * Elite[half:] - Prey[half:])
                Prey[half:] = Elite[half:] + P * CF * stepsize2
            else:
                stepsize = RL * (RL * Elite - Prey)
                Prey = Elite + P * CF * stepsize

            _evaluate_and_memory(first_iter=False)

            # Eddy formation and FADs effect
            if rng.random() < FADs:
                U = (rng.random((N, dim)) < FADs).astype(np.float64)
                Prey = Prey + CF * (
                    (lb_arr + rng.random((N, dim)) * (ub_arr - lb_arr)) * U
                )
            else:
                r = rng.random()
                perm1 = rng.permutation(N)
                perm2 = rng.permutation(N)
                stepsize = (FADs * (1.0 - r) + r) * (Prey[perm1] - Prey[perm2])
                Prey = Prey + stepsize

            _evaluate_and_memory(first_iter=False)
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
