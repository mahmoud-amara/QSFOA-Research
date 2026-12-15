"""Harris Hawks Optimization (HHO) - Heidari et al. (2019)."""

import math

import numpy as np

from competitors.budget import (
    BudgetExhausted,
    BudgetedObjective,
    mantegna_levy,
    normalize_bounds,
)


def HHO(max_fes, lb, ub, dim, fobj, seed=0):
    """Run HHO under a strict max_fes budget.

    Heidari, A. A., Mirjalili, S., Faris, H., Aljarah, I., Mafarja, M., & Chen, H.
    (2019). Harris hawks optimization: Algorithm and applications.
    Future Generation Computer Systems, 97, 849-872.
    """
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    N = 50
    beta = 1.5

    X = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    fit = np.full(N, math.inf, dtype=np.float64)
    Rabbit_Location = X[0].copy()
    Rabbit_Energy = math.inf

    def _update_rabbit():
        nonlocal Rabbit_Location, Rabbit_Energy
        best_idx = int(np.argmin(fit))
        if fit[best_idx] < Rabbit_Energy:
            Rabbit_Energy = float(fit[best_idx])
            Rabbit_Location = X[best_idx].copy()

    try:
        for i in range(N):
            fit[i] = budget(X[i])
        _update_rabbit()

        while budget.fes < max_fes:
            E1 = 2.0 * (1.0 - budget.progress)

            for i in range(N):
                E0 = 2.0 * rng.random() - 1.0
                Escaping_Energy = E1 * E0
                abs_E = abs(Escaping_Energy)

                if abs_E >= 1.0:
                    q = rng.random()
                    rand_idx = int(rng.integers(0, N))
                    X_rand = X[rand_idx]
                    if q < 0.5:
                        cand = X_rand - rng.random() * np.abs(
                            X_rand - 2.0 * rng.random() * X[i]
                        )
                    else:
                        cand = (Rabbit_Location - np.mean(X, axis=0)) - rng.random() * (
                            (ub_arr - lb_arr) * rng.random() + lb_arr
                        )
                    np.clip(cand, lb_arr, ub_arr, out=cand)
                    X[i] = cand
                    fit[i] = budget(cand)
                else:
                    r = rng.random()
                    if r >= 0.5 and abs_E < 0.5:
                        cand = Rabbit_Location - Escaping_Energy * np.abs(
                            Rabbit_Location - X[i]
                        )
                        np.clip(cand, lb_arr, ub_arr, out=cand)
                        X[i] = cand
                        fit[i] = budget(cand)
                    elif r >= 0.5 and abs_E >= 0.5:
                        Jump_strength = 2.0 * (1.0 - rng.random())
                        cand = (Rabbit_Location - X[i]) - Escaping_Energy * np.abs(
                            Jump_strength * Rabbit_Location - X[i]
                        )
                        np.clip(cand, lb_arr, ub_arr, out=cand)
                        X[i] = cand
                        fit[i] = budget(cand)
                    elif r < 0.5 and abs_E >= 0.5:
                        Jump_strength = 2.0 * (1.0 - rng.random())
                        X1 = np.clip(
                            Rabbit_Location
                            - Escaping_Energy * np.abs(Jump_strength * Rabbit_Location - X[i]),
                            lb_arr,
                            ub_arr,
                        )
                        f_X1 = budget(X1)
                        if f_X1 < fit[i]:
                            X[i] = X1
                            fit[i] = f_X1
                        else:
                            # Official HHO.m uses unscaled mantegna_levy (sigma_u / |v|^(1/beta))
                            levy = mantegna_levy(rng, dim, beta=beta)
                            X2 = np.clip(
                                Rabbit_Location
                                - Escaping_Energy * np.abs(Jump_strength * Rabbit_Location - X[i])
                                + rng.random(dim) * levy,
                                lb_arr,
                                ub_arr,
                            )
                            f_X2 = budget(X2)
                            if f_X2 < fit[i]:
                                X[i] = X2
                                fit[i] = f_X2
                    else:
                        Jump_strength = 2.0 * (1.0 - rng.random())
                        X_mean = np.mean(X, axis=0)
                        X1 = np.clip(
                            Rabbit_Location
                            - Escaping_Energy * np.abs(Jump_strength * Rabbit_Location - X_mean),
                            lb_arr,
                            ub_arr,
                        )
                        f_X1 = budget(X1)
                        if f_X1 < fit[i]:
                            X[i] = X1
                            fit[i] = f_X1
                        else:
                            levy = mantegna_levy(rng, dim, beta=beta)
                            X2 = np.clip(
                                Rabbit_Location
                                - Escaping_Energy
                                * np.abs(Jump_strength * Rabbit_Location - X_mean)
                                + rng.random(dim) * levy,
                                lb_arr,
                                ub_arr,
                            )
                            f_X2 = budget(X2)
                            if f_X2 < fit[i]:
                                X[i] = X2
                                fit[i] = f_X2
            _update_rabbit()
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
