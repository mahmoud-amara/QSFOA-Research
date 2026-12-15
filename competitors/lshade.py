"""L-SHADE (Tanabe & Fukunaga, 2014) - Official CEC 2014 Parameters."""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds


def LSHADE(max_fes, lb, ub, dim, fobj, seed=0):
    """Run L-SHADE under a strict max_fes budget.

    Tanabe, R., & Fukunaga, A. S. (2014). Improving the search performance of SHADE
    using linear population size reduction. IEEE CEC 2014, 1658-1665.
    """
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    N_init = 18 * dim
    N_min = 4
    H = 6
    p_rate = 0.11
    arc_rate = 2.6

    pop_size = N_init
    X = rng.uniform(lb_arr, ub_arr, size=(pop_size, dim))
    fit = np.full(pop_size, math.inf, dtype=np.float64)

    M_F = np.full(H, 0.5, dtype=np.float64)
    M_CR = np.full(H, 0.5, dtype=np.float64)
    memory_pos = 0
    archive = []

    def _trim_archive(target_max):
        if target_max <= 0:
            archive.clear()
            return
        while len(archive) > target_max:
            drop_idx = int(rng.integers(0, len(archive)))
            archive[drop_idx] = archive[-1]
            archive.pop()

    try:
        for i in range(pop_size):
            fit[i] = budget(X[i])

        while budget.fes < max_fes:
            sorted_idx = np.argsort(fit, kind="mergesort")
            p_num = max(2, int(round(p_rate * pop_size)))
            p_num = min(p_num, pop_size)

            U = np.empty((pop_size, dim), dtype=np.float64)
            F_gen = np.empty(pop_size, dtype=np.float64)
            CR_gen = np.empty(pop_size, dtype=np.float64)

            arc_len = len(archive)
            total_pool = pop_size + arc_len

            for i in range(pop_size):
                r_i = int(rng.integers(0, H))
                mu_f = float(M_F[r_i])
                mu_cr = float(M_CR[r_i])

                if mu_cr == -1.0:
                    cr_i = 0.0
                else:
                    cr_i = float(np.clip(rng.normal(mu_cr, 0.1), 0.0, 1.0))

                while True:
                    f_i = mu_f + 0.1 * math.tan(math.pi * (rng.random() - 0.5))
                    if f_i > 0.0:
                        break
                if f_i > 1.0:
                    f_i = 1.0

                F_gen[i] = f_i
                CR_gen[i] = cr_i

                pbest = int(sorted_idx[int(rng.integers(0, p_num))])
                while True:
                    r1 = int(rng.integers(0, pop_size))
                    if r1 != i:
                        break
                while True:
                    r2 = int(rng.integers(0, total_pool))
                    if r2 != i and r2 != r1:
                        break

                x_r2 = X[r2] if r2 < pop_size else archive[r2 - pop_size]
                v = X[i] + f_i * (X[pbest] - X[i]) + f_i * (X[r1] - x_r2)

                # Midpoint boundary repair
                low_viol = v < lb_arr
                if np.any(low_viol):
                    v[low_viol] = 0.5 * (lb_arr[low_viol] + X[i, low_viol])
                high_viol = v > ub_arr
                if np.any(high_viol):
                    v[high_viol] = 0.5 * (ub_arr[high_viol] + X[i, high_viol])

                # Binomial crossover
                j_rand = int(rng.integers(0, dim))
                cross = rng.random(dim) < cr_i
                cross[j_rand] = True
                U[i] = np.where(cross, v, X[i])

            u_fit = np.empty(pop_size, dtype=np.float64)
            for i in range(pop_size):
                u_fit[i] = budget(U[i])

            S_F = []
            S_CR = []
            dif_val = []
            max_arc = int(round(arc_rate * pop_size))

            for i in range(pop_size):
                if u_fit[i] <= fit[i]:
                    if u_fit[i] < fit[i]:
                        if max_arc > 0:
                            archive.append(X[i].copy())
                        S_F.append(F_gen[i])
                        S_CR.append(CR_gen[i])
                        dif_val.append(fit[i] - u_fit[i])
                    X[i] = U[i]
                    fit[i] = u_fit[i]

            _trim_archive(max_arc)

            if S_CR:
                s_f = np.asarray(S_F, dtype=np.float64)
                s_cr = np.asarray(S_CR, dtype=np.float64)
                dif = np.asarray(dif_val, dtype=np.float64)
                w = dif / np.sum(dif)

                M_F[memory_pos] = float(np.sum(w * (s_f * s_f)) / np.sum(w * s_f))
                if M_CR[memory_pos] == -1.0 or float(np.max(s_cr)) == 0.0:
                    M_CR[memory_pos] = -1.0
                else:
                    denom_cr = float(np.sum(w * s_cr))
                    M_CR[memory_pos] = (
                        float(np.sum(w * (s_cr * s_cr)) / denom_cr)
                        if denom_cr > 0.0
                        else -1.0
                    )
                memory_pos = (memory_pos + 1) % H

            # Linear Population Size Reduction (LPSR)
            plan_pop = int(round(((N_min - N_init) / float(max_fes)) * budget.fes + N_init))
            if plan_pop < N_min:
                plan_pop = N_min
            if plan_pop < pop_size:
                keep = np.argsort(fit, kind="mergesort")[:plan_pop]
                X = X[keep]
                fit = fit[keep]
                pop_size = plan_pop
                _trim_archive(int(round(arc_rate * pop_size)))
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
