"""Adaptive Role Division Optimizer (ARDO, 2026).

Official Reference:
Liu, P., Deng, Y., & Wang, J. (2026). Adaptive role division optimizer:
An efficient socio-inspired meta-heuristic algorithm with dynamic proportion adjustment.
Swarm and Evolutionary Computation, 107, 102438.
Repository: https://github.com/windchantofjade/ARDO-optimizer
Ported verbatim from competitors/sources/ARDO/ARDO.m & main.m.
"""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds


def ARDO_2026(max_fes, lb, ub, dim, fobj, seed=0):
    """Run ARDO (2026) under a strict max_fes budget."""
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    span = ub_arr - lb_arr
    half_ub = 0.5 * ub_arr
    half_lb = 0.5 * lb_arr
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    # Official parameters from ARDO.m & main.m
    N = 50
    alpha = span * 0.02
    beta = 1.5
    inv_beta = 1.0 / beta
    sigma_u = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
    ) ** inv_beta
    sigma = 0.01
    tr = 0.9
    c_up = 0.1
    c_down = 0.5
    c1 = 0.3
    c2 = 0.4

    X = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    F = np.full(N, math.inf, dtype=np.float64)
    best_score = math.inf
    best_pos = X[0].copy()

    def _repair_midpoint(cand, x_old):
        np.putmask(cand, cand > ub_arr, 0.5 * x_old + half_ub)
        np.putmask(cand, cand < lb_arr, 0.5 * x_old + half_lb)
        cand.clip(lb_arr, ub_arr, out=cand)
        return cand

    try:
        for i in range(N):
            F[i] = budget(X[i])
        ibest = int(np.argmin(F))
        best_score = float(F[ibest])
        best_pos = X[ibest].copy()
        past_f = best_score

        while budget.fes < max_fes:
            count_a = 0
            count_b = 0
            count_c = 0

            ind = np.argsort(F, kind="mergesort")
            rank_of = np.empty(N, dtype=np.int64)
            rank_of[ind] = np.arange(1, N + 1)

            ratio = budget.progress
            fr = ((1.0 - ratio) ** 3) * math.exp(-5.0 * ratio)
            ri_std = np.maximum(fr * span, 0.0)

            # Calculate v_crowd via spectral radius of normalized fitness adjacency
            denom = (sigma * best_score) ** 2
            diff_f = F[:, None] - F[None, :]
            if denom <= 1e-30:
                adj = np.where(diff_f == 0.0, 1.0, 0.0)
            else:
                adj = np.exp(-(diff_f * diff_f) / denom)
            eigvals = np.linalg.eigvalsh(adj)
            spectral_radius = float(np.max(np.abs(eigvals)))
            v_crowd = spectral_radius / float(N)

            pioneer_lim = c1 * N
            coord_lim = (c1 + c2) * N

            # Batch per-generation RNG draws while preserving sequential X/best_pos updates
            rand_move = rng.random((N, dim))
            rand_branch = rng.random(N)
            r_idx_u = rng.random((N, 3))
            ri_all = np.where(
                rng.random((N, dim)) > tr,
                rng.standard_normal((N, dim)) * ri_std,
                0.0,
            )
            n_pi = int(np.sum(rank_of <= pioneer_lim))
            if n_pi > 0:
                u_lev = rng.normal(0.0, sigma_u, size=(n_pi, dim))
                v_lev = rng.standard_normal((n_pi, dim))
                levy_steps = (u_lev / (np.abs(v_lev) ** inv_beta)) * alpha
                pi_ptr = 0
            else:
                levy_steps = None
                pi_ptr = 0

            for i in range(N):
                r_ae = int(rank_of[i])
                x_i = X[i]
                if r_ae <= pioneer_lim:
                    new_e = _repair_midpoint(x_i + levy_steps[pi_ptr], x_i)
                    pi_ptr += 1
                    newf = budget(new_e)
                    if newf <= F[i]:
                        F[i] = newf
                        X[i] = new_e
                        if F[i] <= best_score:
                            best_score = float(F[i])
                            best_pos = X[i].copy()
                            count_a += 1
                elif r_ae <= coord_lim:
                    r_idx = int(ind[int(r_idx_u[i, 0] * r_ae)])
                    l_idx = int(ind[r_ae - 1 + int(r_idx_u[i, 1] * (N - r_ae + 1))])
                    e1_idx = int(ind[int(r_idx_u[i, 2] * N)])
                    if rand_branch[i] > v_crowd:
                        cand = x_i + rand_move[i] * (X[e1_idx] - x_i) + ri_all[i]
                    else:
                        cand = x_i + rand_move[i] * (X[r_idx] - X[l_idx]) + ri_all[i]
                    new_e = _repair_midpoint(cand, x_i)
                    newf = budget(new_e)
                    if newf <= F[i]:
                        F[i] = newf
                        X[i] = new_e
                        if F[i] <= best_score:
                            best_score = float(F[i])
                            best_pos = X[i].copy()
                            count_b += 1
                else:
                    e1_idx = int(ind[int(r_idx_u[i, 0] * r_ae)])
                    e2_idx = int(ind[int(r_idx_u[i, 1] * r_ae)])
                    if rand_branch[i] > v_crowd:
                        cand = X[e1_idx] + rand_move[i] * (X[e2_idx] - x_i) + ri_all[i]
                    else:
                        cand = best_pos + rand_move[i] * (X[e2_idx] - x_i) + ri_all[i]
                    new_e = _repair_midpoint(cand, x_i)
                    newf = budget(new_e)
                    if newf <= F[i]:
                        F[i] = newf
                        X[i] = new_e
                        if F[i] <= best_score:
                            best_score = float(F[i])
                            best_pos = X[i].copy()
                            count_c += 1

            # Dynamic role proportion update
            ratio_end = budget.progress
            t0 = 0.5 * (1.0 - ratio_end)
            t00 = 1.0 * (1.0 - ratio_end)
            eps = 1e-6
            denom_cnt = count_a + count_b + count_c + eps
            t1 = count_a / denom_cnt
            t2 = count_b / denom_cnt

            denom_vf = 0.0001 * best_score
            if abs(denom_vf) <= 1e-30:
                diff_pf = past_f - best_score
                v_forward = 0.0 if diff_pf == 0.0 else math.copysign(1.0, diff_pf)
            else:
                v_forward = math.tanh((past_f - best_score) / denom_vf)

            v_c = 1.0 - v_crowd
            v_s = v_c * v_forward
            lam = max(0.1, v_s)

            p12 = lam * c_down * max(0.0, 1.0 - t1 - t0)
            p21 = lam * c_up * min(1.0, t1 + t0)
            p23 = lam * c_down * max(0.0, 1.0 - t1 - t2 - t00)
            p32 = lam * c_up * min(1.0, t1 + t2 + t00)

            c1_new = c1 - c1 * p12 + c2 * p21
            c2_new = c2 - c2 * p21 - c2 * p23 + c1 * p12 + (1.0 - c1 - c2) * p32
            c1 = max(0.0, c1_new)
            c2 = max(0.0, c2_new)
            past_f = best_score
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
