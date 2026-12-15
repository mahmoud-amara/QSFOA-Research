"""Phong Optimization Algorithm (POA, 2026).

Official Reference:
Braik, M., & Al-Hiary, H. (2026). Phong optimization algorithm: a new
metaheuristic algorithm for solving optimization and classification problems.
Neural Computing and Applications, 38(6), 169.
Ported verbatim from competitors/sources/POA-1.0.0/Phong Optimization Algorithm (POA)/POA.m & main.m.
"""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds

POA_AVAILABLE = True
POA_SOURCE_STATUS = "MFX Official Port"


def POA(max_fes, lb, ub, dim, fobj, seed=0):
    """Run POA (2026) under a strict max_fes budget."""
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    # Official parameters from POA.m & main.m
    N = 100  # Searchagents = 100 in main.m
    c_0 = 2e-9
    c_1 = 2.0
    c_2 = 2.0
    c_3 = 2e-9
    c_4 = 2e-3
    beta0 = 1.0
    P_x = 1750.0
    alpha = 10.0
    E_x = 1000.0

    uv = (ub_arr - lb_arr) * 0.2
    lv = -uv

    # Cumulative triangular power/flux weights per light particle i=1..N
    idx = np.arange(1, N + 1, dtype=np.float64)[:, None]
    P_vec = P_x * (idx * (idx + 1.0) * 0.5)
    E_vec = E_x * (idx * (idx + 1.0) * 0.5)
    E_vec_sq = E_vec * E_vec
    const_num = (P_x * N) / (4.0 * math.pi)
    half_span_neg = 0.5 * (lb_arr - ub_arr)
    span_neg = lb_arr - ub_arr

    # Initialization (POA.m lines 40-72)
    x = rng.uniform(lb_arr, ub_arr, size=(N, dim))
    v = x.copy()
    Iv = x.copy()
    Ia = Iv.copy()
    Idi = Iv.copy()
    Isp = Iv.copy()
    It = x.copy()

    ofit = np.full(N, math.inf, dtype=np.float64)
    ofitness = np.full(N, math.inf, dtype=np.float64)
    lbest = x.copy()
    opt0 = math.inf
    obest = x[0].copy()

    try:
        for i in range(N):
            ofit[i] = budget(x[i])
        ofitness = ofit.copy()
        signal = int(np.argmin(ofit))
        opt0 = float(ofit[signal])
        obest = lbest[signal].copy()

        while budget.fes < max_fes:
            prog = budget.progress
            w = beta0 * math.exp(-prog)
            gamma = math.exp(-0.5 * (1.0 - prog))
            rho = alpha * (1.0 - prog) * math.exp(-(1.0 + prog))

            # Inverse square law (POA.m lines 101-125)
            ll = rng.integers(0, N, size=N)
            delta1 = gamma * (rng.random((N, 1)) * lbest[ll] - x)
            delta2 = gamma * (rng.random((N, 1)) * obest[None, :] - x)
            I_dir = (c_0 * P_vec) / (4.0 * math.pi * np.maximum(delta1 * delta1, 1e-300))
            I_ind = (c_0 * P_vec) / (4.0 * math.pi * np.maximum(delta2 * delta2, 1e-300))
            Iv = np.clip(Iv + I_dir + I_ind, lv, uv)

            # Speed of light in materials & wavelength position update (lines 134-164)
            mu_r = 1.0 + 0.5 * rng.random((N, 1))
            eps_r = 1.0 + 0.5 * rng.random((N, 1))
            eps_0 = 1.0 + 0.5 * rng.random((N, 1))
            r_c1 = rng.random((N, 1))
            r_c2 = rng.random((N, 1))
            v = w * (
                v
                + Iv / (mu_r * eps_r * eps_0 * E_vec_sq)
                + c_1 * (lbest - x) * r_c1
                + c_2 * (obest[None, :] - x) * r_c2
            )
            x = np.clip(x + v, lb_arr, ub_arr)

            # Ambient, diffuse, and specular reflections (lines 168-214)
            p1, p2, p3 = rng.random(3)
            s_norm = 1.0 / (p1 + p2 + p3)
            p1 *= s_norm
            p2 *= s_norm
            p3 *= s_norm

            ka = rng.random((N, 1))
            Ia = Ia + p1 * ka * Iv
            Iamb = float(ka[-1, 0]) * Ia

            kd = rng.random((N, 1))
            theta = rng.random((N, 1)) * (math.pi / 2.0)
            Id = p2 * Iv
            Idi = Idi + rho * kd * Id * np.cos(theta)

            ks = rng.random((N, 1))
            r_exp = rng.integers(1, 51, size=(N, 1))
            ns = np.power(2.0, r_exp.astype(np.float64))
            phi = rng.random((N, 1)) * (math.pi / 2.0)
            Is = p3 * Iv
            Isp = Isp + ks * rho * Is * np.power(np.cos(phi), ns)

            It = It + Isp + Id + Iamb

            # Equilibrium light travel distance & position update (lines 219-241)
            p_mat = rng.random((N, dim))
            r_new = rng.random((N, dim))
            r_di = rng.random((N, dim))
            r_idi = rng.random((N, dim))
            Q = np.where(rng.random((N, dim)) < 0.5, 1.0, -1.0)

            di = c_3 * np.sqrt(const_num / np.maximum(np.abs(Iv), 1e-12)) + c_4 * (lbest - x) * r_di
            idi = (
                c_3 * np.sqrt(const_num / np.maximum(np.abs(It), 1e-12))
                + c_4 * (obest[None, :] - x) * r_idi
            )
            x_reset = half_span_neg - span_neg * r_new
            x = np.where(
                p_mat < 0.1,
                x_reset,
                np.where(p_mat < 0.5, x + di, lbest + Q * idi),
            )
            np.clip(x, lb_arr, ub_arr, out=x)

            # Evaluation & greedy local/global best update (lines 256-278)
            for i in range(N):
                ofit[i] = budget(x[i])
                if ofit[i] < ofitness[i]:
                    lbest[i] = x[i].copy()
                    ofitness[i] = ofit[i]
                if ofitness[i] < opt0:
                    opt0 = float(ofitness[i])
                    obest = lbest[i].copy()
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes


POA_2026 = POA
