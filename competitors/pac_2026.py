"""Propagation alongside Crossover (PAC, 2026).

Official Reference:
Farzi-Veijouyeh, N., Sahargahi, V., & Matin, N. (2026).
Propagation alongside Crossover: An Evolutionary Algorithm for Optimization
and Feature Selection. Journal of Bionic Engineering.
DOI: https://doi.org/10.1007/s42235-026-00840-x
Repository: https://github.com/MSNFV/PAC-Optimization-Algorithm
Ported verbatim from competitors/sources/PAC/PAC.m & main.m.
"""

import math

import numpy as np

from competitors.budget import BudgetExhausted, BudgetedObjective, normalize_bounds


def PAC_2026(max_fes, lb, ub, dim, fobj, seed=0):
    """Run PAC (2026) under a strict max_fes budget."""
    rng = np.random.default_rng(seed)
    lb_arr, ub_arr = normalize_bounds(lb, ub, dim)
    span = ub_arr - lb_arr
    budget = BudgetedObjective(fobj, max_fes=max_fes, curve_points=2000)

    # Official parameters from PAC.m & main.m
    MaxPop = 30
    MPS = 40
    mu_chaos = 4.0
    gamma_cr = 0.05
    mu_mut = 0.02
    PL, Pcr, PT, PE, Pm = 0.3, 0.1, 0.4, 0.1, 0.1

    nPop = MaxPop

    def _rebound_uniform(vec):
        oob = (vec > ub_arr) | (vec < lb_arr)
        if np.any(oob):
            vec[oob] = rng.uniform(lb_arr[oob], ub_arr[oob])
        return vec

    def _roulette(probs):
        r = rng.random()
        c = np.cumsum(probs)
        idx = int(np.searchsorted(c, r, side="left"))
        return min(idx, len(probs) - 1)

    def _omit_extra(costs_arr, x_arr):
        if len(costs_arr) == 0:
            return x_arr, costs_arr
        _, ic = np.unique(costs_arr, return_index=True)
        return x_arr[ic], costs_arr[ic]

    # Chaotic Logistic Map initialization (Eqs. 1-2)
    x_map = np.empty((nPop, dim), dtype=np.float64)
    state = rng.random(dim)
    for i in range(nPop):
        state = mu_chaos * state * (1.0 - state)
        x_map[i] = state
    X = x_map * span + lb_arr
    Costs = np.full(nPop, math.inf, dtype=np.float64)

    try:
        for i in range(nPop):
            Costs[i] = budget(X[i])

        while budget.fes < max_fes:
            WorstCost = float(np.max(Costs))
            BestIdx = int(np.argmin(Costs))
            BestCost = float(Costs[BestIdx])

            # Roulette Wheel probabilities (safe fallback when non-positive costs occur)
            if WorstCost > 0.0 and np.all(Costs >= 0.0):
                P = Costs / WorstCost
                p_sum = float(np.sum(P))
                P = P / p_sum if p_sum > 0.0 else np.full(nPop, 1.0 / nPop)
            else:
                shifted = Costs - float(np.min(Costs)) + 1e-12
                p_sum = float(np.sum(shifted))
                P = shifted / p_sum if p_sum > 0.0 else np.full(nPop, 1.0 / nPop)

            # Crossover phase (Eqs. 9-11)
            xcr_list = []
            costcr_list = []
            for _ in range(0, nPop, 2):
                i1 = _roulette(P)
                i2 = _roulette(P)
                p1 = X[i1]
                p2 = X[i2]
                alpha_c = rng.uniform(-gamma_cr, 1.0 + gamma_cr, size=dim)
                y1 = np.clip(alpha_c * p1 + (1.0 - alpha_c) * p2, lb_arr, ub_arr)
                y2 = np.clip(alpha_c * p2 + (1.0 - alpha_c) * p1, lb_arr, ub_arr)
                c1 = budget(y1)
                c2 = budget(y2)
                xcr_list.extend([y1, y2])
                costcr_list.extend([c1, c2])

            Xcr = np.asarray(xcr_list, dtype=np.float64)
            Costcr = np.asarray(costcr_list, dtype=np.float64)

            # Propagation phase parameters (Eqs. 3-8)
            alpha_std = 48.0 * math.exp(-20.5 * budget.progress)
            if BestCost == WorstCost:
                ratio = np.ones(nPop, dtype=np.float64)
            else:
                ratio = (Costs - WorstCost) / (BestCost - WorstCost)

            gbest = X[BestIdx]
            dists = np.linalg.norm(X - gbest, axis=1)
            R_vec = dists * (8.0 / 7.0)
            Vertex = (X - gbest) * (8.0 / 14.0)

            xl_list, costl_list = [], []
            xt_list, costt_list = [], []

            for i in range(nPop):
                ps = int(math.floor(1.0 + (MPS - 1.0) * float(ratio[i])))
                for _ in range(ps):
                    if rng.random() < 0.3:
                        x2 = _rebound_uniform(X[i] + alpha_std * rng.normal(0.0, 1.0, size=dim))
                        m_cost = budget(x2)
                        xl_list.append(x2)
                        costl_list.append(m_cost)
                    else:
                        m_exp = 5
                        r_i = float(R_vec[i])
                        v_i = Vertex[i]
                        if r_i == 0.0:
                            r_i = 10.0 * math.sqrt(rng.random())
                            v_i = X[i]
                            m_exp = 0
                        else:
                            r_i = r_i * math.sqrt(rng.random())
                        t = 2.0 * math.pi * rng.random()
                        x2 = r_i * math.sin(t) * (math.sin(0.5 * t) ** m_exp) + v_i
                        x2 = _rebound_uniform(x2.copy())
                        m_cost = budget(x2)
                        xt_list.append(x2)
                        costt_list.append(m_cost)

            XL = (
                np.asarray(xl_list, dtype=np.float64)
                if xl_list
                else np.empty((0, dim), dtype=np.float64)
            )
            CostsL = np.asarray(costl_list, dtype=np.float64)
            XT = (
                np.asarray(xt_list, dtype=np.float64)
                if xt_list
                else np.empty((0, dim), dtype=np.float64)
            )
            CostsT = np.asarray(costt_list, dtype=np.float64)

            # Mutation phase (Eqs. 12-13)
            Xm = np.empty((nPop, dim), dtype=np.float64)
            Costm = np.empty(nPop, dtype=np.float64)
            nmu = max(1, int(math.ceil(mu_mut * dim)))
            sigma_m = 0.1 * span
            for k in range(nPop):
                y = X[k].copy()
                j_idx = rng.integers(0, dim, size=nmu)
                y[j_idx] = y[j_idx] + sigma_m[j_idx] * rng.normal(0.0, 1.0, size=nmu)
                np.clip(y, lb_arr, ub_arr, out=y)
                Xm[k] = y
                Costm[k] = budget(y)

            # Deduplication & LPSR (Eqs. 14-21)
            Xm, Costm = _omit_extra(Costm, Xm)
            Xcr, Costcr = _omit_extra(Costcr, Xcr)
            X, Costs = _omit_extra(Costs, X)
            XT, CostsT = _omit_extra(CostsT, XT)
            XL, CostsL = _omit_extra(CostsL, XL)

            nPop = max(4, int(round(((4.0 - MaxPop) / float(max_fes)) * budget.fes + MaxPop)))

            NL = len(XL)
            NB = len(XT)
            Ncr = len(Xcr)
            NE = len(X)
            Nm = len(Xm)
            u = NL + NB + Ncr + Nm
            if nPop < u:
                NL = int(round(min(PL * nPop, NL)))
                NB = int(round(min(PT * nPop, NB)))
                Ncr = int(round(min(Pcr * nPop, Ncr)))
                NE = int(round(min(PE * nPop, NE)))
                Nm = int(round(min(Pm * nPop, Nm)))
            else:
                NE = int(round(min(max(0, nPop - u), NE)))

            if NE == 0:
                if NB > 0:
                    NB -= 1
                elif NL > 0:
                    NL -= 1
                elif Ncr > 0:
                    Ncr -= 1
                NE = min(1, len(X))

            n_ex = max(0, nPop - (NB + NE + NL + Ncr + Nm))
            if n_ex > 0:
                EX = rng.uniform(lb_arr, ub_arr, size=(n_ex, dim))
                ECosts = np.empty(n_ex, dtype=np.float64)
                for i in range(n_ex):
                    ECosts[i] = budget(EX[i])
            else:
                EX = np.empty((0, dim), dtype=np.float64)
                ECosts = np.empty(0, dtype=np.float64)

            X = np.vstack([X[:NE], XT[:NB], XL[:NL], EX, Xcr[:Ncr], Xm[:Nm]])
            Costs = np.concatenate(
                [Costs[:NE], CostsT[:NB], CostsL[:NL], ECosts, Costcr[:Ncr], Costm[:Nm]]
            )

            if len(X) > nPop:
                keep = np.argsort(Costs, kind="mergesort")[:nPop]
                X = X[keep]
                Costs = Costs[keep]
            nPop = len(X)
    except BudgetExhausted:
        pass

    return float(budget.best_val), budget.best_x.copy(), budget.get_curve(), budget.fes
