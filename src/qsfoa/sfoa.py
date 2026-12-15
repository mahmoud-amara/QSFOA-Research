"""
Starfish optimization algorithm (SFOA) - Python port of SFOA.m

Original MATLAB code: Dr. Changting Zhong (Email: zhongct@hainanu.edu.cn)
Paper: Changting Zhong, Gang Li, Zeng Meng, Haijiang Li, Ali Riza Yildiz, Seyedali Mirjalili.
Starfish Optimization Algorithm (SFOA): A bio-inspired metaheuristic algorithm for global
optimization compared with 100 optimizers. Neural Computing and Applications, 2025, 37: 3641-3683.

This is a line-by-line translation. Indices are 0-based in Python; every random draw is made
in the same order and with the same shape as in the MATLAB code.
"""

import math

import numpy as np

from qsfoa.rng import MatlabRNG


def _matlab_min(v):
    """[m, idx] = min(v) with MATLAB semantics (NaN ignored, first index on ties)."""
    v = np.asarray(v, dtype=float)
    if np.all(np.isnan(v)):
        return float("nan"), 0
    idx = int(np.nanargmin(v))
    return float(v[idx]), idx


def _clip(x, lb, ub):
    """max(min(x, ub), lb) with MATLAB NaN semantics (fmin/fmax ignore NaN)."""
    return np.fmax(np.fmin(x, ub), lb)


def SFOA(Npop, Max_it, lb, ub, nD, fobj, rng=None):
    """
    Returns (xposbest, fvalbest, Curve) exactly like
    [xposbest,fvalbest,Curve] = SFOA(Npop,Max_it,lb,ub,nD,fobj)
    """
    if rng is None:
        rng = MatlabRNG()

    # %% Initialization
    GP = 0.5  # parameter

    lb = np.atleast_1d(np.asarray(lb, dtype=float)).ravel()
    ub = np.atleast_1d(np.asarray(ub, dtype=float)).ravel()
    if ub.size == 1:  # if size(ub,2) == 1
        if lb.size != 1:
            raise ValueError("lb*ones(1,nD): inner matrix dimensions must agree.")
        lb = lb * np.ones(nD)
        ub = ub * np.ones(nD)

    fvalbest = math.inf
    Curve = np.zeros(Max_it)
    Xpos = rng.rand(Npop, nD) * (ub - lb) + lb
    Fitness = np.zeros(Npop)
    for i in range(Npop):
        Fitness[i] = fobj(Xpos[i, :].copy())
    fvalbest, order = _matlab_min(Fitness)  # global best fitness
    xposbest = Xpos[order, :].copy()        # global best position

    newX = np.zeros((Npop, nD))
    dm = np.zeros((5, nD))

    # %% Evolution
    T = 1
    while T <= Max_it:
        theta = math.pi / 2 * T / Max_it
        tEO = (Max_it - T) / Max_it * math.cos(theta)
        if rng.rand() < GP:  # exploration of starfish
            for i in range(Npop):
                if nD > 5:
                    # for nD is larger than 5
                    jp1 = rng.randperm(nD, 5)
                    for j in range(5):
                        d = jp1[j]
                        pm = (2 * rng.rand() - 1) * math.pi
                        if rng.rand() < GP:
                            newX[i, d] = Xpos[i, d] + pm * (xposbest[d] - Xpos[i, d]) * math.cos(theta)
                        else:
                            newX[i, d] = Xpos[i, d] - pm * (xposbest[d] - Xpos[i, d]) * math.sin(theta)
                        if newX[i, d] > ub[d] or newX[i, d] < lb[d]:
                            newX[i, d] = Xpos[i, d]
                else:
                    # for nD is not larger than 5
                    jp2 = math.ceil(nD * rng.rand()) - 1
                    im = rng.randperm(Npop)
                    rand1 = 2 * rng.rand() - 1
                    rand2 = 2 * rng.rand() - 1
                    newX[i, jp2] = (tEO * Xpos[i, jp2]
                                    + rand1 * (Xpos[im[0], jp2] - Xpos[i, jp2])
                                    + rand2 * (Xpos[im[1], jp2] - Xpos[i, jp2]))
                    if newX[i, jp2] > ub[jp2] or newX[i, jp2] < lb[jp2]:
                        newX[i, jp2] = Xpos[i, jp2]
                newX[i, :] = _clip(newX[i, :], lb, ub)  # boundary check
        else:  # exploitation of starfish
            df = rng.randperm(Npop, 5)
            dm[0, :] = xposbest - Xpos[df[0], :]
            dm[1, :] = xposbest - Xpos[df[1], :]
            dm[2, :] = xposbest - Xpos[df[2], :]
            dm[3, :] = xposbest - Xpos[df[3], :]
            dm[4, :] = xposbest - Xpos[df[4], :]  # five arms of starfish
            for i in range(Npop):
                r1 = rng.rand()
                r2 = rng.rand()
                kp = rng.randperm(len(df), 2)
                newX[i, :] = Xpos[i, :] + r1 * dm[kp[0], :] + r2 * dm[kp[1], :]  # exploitation
                if i == Npop - 1:
                    newX[i, :] = math.exp(-T * Npop / Max_it) * Xpos[i, :]  # regeneration of starfish
                newX[i, :] = _clip(newX[i, :], lb, ub)  # boundary check

        # Fitness evaluation
        for i in range(Npop):
            newFit = fobj(newX[i, :].copy())
            if newFit < Fitness[i]:
                Fitness[i] = newFit
                Xpos[i, :] = newX[i, :]
                if newFit < fvalbest:
                    fvalbest = Fitness[i]
                    xposbest = Xpos[i, :].copy()

        Curve[T - 1] = fvalbest
        T = T + 1

    return xposbest, fvalbest, Curve
