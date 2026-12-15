"""
Component Ablation Variants for QSFOA_V5c (Phase 3A Ablation Study).

Each variant toggles strictly ONE architectural component relative to Full (QSFOA_V5c):
1. Base     (SFOA)              : Original classical Starfish Optimization Algorithm.
2. PQC_Only (QSFOA_V5c_NoTunnel): Keeps 5-Qubit PQC + Ring CNOT in Exploration; removes
                                  the 5-qubit arm circuit & 30% Subspace Tunneling in
                                  Exploitation (100% of i < Npop - 1 use 2-arm preying).
3. NoPQC    (QSFOA_V5c_NoPQC)   : Removes the 5-Qubit PQC from Exploration (reverts to
                                  classical Eq. 4) and Exploitation (guide = xposbest
                                  directly), isolating standalone Subspace Tunneling.
4. NoCNOT   (QSFOA_V5c_NoCNOT)  : Product-state 5-qubit Ry rotations only
                                  (use_entanglement=False, zero Ring CNOT gates).
5. Full     (QSFOA_V5c)         : Complete proposed Q-SFOA (use_entanglement=True).
"""

import math

import numpy as np

from qsfoa.quantum_circuit import _clip, _matlab_min, simulate_5qubit_circuit
from qsfoa.qsfoa_v5c import QSFOA_V5c
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA


def _normalize_bounds(lb, ub, nD):
    """Normalize scalar or vector bounds to 1D float arrays of length nD."""
    lb = np.atleast_1d(np.asarray(lb, dtype=float)).ravel()
    ub = np.atleast_1d(np.asarray(ub, dtype=float)).ravel()
    if ub.size == 1:
        if lb.size != 1:
            raise ValueError("lb*ones(1,nD): inner matrix dimensions must agree.")
        lb = lb * np.ones(nD)
        ub = ub * np.ones(nD)
    return lb, ub


def _compute_gp(nD, T, Max_it, gp_max, gp_min):
    """Compute dimension-aware exploration probability GP_t."""
    if nD > 5:
        return 0.5
    return gp_min + 0.5 * (gp_max - gp_min) * (
        1.0 + math.cos(math.pi * (T - 1) / max(Max_it - 1, 1))
    )


def _classical_low_dim_explore(Xpos, newX, Npop, nD, lb, ub, tEO, rng):
    """Execute SFOA low-dimensional (nD <= 5) single-coordinate exploration."""
    for i in range(Npop):
        jp2 = math.ceil(nD * rng.rand()) - 1
        im = rng.randperm(Npop)
        rand1 = 2 * rng.rand() - 1
        rand2 = 2 * rng.rand() - 1
        newX[i, jp2] = (
            tEO * Xpos[i, jp2]
            + rand1 * (Xpos[im[0], jp2] - Xpos[i, jp2])
            + rand2 * (Xpos[im[1], jp2] - Xpos[i, jp2])
        )
        if newX[i, jp2] > ub[jp2] or newX[i, jp2] < lb[jp2]:
            newX[i, jp2] = Xpos[i, jp2]
        newX[i, :] = _clip(newX[i, :], lb, ub)


def _subspace_tunneling_step(Xpos, guide, Mbest, beta, p_mask, nD, i, rng):
    """Compute personal-anchored subspace quantum tunneling candidate for agent i."""
    cand = Xpos[i, :].copy()
    if nD > 5:
        mask = rng.rand(1, nD).ravel() < p_mask
        if not np.any(mask):
            mask[int(rng.randperm(nD, 1)[0])] = True
    else:
        mask = np.ones(nD, dtype=bool)
    phi = rng.rand(1, nD).ravel()
    P_i = phi * Xpos[i, :] + (1.0 - phi) * guide
    u = np.clip(rng.rand(1, nD).ravel(), 1e-6, 1.0)
    signs = np.where(rng.rand(1, nD).ravel() < 0.5, 1.0, -1.0)
    tunnel_pos = P_i + signs * beta * np.abs(Mbest - Xpos[i, :]) * np.log(1.0 / u)
    cand[mask] = tunnel_pos[mask]
    return cand


def QSFOA_V5c_NoTunnel(
    Npop,
    Max_it,
    lb,
    ub,
    nD,
    fobj,
    rng=None,
    use_entanglement=True,
    gp_max=0.70,
    gp_min=0.30,
):
    """PQC_Only ablation: QSFOA_V5c exploration PQC with classical Exploitation."""
    if rng is None:
        rng = MatlabRNG()

    sym_branch_prob = 0.5
    lb, ub = _normalize_bounds(lb, ub, nD)

    fvalbest = math.inf
    Curve = np.zeros(Max_it)
    Xpos = rng.rand(Npop, nD) * (ub - lb) + lb
    Fitness = np.zeros(Npop)
    for i in range(Npop):
        Fitness[i] = fobj(Xpos[i, :].copy())
    fvalbest, order = _matlab_min(Fitness)
    xposbest = Xpos[order, :].copy()

    newX = np.zeros((Npop, nD))
    dm = np.zeros((5, nD))
    row_idx = np.arange(Npop)[:, None]

    T = 1
    while T <= Max_it:
        theta = math.pi / 2 * T / Max_it
        tEO = (Max_it - T) / Max_it * math.cos(theta)
        GP_t = _compute_gp(nD, T, Max_it, gp_max, gp_min)

        if rng.rand() < GP_t:  # exploration of starfish
            if nD > 5:
                jp1_all = np.empty((Npop, 5), dtype=np.int64)
                r1_all = np.empty(Npop, dtype=np.int64)
                r2_all = np.empty(Npop, dtype=np.int64)
                pm_all = np.empty((Npop, 5), dtype=np.float64)
                br_all = np.empty((Npop, 5), dtype=np.float64)
                for i in range(Npop):
                    jp1_all[i] = rng.randperm(nD, 5)
                    peers = rng.randperm(Npop, 3)
                    first, second = (
                        (peers[1], peers[2])
                        if peers[0] == i
                        else ((peers[0], peers[2]) if peers[1] == i else (peers[0], peers[1]))
                    )
                    r1_all[i] = first
                    r2_all[i] = second
                    for j in range(5):
                        pm_all[i, j] = (2 * rng.rand() - 1) * math.pi
                        br_all[i, j] = rng.rand()

                r1_col = r1_all[:, None]
                r2_col = r2_all[:, None]
                peer_diff = Xpos[r1_col, jp1_all] - Xpos[r2_col, jp1_all]
                best_diff = xposbest[jp1_all] - Xpos[row_idx, jp1_all]
                span = np.maximum(ub[jp1_all] - lb[jp1_all], 1e-12)
                thetas = math.pi * peer_diff / span
                phis = math.pi * best_diff / span
                z_exp = simulate_5qubit_circuit(
                    thetas, phis, use_entanglement=use_entanglement
                )
                q_factors = 1.0 + 0.5 * z_exp
                peer_jump = 0.5 * tEO * z_exp * peer_diff

                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                cand = np.where(
                    br_all < sym_branch_prob,
                    Xpos[row_idx, jp1_all] + q_factors * pm_all * best_diff * cos_t + peer_jump,
                    Xpos[row_idx, jp1_all] - q_factors * pm_all * best_diff * sin_t + peer_jump,
                )
                oob = (cand > ub[jp1_all]) | (cand < lb[jp1_all])
                cand = np.where(oob, Xpos[row_idx, jp1_all], cand)
                newX[row_idx, jp1_all] = cand
                newX[:] = _clip(newX, lb, ub)
            else:
                _classical_low_dim_explore(Xpos, newX, Npop, nD, lb, ub, tEO, rng)
        else:  # classical exploitation without arm circuit or tunneling
            df = rng.randperm(Npop, 5)
            dm[0, :] = xposbest - Xpos[df[0], :]
            dm[1, :] = xposbest - Xpos[df[1], :]
            dm[2, :] = xposbest - Xpos[df[2], :]
            dm[3, :] = xposbest - Xpos[df[3], :]
            dm[4, :] = xposbest - Xpos[df[4], :]

            for i in range(Npop):
                if i == Npop - 1:
                    newX[i, :] = math.exp(-T * Npop / Max_it) * Xpos[i, :]
                else:
                    r1 = rng.rand()
                    r2 = rng.rand()
                    kp = rng.randperm(5, 2)
                    newX[i, :] = Xpos[i, :] + r1 * dm[kp[0], :] + r2 * dm[kp[1], :]
                newX[i, :] = _clip(newX[i, :], lb, ub)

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


def QSFOA_V5c_NoPQC(
    Npop,
    Max_it,
    lb,
    ub,
    nD,
    fobj,
    rng=None,
    use_entanglement=True,
    gp_max=0.70,
    gp_min=0.30,
):
    """NoPQC ablation: classical Eq. 4 exploration + Subspace Tunneling (guide=xposbest)."""
    if rng is None:
        rng = MatlabRNG()

    sym_branch_prob = 0.5
    lb, ub = _normalize_bounds(lb, ub, nD)
    p_mask = min(1.0, 5.0 / nD)

    fvalbest = math.inf
    Curve = np.zeros(Max_it)
    Xpos = rng.rand(Npop, nD) * (ub - lb) + lb
    Fitness = np.zeros(Npop)
    for i in range(Npop):
        Fitness[i] = fobj(Xpos[i, :].copy())
    fvalbest, order = _matlab_min(Fitness)
    xposbest = Xpos[order, :].copy()

    newX = np.zeros((Npop, nD))
    dm = np.zeros((5, nD))

    T = 1
    while T <= Max_it:
        theta = math.pi / 2 * T / Max_it
        tEO = (Max_it - T) / Max_it * math.cos(theta)
        GP_t = _compute_gp(nD, T, Max_it, gp_max, gp_min)

        if rng.rand() < GP_t:  # classical exploration (no 5-qubit PQC)
            if nD > 5:
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                for i in range(Npop):
                    jp1 = rng.randperm(nD, 5)
                    for j in range(5):
                        d = jp1[j]
                        pm = (2 * rng.rand() - 1) * math.pi
                        if rng.rand() < sym_branch_prob:
                            newX[i, d] = Xpos[i, d] + pm * (xposbest[d] - Xpos[i, d]) * cos_t
                        else:
                            newX[i, d] = Xpos[i, d] - pm * (xposbest[d] - Xpos[i, d]) * sin_t
                        if newX[i, d] > ub[d] or newX[i, d] < lb[d]:
                            newX[i, d] = Xpos[i, d]
                    newX[i, :] = _clip(newX[i, :], lb, ub)
            else:
                _classical_low_dim_explore(Xpos, newX, Npop, nD, lb, ub, tEO, rng)
        else:  # exploitation without 5-qubit arm circuit (guide = xposbest directly)
            df = rng.randperm(Npop, 5)
            dm[0, :] = xposbest - Xpos[df[0], :]
            dm[1, :] = xposbest - Xpos[df[1], :]
            dm[2, :] = xposbest - Xpos[df[2], :]
            dm[3, :] = xposbest - Xpos[df[3], :]
            dm[4, :] = xposbest - Xpos[df[4], :]

            Mbest = np.mean(Xpos, axis=0)
            guide = xposbest
            beta = 0.70 - 0.40 * (T / Max_it)

            for i in range(Npop):
                if i == Npop - 1:
                    newX[i, :] = math.exp(-T * Npop / Max_it) * Xpos[i, :]
                else:
                    mode_r = rng.rand()
                    if mode_r < 0.70:
                        r1 = rng.rand()
                        r2 = rng.rand()
                        kp = rng.randperm(5, 2)
                        newX[i, :] = Xpos[i, :] + r1 * dm[kp[0], :] + r2 * dm[kp[1], :]
                    else:
                        newX[i, :] = _subspace_tunneling_step(
                            Xpos, guide, Mbest, beta, p_mask, nD, i, rng
                        )
                newX[i, :] = _clip(newX[i, :], lb, ub)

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


def QSFOA_V5c_NoCNOT(
    Npop,
    Max_it,
    lb,
    ub,
    nD,
    fobj,
    rng=None,
    gp_max=0.70,
    gp_min=0.30,
):
    """NoCNOT ablation: QSFOA_V5c with Ring CNOT entanglement disabled."""
    return QSFOA_V5c(
        Npop,
        Max_it,
        lb,
        ub,
        nD,
        fobj,
        rng=rng,
        use_entanglement=False,
        gp_max=gp_max,
        gp_min=gp_min,
    )


VARIANT_NAMES = ["Base", "PQC_Only", "NoPQC", "NoCNOT", "Full"]

ABLATION_VARIANTS = [
    ("Base", SFOA),
    ("PQC_Only", QSFOA_V5c_NoTunnel),
    ("NoPQC", QSFOA_V5c_NoPQC),
    ("NoCNOT", QSFOA_V5c_NoCNOT),
    ("Full", QSFOA_V5c),
]
