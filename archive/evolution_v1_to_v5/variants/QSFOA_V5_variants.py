"""
Diagnostic variants of QSFOA_V5:
- QSFOA_V5a: Pure Gate-Based 5-Qubit SFOA (5-qubit circuit in both nD > 5
  Exploration and full-dimensional Exploitation, with NO QPSO tunneling).
- QSFOA_V5b: Pure 5-Qubit + Personal-Anchored Subspace Quantum Tunneling
  (70% entangled preying / 30% personal-anchored subspace tunneling).
"""

import math

import numpy as np

from QSFOA_V5 import _clip, _matlab_min, simulate_5qubit_circuit
from sfoa_rng import MatlabRNG


def _run_qsfoa_v5_variant(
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
    enable_tunneling=False,
):
    """Shared implementation for QSFOA_V5a (pure gate) and QSFOA_V5b (subspace tunneling)."""
    if rng is None:
        rng = MatlabRNG()

    sym_branch_prob = 0.5

    lb = np.atleast_1d(np.asarray(lb, dtype=float)).ravel()
    ub = np.atleast_1d(np.asarray(ub, dtype=float)).ravel()
    if ub.size == 1:
        if lb.size != 1:
            raise ValueError("lb*ones(1,nD): inner matrix dimensions must agree.")
        lb = lb * np.ones(nD)
        ub = ub * np.ones(nD)

    diag_span = max(float(np.linalg.norm(ub - lb)), 1e-12)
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
    row_idx = np.arange(Npop)[:, None]

    T = 1
    while T <= Max_it:
        theta = math.pi / 2 * T / Max_it
        tEO = (Max_it - T) / Max_it * math.cos(theta)
        if nD > 5:
            GP_t = 0.5
        else:
            GP_t = gp_min + 0.5 * (gp_max - gp_min) * (
                1.0 + math.cos(math.pi * (T - 1) / max(Max_it - 1, 1))
            )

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
        else:  # exploitation of starfish
            df = rng.randperm(Npop, 5)
            dm[0, :] = xposbest - Xpos[df[0], :]
            dm[1, :] = xposbest - Xpos[df[1], :]
            dm[2, :] = xposbest - Xpos[df[2], :]
            dm[3, :] = xposbest - Xpos[df[3], :]
            dm[4, :] = xposbest - Xpos[df[4], :]

            thetas_arm = math.pi * np.linalg.norm(dm, axis=1) / diag_span
            arm_fits = Fitness[df]
            fit_span = max(float(np.max(arm_fits) - fvalbest), 1e-12)
            phis_arm = math.pi * (arm_fits - fvalbest) / fit_span
            z_arm = simulate_5qubit_circuit(
                thetas_arm, phis_arm, use_entanglement=use_entanglement
            )
            raw_w = 1.0 + z_arm + 1e-6
            w_arm = raw_w / np.sum(raw_w)
            D_quantum = np.sum(w_arm[:, None] * dm, axis=0)

            if enable_tunneling:
                Mbest = np.mean(Xpos, axis=0)
                X_quantum = np.sum(w_arm[:, None] * Xpos[df, :], axis=0)
                guide = 0.5 * xposbest + 0.5 * X_quantum
                beta = 0.70 - 0.40 * (T / Max_it)

            for i in range(Npop):
                if i == Npop - 1:
                    newX[i, :] = math.exp(-T * Npop / Max_it) * Xpos[i, :]
                elif not enable_tunneling:
                    r1 = rng.rand()
                    r2 = rng.rand()
                    kp0 = int(rng.randperm(5, 1)[0])
                    newX[i, :] = Xpos[i, :] + r1 * dm[kp0, :] + r2 * D_quantum
                else:
                    mode_r = rng.rand()
                    if mode_r < 0.70:
                        r1 = rng.rand()
                        r2 = rng.rand()
                        kp0 = int(rng.randperm(5, 1)[0])
                        newX[i, :] = Xpos[i, :] + r1 * dm[kp0, :] + r2 * D_quantum
                    else:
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
                        tunnel_pos = (
                            P_i
                            + signs * beta * np.abs(Mbest - Xpos[i, :]) * np.log(1.0 / u)
                        )
                        cand[mask] = tunnel_pos[mask]
                        newX[i, :] = cand
                newX[i, :] = _clip(newX[i, :], lb, ub)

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


def QSFOA_V5a(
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
    """Run Pure Gate-Based 5-Qubit SFOA (NO QPSO tunneling)."""
    return _run_qsfoa_v5_variant(
        Npop,
        Max_it,
        lb,
        ub,
        nD,
        fobj,
        rng=rng,
        use_entanglement=use_entanglement,
        gp_max=gp_max,
        gp_min=gp_min,
        enable_tunneling=False,
    )


def QSFOA_V5b(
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
    """Run Pure 5-Qubit + Personal-Anchored Subspace Quantum Tunneling SFOA."""
    return _run_qsfoa_v5_variant(
        Npop,
        Max_it,
        lb,
        ub,
        nD,
        fobj,
        rng=rng,
        use_entanglement=use_entanglement,
        gp_max=gp_max,
        gp_min=gp_min,
        enable_tunneling=True,
    )
