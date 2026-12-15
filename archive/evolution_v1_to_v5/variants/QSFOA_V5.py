"""
Quantum-enhanced Starfish Optimization Algorithm - Variant V5 (QSFOA_V5)

Implements Full-Dimensional Quantum-Entangled & Tunneling SFOA:
- Phase threshold & Exploration: Identical to QSFOA_V4 (dimension-aware GP_t:
  0.5 for nD > 5 with 5-qubit diversity-enhanced exploration; cosine-annealed
  0.70 -> 0.30 for nD <= 5 with classical unidimensional exploration).
- Exploitation: Full-dimensional 5-arm quantum entanglement consensus (via the
  5-qubit H -> Ry -> Ring CNOT -> Rx circuit) paired with quantum delta-potential-well
  tunneling around the entangled attractor, while keeping SFOA's exact Regeneration
  on the last agent (i == Npop - 1).
"""

import math

import numpy as np

from sfoa_rng import MatlabRNG

# Precompute 5-qubit basis constants (MSB-first ordering matching PennyLane default.qubit)
_BASIS_IDX = np.arange(32, dtype=np.int64)
_Q0 = (_BASIS_IDX >> 4) & 1
_Q1 = (_BASIS_IDX >> 3) & 1
_Q2 = (_BASIS_IDX >> 2) & 1
_Q3 = (_BASIS_IDX >> 1) & 1
_Q4 = _BASIS_IDX & 1

# Ring CNOT gates in exact order: (0->1), (1->2), (2->3), (3->4), (4->0)
_Q1 = _Q1 ^ _Q0
_Q2 = _Q2 ^ _Q1
_Q3 = _Q3 ^ _Q2
_Q4 = _Q4 ^ _Q3
_Q0 = _Q0 ^ _Q4

_RING_CNOT_OUT = (_Q0 << 4) | (_Q1 << 3) | (_Q2 << 2) | (_Q3 << 1) | _Q4
_RING_CNOT_INV_PERM = np.argsort(_RING_CNOT_OUT)
_Z_SIGNS = np.array(
    [1.0 - 2.0 * ((_BASIS_IDX >> (4 - k)) & 1) for k in range(5)],
    dtype=np.float64,
)


def simulate_5qubit_circuit(thetas, phis, use_entanglement=True):
    """Simulate the 5-qubit H -> Ry(thetas) -> (Ring CNOT) -> Rx(phis) circuit and return <Z_0..4>.

    Supports 1D shape (5,) or batched 2D shape (B, 5).
    """
    thetas = np.asarray(thetas, dtype=np.float64)
    phis = np.asarray(phis, dtype=np.float64)
    single = thetas.ndim == 1
    if single:
        thetas = thetas[None, :]
        phis = phis[None, :]

    batch_size = thetas.shape[0]
    # Ry(theta_k) H |0> = [cos(theta_k/2 + pi/4), sin(theta_k/2 + pi/4)]^T
    ang = 0.5 * thetas + (math.pi / 4.0)
    c = np.cos(ang)
    s = np.sin(ang)

    psi = np.stack([c[:, 0], s[:, 0]], axis=1)
    for k in range(1, 5):
        qk = np.stack([c[:, k], s[:, k]], axis=1)
        psi = (psi[:, :, None] * qk[:, None, :]).reshape(batch_size, -1)

    if use_entanglement:
        psi = psi[:, _RING_CNOT_INV_PERM]

    # After H -> Ry -> CNOT, psi is purely real, so <psi|Y_k|psi> = 0 and
    # <psi|Rx^dag(phi_k) Z_k Rx(phi_k)|psi> = cos(phi_k) * <psi|Z_k|psi>.
    probs = psi * psi
    z_exp = (probs @ _Z_SIGNS.T) * np.cos(phis)
    return z_exp[0] if single else z_exp


def verify_simulator_against_pennylane(tol=1e-10):
    """Verify the vectorized 32-element simulator against convergence limits and PennyLane."""
    test_rng = np.random.default_rng(12345)
    zeros = np.zeros(5, dtype=np.float64)
    for ent in (True, False):
        ph = test_rng.uniform(-math.pi, math.pi, size=5)
        z_zero = simulate_5qubit_circuit(zeros, ph, use_entanglement=ent)
        max_zero = float(np.max(np.abs(z_zero)))
        if max_zero >= 1e-12:
            raise AssertionError(
                f"Zero-theta convergence limit violated (ent={ent}): max_err={max_zero:.3e}"
            )

    try:
        import pennylane as qml
    except ImportError:
        return False

    dev = qml.device("default.qubit", wires=5)

    @qml.qnode(dev)
    def _pl_circuit(thetas, phis, use_entanglement=True):
        for k in range(5):
            qml.Hadamard(wires=k)
        for k in range(5):
            qml.RY(thetas[k], wires=k)
        if use_entanglement:
            for k in range(5):
                qml.CNOT(wires=[k, (k + 1) % 5])
        for k in range(5):
            qml.RX(phis[k], wires=k)
        return [qml.expval(qml.PauliZ(k)) for k in range(5)]

    for ent in (True, False):
        for _ in range(5):
            th = test_rng.uniform(-math.pi, math.pi, size=5)
            ph = test_rng.uniform(-math.pi, math.pi, size=5)
            ref = np.asarray(_pl_circuit(th, ph, use_entanglement=ent), dtype=np.float64)
            got = simulate_5qubit_circuit(th, ph, use_entanglement=ent)
            max_err = float(np.max(np.abs(ref - got)))
            if max_err >= tol:
                raise AssertionError(
                    f"5-qubit simulator mismatch vs PennyLane (ent={ent}): max_err={max_err:.3e}"
                )
    return True


verify_simulator_against_pennylane()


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


def QSFOA_V5(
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
    """Run Full-Dimensional Quantum-Entangled & Tunneling SFOA (V5)."""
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
        else:  # exploitation of starfish (Full-Dimensional Quantum Preying + Tunneling)
            df = rng.randperm(Npop, 5)
            dm[0, :] = xposbest - Xpos[df[0], :]
            dm[1, :] = xposbest - Xpos[df[1], :]
            dm[2, :] = xposbest - Xpos[df[2], :]
            dm[3, :] = xposbest - Xpos[df[3], :]
            dm[4, :] = xposbest - Xpos[df[4], :]

            Mbest = np.mean(Xpos, axis=0)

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
            X_quantum = np.sum(w_arm[:, None] * Xpos[df, :], axis=0)

            beta = 1.0 - 0.5 * (T / Max_it)

            for i in range(Npop):
                if i == Npop - 1:
                    newX[i, :] = math.exp(-T * Npop / Max_it) * Xpos[i, :]
                else:
                    mode_r = rng.rand()
                    if mode_r < 0.5:
                        r1 = rng.rand()
                        r2 = rng.rand()
                        kp0 = int(rng.randperm(5, 1)[0])
                        newX[i, :] = Xpos[i, :] + r1 * dm[kp0, :] + r2 * D_quantum
                    else:
                        phi = rng.rand(1, nD).ravel()
                        u = np.clip(rng.rand(1, nD).ravel(), 1e-12, 1.0)
                        sign_u = rng.rand(1, nD).ravel()
                        P_i = phi * xposbest + (1.0 - phi) * X_quantum
                        signs = np.where(sign_u < 0.5, 1.0, -1.0)
                        newX[i, :] = P_i + signs * beta * np.abs(Mbest - Xpos[i, :]) * np.log(1.0 / u)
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
