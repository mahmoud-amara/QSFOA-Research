"""
Exact vectorized 5-qubit Parameterized Quantum Circuit (PQC) simulator and MATLAB array helpers.

Extracted verbatim from QSFOA_V5.py so active Q-SFOA modules stay decoupled from archived variants.
Circuit: |00000> -> H^{tensor 5} -> Ry(theta_k) -> Ring CNOT (0->1->2->3->4->0) -> Rx(phi_k) -> <Z_k>.
"""

import math

import numpy as np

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
