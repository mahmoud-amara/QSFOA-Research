"""Core Quantum-Assisted Starfish Optimization Algorithm (Q-SFOA) package."""

from qsfoa.ablation import (
    ABLATION_VARIANTS,
    QSFOA_V5c_NoCNOT,
    QSFOA_V5c_NoPQC,
    QSFOA_V5c_NoTunnel,
    VARIANT_NAMES,
)
from qsfoa.qsfoa_v5c import QSFOA_V5c
from qsfoa.quantum_circuit import simulate_5qubit_circuit, verify_simulator_against_pennylane
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA

__all__ = [
    "ABLATION_VARIANTS",
    "MatlabRNG",
    "QSFOA_V5c",
    "QSFOA_V5c_NoCNOT",
    "QSFOA_V5c_NoPQC",
    "QSFOA_V5c_NoTunnel",
    "SFOA",
    "VARIANT_NAMES",
    "simulate_5qubit_circuit",
    "verify_simulator_against_pennylane",
]
