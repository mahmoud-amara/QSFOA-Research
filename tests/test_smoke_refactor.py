"""Pytest smoke, quantum simulator, determinism, and deliverable verification suite."""

from pathlib import Path

import numpy as np

from qsfoa import (
    ABLATION_VARIANTS,
    MatlabRNG,
    QSFOA_V5c,
    SFOA,
    VARIANT_NAMES,
    verify_simulator_against_pennylane,
)
from qsfoa.benchmarks import CEC2017_FUNCS, CEC2022_ALL_FUNCS, Get_Functions_details
from qsfoa.paths import (
    CEC2017_OFFICIAL_DIR,
    CEC2022_OFFICIAL_DIR,
    PAPER_FIGURES_DIR,
    PAPER_TABLES_DIR,
    RESULTS_10ALGOS_DIR,
    RESULTS_ABLATION_DIR,
    RESULTS_CEC2017_DIR,
    RESULTS_CEC2022_DIR,
    RESULTS_CLASSICAL_DIR,
    RESULTS_TABLE8_DIR,
)


def test_package_and_competitor_imports():
    """Verify core qsfoa and 8-competitor imports and signatures resolve cleanly."""
    from competitors import COMPETITOR_SPECS, POA_AVAILABLE, QPSO  # noqa: F401

    assert len(VARIANT_NAMES) == 5
    assert [name for name, _ in ABLATION_VARIANTS] == VARIANT_NAMES
    assert len(COMPETITOR_SPECS) == 8
    assert POA_AVAILABLE is True
    assert len(CEC2017_FUNCS) == 29
    assert len(CEC2022_ALL_FUNCS) == 12


def test_5qubit_simulator_matches_pennylane():
    """Verify vectorized 32-state 5-qubit simulator agrees with PennyLane (< 1e-10)."""
    verified = verify_simulator_against_pennylane(tol=1e-10)
    assert verified is True


def test_bit_exact_determinism_against_archived_seed0():
    """Run SFOA and QSFOA_V5c (seed=0) on F1 & F6 and assert 0.0 diff vs archived NPZ."""
    arch_path = RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c_raw.npz"
    assert arch_path.is_file(), f"Missing archived archive: {arch_path}"

    with np.load(arch_path) as d:
        funcs = [str(f) for f in d["funcs"]]
        base_fit = d["base_fitness"]
        v5c_fit = d["v5c_fitness"]

    for fname in ("F1", "F6"):
        idx = funcs.index(fname)
        rng_b = MatlabRNG(0)
        lb, ub, nD, fobj = Get_Functions_details(fname, rng_b)
        _, fval_b, _ = SFOA(50, 2000, lb, ub, nD, fobj, rng_b)
        assert abs(float(fval_b) - float(base_fit[idx, 0])) == 0.0

        rng_q = MatlabRNG(0)
        lb_q, ub_q, nD_q, fobj_q = Get_Functions_details(fname, rng_q)
        _, fval_q, _ = QSFOA_V5c(50, 2000, lb_q, ub_q, nD_q, fobj_q, rng_q)
        assert abs(float(fval_q) - float(v5c_fit[idx, 0])) == 0.0


def test_tracked_publication_deliverables_exist():
    """Verify consolidated results, C++ bridges, figures, and LaTeX tables exist."""
    assert (CEC2017_OFFICIAL_DIR / "cec17_api.cpp").is_file()
    assert (CEC2022_OFFICIAL_DIR / "cec22_api.cpp").is_file()

    expected_results = [
        RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c_raw.npz",
        RESULTS_CLASSICAL_DIR / "pub_final_30runs_d100_v5c_raw.npz",
        RESULTS_CEC2017_DIR / "pub_cec2017_d10_v5c_raw.npz",
        RESULTS_CEC2017_DIR / "pub_cec2017_d30_v5c_raw.npz",
        RESULTS_CEC2022_DIR / "pub_cec2022_d10_v5c_raw.npz",
        RESULTS_CEC2022_DIR / "pub_cec2022_d20_v5c_raw.npz",
        RESULTS_ABLATION_DIR / "pub_ablation_d30_v5c_raw.npz",
        RESULTS_10ALGOS_DIR / "pub_10algos_master_summary.csv",
        RESULTS_TABLE8_DIR / "pub_table8_scalability_master.csv",
    ]
    for path in expected_results:
        assert Path(path).is_file() and Path(path).stat().st_size > 0, f"Missing/empty: {path}"

    fig_pdfs = list(PAPER_FIGURES_DIR.glob("fig*.pdf"))
    fig_pngs = list(PAPER_FIGURES_DIR.glob("fig*.png"))
    assert len(fig_pdfs) == 8 and len(fig_pngs) == 8
    for p in fig_pdfs + fig_pngs:
        assert p.stat().st_size > 10_000, f"Figure too small: {p}"

    tex_files = list(PAPER_TABLES_DIR.glob("*.tex"))
    assert len(tex_files) == 10
    for t in tex_files:
        assert t.stat().st_size > 500, f"LaTeX file too small: {t}"
