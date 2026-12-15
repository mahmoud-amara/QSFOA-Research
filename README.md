# Quantum-Assisted Starfish Optimization Algorithm (`QSFOA_V5c`) — Research Repository

Systematic experimental framework improving the **Starfish Optimization Algorithm (SFOA)** (Zhong et al., *Neural Computing and Applications*, 2025, 37: 3641–3683) into **`QSFOA_V5c`** (Hybrid 5-Qubit Ring-Entangled & Personal-Anchored Subspace Tunneling SFOA).

Evaluated over **106 function–dimension benchmarks × 30 independent runs** at the exact official evaluation budget (`Npop = 50`, `Max_it = 2000`, `MaxFEs = 100,000`), spanning:
- **10-Algorithm SOTA Comparison**: `QSFOA_V5c`, `SFOA`, `WOA`, `HHO`, `MPA`, `L-SHADE`, `QPSO`, `ARDO` (2026), `PAC` (2026), and `POA` (2026) across Classical (`F1–F24`), Official C++ CEC 2017 (`D = 10, 30`), and Official C++ CEC 2022 (`D = 10, 20`).
- **5-Variant Component Ablation Study** (`D = 30`, 16 functions × 30 runs).
- **High-Dimensional Scalability (Table 8, `F1–F18`)** across `D ∈ {30, 100, 500, 1000, 5000}` (`SFOA` vs. `QSFOA_V5c`).
- **IEEE Publication Deliverables**: 7 vector PDF + 300-DPI PNG figures (`paper/figures/`), 9 Overleaf `booktabs` LaTeX tables (`paper/tables/`), and an IEEEtran manuscript starter (`paper/manuscript/`).

---

## Repository Structure

```text
├── pyproject.toml                  # Package configuration & pytest settings
├── requirements.txt                # Python dependencies
├── README.md
├── src/qsfoa/                      # Core Q-SFOA library & benchmark wrappers
│   ├── paths.py                    # Centralized directory constants
│   ├── rng.py                      # Exact MATLAB-compatible MT19937 RNG
│   ├── sfoa.py                     # Unmodified official SFOA baseline port
│   ├── quantum_circuit.py          # Exact vectorized 5-qubit statevector simulator + helpers
│   ├── qsfoa_v5c.py                # Final proposed QSFOA_V5c optimizer
│   ├── ablation.py                 # 5-variant ablation definitions (Base..Full)
│   └── benchmarks/                 # Classical F1-F24 + process-safe C++ CEC 2017 & 2022 wrappers
├── benchmarks/                     # C++ ABI bridges (cec17_api.cpp, cec22_api.cpp) & build guide
├── competitors/                    # Unified 100k-FE budget wrapper + 8 external SOTA optimizers
├── experiments/                    # Verification suites & Phase 1-5 parallel benchmark runners
├── analysis/                       # 10-algorithm statistical synthesis, figure & LaTeX table generators
├── results/                        # Consolidated CSVs and final raw .npz archives
│   ├── classical/                  # Classical D=Standard & D=100 (SFOA vs QSFOA_V5c)
│   ├── cec2017/                    # Official CEC 2017 D=10 & D=30 (SFOA vs QSFOA_V5c)
│   ├── cec2022/                    # Official CEC 2022 D=10 & D=20 (SFOA vs QSFOA_V5c)
│   ├── ablation/                   # 5-variant component ablation (D=30, 16 funcs)
│   ├── comparison_10algos/         # Merged 10-algorithm raw NPZs, per-suite stats & master summary
│   └── scalability_table8/         # Table 8 scalability (D=30, 100, 500, 1000, 5000)
├── paper/                          # IEEE Overleaf deliverables
│   ├── figures/                    # 7 vector PDFs + 7 300-DPI PNGs
│   ├── tables/                     # 9 Overleaf booktabs .tex files
│   └── manuscript/                 # IEEEtran manuscript starter & Overleaf upload checklist
├── docs/                           # Original Python port guide & supervisor progress deck (PPTX)
├── tests/                          # Smoke/determinism pytest suite + Octave/MATLAB equivalence tests
└── archive/evolution_v1_to_v5/     # Frozen V1-V5b iterative research trail & intermediate outputs
```

---

## Key Experimental Results

### 1. Pairwise Validation: `QSFOA_V5c` vs. Classical `SFOA` (`30` Runs, `MaxFEs = 100,000`)

| Benchmark Suite | Dimension | Funcs | Mean `W / T / L` | Wilcoxon (`+/=/ -`, $\alpha=0.05$) | Highlights |
|---|---|---:|---|---|---|
| Classical (`F1–F24`) | Std (`D=30` / fixed) | 24 | `8 / 14 / 2` | **`5 / 19 / 0`** | `F6, F7, F12, F17, F18` all `p = 1.86e-9` (30/30 seeds); `0.0` preserved on `F1–F5, F9, F11, F13, F15` |
| Classical Subset | `D = 100` | 9 | `6 / 2 / 1` | **`5 / 4 / 0`** | `F6, F7, F12, F17, F18` all `p < 0.01`; `F18` mean `4.28 -> 0.80` |
| Official CEC 2017 | `D = 10` | 29 | `15 / 3 / 11` | **`9 / 19 / 1`** | Direct match to Table 3/6 of Zhong et al. (2025) |
| Official CEC 2017 | `D = 30` | 29 | **`29 / 0 / 0`** | **`25 / 4 / 0`** | Clean 29/29 Mean sweep (`10/10` Hybrid, `8/10` Composition, `6/7` Multimodal) |
| Official CEC 2022 | `D = 10` (Paper 9 / Full 12) | 9 / 12 | `4/3/2` / `7/3/2` | `3/4/2` / **`4 / 6 / 2`** | Dual reporting for Table 4 subset + full CEC 2022 suite |
| Official CEC 2022 | `D = 20` (Paper 9 / Full 12) | 9 / 12 | `6/1/2` / `9/1/2` | `3/5/1` / **`5 / 6 / 1`** | Wins on `F3, F5, F7, F8, F12`; `F1` `300.00` vs `300.02` |

### 2. 10-Algorithm Tie-Aware Friedman Ranks (`1.00 = Best`, `tol = 1e-8`)

| Reporting View | `N` | `QSFOA_V5c` | `SFOA` | `L-SHADE` | `MPA` | `ARDO` | `QPSO` | `PAC` | `HHO` | `POA` | `WOA` | Friedman $\chi^2$ ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Exact SFOA Suite (`24 + 29 + 9`) | 62 | **3.7661 (#3)** | 4.5323 | 3.0403 | 3.5403 | 4.8468 | 6.2419 | 5.7581 | 7.4032 | 7.3145 | 8.5565 | `237.04` (`5.41e-46`) |
| High-Complexity Suite (`D=30/20`) | 65 | **4.0308 (#3)** | 5.6462 | 2.4692 | 3.6000 | 4.0538 | 5.6077 | 5.7462 | 7.1385 | 8.2077 | 8.5000 | `283.29` (`9.10e-56`) |
| CEC 2017 (`D = 30`) | 29 | **4.0000 (#4)** | 5.9310 | 1.2759 | 3.0000 | 2.9310 | 4.9310 | 6.7586 | 8.5172 | 8.1379 | 9.5172 | `212.71` (`7.11e-41`) |
| CEC 2022 (`D = 20`) | 12 | **4.0000 (#4)** | 5.7500 | 1.9583 | 3.2500 | 2.7917 | 4.6667 | 7.0833 | 8.5000 | 7.5833 | 9.4167 | `78.24` (`3.61e-13`) |

*(Pairwise Wilcoxon `QSFOA_V5c` vs. `QPSO` at $\alpha=0.05$: **`40/16/6`** on Exact SFOA Suite and **`34/18/13`** on High-Complexity Suite. Compared to `L-SHADE` and `ARDO` on CEC 2017 `D=30`, `QSFOA_V5c` runs `2.2×` faster per run (`5.275 s` vs `11.810 s` and `10.802 s`).)*

### 3. Phase 3A — 5-Variant Component Ablation (`D = 30`, `16` Funcs, `30` Runs)

| Variant | Classical Rank (6) | CEC 2017 Rank (10) | Combined Rank (16) | Wilcoxon vs `Full` (`+/=/ -`) | Avg Runtime (s) | Overhead vs `Base` |
|---|---:|---:|---:|---|---:|---:|
| **`Full` (`QSFOA_V5c`)** | 2.6667 | **1.5000** | **1.9375** | --- | 7.052 | `+14.26%` |
| `NoPQC` | **1.3333** | 2.3000 | 1.9375 | `4 / 10 / 2` (`4/6/0` CEC17) | 7.280 | `+17.95%` |
| `NoCNOT` | 2.5000 | 2.3000 | 2.3750 | `2 / 13 / 1` | 7.420 | `+20.22%` |
| `PQC_Only` | 4.3333 | 4.2000 | 4.2500 | `14 / 2 / 0` | 6.281 | `+1.77%` |
| `Base` (`SFOA`) | 4.1667 | 4.7000 | 4.5000 | `15 / 1 / 0` | **6.172** | `0.00%` |

*(Friedman $\chi^2 = 41.3500$, $p = 2.2747 \times 10^{-8}$.)*

### 4. Phase 5 — High-Dimensional Scalability (Table 8, `F1–F18`, `SFOA` vs. `QSFOA_V5c`)

| Dimension | Mean `W / T / L` | Wilcoxon (`+/=/ -`, $\alpha=0.05$) | `SFOA` Avg Time (s) | `QSFOA_V5c` Avg Time (s) | Overhead |
|---:|---|---|---:|---:|---:|
| `D = 30` | `6 / 11 / 1` | **`5 / 13 / 0`** | 5.499 | 6.136 | `+11.60%` |
| `D = 100` | `6 / 11 / 1` | **`5 / 13 / 0`** | 7.768 | 8.530 | `+9.80%` |
| `D = 500` | `7 / 11 / 0` | **`6 / 12 / 0`** | 13.672 | 14.384 | `+5.21%` |
| `D = 1000` | `7 / 11 / 0` | **`6 / 12 / 0`** | 10.524 | 12.220 | `+16.12%` |
| `D = 5000` | `6 / 11 / 1` | **`6 / 12 / 0`** | 20.089 | 27.306 | `+35.93%` |

*(Zero significant losses across all 90 comparisons; `F6, F7, F10, F12, F17, F18` are all significantly better `+` at `D = 500, 1000, 5000`.)*

---

## Quickstart & Reproduction

Requires Python 3.10+ (`pip install -r requirements.txt`). Every script includes a `src/` path bootstrap so all commands work directly from the repository root without an editable install:

```bash
# 1. Run smoke, PennyLane 5-qubit fidelity, bit-exact determinism & deliverable checks
python -m pytest tests/test_smoke_refactor.py -v

# 2. Regenerate all 10-algorithm stats, 7 IEEE PDF/PNG figures & 9 Overleaf LaTeX tables
python analysis/analyze_10algos.py
python analysis/generate_paper_figures.py
python analysis/generate_paper_tables.py

# 3. Verify compiled CEC 2017 / CEC 2022 native C++ libraries & all 8 external competitors
#    (See benchmarks/README.md to build cec17_official / cec22_official on a fresh clone)
python experiments/verify_cec2017.py
python experiments/verify_cec2022.py
python experiments/verify_competitors.py

# 4. Full benchmark runners (30 independent runs each, ProcessPoolExecutor)
python experiments/run_pub_classical.py
python experiments/run_pub_cec2017.py
python experiments/run_pub_cec2022.py
python experiments/run_pub_ablation.py
python experiments/run_pub_competitors.py
python experiments/run_pub_qpso.py
python experiments/run_pub_table8_scalability.py
```

---

## Git Checkpoints & Tags

| Tag | Milestone |
|---|---|
| `checkpoint/official-sfoa` | Unmodified official SFOA Python port (`main` baseline) |
| `checkpoint/step0-baseline` .. `step6-docs` | `V1`–`V4` iterative development (`exp/qsfoa-v1-to-v4`) |
| `checkpoint/step7-v5` .. `step11-docs-v5c` | `V5`, `V5a`/`V5b`, locked `QSFOA_V5c` & Phase 1 Classical (`D=30, 100`) |
| `checkpoint/step12-supervisor-deck` | 17-slide supervisor progress presentation deck |
| `checkpoint/step13-pub-phase2-cec2017` | Official CEC 2017 C++ wrapper & 30-run validation (`D=10, 30`) |
| `checkpoint/step14-pub-phase2-cec2022` | Official CEC 2022 C++ wrapper & 30-run validation (`D=10, 20`) |
| `checkpoint/step15-pub-phase3a-ablation` | 5-variant Component Ablation Study (`D=30`, 16 funcs) |
| `checkpoint/step16-docs-cec-ablation` | Documentation covering CEC 2017/2022 & Ablation |
| `checkpoint/step17-phase4-to-6` | Pre-refactor snapshot of Phase 4 (10-algo SOTA), Phase 5 (Table 8 `D=30..5000`), IEEE figures & LaTeX tables |
| **`v1.0-pre-manuscript`** | Clean modular refactor merged into `main` prior to IEEE manuscript drafting |
