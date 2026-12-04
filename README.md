# Quantum-Assisted Starfish Optimization Algorithm (Q-SFOA) — Research Repository

Systematic experimental study improving the **Starfish Optimization Algorithm (SFOA)** (Zhong et al., *Neural Computing and Applications*, 2025, 37: 3641–3683) across the 24 standard benchmark functions (`F1`–`F24`) using exact deterministic seeds (`MatlabRNG`) and the official default budget (`Npop = 50`, `Max_it = 2000`).

---

## Repository Branch & Checkpoint Structure

- **`main`**: Holds only the unmodified official SFOA Python port (`SFOA.py`, `Get_Functions_details.py`, `mainSFOA.py`, `sfoa_rng.py`, `SFOA_Python_Files_Guide.pdf`, `test_equivalence/`).
- **`exp/qsfoa-v1-to-v4`**: Contains all experimental variants (`V1`–`V4`), 10-run architecture selection benchmarks, 30-run publication validation (`D = 30`), `D = 100` scalability test, raw `.npz` convergence/fitness data, and documentation.

### Git Checkpoints (Revert Guide)

| Tag | Branch | Description |
|---|---|---|
| `checkpoint/official-sfoa` | `main` | Unmodified official SFOA Python port |
| `checkpoint/step0-baseline` | `exp/qsfoa-v1-to-v4` | Classical SFOA baseline (`run_baseline.py`, 10 runs, `F1`–`F24`) |
| `checkpoint/step1-v1` | `exp/qsfoa-v1-to-v4` | `QSFOA_V1`: 5-qubit ring-entangled exploration (`3W / 18T / 3L` vs Baseline) |
| `checkpoint/step2-v2` | `exp/qsfoa-v1-to-v4` | `QSFOA_V2`: Diversity-enhanced 5-qubit exploration (`7W / 17T / 0L` vs Baseline) |
| `checkpoint/step3-v3` | `exp/qsfoa-v1-to-v4` | `QSFOA_V3`: `V2` + global cosine-annealed `GP` `0.70 -> 0.30` (`6W / 14T / 4L`) |
| `checkpoint/step4-v4` | `exp/qsfoa-v1-to-v4` | `QSFOA_V4`: Dimension-Aware Q-SFOA + `V1`–`V4` master table (`10W / 14T / 0L`) |
| `checkpoint/step5-pub30-d100` | `exp/qsfoa-v1-to-v4` | 30-run parallel validation (`D = 30`) and `D = 100` scalability test |
| `checkpoint/step6-docs` | `exp/qsfoa-v1-to-v4` | Full experiment documentation and checkpoint index (`README.md`) |

To inspect or revert to any checkpoint:

```bash
# Inspect a checkpoint in detached HEAD
git checkout checkpoint/step4-v4

# Create a new branch starting from a checkpoint
git checkout -b exp/from-v2 checkpoint/step2-v2

# Hard-reset your current experimental branch back to a checkpoint
git reset --hard checkpoint/step4-v4
```

---

## Algorithmic Progression (`V1` → `V4`)

All variants preserve the original `SFOA.py` Exploitation (5-arm preying), Regeneration, `nD <= 5` exploration update rule, and boundary handling, and use an exact vectorized 32-element 5-qubit statevector simulator verified against PennyLane `default.qubit` (`< 1e-10` error).

1. **Classical Baseline (`SFOA.py`)**:
   - Unmodified official port (`GP = 0.5`).
2. **`QSFOA_V1` (`QSFOA_V1.py`) — 5-Qubit Entangled Exploration**:
   - Modifies only `nD > 5` exploration.
   - Circuit: `|00000> -> H^{\otimes 5} -> R_y(\theta_k) -> Ring CNOT (0->1->2->3->4->0) -> R_x(pm_k) -> <Z_k>`, where `theta_k = pi * (xposbest[d] - Xpos[i, d]) / (ub[d] - lb[d])`.
   - Step modulation: `q_factor = 1.0 + 0.5 * <Z_k>`.
   - **Finding**: Improved coupled/penalized functions (`F6`, `F17` at `p = 0.0371`, `F18`), but lost on `F7`, `F10`, `F12` due to lack of inter-agent diversity.
3. **`QSFOA_V2` (`QSFOA_V2.py`) — Diversity-Enhanced Quantum Exploration**:
   - Selects two distinct peer starfish `r1, r2 != i` per agent in `nD > 5` exploration.
   - `R_y` encodes peer difference: `theta_k = pi * (Xpos[r1, d] - Xpos[r2, d]) / (ub[d] - lb[d])`.
   - `R_x` encodes best-guided interference: `phi_k = pi * (xposbest[d] - Xpos[i, d]) / (ub[d] - lb[d])`.
   - Guarantees `<Z_k> -> 0` identically as `Xpos[r1] - Xpos[r2] -> 0` (zero late-stage perturbation).
   - Adds decaying quantum peer jump `0.5 * tEO * <Z_k> * (Xpos[r1, d] - Xpos[r2, d])` alongside `q_factor = 1.0 + 0.5 * <Z_k>`.
   - **Finding**: Clean sweep of **7 Wins (`F6, F7, F8, F10, F12, F17, F18`), 17 Ties, 0 Losses** against both Baseline and `V1` (`F18` mean reduced ~74×, `p = 0.0488`).
4. **`QSFOA_V3` (`QSFOA_V3.py`) — `V2` + Global Cosine-Annealed `GP`**:
   - Schedules `GP_t` smoothly from `0.70` down to `0.30` (mean `0.50`) across all dimensions while keeping internal `cos`/`sin` symmetry at `0.5`.
   - **Finding**: Discovered a sharp dimensional split — `GP` annealing solved low-dimensional multimodal functions (`F20, F21, F22`) to near-zero variance (`Std ~ 1e-15` to `1e-19`) and improved `F12`, but over-damped `V2`'s intrinsic quantum self-annealing on `nD > 5` (`F6` at `p = 9.77e-03`, `F10` at `p = 3.71e-02`, `F7`, `F17`).
5. **`QSFOA_V4` (`QSFOA_V4.py`) — Dimension-Aware Q-SFOA**:
   - **`nD > 5` (5-Arm Quantum Regime)**: Fixed `GP = 0.5` + `V2`'s 5-qubit diversity-enhanced entangled exploration.
   - **`nD <= 5` (1-Arm Classical Regime)**: Cosine-annealed `GP_t` (`0.70 -> 0.30`, mean `0.50`) + original 1-arm exploration.
   - **Finding**: Combined `V2`'s 7 high-dimensional wins and `V3`'s 3 low-dimensional wins for **10 Wins / 14 Ties / 0 Losses** on the 10-run benchmark.

---

## Experimental Results Summary

### 1. Architecture Selection Leaderboard (`10` Deterministic Runs, Seeds `0..9`, `Npop = 50`, `Max_it = 2000`)

Source: `master_comparison_v1_to_v4.csv`

| Variant | Wins | Ties | Losses | Sig. Wins (`p < 0.05`) | Sig. Losses (`p < 0.05`) | Avg Run (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V1` (5Q Entangled) | 3 | 18 | 3 | 1 (`F17`) | 0 | 3.502 | 840.44 |
| `V2` (Diversity 5Q) | 7 | 17 | 0 | 1 (`F18`) | 0 | 4.706 | 1129.35 |
| `V3` (`V2` + Global `GP`) | 6 | 14 | 4 | 0 | 2 (`F6`, `F10`) | 4.246 | 1018.95 |
| **`V4` (Dim-Aware Q-SFOA)** | **10** | **14** | **0** | **1 (`F18`)** | **0** | **4.904** | **1177.03** |

### 2. Publication-Grade Validation (`30` Independent Runs, Seeds `0..29`, `F1`–`F24`)

Executed in parallel (`19` workers, wall-clock `497.565 s` / `8.29 min`). Source: `pub_30runs_base_vs_v4.csv` and `pub_30runs_raw_data.npz`.

- **Overall Mean W/T/L (`tol = 1e-15`)**: **7 Win / 14 Tie / 3 Loss**
  - **Wins**: `F8` (`5.808e-04` -> `4.285e-04`), `F10` (`-8.638e+03` -> `-9.163e+03`, `p = 0.0920`), `F17` (`9.075e-07` -> `6.066e-07`), `F18` (`2.250e-03` -> `4.314e-04`), `F20` (`3.685e-04` -> `3.075e-04`, `Std = 1.388e-19`, `p = 0.0974`), `F21` (`Std` reduced from `1.076e-13` to `3.551e-15`), `F22` (`-9.985` -> `-10.153`, `Std = 2.424e-15`).
  - **Losses**: `F6` (`21.858` vs `21.868`, `p = 1.000`), `F7` (`1.995e-05` vs `3.164e-05`, `p = 0.253`), `F12` (`-1074.4` vs `-1068.8`, `p = 0.641`).
  - **Ties**: `F1`–`F5`, `F9`, `F11`, `F13`–`F16`, `F19`, `F23`, `F24`.
- **Wilcoxon Significance (`+ / = / -` at `alpha = 0.05`)**: **0 (+) / 24 (=) / 0 (-)**.

### 3. High-Dimensional Scalability Test (`D = 100`, `30` Independent Runs, Seeds `0..29`)

Executed in parallel (`19` workers, wall-clock `136.886 s` / `2.28 min`) on the 7 non-saturated high-dimensional functions (`F6, F7, F8, F10, F12, F17, F18`). Source: `scalability_d100_base_vs_v4.csv` and `scalability_d100_raw_data.npz`.

- **Overall Mean W/T/L (`tol = 1e-15`)**: **1 Win / 0 Tie / 6 Loss**
  - **Win**: `F10` (`-1.912e+04` -> `-2.015e+04`, `p = 0.4645`).
  - **Losses**: `F6`, `F7`, `F8`, `F12`, `F17`, `F18` (though `QSFOA_V4` achieved better `Best` on `F7, F10, F12, F18` and lower mean runtime on 6 of 7 functions).
- **Wilcoxon Significance (`+ / = / -` at `alpha = 0.05`)**: **0 (+) / 7 (=) / 0 (-)**.

---

## Key Files

- **Core Algorithms**: `SFOA.py` (baseline), `QSFOA_V1.py`, `QSFOA_V2.py`, `QSFOA_V3.py`, `QSFOA_V4.py`
- **Benchmarks & RNG**: `Get_Functions_details.py`, `sfoa_rng.py`, `mainSFOA.py`
- **Experiment Runners**: `run_baseline.py`, `run_v1.py`, `run_v2.py`, `run_v3.py`, `run_v4.py`, `run_pub_30runs.py`, `run_scalability_d100.py`
- **Saved Tables & Raw Data**: `baseline_*`, `v1_*`, `v2_*`, `v3_*`, `v4_*`, `master_comparison_v1_to_v4.csv`, `pub_30runs_*`, `scalability_d100_*`

---

## Reproducing the Experiments

Requirements: Python 3.9+ with `numpy`, `scipy`, and optionally `pennylane` (for startup verification of the 5-qubit simulator).

```bash
# Run 30-run publication validation (D=30, F1-F24, parallel)
python run_pub_30runs.py

# Run D=100 scalability benchmark (30 runs, F6,F7,F8,F10,F12,F17,F18, parallel)
python run_scalability_d100.py
```
