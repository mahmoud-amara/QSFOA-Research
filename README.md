# Quantum-Assisted Starfish Optimization Algorithm (Q-SFOA) — Research Repository

Systematic experimental study improving the **Starfish Optimization Algorithm (SFOA)** (Zhong et al., *Neural Computing and Applications*, 2025, 37: 3641–3683) across the complete 62-function suite (`24 Classical + 29 CEC 2017 + 9/12 CEC 2022`), scalability tests (`D = 100`), and a 5-variant Component Ablation Study (`D = 30`) using exact deterministic seeds (`MatlabRNG`) and the official default budget (`Npop = 50`, `Max_it = 2000`).

---

## Repository Branch & Checkpoint Structure

- **`main`**: Holds only the unmodified official SFOA Python port (`SFOA.py`, `Get_Functions_details.py`, `mainSFOA.py`, `sfoa_rng.py`, `SFOA_Python_Files_Guide.pdf`, `test_equivalence/`).
- **`exp/qsfoa-v1-to-v4`**: Contains `V1`–`V4` variants, 10-run architecture selection benchmarks, `V4` 30-run (`D = 30`) and `D = 100` benchmarks, raw `.npz` data, and baseline documentation.
- **`exp/qsfoa-v5-pub`**: Builds on `exp/qsfoa-v1-to-v4` with full-dimensional `V5`, diagnostic ablations (`V5a`, `V5b`), final locked architecture **`QSFOA_V5c`**, Phase 1 Classical benchmarks (`D = Standard` & `D = 100`), Phase 2A/2B official C++ CEC 2017 (`D = 10, 30`) & CEC 2022 (`D = 10, 20`) validations, Phase 3A 5-variant Component Ablation Study (`D = 30`), and the 17-slide supervisor presentation deck.

### Git Checkpoints (Revert Guide)

| Tag | Branch | Description |
|---|---|---|
| `checkpoint/official-sfoa` | `main` | Unmodified official SFOA Python port |
| `checkpoint/step0-baseline` | `exp/qsfoa-v1-to-v4` | Classical SFOA baseline (`run_baseline.py`, 10 runs, `F1`–`F24`) |
| `checkpoint/step1-v1` | `exp/qsfoa-v1-to-v4` | `QSFOA_V1`: 5-qubit ring-entangled exploration (`3W / 18T / 3L` vs Baseline) |
| `checkpoint/step2-v2` | `exp/qsfoa-v1-to-v4` | `QSFOA_V2`: Diversity-enhanced 5-qubit exploration (`7W / 17T / 0L` vs Baseline) |
| `checkpoint/step3-v3` | `exp/qsfoa-v1-to-v4` | `QSFOA_V3`: `V2` + global cosine-annealed `GP` `0.70 -> 0.30` (`6W / 14T / 4L`) |
| `checkpoint/step4-v4` | `exp/qsfoa-v1-to-v4` | `QSFOA_V4`: Dimension-Aware Q-SFOA + `V1`–`V4` master table (`10W / 14T / 0L`) |
| `checkpoint/step5-pub30-d100` | `exp/qsfoa-v1-to-v4` | `V4` 30-run parallel validation (`D = 30`) and `D = 100` scalability test |
| `checkpoint/step6-docs` | `exp/qsfoa-v1-to-v4` | `V1`–`V4` experiment documentation and checkpoint index (`README.md`) |
| `checkpoint/step7-v5` | `exp/qsfoa-v5-pub` | `QSFOA_V5`: Full-dimensional 5-qubit arm entanglement + QPSO tunneling (`D=30` / `D=100` quick test) |
| `checkpoint/step8-v5ab` | `exp/qsfoa-v5-pub` | `V5a`/`V5b` diagnostic: isolated pure 5-qubit preying vs personal-anchored subspace tunneling (`V5b` `5+/0-` at `D=30`) |
| `checkpoint/step9-v5c` | `exp/qsfoa-v5-pub` | `QSFOA_V5c`: Locked final Q-SFOA reverting 70% preying to two-arm update (`5+/0-` at `D=30`, `3+/0-` at `D=100`) |
| `checkpoint/step10-pub-phase1-v5c` | `exp/qsfoa-v5-pub` | Phase 1 30-run publication validation of `QSFOA_V5c` at `D = Standard` (`5+/0-`, `p=1.86e-9`) & `D = 100` (`5+/0-`, `p<0.01`) |
| `checkpoint/step11-docs-v5c` | `exp/qsfoa-v5-pub` | Updated documentation covering `V5`–`V5c` and Phase 1 publication results |
| `checkpoint/step12-supervisor-deck` | `exp/qsfoa-v5-pub` | 17-slide supervisor research progress presentation deck (`QSFOA_Research_Progress_Supervisor_Deck.pptx`) and figure generator |
| `checkpoint/step13-pub-phase2-cec2017` | `exp/qsfoa-v5-pub` | Phase 2A Official CEC 2017 C++ wrapper (`116/116` verified) & 30-run validation at `D = 10` (`9+/1-`) and `D = 30` (`25+/0-`) |
| `checkpoint/step14-pub-phase2-cec2022` | `exp/qsfoa-v5-pub` | Phase 2B Official CEC 2022 C++ wrapper (`24/24` verified) & 30-run validation at `D = 10` (`4+/2-`) and `D = 20` (`5+/1-`) |
| `checkpoint/step15-pub-phase3a-ablation` | `exp/qsfoa-v5-pub` | Phase 3A 5-variant Component Ablation Study (`D = 30`, `16` funcs, `30` runs; Friedman `chi2 = 41.35`, `p = 2.27e-8`) |
| `checkpoint/step16-docs-cec-ablation` | `exp/qsfoa-v5-pub` | Updated documentation covering CEC 2017/2022 benchmarks, Phase 3A ablation results, and checkpoints |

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

## Algorithmic Progression (`V1` → `V5c`)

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
   - **Finding**: Combined `V2`'s 7 high-dimensional wins and `V3`'s 3 low-dimensional wins for **10 Wins / 14 Ties / 0 Losses** on the 10-run benchmark, and **7 Wins / 14 Ties / 3 Losses** on 30 runs (`D=30`), though updating only 5 coordinates inside `nD > 5` Exploration diluted statistical separation at `D = 30` and `D = 100` (`0 (+)` at `p < 0.05`).
6. **`QSFOA_V5` (`QSFOA_V5.py`) — Full-Dimensional Quantum-Entangled & Tunneling SFOA**:
   - Extends the 5-qubit ring-entangled circuit into **Exploitation** (`else:` branch, updating all `nD` dimensions) by encoding the 5 arm distances `||dm[k]||` in `R_y` and fitness gaps in `R_x`, yielding entangled consensus `D_quantum` / `X_quantum`, paired with 50/50 Quantum Preying vs. full-vector Delta-Potential-Well Tunneling (`beta: 1.0 -> 0.5`).
   - **Finding**: Broke the significance barrier (`p = 0.0059` on `F6` at `D=30`; `F6, F7, F12` `p < 0.05` at `D=100`), but full-vector tunneling around `xposbest`/`X_quantum` caused variance explosions on `F10` and `F18`.
7. **Diagnostic Variants `QSFOA_V5a` & `QSFOA_V5b` (`QSFOA_V5_variants.py`)**:
   - **`QSFOA_V5a`**: Pure gate-based 5-qubit SFOA (uses `r1 * dm[kp0] + r2 * D_quantum` with no tunneling) — scored `0 (+) / 3 (-)` at both `D=30` and `D=100`, proving `D_quantum` in Preying reduced diversity.
   - **`QSFOA_V5b`**: 70% Quantum 5-Arm Preying + 30% **Personal-Anchored Subspace Quantum Tunneling** (`guide = 0.5 * xposbest + 0.5 * X_quantum`, `P_i = phi * Xpos[i] + (1 - phi) * guide`, subspace mask `p_mask = min(1.0, 5.0 / nD)`, `beta: 0.70 -> 0.30`). Eliminated all significant losses (`5 (+) / 0 (-)` at `D=30`, `p = 1.953e-03`; `1 (+) / 0 (-)` at `D=100`).
8. **`QSFOA_V5c` (`QSFOA_V5c.py`) — Final Locked Q-SFOA Architecture**:
   - Surgical refinement of `QSFOA_V5b`: keeps `V4`'s Dimension-Aware `GP_t` and `nD > 5` 5-qubit diversity-enhanced Exploration, SFOA's exact Regeneration (`i == Npop - 1`), and the 30% Personal-Anchored Subspace Quantum Tunneling guided by the 5-qubit arm circuit (`X_quantum`), while reverting the 70% Preying branch back to SFOA's original two-arm update (`r1 * dm[kp[0]] + r2 * dm[kp[1]]`).
   - **Finding**: Eliminated `V5a`/`V5b`'s preying diversity penalty, beating `V5b` significantly on `3` functions at `D=30` and `4` functions at `D=100` (`0` losses vs `V5b`), and achieving `5 (+) / 0 (-)` against Baseline at `D=30` and `3 (+) / 0 (-)` at `D=100` in 10-run diagnostics.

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

### 4. Phase 1 Publication-Grade Validation (`QSFOA_V5c` vs Classical `SFOA`, `30` Independent Runs, Seeds `0..29`)

Executed in parallel (`19` workers, combined wall-clock `648.566 s` / `10.81 min`) via `run_pub_final_v5c.py`. Bit-for-bit verified (`0.0` diff on all shared Baseline and 10-run `V5c` seeds).

- **Part A — Standard Dimensions (`F1`–`F24`, `8.16 min`, `pub_final_30runs_d30_v5c.csv` / `_raw.npz`)**:
  - **Overall Mean W/T/L (`tol = 1e-15`)**: **8 Win / 14 Tie / 2 Loss** (`Wins: F6, F7, F8, F12, F17, F18, F20, F22`; `Losses: F10, F21`).
  - **Wilcoxon (`+ / = / -`) at BOTH `alpha = 0.05` and `alpha = 0.01`**: **5 (+) / 19 (=) / 0 (-)**
    - All 5 significant wins (`F6, F7, F12, F17, F18`) beat Baseline on **all 30/30 seeds (`p = 1.863e-09`)**:
      - `F6`: `21.858` -> `18.926` | `F7`: `1.995e-05` -> `9.134e-07` | `F12`: `-1074.4` -> `-1168.4`
      - `F17`: `9.075e-07` -> `2.712e-08` | `F18`: `2.250e-03` -> `5.899e-07` (~3814× reduction)
    - Low-dimensional stability: `F20` `Std` `2.323e-04` -> `4.393e-14`; `F22` `Std` `9.224e-01` -> `2.138e-15`. Zero-optimum benchmarks (`F1`–`F5, F9, F11, F13, F15`) stay at `0.0000e+00`.
- **Part B — High-Dimensional Scalability (`D = 100`, `9` Functions, `2.63 min`, `pub_final_30runs_d100_v5c.csv` / `_raw.npz`)**:
  - **Overall Mean W/T/L (`tol = 1e-15`)**: **6 Win / 2 Tie / 1 Loss** (`Wins: F6, F7, F10, F12, F17, F18`; `Ties: F1, F13` at `0.0000e+00`; `Loss: F8`, `p = 1.000`).
  - **Wilcoxon (`+ / = / -`) at BOTH `alpha = 0.05` and `alpha = 0.01`**: **5 (+) / 4 (=) / 0 (-)**
    - `F6` (`97.137` -> `96.591`, `p = 2.020e-03`), `F7` (`1.855` -> `1.110`, `p = 2.349e-06`), `F12` (`-3256.7` -> `-3346.0`, `p = 3.239e-06`), `F17` (`2.886e-02` -> `2.232e-02`, `p = 4.032e-03`), `F18` (`4.284` -> `0.796`, `p = 1.863e-09`, 30/30 seeds).

### 5. Phase 2A — Official CEC 2017 Validation (`29` Functions `F1, F3–F30`, `30` Runs)

Powered by an untouched P. N. Suganthan CEC 2017 C++ shared library (`cec17_api.cpp` + `cec2017_wrapper.py`, verified `116/116` exact optimum checks with `max_err = 1.091e-10`). Executed in parallel (`19` workers, combined `14.68 min`) via `run_pub_cec2017_v5c.py`.

- **Part A — `D = 10` (`pub_cec2017_d10_v5c.csv` / `_raw.npz`)**:
  - **Mean W/T/L (`tol = 1e-8`)**: **15 Win / 3 Tie / 11 Loss**
  - **Wilcoxon (`+ / = / -`)**: **9 (+) / 19 (=) / 1 (-)** at `alpha = 0.05`; **7 (+) / 21 (=) / 1 (-)** at `alpha = 0.01`.
- **Part B — `D = 30` (`pub_cec2017_d30_v5c.csv` / `_raw.npz`)**:
  - **Mean W/T/L (`tol = 1e-8`)**: **29 Win / 0 Tie / 0 Loss** (clean sweep of all 29 functions).
  - **Wilcoxon (`+ / = / -`)**: **25 (+) / 4 (=) / 0 (-)** at `alpha = 0.05`; **22 (+) / 7 (=) / 0 (-)** at `alpha = 0.01` (`10/10` Hybrid, `8/10` Composition, `6/7` Multimodal, `1/2` Unimodal).

### 6. Phase 2B — Official CEC 2022 Validation (`12` Functions `F1–F12`, `30` Runs)

Powered by the official P. N. Suganthan CEC 2022 C++ library (`cec22_api.cpp` + `cec2022_wrapper.py`, verified `24/24` exact checks with `max_err = 0.000e+00`). Executed in parallel (`19` workers, combined `7.76 min`) via `run_pub_cec2022_v5c.py`, reporting both the 9-function subset from Zhong et al. (2025) Table 4 and the full 12-function official suite:

- **Part A — `D = 10` (`pub_cec2022_d10_v5c.csv` / `_raw.npz`)**:
  - **SFOA Paper 9-Func Subset**: `4W / 3T / 2L` | Wilcoxon (`alpha = 0.05`): **3 (+) / 4 (=) / 2 (-)**.
  - **Full 12-Func Suite**: `7W / 3T / 2L` | Wilcoxon (`alpha = 0.05`): **4 (+) / 6 (=) / 2 (-)**.
- **Part B — `D = 20` (`pub_cec2022_d20_v5c.csv` / `_raw.npz`)**:
  - **SFOA Paper 9-Func Subset**: `6W / 1T / 2L` | Wilcoxon (`alpha = 0.05` & `0.01`): **3 (+) / 5 (=) / 1 (-)**.
  - **Full 12-Func Suite**: `9W / 1T / 2L` | Wilcoxon (`alpha = 0.05`): **5 (+) / 6 (=) / 1 (-)** (`+: F3, F5, F7, F8, F12`; `-: F1` at `300.00` vs `300.02`).

### 7. Phase 3A — Component Ablation Study (`D = 30`, `16` Functions, `30` Runs)

Compares `Base` (`SFOA`), `PQC_Only`, `NoPQC`, `NoCNOT`, and `Full` (`QSFOA_V5c`) across `6` Classical (`F6, F7, F10, F12, F17, F18`) and `10` CEC 2017 (`F1, F5, F6, F9, F12, F13, F15, F21, F26, F30`) functions (`QSFOA_Ablation.py`, `run_pub_ablation_v5c.py`, `14.76 min`, `0.0` determinism diff against Phase 1 & Phase 2A):

- **Pairwise Wilcoxon (`alpha = 0.05`, Overall `16` funcs)**:
  - `Full` vs `Base`: **15 (+) / 1 (=) / 0 (-)** (`5/1/0` Classical, `10/0/0` CEC 2017)
  - `Full` vs `PQC_Only`: **14 (+) / 2 (=) / 0 (-)** (`5/1/0` Classical, `9/1/0` CEC 2017)
  - `Full` vs `NoPQC`: **4 (+) / 10 (=) / 2 (-)** (`0/4/2` Classical, `4/6/0` CEC 2017)
  - `Full` vs `NoCNOT`: **2 (+) / 13 (=) / 1 (-)** (`1/4/1` Classical, `1/9/0` CEC 2017)
- **Friedman Average Ranks (`1.00 = Best`)**:
  - **CEC 2017 (`10` funcs)**: `Full = 1.5000`, `NoPQC = 2.3000`, `NoCNOT = 2.3000`, `PQC_Only = 4.2000`, `Base = 4.7000`
  - **Combined (`16` funcs)**: `Full = 1.9375`, `NoPQC = 1.9375`, `NoCNOT = 2.3750`, `PQC_Only = 4.2500`, `Base = 4.5000` (`chi2 = 41.3500`, `p = 2.2747e-08`)
- **Runtime Overhead vs `Base` (`480` runs per variant)**: `Base = 6.1717 s` (`+0.00%`), `PQC_Only = 6.2813 s` (`+1.77%`), `NoPQC = 7.2795 s` (`+17.95%`), `NoCNOT = 7.4197 s` (`+20.22%`), `Full = 7.0520 s` (`+14.26%`).

---

## Key Files

- **Core Algorithms**: `SFOA.py` (baseline), `QSFOA_V1.py`, `QSFOA_V2.py`, `QSFOA_V3.py`, `QSFOA_V4.py`, `QSFOA_V5.py`, `QSFOA_V5_variants.py` (`V5a`, `V5b`), `QSFOA_V5c.py` (final proposed), `QSFOA_Ablation.py` (5 ablation variants)
- **Benchmarks & C++ Bridges**: `Get_Functions_details.py`, `sfoa_rng.py`, `mainSFOA.py`, `cec2017_wrapper.py`, `cec2017_official/cec17_api.cpp`, `cec2022_wrapper.py`, `cec2022_official/cec22_api.cpp`, `verify_cec2017.py`, `verify_cec2022.py`
- **Experiment Runners & Presentation**: `run_baseline.py`, `run_v1.py`–`run_v4.py`, `run_pub_30runs.py`, `run_scalability_d100.py`, `run_v5_quick_test.py`, `run_v5ab_compare.py`, `run_v5c_compare.py`, `run_pub_final_v5c.py`, `run_pub_cec2017_v5c.py`, `run_pub_cec2022_v5c.py`, `run_pub_ablation_v5c.py`, `generate_deck_figures.py`, `build_supervisor_deck.py`, `QSFOA_Research_Progress_Supervisor_Deck.pptx`
- **Saved Tables & Raw Data**: `baseline_*`, `v1_*`–`v4_*`, `master_comparison_v1_to_v4.csv`, `pub_30runs_*`, `scalability_d100_*`, `v5_quick_*`, `v5ab_*`, `v5c_*`, `pub_final_30runs_*`, `pub_cec2017_*`, `pub_cec2022_*`, `pub_ablation_d30_v5c*`

---

## Reproducing the Experiments

Requirements: Python 3.9+ with `numpy`, `scipy`, `matplotlib`, `python-pptx`, and optionally `pennylane` (for startup verification of the 5-qubit simulator).

For CEC 2017 and CEC 2022 benchmarks, place the official P. N. Suganthan source trees (`CEC17_fast_pow/input_data/` + `cec17_test_func.cpp` under `cec2017_official/`, and `CEC2022/C-Code/input_data/` + `cec22_test_func.cpp` under `cec2022_official/`) and compile `cec17_api.cpp` into `cec17_official.dll`/`.so` and `cec22_api.cpp` into `cec22_official.dll`/`.so`:

```bash
# Phase 1: Classical suite (30 runs: F1-F24 at D=Standard + 9 funcs at D=100)
python run_pub_final_v5c.py

# Phase 2A & 2B: Official CEC 2017 (D=10, 30) & CEC 2022 (D=10, 20)
python verify_cec2017.py && python run_pub_cec2017_v5c.py
python verify_cec2022.py && python run_pub_cec2022_v5c.py

# Phase 3A: 5-variant Component Ablation Study (D=30, 16 funcs, 30 runs)
python run_pub_ablation_v5c.py

# Regenerate supervisor presentation figures & PPTX deck
python generate_deck_figures.py && python build_supervisor_deck.py
```
