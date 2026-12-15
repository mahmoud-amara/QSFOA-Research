# Historical Architecture Evolution Archive (`V1`–`V5b`)

This directory freezes the intermediate architectural iterations (`QSFOA_V1` through `QSFOA_V5b`), exploratory validation scripts, and diagnostic outputs that motivated the final **`QSFOA_V5c`** design (`src/qsfoa/qsfoa_v5c.py`).

## Subdirectories
- `variants/`: `QSFOA_V1.py`–`QSFOA_V5.py`, `QSFOA_V5_variants.py` (`V5a`, `V5b`).
- `scripts/`: 10-run and initial 30-run/`D=100` scripts (`run_baseline.py`, `run_v1.py`–`run_v4.py`, `run_pub_30runs.py`, `run_scalability_d100.py`, `run_v5_quick_test.py`, `run_v5ab_compare.py`, `run_v5c_compare.py`).
- `results/`: Corresponding CSV and NPZ diagnostic outputs (`master_comparison_v1_to_v4.csv`, `v5ab_d30.csv`, `v5c_d30.csv`, etc.).

> Note: Scripts inside `archive/` use original pre-refactor flat-root imports and are preserved read-only as a historical record (also tagged in Git as `checkpoint/step0-baseline` through `checkpoint/step9-v5c`). Use `src/qsfoa/`, `experiments/`, and `analysis/` for all active work.
