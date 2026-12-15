# Native Official CEC 2017 & CEC 2022 C++ Libraries

To guarantee **100% bit-exact equivalence** with the official P. N. Suganthan MATLAB MEX implementations and fast execution under `ProcessPoolExecutor`, this repository compiles the untouched upstream C++ sources via minimal C ABI bridges (`cec17_api.cpp`, `cec22_api.cpp`).

Upstream vendor trees, `input_data/`, and compiled `.dll`/`.so` binaries are `.gitignore`d to keep the Git repository lightweight.

---

## 1. CEC 2017 (`benchmarks/cec2017_official/`)

1. Fetch Suganthan's official CEC 2017 C++ repository into `benchmarks/cec2017_official/`:
   ```bash
   git clone https://github.com/P-N-Suganthan/CEC2017-BoundContrained benchmarks/cec2017_official/_upstream
   ```
   Ensure `benchmarks/cec2017_official/CEC17_fast_pow/cec17_test_func.cpp` and `CEC17_fast_pow/input_data/` are present (extracting from `codes.rar` / `CEC17_fast_pow.zip` if packed).
2. Compile with MSVC x64 (`vcvars64.bat`) on Windows:
   ```cmd
   cl /O2 /LD /EHsc /D_USE_MATH_DEFINES benchmarks\cec2017_official\cec17_api.cpp /Fe:benchmarks\cec2017_official\cec17_official.dll
   ```
   Or with GCC on Linux/MinGW:
   ```bash
   g++ -O3 -shared -fPIC -D_USE_MATH_DEFINES benchmarks/cec2017_official/cec17_api.cpp -o benchmarks/cec2017_official/cec17_official.so
   ```
3. Verify `116/116` exact optimum checks (`D = 10, 30, 50, 100`):
   ```bash
   python experiments/verify_cec2017.py
   ```

---

## 2. CEC 2022 (`benchmarks/cec2022_official/`)

1. Fetch Suganthan's official CEC 2022 repository:
   ```bash
   git clone https://github.com/P-N-Suganthan/2022-SO-BO benchmarks/cec2022_official/_upstream
   ```
   Ensure `benchmarks/cec2022_official/CEC2022/C-Code/cec22_test_func.cpp` and `input_data/` are present.
2. Compile with MSVC x64 on Windows:
   ```cmd
   cl /O2 /LD /EHsc /D_USE_MATH_DEFINES benchmarks\cec2022_official\cec22_api.cpp /Fe:benchmarks\cec2022_official\cec22_official.dll
   ```
   Or with GCC on Linux/MinGW:
   ```bash
   g++ -O3 -shared -fPIC -D_USE_MATH_DEFINES benchmarks/cec2022_official/cec22_api.cpp -o benchmarks/cec2022_official/cec22_official.so
   ```
3. Verify `24/24` exact optimum checks (`D = 10, 20`):
   ```bash
   python experiments/verify_cec2022.py
   ```

> **Concurrency Note:** Both `cec17_test_func` and `cec22_test_func` use per-process global C buffers (`OShift`, `M`, `SS`). Use `ProcessPoolExecutor` (separate OS processes), never multithreading.
