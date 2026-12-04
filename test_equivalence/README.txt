Equivalence test: original MATLAB SFOA (run unmodified in GNU Octave) vs the Python port.
rand/randperm are shadowed (shadow/*.m and ReplayRNG in Python) so both read the SAME random stream.
Run from this folder:
  python gen_stream.py
  mkdir out
  NPOP=50 MAXIT=2000 FUNCS=F1,F2,...,F24 octave --no-gui -q run_octave.m
  NPOP=50 MAXIT=2000 FUNCS=F1,F2,...,F24 python run_python_compare.py        (A)
  NPOP=50 MAXIT=2000 FUNCS=F1,F2,...,F24 python run_python_compare_seq.py    (B)
  NPOP=50 MAXIT=2000 FUNCS=F1,F2,...,F24 python run_python_compare_exact.py  (C)
Results of the run done on 2026-11-25: results.txt
