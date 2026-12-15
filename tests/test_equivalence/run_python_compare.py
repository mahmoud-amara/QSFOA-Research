"""Run the Python port with the same random stream and compare with the Octave outputs."""
import os
import sys

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from qsfoa.benchmarks.classical import Get_Functions_details  # noqa: E402
from qsfoa.sfoa import SFOA  # noqa: E402


class ReplayRNG:
    """Same semantics as test shadow rand.m / randperm.m."""

    def __init__(self, stream):
        self.RS = stream
        self.RP = 0

    def rand(self, *shape):
        m, n = (1, 1) if len(shape) == 0 else shape
        cnt = m * n
        if self.RP + cnt > self.RS.size:
            raise RuntimeError('random stream exhausted')
        r = self.RS[self.RP:self.RP + cnt].reshape((m, n), order='F')
        self.RP += cnt
        return float(r[0, 0]) if len(shape) == 0 else r

    def randperm(self, n, k=None):
        u = self.rand(1, n).ravel()
        p = np.argsort(u, kind='stable')
        return p if k is None else p[:k]


RS = np.fromfile('stream.bin', dtype='<f8')
U = np.fromfile('points.bin', dtype='<f8').reshape(300, 30)
Npop, Max_it = int(os.environ['NPOP']), int(os.environ['MAXIT'])


def relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    d = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    d[same] = 0.0
    return float(np.max(d)) if d.size else 0.0


rows = []
for F in os.environ['FUNCS'].split(','):
    if not os.path.exists(f'out/{F}_meta_oct.txt'):
        continue
    rng = ReplayRNG(RS)
    lb, ub, nD, fobj = Get_Functions_details(F, rng)

    # function-value test
    vals = np.zeros(300)
    for p in range(300):
        u = U[p, :nD]
        x = lb + u * (ub - lb) if p < 150 else (lb - (ub - lb) / 2) + u * (2 * (ub - lb))
        vals[p] = fobj(x)
    vals_o = np.loadtxt(f'out/{F}_vals_oct.txt')
    v_exact = int(np.sum(vals == vals_o))

    # full SFOA run
    rng.RP = 0
    xpos, fval, Curve = SFOA(Npop, Max_it, lb, ub, nD, fobj, rng)
    C_o = np.loadtxt(f'out/{F}_curve_oct.txt')
    x_o = np.atleast_1d(np.loadtxt(f'out/{F}_x_oct.txt'))
    fval_o, draws_o = np.loadtxt(f'out/{F}_meta_oct.txt')

    rows.append((F, v_exact, relerr(vals, vals_o), int(np.sum(Curve == C_o)), relerr(Curve, C_o),
                 relerr(xpos, x_o), fval, fval_o, rng.RP, int(draws_o)))

print(f"{'F':4} {'vals ==':>8} {'vals relerr':>11} {'Curve ==':>9} {'Curve relerr':>12} "
      f"{'x relerr':>9} {'fval (Python)':>23} {'fval (Octave)':>23} {'draws Py':>9} {'draws Oct':>9}")
for r in rows:
    print(f"{r[0]:4} {r[1]:>5}/300 {r[2]:11.2e} {r[3]:>4}/{Max_it} {r[4]:12.2e} {r[5]:9.2e} "
          f"{r[6]:23.17g} {r[7]:23.17g} {r[8]:9d} {r[9]:9d}")
