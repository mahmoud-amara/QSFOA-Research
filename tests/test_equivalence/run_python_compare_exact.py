"""Test only: sequential sum/prod/dot (like Octave) + elementwise power through C pow() (like Octave)."""
import math, sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import qsfoa.benchmarks.classical as G

class LibmArray(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        inputs = [i.view(np.ndarray) if isinstance(i, LibmArray) else i for i in inputs]
        if ufunc is np.power and method == '__call__':
            a, b = np.broadcast_arrays(*[np.asarray(i, float) for i in inputs])
            r = np.array([math.pow(p, q) for p, q in zip(a.ravel(), b.ravel())]).reshape(a.shape)
        else:
            r = getattr(ufunc, method)(*inputs, **kw)
        return r.view(LibmArray) if isinstance(r, np.ndarray) and r.ndim else r

seq = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith('__')})
seq.sum = lambda a: np.cumsum(np.asarray(a).ravel().view(np.ndarray))[-1] if np.size(a) else 0.0
seq.prod = lambda a: np.cumprod(np.asarray(a).ravel().view(np.ndarray))[-1] if np.size(a) else 1.0
seq.dot = lambda a, b: np.cumsum((np.ravel(a) * np.ravel(b)).view(np.ndarray))[-1]
G.np = seq
_orig = G.Get_Functions_details
def wrapped(F, rng=None):
    lb, ub, dim, f = _orig(F, rng)
    return lb, ub, dim, (lambda x: f(np.asarray(x, float).view(LibmArray)))
G.Get_Functions_details = wrapped
exec(open('run_python_compare.py').read())
