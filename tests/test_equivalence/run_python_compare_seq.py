"""Same comparison, but the benchmark module's np.sum/np.prod/np.dot are replaced by strictly
sequential (left-to-right) versions, like Octave's. Only for the test - SFOA.py is unchanged."""
import sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import qsfoa.benchmarks.classical as G

seq = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith('__')})
seq.sum = lambda a: np.cumsum(np.ravel(a))[-1] if np.size(a) else 0.0
seq.prod = lambda a: np.cumprod(np.ravel(a))[-1] if np.size(a) else 1.0
seq.dot = lambda a, b: np.cumsum(np.ravel(a) * np.ravel(b))[-1]
G.np = seq
exec(open('run_python_compare.py').read())
