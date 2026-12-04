"""
Random-number helpers that mirror the MATLAB calls used by the original SFOA code.

    MATLAB              ->  Python
    rand                ->  rng.rand()
    rand(m, n)          ->  rng.rand(m, n)
    randperm(n)         ->  rng.randperm(n)      (0-based indices)
    randperm(n, k)      ->  rng.randperm(n, k)   (0-based indices)

Any object with these three methods can be passed to SFOA / Get_Functions_details,
which is how the equivalence test feeds the exact same random numbers to the
MATLAB and the Python code.
"""

import numpy as np


class MatlabRNG:
    """Default random source (NumPy Generator) with a MATLAB-style interface."""

    def __init__(self, seed=None):
        self.gen = np.random.default_rng(seed)

    def rand(self, *shape):
        if len(shape) == 0:
            return float(self.gen.random())
        return self.gen.random(shape)

    def randperm(self, n, k=None):
        if k is not None and k > n:
            raise ValueError("randperm: K must be less than or equal to N.")
        p = self.gen.permutation(n)
        return p if k is None else p[:k]
