"""
Python port of Get_Functions_details.m

This function contains full information and implementations of the benchmark
functions in Table 1, Table 2, and Table 3 in the paper.

lb is the lower bound, ub is the upper bound, dim is the number of variables.
x is a 1-D NumPy array (a MATLAB row vector).
"""

import math

import numpy as np

from qsfoa.rng import MatlabRNG

_pi = math.pi


def Get_Functions_details(F, rng=None):
    """[lb,ub,dim,fobj] = Get_Functions_details(F).

    rng is only used by F8 (it adds rand to the result, as in the MATLAB code).
    """
    if rng is None:
        rng = MatlabRNG()

    table = {
        'F1': (F1, -100, 100, 30),
        'F2': (F2, -10, 10, 30),
        'F3': (F3, -1, 1, 30),
        'F4': (F4, -100, 100, 30),
        'F5': (F5, -100, 100, 30),
        'F6': (F6, -30, 30, 30),
        'F7': (F7, -100, 100, 30),
        'F8': (lambda x: F8(x, rng), -1.28, 1.28, 30),
        'F9': (F9, -5, 10, 30),
        'F10': (F10, -500, 500, 30),
        'F11': (F11, -10, 10, 30),
        'F12': (F12, -5, 5, 30),
        'F13': (F13, -5.12, 5.12, 30),
        'F14': (F14, -32, 32, 30),
        'F15': (F15, -600, 600, 30),
        'F16': (F16, -10, 10, 30),
        'F17': (F17, -50, 50, 30),
        'F18': (F18, -50, 50, 30),
        'F19': (F19, -65, 65, 2),
        'F20': (F20, -5, 5, 4),
        'F21': (F21, -5, 5, 2),
        'F22': (F22, 0, 10, 4),
        'F23': (F23, 0, 10, 4),
        'F24': (F24, 0, 10, 4),
    }
    if F not in table:
        raise ValueError(f"Get_Functions_details: unknown function name '{F}'")
    fobj, lb, ub, dim = table[F]
    return lb, ub, dim, fobj


def _k(dim):
    return np.arange(1, dim + 1, dtype=float)  # [1:dim]


# F1
def F1(x):
    return float(np.sum(x ** 2))


# F2
def F2(x):
    return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))


# F3
def F3(x):
    dim = x.shape[0]
    o = 0.0
    for i in range(1, dim + 1):
        o = o + abs(x[i - 1]) ** (i + 1)
    return float(o)


# F4
def F4(x):
    dim = x.shape[0]
    o = 0.0
    for i in range(1, dim + 1):
        o = o + np.sum(x[0:i]) ** 2
    return float(o)


# F5
def F5(x):
    return float(np.max(np.abs(x)))


# F6
def F6(x):
    dim = x.shape[0]
    return float(np.sum(100 * (x[1:dim] - (x[0:dim - 1] ** 2)) ** 2 + (x[0:dim - 1] - 1) ** 2))


# F7
def F7(x):
    return float(np.sum(np.abs((x + .5)) ** 2))


# F8
def F8(x, rng):
    dim = x.shape[0]
    return float(np.sum(_k(dim) * (x ** 4)) + rng.rand())


# F9
def F9(x):
    dim = x.shape[0]
    return float(np.sum(x ** 2) + (np.sum(0.5 * _k(dim) * x)) ** 2 + (np.sum(0.5 * _k(dim) * x)) ** 4)


# F10
def F10(x):
    return float(np.sum(-x * np.sin(np.sqrt(np.abs(x)))))


# F11
def F11(x):
    return float(1 + np.sum(np.sin(x) ** 2) - math.exp(-np.sum(x ** 2)))


# F12
def F12(x):
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


# F13
def F13(x):
    dim = x.shape[0]
    return float(np.sum(x ** 2 - 10 * np.cos(2 * _pi * x)) + 10 * dim)


# F14
def F14(x):
    dim = x.shape[0]
    return float(-20 * math.exp(-.2 * math.sqrt(np.sum(x ** 2) / dim))
                 - math.exp(np.sum(np.cos(2 * _pi * x)) / dim) + 20 + math.exp(1))


# F15
def F15(x):
    dim = x.shape[0]
    return float(np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(_k(dim)))) + 1)


# F16
def F16(x):
    return float((np.sum(np.sin(x) ** 2) - math.exp(-np.sum(x ** 2)))
                 * math.exp(-np.sum(np.sin(np.sqrt(np.abs(x))) ** 2)))


# F17
def F17(x):
    dim = x.shape[0]
    return float((_pi / dim) * (10 * ((math.sin(_pi * (1 + (x[0] + 1) / 4))) ** 2)
                                + np.sum((((x[0:dim - 1] + 1) / 4) ** 2)
                                         * (1 + 10 * ((np.sin(_pi * (1 + (x[1:dim] + 1) / 4)))) ** 2))
                                + ((x[dim - 1] + 1) / 4) ** 2)
                 + np.sum(Ufun(x, 10, 100, 4)))


# F18
def F18(x):
    dim = x.shape[0]
    return float(.1 * ((math.sin(3 * _pi * x[0])) ** 2
                       + np.sum((x[0:dim - 1] - 1) ** 2 * (1 + (np.sin(3 * _pi * x[1:dim])) ** 2))
                       + ((x[dim - 1] - 1) ** 2) * (1 + (math.sin(2 * _pi * x[dim - 1])) ** 2))
                 + np.sum(Ufun(x, 5, 100, 4)))


_aS = np.array([[-32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32,
                 -32, -16, 0, 16, 32, -32, -16, 0, 16, 32],
                [-32, -32, -32, -32, -32, -16, -16, -16, -16, -16, 0, 0, 0, 0, 0,
                 16, 16, 16, 16, 16, 32, 32, 32, 32, 32]], dtype=float)


# F19
def F19(x):
    bS = np.zeros(25)
    for j in range(25):
        bS[j] = np.sum((x - _aS[:, j]) ** 6)
    return float((1 / 500 + np.sum(1. / (_k(25) + bS))) ** (-1))


_aK = np.array([.1957, .1947, .1735, .16, .0844, .0627, .0456, .0342, .0323, .0235, .0246])
_bK = 1. / np.array([.25, .5, 1, 2, 4, 6, 8, 10, 12, 14, 16])


# F20
def F20(x):
    return float(np.sum((_aK - ((x[0] * (_bK ** 2 + x[1] * _bK)) / (_bK ** 2 + x[2] * _bK + x[3]))) ** 2))


# F21
def F21(x):
    return float(4 * (x[0] ** 2) - 2.1 * (x[0] ** 4) + (x[0] ** 6) / 3 + x[0] * x[1]
                 - 4 * (x[1] ** 2) + 4 * (x[1] ** 4))


_aSH = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
                 [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]])
_cSH = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])


def _shekel(x, m):
    o = 0.0
    for i in range(m):
        o = o - (np.dot(x - _aSH[i, :], x - _aSH[i, :]) + _cSH[i]) ** (-1)
    return float(o)


# F22
def F22(x):
    return _shekel(x, 5)


# F23
def F23(x):
    return _shekel(x, 7)


# F24
def F24(x):
    return _shekel(x, 10)


def Ufun(x, a, k, m):
    return k * ((x - a) ** m) * (x > a) + k * ((-x - a) ** m) * (x < (-a))
