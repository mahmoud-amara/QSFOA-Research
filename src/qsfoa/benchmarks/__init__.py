"""Benchmark suites for Q-SFOA: Classical F1-F24, Official CEC 2017 C++, Official CEC 2022 C++."""

from qsfoa.benchmarks.cec2017 import CEC2017_FUNCS, get_cec2017_function
from qsfoa.benchmarks.cec2022 import (
    CEC2022_ALL_FUNCS,
    CEC2022_FOPT,
    CEC2022_PAPER_9_FUNCS,
    get_cec2022_function,
)
from qsfoa.benchmarks.classical import Get_Functions_details

__all__ = [
    "CEC2017_FUNCS",
    "CEC2022_ALL_FUNCS",
    "CEC2022_FOPT",
    "CEC2022_PAPER_9_FUNCS",
    "Get_Functions_details",
    "get_cec2017_function",
    "get_cec2022_function",
]
