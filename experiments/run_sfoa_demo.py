# main code (Python port of mainSFOA.m)
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qsfoa.benchmarks.classical import Get_Functions_details
from qsfoa.rng import MatlabRNG
from qsfoa.sfoa import SFOA

if __name__ == "__main__":
    rng = MatlabRNG()  # pass a seed, e.g. MatlabRNG(0), for reproducible runs

    # Parameters of algorithm
    Npop = 50       # Number of search agents
    Max_it = 2000   # Maximum number of iterations

    func_num = 1    # Function_number
    Function_name = 'F' + str(func_num)  # Name of the test function
    lb, ub, nD, fobj = Get_Functions_details(Function_name, rng)

    xpos, fval, Curve = SFOA(Npop, Max_it, lb, ub, nD, fobj, rng)

    print(f"{Function_name}: best fitness = {fval}")  # not in the MATLAB file (it prints nothing)
