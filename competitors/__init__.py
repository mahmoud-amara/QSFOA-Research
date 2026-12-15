"""External SOTA Competitor Optimizers Package (Fair 100,000-FE Budget)."""

from competitors.ardo_2026 import ARDO_2026
from competitors.budget import BudgetExhausted, BudgetedObjective, mantegna_levy, normalize_bounds
from competitors.hho import HHO
from competitors.lshade import LSHADE
from competitors.mpa import MPA
from competitors.pac_2026 import PAC_2026
from competitors.poa_2026 import POA, POA_2026, POA_AVAILABLE, POA_SOURCE_STATUS
from competitors.qpso import QPSO
from competitors.woa import WOA

COMPETITOR_SPECS = [
    {
        "name": "WOA (2016)",
        "func": WOA,
        "available": True,
        "source_status": "Published Exact",
        "params": "N=50, a: 2->0 via 2*(1-prog), b=1.0",
    },
    {
        "name": "HHO (2019)",
        "func": HHO,
        "available": True,
        "source_status": "Published Exact",
        "params": "N=50, E1: 2*(1-prog), beta=1.5 Levy",
    },
    {
        "name": "MPA (2020)",
        "func": MPA,
        "available": True,
        "source_status": "Published Exact",
        "params": "N=50, P=0.5, FADs=0.2, 3 phases on progress",
    },
    {
        "name": "L-SHADE (2014)",
        "func": LSHADE,
        "available": True,
        "source_status": "Official CEC Exact",
        "params": "N_init=18*D, N_min=4, H=6, p=0.11, r_arc=2.6, LPSR",
    },
    {
        "name": "QPSO (2004/2012)",
        "func": QPSO,
        "available": True,
        "source_status": "Published Exact",
        "params": "N=50, alpha: 1.0->0.5, delta-potential-well",
    },
    {
        "name": "ARDO (2026)",
        "func": ARDO_2026,
        "available": True,
        "source_status": "GitHub Official Port",
        "params": "N=50, c1=0.3, c2=0.4, c_up=0.1, c_down=0.5, tr=0.9, beta=1.5",
    },
    {
        "name": "PAC (2026)",
        "func": PAC_2026,
        "available": True,
        "source_status": "GitHub Official Port",
        "params": "MaxPop=30, N_min=4, MPS=40, gamma=0.05, mu_mut=0.02, mu_chaos=4",
    },
    {
        "name": "POA (2026)",
        "func": POA,
        "available": POA_AVAILABLE,
        "source_status": POA_SOURCE_STATUS,
        "params": "N=100, c0=c3=2e-9, c1=c2=2, c4=2e-3, P_x=1750, E_x=1000, alpha=10, beta0=1",
    },
]

__all__ = [
    "BudgetExhausted",
    "BudgetedObjective",
    "mantegna_levy",
    "normalize_bounds",
    "WOA",
    "HHO",
    "MPA",
    "LSHADE",
    "QPSO",
    "ARDO_2026",
    "PAC_2026",
    "POA",
    "POA_2026",
    "POA_AVAILABLE",
    "POA_SOURCE_STATUS",
    "COMPETITOR_SPECS",
]
